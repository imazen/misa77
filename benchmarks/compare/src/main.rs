use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;

use lz4_flex::block::{
    CompressTable, compress_into_with_table, decompress_into, get_maximum_output_size,
};
use misa77::{
    CompressionMode, Compressor, Decompressor, StreamFormat, Unstoppable, compress_bound,
};
use zenbench::prelude::*;

#[cfg(has_misa77_cpp)]
unsafe extern "C" {
    fn misa77_cpp_compress_bound(src_size: u64, level: i8) -> u64;
    fn misa77_cpp_compress(
        src: *const u8,
        src_size: u64,
        dst: *mut u8,
        dst_cap: u64,
        level: i8,
    ) -> u64;
    fn misa77_cpp_decompressed_buffer_bound(src_size: u64) -> u64;
    fn misa77_cpp_decompress(src: *const u8, src_size: u64, dst: *mut u8, dst_cap: u64) -> u64;
}

struct Workload {
    name: &'static str,
    chunks: Vec<Vec<u8>>,
    total_raw: usize,
    max_chunk: usize,
}

fn misa77_safety_label() -> &'static str {
    if cfg!(feature = "misa77-forbid-unsafe") || !cfg!(feature = "misa77-asm") {
        "forbid-unsafe"
    } else {
        "unsafe-asm"
    }
}

fn misa77_simd_label() -> &'static str {
    if cfg!(feature = "misa77-avx512") {
        "avx512"
    } else {
        "avx2"
    }
}

fn lz4_safety_label() -> &'static str {
    if cfg!(feature = "lz4-safe") {
        "forbid-unsafe"
    } else {
        "unsafe-rust"
    }
}

fn load_silesia() -> Option<Workload> {
    let base = std::env::var("COMPRESSION_CORPUS_CACHE")
        .map(PathBuf::from)
        .ok()
        .or_else(|| {
            std::env::var("HOME")
                .ok()
                .map(|h| PathBuf::from(h).join(".cache/compression-corpus"))
        })?
        .join("silesia");

    // 4 diverse 512 KiB slices (each = 2 full misa77 Entropy/Heavy blocks):
    // English prose, C source, structured XML, and compiled binary.
    const SLICE_LEN: usize = 512 * 1024;
    let names = ["dickens", "samba", "xml", "ooffice"];
    let mut chunks = Vec::with_capacity(names.len());
    for name in names {
        let p = base.join(name);
        let bytes = fs::read(&p).ok()?;
        chunks.push(bytes[..bytes.len().min(SLICE_LEN)].to_vec());
    }
    let total_raw: usize = chunks.iter().map(Vec::len).sum();
    let max_chunk = chunks.iter().map(Vec::len).max().unwrap_or(0);
    Some(Workload {
        name: "silesia",
        chunks,
        total_raw,
        max_chunk,
    })
}

fn load_image_planes() -> Option<Workload> {
    let dir = PathBuf::from(std::env::var("MISA77_CORPUS_DIR").ok()?);
    let cats = ["photo", "map", "screen", "indexed"];
    let mut dec = Decompressor::new();
    let mut chunks = Vec::with_capacity(16);
    for cat in cats {
        let path = dir.join(format!("{cat}-4000-1.packets"));
        let data = fs::read(&path).ok()?;
        let mut pos = 0usize;
        let mut taken = 0usize;
        while pos + 8 <= data.len() && taken < 4 {
            let raw_len = u32::from_le_bytes(data[pos..pos + 4].try_into().ok()?) as usize;
            let frame_len = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().ok()?) as usize;
            pos += 8;
            let frame = data.get(pos..pos + frame_len)?;
            pos += frame_len;
            let mut raw = vec![0u8; raw_len];
            let out = dec.decompress(frame, &mut raw, Unstoppable).ok()?;
            assert_eq!(out.output_written, raw_len);
            chunks.push(raw);
            taken += 1;
        }
    }
    if chunks.is_empty() {
        return None;
    }
    let total_raw: usize = chunks.iter().map(Vec::len).sum();
    let max_chunk = chunks.iter().map(Vec::len).max().unwrap_or(0);
    Some(Workload {
        name: "image_planes",
        chunks,
        total_raw,
        max_chunk,
    })
}

#[derive(Clone, Debug)]
struct CodecMeta {
    workload: String,
    codec: String,
    safety: String,
    simd: String,
    alloc_mode: String,
    level: String,
    raw_bytes: usize,
    compressed_bytes: usize,
}

#[derive(Default, Clone, Debug)]
struct TimingEntry {
    median_mb_s: f64,
    ci_mb_s: f64,
    rounds: usize,
}

fn precompress_misa77(wl: &Workload, mode: CompressionMode) -> (Vec<Vec<u8>>, usize) {
    let mut comp = Compressor::new().with_mode(mode);
    let mut dec = Decompressor::new();
    let mut cbuf = vec![0u8; comp.bound(wl.max_chunk) + 64];
    let mut rbuf = vec![0u8; wl.max_chunk + 64];
    let mut out = Vec::with_capacity(wl.chunks.len());
    let mut total_c = 0usize;
    for raw in &wl.chunks {
        let bnd = comp.bound(raw.len());
        let n = comp
            .compress(raw, &mut cbuf[..bnd], Unstoppable)
            .expect("misa77 compress failed");
        let r = dec
            .decompress(&cbuf[..n], &mut rbuf[..raw.len()], Unstoppable)
            .expect("misa77 decompress failed");
        assert_eq!(r.output_written, raw.len());
        assert_eq!(&rbuf[..raw.len()], raw.as_slice());
        #[cfg(has_misa77_cpp)]
        {
            let cap = unsafe { misa77_cpp_decompressed_buffer_bound(raw.len() as u64) } as usize;
            if rbuf.len() < cap {
                rbuf.resize(cap, 0);
            }
            let got = unsafe {
                misa77_cpp_decompress(cbuf.as_ptr(), n as u64, rbuf.as_mut_ptr(), cap as u64)
            } as usize;
            assert_eq!(got, raw.len(), "C++ decompress mismatch for {mode:?}");
            assert_eq!(&rbuf[..raw.len()], raw.as_slice());
        }
        total_c += n;
        out.push(cbuf[..n].to_vec());
    }
    (out, total_c)
}

#[cfg(has_misa77_cpp)]
fn precompress_cpp(wl: &Workload, level: i8) -> (Vec<Vec<u8>>, usize) {
    let mut dec = Decompressor::new();
    let max_b = unsafe { misa77_cpp_compress_bound(wl.max_chunk as u64, level) } as usize;
    let mut cbuf = vec![0u8; max_b + 64];
    let mut rbuf = vec![0u8; wl.max_chunk + 64];
    let mut out = Vec::with_capacity(wl.chunks.len());
    let mut total_c = 0usize;
    for raw in &wl.chunks {
        let bnd = unsafe { misa77_cpp_compress_bound(raw.len() as u64, level) };
        let n = unsafe {
            misa77_cpp_compress(
                raw.as_ptr(),
                raw.len() as u64,
                cbuf.as_mut_ptr(),
                bnd,
                level,
            )
        } as usize;
        assert!(n > 0, "C++ compress failed L{level}");
        let r = dec
            .decompress(&cbuf[..n], &mut rbuf[..raw.len()], Unstoppable)
            .expect("Rust decompress of C++ stream failed");
        assert_eq!(r.output_written, raw.len());
        assert_eq!(&rbuf[..raw.len()], raw.as_slice());
        total_c += n;
        out.push(cbuf[..n].to_vec());
    }
    (out, total_c)
}

fn precompress_lz4(wl: &Workload) -> (Vec<Vec<u8>>, usize) {
    let mut table = CompressTable::large();
    let mut cbuf = vec![0u8; get_maximum_output_size(wl.max_chunk) + 64];
    let mut rbuf = vec![0u8; wl.max_chunk + 64];
    let mut out = Vec::with_capacity(wl.chunks.len());
    let mut total_c = 0usize;
    for raw in &wl.chunks {
        let n = compress_into_with_table(raw, &mut cbuf, &mut table).expect("lz4 compress failed");
        let dn = decompress_into(&cbuf[..n], &mut rbuf[..raw.len()]).expect("lz4 dec failed");
        assert_eq!(dn, raw.len());
        assert_eq!(&rbuf[..raw.len()], raw.as_slice());
        total_c += n;
        out.push(cbuf[..n].to_vec());
    }
    (out, total_c)
}

fn precompress_zstd(wl: &Workload, level: i32) -> (Vec<Vec<u8>>, usize) {
    let mut comp = zstd::bulk::Compressor::new(level).expect("zstd comp");
    let mut dec = zstd::bulk::Decompressor::new().expect("zstd dec");
    let mut cbuf = vec![0u8; zstd::zstd_safe::compress_bound(wl.max_chunk) + 64];
    let mut rbuf = vec![0u8; wl.max_chunk + 64];
    let mut out = Vec::with_capacity(wl.chunks.len());
    let mut total_c = 0usize;
    for raw in &wl.chunks {
        let n = comp
            .compress_to_buffer(raw, &mut cbuf)
            .expect("zstd compress failed");
        let dn = dec
            .decompress_to_buffer(&cbuf[..n], &mut rbuf[..raw.len()])
            .expect("zstd dec failed");
        assert_eq!(dn, raw.len());
        assert_eq!(&rbuf[..raw.len()], raw.as_slice());
        total_c += n;
        out.push(cbuf[..n].to_vec());
    }
    (out, total_c)
}

fn pre_faulted_buf(len: usize) -> Vec<u8> {
    let mut v = vec![0u8; len];
    for b in v.iter_mut().step_by(4096) {
        *b = 0xA5;
    }
    std::hint::black_box(&v);
    v
}

fn warm_compressor(mode: CompressionMode, chunks: &[Vec<u8>], dst: &mut [u8]) -> Compressor {
    let mut comp = Compressor::new().with_mode(mode);
    if let Some(first) = chunks.first() {
        let bnd = comp.bound(first.len());
        let _ = comp.compress(first, &mut dst[..bnd], Unstoppable);
    }
    comp
}

fn warm_decompressor(streams: &[Vec<u8>], chunks: &[Vec<u8>], dst: &mut [u8]) -> Decompressor {
    let mut dec = Decompressor::new();
    if let (Some(s0), Some(r0)) = (streams.first(), chunks.first()) {
        let _ = dec.decompress(s0, &mut dst[..r0.len()], Unstoppable);
    }
    dec
}

fn ns_to_mb_s(raw_bytes: usize, ns: f64) -> f64 {
    if ns <= 0.0 {
        0.0
    } else {
        (raw_bytes as f64 / 1e6) / (ns / 1e9)
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get_arg = |flag: &str| -> Option<String> {
        args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
    };
    let profile = get_arg("--profile")
        .unwrap_or_else(|| format!("{}-{}", misa77_safety_label(), misa77_simd_label()));
    let snapshot_path = get_arg("--snapshot");
    let save_json_path = get_arg("--save-json");
    let pareto_csv = get_arg("--pareto-csv");
    let wl_filter = get_arg("--workloads").unwrap_or_else(|| "all".to_string());
    let skip_zstd = args.iter().any(|a| a == "--skip-zstd");
    let only_asm_and_lz4 = args.iter().any(|a| a == "--only-asm-and-lz4");

    let mut workloads = Vec::new();
    if wl_filter == "all" || wl_filter == "silesia" {
        if let Some(w) = load_silesia() {
            workloads.push(w);
        } else {
            eprintln!("WARN: Silesia corpus not found; skipping silesia workload");
        }
    }
    if wl_filter == "all" || wl_filter == "image_planes" {
        if let Some(w) = load_image_planes() {
            workloads.push(w);
        } else {
            eprintln!("WARN: MISA77_CORPUS_DIR not set or missing; skipping image_planes workload");
        }
    }
    assert!(
        !workloads.is_empty(),
        "No workloads loaded (set COMPRESSION_CORPUS_CACHE and/or MISA77_CORPUS_DIR)"
    );

    let m_safety = misa77_safety_label();
    let m_simd = misa77_simd_label();
    let l_safety = lz4_safety_label();

    eprintln!(
        "=== misa77-bench-compare profile={profile} misa77=({m_safety},{m_simd}) lz4_flex=({l_safety}) cpp={} ===",
        cfg!(has_misa77_cpp)
    );

    // Precompress + verify all streams once outside zenbench timing.
    struct Prepped {
        wl: Workload,
        misa_streams: BTreeMap<&'static str, (Vec<Vec<u8>>, usize)>,
        lz4_streams: (Vec<Vec<u8>>, usize),
        zstd_streams: BTreeMap<i32, (Vec<Vec<u8>>, usize)>,
        max_cbuf: usize,
        max_dbuf: usize,
    }

    let misa_modes: [(&'static str, CompressionMode); 10] = [
        ("L1", CompressionMode::LightFast),
        ("L2", CompressionMode::LightSwift),
        ("L3", CompressionMode::LightBalanced),
        ("L4", CompressionMode::LightKeen),
        ("L5", CompressionMode::LightOptimal),
        ("Heavy", CompressionMode::Heavy),
        ("L6", CompressionMode::HeavyOptimal),
        ("L11", CompressionMode::EntropyFast),
        ("L12", CompressionMode::EntropyBalanced),
        ("L13", CompressionMode::EntropyOptimal),
    ];
    let zstd_levels: [i32; 7] = [-3, -1, 1, 3, 6, 12, 19];

    let mut prepped_all = Vec::with_capacity(workloads.len());
    let mut meta_map: BTreeMap<String, CodecMeta> = BTreeMap::new();

    for wl in workloads {
        eprintln!(
            "Precompressing & verifying workload '{}' ({} chunks, {} bytes)...",
            wl.name,
            wl.chunks.len(),
            wl.total_raw
        );
        let mut misa_streams = BTreeMap::new();
        for &(lvl, mode) in &misa_modes {
            let (s, sz) = precompress_misa77(&wl, mode);
            for alloc in ["reused", "oneshot", "zero-alloc"] {
                let key = format!(
                    "{}|misa77|{}|{}|{}|{}",
                    wl.name, m_safety, m_simd, alloc, lvl
                );
                meta_map.insert(
                    key,
                    CodecMeta {
                        workload: wl.name.to_string(),
                        codec: "misa77".to_string(),
                        safety: m_safety.to_string(),
                        simd: m_simd.to_string(),
                        alloc_mode: alloc.to_string(),
                        level: lvl.to_string(),
                        raw_bytes: wl.total_raw,
                        compressed_bytes: sz,
                    },
                );
            }
            misa_streams.insert(lvl, (s, sz));
        }

        #[cfg(has_misa77_cpp)]
        for &(lvl_i, lvl_s) in &[
            (1i8, "L1"),
            (2, "L2"),
            (3, "L3"),
            (4, "L4"),
            (5, "L5"),
            (6, "L6"),
            (11, "L11"),
            (12, "L12"),
            (13, "L13"),
        ] {
            let (_s, sz) = precompress_cpp(&wl, lvl_i);
            for alloc in ["oneshot", "zero-alloc"] {
                let key = format!("{}|misa77-cpp|cpp-asm|avx2|{}|{}", wl.name, alloc, lvl_s);
                meta_map.insert(
                    key,
                    CodecMeta {
                        workload: wl.name.to_string(),
                        codec: "misa77-cpp".to_string(),
                        safety: "cpp-asm".to_string(),
                        simd: "avx2".to_string(),
                        alloc_mode: alloc.to_string(),
                        level: lvl_s.to_string(),
                        raw_bytes: wl.total_raw,
                        compressed_bytes: sz,
                    },
                );
            }
        }
        #[cfg(has_misa77_cpp)]
        {
            // Also register Heavy fast decode-by-C++ metadata (uses Rust Heavy stream)
            let hsz = misa_streams["Heavy"].1;
            meta_map.insert(
                format!("{}|misa77-cpp|cpp-asm|avx2|zero-alloc|Heavy", wl.name),
                CodecMeta {
                    workload: wl.name.to_string(),
                    codec: "misa77-cpp".to_string(),
                    safety: "cpp-asm".to_string(),
                    simd: "avx2".to_string(),
                    alloc_mode: "zero-alloc".to_string(),
                    level: "Heavy".to_string(),
                    raw_bytes: wl.total_raw,
                    compressed_bytes: hsz,
                },
            );
        }

        let lz4_streams = precompress_lz4(&wl);
        for alloc in ["reused", "zero-alloc"] {
            meta_map.insert(
                format!("{}|lz4_flex|{}|portable|{}|block", wl.name, l_safety, alloc),
                CodecMeta {
                    workload: wl.name.to_string(),
                    codec: "lz4_flex".to_string(),
                    safety: l_safety.to_string(),
                    simd: "portable".to_string(),
                    alloc_mode: alloc.to_string(),
                    level: "block".to_string(),
                    raw_bytes: wl.total_raw,
                    compressed_bytes: lz4_streams.1,
                },
            );
        }

        let mut zstd_streams = BTreeMap::new();
        if !skip_zstd {
            for &zl in &zstd_levels {
                let (s, sz) = precompress_zstd(&wl, zl);
                meta_map.insert(
                    format!("{}|zstd|c|c-default|reused|L{zl}", wl.name),
                    CodecMeta {
                        workload: wl.name.to_string(),
                        codec: "zstd".to_string(),
                        safety: "c".to_string(),
                        simd: "c-default".to_string(),
                        alloc_mode: "reused".to_string(),
                        level: format!("L{zl}"),
                        raw_bytes: wl.total_raw,
                        compressed_bytes: sz,
                    },
                );
                zstd_streams.insert(zl, (s, sz));
            }
        }

        let max_cbuf = compress_bound(wl.max_chunk, StreamFormat::Light)
            .max(compress_bound(wl.max_chunk, StreamFormat::Heavy))
            .max(compress_bound(wl.max_chunk, StreamFormat::Entropy))
            .max(get_maximum_output_size(wl.max_chunk))
            .max(zstd::zstd_safe::compress_bound(wl.max_chunk))
            + 64;
        let max_dbuf = {
            #[cfg(has_misa77_cpp)]
            {
                (unsafe { misa77_cpp_decompressed_buffer_bound(wl.max_chunk as u64) } as usize)
                    .max(wl.max_chunk)
                    + 64
            }
            #[cfg(not(has_misa77_cpp))]
            {
                wl.max_chunk + 64
            }
        };

        prepped_all.push(Prepped {
            wl,
            misa_streams,
            lz4_streams,
            zstd_streams,
            max_cbuf,
            max_dbuf,
        });
    }

    let prepped_all: &'static [Prepped] = Box::leak(prepped_all.into_boxed_slice());

    let result = zenbench::run(|suite| {
        for p in prepped_all {
            let wl_name = p.wl.name;
            let raw_bytes = p.wl.total_raw as u64;
            let chunks = &p.wl.chunks;
            let max_cbuf = p.max_cbuf;
            let max_dbuf = p.max_dbuf;

            // -----------------------------------------------------------------
            // ENCODE GROUP 1: Fast LZ (L1, L2, lz4_flex, zstd L1)
            // -----------------------------------------------------------------
            suite.group(format!("enc_fast_{wl_name}"), |g| {
                g.throughput(Throughput::Bytes(raw_bytes));
                g.config()
                    .min_rounds(8)
                    .max_rounds(30)
                    .max_time(Duration::from_secs(4));

                if !only_asm_and_lz4 {
                    for &(lvl, mode, _cpp_l) in &[
                        ("L1", CompressionMode::LightFast, 1i8),
                        ("L2", CompressionMode::LightSwift, 2i8),
                    ] {
                        let key_r = format!("{wl_name}|misa77|{m_safety}|{m_simd}|reused|{lvl}");
                        g.bench_tagged(
                            format!("misa77_{lvl}_reused"),
                            &[("op", "enc"), ("meta", key_r.as_str())],
                            move |b| {
                                let mut dst = pre_faulted_buf(max_cbuf);
                                let mut comp = warm_compressor(mode, chunks, &mut dst);
                                b.iter(|| {
                                    let mut tot = 0usize;
                                    for c in chunks {
                                        let bnd = comp.bound(c.len());
                                        tot += comp
                                            .compress(c, &mut dst[..bnd], Unstoppable)
                                            .unwrap_or(0);
                                    }
                                    tot
                                });
                            },
                        );

                        let key_o = format!("{wl_name}|misa77|{m_safety}|{m_simd}|oneshot|{lvl}");
                        g.bench_tagged(
                            format!("misa77_{lvl}_oneshot"),
                            &[("op", "enc"), ("meta", key_o.as_str())],
                            move |b| {
                                let mut dst = pre_faulted_buf(max_cbuf);
                                b.iter(|| {
                                    let mut tot = 0usize;
                                    for c in chunks {
                                        let mut comp = Compressor::new().with_mode(mode);
                                        let bnd = comp.bound(c.len());
                                        tot += comp
                                            .compress(c, &mut dst[..bnd], Unstoppable)
                                            .unwrap_or(0);
                                    }
                                    tot
                                });
                            },
                        );

                        #[cfg(has_misa77_cpp)]
                        {
                            let key_c = format!("{wl_name}|misa77-cpp|cpp-asm|avx2|oneshot|{lvl}");
                            g.bench_tagged(
                                format!("cpp_{lvl}_oneshot"),
                                &[("op", "enc"), ("meta", key_c.as_str())],
                                move |b| {
                                    let mut dst = pre_faulted_buf(max_cbuf);
                                    b.iter(|| {
                                        let mut tot = 0u64;
                                        for c in chunks {
                                            let bnd = unsafe {
                                                misa77_cpp_compress_bound(c.len() as u64, _cpp_l)
                                            };
                                            tot += unsafe {
                                                misa77_cpp_compress(
                                                    c.as_ptr(),
                                                    c.len() as u64,
                                                    dst.as_mut_ptr(),
                                                    bnd,
                                                    _cpp_l,
                                                )
                                            };
                                        }
                                        tot
                                    });
                                },
                            );
                        }
                    }
                }

                // lz4_flex (reused CompressTable, zero per-call alloc!)
                let key_lz4 = format!("{wl_name}|lz4_flex|{l_safety}|portable|reused|block");
                g.bench_tagged(
                    format!("lz4_flex_{l_safety}_reused"),
                    &[("op", "enc"), ("meta", key_lz4.as_str())],
                    move |b| {
                        let mut table = CompressTable::large();
                        let mut dst = pre_faulted_buf(max_cbuf);
                        b.iter(|| {
                            let mut tot = 0usize;
                            for c in chunks {
                                tot +=
                                    compress_into_with_table(c, &mut dst, &mut table).unwrap_or(0);
                            }
                            tot
                        });
                    },
                );

                if !skip_zstd && !only_asm_and_lz4 {
                    for &zl in &[-3i32, -1, 1] {
                        let key_z = format!("{wl_name}|zstd|c|c-default|reused|L{zl}");
                        g.bench_tagged(
                            format!("zstd_L{zl}_reused"),
                            &[("op", "enc"), ("meta", key_z.as_str())],
                            move |b| {
                                let mut comp = zstd::bulk::Compressor::new(zl).expect("zstd comp");
                                let mut dst = pre_faulted_buf(max_cbuf);
                                b.iter(|| {
                                    let mut tot = 0usize;
                                    for c in chunks {
                                        tot += comp.compress_to_buffer(c, &mut dst).unwrap_or(0);
                                    }
                                    tot
                                });
                            },
                        );
                    }
                }
            });

            // -----------------------------------------------------------------
            // ENCODE GROUP 2: Mid LZ (L3, L4, Heavy fast, zstd L3, zstd L6)
            // -----------------------------------------------------------------
            if !only_asm_and_lz4 {
                suite.group(format!("enc_mid_{wl_name}"), |g| {
                    g.throughput(Throughput::Bytes(raw_bytes));
                    g.config()
                        .min_rounds(8)
                        .max_rounds(25)
                        .max_time(Duration::from_secs(4));

                    for &(lvl, mode, _cpp_l) in &[
                        ("L3", CompressionMode::LightBalanced, 3i8),
                        ("L4", CompressionMode::LightKeen, 4i8),
                    ] {
                        let key_r = format!("{wl_name}|misa77|{m_safety}|{m_simd}|reused|{lvl}");
                        g.bench_tagged(
                            format!("misa77_{lvl}_reused"),
                            &[("op", "enc"), ("meta", key_r.as_str())],
                            move |b| {
                                let mut dst = pre_faulted_buf(max_cbuf);
                                let mut comp = warm_compressor(mode, chunks, &mut dst);
                                b.iter(|| {
                                    let mut tot = 0usize;
                                    for c in chunks {
                                        let bnd = comp.bound(c.len());
                                        tot += comp
                                            .compress(c, &mut dst[..bnd], Unstoppable)
                                            .unwrap_or(0);
                                    }
                                    tot
                                });
                            },
                        );

                        let key_o = format!("{wl_name}|misa77|{m_safety}|{m_simd}|oneshot|{lvl}");
                        g.bench_tagged(
                            format!("misa77_{lvl}_oneshot"),
                            &[("op", "enc"), ("meta", key_o.as_str())],
                            move |b| {
                                let mut dst = pre_faulted_buf(max_cbuf);
                                b.iter(|| {
                                    let mut tot = 0usize;
                                    for c in chunks {
                                        let mut comp = Compressor::new().with_mode(mode);
                                        let bnd = comp.bound(c.len());
                                        tot += comp
                                            .compress(c, &mut dst[..bnd], Unstoppable)
                                            .unwrap_or(0);
                                    }
                                    tot
                                });
                            },
                        );

                        #[cfg(has_misa77_cpp)]
                        {
                            let key_c = format!("{wl_name}|misa77-cpp|cpp-asm|avx2|oneshot|{lvl}");
                            g.bench_tagged(
                                format!("cpp_{lvl}_oneshot"),
                                &[("op", "enc"), ("meta", key_c.as_str())],
                                move |b| {
                                    let mut dst = pre_faulted_buf(max_cbuf);
                                    b.iter(|| {
                                        let mut tot = 0u64;
                                        for c in chunks {
                                            let bnd = unsafe {
                                                misa77_cpp_compress_bound(c.len() as u64, _cpp_l)
                                            };
                                            tot += unsafe {
                                                misa77_cpp_compress(
                                                    c.as_ptr(),
                                                    c.len() as u64,
                                                    dst.as_mut_ptr(),
                                                    bnd,
                                                    _cpp_l,
                                                )
                                            };
                                        }
                                        tot
                                    });
                                },
                            );
                        }
                    }

                    let key_hf = format!("{wl_name}|misa77|{m_safety}|{m_simd}|reused|Heavy");
                    g.bench_tagged(
                        "misa77_Heavy_fast_reused",
                        &[("op", "enc"), ("meta", key_hf.as_str())],
                        move |b| {
                            let mut dst = pre_faulted_buf(max_cbuf);
                            let mut comp =
                                warm_compressor(CompressionMode::Heavy, chunks, &mut dst);
                            b.iter(|| {
                                let mut tot = 0usize;
                                for c in chunks {
                                    let bnd = comp.bound(c.len());
                                    tot +=
                                        comp.compress(c, &mut dst[..bnd], Unstoppable).unwrap_or(0);
                                }
                                tot
                            });
                        },
                    );

                    if !skip_zstd {
                        for &zl in &[3i32, 6] {
                            let key_z = format!("{wl_name}|zstd|c|c-default|reused|L{zl}");
                            g.bench_tagged(
                                format!("zstd_L{zl}_reused"),
                                &[("op", "enc"), ("meta", key_z.as_str())],
                                move |b| {
                                    let mut comp =
                                        zstd::bulk::Compressor::new(zl).expect("zstd comp");
                                    let mut dst = pre_faulted_buf(max_cbuf);
                                    b.iter(|| {
                                        let mut tot = 0usize;
                                        for c in chunks {
                                            tot +=
                                                comp.compress_to_buffer(c, &mut dst).unwrap_or(0);
                                        }
                                        tot
                                    });
                                },
                            );
                        }
                    }
                });

                // -------------------------------------------------------------
                // ENCODE GROUP 3: High (L5 LightOptimal, L11 EntropyFast, zstd L12)
                // -------------------------------------------------------------
                suite.group(format!("enc_high_{wl_name}"), |g| {
                    g.throughput(Throughput::Bytes(raw_bytes));
                    g.config()
                        .min_rounds(6)
                        .max_rounds(20)
                        .max_time(Duration::from_secs(5));

                    for &(lvl, mode, _cpp_l) in &[
                        ("L5", CompressionMode::LightOptimal, 5i8),
                        ("L11", CompressionMode::EntropyFast, 11i8),
                    ] {
                        let key_r = format!("{wl_name}|misa77|{m_safety}|{m_simd}|reused|{lvl}");
                        g.bench_tagged(
                            format!("misa77_{lvl}_reused"),
                            &[("op", "enc"), ("meta", key_r.as_str())],
                            move |b| {
                                let mut dst = pre_faulted_buf(max_cbuf);
                                let mut comp = warm_compressor(mode, chunks, &mut dst);
                                b.iter(|| {
                                    let mut tot = 0usize;
                                    for c in chunks {
                                        let bnd = comp.bound(c.len());
                                        tot += comp
                                            .compress(c, &mut dst[..bnd], Unstoppable)
                                            .unwrap_or(0);
                                    }
                                    tot
                                });
                            },
                        );

                        let key_o = format!("{wl_name}|misa77|{m_safety}|{m_simd}|oneshot|{lvl}");
                        g.bench_tagged(
                            format!("misa77_{lvl}_oneshot"),
                            &[("op", "enc"), ("meta", key_o.as_str())],
                            move |b| {
                                let mut dst = pre_faulted_buf(max_cbuf);
                                b.iter(|| {
                                    let mut tot = 0usize;
                                    for c in chunks {
                                        let mut comp = Compressor::new().with_mode(mode);
                                        let bnd = comp.bound(c.len());
                                        tot += comp
                                            .compress(c, &mut dst[..bnd], Unstoppable)
                                            .unwrap_or(0);
                                    }
                                    tot
                                });
                            },
                        );

                        #[cfg(has_misa77_cpp)]
                        {
                            let key_c = format!("{wl_name}|misa77-cpp|cpp-asm|avx2|oneshot|{lvl}");
                            g.bench_tagged(
                                format!("cpp_{lvl}_oneshot"),
                                &[("op", "enc"), ("meta", key_c.as_str())],
                                move |b| {
                                    let mut dst = pre_faulted_buf(max_cbuf);
                                    b.iter(|| {
                                        let mut tot = 0u64;
                                        for c in chunks {
                                            let bnd = unsafe {
                                                misa77_cpp_compress_bound(c.len() as u64, _cpp_l)
                                            };
                                            tot += unsafe {
                                                misa77_cpp_compress(
                                                    c.as_ptr(),
                                                    c.len() as u64,
                                                    dst.as_mut_ptr(),
                                                    bnd,
                                                    _cpp_l,
                                                )
                                            };
                                        }
                                        tot
                                    });
                                },
                            );
                        }
                    }

                    if !skip_zstd {
                        let key_z12 = format!("{wl_name}|zstd|c|c-default|reused|L12");
                        g.bench_tagged(
                            "zstd_L12_reused",
                            &[("op", "enc"), ("meta", key_z12.as_str())],
                            move |b| {
                                let mut comp = zstd::bulk::Compressor::new(12).expect("zstd L12");
                                let mut dst = pre_faulted_buf(max_cbuf);
                                b.iter(|| {
                                    let mut tot = 0usize;
                                    for c in chunks {
                                        tot += comp.compress_to_buffer(c, &mut dst).unwrap_or(0);
                                    }
                                    tot
                                });
                            },
                        );
                    }
                });

                // -------------------------------------------------------------
                // ENCODE GROUP 4: Optimal (L6, L12, L13, zstd L19)
                // -------------------------------------------------------------
                suite.group(format!("enc_opt_{wl_name}"), |g| {
                    g.throughput(Throughput::Bytes(raw_bytes));
                    g.config()
                        .min_rounds(4)
                        .max_rounds(10)
                        .max_time(Duration::from_secs(6));

                    for &(lvl, mode, _cpp_l) in &[
                        ("L6", CompressionMode::HeavyOptimal, 6i8),
                        ("L12", CompressionMode::EntropyBalanced, 12i8),
                        ("L13", CompressionMode::EntropyOptimal, 13i8),
                    ] {
                        let key_r = format!("{wl_name}|misa77|{m_safety}|{m_simd}|reused|{lvl}");
                        g.bench_tagged(
                            format!("misa77_{lvl}_reused"),
                            &[("op", "enc"), ("meta", key_r.as_str())],
                            move |b| {
                                let mut dst = pre_faulted_buf(max_cbuf);
                                let mut comp = warm_compressor(mode, chunks, &mut dst);
                                b.iter(|| {
                                    let mut tot = 0usize;
                                    for c in chunks {
                                        let bnd = comp.bound(c.len());
                                        tot += comp
                                            .compress(c, &mut dst[..bnd], Unstoppable)
                                            .unwrap_or(0);
                                    }
                                    tot
                                });
                            },
                        );

                        #[cfg(has_misa77_cpp)]
                        {
                            let key_c = format!("{wl_name}|misa77-cpp|cpp-asm|avx2|oneshot|{lvl}");
                            g.bench_tagged(
                                format!("cpp_{lvl}_oneshot"),
                                &[("op", "enc"), ("meta", key_c.as_str())],
                                move |b| {
                                    let mut dst = pre_faulted_buf(max_cbuf);
                                    b.iter(|| {
                                        let mut tot = 0u64;
                                        for c in chunks {
                                            let bnd = unsafe {
                                                misa77_cpp_compress_bound(c.len() as u64, _cpp_l)
                                            };
                                            tot += unsafe {
                                                misa77_cpp_compress(
                                                    c.as_ptr(),
                                                    c.len() as u64,
                                                    dst.as_mut_ptr(),
                                                    bnd,
                                                    _cpp_l,
                                                )
                                            };
                                        }
                                        tot
                                    });
                                },
                            );
                        }
                    }

                    if !skip_zstd {
                        let key_z19 = format!("{wl_name}|zstd|c|c-default|reused|L19");
                        g.bench_tagged(
                            "zstd_L19_reused",
                            &[("op", "enc"), ("meta", key_z19.as_str())],
                            move |b| {
                                let mut comp = zstd::bulk::Compressor::new(19).expect("zstd L19");
                                let mut dst = pre_faulted_buf(max_cbuf);
                                b.iter(|| {
                                    let mut tot = 0usize;
                                    for c in chunks {
                                        tot += comp.compress_to_buffer(c, &mut dst).unwrap_or(0);
                                    }
                                    tot
                                });
                            },
                        );
                    }
                });
            }

            // -----------------------------------------------------------------
            // DECODE GROUP 1: Light (0-alloc Rust & C++), lz4_flex (0-alloc), zstd L1/L3
            // -----------------------------------------------------------------
            suite.group(format!("dec_light_{wl_name}"), |g| {
                g.throughput(Throughput::Bytes(raw_bytes));
                g.config()
                    .min_rounds(12)
                    .max_rounds(40)
                    .max_time(Duration::from_secs(4));

                if !only_asm_and_lz4 {
                    for &lvl in &["L1", "L2", "L3", "L4", "L5"] {
                        let streams = &p.misa_streams[lvl].0;
                        let key_r =
                            format!("{wl_name}|misa77|{m_safety}|{m_simd}|zero-alloc|{lvl}");
                        g.bench_tagged(
                            format!("misa77_{lvl}"),
                            &[("op", "dec"), ("meta", key_r.as_str())],
                            move |b| {
                                let mut dst = pre_faulted_buf(max_dbuf);
                                let mut dec = warm_decompressor(streams, chunks, &mut dst);
                                b.iter(|| {
                                    let mut tot = 0usize;
                                    for (s, raw) in streams.iter().zip(chunks.iter()) {
                                        tot += dec
                                            .decompress(s, &mut dst[..raw.len()], Unstoppable)
                                            .map(|o| o.output_written)
                                            .unwrap_or(0);
                                    }
                                    tot
                                });
                            },
                        );

                        #[cfg(has_misa77_cpp)]
                        {
                            let key_c =
                                format!("{wl_name}|misa77-cpp|cpp-asm|avx2|zero-alloc|{lvl}");
                            g.bench_tagged(
                                format!("cpp_{lvl}"),
                                &[("op", "dec"), ("meta", key_c.as_str())],
                                move |b| {
                                    let mut dst = pre_faulted_buf(max_dbuf);
                                    b.iter(|| {
                                        let mut tot = 0u64;
                                        for (s, raw) in streams.iter().zip(chunks.iter()) {
                                            let cap = unsafe {
                                                misa77_cpp_decompressed_buffer_bound(
                                                    raw.len() as u64
                                                )
                                            };
                                            tot += unsafe {
                                                misa77_cpp_decompress(
                                                    s.as_ptr(),
                                                    s.len() as u64,
                                                    dst.as_mut_ptr(),
                                                    cap,
                                                )
                                            };
                                        }
                                        tot
                                    });
                                },
                            );
                        }
                    }
                }

                let lz4_s = &p.lz4_streams.0;
                let key_lz4 = format!("{wl_name}|lz4_flex|{l_safety}|portable|zero-alloc|block");
                g.bench_tagged(
                    format!("lz4_flex_{l_safety}"),
                    &[("op", "dec"), ("meta", key_lz4.as_str())],
                    move |b| {
                        let mut dst = pre_faulted_buf(max_dbuf);
                        b.iter(|| {
                            let mut tot = 0usize;
                            for (s, raw) in lz4_s.iter().zip(chunks.iter()) {
                                tot += decompress_into(s, &mut dst[..raw.len()]).unwrap_or(0);
                            }
                            tot
                        });
                    },
                );

                if !skip_zstd && !only_asm_and_lz4 {
                    for &zl in &[-3i32, -1, 1, 3] {
                        let zs = &p.zstd_streams[&zl].0;
                        let key_z = format!("{wl_name}|zstd|c|c-default|reused|L{zl}");
                        g.bench_tagged(
                            format!("zstd_L{zl}"),
                            &[("op", "dec"), ("meta", key_z.as_str())],
                            move |b| {
                                let mut dec = zstd::bulk::Decompressor::new().expect("zstd dec");
                                let mut dst = pre_faulted_buf(max_dbuf);
                                b.iter(|| {
                                    let mut tot = 0usize;
                                    for (s, raw) in zs.iter().zip(chunks.iter()) {
                                        tot += dec
                                            .decompress_to_buffer(s, &mut dst[..raw.len()])
                                            .unwrap_or(0);
                                    }
                                    tot
                                });
                            },
                        );
                    }
                }
            });

            // -----------------------------------------------------------------
            // DECODE GROUP 2: Heavy (0-alloc Rust & C++) + zstd L6
            // -----------------------------------------------------------------
            if !only_asm_and_lz4 {
                suite.group(format!("dec_heavy_{wl_name}"), |g| {
                    g.throughput(Throughput::Bytes(raw_bytes));
                    g.config()
                        .min_rounds(12)
                        .max_rounds(40)
                        .max_time(Duration::from_secs(4));

                    for &lvl in &["Heavy", "L6"] {
                        let streams = &p.misa_streams[lvl].0;
                        let key_r =
                            format!("{wl_name}|misa77|{m_safety}|{m_simd}|zero-alloc|{lvl}");
                        g.bench_tagged(
                            format!("misa77_{lvl}"),
                            &[("op", "dec"), ("meta", key_r.as_str())],
                            move |b| {
                                let mut dst = pre_faulted_buf(max_dbuf);
                                let mut dec = warm_decompressor(streams, chunks, &mut dst);
                                b.iter(|| {
                                    let mut tot = 0usize;
                                    for (s, raw) in streams.iter().zip(chunks.iter()) {
                                        tot += dec
                                            .decompress(s, &mut dst[..raw.len()], Unstoppable)
                                            .map(|o| o.output_written)
                                            .unwrap_or(0);
                                    }
                                    tot
                                });
                            },
                        );

                        #[cfg(has_misa77_cpp)]
                        {
                            let key_c =
                                format!("{wl_name}|misa77-cpp|cpp-asm|avx2|zero-alloc|{lvl}");
                            g.bench_tagged(
                                format!("cpp_{lvl}"),
                                &[("op", "dec"), ("meta", key_c.as_str())],
                                move |b| {
                                    let mut dst = pre_faulted_buf(max_dbuf);
                                    b.iter(|| {
                                        let mut tot = 0u64;
                                        for (s, raw) in streams.iter().zip(chunks.iter()) {
                                            let cap = unsafe {
                                                misa77_cpp_decompressed_buffer_bound(
                                                    raw.len() as u64
                                                )
                                            };
                                            tot += unsafe {
                                                misa77_cpp_decompress(
                                                    s.as_ptr(),
                                                    s.len() as u64,
                                                    dst.as_mut_ptr(),
                                                    cap,
                                                )
                                            };
                                        }
                                        tot
                                    });
                                },
                            );
                        }
                    }

                    if !skip_zstd {
                        let zs = &p.zstd_streams[&6].0;
                        let key_z = format!("{wl_name}|zstd|c|c-default|reused|L6");
                        g.bench_tagged(
                            "zstd_L6",
                            &[("op", "dec"), ("meta", key_z.as_str())],
                            move |b| {
                                let mut dec = zstd::bulk::Decompressor::new().expect("zstd dec");
                                let mut dst = pre_faulted_buf(max_dbuf);
                                b.iter(|| {
                                    let mut tot = 0usize;
                                    for (s, raw) in zs.iter().zip(chunks.iter()) {
                                        tot += dec
                                            .decompress_to_buffer(s, &mut dst[..raw.len()])
                                            .unwrap_or(0);
                                    }
                                    tot
                                });
                            },
                        );
                    }
                });
            }

            // -----------------------------------------------------------------
            // DECODE GROUP 3: Entropy (reused + equal-alloc oneshot vs C++ + zstd L12/L19)
            // -----------------------------------------------------------------
            suite.group(format!("dec_entropy_{wl_name}"), |g| {
                g.throughput(Throughput::Bytes(raw_bytes));
                g.config()
                    .min_rounds(12)
                    .max_rounds(40)
                    .max_time(Duration::from_secs(4));

                for &lvl in &["L11", "L12", "L13"] {
                    let streams = &p.misa_streams[lvl].0;

                    let key_r = format!("{wl_name}|misa77|{m_safety}|{m_simd}|reused|{lvl}");
                    g.bench_tagged(
                        format!("misa77_{lvl}_reused"),
                        &[("op", "dec"), ("meta", key_r.as_str())],
                        move |b| {
                            let mut dst = pre_faulted_buf(max_dbuf);
                            let mut dec = warm_decompressor(streams, chunks, &mut dst);
                            b.iter(|| {
                                let mut tot = 0usize;
                                for (s, raw) in streams.iter().zip(chunks.iter()) {
                                    tot += dec
                                        .decompress(s, &mut dst[..raw.len()], Unstoppable)
                                        .map(|o| o.output_written)
                                        .unwrap_or(0);
                                }
                                tot
                            });
                        },
                    );

                    let key_o = format!("{wl_name}|misa77|{m_safety}|{m_simd}|oneshot|{lvl}");
                    g.bench_tagged(
                        format!("misa77_{lvl}_oneshot"),
                        &[("op", "dec"), ("meta", key_o.as_str())],
                        move |b| {
                            let mut dst = pre_faulted_buf(max_dbuf);
                            b.iter(|| {
                                let mut tot = 0usize;
                                for (s, raw) in streams.iter().zip(chunks.iter()) {
                                    let mut dec = Decompressor::new();
                                    tot += dec
                                        .decompress(s, &mut dst[..raw.len()], Unstoppable)
                                        .map(|o| o.output_written)
                                        .unwrap_or(0);
                                }
                                tot
                            });
                        },
                    );

                    #[cfg(has_misa77_cpp)]
                    {
                        let key_c = format!("{wl_name}|misa77-cpp|cpp-asm|avx2|oneshot|{lvl}");
                        g.bench_tagged(
                            format!("cpp_{lvl}_oneshot"),
                            &[("op", "dec"), ("meta", key_c.as_str())],
                            move |b| {
                                let mut dst = pre_faulted_buf(max_dbuf);
                                b.iter(|| {
                                    let mut tot = 0u64;
                                    for (s, raw) in streams.iter().zip(chunks.iter()) {
                                        let cap = unsafe {
                                            misa77_cpp_decompressed_buffer_bound(raw.len() as u64)
                                        };
                                        tot += unsafe {
                                            misa77_cpp_decompress(
                                                s.as_ptr(),
                                                s.len() as u64,
                                                dst.as_mut_ptr(),
                                                cap,
                                            )
                                        };
                                    }
                                    tot
                                });
                            },
                        );
                    }
                }

                if !skip_zstd && !only_asm_and_lz4 {
                    for &zl in &[12i32, 19] {
                        let zs = &p.zstd_streams[&zl].0;
                        let key_z = format!("{wl_name}|zstd|c|c-default|reused|L{zl}");
                        g.bench_tagged(
                            format!("zstd_L{zl}"),
                            &[("op", "dec"), ("meta", key_z.as_str())],
                            move |b| {
                                let mut dec = zstd::bulk::Decompressor::new().expect("zstd dec");
                                let mut dst = pre_faulted_buf(max_dbuf);
                                b.iter(|| {
                                    let mut tot = 0usize;
                                    for (s, raw) in zs.iter().zip(chunks.iter()) {
                                        tot += dec
                                            .decompress_to_buffer(s, &mut dst[..raw.len()])
                                            .unwrap_or(0);
                                    }
                                    tot
                                });
                            },
                        );
                    }
                }
            });
        }
    });

    result.print_report();

    if let Some(ref sp) = snapshot_path {
        if let Some(parent) = Path::new(sp).parent() {
            fs::create_dir_all(parent).ok();
        }
        result
            .save_snapshot(sp)
            .unwrap_or_else(|e| panic!("save_snapshot({sp}): {e}"));
        eprintln!("Saved zenbench snapshot -> {sp}");
    }

    if let Some(ref jp) = save_json_path {
        if let Some(parent) = Path::new(jp).parent() {
            fs::create_dir_all(parent).ok();
        }
        result
            .save(jp)
            .unwrap_or_else(|e| panic!("save({jp}): {e}"));
        eprintln!("Saved full zenbench JSON -> {jp}");
    }

    // Collect per-(op, meta_key) zenbench stats for tidy chart-ready CSV export.
    let mut enc_timings: BTreeMap<String, TimingEntry> = BTreeMap::new();
    let mut dec_timings: BTreeMap<String, TimingEntry> = BTreeMap::new();

    for cmp in &result.comparisons {
        for bench in &cmp.benchmarks {
            let Some(op) = bench.tag("op") else { continue };
            let Some(meta_key) = bench.tag("meta") else {
                continue;
            };
            let Some(meta) = meta_map.get(meta_key) else {
                continue;
            };
            let median_mb_s = ns_to_mb_s(meta.raw_bytes, bench.summary.median);
            let ci_mb_s = if let Some(ref ci) = bench.mean_ci {
                let lo_mb = ns_to_mb_s(meta.raw_bytes, ci.upper);
                let hi_mb = ns_to_mb_s(meta.raw_bytes, ci.lower);
                (hi_mb - lo_mb).abs() * 0.5
            } else {
                0.0
            };
            let entry = TimingEntry {
                median_mb_s,
                ci_mb_s,
                rounds: bench.summary.n,
            };
            if op == "enc" {
                enc_timings.insert(meta_key.to_string(), entry);
            } else if op == "dec" {
                dec_timings.insert(meta_key.to_string(), entry);
            }
        }
    }

    if let Some(ref csv_path) = pareto_csv {
        if let Some(parent) = Path::new(csv_path).parent() {
            fs::create_dir_all(parent).ok();
        }
        let exists = Path::new(csv_path).exists();
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(csv_path)
            .unwrap_or_else(|e| panic!("open {csv_path}: {e}"));
        if !exists {
            writeln!(
                f,
                "workload,profile,codec,safety,simd,alloc_mode,level,raw_bytes,compressed_bytes,ratio,factor,encode_median_mb_s,encode_ci_mb_s,encode_rounds,decode_median_mb_s,decode_ci_mb_s,decode_rounds"
            )
            .unwrap();
        }
        let mut keys: Vec<&String> = enc_timings.keys().chain(dec_timings.keys()).collect();
        keys.sort();
        keys.dedup();
        for key in keys {
            let meta = &meta_map[key];
            let ratio = meta.compressed_bytes as f64 / meta.raw_bytes as f64;
            let factor = meta.raw_bytes as f64 / meta.compressed_bytes as f64;
            let (em, eci, er) = match enc_timings.get(key) {
                Some(t) => (
                    format!("{:.2}", t.median_mb_s),
                    format!("{:.2}", t.ci_mb_s),
                    t.rounds.to_string(),
                ),
                None => (String::new(), String::new(), String::new()),
            };
            let (dm, dci, dr) = match dec_timings.get(key) {
                Some(t) => (
                    format!("{:.2}", t.median_mb_s),
                    format!("{:.2}", t.ci_mb_s),
                    t.rounds.to_string(),
                ),
                None => (String::new(), String::new(), String::new()),
            };
            writeln!(
                f,
                "{},{},{},{},{},{},{},{},{},{:.5},{:.4},{},{},{},{},{},{}",
                meta.workload,
                profile,
                meta.codec,
                meta.safety,
                meta.simd,
                meta.alloc_mode,
                meta.level,
                meta.raw_bytes,
                meta.compressed_bytes,
                ratio,
                factor,
                em,
                eci,
                er,
                dm,
                dci,
                dr
            )
            .unwrap();
        }
        eprintln!("Appended tidy chart rows -> {csv_path}");
    }
}
