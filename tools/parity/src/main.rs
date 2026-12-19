//! Bidirectional differential parity suite against upstream C++ `libmisa77.a`
//! (misa77 v0.9.0, commit `8d437fe4222ea83d3cccfd14067d209139ceb679`).
//!
//! Verifies across all 9 upstream compression levels (`L1–L6`, `L11–L13`) plus
//! Rust-only fast `Heavy` and hundreds of deterministic boundary, multi-block,
//! strided/DELTA, RLE, text, incompressible, and mutated-stream cases:
//! 1. Upstream C++ compress -> Rust `Decompressor` decode == exact input bytes.
//! 2. Rust `Compressor` compress -> Upstream C++ `misa77::decompress` == exact input bytes.
//! 3. Rust `Compressor` compress -> Rust `Decompressor` (exact output cap check).
//! 4. Compressed-byte & total-size ratio parity vs upstream C++ across every level.
//! 5. Adversarial truncation, trailing-byte, and bit-flip refusal checks.

use misa77::{CompressionError, CompressionMode, Compressor, Decompressor, Unstoppable};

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

const CPP_ERROR: u64 = 0;

struct Case {
    name: String,
    data: Vec<u8>,
}

fn next_u64(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *state
}

fn gen_random(len: usize, seed: u64) -> Vec<u8> {
    let mut st = seed;
    let mut out = vec![0u8; len];
    for chunk in out.chunks_mut(8) {
        let v = next_u64(&mut st).to_le_bytes();
        let n = chunk.len();
        chunk.copy_from_slice(&v[..n]);
    }
    out
}

fn gen_structured_text(len: usize, seed: u64) -> Vec<u8> {
    let phrases: &[&[u8]] = &[
        b"{\"id\":1042,\"codec\":\"misa77\",\"format\":\"entropy\",\"ok\":true}\n",
        b"The quick brown fox jumps over the lazy dog; pack my box with five dozen liquor jugs.\n",
        b"fn decode_block(src: &[u8], dst: &mut [u8]) -> Result<usize, DecompressionError> {\n",
        b"    <record status=\"verified\" stride=\"4\" delta=\"enabled\">0123456789abcdef</record>\n",
        b"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaabbbbbbbbbbbbbbbbccccccccccccccccdddddddd\n",
    ];
    let mut st = seed;
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let p = phrases[(next_u64(&mut st) as usize) % phrases.len()];
        let take = (len - out.len()).min(p.len());
        out.extend_from_slice(&p[..take]);
        if out.len() < len && (next_u64(&mut st) & 3) == 0 {
            out.push(((next_u64(&mut st) % 94) + 32) as u8);
        }
    }
    out
}

fn gen_strided_plane(len: usize, stride: usize, seed: u64) -> Vec<u8> {
    let mut st = seed;
    let mut out = vec![0u8; len];
    let mut row = vec![0u8; stride.max(1)];
    for (i, b) in row.iter_mut().enumerate() {
        *b = ((i * 29 + 11) & 0xFF) as u8;
    }
    for (i, dst) in out.iter_mut().enumerate() {
        let lane = i % row.len();
        let step = ((next_u64(&mut st) & 7) as u8).wrapping_sub(3);
        // Smooth gradient with occasional small deltas to trigger SUB and DELTA cells
        let delta = if (next_u64(&mut st) & 15) == 0 {
            step
        } else {
            1
        };
        row[lane] = row[lane].wrapping_add(delta);
        *dst = row[lane];
    }
    out
}

fn gen_indexed_sparse(len: usize, seed: u64) -> Vec<u8> {
    let mut st = seed;
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let val = match next_u64(&mut st) % 10 {
            0..=5 => 0u8,
            6..=7 => 1u8,
            8 => 255u8,
            _ => (next_u64(&mut st) & 0x1F) as u8,
        };
        let run = ((next_u64(&mut st) % 48) + 1) as usize;
        let take = run.min(len - out.len());
        out.resize(out.len() + take, val);
    }
    out
}

fn gen_mixed_multiblock(len: usize, seed: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    let mut seg = 0usize;
    while out.len() < len {
        let chunk_len = (len - out.len()).min(70_000);
        let part = match seg % 4 {
            0 => gen_structured_text(chunk_len, seed ^ (seg as u64)),
            1 => gen_random(chunk_len, seed.wrapping_add(seg as u64 * 17)),
            2 => gen_strided_plane(chunk_len, 4, seed.wrapping_add(seg as u64 * 31)),
            _ => gen_indexed_sparse(chunk_len, seed.wrapping_add(seg as u64 * 53)),
        };
        out.extend_from_slice(&part);
        seg += 1;
    }
    out
}

fn gen_far_distance_matches(len: usize) -> Vec<u8> {
    let mut out = gen_random(len, 0xCAFE_BABE_1234_5678);
    // Inject exact 64-byte matches at distances ~65,000 (near Light 16-bit limit)
    // and ~130,000 (Heavy/Entropy 3-byte offset range).
    if len > 70_000 {
        let src = out[1000..1064].to_vec();
        out[66_000..66_064].copy_from_slice(&src);
    }
    if len > 140_000 {
        let src = out[2000..2128].to_vec();
        out[132_000..132_128].copy_from_slice(&src);
    }
    out
}

fn build_cases() -> Vec<Case> {
    let mut cases = Vec::new();

    // 1. Small & exact cutoffs (0..=165 covers <=32 Light/Heavy and <=128 Entropy small modes)
    let small_lens: Vec<usize> = (0..=40)
        .chain([48, 63, 64, 65, 96, 126, 127, 128, 129, 130, 144, 160, 165])
        .collect();
    for len in small_lens {
        cases.push(Case {
            name: format!("zero_{len}"),
            data: vec![0u8; len],
        });
        cases.push(Case {
            name: format!("seq_{len}"),
            data: (0..len).map(|i| (i * 13 + 7) as u8).collect(),
        });
        cases.push(Case {
            name: format!("rand_{len}"),
            data: gen_random(len, 0x1000 + len as u64),
        });
    }

    // 2. Exact block / cell / window boundaries
    for &len in &[
        512, 4095, 4096, 4097, 8192, 65535, 65536, 65537, 262143, 262144, 262145,
    ] {
        cases.push(Case {
            name: format!("text_{len}"),
            data: gen_structured_text(len, 0x2000 + len as u64),
        });
    }

    // 3. Strided planes exercising SUB and DELTA cell strides (1..=32)
    for &stride in &[1usize, 2, 3, 4, 8, 12, 16, 24, 32] {
        cases.push(Case {
            name: format!("plane_s{stride}_32k"),
            data: gen_strided_plane(32_768, stride, 0x3000 + stride as u64),
        });
    }

    // 4. Larger diverse payloads (including multi-block Entropy > 256 KiB and Heavy 0x01 > 256 KiB)
    cases.push(Case {
        name: "zeros_300k".into(),
        data: vec![0x5Au8; 300_000],
    });
    cases.push(Case {
        name: "random_incompressible_300k".into(),
        data: gen_random(300_000, 0x4001),
    });
    cases.push(Case {
        name: "indexed_sparse_300k".into(),
        data: gen_indexed_sparse(300_000, 0x4002),
    });
    cases.push(Case {
        name: "mixed_multiblock_600k".into(),
        data: gen_mixed_multiblock(600_000, 0x4003),
    });
    cases.push(Case {
        name: "far_distances_160k".into(),
        data: gen_far_distance_matches(160_000),
    });
    cases.push(Case {
        name: "plane_s4_300k".into(),
        data: gen_strided_plane(300_000, 4, 0x4004),
    });

    cases
}

fn cpp_compress(input: &[u8], level: i8) -> Vec<u8> {
    let cap = unsafe { misa77_cpp_compress_bound(input.len() as u64, level) } as usize;
    let mut dst = vec![0u8; cap.max(1)];
    let n = unsafe {
        misa77_cpp_compress(
            input.as_ptr(),
            input.len() as u64,
            dst.as_mut_ptr(),
            cap as u64,
            level,
        )
    };
    assert!(
        n != CPP_ERROR,
        "upstream C++ compress failed for len={} level={level}",
        input.len()
    );
    dst.truncate(n as usize);
    dst
}

fn cpp_decompress(stream: &[u8], expected_len: usize) -> Option<Vec<u8>> {
    let cap = unsafe { misa77_cpp_decompressed_buffer_bound(expected_len as u64) } as usize;
    let mut dst = vec![0u8; cap.max(1)];
    let n = unsafe {
        misa77_cpp_decompress(
            stream.as_ptr(),
            stream.len() as u64,
            dst.as_mut_ptr(),
            cap as u64,
        )
    };
    if expected_len > 0 && n == CPP_ERROR {
        return None;
    }
    if expected_len == 0 && n != 0 {
        return None;
    }
    if n as usize != expected_len {
        return None;
    }
    dst.truncate(expected_len);
    Some(dst)
}

fn run_mutation_checks(valid_streams: &[(String, Vec<u8>, usize)], dec: &mut Decompressor) {
    let mut total_mutations = 0usize;
    let mut rust_accepted = 0usize;

    for (label, stream, raw_len) in valid_streams {
        // 1. Every single-byte truncation near start and end must be rejected by Rust without panicking.
        let mut trunc_points: Vec<usize> = (0..stream.len().min(24)).collect();
        if stream.len() > 24 {
            trunc_points.extend(stream.len().saturating_sub(24)..stream.len());
        }
        trunc_points.sort_unstable();
        trunc_points.dedup();
        for t in trunc_points {
            total_mutations += 1;
            let mut out = vec![0u8; *raw_len];
            let res = dec.decompress(&stream[..t], &mut out, Unstoppable);
            assert!(
                res.is_err(),
                "Rust accepted truncated stream {label} ({t}/{} bytes)!",
                stream.len()
            );
        }

        // 2. Trailing garbage bytes must ALWAYS be rejected by Rust.
        for extra in [1usize, 2, 8] {
            total_mutations += 1;
            let mut with_tail = stream.clone();
            with_tail.resize(stream.len() + extra, 0xA5);
            let mut out = vec![0u8; *raw_len];
            let res = dec.decompress(&with_tail, &mut out, Unstoppable);
            assert!(
                res.is_err(),
                "Rust accepted trailing garbage (+{extra}B) on {label}!"
            );
        }

        // 3. Deterministic bit flips across header and payload: Rust must never panic,
        // and if both Rust and C++ accept a mutated stream, their output bytes must agree.
        let mut st = 0xDEAD_BEEF_0001u64 ^ (stream.len() as u64);
        let flips = stream.len().min(64);
        for f in 0..flips {
            total_mutations += 1;
            let pos = if f < 8 {
                f
            } else {
                (next_u64(&mut st) as usize) % stream.len()
            };
            let bit = 1u8 << ((next_u64(&mut st) as u8) & 7);
            let mut bad = stream.clone();
            bad[pos] ^= bit;

            // Cap output allocation at 4 MiB so header flips claiming huge sizes fail cleanly.
            let mut bounded_dec = Decompressor::new().with_max_output_size(Some(4 * 1024 * 1024));
            if let Ok(rust_out) = bounded_dec.decompress_to_vec(&bad, Unstoppable) {
                rust_accepted += 1;
                if let Some(cpp_out) = cpp_decompress(&bad, rust_out.len()) {
                    assert_eq!(
                        rust_out, cpp_out,
                        "bit-flip divergence on {label} at byte {pos} bit {bit:#x}"
                    );
                }
            }
        }
    }

    println!(
        "Mutation parity: {total_mutations} adversarial streams checked, 0 panics, 0 truncation/trailing leaks, {rust_accepted} mutated-valid checked vs C++"
    );
}

fn main() {
    let mode_tag = if cfg!(feature = "misa77-asm") {
        "unsafe-asm (__asm-commands)"
    } else {
        "forbid-unsafe (safe Rust)"
    };
    println!("=== misa77 upstream C++ v0.9.0 bidirectional parity ({mode_tag}) ===");

    let cases = build_cases();
    let total_raw: u64 = cases.iter().map(|c| c.data.len() as u64).sum();
    println!(
        "Corpus: {} deterministic cases ({:.2} MiB total raw)",
        cases.len(),
        total_raw as f64 / (1024.0 * 1024.0)
    );

    let x86 = cfg!(target_arch = "x86_64");
    let upstream_levels: &[(i8, CompressionMode, bool)] = &[
        (1, CompressionMode::LightFast, true),
        (2, CompressionMode::LightSwift, true),
        (3, CompressionMode::LightBalanced, true),
        (4, CompressionMode::LightKeen, true),
        (5, CompressionMode::LightOptimal, true),
        (6, CompressionMode::HeavyOptimal, false),
        (11, CompressionMode::EntropyFast, x86),
        (12, CompressionMode::EntropyBalanced, x86),
        (13, CompressionMode::EntropyOptimal, x86),
    ];

    let mut dec = Decompressor::new();
    let mut mutation_seeds: Vec<(String, Vec<u8>, usize)> = Vec::new();
    let mut total_streams_verified = 0usize;

    for &(lvl, mode, expect_exact_bytes) in upstream_levels {
        let mut comp = Compressor::new().with_mode(mode);
        let mut cpp_total = 0u64;
        let mut rust_total = 0u64;
        let mut exact_matches = 0usize;

        for c in &cases {
            // 1. Upstream C++ compress -> Rust decode (exact)
            let cpp_stream = cpp_compress(&c.data, lvl);
            cpp_total += cpp_stream.len() as u64;

            let mut rust_out = vec![0xCCu8; c.data.len()];
            let outcome = dec
                .decompress(&cpp_stream, &mut rust_out, Unstoppable)
                .unwrap_or_else(|e| {
                    panic!(
                        "Rust failed to decode C++ L{lvl} stream for '{}' ({} B -> {} B): {e}",
                        c.name,
                        c.data.len(),
                        cpp_stream.len()
                    )
                });
            assert_eq!(outcome.input_consumed, cpp_stream.len());
            assert_eq!(outcome.output_written, c.data.len());
            assert_eq!(
                rust_out, c.data,
                "Rust decode mismatch on C++ L{lvl} stream for '{}'",
                c.name
            );
            total_streams_verified += 1;

            // Keep representative streams across Light, Heavy (0x05 + 0x01), and Entropy for mutation testing
            if matches!(lvl, 1 | 3 | 6 | 11 | 13)
                && matches!(
                    c.name.as_str(),
                    "text_4096" | "plane_s4_32k" | "text_262145" | "mixed_multiblock_600k"
                )
            {
                mutation_seeds.push((
                    format!("L{lvl}:{}", c.name),
                    cpp_stream.clone(),
                    c.data.len(),
                ));
            }

            // 2. Rust compress -> C++ decode AND Rust decode (exact)
            let bound = comp.bound(c.data.len());
            let mut rust_buf = vec![0u8; bound];
            let rust_len = comp
                .compress(&c.data, &mut rust_buf, Unstoppable)
                .unwrap_or_else(|e| panic!("Rust compress L{lvl} failed for '{}': {e}", c.name));
            let rust_stream = &rust_buf[..rust_len];
            rust_total += rust_len as u64;

            if rust_stream == cpp_stream.as_slice() {
                exact_matches += 1;
            }
            if expect_exact_bytes {
                assert_eq!(
                    rust_stream,
                    cpp_stream.as_slice(),
                    "expected byte-identical L{lvl} encoding vs C++ on '{}'",
                    c.name
                );
            }

            let cpp_out = cpp_decompress(rust_stream, c.data.len()).unwrap_or_else(|| {
                panic!(
                    "Upstream C++ rejected Rust L{lvl} stream for '{}' ({} B -> {} B)",
                    c.name,
                    c.data.len(),
                    rust_len
                )
            });
            assert_eq!(
                cpp_out, c.data,
                "Upstream C++ decoded wrong bytes for Rust L{lvl} stream on '{}'",
                c.name
            );
            total_streams_verified += 1;

            // 3. Rust self-decode + exact-size output buffer check on a representative subset
            let mut self_out = vec![0x55u8; c.data.len()];
            let self_res = dec
                .decompress(rust_stream, &mut self_out, Unstoppable)
                .expect("Rust self-decode failed");
            assert_eq!(self_res.output_written, c.data.len());
            assert_eq!(self_out, c.data);

            if c.data.len() <= 65_537 && rust_len > 0 {
                let mut exact_cbuf = vec![0xAAu8; rust_len];
                let n2 = comp
                    .compress(&c.data, &mut exact_cbuf, Unstoppable)
                    .expect("exact-size dst compress failed");
                assert_eq!(n2, rust_len);
                assert_eq!(&exact_cbuf[..n2], rust_stream);

                let mut short_cbuf = vec![0u8; rust_len - 1];
                assert_eq!(
                    comp.compress(&c.data, &mut short_cbuf, Unstoppable),
                    Err(CompressionError::InsufficientSpace)
                );
            }
        }

        let delta_pct = 100.0 * (rust_total as f64 - cpp_total as f64) / (cpp_total as f64);
        println!(
            "  L{lvl:<2} ({mode:?}): {}/{} exact-byte | C++={} B, Rust={} B (delta {:+.4}%)",
            exact_matches,
            cases.len(),
            cpp_total,
            rust_total,
            delta_pct
        );

        // Strict compression-ratio regression guard across every level!
        assert!(
            delta_pct.abs() <= 0.15,
            "L{lvl} compressed-size delta vs C++ exceeded 0.15%: {delta_pct:+.4}%"
        );
    }

    // 4. Rust-only fast Heavy mode -> Upstream C++ decode parity (both 0x05 <=256K and 0x01 >256K)
    let mut heavy_comp = Compressor::new().with_mode(CompressionMode::Heavy);
    let mut heavy_total = 0u64;
    for c in &cases {
        let rust_stream = heavy_comp
            .compress_to_vec(&c.data, Unstoppable)
            .expect("Rust Heavy compress failed");
        heavy_total += rust_stream.len() as u64;
        let cpp_out = cpp_decompress(&rust_stream, c.data.len())
            .unwrap_or_else(|| panic!("Upstream C++ rejected Rust Heavy stream on '{}'", c.name));
        assert_eq!(cpp_out, c.data, "C++ Heavy decode mismatch on '{}'", c.name);
        let self_out = dec
            .decompress_to_vec(&rust_stream, Unstoppable)
            .expect("Rust Heavy self-decode failed");
        assert_eq!(self_out, c.data);
        total_streams_verified += 1;
    }
    println!(
        "  Heavy (fast): {}/{} decoded byte-exact by upstream C++ (total={} B)",
        cases.len(),
        cases.len(),
        heavy_total
    );

    // 5. Adversarial mutation & refusal checks
    run_mutation_checks(&mutation_seeds, &mut dec);

    println!(
        "=== PASS: {total_streams_verified} bidirectional C++<->Rust streams verified byte-exact ==="
    );
}
