# <img src="https://raw.githubusercontent.com/imazen/misa77/main/assets/icon.svg" width="32" height="32" align="absmiddle" alt=""> misa77

<!-- crates.io:skip-start -->
[![MSRV](https://img.shields.io/badge/MSRV-1.89-52525b?style=flat-square)](https://github.com/imazen/misa77/blob/main/Cargo.toml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0-0f766e?style=flat-square)](#license--attribution)
<!-- crates.io:skip-end -->

Pure-Rust lossless decompression and compression for all three [misa77](https://github.com/welcome-to-the-sunny-side/misa77) v0.9.0 stream formats (**Light**, **Heavy**, and **Entropy**), built for fast, memory-safe decoding on read-heavy workloads.

`no_std` (zero-alloc Light & Heavy decode) · `#![forbid(unsafe_code)]` default · MSRV 1.89 · x86-64 (AVX2 / optional AVX-512) / aarch64 (NEON) / wasm32 SIMD · `enough::Stop` cancellation · MIT OR Apache-2.0

## Quick start

```toml
[dependencies]
misa77 = "0.2.0"
```

One-shot compression and bomb-safe bounded decompression (`compress` / `alloc`, default-enabled):

```rust
use misa77::CompressionMode;

let data = b"Hello, misa77! Hello, misa77! Hello, misa77!";
let compressed = misa77::compress(data, CompressionMode::LightBalanced).unwrap();
let restored = misa77::decompress(&compressed, 64 * 1024).unwrap();
assert_eq!(restored, data);
```

Reuse a [`Compressor`](https://docs.rs/misa77/latest/misa77/struct.Compressor.html) and [`Decompressor`](https://docs.rs/misa77/latest/misa77/struct.Decompressor.html) across payloads for zero-allocation Light/Heavy decoding and amortized scratch reuse on Entropy and encoding:

```rust
use misa77::{CompressionMode, Compressor, Decompressor, Unstoppable};

let data = b"Hello, misa77! Hello, misa77! Hello, misa77!";

let mut compressor = Compressor::new().with_mode(CompressionMode::EntropyBalanced);
let mut compressed = vec![0u8; compressor.bound(data.len())];
let csize = compressor.compress(data, &mut compressed, Unstoppable).unwrap();

let mut decompressor = Decompressor::new().with_max_output_size(Some(64 * 1024));
let mut output = vec![0u8; data.len()];
let outcome = decompressor
    .decompress(&compressed[..csize], &mut output, Unstoppable)
    .unwrap();
assert_eq!(outcome.input_consumed, csize);
assert_eq!(&output[..outcome.output_written], data);
```

## Status

- **Preview (pre-1.0 evolving API):** Rust and upstream C++ misa77 v0.9.0 decode each other's streams byte for byte across all nine upstream levels (`1..=6`, `11..=13`). Upstream C++ also decodes output from the Rust-only greedy `Heavy` mode. See [CHANGELOG.md](https://github.com/imazen/misa77/blob/main/CHANGELOG.md).
- **Not yet supported:**
  - Incremental `std::io::Read` / `std::io::Write` streaming APIs (current API is buffer-to-buffer).
  - Built-in multi-threaded single-stream compression (both `Compressor` and `Decompressor` are `Send + Sync` so callers can parallelize across independent payloads).
  - Continuous `cargo-fuzz` harness (targeted malformed-input and boundary tests are included in the test suite).

## Where misa77 fits

`misa77` occupies a distinct region of the **Decode Speed × Compressed Size** Pareto front — delivering multi-GB/s decoding in pure `#![forbid(unsafe_code)]` Rust (`4.6–16.2 GB/s` on x86-64 Zen 4; `4.5–27.3 GB/s` on ARM64 Apple Silicon across Entropy, Heavy, and Light) at sizes tighter than LZ4 — in exchange for slower encoding than [`zstd`](https://crates.io/crates/zstd) and [`lz4_flex`](https://crates.io/crates/lz4_flex). The historical Heavy figures use the fixed-window decoder.

- **Great fit:** Read-heavy caches, immutable assets, image/tile planes, IPC payloads decoded many times, or anywhere decompression latency and memory safety matter most (past roughly 8–20 reads per write, faster decode repays the encode cost).
- **Prefer peers when:** Write-once/read-once streaming or maximum encode throughput is the bottleneck (`lz4_flex` and `zstd` fast levels excel at Encode Speed × Size), or when standard framing interoperability (`zstd` RFC 8878 / `zenflate` gzip/zlib) is required.

<!-- crates.io:skip-start -->
## Benchmarks

Measured with paired interleaved [`zenbench`](https://github.com/imazen/zenbench) runs on Linux x86-64 (Ryzen 9 7900X, pinned core, pre-faulted buffers, equal-allocation arms, no `-C target-cpu=native`), comparing pure-Rust `misa77` (safe Rust and opt-in x86-64 assembly) against upstream C++ `libmisa77.a` v0.9.0, `lz4_flex` `0.14.2`, and C `libzstd` `1.6.0` (including fast levels `-3` and `-1`). The Heavy results use the fixed-window decoder.

![Linked-axis Decode vs Encode Pareto comparison colored by safety level showing misa77 owning the high-speed Decode x Size Pareto frontier while zstd and lz4_flex lead Encode x Size](https://raw.githubusercontent.com/imazen/misa77/main/benchmarks/charts/pareto_tradeoff.svg)

- **Decode × Size Pareto front (x86-64):** Pure `#![forbid(unsafe_code)]` `misa77` reaches `4.6–14.8 GB/s` on Silesia (`32.5–45.9%` ratio) and `7.5–16.2 GB/s` on real image planes (`12.8–22.0%` ratio) — 2.5–5.4× faster decode than `lz4_flex` and `zstd` (`-3..19`) at matched or tighter sizes.
- **Decode × Size Pareto front (ARM64 NEON, added in `0.1.2`):** Pure `#![forbid(unsafe_code)]` NEON Entropy kernels deliver `3.7–4.1 GiB/s` aggregate decode on mixed scientific/Parquet/stats payloads (`1.8–2.3×` over `0.1.0`, up to `3.45×` on stride-2 DELTA streams and `11.8 GiB/s` on Arrow IPC), alongside `18–27 GB/s` on Light and Heavy.
- **Encode × Size Pareto front:** `zstd` (`-3..19`, `676–1810 MB/s`) and `lz4_flex` (`893–2349 MB/s`) lead encode throughput; `misa77` safe Rust achieves `85–105%` of upstream C++ `libmisa77.a` encode speed (`L1–L6`).

Full methodology, pinned peer versions, raw CSV/JSON data, and additional charts (operating quadrants, read-heavy breakeven curves, and safety/allocation parity vs C++) live in **[benchmarks/README.md](https://github.com/imazen/misa77/blob/main/benchmarks/README.md)**.
<!-- crates.io:skip-end -->

## Supported formats & compression modes

`Decompressor::decompress` automatically inspects the 8-byte outer header and dispatches to the right decoder:

| Format | Tag | Upstream levels | Decompress | Heap scratch (decode) |
|--------|-----|-----------------|------------|----------------------:|
| **Light** | `0x00` | 1–5 (pure LZ) | `no_std`, zero `alloc` | 0 B |
| **Heavy** | `0x01` / `0x05` | 6 (pure LZ codebook) | `no_std`, zero `alloc` | 0 B |
| **Entropy** | `0x02` | 11–13 (LZ + 12-lane Huffman + SUB/DELTA) | `decode-entropy` (supports `no_std`) | ≤ ~1 MiB |

Select a mode with `Compressor::with_mode(CompressionMode::...)` or by upstream level with `Compressor::with_level(level)` (`1..=6`, `11..=13`):

| Mode | Level | Format | Strategy |
|------|------:|--------|----------|
| `LightFast` | 1 | Light | Single-slot 6-byte hash, stride-2 probing |
| `LightSwift` | 2 | Light | Dual 6-byte + half-density 4-byte hash |
| `LightBalanced` | 3 | Light | 16-slot SIMD tagged cache-line ring |
| `LightKeen` | 4 | Light | 20-slot ring + lazy lookahead |
| `LightOptimal` | 5 | Light | SAIS suffix array + 3-level liveset + exact DP |
| `Heavy` | — | Heavy | Fast greedy codebook encoder (Rust-only fast tier) |
| `HeavyOptimal` | 6 | Heavy | SAIS + 3-window liveset + shift-dominance DP |
| `EntropyFast` | 11 | Entropy | 3-table SIMD hash + lookahead + SUB + 12-lane Huffman |
| `EntropyBalanced` (default) | 12 | Entropy | 4-table SIMD hash + 2-arrival SIMD DP + SUB |
| `EntropyOptimal` | 13 | Entropy | 8-way BST + per-cell DELTA + 3-arrival SIMD DP |

## Bounded memory, safety & cancellation

- **Safe Rust by default:** `#![forbid(unsafe_code)]` across the entire crate unless opt-in experimental x86-64 measurement features (`__unchecked`, `__asm`, `__asm-commands`) are enabled. Enabling `forbid-unsafe` unconditionally restores `#![forbid(unsafe_code)]` even under Cargo feature unification.
- **Decompression bomb protection:** `misa77::decompress(src, max_bytes)` and `Decompressor::with_max_output_size(Some(limit))` reject oversized headers for enabled formats with `DecompressionError::OutputLimitExceeded` before allocating scratch or touching the output buffer.
- **Exact malformed-input refusal:** Truncated streams, trailing garbage, reserved header bits, invalid match lengths/distances, bad Huffman tables, invalid flag bitmaps/padding, and out-of-range SUB/DELTA references return typed `#[non_exhaustive]` errors without panicking.
- **Cooperative cancellation:** Every `Compressor` and `Decompressor` method accepts an [`enough::Stop`](https://crates.io/crates/enough) token (pass `Unstoppable` for zero-cost no-op checks).

## Feature flags

| Feature | Default | Effect |
|---------|:-------:|--------|
| `std` | yes | Standard library integration (implies `alloc`) |
| `alloc` | yes | `decompress` and `decompress_to_vec` |
| `decode-entropy` | yes | Decode Entropy streams (implies `alloc`) |
| `compress` | yes | `Compressor`, `CompressionMode`, and `compress` (implies `alloc`) |
| `simd` | yes | AVX2, NEON, and Wasm `simd128` kernels via `archmage` |
| `avx512` | no | Runtime-dispatched AVX-512 for Light and Entropy encoding and Entropy decoding (implies `simd`) |
| `heavy-batched` | no | Eight-token Heavy decode loop shared by both codebooks |
| `heavy-windowed` | no | Specialized Heavy fixed-window loops (implies `heavy-batched`) |
| `__unchecked` | no | Experimental x86-64 bounds-check-elided Entropy paths (implies `decode-entropy`, `simd`) |
| `__asm` | no | Experimental x86-64 naked-asm 12-lane Huffman kernel (implies `__unchecked`) |
| `__asm-commands` | no | Experimental x86-64 naked-asm Entropy command-replay kernels (implies `__asm`) |
| `forbid-unsafe` | no | Overrides `__unchecked`/`__asm`/`__asm-commands` and restores `#![forbid(unsafe_code)]` |

Default builds keep SIMD enabled, including runtime AVX2 detection on x86-64.
Add `features = ["avx512"]` to restore the AVX-512 kernels enabled by default
in 0.2. They increase encoder code size and do not accelerate Light or Heavy
decoding.

Use the default single-token Heavy loop for the smallest linked code. Enable
`heavy-batched` for faster decode with a small code-size increase, or
`heavy-windowed` for the fixed-window fast paths. All three tiers decode
both Heavy codebooks and HeavyOptimal output without heap allocation.
Enable `heavy-windowed` when upgrading from 0.1 if you want the fixed-window
decode path used by that release.

The experimental 0.1 feature names `unchecked`, `asm`, and `asm-commands`
now have the `__` prefix. For example, use `__asm-commands` in Cargo feature lists.

### Choosing a decoder

Default builds decode all three formats. **Upgrading from 0.2 with defaults
disabled?** Add `decode-entropy` if you read Entropy streams. Previously,
`alloc`, `std` or `compress` would pull in that decoder. Without it,
`parse_header` still identifies Entropy and decoding returns
`UnsupportedFormat(StreamFormat::Entropy)` before allocating output.

With `default-features = false`, choose the Cargo features you need.

| Use case | Features |
|---|---|
| Light and Heavy in `no_std`, caller-provided buffer | `[]` |
| Light and Heavy with runtime SIMD detection on x86-64 | `["std", "simd"]` |
| All formats in `no_std` with an allocator | `["decode-entropy"]` |
| All encoders and decoders with runtime SIMD detection | `["std", "simd", "compress", "decode-entropy"]` |

`compress` enables every encoder. The default compression mode produces
Entropy streams, so include `decode-entropy` to read them back or select
a Light or Heavy mode. For Wasm SIMD, enable `simd` and target `+simd128`.

### Production Supply Chain

- **Always (`--no-default-features`):** [`enough`](https://crates.io/crates/enough) (`0.4`, Imazen zero-dep cooperative cancellation trait; `#![forbid(unsafe_code)]`).
- **Optional (`alloc`, default on):** [`bytemuck`](https://crates.io/crates/bytemuck) (`1.25`, widely audited zero-dependency fallible allocation helpers via `extern_crate_alloc`).
- **Optional (`simd` on by default, `avx512` opt-in):** [`archmage`](https://crates.io/crates/archmage) (`0.9`, Imazen token-gated runtime SIMD dispatch; never exposed in `misa77`'s public API).
- Zero C/C++ dependencies, zero build scripts, and zero third-party compression crates in `[dependencies]`.

## Minimum supported Rust version

`misa77` requires Rust **1.89** or newer (edition 2024). Bumping MSRV is treated as a minor-version change while pre-1.0.

## AI-Generated Code Notice

Developed with AI coding assistance. Not all code has been manually line-reviewed; review critical paths before production use.

## License & Attribution

The Light, Heavy, and Entropy wire formats, codebooks, 12-lane Huffman framing, and encoder/decoder algorithms are a pure-Rust port and adaptation of upstream **[misa77](https://github.com/welcome-to-the-sunny-side/misa77) v0.9.0** (commit `8d437fe4222ea83d3cccfd14067d209139ceb679`), created by **Shreyas Ghildiyal** and licensed under the MIT License:

- Copyright (c) 2026 Shreyas Ghildiyal — see [LICENSE-MIT](https://github.com/imazen/misa77/blob/main/LICENSE-MIT).

This Rust port, safe SIMD kernels, and additions are dual-licensed under either of:

- [MIT License](https://github.com/imazen/misa77/blob/main/LICENSE-MIT), or
- [Apache License, Version 2.0](https://github.com/imazen/misa77/blob/main/LICENSE-APACHE),

at your option.

## Part of the Imazen Ecosystem

| | |
|:--|:--|
| **Codecs** ¹ | [zenjpeg] · [zenpng] · [zenwebp] · [zengif] · [zenavif] · [zenjxl] · [zenjxl-decoder] · [jxl-encoder] · [zenbitmaps] · [zentiff] · [ultrahdr] |
| Internals & compression | [rav1d-safe] · [zenavif-parse] · [zenavif-serialize] · [zenav1-svt] · [zenflate] · [zenzstd] · **misa77** · [zenhash] |
| Processing & color | [zenresize] · [zenquant] · [zenblend] · [zenfilters] · [zensally] · [zentone] · [zenpixels] · [zenpixels-convert] · [linear-srgb] · [garb] · [zenyuv] · [lcms] |
| Pipeline, metrics & ML | [zenpipe] · [zencodec] · [zencodecs] · [zenlayout] · [zennode] · [zenwasm] · [zensim] · [zensim-regress] · [fast-ssim2] · [butteraugli] · [zenanalyze] · [zenpredict] · [zenpicker] · [zenanalyze-api] · [imazen-26] |
| Rust foundations | [archmage] · [magetypes] · [magemath] · [enough] · [how-far] · [how-far-really] · [whereat] · [zenbench] · [winarm-cpufeatures] · [cargo-copter] · [cargo-read] |
| Products & catalog | [Imageflow] ([.NET][imageflow-dotnet] · [Node][imageflow-node] · [Go][imageflow-go]) · [Imageflow Server] · [ImageResizer] (C#) · [All 80+ crates & support tiers](https://www.imazen.io/open-source) · [All Products Pack](https://www.imazen.io/pricing) |

<sub>¹ 100% safe, pure-Rust codecs</sub>

[Imazen Open Source](https://www.imazen.io/open-source) · [All Products Pack ($1+)](https://www.imazen.io/pricing) · [@imazen](https://github.com/imazen) · [@lilith](https://github.com/lilith) · [lib.rs/~lilith](https://lib.rs/~lilith)

[zenjpeg]: https://github.com/imazen/zenjpeg
[zenpng]: https://github.com/imazen/zenpng
[zenwebp]: https://github.com/imazen/zenwebp
[zengif]: https://github.com/imazen/zengif
[zenavif]: https://github.com/imazen/zenavif
[zenjxl]: https://github.com/imazen/zenjxl
[zenjxl-decoder]: https://github.com/imazen/zenjxl-decoder
[jxl-encoder]: https://github.com/imazen/jxl-encoder
[zenbitmaps]: https://github.com/imazen/zenbitmaps
[zentiff]: https://github.com/imazen/zenextras
[ultrahdr]: https://github.com/imazen/ultrahdr
[rav1d-safe]: https://github.com/imazen/rav1d-safe
[zenavif-parse]: https://github.com/imazen/zenavif
[zenavif-serialize]: https://github.com/imazen/zenavif
[zenav1-svt]: https://github.com/imazen/zenav1-svt
[zenflate]: https://github.com/imazen/zenflate
[zenzstd]: https://github.com/imazen/zenzstd
[zenhash]: https://github.com/imazen/zenhash
[zenresize]: https://github.com/imazen/zenresize
[zenquant]: https://github.com/imazen/zenquant
[zenblend]: https://github.com/imazen/zenblend
[zenfilters]: https://github.com/imazen/zenpipe
[zensally]: https://github.com/imazen/zensally
[zentone]: https://github.com/imazen/zentone
[zenpixels]: https://github.com/imazen/zenpixels
[zenpixels-convert]: https://github.com/imazen/zenpixels
[linear-srgb]: https://github.com/imazen/linear-srgb
[garb]: https://github.com/imazen/garb
[zenyuv]: https://github.com/imazen/zenjpeg
[lcms]: https://github.com/imazen/lcms
[zenpipe]: https://github.com/imazen/zenpipe
[zencodec]: https://github.com/imazen/zencodec
[zencodecs]: https://github.com/imazen/zenpipe
[zenlayout]: https://github.com/imazen/zenpipe
[zennode]: https://github.com/imazen/zennode
[zenwasm]: https://github.com/imazen/zenwasm
[zensim]: https://github.com/imazen/zensim
[zensim-regress]: https://github.com/imazen/zensim
[fast-ssim2]: https://github.com/imazen/fast-ssim2
[butteraugli]: https://github.com/imazen/butteraugli
[zenanalyze]: https://github.com/imazen/zenanalyze
[zenpredict]: https://github.com/imazen/zenanalyze
[zenpicker]: https://github.com/imazen/zenanalyze
[zenanalyze-api]: https://github.com/imazen/zenanalyze
[imazen-26]: https://github.com/imazen/imazen-26
[archmage]: https://github.com/imazen/archmage
[magetypes]: https://github.com/imazen/archmage
[magemath]: https://github.com/imazen/archmage
[enough]: https://github.com/imazen/enough
[how-far]: https://github.com/imazen/how-far
[how-far-really]: https://github.com/imazen/how-far
[whereat]: https://github.com/lilith/whereat
[zenbench]: https://github.com/imazen/zenbench
[winarm-cpufeatures]: https://github.com/imazen/winarm-cpufeatures
[cargo-copter]: https://github.com/imazen/cargo-copter
[cargo-read]: https://github.com/imazen/cargo-read
[Imageflow]: https://github.com/imazen/imageflow
[Imageflow Server]: https://github.com/imazen/imageflow-dotnet-server
[ImageResizer]: https://github.com/imazen/resizer
[imageflow-dotnet]: https://github.com/imazen/imageflow-dotnet
[imageflow-node]: https://github.com/imazen/imageflow-node
[imageflow-go]: https://github.com/imazen/imageflow-go
