# Changelog

[![Commits since latest release](https://img.shields.io/github/commits-since/imazen/misa77/latest?style=flat-square)](https://github.com/imazen/misa77/releases)

All notable changes to `misa77` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### QUEUED BREAKING CHANGES

(none)

## [0.3.1] - 2026-12-31

### Fixed

- **Prevent debug-build stack overflows on 1 MiB Wasm/WASI stacks (`#10`, `4a0f76e`):**
  Initialize `Compressor` states, `OptimalState::stream_store`, `Streams` tables,
  `PriceTable` (single contiguous heap allocation via `bytemuck/min_const_generics`
  under `compress`), and `MidState::len_price` directly in heap-backed storage
  with fallible OOM handling instead of staging large temporaries on the stack
  (`Box::new(T::default())` and `core::array::from_fn`). Cuts the largest debug
  WASI stack frame from 247,216 B to 25,664 B while preserving
  `#![forbid(unsafe_code)]`, existing bitstreams, `.wasm` data-section size, and
  `v0.3.0` release throughput.
- **WASI debug-stack regression coverage (`#10`, `4a0f76e`):** Added a
  regression test exercising all ten compression modes and decompression with
  512 KiB live on the caller stack at `opt-level = 0` on the default 1 MiB WASI
  stack, plus `test-wasi` CI and `justfile` targets.

## [0.3.0] - 2026-12-28

### Breaking Changes

- **Opt-in `decode-entropy` when default features are disabled (`#5`):** With
  `default-features = false`, add `decode-entropy` to decode Entropy streams
  (levels 11–13). Enabling `alloc`, `std`, or `compress` alone now omits the
  Entropy decoder and its scratch buffer, returning
  `DecompressionError::UnsupportedFormat(StreamFormat::Entropy)` before
  allocating output. Light and Heavy decoders can now use `std` + `simd` for
  runtime CPU detection on x86-64 without pulling in Entropy decoding. Default
  builds still decode all three formats.
- **Opt-in `avx512` (`#7`):** Removed `avx512` from `default` features to
  reduce encoder code size while keeping `simd` (runtime AVX2 on x86-64, NEON
  on AArch64, and Wasm `simd128`) enabled by default. Add
  `features = ["avx512"]` to opt back into runtime-dispatched AVX-512 encoder
  kernels.

### Changed

- **Dropped `magetypes` dependency (`#6`):** Removed `magetypes` (and its
  AArch64 `rustversion` build dependency). Entropy DELTA restoration now
  dispatches directly through `archmage` across x86-64, NEON, and Wasm
  `simd128` with one shared scalar fallback.
- **Scalar fallback on x86-64 targets without SSE2 (`#3`):** Decode and
  compression now compile and fall back cleanly to scalar paths when x86-64
  targets omit `sse2` (e.g., bare-metal `x86_64-unknown-none`).

### Performance & Code Size

- **Constant-mode dead-code elimination & one-shot dispatch (`#8`):** Outlined
  all 10 `CompressionMode` arms, marked top-level `compress`/`decompress` and
  `Compressor::compress`/`compress_to_vec` `#[inline]`, added
  `compress_oneshot` (eliminating unused `Compressor` drop glue), and handled
  small-mode inputs before allocating encoder state. Fixes the fat-LTO inliner
  cliff (`-62.9%` `.text` on fixed `HeavyOptimal` with `avx512`, `-20.4%` on
  dynamic all-levels v3, `-27.2%` on Wasm `simd128` fixed `code` section, and
  `-40%` on small one-shot `EntropyBalanced`).
- **Staggered DP buffers & true 16-lane AVX-512 `L12` (`#8`):** Packed
  `EntropyBalanced` (`L12`, 6 arrays, 640 B stagger) and `EntropyOptimal`
  (`L13`, 12 arrays, 320 B stagger) DP tables into single staggered allocations
  to eliminate 4K aliasing stalls across all architectures (`-8%` on `L12`
  AVX2). Split `L12` table/DP/backtrack phases and upgraded `relax_mid_v4` to
  true 16-lane `_mm512` with an AVX2 8-lane tail (`-9.2%..-9.8%` on Zen 4
  binary, `-3.1%` on image planes).
- **Internal kernel & hot-path cleanup (`#8`):** Erased internal `&impl Stop`
  to `&dyn Stop` (public `impl Stop` API unchanged), deduplicated Huffman
  pass-6 decoders and `opt_parse_k!`, cached `PriceTable` prior via `OnceLock`
  (`std`), improved `PriceTable::build_splits` L1 locality and Huffman
  encoding, and pruned AVX-512 tiers that measured flat or slower than AVX2 on
  Zen 4 (`L1`, `L2`, `L5`, `L13`, `count_new_commands`), keeping proven wins
  (`L3`, `L4`, `L11`, `L12`).

## [0.2.0] - 2026-12-18

### Changed

- Heavy decoding uses a single-token fast loop by default to reduce linked code
  size. Enable `heavy-batched` for an eight-token loop shared by both codebooks.
  Enable `heavy-windowed` for specialized fixed-window loops on top of batching.
  All tiers decode existing Heavy streams without heap allocation.
- The experimental Cargo features `unchecked`, `asm`, and `asm-commands` are
  now `__unchecked`, `__asm`, and `__asm-commands`. Update any explicit feature
  selections to the new names. `forbid-unsafe` still overrides all three.

## [0.1.3] - 2026-12-14

### Added

- **Safe WebAssembly `simd128` Entropy decode kernels (`#![forbid(unsafe_code)]`, `#[attune]`):**
  - Added vectorized `wasm32` `simd128` offset-plane merging (`u8x16_swizzle` + `EXPAND`), 16-byte kind-N command counting (`count_new_commands_wasm`), and 4-command tiered window replay (`merge_and_run_wasm` / `run_cmd_window_wasm` / `run_cmd_tail_wasm`), plus widened `COMMAND_PACK16` cfg to `wasm32`.
  - Lifts V8 WASM128 lossless image decode throughput by **+48% to +65%** on `imij` `Compact`/`CompactFast` streams (`308 -> 506 MP/s` on `earth-4k`, `258 -> 426 MP/s` on `perito-moreno-4k`), verified bit-exact with zero regressions.

## [0.1.2] - 2026-12-10

### Fixed

- Synced tracked `Cargo.lock` with `Cargo.toml` so `cargo package` passes cleanly (`0.1.1` was tagged but not published to crates.io; this release publishes all AArch64 NEON and WebAssembly `simd128` kernels from `0.1.1`).

## [0.1.1] - 2026-12-10 (unreleased on crates.io)

### Added

- **Safe AArch64 NEON Entropy decode kernels (`#![forbid(unsafe_code)]`, `#[attune]`):**
  - Vectorized short- and medium-stride DELTA restoration (`delta_restore_neon` for strides `1..=32`), 16-byte kind-N command counting (`count_new_commands_neon`), 8-offset SIMD plane merging (`vqtbl1_u8` + `vzip1q_u8`/`vzip1q_u16`), and 4-command tiered fixed-window replay (`merge_and_run_neon` / `run_cmd_window_neon`).
  - Lifts safe ARM64 Entropy decode throughput by **+78% to +130%** aggregate (`1.60 -> 3.68 GiB/s` on Level 13, `2.21 -> 4.14 GiB/s` on Level 12) and up to **3.45×** on stride-2 DELTA streams (`629 MiB/s -> 2.12 GiB/s`), verified 3,572/3,572 byte-exact against upstream C++ v0.9.0.
- **Safe AArch64 NEON encoder primitives (`#![forbid(unsafe_code)]`):**
  - `lcp32_neon`, `lcp_long_neon`, `submask16_neon`, `mismatch48_neon`, `eqmask8_neon`, `rowpush8_neon`, and `liveset_word64_neon` wired across Light (`L1–L5`), Heavy (`L6`), and Entropy (`L11–L13`) encoders with exact scalar-parity unit tests.
- **Safe WebAssembly `simd128` DELTA restoration (`delta_restore_wasm128`):**
  - Vectorized `wasm32` `simd128` DELTA restoration for strides `1..=32`, verified live under `wasmtime` (`wasm32-wasip1` with `+simd128`).

## [0.1.0] - 2026-12-08

Initial public release of `misa77`, a pure-Rust lossless implementation of all three upstream [misa77](https://github.com/welcome-to-the-sunny-side/misa77) v0.9.0 (`8d437fe4`) stream formats (**Light**, **Heavy**, and **Entropy**), dual-licensed `MIT OR Apache-2.0` with preserved upstream Shreyas Ghildiyal MIT attribution.

### Added

- **One-shot & reusable compression/decompression API:**
  - Crate-root helpers `misa77::compress(input, mode)` and bomb-safe `misa77::decompress(input, max_output_size)`.
  - Reusable `Send + Sync` `Decompressor` (auto-dispatching Light, Heavy, and Entropy from the 8-byte header) with `decompress`, `decompress_to_vec`, `with_max_output_size`, `working_memory_bound`, fallible scratch allocation, and `enough::Stop` cooperative cancellation.
  - Reusable `Send + Sync` `Compressor` with `compress`, `compress_to_vec`, `with_mode`, `with_level(1..=6 | 11..=13)`, `bound`, `compress_bound`, exact-size output buffer support, and `enough::Stop` cancellation.
  - Header and bound helpers: `parse_header`, `decompressed_size`, `decompressed_buffer_bound`, `compress_bound`, `light_compress_bound`, `heavy_compress_bound`, `entropy_compress_bound`, `StreamHeader`, `StreamFormat`, and `MAX_SRC_SIZE`.
- **Full misa77 v0.9.0 decoder suite (safe `#![forbid(unsafe_code)]` by default):**
  - Zero-allocation **Light** (`0x00`) and **Heavy** (`0x01` `codebook_a` / `0x05` `codebook_s`) decoders working even under `--no-default-features` (`no_std`, zero `alloc`, zero proc-macros).
  - Bounded-scratch (~1 MiB max) **Entropy** (`0x02`) decoder supporting 12-lane Huffman, SUB/DELTA transforms, stored blocks, and small mode, with exact malformed-input refusal and zero panics.
- **Full misa77 v0.9.0 encoder suite matching upstream ratios (0.00% delta across all 9 levels):**
  - Light levels 1–5 (`LightFast`, `LightSwift`, `LightBalanced`, `LightKeen`, `LightOptimal`), Heavy fast greedy (`Heavy`) + level 6 (`HeavyOptimal`), and Entropy levels 11–13 (`EntropyFast`, `EntropyBalanced`, `EntropyOptimal`), all verified bidirectionally byte-for-byte against upstream C++ `libmisa77.a`.
- **Portable SIMD & safety feature tiers:**
  - Default `simd` + `avx512` features providing runtime-dispatched `#![forbid(unsafe_code)]` AVX2, AVX-512, NEON, and WASM128 kernels via `archmage`/`magetypes` (`#[attune]`, never exposed in public API).
  - Opt-in experimental x86-64 measurement features (`unchecked`, `asm`, `asm-commands`) and `forbid-unsafe` override restoring `#![forbid(unsafe_code)]` even under Cargo feature unification.
- **Verification & benchmarks:**
  - Full unit, integration, SIMD-tier permutation parity (`AVX-512` / `AVX2` / `NEON` / scalar), upstream fixture, malformed-input, exact-buffer boundary, overlap RLE, SUB/DELTA/stored mode, no-alloc, cancellation, and cross-target (`wasm32`, `no_std`) tests.
  - CI bidirectional differential parity harness (`tools/parity/`) linking upstream C++ `misa77` v0.9.0 (`8d437fe4`) across all 9 upstream levels (`L1–L6`, `L11–L13`), fast `Heavy`, and 2,300+ mutated-stream checks on Linux x86-64, Linux ARM64, and macOS ARM64.
  - Standalone fair `zenbench` comparison harness and safety-colored Pareto SVG charts under `benchmarks/` (excluded from published `.crate`).
