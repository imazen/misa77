# `misa77` Benchmarks & Chart Data

Interleaved paired benchmarks built with `zenbench` (`0.1.12`) comparing pure-Rust `misa77` against upstream C++ `misa77` (`v0.9.0`, commit `8d437fe4`), `lz4_flex`, and `zstd` (`libzstd`).

Excluded from published `.crate` packages (`Cargo.toml` `exclude = ["benchmarks/", ".zenbench/", ...]`) and kept out of the root crate's `[dependencies]` so `misa77` maintains zero C/C++ build dependencies.

## Charts (Colored by Safety Level)

Vector SVGs rendered directly from `pareto_2026-12-08.json` (each 11–29 KB) using a unified safety-tier color palette (`#059669` Rust `forbid-unsafe`, `#9333EA` Rust opt-in `unsafe-asm`, `#D97706` Rust `unsafe-rust`, `#2563EB` C `zstd`, `#DC2626` C++/AVX2 asm `libmisa77.a`):

- **`charts/pareto_tradeoff.svg`** — Linked-axis 2×2 Pareto comparison placing **Decode × Size** directly above **Encode × Size** on the exact same compressed-size X-axis (with programmatically computed Pareto frontiers and vertical correspondence drops): shows `misa77` owning the high-speed Decode × Size frontier at the expense of sitting below `zstd` and `lz4_flex` on Encode × Size.
- **`charts/decode_vs_encode_quadrants.svg`** — Direct Decode (GB/s) vs Encode (MB/s, log) quadrant map with compressed size (%) annotated on each point, separating read-heavy, balanced, write-heavy, and archival operating regimes.
- **`charts/read_heavy_breakeven.svg`** — Amortized CPU ms/GB per read `(T_enc / N) + T_dec` across `N = 1×..1000×` reads per write, showing exact crossover points where `misa77`'s faster decode repays its slower encode.
- **`charts/safety_and_alloc_parity.svg`** — Direct `% of C++ libmisa77.a` parity breakdown across all 9 upstream levels (`L1–L6`, `L11–L13`), comparing `forbid-unsafe` vs opt-in `unsafe-asm` and `reused` vs equal-allocation `oneshot`.

Regenerate SVGs (and an optional self-contained HTML preview):

```sh
cd benchmarks/compare
cargo run --bin render_charts -- \
  --input ../pareto_2026-12-08.json \
  --out-dir ../charts \
  --html /tmp/misa77-charts.html
```

## 0.3.0 release comparison

`baseline.csv` compares default `0.3.0` against registry `0.2.0` on Linux
x86-64 (Intel Core Ultra 7 270K Plus, pinned P-core, paired interleaved
`zenbench` rounds) across both encode (`enc_l1`, `enc_l3`, `enc_heavy`,
`enc_l6`, `enc_l11`, `enc_l12`, `enc_l13`, and 8 KiB one-shot `enc_l12`) and
decode (`dec_l3`, `dec_heavy`, `dec_l6`, `dec_l11`, `dec_l12`, `dec_l13`) on a
256 KiB mixed Rust-source + 2D image-plane payload, verifying bit-exact stream
parity before timing.

## Saved Data (Chart-Ready)

- **`pareto_2026-12-08.json`** (29 KB) — Deduplicated chart-ready JSON (`misa77-pareto-v1`) with provenance, testbed, `evidence_sha256` links, and 122 unique `(workload, codec, safety, simd, alloc_bucket, level)` points pairing encode and decode medians, MAD %, and round counts (including fast `zstd -3/-1` and decode timings across all 10 `misa77` modes).
- **`pareto_2026-12-08.csv`** (23 KB) — Tidy long-format CSV with all per-profile rows (`workload, profile, codec, safety, simd, alloc_mode, level, raw_bytes, compressed_bytes, ratio, factor, encode_median_mb_s, encode_ci_mb_s, encode_rounds, decode_median_mb_s, decode_ci_mb_s, decode_rounds`).
- **`baseline_safe_v4.csv`** (16 KB) — Official `zenbench-snapshot-v1` CSV for default `#![forbid(unsafe_code)]` + `avx512` (`misa77` + `lz4_flex` safe + `zstd -3..19` + C++ `libmisa77.a`).
- **`baseline_safe_v3.csv`** (13 KB) — Official `zenbench-snapshot-v1` CSV for `#![forbid(unsafe_code)]` AVX2-only (`v3`).
- **`baseline_unsafe_optin.csv`** (4.1 KB) — Official `zenbench-snapshot-v1` CSV for opt-in `misa77/__asm-commands` (Entropy decode naked asm) and `lz4_flex` unchecked pointers (`checked-decode`).

Raw `.json.gz` per-round packets are retained locally under gitignored `.zenbench/data/objects/` (referenced by `evidence_sha256` in each snapshot header); decode any packet to full per-round JSON (for violin/PDF plots) via `zenbench data read .zenbench/data/objects/<sha>.json.gz --format json > run.json`, or pass `--save-json <path>` to `misa77-bench-compare`.

## Provenance (2026-12-08)

- **Host:** Linux x86_64, AMD Ryzen 9 7900X (Zen 4, AVX-512 double-pumped; not measured on Zen 5), pinned single core (`taskset -c 6`), default target (no `-C target-cpu=native`).
- **Toolchain:** `rustc 1.99.1 (58cf8f9c3 2026-10-13)`.
- **Measured commit:** `540fd885e59ec1b1fdedeae4c72d8a784a8fe22c`.
- **Peer versions (verified live on crates.io / upstream):**
  - `misa77` `0.1.0` (this crate)
  - `misa77-cpp` `v0.9.0` (`welcome-to-the-sunny-side/misa77` commit `8d437fe4222ea83d3cccfd14067d209139ceb679`, prebuilt `libmisa77.a` with hand-written x86-64 AVX2 assembly decoders + C++ encoders, linked directly in-process via a thin `extern "C"` shim compiled `-O3 -std=c++20`)
  - `lz4_flex` `0.14.2` (`block` API: `CompressTable::large()` + `compress_into_with_table`, `decompress_into`)
  - `zstd` `0.14.5` (`zstd-safe 8.4.0`, `zstd-sys 2.2.0+zstd.1.6.0` / C `libzstd 1.6.0`, `zstd::bulk::Compressor` / `Decompressor` reused CCtx/DCtx)
  - `zenbench` `0.1.12`

## Fairness, Safety Tiers & Equal-Allocation Methodology

- **Zero wrapper overhead:** All inputs and pre-compressed streams are resident in RAM and verified byte-exact before timing. Output buffers are preallocated and pre-faulted page-by-page before `b.iter(...)`. `misa77` and `misa77-cpp` decode the exact same compressed streams for each level.
- **Equal allocation tracking (`alloc_mode`):**
  - **`zero-alloc`:** Light and Heavy decode perform zero heap allocations per call in both Rust `misa77` and C++ `libmisa77.a` (and in `lz4_flex::block::decompress_into`).
  - **`reused`:** `misa77::Compressor` / `Decompressor`, `lz4_flex::block::CompressTable`, and `zstd::bulk::Compressor` / `Decompressor` are created and warmed once outside `b.iter(...)` (zero per-call heap allocation).
  - **`oneshot`:** Upstream C++ `misa77::compress` (all levels) and C++ Entropy `misa77::decompress` allocate and free internal scratch (`std::vector` / ~1 MiB `::operator new`) on every call because C++ exposes no reusable handle. `misa77` is therefore timed in **both** `reused` and `oneshot` modes so equal-allocation comparisons against C++ are directly visible alongside reused-state comparisons against `zstd` and `lz4_flex`.
- **Safety tiers (`safety`):**
  - `forbid-unsafe`: `#![forbid(unsafe_code)]` enforced at compile time (`misa77` default & `--features forbid-unsafe`; `lz4_flex` with `safe-encode,safe-decode,checked-decode`).
  - `unsafe-asm`: `misa77` opt-in `--features __asm-commands` (x86-64 naked-asm Entropy decode; overridden back to `#![forbid(unsafe_code)]` when `forbid-unsafe` is unified).
  - `unsafe-rust`: `lz4_flex` with `checked-decode` only (raw pointer fast paths, bounds-checked on decode).
  - `cpp-asm` / `c`: upstream C++ `libmisa77.a` (AVX2 asm decode + C++ encode) and C `libzstd 1.6.0`.

## Workloads

- **`silesia`** (`2,097,152` B = 4 × 512 KiB): first 512 KiB (two full misa77 Entropy/Heavy blocks) of `dickens` (English text), `samba` (C source), `xml` (structured markup), and `ooffice` (compiled binary) from the Silesia corpus (`$COMPRESSION_CORPUS_CACHE/silesia` or `~/.cache/compression-corpus/silesia`).
- **`image_planes`** (`6,144,120` B = 16 real packets): 4 packets each from `photo`, `map`, `screen`, and `indexed` image planes (`$MISA77_CORPUS_DIR/{photo,map,screen,indexed}-4000-1.packets`).

## Reproducing

```sh
cd benchmarks/compare

# 1. Default safe (forbid-unsafe + AVX-512) vs C++ + lz4_flex safe + zstd
MISA77_CPP_DIR=/path/to/misa77-cpp-build cargo build --release
MISA77_CORPUS_DIR=/path/to/packets taskset -c 6 target/release/misa77-bench-compare \
  --profile safe-v4 \
  --snapshot ../baseline_safe_v4.csv \
  --pareto-csv ../pareto.csv

# 2. Safe AVX2-only (forbid-unsafe, no avx512)
MISA77_CPP_DIR=/path/to/misa77-cpp-build cargo build --release \
  --no-default-features --features misa77-forbid-unsafe,lz4-safe,cpp
MISA77_CORPUS_DIR=/path/to/packets taskset -c 6 target/release/misa77-bench-compare \
  --profile safe-v3 --skip-zstd \
  --snapshot ../baseline_safe_v3.csv \
  --pareto-csv ../pareto.csv

# 3. Opt-in unsafe decode / lz4_flex unchecked pointers
MISA77_CPP_DIR=/path/to/misa77-cpp-build cargo build --release \
  --no-default-features --features misa77-avx512,misa77-asm,cpp
MISA77_CORPUS_DIR=/path/to/packets taskset -c 6 target/release/misa77-bench-compare \
  --profile unsafe-optin --only-asm-and-lz4 --skip-zstd \
  --snapshot ../baseline_unsafe_optin.csv \
  --pareto-csv ../pareto.csv
```

Without `MISA77_CPP_DIR`, the harness builds cleanly in pure-Rust + `zstd` mode and skips the C++ arms.
