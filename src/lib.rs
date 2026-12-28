//! Pure-Rust lossless compression and decompression for all three upstream
//! misa77 v0.9.0 stream formats: **Light**, **Heavy**, and **Entropy**.
//!
//! Based on upstream misa77 v0.9.0 (commit `8d437fe4222ea83d3cccfd14067d209139ceb679`,
//! Copyright (c) 2026 Shreyas Ghildiyal, MIT-licensed — see `LICENSE-MIT`).
//!
//! # Supported formats
//!
//! Upstream misa77 defines three lossless stream formats identified by the
//! 8-byte outer header:
//!
//! - **Light** (`0x00`, upstream levels 1–5) — fast pure-LZ stream; zero-alloc
//!   decoding (even without `alloc`), plus all five levels (`LightFast` L1,
//!   `LightSwift` L2, `LightBalanced` L3, `LightKeen` L4, `LightOptimal` L5).
//! - **Heavy** (`0x01` / `0x05`, upstream level 6) — pure-LZ block/codebook
//!   stream with repeat offsets and 1/2/3-byte distances; zero-alloc decoding
//!   (even without `alloc`), plus fast greedy `Heavy` and `HeavyOptimal` (L6).
//! - **Entropy** (`0x02`, upstream levels 11–13) — LZ + 12-lane Huffman +
//!   optional SUB/DELTA transforms; bounded ~1 MiB scratch decoder (`decode-entropy`),
//!   plus all three levels (`EntropyFast` L11, `EntropyBalanced` L12,
//!   `EntropyOptimal` L13).
//!
//! [`Decompressor::decompress`] automatically dispatches based on the outer
//! header.
//!
//! # Design guarantees
//!
//! - **Safe Rust by default:** `#![forbid(unsafe_code)]` unless opt-in
//!   experimental `__unchecked`/`__asm` features are enabled (and `forbid-unsafe`
//!   restores `#![forbid(unsafe_code)]` even under Cargo feature unification).
//! - **Exact malformed-input refusal:** truncated streams, trailing bytes,
//!   bad Huffman tables, invalid offset flags, repeat-before-offset Heavy
//!   tokens, and out-of-range match/prediction distances return errors without
//!   panicking.
//! - **Bounded memory:** buffer-to-buffer API with optional
//!   `with_max_output_size` limits; Light and Heavy decoders allocate zero heap
//!   memory, and Entropy decoding uses fallible bounded scratch (~1 MiB max).
//! - **Cooperative cancellation:** via [`enough::Stop`] / [`Unstoppable`].
//! - **No runtime C/C++ dependency.**
//!
//! # Quick start
//!
//! One-shot compression and bounded decompression:
//!
//! ```
//! # #[cfg(feature = "compress")]
//! # {
//! use misa77::CompressionMode;
//!
//! let data = b"Hello, misa77! Hello, misa77! Hello, misa77!";
//! let compressed = misa77::compress(data, CompressionMode::LightBalanced).unwrap();
//! let restored = misa77::decompress(&compressed, 64 * 1024).unwrap();
//! assert_eq!(restored, data);
//! # }
//! ```
//!
//! Reusable buffer-to-buffer API (zero-allocation steady state for Light/Heavy
//! decode and reused scratch across calls for Entropy and compression):
//!
//! ```
//! # #[cfg(feature = "compress")]
//! # {
//! use misa77::{CompressionMode, Compressor, Decompressor, Unstoppable};
//!
//! let data = b"Hello, misa77! Hello, misa77! Hello, misa77!";
//!
//! let mut compressor = Compressor::new().with_mode(CompressionMode::HeavyOptimal);
//! let mut compressed = vec![0u8; compressor.bound(data.len())];
//! let csize = compressor.compress(data, &mut compressed, Unstoppable).unwrap();
//!
//! let mut decompressor = Decompressor::new();
//! let mut output = vec![0u8; data.len()];
//! let outcome = decompressor
//!     .decompress(&compressed[..csize], &mut output, Unstoppable)
//!     .unwrap();
//! assert_eq!(outcome.input_consumed, csize);
//! assert_eq!(&output[..outcome.output_written], data);
//! # }
//! ```
//!
//! # Feature flags
//!
//! | Feature | Default | Effect |
//! |---------|---------|--------|
//! | `std` | yes | Standard library integration (implies `alloc`) |
//! | `alloc` | yes (via `std`) | Allocating decode helpers |
//! | `decode-entropy` | yes | Entropy decoder and its scratch space (implies `alloc`) |
//! | `compress` | yes | [`Compressor` type][compressor-link] and [`CompressionMode` enum][mode-link] (implies `alloc`) |
//! | `simd` | yes | SIMD kernels for AVX2, NEON, and Wasm with `simd128` |
//! | `avx512` | no | Runtime-dispatched AVX-512 for Light and Entropy encoding and Entropy decoding (implies `simd`) |
//! | `heavy-batched` | no | Eight-token Heavy decode loop shared by both codebooks |
//! | `heavy-windowed` | no | Specialized Heavy fixed-window loops (implies `heavy-batched`) |
//! | `__unchecked` | no | Experimental x86_64 bounds-check-elided Entropy paths (implies `decode-entropy`, `simd`) |
//! | `__asm` | no | Experimental x86_64 naked-asm 12-lane Huffman kernel (implies `__unchecked`) |
//! | `__asm-commands` | no | Experimental x86_64 naked-asm Entropy command-replay kernels (implies `__asm`) |
//! | `forbid-unsafe` | no | Overrides `__unchecked`/`__asm`/`__asm-commands` and restores `#![forbid(unsafe_code)]` |
//!
//! Heavy uses the single-token fast loop by default. All Heavy tiers decode
//! both codebooks, including HeavyOptimal streams, with zero heap allocation.
//!
//! With `--no-default-features`, [`Decompressor`] decodes **Light** and
//! **Heavy** with zero heap allocation or proc-macro dependencies. Add
//! `decode-entropy` for all three formats in `no_std`. For Light and Heavy with
//! x86-64 runtime dispatch, enable `std` and `simd`. The `compress` feature
//! includes all encoders independently of decoder selection.

#![cfg_attr(
    feature = "compress",
    doc = r"

[compressor-link]: crate::Compressor
[mode-link]: crate::CompressionMode
"
)]
#![cfg_attr(
    not(feature = "compress"),
    doc = r"

[compressor-link]: crate::error::CompressionError
[mode-link]: crate::header::StreamFormat
"
)]
#![cfg_attr(
    any(not(feature = "__unchecked"), feature = "forbid-unsafe"),
    forbid(unsafe_code)
)]
#![cfg_attr(not(feature = "std"), no_std)]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(any(feature = "compress", feature = "decode-entropy"))]
mod codebook;
#[cfg(feature = "compress")]
pub mod compress;
pub mod decompress;
#[cfg(feature = "compress")]
mod encode;
pub mod error;
pub mod header;
mod heavy;
#[cfg(feature = "decode-entropy")]
mod huffman;
#[cfg(feature = "decode-entropy")]
mod kernels;
mod light;

#[cfg(feature = "compress")]
pub use compress::{CompressionMode, Compressor};
pub use decompress::{DecompressOutcome, Decompressor};
pub use enough::{Stop, StopReason, Unstoppable};
pub use error::{CompressionError, DecompressionError};
pub use header::{
    MAX_SRC_SIZE, StreamFormat, StreamHeader, compress_bound, decompressed_buffer_bound,
    decompressed_size, entropy_compress_bound, heavy_compress_bound, light_compress_bound,
    parse_header,
};

/// One-shot compression into a newly allocated [`alloc::vec::Vec<u8>`] using
/// the requested [`CompressionMode`].
///
/// For repeated calls, prefer reusing a [`Compressor`] to avoid re-allocating
/// encoder hash/DP scratch tables on every call.
///
/// ```
/// use misa77::CompressionMode;
///
/// let data = b"Hello, misa77! Hello, misa77! Hello, misa77!";
/// let compressed = misa77::compress(data, CompressionMode::LightBalanced).unwrap();
/// let restored = misa77::decompress(&compressed, 64 * 1024).unwrap();
/// assert_eq!(restored, data);
/// ```
#[cfg(feature = "compress")]
pub fn compress(
    input: &[u8],
    mode: CompressionMode,
) -> Result<alloc::vec::Vec<u8>, CompressionError> {
    Compressor::new()
        .with_mode(mode)
        .compress_to_vec(input, Unstoppable)
}

/// One-shot decompression of an enabled stream format into
/// a newly allocated [`alloc::vec::Vec<u8>`], enforcing `max_output_size`
/// before allocating. A disabled decoder returns
/// [`DecompressionError::UnsupportedFormat`] before allocation.
///
/// Rejects streams whose header declares more than `max_output_size` bytes with
/// [`DecompressionError::OutputLimitExceeded`] before allocating output or
/// decoder scratch. For repeated calls or zero-allocation Light/Heavy decoding,
/// prefer reusing a [`Decompressor`].
#[cfg(feature = "alloc")]
pub fn decompress(
    input: &[u8],
    max_output_size: usize,
) -> Result<alloc::vec::Vec<u8>, DecompressionError> {
    Decompressor::new()
        .with_max_output_size(Some(max_output_size))
        .decompress_to_vec(input, Unstoppable)
}
