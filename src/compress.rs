//! Pure-Rust misa77 stream encoders covering all three upstream v0.9.0 (`8d437fe4`)
//! formats and all nine upstream compression levels (`1..=6` and `11..=13`), plus
//! a fast greedy Heavy mode:
//!
//! - **Light** (`0x00`):
//!   - Level 1: [`CompressionMode::LightFast`] (`light_blitz`)
//!   - Level 2: [`CompressionMode::LightSwift`] (`light_swift`)
//!   - Level 3: [`CompressionMode::LightBalanced`] (`light_loose`, AVX-512/AVX2 tagged 16-slot ring)
//!   - Level 4: [`CompressionMode::LightKeen`] (`light_keen`, 20-slot hash + lazy lookahead)
//!   - Level 5: [`CompressionMode::LightOptimal`] (`light_optimal`, SAIS + exact DP)
//! - **Heavy** (`0x01` / `0x05`):
//!   - Fast greedy: [`CompressionMode::Heavy`] (~140 MB/s 4-slot hash + repeat)
//!   - Level 6: [`CompressionMode::HeavyOptimal`] (`heavy_optimal`, SAIS + 3-window DP)
//! - **Entropy** (`0x02`):
//!   - Level 11: [`CompressionMode::EntropyFast`] (`entropy_fast`, 3-table hash + SUB)
//!   - Level 12: [`CompressionMode::EntropyBalanced`] (`entropy_mid`, 4-table + 2-arrival SIMD DP + SUB)
//!   - Level 13: [`CompressionMode::EntropyOptimal`] (`entropy_optimal`, binary tree + DELTA + 3-arrival SIMD DP)
//!
//! Every emitted stream is valid and decodable byte-for-byte by both this crate
//! and upstream C++ misa77 v0.9.0.
//!
//! Algorithms, format constants, and codebook tables are derived from misa77 v0.9.0
//! (Copyright (c) 2026 Shreyas Ghildiyal, see `LICENSE-MIT`).

use alloc::boxed::Box;
use alloc::vec::Vec;
use enough::Stop;

use crate::encode::{OutputWriter, entropy, entropy_optimal, heavy, light};
use crate::error::CompressionError;
use crate::header::{
    ENTROPY_TAG, HEAVY_SMALL_LIM, HEAVY_TAG_S, LIGHT_SMALL_LIM, LIGHT_TAG, MAX_SRC_SIZE, SMALL,
    StreamFormat, compress_bound as format_compress_bound,
};

/// Compression mode selecting the output format and speed/ratio trade-off for
/// [`Compressor`].
///
/// Use [`CompressionMode::from_level`] to select by upstream misa77 v0.9.0
/// numeric level (`1..=6` for pure LZ Light/Heavy, `11..=13` for Entropy).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CompressionMode {
    /// Upstream **Level 1** — fast pure-LZ **Light** (`0x00`) single-slot hash
    /// encoder (`light_blitz`).
    LightFast,
    /// Upstream **Level 2** — pure-LZ **Light** (`0x00`) dual 6-byte/4-byte hash
    /// encoder (`light_swift`).
    LightSwift,
    /// Upstream **Level 3** — balanced pure-LZ **Light** (`0x00`) 16-slot SIMD
    /// tagged cache-line ring encoder (`light_loose`).
    LightBalanced,
    /// Upstream **Level 4** — high-ratio pure-LZ **Light** (`0x00`) 20-slot hash
    /// + lazy lookahead encoder (`light_keen`).
    LightKeen,
    /// Upstream **Level 5** — optimal pure-LZ **Light** (`0x00`) SAIS suffix-array
    /// + exact dynamic-programming encoder (`light_optimal`).
    LightOptimal,
    /// Fast greedy pure-LZ **Heavy** (`0x01` / `0x05`) 4-slot hash encoder with
    /// repeat distances and 1/2/3-byte offsets (`0x05` for `<= 256 KiB`, `0x01` above).
    Heavy,
    /// Upstream **Level 6** — optimal pure-LZ **Heavy** (`0x01` / `0x05`) SAIS
    /// suffix-array + 3-window exact shift-dominance DP encoder (`heavy_optimal`).
    HeavyOptimal,
    /// Upstream **Level 11** — fast **Entropy** (`0x02`) 3-table hash + lookahead
    /// + adaptive Huffman/SUB encoder (`entropy_fast`).
    EntropyFast,
    /// Upstream **Level 12** (default) — balanced **Entropy** (`0x02`) 4-table
    /// hash + 2-arrival vectorized DP + adaptive Huffman/SUB encoder (`entropy_mid`).
    #[default]
    EntropyBalanced,
    /// Upstream **Level 13** — optimal **Entropy** (`0x02`) 8-way parallel binary
    /// tree match finder + per-cell DELTA stride proposer + 2-pass 3-arrival
    /// vectorized DP + adaptive Huffman/SUB encoder (`entropy_optimal`).
    EntropyOptimal,
}

impl CompressionMode {
    /// Maps an upstream misa77 v0.9.0 numeric compression level (`1..=6` or
    /// `11..=13`) to the corresponding [`CompressionMode`].
    ///
    /// Returns `None` for invalid level numbers (matching upstream
    /// `misa77::config::valid_level`).
    #[inline]
    pub const fn from_level(level: u8) -> Option<Self> {
        match level {
            1 => Some(Self::LightFast),
            2 => Some(Self::LightSwift),
            3 => Some(Self::LightBalanced),
            4 => Some(Self::LightKeen),
            5 => Some(Self::LightOptimal),
            6 => Some(Self::HeavyOptimal),
            11 => Some(Self::EntropyFast),
            12 => Some(Self::EntropyBalanced),
            13 => Some(Self::EntropyOptimal),
            _ => None,
        }
    }

    /// Returns the corresponding upstream misa77 v0.9.0 numeric level, or
    /// `None` for modes without an upstream level number (such as fast greedy
    /// [`CompressionMode::Heavy`]).
    #[inline]
    pub const fn level(self) -> Option<u8> {
        match self {
            Self::LightFast => Some(1),
            Self::LightSwift => Some(2),
            Self::LightBalanced => Some(3),
            Self::LightKeen => Some(4),
            Self::LightOptimal => Some(5),
            Self::Heavy => None,
            Self::HeavyOptimal => Some(6),
            Self::EntropyFast => Some(11),
            Self::EntropyBalanced => Some(12),
            Self::EntropyOptimal => Some(13),
        }
    }

    /// Returns the [`StreamFormat`] produced by this compression mode.
    #[inline]
    pub const fn format(self) -> StreamFormat {
        match self {
            Self::LightFast
            | Self::LightSwift
            | Self::LightBalanced
            | Self::LightKeen
            | Self::LightOptimal => StreamFormat::Light,
            Self::Heavy | Self::HeavyOptimal => StreamFormat::Heavy,
            Self::EntropyFast | Self::EntropyBalanced | Self::EntropyOptimal => {
                StreamFormat::Entropy
            }
        }
    }
}

/// Reusable buffer-to-buffer misa77 stream compressor supporting all Light,
/// Heavy, and Entropy formats and upstream levels `1..=6`, `11..=13`.
///
/// Retains per-encoder scratch and hash/DP buffers lazily across calls to
/// avoid repeated allocations. Construction via [`Compressor::new`] does not
/// allocate; small inputs (`<= 32` bytes for Light/Heavy, `<= 128` bytes for
/// Entropy) allocate nothing.
///
/// # Example
///
/// ```
/// use misa77::{CompressionMode, Compressor, Decompressor, Unstoppable};
///
/// let data = b"misa77 misa77 misa77 misa77 misa77 misa77";
/// let mut compressor = Compressor::new().with_mode(CompressionMode::LightBalanced);
/// let mut out = vec![0u8; compressor.bound(data.len())];
/// let written = compressor.compress(data, &mut out, Unstoppable).unwrap();
///
/// let mut decoded = vec![0u8; data.len()];
/// let outcome = Decompressor::new()
///     .decompress(&out[..written], &mut decoded, Unstoppable)
///     .unwrap();
/// assert_eq!(&decoded[..outcome.output_written], data);
/// ```
#[derive(Default)]
pub struct Compressor {
    mode: CompressionMode,
    light_state: Option<Box<[light::State; 1]>>,
    heavy_state: Option<Box<[heavy::State; 1]>>,
    entropy_fast_state: Option<Box<[entropy::FastState; 1]>>,
    entropy_mid_state: Option<Box<[entropy::MidState; 1]>>,
    entropy_opt_state: Option<Box<[entropy_optimal::OptimalState; 1]>>,
}

impl core::fmt::Debug for Compressor {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Compressor")
            .field("mode", &self.mode)
            .finish_non_exhaustive()
    }
}

impl Compressor {
    /// Creates a new reusable compressor using [`CompressionMode::EntropyBalanced`] (Level 12).
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Selects the [`CompressionMode`] used by subsequent [`Self::compress`] calls.
    #[inline]
    pub fn with_mode(mut self, mode: CompressionMode) -> Self {
        self.mode = mode;
        self
    }

    /// Selects the compression mode corresponding to upstream misa77 v0.9.0
    /// level `1..=6` or `11..=13`, returning `None` if `level` is invalid.
    #[inline]
    pub fn with_level(self, level: u8) -> Option<Self> {
        CompressionMode::from_level(level).map(|m| self.with_mode(m))
    }

    /// Returns the currently configured [`CompressionMode`].
    #[inline]
    pub const fn mode(&self) -> CompressionMode {
        self.mode
    }

    /// Returns the worst-case compressed size in bytes for compressing an input
    /// of `input_len` bytes into the given [`StreamFormat`].
    #[inline]
    pub const fn compress_bound(input_len: usize, format: StreamFormat) -> usize {
        format_compress_bound(input_len, format)
    }

    /// Returns the worst-case compressed size in bytes for compressing an input
    /// of `input_len` bytes with this compressor's currently configured mode.
    #[inline]
    pub const fn bound(&self, input_len: usize) -> usize {
        format_compress_bound(input_len, self.mode.format())
    }

    /// Compresses `input` into a valid misa77 stream in `output` using the
    /// configured [`CompressionMode`].
    ///
    /// Returns the number of compressed bytes written into `output`.
    ///
    /// `output` does not need to be as large as [`Self::bound`] if the actual
    /// compressed stream fits; if `output` is too small for the produced
    /// stream, returns [`CompressionError::InsufficientSpace`].
    #[inline]
    pub fn compress(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        stop: impl Stop,
    ) -> Result<usize, CompressionError> {
        let stop: &dyn Stop = &stop;
        stop.check()?;
        if (input.len() as u64) > MAX_SRC_SIZE {
            return Err(CompressionError::InputTooLarge);
        }

        match self.mode {
            CompressionMode::LightFast => {
                compress_light_fast(&mut self.light_state, input, output, stop)
            }
            CompressionMode::LightSwift => {
                compress_light_swift(&mut self.light_state, input, output, stop)
            }
            CompressionMode::LightBalanced => {
                compress_light_balanced(&mut self.light_state, input, output, stop)
            }
            CompressionMode::LightKeen => {
                compress_light_keen(&mut self.light_state, input, output, stop)
            }
            CompressionMode::LightOptimal => {
                compress_light_optimal(&mut self.light_state, input, output, stop)
            }
            CompressionMode::Heavy => compress_heavy(&mut self.heavy_state, input, output, stop),
            CompressionMode::HeavyOptimal => {
                compress_heavy_optimal(&mut self.heavy_state, input, output, stop)
            }
            CompressionMode::EntropyFast => {
                compress_entropy_fast(&mut self.entropy_fast_state, input, output, stop)
            }
            CompressionMode::EntropyBalanced => {
                compress_entropy_balanced(&mut self.entropy_mid_state, input, output, stop)
            }
            CompressionMode::EntropyOptimal => {
                compress_entropy_optimal(&mut self.entropy_opt_state, input, output, stop)
            }
        }
    }

    /// Compresses `input` into a newly allocated [`Vec<u8>`] using the
    /// configured [`CompressionMode`].
    ///
    /// Allocates fallibly up to [`Self::bound`] bytes, returning
    /// [`CompressionError::AllocationFailed`] on OOM, then truncates to the
    /// exact compressed byte length. For zero-allocation steady-state encoding,
    /// prefer [`Self::compress`] into a caller-reused buffer.
    #[inline]
    pub fn compress_to_vec(
        &mut self,
        input: &[u8],
        stop: impl Stop,
    ) -> Result<Vec<u8>, CompressionError> {
        stop.check()?;
        if (input.len() as u64) > MAX_SRC_SIZE {
            return Err(CompressionError::InputTooLarge);
        }
        let bound = self.bound(input.len());
        let mut out = bytemuck::allocation::try_zeroed_vec::<u8>(bound)
            .map_err(|_| CompressionError::AllocationFailed)?;
        let written = self.compress(input, &mut out, stop)?;
        out.truncate(written);
        Ok(out)
    }
}

#[inline]
pub(crate) fn compress_oneshot(
    input: &[u8],
    mode: CompressionMode,
) -> Result<Vec<u8>, CompressionError> {
    if (input.len() as u64) > MAX_SRC_SIZE {
        return Err(CompressionError::InputTooLarge);
    }
    let bound = format_compress_bound(input.len(), mode.format());
    let mut out = bytemuck::allocation::try_zeroed_vec::<u8>(bound)
        .map_err(|_| CompressionError::AllocationFailed)?;
    let stop: &dyn Stop = &enough::Unstoppable;
    let written = match mode {
        CompressionMode::LightFast => compress_light_fast(&mut None, input, &mut out, stop)?,
        CompressionMode::LightSwift => compress_light_swift(&mut None, input, &mut out, stop)?,
        CompressionMode::LightBalanced => {
            compress_light_balanced(&mut None, input, &mut out, stop)?
        }
        CompressionMode::LightKeen => compress_light_keen(&mut None, input, &mut out, stop)?,
        CompressionMode::LightOptimal => compress_light_optimal(&mut None, input, &mut out, stop)?,
        CompressionMode::Heavy => compress_heavy(&mut None, input, &mut out, stop)?,
        CompressionMode::HeavyOptimal => compress_heavy_optimal(&mut None, input, &mut out, stop)?,
        CompressionMode::EntropyFast => compress_entropy_fast(&mut None, input, &mut out, stop)?,
        CompressionMode::EntropyBalanced => {
            compress_entropy_balanced(&mut None, input, &mut out, stop)?
        }
        CompressionMode::EntropyOptimal => {
            compress_entropy_optimal(&mut None, input, &mut out, stop)?
        }
    };
    out.truncate(written);
    Ok(out)
}

#[inline]
fn encode_small_raw(tag: u64, input: &[u8], output: &mut [u8]) -> Result<usize, CompressionError> {
    let mut writer = OutputWriter::new(output);
    writer.write_slice(&((tag << 56) | (input.len() as u64)).to_le_bytes())?;
    writer.write_slice(input)?;
    Ok(writer.pos)
}

macro_rules! mode_runner {
    ($name:ident, $state:ty, $init:expr, $func:path, input_first, $small_lim:expr, $tag:expr) => {
        #[inline(never)]
        fn $name(
            slot: &mut Option<Box<[$state; 1]>>,
            input: &[u8],
            output: &mut [u8],
            stop: &dyn Stop,
        ) -> Result<usize, CompressionError> {
            if input.len() <= $small_lim {
                return encode_small_raw($tag, input, output);
            }
            let st = match slot {
                Some(state) => state,
                None => slot.insert(crate::encode::try_boxed_array($init)?),
            };
            $func(input, output, &mut st[0], stop)
        }
    };
    ($name:ident, $state:ty, $init:expr, $func:path, state_first, $small_lim:expr, $tag:expr) => {
        #[inline(never)]
        fn $name(
            slot: &mut Option<Box<[$state; 1]>>,
            input: &[u8],
            output: &mut [u8],
            stop: &dyn Stop,
        ) -> Result<usize, CompressionError> {
            if input.len() <= $small_lim {
                return encode_small_raw($tag, input, output);
            }
            let st = match slot {
                Some(state) => state,
                None => slot.insert(crate::encode::try_boxed_array($init)?),
            };
            $func(&mut st[0], input, output, stop)
        }
    };
}

fn try_default<T: Default>() -> Result<T, CompressionError> {
    Ok(T::default())
}

mode_runner!(
    compress_light_fast,
    light::State,
    try_default::<light::State>,
    light::encode_blitz,
    input_first,
    LIGHT_SMALL_LIM,
    LIGHT_TAG
);
mode_runner!(
    compress_light_swift,
    light::State,
    try_default::<light::State>,
    light::encode_swift,
    input_first,
    LIGHT_SMALL_LIM,
    LIGHT_TAG
);
mode_runner!(
    compress_light_balanced,
    light::State,
    try_default::<light::State>,
    light::encode_loose,
    input_first,
    LIGHT_SMALL_LIM,
    LIGHT_TAG
);
mode_runner!(
    compress_light_keen,
    light::State,
    try_default::<light::State>,
    light::encode_keen,
    input_first,
    LIGHT_SMALL_LIM,
    LIGHT_TAG
);
mode_runner!(
    compress_light_optimal,
    light::State,
    try_default::<light::State>,
    light::encode_optimal,
    input_first,
    LIGHT_SMALL_LIM,
    LIGHT_TAG
);
mode_runner!(
    compress_heavy,
    heavy::State,
    try_default::<heavy::State>,
    heavy::encode_fast,
    state_first,
    HEAVY_SMALL_LIM,
    u64::from(HEAVY_TAG_S)
);
mode_runner!(
    compress_heavy_optimal,
    heavy::State,
    try_default::<heavy::State>,
    heavy::encode_optimal,
    state_first,
    HEAVY_SMALL_LIM,
    u64::from(HEAVY_TAG_S)
);
mode_runner!(
    compress_entropy_fast,
    entropy::FastState,
    entropy::FastState::try_new,
    entropy::encode_fast,
    state_first,
    SMALL,
    ENTROPY_TAG
);
mode_runner!(
    compress_entropy_balanced,
    entropy::MidState,
    entropy::MidState::try_new,
    entropy::encode_mid,
    state_first,
    SMALL,
    ENTROPY_TAG
);
mode_runner!(
    compress_entropy_optimal,
    entropy_optimal::OptimalState,
    entropy_optimal::OptimalState::try_new,
    entropy_optimal::encode_optimal,
    state_first,
    SMALL,
    ENTROPY_TAG
);
