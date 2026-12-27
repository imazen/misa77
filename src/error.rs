//! Error types for misa77 decompression and compression.

use crate::header::StreamFormat;

/// Error returned when compression fails.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum CompressionError {
    /// The caller's output buffer is too small to hold the compressed stream.
    InsufficientSpace,
    /// The input exceeds [`MAX_SRC_SIZE`](crate::MAX_SRC_SIZE) or its bound overflows `usize`.
    InputTooLarge,
    /// Internal scratch allocation failed.
    AllocationFailed,
    /// The operation was stopped by a cooperative cancellation signal.
    Stopped(enough::StopReason),
}

/// Error returned when decompression or header parsing fails.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecompressionError {
    /// The 8-byte stream header is truncated, has an invalid format ID, reserved
    /// header bits, or an impossible declared uncompressed size.
    InvalidHeader,
    /// The stream header identifies a valid upstream misa77 stream format that
    /// is not enabled in this build (for example, [`StreamFormat::Entropy`]
    /// when built without the `decode-entropy` feature).
    UnsupportedFormat(StreamFormat),
    /// The compressed stream payload is corrupt, truncated, has trailing bytes,
    /// or violates format invariants.
    BadData,
    /// The caller's output buffer is smaller than the stream's declared
    /// decompressed size (or the declared size does not fit in `usize`).
    InsufficientSpace,
    /// The stream's declared decompressed size exceeds the configured maximum
    /// output size limit.
    OutputLimitExceeded,
    /// Internal scratch allocation failed.
    AllocationFailed,
    /// The operation was stopped by a cooperative cancellation signal.
    Stopped(enough::StopReason),
}

impl core::fmt::Display for CompressionError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InsufficientSpace => write!(f, "output buffer too small for compressed stream"),
            Self::InputTooLarge => write!(f, "input size exceeds misa77 maximum stream length"),
            Self::AllocationFailed => write!(f, "failed to allocate compression workspace"),
            Self::Stopped(reason) => write!(f, "{reason}"),
        }
    }
}

impl From<enough::StopReason> for CompressionError {
    fn from(reason: enough::StopReason) -> Self {
        Self::Stopped(reason)
    }
}

impl core::error::Error for CompressionError {}

impl core::fmt::Display for DecompressionError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidHeader => write!(f, "invalid or truncated misa77 stream header"),
            Self::UnsupportedFormat(format) => {
                write!(
                    f,
                    "unsupported misa77 stream format ({format}) in this build (enable `decode-entropy` for Entropy streams)"
                )
            }
            Self::BadData => write!(f, "invalid or corrupt misa77 stream"),
            Self::InsufficientSpace => {
                write!(f, "output buffer too small for decompressed stream")
            }
            Self::OutputLimitExceeded => {
                write!(f, "declared decompressed size exceeds configured limit")
            }
            Self::AllocationFailed => write!(f, "failed to allocate decompression scratch"),
            Self::Stopped(reason) => write!(f, "{reason}"),
        }
    }
}

impl From<enough::StopReason> for DecompressionError {
    fn from(reason: enough::StopReason) -> Self {
        Self::Stopped(reason)
    }
}

impl core::error::Error for DecompressionError {}
