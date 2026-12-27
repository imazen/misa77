//! Pure-Rust misa77 encoder implementations across all three formats and
//! all nine upstream v0.9.0 levels (`1..=6`, `11..=13`) plus fast greedy Heavy.

use crate::error::CompressionError;

pub(crate) mod block_coder;
pub(crate) mod entropy;
pub(crate) mod entropy_optimal;
pub(crate) mod heavy;
pub(crate) mod huffman;
pub(crate) mod light;
pub(crate) mod sais;
pub(crate) mod simd_ops;

/// Bounds-checked sequential writer into a caller-provided destination slice.
pub(crate) struct OutputWriter<'a> {
    buf: &'a mut [u8],
    pub(crate) pos: usize,
}

impl<'a> OutputWriter<'a> {
    #[inline(always)]
    pub(crate) fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    #[inline(always)]
    pub(crate) fn write_byte(&mut self, byte: u8) -> Result<(), CompressionError> {
        let Some(slot) = self.buf.get_mut(self.pos) else {
            return Err(CompressionError::InsufficientSpace);
        };
        *slot = byte;
        self.pos += 1;
        Ok(())
    }

    #[inline(always)]
    pub(crate) fn write_slice(&mut self, src: &[u8]) -> Result<(), CompressionError> {
        let end = self
            .pos
            .checked_add(src.len())
            .ok_or(CompressionError::InsufficientSpace)?;
        let Some(dst) = self.buf.get_mut(self.pos..end) else {
            return Err(CompressionError::InsufficientSpace);
        };
        dst.copy_from_slice(src);
        self.pos = end;
        Ok(())
    }
}
