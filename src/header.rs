//! Outer stream header parsing, format identification, and wire constants.
//!
//! Based on upstream misa77 v0.9.0 (`8d437fe4`). Copyright (c) 2026 Shreyas
//! Ghildiyal. See `LICENSE-MIT`.

use crate::error::DecompressionError;

/// Maximum uncompressed input length supported by upstream misa77 v0.9.0 (`1e15`).
pub const MAX_SRC_SIZE: u64 = 1_000_000_000_000_000;

/// Common outer header size in bytes.
pub(crate) const HEADER_SIZE: usize = 8;

/// Light stream format constants (`header tag 0x00`).
#[cfg(feature = "compress")]
pub(crate) const LIGHT_TAG: u64 = 0x00;
pub(crate) const LIGHT_SMALL_LIM: usize = 32;
pub(crate) const LIGHT_LITERAL_SUFFIX: usize = 32;

/// Heavy stream format constants (`header tags 0x01` / `0x05`).
#[cfg(feature = "compress")]
pub(crate) const HEAVY_TAG_A: u8 = 0x01;
pub(crate) const HEAVY_TAG_S: u8 = 0x05;
pub(crate) const HEAVY_SMALL_LIM: usize = 32;
pub(crate) const HEAVY_LITERAL_SUFFIX: usize = 32;
pub(crate) const HEAVY_BLOCK_HEADER_SIZE: usize = 9;
pub(crate) const HEAVY_MIN_BLOCK_OUTPUT: usize = 1 << 16;

/// Entropy stream format constants (`header tag 0x02`).
pub(crate) const ENTROPY_TAG: u64 = 2;
pub(crate) const BLOCK: usize = 1 << 18;
#[cfg(any(feature = "compress", feature = "decode-entropy"))]
pub(crate) const PREFIX: usize = 32;
#[cfg(any(feature = "compress", feature = "decode-entropy"))]
pub(crate) const SUFFIX: usize = 48;
#[cfg(any(feature = "compress", feature = "decode-entropy"))]
pub(crate) const SMALL: usize = 128;
#[cfg(any(feature = "compress", feature = "decode-entropy"))]
pub(crate) const CELL: usize = 1 << 12;
#[cfg(any(feature = "compress", feature = "decode-entropy"))]
pub(crate) const STREAMS: usize = 10;
#[cfg(feature = "decode-entropy")]
pub(crate) const MIN_NEW_MATCH: usize = 3;

#[cfg(any(feature = "compress", feature = "decode-entropy"))]
pub(crate) mod huffman {
    pub(crate) const MAX_BITS: usize = 11;
    pub(crate) const LANES: usize = 12;
    pub(crate) const SIZE_BYTES: usize = 2 * (LANES - 1);
}

/// Upper bound in bytes on the retained internal scratch memory used by
/// [`Decompressor`](crate::Decompressor) for Entropy stream decoding
/// (excluding the optional `__unchecked`-only padded literal buffer).
#[cfg(feature = "decode-entropy")]
pub(crate) const WORKING_BYTES: usize = 4 * BLOCK + 4096;

/// Stream format identified by the high byte of a misa77 8-byte header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum StreamFormat {
    /// Upstream Light pure-LZ format (levels 1–5, header tag `0x00`).
    Light,
    /// Upstream Heavy pure-LZ format (level 6, header tags `0x01` and `0x05`).
    Heavy,
    /// Upstream Entropy LZ+Huffman format (levels 11–13, header tag `0x02`).
    Entropy,
}

impl core::fmt::Display for StreamFormat {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Light => write!(f, "Light"),
            Self::Heavy => write!(f, "Heavy"),
            Self::Entropy => write!(f, "Entropy"),
        }
    }
}

/// Parsed 8-byte outer header of a misa77 stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct StreamHeader {
    format: StreamFormat,
    raw_tag: u8,
    decompressed_size: u64,
}

impl StreamHeader {
    /// Returns the stream format identified by the header.
    #[inline]
    pub const fn format(&self) -> StreamFormat {
        self.format
    }

    /// Returns the raw flags/tag byte from byte 7 of the stream header.
    #[inline]
    pub(crate) const fn raw_tag(&self) -> u8 {
        self.raw_tag
    }

    /// Returns the declared decompressed payload size in bytes.
    #[inline]
    pub const fn decompressed_size(&self) -> u64 {
        self.decompressed_size
    }
}

/// Parses the 8-byte little-endian misa77 outer stream header without decoding
/// the payload.
///
/// The low 56 bits carry the declared uncompressed byte length; the top byte
/// selects the stream format (`0x00` Light, `0x01`/`0x05` Heavy, `0x02`
/// Entropy). Any other top-byte value or a declared length exceeding
/// [`MAX_SRC_SIZE`] returns [`DecompressionError::InvalidHeader`].
pub fn parse_header(input: &[u8]) -> Result<StreamHeader, DecompressionError> {
    let bytes = input
        .first_chunk::<8>()
        .ok_or(DecompressionError::InvalidHeader)?;
    let raw = u64::from_le_bytes(*bytes);
    let tag = (raw >> 56) as u8;
    let decompressed_size = raw & 0x00ff_ffff_ffff_ffff;
    let format = match tag {
        0x00 => StreamFormat::Light,
        0x01 | 0x05 => StreamFormat::Heavy,
        t if u64::from(t) == ENTROPY_TAG => StreamFormat::Entropy,
        _ => return Err(DecompressionError::InvalidHeader),
    };
    if decompressed_size > MAX_SRC_SIZE {
        return Err(DecompressionError::InvalidHeader);
    }
    Ok(StreamHeader {
        format,
        raw_tag: tag,
        decompressed_size,
    })
}

/// Returns the declared decompressed size in bytes from a misa77 stream header.
///
/// Equivalent to `parse_header(input).map(|h| h.decompressed_size())`.
#[inline]
pub fn decompressed_size(input: &[u8]) -> Result<u64, DecompressionError> {
    parse_header(input).map(|h| h.decompressed_size)
}

/// Returns the minimum output buffer capacity required to decompress a stream
/// whose declared uncompressed size is `decompressed_size` bytes.
///
/// For all three misa77 v0.9.0 stream formats (Light, Heavy, Entropy),
/// decoding writes strictly within `output[..decompressed_size]`, so no extra
/// trailing padding is required.
#[inline]
pub const fn decompressed_buffer_bound(decompressed_size: usize) -> usize {
    decompressed_size
}

/// Returns the worst-case compressed size in bytes for compressing an input of
/// `input_len` bytes into the **Light** stream format (`header tag 0x00`).
///
/// Matches upstream `misa77::light::compressed_size_bound`
/// (`32 + input_len + input_len / 255`), saturating to `usize::MAX` on overflow.
#[inline]
pub const fn light_compress_bound(input_len: usize) -> usize {
    input_len
        .saturating_add(HEADER_SIZE + 8 + 16)
        .saturating_add(input_len / 255)
}

/// Returns the worst-case compressed size in bytes for compressing an input of
/// `input_len` bytes into the **Heavy** stream format (`header tags 0x01` / `0x05`).
///
/// Matches upstream `misa77::heavy::compressed_size_bound`
/// (`input_len + 8 + 9 * (input_len / 65_536 + 1)`), saturating to `usize::MAX`
/// on overflow.
#[inline]
pub const fn heavy_compress_bound(input_len: usize) -> usize {
    let blocks = (input_len / HEAVY_MIN_BLOCK_OUTPUT).saturating_add(1);
    input_len
        .saturating_add(HEADER_SIZE)
        .saturating_add(blocks.saturating_mul(HEAVY_BLOCK_HEADER_SIZE))
}

/// Returns the worst-case compressed size in bytes for compressing an input of
/// `input_len` bytes into the **Entropy** stream format (`header tag 0x02`).
///
/// Matches upstream `misa77::entropy::compressed_size_bound`
/// (`9 + input_len + input_len / 262_144`), saturating to `usize::MAX` on
/// overflow.
#[inline]
pub const fn entropy_compress_bound(input_len: usize) -> usize {
    input_len
        .saturating_add(9)
        .saturating_add(input_len / BLOCK)
}

/// Returns the worst-case compressed size in bytes for compressing an input of
/// `input_len` bytes into the given [`StreamFormat`].
#[inline]
pub const fn compress_bound(input_len: usize, format: StreamFormat) -> usize {
    match format {
        StreamFormat::Light => light_compress_bound(input_len),
        StreamFormat::Heavy => heavy_compress_bound(input_len),
        StreamFormat::Entropy => entropy_compress_bound(input_len),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_headers_and_rejects_invalid_tags() {
        for (tag, expected) in [
            (0x00_u8, StreamFormat::Light),
            (0x01, StreamFormat::Heavy),
            (0x05, StreamFormat::Heavy),
            (0x02, StreamFormat::Entropy),
        ] {
            let raw = (u64::from(tag) << 56) | 12345;
            let hdr = parse_header(&raw.to_le_bytes()).unwrap();
            assert_eq!(hdr.format(), expected);
            assert_eq!(hdr.decompressed_size(), 12345);
            assert_eq!(decompressed_size(&raw.to_le_bytes()).unwrap(), 12345);
        }

        for bad_tag in [0x03_u8, 0x04, 0x06, 0x07, 0x09, 0x82, 0xff] {
            let raw = (u64::from(bad_tag) << 56) | 128;
            assert_eq!(
                parse_header(&raw.to_le_bytes()),
                Err(DecompressionError::InvalidHeader),
                "tag {bad_tag:#x}"
            );
        }

        assert_eq!(
            parse_header(&[0u8; 7]),
            Err(DecompressionError::InvalidHeader)
        );
        assert_eq!(parse_header(&[]), Err(DecompressionError::InvalidHeader));

        let too_big = (ENTROPY_TAG << 56) | (MAX_SRC_SIZE + 1);
        assert_eq!(
            parse_header(&too_big.to_le_bytes()),
            Err(DecompressionError::InvalidHeader)
        );
    }

    #[test]
    fn compress_bound_matches_upstream_v090() {
        for &(sz, light, heavy, entropy) in &[
            (0_usize, 32_usize, 17_usize, 9_usize),
            (1, 33, 18, 10),
            (16, 48, 33, 25),
            (127, 159, 144, 136),
            (128, 160, 145, 137),
            (129, 161, 146, 138),
            (200, 232, 217, 209),
            (1000, 1035, 1017, 1009),
            (262_144, 263_204, 262_197, 262_154),
            (262_192, 263_252, 262_245, 262_202),
            (262_193, 263_253, 262_246, 262_203),
            (1_000_000, 1_003_953, 1_000_152, 1_000_012),
        ] {
            assert_eq!(light_compress_bound(sz), light, "light sz={sz}");
            assert_eq!(heavy_compress_bound(sz), heavy, "heavy sz={sz}");
            assert_eq!(entropy_compress_bound(sz), entropy, "entropy sz={sz}");
            assert_eq!(compress_bound(sz, StreamFormat::Light), light);
            assert_eq!(compress_bound(sz, StreamFormat::Heavy), heavy);
            assert_eq!(compress_bound(sz, StreamFormat::Entropy), entropy);
        }
    }
}
