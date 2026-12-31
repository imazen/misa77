//! Integration tests for misa77 Light, Heavy, and Entropy decompression,
//! compression, malformed-input refusal, format discrimination, and
//! cooperative cancellation.

use core::sync::atomic::{AtomicUsize, Ordering};
use misa77::{
    DecompressionError, Decompressor, MAX_SRC_SIZE, Stop, StopReason, StreamFormat, Unstoppable,
    compress_bound, decompressed_buffer_bound, decompressed_size, entropy_compress_bound,
    heavy_compress_bound, light_compress_bound, parse_header,
};

#[cfg(feature = "compress")]
use misa77::{CompressionError, CompressionMode, Compressor};

const BLOCK: usize = 1 << 18;
#[cfg(feature = "decode-entropy")]
const PREFIX: usize = 32;
const SUFFIX: usize = 48;

/// Pinned upstream misa77 v0.9.0 (8d437fe4) level 3 Light packet (`0x00`)
/// compressing 1,024 bytes of `((i % 53) ^ ((i / 53) * 3)) as u8`.
const UPSTREAM_L3_LIGHT_PACKET: &[u8] = &[
    0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x3e, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0xe5, 0x6f, 0x01, 0xff, 0xa2, 0x05, 0x7f, 0x01, 0x05, 0x8f, 0x01, 0x05, 0x9f, 0x01, 0x81, 0xa7,
    0x00, 0x02, 0x7f, 0x01, 0x62, 0x8f, 0x01, 0x05, 0x6f, 0x01, 0x05, 0x7f, 0x01, 0x05, 0x8f, 0x01,
    0x05, 0x9f, 0x01, 0x81, 0xa7, 0x00, 0x02, 0x7f, 0x01, 0x62, 0x8f, 0x01, 0x05, 0x6f, 0x01, 0x05,
    0x7f, 0x01, 0x05, 0x8f, 0x01, 0x05, 0x9f, 0x01, 0x81, 0xaf, 0x00, 0x81, 0xbf, 0x00, 0xa5, 0x5f,
    0x01, 0x05, 0x6f, 0x01, 0x81, 0xa7, 0x00, 0x81, 0xa7, 0x00, 0x05, 0x9f, 0x01, 0x05, 0xaf, 0x01,
    0xa5, 0x5f, 0x01, 0x05, 0x6f, 0x01, 0x81, 0x3f, 0x02, 0x81, 0xaf, 0x00, 0x05, 0x9f, 0x01, 0x05,
    0xaf, 0x01, 0xa5, 0x5f, 0x01, 0x05, 0x6f, 0x01, 0x81, 0x3f, 0x02, 0x81, 0xaf, 0x00, 0x05, 0x9f,
    0x01, 0x05, 0xaf, 0x01, 0xa1, 0x2f, 0x02, 0x82, 0x5f, 0x01, 0x65, 0x6f, 0x01, 0x05, 0x7f, 0x01,
    0x05, 0x8f, 0x01, 0x05, 0x9f, 0x01, 0xa1, 0x37, 0x02, 0x82, 0x5f, 0x01, 0x65, 0x6f, 0x01, 0x05,
    0x7f, 0x01, 0x05, 0x8f, 0x01, 0x05, 0x9f, 0x01, 0xa5, 0x5f, 0x01, 0x05, 0x6f, 0x01, 0x0d, 0x1f,
    0x03, 0x0d, 0x3f, 0x03, 0xa5, 0x5f, 0x01, 0x05, 0x6f, 0x01, 0x0d, 0x1f, 0x03, 0x0d, 0x3f, 0x03,
    0xa5, 0x5f, 0x01, 0x03, 0x02, 0x01, 0x00, 0x07, 0x00, 0x01, 0x02, 0x03, 0x04, 0x1d, 0x1c, 0x1f,
    0x1e, 0x19, 0x20, 0x23, 0x22, 0x29, 0x28, 0x2b, 0x2a, 0x1a, 0x1b, 0x18, 0x19, 0x1e, 0x27, 0x24,
    0x25, 0x2e, 0x2f, 0x2c, 0x2d, 0x17, 0x16, 0x15, 0x14, 0x13, 0x3f, 0x3e, 0x3d, 0x3c, 0x37, 0x36,
    0x35, 0x34, 0x14, 0x15, 0x16, 0x17, 0x10, 0x3c, 0x3d, 0x3e, 0x3f, 0x34, 0x35, 0x36, 0x37, 0x11,
    0x10, 0x13, 0x12, 0x15, 0x39, 0x38, 0x3b, 0x3a, 0x31, 0x30, 0x33, 0x32, 0x2e, 0x2f, 0x2c, 0x2d,
    0x2a, 0x36, 0x37, 0x34, 0x35, 0x3e, 0x3f, 0x3c, 0x3d, 0x36, 0x35, 0x34, 0x3b, 0x3a, 0x39, 0x38,
    0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x3b, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08,
    0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18,
    0x19, 0x1a, 0x1b, 0x1c, 0x1d, 0x1e, 0x1f, 0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2a, 0x2b, 0x2c, 0x2d, 0x2e, 0x2f, 0x30, 0x31, 0x32, 0x33, 0x34, 0x03, 0x02, 0x01, 0x00,
    0x07, 0x06, 0x05, 0x04, 0x0b, 0x0a, 0x09, 0x08, 0x0f, 0x0e, 0x0d, 0x0c, 0x13, 0x12, 0x11, 0x10,
    0x17, 0x16, 0x15, 0x14, 0x1b, 0x1a, 0x19, 0x18, 0x1f, 0x1e, 0x1d, 0x1c, 0x23, 0x22, 0x21, 0x20,
    0x27, 0x26, 0x25, 0x24, 0x2b, 0x2a, 0x29, 0x28, 0x2f, 0x2e, 0x2d, 0x2c, 0x33, 0x32, 0x31, 0x30,
    0x37, 0x06, 0x07, 0x04, 0x05, 0x02, 0x03, 0x00, 0x01, 0x0e, 0x0f, 0x0c, 0x0d, 0x0a, 0x0b, 0x08,
    0x09, 0x16, 0x17, 0x14, 0x15, 0x12, 0x13, 0x10, 0x11, 0x1e, 0x1f, 0x1c, 0x1d, 0x1a, 0x1b, 0x18,
    0x19, 0x26, 0x27, 0x24, 0x25, 0x22, 0x23, 0x20, 0x21, 0x2e, 0x2f, 0x2c, 0x2d, 0x2a, 0x2b, 0x28,
    0x29, 0x36, 0x37, 0x34, 0x35, 0x32, 0x09, 0x08, 0x0b, 0x0a, 0x0d, 0x0c, 0x0f, 0x0e, 0x01, 0x00,
    0x03, 0x02, 0x05, 0x04, 0x07, 0x06, 0x19, 0x18, 0x1b, 0x1a, 0x1d, 0x1c, 0x1f, 0x1e, 0x11, 0x10,
    0x13, 0x12, 0x15, 0x14, 0x17, 0x16, 0x29, 0x28, 0x2b, 0x2a, 0x2d, 0x2c, 0x2f, 0x2e, 0x21, 0x20,
    0x23, 0x22, 0x25, 0x24, 0x27, 0x26, 0x39, 0x38, 0x3b, 0x3a, 0x3d, 0x0c, 0x0d, 0x0e, 0x0f, 0x08,
    0x09, 0x0a, 0x0b, 0x04, 0x05, 0x06, 0x07, 0x00, 0x01, 0x02, 0x03, 0x1c, 0x1d, 0x1e, 0x1f, 0x18,
    0x19, 0x1a, 0x1b, 0x14, 0x15, 0x16, 0x17, 0x10, 0x11, 0x12, 0x13, 0x2c, 0x2d, 0x2e, 0x2f, 0x28,
    0x29, 0x2a, 0x2b, 0x24, 0x25, 0x26, 0x27, 0x20, 0x21, 0x22, 0x23, 0x3c, 0x3d, 0x3e, 0x3f, 0x38,
    0x0f, 0x0e, 0x0d, 0x0c, 0x0b, 0x0a, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01, 0x00,
    0x1f, 0x1e, 0x1d, 0x1c, 0x1b, 0x1a, 0x19, 0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10,
    0x2f, 0x2e, 0x2d, 0x2c, 0x2b, 0x2a, 0x29, 0x28, 0x27, 0x26, 0x25, 0x24, 0x23, 0x22, 0x21, 0x20,
    0x3f, 0x3e, 0x3d, 0x3c, 0x3b, 0x12, 0x13, 0x10, 0x11, 0x16, 0x17, 0x14, 0x15, 0x1a, 0x1b, 0x18,
    0x19, 0x1e, 0x1f, 0x1c, 0x1d, 0x02, 0x03, 0x00, 0x01, 0x06, 0x07, 0x04, 0x05, 0x0a, 0x0b, 0x08,
    0x09, 0x0e, 0x0f, 0x0c, 0x0d, 0x32, 0x33, 0x30, 0x31, 0x36, 0x37, 0x34, 0x35, 0x3a, 0x3b, 0x38,
    0x39, 0x3e, 0x3f, 0x3c, 0x3d, 0x22, 0x23, 0x20, 0x21, 0x26, 0x15, 0x14, 0x17, 0x16, 0x11, 0x10,
    0x13, 0x12, 0x1d, 0x1c, 0x1f, 0x1e, 0x19, 0x18, 0x1b, 0x1a, 0x05, 0x04, 0x07, 0x06, 0x01, 0x00,
    0x03, 0x02, 0x0d, 0x0c, 0x0f, 0x0e, 0x09, 0x08, 0x0b, 0x0a, 0x35, 0x34, 0x37, 0x36, 0x31, 0x30,
    0x33, 0x32, 0x3d, 0x3c, 0x3f, 0x3e, 0x39, 0x38, 0x3b, 0x3a, 0x25, 0x24, 0x27, 0x26, 0x21, 0x3e,
    0x3f, 0x3c, 0x3d, 0x3a, 0x3b, 0x38, 0x39, 0x26, 0x27, 0x24, 0x25, 0x22, 0x23, 0x20, 0x21, 0x2e,
    0x2f, 0x2c, 0x2d, 0x2a, 0x2b, 0x28, 0x29, 0x16, 0x17, 0x14, 0x15, 0x12, 0x13, 0x10, 0x11, 0x1e,
    0x1f, 0x1c, 0x1d, 0x1a, 0x1b, 0x18, 0x19, 0x06, 0x07, 0x04, 0x05, 0x02, 0x39, 0x38, 0x3b, 0x3a,
    0x3d, 0x3c, 0x3f, 0x3e, 0x31, 0x30, 0x33, 0x32, 0x35, 0x34, 0x37, 0x36, 0x29,
];

/// Pinned upstream misa77 v0.9.0 (8d437fe4) level 6 Heavy packet (`0x05`,
/// `codebook_s`) compressing 1,024 bytes of `((i % 53) ^ ((i / 53) * 3)) as u8`.
const UPSTREAM_L6_HEAVY_PACKET: &[u8] = &[
    0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x05, 0x7b, 0x00, 0x00, 0xaf, 0x00, 0x00, 0x3f, 0x01,
    0x00, 0x07, 0x06, 0x04, 0x8a, 0x3d, 0x3d, 0x8a, 0x3d, 0x3d, 0x3d, 0x3d, 0x3d, 0x3d, 0x3d, 0xcb,
    0x3d, 0x3d, 0x3d, 0x3d, 0x3d, 0x3d, 0x3d, 0x3d, 0x3d, 0x3d, 0x3d, 0xcb, 0xc8, 0x3d, 0x3d, 0xc8,
    0x3d, 0x8a, 0xfb, 0x59, 0x3d, 0x3d, 0x3d, 0x3d, 0x3d, 0x3d, 0x3d, 0xdc, 0x3d, 0x2d, 0x1f, 0x1f,
    0x23, 0x8a, 0x25, 0x28, 0x1f, 0x1f, 0x1f, 0x1f, 0x8a, 0x25, 0x28, 0x1f, 0x1f, 0x1f, 0x1f, 0x3d,
    0x3d, 0x3d, 0x3d, 0x25, 0x1f, 0x1f, 0x3d, 0xc8, 0x3d, 0x1f, 0x1f, 0x25, 0x1f, 0x1f, 0x3d, 0x3d,
    0x3d, 0x3d, 0x1f, 0x1f, 0x25, 0x1f, 0x1f, 0x3d, 0x3d, 0x3d, 0x3d, 0x1f, 0x1f, 0x25, 0x8a, 0x25,
    0x50, 0x1f, 0x1f, 0x1f, 0x25, 0x3d, 0x3d, 0x3d, 0x3d, 0x1f, 0x1f, 0x1f, 0x1f, 0x25, 0x1f, 0x1f,
    0x58, 0x58, 0x25, 0x1f, 0x1f, 0x58, 0x58, 0x25, 0x1f, 0x1f, 0x58, 0x20, 0xa7, 0xaf, 0xb7, 0xa7,
    0xaf, 0xb7, 0xbf, 0xa7, 0xaf, 0xb7, 0xbf, 0xa7, 0xaf, 0xb7, 0xbf, 0xa7, 0xaf, 0xb7, 0xbf, 0xa7,
    0xaf, 0xb7, 0xbf, 0x9f, 0xa7, 0xbf, 0xc7, 0xa7, 0xbf, 0x00, 0x97, 0x9f, 0xa7, 0xaf, 0xb7, 0xbf,
    0xc7, 0xcf, 0xaf, 0xb7, 0x6f, 0x01, 0x7f, 0x01, 0x8f, 0x01, 0x9f, 0x01, 0xa7, 0x7f, 0x01, 0x8f,
    0x01, 0x6f, 0x01, 0x7f, 0x01, 0x8f, 0x01, 0x9f, 0x01, 0xa7, 0x7f, 0x01, 0x8f, 0x01, 0x6f, 0x01,
    0x7f, 0x01, 0x8f, 0x01, 0x9f, 0x01, 0xa7, 0xaf, 0xb7, 0xbf, 0x8f, 0x01, 0x5f, 0x01, 0x6f, 0x01,
    0x9f, 0xa7, 0x9f, 0x01, 0xaf, 0x01, 0x9f, 0x01, 0x5f, 0x01, 0x6f, 0x01, 0x97, 0x9f, 0xa7, 0xaf,
    0x9f, 0x01, 0xaf, 0x01, 0x9f, 0x01, 0x5f, 0x01, 0x6f, 0x01, 0x97, 0x9f, 0xa7, 0xaf, 0x9f, 0x01,
    0xaf, 0x01, 0x9f, 0x01, 0x87, 0x5f, 0x01, 0x6f, 0x01, 0x7f, 0x01, 0x8f, 0x01, 0x9f, 0x01, 0xaf,
    0x01, 0xa7, 0xaf, 0xb7, 0xbf, 0x6f, 0x01, 0x7f, 0x01, 0x8f, 0x01, 0x9f, 0x01, 0xaf, 0x01, 0x5f,
    0x01, 0x6f, 0x01, 0x1f, 0x03, 0x3f, 0x03, 0x9f, 0x01, 0x5f, 0x01, 0x6f, 0x01, 0x1f, 0x03, 0x3f,
    0x03, 0x9f, 0x01, 0x5f, 0x01, 0x6f, 0x01, 0x1f, 0x03, 0x9f, 0x01, 0x00, 0x01, 0x02, 0x03, 0x04,
    0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f, 0x10, 0x11, 0x12, 0x13, 0x14,
    0x15, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x1d, 0x1e, 0x1f, 0x20, 0x21, 0x22, 0x23, 0x24,
    0x25, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x2b, 0x2c, 0x2d, 0x2e, 0x2f, 0x30, 0x31, 0x32, 0x33, 0x34,
    0x03, 0x02, 0x01, 0x00, 0x07, 0x06, 0x05, 0x04, 0x0b, 0x0a, 0x09, 0x08, 0x0f, 0x0e, 0x0d, 0x0c,
    0x13, 0x12, 0x11, 0x10, 0x17, 0x16, 0x15, 0x14, 0x1b, 0x1a, 0x19, 0x18, 0x1f, 0x1e, 0x1d, 0x1c,
    0x23, 0x22, 0x21, 0x20, 0x27, 0x26, 0x25, 0x24, 0x2b, 0x2a, 0x29, 0x28, 0x2f, 0x2e, 0x2d, 0x2c,
    0x33, 0x32, 0x31, 0x30, 0x37, 0x06, 0x07, 0x04, 0x05, 0x02, 0x03, 0x00, 0x01, 0x0e, 0x0f, 0x0c,
    0x0d, 0x0a, 0x0b, 0x08, 0x09, 0x16, 0x17, 0x14, 0x15, 0x12, 0x13, 0x10, 0x11, 0x1e, 0x1f, 0x1c,
    0x1d, 0x1a, 0x1b, 0x18, 0x19, 0x26, 0x27, 0x24, 0x25, 0x22, 0x23, 0x20, 0x21, 0x2e, 0x2f, 0x2c,
    0x2d, 0x2a, 0x2b, 0x28, 0x29, 0x36, 0x37, 0x34, 0x35, 0x32, 0x09, 0x08, 0x0b, 0x0a, 0x0d, 0x0c,
    0x0f, 0x0e, 0x01, 0x00, 0x03, 0x02, 0x05, 0x04, 0x07, 0x06, 0x19, 0x18, 0x1b, 0x1a, 0x1d, 0x1c,
    0x1f, 0x1e, 0x11, 0x10, 0x13, 0x12, 0x15, 0x14, 0x17, 0x16, 0x29, 0x28, 0x2b, 0x2a, 0x2d, 0x2c,
    0x2f, 0x2e, 0x21, 0x20, 0x23, 0x22, 0x25, 0x24, 0x27, 0x26, 0x39, 0x38, 0x3b, 0x3a, 0x3d, 0x00,
    0x01, 0x02, 0x03, 0x3c, 0x3d, 0x3e, 0x3f, 0x38, 0x3f, 0x3e, 0x3d, 0x3c, 0x3b, 0x16, 0x17, 0x14,
    0x15, 0x06, 0x07, 0x04, 0x05, 0x32, 0x33, 0x30, 0x31, 0x3a, 0x3b, 0x38, 0x39, 0x3e, 0x3f, 0x3c,
    0x3d, 0x26, 0x35, 0x34, 0x37, 0x36, 0x31, 0x30, 0x33, 0x32, 0x3d, 0x3c, 0x3f, 0x3e, 0x39, 0x21,
    0x00, 0x38, 0x39, 0x3a, 0x3b, 0x35, 0x36, 0x37, 0x3b, 0x3a, 0x39, 0x38, 0x36, 0x35, 0x34, 0x35,
    0x34, 0x37, 0x36, 0x2a, 0x2b, 0x28, 0x29, 0x27, 0x24, 0x25, 0x10, 0x11, 0x1e, 0x1f, 0x1c, 0x1d,
    0x1a, 0x1b, 0x18, 0x19, 0x06, 0x07, 0x04, 0x05, 0x02, 0x39, 0x38, 0x3b, 0x3a, 0x3d, 0x3c, 0x3f,
    0x3e, 0x31, 0x30, 0x33, 0x32, 0x35, 0x34, 0x37, 0x36, 0x29,
];

/// Pinned upstream misa77 v0.9.0 (8d437fe4) level 13 Entropy packet (`0x02`)
/// compressing 8,765 bytes of `((i % 97) + (i / 97) % 7) as u8` (DELTA block).
const UPSTREAM_L13_DELTA_PACKET: &[u8] = &[
    0x3d, 0x22, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x02, 0x15, 0x01, 0x00, 0x23, 0x00, 0x00, 0x01,
    0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01, 0x01, 0x01, 0x6b, 0x00, 0x00,
    0x01, 0x01, 0x40, 0x01, 0x10, 0x00, 0x00, 0x02, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0xa0, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x20, 0x54, 0x55, 0x45, 0x44, 0x14, 0x04, 0x00, 0x00, 0x80, 0x0b, 0x00, 0x00, 0x58, 0x01, 0x00,
    0x00, 0x00, 0x0d, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xf8, 0x12, 0x00, 0x00, 0xc0,
    0x02, 0x00, 0x00, 0x40, 0x01, 0x00, 0x00, 0xc0, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0xc0,
    0x03, 0x00, 0x00, 0xc0, 0x01, 0x04, 0x00, 0x04, 0x00, 0x03, 0x00, 0x04, 0x00, 0x03, 0x00, 0x04,
    0x00, 0x04, 0x00, 0x04, 0x00, 0x04, 0x00, 0x04, 0x00, 0x04, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0xa1, 0x01, 0x9a, 0xa1, 0x41, 0x87,
    0x02, 0x02, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c,
    0x0d, 0x0e, 0x0f, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b, 0x1c,
    0x1d, 0x1e, 0x1f, 0x59, 0x5a, 0x5b, 0x5c, 0x5d, 0x5e, 0x5f, 0x60, 0x61, 0x62, 0x63, 0x64, 0x65,
    0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15,
    0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x1d, 0x1e, 0x1f, 0x20, 0x21, 0x22, 0x23, 0x24, 0x25,
    0x26, 0x27, 0x28,
];

struct StopAfter {
    limit: usize,
    reason: StopReason,
    checks: AtomicUsize,
}

impl StopAfter {
    fn new(limit: usize, reason: StopReason) -> Self {
        Self {
            limit,
            reason,
            checks: AtomicUsize::new(0),
        }
    }
}

impl Stop for StopAfter {
    fn check(&self) -> Result<(), StopReason> {
        if self.checks.fetch_add(1, Ordering::Relaxed) >= self.limit {
            Err(self.reason)
        } else {
            Ok(())
        }
    }
}

fn synthetic_1024() -> Vec<u8> {
    (0..1024)
        .map(|i| ((i % 53) ^ ((i / 53) * 3)) as u8)
        .collect()
}

#[cfg(feature = "decode-entropy")]
fn synthetic_entropy_8765() -> Vec<u8> {
    (0..8765).map(|i| (i % 97 + i / 97 % 7) as u8).collect()
}

#[cfg(any(not(feature = "decode-entropy"), feature = "compress"))]
const UNSUPPORTED_ENTROPY: DecompressionError =
    DecompressionError::UnsupportedFormat(StreamFormat::Entropy);

#[cfg(any(not(feature = "decode-entropy"), feature = "compress"))]
fn assert_entropy_rejected_unchanged(
    decompressor: &mut Decompressor,
    input: &[u8],
    out: &mut [u8],
    stop: impl Stop,
    context: &str,
) {
    let sentinel = 0xa5_u8;
    out.fill(sentinel);
    assert_eq!(
        decompressor.decompress(input, out, stop),
        Err(UNSUPPORTED_ENTROPY),
        "{context}"
    );
    assert!(
        out.iter().all(|&b| b == sentinel),
        "{context}: output buffer was modified on UnsupportedFormat"
    );
}

fn assert_pinned_decode(
    decompressor: &mut Decompressor,
    packet: &[u8],
    expected: &[u8],
    context: &str,
) {
    let mut out = vec![0xa5_u8; expected.len() + 32];
    let outcome = decompressor
        .decompress(packet, &mut out, Unstoppable)
        .unwrap_or_else(|e| panic!("{context}: {e:?}"));
    assert_eq!(outcome.input_consumed, packet.len(), "{context}");
    assert_eq!(outcome.output_written, expected.len(), "{context}");
    assert_eq!(&out[..expected.len()], expected, "{context}");
    assert!(
        out[expected.len()..].iter().all(|&b| b == 0xa5),
        "{context}"
    );
    #[cfg(feature = "alloc")]
    {
        assert_eq!(
            decompressor
                .decompress_to_vec(packet, Unstoppable)
                .unwrap_or_else(|e| panic!("{context} decompress_to_vec: {e:?}")),
            expected,
            "{context} decompress_to_vec"
        );
        assert_eq!(
            misa77::decompress(packet, expected.len())
                .unwrap_or_else(|e| panic!("{context} oneshot: {e:?}")),
            expected,
            "{context} oneshot"
        );
    }
}

#[test]
fn header_parsing_distinguishes_all_formats_and_bounds() {
    for (tag, fmt) in [
        (0x00_u8, StreamFormat::Light),
        (0x01, StreamFormat::Heavy),
        (0x05, StreamFormat::Heavy),
        (0x02, StreamFormat::Entropy),
    ] {
        let mut buf = ((u64::from(tag) << 56) | 4096).to_le_bytes().to_vec();
        buf.extend_from_slice(&[0u8; 32]);
        let hdr = parse_header(&buf).unwrap();
        assert_eq!(hdr.format(), fmt);
        assert_eq!(hdr.decompressed_size(), 4096);
        assert_eq!(decompressed_size(&buf).unwrap(), 4096);
        assert_eq!(decompressed_buffer_bound(4096), 4096);
    }
    assert_eq!(light_compress_bound(0), 32);
    assert_eq!(heavy_compress_bound(0), 17);
    assert_eq!(entropy_compress_bound(0), 9);
    assert_eq!(compress_bound(0, StreamFormat::Light), 32);
    assert_eq!(compress_bound(0, StreamFormat::Heavy), 17);
    assert_eq!(compress_bound(0, StreamFormat::Entropy), 9);
    assert_eq!(entropy_compress_bound(BLOCK + SUFFIX), BLOCK + SUFFIX + 10);
    assert_eq!(
        parse_header(&(((2_u64 << 56) | (MAX_SRC_SIZE + 1)).to_le_bytes())),
        Err(DecompressionError::InvalidHeader)
    );
    for invalid_tag in [0x03_u8, 0x04, 0x06, 0x42, 0x82, 0xff] {
        let mut frame = ((u64::from(invalid_tag) << 56) | 200)
            .to_le_bytes()
            .to_vec();
        frame.resize(128, 0);
        let mut out = vec![0u8; 256];
        assert_eq!(
            Decompressor::new().decompress(&frame, &mut out, Unstoppable),
            Err(DecompressionError::InvalidHeader),
            "tag={invalid_tag:#x}"
        );
    }
}

#[cfg(not(feature = "decode-entropy"))]
#[test]
fn disabled_entropy_rejected_before_output_allocation_or_writes() {
    assert_eq!(Decompressor::working_memory_bound(), 0);
    let mut decompressor = Decompressor::new();
    let mut out = vec![0u8; 10_000];
    assert_entropy_rejected_unchanged(
        &mut decompressor,
        UPSTREAM_L13_DELTA_PACKET,
        &mut out,
        Unstoppable,
        "disabled entropy decompress",
    );
    // Format gating runs before output sizing, configured limits, or Stop.
    assert_eq!(
        Decompressor::new()
            .with_max_output_size(Some(0))
            .decompress(
                UPSTREAM_L13_DELTA_PACKET,
                &mut [],
                StopAfter::new(0, StopReason::Cancelled),
            ),
        Err(UNSUPPORTED_ENTROPY)
    );
    // Header validation still runs before format gating.
    let invalid = ((0x02u64 << 56) | (MAX_SRC_SIZE + 1)).to_le_bytes();
    assert_eq!(
        decompressor.decompress(&invalid, &mut out, Unstoppable),
        Err(DecompressionError::InvalidHeader)
    );
    #[cfg(feature = "alloc")]
    {
        assert_eq!(
            decompressor.decompress_to_vec(UPSTREAM_L13_DELTA_PACKET, Unstoppable),
            Err(UNSUPPORTED_ENTROPY)
        );
        // Even an oversized Entropy header must fail before sizing the Vec,
        // both with no max_output_size set and with an explicit limit.
        let huge = ((0x02u64 << 56) | MAX_SRC_SIZE).to_le_bytes();
        assert_eq!(
            decompressor.decompress_to_vec(&huge, Unstoppable),
            Err(UNSUPPORTED_ENTROPY)
        );
        assert_eq!(misa77::decompress(&huge, 0), Err(UNSUPPORTED_ENTROPY));
    }
}

#[test]
fn upstream_light_and_heavy_packets_exact_and_refusals() {
    let expected = synthetic_1024();
    let mut decompressor = Decompressor::new();

    for (label, packet, expected_fmt) in [
        ("light_l3", UPSTREAM_L3_LIGHT_PACKET, StreamFormat::Light),
        ("heavy_l6", UPSTREAM_L6_HEAVY_PACKET, StreamFormat::Heavy),
    ] {
        let hdr = parse_header(packet).unwrap();
        assert_eq!(hdr.format(), expected_fmt, "{label}");
        assert_eq!(hdr.decompressed_size() as usize, expected.len(), "{label}");

        assert_pinned_decode(&mut decompressor, packet, &expected, label);
        let mut out = vec![0u8; expected.len() + 32];

        // Truncated at every single byte boundary.
        for end in 0..packet.len() {
            let err = decompressor
                .decompress(&packet[..end], &mut out, Unstoppable)
                .unwrap_err();
            if end < 8 {
                assert_eq!(err, DecompressionError::InvalidHeader, "{label} end={end}");
            } else {
                assert_eq!(err, DecompressionError::BadData, "{label} end={end}");
            }
        }

        // Trailing garbage byte must be rejected.
        let mut padded = packet.to_vec();
        padded.push(0);
        assert_eq!(
            decompressor.decompress(&padded, &mut out, Unstoppable),
            Err(DecompressionError::BadData),
            "{label}"
        );

        // Output buffer too small.
        assert_eq!(
            decompressor.decompress(packet, &mut out[..expected.len() - 1], Unstoppable),
            Err(DecompressionError::InsufficientSpace),
            "{label}"
        );

        // Configured max_output_size limit.
        let mut limited = Decompressor::new().with_max_output_size(Some(expected.len() - 1));
        assert_eq!(
            limited.decompress(packet, &mut out, Unstoppable),
            Err(DecompressionError::OutputLimitExceeded),
            "{label}"
        );
        #[cfg(feature = "alloc")]
        assert_eq!(
            misa77::decompress(packet, expected.len() - 1),
            Err(DecompressionError::OutputLimitExceeded),
            "{label}"
        );

        // Immediate cancellation.
        let immediate = StopAfter::new(0, StopReason::Cancelled);
        assert_eq!(
            decompressor.decompress(packet, &mut out, immediate),
            Err(DecompressionError::Stopped(StopReason::Cancelled)),
            "{label}"
        );

        // Single-byte mutations never panic.
        for pos in 0..packet.len() {
            for xor in [0x01_u8, 0x80, 0xff] {
                let mut mutated = packet.to_vec();
                mutated[pos] ^= xor;
                let mut buf = vec![0u8; 4096];
                let _ = decompressor.decompress(&mutated, &mut buf, Unstoppable);
            }
        }
    }
}

#[test]
fn light_and_heavy_crafted_malformed_inputs_never_panic() {
    let mut decompressor = Decompressor::new();
    let mut out = vec![0u8; 4096];

    // Heavy: R token (code 16 = R(0, 16)) before any S/N/F sets repeat distance MUST fail.
    {
        let mut pkt = ((0x05_u64 << 56) | 64).to_le_bytes().to_vec();
        pkt.extend_from_slice(&[1, 0, 0]); // tok_cnt = 1
        pkt.extend_from_slice(&[0, 0, 0]); // off_cnt = 0
        pkt.extend_from_slice(&[48, 0, 0]); // lit_cnt = 48 (48 trailing after 16 repeat)
        pkt.push(16); // R(0, 16) with unset repeat!
        pkt.extend_from_slice(&[0x42; 48]);
        assert_eq!(
            decompressor.decompress(&pkt, &mut out, Unstoppable),
            Err(DecompressionError::BadData)
        );
    }

    // Heavy: unused trailing offset bytes (off_cnt > consumed) MUST fail.
    {
        let mut pkt = ((0x05_u64 << 56) | 64).to_le_bytes().to_vec();
        pkt.extend_from_slice(&[0, 0, 0]); // tok_cnt = 0
        pkt.extend_from_slice(&[1, 0, 0]); // off_cnt = 1 (unconsumed!)
        pkt.extend_from_slice(&[64, 0, 0]); // lit_cnt = 64
        pkt.push(0x99); // stray offset byte
        pkt.extend_from_slice(&[0x42; 64]);
        assert_eq!(
            decompressor.decompress(&pkt, &mut out, Unstoppable),
            Err(DecompressionError::BadData)
        );
    }

    // Light: invalid match_bits m' = 0 (m = 3 < min_match_len=4) and m' = 30, 31 (m > 32) MUST fail.
    for bad_m_bits in [0_u8, 30, 31] {
        let mut pkt = (100_u64).to_le_bytes().to_vec(); // tag 0x00, n = 100
        let lit_len = 40_usize;
        let match_len = usize::from(bad_m_bits) + 3;
        let suffix_len = 100 - lit_len - match_len;
        pkt.extend_from_slice(&(suffix_len as u64).to_le_bytes());
        // Control: lit_len = 7 + 33 = 40, bad match bits, dis_small = 0 (dis = 33).
        pkt.push((7 << 5) | bad_m_bits);
        pkt.extend_from_slice(&0_u16.to_le_bytes());
        pkt.push((lit_len - 7) as u8);
        pkt.extend_from_slice(&vec![0x11; lit_len]);
        pkt.extend_from_slice(&vec![0x22; suffix_len]);
        assert_eq!(
            decompressor.decompress(&pkt, &mut out, Unstoppable),
            Err(DecompressionError::BadData),
            "bad_m_bits={bad_m_bits}"
        );
    }

    // Light: literal_suffix_cnt < 32 MUST fail.
    {
        let mut pkt = (64_u64).to_le_bytes().to_vec();
        pkt.extend_from_slice(&31_u64.to_le_bytes());
        pkt.extend_from_slice(&[0u8; 64]);
        assert_eq!(
            decompressor.decompress(&pkt, &mut out, Unstoppable),
            Err(DecompressionError::BadData)
        );
    }

    // Deterministic garbage sweep across Light (0x00), Heavy A (0x01), Heavy S (0x05).
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next_u8 = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 56) as u8
    };
    for tag in [0x00_u64, 0x01, 0x05] {
        for case in 0..256 {
            let declared = (case * 11) % 2048;
            let payload_len = (case * 17) % 300;
            let mut garbage = ((tag << 56) | declared as u64).to_le_bytes().to_vec();
            for _ in 0..payload_len {
                garbage.push(next_u8());
            }
            let _ = decompressor.decompress(&garbage, &mut out, Unstoppable);
        }
    }
}

#[cfg(feature = "decode-entropy")]
#[test]
fn upstream_level13_delta_packet_exact_and_refusals() {
    assert!(Decompressor::working_memory_bound() > 0);
    let expected = synthetic_entropy_8765();
    let hdr = parse_header(UPSTREAM_L13_DELTA_PACKET).unwrap();
    assert_eq!(hdr.format(), StreamFormat::Entropy);
    assert_eq!(hdr.decompressed_size() as usize, expected.len());

    let mut decompressor = Decompressor::new();
    assert_pinned_decode(
        &mut decompressor,
        UPSTREAM_L13_DELTA_PACKET,
        &expected,
        "entropy_l13",
    );
    let mut out = vec![0u8; expected.len() + 32];

    // Truncated at every single byte boundary.
    for end in 0..UPSTREAM_L13_DELTA_PACKET.len() {
        let err = decompressor
            .decompress(&UPSTREAM_L13_DELTA_PACKET[..end], &mut out, Unstoppable)
            .unwrap_err();
        if end < 8 {
            assert_eq!(err, DecompressionError::InvalidHeader);
        } else {
            assert_eq!(err, DecompressionError::BadData);
        }
    }

    // Trailing garbage.
    let mut padded = UPSTREAM_L13_DELTA_PACKET.to_vec();
    padded.push(0);
    assert_eq!(
        decompressor.decompress(&padded, &mut out, Unstoppable),
        Err(DecompressionError::BadData)
    );

    // Caller buffer too small.
    assert_eq!(
        decompressor.decompress(
            UPSTREAM_L13_DELTA_PACKET,
            &mut out[..expected.len() - 1],
            Unstoppable
        ),
        Err(DecompressionError::InsufficientSpace)
    );

    // Mutated header size.
    for delta_size in [-1_isize, 1, 64, -8000] {
        let mut forged = UPSTREAM_L13_DELTA_PACKET.to_vec();
        let new_len = (expected.len() as isize + delta_size) as u64;
        forged[..8].copy_from_slice(&((2_u64 << 56) | new_len).to_le_bytes());
        let mut big_out = vec![0u8; expected.len() + 128];
        assert_eq!(
            decompressor.decompress(&forged, &mut big_out, Unstoppable),
            Err(DecompressionError::BadData),
            "delta_size={delta_size}"
        );
    }

    // Configured max_output_size limit.
    let mut limited = Decompressor::new().with_max_output_size(Some(expected.len() - 1));
    assert_eq!(limited.max_output_size(), Some(expected.len() - 1));
    assert_eq!(
        limited.decompress(UPSTREAM_L13_DELTA_PACKET, &mut out, Unstoppable),
        Err(DecompressionError::OutputLimitExceeded)
    );
    let mut exact_limit = Decompressor::new().with_max_output_size(Some(expected.len()));
    exact_limit
        .decompress(UPSTREAM_L13_DELTA_PACKET, &mut out, Unstoppable)
        .unwrap();

    // Cooperative cancellation.
    let immediate = StopAfter::new(0, StopReason::Cancelled);
    assert_eq!(
        decompressor.decompress(UPSTREAM_L13_DELTA_PACKET, &mut out, immediate),
        Err(DecompressionError::Stopped(StopReason::Cancelled))
    );
    let mid = StopAfter::new(2, StopReason::TimedOut);
    assert_eq!(
        decompressor.decompress(UPSTREAM_L13_DELTA_PACKET, &mut out, mid),
        Err(DecompressionError::Stopped(StopReason::TimedOut))
    );
}

#[cfg(feature = "decode-entropy")]
#[test]
fn mixed_offset_planes_1_2_3_byte_and_flag_refusals() {
    let len = BLOCK + 9 + SUFFIX;
    let history: Vec<u8> = (0..BLOCK)
        .map(|i| (i ^ (i >> 9) ^ (i >> 16)) as u8)
        .collect();
    let mut packet = ((2_u64 << 56) | len as u64).to_le_bytes().to_vec();
    packet.push(4);
    packet.extend_from_slice(&history[PREFIX..]);
    packet.push(0);
    for count in [3_u8, 0, 1, 1, 1] {
        packet.extend_from_slice(&[count, 0, 0]);
    }
    packet.extend_from_slice(&[0, 0]);
    let commands = packet.len();
    packet.extend_from_slice(&[131; 3]);
    packet.extend_from_slice(&[0, 44, 1, 0, 0, 1, 0b101, 0b10]);
    let flags = packet.len() - 2;
    packet.extend_from_slice(&history[..PREFIX]);
    packet.extend_from_slice(&[0x71; SUFFIX]);

    let mut expected = history;
    for distance in [332_usize, 32, 65_568] {
        let from = expected.len() - distance;
        expected.extend_from_within(from..from + 3);
    }
    expected.extend_from_slice(&[0x71; SUFFIX]);

    let mut out = vec![0xa5; len + 16];
    let mut decompressor = Decompressor::new();
    let r = decompressor
        .decompress(&packet, &mut out, Unstoppable)
        .unwrap();
    assert_eq!(r.output_written, len);
    assert_eq!(&out[..len], &expected[..]);
    assert_eq!(&out[len..], &[0xa5; 16]);

    for (at, byte) in [
        (flags, 0b1000_0101),
        (flags, 0b001),
        (flags + 1, 0b1000_0010),
        (flags + 1, 0),
        (commands, 130),
    ] {
        let mut forged = packet.clone();
        forged[at] = byte;
        out[BLOCK..len].fill(0xa5);
        assert_eq!(
            decompressor.decompress(&forged, &mut out, Unstoppable),
            Err(DecompressionError::BadData)
        );
        assert!(out[BLOCK..].iter().all(|&v| v == 0xa5));
    }
}

#[cfg(feature = "decode-entropy")]
#[test]
fn crafted_malformed_entropy_headers_and_random_garbage_never_panic() {
    let mut decompressor = Decompressor::new();
    let mut out = vec![0u8; 4096];

    for mode in [5_u8, 6, 127, 255] {
        let mut pkt = ((2_u64 << 56) | 256).to_le_bytes().to_vec();
        pkt.push(mode);
        pkt.resize(8 + 1 + PREFIX + SUFFIX, 0);
        assert_eq!(
            decompressor.decompress(&pkt, &mut out, Unstoppable),
            Err(DecompressionError::BadData)
        );
    }

    {
        let mut pkt = ((2_u64 << 56) | 256).to_le_bytes().to_vec();
        pkt.push(2);
        for count in [1_u8, 0, 0, 0, 0] {
            pkt.extend_from_slice(&[count, 0, 0]);
        }
        pkt.extend_from_slice(&[0, 0]);
        pkt.push(33);
        pkt.resize(pkt.len() + PREFIX + SUFFIX + 8, 0);
        assert_eq!(
            decompressor.decompress(&pkt, &mut out, Unstoppable),
            Err(DecompressionError::BadData)
        );
    }

    {
        let mut pkt = ((2_u64 << 56) | 256).to_le_bytes().to_vec();
        pkt.push(0);
        for count in [1_u8, 0, 0, 0, 0] {
            pkt.extend_from_slice(&[count, 0, 0]);
        }
        pkt.extend_from_slice(&0x0400_u16.to_le_bytes());
        pkt.resize(pkt.len() + PREFIX + SUFFIX + 8, 0);
        assert_eq!(
            decompressor.decompress(&pkt, &mut out, Unstoppable),
            Err(DecompressionError::BadData)
        );
    }

    {
        let mut pkt = ((2_u64 << 56) | 256).to_le_bytes().to_vec();
        pkt.push(0);
        for count in [1_u8, 0, 0, 0, 0] {
            pkt.extend_from_slice(&[count, 0, 0]);
        }
        pkt.extend_from_slice(&0x0002_u16.to_le_bytes());
        pkt.resize(pkt.len() + PREFIX + SUFFIX + 8, 0);
        assert_eq!(
            decompressor.decompress(&pkt, &mut out, Unstoppable),
            Err(DecompressionError::BadData)
        );
    }

    let mut state = 0x1234_5678_9abc_def1_u64;
    let mut next_u8 = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 56) as u8
    };
    for case in 0..512 {
        let declared = (case * 7) % 2048;
        let payload_len = (case * 13) % 300;
        let mut garbage = ((2_u64 << 56) | declared as u64).to_le_bytes().to_vec();
        for _ in 0..payload_len {
            garbage.push(next_u8());
        }
        let _ = decompressor.decompress(&garbage, &mut out, Unstoppable);
    }

    for pos in 0..UPSTREAM_L13_DELTA_PACKET.len() {
        for xor in [0x01_u8, 0x80, 0xff] {
            let mut mutated = UPSTREAM_L13_DELTA_PACKET.to_vec();
            mutated[pos] ^= xor;
            let mut buf = vec![0u8; 16_384];
            let _ = decompressor.decompress(&mutated, &mut buf, Unstoppable);
        }
    }
}

#[cfg(feature = "compress")]
fn entropy_disabled(mode: CompressionMode) -> bool {
    !cfg!(feature = "decode-entropy") && mode.format() == StreamFormat::Entropy
}

#[cfg(feature = "compress")]
fn assert_decompress_for_mode(
    decompressor: &mut Decompressor,
    mode: CompressionMode,
    compressed: &[u8],
    expected: &[u8],
    extra_tail: usize,
    context: &str,
) -> bool {
    let mut out = vec![0x5c_u8; expected.len() + extra_tail];
    if entropy_disabled(mode) {
        assert_entropy_rejected_unchanged(decompressor, compressed, &mut out, Unstoppable, context);
        return false;
    }
    let outcome = decompressor
        .decompress(compressed, &mut out, Unstoppable)
        .unwrap_or_else(|e| panic!("{context}: {e:?}"));
    assert_eq!(outcome.input_consumed, compressed.len(), "{context}");
    assert_eq!(outcome.output_written, expected.len(), "{context}");
    assert_eq!(&out[..expected.len()], expected, "{context}");
    assert!(
        out[expected.len()..].iter().all(|&b| b == 0x5c),
        "{context}"
    );
    true
}

#[cfg(feature = "compress")]
#[test]
fn all_ten_modes_and_level_mapping_roundtrip_boundaries_small_incompressible_and_multiblock() {
    // Verify canonical upstream v0.9.0 level mapping (1..=6 and 11..=13).
    for lvl in 0..=20u8 {
        let mode = CompressionMode::from_level(lvl);
        let valid = (1..=6).contains(&lvl) || (11..=13).contains(&lvl);
        assert_eq!(mode.is_some(), valid, "lvl={lvl}");
        if let Some(m) = mode {
            assert_eq!(m.level(), Some(lvl));
            assert_eq!(Compressor::new().with_level(lvl).unwrap().mode(), m);
        } else {
            assert!(Compressor::new().with_level(lvl).is_none());
        }
    }
    assert_eq!(CompressionMode::Heavy.level(), None);

    let mut compressor = Compressor::new();
    let mut decompressor = Decompressor::new();

    for mode in [
        CompressionMode::LightFast,
        CompressionMode::LightSwift,
        CompressionMode::LightBalanced,
        CompressionMode::LightKeen,
        CompressionMode::LightOptimal,
        CompressionMode::Heavy,
        CompressionMode::HeavyOptimal,
        CompressionMode::EntropyFast,
        CompressionMode::EntropyBalanced,
        CompressionMode::EntropyOptimal,
    ] {
        compressor = compressor.with_mode(mode);
        assert_eq!(compressor.mode(), mode);

        let is_heavy_opt = matches!(
            mode,
            CompressionMode::LightOptimal
                | CompressionMode::HeavyOptimal
                | CompressionMode::EntropyOptimal
        );
        let lengths: &[usize] = if is_heavy_opt {
            &[
                0,
                1,
                31,
                32,
                33,
                48,
                64,
                128,
                129,
                256,
                4096,
                65_568,
                BLOCK + 48,
            ]
        } else {
            &[
                0,
                1,
                2,
                16,
                31,
                32,
                33,
                47,
                48,
                49,
                63,
                64,
                65,
                127,
                128,
                129,
                130,
                256,
                4096,
                65_536,
                65_568,
                66_624,
                BLOCK - 1,
                BLOCK,
                BLOCK + 1,
                BLOCK + 48,
                2 * BLOCK + 51,
            ]
        };

        for &len in lengths {
            // Mix compressible structured first block with high-entropy second block
            // and periodic repeat patterns to exercise Prefix, Main, big R tokens,
            // raw-literal fallback, and both Heavy codebooks (0x05 <= 256 KiB, 0x01 > 256 KiB).
            let input: Vec<u8> = (0..len)
                .map(|i| {
                    let x = (i as u32).wrapping_mul(2_654_435_761);
                    if i < BLOCK {
                        (i % 97 + i / 97 % 7) as u8
                    } else if i < BLOCK + 65_536 {
                        (x ^ (x >> 15)) as u8
                    } else {
                        ((i % 41) * 5) as u8
                    }
                })
                .collect();

            let bound = compressor.bound(len);
            assert_eq!(bound, Compressor::compress_bound(len, mode.format()));
            let mut compressed = vec![0u8; bound];
            let csize = compressor
                .compress(&input, &mut compressed, Unstoppable)
                .unwrap_or_else(|e| panic!("mode={mode:?} len={len}: {e:?}"));
            assert!(csize <= bound, "mode={mode:?} len={len}");
            assert_eq!(
                parse_header(&compressed[..csize]).unwrap().format(),
                mode.format(),
                "mode={mode:?} len={len}"
            );
            assert_eq!(
                decompressed_size(&compressed[..csize]).unwrap() as usize,
                len,
                "mode={mode:?} len={len}"
            );

            // Exact-size output buffer must succeed for compression.
            let mut exact_compressed = vec![0u8; csize];
            let csize2 = compressor
                .compress(&input, &mut exact_compressed, Unstoppable)
                .unwrap();
            assert_eq!(csize2, csize);
            assert_eq!(&exact_compressed[..], &compressed[..csize]);

            // One byte short must fail with InsufficientSpace.
            if csize > 0 {
                let mut short = vec![0u8; csize - 1];
                assert_eq!(
                    compressor.compress(&input, &mut short, Unstoppable),
                    Err(CompressionError::InsufficientSpace),
                    "mode={mode:?} len={len}"
                );
            }

            // Decompress exact.
            assert_decompress_for_mode(
                &mut decompressor,
                mode,
                &compressed[..csize],
                &input,
                16,
                &format!("mode={mode:?} len={len}"),
            );
        }
    }
}

#[cfg(all(
    target_os = "wasi",
    debug_assertions,
    feature = "compress",
    feature = "decode-entropy"
))]
#[test]
fn debug_wasi_roundtrips_with_caller_stack_in_use() {
    // Reserve half of the default 1 MiB stack for the caller so this catches
    // large codec temporaries that would fit in an otherwise empty stack.
    let mut caller_stack = [0u8; 512 * 1024];
    core::hint::black_box(&mut caller_stack);

    let input: Vec<u8> = (0..4096).map(|i| (i % 97 + i / 97 % 7) as u8).collect();
    let modes = (1..=13)
        .filter_map(CompressionMode::from_level)
        .chain([CompressionMode::Heavy]);
    for mode in modes {
        let mut compressor = Compressor::new().with_mode(mode);
        let mut decompressor = Decompressor::new();
        let mut compressed = vec![0; compressor.bound(input.len())];
        let mut decoded = vec![0; input.len()];
        for _ in 0..2 {
            let size = compressor
                .compress(&input, &mut compressed, Unstoppable)
                .unwrap();
            let outcome = decompressor
                .decompress(&compressed[..size], &mut decoded, Unstoppable)
                .unwrap();
            assert_eq!(outcome.input_consumed, size, "{mode:?}");
            assert_eq!(outcome.output_written, input.len(), "{mode:?}");
            assert_eq!(decoded, input, "{mode:?}");
        }
    }

    core::hint::black_box(&caller_stack);
}

#[cfg(feature = "compress")]
#[test]
fn heavy_exercises_rle_overlap_and_both_codebooks() {
    let mut decompressor = Decompressor::new();
    for mode in [CompressionMode::Heavy, CompressionMode::HeavyOptimal] {
        let mut compressor = Compressor::new().with_mode(mode);
        // Long constant run -> triggers big R(0, 65536) with overlapping dis=33 copy!
        let zeros = vec![0x7a_u8; 300_000];
        let mut cbuf = vec![0u8; compressor.bound(zeros.len())];
        let csize = compressor.compress(&zeros, &mut cbuf, Unstoppable).unwrap();
        assert_eq!(
            cbuf[7], 0x01,
            "mode={mode:?} expected codebook_a (0x01) for >256 KiB"
        );
        assert!(
            csize < 2000,
            "mode={mode:?} expected strong compression on constant run, got {csize}"
        );
        let mut out = vec![0u8; zeros.len()];
        let r = decompressor
            .decompress(&cbuf[..csize], &mut out, Unstoppable)
            .unwrap();
        assert_eq!(r.output_written, zeros.len());
        assert_eq!(out, zeros);

        // Small <= 256 KiB input uses codebook_s (0x05).
        let small_zeros = vec![0x33_u8; 100_000];
        let csize2 = compressor
            .compress(&small_zeros, &mut cbuf, Unstoppable)
            .unwrap();
        assert_eq!(
            cbuf[7], 0x05,
            "mode={mode:?} expected codebook_s (0x05) for <=256 KiB"
        );
        let mut out2 = vec![0u8; small_zeros.len()];
        decompressor
            .decompress(&cbuf[..csize2], &mut out2, Unstoppable)
            .unwrap();
        assert_eq!(out2, small_zeros);
    }
}

#[cfg(feature = "compress")]
#[test]
fn entropy_encoders_exercise_plain_sub_delta_and_stored_block_modes() {
    let mut decompressor = Decompressor::new();

    let repeated: Vec<u8> = (0..16_384_usize)
        .map(|i| ((i % 40).wrapping_mul(13) ^ 0x5a) as u8)
        .collect();
    let delta_ramp: Vec<u8> = (0..16_384).map(|i| ((i * 3) & 0xff) as u8).collect();
    let mut sub_drift = vec![0u8; 16_384];
    for (col, slot) in sub_drift[..64].iter_mut().enumerate() {
        *slot = (col.wrapping_mul(97).wrapping_add(31) ^ (col >> 1)) as u8;
    }
    for row in 1..(16_384 / 64) {
        for col in 0..64 {
            let prev = sub_drift[(row - 1) * 64 + col];
            sub_drift[row * 64 + col] = if col < 12 || (32..44).contains(&col) {
                prev
            } else {
                prev.wrapping_add(((row + col) % 3) as u8).wrapping_sub(1)
            };
        }
    }
    // Variable-length records with an identical 16-byte header followed by
    // slowly drifting literal payload bytes: LZ matches set `rep_dis` to each
    // varying record distance so SUB turns literals into tiny {-1,0,+1} diffs
    // while no single fixed DELTA stride matches across the block.
    let mut sub_var_records = Vec::with_capacity(20_000);
    let mut rec_rng = 0x1357_2468_9abc_def0_u64;
    let mut prev_rec: Vec<u8> = (0..180)
        .map(|i| {
            rec_rng = rec_rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((rec_rng >> 56) as u8).wrapping_add((i * 19) as u8)
        })
        .collect();
    let rec_lens = [53usize, 71, 61, 89, 59, 83, 67, 97, 73, 103];
    let mut r_idx = 0usize;
    while sub_var_records.len() < 16_384 {
        let rlen = rec_lens[r_idx % rec_lens.len()];
        let mut rec = vec![0u8; rlen];
        for i in 0..rlen {
            let base = prev_rec[i % prev_rec.len()];
            rec[i] = if i < 16 {
                base
            } else {
                rec_rng = rec_rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let delta = ((rec_rng >> 62) as u8).wrapping_sub(1);
                base.wrapping_add(delta)
            };
        }
        sub_var_records.extend_from_slice(&rec);
        prev_rec = rec;
        r_idx += 1;
    }
    sub_var_records.truncate(16_384);

    let mut rng = 0xdead_beef_cafe_babe_u64;
    let random: Vec<u8> = (0..16_384)
        .map(|_| {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (rng >> 56) as u8
        })
        .collect();

    for (mode, expect_delta) in [
        (CompressionMode::EntropyFast, false),
        (CompressionMode::EntropyBalanced, false),
        (CompressionMode::EntropyOptimal, true),
    ] {
        let mut compressor = Compressor::new().with_mode(mode);
        let mut saw_coded = false;
        let mut saw_sub = false;
        let mut saw_delta = false;
        let mut saw_stored = false;

        for (label, data) in [
            ("repeated", &repeated),
            ("delta_ramp", &delta_ramp),
            ("sub_drift", &sub_drift),
            ("sub_var_records", &sub_var_records),
            ("random", &random),
        ] {
            let mut compressed = vec![0u8; compressor.bound(data.len())];
            let n = compressor
                .compress(data, &mut compressed, Unstoppable)
                .unwrap();
            let mode_byte = compressed[8];
            match mode_byte {
                0..=3 => {
                    saw_coded = true;
                    if mode_byte & 1 != 0 {
                        saw_sub = true;
                    }
                    if mode_byte & 2 != 0 {
                        saw_delta = true;
                    }
                }
                4 => saw_stored = true,
                other => panic!("{mode:?} {label}: unexpected block mode {other}"),
            }

            assert_decompress_for_mode(
                &mut decompressor,
                mode,
                &compressed[..n],
                data,
                0,
                &format!("{mode:?} {label}"),
            );
        }

        assert!(saw_coded, "{mode:?}: expected at least one coded block");
        assert!(saw_sub, "{mode:?}: expected at least one SUB block");
        if expect_delta {
            assert!(saw_delta, "{mode:?}: expected at least one DELTA block");
        }
        assert!(
            saw_stored,
            "{mode:?}: expected at least one stored fallback block"
        );
    }
}

#[cfg(feature = "compress")]
#[test]
fn compression_and_decompression_cancellation_honors_stop_all_modes() {
    let input: Vec<u8> = (0..131_072)
        .map(|i| ((i % 97) + (i / 97) % 7) as u8)
        .collect();
    let mut decompressor = Decompressor::new();

    for mode in [
        CompressionMode::LightFast,
        CompressionMode::LightSwift,
        CompressionMode::LightBalanced,
        CompressionMode::LightKeen,
        CompressionMode::LightOptimal,
        CompressionMode::Heavy,
        CompressionMode::HeavyOptimal,
        CompressionMode::EntropyFast,
        CompressionMode::EntropyBalanced,
        CompressionMode::EntropyOptimal,
    ] {
        let mut compressor = Compressor::new().with_mode(mode);
        let mut cbuf = vec![0u8; compressor.bound(input.len())];

        let immediate = StopAfter::new(0, StopReason::Cancelled);
        assert_eq!(
            compressor.compress(&input, &mut cbuf, immediate),
            Err(CompressionError::Stopped(StopReason::Cancelled)),
            "compress immediate mode={mode:?}"
        );
        let mid = StopAfter::new(3, StopReason::TimedOut);
        assert_eq!(
            compressor.compress(&input, &mut cbuf, mid),
            Err(CompressionError::Stopped(StopReason::TimedOut)),
            "compress mid mode={mode:?}"
        );

        let csize = compressor.compress(&input, &mut cbuf, Unstoppable).unwrap();
        let mut out = vec![0u8; input.len()];
        if entropy_disabled(mode) {
            assert_entropy_rejected_unchanged(
                &mut decompressor,
                &cbuf[..csize],
                &mut out,
                StopAfter::new(0, StopReason::Cancelled),
                &format!("decompress disabled entropy mode={mode:?}"),
            );
            continue;
        }
        let dec_immediate = StopAfter::new(0, StopReason::Cancelled);
        assert_eq!(
            decompressor.decompress(&cbuf[..csize], &mut out, dec_immediate),
            Err(DecompressionError::Stopped(StopReason::Cancelled)),
            "decompress immediate mode={mode:?}"
        );
        let dec_mid = StopAfter::new(2, StopReason::TimedOut);
        assert_eq!(
            decompressor.decompress(&cbuf[..csize], &mut out, dec_mid),
            Err(DecompressionError::Stopped(StopReason::TimedOut)),
            "decompress mid mode={mode:?}"
        );
    }
}

#[cfg(feature = "compress")]
#[test]
fn small_mode_roundtrip_and_truncation_all_formats() {
    let mut decompressor = Decompressor::new();

    for (mode, small_lim) in [
        (CompressionMode::LightFast, 32_usize),
        (CompressionMode::LightSwift, 32),
        (CompressionMode::LightBalanced, 32),
        (CompressionMode::LightKeen, 32),
        (CompressionMode::LightOptimal, 32),
        (CompressionMode::Heavy, 32),
        (CompressionMode::HeavyOptimal, 32),
        (CompressionMode::EntropyFast, 128),
        (CompressionMode::EntropyBalanced, 128),
        (CompressionMode::EntropyOptimal, 128),
    ] {
        let mut compressor = Compressor::new().with_mode(mode);
        for len in [0_usize, 1, 7, 31, 32, 64, 127, 128] {
            if len > small_lim {
                continue;
            }
            let input: Vec<u8> = (0..len).map(|i| (i * 11 + 5) as u8).collect();
            let mut compressed = vec![0u8; compressor.bound(len)];
            let n = compressor
                .compress(&input, &mut compressed, Unstoppable)
                .unwrap();
            assert_eq!(n, 8 + len, "mode={mode:?} len={len}");

            if !assert_decompress_for_mode(
                &mut decompressor,
                mode,
                &compressed[..n],
                &input,
                0,
                &format!("mode={mode:?} len={len}"),
            ) {
                continue;
            }
            let mut out = vec![0u8; len];

            let mut trailing = compressed[..n].to_vec();
            trailing.push(0);
            assert_eq!(
                decompressor.decompress(&trailing, &mut out, Unstoppable),
                Err(DecompressionError::BadData),
                "mode={mode:?} len={len}"
            );

            if len > 0 {
                assert_eq!(
                    decompressor.decompress(&compressed[..n - 1], &mut out, Unstoppable),
                    Err(DecompressionError::BadData),
                    "mode={mode:?} len={len}"
                );
            }
        }
    }
}

#[cfg(feature = "compress")]
#[test]
fn light_exact_size_output_buffer_does_not_corrupt_control_bytes() {
    // Regression test for end-aligned 16-byte literal copies in `emit_direct`:
    // when the caller provides an exact-size output buffer, the gap between
    // `dlpos` (control bytes) and `drpos` (literals) shrinks below 16 bytes
    // near the end of the stream. Copying 16 bytes ending at `drpos` without
    // checking `dr - cur_dl >= 16` overwrites previously emitted control bytes.
    let mut decompressor = Decompressor::new();

    let mut input = Vec::with_capacity(4096);
    for blk in 0..32u32 {
        // Repeated pattern followed by short literal tweaks so `lit_cnt` is 1..=16.
        for i in 0..96u32 {
            input.push(((i * 7 + (blk & 3)) & 0xFF) as u8);
        }
        for i in 0..((blk % 13) + 1) {
            input.push(((blk * 53 + i * 19 + 7) & 0xFF) as u8);
        }
    }

    for mode in [
        CompressionMode::LightFast,
        CompressionMode::LightSwift,
        CompressionMode::LightBalanced,
        CompressionMode::LightKeen,
        CompressionMode::LightOptimal,
    ] {
        let mut compressor = Compressor::new().with_mode(mode);
        let mut generous = vec![0u8; compressor.bound(input.len())];
        let exact_len = compressor
            .compress(&input, &mut generous, Unstoppable)
            .unwrap();

        // Exact-size output buffer must produce byte-identical output and decode cleanly.
        let mut exact_buf = vec![0xAAu8; exact_len];
        let n = compressor
            .compress(&input, &mut exact_buf, Unstoppable)
            .unwrap();
        assert_eq!(n, exact_len, "mode={mode:?}");
        assert_eq!(
            &exact_buf[..n],
            &generous[..exact_len],
            "exact-size dst corrupted stream for mode={mode:?}"
        );

        let mut out = vec![0u8; input.len()];
        let r = decompressor
            .decompress(&exact_buf[..n], &mut out, Unstoppable)
            .unwrap();
        assert_eq!(r.output_written, input.len(), "mode={mode:?}");
        assert_eq!(out, input, "mode={mode:?}");

        // One byte shorter must fail cleanly with InsufficientSpace.
        let mut short_buf = vec![0u8; exact_len - 1];
        assert_eq!(
            compressor.compress(&input, &mut short_buf, Unstoppable),
            Err(CompressionError::InsufficientSpace),
            "mode={mode:?}"
        );
    }
}

#[cfg(feature = "compress")]
#[test]
fn oneshot_helpers_to_vec_and_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Compressor>();
    assert_send_sync::<Decompressor>();

    let input = b"misa77 oneshot roundtrip payload ".repeat(64);
    for mode in [
        CompressionMode::LightFast,
        CompressionMode::LightBalanced,
        CompressionMode::Heavy,
        CompressionMode::EntropyFast,
        CompressionMode::EntropyBalanced,
    ] {
        let compressed = misa77::compress(&input, mode).unwrap();
        if entropy_disabled(mode) {
            assert_eq!(
                misa77::decompress(&compressed, input.len()),
                Err(UNSUPPORTED_ENTROPY),
                "mode={mode:?}"
            );
            assert_eq!(
                misa77::decompress(&compressed, input.len() - 1),
                Err(UNSUPPORTED_ENTROPY),
                "mode={mode:?}"
            );
            continue;
        }
        let restored = misa77::decompress(&compressed, input.len()).unwrap();
        assert_eq!(restored, input, "mode={mode:?}");

        // Rejects declared output exceeding max_output_size before allocating.
        assert_eq!(
            misa77::decompress(&compressed, input.len() - 1),
            Err(DecompressionError::OutputLimitExceeded),
            "mode={mode:?}"
        );
    }

    // Crafted 100 TiB headers must fail without allocating.
    for tag in [0x00_u64, 0x01, 0x05, 0x02] {
        let huge = ((tag << 56) | 100_000_000_000_000u64).to_le_bytes();
        let err = if tag == 0x02 && !cfg!(feature = "decode-entropy") {
            UNSUPPORTED_ENTROPY
        } else {
            DecompressionError::OutputLimitExceeded
        };
        assert_eq!(misa77::decompress(&huge, 1024), Err(err), "tag={tag:#x}");
    }
}

#[cfg(all(feature = "simd", feature = "std"))]
#[test]
fn simd_decoder_dispatch_and_forced_scalar_pinned_fixtures() {
    use archmage::{NeonToken, SimdToken, Wasm128Token, X64V3Token};

    let expected = synthetic_1024();
    #[cfg(feature = "decode-entropy")]
    let expected_entropy = synthetic_entropy_8765();
    let mut saw_default = false;
    let mut saw_scalar = false;

    let report = archmage::testing::for_each_token_permutation(
        archmage::testing::CompileTimePolicy::Warn,
        |perm| {
            saw_default |= perm.disabled.is_empty();
            saw_scalar |= X64V3Token::summon().is_none()
                && NeonToken::summon().is_none()
                && Wasm128Token::summon().is_none();

            let mut decompressor = Decompressor::new();
            for packet in [UPSTREAM_L3_LIGHT_PACKET, UPSTREAM_L6_HEAVY_PACKET] {
                assert_pinned_decode(&mut decompressor, packet, &expected, &perm.label);
            }
            #[cfg(feature = "decode-entropy")]
            assert_pinned_decode(
                &mut decompressor,
                UPSTREAM_L13_DELTA_PACKET,
                &expected_entropy,
                &format!("entropy_l13 ({perm})"),
            );
            #[cfg(not(feature = "decode-entropy"))]
            {
                let mut out = vec![0u8; 10_000];
                assert_entropy_rejected_unchanged(
                    &mut decompressor,
                    UPSTREAM_L13_DELTA_PACKET,
                    &mut out,
                    Unstoppable,
                    &format!("disabled entropy ({perm})"),
                );
                assert_eq!(
                    decompressor.decompress_to_vec(UPSTREAM_L13_DELTA_PACKET, Unstoppable),
                    Err(UNSUPPORTED_ENTROPY),
                    "disabled entropy decompress_to_vec ({perm})"
                );
                assert_eq!(
                    misa77::decompress(UPSTREAM_L13_DELTA_PACKET, 10_000),
                    Err(UNSUPPORTED_ENTROPY),
                    "disabled entropy oneshot ({perm})"
                );
            }
        },
    );
    assert!(report.permutations_run >= 1);
    assert!(
        saw_default,
        "expected default dispatch tier to run: {report}"
    );
    assert!(
        saw_scalar,
        "expected forced scalar fallback tier to run: {report}"
    );
}

#[cfg(all(feature = "compress", feature = "simd", feature = "std"))]
#[test]
fn simd_tier_permutation_parity_all_modes_and_decoders() {
    // Exercises every available runtime SIMD dispatch tier (e.g., AVX-512, AVX2,
    // scalar on x86-64; NEON, scalar on aarch64) and asserts 100% byte-identical
    // compressed output and 100% byte-identical decoded output across every tier.
    let mut mixed = Vec::with_capacity(48 * 1024);
    for row in 0..256usize {
        for col in 0..64usize {
            let v = ((row * 3 + col * 5) & 0xFF) as u8;
            mixed.push(v);
            mixed.push(v.wrapping_add(1));
            mixed.push(v.wrapping_mul(3));
        }
    }
    // Append repetitive prose + high-entropy tail to hit matches, SUB, DELTA, and literals.
    for i in 0..160usize {
        mixed.extend_from_slice(b"misa77 simd tier parity check 0123456789abcdef\n");
        if i % 16 == 0 {
            mixed.push((i * 37) as u8);
        }
    }
    let mut state = 0x5EED_C0DE_1234u64;
    for _ in 0..4096 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        mixed.push((state >> 56) as u8);
    }

    let modes = [
        CompressionMode::LightFast,
        CompressionMode::LightSwift,
        CompressionMode::LightBalanced,
        CompressionMode::LightKeen,
        CompressionMode::LightOptimal,
        CompressionMode::Heavy,
        CompressionMode::HeavyOptimal,
        CompressionMode::EntropyFast,
        CompressionMode::EntropyBalanced,
        CompressionMode::EntropyOptimal,
    ];

    let mut baselines: Vec<Vec<u8>> = Vec::with_capacity(modes.len());
    let mut dec = Decompressor::new();
    for &mode in &modes {
        let stream = misa77::compress(&mixed, mode).unwrap();
        assert_decompress_for_mode(
            &mut dec,
            mode,
            &stream,
            &mixed,
            0,
            &format!("baseline decode for {mode:?}"),
        );
        baselines.push(stream);
    }

    let report = archmage::testing::for_each_token_permutation(
        archmage::testing::CompileTimePolicy::Warn,
        |perm| {
            let mut dec = Decompressor::new();
            for (&mode, baseline) in modes.iter().zip(baselines.iter()) {
                let mut comp = Compressor::new().with_mode(mode);
                let stream = comp.compress_to_vec(&mixed, Unstoppable).unwrap();
                assert_eq!(
                    &stream, baseline,
                    "SIMD tier permutation `{perm}` diverged on encode for {mode:?}"
                );

                assert_decompress_for_mode(
                    &mut dec,
                    mode,
                    baseline,
                    &mixed,
                    0,
                    &format!("SIMD tier permutation `{perm}` decode for {mode:?}"),
                );
            }
        },
    );
    assert!(report.permutations_run >= 1);
}
