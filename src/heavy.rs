//! Pure-Rust misa77 Heavy stream (`0x01` / `0x05`) decoder and encoder.
//!
//! The decoder needs no heap allocation. The default fast loop processes one
//! token at a time. The optional batched and fixed-window loops borrow
//! fixed-size arrays to amortize bounds checks.
//!
//! Codebooks and wire format based on upstream misa77 v0.9.0 (`8d437fe4`),
//! `src/codebook.h`, `src/format.h`, and `src/decompressor_zoo/heavy_safe_dimpl.h`.
//! Copyright (c) 2026 Shreyas Ghildiyal. See `LICENSE-MIT`.

#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "simd"))]
use archmage::{SimdToken, X64V3Token};
use enough::Stop;

use crate::error::DecompressionError;
use crate::header::{HEADER_SIZE, HEAVY_BLOCK_HEADER_SIZE, HEAVY_LITERAL_SUFFIX, HEAVY_SMALL_LIM};

const BAD: DecompressionError = DecompressionError::BadData;

pub(crate) const CODEBOOK_SIZE: usize = 256;
const VECTOR_WIDTH: usize = 32;
pub(crate) const MIN_DIS: usize = 33;
pub(crate) const MAX_DIS_S: usize = MIN_DIS + (1 << 16) - 1; // 65_568
const MAX_DIS_A: usize = MIN_DIS + (1 << 24) - 1; // 16_777_248
pub(crate) const DEC_LITERAL_COPY: usize = 16;
pub(crate) const MAX_SMALL_LEN: usize = VECTOR_WIDTH; // 32
const MAX_SMALL_OUT: usize = DEC_LITERAL_COPY + MAX_SMALL_LEN; // 48
pub(crate) const BIG_FLAG: u8 = 0x80;
const MAX_BLOCK_OUTPUT: usize = 1 << 20;

const GROUP: usize = 8;
// Tight power-of-two mask bounds so LLVM proves every array index in-bounds
// without reading table contents:
// ob <= 3, lit <= 31, total = lit + len <= 63.
const MAX_MASK_OB: usize = 3;
const MAX_MASK_LIT: usize = 31;
const MAX_MASK_TOTAL: usize = 63;
const GROUP_CMD: usize = GROUP; // 8
const GROUP_OFF: usize = 28; // >= (GROUP - 1) * 3 + 4 = 25
const GROUP_LIT: usize = 240; // >= (GROUP - 1) * 31 + 16 = 233
const GROUP_OUT_ADV: usize = GROUP * MAX_MASK_TOTAL; // 504
const GROUP_OUT_GUARD: usize = GROUP_OUT_ADV + VECTOR_WIDTH; // 536

// Fixed-size window (borrowed once per ~300-512 tokens, zero bounds checks).
const PFX_QUAD: usize = 4;
const PFX_CMD: usize = 512;
const PFX_OFF_BUDGET: usize = 1024;
const PFX_OFF: usize = PFX_OFF_BUDGET + 4; // 1028
const PFX_LIT_BUDGET: usize = 2048;
const PFX_LIT: usize = PFX_LIT_BUDGET + DEC_LITERAL_COPY; // 2064
const PFX_QUAD_OFF: usize = PFX_QUAD * MAX_MASK_OB; // 12
const PFX_QUAD_LIT: usize = PFX_QUAD * MAX_MASK_LIT; // 124
const PFX_QUAD_OUT: usize = PFX_QUAD * MAX_MASK_TOTAL + VECTOR_WIDTH; // 284

const OUT_WIN_32K: usize = 1 << 15; // 32_768
const OUT_WIN_64K: usize = 1 << 16; // 65_536
const OUT_WIN_256K: usize = 1 << 18; // 262_144
const OUT_WIN_1M: usize = 1 << 20; // 1_048_576

const _: () = assert!(MIN_DIS > VECTOR_WIDTH);
const _: () = assert!(HEAVY_LITERAL_SUFFIX >= VECTOR_WIDTH);
const _: () = assert!(DEC_LITERAL_COPY <= MAX_MASK_LIT);
const _: () = assert!(MAX_SMALL_OUT <= MAX_MASK_TOTAL);
const _: () = assert!(GROUP_OFF >= (GROUP - 1) * MAX_MASK_OB + 4);
const _: () = assert!(GROUP_LIT >= (GROUP - 1) * MAX_MASK_LIT + DEC_LITERAL_COPY);

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Kind {
    L = 0, // literals only
    R = 1, // repeat distance match
    S = 2, // 1-byte offset
    N = 3, // 2-byte offset
    F = 4, // 3-byte offset
}

#[derive(Clone, Copy)]
pub(crate) struct Entry {
    pub(crate) kind: Kind,
    pub(crate) lit: u32,
    pub(crate) len: u32,
}

const fn e(kind: Kind, lit: u32, len: u32) -> Entry {
    Entry { kind, lit, len }
}

pub(crate) const fn offset_bytes(kind: Kind) -> u32 {
    match kind {
        Kind::S => 1,
        Kind::N => 2,
        Kind::F => 3,
        Kind::L | Kind::R => 0,
    }
}

const fn kind_max_dis(kind: Kind) -> usize {
    match kind {
        Kind::S => MIN_DIS + (1 << 8) - 1,
        Kind::N => MAX_DIS_S,
        Kind::F => MAX_DIS_A,
        Kind::L | Kind::R => 0,
    }
}

use Kind::{F, L, N, R, S};

// Upstream misa77 v0.9.0 `heavy::codebook_a` (`flags = 0x01`).
#[rustfmt::skip]
pub(crate) const CODEBOOK_A: [Entry; CODEBOOK_SIZE] = [
    e(L, 1, 0), e(L, 2, 0), e(L, 4, 0), e(L, 8, 0), // 0..3
    e(L, 16, 0), e(L, 32, 0), e(L, 64, 0), e(L, 128, 0), // 4..7
    e(L, 256, 0), e(L, 512, 0), e(L, 1024, 0), e(L, 2048, 0), // 8..11
    e(L, 4096, 0), e(L, 8192, 0), e(L, 16384, 0), e(L, 32768, 0), // 12..15
    e(R, 0, 16), e(R, 0, 32), e(R, 0, 64), e(R, 0, 128), // 16..19
    e(R, 0, 256), e(R, 0, 512), e(R, 0, 1024), e(R, 0, 2048), // 20..23
    e(R, 0, 4096), e(R, 0, 8192), e(R, 0, 16384), e(R, 0, 32768), // 24..27
    e(R, 0, 65536), e(R, 1, 3), e(N, 0, 8), e(N, 0, 9), // 28..31
    e(N, 0, 32), e(N, 0, 7), e(N, 0, 6), e(R, 1, 6), // 32..35
    e(N, 0, 10), e(F, 0, 11), e(F, 0, 10), e(N, 1, 5), // 36..39
    e(F, 0, 9), e(F, 0, 12), e(N, 0, 11), e(R, 1, 7), // 40..43
    e(R, 1, 15), e(F, 0, 8), e(N, 0, 5), e(F, 1, 7), // 44..47
    e(N, 0, 12), e(F, 0, 32), e(F, 0, 13), e(N, 1, 7), // 48..51
    e(N, 3, 5), e(F, 0, 7), e(R, 1, 11), e(S, 0, 32), // 52..55
    e(N, 0, 13), e(F, 1, 11), e(N, 1, 6), e(R, 1, 4), // 56..59
    e(F, 0, 14), e(F, 1, 9), e(R, 1, 19), e(N, 2, 6), // 60..63
    e(R, 2, 5), e(R, 2, 6), e(S, 0, 7), e(R, 1, 5), // 64..67
    e(N, 0, 14), e(N, 1, 9), e(N, 1, 8), e(S, 0, 6), // 68..71
    e(S, 0, 5), e(N, 0, 15), e(F, 0, 6), e(R, 2, 14), // 72..75
    e(F, 0, 15), e(R, 2, 3), e(N, 2, 5), e(S, 0, 8), // 76..79
    e(R, 2, 10), e(R, 1, 16), e(N, 2, 7), e(N, 1, 11), // 80..83
    e(F, 3, 7), e(N, 0, 16), e(F, 1, 8), e(R, 1, 14), // 84..87
    e(R, 2, 4), e(F, 1, 10), e(N, 1, 10), e(F, 0, 16), // 88..91
    e(N, 5, 5), e(R, 4, 3), e(N, 2, 8), e(F, 2, 6), // 92..95
    e(S, 0, 4), e(S, 0, 9), e(N, 3, 7), e(F, 1, 12), // 96..99
    e(N, 2, 10), e(N, 0, 17), e(N, 3, 6), e(S, 0, 10), // 100..103
    e(F, 1, 6), e(S, 1, 7), e(N, 15, 5), e(R, 1, 23), // 104..107
    e(R, 1, 17), e(N, 0, 18), e(F, 0, 17), e(R, 1, 8), // 108..111
    e(F, 1, 15), e(N, 7, 5), e(N, 2, 9), e(S, 1, 6), // 112..115
    e(F, 1, 13), e(N, 0, 19), e(R, 3, 5), e(F, 2, 8), // 116..119
    e(F, 3, 9), e(S, 0, 11), e(R, 1, 13), e(S, 1, 5), // 120..123
    e(F, 2, 9), e(F, 2, 7), e(N, 0, 20), e(R, 1, 10), // 124..127
    e(R, 2, 7), e(F, 2, 10), e(N, 3, 8), e(F, 0, 18), // 128..131
    e(S, 1, 11), e(N, 3, 9), e(N, 4, 5), e(F, 5, 7), // 132..135
    e(S, 0, 12), e(N, 4, 6), e(N, 1, 12), e(N, 0, 21), // 136..139
    e(F, 3, 8), e(R, 1, 9), e(S, 1, 4), e(R, 5, 3), // 140..143
    e(R, 3, 4), e(S, 0, 13), e(N, 0, 22), e(N, 13, 5), // 144..147
    e(F, 0, 19), e(N, 2, 11), e(R, 3, 3), e(F, 2, 11), // 148..151
    e(S, 2, 6), e(S, 10, 14), e(R, 1, 12), e(R, 2, 8), // 152..155
    e(N, 1, 13), e(N, 11, 5), e(N, 1, 15), e(F, 1, 14), // 156..159
    e(N, 0, 24), e(N, 4, 7), e(F, 15, 5), e(N, 0, 23), // 160..163
    e(F, 3, 10), e(F, 0, 20), e(S, 3, 5), e(N, 9, 5), // 164..167
    e(F, 2, 12), e(S, 0, 14), e(R, 2, 9), e(N, 4, 8), // 168..171
    e(N, 5, 7), e(N, 2, 14), e(F, 3, 6), e(R, 6, 10), // 172..175
    e(R, 3, 6), e(S, 1, 8), e(F, 3, 11), e(N, 14, 5), // 176..179
    e(S, 0, 15), e(N, 0, 25), e(N, 0, 26), e(N, 2, 12), // 180..183
    e(N, 3, 10), e(F, 2, 14), e(F, 0, 21), e(N, 0, 27), // 184..187
    e(R, 2, 13), e(S, 0, 16), e(N, 0, 28), e(R, 2, 11), // 188..191
    e(R, 5, 11), e(F, 4, 8), e(N, 1, 14), e(S, 1, 15), // 192..195
    e(N, 3, 13), e(F, 0, 22), e(N, 4, 12), e(N, 2, 13), // 196..199
    e(N, 5, 6), e(F, 2, 13), e(F, 3, 13), e(S, 2, 5), // 200..203
    e(S, 2, 7), e(N, 3, 11), e(R, 2, 15), e(F, 1, 5), // 204..207
    e(F, 4, 7), e(F, 0, 23), e(R, 1, 18), e(R, 14, 2), // 208..211
    e(R, 2, 12), e(F, 3, 12), e(S, 2, 4), e(N, 6, 5), // 212..215
    e(F, 4, 9), e(F, 4, 6), e(N, 0, 29), e(N, 4, 9), // 216..219
    e(N, 0, 31), e(F, 13, 5), e(N, 0, 30), e(N, 6, 6), // 220..223
    e(N, 14, 4), e(N, 3, 12), e(S, 0, 17), e(F, 4, 10), // 224..227
    e(R, 2, 16), e(F, 0, 24), e(F, 3, 5), e(S, 1, 9), // 228..231
    e(F, 1, 16), e(F, 11, 5), e(R, 1, 31), e(N, 1, 32), // 232..235
    e(R, 4, 4), e(F, 7, 7), e(R, 7, 1), e(F, 0, 26), // 236..239
    e(F, 0, 25), e(N, 4, 10), e(S, 2, 10), e(S, 3, 7), // 240..243
    e(S, 0, 18), e(R, 3, 8), e(N, 12, 4), e(R, 3, 7), // 244..247
    e(N, 1, 16), e(R, 3, 9), e(R, 9, 3), e(F, 0, 27), // 248..251
    e(S, 0, 19), e(N, 2, 15), e(R, 0, 31), e(F, 5, 9), // 252..255
];

// Upstream misa77 v0.9.0 `heavy::codebook_s` (`flags = 0x05`, no `F` offsets).
#[rustfmt::skip]
pub(crate) const CODEBOOK_S: [Entry; CODEBOOK_SIZE] = [
    e(L, 1, 0), e(L, 2, 0), e(L, 4, 0), e(L, 8, 0), // 0..3
    e(L, 16, 0), e(L, 32, 0), e(L, 64, 0), e(L, 128, 0), // 4..7
    e(L, 256, 0), e(L, 512, 0), e(L, 1024, 0), e(L, 2048, 0), // 8..11
    e(L, 4096, 0), e(L, 8192, 0), e(L, 16384, 0), e(L, 32768, 0), // 12..15
    e(R, 0, 16), e(R, 0, 32), e(R, 0, 64), e(R, 0, 128), // 16..19
    e(R, 0, 256), e(R, 0, 512), e(R, 0, 1024), e(R, 0, 2048), // 20..23
    e(R, 0, 4096), e(R, 0, 8192), e(R, 0, 16384), e(R, 0, 32768), // 24..27
    e(R, 0, 65536), e(R, 1, 3), e(N, 0, 7), e(N, 0, 8), // 28..31
    e(N, 0, 6), e(N, 1, 5), e(N, 0, 9), e(N, 1, 7), // 32..35
    e(N, 0, 32), e(N, 0, 5), e(R, 1, 6), e(N, 0, 10), // 36..39
    e(N, 3, 5), e(R, 1, 7), e(N, 1, 6), e(N, 0, 11), // 40..43
    e(N, 2, 6), e(N, 1, 8), e(N, 2, 5), e(N, 1, 9), // 44..47
    e(S, 0, 5), e(N, 0, 12), e(R, 1, 4), e(R, 1, 11), // 48..51
    e(N, 2, 7), e(S, 0, 6), e(R, 1, 15), e(N, 3, 6), // 52..55
    e(S, 0, 7), e(N, 3, 7), e(S, 0, 32), e(R, 1, 5), // 56..59
    e(N, 5, 5), e(S, 0, 4), e(R, 2, 5), e(N, 2, 8), // 60..63
    e(N, 0, 13), e(R, 2, 6), e(R, 2, 3), e(N, 4, 5), // 64..67
    e(R, 1, 19), e(N, 0, 14), e(N, 1, 11), e(N, 4, 6), // 68..71
    e(N, 2, 10), e(S, 0, 8), e(R, 2, 10), e(N, 1, 10), // 72..75
    e(N, 0, 15), e(N, 2, 9), e(N, 7, 5), e(S, 1, 7), // 76..79
    e(N, 3, 8), e(R, 2, 14), e(R, 2, 4), e(N, 4, 7), // 80..83
    e(S, 1, 5), e(N, 15, 5), e(S, 1, 6), e(N, 3, 9), // 84..87
    e(N, 0, 16), e(S, 1, 4), e(R, 4, 3), e(S, 0, 9), // 88..91
    e(N, 4, 8), e(N, 5, 7), e(N, 5, 6), e(N, 6, 5), // 92..95
    e(S, 0, 10), e(R, 1, 16), e(N, 0, 17), e(R, 1, 14), // 96..99
    e(R, 1, 8), e(N, 0, 18), e(N, 9, 5), e(N, 6, 6), // 100..103
    e(S, 3, 5), e(N, 0, 19), e(S, 2, 6), e(R, 5, 3), // 104..107
    e(N, 11, 5), e(N, 2, 11), e(S, 0, 11), e(N, 1, 12), // 108..111
    e(S, 2, 4), e(R, 1, 23), e(N, 3, 10), e(N, 0, 20), // 112..115
    e(S, 1, 11), e(R, 1, 10), e(N, 4, 9), e(R, 2, 7), // 116..119
    e(S, 2, 5), e(R, 3, 5), e(N, 13, 5), e(S, 0, 12), // 120..123
    e(N, 1, 13), e(N, 7, 6), e(R, 1, 9), e(N, 9, 6), // 124..127
    e(S, 3, 4), e(N, 8, 5), e(N, 0, 21), e(R, 3, 3), // 128..131
    e(R, 1, 13), e(N, 2, 12), e(N, 1, 15), e(N, 4, 12), // 132..135
    e(N, 3, 11), e(N, 6, 7), e(S, 4, 4), e(R, 1, 17), // 136..139
    e(S, 1, 8), e(N, 2, 14), e(N, 5, 8), e(S, 0, 13), // 140..143
    e(N, 9, 7), e(N, 0, 22), e(N, 4, 10), e(S, 2, 7), // 144..147
    e(R, 6, 10), e(R, 14, 2), e(N, 7, 7), e(S, 10, 14), // 148..151
    e(R, 2, 8), e(N, 1, 14), e(N, 8, 6), e(R, 2, 9), // 152..155
    e(N, 2, 13), e(N, 0, 24), e(S, 0, 14), e(N, 0, 4), // 156..159
    e(R, 1, 12), e(N, 3, 13), e(N, 16, 5), e(N, 14, 5), // 160..163
    e(N, 0, 23), e(S, 0, 15), e(S, 3, 7), e(N, 3, 12), // 164..167
    e(N, 14, 6), e(R, 2, 13), e(R, 2, 15), e(S, 3, 6), // 168..171
    e(N, 10, 5), e(R, 3, 4), e(N, 5, 9), e(S, 1, 15), // 172..175
    e(N, 6, 8), e(N, 0, 26), e(N, 1, 4), e(S, 1, 3), // 176..179
    e(N, 4, 4), e(N, 14, 4), e(N, 0, 25), e(R, 3, 6), // 180..183
    e(N, 4, 11), e(N, 12, 20), e(S, 15, 3), e(S, 0, 16), // 184..187
    e(S, 4, 6), e(N, 10, 6), e(N, 8, 7), e(S, 4, 5), // 188..191
    e(N, 0, 27), e(N, 12, 4), e(S, 1, 9), e(N, 16, 4), // 192..195
    e(R, 2, 11), e(N, 12, 5), e(R, 2, 12), e(R, 2, 16), // 196..199
    e(R, 4, 4), e(N, 2, 4), e(S, 5, 5), e(S, 5, 4), // 200..203
    e(S, 2, 8), e(N, 6, 10), e(S, 2, 10), e(N, 3, 4), // 204..207
    e(N, 0, 28), e(R, 9, 3), e(S, 5, 7), e(N, 7, 8), // 208..211
    e(R, 5, 11), e(N, 1, 16), e(N, 6, 9), e(N, 2, 15), // 212..215
    e(R, 15, 1), e(S, 6, 4), e(S, 0, 17), e(R, 1, 18), // 216..219
    e(S, 13, 3), e(N, 1, 19), e(N, 15, 4), e(S, 1, 10), // 220..223
    e(N, 15, 6), e(N, 13, 6), e(S, 5, 3), e(N, 0, 29), // 224..227
    e(R, 7, 1), e(S, 7, 5), e(N, 8, 8), e(N, 5, 10), // 228..231
    e(R, 5, 7), e(N, 0, 30), e(N, 0, 31), e(N, 1, 17), // 232..235
    e(R, 6, 2), e(S, 3, 8), e(S, 0, 18), e(R, 1, 21), // 236..239
    e(S, 2, 14), e(N, 11, 6), e(S, 4, 7), e(S, 11, 3), // 240..243
    e(R, 2, 17), e(R, 11, 3), e(R, 1, 31), e(N, 16, 6), // 244..247
    e(N, 12, 6), e(N, 15, 3), e(N, 4, 13), e(N, 8, 4), // 248..251
    e(S, 2, 9), e(S, 0, 19), e(N, 13, 4), e(N, 5, 11), // 252..255
];

#[repr(align(64))]
pub(crate) struct DecodeTables {
    /// Packed hot-loop entry:
    /// `mask (bits 0..24) | (big << 31) | (ob << 32) | (lit << 40) | ((lit + len) << 58)`
    pack: [u64; CODEBOOK_SIZE],
    pub(crate) nb: [u8; CODEBOOK_SIZE],
    pub(crate) full_lit: [u32; CODEBOOK_SIZE],
    pub(crate) full_len: [u32; CODEBOOK_SIZE],
    max_dis: usize,
}

const fn build_tables(cb: &[Entry; CODEBOOK_SIZE]) -> DecodeTables {
    let mut pack = [0u64; CODEBOOK_SIZE];
    let mut nb = [0u8; CODEBOOK_SIZE];
    let mut full_lit = [0u32; CODEBOOK_SIZE];
    let mut full_len = [0u32; CODEBOOK_SIZE];
    let mut max_dis = 0usize;
    let mut i = 0usize;
    while i < CODEBOOK_SIZE {
        let entry = cb[i];
        let ob = offset_bytes(entry.kind);
        let big = entry.lit as usize > DEC_LITERAL_COPY || entry.len as usize > MAX_SMALL_LEN;
        let mask = ((1u64 << (8 * ob)) - 1) as u32;
        nb[i] = (ob as u8) | if big { BIG_FLAG } else { 0 };
        pack[i] = if big {
            1u64 << 31
        } else {
            (mask as u64)
                | ((ob as u64) << 32)
                | ((entry.lit as u64) << 40)
                | (((entry.lit + entry.len) as u64) << 58)
        };
        full_lit[i] = entry.lit;
        full_len[i] = entry.len;
        let kmax = kind_max_dis(entry.kind);
        if kmax > max_dis {
            max_dis = kmax;
        }
        i += 1;
    }
    DecodeTables {
        pack,
        nb,
        full_lit,
        full_len,
        max_dis,
    }
}

const fn entries_wellformed(cb: &[Entry; CODEBOOK_SIZE]) -> bool {
    let mut i = 0;
    while i < CODEBOOK_SIZE {
        let entry = cb[i];
        match entry.kind {
            Kind::L => {
                if entry.lit == 0 || entry.len != 0 {
                    return false;
                }
            }
            _ => {
                if entry.len == 0 {
                    return false;
                }
            }
        }
        if entry.lit as usize > MAX_BLOCK_OUTPUT || entry.len as usize > MAX_BLOCK_OUTPUT {
            return false;
        }
        i += 1;
    }
    true
}

const fn entries_distinct(cb: &[Entry; CODEBOOK_SIZE]) -> bool {
    let mut i = 0;
    while i < CODEBOOK_SIZE {
        let mut j = i + 1;
        while j < CODEBOOK_SIZE {
            if cb[i].kind as u8 == cb[j].kind as u8
                && cb[i].lit == cb[j].lit
                && cb[i].len == cb[j].len
            {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    true
}

const fn has_entry(cb: &[Entry; CODEBOOK_SIZE], kind: Kind, lit: u32, len: u32) -> bool {
    let mut i = 0;
    while i < CODEBOOK_SIZE {
        if cb[i].kind as u8 == kind as u8 && cb[i].lit == lit && cb[i].len == len {
            return true;
        }
        i += 1;
    }
    false
}

const fn is_composable(cb: &[Entry; CODEBOOK_SIZE]) -> bool {
    let mut lit = 1u32;
    while lit <= 32768 {
        if !has_entry(cb, Kind::L, lit, 0) {
            return false;
        }
        lit *= 2;
    }
    let mut len = 16u32;
    while len <= 65536 {
        if !has_entry(cb, Kind::R, 0, len) {
            return false;
        }
        len *= 2;
    }
    true
}

const fn big_tokens_wellformed(cb: &[Entry; CODEBOOK_SIZE]) -> bool {
    if !VECTOR_WIDTH.is_power_of_two() {
        return false;
    }
    let mut i = 0;
    while i < CODEBOOK_SIZE {
        let e = cb[i];
        let big = e.lit as usize > DEC_LITERAL_COPY || e.len as usize > MAX_SMALL_LEN;
        if big {
            if offset_bytes(e.kind) != 0 {
                return false;
            }
            if (e.lit != 0 && e.len != 0)
                || (e.lit as usize) & (VECTOR_WIDTH - 1) != 0
                || (e.len as usize) & (VECTOR_WIDTH - 1) != 0
            {
                return false;
            }
        }
        i += 1;
    }
    true
}

pub(crate) static TABLES_A: DecodeTables = build_tables(&CODEBOOK_A);
pub(crate) static TABLES_S: DecodeTables = build_tables(&CODEBOOK_S);
const PACK_A: [u64; CODEBOOK_SIZE] = build_tables(&CODEBOOK_A).pack;
const PACK_S: [u64; CODEBOOK_SIZE] = build_tables(&CODEBOOK_S).pack;

const _: () = assert!(entries_wellformed(&CODEBOOK_A) && entries_wellformed(&CODEBOOK_S));
const _: () = assert!(entries_distinct(&CODEBOOK_A) && entries_distinct(&CODEBOOK_S));
const _: () = assert!(is_composable(&CODEBOOK_A) && is_composable(&CODEBOOK_S));
const _: () = assert!(big_tokens_wellformed(&CODEBOOK_A) && big_tokens_wellformed(&CODEBOOK_S));
const _: () = assert!(TABLES_S.max_dis == MAX_DIS_S);
const _: () = assert!(TABLES_A.max_dis == MAX_DIS_A);

// ---------------------------------------------------------------------------
// Safe zero-alloc Heavy decoder
// ---------------------------------------------------------------------------

#[cold]
#[inline(always)]
fn cold() {}

#[inline(always)]
fn unlikely(b: bool) -> bool {
    if b {
        cold();
    }
    b
}

#[derive(Clone, Copy)]
struct BlockCursor {
    cp: usize,
    op: usize,
    lp: usize,
    out: usize,
    repeat_v: u32,
    has_repeat: bool,
}

#[inline(always)]
fn load_arr<const LEN: usize>(buf: &[u8], at: usize) -> Option<[u8; LEN]> {
    buf.get(at..)?.first_chunk::<LEN>().copied()
}

#[inline(always)]
fn store_arr<const LEN: usize>(buf: &mut [u8], at: usize, chunk: [u8; LEN]) -> bool {
    if let Some(dst) = buf.get_mut(at..).and_then(|s| s.first_chunk_mut::<LEN>()) {
        *dst = chunk;
        true
    } else {
        false
    }
}

#[inline(always)]
fn borrow_arr<const LEN: usize>(buf: &[u8], at: usize) -> Option<&[u8; LEN]> {
    buf.get(at..)?.first_chunk::<LEN>()
}

#[inline(always)]
fn copy_chunk<const LEN: usize>(src: &[u8], s: usize, dst: &mut [u8], d: usize) -> bool {
    let Some(src_c) = src.get(s..).and_then(|b| b.first_chunk::<LEN>()) else {
        return false;
    };
    let Some(dst_c) = dst.get_mut(d..).and_then(|b| b.first_chunk_mut::<LEN>()) else {
        return false;
    };
    *dst_c = *src_c;
    true
}

#[inline(always)]
fn copy_chunk_within<const LEN: usize>(buf: &mut [u8], s: usize, d: usize) -> bool {
    let Some(&chunk) = buf.get(s..).and_then(|b| b.first_chunk::<LEN>()) else {
        return false;
    };
    let Some(dst_c) = buf.get_mut(d..).and_then(|b| b.first_chunk_mut::<LEN>()) else {
        return false;
    };
    *dst_c = chunk;
    true
}

#[cold]
fn load_hist32_cold(hist: &[u8], back: usize) -> Option<&[u8; VECTOR_WIDTH]> {
    if back < VECTOR_WIDTH {
        return None;
    }
    let hist_at = hist.len().checked_sub(back)?;
    hist.get(hist_at..)?.first_chunk::<VECTOR_WIDTH>()
}

#[inline(always)]
fn pick_win_base<const OUT_W: usize>(dst_len: usize, out: usize) -> usize {
    if out <= OUT_W - PFX_QUAD_OUT {
        0
    } else {
        let runway = if OUT_W >= OUT_WIN_256K {
            8192
        } else if OUT_W >= OUT_WIN_64K {
            4096
        } else {
            2048
        };
        let hist_keep = OUT_W - runway;
        out.saturating_sub(hist_keep).min(dst_len - OUT_W)
    }
}

/// One small token inside a fixed-size output window `(hist, win: &mut [u8; OUT_W])`
/// (`at <= OUT_W - PFX_QUAD_OUT`): zero upper-bound checks on `cmd`/`off`/`lit`/`win`;
/// matches reaching before `win` (`dis > dst_at`) load via `load_hist32_cold` with
/// zero extra instructions in the fast path.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn step_window_fixed<
    const SMALL_BOOK: bool,
    const OUT_W: usize,
    const WITH_HIST: bool,
    const K: usize,
>(
    pack: &[u64; CODEBOOK_SIZE],
    cmd: &[u8; PFX_CMD],
    off: &[u8; PFX_OFF],
    lit_buf: &[u8; PFX_LIT],
    hist: &[u8],
    win: &mut [u8; OUT_W],
    cmd_base: usize,
    off_at: &mut usize,
    lit_at: &mut usize,
    at: &mut usize,
    v: &mut u32,
) -> bool {
    let Some(&c_byte) = cmd.get(cmd_base + K) else {
        return false;
    };
    let p = pack[usize::from(c_byte)];
    let mask = p as u32;
    let Some(&off_bytes) = off.get(*off_at..).and_then(|s| s.first_chunk::<4>()) else {
        return false;
    };
    let masked = u32::from_le_bytes(off_bytes) & mask;
    if unlikely((mask as i32) < 0) {
        return false;
    }
    let next_v = if SMALL_BOOK {
        (if mask != 0 { masked } else { *v }) & 0xffff
    } else if mask != 0 {
        masked
    } else {
        *v
    };
    let dis = (next_v as usize) + MIN_DIS;
    let hi = (p >> 32) as usize;
    let lit = (hi >> 8) & MAX_MASK_LIT;
    let base = *at;
    let dst_at = base + lit;
    let Some(&lit16) = lit_buf
        .get(*lit_at..)
        .and_then(|s| s.first_chunk::<DEC_LITERAL_COPY>())
    else {
        return false;
    };
    if !WITH_HIST {
        let Some(src_at) = dst_at.checked_sub(dis) else {
            return false;
        };
        *off_at += hi & MAX_MASK_OB;
        *lit_at += lit;
        *at = base + ((p >> 58) as usize);
        *v = next_v;
        let Some(dst16) = win
            .get_mut(base..)
            .and_then(|s| s.first_chunk_mut::<DEC_LITERAL_COPY>())
        else {
            return false;
        };
        *dst16 = lit16;
        let Some(&mchunk) = win
            .get(src_at..)
            .and_then(|s| s.first_chunk::<VECTOR_WIDTH>())
        else {
            return false;
        };
        let Some(dst32) = win
            .get_mut(dst_at..)
            .and_then(|s| s.first_chunk_mut::<VECTOR_WIDTH>())
        else {
            return false;
        };
        *dst32 = mchunk;
        return true;
    }
    let Some(dst16) = win
        .get_mut(base..)
        .and_then(|s| s.first_chunk_mut::<DEC_LITERAL_COPY>())
    else {
        return false;
    };
    *dst16 = lit16;
    let mchunk_ref = match dst_at.checked_sub(dis) {
        Some(src_at) => {
            let Some(mc) = win
                .get(src_at..)
                .and_then(|s| s.first_chunk::<VECTOR_WIDTH>())
            else {
                return false;
            };
            mc
        }
        None => {
            cold();
            if SMALL_BOOK {
                return false;
            }
            let Some(mc) = load_hist32_cold(hist, dis - dst_at) else {
                return false;
            };
            mc
        }
    };
    let mchunk = *mchunk_ref;
    *off_at += hi & MAX_MASK_OB;
    *lit_at += lit;
    *at = base + ((p >> 58) as usize);
    *v = next_v;
    let Some(dst32) = win
        .get_mut(dst_at..)
        .and_then(|s| s.first_chunk_mut::<VECTOR_WIDTH>())
    else {
        return false;
    };
    *dst32 = mchunk;
    true
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn window_quads_body<const SMALL_BOOK: bool, const OUT_W: usize, const WITH_HIST: bool>(
    pack: &[u64; CODEBOOK_SIZE],
    cmd: &[u8; PFX_CMD],
    off: &[u8; PFX_OFF],
    lit_buf: &[u8; PFX_LIT],
    hist: &[u8],
    win: &mut [u8; OUT_W],
    out_start: usize,
    mut v: u32,
) -> (usize, usize, usize, usize, u32, bool) {
    let mut cmd_at = 0usize;
    let mut off_at = 0usize;
    let mut lit_at = 0usize;
    let mut at = out_start;
    let mut ok = true;
    while cmd_at <= PFX_CMD - PFX_QUAD
        && off_at <= PFX_OFF_BUDGET - PFX_QUAD_OFF
        && lit_at <= PFX_LIT_BUDGET - PFX_QUAD_LIT
        && at <= OUT_W - PFX_QUAD_OUT
    {
        macro_rules! pstep {
            ($k:literal) => {
                if !step_window_fixed::<SMALL_BOOK, OUT_W, WITH_HIST, $k>(
                    pack,
                    cmd,
                    off,
                    lit_buf,
                    hist,
                    win,
                    cmd_at,
                    &mut off_at,
                    &mut lit_at,
                    &mut at,
                    &mut v,
                ) {
                    cmd_at += $k;
                    ok = false;
                    break;
                }
            };
        }
        pstep!(0);
        pstep!(1);
        pstep!(2);
        pstep!(3);
        cmd_at += 4;
    }
    (cmd_at, off_at, lit_at, at - out_start, v, ok)
}

#[cfg(feature = "simd")]
#[allow(clippy::too_many_arguments)]
#[archmage::attune(wrap, inline(never))]
fn run_window_fixed_v3<const SMALL_BOOK: bool, const OUT_W: usize, const WITH_HIST: bool>(
    _token: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    cp_end: usize,
    op_end: usize,
    lp_end: usize,
    out_lim: usize,
    cur: &mut BlockCursor,
) -> Result<RunExit, DecompressionError> {
    let tables = if SMALL_BOOK { &TABLES_S } else { &TABLES_A };
    let pack = if SMALL_BOOK { &PACK_S } else { &PACK_A };
    let out_guard_abs = out_lim.saturating_sub(PFX_QUAD_OUT - VECTOR_WIDTH);
    let mut iters = 0u32;
    while cur.out <= out_guard_abs
        && (WITH_HIST || cur.out <= OUT_W - PFX_QUAD_OUT)
        && cp_end - cur.cp >= PFX_CMD
        && src.len() - cur.op >= PFX_OFF
        && src.len() - cur.lp >= PFX_LIT
        && iters < 32
    {
        iters += 1;
        let Some(cmd) = borrow_arr::<PFX_CMD>(src, cur.cp) else {
            break;
        };
        let Some(off) = borrow_arr::<PFX_OFF>(src, cur.op) else {
            break;
        };
        let Some(lit_buf) = borrow_arr::<PFX_LIT>(src, cur.lp) else {
            break;
        };
        let (dc, doff, dlit, dout, next_v, ok) = if WITH_HIST {
            let wb = pick_win_base::<OUT_W>(dst.len(), cur.out);
            let (hist, rest) = dst.split_at_mut(wb);
            let Some(win) = rest.first_chunk_mut::<OUT_W>() else {
                break;
            };
            window_quads_body::<SMALL_BOOK, OUT_W, true>(
                pack,
                cmd,
                off,
                lit_buf,
                hist,
                win,
                cur.out - wb,
                cur.repeat_v,
            )
        } else {
            let Some(win) = dst.first_chunk_mut::<OUT_W>() else {
                break;
            };
            window_quads_body::<SMALL_BOOK, OUT_W, false>(
                pack,
                cmd,
                off,
                lit_buf,
                &[],
                win,
                cur.out,
                cur.repeat_v,
            )
        };
        cur.cp += dc;
        cur.op += doff;
        cur.lp += dlit;
        cur.out += dout;
        cur.repeat_v = next_v;
        if cur.op > op_end || cur.lp > lp_end {
            return Err(BAD);
        }
        if !ok && !handle_big_body(tables, src, dst, cur, lp_end, out_lim)? {
            return Ok(RunExit::Fallback);
        }
        if ok && dc == 0 {
            break;
        }
    }
    if iters >= 32 {
        Ok(RunExit::Budget)
    } else {
        Ok(RunExit::Tail)
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn run_window_fixed_scalar<const SMALL_BOOK: bool, const OUT_W: usize, const WITH_HIST: bool>(
    src: &[u8],
    dst: &mut [u8],
    cp_end: usize,
    op_end: usize,
    lp_end: usize,
    out_lim: usize,
    cur: &mut BlockCursor,
) -> Result<RunExit, DecompressionError> {
    let tables = if SMALL_BOOK { &TABLES_S } else { &TABLES_A };
    let pack = if SMALL_BOOK { &PACK_S } else { &PACK_A };
    let out_guard_abs = out_lim.saturating_sub(PFX_QUAD_OUT - VECTOR_WIDTH);
    let mut iters = 0u32;
    while cur.out <= out_guard_abs
        && (WITH_HIST || cur.out <= OUT_W - PFX_QUAD_OUT)
        && cp_end - cur.cp >= PFX_CMD
        && src.len() - cur.op >= PFX_OFF
        && src.len() - cur.lp >= PFX_LIT
        && iters < 32
    {
        iters += 1;
        let Some(cmd) = borrow_arr::<PFX_CMD>(src, cur.cp) else {
            break;
        };
        let Some(off) = borrow_arr::<PFX_OFF>(src, cur.op) else {
            break;
        };
        let Some(lit_buf) = borrow_arr::<PFX_LIT>(src, cur.lp) else {
            break;
        };
        let (dc, doff, dlit, dout, next_v, ok) = if WITH_HIST {
            let wb = pick_win_base::<OUT_W>(dst.len(), cur.out);
            let (hist, rest) = dst.split_at_mut(wb);
            let Some(win) = rest.first_chunk_mut::<OUT_W>() else {
                break;
            };
            window_quads_body::<SMALL_BOOK, OUT_W, true>(
                pack,
                cmd,
                off,
                lit_buf,
                hist,
                win,
                cur.out - wb,
                cur.repeat_v,
            )
        } else {
            let Some(win) = dst.first_chunk_mut::<OUT_W>() else {
                break;
            };
            window_quads_body::<SMALL_BOOK, OUT_W, false>(
                pack,
                cmd,
                off,
                lit_buf,
                &[],
                win,
                cur.out,
                cur.repeat_v,
            )
        };
        cur.cp += dc;
        cur.op += doff;
        cur.lp += dlit;
        cur.out += dout;
        cur.repeat_v = next_v;
        if cur.op > op_end || cur.lp > lp_end {
            return Err(BAD);
        }
        if !ok && !handle_big_body(tables, src, dst, cur, lp_end, out_lim)? {
            return Ok(RunExit::Fallback);
        }
        if ok && dc == 0 {
            break;
        }
    }
    if iters >= 32 {
        Ok(RunExit::Budget)
    } else {
        Ok(RunExit::Tail)
    }
}

/// One small token inside an 8-token group where `w = &mut dst[..out0 + GROUP_OUT_GUARD]`
/// (zero window split!) and `cmd_g`/`off_g`/`lit_g` are fixed-size arrays borrowed once
/// per 8 tokens.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn step_group<const K: usize>(
    pack: &[u64; CODEBOOK_SIZE],
    cmd_g: &[u8; GROUP_CMD],
    off_g: &[u8; GROUP_OFF],
    lit_g: &[u8; GROUP_LIT],
    w: &mut [u8],
    out0: usize,
    dop: &mut usize,
    dlp: &mut usize,
    delta: &mut usize,
    v: &mut u32,
) -> bool {
    let p = pack[usize::from(cmd_g[K])];
    let mask = p as u32;
    let Some(off_bytes) = load_arr::<4>(off_g, *dop) else {
        return false;
    };
    let masked = u32::from_le_bytes(off_bytes) & mask;
    if unlikely((mask as i32) < 0) {
        return false;
    }
    let next_v = if mask != 0 { masked } else { *v };
    let dis = (next_v as usize) + MIN_DIS;
    let hi = (p >> 32) as usize;
    let ob = hi & MAX_MASK_OB;
    let lit = (hi >> 8) & MAX_MASK_LIT;
    let total = (p >> 58) as usize;
    let d0 = *delta;
    let d_lit = d0 + lit;
    let base = out0 + d0;
    let dst_at = out0 + d_lit;
    let Some(src_at) = dst_at.checked_sub(dis) else {
        return false;
    };
    let Some(lit16) = load_arr::<DEC_LITERAL_COPY>(lit_g, *dlp) else {
        return false;
    };
    if !store_arr::<DEC_LITERAL_COPY>(w, base, lit16) {
        return false;
    }
    let Some(mchunk) = load_arr::<VECTOR_WIDTH>(w, src_at) else {
        return false;
    };
    if !store_arr::<VECTOR_WIDTH>(w, dst_at, mchunk) {
        return false;
    }
    *dop += ob;
    *dlp += lit;
    *delta = d0 + total;
    *v = next_v;
    true
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RunExit {
    /// Reached budget (`>= 128` groups); caller should check `Stop` and re-enter.
    Budget,
    /// Near stream/output tail (`< GROUP` tokens or `< GROUP_OUT_GUARD` bytes left).
    Tail,
    /// Encountered a non-big failure (bad distance or unexpected corner); fall back to `exact_step`.
    Fallback,
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn run_block_body(
    tables: &DecodeTables,
    src: &[u8],
    dst: &mut [u8],
    cp_end: usize,
    op_end: usize,
    lp_end: usize,
    out_lim: usize,
    cur: &mut BlockCursor,
) -> Result<RunExit, DecompressionError> {
    // Both codebooks use this runner. The entry mask bounds a new offset to
    // its encoded width, and the cursor retains that value for repeat tokens.
    let pack = &tables.pack;
    let cp_lim = cp_end.min(src.len()).checked_sub(GROUP_CMD);
    let op_lim = src.len().checked_sub(GROUP_OFF);
    let lp_lim = src.len().checked_sub(GROUP_LIT);
    let out_guard = dst.len().checked_sub(GROUP_OUT_GUARD);

    let single_op_lim = src.len().checked_sub(4);
    let single_lp_lim = src.len().checked_sub(DEC_LITERAL_COPY);
    let single_out_lim = out_lim.checked_sub(MAX_SMALL_OUT);

    let mut groups_total = 0u32;
    loop {
        if cfg!(feature = "heavy-batched")
            && let (Some(cp_lim), Some(op_lim), Some(lp_lim), Some(out_guard)) =
                (cp_lim, op_lim, lp_lim, out_guard)
        {
            let mut c = cur.cp;
            let mut o = cur.op;
            let mut l = cur.lp;
            let mut d = cur.out;
            let mut rv = cur.repeat_v;
            let mut hit_stop = false;

            loop {
                if c > cp_lim || o > op_lim || l > lp_lim || d > out_guard {
                    break;
                }
                if groups_total >= 128 {
                    break;
                }
                groups_total += 1;

                let Some(cmd_g) = src.get(c..).and_then(|s| s.first_chunk::<GROUP_CMD>()) else {
                    break;
                };
                let Some(off_g) = src.get(o..).and_then(|s| s.first_chunk::<GROUP_OFF>()) else {
                    break;
                };
                let Some(lit_g) = src.get(l..).and_then(|s| s.first_chunk::<GROUP_LIT>()) else {
                    break;
                };
                let Some(w_end) = d.checked_add(GROUP_OUT_GUARD) else {
                    break;
                };
                let Some(w) = dst.get_mut(..w_end) else {
                    break;
                };

                let mut dop = 0usize;
                let mut dlp = 0usize;
                let mut delta = 0usize;
                macro_rules! gstep {
                    ($k:literal) => {
                        if !step_group::<$k>(
                            pack, cmd_g, off_g, lit_g, w, d, &mut dop, &mut dlp, &mut delta,
                            &mut rv,
                        ) {
                            c += $k;
                            o += dop;
                            l += dlp;
                            d += delta;
                            hit_stop = true;
                            break;
                        }
                    };
                }
                gstep!(0);
                gstep!(1);
                gstep!(2);
                gstep!(3);
                gstep!(4);
                gstep!(5);
                gstep!(6);
                gstep!(7);
                c += 8;
                o += dop;
                l += dlp;
                d += delta;
            }

            cur.cp = c;
            cur.op = o;
            cur.lp = l;
            cur.out = d;
            cur.repeat_v = rv;

            if cur.op > op_end || cur.lp > lp_end {
                return Err(BAD);
            }
            if hit_stop {
                if handle_big_body(tables, src, dst, cur, lp_end, out_lim)? {
                    continue;
                }
                return Ok(RunExit::Fallback);
            }
            if groups_total >= 128 {
                return Ok(RunExit::Budget);
            }
        }

        // The single-token fast loop also handles input too short for a group.
        if let (Some(sop), Some(slp), Some(sout)) = (single_op_lim, single_lp_lim, single_out_lim) {
            let mut single_steps = 0u32;
            while cur.cp < cp_end
                && cur.op <= sop
                && cur.lp <= slp
                && cur.out <= sout
                && single_steps < 1024
            {
                single_steps += 1;
                let Some(&c_byte) = src.get(cur.cp) else {
                    return Err(BAD);
                };
                let p = pack[usize::from(c_byte)];
                let mask = p as u32;
                if unlikely((mask as i32) < 0) {
                    if cur.op > op_end || cur.lp > lp_end {
                        return Err(BAD);
                    }
                    if handle_big_body(tables, src, dst, cur, lp_end, out_lim)? {
                        continue;
                    }
                    return Ok(RunExit::Fallback);
                }
                let Some(off_bytes) = load_arr::<4>(src, cur.op) else {
                    return Ok(RunExit::Fallback);
                };
                let masked = u32::from_le_bytes(off_bytes) & mask;
                let next_v = if mask != 0 { masked } else { cur.repeat_v };
                let dis = (next_v as usize) + MIN_DIS;
                let hi = (p >> 32) as usize;
                let ob = hi & MAX_MASK_OB;
                let lit = (hi >> 8) & MAX_MASK_LIT;
                let total = (p >> 58) as usize;
                let base = cur.out;
                let dst_at = base + lit;
                let Some(src_at) = dst_at.checked_sub(dis) else {
                    return Err(BAD);
                };
                let Some(lit16) = load_arr::<DEC_LITERAL_COPY>(src, cur.lp) else {
                    return Ok(RunExit::Fallback);
                };
                if !store_arr::<DEC_LITERAL_COPY>(dst, base, lit16) {
                    return Ok(RunExit::Fallback);
                }
                let Some(mchunk) = load_arr::<VECTOR_WIDTH>(dst, src_at) else {
                    return Ok(RunExit::Fallback);
                };
                if !store_arr::<VECTOR_WIDTH>(dst, dst_at, mchunk) {
                    return Ok(RunExit::Fallback);
                }
                cur.cp += 1;
                cur.op += ob;
                cur.lp += lit;
                cur.out = base + total;
                cur.repeat_v = next_v;
            }
            if cur.op > op_end || cur.lp > lp_end {
                return Err(BAD);
            }
            if single_steps >= 1024 {
                return Ok(RunExit::Budget);
            }
        }
        return Ok(RunExit::Tail);
    }
}

#[cfg(feature = "simd")]
#[allow(clippy::too_many_arguments)]
#[archmage::attune(wrap, inline(never))]
fn run_block_v3(
    _token: X64V3Token,
    tables: &DecodeTables,
    src: &[u8],
    dst: &mut [u8],
    cp_end: usize,
    op_end: usize,
    lp_end: usize,
    out_lim: usize,
    cur: &mut BlockCursor,
) -> Result<RunExit, DecompressionError> {
    run_block_body(tables, src, dst, cp_end, op_end, lp_end, out_lim, cur)
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn run_block_scalar(
    tables: &DecodeTables,
    src: &[u8],
    dst: &mut [u8],
    cp_end: usize,
    op_end: usize,
    lp_end: usize,
    out_lim: usize,
    cur: &mut BlockCursor,
) -> Result<RunExit, DecompressionError> {
    run_block_body(tables, src, dst, cp_end, op_end, lp_end, out_lim, cur)
}

/// Fast overlapping/non-overlapping repeat copy using doubling `copy_within`
/// (full AVX2/ERMS bandwidth even when `dis < len`, e.g. `R(0, 65536)` at `dis=33`).
#[inline(never)]
fn copy_match_long(dst: &mut [u8], out: usize, dis: usize, len: usize) {
    if dis >= len {
        dst.copy_within(out - dis..out - dis + len, out);
    } else {
        dst.copy_within(out - dis..out, out);
        let mut done = dis;
        while done < len {
            let chunk = done.min(len - done);
            dst.copy_within(out..out + chunk, out + done);
            done += chunk;
        }
    }
}

#[inline(never)]
fn copy_lit_long(
    src: &[u8],
    lp: usize,
    dst: &mut [u8],
    out: usize,
    lit: usize,
) -> Result<(), DecompressionError> {
    let src_lits = src.get(lp..lp + lit).ok_or(BAD)?;
    let dst_lits = dst.get_mut(out..out + lit).ok_or(BAD)?;
    dst_lits.copy_from_slice(src_lits);
    Ok(())
}

/// Handles a big token (`lit >= 32` or `len >= 64`, `ob == 0`) fast using 4
/// sequential 32B copies for `<= 128` bytes (valid even for overlapping
/// `dis == 33` since `33 > 32`) and doubling `copy_within` for larger spans.
/// Intentionally NOT `#[cold]` so LLVM emits full 32B AVX2 vector moves
/// instead of size-optimized byte+XMM sequences (hot on screen/indexed streams).
#[inline(always)]
fn handle_big_body(
    tables: &DecodeTables,
    src: &[u8],
    dst: &mut [u8],
    cur: &mut BlockCursor,
    lp_end: usize,
    out_lim: usize,
) -> Result<bool, DecompressionError> {
    let c = usize::from(*src.get(cur.cp).ok_or(BAD)?);
    if (tables.pack[c] as i32) >= 0 {
        return Ok(false);
    }
    let lit = tables.full_lit[c] as usize;
    let len = tables.full_len[c] as usize;
    if lit > 0 {
        if lit > lp_end.saturating_sub(cur.lp) || cur.out > out_lim || lit > out_lim - cur.out {
            return Err(BAD);
        }
        if lit <= 128 && out_lim - cur.out >= 96 && src.len() - cur.lp >= 128 {
            if !copy_chunk::<128>(src, cur.lp, dst, cur.out) {
                return Err(BAD);
            }
        } else {
            copy_lit_long(src, cur.lp, dst, cur.out, lit)?;
        }
        cur.cp += 1;
        cur.lp += lit;
        cur.out += lit;
        return Ok(true);
    }
    if !cur.has_repeat {
        return Err(BAD);
    }
    if cur.out > out_lim || len > out_lim - cur.out {
        return Err(BAD);
    }
    let dis = cur.repeat_v as usize + MIN_DIS;
    if dis > cur.out {
        return Err(BAD);
    }
    if len <= 128 && out_lim - cur.out >= 96 {
        let s = cur.out - dis;
        let d = cur.out;
        if !(copy_chunk_within::<VECTOR_WIDTH>(dst, s, d)
            && copy_chunk_within::<VECTOR_WIDTH>(dst, s + 32, d + 32)
            && copy_chunk_within::<VECTOR_WIDTH>(dst, s + 64, d + 64)
            && copy_chunk_within::<VECTOR_WIDTH>(dst, s + 96, d + 96))
        {
            return Err(BAD);
        }
    } else {
        copy_match_long(dst, cur.out, dis, len);
    }
    cur.cp += 1;
    cur.out += len;
    Ok(true)
}

#[cfg(feature = "simd")]
#[archmage::attune(wrap, inline(never))]
fn handle_big_v3(
    _token: X64V3Token,
    tables: &DecodeTables,
    src: &[u8],
    dst: &mut [u8],
    cur: &mut BlockCursor,
    lp_end: usize,
    out_lim: usize,
) -> Result<bool, DecompressionError> {
    handle_big_body(tables, src, dst, cur, lp_end, out_lim)
}

#[inline(never)]
fn handle_big_scalar(
    tables: &DecodeTables,
    src: &[u8],
    dst: &mut [u8],
    cur: &mut BlockCursor,
    lp_end: usize,
    out_lim: usize,
) -> Result<bool, DecompressionError> {
    handle_big_body(tables, src, dst, cur, lp_end, out_lim)
}

#[cold]
#[inline(never)]
fn exact_step(
    tables: &DecodeTables,
    src: &[u8],
    dst: &mut [u8],
    cur: &mut BlockCursor,
    op_end: usize,
    lp_end: usize,
    out_lim: usize,
) -> Result<(), DecompressionError> {
    let c = usize::from(*src.get(cur.cp).ok_or(BAD)?);
    cur.cp += 1;

    let lit = tables.full_lit[c] as usize;
    let len = tables.full_len[c] as usize;
    let ob = usize::from(tables.nb[c] & !BIG_FLAG);

    if lit > lp_end.saturating_sub(cur.lp) || ob > op_end.saturating_sub(cur.op) {
        return Err(BAD);
    }
    let total_out = lit.checked_add(len).ok_or(BAD)?;
    if cur.out > out_lim || total_out > out_lim - cur.out {
        return Err(BAD);
    }

    if lit > 0 {
        let src_lits = src.get(cur.lp..cur.lp + lit).ok_or(BAD)?;
        let dst_lits = dst.get_mut(cur.out..cur.out + lit).ok_or(BAD)?;
        dst_lits.copy_from_slice(src_lits);
        cur.lp += lit;
        cur.out += lit;
    }

    if ob > 0 {
        let ob_slice = src.get(cur.op..cur.op + ob).ok_or(BAD)?;
        let mut v = 0u32;
        for (i, &b) in ob_slice.iter().enumerate() {
            v |= u32::from(b) << (8 * i);
        }
        cur.op += ob;
        cur.repeat_v = v;
        cur.has_repeat = true;
    }

    if len > 0 {
        if !cur.has_repeat {
            return Err(BAD);
        }
        let dis = cur.repeat_v as usize + MIN_DIS;
        if dis > cur.out {
            return Err(BAD);
        }
        if len <= VECTOR_WIDTH {
            let chunk = load_arr::<VECTOR_WIDTH>(dst, cur.out - dis).ok_or(BAD)?;
            if !store_arr::<VECTOR_WIDTH>(dst, cur.out, chunk) {
                return Err(BAD);
            }
        } else {
            copy_match_long(dst, cur.out, dis, len);
        }
        cur.out += len;
    }
    Ok(())
}

#[inline(always)]
fn load_u24(buf: &[u8], at: usize) -> Option<usize> {
    let [a, b, c] = load_arr::<3>(buf, at)?;
    Some(u32::from_le_bytes([a, b, c, 0]) as usize)
}

#[inline(never)]
fn decode_impl<const SMALL_BOOK: bool>(
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "simd"))] v3: Option<
        X64V3Token,
    >,
    src: &[u8],
    dst: &mut [u8],
    stop: &impl Stop,
) -> Result<(), DecompressionError> {
    let tables = if SMALL_BOOK { &TABLES_S } else { &TABLES_A };
    let out_end = dst.len();
    let out_lim = out_end - HEAVY_LITERAL_SUFFIX;
    let mut block = HEADER_SIZE;
    let mut cur = BlockCursor {
        cp: 0,
        op: 0,
        lp: 0,
        out: 0,
        repeat_v: 0,
        has_repeat: false,
    };

    let handle_big = |tables: &DecodeTables,
                      src: &[u8],
                      dst: &mut [u8],
                      cur: &mut BlockCursor,
                      lp_end: usize,
                      out_lim: usize|
     -> Result<bool, DecompressionError> {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "simd"))]
        if let Some(tok) = v3 {
            return handle_big_v3(tok, tables, src, dst, cur, lp_end, out_lim);
        }
        handle_big_scalar(tables, src, dst, cur, lp_end, out_lim)
    };

    while cur.out < out_end {
        stop.check()?;
        let space = src.len().checked_sub(block).ok_or(BAD)?;
        if space < HEAVY_BLOCK_HEADER_SIZE {
            return Err(BAD);
        }
        let tok_cnt = load_u24(src, block).ok_or(BAD)?;
        let off_cnt = load_u24(src, block + 3).ok_or(BAD)?;
        let lit_cnt = load_u24(src, block + 6).ok_or(BAD)?;
        let payload = tok_cnt
            .checked_add(off_cnt)
            .and_then(|v| v.checked_add(lit_cnt))
            .ok_or(BAD)?;
        if payload > space - HEAVY_BLOCK_HEADER_SIZE {
            return Err(BAD);
        }

        cur.cp = block + HEAVY_BLOCK_HEADER_SIZE;
        let cp_end = cur.cp + tok_cnt;
        cur.op = cp_end;
        let op_end = cur.op + off_cnt;
        cur.lp = op_end;
        let lp_end = cur.lp + lit_cnt;

        let mut tail_steps = 0u32;
        while cur.cp < cp_end {
            // 1. Fixed-size output window (`1M` / `256K` / `64K` / `32K`):
            // First runs prefix mode (`WITH_HIST = false`, zero history overhead)
            // for `cur.out <= OUT_W - PFX_QUAD_OUT`, then sliding mode (`WITH_HIST = true`)
            // up to `out_lim - 252`.
            if cfg!(feature = "heavy-windowed") && cur.has_repeat {
                macro_rules! run_window_tier {
                    ($win_sz:expr, $with_hist:expr) => {
                        loop {
                            stop.check()?;
                            let exit = {
                                #[cfg(all(
                                    target_arch = "x86_64",
                                    target_feature = "sse2",
                                    feature = "simd"
                                ))]
                                if let Some(tok) = v3 {
                                    run_window_fixed_v3::<SMALL_BOOK, $win_sz, $with_hist>(
                                        tok, src, dst, cp_end, op_end, lp_end, out_lim, &mut cur,
                                    )?
                                } else {
                                    run_window_fixed_scalar::<SMALL_BOOK, $win_sz, $with_hist>(
                                        src, dst, cp_end, op_end, lp_end, out_lim, &mut cur,
                                    )?
                                }
                                #[cfg(not(all(
                                    target_arch = "x86_64",
                                    target_feature = "sse2",
                                    feature = "simd"
                                )))]
                                {
                                    run_window_fixed_scalar::<SMALL_BOOK, $win_sz, $with_hist>(
                                        src, dst, cp_end, op_end, lp_end, out_lim, &mut cur,
                                    )?
                                }
                            };
                            match exit {
                                RunExit::Budget => continue,
                                RunExit::Fallback => {
                                    exact_step(
                                        tables, src, dst, &mut cur, op_end, lp_end, out_lim,
                                    )?;
                                    continue;
                                }
                                RunExit::Tail => break,
                            }
                        }
                    };
                }
                if dst.len() >= OUT_WIN_1M {
                    run_window_tier!(OUT_WIN_1M, false);
                    run_window_tier!(OUT_WIN_1M, true);
                } else if dst.len() >= OUT_WIN_256K {
                    run_window_tier!(OUT_WIN_256K, false);
                    run_window_tier!(OUT_WIN_256K, true);
                } else if dst.len() >= OUT_WIN_64K {
                    run_window_tier!(OUT_WIN_64K, false);
                    run_window_tier!(OUT_WIN_64K, true);
                } else if dst.len() >= OUT_WIN_32K {
                    run_window_tier!(OUT_WIN_32K, false);
                    run_window_tier!(OUT_WIN_32K, true);
                }
            }

            // 2. General single-token fast loop, with optional eight-token groups.
            if cur.has_repeat {
                loop {
                    stop.check()?;
                    let exit = {
                        #[cfg(all(
                            target_arch = "x86_64",
                            target_feature = "sse2",
                            feature = "simd"
                        ))]
                        if let Some(tok) = v3 {
                            run_block_v3(
                                tok, tables, src, dst, cp_end, op_end, lp_end, out_lim, &mut cur,
                            )?
                        } else {
                            run_block_scalar(
                                tables, src, dst, cp_end, op_end, lp_end, out_lim, &mut cur,
                            )?
                        }
                        #[cfg(not(all(
                            target_arch = "x86_64",
                            target_feature = "sse2",
                            feature = "simd"
                        )))]
                        {
                            run_block_scalar(
                                tables, src, dst, cp_end, op_end, lp_end, out_lim, &mut cur,
                            )?
                        }
                    };
                    match exit {
                        RunExit::Budget => continue,
                        RunExit::Fallback => {
                            exact_step(tables, src, dst, &mut cur, op_end, lp_end, out_lim)?;
                            continue;
                        }
                        RunExit::Tail => break,
                    }
                }
            }

            if cur.cp < cp_end {
                if tail_steps & 1023 == 0 {
                    stop.check()?;
                }
                tail_steps = tail_steps.wrapping_add(1);
                if !(cur.has_repeat && handle_big(tables, src, dst, &mut cur, lp_end, out_lim)?) {
                    exact_step(tables, src, dst, &mut cur, op_end, lp_end, out_lim)?;
                }
            }
        }

        if cur.op != op_end || cur.lp > lp_end {
            return Err(BAD);
        }

        let left = lp_end - cur.lp;
        if left > out_end - cur.out {
            return Err(BAD);
        }
        if left > 0 {
            let src_tail = src.get(cur.lp..lp_end).ok_or(BAD)?;
            let dst_tail = dst.get_mut(cur.out..cur.out + left).ok_or(BAD)?;
            dst_tail.copy_from_slice(src_tail);
            cur.out += left;
        }
        block = lp_end;
    }

    if block != src.len() {
        return Err(BAD);
    }
    Ok(())
}

/// Decodes a misa77 Heavy stream (`0x01` or `0x05`) whose 8-byte header has
/// already been validated and whose declared decompressed length equals
/// `dst.len()`.
pub(crate) fn decode(
    src: &[u8],
    dst: &mut [u8],
    use_small_book: bool,
    stop: &impl Stop,
) -> Result<(), DecompressionError> {
    if dst.len() <= HEAVY_SMALL_LIM {
        let payload = src.get(HEADER_SIZE..).ok_or(BAD)?;
        if payload.len() != dst.len() {
            return Err(BAD);
        }
        dst.copy_from_slice(payload);
        return Ok(());
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "simd"))]
    let v3 = X64V3Token::summon();
    if use_small_book {
        decode_impl::<true>(
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "simd"))]
            v3,
            src,
            dst,
            stop,
        )
    } else {
        decode_impl::<false>(
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "simd"))]
            v3,
            src,
            dst,
            stop,
        )
    }
}
