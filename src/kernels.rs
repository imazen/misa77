//! Offset-plane merging, command replay, and DELTA restoration kernels.
//!
//! Port of misa77 v0.9.0 (`8d437fe4`), `src/decompressor_zoo/entropy_safe_dimpl.h`.
//! Copyright (c) 2026 Shreyas Ghildiyal. See `LICENSE-MIT`.

use alloc::boxed::Box;
#[cfg(feature = "simd")]
use archmage::prelude::*;
use enough::Stop;

use crate::codebook;
use crate::error::DecompressionError;
use crate::header::{PREFIX, SUFFIX};

const BAD: DecompressionError = DecompressionError::BadData;

#[cfg(test)]
#[inline]
fn for_each_flag(
    flags: &[u8],
    count: usize,
    stop: &impl Stop,
    mut emit: impl FnMut(usize, u32),
) -> Result<(), DecompressionError> {
    for chunk in (0..count).step_by(4096) {
        stop.check()?;
        let end = (chunk + 4096).min(count);
        let mut i = chunk;
        while i + 8 <= end {
            let byte = flags[i / 8];
            for k in 0..8 {
                emit(i + k, u32::from((byte >> k) & 1));
            }
            i += 8;
        }
        while i < end {
            emit(i, u32::from((flags[i / 8] >> (i % 8)) & 1));
            i += 1;
        }
    }
    Ok(())
}

#[cfg(test)]
#[inline]
fn byte_or_zero(bytes: &[u8], at: usize) -> u32 {
    u32::from(bytes.get(at).copied().unwrap_or(0))
}

#[cfg(all(
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64",
        target_arch = "wasm32"
    ),
    feature = "simd"
))]
const fn expand_table() -> [i64; 256] {
    let mut table = [0i64; 256];
    let mut flags = 0;
    while flags < 256 {
        let mut bytes = [0x80u8; 8];
        let mut compact = 0u8;
        let mut bit = 0;
        while bit < 8 {
            if flags & (1 << bit) != 0 {
                bytes[bit] = compact;
                compact += 1;
            }
            bit += 1;
        }
        table[flags] = i64::from_le_bytes(bytes);
        flags += 1;
    }
    table
}

// For each output position, select the next consumed entry of the class
// selected by that flag bit. The high bit zeroes unselected positions in
// `pshufb` / NEON `tbl`, so the two class streams can be woven with one shuffle each.
// 8-byte entries (2 KiB total) fit one SIB-scaled load.
#[cfg(all(
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64",
        target_arch = "wasm32"
    ),
    feature = "simd"
))]
const EXPAND: [i64; 256] = expand_table();

#[cfg(all(
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64",
        target_arch = "wasm32"
    ),
    feature = "simd"
))]
#[inline(always)]
fn load16(bytes: &[u8], at: usize) -> Result<&[u8; 16], DecompressionError> {
    bytes
        .get(at..)
        .and_then(|s| s.first_chunk::<16>())
        .ok_or(BAD)
}

#[cfg(all(
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64",
        target_arch = "wasm32"
    ),
    feature = "simd"
))]
#[inline(always)]
fn store16(bytes: &mut [u8], at: usize) -> Result<&mut [u8; 16], DecompressionError> {
    bytes
        .get_mut(at..)
        .and_then(|s| s.first_chunk_mut::<16>())
        .ok_or(BAD)
}

/// Exact and slack-extended byte planes for a coded block's offset streams.
#[derive(Clone, Copy)]
pub(crate) struct OffsetPlanes<'a> {
    /// `[low1, low2, high2, low3, mid3, high3, f1, f2]`
    pub(crate) exact: [&'a [u8]; 8],
    /// `[xlow1, xlow2, xhigh2, xlow3, xmid3, xhigh3]` with >= 16 trailing slack bytes.
    pub(crate) extended: [&'a [u8]; 6],
}

/// Resumable scalar offset merger: produces final `u32` distances in command
/// order on demand without materializing intermediate arrays.
struct OffsetMergerScalar<'a> {
    low1: &'a [u8],
    low2: &'a [u8],
    high2: &'a [u8],
    low3: &'a [u8],
    mid3: &'a [u8],
    high3: &'a [u8],
    f1: &'a [u8],
    f2: &'a [u8],
    count: usize,
    at: usize,
    i1: usize,
    w: usize,
    i2: usize,
    i3: usize,
}

impl<'a> OffsetMergerScalar<'a> {
    fn new(exact: [&'a [u8]; 8]) -> Result<Self, DecompressionError> {
        let [low1, low2, high2, low3, mid3, high3, f1, f2] = exact;
        let count1 = low1.len();
        let count2 = low2.len();
        let count3 = low3.len();
        if high2.len() != count2 || mid3.len() != count3 || high3.len() != count3 {
            return Err(BAD);
        }
        let wide_count = count2 + count3;
        let count = count1 + wide_count;
        if f1.len() < count.div_ceil(8) || f2.len() < wide_count.div_ceil(8) {
            return Err(BAD);
        }
        Ok(Self {
            low1,
            low2,
            high2,
            low3,
            mid3,
            high3,
            f1,
            f2,
            count,
            at: 0,
            i1: 0,
            w: 0,
            i2: 0,
            i3: 0,
        })
    }

    #[inline(always)]
    fn total(&self) -> usize {
        self.count
    }

    #[inline(always)]
    fn is_done(&self) -> bool {
        self.at == self.count
    }

    fn advance_into(
        &mut self,
        dst: &mut [u32],
        min_produce: usize,
    ) -> Result<usize, DecompressionError> {
        let n = min_produce.min(self.count - self.at);
        if dst.len() < n {
            return Err(BAD);
        }
        for slot in &mut dst[..n] {
            let at = self.at;
            let b1 = (self.f1[at / 8] >> (at % 8)) & 1;
            let value = if b1 == 0 {
                let v = u32::from(*self.low1.get(self.i1).ok_or(BAD)?);
                self.i1 += 1;
                v
            } else {
                let w = self.w;
                let f2_byte = *self.f2.get(w / 8).ok_or(BAD)?;
                let b2 = (f2_byte >> (w % 8)) & 1;
                self.w = w + 1;
                if b2 == 0 {
                    let lo = u32::from(*self.low2.get(self.i2).ok_or(BAD)?);
                    let hi = u32::from(*self.high2.get(self.i2).ok_or(BAD)?);
                    self.i2 += 1;
                    lo | (hi << 8)
                } else {
                    let lo = u32::from(*self.low3.get(self.i3).ok_or(BAD)?);
                    let mid = u32::from(*self.mid3.get(self.i3).ok_or(BAD)?);
                    let hi = u32::from(*self.high3.get(self.i3).ok_or(BAD)?);
                    self.i3 += 1;
                    lo | (mid << 8) | (hi << 16)
                }
            };
            *slot = value + PREFIX as u32;
            self.at = at + 1;
        }
        Ok(n)
    }
}

#[cfg(feature = "simd")]
#[attune(v3, import_intrinsics)]
fn load8(_t: X64V3Token, bytes: &[u8], at: usize) -> Option<__m128i> {
    let chunk = bytes.get(at..)?.first_chunk::<8>()?;
    Some(_mm_cvtsi64_si128(i64::from_le_bytes(*chunk)))
}

#[cfg(feature = "simd")]
#[attune(v3, import_intrinsics)]
fn load8_win<const WIN: usize, const MASK: usize>(
    _t: X64V3Token,
    bytes: &[u8; WIN],
    at: usize,
) -> __m128i {
    let i = at & MASK;
    let v = i64::from_le_bytes([
        bytes[i],
        bytes[i + 1],
        bytes[i + 2],
        bytes[i + 3],
        bytes[i + 4],
        bytes[i + 5],
        bytes[i + 6],
        bytes[i + 7],
    ]);
    _mm_cvtsi64_si128(v)
}

#[cfg(feature = "simd")]
#[attune(v3, import_intrinsics)]
fn store8_wide(_t: X64V3Token, dst: &mut [u8; WIDE_BUF_LEN], at: usize, v: __m128i) {
    let i = at & WIDE_MASK;
    let bytes = _mm_cvtsi128_si64(v).to_le_bytes();
    dst[i..i + 8].copy_from_slice(&bytes);
}

#[cfg(feature = "simd")]
#[attune(v3, import_intrinsics)]
fn expand_mask(_t: X64V3Token, flags: u8) -> __m128i {
    _mm_cvtsi64_si128(EXPAND[usize::from(flags)])
}

#[cfg(feature = "simd")]
#[attune(neon, import_intrinsics)]
fn load8_neon(_t: NeonToken, bytes: &[u8], at: usize) -> Option<uint8x16_t> {
    let chunk = bytes.get(at..)?.first_chunk::<8>()?;
    Some(vcombine_u8(vld1_u8(chunk), vdup_n_u8(0)))
}

#[cfg(feature = "simd")]
#[attune(neon, import_intrinsics)]
fn load8_win_neon<const WIN: usize, const MASK: usize>(
    _t: NeonToken,
    bytes: &[u8; WIN],
    at: usize,
) -> uint8x16_t {
    const {
        assert!(MASK + 8 <= WIN);
    }
    let i = at & MASK;
    let arr = [
        bytes[i],
        bytes[i + 1],
        bytes[i + 2],
        bytes[i + 3],
        bytes[i + 4],
        bytes[i + 5],
        bytes[i + 6],
        bytes[i + 7],
    ];
    vcombine_u8(vld1_u8(&arr), vdup_n_u8(0))
}

#[cfg(feature = "simd")]
#[attune(neon, import_intrinsics)]
fn store8_wide_neon(_t: NeonToken, dst: &mut [u8; WIDE_BUF_LEN], at: usize, v: uint8x8_t) {
    let i = at & WIDE_MASK;
    let mut bytes = [0u8; 8];
    vst1_u8(&mut bytes, v);
    dst[i..i + 8].copy_from_slice(&bytes);
}

#[cfg(feature = "simd")]
#[attune(neon, import_intrinsics)]
fn expand_mask_neon(_t: NeonToken, flags: u8) -> uint8x8_t {
    let bytes = EXPAND[usize::from(flags)].to_le_bytes();
    vld1_u8(&bytes)
}

#[cfg(feature = "simd")]
#[attune(neon, import_intrinsics)]
fn store_offsets_1_neon(
    _t: NeonToken,
    out_chunk: &mut [u32; 8],
    b0: uint8x8_t,
    prefix: uint32x4_t,
) {
    let u16_8 = vmovl_u8(b0);
    let lo = vaddq_u32(vmovl_u16(vget_low_u16(u16_8)), prefix);
    let hi = vaddq_u32(vmovl_high_u16(u16_8), prefix);
    let [d0, d1] = bytemuck::cast_mut::<[u32; 8], [[u32; 4]; 2]>(out_chunk);
    vst1q_u32(d0, lo);
    vst1q_u32(d1, hi);
}

#[cfg(feature = "simd")]
#[attune(neon, import_intrinsics)]
fn store_offsets_2_neon(
    _t: NeonToken,
    out_chunk: &mut [u32; 8],
    b0: uint8x8_t,
    b1: uint8x8_t,
    prefix: uint32x4_t,
) {
    #[cfg(target_endian = "little")]
    let p01 = vreinterpretq_u16_u8(vzip1q_u8(vcombine_u8(b0, b0), vcombine_u8(b1, b1)));
    #[cfg(target_endian = "big")]
    let p01 = vorrq_u16(vmovl_u8(b0), vshll_n_u8::<8>(b1));
    let lo = vaddq_u32(vmovl_u16(vget_low_u16(p01)), prefix);
    let hi = vaddq_u32(vmovl_high_u16(p01), prefix);
    let [d0, d1] = bytemuck::cast_mut::<[u32; 8], [[u32; 4]; 2]>(out_chunk);
    vst1q_u32(d0, lo);
    vst1q_u32(d1, hi);
}

#[cfg(feature = "simd")]
#[attune(neon, import_intrinsics)]
fn store_offsets_3_neon(
    _t: NeonToken,
    out_chunk: &mut [u32; 8],
    b0: uint8x8_t,
    b1: uint8x8_t,
    b2: uint8x8_t,
    prefix: uint32x4_t,
) {
    #[cfg(target_endian = "little")]
    let (lo, hi) = {
        let zero16 = vdupq_n_u8(0);
        let p01 = vreinterpretq_u16_u8(vzip1q_u8(vcombine_u8(b0, b0), vcombine_u8(b1, b1)));
        let p2z = vreinterpretq_u16_u8(vzip1q_u8(vcombine_u8(b2, b2), zero16));
        (
            vaddq_u32(vreinterpretq_u32_u16(vzip1q_u16(p01, p2z)), prefix),
            vaddq_u32(vreinterpretq_u32_u16(vzip2q_u16(p01, p2z)), prefix),
        )
    };
    #[cfg(target_endian = "big")]
    let (lo, hi) = {
        let p01 = vorrq_u16(vmovl_u8(b0), vshll_n_u8::<8>(b1));
        let b2_16 = vmovl_u8(b2);
        (
            vaddq_u32(
                vorrq_u32(
                    vmovl_u16(vget_low_u16(p01)),
                    vshlq_n_u32::<16>(vmovl_u16(vget_low_u16(b2_16))),
                ),
                prefix,
            ),
            vaddq_u32(
                vorrq_u32(
                    vmovl_high_u16(p01),
                    vshlq_n_u32::<16>(vmovl_high_u16(b2_16)),
                ),
                prefix,
            ),
        )
    };
    let [d0, d1] = bytemuck::cast_mut::<[u32; 8], [[u32; 4]; 2]>(out_chunk);
    vst1q_u32(d0, lo);
    vst1q_u32(d1, hi);
}

#[cfg(feature = "simd")]
#[attune(wasm128, import_intrinsics)]
fn load8_wasm(_t: Wasm128Token, bytes: &[u8], at: usize) -> Option<v128> {
    let chunk = bytes.get(at..)?.first_chunk::<8>()?;
    Some(u64x2(u64::from_le_bytes(*chunk), 0))
}

#[cfg(feature = "simd")]
#[attune(wasm128, import_intrinsics)]
fn load8_win_wasm<const WIN: usize, const MASK: usize>(
    _t: Wasm128Token,
    bytes: &[u8; WIN],
    at: usize,
) -> v128 {
    const {
        assert!(MASK + 8 <= WIN);
    }
    let i = at & MASK;
    let arr = [
        bytes[i],
        bytes[i + 1],
        bytes[i + 2],
        bytes[i + 3],
        bytes[i + 4],
        bytes[i + 5],
        bytes[i + 6],
        bytes[i + 7],
    ];
    u64x2(u64::from_le_bytes(arr), 0)
}

#[cfg(feature = "simd")]
#[attune(wasm128, import_intrinsics)]
fn store8_wide_wasm(_t: Wasm128Token, dst: &mut [u8; WIDE_BUF_LEN], at: usize, v: v128) {
    let i = at & WIDE_MASK;
    dst[i..i + 8].copy_from_slice(&u64x2_extract_lane::<0>(v).to_le_bytes());
}

#[cfg(feature = "simd")]
#[attune(wasm128, import_intrinsics)]
fn expand_mask_wasm(_t: Wasm128Token, flags: u8) -> v128 {
    u64x2(EXPAND[usize::from(flags)] as u64, 0x8080_8080_8080_8080)
}

#[cfg(feature = "simd")]
#[attune(wasm128, import_intrinsics)]
fn store_offsets_1_wasm(_t: Wasm128Token, out_chunk: &mut [u32; 8], b0: v128, prefix: v128) {
    let u16_8 = u16x8_extend_low_u8x16(b0);
    let lo = i32x4_add(u32x4_extend_low_u16x8(u16_8), prefix);
    let hi = i32x4_add(u32x4_extend_high_u16x8(u16_8), prefix);
    let [d0, d1] = bytemuck::cast_mut::<[u32; 8], [[u8; 16]; 2]>(out_chunk);
    v128_store(d0, lo);
    v128_store(d1, hi);
}

#[cfg(feature = "simd")]
#[attune(wasm128, import_intrinsics)]
fn store_offsets_2_wasm(
    _t: Wasm128Token,
    out_chunk: &mut [u32; 8],
    b0: v128,
    b1: v128,
    prefix: v128,
) {
    let p01 = u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(b0, b1);
    let lo = i32x4_add(u32x4_extend_low_u16x8(p01), prefix);
    let hi = i32x4_add(u32x4_extend_high_u16x8(p01), prefix);
    let [d0, d1] = bytemuck::cast_mut::<[u32; 8], [[u8; 16]; 2]>(out_chunk);
    v128_store(d0, lo);
    v128_store(d1, hi);
}

#[cfg(feature = "simd")]
#[attune(wasm128, import_intrinsics)]
fn store_offsets_3_wasm(
    _t: Wasm128Token,
    out_chunk: &mut [u32; 8],
    b0: v128,
    b1: v128,
    b2: v128,
    prefix: v128,
) {
    let z = u8x16_splat(0);
    let p01 = u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(b0, b1);
    let p2z = u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(b2, z);
    let lo = i32x4_add(u16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(p01, p2z), prefix);
    let hi = i32x4_add(
        u16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(p01, p2z),
        prefix,
    );
    let [d0, d1] = bytemuck::cast_mut::<[u32; 8], [[u8; 16]; 2]>(out_chunk);
    v128_store(d0, lo);
    v128_store(d1, hi);
}

// Small L1-resident sliding buffer for intermediate 2-/3-byte wide planes when
// a block contains 3-byte offsets (~1.5 KiB in Workspace, `noalias`).
// `WIDE_CAP = 504 <= 511` so `at & WIDE_MASK == at` and `at + 8 <= 519 < 520`.
#[cfg(all(
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64",
        target_arch = "wasm32"
    ),
    feature = "simd"
))]
const WIDE_CHUNK_MAX: usize = 256;
#[cfg(all(
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64",
        target_arch = "wasm32"
    ),
    feature = "simd"
))]
const WIDE_CAP: usize = 504;
#[cfg(all(
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64",
        target_arch = "wasm32"
    ),
    feature = "simd"
))]
const WIDE_MASK: usize = 511;
#[cfg(all(
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64",
        target_arch = "wasm32"
    ),
    feature = "simd"
))]
const WIDE_BUF_LEN: usize = 520;
#[cfg(all(
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64",
        target_arch = "wasm32"
    ),
    feature = "simd"
))]
const MERGE_WIN_264: usize = 264;
#[cfg(all(
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64",
        target_arch = "wasm32"
    ),
    feature = "simd"
))]
const MERGE_MASK_255: usize = 255;

/// Reusable scratch buffers for `merge_and_run_commands`, avoiding per-block
/// stack zero-initialization and large struct copies.
pub(crate) struct Workspace {
    off_buf: Box<[u32; OFF_BUF_LEN]>,
    #[cfg(all(
        any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            target_arch = "aarch64",
            target_arch = "wasm32"
        ),
        feature = "simd"
    ))]
    wide_buf: [Box<[u8; WIDE_BUF_LEN]>; 3],
    #[cfg(all(
        any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            target_arch = "aarch64",
            target_arch = "wasm32"
        ),
        feature = "simd"
    ))]
    lit_pad: Box<[u8; CMD_LIT_WIN]>,
}

pub(crate) const WORKSPACE_BYTES: usize = {
    let base = size_of::<[u32; OFF_BUF_LEN]>();
    #[cfg(all(
        any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            target_arch = "aarch64",
            target_arch = "wasm32"
        ),
        feature = "simd"
    ))]
    {
        base + size_of::<[[u8; WIDE_BUF_LEN]; 3]>() + size_of::<[u8; CMD_LIT_WIN]>()
    }
    #[cfg(not(all(
        any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            target_arch = "aarch64",
            target_arch = "wasm32"
        ),
        feature = "simd"
    )))]
    {
        base
    }
};

fn try_zeroed_array_box<T: bytemuck::Zeroable, const N: usize>()
-> Result<Box<[T; N]>, DecompressionError> {
    let slice = bytemuck::allocation::try_zeroed_slice_box::<T>(N)
        .map_err(|_| DecompressionError::AllocationFailed)?;
    Box::<[T; N]>::try_from(slice).map_err(|_| DecompressionError::AllocationFailed)
}

impl Workspace {
    pub(crate) fn try_new() -> Result<Self, DecompressionError> {
        Ok(Self {
            off_buf: try_zeroed_array_box()?,
            #[cfg(all(
                any(
                    all(target_arch = "x86_64", target_feature = "sse2"),
                    target_arch = "aarch64",
                    target_arch = "wasm32"
                ),
                feature = "simd"
            ))]
            wide_buf: [
                try_zeroed_array_box()?,
                try_zeroed_array_box()?,
                try_zeroed_array_box()?,
            ],
            #[cfg(all(
                any(
                    all(target_arch = "x86_64", target_feature = "sse2"),
                    target_arch = "aarch64",
                    target_arch = "wasm32"
                ),
                feature = "simd"
            ))]
            lit_pad: try_zeroed_array_box()?,
        })
    }
}

/// Resumable SIMD offset merger (shared state for AVX2 on x86_64, NEON on
/// aarch64, and WASM128 on wasm32): steps `f2` (into an L1-hot sliding 3-plane
/// workspace buffer when `count3 > 0`) and `f1` (into caller-supplied `u32` lag
/// storage) in 8-offset vector quanta, falling through to the scalar tail at block end.
#[cfg(all(
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64",
        target_arch = "wasm32"
    ),
    feature = "simd"
))]
struct OffsetMergerV3<'a> {
    low1: &'a [u8],
    low2: &'a [u8],
    high2: &'a [u8],
    low3: &'a [u8],
    mid3: &'a [u8],
    high3: &'a [u8],
    f1: &'a [u8],
    f2: &'a [u8],
    xlow1: &'a [u8],
    xlow2: &'a [u8],
    xhigh2: &'a [u8],
    xlow3: &'a [u8],
    xmid3: &'a [u8],
    xhigh3: &'a [u8],
    count: usize,
    wide_count: usize,
    count3: usize,
    at: usize,
    narrow_at: usize,
    wide_at: usize,
    wide_produced: usize,
    two_at: usize,
    three_at: usize,
    wide_buf_pos: usize,
    wide_buf_len: usize,
}

#[cfg(all(
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64",
        target_arch = "wasm32"
    ),
    feature = "simd"
))]
impl<'a> OffsetMergerV3<'a> {
    fn new(planes: OffsetPlanes<'a>) -> Result<Self, DecompressionError> {
        let [low1, low2, high2, low3, mid3, high3, f1, f2] = planes.exact;
        let [xlow1, xlow2, xhigh2, xlow3, xmid3, xhigh3] = planes.extended;
        let count1 = low1.len();
        let count2 = low2.len();
        let count3 = low3.len();
        if high2.len() != count2 || mid3.len() != count3 || high3.len() != count3 {
            return Err(BAD);
        }
        let wide_count = count2 + count3;
        let count = count1 + wide_count;
        if f1.len() < count.div_ceil(8) || f2.len() < wide_count.div_ceil(8) {
            return Err(BAD);
        }
        if xlow1.len() < count1 + 16
            || xlow2.len() < count2 + 16
            || xhigh2.len() < count2 + 16
            || xlow3.len() < count3 + 16
            || xmid3.len() < count3 + 16
            || xhigh3.len() < count3 + 16
        {
            return Err(BAD);
        }
        Ok(Self {
            low1,
            low2,
            high2,
            low3,
            mid3,
            high3,
            f1,
            f2,
            xlow1,
            xlow2,
            xhigh2,
            xlow3,
            xmid3,
            xhigh3,
            count,
            wide_count,
            count3,
            at: 0,
            narrow_at: 0,
            wide_at: 0,
            wide_produced: 0,
            two_at: 0,
            three_at: 0,
            wide_buf_pos: 0,
            wide_buf_len: 0,
        })
    }

    #[inline(always)]
    fn total(&self) -> usize {
        self.count
    }

    #[inline(always)]
    fn is_done(&self) -> bool {
        self.at == self.count
    }
}

#[cfg(feature = "simd")]
#[attune(v3, import_intrinsics)]
fn ensure_wide_v3(
    t: X64V3Token,
    m: &mut OffsetMergerV3<'_>,
    wide_buf: &mut [Box<[u8; WIDE_BUF_LEN]>; 3],
    need_wide: usize,
) -> bool {
    let avail = m.wide_buf_len - m.wide_buf_pos;
    if avail >= need_wide {
        return true;
    }
    let want_more = need_wide - avail;
    let rem_total = m.wide_count - m.wide_produced;
    if want_more > rem_total {
        return false;
    }
    let vec_avail = rem_total & !7;
    let vec_do = want_more.next_multiple_of(8).min(vec_avail);
    let need_space = vec_do.max(want_more);
    if m.wide_buf_len + need_space > WIDE_CAP {
        if avail != 0 {
            for plane in wide_buf.iter_mut() {
                plane.copy_within(m.wide_buf_pos..m.wide_buf_len, 0);
            }
        }
        m.wide_buf_pos = 0;
        m.wide_buf_len = avail;
        if m.wide_buf_len + need_space > WIDE_CAP {
            return false;
        }
    }
    let steps = vec_do / 8;
    if steps > 0 {
        let flag_start = m.wide_produced / 8;
        let mut out_pos = m.wide_buf_len;
        let mut two_at = m.two_at;
        let mut three_at = m.three_at;
        let (p0, rest) = wide_buf.split_at_mut(1);
        let (p1, p2) = rest.split_at_mut(1);
        let p0 = &mut *p0[0];
        let p1 = &mut *p1[0];
        let p2 = &mut *p2[0];
        let flags_slice = &m.f2[flag_start..flag_start + steps];
        if steps <= 32
            && let (Some(w_l2), Some(w_h2), Some(w_l3), Some(w_m3), Some(w_h3)) = (
                m.xlow2
                    .get(two_at..)
                    .and_then(|s| s.first_chunk::<MERGE_WIN_264>()),
                m.xhigh2
                    .get(two_at..)
                    .and_then(|s| s.first_chunk::<MERGE_WIN_264>()),
                m.xlow3
                    .get(three_at..)
                    .and_then(|s| s.first_chunk::<MERGE_WIN_264>()),
                m.xmid3
                    .get(three_at..)
                    .and_then(|s| s.first_chunk::<MERGE_WIN_264>()),
                m.xhigh3
                    .get(three_at..)
                    .and_then(|s| s.first_chunk::<MERGE_WIN_264>()),
            )
        {
            let mut o2 = 0usize;
            let mut o3 = 0usize;
            for &flags in flags_slice {
                let taken = flags.count_ones() as usize;
                let mw = expand_mask(t, flags);
                let mn = expand_mask(t, !flags);
                let b0 = _mm_or_si128(
                    _mm_shuffle_epi8(load8_win::<MERGE_WIN_264, MERGE_MASK_255>(t, w_l2, o2), mn),
                    _mm_shuffle_epi8(load8_win::<MERGE_WIN_264, MERGE_MASK_255>(t, w_l3, o3), mw),
                );
                let b1 = _mm_or_si128(
                    _mm_shuffle_epi8(load8_win::<MERGE_WIN_264, MERGE_MASK_255>(t, w_h2, o2), mn),
                    _mm_shuffle_epi8(load8_win::<MERGE_WIN_264, MERGE_MASK_255>(t, w_m3, o3), mw),
                );
                let b2 =
                    _mm_shuffle_epi8(load8_win::<MERGE_WIN_264, MERGE_MASK_255>(t, w_h3, o3), mw);
                store8_wide(t, p0, out_pos, b0);
                store8_wide(t, p1, out_pos, b1);
                store8_wide(t, p2, out_pos, b2);
                o2 += 8 - taken;
                o3 += taken;
                out_pos += 8;
            }
            two_at += o2;
            three_at += o3;
        } else {
            for &flags in flags_slice {
                let taken = flags.count_ones() as usize;
                let mw = expand_mask(t, flags);
                let mn = expand_mask(t, !flags);
                let (Some(l2), Some(l3), Some(h2), Some(m3), Some(h3)) = (
                    load8(t, m.xlow2, two_at),
                    load8(t, m.xlow3, three_at),
                    load8(t, m.xhigh2, two_at),
                    load8(t, m.xmid3, three_at),
                    load8(t, m.xhigh3, three_at),
                ) else {
                    return false;
                };
                let b0 = _mm_or_si128(_mm_shuffle_epi8(l2, mn), _mm_shuffle_epi8(l3, mw));
                let b1 = _mm_or_si128(_mm_shuffle_epi8(h2, mn), _mm_shuffle_epi8(m3, mw));
                let b2 = _mm_shuffle_epi8(h3, mw);
                store8_wide(t, p0, out_pos, b0);
                store8_wide(t, p1, out_pos, b1);
                store8_wide(t, p2, out_pos, b2);
                two_at += 8 - taken;
                three_at += taken;
                out_pos += 8;
            }
        }
        m.wide_produced += vec_do;
        m.wide_buf_len = out_pos;
        m.two_at = two_at;
        m.three_at = three_at;
    }

    if vec_do < want_more {
        while m.wide_produced < m.wide_count {
            let idx = m.wide_produced;
            let bit = (m.f2[idx / 8] >> (idx % 8)) & 1;
            let dst = m.wide_buf_len;
            if dst >= WIDE_BUF_LEN {
                return false;
            }
            if bit == 0 {
                let (Some(&lo), Some(&hi)) = (m.low2.get(m.two_at), m.high2.get(m.two_at)) else {
                    return false;
                };
                wide_buf[0][dst] = lo;
                wide_buf[1][dst] = hi;
                wide_buf[2][dst] = 0;
                m.two_at += 1;
            } else {
                let (Some(&lo), Some(&mid), Some(&hi)) = (
                    m.low3.get(m.three_at),
                    m.mid3.get(m.three_at),
                    m.high3.get(m.three_at),
                ) else {
                    return false;
                };
                wide_buf[0][dst] = lo;
                wide_buf[1][dst] = mid;
                wide_buf[2][dst] = hi;
                m.three_at += 1;
            }
            m.wide_buf_len = dst + 1;
            m.wide_produced = idx + 1;
        }
    }
    true
}

#[cfg(feature = "simd")]
#[attune(v3, import_intrinsics)]
fn advance_into_v3(
    t: X64V3Token,
    m: &mut OffsetMergerV3<'_>,
    wide_buf: &mut [Box<[u8; WIDE_BUF_LEN]>; 3],
    dst: &mut [u32],
    min_produce: usize,
) -> usize {
    let rem = m.count - m.at;
    let target = min_produce.min(rem);
    if target == 0 {
        return 0;
    }
    let vec_avail = rem & !7;
    let vec_do = target.next_multiple_of(8).min(vec_avail);
    let total_write = if vec_do >= target { vec_do } else { rem };
    if dst.len() < total_write {
        return usize::MAX;
    }

    let mut written = 0;
    let prefix = _mm256_set1_epi32(PREFIX as i32);
    let mut vec_left = vec_do;
    while vec_left > 0 {
        let chunk = vec_left.min(WIDE_CHUNK_MAX);
        let steps = chunk / 8;
        if m.wide_count == 0 {
            let (out_chunks, _) = dst[written..written + chunk].as_chunks_mut::<8>();
            let mut narrow_at = m.narrow_at;
            if let Some(w_l1) = m
                .xlow1
                .get(narrow_at..)
                .and_then(|s| s.first_chunk::<MERGE_WIN_264>())
            {
                let mut o1 = 0usize;
                for out_chunk in out_chunks {
                    let b0 = load8_win::<MERGE_WIN_264, MERGE_MASK_255>(t, w_l1, o1);
                    let value = _mm256_add_epi32(_mm256_cvtepu8_epi32(b0), prefix);
                    _mm256_storeu_si256(out_chunk, value);
                    o1 += 8;
                }
                narrow_at += o1;
            } else {
                for out_chunk in out_chunks {
                    let Some(b0) = load8(t, m.xlow1, narrow_at) else {
                        return usize::MAX;
                    };
                    let value = _mm256_add_epi32(_mm256_cvtepu8_epi32(b0), prefix);
                    _mm256_storeu_si256(out_chunk, value);
                    narrow_at += 8;
                }
            }
            m.narrow_at = narrow_at;
        } else if m.count3 == 0 {
            let flag_start = m.at / 8;
            let (out_chunks, _) = dst[written..written + chunk].as_chunks_mut::<8>();
            let mut narrow_at = m.narrow_at;
            let mut wide_at = m.wide_at;
            let flags_slice = &m.f1[flag_start..flag_start + steps];
            if let (Some(w_l1), Some(w_l2), Some(w_h2)) = (
                m.xlow1
                    .get(narrow_at..)
                    .and_then(|s| s.first_chunk::<MERGE_WIN_264>()),
                m.xlow2
                    .get(wide_at..)
                    .and_then(|s| s.first_chunk::<MERGE_WIN_264>()),
                m.xhigh2
                    .get(wide_at..)
                    .and_then(|s| s.first_chunk::<MERGE_WIN_264>()),
            ) {
                let mut o1 = 0usize;
                let mut o2 = 0usize;
                for (&flags, out_chunk) in flags_slice.iter().zip(out_chunks) {
                    let taken = flags.count_ones() as usize;
                    let mw = expand_mask(t, flags);
                    let mn = expand_mask(t, !flags);
                    let b0 = _mm_or_si128(
                        _mm_shuffle_epi8(
                            load8_win::<MERGE_WIN_264, MERGE_MASK_255>(t, w_l1, o1),
                            mn,
                        ),
                        _mm_shuffle_epi8(
                            load8_win::<MERGE_WIN_264, MERGE_MASK_255>(t, w_l2, o2),
                            mw,
                        ),
                    );
                    let b1 = _mm_shuffle_epi8(
                        load8_win::<MERGE_WIN_264, MERGE_MASK_255>(t, w_h2, o2),
                        mw,
                    );
                    let mut value = _mm256_cvtepu8_epi32(b0);
                    value =
                        _mm256_or_si256(value, _mm256_slli_epi32::<8>(_mm256_cvtepu8_epi32(b1)));
                    value = _mm256_add_epi32(value, prefix);
                    _mm256_storeu_si256(out_chunk, value);
                    o1 += 8 - taken;
                    o2 += taken;
                }
                narrow_at += o1;
                wide_at += o2;
            } else {
                for (&flags, out_chunk) in flags_slice.iter().zip(out_chunks) {
                    let taken = flags.count_ones() as usize;
                    let mw = expand_mask(t, flags);
                    let mn = expand_mask(t, !flags);
                    let (Some(l1), Some(l2), Some(h2)) = (
                        load8(t, m.xlow1, narrow_at),
                        load8(t, m.xlow2, wide_at),
                        load8(t, m.xhigh2, wide_at),
                    ) else {
                        return usize::MAX;
                    };
                    let b0 = _mm_or_si128(_mm_shuffle_epi8(l1, mn), _mm_shuffle_epi8(l2, mw));
                    let b1 = _mm_shuffle_epi8(h2, mw);
                    let mut value = _mm256_cvtepu8_epi32(b0);
                    value =
                        _mm256_or_si256(value, _mm256_slli_epi32::<8>(_mm256_cvtepu8_epi32(b1)));
                    value = _mm256_add_epi32(value, prefix);
                    _mm256_storeu_si256(out_chunk, value);
                    narrow_at += 8 - taken;
                    wide_at += taken;
                }
            }
            m.narrow_at = narrow_at;
            m.wide_at = wide_at;
        } else {
            let need_wide = chunk.min(m.wide_count - m.wide_at);
            if !ensure_wide_v3(t, m, wide_buf, need_wide) {
                return usize::MAX;
            }
            let flag_start = m.at / 8;
            let (out_chunks, _) = dst[written..written + chunk].as_chunks_mut::<8>();
            let mut narrow_at = m.narrow_at;
            let mut wide_at = m.wide_at;
            let mut wpos = m.wide_buf_pos;
            let wb0 = &*wide_buf[0];
            let wb1 = &*wide_buf[1];
            let wb2 = &*wide_buf[2];
            let flags_slice = &m.f1[flag_start..flag_start + steps];
            if let Some(w_l1) = m
                .xlow1
                .get(narrow_at..)
                .and_then(|s| s.first_chunk::<MERGE_WIN_264>())
            {
                let mut o1 = 0usize;
                for (&flags, out_chunk) in flags_slice.iter().zip(out_chunks) {
                    let taken = flags.count_ones() as usize;
                    let mw = expand_mask(t, flags);
                    let mn = expand_mask(t, !flags);
                    let b0 = _mm_or_si128(
                        _mm_shuffle_epi8(
                            load8_win::<MERGE_WIN_264, MERGE_MASK_255>(t, w_l1, o1),
                            mn,
                        ),
                        _mm_shuffle_epi8(load8_win::<WIDE_BUF_LEN, WIDE_MASK>(t, wb0, wpos), mw),
                    );
                    let b1 =
                        _mm_shuffle_epi8(load8_win::<WIDE_BUF_LEN, WIDE_MASK>(t, wb1, wpos), mw);
                    let b2 =
                        _mm_shuffle_epi8(load8_win::<WIDE_BUF_LEN, WIDE_MASK>(t, wb2, wpos), mw);
                    let mut value = _mm256_cvtepu8_epi32(b0);
                    value =
                        _mm256_or_si256(value, _mm256_slli_epi32::<8>(_mm256_cvtepu8_epi32(b1)));
                    value =
                        _mm256_or_si256(value, _mm256_slli_epi32::<16>(_mm256_cvtepu8_epi32(b2)));
                    value = _mm256_add_epi32(value, prefix);
                    _mm256_storeu_si256(out_chunk, value);
                    o1 += 8 - taken;
                    wide_at += taken;
                    wpos += taken;
                }
                narrow_at += o1;
            } else {
                for (&flags, out_chunk) in flags_slice.iter().zip(out_chunks) {
                    let taken = flags.count_ones() as usize;
                    let mw = expand_mask(t, flags);
                    let mn = expand_mask(t, !flags);
                    let Some(l1) = load8(t, m.xlow1, narrow_at) else {
                        return usize::MAX;
                    };
                    let b0 = _mm_or_si128(
                        _mm_shuffle_epi8(l1, mn),
                        _mm_shuffle_epi8(load8_win::<WIDE_BUF_LEN, WIDE_MASK>(t, wb0, wpos), mw),
                    );
                    let b1 =
                        _mm_shuffle_epi8(load8_win::<WIDE_BUF_LEN, WIDE_MASK>(t, wb1, wpos), mw);
                    let b2 =
                        _mm_shuffle_epi8(load8_win::<WIDE_BUF_LEN, WIDE_MASK>(t, wb2, wpos), mw);
                    let mut value = _mm256_cvtepu8_epi32(b0);
                    value =
                        _mm256_or_si256(value, _mm256_slli_epi32::<8>(_mm256_cvtepu8_epi32(b1)));
                    value =
                        _mm256_or_si256(value, _mm256_slli_epi32::<16>(_mm256_cvtepu8_epi32(b2)));
                    value = _mm256_add_epi32(value, prefix);
                    _mm256_storeu_si256(out_chunk, value);
                    narrow_at += 8 - taken;
                    wide_at += taken;
                    wpos += taken;
                }
            }
            m.narrow_at = narrow_at;
            m.wide_at = wide_at;
            m.wide_buf_pos = wpos;
        }
        m.at += chunk;
        written += chunk;
        vec_left -= chunk;
    }

    if vec_do < target {
        let tail_len = m.count - m.at;
        if m.count3 != 0 {
            let need_wide = tail_len.min(m.wide_count - m.wide_at);
            if !ensure_wide_v3(t, m, wide_buf, need_wide) {
                return usize::MAX;
            }
        }
        while m.at < m.count {
            let idx = m.at;
            let bit = (m.f1[idx / 8] >> (idx % 8)) & 1;
            let value = if bit == 0 {
                let Some(&v) = m.low1.get(m.narrow_at) else {
                    return usize::MAX;
                };
                m.narrow_at += 1;
                u32::from(v)
            } else if m.count3 == 0 {
                let (Some(&lo), Some(&hi)) = (m.low2.get(m.wide_at), m.high2.get(m.wide_at)) else {
                    return usize::MAX;
                };
                m.wide_at += 1;
                u32::from(lo) | (u32::from(hi) << 8)
            } else {
                let wpos = m.wide_buf_pos;
                if wpos >= m.wide_buf_len {
                    return usize::MAX;
                }
                let lo = u32::from(wide_buf[0][wpos]);
                let mid = u32::from(wide_buf[1][wpos]);
                let hi = u32::from(wide_buf[2][wpos]);
                m.wide_buf_pos = wpos + 1;
                m.wide_at += 1;
                lo | (mid << 8) | (hi << 16)
            };
            dst[written] = value + PREFIX as u32;
            m.at = idx + 1;
            written += 1;
        }
    }
    written
}

#[cfg(feature = "simd")]
#[attune(neon, import_intrinsics)]
fn ensure_wide_neon(
    t: NeonToken,
    m: &mut OffsetMergerV3<'_>,
    wide_buf: &mut [Box<[u8; WIDE_BUF_LEN]>; 3],
    need_wide: usize,
) -> bool {
    let avail = m.wide_buf_len - m.wide_buf_pos;
    if avail >= need_wide {
        return true;
    }
    let want_more = need_wide - avail;
    let rem_total = m.wide_count - m.wide_produced;
    if want_more > rem_total {
        return false;
    }
    let vec_avail = rem_total & !7;
    let vec_do = want_more.next_multiple_of(8).min(vec_avail);
    let need_space = vec_do.max(want_more);
    if m.wide_buf_len + need_space > WIDE_CAP {
        if avail != 0 {
            for plane in wide_buf.iter_mut() {
                plane.copy_within(m.wide_buf_pos..m.wide_buf_len, 0);
            }
        }
        m.wide_buf_pos = 0;
        m.wide_buf_len = avail;
        if m.wide_buf_len + need_space > WIDE_CAP {
            return false;
        }
    }
    let steps = vec_do / 8;
    if steps > 0 {
        let flag_start = m.wide_produced / 8;
        let mut out_pos = m.wide_buf_len;
        let mut two_at = m.two_at;
        let mut three_at = m.three_at;
        let (p0, rest) = wide_buf.split_at_mut(1);
        let (p1, p2) = rest.split_at_mut(1);
        let p0 = &mut *p0[0];
        let p1 = &mut *p1[0];
        let p2 = &mut *p2[0];
        let flags_slice = &m.f2[flag_start..flag_start + steps];
        if steps <= 32
            && let (Some(w_l2), Some(w_h2), Some(w_l3), Some(w_m3), Some(w_h3)) = (
                m.xlow2
                    .get(two_at..)
                    .and_then(|s| s.first_chunk::<MERGE_WIN_264>()),
                m.xhigh2
                    .get(two_at..)
                    .and_then(|s| s.first_chunk::<MERGE_WIN_264>()),
                m.xlow3
                    .get(three_at..)
                    .and_then(|s| s.first_chunk::<MERGE_WIN_264>()),
                m.xmid3
                    .get(three_at..)
                    .and_then(|s| s.first_chunk::<MERGE_WIN_264>()),
                m.xhigh3
                    .get(three_at..)
                    .and_then(|s| s.first_chunk::<MERGE_WIN_264>()),
            )
        {
            let mut o2 = 0usize;
            let mut o3 = 0usize;
            for &flags in flags_slice {
                let taken = flags.count_ones() as usize;
                let mw = expand_mask_neon(t, flags);
                let mn = expand_mask_neon(t, !flags);
                let b0 = vorr_u8(
                    vqtbl1_u8(
                        load8_win_neon::<MERGE_WIN_264, MERGE_MASK_255>(t, w_l2, o2),
                        mn,
                    ),
                    vqtbl1_u8(
                        load8_win_neon::<MERGE_WIN_264, MERGE_MASK_255>(t, w_l3, o3),
                        mw,
                    ),
                );
                let b1 = vorr_u8(
                    vqtbl1_u8(
                        load8_win_neon::<MERGE_WIN_264, MERGE_MASK_255>(t, w_h2, o2),
                        mn,
                    ),
                    vqtbl1_u8(
                        load8_win_neon::<MERGE_WIN_264, MERGE_MASK_255>(t, w_m3, o3),
                        mw,
                    ),
                );
                let b2 = vqtbl1_u8(
                    load8_win_neon::<MERGE_WIN_264, MERGE_MASK_255>(t, w_h3, o3),
                    mw,
                );
                store8_wide_neon(t, p0, out_pos, b0);
                store8_wide_neon(t, p1, out_pos, b1);
                store8_wide_neon(t, p2, out_pos, b2);
                o2 += 8 - taken;
                o3 += taken;
                out_pos += 8;
            }
            two_at += o2;
            three_at += o3;
        } else {
            for &flags in flags_slice {
                let taken = flags.count_ones() as usize;
                let mw = expand_mask_neon(t, flags);
                let mn = expand_mask_neon(t, !flags);
                let (Some(l2), Some(l3), Some(h2), Some(m3), Some(h3)) = (
                    load8_neon(t, m.xlow2, two_at),
                    load8_neon(t, m.xlow3, three_at),
                    load8_neon(t, m.xhigh2, two_at),
                    load8_neon(t, m.xmid3, three_at),
                    load8_neon(t, m.xhigh3, three_at),
                ) else {
                    return false;
                };
                let b0 = vorr_u8(vqtbl1_u8(l2, mn), vqtbl1_u8(l3, mw));
                let b1 = vorr_u8(vqtbl1_u8(h2, mn), vqtbl1_u8(m3, mw));
                let b2 = vqtbl1_u8(h3, mw);
                store8_wide_neon(t, p0, out_pos, b0);
                store8_wide_neon(t, p1, out_pos, b1);
                store8_wide_neon(t, p2, out_pos, b2);
                two_at += 8 - taken;
                three_at += taken;
                out_pos += 8;
            }
        }
        m.wide_produced += vec_do;
        m.wide_buf_len = out_pos;
        m.two_at = two_at;
        m.three_at = three_at;
    }

    if vec_do < want_more {
        while m.wide_produced < m.wide_count {
            let idx = m.wide_produced;
            let bit = (m.f2[idx / 8] >> (idx % 8)) & 1;
            let dst = m.wide_buf_len;
            if dst >= WIDE_BUF_LEN {
                return false;
            }
            if bit == 0 {
                let (Some(&lo), Some(&hi)) = (m.low2.get(m.two_at), m.high2.get(m.two_at)) else {
                    return false;
                };
                wide_buf[0][dst] = lo;
                wide_buf[1][dst] = hi;
                wide_buf[2][dst] = 0;
                m.two_at += 1;
            } else {
                let (Some(&lo), Some(&mid), Some(&hi)) = (
                    m.low3.get(m.three_at),
                    m.mid3.get(m.three_at),
                    m.high3.get(m.three_at),
                ) else {
                    return false;
                };
                wide_buf[0][dst] = lo;
                wide_buf[1][dst] = mid;
                wide_buf[2][dst] = hi;
                m.three_at += 1;
            }
            m.wide_buf_len = dst + 1;
            m.wide_produced = idx + 1;
        }
    }
    true
}

#[cfg(feature = "simd")]
#[attune(neon, import_intrinsics)]
fn advance_into_neon(
    t: NeonToken,
    m: &mut OffsetMergerV3<'_>,
    wide_buf: &mut [Box<[u8; WIDE_BUF_LEN]>; 3],
    dst: &mut [u32],
    min_produce: usize,
) -> usize {
    let rem = m.count - m.at;
    let target = min_produce.min(rem);
    if target == 0 {
        return 0;
    }
    let vec_avail = rem & !7;
    let vec_do = target.next_multiple_of(8).min(vec_avail);
    let total_write = if vec_do >= target { vec_do } else { rem };
    if dst.len() < total_write {
        return usize::MAX;
    }

    let mut written = 0;
    let prefix = vdupq_n_u32(PREFIX as u32);
    let mut vec_left = vec_do;
    while vec_left > 0 {
        let chunk = vec_left.min(WIDE_CHUNK_MAX);
        let steps = chunk / 8;
        if m.wide_count == 0 {
            let (out_chunks, _) = dst[written..written + chunk].as_chunks_mut::<8>();
            let mut narrow_at = m.narrow_at;
            if let Some(w_l1) = m
                .xlow1
                .get(narrow_at..)
                .and_then(|s| s.first_chunk::<MERGE_WIN_264>())
            {
                let mut o1 = 0usize;
                for out_chunk in out_chunks {
                    let b0 =
                        vget_low_u8(load8_win_neon::<MERGE_WIN_264, MERGE_MASK_255>(t, w_l1, o1));
                    store_offsets_1_neon(t, out_chunk, b0, prefix);
                    o1 += 8;
                }
                narrow_at += o1;
            } else {
                for out_chunk in out_chunks {
                    let Some(b0_q) = load8_neon(t, m.xlow1, narrow_at) else {
                        return usize::MAX;
                    };
                    store_offsets_1_neon(t, out_chunk, vget_low_u8(b0_q), prefix);
                    narrow_at += 8;
                }
            }
            m.narrow_at = narrow_at;
        } else if m.count3 == 0 {
            let flag_start = m.at / 8;
            let (out_chunks, _) = dst[written..written + chunk].as_chunks_mut::<8>();
            let mut narrow_at = m.narrow_at;
            let mut wide_at = m.wide_at;
            let flags_slice = &m.f1[flag_start..flag_start + steps];
            if let (Some(w_l1), Some(w_l2), Some(w_h2)) = (
                m.xlow1
                    .get(narrow_at..)
                    .and_then(|s| s.first_chunk::<MERGE_WIN_264>()),
                m.xlow2
                    .get(wide_at..)
                    .and_then(|s| s.first_chunk::<MERGE_WIN_264>()),
                m.xhigh2
                    .get(wide_at..)
                    .and_then(|s| s.first_chunk::<MERGE_WIN_264>()),
            ) {
                let mut o1 = 0usize;
                let mut o2 = 0usize;
                for (&flags, out_chunk) in flags_slice.iter().zip(out_chunks) {
                    let taken = flags.count_ones() as usize;
                    let mw = expand_mask_neon(t, flags);
                    let mn = expand_mask_neon(t, !flags);
                    let b0 = vorr_u8(
                        vqtbl1_u8(
                            load8_win_neon::<MERGE_WIN_264, MERGE_MASK_255>(t, w_l1, o1),
                            mn,
                        ),
                        vqtbl1_u8(
                            load8_win_neon::<MERGE_WIN_264, MERGE_MASK_255>(t, w_l2, o2),
                            mw,
                        ),
                    );
                    let b1 = vqtbl1_u8(
                        load8_win_neon::<MERGE_WIN_264, MERGE_MASK_255>(t, w_h2, o2),
                        mw,
                    );
                    store_offsets_2_neon(t, out_chunk, b0, b1, prefix);
                    o1 += 8 - taken;
                    o2 += taken;
                }
                narrow_at += o1;
                wide_at += o2;
            } else {
                for (&flags, out_chunk) in flags_slice.iter().zip(out_chunks) {
                    let taken = flags.count_ones() as usize;
                    let mw = expand_mask_neon(t, flags);
                    let mn = expand_mask_neon(t, !flags);
                    let (Some(l1), Some(l2), Some(h2)) = (
                        load8_neon(t, m.xlow1, narrow_at),
                        load8_neon(t, m.xlow2, wide_at),
                        load8_neon(t, m.xhigh2, wide_at),
                    ) else {
                        return usize::MAX;
                    };
                    let b0 = vorr_u8(vqtbl1_u8(l1, mn), vqtbl1_u8(l2, mw));
                    let b1 = vqtbl1_u8(h2, mw);
                    store_offsets_2_neon(t, out_chunk, b0, b1, prefix);
                    narrow_at += 8 - taken;
                    wide_at += taken;
                }
            }
            m.narrow_at = narrow_at;
            m.wide_at = wide_at;
        } else {
            let need_wide = chunk.min(m.wide_count - m.wide_at);
            if !ensure_wide_neon(t, m, wide_buf, need_wide) {
                return usize::MAX;
            }
            let flag_start = m.at / 8;
            let (out_chunks, _) = dst[written..written + chunk].as_chunks_mut::<8>();
            let mut narrow_at = m.narrow_at;
            let mut wide_at = m.wide_at;
            let mut wpos = m.wide_buf_pos;
            let wb0 = &*wide_buf[0];
            let wb1 = &*wide_buf[1];
            let wb2 = &*wide_buf[2];
            let flags_slice = &m.f1[flag_start..flag_start + steps];
            if let Some(w_l1) = m
                .xlow1
                .get(narrow_at..)
                .and_then(|s| s.first_chunk::<MERGE_WIN_264>())
            {
                let mut o1 = 0usize;
                for (&flags, out_chunk) in flags_slice.iter().zip(out_chunks) {
                    let taken = flags.count_ones() as usize;
                    let mw = expand_mask_neon(t, flags);
                    let mn = expand_mask_neon(t, !flags);
                    let b0 = vorr_u8(
                        vqtbl1_u8(
                            load8_win_neon::<MERGE_WIN_264, MERGE_MASK_255>(t, w_l1, o1),
                            mn,
                        ),
                        vqtbl1_u8(load8_win_neon::<WIDE_BUF_LEN, WIDE_MASK>(t, wb0, wpos), mw),
                    );
                    let b1 = vqtbl1_u8(load8_win_neon::<WIDE_BUF_LEN, WIDE_MASK>(t, wb1, wpos), mw);
                    let b2 = vqtbl1_u8(load8_win_neon::<WIDE_BUF_LEN, WIDE_MASK>(t, wb2, wpos), mw);
                    store_offsets_3_neon(t, out_chunk, b0, b1, b2, prefix);
                    o1 += 8 - taken;
                    wide_at += taken;
                    wpos += taken;
                }
                narrow_at += o1;
            } else {
                for (&flags, out_chunk) in flags_slice.iter().zip(out_chunks) {
                    let taken = flags.count_ones() as usize;
                    let mw = expand_mask_neon(t, flags);
                    let mn = expand_mask_neon(t, !flags);
                    let Some(l1) = load8_neon(t, m.xlow1, narrow_at) else {
                        return usize::MAX;
                    };
                    let b0 = vorr_u8(
                        vqtbl1_u8(l1, mn),
                        vqtbl1_u8(load8_win_neon::<WIDE_BUF_LEN, WIDE_MASK>(t, wb0, wpos), mw),
                    );
                    let b1 = vqtbl1_u8(load8_win_neon::<WIDE_BUF_LEN, WIDE_MASK>(t, wb1, wpos), mw);
                    let b2 = vqtbl1_u8(load8_win_neon::<WIDE_BUF_LEN, WIDE_MASK>(t, wb2, wpos), mw);
                    store_offsets_3_neon(t, out_chunk, b0, b1, b2, prefix);
                    narrow_at += 8 - taken;
                    wide_at += taken;
                    wpos += taken;
                }
            }
            m.narrow_at = narrow_at;
            m.wide_at = wide_at;
            m.wide_buf_pos = wpos;
        }
        m.at += chunk;
        written += chunk;
        vec_left -= chunk;
    }

    if vec_do < target {
        let tail_len = m.count - m.at;
        if m.count3 != 0 {
            let need_wide = tail_len.min(m.wide_count - m.wide_at);
            if !ensure_wide_neon(t, m, wide_buf, need_wide) {
                return usize::MAX;
            }
        }
        while m.at < m.count {
            let idx = m.at;
            let bit = (m.f1[idx / 8] >> (idx % 8)) & 1;
            let value = if bit == 0 {
                let Some(&v) = m.low1.get(m.narrow_at) else {
                    return usize::MAX;
                };
                m.narrow_at += 1;
                u32::from(v)
            } else if m.count3 == 0 {
                let (Some(&lo), Some(&hi)) = (m.low2.get(m.wide_at), m.high2.get(m.wide_at)) else {
                    return usize::MAX;
                };
                m.wide_at += 1;
                u32::from(lo) | (u32::from(hi) << 8)
            } else {
                let wpos = m.wide_buf_pos;
                if wpos >= m.wide_buf_len {
                    return usize::MAX;
                }
                let lo = u32::from(wide_buf[0][wpos]);
                let mid = u32::from(wide_buf[1][wpos]);
                let hi = u32::from(wide_buf[2][wpos]);
                m.wide_buf_pos = wpos + 1;
                m.wide_at += 1;
                lo | (mid << 8) | (hi << 16)
            };
            dst[written] = value + PREFIX as u32;
            m.at = idx + 1;
            written += 1;
        }
    }
    written
}

#[cfg(feature = "simd")]
#[attune(wasm128, import_intrinsics)]
fn ensure_wide_wasm(
    t: Wasm128Token,
    m: &mut OffsetMergerV3<'_>,
    wide_buf: &mut [Box<[u8; WIDE_BUF_LEN]>; 3],
    need_wide: usize,
) -> bool {
    let avail = m.wide_buf_len - m.wide_buf_pos;
    if avail >= need_wide {
        return true;
    }
    let want_more = need_wide - avail;
    let rem_total = m.wide_count - m.wide_produced;
    if want_more > rem_total {
        return false;
    }
    let vec_avail = rem_total & !7;
    let vec_do = want_more.next_multiple_of(8).min(vec_avail);
    let need_space = vec_do.max(want_more);
    if m.wide_buf_len + need_space > WIDE_CAP {
        if avail != 0 {
            for plane in wide_buf.iter_mut() {
                plane.copy_within(m.wide_buf_pos..m.wide_buf_len, 0);
            }
        }
        m.wide_buf_pos = 0;
        m.wide_buf_len = avail;
        if m.wide_buf_len + need_space > WIDE_CAP {
            return false;
        }
    }
    let steps = vec_do / 8;
    if steps > 0 {
        let flag_start = m.wide_produced / 8;
        let mut out_pos = m.wide_buf_len;
        let mut two_at = m.two_at;
        let mut three_at = m.three_at;
        let (p0, rest) = wide_buf.split_at_mut(1);
        let (p1, p2) = rest.split_at_mut(1);
        let p0 = &mut *p0[0];
        let p1 = &mut *p1[0];
        let p2 = &mut *p2[0];
        let flags_slice = &m.f2[flag_start..flag_start + steps];
        if steps <= 32
            && let (Some(w_l2), Some(w_h2), Some(w_l3), Some(w_m3), Some(w_h3)) = (
                m.xlow2
                    .get(two_at..)
                    .and_then(|s| s.first_chunk::<MERGE_WIN_264>()),
                m.xhigh2
                    .get(two_at..)
                    .and_then(|s| s.first_chunk::<MERGE_WIN_264>()),
                m.xlow3
                    .get(three_at..)
                    .and_then(|s| s.first_chunk::<MERGE_WIN_264>()),
                m.xmid3
                    .get(three_at..)
                    .and_then(|s| s.first_chunk::<MERGE_WIN_264>()),
                m.xhigh3
                    .get(three_at..)
                    .and_then(|s| s.first_chunk::<MERGE_WIN_264>()),
            )
        {
            let mut o2 = 0usize;
            let mut o3 = 0usize;
            for &flags in flags_slice {
                let taken = flags.count_ones() as usize;
                let mw = expand_mask_wasm(t, flags);
                let mn = expand_mask_wasm(t, !flags);
                let b0 = v128_or(
                    u8x16_swizzle(
                        load8_win_wasm::<MERGE_WIN_264, MERGE_MASK_255>(t, w_l2, o2),
                        mn,
                    ),
                    u8x16_swizzle(
                        load8_win_wasm::<MERGE_WIN_264, MERGE_MASK_255>(t, w_l3, o3),
                        mw,
                    ),
                );
                let b1 = v128_or(
                    u8x16_swizzle(
                        load8_win_wasm::<MERGE_WIN_264, MERGE_MASK_255>(t, w_h2, o2),
                        mn,
                    ),
                    u8x16_swizzle(
                        load8_win_wasm::<MERGE_WIN_264, MERGE_MASK_255>(t, w_m3, o3),
                        mw,
                    ),
                );
                let b2 = u8x16_swizzle(
                    load8_win_wasm::<MERGE_WIN_264, MERGE_MASK_255>(t, w_h3, o3),
                    mw,
                );
                store8_wide_wasm(t, p0, out_pos, b0);
                store8_wide_wasm(t, p1, out_pos, b1);
                store8_wide_wasm(t, p2, out_pos, b2);
                o2 += 8 - taken;
                o3 += taken;
                out_pos += 8;
            }
            two_at += o2;
            three_at += o3;
        } else {
            for &flags in flags_slice {
                let taken = flags.count_ones() as usize;
                let mw = expand_mask_wasm(t, flags);
                let mn = expand_mask_wasm(t, !flags);
                let (Some(l2), Some(l3), Some(h2), Some(m3), Some(h3)) = (
                    load8_wasm(t, m.xlow2, two_at),
                    load8_wasm(t, m.xlow3, three_at),
                    load8_wasm(t, m.xhigh2, two_at),
                    load8_wasm(t, m.xmid3, three_at),
                    load8_wasm(t, m.xhigh3, three_at),
                ) else {
                    return false;
                };
                let b0 = v128_or(u8x16_swizzle(l2, mn), u8x16_swizzle(l3, mw));
                let b1 = v128_or(u8x16_swizzle(h2, mn), u8x16_swizzle(m3, mw));
                let b2 = u8x16_swizzle(h3, mw);
                store8_wide_wasm(t, p0, out_pos, b0);
                store8_wide_wasm(t, p1, out_pos, b1);
                store8_wide_wasm(t, p2, out_pos, b2);
                two_at += 8 - taken;
                three_at += taken;
                out_pos += 8;
            }
        }
        m.wide_produced += vec_do;
        m.wide_buf_len = out_pos;
        m.two_at = two_at;
        m.three_at = three_at;
    }

    if vec_do < want_more {
        while m.wide_produced < m.wide_count {
            let idx = m.wide_produced;
            let bit = (m.f2[idx / 8] >> (idx % 8)) & 1;
            let dst = m.wide_buf_len;
            if dst >= WIDE_BUF_LEN {
                return false;
            }
            if bit == 0 {
                let (Some(&lo), Some(&hi)) = (m.low2.get(m.two_at), m.high2.get(m.two_at)) else {
                    return false;
                };
                wide_buf[0][dst] = lo;
                wide_buf[1][dst] = hi;
                wide_buf[2][dst] = 0;
                m.two_at += 1;
            } else {
                let (Some(&lo), Some(&mid), Some(&hi)) = (
                    m.low3.get(m.three_at),
                    m.mid3.get(m.three_at),
                    m.high3.get(m.three_at),
                ) else {
                    return false;
                };
                wide_buf[0][dst] = lo;
                wide_buf[1][dst] = mid;
                wide_buf[2][dst] = hi;
                m.three_at += 1;
            }
            m.wide_buf_len = dst + 1;
            m.wide_produced = idx + 1;
        }
    }
    true
}

#[cfg(feature = "simd")]
#[attune(wasm128, import_intrinsics)]
fn advance_into_wasm(
    t: Wasm128Token,
    m: &mut OffsetMergerV3<'_>,
    wide_buf: &mut [Box<[u8; WIDE_BUF_LEN]>; 3],
    dst: &mut [u32],
    min_produce: usize,
) -> usize {
    let rem = m.count - m.at;
    let target = min_produce.min(rem);
    if target == 0 {
        return 0;
    }
    let vec_avail = rem & !7;
    let vec_do = target.next_multiple_of(8).min(vec_avail);
    let total_write = if vec_do >= target { vec_do } else { rem };
    if dst.len() < total_write {
        return usize::MAX;
    }

    let mut written = 0;
    let prefix = u32x4_splat(PREFIX as u32);
    let mut vec_left = vec_do;
    while vec_left > 0 {
        let chunk = vec_left.min(WIDE_CHUNK_MAX);
        let steps = chunk / 8;
        if m.wide_count == 0 {
            let (out_chunks, _) = dst[written..written + chunk].as_chunks_mut::<8>();
            let mut narrow_at = m.narrow_at;
            if let Some(w_l1) = m
                .xlow1
                .get(narrow_at..)
                .and_then(|s| s.first_chunk::<MERGE_WIN_264>())
            {
                let mut o1 = 0usize;
                for out_chunk in out_chunks {
                    let b0 = load8_win_wasm::<MERGE_WIN_264, MERGE_MASK_255>(t, w_l1, o1);
                    store_offsets_1_wasm(t, out_chunk, b0, prefix);
                    o1 += 8;
                }
                narrow_at += o1;
            } else {
                for out_chunk in out_chunks {
                    let Some(b0) = load8_wasm(t, m.xlow1, narrow_at) else {
                        return usize::MAX;
                    };
                    store_offsets_1_wasm(t, out_chunk, b0, prefix);
                    narrow_at += 8;
                }
            }
            m.narrow_at = narrow_at;
        } else if m.count3 == 0 {
            let flag_start = m.at / 8;
            let (out_chunks, _) = dst[written..written + chunk].as_chunks_mut::<8>();
            let mut narrow_at = m.narrow_at;
            let mut wide_at = m.wide_at;
            let flags_slice = &m.f1[flag_start..flag_start + steps];
            if let (Some(w_l1), Some(w_l2), Some(w_h2)) = (
                m.xlow1
                    .get(narrow_at..)
                    .and_then(|s| s.first_chunk::<MERGE_WIN_264>()),
                m.xlow2
                    .get(wide_at..)
                    .and_then(|s| s.first_chunk::<MERGE_WIN_264>()),
                m.xhigh2
                    .get(wide_at..)
                    .and_then(|s| s.first_chunk::<MERGE_WIN_264>()),
            ) {
                let mut o1 = 0usize;
                let mut o2 = 0usize;
                for (&flags, out_chunk) in flags_slice.iter().zip(out_chunks) {
                    let taken = flags.count_ones() as usize;
                    let mw = expand_mask_wasm(t, flags);
                    let mn = expand_mask_wasm(t, !flags);
                    let b0 = v128_or(
                        u8x16_swizzle(
                            load8_win_wasm::<MERGE_WIN_264, MERGE_MASK_255>(t, w_l1, o1),
                            mn,
                        ),
                        u8x16_swizzle(
                            load8_win_wasm::<MERGE_WIN_264, MERGE_MASK_255>(t, w_l2, o2),
                            mw,
                        ),
                    );
                    let b1 = u8x16_swizzle(
                        load8_win_wasm::<MERGE_WIN_264, MERGE_MASK_255>(t, w_h2, o2),
                        mw,
                    );
                    store_offsets_2_wasm(t, out_chunk, b0, b1, prefix);
                    o1 += 8 - taken;
                    o2 += taken;
                }
                narrow_at += o1;
                wide_at += o2;
            } else {
                for (&flags, out_chunk) in flags_slice.iter().zip(out_chunks) {
                    let taken = flags.count_ones() as usize;
                    let mw = expand_mask_wasm(t, flags);
                    let mn = expand_mask_wasm(t, !flags);
                    let (Some(l1), Some(l2), Some(h2)) = (
                        load8_wasm(t, m.xlow1, narrow_at),
                        load8_wasm(t, m.xlow2, wide_at),
                        load8_wasm(t, m.xhigh2, wide_at),
                    ) else {
                        return usize::MAX;
                    };
                    let b0 = v128_or(u8x16_swizzle(l1, mn), u8x16_swizzle(l2, mw));
                    let b1 = u8x16_swizzle(h2, mw);
                    store_offsets_2_wasm(t, out_chunk, b0, b1, prefix);
                    narrow_at += 8 - taken;
                    wide_at += taken;
                }
            }
            m.narrow_at = narrow_at;
            m.wide_at = wide_at;
        } else {
            let need_wide = chunk.min(m.wide_count - m.wide_at);
            if !ensure_wide_wasm(t, m, wide_buf, need_wide) {
                return usize::MAX;
            }
            let flag_start = m.at / 8;
            let (out_chunks, _) = dst[written..written + chunk].as_chunks_mut::<8>();
            let mut narrow_at = m.narrow_at;
            let mut wide_at = m.wide_at;
            let mut wpos = m.wide_buf_pos;
            let wb0 = &*wide_buf[0];
            let wb1 = &*wide_buf[1];
            let wb2 = &*wide_buf[2];
            let flags_slice = &m.f1[flag_start..flag_start + steps];
            if let Some(w_l1) = m
                .xlow1
                .get(narrow_at..)
                .and_then(|s| s.first_chunk::<MERGE_WIN_264>())
            {
                let mut o1 = 0usize;
                for (&flags, out_chunk) in flags_slice.iter().zip(out_chunks) {
                    let taken = flags.count_ones() as usize;
                    let mw = expand_mask_wasm(t, flags);
                    let mn = expand_mask_wasm(t, !flags);
                    let b0 = v128_or(
                        u8x16_swizzle(
                            load8_win_wasm::<MERGE_WIN_264, MERGE_MASK_255>(t, w_l1, o1),
                            mn,
                        ),
                        u8x16_swizzle(load8_win_wasm::<WIDE_BUF_LEN, WIDE_MASK>(t, wb0, wpos), mw),
                    );
                    let b1 =
                        u8x16_swizzle(load8_win_wasm::<WIDE_BUF_LEN, WIDE_MASK>(t, wb1, wpos), mw);
                    let b2 =
                        u8x16_swizzle(load8_win_wasm::<WIDE_BUF_LEN, WIDE_MASK>(t, wb2, wpos), mw);
                    store_offsets_3_wasm(t, out_chunk, b0, b1, b2, prefix);
                    o1 += 8 - taken;
                    wide_at += taken;
                    wpos += taken;
                }
                narrow_at += o1;
            } else {
                for (&flags, out_chunk) in flags_slice.iter().zip(out_chunks) {
                    let taken = flags.count_ones() as usize;
                    let mw = expand_mask_wasm(t, flags);
                    let mn = expand_mask_wasm(t, !flags);
                    let Some(l1) = load8_wasm(t, m.xlow1, narrow_at) else {
                        return usize::MAX;
                    };
                    let b0 = v128_or(
                        u8x16_swizzle(l1, mn),
                        u8x16_swizzle(load8_win_wasm::<WIDE_BUF_LEN, WIDE_MASK>(t, wb0, wpos), mw),
                    );
                    let b1 =
                        u8x16_swizzle(load8_win_wasm::<WIDE_BUF_LEN, WIDE_MASK>(t, wb1, wpos), mw);
                    let b2 =
                        u8x16_swizzle(load8_win_wasm::<WIDE_BUF_LEN, WIDE_MASK>(t, wb2, wpos), mw);
                    store_offsets_3_wasm(t, out_chunk, b0, b1, b2, prefix);
                    narrow_at += 8 - taken;
                    wide_at += taken;
                    wpos += taken;
                }
            }
            m.narrow_at = narrow_at;
            m.wide_at = wide_at;
            m.wide_buf_pos = wpos;
        }
        m.at += chunk;
        written += chunk;
        vec_left -= chunk;
    }

    if vec_do < target {
        let tail_len = m.count - m.at;
        if m.count3 != 0 {
            let need_wide = tail_len.min(m.wide_count - m.wide_at);
            if !ensure_wide_wasm(t, m, wide_buf, need_wide) {
                return usize::MAX;
            }
        }
        while m.at < m.count {
            let idx = m.at;
            let bit = (m.f1[idx / 8] >> (idx % 8)) & 1;
            let value = if bit == 0 {
                let Some(&v) = m.low1.get(m.narrow_at) else {
                    return usize::MAX;
                };
                m.narrow_at += 1;
                u32::from(v)
            } else if m.count3 == 0 {
                let (Some(&lo), Some(&hi)) = (m.low2.get(m.wide_at), m.high2.get(m.wide_at)) else {
                    return usize::MAX;
                };
                m.wide_at += 1;
                u32::from(lo) | (u32::from(hi) << 8)
            } else {
                let wpos = m.wide_buf_pos;
                if wpos >= m.wide_buf_len {
                    return usize::MAX;
                }
                let lo = u32::from(wide_buf[0][wpos]);
                let mid = u32::from(wide_buf[1][wpos]);
                let hi = u32::from(wide_buf[2][wpos]);
                m.wide_buf_pos = wpos + 1;
                m.wide_at += 1;
                lo | (mid << 8) | (hi << 16)
            };
            dst[written] = value + PREFIX as u32;
            m.at = idx + 1;
            written += 1;
        }
    }
    written
}

// Scalar oracle for unit tests comparing stepped mergers against two-pass merge.
#[cfg(test)]
fn merge_offsets_scalar(
    [low1, low2, high2, low3, mid3, high3, f1, f2]: [&[u8]; 8],
    offsets: &mut [u32],
    stop: &impl Stop,
) -> Result<(), DecompressionError> {
    let count1 = low1.len();
    let count2 = low2.len();
    let count3 = low3.len();
    let wide_count = count2 + count3;
    let count = count1 + wide_count;
    if offsets.len() <= count {
        return Err(BAD);
    }
    offsets[count] = 0;
    let wide_at = count1;
    let three_at = wide_at + count2;

    for i in 0..count3 {
        if i % 4096 == 0 {
            stop.check()?;
        }
        offsets[three_at + i] = u32::from_le_bytes([low3[i], mid3[i], high3[i], 0]);
    }

    let mut taken = 0;
    for_each_flag(f2, wide_count, stop, |i, bit| {
        let narrow_at = i - taken;
        let narrow = byte_or_zero(low2, narrow_at) | byte_or_zero(high2, narrow_at) << 8;
        let selected = offsets[three_at + taken];
        let mask = 0_u32.wrapping_sub(bit);
        offsets[wide_at + i] = narrow ^ ((narrow ^ selected) & mask);
        taken += bit as usize;
    })?;

    taken = 0;
    for_each_flag(f1, count, stop, |i, bit| {
        let narrow = byte_or_zero(low1, i - taken);
        let selected = offsets[wide_at + taken];
        let mask = 0_u32.wrapping_sub(bit);
        let value = narrow ^ ((narrow ^ selected) & mask);
        offsets[i] = value + PREFIX as u32;
        taken += bit as usize;
    })?;
    Ok(())
}

#[cfg(all(test, feature = "simd"))]
#[attune(wrap, import_intrinsics)]
fn merge_offsets_via_stepped_v3(
    t: X64V3Token,
    planes: OffsetPlanes<'_>,
    offsets: &mut [u32],
    step: usize,
) -> Result<(), DecompressionError> {
    let mut merger = OffsetMergerV3::new(planes)?;
    let mut ws = Workspace::try_new()?;
    let count = merger.total();
    if offsets.len() <= count {
        return Err(BAD);
    }
    offsets[count] = 0;
    let mut pos = 0;
    while !merger.is_done() {
        let n = advance_into_v3(
            t,
            &mut merger,
            &mut ws.wide_buf,
            &mut offsets[pos..count],
            step,
        );
        if n == usize::MAX {
            return Err(BAD);
        }
        assert!(n > 0);
        pos += n;
    }
    assert_eq!(pos, count);
    Ok(())
}

#[cfg(all(test, feature = "simd"))]
#[attune(wrap, import_intrinsics)]
fn merge_offsets_via_stepped_neon(
    t: NeonToken,
    planes: OffsetPlanes<'_>,
    offsets: &mut [u32],
    step: usize,
) -> Result<(), DecompressionError> {
    let mut merger = OffsetMergerV3::new(planes)?;
    let mut ws = Workspace::try_new()?;
    let count = merger.total();
    if offsets.len() <= count {
        return Err(BAD);
    }
    offsets[count] = 0;
    let mut pos = 0;
    while !merger.is_done() {
        let n = advance_into_neon(
            t,
            &mut merger,
            &mut ws.wide_buf,
            &mut offsets[pos..count],
            step,
        );
        if n == usize::MAX {
            return Err(BAD);
        }
        assert!(n > 0);
        pos += n;
    }
    assert_eq!(pos, count);
    Ok(())
}

#[cfg(test)]
fn merge_offsets(
    exact: [&[u8]; 8],
    extended: [&[u8]; 6],
    offsets: &mut [u32],
) -> Result<(), DecompressionError> {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "simd"))]
    if let Some(t) = X64V3Token::summon() {
        let planes = OffsetPlanes { exact, extended };
        return merge_offsets_via_stepped_v3(t, planes, offsets, 64);
    }
    #[cfg(all(target_arch = "aarch64", feature = "simd"))]
    if let Some(t) = NeonToken::summon() {
        let planes = OffsetPlanes { exact, extended };
        return merge_offsets_via_stepped_neon(t, planes, offsets, 64);
    }
    let _ = extended;
    let mut merger = OffsetMergerScalar::new(exact)?;
    let count = merger.total();
    if offsets.len() <= count {
        return Err(BAD);
    }
    offsets[count] = 0;
    let mut pos = 0;
    while !merger.is_done() {
        let n = merger.advance_into(&mut offsets[pos..count], 64)?;
        pos += n;
    }
    Ok(())
}

#[cfg(feature = "avx512")]
#[attune(wrap, cfg(avx512), import_intrinsics)]
fn count_new_commands_v4(
    _t: X64V4Token,
    commands: &[u8],
    stop: &impl Stop,
) -> Result<usize, DecompressionError> {
    let threshold = _mm512_set1_epi8(codebook::FIRST_NEW as i8);
    let mut count = 0usize;
    for chunk in commands.chunks(4096) {
        stop.check()?;
        let (vecs, tail) = chunk.as_chunks::<64>();
        for bytes in vecs {
            let mask = _mm512_cmpge_epu8_mask(_mm512_loadu_si512(bytes), threshold);
            count += mask.count_ones() as usize;
        }
        count += tail
            .iter()
            .filter(|&&code| code >= codebook::FIRST_NEW)
            .count();
    }
    Ok(count)
}

// Count kind-N command bytes. Each 4 KiB chunk contains at most 128 vectors,
// so subtracting comparison masks in a byte accumulator cannot overflow.
#[cfg(feature = "simd")]
#[attune(wrap, import_intrinsics)]
fn count_new_commands_v3(
    _t: X64V3Token,
    commands: &[u8],
    stop: &impl Stop,
) -> Result<usize, DecompressionError> {
    let sign = _mm256_set1_epi8(-128);
    let threshold = _mm256_set1_epi8((codebook::FIRST_NEW - 128) as i8 - 1);
    let mut count = 0;
    for chunk in commands.chunks(4096) {
        stop.check()?;
        let mut acc = _mm256_setzero_si256();
        let (vecs, tail) = chunk.as_chunks::<32>();
        for bytes in vecs {
            let biased = _mm256_xor_si256(_mm256_loadu_si256(bytes), sign);
            acc = _mm256_sub_epi8(acc, _mm256_cmpgt_epi8(biased, threshold));
        }
        let mut bytes = [0_u8; 32];
        _mm256_storeu_si256(&mut bytes, acc);
        count += bytes.iter().map(|&v| usize::from(v)).sum::<usize>();
        count += tail
            .iter()
            .filter(|&&code| code >= codebook::FIRST_NEW)
            .count();
    }
    Ok(count)
}

// Count kind-N command bytes on AArch64 NEON. Each 4080-byte chunk contains
// at most 255 16-byte vectors, so subtracting 0xFF comparison masks in a byte
// accumulator cannot overflow.
#[cfg(feature = "simd")]
#[attune(wrap, import_intrinsics)]
fn count_new_commands_neon(
    _t: NeonToken,
    commands: &[u8],
    stop: &impl Stop,
) -> Result<usize, DecompressionError> {
    let threshold = vdupq_n_u8(codebook::FIRST_NEW);
    let mut count = 0usize;
    for chunk in commands.chunks(4080) {
        stop.check()?;
        let mut acc = vdupq_n_u8(0);
        let (vecs, tail) = chunk.as_chunks::<16>();
        for bytes in vecs {
            let mask = vcgeq_u8(vld1q_u8(bytes), threshold);
            acc = vsubq_u8(acc, mask);
        }
        count += usize::from(vaddlvq_u8(acc));
        count += tail
            .iter()
            .filter(|&&code| code >= codebook::FIRST_NEW)
            .count();
    }
    Ok(count)
}

#[cfg(feature = "simd")]
#[attune(wrap, import_intrinsics)]
fn count_new_commands_wasm(
    _t: Wasm128Token,
    commands: &[u8],
    stop: &impl Stop,
) -> Result<usize, DecompressionError> {
    let threshold = u8x16_splat(codebook::FIRST_NEW);
    let mut count = 0usize;
    for chunk in commands.chunks(4080) {
        stop.check()?;
        let mut acc = u8x16_splat(0);
        let (vecs, tail) = chunk.as_chunks::<16>();
        for bytes in vecs {
            let mask = u8x16_ge(v128_load(bytes), threshold);
            acc = i8x16_sub(acc, mask);
        }
        let s32 = u32x4_extadd_pairwise_u16x8(u16x8_extadd_pairwise_u8x16(acc));
        count += (u32x4_extract_lane::<0>(s32)
            + u32x4_extract_lane::<1>(s32)
            + u32x4_extract_lane::<2>(s32)
            + u32x4_extract_lane::<3>(s32)) as usize;
        count += tail
            .iter()
            .filter(|&&code| code >= codebook::FIRST_NEW)
            .count();
    }
    Ok(count)
}

fn count_new_commands_scalar(
    commands: &[u8],
    stop: &impl Stop,
) -> Result<usize, DecompressionError> {
    let mut count = 0;
    for chunk in commands.chunks(4096) {
        stop.check()?;
        count += chunk
            .iter()
            .filter(|&&code| code >= codebook::FIRST_NEW)
            .count();
    }
    Ok(count)
}

pub(crate) fn count_new_commands(
    commands: &[u8],
    stop: &impl Stop,
) -> Result<usize, DecompressionError> {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
    if let Some(t) = X64V4Token::summon() {
        return count_new_commands_v4(t, commands, stop);
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "simd"))]
    if let Some(t) = X64V3Token::summon() {
        return count_new_commands_v3(t, commands, stop);
    }
    #[cfg(all(target_arch = "aarch64", feature = "simd"))]
    if let Some(t) = NeonToken::summon() {
        return count_new_commands_neon(t, commands, stop);
    }
    #[cfg(all(target_arch = "wasm32", feature = "simd"))]
    if let Some(t) = Wasm128Token::summon() {
        return count_new_commands_wasm(t, commands, stop);
    }
    count_new_commands_scalar(commands, stop)
}

const MAX_DISTANCE: usize = PREFIX + 0xFF_FF_FF;
const MAX_COMMAND_WINDOW: usize = MAX_DISTANCE + (SUFFIX - 15);

#[cfg(feature = "simd")]
#[attune(v3, import_intrinsics)]
fn copy32_witnessed(_t: X64V3Token, out: &mut [u8], match_at: usize, source: usize) -> bool {
    if out.len() < 32 || match_at > out.len() - 32 || match_at < 32 || source > match_at - 32 {
        return false;
    }
    let (history, tail) = out.split_at_mut(match_at);
    let Some(src) = history.get(source..).and_then(|s| s.first_chunk::<32>()) else {
        return false;
    };
    let Some(dst) = tail.first_chunk_mut::<32>() else {
        return false;
    };
    let copy = _mm256_loadu_si256(src);
    _mm256_storeu_si256(dst, copy);
    true
}

#[cfg(feature = "simd")]
#[attune(neon, import_intrinsics)]
fn copy32_witnessed_neon(_t: NeonToken, out: &mut [u8], match_at: usize, source: usize) -> bool {
    if out.len() < 32 || match_at > out.len() - 32 || match_at < 32 || source > match_at - 32 {
        return false;
    }
    let (history, tail) = out.split_at_mut(match_at);
    let Some(src) = history.get(source..).and_then(|s| s.first_chunk::<32>()) else {
        return false;
    };
    let Some(dst) = tail.first_chunk_mut::<32>() else {
        return false;
    };
    let [s0, s1] = bytemuck::cast_ref::<[u8; 32], [[u8; 16]; 2]>(src);
    let (c0, c1) = (vld1q_u8(s0), vld1q_u8(s1));
    let [d0, d1] = bytemuck::cast_mut::<[u8; 32], [[u8; 16]; 2]>(dst);
    vst1q_u8(d0, c0);
    vst1q_u8(d1, c1);
    true
}

#[cfg(all(
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64",
        target_arch = "wasm32"
    ),
    feature = "simd"
))]
#[cold]
#[inline(never)]
fn slow_literal(literals: &[u8], lit_len: usize) -> Result<(&[u8], &[u8]), DecompressionError> {
    literals.split_at_checked(lit_len).ok_or(BAD)
}

const INTERLEAVE_BATCH: usize = 512;
const OFF_CAP: usize = 1040;
const OFF_BUF_LEN: usize = OFF_CAP + 16;

#[cfg(all(
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64",
        target_arch = "wasm32"
    ),
    feature = "simd"
))]
const CMD_QUAD: usize = 4;
#[cfg(all(
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64",
        target_arch = "wasm32"
    ),
    feature = "simd"
))]
const CMD_WIN: usize = 128;
#[cfg(all(
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64",
        target_arch = "wasm32"
    ),
    feature = "simd"
))]
const CMD_OFF_WIN: usize = CMD_WIN; // 128 (off_idx <= 124 => max index 127 < 128)
#[cfg(all(
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64",
        target_arch = "wasm32"
    ),
    feature = "simd"
))]
const CMD_LIT_MAX_START: usize = (CMD_WIN - CMD_QUAD) * 15; // 1860 (never trips during 128 cmds)
#[cfg(all(
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64",
        target_arch = "wasm32"
    ),
    feature = "simd"
))]
const CMD_LIT_WIN: usize = CMD_WIN * 15 + 16; // 1936 (1860 + 4*15 + 16 = 1936)
#[cfg(all(
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64",
        target_arch = "wasm32"
    ),
    feature = "simd"
))]
const CMD_QUAD_OUT_GUARD: usize = CMD_QUAD * 63 + 32; // 284 (matches `& 63` mask bound)
#[cfg(all(
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64",
        target_arch = "wasm32"
    ),
    feature = "simd"
))]
const CMD_END_MARGIN: usize = (CMD_QUAD - 1) * 47 + 1; // 142 (ensures cmd 3 starts < end)
#[cfg(all(
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64",
        target_arch = "wasm32"
    ),
    feature = "simd"
))]
const CMD_OUT_32K: usize = 1 << 15;
#[cfg(all(
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64",
        target_arch = "wasm32"
    ),
    feature = "simd"
))]
const CMD_OUT_64K: usize = 1 << 16;
#[cfg(all(
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64",
        target_arch = "wasm32"
    ),
    feature = "simd"
))]
const CMD_OUT_256K: usize = 1 << 18;
#[cfg(all(
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64",
        target_arch = "wasm32"
    ),
    feature = "simd"
))]
const CMD_OUT_1M: usize = 1 << 20;

#[cfg(feature = "simd")]
#[attune(v3, import_intrinsics)]
#[cold]
fn load_hist32_cold(_t: X64V3Token, hist: &[u8], back: usize) -> Option<__m256i> {
    if back < 32 {
        return None;
    }
    let h_at = hist.len().checked_sub(back)?;
    let hc = hist.get(h_at..)?.first_chunk::<32>()?;
    Some(_mm256_loadu_si256(hc))
}

#[cfg(feature = "simd")]
#[attune(v3, import_intrinsics)]
#[cold]
fn load_hist16_cold(_t: X64V3Token, hist: &[u8], back: usize) -> Option<__m128i> {
    if back < 16 {
        return None;
    }
    let h_at = hist.len().checked_sub(back)?;
    let hc = hist.get(h_at..)?.first_chunk::<16>()?;
    Some(_mm_loadu_si128(hc))
}

#[cfg(feature = "simd")]
#[attune(neon, import_intrinsics)]
#[cold]
fn load_hist32_cold_neon(
    _t: NeonToken,
    hist: &[u8],
    back: usize,
) -> Option<(uint8x16_t, uint8x16_t)> {
    if back < 32 {
        return None;
    }
    let h_at = hist.len().checked_sub(back)?;
    let hc = hist.get(h_at..)?.first_chunk::<32>()?;
    let [lo, hi] = bytemuck::cast_ref::<[u8; 32], [[u8; 16]; 2]>(hc);
    Some((vld1q_u8(lo), vld1q_u8(hi)))
}

#[cfg(feature = "simd")]
#[attune(neon, import_intrinsics)]
#[cold]
fn load_hist16_cold_neon(_t: NeonToken, hist: &[u8], back: usize) -> Option<uint8x16_t> {
    if back < 16 {
        return None;
    }
    let h_at = hist.len().checked_sub(back)?;
    let hc = hist.get(h_at..)?.first_chunk::<16>()?;
    Some(vld1q_u8(hc))
}

#[cfg(feature = "simd")]
#[attune(neon, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn step_cmd_win_neon<const SUB: bool, const OUT_W: usize, const K: usize>(
    t: NeonToken,
    pack16: &[u16; 256],
    cmd: &[u8; CMD_WIN],
    offs: &[u32; CMD_OFF_WIN],
    lit_buf: &[u8; CMD_LIT_WIN],
    hist: &[u8],
    win: &mut [u8; OUT_W],
    cmd_base: usize,
    off_idx: &mut usize,
    lit_at: &mut usize,
    at: &mut usize,
    distance: &mut usize,
) -> bool {
    let Some(&code) = cmd.get(cmd_base + K) else {
        return false;
    };
    let pair = pack16[usize::from(code)];
    let lit_len = usize::from(pair as u8) & 15;
    let total = usize::from(pair >> 8) & 63;
    let base = *at;
    let Some(lit_chunk) = lit_buf.get(*lit_at..).and_then(|s| s.first_chunk::<16>()) else {
        return false;
    };
    let literal = vld1q_u8(lit_chunk);
    if SUB {
        let pred = if let Some(pred_at) = base.checked_sub(*distance) {
            let Some(pred_chunk) = win.get(pred_at..).and_then(|s| s.first_chunk::<16>()) else {
                return false;
            };
            vld1q_u8(pred_chunk)
        } else {
            let Some(p) = load_hist16_cold_neon(t, hist, *distance - base) else {
                return false;
            };
            p
        };
        let sum = vaddq_u8(pred, literal);
        let Some(dst16) = win.get_mut(base..).and_then(|s| s.first_chunk_mut::<16>()) else {
            return false;
        };
        vst1q_u8(dst16, sum);
    } else {
        let Some(dst16) = win.get_mut(base..).and_then(|s| s.first_chunk_mut::<16>()) else {
            return false;
        };
        vst1q_u8(dst16, literal);
    }
    let is_new = code >= codebook::FIRST_NEW;
    let Some(&sel_u32) = offs.get(*off_idx) else {
        return false;
    };
    let sel = sel_u32 as usize;
    let old_dist = *distance;
    let mask = 0usize.wrapping_sub(usize::from(is_new));
    let dist = old_dist ^ ((old_dist ^ sel) & mask);
    *off_idx += usize::from(is_new);
    let match_at = base + lit_len;
    let (copy0, copy1) = if let Some(src_at) = match_at.checked_sub(dist) {
        let Some(src32) = win.get(src_at..).and_then(|s| s.first_chunk::<32>()) else {
            *off_idx -= usize::from(is_new);
            return false;
        };
        let [s0, s1] = bytemuck::cast_ref::<[u8; 32], [[u8; 16]; 2]>(src32);
        (vld1q_u8(s0), vld1q_u8(s1))
    } else {
        let Some(c) = load_hist32_cold_neon(t, hist, dist - match_at) else {
            *off_idx -= usize::from(is_new);
            return false;
        };
        c
    };
    let Some(dst32) = win
        .get_mut(match_at..)
        .and_then(|s| s.first_chunk_mut::<32>())
    else {
        *off_idx -= usize::from(is_new);
        return false;
    };
    let [d0, d1] = bytemuck::cast_mut::<[u8; 32], [[u8; 16]; 2]>(dst32);
    vst1q_u8(d0, copy0);
    vst1q_u8(d1, copy1);
    *lit_at += lit_len;
    *distance = dist;
    *at = base + total;
    true
}

#[cfg(feature = "simd")]
#[attune(wrap, import_intrinsics, inline(never))]
#[allow(clippy::too_many_arguments)]
fn run_cmd_window_neon<const SUB: bool, const OUT_W: usize>(
    t: NeonToken,
    cmd: &[u8; CMD_WIN],
    offs: &[u32; CMD_OFF_WIN],
    lit_buf: &[u8; CMD_LIT_WIN],
    hist: &[u8],
    win: &mut [u8; OUT_W],
    out_start: usize,
    out_guard: usize,
    distance: usize,
) -> (usize, usize, usize, usize, usize, bool) {
    let pack16 = &codebook::COMMAND_PACK16;
    let max_at = out_guard.min(OUT_W - CMD_QUAD_OUT_GUARD);
    let mut cmd_at = 0usize;
    let mut off_idx = 0usize;
    let mut lit_at = 0usize;
    let mut at = out_start;
    let mut distance = distance;
    let mut ok = true;
    while cmd_at <= CMD_WIN - CMD_QUAD
        && off_idx <= CMD_OFF_WIN - CMD_QUAD
        && lit_at <= CMD_LIT_MAX_START
        && at <= max_at
    {
        macro_rules! cstep {
            ($k:literal) => {
                if !step_cmd_win_neon::<SUB, OUT_W, $k>(
                    t,
                    pack16,
                    cmd,
                    offs,
                    lit_buf,
                    hist,
                    win,
                    cmd_at,
                    &mut off_idx,
                    &mut lit_at,
                    &mut at,
                    &mut distance,
                ) {
                    cmd_at += $k;
                    ok = false;
                    break;
                }
            };
        }
        cstep!(0);
        cstep!(1);
        cstep!(2);
        cstep!(3);
        cmd_at += 4;
    }
    (cmd_at, off_idx, lit_at, at - out_start, distance, ok)
}

#[cfg(feature = "simd")]
#[attune(wrap, import_intrinsics, inline(never))]
#[allow(clippy::too_many_arguments)]
fn run_cmd_tail_neon<const SUB: bool>(
    t: NeonToken,
    cmds: &[u8],
    off_slice: &[u32],
    literals: &mut &[u8],
    out: &mut [u8],
    at: &mut usize,
    distance: &mut usize,
    offp: &mut usize,
) -> Result<(), DecompressionError> {
    let mut base = *at;
    let mut dist = *distance;
    let mut op = *offp;
    let mut lits = *literals;
    for &code in cmds {
        let lit_len = usize::from(codebook::COMMAND_PACK[2 * usize::from(code)]);
        let total = usize::from(codebook::COMMAND_PACK[2 * usize::from(code) + 1]);
        let match_at = base + lit_len;
        let next = base + total;
        if lits.len() >= 16 {
            let lit_len = lit_len & 15;
            let literal = vld1q_u8(load16(lits, 0)?);
            if SUB {
                let source = base.checked_sub(dist).ok_or(BAD)?;
                let sum = vaddq_u8(vld1q_u8(load16(out, source)?), literal);
                vst1q_u8(store16(out, base)?, sum);
            } else {
                vst1q_u8(store16(out, base)?, literal);
            }
            lits = &lits[lit_len..];
        } else {
            let (exact, rest) = slow_literal(lits, lit_len)?;
            if SUB && lit_len != 0 {
                let source = base.checked_sub(dist).ok_or(BAD)?;
                let (history, tail) = out.split_at_mut(base);
                let prediction = history.get(source..source + lit_len).ok_or(BAD)?;
                let dst = tail.get_mut(..lit_len).ok_or(BAD)?;
                for ((d, &p), &v) in dst.iter_mut().zip(prediction).zip(exact) {
                    *d = p.wrapping_add(v);
                }
            } else {
                let dst = out.get_mut(base..match_at).ok_or(BAD)?;
                dst.copy_from_slice(exact);
            }
            lits = rest;
        }

        let is_new = code >= codebook::FIRST_NEW;
        let selected = *off_slice.get(op).ok_or(BAD)? as usize;
        if is_new {
            dist = selected;
        }
        op += usize::from(is_new);

        let source = match_at.checked_sub(dist).ok_or(BAD)?;
        if !copy32_witnessed_neon(t, out, match_at, source) {
            return Err(BAD);
        }
        base = next;
    }
    *at = base;
    *distance = dist;
    *offp = op;
    *literals = lits;
    Ok(())
}

#[cfg(feature = "simd")]
#[attune(v3, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn step_cmd_win_v3<const SUB: bool, const OUT_W: usize, const K: usize>(
    t: X64V3Token,
    pack16: &[u16; 256],
    cmd: &[u8; CMD_WIN],
    offs: &[u32; CMD_OFF_WIN],
    lit_buf: &[u8; CMD_LIT_WIN],
    hist: &[u8],
    win: &mut [u8; OUT_W],
    cmd_base: usize,
    off_idx: &mut usize,
    lit_at: &mut usize,
    at: &mut usize,
    distance: &mut usize,
) -> bool {
    let Some(&code) = cmd.get(cmd_base + K) else {
        return false;
    };
    let pair = pack16[usize::from(code)];
    let lit_len = usize::from(pair as u8) & 15;
    let total = usize::from(pair >> 8) & 63;
    let base = *at;
    let Some(lit_chunk) = lit_buf.get(*lit_at..).and_then(|s| s.first_chunk::<16>()) else {
        return false;
    };
    let literal = _mm_loadu_si128(lit_chunk);
    if SUB {
        let pred = if let Some(pred_at) = base.checked_sub(*distance) {
            let Some(pred_chunk) = win.get(pred_at..).and_then(|s| s.first_chunk::<16>()) else {
                return false;
            };
            _mm_loadu_si128(pred_chunk)
        } else {
            let Some(p) = load_hist16_cold(t, hist, *distance - base) else {
                return false;
            };
            p
        };
        let sum = _mm_add_epi8(pred, literal);
        let Some(dst16) = win.get_mut(base..).and_then(|s| s.first_chunk_mut::<16>()) else {
            return false;
        };
        _mm_storeu_si128(dst16, sum);
    } else {
        let Some(dst16) = win.get_mut(base..).and_then(|s| s.first_chunk_mut::<16>()) else {
            return false;
        };
        _mm_storeu_si128(dst16, literal);
    }
    let is_new = code >= codebook::FIRST_NEW;
    let Some(&sel_u32) = offs.get(*off_idx) else {
        return false;
    };
    let sel = sel_u32 as usize;
    let old_dist = *distance;
    let mask = 0usize.wrapping_sub(usize::from(is_new));
    let dist = old_dist ^ ((old_dist ^ sel) & mask);
    *off_idx += usize::from(is_new);
    let match_at = base + lit_len;
    let copy = if let Some(src_at) = match_at.checked_sub(dist) {
        let Some(src32) = win.get(src_at..).and_then(|s| s.first_chunk::<32>()) else {
            *off_idx -= usize::from(is_new);
            return false;
        };
        _mm256_loadu_si256(src32)
    } else {
        let Some(c) = load_hist32_cold(t, hist, dist - match_at) else {
            *off_idx -= usize::from(is_new);
            return false;
        };
        c
    };
    *lit_at += lit_len;
    *distance = dist;
    *at = base + total;
    let Some(dst32) = win
        .get_mut(match_at..)
        .and_then(|s| s.first_chunk_mut::<32>())
    else {
        return false;
    };
    _mm256_storeu_si256(dst32, copy);
    true
}

#[cfg(feature = "simd")]
#[attune(wrap, import_intrinsics, inline(never))]
#[allow(clippy::too_many_arguments)]
fn run_cmd_window_v3<const SUB: bool, const OUT_W: usize>(
    t: X64V3Token,
    cmd: &[u8; CMD_WIN],
    offs: &[u32; CMD_OFF_WIN],
    lit_buf: &[u8; CMD_LIT_WIN],
    hist: &[u8],
    win: &mut [u8; OUT_W],
    out_start: usize,
    out_guard: usize,
    distance: usize,
) -> (usize, usize, usize, usize, usize, bool) {
    let pack16 = &codebook::COMMAND_PACK16;
    let max_at = out_guard.min(OUT_W - CMD_QUAD_OUT_GUARD);
    let mut cmd_at = 0usize;
    let mut off_idx = 0usize;
    let mut lit_at = 0usize;
    let mut at = out_start;
    let mut distance = distance;
    let mut ok = true;
    while cmd_at <= CMD_WIN - CMD_QUAD
        && off_idx <= CMD_OFF_WIN - CMD_QUAD
        && lit_at <= CMD_LIT_MAX_START
        && at <= max_at
    {
        macro_rules! cstep {
            ($k:literal) => {
                if !step_cmd_win_v3::<SUB, OUT_W, $k>(
                    t,
                    pack16,
                    cmd,
                    offs,
                    lit_buf,
                    hist,
                    win,
                    cmd_at,
                    &mut off_idx,
                    &mut lit_at,
                    &mut at,
                    &mut distance,
                ) {
                    cmd_at += $k;
                    ok = false;
                    break;
                }
            };
        }
        cstep!(0);
        cstep!(1);
        cstep!(2);
        cstep!(3);
        cmd_at += 4;
    }
    (cmd_at, off_idx, lit_at, at - out_start, distance, ok)
}

#[cfg(all(
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64",
        target_arch = "wasm32"
    ),
    feature = "simd"
))]
#[inline(always)]
fn pick_win_base<const OUT_W: usize>(out_len: usize, at: usize) -> usize {
    if at <= OUT_W - CMD_QUAD_OUT_GUARD {
        0
    } else {
        let runway = if OUT_W >= 65_536 { 4096 } else { 2048 };
        let hist_keep = OUT_W - runway;
        at.saturating_sub(hist_keep).min(out_len - OUT_W)
    }
}

#[cfg(feature = "simd")]
#[attune(wrap, import_intrinsics, inline(never))]
#[allow(clippy::too_many_arguments)]
fn run_cmd_tail_v3<const SUB: bool>(
    t: X64V3Token,
    cmds: &[u8],
    off_slice: &[u32],
    literals: &mut &[u8],
    out: &mut [u8],
    at: &mut usize,
    distance: &mut usize,
    offp: &mut usize,
) -> Result<(), DecompressionError> {
    let mut base = *at;
    let mut dist = *distance;
    let mut op = *offp;
    let mut lits = *literals;
    for &code in cmds {
        let lit_len = usize::from(codebook::COMMAND_PACK[2 * usize::from(code)]);
        let total = usize::from(codebook::COMMAND_PACK[2 * usize::from(code) + 1]);
        let match_at = base + lit_len;
        let next = base + total;
        if lits.len() >= 16 {
            let lit_len = lit_len & 15;
            let literal = _mm_loadu_si128(load16(lits, 0)?);
            if SUB {
                let source = base.checked_sub(dist).ok_or(BAD)?;
                let sum = _mm_add_epi8(_mm_loadu_si128(load16(out, source)?), literal);
                _mm_storeu_si128(store16(out, base)?, sum);
            } else {
                _mm_storeu_si128(store16(out, base)?, literal);
            }
            lits = &lits[lit_len..];
        } else {
            let (exact, rest) = slow_literal(lits, lit_len)?;
            if SUB && lit_len != 0 {
                let source = base.checked_sub(dist).ok_or(BAD)?;
                let (history, tail) = out.split_at_mut(base);
                let prediction = history.get(source..source + lit_len).ok_or(BAD)?;
                let dst = tail.get_mut(..lit_len).ok_or(BAD)?;
                for ((d, &p), &v) in dst.iter_mut().zip(prediction).zip(exact) {
                    *d = p.wrapping_add(v);
                }
            } else {
                let dst = out.get_mut(base..match_at).ok_or(BAD)?;
                dst.copy_from_slice(exact);
            }
            lits = rest;
        }

        let is_new = code >= codebook::FIRST_NEW;
        let selected = *off_slice.get(op).ok_or(BAD)? as usize;
        if is_new {
            dist = selected;
        }
        op += usize::from(is_new);

        let source = match_at.checked_sub(dist).ok_or(BAD)?;
        if !copy32_witnessed(t, out, match_at, source) {
            return Err(BAD);
        }
        base = next;
    }
    *at = base;
    *distance = dist;
    *offp = op;
    *literals = lits;
    Ok(())
}

fn command_window(out: &mut [u8], at: usize, end: usize) -> (&mut [u8], usize, usize) {
    let start = end.saturating_add(15).saturating_sub(MAX_DISTANCE);
    let stop = end.saturating_add(SUFFIX).min(out.len());
    let window = &mut out[start..stop];
    let len = window.len().min(MAX_COMMAND_WINDOW);
    (&mut window[..len], at - start, end - start)
}

// Sequential scalar oracle for unit tests comparing interleaved merge+execute
// against two-pass scalar decoding.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn run_commands_scalar<const SUB: bool>(
    commands: &[u8],
    literals: &[u8],
    literal_len: usize,
    offsets: &[u32],
    out: &mut [u8],
    at: usize,
    end: usize,
    repeat: &mut usize,
    stop: &impl Stop,
) -> Result<(), DecompressionError> {
    let (out, mut at, end) = command_window(out, at, end);
    let mut literals = literals;
    let literals_start = literals.len();
    let offset_len = offsets.len().checked_sub(1).ok_or(BAD)?;
    let mut offset_at = 0;
    let mut distance = *repeat;
    let mut remaining = commands;
    const MAX_COMMAND_OUT: usize = 15 + 32;
    while !remaining.is_empty() {
        stop.check()?;
        if at >= end {
            return Err(BAD);
        }
        let batch = ((end - at) / MAX_COMMAND_OUT + 1)
            .min(remaining.len())
            .min(4096);

        for &code in &remaining[..batch] {
            let lit_len = usize::from(codebook::COMMAND_PACK[2 * usize::from(code)]);
            let total = usize::from(codebook::COMMAND_PACK[2 * usize::from(code) + 1]);
            let match_at = at + lit_len;
            let next = at + total;

            let (exact, rest) = literals.split_at_checked(lit_len).ok_or(BAD)?;
            if literals.len() >= 16 {
                let values = &literals[..16];
                if SUB {
                    let source = at.checked_sub(distance).ok_or(BAD)?;
                    let (history, tail) = out.split_at_mut(at);
                    let prediction = history.get(source..source + 16).ok_or(BAD)?;
                    let mut added = [0; 16];
                    for i in 0..16 {
                        added[i] = prediction[i].wrapping_add(values[i]);
                    }
                    tail[..16].copy_from_slice(&added);
                } else {
                    out[at..at + 16].copy_from_slice(values);
                }
            } else if SUB && lit_len != 0 {
                let source = at.checked_sub(distance).ok_or(BAD)?;
                let (history, tail) = out.split_at_mut(at);
                let prediction = history.get(source..source + lit_len).ok_or(BAD)?;
                for ((dst, &pred), &value) in tail[..lit_len].iter_mut().zip(prediction).zip(exact)
                {
                    *dst = pred.wrapping_add(value);
                }
            } else {
                out[at..match_at].copy_from_slice(exact);
            }
            literals = rest;

            let is_new = code >= codebook::FIRST_NEW;
            let selected = *offsets.get(offset_at).ok_or(BAD)? as usize;
            if is_new {
                distance = selected;
            }
            offset_at += usize::from(is_new);

            let source = match_at.checked_sub(distance).ok_or(BAD)?;
            if source + 32 > match_at || match_at + 32 > out.len() {
                return Err(BAD);
            }
            let (history, tail) = out.split_at_mut(match_at);
            tail[..32].copy_from_slice(&history[source..source + 32]);
            at = next;
        }
        remaining = &remaining[batch..];
    }
    if at != end || literals_start - literals.len() != literal_len || offset_at != offset_len {
        return Err(BAD);
    }
    *repeat = distance;
    Ok(())
}

// Portable safe-Rust interleaved merge+execute driver.
#[allow(clippy::too_many_arguments)]
fn merge_and_run_scalar<const SUB: bool, const BATCH_CAP: usize>(
    planes: OffsetPlanes<'_>,
    commands: &[u8],
    literals: &[u8],
    literal_len: usize,
    out: &mut [u8],
    at: usize,
    end: usize,
    repeat: &mut usize,
    ws: &mut Workspace,
    stop: &impl Stop,
) -> Result<(), DecompressionError> {
    const {
        assert!(BATCH_CAP >= 1 && BATCH_CAP + 8 <= OFF_CAP);
    }
    let _ = planes.extended;
    let mut merger = OffsetMergerScalar::new(planes.exact)?;
    let total_offsets = merger.total();
    let (out, mut at, end) = command_window(out, at, end);
    let mut literals = literals;
    let literals_start = literals.len();
    let mut distance = *repeat;
    let mut remaining = commands;

    let off_buf = &mut *ws.off_buf;
    let mut off_pos = 0usize;
    let mut off_len = 0usize;
    let mut consumed_offsets = 0usize;
    const MAX_COMMAND_OUT: usize = 15 + 32;

    while !remaining.is_empty() {
        stop.check()?;
        if at >= end {
            return Err(BAD);
        }
        let outer_batch = ((end - at) / MAX_COMMAND_OUT + 1)
            .min(remaining.len())
            .min(4096);
        let mut chunk = &remaining[..outer_batch];
        while !chunk.is_empty() {
            let batch = chunk.len().min(BATCH_CAP);
            let rem_offsets = total_offsets - consumed_offsets;
            let need = batch.min(rem_offsets);
            let avail = off_len - off_pos;
            if avail < need {
                let want_more = need - avail;
                if off_len + want_more > OFF_CAP {
                    if avail != 0 {
                        off_buf.copy_within(off_pos..off_len, 0);
                    }
                    off_len = avail;
                    off_pos = 0;
                }
                let written = merger.advance_into(&mut off_buf[off_len..], want_more)?;
                off_len += written;
                if merger.is_done() {
                    off_buf[off_len] = 0;
                }
            }

            let mut offp = off_pos;
            let off_slice = &off_buf[..=off_len];
            for &code in &chunk[..batch] {
                let lit_len = usize::from(codebook::COMMAND_PACK[2 * usize::from(code)]);
                let total = usize::from(codebook::COMMAND_PACK[2 * usize::from(code) + 1]);
                let match_at = at + lit_len;
                let next = at + total;

                let (exact, rest) = literals.split_at_checked(lit_len).ok_or(BAD)?;
                if literals.len() >= 16 {
                    let values = &literals[..16];
                    if SUB {
                        let source = at.checked_sub(distance).ok_or(BAD)?;
                        let (history, tail) = out.split_at_mut(at);
                        let prediction = history.get(source..source + 16).ok_or(BAD)?;
                        let mut added = [0; 16];
                        for i in 0..16 {
                            added[i] = prediction[i].wrapping_add(values[i]);
                        }
                        let dst16 = tail.get_mut(..16).ok_or(BAD)?;
                        dst16.copy_from_slice(&added);
                    } else {
                        let dst16 = out.get_mut(at..at + 16).ok_or(BAD)?;
                        dst16.copy_from_slice(values);
                    }
                } else if SUB && lit_len != 0 {
                    let source = at.checked_sub(distance).ok_or(BAD)?;
                    let (history, tail) = out.split_at_mut(at);
                    let prediction = history.get(source..source + lit_len).ok_or(BAD)?;
                    let dst = tail.get_mut(..lit_len).ok_or(BAD)?;
                    for ((d, &p), &v) in dst.iter_mut().zip(prediction).zip(exact) {
                        *d = p.wrapping_add(v);
                    }
                } else {
                    let dst = out.get_mut(at..match_at).ok_or(BAD)?;
                    dst.copy_from_slice(exact);
                }
                literals = rest;

                let is_new = code >= codebook::FIRST_NEW;
                let selected = *off_slice.get(offp).ok_or(BAD)? as usize;
                if is_new {
                    distance = selected;
                }
                offp += usize::from(is_new);

                let source = match_at.checked_sub(distance).ok_or(BAD)?;
                if source + 32 > match_at || match_at + 32 > out.len() {
                    return Err(BAD);
                }
                let (history, tail) = out.split_at_mut(match_at);
                tail[..32].copy_from_slice(&history[source..source + 32]);
                at = next;
            }
            let used = offp - off_pos;
            if used > rem_offsets {
                return Err(BAD);
            }
            consumed_offsets += used;
            off_pos = offp;
            chunk = &chunk[batch..];
        }
        remaining = &remaining[outer_batch..];
    }
    if at != end
        || literals_start - literals.len() != literal_len
        || consumed_offsets != total_offsets
        || !merger.is_done()
        || off_pos != off_len
    {
        return Err(BAD);
    }
    *repeat = distance;
    Ok(())
}

// Experimental naked x86_64 command batch kernels behind `__asm-commands`.
#[cfg(all(
    all(target_arch = "x86_64", target_feature = "sse2"),
    feature = "simd",
    feature = "__asm-commands",
    not(feature = "forbid-unsafe")
))]
#[repr(C)]
struct CommandBatch {
    cmdp: *const u8,
    cmd_end: *const u8,
    unroll_end: *const u8,
    dst: *mut u8,
    litp: *const u8,
    offidx: u64,
    offbase: *const u32,
    nd: i64,
    table: *const u16,
    start: *const u8,
}

#[cfg(all(
    all(target_arch = "x86_64", target_feature = "sse2"),
    feature = "simd",
    feature = "__asm-commands",
    not(feature = "forbid-unsafe")
))]
const _: () = {
    assert!(core::mem::offset_of!(CommandBatch, cmdp) == 0);
    assert!(core::mem::offset_of!(CommandBatch, cmd_end) == 8);
    assert!(core::mem::offset_of!(CommandBatch, unroll_end) == 16);
    assert!(core::mem::offset_of!(CommandBatch, dst) == 24);
    assert!(core::mem::offset_of!(CommandBatch, litp) == 32);
    assert!(core::mem::offset_of!(CommandBatch, offidx) == 40);
    assert!(core::mem::offset_of!(CommandBatch, offbase) == 48);
    assert!(core::mem::offset_of!(CommandBatch, nd) == 56);
    assert!(core::mem::offset_of!(CommandBatch, table) == 64);
    assert!(core::mem::offset_of!(CommandBatch, start) == 72);
};

#[cfg(all(
    all(target_arch = "x86_64", target_feature = "sse2"),
    feature = "simd",
    feature = "__asm-commands",
    not(feature = "forbid-unsafe")
))]
#[unsafe(naked)]
unsafe extern "C" fn commands_batch_naked(params: *mut CommandBatch) -> u64 {
    core::arch::naked_asm!(
        "push r12",
        "push r13",
        "push r14",
        "push r15",
        "sub rsp, 24",
        "mov [rsp+8], rdi",
        "mov rax, [rdi+8]",
        "mov [rsp], rax",
        "mov rdx, [rdi+0]",
        "mov rsi, [rdi+32]",
        "mov r14, [rdi+40]",
        "mov r13, [rdi+56]",
        "mov r8, [rdi+64]",
        "mov r9, [rdi+72]",
        "mov r15, [rdi+48]",
        "mov r12, [rdi+16]",
        "mov rdi, [rdi+24]",
        "cmp rdx, r12",
        "jae 5f",
        "2:",
        "movzx ecx, byte ptr [rdx+0]",
        "movzx r11d, byte ptr [r8 + 2*rcx]",
        "movzx r10d, byte ptr [r8 + 2*rcx + 1]",
        "movdqu xmm0, [rsi]",
        "movdqu [rdi], xmm0",
        "add rsi, r11",
        "mov eax, dword ptr [r15 + 4*r14]",
        "neg rax",
        "cmp cl, 0x83",
        "cmovae r13, rax",
        "sbb r14, -1",
        "lea r11, [rdi + r11]",
        "lea rax, [r11 + r13]",
        "cmp rax, r9",
        "jb 3f",
        "vmovdqu ymm0, [rax]",
        "vmovdqu [r11], ymm0",
        "add rdi, r10",
        "movzx ecx, byte ptr [rdx+1]",
        "movzx r11d, byte ptr [r8 + 2*rcx]",
        "movzx r10d, byte ptr [r8 + 2*rcx + 1]",
        "movdqu xmm0, [rsi]",
        "movdqu [rdi], xmm0",
        "add rsi, r11",
        "mov eax, dword ptr [r15 + 4*r14]",
        "neg rax",
        "cmp cl, 0x83",
        "cmovae r13, rax",
        "sbb r14, -1",
        "lea r11, [rdi + r11]",
        "lea rax, [r11 + r13]",
        "cmp rax, r9",
        "jb 3f",
        "vmovdqu ymm0, [rax]",
        "vmovdqu [r11], ymm0",
        "add rdi, r10",
        "movzx ecx, byte ptr [rdx+2]",
        "movzx r11d, byte ptr [r8 + 2*rcx]",
        "movzx r10d, byte ptr [r8 + 2*rcx + 1]",
        "movdqu xmm0, [rsi]",
        "movdqu [rdi], xmm0",
        "add rsi, r11",
        "mov eax, dword ptr [r15 + 4*r14]",
        "neg rax",
        "cmp cl, 0x83",
        "cmovae r13, rax",
        "sbb r14, -1",
        "lea r11, [rdi + r11]",
        "lea rax, [r11 + r13]",
        "cmp rax, r9",
        "jb 3f",
        "vmovdqu ymm0, [rax]",
        "vmovdqu [r11], ymm0",
        "add rdi, r10",
        "movzx ecx, byte ptr [rdx+3]",
        "movzx r11d, byte ptr [r8 + 2*rcx]",
        "movzx r10d, byte ptr [r8 + 2*rcx + 1]",
        "movdqu xmm0, [rsi]",
        "movdqu [rdi], xmm0",
        "add rsi, r11",
        "mov eax, dword ptr [r15 + 4*r14]",
        "neg rax",
        "cmp cl, 0x83",
        "cmovae r13, rax",
        "sbb r14, -1",
        "lea r11, [rdi + r11]",
        "lea rax, [r11 + r13]",
        "cmp rax, r9",
        "jb 3f",
        "vmovdqu ymm0, [rax]",
        "vmovdqu [r11], ymm0",
        "add rdi, r10",
        "add rdx, 4",
        "cmp rdx, r12",
        "jb 2b",
        "5:",
        "cmp rdx, [rsp]",
        "jae 6f",
        "8:",
        "movzx ecx, byte ptr [rdx+0]",
        "movzx r11d, byte ptr [r8 + 2*rcx]",
        "movzx r10d, byte ptr [r8 + 2*rcx + 1]",
        "movdqu xmm0, [rsi]",
        "movdqu [rdi], xmm0",
        "add rsi, r11",
        "mov eax, dword ptr [r15 + 4*r14]",
        "neg rax",
        "cmp cl, 0x83",
        "cmovae r13, rax",
        "sbb r14, -1",
        "lea r11, [rdi + r11]",
        "lea rax, [r11 + r13]",
        "cmp rax, r9",
        "jb 3f",
        "vmovdqu ymm0, [rax]",
        "vmovdqu [r11], ymm0",
        "add rdi, r10",
        "inc rdx",
        "cmp rdx, [rsp]",
        "jb 8b",
        "6:",
        "xor ecx, ecx",
        "jmp 4f",
        "3:",
        "mov ecx, 1",
        "4:",
        "vzeroupper",
        "mov r11, [rsp+8]",
        "mov [r11+24], rdi",
        "mov [r11+32], rsi",
        "mov [r11+40], r14",
        "mov [r11+56], r13",
        "add rsp, 24",
        "pop r15",
        "pop r14",
        "pop r13",
        "pop r12",
        "mov rax, rcx",
        "ret",
    )
}

#[cfg(all(
    all(target_arch = "x86_64", target_feature = "sse2"),
    feature = "simd",
    feature = "__asm-commands",
    not(feature = "forbid-unsafe")
))]
#[unsafe(naked)]
unsafe extern "C" fn commands_batch_sub_naked(params: *mut CommandBatch) -> u64 {
    core::arch::naked_asm!(
        "push r12",
        "push r13",
        "push r14",
        "push r15",
        "sub rsp, 24",
        "mov [rsp+8], rdi",
        "mov rax, [rdi+8]",
        "mov [rsp], rax",
        "mov rdx, [rdi+0]",
        "mov rsi, [rdi+32]",
        "mov r14, [rdi+40]",
        "mov r13, [rdi+56]",
        "mov r8, [rdi+64]",
        "mov r9, [rdi+72]",
        "mov r15, [rdi+48]",
        "mov r12, [rdi+16]",
        "mov rdi, [rdi+24]",
        "cmp rdx, r12",
        "jae 5f",
        "2:",
        "movzx ecx, byte ptr [rdx+0]",
        "movzx r11d, byte ptr [r8 + 2*rcx]",
        "movzx r10d, byte ptr [r8 + 2*rcx + 1]",
        "movdqu xmm0, [rsi]",
        "lea rax, [rdi + r13]",
        "cmp rax, r9",
        "jb 3f",
        "movdqu xmm1, [rax]",
        "paddb xmm0, xmm1",
        "movdqu [rdi], xmm0",
        "add rsi, r11",
        "mov eax, dword ptr [r15 + 4*r14]",
        "neg rax",
        "cmp cl, 0x83",
        "cmovae r13, rax",
        "sbb r14, -1",
        "lea r11, [rdi + r11]",
        "lea rax, [r11 + r13]",
        "cmp rax, r9",
        "jb 3f",
        "vmovdqu ymm0, [rax]",
        "vmovdqu [r11], ymm0",
        "add rdi, r10",
        "movzx ecx, byte ptr [rdx+1]",
        "movzx r11d, byte ptr [r8 + 2*rcx]",
        "movzx r10d, byte ptr [r8 + 2*rcx + 1]",
        "movdqu xmm0, [rsi]",
        "lea rax, [rdi + r13]",
        "cmp rax, r9",
        "jb 3f",
        "movdqu xmm1, [rax]",
        "paddb xmm0, xmm1",
        "movdqu [rdi], xmm0",
        "add rsi, r11",
        "mov eax, dword ptr [r15 + 4*r14]",
        "neg rax",
        "cmp cl, 0x83",
        "cmovae r13, rax",
        "sbb r14, -1",
        "lea r11, [rdi + r11]",
        "lea rax, [r11 + r13]",
        "cmp rax, r9",
        "jb 3f",
        "vmovdqu ymm0, [rax]",
        "vmovdqu [r11], ymm0",
        "add rdi, r10",
        "movzx ecx, byte ptr [rdx+2]",
        "movzx r11d, byte ptr [r8 + 2*rcx]",
        "movzx r10d, byte ptr [r8 + 2*rcx + 1]",
        "movdqu xmm0, [rsi]",
        "lea rax, [rdi + r13]",
        "cmp rax, r9",
        "jb 3f",
        "movdqu xmm1, [rax]",
        "paddb xmm0, xmm1",
        "movdqu [rdi], xmm0",
        "add rsi, r11",
        "mov eax, dword ptr [r15 + 4*r14]",
        "neg rax",
        "cmp cl, 0x83",
        "cmovae r13, rax",
        "sbb r14, -1",
        "lea r11, [rdi + r11]",
        "lea rax, [r11 + r13]",
        "cmp rax, r9",
        "jb 3f",
        "vmovdqu ymm0, [rax]",
        "vmovdqu [r11], ymm0",
        "add rdi, r10",
        "movzx ecx, byte ptr [rdx+3]",
        "movzx r11d, byte ptr [r8 + 2*rcx]",
        "movzx r10d, byte ptr [r8 + 2*rcx + 1]",
        "movdqu xmm0, [rsi]",
        "lea rax, [rdi + r13]",
        "cmp rax, r9",
        "jb 3f",
        "movdqu xmm1, [rax]",
        "paddb xmm0, xmm1",
        "movdqu [rdi], xmm0",
        "add rsi, r11",
        "mov eax, dword ptr [r15 + 4*r14]",
        "neg rax",
        "cmp cl, 0x83",
        "cmovae r13, rax",
        "sbb r14, -1",
        "lea r11, [rdi + r11]",
        "lea rax, [r11 + r13]",
        "cmp rax, r9",
        "jb 3f",
        "vmovdqu ymm0, [rax]",
        "vmovdqu [r11], ymm0",
        "add rdi, r10",
        "add rdx, 4",
        "cmp rdx, r12",
        "jb 2b",
        "5:",
        "cmp rdx, [rsp]",
        "jae 6f",
        "8:",
        "movzx ecx, byte ptr [rdx+0]",
        "movzx r11d, byte ptr [r8 + 2*rcx]",
        "movzx r10d, byte ptr [r8 + 2*rcx + 1]",
        "movdqu xmm0, [rsi]",
        "lea rax, [rdi + r13]",
        "cmp rax, r9",
        "jb 3f",
        "movdqu xmm1, [rax]",
        "paddb xmm0, xmm1",
        "movdqu [rdi], xmm0",
        "add rsi, r11",
        "mov eax, dword ptr [r15 + 4*r14]",
        "neg rax",
        "cmp cl, 0x83",
        "cmovae r13, rax",
        "sbb r14, -1",
        "lea r11, [rdi + r11]",
        "lea rax, [r11 + r13]",
        "cmp rax, r9",
        "jb 3f",
        "vmovdqu ymm0, [rax]",
        "vmovdqu [r11], ymm0",
        "add rdi, r10",
        "inc rdx",
        "cmp rdx, [rsp]",
        "jb 8b",
        "6:",
        "xor ecx, ecx",
        "jmp 4f",
        "3:",
        "mov ecx, 1",
        "4:",
        "vzeroupper",
        "mov r11, [rsp+8]",
        "mov [r11+24], rdi",
        "mov [r11+32], rsi",
        "mov [r11+40], r14",
        "mov [r11+56], r13",
        "add rsp, 24",
        "pop r15",
        "pop r14",
        "pop r13",
        "pop r12",
        "mov rax, rcx",
        "ret",
    )
}

#[cfg(feature = "simd")]
#[attune(wrap, import_intrinsics)]
fn refill_offsets_v3(
    t: X64V3Token,
    merger: &mut OffsetMergerV3<'_>,
    wide_buf: &mut [Box<[u8; WIDE_BUF_LEN]>; 3],
    off_buf: &mut [u32; OFF_BUF_LEN],
    off_pos: usize,
    off_len: usize,
    need: usize,
) -> u64 {
    let mut off_pos = off_pos;
    let mut off_len = off_len;
    let avail = off_len - off_pos;
    let want_more = need - avail;
    if off_len + want_more + 7 > OFF_CAP {
        if avail != 0 {
            off_buf.copy_within(off_pos..off_len, 0);
        }
        off_len = avail;
        off_pos = 0;
    }
    let written = advance_into_v3(t, merger, wide_buf, &mut off_buf[off_len..], want_more);
    if written == usize::MAX {
        return u64::MAX;
    }
    off_len += written;
    if merger.is_done() {
        off_buf[off_len] = 0;
    }
    (off_pos as u64) | ((off_len as u64) << 32)
}

#[cfg(all(
    feature = "simd",
    feature = "__unchecked",
    not(feature = "forbid-unsafe")
))]
#[allow(clippy::too_many_arguments)]
#[attune(wrap, import_intrinsics)]
fn merge_and_run_unchecked_chunk_v3<const SUB: bool, const BATCH_CAP: usize>(
    t: X64V3Token,
    merger: &mut OffsetMergerV3<'_>,
    wide_buf: &mut [Box<[u8; WIDE_BUF_LEN]>; 3],
    total_offsets: usize,
    off_buf: &mut [u32; OFF_BUF_LEN],
    off_pos: &mut usize,
    off_len: &mut usize,
    consumed_offsets: &mut usize,
    chunk: &[u8],
    literals: &mut &[u8],
    out: &mut [u8],
    at: &mut usize,
    distance: &mut usize,
) -> Result<(), DecompressionError> {
    let mut chunk = chunk;
    unsafe {
        let base = out.as_mut_ptr();
        let start = base;
        let lit_start = literals.as_ptr();
        let mut dst = base.add(*at);
        let mut litp = lit_start;
        let mut nd = (*distance as isize).wrapping_neg();
        while !chunk.is_empty() {
            let sub = chunk.len().min(BATCH_CAP);
            let rem_offsets = total_offsets - *consumed_offsets;
            let need = sub.min(rem_offsets);
            if *off_len - *off_pos < need {
                let packed =
                    refill_offsets_v3(t, merger, wide_buf, off_buf, *off_pos, *off_len, need);
                if packed == u64::MAX {
                    return Err(BAD);
                }
                *off_pos = packed as u32 as usize;
                *off_len = (packed >> 32) as usize;
            }
            let off_before = *off_pos;
            #[cfg(all(feature = "__asm-commands", not(feature = "forbid-unsafe")))]
            {
                let mut params = CommandBatch {
                    cmdp: chunk.as_ptr(),
                    cmd_end: chunk.as_ptr().add(sub),
                    unroll_end: chunk.as_ptr().add(sub & !3),
                    dst,
                    litp,
                    offidx: *off_pos as u64,
                    offbase: off_buf.as_ptr(),
                    nd: nd as i64,
                    table: codebook::COMMAND_PACK16.as_ptr(),
                    start,
                };
                let err = if !SUB {
                    commands_batch_naked(&mut params)
                } else {
                    commands_batch_sub_naked(&mut params)
                };
                if err != 0 {
                    return Err(BAD);
                }
                dst = params.dst;
                litp = params.litp;
                nd = params.nd as isize;
                *off_pos = params.offidx as usize;
            }
            #[cfg(any(not(feature = "__asm-commands"), feature = "forbid-unsafe"))]
            {
                let mut offp = *off_pos;
                let off_ptr = off_buf.as_ptr();
                for &code in &chunk[..sub] {
                    let pair = codebook::COMMAND_PACK16[usize::from(code)];
                    let lit_len = usize::from(pair as u8);
                    let total = usize::from(pair >> 8);
                    let literal = _mm_loadu_si128(&*litp.cast::<[u8; 16]>());
                    if SUB {
                        let prediction = dst.offset(nd);
                        if prediction < start {
                            return Err(BAD);
                        }
                        let sum =
                            _mm_add_epi8(_mm_loadu_si128(&*prediction.cast::<[u8; 16]>()), literal);
                        _mm_storeu_si128(&mut *dst.cast::<[u8; 16]>(), sum);
                    } else {
                        _mm_storeu_si128(&mut *dst.cast::<[u8; 16]>(), literal);
                    }
                    litp = litp.add(lit_len);
                    let is_new = usize::from(code >= codebook::FIRST_NEW);
                    let selected = *off_ptr.add(offp) as isize;
                    let sel_neg = selected.wrapping_neg();
                    let mask = (0_isize).wrapping_sub(is_new as isize);
                    nd ^= (nd ^ sel_neg) & mask;
                    offp += is_new;
                    let match_dst = dst.add(lit_len);
                    let source = match_dst.offset(nd);
                    if source < start {
                        return Err(BAD);
                    }
                    let copy = _mm256_loadu_si256(&*source.cast::<[u8; 32]>());
                    _mm256_storeu_si256(&mut *match_dst.cast::<[u8; 32]>(), copy);
                    dst = dst.add(total);
                }
                *off_pos = offp;
            }
            let used = *off_pos - off_before;
            if used > rem_offsets {
                return Err(BAD);
            }
            *consumed_offsets += used;
            chunk = &chunk[sub..];
        }
        *at = dst.offset_from(base) as usize;
        *literals = &literals[litp.offset_from(lit_start) as usize..];
        *distance = nd.wrapping_neg() as usize;
    }
    Ok(())
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "simd"))]
#[allow(clippy::too_many_arguments)]
fn merge_and_run_v3<const SUB: bool, const BATCH_CAP: usize>(
    t: X64V3Token,
    planes: OffsetPlanes<'_>,
    commands: &[u8],
    literals: &[u8],
    literal_len: usize,
    out: &mut [u8],
    at: usize,
    end: usize,
    repeat: &mut usize,
    ws: &mut Workspace,
    stop: &impl Stop,
) -> Result<(), DecompressionError> {
    const {
        assert!(BATCH_CAP >= 1 && BATCH_CAP + 8 <= OFF_CAP);
    }
    let mut merger = OffsetMergerV3::new(planes)?;
    let total_offsets = merger.total();
    let (out, mut at, end) = command_window(out, at, end);
    let mut literals = literals;
    let literals_start = literals.len();
    let mut distance = *repeat;
    let mut remaining = commands;

    let off_buf = &mut *ws.off_buf;
    let wide_buf = &mut ws.wide_buf;
    let lit_pad = &mut *ws.lit_pad;
    let mut off_pos = 0usize;
    let mut off_len = 0usize;
    let mut consumed_offsets = 0usize;
    let mut lit_pad_filled = false;
    const MAX_COMMAND_OUT: usize = 15 + 32;

    while !remaining.is_empty() {
        stop.check()?;
        if at >= end {
            return Err(BAD);
        }
        let mut outer_want = ((end - at) / MAX_COMMAND_OUT + 1)
            .min(remaining.len())
            .min(4096);
        // Keep intermediate outer batches aligned to `CMD_WIN` so `sub_slice`
        // doesn't leave an unaligned remainder for the checked tail every chunk.
        if outer_want < remaining.len() && outer_want >= CMD_WIN {
            outer_want &= !(CMD_WIN - 1);
        }
        #[cfg(all(feature = "__unchecked", not(feature = "forbid-unsafe")))]
        let (outer_batch, len_fast) = {
            let clamp = (out.len().saturating_sub(at + 32)) / MAX_COMMAND_OUT;
            if clamp > 0 {
                (outer_want.min(clamp), true)
            } else {
                (
                    outer_want,
                    at + outer_want * MAX_COMMAND_OUT + 32 <= out.len(),
                )
            }
        };
        #[cfg(any(not(feature = "__unchecked"), feature = "forbid-unsafe"))]
        let (outer_batch, len_fast) = (outer_want, false);

        let mut chunk = &remaining[..outer_batch];
        if len_fast {
            #[cfg(all(feature = "__unchecked", not(feature = "forbid-unsafe")))]
            merge_and_run_unchecked_chunk_v3::<SUB, BATCH_CAP>(
                t,
                &mut merger,
                wide_buf,
                total_offsets,
                off_buf,
                &mut off_pos,
                &mut off_len,
                &mut consumed_offsets,
                chunk,
                &mut literals,
                out,
                &mut at,
                &mut distance,
            )?;
        } else {
            while !chunk.is_empty() {
                let sub = chunk.len().min(BATCH_CAP);
                let rem_offsets = total_offsets - consumed_offsets;
                let need = sub.min(rem_offsets);
                if off_len - off_pos < need {
                    let packed = refill_offsets_v3(
                        t,
                        &mut merger,
                        wide_buf,
                        off_buf,
                        off_pos,
                        off_len,
                        need,
                    );
                    if packed == u64::MAX {
                        return Err(BAD);
                    }
                    off_pos = packed as u32 as usize;
                    off_len = (packed >> 32) as usize;
                }
                let mut sub_slice = &chunk[..sub];

                // Fast 4-command fixed-window path: zero per-command bounds checks.
                // Handles any output position via `pick_win_base` + cold history load;
                // only matches straddling the window edge (`back < 32`) or malformed
                // offsets exit to the checked handler.
                while sub_slice.len() >= CMD_WIN
                    && distance >= PREFIX
                    && end.saturating_sub(at) >= CMD_END_MARGIN
                {
                    let rem_now = total_offsets - consumed_offsets;
                    if off_pos + CMD_OFF_WIN > OFF_BUF_LEN {
                        let avail = off_len - off_pos;
                        if avail != 0 {
                            off_buf.copy_within(off_pos..off_len, 0);
                        }
                        off_len = avail;
                        off_pos = 0;
                    }
                    if off_len - off_pos < CMD_OFF_WIN {
                        let pad_end = (off_pos + CMD_OFF_WIN).min(OFF_BUF_LEN);
                        off_buf[off_len..pad_end].fill(PREFIX as u32);
                    }
                    let Some(cmd_arr) = sub_slice.first_chunk::<CMD_WIN>() else {
                        break;
                    };
                    let Some(off_arr) = off_buf
                        .get(off_pos..)
                        .and_then(|s| s.first_chunk::<CMD_OFF_WIN>())
                    else {
                        break;
                    };
                    let lit_ref: &[u8; CMD_LIT_WIN] =
                        if let Some(l) = literals.first_chunk::<CMD_LIT_WIN>() {
                            l
                        } else {
                            let n = literals.len();
                            if !lit_pad_filled || n > 0 {
                                lit_pad[..n].copy_from_slice(literals);
                                if !lit_pad_filled {
                                    lit_pad[n..].fill(0);
                                    lit_pad_filled = true;
                                }
                            }
                            &*lit_pad
                        };
                    let end_guard = end - CMD_END_MARGIN;
                    macro_rules! run_tier {
                        ($w:expr) => {{
                            let wb = pick_win_base::<$w>(out.len(), at);
                            let (hist, rest) = out.split_at_mut(wb);
                            if let Some(win) = rest.first_chunk_mut::<$w>() {
                                run_cmd_window_v3::<SUB, $w>(
                                    t,
                                    cmd_arr,
                                    off_arr,
                                    lit_ref,
                                    hist,
                                    win,
                                    at - wb,
                                    end_guard - wb,
                                    distance,
                                )
                            } else {
                                break;
                            }
                        }};
                    }
                    let (dc, doff, dlit, dout, next_dist, ok) = if out.len() >= CMD_OUT_1M {
                        run_tier!(CMD_OUT_1M)
                    } else if out.len() >= CMD_OUT_256K {
                        run_tier!(CMD_OUT_256K)
                    } else if out.len() >= CMD_OUT_64K {
                        run_tier!(CMD_OUT_64K)
                    } else if out.len() >= CMD_OUT_32K {
                        run_tier!(CMD_OUT_32K)
                    } else {
                        break;
                    };

                    if dlit > literals.len() || doff > rem_now {
                        return Err(BAD);
                    }
                    literals = &literals[dlit..];
                    at += dout;
                    distance = next_dist;
                    off_pos += doff;
                    consumed_offsets += doff;
                    sub_slice = &sub_slice[dc..];
                    if !ok {
                        if sub_slice.is_empty() {
                            break;
                        }
                        let rem_step = total_offsets - consumed_offsets;
                        let mut offp = off_pos;
                        run_cmd_tail_v3::<SUB>(
                            t,
                            &sub_slice[..1],
                            &off_buf[..=off_len],
                            &mut literals,
                            out,
                            &mut at,
                            &mut distance,
                            &mut offp,
                        )?;
                        let used = offp - off_pos;
                        if used > rem_step {
                            return Err(BAD);
                        }
                        off_pos = offp;
                        consumed_offsets += used;
                        sub_slice = &sub_slice[1..];
                    } else if dc == 0 {
                        break;
                    }
                }

                if !sub_slice.is_empty() {
                    let rem_tail = total_offsets - consumed_offsets;
                    let mut offp = off_pos;
                    run_cmd_tail_v3::<SUB>(
                        t,
                        sub_slice,
                        &off_buf[..=off_len],
                        &mut literals,
                        out,
                        &mut at,
                        &mut distance,
                        &mut offp,
                    )?;
                    let used = offp - off_pos;
                    if used > rem_tail {
                        return Err(BAD);
                    }
                    consumed_offsets += used;
                    off_pos = offp;
                }
                chunk = &chunk[sub..];
            }
        }
        remaining = &remaining[outer_batch..];
    }
    if at != end
        || literals_start - literals.len() != literal_len
        || consumed_offsets != total_offsets
        || !merger.is_done()
        || off_pos != off_len
    {
        return Err(BAD);
    }
    *repeat = distance;
    Ok(())
}

#[cfg(feature = "simd")]
#[attune(wrap, import_intrinsics)]
fn refill_offsets_neon(
    t: NeonToken,
    merger: &mut OffsetMergerV3<'_>,
    wide_buf: &mut [Box<[u8; WIDE_BUF_LEN]>; 3],
    off_buf: &mut [u32; OFF_BUF_LEN],
    off_pos: usize,
    off_len: usize,
    need: usize,
) -> u64 {
    let mut off_pos = off_pos;
    let mut off_len = off_len;
    let avail = off_len - off_pos;
    let want_more = need - avail;
    if off_len + want_more + 7 > OFF_CAP {
        if avail != 0 {
            off_buf.copy_within(off_pos..off_len, 0);
        }
        off_len = avail;
        off_pos = 0;
    }
    let written = advance_into_neon(t, merger, wide_buf, &mut off_buf[off_len..], want_more);
    if written == usize::MAX {
        return u64::MAX;
    }
    off_len += written;
    if merger.is_done() {
        off_buf[off_len] = 0;
    }
    (off_pos as u64) | ((off_len as u64) << 32)
}

#[cfg(all(target_arch = "aarch64", feature = "simd"))]
#[allow(clippy::too_many_arguments)]
fn merge_and_run_neon<const SUB: bool, const BATCH_CAP: usize>(
    t: NeonToken,
    planes: OffsetPlanes<'_>,
    commands: &[u8],
    literals: &[u8],
    literal_len: usize,
    out: &mut [u8],
    at: usize,
    end: usize,
    repeat: &mut usize,
    ws: &mut Workspace,
    stop: &impl Stop,
) -> Result<(), DecompressionError> {
    const {
        assert!(BATCH_CAP >= 1 && BATCH_CAP + 8 <= OFF_CAP);
    }
    let mut merger = OffsetMergerV3::new(planes)?;
    let total_offsets = merger.total();
    let (out, mut at, end) = command_window(out, at, end);
    let mut literals = literals;
    let literals_start = literals.len();
    let mut distance = *repeat;
    let mut remaining = commands;

    let off_buf = &mut *ws.off_buf;
    let wide_buf = &mut ws.wide_buf;
    let lit_pad = &mut *ws.lit_pad;
    let mut off_pos = 0usize;
    let mut off_len = 0usize;
    let mut consumed_offsets = 0usize;
    let mut lit_pad_filled = false;
    const MAX_COMMAND_OUT: usize = 15 + 32;

    while !remaining.is_empty() {
        stop.check()?;
        if at >= end {
            return Err(BAD);
        }
        let mut outer_want = ((end - at) / MAX_COMMAND_OUT + 1)
            .min(remaining.len())
            .min(4096);
        if outer_want < remaining.len() && outer_want >= CMD_WIN {
            outer_want &= !(CMD_WIN - 1);
        }

        let mut chunk = &remaining[..outer_want];
        while !chunk.is_empty() {
            let sub = chunk.len().min(BATCH_CAP);
            let rem_offsets = total_offsets - consumed_offsets;
            let need = sub.min(rem_offsets);
            if off_len - off_pos < need {
                let packed =
                    refill_offsets_neon(t, &mut merger, wide_buf, off_buf, off_pos, off_len, need);
                if packed == u64::MAX {
                    return Err(BAD);
                }
                off_pos = packed as u32 as usize;
                off_len = (packed >> 32) as usize;
            }
            let mut sub_slice = &chunk[..sub];

            while sub_slice.len() >= CMD_WIN
                && distance >= PREFIX
                && end.saturating_sub(at) >= CMD_END_MARGIN
            {
                let rem_now = total_offsets - consumed_offsets;
                if off_pos + CMD_OFF_WIN > OFF_BUF_LEN {
                    let avail = off_len - off_pos;
                    if avail != 0 {
                        off_buf.copy_within(off_pos..off_len, 0);
                    }
                    off_len = avail;
                    off_pos = 0;
                }
                if off_len - off_pos < CMD_OFF_WIN {
                    let pad_end = (off_pos + CMD_OFF_WIN).min(OFF_BUF_LEN);
                    off_buf[off_len..pad_end].fill(PREFIX as u32);
                }
                let Some(cmd_arr) = sub_slice.first_chunk::<CMD_WIN>() else {
                    break;
                };
                let Some(off_arr) = off_buf
                    .get(off_pos..)
                    .and_then(|s| s.first_chunk::<CMD_OFF_WIN>())
                else {
                    break;
                };
                let lit_ref: &[u8; CMD_LIT_WIN] =
                    if let Some(l) = literals.first_chunk::<CMD_LIT_WIN>() {
                        l
                    } else {
                        let n = literals.len();
                        if !lit_pad_filled || n > 0 {
                            lit_pad[..n].copy_from_slice(literals);
                            if !lit_pad_filled {
                                lit_pad[n..].fill(0);
                                lit_pad_filled = true;
                            }
                        }
                        &*lit_pad
                    };
                let end_guard = end - CMD_END_MARGIN;
                macro_rules! run_tier {
                    ($w:expr) => {{
                        let wb = pick_win_base::<$w>(out.len(), at);
                        let (hist, rest) = out.split_at_mut(wb);
                        if let Some(win) = rest.first_chunk_mut::<$w>() {
                            run_cmd_window_neon::<SUB, $w>(
                                t,
                                cmd_arr,
                                off_arr,
                                lit_ref,
                                hist,
                                win,
                                at - wb,
                                end_guard - wb,
                                distance,
                            )
                        } else {
                            break;
                        }
                    }};
                }
                let (dc, doff, dlit, dout, next_dist, ok) = if out.len() >= CMD_OUT_1M {
                    run_tier!(CMD_OUT_1M)
                } else if out.len() >= CMD_OUT_256K {
                    run_tier!(CMD_OUT_256K)
                } else if out.len() >= CMD_OUT_64K {
                    run_tier!(CMD_OUT_64K)
                } else if out.len() >= CMD_OUT_32K {
                    run_tier!(CMD_OUT_32K)
                } else {
                    break;
                };

                if dlit > literals.len() || doff > rem_now {
                    return Err(BAD);
                }
                literals = &literals[dlit..];
                at += dout;
                distance = next_dist;
                off_pos += doff;
                consumed_offsets += doff;
                sub_slice = &sub_slice[dc..];
                if !ok {
                    if sub_slice.is_empty() {
                        break;
                    }
                    let rem_step = total_offsets - consumed_offsets;
                    let mut offp = off_pos;
                    run_cmd_tail_neon::<SUB>(
                        t,
                        &sub_slice[..1],
                        &off_buf[..=off_len],
                        &mut literals,
                        out,
                        &mut at,
                        &mut distance,
                        &mut offp,
                    )?;
                    let used = offp - off_pos;
                    if used > rem_step {
                        return Err(BAD);
                    }
                    off_pos = offp;
                    consumed_offsets += used;
                    sub_slice = &sub_slice[1..];
                } else if dc == 0 {
                    break;
                }
            }

            if !sub_slice.is_empty() {
                let rem_tail = total_offsets - consumed_offsets;
                let mut offp = off_pos;
                run_cmd_tail_neon::<SUB>(
                    t,
                    sub_slice,
                    &off_buf[..=off_len],
                    &mut literals,
                    out,
                    &mut at,
                    &mut distance,
                    &mut offp,
                )?;
                let used = offp - off_pos;
                if used > rem_tail {
                    return Err(BAD);
                }
                consumed_offsets += used;
                off_pos = offp;
            }
            chunk = &chunk[sub..];
        }
        remaining = &remaining[outer_want..];
    }
    if at != end
        || literals_start - literals.len() != literal_len
        || consumed_offsets != total_offsets
        || !merger.is_done()
        || off_pos != off_len
    {
        return Err(BAD);
    }
    *repeat = distance;
    Ok(())
}

#[cfg(feature = "simd")]
#[attune(wasm128, import_intrinsics)]
fn copy32_witnessed_wasm(_t: Wasm128Token, out: &mut [u8], match_at: usize, source: usize) -> bool {
    if out.len() < 32 || match_at > out.len() - 32 || match_at < 32 || source > match_at - 32 {
        return false;
    }
    let (history, tail) = out.split_at_mut(match_at);
    let Some(src) = history.get(source..).and_then(|s| s.first_chunk::<32>()) else {
        return false;
    };
    let Some(dst) = tail.first_chunk_mut::<32>() else {
        return false;
    };
    let [s0, s1] = bytemuck::cast_ref::<[u8; 32], [[u8; 16]; 2]>(src);
    let (c0, c1) = (v128_load(s0), v128_load(s1));
    let [d0, d1] = bytemuck::cast_mut::<[u8; 32], [[u8; 16]; 2]>(dst);
    v128_store(d0, c0);
    v128_store(d1, c1);
    true
}

#[cfg(feature = "simd")]
#[attune(wasm128, import_intrinsics)]
#[cold]
fn load_hist32_cold_wasm(_t: Wasm128Token, hist: &[u8], back: usize) -> Option<(v128, v128)> {
    if back < 32 {
        return None;
    }
    let h_at = hist.len().checked_sub(back)?;
    let hc = hist.get(h_at..)?.first_chunk::<32>()?;
    let [lo, hi] = bytemuck::cast_ref::<[u8; 32], [[u8; 16]; 2]>(hc);
    Some((v128_load(lo), v128_load(hi)))
}

#[cfg(feature = "simd")]
#[attune(wasm128, import_intrinsics)]
#[cold]
fn load_hist16_cold_wasm(_t: Wasm128Token, hist: &[u8], back: usize) -> Option<v128> {
    if back < 16 {
        return None;
    }
    let h_at = hist.len().checked_sub(back)?;
    let hc = hist.get(h_at..)?.first_chunk::<16>()?;
    Some(v128_load(hc))
}

#[cfg(feature = "simd")]
#[attune(wasm128, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
fn step_cmd_win_wasm<const SUB: bool, const OUT_W: usize, const K: usize>(
    t: Wasm128Token,
    pack16: &[u16; 256],
    cmd: &[u8; CMD_WIN],
    offs: &[u32; CMD_OFF_WIN],
    lit_buf: &[u8; CMD_LIT_WIN],
    hist: &[u8],
    win: &mut [u8; OUT_W],
    cmd_base: usize,
    off_idx: &mut usize,
    lit_at: &mut usize,
    at: &mut usize,
    distance: &mut usize,
) -> bool {
    let Some(&code) = cmd.get(cmd_base + K) else {
        return false;
    };
    let pair = pack16[usize::from(code)];
    let lit_len = usize::from(pair as u8) & 15;
    let total = usize::from(pair >> 8) & 63;
    let base = *at;
    let Some(lit_chunk) = lit_buf.get(*lit_at..).and_then(|s| s.first_chunk::<16>()) else {
        return false;
    };
    let literal = v128_load(lit_chunk);
    if SUB {
        let pred = if let Some(pred_at) = base.checked_sub(*distance) {
            let Some(pred_chunk) = win.get(pred_at..).and_then(|s| s.first_chunk::<16>()) else {
                return false;
            };
            v128_load(pred_chunk)
        } else {
            let Some(p) = load_hist16_cold_wasm(t, hist, *distance - base) else {
                return false;
            };
            p
        };
        let sum = i8x16_add(pred, literal);
        let Some(dst16) = win.get_mut(base..).and_then(|s| s.first_chunk_mut::<16>()) else {
            return false;
        };
        v128_store(dst16, sum);
    } else {
        let Some(dst16) = win.get_mut(base..).and_then(|s| s.first_chunk_mut::<16>()) else {
            return false;
        };
        v128_store(dst16, literal);
    }
    let is_new = code >= codebook::FIRST_NEW;
    let Some(&sel_u32) = offs.get(*off_idx) else {
        return false;
    };
    let sel = sel_u32 as usize;
    let old_dist = *distance;
    let mask = 0usize.wrapping_sub(usize::from(is_new));
    let dist = old_dist ^ ((old_dist ^ sel) & mask);
    *off_idx += usize::from(is_new);
    let match_at = base + lit_len;
    let (copy0, copy1) = if let Some(src_at) = match_at.checked_sub(dist) {
        let Some(src32) = win.get(src_at..).and_then(|s| s.first_chunk::<32>()) else {
            *off_idx -= usize::from(is_new);
            return false;
        };
        let [s0, s1] = bytemuck::cast_ref::<[u8; 32], [[u8; 16]; 2]>(src32);
        (v128_load(s0), v128_load(s1))
    } else {
        let Some(c) = load_hist32_cold_wasm(t, hist, dist - match_at) else {
            *off_idx -= usize::from(is_new);
            return false;
        };
        c
    };
    let Some(dst32) = win
        .get_mut(match_at..)
        .and_then(|s| s.first_chunk_mut::<32>())
    else {
        *off_idx -= usize::from(is_new);
        return false;
    };
    let [d0, d1] = bytemuck::cast_mut::<[u8; 32], [[u8; 16]; 2]>(dst32);
    v128_store(d0, copy0);
    v128_store(d1, copy1);
    *lit_at += lit_len;
    *distance = dist;
    *at = base + total;
    true
}

#[cfg(feature = "simd")]
#[attune(wrap, import_intrinsics, inline(never))]
#[allow(clippy::too_many_arguments)]
fn run_cmd_window_wasm<const SUB: bool, const OUT_W: usize>(
    t: Wasm128Token,
    cmd: &[u8; CMD_WIN],
    offs: &[u32; CMD_OFF_WIN],
    lit_buf: &[u8; CMD_LIT_WIN],
    hist: &[u8],
    win: &mut [u8; OUT_W],
    out_start: usize,
    out_guard: usize,
    distance: usize,
) -> (usize, usize, usize, usize, usize, bool) {
    let pack16 = &codebook::COMMAND_PACK16;
    let max_at = out_guard.min(OUT_W - CMD_QUAD_OUT_GUARD);
    let mut cmd_at = 0usize;
    let mut off_idx = 0usize;
    let mut lit_at = 0usize;
    let mut at = out_start;
    let mut distance = distance;
    let mut ok = true;
    while cmd_at <= CMD_WIN - CMD_QUAD
        && off_idx <= CMD_OFF_WIN - CMD_QUAD
        && lit_at <= CMD_LIT_MAX_START
        && at <= max_at
    {
        macro_rules! cstep {
            ($k:literal) => {
                if !step_cmd_win_wasm::<SUB, OUT_W, $k>(
                    t,
                    pack16,
                    cmd,
                    offs,
                    lit_buf,
                    hist,
                    win,
                    cmd_at,
                    &mut off_idx,
                    &mut lit_at,
                    &mut at,
                    &mut distance,
                ) {
                    cmd_at += $k;
                    ok = false;
                    break;
                }
            };
        }
        cstep!(0);
        cstep!(1);
        cstep!(2);
        cstep!(3);
        cmd_at += 4;
    }
    (cmd_at, off_idx, lit_at, at - out_start, distance, ok)
}

#[cfg(feature = "simd")]
#[attune(wrap, import_intrinsics, inline(never))]
#[allow(clippy::too_many_arguments)]
fn run_cmd_tail_wasm<const SUB: bool>(
    t: Wasm128Token,
    cmds: &[u8],
    off_slice: &[u32],
    literals: &mut &[u8],
    out: &mut [u8],
    at: &mut usize,
    distance: &mut usize,
    offp: &mut usize,
) -> Result<(), DecompressionError> {
    let mut base = *at;
    let mut dist = *distance;
    let mut op = *offp;
    let mut lits = *literals;
    for &code in cmds {
        let lit_len = usize::from(codebook::COMMAND_PACK[2 * usize::from(code)]);
        let total = usize::from(codebook::COMMAND_PACK[2 * usize::from(code) + 1]);
        let match_at = base + lit_len;
        let next = base + total;
        if lits.len() >= 16 {
            let lit_len = lit_len & 15;
            let literal = v128_load(load16(lits, 0)?);
            if SUB {
                let source = base.checked_sub(dist).ok_or(BAD)?;
                let sum = i8x16_add(v128_load(load16(out, source)?), literal);
                v128_store(store16(out, base)?, sum);
            } else {
                v128_store(store16(out, base)?, literal);
            }
            lits = &lits[lit_len..];
        } else {
            let (exact, rest) = slow_literal(lits, lit_len)?;
            if SUB && lit_len != 0 {
                let source = base.checked_sub(dist).ok_or(BAD)?;
                let (history, tail) = out.split_at_mut(base);
                let prediction = history.get(source..source + lit_len).ok_or(BAD)?;
                let dst = tail.get_mut(..lit_len).ok_or(BAD)?;
                for ((d, &p), &v) in dst.iter_mut().zip(prediction).zip(exact) {
                    *d = p.wrapping_add(v);
                }
            } else {
                let dst = out.get_mut(base..match_at).ok_or(BAD)?;
                dst.copy_from_slice(exact);
            }
            lits = rest;
        }

        let is_new = code >= codebook::FIRST_NEW;
        let selected = *off_slice.get(op).ok_or(BAD)? as usize;
        if is_new {
            dist = selected;
        }
        op += usize::from(is_new);

        let source = match_at.checked_sub(dist).ok_or(BAD)?;
        if !copy32_witnessed_wasm(t, out, match_at, source) {
            return Err(BAD);
        }
        base = next;
    }
    *at = base;
    *distance = dist;
    *offp = op;
    *literals = lits;
    Ok(())
}

#[cfg(feature = "simd")]
#[attune(wrap, import_intrinsics)]
fn refill_offsets_wasm(
    t: Wasm128Token,
    merger: &mut OffsetMergerV3<'_>,
    wide_buf: &mut [Box<[u8; WIDE_BUF_LEN]>; 3],
    off_buf: &mut [u32; OFF_BUF_LEN],
    off_pos: usize,
    off_len: usize,
    need: usize,
) -> u64 {
    let mut off_pos = off_pos;
    let mut off_len = off_len;
    let avail = off_len - off_pos;
    let want_more = need - avail;
    if off_len + want_more + 7 > OFF_CAP {
        if avail != 0 {
            off_buf.copy_within(off_pos..off_len, 0);
        }
        off_len = avail;
        off_pos = 0;
    }
    let written = advance_into_wasm(t, merger, wide_buf, &mut off_buf[off_len..], want_more);
    if written == usize::MAX {
        return u64::MAX;
    }
    off_len += written;
    if merger.is_done() {
        off_buf[off_len] = 0;
    }
    (off_pos as u64) | ((off_len as u64) << 32)
}

#[cfg(all(target_arch = "wasm32", feature = "simd"))]
#[allow(clippy::too_many_arguments)]
fn merge_and_run_wasm<const SUB: bool, const BATCH_CAP: usize>(
    t: Wasm128Token,
    planes: OffsetPlanes<'_>,
    commands: &[u8],
    literals: &[u8],
    literal_len: usize,
    out: &mut [u8],
    at: usize,
    end: usize,
    repeat: &mut usize,
    ws: &mut Workspace,
    stop: &impl Stop,
) -> Result<(), DecompressionError> {
    const {
        assert!(BATCH_CAP >= 1 && BATCH_CAP + 8 <= OFF_CAP);
    }
    let mut merger = OffsetMergerV3::new(planes)?;
    let total_offsets = merger.total();
    let (out, mut at, end) = command_window(out, at, end);
    let mut literals = literals;
    let literals_start = literals.len();
    let mut distance = *repeat;
    let mut remaining = commands;

    let off_buf = &mut *ws.off_buf;
    let wide_buf = &mut ws.wide_buf;
    let lit_pad = &mut *ws.lit_pad;
    let mut off_pos = 0usize;
    let mut off_len = 0usize;
    let mut consumed_offsets = 0usize;
    let mut lit_pad_filled = false;
    const MAX_COMMAND_OUT: usize = 15 + 32;

    while !remaining.is_empty() {
        stop.check()?;
        if at >= end {
            return Err(BAD);
        }
        let mut outer_want = ((end - at) / MAX_COMMAND_OUT + 1)
            .min(remaining.len())
            .min(4096);
        if outer_want < remaining.len() && outer_want >= CMD_WIN {
            outer_want &= !(CMD_WIN - 1);
        }

        let mut chunk = &remaining[..outer_want];
        while !chunk.is_empty() {
            let sub = chunk.len().min(BATCH_CAP);
            let rem_offsets = total_offsets - consumed_offsets;
            let need = sub.min(rem_offsets);
            if off_len - off_pos < need {
                let packed =
                    refill_offsets_wasm(t, &mut merger, wide_buf, off_buf, off_pos, off_len, need);
                if packed == u64::MAX {
                    return Err(BAD);
                }
                off_pos = packed as u32 as usize;
                off_len = (packed >> 32) as usize;
            }
            let mut sub_slice = &chunk[..sub];

            while sub_slice.len() >= CMD_WIN
                && distance >= PREFIX
                && end.saturating_sub(at) >= CMD_END_MARGIN
            {
                let rem_now = total_offsets - consumed_offsets;
                if off_pos + CMD_OFF_WIN > OFF_BUF_LEN {
                    let avail = off_len - off_pos;
                    if avail != 0 {
                        off_buf.copy_within(off_pos..off_len, 0);
                    }
                    off_len = avail;
                    off_pos = 0;
                }
                if off_len - off_pos < CMD_OFF_WIN {
                    let pad_end = (off_pos + CMD_OFF_WIN).min(OFF_BUF_LEN);
                    off_buf[off_len..pad_end].fill(PREFIX as u32);
                }
                let Some(cmd_arr) = sub_slice.first_chunk::<CMD_WIN>() else {
                    break;
                };
                let Some(off_arr) = off_buf
                    .get(off_pos..)
                    .and_then(|s| s.first_chunk::<CMD_OFF_WIN>())
                else {
                    break;
                };
                let lit_ref: &[u8; CMD_LIT_WIN] =
                    if let Some(l) = literals.first_chunk::<CMD_LIT_WIN>() {
                        l
                    } else {
                        let n = literals.len();
                        if !lit_pad_filled || n > 0 {
                            lit_pad[..n].copy_from_slice(literals);
                            if !lit_pad_filled {
                                lit_pad[n..].fill(0);
                                lit_pad_filled = true;
                            }
                        }
                        &*lit_pad
                    };
                let end_guard = end - CMD_END_MARGIN;
                macro_rules! run_tier {
                    ($w:expr) => {{
                        let wb = pick_win_base::<$w>(out.len(), at);
                        let (hist, rest) = out.split_at_mut(wb);
                        if let Some(win) = rest.first_chunk_mut::<$w>() {
                            run_cmd_window_wasm::<SUB, $w>(
                                t,
                                cmd_arr,
                                off_arr,
                                lit_ref,
                                hist,
                                win,
                                at - wb,
                                end_guard - wb,
                                distance,
                            )
                        } else {
                            break;
                        }
                    }};
                }
                let (dc, doff, dlit, dout, next_dist, ok) = if out.len() >= CMD_OUT_1M {
                    run_tier!(CMD_OUT_1M)
                } else if out.len() >= CMD_OUT_256K {
                    run_tier!(CMD_OUT_256K)
                } else if out.len() >= CMD_OUT_64K {
                    run_tier!(CMD_OUT_64K)
                } else if out.len() >= CMD_OUT_32K {
                    run_tier!(CMD_OUT_32K)
                } else {
                    break;
                };

                if dlit > literals.len() || doff > rem_now {
                    return Err(BAD);
                }
                literals = &literals[dlit..];
                at += dout;
                distance = next_dist;
                off_pos += doff;
                consumed_offsets += doff;
                sub_slice = &sub_slice[dc..];
                if !ok {
                    if sub_slice.is_empty() {
                        break;
                    }
                    let rem_step = total_offsets - consumed_offsets;
                    let mut offp = off_pos;
                    run_cmd_tail_wasm::<SUB>(
                        t,
                        &sub_slice[..1],
                        &off_buf[..=off_len],
                        &mut literals,
                        out,
                        &mut at,
                        &mut distance,
                        &mut offp,
                    )?;
                    let used = offp - off_pos;
                    if used > rem_step {
                        return Err(BAD);
                    }
                    off_pos = offp;
                    consumed_offsets += used;
                    sub_slice = &sub_slice[1..];
                } else if dc == 0 {
                    break;
                }
            }

            if !sub_slice.is_empty() {
                let rem_tail = total_offsets - consumed_offsets;
                let mut offp = off_pos;
                run_cmd_tail_wasm::<SUB>(
                    t,
                    sub_slice,
                    &off_buf[..=off_len],
                    &mut literals,
                    out,
                    &mut at,
                    &mut distance,
                    &mut offp,
                )?;
                let used = offp - off_pos;
                if used > rem_tail {
                    return Err(BAD);
                }
                consumed_offsets += used;
                off_pos = offp;
            }
            chunk = &chunk[sub..];
        }
        remaining = &remaining[outer_want..];
    }
    if at != end
        || literals_start - literals.len() != literal_len
        || consumed_offsets != total_offsets
        || !merger.is_done()
        || off_pos != off_len
    {
        return Err(BAD);
    }
    *repeat = distance;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn merge_and_run_commands<const SUB: bool>(
    planes: OffsetPlanes<'_>,
    commands: &[u8],
    literals: &[u8],
    literal_len: usize,
    out: &mut [u8],
    at: usize,
    end: usize,
    repeat: &mut usize,
    ws: &mut Workspace,
    stop: &impl Stop,
) -> Result<(), DecompressionError> {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "simd"))]
    if let Some(t) = X64V3Token::summon() {
        return merge_and_run_v3::<SUB, INTERLEAVE_BATCH>(
            t,
            planes,
            commands,
            literals,
            literal_len,
            out,
            at,
            end,
            repeat,
            ws,
            stop,
        );
    }
    #[cfg(all(target_arch = "aarch64", feature = "simd"))]
    if let Some(t) = NeonToken::summon() {
        return merge_and_run_neon::<SUB, INTERLEAVE_BATCH>(
            t,
            planes,
            commands,
            literals,
            literal_len,
            out,
            at,
            end,
            repeat,
            ws,
            stop,
        );
    }
    #[cfg(all(target_arch = "wasm32", feature = "simd"))]
    if let Some(t) = Wasm128Token::summon() {
        return merge_and_run_wasm::<SUB, INTERLEAVE_BATCH>(
            t,
            planes,
            commands,
            literals,
            literal_len,
            out,
            at,
            end,
            repeat,
            ws,
            stop,
        );
    }
    merge_and_run_scalar::<SUB, INTERLEAVE_BATCH>(
        planes,
        commands,
        literals,
        literal_len,
        out,
        at,
        end,
        repeat,
        ws,
        stop,
    )
}

#[cfg(all(
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64",
        target_arch = "wasm32"
    ),
    feature = "simd"
))]
const fn delta_rep_mask(stride: usize) -> [u8; 16] {
    let mut mask = [0u8; 16];
    let mut j = 0;
    while j < 16 {
        mask[j] = (16 - stride + (j % stride)) as u8;
        j += 1;
    }
    mask
}

#[cfg(feature = "simd")]
#[attune(wrap, import_intrinsics, inline(never))]
fn delta_restore_v3(_t: X64V3Token, out: &mut [u8], at: usize, stride: usize) {
    if stride == 0 || at < stride || at >= out.len() {
        return;
    }
    let rem = out.len() - at;
    if rem < 16 || at < 16 || stride > 32 || (stride > 16 && at < 32) {
        for i in at..out.len() {
            out[i] = out[i].wrapping_add(out[i - stride]);
        }
        return;
    }

    let Some(p1_chunk) = out.get(at - 16..at).and_then(|s| s.first_chunk::<16>()) else {
        return;
    };
    let mut prev1 = _mm_loadu_si128(p1_chunk);
    let mut prev2 = if stride > 16 {
        let Some(p2_chunk) = out
            .get(at - 32..at - 16)
            .and_then(|s| s.first_chunk::<16>())
        else {
            return;
        };
        _mm_loadu_si128(p2_chunk)
    } else {
        prev1
    };

    let (chunks, tail) = out[at..].as_chunks_mut::<16>();
    let tail_len = tail.len();

    macro_rules! run_short {
        ($s:expr; $($sh:literal),+) => {{
            const MASK: [u8; 16] = delta_rep_mask($s);
            let rep = _mm_loadu_si128(&MASK);
            for chunk in chunks {
                let mut x = _mm_loadu_si128(chunk);
                $(
                    x = _mm_add_epi8(x, _mm_slli_si128::<$sh>(x));
                )+
                let carry = _mm_shuffle_epi8(prev1, rep);
                x = _mm_add_epi8(x, carry);
                _mm_storeu_si128(chunk, x);
                prev1 = x;
            }
        }};
    }

    macro_rules! run_mid {
        ($align:literal) => {{
            for chunk in chunks {
                let p = _mm_alignr_epi8::<$align>(prev1, prev2);
                let x = _mm_add_epi8(_mm_loadu_si128(chunk), p);
                _mm_storeu_si128(chunk, x);
                prev2 = prev1;
                prev1 = x;
            }
        }};
    }

    match stride {
        1 => run_short!(1; 1, 2, 4, 8),
        2 => run_short!(2; 2, 4, 8),
        3 => run_short!(3; 3, 6, 12),
        4 => run_short!(4; 4, 8),
        5 => run_short!(5; 5, 10),
        6 => run_short!(6; 6, 12),
        7 => run_short!(7; 7, 14),
        8 => run_short!(8; 8),
        9 => run_short!(9; 9),
        10 => run_short!(10; 10),
        11 => run_short!(11; 11),
        12 => run_short!(12; 12),
        13 => run_short!(13; 13),
        14 => run_short!(14; 14),
        15 => run_short!(15; 15),
        16 => {
            for chunk in chunks {
                let x = _mm_add_epi8(_mm_loadu_si128(chunk), prev1);
                _mm_storeu_si128(chunk, x);
                prev1 = x;
            }
        }
        17 => run_mid!(15),
        18 => run_mid!(14),
        19 => run_mid!(13),
        20 => run_mid!(12),
        21 => run_mid!(11),
        22 => run_mid!(10),
        23 => run_mid!(9),
        24 => run_mid!(8),
        25 => run_mid!(7),
        26 => run_mid!(6),
        27 => run_mid!(5),
        28 => run_mid!(4),
        29 => run_mid!(3),
        30 => run_mid!(2),
        31 => run_mid!(1),
        32 => {
            for chunk in chunks {
                let x = _mm_add_epi8(_mm_loadu_si128(chunk), prev2);
                _mm_storeu_si128(chunk, x);
                prev2 = prev1;
                prev1 = x;
            }
        }
        _ => {}
    }

    let tail_start = out.len() - tail_len;
    for i in tail_start..out.len() {
        out[i] = out[i].wrapping_add(out[i - stride]);
    }
}

#[cfg(feature = "simd")]
#[attune(wrap, import_intrinsics, inline(never))]
fn delta_restore_neon(_t: NeonToken, out: &mut [u8], at: usize, stride: usize) {
    if stride == 0 || at < stride || at >= out.len() {
        return;
    }
    let rem = out.len() - at;
    if rem < 16 || stride > 32 || (stride > 16 && at < 32) {
        for i in at..out.len() {
            out[i] = out[i].wrapping_add(out[i - stride]);
        }
        return;
    }

    let mut prev1 = if stride < 16 {
        let mut carry = [0u8; 16];
        carry[16 - stride..].copy_from_slice(&out[at - stride..at]);
        vld1q_u8(&carry)
    } else {
        let Some(p1_chunk) = out.get(at - 16..at).and_then(|s| s.first_chunk::<16>()) else {
            return;
        };
        vld1q_u8(p1_chunk)
    };
    let mut prev2 = if stride > 16 {
        let Some(p2_chunk) = out
            .get(at - 32..at - 16)
            .and_then(|s| s.first_chunk::<16>())
        else {
            return;
        };
        vld1q_u8(p2_chunk)
    } else {
        prev1
    };

    let (chunks, tail) = out[at..].as_chunks_mut::<16>();
    let tail_len = tail.len();
    let zero = vdupq_n_u8(0);

    macro_rules! run_short {
        ($s:expr; $($sh:literal),+) => {{
            const MASK: [u8; 16] = delta_rep_mask($s);
            let rep = vld1q_u8(&MASK);
            for chunk in chunks {
                let mut x = vld1q_u8(chunk);
                $(
                    x = vaddq_u8(x, vextq_u8::<{ 16 - $sh }>(zero, x));
                )+
                let carry = vqtbl1q_u8(prev1, rep);
                x = vaddq_u8(x, carry);
                vst1q_u8(chunk, x);
                prev1 = x;
            }
        }};
    }

    macro_rules! run_mid {
        ($align:literal) => {{
            for chunk in chunks {
                let p = vextq_u8::<$align>(prev2, prev1);
                let x = vaddq_u8(vld1q_u8(chunk), p);
                vst1q_u8(chunk, x);
                prev2 = prev1;
                prev1 = x;
            }
        }};
    }

    match stride {
        1 => run_short!(1; 1, 2, 4, 8),
        2 => run_short!(2; 2, 4, 8),
        3 => run_short!(3; 3, 6, 12),
        4 => run_short!(4; 4, 8),
        5 => run_short!(5; 5, 10),
        6 => run_short!(6; 6, 12),
        7 => run_short!(7; 7, 14),
        8 => run_short!(8; 8),
        9 => run_short!(9; 9),
        10 => run_short!(10; 10),
        11 => run_short!(11; 11),
        12 => run_short!(12; 12),
        13 => run_short!(13; 13),
        14 => run_short!(14; 14),
        15 => run_short!(15; 15),
        16 => {
            for chunk in chunks {
                let x = vaddq_u8(vld1q_u8(chunk), prev1);
                vst1q_u8(chunk, x);
                prev1 = x;
            }
        }
        17 => run_mid!(15),
        18 => run_mid!(14),
        19 => run_mid!(13),
        20 => run_mid!(12),
        21 => run_mid!(11),
        22 => run_mid!(10),
        23 => run_mid!(9),
        24 => run_mid!(8),
        25 => run_mid!(7),
        26 => run_mid!(6),
        27 => run_mid!(5),
        28 => run_mid!(4),
        29 => run_mid!(3),
        30 => run_mid!(2),
        31 => run_mid!(1),
        32 => {
            for chunk in chunks {
                let x = vaddq_u8(vld1q_u8(chunk), prev2);
                vst1q_u8(chunk, x);
                prev2 = prev1;
                prev1 = x;
            }
        }
        _ => {}
    }

    let tail_start = out.len() - tail_len;
    for i in tail_start..out.len() {
        out[i] = out[i].wrapping_add(out[i - stride]);
    }
}

#[cfg(feature = "simd")]
#[attune(wrap, import_intrinsics, inline(never))]
fn delta_restore_wasm128(_t: Wasm128Token, out: &mut [u8], at: usize, stride: usize) {
    if stride == 0 || at < stride || at >= out.len() {
        return;
    }
    let rem = out.len() - at;
    if rem < 16 || stride > 32 || (stride > 16 && at < 32) {
        for i in at..out.len() {
            out[i] = out[i].wrapping_add(out[i - stride]);
        }
        return;
    }

    let mut prev1 = if stride < 16 {
        let mut carry = [0u8; 16];
        carry[16 - stride..].copy_from_slice(&out[at - stride..at]);
        v128_load(&carry)
    } else {
        let Some(p1_chunk) = out.get(at - 16..at).and_then(|s| s.first_chunk::<16>()) else {
            return;
        };
        v128_load(p1_chunk)
    };
    let mut prev2 = if stride > 16 {
        let Some(p2_chunk) = out
            .get(at - 32..at - 16)
            .and_then(|s| s.first_chunk::<16>())
        else {
            return;
        };
        v128_load(p2_chunk)
    } else {
        prev1
    };

    let (chunks, tail) = out[at..].as_chunks_mut::<16>();
    let tail_len = tail.len();
    let zero = i8x16_splat(0);

    macro_rules! wasm_ext {
        ($lo:expr, $hi:expr, 1) => {
            u8x16_shuffle::<1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16>($lo, $hi)
        };
        ($lo:expr, $hi:expr, 2) => {
            u8x16_shuffle::<2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17>($lo, $hi)
        };
        ($lo:expr, $hi:expr, 3) => {
            u8x16_shuffle::<3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18>($lo, $hi)
        };
        ($lo:expr, $hi:expr, 4) => {
            u8x16_shuffle::<4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19>($lo, $hi)
        };
        ($lo:expr, $hi:expr, 5) => {
            u8x16_shuffle::<5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20>($lo, $hi)
        };
        ($lo:expr, $hi:expr, 6) => {
            u8x16_shuffle::<6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21>($lo, $hi)
        };
        ($lo:expr, $hi:expr, 7) => {
            u8x16_shuffle::<7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22>($lo, $hi)
        };
        ($lo:expr, $hi:expr, 8) => {
            u8x16_shuffle::<8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23>($lo, $hi)
        };
        ($lo:expr, $hi:expr, 9) => {
            u8x16_shuffle::<9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24>($lo, $hi)
        };
        ($lo:expr, $hi:expr, 10) => {
            u8x16_shuffle::<10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25>(
                $lo, $hi,
            )
        };
        ($lo:expr, $hi:expr, 11) => {
            u8x16_shuffle::<11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26>(
                $lo, $hi,
            )
        };
        ($lo:expr, $hi:expr, 12) => {
            u8x16_shuffle::<12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27>(
                $lo, $hi,
            )
        };
        ($lo:expr, $hi:expr, 13) => {
            u8x16_shuffle::<13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28>(
                $lo, $hi,
            )
        };
        ($lo:expr, $hi:expr, 14) => {
            u8x16_shuffle::<14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29>(
                $lo, $hi,
            )
        };
        ($lo:expr, $hi:expr, 15) => {
            u8x16_shuffle::<15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30>(
                $lo, $hi,
            )
        };
    }

    macro_rules! run_short {
        ($s:expr; $($ext_n:tt),+) => {{
            const MASK: [u8; 16] = delta_rep_mask($s);
            let rep = v128_load(&MASK);
            for chunk in chunks {
                let mut x = v128_load(chunk);
                $(
                    x = i8x16_add(x, wasm_ext!(zero, x, $ext_n));
                )+
                let carry = u8x16_swizzle(prev1, rep);
                x = i8x16_add(x, carry);
                v128_store(chunk, x);
                prev1 = x;
            }
        }};
    }

    macro_rules! run_mid {
        ($align:tt) => {{
            for chunk in chunks {
                let p = wasm_ext!(prev2, prev1, $align);
                let x = i8x16_add(v128_load(chunk), p);
                v128_store(chunk, x);
                prev2 = prev1;
                prev1 = x;
            }
        }};
    }

    match stride {
        // Each shift `sh` uses `ext_n = 16 - sh` on `(zero, x)`.
        1 => run_short!(1; 15, 14, 12, 8),
        2 => run_short!(2; 14, 12, 8),
        3 => run_short!(3; 13, 10, 4),
        4 => run_short!(4; 12, 8),
        5 => run_short!(5; 11, 6),
        6 => run_short!(6; 10, 4),
        7 => run_short!(7; 9, 2),
        8 => run_short!(8; 8),
        9 => run_short!(9; 7),
        10 => run_short!(10; 6),
        11 => run_short!(11; 5),
        12 => run_short!(12; 4),
        13 => run_short!(13; 3),
        14 => run_short!(14; 2),
        15 => run_short!(15; 1),
        16 => {
            for chunk in chunks {
                let x = i8x16_add(v128_load(chunk), prev1);
                v128_store(chunk, x);
                prev1 = x;
            }
        }
        17 => run_mid!(15),
        18 => run_mid!(14),
        19 => run_mid!(13),
        20 => run_mid!(12),
        21 => run_mid!(11),
        22 => run_mid!(10),
        23 => run_mid!(9),
        24 => run_mid!(8),
        25 => run_mid!(7),
        26 => run_mid!(6),
        27 => run_mid!(5),
        28 => run_mid!(4),
        29 => run_mid!(3),
        30 => run_mid!(2),
        31 => run_mid!(1),
        32 => {
            for chunk in chunks {
                let x = i8x16_add(v128_load(chunk), prev2);
                v128_store(chunk, x);
                prev2 = prev1;
                prev1 = x;
            }
        }
        _ => {}
    }

    let tail_start = out.len() - tail_len;
    for i in tail_start..out.len() {
        out[i] = out[i].wrapping_add(out[i - stride]);
    }
}

// entropy_safe_dimpl.h:280-299. Strides of at least 16 permit disjoint
// 16-byte vector additions; shorter strides use ascending bytewise addition.
#[cfg(feature = "simd")]
#[attune(_*_t, define(u8x16))]
fn delta_restore_cell(token: Token, out: &mut [u8], at: usize, stride: usize) {
    if stride == 0 || at < stride || at > out.len() {
        return;
    }
    let mut at = at;
    if stride >= 16 {
        while out.len() - at >= 16 {
            let (history, tail) = out.split_at_mut(at);
            let Some(previous) = history
                .get(at - stride..)
                .and_then(|s| s.first_chunk::<16>())
            else {
                break;
            };
            let Some(current) = tail.first_chunk_mut::<16>() else {
                break;
            };
            (u8x16::load_t(token, current) + u8x16::load_t(token, previous)).store(current);
            at += 16;
        }
    }
    for i in at..out.len() {
        out[i] = out[i].wrapping_add(out[i - stride]);
    }
}

pub(crate) fn delta_restore(out: &mut [u8], at: usize, stride: usize) {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "simd"))]
    if let Some(t) = X64V3Token::summon()
        && stride <= 32
    {
        delta_restore_v3(t, out, at, stride);
        return;
    }
    #[cfg(all(target_arch = "aarch64", feature = "simd"))]
    if let Some(t) = NeonToken::summon()
        && stride <= 32
    {
        delta_restore_neon(t, out, at, stride);
        return;
    }
    #[cfg(all(target_arch = "wasm32", feature = "simd"))]
    if let Some(t) = Wasm128Token::summon()
        && stride <= 32
    {
        delta_restore_wasm128(t, out, at, stride);
        return;
    }
    #[cfg(feature = "simd")]
    {
        attuned!(delta_restore_cell(out, at, stride));
    }
    #[cfg(not(feature = "simd"))]
    {
        if stride == 0 || at < stride || at > out.len() {
            return;
        }
        for i in at..out.len() {
            out[i] = out[i].wrapping_add(out[i - stride]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::{vec, vec::Vec};
    use enough::Unstoppable;

    fn flags(bits: usize, ones: usize) -> Vec<u8> {
        let mut out = vec![0_u8; bits.div_ceil(8)];
        for i in 0..bits {
            let bit = (i + 1) * ones / bits - i * ones / bits;
            out[i / 8] |= (bit as u8) << (i % 8);
        }
        out
    }

    fn plane(len: usize, seed: u8) -> (Vec<u8>, Vec<u8>) {
        let exact: Vec<u8> = (0..len)
            .map(|i| seed.wrapping_mul(31).wrapping_add((i * 17) as u8))
            .collect();
        let mut extended = exact.clone();
        extended.resize(len + 32, 0);
        for (i, slot) in extended.iter_mut().enumerate().skip(len) {
            *slot = (0x40 + i) as u8;
        }
        (exact, extended)
    }

    fn random_flags(bits: usize, ones: usize, mut state: u64) -> Vec<u8> {
        let mut out = vec![0_u8; bits.div_ceil(8)];
        let mut set = 0_usize;
        for i in 0..bits {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bit = ((state >> 33) as usize) < (usize::MAX / 2);
            if bit && set < ones {
                out[i / 8] |= 1 << (i % 8);
                set += 1;
            }
        }
        for i in (0..bits).rev() {
            if set == ones {
                break;
            }
            if out[i / 8] & (1 << (i % 8)) == 0 {
                out[i / 8] |= 1 << (i % 8);
                set += 1;
            }
        }
        if set > ones {
            for i in 0..bits {
                if set == ones {
                    break;
                }
                if out[i / 8] & (1 << (i % 8)) != 0 {
                    out[i / 8] &= !(1 << (i % 8));
                    set -= 1;
                }
            }
        }
        out
    }

    #[test]
    fn vector_merge_matches_scalar_on_flag_boundaries() {
        for &(count1, count2, count3) in &[
            (0_usize, 0_usize, 0_usize),
            (1, 0, 0),
            (0, 1, 0),
            (0, 0, 1),
            (7, 5, 3),
            (8, 8, 8),
            (9, 8, 7),
            (37, 29, 17),
            (64, 31, 65),
            (131, 97, 53),
            (32, 18153, 1178),
        ] {
            let wide = count2 + count3;
            let count = count1 + wide;
            let (low1, xlow1) = plane(count1, 3);
            let (low2, xlow2) = plane(count2, 5);
            let (high2, xhigh2) = plane(count2, 7);
            let (low3, xlow3) = plane(count3, 11);
            let (mid3, xmid3) = plane(count3, 13);
            let (high3, xhigh3) = plane(count3, 17);
            let f1 = flags(count, wide);
            let f2 = flags(wide, count3);
            let exact = [
                &low1[..],
                &low2[..],
                &high2[..],
                &low3[..],
                &mid3[..],
                &high3[..],
                &f1[..],
                &f2[..],
            ];
            let extended = [
                &xlow1[..],
                &xlow2[..],
                &xhigh2[..],
                &xlow3[..],
                &xmid3[..],
                &xhigh3[..],
            ];
            let mut expected = vec![0_u32; count + 1];
            let mut actual = vec![0_u32; count + 1];
            merge_offsets_scalar(exact, &mut expected, &Unstoppable).unwrap();
            merge_offsets(exact, extended, &mut actual).unwrap();
            assert_eq!(
                actual, expected,
                "counts o1={count1} o2={count2} o3={count3}"
            );
        }
    }

    #[test]
    fn vector_merge_matches_scalar_on_clustered_flags() {
        for seed in 1..40_u64 {
            let count1 = 1 + ((seed * 37) % 173) as usize;
            let count2 = 1 + ((seed * 91) % 2901) as usize;
            let count3 = 1 + ((seed * 53) % 719) as usize;
            let wide = count2 + count3;
            let count = count1 + wide;
            let (low1, xlow1) = plane(count1, 3);
            let (low2, xlow2) = plane(count2, 5);
            let (high2, xhigh2) = plane(count2, 7);
            let (low3, xlow3) = plane(count3, 11);
            let (mid3, xmid3) = plane(count3, 13);
            let (high3, xhigh3) = plane(count3, 17);
            let f1 = random_flags(count, wide, seed * 0x1234567);
            let f2 = random_flags(wide, count3, seed * 0x7654321);
            let exact = [
                &low1[..],
                &low2[..],
                &high2[..],
                &low3[..],
                &mid3[..],
                &high3[..],
                &f1[..],
                &f2[..],
            ];
            let extended = [
                &xlow1[..],
                &xlow2[..],
                &xhigh2[..],
                &xlow3[..],
                &xmid3[..],
                &xhigh3[..],
            ];
            let mut expected = vec![0_u32; count + 1];
            let mut actual = vec![0_u32; count + 1];
            merge_offsets_scalar(exact, &mut expected, &Unstoppable).unwrap();
            merge_offsets(exact, extended, &mut actual).unwrap();
            assert_eq!(
                actual, expected,
                "seed {seed} counts {count1}/{count2}/{count3}"
            );
        }
    }

    #[test]
    fn stepped_mergers_match_scalar_oracle_at_arbitrary_step_sizes() {
        let cases = [
            (0_usize, 0_usize, 0_usize),
            (1, 0, 0),
            (0, 1, 0),
            (0, 0, 1),
            (7, 5, 3),
            (8, 8, 8),
            (9, 8, 7),
            (37, 29, 17),
            (300, 0, 0),
            (0, 300, 0),
            (0, 0, 300),
            (131, 97, 53),
            (25, 400, 310),
            (300, 600, 500),
        ];
        let fixed_steps = [
            1_usize, 2, 3, 5, 7, 8, 9, 13, 16, 17, 31, 32, 33, 63, 64, 65, 255, 256, 257, 512,
        ];
        for (case_idx, &(count1, count2, count3)) in cases.iter().enumerate() {
            let wide = count2 + count3;
            let count = count1 + wide;
            let (low1, xlow1) = plane(count1, 3 + case_idx as u8);
            let (low2, xlow2) = plane(count2, 5 + case_idx as u8);
            let (high2, xhigh2) = plane(count2, 7 + case_idx as u8);
            let (low3, xlow3) = plane(count3, 11 + case_idx as u8);
            let (mid3, xmid3) = plane(count3, 13 + case_idx as u8);
            let (high3, xhigh3) = plane(count3, 17 + case_idx as u8);
            let f1 = random_flags(count, wide, (case_idx as u64 + 1) * 0x9e37_79b9);
            let f2 = random_flags(wide, count3, (case_idx as u64 + 1) * 0x85eb_ca6b);
            let exact = [
                &low1[..],
                &low2[..],
                &high2[..],
                &low3[..],
                &mid3[..],
                &high3[..],
                &f1[..],
                &f2[..],
            ];
            let extended = [
                &xlow1[..],
                &xlow2[..],
                &xhigh2[..],
                &xlow3[..],
                &xmid3[..],
                &xhigh3[..],
            ];
            #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), feature = "simd"))]
            let planes = OffsetPlanes { exact, extended };
            #[cfg(not(all(
                any(target_arch = "x86_64", target_arch = "aarch64"),
                feature = "simd"
            )))]
            let _ = extended;
            let mut expected = vec![0_u32; count + 1];
            merge_offsets_scalar(exact, &mut expected, &Unstoppable).unwrap();

            for &step in &fixed_steps {
                let mut m_scalar = OffsetMergerScalar::new(exact).unwrap();
                let mut out_scalar = vec![0_u32; count + 1];
                let mut pos = 0;
                while !m_scalar.is_done() {
                    let n = m_scalar
                        .advance_into(&mut out_scalar[pos..count], step)
                        .unwrap();
                    assert!(n > 0);
                    pos += n;
                }
                assert_eq!(pos, count);
                assert_eq!(out_scalar, expected);

                #[cfg(all(target_arch = "x86_64", feature = "simd"))]
                if let Some(t) = X64V3Token::summon() {
                    let mut out_v3 = vec![0xdead_beef_u32; count + 1];
                    merge_offsets_via_stepped_v3(t, planes, &mut out_v3, step).unwrap();
                    assert_eq!(out_v3, expected);
                }

                #[cfg(all(target_arch = "aarch64", feature = "simd"))]
                if let Some(t) = NeonToken::summon() {
                    let mut out_neon = vec![0xdead_beef_u32; count + 1];
                    merge_offsets_via_stepped_neon(t, planes, &mut out_neon, step).unwrap();
                    assert_eq!(out_neon, expected);
                }
            }
        }
    }

    struct SyntheticBlock {
        history_len: usize,
        block_end: usize,
        commands: Vec<u8>,
        literals: Vec<u8>,
        literal_len: usize,
        low1: Vec<u8>,
        low2: Vec<u8>,
        high2: Vec<u8>,
        low3: Vec<u8>,
        mid3: Vec<u8>,
        high3: Vec<u8>,
        xlow1: Vec<u8>,
        xlow2: Vec<u8>,
        xhigh2: Vec<u8>,
        xlow3: Vec<u8>,
        xmid3: Vec<u8>,
        xhigh3: Vec<u8>,
        f1: Vec<u8>,
        f2: Vec<u8>,
        init_repeat: usize,
    }

    impl SyntheticBlock {
        fn build(
            history_len: usize,
            cmd_count: usize,
            distances: &[usize],
            repeat_ratio_mod: usize,
            seed: u64,
        ) -> Self {
            let mut rng = seed | 1;
            let mut next = || {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (rng >> 33) as usize
            };
            let mut commands = Vec::with_capacity(cmd_count);
            let mut literal_len = 0usize;
            let mut total_out = 0usize;
            let mut chosen_dists = Vec::new();
            for i in 0..cmd_count {
                let make_new = !distances.is_empty()
                    && (repeat_ratio_mod == 0 || (next() % repeat_ratio_mod) != 0);
                let code = if make_new {
                    let c = codebook::FIRST_NEW
                        + (next() % (256 - usize::from(codebook::FIRST_NEW))) as u8;
                    let d = distances[(i + next()) % distances.len()];
                    chosen_dists.push(d);
                    c
                } else {
                    (next() % usize::from(codebook::FIRST_NEW)) as u8
                };
                literal_len += usize::from(codebook::COMMAND_PACK[2 * usize::from(code)]);
                total_out += usize::from(codebook::COMMAND_PACK[2 * usize::from(code) + 1]);
                commands.push(code);
            }

            let mut low1 = Vec::new();
            let mut low2 = Vec::new();
            let mut high2 = Vec::new();
            let mut low3 = Vec::new();
            let mut mid3 = Vec::new();
            let mut high3 = Vec::new();
            let mut f1 = vec![0_u8; chosen_dists.len().div_ceil(8)];
            let mut wide_bits = Vec::new();
            for (idx, &d) in chosen_dists.iter().enumerate() {
                let v = d - PREFIX;
                if v < 256 {
                    low1.push(v as u8);
                } else {
                    f1[idx / 8] |= 1 << (idx % 8);
                    if v < 65536 {
                        wide_bits.push(false);
                        low2.push((v & 0xff) as u8);
                        high2.push(((v >> 8) & 0xff) as u8);
                    } else {
                        wide_bits.push(true);
                        low3.push((v & 0xff) as u8);
                        mid3.push(((v >> 8) & 0xff) as u8);
                        high3.push(((v >> 16) & 0xff) as u8);
                    }
                }
            }
            let mut f2 = vec![0_u8; wide_bits.len().div_ceil(8)];
            for (idx, &is3) in wide_bits.iter().enumerate() {
                if is3 {
                    f2[idx / 8] |= 1 << (idx % 8);
                }
            }

            let pad_ext = |src: &[u8]| {
                let mut v = src.to_vec();
                v.resize(src.len() + 32, 0xaa);
                v
            };
            let lit_padded = literal_len + 15 * cmd_count + 16;
            let mut literals = Vec::with_capacity(lit_padded);
            for i in 0..lit_padded {
                literals.push(((i * 37 + seed as usize) & 0xff) as u8);
            }
            Self {
                history_len,
                block_end: history_len + total_out,
                commands,
                literals,
                literal_len,
                xlow1: pad_ext(&low1),
                xlow2: pad_ext(&low2),
                xhigh2: pad_ext(&high2),
                xlow3: pad_ext(&low3),
                xmid3: pad_ext(&mid3),
                xhigh3: pad_ext(&high3),
                low1,
                low2,
                high2,
                low3,
                mid3,
                high3,
                f1,
                f2,
                init_repeat: PREFIX,
            }
        }

        fn planes(&self) -> OffsetPlanes<'_> {
            OffsetPlanes {
                exact: [
                    &self.low1,
                    &self.low2,
                    &self.high2,
                    &self.low3,
                    &self.mid3,
                    &self.high3,
                    &self.f1,
                    &self.f2,
                ],
                extended: [
                    &self.xlow1,
                    &self.xlow2,
                    &self.xhigh2,
                    &self.xlow3,
                    &self.xmid3,
                    &self.xhigh3,
                ],
            }
        }

        fn make_out(&self) -> Vec<u8> {
            let mut out = vec![0x5a_u8; self.block_end + SUFFIX];
            for (i, byte) in out[..self.history_len].iter_mut().enumerate() {
                *byte = ((i * 19) ^ (i >> 7)) as u8;
            }
            out
        }
    }

    fn verify_block_against_oracle<const SUB: bool>(
        blk: &SyntheticBlock,
        override_lit_len: Option<usize>,
        override_end: Option<usize>,
        override_lits: Option<&[u8]>,
        override_repeat: Option<usize>,
    ) {
        let lit_len = override_lit_len.unwrap_or(blk.literal_len);
        let end = override_end.unwrap_or(blk.block_end);
        let lits = override_lits.unwrap_or(&blk.literals);
        let init_rep = override_repeat.unwrap_or(blk.init_repeat);
        let count = blk.low1.len() + blk.low2.len() + blk.low3.len();

        let mut oracle_offsets = vec![0_u32; count + 1];
        merge_offsets_scalar(blk.planes().exact, &mut oracle_offsets, &Unstoppable).unwrap();
        let mut oracle_out = blk.make_out();
        let mut oracle_rep = init_rep;
        let oracle_res = run_commands_scalar::<SUB>(
            &blk.commands,
            lits,
            lit_len,
            &oracle_offsets,
            &mut oracle_out,
            blk.history_len,
            end,
            &mut oracle_rep,
            &Unstoppable,
        );

        let check_one = |actual_res: Result<(), DecompressionError>,
                         actual_out: &[u8],
                         actual_rep: usize,
                         label: &str| {
            assert_eq!(
                actual_res.is_ok(),
                oracle_res.is_ok(),
                "{label} result mismatch: actual={actual_res:?} oracle={oracle_res:?}"
            );
            if oracle_res.is_ok() {
                assert_eq!(actual_rep, oracle_rep, "{label} repeat mismatch");
                assert_eq!(
                    &actual_out[..end],
                    &oracle_out[..end],
                    "{label} output mismatch"
                );
            }
        };

        let mut ws = Workspace::try_new().unwrap();
        let mut out = blk.make_out();
        let mut rep = init_rep;
        let res = merge_and_run_commands::<SUB>(
            blk.planes(),
            &blk.commands,
            lits,
            lit_len,
            &mut out,
            blk.history_len,
            end,
            &mut rep,
            &mut ws,
            &Unstoppable,
        );
        check_one(res, &out, rep, "dispatched");

        macro_rules! check_batch_cap {
            ($cap:literal) => {{
                let mut out_s = blk.make_out();
                let mut rep_s = init_rep;
                let res_s = merge_and_run_scalar::<SUB, $cap>(
                    blk.planes(),
                    &blk.commands,
                    lits,
                    lit_len,
                    &mut out_s,
                    blk.history_len,
                    end,
                    &mut rep_s,
                    &mut ws,
                    &Unstoppable,
                );
                check_one(res_s, &out_s, rep_s, concat!("scalar-", stringify!($cap)));

                #[cfg(all(target_arch = "x86_64", feature = "simd"))]
                if let Some(t) = X64V3Token::summon() {
                    let mut out_v = blk.make_out();
                    let mut rep_v = init_rep;
                    let res_v = merge_and_run_v3::<SUB, $cap>(
                        t,
                        blk.planes(),
                        &blk.commands,
                        lits,
                        lit_len,
                        &mut out_v,
                        blk.history_len,
                        end,
                        &mut rep_v,
                        &mut ws,
                        &Unstoppable,
                    );
                    check_one(res_v, &out_v, rep_v, concat!("v3-", stringify!($cap)));
                }

                #[cfg(all(target_arch = "aarch64", feature = "simd"))]
                if let Some(t) = NeonToken::summon() {
                    let mut out_n = blk.make_out();
                    let mut rep_n = init_rep;
                    let res_n = merge_and_run_neon::<SUB, $cap>(
                        t,
                        blk.planes(),
                        &blk.commands,
                        lits,
                        lit_len,
                        &mut out_n,
                        blk.history_len,
                        end,
                        &mut rep_n,
                        &mut ws,
                        &Unstoppable,
                    );
                    check_one(res_n, &out_n, rep_n, concat!("neon-", stringify!($cap)));
                }
            }};
        }
        check_batch_cap!(1);
        check_batch_cap!(7);
        check_batch_cap!(8);
        check_batch_cap!(16);
        check_batch_cap!(64);
        check_batch_cap!(256);
        check_batch_cap!(512);
        check_batch_cap!(1024);
    }

    #[test]
    fn interleaved_merge_and_run_matches_sequential_oracle_on_all_tiers() {
        let blocks = [
            SyntheticBlock::build(128, 80, &[], 0, 11),
            SyntheticBlock::build(512, 160, &[32, 33, 64, 127, 255, 287], 3, 23),
            SyntheticBlock::build(4096, 200, &[300, 512, 1024, 3900], 2, 37),
            SyntheticBlock::build(70_000, 120, &[65_568, 66_000, 69_000], 2, 53),
            SyntheticBlock::build(
                72_000,
                2400,
                &[32, 48, 287, 300, 1024, 20_000, 65_568, 70_000],
                4,
                79,
            ),
        ];

        let run_checks = || {
            for blk in &blocks {
                verify_block_against_oracle::<false>(blk, None, None, None, None);
                verify_block_against_oracle::<true>(blk, None, None, None, None);
            }

            let bad_match = SyntheticBlock::build(64, 40, &[32, 200], 2, 91);
            verify_block_against_oracle::<false>(&bad_match, None, None, None, None);
            verify_block_against_oracle::<true>(&bad_match, None, None, None, None);

            let valid = &blocks[1];
            verify_block_against_oracle::<true>(valid, None, None, None, Some(1024));
            verify_block_against_oracle::<false>(
                valid,
                Some(valid.literal_len + 1),
                None,
                None,
                None,
            );
            verify_block_against_oracle::<false>(
                valid,
                None,
                Some(valid.history_len + 8),
                None,
                None,
            );
            verify_block_against_oracle::<false>(
                valid,
                None,
                Some(valid.block_end + 4),
                None,
                None,
            );
            #[cfg(any(not(feature = "__unchecked"), feature = "forbid-unsafe"))]
            if valid.literal_len > 4 {
                verify_block_against_oracle::<false>(
                    valid,
                    None,
                    None,
                    Some(&valid.literals[..valid.literal_len - 4]),
                    None,
                );
            }
        };

        #[cfg(all(feature = "simd", feature = "std"))]
        {
            let report = archmage::testing::for_each_token_permutation(
                archmage::testing::CompileTimePolicy::Warn,
                |_perm| run_checks(),
            );
            assert!(report.permutations_run >= 1);
        }
        #[cfg(not(all(feature = "simd", feature = "std")))]
        run_checks();
    }

    #[test]
    fn delta_tiers_agree_at_every_stride() {
        let input: Vec<u8> = (0..139).map(|i| (17 * i) as u8).collect();
        let check_all = || {
            for stride in 1..=PREFIX {
                for start in [PREFIX, PREFIX + 3] {
                    let mut expected = input.clone();
                    for i in start..expected.len() {
                        expected[i] = expected[i].wrapping_add(expected[i - stride]);
                    }
                    let mut out = input.clone();
                    delta_restore(&mut out, start, stride);
                    assert_eq!(out, expected, "stride {stride} start {start}");
                }
            }
        };

        #[cfg(all(feature = "simd", feature = "std"))]
        {
            let report = archmage::testing::for_each_token_permutation(
                archmage::testing::CompileTimePolicy::Warn,
                |_perm| check_all(),
            );
            assert!(report.permutations_run >= 1);
        }
        #[cfg(not(all(feature = "simd", feature = "std")))]
        check_all();
    }

    #[test]
    fn delta_restore_edge_starts_and_lengths() {
        let check_edges = || {
            for stride in 1..=33 {
                let starts = [stride, stride + 1, 15, 16, 17, 31, 32, 33];
                let tails = [0usize, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129];
                for start in starts {
                    if start < stride {
                        continue;
                    }
                    for tail in tails {
                        let len = start + tail;
                        let input: Vec<u8> = (0..len)
                            .map(|i| (i.wrapping_mul(37) ^ (stride * 13) ^ (i >> 3)) as u8)
                            .collect();
                        let mut expected = input.clone();
                        for i in start..expected.len() {
                            expected[i] = expected[i].wrapping_add(expected[i - stride]);
                        }
                        let mut actual = input;
                        delta_restore(&mut actual, start, stride);
                        assert_eq!(
                            actual, expected,
                            "stride {stride} start {start} tail {tail}"
                        );
                    }
                }
            }
        };

        #[cfg(all(feature = "simd", feature = "std"))]
        {
            let report = archmage::testing::for_each_token_permutation(
                archmage::testing::CompileTimePolicy::Warn,
                |_perm| check_edges(),
            );
            assert!(report.permutations_run >= 1);
        }
        #[cfg(not(all(feature = "simd", feature = "std")))]
        check_edges();
    }

    #[test]
    fn count_new_commands_tiers_agree() {
        let check = || {
            for &len in &[
                0usize, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 4079, 4080, 4081, 4096, 8500,
            ] {
                let data: Vec<u8> = (0..len).map(|i| ((i * 73 + 19) ^ (i >> 4)) as u8).collect();
                let expected = count_new_commands_scalar(&data, &Unstoppable).unwrap();
                let actual = count_new_commands(&data, &Unstoppable).unwrap();
                assert_eq!(actual, expected, "len {len}");
                let all_new = vec![codebook::FIRST_NEW; len];
                assert_eq!(count_new_commands(&all_new, &Unstoppable).unwrap(), len);
                let all_old = vec![codebook::FIRST_NEW - 1; len];
                assert_eq!(count_new_commands(&all_old, &Unstoppable).unwrap(), 0);
            }
        };

        #[cfg(all(feature = "simd", feature = "std"))]
        {
            let report = archmage::testing::for_each_token_permutation(
                archmage::testing::CompileTimePolicy::Warn,
                |_perm| check(),
            );
            assert!(report.permutations_run >= 1);
        }
        #[cfg(not(all(feature = "simd", feature = "std")))]
        check();
    }
}

#[cfg(all(
    test,
    target_arch = "x86_64",
    feature = "simd",
    feature = "__asm-commands",
    not(feature = "forbid-unsafe")
))]
mod asm_proof {
    use super::*;
    use alloc::{vec, vec::Vec};
    use enough::Unstoppable;

    const NEW: u8 = codebook::FIRST_NEW;

    struct Ref {
        dst: usize,
        litp: usize,
        offidx: usize,
        distance: usize,
        err: bool,
    }

    fn ref_command<const SUB: bool>(
        st: &mut Ref,
        cmd: u8,
        out: &mut [u8],
        base: usize,
        lits: &[u8],
        offsets: &[u32],
    ) {
        if st.err {
            return;
        }
        let pair = codebook::COMMAND_PACK16[usize::from(cmd)];
        let lit_len = usize::from(pair as u8);
        let total = usize::from(pair >> 8);
        let pre = st.distance;
        if SUB {
            if st.dst < base + pre {
                st.err = true;
                return;
            }
            for i in 0..16 {
                let v = lits[st.litp + i].wrapping_add(out[st.dst + i - pre]);
                out[st.dst + i] = v;
            }
        } else {
            for i in 0..16 {
                out[st.dst + i] = lits[st.litp + i];
            }
        }
        st.litp += lit_len;
        let candidate = offsets[st.offidx] as usize;
        let is_new = cmd >= NEW;
        if is_new {
            st.distance = candidate;
            st.offidx += 1;
        }
        let match_dst = st.dst + lit_len;
        if match_dst < st.distance {
            st.err = true;
            return;
        }
        let source = match_dst - st.distance;
        if source < base {
            st.err = true;
            return;
        }
        for i in 0..32 {
            out[match_dst + i] = out[source + i];
        }
        st.dst += total;
    }

    fn fill(seed: u8, len: usize) -> Vec<u8> {
        let mut v = Vec::with_capacity(len);
        let mut x = seed;
        for _ in 0..len {
            x = x.wrapping_mul(109).wrapping_add(61);
            v.push(x);
        }
        v
    }

    fn check_case<const SUB: bool>(cmds: &[u8], dist0: usize, pos: usize, seed: u8) {
        let outlen = 1024;
        let mut out_kernel = fill(seed, outlen + 64);
        let mut out_ref = out_kernel.clone();
        let lits = fill(seed ^ 0x55, 512 + 16);
        let mut offsets: Vec<u32> = vec![dist0 as u32];
        for i in 1..34 {
            offsets.push(
                [
                    32,
                    47,
                    64,
                    33,
                    128,
                    40,
                    (dist0 as u32).saturating_add(3),
                    36,
                ][i % 8],
            );
        }

        let mut st = Ref {
            dst: pos,
            litp: 0,
            offidx: 1,
            distance: dist0,
            err: false,
        };
        for &c in cmds {
            ref_command::<SUB>(&mut st, c, &mut out_ref, 0, &lits, &offsets);
        }

        let base = out_kernel.as_mut_ptr();
        let mut params = CommandBatch {
            cmdp: cmds.as_ptr(),
            cmd_end: unsafe { cmds.as_ptr().add(cmds.len()) },
            unroll_end: unsafe { cmds.as_ptr().add(cmds.len() & !3) },
            dst: unsafe { base.add(pos) },
            litp: lits.as_ptr(),
            offidx: 1,
            offbase: offsets.as_ptr(),
            nd: (dist0 as isize).wrapping_neg() as i64,
            table: codebook::COMMAND_PACK16.as_ptr(),
            start: base,
        };
        let err = unsafe {
            if SUB {
                commands_batch_sub_naked(&mut params)
            } else {
                commands_batch_naked(&mut params)
            }
        };

        let kerr = err != 0;
        assert_eq!(kerr, st.err);
        if st.err {
            return;
        }
        let kdst = unsafe { params.dst.offset_from(base) } as usize;
        assert_eq!(kdst, st.dst);
        assert_eq!(
            unsafe { params.litp.offset_from(lits.as_ptr()) } as usize,
            st.litp
        );
        assert_eq!(params.offidx as usize, st.offidx);
        assert_eq!((params.nd as isize).wrapping_neg() as usize, st.distance);
        assert_eq!(out_kernel[..outlen + 32], out_ref[..outlen + 32]);
    }

    #[test]
    fn naked_matches_reference_exhaustive_single_commands() {
        for sub in [false, true] {
            for cmd in 0..=255_u8 {
                for &dist0 in &[32_usize, 64, 200] {
                    for &pos in &[300_usize, 500] {
                        for &seed in &[3_u8, 199] {
                            if sub {
                                check_case::<true>(&[cmd], dist0, pos, seed);
                            } else {
                                check_case::<false>(&[cmd], dist0, pos, seed);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn naked_matches_reference_unrolled_sequences() {
        let mut x = 7_u8;
        let mut rnd = move || {
            x = x.wrapping_mul(73).wrapping_add(41);
            x
        };
        for sub in [false, true] {
            for len in [4_usize, 5, 7, 8, 9, 12] {
                for trial in 0..24 {
                    let mut cmds = Vec::with_capacity(len);
                    for i in 0..len {
                        let r = rnd();
                        let c = if i == 0 {
                            131 + (r % 4)
                        } else if r % 3 == 0 {
                            131 + (r % 8)
                        } else {
                            r % 100
                        };
                        cmds.push(c);
                    }
                    if sub {
                        check_case::<true>(&cmds, 40, 400, (trial * 7 + 1) as u8);
                    } else {
                        check_case::<false>(&cmds, 40, 400, (trial * 7 + 1) as u8);
                    }
                }
            }
        }
    }

    #[test]
    fn naked_matches_reference_from_stepped_lag_buffer() {
        let Some(t) = X64V3Token::summon() else {
            return;
        };
        let history_len = 72_000;
        let cmd_count = 2400;
        let dist_pool = [32_usize, 47, 287, 300, 2048, 65_568, 70_000];
        let mut rng = 0x51a7_c0de_u64;
        let mut next = || {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (rng >> 33) as usize
        };
        let mut cmds = Vec::with_capacity(cmd_count);
        let mut chosen = Vec::new();
        let mut total_out = 0usize;
        for i in 0..cmd_count {
            let c = if next() % 3 != 0 {
                chosen.push(dist_pool[(i + next()) % dist_pool.len()]);
                NEW + (next() % (256 - usize::from(NEW))) as u8
            } else {
                (next() % usize::from(NEW)) as u8
            };
            total_out += usize::from(codebook::COMMAND_PACK[2 * usize::from(c) + 1]);
            cmds.push(c);
        }

        let mut low1 = Vec::new();
        let mut low2 = Vec::new();
        let mut high2 = Vec::new();
        let mut low3 = Vec::new();
        let mut mid3 = Vec::new();
        let mut high3 = Vec::new();
        let mut f1 = vec![0_u8; chosen.len().div_ceil(8)];
        let mut wide_bits = Vec::new();
        for (idx, &d) in chosen.iter().enumerate() {
            let v = d - PREFIX;
            if v < 256 {
                low1.push(v as u8);
            } else {
                f1[idx / 8] |= 1 << (idx % 8);
                if v < 65536 {
                    wide_bits.push(false);
                    low2.push((v & 0xff) as u8);
                    high2.push(((v >> 8) & 0xff) as u8);
                } else {
                    wide_bits.push(true);
                    low3.push((v & 0xff) as u8);
                    mid3.push(((v >> 8) & 0xff) as u8);
                    high3.push(((v >> 16) & 0xff) as u8);
                }
            }
        }
        let mut f2 = vec![0_u8; wide_bits.len().div_ceil(8)];
        for (idx, &is3) in wide_bits.iter().enumerate() {
            if is3 {
                f2[idx / 8] |= 1 << (idx % 8);
            }
        }
        let pad = |s: &[u8]| {
            let mut v = s.to_vec();
            v.resize(s.len() + 32, 0xcc);
            v
        };
        let xlow1 = pad(&low1);
        let xlow2 = pad(&low2);
        let xhigh2 = pad(&high2);
        let xlow3 = pad(&low3);
        let xmid3 = pad(&mid3);
        let xhigh3 = pad(&high3);
        let planes = OffsetPlanes {
            exact: [&low1, &low2, &high2, &low3, &mid3, &high3, &f1, &f2],
            extended: [&xlow1, &xlow2, &xhigh2, &xlow3, &xmid3, &xhigh3],
        };

        let mut oracle_offsets = vec![0_u32; chosen.len() + 1];
        merge_offsets_scalar(planes.exact, &mut oracle_offsets, &Unstoppable).unwrap();
        let lits = fill(0x33, 16 * cmd_count + 32);

        #[attune(wrap, import_intrinsics)]
        fn run_stepped_naked<const SUB: bool>(
            t: X64V3Token,
            planes: OffsetPlanes<'_>,
            cmds: &[u8],
            lits: &[u8],
            out: &mut [u8],
            history_len: usize,
        ) -> (usize, usize, usize, usize, u64) {
            let mut merger = OffsetMergerV3::new(planes).unwrap();
            let total_offsets = merger.total();
            let mut ws = Workspace::try_new().unwrap();
            let mut off_pos = 0usize;
            let mut off_len = 0usize;
            let mut consumed = 0usize;
            let base = out.as_mut_ptr();
            let mut dst = unsafe { base.add(history_len) };
            let mut litp = lits.as_ptr();
            let mut nd = (PREFIX as isize).wrapping_neg() as i64;
            let mut at_cmd = 0usize;
            while at_cmd < cmds.len() {
                let batch = (cmds.len() - at_cmd).min(64);
                let need = batch.min(total_offsets - consumed);
                if off_len - off_pos < need {
                    let packed = refill_offsets_v3(
                        t,
                        &mut merger,
                        &mut ws.wide_buf,
                        &mut ws.off_buf,
                        off_pos,
                        off_len,
                        need,
                    );
                    assert_ne!(packed, u64::MAX);
                    off_pos = packed as u32 as usize;
                    off_len = (packed >> 32) as usize;
                }
                let off_before = off_pos;
                let mut params = CommandBatch {
                    cmdp: unsafe { cmds.as_ptr().add(at_cmd) },
                    cmd_end: unsafe { cmds.as_ptr().add(at_cmd + batch) },
                    unroll_end: unsafe { cmds.as_ptr().add(at_cmd + (batch & !3)) },
                    dst,
                    litp,
                    offidx: off_pos as u64,
                    offbase: ws.off_buf.as_ptr(),
                    nd,
                    table: codebook::COMMAND_PACK16.as_ptr(),
                    start: base,
                };
                let err = unsafe {
                    if SUB {
                        commands_batch_sub_naked(&mut params)
                    } else {
                        commands_batch_naked(&mut params)
                    }
                };
                if err != 0 {
                    return (0, 0, 0, 0, err);
                }
                dst = params.dst;
                litp = params.litp;
                nd = params.nd;
                off_pos = params.offidx as usize;
                consumed += off_pos - off_before;
                at_cmd += batch;
            }
            assert!(merger.is_done());
            assert_eq!(off_pos, off_len);
            (
                unsafe { dst.offset_from(base) } as usize,
                unsafe { litp.offset_from(lits.as_ptr()) } as usize,
                consumed,
                (nd as isize).wrapping_neg() as usize,
                0,
            )
        }

        for sub in [false, true] {
            let mut out_ref = fill(0x17, history_len + total_out + SUFFIX);
            let mut out_k = out_ref.clone();
            let mut st = Ref {
                dst: history_len,
                litp: 0,
                offidx: 0,
                distance: PREFIX,
                err: false,
            };
            for &c in &cmds {
                if sub {
                    ref_command::<true>(&mut st, c, &mut out_ref, 0, &lits, &oracle_offsets);
                } else {
                    ref_command::<false>(&mut st, c, &mut out_ref, 0, &lits, &oracle_offsets);
                }
            }
            assert!(!st.err);
            let (kdst, klit, kcons, kdist, kerr) = if sub {
                run_stepped_naked::<true>(t, planes, &cmds, &lits, &mut out_k, history_len)
            } else {
                run_stepped_naked::<false>(t, planes, &cmds, &lits, &mut out_k, history_len)
            };
            assert_eq!(kerr, 0);
            assert_eq!(kdst, st.dst);
            assert_eq!(klit, st.litp);
            assert_eq!(kcons, st.offidx);
            assert_eq!(kdist, st.distance);
            assert_eq!(
                out_k[..history_len + total_out],
                out_ref[..history_len + total_out]
            );
        }
    }
}
