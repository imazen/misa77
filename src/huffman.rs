//! 12-lane canonical Huffman coder for misa77 Entropy sub-streams.
//!
//! Port of misa77 v0.9.0 (`8d437fe4`), `src/entropy/huffman_decoder.h`.
//! Copyright (c) 2026 Shreyas Ghildiyal. See `LICENSE-MIT`.

use alloc::boxed::Box;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "simd"))]
use archmage::{SimdToken, X64V3Token};
use enough::Stop;

use crate::error::DecompressionError;

const BAD: DecompressionError = DecompressionError::BadData;
const MAX_BITS: usize = 11;
const LANES: usize = 12;
const SYMBOLS_PER_REFILL: usize = 5;
const ROUND: usize = LANES * SYMBOLS_PER_REFILL;
const MAX_REFILL_ADVANCE: usize = 7;
const MARKER: u64 = 1 << 63;
const TABLE_SIZE: usize = 1 << MAX_BITS;
const LENGTHS: usize = 16;
const SIZE_BYTES: usize = 2 * (LANES - 1);

// The lookup table and the bounded build scratch can coexist. Lane state is
// used after the build and is smaller than the buckets it replaces.
pub(crate) const TABLE_BYTES: usize =
    size_of::<[u16; TABLE_SIZE]>() + size_of::<[u16; 512]>() + size_of::<[usize; LENGTHS]>();

fn lengths(input: &[u8]) -> Result<([u8; 256], &[u8]), DecompressionError> {
    let mut lengths = [0u8; 256];
    let size = match input.first() {
        Some(0) => {
            let nibbles = input.get(1..129).ok_or(BAD)?;
            for (pair, &nibbles) in lengths.as_chunks_mut::<2>().0.iter_mut().zip(nibbles) {
                *pair = [nibbles & 15, nibbles >> 4];
            }
            129
        }
        Some(1) => {
            let present = input.get(1..33).ok_or(BAD)?;
            let count = present
                .as_chunks::<8>()
                .0
                .iter()
                .map(|word| u64::from_le_bytes(*word).count_ones() as usize)
                .sum::<usize>();
            let size = 33 + count.div_ceil(2);
            let nibbles = input.get(33..size).ok_or(BAD)?;
            let mut packed = nibbles.iter().copied();
            let mut pair = 0u8;
            let mut odd = false;
            for (word, bytes) in present.as_chunks::<8>().0.iter().enumerate() {
                let mut bits = u64::from_le_bytes(*bytes);
                while bits != 0 {
                    let symbol = word * 64 + bits.trailing_zeros() as usize;
                    let len = if odd {
                        pair >> 4
                    } else {
                        pair = packed.next().ok_or(BAD)?;
                        pair & 15
                    };
                    if len == 0 {
                        return Err(BAD);
                    }
                    lengths[symbol] = len;
                    odd = !odd;
                    bits &= bits - 1;
                }
            }
            size
        }
        _ => return Err(BAD),
    };
    Ok((lengths, &input[size..]))
}

#[cfg(feature = "compress")]
fn codes(lengths: &[u8; 256], mut emit: impl FnMut(usize, usize, u16)) -> Result<usize, ()> {
    let mut counts = [0_u16; MAX_BITS + 1];
    for &len in lengths {
        *counts.get_mut(usize::from(len)).ok_or(())? += 1;
    }
    let max = counts.iter().rposition(|&n| n != 0).unwrap_or(0);
    if max == 0 {
        return Err(());
    }
    let mut next = [0_u16; MAX_BITS + 1];
    let mut end = 0;
    for len in 1..=max {
        next[len] = end * 2;
        end = next[len] + counts[len];
        if end > 1 << len {
            return Err(());
        }
    }
    if end != 1 << max && !(max == 1 && counts[1] == 1) {
        return Err(());
    }
    for (symbol, &len) in lengths.iter().enumerate() {
        let len = usize::from(len);
        if len != 0 {
            let canonical = next[len];
            next[len] += 1;
            emit(symbol, len, canonical.reverse_bits() >> (16 - len));
        }
    }
    Ok(max)
}

pub(crate) struct Workspace {
    table: Box<[u16; TABLE_SIZE]>,
    order: Box<[u16; 512]>,
}

impl Workspace {
    pub(crate) fn try_new() -> Result<Self, DecompressionError> {
        Ok(Self {
            table: bytemuck::allocation::try_zeroed_box()
                .map_err(|_| DecompressionError::AllocationFailed)?,
            order: bytemuck::allocation::try_zeroed_box()
                .map_err(|_| DecompressionError::AllocationFailed)?,
        })
    }
}

// huffman_decoder.h:150-232. Build the 11-bit canonical lookup table in
// ascending symbol order per bit length using 4-way interleaved quarter
// histograms and scatter cursors (zero store-forwarding stalls, zero bounds
// checks, zero data-dependent branches, zero per-bucket memcpy).
fn build(workspace: &mut Workspace, lengths: &[u8; 256]) -> Result<bool, DecompressionError> {
    let Workspace { table, order } = workspace;
    let mut c0 = [0_u16; LENGTHS];
    let mut c1 = [0_u16; LENGTHS];
    let mut c2 = [0_u16; LENGTHS];
    let mut c3 = [0_u16; LENGTHS];
    for i in 0..64 {
        c0[usize::from(lengths[i] & 15)] += 1;
        c1[usize::from(lengths[64 + i] & 15)] += 1;
        c2[usize::from(lengths[128 + i] & 15)] += 1;
        c3[usize::from(lengths[192 + i] & 15)] += 1;
    }
    let mut bad_len = 0u16;
    for len in (MAX_BITS + 1)..LENGTHS {
        bad_len |= c0[len] | c1[len] | c2[len] | c3[len];
    }
    if bad_len != 0 {
        return Err(BAD);
    }

    let mut start = [0_usize; MAX_BITS + 2];
    let mut n0 = [0_u16; LENGTHS];
    let mut n1 = [0_u16; LENGTHS];
    let mut n2 = [0_u16; LENGTHS];
    let mut n3 = [0_u16; LENGTHS];
    // Route unused (`len == 0`) symbols harmlessly into disjoint quarters of `order[256..512]`.
    n0[0] = 256;
    n1[0] = 320;
    n2[0] = 384;
    n3[0] = 448;

    let mut used = 0usize;
    let mut total = 0usize;
    for len in 1..=MAX_BITS {
        start[len] = total;
        n0[len] = total as u16;
        let t1 = total + usize::from(c0[len]);
        n1[len] = t1 as u16;
        let t2 = t1 + usize::from(c1[len]);
        n2[len] = t2 as u16;
        let t3 = t2 + usize::from(c2[len]);
        n3[len] = t3 as u16;
        let next_total = t3 + usize::from(c3[len]);
        used += (next_total - total) << (MAX_BITS - len);
        total = next_total;
    }
    start[MAX_BITS + 1] = total;

    if used != TABLE_SIZE {
        if total != 1 || start[2] != 1 {
            return Err(BAD);
        }
        let sym = lengths.iter().position(|&l| l == 1).ok_or(BAD)?;
        let entry = 1_u16 | ((sym as u16) << 8);
        // Require the singleton's canonical zero bit.
        for (i, slot) in table.iter_mut().enumerate() {
            *slot = if i & 1 == 0 { entry } else { 0 };
        }
        return Ok(true);
    }

    for i in 0..64 {
        let l0 = usize::from(lengths[i] & 15);
        let p0 = usize::from(n0[l0]);
        n0[l0] = (p0 + 1) as u16;
        order[p0 & 511] = l0 as u16 | ((i as u16) << 8);

        let l1 = usize::from(lengths[64 + i] & 15);
        let p1 = usize::from(n1[l1]);
        n1[l1] = (p1 + 1) as u16;
        order[p1 & 511] = l1 as u16 | (((64 + i) as u16) << 8);

        let l2 = usize::from(lengths[128 + i] & 15);
        let p2 = usize::from(n2[l2]);
        n2[l2] = (p2 + 1) as u16;
        order[p2 & 511] = l2 as u16 | (((128 + i) as u16) << 8);

        let l3 = usize::from(lengths[192 + i] & 15);
        let p3 = usize::from(n3[l3]);
        n3[l3] = (p3 + 1) as u16;
        order[p3 & 511] = l3 as u16 | (((192 + i) as u16) << 8);
    }

    let mut code = 0_u16;
    for len in 1..=MAX_BITS {
        let half = 1usize << (len - 1);
        if half <= 16 {
            for i in 0..half {
                table[half + i] = table[i];
            }
        } else {
            let (lo, hi) = table[..half * 2].split_at_mut(half);
            hi.copy_from_slice(lo);
        }
        code <<= 1;
        let shift = 16 - len;
        for &entry in &order[start[len]..start[len + 1]] {
            let idx = usize::from(code.reverse_bits() >> shift) & (TABLE_SIZE - 1);
            table[idx] = entry;
            code += 1;
        }
    }
    Ok(false)
}

#[inline]
fn symbol(table: &[u16; TABLE_SIZE], bits: u64) -> (u8, usize) {
    let entry = table[bits as usize & (TABLE_SIZE - 1)];
    ((entry >> 8) as u8, usize::from(entry & 63))
}

#[repr(C)]
pub(crate) struct Lane {
    // Absolute positions into the complete Huffman input. The input continues
    // through the trailing lane-size fields, matching the reference kernel's
    // fixed-width-load slack; `end` is this lane's exact end and is enforced
    // by the checked tail/final accounting.
    end: usize,
    pos: usize,
    bits: u64,
}

#[cfg(all(
    all(target_arch = "x86_64", target_feature = "sse2"),
    feature = "simd",
    feature = "__asm",
    not(feature = "forbid-unsafe")
))]
const _: () = {
    // Verify the layout offsets assumed by `huffman_rounds_naked`.
    assert!(size_of::<Lane>() == 24);
    assert!(core::mem::offset_of!(Lane, end) == 0);
    assert!(core::mem::offset_of!(Lane, pos) == 8);
    assert!(core::mem::offset_of!(Lane, bits) == 16);
};

impl Lane {
    fn new(input: &[u8], start: usize, end: usize) -> Self {
        Self {
            end,
            pos: start,
            bits: load_tail(input, start) | MARKER,
        }
    }

    // huffman_decoder.h:94-103. Zero-extend at the end of the complete input.
    fn refill(&mut self, input: &[u8], bits: u64) {
        let consumed = bits.leading_zeros() as usize;
        self.pos = self.pos.saturating_add(consumed >> 3);
        self.bits = (load_tail(input, self.pos) | MARKER) >> (consumed & 7);
    }
}

fn load_tail(input: &[u8], pos: usize) -> u64 {
    if let Some(word) = pos
        .checked_add(8)
        .and_then(|end| input.get(pos..end))
        .and_then(|s| s.first_chunk::<8>())
    {
        u64::from_le_bytes(*word)
    } else {
        let mut word = [0u8; 8];
        if let Some(tail) = input.get(pos..) {
            let n = tail.len().min(8);
            word[..n].copy_from_slice(&tail[..n]);
        }
        u64::from_le_bytes(word)
    }
}

#[inline(always)]
fn load_fast(input: &[u8], pos: usize) -> Result<u64, DecompressionError> {
    let bytes = input
        .get(pos..)
        .and_then(|s| s.first_chunk::<8>())
        .ok_or(BAD)?;
    Ok(u64::from_le_bytes(*bytes))
}

// Fast infallible 6-lane tiles: using a masked `usize` offset into fixed-size
// `&[u8; WIN]` windows proves every refill load statically in bounds with zero
// branches or `Result` error edges inside the inner loop.
// - Large tile: 36 rounds * 7 max bytes/round = 252 <= 255, + 8 = 263 < 264.
// - Medium tile: 9 rounds * 7 max bytes/round = 63 <= 63, + 8 = 71 < 72.
const FAST_TILE_36: usize = 36;
const FAST_WIN_264: usize = 264;
const FAST_MASK_264: usize = 255;
const FAST_TILE_9: usize = 9;
const FAST_WIN_72: usize = 72;
const FAST_MASK_72: usize = 63;

#[inline(always)]
fn load_u64_win<const WIN: usize, const MASK: usize>(s: &[u8; WIN], o: usize) -> u64 {
    let i = o & MASK;
    u64::from_le_bytes([
        s[i],
        s[i + 1],
        s[i + 2],
        s[i + 3],
        s[i + 4],
        s[i + 5],
        s[i + 6],
        s[i + 7],
    ])
}

#[inline(always)]
fn try_lane_windows6<'a, const WIN: usize>(
    input: &'a [u8],
    lanes: &[Lane; LANES],
    l0: usize,
) -> Option<[&'a [u8; WIN]; 6]> {
    Some([
        input.get(lanes[l0].pos..)?.first_chunk::<WIN>()?,
        input.get(lanes[l0 + 1].pos..)?.first_chunk::<WIN>()?,
        input.get(lanes[l0 + 2].pos..)?.first_chunk::<WIN>()?,
        input.get(lanes[l0 + 3].pos..)?.first_chunk::<WIN>()?,
        input.get(lanes[l0 + 4].pos..)?.first_chunk::<WIN>()?,
        input.get(lanes[l0 + 5].pos..)?.first_chunk::<WIN>()?,
    ])
}

macro_rules! huf_sym_fast {
    ($table:ident, $out:ident, $bits:ident, $idx:expr, $last:literal) => {{
        let entry = $table[$bits as usize & (TABLE_SIZE - 1)];
        $bits >>= u32::from(entry & 63);
        let at = ROUND - 1 - $idx;
        if $last {
            $out[at] = (entry >> 8) as u8;
        } else {
            $out[at - 1..at + 1].copy_from_slice(&entry.to_le_bytes());
        }
    }};
}

macro_rules! huf_refill_fast {
    ($win:expr, $mask:expr, $slice:ident, $off:ident, $bits:ident) => {{
        let consumed = $bits.leading_zeros() as usize;
        $off += consumed >> 3;
        $bits = (load_u64_win::<$win, $mask>($slice, $off) | MARKER) >> (consumed & 7);
    }};
}

macro_rules! huf_row6_fast {
    ($table:ident, $out:ident, $row:expr, $l0:expr,
     $b0:ident, $b1:ident, $b2:ident, $b3:ident, $b4:ident, $b5:ident) => {{
        huf_sym_fast!($table, $out, $b0, $row * LANES + $l0, false);
        huf_sym_fast!($table, $out, $b1, $row * LANES + $l0 + 1, false);
        huf_sym_fast!($table, $out, $b2, $row * LANES + $l0 + 2, false);
        huf_sym_fast!($table, $out, $b3, $row * LANES + $l0 + 3, false);
        huf_sym_fast!($table, $out, $b4, $row * LANES + $l0 + 4, false);
        huf_sym_fast!($table, $out, $b5, $row * LANES + $l0 + 5, true);
    }};
}

macro_rules! huf_row6_fast_refill {
    ($win:expr, $mask:expr, $table:ident, $out:ident, $row:expr, $l0:expr,
     $s0:ident, $b0:ident, $o0:ident,
     $s1:ident, $b1:ident, $o1:ident,
     $s2:ident, $b2:ident, $o2:ident,
     $s3:ident, $b3:ident, $o3:ident,
     $s4:ident, $b4:ident, $o4:ident,
     $s5:ident, $b5:ident, $o5:ident) => {{
        huf_sym_fast!($table, $out, $b0, $row * LANES + $l0, false);
        huf_refill_fast!($win, $mask, $s0, $o0, $b0);
        huf_sym_fast!($table, $out, $b1, $row * LANES + $l0 + 1, false);
        huf_refill_fast!($win, $mask, $s1, $o1, $b1);
        huf_sym_fast!($table, $out, $b2, $row * LANES + $l0 + 2, false);
        huf_refill_fast!($win, $mask, $s2, $o2, $b2);
        huf_sym_fast!($table, $out, $b3, $row * LANES + $l0 + 3, false);
        huf_refill_fast!($win, $mask, $s3, $o3, $b3);
        huf_sym_fast!($table, $out, $b4, $row * LANES + $l0 + 4, false);
        huf_refill_fast!($win, $mask, $s4, $o4, $b4);
        huf_sym_fast!($table, $out, $b5, $row * LANES + $l0 + 5, true);
        huf_refill_fast!($win, $mask, $s5, $o5, $b5);
    }};
}

macro_rules! huf_pass6_fast_body {
    ($win:expr, $mask:expr, $table:ident, $slices:ident, $lanes:ident, $chunks:ident, $l0:expr) => {{
        let [s0, s1, s2, s3, s4, s5] = *$slices;
        let mut b0 = $lanes[$l0].bits;
        let mut b1 = $lanes[$l0 + 1].bits;
        let mut b2 = $lanes[$l0 + 2].bits;
        let mut b3 = $lanes[$l0 + 3].bits;
        let mut b4 = $lanes[$l0 + 4].bits;
        let mut b5 = $lanes[$l0 + 5].bits;
        let mut o0 = 0usize;
        let mut o1 = 0usize;
        let mut o2 = 0usize;
        let mut o3 = 0usize;
        let mut o4 = 0usize;
        let mut o5 = 0usize;

        for chunk in $chunks.iter_mut().rev() {
            huf_row6_fast!($table, chunk, 0, $l0, b0, b1, b2, b3, b4, b5);
            huf_row6_fast!($table, chunk, 1, $l0, b0, b1, b2, b3, b4, b5);
            huf_row6_fast!($table, chunk, 2, $l0, b0, b1, b2, b3, b4, b5);
            huf_row6_fast!($table, chunk, 3, $l0, b0, b1, b2, b3, b4, b5);
            huf_row6_fast_refill!(
                $win, $mask, $table, chunk, 4, $l0, s0, b0, o0, s1, b1, o1, s2, b2, o2, s3, b3, o3,
                s4, b4, o4, s5, b5, o5
            );
        }

        $lanes[$l0].bits = b0;
        $lanes[$l0 + 1].bits = b1;
        $lanes[$l0 + 2].bits = b2;
        $lanes[$l0 + 3].bits = b3;
        $lanes[$l0 + 4].bits = b4;
        $lanes[$l0 + 5].bits = b5;
        $lanes[$l0].pos += o0;
        $lanes[$l0 + 1].pos += o1;
        $lanes[$l0 + 2].pos += o2;
        $lanes[$l0 + 3].pos += o3;
        $lanes[$l0 + 4].pos += o4;
        $lanes[$l0 + 5].pos += o5;
    }};
}

#[cfg(feature = "simd")]
#[archmage::attune(wrap, inline(never))]
fn decode_pass6_fast_v3<const L0: usize, const WIN: usize, const MASK: usize>(
    _token: X64V3Token,
    table: &[u16; TABLE_SIZE],
    slices: &[&[u8; WIN]; 6],
    lanes: &mut [Lane; LANES],
    chunks: &mut [[u8; ROUND]],
) {
    huf_pass6_fast_body!(WIN, MASK, table, slices, lanes, chunks, L0);
}

#[inline(never)]
fn decode_pass6_fast_scalar<const L0: usize, const WIN: usize, const MASK: usize>(
    table: &[u16; TABLE_SIZE],
    slices: &[&[u8; WIN]; 6],
    lanes: &mut [Lane; LANES],
    chunks: &mut [[u8; ROUND]],
) {
    huf_pass6_fast_body!(WIN, MASK, table, slices, lanes, chunks, L0);
}

macro_rules! huf_symbol {
    ($table:ident, $out:ident, $bits:ident, $idx:expr, $last:literal) => {{
        let entry = $table[$bits as usize & (TABLE_SIZE - 1)];
        if SINGLETON && entry & 63 == 0 {
            return Err(BAD);
        }
        $bits >>= u32::from(entry & 63);
        let at = ROUND - 1 - $idx;
        if $last {
            $out[at] = (entry >> 8) as u8;
        } else {
            $out[at - 1..at + 1].copy_from_slice(&entry.to_le_bytes());
        }
    }};
}

macro_rules! huf_refill_local {
    ($input:ident, $pos:ident, $bits:ident) => {{
        let consumed = $bits.leading_zeros() as usize;
        let next_pos = $pos + (consumed >> 3);
        $pos = next_pos;
        $bits = (load_fast($input, next_pos)? | MARKER) >> (consumed & 7);
    }};
}

macro_rules! huf_row6 {
    ($table:ident, $out:ident, $row:expr, $l0:expr,
     $b0:ident, $b1:ident, $b2:ident, $b3:ident, $b4:ident, $b5:ident) => {{
        huf_symbol!($table, $out, $b0, $row * LANES + $l0, false);
        huf_symbol!($table, $out, $b1, $row * LANES + $l0 + 1, false);
        huf_symbol!($table, $out, $b2, $row * LANES + $l0 + 2, false);
        huf_symbol!($table, $out, $b3, $row * LANES + $l0 + 3, false);
        huf_symbol!($table, $out, $b4, $row * LANES + $l0 + 4, false);
        huf_symbol!($table, $out, $b5, $row * LANES + $l0 + 5, true);
    }};
}

macro_rules! huf_row6_refill {
    ($table:ident, $input:ident, $out:ident, $row:expr, $l0:expr,
     $b0:ident, $p0:ident, $b1:ident, $p1:ident, $b2:ident, $p2:ident,
     $b3:ident, $p3:ident, $b4:ident, $p4:ident, $b5:ident, $p5:ident) => {{
        huf_symbol!($table, $out, $b0, $row * LANES + $l0, false);
        huf_refill_local!($input, $p0, $b0);
        huf_symbol!($table, $out, $b1, $row * LANES + $l0 + 1, false);
        huf_refill_local!($input, $p1, $b1);
        huf_symbol!($table, $out, $b2, $row * LANES + $l0 + 2, false);
        huf_refill_local!($input, $p2, $b2);
        huf_symbol!($table, $out, $b3, $row * LANES + $l0 + 3, false);
        huf_refill_local!($input, $p3, $b3);
        huf_symbol!($table, $out, $b4, $row * LANES + $l0 + 4, false);
        huf_refill_local!($input, $p4, $b4);
        huf_symbol!($table, $out, $b5, $row * LANES + $l0 + 5, true);
        huf_refill_local!($input, $p5, $b5);
    }};
}

macro_rules! huf_pass6_checked_body {
    ($table:ident, $input:ident, $lanes:ident, $chunks:ident, $l0:expr, $check:expr) => {{
        let mut b0 = $lanes[$l0].bits;
        let mut b1 = $lanes[$l0 + 1].bits;
        let mut b2 = $lanes[$l0 + 2].bits;
        let mut b3 = $lanes[$l0 + 3].bits;
        let mut b4 = $lanes[$l0 + 4].bits;
        let mut b5 = $lanes[$l0 + 5].bits;
        let mut p0 = $lanes[$l0].pos;
        let mut p1 = $lanes[$l0 + 1].pos;
        let mut p2 = $lanes[$l0 + 2].pos;
        let mut p3 = $lanes[$l0 + 3].pos;
        let mut p4 = $lanes[$l0 + 4].pos;
        let mut p5 = $lanes[$l0 + 5].pos;

        let lim = $input.len().saturating_sub(8 + MAX_REFILL_ADVANCE);
        let mut completed = 0usize;
        for chunk in $chunks.iter_mut().rev() {
            if $check && (p4 > lim || p5 > lim) {
                break;
            }
            huf_row6!($table, chunk, 0, $l0, b0, b1, b2, b3, b4, b5);
            huf_row6!($table, chunk, 1, $l0, b0, b1, b2, b3, b4, b5);
            huf_row6!($table, chunk, 2, $l0, b0, b1, b2, b3, b4, b5);
            huf_row6!($table, chunk, 3, $l0, b0, b1, b2, b3, b4, b5);
            huf_row6_refill!(
                $table, $input, chunk, 4, $l0, b0, p0, b1, p1, b2, p2, b3, p3, b4, p4, b5, p5
            );
            completed += 1;
        }

        $lanes[$l0].bits = b0;
        $lanes[$l0 + 1].bits = b1;
        $lanes[$l0 + 2].bits = b2;
        $lanes[$l0 + 3].bits = b3;
        $lanes[$l0 + 4].bits = b4;
        $lanes[$l0 + 5].bits = b5;
        $lanes[$l0].pos = p0;
        $lanes[$l0 + 1].pos = p1;
        $lanes[$l0 + 2].pos = p2;
        $lanes[$l0 + 3].pos = p3;
        $lanes[$l0 + 4].pos = p4;
        $lanes[$l0 + 5].pos = p5;
        Ok(completed)
    }};
}

// Tile 32 rounds (1,920 bytes) at a time for the checked fallback so Pass 2
// writes into L1D-hot lines without keeping all 12 lanes live in one frame.
const TILE_ROUNDS: usize = 32;

#[cfg(feature = "simd")]
#[archmage::attune(wrap, inline(never))]
fn decode_pass6_checked_v3<const SINGLETON: bool, const L0: usize, const CHECK: bool>(
    _token: X64V3Token,
    table: &[u16; TABLE_SIZE],
    input: &[u8],
    lanes: &mut [Lane; LANES],
    chunks: &mut [[u8; ROUND]],
) -> Result<usize, DecompressionError> {
    huf_pass6_checked_body!(table, input, lanes, chunks, L0, CHECK)
}

#[inline(never)]
fn decode_pass6_checked_scalar<const SINGLETON: bool, const L0: usize, const CHECK: bool>(
    table: &[u16; TABLE_SIZE],
    input: &[u8],
    lanes: &mut [Lane; LANES],
    chunks: &mut [[u8; ROUND]],
) -> Result<usize, DecompressionError> {
    huf_pass6_checked_body!(table, input, lanes, chunks, L0, CHECK)
}

// Experimental: whole-batch twelve-lane Huffman round as one naked x86_64 asm
// kernel behind the non-default `__asm` feature.
#[cfg(all(
    all(target_arch = "x86_64", target_feature = "sse2"),
    feature = "simd",
    feature = "__asm",
    not(feature = "forbid-unsafe")
))]
#[unsafe(naked)]
unsafe extern "C" fn huffman_rounds_naked(
    lanes: *mut Lane,
    input: *const u8,
    table: *const u16,
    out_start: *mut u8,
    out_end: *mut u8,
    lim: *const u8,
) -> *mut u8 {
    core::arch::naked_asm!(
        "mov r10, rdi",
        "mov r11, rsi",
        "mov rsi, rdx",
        "mov rdx, r11",
        "mov rax, r10",
        "mov rdi, r8",
        "mov r8, rcx",
        "push rbx",
        "push rbp",
        "push r12",
        "push r13",
        "push r14",
        "push r15",
        "sub rsp, 0x1100",
        "mov [rsp+0x80], rdi",
        "mov [rsp+0x88], rax",
        "mov [rsp+0x70], r8",
        "mov [rsp+0x60], r9",
        "mov [rsp+0x78], rdx",
        "lea rdi, [rsp+0xc0]",
        "mov rcx, 0x1000",
        "rep movs byte ptr [rdi], byte ptr [rsi]",
        "mov rcx, [rax+8]",
        "add rcx, rdx",
        "mov [rsp+0], rcx",
        "mov rcx, [rax+32]",
        "add rcx, rdx",
        "mov [rsp+8], rcx",
        "mov rcx, [rax+56]",
        "add rcx, rdx",
        "mov [rsp+16], rcx",
        "mov rcx, [rax+80]",
        "add rcx, rdx",
        "mov [rsp+24], rcx",
        "mov rcx, [rax+104]",
        "add rcx, rdx",
        "mov [rsp+32], rcx",
        "mov rcx, [rax+128]",
        "add rcx, rdx",
        "mov [rsp+40], rcx",
        "mov rcx, [rax+152]",
        "add rcx, rdx",
        "mov [rsp+48], rcx",
        "mov rcx, [rax+176]",
        "add rcx, rdx",
        "mov [rsp+56], rcx",
        "mov rcx, [rax+200]",
        "add rcx, rdx",
        "mov [rsp+64], rcx",
        "mov rcx, [rax+224]",
        "add rcx, rdx",
        "mov [rsp+72], rcx",
        "mov rcx, [rax+248]",
        "add rcx, rdx",
        "mov [rsp+80], rcx",
        "mov rcx, [rax+272]",
        "add rcx, rdx",
        "mov [rsp+88], rcx",
        "mov rbx, [rax+40]",
        "mov rdx, [rax+64]",
        "mov rsi, [rax+88]",
        "mov r8, [rax+112]",
        "mov r9, [rax+136]",
        "mov r10, [rax+160]",
        "mov r11, [rax+184]",
        "mov r12, [rax+208]",
        "mov r13, [rax+232]",
        "mov r15, [rax+256]",
        "mov rbp, [rax+280]",
        "mov rax, [rax+16]",
        "mov r14, 0xfffffffffffff800",
        "mov rdi, [rsp+0x80]",
        "2:",
        "mov rcx, [rsp+0x50]",
        "cmp rcx, [rsp+0x60]",
        "ja 3f",
        "mov rcx, [rsp+0x58]",
        "cmp rcx, [rsp+0x60]",
        "ja 3f",
        "andn rcx, r14, rax",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx rax, rax, rcx",
        "mov word ptr [rdi-2], cx",
        "andn rcx, r14, rbx",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx rbx, rbx, rcx",
        "mov word ptr [rdi-3], cx",
        "andn rcx, r14, rdx",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx rdx, rdx, rcx",
        "mov word ptr [rdi-4], cx",
        "andn rcx, r14, rsi",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx rsi, rsi, rcx",
        "mov word ptr [rdi-5], cx",
        "andn rcx, r14, r8",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx r8, r8, rcx",
        "mov word ptr [rdi-6], cx",
        "andn rcx, r14, r9",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx r9, r9, rcx",
        "mov word ptr [rdi-7], cx",
        "andn rcx, r14, r10",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx r10, r10, rcx",
        "mov word ptr [rdi-8], cx",
        "andn rcx, r14, r11",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx r11, r11, rcx",
        "mov word ptr [rdi-9], cx",
        "andn rcx, r14, r12",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx r12, r12, rcx",
        "mov word ptr [rdi-10], cx",
        "andn rcx, r14, r13",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx r13, r13, rcx",
        "mov word ptr [rdi-11], cx",
        "andn rcx, r14, r15",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx r15, r15, rcx",
        "mov word ptr [rdi-12], cx",
        "andn rcx, r14, rbp",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx rbp, rbp, rcx",
        "mov word ptr [rdi-13], cx",
        "andn rcx, r14, rax",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx rax, rax, rcx",
        "mov word ptr [rdi-14], cx",
        "andn rcx, r14, rbx",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx rbx, rbx, rcx",
        "mov word ptr [rdi-15], cx",
        "andn rcx, r14, rdx",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx rdx, rdx, rcx",
        "mov word ptr [rdi-16], cx",
        "andn rcx, r14, rsi",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx rsi, rsi, rcx",
        "mov word ptr [rdi-17], cx",
        "andn rcx, r14, r8",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx r8, r8, rcx",
        "mov word ptr [rdi-18], cx",
        "andn rcx, r14, r9",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx r9, r9, rcx",
        "mov word ptr [rdi-19], cx",
        "andn rcx, r14, r10",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx r10, r10, rcx",
        "mov word ptr [rdi-20], cx",
        "andn rcx, r14, r11",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx r11, r11, rcx",
        "mov word ptr [rdi-21], cx",
        "andn rcx, r14, r12",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx r12, r12, rcx",
        "mov word ptr [rdi-22], cx",
        "andn rcx, r14, r13",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx r13, r13, rcx",
        "mov word ptr [rdi-23], cx",
        "andn rcx, r14, r15",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx r15, r15, rcx",
        "mov word ptr [rdi-24], cx",
        "andn rcx, r14, rbp",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx rbp, rbp, rcx",
        "mov word ptr [rdi-25], cx",
        "andn rcx, r14, rax",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx rax, rax, rcx",
        "mov word ptr [rdi-26], cx",
        "andn rcx, r14, rbx",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx rbx, rbx, rcx",
        "mov word ptr [rdi-27], cx",
        "andn rcx, r14, rdx",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx rdx, rdx, rcx",
        "mov word ptr [rdi-28], cx",
        "andn rcx, r14, rsi",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx rsi, rsi, rcx",
        "mov word ptr [rdi-29], cx",
        "andn rcx, r14, r8",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx r8, r8, rcx",
        "mov word ptr [rdi-30], cx",
        "andn rcx, r14, r9",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx r9, r9, rcx",
        "mov word ptr [rdi-31], cx",
        "andn rcx, r14, r10",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx r10, r10, rcx",
        "mov word ptr [rdi-32], cx",
        "andn rcx, r14, r11",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx r11, r11, rcx",
        "mov word ptr [rdi-33], cx",
        "andn rcx, r14, r12",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx r12, r12, rcx",
        "mov word ptr [rdi-34], cx",
        "andn rcx, r14, r13",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx r13, r13, rcx",
        "mov word ptr [rdi-35], cx",
        "andn rcx, r14, r15",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx r15, r15, rcx",
        "mov word ptr [rdi-36], cx",
        "andn rcx, r14, rbp",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx rbp, rbp, rcx",
        "mov word ptr [rdi-37], cx",
        "andn rcx, r14, rax",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx rax, rax, rcx",
        "mov word ptr [rdi-38], cx",
        "andn rcx, r14, rbx",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx rbx, rbx, rcx",
        "mov word ptr [rdi-39], cx",
        "andn rcx, r14, rdx",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx rdx, rdx, rcx",
        "mov word ptr [rdi-40], cx",
        "andn rcx, r14, rsi",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx rsi, rsi, rcx",
        "mov word ptr [rdi-41], cx",
        "andn rcx, r14, r8",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx r8, r8, rcx",
        "mov word ptr [rdi-42], cx",
        "andn rcx, r14, r9",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx r9, r9, rcx",
        "mov word ptr [rdi-43], cx",
        "andn rcx, r14, r10",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx r10, r10, rcx",
        "mov word ptr [rdi-44], cx",
        "andn rcx, r14, r11",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx r11, r11, rcx",
        "mov word ptr [rdi-45], cx",
        "andn rcx, r14, r12",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx r12, r12, rcx",
        "mov word ptr [rdi-46], cx",
        "andn rcx, r14, r13",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx r13, r13, rcx",
        "mov word ptr [rdi-47], cx",
        "andn rcx, r14, r15",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx r15, r15, rcx",
        "mov word ptr [rdi-48], cx",
        "andn rcx, r14, rbp",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx rbp, rbp, rcx",
        "mov word ptr [rdi-49], cx",
        "andn rcx, r14, rax",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx rax, rax, rcx",
        "mov word ptr [rdi-50], cx",
        "andn rcx, r14, rbx",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx rbx, rbx, rcx",
        "mov word ptr [rdi-51], cx",
        "andn rcx, r14, rdx",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx rdx, rdx, rcx",
        "mov word ptr [rdi-52], cx",
        "andn rcx, r14, rsi",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx rsi, rsi, rcx",
        "mov word ptr [rdi-53], cx",
        "andn rcx, r14, r8",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx r8, r8, rcx",
        "mov word ptr [rdi-54], cx",
        "andn rcx, r14, r9",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx r9, r9, rcx",
        "mov word ptr [rdi-55], cx",
        "andn rcx, r14, r10",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx r10, r10, rcx",
        "mov word ptr [rdi-56], cx",
        "andn rcx, r14, r11",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx r11, r11, rcx",
        "mov word ptr [rdi-57], cx",
        "andn rcx, r14, r12",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx r12, r12, rcx",
        "mov word ptr [rdi-58], cx",
        "andn rcx, r14, r13",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx r13, r13, rcx",
        "mov word ptr [rdi-59], cx",
        "andn rcx, r14, r15",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx r15, r15, rcx",
        "mov word ptr [rdi-60], cx",
        "andn rcx, r14, rbp",
        "movzx ecx, word ptr [rsp+rcx*2+0xc0]",
        "shrx rbp, rbp, rcx",
        "mov byte ptr [rdi-0x3c], ch",
        "lzcnt rcx, rax",
        "mov rax, rcx",
        "shr rax, 3",
        "add rax, [rsp+0]",
        "and ecx, 7",
        "mov [rsp+0], rax",
        "mov rax, [rax]",
        "bts rax, 63",
        "shrx rax, rax, rcx",
        "lzcnt rcx, rbx",
        "mov rbx, rcx",
        "shr rbx, 3",
        "add rbx, [rsp+8]",
        "and ecx, 7",
        "mov [rsp+8], rbx",
        "mov rbx, [rbx]",
        "bts rbx, 63",
        "shrx rbx, rbx, rcx",
        "lzcnt rcx, rdx",
        "mov rdx, rcx",
        "shr rdx, 3",
        "add rdx, [rsp+16]",
        "and ecx, 7",
        "mov [rsp+16], rdx",
        "mov rdx, [rdx]",
        "bts rdx, 63",
        "shrx rdx, rdx, rcx",
        "lzcnt rcx, rsi",
        "mov rsi, rcx",
        "shr rsi, 3",
        "add rsi, [rsp+24]",
        "and ecx, 7",
        "mov [rsp+24], rsi",
        "mov rsi, [rsi]",
        "bts rsi, 63",
        "shrx rsi, rsi, rcx",
        "lzcnt rcx, r8",
        "mov r8, rcx",
        "shr r8, 3",
        "add r8, [rsp+32]",
        "and ecx, 7",
        "mov [rsp+32], r8",
        "mov r8, [r8]",
        "bts r8, 63",
        "shrx r8, r8, rcx",
        "lzcnt rcx, r9",
        "mov r9, rcx",
        "shr r9, 3",
        "add r9, [rsp+40]",
        "and ecx, 7",
        "mov [rsp+40], r9",
        "mov r9, [r9]",
        "bts r9, 63",
        "shrx r9, r9, rcx",
        "lzcnt rcx, r10",
        "mov r10, rcx",
        "shr r10, 3",
        "add r10, [rsp+48]",
        "and ecx, 7",
        "mov [rsp+48], r10",
        "mov r10, [r10]",
        "bts r10, 63",
        "shrx r10, r10, rcx",
        "lzcnt rcx, r11",
        "mov r11, rcx",
        "shr r11, 3",
        "add r11, [rsp+56]",
        "and ecx, 7",
        "mov [rsp+56], r11",
        "mov r11, [r11]",
        "bts r11, 63",
        "shrx r11, r11, rcx",
        "lzcnt rcx, r12",
        "mov r12, rcx",
        "shr r12, 3",
        "add r12, [rsp+64]",
        "and ecx, 7",
        "mov [rsp+64], r12",
        "mov r12, [r12]",
        "bts r12, 63",
        "shrx r12, r12, rcx",
        "lzcnt rcx, r13",
        "mov r13, rcx",
        "shr r13, 3",
        "add r13, [rsp+72]",
        "and ecx, 7",
        "mov [rsp+72], r13",
        "mov r13, [r13]",
        "bts r13, 63",
        "shrx r13, r13, rcx",
        "lzcnt rcx, r15",
        "mov r15, rcx",
        "shr r15, 3",
        "add r15, [rsp+80]",
        "and ecx, 7",
        "mov [rsp+80], r15",
        "mov r15, [r15]",
        "bts r15, 63",
        "shrx r15, r15, rcx",
        "lzcnt rcx, rbp",
        "mov rbp, rcx",
        "shr rbp, 3",
        "add rbp, [rsp+88]",
        "and ecx, 7",
        "mov [rsp+88], rbp",
        "mov rbp, [rbp]",
        "bts rbp, 63",
        "shrx rbp, rbp, rcx",
        "sub rdi, 60",
        "cmp rdi, [rsp+0x70]",
        "jne 2b",
        "3:",
        "mov [rsp+0x90], rax",
        "mov rax, [rsp+0x88]",
        "mov [rax+40], rbx",
        "mov [rax+64], rdx",
        "mov [rax+88], rsi",
        "mov [rax+112], r8",
        "mov [rax+136], r9",
        "mov [rax+160], r10",
        "mov [rax+184], r11",
        "mov [rax+208], r12",
        "mov [rax+232], r13",
        "mov [rax+256], r15",
        "mov [rax+280], rbp",
        "mov rcx, [rsp+0x90]",
        "mov [rax+16], rcx",
        "mov rcx, [rsp+0]",
        "sub rcx, [rsp+0x78]",
        "mov [rax+8], rcx",
        "mov rcx, [rsp+8]",
        "sub rcx, [rsp+0x78]",
        "mov [rax+32], rcx",
        "mov rcx, [rsp+16]",
        "sub rcx, [rsp+0x78]",
        "mov [rax+56], rcx",
        "mov rcx, [rsp+24]",
        "sub rcx, [rsp+0x78]",
        "mov [rax+80], rcx",
        "mov rcx, [rsp+32]",
        "sub rcx, [rsp+0x78]",
        "mov [rax+104], rcx",
        "mov rcx, [rsp+40]",
        "sub rcx, [rsp+0x78]",
        "mov [rax+128], rcx",
        "mov rcx, [rsp+48]",
        "sub rcx, [rsp+0x78]",
        "mov [rax+152], rcx",
        "mov rcx, [rsp+56]",
        "sub rcx, [rsp+0x78]",
        "mov [rax+176], rcx",
        "mov rcx, [rsp+64]",
        "sub rcx, [rsp+0x78]",
        "mov [rax+200], rcx",
        "mov rcx, [rsp+72]",
        "sub rcx, [rsp+0x78]",
        "mov [rax+224], rcx",
        "mov rcx, [rsp+80]",
        "sub rcx, [rsp+0x78]",
        "mov [rax+248], rcx",
        "mov rcx, [rsp+88]",
        "sub rcx, [rsp+0x78]",
        "mov [rax+272], rcx",
        "add rsp, 0x1100",
        "pop r15",
        "pop r14",
        "pop r13",
        "pop r12",
        "pop rbp",
        "pop rbx",
        "mov rax, rdi",
        "ret",
    )
}

#[cfg(all(feature = "simd", feature = "__asm", not(feature = "forbid-unsafe")))]
#[archmage::attune(wrap, inline(never))]
fn decode_batch_v3_asm(
    _token: X64V3Token,
    table: &[u16; TABLE_SIZE],
    input: &[u8],
    lanes: &mut [Lane; LANES],
    output: &mut [u8],
) -> usize {
    let lim = input.len().saturating_sub(8 + MAX_REFILL_ADVANCE);
    let out_start = output.as_mut_ptr();
    let out_len = output.len();
    // SAFETY: Caller has validated that `output.len() == rounds * ROUND` and
    // that lanes 0..10 have `>= 8 + rounds * 7` bytes remaining in `input`
    // while lanes 10..12 are checked against `lim` before every round.
    let out_end = unsafe { out_start.add(out_len) };
    let final_pos = unsafe {
        huffman_rounds_naked(
            lanes.as_mut_ptr(),
            input.as_ptr(),
            table.as_ptr(),
            out_start,
            out_end,
            input.as_ptr().wrapping_add(lim),
        )
    };
    (out_end as usize - final_pos as usize) / ROUND
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "simd"))]
fn decode_batch_v3<const SINGLETON: bool>(
    token: X64V3Token,
    table: &[u16; TABLE_SIZE],
    input: &[u8],
    lanes: &mut [Lane; LANES],
    output: &mut [u8],
    rounds: usize,
) -> Result<usize, DecompressionError> {
    let (chunks, rest) = output.as_chunks_mut::<ROUND>();
    if !rest.is_empty() || chunks.len() != rounds {
        return Err(BAD);
    }
    let mut total_completed = 0usize;
    let mut end = chunks.len();
    if !SINGLETON {
        while end > 0 {
            let (Some(s_hi), Some(s_lo)) = (
                try_lane_windows6::<FAST_WIN_264>(input, lanes, 6),
                try_lane_windows6::<FAST_WIN_264>(input, lanes, 0),
            ) else {
                break;
            };
            let start = end.saturating_sub(FAST_TILE_36);
            let tile = &mut chunks[start..end];
            decode_pass6_fast_v3::<6, FAST_WIN_264, FAST_MASK_264>(
                token, table, &s_hi, lanes, tile,
            );
            decode_pass6_fast_v3::<0, FAST_WIN_264, FAST_MASK_264>(
                token, table, &s_lo, lanes, tile,
            );
            total_completed += tile.len();
            end = start;
        }
        while end > 0 {
            let (Some(s_hi), Some(s_lo)) = (
                try_lane_windows6::<FAST_WIN_72>(input, lanes, 6),
                try_lane_windows6::<FAST_WIN_72>(input, lanes, 0),
            ) else {
                break;
            };
            let start = end.saturating_sub(FAST_TILE_9);
            let tile = &mut chunks[start..end];
            decode_pass6_fast_v3::<6, FAST_WIN_72, FAST_MASK_72>(token, table, &s_hi, lanes, tile);
            decode_pass6_fast_v3::<0, FAST_WIN_72, FAST_MASK_72>(token, table, &s_lo, lanes, tile);
            total_completed += tile.len();
            end = start;
        }
    }
    while end > 0 {
        let start = end.saturating_sub(TILE_ROUNDS);
        let tile = &mut chunks[start..end];
        let tile_len = tile.len();
        let done = decode_pass6_checked_v3::<SINGLETON, 6, true>(token, table, input, lanes, tile)?;
        if done == 0 {
            break;
        }
        let pass2_tile = &mut tile[tile_len - done..];
        let _ =
            decode_pass6_checked_v3::<SINGLETON, 0, false>(token, table, input, lanes, pass2_tile)?;
        total_completed += done;
        if done < tile_len {
            break;
        }
        end = start;
    }
    Ok(total_completed)
}

fn decode_batch_scalar<const SINGLETON: bool>(
    table: &[u16; TABLE_SIZE],
    input: &[u8],
    lanes: &mut [Lane; LANES],
    output: &mut [u8],
    rounds: usize,
) -> Result<usize, DecompressionError> {
    let (chunks, rest) = output.as_chunks_mut::<ROUND>();
    if !rest.is_empty() || chunks.len() != rounds {
        return Err(BAD);
    }
    let mut total_completed = 0usize;
    let mut end = chunks.len();
    if !SINGLETON {
        while end > 0 {
            let (Some(s_hi), Some(s_lo)) = (
                try_lane_windows6::<FAST_WIN_264>(input, lanes, 6),
                try_lane_windows6::<FAST_WIN_264>(input, lanes, 0),
            ) else {
                break;
            };
            let start = end.saturating_sub(FAST_TILE_36);
            let tile = &mut chunks[start..end];
            decode_pass6_fast_scalar::<6, FAST_WIN_264, FAST_MASK_264>(table, &s_hi, lanes, tile);
            decode_pass6_fast_scalar::<0, FAST_WIN_264, FAST_MASK_264>(table, &s_lo, lanes, tile);
            total_completed += tile.len();
            end = start;
        }
        while end > 0 {
            let (Some(s_hi), Some(s_lo)) = (
                try_lane_windows6::<FAST_WIN_72>(input, lanes, 6),
                try_lane_windows6::<FAST_WIN_72>(input, lanes, 0),
            ) else {
                break;
            };
            let start = end.saturating_sub(FAST_TILE_9);
            let tile = &mut chunks[start..end];
            decode_pass6_fast_scalar::<6, FAST_WIN_72, FAST_MASK_72>(table, &s_hi, lanes, tile);
            decode_pass6_fast_scalar::<0, FAST_WIN_72, FAST_MASK_72>(table, &s_lo, lanes, tile);
            total_completed += tile.len();
            end = start;
        }
    }
    while end > 0 {
        let start = end.saturating_sub(TILE_ROUNDS);
        let tile = &mut chunks[start..end];
        let tile_len = tile.len();
        let done = decode_pass6_checked_scalar::<SINGLETON, 6, true>(table, input, lanes, tile)?;
        if done == 0 {
            break;
        }
        let pass2_tile = &mut tile[tile_len - done..];
        let _ =
            decode_pass6_checked_scalar::<SINGLETON, 0, false>(table, input, lanes, pass2_tile)?;
        total_completed += done;
        if done < tile_len {
            break;
        }
        end = start;
    }
    Ok(total_completed)
}

fn decode_batch<const SINGLETON: bool>(
    table: &[u16; TABLE_SIZE],
    input: &[u8],
    lanes: &mut [Lane; LANES],
    output: &mut [u8],
    rounds: usize,
) -> Result<usize, DecompressionError> {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "simd"))]
    if let Some(token) = X64V3Token::summon() {
        #[cfg(all(feature = "__unchecked", not(feature = "forbid-unsafe")))]
        if !SINGLETON {
            if output.len() != rounds * ROUND {
                return Err(BAD);
            }
            #[cfg(all(feature = "__asm", not(feature = "forbid-unsafe")))]
            return Ok(decode_batch_v3_asm(token, table, input, lanes, output));
        }
        return decode_batch_v3::<SINGLETON>(token, table, input, lanes, output, rounds);
    }
    decode_batch_scalar::<SINGLETON>(table, input, lanes, output, rounds)
}

pub(crate) fn decode(
    input: &[u8],
    output: &mut [u8],
    workspace: &mut Workspace,
    stop: &impl Stop,
) -> Result<(), DecompressionError> {
    let (lengths, input) = lengths(input)?;
    let singleton = build(workspace, &lengths)?;
    let table = &*workspace.table;

    // huffman_decoder.h:282-353. The size fields are outside the bit strings.
    let payload_size = input.len().checked_sub(SIZE_BYTES).ok_or(BAD)?;
    let (payload, sizes) = input.split_at(payload_size);
    let mut spans = [(0, 0); LANES];
    let mut at = 0_usize;
    for (k, size) in sizes.as_chunks::<2>().0.iter().enumerate() {
        let end = at
            .checked_add(usize::from(u16::from_le_bytes(*size)))
            .filter(|&end| end <= payload.len())
            .ok_or(BAD)?;
        spans[k] = (at, end);
        at = end;
    }
    spans[LANES - 1] = (at, payload.len());
    let mut lanes = core::array::from_fn(|k| {
        let (start, end) = spans[k];
        Lane::new(input, start, end)
    });

    let mut remaining = output;
    loop {
        stop.check()?;
        let mut round_limit = remaining.len().saturating_sub(1) / ROUND;
        for lane in &lanes[..LANES - 2] {
            let available = input.len().saturating_sub(lane.pos);
            let lane_rounds = if available >= 8 {
                (available - 8) / MAX_REFILL_ADVANCE
            } else {
                0
            };
            round_limit = round_limit.min(lane_rounds);
        }
        if round_limit == 0
            || input.len().saturating_sub(lanes[LANES - 2].pos) < 8 + MAX_REFILL_ADVANCE
            || input.len().saturating_sub(lanes[LANES - 1].pos) < 8 + MAX_REFILL_ADVANCE
        {
            break;
        }
        let batch_bytes = round_limit * ROUND;
        let split = remaining.len().checked_sub(batch_bytes).ok_or(BAD)?;
        let completed = if singleton {
            decode_batch::<true>(
                table,
                input,
                &mut lanes,
                &mut remaining[split..],
                round_limit,
            )?
        } else {
            decode_batch::<false>(
                table,
                input,
                &mut lanes,
                &mut remaining[split..],
                round_limit,
            )?
        };
        if completed == 0 {
            break;
        }
        let done = completed * ROUND;
        let keep = remaining.len().checked_sub(done).ok_or(BAD)?;
        remaining = &mut remaining[..keep];
    }

    for (j, dst) in remaining.iter_mut().rev().enumerate() {
        if j % 4096 == 0 {
            stop.check()?;
        }
        let lane = &mut lanes[j % LANES];
        let (value, width) = symbol(table, lane.bits);
        if lane.pos > lane.end {
            return Err(BAD);
        }
        let Some(available) =
            ((lane.end - lane.pos).min(8) * 8).checked_sub(lane.bits.leading_zeros() as usize)
        else {
            return Err(BAD);
        };
        if (singleton && width == 0) || width > available {
            return Err(BAD);
        }
        *dst = value;
        lane.refill(input, lane.bits >> width);
    }

    // A partly used final byte counts as used. Its remaining bits are padding.
    if lanes
        .iter()
        .any(|lane| lane.pos + usize::from(lane.bits.leading_zeros() != 0) != lane.end)
    {
        return Err(BAD);
    }
    Ok(())
}

/// Builds optimal length-limited canonical Huffman code lengths (`<= MAX_BITS = 11`)
/// using package-merge over a 256-symbol alphabet. Absent symbols get length 0;
/// a singleton symbol gets length 1. Returns total code bits.
#[cfg(feature = "compress")]
pub(crate) fn code_lengths(cnt: &[u32; 256], len: &mut [u8; 256]) -> u64 {
    let mut key = [0u64; 256];
    let mut m = 0usize;
    for (a, &c) in cnt.iter().enumerate() {
        len[a] = 0;
        if c != 0 {
            key[m] = (u64::from(c) << 8) | (a as u64);
            m += 1;
        }
    }
    if m == 0 {
        return 0;
    }
    if m == 1 {
        len[(key[0] & 255) as usize] = 1;
        return key[0] >> 8;
    }
    key[..m].sort_unstable();

    let mut leaf_w = [u64::MAX; 257];
    for i in 0..m {
        leaf_w[i] = key[i] >> 8;
    }

    const MAX_ITEMS: usize = 2 * 256 + 2;
    let mut w_a = [0u64; MAX_ITEMS];
    let mut w_b = [0u64; MAX_ITEMS];
    let mut leaves = [[0u16; MAX_ITEMS]; MAX_BITS];
    let mut prev_cnt = 0usize;
    let mut use_a_as_prev = true;

    for leaf_row in &mut leaves {
        let (prev, cur) = if use_a_as_prev {
            (&w_a[..], &mut w_b[..])
        } else {
            (&w_b[..], &mut w_a[..])
        };
        let pkg_cnt = prev_cnt / 2;
        let total = m + pkg_cnt;
        let mut i = 0usize;
        let mut j = 0usize;
        leaf_row[0] = 0;
        for k in 0..total {
            let pkg_w = if j < pkg_cnt {
                prev[2 * j].saturating_add(prev[2 * j + 1])
            } else {
                u64::MAX
            };
            let take_leaf = j >= pkg_cnt || (i < m && leaf_w[i] <= pkg_w);
            cur[k] = if take_leaf { leaf_w[i] } else { pkg_w };
            i += usize::from(take_leaf);
            j += usize::from(!take_leaf);
            leaf_row[k + 1] = i as u16;
        }
        use_a_as_prev = !use_a_as_prev;
        prev_cnt = total;
    }

    let mut add = [0u16; 257];
    let mut k = 2 * m - 2;
    for l in (0..MAX_BITS).rev() {
        if k == 0 {
            break;
        }
        let a = usize::from(leaves[l][k]);
        add[0] = add[0].wrapping_add(1);
        add[a] = add[a].wrapping_sub(1);
        k = 2 * (k - a);
    }

    let mut bits = 0u64;
    let mut cur_len = 0u16;
    for i in 0..m {
        cur_len = cur_len.wrapping_add(add[i]);
        let sym = (key[i] & 255) as usize;
        len[sym] = cur_len as u8;
        bits += (key[i] >> 8) * u64::from(cur_len);
    }
    bits
}

/// Returns the encoded table header size (sparse or flat) for `lengths`.
#[cfg(feature = "compress")]
#[inline]
pub(crate) fn table_size(lengths: &[u8; 256]) -> usize {
    let mut present = 0usize;
    for &l in lengths {
        present += usize::from(l != 0);
    }
    (1 + 32 + present.div_ceil(2)).min(1 + 128)
}

/// Exact encoded byte size of `encode_with_lengths(input, lengths)`, or `None`
/// if `input` is empty or any of the 12 interleaved lanes would overflow `u16`.
#[cfg(feature = "compress")]
pub(crate) fn coded_size(input: &[u8], lengths: &[u8; 256]) -> Option<usize> {
    if input.is_empty() {
        return None;
    }
    let mut bits = [0usize; LANES];
    let n = input.len();
    let mut lane = 0usize;
    for &b in input.iter().rev() {
        let l = usize::from(lengths[usize::from(b)]);
        if l == 0 {
            return None;
        }
        bits[lane] += l;
        lane += 1;
        if lane == LANES {
            lane = 0;
        }
    }
    let _ = n;
    let mut size = table_size(lengths) + SIZE_BYTES;
    for (idx, &b) in bits.iter().enumerate() {
        let bytes = b.div_ceil(8);
        if idx + 1 < LANES && bytes > usize::from(u16::MAX) {
            return None;
        }
        size += bytes;
    }
    Some(size)
}

/// Encodes `input` using precomputed `lengths` into `output` (appending to `output`).
/// Caller should ensure `coded_size(input, lengths).is_some()`.
#[cfg(feature = "compress")]
pub(crate) fn encode_with_lengths(
    input: &[u8],
    lengths: &[u8; 256],
    output: &mut alloc::vec::Vec<u8>,
) {
    let mut code = [0u32; 256];
    let mut width = [0usize; 256];
    if codes(lengths, |symbol, len, bits| {
        code[symbol] = u32::from(bits);
        width[symbol] = len;
    })
    .is_err()
    {
        return;
    }

    let tsize = table_size(lengths);
    if tsize < 129 {
        output.push(1);
        let mut bitmap = [0u8; 32];
        for (symbol, &len) in lengths.iter().enumerate() {
            if len != 0 {
                bitmap[symbol >> 3] |= 1 << (symbol & 7);
            }
        }
        output.extend_from_slice(&bitmap);
        let mut nibs = [0u8; 128];
        let mut nib_len = 0usize;
        let mut lo_slot = true;
        for &len in lengths {
            if len != 0 {
                if lo_slot {
                    nibs[nib_len] = len;
                } else {
                    nibs[nib_len] |= len << 4;
                    nib_len += 1;
                }
                lo_slot = !lo_slot;
            }
        }
        if !lo_slot {
            nib_len += 1;
        }
        output.extend_from_slice(&nibs[..nib_len]);
    } else {
        output.push(0);
        let mut flat = [0u8; 128];
        for (i, pair) in lengths.as_chunks::<2>().0.iter().enumerate() {
            flat[i] = pair[0] | (pair[1] << 4);
        }
        output.extend_from_slice(&flat);
    }

    let n = input.len();
    let mut sizes = [0u8; SIZE_BYTES];
    for lane in 0..LANES {
        let start = output.len();
        let mut bits = 0u64;
        let mut count = 0usize;
        let mut j = lane;
        while j < n {
            let symbol = usize::from(input[n - 1 - j]);
            bits |= u64::from(code[symbol]) << count;
            count += width[symbol];
            if count >= 32 {
                output.extend_from_slice(&(bits as u32).to_le_bytes());
                bits >>= 32;
                count -= 32;
            }
            j += LANES;
        }
        while count >= 8 {
            output.push(bits as u8);
            bits >>= 8;
            count -= 8;
        }
        if count != 0 {
            output.push(bits as u8);
        }
        if lane + 1 != LANES {
            let lane_len = (output.len() - start) as u16;
            sizes[lane * 2..lane * 2 + 2].copy_from_slice(&lane_len.to_le_bytes());
        }
    }
    output.extend_from_slice(&sizes);
}

/// Builds length-limited canonical Huffman code lengths (`<= MAX_BITS = 11`)
/// for a 256-symbol alphabet using fixed stack storage.
#[cfg(all(test, feature = "compress"))]
fn build_lengths(freqs: &[u64; 256]) -> [u8; 256] {
    let mut cnt = [0u32; 256];
    let mut max_f = 0u64;
    for &f in freqs {
        if f > max_f {
            max_f = f;
        }
    }
    let shift = if max_f > u64::from(u32::MAX) {
        (64 - max_f.leading_zeros()).saturating_sub(31)
    } else {
        0
    };
    for (d, &f) in cnt.iter_mut().zip(freqs.iter()) {
        *d = if f == 0 {
            0
        } else {
            ((f >> shift) as u32).max(1)
        };
    }
    let mut lens = [0u8; 256];
    code_lengths(&cnt, &mut lens);
    lens
}

#[cfg(feature = "compress")]
#[allow(dead_code)]
pub(crate) fn encode(input: &[u8], output: &mut alloc::vec::Vec<u8>) {
    output.clear();
    if input.len() <= 64 {
        return;
    }
    let mut freqs = [0u32; 256];
    for &value in input {
        freqs[usize::from(value)] += 1;
    }
    let mut lengths = [0u8; 256];
    code_lengths(&freqs, &mut lengths);
    if coded_size(input, &lengths).is_none() {
        return;
    }
    encode_with_lengths(input, &lengths, output);
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::{vec, vec::Vec};
    use enough::Unstoppable;

    #[test]
    fn interleaved_rounds_keep_singleton_and_lane_padding_checks() {
        let mut packet = vec![0; 129];
        packet[1 + 37 / 2] = 0x10;
        let lane_bytes = 145_usize.div_ceil(8);
        packet.resize(129 + LANES * lane_bytes, 0);
        for _ in 1..LANES {
            packet.extend_from_slice(&(lane_bytes as u16).to_le_bytes());
        }
        let mut out = vec![0; LANES * 145];
        let mut ws = Workspace::try_new().unwrap();
        decode(&packet, &mut out, &mut ws, &Unstoppable).unwrap();
        assert!(out.iter().all(|&value| value == 37));

        // Only unused bits of the lane's last byte are padding.
        packet[129 + lane_bytes - 1] = 0xfe;
        decode(&packet, &mut out, &mut ws, &Unstoppable).unwrap();
        assert!(out.iter().all(|&value| value == 37));

        for at in [129, 129 + lane_bytes - 1] {
            packet[at] |= 1;
            assert_eq!(decode(&packet, &mut out, &mut ws, &Unstoppable), Err(BAD));
            packet[at] &= !1;
        }

        let end = packet.len() - SIZE_BYTES;
        let shortened: Vec<u8> = packet[..end - 1]
            .iter()
            .chain(&packet[end..])
            .copied()
            .collect();
        assert_eq!(
            decode(&shortened, &mut out, &mut ws, &Unstoppable),
            Err(BAD)
        );
        packet.insert(end, 0);
        assert_eq!(decode(&packet, &mut out, &mut ws, &Unstoppable), Err(BAD));
    }

    #[test]
    fn sparse_lengths_decode_and_reject_zero_length() {
        let lane_bytes = 145_usize.div_ceil(8);
        let mut packet = vec![1];
        let mut bitmap = [0; 32];
        bitmap[37 / 8] = 1 << (37 % 8);
        packet.extend_from_slice(&bitmap);
        packet.push(1);
        packet.resize(packet.len() + LANES * lane_bytes, 0);
        for _ in 1..LANES {
            packet.extend_from_slice(&(lane_bytes as u16).to_le_bytes());
        }
        let mut out = vec![0; LANES * 145];
        let mut ws = Workspace::try_new().unwrap();
        decode(&packet, &mut out, &mut ws, &Unstoppable).unwrap();
        assert!(out.iter().all(|&value| value == 37));

        packet[33] = 0;
        assert_eq!(decode(&packet, &mut out, &mut ws, &Unstoppable), Err(BAD));
    }

    #[test]
    fn malformed_fast_batch_exhausting_short_lane_refuses_without_underflow() {
        // Craft a complete 2-symbol code (length 1 each -> 0 and 1), 1 full fast
        // round (60 symbols = 5 bits/lane) + 2 tail symbols, where lane 0 has
        // end = 0 bytes while the full payload has plenty of bytes for the fast
        // batch to run. After the fast round, lane 0 has pos == 0 == end with
        // leading_zeros == 5; the tail must refuse cleanly without underflow.
        let mut packet = vec![1u8];
        let mut bitmap = [0u8; 32];
        bitmap[0] = 0b0000_0011; // symbols 0 and 1
        packet.extend_from_slice(&bitmap);
        packet.push(0x11); // both length 1
        // 12 lanes: lane 0 gets 0 bytes, lanes 1..12 get 20 bytes each.
        let lane_len = 20usize;
        packet.resize(packet.len() + 11 * lane_len, 0);
        // Size fields for lanes 0..11
        packet.extend_from_slice(&0_u16.to_le_bytes());
        for _ in 1..(LANES - 1) {
            packet.extend_from_slice(&(lane_len as u16).to_le_bytes());
        }
        let mut out = vec![0u8; ROUND + 2];
        let mut ws = Workspace::try_new().unwrap();
        assert_eq!(decode(&packet, &mut out, &mut ws, &Unstoppable), Err(BAD));
    }

    #[cfg(feature = "compress")]
    #[test]
    fn build_lengths_fibonacci_is_complete_within_max_bits() {
        let mut freqs = [0u64; 256];
        let (mut a, mut b) = (1u64, 1u64);
        for slot in &mut freqs[..40] {
            *slot = a;
            let c = a + b;
            a = b;
            b = c;
        }
        let lens = build_lengths(&freqs);
        assert!(
            lens[..40]
                .iter()
                .all(|&l| (1..=MAX_BITS as u8).contains(&l))
        );
        assert!(lens[40..].iter().all(|&l| l == 0));
        let kraft: u64 = lens
            .iter()
            .filter(|&&l| l > 0)
            .map(|&l| 1u64 << (MAX_BITS as u32 - u32::from(l)))
            .sum();
        assert_eq!(kraft, 1u64 << MAX_BITS);
    }
}
