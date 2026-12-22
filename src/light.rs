//! Pure-Rust misa77 Light stream (`0x00`) decoder and encoder.
//!
//! Decoder requires zero heap allocation (`no_std` without `alloc`) and is
//! `#![forbid(unsafe_code)]`. Uses fixed-size array windows over 4-token
//! unrolled inner loops so LLVM eliminates bounds checks while keeping the hot
//! loop compact inside L1i / uop-cache.
//!
//! Format specification and `LightFast` matchfinder strategy based on upstream
//! misa77 v0.9.0 (`8d437fe4`), `src/decompressor_zoo/light_safe_dimpl.h` and
//! `src/compressor_zoo/light_blitz_cimpl.h`.
//! Copyright (c) 2026 Shreyas Ghildiyal. See `LICENSE-MIT`.

#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "simd"))]
use archmage::{SimdToken, X64V3Token};
use enough::Stop;

use crate::error::DecompressionError;
use crate::header::{HEADER_SIZE, LIGHT_LITERAL_SUFFIX, LIGHT_SMALL_LIM};

const BAD: DecompressionError = DecompressionError::BadData;

const EXT_HEADER_SIZE: usize = 16;
const CHUNK: usize = 32;
const LIT_FAST_COPY: usize = 16;
const HASHTAB_LAG: usize = 32;
const DIS_LIM: usize = 1 << 16;
const MIN_DIS: usize = HASHTAB_LAG + 1; // 33
const MAX_DIS: usize = HASHTAB_LAG + DIS_LIM; // 65_568
const MIN_MATCH_LEN: usize = 4;
const MAX_MATCH_LEN: usize = 32;
const TOKEN_LEN: usize = 3;
const TOKEN_MATCH_BITS: u32 = 5;
const TOKEN_MATCH_MASK: usize = (1 << TOKEN_MATCH_BITS) - 1; // 31
const TOKEN_LIT_MAX: usize = 7;
const GROUP_LIT_MAX: usize = CHUNK;
// Token byte low 5 bits encode match_len in 3..=34 (valid encoders emit 4..=32).
const TOKEN_MATCH_MAX: usize = TOKEN_MATCH_MASK + MIN_MATCH_LEN - 1; // 34
const TOKEN_OUT_MAX: usize = GROUP_LIT_MAX + TOKEN_MATCH_MAX; // 66

// Large window borrowed once per ~60-80 tokens for tight 4-token unrolled loops.
const QUAD: usize = 4;
const QUAD_CTL: usize = QUAD * (TOKEN_LEN + 1); // 16
const QUAD_LIT: usize = QUAD * GROUP_LIT_MAX; // 128
const QUAD_OUT: usize = QUAD * TOKEN_OUT_MAX; // 264

const BIG_CTL_WIN: usize = 512;
const BIG_LIT_BUDGET: usize = 2048;
const BIG_LIT_WIN: usize = BIG_LIT_BUDGET + CHUNK; // 2080
const BIG_SRC_MIN: usize = BIG_CTL_WIN + BIG_LIT_BUDGET; // 2560
const BIG_OUT_BUDGET: usize = 8192;
const BIG_OUT_WIN: usize = MAX_DIS + BIG_OUT_BUDGET; // 73_760

// Small fallback window for near-tail / small buffers.
const SM_CTL_WIN: usize = QUAD_CTL; // 16
const SM_LIT_BUDGET: usize = QUAD_LIT; // 128
const SM_LIT_WIN: usize = SM_LIT_BUDGET + CHUNK; // 160
const SM_SRC_MIN: usize = SM_CTL_WIN + SM_LIT_BUDGET; // 144

const _: () = assert!(u16::MAX as usize + MIN_DIS == MAX_DIS);
const _: () = assert!(MIN_DIS > CHUNK);
const _: () = assert!(LIGHT_LITERAL_SUFFIX >= CHUNK);
const _: () = assert!(BIG_OUT_BUDGET >= QUAD_OUT + CHUNK);

#[derive(Clone, Copy)]
struct Cursor {
    control: usize,
    literals: usize,
    out: usize,
}

#[inline(always)]
fn load_arr<const N: usize>(buf: &[u8], at: usize) -> Option<[u8; N]> {
    buf.get(at..)?.first_chunk::<N>().copied()
}

#[inline(always)]
fn store_arr<const N: usize>(buf: &mut [u8], at: usize, chunk: [u8; N]) -> bool {
    if let Some(dst) = buf.get_mut(at..).and_then(|s| s.first_chunk_mut::<N>()) {
        *dst = chunk;
        true
    } else {
        false
    }
}

#[inline(always)]
fn borrow_arr<const N: usize>(buf: &[u8], at: usize) -> Option<&[u8; N]> {
    buf.get(at..)?.first_chunk::<N>()
}

#[inline(always)]
fn borrow_arr_mut<const N: usize>(buf: &mut [u8], at: usize) -> Option<&mut [u8; N]> {
    buf.get_mut(at..)?.first_chunk_mut::<N>()
}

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

/// Runs a single token inside a fixed-size `Main` window anchored at
/// `dst[out_base - MAX_DIS .. out_base + BIG_OUT_BUDGET]`.
///
/// `at` starts at `MAX_DIS` and only increases, so `at >= MAX_DIS >= dis`
/// holds across every iteration without per-token distance checks.
#[inline(always)]
fn step_main<const CTL_W: usize, const LIT_W: usize, const OUT_W: usize>(
    ctl: &[u8; CTL_W],
    lits: &[u8; LIT_W],
    win: &mut [u8; OUT_W],
    ctl_at: &mut usize,
    lit: &mut usize,
    at: &mut usize,
) -> bool {
    let Some(&token) = ctl.get(*ctl_at) else {
        return false;
    };
    let m_sub = (usize::from(token) & TOKEN_MATCH_MASK).wrapping_sub(1);
    if unlikely(m_sub > MAX_MATCH_LEN - MIN_MATCH_LEN) {
        return false;
    }
    let Some(dbytes) = load_arr::<2>(ctl, *ctl_at + 1) else {
        return false;
    };
    let dis = usize::from(u16::from_le_bytes(dbytes)) + MIN_DIS;
    let base = *at;
    let dst_at = if unlikely(token >= 0xe0) {
        let Some(&extra) = ctl.get(*ctl_at + TOKEN_LEN) else {
            return false;
        };
        if unlikely(usize::from(extra) > GROUP_LIT_MAX - TOKEN_LIT_MAX) {
            return false;
        }
        let ll = TOKEN_LIT_MAX + usize::from(extra);
        *ctl_at += TOKEN_LEN + 1;
        *lit -= ll;
        let Some(lit32) = load_arr::<CHUNK>(lits, *lit) else {
            return false;
        };
        if !store_arr::<CHUNK>(win, base, lit32) {
            return false;
        }
        base + ll
    } else {
        let ll = usize::from(token >> TOKEN_MATCH_BITS);
        *ctl_at += TOKEN_LEN;
        *lit -= ll;
        let Some(lit16) = load_arr::<LIT_FAST_COPY>(lits, *lit) else {
            return false;
        };
        if !store_arr::<LIT_FAST_COPY>(win, base, lit16) {
            return false;
        }
        base + ll
    };
    let Some(mchunk) = load_arr::<CHUNK>(win, dst_at - dis) else {
        return false;
    };
    if !store_arr::<CHUNK>(win, dst_at, mchunk) {
        return false;
    }
    *at = dst_at + (m_sub + MIN_MATCH_LEN);
    true
}

/// Runs a single token inside a fixed-size `Prefix` window `dst[0..OUT_W]`
/// (distance-checked against `at`).
#[inline(always)]
fn step_prefix<const CTL_W: usize, const LIT_W: usize, const OUT_W: usize>(
    ctl: &[u8; CTL_W],
    lits: &[u8; LIT_W],
    win: &mut [u8; OUT_W],
    ctl_at: &mut usize,
    lit: &mut usize,
    at: &mut usize,
) -> bool {
    let Some(&token) = ctl.get(*ctl_at) else {
        return false;
    };
    let m_sub = (usize::from(token) & TOKEN_MATCH_MASK).wrapping_sub(1);
    if unlikely(m_sub > MAX_MATCH_LEN - MIN_MATCH_LEN) {
        return false;
    }
    let Some(dbytes) = load_arr::<2>(ctl, *ctl_at + 1) else {
        return false;
    };
    let dis = usize::from(u16::from_le_bytes(dbytes)) + MIN_DIS;
    let base = *at;
    let dst_at = if unlikely(token >= 0xe0) {
        let Some(&extra) = ctl.get(*ctl_at + TOKEN_LEN) else {
            return false;
        };
        if unlikely(usize::from(extra) > GROUP_LIT_MAX - TOKEN_LIT_MAX) {
            return false;
        }
        let ll = TOKEN_LIT_MAX + usize::from(extra);
        let dst_at = base + ll;
        if unlikely(dis > dst_at) {
            return false;
        }
        *ctl_at += TOKEN_LEN + 1;
        *lit -= ll;
        let Some(lit32) = load_arr::<CHUNK>(lits, *lit) else {
            return false;
        };
        if !store_arr::<CHUNK>(win, base, lit32) {
            return false;
        }
        dst_at
    } else {
        let ll = usize::from(token >> TOKEN_MATCH_BITS);
        let dst_at = base + ll;
        if unlikely(dis > dst_at) {
            return false;
        }
        *ctl_at += TOKEN_LEN;
        *lit -= ll;
        let Some(lit16) = load_arr::<LIT_FAST_COPY>(lits, *lit) else {
            return false;
        };
        if !store_arr::<LIT_FAST_COPY>(win, base, lit16) {
            return false;
        }
        dst_at
    };
    let Some(mchunk) = load_arr::<CHUNK>(win, dst_at - dis) else {
        return false;
    };
    if !store_arr::<CHUNK>(win, dst_at, mchunk) {
        return false;
    }
    *at = dst_at + (m_sub + MIN_MATCH_LEN);
    true
}

#[cold]
#[inline(never)]
fn copy_long_slice(
    src: &[u8],
    src_start: usize,
    src_end: usize,
    dst: &mut [u8],
    dst_start: usize,
    dst_end: usize,
) -> Result<(), DecompressionError> {
    let src_lits = src.get(src_start..src_end).ok_or(BAD)?;
    let dst_lits = dst.get_mut(dst_start..dst_end).ok_or(BAD)?;
    dst_lits.copy_from_slice(src_lits);
    Ok(())
}

/// Inline AVX2-friendly fast handler for extended literal runs (`lit_len >= 33`)
/// right after a window bails, avoiding `checked_step` call overhead.
#[inline(always)]
fn try_ext_step(
    src: &[u8],
    dst: &mut [u8],
    cursor: &mut Cursor,
    end: usize,
) -> Result<bool, DecompressionError> {
    let Some([token, d0, d1, extra0]) = load_arr::<4>(src, cursor.control) else {
        return Ok(false);
    };
    if token < 0xe0 {
        return Ok(false);
    }
    let mut next_ctl = cursor.control + TOKEN_LEN + 1;
    let mut lit_len = TOKEN_LIT_MAX + usize::from(extra0);
    if unlikely(extra0 == u8::MAX) {
        lit_len = lit_len
            .checked_add(read_extension(src, &mut next_ctl, cursor.literals)?)
            .ok_or(BAD)?;
    }
    let m_sub = (usize::from(token) & TOKEN_MATCH_MASK).wrapping_sub(1);
    if unlikely(m_sub > MAX_MATCH_LEN - MIN_MATCH_LEN) {
        return Err(BAD);
    }
    let match_len = m_sub + MIN_MATCH_LEN;
    let dis = usize::from(u16::from_le_bytes([d0, d1])) + MIN_DIS;
    if lit_len > cursor.literals.saturating_sub(next_ctl) {
        return Err(BAD);
    }
    let after = cursor.out.checked_add(lit_len).ok_or(BAD)?;
    if after.checked_add(match_len).is_none_or(|e| e > end) || dis > after {
        return Err(BAD);
    }
    let new_lit = cursor.literals - lit_len;
    if lit_len <= 2 * CHUNK {
        let c0 = load_arr::<CHUNK>(src, new_lit).ok_or(BAD)?;
        if !store_arr::<CHUNK>(dst, cursor.out, c0) {
            return Err(BAD);
        }
        if lit_len > CHUNK {
            let c1 = load_arr::<CHUNK>(src, new_lit + CHUNK).ok_or(BAD)?;
            if !store_arr::<CHUNK>(dst, cursor.out + CHUNK, c1) {
                return Err(BAD);
            }
        }
    } else {
        copy_long_slice(src, new_lit, cursor.literals, dst, cursor.out, after)?;
    }
    let mchunk = load_arr::<CHUNK>(dst, after - dis).ok_or(BAD)?;
    if !store_arr::<CHUNK>(dst, after, mchunk) {
        return Err(BAD);
    }
    cursor.control = next_ctl;
    cursor.literals = new_lit;
    cursor.out = after + match_len;
    Ok(true)
}

#[inline(always)]
#[allow(clippy::manual_range_contains)]
fn run_main_window(
    ctl: &[u8; BIG_CTL_WIN],
    lits: &[u8; BIG_LIT_WIN],
    win: &mut [u8; BIG_OUT_WIN],
) -> (usize, usize, usize, bool) {
    let mut ctl_at = 0usize;
    let mut lit = BIG_LIT_BUDGET;
    let mut at = MAX_DIS;
    let mut ok = true;
    while ctl_at <= BIG_CTL_WIN - QUAD_CTL
        && lit >= QUAD_LIT
        && lit <= BIG_LIT_BUDGET
        && at >= MAX_DIS
        && at <= BIG_OUT_WIN - QUAD_OUT
    {
        if !(step_main(ctl, lits, win, &mut ctl_at, &mut lit, &mut at)
            && step_main(ctl, lits, win, &mut ctl_at, &mut lit, &mut at)
            && step_main(ctl, lits, win, &mut ctl_at, &mut lit, &mut at)
            && step_main(ctl, lits, win, &mut ctl_at, &mut lit, &mut at))
        {
            ok = false;
            break;
        }
    }
    (ctl_at, BIG_LIT_BUDGET - lit, at - MAX_DIS, ok)
}

#[inline(always)]
#[allow(clippy::manual_range_contains)]
fn run_prefix_window(
    ctl: &[u8; BIG_CTL_WIN],
    lits: &[u8; BIG_LIT_WIN],
    win: &mut [u8; BIG_OUT_WIN],
    out_start: usize,
) -> (usize, usize, usize, bool) {
    let mut ctl_at = 0usize;
    let mut lit = BIG_LIT_BUDGET;
    let mut at = out_start;
    let mut ok = true;
    while ctl_at <= BIG_CTL_WIN - QUAD_CTL
        && lit >= QUAD_LIT
        && lit <= BIG_LIT_BUDGET
        && at < MAX_DIS
    {
        if !(step_prefix(ctl, lits, win, &mut ctl_at, &mut lit, &mut at)
            && step_prefix(ctl, lits, win, &mut ctl_at, &mut lit, &mut at)
            && step_prefix(ctl, lits, win, &mut ctl_at, &mut lit, &mut at)
            && step_prefix(ctl, lits, win, &mut ctl_at, &mut lit, &mut at))
        {
            ok = false;
            break;
        }
    }
    (ctl_at, BIG_LIT_BUDGET - lit, at - out_start, ok)
}

#[inline(always)]
fn step_whole(
    ctl: &[u8; SM_CTL_WIN],
    lits: &[u8; SM_LIT_WIN],
    dst: &mut [u8],
    ctl_at: &mut usize,
    lit: &mut usize,
    at: &mut usize,
) -> bool {
    let Some(&token) = ctl.get(*ctl_at) else {
        return false;
    };
    let m_sub = (usize::from(token) & TOKEN_MATCH_MASK).wrapping_sub(1);
    if unlikely(m_sub > MAX_MATCH_LEN - MIN_MATCH_LEN) {
        return false;
    }
    let Some(dbytes) = load_arr::<2>(ctl, *ctl_at + 1) else {
        return false;
    };
    let dis = usize::from(u16::from_le_bytes(dbytes)) + MIN_DIS;
    let match_len = m_sub + MIN_MATCH_LEN;
    let base = *at;
    let lit_len = if token < 0xe0 {
        let ll = usize::from(token >> TOKEN_MATCH_BITS);
        if dis > base + ll {
            return false;
        }
        *ctl_at += TOKEN_LEN;
        *lit -= ll;
        let Some(lit16) = load_arr::<LIT_FAST_COPY>(lits, *lit) else {
            return false;
        };
        if !store_arr::<LIT_FAST_COPY>(dst, base, lit16) {
            return false;
        }
        ll
    } else {
        let Some(&extra) = ctl.get(*ctl_at + TOKEN_LEN) else {
            return false;
        };
        if usize::from(extra) > GROUP_LIT_MAX - TOKEN_LIT_MAX {
            return false;
        }
        let ll = TOKEN_LIT_MAX + usize::from(extra);
        if dis > base + ll {
            return false;
        }
        *ctl_at += TOKEN_LEN + 1;
        *lit -= ll;
        let Some(lit32) = load_arr::<CHUNK>(lits, *lit) else {
            return false;
        };
        if !store_arr::<CHUNK>(dst, base, lit32) {
            return false;
        }
        ll
    };
    let dst_at = base + lit_len;
    let Some(mchunk) = load_arr::<CHUNK>(dst, dst_at - dis) else {
        return false;
    };
    if !store_arr::<CHUNK>(dst, dst_at, mchunk) {
        return false;
    }
    *at = base + (lit_len + match_len);
    true
}

fn read_extension(
    src: &[u8],
    control: &mut usize,
    limit: usize,
) -> Result<usize, DecompressionError> {
    let mut total = 0usize;
    loop {
        if *control >= limit {
            return Err(BAD);
        }
        let byte = *src.get(*control).ok_or(BAD)?;
        *control += 1;
        total = total.checked_add(usize::from(byte)).ok_or(BAD)?;
        if byte != u8::MAX {
            return Ok(total);
        }
    }
}

#[inline(always)]
fn checked_step_body(
    src: &[u8],
    dst: &mut [u8],
    cursor: &mut Cursor,
    end: usize,
) -> Result<(), DecompressionError> {
    if cursor.literals.saturating_sub(cursor.control) < TOKEN_LEN {
        return Err(BAD);
    }
    let [token, d0, d1] = load_arr::<3>(src, cursor.control).ok_or(BAD)?;
    cursor.control += TOKEN_LEN;
    let mut lit_len = usize::from(token >> TOKEN_MATCH_BITS);
    if lit_len == TOKEN_LIT_MAX {
        lit_len = lit_len
            .checked_add(read_extension(src, &mut cursor.control, cursor.literals)?)
            .ok_or(BAD)?;
    }
    let m_sub = (usize::from(token) & TOKEN_MATCH_MASK).wrapping_sub(1);
    if m_sub > MAX_MATCH_LEN - MIN_MATCH_LEN {
        return Err(BAD);
    }
    let match_len = m_sub + MIN_MATCH_LEN;
    let dis = usize::from(u16::from_le_bytes([d0, d1])) + MIN_DIS;

    if lit_len > cursor.literals.saturating_sub(cursor.control) {
        return Err(BAD);
    }
    let after = cursor.out.checked_add(lit_len).ok_or(BAD)?;
    if after.checked_add(match_len).is_none_or(|e| e > end) || dis > after {
        return Err(BAD);
    }
    cursor.literals -= lit_len;
    if lit_len > 2 * CHUNK {
        let src_lits = src
            .get(cursor.literals..cursor.literals + lit_len)
            .ok_or(BAD)?;
        let dst_lits = dst.get_mut(cursor.out..after).ok_or(BAD)?;
        dst_lits.copy_from_slice(src_lits);
    } else if lit_len <= LIT_FAST_COPY {
        let c0 = load_arr::<LIT_FAST_COPY>(src, cursor.literals).ok_or(BAD)?;
        if !store_arr::<LIT_FAST_COPY>(dst, cursor.out, c0) {
            return Err(BAD);
        }
    } else {
        let c0 = load_arr::<CHUNK>(src, cursor.literals).ok_or(BAD)?;
        if !store_arr::<CHUNK>(dst, cursor.out, c0) {
            return Err(BAD);
        }
        if lit_len > CHUNK {
            let c1 = load_arr::<CHUNK>(src, cursor.literals + CHUNK).ok_or(BAD)?;
            if !store_arr::<CHUNK>(dst, cursor.out + CHUNK, c1) {
                return Err(BAD);
            }
        }
    }
    let (history, tail) = dst.split_at_mut(after);
    let mchunk = load_arr::<CHUNK>(history, after - dis).ok_or(BAD)?;
    if !store_arr::<CHUNK>(tail, 0, mchunk) {
        return Err(BAD);
    }
    cursor.out = after + match_len;
    Ok(())
}

#[cold]
#[inline(never)]
fn checked_step_scalar(
    src: &[u8],
    dst: &mut [u8],
    cursor: &mut Cursor,
    end: usize,
) -> Result<(), DecompressionError> {
    checked_step_body(src, dst, cursor, end)
}

#[cfg(feature = "simd")]
#[archmage::attune(wrap, inline(never))]
#[cold]
fn checked_step_v3(
    _token: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    cursor: &mut Cursor,
    end: usize,
) -> Result<(), DecompressionError> {
    checked_step_body(src, dst, cursor, end)
}

#[inline(always)]
fn decode_impl<const USE_V3_STEP: bool>(
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "simd"))] v3: Option<
        X64V3Token,
    >,
    src: &[u8],
    dst: &mut [u8],
    suffix_start: usize,
    token_output_end: usize,
    stop: &impl Stop,
) -> Result<(), DecompressionError> {
    let mut cursor = Cursor {
        control: EXT_HEADER_SIZE,
        literals: suffix_start,
        out: 0,
    };

    let call_checked = |cursor: &mut Cursor, dst: &mut [u8]| -> Result<(), DecompressionError> {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "simd"))]
        if USE_V3_STEP && let Some(tok) = v3 {
            return checked_step_v3(tok, src, dst, cursor, token_output_end);
        }
        checked_step_scalar(src, dst, cursor, token_output_end)
    };

    if dst.len() >= BIG_OUT_WIN {
        // Phase 1: Prefix (`out < MAX_DIS`), large fixed window anchored at 0.
        let mut iters = 0u32;
        while cursor.out < MAX_DIS
            && cursor.literals - cursor.control >= BIG_SRC_MIN
            && token_output_end - cursor.out >= QUAD_OUT
        {
            if iters & 15 == 0 {
                stop.check()?;
            }
            iters = iters.wrapping_add(1);
            let ctl = borrow_arr::<BIG_CTL_WIN>(src, cursor.control).ok_or(BAD)?;
            let lits =
                borrow_arr::<BIG_LIT_WIN>(src, cursor.literals - BIG_LIT_BUDGET).ok_or(BAD)?;
            let win = borrow_arr_mut::<BIG_OUT_WIN>(dst, 0).ok_or(BAD)?;
            let (dc, dl, dout, ok) = run_prefix_window(ctl, lits, win, cursor.out);
            cursor.control += dc;
            cursor.literals -= dl;
            cursor.out += dout;
            if !ok && !try_ext_step(src, dst, &mut cursor, token_output_end)? {
                call_checked(&mut cursor, dst)?;
            }
        }

        // Phase 2: Main (`out >= MAX_DIS`), large fixed window anchored at `out - MAX_DIS`.
        let mut iters = 0u32;
        while cursor.out >= MAX_DIS
            && cursor.literals - cursor.control >= BIG_SRC_MIN
            && token_output_end - cursor.out >= BIG_OUT_BUDGET
        {
            if iters & 15 == 0 {
                stop.check()?;
            }
            iters = iters.wrapping_add(1);
            let ctl = borrow_arr::<BIG_CTL_WIN>(src, cursor.control).ok_or(BAD)?;
            let lits =
                borrow_arr::<BIG_LIT_WIN>(src, cursor.literals - BIG_LIT_BUDGET).ok_or(BAD)?;
            let win = borrow_arr_mut::<BIG_OUT_WIN>(dst, cursor.out - MAX_DIS).ok_or(BAD)?;
            let (dc, dl, dout, ok) = run_main_window(ctl, lits, win);
            cursor.control += dc;
            cursor.literals -= dl;
            cursor.out += dout;
            if !ok && !try_ext_step(src, dst, &mut cursor, token_output_end)? {
                call_checked(&mut cursor, dst)?;
            }
        }
    }

    // Small-window cleanup + small-buffer fast path.
    let mut tail_steps = 0u32;
    while cursor.control < cursor.literals {
        while cursor.literals - cursor.control >= SM_SRC_MIN
            && token_output_end - cursor.out >= QUAD_OUT
        {
            if tail_steps & 63 == 0 {
                stop.check()?;
            }
            tail_steps = tail_steps.wrapping_add(1);
            let ctl = borrow_arr::<SM_CTL_WIN>(src, cursor.control).ok_or(BAD)?;
            let lits = borrow_arr::<SM_LIT_WIN>(src, cursor.literals - SM_LIT_BUDGET).ok_or(BAD)?;
            let mut ctl_at = 0usize;
            let mut lit = SM_LIT_BUDGET;
            let mut at = cursor.out;
            let ok = step_whole(ctl, lits, dst, &mut ctl_at, &mut lit, &mut at)
                && step_whole(ctl, lits, dst, &mut ctl_at, &mut lit, &mut at)
                && step_whole(ctl, lits, dst, &mut ctl_at, &mut lit, &mut at)
                && step_whole(ctl, lits, dst, &mut ctl_at, &mut lit, &mut at);
            cursor.control += ctl_at;
            cursor.literals -= SM_LIT_BUDGET - lit;
            cursor.out = at;
            if !ok {
                call_checked(&mut cursor, dst)?;
            }
        }
        if cursor.control < cursor.literals {
            if tail_steps & 1023 == 0 {
                stop.check()?;
            }
            tail_steps = tail_steps.wrapping_add(1);
            call_checked(&mut cursor, dst)?;
        }
    }

    if cursor.control != cursor.literals || cursor.out != token_output_end {
        return Err(BAD);
    }
    let dst_tail = dst.get_mut(token_output_end..).ok_or(BAD)?;
    let src_tail = src.get(suffix_start..).ok_or(BAD)?;
    if dst_tail.len() != src_tail.len() {
        return Err(BAD);
    }
    dst_tail.copy_from_slice(src_tail);
    Ok(())
}

#[cfg(feature = "simd")]
#[archmage::attune(wrap, inline(never))]
fn decode_v3(
    token: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    suffix_start: usize,
    token_output_end: usize,
    stop: &impl Stop,
) -> Result<(), DecompressionError> {
    decode_impl::<true>(Some(token), src, dst, suffix_start, token_output_end, stop)
}

#[inline(never)]
fn decode_scalar(
    src: &[u8],
    dst: &mut [u8],
    suffix_start: usize,
    token_output_end: usize,
    stop: &impl Stop,
) -> Result<(), DecompressionError> {
    decode_impl::<false>(
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "simd"))]
        None,
        src,
        dst,
        suffix_start,
        token_output_end,
        stop,
    )
}

/// Decodes a misa77 Light stream (`0x00`) whose 8-byte header has already been
/// validated and whose declared decompressed length equals `dst.len()`.
pub(crate) fn decode(
    src: &[u8],
    dst: &mut [u8],
    stop: &impl Stop,
) -> Result<(), DecompressionError> {
    if dst.len() <= LIGHT_SMALL_LIM {
        let payload = src.get(HEADER_SIZE..).ok_or(BAD)?;
        if payload.len() != dst.len() {
            return Err(BAD);
        }
        dst.copy_from_slice(payload);
        return Ok(());
    }
    let suffix_bytes = src
        .get(HEADER_SIZE..EXT_HEADER_SIZE)
        .and_then(|s| s.first_chunk::<8>())
        .ok_or(BAD)?;
    let literal_suffix_cnt = usize::try_from(u64::from_le_bytes(*suffix_bytes)).map_err(|_| BAD)?;
    let body_len = src.len().checked_sub(EXT_HEADER_SIZE).ok_or(BAD)?;
    if literal_suffix_cnt < LIGHT_LITERAL_SUFFIX
        || literal_suffix_cnt > body_len
        || literal_suffix_cnt > dst.len()
    {
        return Err(BAD);
    }
    let suffix_start = src.len() - literal_suffix_cnt;
    let token_output_end = dst.len() - literal_suffix_cnt;

    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "simd"))]
    if let Some(token) = X64V3Token::summon() {
        return decode_v3(token, src, dst, suffix_start, token_output_end, stop);
    }
    decode_scalar(src, dst, suffix_start, token_output_end, stop)
}
