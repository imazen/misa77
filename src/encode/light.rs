//! Pure-Rust misa77 Light (`0x00`) encoders covering all five upstream v0.9.0 levels:
//! - Level 1 (`LightFast`): single-slot 4-byte hash (`light_blitz`)
//! - Level 2 (`LightSwift`): dual 6-byte + half-density 4-byte hash (`light_swift`)
//! - Level 3 (`LightBalanced`): 16-slot SIMD tagged cache-line ring (`light_loose`, AVX-512 & AVX2)
//! - Level 4 (`LightKeen`): 20-slot hash ring + lazy lookahead (`light_keen`)
//! - Level 5 (`LightOptimal`): SAIS suffix array + 3-level liveset + exact DP (`light_optimal`)
//!
//! Algorithms derived from upstream misa77 v0.9.0 (`8d437fe4`),
//! `src/compressor_zoo/light_{blitz,swift,loose,keen,optimal}_cimpl.h`.
//! Copyright (c) 2026 Shreyas Ghildiyal. See `LICENSE-MIT`.

use alloc::vec::Vec;
#[cfg(feature = "simd")]
use archmage::prelude::*;
use enough::Stop;

use crate::encode::OutputWriter;
use crate::encode::sais::{Liveset, Sais, liveset_build_with};
#[cfg(all(target_arch = "aarch64", feature = "simd"))]
use crate::encode::simd_ops::{lcp_long_neon, lcp32_neon, liveset_word64_neon, submask16_neon};
use crate::encode::simd_ops::{
    lcp_long_scalar, lcp32_scalar, liveset_word64_scalar, submask16_scalar,
};
#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "simd"))]
use crate::encode::simd_ops::{lcp_long_v3, lcp32_v3, liveset_word64_v3, submask16_v3};
#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
use crate::encode::simd_ops::{lcp_long_v4, lcp32_v4, liveset_word64_v4, submask16_v4};
use crate::error::CompressionError;
use crate::header::{
    HEADER_SIZE, LIGHT_LITERAL_SUFFIX, LIGHT_SMALL_LIM, LIGHT_TAG, StreamFormat, compress_bound,
};

const MIN_DIS: usize = 33;
const MAX_DIS: usize = MIN_DIS + (1 << 16) - 1; // 65_568
const MIN_MATCH_LEN: usize = 4;
const MAX_MATCH_LEN: usize = 32;
const HASHTAB_LAG: usize = MAX_MATCH_LEN; // 32
const LIT_LIM: usize = 7;

const HASH_TOP: u32 = 16;
const HASH_SIZE: usize = 1 << HASH_TOP;
const HASH_MUL: u32 = 2_654_435_761;
const HASH6_MUL: u64 = 0x9E37_79B1_85EB_CA87;

const LOOSE_MAX_ROW_BITS: u32 = 14;
const LOOSE_MIN_ROW_BITS: u32 = 6;
const LOOSE_SMALL_SCALE: usize = 4;
const LOOSE_ROW_WID: usize = 16;
const LOOSE_POS_SHIFT: u32 = 12;
const LOOSE_KEEP4: u32 = 0xF000_0F00;
const LOOSE_KEEP5: u32 = 0xF000_0FF0;
const LOOSE_KEEP7: u32 = 0xF000_0FFF;
const LOOSE_REP_MIN_DIS: usize = 128;

const KEEN_WID: usize = 20;
const KEEN_LOOKAHEAD: usize = 2;

const OPT_BLOCK_SIZE: usize = 3 << 17; // 384 KiB
const OPT_PAD_LEN: usize = MAX_MATCH_LEN + 1;

#[derive(Clone, Copy, Default)]
#[repr(align(64))]
struct LooseRow {
    slot: [u32; LOOSE_ROW_WID],
}

/// Reusable state across Light compression calls (allocated lazily per level).
#[derive(Default)]
pub(crate) struct State {
    hash16: Vec<u16>,
    hash16_b: Vec<u16>,
    loose_tab: Vec<LooseRow>,
    loose_idx: Vec<u8>,
    keen_tab: Vec<[u16; KEEN_WID]>,
    keen_idx: Vec<u8>,
    // Optimal (L5) state
    sais: Sais,
    sa: Vec<i32>,
    rank: Vec<i32>,
    live: Liveset,
    max_len: Vec<u8>,
    match_dis: Vec<u32>,
    dp: Vec<u64>,
    arr_dis: Vec<u32>,
    arr_len: Vec<u32>,
    arr_lit_run: Vec<u64>,
    block_tokens: Vec<(usize, u32, u32)>,
    // Shared output assembly buffers (L5 + tight-buffer fallback for L1-L4)
    ctrl: Vec<u8>,
    lit_spans: Vec<(usize, usize)>,
    scratch_out: Vec<u8>,
}

#[inline(always)]
fn hash4(v: u32) -> usize {
    (v.wrapping_mul(HASH_MUL) >> (32 - HASH_TOP)) as usize
}

#[inline(always)]
fn hash6(v: u64) -> usize {
    const MASK48: u64 = (1u64 << 48) - 1;
    (((v & MASK48).wrapping_mul(HASH6_MUL)) >> (64 - HASH_TOP)) as usize
}

#[inline(always)]
fn loose_key(v: u64, row_bits: u32) -> (usize, u32) {
    const MUL: u64 = 0x9E37_79B1_9E37_79B1;
    let p = v.wrapping_mul(MUL);
    let lo = p as u32;
    let tag4 = (lo >> (28 - row_bits)) & 0xF;
    let tag5 = ((p >> 36) as u32) & 0xF;
    let tag7 = ((p >> 52) as u32) & 0xF;
    (
        (lo >> (32 - row_bits)) as usize,
        (tag4 << 8) | (tag5 << 4) | tag7,
    )
}

#[inline(always)]
fn load_u32(src: &[u8], at: usize) -> u32 {
    if let Some(c) = src.get(at..).and_then(|s| s.first_chunk::<4>()) {
        u32::from_le_bytes(*c)
    } else {
        0
    }
}

#[inline(always)]
fn load_u64(src: &[u8], at: usize) -> u64 {
    if let Some(c) = src.get(at..).and_then(|s| s.first_chunk::<8>()) {
        u64::from_le_bytes(*c)
    } else {
        0
    }
}

#[inline(always)]
fn load_u64_chunk<const N: usize>(chunk: &[u8; N], at: usize) -> u64 {
    if let Some(c) = chunk.get(at..).and_then(|s| s.first_chunk::<8>()) {
        u64::from_le_bytes(*c)
    } else {
        0
    }
}

#[inline(always)]
fn load_u32_chunk<const N: usize>(chunk: &[u8; N], at: usize) -> u32 {
    if let Some(c) = chunk.get(at..).and_then(|s| s.first_chunk::<4>()) {
        u32::from_le_bytes(*c)
    } else {
        0
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn emit_direct(
    dst: &mut [u8],
    dlpos: &mut usize,
    drpos: &mut usize,
    input: &[u8],
    lit_start: usize,
    pos: usize,
    match_len: usize,
    dis: usize,
) -> Result<(), CompressionError> {
    let lit_cnt = pos - lit_start;
    let lrem = lit_cnt.min(LIT_LIM);
    let mut extra = lit_cnt - lrem;
    let norm_match_len = match_len - MIN_MATCH_LEN + 1;
    let dbytes = (dis - MIN_DIS) as u16;
    let extra_bytes = if lrem == LIT_LIM { 1 + extra / 255 } else { 0 };
    let need_ctrl = 3 + extra_bytes;
    let dl = *dlpos;
    let dr = *drpos;
    if dr > dst.len() || pos > input.len() || lit_start > pos {
        return Err(CompressionError::InsufficientSpace);
    }
    if dr < lit_cnt || dl + need_ctrl > dr - lit_cnt {
        return Err(CompressionError::InsufficientSpace);
    }

    let db = dbytes.to_le_bytes();
    let Some(ctrl) = dst.get_mut(dl..).and_then(|s| s.first_chunk_mut::<3>()) else {
        return Err(CompressionError::InsufficientSpace);
    };
    ctrl[0] = ((lrem as u8) << 5) | (norm_match_len as u8);
    ctrl[1] = db[0];
    ctrl[2] = db[1];
    let mut cur_dl = dl + 3;
    if lrem == LIT_LIM {
        while extra >= 255 {
            dst[cur_dl] = 255;
            cur_dl += 1;
            extra -= 255;
        }
        dst[cur_dl] = extra as u8;
        cur_dl += 1;
    }
    *dlpos = cur_dl;

    if lit_cnt > 0 {
        let new_dr = dr - lit_cnt;
        if lit_cnt <= 16 && pos >= 16 && dr - cur_dl >= 16 {
            dst[dr - 16..dr].copy_from_slice(&input[pos - 16..pos]);
        } else {
            dst[new_dr..dr].copy_from_slice(&input[lit_start..pos]);
        }
        *drpos = new_dr;
    }
    Ok(())
}

#[inline]
fn finish_direct(
    input: &[u8],
    dst: &mut [u8],
    mut dlpos: usize,
    drpos: usize,
    lit: usize,
) -> Result<usize, CompressionError> {
    let cap = dst.len();
    if drpos < cap {
        let lits = cap - drpos;
        dst.copy_within(drpos..cap, dlpos);
        dlpos += lits;
    }
    let suffix_len = input.len() - lit;
    dst[0..8].copy_from_slice(&((LIGHT_TAG << 56) | (input.len() as u64)).to_le_bytes());
    dst[8..16].copy_from_slice(&(suffix_len as u64).to_le_bytes());
    let end = dlpos + suffix_len;
    if end > cap {
        return Err(CompressionError::InsufficientSpace);
    }
    dst[dlpos..end].copy_from_slice(&input[lit..]);
    Ok(end)
}

#[inline]
fn run_direct_or_scratch<F>(
    input: &[u8],
    output: &mut [u8],
    state: &mut State,
    run: F,
) -> Result<usize, CompressionError>
where
    F: FnOnce(&[u8], &mut [u8], &mut State) -> Result<usize, CompressionError>,
{
    let bound = compress_bound(input.len(), StreamFormat::Light);
    if output.len() >= bound {
        run(input, &mut output[..bound], state)
    } else {
        let mut scratch = core::mem::take(&mut state.scratch_out);
        if scratch.len() < bound {
            scratch.resize(bound, 0);
        }
        let res = run(input, &mut scratch[..bound], state);
        let written = match res {
            Ok(w) => w,
            Err(e) => {
                state.scratch_out = scratch;
                return Err(e);
            }
        };
        if written > output.len() {
            state.scratch_out = scratch;
            return Err(CompressionError::InsufficientSpace);
        }
        output[..written].copy_from_slice(&scratch[..written]);
        state.scratch_out = scratch;
        Ok(written)
    }
}

#[inline(always)]
fn emit_ctrl_token(
    ctrl: &mut Vec<u8>,
    lit_spans: &mut Vec<(usize, usize)>,
    lit_start: usize,
    pos: usize,
    match_len: usize,
    dis: usize,
) {
    let mut lit_len = pos - lit_start;
    let lrem = lit_len.min(LIT_LIM);
    let norm_match_len = match_len - MIN_MATCH_LEN + 1;
    ctrl.push(((lrem as u8) << 5) | (norm_match_len as u8));
    lit_len -= lrem;
    let dbytes = (dis - MIN_DIS) as u16;
    ctrl.extend_from_slice(&dbytes.to_le_bytes());
    if lrem == LIT_LIM {
        while lit_len >= 255 {
            ctrl.push(255);
            lit_len -= 255;
        }
        ctrl.push(lit_len as u8);
    }
    if pos > lit_start {
        lit_spans.push((lit_start, pos - lit_start));
    }
}

fn finish_stream(
    input: &[u8],
    ctrl: &[u8],
    lit_spans: &[(usize, usize)],
    lit_tail_start: usize,
    output: &mut [u8],
) -> Result<usize, CompressionError> {
    let suffix_len = input.len() - lit_tail_start;
    let mut writer = OutputWriter::new(output);
    writer.write_slice(&((LIGHT_TAG << 56) | (input.len() as u64)).to_le_bytes())?;
    writer.write_slice(&(suffix_len as u64).to_le_bytes())?;
    writer.write_slice(ctrl)?;
    for &(start, len) in lit_spans.iter().rev() {
        writer.write_slice(&input[start..start + len])?;
    }
    writer.write_slice(&input[lit_tail_start..])?;
    Ok(writer.pos)
}

#[inline]
fn encode_small(input: &[u8], output: &mut [u8]) -> Result<usize, CompressionError> {
    let mut writer = OutputWriter::new(output);
    writer.write_slice(&((LIGHT_TAG << 56) | (input.len() as u64)).to_le_bytes())?;
    writer.write_slice(input)?;
    Ok(writer.pos)
}

#[inline(always)]
fn lit_extras(run: usize) -> usize {
    if run < LIT_LIM {
        0
    } else {
        1 + (run - LIT_LIM) / 255
    }
}

// ============================================================================
// Level 1: light_blitz
// ============================================================================

macro_rules! light_blitz_body {
    ($input:expr, $dst:expr, $state:expr, $stop:expr, $lcp32:path) => {{
        const PROBE_STEP: usize = 2;
        const ACCEPT_LEN: usize = 9;
        const FIRE_AT: usize = 6;
        const SKIP_SHIFT: u32 = 6;

        let match_end_limit = $input.len().saturating_sub(LIGHT_LITERAL_SUFFIX);
        $state.hash16.clear();
        $state.hash16.resize(HASH_SIZE, 0);
        let Some(hashtab) = $state.hash16.first_chunk_mut::<HASH_SIZE>() else {
            return Err(CompressionError::AllocationFailed);
        };

        let mut dlpos = 16usize;
        let mut drpos = $dst.len();
        let mut lit = 0usize;
        let mut pos = 0usize;
        let mut hpos = 0usize;
        let mut miss_run = 0usize;
        let mut cand_pos = 0usize;
        let mut cand_len = 0usize;
        let mut cand_lst = 0usize;
        let mut next_stop = 8192usize;

        if match_end_limit >= MAX_MATCH_LEN {
            let probe_src = &$input[..match_end_limit];
            let probe_last = match_end_limit - MAX_MATCH_LEN;
            while pos <= probe_last {
                if pos >= next_stop {
                    $stop.check()?;
                    next_stop = pos + 8192;
                }
                const BATCH: usize = 8;
                while pos >= hpos + HASHTAB_LAG + BATCH {
                    if let Some(chunk) = $input.get(hpos..).and_then(|s| s.first_chunk::<16>()) {
                        let mut i = 0usize;
                        while i < BATCH {
                            let v = load_u64_chunk(chunk, i);
                            hashtab[hash6(v)] = (hpos + i) as u16;
                            i += 1;
                        }
                    } else {
                        for i in 0..BATCH {
                            let hp = hpos + i;
                            hashtab[hash6(load_u64($input, hp))] = hp as u16;
                        }
                    }
                    hpos += BATCH;
                }

                let mut lst = 0usize;
                let mut match_len = 0usize;
                if pos > HASHTAB_LAG
                    && let Some(a) = probe_src
                        .get(pos..pos + MAX_MATCH_LEN)
                        .and_then(|s| s.first_chunk::<32>())
                {
                    let val8 = u64::from_le_bytes([a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]]);
                    let val4 = val8 as u32;
                    let d = (pos as u16)
                        .wrapping_sub(hashtab[hash6(val8)])
                        .wrapping_sub((HASHTAB_LAG + 1) as u16)
                        as usize;
                    let ilst = pos - MAX_MATCH_LEN - 1 - d;
                    if let Some(b) = probe_src.get(ilst..).and_then(|s| s.first_chunk::<32>())
                        && u32::from_le_bytes([b[0], b[1], b[2], b[3]]) == val4
                    {
                        lst = ilst;
                        match_len = $lcp32(a, b);
                    }
                }

                let pos_safe_bound = pos;
                let mut accept = match_len >= ACCEPT_LEN;
                let pend = pos - lit;
                let fire = pend + PROBE_STEP > FIRE_AT;

                if !accept {
                    if fire {
                        if cand_len != 0
                            && (match_len < MIN_MATCH_LEN || cand_pos + cand_len >= pos + match_len)
                        {
                            pos = cand_pos;
                            lst = cand_lst;
                            match_len = cand_len;
                        }
                        accept = match_len >= MIN_MATCH_LEN;
                    } else if match_len >= MIN_MATCH_LEN
                        && (cand_len == 0 || pos + match_len >= cand_pos + cand_len)
                    {
                        cand_pos = pos;
                        cand_len = match_len;
                        cand_lst = lst;
                    }
                }

                if accept {
                    while pos > lit
                        && lst > 0
                        && match_len < MAX_MATCH_LEN
                        && $input[pos - 1] == $input[lst - 1]
                    {
                        pos -= 1;
                        lst -= 1;
                        match_len += 1;
                    }
                    emit_direct(
                        $dst,
                        &mut dlpos,
                        &mut drpos,
                        $input,
                        lit,
                        pos,
                        match_len,
                        pos - lst,
                    )?;
                    pos += match_len;
                    lit = pos;
                    if pos < pos_safe_bound {
                        pos = pos_safe_bound;
                    }
                    cand_len = 0;
                    miss_run = 0;
                } else {
                    pos += PROBE_STEP + (miss_run >> SKIP_SHIFT);
                    miss_run += 1;
                }
            }
        }
        finish_direct($input, $dst, dlpos, drpos, lit)
    }};
}

#[cfg(feature = "avx512")]
#[attune(wrap, cfg(avx512), inline(never))]
fn blitz_v4(
    _t: X64V4Token,
    input: &[u8],
    dst: &mut [u8],
    state: &mut State,
    stop: &impl Stop,
) -> Result<usize, CompressionError> {
    light_blitz_body!(input, dst, state, stop, lcp32_v4)
}

#[cfg(feature = "simd")]
#[attune(wrap, inline(never))]
fn blitz_v3(
    _t: X64V3Token,
    input: &[u8],
    dst: &mut [u8],
    state: &mut State,
    stop: &impl Stop,
) -> Result<usize, CompressionError> {
    light_blitz_body!(input, dst, state, stop, lcp32_v3)
}

#[cfg(feature = "simd")]
#[attune(wrap, inline(never))]
fn blitz_neon(
    _t: NeonToken,
    input: &[u8],
    dst: &mut [u8],
    state: &mut State,
    stop: &impl Stop,
) -> Result<usize, CompressionError> {
    light_blitz_body!(input, dst, state, stop, lcp32_neon)
}

#[inline(never)]
fn blitz_scalar(
    input: &[u8],
    dst: &mut [u8],
    state: &mut State,
    stop: &impl Stop,
) -> Result<usize, CompressionError> {
    light_blitz_body!(input, dst, state, stop, lcp32_scalar)
}

pub(crate) fn encode_blitz(
    input: &[u8],
    output: &mut [u8],
    state: &mut State,
    stop: &impl Stop,
) -> Result<usize, CompressionError> {
    stop.check()?;
    if input.len() <= LIGHT_SMALL_LIM {
        return encode_small(input, output);
    }
    run_direct_or_scratch(input, output, state, |inp, dst, st| {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
        if let Some(t) = X64V4Token::summon() {
            return blitz_v4(t, inp, dst, st, stop);
        } else if let Some(t) = X64V3Token::summon() {
            return blitz_v3(t, inp, dst, st, stop);
        }
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "sse2",
            feature = "simd",
            not(feature = "avx512")
        ))]
        if let Some(t) = X64V3Token::summon() {
            return blitz_v3(t, inp, dst, st, stop);
        }
        #[cfg(all(target_arch = "aarch64", feature = "simd"))]
        if let Some(t) = NeonToken::summon() {
            return blitz_neon(t, inp, dst, st, stop);
        }
        blitz_scalar(inp, dst, st, stop)
    })
}

// ============================================================================
// Level 2: light_swift
// ============================================================================

macro_rules! light_swift_body {
    ($input:expr, $dst:expr, $state:expr, $stop:expr, $lcp32:path) => {{
        const ACCEPT_LEN: usize = 7;
        const FIRE_AT: usize = 6;
        const SKIP_SHIFT: u32 = 6;
        const REGIME_CAP: i64 = 64;
        const REGIME_THRESHOLD: i64 = 32;

        let match_end_limit = $input.len().saturating_sub(LIGHT_LITERAL_SUFFIX);
        $state.hash16.clear();
        $state.hash16.resize(HASH_SIZE, 0);
        $state.hash16_b.clear();
        $state.hash16_b.resize(HASH_SIZE, 0);

        let (Some(hashtab6), Some(hashtab4)) = (
            $state.hash16.first_chunk_mut::<HASH_SIZE>(),
            $state.hash16_b.first_chunk_mut::<HASH_SIZE>(),
        ) else {
            return Err(CompressionError::AllocationFailed);
        };

        let mut dlpos = 16usize;
        let mut drpos = $dst.len();
        let mut lit = 0usize;
        let mut pos = 0usize;
        let mut hpos = 0usize;
        let mut miss_run = 0usize;
        let mut cand_pos = 0usize;
        let mut cand_len = 0usize;
        let mut cand_lst = 0usize;
        let mut regime = 0i64;
        let mut rep_dis = 0usize;
        let mut next_stop = 8192usize;

        if match_end_limit >= MAX_MATCH_LEN {
            let probe_src = &$input[..match_end_limit];
            let probe_last = match_end_limit - MAX_MATCH_LEN;
            while pos <= probe_last {
                if pos >= next_stop {
                    $stop.check()?;
                    next_stop = pos + 8192;
                }
                const BATCH: usize = 8;
                while pos >= hpos + HASHTAB_LAG + BATCH {
                    if let Some(chunk) = $input.get(hpos..).and_then(|s| s.first_chunk::<16>()) {
                        let mut i = 0usize;
                        while i < BATCH {
                            let v0 = load_u64_chunk(chunk, i);
                            let v1 = load_u64_chunk(chunk, i + 1);
                            let hp0 = hpos + i;
                            hashtab6[hash6(v0)] = hp0 as u16;
                            hashtab4[hash4(v0 as u32)] = hp0 as u16;
                            hashtab6[hash6(v1)] = (hp0 + 1) as u16;
                            i += 2;
                        }
                    } else {
                        for i in 0..BATCH {
                            let hp = hpos + i;
                            hashtab6[hash6(load_u64($input, hp))] = hp as u16;
                            if (hp & 1) == 0 {
                                hashtab4[hash4(load_u32($input, hp))] = hp as u16;
                            }
                        }
                    }
                    hpos += BATCH;
                }

                let mut lst = 0usize;
                let mut match_len = 0usize;

                if pos > HASHTAB_LAG
                    && let Some(a) = probe_src
                        .get(pos..pos + MAX_MATCH_LEN)
                        .and_then(|s| s.first_chunk::<32>())
                {
                    let mut rep_hit = false;
                    if rep_dis != 0
                        && let Some(b) = $input
                            .get(pos - rep_dis..)
                            .and_then(|s| s.first_chunk::<32>())
                        && $lcp32(a, b) == MAX_MATCH_LEN
                    {
                        lst = pos - rep_dis;
                        match_len = MAX_MATCH_LEN;
                        rep_hit = true;
                    }

                    if !rep_hit {
                        let val8 =
                            u64::from_le_bytes([a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]]);
                        let val4 = val8 as u32;
                        let d = (pos as u16)
                            .wrapping_sub(hashtab6[hash6(val8)])
                            .wrapping_sub((HASHTAB_LAG + 1) as u16)
                            as usize;
                        let mut ilst = pos - MAX_MATCH_LEN - 1 - d;
                        let mut hit = false;
                        if let Some(b) = probe_src
                            .get(ilst..ilst + MAX_MATCH_LEN)
                            .and_then(|s| s.first_chunk::<32>())
                        {
                            hit = u32::from_le_bytes([b[0], b[1], b[2], b[3]]) == val4;
                            if hit {
                                lst = ilst;
                                match_len = $lcp32(a, b);
                            }
                        }

                        if !hit && cand_len == 0 {
                            let d4 = (pos as u16)
                                .wrapping_sub(hashtab4[hash4(val4)])
                                .wrapping_sub((HASHTAB_LAG + 1) as u16)
                                as usize;
                            ilst = pos - MAX_MATCH_LEN - 1 - d4;
                            if let Some(b) = probe_src
                                .get(ilst..ilst + MAX_MATCH_LEN)
                                .and_then(|s| s.first_chunk::<32>())
                            {
                                hit = u32::from_le_bytes([b[0], b[1], b[2], b[3]]) == val4;
                                if hit {
                                    lst = ilst;
                                    match_len = $lcp32(a, b);
                                }
                            }
                        }
                    }
                }

                let pos_safe_bound = pos;
                let mut accept = match_len >= ACCEPT_LEN;
                let pend = pos - lit;
                let fire = if regime >= REGIME_THRESHOLD {
                    pend >= FIRE_AT
                } else {
                    pend == FIRE_AT
                };

                if !accept {
                    if fire {
                        if cand_len != 0
                            && (match_len < MIN_MATCH_LEN || cand_pos + cand_len >= pos + match_len)
                        {
                            pos = cand_pos;
                            lst = cand_lst;
                            match_len = cand_len;
                        }
                        accept = match_len >= MIN_MATCH_LEN;
                    } else if match_len >= MIN_MATCH_LEN
                        && (cand_len == 0 || pos + match_len >= cand_pos + cand_len)
                    {
                        cand_pos = pos;
                        cand_len = match_len;
                        cand_lst = lst;
                    }
                }

                if accept {
                    while pos > lit
                        && lst > 0
                        && match_len < MAX_MATCH_LEN
                        && $input[pos - 1] == $input[lst - 1]
                    {
                        pos -= 1;
                        lst -= 1;
                        match_len += 1;
                    }
                    let lit_len = pos - lit;
                    regime += if (7..=32).contains(&lit_len) { 2 } else { -1 };
                    regime = regime.clamp(0, REGIME_CAP);
                    let dis = pos - lst;
                    emit_direct(
                        $dst, &mut dlpos, &mut drpos, $input, lit, pos, match_len, dis,
                    )?;
                    rep_dis = if match_len == MAX_MATCH_LEN { dis } else { 0 };
                    pos += match_len;
                    lit = pos;
                    if pos < pos_safe_bound {
                        pos = pos_safe_bound;
                    }
                    cand_len = 0;
                    miss_run = 0;
                } else {
                    pos += 1 + (miss_run >> SKIP_SHIFT);
                    miss_run += 1;
                }
            }
        }
        finish_direct($input, $dst, dlpos, drpos, lit)
    }};
}

#[cfg(feature = "avx512")]
#[attune(wrap, cfg(avx512), inline(never))]
fn swift_v4(
    _t: X64V4Token,
    input: &[u8],
    dst: &mut [u8],
    state: &mut State,
    stop: &impl Stop,
) -> Result<usize, CompressionError> {
    light_swift_body!(input, dst, state, stop, lcp32_v4)
}

#[cfg(feature = "simd")]
#[attune(wrap, inline(never))]
fn swift_v3(
    _t: X64V3Token,
    input: &[u8],
    dst: &mut [u8],
    state: &mut State,
    stop: &impl Stop,
) -> Result<usize, CompressionError> {
    light_swift_body!(input, dst, state, stop, lcp32_v3)
}

#[cfg(feature = "simd")]
#[attune(wrap, inline(never))]
fn swift_neon(
    _t: NeonToken,
    input: &[u8],
    dst: &mut [u8],
    state: &mut State,
    stop: &impl Stop,
) -> Result<usize, CompressionError> {
    light_swift_body!(input, dst, state, stop, lcp32_neon)
}

#[inline(never)]
fn swift_scalar(
    input: &[u8],
    dst: &mut [u8],
    state: &mut State,
    stop: &impl Stop,
) -> Result<usize, CompressionError> {
    light_swift_body!(input, dst, state, stop, lcp32_scalar)
}

pub(crate) fn encode_swift(
    input: &[u8],
    output: &mut [u8],
    state: &mut State,
    stop: &impl Stop,
) -> Result<usize, CompressionError> {
    stop.check()?;
    if input.len() <= LIGHT_SMALL_LIM {
        return encode_small(input, output);
    }
    run_direct_or_scratch(input, output, state, |inp, dst, st| {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
        if let Some(t) = X64V4Token::summon() {
            return swift_v4(t, inp, dst, st, stop);
        } else if let Some(t) = X64V3Token::summon() {
            return swift_v3(t, inp, dst, st, stop);
        }
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "sse2",
            feature = "simd",
            not(feature = "avx512")
        ))]
        if let Some(t) = X64V3Token::summon() {
            return swift_v3(t, inp, dst, st, stop);
        }
        #[cfg(all(target_arch = "aarch64", feature = "simd"))]
        if let Some(t) = NeonToken::summon() {
            return swift_neon(t, inp, dst, st, stop);
        }
        swift_scalar(inp, dst, st, stop)
    })
}

// ============================================================================
// Level 3: light_loose (16-slot cache-line SIMD tagged ring — AVX-512 & AVX2!)
// ============================================================================

macro_rules! light_loose_body {
    ($input:expr, $dst:expr, $state:expr, $stop:expr, $lcp32:path, $submask16:path) => {{
        const ACCEPT_LEN: usize = 7;
        const FIRE_AT: usize = 6;
        const SKIP_SHIFT: u32 = 6;
        const WEAK_TRIES: u32 = 2;
        const REGIME_CAP: i64 = 64;
        const REGIME_THRESHOLD: i64 = 32;

        let match_end_limit = $input.len().saturating_sub(LIGHT_LITERAL_SUFFIX);
        let mut row_bits = LOOSE_MIN_ROW_BITS;
        while row_bits < LOOSE_MAX_ROW_BITS
            && (LOOSE_ROW_WID << row_bits) < LOOSE_SMALL_SCALE * $input.len()
        {
            row_bits += 1;
        }
        let rows = 1usize << row_bits;
        let row_mask = rows - 1;
        $state.loose_tab.clear();
        $state.loose_tab.resize(rows, LooseRow::default());
        $state.loose_idx.clear();
        $state.loose_idx.resize(rows, 0);

        let hashtab = &mut $state.loose_tab[..rows];
        let hashtab_idx = &mut $state.loose_idx[..rows];

        let mut dlpos = 16usize;
        let mut drpos = $dst.len();
        let mut lit = 0usize;
        let mut pos = 0usize;
        let mut hpos = 0usize;
        let mut miss_run = 0usize;
        let mut cand_pos = 0usize;
        let mut cand_len = 0usize;
        let mut cand_lst = 0usize;
        let mut regime = 0i64;
        let mut rep_dis = 0usize;
        let mut next_stop = 8192usize;

        while pos + MAX_MATCH_LEN <= match_end_limit {
            if pos >= next_stop {
                $stop.check()?;
                next_stop = pos + 8192;
            }
            const BATCH: usize = 8;
            while pos >= hpos + HASHTAB_LAG + BATCH {
                if let Some(chunk) = $input.get(hpos..).and_then(|s| s.first_chunk::<16>()) {
                    let mut i = 0usize;
                    while i < BATCH {
                        let v8 = load_u64_chunk(chunk, i);
                        let hp = hpos + i;
                        let (bucket, tags) = loose_key(v8, row_bits);
                        let bucket = bucket & row_mask;
                        let slot = usize::from(hashtab_idx[bucket]) & (LOOSE_ROW_WID - 1);
                        hashtab[bucket].slot[slot] = ((hp as u32) << LOOSE_POS_SHIFT) | tags;
                        hashtab_idx[bucket] = ((slot + 1) & (LOOSE_ROW_WID - 1)) as u8;
                        i += 1;
                    }
                } else {
                    for i in 0..BATCH {
                        let hp = hpos + i;
                        let (bucket, tags) = loose_key(load_u64($input, hp), row_bits);
                        let bucket = bucket & row_mask;
                        let slot = usize::from(hashtab_idx[bucket]) & (LOOSE_ROW_WID - 1);
                        hashtab[bucket].slot[slot] = ((hp as u32) << LOOSE_POS_SHIFT) | tags;
                        hashtab_idx[bucket] = ((slot + 1) & (LOOSE_ROW_WID - 1)) as u8;
                    }
                }
                hpos += BATCH;
            }

            let mut lst = 0usize;
            let mut match_len = 0usize;

            if pos > HASHTAB_LAG
                && let Some(reg) = $input.get(pos..).and_then(|s| s.first_chunk::<32>())
            {
                let mut rep_hit = false;
                if rep_dis != 0
                    && let Some(b) = $input
                        .get(pos - rep_dis..)
                        .and_then(|s| s.first_chunk::<32>())
                    && $lcp32(reg, b) == MAX_MATCH_LEN
                {
                    lst = pos - rep_dis;
                    match_len = MAX_MATCH_LEN;
                    rep_hit = true;
                }

                if !rep_hit {
                    let v8 = u64::from_le_bytes([
                        reg[0], reg[1], reg[2], reg[3], reg[4], reg[5], reg[6], reg[7],
                    ]);
                    let (bucket, tags) = loose_key(v8, row_bits);
                    let slots = &hashtab[bucket & row_mask].slot;
                    let base = ((pos - HASHTAB_LAG - 1) as u32) << LOOSE_POS_SHIFT;
                    let mask4 = $submask16(slots, base | tags | 0xFF, LOOSE_KEEP4);

                    if mask4 != 0 {
                        macro_rules! compare_mask {
                            ($m:expr, $tries_init:expr, $stop_len:expr) => {{
                                let mut m: u32 = $m;
                                let mut tries: u32 = $tries_init;
                                while m != 0 && tries != 0 && match_len < $stop_len {
                                    let sidx = m.trailing_zeros() as usize;
                                    m &= m - 1;
                                    tries -= 1;
                                    let d = ((pos - HASHTAB_LAG - 1) as u32)
                                        .wrapping_sub(slots[sidx] >> LOOSE_POS_SHIFT)
                                        as u16 as usize;
                                    let ilst = pos - MAX_MATCH_LEN - 1 - d;
                                    if let Some(ireg) =
                                        $input.get(ilst..).and_then(|s| s.first_chunk::<32>())
                                    {
                                        let ilen = $lcp32(reg, ireg);
                                        if ilen > match_len {
                                            lst = ilst;
                                            match_len = ilen;
                                        }
                                    }
                                }
                            }};
                        }

                        let mask7 = $submask16(slots, base | tags, LOOSE_KEEP7);
                        compare_mask!(mask7, LOOSE_ROW_WID as u32, MAX_MATCH_LEN);

                        if match_len < ACCEPT_LEN {
                            let mask5 = $submask16(slots, base | tags | 0xF, LOOSE_KEEP5) & !mask7;
                            if mask5 != 0 {
                                compare_mask!(mask5, WEAK_TRIES, ACCEPT_LEN - 1);
                            } else {
                                compare_mask!(mask4 & !mask7, WEAK_TRIES, MIN_MATCH_LEN);
                            }
                        }
                    }
                }
            }

            let pos_safe_bound = pos;
            let mut accept = match_len >= ACCEPT_LEN;
            let pend = pos - lit;
            let fire = if regime >= REGIME_THRESHOLD {
                pend >= FIRE_AT
            } else {
                pend == FIRE_AT
            };

            if !accept {
                if fire {
                    if cand_len != 0
                        && (match_len < MIN_MATCH_LEN || cand_pos + cand_len >= pos + match_len)
                    {
                        pos = cand_pos;
                        lst = cand_lst;
                        match_len = cand_len;
                    }
                    accept = match_len >= MIN_MATCH_LEN;
                } else if match_len >= MIN_MATCH_LEN
                    && (cand_len == 0 || pos + match_len >= cand_pos + cand_len)
                {
                    cand_pos = pos;
                    cand_len = match_len;
                    cand_lst = lst;
                }
            }

            if accept {
                while pos > lit
                    && lst > 0
                    && match_len < MAX_MATCH_LEN
                    && $input[pos - 1] == $input[lst - 1]
                {
                    pos -= 1;
                    lst -= 1;
                    match_len += 1;
                }
                let lit_len = pos - lit;
                regime += if (7..=32).contains(&lit_len) { 2 } else { -1 };
                regime = regime.clamp(0, REGIME_CAP);
                let dis = pos - lst;
                emit_direct(
                    $dst, &mut dlpos, &mut drpos, $input, lit, pos, match_len, dis,
                )?;
                rep_dis = if match_len == MAX_MATCH_LEN && dis >= LOOSE_REP_MIN_DIS {
                    dis
                } else {
                    0
                };
                pos += match_len;
                lit = pos;
                if pos < pos_safe_bound {
                    pos = pos_safe_bound;
                }
                cand_len = 0;
                miss_run = 0;
            } else {
                pos += 1 + (miss_run >> SKIP_SHIFT);
                miss_run += 1;
            }
        }
        finish_direct($input, $dst, dlpos, drpos, lit)
    }};
}

#[cfg(feature = "avx512")]
#[attune(wrap, cfg(avx512), inline(never))]
fn loose_v4(
    _t: X64V4Token,
    input: &[u8],
    dst: &mut [u8],
    state: &mut State,
    stop: &impl Stop,
) -> Result<usize, CompressionError> {
    light_loose_body!(input, dst, state, stop, lcp32_v4, submask16_v4)
}

#[cfg(feature = "simd")]
#[attune(wrap, inline(never))]
fn loose_v3(
    _t: X64V3Token,
    input: &[u8],
    dst: &mut [u8],
    state: &mut State,
    stop: &impl Stop,
) -> Result<usize, CompressionError> {
    light_loose_body!(input, dst, state, stop, lcp32_v3, submask16_v3)
}

#[cfg(feature = "simd")]
#[attune(wrap, inline(never))]
fn loose_neon(
    _t: NeonToken,
    input: &[u8],
    dst: &mut [u8],
    state: &mut State,
    stop: &impl Stop,
) -> Result<usize, CompressionError> {
    light_loose_body!(input, dst, state, stop, lcp32_neon, submask16_neon)
}

#[inline(never)]
fn loose_scalar(
    input: &[u8],
    dst: &mut [u8],
    state: &mut State,
    stop: &impl Stop,
) -> Result<usize, CompressionError> {
    light_loose_body!(input, dst, state, stop, lcp32_scalar, submask16_scalar)
}

pub(crate) fn encode_loose(
    input: &[u8],
    output: &mut [u8],
    state: &mut State,
    stop: &impl Stop,
) -> Result<usize, CompressionError> {
    stop.check()?;
    if input.len() <= LIGHT_SMALL_LIM {
        return encode_small(input, output);
    }
    run_direct_or_scratch(input, output, state, |inp, dst, st| {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
        if let Some(t) = X64V4Token::summon() {
            return loose_v4(t, inp, dst, st, stop);
        } else if let Some(t) = X64V3Token::summon() {
            return loose_v3(t, inp, dst, st, stop);
        }
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "sse2",
            feature = "simd",
            not(feature = "avx512")
        ))]
        if let Some(t) = X64V3Token::summon() {
            return loose_v3(t, inp, dst, st, stop);
        }
        #[cfg(all(target_arch = "aarch64", feature = "simd"))]
        if let Some(t) = NeonToken::summon() {
            return loose_neon(t, inp, dst, st, stop);
        }
        loose_scalar(inp, dst, st, stop)
    })
}

// ============================================================================
// Level 4: light_keen (20-slot ring + lazy lookahead)
// ============================================================================

macro_rules! light_keen_body {
    ($input:expr, $dst:expr, $state:expr, $stop:expr, $lcp32:path) => {{
        const ACCEPT_LEN: usize = 6;
        const FIRE_AT: usize = 6;
        const LA_GATE: usize = 16;
        const LA_PATE: usize = 8;
        const SKIP_SHIFT: u32 = 6;
        const REGIME_CAP: i64 = 64;
        const REGIME_THRESHOLD: i64 = 32;

        let match_end_limit = $input.len().saturating_sub(LIGHT_LITERAL_SUFFIX);
        $state.keen_tab.clear();
        $state.keen_tab.resize(HASH_SIZE, [0u16; KEEN_WID]);
        $state.keen_idx.clear();
        $state.keen_idx.resize(HASH_SIZE, 0);

        let (Some(hashtab), Some(hashtab_idx)) = (
            $state.keen_tab.first_chunk_mut::<HASH_SIZE>(),
            $state.keen_idx.first_chunk_mut::<HASH_SIZE>(),
        ) else {
            return Err(CompressionError::AllocationFailed);
        };

        let mut dlpos = 16usize;
        let mut drpos = $dst.len();
        let mut lit = 0usize;
        let mut pos = 0usize;
        let mut hpos = 0usize;
        let mut miss_run = 0usize;
        let mut cand_pos = 0usize;
        let mut cand_len = 0usize;
        let mut cand_lst = 0usize;
        let mut regime = 0i64;
        let mut next_stop = 4096usize;

        while pos + MAX_MATCH_LEN <= match_end_limit {
            if pos >= next_stop {
                $stop.check()?;
                next_stop = pos + 4096;
            }
            const BATCH: usize = 8;
            while pos >= hpos + HASHTAB_LAG + BATCH {
                if let Some(chunk) = $input.get(hpos..).and_then(|s| s.first_chunk::<12>()) {
                    let mut i = 0usize;
                    while i < BATCH {
                        let v4 = load_u32_chunk(chunk, i);
                        let h = hash4(v4);
                        let idx = usize::from(hashtab_idx[h]);
                        hashtab[h][idx] = (hpos + i) as u16;
                        hashtab_idx[h] = if idx == KEEN_WID - 1 {
                            0
                        } else {
                            (idx + 1) as u8
                        };
                        i += 1;
                    }
                } else {
                    for i in 0..BATCH {
                        let hp = hpos + i;
                        let h = hash4(load_u32($input, hp));
                        let idx = usize::from(hashtab_idx[h]);
                        hashtab[h][idx] = hp as u16;
                        hashtab_idx[h] = if idx == KEEN_WID - 1 {
                            0
                        } else {
                            (idx + 1) as u8
                        };
                    }
                }
                hpos += BATCH;
            }

            let mut lst = 0usize;
            let mut match_len = 0usize;
            if pos > HASHTAB_LAG
                && let Some(reg) = $input.get(pos..).and_then(|s| s.first_chunk::<32>())
            {
                let h = hash4(u32::from_le_bytes([reg[0], reg[1], reg[2], reg[3]]));
                let row = &hashtab[h];
                for &slot in row {
                    let d = (pos as u16)
                        .wrapping_sub(slot)
                        .wrapping_sub((HASHTAB_LAG + 1) as u16)
                        as usize;
                    let ilst = pos - MAX_MATCH_LEN - 1 - d;
                    if let Some(ireg) = $input.get(ilst..).and_then(|s| s.first_chunk::<32>()) {
                        let ilen = $lcp32(reg, ireg);
                        if ilen > match_len {
                            lst = ilst;
                            match_len = ilen;
                        }
                    }
                }
            }

            let pos_safe_bound = pos;
            let bar = if regime >= REGIME_THRESHOLD {
                MIN_MATCH_LEN
            } else {
                ACCEPT_LEN
            };
            let mut accept = match_len >= bar;

            if accept {
                let mut npos = pos + 1;
                while npos <= pos + KEEN_LOOKAHEAD
                    && npos + MAX_MATCH_LEN <= match_end_limit
                    && match_len < LA_GATE
                {
                    let mut nlst = 0usize;
                    let mut nmatch_len = 0usize;
                    if let Some(nreg) = $input.get(npos..).and_then(|s| s.first_chunk::<32>()) {
                        let nh = hash4(u32::from_le_bytes([nreg[0], nreg[1], nreg[2], nreg[3]]));
                        let row = &hashtab[nh];
                        for &slot in row {
                            let d = (npos as u16)
                                .wrapping_sub(slot)
                                .wrapping_sub((HASHTAB_LAG + 1) as u16)
                                as usize;
                            let ilst = npos - MAX_MATCH_LEN - 1 - d;
                            if let Some(ireg) =
                                $input.get(ilst..).and_then(|s| s.first_chunk::<32>())
                            {
                                let ilen = $lcp32(nreg, ireg);
                                if ilen > nmatch_len {
                                    nlst = ilst;
                                    nmatch_len = ilen;
                                }
                            }
                        }
                    }
                    let improved = nmatch_len > match_len;
                    if improved {
                        pos = npos;
                        lst = nlst;
                        match_len = nmatch_len;
                    } else if match_len >= LA_PATE {
                        break;
                    }
                    npos += 1;
                }
            } else {
                let pend = pos - lit;
                if pend >= FIRE_AT {
                    if cand_len != 0
                        && (match_len < MIN_MATCH_LEN || cand_pos + cand_len >= pos + match_len)
                    {
                        pos = cand_pos;
                        lst = cand_lst;
                        match_len = cand_len;
                    }
                    accept = match_len >= MIN_MATCH_LEN;
                } else if match_len >= MIN_MATCH_LEN
                    && (cand_len == 0 || pos + match_len >= cand_pos + cand_len)
                {
                    cand_pos = pos;
                    cand_len = match_len;
                    cand_lst = lst;
                }
            }

            if accept {
                while pos > lit
                    && lst > 0
                    && match_len < MAX_MATCH_LEN
                    && $input[pos - 1] == $input[lst - 1]
                {
                    pos -= 1;
                    lst -= 1;
                    match_len += 1;
                }
                let lit_len = pos - lit;
                regime += if lit_len >= LIT_LIM { 3 } else { -1 };
                regime = regime.clamp(0, REGIME_CAP);
                emit_direct(
                    $dst,
                    &mut dlpos,
                    &mut drpos,
                    $input,
                    lit,
                    pos,
                    match_len,
                    pos - lst,
                )?;
                pos += match_len;
                lit = pos;
                if pos < pos_safe_bound {
                    pos = pos_safe_bound;
                }
                cand_len = 0;
                miss_run = 0;
            } else {
                pos += 1 + (miss_run >> SKIP_SHIFT);
                miss_run += 1;
            }
        }
        finish_direct($input, $dst, dlpos, drpos, lit)
    }};
}

#[cfg(feature = "avx512")]
#[attune(wrap, cfg(avx512), inline(never))]
fn keen_v4(
    _t: X64V4Token,
    input: &[u8],
    dst: &mut [u8],
    state: &mut State,
    stop: &impl Stop,
) -> Result<usize, CompressionError> {
    light_keen_body!(input, dst, state, stop, lcp32_v4)
}

#[cfg(feature = "simd")]
#[attune(wrap, inline(never))]
fn keen_v3(
    _t: X64V3Token,
    input: &[u8],
    dst: &mut [u8],
    state: &mut State,
    stop: &impl Stop,
) -> Result<usize, CompressionError> {
    light_keen_body!(input, dst, state, stop, lcp32_v3)
}

#[cfg(feature = "simd")]
#[attune(wrap, inline(never))]
fn keen_neon(
    _t: NeonToken,
    input: &[u8],
    dst: &mut [u8],
    state: &mut State,
    stop: &impl Stop,
) -> Result<usize, CompressionError> {
    light_keen_body!(input, dst, state, stop, lcp32_neon)
}

#[inline(never)]
fn keen_scalar(
    input: &[u8],
    dst: &mut [u8],
    state: &mut State,
    stop: &impl Stop,
) -> Result<usize, CompressionError> {
    light_keen_body!(input, dst, state, stop, lcp32_scalar)
}

pub(crate) fn encode_keen(
    input: &[u8],
    output: &mut [u8],
    state: &mut State,
    stop: &impl Stop,
) -> Result<usize, CompressionError> {
    stop.check()?;
    if input.len() <= LIGHT_SMALL_LIM {
        return encode_small(input, output);
    }
    run_direct_or_scratch(input, output, state, |inp, dst, st| {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
        if let Some(t) = X64V4Token::summon() {
            return keen_v4(t, inp, dst, st, stop);
        } else if let Some(t) = X64V3Token::summon() {
            return keen_v3(t, inp, dst, st, stop);
        }
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "sse2",
            feature = "simd",
            not(feature = "avx512")
        ))]
        if let Some(t) = X64V3Token::summon() {
            return keen_v3(t, inp, dst, st, stop);
        }
        #[cfg(all(target_arch = "aarch64", feature = "simd"))]
        if let Some(t) = NeonToken::summon() {
            return keen_neon(t, inp, dst, st, stop);
        }
        keen_scalar(inp, dst, st, stop)
    })
}

// ============================================================================
// Level 5: light_optimal (SAIS + 3-level Liveset + Exact DP)
// ============================================================================

macro_rules! light_optimal_body {
    ($input:expr, $state:expr, $stop:expr, $lcp_long:path, $word64:path) => {{
        const DP_INF: u64 = u64::MAX;
        const DIS_LIM: usize = 1 << 16;

        let n = $input.len();
        let match_end_limit = n.saturating_sub(LIGHT_LITERAL_SUFFIX);
        $state.ctrl.clear();
        $state.lit_spans.clear();

        let mut lit = 0usize;
        let mut qstar = 0usize;
        let mut qstar_cost = (HEADER_SIZE + 8) as u64;

        let mut bs = 0usize;
        while bs < n {
            $stop.check()?;
            let be = (bs + OPT_BLOCK_SIZE).min(n);
            let blen = be - bs;

            let seg0 = bs.saturating_sub(MAX_DIS);
            let seg_end = n.min(be + OPT_PAD_LEN);
            let m = seg_end - seg0;
            $state.sa.resize(m, 0);
            $state.rank.resize(m, 0);
            $state.sais.build_with_rank(
                &$input[seg0..seg_end],
                &mut $state.sa,
                &mut $state.rank,
                $stop,
            )?;

            $state.max_len.clear();
            $state.max_len.resize(blen, 0);
            $state.match_dis.clear();
            $state.match_dis.resize(blen, 0);

            let hard = be.min(match_end_limit);
            let init_lim_hi: i32 = if bs >= MIN_DIS && bs - MIN_DIS >= seg0 {
                (bs - MIN_DIS - seg0) as i32
            } else {
                -1
            };
            liveset_build_with!($state.live, &$state.sa[..m], 0i32, init_lim_hi, $word64);

            let mut carry_len = 0usize;
            let mut carry_dis = 0u32;
            for p in bs..be {
                if ((p - bs) & 8191) == 0 {
                    $stop.check()?;
                }
                if p >= MIN_DIS && p - MIN_DIS >= seg0 {
                    $state.live.set($state.rank[p - MIN_DIS - seg0] as usize);
                }
                if p > MAX_DIS && p - MAX_DIS > seg0 {
                    $state
                        .live
                        .clear($state.rank[p - MAX_DIS - 1 - seg0] as usize);
                }
                if p + MIN_MATCH_LEN > hard {
                    continue;
                }
                let limit = MAX_MATCH_LEN.min(hard - p);

                if carry_len >= limit {
                    $state.max_len[p - bs] = limit as u8;
                    $state.match_dis[p - bs] = carry_dis;
                    carry_len -= 1;
                    continue;
                }

                let r = $state.rank[p - seg0] as usize;
                let mut best = 0usize;
                let mut best_dis = 0u32;
                for q_opt in [$state.live.prev(r), $state.live.next(r)] {
                    if let Some(q) = q_opt {
                        let s = seg0 + ($state.sa[q] as usize);
                        let l = $lcp_long(&$input[p..], &$input[s..], limit);
                        if l > best {
                            best = l;
                            best_dis = (p - s) as u32;
                        }
                    }
                }

                if best >= MIN_MATCH_LEN {
                    $state.max_len[p - bs] = best as u8;
                    $state.match_dis[p - bs] = best_dis;
                    if best >= limit {
                        let room = n - (p + limit);
                        let ext = $lcp_long(
                            &$input[p + limit..],
                            &$input[p - (best_dis as usize) + limit..],
                            room.min(DIS_LIM),
                        );
                        carry_len = limit + ext - 1;
                        carry_dis = best_dis;
                    } else {
                        carry_len = best - 1;
                        carry_dis = best_dis;
                    }
                } else if carry_len > 0 {
                    carry_len -= 1;
                }
            }

            // Exact DP over boundaries [bs, be]
            $state.dp.clear();
            $state.dp.resize(blen + 1, DP_INF);
            $state.arr_dis.resize(blen + 1, 0);
            $state.arr_len.resize(blen + 1, 0);
            $state.arr_lit_run.resize(blen + 1, 0);

            let mut g_run = bs - qstar;
            let mut g_cost = qstar_cost + (g_run + lit_extras(g_run)) as u64;
            let mut g_next = if g_run < LIT_LIM {
                LIT_LIM
            } else {
                g_run + 255 - (g_run - LIT_LIM) % 255
            };
            if bs == 0 {
                $state.dp[0] = qstar_cost;
            }
            for p in bs..=be {
                let i = p - bs;
                if (i & 16_383) == 0 {
                    $stop.check()?;
                }
                if p > bs {
                    g_run += 1;
                    if g_run >= g_next {
                        g_cost += 1;
                        g_next = g_run + 255;
                    }
                    g_cost += 1;
                    if $state.dp[i] <= g_cost {
                        g_cost = $state.dp[i];
                        g_run = 0;
                        g_next = LIT_LIM;
                    }
                }
                let lmax = if i < blen {
                    usize::from($state.max_len[i])
                } else {
                    0
                };
                if lmax >= MIN_MATCH_LEN {
                    let c = g_cost + 3;
                    let d = $state.match_dis[i];
                    for len in MIN_MATCH_LEN..=lmax {
                        let q = i + len;
                        if c < $state.dp[q] {
                            $state.dp[q] = c;
                            $state.arr_dis[q] = d;
                            $state.arr_len[q] = len as u32;
                            $state.arr_lit_run[q] = g_run as u64;
                        }
                    }
                }
            }

            let (commit, commit_cost) = if be < n {
                (be - g_run, g_cost - (g_run + lit_extras(g_run)) as u64)
            } else {
                let mut best_total = qstar_cost + (n - qstar) as u64;
                let mut best_c = qstar;
                let mut best_cc = qstar_cost;
                for p in bs..=be {
                    let d = $state.dp[p - bs];
                    if d != DP_INF && d + ((n - p) as u64) < best_total {
                        best_total = d + (n - p) as u64;
                        best_c = p;
                        best_cc = d;
                    }
                }
                (best_c, best_cc)
            };

            $state.block_tokens.clear();
            let mut i = commit;
            while i > qstar {
                let rel = i - bs;
                let alen = $state.arr_len[rel] as usize;
                let alit_run = $state.arr_lit_run[rel] as usize;
                let adis = $state.arr_dis[rel];
                let next = i - alen - alit_run;
                $state.block_tokens.push((i - alen, alen as u32, adis));
                i = next;
            }
            for &(mstart, mlen, mdis) in $state.block_tokens.iter().rev() {
                emit_ctrl_token(
                    &mut $state.ctrl,
                    &mut $state.lit_spans,
                    lit,
                    mstart,
                    mlen as usize,
                    mdis as usize,
                );
                lit = mstart + mlen as usize;
            }

            qstar = commit;
            qstar_cost = commit_cost;
            bs = be;
        }
        Ok(lit)
    }};
}

#[cfg(feature = "avx512")]
#[attune(wrap, cfg(avx512), inline(never))]
fn optimal_v4(
    _t: X64V4Token,
    input: &[u8],
    state: &mut State,
    stop: &impl Stop,
) -> Result<usize, CompressionError> {
    light_optimal_body!(input, state, stop, lcp_long_v4, liveset_word64_v4)
}

#[cfg(feature = "simd")]
#[attune(wrap, inline(never))]
fn optimal_v3(
    _t: X64V3Token,
    input: &[u8],
    state: &mut State,
    stop: &impl Stop,
) -> Result<usize, CompressionError> {
    light_optimal_body!(input, state, stop, lcp_long_v3, liveset_word64_v3)
}

#[cfg(feature = "simd")]
#[attune(wrap, inline(never))]
fn optimal_neon(
    _t: NeonToken,
    input: &[u8],
    state: &mut State,
    stop: &impl Stop,
) -> Result<usize, CompressionError> {
    light_optimal_body!(input, state, stop, lcp_long_neon, liveset_word64_neon)
}

#[inline(never)]
fn optimal_scalar(
    input: &[u8],
    state: &mut State,
    stop: &impl Stop,
) -> Result<usize, CompressionError> {
    light_optimal_body!(input, state, stop, lcp_long_scalar, liveset_word64_scalar)
}

pub(crate) fn encode_optimal(
    input: &[u8],
    output: &mut [u8],
    state: &mut State,
    stop: &impl Stop,
) -> Result<usize, CompressionError> {
    stop.check()?;
    if input.len() <= LIGHT_SMALL_LIM {
        return encode_small(input, output);
    }
    let lit = {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
        if let Some(t) = X64V4Token::summon() {
            optimal_v4(t, input, state, stop)?
        } else if let Some(t) = X64V3Token::summon() {
            optimal_v3(t, input, state, stop)?
        } else {
            optimal_scalar(input, state, stop)?
        }
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "sse2",
            feature = "simd",
            not(feature = "avx512")
        ))]
        if let Some(t) = X64V3Token::summon() {
            optimal_v3(t, input, state, stop)?
        } else {
            optimal_scalar(input, state, stop)?
        }
        #[cfg(all(target_arch = "aarch64", feature = "simd"))]
        if let Some(t) = NeonToken::summon() {
            optimal_neon(t, input, state, stop)?
        } else {
            optimal_scalar(input, state, stop)?
        }
        #[cfg(not(all(
            any(
                all(target_arch = "x86_64", target_feature = "sse2"),
                target_arch = "aarch64"
            ),
            feature = "simd"
        )))]
        {
            optimal_scalar(input, state, stop)?
        }
    };
    finish_stream(input, &state.ctrl, &state.lit_spans, lit, output)
}
