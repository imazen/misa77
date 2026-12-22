//! Pure-Rust misa77 Entropy (`0x02`) Fast (Level 11) and Mid/Balanced (Level 12) encoders:
//! - Level 11 (`EntropyFast`): 3-table hash (h3/h4/h8 with SIMD `eqmask8` + `rowpush8`),
//!   cost-modelled greedy lookahead + back-extension + SUB (`entropy_fast_cimpl`)
//! - Level 12 (`EntropyBalanced`): 4-table hash (h3/h4/h8/h16) + 2-arrival vectorized DP
//!   (`relax_mid_v4` 16-lane AVX-512 / `relax_mid_v3` 8-lane AVX2) + SUB (`entropy_mid_cimpl`)
//!
//! Algorithms derived from upstream misa77 v0.9.0 (`8d437fe4`),
//! `src/compressor_zoo/entropy_{fast,mid}_cimpl.h` and `src/entropy/hash_tables.h`.
//! Copyright (c) 2026 Shreyas Ghildiyal. See `LICENSE-MIT`.

use alloc::boxed::Box;
use alloc::vec::Vec;
#[cfg(feature = "simd")]
use archmage::prelude::*;
use enough::Stop;

use crate::encode::OutputWriter;
use crate::encode::block_coder::{
    CMD_OF, COST_INF, ENC_WINDOW, INITIAL_DIS, MAX_LIT, MIN_DIS, MIN_NEW_TOK_MATCH_LEN, PRICE_UNIT,
    PriceTable, RUN_TAB, Streams, TK_LIT, TK_REP, Token, kind_of, min_len,
};
#[cfg(all(target_arch = "aarch64", feature = "simd"))]
use crate::encode::simd_ops::{eqmask8_neon, lcp_long_neon, lcp32_neon, rowpush8_neon};
use crate::encode::simd_ops::{
    eqmask8_scalar, lcp_long_scalar, lcp32_scalar, relax_mid_scalar, rowpush8_scalar,
};
#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "simd"))]
use crate::encode::simd_ops::{eqmask8_v3, lcp_long_v3, lcp32_v3, relax_mid_v3, rowpush8_v3};
#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
use crate::encode::simd_ops::{eqmask8_v4, lcp_long_v4, lcp32_v4, relax_mid_v4, rowpush8_v4};
use crate::error::CompressionError;
use crate::header::{BLOCK, ENTROPY_TAG, PREFIX, SMALL, SUFFIX};

const PMASK: u32 = 0x00FF_FFFF;
const MAX_THRESHOLD: usize = 1 << 19;
const MIN_TABLE_BITS: u32 = 6;

#[inline(always)]
fn table_bits(max_bits: u32, n: usize) -> u32 {
    let mut halvings = 0u32;
    while halvings < max_bits && (n.checked_shl(halvings).is_some_and(|v| v <= MAX_THRESHOLD)) {
        halvings += 1;
    }
    let floor_bits = max_bits.min(MIN_TABLE_BITS);
    if max_bits > halvings + floor_bits {
        max_bits - halvings
    } else {
        floor_bits
    }
}

#[inline(always)]
fn slot_of(hash: u32, pos: usize) -> u32 {
    (hash << 24) | ((pos as u32) & PMASK)
}

#[inline(always)]
fn hash3(w: u64, bits: u32) -> usize {
    (((w as u32) & 0x00FF_FFFF).wrapping_mul(0x9E37_79B1) >> (32 - bits)) as usize
}

#[inline(always)]
fn hash4(w: u64, bits: u32) -> u32 {
    (w as u32).wrapping_mul(0x9E37_79B1) >> (24 - bits)
}

#[inline(always)]
fn hash8(w: u64, bits: u32) -> u32 {
    (w.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (56 - bits)) as u32
}

#[inline(always)]
fn hash16(w: u64, w2: u64, bits: u32) -> u32 {
    let h = w.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (((h ^ (h >> 29)).wrapping_add(w2)).wrapping_mul(0xC2B2_AE3D_27D4_EB4F) >> (56 - bits)) as u32
}

#[inline(always)]
fn load_u64(s: &[u8], at: usize) -> u64 {
    if let Some(c) = s.get(at..).and_then(|sl| sl.first_chunk::<8>()) {
        u64::from_le_bytes(*c)
    } else {
        0
    }
}

#[inline]
fn encode_small_entropy(input: &[u8], output: &mut [u8]) -> Result<usize, CompressionError> {
    let header = (ENTROPY_TAG << 56) | (input.len() as u64);
    let mut writer = OutputWriter::new(output);
    writer.write_slice(&header.to_le_bytes())?;
    writer.write_slice(input)?;
    Ok(writer.pos)
}

// ============================================================================
// Level 11: EntropyFast (entropy_fast_cimpl)
// ============================================================================

const FAST_H3_MAX_BITS: u32 = 14;
const FAST_H4_MAX_BITS: u32 = 20;
const FAST_H8_MAX_BITS: u32 = 19;
const FAST_LOOK_BIAS: i64 = 2 * PRICE_UNIT as i64;

pub(crate) struct FastState {
    h3_tab: Vec<u16>,
    h4_tab: Vec<u32>,
    h8_tab: Vec<[u32; 8]>,
    lit_pre: Vec<u32>,
    sub_lit_pre: Vec<u32>,
    prices: Box<PriceTable>,
    tokens: Vec<Token>,
    stream_a: Streams,
    stream_b: Streams,
    wbuf: Vec<u8>,
}

impl Default for FastState {
    fn default() -> Self {
        Self {
            h3_tab: Vec::new(),
            h4_tab: Vec::new(),
            h8_tab: Vec::new(),
            lit_pre: Vec::new(),
            sub_lit_pre: Vec::new(),
            prices: PriceTable::boxed_prior(),
            tokens: Vec::new(),
            stream_a: Streams::default(),
            stream_b: Streams::default(),
            wbuf: Vec::new(),
        }
    }
}

macro_rules! entropy_fast_body {
    (
        $state:expr,
        $src:expr,
        $writer:expr,
        $stop:expr,
        $lcp32:path,
        $lcp_long:path,
        $eqmask8:path,
        $rowpush8:path
    ) => {{
        let n = $src.len();
        let body_end = n - SUFFIX;
        let cap = BLOCK.min(body_end - PREFIX);

        let h3_bits = table_bits(FAST_H3_MAX_BITS, n);
        let h4_bits = table_bits(FAST_H4_MAX_BITS, n);
        let h8_bits = table_bits(FAST_H8_MAX_BITS, n);

        $state.h3_tab.clear();
        $state.h3_tab.resize(1usize << h3_bits, 0);
        $state.h4_tab.clear();
        $state.h4_tab.resize(1usize << h4_bits, 0);
        $state.h8_tab.clear();
        $state.h8_tab.resize(1usize << h8_bits, [0u32; 8]);
        $state.lit_pre.resize(cap + 1, 0);
        $state.sub_lit_pre.resize(cap + 128, 0);

        let mut next_ins = 0usize;
        let mut rep_dis = INITIAL_DIS;
        let mut have_prices = false;
        let mut cur_is_a = true;

        let mut bs = PREFIX;
        while bs < body_end {
            $stop.check()?;
            let be = ((bs / BLOCK + 1) * BLOCK).min(body_end);
            let block_len = be - bs;

            if !have_prices {
                $state.prices.set_prior();
            } else {
                let prev = if cur_is_a {
                    &$state.stream_b
                } else {
                    &$state.stream_a
                };
                $state.prices.set_from_streams(prev, false);
            }

            let mut sub_rep_dis = 0u32;
            let mut sub_base = 0usize;
            let mut sub_end = 0usize;

            if !$state.prices.sub {
                let mut acc = 0u32;
                $state.lit_pre[0] = 0;
                for x in 0..block_len {
                    acc += $state.prices.lit[usize::from($src[bs + x])];
                    $state.lit_pre[x + 1] = acc;
                }
            }

            $state.tokens.clear();
            let mut parse_rep = rep_dis;
            let mut anchor = bs;
            let mut p = bs;
            let mut next_stop = bs + 4096;

            let FastState {
                h3_tab,
                h4_tab,
                h8_tab,
                lit_pre,
                sub_lit_pre,
                prices,
                tokens,
                ..
            } = $state;

            macro_rules! mlen_fast {
                ($pos:expr, $cand:expr, $head:expr, $max_l:expr) => {{
                    let max_l: usize = $max_l;
                    if let Some(cc) = $src.get($cand..).and_then(|sl| sl.first_chunk::<32>()) {
                        let mut l = $lcp32($head, cc);
                        if l == 32 && max_l > 32 {
                            l += $lcp_long(&$src[$pos + 32..], &$src[$cand + 32..], max_l - 32);
                        }
                        l.min(max_l)
                    } else {
                        $lcp_long(&$src[$pos..], &$src[$cand..], max_l)
                    }
                }};
            }

            macro_rules! best_at {
                ($pos:expr, $rdis:expr, $run:expr) => {{
                    let pos: usize = $pos;
                    let rdis: u32 = $rdis;
                    let run: usize = $run;
                    let max_len = be - pos;

                    if next_ins + MIN_DIS <= pos {
                        let end = pos - MIN_DIS + 1;
                        for q in next_ins..end {
                            let w = load_u64($src, q);
                            h3_tab[hash3(w, h3_bits)] = q as u16;
                            let h4 = hash4(w, h4_bits);
                            let h8 = hash8(w, h8_bits);
                            h4_tab[(h4 >> 8) as usize] = slot_of(h4, q);
                            $rowpush8(&mut h8_tab[(h8 >> 8) as usize], slot_of(h8, q));
                        }
                        next_ins = end;
                    }

                    let mut best_len = 0usize;
                    let mut best_dis = 0u32;
                    let mut best_kind = TK_LIT;
                    let mut best_gain = i64::MIN;

                    macro_rules! consider {
                        ($kind:expr, $len:expr, $dis:expr) => {{
                            let kind: u8 = $kind;
                            let len: usize = $len;
                            let dis: u32 = $dis;
                            let mp = prices.token_price(kind, len, run);
                            if mp < COST_INF {
                                let op = if kind == TK_REP {
                                    0i64
                                } else {
                                    i64::from(prices.offset_price(kind, dis))
                                };
                                let sum_len = len.min(64);
                                let sum = if !prices.sub {
                                    i64::from(lit_pre[pos + sum_len - bs])
                                        - i64::from(lit_pre[pos - bs])
                                } else {
                                    if rdis != sub_rep_dis {
                                        sub_rep_dis = rdis;
                                        sub_base = pos;
                                        sub_end = pos;
                                        sub_lit_pre[0] = 0;
                                    }
                                    if pos + sum_len > sub_end {
                                        let mut acc = sub_lit_pre[sub_end - sub_base];
                                        let rdu = rdis as usize;
                                        for x in sub_end..(pos + sum_len) {
                                            let b = $src[x].wrapping_sub($src[x - rdu]);
                                            acc += prices.lit[usize::from(b)];
                                            sub_lit_pre[x - sub_base + 1] = acc;
                                        }
                                        sub_end = pos + sum_len;
                                    }
                                    i64::from(sub_lit_pre[pos + sum_len - sub_base])
                                        - i64::from(sub_lit_pre[pos - sub_base])
                                };
                                let ls = if len > sum_len {
                                    sum * (len as i64) / (sum_len as i64)
                                } else {
                                    sum
                                };
                                let gain = ls + i64::from(prices.run_extra_price(run + len))
                                    - i64::from(mp)
                                    - op;
                                if gain > 0
                                    && (gain > best_gain || (gain == best_gain && len > best_len))
                                {
                                    best_len = len;
                                    best_dis = dis;
                                    best_kind = kind;
                                    best_gain = gain;
                                }
                            }
                        }};
                    }

                    if let Some(head) = $src.get(pos..).and_then(|sl| sl.first_chunk::<32>()) {
                        let rep_mlen = mlen_fast!(pos, pos - (rdis as usize), head, max_len);
                        if rep_mlen >= 1 {
                            consider!(TK_REP, rep_mlen, rdis);
                        }

                        if max_len >= MIN_NEW_TOK_MATCH_LEN {
                            let w = load_u64($src, pos);
                            let h4 = hash4(w, h4_bits);
                            let h8 = hash8(w, h8_bits);
                            let min_d = MIN_DIS as u32;
                            let max_off = (ENC_WINDOW.min(pos as u32)).saturating_sub(min_d);

                            // h3 table (1-byte offset window only)
                            let near_dis = ((pos as u32)
                                .wrapping_sub(u32::from(h3_tab[hash3(w, h3_bits)])))
                                & 0xFFFF;
                            if near_dis.wrapping_sub(min_d) < 256 && near_dis != rdis {
                                let l = mlen_fast!(pos, pos - (near_dis as usize), head, max_len);
                                if l >= MIN_NEW_TOK_MATCH_LEN {
                                    consider!(kind_of(near_dis), l, near_dis);
                                }
                            }

                            // h4 table
                            let slot4 = h4_tab[(h4 >> 8) as usize];
                            let dis4 = (pos as u32).wrapping_sub(slot4) & PMASK;
                            if (slot4 >> 24) == (h4 & 255)
                                && dis4.wrapping_sub(min_d) <= max_off
                                && dis4 != rdis
                            {
                                let l = mlen_fast!(pos, pos - (dis4 as usize), head, max_len);
                                if l >= min_len(dis4) {
                                    consider!(kind_of(dis4), l, dis4);
                                }
                            }

                            // h8 table (8-slot SIMD tag filter)
                            let row = &h8_tab[(h8 >> 8) as usize];
                            let mut hits = $eqmask8(row, h8 & 255, 24);
                            let mut row_mlen = 0usize;
                            let mut row_dis = 0u32;
                            while hits != 0 {
                                let idx = hits.trailing_zeros() as usize;
                                hits &= hits - 1;
                                let dis = (pos as u32).wrapping_sub(row[idx]) & PMASK;
                                if dis.wrapping_sub(min_d) <= max_off && dis != rdis {
                                    let l = mlen_fast!(pos, pos - (dis as usize), head, max_len);
                                    if l >= min_len(dis) && l > row_mlen {
                                        row_mlen = l;
                                        row_dis = dis;
                                    }
                                }
                            }
                            if row_mlen != 0 {
                                consider!(kind_of(row_dis), row_mlen, row_dis);
                            }
                        }
                    }

                    (best_len, best_dis, best_kind, best_gain)
                }};
            }

            while p < be {
                if p >= next_stop {
                    $stop.check()?;
                    next_stop = p + 4096;
                }
                let (mut clen, mut cdis, mut ckind, mut cgain) = best_at!(p, parse_rep, p - anchor);
                if ckind == TK_LIT {
                    p += 1;
                    continue;
                }
                let mut q = p;
                while q + 1 < be {
                    let (nl, nd, nk, ng) = best_at!(q + 1, parse_rep, q + 1 - anchor);
                    if nk == TK_LIT || ng <= cgain + FAST_LOOK_BIAS {
                        break;
                    }
                    clen = nl;
                    cdis = nd;
                    ckind = nk;
                    cgain = ng;
                    q += 1;
                }
                let du = cdis as usize;
                while q > anchor && q > du && $src[q - 1] == $src[q - 1 - du] {
                    q -= 1;
                    clen += 1;
                }
                tokens.push(Token {
                    lits: (q - anchor) as u32,
                    len: clen as u32,
                    dist: cdis,
                    kind: ckind,
                });
                if ckind != TK_REP {
                    parse_rep = cdis;
                }
                p = q + clen;
                anchor = p;
            }
            tokens.push(Token {
                lits: (be - anchor) as u32,
                len: 0,
                dist: 0,
                kind: TK_LIT,
            });

            let cur = if cur_is_a {
                &mut $state.stream_a
            } else {
                &mut $state.stream_b
            };
            let end_rep = cur.emit($src, bs, &$state.tokens, &$state.prices, rep_dis);
            $stop.check()?;
            cur.analyse();
            let kept_coded =
                cur.write_block_or_store(&$src[bs..be], &[], &mut $state.wbuf, $writer)?;
            if kept_coded {
                rep_dis = end_rep;
            }
            cur_is_a = !cur_is_a;
            have_prices = true;
            bs = be;
        }
        Ok(())
    }};
}

#[cfg(feature = "avx512")]
#[attune(wrap, cfg(avx512), inline(never))]
fn entropy_fast_v4(
    _t: X64V4Token,
    state: &mut FastState,
    src: &[u8],
    writer: &mut OutputWriter<'_>,
    stop: &impl Stop,
) -> Result<(), CompressionError> {
    entropy_fast_body!(
        state,
        src,
        writer,
        stop,
        lcp32_v4,
        lcp_long_v4,
        eqmask8_v4,
        rowpush8_v4
    )
}

#[cfg(feature = "simd")]
#[attune(wrap, inline(never))]
fn entropy_fast_v3(
    _t: X64V3Token,
    state: &mut FastState,
    src: &[u8],
    writer: &mut OutputWriter<'_>,
    stop: &impl Stop,
) -> Result<(), CompressionError> {
    entropy_fast_body!(
        state,
        src,
        writer,
        stop,
        lcp32_v3,
        lcp_long_v3,
        eqmask8_v3,
        rowpush8_v3
    )
}

#[cfg(feature = "simd")]
#[attune(wrap, inline(never))]
fn entropy_fast_neon(
    _t: NeonToken,
    state: &mut FastState,
    src: &[u8],
    writer: &mut OutputWriter<'_>,
    stop: &impl Stop,
) -> Result<(), CompressionError> {
    entropy_fast_body!(
        state,
        src,
        writer,
        stop,
        lcp32_neon,
        lcp_long_neon,
        eqmask8_neon,
        rowpush8_neon
    )
}

#[inline(never)]
fn entropy_fast_scalar(
    state: &mut FastState,
    src: &[u8],
    writer: &mut OutputWriter<'_>,
    stop: &impl Stop,
) -> Result<(), CompressionError> {
    entropy_fast_body!(
        state,
        src,
        writer,
        stop,
        lcp32_scalar,
        lcp_long_scalar,
        eqmask8_scalar,
        rowpush8_scalar
    )
}

pub(crate) fn encode_fast(
    state: &mut FastState,
    input: &[u8],
    output: &mut [u8],
    stop: &impl Stop,
) -> Result<usize, CompressionError> {
    stop.check()?;
    if input.len() <= SMALL {
        return encode_small_entropy(input, output);
    }
    let header = (ENTROPY_TAG << 56) | (input.len() as u64);
    let mut writer = OutputWriter::new(output);
    writer.write_slice(&header.to_le_bytes())?;

    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
    if let Some(t) = X64V4Token::summon() {
        entropy_fast_v4(t, state, input, &mut writer, stop)?;
    } else if let Some(t) = X64V3Token::summon() {
        entropy_fast_v3(t, state, input, &mut writer, stop)?;
    } else {
        entropy_fast_scalar(state, input, &mut writer, stop)?;
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        feature = "simd",
        not(feature = "avx512")
    ))]
    if let Some(t) = X64V3Token::summon() {
        entropy_fast_v3(t, state, input, &mut writer, stop)?;
    } else {
        entropy_fast_scalar(state, input, &mut writer, stop)?;
    }
    #[cfg(all(target_arch = "aarch64", feature = "simd"))]
    if let Some(t) = NeonToken::summon() {
        entropy_fast_neon(t, state, input, &mut writer, stop)?;
    } else {
        entropy_fast_scalar(state, input, &mut writer, stop)?;
    }
    #[cfg(not(all(
        any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            target_arch = "aarch64"
        ),
        feature = "simd"
    )))]
    {
        entropy_fast_scalar(state, input, &mut writer, stop)?;
    }

    writer.write_slice(&input[..PREFIX])?;
    writer.write_slice(&input[input.len() - SUFFIX..])?;
    Ok(writer.pos)
}

// ============================================================================
// Level 12: EntropyBalanced (entropy_mid_cimpl — 4-table + 2-arrival SIMD DP)
// ============================================================================

const MID_H3_MAX_BITS: u32 = 16;
const MID_H4_MAX_BITS: u32 = 20;
const MID_H8_MAX_BITS: u32 = 20;
const MID_H16_MAX_BITS: u32 = 20;
const MID_ROW8: usize = 4;
const MID_ROW16: usize = 2;
const MID_SLOT_CNT: usize = 1 + 1 + MID_ROW8 + MID_ROW16; // 8

const MID_ALL_LENS: usize = 32;
const MID_WHOLE_ONLY: u32 = (MID_ALL_LENS + 1) as u32;
const MID_SKIP_MIN_LEN: usize = 8;
const MID_SKIP_HEAD: usize = 2;
const MID_SKIP_TAIL: usize = 1;
const MID_BACK_MAX: usize = 8;
const MID_NICE_LEN: usize = 256;
const MID_UNREACHED: u32 = 0x3FFF_FFFF;
const MID_NO_PRICE: u32 = MID_UNREACHED + 1;
const MID_DP_SLACK: usize = 48; // >= ALL_LENS + 16 (supports 16-lane AVX-512!)
const MID_STEP_KIND_SHIFT: u32 = 24;
const MID_STEP_FROM_SHIFT: u32 = 23;
const MID_STEP_LEN_MASK: u32 = (1u32 << MID_STEP_FROM_SHIFT) - 1;

#[derive(Clone, Copy, Default)]
struct MidCand {
    first_dis: u32,
    len: u32,
}

pub(crate) struct MidState {
    h3_tab: Vec<u32>,
    h4_tab: Vec<u32>,
    h8_tab: Vec<[u32; MID_ROW8]>,
    h16_tab: Vec<[u32; MID_ROW16]>,
    cands: Vec<MidCand>,
    cand_at: Vec<u32>,
    back_len: Vec<u32>,
    back_dis: Vec<u32>,
    nice_at: Vec<u32>,
    key0: Vec<u32>,
    rep0: Vec<u32>,
    step0: Vec<u32>,
    key1: Vec<u32>,
    rep1: Vec<u32>,
    step1: Vec<u32>,
    len_price: Box<[[[u32; 48]; RUN_TAB + 1]; 2]>,
    prices: Box<PriceTable>,
    tokens: Vec<Token>,
    stream_a: Streams,
    stream_b: Streams,
    wbuf: Vec<u8>,
}

impl Default for MidState {
    fn default() -> Self {
        Self {
            h3_tab: Vec::new(),
            h4_tab: Vec::new(),
            h8_tab: Vec::new(),
            h16_tab: Vec::new(),
            cands: Vec::new(),
            cand_at: Vec::new(),
            back_len: Vec::new(),
            back_dis: Vec::new(),
            nice_at: Vec::new(),
            key0: Vec::new(),
            rep0: Vec::new(),
            step0: Vec::new(),
            key1: Vec::new(),
            rep1: Vec::new(),
            step1: Vec::new(),
            len_price: Box::new([[[MID_NO_PRICE; 48]; RUN_TAB + 1]; 2]),
            prices: PriceTable::boxed_prior(),
            tokens: Vec::new(),
            stream_a: Streams::default(),
            stream_b: Streams::default(),
            wbuf: Vec::new(),
        }
    }
}

#[inline(always)]
fn push4(row: &mut [u32; 4], v: u32) {
    row[3] = row[2];
    row[2] = row[1];
    row[1] = row[0];
    row[0] = v;
}

#[inline(always)]
fn push2(row: &mut [u32; 2], v: u32) {
    row[1] = row[0];
    row[0] = v;
}

macro_rules! entropy_mid_body {
    (
        $state:expr,
        $src:expr,
        $writer:expr,
        $stop:expr,
        $lcp32:path,
        $lcp_long:path,
        $relax_mid:ident
    ) => {{
        let n = $src.len();
        let body_end = n - SUFFIX;
        let cap = BLOCK.min(body_end - PREFIX);

        let h3_bits = table_bits(MID_H3_MAX_BITS, n);
        let h4_bits = table_bits(MID_H4_MAX_BITS, n);
        let h8_bits = table_bits(MID_H8_MAX_BITS, n);
        let h16_bits = table_bits(MID_H16_MAX_BITS, n);

        $state.h3_tab.clear();
        $state.h3_tab.resize(1usize << h3_bits, 0);
        $state.h4_tab.clear();
        $state.h4_tab.resize(1usize << h4_bits, 0);
        $state.h8_tab.clear();
        $state.h8_tab.resize(1usize << h8_bits, [0u32; MID_ROW8]);
        $state.h16_tab.clear();
        $state.h16_tab.resize(1usize << h16_bits, [0u32; MID_ROW16]);

        $state
            .cands
            .resize((MID_SLOT_CNT + 1) * cap + 1, MidCand::default());
        $state.cand_at.resize(cap + 1, 0);
        $state.back_len.resize(cap, 0);
        $state.back_dis.resize(cap, 0);

        let dp_len = cap + 1 + MID_DP_SLACK;
        $state.key0.resize(dp_len, MID_UNREACHED);
        $state.rep0.resize(dp_len, 0);
        $state.step0.resize(dp_len, 0);
        $state.key1.resize(dp_len, MID_UNREACHED);
        $state.rep1.resize(dp_len, 0);
        $state.step1.resize(dp_len, 0);

        let mut next_ins = 0usize;
        let mut rep_dis = INITIAL_DIS;
        let mut have_prices = false;
        let mut cur_is_a = true;

        macro_rules! mlen_mid {
            ($pos:expr, $cand:expr, $head:expr, $max_l:expr) => {{
                let max_l: usize = $max_l;
                if let Some(cc) = $src.get($cand..).and_then(|sl| sl.first_chunk::<32>()) {
                    let mut l = $lcp32($head, cc);
                    if l == 32 && max_l > 32 {
                        l += $lcp_long(&$src[$pos + 32..], &$src[$cand + 32..], max_l - 32);
                    }
                    l.min(max_l)
                } else {
                    $lcp_long(&$src[$pos..], &$src[$cand..], max_l)
                }
            }};
        }

        let mut bs = PREFIX;
        while bs < body_end {
            $stop.check()?;
            let be = ((bs / BLOCK + 1) * BLOCK).min(body_end);
            let block_len = be - bs;

            // ---- 1. table_pass: collect candidates for block [bs, be) ----
            {
                let MidState {
                    h3_tab,
                    h4_tab,
                    h8_tab,
                    h16_tab,
                    cands,
                    cand_at,
                    back_len,
                    back_dis,
                    nice_at,
                    ..
                } = $state;
                let mut cnt = 0usize;
                nice_at.clear();
                let mut force_pos = 0usize;
                let mut force_len = 0usize;
                let mut force_dis = 0u32;
                let mut skip_lo = 0usize;
                let mut skip_hi = 0usize;

                let mut len_arr = [0usize; MID_SLOT_CNT];
                let mut dis_arr = [0u32; MID_SLOT_CNT];

                for i in 0..block_len {
                    if (i & 4095) == 0 {
                        $stop.check()?;
                    }
                    let p = bs + i;
                    cand_at[i] = cnt as u32;
                    back_len[i] = 0;

                    if i >= skip_lo && i < skip_hi {
                        let rest = force_len - (i - force_pos);
                        if rest >= min_len(force_dis) {
                            cands[cnt] = MidCand {
                                first_dis: force_dis | (MID_WHOLE_ONLY << 24),
                                len: rest as u32,
                            };
                            cnt += 1;
                        }
                        continue;
                    }

                    // insert_upto(p)
                    if next_ins + MIN_DIS <= p {
                        let end = p - MIN_DIS + 1;
                        for q in next_ins..end {
                            let w = load_u64($src, q);
                            let w2 = load_u64($src, q + 8);
                            let h4 = hash4(w, h4_bits);
                            let h8 = hash8(w, h8_bits);
                            let h16 = hash16(w, w2, h16_bits);
                            h3_tab[hash3(w, h3_bits)] = q as u32;
                            h4_tab[(h4 >> 8) as usize] = slot_of(h4, q);
                            push4(&mut h8_tab[(h8 >> 8) as usize], slot_of(h8, q));
                            push2(&mut h16_tab[(h16 >> 8) as usize], slot_of(h16, q));
                        }
                        next_ins = end;
                    }

                    // query(p)
                    let max_len = be - p;
                    let w = load_u64($src, p);
                    let w2 = load_u64($src, p + 8);
                    let head_opt = $src.get(p..).and_then(|sl| sl.first_chunk::<32>());

                    let eval_slot = |d: u32, ok: bool, floor_len: usize| -> usize {
                        let valid = ok
                            && d.wrapping_sub(MIN_DIS as u32) <= ENC_WINDOW - MIN_DIS as u32
                            && (d as usize) <= p;
                        if !valid {
                            return 0;
                        }
                        let l = if let Some(head) = head_opt {
                            mlen_mid!(p, p - (d as usize), head, max_len)
                        } else {
                            $lcp_long(&$src[p..], &$src[p - (d as usize)..], max_len)
                        };
                        if l >= floor_len { l } else { 0 }
                    };

                    // slot 0: h3
                    let d3 = (p as u32).wrapping_sub(h3_tab[hash3(w, h3_bits)]);
                    let l3 = eval_slot(d3, true, 3);
                    len_arr[0] = if l3 == 3 && min_len(d3) > 3 { 0 } else { l3 };
                    dis_arr[0] = d3;

                    // slot 1: h4
                    let h4 = hash4(w, h4_bits);
                    let v4 = h4_tab[(h4 >> 8) as usize];
                    let d4 = (p as u32).wrapping_sub(v4) & PMASK;
                    len_arr[1] = eval_slot(d4, (v4 >> 24) == (h4 & 255), 4);
                    dis_arr[1] = d4;

                    // slots 2..6: h8
                    let h8 = hash8(w, h8_bits);
                    let r8 = h8_tab[(h8 >> 8) as usize];
                    for x in 0..MID_ROW8 {
                        let v = r8[x];
                        let d = (p as u32).wrapping_sub(v) & PMASK;
                        len_arr[2 + x] = eval_slot(d, (v >> 24) == (h8 & 255), 4);
                        dis_arr[2 + x] = d;
                    }

                    // slots 6..8: h16
                    let h16 = hash16(w, w2, h16_bits);
                    let r16 = h16_tab[(h16 >> 8) as usize];
                    for x in 0..MID_ROW16 {
                        let v = r16[x];
                        let d = (p as u32).wrapping_sub(v) & PMASK;
                        len_arr[2 + MID_ROW8 + x] = eval_slot(d, (v >> 24) == (h16 & 255), 4);
                        dis_arr[2 + MID_ROW8 + x] = d;
                    }

                    let mut best_len = 0usize;
                    let mut best_dis = 0u32;
                    let mut has_force_dis = false;

                    for j in 0..MID_SLOT_CNT {
                        let l = len_arr[j];
                        let d = dis_arr[j];
                        let first_l = min_len(d);
                        let ok = l >= first_l;
                        if ok {
                            cands[cnt] = MidCand {
                                first_dis: d | ((first_l as u32) << 24),
                                len: l as u32,
                            };
                            cnt += 1;
                        }
                        if l > best_len || (l == best_len && d < best_dis) {
                            best_len = l;
                            best_dis = d;
                        }
                        if l != 0 && d == force_dis {
                            has_force_dis = true;
                        }
                        if ok && p >= (d as usize) + 8 {
                            let x = load_u64($src, p - 8) ^ load_u64($src, p - 8 - (d as usize));
                            let mut back = if x != 0 {
                                (x.leading_zeros() as usize) >> 3
                            } else {
                                8
                            };
                            back = back.min(i).min(MID_BACK_MAX);
                            for k in 1..=back {
                                let nl = (l + k) as u32;
                                if back_len[i - k] < nl {
                                    back_len[i - k] = nl;
                                    back_dis[i - k] = d;
                                }
                            }
                        }
                    }

                    if i > force_pos && i < force_pos + force_len {
                        let rest = force_len - (i - force_pos);
                        if rest >= min_len(force_dis) && !has_force_dis {
                            cands[cnt] = MidCand {
                                first_dis: force_dis | (MID_WHOLE_ONLY << 24),
                                len: rest as u32,
                            };
                            cnt += 1;
                        }
                    }

                    if best_len >= MID_SKIP_MIN_LEN && i + best_len > force_pos + force_len {
                        force_pos = i;
                        force_len = best_len;
                        force_dis = best_dis;
                        skip_lo = i + 1 + MID_SKIP_HEAD;
                        skip_hi = i + best_len - MID_SKIP_TAIL;
                    }

                    if best_len >= MID_NICE_LEN {
                        nice_at.push(i as u32);
                    }
                }
                cand_at[block_len] = cnt as u32;
                nice_at.push(u32::MAX);
            }

            // ---- 2. Helper macro to run forward + backward DP under current prices ----
            macro_rules! run_mid_dp {
                () => {{
                    let MidState {
                        cands,
                        cand_at,
                        back_len,
                        back_dis,
                        nice_at,
                        key0,
                        rep0,
                        step0,
                        key1,
                        rep1,
                        step1,
                        len_price,
                        prices,
                        tokens,
                        ..
                    } = $state;

                    for c in 0..2usize {
                        for run in 0..=RUN_TAB {
                            for len in 0..48usize {
                                let pr = prices.carry_price[c][run][len];
                                len_price[c][run][len] =
                                    if pr >= COST_INF { MID_NO_PRICE } else { pr };
                            }
                        }
                    }
                    let whole_cmd_price = prices.cmd[usize::from(CMD_OF.lit[MAX_LIT])];

                    key0[..block_len + MID_DP_SLACK].fill(MID_UNREACHED);
                    key1[..block_len + MID_DP_SLACK].fill(MID_UNREACHED);
                    key0[0] = 0;
                    rep0[0] = rep_dis;
                    step0[0] = u32::from(TK_LIT) << MID_STEP_KIND_SHIFT;

                    let mut nice_idx = 0usize;
                    let mut skip_until = 0usize;

                    macro_rules! arrive {
                        ($q:expr, $nk:expr, $nr:expr, $ns:expr) => {{
                            let q: usize = $q;
                            let nk: u32 = $nk;
                            let nr: u32 = $nr;
                            let ns: u32 = $ns;
                            let k0 = key0[q];
                            let r0 = rep0[q];
                            let s0 = step0[q];
                            if nk < k0 {
                                if r0 != nr {
                                    key1[q] = k0;
                                    rep1[q] = r0;
                                    step1[q] = s0;
                                }
                                key0[q] = nk;
                                rep0[q] = nr;
                                step0[q] = ns;
                            } else if nr != r0 && nk < key1[q] {
                                key1[q] = nk;
                                rep1[q] = nr;
                                step1[q] = ns;
                            }
                        }};
                    }

                    for i in 0..block_len {
                        if (i & 4095) == 0 {
                            $stop.check()?;
                        }
                        while (nice_at[nice_idx] as usize) < i {
                            nice_idx += 1;
                        }
                        if key0[i] == MID_UNREACHED || i < skip_until {
                            continue;
                        }

                        let p = bs + i;
                        let max_len = block_len - i;
                        let head_opt = $src.get(p..).and_then(|sl| sl.first_chunk::<32>());

                        let mut lits = [(0u32, 0u32, 0u32); 2];
                        let mut lit_cnt = 0usize;

                        for a in 0..2usize {
                            let cur_key = if a == 0 { key0[i] } else { key1[i] };
                            if cur_key == MID_UNREACHED {
                                break;
                            }
                            let rdis = if a == 0 { rep0[i] } else { rep1[i] };
                            let last = if a == 0 { step0[i] } else { step1[i] };
                            let from = (a as u32) << MID_STEP_FROM_SHIFT;
                            let run = if (last >> MID_STEP_KIND_SHIFT) == u32::from(TK_LIT) {
                                (last & MID_STEP_LEN_MASK) as usize
                            } else {
                                0
                            };

                            let (run_rest, whole_cmds) = if run > RUN_TAB {
                                let wc = (run - (MAX_LIT + 1)) / MAX_LIT;
                                (run - MAX_LIT * wc, wc)
                            } else {
                                (run, 0)
                            };
                            let whole_price = (whole_cmds as u32) * whole_cmd_price;
                            let cost = cur_key - (prices.run_extra[run_rest] + whole_price);
                            let base = cost + whole_price;

                            let rdu = rdis as usize;
                            let rep_len = if let Some(head) = head_opt {
                                mlen_mid!(p, p - rdu, head, max_len)
                            } else {
                                $lcp_long(&$src[p..], &$src[p - rdu..], max_len)
                            };

                            if a == 0
                                && (rep_len >= MID_NICE_LEN || (nice_at[nice_idx] as usize) == i)
                            {
                                let mut clen = 0usize;
                                let mut cdis = 0u32;
                                let c0 = cand_at[i] as usize;
                                let c1 = cand_at[i + 1] as usize;
                                for c in &cands[c0..c1] {
                                    if (c.len as usize) > clen {
                                        clen = c.len as usize;
                                        cdis = c.first_dis & 0x00FF_FFFF;
                                    }
                                }
                                if (back_len[i] as usize) > clen {
                                    clen = back_len[i] as usize;
                                    cdis = back_dis[i];
                                }
                                if clen.max(rep_len) >= MID_NICE_LEN {
                                    let mut resume = clen.max(rep_len);
                                    if rep_len >= MID_NICE_LEN {
                                        let pr = prices.token_price(TK_REP, rep_len, run);
                                        if pr < COST_INF {
                                            arrive!(
                                                i + rep_len,
                                                cost + pr,
                                                rdis,
                                                (u32::from(TK_REP) << MID_STEP_KIND_SHIFT)
                                                    | (rep_len as u32)
                                            );
                                        }
                                        resume = resume.min(rep_len);
                                    }
                                    if clen >= MID_NICE_LEN && cdis != rdis {
                                        let kind = kind_of(cdis);
                                        let pr = prices.token_price(kind, clen, run);
                                        if pr < COST_INF {
                                            arrive!(
                                                i + clen,
                                                cost + pr + prices.offset_price(kind, cdis),
                                                cdis,
                                                (u32::from(kind) << MID_STEP_KIND_SHIFT)
                                                    | (clen as u32)
                                            );
                                        }
                                        resume = resume.min(clen);
                                    }
                                    skip_until = i + resume;
                                    break;
                                }
                            }

                            // Literal step
                            let x = if prices.sub {
                                $src[p].wrapping_sub($src[p - rdu])
                            } else {
                                $src[p]
                            };
                            lits[lit_cnt] = (
                                cost + prices.lit[usize::from(x)] + prices.run_extra_price(run + 1),
                                rdis,
                                (u32::from(TK_LIT) << MID_STEP_KIND_SHIFT)
                                    | from
                                    | ((run + 1) as u32),
                            );
                            lit_cnt += 1;

                            // Repeat match
                            let rep_step = (u32::from(TK_REP) << MID_STEP_KIND_SHIFT) | from;
                            if rep_len != 0 && a == 1 {
                                let len = rep_len.min(MID_ALL_LENS);
                                let pr = len_price[0][run_rest][len];
                                if pr < MID_NO_PRICE {
                                    arrive!(i + len, base + pr, rdis, rep_step | (len as u32));
                                }
                            } else if rep_len != 0 {
                                $relax_mid::<true>(
                                    i,
                                    base,
                                    &len_price[0][run_rest],
                                    rdis,
                                    rep_step,
                                    1,
                                    rep_len.min(MID_ALL_LENS),
                                    key0,
                                    rep0,
                                    step0,
                                    key1,
                                    rep1,
                                    step1,
                                );
                            }
                            if rep_len > MID_ALL_LENS {
                                let pr = prices.token_price(TK_REP, rep_len, run);
                                if pr < COST_INF {
                                    arrive!(
                                        i + rep_len,
                                        cost + pr,
                                        rdis,
                                        rep_step | (rep_len as u32)
                                    );
                                }
                            }

                            if a == 1 {
                                break;
                            }

                            // New-distance candidates from arrival 0
                            let c0 = cand_at[i] as usize;
                            let c1 = cand_at[i + 1] as usize;
                            for c in &cands[c0..c1] {
                                let dis = c.first_dis & 0x00FF_FFFF;
                                if dis == rdis {
                                    continue;
                                }
                                let clen = c.len as usize;
                                let fl_raw = c.first_dis >> 24;
                                let first_l = if fl_raw == MID_WHOLE_ONLY {
                                    clen.min(MID_WHOLE_ONLY as usize)
                                } else {
                                    fl_raw as usize
                                };
                                let kind = kind_of(dis);
                                let op = prices.offset_price(kind, dis);
                                let last_l = clen.min(MID_ALL_LENS);
                                if first_l <= last_l {
                                    $relax_mid::<false>(
                                        i,
                                        base + op,
                                        &len_price[1][run_rest],
                                        dis,
                                        u32::from(kind) << MID_STEP_KIND_SHIFT,
                                        first_l,
                                        last_l,
                                        key0,
                                        rep0,
                                        step0,
                                        key1,
                                        rep1,
                                        step1,
                                    );
                                }
                                if clen > MID_ALL_LENS {
                                    let pr = prices.token_price(kind, clen, run);
                                    if pr < COST_INF {
                                        arrive!(
                                            i + clen,
                                            cost + pr + op,
                                            dis,
                                            (u32::from(kind) << MID_STEP_KIND_SHIFT)
                                                | (clen as u32)
                                        );
                                    }
                                }
                            }
                            if back_len[i] != 0 {
                                let dis = back_dis[i];
                                if dis != rdis {
                                    let clen = (back_len[i] as usize).min(max_len);
                                    let first_l = min_len(dis);
                                    let kind = kind_of(dis);
                                    let op = prices.offset_price(kind, dis);
                                    let last_l = clen.min(MID_ALL_LENS);
                                    if first_l <= last_l {
                                        $relax_mid::<false>(
                                            i,
                                            base + op,
                                            &len_price[1][run_rest],
                                            dis,
                                            u32::from(kind) << MID_STEP_KIND_SHIFT,
                                            first_l,
                                            last_l,
                                            key0,
                                            rep0,
                                            step0,
                                            key1,
                                            rep1,
                                            step1,
                                        );
                                    }
                                    if clen > MID_ALL_LENS {
                                        let pr = prices.token_price(kind, clen, run);
                                        if pr < COST_INF {
                                            arrive!(
                                                i + clen,
                                                cost + pr + op,
                                                dis,
                                                (u32::from(kind) << MID_STEP_KIND_SHIFT)
                                                    | (clen as u32)
                                            );
                                        }
                                    }
                                }
                            }
                        }

                        for &(lk, lr, ls) in &lits[..lit_cnt] {
                            arrive!(i + 1, lk, lr, ls);
                        }
                    }

                    // Backward walk
                    tokens.clear();
                    let mut trail = 0u32;
                    let mut seen_match = false;
                    let mut i = block_len;
                    let mut a = 0usize;
                    while i > 0 {
                        let (st, dis) = if a == 0 {
                            (step0[i], rep0[i])
                        } else {
                            (step1[i], rep1[i])
                        };
                        let kind = (st >> MID_STEP_KIND_SHIFT) as u8;
                        a = ((st >> MID_STEP_FROM_SHIFT) & 1) as usize;
                        if kind == TK_LIT {
                            if seen_match {
                                if let Some(last) = tokens.last_mut() {
                                    last.lits += 1;
                                }
                            } else {
                                trail += 1;
                            }
                            i -= 1;
                        } else {
                            let len = st & MID_STEP_LEN_MASK;
                            tokens.push(Token {
                                lits: 0,
                                len,
                                dist: dis,
                                kind,
                            });
                            seen_match = true;
                            i -= len as usize;
                        }
                    }
                    tokens.reverse();
                    tokens.push(Token {
                        lits: trail,
                        len: 0,
                        dist: 0,
                        kind: TK_LIT,
                    });
                }};
            }

            if !have_prices {
                $state.prices.set_prior();
                run_mid_dp!();
                let cur = if cur_is_a {
                    &mut $state.stream_a
                } else {
                    &mut $state.stream_b
                };
                let _ = cur.emit($src, bs, &$state.tokens, &$state.prices, rep_dis);
                cur.analyse();
                let cur_ref = if cur_is_a {
                    &$state.stream_a
                } else {
                    &$state.stream_b
                };
                $state.prices.set_from_streams(cur_ref, false);
            } else {
                let prev = if cur_is_a {
                    &$state.stream_b
                } else {
                    &$state.stream_a
                };
                $state.prices.set_from_streams(prev, false);
            }

            run_mid_dp!();
            let cur = if cur_is_a {
                &mut $state.stream_a
            } else {
                &mut $state.stream_b
            };
            let end_rep = cur.emit($src, bs, &$state.tokens, &$state.prices, rep_dis);
            $stop.check()?;
            cur.analyse();
            let kept_coded =
                cur.write_block_or_store(&$src[bs..be], &[], &mut $state.wbuf, $writer)?;
            if kept_coded {
                rep_dis = end_rep;
            }
            cur_is_a = !cur_is_a;
            have_prices = true;
            bs = be;
        }
        Ok(())
    }};
}

#[cfg(feature = "avx512")]
#[attune(wrap, cfg(avx512), inline(never))]
fn entropy_mid_v4(
    _t: X64V4Token,
    state: &mut MidState,
    src: &[u8],
    writer: &mut OutputWriter<'_>,
    stop: &impl Stop,
) -> Result<(), CompressionError> {
    entropy_mid_body!(
        state,
        src,
        writer,
        stop,
        lcp32_v4,
        lcp_long_v4,
        relax_mid_v4
    )
}

#[cfg(feature = "simd")]
#[attune(wrap, inline(never))]
fn entropy_mid_v3(
    _t: X64V3Token,
    state: &mut MidState,
    src: &[u8],
    writer: &mut OutputWriter<'_>,
    stop: &impl Stop,
) -> Result<(), CompressionError> {
    entropy_mid_body!(
        state,
        src,
        writer,
        stop,
        lcp32_v3,
        lcp_long_v3,
        relax_mid_v3
    )
}

// Note: 4-wide NEON DP relaxation regresses ~8% vs scalar branch-skipping on
// wide OoO ARM64 cores (Apple M6), so NEON accelerates LCP matching here while
// keeping `relax_mid_scalar`.
#[cfg(feature = "simd")]
#[attune(wrap, inline(never))]
fn entropy_mid_neon(
    _t: NeonToken,
    state: &mut MidState,
    src: &[u8],
    writer: &mut OutputWriter<'_>,
    stop: &impl Stop,
) -> Result<(), CompressionError> {
    entropy_mid_body!(
        state,
        src,
        writer,
        stop,
        lcp32_neon,
        lcp_long_neon,
        relax_mid_scalar
    )
}

#[inline(never)]
fn entropy_mid_scalar(
    state: &mut MidState,
    src: &[u8],
    writer: &mut OutputWriter<'_>,
    stop: &impl Stop,
) -> Result<(), CompressionError> {
    entropy_mid_body!(
        state,
        src,
        writer,
        stop,
        lcp32_scalar,
        lcp_long_scalar,
        relax_mid_scalar
    )
}

pub(crate) fn encode_mid(
    state: &mut MidState,
    input: &[u8],
    output: &mut [u8],
    stop: &impl Stop,
) -> Result<usize, CompressionError> {
    stop.check()?;
    if input.len() <= SMALL {
        return encode_small_entropy(input, output);
    }
    let header = (ENTROPY_TAG << 56) | (input.len() as u64);
    let mut writer = OutputWriter::new(output);
    writer.write_slice(&header.to_le_bytes())?;

    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
    if let Some(t) = X64V4Token::summon() {
        entropy_mid_v4(t, state, input, &mut writer, stop)?;
    } else if let Some(t) = X64V3Token::summon() {
        entropy_mid_v3(t, state, input, &mut writer, stop)?;
    } else {
        entropy_mid_scalar(state, input, &mut writer, stop)?;
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        feature = "simd",
        not(feature = "avx512")
    ))]
    if let Some(t) = X64V3Token::summon() {
        entropy_mid_v3(t, state, input, &mut writer, stop)?;
    } else {
        entropy_mid_scalar(state, input, &mut writer, stop)?;
    }
    #[cfg(all(target_arch = "aarch64", feature = "simd"))]
    if let Some(t) = NeonToken::summon() {
        entropy_mid_neon(t, state, input, &mut writer, stop)?;
    } else {
        entropy_mid_scalar(state, input, &mut writer, stop)?;
    }
    #[cfg(not(all(
        any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            target_arch = "aarch64"
        ),
        feature = "simd"
    )))]
    {
        entropy_mid_scalar(state, input, &mut writer, stop)?;
    }

    writer.write_slice(&input[..PREFIX])?;
    writer.write_slice(&input[input.len() - SUFFIX..])?;
    Ok(writer.pos)
}
