//! Pure-Rust misa77 Heavy (`0x01` `codebook_a` / `0x05` `codebook_s`) encoders:
//! - `Heavy` (fast greedy): 4-slot hash ring + repeat-first greedy encoder (~140 MB/s)
//! - `HeavyOptimal` (level 6): SAIS suffix array + 3-window liveset + exact shift-dominance DP
//!   with AVX-512/AVX2 `mismatch48` & `lcp_long` (`heavy_optimal_cimpl`)
//!
//! Optimal algorithm and codebooks derived from upstream misa77 v0.9.0 (`8d437fe4`),
//! `src/compressor_zoo/heavy_optimal_cimpl.h`.
//! Copyright (c) 2026 Shreyas Ghildiyal. See `LICENSE-MIT`.

use alloc::vec::Vec;
#[cfg(feature = "simd")]
use archmage::prelude::*;
use enough::Stop;

use crate::encode::OutputWriter;
use crate::encode::sais::{Liveset, Sais, liveset_build_with};
#[cfg(all(target_arch = "aarch64", feature = "simd"))]
use crate::encode::simd_ops::{lcp_long_neon, liveset_word64_neon, mismatch48_neon};
use crate::encode::simd_ops::{lcp_long_scalar, liveset_word64_scalar, mismatch48_scalar};
#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "simd"))]
use crate::encode::simd_ops::{lcp_long_v3, liveset_word64_v3, mismatch48_v3};
use crate::error::CompressionError;
use crate::header::{HEAVY_LITERAL_SUFFIX, HEAVY_SMALL_LIM, HEAVY_TAG_A, HEAVY_TAG_S};
use crate::heavy::{
    BIG_FLAG, CODEBOOK_A, CODEBOOK_S, CODEBOOK_SIZE, DEC_LITERAL_COPY, DecodeTables, Entry, Kind,
    MAX_DIS_S, MAX_SMALL_LEN, MIN_DIS, TABLES_A, TABLES_S, offset_bytes,
};

const CODEBOOK_S_LIM: usize = 1 << 18;
const BLOCK_SIZE: usize = 1 << 18;
const FAR_WINDOW: usize = 1 << 20;
const SEGMENT_SIZE: usize = 1 << 20;
const MAX_DIS_S_KIND: usize = MIN_DIS + 255; // 288
const MAX_REPEAT_MATCH: usize = 65_536;

// Fast greedy constants
const HASH_BITS: u32 = 15;
const HASH_SIZE: usize = 1 << HASH_BITS;
const HASH_SLOTS: usize = 4;
const MK_R: usize = 0;
const MK_S: usize = 1;
const MK_N: usize = 2;
const MK_F: usize = 3;

// Optimal (L6) DP constants
const UNIT: u32 = 256;
const TOKEN_COST: u32 = UNIT + 1;
const NEAR_DIS: usize = 64;
const NEAR_COST: u32 = 2 * UNIT;
const COST_INF: u32 = u32::MAX / 2;
const CARRY_MAX: usize = 1 << 16;
const REUSE_MIN: usize = 1024;
const WINDOW_CNT: usize = 3;
const WINDOW_KINDS: [Kind; WINDOW_CNT] = [Kind::F, Kind::N, Kind::S];
const SHORT_LEN: usize = MAX_SMALL_LEN; // 32
const MAX_LIT: usize = DEC_LITERAL_COPY; // 16

const fn window_of(k: Kind) -> usize {
    match k {
        Kind::F => 0,
        Kind::N => 1,
        _ => 2,
    }
}

const fn window_reach(w: usize) -> usize {
    match WINDOW_KINDS[w] {
        Kind::F => FAR_WINDOW,
        Kind::N => MAX_DIS_S,
        _ => MAX_DIS_S_KIND,
    }
}

// ============================================================================
// Fast greedy EncodeBook + state
// ============================================================================

struct EncodeBook {
    l_pow2: [u8; 16],
    r_pow2: [u8; 13],
    code: [[[u8; MAX_SMALL_LEN + 1]; DEC_LITERAL_COPY + 1]; 4],
    best_len: [[[u8; MAX_SMALL_LEN + 1]; DEC_LITERAL_COPY + 1]; 4],
    has_f: bool,
}

const fn build_encode_book(cb: &[Entry; CODEBOOK_SIZE]) -> EncodeBook {
    let mut l_pow2 = [0u8; 16];
    let mut r_pow2 = [0u8; 13];
    let mut code = [[[0u8; MAX_SMALL_LEN + 1]; DEC_LITERAL_COPY + 1]; 4];
    let mut best_len = [[[0u8; MAX_SMALL_LEN + 1]; DEC_LITERAL_COPY + 1]; 4];
    let mut has_f = false;

    let mut i = 0usize;
    while i < CODEBOOK_SIZE {
        let e = cb[i];
        match e.kind {
            Kind::L => {
                if e.lit.is_power_of_two() && e.lit <= 32768 {
                    l_pow2[e.lit.trailing_zeros() as usize] = i as u8;
                }
            }
            Kind::R => {
                if e.lit == 0 && e.len >= 16 && e.len <= 65536 && e.len.is_power_of_two() {
                    r_pow2[(e.len.trailing_zeros() - 4) as usize] = i as u8;
                }
                if (e.lit as usize) <= DEC_LITERAL_COPY && (e.len as usize) <= MAX_SMALL_LEN {
                    code[MK_R][e.lit as usize][e.len as usize] = i as u8;
                }
            }
            Kind::S => {
                if (e.lit as usize) <= DEC_LITERAL_COPY && (e.len as usize) <= MAX_SMALL_LEN {
                    code[MK_S][e.lit as usize][e.len as usize] = i as u8;
                }
            }
            Kind::N => {
                if (e.lit as usize) <= DEC_LITERAL_COPY && (e.len as usize) <= MAX_SMALL_LEN {
                    code[MK_N][e.lit as usize][e.len as usize] = i as u8;
                }
            }
            Kind::F => {
                has_f = true;
                if (e.lit as usize) <= DEC_LITERAL_COPY && (e.len as usize) <= MAX_SMALL_LEN {
                    code[MK_F][e.lit as usize][e.len as usize] = i as u8;
                }
            }
        }
        i += 1;
    }

    let mut k = 0;
    while k < 4 {
        let mut l = 0;
        while l <= DEC_LITERAL_COPY {
            let mut cur_best = 0u8;
            let mut m = 0;
            while m <= MAX_SMALL_LEN {
                if code[k][l][m] != 0 {
                    cur_best = m as u8;
                }
                best_len[k][l][m] = cur_best;
                m += 1;
            }
            l += 1;
        }
        k += 1;
    }

    EncodeBook {
        l_pow2,
        r_pow2,
        code,
        best_len,
        has_f,
    }
}

static ENC_BOOK_A: EncodeBook = build_encode_book(&CODEBOOK_A);
static ENC_BOOK_S: EncodeBook = build_encode_book(&CODEBOOK_S);

// ============================================================================
// Optimal (L6) ParseBook (const-built from CODEBOOK_A / CODEBOOK_S)
// ============================================================================

struct ParseBook {
    l_cnt: usize,
    l_lit: [u32; CODEBOOK_SIZE],
    l_code: [u8; CODEBOOK_SIZE],

    r_cnt: [usize; MAX_LIT + 1],
    r_len: [[u8; SHORT_LEN]; MAX_LIT + 1],
    r_code: [[u8; SHORT_LEN]; MAX_LIT + 1],
    r_lits: u64,
    has_r: bool,

    big_cnt: usize,
    big_len: [u32; CODEBOOK_SIZE],
    big_code: [u8; CODEBOOK_SIZE],

    m_cnt: [usize; WINDOW_CNT],
    m_len: [[u8; SHORT_LEN]; WINDOW_CNT],
    lits: [[u32; SHORT_LEN + 2]; WINDOW_CNT],
    code: [[[u8; SHORT_LEN + 1]; MAX_LIT + 1]; WINDOW_CNT],
    has_window: [bool; WINDOW_CNT],

    shifted: [[u32; SHORT_LEN + 1]; WINDOW_CNT],
    shifted0: [[u32; SHORT_LEN + 1]; WINDOW_CNT],
    r_shifted: [u64; MAX_LIT + 1],

    history: usize,
}

const fn insert_u32(
    vals: &mut [u32; CODEBOOK_SIZE],
    codes: &mut [u8; CODEBOOK_SIZE],
    n: &mut usize,
    v: u32,
    c: u8,
) {
    let mut j = *n;
    *n += 1;
    while j > 0 && vals[j - 1] > v {
        vals[j] = vals[j - 1];
        codes[j] = codes[j - 1];
        j -= 1;
    }
    vals[j] = v;
    codes[j] = c;
}

const fn insert_u8(
    vals: &mut [u8; SHORT_LEN],
    codes: &mut [u8; SHORT_LEN],
    n: &mut usize,
    v: u8,
    c: u8,
) {
    let mut j = *n;
    *n += 1;
    while j > 0 && vals[j - 1] > v {
        vals[j] = vals[j - 1];
        codes[j] = codes[j - 1];
        j -= 1;
    }
    vals[j] = v;
    codes[j] = c;
}

const fn build_parse_book(cb: &[Entry; CODEBOOK_SIZE]) -> ParseBook {
    let mut b = ParseBook {
        l_cnt: 0,
        l_lit: [0; CODEBOOK_SIZE],
        l_code: [0; CODEBOOK_SIZE],
        r_cnt: [0; MAX_LIT + 1],
        r_len: [[0; SHORT_LEN]; MAX_LIT + 1],
        r_code: [[0; SHORT_LEN]; MAX_LIT + 1],
        r_lits: 0,
        has_r: false,
        big_cnt: 0,
        big_len: [0; CODEBOOK_SIZE],
        big_code: [0; CODEBOOK_SIZE],
        m_cnt: [0; WINDOW_CNT],
        m_len: [[0; SHORT_LEN]; WINDOW_CNT],
        lits: [[0; SHORT_LEN + 2]; WINDOW_CNT],
        code: [[[0; SHORT_LEN + 1]; MAX_LIT + 1]; WINDOW_CNT],
        has_window: [false; WINDOW_CNT],
        shifted: [[0; SHORT_LEN + 1]; WINDOW_CNT],
        shifted0: [[0; SHORT_LEN + 1]; WINDOW_CNT],
        r_shifted: [0; MAX_LIT + 1],
        history: 0,
    };

    let mut c = 0usize;
    while c < CODEBOOK_SIZE {
        let e = cb[c];
        match e.kind {
            Kind::L => {
                insert_u32(&mut b.l_lit, &mut b.l_code, &mut b.l_cnt, e.lit, c as u8);
            }
            Kind::R => {
                if (e.len as usize) > SHORT_LEN {
                    insert_u32(
                        &mut b.big_len,
                        &mut b.big_code,
                        &mut b.big_cnt,
                        e.len,
                        c as u8,
                    );
                } else {
                    let l = e.lit as usize;
                    insert_u8(
                        &mut b.r_len[l],
                        &mut b.r_code[l],
                        &mut b.r_cnt[l],
                        e.len as u8,
                        c as u8,
                    );
                    b.r_lits |= 1u64 << l;
                    b.has_r = true;
                }
            }
            Kind::S | Kind::N | Kind::F => {
                let w = window_of(e.kind);
                let l = e.lit as usize;
                let len = e.len as usize;
                b.code[w][l][len] = c as u8;
                b.lits[w][len] |= 1u32 << l;
            }
        }
        c += 1;
    }

    let mut w = 0usize;
    while w < WINDOW_CNT {
        let mut len = 1usize;
        while len <= SHORT_LEN {
            if b.lits[w][len] != 0 {
                let idx = b.m_cnt[w];
                b.m_len[w][idx] = len as u8;
                b.m_cnt[w] = idx + 1;
                b.shifted[w][len] = (b.lits[w][len + 1] << 1) & b.lits[w][len];
                b.shifted0[w][len] = b.lits[w][len + 1] & b.lits[w][len] & 1;
            }
            len += 1;
        }
        b.has_window[w] = b.m_cnt[w] > 0;
        if b.has_window[w] {
            let reach = window_reach(w);
            if reach > b.history {
                b.history = reach;
            }
        }
        w += 1;
    }

    let mut l = 1usize;
    while l <= MAX_LIT {
        let mut j = 0usize;
        while j < b.r_cnt[l] {
            let mut i = 0usize;
            while i < b.r_cnt[l - 1] {
                if b.r_len[l - 1][i] == b.r_len[l][j] + 1 {
                    b.r_shifted[l] |= 1u64 << b.r_len[l][j];
                }
                i += 1;
            }
            j += 1;
        }
        l += 1;
    }
    b
}

static PARSE_BOOK_A: ParseBook = build_parse_book(&CODEBOOK_A);
static PARSE_BOOK_S: ParseBook = build_parse_book(&CODEBOOK_S);

// ============================================================================
// Reusable Heavy Encoder State (shared by fast greedy & optimal L6)
// ============================================================================

#[derive(Default)]
struct OptWindow {
    reach: usize,
    live: Liveset,
    carry: usize,
    carry_dis: u32,
    len: Vec<u8>,
    dis: Vec<u32>,
}

#[derive(Default)]
pub(crate) struct State {
    // Fast greedy state
    hash_tab: Vec<[usize; HASH_SLOTS]>,
    cmd: Vec<u8>,
    off: Vec<u8>,
    lit: Vec<u8>,
    // Optimal (L6) state
    sais: Sais,
    sa: Vec<i32>,
    rank: Vec<i32>,
    win: [OptWindow; WINDOW_CNT],
    cost: Vec<u32>,
    arr: Vec<u64>,
    rep_at: Vec<u32>,
    block_tokens: Vec<(u8, u32)>,
}

impl State {
    fn ensure_hash(&mut self) -> Result<&mut [[usize; HASH_SLOTS]], CompressionError> {
        if self.hash_tab.len() != HASH_SIZE {
            self.hash_tab = bytemuck::allocation::try_zeroed_vec(HASH_SIZE)
                .map_err(|_| CompressionError::AllocationFailed)?;
        } else {
            self.hash_tab.fill([0; HASH_SLOTS]);
        }
        Ok(&mut self.hash_tab)
    }
}

#[inline(always)]
fn put24(writer: &mut OutputWriter<'_>, val: usize) -> Result<(), CompressionError> {
    let b = (val as u32).to_le_bytes();
    writer.write_slice(&b[..3])
}

// ============================================================================
// Fast greedy Heavy encoder (~140 MB/s)
// ============================================================================

#[inline(always)]
fn load_u32_le(src: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(src[at..].first_chunk::<4>().copied().unwrap_or([0; 4]))
}

#[inline(always)]
fn hash4(val: u32) -> usize {
    const MUL: u32 = 0x9E37_79B1;
    (val.wrapping_mul(MUL) >> (32 - HASH_BITS)) as usize
}

#[inline(always)]
fn lit_tokens_cost(mut n: usize) -> usize {
    let big = n / 32768;
    n %= 32768;
    big + (n.count_ones() as usize)
}

#[inline(always)]
fn emit_lit_tokens(book: &EncodeBook, cmd: &mut Vec<u8>, mut n: usize) {
    while n >= 32768 {
        cmd.push(book.l_pow2[15]);
        n -= 32768;
    }
    for bit in (0..15).rev() {
        if n & (1 << bit) != 0 {
            cmd.push(book.l_pow2[bit]);
        }
    }
}

#[inline(always)]
fn extra_repeat_stats(mut rem: usize) -> (usize, usize) {
    let mut covered = 0usize;
    let mut tokens = 0usize;
    while rem >= 16 {
        let chunk = 1usize << (usize::BITS - 1 - rem.min(MAX_REPEAT_MATCH).leading_zeros());
        covered += chunk;
        rem -= chunk;
        tokens += 1;
    }
    (covered, tokens)
}

#[derive(Clone, Copy)]
struct FastCand {
    ob: usize,
    dis: usize,
    take_lit: usize,
    first_len: usize,
    total_len: usize,
    code: u8,
    score: isize,
}

#[inline(always)]
fn eval_match(
    book: &EncodeBook,
    kind_idx: usize,
    ob: usize,
    dis: usize,
    full_len: usize,
    pending: usize,
) -> Option<FastCand> {
    let base_lit_cost = lit_tokens_cost(pending);
    let cap_lit = pending.min(DEC_LITERAL_COPY);
    let cap_len = full_len.min(MAX_SMALL_LEN);
    let mut best: Option<FastCand> = None;

    for take_lit in 0..=cap_lit {
        let use_len = usize::from(book.best_len[kind_idx][take_lit][cap_len]);
        if use_len == 0 {
            continue;
        }
        let (extra_len, extra_toks) = if full_len > use_len {
            extra_repeat_stats(full_len - use_len)
        } else {
            (0, 0)
        };
        let total_len = use_len + extra_len;
        let rem_lit_cost = lit_tokens_cost(pending - take_lit);
        let token_cost = rem_lit_cost + 1 + ob + extra_toks;
        let gain = (total_len as isize) + (base_lit_cost as isize) - (token_cost as isize);
        if gain <= 0 {
            continue;
        }
        let score = (gain << 18) + (total_len as isize);
        if best.is_none_or(|b| score > b.score) {
            best = Some(FastCand {
                ob,
                dis,
                take_lit,
                first_len: use_len,
                total_len,
                code: book.code[kind_idx][take_lit][use_len],
                score,
            });
        }
    }
    best
}

pub(crate) fn encode_fast(
    state: &mut State,
    input: &[u8],
    output: &mut [u8],
    stop: &impl Stop,
) -> Result<usize, CompressionError> {
    stop.check()?;
    let use_small = input.len() <= CODEBOOK_S_LIM;
    let tag = if use_small { HEAVY_TAG_S } else { HEAVY_TAG_A };
    let mut writer = OutputWriter::new(output);
    let header = (u64::from(tag) << 56) | (input.len() as u64);
    writer.write_slice(&header.to_le_bytes())?;
    if input.len() <= HEAVY_SMALL_LIM {
        writer.write_slice(input)?;
        return Ok(writer.pos);
    }

    let book = if use_small { &ENC_BOOK_S } else { &ENC_BOOK_A };
    let max_search_dis = if book.has_f { FAR_WINDOW } else { MAX_DIS_S };
    let _ = state.ensure_hash()?;
    let State {
        hash_tab,
        cmd,
        off,
        lit,
        ..
    } = state;

    let global_token_lim = input.len() - HEAVY_LITERAL_SUFFIX;
    let mut repeat_dis: Option<usize> = None;
    let mut hpos = 0usize;
    let mut block_start = 0usize;

    while block_start < input.len() {
        stop.check()?;
        let block_end = (block_start + BLOCK_SIZE).min(input.len());
        let token_lim = block_end.min(global_token_lim);

        cmd.clear();
        off.clear();
        lit.clear();

        let mut block_repeat = repeat_dis;
        let mut lit_start = block_start;
        let mut pos = block_start;
        let mut next_check = block_start;

        while pos + 3 <= token_lim {
            if pos >= next_check {
                stop.check()?;
                next_check = pos + 4096;
            }
            while hpos + MIN_DIS <= pos {
                if hpos + 4 <= input.len() {
                    let b = hash4(load_u32_le(input, hpos));
                    let slot = &mut hash_tab[b];
                    slot.rotate_right(1);
                    slot[0] = hpos + 1;
                }
                hpos += 1;
            }

            let avail = (token_lim - pos).min(MAX_REPEAT_MATCH);
            let pending = pos - lit_start;
            let mut best: Option<FastCand> = None;

            if let Some(rdis) = block_repeat
                && rdis <= pos
            {
                let rlen = lcp_long_scalar(&input[pos - rdis..], &input[pos..], avail);
                if rlen >= 1 {
                    if pending == 0 && rlen >= 16 {
                        let chunk = 1usize
                            << (usize::BITS - 1 - rlen.min(MAX_REPEAT_MATCH).leading_zeros());
                        let code = book.r_pow2[(chunk.trailing_zeros() - 4) as usize];
                        let (extra_len, extra_toks) = extra_repeat_stats(rlen - chunk);
                        let total_len = chunk + extra_len;
                        let gain = (total_len as isize) - ((1 + extra_toks) as isize);
                        if gain > 0 {
                            best = Some(FastCand {
                                ob: 0,
                                dis: rdis,
                                take_lit: 0,
                                first_len: chunk,
                                total_len,
                                code,
                                score: (gain << 18) + (total_len as isize),
                            });
                        }
                    }
                    if let Some(cand) = eval_match(book, MK_R, 0, rdis, rlen, pending)
                        && best.is_none_or(|b| cand.score > b.score)
                    {
                        best = Some(cand);
                    }
                }
            }

            if pos >= MIN_DIS && avail >= 4 && pos + 4 <= input.len() {
                let val4 = load_u32_le(input, pos);
                let row = hash_tab[hash4(val4)];
                for entry in row {
                    if entry == 0 {
                        break;
                    }
                    let src = entry - 1;
                    let dis = pos.saturating_sub(src);
                    if dis < MIN_DIS || dis > max_search_dis || Some(dis) == block_repeat {
                        continue;
                    }
                    if load_u32_le(input, src) != val4 {
                        continue;
                    }
                    let mlen = lcp_long_scalar(&input[src..], &input[pos..], avail);
                    let (kind_idx, ob) = if dis <= MAX_DIS_S_KIND {
                        (MK_S, 1)
                    } else if dis <= MAX_DIS_S {
                        (MK_N, 2)
                    } else {
                        (MK_F, 3)
                    };
                    if let Some(cand) = eval_match(book, kind_idx, ob, dis, mlen, pending)
                        && best.is_none_or(|b| cand.score > b.score)
                    {
                        best = Some(cand);
                    }
                }
            }

            let Some(cand) = best else {
                pos += 1;
                continue;
            };

            emit_lit_tokens(book, cmd, pending - cand.take_lit);
            lit.extend_from_slice(&input[lit_start..pos]);
            cmd.push(cand.code);
            if cand.ob > 0 {
                let v = (cand.dis - MIN_DIS) as u32;
                let vbytes = v.to_le_bytes();
                off.extend_from_slice(&vbytes[..cand.ob]);
                block_repeat = Some(cand.dis);
            }

            let mut rem = cand.total_len - cand.first_len;
            while rem >= 16 {
                let chunk = 1usize << (usize::BITS - 1 - rem.min(MAX_REPEAT_MATCH).leading_zeros());
                cmd.push(book.r_pow2[(chunk.trailing_zeros() - 4) as usize]);
                rem -= chunk;
            }

            pos += cand.total_len;
            lit_start = pos;
        }

        lit.extend_from_slice(&input[lit_start..block_end]);

        let block_len = block_end - block_start;
        if cmd.len() + off.len() + lit.len() <= block_len {
            put24(&mut writer, cmd.len())?;
            put24(&mut writer, off.len())?;
            put24(&mut writer, lit.len())?;
            writer.write_slice(cmd)?;
            writer.write_slice(off)?;
            writer.write_slice(lit)?;
            repeat_dis = block_repeat;
        } else {
            put24(&mut writer, 0)?;
            put24(&mut writer, 0)?;
            put24(&mut writer, block_len)?;
            writer.write_slice(&input[block_start..block_end])?;
        }

        block_start = block_end;
    }

    Ok(writer.pos)
}

// ============================================================================
// Optimal Heavy (Level 6): SAIS + 3-window Liveset + shift-dominance DP
// ============================================================================

#[inline(always)]
const fn pack_arrival(from: usize, code: u8, dis: u32) -> u64 {
    (from as u64) | ((code as u64) << 24) | ((dis as u64) << 32)
}

#[inline(always)]
const fn arr_from(bits: u64) -> usize {
    (bits & 0xFF_FFFF) as usize
}

#[inline(always)]
const fn arr_code(bits: u64) -> u8 {
    ((bits >> 24) & 0xFF) as u8
}

#[inline(always)]
const fn arr_dis(bits: u64) -> u32 {
    (bits >> 32) as u32
}

macro_rules! heavy_optimal_body {
    (
        $state:expr,
        $src:expr,
        $writer:expr,
        $tables:expr,
        $book:expr,
        $stop:expr,
        $lcp_long:path,
        $mismatch48:path,
        $word64:path
    ) => {{
        let src_size = $src.len();
        let match_end_limit = src_size - HEAVY_LITERAL_SUFFIX;

        for w in 0..WINDOW_CNT {
            $state.win[w].reach = window_reach(w);
        }

        let mut rep = 0u32;
        let mut memo_p: usize;
        let mut memo_dis = 0u32;
        let mut memo_len = 0u32;
        let mut memo_cap = 0u32;

        let mut ss = 0usize;
        while ss < src_size {
            $stop.check()?;
            let se = (ss + SEGMENT_SIZE).min(src_size);
            let seg0 = ss.saturating_sub($book.history);
            let m = se - seg0;
            $state.sa.resize(m, 0);
            $state.rank.resize(m, 0);
            $state.sais.build_with_rank(
                &$src[seg0..se],
                &mut $state.sa,
                &mut $state.rank,
                $stop,
            )?;

            for k in 0..WINDOW_CNT {
                if $book.has_window[k] {
                    let reach = $state.win[k].reach;
                    let lo = (ss as isize - reach as isize - seg0 as isize).max(0) as i32;
                    let hi = (ss as isize - MIN_DIS as isize - seg0 as isize) as i32;
                    liveset_build_with!($state.win[k].live, &$state.sa[..m], lo, hi, $word64);
                    $state.win[k].carry = 0;
                }
            }

            let mut bs = ss;
            while bs < se {
                $stop.check()?;
                let be = (bs + BLOCK_SIZE).min(se);
                let blen = be - bs;
                let hard = be.min(match_end_limit);
                let lim = hard.saturating_sub(bs);

                for k in 0..WINDOW_CNT {
                    $state.win[k].len.clear();
                    $state.win[k].len.resize(blen, 0);
                    $state.win[k].dis.clear();
                    $state.win[k].dis.resize(blen, 0);
                }

                for p in bs..be {
                    if ((p - bs) & 4095) == 0 {
                        $stop.check()?;
                    }
                    if p > ss {
                        for k in 0..WINDOW_CNT {
                            if $book.has_window[k] {
                                let w = &mut $state.win[k];
                                if p >= seg0 + MIN_DIS {
                                    w.live.set($state.rank[p - MIN_DIS - seg0] as usize);
                                }
                                if p > seg0 + w.reach {
                                    w.live.clear($state.rank[p - w.reach - 1 - seg0] as usize);
                                }
                            }
                        }
                    }

                    if p >= hard {
                        continue;
                    }
                    let limit = SHORT_LEN.min(hard - p);
                    let r = $state.rank[p - seg0] as usize;

                    let mut search = [false; WINDOW_CNT];
                    let mut q = [None::<usize>; 2 * WINDOW_CNT];
                    for k in 0..WINDOW_CNT {
                        let need = limit.max(REUSE_MIN);
                        search[k] = $book.has_window[k] && $state.win[k].carry < need;
                        if search[k] {
                            q[2 * k] = $state.win[k].live.prev(r);
                            q[2 * k + 1] = $state.win[k].live.next(r);
                        }
                    }

                    let mut pos = [0usize; 2 * WINDOW_CNT];
                    for j in 0..(2 * WINDOW_CNT) {
                        if let Some(qj) = q[j] {
                            pos[j] = seg0 + ($state.sa[qj] as usize);
                        }
                    }

                    let mut len = [0usize; 2 * WINDOW_CNT];
                    let cap = (match_end_limit - p).min(CARRY_MAX);
                    for j in 0..(2 * WINDOW_CNT) {
                        if q[j].is_none() {
                            continue;
                        }
                        let mut dup = None;
                        for t in 0..j {
                            if q[t].is_some() && pos[t] == pos[j] {
                                dup = Some(t);
                                break;
                            }
                        }
                        len[j] = if let Some(t) = dup {
                            len[t]
                        } else {
                            $lcp_long(&$src[p..], &$src[pos[j]..], cap)
                        };
                    }

                    let i = p - bs;
                    for k in 0..WINDOW_CNT {
                        let w = &mut $state.win[k];
                        if search[k] {
                            w.carry = 0;
                            w.carry_dis = 0;
                            for j in (2 * k)..(2 * k + 2) {
                                if len[j] == 0 {
                                    continue;
                                }
                                let d = (p - pos[j]) as u32;
                                if len[j] > w.carry || (len[j] == w.carry && d < w.carry_dis) {
                                    w.carry = len[j];
                                    w.carry_dis = d;
                                }
                            }
                        }
                        if w.carry >= 2 {
                            w.len[i] = w.carry.min(limit) as u8;
                            w.dis[i] = w.carry_dis;
                        }
                        if w.carry > 0 {
                            w.carry -= 1;
                        }
                    }
                }

                // Exact shortest-path DP over block positions [0..=lim]
                $state.cost.clear();
                $state.cost.resize(lim + 1, COST_INF);
                $state.arr.resize(lim + 1, 0);
                $state.rep_at.resize(lim + 1, 0);
                $state.cost[0] = 0;
                $state.arr[0] = pack_arrival(0, 0, 0);
                memo_p = usize::MAX;

                let cost = &mut $state.cost;
                let arr = &mut $state.arr;
                let rep_at = &mut $state.rep_at;
                let win = &$state.win;

                macro_rules! relax {
                    ($x:expr, $c:expr, $a:expr) => {{
                        let x: usize = $x;
                        let c: u32 = $c;
                        if c <= cost[x] {
                            cost[x] = c;
                            arr[x] = $a;
                        }
                    }};
                }

                for p in 0..lim {
                    if (p & 8191) == 0 {
                        $stop.check()?;
                    }
                    let room = lim - p;
                    let cp = cost[p];

                    let r = if p > 0 {
                        let d = arr_dis(arr[p]);
                        if d != 0 { d } else { rep_at[arr_from(arr[p])] }
                    } else {
                        rep
                    };
                    rep_at[p] = r;

                    let mut pre = [0u32; MAX_LIT + 1];
                    let mut pre_lit = [0usize; MAX_LIT + 1];
                    let mut gathered = false;

                    for w in (0..WINDOW_CNT).rev() {
                        if !$book.has_window[w] {
                            continue;
                        }
                        let ml = usize::from(win[w].len[p]).min(room);
                        if ml < usize::from($book.m_len[w][0]) {
                            continue;
                        }

                        if !gathered {
                            for l in 0..=MAX_LIT {
                                let c = if l <= p {
                                    cost[p - l].wrapping_add((l as u32) * UNIT)
                                } else {
                                    COST_INF
                                };
                                if l == 0 || c < pre[l - 1] {
                                    pre[l] = c;
                                    pre_lit[l] = l;
                                } else {
                                    pre[l] = pre[l - 1];
                                    pre_lit[l] = pre_lit[l - 1];
                                }
                            }
                            gathered = true;
                        }

                        let d = win[w].dis[p];
                        let mut same = 0u32;
                        for v in (w + 1)..WINDOW_CNT {
                            if $book.has_window[v]
                                && win[v].dis[p] == d
                                && win[v].len[p] == win[w].len[p]
                            {
                                same |= 1u32 << v;
                            }
                        }

                        let extra = UNIT
                            + TOKEN_COST
                            + (offset_bytes(WINDOW_KINDS[w]) as u32) * UNIT
                            + if (d as usize) < NEAR_DIS {
                                NEAR_COST
                            } else {
                                0
                            };

                        let prev_len = if p > 0 && win[w].dis[p - 1] == d {
                            usize::from(win[w].len[p - 1]).min(room + 1)
                        } else {
                            0
                        };
                        let prev_cheaper = p > 0 && cost[p - 1] <= cp;

                        for j in 0..$book.m_cnt[w] {
                            let len = usize::from($book.m_len[w][j]);
                            if len > ml {
                                break;
                            }
                            let mut mask = $book.lits[w][len];
                            for v in (w + 1)..WINDOW_CNT {
                                if ((same >> v) & 1) != 0 {
                                    mask &= !$book.lits[v][len];
                                }
                            }
                            if len < prev_len {
                                mask &= !($book.shifted[w][len]
                                    | if prev_cheaper {
                                        $book.shifted0[w][len]
                                    } else {
                                        0
                                    });
                            }
                            if mask == 0 {
                                continue;
                            }

                            let a = (!mask).trailing_zeros() as usize;
                            let mut best = if a > 0 { pre[a - 1] } else { COST_INF };
                            let mut best_lit = if a > 0 { pre_lit[a - 1] } else { 0 };
                            let mut s = if a < 32 { (mask >> a) << a } else { 0 };
                            while s != 0 {
                                let l = s.trailing_zeros() as usize;
                                s &= s - 1;
                                let c = if l <= p {
                                    cost[p - l].wrapping_add((l as u32) * UNIT)
                                } else {
                                    COST_INF
                                };
                                if c < best {
                                    best = c;
                                    best_lit = l;
                                }
                            }
                            if best < COST_INF {
                                relax!(
                                    p + len,
                                    best + extra,
                                    pack_arrival(p - best_lit, $book.code[w][best_lit][len], d)
                                );
                            }
                        }
                    }

                    let base = cp.wrapping_add(UNIT + TOKEN_COST);

                    for j in 0..$book.l_cnt {
                        let ll = $book.l_lit[j] as usize;
                        if ll > room {
                            break;
                        }
                        relax!(
                            p + ll,
                            base + (ll as u32) * UNIT,
                            pack_arrival(p, $book.l_code[j], 0)
                        );
                    }

                    if r == 0 || !$book.has_r {
                        continue;
                    }
                    let ru = r as usize;
                    let ap = bs + p;
                    let miss: u64 = if ap + 48 <= src_size
                        && let (Some(ca), Some(cb)) = (
                            $src.get(ap..).and_then(|s| s.first_chunk::<48>()),
                            $src.get(ap - ru..).and_then(|s| s.first_chunk::<48>()),
                        ) {
                        $mismatch48(ca, cb)
                    } else {
                        let mut mm = 0u64;
                        for t in 0..48usize {
                            if ap + t >= src_size || $src[ap + t] != $src[ap + t - ru] {
                                mm |= 1u64 << t;
                            }
                        }
                        mm
                    };

                    let rep_base = base + if ru < NEAR_DIS { NEAR_COST } else { 0 };
                    let room_lits = if room > MAX_LIT {
                        u64::MAX
                    } else {
                        (1u64 << room) - 1
                    };
                    let mut cand = !miss & $book.r_lits & room_lits;
                    while cand != 0 {
                        let l = cand.trailing_zeros() as usize;
                        cand &= cand - 1;
                        let shifted_m = miss >> l;
                        let run = if shifted_m != 0 {
                            shifted_m.trailing_zeros() as usize
                        } else {
                            48 - l
                        };
                        let ml = run.min(room - l);
                        let c = rep_base + (l as u32) * UNIT;
                        let dom = if l > 0 && ((miss >> (l - 1)) & 1) == 0 {
                            $book.r_shifted[l]
                        } else {
                            0
                        };
                        for j in 0..$book.r_cnt[l] {
                            let rl = usize::from($book.r_len[l][j]);
                            if rl > ml {
                                break;
                            }
                            if ((dom >> rl) & 1) == 0 {
                                relax!(p + l + rl, c, pack_arrival(p, $book.r_code[l][j], r));
                            }
                        }
                    }

                    if $book.big_cnt > 0
                        && (miss & ((1u64 << 48) - 1)) == 0
                        && room >= ($book.big_len[0] as usize)
                    {
                        let cap = room.min($book.big_len[$book.big_cnt - 1] as usize) as u32;
                        let known = if memo_p.wrapping_add(1) == ap && memo_dis == r && memo_len > 0
                        {
                            (memo_len - 1).min(cap)
                        } else {
                            0
                        };
                        let mut ml = known;
                        if known == 0 || memo_len >= memo_cap {
                            let ku = known as usize;
                            ml += $lcp_long(
                                &$src[ap + ku..],
                                &$src[ap + ku - ru..],
                                (cap - known) as usize,
                            ) as u32;
                        }
                        memo_p = ap;
                        memo_dis = r;
                        memo_len = ml;
                        memo_cap = cap;

                        for j in 0..$book.big_cnt {
                            let bl = $book.big_len[j];
                            if bl > ml {
                                break;
                            }
                            relax!(
                                p + bl as usize,
                                rep_base,
                                pack_arrival(p, $book.big_code[j], r)
                            );
                        }
                    }
                }

                // Choose best commit point in [0..=lim]
                let mut commit = 0usize;
                let mut best_total = u64::MAX;
                for x in 0..=lim {
                    let cx = $state.cost[x];
                    if cx < COST_INF {
                        let tot = u64::from(cx) + ((blen - x) as u64) * u64::from(UNIT);
                        if tot < best_total {
                            best_total = tot;
                            commit = x;
                        }
                    }
                }

                $state.block_tokens.clear();
                let mut off_cnt = 0usize;
                let mut x = commit;
                while x > 0 {
                    let bits = $state.arr[x];
                    let code = arr_code(bits);
                    let dis = arr_dis(bits);
                    $state.block_tokens.push((code, dis));
                    off_cnt += usize::from($tables.nb[usize::from(code)] & !BIG_FLAG);
                    x = arr_from(bits);
                }
                let tok_cnt = $state.block_tokens.len();
                let mut lit_cnt = blen;
                for &(code, _) in &$state.block_tokens {
                    lit_cnt -= $tables.full_len[usize::from(code)] as usize;
                }

                if tok_cnt + off_cnt + lit_cnt > blen {
                    // Raw fallback block; repeat distance stays unchanged.
                    put24($writer, 0)?;
                    put24($writer, 0)?;
                    put24($writer, blen)?;
                    $writer.write_slice(&$src[bs..be])?;
                } else {
                    $state.cmd.clear();
                    $state.off.clear();
                    $state.lit.clear();
                    let mut pos = bs;
                    for &(code, dis) in $state.block_tokens.iter().rev() {
                        let lit_n = $tables.full_lit[usize::from(code)] as usize;
                        let len_n = $tables.full_len[usize::from(code)] as usize;
                        let ob = usize::from($tables.nb[usize::from(code)] & !BIG_FLAG);
                        $state.cmd.push(code);
                        $state.lit.extend_from_slice(&$src[pos..pos + lit_n]);
                        if ob > 0 {
                            let v = (dis as usize - MIN_DIS) as u32;
                            let vb = v.to_le_bytes();
                            $state.off.extend_from_slice(&vb[..ob]);
                            rep = dis;
                        }
                        pos += lit_n + len_n;
                    }
                    $state.lit.extend_from_slice(&$src[pos..be]);

                    put24($writer, $state.cmd.len())?;
                    put24($writer, $state.off.len())?;
                    put24($writer, $state.lit.len())?;
                    $writer.write_slice(&$state.cmd)?;
                    $writer.write_slice(&$state.off)?;
                    $writer.write_slice(&$state.lit)?;
                }

                bs = be;
            }
            ss = se;
        }
        Ok(())
    }};
}

// Note: HeavyOptimal is dominated by scalar shift-dominance DP; compiling the
// entire DP body under `+avx512f` regresses throughput on Zen 4 vs `v3` (AVX2)
// due to extra LLVM if-conversion/auto-vectorization overhead. Dispatching to
// `v3` keeps both AVX-512 and AVX2 builds at peak HeavyOptimal speed.
#[cfg(feature = "simd")]
#[attune(wrap, inline(never))]
fn heavy_opt_v3(
    _t: X64V3Token,
    state: &mut State,
    src: &[u8],
    writer: &mut OutputWriter<'_>,
    tables: &DecodeTables,
    book: &ParseBook,
    stop: &impl Stop,
) -> Result<(), CompressionError> {
    heavy_optimal_body!(
        state,
        src,
        writer,
        tables,
        book,
        stop,
        lcp_long_v3,
        mismatch48_v3,
        liveset_word64_v3
    )
}

#[cfg(feature = "simd")]
#[attune(wrap, inline(never))]
fn heavy_opt_neon(
    _t: NeonToken,
    state: &mut State,
    src: &[u8],
    writer: &mut OutputWriter<'_>,
    tables: &DecodeTables,
    book: &ParseBook,
    stop: &impl Stop,
) -> Result<(), CompressionError> {
    heavy_optimal_body!(
        state,
        src,
        writer,
        tables,
        book,
        stop,
        lcp_long_neon,
        mismatch48_neon,
        liveset_word64_neon
    )
}

#[inline(never)]
fn heavy_opt_scalar(
    state: &mut State,
    src: &[u8],
    writer: &mut OutputWriter<'_>,
    tables: &DecodeTables,
    book: &ParseBook,
    stop: &impl Stop,
) -> Result<(), CompressionError> {
    heavy_optimal_body!(
        state,
        src,
        writer,
        tables,
        book,
        stop,
        lcp_long_scalar,
        mismatch48_scalar,
        liveset_word64_scalar
    )
}

pub(crate) fn encode_optimal(
    state: &mut State,
    input: &[u8],
    output: &mut [u8],
    stop: &impl Stop,
) -> Result<usize, CompressionError> {
    stop.check()?;
    let use_small = input.len() <= CODEBOOK_S_LIM;
    let tag = if use_small { HEAVY_TAG_S } else { HEAVY_TAG_A };
    let mut writer = OutputWriter::new(output);
    let header = (u64::from(tag) << 56) | (input.len() as u64);
    writer.write_slice(&header.to_le_bytes())?;
    if input.len() <= HEAVY_SMALL_LIM {
        writer.write_slice(input)?;
        return Ok(writer.pos);
    }

    let (tables, book) = if use_small {
        (&TABLES_S, &PARSE_BOOK_S)
    } else {
        (&TABLES_A, &PARSE_BOOK_A)
    };

    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "simd"))]
    if let Some(t) = X64V3Token::summon() {
        heavy_opt_v3(t, state, input, &mut writer, tables, book, stop)?;
    } else {
        heavy_opt_scalar(state, input, &mut writer, tables, book, stop)?;
    }
    #[cfg(all(target_arch = "aarch64", feature = "simd"))]
    if let Some(t) = NeonToken::summon() {
        heavy_opt_neon(t, state, input, &mut writer, tables, book, stop)?;
    } else {
        heavy_opt_scalar(state, input, &mut writer, tables, book, stop)?;
    }
    #[cfg(not(all(
        any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            target_arch = "aarch64"
        ),
        feature = "simd"
    )))]
    {
        heavy_opt_scalar(state, input, &mut writer, tables, book, stop)?;
    }

    Ok(writer.pos)
}
