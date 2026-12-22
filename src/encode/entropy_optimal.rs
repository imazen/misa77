//! Pure-Rust misa77 Entropy (`0x02`) Optimal (Level 13) encoder (`entropy_optimal_cimpl`):
//! - 8-way interleaved 4-byte hash binary-tree match finder (`TreeFinder`) with
//!   2-byte/3-byte direct tables, side-walk, replacement ring, and carry past 128 bytes
//! - Per-cell DELTA `StrideProposer` evaluating strides `[1, 2, 3, 4, 6, 8, 12, 16, 24, 32]`
//! - Dual-form (plain vs DELTA) 1-path first parse -> 3-path second parse using
//!   16-lane AVX-512 (`relax_opt_v4`) / 8-lane AVX2 (`relax_opt_v3`) / scalar DP
//!
//! Algorithm derived from upstream misa77 v0.9.0 (`8d437fe4`),
//! `src/compressor_zoo/entropy_optimal_cimpl.h`.
//! Copyright (c) 2026 Shreyas Ghildiyal. See `LICENSE-MIT`.

use alloc::boxed::Box;
use alloc::vec::Vec;
#[cfg(feature = "simd")]
use archmage::prelude::*;
use enough::Stop;

use crate::encode::OutputWriter;
use crate::encode::block_coder::{
    INITIAL_DIS, MAX_LIT, MIN_DIS, MIN_NEW_TOK_MATCH_LEN, PriceTable, RUN_TAB, Streams, TK_LIT,
    TK_REP, Token, class_of, histogram, kind_of, min_len,
};
#[cfg(all(target_arch = "aarch64", feature = "simd"))]
use crate::encode::simd_ops::lcp_long_neon;
use crate::encode::simd_ops::{lcp_long_scalar, log2_f64, relax_opt_scalar};
#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "simd"))]
use crate::encode::simd_ops::{lcp_long_v3, relax_opt_v3};
#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
use crate::encode::simd_ops::{lcp_long_v4, relax_opt_v4};
use crate::error::CompressionError;
use crate::header::{BLOCK, CELL, ENTROPY_TAG, PREFIX, SMALL, SUFFIX};

const NIL: u32 = u32::MAX;

#[derive(Clone, Copy, Default)]
struct Match {
    len: u32,
    dis: u32,
}

#[derive(Default)]
struct MatchLists {
    first: Vec<u32>,
    all: Vec<Match>,
}

impl MatchLists {
    fn clear(&mut self) {
        self.first.clear();
        self.all.clear();
    }
}

#[inline(always)]
fn load_u16(s: &[u8], at: usize) -> u16 {
    if let Some(c) = s.get(at..).and_then(|sl| sl.first_chunk::<2>()) {
        u16::from_le_bytes(*c)
    } else {
        0
    }
}

#[inline(always)]
fn load_u32(s: &[u8], at: usize) -> u32 {
    if let Some(c) = s.get(at..).and_then(|sl| sl.first_chunk::<4>()) {
        u32::from_le_bytes(*c)
    } else {
        0
    }
}

#[inline(always)]
fn load_u64(s: &[u8], at: usize) -> u64 {
    if let Some(c) = s.get(at..).and_then(|sl| sl.first_chunk::<8>()) {
        u64::from_le_bytes(*c)
    } else {
        0
    }
}

#[inline(always)]
fn lcp_fast(s: &[u8], a: usize, b: usize, max: usize) -> usize {
    let mut i = 0usize;
    while i + 8 <= max {
        let diff = load_u64(s, a + i) ^ load_u64(s, b + i);
        if diff != 0 {
            return i + (diff.trailing_zeros() as usize >> 3);
        }
        i += 8;
    }
    while i < max && s[a + i] == s[b + i] {
        i += 1;
    }
    i
}

// ============================================================================
// Binary Tree Match Finder (safe Rust, 8-way interleaved descents)
// ============================================================================

const TF_CMP_MAX: usize = 128;
const TF_DEPTH: u32 = 32;
const TF_MIN_HASH_BITS: u32 = 14;
const TF_MAX_HASH_BITS: u32 = 20;
const TF_HASH_MUL: u32 = 0x9E37_79B1;
const TF_SIDE_WALK: u32 = 8;
const TF_MAX_LIVE: usize = 8;
const TF_RING: usize = 64;
const TF_WINDOW: u32 = (1u32 << 23) - 2 - (TF_RING as u32);
const TF_MAX_MATCHES: usize = TF_CMP_MAX;
const TF_REPLACED_RING: usize = 256;
const TF_HEAD3_BITS: u32 = 18;

#[derive(Clone, Copy, Default)]
struct Descent {
    pos: u32,
    node: u32,
    steps_left: u32,
    match_cnt: usize,
    best: usize,
    lim: usize,
    report: bool,
    len: [usize; 2],
    /// Indices directly into `TreeFinder::child` (safe replacement for raw `uint32_t*`).
    hang: [usize; 2],
    out_base: usize,
}

#[derive(Clone, Copy, Default)]
struct RingResult {
    match_cnt: usize,
    done: bool,
}

struct TreeFinder {
    n: usize,
    max_dis_here: u32,
    root: Vec<u32>,
    hash_bits: u32,
    child: Vec<u32>,
    wrap: bool,
    wrap_mask: usize,
    head2: Vec<u32>,
    head3: Vec<u32>,
    head2_next: usize,
    head3_next: usize,
    next_insert: usize,
    carried_len: usize,
    carried_dis: u32,
    replaced: [u32; TF_REPLACED_RING],
    live: [Descent; TF_MAX_LIVE],
    live_hash: [u32; TF_MAX_LIVE],
    found: [RingResult; TF_RING],
    found_matches: Vec<Match>,
}

impl Default for TreeFinder {
    fn default() -> Self {
        Self {
            n: 0,
            max_dis_here: 0,
            root: Vec::new(),
            hash_bits: 0,
            child: Vec::new(),
            wrap: false,
            wrap_mask: 0,
            head2: Vec::new(),
            head3: Vec::new(),
            head2_next: 0,
            head3_next: 0,
            next_insert: 0,
            carried_len: 0,
            carried_dis: 0,
            replaced: [NIL; TF_REPLACED_RING],
            live: [Descent::default(); TF_MAX_LIVE],
            live_hash: [NIL; TF_MAX_LIVE],
            found: [RingResult::default(); TF_RING],
            found_matches: Vec::new(),
        }
    }
}

impl TreeFinder {
    #[inline(always)]
    fn slot_of(&self, p: u32) -> usize {
        if self.wrap {
            (p as usize) & self.wrap_mask
        } else {
            p as usize
        }
    }

    #[inline(always)]
    fn hash4(&self, s: &[u8], p: usize) -> u32 {
        load_u32(s, p).wrapping_mul(TF_HASH_MUL) >> (32 - self.hash_bits)
    }

    #[inline(always)]
    fn hash3(v: u32) -> usize {
        ((v & 0x00FF_FFFF).wrapping_mul(TF_HASH_MUL) >> (32 - TF_HEAD3_BITS)) as usize
    }

    fn init(&mut self, size: usize) {
        self.n = size;
        self.max_dis_here = TF_WINDOW.min(size as u32);
        let mut lg = 0u32;
        while (1usize << lg) < size {
            lg += 1;
        }
        self.hash_bits = (lg + 1).clamp(TF_MIN_HASH_BITS, TF_MAX_HASH_BITS);
        self.root.clear();
        self.root.resize(1usize << self.hash_bits, NIL);
        self.head2.clear();
        self.head2.resize(1usize << 16, NIL);
        self.head3.clear();
        self.head3.resize(1usize << TF_HEAD3_BITS, NIL);

        self.wrap = (self.max_dis_here as usize) + 1 < size;
        if self.wrap {
            let mut nodes = 1usize;
            while nodes < (self.max_dis_here as usize) + 2 + TF_RING {
                nodes <<= 1;
            }
            self.wrap_mask = nodes - 1;
            self.child.resize(nodes * 2, NIL);
        } else {
            self.child.resize(size * 2 + 2, NIL);
        }

        self.next_insert = 0;
        self.head2_next = 0;
        self.head3_next = 0;
        self.carried_len = 0;
        self.carried_dis = 0;
        self.found_matches
            .resize(TF_RING * TF_MAX_MATCHES, Match::default());
        self.live_hash.fill(NIL);
    }

    #[inline(always)]
    fn compare(s: &[u8], p: usize, node: usize, known: usize, lim: usize) -> usize {
        if known + 8 <= lim {
            let diff = load_u64(s, node + known) ^ load_u64(s, p + known);
            if diff != 0 {
                return known + (diff.trailing_zeros() as usize >> 3);
            }
            return known + 8 + lcp_fast(s, node + known + 8, p + known + 8, lim - known - 8);
        }
        known + lcp_fast(s, node + known, p + known, lim - known)
    }

    #[inline(always)]
    fn start(&mut self, s: &[u8], slot_idx: usize, p: usize, h: u32, report: bool) -> bool {
        let out_base = (p % TF_RING) * TF_MAX_MATCHES;
        let mut d = Descent {
            pos: p as u32,
            node: NIL,
            steps_left: TF_DEPTH,
            match_cnt: 0,
            best: 2,
            lim: 0,
            report,
            len: [0, 0],
            hang: [0, 0],
            out_base,
        };
        self.replaced[p % TF_REPLACED_RING] = NIL;
        if self.n - p < 4 {
            self.live[slot_idx] = d;
            return true;
        }
        let lim = TF_CMP_MAX.min(self.n - p);
        d.lim = lim;

        if report {
            while self.head2_next + MIN_DIS <= p {
                let idx = usize::from(load_u16(s, self.head2_next));
                self.head2[idx] = self.head2_next as u32;
                self.head2_next += 1;
            }
            let c2 = self.head2[usize::from(load_u16(s, p))];
            if c2 != NIL && (p as u32) - c2 <= self.max_dis_here {
                let len = lcp_fast(s, p, c2 as usize, lim);
                self.found_matches[out_base + d.match_cnt] = Match {
                    len: len as u32,
                    dis: (p as u32) - c2,
                };
                d.match_cnt += 1;
                if len > d.best {
                    d.best = len;
                }
            }

            while self.head3_next + MIN_DIS <= p {
                let idx = Self::hash3(load_u32(s, self.head3_next));
                self.head3[idx] = self.head3_next as u32;
                self.head3_next += 1;
            }
            let c3 = self.head3[Self::hash3(load_u32(s, p))];
            if c3 != NIL && (p as u32) - c3 <= self.max_dis_here {
                let len = lcp_fast(s, p, c3 as usize, lim);
                if len > d.best {
                    self.found_matches[out_base + d.match_cnt] = Match {
                        len: len as u32,
                        dis: (p as u32) - c3,
                    };
                    d.match_cnt += 1;
                    d.best = len;
                }
            }
        }

        d.node = self.root[h as usize];
        self.root[h as usize] = p as u32;
        let sl = self.slot_of(p as u32) * 2;
        d.hang[0] = sl + 1;
        d.hang[1] = sl;
        self.live[slot_idx] = d;
        false
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn add_match(
        &mut self,
        s: &[u8],
        d: &mut Descent,
        node: u32,
        pair_l: u32,
        pair_r: u32,
        len: usize,
        known: usize,
    ) {
        let p = d.pos;
        let lim = d.lim;
        if (p - node) as usize >= MIN_DIS {
            self.found_matches[d.out_base + d.match_cnt] = Match {
                len: len as u32,
                dis: p - node,
            };
            d.match_cnt += 1;
            d.best = len;
            return;
        }
        if len == lim {
            return;
        }
        let before = s[(node as usize) + len] < s[(p as usize) + len];
        let mut y = if before { pair_l } else { pair_r };
        let child_side = usize::from(before);
        let mut steps = TF_SIDE_WALK;
        while y != NIL && p - y <= self.max_dis_here && steps != 0 {
            steps -= 1;
            let l = known + lcp_fast(s, (y as usize) + known, (p as usize) + known, lim - known);
            if l > d.best && ((p - y) as usize) >= MIN_DIS && l <= len {
                self.found_matches[d.out_base + d.match_cnt] = Match {
                    len: l as u32,
                    dis: p - y,
                };
                d.match_cnt += 1;
                d.best = l;
            }
            y = self.child[self.slot_of(y) * 2 + child_side];
        }
    }

    #[inline(always)]
    fn replace(&mut self, d: &mut Descent, node: u32, pair_l: u32, pair_r: u32) {
        let p = d.pos;
        let lim = d.lim;
        self.child[d.hang[1]] = pair_l;
        self.child[d.hang[0]] = pair_r;
        self.replaced[(p as usize) % TF_REPLACED_RING] = node;
        if d.report && ((p - node) as usize) < MIN_DIS && lim > d.best {
            let mut older = node;
            while older != NIL && ((p - older) as usize) < MIN_DIS {
                older = self.replaced[(older as usize) % TF_REPLACED_RING];
            }
            if older != NIL && p - older <= self.max_dis_here {
                self.found_matches[d.out_base + d.match_cnt] = Match {
                    len: lim as u32,
                    dis: p - older,
                };
                d.match_cnt += 1;
                d.best = lim;
            }
        }
    }

    #[inline(always)]
    fn step_one(&mut self, s: &[u8], w: usize) -> bool {
        let mut d = self.live[w];
        let p = d.pos;
        let node = d.node;
        let lim = d.lim;
        if node == NIL || p - node > self.max_dis_here || d.steps_left == 0 {
            self.child[d.hang[0]] = NIL;
            self.child[d.hang[1]] = NIL;
            self.live[w] = d;
            return true;
        }
        d.steps_left -= 1;

        let pair_idx = self.slot_of(node) * 2;
        let pair_l = self.child[pair_idx];
        let pair_r = self.child[pair_idx + 1];
        let known = d.len[0].min(d.len[1]);
        let len = Self::compare(s, p as usize, node as usize, known, lim);
        if d.report && len > d.best {
            self.add_match(s, &mut d, node, pair_l, pair_r, len, known);
        }
        if len == lim {
            self.replace(&mut d, node, pair_l, pair_r);
            self.live[w] = d;
            return true;
        }
        let before = usize::from(s[(node as usize) + len] < s[(p as usize) + len]);
        self.child[d.hang[before]] = node;
        d.hang[before] = pair_idx + before;
        d.len[before] = len;
        d.node = if before == 0 { pair_l } else { pair_r };
        self.live[w] = d;
        false
    }

    #[inline(always)]
    fn run_alone(&mut self, s: &[u8]) {
        while !self.step_one(s, 0) {}
    }

    fn find_block(
        &mut self,
        s: &[u8],
        bs: usize,
        be: usize,
        out: &mut MatchLists,
        stop: &impl Stop,
    ) -> Result<(), CompressionError> {
        out.clear();
        out.first.reserve(be - bs + 1);

        let mut started = self.next_insert.min(bs);
        let mut handed = started;
        let mut live_cnt = 0usize;
        self.next_insert = be;

        let mut covered = if self.carried_len > TF_CMP_MAX {
            bs + (self.carried_len - TF_CMP_MAX) - 1
        } else {
            0
        };
        let mut next_stop = handed + 4096;

        while handed < be {
            if handed >= next_stop {
                stop.check()?;
                next_stop = handed + 4096;
            }
            while live_cnt < TF_MAX_LIVE && started < be && started - handed < TF_RING {
                let p = started;
                let mut h = NIL - 1;
                if self.n - p >= 4 {
                    h = self.hash4(s, p);
                    let mut in_use = false;
                    for &lh in &self.live_hash[..live_cnt] {
                        if lh == h {
                            in_use = true;
                            break;
                        }
                    }
                    if in_use {
                        break;
                    }
                }
                started += 1;
                self.found[p % TF_RING].done = false;
                if self.start(s, live_cnt, p, h, p >= bs && p > covered) {
                    self.found[p % TF_RING] = RingResult {
                        match_cnt: 0,
                        done: true,
                    };
                } else {
                    self.live_hash[live_cnt] = h;
                    live_cnt += 1;
                }
            }

            if live_cnt == 1 {
                self.run_alone(s);
                let pos = self.live[0].pos as usize;
                self.found[pos % TF_RING] = RingResult {
                    match_cnt: self.live[0].match_cnt,
                    done: true,
                };
                live_cnt = 0;
                self.live_hash[0] = NIL;
            }

            let mut ended = live_cnt == 0;
            while !ended {
                let mut w = 0usize;
                while w < live_cnt {
                    if !self.step_one(s, w) {
                        w += 1;
                        continue;
                    }
                    let pos = self.live[w].pos as usize;
                    self.found[pos % TF_RING] = RingResult {
                        match_cnt: self.live[w].match_cnt,
                        done: true,
                    };
                    ended = true;
                    live_cnt -= 1;
                    self.live[w] = self.live[live_cnt];
                    self.live_hash[w] = self.live_hash[live_cnt];
                    self.live_hash[live_cnt] = NIL;
                }
            }

            while handed < started && self.found[handed % TF_RING].done {
                let p = handed;
                handed += 1;
                if p < bs {
                    continue;
                }
                out.first.push(out.all.len() as u32);
                if self.carried_len > TF_CMP_MAX {
                    self.carried_len -= 1;
                    out.all.push(Match {
                        len: self.carried_len as u32,
                        dis: self.carried_dis,
                    });
                    continue;
                }
                self.carried_len = 0;

                let cnt = self.found[p % TF_RING].match_cnt;
                if cnt == 0 {
                    continue;
                }
                let base = (p % TF_RING) * TF_MAX_MATCHES;
                let lim = TF_CMP_MAX.min(self.n - p);
                if (self.found_matches[base + cnt - 1].len as usize) == lim {
                    let dis = self.found_matches[base + cnt - 1].dis as usize;
                    let ext = lcp_fast(s, p + lim, p + lim - dis, self.n - p - lim);
                    self.found_matches[base + cnt - 1].len += ext as u32;
                }
                let longest = self.found_matches[base + cnt - 1];
                if (longest.len as usize) > TF_CMP_MAX {
                    self.carried_len = longest.len as usize;
                    self.carried_dis = longest.dis;
                    covered = p + (self.carried_len - TF_CMP_MAX);
                }
                out.all
                    .extend_from_slice(&self.found_matches[base..base + cnt]);
            }
        }
        out.first.push(out.all.len() as u32);
        Ok(())
    }
}

// ============================================================================
// Per-cell DELTA StrideProposer
// ============================================================================

const PROP_STRIDES: [u8; 10] = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32];
const PROP_GAIN: f64 = 0.15;
const PROP_DEPTH: u32 = 8;
const PROP_CMD_BITS: f64 = 6.0;
const PROP_DIS_BITS: f64 = 1.5;
const PROP_MIN_LIT_BITS: f64 = 0.5;
const PROP_HASH_MUL: u32 = 2_654_435_761;
const PROP_DECIDED_BITS: u32 = 16;
const PROP_TRIED_BITS: u32 = 15;

#[derive(Default)]
struct StrideProposer {
    text: Vec<u8>,
    head: Vec<u32>,
    prev: Vec<u32>,
    try_head: Vec<u64>,
    try_prev: Vec<u32>,
    try_id: u64,
    log2_of: Vec<f64>,
    count_bits: Vec<f64>,
    count_bits_len: usize,
    rep_dis: usize,
}

impl StrideProposer {
    fn ensure_init(&mut self, cap: usize) {
        if self.text.len() < cap + 8 {
            self.text.resize(cap + 8, 0);
        }
        if self.head.len() != (1usize << PROP_DECIDED_BITS) {
            self.head.resize(1usize << PROP_DECIDED_BITS, NIL);
        }
        if self.prev.len() < cap {
            self.prev.resize(cap, NIL);
        }
        if self.try_head.len() != (1usize << PROP_TRIED_BITS) {
            self.try_head.resize(1usize << PROP_TRIED_BITS, 0);
        }
        if self.try_prev.len() < CELL {
            self.try_prev.resize(CELL, NIL);
        }
        if self.log2_of.len() <= cap {
            let old = self.log2_of.len();
            self.log2_of.resize(cap + 1, 0.0);
            let start = old.max(1);
            for (d, slot) in self.log2_of[start..=cap].iter_mut().enumerate() {
                *slot = log2_f64((start + d) as f64);
            }
        }
    }

    #[inline(always)]
    fn hash4(v: u32, bits: u32) -> usize {
        (v.wrapping_mul(PROP_HASH_MUL) >> (32 - bits)) as usize
    }

    fn entropy_bits(&self, hist: &[u32; 256], n: usize) -> f64 {
        if n == 0 {
            return 0.0;
        }
        let mut bits = 0.0f64;
        if n == self.count_bits_len {
            for &h in hist {
                if h != 0 {
                    bits -= self.count_bits[h as usize];
                }
            }
            return bits;
        }
        let nf = n as f64;
        for &h in hist {
            if h != 0 {
                let hf = f64::from(h);
                bits -= hf * log2_f64(hf / nf);
            }
        }
        bits
    }

    fn estimate(&mut self, p0: usize, p1: usize, bound: f64) -> (f64, usize) {
        self.try_id += 1;
        let tid = self.try_id;
        let len_cell = p1 - p0;
        let mut cell_hist = [0u32; 256];
        histogram(&self.text[p0..p1], &mut cell_hist);
        let lit_bits =
            PROP_MIN_LIT_BITS.max(self.entropy_bits(&cell_hist, len_cell) / (len_cell as f64));

        let mut lit_hist = [0u32; 256];
        let mut sub_hist = [0u32; 256];
        let mut lit_cnt = 0usize;
        let mut bits = 0.0f64;
        let mut rep = self.rep_dis;
        let mut run = 0usize;

        let mut p = p0;
        while p < p1 {
            let mut best_len = 0usize;
            let mut best_dis = 0usize;
            let mut best_gain = 0.0f64;
            let mut found = false;
            let mut is_new = false;

            if rep <= p {
                let l = lcp_fast(&self.text, p, p - rep, p1 - p);
                let g = (l as f64) * lit_bits - PROP_CMD_BITS;
                if l != 0 && g > best_gain {
                    best_gain = g;
                    best_len = l;
                    found = true;
                }
            }

            if p + 4 <= p1 {
                let v = load_u32(&self.text, p);
                let th = self.try_head[Self::hash4(v, PROP_TRIED_BITS)];
                let mut q = if (th >> 32) == tid { th as u32 } else { NIL };
                let mut steps = PROP_DEPTH;
                while q != NIL && steps != 0 {
                    steps -= 1;
                    let qu = q as usize;
                    let d = p - qu;
                    if d >= MIN_DIS && load_u32(&self.text, qu) == v {
                        let l = lcp_fast(&self.text, p, qu, p1 - p);
                        let g =
                            (l as f64) * lit_bits - PROP_CMD_BITS - PROP_DIS_BITS - self.log2_of[d];
                        if l >= MIN_NEW_TOK_MATCH_LEN && g > best_gain {
                            best_gain = g;
                            best_len = l;
                            best_dis = d;
                            found = true;
                            is_new = true;
                        }
                    }
                    q = self.try_prev[qu - p0];
                }

                let mut q = self.head[Self::hash4(v, PROP_DECIDED_BITS)];
                let mut steps = PROP_DEPTH;
                while q != NIL && steps != 0 {
                    steps -= 1;
                    let qu = q as usize;
                    let d = p - qu;
                    if d >= MIN_DIS && load_u32(&self.text, qu) == v {
                        let l = lcp_fast(&self.text, p, qu, p1 - p);
                        let g =
                            (l as f64) * lit_bits - PROP_CMD_BITS - PROP_DIS_BITS - self.log2_of[d];
                        if l >= MIN_NEW_TOK_MATCH_LEN && g > best_gain {
                            best_gain = g;
                            best_len = l;
                            best_dis = d;
                            found = true;
                            is_new = true;
                        }
                    }
                    q = self.prev[qu];
                }
            }

            if !found {
                let b = self.text[p];
                lit_hist[usize::from(b)] += 1;
                let pred = if rep <= p { self.text[p - rep] } else { 0 };
                sub_hist[usize::from(b.wrapping_sub(pred))] += 1;
                lit_cnt += 1;
                run += 1;
                if p + 4 <= p1 {
                    let h = Self::hash4(load_u32(&self.text, p), PROP_TRIED_BITS);
                    let cur = self.try_head[h];
                    self.try_prev[p - p0] = if (cur >> 32) == tid { cur as u32 } else { NIL };
                    self.try_head[h] = (tid << 32) | (p as u64);
                }
                p += 1;
                continue;
            }

            bits += PROP_CMD_BITS
                + if run > MAX_LIT {
                    (((run - 1) / MAX_LIT) as f64) * PROP_CMD_BITS
                } else {
                    0.0
                };
            if bits >= bound {
                return (bits, rep);
            }
            run = 0;
            if is_new {
                bits += PROP_DIS_BITS + self.log2_of[best_dis];
                rep = best_dis;
            }
            for k in 0..best_len {
                let pk = p + k;
                if pk + 4 <= p1 {
                    let h = Self::hash4(load_u32(&self.text, pk), PROP_TRIED_BITS);
                    let cur = self.try_head[h];
                    self.try_prev[pk - p0] = if (cur >> 32) == tid { cur as u32 } else { NIL };
                    self.try_head[h] = (tid << 32) | (pk as u64);
                }
            }
            p += best_len;
        }
        if run != 0 {
            bits += PROP_CMD_BITS * (run.div_ceil(MAX_LIT) as f64);
        }
        let lit_e = self
            .entropy_bits(&lit_hist, lit_cnt)
            .min(self.entropy_bits(&sub_hist, lit_cnt));
        (bits + lit_e, rep)
    }

    fn propose(
        &mut self,
        src: &[u8],
        bs: usize,
        be: usize,
        out: &mut Vec<u8>,
        stop: &impl Stop,
    ) -> Result<bool, CompressionError> {
        let first_cell = bs / CELL;
        let last_cell = (be - 1) / CELL;
        out.clear();
        out.resize(last_cell - first_cell + 1, 0);
        self.head.fill(NIL);
        self.rep_dis = MIN_DIS;

        let mut any = false;
        for c in first_cell..=last_cell {
            stop.check()?;
            let p0 = (c * CELL).max(bs) - bs;
            let p1 = ((c + 1) * CELL).min(be) - bs;
            let len = p1 - p0;
            if self.count_bits_len != len {
                self.count_bits_len = len;
                self.count_bits.resize(len + 1, 0.0);
                self.count_bits[0] = 0.0;
                let lf = len as f64;
                for (x, slot) in self.count_bits[1..=len].iter_mut().enumerate() {
                    let xf = (x + 1) as f64;
                    *slot = xf * log2_f64(xf / lf);
                }
            }

            let fill = |text: &mut [u8], stride: u8| {
                let su = usize::from(stride);
                if su == 0 {
                    text[p0..p1].copy_from_slice(&src[bs + p0..bs + p1]);
                } else {
                    for i in p0..p1 {
                        text[i] = src[bs + i].wrapping_sub(src[bs + i - su]);
                    }
                }
            };

            fill(&mut self.text, 0);
            let mut h = [0u32; 256];
            histogram(&self.text[p0..p1], &mut h);
            let plain_entropy = self.entropy_bits(&h, len) / (len as f64);

            let mut worth = [0u8; 10];
            let mut worth_cnt = 0usize;
            for &st in &PROP_STRIDES {
                fill(&mut self.text, st);
                histogram(&self.text[p0..p1], &mut h);
                let e = self.entropy_bits(&h, len) / (len as f64);
                if e <= plain_entropy {
                    worth[worth_cnt] = st;
                    worth_cnt += 1;
                }
            }

            let mut best_stride = 0u8;
            let mut best_rep = self.rep_dis;
            if worth_cnt != 0 {
                fill(&mut self.text, 0);
                let (plain_bits, end_rep) = self.estimate(p0, p1, 1e300);
                best_rep = end_rep;
                let mut best_bits = plain_bits * (1.0 - PROP_GAIN);
                for &st in &worth[..worth_cnt] {
                    fill(&mut self.text, st);
                    let (bits, er) = self.estimate(p0, p1, best_bits);
                    if bits < best_bits {
                        best_bits = bits;
                        best_stride = st;
                        best_rep = er;
                    }
                }
            }

            fill(&mut self.text, best_stride);
            for p in p0..p1.saturating_sub(3) {
                let hh = Self::hash4(load_u32(&self.text, p), PROP_DECIDED_BITS);
                self.prev[p] = self.head[hh];
                self.head[hh] = p as u32;
            }
            self.rep_dis = best_rep;
            out[c - first_cell] = best_stride;
            if best_stride != 0 {
                any = true;
            }
        }
        Ok(any)
    }
}

// ============================================================================
// Level 13: EntropyOptimal state & multi-arrival DP
// ============================================================================

const OPT_NICE_LEN: usize = 256;
const OPT_ALL_LENS: usize = 32;
const OPT_MAX_ARRIVALS: usize = 3;
const OPT_EMPTY_KEY: u32 = 0x7FFF_FFFF;
const OPT_LANE_PAD: usize = 16; // supports 16-lane AVX-512!
const OPT_LINK_LIT: u32 = 7;
const OPT_LOCAL_HISTORY: usize = 32;
const OPT_LOCAL_LOOKAHEAD: usize = 1024;
const OPT_SPAN_SIZE: usize = 1 << 31;
const OPT_SPAN_HISTORY: usize = 1 << 23;

#[inline(always)]
const fn make_link(len: u32, kind: u32, from: u32) -> u32 {
    len | (kind << 24) | (from << 28)
}

#[inline(always)]
const fn link_len(l: u32) -> u32 {
    l & 0x00FF_FFFF
}

#[inline(always)]
const fn link_kind(l: u32) -> u32 {
    (l >> 24) & 15
}

#[inline(always)]
const fn link_from(l: u32) -> usize {
    (l >> 28) as usize
}

#[inline(always)]
const fn run_of(l: u32) -> usize {
    if link_kind(l) == OPT_LINK_LIT {
        link_len(l) as usize
    } else {
        0
    }
}

pub(crate) struct OptimalState {
    prices: Box<PriceTable>,
    tokens: Vec<Token>,
    stream_store: [Streams; 5],
    wbuf: Vec<u8>,
    plain_finder: TreeFinder,
    plain_matches: MatchLists,
    proposer: StrideProposer,
    strides: Vec<u8>,
    next_delta: Vec<usize>,
    delta_text: Vec<u8>,
    local_text: Vec<u8>,
    local_finder: TreeFinder,
    local_matches: MatchLists,
    delta_matches: MatchLists,
    key: [Vec<u32>; OPT_MAX_ARRIVALS],
    rep: [Vec<u32>; OPT_MAX_ARRIVALS],
    cost: [Vec<u32>; OPT_MAX_ARRIVALS],
    link: [Vec<u32>; OPT_MAX_ARRIVALS],
}

impl Default for OptimalState {
    fn default() -> Self {
        Self {
            prices: PriceTable::boxed_prior(),
            tokens: Vec::new(),
            stream_store: core::array::from_fn(|_| Streams::default()),
            wbuf: Vec::new(),
            plain_finder: TreeFinder::default(),
            plain_matches: MatchLists::default(),
            proposer: StrideProposer::default(),
            strides: Vec::new(),
            next_delta: Vec::new(),
            delta_text: Vec::new(),
            local_text: Vec::new(),
            local_finder: TreeFinder::default(),
            local_matches: MatchLists::default(),
            delta_matches: MatchLists::default(),
            key: [Vec::new(), Vec::new(), Vec::new()],
            rep: [Vec::new(), Vec::new(), Vec::new()],
            cost: [Vec::new(), Vec::new(), Vec::new()],
            link: [Vec::new(), Vec::new(), Vec::new()],
        }
    }
}

impl OptimalState {
    fn build_delta_form(
        &mut self,
        src: &[u8],
        bs: usize,
        be: usize,
        stop: &impl Stop,
    ) -> Result<usize, CompressionError> {
        let n = src.len();
        let first_cell = bs / CELL;
        let cell_cnt = self.strides.len();
        let cell_begin = |c: usize| ((first_cell + c) * CELL).max(bs);

        self.next_delta.clear();
        self.next_delta.resize(cell_cnt + 1, be);
        for c in (0..cell_cnt).rev() {
            self.next_delta[c] = if self.strides[c] != 0 {
                cell_begin(c)
            } else {
                self.next_delta[c + 1]
            };
        }

        let local_begin = bs.saturating_sub(OPT_LOCAL_HISTORY);
        let local_end = n.min(be + OPT_LOCAL_LOOKAHEAD);
        self.local_text.clear();
        self.local_text
            .extend_from_slice(&src[local_begin..local_end]);
        for c in 0..cell_cnt {
            let stride = usize::from(self.strides[c]);
            if stride != 0 {
                let s0 = cell_begin(c);
                let s1 = ((first_cell + c + 1) * CELL).min(be);
                for i in s0..s1 {
                    self.local_text[i - local_begin] = src[i].wrapping_sub(src[i - stride]);
                }
            }
        }

        const SLACK: usize = 64;
        let delta_text_begin = bs.saturating_sub((TF_WINDOW as usize) + SLACK);
        let text_end = n.min(be + SLACK);
        self.delta_text.clear();
        self.delta_text
            .extend_from_slice(&src[delta_text_begin..bs]);
        self.delta_text
            .extend_from_slice(&self.local_text[bs - local_begin..be - local_begin]);
        self.delta_text.extend_from_slice(&src[be..text_end]);

        self.local_finder.init(local_end - local_begin);
        self.local_finder.find_block(
            &self.local_text,
            bs - local_begin,
            be - local_begin,
            &mut self.local_matches,
            stop,
        )?;

        let use_plain = local_begin > 0;
        self.delta_matches.clear();
        self.delta_matches.first.reserve(be - bs + 1);
        let mut from_local = [Match::default(); TF_MAX_MATCHES];
        let mut from_plain = [Match::default(); TF_MAX_MATCHES];

        let next_delta_pos = |x: usize, strides: &[u8], next_delta: &[usize]| -> usize {
            let xm = x.max(bs);
            if xm >= be {
                return be;
            }
            let c = xm / CELL - first_cell;
            if strides[c] != 0 {
                xm
            } else {
                next_delta[c + 1]
            }
        };

        for i in 0..(be - bs) {
            self.delta_matches
                .first
                .push(self.delta_matches.all.len() as u32);
            let p = bs + i;

            let mut local_cnt = 0usize;
            let l0 = self.local_matches.first[i] as usize;
            let l1 = self.local_matches.first[i + 1] as usize;
            for &m in &self.local_matches.all[l0..l1] {
                let q = p - (m.dis as usize);
                if q < bs && q >= first_cell * CELL && self.strides[0] != 0 {
                    continue;
                }
                from_local[local_cnt] = m;
                local_cnt += 1;
            }

            let mut plain_cnt = 0usize;
            if use_plain {
                let target_len = next_delta_pos(p, &self.strides, &self.next_delta) - p;
                if target_len >= MIN_NEW_TOK_MATCH_LEN {
                    let p0 = self.plain_matches.first[i] as usize;
                    let p1 = self.plain_matches.first[i + 1] as usize;
                    for &m in &self.plain_matches.all[p0..p1] {
                        let q = p - (m.dis as usize);
                        let len = (m.len as usize)
                            .min(target_len)
                            .min(next_delta_pos(q, &self.strides, &self.next_delta) - q);
                        if len >= MIN_NEW_TOK_MATCH_LEN {
                            from_plain[plain_cnt] = Match {
                                len: len as u32,
                                dis: m.dis,
                            };
                            plain_cnt += 1;
                        }
                    }
                }
            }

            let mut a = 0usize;
            let mut b = 0usize;
            let mut longest = 0u32;
            while a < local_cnt || b < plain_cnt {
                let take_local =
                    b >= plain_cnt || (a < local_cnt && from_local[a].dis <= from_plain[b].dis);
                let m = if take_local {
                    let v = from_local[a];
                    a += 1;
                    v
                } else {
                    let v = from_plain[b];
                    b += 1;
                    v
                };
                if m.len > longest {
                    self.delta_matches.all.push(m);
                    longest = m.len;
                }
            }
        }
        self.delta_matches
            .first
            .push(self.delta_matches.all.len() as u32);
        Ok(bs - delta_text_begin)
    }
}

macro_rules! opt_parse_k {
    (
        $K:expr,
        $state:expr,
        $text:expr,
        $block_off:expr,
        $len:expr,
        $use_delta_matches:expr,
        $start_rep:expr,
        $stop:expr,
        $lcp_long:path,
        $relax_opt:ident
    ) => {{
        const K: usize = $K;
        let len: usize = $len;
        let block_off: usize = $block_off;

        let matches = if $use_delta_matches {
            &$state.delta_matches
        } else {
            &$state.plain_matches
        };
        let prices = &$state.prices;

        for j in 0..K {
            $state.key[j][..len + 1 + OPT_LANE_PAD].fill(OPT_EMPTY_KEY);
            $state.rep[j][..len + 1 + OPT_LANE_PAD].fill(0);
        }
        $state.key[0][0] = 0;
        $state.cost[0][0] = 0;
        $state.rep[0][0] = $start_rep;
        $state.link[0][0] = make_link(0, OPT_LINK_LIT, 0);

        let [k0, k1, k2] = &mut $state.key;
        let [r0, r1, r2] = &mut $state.rep;
        let [c0, c1, c2] = &mut $state.cost;
        let [l0, l1, l2] = &mut $state.link;
        let mut key_s: [&mut [u32]; 3] = [k0.as_mut_slice(), k1.as_mut_slice(), k2.as_mut_slice()];
        let mut rep_s: [&mut [u32]; 3] = [r0.as_mut_slice(), r1.as_mut_slice(), r2.as_mut_slice()];
        let mut cost_s: [&mut [u32]; 3] = [c0.as_mut_slice(), c1.as_mut_slice(), c2.as_mut_slice()];
        let mut link_s: [&mut [u32]; 3] = [l0.as_mut_slice(), l1.as_mut_slice(), l2.as_mut_slice()];

        macro_rules! offer {
            ($q:expr, $nk:expr, $nc:expr, $nr:expr, $nl:expr) => {{
                let q: usize = $q;
                let nk: u32 = $nk;
                let nc: u32 = $nc;
                let nr: u32 = $nr;
                let nl: u32 = $nl;
                let mut j = 0usize;
                let mut k = 1usize;
                while k < K {
                    if key_s[k][q] > key_s[j][q] {
                        j = k;
                    }
                    k += 1;
                }
                let mut k = K;
                while k > 0 {
                    k -= 1;
                    if rep_s[k][q] == nr {
                        j = k;
                    }
                }
                if nk < key_s[j][q] {
                    key_s[j][q] = nk;
                    rep_s[j][q] = nr;
                    cost_s[j][q] = nc;
                    link_s[j][q] = nl;
                }
            }};
        }

        macro_rules! relax_call {
            ($i:expr, $from:expr, $from_cost:expr, $run:expr, $kind:expr, $dis:expr, $lo:expr, $hi:expr, $dis_price:expr) => {{
                let lo: usize = $lo;
                let hi: usize = $hi;
                if lo <= hi {
                    let i: usize = $i;
                    let from: usize = $from;
                    let run: usize = $run;
                    let kind: u8 = $kind;
                    let dis: u32 = $dis;
                    let base = ($from_cost as u32) + ($dis_price as u32);
                    let tag = make_link(0, u32::from(kind), from as u32);
                    let each_end = hi.min(OPT_ALL_LENS);
                    if lo <= each_end {
                        if run <= RUN_TAB {
                            let price_row = &prices.carry_price[class_of(kind)][run];
                            $relax_opt::<K>(
                                i,
                                base,
                                price_row,
                                dis,
                                tag,
                                lo,
                                each_end,
                                &mut key_s,
                                &mut rep_s,
                                &mut cost_s,
                                &mut link_s,
                            );
                        } else {
                            for l in lo..=each_end {
                                let c = base + prices.token_price(kind, l, run);
                                offer!(i + l, c, c, dis, (l as u32) | tag);
                            }
                        }
                    }
                    if hi > OPT_ALL_LENS {
                        let c = base + prices.token_price(kind, hi, run);
                        offer!(i + hi, c, c, dis, (hi as u32) | tag);
                    }
                }
            }};
        }

        let mut skip_until = 0usize;
        for i in 0..len {
            if (i & 4095) == 0 {
                $stop.check()?;
            }
            if i < skip_until {
                continue;
            }
            let at = block_off + i;
            let max_len = len - i;
            let m0 = matches.first[i] as usize;
            let m1 = matches.first[i + 1] as usize;

            let mut a_rep = [0u32; OPT_MAX_ARRIVALS];
            let mut a_cost = [0u32; OPT_MAX_ARRIVALS];
            let mut a_run = [0usize; OPT_MAX_ARRIVALS];
            let mut rep_len = [0usize; OPT_MAX_ARRIVALS];
            for j in 0..K {
                a_rep[j] = rep_s[j][i];
                a_cost[j] = cost_s[j][i];
                a_run[j] = run_of(link_s[j][i]);
            }
            let mut cnt = 1usize;
            while cnt < K && a_rep[cnt] != 0 {
                cnt += 1;
            }
            let mut best = 0usize;
            let mut longest = if m1 > m0 {
                (matches.all[m1 - 1].len as usize).min(max_len)
            } else {
                0
            };
            for j in 0..cnt {
                if key_s[j][i] < key_s[best][i] {
                    best = j;
                }
                let rdu = a_rep[j] as usize;
                rep_len[j] = $lcp_long(&$text[at..], &$text[at - rdu..], max_len);
                if rep_len[j] > longest {
                    longest = rep_len[j];
                }
            }

            if longest >= OPT_NICE_LEN {
                let mut shortest = longest;
                for j in 0..cnt {
                    if rep_len[j] >= OPT_NICE_LEN {
                        relax_call!(
                            i,
                            j,
                            a_cost[j],
                            a_run[j],
                            TK_REP,
                            a_rep[j],
                            rep_len[j],
                            rep_len[j],
                            0
                        );
                        shortest = shortest.min(rep_len[j]);
                    }
                }
                if m1 > m0 {
                    let ml = (matches.all[m1 - 1].len as usize).min(max_len);
                    let dis = matches.all[m1 - 1].dis;
                    if ml >= OPT_NICE_LEN && dis != a_rep[best] {
                        let kind = kind_of(dis);
                        relax_call!(
                            i,
                            best,
                            a_cost[best],
                            a_run[best],
                            kind,
                            dis,
                            ml,
                            ml,
                            prices.offset_price(kind, dis)
                        );
                        shortest = shortest.min(ml);
                    }
                }
                skip_until = i + shortest;
                continue;
            }

            // Literal from every arrival
            for j in 0..cnt {
                let byte = if prices.sub {
                    $text[at].wrapping_sub($text[at - (a_rep[j] as usize)])
                } else {
                    $text[at]
                };
                let c = a_cost[j] + prices.lit[usize::from(byte)];
                let run = a_run[j] + 1;
                offer!(
                    i + 1,
                    c + prices.run_extra_price(run),
                    c,
                    a_rep[j],
                    make_link(run as u32, OPT_LINK_LIT, j as u32)
                );
            }

            // Repeat match from every arrival
            for j in 0..cnt {
                if rep_len[j] != 0 {
                    relax_call!(
                        i,
                        j,
                        a_cost[j],
                        a_run[j],
                        TK_REP,
                        a_rep[j],
                        1,
                        rep_len[j],
                        0
                    );
                }
            }

            // New distances from best arrival only
            let mut reached = 0usize;
            for m in &matches.all[m0..m1] {
                let ml = (m.len as usize).min(max_len);
                let dis = m.dis;
                if ml <= reached {
                    continue;
                }
                let lo = (reached + 1).max(min_len(dis));
                reached = ml;
                if dis == a_rep[best] {
                    continue;
                }
                let kind = kind_of(dis);
                relax_call!(
                    i,
                    best,
                    a_cost[best],
                    a_run[best],
                    kind,
                    dis,
                    lo,
                    ml,
                    prices.offset_price(kind, dis)
                );
            }
        }

        // Backtrack cheapest arrival at block end
        let mut j = 0usize;
        let mut end_cost = u32::MAX;
        for k in 0..K {
            if rep_s[k][len] == 0 {
                break;
            }
            let c = cost_s[k][len] + prices.lit_cmds_price(run_of(link_s[k][len]));
            if c < end_cost {
                end_cost = c;
                j = k;
            }
        }

        $state.tokens.clear();
        $state.tokens.push(Token {
            lits: 0,
            len: 0,
            dist: 0,
            kind: TK_LIT,
        });
        let mut i = len;
        while i > 0 {
            let l = link_s[j][i];
            if link_kind(l) == OPT_LINK_LIT {
                if let Some(last) = $state.tokens.last_mut() {
                    last.lits += 1;
                }
                i -= 1;
            } else {
                let ml = link_len(l);
                $state.tokens.push(Token {
                    lits: 0,
                    len: ml,
                    dist: rep_s[j][i],
                    kind: link_kind(l) as u8,
                });
                i -= ml as usize;
            }
            j = link_from(l);
        }
        $state.tokens.reverse();
    }};
}

macro_rules! entropy_optimal_body {
    ($state:expr, $src:expr, $writer:expr, $stop:expr, $lcp_long:path, $relax_opt:ident) => {{
        let n = $src.len();
        let body_end = n - SUFFIX;
        let cap = BLOCK.min(body_end - PREFIX);

        $state.proposer.ensure_init(cap);
        let lane_size = cap + 1 + OPT_LANE_PAD;
        for j in 0..OPT_MAX_ARRIVALS {
            $state.key[j].resize(lane_size, OPT_EMPTY_KEY);
            $state.rep[j].resize(lane_size, 0);
            $state.cost[j].resize(lane_size, 0);
            $state.link[j].resize(lane_size, 0);
        }

        // Stream slot indices into `state.stream_store`:
        // kept[0], kept[1], first_parse[0], first_parse[1], spare
        let mut kept = [0usize, 1usize];
        let first_parse = [2usize, 3usize];
        let mut spare = 4usize;
        let mut have_kept = false;
        let mut have_kept_delta = false;
        let mut have_kept_plain = false;
        let mut rep_dis = INITIAL_DIS;

        let mut at = PREFIX;
        while at < body_end {
            $stop.check()?;
            let span_end = ((at / OPT_SPAN_SIZE + 1) * OPT_SPAN_SIZE).min(body_end);
            let base = at.saturating_sub(OPT_SPAN_HISTORY);
            let text_end = n.min(span_end + BLOCK);
            let s = &$src[base..text_end];
            $state.plain_finder.init(s.len());

            let end = span_end - base;
            let mut bs = at - base;
            while bs < end {
                $stop.check()?;
                let be = ((bs / BLOCK + 1) * BLOCK).min(end);
                let len = be - bs;

                let delta_proposed =
                    $state
                        .proposer
                        .propose(s, bs, be, &mut $state.strides, $stop)?;
                $state
                    .plain_finder
                    .find_block(s, bs, be, &mut $state.plain_matches, $stop)?;
                let delta_off = if delta_proposed {
                    $state.build_delta_form(s, bs, be, $stop)?
                } else {
                    0
                };
                let form_cnt = if delta_proposed { 2usize } else { 1usize };

                // First parse of each form (K = 1)
                for f in 0..form_cnt {
                    let mut learn_idx = kept[usize::from(f == 1 && have_kept_delta)];
                    let need_prior = if f == 0 { !have_kept_plain } else { !have_kept };
                    if need_prior {
                        $state.prices.set_prior();
                        if f == 0 {
                            opt_parse_k!(
                                1, $state, s, bs, len, false, rep_dis, $stop, $lcp_long, $relax_opt
                            );
                            let _ = $state.stream_store[spare].emit(
                                s,
                                bs,
                                &$state.tokens,
                                &$state.prices,
                                rep_dis,
                            );
                        } else {
                            let dtext = core::mem::take(&mut $state.delta_text);
                            opt_parse_k!(
                                1, $state, &dtext, delta_off, len, true, rep_dis, $stop, $lcp_long,
                                $relax_opt
                            );
                            let _ = $state.stream_store[spare].emit(
                                &dtext,
                                delta_off,
                                &$state.tokens,
                                &$state.prices,
                                rep_dis,
                            );
                            $state.delta_text = dtext;
                        }
                        $state.stream_store[spare].analyse();
                        learn_idx = spare;
                    }
                    $state
                        .prices
                        .set_from_streams(&$state.stream_store[learn_idx], false);
                    let fp = first_parse[f];
                    if f == 0 {
                        opt_parse_k!(
                            1, $state, s, bs, len, false, rep_dis, $stop, $lcp_long, $relax_opt
                        );
                        let _ = $state.stream_store[fp].emit(
                            s,
                            bs,
                            &$state.tokens,
                            &$state.prices,
                            rep_dis,
                        );
                    } else {
                        let dtext = core::mem::take(&mut $state.delta_text);
                        opt_parse_k!(
                            1, $state, &dtext, delta_off, len, true, rep_dis, $stop, $lcp_long,
                            $relax_opt
                        );
                        let _ = $state.stream_store[fp].emit(
                            &dtext,
                            delta_off,
                            &$state.tokens,
                            &$state.prices,
                            rep_dis,
                        );
                        $state.delta_text = dtext;
                    }
                    $state.stream_store[fp].analyse();
                }

                // Pick winning form and run second parse (K = 3)
                let stride_cnt = $state.strides.len();
                let form = if form_cnt == 2
                    && $state.stream_store[first_parse[1]].block_bytes(stride_cnt)
                        < $state.stream_store[first_parse[0]].block_bytes(0)
                {
                    1usize
                } else {
                    0usize
                };

                $state
                    .prices
                    .set_from_streams(&$state.stream_store[first_parse[form]], true);
                let end_rep = if form == 0 {
                    opt_parse_k!(
                        3, $state, s, bs, len, false, rep_dis, $stop, $lcp_long, $relax_opt
                    );
                    $state.stream_store[spare].emit(s, bs, &$state.tokens, &$state.prices, rep_dis)
                } else {
                    let dtext = core::mem::take(&mut $state.delta_text);
                    opt_parse_k!(
                        3, $state, &dtext, delta_off, len, true, rep_dis, $stop, $lcp_long,
                        $relax_opt
                    );
                    let er = $state.stream_store[spare].emit(
                        &dtext,
                        delta_off,
                        &$state.tokens,
                        &$state.prices,
                        rep_dis,
                    );
                    $state.delta_text = dtext;
                    er
                };
                $state.stream_store[spare].analyse();

                core::mem::swap(&mut spare, &mut kept[form]);
                if form == 1 {
                    have_kept_delta = true;
                } else {
                    have_kept_plain = true;
                    $state.strides.clear();
                }
                have_kept = true;

                let kept_coded = $state.stream_store[kept[form]].write_block_or_store(
                    &s[bs..be],
                    &$state.strides,
                    &mut $state.wbuf,
                    $writer,
                )?;
                if kept_coded {
                    rep_dis = end_rep;
                }
                bs = be;
            }
            at = span_end;
        }
        Ok(())
    }};
}

#[cfg(feature = "avx512")]
#[attune(wrap, cfg(avx512), inline(never))]
fn entropy_opt_v4(
    _t: X64V4Token,
    state: &mut OptimalState,
    src: &[u8],
    writer: &mut OutputWriter<'_>,
    stop: &impl Stop,
) -> Result<(), CompressionError> {
    entropy_optimal_body!(state, src, writer, stop, lcp_long_v4, relax_opt_v4)
}

#[cfg(feature = "simd")]
#[attune(wrap, inline(never))]
fn entropy_opt_v3(
    _t: X64V3Token,
    state: &mut OptimalState,
    src: &[u8],
    writer: &mut OutputWriter<'_>,
    stop: &impl Stop,
) -> Result<(), CompressionError> {
    entropy_optimal_body!(state, src, writer, stop, lcp_long_v3, relax_opt_v3)
}

// Note: 4-wide NEON DP relaxation regresses ~5% vs scalar on wide OoO ARM64
// cores (Apple M6), so NEON accelerates `lcp_long` here while keeping
// `relax_opt_scalar`.
#[cfg(feature = "simd")]
#[attune(wrap, inline(never))]
fn entropy_opt_neon(
    _t: NeonToken,
    state: &mut OptimalState,
    src: &[u8],
    writer: &mut OutputWriter<'_>,
    stop: &impl Stop,
) -> Result<(), CompressionError> {
    entropy_optimal_body!(state, src, writer, stop, lcp_long_neon, relax_opt_scalar)
}

#[inline(never)]
fn entropy_opt_scalar(
    state: &mut OptimalState,
    src: &[u8],
    writer: &mut OutputWriter<'_>,
    stop: &impl Stop,
) -> Result<(), CompressionError> {
    entropy_optimal_body!(state, src, writer, stop, lcp_long_scalar, relax_opt_scalar)
}

pub(crate) fn encode_optimal(
    state: &mut OptimalState,
    input: &[u8],
    output: &mut [u8],
    stop: &impl Stop,
) -> Result<usize, CompressionError> {
    stop.check()?;
    let header = (ENTROPY_TAG << 56) | (input.len() as u64);
    let mut writer = OutputWriter::new(output);
    writer.write_slice(&header.to_le_bytes())?;
    if input.len() <= SMALL {
        writer.write_slice(input)?;
        return Ok(writer.pos);
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
    if let Some(t) = X64V4Token::summon() {
        entropy_opt_v4(t, state, input, &mut writer, stop)?;
    } else if let Some(t) = X64V3Token::summon() {
        entropy_opt_v3(t, state, input, &mut writer, stop)?;
    } else {
        entropy_opt_scalar(state, input, &mut writer, stop)?;
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        feature = "simd",
        not(feature = "avx512")
    ))]
    if let Some(t) = X64V3Token::summon() {
        entropy_opt_v3(t, state, input, &mut writer, stop)?;
    } else {
        entropy_opt_scalar(state, input, &mut writer, stop)?;
    }
    #[cfg(all(target_arch = "aarch64", feature = "simd"))]
    if let Some(t) = NeonToken::summon() {
        entropy_opt_neon(t, state, input, &mut writer, stop)?;
    } else {
        entropy_opt_scalar(state, input, &mut writer, stop)?;
    }
    #[cfg(not(all(
        any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            target_arch = "aarch64"
        ),
        feature = "simd"
    )))]
    {
        entropy_opt_scalar(state, input, &mut writer, stop)?;
    }

    writer.write_slice(&input[..PREFIX])?;
    writer.write_slice(&input[input.len() - SUFFIX..])?;
    Ok(writer.pos)
}
