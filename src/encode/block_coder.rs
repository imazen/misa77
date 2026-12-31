//! Shared Entropy (`0x02`) block coder, cost-modelled price table, stream
//! analyser, and block serializer used by Levels 11 (`EntropyFast`),
//! 12 (`EntropyBalanced`), and 13 (`EntropyOptimal`).
//!
//! Algorithm derived from upstream misa77 v0.9.0 (`8d437fe4`),
//! `src/entropy/block_coder.h` and `src/compressor_zoo/entropy_optimal_cimpl.h`.
//! Copyright (c) 2026 Shreyas Ghildiyal. See `LICENSE-MIT`.

use alloc::boxed::Box;
use alloc::vec::Vec;

use super::{huffman, try_zeroed_box};
use crate::codebook;
use crate::encode::OutputWriter;
use crate::encode::simd_ops::log2_f64;
use crate::error::CompressionError;
use crate::header::{PREFIX, STREAMS};

pub(crate) const MIN_DIS: usize = PREFIX; // 32
pub(crate) const INITIAL_DIS: u32 = PREFIX as u32;
pub(crate) const MAX_LIT: usize = 15;
pub(crate) const MAX_MATCH_LEN: usize = 32;
pub(crate) const MIN_NEW_TOK_MATCH_LEN: usize = 3;
pub(crate) const RUN_TAB: usize = 30;
pub(crate) const LEN_TAB: usize = 128;
pub(crate) const ENC_WINDOW: u32 = (1u32 << 23) - 2;

pub(crate) const TK_REP: u8 = 0;
pub(crate) const TK_MO1: u8 = 1;
pub(crate) const TK_MO2: u8 = 2;
pub(crate) const TK_MO3: u8 = 3;
pub(crate) const TK_CNT: usize = 4;
pub(crate) const TK_LIT: u8 = 255;

pub(crate) const MODE_VANILLA: u8 = 0;
pub(crate) const MODE_SUB: u8 = 1;
pub(crate) const MODE_DELTA: u8 = 2;
pub(crate) const MODE_STORED: u8 = 4;

pub(crate) const PRICE_UNIT: u32 = 64;
pub(crate) const COST_INF: u32 = 0x3FFF_FFFF;
pub(crate) const FAR_DIS: u32 = 1u32 << 18;

const LAMBDA: u32 = 48;
const CYC_HUF: f64 = 1.15;
const HUF_SETUP: f64 = 1800.0;
const CYC_CMD: f64 = 8.0;
const CYC_FIRST: f64 = 1.3;
const CYC_MERGE: f64 = 0.5;
const CYC_FAR: f64 = 12.0;
const UNSEEN_BITS: f64 = 12.0;
const STORE_GAIN: f64 = 0.05;
const BLOCK_HEADER_SIZE: usize = 1 + 5 * 3 + 2; // 18 bytes
const CODED_SIZE_BYTES: usize = 3;

#[inline(always)]
pub(crate) const fn class_of(kind: u8) -> usize {
    if kind == TK_REP { 0 } else { 1 }
}

#[inline(always)]
pub(crate) const fn kind_of(dis: u32) -> u8 {
    TK_MO1
        + if dis > 255 + MIN_DIS as u32 { 1 } else { 0 }
        + if dis > 65_535 + MIN_DIS as u32 { 1 } else { 0 }
}

#[inline(always)]
pub(crate) const fn min_len(dis: u32) -> usize {
    MIN_NEW_TOK_MATCH_LEN + if dis > 65_535 + MIN_DIS as u32 { 1 } else { 0 }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Token {
    pub(crate) lits: u32,
    pub(crate) len: u32,
    pub(crate) dist: u32,
    pub(crate) kind: u8,
}

pub(crate) struct CmdLookup {
    pub(crate) lit: [u8; MAX_LIT + 1],
    pub(crate) match_only: [u8; MAX_MATCH_LEN + 1],
}

const fn build_cmd_lookup() -> CmdLookup {
    let mut lit = [0u8; MAX_LIT + 1];
    let mut match_only = [0u8; MAX_MATCH_LEN + 1];
    let mut c = 0usize;
    while c < codebook::FIRST_NEW as usize {
        let l = codebook::COMMAND_PACK[2 * c] as usize;
        let tot = codebook::COMMAND_PACK[2 * c + 1] as usize;
        let m = tot - l;
        if m == 0 && l <= MAX_LIT {
            lit[l] = c as u8;
        } else if l == 0 && m <= MAX_MATCH_LEN {
            match_only[m] = c as u8;
        }
        c += 1;
    }
    CmdLookup { lit, match_only }
}

pub(crate) static CMD_OF: CmdLookup = build_cmd_lookup();

#[inline]
fn time_price(cycles: f64) -> u32 {
    (cycles * (f64::from(LAMBDA) * 8.0 / 1000.0 * f64::from(PRICE_UNIT)) + 0.5) as u32
}

/// 1-byte-aligned tail fields of [`PriceTable`]:
/// `(sub, lit_first, match_first, carry_cmd)`.
type PriceTableBytes = (
    bool,                                  // 0: sub
    [u8; RUN_TAB + 1],                     // 1: lit_first
    [u8; LEN_TAB + 1],                     // 2: match_first
    [[[u8; LEN_TAB + 1]; RUN_TAB + 1]; 2], // 3: carry_cmd
);

/// Flat, contiguous, `bytemuck::Zeroable` backing storage for [`PriceTable`].
///
/// Packs the eight `[u32; 256]` lookup tables (`cmd`, `lit`, `o1`, `o2[0..2]`,
/// `o3[0..3]`) and scalar parameters (`f1`, `f2`, `merge`, `far`) at the front
/// of an arity-8 tuple so every field sits at the same contiguous byte offsets
/// as a flat struct while `bytemuck::allocation::try_zeroed_box` initializes
/// the entire ~51 KiB table on the heap with zero stack temporary, zero
/// `.rodata` static, zero proc-macros, and `#![forbid(unsafe_code)]`.
type PriceTableData = (
    [[u32; 256]; 8],    // 0: [cmd, lit, o1, o2[0], o2[1], o3[0], o3[1], o3[2]]
    [u32; 6],           // 1: [f1[0], f1[1], f2[0], f2[1], merge, far]
    [u32; RUN_TAB + 1], // 2: lit_price
    [u32; LEN_TAB + 1], // 3: match_price
    [[[u32; LEN_TAB + 1]; RUN_TAB + 1]; 2], // 4: carry_price
    [[u32; LEN_TAB + 1]; TK_CNT], // 5: token_cnt
    [u32; RUN_TAB + 1], // 6: run_extra
    PriceTableBytes,    // 7: (sub, lit_first, match_first, carry_cmd)
);

const PT_CMD: usize = 0;
const PT_LIT: usize = 1;
const PT_O1: usize = 2;
const PT_O2L: usize = 3;
const PT_O2H: usize = 4;
const PT_O3L: usize = 5;
const PT_O3M: usize = 6;
const PT_O3H: usize = 7;

const PT_F1_0: usize = 0;
const PT_F1_1: usize = 1;
const PT_F2_0: usize = 2;
const PT_F2_1: usize = 3;
const PT_MERGE: usize = 4;
const PT_FAR: usize = 5;

/// Modelled (ratio + decode time) price table for Entropy block parsing.
///
/// `carry_price[cls][run][len]` stores consecutive match lengths contiguously so
/// both L12 (`entropy_mid`) and L13 (`entropy_optimal`) can load 8- or 16-lane
/// SIMD vectors directly with zero transpose.
pub(crate) struct PriceTable(Box<[PriceTableData; 1]>);

#[cfg(feature = "std")]
static PRIOR: std::sync::OnceLock<PriceTable> = std::sync::OnceLock::new();

impl PriceTable {
    #[cfg(feature = "std")]
    fn try_boxed_copy(source: &PriceTableData) -> Result<Self, CompressionError> {
        let mut tables = Vec::new();
        tables
            .try_reserve_exact(1)
            .map_err(|_| CompressionError::AllocationFailed)?;
        // Copy directly from the borrowed table into the allocation without a stack temporary.
        tables.extend_from_slice(core::slice::from_ref(source));
        Box::<[PriceTableData; 1]>::try_from(tables.into_boxed_slice())
            .map(Self)
            .map_err(|_| CompressionError::AllocationFailed)
    }

    fn try_build_prior() -> Result<Self, CompressionError> {
        let mut table = Self(try_zeroed_box()?);
        table.0[0].compute_prior();
        Ok(table)
    }

    #[inline(never)]
    pub(crate) fn try_boxed_prior() -> Result<Self, CompressionError> {
        #[cfg(feature = "std")]
        {
            let prior = if let Some(prior) = PRIOR.get() {
                prior
            } else {
                let built = Self::try_build_prior()?;
                PRIOR.get_or_init(|| built)
            };
            Self::try_boxed_copy(&prior.0[0])
        }
        #[cfg(not(feature = "std"))]
        {
            Self::try_build_prior()
        }
    }
}

impl core::ops::Deref for PriceTable {
    type Target = PriceTableData;

    #[inline(always)]
    fn deref(&self) -> &PriceTableData {
        &self.0[0]
    }
}

impl core::ops::DerefMut for PriceTable {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut PriceTableData {
        &mut self.0[0]
    }
}

pub(crate) trait PriceTableOps {
    fn set_prior(&mut self);
    fn compute_prior(&mut self);
    fn set_from_streams(&mut self, p: &Streams, same_block: bool);
    fn build_splits(&mut self);
    fn build_run_extra(&mut self);
    fn cmd(&self) -> &[u32; 256];
    fn lit(&self) -> &[u32; 256];
    fn sub(&self) -> bool;
    fn run_extra(&self) -> &[u32; RUN_TAB + 1];
    fn carry_price(&self) -> &[[[u32; LEN_TAB + 1]; RUN_TAB + 1]; 2];
    fn lit_cmds_price(&self, r: usize) -> u32;
    fn match_cmds_price(&self, m: usize) -> u32;
    fn token_price(&self, kind: u8, len: usize, run: usize) -> u32;
    fn run_extra_price(&self, r: usize) -> u32;
    fn offset_price(&self, kind: u8, dis: u32) -> u32;
}

impl PriceTableOps for PriceTableData {
    #[inline(never)]
    fn set_prior(&mut self) {
        #[cfg(feature = "std")]
        if let Some(prior) = PRIOR.get() {
            core::slice::from_mut(self).copy_from_slice(&*prior.0);
            return;
        }
        self.compute_prior();
    }

    #[inline(never)]
    fn compute_prior(&mut self) {
        let d = &mut *self;
        let cmd_time = time_price(CYC_CMD + CYC_FIRST);
        for (c, slot) in d.0[PT_CMD].iter_mut().enumerate() {
            let is_r = c < codebook::FIRST_NEW as usize;
            let lit = usize::from(codebook::COMMAND_PACK[2 * c]);
            let len = usize::from(codebook::COMMAND_PACK[2 * c + 1]) - lit;
            let bits = (if is_r { 3.5 } else { 4.5 })
                + if lit != 0 {
                    1.5 + 1.2 * log2_f64(lit as f64)
                } else {
                    0.3
                }
                + if len != 0 {
                    0.8 + 1.3 * log2_f64(len as f64)
                } else {
                    0.0
                };
            *slot = (bits.min(13.0) * f64::from(PRICE_UNIT)) as u32 + cmd_time;
        }
        for table in &mut d.0[PT_LIT..] {
            table.fill(8 * PRICE_UNIT);
        }
        d.1[PT_F1_0] = PRICE_UNIT;
        d.1[PT_F1_1] = PRICE_UNIT;
        d.1[PT_F2_0] = PRICE_UNIT;
        d.1[PT_F2_1] = PRICE_UNIT;
        d.7.0 = false;
        d.1[PT_MERGE] = time_price(CYC_MERGE);
        d.1[PT_FAR] = time_price(CYC_FAR);
        for row in &mut d.5[..TK_CNT] {
            for (len, slot) in row.iter_mut().enumerate().take(LEN_TAB + 1) {
                *slot = u32::from((3..=12).contains(&len));
            }
        }
        self.build_splits();
        self.build_run_extra();
    }

    #[inline(never)]
    fn set_from_streams(&mut self, p: &Streams, same_block: bool) {
        let d = &mut *self;
        let pt = &*p.tables;
        let cc = &pt.1[C_CMD];
        let mut class_cnt = [0.0f64; 2];
        let mut lit_cnt = [[0.0f64; 16]; 2];
        let mut len_cnt = [[0.0f64; 33]; 2];
        let mut total = 0.0f64;
        for (c, &hist_c) in cc.0.iter().enumerate() {
            let cls = usize::from(c >= codebook::FIRST_NEW as usize);
            let lit = usize::from(codebook::COMMAND_PACK[2 * c]);
            let len = usize::from(codebook::COMMAND_PACK[2 * c + 1]) - lit;
            let h = f64::from(hist_c);
            class_cnt[cls] += h;
            lit_cnt[cls][lit] += h;
            len_cnt[cls][len] += h;
            total += h;
        }
        let cmd_time = time_price(CYC_CMD + CYC_HUF);
        for c in 0..256usize {
            let mut bits = f64::from(cc.1[c]);
            if cc.1[c] == 0 {
                if same_block {
                    bits = UNSEEN_BITS;
                } else {
                    let cls = usize::from(c >= codebook::FIRST_NEW as usize);
                    let lit = usize::from(codebook::COMMAND_PACK[2 * c]);
                    let len = usize::from(codebook::COMMAND_PACK[2 * c + 1]) - lit;
                    let est = log2_f64((total + 1.0) / (class_cnt[cls] + 0.5))
                        + log2_f64((class_cnt[cls] + 1.0) / (lit_cnt[cls][lit] + 0.5))
                        + log2_f64((class_cnt[cls] + 1.0) / (len_cnt[cls][len] + 0.5))
                        + 1.0;
                    bits = est.clamp(2.0, UNSEEN_BITS);
                }
            }
            d.0[PT_CMD][c] = (bits * f64::from(PRICE_UNIT)) as u32 + cmd_time;
        }

        d.7.0 = p.sub;
        byte_prices(
            &pt.1[if p.sub { C_LIT_SUB } else { C_LIT }],
            &mut d.0[PT_LIT],
        );
        byte_prices(&pt.1[C_O1], &mut d.0[PT_O1]);
        byte_prices(&pt.1[C_O2L], &mut d.0[PT_O2L]);
        byte_prices(&pt.1[C_O2H], &mut d.0[PT_O2H]);
        byte_prices(&pt.1[C_O3L], &mut d.0[PT_O3L]);
        byte_prices(&pt.1[C_O3M], &mut d.0[PT_O3M]);
        byte_prices(&pt.1[C_O3H], &mut d.0[PT_O3H]);
        let f1_p = flag_price(&pt.1[C_F1], p.f1.len());
        let f2_p = flag_price(&pt.1[C_F2], p.f2.len());
        d.1[PT_F1_0] = f1_p;
        d.1[PT_F1_1] = f1_p;
        d.1[PT_F2_0] = f2_p;
        d.1[PT_F2_1] = f2_p;
        d.1[PT_MERGE] = time_price(CYC_MERGE);
        d.1[PT_FAR] = time_price(CYC_FAR);
        d.5.copy_from_slice(&pt.0);
        self.build_splits();
        self.build_run_extra();
    }

    #[inline(never)]
    fn build_splits(&mut self) {
        let d = self;
        let cmd = &d.0[PT_CMD];
        let lit_price = &mut d.2;
        let lit_first = &mut d.7.1;
        let match_price = &mut d.3;
        let match_first = &mut d.7.2;
        let carry_price = &mut d.4;
        let carry_cmd = &mut d.7.3;

        lit_price[0] = 0;
        lit_first[0] = 0;
        for r in 1..=RUN_TAB {
            let mut best = COST_INF;
            let mut best_j = 0u8;
            for j in 1..=r.min(MAX_LIT) {
                let p = lit_price[r - j].saturating_add(cmd[usize::from(CMD_OF.lit[j])]);
                if p < best {
                    best = p;
                    best_j = j as u8;
                }
            }
            lit_price[r] = best;
            lit_first[r] = best_j;
        }

        match_price[0] = 0;
        match_first[0] = 0;
        for m in 1..=LEN_TAB {
            let mut best = COST_INF;
            let mut best_j = 0u8;
            for j in 1..=m.min(MAX_MATCH_LEN) {
                let p = match_price[m - j].saturating_add(cmd[usize::from(CMD_OF.match_only[j])]);
                if p < best {
                    best = p;
                    best_j = j as u8;
                }
            }
            match_price[m] = best;
            match_first[m] = best_j;
        }

        for cls in 0..2usize {
            let mut tail_price = [[COST_INF; LEN_TAB + 1]; MAX_LIT + 1];
            let mut tail_cmd = [[0u8; LEN_TAB + 1]; MAX_LIT + 1];
            let (c_lo, c_hi) = if cls == 0 {
                (0usize, codebook::FIRST_NEW as usize)
            } else {
                (codebook::FIRST_NEW as usize, 256usize)
            };
            for (c, &cc) in cmd.iter().enumerate().take(c_hi).skip(c_lo) {
                let e_lit = usize::from(codebook::COMMAND_PACK[2 * c]);
                let e_len = usize::from(codebook::COMMAND_PACK[2 * c + 1]) - e_lit;
                if e_len == 0 {
                    continue;
                }
                for len in e_len..=LEN_TAB {
                    let price = cc.saturating_add(match_price[len - e_len]);
                    if price < tail_price[e_lit][len] {
                        tail_price[e_lit][len] = price;
                        tail_cmd[e_lit][len] = c as u8;
                    }
                }
            }

            for run in 0..=RUN_TAB {
                let cp = &mut carry_price[cls][run];
                let cc = &mut carry_cmd[cls][run];
                cp.fill(COST_INF);
                cc.fill(0);
                for a in 0..=run.min(MAX_LIT) {
                    let lp = lit_price[run - a];
                    let tp_row = &tail_price[a];
                    let tc_row = &tail_cmd[a];
                    for len in 1..=LEN_TAB {
                        let tp = tp_row[len];
                        if tp >= COST_INF {
                            continue;
                        }
                        let price = tp.saturating_add(lp);
                        let c = tc_row[len];
                        let best = cp[len];
                        if price < best || (price == best && c < cc[len]) {
                            cp[len] = price;
                            cc[len] = c;
                        }
                    }
                }
            }
        }
    }

    #[inline(never)]
    fn build_run_extra(&mut self) {
        let d = self;
        let run_extra = &mut d.6;
        let carry_price = &d.4;
        let token_cnt = &d.5;

        run_extra.fill(0);
        let mut extras = [0i64; RUN_TAB + 1];
        let mut total = 0u64;
        for (kind, kind_cnts) in token_cnt.iter().enumerate().take(TK_CNT) {
            let cls = class_of(kind as u8);
            for (len, &cnt) in kind_cnts.iter().enumerate().take(LEN_TAB + 1).skip(1) {
                if cnt == 0 {
                    continue;
                }
                let p0 = carry_price[cls][0][len];
                if p0 >= COST_INF {
                    continue;
                }
                total += u64::from(cnt);
                let cnt_i = i64::from(cnt);
                let p0_i = i64::from(p0);
                for (r, slot) in extras.iter_mut().enumerate().skip(1) {
                    let pr = carry_price[cls][r][len];
                    *slot += cnt_i * (i64::from(pr) - p0_i);
                }
            }
        }
        for (dst, &extra) in run_extra[1..].iter_mut().zip(&extras[1..]) {
            if extra > 0 {
                *dst = (extra as u64).checked_div(total).unwrap_or(0) as u32;
            }
        }
    }

    #[inline(always)]
    fn cmd(&self) -> &[u32; 256] {
        &self.0[PT_CMD]
    }

    #[inline(always)]
    fn lit(&self) -> &[u32; 256] {
        &self.0[PT_LIT]
    }

    #[inline(always)]
    fn sub(&self) -> bool {
        self.7.0
    }

    #[inline(always)]
    fn run_extra(&self) -> &[u32; RUN_TAB + 1] {
        &self.6
    }

    #[inline(always)]
    fn carry_price(&self) -> &[[[u32; LEN_TAB + 1]; RUN_TAB + 1]; 2] {
        &self.4
    }

    #[inline(always)]
    fn lit_cmds_price(&self, r: usize) -> u32 {
        if r <= RUN_TAB {
            return self.2[r];
        }
        let q = (r - (MAX_LIT + 1)) / MAX_LIT;
        self.2[r - MAX_LIT * q] + (q as u32) * self.0[PT_CMD][usize::from(CMD_OF.lit[MAX_LIT])]
    }

    #[inline(always)]
    fn match_cmds_price(&self, m: usize) -> u32 {
        if m <= LEN_TAB {
            return self.3[m];
        }
        let q = (m - (LEN_TAB - MAX_MATCH_LEN) - 1) / MAX_MATCH_LEN;
        self.3[m - MAX_MATCH_LEN * q]
            + (q as u32) * self.0[PT_CMD][usize::from(CMD_OF.match_only[MAX_MATCH_LEN])]
    }

    #[inline(always)]
    fn token_price(&self, kind: u8, len: usize, run: usize) -> u32 {
        let cls = class_of(kind);
        if len <= LEN_TAB && run <= RUN_TAB {
            return self.4[cls][run][len];
        }
        let len_t = len.min(LEN_TAB);
        let run_t = run.min(RUN_TAB);
        if self.4[cls][run_t][len_t] >= COST_INF {
            return COST_INF;
        }
        let c = usize::from(self.7.3[cls][run_t][len_t]);
        let c_lit = usize::from(codebook::COMMAND_PACK[2 * c]);
        let c_len = usize::from(codebook::COMMAND_PACK[2 * c + 1]) - c_lit;
        self.0[PT_CMD][c] + self.lit_cmds_price(run - c_lit) + self.match_cmds_price(len - c_len)
    }

    #[inline(always)]
    fn run_extra_price(&self, r: usize) -> u32 {
        if r <= RUN_TAB {
            return self.6[r];
        }
        let q = (r - (MAX_LIT + 1)) / MAX_LIT;
        self.6[r - MAX_LIT * q] + (q as u32) * self.0[PT_CMD][usize::from(CMD_OF.lit[MAX_LIT])]
    }

    #[inline(always)]
    fn offset_price(&self, kind: u8, dis: u32) -> u32 {
        let off = (dis - MIN_DIS as u32) as usize;
        let time = self.1[PT_MERGE] + if dis > FAR_DIS { self.1[PT_FAR] } else { 0 };
        if kind == TK_MO1 {
            self.0[PT_O1][off] + self.1[PT_F1_0] + time
        } else if kind == TK_MO2 {
            self.0[PT_O2L][off & 255]
                + self.0[PT_O2H][off >> 8]
                + self.1[PT_F1_1]
                + self.1[PT_F2_0]
                + time
        } else {
            self.0[PT_O3L][off & 255]
                + self.0[PT_O3M][(off >> 8) & 255]
                + self.0[PT_O3H][off >> 16]
                + self.1[PT_F1_1]
                + self.1[PT_F2_1]
                + time
        }
    }
}

fn byte_prices(c: &StreamCodeData, out: &mut [u32; 256]) {
    let huf_t = time_price(CYC_HUF);
    if !c.2 {
        out.fill(8 * PRICE_UNIT);
    } else {
        for (a, slot) in out.iter_mut().enumerate() {
            let bits = if c.1[a] != 0 {
                f64::from(c.1[a])
            } else {
                UNSEEN_BITS
            };
            *slot = (bits * f64::from(PRICE_UNIT)) as u32 + huf_t;
        }
    }
}

fn flag_price(c: &StreamCodeData, flag_cnt: usize) -> u32 {
    let mut bits = 1.0f64;
    if c.2 && flag_cnt != 0 {
        bits = (8.0 * (c.3 as f64) / (flag_cnt as f64)).min(1.0);
    }
    (bits * f64::from(PRICE_UNIT)) as u32
}

pub(crate) const C_CMD: usize = 0;
pub(crate) const C_LIT: usize = 1;
pub(crate) const C_LIT_SUB: usize = 2;
pub(crate) const C_O1: usize = 3;
pub(crate) const C_O2L: usize = 4;
pub(crate) const C_O2H: usize = 5;
pub(crate) const C_O3L: usize = 6;
pub(crate) const C_O3M: usize = 7;
pub(crate) const C_O3H: usize = 8;
pub(crate) const C_F1: usize = 9;
pub(crate) const C_F2: usize = 10;
pub(crate) const C_CNT: usize = 11;

/// Per-substream Huffman analysis: `(hist, len, huffman, size, cost)`.
type StreamCodeData = ([u32; 256], [u8; 256], bool, usize, f64);

/// Contiguous `Zeroable` heap storage for a `Streams` instance's fixed tables:
/// `(token_cnt, code)`.
type StreamsTables = ([[u32; LEN_TAB + 1]; TK_CNT], [StreamCodeData; C_CNT]);

/// All LZ byte streams for one Entropy block plus their Huffman analysis.
pub(crate) struct Streams {
    pub(crate) cmd: Vec<u8>,
    pub(crate) lit: [Vec<u8>; 2],
    pub(crate) o1: Vec<u8>,
    pub(crate) o2: [Vec<u8>; 2],
    pub(crate) o3: [Vec<u8>; 3],
    pub(crate) f1: Vec<u8>,
    pub(crate) f2: Vec<u8>,
    pub(crate) f1_bits: Vec<u8>,
    pub(crate) f2_bits: Vec<u8>,
    tables: Box<StreamsTables>,
    pub(crate) sub: bool,
}

impl Streams {
    pub(crate) fn try_new() -> Result<Self, CompressionError> {
        Ok(Self {
            cmd: Vec::new(),
            lit: [Vec::new(), Vec::new()],
            o1: Vec::new(),
            o2: [Vec::new(), Vec::new()],
            o3: [Vec::new(), Vec::new(), Vec::new()],
            f1: Vec::new(),
            f2: Vec::new(),
            f1_bits: Vec::new(),
            f2_bits: Vec::new(),
            tables: try_zeroed_box()?,
            sub: false,
        })
    }

    pub(crate) fn clear(&mut self) {
        self.cmd.clear();
        self.lit[0].clear();
        self.lit[1].clear();
        self.o1.clear();
        self.o2[0].clear();
        self.o2[1].clear();
        self.o3[0].clear();
        self.o3[1].clear();
        self.o3[2].clear();
        self.f1.clear();
        self.f2.clear();
        self.f1_bits.clear();
        self.f2_bits.clear();
        self.tables.0.fill([0; LEN_TAB + 1]);
        self.sub = false;
    }

    #[inline]
    pub(crate) fn coded_slice(&self, id: usize) -> &[u8] {
        match id {
            C_CMD => &self.cmd,
            C_LIT => &self.lit[0],
            C_LIT_SUB => &self.lit[1],
            C_O1 => &self.o1,
            C_O2L => &self.o2[0],
            C_O2H => &self.o2[1],
            C_O3L => &self.o3[0],
            C_O3M => &self.o3[1],
            C_O3H => &self.o3[2],
            C_F1 => &self.f1_bits,
            _ => &self.f2_bits,
        }
    }

    #[inline]
    pub(crate) fn code_id_of(&self, s: usize) -> usize {
        const MAP: [usize; STREAMS] = [
            C_CMD, C_LIT, C_O1, C_O2L, C_O2H, C_O3L, C_O3M, C_O3H, C_F1, C_F2,
        ];
        if s == 1 && self.sub {
            C_LIT_SUB
        } else {
            MAP[s]
        }
    }

    /// Converts LZ `tokens` over `text[block_offset..block_offset + block_len]`
    /// into command, literal (plain & SUB), offset, and flag byte streams.
    /// Returns the repeat distance active at the end of the block.
    #[inline(never)]
    pub(crate) fn emit(
        &mut self,
        text: &[u8],
        block_offset: usize,
        tokens: &[Token],
        prices: &PriceTableData,
        start_rep: u32,
    ) -> u32 {
        self.clear();
        let lit_first = &prices.7.1;
        let match_first = &prices.7.2;
        let carry_cmd = &prices.7.3;
        let token_cnt = &mut self.tables.0;
        let mut rep_now = start_rep;
        let mut v = block_offset;

        macro_rules! put_lit_cmds {
            ($run_in:expr) => {{
                let mut run: usize = $run_in;
                while run > RUN_TAB {
                    self.cmd.push(CMD_OF.lit[MAX_LIT]);
                    run -= MAX_LIT;
                }
                while run > 0 {
                    let j = usize::from(lit_first[run]);
                    self.cmd.push(CMD_OF.lit[j]);
                    run -= j;
                }
            }};
        }

        macro_rules! put_match_cmds {
            ($rest_in:expr) => {{
                let mut rest: usize = $rest_in;
                while rest > LEN_TAB {
                    self.cmd.push(CMD_OF.match_only[MAX_MATCH_LEN]);
                    rest -= MAX_MATCH_LEN;
                }
                while rest > 0 {
                    let j = usize::from(match_first[rest]);
                    self.cmd.push(CMD_OF.match_only[j]);
                    rest -= j;
                }
            }};
        }

        for t in tokens {
            let lits = t.lits as usize;
            let ru = rep_now as usize;
            for i in 0..lits {
                let b = text[v + i];
                self.lit[0].push(b);
                self.lit[1].push(b.wrapping_sub(text[v + i - ru]));
            }
            v += lits;

            if t.len == 0 {
                put_lit_cmds!(lits);
                break;
            }

            let tlen = t.len as usize;
            let len_t = tlen.min(LEN_TAB);
            let run_t = lits.min(RUN_TAB);
            let c = usize::from(carry_cmd[class_of(t.kind)][run_t][len_t]);
            let c_lit = usize::from(codebook::COMMAND_PACK[2 * c]);
            let c_len = usize::from(codebook::COMMAND_PACK[2 * c + 1]) - c_lit;
            put_lit_cmds!(lits - c_lit);
            self.cmd.push(c as u8);

            let dis = t.dist;
            let off = dis - MIN_DIS as u32;
            match t.kind {
                TK_MO1 => {
                    self.o1.push(off as u8);
                    self.f1.push(0);
                    rep_now = dis;
                }
                TK_MO2 => {
                    self.o2[0].push(off as u8);
                    self.o2[1].push((off >> 8) as u8);
                    self.f1.push(1);
                    self.f2.push(0);
                    rep_now = dis;
                }
                TK_MO3 => {
                    self.o3[0].push(off as u8);
                    self.o3[1].push((off >> 8) as u8);
                    self.o3[2].push((off >> 16) as u8);
                    self.f1.push(1);
                    self.f2.push(1);
                    rep_now = dis;
                }
                _ => {}
            }

            put_match_cmds!(tlen - c_len);
            token_cnt[usize::from(t.kind)][len_t] += 1;
            v += tlen;
        }
        rep_now
    }

    /// Computes histograms, optimal Huffman lengths, raw-vs-Huffman choice per
    /// stream, and plain-vs-SUB choice.
    #[inline(never)]
    pub(crate) fn analyse(&mut self) {
        pack_flags(&self.f1, &mut self.f1_bits);
        pack_flags(&self.f2, &mut self.f2_bits);

        for id in 0..C_CNT {
            let mut hist = [0u32; 256];
            let mut len = [0u8; 256];
            let (n, coded_opt) = {
                let s = self.coded_slice(id);
                histogram(s, &mut hist);
                huffman::code_lengths(&hist, &mut len);
                (s.len(), huffman::coded_size(s, &len))
            };
            let mut huffman_on = false;
            let mut size = n;
            let mut cost = n as f64;
            if let Some(coded) = coded_opt {
                let coded_cost = (coded as f64)
                    + f64::from(LAMBDA) * (CYC_HUF * (n as f64) + HUF_SETUP) / 1000.0;
                if coded_cost < cost {
                    huffman_on = true;
                    size = coded;
                    cost = coded_cost;
                }
            }
            let entry = &mut self.tables.1[id];
            entry.0.copy_from_slice(&hist);
            entry.1.copy_from_slice(&len);
            entry.2 = huffman_on;
            entry.3 = size;
            entry.4 = cost;
        }

        self.sub = self.tables.1[C_LIT_SUB].4 < self.tables.1[C_LIT].4;
    }

    pub(crate) fn block_bytes(&self, stride_cnt: usize) -> usize {
        let code = &self.tables.1;
        let mut size = BLOCK_HEADER_SIZE + stride_cnt;
        for s in 0..STREAMS {
            let c = &code[self.code_id_of(s)];
            size += c.3 + if c.2 { CODED_SIZE_BYTES } else { 0 };
        }
        size
    }

    /// Serializes the analysed block into `buf` (cleared first), or returns `None`
    /// if a stored raw block is strictly smaller / doesn't meet `STORE_GAIN`.
    #[inline(never)]
    pub(crate) fn write_block_or_store(
        &self,
        raw_block: &[u8],
        strides: &[u8],
        buf: &mut Vec<u8>,
        writer: &mut OutputWriter<'_>,
    ) -> Result<bool, CompressionError> {
        let len = raw_block.len();
        let size = self.block_bytes(strides.len());
        if size > len || ((len + 1 - size) as f64) < STORE_GAIN * (len as f64) {
            writer.write_byte(MODE_STORED)?;
            writer.write_slice(raw_block)?;
            return Ok(false);
        }

        let code = &self.tables.1;
        buf.clear();
        buf.reserve(size + 16);
        let mut coded = 0u16;
        for s in 0..STREAMS {
            if code[self.code_id_of(s)].2 {
                coded |= 1u16 << s;
            }
        }
        let mode = (if self.sub { MODE_SUB } else { MODE_VANILLA })
            | (if strides.is_empty() {
                MODE_VANILLA
            } else {
                MODE_DELTA
            });
        buf.push(mode);
        for cnt in [
            self.cmd.len(),
            self.lit[0].len(),
            self.o1.len(),
            self.o2[0].len(),
            self.o3[0].len(),
        ] {
            let b = (cnt as u32).to_le_bytes();
            buf.extend_from_slice(&b[..3]);
        }
        buf.extend_from_slice(&coded.to_le_bytes());
        buf.extend_from_slice(strides);
        for s in 0..STREAMS {
            let c = &code[self.code_id_of(s)];
            if c.2 {
                let b = (c.3 as u32).to_le_bytes();
                buf.extend_from_slice(&b[..3]);
            }
        }
        for s in 0..STREAMS {
            let id = self.code_id_of(s);
            let data = self.coded_slice(id);
            let c = &code[id];
            if c.2 {
                huffman::encode_with_lengths(data, &c.1, buf);
            } else {
                buf.extend_from_slice(data);
            }
        }
        writer.write_slice(buf)?;
        Ok(true)
    }
}

/// 4-way unrolled byte histogram avoiding repeated-byte store-to-load stalls.
#[inline]
pub(crate) fn histogram(v: &[u8], hist: &mut [u32; 256]) {
    let mut t0 = [0u32; 256];
    let mut t1 = [0u32; 256];
    let mut t2 = [0u32; 256];
    let mut t3 = [0u32; 256];
    let (chunks, rem) = v.as_chunks::<4>();
    for &[a, b, c, d] in chunks {
        t0[usize::from(a)] += 1;
        t1[usize::from(b)] += 1;
        t2[usize::from(c)] += 1;
        t3[usize::from(d)] += 1;
    }
    for &b in rem {
        t0[usize::from(b)] += 1;
    }
    for a in 0..256 {
        hist[a] = t0[a] + t1[a] + t2[a] + t3[a];
    }
}

#[inline]
pub(crate) fn pack_flags(flags: &[u8], out: &mut Vec<u8>) {
    out.clear();
    let n = flags.len().div_ceil(8);
    out.resize(n, 0);
    for (i, &f) in flags.iter().enumerate() {
        out[i >> 3] |= f << (i & 7);
    }
}
