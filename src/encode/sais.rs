//! Safe pure-Rust SAIS suffix array (`Sais`) and 3-level rank bitset (`Liveset`).
//!
//! Shared by the optimal Light (level 5) and optimal Heavy (level 6) encoders.
//! Algorithm derived from upstream misa77 v0.9.0 (`8d437fe4`),
//! `src/suffix/sais.h`, `light_optimal_cimpl.h`, and `heavy_optimal_cimpl.h`.
//! Copyright (c) 2026 Shreyas Ghildiyal. See `LICENSE-MIT`.

use alloc::vec::Vec;
use enough::Stop;

use crate::error::CompressionError;

const EMP: i32 = -1;

/// Reusable SA-IS suffix array + inverse rank builder (`#![forbid(unsafe_code)]`).
#[derive(Default)]
pub(crate) struct Sais {
    s32: Vec<i32>,
    st_pool: Vec<u32>,
    cnt_pool: Vec<u32>,
    lms_pool: Vec<u32>,
    nm: Vec<i32>,
    bkt: Vec<u32>,
}

impl Sais {
    /// Builds suffix array `sa` and inverse `rank` over `s` (`sa.len() == rank.len() == s.len()`).
    pub(crate) fn build_with_rank(
        &mut self,
        s: &[u8],
        sa: &mut [i32],
        rank: &mut [i32],
        stop: &impl Stop,
    ) -> Result<(), CompressionError> {
        let n = s.len();
        if n == 0 {
            return Ok(());
        }
        stop.check()?;
        if self.s32.len() < n {
            self.s32.resize(n, 0);
        }
        let mut mn = u8::MAX;
        let mut mx = 0u8;
        for &b in s {
            if b < mn {
                mn = b;
            }
            if b > mx {
                mx = b;
            }
        }
        for (dst, &b) in self.s32[..n].iter_mut().zip(s.iter()) {
            *dst = i32::from(b - mn);
        }
        let k = usize::from(mx - mn) + 1;
        // Take s32 out temporarily so `core` can mutably borrow `self` pools without aliasing.
        let root_s = core::mem::take(&mut self.s32);
        let res = self.core(&root_s[..n], sa, k, 0, 0, 0, stop);
        self.s32 = root_s;
        res?;

        for (i, &pos) in sa.iter().enumerate() {
            if (i & 16_383) == 0 {
                stop.check()?;
            }
            rank[pos as usize] = i as i32;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn core(
        &mut self,
        s: &[i32],
        sa: &mut [i32],
        k: usize,
        st_off: usize,
        cnt_off: usize,
        lms_off: usize,
        stop: &impl Stop,
    ) -> Result<(), CompressionError> {
        let n = s.len();
        if n == 0 {
            return Ok(());
        }
        if n == 1 {
            sa[0] = 0;
            return Ok(());
        }
        stop.check()?;

        if self.st_pool.len() < st_off + n {
            self.st_pool.resize(st_off + n, 0);
        }
        if self.cnt_pool.len() < cnt_off + k + 1 {
            self.cnt_pool.resize(cnt_off + k + 1, 0);
        }
        if self.lms_pool.len() < lms_off + n / 2 + 1 {
            self.lms_pool.resize(lms_off + n / 2 + 1, 0);
        }
        if self.bkt.len() < k + 1 {
            self.bkt.resize(k + 1, 0);
        }
        if self.nm.len() < n.div_ceil(2) {
            self.nm.resize(n.div_ceil(2), 0);
        }

        // Classify L/S types, compute bucket prefix sums, collect LMS indices (in reverse text order).
        let lcnt = {
            let st = &mut self.st_pool[st_off..st_off + n];
            let cnt = &mut self.cnt_pool[cnt_off..cnt_off + k + 1];
            let lms = &mut self.lms_pool[lms_off..lms_off + n / 2 + 1];
            cnt.fill(0);
            let last = s[n - 1] as usize;
            st[n - 1] = (last as u32) << 1;
            cnt[last] += 1;

            let mut lcnt = 0usize;
            let mut t = 0u32;
            for i in (0..n - 1).rev() {
                let si = s[i];
                let si1 = s[i + 1];
                cnt[si as usize] += 1;
                let tn = t;
                t = if si < si1 {
                    1
                } else if si > si1 {
                    0
                } else {
                    t
                };
                st[i] = ((si as u32) << 1) | t;
                lms[lcnt] = (i + 1) as u32;
                lcnt += (tn & (t ^ 1)) as usize;
            }
            let mut acc = 0u32;
            for slot in cnt.iter_mut() {
                let x = *slot;
                *slot = acc;
                acc += x;
            }
            lcnt
        };

        // Stage 1: induce and sort LMS substrings.
        sa.fill(EMP);
        if lcnt == 0 {
            Self::induce(
                &self.st_pool[st_off..st_off + n],
                &self.cnt_pool[cnt_off..cnt_off + k + 1],
                &mut self.bkt[..k + 1],
                sa,
            );
            return Ok(());
        }

        {
            let st = &self.st_pool[st_off..st_off + n];
            let cnt = &self.cnt_pool[cnt_off..cnt_off + k + 1];
            let lms = &self.lms_pool[lms_off..lms_off + lcnt];
            let bk = &mut self.bkt[..k + 1];
            bk.copy_from_slice(cnt);
            for &idx in lms {
                let b = (st[idx as usize] >> 1) as usize + 1;
                bk[b] -= 1;
                sa[bk[b] as usize] = idx as i32;
            }
            Self::induce(st, cnt, bk, sa);
        }

        // Compact sorted LMS positions into `sa[..lcnt]`.
        {
            let st = &self.st_pool[st_off..st_off + n];
            let mut w = 0usize;
            for i in 0..n {
                let j = sa[i];
                if j > 0 {
                    let ju = j as usize;
                    if (st[ju] & 1) != 0 && (st[ju - 1] & 1) == 0 {
                        sa[w] = j;
                        w += 1;
                    }
                }
            }
        }

        // Name sorted LMS substrings.
        let label = {
            let st = &self.st_pool[st_off..st_off + n];
            let names = &mut self.nm;
            let mut prev = sa[0] as usize;
            let mut label = 1usize;
            names[prev >> 1] = 0;
            for &cur_i32 in &sa[1..lcnt] {
                let cur = cur_i32 as usize;
                let mut eq = true;
                let mut d = 0usize;
                loop {
                    let px = prev + d;
                    let qx = cur + d;
                    if px == n || qx == n || st[px] != st[qx] {
                        eq = false;
                        break;
                    }
                    if d > 0 {
                        let pe = (st[px] & 1) != 0 && (st[px - 1] & 1) == 0;
                        let qe = (st[qx] & 1) != 0 && (st[qx - 1] & 1) == 0;
                        if pe && qe {
                            break;
                        }
                        if pe != qe {
                            eq = false;
                            break;
                        }
                    }
                    d += 1;
                }
                if !eq {
                    label += 1;
                }
                names[cur >> 1] = (label - 1) as i32;
                prev = cur;
            }
            label
        };

        // Build reduced string at `sa[n - lcnt..n]` in text order (`lms` reversed).
        {
            let lms = &self.lms_pool[lms_off..lms_off + lcnt];
            let names = &self.nm;
            let rs_start = n - lcnt;
            for i in 0..lcnt {
                sa[rs_start + i] = names[(lms[lcnt - 1 - i] as usize) >> 1];
            }
        }

        if label < lcnt {
            // Disjoint split: `sa[..lcnt]` is the output SA of the reduced string `sa[n - lcnt..n]`.
            let (sa_lo, rest) = sa.split_at_mut(n - lcnt);
            self.core(
                rest,
                &mut sa_lo[..lcnt],
                label,
                st_off + n,
                cnt_off + k + 1,
                lms_off + n / 2 + 1,
                stop,
            )?;
        } else {
            let rs_start = n - lcnt;
            for i in 0..lcnt {
                let sym = sa[rs_start + i] as usize;
                sa[sym] = i as i32;
            }
        }

        // Final induction.
        sa[lcnt..n].fill(EMP);
        let st = &self.st_pool[st_off..st_off + n];
        let cnt = &self.cnt_pool[cnt_off..cnt_off + k + 1];
        let lms = &self.lms_pool[lms_off..lms_off + lcnt];
        let bk = &mut self.bkt[..k + 1];
        bk.copy_from_slice(cnt);
        for i in (0..lcnt).rev() {
            let j = lms[lcnt - 1 - (sa[i] as usize)] as i32;
            sa[i] = EMP;
            let b = (st[j as usize] >> 1) as usize + 1;
            bk[b] -= 1;
            sa[bk[b] as usize] = j;
        }
        Self::induce(st, cnt, bk, sa);
        Ok(())
    }

    #[inline(always)]
    fn induce(st: &[u32], cnt: &[u32], bk: &mut [u32], sa: &mut [i32]) {
        let n = st.len();
        // Induce L-type suffixes left to right.
        bk.copy_from_slice(cnt);
        let last_b = (st[n - 1] >> 1) as usize;
        let p = bk[last_b] as usize;
        bk[last_b] += 1;
        sa[p] = (n - 1) as i32;
        for i in 0..n {
            let j = sa[i];
            if j > 0 {
                let v = st[(j - 1) as usize];
                if (v & 1) == 0 {
                    let b = (v >> 1) as usize;
                    let slot = bk[b] as usize;
                    bk[b] += 1;
                    sa[slot] = j - 1;
                }
            }
        }
        // Induce S-type suffixes right to left.
        bk.copy_from_slice(cnt);
        for i in (0..n).rev() {
            let j = sa[i];
            if j > 0 {
                let v = st[(j - 1) as usize];
                if (v & 1) != 0 {
                    let b = (v >> 1) as usize + 1;
                    bk[b] -= 1;
                    sa[bk[b] as usize] = j - 1;
                }
            }
        }
    }
}

/// 3-level hierarchical bitset supporting O(1) set/clear/predecessor/successor
/// over up to `64^3 = 262,144` (and multi-word top level for `>262K`) suffix ranks.
#[derive(Default)]
pub(crate) struct Liveset {
    pub(crate) l0: Vec<u64>,
    pub(crate) l1: Vec<u64>,
    pub(crate) l2: Vec<u64>,
}

impl Liveset {
    /// Finishes `l1` and `l2` summary levels after `l0` has been populated.
    #[inline]
    pub(crate) fn finish_levels(&mut self) {
        self.l1.clear();
        self.l1.resize(self.l0.len().div_ceil(64), 0);
        self.l2.clear();
        self.l2.resize(self.l1.len().div_ceil(64), 0);
        for (w, &bits) in self.l0.iter().enumerate() {
            if bits != 0 {
                self.l1[w >> 6] |= 1u64 << (w & 63);
            }
        }
        for (w, &bits) in self.l1.iter().enumerate() {
            if bits != 0 {
                self.l2[w >> 6] |= 1u64 << (w & 63);
            }
        }
    }

    #[inline(always)]
    pub(crate) fn set(&mut self, i: usize) {
        self.l0[i >> 6] |= 1u64 << (i & 63);
        self.l1[i >> 12] |= 1u64 << ((i >> 6) & 63);
        self.l2[i >> 18] |= 1u64 << ((i >> 12) & 63);
    }

    #[inline(always)]
    pub(crate) fn clear(&mut self, i: usize) {
        let w0 = i >> 6;
        self.l0[w0] &= !(1u64 << (i & 63));
        if self.l0[w0] == 0 {
            let w1 = i >> 12;
            self.l1[w1] &= !(1u64 << ((i >> 6) & 63));
            if self.l1[w1] == 0 {
                self.l2[i >> 18] &= !(1u64 << ((i >> 12) & 63));
            }
        }
    }

    /// Largest live index `< i`, or `None`.
    #[inline(always)]
    pub(crate) fn prev(&self, i: usize) -> Option<usize> {
        let w = i >> 6;
        let rem = i & 63;
        let mask = if rem != 0 { (1u64 << rem) - 1 } else { 0 };
        let v = self.l0[w] & mask;
        if v != 0 {
            return Some((w << 6) + 63 - v.leading_zeros() as usize);
        }
        let w1 = w >> 6;
        let rem1 = w & 63;
        let m1 = if rem1 != 0 { (1u64 << rem1) - 1 } else { 0 };
        let v1 = self.l1[w1] & m1;
        if v1 != 0 {
            let bw = (w1 << 6) + 63 - v1.leading_zeros() as usize;
            return Some((bw << 6) + 63 - self.l0[bw].leading_zeros() as usize);
        }
        let w2 = w1 >> 6;
        let rem2 = w1 & 63;
        let m2 = if rem2 != 0 { (1u64 << rem2) - 1 } else { 0 };
        for t in (0..=w2).rev() {
            let v2 = self.l2[t] & if t == w2 { m2 } else { u64::MAX };
            if v2 == 0 {
                continue;
            }
            let a = (t << 6) + 63 - v2.leading_zeros() as usize;
            let b = (a << 6) + 63 - self.l1[a].leading_zeros() as usize;
            return Some((b << 6) + 63 - self.l0[b].leading_zeros() as usize);
        }
        None
    }

    /// Smallest live index `> i`, or `None`.
    #[inline(always)]
    pub(crate) fn next(&self, i: usize) -> Option<usize> {
        let w = i >> 6;
        let rem = i & 63;
        let mask = if rem == 63 { 0 } else { !((2u64 << rem) - 1) };
        let v = self.l0[w] & mask;
        if v != 0 {
            return Some((w << 6) + v.trailing_zeros() as usize);
        }
        let w1 = w >> 6;
        let rem1 = w & 63;
        let m1 = if rem1 == 63 { 0 } else { !((2u64 << rem1) - 1) };
        let v1 = self.l1[w1] & m1;
        if v1 != 0 {
            let bw = (w1 << 6) + v1.trailing_zeros() as usize;
            return Some((bw << 6) + self.l0[bw].trailing_zeros() as usize);
        }
        let w2 = w1 >> 6;
        let rem2 = w1 & 63;
        let m2 = if rem2 == 63 { 0 } else { !((2u64 << rem2) - 1) };
        for t in w2..self.l2.len() {
            let v2 = self.l2[t] & if t == w2 { m2 } else { u64::MAX };
            if v2 == 0 {
                continue;
            }
            let a = (t << 6) + v2.trailing_zeros() as usize;
            let b = (a << 6) + self.l1[a].trailing_zeros() as usize;
            return Some((b << 6) + self.l0[b].trailing_zeros() as usize);
        }
        None
    }
}

/// Helper macro to populate `Liveset` using the caller's tier `liveset_word64_*` fn.
macro_rules! liveset_build_with {
    ($live:expr, $sa:expr, $lo:expr, $hi:expr, $word64_fn:path) => {{
        let m = $sa.len();
        let lo_i32: i32 = $lo;
        let hi_i32: i32 = $hi;
        let words = m.div_ceil(64);
        $live.l0.clear();
        $live.l0.resize(words, 0);
        if hi_i32 >= lo_i32 {
            let full = m / 64;
            for w in 0..full {
                let base = w << 6;
                if let Some(chunk) = $sa.get(base..).and_then(|s| s.first_chunk::<64>()) {
                    $live.l0[w] = $word64_fn(chunk, lo_i32, hi_i32);
                }
            }
            if full < words {
                let base = full << 6;
                let mut bits = 0u64;
                for j in 0..(m - base) {
                    let v = $sa[base + j];
                    if v >= lo_i32 && v <= hi_i32 {
                        bits |= 1u64 << j;
                    }
                }
                $live.l0[full] = bits;
            }
        }
        $live.finish_levels();
    }};
}
pub(crate) use liveset_build_with;
