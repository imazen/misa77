//! Safe runtime-dispatched SIMD primitives for misa77 encoders.
//!
//! All implementations are `#![forbid(unsafe_code)]`, using `archmage::attune`
//! for AVX2 (`v3`), AVX-512 (`v4`, behind the explicit `avx512` feature), and
//! AArch64 NEON (`neon`), with exact scalar fallbacks on every target
//! (including `no_std` and `wasm32`).

#[cfg(feature = "simd")]
use archmage::prelude::*;

/// Pure-`core` base-2 logarithm (`no_std`-friendly, max error < 1e-6 for positive finite `x`).
#[inline]
pub(crate) fn log2_f64(x: f64) -> f64 {
    if x <= 0.0 || !x.is_finite() {
        return 0.0;
    }
    let bits = x.to_bits();
    let mut exp = ((bits >> 52) & 0x7ff) as i32 - 1023;
    // Normalize mantissa m into [sqrt(0.5), sqrt(2)) so |z| <= 0.1716.
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1023_u64 << 52));
    if m >= core::f64::consts::SQRT_2 {
        m *= 0.5;
        exp += 1;
    }
    // Rational approximation: ln(m) = 2 * z * (1 + z^2/3 + z^4/5 + z^6/7 + z^8/9 + z^10/11).
    let z = (m - 1.0) / (m + 1.0);
    let z2 = z * z;
    let poly = 1.0
        + z2 * (1.0 / 3.0
            + z2 * (1.0 / 5.0 + z2 * (1.0 / 7.0 + z2 * (1.0 / 9.0 + z2 * (1.0 / 11.0)))));
    let ln_m = 2.0 * z * poly;
    f64::from(exp) + ln_m * core::f64::consts::LOG2_E
}

// ============================================================================
// Scalar primitives (portable, zero SIMD dependencies)
// ============================================================================

#[inline(always)]
pub(crate) fn lcp32_scalar(a: &[u8; 32], b: &[u8; 32]) -> usize {
    let mut i = 0;
    while i < 32 {
        let va = u64::from_le_bytes([
            a[i],
            a[i + 1],
            a[i + 2],
            a[i + 3],
            a[i + 4],
            a[i + 5],
            a[i + 6],
            a[i + 7],
        ]);
        let vb = u64::from_le_bytes([
            b[i],
            b[i + 1],
            b[i + 2],
            b[i + 3],
            b[i + 4],
            b[i + 5],
            b[i + 6],
            b[i + 7],
        ]);
        let diff = va ^ vb;
        if diff != 0 {
            return i + (diff.trailing_zeros() as usize >> 3);
        }
        i += 8;
    }
    32
}

#[inline(always)]
pub(crate) fn lcp_long_scalar(a: &[u8], b: &[u8], max_len: usize) -> usize {
    let lim = max_len.min(a.len()).min(b.len());
    let mut i = 0;
    while i + 8 <= lim {
        if let (Some(ca), Some(cb)) = (
            a.get(i..).and_then(|s| s.first_chunk::<8>()),
            b.get(i..).and_then(|s| s.first_chunk::<8>()),
        ) {
            let diff = u64::from_le_bytes(*ca) ^ u64::from_le_bytes(*cb);
            if diff != 0 {
                return i + (diff.trailing_zeros() as usize >> 3);
            }
            i += 8;
        } else {
            break;
        }
    }
    while i < lim && a[i] == b[i] {
        i += 1;
    }
    i
}

#[inline(always)]
pub(crate) fn submask16_scalar(slots: &[u32; 16], key: u32, keep: u32) -> u32 {
    let mut mask = 0u32;
    let mut j = 0;
    while j < 16 {
        if (key.wrapping_sub(slots[j]) & keep) == 0 {
            mask |= 1u32 << j;
        }
        j += 1;
    }
    mask
}

#[inline(always)]
pub(crate) fn mismatch48_scalar(a: &[u8; 48], b: &[u8; 48]) -> u64 {
    const LOW7: u64 = 0x7F7F_7F7F_7F7F_7F7F;
    const GATHER: u64 = 0x0102_0408_1020_4080;
    let mut m = 0u64;
    let mut j = 0;
    while j < 6 {
        let base = 8 * j;
        let va = u64::from_le_bytes([
            a[base],
            a[base + 1],
            a[base + 2],
            a[base + 3],
            a[base + 4],
            a[base + 5],
            a[base + 6],
            a[base + 7],
        ]);
        let vb = u64::from_le_bytes([
            b[base],
            b[base + 1],
            b[base + 2],
            b[base + 3],
            b[base + 4],
            b[base + 5],
            b[base + 6],
            b[base + 7],
        ]);
        let x = va ^ vb;
        let hi = (((x & LOW7).wrapping_add(LOW7)) | x) & !LOW7;
        m |= ((hi >> 7).wrapping_mul(GATHER) >> 56) << (8 * j);
        j += 1;
    }
    m
}

#[inline(always)]
pub(crate) fn eqmask8_scalar(row: &[u32; 8], v: u32, shift: u32) -> u32 {
    let mut mask = 0u32;
    let mut j = 0;
    while j < 8 {
        if (row[j] >> shift) == v {
            mask |= 1u32 << j;
        }
        j += 1;
    }
    mask
}

#[inline(always)]
pub(crate) fn rowpush8_scalar(row: &mut [u32; 8], v: u32) {
    row[7] = row[6];
    row[6] = row[5];
    row[5] = row[4];
    row[4] = row[3];
    row[3] = row[2];
    row[2] = row[1];
    row[1] = row[0];
    row[0] = v;
}

#[inline(always)]
pub(crate) fn liveset_word64_scalar(sa: &[i32; 64], lo: i32, hi: i32) -> u64 {
    let mut bits = 0u64;
    let mut j = 0;
    while j < 64 {
        let v = sa[j];
        if v >= lo && v <= hi {
            bits |= 1u64 << j;
        }
        j += 1;
    }
    bits
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn relax_mid_scalar<const WITH_SECOND: bool>(
    i: usize,
    base: u32,
    price_row: &[u32; 48],
    dis: u32,
    step_base: u32,
    first_len: usize,
    last_len: usize,
    key0: &mut [u32],
    rep0: &mut [u32],
    step0: &mut [u32],
    key1: &mut [u32],
    rep1: &mut [u32],
    step1: &mut [u32],
) {
    for (len, &price) in price_row
        .iter()
        .enumerate()
        .take(last_len + 1)
        .skip(first_len)
    {
        let q = i + len;
        let nk = base.wrapping_add(price);
        let ns = step_base | (len as u32);
        let k0 = key0[q];
        let r0 = rep0[q];
        if nk < k0 {
            if WITH_SECOND && r0 != dis {
                key1[q] = k0;
                rep1[q] = r0;
                step1[q] = step0[q];
            }
            key0[q] = nk;
            rep0[q] = dis;
            step0[q] = ns;
        } else if WITH_SECOND && r0 != dis && nk < key1[q] {
            key1[q] = nk;
            rep1[q] = dis;
            step1[q] = ns;
        }
    }
}

#[inline(always)]
fn rival_scalar<const K: usize>(
    q: usize,
    new_rep: u32,
    key: &[&mut [u32]; 3],
    rep: &[&mut [u32]; 3],
) -> usize {
    let mut j = 0usize;
    let mut k = 1usize;
    while k < K {
        if key[k][q] > key[j][q] {
            j = k;
        }
        k += 1;
    }
    let mut k = K;
    while k > 0 {
        k -= 1;
        if rep[k][q] == new_rep {
            j = k;
        }
    }
    j
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn relax_opt_scalar<const K: usize>(
    i: usize,
    base: u32,
    price_row: &[u32],
    dis: u32,
    tag: u32,
    lo: usize,
    each_end: usize,
    key: &mut [&mut [u32]; 3],
    rep: &mut [&mut [u32]; 3],
    cost: &mut [&mut [u32]; 3],
    link: &mut [&mut [u32]; 3],
) {
    for (len, &price) in price_row.iter().enumerate().take(each_end + 1).skip(lo) {
        let q = i + len;
        let nk = base.wrapping_add(price);
        let j = rival_scalar::<K>(q, dis, key, rep);
        if nk < key[j][q] {
            key[j][q] = nk;
            cost[j][q] = nk;
            rep[j][q] = dis;
            link[j][q] = (len as u32) | tag;
        }
    }
}

// ============================================================================
// x86-64-v3 (AVX2 + BMI1/BMI2) primitives via #[attune(v3, import_intrinsics)]
// ============================================================================

#[cfg(feature = "simd")]
#[attune(v3, import_intrinsics)]
pub(crate) fn lcp32_v3(a: &[u8; 32], b: &[u8; 32]) -> usize {
    let va = _mm256_loadu_si256(a);
    let vb = _mm256_loadu_si256(b);
    let eq = _mm256_cmpeq_epi8(va, vb);
    let diff = !(_mm256_movemask_epi8(eq) as u32);
    diff.trailing_zeros() as usize
}

#[cfg(feature = "simd")]
#[attune(v3, import_intrinsics)]
pub(crate) fn lcp_long_v3(a: &[u8], b: &[u8], max_len: usize) -> usize {
    let lim = max_len.min(a.len()).min(b.len());
    let mut i = 0;
    if lim >= 8
        && let (Some(ca), Some(cb)) = (a.first_chunk::<8>(), b.first_chunk::<8>())
    {
        let diff = u64::from_le_bytes(*ca) ^ u64::from_le_bytes(*cb);
        if diff != 0 {
            return (diff.trailing_zeros() as usize) >> 3;
        }
        i = 8;
    }
    while i + 32 <= lim {
        if let (Some(ca), Some(cb)) = (
            a.get(i..).and_then(|s| s.first_chunk::<32>()),
            b.get(i..).and_then(|s| s.first_chunk::<32>()),
        ) {
            let l = lcp32_v3(ca, cb);
            i += l;
            if l < 32 {
                return i;
            }
        } else {
            break;
        }
    }
    while i + 8 <= lim {
        if let (Some(ca), Some(cb)) = (
            a.get(i..).and_then(|s| s.first_chunk::<8>()),
            b.get(i..).and_then(|s| s.first_chunk::<8>()),
        ) {
            let diff = u64::from_le_bytes(*ca) ^ u64::from_le_bytes(*cb);
            if diff != 0 {
                return i + ((diff.trailing_zeros() as usize) >> 3);
            }
            i += 8;
        } else {
            break;
        }
    }
    while i < lim && a[i] == b[i] {
        i += 1;
    }
    i
}

#[cfg(feature = "simd")]
#[attune(v3, import_intrinsics)]
pub(crate) fn submask16_v3(slots: &[u32; 16], key: u32, keep: u32) -> u32 {
    let vkey = _mm256_set1_epi32(key as i32);
    let vkeep = _mm256_set1_epi32(keep as i32);
    let zero = _mm256_setzero_si256();

    let Some((lo_s, hi_s)) = slots.split_first_chunk::<8>() else {
        return 0;
    };
    let Some(hi_s) = hi_s.first_chunk::<8>() else {
        return 0;
    };
    let s0 = _mm256_loadu_si256(lo_s);
    let d0 = _mm256_sub_epi32(vkey, s0);
    let e0 = _mm256_cmpeq_epi32(_mm256_and_si256(d0, vkeep), zero);
    let m0 = _mm256_movemask_ps(_mm256_castsi256_ps(e0)) as u32;

    let s1 = _mm256_loadu_si256(hi_s);
    let d1 = _mm256_sub_epi32(vkey, s1);
    let e1 = _mm256_cmpeq_epi32(_mm256_and_si256(d1, vkeep), zero);
    let m1 = _mm256_movemask_ps(_mm256_castsi256_ps(e1)) as u32;

    m0 | (m1 << 8)
}

#[cfg(feature = "simd")]
#[attune(v3, import_intrinsics)]
pub(crate) fn mismatch48_v3(a: &[u8; 48], b: &[u8; 48]) -> u64 {
    let (Some((a0, a_rest)), Some((b0, b_rest))) =
        (a.split_first_chunk::<32>(), b.split_first_chunk::<32>())
    else {
        return mismatch48_scalar(a, b);
    };
    let (Some(a1), Some(b1)) = (a_rest.first_chunk::<16>(), b_rest.first_chunk::<16>()) else {
        return mismatch48_scalar(a, b);
    };
    let eq0 = _mm256_cmpeq_epi8(_mm256_loadu_si256(a0), _mm256_loadu_si256(b0));
    let m0 = !(_mm256_movemask_epi8(eq0) as u32) as u64;
    let eq1 = _mm_cmpeq_epi8(_mm_loadu_si128(a1), _mm_loadu_si128(b1));
    let m1 = ((!(_mm_movemask_epi8(eq1) as u32)) & 0xFFFF) as u64;
    m0 | (m1 << 32)
}

#[cfg(feature = "simd")]
#[attune(v3, import_intrinsics)]
pub(crate) fn eqmask8_v3(row: &[u32; 8], v: u32, shift: u32) -> u32 {
    let slots = _mm256_loadu_si256(row);
    let shifted = _mm256_srl_epi32(slots, _mm_cvtsi32_si128(shift as i32));
    let eq = _mm256_cmpeq_epi32(shifted, _mm256_set1_epi32(v as i32));
    _mm256_movemask_ps(_mm256_castsi256_ps(eq)) as u32
}

#[cfg(feature = "simd")]
#[attune(v3, import_intrinsics)]
pub(crate) fn rowpush8_v3(row: &mut [u32; 8], v: u32) {
    let (lo_arr, hi_rest) = row.split_at_mut(4);
    let (Some(lo_c), Some(hi_c)) = (
        lo_arr.first_chunk_mut::<4>(),
        hi_rest.first_chunk_mut::<4>(),
    ) else {
        rowpush8_scalar(row, v);
        return;
    };
    let lo = _mm_loadu_si128(lo_c);
    let hi = _mm_loadu_si128(hi_c);
    let new_hi = _mm_or_si128(_mm_slli_si128::<4>(hi), _mm_srli_si128::<12>(lo));
    let new_lo = _mm_or_si128(_mm_slli_si128::<4>(lo), _mm_cvtsi32_si128(v as i32));
    _mm_storeu_si128(hi_c, new_hi);
    _mm_storeu_si128(lo_c, new_lo);
}

#[cfg(feature = "simd")]
#[attune(v3, import_intrinsics)]
pub(crate) fn liveset_word64_v3(sa: &[i32; 64], lo: i32, hi: i32) -> u64 {
    let vlo = _mm256_set1_epi32(lo.wrapping_sub(1));
    let vhi = _mm256_set1_epi32(hi.wrapping_add(1));
    if lo == i32::MIN || hi == i32::MAX {
        return liveset_word64_scalar(sa, lo, hi);
    }
    let mut bits = 0u64;
    let mut g = 0usize;
    while g < 8 {
        if let Some(chunk) = sa.get(g * 8..).and_then(|s| s.first_chunk::<8>()) {
            let v = _mm256_loadu_si256(chunk);
            let ge = _mm256_cmpgt_epi32(v, vlo);
            let le = _mm256_cmpgt_epi32(vhi, v);
            let m = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_and_si256(ge, le))) as u32;
            bits |= u64::from(m) << (g * 8);
        }
        g += 1;
    }
    bits
}

#[cfg(feature = "simd")]
#[attune(v3, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn relax_mid_v3<const WITH_SECOND: bool>(
    i: usize,
    base: u32,
    price_row: &[u32; 48],
    dis: u32,
    step_base: u32,
    first_len: usize,
    last_len: usize,
    key0: &mut [u32],
    rep0: &mut [u32],
    step0: &mut [u32],
    key1: &mut [u32],
    rep1: &mut [u32],
    step1: &mut [u32],
) {
    let vbase = _mm256_set1_epi32(base as i32);
    let vdis = _mm256_set1_epi32(dis as i32);
    let vstep_inc = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let bit_lanes = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);

    let mut len = first_len;
    while len <= last_len {
        let q = i + len;
        let (Some(pr), Some(k0c), Some(r0c), Some(s0c), Some(k1c), Some(r1c), Some(s1c)) = (
            price_row.get(len..).and_then(|s| s.first_chunk::<8>()),
            key0.get_mut(q..).and_then(|s| s.first_chunk_mut::<8>()),
            rep0.get_mut(q..).and_then(|s| s.first_chunk_mut::<8>()),
            step0.get_mut(q..).and_then(|s| s.first_chunk_mut::<8>()),
            key1.get_mut(q..).and_then(|s| s.first_chunk_mut::<8>()),
            rep1.get_mut(q..).and_then(|s| s.first_chunk_mut::<8>()),
            step1.get_mut(q..).and_then(|s| s.first_chunk_mut::<8>()),
        ) else {
            relax_mid_scalar::<WITH_SECOND>(
                i, base, price_row, dis, step_base, len, last_len, key0, rep0, step0, key1, rep1,
                step1,
            );
            return;
        };

        let nk = _mm256_add_epi32(vbase, _mm256_loadu_si256(pr));
        let ns = _mm256_or_si256(
            _mm256_set1_epi32(step_base as i32),
            _mm256_add_epi32(_mm256_set1_epi32(len as i32), vstep_inc),
        );
        let k0 = _mm256_loadu_si256(k0c);
        let r0 = _mm256_loadu_si256(r0c);
        let s0 = _mm256_loadu_si256(s0c);

        let rem = last_len - len;
        let valid = if rem >= 7 { 0xFFu32 } else { (2u32 << rem) - 1 };
        let vvalid = _mm256_cmpeq_epi32(
            _mm256_and_si256(_mm256_set1_epi32(valid as i32), bit_lanes),
            bit_lanes,
        );

        let lt0 = _mm256_and_si256(_mm256_cmpgt_epi32(k0, nk), vvalid);

        if WITH_SECOND {
            let k1 = _mm256_loadu_si256(k1c);
            let r1 = _mm256_loadu_si256(r1c);
            let s1 = _mm256_loadu_si256(s1c);

            let same0 = _mm256_cmpeq_epi32(r0, vdis);
            let down = _mm256_andnot_si256(same0, lt0);
            let k1_a = _mm256_blendv_epi8(k1, k0, down);
            let r1_a = _mm256_blendv_epi8(r1, r0, down);
            let s1_a = _mm256_blendv_epi8(s1, s0, down);

            let lt1 = _mm256_cmpgt_epi32(k1_a, nk);
            let not_win_and_other = _mm256_andnot_si256(_mm256_or_si256(lt0, same0), vvalid);
            let second = _mm256_and_si256(not_win_and_other, lt1);

            _mm256_storeu_si256(k1c, _mm256_blendv_epi8(k1_a, nk, second));
            _mm256_storeu_si256(r1c, _mm256_blendv_epi8(r1_a, vdis, second));
            _mm256_storeu_si256(s1c, _mm256_blendv_epi8(s1_a, ns, second));
        }

        _mm256_storeu_si256(k0c, _mm256_blendv_epi8(k0, nk, lt0));
        _mm256_storeu_si256(r0c, _mm256_blendv_epi8(r0, vdis, lt0));
        _mm256_storeu_si256(s0c, _mm256_blendv_epi8(s0, ns, lt0));

        len += 8;
    }
}

#[cfg(feature = "simd")]
#[attune(v3, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn relax_opt_v3<const K: usize>(
    i: usize,
    base: u32,
    price_row: &[u32],
    dis: u32,
    tag: u32,
    lo: usize,
    each_end: usize,
    key: &mut [&mut [u32]; 3],
    rep: &mut [&mut [u32]; 3],
    cost: &mut [&mut [u32]; 3],
    link: &mut [&mut [u32]; 3],
) {
    let vbase = _mm256_set1_epi32(base as i32);
    let vdis = _mm256_set1_epi32(dis as i32);
    let mut len = lo;
    while len <= each_end {
        let q = i + len;
        let Some(pr) = price_row.get(len..).and_then(|s| s.first_chunk::<8>()) else {
            relax_opt_scalar::<K>(
                i, base, price_row, dis, tag, len, each_end, key, rep, cost, link,
            );
            return;
        };
        let sum = _mm256_add_epi32(_mm256_loadu_si256(pr), vbase);
        let mut has_rep = 0u32;
        let mut beats_rep = 0u32;
        let mut beats_any = 0u32;
        let mut k = 0usize;
        while k < K {
            let (Some(kc), Some(rc)) = (
                key[k].get(q..).and_then(|s| s.first_chunk::<8>()),
                rep[k].get(q..).and_then(|s| s.first_chunk::<8>()),
            ) else {
                relax_opt_scalar::<K>(
                    i, base, price_row, dis, tag, len, each_end, key, rep, cost, link,
                );
                return;
            };
            let lt = _mm256_cmpgt_epi32(_mm256_loadu_si256(kc), sum);
            let lower = _mm256_movemask_ps(_mm256_castsi256_ps(lt)) as u32;
            let eq = _mm256_cmpeq_epi32(_mm256_loadu_si256(rc), vdis);
            let same = _mm256_movemask_ps(_mm256_castsi256_ps(eq)) as u32;
            has_rep |= same;
            beats_rep |= same & lower;
            beats_any |= lower;
            k += 1;
        }
        let mut win = beats_rep | (beats_any & !has_rep);
        let rem = each_end - len;
        if rem < 7 {
            win &= (2u32 << rem) - 1;
        }
        while win != 0 {
            let l = len + win.trailing_zeros() as usize;
            win &= win - 1;
            let ql = i + l;
            let j = rival_scalar::<K>(ql, dis, key, rep);
            let nk = base.wrapping_add(price_row[l]);
            key[j][ql] = nk;
            cost[j][ql] = nk;
            rep[j][ql] = dis;
            link[j][ql] = (l as u32) | tag;
        }
        len += 8;
    }
}

// ============================================================================
// x86-64-v4 (AVX-512F/BW/CD/DQ/VL) primitives via #[attune(v4, cfg(avx512), ...)]
// ============================================================================

#[cfg(feature = "avx512")]
#[attune(v4, cfg(avx512), import_intrinsics)]
pub(crate) fn lcp32_v4(a: &[u8; 32], b: &[u8; 32]) -> usize {
    let va = _mm256_loadu_si256(a);
    let vb = _mm256_loadu_si256(b);
    let diff = _mm256_cmpneq_epi8_mask(va, vb);
    diff.trailing_zeros() as usize
}

#[cfg(feature = "avx512")]
#[attune(v4, cfg(avx512), import_intrinsics)]
pub(crate) fn lcp_long_v4(a: &[u8], b: &[u8], max_len: usize) -> usize {
    let lim = max_len.min(a.len()).min(b.len());
    let mut i = 0;
    if lim >= 8
        && let (Some(ca), Some(cb)) = (a.first_chunk::<8>(), b.first_chunk::<8>())
    {
        let diff = u64::from_le_bytes(*ca) ^ u64::from_le_bytes(*cb);
        if diff != 0 {
            return (diff.trailing_zeros() as usize) >> 3;
        }
        i = 8;
    }
    if i + 32 <= lim
        && let (Some(ca), Some(cb)) = (
            a.get(i..).and_then(|s| s.first_chunk::<32>()),
            b.get(i..).and_then(|s| s.first_chunk::<32>()),
        )
    {
        let l = lcp32_v4(ca, cb);
        i += l;
        if l < 32 {
            return i;
        }
    }
    while i + 64 <= lim {
        if let (Some(ca), Some(cb)) = (
            a.get(i..).and_then(|s| s.first_chunk::<64>()),
            b.get(i..).and_then(|s| s.first_chunk::<64>()),
        ) {
            let va = _mm512_loadu_si512(ca);
            let vb = _mm512_loadu_si512(cb);
            let diff = _mm512_cmpneq_epi8_mask(va, vb);
            if diff != 0 {
                return i + diff.trailing_zeros() as usize;
            }
            i += 64;
        } else {
            break;
        }
    }
    if i + 32 <= lim
        && let (Some(ca), Some(cb)) = (
            a.get(i..).and_then(|s| s.first_chunk::<32>()),
            b.get(i..).and_then(|s| s.first_chunk::<32>()),
        )
    {
        let l = lcp32_v4(ca, cb);
        i += l;
        if l < 32 {
            return i;
        }
    }
    while i + 8 <= lim {
        if let (Some(ca), Some(cb)) = (
            a.get(i..).and_then(|s| s.first_chunk::<8>()),
            b.get(i..).and_then(|s| s.first_chunk::<8>()),
        ) {
            let diff = u64::from_le_bytes(*ca) ^ u64::from_le_bytes(*cb);
            if diff != 0 {
                return i + ((diff.trailing_zeros() as usize) >> 3);
            }
            i += 8;
        } else {
            break;
        }
    }
    while i < lim && a[i] == b[i] {
        i += 1;
    }
    i
}

#[cfg(feature = "avx512")]
#[attune(v4, cfg(avx512), import_intrinsics)]
pub(crate) fn submask16_v4(slots: &[u32; 16], key: u32, keep: u32) -> u32 {
    let s = _mm512_loadu_si512(slots);
    let diff = _mm512_sub_epi32(_mm512_set1_epi32(key as i32), s);
    let mask = _mm512_testn_epi32_mask(diff, _mm512_set1_epi32(keep as i32));
    u32::from(mask)
}

#[cfg(feature = "avx512")]
#[attune(v4, cfg(avx512), import_intrinsics)]
pub(crate) fn eqmask8_v4(row: &[u32; 8], v: u32, shift: u32) -> u32 {
    let slots = _mm256_loadu_si256(row);
    let shifted = _mm256_srl_epi32(slots, _mm_cvtsi32_si128(shift as i32));
    u32::from(_mm256_cmpeq_epi32_mask(
        shifted,
        _mm256_set1_epi32(v as i32),
    ))
}

#[cfg(feature = "avx512")]
#[attune(v4, cfg(avx512), import_intrinsics)]
pub(crate) fn rowpush8_v4(row: &mut [u32; 8], v: u32) {
    let cur = _mm256_loadu_si256(row);
    let vvec = _mm256_set1_epi32(v as i32);
    // Shift cur left by 1 dword across the 128-bit lane boundary, pulling v into lane 0.
    let shifted = _mm256_alignr_epi32::<7>(cur, vvec);
    _mm256_storeu_si256(row, shifted);
}

#[cfg(feature = "avx512")]
#[attune(v4, cfg(avx512), import_intrinsics)]
pub(crate) fn liveset_word64_v4(sa: &[i32; 64], lo: i32, hi: i32) -> u64 {
    let vlo = _mm512_set1_epi32(lo);
    let vhi = _mm512_set1_epi32(hi);
    let mut bits = 0u64;
    let mut g = 0usize;
    while g < 4 {
        if let Some(chunk) = sa.get(g * 16..).and_then(|s| s.first_chunk::<16>()) {
            let v = _mm512_loadu_si512(chunk);
            let m = _mm512_cmpge_epi32_mask(v, vlo) & _mm512_cmple_epi32_mask(v, vhi);
            bits |= u64::from(m) << (g * 16);
        }
        g += 1;
    }
    bits
}

#[cfg(feature = "avx512")]
#[attune(v4, cfg(avx512), import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn relax_mid_v4<const WITH_SECOND: bool>(
    i: usize,
    base: u32,
    price_row: &[u32; 48],
    dis: u32,
    step_base: u32,
    first_len: usize,
    last_len: usize,
    key0: &mut [u32],
    rep0: &mut [u32],
    step0: &mut [u32],
    key1: &mut [u32],
    rep1: &mut [u32],
    step1: &mut [u32],
) {
    // Pure 256-bit AVX-512VL EVEX loop: 1-instruction unsigned `<` (`vpcmpud k`),
    // 1-instruction `!=` (`vpcmpd k`), and 1-instruction register blend (`vpblendmd`)
    // with unmasked stores (zero masked-store STLF stalls, zero 512-bit double-pumping).
    let vbase = _mm256_set1_epi32(base as i32);
    let vdis = _mm256_set1_epi32(dis as i32);
    let vstep_inc = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let vstep_base = _mm256_set1_epi32(step_base as i32);

    let mut len = first_len;
    while len <= last_len {
        let q = i + len;
        let (Some(pr), Some(k0c), Some(r0c), Some(s0c), Some(k1c), Some(r1c), Some(s1c)) = (
            price_row.get(len..).and_then(|s| s.first_chunk::<8>()),
            key0.get_mut(q..).and_then(|s| s.first_chunk_mut::<8>()),
            rep0.get_mut(q..).and_then(|s| s.first_chunk_mut::<8>()),
            step0.get_mut(q..).and_then(|s| s.first_chunk_mut::<8>()),
            key1.get_mut(q..).and_then(|s| s.first_chunk_mut::<8>()),
            rep1.get_mut(q..).and_then(|s| s.first_chunk_mut::<8>()),
            step1.get_mut(q..).and_then(|s| s.first_chunk_mut::<8>()),
        ) else {
            relax_mid_scalar::<WITH_SECOND>(
                i, base, price_row, dis, step_base, len, last_len, key0, rep0, step0, key1, rep1,
                step1,
            );
            return;
        };

        let nk = _mm256_add_epi32(vbase, _mm256_loadu_si256(pr));
        let ns = _mm256_or_si256(
            vstep_base,
            _mm256_add_epi32(_mm256_set1_epi32(len as i32), vstep_inc),
        );
        let k0 = _mm256_loadu_si256(k0c);
        let r0 = _mm256_loadu_si256(r0c);
        let s0 = _mm256_loadu_si256(s0c);

        let rem = last_len - len;
        let valid: u8 = if rem >= 7 {
            0xFF
        } else {
            ((2u32 << rem) - 1) as u8
        };
        let wins = _mm256_cmplt_epu32_mask(nk, k0) & valid;

        if WITH_SECOND {
            let k1 = _mm256_loadu_si256(k1c);
            let r1 = _mm256_loadu_si256(r1c);
            let s1 = _mm256_loadu_si256(s1c);

            let other = _mm256_cmpneq_epi32_mask(r0, vdis);
            let down = wins & other;
            let k1_a = _mm256_mask_blend_epi32(down, k1, k0);
            let r1_a = _mm256_mask_blend_epi32(down, r1, r0);
            let s1_a = _mm256_mask_blend_epi32(down, s1, s0);
            let second = (!wins) & valid & other & _mm256_cmplt_epu32_mask(nk, k1_a);
            _mm256_storeu_si256(k1c, _mm256_mask_blend_epi32(second, k1_a, nk));
            _mm256_storeu_si256(r1c, _mm256_mask_blend_epi32(second, r1_a, vdis));
            _mm256_storeu_si256(s1c, _mm256_mask_blend_epi32(second, s1_a, ns));
        }

        _mm256_storeu_si256(k0c, _mm256_mask_blend_epi32(wins, k0, nk));
        _mm256_storeu_si256(r0c, _mm256_mask_blend_epi32(wins, r0, vdis));
        _mm256_storeu_si256(s0c, _mm256_mask_blend_epi32(wins, s0, ns));

        len += 8;
    }
}

#[cfg(feature = "avx512")]
#[attune(v4, cfg(avx512), import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn relax_opt_v4<const K: usize>(
    i: usize,
    base: u32,
    price_row: &[u32],
    dis: u32,
    tag: u32,
    lo: usize,
    each_end: usize,
    key: &mut [&mut [u32]; 3],
    rep: &mut [&mut [u32]; 3],
    cost: &mut [&mut [u32]; 3],
    link: &mut [&mut [u32]; 3],
) {
    let vbase = _mm256_set1_epi32(base as i32);
    let vdis = _mm256_set1_epi32(dis as i32);
    let mut len = lo;
    while len <= each_end {
        let q = i + len;
        let Some(pr) = price_row.get(len..).and_then(|s| s.first_chunk::<8>()) else {
            relax_opt_scalar::<K>(
                i, base, price_row, dis, tag, len, each_end, key, rep, cost, link,
            );
            return;
        };
        let sum = _mm256_add_epi32(_mm256_loadu_si256(pr), vbase);
        let mut has_rep = 0u8;
        let mut beats_rep = 0u8;
        let mut beats_any = 0u8;
        let mut k = 0usize;
        while k < K {
            let (Some(kc), Some(rc)) = (
                key[k].get(q..).and_then(|s| s.first_chunk::<8>()),
                rep[k].get(q..).and_then(|s| s.first_chunk::<8>()),
            ) else {
                relax_opt_scalar::<K>(
                    i, base, price_row, dis, tag, len, each_end, key, rep, cost, link,
                );
                return;
            };
            let lower = _mm256_cmplt_epu32_mask(sum, _mm256_loadu_si256(kc));
            let same = _mm256_cmpeq_epi32_mask(_mm256_loadu_si256(rc), vdis);
            has_rep |= same;
            beats_rep |= same & lower;
            beats_any |= lower;
            k += 1;
        }
        let mut win = u32::from(beats_rep | (beats_any & !has_rep));
        let rem = each_end - len;
        if rem < 7 {
            win &= (2u32 << rem) - 1;
        }
        while win != 0 {
            let l = len + win.trailing_zeros() as usize;
            win &= win - 1;
            let ql = i + l;
            let j = rival_scalar::<K>(ql, dis, key, rep);
            let nk = base.wrapping_add(price_row[l]);
            key[j][ql] = nk;
            cost[j][ql] = nk;
            rep[j][ql] = dis;
            link[j][ql] = (l as u32) | tag;
        }
        len += 8;
    }
}

// ============================================================================
// AArch64 NEON primitives via #[attune(neon, import_intrinsics)]
// ============================================================================

#[cfg(feature = "simd")]
#[attune(neon, import_intrinsics)]
pub(crate) fn lcp32_neon(a: &[u8; 32], b: &[u8; 32]) -> usize {
    #[cfg(target_endian = "little")]
    {
        let [a0, a1] = bytemuck::cast_ref::<[u8; 32], [[u8; 16]; 2]>(a);
        let [b0, b1] = bytemuck::cast_ref::<[u8; 32], [[u8; 16]; 2]>(b);
        let neq0 = vmvnq_u8(vceqq_u8(vld1q_u8(a0), vld1q_u8(b0)));
        let nib0 = vshrn_n_u16::<4>(vreinterpretq_u16_u8(neq0));
        let mask0 = vget_lane_u64::<0>(vreinterpret_u64_u8(nib0));
        if mask0 != 0 {
            return (mask0.trailing_zeros() as usize) >> 2;
        }
        let neq1 = vmvnq_u8(vceqq_u8(vld1q_u8(a1), vld1q_u8(b1)));
        let nib1 = vshrn_n_u16::<4>(vreinterpretq_u16_u8(neq1));
        let mask1 = vget_lane_u64::<0>(vreinterpret_u64_u8(nib1));
        if mask1 != 0 {
            return 16 + ((mask1.trailing_zeros() as usize) >> 2);
        }
        32
    }
    #[cfg(target_endian = "big")]
    {
        lcp32_scalar(a, b)
    }
}

#[cfg(feature = "simd")]
#[attune(neon, import_intrinsics)]
pub(crate) fn lcp_long_neon(a: &[u8], b: &[u8], max_len: usize) -> usize {
    let lim = max_len.min(a.len()).min(b.len());
    let mut i = 0;
    if lim >= 8
        && let (Some(ca), Some(cb)) = (a.first_chunk::<8>(), b.first_chunk::<8>())
    {
        let diff = u64::from_le_bytes(*ca) ^ u64::from_le_bytes(*cb);
        if diff != 0 {
            return (diff.trailing_zeros() as usize) >> 3;
        }
        i = 8;
    }
    while i + 32 <= lim {
        if let (Some(ca), Some(cb)) = (
            a.get(i..).and_then(|s| s.first_chunk::<32>()),
            b.get(i..).and_then(|s| s.first_chunk::<32>()),
        ) {
            let l = lcp32_neon(ca, cb);
            i += l;
            if l < 32 {
                return i;
            }
        } else {
            break;
        }
    }
    while i + 8 <= lim {
        if let (Some(ca), Some(cb)) = (
            a.get(i..).and_then(|s| s.first_chunk::<8>()),
            b.get(i..).and_then(|s| s.first_chunk::<8>()),
        ) {
            let diff = u64::from_le_bytes(*ca) ^ u64::from_le_bytes(*cb);
            if diff != 0 {
                return i + ((diff.trailing_zeros() as usize) >> 3);
            }
            i += 8;
        } else {
            break;
        }
    }
    while i < lim && a[i] == b[i] {
        i += 1;
    }
    i
}

#[cfg(feature = "simd")]
#[attune(neon, import_intrinsics)]
pub(crate) fn submask16_neon(slots: &[u32; 16], key: u32, keep: u32) -> u32 {
    let vkey = vdupq_n_u32(key);
    let vkeep = vdupq_n_u32(keep);
    let [s0, s1, s2, s3] = bytemuck::cast_ref::<[u32; 16], [[u32; 4]; 4]>(slots);
    let e0 = vceqzq_u32(vandq_u32(vsubq_u32(vkey, vld1q_u32(s0)), vkeep));
    let e1 = vceqzq_u32(vandq_u32(vsubq_u32(vkey, vld1q_u32(s1)), vkeep));
    let e2 = vceqzq_u32(vandq_u32(vsubq_u32(vkey, vld1q_u32(s2)), vkeep));
    let e3 = vceqzq_u32(vandq_u32(vsubq_u32(vkey, vld1q_u32(s3)), vkeep));
    let b0 = vld1q_u32(&[1, 2, 4, 8]);
    let b1 = vld1q_u32(&[16, 32, 64, 128]);
    let b2 = vld1q_u32(&[256, 512, 1024, 2048]);
    let b3 = vld1q_u32(&[4096, 8192, 16384, 32768]);
    let m01 = vorrq_u32(vandq_u32(e0, b0), vandq_u32(e1, b1));
    let m23 = vorrq_u32(vandq_u32(e2, b2), vandq_u32(e3, b3));
    vaddvq_u32(vorrq_u32(m01, m23))
}

#[cfg(feature = "simd")]
#[attune(neon, import_intrinsics)]
pub(crate) fn mismatch48_neon(a: &[u8; 48], b: &[u8; 48]) -> u64 {
    const WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let [a0, a1, a2] = bytemuck::cast_ref::<[u8; 48], [[u8; 16]; 3]>(a);
    let [b0, b1, b2] = bytemuck::cast_ref::<[u8; 48], [[u8; 16]; 3]>(b);
    let w = vld1q_u8(&WEIGHTS);
    let t0 = vandq_u8(vmvnq_u8(vceqq_u8(vld1q_u8(a0), vld1q_u8(b0))), w);
    let t1 = vandq_u8(vmvnq_u8(vceqq_u8(vld1q_u8(a1), vld1q_u8(b1))), w);
    let t2 = vandq_u8(vmvnq_u8(vceqq_u8(vld1q_u8(a2), vld1q_u8(b2))), w);
    let z = vdupq_n_u8(0);
    let p01 = vpaddq_u8(t0, t1);
    let p2z = vpaddq_u8(t2, z);
    let q = vpaddq_u8(p01, p2z);
    let r = vpaddq_u8(q, z);
    let mut buf = [0u8; 8];
    vst1_u8(&mut buf, vget_low_u8(r));
    u64::from_le_bytes(buf)
}

#[cfg(feature = "simd")]
#[attune(neon, import_intrinsics)]
pub(crate) fn eqmask8_neon(row: &[u32; 8], v: u32, shift: u32) -> u32 {
    let [r0, r1] = bytemuck::cast_ref::<[u32; 8], [[u32; 4]; 2]>(row);
    let vshift = vdupq_n_s32((shift as i32).wrapping_neg());
    let vv = vdupq_n_u32(v);
    let e0 = vceqq_u32(vshlq_u32(vld1q_u32(r0), vshift), vv);
    let e1 = vceqq_u32(vshlq_u32(vld1q_u32(r1), vshift), vv);
    let b0 = vld1q_u32(&[1, 2, 4, 8]);
    let b1 = vld1q_u32(&[16, 32, 64, 128]);
    vaddvq_u32(vorrq_u32(vandq_u32(e0, b0), vandq_u32(e1, b1)))
}

#[cfg(feature = "simd")]
#[attune(neon, import_intrinsics)]
pub(crate) fn rowpush8_neon(row: &mut [u32; 8], v: u32) {
    let [r0, r1] = bytemuck::cast_mut::<[u32; 8], [[u32; 4]; 2]>(row);
    let lo = vld1q_u32(r0);
    let hi = vld1q_u32(r1);
    let new_hi = vextq_u32::<3>(lo, hi);
    let new_lo = vextq_u32::<3>(vdupq_n_u32(v), lo);
    vst1q_u32(r0, new_lo);
    vst1q_u32(r1, new_hi);
}

#[cfg(feature = "simd")]
#[attune(neon, import_intrinsics)]
pub(crate) fn liveset_word64_neon(sa: &[i32; 64], lo: i32, hi: i32) -> u64 {
    let vlo = vdupq_n_s32(lo);
    let vhi = vdupq_n_s32(hi);
    let b0 = vld1q_u32(&[1, 2, 4, 8]);
    let b1 = vld1q_u32(&[16, 32, 64, 128]);
    let b2 = vld1q_u32(&[256, 512, 1024, 2048]);
    let b3 = vld1q_u32(&[4096, 8192, 16384, 32768]);
    let chunks = bytemuck::cast_ref::<[i32; 64], [[[i32; 4]; 4]; 4]>(sa);
    let mut bits = 0u64;
    let mut g = 0usize;
    while g < 4 {
        let [c0, c1, c2, c3] = &chunks[g];
        let v0 = vld1q_s32(c0);
        let v1 = vld1q_s32(c1);
        let v2 = vld1q_s32(c2);
        let v3 = vld1q_s32(c3);
        let m0 = vandq_u32(vandq_u32(vcgeq_s32(v0, vlo), vcleq_s32(v0, vhi)), b0);
        let m1 = vandq_u32(vandq_u32(vcgeq_s32(v1, vlo), vcleq_s32(v1, vhi)), b1);
        let m2 = vandq_u32(vandq_u32(vcgeq_s32(v2, vlo), vcleq_s32(v2, vhi)), b2);
        let m3 = vandq_u32(vandq_u32(vcgeq_s32(v3, vlo), vcleq_s32(v3, vhi)), b3);
        let w16 = vaddvq_u32(vorrq_u32(vorrq_u32(m0, m1), vorrq_u32(m2, m3)));
        bits |= u64::from(w16) << (g * 16);
        g += 1;
    }
    bits
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), feature = "simd"))]
    use alloc::vec;

    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), feature = "simd"))]
    fn next_u64(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state
    }

    #[test]
    fn log2_f64_matches_std_accuracy() {
        for &(x, expected) in &[
            (1.0, 0.0),
            (2.0, 1.0),
            (4.0, 2.0),
            (0.5, -1.0),
            (3.0, 1.584_962_500_721_156_3),
            (1024.0, 10.0),
            (0.125, -3.0),
            (123_456.789, 16.913_646_648_198_387),
        ] {
            let got = log2_f64(x);
            assert!(
                (got - expected).abs() < 1e-10,
                "x={x} got={got} expected={expected}"
            );
        }
        #[cfg(feature = "std")]
        {
            for exp in -10i32..=20 {
                for m in 1u32..16 {
                    let x = (1.0 + f64::from(m) / 16.0) * 2.0_f64.powi(exp);
                    let got = log2_f64(x);
                    let want = x.log2();
                    assert!((got - want).abs() < 1e-10, "x={x} got={got} want={want}");
                }
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", feature = "simd"))]
    #[test]
    fn simd_encoder_primitives_match_scalar() {
        let mut rng = 0x1234_5678_9abc_def1_u64;

        // Test lcp32, lcp_long, submask16, mismatch48, eqmask8, rowpush8, liveset_word64,
        // relax_mid<true/false>, and relax_opt<1/3> under V3 and (when enabled & supported) V4.
        #[attune(wrap)]
        fn check_v3(_t: X64V3Token, rng: &mut u64) {
            for diff_at in 0..=32 {
                let mut a = [0x55u8; 32];
                let mut b = [0x55u8; 32];
                for i in 0..32 {
                    let v = (next_u64(rng) >> 56) as u8;
                    a[i] = v;
                    b[i] = v;
                }
                if diff_at < 32 {
                    b[diff_at] ^= 0x01;
                }
                assert_eq!(lcp32_v3(&a, &b), lcp32_scalar(&a, &b));
                assert_eq!(lcp32_v3(&a, &b), diff_at);
            }

            let mut la = vec![0x33u8; 197];
            let mut lb = la.clone();
            for cut in [0, 1, 7, 15, 31, 32, 33, 63, 64, 65, 128, 196, 197] {
                lb.copy_from_slice(&la);
                if cut < lb.len() {
                    lb[cut] ^= 0x80;
                }
                assert_eq!(lcp_long_v3(&la, &lb, 197), lcp_long_scalar(&la, &lb, 197));
                assert_eq!(lcp_long_v3(&la, &lb, 197), cut);
            }
            la[0] ^= 1;

            for _ in 0..64 {
                let mut slots = [0u32; 16];
                for s in &mut slots {
                    *s = (next_u64(rng) >> 32) as u32;
                }
                let key = (next_u64(rng) >> 32) as u32;
                let keep = 0xF000_0FFF;
                slots[3] = key;
                slots[12] = key ^ 0x00FF_0000;
                assert_eq!(
                    submask16_v3(&slots, key, keep),
                    submask16_scalar(&slots, key, keep)
                );

                let mut ma = [0u8; 48];
                let mut mb = [0u8; 48];
                for i in 0..48 {
                    let v = (next_u64(rng) >> 56) as u8;
                    ma[i] = v;
                    mb[i] = if (next_u64(rng) & 3) == 0 { v ^ 1 } else { v };
                }
                assert_eq!(mismatch48_v3(&ma, &mb), mismatch48_scalar(&ma, &mb));

                let mut row = [0u32; 8];
                for r in &mut row {
                    *r = (next_u64(rng) >> 32) as u32;
                }
                let v = row[5] >> 24;
                assert_eq!(eqmask8_v3(&row, v, 24), eqmask8_scalar(&row, v, 24));
                assert_eq!(eqmask8_v3(&row, row[2], 0), eqmask8_scalar(&row, row[2], 0));

                let mut r_s = row;
                let mut r_v = row;
                rowpush8_scalar(&mut r_s, 0xDEAD_BEEF);
                rowpush8_v3(&mut r_v, 0xDEAD_BEEF);
                assert_eq!(r_v, r_s);

                let mut sa = [0i32; 64];
                for s in &mut sa {
                    *s = ((next_u64(rng) >> 40) as i32) - 500;
                }
                assert_eq!(
                    liveset_word64_v3(&sa, -100, 5000),
                    liveset_word64_scalar(&sa, -100, 5000)
                );
            }

            // Test relax_mid<true> and relax_mid<false>
            for with_second in [false, true] {
                for first_len in [1usize, 3, 4] {
                    for last_len in [first_len, first_len + 6, 15, 23, 32] {
                        let mut pr = [0x4000_0000u32; 48];
                        for p in pr.iter_mut().take(33).skip(1) {
                            *p = ((next_u64(rng) >> 48) as u32) + 100;
                        }
                        let mut k0_s = vec![0x3FFF_FFFFu32; 96];
                        let mut r0_s = vec![0u32; 96];
                        let mut s0_s = vec![0u32; 96];
                        let mut k1_s = vec![0x3FFF_FFFFu32; 96];
                        let mut r1_s = vec![0u32; 96];
                        let mut s1_s = vec![0u32; 96];
                        for idx in 0..96 {
                            k0_s[idx] = ((next_u64(rng) >> 46) as u32) + 500;
                            r0_s[idx] = ((next_u64(rng) >> 60) as u32) + 32;
                            s0_s[idx] = idx as u32;
                            k1_s[idx] = k0_s[idx] + ((next_u64(rng) >> 50) as u32) + 1;
                            r1_s[idx] = r0_s[idx] + 100;
                            s1_s[idx] = (idx as u32) | 0x100;
                        }
                        let (mut k0_v, mut r0_v, mut s0_v) =
                            (k0_s.clone(), r0_s.clone(), s0_s.clone());
                        let (mut k1_v, mut r1_v, mut s1_v) =
                            (k1_s.clone(), r1_s.clone(), s1_s.clone());
                        let base = 2000u32;
                        let dis = 35u32;
                        let step_base = 0x0200_0000u32;
                        if with_second {
                            relax_mid_scalar::<true>(
                                5, base, &pr, dis, step_base, first_len, last_len, &mut k0_s,
                                &mut r0_s, &mut s0_s, &mut k1_s, &mut r1_s, &mut s1_s,
                            );
                            relax_mid_v3::<true>(
                                5, base, &pr, dis, step_base, first_len, last_len, &mut k0_v,
                                &mut r0_v, &mut s0_v, &mut k1_v, &mut r1_v, &mut s1_v,
                            );
                        } else {
                            relax_mid_scalar::<false>(
                                5, base, &pr, dis, step_base, first_len, last_len, &mut k0_s,
                                &mut r0_s, &mut s0_s, &mut k1_s, &mut r1_s, &mut s1_s,
                            );
                            relax_mid_v3::<false>(
                                5, base, &pr, dis, step_base, first_len, last_len, &mut k0_v,
                                &mut r0_v, &mut s0_v, &mut k1_v, &mut r1_v, &mut s1_v,
                            );
                        }
                        assert_eq!(
                            (k0_v, r0_v, s0_v, k1_v, r1_v, s1_v),
                            (k0_s, r0_s, s0_s, k1_s, r1_s, s1_s)
                        );
                    }
                }
            }

            // Test relax_opt<1> and relax_opt<3>
            for each_end in [4usize, 11, 19, 32] {
                let mut pr = [0x3FFF_FFFFu32; 64];
                for p in pr.iter_mut().take(33).skip(1) {
                    *p = ((next_u64(rng) >> 48) as u32) + 100;
                }
                let mut mk = || {
                    let mut ks = [
                        vec![0x7FFF_FFFFu32; 96],
                        vec![0x7FFF_FFFFu32; 96],
                        vec![0x7FFF_FFFFu32; 96],
                    ];
                    let mut rs = [vec![0u32; 96], vec![0u32; 96], vec![0u32; 96]];
                    let mut cs = [vec![0u32; 96], vec![0u32; 96], vec![0u32; 96]];
                    let mut ls = [vec![0u32; 96], vec![0u32; 96], vec![0u32; 96]];
                    for k in 0..3 {
                        for idx in 0..96 {
                            ks[k][idx] = ((next_u64(rng) >> 46) as u32) + 500;
                            rs[k][idx] = ((next_u64(rng) >> 60) as u32) + 32;
                            cs[k][idx] = ks[k][idx];
                            ls[k][idx] = idx as u32;
                        }
                    }
                    (ks, rs, cs, ls)
                };
                let (mut ks, mut rs, mut cs, mut ls) = mk();
                let (mut kv, mut rv, mut cv, mut lv) =
                    (ks.clone(), rs.clone(), cs.clone(), ls.clone());
                {
                    let [a, b, c] = &mut ks;
                    let [d, e, f] = &mut rs;
                    let [g, h, i] = &mut cs;
                    let [j, k, l] = &mut ls;
                    relax_opt_scalar::<3>(
                        7,
                        1500,
                        &pr,
                        36,
                        0x1100_0000,
                        3,
                        each_end,
                        &mut [a, b, c],
                        &mut [d, e, f],
                        &mut [g, h, i],
                        &mut [j, k, l],
                    );
                }
                {
                    let [a, b, c] = &mut kv;
                    let [d, e, f] = &mut rv;
                    let [g, h, i] = &mut cv;
                    let [j, k, l] = &mut lv;
                    relax_opt_v3::<3>(
                        7,
                        1500,
                        &pr,
                        36,
                        0x1100_0000,
                        3,
                        each_end,
                        &mut [a, b, c],
                        &mut [d, e, f],
                        &mut [g, h, i],
                        &mut [j, k, l],
                    );
                }
                assert_eq!((kv, rv, cv, lv), (ks, rs, cs, ls));
            }
        }

        if let Some(t) = X64V3Token::summon() {
            check_v3(t, &mut rng);
        }

        #[cfg(feature = "avx512")]
        {
            #[attune(wrap, cfg(avx512))]
            fn check_v4(_t: X64V4Token, rng: &mut u64) {
                for diff_at in 0..=32 {
                    let mut a = [0x55u8; 32];
                    let mut b = [0x55u8; 32];
                    for i in 0..32 {
                        let v = (next_u64(rng) >> 56) as u8;
                        a[i] = v;
                        b[i] = v;
                    }
                    if diff_at < 32 {
                        b[diff_at] ^= 0x01;
                    }
                    assert_eq!(lcp32_v4(&a, &b), lcp32_scalar(&a, &b));
                }

                let la = vec![0x33u8; 197];
                let mut lb = la.clone();
                for cut in [0, 1, 7, 15, 31, 32, 33, 63, 64, 65, 127, 128, 129, 196, 197] {
                    lb.copy_from_slice(&la);
                    if cut < lb.len() {
                        lb[cut] ^= 0x80;
                    }
                    assert_eq!(lcp_long_v4(&la, &lb, 197), lcp_long_scalar(&la, &lb, 197));
                }

                for _ in 0..64 {
                    let mut slots = [0u32; 16];
                    for s in &mut slots {
                        *s = (next_u64(rng) >> 32) as u32;
                    }
                    let key = (next_u64(rng) >> 32) as u32;
                    let keep = 0xF000_0FFF;
                    slots[3] = key;
                    slots[12] = key ^ 0x00FF_0000;
                    assert_eq!(
                        submask16_v4(&slots, key, keep),
                        submask16_scalar(&slots, key, keep)
                    );

                    let mut row = [0u32; 8];
                    for r in &mut row {
                        *r = (next_u64(rng) >> 32) as u32;
                    }
                    let v = row[5] >> 24;
                    assert_eq!(eqmask8_v4(&row, v, 24), eqmask8_scalar(&row, v, 24));
                    assert_eq!(eqmask8_v4(&row, row[2], 0), eqmask8_scalar(&row, row[2], 0));

                    let mut r_s = row;
                    let mut r_v = row;
                    rowpush8_scalar(&mut r_s, 0xCAFE_BABE);
                    rowpush8_v4(&mut r_v, 0xCAFE_BABE);
                    assert_eq!(r_v, r_s);

                    let mut sa = [0i32; 64];
                    for s in &mut sa {
                        *s = ((next_u64(rng) >> 40) as i32) - 500;
                    }
                    assert_eq!(
                        liveset_word64_v4(&sa, -100, 5000),
                        liveset_word64_scalar(&sa, -100, 5000)
                    );
                }

                for with_second in [false, true] {
                    for first_len in [1usize, 3, 4] {
                        for last_len in [first_len, first_len + 6, 15, 16, 23, 32] {
                            let mut pr = [0x4000_0000u32; 48];
                            for p in pr.iter_mut().take(33).skip(1) {
                                *p = ((next_u64(rng) >> 48) as u32) + 100;
                            }
                            let mut k0_s = vec![0x3FFF_FFFFu32; 96];
                            let mut r0_s = vec![0u32; 96];
                            let mut s0_s = vec![0u32; 96];
                            let mut k1_s = vec![0x3FFF_FFFFu32; 96];
                            let mut r1_s = vec![0u32; 96];
                            let mut s1_s = vec![0u32; 96];
                            for idx in 0..96 {
                                k0_s[idx] = ((next_u64(rng) >> 46) as u32) + 500;
                                r0_s[idx] = ((next_u64(rng) >> 60) as u32) + 32;
                                s0_s[idx] = idx as u32;
                                k1_s[idx] = k0_s[idx] + ((next_u64(rng) >> 50) as u32) + 1;
                                r1_s[idx] = r0_s[idx] + 100;
                                s1_s[idx] = (idx as u32) | 0x100;
                            }
                            let (mut k0_v, mut r0_v, mut s0_v) =
                                (k0_s.clone(), r0_s.clone(), s0_s.clone());
                            let (mut k1_v, mut r1_v, mut s1_v) =
                                (k1_s.clone(), r1_s.clone(), s1_s.clone());
                            let base = 2000u32;
                            let dis = 35u32;
                            let step_base = 0x0200_0000u32;
                            if with_second {
                                relax_mid_scalar::<true>(
                                    5, base, &pr, dis, step_base, first_len, last_len, &mut k0_s,
                                    &mut r0_s, &mut s0_s, &mut k1_s, &mut r1_s, &mut s1_s,
                                );
                                relax_mid_v4::<true>(
                                    5, base, &pr, dis, step_base, first_len, last_len, &mut k0_v,
                                    &mut r0_v, &mut s0_v, &mut k1_v, &mut r1_v, &mut s1_v,
                                );
                            } else {
                                relax_mid_scalar::<false>(
                                    5, base, &pr, dis, step_base, first_len, last_len, &mut k0_s,
                                    &mut r0_s, &mut s0_s, &mut k1_s, &mut r1_s, &mut s1_s,
                                );
                                relax_mid_v4::<false>(
                                    5, base, &pr, dis, step_base, first_len, last_len, &mut k0_v,
                                    &mut r0_v, &mut s0_v, &mut k1_v, &mut r1_v, &mut s1_v,
                                );
                            }
                            assert_eq!(
                                (k0_v, r0_v, s0_v, k1_v, r1_v, s1_v),
                                (k0_s, r0_s, s0_s, k1_s, r1_s, s1_s)
                            );
                        }
                    }
                }

                for each_end in [4usize, 11, 16, 19, 32] {
                    let mut pr = [0x3FFF_FFFFu32; 64];
                    for p in pr.iter_mut().take(33).skip(1) {
                        *p = ((next_u64(rng) >> 48) as u32) + 100;
                    }
                    let mut ks = [
                        vec![0x7FFF_FFFFu32; 96],
                        vec![0x7FFF_FFFFu32; 96],
                        vec![0x7FFF_FFFFu32; 96],
                    ];
                    let mut rs = [vec![0u32; 96], vec![0u32; 96], vec![0u32; 96]];
                    let mut cs = [vec![0u32; 96], vec![0u32; 96], vec![0u32; 96]];
                    let mut ls = [vec![0u32; 96], vec![0u32; 96], vec![0u32; 96]];
                    for k in 0..3 {
                        for idx in 0..96 {
                            ks[k][idx] = ((next_u64(rng) >> 46) as u32) + 500;
                            rs[k][idx] = ((next_u64(rng) >> 60) as u32) + 32;
                            cs[k][idx] = ks[k][idx];
                            ls[k][idx] = idx as u32;
                        }
                    }
                    let (mut kv, mut rv, mut cv, mut lv) =
                        (ks.clone(), rs.clone(), cs.clone(), ls.clone());
                    {
                        let [a, b, c] = &mut ks;
                        let [d, e, f] = &mut rs;
                        let [g, h, i] = &mut cs;
                        let [j, k, l] = &mut ls;
                        relax_opt_scalar::<3>(
                            7,
                            1500,
                            &pr,
                            36,
                            0x1100_0000,
                            3,
                            each_end,
                            &mut [a, b, c],
                            &mut [d, e, f],
                            &mut [g, h, i],
                            &mut [j, k, l],
                        );
                    }
                    {
                        let [a, b, c] = &mut kv;
                        let [d, e, f] = &mut rv;
                        let [g, h, i] = &mut cv;
                        let [j, k, l] = &mut lv;
                        relax_opt_v4::<3>(
                            7,
                            1500,
                            &pr,
                            36,
                            0x1100_0000,
                            3,
                            each_end,
                            &mut [a, b, c],
                            &mut [d, e, f],
                            &mut [g, h, i],
                            &mut [j, k, l],
                        );
                    }
                    assert_eq!((kv, rv, cv, lv), (ks, rs, cs, ls));
                }
            }

            if let Some(t) = X64V4Token::summon() {
                check_v4(t, &mut rng);
            }
        }
    }

    #[cfg(all(target_arch = "aarch64", feature = "simd"))]
    #[test]
    fn simd_encoder_primitives_match_scalar() {
        let mut rng = 0x1234_5678_9abc_def1_u64;

        #[attune(wrap)]
        fn check_neon(_t: NeonToken, rng: &mut u64) {
            for diff_at in 0..=32 {
                let mut a = [0x55u8; 32];
                let mut b = [0x55u8; 32];
                for i in 0..32 {
                    let v = (next_u64(rng) >> 56) as u8;
                    a[i] = v;
                    b[i] = v;
                }
                if diff_at < 32 {
                    b[diff_at] ^= 0x01;
                }
                assert_eq!(lcp32_neon(&a, &b), lcp32_scalar(&a, &b));
                assert_eq!(lcp32_neon(&a, &b), diff_at);
            }

            let la = vec![0x33u8; 197];
            let mut lb = la.clone();
            for cut in [0, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128, 196, 197] {
                lb.copy_from_slice(&la);
                if cut < lb.len() {
                    lb[cut] ^= 0x80;
                }
                assert_eq!(lcp_long_neon(&la, &lb, 197), lcp_long_scalar(&la, &lb, 197));
                assert_eq!(lcp_long_neon(&la, &lb, 197), cut);
            }

            for _ in 0..64 {
                let mut slots = [0u32; 16];
                for s in &mut slots {
                    *s = (next_u64(rng) >> 32) as u32;
                }
                let key = (next_u64(rng) >> 32) as u32;
                let keep = 0xF000_0FFF;
                slots[3] = key;
                slots[12] = key ^ 0x00FF_0000;
                assert_eq!(
                    submask16_neon(&slots, key, keep),
                    submask16_scalar(&slots, key, keep)
                );

                let mut ma = [0u8; 48];
                let mut mb = [0u8; 48];
                for i in 0..48 {
                    let v = (next_u64(rng) >> 56) as u8;
                    ma[i] = v;
                    mb[i] = if (next_u64(rng) & 3) == 0 { v ^ 1 } else { v };
                }
                assert_eq!(mismatch48_neon(&ma, &mb), mismatch48_scalar(&ma, &mb));

                let mut row = [0u32; 8];
                for r in &mut row {
                    *r = (next_u64(rng) >> 32) as u32;
                }
                let v = row[5] >> 24;
                assert_eq!(eqmask8_neon(&row, v, 24), eqmask8_scalar(&row, v, 24));
                assert_eq!(
                    eqmask8_neon(&row, row[2], 0),
                    eqmask8_scalar(&row, row[2], 0)
                );

                let mut r_s = row;
                let mut r_n = row;
                rowpush8_scalar(&mut r_s, 0xDEAD_BEEF);
                rowpush8_neon(&mut r_n, 0xDEAD_BEEF);
                assert_eq!(r_n, r_s);

                let mut sa = [0i32; 64];
                for s in &mut sa {
                    *s = ((next_u64(rng) >> 40) as i32) - 500;
                }
                assert_eq!(
                    liveset_word64_neon(&sa, -100, 5000),
                    liveset_word64_scalar(&sa, -100, 5000)
                );
                assert_eq!(
                    liveset_word64_neon(&sa, i32::MIN, i32::MAX),
                    liveset_word64_scalar(&sa, i32::MIN, i32::MAX)
                );
            }
        }

        if let Some(t) = NeonToken::summon() {
            check_neon(t, &mut rng);
        }
    }
}
