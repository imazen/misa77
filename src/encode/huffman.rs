//! 12-lane canonical Huffman encoder for misa77 Entropy sub-streams.
//!
//! Based on misa77 v0.9.0 (`8d437fe4`).
//! Copyright (c) 2026 Shreyas Ghildiyal. See `LICENSE-MIT`.

use crate::header::huffman::{LANES, MAX_BITS, SIZE_BYTES};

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

/// Builds optimal length-limited canonical Huffman code lengths (`<= MAX_BITS = 11`)
/// using package-merge over a 256-symbol alphabet. Absent symbols get length 0;
/// a singleton symbol gets length 1. Returns total code bits.
#[inline(never)]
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
#[inline(never)]
pub(crate) fn coded_size(input: &[u8], lengths: &[u8; 256]) -> Option<usize> {
    if input.is_empty() {
        return None;
    }
    let mut bits = [0usize; LANES];
    let mut missing = false;
    let mut chunks = input.rchunks_exact(LANES);
    for chunk in &mut chunks {
        for k in 0..LANES {
            let l = usize::from(lengths[usize::from(chunk[LANES - 1 - k])]);
            missing |= l == 0;
            bits[k] += l;
        }
    }
    for (k, &b) in chunks.remainder().iter().rev().enumerate() {
        let l = usize::from(lengths[usize::from(b)]);
        missing |= l == 0;
        bits[k] += l;
    }
    if missing {
        return None;
    }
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
#[inline(never)]
pub(crate) fn encode_with_lengths(
    input: &[u8],
    lengths: &[u8; 256],
    output: &mut alloc::vec::Vec<u8>,
) {
    // Packed `(code << 8) | width` halves L1 lookup footprint (1 KiB vs 3 KiB).
    let mut cw = [0u32; 256];
    if codes(lengths, |symbol, len, bits| {
        cw[symbol] = (u32::from(bits) << 8) | (len as u32);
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
            let entry = cw[usize::from(input[n - 1 - j])];
            bits |= u64::from(entry >> 8) << count;
            count += (entry & 0xff) as usize;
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
#[cfg(test)]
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_tables_leave_output_unchanged() {
        let mut output = alloc::vec![0xa5];
        for widths in [&[][..], &[1, 1, 1], &[2, 2], &[MAX_BITS as u8 + 1]] {
            let mut lengths = [0; 256];
            lengths[..widths.len()].copy_from_slice(widths);
            encode_with_lengths(&[0], &lengths, &mut output);
            assert_eq!(output, [0xa5], "widths {widths:?}");
        }
    }

    #[test]
    fn coded_size_checks_missing_symbols_and_lane_size_limit() {
        let freqs = [u64::MAX; 256];
        let lengths = build_lengths(&freqs);
        assert_eq!(lengths, [8; 256]);
        let limit = usize::from(u16::MAX) * LANES;
        let input = alloc::vec![0; limit + 1];
        assert!(coded_size(&input[..limit], &lengths).is_some());
        assert_eq!(coded_size(&input, &lengths), None);
        assert_eq!(coded_size(&[0], &[0; 256]), None);
    }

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
