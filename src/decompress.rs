//! Bounded misa77 stream decompression for Light, Heavy, and Entropy formats.
//!
//! Light (`0x00`) and Heavy (`0x01`/`0x05`) decompression requires zero heap
//! allocation and works even in `no_std` builds without `alloc`. Entropy
//! (`0x02`) decompression requires the `decode-entropy` feature and retains ~1 MiB of
//! bounded scratch across calls.
//!
//! Based on upstream misa77 v0.9.0 (`8d437fe4`),
//! `src/decompressor_zoo/{light,heavy,entropy}_safe_dimpl.h`.
//! Copyright (c) 2026 Shreyas Ghildiyal. See `LICENSE-MIT`.

#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use enough::Stop;

use crate::error::DecompressionError;
#[cfg(feature = "decode-entropy")]
use crate::header::{BLOCK, CELL, MIN_NEW_MATCH, PREFIX, SMALL, STREAMS, SUFFIX, WORKING_BYTES};
use crate::header::{HEAVY_TAG_S, StreamFormat, StreamHeader, parse_header};
#[cfg(feature = "decode-entropy")]
use crate::{huffman, kernels};

#[cfg(feature = "decode-entropy")]
const BAD: DecompressionError = DecompressionError::BadData;

#[cfg(feature = "decode-entropy")]
const _: () = assert!(
    (2 * BLOCK
        + 2 * (BLOCK / MIN_NEW_MATCH).div_ceil(8)
        + (BLOCK / MIN_NEW_MATCH) * size_of::<u32>())
        + huffman::TABLE_BYTES
        + kernels::WORKSPACE_BYTES
        <= WORKING_BYTES
);

/// Result of a decompression operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct DecompressOutcome {
    /// Number of bytes consumed from the compressed input slice.
    pub input_consumed: usize,
    /// Number of decompressed bytes written to the output buffer.
    pub output_written: usize,
}

#[cfg(feature = "decode-entropy")]
#[derive(Default)]
struct Scratch {
    streams: Vec<u8>,
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        feature = "simd",
        feature = "__unchecked",
        not(feature = "forbid-unsafe")
    ))]
    litpad: Vec<u8>,
    huffman: Option<huffman::Workspace>,
    kernels: Option<kernels::Workspace>,
}

#[cfg(feature = "decode-entropy")]
impl Scratch {
    fn huffman_workspace(&mut self) -> Result<&mut huffman::Workspace, DecompressionError> {
        if self.huffman.is_none() {
            self.huffman = Some(huffman::Workspace::try_new()?);
        }
        self.huffman
            .as_mut()
            .ok_or(DecompressionError::AllocationFailed)
    }

    fn ensure_kernels_workspace(&mut self) -> Result<(), DecompressionError> {
        if self.kernels.is_none() {
            self.kernels = Some(kernels::Workspace::try_new()?);
        }
        Ok(())
    }
}

#[cfg(feature = "decode-entropy")]
struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

#[cfg(feature = "decode-entropy")]
impl<'a> ByteReader<'a> {
    #[inline]
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    #[inline]
    fn bytes(&mut self, n: usize) -> Result<&'a [u8], DecompressionError> {
        let end = self.pos.checked_add(n).ok_or(BAD)?;
        let slice = self.data.get(self.pos..end).ok_or(BAD)?;
        self.pos = end;
        Ok(slice)
    }

    #[inline]
    fn array<const N: usize>(&mut self) -> Result<[u8; N], DecompressionError> {
        let slice = self.bytes(N)?;
        slice.first_chunk::<N>().copied().ok_or(BAD)
    }

    #[inline]
    fn u8(&mut self) -> Result<u8, DecompressionError> {
        Ok(self.array::<1>()?[0])
    }

    #[inline]
    fn u16(&mut self) -> Result<u16, DecompressionError> {
        Ok(u16::from_le_bytes(self.array::<2>()?))
    }

    #[inline]
    fn u24(&mut self) -> Result<usize, DecompressionError> {
        let [a, b, c] = self.array::<3>()?;
        Ok(u32::from_le_bytes([a, b, c, 0]) as usize)
    }
}

#[cfg(feature = "decode-entropy")]
fn valid_flags(flags: &[u8], len: usize, ones: usize) -> bool {
    let padding = (8 - len % 8) % 8;
    if padding != 0 && !flags.last().is_some_and(|&last| last >> (8 - padding) == 0) {
        return false;
    }
    let mut total = 0usize;
    let (words, tail) = flags.as_chunks::<8>();
    for word in words {
        total += u64::from_le_bytes(*word).count_ones() as usize;
    }
    for &byte in tail {
        total += byte.count_ones() as usize;
    }
    total == ones
}

// Check format support before either entry point sizes or allocates the output.
#[inline]
fn supported_header(input: &[u8]) -> Result<StreamHeader, DecompressionError> {
    let header = parse_header(input)?;
    #[cfg(not(feature = "decode-entropy"))]
    if header.format() == StreamFormat::Entropy {
        return Err(DecompressionError::UnsupportedFormat(StreamFormat::Entropy));
    }
    Ok(header)
}

/// Reusable buffer-to-buffer misa77 stream decompressor.
///
/// Automatically dispatches based on the 8-byte outer header:
/// - **Light** (`0x00`) — zero heap allocation.
/// - **Heavy** (`0x01` / `0x05`) — zero heap allocation.
/// - **Entropy** (`0x02`) — requires the `decode-entropy` feature; retains bounded
///   internal scratch (~1 MiB worst case) across calls. Small-mode (`<= 128`
///   bytes) and stored-only Entropy streams allocate nothing.
///
/// Construction via [`Decompressor::new`] never allocates.
///
/// # Example
///
/// ```
/// # #[cfg(feature = "compress")]
/// # {
/// use misa77::{CompressionMode, Compressor, Decompressor, Unstoppable};
///
/// let input = b"misa77 lossless stream roundtrip example";
/// let mut compressor = Compressor::new().with_mode(CompressionMode::LightFast);
/// let mut compressed = vec![0u8; compressor.bound(input.len())];
/// let n = compressor
///     .compress(input, &mut compressed, Unstoppable)
///     .unwrap();
///
/// let mut output = vec![0u8; input.len()];
/// let outcome = Decompressor::new()
///     .decompress(&compressed[..n], &mut output, Unstoppable)
///     .unwrap();
/// assert_eq!(outcome.input_consumed, n);
/// assert_eq!(&output[..outcome.output_written], input);
/// # }
/// ```
#[derive(Default)]
pub struct Decompressor {
    max_output_size: Option<usize>,
    #[cfg(feature = "decode-entropy")]
    scratch: Scratch,
}

impl core::fmt::Debug for Decompressor {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let mut s = f.debug_struct("Decompressor");
        s.field("max_output_size", &self.max_output_size);
        #[cfg(feature = "decode-entropy")]
        s.field("scratch_capacity", &self.scratch.streams.capacity());
        s.finish()
    }
}

impl Decompressor {
    /// Creates a new reusable decompressor with no extra output-size limit
    /// beyond the length of the caller's output buffer.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets an explicit upper bound on declared decompressed output size.
    ///
    /// If a stream header declares more than `max` bytes, [`Self::decompress`]
    /// returns [`DecompressionError::OutputLimitExceeded`] before allocating
    /// scratch or writing to `output`.
    #[inline]
    pub fn with_max_output_size(mut self, max: Option<usize>) -> Self {
        self.max_output_size = max;
        self
    }

    /// Returns the configured maximum decompressed output size, if any.
    #[inline]
    pub const fn max_output_size(&self) -> Option<usize> {
        self.max_output_size
    }

    /// Returns the upper bound in bytes on retained internal scratch memory
    /// used by the safe decoder (~1 MiB with `decode-entropy`,
    /// `0` otherwise, as Light and Heavy streams allocate nothing).
    #[inline]
    pub const fn working_memory_bound() -> usize {
        #[cfg(feature = "decode-entropy")]
        {
            WORKING_BYTES
        }
        #[cfg(not(feature = "decode-entropy"))]
        {
            0
        }
    }

    /// Decompresses a complete misa77 stream (Light, Heavy, or Entropy) from
    /// `input` into `output`.
    ///
    /// - Returns [`DecompressionError::UnsupportedFormat`] if `input` is an
    ///   Entropy stream and this crate was compiled without the `decode-entropy` feature.
    /// - Returns [`DecompressionError::OutputLimitExceeded`] if the header's
    ///   declared size exceeds [`Self::max_output_size`].
    /// - Returns [`DecompressionError::InsufficientSpace`] if `output` is
    ///   smaller than the header's declared decompressed size.
    /// - Returns [`DecompressionError::BadData`] if `input` is truncated,
    ///   corrupt, or contains trailing bytes beyond the stream.
    /// - Writes strictly within `output[..outcome.output_written]` and leaves
    ///   trailing bytes in `output` untouched.
    #[inline]
    pub fn decompress(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        stop: impl Stop,
    ) -> Result<DecompressOutcome, DecompressionError> {
        self.decompress_dyn(input, output, &stop)
    }

    fn decompress_dyn(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        stop: &dyn Stop,
    ) -> Result<DecompressOutcome, DecompressionError> {
        let header = supported_header(input)?;
        stop.check()?;

        let declared = header.decompressed_size();
        if let Some(limit) = self.max_output_size
            && declared > limit as u64
        {
            return Err(DecompressionError::OutputLimitExceeded);
        }
        let out_len =
            usize::try_from(declared).map_err(|_| DecompressionError::InsufficientSpace)?;
        if out_len > output.len() {
            return Err(DecompressionError::InsufficientSpace);
        }

        let dst = &mut output[..out_len];
        match header.format() {
            StreamFormat::Light => crate::light::decode(input, dst, stop)?,
            StreamFormat::Heavy => {
                crate::heavy::decode(input, dst, header.raw_tag() == HEAVY_TAG_S, stop)?
            }
            StreamFormat::Entropy => {
                #[cfg(feature = "decode-entropy")]
                {
                    decode_entropy(input, dst, &mut self.scratch, stop)?;
                }
                #[cfg(not(feature = "decode-entropy"))]
                {
                    return Err(DecompressionError::UnsupportedFormat(StreamFormat::Entropy));
                }
            }
        }
        Ok(DecompressOutcome {
            input_consumed: input.len(),
            output_written: out_len,
        })
    }

    /// Decompresses a complete misa77 stream into a newly allocated [`Vec<u8>`].
    ///
    /// Returns [`DecompressionError::UnsupportedFormat`] for a disabled decoder
    /// or [`DecompressionError::OutputLimitExceeded`] for a size above
    /// [`Self::max_output_size`] before allocating. If the declared length
    /// cannot be allocated, returns [`DecompressionError::AllocationFailed`].
    ///
    /// For untrusted inputs, always configure [`Self::with_max_output_size`].
    /// For zero-allocation steady-state Light/Heavy decoding, prefer
    /// [`Self::decompress`] into a caller-reused buffer.
    #[cfg(feature = "alloc")]
    #[inline]
    pub fn decompress_to_vec(
        &mut self,
        input: &[u8],
        stop: impl Stop,
    ) -> Result<Vec<u8>, DecompressionError> {
        self.decompress_to_vec_dyn(input, &stop)
    }

    #[cfg(feature = "alloc")]
    fn decompress_to_vec_dyn(
        &mut self,
        input: &[u8],
        stop: &dyn Stop,
    ) -> Result<Vec<u8>, DecompressionError> {
        let header = supported_header(input)?;
        stop.check()?;
        let declared = header.decompressed_size();
        if let Some(limit) = self.max_output_size
            && declared > limit as u64
        {
            return Err(DecompressionError::OutputLimitExceeded);
        }
        let out_len =
            usize::try_from(declared).map_err(|_| DecompressionError::AllocationFailed)?;
        let mut out = bytemuck::allocation::try_zeroed_vec::<u8>(out_len)
            .map_err(|_| DecompressionError::AllocationFailed)?;
        let outcome = self.decompress_dyn(input, &mut out, stop)?;
        out.truncate(outcome.output_written);
        Ok(out)
    }
}

// entropy_safe_dimpl.h:301-525. Parse metadata, admit streams, merge offsets,
// replay commands, then undo DELTA for each cell.
#[cfg(feature = "decode-entropy")]
#[allow(clippy::too_many_arguments)]
fn coded_block(
    frame: &[u8],
    input: &mut ByteReader<'_>,
    out: &mut [u8],
    start: usize,
    end: usize,
    mode: u8,
    repeat: &mut usize,
    scratch: &mut Scratch,
    stop: &dyn Stop,
) -> Result<(), DecompressionError> {
    let len = end - start;
    let cmd = input.u24()?;
    let lit = input.u24()?;
    let o1 = input.u24()?;
    let o2 = input.u24()?;
    let o3 = input.u24()?;
    let offsets = o1 + o2 + o3;
    let wide = o2 + o3;
    let coded = input.u16()?;
    if cmd == 0
        || cmd > len
        || lit > len
        || offsets > cmd
        || lit + MIN_NEW_MATCH * offsets > len
        || coded >> STREAMS != 0
    {
        return Err(BAD);
    }
    let strides = if mode & 2 == 0 {
        &[][..]
    } else {
        let strides = input.bytes(end.div_ceil(CELL) - start / CELL)?;
        if strides.iter().any(|&s| usize::from(s) > PREFIX) {
            return Err(BAD);
        }
        strides
    };
    let sizes = [
        cmd,
        lit,
        o1,
        o2,
        o2,
        o3,
        o3,
        o3,
        offsets.div_ceil(8),
        wide.div_ceil(8),
    ];
    let mut wire_sizes = sizes;
    let mut scratch_len = 0usize;
    for (i, count) in sizes.into_iter().enumerate() {
        if coded & (1 << i) != 0 {
            if count == 0 {
                return Err(BAD);
            }
            wire_sizes[i] = input.u24()?;
            scratch_len += count;
        }
    }
    let stream_len = scratch_len + 264;
    scratch
        .streams
        .try_reserve_exact(stream_len.saturating_sub(scratch.streams.len()))
        .map_err(|_| DecompressionError::AllocationFailed)?;
    if scratch.streams.len() < stream_len {
        scratch.streams.resize(stream_len, 0);
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        feature = "simd",
        feature = "__unchecked",
        not(feature = "forbid-unsafe")
    ))]
    let padded_literals = lit + 15 * cmd + 16;
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        feature = "simd",
        feature = "__unchecked",
        not(feature = "forbid-unsafe")
    ))]
    {
        scratch
            .litpad
            .try_reserve_exact(padded_literals.saturating_sub(scratch.litpad.len()))
            .map_err(|_| DecompressionError::AllocationFailed)?;
        if scratch.litpad.len() < padded_literals {
            scratch.litpad.resize(padded_literals, 0);
        }
    }

    let mut wire_streams = [None; STREAMS];
    let mut extended_wire = [None; STREAMS];
    let mut decoded_positions = [(0usize, 0usize); STREAMS];
    let mut decoded_at = 0usize;
    let mut literal_wire = None;
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        feature = "simd",
        feature = "__unchecked",
        not(feature = "forbid-unsafe")
    ))]
    let mut literal_in_litpad = false;

    for (i, wire_size) in wire_sizes.into_iter().enumerate() {
        let stream_start = input.pos;
        let stream = input.bytes(wire_size)?;
        if coded & (1 << i) == 0 {
            wire_streams[i] = Some(stream);
            extended_wire[i] = Some(&frame[8 + stream_start..]);
            if i == 1 {
                literal_wire = Some(&frame[8 + stream_start..]);
            }
        } else {
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "sse2",
                feature = "simd",
                feature = "__unchecked",
                not(feature = "forbid-unsafe")
            ))]
            if i == 1 {
                let ws = scratch.huffman_workspace()?;
                let _ = ws;
                let Scratch {
                    litpad, huffman, ..
                } = scratch;
                let ws = huffman
                    .as_mut()
                    .ok_or(DecompressionError::AllocationFailed)?;
                huffman::decode(stream, &mut litpad[..sizes[i]], ws, stop)?;
                literal_in_litpad = true;
                continue;
            }
            let _ = scratch.huffman_workspace()?;
            let Scratch {
                streams, huffman, ..
            } = scratch;
            let ws = huffman
                .as_mut()
                .ok_or(DecompressionError::AllocationFailed)?;
            let end = decoded_at + sizes[i];
            huffman::decode(stream, &mut streams[decoded_at..end], ws, stop)?;
            decoded_positions[i] = (decoded_at, sizes[i]);
            decoded_at = end;
        }
    }

    scratch.ensure_kernels_workspace()?;
    let decoded_streams = scratch.streams.as_slice();
    let streams: [&[u8]; STREAMS] = core::array::from_fn(|i| {
        wire_streams[i].unwrap_or_else(|| {
            let (start, len) = decoded_positions[i];
            &decoded_streams[start..start + len]
        })
    });
    let extended_streams: [&[u8]; STREAMS] = core::array::from_fn(|i| {
        extended_wire[i].unwrap_or_else(|| {
            let (start, _) = decoded_positions[i];
            &decoded_streams[start..]
        })
    });
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        feature = "simd",
        feature = "__unchecked",
        not(feature = "forbid-unsafe")
    )))]
    let literals_tail = literal_wire.unwrap_or_else(|| {
        let start = decoded_positions[1].0;
        &decoded_streams[start..]
    });
    let [
        commands,
        _literals,
        low1,
        low2,
        high2,
        low3,
        mid3,
        high3,
        f1,
        f2,
    ] = streams;
    if !valid_flags(f1, offsets, wide) || !valid_flags(f2, wide, o3) {
        return Err(BAD);
    }

    let new_commands = kernels::count_new_commands(commands, stop)?;
    if new_commands != offsets {
        return Err(BAD);
    }

    let [_, _, xlow1, xlow2, xhigh2, xlow3, xmid3, xhigh3, _, _] = extended_streams;
    let planes = kernels::OffsetPlanes {
        exact: [low1, low2, high2, low3, mid3, high3, f1, f2],
        extended: [xlow1, xlow2, xhigh2, xlow3, xmid3, xhigh3],
    };

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        feature = "simd",
        feature = "__unchecked",
        not(feature = "forbid-unsafe")
    ))]
    let literal_source = {
        if !literal_in_litpad {
            let literals_tail = literal_wire.unwrap_or_else(|| {
                let start = decoded_positions[1].0;
                &decoded_streams[start..]
            });
            scratch.litpad[..lit].copy_from_slice(&literals_tail[..lit]);
        }
        &scratch.litpad[..]
    };
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        feature = "simd",
        feature = "__unchecked",
        not(feature = "forbid-unsafe")
    )))]
    let literal_source = literals_tail;

    let kernels_ws = scratch
        .kernels
        .as_mut()
        .ok_or(DecompressionError::AllocationFailed)?;

    if mode & 1 != 0 {
        kernels::merge_and_run_commands::<true>(
            planes,
            commands,
            literal_source,
            lit,
            out,
            start,
            end,
            repeat,
            kernels_ws,
            stop,
        )?;
    } else {
        kernels::merge_and_run_commands::<false>(
            planes,
            commands,
            literal_source,
            lit,
            out,
            start,
            end,
            repeat,
            kernels_ws,
            stop,
        )?;
    }

    let mut at = start;
    for &stride in strides {
        stop.check()?;
        let stop_at = ((at / CELL + 1) * CELL).min(end);
        if stride != 0 {
            kernels::delta_restore(&mut out[..stop_at], at, usize::from(stride));
        }
        at = stop_at;
    }
    Ok(())
}

// entropy_safe_dimpl.h:528-614. Caller has already validated the 8-byte header
// and sliced `out` to the exact declared decompressed length.
#[cfg(feature = "decode-entropy")]
fn decode_entropy(
    frame: &[u8],
    out: &mut [u8],
    scratch: &mut Scratch,
    stop: &dyn Stop,
) -> Result<(), DecompressionError> {
    if out.len() <= SMALL {
        let mut input = ByteReader::new(&frame[8..]);
        let raw = input.bytes(out.len())?;
        if input.remaining() != 0 {
            return Err(BAD);
        }
        out.copy_from_slice(raw);
        return Ok(());
    }
    let raw_at = frame
        .len()
        .checked_sub(PREFIX + SUFFIX)
        .filter(|&at| at >= 8)
        .ok_or(BAD)?;
    let raw = &frame[raw_at..];
    let mut input = ByteReader::new(&frame[8..raw_at]);
    let end = out.len() - SUFFIX;
    out[..PREFIX].copy_from_slice(&raw[..PREFIX]);
    let mut start = PREFIX;
    let mut repeat = PREFIX;
    while start < end {
        stop.check()?;
        let stop_at = ((start / BLOCK + 1) * BLOCK).min(end);
        match input.u8()? {
            mode @ 0..=3 => coded_block(
                frame,
                &mut input,
                out,
                start,
                stop_at,
                mode,
                &mut repeat,
                scratch,
                stop,
            )?,
            4 => out[start..stop_at].copy_from_slice(input.bytes(stop_at - start)?),
            _ => return Err(BAD),
        }
        start = stop_at;
    }
    if input.remaining() != 0 {
        return Err(BAD);
    }
    out[end..].copy_from_slice(&raw[PREFIX..]);
    Ok(())
}
