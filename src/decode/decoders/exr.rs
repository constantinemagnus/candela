//! `OpenEXR` decoder backend powered by `exr`.
//!
//! Per the `OpenEXR` specification, alpha is associated (premultiplied), samples
//! are linear-light, and missing chromaticities default to Rec.709/D65.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::io::Cursor;
use std::sync::OnceLock;

use exr::block::chunk::CompressedBlock;
use exr::block::reader::ChunksReader;
use exr::compression::Compression;
use exr::meta::attribute::{LineOrder, SampleType};
use exr::meta::header::Header;
use exr::meta::{BlockDescription, MetaData};
use exr::prelude::{ReadChannels, ReadLayers, ReadSpecificChannel, Vec2, read};

use super::pipeline::{
    AlphaMode, ColorSpec, DirectPlan, DirectStats, Orientation, PixelData, Primaries, RawImage,
    allocate_vec, validate_image_memory,
};
use crate::color::{HDR_REFERENCE_WHITE_NITS, SourceIntensityTarget};
use crate::decode::{DecodeError, DecodeLimits, LinearUnit, MAX_FINITE_F16};
use crate::units::{u64_from_usize, usize_from_u32};
use crate::zenith_viewer::{
    GpuFinalizeParams, RawStream, STREAM_CHUNK_BYTES, StreamPixelFormat, row_chunk_buffer,
};

#[derive(Clone, Copy)]
enum ExrLayerChannels {
    Rgb { has_alpha: bool },
    Gray { has_alpha: bool },
}

pub(super) fn decode(
    bytes: &[u8],
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
) -> Result<RawImage<'_>, DecodeError> {
    // Pass 1: inspect headers before allocating pixel buffers.
    let meta = MetaData::read_from_buffered(Cursor::new(bytes), false)
        .map_err(|error| DecodeError::Decoder(Box::new(error)))?;

    let (selected_layer, header, layer_kind) = select_first_displayable_layer(&meta)?;
    let width = u32::try_from(header.layer_size.width()).map_err(|_| DecodeError::SizeOverflow)?;
    let height =
        u32::try_from(header.layer_size.height()).map_err(|_| DecodeError::SizeOverflow)?;

    let (channels, alpha) = layer_channels(layer_kind);

    let sample_count = usize_from_u32(width)
        .checked_mul(usize_from_u32(height))
        .and_then(|pixels| pixels.checked_mul(channels))
        .ok_or(DecodeError::SizeOverflow)?;
    let decode_bytes = sample_count
        .checked_mul(size_of::<f32>())
        .ok_or(DecodeError::SizeOverflow)?;
    let decode_bytes_u64 = u64_from_usize(decode_bytes);
    // Bound against the largest block across all headers in the file because
    // `exr::block::chunk::Chunk::read` sizes each chunk from the chunk's own
    // part number.
    let single_block_working = max_block_working_bytes(&meta)?;
    let (parallel, concurrency) = select_decode_concurrency(
        width,
        height,
        alpha.stored_channels(),
        decode_bytes_u64,
        single_block_working,
        limits,
        maximum_retained_bytes,
    )?;
    let block_working_total = single_block_working
        .checked_mul(concurrency)
        .and_then(|total| decode_bytes_u64.checked_add(total))
        .ok_or(DecodeError::SizeOverflow)?;
    validate_reachable_chunks(
        bytes,
        &meta,
        selected_layer,
        width,
        height,
        alpha.stored_channels(),
        block_working_total,
        concurrency,
        limits,
        maximum_retained_bytes,
    )?;

    // Pass 2: decode the selected layer into the pre-allocated f32 buffer.
    let samples = read_layer_samples(
        bytes,
        layer_kind,
        width,
        height,
        channels,
        sample_count,
        parallel,
    )?;
    Ok(layer_raw_image(
        header,
        width,
        height,
        PixelData::F32 { samples, channels },
        alpha,
    ))
}

/// Channel count and alpha mode of a layer's display channels.
const fn layer_channels(layer_kind: ExrLayerChannels) -> (usize, AlphaMode) {
    match layer_kind {
        ExrLayerChannels::Rgb { has_alpha: false } => (3, AlphaMode::Opaque),
        ExrLayerChannels::Rgb { has_alpha: true } => (4, AlphaMode::Associated),
        ExrLayerChannels::Gray { has_alpha: false } => (1, AlphaMode::Opaque),
        ExrLayerChannels::Gray { has_alpha: true } => (2, AlphaMode::Associated),
    }
}

/// Bytes of the largest decompressed block of `header`, over all its channels,
/// including auxiliary ones the display ignores.
///
/// INVARIANT: computed in checked `u64`, never through `exr`'s unchecked
/// `Header::max_block_byte_size`, which wraps `usize` on wasm32 for crafted
/// widths and channel counts (`block_size_counts_every_channel_without_wrapping`).
fn checked_max_block_byte_size(header: &Header) -> Result<u64, DecodeError> {
    let pixel_bytes = header
        .channels
        .list
        .iter()
        .try_fold(0_u64, |total, channel| {
            total.checked_add(match channel.sample_type {
                SampleType::F16 => 2,
                SampleType::F32 | SampleType::U32 => 4,
            })
        })
        .ok_or(DecodeError::SizeOverflow)?;
    let block_pixels = match header.blocks {
        BlockDescription::Tiles(tiles) => u64_from_usize(tiles.tile_size.width())
            .checked_mul(u64_from_usize(tiles.tile_size.height())),
        BlockDescription::ScanLines => u64_from_usize(header.compression.scan_lines_per_block())
            .checked_mul(u64_from_usize(header.layer_size.width())),
    }
    .ok_or(DecodeError::SizeOverflow)?;
    pixel_bytes
        .checked_mul(block_pixels)
        .ok_or(DecodeError::SizeOverflow)
}

/// Working memory `exr` holds while decoding one block of `header`: one
/// compressed and one decompressed block. Also verifies `max_block` fits
/// `usize` so `exr`'s internal `Chunk::read` cannot wrap on 32-bit targets.
fn block_working_bytes(header: &Header) -> Result<u64, DecodeError> {
    let max_block = checked_max_block_byte_size(header)?;
    let _ = usize::try_from(max_block).map_err(|_| DecodeError::SizeOverflow)?;
    max_block.checked_mul(2).ok_or(DecodeError::SizeOverflow)
}

/// Largest single-block working memory across every header in `meta`.
fn max_block_working_bytes(meta: &MetaData) -> Result<u64, DecodeError> {
    meta.headers.iter().try_fold(0_u64, |largest, header| {
        Ok(largest.max(block_working_bytes(header)?))
    })
}

/// Picks parallel or sequential EXR decompression so concurrent in-flight
/// blocks never exceed `limits`. Always validates at least one block pair.
fn select_decode_concurrency(
    width: u32,
    height: u32,
    stored_channels: usize,
    decode_bytes: u64,
    single_block_working: u64,
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
) -> Result<(bool, u64), DecodeError> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        // `exr`'s parallel decompressor uses its own thread pool plus up to
        // two queued in-flight blocks (`exr/src/block/reader.rs`).
        let threads = u64_from_usize(
            std::thread::available_parallelism()
                .map_or(1, std::num::NonZeroUsize::get)
                .max(rayon::current_num_threads()),
        );
        let in_flight = threads.saturating_add(2);
        if threads > 1
            && let Some(parallel_working) = single_block_working.checked_mul(in_flight)
            && let Some(extra) = decode_bytes.checked_add(parallel_working)
            && validate_image_memory(
                width,
                height,
                stored_channels,
                extra,
                limits,
                maximum_retained_bytes,
            )
            .is_ok()
        {
            return Ok((true, in_flight));
        }
    }
    let extra = decode_bytes
        .checked_add(single_block_working)
        .ok_or(DecodeError::SizeOverflow)?;
    validate_image_memory(
        width,
        height,
        stored_channels,
        extra,
        limits,
        maximum_retained_bytes,
    )?;
    Ok((false, 1))
}

const fn is_dwa(compression: Compression) -> bool {
    matches!(compression, Compression::DWAA(_) | Compression::DWAB(_))
}

/// Worst-case working bytes `exr`'s DWA decoder + `zune-inflate` will allocate
/// from a chunk's 11-counter DWA header (`exr/src/compression/dwa/chunk_header.rs`).
fn dwa_chunk_working_bytes(compressed: &[u8]) -> Result<u64, DecodeError> {
    const DWA_HEADER_BYTES: usize = 11 * 8;
    if compressed.len() < DWA_HEADER_BYTES {
        return Err(DecodeError::Decoder(Box::new(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "truncated OpenEXR DWA chunk header",
        ))));
    }
    let counter = |index: usize| -> Result<u64, DecodeError> {
        let start = index * 8;
        let value = u64::from_le_bytes(
            compressed[start..start + 8]
                .try_into()
                .expect("8-byte DWA counter"),
        );
        if value > i64::MAX as u64 || usize::try_from(value).is_err() {
            return Err(DecodeError::SizeOverflow);
        }
        Ok(value)
    };
    let unknown_uncompressed = counter(1)?;
    let rle_uncompressed = counter(6)?;
    let rle_raw = counter(7)?;
    // `unpack_rle_tokens` stops on equality (`len != expected`), so a 2-byte
    // repeat token can expand 64x past `rle_raw` before halting.
    let rle_worst = rle_uncompressed
        .checked_mul(64)
        .ok_or(DecodeError::SizeOverflow)?
        .max(rle_raw);
    // AC: inflate Vec<u8> (2*ac_count) + Vec<u16> (2*ac_count) = 4*ac_count.
    let ac_bytes = counter(8)?
        .checked_mul(4)
        .ok_or(DecodeError::SizeOverflow)?;
    // DC: inflate + undo_zip_reconstruct (deltas + out) + Vec<u16> = 8*dc_count.
    let dc_bytes = counter(9)?
        .checked_mul(8)
        .ok_or(DecodeError::SizeOverflow)?;
    unknown_uncompressed
        .checked_add(rle_uncompressed)
        .and_then(|total| total.checked_add(rle_worst))
        .and_then(|total| total.checked_add(ac_bytes))
        .and_then(|total| total.checked_add(dc_bytes))
        .ok_or(DecodeError::SizeOverflow)
}

/// Pre-validates compressed chunks reachable for `selected_layer` before
/// calling `exr`'s decompressors:
/// - In multipart files, rejects chunks whose part number != `selected_layer`.
/// - For DWAA/DWAB layers, enforces `limits` on every chunk's declared DWA
///   section-size counters before `zune-inflate` allocates from them.
#[expect(clippy::too_many_arguments)]
fn validate_reachable_chunks(
    bytes: &[u8],
    meta: &MetaData,
    selected_layer: usize,
    width: u32,
    height: u32,
    stored_channels: usize,
    base_extra_bytes: u64,
    concurrency: u64,
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
) -> Result<(), DecodeError> {
    let check_multipart = meta.headers.len() > 1;
    let check_dwa = meta
        .headers
        .get(selected_layer)
        .is_some_and(|header| is_dwa(header.compression));
    if !check_multipart && !check_dwa {
        return Ok(());
    }
    let reader = exr::block::read(Cursor::new(bytes), false)
        .map_err(|error| DecodeError::Decoder(Box::new(error)))?;
    let chunks = reader
        .filter_chunks(false, |_, _, block| {
            block.layer == selected_layer && block.level == Vec2(0, 0)
        })
        .map_err(|error| DecodeError::Decoder(Box::new(error)))?;
    for chunk in chunks {
        let chunk = chunk.map_err(|error| DecodeError::Decoder(Box::new(error)))?;
        if chunk.layer_index != selected_layer {
            return Err(DecodeError::Decoder(Box::new(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "OpenEXR chunk part number does not match selected layer",
            ))));
        }
        if check_dwa {
            let compressed = match &chunk.compressed_block {
                CompressedBlock::ScanLine(block) => block.compressed_pixels_le.as_slice(),
                CompressedBlock::Tile(block) => block.compressed_pixels_le.as_slice(),
                CompressedBlock::DeepScanLine(_) | CompressedBlock::DeepTile(_) => {
                    return Err(DecodeError::Decoder(Box::new(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "unexpected deep block in flat OpenEXR layer",
                    ))));
                }
            };
            // `exr` stores incompressible DWA chunks raw when `len == expected_byte_size`.
            let header = &meta.headers[selected_layer];
            let expected_raw = header
                .get_block_data_indices(&chunk.compressed_block)
                .and_then(|coords| header.get_absolute_block_pixel_coordinates(coords))
                .ok()
                .and_then(|bounds| {
                    bounds
                        .size
                        .area()
                        .checked_mul(header.channels.bytes_per_pixel)
                });
            if expected_raw == Some(compressed.len()) {
                continue;
            }
            let dwa_working = dwa_chunk_working_bytes(compressed)?;
            let extra = dwa_working
                .checked_mul(concurrency)
                .and_then(|total| base_extra_bytes.checked_add(total))
                .ok_or(DecodeError::SizeOverflow)?;
            validate_image_memory(
                width,
                height,
                stored_channels,
                extra,
                limits,
                maximum_retained_bytes,
            )?;
        }
    }
    Ok(())
}

/// The [`RawImage`] of one layer: its chromaticities (Rec.709/D65 when
/// missing), white luminance and the linear float sanitizing.
fn layer_raw_image(
    header: &Header,
    width: u32,
    height: u32,
    pixels: PixelData,
    alpha: AlphaMode,
) -> RawImage<'static> {
    let color =
        header
            .shared_attributes
            .chromaticities
            .map_or_else(ColorSpec::linear_rec709, |c| {
                ColorSpec::linear_primaries(Primaries {
                    white: [f64::from(c.white.0), f64::from(c.white.1)],
                    red: [f64::from(c.red.0), f64::from(c.red.1)],
                    green: [f64::from(c.green.0), f64::from(c.green.1)],
                    blue: [f64::from(c.blue.0), f64::from(c.blue.1)],
                })
            });

    let linear_unit = match header.own_attributes.white_luminance {
        Some(nits) if nits.is_finite() && nits > 0.0 => LinearUnit {
            nits,
            assumed: false,
        },
        _ => LinearUnit {
            nits: HDR_REFERENCE_WHITE_NITS,
            assumed: true,
        },
    };

    RawImage {
        svg: None,
        width,
        height,
        pixels,
        alpha,
        is_cmyk: false,
        orientation: Orientation::Identity,
        color,
        intensity_target: SourceIntensityTarget::REFERENCE_WHITE,
        linear_unit: Some(linear_unit),
        exif: None,
        xmp: None,
        sanitize_non_finite: true,
        clamp_to_nominal_range: false,
        gain_map: None,
    }
}

/// Positive infinity, NaN and negative infinity in `f16` bits.
const F16_EXPONENT_MASK: u16 = 0x7C00;
const F16_POSITIVE_INFINITY: u16 = 0x7C00;
const F16_SIGN: u16 = 0x8000;
const F16_ONE: u16 = 0x3C00;
/// `MAX_FINITE_F16` in bits.
const F16_MAX_FINITE: u16 = 0x7BFF;

/// `pipeline::sanitize_float` on `f16` bits: `+Inf` becomes the largest
/// finite value, `-Inf` and NaN become zero.
#[inline]
const fn sanitize_color_bits(bits: u16) -> u16 {
    if bits & F16_EXPONENT_MASK != F16_EXPONENT_MASK {
        bits
    } else if bits == F16_POSITIVE_INFINITY {
        F16_MAX_FINITE
    } else {
        0
    }
}

/// `pipeline::finite_alpha` on `f16` bits: non-finite alpha becomes zero,
/// finite alpha clamps to `[0, 1]` (keeping `-0`, as `f32::clamp` does).
#[inline]
const fn sanitize_alpha_bits(bits: u16) -> u16 {
    if bits & F16_EXPONENT_MASK == F16_EXPONENT_MASK {
        0
    } else if bits & F16_SIGN != 0 {
        if bits == F16_SIGN { F16_SIGN } else { 0 }
    } else if bits > F16_ONE {
        F16_ONE
    } else {
        bits
    }
}

/// Every `f16` bit pattern as `f32`, for the statistics of HALF streams.
fn half_to_f32_table() -> &'static [f32] {
    static TABLE: OnceLock<Box<[f32]>> = OnceLock::new();
    TABLE.get_or_init(|| {
        (0..=u16::MAX)
            .map(|bits| half::f16::from_bits(bits).to_f32())
            .collect()
    })
}

/// Where the display channels of a flat HALF scanline layer sit in each line
/// of its blocks, whose channels are stored one after another.
struct HalfLayout {
    width: usize,
    height: usize,
    line_bytes: usize,
    /// Byte offsets of red, green and blue (all luma for gray) and alpha.
    color_offsets: [usize; 3],
    alpha_offset: Option<usize>,
    increasing_y: bool,
}

impl HalfLayout {
    fn new(header: &Header, layer_kind: ExrLayerChannels) -> Option<Self> {
        if header.deep
            || header.blocks != BlockDescription::ScanLines
            || header
                .channels
                .list
                .iter()
                .any(|channel| channel.sampling != Vec2(1, 1))
        {
            return None;
        }
        let width = header.layer_size.width();
        // Each line stores the channels one after another, `width` samples each.
        let channel_bytes = |channel: &exr::meta::attribute::ChannelDescription| {
            width.checked_mul(match channel.sample_type {
                SampleType::F16 => 2,
                SampleType::F32 | SampleType::U32 => 4,
            })
        };
        let mut line_bytes = 0_usize;
        for channel in &header.channels.list {
            line_bytes = line_bytes.checked_add(channel_bytes(channel)?)?;
        }
        // `Some(Some(offset))` for a HALF channel, `Some(None)` for another type.
        let half_offset = |name: &str| {
            let mut offset = 0_usize;
            for channel in &header.channels.list {
                if channel.name.as_slice() == name.as_bytes() {
                    return Some((channel.sample_type == SampleType::F16).then_some(offset));
                }
                offset += channel_bytes(channel)?;
            }
            None
        };
        // `??` leaves for the CPU path when a channel is missing or not HALF.
        let (color_offsets, has_alpha) = match layer_kind {
            ExrLayerChannels::Rgb { has_alpha } => (
                [half_offset("R")??, half_offset("G")??, half_offset("B")??],
                has_alpha,
            ),
            ExrLayerChannels::Gray { has_alpha } => ([half_offset("Y")??; 3], has_alpha),
        };
        let alpha_offset = if has_alpha {
            Some(half_offset("A")??)
        } else {
            None
        };
        Some(Self {
            width,
            height: header.layer_size.height(),
            line_bytes,
            color_offsets,
            alpha_offset,
            increasing_y: header.line_order == LineOrder::Increasing,
        })
    }

    /// Converts one line, whose samples `decode` reads (native-endian in
    /// decompressed blocks, little-endian in the file), to sanitized RGBA16F
    /// little-endian bytes.
    fn convert_line(&self, line: &[u8], destination: &mut [u8], decode: fn([u8; 2]) -> u16) {
        let sample =
            |offset: usize, x: usize| decode([line[offset + 2 * x], line[offset + 2 * x + 1]]);
        for (x, pixel) in destination.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let [red, green, blue] = self
                .color_offsets
                .map(|offset| sanitize_color_bits(sample(offset, x)));
            let alpha = self
                .alpha_offset
                .map_or(F16_ONE, |offset| sanitize_alpha_bits(sample(offset, x)));
            for (bytes, bits) in pixel
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip([red, green, blue, alpha])
            {
                *bytes = bits.to_le_bytes();
            }
        }
    }
}

/// Adds the pixels of sanitized RGBA16F rows to `stats`, as `finalize` does for
/// linear premultiplied sources kept premultiplied.
fn add_half_stats(stats: &mut DirectStats<'_>, rows: &[u8]) {
    let table = half_to_f32_table();
    let value = |low: u8, high: u8| table[usize::from(u16::from_le_bytes([low, high]))];
    for &[r0, r1, g0, g1, b0, b1, a0, a1] in rows.as_chunks::<8>().0 {
        let linear = [value(r0, r1), value(g0, g1), value(b0, b1)];
        // Opaque pixels count like premultiplied ones with alpha 1: their
        // color is sanitized, so `sanitize_for_f16(v / 1.0) == v`.
        stats.add_premultiplied(linear, value(a0, a1));
    }
}

/// Zenith's `OpenEXR` fast path: streams a single flat HALF scanline layer as
/// sanitized raw linear RGBA16F rows for the renderer to finalize on the GPU,
/// without the `f32` decode buffer, the `f32 -> f16` round trip or the
/// canonical store. In-order blocks stream as they decompress; only blocks
/// that arrive ahead of their turn are held back.
///
/// Returns `Ok(None)`, with nothing written, for any file that needs the CPU
/// path: several layers, tiles, subsampling, non-HALF display channels,
/// sizes beyond `max_texture_dim`, or stream buffers beyond `limits`.
///
/// # Errors
///
/// Returns a decode error once streaming began, or the error of `write`.
/// Size overflow or `exr`'s block working memory beyond `limits` returns an
/// error before anything is written: the CPU path would hold the same blocks,
/// so falling back cannot help.
pub(super) fn try_stream_half(
    bytes: &[u8],
    limits: DecodeLimits,
    max_texture_dim: u32,
    write: &mut dyn FnMut(&[u8]) -> Result<(), String>,
) -> Result<Option<RawStream>, String> {
    let Some(HalfStreamPlan {
        layout,
        plan,
        params,
        pending_budget,
        uncompressed_lines,
    }) = plan_half_stream(bytes, limits, max_texture_dim).map_err(|error| error.to_string())?
    else {
        return Ok(None);
    };
    let finish = |plan: DirectPlan, stats| {
        plan.into_stream(
            SourceIntensityTarget::REFERENCE_WHITE,
            &stats,
            (params.src_width, params.src_height),
            StreamPixelFormat::RawLinearRgba16F(params),
        )
    };
    if let Some(lines) = uncompressed_lines {
        let mut stats = DirectStats::new(&plan);
        stream_uncompressed_lines(bytes, &lines, &layout, &mut stats, write)?;
        let stats = stats.into_stats();
        return Ok(Some(finish(plan, stats)));
    }
    let Ok(reader) = exr::block::read(Cursor::new(bytes), false) else {
        return Ok(None);
    };
    let Ok(chunks) = reader.filter_chunks(false, |_, _, block| {
        block.layer == 0 && block.level == Vec2(0, 0)
    }) else {
        return Ok(None);
    };
    let row_bytes = layout.width * 8;
    let mut rows = RowStream::new(row_bytes, layout.height, pending_budget, write)?;
    let mut stats = DirectStats::new(&plan);
    let mut converted = Vec::new();
    for block in chunks.sequential_decompressor(false) {
        let block = block.map_err(|error| DecodeError::Decoder(Box::new(error)).to_string())?;
        let top = block.index.pixel_position.y();
        let lines = block.index.pixel_size.y();
        if block.index.pixel_size.x() != layout.width
            || block.index.pixel_position.x() != 0
            || top
                .checked_add(lines)
                .is_none_or(|bottom| bottom > layout.height)
            || block.data.len() != lines * layout.line_bytes
        {
            return Err(malformed_block().to_string());
        }
        converted.clear();
        converted
            .try_reserve_exact(lines * row_bytes)
            .map_err(|source| {
                DecodeError::ScratchAllocation {
                    required: lines * row_bytes,
                    source,
                }
                .to_string()
            })?;
        converted.resize(lines * row_bytes, 0);
        for (line, destination) in block
            .data
            .chunks_exact(layout.line_bytes)
            .zip(converted.chunks_exact_mut(row_bytes))
        {
            layout.convert_line(line, destination, u16::from_ne_bytes);
        }
        add_half_stats(&mut stats, &converted);
        rows.push(top, &converted)?;
    }
    rows.finish()?;
    let stats = stats.into_stats();
    Ok(Some(finish(plan, stats)))
}

/// Streams an uncompressed file's validated scanlines straight from `bytes`
/// into the chunk buffer: no block allocations and no intermediate copy.
fn stream_uncompressed_lines(
    bytes: &[u8],
    lines: &[usize],
    layout: &HalfLayout,
    stats: &mut DirectStats<'_>,
    write: &mut dyn FnMut(&[u8]) -> Result<(), String>,
) -> Result<(), String> {
    let row_bytes = layout.width * 8;
    let (mut buffer, rows_per_chunk) = row_chunk_buffer(row_bytes)?;
    for batch in lines.chunks(rows_per_chunk) {
        let chunk = &mut buffer[..batch.len() * row_bytes];
        for (&start, row) in batch.iter().zip(chunk.chunks_exact_mut(row_bytes)) {
            let line = start
                .checked_add(layout.line_bytes)
                .and_then(|end| bytes.get(start..end))
                .ok_or_else(|| malformed_block().to_string())?;
            layout.convert_line(line, row, u16::from_le_bytes);
        }
        add_half_stats(stats, chunk);
        write(chunk)?;
    }
    Ok(())
}

/// `N` bytes of `bytes` at `at`, if they are all there.
fn bytes_at<const N: usize>(bytes: &[u8], at: usize) -> Option<[u8; N]> {
    bytes.get(at..at.checked_add(N)?)?.try_into().ok()
}

/// Where each scanline's samples start in an uncompressed single-part
/// scanline file, or `None` unless the header, the offset table and every
/// chunk header check out: one chunk per line, at its own y, of exactly
/// `line_bytes`, inside `bytes`. Uncompressed chunks hold one line in file
/// byte order, so this reads the same samples as the block reader.
fn uncompressed_scanlines(
    bytes: &[u8],
    header: &Header,
    layout: &HalfLayout,
) -> Option<Vec<usize>> {
    const MAGIC: [u8; 4] = [0x76, 0x2F, 0x31, 0x01];
    // Single-part tiles, deep data and multiple parts.
    const UNSUPPORTED_FLAGS: u32 = 0x200 | 0x800 | 0x1000;
    // Attribute names and types are at most 255 bytes with long names.
    const MAX_NAME_BYTES: usize = 256;
    if header.compression != Compression::Uncompressed || bytes_at::<4>(bytes, 0)? != MAGIC {
        return None;
    }
    let version = u32::from_le_bytes(bytes_at(bytes, 4)?);
    if version & 0xFF != 2 || version & UNSUPPORTED_FLAGS != 0 {
        return None;
    }
    // Skip the attributes (name, type, size, value) up to the empty name.
    let terminated = |at: usize| {
        let window = bytes.get(at..at.saturating_add(MAX_NAME_BYTES).min(bytes.len()))?;
        window.iter().position(|&byte| byte == 0)
    };
    let mut at = 8_usize;
    loop {
        let name = terminated(at)?;
        at = at.checked_add(name + 1)?;
        if name == 0 {
            break;
        }
        at = at.checked_add(terminated(at)? + 1)?;
        let size = usize::try_from(i32::from_le_bytes(bytes_at(bytes, at)?)).ok()?;
        at = at.checked_add(4)?.checked_add(size)?;
    }
    let first_y = i64::from(header.own_attributes.layer_position.y());
    let mut lines = Vec::new();
    lines.try_reserve_exact(layout.height).ok()?;
    for index in 0..layout.height {
        let entry = at.checked_add(index.checked_mul(8)?)?;
        let chunk = usize::try_from(u64::from_le_bytes(bytes_at(bytes, entry)?)).ok()?;
        let y = i64::from(i32::from_le_bytes(bytes_at(bytes, chunk)?));
        let size = u32::from_le_bytes(bytes_at(bytes, chunk.checked_add(4)?)?);
        let samples = chunk.checked_add(8)?;
        if y != first_y.checked_add(i64::try_from(index).ok()?)?
            || usize::try_from(size).ok()? != layout.line_bytes
            || samples.checked_add(layout.line_bytes)? > bytes.len()
        {
            return None;
        }
        lines.push(samples);
    }
    Some(lines)
}

struct HalfStreamPlan {
    layout: HalfLayout,
    plan: DirectPlan,
    params: GpuFinalizeParams,
    /// Bytes of blocks that may wait for the rows above them.
    pending_budget: u64,
    /// Validated scanline offsets of an uncompressed file, read in place.
    uncompressed_lines: Option<Vec<usize>>,
}

/// Checks a file for [`try_stream_half`] without decoding pixels: `Ok(None)`
/// for a layout the stream does not handle, an error for limits every path
/// would exceed.
fn plan_half_stream(
    bytes: &[u8],
    limits: DecodeLimits,
    max_texture_dim: u32,
) -> Result<Option<HalfStreamPlan>, DecodeError> {
    let Ok(meta) = MetaData::read_from_buffered(Cursor::new(bytes), false) else {
        return Ok(None);
    };
    let [header] = meta.headers.as_slice() else {
        return Ok(None);
    };
    let Ok((selected_layer, _, layer_kind)) = select_first_displayable_layer(&meta) else {
        return Ok(None);
    };
    let width = u32::try_from(header.layer_size.width()).map_err(|_| DecodeError::SizeOverflow)?;
    let height =
        u32::try_from(header.layer_size.height()).map_err(|_| DecodeError::SizeOverflow)?;
    let (_, alpha) = layer_channels(layer_kind);
    // Hard limit: `exr` holds these blocks on the CPU path too.
    let block_bytes = block_working_bytes(header)?;
    validate_image_memory(
        width,
        height,
        alpha.stored_channels(),
        block_bytes,
        limits,
        None,
    )?;
    validate_reachable_chunks(
        bytes,
        &meta,
        selected_layer,
        width,
        height,
        alpha.stored_channels(),
        block_bytes,
        1,
        limits,
        None,
    )?;
    Ok(plan_supported_half_stream(
        bytes,
        header,
        layer_kind,
        (width, height),
        block_bytes,
        limits,
        max_texture_dim,
    ))
}

/// The stream plan for a layout [`try_stream_half`] handles, within limits.
fn plan_supported_half_stream(
    bytes: &[u8],
    header: &Header,
    layer_kind: ExrLayerChannels,
    (width, height): (u32, u32),
    block_bytes: u64,
    limits: DecodeLimits,
    max_texture_dim: u32,
) -> Option<HalfStreamPlan> {
    let layout = HalfLayout::new(header, layer_kind)?;
    if width > max_texture_dim || height > max_texture_dim {
        return None;
    }
    let (channels, alpha) = layer_channels(layer_kind);
    let shell = layer_raw_image(
        header,
        width,
        height,
        PixelData::F32 {
            samples: Vec::new(),
            channels,
        },
        alpha,
    );
    let color_channels = if alpha == AlphaMode::Opaque {
        channels
    } else {
        channels - 1
    };
    let plan = DirectPlan::resolve(&shell, color_channels, color_channels == 1)?;
    // INVARIANT: no NaN or infinity reaches WGSL, which may assume finite
    // math: inputs are sanitized here and the bound keeps the shader's matrix
    // and scale finite before its clamp to the f16 range.
    let bound = plan.max_abs_output(MAX_FINITE_F16);
    if !plan.sanitize_non_finite() || !bound.is_finite() || bound >= 1.0e30 {
        return None;
    }
    let premultiplied = alpha == AlphaMode::Associated;
    let params = plan.gpu_params(width, height, Orientation::Identity, premultiplied)?;

    // Beside the GPU-bound stream, the worker holds one compressed and one
    // decompressed block, and, without increasing line order, every block that
    // arrives before the rows above it: at most the whole RGBA16F image.
    let image_bytes = u64::from(width) * u64::from(height) * 8;
    let base_bytes = block_bytes.saturating_add(u64_from_usize(STREAM_CHUNK_BYTES));
    let validate = |extra| {
        validate_image_memory(width, height, alpha.stored_channels(), extra, limits, None).is_ok()
    };
    let full_buffer_fits = validate(base_bytes.saturating_add(image_bytes));
    if !(full_buffer_fits || (layout.increasing_y && validate(base_bytes))) {
        return None;
    }
    let uncompressed_lines = uncompressed_scanlines(bytes, header, &layout);
    Some(HalfStreamPlan {
        layout,
        plan,
        params,
        pending_budget: if full_buffer_fits { image_bytes } else { 0 },
        uncompressed_lines,
    })
}

fn malformed_block() -> DecodeError {
    DecodeError::Decoder(Box::new(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        "OpenEXR block lies outside its layer or has the wrong size",
    )))
}

/// Streams rows top to bottom in chunks of about `STREAM_CHUNK_BYTES`,
/// holding back blocks that arrive before the rows above them.
struct RowStream<'w> {
    row_bytes: usize,
    height: usize,
    next_row: usize,
    buffer: Vec<u8>,
    buffered_rows: usize,
    rows_per_chunk: usize,
    pending: BTreeMap<usize, Vec<u8>>,
    pending_bytes: u64,
    pending_budget: u64,
    write: &'w mut dyn FnMut(&[u8]) -> Result<(), String>,
}

impl<'w> RowStream<'w> {
    fn new(
        row_bytes: usize,
        height: usize,
        pending_budget: u64,
        write: &'w mut dyn FnMut(&[u8]) -> Result<(), String>,
    ) -> Result<Self, String> {
        let (buffer, rows_per_chunk) = row_chunk_buffer(row_bytes)?;
        Ok(Self {
            row_bytes,
            height,
            next_row: 0,
            buffer,
            buffered_rows: 0,
            rows_per_chunk,
            pending: BTreeMap::new(),
            pending_bytes: 0,
            pending_budget,
            write,
        })
    }

    /// Accepts the rows of one block starting at row `top`.
    fn push(&mut self, top: usize, rows: &[u8]) -> Result<(), String> {
        if top != self.next_row {
            if top < self.next_row || self.pending.contains_key(&top) {
                return Err(malformed_block().to_string());
            }
            let required = self
                .pending_bytes
                .saturating_add(u64_from_usize(rows.len()));
            if required > self.pending_budget {
                return Err(DecodeError::OutputMemoryLimit {
                    required,
                    limit: self.pending_budget,
                }
                .to_string());
            }
            let mut held = Vec::new();
            held.try_reserve_exact(rows.len()).map_err(|source| {
                DecodeError::ScratchAllocation {
                    required: rows.len(),
                    source,
                }
                .to_string()
            })?;
            held.extend_from_slice(rows);
            self.pending_bytes = required;
            self.pending.insert(top, held);
            return Ok(());
        }
        self.emit(rows)?;
        while let Some(held) = self.pending.remove(&self.next_row) {
            self.pending_bytes -= u64_from_usize(held.len());
            self.emit(&held)?;
        }
        Ok(())
    }

    fn emit(&mut self, rows: &[u8]) -> Result<(), String> {
        for row in rows.chunks_exact(self.row_bytes) {
            self.buffer[self.buffered_rows * self.row_bytes..][..self.row_bytes]
                .copy_from_slice(row);
            self.buffered_rows += 1;
            self.next_row += 1;
            if self.buffered_rows == self.rows_per_chunk || self.next_row == self.height {
                (self.write)(&self.buffer[..self.buffered_rows * self.row_bytes])?;
                self.buffered_rows = 0;
            }
        }
        Ok(())
    }

    fn finish(self) -> Result<(), String> {
        if self.next_row == self.height && self.pending.is_empty() {
            Ok(())
        } else {
            Err(DecodeError::Decoder(Box::new(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "OpenEXR file is missing scanline blocks",
            )))
            .to_string())
        }
    }
}

#[cfg(test)]
#[test]
fn row_stream_reorders_blocks_within_its_budget() {
    // Rows of 2 bytes; three blocks of rows [0, 1], [2, 3], [4].
    let block = |top: u8, lines: u8| (top..top + lines).flat_map(|y| [y, y]).collect::<Vec<_>>();
    let mut written = Vec::new();
    let mut write = |chunk: &[u8]| {
        written.push(chunk.to_vec());
        Ok(())
    };
    let mut rows = RowStream::new(2, 5, 6, &mut write).unwrap();
    rows.push(4, &block(4, 1)).unwrap();
    rows.push(2, &block(2, 2)).unwrap();
    rows.push(0, &block(0, 2)).unwrap();
    rows.finish().unwrap();
    assert_eq!(written.concat(), [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]);

    // Held blocks beyond the budget, repeats and gaps are errors.
    let mut sink = |_: &[u8]| Ok(());
    let mut rows = RowStream::new(2, 5, 2, &mut sink).unwrap();
    assert!(rows.push(2, &block(2, 2)).is_err());
    let mut rows = RowStream::new(2, 5, 0, &mut sink).unwrap();
    rows.push(0, &block(0, 2)).unwrap();
    assert!(rows.push(0, &block(0, 2)).is_err());
    let rows = RowStream::new(2, 5, 0, &mut sink).unwrap();
    assert!(rows.finish().is_err());
}

fn read_layer_samples(
    bytes: &[u8],
    layer_kind: ExrLayerChannels,
    width: u32,
    height: u32,
    channels: usize,
    sample_count: usize,
    parallel: bool,
) -> Result<Vec<f32>, DecodeError> {
    let preallocated = Cell::new(allocate_vec::<f32>(sample_count, false)?);
    let width_usize = usize_from_u32(width);
    let height_usize = usize_from_u32(height);
    match layer_kind {
        ExrLayerChannels::Rgb { has_alpha } => {
            let reader = read()
                .no_deep_data()
                .largest_resolution_level()
                .rgba_channels(
                    |_resolution, _channels| preallocated.take(),
                    move |buffer, Vec2(x, y), (r, g, b, a): (f32, f32, f32, f32)| {
                        if x < width_usize && y < height_usize {
                            let idx = (y * width_usize + x) * channels;
                            buffer[idx] = r;
                            buffer[idx + 1] = g;
                            buffer[idx + 2] = b;
                            if has_alpha {
                                buffer[idx + 3] = a;
                            }
                        }
                    },
                )
                .first_valid_layer()
                .all_attributes();
            let image = if parallel {
                reader.from_buffered(Cursor::new(bytes))
            } else {
                reader.non_parallel().from_buffered(Cursor::new(bytes))
            }
            .map_err(|error| DecodeError::Decoder(Box::new(error)))?;
            Ok(image.layer_data.channel_data.pixels)
        }
        ExrLayerChannels::Gray { has_alpha } => {
            let reader = read()
                .no_deep_data()
                .largest_resolution_level()
                .specific_channels()
                .required("Y")
                .optional("A", 1.0_f32)
                .collect_pixels(
                    |_resolution, _channels| preallocated.take(),
                    move |buffer, Vec2(x, y), (luma, a): (f32, f32)| {
                        if x < width_usize && y < height_usize {
                            let idx = (y * width_usize + x) * channels;
                            buffer[idx] = luma;
                            if has_alpha {
                                buffer[idx + 1] = a;
                            }
                        }
                    },
                )
                .first_valid_layer()
                .all_attributes();
            let image = if parallel {
                reader.from_buffered(Cursor::new(bytes))
            } else {
                reader.non_parallel().from_buffered(Cursor::new(bytes))
            }
            .map_err(|error| DecodeError::Decoder(Box::new(error)))?;
            Ok(image.layer_data.channel_data.pixels)
        }
    }
}

fn select_first_displayable_layer(
    meta: &MetaData,
) -> Result<(usize, &Header, ExrLayerChannels), DecodeError> {
    for (index, header) in meta.headers.iter().enumerate() {
        if header.deep {
            continue;
        }
        let has_channel = |name: &str| {
            header
                .channels
                .list
                .iter()
                .any(|channel| channel.name.as_slice() == name.as_bytes())
        };
        let has_alpha = has_channel("A");
        if has_channel("R") && has_channel("G") && has_channel("B") {
            return Ok((index, header, ExrLayerChannels::Rgb { has_alpha }));
        }
        if has_channel("Y") {
            return Ok((index, header, ExrLayerChannels::Gray { has_alpha }));
        }
    }
    Err(DecodeError::Decoder(Box::new(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        "OpenEXR file contains no flat RGB or luminance layer",
    ))))
}

#[cfg(test)]
mod block_limit_tests {
    use super::*;

    fn attribute(out: &mut Vec<u8>, name: &str, kind: &str, value: &[u8]) {
        for text in [name, kind] {
            out.extend_from_slice(text.as_bytes());
            out.push(0);
        }
        out.extend_from_slice(&i32::try_from(value.len()).unwrap().to_le_bytes());
        out.extend_from_slice(value);
    }

    /// A single-part scanline header with HALF `R`, `G`, `B` and `aux`
    /// auxiliary FLOAT channels, one offset-table entry and no pixel data.
    fn header_only_exr(width: i32, height: i32, aux: usize, compression: u8) -> Vec<u8> {
        let mut channels = Vec::new();
        let mut channel = |name: &str, kind: i32| {
            channels.extend_from_slice(name.as_bytes());
            channels.push(0);
            channels.extend_from_slice(&kind.to_le_bytes());
            channels.extend_from_slice(&[0; 4]);
            channels.extend_from_slice(&1_i32.to_le_bytes());
            channels.extend_from_slice(&1_i32.to_le_bytes());
        };
        for name in ["B", "G", "R"] {
            channel(name, 1);
        }
        for index in 0..aux {
            channel(&format!("aux{index:03}"), 2);
        }
        channels.push(0);
        let window = [0, 0, width - 1, height - 1]
            .iter()
            .flat_map(|value: &i32| value.to_le_bytes())
            .collect::<Vec<_>>();
        let mut out = vec![0x76, 0x2F, 0x31, 0x01, 2, 0, 0, 0];
        attribute(&mut out, "channels", "chlist", &channels);
        attribute(&mut out, "compression", "compression", &[compression]);
        attribute(&mut out, "dataWindow", "box2i", &window);
        attribute(&mut out, "displayWindow", "box2i", &window);
        attribute(&mut out, "lineOrder", "lineOrder", &[0]);
        attribute(
            &mut out,
            "pixelAspectRatio",
            "float",
            &1.0_f32.to_le_bytes(),
        );
        attribute(&mut out, "screenWindowCenter", "v2f", &[0; 8]);
        attribute(
            &mut out,
            "screenWindowWidth",
            "float",
            &1.0_f32.to_le_bytes(),
        );
        out.push(0);
        let first_chunk = u64::try_from(out.len() + 8).unwrap();
        out.extend_from_slice(&first_chunk.to_le_bytes());
        out
    }

    const PIZ: u8 = 4;

    #[test]
    fn block_size_counts_every_channel_without_wrapping() {
        let width = 1_i32 << 28;
        let bytes = header_only_exr(width, 1, 30, PIZ);
        let meta = MetaData::read_from_buffered(Cursor::new(&bytes), false).unwrap();
        let header = &meta.headers[0];
        // 32 PIZ lines of 3 HALF and 30 FLOAT samples per pixel.
        let expected = (1_u64 << 28) * 32 * (3 * 2 + 30 * 4);
        assert_eq!(checked_max_block_byte_size(header).unwrap(), expected);
        // A 32-bit `usize` product would wrap.
        assert!(expected > u64::from(u32::MAX));
        assert_eq!(block_working_bytes(header).unwrap(), expected * 2);
    }

    #[test]
    fn auxiliary_channel_blocks_hit_the_limit_on_both_paths() {
        let limits = DecodeLimits::from_memory_ceiling_mib(64);
        // RGB HALF alone fits easily; 200 FLOAT auxiliary channels make each
        // 32-line PIZ block 105 MB.
        let bomb = header_only_exr(4_096, 32, 200, PIZ);
        let control = header_only_exr(4_096, 32, 0, PIZ);

        assert!(matches!(
            plan_half_stream(&bomb, limits, 16_384),
            Err(DecodeError::OutputMemoryLimit { .. })
        ));
        assert!(matches!(
            plan_half_stream(&control, limits, 16_384),
            Ok(Some(_))
        ));

        // The stream fails instead of falling back, before writing anything.
        let mut writes = 0;
        let streamed = try_stream_half(&bomb, limits, 16_384, &mut |_| {
            writes += 1;
            Ok(())
        });
        assert!(streamed.is_err(), "the stream must not fall back");
        assert_eq!(writes, 0);

        // The CPU decode charges the same blocks.
        assert!(matches!(
            decode(&bomb, limits, None),
            Err(DecodeError::OutputMemoryLimit { .. })
        ));
    }

    const DWAA: u8 = 8;

    #[test]
    fn dwa_inflated_section_counters_hit_the_limit_on_both_paths() {
        let limits = DecodeLimits::from_memory_ceiling_mib(64);
        let mut bomb = header_only_exr(16, 16, 0, DWAA);
        // Append one scanline chunk at y=0 with an 88-byte DWA header declaring
        // a 200 MiB unknown_uncompressed_size section.
        let mut dwa_header = [0_u64; 11];
        dwa_header[0] = 2; // version
        dwa_header[1] = 200 * 1024 * 1024; // unknown_uncompressed_size
        let payload: Vec<u8> = dwa_header
            .iter()
            .flat_map(|counter| counter.to_le_bytes())
            .collect();
        bomb.extend_from_slice(&0_i32.to_le_bytes()); // y = 0
        bomb.extend_from_slice(&i32::try_from(payload.len()).unwrap().to_le_bytes());
        bomb.extend_from_slice(&payload);

        assert!(matches!(
            plan_half_stream(&bomb, limits, 16_384),
            Err(DecodeError::OutputMemoryLimit { .. })
        ));
        let mut writes = 0;
        let streamed = try_stream_half(&bomb, limits, 16_384, &mut |_| {
            writes += 1;
            Ok(())
        });
        assert!(streamed.is_err(), "DWA bomb must fail without falling back");
        assert_eq!(writes, 0);
        assert!(matches!(
            decode(&bomb, limits, None),
            Err(DecodeError::OutputMemoryLimit { .. })
        ));
    }

    fn write_multipart_header(
        out: &mut Vec<u8>,
        name: &str,
        width: i32,
        height: i32,
        aux: usize,
        compression: u8,
    ) {
        let mut channels = Vec::new();
        let mut channel = |ch_name: &str, kind: i32| {
            channels.extend_from_slice(ch_name.as_bytes());
            channels.push(0);
            channels.extend_from_slice(&kind.to_le_bytes());
            channels.extend_from_slice(&[0; 4]);
            channels.extend_from_slice(&1_i32.to_le_bytes());
            channels.extend_from_slice(&1_i32.to_le_bytes());
        };
        for ch_name in ["B", "G", "R"] {
            channel(ch_name, 1);
        }
        for index in 0..aux {
            channel(&format!("aux{index:03}"), 2);
        }
        channels.push(0);
        let window = [0, 0, width - 1, height - 1]
            .iter()
            .flat_map(|value: &i32| value.to_le_bytes())
            .collect::<Vec<_>>();
        attribute(out, "channels", "chlist", &channels);
        attribute(out, "chunkCount", "int", &1_i32.to_le_bytes());
        attribute(out, "compression", "compression", &[compression]);
        attribute(out, "dataWindow", "box2i", &window);
        attribute(out, "displayWindow", "box2i", &window);
        attribute(out, "lineOrder", "lineOrder", &[0]);
        attribute(out, "name", "string", name.as_bytes());
        attribute(out, "pixelAspectRatio", "float", &1.0_f32.to_le_bytes());
        attribute(out, "screenWindowCenter", "v2f", &[0; 8]);
        attribute(out, "screenWindowWidth", "float", &1.0_f32.to_le_bytes());
        attribute(out, "type", "string", b"scanlineimage");
        out.push(0);
    }

    #[test]
    fn multipart_oversized_unselected_part_hits_the_limit() {
        let limits = DecodeLimits::from_memory_ceiling_mib(64);
        // Version 2 + multipart flag (0x1000).
        let mut exr = vec![0x76, 0x2F, 0x31, 0x01, 2, 0x10, 0, 0];
        // Part 0: tiny 16x16 RGB HALF.
        write_multipart_header(&mut exr, "part0", 16, 16, 0, PIZ);
        // Part 1 (unselected): 4096x32 with 200 auxiliary FLOAT channels (105 MB block).
        write_multipart_header(&mut exr, "part1", 4_096, 32, 200, PIZ);
        exr.push(0); // end of headers
        let first_chunk = u64::try_from(exr.len() + 16).unwrap();
        exr.extend_from_slice(&first_chunk.to_le_bytes());
        exr.extend_from_slice(&first_chunk.to_le_bytes());

        assert!(matches!(
            decode(&exr, limits, None),
            Err(DecodeError::OutputMemoryLimit { .. })
        ));
    }
}
