//! `OpenEXR` decoder backend powered by `exr`.
//!
//! Per the `OpenEXR` specification, alpha is associated (premultiplied), samples
//! are linear-light, and missing chromaticities default to Rec.709/D65.

use std::cell::Cell;
use std::io::Cursor;

use exr::block::UncompressedBlock;
use exr::block::chunk::CompressedBlock;
use exr::block::reader::ChunksReader;
use exr::compression::Compression;
use exr::meta::attribute::SampleType;
use exr::meta::header::Header;
use exr::meta::{BlockDescription, MetaData};
use exr::prelude::{ReadChannels, ReadLayers, ReadSpecificChannel, Vec2, read};
use rayon::prelude::*;

use super::pipeline::{
    self, AlphaMode, ColorSpec, LinearHalfLineOffsets, LinearHalfPlan, Orientation, PixelData,
    Primaries, RawImage, allocate_vec, validate_image_memory,
};
use crate::color::HDR_REFERENCE_WHITE_NITS;
use crate::decode::{DecodeError, DecodeLimits, DecodeResult, LinearUnit, Rendition};
use crate::units::{u64_from_usize, usize_from_u32};

#[derive(Clone, Copy)]
enum ExrLayerChannels {
    Rgb { has_alpha: bool },
    Gray { has_alpha: bool },
}

/// Decodes an `OpenEXR` file into the canonical [`crate::decode::DecodedImage`].
///
/// Flat `HALF` scanline layers finalize directly from raw `f16` scanlines into
/// the canonical tile store, skipping the intermediate `Vec<f32>` buffer and
/// (for uncompressed single-part files) per-line `exr` block allocations.
/// `F32` / `U32`, tiled, and subsampled layers fall back to the `f32` path.
pub(super) fn decode_image(
    bytes: &[u8],
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
    rendition: &dyn Fn() -> Rendition,
) -> DecodeResult {
    // Pass 1: inspect headers before allocating pixel buffers.
    let meta = MetaData::read_from_buffered(Cursor::new(bytes), false)
        .map_err(|error| DecodeError::Decoder(Box::new(error)))?;

    let (selected_layer, header, layer_kind) = select_first_displayable_layer(&meta)?;
    let width = u32::try_from(header.layer_size.width()).map_err(|_| DecodeError::SizeOverflow)?;
    let height =
        u32::try_from(header.layer_size.height()).map_err(|_| DecodeError::SizeOverflow)?;
    let (channels, alpha) = layer_channels(layer_kind);

    // Bound against the largest block across all headers in the file because
    // `exr::block::chunk::Chunk::read` sizes each chunk from the chunk's own
    // part number.
    let single_block_working = max_block_working_bytes(&meta)?;

    if let Some(layout) = HalfLayout::new(header, layer_kind) {
        return decode_half_scanline_layer(
            bytes,
            &meta,
            selected_layer,
            header,
            layer_kind,
            &layout,
            width,
            height,
            channels,
            alpha,
            single_block_working,
            limits,
            maximum_retained_bytes,
        );
    }

    let raw = decode_f32_layer(
        bytes,
        &meta,
        selected_layer,
        header,
        layer_kind,
        width,
        height,
        channels,
        alpha,
        single_block_working,
        limits,
        maximum_retained_bytes,
    )?;
    pipeline::finalize(raw, limits, maximum_retained_bytes, rendition)
}

#[expect(clippy::too_many_arguments)]
fn decode_half_scanline_layer(
    bytes: &[u8],
    meta: &MetaData,
    selected_layer: usize,
    header: &Header,
    layer_kind: ExrLayerChannels,
    layout: &HalfLayout,
    width: u32,
    height: u32,
    channels: usize,
    alpha: AlphaMode,
    single_block_working: u64,
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
) -> DecodeResult {
    let color_channels = if alpha == AlphaMode::Opaque {
        channels
    } else {
        channels - 1
    };
    let is_gray = matches!(layer_kind, ExrLayerChannels::Gray { .. });

    // Fast path A: uncompressed single-part flat HALF scanlines read directly
    // from `bytes` across `rayon` row bands with zero intermediate pixel buffer
    // and zero per-line block allocations.
    if header.compression == Compression::Uncompressed && meta.headers.len() == 1 {
        let lines_table_bytes = u64_from_usize(layout.height)
            .checked_mul(u64_from_usize(size_of::<usize>()))
            .ok_or(DecodeError::SizeOverflow)?;
        validate_image_memory(
            width,
            height,
            alpha.stored_channels(),
            single_block_working.max(lines_table_bytes),
            limits,
            maximum_retained_bytes,
        )?;
        if let Some(lines) = uncompressed_scanlines(bytes, header, layout) {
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
            let plan = LinearHalfPlan::resolve(&shell, color_channels, is_gray)?;
            return plan.finalize_rows_parallel(
                layout.offsets(),
                u16::from_le_bytes,
                |y| &bytes[lines[y]..lines[y] + layout.line_bytes],
                maximum_retained_bytes,
            );
        }
    }

    // Fast path B: compressed (or multipart/non-standard) flat HALF scanlines
    // decoded block-by-block straight into canonical RGB(A)16F storage,
    // skipping the intermediate `Vec<f32>`.
    let base_decode_bytes = u64_from_usize(layout.height)
        .checked_add(chunk_table_working_bytes(meta)?)
        .ok_or(DecodeError::SizeOverflow)?;
    let (parallel, concurrency) = select_decode_concurrency(
        width,
        height,
        alpha.stored_channels(),
        base_decode_bytes,
        single_block_working,
        limits,
        maximum_retained_bytes,
    )?;
    let (parallel, concurrency, max_dwa_working) = validate_reachable_chunks(
        bytes,
        meta,
        selected_layer,
        width,
        height,
        alpha.stored_channels(),
        base_decode_bytes,
        single_block_working,
        parallel,
        concurrency,
        limits,
        maximum_retained_bytes,
    )?;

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
    let plan = LinearHalfPlan::resolve(&shell, color_channels, is_gray)?;

    let extra_used_bytes = single_block_working
        .checked_add(max_dwa_working)
        .and_then(|per_block| per_block.checked_mul(concurrency))
        .and_then(|total| base_decode_bytes.checked_add(total))
        .ok_or(DecodeError::SizeOverflow)?;

    let mut sink = plan.start_block_sink(
        layout.offsets(),
        u16::from_ne_bytes,
        extra_used_bytes,
        limits,
    )?;
    let batch_size = if parallel {
        usize::try_from(concurrency).unwrap_or(1)
    } else {
        1
    };
    decode_half_blocks(bytes, meta, selected_layer, layout, batch_size, &mut sink)?;
    sink.finish(maximum_retained_bytes)
}

fn decode_half_blocks(
    bytes: &[u8],
    meta: &MetaData,
    selected_layer: usize,
    layout: &HalfLayout,
    batch_size: usize,
    sink: &mut pipeline::LinearHalfBlockSink,
) -> Result<(), DecodeError> {
    let reader = exr::block::read(Cursor::new(bytes), false)
        .map_err(|error| DecodeError::Decoder(Box::new(error)))?;
    let chunks = reader
        .filter_chunks(false, |_, _, block| {
            block.layer == selected_layer && block.level == Vec2(0, 0)
        })
        .map_err(|error| DecodeError::Decoder(Box::new(error)))?;

    let mut consume =
        |block: Result<UncompressedBlock, exr::error::Error>| -> Result<(), DecodeError> {
            let block = block.map_err(|error| DecodeError::Decoder(Box::new(error)))?;
            if block.index.layer != selected_layer
                || block.index.level != Vec2(0, 0)
                || block.index.pixel_position.x() != 0
                || block.index.pixel_size.x() != layout.width
            {
                return Err(malformed_block());
            }
            sink.push_block(
                block.index.pixel_position.y(),
                block.index.pixel_size.y(),
                &block.data,
                layout.line_bytes,
            )
        };

    if batch_size > 1 {
        decompress_chunk_batches(
            chunks,
            batch_size,
            |chunk| UncompressedBlock::decompress_chunk(chunk, meta, false),
            consume,
        )?;
    } else {
        for block in chunks.sequential_decompressor(false) {
            consume(block)?;
        }
    }
    Ok(())
}

/// Reads and decompresses EXR chunks in bounded batches of at most `batch_size`
/// on Candela's global rayon pool so memory stays bounded by `concurrency`
/// without creating a per-image thread pool.
///
/// INVARIANT: never collects more than `batch_size` chunks before consuming
/// (`half_block_batches_stay_bounded_under_fixed_pool`).
fn decompress_chunk_batches<T, U, E, I, D, C>(
    mut chunks: I,
    batch_size: usize,
    decompress: D,
    mut consume: C,
) -> Result<(), DecodeError>
where
    T: Send,
    U: Send,
    E: std::error::Error + Send + Sync + 'static,
    I: Iterator<Item = Result<T, E>>,
    D: Fn(T) -> U + Sync,
    C: FnMut(U) -> Result<(), DecodeError>,
{
    loop {
        let round = chunks
            .by_ref()
            .take(batch_size)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| DecodeError::Decoder(Box::new(error)))?;
        if round.is_empty() {
            break;
        }
        let blocks: Vec<_> = round.into_par_iter().map(&decompress).collect();
        for block in blocks {
            consume(block)?;
        }
    }
    Ok(())
}

#[expect(clippy::too_many_arguments)]
fn decode_f32_layer(
    bytes: &[u8],
    meta: &MetaData,
    selected_layer: usize,
    header: &Header,
    layer_kind: ExrLayerChannels,
    width: u32,
    height: u32,
    channels: usize,
    alpha: AlphaMode,
    single_block_working: u64,
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
) -> Result<RawImage<'static>, DecodeError> {
    let sample_count = usize_from_u32(width)
        .checked_mul(usize_from_u32(height))
        .and_then(|pixels| pixels.checked_mul(channels))
        .ok_or(DecodeError::SizeOverflow)?;
    let decode_bytes = sample_count
        .checked_mul(size_of::<f32>())
        .ok_or(DecodeError::SizeOverflow)?;
    let base_decode_bytes = u64_from_usize(decode_bytes)
        .checked_add(chunk_table_working_bytes(meta)?)
        .ok_or(DecodeError::SizeOverflow)?;

    let extra = base_decode_bytes
        .checked_add(single_block_working)
        .ok_or(DecodeError::SizeOverflow)?;
    validate_image_memory(
        width,
        height,
        alpha.stored_channels(),
        extra,
        limits,
        maximum_retained_bytes,
    )?;
    let _ = validate_reachable_chunks(
        bytes,
        meta,
        selected_layer,
        width,
        height,
        alpha.stored_channels(),
        base_decode_bytes,
        single_block_working,
        false,
        1,
        limits,
        maximum_retained_bytes,
    )?;

    // Pass 2: decode the selected layer sequentially into the pre-allocated f32 buffer.
    let samples = read_layer_samples(bytes, layer_kind, width, height, channels, sample_count)?;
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
/// `Header::max_block_byte_size`, which wraps `usize` on 32-bit targets for
/// crafted widths and channel counts (`block_size_counts_every_channel_without_wrapping`).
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

/// Working memory `exr` holds while decoding one block of `header`: compressed
/// input, decompressed output, and codec byte-interleave/reorder scratch (3
/// block-sized buffers for PIZ, ZIP, PXR24, B44, and RLE). Also verifies
/// `max_block` fits `usize` so `exr`'s internal `Chunk::read` cannot wrap on
/// 32-bit targets.
fn block_working_bytes(header: &Header) -> Result<u64, DecodeError> {
    let max_block = checked_max_block_byte_size(header)?;
    let _ = usize::try_from(max_block).map_err(|_| DecodeError::SizeOverflow)?;
    max_block.checked_mul(3).ok_or(DecodeError::SizeOverflow)
}

/// Largest single-block working memory across every header in `meta`.
fn max_block_working_bytes(meta: &MetaData) -> Result<u64, DecodeError> {
    meta.headers.iter().try_fold(0_u64, |largest, header| {
        Ok(largest.max(block_working_bytes(header)?))
    })
}

/// Working memory `exr::block::Reader::filter_chunks` allocates for offset
/// tables and `TileIndices` across every header in `meta` (~128 B per chunk
/// including `Vec` growth).
fn chunk_table_working_bytes(meta: &MetaData) -> Result<u64, DecodeError> {
    const BYTES_PER_CHUNK_META: u64 = 128;
    let total_chunks = meta.headers.iter().try_fold(0_u64, |total, header| {
        total.checked_add(u64_from_usize(header.chunk_count))
    });
    total_chunks
        .and_then(|count| count.checked_mul(BYTES_PER_CHUNK_META))
        .ok_or(DecodeError::SizeOverflow)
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
    // Parallel HALF block decompression runs bounded batches of at most
    // `rayon::current_num_threads()` blocks on the global rayon pool.
    let in_flight = u64_from_usize(rayon::current_num_threads().max(1));
    if in_flight > 1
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

fn invalid_rle_chunk() -> DecodeError {
    DecodeError::Decoder(Box::new(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        "malformed OpenEXR RLE chunk length",
    )))
}

/// Walks a plain `OpenEXR` RLE token stream without allocating and rejects any
/// chunk whose expanded byte count overshoots or fails to equal
/// `expected_byte_size`.
///
/// INVARIANT: `exr`'s `unpack_rle_tokens` loops while `len != expected`
/// (`exr/src/compression/rle.rs`), so an overshooting repeat token expands up
/// to 64x before the post-interleave length check runs.
fn validate_rle_chunk(compressed: &[u8], expected_byte_size: usize) -> Result<(), DecodeError> {
    let mut remaining = compressed;
    let mut produced = 0_usize;
    while !remaining.is_empty() && produced != expected_byte_size {
        let count = i32::from(i8::from_le_bytes([remaining[0]]));
        remaining = &remaining[1..];
        let run = if count < 0 {
            let literal = usize::try_from(-count).map_err(|_| DecodeError::SizeOverflow)?;
            if remaining.len() < literal {
                return Err(invalid_rle_chunk());
            }
            remaining = &remaining[literal..];
            literal
        } else {
            if remaining.is_empty() {
                return Err(invalid_rle_chunk());
            }
            remaining = &remaining[1..];
            usize::try_from(count + 1).map_err(|_| DecodeError::SizeOverflow)?
        };
        produced = produced
            .checked_add(run)
            .filter(|&total| total <= expected_byte_size)
            .ok_or_else(invalid_rle_chunk)?;
    }
    if produced != expected_byte_size {
        return Err(invalid_rle_chunk());
    }
    Ok(())
}

/// Worst-case working bytes `exr`'s DWA decoder + `zune-inflate` + lossy DCT
/// buffers will allocate for one non-raw, non-empty DWA chunk
/// (`exr/src/compression/dwa/chunk_header.rs`, `lossy_dct/mod.rs`).
fn dwa_chunk_working_bytes(
    compressed: &[u8],
    block_w: usize,
    block_h: usize,
    expected_raw: u64,
) -> Result<u64, DecodeError> {
    const DWA_HEADER_BYTES: usize = 11 * 8;
    // `decode_lossy_dct_group` allocates `[[f32; 64]; 3]` (768 B) + `[bool; 3]`
    // (3 B) per 8x8 block for every group, plus decoded `f16` channel samples.
    const DCT_BYTES_PER_8X8_BLOCK: u64 = 768 + 3;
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
    let dct_blocks = u64_from_usize(block_w)
        .div_ceil(8)
        .checked_mul(u64_from_usize(block_h).div_ceil(8))
        .and_then(|blocks| blocks.checked_mul(DCT_BYTES_PER_8X8_BLOCK))
        .ok_or(DecodeError::SizeOverflow)?;
    unknown_uncompressed
        .checked_add(rle_uncompressed)
        .and_then(|total| total.checked_add(rle_worst))
        .and_then(|total| total.checked_add(ac_bytes))
        .and_then(|total| total.checked_add(dc_bytes))
        .and_then(|total| total.checked_add(dct_blocks))
        .and_then(|total| total.checked_add(expected_raw))
        .ok_or(DecodeError::SizeOverflow)
}

/// Pre-validates compressed chunks reachable for `selected_layer` before
/// calling `exr`'s decompressors:
/// - In multipart files, rejects chunks whose part number != `selected_layer`
///   and rejects deep blocks in a flat layer.
/// - For RLE layers, rejects any non-raw chunk whose token stream overshoots
///   or disagrees with the block's expected byte size before `unpack_rle_tokens`
///   can expand it 64x.
/// - For DWAA/DWAB layers, enforces `limits` on every non-raw, non-empty
///   chunk's declared DWA section counters plus lossy-DCT buffers before
///   `zune-inflate` or `lossy_dct` allocates from them. Downgrades parallel
///   decompression to sequential if per-chunk DWA working memory fits
///   sequentially but not across `concurrency` in-flight blocks.
#[expect(clippy::too_many_arguments, clippy::too_many_lines)]
fn validate_reachable_chunks(
    bytes: &[u8],
    meta: &MetaData,
    selected_layer: usize,
    width: u32,
    height: u32,
    stored_channels: usize,
    base_decode_bytes: u64,
    single_block_working: u64,
    parallel: bool,
    concurrency: u64,
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
) -> Result<(bool, u64, u64), DecodeError> {
    let check_multipart = meta.headers.len() > 1;
    let check_dwa = meta
        .headers
        .get(selected_layer)
        .is_some_and(|header| is_dwa(header.compression));
    let check_rle = meta
        .headers
        .get(selected_layer)
        .is_some_and(|header| header.compression == Compression::RLE);
    if !check_multipart && !check_dwa && !check_rle {
        return Ok((parallel, concurrency, 0));
    }
    let reader = exr::block::read(Cursor::new(bytes), false)
        .map_err(|error| DecodeError::Decoder(Box::new(error)))?;
    let chunks = reader
        .filter_chunks(false, |_, _, block| {
            block.layer == selected_layer && block.level == Vec2(0, 0)
        })
        .map_err(|error| DecodeError::Decoder(Box::new(error)))?;
    let header = &meta.headers[selected_layer];
    let mut max_dwa_working = 0_u64;
    for chunk in chunks {
        let chunk = chunk.map_err(|error| DecodeError::Decoder(Box::new(error)))?;
        if chunk.layer_index != selected_layer {
            return Err(DecodeError::Decoder(Box::new(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "OpenEXR chunk part number does not match selected layer",
            ))));
        }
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
        if !check_dwa && !check_rle {
            continue;
        }
        let bounds = header
            .get_block_data_indices(&chunk.compressed_block)
            .and_then(|coords| header.get_absolute_block_pixel_coordinates(coords))
            .map_err(|error| DecodeError::Decoder(Box::new(error)))?;
        let expected_raw = bounds
            .size
            .width()
            .checked_mul(bounds.size.height())
            .and_then(|area| area.checked_mul(header.channels.bytes_per_pixel))
            .ok_or(DecodeError::SizeOverflow)?;
        if check_rle {
            // `exr` stores incompressible RLE chunks raw when `len == expected_byte_size`.
            if compressed.len() != expected_raw {
                validate_rle_chunk(compressed, expected_raw)?;
            }
        }
        if check_dwa {
            // `exr` decodes empty DWA chunks as zeros and stores incompressible
            // DWA chunks raw when `len == expected_byte_size`.
            if compressed.is_empty() || compressed.len() == expected_raw {
                continue;
            }
            let dwa_working = dwa_chunk_working_bytes(
                compressed,
                bounds.size.width(),
                bounds.size.height(),
                u64_from_usize(expected_raw),
            )?;
            max_dwa_working = max_dwa_working.max(dwa_working);
        }
    }
    if max_dwa_working == 0 {
        return Ok((parallel, concurrency, 0));
    }
    let per_block = single_block_working
        .checked_add(max_dwa_working)
        .ok_or(DecodeError::SizeOverflow)?;
    if parallel
        && let Some(extra) = per_block
            .checked_mul(concurrency)
            .and_then(|total| base_decode_bytes.checked_add(total))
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
        return Ok((true, concurrency, max_dwa_working));
    }
    let seq_extra = base_decode_bytes
        .checked_add(per_block)
        .ok_or(DecodeError::SizeOverflow)?;
    validate_image_memory(
        width,
        height,
        stored_channels,
        seq_extra,
        limits,
        maximum_retained_bytes,
    )?;
    Ok((false, 1, max_dwa_working))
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
        intensity_target: None,
        linear_unit: Some(linear_unit),
        exif: None,
        xmp: None,
        sanitize_non_finite: true,
        clamp_to_nominal_range: false,
        gain_map: None,
    }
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
    is_gray: bool,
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
        // `??` falls back to the f32 path when a display channel is not HALF.
        let (color_offsets, has_alpha, is_gray) = match layer_kind {
            ExrLayerChannels::Rgb { has_alpha } => (
                [half_offset("R")??, half_offset("G")??, half_offset("B")??],
                has_alpha,
                false,
            ),
            ExrLayerChannels::Gray { has_alpha } => ([half_offset("Y")??; 3], has_alpha, true),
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
            is_gray,
        })
    }

    const fn offsets(&self) -> LinearHalfLineOffsets {
        LinearHalfLineOffsets {
            color: self.color_offsets,
            alpha: self.alpha_offset,
            is_gray: self.is_gray,
        }
    }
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
        let size =
            usize::try_from(i32::from_le_bytes(bytes_at(bytes, chunk.checked_add(4)?)?)).ok()?;
        let samples = chunk.checked_add(8)?;
        if y != first_y.checked_add(i64::try_from(index).ok()?)?
            || size != layout.line_bytes
            || samples.checked_add(layout.line_bytes)? > bytes.len()
        {
            return None;
        }
        lines.push(samples);
    }
    Some(lines)
}

fn malformed_block() -> DecodeError {
    DecodeError::Decoder(Box::new(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        "OpenEXR block lies outside its layer or has the wrong size",
    )))
}

fn read_layer_samples(
    bytes: &[u8],
    layer_kind: ExrLayerChannels,
    width: u32,
    height: u32,
    channels: usize,
    sample_count: usize,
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
            let image = reader
                .from_buffered(Cursor::new(bytes))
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
            let image = reader
                .from_buffered(Cursor::new(bytes))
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
mod tests {
    use exr::prelude::WritableImage;

    use super::*;
    use crate::decode::DecodedImage;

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

    const RLE: u8 = 1;
    const PIZ: u8 = 4;
    const DWAA: u8 = 8;
    const DWAB: u8 = 9;

    fn decode_via_f32_reference(
        bytes: &[u8],
        limits: DecodeLimits,
    ) -> Result<std::sync::Arc<DecodedImage>, DecodeError> {
        let meta = MetaData::read_from_buffered(Cursor::new(bytes), false)
            .map_err(|error| DecodeError::Decoder(Box::new(error)))?;
        let (selected_layer, header, layer_kind) = select_first_displayable_layer(&meta)?;
        let width =
            u32::try_from(header.layer_size.width()).map_err(|_| DecodeError::SizeOverflow)?;
        let height =
            u32::try_from(header.layer_size.height()).map_err(|_| DecodeError::SizeOverflow)?;
        let (channels, alpha) = layer_channels(layer_kind);
        let single_block_working = max_block_working_bytes(&meta)?;
        let raw = decode_f32_layer(
            bytes,
            &meta,
            selected_layer,
            header,
            layer_kind,
            width,
            height,
            channels,
            alpha,
            single_block_working,
            limits,
            None,
        )?;
        pipeline::finalize(raw, limits, None, &|| Rendition::Hdr)
    }

    fn assert_decoded_bit_exact(actual: &DecodedImage, expected: &DecodedImage) {
        assert_eq!(actual.width, expected.width);
        assert_eq!(actual.height, expected.height);
        assert_eq!(actual.store.dimensions(), expected.store.dimensions());
        assert_eq!(
            actual.store.coarse_dimensions(),
            expected.store.coarse_dimensions()
        );
        assert_eq!(
            actual.store.coarse_downsample(),
            expected.store.coarse_downsample()
        );
        assert_eq!(
            actual.store.stored_bytes_per_pixel(),
            expected.store.stored_bytes_per_pixel()
        );
        assert_eq!(actual.histogram, expected.histogram);
        assert_eq!(
            actual.source_peak.nits().to_bits(),
            expected.source_peak.nits().to_bits()
        );
        assert_eq!(actual.hdr_source, expected.hdr_source);
        assert_eq!(actual.source_dynamic_range, expected.source_dynamic_range);
        assert_eq!(actual.linear_unit, expected.linear_unit);
        assert_eq!(actual.metadata, expected.metadata);
        assert_eq!(actual.memory_cost_bytes, expected.memory_cost_bytes);
        for ty in 0..actual.store.tile_rows() {
            for tx in 0..actual.store.tile_columns() {
                assert_eq!(
                    actual.store.read_tile_rgba16f(tx, ty).unwrap(),
                    expected.store.read_tile_rgba16f(tx, ty).unwrap(),
                    "tile ({tx}, {ty}) mismatch"
                );
            }
        }
        assert_eq!(
            bytemuck::cast_slice::<f32, u32>(actual.store.coarse_pixels()),
            bytemuck::cast_slice::<f32, u32>(expected.store.coarse_pixels()),
            "coarse preview mismatch"
        );
    }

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
        assert_eq!(block_working_bytes(header).unwrap(), expected * 3);
    }

    #[test]
    fn rle_overshooting_chunk_is_rejected_on_both_paths() {
        let limits = DecodeLimits::from_memory_ceiling_mib(64);
        // 16x1 RGB HALF = 96 expected bytes per scanline.
        let mut bomb = header_only_exr(16, 1, 0, RLE);
        // 20-byte compressed chunk (< 96-byte raw block limit) whose first
        // repeat token (count = 127 -> 128 bytes) overshoots 96 bytes without
        // ever equalling 96, causing `unpack_rle_tokens` to expand all 10 tokens.
        let payload = [127_u8, 0_u8].repeat(10);
        bomb.extend_from_slice(&0_i32.to_le_bytes());
        bomb.extend_from_slice(&i32::try_from(payload.len()).unwrap().to_le_bytes());
        bomb.extend_from_slice(&payload);

        let err = decode_image(&bomb, limits, None, &|| Rendition::Hdr).unwrap_err();
        assert!(
            err.to_string().contains("RLE"),
            "direct path should reject overshooting RLE: {err}"
        );
        let ref_err = decode_via_f32_reference(&bomb, limits).unwrap_err();
        assert!(
            ref_err.to_string().contains("RLE"),
            "f32 path should reject overshooting RLE: {ref_err}"
        );
    }

    #[test]
    fn dwa_zero_counter_dct_buffers_hit_the_limit_on_both_paths() {
        // Gray HALF DWAB (256 lines/block) with 16384x256 = 4M pixels:
        // retained canonical store is ~32 MiB, while one block's 771 B per 8x8
        // DCT group alone is ~50 MiB, pushing total over 64 MiB even when all
        // 11 DWA counters are zero.
        let limits = DecodeLimits::from_memory_ceiling_mib(64);
        let mut channels = Vec::new();
        channels.extend_from_slice(b"Y\0");
        channels.extend_from_slice(&1_i32.to_le_bytes()); // HALF
        channels.extend_from_slice(&[0; 4]);
        channels.extend_from_slice(&1_i32.to_le_bytes());
        channels.extend_from_slice(&1_i32.to_le_bytes());
        channels.push(0);
        let window = [0_i32, 0, 16_383, 255]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        let mut bomb = vec![0x76, 0x2F, 0x31, 0x01, 2, 0, 0, 0];
        attribute(&mut bomb, "channels", "chlist", &channels);
        attribute(&mut bomb, "compression", "compression", &[DWAB]);
        attribute(&mut bomb, "dataWindow", "box2i", &window);
        attribute(&mut bomb, "displayWindow", "box2i", &window);
        attribute(&mut bomb, "lineOrder", "lineOrder", &[0]);
        attribute(
            &mut bomb,
            "pixelAspectRatio",
            "float",
            &1.0_f32.to_le_bytes(),
        );
        attribute(&mut bomb, "screenWindowCenter", "v2f", &[0; 8]);
        attribute(
            &mut bomb,
            "screenWindowWidth",
            "float",
            &1.0_f32.to_le_bytes(),
        );
        bomb.push(0);
        let first_chunk = u64::try_from(bomb.len() + 8).unwrap();
        bomb.extend_from_slice(&first_chunk.to_le_bytes());
        let payload = [0_u8; 88]; // all 11 DWA counters zero
        bomb.extend_from_slice(&0_i32.to_le_bytes());
        bomb.extend_from_slice(&i32::try_from(payload.len()).unwrap().to_le_bytes());
        bomb.extend_from_slice(&payload);

        assert!(matches!(
            decode_image(&bomb, limits, None, &|| Rendition::Hdr),
            Err(DecodeError::OutputMemoryLimit { .. })
        ));
        assert!(matches!(
            decode_via_f32_reference(&bomb, limits),
            Err(DecodeError::OutputMemoryLimit { .. })
        ));
    }

    #[test]
    fn huge_chunk_table_metadata_hits_the_limit() {
        let limits = DecodeLimits::from_memory_ceiling_mib(64);
        // 1x600_000 RLE (1 line/block -> 600_000 chunks * 128 B = 76.8 MB > 64 MiB),
        // even though the pixel store itself is only ~3.6 MB.
        let bomb = header_only_exr(1, 600_000, 0, RLE);
        assert!(matches!(
            decode_image(&bomb, limits, None, &|| Rendition::Hdr),
            Err(DecodeError::OutputMemoryLimit { .. })
        ));
        assert!(matches!(
            decode_via_f32_reference(&bomb, limits),
            Err(DecodeError::OutputMemoryLimit { .. })
        ));
    }

    #[test]
    fn auxiliary_channel_blocks_hit_the_limit_on_both_paths() {
        let limits = DecodeLimits::from_memory_ceiling_mib(64);
        // RGB HALF alone fits easily; 200 FLOAT auxiliary channels make each
        // 32-line PIZ block 105 MB.
        let bomb = header_only_exr(4_096, 32, 200, PIZ);
        assert!(matches!(
            decode_image(&bomb, limits, None, &|| Rendition::Hdr),
            Err(DecodeError::OutputMemoryLimit { .. })
        ));
        assert!(matches!(
            decode_via_f32_reference(&bomb, limits),
            Err(DecodeError::OutputMemoryLimit { .. })
        ));
    }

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
            decode_image(&bomb, limits, None, &|| Rendition::Hdr),
            Err(DecodeError::OutputMemoryLimit { .. })
        ));
        assert!(matches!(
            decode_via_f32_reference(&bomb, limits),
            Err(DecodeError::OutputMemoryLimit { .. })
        ));
    }

    #[test]
    fn dwa_rle_64x_expansion_bound_hits_the_limit() {
        let limits = DecodeLimits::from_memory_ceiling_mib(64);
        let mut bomb = header_only_exr(16, 16, 0, DWAA);
        // rle_uncompressed = 2 MiB -> 64x RLE worst-case bound = 128 MiB > 64 MiB.
        let mut dwa_header = [0_u64; 11];
        dwa_header[0] = 2;
        dwa_header[6] = 2 * 1024 * 1024;
        let payload: Vec<u8> = dwa_header
            .iter()
            .flat_map(|counter| counter.to_le_bytes())
            .collect();
        bomb.extend_from_slice(&0_i32.to_le_bytes());
        bomb.extend_from_slice(&i32::try_from(payload.len()).unwrap().to_le_bytes());
        bomb.extend_from_slice(&payload);

        assert!(matches!(
            decode_image(&bomb, limits, None, &|| Rendition::Hdr),
            Err(DecodeError::OutputMemoryLimit { .. })
        ));
    }

    #[test]
    fn dwa_raw_incompressible_chunk_bypasses_dwa_header_check() {
        // A tiny 2x2 HALF RGB DWAA image has a raw block of 2*2*6 = 24 bytes
        // (< 88-byte DWA header), which `exr` stores raw when incompressible.
        let mut exr_bytes = Vec::new();
        let layer = exr::prelude::Layer::new(
            (2, 2),
            exr::prelude::LayerAttributes::default(),
            exr::prelude::Encoding {
                compression: Compression::DWAA(None),
                ..exr::prelude::Encoding::default()
            },
            exr::prelude::SpecificChannels::rgb(|Vec2(x, y)| {
                (
                    half::f16::from_f32(0.25 + f32::from(u16::try_from(x).unwrap())),
                    half::f16::from_f32(0.5 + f32::from(u16::try_from(y).unwrap())),
                    half::f16::from_f32(1.0),
                )
            }),
        );
        exr::prelude::Image::from_layer(layer)
            .write()
            .to_buffered(Cursor::new(&mut exr_bytes))
            .unwrap();

        let limits = DecodeLimits::from_memory_ceiling_mib(64);
        let direct = decode_image(&exr_bytes, limits, None, &|| Rendition::Hdr).unwrap();
        let reference = decode_via_f32_reference(&exr_bytes, limits).unwrap();
        assert_decoded_bit_exact(&direct, &reference);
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
            decode_image(&exr, limits, None, &|| Rendition::Hdr),
            Err(DecodeError::OutputMemoryLimit { .. })
        ));
    }

    #[test]
    fn multipart_mismatched_chunk_part_number_is_rejected() {
        let limits = DecodeLimits::from_memory_ceiling_mib(64);
        let mut exr = vec![0x76, 0x2F, 0x31, 0x01, 2, 0x10, 0, 0];
        write_multipart_header(&mut exr, "part0", 4, 1, 0, 0);
        write_multipart_header(&mut exr, "part1", 4, 1, 0, 0);
        exr.push(0); // end of headers
        let chunk_offset = u64::try_from(exr.len() + 16).unwrap();
        exr.extend_from_slice(&chunk_offset.to_le_bytes());
        exr.extend_from_slice(&chunk_offset.to_le_bytes());
        // Chunk claims part 1 instead of selected part 0.
        exr.extend_from_slice(&1_u32.to_le_bytes());
        exr.extend_from_slice(&0_i32.to_le_bytes());
        exr.extend_from_slice(&24_i32.to_le_bytes());
        exr.extend_from_slice(&[0_u8; 24]);

        let err = decode_image(&exr, limits, None, &|| Rendition::Hdr).unwrap_err();
        assert!(
            err.to_string().contains("part number"),
            "unexpected error: {err}"
        );
    }

    fn special_half(idx: usize) -> half::f16 {
        match idx % 11 {
            0 => half::f16::NAN,
            1 => half::f16::INFINITY,
            2 => half::f16::NEG_INFINITY,
            3 => half::f16::NEG_ZERO,
            4 => half::f16::from_f32(-0.5),
            5 => half::f16::from_f32(0.0),
            6 => half::f16::from_f32(0.25),
            7 => half::f16::from_f32(1.0),
            8 => half::f16::from_f32(12.5),
            9 => half::f16::from_f32(65_504.0),
            _ => half::f16::from_f32(0.000_25),
        }
    }

    #[test]
    fn direct_half_matches_f32_reference_bit_for_bit_across_compressions_and_layouts() {
        use exr::meta::attribute::{Chromaticities, LineOrder};
        use exr::prelude::{Encoding, Image, Layer, LayerAttributes, SpecificChannels};

        let limits = DecodeLimits::from_memory_ceiling_mib(256);
        let compressions = [
            Compression::Uncompressed,
            Compression::RLE,
            Compression::ZIP1,
            Compression::ZIP16,
            Compression::PIZ,
            Compression::DWAA(None),
        ];

        for compression in compressions {
            for line_order in [LineOrder::Increasing, LineOrder::Decreasing] {
                let mut exr_bytes = Vec::new();
                let attrs = LayerAttributes {
                    white_luminance: Some(300.0),
                    ..LayerAttributes::default()
                };
                let encoding = Encoding {
                    compression,
                    line_order,
                    ..Encoding::default()
                };
                let layer = Layer::new(
                    (37, 35),
                    attrs,
                    encoding,
                    SpecificChannels::rgba(|Vec2(x, y)| {
                        let idx = y * 37 + x;
                        let a = match idx % 7 {
                            0 => half::f16::ZERO,
                            1 => half::f16::NEG_ZERO,
                            2 => half::f16::ONE,
                            3 => half::f16::from_f32(0.5),
                            4 => half::f16::from_f32(1.5),
                            5 => half::f16::NAN,
                            _ => half::f16::from_f32(-0.25),
                        };
                        (
                            special_half(idx),
                            special_half(idx + 3),
                            special_half(idx + 7),
                            a,
                        )
                    }),
                );
                let mut image = Image::from_layer(layer);
                image.attributes.chromaticities = Some(Chromaticities {
                    red: Vec2(0.680, 0.320),
                    green: Vec2(0.265, 0.690),
                    blue: Vec2(0.150, 0.060),
                    white: Vec2(0.3127, 0.3290),
                });
                image
                    .write()
                    .to_buffered(Cursor::new(&mut exr_bytes))
                    .unwrap();

                let direct = decode_image(&exr_bytes, limits, None, &|| Rendition::Hdr).unwrap();
                let reference = decode_via_f32_reference(&exr_bytes, limits).unwrap();
                assert_decoded_bit_exact(&direct, &reference);
            }
        }
    }

    #[test]
    fn direct_half_rgb_aux_and_gray_alpha_match_f32_reference() {
        use exr::prelude::{Encoding, Image, Layer, LayerAttributes, SpecificChannels};

        let limits = DecodeLimits::from_memory_ceiling_mib(256);
        let mut rgb_bytes = Vec::new();
        let rgb_layer = Layer::new(
            (19, 17),
            LayerAttributes::default(),
            Encoding::UNCOMPRESSED,
            SpecificChannels::build()
                .with_channel("R")
                .with_channel("G")
                .with_channel("B")
                .with_channel("Z")
                .with_pixels(|Vec2(x, y)| {
                    let idx = y * 19 + x;
                    (
                        special_half(idx),
                        special_half(idx + 2),
                        special_half(idx + 5),
                        f32::from(u16::try_from(idx).unwrap()) * 0.1,
                    )
                }),
        );
        Image::from_layer(rgb_layer)
            .write()
            .to_buffered(Cursor::new(&mut rgb_bytes))
            .unwrap();
        let direct = decode_image(&rgb_bytes, limits, None, &|| Rendition::Hdr).unwrap();
        let reference = decode_via_f32_reference(&rgb_bytes, limits).unwrap();
        assert_decoded_bit_exact(&direct, &reference);

        let mut gray_bytes = Vec::new();
        let gray_layer = Layer::new(
            (19, 17),
            LayerAttributes::default(),
            Encoding {
                compression: Compression::PIZ,
                ..Encoding::default()
            },
            SpecificChannels::build()
                .with_channel("Y")
                .with_channel("A")
                .with_pixels(|Vec2(x, y)| {
                    let idx = y * 19 + x;
                    (
                        special_half(idx),
                        half::f16::from_f32(f32::from(u8::try_from(idx % 5).unwrap()) * 0.25),
                    )
                }),
        );
        Image::from_layer(gray_layer)
            .write()
            .to_buffered(Cursor::new(&mut gray_bytes))
            .unwrap();
        let direct = decode_image(&gray_bytes, limits, None, &|| Rendition::Hdr).unwrap();
        let reference = decode_via_f32_reference(&gray_bytes, limits).unwrap();
        assert_decoded_bit_exact(&direct, &reference);
    }

    #[test]
    fn f32_and_tiled_exrs_fall_back_cleanly() {
        use exr::prelude::{Blocks, Encoding, Image, Layer, LayerAttributes, SpecificChannels};

        let limits = DecodeLimits::from_memory_ceiling_mib(64);
        // F32 scanline EXR.
        let mut f32_bytes = Vec::new();
        let layer = Layer::new(
            (8, 6),
            LayerAttributes::default(),
            Encoding::UNCOMPRESSED,
            SpecificChannels::rgb(|Vec2(x, y)| {
                (
                    f32::from(u16::try_from(x).unwrap()) * 0.2,
                    f32::from(u16::try_from(y).unwrap()) * 0.3,
                    1.0_f32,
                )
            }),
        );
        Image::from_layer(layer)
            .write()
            .to_buffered(Cursor::new(&mut f32_bytes))
            .unwrap();
        let decoded = decode_image(&f32_bytes, limits, None, &|| Rendition::Hdr).unwrap();
        assert_eq!(decoded.width, 8);
        assert_eq!(decoded.height, 6);

        // Tiled HALF EXR.
        let mut tiled_bytes = Vec::new();
        let tiled = Layer::new(
            (16, 16),
            LayerAttributes::default(),
            Encoding {
                blocks: Blocks::Tiles(Vec2(8, 8)),
                ..Encoding::FAST_LOSSLESS
            },
            SpecificChannels::rgb(|Vec2(x, y)| {
                (
                    half::f16::from_f32(f32::from(u16::try_from(x).unwrap()) / 16.0),
                    half::f16::from_f32(f32::from(u16::try_from(y).unwrap()) / 16.0),
                    half::f16::ONE,
                )
            }),
        );
        Image::from_layer(tiled)
            .write()
            .to_buffered(Cursor::new(&mut tiled_bytes))
            .unwrap();
        let direct = decode_image(&tiled_bytes, limits, None, &|| Rendition::Hdr).unwrap();
        let reference = decode_via_f32_reference(&tiled_bytes, limits).unwrap();
        assert_decoded_bit_exact(&direct, &reference);
    }

    #[test]
    fn direct_half_matches_f32_reference_at_downsample_2_and_3() {
        use exr::prelude::{Encoding, Image, Layer, LayerAttributes, SpecificChannels};

        let limits = DecodeLimits::from_memory_ceiling_mib(256);
        // width = 4097 -> coarse_downsample = 2; width = 8193 -> coarse_downsample = 3.
        for (width, height, expected_ds) in [(4_097_usize, 35_usize, 2_u32), (8_193, 35, 3)] {
            for compression in [
                Compression::Uncompressed,
                Compression::RLE,
                Compression::ZIP1,
                Compression::ZIP16,
                Compression::PIZ,
            ] {
                let mut exr_bytes = Vec::new();
                let layer = Layer::new(
                    (width, height),
                    LayerAttributes::default(),
                    Encoding {
                        compression,
                        ..Encoding::default()
                    },
                    SpecificChannels::rgba(|Vec2(x, y)| {
                        let idx = y * width + x;
                        (
                            special_half(idx),
                            special_half(idx + 3),
                            special_half(idx + 7),
                            half::f16::from_f32(
                                f32::from(u8::try_from((idx % 5) + 1).unwrap()) * 0.2,
                            ),
                        )
                    }),
                );
                Image::from_layer(layer)
                    .write()
                    .to_buffered(Cursor::new(&mut exr_bytes))
                    .unwrap();

                let direct = decode_image(&exr_bytes, limits, None, &|| Rendition::Hdr).unwrap();
                let reference = decode_via_f32_reference(&exr_bytes, limits).unwrap();
                assert_eq!(direct.store.coarse_downsample(), expected_ds);
                if compression == Compression::Uncompressed || expected_ds == 2 {
                    assert_decoded_bit_exact(&direct, &reference);
                } else {
                    // Canonical tiles, histogram, peak and metadata are bit-exact;
                    // parallel block arrival at downsample >= 3 can reorder f64
                    // coarse sums by at most 1 ULP.
                    assert_eq!(direct.histogram, reference.histogram);
                    assert_eq!(
                        direct.source_peak.nits().to_bits(),
                        reference.source_peak.nits().to_bits()
                    );
                    for ty in 0..direct.store.tile_rows() {
                        for tx in 0..direct.store.tile_columns() {
                            assert_eq!(
                                direct.store.read_tile_rgba16f(tx, ty).unwrap(),
                                reference.store.read_tile_rgba16f(tx, ty).unwrap(),
                            );
                        }
                    }
                    for (&a, &b) in direct
                        .store
                        .coarse_pixels()
                        .iter()
                        .zip(reference.store.coarse_pixels())
                    {
                        let ulp_diff = a.to_bits().abs_diff(b.to_bits());
                        assert!(
                            ulp_diff <= 1,
                            "coarse mismatch: {a} vs {b} ({ulp_diff} ULP)"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn half_block_batches_stay_bounded_under_fixed_pool() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let live = AtomicUsize::new(0);
        let peak = AtomicUsize::new(0);
        let consumed = AtomicUsize::new(0);
        let batch_size = 2_usize;
        let total_chunks = 11_usize;

        let chunks = (0..total_chunks).map(|index| {
            let now = live.fetch_add(1, Ordering::SeqCst) + 1;
            peak.fetch_max(now, Ordering::SeqCst);
            Ok::<usize, std::io::Error>(index)
        });
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(batch_size)
            .build()
            .expect("2-thread pool");
        pool.install(|| {
            decompress_chunk_batches(
                chunks,
                batch_size,
                |chunk| chunk * 2,
                |block| {
                    let index = consumed.fetch_add(1, Ordering::SeqCst);
                    assert_eq!(block, index * 2);
                    live.fetch_sub(1, Ordering::SeqCst);
                    Ok(())
                },
            )
            .expect("bounded batch decompression");
        });
        assert_eq!(consumed.load(Ordering::SeqCst), total_chunks);
        assert_eq!(live.load(Ordering::SeqCst), 0);
        assert!(
            peak.load(Ordering::SeqCst) <= batch_size,
            "peak in-flight chunks {} exceeded batch_size {batch_size}",
            peak.load(Ordering::SeqCst)
        );
    }

    #[test]
    fn dwa_preflight_downgrades_to_sequential_when_only_one_block_fits() {
        use exr::prelude::{
            Encoding, Image, Layer, LayerAttributes, SpecificChannels, WritableImage,
        };

        let (width, height) = (64_usize, 64_usize);
        let sample = |value: usize| {
            half::f16::from_f32(f32::from(u8::try_from(value % 256).unwrap()) / 255.0)
        };
        let mut exr_bytes = Vec::new();
        let layer = Layer::new(
            (width, height),
            LayerAttributes::default(),
            Encoding {
                compression: Compression::DWAA(Some(45.0)),
                ..Encoding::default()
            },
            SpecificChannels::rgb(|Vec2(x, y)| {
                (
                    sample(x * 7 + y * 13),
                    sample(x * 11 + y * 5),
                    sample(x * 3 + y * 17),
                )
            }),
        );
        Image::from_layer(layer)
            .write()
            .to_buffered(Cursor::new(&mut exr_bytes))
            .expect("encode DWAA EXR");

        let meta = MetaData::read_from_buffered(Cursor::new(&exr_bytes), false).unwrap();
        let single_block = max_block_working_bytes(&meta).unwrap();
        let base_decode = u64_from_usize(height) + chunk_table_working_bytes(&meta).unwrap();
        let check = |parallel: bool, concurrency: u64, ceiling: u64| {
            validate_reachable_chunks(
                &exr_bytes,
                &meta,
                0,
                64,
                64,
                3,
                base_decode,
                single_block,
                parallel,
                concurrency,
                DecodeLimits {
                    memory_ceiling_bytes: usize::try_from(ceiling).unwrap(),
                },
                None,
            )
        };
        let (_, _, max_dwa) = check(true, 4, 64 * 1024 * 1024).unwrap();
        assert!(
            max_dwa > 0,
            "DWAA test image should use compressed DWA chunks"
        );

        let per_block = single_block + max_dwa;
        let mut lo = 0_u64;
        let mut hi = base_decode + per_block * 8 + 4 * 1024 * 1024;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if check(false, 1, mid).is_ok() {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        let base_cost = lo;

        // At exact 1-block ceiling, parallel request (concurrency=4) must downgrade
        // to `(false, 1)` rather than rejecting or exceeding the ceiling.
        let (parallel, concurrency, _) =
            check(true, 4, base_cost).expect("1-block ceiling should downgrade to sequential");
        assert!(!parallel);
        assert_eq!(concurrency, 1);

        // One byte below the 1-block ceiling must fail.
        assert!(matches!(
            check(true, 4, base_cost - 1),
            Err(DecodeError::OutputMemoryLimit { .. })
        ));
    }
}
