//! Opt-in HEIC / HEIF decoder backend powered by `libheif-rs`, including
//! 8/10/12-bit SDR/PQ/HLG images and ISO and Apple HDR gain maps
//! (`urn:com:apple:photo:2020:aux:hdrgainmap`).

use std::io;
use std::sync::OnceLock;

use libheif_rs::{
    Chroma, ColorPrimaries, ColorProfileNCLX, ColorSpace, DecodingOptions, HeifContext, HeifError,
    HeifErrorCode, HeifErrorSubCode, Image, ImageHandle, LibHeif, RgbChroma, SecurityLimits,
    TransferCharacteristics,
};

use super::avif::{
    container_hdr_target, gain_map_skip_reason, gain_pixels, resolve_primary_and_tmap,
    tmap_metadata,
};
use super::gain_map::{
    GainMapCandidate, GainMapEquation, GainMapMetadata, GainMapPixels, parse_apple_hdr_headroom,
};
use super::isobmff::{
    ALPHA_AUX_URN, AvifContainer, ColorBox, ItemProperty, items_referencing_like_libheif,
    strip_isobmff_exif_header,
};
use super::pipeline::{
    AlphaMode, ColorSpec, DecodeTarget, Orientation, PixelData, RawImage, allocate_vec,
    remaining_bytes, stored_channels, validate_ceiling,
};
use super::yuv::{
    AlphaPlane, PlaneRef, YuvFrame, YuvLayout, YuvMatrix, validate_plane_bounds, yuv_to_pixel_data,
};
use crate::decode::{DecodeError, DecodeLimits, GainMapSkipReason};
use crate::metadata::{MAX_METADATA_BYTES, parse_exif, parse_xmp_within, xmp_parser_bytes};
use crate::units::{u64_from_usize, usize_from_u32};

const APPLE_HDR_GAIN_MAP_URN: &str = "urn:com:apple:photo:2020:aux:hdrgainmap";
const HEVC_ALPHA_AUX_URN: &str = "urn:mpeg:hevc:2015:auxid:1";
const MAX_METADATA_BLOCKS: usize = 1_024;
/// `libheif` refuses files with more.
const MAX_LIBHEIF_ITEMS: usize = 1_000;
/// How many types of auxiliary images are copied at most. Photos have about ten of them.
const MAX_COPIED_TYPES: usize = 64;
const MAX_CODEC_THREADS: usize = 12;
const CODEC_DEFAULT_THREADS: u32 = 0;
const MAX_TILE_THREADS: usize = 8;
/// What `libheif` uses on its own. Gain maps keep it, since they get what memory
/// the image leaves, and more tiles at once might not fit.
const DEFAULT_TILE_THREADS: usize = 4;

/// The process's one `libheif` instance. Dropping the last instance unloads
/// the codec plugins, and the next one searches the plugin folders again.
fn lib_heif() -> &'static LibHeif {
    static LIB_HEIF: OnceLock<LibHeif> = OnceLock::new();
    LIB_HEIF.get_or_init(LibHeif::new)
}

#[expect(clippy::too_many_lines)] // Top-level orchestration of primary decode, metadata, and gain map.
pub(super) fn decode(
    bytes: &[u8],
    limits: DecodeLimits,
    target: DecodeTarget,
) -> Result<RawImage<'_>, DecodeError> {
    let lib_heif = lib_heif();
    // Before `libheif`, which reports a profile above the limit like a broken file
    // (`heic_images_count_every_copy_of_a_profile`).
    let container = match AvifContainer::parse(bytes, limits) {
        Ok(container) => Some(container),
        // The limits hold for this parser as well (`heic_reports_a_container_above_the_limit`).
        Err(
            error @ (DecodeError::DecoderMemoryLimit { .. }
            | DecodeError::OutputMemoryLimit { .. }
            | DecodeError::ScratchAllocation { .. }
            | DecodeError::SizeOverflow),
        ) => return Err(error),
        // If `libheif` accepts the file, it opens without what only the container tells.
        Err(error) => {
            tracing::debug!(%error, "failed to parse the HEIF container");
            None
        }
    };
    let max_pixels = u64_from_usize(limits.memory_ceiling_bytes) / 4;
    let ctx = open_heif_context(
        bytes,
        limits.memory_ceiling_bytes,
        Some(max_pixels),
        rayon::current_num_threads().clamp(DEFAULT_TILE_THREADS, MAX_TILE_THREADS),
    )
    .map_err(heif_err)?;
    let primary = container
        .as_ref()
        .and_then(|c| resolve_primary_and_tmap(c).ok());
    let handle = match &primary {
        Some(items) if items.display_id != items.color_id => ctx.image_handle(items.color_id),
        _ => ctx.primary_image_handle(),
    }
    .map_err(heif_err)?;
    let id = handle.item_id();

    let width = handle.width();
    let height = handle.height();
    let has_alpha = handle.has_alpha_channel();
    let premultiplied = handle.is_premultiplied_alpha();
    let bpc = handle.luma_bits_per_pixel().max(8);
    let est_bytes_per_px: u64 = if bpc > 8 { 8 } else { 4 };
    check_heic_preflight(
        width,
        height,
        handle.ispe_width(),
        handle.ispe_height(),
        est_bytes_per_px,
        stored_channels(has_alpha),
        limits,
        target,
    )?;

    // Decode in `ColorSpace::Undefined` so `libheif` keeps native YCbCr/RGB/Monochrome
    // planes without silently converting PQ/HLG HDR inputs to sRGB.
    // `libheif` applies `irot`/`imir`/`clap` by default (`ignore_transformations == false`).
    let codec_threads = codec_threads(container.as_ref(), id, has_alpha);
    let image = decode_native(lib_heif, &handle, codec_threads).map_err(heif_err)?;
    let dec_w = image.width();
    let dec_h = image.height();
    let (plane_w, plane_h, channels, max_bpc) = decoded_output_spec(&image)?;
    let actual_extra_bytes = output_storage_bytes(plane_w, plane_h, channels, max_bpc)?;
    // Decoded planes have an even channel count exactly when they carry alpha.
    let decoded_stored_channels = stored_channels(has_alpha || channels % 2 == 0);
    let plane_bytes = plane_bytes(&image);
    target.validate_memory(
        dec_w,
        dec_h,
        decoded_stored_channels,
        actual_extra_bytes,
        plane_bytes,
        limits,
    )?;
    if plane_w != dec_w || plane_h != dec_h {
        target.validate_memory(
            plane_w,
            plane_h,
            decoded_stored_channels,
            actual_extra_bytes,
            plane_bytes,
            limits,
        )?;
    }

    let nclx = image
        .color_profile_nclx()
        .or_else(|| handle.color_profile_nclx());
    // INVARIANT: `container` stays until the end of this function, with its tables and its
    // copy of every profile, also of those that no color comes from. So it counts beside all
    // that is made here (`heic_images_count_every_copy_of_a_profile`,
    // `heic_images_count_profiles_that_are_not_copied`).
    let container_bytes = container
        .as_ref()
        .map_or(0, |container| u64_from_usize(container.held_bytes()));
    let raw_icc = read_icc(container.as_ref(), &handle, &image, |icc_len| {
        let live_bytes = [container_bytes, plane_bytes, actual_extra_bytes];
        let required = live_bytes
            .into_iter()
            .fold(u64_from_usize(icc_len), u64::saturating_add);
        validate_ceiling(required, limits)
    })?;

    let (pixels, actual_has_alpha) = extract_heif_pixels(&image, nclx.as_ref())?;
    let alpha = if actual_has_alpha || has_alpha && pixels.channels() % 2 == 0 {
        if premultiplied || image.is_premultiplied_alpha() {
            AlphaMode::Associated
        } else {
            AlphaMode::Straight
        }
    } else {
        AlphaMode::Opaque
    };
    drop(image);

    // Without the alpha that an even number of channels ends with.
    let color_channels = if pixels.channels() <= 2 { 1 } else { 3 };
    let (color, transfer_code) = resolve_heif_color(raw_icc, nclx.as_ref(), color_channels)?;
    if color.icc_bytes() > 0 {
        // The profile stays until the pixels are converted.
        target.validate_memory(
            dec_w,
            dec_h,
            decoded_stored_channels,
            actual_extra_bytes
                .checked_add(u64_from_usize(color.icc_bytes()))
                .ok_or(DecodeError::SizeOverflow)?,
            plane_bytes,
            limits,
        )?;
    }
    let intensity_target = transfer_code.and_then(|code| {
        container_hdr_target(
            code,
            container.as_ref().and_then(|c| c.item_mdcv(id)),
            container.as_ref().and_then(|c| c.item_clli(id)),
        )
    });

    // Extract EXIF and XMP metadata blocks for display metadata and Apple HDR
    // headroom fallback. Do NOT re-apply EXIF orientation because `libheif`
    // already applied container `irot`/`imir`/`clap`.
    //
    // INVARIANT: all of it stays beside the pixels, the profile and `container` until the
    // gain map is known, and the XML parser takes memory beside its text
    // (`heic_metadata_is_left_out_where_it_does_not_fit`,
    // `heic_xmp_counts_what_the_parser_takes`).
    let mut metadata_budget = MAX_METADATA_BYTES;
    let mut room = remaining_bytes(
        limits,
        [
            container_bytes,
            u64_from_usize(pixels.byte_len()),
            u64_from_usize(color.icc_bytes()),
        ],
    );
    let raw_exif = read_metadata(
        &handle,
        container.as_ref(),
        *b"Exif",
        &mut metadata_budget,
        &mut room,
    );
    let raw_xmp = read_metadata(
        &handle,
        container.as_ref(),
        *b"mime",
        &mut metadata_budget,
        &mut room,
    );
    let exif = raw_exif.as_deref().ok().map(|tiff| parse_exif(tiff, 0));
    let xmp = raw_xmp
        .as_deref()
        .ok()
        .and_then(|text| parse_xmp_within(text, room));

    let mut orientation = Orientation::Identity;
    let gain_map = if let (Some(c), Some(items)) = (&container, primary)
        && let Some((tmap, aux)) = items.tmap
    {
        if items.display_id == tmap {
            orientation = c.item_orientation(tmap);
        }
        Some(match tmap_metadata(c, tmap, metadata_budget.min(room)) {
            Ok(metadata) => GainMapCandidate::Deferred {
                metadata,
                decode: Box::new(move |budget, limits| {
                    decode_iso_gain_map(bytes, aux, budget, limits)
                }),
            },
            Err(reason) => GainMapCandidate::Skipped(reason),
        })
    } else {
        extract_apple_gain_map(
            bytes,
            &ctx,
            container.as_ref(),
            &handle,
            [&raw_xmp, &raw_exif],
            metadata_budget,
            room,
        )
    };

    Ok(RawImage {
        svg: None,
        width: dec_w,
        height: dec_h,
        pixels,
        alpha,
        is_cmyk: false,
        orientation,
        color,
        intensity_target,
        linear_unit: None,
        exif,
        xmp,
        sanitize_non_finite: false,
        clamp_to_nominal_range: true,
        gain_map,
    })
}

/// `libde265` decodes on one thread unless told otherwise. Only an item that is
/// one coded image gets more, because the tiles of a grid already decode in
/// parallel and each of them would start its own threads. The same goes for its
/// alpha, which `libheif` decodes with the same options. If the item with the
/// alpha isn't found, it may be a grid.
pub(super) fn codec_threads(
    container: Option<&AvifContainer<'_>>,
    item_id: u32,
    has_alpha: bool,
) -> u32 {
    let is_coded_image = container.is_some_and(|container| {
        let is_coded = |id| {
            container
                .item_info(id)
                .is_some_and(|item| item.item_type == *b"hvc1")
        };
        let is_alpha = |&id: &u32| {
            matches!(
                container.item_aux_urn(id),
                Some(ALPHA_AUX_URN | HEVC_ALPHA_AUX_URN)
            )
        };
        let mut alpha_items = container
            .items_referencing(*b"auxl", item_id)
            .filter(is_alpha)
            .peekable();
        let alpha_is_coded = alpha_items.peek().is_some() && alpha_items.all(is_coded);
        is_coded(item_id) && (!has_alpha || alpha_is_coded)
    });
    if is_coded_image {
        u32::try_from(rayon::current_num_threads().min(MAX_CODEC_THREADS)).unwrap_or(1)
    } else {
        CODEC_DEFAULT_THREADS
    }
}

fn decode_native(
    lib: &LibHeif,
    handle: &ImageHandle,
    codec_threads: u32,
) -> libheif_rs::Result<Image> {
    let mut options = DecodingOptions::new().ok_or_else(|| HeifError {
        code: HeifErrorCode::MemoryAllocationError,
        sub_code: HeifErrorSubCode::Unspecified,
        message: "HEIC options allocation failed".to_owned(),
    })?;
    options.set_num_codec_threads(codec_threads);
    options.set_output_image_nclx_profile_passthrough(true);
    lib.decode(handle, ColorSpace::Undefined, Some(options))
}

fn gain_map_sample_bytes(width: u32, height: u32, channels: u64) -> u64 {
    (u64::from(width) * u64::from(height)).saturating_mul(channels * 2)
}

/// `limits` is what the base image leaves while the gain map is decoded, and `budget` what it
/// leaves for the samples. [`super::gain_map::prepare`] checks that as well, but only once they
/// are made.
///
/// INVARIANT: the samples are made beside the pixels
/// (`heic_gain_maps_count_beside_the_base_image`), and nothing that a gain map does not take
/// keeps it out (`heic_gain_maps_are_kept_where_they_fit`). One that is too large for `budget`
/// is not decoded first (`heic_gain_maps_that_do_not_fit_are_reported_as_such`).
fn decode_iso_gain_map(
    bytes: &[u8],
    id: u32,
    budget: usize,
    limits: DecodeLimits,
) -> Result<GainMapPixels, GainMapSkipReason> {
    let ctx = open_gain_map_context(bytes, limits)?;
    let handle = ctx
        .image_handle(id)
        .map_err(|error| heif_skip_reason(&error))?;
    let channels = match handle.preferred_decoding_colorspace() {
        Ok(ColorSpace::YCbCr(_) | ColorSpace::Rgb(_)) => 3,
        _ => 1,
    };
    if gain_map_sample_bytes(handle.width(), handle.height(), channels) > u64_from_usize(budget) {
        return Err(GainMapSkipReason::TooLarge);
    }
    let image = decode_native(lib_heif(), &handle, CODEC_DEFAULT_THREADS)
        .map_err(|error| heif_skip_reason(&error))?;
    let (plane_w, plane_h, channels, max_bpc) =
        decoded_output_spec(&image).map_err(|_| GainMapSkipReason::Malformed)?;
    let (width, height) = (image.width(), image.height());
    // The planes are free before the samples are made.
    let sample_bytes = gain_map_sample_bytes(width, height, u64_from_usize(channels));
    if sample_bytes > u64_from_usize(budget) {
        return Err(GainMapSkipReason::TooLarge); // The file need not declare the size.
    }
    let beside = plane_bytes(&image).max(sample_bytes);
    output_storage_bytes(plane_w, plane_h, channels, max_bpc)
        .and_then(|bytes| validate_ceiling(bytes.saturating_add(beside), limits))
        .map_err(|error| gain_map_skip_reason(&error))?;
    let nclx = image
        .color_profile_nclx()
        .or_else(|| handle.color_profile_nclx());
    let (pixels, _) = extract_heif_pixels(&image, nclx.as_ref()).map_err(|error| match error {
        DecodeError::UnsupportedColorProfile(_) => GainMapSkipReason::Unsupported,
        error => gain_map_skip_reason(&error),
    })?;
    drop(image);
    // ISO tmap combines transformed items. libheif already applied each
    // item's irot/imir, so the gain map is in the same space as the base.
    gain_pixels(width, height, pixels)
}

/// `metadata` is the XMP and the EXIF of the main image, which can tell the headroom.
fn extract_apple_gain_map<'a>(
    file_bytes: &'a [u8],
    ctx: &HeifContext<'_>,
    container: Option<&AvifContainer<'_>>,
    primary: &ImageHandle,
    metadata: [&MetadataBlock; 2],
    mut metadata_budget: usize,
    mut room: usize,
) -> Option<GainMapCandidate<'a>> {
    // INVARIANT: `auxiliary_type` copies a text of any length, so it is asked only if the
    // container does not tell the type, and if the longest that the file can have fits
    // (`heic_types_of_auxiliary_images_are_not_copied`).
    let is_gain_map = |aux: &ImageHandle| match container {
        Some(container) => container.item_aux_urn(aux.item_id()) == Some(APPLE_HDR_GAIN_MAP_URN),
        None => {
            file_bytes.len() <= room
                && aux
                    .auxiliary_type()
                    .is_ok_and(|urn| urn == APPLE_HDR_GAIN_MAP_URN)
        }
    };
    // INVARIANT: never asks for `ImageHandle::auxiliary_images`, which lists every reference,
    // however often the file repeats one. That takes quadratic time, and memory that nothing
    // counts. A file of 260 KB took two minutes (`repeated_references_do_not_stall_a_heic`).
    // The images are those that `libheif` lists, also if the container has others
    // (`a_heic_uses_the_first_gain_map_of_its_image`).
    let max_images = match container {
        Some(_) => usize::MAX,
        // Each copy can be as long as the file
        // (`repeated_references_do_not_copy_a_long_type_each_time`).
        None => MAX_COPIED_TYPES,
    };
    let mut found: Option<ImageHandle> = None;
    for id in
        items_referencing_like_libheif(file_bytes, *b"auxl", primary.item_id()).take(max_images)
    {
        // The list of `libheif` starts with the lowest number.
        if found.as_ref().is_none_or(|known| id < known.item_id())
            && let Some(image) = ctx.image_handle(id).ok().filter(is_gain_map)
        {
            found = Some(image);
        }
    }
    let gain_map = found?;

    let aux_xmp = read_metadata(
        &gain_map,
        container,
        *b"mime",
        &mut metadata_budget,
        &mut room,
    );
    let headroom = match apple_headroom(&aux_xmp, metadata, room) {
        Ok(headroom) => headroom,
        Err(reason) => return Some(GainMapCandidate::Skipped(reason)),
    };

    // `libheif` applies the container's `irot`/`imir` of each item. Undo those of the gain
    // map and apply those of the main image to align them.
    let align_orientation = container.map_or(Orientation::Identity, |container| {
        let [gain_map, primary] =
            [&gain_map, primary].map(|image| container.item_orientation(image.item_id()));
        gain_map.inverse().then(primary)
    });

    let metadata = GainMapMetadata {
        use_base_color_space: true,
        equation: GainMapEquation::AppleLinear { headroom },
        alternate_color: None,
    };
    let id = gain_map.item_id();
    let decode = Box::new(move |budget, limits| {
        decode_apple_gain_map_pixels(file_bytes, id, align_orientation, budget, limits)
    });
    Some(GainMapCandidate::Deferred { metadata, decode })
}

/// Looks into the XMP of the gain map, then into the XMP and the EXIF of the main image.
///
/// INVARIANT: where one of them does not fit, the next one could give another headroom, and
/// so other colors (`apple_gain_maps_do_not_change_where_metadata_does_not_fit`).
fn apple_headroom(
    aux_xmp: &MetadataBlock,
    [xmp, exif]: [&MetadataBlock; 2],
    room: usize,
) -> Result<f32, GainMapSkipReason> {
    let read = |block: &MetadataBlock| match block {
        Err(MissingMetadata::DoesNotFit) => Err(GainMapSkipReason::TooLarge),
        _ => Ok(()),
    };
    for xmp in [aux_xmp, xmp] {
        read(xmp)?;
        let Ok(text) = xmp else { continue };
        if xmp_parser_bytes(text) > u64_from_usize(room) {
            return Err(GainMapSkipReason::TooLarge);
        }
        if let Some(headroom) = parse_apple_hdr_headroom(Some(text), None, None) {
            return Ok(headroom);
        }
    }
    read(exif)?;
    parse_apple_hdr_headroom(None, None, exif.as_deref().ok()).ok_or(GainMapSkipReason::Malformed)
}

/// `budget` and `limits` are those of [`decode_iso_gain_map`].
///
/// INVARIANT: the samples are made beside the planes, and turning them takes a second copy
/// (`turned_apple_gain_maps_count_twice`).
fn decode_apple_gain_map_pixels(
    file_bytes: &[u8],
    id: u32,
    align_orientation: Orientation,
    budget: usize,
    limits: DecodeLimits,
) -> Result<GainMapPixels, GainMapSkipReason> {
    let lib_heif = lib_heif();
    let ctx = open_gain_map_context(file_bytes, limits)?;
    let handle = ctx
        .image_handle(id)
        .map_err(|error| heif_skip_reason(&error))?;
    if gain_map_sample_bytes(handle.width(), handle.height(), 1) > u64_from_usize(budget) {
        return Err(GainMapSkipReason::TooLarge);
    }
    let image = lib_heif
        .decode(&handle, ColorSpace::Monochrome, None)
        .or_else(|_| lib_heif.decode(&handle, ColorSpace::Undefined, None))
        .map_err(|error| heif_skip_reason(&error))?;
    let planes = image.planes();
    let y_plane = planes.y.or(planes.r).ok_or(GainMapSkipReason::Malformed)?;
    let (width, height) = (y_plane.width, y_plane.height);
    let bit_depth = checked_plane_depth(&y_plane).map_err(|_| GainMapSkipReason::Malformed)?;
    let sample_bytes = gain_map_sample_bytes(width, height, 1);
    if sample_bytes > u64_from_usize(budget) {
        return Err(GainMapSkipReason::TooLarge);
    }
    let turned_bytes = if align_orientation == Orientation::Identity {
        0
    } else {
        sample_bytes
    };
    let beside = plane_bytes(&image).max(turned_bytes);
    validate_ceiling(sample_bytes.saturating_add(beside), limits)
        .map_err(|error| gain_map_skip_reason(&error))?;

    let bytes_per_sample = if bit_depth > 8 { 2 } else { 1 };
    let row_bytes = usize_from_u32(width) * bytes_per_sample;
    let mut samples = Vec::new();
    samples
        .try_reserve_exact(usize_from_u32(width) * usize_from_u32(height))
        .map_err(|_| GainMapSkipReason::OutOfMemory)?;
    for row in 0..usize_from_u32(height) {
        let start = row * y_plane.stride;
        let row = &y_plane.data[start..start + row_bytes];
        if bit_depth > 8 {
            let codes = row.as_chunks::<2>().0.iter();
            samples
                .extend(codes.map(|&code| scale_bpc_to_u16(u16::from_ne_bytes(code), bit_depth)));
        } else {
            samples.extend(row.iter().map(|&code| u16::from(code) * 257));
        }
    }
    drop(image);
    let pixels = GainMapPixels {
        width,
        height,
        channels: 1,
        samples,
    };
    pixels.apply_orientation(align_orientation)
}

fn open_gain_map_context(
    bytes: &[u8],
    limits: DecodeLimits,
) -> Result<HeifContext<'_>, GainMapSkipReason> {
    let max_bytes = limits.memory_ceiling_bytes;
    let max_pixels = Some(u64_from_usize(max_bytes));
    open_heif_context(bytes, max_bytes, max_pixels, DEFAULT_TILE_THREADS)
        .map_err(|error| heif_skip_reason(&error))
}

fn heif_skip_reason(error: &HeifError) -> GainMapSkipReason {
    match (error.sub_code, error.code) {
        (HeifErrorSubCode::SecurityLimitExceeded, _) => GainMapSkipReason::TooLarge,
        (_, HeifErrorCode::MemoryAllocationError) => GainMapSkipReason::OutOfMemory,
        _ => GainMapSkipReason::Malformed,
    }
}

fn extract_heif_pixels(
    image: &Image,
    nclx: Option<&ColorProfileNCLX>,
) -> Result<(PixelData, bool), DecodeError> {
    let cs = image.color_space().unwrap_or(ColorSpace::Undefined);
    let planes = image.planes();
    let alpha_plane = planes.a.as_ref().map(|a| AlphaPlane {
        plane: PlaneRef {
            bytes: a.data,
            stride_bytes: a.stride,
            width: a.width,
            height: a.height,
        },
        bit_depth: a.bits_per_pixel.max(8),
        full_range: true,
    });
    let has_alpha = alpha_plane.is_some();

    match cs {
        ColorSpace::YCbCr(chroma) => {
            extract_heif_ycbcr(&planes, chroma, nclx, alpha_plane, has_alpha)
        }
        ColorSpace::Monochrome => extract_heif_monochrome(&planes, nclx, alpha_plane, has_alpha),
        ColorSpace::Rgb(RgbChroma::C444) => extract_heif_planar_rgb(&planes, has_alpha),
        ColorSpace::Rgb(chroma) => extract_heif_interleaved_rgb(&planes, chroma),
        _ => Err(heif_msg("unsupported HEIC decoded colorspace")),
    }
}

fn extract_heif_ycbcr(
    planes: &libheif_rs::Planes<&[u8]>,
    chroma: Chroma,
    nclx: Option<&ColorProfileNCLX>,
    alpha_plane: Option<AlphaPlane<'_>>,
    has_alpha: bool,
) -> Result<(PixelData, bool), DecodeError> {
    let y = planes
        .y
        .as_ref()
        .ok_or_else(|| heif_msg("HEIC YCbCr missing Y plane"))?;
    let cb = planes
        .cb
        .as_ref()
        .ok_or_else(|| heif_msg("HEIC YCbCr missing Cb plane"))?;
    let cr = planes
        .cr
        .as_ref()
        .ok_or_else(|| heif_msg("HEIC YCbCr missing Cr plane"))?;
    let layout = match chroma {
        Chroma::C420 => YuvLayout::Yuv420,
        Chroma::C422 => YuvLayout::Yuv422,
        Chroma::C444 => YuvLayout::Yuv444,
    };
    let matrix_code = nclx.map_or(6, |n| n.matrix_coefficients() as u8);
    let full_range = nclx.is_none_or(|n| n.full_range_flag() != 0);
    let matrix = YuvMatrix::from_cicp(matrix_code).ok_or_else(|| {
        DecodeError::UnsupportedColorProfile(format!(
            "unsupported HEIC matrix coefficients {matrix_code}"
        ))
    })?;
    let frame = YuvFrame {
        width: y.width,
        height: y.height,
        bit_depth: y.bits_per_pixel.max(8),
        layout,
        matrix,
        full_range,
        y: PlaneRef {
            bytes: y.data,
            stride_bytes: y.stride,
            width: y.width,
            height: y.height,
        },
        u: Some(PlaneRef {
            bytes: cb.data,
            stride_bytes: cb.stride,
            width: cb.width,
            height: cb.height,
        }),
        v: Some(PlaneRef {
            bytes: cr.data,
            stride_bytes: cr.stride,
            width: cr.width,
            height: cr.height,
        }),
        alpha: alpha_plane,
    };
    Ok((yuv_to_pixel_data(&frame)?, has_alpha))
}

fn extract_heif_monochrome(
    planes: &libheif_rs::Planes<&[u8]>,
    nclx: Option<&ColorProfileNCLX>,
    alpha_plane: Option<AlphaPlane<'_>>,
    has_alpha: bool,
) -> Result<(PixelData, bool), DecodeError> {
    let y = planes
        .y
        .as_ref()
        .ok_or_else(|| heif_msg("HEIC Monochrome missing Y plane"))?;
    let full_range = nclx.is_none_or(|n| n.full_range_flag() != 0);
    let frame = YuvFrame {
        width: y.width,
        height: y.height,
        bit_depth: y.bits_per_pixel.max(8),
        layout: YuvLayout::Monochrome,
        matrix: YuvMatrix::Bt601,
        full_range,
        y: PlaneRef {
            bytes: y.data,
            stride_bytes: y.stride,
            width: y.width,
            height: y.height,
        },
        u: None,
        v: None,
        alpha: alpha_plane,
    };
    Ok((yuv_to_pixel_data(&frame)?, has_alpha))
}

fn checked_plane_depth(plane: &libheif_rs::Plane<&[u8]>) -> Result<u8, DecodeError> {
    let depth = plane.bits_per_pixel.max(8);
    validate_plane_bounds(
        plane.width,
        plane.height,
        plane.stride,
        if depth > 8 { 2 } else { 1 },
        plane.data.len(),
        "HEIC",
    )?;
    Ok(depth)
}

fn extract_heif_planar_rgb(
    planes: &libheif_rs::Planes<&[u8]>,
    has_alpha: bool,
) -> Result<(PixelData, bool), DecodeError> {
    let red = planes
        .r
        .as_ref()
        .ok_or_else(|| heif_msg("HEIC planar RGB missing R plane"))?;
    let green = planes
        .g
        .as_ref()
        .ok_or_else(|| heif_msg("HEIC planar RGB missing G plane"))?;
    let blue = planes
        .b
        .as_ref()
        .ok_or_else(|| heif_msg("HEIC planar RGB missing B plane"))?;
    if green.width != red.width
        || green.height != red.height
        || blue.width != red.width
        || blue.height != red.height
    {
        return Err(heif_msg("HEIC planar RGB channel dimensions do not match"));
    }
    let r_bpc = checked_plane_depth(red)?;
    let g_bpc = checked_plane_depth(green)?;
    let b_bpc = checked_plane_depth(blue)?;
    let mut output_u16 = r_bpc > 8 || g_bpc > 8 || b_bpc > 8;
    if let Some(alpha) = &planes.a {
        if alpha.width != red.width || alpha.height != red.height {
            return Err(heif_msg("HEIC planar alpha dimensions do not match RGB"));
        }
        output_u16 |= checked_plane_depth(alpha)? > 8;
    }

    let width = usize_from_u32(red.width);
    let height = usize_from_u32(red.height);
    let channels = if has_alpha { 4 } else { 3 };
    let count = width
        .checked_mul(height)
        .and_then(|p| p.checked_mul(channels))
        .ok_or(DecodeError::SizeOverflow)?;
    if output_u16 {
        let mut out = allocate_vec::<u16>(count, false)?;
        let read_plane_u16 = |plane: &libheif_rs::Plane<&[u8]>, row: usize, col: usize, bpc: u8| {
            let raw = if bpc > 8 {
                read_ne_u16(plane.data, row * plane.stride + col * 2)
            } else {
                u16::from(plane.data[row * plane.stride + col])
            };
            scale_bpc_to_u16(raw, bpc)
        };
        for row in 0..height {
            for col in 0..width {
                let dst = (row * width + col) * channels;
                out[dst] = read_plane_u16(red, row, col, r_bpc);
                out[dst + 1] = read_plane_u16(green, row, col, g_bpc);
                out[dst + 2] = read_plane_u16(blue, row, col, b_bpc);
                if let Some(alpha) = &planes.a {
                    let abpc = alpha.bits_per_pixel.max(8);
                    out[dst + 3] = read_plane_u16(alpha, row, col, abpc);
                }
            }
        }
        Ok((
            PixelData::U16 {
                samples: out,
                channels,
            },
            has_alpha,
        ))
    } else {
        let mut out = allocate_vec::<u8>(count, false)?;
        for row in 0..height {
            for col in 0..width {
                let dst = (row * width + col) * channels;
                out[dst] = red.data[row * red.stride + col];
                out[dst + 1] = green.data[row * green.stride + col];
                out[dst + 2] = blue.data[row * blue.stride + col];
                if let Some(alpha) = &planes.a {
                    out[dst + 3] = alpha.data[row * alpha.stride + col];
                }
            }
        }
        Ok((
            PixelData::U8 {
                samples: out,
                channels,
            },
            has_alpha,
        ))
    }
}

fn extract_heif_interleaved_rgb(
    planes: &libheif_rs::Planes<&[u8]>,
    chroma: RgbChroma,
) -> Result<(PixelData, bool), DecodeError> {
    let inter = planes
        .interleaved
        .as_ref()
        .ok_or_else(|| heif_msg("HEIC interleaved RGB missing plane"))?;
    let (channels, is_16, big_endian) = match chroma {
        RgbChroma::Rgb => (3, false, false),
        RgbChroma::Rgba => (4, false, false),
        RgbChroma::HdrRgbLe => (3, true, false),
        RgbChroma::HdrRgbaLe => (4, true, false),
        RgbChroma::HdrRgbBe => (3, true, true),
        RgbChroma::HdrRgbaBe => (4, true, true),
        RgbChroma::C444 => unreachable!(),
    };
    let bytes_per_pixel = channels * if is_16 { 2 } else { 1 };
    validate_plane_bounds(
        inter.width,
        inter.height,
        inter.stride,
        bytes_per_pixel,
        inter.data.len(),
        "HEIC",
    )?;
    let width = usize_from_u32(inter.width);
    let height = usize_from_u32(inter.height);
    let count = width
        .checked_mul(height)
        .and_then(|p| p.checked_mul(channels))
        .ok_or(DecodeError::SizeOverflow)?;
    if is_16 {
        let bpc = inter.bits_per_pixel.max(8);
        let mut out = allocate_vec::<u16>(count, false)?;
        for row in 0..height {
            let row_start = row * inter.stride;
            for col in 0..width * channels {
                let off = row_start + col * 2;
                let raw = if big_endian {
                    u16::from_be_bytes([inter.data[off], inter.data[off + 1]])
                } else {
                    u16::from_le_bytes([inter.data[off], inter.data[off + 1]])
                };
                out[row * width * channels + col] = scale_bpc_to_u16(raw, bpc);
            }
        }
        Ok((
            PixelData::U16 {
                samples: out,
                channels,
            },
            channels == 4,
        ))
    } else {
        let mut out = allocate_vec::<u8>(count, false)?;
        let row_bytes = width * channels;
        for row in 0..height {
            let src_start = row * inter.stride;
            let dst_start = row * row_bytes;
            out[dst_start..dst_start + row_bytes]
                .copy_from_slice(&inter.data[src_start..src_start + row_bytes]);
        }
        Ok((
            PixelData::U8 {
                samples: out,
                channels,
            },
            channels == 4,
        ))
    }
}

fn resolve_heif_color(
    icc: Option<Vec<u8>>,
    nclx: Option<&ColorProfileNCLX>,
    color_channels: usize,
) -> Result<(ColorSpec, Option<u8>), DecodeError> {
    if let Some(icc_bytes) = icc
        && !icc_bytes.is_empty()
    {
        // The range of the coded picture is that of `nclx`, not of the profile.
        let resolved = ColorSpec::from_icc(icc_bytes, true)?;
        if !resolved.0.is_mismatched_icc(color_channels) {
            return Ok(resolved);
        }
    }
    if let Some(nclx) = nclx {
        let primaries = map_heif_primaries(nclx.color_primaries());
        let transfer = map_heif_transfer(nclx.transfer_characteristics());
        let spec = ColorSpec::from_cicp(primaries, transfer, 0, true)?;
        return Ok((spec, Some(transfer)));
    }
    Ok((ColorSpec::srgb(), None))
}

fn open_heif_context(
    bytes: &[u8],
    max_memory_bytes: usize,
    max_pixels: Option<u64>,
    tile_threads: usize,
) -> libheif_rs::Result<HeifContext<'_>> {
    let mut ctx = HeifContext::new()?;
    let sec = build_security_limits(max_memory_bytes, max_pixels);
    ctx.set_security_limits(&sec)?;
    ctx.set_max_decoding_threads(u32::try_from(tile_threads).unwrap_or(1));
    ctx.read_bytes(bytes)?;
    Ok(ctx)
}

/// Tightens `libheif`'s default security limits without ever weakening them.
/// Note that `0` disables a limit in `libheif`, so non-zero floors of `1` are used.
fn clamp_limit_u64(current: u64, cap: u64) -> u64 {
    let cap = cap.max(1);
    if current == 0 {
        cap
    } else {
        current.min(cap).max(1)
    }
}

fn clamp_limit_u32(current: u32, cap: u32) -> u32 {
    let cap = cap.max(1);
    if current == 0 {
        cap
    } else {
        current.min(cap).max(1)
    }
}

pub(super) fn build_security_limits(
    max_memory_bytes: usize,
    max_pixels: Option<u64>,
) -> SecurityLimits {
    let mut sec = SecurityLimits::new();
    let mem = u64_from_usize(max_memory_bytes).max(1);
    sec.set_max_memory_block_size(clamp_limit_u64(sec.max_memory_block_size(), mem));
    sec.set_max_total_memory(clamp_limit_u64(sec.max_total_memory(), mem));
    let icc_cap = u32::try_from(max_memory_bytes.min(MAX_METADATA_BYTES))
        .unwrap_or(u32::MAX)
        .max(1);
    sec.set_max_color_profile_size(clamp_limit_u32(sec.max_color_profile_size(), icc_cap));
    if let Some(pixels) = max_pixels {
        sec.set_max_image_size_pixels(clamp_limit_u64(sec.max_image_size_pixels(), pixels));
    }
    sec
}

/// Validates both transformed `(width, height)` and pre-crop coded
/// `(ispe_width, ispe_height)` dimensions before `libheif` decodes the image.
#[expect(clippy::too_many_arguments)]
pub(super) fn check_heic_preflight(
    width: u32,
    height: u32,
    ispe_width: i32,
    ispe_height: i32,
    bytes_per_px: u64,
    stored_channels: usize,
    limits: DecodeLimits,
    target: DecodeTarget,
) -> Result<(), DecodeError> {
    let transformed_extra = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|p| p.checked_mul(bytes_per_px))
        .ok_or(DecodeError::SizeOverflow)?;
    let coded_extra = if ispe_width > 0 && ispe_height > 0 {
        let iw = u64::try_from(ispe_width).map_err(|_| DecodeError::SizeOverflow)?;
        let ih = u64::try_from(ispe_height).map_err(|_| DecodeError::SizeOverflow)?;
        iw.checked_mul(ih)
            .and_then(|p| p.checked_mul(bytes_per_px))
            .ok_or(DecodeError::SizeOverflow)?
    } else {
        0
    };
    let planes = transformed_extra.max(coded_extra);
    // The HEVC decoder's picture is copied into `libheif`'s planes.
    target.validate_memory(width, height, stored_channels, planes, planes, limits)
}

/// Computes the actual interleaved output buffer byte count from decoded plane
/// dimensions, channel count, and maximum participating plane bit depth.
pub(super) fn output_storage_bytes(
    width: u32,
    height: u32,
    channels: usize,
    max_bit_depth: u8,
) -> Result<u64, DecodeError> {
    let bps: u64 = if max_bit_depth > 8 { 2 } else { 1 };
    u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|p| p.checked_mul(u64_from_usize(channels)))
        .and_then(|samples| samples.checked_mul(bps))
        .ok_or(DecodeError::SizeOverflow)
}

/// Size of the planes that `libheif` holds while they are converted.
fn plane_bytes(image: &Image) -> u64 {
    let planes = image.planes();
    [
        planes.y,
        planes.cb,
        planes.cr,
        planes.r,
        planes.g,
        planes.b,
        planes.a,
        planes.interleaved,
    ]
    .iter()
    .flatten()
    .map(|plane| u64_from_usize(plane.data.len()))
    .sum()
}

fn decoded_output_spec(image: &Image) -> Result<(u32, u32, usize, u8), DecodeError> {
    let cs = image.color_space().unwrap_or(ColorSpace::Undefined);
    let planes = image.planes();
    let alpha_bpc = planes.a.as_ref().map(|a| a.bits_per_pixel.max(8));
    let has_alpha = alpha_bpc.is_some();
    match cs {
        ColorSpace::YCbCr(_) => {
            let y = planes
                .y
                .as_ref()
                .ok_or_else(|| heif_msg("HEIC YCbCr missing Y plane"))?;
            let max_bpc = y.bits_per_pixel.max(8).max(alpha_bpc.unwrap_or(8));
            Ok((y.width, y.height, if has_alpha { 4 } else { 3 }, max_bpc))
        }
        ColorSpace::Monochrome => {
            let y = planes
                .y
                .as_ref()
                .ok_or_else(|| heif_msg("HEIC Monochrome missing Y plane"))?;
            let max_bpc = y.bits_per_pixel.max(8).max(alpha_bpc.unwrap_or(8));
            Ok((y.width, y.height, if has_alpha { 2 } else { 1 }, max_bpc))
        }
        ColorSpace::Rgb(RgbChroma::C444) => {
            let r = planes
                .r
                .as_ref()
                .ok_or_else(|| heif_msg("HEIC planar RGB missing R plane"))?;
            let g_bpc = planes.g.as_ref().map_or(8, |p| p.bits_per_pixel.max(8));
            let b_bpc = planes.b.as_ref().map_or(8, |p| p.bits_per_pixel.max(8));
            let max_bpc = r
                .bits_per_pixel
                .max(8)
                .max(g_bpc)
                .max(b_bpc)
                .max(alpha_bpc.unwrap_or(8));
            Ok((r.width, r.height, if has_alpha { 4 } else { 3 }, max_bpc))
        }
        ColorSpace::Rgb(chroma) => {
            let inter = planes
                .interleaved
                .as_ref()
                .ok_or_else(|| heif_msg("HEIC interleaved RGB missing plane"))?;
            let (channels, is_16) = match chroma {
                RgbChroma::Rgb => (3, false),
                RgbChroma::Rgba => (4, false),
                RgbChroma::HdrRgbLe | RgbChroma::HdrRgbBe => (3, true),
                RgbChroma::HdrRgbaLe | RgbChroma::HdrRgbaBe => (4, true),
                RgbChroma::C444 => unreachable!(),
            };
            Ok((
                inter.width,
                inter.height,
                channels,
                if is_16 { 16 } else { 8 },
            ))
        }
        _ => Err(heif_msg("unsupported HEIC decoded colorspace")),
    }
}

/// `check_fits` gets the size of the profile before it is copied, which only the container
/// tells, and what the copy really has.
fn read_icc(
    container: Option<&AvifContainer<'_>>,
    handle: &ImageHandle,
    image: &Image,
    check_fits: impl Fn(usize) -> Result<(), DecodeError>,
) -> Result<Option<Vec<u8>>, DecodeError> {
    let expected = container.and_then(|container| icc_of_item(container, handle.item_id()));
    check_fits(expected.map_or(0, <[u8]>::len))?;
    let profile = handle
        .color_profile_raw()
        .or_else(|| image.color_profile_raw())
        .map(|profile| profile.data);
    check_fits(profile.as_ref().map_or(0, Vec::len))?;
    Ok(profile)
}

/// The profile that `libheif` uses for an item: the last one that it has, or else that of the
/// first item which it is made of.
fn icc_of_item<'a>(container: &'a AvifContainer<'_>, item_id: u32) -> Option<&'a [u8]> {
    let source = |&id: &u32| {
        let kind = container.item_info(id)?.item_type;
        let sources = container.references_from(*b"dimg", id);
        matches!(&kind, b"grid" | b"iden").then(|| sources.first().copied())?
    };
    // Broken items can be made of each other.
    std::iter::successors(Some(item_id), source)
        .take(MAX_LIBHEIF_ITEMS)
        .find_map(|id| {
            let properties = container.item_properties(id);
            let profiles = properties.filter_map(|property| match property {
                ItemProperty::Color(ColorBox::Icc(bytes)) => Some(bytes.as_slice()),
                _ => None,
            });
            profiles.last()
        })
}

fn list_metadata_ids(handle: &ImageHandle, filter: [u8; 4]) -> Vec<u32> {
    let count = handle.number_of_metadata_blocks(&filter);
    if count <= 0 {
        return Vec::new();
    }
    let capped = usize::try_from(count)
        .unwrap_or(MAX_METADATA_BLOCKS)
        .min(MAX_METADATA_BLOCKS);
    let mut ids = Vec::new();
    if ids.try_reserve_exact(capped).is_err() {
        return Vec::new();
    }
    ids.resize(capped, 0);
    let filled = handle.metadata_block_ids(&mut ids, &filter);
    ids.truncate(filled);
    ids
}

#[derive(Clone, Copy, Debug)]
enum MissingMetadata {
    NotFound,
    DoesNotFit,
}

type MetadataBlock = Result<Vec<u8>, MissingMetadata>;

/// Reads the first EXIF or XMP of an image if it fits into `room`, and takes it from there.
/// All that is read shares `budget`. An image without its metadata is better than none, but
/// the log says why.
fn read_metadata(
    handle: &ImageHandle,
    container: Option<&AvifContainer<'_>>,
    kind: [u8; 4],
    budget: &mut usize,
    room: &mut usize,
) -> MetadataBlock {
    for id in list_metadata_ids(handle, kind) {
        let is_xmp = |kind: &str| kind.eq_ignore_ascii_case("application/rdf+xml");
        if kind == *b"mime" && !handle.metadata_content_type(id).is_some_and(is_xmp) {
            continue;
        }
        let size = match handle.metadata_size(id) {
            // `libheif` reports what is above the memory limit like an empty item.
            0 => container.map_or(0, |container| container.item_len(id)),
            size => size,
        };
        if size > *budget {
            tracing::debug!(size, budget, "left out metadata of a HEIC");
            continue;
        }
        if size > *room {
            tracing::debug!(size, room, "left out metadata of a HEIC that does not fit");
            return Err(MissingMetadata::DoesNotFit);
        }
        let Ok(mut raw) = handle.metadata(id) else {
            continue;
        };
        *budget -= raw.len();
        if kind == *b"Exif" {
            let Some(tiff) = strip_isobmff_exif_header(&raw) else {
                continue;
            };
            let start = raw.len() - tiff.len();
            raw.drain(..start);
        }
        // Without what comes before the EXIF, the copy is as large as before.
        *room -= raw.capacity();
        return Ok(raw);
    }
    Err(MissingMetadata::NotFound)
}

const fn map_heif_primaries(p: ColorPrimaries) -> u8 {
    match p {
        ColorPrimaries::ITU_R_BT_470_6_System_M => 4,
        ColorPrimaries::ITU_R_BT_470_6_System_B_G => 5,
        ColorPrimaries::ITU_R_BT_601_6 => 6,
        ColorPrimaries::SMPTE_240M => 7,
        ColorPrimaries::GenericFilm => 8,
        ColorPrimaries::ITU_R_BT_2020_2_and_2100_0 => 9,
        ColorPrimaries::SMPTE_ST_428_1 => 10,
        ColorPrimaries::SMPTE_RP_431_2 => 11,
        ColorPrimaries::SMPTE_EG_432_1 => 12,
        ColorPrimaries::EBU_Tech_3213_E => 22,
        _ => 1,
    }
}

const fn map_heif_transfer(t: TransferCharacteristics) -> u8 {
    match t {
        TransferCharacteristics::ITU_R_BT_709_5 => 1,
        TransferCharacteristics::ITU_R_BT_470_6_System_M => 4,
        TransferCharacteristics::ITU_R_BT_470_6_System_B_G => 5,
        TransferCharacteristics::ITU_R_BT_601_6 => 6,
        TransferCharacteristics::SMPTE_240M => 7,
        TransferCharacteristics::Linear => 8,
        TransferCharacteristics::Logarithmic100 => 9,
        TransferCharacteristics::Logarithmic100Sqrt10 => 10,
        TransferCharacteristics::IEC_61966_2_4 => 11,
        TransferCharacteristics::ITU_R_BT_1361 => 12,
        TransferCharacteristics::ITU_R_BT_2020_2_10bit => 14,
        TransferCharacteristics::ITU_R_BT_2020_2_12bit => 15,
        TransferCharacteristics::ITU_R_BT_2100_0_PQ => 16,
        TransferCharacteristics::SMPTE_ST_428_1 => 17,
        TransferCharacteristics::ITU_R_BT_2100_0_HLG => 18,
        _ => 13,
    }
}

#[inline]
fn read_ne_u16(bytes: &[u8], offset: usize) -> u16 {
    u16::from_ne_bytes([bytes[offset], bytes[offset + 1]])
}

#[inline]
fn scale_bpc_to_u16(raw: u16, bit_depth: u8) -> u16 {
    if bit_depth >= 16 {
        return raw;
    }
    let max_val = (1_u32 << bit_depth) - 1;
    let clamped = u32::from(raw).min(max_val);
    let numer = clamped * 65_535 + max_val / 2;
    u16::try_from(numer / max_val).unwrap_or(u16::MAX)
}

fn heif_err(error: libheif_rs::HeifError) -> DecodeError {
    DecodeError::Decoder(Box::new(error))
}

fn heif_msg(message: &str) -> DecodeError {
    DecodeError::Decoder(Box::new(io::Error::new(
        io::ErrorKind::InvalidData,
        message,
    )))
}
