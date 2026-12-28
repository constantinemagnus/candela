//! Opt-in HEIC / HEIF decoder backend powered by `libheif-rs`, including
//! 8/10/12-bit SDR/PQ/HLG images and ISO and Apple HDR gain maps
//! (`urn:com:apple:photo:2020:aux:hdrgainmap`).

use std::io;
use std::sync::OnceLock;

use libheif_rs::{
    AuxiliaryImagesFilter, Chroma, ColorPrimaries, ColorProfileNCLX, ColorSpace, DecodingOptions,
    HeifContext, Image, ImageHandle, LibHeif, RgbChroma, SecurityLimits, TransferCharacteristics,
};

use super::avif::{container_hdr_target, gain_pixels, resolve_primary_and_tmap, tmap_metadata};
use super::gain_map::{
    GainMapCandidate, GainMapEquation, GainMapMetadata, GainMapPixels, parse_apple_hdr_headroom,
};
use super::isobmff::{ALPHA_AUX_URN, AvifContainer, strip_isobmff_exif_header};
use super::pipeline::{
    AlphaMode, ColorSpec, DecodeTarget, Orientation, PixelData, RawImage, allocate_vec,
    remaining_bytes, stored_channels, validate_ceiling,
};
use super::yuv::{
    AlphaPlane, PlaneRef, YuvFrame, YuvLayout, YuvMatrix, validate_plane_bounds, yuv_to_pixel_data,
};
use crate::decode::{DecodeError, DecodeLimits, GainMapSkipReason};
use crate::metadata::{MAX_METADATA_BYTES, parse_exif, parse_xmp};
use crate::units::{u64_from_usize, usize_from_u32};

const APPLE_HDR_GAIN_MAP_URN: &str = "urn:com:apple:photo:2020:aux:hdrgainmap";
const HEVC_ALPHA_AUX_URN: &str = "urn:mpeg:hevc:2015:auxid:1";
const MAX_METADATA_BLOCKS: usize = 1_024;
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
    let max_pixels = u64_from_usize(limits.memory_ceiling_bytes) / 4;
    let ctx = open_heif_context(
        bytes,
        limits.memory_ceiling_bytes,
        Some(max_pixels),
        rayon::current_num_threads().clamp(DEFAULT_TILE_THREADS, MAX_TILE_THREADS),
    )
    .map_err(heif_err)?;
    let container = match AvifContainer::parse(bytes, limits) {
        Ok(container) => Some(container),
        // The limits hold for this parser as well (`heic_reports_a_container_above_the_limit`).
        Err(
            error @ (DecodeError::DecoderMemoryLimit { .. }
            | DecodeError::OutputMemoryLimit { .. }
            | DecodeError::ScratchAllocation { .. }
            | DecodeError::SizeOverflow),
        ) => return Err(error),
        // `libheif` has already accepted the file, which then opens without what only the
        // container tells.
        Err(error) => {
            tracing::debug!(%error, "failed to parse the HEIF container");
            None
        }
    };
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
    let image = decode_native(lib_heif, &handle, codec_threads)?;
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

    let meta_budget = limits.memory_ceiling_bytes.min(MAX_METADATA_BYTES);
    let nclx = image
        .color_profile_nclx()
        .or_else(|| handle.color_profile_nclx());
    // INVARIANT: the planes and the profiles of `container` are in memory beside the copy
    // of the profile and the pixels (`heic_images_count_every_copy_of_a_profile`).
    let container_icc_bytes = container.as_ref().map_or(0, AvifContainer::icc_bytes);
    let live_bytes = plane_bytes
        .saturating_add(u64_from_usize(container_icc_bytes))
        .saturating_add(actual_extra_bytes);
    let raw_icc = read_bounded_icc(
        container.as_ref(),
        id,
        &handle,
        &image,
        meta_budget,
        |icc_len| validate_ceiling(live_bytes.saturating_add(u64_from_usize(icc_len)), limits),
    )?;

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

    // Without the alpha that an even number of channels ends with.
    let color_channels = if pixels.channels() <= 2 { 1 } else { 3 };
    let (color, transfer_code) =
        resolve_heif_color(raw_icc.map(|p| p.data), nclx.as_ref(), color_channels)?;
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
    let mut remaining_meta = meta_budget;
    let (primary_exif_tiff, primary_xmp_raw) =
        extract_metadata_blocks(&handle, &mut remaining_meta);
    let exif = primary_exif_tiff.as_deref().map(|tiff| parse_exif(tiff, 0));
    let xmp = primary_xmp_raw.as_deref().map(parse_xmp);

    let mut orientation = Orientation::Identity;
    let gain_map = if let (Some(c), Some(items)) = (&container, primary)
        && let Some((tmap, aux)) = items.tmap
    {
        if items.display_id == tmap {
            orientation = c.item_orientation(tmap);
        }
        // `image` and the profiles are still in memory, and so is the raw metadata.
        let live_bytes = [
            plane_bytes,
            u64_from_usize(pixels.byte_len()),
            u64_from_usize(c.icc_bytes()),
            u64_from_usize(color.icc_bytes()),
            u64_from_usize(primary_exif_tiff.as_ref().map_or(0, Vec::len)),
            u64_from_usize(primary_xmp_raw.as_ref().map_or(0, Vec::len)),
        ];
        let max_alt_icc_bytes = remaining_meta.min(remaining_bytes(limits, live_bytes));
        Some(match tmap_metadata(c, tmap, max_alt_icc_bytes) {
            Ok(metadata) => GainMapCandidate::Deferred {
                metadata,
                decode: Box::new(move |budget, limits| {
                    decode_iso_gain_map(bytes, aux, budget.min(limits.memory_ceiling_bytes))
                }),
            },
            Err(reason) => GainMapCandidate::Skipped(reason),
        })
    } else {
        extract_apple_gain_map(
            bytes,
            &handle,
            primary_xmp_raw.as_deref(),
            primary_exif_tiff.as_deref(),
            remaining_meta,
            limits,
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
) -> Result<Image, DecodeError> {
    let mut options =
        DecodingOptions::new().ok_or_else(|| heif_msg("HEIC options allocation failed"))?;
    options.set_num_codec_threads(codec_threads);
    options.set_output_image_nclx_profile_passthrough(true);
    lib.decode(handle, ColorSpace::Undefined, Some(options))
        .map_err(heif_err)
}

fn decode_iso_gain_map(
    bytes: &[u8],
    id: u32,
    budget: usize,
) -> Result<GainMapPixels, GainMapSkipReason> {
    let lib = lib_heif();
    let max_pixels = u64_from_usize(budget);
    let ctx = open_heif_context(bytes, budget, Some(max_pixels), DEFAULT_TILE_THREADS)
        .map_err(|_| GainMapSkipReason::Malformed)?;
    let handle = ctx
        .image_handle(id)
        .map_err(|_| GainMapSkipReason::Malformed)?;
    let check_size = |w, h, bpp: usize| {
        let needed = usize_from_u32(w)
            .checked_mul(usize_from_u32(h))
            .and_then(|pixels| pixels.checked_mul(bpp));
        if needed.is_none_or(|size| size > budget) {
            return Err(GainMapSkipReason::TooLarge);
        }
        Ok(())
    };
    check_size(handle.width(), handle.height(), 6)?;
    check_ispe_budget(handle.ispe_width(), handle.ispe_height(), 6, budget)?;
    let image = decode_native(lib, &handle, CODEC_DEFAULT_THREADS)
        .map_err(|_| GainMapSkipReason::Malformed)?;
    let (plane_w, plane_h, channels, max_bpc) =
        decoded_output_spec(&image).map_err(|_| GainMapSkipReason::Malformed)?;
    let bps = if max_bpc > 8 { 2_usize } else { 1_usize };
    check_size(plane_w, plane_h, channels.saturating_mul(bps))?;
    check_size(image.width(), image.height(), channels.saturating_mul(bps))?;
    let nclx = image
        .color_profile_nclx()
        .or_else(|| handle.color_profile_nclx());
    let (pixels, _) = extract_heif_pixels(&image, nclx.as_ref()).map_err(|err| match err {
        DecodeError::UnsupportedColorProfile(_) => GainMapSkipReason::Unsupported,
        _ => GainMapSkipReason::Malformed,
    })?;
    // ISO tmap combines transformed items. libheif already applied each
    // item's irot/imir, so the gain map is in the same space as the base.
    gain_pixels(image.width(), image.height(), pixels)
}

fn extract_apple_gain_map<'a>(
    file_bytes: &'a [u8],
    primary_handle: &ImageHandle,
    primary_xmp: Option<&[u8]>,
    primary_exif_tiff: Option<&[u8]>,
    mut remaining_meta: usize,
    limits: DecodeLimits,
) -> Option<GainMapCandidate<'a>> {
    let aux_handles =
        primary_handle.auxiliary_images(AuxiliaryImagesFilter::OMIT_ALPHA.omit_depth());
    let gm_handle = aux_handles.into_iter().find(|h| {
        h.auxiliary_type()
            .is_ok_and(|urn| urn == APPLE_HDR_GAIN_MAP_URN)
    })?;

    let (_, aux_xmp) = extract_metadata_blocks(&gm_handle, &mut remaining_meta);
    let Some(headroom) =
        parse_apple_hdr_headroom(aux_xmp.as_deref(), primary_xmp, primary_exif_tiff)
    else {
        return Some(GainMapCandidate::Skipped(GainMapSkipReason::Malformed));
    };

    // Verify whether `libheif` already rotated the auxiliary gain map to match
    // the decoded primary, or whether the primary and aux have differing
    // container `irot`/`imir` transforms.
    let align_orientation = compute_aux_alignment(file_bytes, primary_handle, &gm_handle, limits);

    let metadata = GainMapMetadata {
        use_base_color_space: true,
        equation: GainMapEquation::AppleLinear { headroom },
        alternate_color: None,
    };

    let decode = Box::new(move |budget: usize, _limits: DecodeLimits| {
        decode_apple_gain_map_pixels(file_bytes, align_orientation, budget)
    });
    Some(GainMapCandidate::Deferred { metadata, decode })
}

fn compute_aux_alignment(
    file_bytes: &[u8],
    primary: &ImageHandle,
    aux: &ImageHandle,
    limits: DecodeLimits,
) -> Orientation {
    let Ok(container) = AvifContainer::parse(file_bytes, limits) else {
        return Orientation::Identity;
    };
    let primary_orient = container.item_orientation(primary.item_id());
    let aux_orient = container.item_orientation(aux.item_id());
    // `libheif` already applied `aux_orient` to aux and `primary_orient` to primary;
    // undo `aux_orient` and apply `primary_orient` to align them.
    aux_orient.inverse().then(primary_orient)
}

fn decode_apple_gain_map_pixels(
    file_bytes: &[u8],
    align_orientation: Orientation,
    budget: usize,
) -> Result<GainMapPixels, GainMapSkipReason> {
    let lib_heif = lib_heif();
    let max_pixels = u64_from_usize(budget);
    let ctx = open_heif_context(file_bytes, budget, Some(max_pixels), DEFAULT_TILE_THREADS)
        .map_err(|_| GainMapSkipReason::Malformed)?;
    let primary = ctx
        .primary_image_handle()
        .map_err(|_| GainMapSkipReason::Malformed)?;
    let aux_handle = primary
        .auxiliary_images(AuxiliaryImagesFilter::OMIT_ALPHA.omit_depth())
        .into_iter()
        .find(|h| {
            h.auxiliary_type()
                .is_ok_and(|urn| urn == APPLE_HDR_GAIN_MAP_URN)
        })
        .ok_or(GainMapSkipReason::Malformed)?;

    let w = aux_handle.width();
    let h = aux_handle.height();
    let est_bytes = usize_from_u32(w)
        .checked_mul(usize_from_u32(h))
        .and_then(|p| p.checked_mul(size_of::<u16>()))
        .ok_or(GainMapSkipReason::TooLarge)?;
    if est_bytes > budget {
        return Err(GainMapSkipReason::TooLarge);
    }
    check_ispe_budget(
        aux_handle.ispe_width(),
        aux_handle.ispe_height(),
        size_of::<u16>(),
        budget,
    )?;

    let image = lib_heif
        .decode(&aux_handle, ColorSpace::Monochrome, None)
        .or_else(|_| lib_heif.decode(&aux_handle, ColorSpace::Undefined, None))
        .map_err(|_| GainMapSkipReason::Malformed)?;
    let planes = image.planes();
    let y_plane = planes.y.or(planes.r).ok_or(GainMapSkipReason::Malformed)?;
    let gw = y_plane.width;
    let gh = y_plane.height;
    let bpc = y_plane.bits_per_pixel.max(8);
    let bps = if bpc > 8 { 2_usize } else { 1_usize };
    validate_plane_bounds(gw, gh, y_plane.stride, bps, y_plane.data.len(), "HEIC")
        .map_err(|_| GainMapSkipReason::Malformed)?;
    let count = usize_from_u32(gw)
        .checked_mul(usize_from_u32(gh))
        .ok_or(GainMapSkipReason::TooLarge)?;
    if count.saturating_mul(size_of::<u16>()) > budget {
        return Err(GainMapSkipReason::TooLarge);
    }

    let pixels = if bpc > 8 {
        let mut raw_u16 = Vec::new();
        raw_u16
            .try_reserve(count)
            .map_err(|_| GainMapSkipReason::OutOfMemory)?;
        for row in 0..usize_from_u32(gh) {
            let start = row * y_plane.stride;
            for col in 0..usize_from_u32(gw) {
                let off = start + col * 2;
                let sample = u16::from_ne_bytes([y_plane.data[off], y_plane.data[off + 1]]);
                raw_u16.push(sample);
            }
        }
        GainMapPixels::from_u16_bit_depth(gw, gh, 1, &raw_u16, bpc)?
    } else {
        let mut raw_u8 = Vec::new();
        raw_u8
            .try_reserve(count)
            .map_err(|_| GainMapSkipReason::OutOfMemory)?;
        for row in 0..usize_from_u32(gh) {
            let start = row * y_plane.stride;
            let row_slice = y_plane
                .data
                .get(start..start + usize_from_u32(gw))
                .ok_or(GainMapSkipReason::Malformed)?;
            raw_u8.extend_from_slice(row_slice);
        }
        GainMapPixels::from_u8(gw, gh, 1, &raw_u8)?
    };
    pixels.apply_orientation(align_orientation)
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

fn check_ispe_budget(
    ispe_width: i32,
    ispe_height: i32,
    bytes_per_px: usize,
    budget: usize,
) -> Result<(), GainMapSkipReason> {
    if ispe_width <= 0 || ispe_height <= 0 {
        return Ok(());
    }
    let iw = u32::try_from(ispe_width).map_err(|_| GainMapSkipReason::TooLarge)?;
    let ih = u32::try_from(ispe_height).map_err(|_| GainMapSkipReason::TooLarge)?;
    let needed = usize_from_u32(iw)
        .checked_mul(usize_from_u32(ih))
        .and_then(|p| p.checked_mul(bytes_per_px));
    if needed.is_none_or(|size| size > budget) {
        return Err(GainMapSkipReason::TooLarge);
    }
    Ok(())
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

/// `check_copy` gets the size of the profile before it is copied, if the container
/// tells it, and what the copy has in any case.
fn read_bounded_icc(
    container: Option<&AvifContainer<'_>>,
    item_id: u32,
    handle: &ImageHandle,
    image: &Image,
    meta_budget: usize,
    check_copy: impl Fn(usize) -> Result<(), DecodeError>,
) -> Result<Option<libheif_rs::ColorProfileRaw>, DecodeError> {
    if let Some(icc) = container.and_then(|c| c.item_color_boxes(item_id).1) {
        if icc.len() > meta_budget {
            return Ok(None);
        }
        check_copy(icc.len())?;
    }
    let profile = handle
        .color_profile_raw()
        .or_else(|| image.color_profile_raw())
        .filter(|profile| profile.data.len() <= meta_budget);
    if let Some(profile) = &profile {
        check_copy(profile.data.len())?;
    }
    Ok(profile)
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

fn extract_metadata_blocks(
    handle: &ImageHandle,
    remaining_budget: &mut usize,
) -> (Option<Vec<u8>>, Option<Vec<u8>>) {
    let mut exif_tiff = None;
    for meta_id in list_metadata_ids(handle, *b"Exif") {
        let size = handle.metadata_size(meta_id);
        if size == 0 || size > *remaining_budget {
            continue;
        }
        let Ok(mut raw) = handle.metadata(meta_id) else {
            continue;
        };
        *remaining_budget = remaining_budget.saturating_sub(raw.len());
        let Some(tiff_offset) =
            strip_isobmff_exif_header(&raw).map(|tiff| raw.len().saturating_sub(tiff.len()))
        else {
            continue;
        };
        raw.drain(..tiff_offset);
        exif_tiff = Some(raw);
        break;
    }

    let mut xmp = None;
    for meta_id in list_metadata_ids(handle, *b"mime") {
        if !handle
            .metadata_content_type(meta_id)
            .is_some_and(|ct| ct.eq_ignore_ascii_case("application/rdf+xml"))
        {
            continue;
        }
        let size = handle.metadata_size(meta_id);
        if size == 0 || size > *remaining_budget {
            continue;
        }
        let Ok(raw) = handle.metadata(meta_id) else {
            continue;
        };
        *remaining_budget = remaining_budget.saturating_sub(raw.len());
        xmp = Some(raw);
        break;
    }

    (exif_tiff, xmp)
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
