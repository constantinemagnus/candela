//! Opt-in HEIC / HEIF decoder backend powered by `libheif-rs`, including
//! 8/10/12-bit SDR/PQ/HLG images and ISO and Apple HDR gain maps
//! (`urn:com:apple:photo:2020:aux:hdrgainmap`).

use std::io;

use libheif_rs::{
    AuxiliaryImagesFilter, Chroma, ColorPrimaries, ColorProfileNCLX, ColorSpace, DecodingOptions,
    HeifContext, Image, ImageHandle, LibHeif, RgbChroma, TransferCharacteristics,
};

use super::avif::{container_hdr_target, gain_pixels, resolve_primary_and_tmap, tmap_metadata};
use super::gain_map::{
    GainMapCandidate, GainMapEquation, GainMapMetadata, GainMapPixels, parse_apple_hdr_headroom,
};
use super::isobmff::{AvifContainer, strip_isobmff_exif_header};
use super::pipeline::{
    AlphaMode, ColorSpec, Orientation, PixelData, RawImage, allocate_vec, validate_image_memory,
};
use super::yuv::{AlphaPlane, PlaneRef, YuvFrame, YuvLayout, YuvMatrix, yuv_to_pixel_data};
use crate::color::SourceIntensityTarget;
use crate::decode::{DecodeError, DecodeLimits, GainMapSkipReason};
use crate::metadata::{parse_exif, parse_xmp};
use crate::units::usize_from_u32;

const APPLE_HDR_GAIN_MAP_URN: &str = "urn:com:apple:photo:2020:aux:hdrgainmap";

pub(super) fn decode(
    bytes: &[u8],
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
) -> Result<RawImage<'_>, DecodeError> {
    let lib_heif = LibHeif::new();
    let ctx = HeifContext::read_from_bytes(bytes).map_err(heif_err)?;
    let container = AvifContainer::parse(bytes, limits).ok();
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
    let extra_bytes = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|p| p.checked_mul(est_bytes_per_px))
        .ok_or(DecodeError::SizeOverflow)?;
    validate_image_memory(width, height, extra_bytes, limits, maximum_retained_bytes)?;

    // Decode in `ColorSpace::Undefined` so `libheif` keeps native YCbCr/RGB/Monochrome
    // planes without silently converting PQ/HLG HDR inputs to sRGB.
    // `libheif` applies `irot`/`imir`/`clap` by default (`ignore_transformations == false`).
    let image = decode_native(&lib_heif, &handle)?;
    let dec_w = image.width();
    let dec_h = image.height();
    validate_image_memory(dec_w, dec_h, extra_bytes, limits, maximum_retained_bytes)?;

    let nclx = image
        .color_profile_nclx()
        .or_else(|| handle.color_profile_nclx());
    let raw_icc = handle
        .color_profile_raw()
        .or_else(|| image.color_profile_raw());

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

    let (color, transfer_code) = resolve_heif_color(raw_icc.map(|p| p.data), nclx.as_ref())?;
    let intensity_target = transfer_code.map_or(SourceIntensityTarget::REFERENCE_WHITE, |code| {
        container_hdr_target(
            code,
            container.as_ref().and_then(|c| c.item_mdcv(id)),
            container.as_ref().and_then(|c| c.item_clli(id)),
        )
    });

    // Extract EXIF and XMP metadata blocks for display metadata and Apple HDR
    // headroom fallback. Do NOT re-apply EXIF orientation because `libheif`
    // already applied container `irot`/`imir`/`clap`.
    let (primary_exif_tiff, primary_xmp_raw) = extract_metadata_blocks(&handle);
    let exif = primary_exif_tiff.as_deref().map(|tiff| parse_exif(tiff, 0));
    let xmp = primary_xmp_raw.as_deref().map(parse_xmp);

    let mut orientation = Orientation::Identity;
    let gain_map = if let (Some(c), Some(items)) = (&container, primary)
        && let Some((tmap, aux)) = items.tmap
    {
        if items.display_id == tmap {
            orientation = c.item_orientation(tmap);
        }
        Some(match tmap_metadata(c, tmap) {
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
            limits,
        )
    };

    Ok(RawImage {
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

fn decode_native(lib: &LibHeif, handle: &ImageHandle) -> Result<Image, DecodeError> {
    let mut options =
        DecodingOptions::new().ok_or_else(|| heif_msg("HEIC options allocation failed"))?;
    options.set_output_image_nclx_profile_passthrough(true);
    lib.decode(handle, ColorSpace::Undefined, Some(options))
        .map_err(heif_err)
}

fn decode_iso_gain_map(
    bytes: &[u8],
    id: u32,
    budget: usize,
) -> Result<GainMapPixels, GainMapSkipReason> {
    let lib = LibHeif::new();
    let ctx = HeifContext::read_from_bytes(bytes).map_err(|_| GainMapSkipReason::Malformed)?;
    let handle = ctx
        .image_handle(id)
        .map_err(|_| GainMapSkipReason::Malformed)?;
    let check_size = |w, h| {
        let bytes = usize_from_u32(w)
            .checked_mul(usize_from_u32(h))
            .and_then(|pixels| pixels.checked_mul(6));
        if bytes.is_none_or(|size| size > budget) {
            return Err(GainMapSkipReason::TooLarge);
        }
        Ok(())
    };
    check_size(handle.width(), handle.height())?;
    let image = decode_native(&lib, &handle).map_err(|_| GainMapSkipReason::Malformed)?;
    check_size(image.width(), image.height())?;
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
    limits: DecodeLimits,
) -> Option<GainMapCandidate<'a>> {
    let aux_handles = primary_handle.auxiliary_images(AuxiliaryImagesFilter::OMIT_ALPHA.omit_depth());
    let gm_handle = aux_handles.into_iter().find(|h| {
        h.auxiliary_type()
            .is_ok_and(|urn| urn == APPLE_HDR_GAIN_MAP_URN)
    })?;

    let (_, aux_xmp) = extract_metadata_blocks(&gm_handle);
    let Some(headroom) = parse_apple_hdr_headroom(aux_xmp.as_deref(), primary_xmp, primary_exif_tiff)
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
    let lib_heif = LibHeif::new();
    let ctx = HeifContext::read_from_bytes(file_bytes).map_err(|_| GainMapSkipReason::Malformed)?;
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

    let image = lib_heif
        .decode(&aux_handle, ColorSpace::Monochrome, None)
        .or_else(|_| lib_heif.decode(&aux_handle, ColorSpace::Undefined, None))
        .map_err(|_| GainMapSkipReason::Malformed)?;
    let planes = image.planes();
    let y_plane = planes
        .y
        .or(planes.r)
        .ok_or(GainMapSkipReason::Malformed)?;
    let gw = y_plane.width;
    let gh = y_plane.height;
    let bpc = y_plane.bits_per_pixel.max(8);
    let bps = if bpc > 8 { 2_usize } else { 1_usize };
    validate_plane_bounds(gw, gh, y_plane.stride, bps, y_plane.data.len())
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
        ColorSpace::YCbCr(chroma) => extract_heif_ycbcr(&planes, chroma, nclx, alpha_plane, has_alpha),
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
    let y = planes.y.as_ref().ok_or_else(|| heif_msg("HEIC YCbCr missing Y plane"))?;
    let cb = planes.cb.as_ref().ok_or_else(|| heif_msg("HEIC YCbCr missing Cb plane"))?;
    let cr = planes.cr.as_ref().ok_or_else(|| heif_msg("HEIC YCbCr missing Cr plane"))?;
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

pub(super) fn validate_plane_bounds(
    width: u32,
    height: u32,
    stride: usize,
    bytes_per_pixel: usize,
    data_len: usize,
) -> Result<(), DecodeError> {
    if width == 0 || height == 0 {
        return Err(DecodeError::InvalidDimensions { width, height });
    }
    let row_bytes = usize_from_u32(width)
        .checked_mul(bytes_per_pixel)
        .ok_or(DecodeError::SizeOverflow)?;
    if stride < row_bytes {
        return Err(heif_msg("HEIC plane stride smaller than row width"));
    }
    let required = usize_from_u32(height - 1)
        .checked_mul(stride)
        .and_then(|offset| offset.checked_add(row_bytes))
        .ok_or(DecodeError::SizeOverflow)?;
    if data_len < required {
        return Err(heif_msg("HEIC plane buffer truncated"));
    }
    Ok(())
}

fn extract_heif_planar_rgb(
    planes: &libheif_rs::Planes<&[u8]>,
    has_alpha: bool,
) -> Result<(PixelData, bool), DecodeError> {
    let red = planes.r.as_ref().ok_or_else(|| heif_msg("HEIC planar RGB missing R plane"))?;
    let green = planes.g.as_ref().ok_or_else(|| heif_msg("HEIC planar RGB missing G plane"))?;
    let blue = planes.b.as_ref().ok_or_else(|| heif_msg("HEIC planar RGB missing B plane"))?;
    if green.width != red.width
        || green.height != red.height
        || blue.width != red.width
        || blue.height != red.height
    {
        return Err(heif_msg("HEIC planar RGB channel dimensions do not match"));
    }
    let r_bpc = red.bits_per_pixel.max(8);
    let g_bpc = green.bits_per_pixel.max(8);
    let b_bpc = blue.bits_per_pixel.max(8);
    validate_plane_bounds(
        red.width,
        red.height,
        red.stride,
        if r_bpc > 8 { 2 } else { 1 },
        red.data.len(),
    )?;
    validate_plane_bounds(
        green.width,
        green.height,
        green.stride,
        if g_bpc > 8 { 2 } else { 1 },
        green.data.len(),
    )?;
    validate_plane_bounds(
        blue.width,
        blue.height,
        blue.stride,
        if b_bpc > 8 { 2 } else { 1 },
        blue.data.len(),
    )?;
    let mut output_u16 = r_bpc > 8 || g_bpc > 8 || b_bpc > 8;
    if let Some(alpha) = &planes.a {
        if alpha.width != red.width || alpha.height != red.height {
            return Err(heif_msg("HEIC planar alpha dimensions do not match RGB"));
        }
        let a_bpc = alpha.bits_per_pixel.max(8);
        validate_plane_bounds(
            alpha.width,
            alpha.height,
            alpha.stride,
            if a_bpc > 8 { 2 } else { 1 },
            alpha.data.len(),
        )?;
        output_u16 |= a_bpc > 8;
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
        Ok((PixelData::U16 { samples: out, channels }, has_alpha))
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
        Ok((PixelData::U8 { samples: out, channels }, has_alpha))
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
        Ok((PixelData::U16 { samples: out, channels }, channels == 4))
    } else {
        let mut out = allocate_vec::<u8>(count, false)?;
        let row_bytes = width * channels;
        for row in 0..height {
            let src_start = row * inter.stride;
            let dst_start = row * row_bytes;
            out[dst_start..dst_start + row_bytes]
                .copy_from_slice(&inter.data[src_start..src_start + row_bytes]);
        }
        Ok((PixelData::U8 { samples: out, channels }, channels == 4))
    }
}

fn resolve_heif_color(
    icc: Option<Vec<u8>>,
    nclx: Option<&ColorProfileNCLX>,
) -> Result<(ColorSpec, Option<u8>), DecodeError> {
    if let Some(icc_bytes) = icc
        && !icc_bytes.is_empty()
    {
        return Ok((ColorSpec::Icc(icc_bytes), None));
    }
    if let Some(nclx) = nclx {
        let primaries = map_heif_primaries(nclx.color_primaries());
        let transfer = map_heif_transfer(nclx.transfer_characteristics());
        let spec = ColorSpec::from_cicp(primaries, transfer, 0, true)?;
        return Ok((spec, Some(transfer)));
    }
    Ok((ColorSpec::srgb(), None))
}

fn extract_metadata_blocks(handle: &ImageHandle) -> (Option<Vec<u8>>, Option<Vec<u8>>) {
    let mut exif_tiff = None;
    let mut xmp = None;
    for block in handle.all_metadata() {
        if block.item_type.0 == *b"Exif" && exif_tiff.is_none() {
            if let Some(tiff) = strip_isobmff_exif_header(&block.raw_data) {
                exif_tiff = Some(tiff.to_vec());
            }
        } else if block.item_type.0 == *b"mime"
            && block.content_type.eq_ignore_ascii_case("application/rdf+xml")
            && xmp.is_none()
        {
            xmp = Some(block.raw_data);
        }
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
    DecodeError::Decoder(Box::new(io::Error::new(io::ErrorKind::InvalidData, message)))
}
