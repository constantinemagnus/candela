//! AVIF decoder backend powered by `isobmff` + `rav1d`.
//!
//! Supports 8/10/12-bit SDR, PQ, and HLG images, 4:0:0/4:2:0/4:2:2/4:4:4
//! chroma subsampling, limited & full YUV range, `grid` tiled images with
//! `ispe` cropping, `irot`/`imir` transforms in `ipma` order (ignoring EXIF
//! orientation per MIAF), `auxl`+`prem` alpha, ICC, `clli`/`mdcv`, EXIF/XMP,
//! and ISO 21496-1 `tmap` HDR gain maps.

use std::io;
use std::sync::Mutex;

use rav1d::pixel::{ColorPrimaries, TransferCharacteristic, YUVRange};
use rav1d::{Decoder, Picture, PixelLayout, PlanarImageComponent, Rav1dError, Settings};
use rayon::iter::{IndexedParallelIterator, ParallelIterator};
use rayon::slice::ParallelSlice;

use super::gain_map::{
    AlternateColor, GainMapCandidate, GainMapMetadata, GainMapPixels, parse_tmap_payload,
};
use super::isobmff::{
    AvifContainer, AvisSequence, CleanAperture, ContentLightLevel, Crop, MasteringDisplay,
    NclxColor, has_moov_box, strip_isobmff_exif_header,
};
use super::pipeline::{
    AlphaMode, CHUNK_PIXELS, ColorSpec, Orientation, PixelData, Primaries, RawImage, allocate_vec,
    checked_pixel_count, resolve_hdr_intensity_target, stored_channels, validate_image_memory,
};
use super::yuv::{
    AlphaPlane, PlaneRef, YuvFrame, YuvLayout, YuvMatrix, yuv_region, yuv_to_pixel_data,
};
use crate::color::SourceIntensityTarget;
use crate::decode::{DecodeError, DecodeLimits, GainMapSkipReason};
use crate::metadata::{parse_exif, parse_xmp};
use crate::units::{u64_from_usize, usize_from_u32};

pub(super) struct PrimaryAvifItems {
    pub(super) color_id: u32,
    pub(super) display_id: u32,
    pub(super) tmap: Option<(u32, u32)>,
}

pub(super) fn decode(
    bytes: &[u8],
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
) -> Result<RawImage<'_>, DecodeError> {
    match AvifContainer::parse(bytes, limits) {
        Ok(container) => decode_still_container(&container, bytes, limits, maximum_retained_bytes),
        Err(still_err) => {
            if has_moov_box(bytes)
                && let Some(mut sequence) = AvisSequence::parse(bytes, limits)?
            {
                return decode_avis_first_frame(
                    bytes,
                    &mut sequence,
                    limits,
                    maximum_retained_bytes,
                );
            }
            Err(still_err)
        }
    }
}

#[expect(clippy::too_many_lines)] // Top-level orchestration of color, alpha, and gain-map item decode.
fn decode_still_container<'a>(
    container: &AvifContainer<'a>,
    bytes: &'a [u8],
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
) -> Result<RawImage<'a>, DecodeError> {
    let primary = resolve_primary_and_tmap(container)?;
    // Preserve MIAF derivation semantics: input item `color_id`'s transforms
    // apply before `tmap` reconstruction, and `tmap`'s own transforms apply
    // after reconstruction. Since `pipeline.rs` keeps `raw.pixels` unoriented
    // and applies `raw.orientation` once, compose `base_orient.then(tmap_orient)`
    // and align the gain map into `color_id`'s unoriented space.
    let base_orient = container.item_orientation(primary.color_id);
    let tmap_orient = if primary.display_id == primary.color_id {
        Orientation::Identity
    } else {
        container.item_orientation(primary.display_id)
    };
    let orientation = base_orient.then(tmap_orient);
    let alpha_link = container.find_alpha_item(primary.color_id);

    precheck_declared_memory(
        container,
        primary.color_id,
        orientation,
        alpha_link.is_some(),
        limits,
        maximum_retained_bytes,
    )?;

    let color_planes = decode_image_item(container, primary.color_id, limits)?;
    let width = color_planes.width;
    let height = color_planes.height;
    let crop = Crop::resolve(width, height, container.item_clap(primary.color_id));
    // The store keeps only the clean aperture, while the decoded planes count
    // in full through `output_bytes`.
    let (out_w, out_h) = orientation.oriented_dimensions(crop.width, crop.height);
    let output_bytes = estimated_output_bytes(
        width,
        height,
        color_planes.bit_depth,
        color_planes.layout,
        alpha_link.is_some(),
    )?;
    // An alpha item always makes the image non-opaque, see `decode_optional_alpha`.
    validate_image_memory(
        out_w,
        out_h,
        stored_channels(alpha_link.is_some()),
        output_bytes,
        limits,
        maximum_retained_bytes,
    )?;

    let (alpha_planes, alpha_mode, alpha_full_range) =
        decode_optional_alpha(container, alpha_link, width, height, limits)?;

    let (container_nclx, container_icc) = container.item_color_boxes(primary.color_id);
    let resolved_cicp = resolve_cicp(container_nclx, color_planes.bitstream_cicp);
    let (color, intensity_target) = resolve_color_and_target(
        container.item_clli(primary.color_id),
        container.item_mdcv(primary.color_id),
        container_icc,
        resolved_cicp,
        color_planes.clli,
        color_planes.mdcv,
    )?;

    let pixels = if alpha_planes.is_none()
        && primary.tmap.is_none()
        && container_icc.is_none()
        && orientation == Orientation::Identity
        && color_planes.can_keep_planar(crop, resolved_cicp, output_bytes)
    {
        match color_planes.try_into_planar_rgb16() {
            Ok(planar) => PixelData::PlanarRgb16(planar),
            Err(color_planes) => color_planes.region_pixels(
                crop,
                resolved_cicp,
                alpha_planes.as_ref(),
                alpha_full_range,
                alpha_link.and_then(|(id, _)| container.item_clap(id)),
            )?,
        }
    } else {
        color_planes.region_pixels(
            crop,
            resolved_cicp,
            alpha_planes.as_ref(),
            alpha_full_range,
            alpha_link.and_then(|(id, _)| container.item_clap(id)),
        )?
    };
    let (width, height) = (crop.width, crop.height);

    // MIAF/AVIF uses `irot`/`imir` exclusively; parse EXIF only for display metadata.
    let (exif_id, xmp_id) = container.find_metadata_items(primary.color_id);
    let exif = exif_id
        .and_then(|id| {
            container
                .read_item_bytes(id, limits.memory_ceiling_bytes)
                .ok()
        })
        .and_then(|raw| strip_isobmff_exif_header(&raw).map(|tiff| parse_exif(tiff, 0)));
    let xmp = xmp_id
        .and_then(|id| {
            container
                .read_item_bytes(id, limits.memory_ceiling_bytes)
                .ok()
        })
        .map(|raw| parse_xmp(&raw));

    let gain_map = primary.tmap.map(|(tmap_id, gain_map_item_id)| {
        build_tmap_candidate(container, bytes, tmap_id, gain_map_item_id, base_orient)
    });

    Ok(RawImage {
        svg: None,
        width,
        height,
        pixels,
        alpha: alpha_mode,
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

fn decode_avis_first_frame<'a>(
    bytes: &'a [u8],
    sequence: &mut AvisSequence,
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
) -> Result<RawImage<'a>, DecodeError> {
    let color_track = &sequence.color_track;
    let orientation = color_track.orientation;
    let has_alpha = sequence.alpha_track.is_some();

    if color_track.width > 0 && color_track.height > 0 {
        let crop = Crop::resolve(color_track.width, color_track.height, color_track.clap);
        let (out_w, out_h) = orientation.oriented_dimensions(crop.width, crop.height);
        let est_channels: u64 = if has_alpha { 8 } else { 6 };
        let extra = u64::from(color_track.width)
            .checked_mul(u64::from(color_track.height))
            .and_then(|p| p.checked_mul(est_channels))
            .ok_or(DecodeError::SizeOverflow)?;
        // Before decoding, an alpha track is assumed to yield alpha planes.
        validate_image_memory(
            out_w,
            out_h,
            stored_channels(has_alpha),
            extra,
            limits,
            maximum_retained_bytes,
        )?;
    }

    let (color_planes, alpha_planes) =
        super::animation::decode_avis_first_frame_planes(bytes, sequence, limits)?;
    let color_track = &sequence.color_track;
    let width = color_planes.width;
    let height = color_planes.height;
    let crop = Crop::resolve(width, height, color_track.clap);
    let (out_w, out_h) = orientation.oriented_dimensions(crop.width, crop.height);
    let output_bytes = estimated_output_bytes(
        width,
        height,
        color_planes.bit_depth,
        color_planes.layout,
        alpha_planes.is_some(),
    )?;
    let (alpha_mode, alpha_full_range) = match (&sequence.alpha_track, &alpha_planes) {
        (Some(alpha_track), Some(a)) => {
            let full_range = alpha_track
                .nclx
                .map_or(a.bitstream_cicp.full_range, |n| n.full_range);
            let mode = if sequence.alpha_premultiplied {
                AlphaMode::Associated
            } else {
                AlphaMode::Straight
            };
            (mode, full_range)
        }
        _ => (AlphaMode::Opaque, true),
    };
    validate_image_memory(
        out_w,
        out_h,
        alpha_mode.stored_channels(),
        output_bytes,
        limits,
        maximum_retained_bytes,
    )?;

    let resolved_cicp = resolve_cicp(color_track.nclx, color_planes.bitstream_cicp);
    let pixels = color_planes.region_pixels(
        crop,
        resolved_cicp,
        alpha_planes.as_ref(),
        alpha_full_range,
        sequence.alpha_track.as_ref().and_then(|track| track.clap),
    )?;
    let (width, height) = (crop.width, crop.height);

    let (color, intensity_target) = resolve_color_and_target(
        color_track.clli,
        color_track.mdcv,
        color_track.icc.as_deref(),
        resolved_cicp,
        color_planes.clli,
        color_planes.mdcv,
    )?;

    Ok(RawImage {
        svg: None,
        width,
        height,
        pixels,
        alpha: alpha_mode,
        is_cmyk: false,
        orientation,
        color,
        intensity_target,
        linear_unit: None,
        exif: None,
        xmp: None,
        sanitize_non_finite: false,
        clamp_to_nominal_range: true,
        gain_map: None,
    })
}

fn precheck_declared_memory(
    container: &AvifContainer<'_>,
    color_item_id: u32,
    orientation: Orientation,
    has_alpha: bool,
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
) -> Result<(), DecodeError> {
    if let Some((w, h)) = declared_item_dimensions(container, color_item_id)? {
        // Admit the retained clean aperture, but charge the decoded planes in full.
        let crop = Crop::resolve(w, h, container.item_clap(color_item_id));
        let (out_w, out_h) = orientation.oriented_dimensions(crop.width, crop.height);
        let est_channels: u64 = if has_alpha { 8 } else { 6 };
        let extra = u64::from(w)
            .checked_mul(u64::from(h))
            .and_then(|p| p.checked_mul(est_channels))
            .ok_or(DecodeError::SizeOverflow)?;
        validate_image_memory(
            out_w,
            out_h,
            stored_channels(has_alpha),
            extra,
            limits,
            maximum_retained_bytes,
        )?;
    }
    Ok(())
}

fn estimated_output_bytes(
    width: u32,
    height: u32,
    bit_depth: u8,
    layout: YuvLayout,
    has_alpha: bool,
) -> Result<u64, DecodeError> {
    let bytes_per_sample = if bit_depth > 8 { 2_u64 } else { 1 };
    let channels = match (layout == YuvLayout::Monochrome, has_alpha) {
        (true, true) => 2_u64,
        (true, false) => 1_u64,
        (false, true) => 4_u64,
        (false, false) => 3_u64,
    };
    u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|p| p.checked_mul(channels))
        .and_then(|s| s.checked_mul(bytes_per_sample))
        .ok_or(DecodeError::SizeOverflow)
}

fn decode_optional_alpha(
    container: &AvifContainer<'_>,
    alpha_link: Option<(u32, bool)>,
    width: u32,
    height: u32,
    limits: DecodeLimits,
) -> Result<(Option<DecodedPlanes>, AlphaMode, bool), DecodeError> {
    let Some((alpha_id, premultiplied)) = alpha_link else {
        return Ok((None, AlphaMode::Opaque, true));
    };
    let decoded_alpha = decode_image_item(container, alpha_id, limits)?;
    if decoded_alpha.width != width || decoded_alpha.height != height {
        return Err(avif_err("AVIF alpha plane dimensions do not match primary"));
    }
    let full_range = container
        .item_color_boxes(alpha_id)
        .0
        .map_or(decoded_alpha.bitstream_cicp.full_range, |n| n.full_range);
    let mode = if premultiplied {
        AlphaMode::Associated
    } else {
        AlphaMode::Straight
    };
    Ok((Some(decoded_alpha), mode, full_range))
}

pub(super) fn resolve_yuv_matrix(
    layout: YuvLayout,
    matrix_code: u16,
) -> Result<YuvMatrix, DecodeError> {
    if layout == YuvLayout::Monochrome {
        Ok(YuvMatrix::Bt601)
    } else {
        u8::try_from(matrix_code)
            .ok()
            .and_then(YuvMatrix::from_cicp)
            .ok_or_else(|| {
                DecodeError::UnsupportedColorProfile(format!(
                    "unsupported AVIF matrix coefficients {matrix_code}"
                ))
            })
    }
}

pub(super) fn resolve_primary_and_tmap(
    container: &AvifContainer<'_>,
) -> Result<PrimaryAvifItems, DecodeError> {
    let primary_id = container.primary_item_id;
    let primary_info = container
        .item_info(primary_id)
        .ok_or_else(|| avif_err("AVIF primary item missing from iinf"))?;

    if primary_info.item_type == *b"tmap" {
        let refs = container.references_from(*b"dimg", primary_id);
        if refs.len() < 2 {
            return Err(avif_err(
                "AVIF primary tmap item does not reference base and gain map",
            ));
        }
        return Ok(PrimaryAvifItems {
            color_id: refs[0],
            display_id: primary_id,
            tmap: Some((primary_id, refs[1])),
        });
    }

    // Check if an `altr` group pairs `primary_id` with a `tmap` derived item,
    // or if any `tmap` item references `[primary_id, gain_map_id]`.
    let mut candidate_tmaps: Vec<u32> = Vec::new();
    for group in &container.alt_groups {
        if group.contains(&primary_id) {
            for &entity in group {
                if container
                    .item_info(entity)
                    .is_some_and(|info| info.item_type == *b"tmap")
                {
                    candidate_tmaps.push(entity);
                }
            }
        }
    }
    if candidate_tmaps.is_empty() {
        for item_id in container.item_ids() {
            if container
                .item_info(item_id)
                .is_some_and(|info| info.item_type == *b"tmap")
            {
                candidate_tmaps.push(item_id);
            }
        }
    }
    for tmap_id in candidate_tmaps {
        let refs = container.references_from(*b"dimg", tmap_id);
        if refs.len() >= 2 && refs[0] == primary_id {
            return Ok(PrimaryAvifItems {
                color_id: primary_id,
                display_id: primary_id,
                tmap: Some((tmap_id, refs[1])),
            });
        }
    }

    Ok(PrimaryAvifItems {
        color_id: primary_id,
        display_id: primary_id,
        tmap: None,
    })
}

pub(super) fn tmap_metadata(
    container: &AvifContainer<'_>,
    tmap_id: u32,
) -> Result<GainMapMetadata, GainMapSkipReason> {
    let Ok(tmap_bytes) = container.read_item_bytes(tmap_id, 65_536) else {
        return Err(GainMapSkipReason::Malformed);
    };
    let (alt_nclx, alt_icc) = container.item_color_boxes(tmap_id);
    let mut unsupported_alt_primaries = false;
    let alternate_color = if let Some(icc) = alt_icc {
        Some(AlternateColor::Icc(icc.to_vec()))
    } else if let Some(nclx) = alt_nclx {
        if nclx.primaries == 2 {
            None
        } else {
            let parsed = u8::try_from(nclx.primaries)
                .ok()
                .and_then(Primaries::from_cicp);
            if parsed.is_none() {
                unsupported_alt_primaries = true;
            }
            parsed.map(AlternateColor::Primaries)
        }
    } else {
        None
    };
    let metadata = parse_tmap_payload(&tmap_bytes, alternate_color)?;
    if !metadata.use_base_color_space && unsupported_alt_primaries {
        return Err(GainMapSkipReason::UnsupportedProfile);
    }
    Ok(metadata)
}

fn build_tmap_candidate<'a>(
    container: &AvifContainer<'_>,
    file_bytes: &'a [u8],
    tmap_id: u32,
    gain_map_item_id: u32,
    base_orientation: Orientation,
) -> GainMapCandidate<'a> {
    let metadata = match tmap_metadata(container, tmap_id) {
        Ok(metadata) => metadata,
        Err(reason) => return GainMapCandidate::Skipped(reason),
    };
    // Align the gain map into the unoriented base item's coordinate frame:
    // apply `gm_orient` first, then undo `base_orient`.
    let gm_orientation = container.item_orientation(gain_map_item_id);
    let align_orientation = gm_orientation.then(base_orientation.inverse());
    let decode = Box::new(move |budget: usize, decode_limits: DecodeLimits| {
        decode_avif_gain_map(
            file_bytes,
            gain_map_item_id,
            align_orientation,
            budget,
            decode_limits,
        )
    });
    GainMapCandidate::Deferred { metadata, decode }
}

fn decode_avif_gain_map(
    file_bytes: &[u8],
    gain_map_item_id: u32,
    align_orientation: Orientation,
    budget: usize,
    limits: DecodeLimits,
) -> Result<GainMapPixels, GainMapSkipReason> {
    let gm_limits = DecodeLimits {
        memory_ceiling_bytes: budget.min(limits.memory_ceiling_bytes),
    };
    let container = AvifContainer::parse(file_bytes, gm_limits).map_err(|err| match err {
        DecodeError::DecoderMemoryLimit { .. } | DecodeError::OutputMemoryLimit { .. } => {
            GainMapSkipReason::TooLarge
        }
        _ => GainMapSkipReason::Malformed,
    })?;
    if let Ok(Some((w, h))) = declared_item_dimensions(&container, gain_map_item_id) {
        let est = usize_from_u32(w)
            .checked_mul(usize_from_u32(h))
            .and_then(|p| p.checked_mul(6))
            .ok_or(GainMapSkipReason::TooLarge)?;
        if est > budget {
            return Err(GainMapSkipReason::TooLarge);
        }
    }
    let planes =
        decode_image_item(&container, gain_map_item_id, gm_limits).map_err(|err| match err {
            DecodeError::DecoderMemoryLimit { .. }
            | DecodeError::OutputMemoryLimit { .. }
            | DecodeError::SizeOverflow => GainMapSkipReason::TooLarge,
            DecodeError::OutputAllocation { .. } | DecodeError::ScratchAllocation { .. } => {
                GainMapSkipReason::OutOfMemory
            }
            _ => GainMapSkipReason::Malformed,
        })?;
    let channels = if planes.layout == YuvLayout::Monochrome {
        1_usize
    } else {
        3_usize
    };
    let u16_bytes = usize_from_u32(planes.width)
        .checked_mul(usize_from_u32(planes.height))
        .and_then(|p| p.checked_mul(channels))
        .and_then(|s| s.checked_mul(size_of::<u16>()))
        .ok_or(GainMapSkipReason::TooLarge)?;
    if u16_bytes > budget {
        return Err(GainMapSkipReason::TooLarge);
    }
    let (container_nclx, _) = container.item_color_boxes(gain_map_item_id);
    let cicp = resolve_cicp(container_nclx, planes.bitstream_cicp);
    let yuv_matrix = if planes.layout == YuvLayout::Monochrome {
        YuvMatrix::Bt601
    } else {
        u8::try_from(cicp.matrix)
            .ok()
            .and_then(YuvMatrix::from_cicp)
            .ok_or(GainMapSkipReason::Unsupported)?
    };
    let frame = YuvFrame {
        width: planes.width,
        height: planes.height,
        bit_depth: planes.bit_depth,
        layout: planes.layout,
        matrix: yuv_matrix,
        full_range: cicp.full_range,
        y: planes.y_ref(),
        u: planes.u_ref(),
        v: planes.v_ref(),
        alpha: None,
    };
    let pixel_data = yuv_to_pixel_data(&frame).map_err(|_| GainMapSkipReason::Malformed)?;
    gain_pixels(planes.width, planes.height, pixel_data)?.apply_orientation(align_orientation)
}

pub(super) fn gain_pixels(
    width: u32,
    height: u32,
    pixel_data: super::pipeline::PixelData,
) -> Result<GainMapPixels, GainMapSkipReason> {
    let gm_pixels = match pixel_data {
        super::pipeline::PixelData::U8 { samples, channels } => {
            let ch = u8::try_from(channels).map_err(|_| GainMapSkipReason::Malformed)?;
            GainMapPixels::from_u8(width, height, ch, &samples)?
        }
        super::pipeline::PixelData::U16 { samples, channels } => {
            let ch = u8::try_from(channels).map_err(|_| GainMapSkipReason::Malformed)?;
            GainMapPixels::from_u16_bit_depth(width, height, ch, &samples, 16)?
        }
        PixelData::F32 { .. } | PixelData::PlanarRgb16(_) => {
            return Err(GainMapSkipReason::Unsupported);
        }
    };
    Ok(gm_pixels)
}

fn declared_item_dimensions(
    container: &AvifContainer<'_>,
    item_id: u32,
) -> Result<Option<(u32, u32)>, DecodeError> {
    if let Some((w, h)) = container.item_extents(item_id) {
        if w == 0 || h == 0 {
            return Err(DecodeError::InvalidDimensions {
                width: w,
                height: h,
            });
        }
        return Ok(Some((w, h)));
    }
    if container
        .item_info(item_id)
        .is_some_and(|info| info.item_type == *b"grid")
    {
        let (grid, _) = container.parse_grid(item_id)?;
        return Ok(Some((grid.output_width, grid.output_height)));
    }
    Ok(None)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct BitstreamCicp {
    pub(super) primaries: u8,
    pub(super) transfer: u8,
    pub(super) matrix: u16,
    pub(super) full_range: bool,
}

// A `rav1d::Picture` holds a reference-counted frame buffer (`Arc<Rav1dPicture>`),
// staying alive after the decoder advances to the next animation frame.
// Only grids need an assembled canvas.
enum PlaneStorage {
    Picture(Picture),
    Grid { y: Vec<u8>, u: Vec<u8>, v: Vec<u8> },
}

pub(super) struct DecodedPlanes {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) bit_depth: u8,
    pub(super) layout: YuvLayout,
    storage: PlaneStorage,
    y_stride: usize,
    y_len: usize,
    uv_stride: usize,
    uv_len: usize,
    uv_width: u32,
    uv_height: u32,
    pub(super) bitstream_cicp: BitstreamCicp,
    pub(super) clli: Option<ContentLightLevel>,
    pub(super) mdcv: Option<MasteringDisplay>,
}

pub(super) struct PlanarRgb16 {
    width: u32,
    height: u32,
    bit_depth: u8,
    y: Vec<u8>,
    y_stride: usize,
    u: Vec<u8>,
    v: Vec<u8>,
    uv_stride: usize,
}

impl PlanarRgb16 {
    pub(super) fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub(super) fn max_code(&self) -> u16 {
        (1 << self.bit_depth) - 1
    }

    pub(super) fn normalized(&self, code: u16) -> f32 {
        // Match the exact f32 -> RGB16 -> f32 rounding of the interleaved path.
        let scale = 1.0 / f32::from(self.max_code());
        f32::from(super::yuv::float_to_u16(f32::from(code) * scale)) / 65_535.0
    }

    pub(super) fn row(&self, row: usize) -> [&[[u8; 2]]; 3] {
        let channel = |stride: usize| row * stride..row * stride + usize_from_u32(self.width) * 2;
        [
            self.v[channel(self.uv_stride)].as_chunks::<2>().0,
            self.y[channel(self.y_stride)].as_chunks::<2>().0,
            self.u[channel(self.uv_stride)].as_chunks::<2>().0,
        ]
    }

    pub(super) fn sample(&self, index: usize, channel: usize) -> f32 {
        let width = usize_from_u32(self.width);
        let bytes = self.row(index / width)[channel][index % width];
        self.normalized(u16::from_ne_bytes(bytes))
    }
}

impl DecodedPlanes {
    fn try_into_planar_rgb16(self) -> Result<Box<PlanarRgb16>, Box<Self>> {
        match self.storage {
            PlaneStorage::Grid { y, u, v } => Ok(Box::new(PlanarRgb16 {
                width: self.width,
                height: self.height,
                bit_depth: self.bit_depth,
                y,
                y_stride: self.y_stride,
                u,
                v,
                uv_stride: self.uv_stride,
            })),
            // `rav1d::Picture` is `!Send + !Sync`, so it cannot be shared across
            // Rayon worker threads in `pipeline.rs` without `unsafe`.
            PlaneStorage::Picture(_) => Err(Box::new(self)),
        }
    }
    fn y_bytes(&self) -> &[u8] {
        match &self.storage {
            PlaneStorage::Picture(pic) => &pic.plane(PlanarImageComponent::Y)[..self.y_len],
            PlaneStorage::Grid { y, .. } => y,
        }
    }

    fn u_bytes(&self) -> &[u8] {
        match &self.storage {
            PlaneStorage::Picture(pic) if self.layout != YuvLayout::Monochrome => {
                &pic.plane(PlanarImageComponent::U)[..self.uv_len]
            }
            PlaneStorage::Picture(_) => &[],
            PlaneStorage::Grid { u, .. } => u,
        }
    }

    fn v_bytes(&self) -> &[u8] {
        match &self.storage {
            PlaneStorage::Picture(pic) if self.layout != YuvLayout::Monochrome => {
                &pic.plane(PlanarImageComponent::V)[..self.uv_len]
            }
            PlaneStorage::Picture(_) => &[],
            PlaneStorage::Grid { v, .. } => v,
        }
    }

    fn can_keep_planar(&self, crop: Crop, cicp: BitstreamCicp, output_bytes: u64) -> bool {
        // Full-range matrix 0 stores G, B, R. Retain the planes through
        // finalization only if padding fits the intermediate buffer budget and
        // the backing storage is `Sync` (currently `Grid` only; `rav1d::Picture`
        // is `!Send + !Sync`).
        matches!(self.storage, PlaneStorage::Grid { .. })
            && self.layout == YuvLayout::Yuv444
            && self.bit_depth > 8
            && cicp.matrix == 0
            && cicp.full_range
            && checked_pixel_count(self.width, self.height).is_ok_and(|count| count >= CHUNK_PIXELS)
            && (crop.width, crop.height) == (self.width, self.height)
            && u64_from_usize(self.plane_bytes()) <= output_bytes
    }

    pub(super) fn plane_bytes(&self) -> usize {
        self.y_bytes()
            .len()
            .saturating_add(self.u_bytes().len())
            .saturating_add(self.v_bytes().len())
    }

    fn cropped_luma(&self, crop: Crop) -> Result<PlaneRef<'_>, DecodeError> {
        if crop
            .x
            .checked_add(crop.width)
            .is_none_or(|end| end > self.width)
            || crop
                .y
                .checked_add(crop.height)
                .is_none_or(|end| end > self.height)
        {
            return Err(avif_err("clean aperture outside decoded picture"));
        }
        let bytes_per_sample = if self.bit_depth > 8 { 2 } else { 1 };
        let offset =
            usize_from_u32(crop.y) * self.y_stride + usize_from_u32(crop.x) * bytes_per_sample;
        Ok(PlaneRef {
            bytes: &self.y_bytes()[offset..],
            stride_bytes: self.y_stride,
            width: crop.width,
            height: crop.height,
        })
    }

    pub(super) fn region_pixels(
        &self,
        crop: Crop,
        cicp: BitstreamCicp,
        alpha: Option<&Self>,
        alpha_full_range: bool,
        alpha_clap: Option<CleanAperture>,
    ) -> Result<PixelData, DecodeError> {
        let alpha = if let Some(a) = alpha {
            let region = if alpha_clap.is_some() {
                Crop::resolve(a.width, a.height, alpha_clap)
            } else {
                crop
            };
            if (region.width, region.height) != (crop.width, crop.height) {
                return Err(avif_err("alpha aperture dimensions do not match color"));
            }
            Some(AlphaPlane {
                plane: a.cropped_luma(region)?,
                bit_depth: a.bit_depth,
                full_range: alpha_full_range,
            })
        } else {
            None
        };
        yuv_region(
            &YuvFrame {
                width: crop.width,
                height: crop.height,
                bit_depth: self.bit_depth,
                layout: self.layout,
                matrix: resolve_yuv_matrix(self.layout, cicp.matrix)?,
                full_range: cicp.full_range,
                y: self.cropped_luma(crop)?,
                u: self.u_ref(),
                v: self.v_ref(),
                alpha,
            },
            (usize_from_u32(crop.x), usize_from_u32(crop.y)),
        )
    }

    pub(super) fn y_ref(&self) -> PlaneRef<'_> {
        PlaneRef {
            bytes: self.y_bytes(),
            stride_bytes: self.y_stride,
            width: self.width,
            height: self.height,
        }
    }

    pub(super) fn u_ref(&self) -> Option<PlaneRef<'_>> {
        (self.layout != YuvLayout::Monochrome).then_some(PlaneRef {
            bytes: self.u_bytes(),
            stride_bytes: self.uv_stride,
            width: self.uv_width,
            height: self.uv_height,
        })
    }

    pub(super) fn v_ref(&self) -> Option<PlaneRef<'_>> {
        (self.layout != YuvLayout::Monochrome).then_some(PlaneRef {
            bytes: self.v_bytes(),
            stride_bytes: self.uv_stride,
            width: self.uv_width,
            height: self.uv_height,
        })
    }
}

fn decode_image_item(
    container: &AvifContainer<'_>,
    item_id: u32,
    limits: DecodeLimits,
) -> Result<DecodedPlanes, DecodeError> {
    let info = container
        .item_info(item_id)
        .ok_or_else(|| avif_err(format!("AVIF item {item_id} missing from iinf")))?;
    match &info.item_type {
        b"av01" => {
            let obu = container.read_item_bytes(item_id, limits.memory_ceiling_bytes)?;
            let picture = decode_av1_frame(obu, limits)?;
            let expected = container.item_extents(item_id);
            extract_picture_planes(&picture, expected, limits)
        }
        b"grid" => decode_grid_item(container, item_id, limits),
        other => Err(avif_err(format!(
            "unsupported AVIF item type '{}'",
            String::from_utf8_lossy(other)
        ))),
    }
}

struct GridCanvas {
    target_w: u32,
    target_h: u32,
    tile_w: u32,
    tile_h: u32,
    bit_depth: u8,
    bytes_per_sample: usize,
    layout: YuvLayout,
    y_buf: Vec<u8>,
    y_stride: usize,
    u_buf: Vec<u8>,
    v_buf: Vec<u8>,
    uv_stride: usize,
    uv_width: u32,
    uv_height: u32,
}

impl GridCanvas {
    fn allocate(
        first_pic: &Picture,
        grid: super::isobmff::GridDescriptor,
        target_w: u32,
        target_h: u32,
        limits: DecodeLimits,
    ) -> Result<Self, DecodeError> {
        let tile_w = first_pic.width();
        let tile_h = first_pic.height();
        let bit_depth = picture_bit_depth(first_pic)?;
        let layout = picture_layout(first_pic);
        let bytes_per_sample = if bit_depth > 8 { 2_usize } else { 1 };

        let total_w = u64::from(tile_w)
            .checked_mul(u64::from(grid.columns))
            .ok_or(DecodeError::SizeOverflow)?;
        let total_h = u64::from(tile_h)
            .checked_mul(u64::from(grid.rows))
            .ok_or(DecodeError::SizeOverflow)?;
        if total_w < u64::from(target_w) || total_h < u64::from(target_h) {
            return Err(avif_err(
                "AVIF grid tiles are smaller than declared output size",
            ));
        }

        let (sub_x, sub_y) = subsampling_shift(layout);
        if (sub_x > 0 && !tile_w.is_multiple_of(2)) || (sub_y > 0 && !tile_h.is_multiple_of(2)) {
            return Err(avif_err("AVIF subsampled grid tile has odd dimension"));
        }

        let y_stride = usize_from_u32(target_w)
            .checked_mul(bytes_per_sample)
            .ok_or(DecodeError::SizeOverflow)?;
        let y_bytes = y_stride
            .checked_mul(usize_from_u32(target_h))
            .ok_or(DecodeError::SizeOverflow)?;
        let (uv_width, uv_height, uv_stride, uv_bytes) = if layout == YuvLayout::Monochrome {
            (0_u32, 0_u32, 0_usize, 0_usize)
        } else {
            let uv_w = target_w.div_ceil(1 << sub_x);
            let uv_h = target_h.div_ceil(1 << sub_y);
            let stride = usize_from_u32(uv_w)
                .checked_mul(bytes_per_sample)
                .ok_or(DecodeError::SizeOverflow)?;
            let bytes = stride
                .checked_mul(usize_from_u32(uv_h))
                .ok_or(DecodeError::SizeOverflow)?;
            (uv_w, uv_h, stride, bytes)
        };
        let total_plane_bytes = y_bytes
            .checked_add(uv_bytes.saturating_mul(2))
            .ok_or(DecodeError::SizeOverflow)?;
        if total_plane_bytes > limits.memory_ceiling_bytes {
            return Err(DecodeError::OutputMemoryLimit {
                required: u64_from_usize(total_plane_bytes),
                limit: u64_from_usize(limits.memory_ceiling_bytes),
            });
        }
        Ok(Self {
            target_w,
            target_h,
            tile_w,
            tile_h,
            bit_depth,
            bytes_per_sample,
            layout,
            y_buf: allocate_vec::<u8>(y_bytes, false)?,
            y_stride,
            u_buf: allocate_vec::<u8>(uv_bytes, false)?,
            v_buf: allocate_vec::<u8>(uv_bytes, false)?,
            uv_stride,
            uv_width,
            uv_height,
        })
    }

    fn blit_tile(&mut self, pic: &Picture, col: u32, row: u32) {
        blit_tile_into_grid(
            pic,
            col,
            row,
            self.tile_w,
            self.tile_h,
            self.target_w,
            self.target_h,
            self.bytes_per_sample,
            self.layout,
            &mut self.y_buf,
            self.y_stride,
            &mut self.u_buf,
            &mut self.v_buf,
            self.uv_stride,
            self.uv_width,
            self.uv_height,
        );
    }
}

fn decode_grid_item(
    container: &AvifContainer<'_>,
    grid_id: u32,
    limits: DecodeLimits,
) -> Result<DecodedPlanes, DecodeError> {
    let (grid, tile_ids) = container.parse_grid(grid_id)?;
    // Per MIAF/AVIF spec, crop the assembled grid canvas to the grid item's
    // `ispe` extents when present (clamping against grid output dimensions).
    let (target_w, target_h) = match container.item_extents(grid_id) {
        Some((ispe_w, ispe_h)) if ispe_w > 0 && ispe_h > 0 => (
            ispe_w.min(grid.output_width),
            ispe_h.min(grid.output_height),
        ),
        _ => (grid.output_width, grid.output_height),
    };
    if target_w == 0 || target_h == 0 {
        return Err(DecodeError::InvalidDimensions {
            width: target_w,
            height: target_h,
        });
    }

    let first_obu = container.read_item_bytes(tile_ids[0], limits.memory_ceiling_bytes)?;
    let first_pic = decode_av1_frame(first_obu, limits)?;
    let bitstream_cicp = picture_cicp(&first_pic);
    let clli = picture_clli(&first_pic);
    let mdcv = picture_mdcv(&first_pic);

    let mut canvas = GridCanvas::allocate(&first_pic, grid, target_w, target_h, limits)?;
    canvas.blit_tile(&first_pic, 0, 0);

    drop(first_pic);
    if tile_ids.len() > 1 {
        decode_remaining_tiles(
            container,
            &tile_ids[1..],
            usize_from_u32(grid.columns),
            &mut canvas,
            limits,
        )?;
    }

    let y_len = canvas.y_buf.len();
    let uv_len = canvas.u_buf.len();
    Ok(DecodedPlanes {
        width: canvas.target_w,
        height: canvas.target_h,
        bit_depth: canvas.bit_depth,
        layout: canvas.layout,
        storage: PlaneStorage::Grid {
            y: canvas.y_buf,
            u: canvas.u_buf,
            v: canvas.v_buf,
        },
        y_stride: canvas.y_stride,
        y_len,
        uv_stride: canvas.uv_stride,
        uv_len,
        uv_width: canvas.uv_width,
        uv_height: canvas.uv_height,
        bitstream_cicp,
        clli,
        mdcv,
    })
}

fn decode_remaining_tiles(
    container: &AvifContainer<'_>,
    tile_ids: &[u32],
    columns: usize,
    canvas: &mut GridCanvas,
    limits: DecodeLimits,
) -> Result<(), DecodeError> {
    // Bound the number of live decoders independently of Rayon's work splitting.
    // Reserve room for a padded 12-bit 4:4:4 picture and compressed input per
    // worker. Keep the original single-decoder limits for tight budgets.
    let canvas_bytes = canvas.y_buf.len() + canvas.u_buf.len() + canvas.v_buf.len();
    let available = limits.memory_ceiling_bytes.saturating_sub(canvas_bytes);
    let tile_bytes = usize_from_u32(canvas.tile_w)
        .next_multiple_of(128)
        .saturating_mul(usize_from_u32(canvas.tile_h).next_multiple_of(128))
        .saturating_mul(6);
    let workers = rayon::current_num_threads()
        .min(tile_ids.len())
        .min(available / tile_bytes.saturating_mul(2))
        .clamp(1, 8);
    let canvas = Mutex::new(canvas);
    let run = |workers: usize| {
        let chunk_len = tile_ids.len().div_ceil(workers);
        let worker_limits = if workers == 1 {
            limits
        } else {
            DecodeLimits {
                memory_ceiling_bytes: available / workers / 2,
            }
        };
        tile_ids
            .par_chunks(chunk_len)
            .enumerate()
            .try_for_each(|(chunk, ids)| {
                let mut decoder = create_rav1d_decoder(worker_limits, 1)?;
                let mut had_pending = false;
                for (offset, &id) in ids.iter().enumerate() {
                    if offset != 0 {
                        if had_pending {
                            // Workaround: `rav1d::Decoder::flush()` does not clear
                            // `pending_data`, which would panic on the next `send_data`.
                            decoder = create_rav1d_decoder(worker_limits, 1)?;
                        } else {
                            decoder.flush();
                        }
                    }
                    let index = 1 + chunk * chunk_len + offset;
                    let row =
                        u32::try_from(index / columns).map_err(|_| DecodeError::SizeOverflow)?;
                    let col =
                        u32::try_from(index % columns).map_err(|_| DecodeError::SizeOverflow)?;
                    let obu = container.read_item_bytes(id, worker_limits.memory_ceiling_bytes)?;
                    let (pic, pending_left) = decode_av1_with_decoder(&mut decoder, obu)?;
                    had_pending = pending_left;
                    // Serialize only the short row copies, never AV1 decoding.
                    let mut canvas = canvas.lock().expect("grid canvas lock poisoned");
                    if pic.width() != canvas.tile_w
                        || pic.height() != canvas.tile_h
                        || picture_bit_depth(&pic)? != canvas.bit_depth
                        || picture_layout(&pic) != canvas.layout
                    {
                        return Err(avif_err("AVIF grid tile format does not match tile 0"));
                    }
                    canvas.blit_tile(&pic, col, row);
                }
                Ok(())
            })
    };
    match run(workers) {
        // A valid tile with unusually large metadata can exceed its input share.
        Err(DecodeError::DecoderMemoryLimit { .. }) if workers > 1 => run(1),
        result => result,
    }
}

#[expect(clippy::too_many_arguments)]
fn blit_tile_into_grid(
    pic: &Picture,
    col: u32,
    row: u32,
    tile_w: u32,
    tile_h: u32,
    target_w: u32,
    target_h: u32,
    bytes_per_sample: usize,
    layout: YuvLayout,
    y_dst: &mut [u8],
    y_dst_stride: usize,
    u_dst: &mut [u8],
    v_dst: &mut [u8],
    uv_dst_stride: usize,
    uv_target_w: u32,
    uv_target_h: u32,
) {
    let dst_x = col.saturating_mul(tile_w);
    let dst_y = row.saturating_mul(tile_h);
    if dst_x < target_w && dst_y < target_h {
        let copy_w = tile_w.min(target_w - dst_x);
        let copy_h = tile_h.min(target_h - dst_y);
        blit_plane(
            pic,
            PlanarImageComponent::Y,
            dst_x,
            dst_y,
            copy_w,
            copy_h,
            bytes_per_sample,
            y_dst,
            y_dst_stride,
        );
    }

    if layout != YuvLayout::Monochrome {
        let (sub_x, sub_y) = subsampling_shift(layout);
        let uv_tile_w = tile_w.div_ceil(1 << sub_x);
        let uv_tile_h = tile_h.div_ceil(1 << sub_y);
        let uv_dst_x = col.saturating_mul(uv_tile_w);
        let uv_dst_y = row.saturating_mul(uv_tile_h);
        if uv_dst_x < uv_target_w && uv_dst_y < uv_target_h {
            let copy_w = uv_tile_w.min(uv_target_w - uv_dst_x);
            let copy_h = uv_tile_h.min(uv_target_h - uv_dst_y);
            blit_plane(
                pic,
                PlanarImageComponent::U,
                uv_dst_x,
                uv_dst_y,
                copy_w,
                copy_h,
                bytes_per_sample,
                u_dst,
                uv_dst_stride,
            );
            blit_plane(
                pic,
                PlanarImageComponent::V,
                uv_dst_x,
                uv_dst_y,
                copy_w,
                copy_h,
                bytes_per_sample,
                v_dst,
                uv_dst_stride,
            );
        }
    }
}

#[expect(clippy::too_many_arguments)]
fn blit_plane(
    pic: &Picture,
    component: PlanarImageComponent,
    dst_x: u32,
    dst_y: u32,
    copy_w: u32,
    copy_h: u32,
    bytes_per_sample: usize,
    dst: &mut [u8],
    dst_stride: usize,
) {
    let src_bytes = pic.plane(component);
    let src_stride = usize_from_u32(pic.stride(component));
    let row_bytes = usize_from_u32(copy_w) * bytes_per_sample;
    let dst_x_bytes = usize_from_u32(dst_x) * bytes_per_sample;
    for y in 0..usize_from_u32(copy_h) {
        let src_start = y * src_stride;
        let dst_start = (usize_from_u32(dst_y) + y) * dst_stride + dst_x_bytes;
        dst[dst_start..dst_start + row_bytes]
            .copy_from_slice(&src_bytes[src_start..src_start + row_bytes]);
    }
}

pub(super) fn picture_plane_geometry(pic: &Picture, component: PlanarImageComponent) -> (u32, u32) {
    match component {
        PlanarImageComponent::Y => (pic.stride(component), pic.height()),
        PlanarImageComponent::U | PlanarImageComponent::V => match pic.pixel_layout() {
            PixelLayout::I400 => (0, 0),
            PixelLayout::I420 => (pic.stride(component), pic.height().div_ceil(2)),
            PixelLayout::I422 | PixelLayout::I444 => (pic.stride(component), pic.height()),
        },
    }
}

pub(super) fn extract_picture_planes(
    pic: &Picture,
    expected_extents: Option<(u32, u32)>,
    limits: DecodeLimits,
) -> Result<DecodedPlanes, DecodeError> {
    let bit_depth = picture_bit_depth(pic)?;
    let layout = picture_layout(pic);
    let pic_w = pic.width();
    let pic_h = pic.height();
    let (width, height) = match expected_extents {
        Some((ew, eh)) if ew > 0 && eh > 0 && ew <= pic_w && eh <= pic_h => (ew, eh),
        _ => (pic_w, pic_h),
    };
    if width == 0 || height == 0 {
        return Err(DecodeError::InvalidDimensions { width, height });
    }

    let (y_stride_u32, y_h) = picture_plane_geometry(pic, PlanarImageComponent::Y);
    let y_stride = usize_from_u32(y_stride_u32);
    let y_len = y_stride
        .checked_mul(usize_from_u32(y_h))
        .ok_or(DecodeError::SizeOverflow)?;
    if pic.plane(PlanarImageComponent::Y).len() < y_len {
        return Err(avif_err("AV1 luma plane shorter than stride * height"));
    }

    let (uv_stride, uv_len) = if layout == YuvLayout::Monochrome {
        (0, 0)
    } else {
        let (u_stride_u32, u_h) = picture_plane_geometry(pic, PlanarImageComponent::U);
        let stride = usize_from_u32(u_stride_u32);
        let len = stride
            .checked_mul(usize_from_u32(u_h))
            .ok_or(DecodeError::SizeOverflow)?;
        if pic.plane(PlanarImageComponent::U).len() < len
            || pic.plane(PlanarImageComponent::V).len() < len
        {
            return Err(avif_err("AV1 chroma plane shorter than stride * height"));
        }
        (stride, len)
    };

    let (sub_x, sub_y) = subsampling_shift(layout);
    let planes = DecodedPlanes {
        width,
        height,
        bit_depth,
        layout,
        storage: PlaneStorage::Picture(pic.clone()),
        y_stride,
        y_len,
        uv_stride,
        uv_len,
        uv_width: width.div_ceil(1 << sub_x),
        uv_height: height.div_ceil(1 << sub_y),
        bitstream_cicp: picture_cicp(pic),
        clli: picture_clli(pic),
        mdcv: picture_mdcv(pic),
    };
    // Charge the entire retained picture, including padding and any ispe crop.
    let required = planes.plane_bytes();
    if required > limits.memory_ceiling_bytes {
        return Err(DecodeError::OutputMemoryLimit {
            required: u64_from_usize(required),
            limit: u64_from_usize(limits.memory_ceiling_bytes),
        });
    }
    Ok(planes)
}

pub(super) fn create_rav1d_decoder(
    limits: DecodeLimits,
    n_threads: u32,
) -> Result<Decoder, DecodeError> {
    let mut settings = Settings::new();
    settings.set_n_threads(n_threads);
    settings.set_max_frame_delay(1);
    settings.set_all_layers(false);
    // Bound the coded AV1 frame by the memory ceiling (at least 6 bytes/px).
    // The prefetch budget is not applied here: coded frames can be padded or
    // cropped beyond the visible image, and stores of opaque images are smaller
    // than RGBA16F. `validate_image_memory` admits the retained output instead,
    // with a typed `PrefetchTooLarge` that the coordinator retries on demand.
    let max_pixels = (limits.memory_ceiling_bytes / 6).min(u32::MAX as usize);
    let limit = u32::try_from(max_pixels).unwrap_or(u32::MAX);
    if limit == 0 {
        return Err(DecodeError::DecoderMemoryLimit {
            limit: limits.memory_ceiling_bytes,
        });
    }
    settings.set_frame_size_limit(limit);
    Decoder::with_settings(&settings).map_err(|err| DecodeError::Decoder(Box::new(err)))
}

fn decode_av1_frame(obu: Vec<u8>, limits: DecodeLimits) -> Result<Picture, DecodeError> {
    // Large tiled stills benefit from additional tile workers. Avoid the
    // extra thread startup cost for small items (including grid tile zero).
    let cap = if obu.len() >= 1 << 20 { 12 } else { 8 };
    let threads = u32::try_from(rayon::current_num_threads().min(cap)).unwrap_or(1);
    let mut decoder = create_rav1d_decoder(limits, threads)?;
    decode_av1_with_decoder(&mut decoder, obu).map(|(pic, _)| pic)
}

fn decode_av1_with_decoder(
    decoder: &mut Decoder,
    obu: Vec<u8>,
) -> Result<(Picture, bool), DecodeError> {
    let mut has_pending = false;
    match decoder.send_data(obu.into_boxed_slice(), None, None, None) {
        Ok(()) => {}
        Err(Rav1dError::TryAgain) => has_pending = true,
        Err(Rav1dError::OutOfMemory) => {
            return Err(DecodeError::Decoder(Box::new(Rav1dError::OutOfMemory)));
        }
        Err(err) => return Err(DecodeError::Decoder(Box::new(err))),
    }
    loop {
        match decoder.get_picture() {
            Ok(pic) => return Ok((pic, has_pending)),
            Err(Rav1dError::TryAgain) => match decoder.send_pending_data() {
                Ok(()) => {
                    has_pending = false;
                    break;
                }
                Err(Rav1dError::TryAgain) => has_pending = true,
                Err(err) => return Err(DecodeError::Decoder(Box::new(err))),
            },
            Err(err) => return Err(DecodeError::Decoder(Box::new(err))),
        }
    }
    // Drain delayed frame at end-of-stream.
    decoder
        .get_picture()
        .map(|pic| (pic, has_pending))
        .map_err(|err| DecodeError::Decoder(Box::new(err)))
}

fn picture_bit_depth(pic: &Picture) -> Result<u8, DecodeError> {
    let bpc = pic
        .bits_per_component()
        .map_or_else(|| pic.bit_depth(), |bits| usize::from(bits.0));
    match bpc {
        8 => Ok(8),
        10 => Ok(10),
        12 => Ok(12),
        other => Err(avif_err(format!("unsupported AV1 bit depth {other}"))),
    }
}

fn picture_layout(pic: &Picture) -> YuvLayout {
    match pic.pixel_layout() {
        PixelLayout::I400 => YuvLayout::Monochrome,
        PixelLayout::I420 => YuvLayout::Yuv420,
        PixelLayout::I422 => YuvLayout::Yuv422,
        PixelLayout::I444 => YuvLayout::Yuv444,
    }
}

const fn subsampling_shift(layout: YuvLayout) -> (u8, u8) {
    match layout {
        YuvLayout::Yuv420 => (1, 1),
        YuvLayout::Yuv422 => (1, 0),
        YuvLayout::Yuv444 | YuvLayout::Monochrome => (0, 0),
    }
}

fn picture_cicp(pic: &Picture) -> BitstreamCicp {
    let primaries = match pic.color_primaries() {
        ColorPrimaries::BT709 => 1,
        ColorPrimaries::BT470M => 4,
        ColorPrimaries::BT470BG => 5,
        ColorPrimaries::ST240M => 7,
        ColorPrimaries::Film => 8,
        ColorPrimaries::BT2020 => 9,
        ColorPrimaries::ST428 => 10,
        ColorPrimaries::P3DCI => 11,
        ColorPrimaries::P3Display => 12,
        ColorPrimaries::Tech3213 => 22,
        _ => 2,
    };
    let transfer = match pic.transfer_characteristic() {
        TransferCharacteristic::BT1886 => 1,
        TransferCharacteristic::BT470M => 4,
        TransferCharacteristic::BT470BG => 5,
        TransferCharacteristic::ST170M => 6,
        TransferCharacteristic::ST240M => 7,
        TransferCharacteristic::Linear => 8,
        TransferCharacteristic::Logarithmic100 => 9,
        TransferCharacteristic::Logarithmic316 => 10,
        TransferCharacteristic::SRGB => 13,
        TransferCharacteristic::BT2020Ten => 14,
        TransferCharacteristic::BT2020Twelve => 15,
        TransferCharacteristic::PerceptualQuantizer => 16,
        TransferCharacteristic::ST428 => 17,
        TransferCharacteristic::HybridLogGamma => 18,
        _ => 2,
    };
    // The dav1d pixel enum uses CICP discriminants, including unsupported matrices.
    let matrix = pic.matrix_coefficients() as u16;
    let full_range = pic.color_range() == YUVRange::Full;
    BitstreamCicp {
        primaries,
        transfer,
        matrix,
        full_range,
    }
}

fn picture_clli(_pic: &Picture) -> Option<ContentLightLevel> {
    // `rav1d::Picture` does not yet expose `content_light()` despite
    // re-exporting `ContentLightLevel` in `rav1d::rust_api`.
    None
}

fn picture_mdcv(_pic: &Picture) -> Option<MasteringDisplay> {
    // `rav1d::Picture` does not yet expose `mastering_display()` despite
    // re-exporting `MasteringDisplay` in `rav1d::rust_api`.
    None
}

/// Resolves container `nclx` with AV1 sequence-header CICP fallback per AVIF spec.
pub(super) fn resolve_cicp(
    container_nclx: Option<NclxColor>,
    bitstream: BitstreamCicp,
) -> BitstreamCicp {
    let pick = |container_val: Option<u16>, bs_val: u8, default_val: u8| -> u8 {
        if let Some(val) = container_val
            && val != 2
            && let Ok(code) = u8::try_from(val)
        {
            return code;
        }
        if bs_val == 2 { default_val } else { bs_val }
    };
    let primaries = pick(container_nclx.map(|n| n.primaries), bitstream.primaries, 1);
    let transfer = pick(container_nclx.map(|n| n.transfer), bitstream.transfer, 13);
    let matrix = match container_nclx.map(|n| n.matrix) {
        Some(2) | None if bitstream.matrix == 2 => 6,
        Some(2) | None => bitstream.matrix,
        Some(code) => code,
    };
    let full_range = container_nclx.map_or(bitstream.full_range, |n| n.full_range);
    BitstreamCicp {
        primaries,
        transfer,
        matrix,
        full_range,
    }
}

pub(super) fn resolve_color_and_target(
    container_clli: Option<ContentLightLevel>,
    container_mdcv: Option<MasteringDisplay>,
    container_icc: Option<&[u8]>,
    resolved_cicp: BitstreamCicp,
    bitstream_clli: Option<ContentLightLevel>,
    bitstream_mdcv: Option<MasteringDisplay>,
) -> Result<(ColorSpec, SourceIntensityTarget), DecodeError> {
    if let Some(icc_bytes) = container_icc {
        return Ok((
            ColorSpec::Icc(icc_bytes.to_vec()),
            SourceIntensityTarget::REFERENCE_WHITE,
        ));
    }
    // YUV -> RGB already expanded limited range to full-range [0, 1].
    let spec = ColorSpec::from_cicp(resolved_cicp.primaries, resolved_cicp.transfer, 0, true)?;
    let target = container_hdr_target(
        resolved_cicp.transfer,
        container_mdcv.or(bitstream_mdcv),
        container_clli.or(bitstream_clli),
    );
    Ok((spec, target))
}

pub(super) fn container_hdr_target(
    transfer: u8,
    mastering: Option<MasteringDisplay>,
    content: Option<ContentLightLevel>,
) -> SourceIntensityTarget {
    let mdcv_nits = mastering
        .filter(|m| m.max_luminance > 0)
        .map(|m| f64::from(m.max_luminance) / 10_000.0);
    let clli_nits = content
        .filter(|c| c.max_cll > 0)
        .map(|c| f64::from(c.max_cll));
    resolve_hdr_intensity_target(transfer, mdcv_nits, clli_nits)
}

fn avif_err(message: impl Into<String>) -> DecodeError {
    DecodeError::Decoder(Box::new(io::Error::new(
        io::ErrorKind::InvalidData,
        message.into(),
    )))
}

#[cfg(test)]
mod tests {
    use super::super::pipeline::finalize;
    use super::{
        AlphaMode, BitstreamCicp, ColorSpec, Crop, DecodeLimits, DecodedPlanes, Orientation,
        PixelData, PlaneStorage, RawImage, SourceIntensityTarget, YuvLayout,
    };
    use crate::decode::Rendition;

    #[test]
    fn planar_identity_matches_interleaved_and_scalar_transfer_exactly() {
        for (bit_depth, transfer) in [(10, 16), (12, 18), (10, 13)] {
            let cicp = BitstreamCicp {
                primaries: 9,
                transfer,
                matrix: 0,
                full_range: true,
            };
            let plane = |factor: u16| -> Vec<u8> {
                let mask = (1 << bit_depth) - 1;
                (0..=u16::MAX)
                    .flat_map(|index| (index.wrapping_mul(factor) & mask).to_ne_bytes())
                    .collect()
            };
            let y = plane(3);
            let u = plane(5);
            let v = plane(7);
            let y_len = y.len();
            let uv_len = u.len();
            let planes = DecodedPlanes {
                width: 256,
                height: 256,
                bit_depth,
                layout: YuvLayout::Yuv444,
                storage: PlaneStorage::Grid { y, u, v },
                y_stride: 512,
                y_len,
                uv_stride: 512,
                uv_len,
                uv_width: 256,
                uv_height: 256,
                bitstream_cicp: cicp,
                clli: None,
                mdcv: None,
            };
            let crop = Crop::resolve(256, 256, None);
            assert!(planes.can_keep_planar(crop, cicp, 256 * 256 * 6));
            let interleaved = planes
                .region_pixels(crop, cicp, None, true, None)
                .expect("interleaved");
            let decode = |pixels, orientation| {
                let raw = RawImage {
                    svg: None,
                    width: 256,
                    height: 256,
                    pixels,
                    orientation,
                    color: ColorSpec::from_cicp(9, transfer, 0, true).expect("supported transfer"),
                    intensity_target: SourceIntensityTarget::REFERENCE_WHITE,
                    alpha: AlphaMode::Opaque,
                    is_cmyk: false,
                    linear_unit: None,
                    exif: None,
                    xmp: None,
                    sanitize_non_finite: false,
                    clamp_to_nominal_range: true,
                    gain_map: None,
                };
                finalize(
                    raw,
                    DecodeLimits::from_memory_ceiling_mib(64),
                    None,
                    &|| Rendition::Hdr,
                )
                .expect("finalize")
            };
            // A vertical flip forces the scalar orientation path for the reference.
            let reference = decode(interleaved, Orientation::FlipVertical);
            let actual = decode(
                PixelData::PlanarRgb16(
                    planes
                        .try_into_planar_rgb16()
                        .ok()
                        .expect("grid planes convert to PlanarRgb16"),
                ),
                Orientation::Identity,
            );
            let actual_rows = actual.store.coarse_pixels().as_chunks::<1024>().0;
            let reference_rows = reference.store.coarse_pixels().as_chunks::<1024>().0;
            for (left, right) in actual_rows.iter().zip(reference_rows.iter().rev()) {
                assert!(
                    left.iter()
                        .zip(right)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
            assert_eq!(actual.histogram, reference.histogram);
        }
    }
}
