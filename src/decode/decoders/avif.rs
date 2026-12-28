//! AVIF decoder backend powered by `isobmff` + `dav1d` (`libdav1d`).
//!
//! Supports 8/10/12-bit SDR, PQ, and HLG images, 4:0:0/4:2:0/4:2:2/4:4:4
//! chroma subsampling, limited & full YUV range, `grid` tiled images with
//! `ispe` cropping, `irot`/`imir` transforms in `ipma` order (ignoring EXIF
//! orientation per MIAF), `auxl`+`prem` alpha, ICC, `clli`/`mdcv`, EXIF/XMP,
//! and ISO 21496-1 `tmap` HDR gain maps.

use std::io;
use std::sync::Mutex;

use dav1d::pixel::{ColorPrimaries, TransferCharacteristic, YUVRange};
use dav1d::{Decoder, Error as Dav1dError, Picture, PixelLayout, PlanarImageComponent, Settings};
use rayon::iter::{IndexedParallelIterator, ParallelIterator};
use rayon::slice::ParallelSlice;

use super::gain_map::{
    AlternateColor, GainMapCandidate, GainMapMetadata, GainMapPixels, parse_tmap_payload,
};
use super::isobmff::{
    Av1Config, AvifContainer, AvisSequence, AvisTrack, CleanAperture, ContentLightLevel, Crop,
    MAX_GRID_TILES, MasteringDisplay, NclxColor, has_moov_box, strip_isobmff_exif_header,
};
use super::pipeline::{
    AlphaMode, CHUNK_PIXELS, ColorSpec, DecodeTarget, Orientation, PixelData, Primaries, RawImage,
    allocate_vec, checked_pixel_count, icc_is_mismatched, remaining_bytes,
    resolve_hdr_intensity_target, stored_channels, validate_ceiling,
};
use super::yuv::{
    AlphaPlane, PlaneRef, YuvFrame, YuvLayout, YuvMatrix, yuv_region, yuv_to_pixel_data,
};
use crate::color::SourceIntensityTarget;
use crate::decode::{DecodeError, DecodeLimits, GainMapSkipReason};
use crate::metadata::{parse_exif, parse_xmp_within};
use crate::units::{u64_from_usize, usize_from_u32};

pub(super) struct PrimaryAvifItems {
    pub(super) color_id: u32,
    pub(super) display_id: u32,
    pub(super) tmap: Option<(u32, u32)>,
}

pub(super) fn decode(
    bytes: &[u8],
    limits: DecodeLimits,
    target: DecodeTarget,
) -> Result<RawImage<'_>, DecodeError> {
    match AvifContainer::parse(bytes, limits) {
        Ok(container) => decode_still_container(&container, bytes, limits, target),
        Err(still_err) => {
            if has_moov_box(bytes)
                && let Some(mut sequence) = AvisSequence::parse(bytes, limits)?
            {
                return decode_avis_first_frame(bytes, &mut sequence, limits, target);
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
    target: DecodeTarget,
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
        alpha_link.map(|(id, _)| id),
        limits,
        target,
    )?;

    // INVARIANT: `container` stays until the end of this function, with its tables and its
    // copy of every profile, also of those that no color comes from. So it counts beside
    // all that is read, decoded and copied here
    // (`avif_items_count_beside_what_the_container_holds`,
    // `avif_images_count_every_copy_of_a_profile`,
    // `avif_images_count_profiles_that_are_not_copied`).
    let container_bytes = u64_from_usize(container.held_bytes());
    let color_planes = decode_image_item(container, primary.color_id, container_bytes, limits)?;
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
    let validate_memory = |output_bytes, plane_bytes| {
        target.validate_memory(
            out_w,
            out_h,
            stored_channels(alpha_link.is_some()),
            output_bytes,
            plane_bytes,
            limits,
        )
    };
    let color_bytes = u64_from_usize(color_planes.plane_bytes());
    // Alpha planes should be monochrome, with at most 2 bytes per pixel.
    let estimated_alpha_bytes = if alpha_link.is_some() {
        u64::from(width) * u64::from(height) * 2
    } else {
        0
    };
    validate_memory(
        output_bytes,
        color_bytes.saturating_add(estimated_alpha_bytes),
    )?;

    let (alpha_planes, alpha_mode, alpha_full_range) = decode_optional_alpha(
        container,
        alpha_link,
        width,
        height,
        container_bytes.saturating_add(color_bytes),
        limits,
    )?;
    let alpha_bytes = alpha_planes
        .as_ref()
        .map_or(0, |alpha| u64_from_usize(alpha.plane_bytes()));
    // Only now, the depth of the alpha is known. Only the clean aperture gets pixels.
    let region_size = (crop.width, crop.height);
    let region_bytes = pixel_bytes(region_size, &color_planes, alpha_planes.as_ref())?;
    let output_bytes = output_bytes.max(region_bytes);
    if alpha_planes.is_some() {
        validate_memory(output_bytes, color_bytes.saturating_add(alpha_bytes))?;
    }
    let (container_nclx, container_icc) = container.item_color_boxes(primary.color_id);
    let resolved_cicp = resolve_cicp(container_nclx, color_planes.bitstream_cicp);
    let keeps_planes = alpha_planes.is_none()
        && primary.tmap.is_none()
        && container_icc.is_none()
        && orientation == Orientation::Identity
        && color_planes.can_keep_planar(crop, resolved_cicp, output_bytes);
    let region_bytes = if keeps_planes { 0 } else { region_bytes };
    let validate_live = |copied_bytes: u64| {
        let live_bytes = [color_bytes, alpha_bytes, container_bytes, region_bytes];
        let required = live_bytes
            .into_iter()
            .fold(copied_bytes, u64::saturating_add);
        validate_ceiling(required, limits)
    };
    validate_live(0)?;
    let (color, intensity_target) = resolve_color_and_target(
        container.item_clli(primary.color_id),
        container.item_mdcv(primary.color_id),
        container_icc.map(std::borrow::Cow::Borrowed),
        resolved_cicp,
        color_planes.clli,
        color_planes.mdcv,
        color_planes.color_channels(),
        |icc_len| {
            let icc_bytes = u64_from_usize(icc_len);
            validate_live(icc_bytes)?;
            // The copy stays until the pixels are converted.
            target.validate_memory(
                out_w,
                out_h,
                stored_channels(alpha_link.is_some()),
                output_bytes
                    .checked_add(icc_bytes)
                    .ok_or(DecodeError::SizeOverflow)?,
                color_bytes.saturating_add(alpha_bytes),
                limits,
            )
        },
    )?;

    let pixels = if keeps_planes {
        PixelData::PlanarRgb16(Box::new(PlanarRgb16(color_planes)))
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

    // INVARIANT: the planes, the pixels and all copies of profiles are still in memory
    // (`alternate_profiles_fit_beside_everything_in_memory`,
    // `avif_metadata_is_left_out_where_it_does_not_fit`).
    let live_bytes = [
        if keeps_planes { 0 } else { color_bytes },
        alpha_bytes,
        u64_from_usize(pixels.byte_len()),
        container_bytes,
        u64_from_usize(color.icc_bytes()),
    ];
    let remaining = remaining_bytes(limits, live_bytes);

    // MIAF/AVIF uses `irot`/`imir` exclusively; parse EXIF only for display metadata.
    // An image without its metadata is better than none, but the log says why.
    let (exif_id, xmp_id) = container.find_metadata_items(primary.color_id);
    let read_metadata = |id| {
        let raw = container.read_item_bytes(id, remaining);
        raw.inspect_err(|error| tracing::debug!(%error, "left out metadata of an AVIF"))
            .ok()
    };
    let exif = exif_id
        .and_then(read_metadata)
        .and_then(|raw| strip_isobmff_exif_header(&raw).map(|tiff| parse_exif(tiff, 0)));
    // INVARIANT: the parser takes memory beside the text
    // (`avif_xmp_counts_what_the_parser_takes`).
    let xmp = xmp_id
        .and_then(read_metadata)
        .and_then(|raw| parse_xmp_within(&raw, remaining - raw.len()));

    let gain_map = primary.tmap.map(|(tmap_id, gain_map_item_id)| {
        build_tmap_candidate(
            container,
            bytes,
            tmap_id,
            gain_map_item_id,
            base_orient,
            remaining,
        )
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

#[expect(clippy::too_many_lines)] // Top-level orchestration of the first color and alpha frames.
fn decode_avis_first_frame<'a>(
    bytes: &'a [u8],
    sequence: &mut AvisSequence,
    limits: DecodeLimits,
    target: DecodeTarget,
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
        let is_preview = matches!(target, DecodeTarget::Preview { .. });
        let grain_bytes = if is_preview && track_grain_exceeds_estimate(bytes, sequence) {
            extra
        } else {
            0
        };
        // Before decoding, an alpha track is assumed to yield alpha planes.
        target.validate_memory(
            out_w,
            out_h,
            stored_channels(has_alpha),
            extra,
            grain_bytes,
            limits,
        )?;
    }

    let (color_planes, alpha_planes) =
        super::animation::decode_avis_first_frame_planes(bytes, sequence, limits)?;
    let icc = sequence.color_track.icc.take().map(std::borrow::Cow::Owned);
    let color_track = &sequence.color_track;
    let width = color_planes.width;
    let height = color_planes.height;
    let crop = Crop::resolve(width, height, color_track.clap);
    let (out_w, out_h) = orientation.oriented_dimensions(crop.width, crop.height);
    // Of the clean aperture, all samples can take 16 bits because of the alpha.
    let region_size = (crop.width, crop.height);
    let output_bytes = estimated_output_bytes(
        width,
        height,
        color_planes.bit_depth,
        color_planes.layout,
        alpha_planes.is_some(),
    )?
    .max(pixel_bytes(
        region_size,
        &color_planes,
        alpha_planes.as_ref(),
    )?);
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
    let plane_bytes = color_planes
        .plane_bytes()
        .saturating_add(alpha_planes.as_ref().map_or(0, DecodedPlanes::plane_bytes));
    let plane_bytes = u64_from_usize(plane_bytes);

    let resolved_cicp = resolve_cicp(color_track.nclx, color_planes.bitstream_cicp);
    let (color, intensity_target) = resolve_color_and_target(
        color_track.clli,
        color_track.mdcv,
        icc,
        resolved_cicp,
        color_planes.clli,
        color_planes.mdcv,
        color_planes.color_channels(),
        |_| Ok(()),
    )?;
    // INVARIANT: the profile moved into `color`, which keeps it until the pixels are
    // converted (`avis_images_count_the_profile_of_the_track`).
    let icc_bytes = u64_from_usize(color.icc_bytes());
    target.validate_memory(
        out_w,
        out_h,
        alpha_mode.stored_channels(),
        output_bytes
            .checked_add(icc_bytes)
            .ok_or(DecodeError::SizeOverflow)?,
        plane_bytes,
        limits,
    )?;

    let pixels = color_planes.region_pixels(
        crop,
        resolved_cicp,
        alpha_planes.as_ref(),
        alpha_full_range,
        sequence.alpha_track.as_ref().and_then(|track| track.clap),
    )?;
    let (width, height) = (crop.width, crop.height);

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

/// Whether applying film grain can take more than the 6 bytes per pixel that
/// the checks before decoding assume, because dav1d then holds the picture
/// twice. It cannot in profile 0, whose 4:2:0 and monochrome pictures take at
/// most 3 bytes per pixel.
///
/// INVARIANT: dav1d follows the sequence headers in `obus` and not the `av1C`
/// box, so a wrong box must not lower the estimate
/// (`avif_previews_do_not_trust_a_wrong_av1c`).
///
/// INVARIANT: a file can list the same bytes many thousand times, so all calls
/// for it share `unread_bytes`, which starts at its size. Scanning takes no longer
/// than reading the file once (`grain_checks_do_not_read_overlapping_units_again`).
fn grain_exceeds_estimate<'a>(
    config: Option<Av1Config>,
    obus: impl IntoIterator<Item = Option<&'a [u8]>>,
    unread_bytes: &mut usize,
) -> bool {
    if config.is_none_or(|config| config.seq_profile != 0) {
        return true;
    }
    let mut found = false;
    for obus in obus {
        let has_header = obus.and_then(|obus| {
            *unread_bytes = unread_bytes.checked_sub(obus.len())?;
            finds_only_profile_0(obus)
        });
        match has_header {
            Some(has_header) => found |= has_header,
            None => return true,
        }
    }
    !found
}

fn track_grain_exceeds_estimate(bytes: &[u8], sequence: &AvisSequence) -> bool {
    let mut unread_bytes = bytes.len();
    let mut exceeds_estimate = |track: &AvisTrack| {
        let samples = track.samples.iter();
        let obus = samples.map(|sample| bytes.get(sample.offset..)?.get(..sample.size));
        grain_exceeds_estimate(track.av1_config, obus, &mut unread_bytes)
    };
    exceeds_estimate(&sequence.color_track)
        || sequence.alpha_track.as_ref().is_some_and(exceeds_estimate)
}

/// Whether the units hold a sequence header. `None` if one has another profile
/// than 0, or if the units are broken.
fn finds_only_profile_0(mut obus: &[u8]) -> Option<bool> {
    const SEQUENCE_HEADER: u8 = 1;
    let mut found = false;
    while let Some((&header, rest)) = obus.split_first() {
        // An extension byte follows some headers.
        let mut rest = rest.get(usize::from(header >> 2 & 1)..)?;
        let mut size = rest.len();
        if header & 2 != 0 {
            size = 0;
            for shift in (0..56).step_by(7) {
                let (&byte, after) = rest.split_first()?;
                rest = after;
                size |= usize::from(byte & 0x7F).checked_shl(shift)?;
                if byte & 0x80 == 0 {
                    break;
                }
            }
        }
        let (unit, next) = rest.split_at_checked(size)?;
        if header >> 3 & 0xF == SEQUENCE_HEADER {
            // The profile is the first three bits.
            if unit.first()? >> 5 != 0 {
                return None;
            }
            found = true;
        }
        obus = next;
    }
    Some(found)
}

/// How many pictures of 6 bytes per pixel decoding `item_id` can hold at once.
/// Each tile of a grid can be as large as the canvas it is copied into.
fn pictures_held(container: &AvifContainer<'_>, item_id: u32, unread_bytes: &mut usize) -> u64 {
    // Only items in one piece are checked. This runs before any memory check, and
    // putting the others together could take any amount.
    let mut grain_exceeds_estimate = |id| {
        let config = container.item_av1_config(id);
        grain_exceeds_estimate(config, [container.item_slice(id)], unread_bytes)
    };
    if container
        .item_info(item_id)
        .is_some_and(|item| item.item_type == *b"grid")
    {
        // A grid with more tiles is refused later. Equal tiles can share one item, which counts
        // only once. They are not collected, because nothing would count the list.
        let tiles = container.references_from(*b"dimg", item_id);
        let tiles = &tiles[..tiles.len().min(MAX_GRID_TILES)];
        let mut first_uses =
            (0..tiles.len()).filter(|&index| !tiles[..index].contains(&tiles[index]));
        2 + u64::from(first_uses.any(|index| grain_exceeds_estimate(tiles[index])))
    } else {
        1 + u64::from(grain_exceeds_estimate(item_id))
    }
}

fn precheck_declared_memory(
    container: &AvifContainer<'_>,
    color_item_id: u32,
    orientation: Orientation,
    alpha_item_id: Option<u32>,
    limits: DecodeLimits,
    target: DecodeTarget,
) -> Result<(), DecodeError> {
    let has_alpha = alpha_item_id.is_some();
    if let Some((w, h)) = declared_item_dimensions(container, color_item_id)? {
        // Admit the retained clean aperture, but charge the decoded planes in full.
        let crop = Crop::resolve(w, h, container.item_clap(color_item_id));
        let (out_w, out_h) = orientation.oriented_dimensions(crop.width, crop.height);
        let est_channels: u64 = if has_alpha { 8 } else { 6 };
        let extra = u64::from(w)
            .checked_mul(u64::from(h))
            .and_then(|p| p.checked_mul(est_channels))
            .ok_or(DecodeError::SizeOverflow)?;
        // The planes come first, and the RGB buffer is checked once their size is
        // known.
        let mut unread_bytes = container.file_len();
        let mut pictures_held = |id| pictures_held(container, id, &mut unread_bytes);
        let pictures = match target {
            DecodeTarget::Image { .. } => 1,
            DecodeTarget::Preview { .. } => {
                pictures_held(color_item_id).max(alpha_item_id.map_or(1, pictures_held))
            }
        };
        target.validate_memory(
            out_w,
            out_h,
            stored_channels(has_alpha),
            extra,
            extra.saturating_mul(pictures - 1),
            limits,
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

/// What [`DecodedPlanes::region_pixels`] allocates for so many pixels.
///
/// INVARIANT: if the color or the alpha has more than 8 bits, all samples take 16
/// (`avif_images_count_the_larger_depth_of_color_and_alpha`).
fn pixel_bytes(
    (width, height): (u32, u32),
    color: &DecodedPlanes,
    alpha: Option<&DecodedPlanes>,
) -> Result<u64, DecodeError> {
    let bit_depth = alpha.map_or(color.bit_depth, |alpha| {
        color.bit_depth.max(alpha.bit_depth)
    });
    estimated_output_bytes(width, height, bit_depth, color.layout, alpha.is_some())
}

fn decode_optional_alpha(
    container: &AvifContainer<'_>,
    alpha_link: Option<(u32, bool)>,
    width: u32,
    height: u32,
    held_bytes: u64,
    limits: DecodeLimits,
) -> Result<(Option<DecodedPlanes>, AlphaMode, bool), DecodeError> {
    let Some((alpha_id, premultiplied)) = alpha_link else {
        return Ok((None, AlphaMode::Opaque, true));
    };
    let decoded_alpha = decode_image_item(container, alpha_id, held_bytes, limits)?;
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
    let is_tmap = |&id: &u32| {
        container
            .item_info(id)
            .is_some_and(|info| info.item_type == *b"tmap")
    };
    let with_gain_map = |tmap_id| match container.references_from(*b"dimg", tmap_id) {
        [base_id, gain_map_id, ..] if *base_id == primary_id => Some((tmap_id, *gain_map_id)),
        _ => None,
    };
    let groups = container.alt_groups.iter();
    let mut grouped_tmaps = groups
        .filter(|group| group.contains(&primary_id))
        .flatten()
        .copied()
        .filter(is_tmap)
        .peekable();
    let tmap = if grouped_tmaps.peek().is_some() {
        grouped_tmaps.find_map(with_gain_map)
    } else {
        container.item_ids().filter(is_tmap).find_map(with_gain_map)
    };
    Ok(PrimaryAvifItems {
        color_id: primary_id,
        display_id: primary_id,
        tmap,
    })
}

/// `max_alt_icc_bytes` is what the metadata of `tmap_id` and a copy of its ICC profile
/// may take together.
pub(super) fn tmap_metadata(
    container: &AvifContainer<'_>,
    tmap_id: u32,
    max_alt_icc_bytes: usize,
) -> Result<GainMapMetadata, GainMapSkipReason> {
    const MAX_TMAP_BYTES: usize = 65_536;
    let tmap_limit = MAX_TMAP_BYTES.min(max_alt_icc_bytes);
    let tmap_bytes = match container.read_item_bytes(tmap_id, tmap_limit) {
        Ok(bytes) => bytes,
        Err(DecodeError::DecoderMemoryLimit { .. }) if tmap_limit < MAX_TMAP_BYTES => {
            return Err(GainMapSkipReason::TooLarge);
        }
        Err(DecodeError::ScratchAllocation { .. }) => return Err(GainMapSkipReason::OutOfMemory),
        Err(_) => return Err(GainMapSkipReason::Malformed),
    };
    let (alt_nclx, alt_icc) = container.item_color_boxes(tmap_id);
    let mut unsupported_alt_primaries = false;
    let alternate_color = if let Some(icc) = alt_icc {
        match ColorSpec::resolve_hdr_icc(icc, true) {
            Ok(Some((ColorSpec::Enumerated { primaries, .. }, _))) => {
                Some(AlternateColor::Primaries(primaries))
            }
            Ok(Some(_)) | Err(_) => {
                unsupported_alt_primaries = true;
                None
            }
            Ok(None) => {
                if icc.len() > max_alt_icc_bytes.saturating_sub(tmap_bytes.len()) {
                    return Err(GainMapSkipReason::TooLarge);
                }
                let mut copy = Vec::new();
                copy.try_reserve_exact(icc.len())
                    .map_err(|_| GainMapSkipReason::OutOfMemory)?;
                copy.extend_from_slice(icc);
                Some(AlternateColor::Icc(copy))
            }
        }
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
    max_alt_icc_bytes: usize,
) -> GainMapCandidate<'a> {
    let metadata = match tmap_metadata(container, tmap_id, max_alt_icc_bytes) {
        Ok(metadata) => metadata,
        Err(reason) => return GainMapCandidate::Skipped(reason),
    };
    // Align the gain map into the unoriented base item's coordinate frame:
    // apply `gm_orient` first, then undo `base_orient`.
    let gm_orientation = container.item_orientation(gain_map_item_id);
    let align_orientation = gm_orientation.then(base_orientation.inverse());
    let decode = Box::new(move |budget, limits| {
        decode_avif_gain_map(
            file_bytes,
            gain_map_item_id,
            align_orientation,
            budget,
            limits,
        )
    });
    GainMapCandidate::Deferred { metadata, decode }
}

/// `limits` is what the base image leaves while the gain map is decoded, and `budget` what it
/// leaves for the samples. [`super::gain_map::prepare`] checks that as well, but only once they
/// are made.
///
/// INVARIANT: this reads the container again, so its tables and copies of all profiles count
/// beside the item and its planes, and what is made of them is counted before each step
/// (`avif_gain_maps_count_beside_the_base_image`).
fn decode_avif_gain_map(
    file_bytes: &[u8],
    gain_map_item_id: u32,
    align_orientation: Orientation,
    budget: usize,
    limits: DecodeLimits,
) -> Result<GainMapPixels, GainMapSkipReason> {
    let check_fits = |live_bytes: [u64; 3]| {
        let live_bytes = live_bytes.into_iter().fold(0, u64::saturating_add);
        validate_ceiling(live_bytes, limits).map_err(|error| gain_map_skip_reason(&error))
    };
    let container =
        AvifContainer::parse(file_bytes, limits).map_err(|error| gain_map_skip_reason(&error))?;
    let container_bytes = u64_from_usize(container.held_bytes());
    if let Ok(Some((w, h))) = declared_item_dimensions(&container, gain_map_item_id) {
        let pixels = u64::from(w) * u64::from(h);
        check_fits([pixels.saturating_mul(6), 0, 0])?;
        // Each pixel keeps at least one sample.
        if pixels.saturating_mul(2) > u64_from_usize(budget) {
            return Err(GainMapSkipReason::TooLarge);
        }
    }
    let planes = decode_image_item(&container, gain_map_item_id, container_bytes, limits)
        .map_err(|error| gain_map_skip_reason(&error))?;
    let size = (planes.width, planes.height);
    let pixel_bytes =
        pixel_bytes(size, &planes, None).map_err(|error| gain_map_skip_reason(&error))?;
    let sample_bytes = usize_from_u32(planes.width)
        .checked_mul(usize_from_u32(planes.height))
        .and_then(|p| p.checked_mul(planes.color_channels() * size_of::<u16>()))
        .filter(|&bytes| bytes <= budget)
        .ok_or(GainMapSkipReason::TooLarge)?;
    let plane_bytes = u64_from_usize(planes.plane_bytes());
    check_fits([container_bytes, plane_bytes, pixel_bytes])?;
    // The samples come after the planes, and turning them takes a second copy.
    let sample_bytes = u64_from_usize(sample_bytes);
    check_fits([pixel_bytes, sample_bytes, 0])?;
    if align_orientation != Orientation::Identity {
        check_fits([sample_bytes, sample_bytes, 0])?;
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
    let pixel_data = yuv_to_pixel_data(&frame).map_err(|error| gain_map_skip_reason(&error))?;
    drop((planes, container));
    gain_pixels(size.0, size.1, pixel_data)?.apply_orientation(align_orientation)
}

pub(super) const fn gain_map_skip_reason(error: &DecodeError) -> GainMapSkipReason {
    match error {
        DecodeError::DecoderMemoryLimit { .. }
        | DecodeError::OutputMemoryLimit { .. }
        | DecodeError::SizeOverflow => GainMapSkipReason::TooLarge,
        DecodeError::OutputAllocation { .. } | DecodeError::ScratchAllocation { .. } => {
            GainMapSkipReason::OutOfMemory
        }
        _ => GainMapSkipReason::Malformed,
    }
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

// A dav1d plane keeps its reference-counted picture alive, including after
// the decoder advances to the next animation frame. Only grids need a canvas.
enum PlaneStorage {
    Picture(dav1d::Plane),
    Grid(Vec<u8>),
}

impl AsRef<[u8]> for PlaneStorage {
    fn as_ref(&self) -> &[u8] {
        match self {
            Self::Picture(plane) => plane.as_ref(),
            Self::Grid(bytes) => bytes,
        }
    }
}

pub(super) struct DecodedPlanes {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) bit_depth: u8,
    pub(super) layout: YuvLayout,
    y: PlaneStorage,
    y_stride: usize,
    u: PlaneStorage,
    v: PlaneStorage,
    uv_stride: usize,
    uv_width: u32,
    uv_height: u32,
    pub(super) bitstream_cicp: BitstreamCicp,
    pub(super) clli: Option<ContentLightLevel>,
    pub(super) mdcv: Option<MasteringDisplay>,
}

pub(super) struct PlanarRgb16(DecodedPlanes);

impl PlanarRgb16 {
    pub(super) fn dimensions(&self) -> (u32, u32) {
        (self.0.width, self.0.height)
    }

    pub(super) fn byte_len(&self) -> usize {
        self.0.plane_bytes()
    }

    pub(super) fn max_code(&self) -> u16 {
        (1 << self.0.bit_depth) - 1
    }

    pub(super) fn normalized(&self, code: u16) -> f32 {
        // Match the exact f32 -> RGB16 -> f32 rounding of the interleaved path.
        let scale = 1.0 / f32::from(self.max_code());
        f32::from(super::yuv::float_to_u16(f32::from(code) * scale)) / 65_535.0
    }

    pub(super) fn row(&self, row: usize) -> [&[[u8; 2]]; 3] {
        let planes = &self.0;
        let channel = |stride: usize| row * stride..row * stride + usize_from_u32(planes.width) * 2;
        [
            planes.v.as_ref()[channel(planes.uv_stride)]
                .as_chunks::<2>()
                .0,
            planes.y.as_ref()[channel(planes.y_stride)]
                .as_chunks::<2>()
                .0,
            planes.u.as_ref()[channel(planes.uv_stride)]
                .as_chunks::<2>()
                .0,
        ]
    }

    pub(super) fn sample(&self, index: usize, channel: usize) -> f32 {
        let width = usize_from_u32(self.0.width);
        let bytes = self.row(index / width)[channel][index % width];
        self.normalized(u16::from_ne_bytes(bytes))
    }
}

impl DecodedPlanes {
    fn can_keep_planar(&self, crop: Crop, cicp: BitstreamCicp, output_bytes: u64) -> bool {
        // Full-range matrix 0 stores G, B, R. Retain the planes through
        // finalization only if padding fits the intermediate buffer budget.
        self.layout == YuvLayout::Yuv444
            && self.bit_depth > 8
            && cicp.matrix == 0
            && cicp.full_range
            && checked_pixel_count(self.width, self.height).is_ok_and(|count| count >= CHUNK_PIXELS)
            && (crop.width, crop.height) == (self.width, self.height)
            && u64_from_usize(self.plane_bytes()) <= output_bytes
    }

    /// Without alpha, which comes in planes of its own.
    fn color_channels(&self) -> usize {
        if self.layout == YuvLayout::Monochrome {
            1
        } else {
            3
        }
    }

    pub(super) fn plane_bytes(&self) -> usize {
        self.y
            .as_ref()
            .len()
            .saturating_add(self.u.as_ref().len())
            .saturating_add(self.v.as_ref().len())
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
            bytes: &self.y.as_ref()[offset..],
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
            bytes: self.y.as_ref(),
            stride_bytes: self.y_stride,
            width: self.width,
            height: self.height,
        }
    }

    pub(super) fn u_ref(&self) -> Option<PlaneRef<'_>> {
        (self.layout != YuvLayout::Monochrome).then_some(PlaneRef {
            bytes: self.u.as_ref(),
            stride_bytes: self.uv_stride,
            width: self.uv_width,
            height: self.uv_height,
        })
    }

    pub(super) fn v_ref(&self) -> Option<PlaneRef<'_>> {
        (self.layout != YuvLayout::Monochrome).then_some(PlaneRef {
            bytes: self.v.as_ref(),
            stride_bytes: self.uv_stride,
            width: self.uv_width,
            height: self.uv_height,
        })
    }
}

/// Reads the compressed picture of an item within `max_bytes`, which is a part of `limits`.
///
/// INVARIANT: the size comes from the file and has nothing to do with the size of the picture.
/// The file can also list the same bytes many times
/// (`avif_items_count_beside_what_the_container_holds`).
fn read_coded_item(
    container: &AvifContainer<'_>,
    item_id: u32,
    max_bytes: usize,
    limits: DecodeLimits,
) -> Result<Vec<u8>, DecodeError> {
    let coded = container.read_item_bytes(item_id, max_bytes);
    coded.map_err(|error| match error {
        DecodeError::DecoderMemoryLimit { .. } => DecodeError::DecoderMemoryLimit {
            limit: limits.memory_ceiling_bytes,
        },
        error => error,
    })
}

/// `held_bytes` is what is in memory beside the item: `container` and other pictures.
fn decode_image_item(
    container: &AvifContainer<'_>,
    item_id: u32,
    held_bytes: u64,
    limits: DecodeLimits,
) -> Result<DecodedPlanes, DecodeError> {
    let info = container
        .item_info(item_id)
        .ok_or_else(|| avif_err(format!("AVIF item {item_id} missing from iinf")))?;
    match &info.item_type {
        b"av01" => {
            let max_bytes = remaining_bytes(limits, [held_bytes]);
            let obu = read_coded_item(container, item_id, max_bytes, limits)?;
            let picture = decode_av1_frame(obu, limits)?;
            let expected = container.item_extents(item_id);
            extract_picture_planes(&picture, expected, limits)
        }
        b"grid" => decode_grid_item(container, item_id, held_bytes, limits),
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
        held_bytes: u64,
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
        if (sub_x > 0 && tile_w % 2 != 0) || (sub_y > 0 && tile_h % 2 != 0) {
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
        let total_plane_bytes = u64_from_usize(total_plane_bytes);
        validate_ceiling(held_bytes.saturating_add(total_plane_bytes), limits)?;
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
    held_bytes: u64,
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

    let max_bytes = remaining_bytes(limits, [held_bytes]);
    let first_obu = read_coded_item(container, tile_ids[0], max_bytes, limits)?;
    let first_pic = decode_av1_frame(first_obu, limits)?;
    let bitstream_cicp = picture_cicp(&first_pic);
    let clli = picture_clli(&first_pic);
    let mdcv = picture_mdcv(&first_pic);

    let mut canvas =
        GridCanvas::allocate(&first_pic, grid, target_w, target_h, held_bytes, limits)?;
    canvas.blit_tile(&first_pic, 0, 0);

    drop(first_pic);
    if tile_ids.len() > 1 {
        decode_remaining_tiles(
            container,
            &tile_ids[1..],
            usize_from_u32(grid.columns),
            &mut canvas,
            held_bytes,
            limits,
        )?;
    }

    Ok(DecodedPlanes {
        width: canvas.target_w,
        height: canvas.target_h,
        bit_depth: canvas.bit_depth,
        layout: canvas.layout,
        y: PlaneStorage::Grid(canvas.y_buf),
        y_stride: canvas.y_stride,
        u: PlaneStorage::Grid(canvas.u_buf),
        v: PlaneStorage::Grid(canvas.v_buf),
        uv_stride: canvas.uv_stride,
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
    held_bytes: u64,
    limits: DecodeLimits,
) -> Result<(), DecodeError> {
    // Bound the number of live decoders independently of Rayon's work splitting.
    // Reserve room for a padded 12-bit 4:4:4 picture and compressed input per
    // worker. Keep the original single-decoder limits for tight budgets.
    let canvas_bytes = canvas.y_buf.len() + canvas.u_buf.len() + canvas.v_buf.len();
    let available = remaining_bytes(limits, [held_bytes, u64_from_usize(canvas_bytes)]);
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
        let (worker_limits, max_bytes) = if workers == 1 {
            (limits, available)
        } else {
            let memory_ceiling_bytes = available / workers / 2;
            let limits = DecodeLimits {
                memory_ceiling_bytes,
            };
            (limits, memory_ceiling_bytes)
        };
        tile_ids
            .par_chunks(chunk_len)
            .enumerate()
            .try_for_each(|(chunk, ids)| {
                let mut decoder = create_dav1d_decoder(worker_limits, 1)?;
                for (offset, &id) in ids.iter().enumerate() {
                    if offset != 0 {
                        decoder.flush();
                    }
                    let index = 1 + chunk * chunk_len + offset;
                    let row =
                        u32::try_from(index / columns).map_err(|_| DecodeError::SizeOverflow)?;
                    let col =
                        u32::try_from(index % columns).map_err(|_| DecodeError::SizeOverflow)?;
                    let obu = read_coded_item(container, id, max_bytes, limits)?;
                    let pic = decode_av1_with_decoder(&mut decoder, obu)?;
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
    let src_plane = pic.plane(component);
    let src_bytes: &[u8] = &src_plane;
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

    let (sub_x, sub_y) = subsampling_shift(layout);
    let planes = DecodedPlanes {
        width,
        height,
        bit_depth,
        layout,
        y: PlaneStorage::Picture(pic.plane(PlanarImageComponent::Y)),
        y_stride: usize_from_u32(pic.stride(PlanarImageComponent::Y)),
        u: PlaneStorage::Picture(pic.plane(PlanarImageComponent::U)),
        v: PlaneStorage::Picture(pic.plane(PlanarImageComponent::V)),
        uv_stride: usize_from_u32(pic.stride(PlanarImageComponent::U)),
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

pub(super) fn create_dav1d_decoder(
    limits: DecodeLimits,
    n_threads: u32,
) -> Result<Decoder, DecodeError> {
    create_dav1d_decoder_with_delay(limits, n_threads, 1)
}

pub(super) fn create_dav1d_decoder_with_delay(
    limits: DecodeLimits,
    n_threads: u32,
    max_frame_delay: u32,
) -> Result<Decoder, DecodeError> {
    let mut settings = Settings::new();
    settings.set_n_threads(n_threads);
    settings.set_max_frame_delay(max_frame_delay);
    settings.set_all_layers(false);
    // Bound the coded AV1 frame by the memory ceiling (at least 6 bytes/px).
    // The prefetch budget is not applied here: coded frames can be padded or
    // cropped beyond the visible image, and stores of opaque images are smaller
    // than RGBA16F. `DecodeTarget` admits the retained output instead,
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
    let mut decoder = create_dav1d_decoder(limits, threads)?;
    decode_av1_with_decoder(&mut decoder, obu)
}

fn decode_av1_with_decoder(decoder: &mut Decoder, obu: Vec<u8>) -> Result<Picture, DecodeError> {
    match decoder.send_data(obu, None, None, None) {
        Ok(()) | Err(Dav1dError::Again) => {}
        Err(Dav1dError::NotEnoughMemory) => {
            return Err(DecodeError::Decoder(Box::new(Dav1dError::NotEnoughMemory)));
        }
        Err(err) => return Err(DecodeError::Decoder(Box::new(err))),
    }
    loop {
        match decoder.get_picture() {
            Ok(pic) => return Ok(pic),
            Err(Dav1dError::Again) => match decoder.send_pending_data() {
                Ok(()) => break,
                Err(Dav1dError::Again) => {}
                Err(err) => return Err(DecodeError::Decoder(Box::new(err))),
            },
            Err(err) => return Err(DecodeError::Decoder(Box::new(err))),
        }
    }
    // Drain delayed frame at end-of-stream.
    decoder
        .get_picture()
        .map_err(|err| DecodeError::Decoder(Box::new(err)))
}

fn picture_bit_depth(pic: &Picture) -> Result<u8, DecodeError> {
    let bpc = pic
        .bits_per_component()
        .map_or(pic.bit_depth(), |bits| bits.0);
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

fn picture_clli(pic: &Picture) -> Option<ContentLightLevel> {
    let clli = pic.content_light()?;
    Some(ContentLightLevel {
        max_cll: clli.max_content_light_level,
        max_fall: clli.max_frame_average_light_level,
    })
}

fn picture_mdcv(pic: &Picture) -> Option<MasteringDisplay> {
    let mdcv = pic.mastering_display()?;
    // AV1 metadata OBU stores max_luminance in 24.8 fixed point cd/m²;
    // convert to ISOBMFF 1/10_000 cd/m² units for unified handling.
    let nits = f64::from(mdcv.max_luminance) / 256.0;
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let scaled = (nits * 10_000.0).clamp(0.0, f64::from(u32::MAX)) as u32;
    Some(MasteringDisplay {
        max_luminance: scaled,
    })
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

/// `check_icc_copy` gets the size of the profile before it is copied. One for other
/// color channels than `color_channels` does not count.
#[expect(clippy::too_many_arguments)]
pub(super) fn resolve_color_and_target(
    container_clli: Option<ContentLightLevel>,
    container_mdcv: Option<MasteringDisplay>,
    container_icc: Option<std::borrow::Cow<'_, [u8]>>,
    resolved_cicp: BitstreamCicp,
    bitstream_clli: Option<ContentLightLevel>,
    bitstream_mdcv: Option<MasteringDisplay>,
    color_channels: usize,
    check_icc_copy: impl FnOnce(usize) -> Result<(), DecodeError>,
) -> Result<(ColorSpec, Option<SourceIntensityTarget>), DecodeError> {
    // YUV -> RGB already expanded limited range to full-range [0, 1].
    let hdr_icc = match &container_icc {
        Some(icc) => ColorSpec::resolve_hdr_icc(icc, true)?,
        None => None,
    };
    let sdr_icc = container_icc.filter(|icc| !icc_is_mismatched(icc, color_channels));
    let (spec, hdr_transfer) = if let Some((spec, transfer)) = hdr_icc {
        (spec, Some(transfer))
    } else if let Some(icc_bytes) = sdr_icc {
        let owned = match icc_bytes {
            std::borrow::Cow::Owned(bytes) => bytes,
            std::borrow::Cow::Borrowed(slice) => {
                check_icc_copy(slice.len())?;
                let mut copy = Vec::new();
                copy.try_reserve_exact(slice.len()).map_err(|source| {
                    DecodeError::ScratchAllocation {
                        required: slice.len(),
                        source,
                    }
                })?;
                copy.extend_from_slice(slice);
                copy
            }
        };
        (ColorSpec::Icc(owned), None)
    } else {
        let transfer = resolved_cicp.transfer;
        let spec = ColorSpec::from_cicp(resolved_cicp.primaries, transfer, 0, true)?;
        (spec, Some(transfer))
    };
    let target = hdr_transfer.and_then(|transfer| {
        container_hdr_target(
            transfer,
            container_mdcv.or(bitstream_mdcv),
            container_clli.or(bitstream_clli),
        )
    });
    Ok((spec, target))
}

pub(super) fn container_hdr_target(
    transfer: u8,
    mastering: Option<MasteringDisplay>,
    content: Option<ContentLightLevel>,
) -> Option<SourceIntensityTarget> {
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
        PixelData, PlanarRgb16, PlaneStorage, RawImage, YuvLayout,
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
            let plane = |factor: u16| {
                let mask = (1 << bit_depth) - 1;
                let bytes = (0..=u16::MAX)
                    .flat_map(|index| (index.wrapping_mul(factor) & mask).to_ne_bytes())
                    .collect();
                PlaneStorage::Grid(bytes)
            };
            let planes = DecodedPlanes {
                width: 256,
                height: 256,
                bit_depth,
                layout: YuvLayout::Yuv444,
                y: plane(3),
                u: plane(5),
                v: plane(7),
                y_stride: 512,
                uv_stride: 512,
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
                    intensity_target: None,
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
            let PixelData::U16 { samples, channels } = interleaved else {
                panic!("deep planes should interleave as 16-bit samples");
            };
            // Floats are not in a transfer table, so the reference is scalar.
            let interleaved = PixelData::F32 {
                samples: samples
                    .into_iter()
                    .map(|sample| f32::from(sample) / 65_535.0)
                    .collect(),
                channels,
            };
            let reference = decode(interleaved, Orientation::FlipVertical);
            let actual = decode(
                PixelData::PlanarRgb16(Box::new(PlanarRgb16(planes))),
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
