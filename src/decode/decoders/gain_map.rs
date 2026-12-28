//! Shared HDR gain-map metadata parsing, color-space setup, resampling, and
//! pixel reconstruction for non-JXL formats (Ultra HDR JPEG, AVIF `tmap`, and
//! Apple HEIC HDR gain maps).
//!
//! Gain maps are always applied in linear gain-map application space (linear
//! base primaries when `use_base_color_space` is true, or linear alternate
//! primaries otherwise), and converted to linear BT.2020/D65 *after*
//! reconstruction.

use std::cmp::Ordering;

use moxcms::{ColorProfile, DataColorSpace, Layout, ToneReprCurve, TransformOptions};
use quick_xml::Reader as XmlReader;
use quick_xml::escape::unescape;
use quick_xml::events::{BytesStart, Event as XmlEvent};

use super::pipeline::{
    ColorSpec, Orientation, Primaries, mat3_mul, srgb_eotf_f32, working_bt2020_linear_profile,
};
use crate::color::SourceDynamicRange;
use crate::decode::{DecodeLimits, GainMapSkipReason, GainMapStatus, MAX_FINITE_F16, Rendition};
use crate::metadata::ExifBlock;
use crate::units::usize_from_u32;

const FLAG_MULTICHANNEL: u8 = 0x80;
const FLAG_BASE_COLOR_SPACE: u8 = 0x40;

const MAX_CODE: f32 = 65_535.0;
const INTERMEDIATE_LIMIT: f32 = 18_446_744_073_709_551_616.0;
const MAX_ROW_SUM: f64 = 4_294_967_296.0;
const MAX_CONDITION: f64 = 64.0;
const MAX_INVERSE_RESIDUAL: f64 = 1.0 / 65_536.0;

type Reason = GainMapSkipReason;
pub(super) type Mat3 = [[f32; 3]; 3];

/// Per-channel ISO 21496-1 / legacy `hdrgm` parameters.
#[derive(Clone, Copy, Debug)]
pub(super) struct IsoChannel {
    pub(super) gain_min: f32,
    pub(super) gain_max: f32,
    /// `1.0 / gamma`.
    pub(super) exponent: f32,
    pub(super) base_offset: f32,
    pub(super) alternate_offset: f32,
}

impl IsoChannel {
    pub(super) fn validated(
        gain_min: f64,
        gain_max: f64,
        gamma: f64,
        base_offset: f64,
        alternate_offset: f64,
    ) -> Result<Self, Reason> {
        #[expect(clippy::cast_possible_truncation)] // Gains apply in f32 like pixel data.
        let channel = Self {
            gain_min: gain_min as f32,
            gain_max: gain_max as f32,
            exponent: (1.0 / gamma) as f32,
            base_offset: base_offset as f32,
            alternate_offset: alternate_offset as f32,
        };
        let usable = |gain: f32| gain.abs().exp2().is_finite();
        if !gamma.is_finite()
            || gamma <= 0.0
            || !gain_min.is_finite()
            || !gain_max.is_finite()
            || gain_min > gain_max
            || !channel.base_offset.is_finite()
            || !channel.alternate_offset.is_finite()
            || !usable(channel.gain_min)
            || !usable(channel.gain_max)
        {
            return Err(Reason::Malformed);
        }
        Ok(channel)
    }

    /// Whether [`Self::multiplier`] gives the same bits for both channels.
    fn has_gain_of(&self, other: &Self) -> bool {
        let parameters = |channel: &Self| {
            [channel.gain_min, channel.gain_max, channel.exponent].map(f32::to_bits)
        };
        parameters(self) == parameters(other)
    }

    #[inline]
    fn multiplier(&self, sample: f32, weight: f32) -> f32 {
        let mut shaped = sample.clamp(0.0, 1.0);
        // Most files have a gamma of 1, and `powf` is slow and exact for it.
        if self.exponent.to_bits() != 1.0_f32.to_bits() {
            shaped = shaped.powf(self.exponent);
        }
        let log_gain = (self.gain_min + shaped * (self.gain_max - self.gain_min))
            .clamp(self.gain_min, self.gain_max);
        (log_gain * weight).exp2()
    }
}

/// Mathematical reconstruction equation carried by a gain map.
#[derive(Clone, Debug)]
pub(super) enum GainMapEquation {
    /// ISO 21496-1 / Adobe & Google Ultra HDR exponential gain map.
    Iso21496 {
        channels: [IsoChannel; 3],
        base_headroom: f64,
        alternate_headroom: f64,
    },
    /// Apple `urn:com:apple:photo:2020:aux:hdrgainmap` linear gain map:
    /// `hdr = sdr * (1.0 + (headroom - 1.0) * srgb_to_linear(gain_map))`.
    #[cfg_attr(not(any(feature = "heic", test)), allow(dead_code))]
    AppleLinear {
        /// Linear HDR headroom ratio (`> 1.0`, e.g. `4.0` for +2 stops).
        headroom: f32,
    },
}

/// Alternate image color space when `use_base_color_space == false`.
#[derive(Clone, Debug)]
pub(super) enum AlternateColor {
    Primaries(Primaries),
    Icc(Vec<u8>),
}

/// Normalized gain-map metadata shared across JPEG, AVIF, and HEIC.
#[derive(Clone, Debug)]
pub(super) struct GainMapMetadata {
    pub(super) use_base_color_space: bool,
    pub(super) equation: GainMapEquation,
    pub(super) alternate_color: Option<AlternateColor>,
}

impl GainMapMetadata {
    fn base_rendition(&self, base_range: SourceDynamicRange) -> Result<Rendition, Reason> {
        match &self.equation {
            GainMapEquation::Iso21496 {
                base_headroom,
                alternate_headroom,
                ..
            } => match (base_range, alternate_headroom.total_cmp(base_headroom)) {
                (_, Ordering::Equal) => Err(Reason::NoHeadroom),
                (SourceDynamicRange::Sdr, Ordering::Greater) => Ok(Rendition::Sdr),
                (
                    SourceDynamicRange::Pq | SourceDynamicRange::Hlg | SourceDynamicRange::Linear,
                    Ordering::Less,
                ) => Ok(Rendition::Hdr),
                _ => Err(Reason::Unsupported),
            },
            GainMapEquation::AppleLinear { headroom } => {
                if !headroom.is_finite() || *headroom <= 1.0 {
                    return Err(Reason::NoHeadroom);
                }
                if base_range != SourceDynamicRange::Sdr {
                    return Err(Reason::Unsupported);
                }
                Ok(Rendition::Sdr)
            }
        }
    }

    #[expect(clippy::cast_possible_truncation)] // Reported headroom in stops fits f32.
    fn alternate_headroom_stops(&self) -> f32 {
        match &self.equation {
            GainMapEquation::Iso21496 {
                alternate_headroom, ..
            } => *alternate_headroom as f32,
            GainMapEquation::AppleLinear { headroom } => headroom.log2(),
        }
    }
}

/// Decoded gain-map pixel samples normalized to `0..=65_535`.
pub(super) struct GainMapPixels {
    pub(super) width: u32,
    pub(super) height: u32,
    /// `1` for monochrome, `3` for RGB.
    pub(super) channels: u8,
    pub(super) samples: Vec<u16>,
}

impl GainMapPixels {
    pub(super) fn from_u8(
        width: u32,
        height: u32,
        channels: u8,
        data: &[u8],
    ) -> Result<Self, Reason> {
        let count = checked_gain_map_samples(width, height, channels)?;
        if data.len() < count {
            return Err(Reason::Malformed);
        }
        let mut samples = Vec::new();
        samples
            .try_reserve(count)
            .map_err(|_| Reason::OutOfMemory)?;
        samples.extend(data[..count].iter().map(|&v| u16::from(v) * 257));
        Ok(Self {
            width,
            height,
            channels,
            samples,
        })
    }

    pub(super) fn from_u16_bit_depth(
        width: u32,
        height: u32,
        channels: u8,
        data: &[u16],
        bit_depth: u8,
    ) -> Result<Self, Reason> {
        let count = checked_gain_map_samples(width, height, channels)?;
        if data.len() < count || !(1..=16).contains(&bit_depth) {
            return Err(Reason::Malformed);
        }
        let max_val = (1_u32 << bit_depth) - 1;
        let mut samples = Vec::new();
        samples
            .try_reserve(count)
            .map_err(|_| Reason::OutOfMemory)?;
        for &raw in &data[..count] {
            let clamped = u32::from(raw).min(max_val);
            let scaled = if bit_depth == 16 {
                raw
            } else {
                let numer = clamped * 65_535 + max_val / 2;
                u16::try_from(numer / max_val).unwrap_or(u16::MAX)
            };
            samples.push(scaled);
        }
        Ok(Self {
            width,
            height,
            channels,
            samples,
        })
    }

    #[cfg_attr(not(any(feature = "heic", test)), allow(dead_code))]
    pub(super) fn apply_orientation(self, orientation: Orientation) -> Result<Self, Reason> {
        if orientation == Orientation::Identity {
            return Ok(self);
        }
        let (out_w, out_h) = orientation.oriented_dimensions(self.width, self.height);
        let channels = usize::from(self.channels);
        let src_w = usize_from_u32(self.width);
        let dst_width = usize_from_u32(out_w);
        let dst_height = usize_from_u32(out_h);
        let total = checked_gain_map_samples(out_w, out_h, self.channels)?;
        let mut out = Vec::new();
        out.try_reserve(total).map_err(|_| Reason::OutOfMemory)?;
        for dy in 0..dst_height {
            for dx in 0..dst_width {
                let (sx, sy) = orientation.source_coords(dx, dy, dst_width, dst_height);
                let src_offset = (sy * src_w + sx) * channels;
                out.extend_from_slice(&self.samples[src_offset..src_offset + channels]);
            }
        }
        Ok(Self {
            width: out_w,
            height: out_h,
            channels: self.channels,
            samples: out,
        })
    }
}

fn checked_gain_map_samples(width: u32, height: u32, channels: u8) -> Result<usize, Reason> {
    if width == 0 || height == 0 || !matches!(channels, 1 | 3) {
        return Err(Reason::Malformed);
    }
    usize_from_u32(width)
        .checked_mul(usize_from_u32(height))
        .and_then(|pixels| pixels.checked_mul(usize::from(channels)))
        .ok_or(Reason::TooLarge)
}

/// Deferred gain-map decode callback; only invoked if `rendition()` asks for
/// the reconstructed image. The samples may take the first argument, which is what the
/// conversion of the base image leaves for them and which [`prepare`] checks as well.
/// Decoding them happens before that and may take the second one, which is what the pixels
/// and the profile of the base image leave.
pub(super) type GainMapDecoder<'a> =
    Box<dyn FnOnce(usize, DecodeLimits) -> Result<GainMapPixels, Reason> + Send + Sync + 'a>;

/// Gain-map payload attached to [`super::pipeline::RawImage`].
pub(super) enum GainMapCandidate<'a> {
    Deferred {
        metadata: GainMapMetadata,
        decode: GainMapDecoder<'a>,
    },
    Skipped(Reason),
}

/// Color-space routing between linear base space, linear gain-map application
/// space, and canonical linear BT.2020/D65.
#[derive(Clone, Debug)]
pub(super) struct ApplicationSpace {
    /// Linear base -> linear application space (`None` when application space
    /// is already linear base space, or when CMS already outputs linear
    /// application space).
    pub(super) base_to_app: Option<Mat3>,
    /// Linear application space -> linear BT.2020/D65 (`None` when application
    /// space is already linear BT.2020/D65).
    pub(super) app_to_bt2020: Option<Mat3>,
    /// For `ColorSpec::Icc`, the linear application-space profile that `moxcms`
    /// should target directly (instead of targeting BT.2020 before gain map).
    pub(super) cms_target_profile: Option<ColorProfile>,
}

/// Ready-to-apply gain map plus its application-space color routing.
pub(super) struct PreparedGainMap {
    pixels: GainMapPixels,
    equation: GainMapEquation,
    weight: f32,
    /// Every channel of a pixel has the same gain, which is slow to compute.
    shared_gain: bool,
    pub(super) reconstructs_sdr: bool,
    pub(super) space: ApplicationSpace,
}

impl PreparedGainMap {
    /// Applies the gain map to a single linear pixel at unoriented base
    /// coordinates `(sx, sy)` inside `(base_w, base_h)`, then converts from
    /// linear application space to linear BT.2020/D65.
    #[inline]
    pub(super) fn apply_pixel(
        &self,
        mut rgb: [f32; 3],
        sx: usize,
        sy: usize,
        base_w: usize,
        base_h: usize,
    ) -> [f32; 3] {
        if let Some(matrix) = &self.space.base_to_app {
            rgb = multiply(matrix, rgb);
        }
        let sampled = self.sample(sx, sy, base_w, base_h);
        match &self.equation {
            GainMapEquation::Iso21496 { channels, .. } => {
                let shared_gain = self
                    .shared_gain
                    .then(|| channels[0].multiplier(sampled[0], self.weight));
                for (index, value) in rgb.iter_mut().enumerate() {
                    let channel = &channels[index];
                    let gain = shared_gain
                        .unwrap_or_else(|| channel.multiplier(sampled[index], self.weight));
                    let shifted = (*value + channel.base_offset)
                        .clamp(-INTERMEDIATE_LIMIT, INTERMEDIATE_LIMIT);
                    let scaled = (shifted * gain).clamp(-INTERMEDIATE_LIMIT, INTERMEDIATE_LIMIT);
                    *value = (scaled - channel.alternate_offset)
                        .clamp(-INTERMEDIATE_LIMIT, INTERMEDIATE_LIMIT);
                }
            }
            GainMapEquation::AppleLinear { headroom } => {
                // Apple HDR gain map uses sRGB-encoded monochrome gain samples
                // linearized into a linear boost multiplier in base primaries.
                let gain_linear = srgb_eotf_f32(sampled[0].clamp(0.0, 1.0)).clamp(0.0, 1.0);
                let multiplier = 1.0 + (*headroom - 1.0) * gain_linear;
                for value in &mut rgb {
                    *value = (*value * multiplier).clamp(-INTERMEDIATE_LIMIT, INTERMEDIATE_LIMIT);
                }
            }
        }
        if let Some(matrix) = &self.space.app_to_bt2020 {
            rgb = multiply(matrix, rgb);
        }
        // Match `src/decode/gain_map.rs`: clamp reconstructed output to canonical
        // f16 range so extreme gain metadata never aborts the whole decode.
        rgb.map(|value| value.clamp(-MAX_FINITE_F16, MAX_FINITE_F16))
    }

    #[inline]
    fn sample(&self, sx: usize, sy: usize, base_w: usize, base_h: usize) -> [f32; 3] {
        let map_w = usize_from_u32(self.pixels.width);
        let map_h = usize_from_u32(self.pixels.height);
        if map_w == base_w && map_h == base_h {
            return self.pixel(sx, sy, map_w);
        }
        let (x0, x1, tx) = resample_axis(sx, base_w, map_w);
        let (y0, y1, ty) = resample_axis(sy, base_h, map_h);
        let top = lerp_rgb(self.pixel(x0, y0, map_w), self.pixel(x1, y0, map_w), tx);
        let bottom = lerp_rgb(self.pixel(x0, y1, map_w), self.pixel(x1, y1, map_w), tx);
        lerp_rgb(top, bottom, ty)
    }

    #[inline]
    fn pixel(&self, x: usize, y: usize, width: usize) -> [f32; 3] {
        if self.pixels.channels == 1 {
            let value = f32::from(self.pixels.samples[y * width + x]) / MAX_CODE;
            [value, value, value]
        } else {
            let offset = (y * width + x) * 3;
            [
                f32::from(self.pixels.samples[offset]) / MAX_CODE,
                f32::from(self.pixels.samples[offset + 1]) / MAX_CODE,
                f32::from(self.pixels.samples[offset + 2]) / MAX_CODE,
            ]
        }
    }
}

/// Validates a gain-map candidate and decodes it only when `rendition()` asks
/// for the reconstructed image. Reads `rendition()` at most once, after every
/// rendition-independent validation succeeds. `budget` is asked only then.
pub(super) fn prepare(
    candidate: Option<GainMapCandidate<'_>>,
    base_color: &ColorSpec,
    base_dynamic_range: SourceDynamicRange,
    is_gray_or_cmyk: bool,
    budget: impl FnOnce(&ApplicationSpace) -> usize,
    limits: DecodeLimits,
    rendition: &dyn Fn() -> Rendition,
) -> (Option<PreparedGainMap>, Option<GainMapStatus>) {
    let Some(candidate) = candidate else {
        return (None, None);
    };
    let (metadata, decode) = match candidate {
        GainMapCandidate::Skipped(reason) => {
            return (None, Some(GainMapStatus::NotApplied(reason)));
        }
        GainMapCandidate::Deferred { metadata, decode } => (metadata, decode),
    };
    match prepare_inner(
        metadata,
        decode,
        base_color,
        base_dynamic_range,
        is_gray_or_cmyk,
        budget,
        limits,
        rendition,
    ) {
        Ok((prepared, status)) => (prepared, Some(status)),
        Err(reason) => (None, Some(GainMapStatus::NotApplied(reason))),
    }
}

#[expect(clippy::too_many_arguments)]
fn prepare_inner(
    mut metadata: GainMapMetadata,
    decode: GainMapDecoder<'_>,
    base_color: &ColorSpec,
    base_dynamic_range: SourceDynamicRange,
    is_gray_or_cmyk: bool,
    budget: impl FnOnce(&ApplicationSpace) -> usize,
    limits: DecodeLimits,
    rendition: &dyn Fn() -> Rendition,
) -> Result<(Option<PreparedGainMap>, GainMapStatus), Reason> {
    if is_gray_or_cmyk {
        return Err(Reason::UnsupportedProfile);
    }
    let base_rendition = metadata.base_rendition(base_dynamic_range)?;
    let alternate = metadata.alternate_color.take();
    let alternate = alternate
        .filter(|_| !metadata.use_base_color_space)
        .map(resolve_hdr_alternate)
        .transpose()?;
    let space = resolve_application_space(
        base_color,
        metadata.use_base_color_space,
        alternate.as_ref(),
    )?;
    if rendition() == base_rendition {
        return Ok((
            None,
            GainMapStatus::Available {
                base: base_rendition,
            },
        ));
    }
    // It can hold a profile, which `limits` does not count.
    drop(alternate);
    let budget = budget(&space);
    let pixels = decode(budget, limits)?;
    let storage_bytes = pixels
        .samples
        .len()
        .checked_mul(size_of::<u16>())
        .ok_or(Reason::TooLarge)?;
    if storage_bytes > budget {
        return Err(Reason::TooLarge);
    }
    let headroom_stops = metadata.alternate_headroom_stops();
    let reconstructs_sdr = matches!(
        metadata.equation,
        GainMapEquation::Iso21496 {
            alternate_headroom,
            ..
        } if alternate_headroom == 0.0
    );
    let weight = match base_rendition {
        Rendition::Sdr => 1.0,
        Rendition::Hdr => -1.0,
    };
    let shared_gain = pixels.channels == 1
        && matches!(
            &metadata.equation,
            GainMapEquation::Iso21496 { channels: [red, green, blue], .. }
                if red.has_gain_of(green) && red.has_gain_of(blue)
        );
    let prepared = PreparedGainMap {
        pixels,
        equation: metadata.equation,
        weight,
        shared_gain,
        reconstructs_sdr,
        space,
    };
    Ok((
        Some(prepared),
        GainMapStatus::Applied {
            base: base_rendition,
            headroom_stops,
        },
    ))
}

/// Replaces a PQ or HLG profile, which often has only LUTs, by the primaries that
/// its `cicp` tag declares. Gains need nothing else of it.
fn resolve_hdr_alternate(alternate: AlternateColor) -> Result<AlternateColor, Reason> {
    let AlternateColor::Icc(icc) = alternate else {
        return Ok(alternate);
    };
    match ColorSpec::from_icc(icc, true) {
        Ok((ColorSpec::Enumerated { primaries, .. }, _)) => {
            Ok(AlternateColor::Primaries(primaries))
        }
        Ok((ColorSpec::Icc(icc), _)) => Ok(AlternateColor::Icc(icc)),
        Ok(_) | Err(_) => Err(Reason::UnsupportedProfile),
    }
}

fn resolve_application_space(
    base_color: &ColorSpec,
    use_base_color_space: bool,
    alternate: Option<&AlternateColor>,
) -> Result<ApplicationSpace, Reason> {
    match base_color {
        ColorSpec::Enumerated { primaries, .. } => {
            if use_base_color_space {
                let app_to_bt2020 = primaries_to_bt2020_checked(*primaries)?;
                return Ok(ApplicationSpace {
                    base_to_app: None,
                    app_to_bt2020,
                    cms_target_profile: None,
                });
            }
            let Some(alt) = alternate else {
                let app_to_bt2020 = primaries_to_bt2020_checked(*primaries)?;
                return Ok(ApplicationSpace {
                    base_to_app: None,
                    app_to_bt2020,
                    cms_target_profile: None,
                });
            };
            match alt {
                AlternateColor::Primaries(alt_primaries) => {
                    let base_to_bt = primaries_to_bt2020_f64(*primaries)?;
                    let alt_to_bt = primaries_to_bt2020_f64(*alt_primaries)?;
                    let bt_to_alt = inverse_f64(&alt_to_bt).ok_or(Reason::UnsupportedProfile)?;
                    let base_to_app_f64 = mat3_mul(bt_to_alt, base_to_bt);
                    let base_to_app = if is_identity_f64(&base_to_app_f64) {
                        None
                    } else {
                        Some(validate_and_narrow_matrix(base_to_app_f64)?)
                    };
                    let app_to_bt2020 = primaries_to_bt2020_checked(*alt_primaries)?;
                    Ok(ApplicationSpace {
                        base_to_app,
                        app_to_bt2020,
                        cms_target_profile: None,
                    })
                }
                AlternateColor::Icc(alt_icc) => {
                    let alt_linear = linear_rgb_profile_from_icc(alt_icc)?;
                    let alt_to_bt_f64 = probe_profile_to_bt2020(&alt_linear)?;
                    let bt_to_alt =
                        inverse_f64(&alt_to_bt_f64).ok_or(Reason::UnsupportedProfile)?;
                    let base_to_bt = primaries_to_bt2020_f64(*primaries)?;
                    let base_to_app =
                        Some(validate_and_narrow_matrix(mat3_mul(bt_to_alt, base_to_bt))?);
                    let app_to_bt2020 = Some(validate_and_narrow_matrix(alt_to_bt_f64)?);
                    Ok(ApplicationSpace {
                        base_to_app,
                        app_to_bt2020,
                        cms_target_profile: None,
                    })
                }
            }
        }
        ColorSpec::Icc(base_icc) => {
            let linear_app = match (use_base_color_space, alternate) {
                (true, _) | (false, None) => linear_rgb_profile_from_icc(base_icc)?,
                (false, Some(AlternateColor::Primaries(alt_primaries))) => {
                    let base_linear = linear_rgb_profile_from_icc(base_icc)?;
                    let base_to_bt = probe_profile_to_bt2020(&base_linear)?;
                    let alt_to_bt = primaries_to_bt2020_f64(*alt_primaries)?;
                    let bt_to_alt = inverse_f64(&alt_to_bt).ok_or(Reason::UnsupportedProfile)?;
                    let base_to_app =
                        Some(validate_and_narrow_matrix(mat3_mul(bt_to_alt, base_to_bt))?);
                    let app_to_bt2020 = primaries_to_bt2020_checked(*alt_primaries)?;
                    return Ok(ApplicationSpace {
                        base_to_app,
                        app_to_bt2020,
                        cms_target_profile: Some(base_linear),
                    });
                }
                (false, Some(AlternateColor::Icc(alt_icc))) => {
                    linear_rgb_profile_from_icc(alt_icc)?
                }
            };
            let app_to_bt_f64 = probe_profile_to_bt2020(&linear_app)?;
            let app_to_bt2020 = if is_identity_f64(&app_to_bt_f64) {
                None
            } else {
                Some(validate_and_narrow_matrix(app_to_bt_f64)?)
            };
            Ok(ApplicationSpace {
                base_to_app: None,
                app_to_bt2020,
                cms_target_profile: Some(linear_app),
            })
        }
        ColorSpec::XyzLinear { .. } | ColorSpec::CicpFallback { .. } => {
            Err(Reason::UnsupportedProfile)
        }
    }
}

fn linear_rgb_profile_from_icc(bytes: &[u8]) -> Result<ColorProfile, Reason> {
    let profile = ColorProfile::new_from_slice(bytes).map_err(|_| Reason::UnsupportedProfile)?;
    if profile.color_space != DataColorSpace::Rgb
        || profile.lut_a_to_b_perceptual.is_some()
        || profile.lut_a_to_b_colorimetric.is_some()
        || profile.lut_a_to_b_saturation.is_some()
        || profile.lut_b_to_a_perceptual.is_some()
        || profile.lut_b_to_a_colorimetric.is_some()
        || profile.lut_b_to_a_saturation.is_some()
    {
        return Err(Reason::UnsupportedProfile);
    }
    let mut linear = profile;
    // Empty `curv` LUT is ICC's identity linear TRC (`ToneCurveEvaluatorLinear`
    // in moxcms), preserving negative out-of-gamut values without clamping.
    let identity = Some(ToneReprCurve::Lut(Vec::new()));
    linear.red_trc.clone_from(&identity);
    linear.green_trc.clone_from(&identity);
    linear.blue_trc = identity;
    linear.cicp = None;
    Ok(linear)
}

fn probe_profile_to_bt2020(linear_source: &ColorProfile) -> Result<[[f64; 3]; 3], Reason> {
    let target = working_bt2020_linear_profile();
    let transform = linear_source
        .create_transform_f32(
            Layout::Rgb,
            &target,
            Layout::Rgb,
            TransformOptions {
                rendering_intent: moxcms::RenderingIntent::RelativeColorimetric,
                prefer_fixed_point: false,
                allow_extended_range_rgb_xyz: true,
                ..Default::default()
            },
        )
        .map_err(|_| Reason::UnsupportedProfile)?;
    let mut columns = [0.0_f32; 9];
    transform
        .transform(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], &mut columns)
        .map_err(|_| Reason::UnsupportedProfile)?;
    Ok(std::array::from_fn(|row| {
        std::array::from_fn(|col| f64::from(columns[col * 3 + row]))
    }))
}

fn primaries_to_bt2020_f64(primaries: Primaries) -> Result<[[f64; 3]; 3], Reason> {
    if primaries.is_bt2020_d65() {
        return Ok([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    }
    let mat = primaries
        .to_bt2020_matrix()
        .map_err(|_| Reason::UnsupportedProfile)?
        .unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    Ok(mat.map(|row| row.map(f64::from)))
}

fn primaries_to_bt2020_checked(primaries: Primaries) -> Result<Option<Mat3>, Reason> {
    if primaries.is_bt2020_d65() {
        return Ok(None);
    }
    let mat = primaries_to_bt2020_f64(primaries)?;
    validate_and_narrow_matrix(mat).map(Some)
}

#[expect(clippy::cast_possible_truncation)] // Validated immediately below on the stored f32 matrix.
fn validate_and_narrow_matrix(from: [[f64; 3]; 3]) -> Result<Mat3, Reason> {
    let inv = inverse_f64(&from).ok_or(Reason::UnsupportedProfile)?;
    let narrow = |m: [[f64; 3]; 3]| m.map(|row| row.map(|v| v as f32));
    let forward = narrow(from);
    let backward = narrow(inv);
    let n0 = row_sum_norm(&forward);
    let n1 = row_sum_norm(&backward);
    if n0 <= MAX_ROW_SUM
        && n1 <= MAX_ROW_SUM
        && n0 * n1 <= MAX_CONDITION
        && inverse_residual(&forward, &backward) <= MAX_INVERSE_RESIDUAL
        && inverse_residual(&backward, &forward) <= MAX_INVERSE_RESIDUAL
    {
        Ok(forward)
    } else {
        Err(Reason::UnsupportedProfile)
    }
}

fn is_identity_f64(matrix: &[[f64; 3]; 3]) -> bool {
    (0..3).all(|row| {
        (0..3).all(|col| {
            let expected = if row == col { 1.0 } else { 0.0 };
            (matrix[row][col] - expected).abs() <= 1.0e-5
        })
    })
}

#[expect(clippy::many_single_char_names)]
fn inverse_f64(matrix: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let [[a, b, c], [d, e, f], [g, h, i]] = *matrix;
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if det == 0.0 || !det.is_finite() {
        return None;
    }
    let inv = [
        [e * i - f * h, c * h - b * i, b * f - c * e],
        [f * g - d * i, a * i - c * g, c * d - a * f],
        [d * h - e * g, b * g - a * h, a * e - b * d],
    ]
    .map(|row| row.map(|v| v / det));
    inv.as_flattened()
        .iter()
        .all(|v| v.is_finite())
        .then_some(inv)
}

fn row_sum_norm(matrix: &Mat3) -> f64 {
    matrix
        .iter()
        .map(|row| row.iter().map(|v| f64::from(v.abs())).sum::<f64>())
        .fold(
            0.0,
            |acc, sum| {
                if sum > acc || sum.is_nan() { sum } else { acc }
            },
        )
}

fn inverse_residual(left: &Mat3, right: &Mat3) -> f64 {
    (0..3)
        .map(|row| {
            (0..3)
                .map(|col| {
                    let sum: f64 = (0..3)
                        .map(|k| f64::from(left[row][k]) * f64::from(right[k][col]))
                        .sum();
                    (sum - f64::from(u8::from(row == col))).abs()
                })
                .sum::<f64>()
        })
        .fold(0.0, f64::max)
}

#[inline]
fn multiply(matrix: &Mat3, vector: [f32; 3]) -> [f32; 3] {
    matrix.map(|row| row[0] * vector[0] + row[1] * vector[1] + row[2] * vector[2])
}

#[inline]
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)] // Pixel coordinates fit exact f64 range and clamped positions are non-negative.
fn resample_axis(coord: usize, base_len: usize, map_len: usize) -> (usize, usize, f32) {
    if map_len <= 1 || base_len == 0 {
        return (0, 0, 0.0);
    }
    let pos = (coord as f64 + 0.5) * (map_len as f64 / base_len as f64) - 0.5;
    let clamped = pos.clamp(0.0, (map_len - 1) as f64);
    let low = clamped as usize; // Rounds down.
    let high = (low + 1).min(map_len - 1);
    let frac = (clamped - low as f64) as f32;
    (low, high, frac)
}

#[inline]
fn lerp_rgb(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

// ---------------------------------------------------------------------------
// ISO 21496-1 v0 binary metadata parser (JPEG APP2 & ISOBMFF `tmap`)
// ---------------------------------------------------------------------------

struct BinaryReader<'a>(&'a [u8]);

impl<'a> BinaryReader<'a> {
    fn take(&mut self, count: usize) -> Result<&'a [u8], Reason> {
        let (head, tail) = self.0.split_at_checked(count).ok_or(Reason::Malformed)?;
        self.0 = tail;
        Ok(head)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], Reason> {
        Ok(self.take(N)?.try_into().expect("length checked"))
    }

    fn u8(&mut self) -> Result<u8, Reason> {
        Ok(self.array::<1>()?[0])
    }

    fn u16(&mut self) -> Result<u16, Reason> {
        Ok(u16::from_be_bytes(self.array()?))
    }

    fn u32(&mut self) -> Result<u32, Reason> {
        Ok(u32::from_be_bytes(self.array()?))
    }

    fn ratio(&mut self, signed: bool) -> Result<f64, Reason> {
        let numer_raw = self.u32()?;
        let numer = if signed {
            f64::from(numer_raw.cast_signed())
        } else {
            f64::from(numer_raw)
        };
        match self.u32()? {
            0 => Err(Reason::Malformed),
            denom => Ok(numer / f64::from(denom)),
        }
    }
}

/// Parses an ISO 21496-1 v0 metadata block (starting at `minimum_version: u16`),
/// as stored in JPEG APP2 `urn:iso:std:iso:ts:21496:-1\0` segments.
pub(super) fn parse_iso21496_metadata(
    bytes: &[u8],
    alternate_color: Option<AlternateColor>,
) -> Result<GainMapMetadata, Reason> {
    let mut reader = BinaryReader(bytes);
    let minimum_version = reader.u16()?;
    let _writer_version = reader.u16()?;
    let flags = reader.u8()?;
    if minimum_version != 0 || flags & !(FLAG_MULTICHANNEL | FLAG_BASE_COLOR_SPACE) != 0 {
        return Err(Reason::Unsupported);
    }
    let base_headroom = reader.ratio(false)?;
    let alternate_headroom = reader.ratio(false)?;
    let first = parse_iso_channel(&mut reader)?;
    let channels = if flags & FLAG_MULTICHANNEL == 0 {
        [first; 3]
    } else {
        [
            first,
            parse_iso_channel(&mut reader)?,
            parse_iso_channel(&mut reader)?,
        ]
    };
    Ok(GainMapMetadata {
        use_base_color_space: flags & FLAG_BASE_COLOR_SPACE != 0,
        equation: GainMapEquation::Iso21496 {
            channels,
            base_headroom,
            alternate_headroom,
        },
        alternate_color,
    })
}

/// Parses an ISO 21496-1 `tmap` derived-item payload (leading `version: u8 = 0`
/// followed by `minimum_version: u16`, ...).
pub(super) fn parse_tmap_payload(
    bytes: &[u8],
    alternate_color: Option<AlternateColor>,
) -> Result<GainMapMetadata, Reason> {
    let mut reader = BinaryReader(bytes);
    let version = reader.u8()?;
    if version != 0 {
        return Err(Reason::Unsupported);
    }
    parse_iso21496_metadata(reader.0, alternate_color)
}

fn parse_iso_channel(reader: &mut BinaryReader<'_>) -> Result<IsoChannel, Reason> {
    let gain_min = reader.ratio(true)?;
    let gain_max = reader.ratio(true)?;
    let gamma = reader.ratio(false)?;
    let base_offset = reader.ratio(true)?;
    let alternate_offset = reader.ratio(true)?;
    IsoChannel::validated(gain_min, gain_max, gamma, base_offset, alternate_offset)
}

// ---------------------------------------------------------------------------
// Legacy Google / Adobe Ultra HDR `hdrgm:*` XMP parser
// ---------------------------------------------------------------------------

#[derive(Default)]
struct HdrgmAccumulator {
    present: bool,
    version: Option<String>,
    gain_map_min: Option<Vec<f64>>,
    gain_map_max: Option<Vec<f64>>,
    gamma: Option<Vec<f64>>,
    offset_sdr: Option<Vec<f64>>,
    offset_hdr: Option<Vec<f64>>,
    hdr_capacity_min: Option<f64>,
    hdr_capacity_max: Option<f64>,
    base_rendition_is_hdr: Option<bool>,
}

const HDRGM_NAMESPACE: &str = "http://ns.adobe.com/hdr-gain-map/1.0/";

/// Parses Adobe/Google `hdrgm:*` gain-map metadata from an XMP packet.
/// Returns `Ok(None)` when the XMP does not contain any `hdrgm` properties.
pub(super) fn parse_hdrgm_xmp(xmp_bytes: &[u8]) -> Result<Option<GainMapMetadata>, Reason> {
    let xml = std::str::from_utf8(xmp_bytes).map_err(|_| Reason::Malformed)?;
    let mut reader = XmlReader::from_str(xml);
    reader.config_mut().trim_text(true);
    let mut acc = HdrgmAccumulator::default();
    let mut current_field: Option<&'static str> = None;
    let mut collecting_li = false;
    let mut li_values: Vec<f64> = Vec::new();
    let mut hdrgm_prefixes: Vec<String> = vec!["hdrgm".to_owned()];

    loop {
        match reader.read_event() {
            Ok(XmlEvent::Start(event)) => {
                collect_hdrgm_prefixes(&event, &mut hdrgm_prefixes)?;
                collect_hdrgm_attributes(&event, &hdrgm_prefixes, &mut acc)?;
                let name = event.name();
                let raw_name = name.as_ref();
                let local = local_name(raw_name);
                if is_hdrgm_element(raw_name, &hdrgm_prefixes) {
                    if let Some(field) = hdrgm_field_name(local) {
                        acc.present = true;
                        current_field = Some(field);
                        li_values.clear();
                    }
                } else if current_field.is_some() && local == "li" {
                    collecting_li = true;
                }
            }
            Ok(XmlEvent::Empty(event)) => {
                collect_hdrgm_prefixes(&event, &mut hdrgm_prefixes)?;
                collect_hdrgm_attributes(&event, &hdrgm_prefixes, &mut acc)?;
            }
            Ok(XmlEvent::Text(event)) => {
                if let Some(field) = current_field {
                    let text = unescape(&event).map_err(|_| Reason::Malformed)?;
                    let trimmed = text.trim();
                    if !trimmed.is_empty() {
                        if collecting_li {
                            li_values.push(parse_f64_strict(trimmed)?);
                        } else {
                            apply_hdrgm_scalar(&mut acc, field, trimmed)?;
                        }
                    }
                }
            }
            Ok(XmlEvent::End(event)) => {
                let name = event.name();
                let local = local_name(name.as_ref());
                if local == "li" {
                    collecting_li = false;
                } else if let Some(field) = current_field
                    && hdrgm_field_name(local) == Some(field)
                {
                    if !li_values.is_empty() {
                        apply_hdrgm_seq(&mut acc, field, &li_values)?;
                        li_values.clear();
                    }
                    current_field = None;
                }
            }
            Ok(XmlEvent::Eof) => break,
            Err(_) => return Err(Reason::Malformed),
            _ => {}
        }
    }

    if !acc.present {
        return Ok(None);
    }
    build_hdrgm_metadata(&acc).map(Some)
}

fn build_hdrgm_metadata(acc: &HdrgmAccumulator) -> Result<GainMapMetadata, Reason> {
    if let Some(version) = acc.version.as_deref()
        && version != "1.0"
    {
        return Err(Reason::Unsupported);
    }
    let gain_max = expand_three(acc.gain_map_max.as_deref().ok_or(Reason::Malformed)?)?;
    let gain_min = match acc.gain_map_min.as_deref() {
        Some(values) => expand_three(values)?,
        None => [0.0; 3],
    };
    let gamma = match acc.gamma.as_deref() {
        Some(values) => expand_three(values)?,
        None => [1.0; 3],
    };
    let sdr_offsets = match acc.offset_sdr.as_deref() {
        Some(values) => expand_three(values)?,
        None => [1.0 / 64.0; 3],
    };
    let hdr_offsets = match acc.offset_hdr.as_deref() {
        Some(values) => expand_three(values)?,
        None => [1.0 / 64.0; 3],
    };
    let capacity_min = acc.hdr_capacity_min.unwrap_or(0.0);
    let capacity_max = acc.hdr_capacity_max.ok_or(Reason::Malformed)?;
    if !capacity_min.is_finite()
        || !capacity_max.is_finite()
        || capacity_min < 0.0
        || capacity_max <= capacity_min
        || sdr_offsets
            .iter()
            .chain(&hdr_offsets)
            .any(|&offset| offset < 0.0)
    {
        return Err(Reason::Malformed);
    }
    let base_is_hdr = acc.base_rendition_is_hdr.unwrap_or(false);
    let (base_headroom, alternate_headroom, base_offsets, alt_offsets) = if base_is_hdr {
        (capacity_max, capacity_min, hdr_offsets, sdr_offsets)
    } else {
        (capacity_min, capacity_max, sdr_offsets, hdr_offsets)
    };
    let channels = [
        IsoChannel::validated(
            gain_min[0],
            gain_max[0],
            gamma[0],
            base_offsets[0],
            alt_offsets[0],
        )?,
        IsoChannel::validated(
            gain_min[1],
            gain_max[1],
            gamma[1],
            base_offsets[1],
            alt_offsets[1],
        )?,
        IsoChannel::validated(
            gain_min[2],
            gain_max[2],
            gamma[2],
            base_offsets[2],
            alt_offsets[2],
        )?,
    ];
    Ok(GainMapMetadata {
        use_base_color_space: true,
        equation: GainMapEquation::Iso21496 {
            channels,
            base_headroom,
            alternate_headroom,
        },
        alternate_color: None,
    })
}

fn collect_hdrgm_prefixes(
    event: &BytesStart<'_>,
    prefixes: &mut Vec<String>,
) -> Result<(), Reason> {
    for attr in event.attributes() {
        let attr = attr.map_err(|_| Reason::Malformed)?;
        if let Some(prefix) = attr.key.as_ref().strip_prefix("xmlns:")
            && !prefix.is_empty()
        {
            let value = unescape(&attr.value).map_err(|_| Reason::Malformed)?;
            if value.trim() == HDRGM_NAMESPACE && !prefixes.iter().any(|p| p == prefix) {
                prefixes.push(prefix.to_owned());
            }
        }
    }
    Ok(())
}

fn collect_hdrgm_attributes(
    event: &BytesStart<'_>,
    prefixes: &[String],
    acc: &mut HdrgmAccumulator,
) -> Result<(), Reason> {
    for attr in event.attributes() {
        let attr = attr.map_err(|_| Reason::Malformed)?;
        let raw_key = attr.key.as_ref();
        if !is_hdrgm_element(raw_key, prefixes) {
            continue;
        }
        let local = local_name(raw_key);
        if let Some(field) = hdrgm_field_name(local) {
            let value = unescape(&attr.value).map_err(|_| Reason::Malformed)?;
            acc.present = true;
            apply_hdrgm_scalar(acc, field, value.trim())?;
        }
    }
    Ok(())
}

fn is_hdrgm_element(raw: &str, prefixes: &[String]) -> bool {
    raw.split_once(':')
        .is_some_and(|(prefix, _)| prefixes.iter().any(|p| p == prefix))
}

pub(super) fn local_name(raw: &str) -> &str {
    raw.rsplit(':').next().unwrap_or(raw)
}

fn hdrgm_field_name(local: &str) -> Option<&'static str> {
    match local {
        "Version" => Some("Version"),
        "GainMapMin" => Some("GainMapMin"),
        "GainMapMax" => Some("GainMapMax"),
        "Gamma" => Some("Gamma"),
        "OffsetSDR" => Some("OffsetSDR"),
        "OffsetHDR" => Some("OffsetHDR"),
        "HDRCapacityMin" => Some("HDRCapacityMin"),
        "HDRCapacityMax" => Some("HDRCapacityMax"),
        "BaseRenditionIsHDR" => Some("BaseRenditionIsHDR"),
        _ => None,
    }
}

fn apply_hdrgm_scalar(acc: &mut HdrgmAccumulator, field: &str, value: &str) -> Result<(), Reason> {
    match field {
        "Version" => acc.version = Some(value.to_owned()),
        "GainMapMin" => acc.gain_map_min = Some(vec![parse_f64_strict(value)?]),
        "GainMapMax" => acc.gain_map_max = Some(vec![parse_f64_strict(value)?]),
        "Gamma" => acc.gamma = Some(vec![parse_f64_strict(value)?]),
        "OffsetSDR" => acc.offset_sdr = Some(vec![parse_f64_strict(value)?]),
        "OffsetHDR" => acc.offset_hdr = Some(vec![parse_f64_strict(value)?]),
        "HDRCapacityMin" => acc.hdr_capacity_min = Some(parse_f64_strict(value)?),
        "HDRCapacityMax" => acc.hdr_capacity_max = Some(parse_f64_strict(value)?),
        "BaseRenditionIsHDR" => {
            acc.base_rendition_is_hdr = Some(parse_xmp_bool(value)?);
        }
        _ => {}
    }
    Ok(())
}

fn apply_hdrgm_seq(acc: &mut HdrgmAccumulator, field: &str, values: &[f64]) -> Result<(), Reason> {
    match field {
        "GainMapMin" => acc.gain_map_min = Some(values.to_vec()),
        "GainMapMax" => acc.gain_map_max = Some(values.to_vec()),
        "Gamma" => acc.gamma = Some(values.to_vec()),
        "OffsetSDR" => acc.offset_sdr = Some(values.to_vec()),
        "OffsetHDR" => acc.offset_hdr = Some(values.to_vec()),
        _ => return Err(Reason::Malformed),
    }
    Ok(())
}

fn parse_f64_strict(text: &str) -> Result<f64, Reason> {
    let value: f64 = text.parse().map_err(|_| Reason::Malformed)?;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(Reason::Malformed)
    }
}

fn parse_xmp_bool(text: &str) -> Result<bool, Reason> {
    if text.eq_ignore_ascii_case("true") {
        Ok(true)
    } else if text.eq_ignore_ascii_case("false") {
        Ok(false)
    } else {
        Err(Reason::Malformed)
    }
}

fn expand_three(values: &[f64]) -> Result<[f64; 3], Reason> {
    match values {
        [single] => Ok([*single; 3]),
        [r, g, b] => Ok([*r, *g, *b]),
        _ => Err(Reason::Malformed),
    }
}

// ---------------------------------------------------------------------------
// Apple HDR gain-map headroom parser (XMP + Apple MakerNote tags 33 & 48)
// ---------------------------------------------------------------------------

/// Resolves Apple's linear HDR headroom multiplier (`> 1.0`) from auxiliary or
/// primary XMP (`HDRGainMapHeadroom`) with fallback to EXIF Apple `MakerNote`
/// tags 33 & 48.
#[cfg_attr(not(any(feature = "heic", test)), allow(dead_code))]
pub(super) fn parse_apple_hdr_headroom(
    aux_xmp: Option<&[u8]>,
    primary_xmp: Option<&[u8]>,
    exif_tiff: Option<&[u8]>,
) -> Option<f32> {
    for xmp in [aux_xmp, primary_xmp].into_iter().flatten() {
        if let Some(headroom) = parse_apple_xmp_headroom(xmp) {
            return Some(headroom);
        }
    }
    let exif_tiff = exif_tiff?;
    let makernote = extract_exif_makernote(exif_tiff)?;
    parse_apple_makernote_headroom(makernote)
}

#[cfg_attr(not(any(feature = "heic", test)), allow(dead_code))]
pub(super) fn parse_apple_xmp_headroom(xmp_bytes: &[u8]) -> Option<f32> {
    let xml = std::str::from_utf8(xmp_bytes).ok()?;
    let mut reader = XmlReader::from_str(xml);
    reader.config_mut().trim_text(true);
    let mut in_headroom = false;
    loop {
        match reader.read_event() {
            Ok(XmlEvent::Start(event)) => {
                if let Some(value) = find_apple_headroom_attr(&event) {
                    return Some(value);
                }
                in_headroom = local_name(event.name().as_ref()) == "HDRGainMapHeadroom";
            }
            Ok(XmlEvent::Empty(event)) => {
                if let Some(value) = find_apple_headroom_attr(&event) {
                    return Some(value);
                }
            }
            Ok(XmlEvent::Text(event)) if in_headroom => {
                let text = unescape(&event).ok()?;
                if let Some(value) = parse_positive_headroom(text.trim()) {
                    return Some(value);
                }
            }
            Ok(XmlEvent::End(_)) => in_headroom = false,
            Ok(XmlEvent::Eof) | Err(_) => break,
            _ => {}
        }
    }
    None
}

#[cfg_attr(not(any(feature = "heic", test)), allow(dead_code))]
fn find_apple_headroom_attr(event: &BytesStart<'_>) -> Option<f32> {
    for attr in event.attributes().flatten() {
        if local_name(attr.key.as_ref()) == "HDRGainMapHeadroom"
            && let Ok(value) = unescape(&attr.value)
            && let Some(headroom) = parse_positive_headroom(value.trim())
        {
            return Some(headroom);
        }
    }
    None
}

#[cfg_attr(not(any(feature = "heic", test)), allow(dead_code))]
fn parse_positive_headroom(text: &str) -> Option<f32> {
    let value: f32 = text.parse().ok()?;
    (value.is_finite() && value > 1.0).then_some(value)
}

#[cfg_attr(not(any(feature = "heic", test)), allow(dead_code))]
fn extract_exif_makernote(raw_tiff: &[u8]) -> Option<&[u8]> {
    let tiff = super::pipeline::strip_exif_prefix(raw_tiff);
    let block = ExifBlock::read(tiff, &[exif::Tag::MakerNote]).ok()?;
    block.value(exif::Tag::MakerNote)?.opaque()
}

/// Parses Apple's `MakerNote` IFD (`b"Apple iOS\0\x00\x01MM..."`) and computes
/// linear HDR headroom from tags 33 and 48 per Apple's documented piecewise
/// stops formula.
#[cfg_attr(not(any(feature = "heic", test)), allow(dead_code))]
pub(super) fn parse_apple_makernote_headroom(makernote: &[u8]) -> Option<f32> {
    const PREFIX: &[u8] = b"Apple iOS\0";
    if !makernote.starts_with(PREFIX) || makernote.len() < 16 {
        return None;
    }
    // Layout: "Apple iOS\0" (10) + version/reserved (2) + byte order "MM"/"II" (2) + entry count (2).
    // Offsets inside Apple MakerNote IFD entries are relative to byte 0 of `makernote`.
    let big_endian = match &makernote[12..14] {
        b"MM" => true,
        b"II" => false,
        _ => return None,
    };
    let read_u16 = |offset: usize| -> Option<u16> {
        let end = offset.checked_add(2)?;
        let bytes: [u8; 2] = makernote.get(offset..end)?.try_into().ok()?;
        Some(if big_endian {
            u16::from_be_bytes(bytes)
        } else {
            u16::from_le_bytes(bytes)
        })
    };
    let read_u32 = |offset: usize| -> Option<u32> {
        let end = offset.checked_add(4)?;
        let bytes: [u8; 4] = makernote.get(offset..end)?.try_into().ok()?;
        Some(if big_endian {
            u32::from_be_bytes(bytes)
        } else {
            u32::from_le_bytes(bytes)
        })
    };
    let entry_count = usize::from(read_u16(14)?);
    let mut maker33: Option<f32> = None;
    let mut maker48: Option<f32> = None;

    for index in 0..entry_count {
        let entry_offset = 16_usize.checked_add(index.checked_mul(12)?)?;
        if entry_offset
            .checked_add(12)
            .is_none_or(|end| end > makernote.len())
        {
            break;
        }
        let tag = read_u16(entry_offset)?;
        if tag != 33 && tag != 48 {
            continue;
        }
        let field_type = read_u16(entry_offset.checked_add(2)?)?;
        let count = read_u32(entry_offset.checked_add(4)?)?;
        if count == 0 {
            continue;
        }
        let value = decode_makernote_number(
            makernote,
            entry_offset.checked_add(8)?,
            field_type,
            big_endian,
        )?;
        if tag == 33 {
            maker33 = Some(value);
        } else {
            maker48 = Some(value);
        }
    }

    if maker33.is_none() && maker48.is_none() {
        return None;
    }
    Some(apple_makernote_headroom_from_tags(
        maker33.unwrap_or(0.0),
        maker48.unwrap_or(0.0),
    ))
}

#[cfg_attr(not(any(feature = "heic", test)), allow(dead_code))]
pub(super) fn apple_makernote_headroom_from_tags(maker33: f32, maker48: f32) -> f32 {
    let stops = if maker33 < 1.0 {
        if maker48 <= 0.01 {
            -20.0 * maker48 + 1.8
        } else {
            -0.101 * maker48 + 1.601
        }
    } else if maker48 <= 0.01 {
        -70.0 * maker48 + 3.0
    } else {
        -0.303 * maker48 + 2.303
    };
    stops.max(0.0).exp2()
}

#[cfg_attr(not(any(feature = "heic", test)), allow(dead_code))]
#[expect(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn decode_makernote_number(
    buf: &[u8],
    value_field_offset: usize,
    field_type: u16,
    big_endian: bool,
) -> Option<f32> {
    let read_u32 = |offset: usize| -> Option<u32> {
        let end = offset.checked_add(4)?;
        let bytes: [u8; 4] = buf.get(offset..end)?.try_into().ok()?;
        Some(if big_endian {
            u32::from_be_bytes(bytes)
        } else {
            u32::from_le_bytes(bytes)
        })
    };
    let read_double = |offset: usize| -> Option<f64> {
        let end = offset.checked_add(8)?;
        let bytes: [u8; 8] = buf.get(offset..end)?.try_into().ok()?;
        Some(if big_endian {
            f64::from_be_bytes(bytes)
        } else {
            f64::from_le_bytes(bytes)
        })
    };
    match field_type {
        // LONG (u32)
        4 => Some(read_u32(value_field_offset)? as f32),
        // RATIONAL (u32 / u32) at offset
        5 => {
            let offset = usize::try_from(read_u32(value_field_offset)?).ok()?;
            let numer = f64::from(read_u32(offset)?);
            let denom = f64::from(read_u32(offset.checked_add(4)?)?);
            (denom != 0.0).then_some((numer / denom) as f32)
        }
        // SLONG (i32)
        9 => Some(read_u32(value_field_offset)?.cast_signed() as f32),
        // SRATIONAL (i32 / i32) at offset
        10 => {
            let offset = usize::try_from(read_u32(value_field_offset)?).ok()?;
            let numer = f64::from(read_u32(offset)?.cast_signed());
            let denom = f64::from(read_u32(offset.checked_add(4)?)?.cast_signed());
            (denom != 0.0).then_some((numer / denom) as f32)
        }
        // FLOAT (f32)
        11 => {
            let value = f32::from_bits(read_u32(value_field_offset)?);
            value.is_finite().then_some(value)
        }
        // DOUBLE (f64) at offset
        12 => {
            let offset = usize::try_from(read_u32(value_field_offset)?).ok()?;
            let value = read_double(offset)? as f32;
            value.is_finite().then_some(value)
        }
        _ => None,
    }
}

#[test]
fn ultra_hdr_rejects_invalid_capacity_and_offsets() {
    for attributes in [
        "",
        r#"g:HDRCapacityMax="1" g:HDRCapacityMin="1""#,
        r#"g:HDRCapacityMax="1" g:HDRCapacityMin="2""#,
        r#"g:HDRCapacityMax="2" g:OffsetSDR="-0.01""#,
        r#"g:HDRCapacityMax="2" g:OffsetHDR="-0.01""#,
    ] {
        let xml = format!(
            r#"<x xmlns:g="http://ns.adobe.com/hdr-gain-map/1.0/" g:Version="1.0" g:GainMapMax="2" {attributes}/>"#
        );
        assert!(
            matches!(parse_hdrgm_xmp(xml.as_bytes()), Err(Reason::Malformed)),
            "{attributes}"
        );
    }
}

#[test]
fn a_gamma_of_one_skips_an_exact_power() {
    let channel = IsoChannel::validated(-0.5, 2.0, 1.0, 0.0, 0.0).expect("channel");
    assert_eq!(channel.exponent.to_bits(), 1.0_f32.to_bits());
    // An odd step over all floats from 0 to 1 varies every bit.
    for bits in (0..=1.0_f32.to_bits()).step_by(9_973) {
        let sample = f32::from_bits(bits);
        let power = sample.powf(std::hint::black_box(1.0));
        assert_eq!(power.to_bits(), bits, "{sample:e}");
    }
}

#[test]
fn shared_gains_match_separate_ones_bit_for_bit() {
    let channel = |maximum| IsoChannel::validated(-0.5, maximum, 1.7, 0.01, 0.02).expect("valid");
    let prepare = |map_channels: u8, maximums: [f64; 3]| {
        let samples: Vec<u8> = (0..map_channels * 6).map(|code| code * 13).collect();
        let candidate = GainMapCandidate::Deferred {
            metadata: GainMapMetadata {
                use_base_color_space: true,
                equation: GainMapEquation::Iso21496 {
                    channels: maximums.map(channel),
                    base_headroom: 0.0,
                    alternate_headroom: 2.0,
                },
                alternate_color: None,
            },
            decode: Box::new(move |_, _| GainMapPixels::from_u8(3, 2, map_channels, &samples)),
        };
        let limits = DecodeLimits::from_memory_ceiling_mib(1);
        let (prepared, _) = prepare(
            Some(candidate),
            &ColorSpec::srgb(),
            SourceDynamicRange::Sdr,
            false,
            |_| 1_024,
            limits,
            &|| Rendition::Hdr,
        );
        prepared.expect("gain map applies")
    };
    assert!(!prepare(3, [2.0; 3]).shared_gain);
    assert!(!prepare(1, [2.0, 2.0, 1.0]).shared_gain);
    let shared = prepare(1, [2.0; 3]);
    assert!(shared.shared_gain);
    let separate = PreparedGainMap {
        shared_gain: false,
        ..prepare(1, [2.0; 3])
    };
    for y in 0..19 {
        for x in 0..31 {
            let rgb = [0.0, 0.3, 1.0].map(|value| value * f32::from(u8::try_from(x).expect("x")));
            let [actual, expected] =
                [&shared, &separate].map(|map| map.apply_pixel(rgb, x, y, 31, 19));
            assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
        }
    }
}
