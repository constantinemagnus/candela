//! Streaming animated JPEG XL decoder powered directly by `jxl 0.8.0`.
//!
//! Kept isolated under `src/decode/decoders/animation/` so `src/decode/jxl.rs`
//! and `src/decode/gain_map.rs` remain completely untouched. Uses
//! `coalescing: true` and `adjust_orientation: true` so `jxl-rs` handles all
//! JXL frame blending, cropping, patch references, and orientation internally,
//! while matching `src/decode/jxl.rs`'s HDR PQ/HLG/Linear/ICC/XYB color
//! conversion and alpha semantics.

use std::io;
use std::ops::RangeInclusive;
use std::sync::Arc;

use jxl::api::{
    Event, ExtraChannel, JxlBasicInfo, JxlBitDepth, JxlColorEncoding, JxlColorProfile, JxlDecoder,
    JxlDecoderOptions, JxlOutputBuffer, JxlParallelRunner, JxlParallelRunnerFun, JxlPixelFormat,
    JxlPrimaries, JxlTransferFunction, JxlWhitePoint, RenderingIntent,
};
use moxcms::{ColorProfile, DataColorSpace, Layout, TransformF32Executor, TransformOptions};
use rayon::prelude::*;

use super::{AnimationFrame, AnimationInfo, LoopPolicy, check_memory_budget, clamp_jxl_delay_ms};
use crate::color::{
    BT2020_LUMA_F32, HDR_REFERENCE_WHITE_NITS, PQ_PEAK_NITS, SourceDynamicRange,
    SourceIntensityTarget, hlg_inverse_oetf, hlg_system_gamma, pq_eotf,
};
use crate::decode::decoders::pipeline::{
    AlphaMode, PixelStats, allocate_vec, canonical_to_rgba16f_bytes, checked_pixel_count,
    downscale_canonical_rgba16f, finite_alpha, input_range, measured_source_peak,
    pack_premultiplied, premultiply, profile_error, profile_intent, supported_input_range,
    validate_dimensions,
};
use crate::decode::{CANONICAL_BYTES_PER_PIXEL, CanonicalPixel, DecodeError, DecodeLimits};
use crate::units::usize_from_u32;

const CHUNK_PIXELS: usize = 65_536;
const HLG_SIGNAL_MIN: f32 = half::f16::from_f32_const(-0.074).to_f32_const();
const HLG_SIGNAL_MAX: f32 = half::f16::from_f32_const(1.1).to_f32_const();
// Up to this alpha, lossy linear XYB pixels count toward the peak with their
// premultiplied color, matching `NOISY_XYB_ALPHA` in `src/decode/jxl.rs`.
const NOISY_XYB_ALPHA: f32 = 0.1;

struct RayonRunner;

impl JxlParallelRunner for RayonRunner {
    fn run(&mut self, count: usize, fun: &JxlParallelRunnerFun<'_>) -> jxl::error::Result<()> {
        (0..count).into_par_iter().try_for_each(fun)
    }

    fn num_threads(&self) -> usize {
        rayon::current_num_threads()
    }
}

/// How decoded color relates to alpha, matching `AlphaMode` in
/// `src/decode/jxl.rs`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum JxlAlphaMode {
    /// Opaque or straight alpha.
    Straight,
    /// Color premultiplied in the embedded encoding.
    Associated,
    /// Premultiplied lossy XYB with an SDR transfer.
    AssociatedXybSdr,
    /// Premultiplied lossy XYB in linear light.
    AssociatedXybLinear,
}

/// The associated alpha support of `alpha_mode` in `src/decode/jxl.rs`, so
/// animation frames decode wherever their static poster does. Associated
/// alpha premultiplies color in the embedded encoding, so only output in that
/// encoding can be unpremultiplied. XYB with an ICC profile or non-D65
/// grayscale decodes to a linear fallback instead. In lossy XYB PQ and HLG,
/// codec noise divided by a small alpha becomes a bright fringe along soft
/// edges.
fn jxl_alpha_mode(
    associated: bool,
    source: JxlSourceCalibration,
    in_embedded_encoding: bool,
) -> Result<JxlAlphaMode, DecodeError> {
    if !associated {
        return Ok(JxlAlphaMode::Straight);
    }
    match (in_embedded_encoding, source.xyb, source.dynamic_range) {
        (true, false, _) => Ok(JxlAlphaMode::Associated),
        (true, true, SourceDynamicRange::Sdr) => Ok(JxlAlphaMode::AssociatedXybSdr),
        (true, true, SourceDynamicRange::Linear) => Ok(JxlAlphaMode::AssociatedXybLinear),
        _ => Err(DecodeError::UnsupportedAssociatedAlphaEncoding),
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum InverseTransfer {
    None,
    Pq,
    Hlg,
}

#[derive(Clone, Copy)]
struct JxlSourceCalibration {
    dynamic_range: SourceDynamicRange,
    raw_intensity: f32,
    intensity: SourceIntensityTarget,
    xyb: bool,
    float_samples: bool,
}

impl JxlSourceCalibration {
    fn from_header(
        info: &JxlBasicInfo,
        embedded_profile: &JxlColorProfile,
    ) -> Result<Self, DecodeError> {
        let raw_intensity = info.tone_mapping.intensity_target;
        Ok(Self {
            dynamic_range: jxl_dynamic_range(embedded_profile)?,
            raw_intensity,
            intensity: SourceIntensityTarget::from_jxl_metadata(raw_intensity),
            xyb: !info.uses_original_profile,
            float_samples: matches!(info.bit_depth, JxlBitDepth::Float { .. }),
        })
    }

    #[expect(clippy::float_cmp)] // libjxl default sentinel is exact binary16 255.0.
    fn default_target(self) -> bool {
        self.raw_intensity == 255.0
    }

    #[expect(clippy::cast_possible_truncation)] // Metadata originated as f32.
    fn linear_scale(
        self,
        maximum_luminance: impl FnOnce() -> Result<f32, DecodeError>,
    ) -> Result<f32, DecodeError> {
        let target = self.intensity.nits() as f32;
        let nits = if self.default_target() {
            HDR_REFERENCE_WHITE_NITS
        } else if self.xyb || !self.float_samples {
            target
        } else {
            target / maximum_luminance()?.max(1.0)
        };
        Ok(nits / HDR_REFERENCE_WHITE_NITS)
    }
}

struct JxlColorConverter {
    transform: Option<Arc<TransformF32Executor>>,
    gray: bool,
    alpha_mode: JxlAlphaMode,
    /// The alpha channel the header declares. Decoded pixels carry an alpha
    /// sample even without one, which is then ignored.
    header_alpha: AlphaMode,
    inverse_transfer: InverseTransfer,
    scale: f32,
    hlg_gamma: Option<f32>,
    input_range: Option<RangeInclusive<f32>>,
    clamp_to_nominal_range: bool,
    source: JxlSourceCalibration,
    linear_calibrated: bool,
}

impl JxlColorConverter {
    #[expect(clippy::cast_possible_truncation)] // JXL intensity is f32 metadata.
    fn new(
        output_profile: &JxlColorProfile,
        embedded_profile: &JxlColorProfile,
        alpha_mode: JxlAlphaMode,
        header_alpha: AlphaMode,
        source: JxlSourceCalibration,
    ) -> Result<Self, DecodeError> {
        let intensity = source.intensity.nits() as f32;
        let (inverse_transfer, scale) = jxl_output_processing(
            source.dynamic_range,
            output_profile.transfer_function(),
            intensity,
        )?;
        let hlg_gamma =
            (inverse_transfer == InverseTransfer::Hlg).then(|| hlg_system_gamma(intensity));
        let profile_for_cms = if inverse_transfer == InverseTransfer::None {
            output_profile.clone()
        } else {
            output_profile
                .with_linear_tf()
                .ok_or_else(|| profile_error("missing linear HDR profile"))?
        };
        let target = jxl_working_profile();
        let gray = profile_for_cms.channels() == 1;
        let mut bounded_below = false;
        let mut bounded_above = false;
        let transform = if profile_for_cms.same_color_encoding(&target) {
            None
        } else {
            let source_icc = profile_for_cms
                .try_as_icc()
                .ok_or_else(|| profile_error("missing source ICC profile"))?;
            let target_icc = target
                .try_as_icc()
                .ok_or_else(|| profile_error("missing target ICC profile"))?;
            let src_prof = ColorProfile::new_from_slice(&source_icc).map_err(profile_error)?;
            let dst_prof = ColorProfile::new_from_slice(&target_icc).map_err(profile_error)?;
            if !matches!(
                src_prof.color_space,
                DataColorSpace::Rgb | DataColorSpace::Gray
            ) {
                return Err(profile_error(
                    "only RGB and gray ICC profiles are supported",
                ));
            }
            let lut = src_prof.lut_a_to_b_perceptual.is_some()
                || src_prof.lut_a_to_b_colorimetric.is_some()
                || src_prof.lut_a_to_b_saturation.is_some();
            bounded_below = lut;
            bounded_above = lut;
            Some(
                src_prof
                    .create_transform_f32(
                        if gray { Layout::Gray } else { Layout::Rgb },
                        &dst_prof,
                        Layout::Rgb,
                        TransformOptions {
                            rendering_intent: profile_intent(&source_icc),
                            prefer_fixed_point: false,
                            allow_extended_range_rgb_xyz: true,
                            ..Default::default()
                        },
                    )
                    .map_err(profile_error)?,
            )
        };
        if let Some(transform) = &transform {
            let support = supported_input_range(transform.as_ref(), if gray { 1 } else { 3 });
            bounded_below |= !support.below_zero;
            bounded_above |= !support.above_one;
        }
        let clamp_to_nominal_range = !source.float_samples && output_profile == embedded_profile;

        Ok(Self {
            transform,
            gray,
            alpha_mode,
            header_alpha,
            inverse_transfer,
            scale,
            hlg_gamma,
            input_range: input_range(bounded_below, bounded_above),
            clamp_to_nominal_range,
            source,
            linear_calibrated: source.dynamic_range != SourceDynamicRange::Linear,
        })
    }

    const fn input_channels(&self) -> usize {
        if self.gray { 1 } else { 3 }
    }

    fn unpack(&self, pixel: CanonicalPixel, channel: usize) -> f32 {
        let mut value = half::f16::from_bits(pixel[channel]).to_f32();
        let alpha = if self.alpha_mode == JxlAlphaMode::Straight {
            1.0
        } else {
            finite_alpha(half::f16::from_bits(pixel[3]).to_f32())
        };
        // The nominal range bounds stored samples. Unpremultiplication can
        // recover valid above-white color even from integer samples. In lossy
        // XYB with an SDR transfer, color above its alpha is codec noise
        // instead, which linearization would turn into bright speckles along
        // soft edges. This bound also cuts off the extended range of floats.
        if self.alpha_mode == JxlAlphaMode::AssociatedXybSdr {
            value = value.clamp(0.0, alpha);
        } else if self.clamp_to_nominal_range {
            value = value.clamp(0.0, 1.0);
        }
        if self.alpha_mode != JxlAlphaMode::Straight {
            value = if alpha > 0.0 { value / alpha } else { 0.0 };
        }
        match self.inverse_transfer {
            InverseTransfer::None => value,
            InverseTransfer::Pq => pq_eotf(value.clamp(0.0, 1.0)),
            InverseTransfer::Hlg => hlg_inverse_oetf(value.clamp(HLG_SIGNAL_MIN, HLG_SIGNAL_MAX)),
        }
    }

    fn normalize(&self, rgb: &mut [f32; 3]) {
        let multiplier = self.hlg_gamma.map_or(self.scale, |gamma| {
            let luminance = rgb[0].mul_add(
                BT2020_LUMA_F32[0],
                rgb[1].mul_add(BT2020_LUMA_F32[1], rgb[2] * BT2020_LUMA_F32[2]),
            );
            if luminance > 0.0 {
                luminance.powf(gamma - 1.0) * self.scale
            } else {
                0.0
            }
        });
        for value in rgb {
            *value *= multiplier;
        }
    }

    fn maximum_luminance(&self, pixels: &[CanonicalPixel]) -> Result<f32, DecodeError> {
        let weights = if self.gray {
            [1.0, 0.0, 0.0]
        } else if let Some(transform) = &self.transform {
            let mut columns = [0.0; 9];
            transform
                .transform(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], &mut columns)
                .map_err(profile_error)?;
            std::array::from_fn(|channel| {
                let slice = &columns[channel * 3..channel * 3 + 3];
                slice[0].mul_add(
                    BT2020_LUMA_F32[0],
                    slice[1].mul_add(BT2020_LUMA_F32[1], slice[2] * BT2020_LUMA_F32[2]),
                )
            })
        } else {
            BT2020_LUMA_F32
        };
        let channels = self.input_channels();
        Ok(pixels
            .par_iter()
            .map(|pixel| {
                let rgba = pixel.map(|value| half::f16::from_bits(value).to_f32());
                if !rgba[3].is_finite()
                    || rgba[3] <= 0.0
                    || rgba[..channels].iter().any(|value| !value.is_finite())
                {
                    return 0.0;
                }
                let alpha = if self.alpha_mode == JxlAlphaMode::Straight {
                    1.0
                } else {
                    finite_alpha(rgba[3])
                };
                rgba[..channels]
                    .iter()
                    .zip(weights)
                    .map(|(value, weight)| value / alpha * weight)
                    .sum::<f32>()
            })
            .reduce(|| 0.0, f32::max))
    }

    /// Converts decoded JXL RGBA16F pixels in-place to premultiplied linear
    /// BT.2020 RGBA16F, returning the frame's measured `source_peak_nits`.
    fn convert_in_place(&mut self, pixels: &mut [CanonicalPixel]) -> Result<f32, DecodeError> {
        if !self.linear_calibrated {
            self.scale = self
                .source
                .linear_scale(|| self.maximum_luminance(pixels))?;
            self.linear_calibrated = true;
        }
        let channels = self.input_channels();
        let opaque = self.header_alpha == AlphaMode::Opaque;
        // Unpremultiplied lossy XYB color under a small alpha can be amplified
        // codec noise, which would raise the peak and with it the tone mapping
        // of the whole frame. In linear light, premultiplying again cancels
        // it, so such pixels count with the color they show over black.
        let noisy_alpha = if self.alpha_mode == JxlAlphaMode::AssociatedXybLinear {
            NOISY_XYB_ALPHA
        } else {
            0.0
        };
        let stats = pixels
            .par_chunks_mut(CHUNK_PIXELS)
            .map(|chunk| -> Result<PixelStats, DecodeError> {
                let mut input = allocate_vec::<f32>(chunk.len() * channels, false)?;
                let mut output = allocate_vec::<f32>(chunk.len() * 3, false)?;
                for (pixel, samples) in chunk.iter().zip(input.chunks_exact_mut(channels)) {
                    for (channel, value) in samples.iter_mut().enumerate() {
                        *value = self.unpack(*pixel, channel);
                    }
                }
                if let Some(range) = &self.input_range
                    && input
                        .iter()
                        .any(|value| !value.is_finite() || !range.contains(value))
                {
                    return Err(profile_error(
                        "extended-range samples with a range-limited ICC profile are not supported",
                    ));
                }
                if let Some(transform) = &self.transform {
                    transform
                        .transform(&input, &mut output)
                        .map_err(profile_error)?;
                } else {
                    output.copy_from_slice(&input);
                }
                let mut stats = PixelStats::EMPTY;
                for (pixel, rgb_slice) in chunk.iter_mut().zip(output.as_chunks::<3>().0) {
                    let mut rgb = *rgb_slice;
                    self.normalize(&mut rgb);
                    let alpha = if opaque {
                        1.0
                    } else {
                        finite_alpha(half::f16::from_bits(pixel[3]).to_f32())
                    };
                    if alpha > 0.0 {
                        if alpha <= noisy_alpha {
                            stats.add(&premultiply(&rgb, alpha));
                        } else {
                            stats.add(&rgb);
                        }
                    }
                    *pixel = pack_premultiplied(&rgb, alpha)?;
                }
                Ok(stats)
            })
            .try_reduce(|| PixelStats::EMPTY, |left, right| Ok(left.merge(&right)))?;

        #[expect(clippy::cast_possible_truncation)] // Source peak in nits fits f32 cleanly.
        let source_peak_nits = if self.source.dynamic_range == SourceDynamicRange::Sdr {
            HDR_REFERENCE_WHITE_NITS
        } else {
            measured_source_peak(stats.presentation_peak()).nits() as f32
        };
        Ok(source_peak_nits)
    }
}

pub(super) struct JxlAnimationStream {
    bytes: Vec<u8>,
    cursor: usize,
    limits: DecodeLimits,
    decoder: JxlDecoder,
    width: u32,
    height: u32,
    extra_count: usize,
    pixel_buf: Vec<CanonicalPixel>,
    converter: JxlColorConverter,
    finished_pass: bool,
    next_index: u32,
    discovered_frame_count: Option<u32>,
}

impl JxlAnimationStream {
    pub(super) fn open(
        bytes: Vec<u8>,
        limits: DecodeLimits,
    ) -> Result<Option<(AnimationInfo, Self)>, DecodeError> {
        let mut options = JxlDecoderOptions::default();
        options.adjust_orientation = true;
        options.coalescing = true;
        options.skip_preview = true;
        options.sample_limit = Some(limits.memory_ceiling_bytes / size_of::<f32>());

        let mut decoder = JxlDecoder::new(options);
        let mut slice: &[u8] = &bytes;
        let event = advance(&mut decoder, &mut slice, None, limits)?;
        if event != Event::BasicInfo {
            return Err(unexpected_event(event));
        }

        let info = decoder.basic_info().expect("basic info follows BasicInfo");
        let Some(animation) = info.animation.clone() else {
            return Ok(None);
        };
        let embedded_profile = decoder
            .embedded_color_profile()
            .expect("embedded profile follows BasicInfo")
            .clone();

        let (width, height, header_alpha, source, extra_count) =
            validate_jxl_header(info, &embedded_profile, limits)?;
        let pixel_count = checked_pixel_count(width, height)?;

        decoder
            .set_pixel_format(JxlPixelFormat::rgba_f16(extra_count))
            .map_err(|error| map_jxl_error(error, limits))?;
        let output_profile = decoder
            .output_color_profile()
            .expect("output profile follows BasicInfo")
            .clone();
        let alpha_mode = jxl_alpha_mode(
            header_alpha == AlphaMode::Associated,
            source,
            output_profile == embedded_profile,
        )?;
        let converter = JxlColorConverter::new(
            &output_profile,
            &embedded_profile,
            alpha_mode,
            header_alpha,
            source,
        )?;
        let required = jxl_frame_budget(
            pixel_count,
            width,
            height,
            width,
            height,
            converter.input_channels(),
        )?;
        check_memory_budget(required, limits.memory_ceiling_bytes)?;
        let pixel_buf = allocate_vec::<CanonicalPixel>(pixel_count, true)?;

        let loop_policy = if animation.num_loops == 0 {
            LoopPolicy::Infinite
        } else {
            LoopPolicy::TotalPlays(animation.num_loops)
        };
        let cursor = bytes.len().saturating_sub(slice.len());
        let anim_info = AnimationInfo {
            source_width: width,
            source_height: height,
            frame_count: None,
            loop_policy,
            first_frame_differs_from_static: false,
        };
        Ok(Some((
            anim_info,
            Self {
                bytes,
                cursor,
                limits,
                decoder,
                width,
                height,
                extra_count,
                pixel_buf,
                converter,
                finished_pass: false,
                next_index: 0,
                discovered_frame_count: None,
            },
        )))
    }

    pub(super) fn next_frame(
        &mut self,
        target_w: u32,
        target_h: u32,
    ) -> Result<Option<AnimationFrame>, DecodeError> {
        if self.finished_pass {
            return Ok(None);
        }
        let required = jxl_frame_budget(
            self.pixel_buf.len(),
            self.width,
            self.height,
            target_w,
            target_h,
            self.converter.input_channels(),
        )?;
        check_memory_budget(required, self.limits.memory_ceiling_bytes)?;

        let mut slice = &self.bytes[self.cursor..];
        let event = advance(&mut self.decoder, &mut slice, None, self.limits)?;
        self.cursor = self.bytes.len().saturating_sub(slice.len());

        match event {
            Event::Complete => {
                self.finished_pass = true;
                self.discovered_frame_count = Some(self.next_index);
                return Ok(None);
            }
            Event::FrameHeader => {}
            other => return Err(unexpected_event(other)),
        }

        let duration_ms = self
            .decoder
            .frame_header()
            .and_then(|header| header.duration)
            .unwrap_or(0.0);
        let delay = clamp_jxl_delay_ms(duration_ms);

        let mut buffers = [JxlOutputBuffer::new(
            bytemuck::cast_slice_mut(&mut self.pixel_buf),
            usize_from_u32(self.height),
            usize_from_u32(self.width) * CANONICAL_BYTES_PER_PIXEL,
        )];
        let mut slice = &self.bytes[self.cursor..];
        let complete_event = advance(
            &mut self.decoder,
            &mut slice,
            Some(&mut buffers),
            self.limits,
        )?;
        self.cursor = self.bytes.len().saturating_sub(slice.len());

        let has_more_frames = match complete_event {
            Event::FrameComplete { has_more_frames } => has_more_frames,
            other => return Err(unexpected_event(other)),
        };

        let source_peak_nits = self.converter.convert_in_place(&mut self.pixel_buf)?;
        let pixels = if target_w != self.width || target_h != self.height {
            let scaled = downscale_canonical_rgba16f(
                &self.pixel_buf,
                self.width,
                self.height,
                target_w,
                target_h,
                self.limits,
            )?;
            canonical_to_rgba16f_bytes(&scaled, self.limits)?
        } else {
            canonical_to_rgba16f_bytes(&self.pixel_buf, self.limits)?
        };

        let index = self.next_index;
        self.next_index = self.next_index.saturating_add(1);
        if !has_more_frames {
            self.finished_pass = true;
            self.discovered_frame_count = Some(self.next_index);
        }
        Ok(Some(AnimationFrame {
            index,
            width: target_w,
            height: target_h,
            delay,
            source_peak_nits,
            pixels,
        }))
    }

    pub(super) fn rewind(&mut self) -> Result<(), DecodeError> {
        self.decoder.reset();
        self.cursor = 0;
        self.finished_pass = false;
        self.next_index = 0;

        let mut slice = &self.bytes[self.cursor..];
        let event = advance(&mut self.decoder, &mut slice, None, self.limits)?;
        self.cursor = self.bytes.len().saturating_sub(slice.len());
        if event != Event::BasicInfo {
            return Err(unexpected_event(event));
        }
        self.decoder
            .set_pixel_format(JxlPixelFormat::rgba_f16(self.extra_count))
            .map_err(|error| map_jxl_error(error, self.limits))?;
        Ok(())
    }

    pub(super) const fn discovered_frame_count(&self) -> Option<u32> {
        self.discovered_frame_count
    }
}

fn validate_jxl_header(
    info: &JxlBasicInfo,
    embedded_profile: &JxlColorProfile,
    limits: DecodeLimits,
) -> Result<(u32, u32, AlphaMode, JxlSourceCalibration, usize), DecodeError> {
    let width = u32::try_from(info.size.0).map_err(|_| DecodeError::SizeOverflow)?;
    let height = u32::try_from(info.size.1).map_err(|_| DecodeError::SizeOverflow)?;
    validate_dimensions(width, height)?;
    for channel in &info.extra_channels {
        if channel.ec_type != ExtraChannel::Alpha {
            return Err(DecodeError::UnsupportedExtraChannel(format!(
                "{:?}",
                channel.ec_type
            )));
        }
    }
    let alpha_mode = match info.extra_channels.first() {
        None => AlphaMode::Opaque,
        Some(ch) if ch.alpha_associated => AlphaMode::Associated,
        Some(_) => AlphaMode::Straight,
    };
    // Associated alpha support also depends on the output profile, which
    // `jxl_alpha_mode` checks once the pixel format is set.
    let source = JxlSourceCalibration::from_header(info, embedded_profile)?;
    let pixel_count = checked_pixel_count(width, height)?;
    let channels = embedded_profile.channels().clamp(1, 3);
    let required = jxl_frame_budget(pixel_count, width, height, width, height, channels)?;
    check_memory_budget(required, limits.memory_ceiling_bytes)?;
    Ok((width, height, alpha_mode, source, info.extra_channels.len()))
}

fn jxl_conversion_scratch_bytes(
    pixel_count: usize,
    input_channels: usize,
) -> Result<usize, DecodeError> {
    if pixel_count == 0 {
        return Ok(0);
    }
    let chunk_pixels = pixel_count.min(CHUNK_PIXELS);
    let workers = pixel_count
        .div_ceil(CHUNK_PIXELS)
        .min(rayon::current_num_threads())
        .max(1);
    let floats_per_pixel = input_channels
        .checked_add(3)
        .ok_or(DecodeError::SizeOverflow)?;
    workers
        .checked_mul(chunk_pixels)
        .and_then(|n| n.checked_mul(floats_per_pixel))
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or(DecodeError::SizeOverflow)
}

/// Peak simultaneous bytes across `pixel_buf` + Rayon `f32` conversion scratch
/// or `pixel_buf` + optional `scaled` + serialized RGBA16F output.
pub(super) fn jxl_frame_budget(
    pixel_count: usize,
    src_w: u32,
    src_h: u32,
    target_w: u32,
    target_h: u32,
    input_channels: usize,
) -> Result<usize, DecodeError> {
    let frame_bytes = pixel_count
        .checked_mul(CANONICAL_BYTES_PER_PIXEL)
        .ok_or(DecodeError::SizeOverflow)?;
    let scratch_bytes = jxl_conversion_scratch_bytes(pixel_count, input_channels)?;
    let convert_peak = frame_bytes
        .checked_add(scratch_bytes)
        .ok_or(DecodeError::SizeOverflow)?;
    let output_peak = if target_w != src_w || target_h != src_h {
        let target_bytes = checked_pixel_count(target_w, target_h)?
            .checked_mul(CANONICAL_BYTES_PER_PIXEL)
            .ok_or(DecodeError::SizeOverflow)?;
        // `self.pixel_buf`, `scaled`, and the serialized output all coexist.
        frame_bytes
            .checked_add(
                target_bytes
                    .checked_mul(2)
                    .ok_or(DecodeError::SizeOverflow)?,
            )
            .ok_or(DecodeError::SizeOverflow)?
    } else {
        frame_bytes
            .checked_mul(2)
            .ok_or(DecodeError::SizeOverflow)?
    };
    Ok(convert_peak.max(output_peak))
}

fn advance(
    decoder: &mut JxlDecoder,
    input: &mut &[u8],
    buffers: Option<&mut [JxlOutputBuffer<'_>]>,
    limits: DecodeLimits,
) -> Result<Event, DecodeError> {
    match decoder
        .process(input, buffers, Some(&mut RayonRunner))
        .map_err(|error| map_jxl_error(error, limits))?
    {
        Event::NeedMoreInput { .. } => Err(DecodeError::Decoder(Box::new(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "incomplete JPEG XL animation input",
        )))),
        event => Ok(event),
    }
}

fn unexpected_event(event: Event) -> DecodeError {
    DecodeError::Decoder(Box::new(io::Error::other(format!(
        "unexpected JPEG XL animation event {event:?}"
    ))))
}

fn map_jxl_error(error: jxl::error::Error, limits: DecodeLimits) -> DecodeError {
    match error {
        jxl::error::Error::ImageSizeTooLarge(..)
        | jxl::error::Error::OutOfMemory(..)
        | jxl::error::Error::ImageOutOfMemory(..) => DecodeError::DecoderMemoryLimit {
            limit: limits.memory_ceiling_bytes,
        },
        other => DecodeError::Decoder(Box::new(other)),
    }
}

fn jxl_working_profile() -> JxlColorProfile {
    JxlColorProfile::Simple(JxlColorEncoding::RgbColorSpace {
        white_point: JxlWhitePoint::D65,
        primaries: JxlPrimaries::BT2100,
        transfer_function: JxlTransferFunction::Linear,
        rendering_intent: RenderingIntent::Relative,
    })
}

fn jxl_dynamic_range(profile: &JxlColorProfile) -> Result<SourceDynamicRange, DecodeError> {
    if let JxlColorProfile::Icc(bytes) = profile {
        let icc = ColorProfile::new_from_slice(bytes).map_err(profile_error)?;
        if icc.cicp.is_some_and(|cicp| {
            matches!(
                cicp.transfer_characteristics,
                moxcms::TransferCharacteristics::Smpte2084 | moxcms::TransferCharacteristics::Hlg
            )
        }) {
            return Err(profile_error(
                "embedded PQ/HLG ICC profiles are not supported",
            ));
        }
    }
    Ok(match profile.transfer_function() {
        Some(JxlTransferFunction::PQ) => SourceDynamicRange::Pq,
        Some(JxlTransferFunction::HLG) => SourceDynamicRange::Hlg,
        Some(JxlTransferFunction::Linear) => SourceDynamicRange::Linear,
        _ => SourceDynamicRange::Sdr,
    })
}

fn jxl_output_processing(
    source_dynamic_range: SourceDynamicRange,
    transfer: Option<&JxlTransferFunction>,
    intensity: f32,
) -> Result<(InverseTransfer, f32), DecodeError> {
    Ok(match (source_dynamic_range, transfer) {
        (SourceDynamicRange::Sdr, _)
            if !matches!(
                transfer,
                Some(JxlTransferFunction::PQ | JxlTransferFunction::HLG)
            ) =>
        {
            (InverseTransfer::None, 1.0)
        }
        (SourceDynamicRange::Linear, Some(JxlTransferFunction::Linear)) => {
            (InverseTransfer::None, 1.0)
        }
        (SourceDynamicRange::Pq, Some(JxlTransferFunction::PQ)) => {
            (InverseTransfer::Pq, PQ_PEAK_NITS / HDR_REFERENCE_WHITE_NITS)
        }
        (SourceDynamicRange::Hlg, Some(JxlTransferFunction::HLG)) => {
            (InverseTransfer::Hlg, intensity / HDR_REFERENCE_WHITE_NITS)
        }
        (SourceDynamicRange::Pq | SourceDynamicRange::Hlg, Some(JxlTransferFunction::Linear)) => {
            (InverseTransfer::None, intensity / HDR_REFERENCE_WHITE_NITS)
        }
        _ => {
            return Err(profile_error(format!(
                "unsupported {transfer:?} output for a {source_dynamic_range:?} source"
            )));
        }
    })
}

#[cfg(test)]
mod tests {
    use super::{
        AlphaMode, JxlAlphaMode, JxlColorConverter, JxlSourceCalibration, jxl_alpha_mode,
        jxl_working_profile,
    };
    use crate::color::{HDR_REFERENCE_WHITE_NITS, SourceDynamicRange, SourceIntensityTarget};
    use crate::decode::CanonicalPixel;

    fn source(dynamic_range: SourceDynamicRange, xyb: bool) -> JxlSourceCalibration {
        JxlSourceCalibration {
            dynamic_range,
            raw_intensity: 255.0,
            intensity: SourceIntensityTarget::from_jxl_metadata(255.0),
            xyb,
            float_samples: false,
        }
    }

    fn converter(alpha_mode: JxlAlphaMode, dynamic_range: SourceDynamicRange) -> JxlColorConverter {
        let profile = jxl_working_profile();
        JxlColorConverter::new(
            &profile,
            &profile,
            alpha_mode,
            AlphaMode::Associated,
            source(dynamic_range, true),
        )
        .expect("linear BT.2020 output")
    }

    fn packed(rgba: [f32; 4]) -> CanonicalPixel {
        rgba.map(|value| half::f16::from_f32(value).to_bits())
    }

    // The same table as `associated_alpha_needs_the_embedded_encoding_and_no_lossy_hdr_signal`
    // in `src/decode/jxl/tests.rs`.
    #[test]
    fn associated_alpha_support_matches_static_jxl() {
        use JxlAlphaMode::{Associated, AssociatedXybLinear, AssociatedXybSdr};
        use SourceDynamicRange::{Hlg, Linear, Pq, Sdr};
        // (range, XYB, decoder output in the embedded encoding, mode if supported)
        for (dynamic_range, xyb, in_embedded_encoding, expected) in [
            // Original-profile RGB and grayscale always output their encoding.
            (Sdr, false, true, Some(Associated)),
            (Linear, false, true, Some(Associated)),
            (Pq, false, true, Some(Associated)),
            (Hlg, false, true, Some(Associated)),
            (Sdr, true, true, Some(AssociatedXybSdr)),
            (Linear, true, true, Some(AssociatedXybLinear)),
            (Pq, true, true, None),
            (Hlg, true, true, None),
            // XYB with an ICC profile or non-D65 grayscale outputs linear.
            (Sdr, true, false, None),
            (Linear, true, false, None),
        ] {
            let source = source(dynamic_range, xyb);
            let case = format!("{dynamic_range:?} xyb={xyb} embedded={in_embedded_encoding}");
            let mode = jxl_alpha_mode(true, source, in_embedded_encoding);
            assert_eq!(mode.as_ref().ok(), expected.as_ref(), "{case}");
            if expected.is_none() {
                assert!(
                    matches!(
                        mode,
                        Err(crate::decode::DecodeError::UnsupportedAssociatedAlphaEncoding)
                    ),
                    "{case}"
                );
            }
            assert_eq!(
                jxl_alpha_mode(false, source, in_embedded_encoding).ok(),
                Some(JxlAlphaMode::Straight),
                "{case}"
            );
        }
    }

    #[test]
    fn xyb_sdr_associated_color_is_clamped_to_its_alpha() {
        let pixel = packed([0.8, 0.2, 0.0, 0.5]);
        let associated = converter(JxlAlphaMode::Associated, SourceDynamicRange::Sdr);
        let xyb_sdr = converter(JxlAlphaMode::AssociatedXybSdr, SourceDynamicRange::Sdr);
        assert!((associated.unpack(pixel, 0) - 1.6).abs() < 1e-3);
        // Color above alpha is codec noise in lossy XYB SDR.
        assert!((xyb_sdr.unpack(pixel, 0) - 1.0).abs() < 1e-6);
        assert!((xyb_sdr.unpack(pixel, 1) - 0.4).abs() < 1e-3);
    }

    #[test]
    fn noisy_xyb_linear_alpha_counts_premultiplied_color_toward_the_peak() {
        // Ten times reference white under 5% alpha, beside an opaque gray.
        let pixels = [packed([0.5, 0.5, 0.5, 0.05]), packed([0.5, 0.5, 0.5, 1.0])];
        let mut associated = converter(JxlAlphaMode::Associated, SourceDynamicRange::Linear);
        let mut xyb_linear = converter(
            JxlAlphaMode::AssociatedXybLinear,
            SourceDynamicRange::Linear,
        );
        let peak = associated
            .convert_in_place(&mut pixels.clone())
            .expect("associated");
        assert!(peak > 10.0 * HDR_REFERENCE_WHITE_NITS * 0.99);
        let peak = xyb_linear
            .convert_in_place(&mut pixels.clone())
            .expect("XYB linear");
        assert!((peak - HDR_REFERENCE_WHITE_NITS).abs() < 1e-3);
    }
}
