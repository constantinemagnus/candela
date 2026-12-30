//! Streaming animated JPEG XL decoder powered directly by `jxl 0.8.0`.
//!
//! Kept isolated under `src/decode/decoders/animation/` so `src/decode/jxl.rs`
//! and `src/decode/gain_map.rs` remain completely untouched. Uses
//! `coalescing: true` and `adjust_orientation: true` so `jxl-rs` handles all
//! JXL frame blending, cropping, patch references, and orientation internally,
//! while matching `src/decode/jxl.rs` and `src/decode/pipeline.rs`'s HDR
//! PQ/HLG/Linear/ICC/XYB color conversion and alpha semantics.

use std::borrow::Cow;
use std::io;
use std::ops::RangeInclusive;
use std::sync::Arc;

use half::prelude::{HalfBitsSliceExt, HalfFloatSliceExt};
use jxl::api::{
    Event, ExtraChannel, JxlBasicInfo, JxlBitDepth, JxlColorEncoding, JxlColorProfile, JxlDecoder,
    JxlDecoderOptions, JxlOutputBuffer, JxlParallelRunner, JxlParallelRunnerFun, JxlPixelFormat,
    JxlPrimaries, JxlTransferFunction, JxlWhitePoint, RenderingIntent,
};
use moxcms::{
    BarycentricWeightScale, ColorProfile, DataColorSpace, Layout, TransformF32Executor,
    TransformOptions,
};
use rayon::prelude::*;

use super::{AnimationFrame, AnimationInfo, LoopPolicy, check_memory_budget, clamp_jxl_delay_ms};
use crate::color::{
    BT2020_LUMA_F32, HDR_REFERENCE_WHITE_NITS, PQ_PEAK_NITS, SourceDynamicRange,
    SourceIntensityTarget, hlg_inverse_oetf, hlg_system_gamma, pq_eotf,
};
use crate::decode::decoders::pipeline::{
    AlphaMode, HALF_BATCH_PIXELS, PixelStats, allocate_vec, checked_pixel_count,
    downscale_canonical_rgba16f, finite_alpha, input_range, measured_source_peak, pack_batch,
    premultiply, profile_error, profile_intent, supported_input_range, validate_dimensions,
    write_rgba16f_le_bytes,
};
use crate::decode::pipeline::{dynamic_range, hdr_profile};
use crate::decode::{
    CANONICAL_BYTES_PER_PIXEL, CanonicalPixel, DecodeError, DecodeLimits, MAX_FINITE_F16,
};
use crate::units::usize_from_u32;

const CHUNK_PIXELS: usize = 65_536;
const HLG_SIGNAL_MIN: f32 = half::f16::from_f32_const(-0.074).to_f32_const();
const HLG_SIGNAL_MAX: f32 = half::f16::from_f32_const(1.1).to_f32_const();
// Up to this alpha, lossy linear XYB pixels count toward the peak with their
// premultiplied color, matching `NOISY_XYB_ALPHA` in `src/decode/pipeline.rs`.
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
/// `src/decode/pipeline.rs`.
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
/// RGB/grayscale animation frames decode wherever their static poster does
/// (CMYK animations fall back to their static first frame). Associated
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
            dynamic_range: dynamic_range(embedded_profile)?,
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

/// Element representation for in-place JXL conversion (`CanonicalPixel` for
/// downscaling/tests, `[u8; 8]` for zero-copy unscaled frame output).
trait JxlPixelElem: Copy + Send + Sync {
    fn to_native_bits(self) -> CanonicalPixel;
    fn write_packed_batch(packed_u16: &[u16], dst: &mut [Self]);
}

impl JxlPixelElem for CanonicalPixel {
    #[inline]
    fn to_native_bits(self) -> CanonicalPixel {
        self
    }

    #[inline]
    fn write_packed_batch(packed_u16: &[u16], dst: &mut [Self]) {
        dst.as_flattened_mut().copy_from_slice(packed_u16);
    }
}

impl JxlPixelElem for [u8; CANONICAL_BYTES_PER_PIXEL] {
    #[inline]
    fn to_native_bits(self) -> CanonicalPixel {
        [
            u16::from_ne_bytes([self[0], self[1]]),
            u16::from_ne_bytes([self[2], self[3]]),
            u16::from_ne_bytes([self[4], self[5]]),
            u16::from_ne_bytes([self[6], self[7]]),
        ]
    }

    #[inline]
    fn write_packed_batch(packed_u16: &[u16], dst: &mut [Self]) {
        write_rgba16f_le_bytes(packed_u16, dst);
    }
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
        // An ICC profile is only borrowed. Linear profiles are never ICC and take no heap.
        let profile_for_cms = if inverse_transfer == InverseTransfer::None {
            Cow::Borrowed(output_profile)
        } else {
            let linear = output_profile.with_linear_tf();
            Cow::Owned(linear.ok_or_else(|| profile_error("missing linear HDR profile"))?)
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
                            // Keep 16-bit LUT precision, matching `src/decode/pipeline.rs`.
                            barycentric_weight_scale: BarycentricWeightScale::High,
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

    #[cfg(test)]
    fn unpack(&self, pixel: CanonicalPixel, channel: usize) -> f32 {
        let value = half::f16::from_bits(pixel[channel]).to_f32();
        let alpha = if self.alpha_mode == JxlAlphaMode::Straight {
            1.0
        } else {
            finite_alpha(half::f16::from_bits(pixel[3]).to_f32())
        };
        self.unpack_sample(value, alpha)
    }

    #[inline]
    fn unpack_sample(&self, mut value: f32, alpha: f32) -> f32 {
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

    #[inline]
    fn needs_normalize(&self) -> bool {
        self.hlg_gamma.is_some() || self.scale.to_bits() != 1.0_f32.to_bits()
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

    fn maximum_luminance<P: JxlPixelElem>(&self, pixels: &[P]) -> Result<f32, DecodeError> {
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
                let rgba = pixel
                    .to_native_bits()
                    .map(|value| half::f16::from_bits(value).to_f32());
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

    fn unpack_chunk<P: JxlPixelElem>(
        &self,
        chunk: &[P],
        input: &mut [f32],
        alphas: &mut [f32],
        channels: usize,
        opaque: bool,
    ) {
        let mut raw_bits = [[0_u16; 4]; HALF_BATCH_PIXELS];
        let mut rgba_f32 = [[0.0_f32; 4]; HALF_BATCH_PIXELS];
        let fast_straight_rgb = channels == 3
            && self.alpha_mode == JxlAlphaMode::Straight
            && self.inverse_transfer == InverseTransfer::None;

        for (batch_idx, src_batch) in chunk.chunks(HALF_BATCH_PIXELS).enumerate() {
            let count = src_batch.len();
            let bits_batch = &mut raw_bits[..count];
            for (dst, &pixel) in bits_batch.iter_mut().zip(src_batch) {
                *dst = pixel.to_native_bits();
            }
            let f32_batch = &mut rgba_f32[..count];
            bits_batch
                .as_flattened()
                .reinterpret_cast::<half::f16>()
                .convert_to_f32_slice(f32_batch.as_flattened_mut());

            let base = batch_idx * HALF_BATCH_PIXELS;
            if !opaque {
                for (dst_alpha, rgba) in alphas[base..base + count].iter_mut().zip(f32_batch.iter())
                {
                    *dst_alpha = finite_alpha(rgba[3]);
                }
            }
            let dst_in = &mut input[base * channels..(base + count) * channels];
            if fast_straight_rgb {
                let dst_rgb = dst_in.as_chunks_mut::<3>().0;
                if self.clamp_to_nominal_range {
                    for (dst, rgba) in dst_rgb.iter_mut().zip(f32_batch.iter()) {
                        *dst = [
                            rgba[0].clamp(0.0, 1.0),
                            rgba[1].clamp(0.0, 1.0),
                            rgba[2].clamp(0.0, 1.0),
                        ];
                    }
                } else {
                    for (dst, rgba) in dst_rgb.iter_mut().zip(f32_batch.iter()) {
                        *dst = [rgba[0], rgba[1], rgba[2]];
                    }
                }
            } else {
                for (samples, rgba) in dst_in.chunks_exact_mut(channels).zip(f32_batch.iter()) {
                    let alpha = if self.alpha_mode == JxlAlphaMode::Straight {
                        1.0
                    } else {
                        finite_alpha(rgba[3])
                    };
                    for (channel, value) in samples.iter_mut().enumerate() {
                        *value = self.unpack_sample(rgba[channel], alpha);
                    }
                }
            }
        }
    }

    #[expect(clippy::too_many_arguments)]
    fn pack_chunk<P: JxlPixelElem>(
        &self,
        rgb: &mut [[f32; 3]],
        alphas: &[f32],
        dst: &mut [P],
        opaque: bool,
        needs_normalize: bool,
        track_stats: bool,
        noisy_alpha: f32,
        stats: &mut PixelStats,
    ) -> Result<(), DecodeError> {
        if needs_normalize {
            for pixel in rgb.iter_mut() {
                self.normalize(pixel);
            }
        }
        let mut premultiplied = [[0.0_f32; 4]; HALF_BATCH_PIXELS];
        let mut packed = [0_u16; HALF_BATCH_PIXELS * 4];
        let mut stat_batch = [[0.0_f32; 3]; HALF_BATCH_PIXELS];

        for (batch_idx, (rgb_batch, dst_batch)) in rgb
            .chunks(HALF_BATCH_PIXELS)
            .zip(dst.chunks_mut(HALF_BATCH_PIXELS))
            .enumerate()
        {
            let count = rgb_batch.len();
            let alpha_batch = if opaque {
                &[][..]
            } else {
                let base = batch_idx * HALF_BATCH_PIXELS;
                &alphas[base..base + count]
            };
            if track_stats {
                if opaque || (noisy_alpha == 0.0 && alpha_batch.iter().all(|&a| a > 0.0)) {
                    stats.add_all(rgb_batch);
                } else {
                    let mut n = 0;
                    for (pixel, &alpha) in rgb_batch.iter().zip(alpha_batch) {
                        if alpha > 0.0 {
                            stat_batch[n] = if alpha <= noisy_alpha {
                                premultiply(pixel, alpha)
                            } else {
                                *pixel
                            };
                            n += 1;
                        }
                    }
                    if n > 0 {
                        stats.add_all(&stat_batch[..n]);
                    }
                }
            }
            let premul = &mut premultiplied[..count];
            if opaque {
                for (out, pixel) in premul.iter_mut().zip(rgb_batch) {
                    if pixel.iter().any(|value| !value.is_finite()) {
                        return Err(DecodeError::NonFiniteOutput);
                    }
                    // Match `src/decode/pipeline.rs`: clamp finite f16 overflow.
                    let [r, g, b] = pixel.map(|value| value.clamp(-MAX_FINITE_F16, MAX_FINITE_F16));
                    *out = [r, g, b, 1.0];
                }
            } else {
                for ((out, pixel), &alpha) in premul.iter_mut().zip(rgb_batch).zip(alpha_batch) {
                    let color = premultiply(pixel, alpha);
                    if color.iter().any(|value| !value.is_finite()) {
                        return Err(DecodeError::NonFiniteOutput);
                    }
                    // Match `src/decode/pipeline.rs`: clamp finite f16 overflow.
                    let [r, g, b] = color.map(|value| value.clamp(-MAX_FINITE_F16, MAX_FINITE_F16));
                    *out = [r, g, b, alpha];
                }
            }
            let packed_slice = &mut packed[..count * 4];
            pack_batch(premul.as_flattened(), packed_slice)?;
            P::write_packed_batch(packed_slice, dst_batch);
        }
        Ok(())
    }

    /// Converts decoded JXL RGBA16F pixels in-place to premultiplied linear
    /// BT.2020 RGBA16F, returning the frame's measured `source_peak_nits`.
    fn convert_in_place<P: JxlPixelElem>(&mut self, pixels: &mut [P]) -> Result<f32, DecodeError> {
        if !self.linear_calibrated {
            self.scale = self
                .source
                .linear_scale(|| self.maximum_luminance(pixels))?;
            self.linear_calibrated = true;
        }
        if pixels.is_empty() {
            return Ok(HDR_REFERENCE_WHITE_NITS);
        }
        let channels = self.input_channels();
        let opaque = self.header_alpha == AlphaMode::Opaque;
        let needs_normalize = self.needs_normalize();
        let track_stats = self.source.dynamic_range != SourceDynamicRange::Sdr;
        // Unpremultiplied lossy XYB color under a small alpha can be amplified
        // codec noise, which would raise the peak and with it the tone mapping
        // of the whole frame. In linear light, premultiplying again cancels
        // it, so such pixels count with the color they show over black.
        let noisy_alpha = if self.alpha_mode == JxlAlphaMode::AssociatedXybLinear {
            NOISY_XYB_ALPHA
        } else {
            0.0
        };

        let total_chunks = pixels.len().div_ceil(CHUNK_PIXELS);
        let workers = total_chunks.min(rayon::current_num_threads()).max(1);
        let chunks_per_worker = total_chunks.div_ceil(workers);
        let band_pixels = chunks_per_worker
            .checked_mul(CHUNK_PIXELS)
            .ok_or(DecodeError::SizeOverflow)?;

        let stats = pixels
            .par_chunks_mut(band_pixels)
            .map(|band| -> Result<PixelStats, DecodeError> {
                let scratch_pixels = band.len().min(CHUNK_PIXELS);
                let mut input = allocate_vec::<f32>(scratch_pixels * channels, false)?;
                let mut output = if self.transform.is_some() {
                    allocate_vec::<[f32; 3]>(scratch_pixels, false)?
                } else {
                    Vec::new()
                };
                let mut alphas = if opaque {
                    Vec::new()
                } else {
                    allocate_vec::<f32>(scratch_pixels, false)?
                };
                let mut stats = PixelStats::EMPTY;

                // INVARIANT: the transform gets slices of `CHUNK_PIXELS` in output order.
                for chunk in band.chunks_mut(CHUNK_PIXELS) {
                    let count = chunk.len();
                    let in_slice = &mut input[..count * channels];
                    let alpha_slice = if opaque {
                        &mut [][..]
                    } else {
                        &mut alphas[..count]
                    };
                    self.unpack_chunk(chunk, in_slice, alpha_slice, channels, opaque);
                    if let Some(range) = &self.input_range
                        && in_slice
                            .iter()
                            .any(|value| !value.is_finite() || !range.contains(value))
                    {
                        return Err(profile_error(
                            "extended-range samples with a range-limited ICC profile are not supported",
                        ));
                    }
                    let rgb = if let Some(transform) = &self.transform {
                        let out_rgb = &mut output[..count];
                        transform
                            .transform(in_slice, out_rgb.as_flattened_mut())
                            .map_err(profile_error)?;
                        out_rgb
                    } else {
                        in_slice.as_chunks_mut::<3>().0
                    };
                    self.pack_chunk(
                        rgb,
                        alpha_slice,
                        chunk,
                        opaque,
                        needs_normalize,
                        track_stats,
                        noisy_alpha,
                        &mut stats,
                    )?;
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
        // INVARIANT: the profiles stay in the decoder and are never copied, because a file sets
        // their size, not that of the image, and `limits` does not count them
        // (`jxl_animations_never_copy_their_profile`).
        let embedded_profile = decoder
            .embedded_color_profile()
            .expect("embedded profile follows BasicInfo");
        // INVARIANT: like `src/decode/jxl.rs`, so that an animation plays wherever its
        // static poster shows (`hdr_icc_animations_match_the_encoding_they_name`).
        let embedded_encoding = hdr_profile(embedded_profile);
        let source_profile = embedded_encoding.as_ref().unwrap_or(embedded_profile);

        let (width, height, header_alpha, source, extra_count) =
            validate_jxl_header(info, source_profile, limits)?;
        let pixel_count = checked_pixel_count(width, height)?;

        decoder
            .set_pixel_format(JxlPixelFormat::rgba_f16(extra_count))
            .map_err(|error| map_jxl_error(error, limits))?;
        let embedded_profile = decoder
            .embedded_color_profile()
            .expect("embedded profile follows BasicInfo");
        let output_profile = decoder
            .output_color_profile()
            .expect("output profile follows BasicInfo");
        let alpha_mode = jxl_alpha_mode(
            header_alpha == AlphaMode::Associated,
            source,
            output_profile == embedded_profile,
        )?;
        let output_encoding = hdr_profile(output_profile);
        let converter = JxlColorConverter::new(
            output_encoding.as_ref().unwrap_or(output_profile),
            embedded_encoding.as_ref().unwrap_or(embedded_profile),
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
            header_alpha != AlphaMode::Opaque,
        )?;
        check_memory_budget(required, limits.memory_ceiling_bytes)?;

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
        let pixel_count = checked_pixel_count(self.width, self.height)?;
        let required = jxl_frame_budget(
            pixel_count,
            self.width,
            self.height,
            target_w,
            target_h,
            self.converter.input_channels(),
            self.converter.header_alpha != AlphaMode::Opaque,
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

        let scaling = target_w != self.width || target_h != self.height;
        let row_bytes = usize_from_u32(self.width)
            .checked_mul(CANONICAL_BYTES_PER_PIXEL)
            .ok_or(DecodeError::SizeOverflow)?;
        let (pixels, source_peak_nits, has_more_frames) = if scaling {
            let mut pixel_buf = allocate_vec::<CanonicalPixel>(pixel_count, true)?;
            let has_more_frames =
                self.decode_frame_bytes(bytemuck::cast_slice_mut(&mut pixel_buf), row_bytes)?;
            let source_peak_nits = self.converter.convert_in_place(&mut pixel_buf)?;
            let pixels = downscale_canonical_rgba16f(
                &pixel_buf,
                self.width,
                self.height,
                target_w,
                target_h,
                self.limits,
            )?;
            (pixels, source_peak_nits, has_more_frames)
        } else {
            let byte_len = pixel_count
                .checked_mul(CANONICAL_BYTES_PER_PIXEL)
                .ok_or(DecodeError::SizeOverflow)?;
            let mut pixels = allocate_vec::<u8>(byte_len, true)?;
            let has_more_frames = self.decode_frame_bytes(&mut pixels, row_bytes)?;
            let source_peak_nits = self
                .converter
                .convert_in_place(pixels.as_chunks_mut::<CANONICAL_BYTES_PER_PIXEL>().0)?;
            (pixels, source_peak_nits, has_more_frames)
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

    fn decode_frame_bytes(
        &mut self,
        output: &mut [u8],
        row_bytes: usize,
    ) -> Result<bool, DecodeError> {
        let mut buffers = [JxlOutputBuffer::new(
            output,
            usize_from_u32(self.height),
            row_bytes,
        )];
        let mut slice = &self.bytes[self.cursor..];
        let complete_event = advance(
            &mut self.decoder,
            &mut slice,
            Some(&mut buffers),
            self.limits,
        )?;
        self.cursor = self.bytes.len().saturating_sub(slice.len());
        match complete_event {
            Event::FrameComplete { has_more_frames } => Ok(has_more_frames),
            other => Err(unexpected_event(other)),
        }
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
    let mut associated_alpha = None;
    for channel in &info.extra_channels {
        match channel.ec_type {
            ExtraChannel::Alpha => {
                associated_alpha.get_or_insert(channel.alpha_associated);
            }
            // Match `src/decode/jxl.rs`: `jxl` mixes spot colors into RGB for
            // original-profile images. CMYK animations stay on their static poster.
            ExtraChannel::SpotColor if info.uses_original_profile => {}
            kind => {
                return Err(DecodeError::UnsupportedExtraChannel(format!("{kind:?}")));
            }
        }
    }
    let alpha_mode = match associated_alpha {
        None => AlphaMode::Opaque,
        Some(true) => AlphaMode::Associated,
        Some(false) => AlphaMode::Straight,
    };
    // Associated alpha support also depends on the output profile, which
    // `jxl_alpha_mode` checks once the pixel format is set.
    let source = JxlSourceCalibration::from_header(info, embedded_profile)?;
    let pixel_count = checked_pixel_count(width, height)?;
    let channels = embedded_profile.channels().clamp(1, 3);
    let required = jxl_frame_budget(
        pixel_count,
        width,
        height,
        width,
        height,
        channels,
        alpha_mode != AlphaMode::Opaque,
    )?;
    check_memory_budget(required, limits.memory_ceiling_bytes)?;
    Ok((width, height, alpha_mode, source, info.extra_channels.len()))
}

fn jxl_conversion_scratch_bytes(
    pixel_count: usize,
    input_channels: usize,
    has_alpha: bool,
) -> Result<usize, DecodeError> {
    if pixel_count == 0 {
        return Ok(0);
    }
    let chunk_pixels = pixel_count.min(CHUNK_PIXELS);
    let workers = pixel_count
        .div_ceil(CHUNK_PIXELS)
        .min(rayon::current_num_threads())
        .max(1);
    // Converter input, RGB output and alpha.
    let floats_per_pixel = input_channels
        .checked_add(3 + usize::from(has_alpha))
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
    has_alpha: bool,
) -> Result<usize, DecodeError> {
    let frame_bytes = pixel_count
        .checked_mul(CANONICAL_BYTES_PER_PIXEL)
        .ok_or(DecodeError::SizeOverflow)?;
    let scratch_bytes = jxl_conversion_scratch_bytes(pixel_count, input_channels, has_alpha)?;
    let convert_peak = frame_bytes
        .checked_add(scratch_bytes)
        .ok_or(DecodeError::SizeOverflow)?;
    let output_peak = if target_w != src_w || target_h != src_h {
        let target_bytes = checked_pixel_count(target_w, target_h)?
            .checked_mul(CANONICAL_BYTES_PER_PIXEL)
            .ok_or(DecodeError::SizeOverflow)?;
        // Only one scaled copy exists. The second one is a margin.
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
        AlphaMode, JxlAlphaMode, JxlColorConverter, JxlColorEncoding, JxlColorProfile,
        JxlPrimaries, JxlSourceCalibration, JxlTransferFunction, JxlWhitePoint, RenderingIntent,
        jxl_alpha_mode, jxl_working_profile,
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

    #[test]
    fn batched_bytes_and_canonical_convert_in_place_match_across_chunks() {
        // 70_000 pixels spans > 1 `CHUNK_PIXELS` chunk, exercising multi-band scratch reuse.
        let count = 70_000_usize;
        let canonical_src: Vec<CanonicalPixel> = (0..count)
            .map(|i| {
                let red = f32::from(u16::try_from((i * 17) % 1000).expect("u16")) / 1000.0;
                let green = f32::from(u16::try_from((i * 31) % 1000).expect("u16")) / 1000.0;
                let blue = f32::from(u16::try_from((i * 53) % 1000).expect("u16")) / 1000.0;
                let alpha = if i % 7 == 0 {
                    0.0
                } else if i % 13 == 0 {
                    0.05
                } else {
                    1.0
                };
                packed([red, green, blue, alpha])
            })
            .collect();
        let bytes_src: Vec<[u8; 8]> = canonical_src
            .iter()
            .map(|px| {
                let mut out = [0_u8; 8];
                for (c, bits) in px.iter().enumerate() {
                    out[c * 2..c * 2 + 2].copy_from_slice(&bits.to_ne_bytes());
                }
                out
            })
            .collect();

        let srgb_profile = JxlColorProfile::Simple(JxlColorEncoding::RgbColorSpace {
            white_point: JxlWhitePoint::D65,
            primaries: JxlPrimaries::SRGB,
            transfer_function: JxlTransferFunction::SRGB,
            rendering_intent: RenderingIntent::Relative,
        });
        let pq_profile = JxlColorProfile::Simple(JxlColorEncoding::RgbColorSpace {
            white_point: JxlWhitePoint::D65,
            primaries: JxlPrimaries::BT2100,
            transfer_function: JxlTransferFunction::PQ,
            rendering_intent: RenderingIntent::Relative,
        });

        for (name, profile, alpha_mode, header_alpha, dr) in [
            (
                "sRGB CMS opaque",
                &srgb_profile,
                JxlAlphaMode::Straight,
                AlphaMode::Opaque,
                SourceDynamicRange::Sdr,
            ),
            (
                "PQ straight alpha",
                &pq_profile,
                JxlAlphaMode::Straight,
                AlphaMode::Straight,
                SourceDynamicRange::Pq,
            ),
            (
                "Linear associated XYB",
                &jxl_working_profile(),
                JxlAlphaMode::AssociatedXybLinear,
                AlphaMode::Associated,
                SourceDynamicRange::Linear,
            ),
        ] {
            let mut conv_a = JxlColorConverter::new(
                profile,
                profile,
                alpha_mode,
                header_alpha,
                source(dr, true),
            )
            .expect(name);
            let mut conv_b = JxlColorConverter::new(
                profile,
                profile,
                alpha_mode,
                header_alpha,
                source(dr, true),
            )
            .expect(name);
            let mut canon = canonical_src.clone();
            let mut bytes = bytes_src.clone();
            let peak_a = conv_a.convert_in_place(&mut canon).expect(name);
            let peak_b = conv_b.convert_in_place(&mut bytes).expect(name);
            assert_eq!(peak_a.to_bits(), peak_b.to_bits(), "{name} peak");
            for (idx, (c_px, b_px)) in canon.iter().zip(bytes.iter()).enumerate() {
                let mut expected = [0_u8; 8];
                for (ch, bits) in c_px.iter().enumerate() {
                    expected[ch * 2..ch * 2 + 2].copy_from_slice(&bits.to_le_bytes());
                }
                assert_eq!(*b_px, expected, "{name} pixel {idx}");
            }
        }
    }
}
