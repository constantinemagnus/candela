//! Shared CPU color-management, orientation, calibration, histogram, coarse
//! preview, and canonical RGB(A)16F packing pipeline for non-JXL decoders.
//!
//! Outputs the exact same [`DecodedImage`] contract as `jxl.rs` (premultiplied
//! linear-light BT.2020/D65 tile store, RGB16F for opaque images and RGBA16F
//! with alpha, + straight-alpha linear BT.2020 `f32` coarse preview,
//! normalized so `1.0` equals 203 nits reference white). Animation frames
//! always stay RGBA16F.

use std::collections::BTreeMap;
use std::ops::{Range, RangeInclusive};
use std::sync::{Arc, LazyLock, OnceLock};

use exif::Tag;
use half::prelude::{HalfBitsSliceExt, HalfFloatSliceExt};
use moxcms::{
    BarycentricWeightScale, CicpColorPrimaries, CicpProfile, ColorProfile, DataColorSpace, Layout,
    MatrixCoefficients, ProfileText, ToneCurveEvaluator, ToneReprCurve, TransferCharacteristics,
    TransformF32Executor, TransformOptions,
};
use rayon::prelude::*;

use super::gain_map::{self, GainMapCandidate, PreparedGainMap};
use crate::color::{
    BT2020_LUMA_F32, HDR_REFERENCE_WHITE_NITS, PQ_PEAK_NITS, SourceDynamicRange,
    SourceIntensityTarget, hlg_inverse_oetf, hlg_system_gamma, pq_eotf,
};
use crate::decode::{
    CANONICAL_BYTES_PER_PIXEL, CanonicalPixel, CoarsePixel, DecodeError, DecodeLimits,
    DecodeResult, DecodedImage, DecodedPreview, DecodedTileStore, GainMapStatus, HISTOGRAM_BINS,
    HISTOGRAM_BINS_PER_STOP, HISTOGRAM_REFERENCE_WHITE_BIN, Histogram, ImageMetadata, LinearUnit,
    MAX_FINITE_F16, Rendition, SourceColorEncoding, ToneMappingMetadata,
};
use crate::metadata::{ExifBlock, ExifMetadata, XmpMetadata, normalize_text};
use crate::units::{mib_to_bytes, mib_to_usize_bytes, u64_from_usize, usize_from_u32};

pub(super) const CHUNK_PIXELS: usize = 65_536;
const MAX_SCRATCH_BYTES: usize = mib_to_usize_bytes(32);
const MAX_COARSE_BYTES: u64 = mib_to_bytes(64);
const MAX_COARSE_DIMENSION: u32 = 4_096;
const HLG_SIGNAL_MIN: f32 = half::f16::from_f32_const(-0.074).to_f32_const();
const HLG_SIGNAL_MAX: f32 = half::f16::from_f32_const(1.1).to_f32_const();
// Conversion input and output (3 channels each) and alpha. For CMYK, see `cmyk_scratch_bytes`.
const CONVERSION_FLOATS_PER_PIXEL: usize = 7;
const WORKER_SCRATCH_BYTES: usize = CHUNK_PIXELS * CONVERSION_FLOATS_PER_PIXEL * size_of::<f32>()
    + MAX_COARSE_DIMENSION as usize * size_of::<[f64; 4]>();
const MAX_WORKERS: usize = MAX_SCRATCH_BYTES / WORKER_SCRATCH_BYTES;

/// CIE 1931 D65 white point chromaticity.
pub(super) const D65_WHITE: [f64; 2] = [0.3127, 0.3290];
/// CIE 1931 D65 XYZ white point (`Y = 1.0`), matching `src/color.rs`.
const XYZ_D65: [f64; 3] = [0.950_455_927_051_671_6, 1.0, 1.089_057_750_759_878_4];

/// CIE XYZ (D65) to linear BT.2020 (D65), matching `src/color.rs`.
const XYZ_D65_TO_BT2020: [[f64; 3]; 3] = [
    [
        1.716_651_187_971_268,
        -0.355_670_783_776_392_4,
        -0.253_366_281_373_659_74,
    ],
    [
        -0.666_684_351_832_489,
        1.616_481_236_634_939_5,
        0.015_768_545_813_911_13,
    ],
    [
        0.017_639_857_445_310_783,
        -0.042_770_613_257_808_524,
        0.942_103_121_235_473_8,
    ],
];

/// Bradford cone-response matrix (CIE XYZ -> LMS).
const BRADFORD: [[f64; 3]; 3] = [
    [0.8951, 0.2664, -0.1614],
    [-0.7502, 1.7135, 0.0367],
    [0.0389, -0.0685, 1.0296],
];

/// Inverse Bradford matrix (LMS -> CIE XYZ).
const BRADFORD_INV: [[f64; 3]; 3] = [
    [
        0.986_992_905_466_712_3,
        -0.147_054_256_420_990_13,
        0.159_962_651_663_731_25,
    ],
    [
        0.432_305_269_723_394_56,
        0.518_360_271_536_777_6,
        0.049_291_228_212_855_6,
    ],
    [
        -0.008_528_664_575_177_328,
        0.040_042_821_654_084_87,
        0.968_486_695_787_550_2,
    ],
];

/// EXIF / TIFF orientation values 1..=8.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) enum Orientation {
    #[default]
    Identity = 1,
    FlipHorizontal = 2,
    Rotate180 = 3,
    FlipVertical = 4,
    Transpose = 5,
    Rotate90 = 6,
    Transverse = 7,
    Rotate270 = 8,
}

impl Orientation {
    pub(super) const fn from_exif(value: u16) -> Self {
        match value {
            2 => Self::FlipHorizontal,
            3 => Self::Rotate180,
            4 => Self::FlipVertical,
            5 => Self::Transpose,
            6 => Self::Rotate90,
            7 => Self::Transverse,
            8 => Self::Rotate270,
            _ => Self::Identity,
        }
    }

    pub(super) const fn oriented_dimensions(self, width: u32, height: u32) -> (u32, u32) {
        match self {
            Self::Identity | Self::FlipHorizontal | Self::Rotate180 | Self::FlipVertical => {
                (width, height)
            }
            Self::Transpose | Self::Rotate90 | Self::Transverse | Self::Rotate270 => {
                (height, width)
            }
        }
    }

    const fn swaps_axes(self) -> bool {
        matches!(
            self,
            Self::Transpose | Self::Rotate90 | Self::Transverse | Self::Rotate270
        )
    }

    /// Maps an oriented destination pixel `(dx, dy)` back to the unoriented
    /// source pixel `(sx, sy)`.
    #[inline]
    pub(super) const fn source_coords(
        self,
        dx: usize,
        dy: usize,
        out_w: usize,
        out_h: usize,
    ) -> (usize, usize) {
        match self {
            Self::Identity => (dx, dy),
            Self::FlipHorizontal => (out_w - 1 - dx, dy),
            Self::Rotate180 => (out_w - 1 - dx, out_h - 1 - dy),
            Self::FlipVertical => (dx, out_h - 1 - dy),
            Self::Transpose => (dy, dx),
            Self::Rotate90 => (dy, out_w - 1 - dx),
            Self::Transverse => (out_h - 1 - dy, out_w - 1 - dx),
            Self::Rotate270 => (out_h - 1 - dy, dx),
        }
    }

    /// Returns the inverse orientation (`self.then(self.inverse()) == Identity`).
    pub(super) const fn inverse(self) -> Self {
        match self {
            Self::Rotate90 => Self::Rotate270,
            Self::Rotate270 => Self::Rotate90,
            // Identity, flips, Rotate180, Transpose, and Transverse are involutions.
            other => other,
        }
    }

    /// Composes `next` after `self` (first apply `self`, then apply `next`).
    pub(super) fn then(self, next: Self) -> Self {
        const ALL: [Orientation; 8] = [
            Orientation::Identity,
            Orientation::FlipHorizontal,
            Orientation::Rotate180,
            Orientation::FlipVertical,
            Orientation::Transpose,
            Orientation::Rotate90,
            Orientation::Transverse,
            Orientation::Rotate270,
        ];
        // A 3x2 asymmetric rectangle uniquely identifies every element of D4.
        let (mid_w, mid_h) = self.oriented_dimensions(3, 2);
        let (out_w, out_h) = next.oriented_dimensions(mid_w, mid_h);
        let (mid_width, mid_height) = (usize_from_u32(mid_w), usize_from_u32(mid_h));
        let (dst_width, dst_height) = (usize_from_u32(out_w), usize_from_u32(out_h));
        for candidate in ALL {
            if candidate.oriented_dimensions(3, 2) != (out_w, out_h) {
                continue;
            }
            let mut matches_all = true;
            for dy in 0..dst_height {
                for dx in 0..dst_width {
                    let (mx, my) = next.source_coords(dx, dy, dst_width, dst_height);
                    let expected = self.source_coords(mx, my, mid_width, mid_height);
                    if candidate.source_coords(dx, dy, dst_width, dst_height) != expected {
                        matches_all = false;
                        break;
                    }
                }
                if !matches_all {
                    break;
                }
            }
            if matches_all {
                return candidate;
            }
        }
        Self::Identity
    }

    /// Composes an ISOBMFF `irot` counter-clockwise `angle * 90°` rotation.
    pub(super) fn compose_irot(self, angle: u8) -> Self {
        let step = match angle & 0x03 {
            1 => Self::Rotate270,
            2 => Self::Rotate180,
            3 => Self::Rotate90,
            _ => Self::Identity,
        };
        self.then(step)
    }

    /// Composes an ISOBMFF `imir` mirror per ISO/IEC 23008-12:2022:
    /// `0` = top-to-bottom (vertical) flip, `1` = left-to-right (horizontal) flip.
    pub(super) fn compose_imir(self, axis: u8) -> Self {
        let step = match axis & 0x01 {
            0 => Self::FlipVertical,
            _ => Self::FlipHorizontal,
        };
        self.then(step)
    }
}

/// Alpha representation of the decoded source buffer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum AlphaMode {
    /// No alpha channel in the source pixels; every pixel has alpha `1.0`.
    Opaque,
    /// Unassociated (straight) alpha channel is the last sample of each pixel.
    Straight,
    /// Associated (premultiplied) alpha channel is the last sample of each pixel.
    Associated,
}

impl AlphaMode {
    /// Samples per pixel in the canonical store, see [`stored_channels`].
    pub(super) const fn stored_channels(self) -> usize {
        stored_channels(!matches!(self, Self::Opaque))
    }
}

/// Samples per pixel in the canonical store: opaque images keep RGB16F and
/// readers add the alpha of 1, images with alpha keep RGBA16F.
pub(super) const fn stored_channels(has_alpha: bool) -> usize {
    if has_alpha { 4 } else { 3 }
}

/// Decoded pixel storage before color conversion and orientation.
pub(super) enum PixelData {
    PlanarRgb16(Box<super::avif::PlanarRgb16>),
    U8 { samples: Vec<u8>, channels: usize },
    U16 { samples: Vec<u16>, channels: usize },
    F32 { samples: Vec<f32>, channels: usize },
}

impl PixelData {
    pub(super) const fn channels(&self) -> usize {
        match self {
            Self::PlanarRgb16(_) => 3,
            Self::U8 { channels, .. } | Self::U16 { channels, .. } | Self::F32 { channels, .. } => {
                *channels
            }
        }
    }

    pub(super) fn byte_len(&self) -> usize {
        match self {
            Self::PlanarRgb16(planes) => planes.byte_len(),
            Self::U8 { samples, .. } => samples.len(),
            Self::U16 { samples, .. } => size_of_val(samples.as_slice()),
            Self::F32 { samples, .. } => size_of_val(samples.as_slice()),
        }
    }

    /// The offset and scale that expand a narrow range.
    ///
    /// INVARIANT: they fit codes of 8 and 16 bits. H.273 shifts its narrow range by
    /// whole bits from one depth to another, so a decoder that changes the depth
    /// must shift the codes of a narrow range, not stretch them to the maximum
    /// (`narrow_ranges_of_other_depths_keep_their_endpoints`).
    #[inline]
    fn narrow_range_params(&self) -> (f32, f32) {
        match self {
            // ITU-T H.273 16-bit narrow range is [16 << 8, 235 << 8] = [4096, 60160].
            Self::PlanarRgb16(_) | Self::U16 { .. } => (4_096.0 / 65_535.0, 65_535.0 / 56_064.0),
            Self::U8 { .. } | Self::F32 { .. } => (16.0 / 255.0, 255.0 / 219.0),
        }
    }

    #[inline]
    fn sample_f32(&self, pixel_index: usize, channel: usize) -> f32 {
        match self {
            Self::PlanarRgb16(planes) => planes.sample(pixel_index, channel),
            Self::U8 { samples, channels } => {
                f32::from(samples[pixel_index * *channels + channel]) / 255.0
            }
            Self::U16 { samples, channels } => {
                f32::from(samples[pixel_index * *channels + channel]) / 65_535.0
            }
            Self::F32 { samples, channels } => samples[pixel_index * *channels + channel],
        }
    }
}

/// CIE 1931 xy chromaticities for an RGB color space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Primaries {
    pub(super) white: [f64; 2],
    pub(super) red: [f64; 2],
    pub(super) green: [f64; 2],
    pub(super) blue: [f64; 2],
}

impl Primaries {
    pub(super) const BT709: Self = Self {
        white: D65_WHITE,
        red: [0.64, 0.33],
        green: [0.30, 0.60],
        blue: [0.15, 0.06],
    };
    pub(super) const BT2020: Self = Self {
        white: D65_WHITE,
        red: [0.708, 0.292],
        green: [0.170, 0.797],
        blue: [0.131, 0.046],
    };
    pub(super) const DISPLAY_P3: Self = Self {
        white: D65_WHITE,
        red: [0.680, 0.320],
        green: [0.265, 0.690],
        blue: [0.150, 0.060],
    };
    pub(super) const DCI_P3: Self = Self {
        white: [0.314, 0.351],
        red: [0.680, 0.320],
        green: [0.265, 0.690],
        blue: [0.150, 0.060],
    };
    pub(super) const BT470M: Self = Self {
        white: [0.310, 0.316],
        red: [0.67, 0.33],
        green: [0.21, 0.71],
        blue: [0.14, 0.08],
    };
    pub(super) const BT470BG: Self = Self {
        white: D65_WHITE,
        red: [0.64, 0.33],
        green: [0.29, 0.60],
        blue: [0.15, 0.06],
    };
    pub(super) const BT601: Self = Self {
        white: D65_WHITE,
        red: [0.630, 0.340],
        green: [0.310, 0.595],
        blue: [0.155, 0.070],
    };
    pub(super) const GENERIC_FILM: Self = Self {
        white: [0.310, 0.316],
        red: [0.681, 0.319],
        green: [0.243, 0.692],
        blue: [0.145, 0.049],
    };
    pub(super) const EBU_3213: Self = Self {
        white: D65_WHITE,
        red: [0.630, 0.340],
        green: [0.295, 0.605],
        blue: [0.155, 0.077],
    };

    pub(super) const fn from_cicp(code: u8) -> Option<Self> {
        match code {
            1 | 2 => Some(Self::BT709),
            4 => Some(Self::BT470M),
            5 => Some(Self::BT470BG),
            6 | 7 => Some(Self::BT601),
            8 => Some(Self::GENERIC_FILM),
            9 => Some(Self::BT2020),
            11 => Some(Self::DCI_P3),
            12 => Some(Self::DISPLAY_P3),
            22 => Some(Self::EBU_3213),
            _ => None,
        }
    }

    #[expect(clippy::cast_possible_truncation)] // Luminance weights narrowed to f32 for HLG OOTF.
    pub(super) fn luminance_weights(self) -> [f32; 3] {
        if self.is_bt2020_d65() {
            return BT2020_LUMA_F32;
        }
        rgb_to_xyz_matrix(self).map_or(BT2020_LUMA_F32, |m| {
            [m[1][0] as f32, m[1][1] as f32, m[1][2] as f32]
        })
    }

    pub(super) fn is_bt2020_d65(self) -> bool {
        near_pair(self.white, Self::BT2020.white, 1.0e-4)
            && near_pair(self.red, Self::BT2020.red, 1.0e-4)
            && near_pair(self.green, Self::BT2020.green, 1.0e-4)
            && near_pair(self.blue, Self::BT2020.blue, 1.0e-4)
    }

    pub(super) fn is_cie_xyz_primaries(self) -> bool {
        const ILLUMINANT_E: [f64; 2] = [1.0 / 3.0, 1.0 / 3.0];
        near_pair(self.red, [1.0, 0.0], 1.0e-4)
            && near_pair(self.green, [0.0, 1.0], 1.0e-4)
            && near_pair(self.blue, [0.0, 0.0], 1.0e-4)
            && near_pair(self.white, ILLUMINANT_E, 1.0e-4)
    }

    pub(super) fn label(self) -> String {
        if self.is_bt2020_d65() {
            "BT.2020".to_owned()
        } else if self.is_cie_xyz_primaries() {
            "CIE XYZ".to_owned()
        } else if near_pair(self.red, Self::BT709.red, 5.0e-4)
            && near_pair(self.green, Self::BT709.green, 5.0e-4)
            && near_pair(self.blue, Self::BT709.blue, 5.0e-4)
        {
            "sRGB".to_owned()
        } else if near_pair(self.red, Self::DISPLAY_P3.red, 5.0e-4)
            && near_pair(self.green, Self::DISPLAY_P3.green, 5.0e-4)
            && near_pair(self.blue, Self::DISPLAY_P3.blue, 5.0e-4)
        {
            "P3".to_owned()
        } else {
            "custom".to_owned()
        }
    }

    /// Computes the exact linear source-RGB -> linear BT.2020/D65 3x3 matrix
    /// (including Bradford chromatic adaptation to D65 when needed).
    /// Returns `Ok(None)` when the source is already BT.2020/D65.
    #[expect(clippy::cast_possible_truncation)] // f64 matrix intentionally narrowed to f32 for pixel math.
    pub(super) fn to_bt2020_matrix(self) -> Result<Option<[[f32; 3]; 3]>, DecodeError> {
        if self.is_bt2020_d65() {
            return Ok(None);
        }
        let rgb_to_xyz = rgb_to_xyz_matrix(self)?;
        let white_xyz = xy_to_xyz(self.white)?;
        // OpenEXR CIE XYZ chromaticities (`R=(1,0), G=(0,1), B=(0,0), W=(1/3,1/3)`)
        // encode scene D65 directly in raw XYZ (`RGB -> XYZ = I`), so do not apply
        // Illuminant E -> D65 Bradford adaptation.
        let adapted = if near_pair(self.white, D65_WHITE, 1.0e-5) || self.is_cie_xyz_primaries() {
            rgb_to_xyz
        } else {
            let bradford = bradford_adaptation(white_xyz, XYZ_D65)?;
            mat3_mul(bradford, rgb_to_xyz)
        };
        let to_bt2020 = mat3_mul(XYZ_D65_TO_BT2020, adapted);
        if to_bt2020
            .as_flattened()
            .iter()
            .any(|value| !value.is_finite())
        {
            return Err(profile_error(
                "chromaticities produced a non-finite color matrix",
            ));
        }
        Ok(Some(to_bt2020.map(|row| row.map(|value| value as f32))))
    }
}

/// Computes the exact CIE XYZ (adapted from `white` to D65) -> linear BT.2020/D65 matrix.
#[expect(clippy::cast_possible_truncation)] // f64 matrix intentionally narrowed to f32 for pixel math.
pub(super) fn xyz_to_bt2020_matrix(white: [f64; 2]) -> Result<[[f32; 3]; 3], DecodeError> {
    let white_xyz = xy_to_xyz(white)?;
    let to_bt2020 = if near_pair(white, D65_WHITE, 1.0e-5) {
        XYZ_D65_TO_BT2020
    } else {
        let bradford = bradford_adaptation(white_xyz, XYZ_D65)?;
        mat3_mul(XYZ_D65_TO_BT2020, bradford)
    };
    if to_bt2020
        .as_flattened()
        .iter()
        .any(|value| !value.is_finite())
    {
        return Err(profile_error(
            "white point produced a non-finite XYZ matrix",
        ));
    }
    Ok(to_bt2020.map(|row| row.map(|value| value as f32)))
}

pub(super) fn white_point_label(white: [f64; 2]) -> String {
    const D50: [f64; 2] = [0.3457, 0.3585];
    const DCI: [f64; 2] = [0.314, 0.351];
    const E: [f64; 2] = [1.0 / 3.0, 1.0 / 3.0];
    if near_pair(white, D65_WHITE, 5.0e-4) {
        "D65".to_owned()
    } else if near_pair(white, D50, 5.0e-4) {
        "D50".to_owned()
    } else if near_pair(white, DCI, 5.0e-4) {
        "DCI".to_owned()
    } else if near_pair(white, E, 5.0e-4) {
        "E (equal-energy)".to_owned()
    } else {
        format!("x {:.4}, y {:.4}", white[0], white[1])
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum TransferSpec {
    Srgb,
    Bt709,
    Gamma(f32),
    Linear,
    Pq,
    Hlg,
}

impl TransferSpec {
    pub(super) const fn dynamic_range(self) -> SourceDynamicRange {
        match self {
            Self::Srgb | Self::Bt709 | Self::Gamma(_) => SourceDynamicRange::Sdr,
            Self::Linear => SourceDynamicRange::Linear,
            Self::Pq => SourceDynamicRange::Pq,
            Self::Hlg => SourceDynamicRange::Hlg,
        }
    }

    #[inline]
    fn to_linear(self, value: f32) -> f32 {
        match self {
            Self::Srgb => srgb_eotf_f32(value),
            Self::Bt709 => bt709_eotf_f32(value),
            Self::Gamma(gamma) => {
                if value <= 0.0 {
                    0.0
                } else {
                    value.powf(gamma)
                }
            }
            Self::Linear => value,
            Self::Pq => pq_eotf(value.clamp(0.0, 1.0)),
            Self::Hlg => hlg_inverse_oetf(value.clamp(HLG_SIGNAL_MIN, HLG_SIGNAL_MAX)),
        }
    }
}

/// Source color description resolved by a format backend.
#[derive(Clone, Debug)]
pub(super) enum ColorSpec {
    Enumerated {
        primaries: Primaries,
        transfer: TransferSpec,
        primaries_label: String,
        white_point_label: String,
        transfer_label: String,
        narrow_range: bool,
    },
    XyzLinear {
        white: [f64; 2],
        white_point_label: String,
    },
    Icc(Vec<u8>),
    CicpFallback {
        primaries: CicpColorPrimaries,
        transfer: TransferCharacteristics,
        primaries_label: String,
        white_point_label: String,
        transfer_label: String,
        narrow_range: bool,
    },
}

impl ColorSpec {
    pub(super) fn srgb() -> Self {
        Self::Enumerated {
            primaries: Primaries::BT709,
            transfer: TransferSpec::Srgb,
            primaries_label: "sRGB".to_owned(),
            white_point_label: "D65".to_owned(),
            transfer_label: "sRGB".to_owned(),
            narrow_range: false,
        }
    }

    pub(super) fn linear_rec709() -> Self {
        Self::Enumerated {
            primaries: Primaries::BT709,
            transfer: TransferSpec::Linear,
            primaries_label: "sRGB".to_owned(),
            white_point_label: "D65".to_owned(),
            transfer_label: "Linear".to_owned(),
            narrow_range: false,
        }
    }

    pub(super) fn linear_primaries(primaries: Primaries) -> Self {
        Self::Enumerated {
            primaries,
            transfer: TransferSpec::Linear,
            primaries_label: primaries.label(),
            white_point_label: white_point_label(primaries.white),
            transfer_label: "Linear".to_owned(),
            narrow_range: false,
        }
    }

    /// Resolves an ITU-T H.273 CICP tuple into a [`ColorSpec`].
    ///
    /// PQ and HLG always resolve to [`ColorSpec::Enumerated`] so they linearize
    /// through `crate::color::{pq_eotf, hlg_inverse_oetf, hlg_system_gamma}`
    /// plus an exact primaries-to-BT.2020 matrix rather than a LUT profile.
    pub(super) fn from_cicp(
        primaries_code: u8,
        transfer_code: u8,
        matrix_code: u8,
        full_range: bool,
    ) -> Result<Self, DecodeError> {
        if matrix_code != 0 {
            return Err(profile_error(format!(
                "unsupported CICP matrix coefficients {matrix_code} (expected 0 / Identity)"
            )));
        }
        let (primaries, cicp_primaries, primaries_label) = match primaries_code {
            1 | 2 => (Primaries::BT709, CicpColorPrimaries::Bt709, "sRGB"),
            4 => (Primaries::BT470M, CicpColorPrimaries::Bt470M, "BT.470M"),
            5 => (Primaries::BT470BG, CicpColorPrimaries::Bt470Bg, "BT.470BG"),
            6 | 7 => (Primaries::BT601, CicpColorPrimaries::Bt601, "BT.601"),
            8 => (
                Primaries::GENERIC_FILM,
                CicpColorPrimaries::GenericFilm,
                "Generic film",
            ),
            9 => (Primaries::BT2020, CicpColorPrimaries::Bt2020, "BT.2020"),
            10 => {
                // SMPTE ST 428-1 CIE XYZ with equal-energy illuminant E.
                if transfer_code == 8 {
                    return Ok(Self::XyzLinear {
                        white: [1.0 / 3.0, 1.0 / 3.0],
                        white_point_label: "E (equal-energy)".to_owned(),
                    });
                }
                return Err(profile_error(format!(
                    "unsupported CICP XYZ primaries with transfer {transfer_code}"
                )));
            }
            11 => (Primaries::DCI_P3, CicpColorPrimaries::Smpte431, "P3"),
            12 => (Primaries::DISPLAY_P3, CicpColorPrimaries::Smpte432, "P3"),
            22 => (Primaries::EBU_3213, CicpColorPrimaries::Ebu3213, "EBU 3213"),
            other => {
                return Err(profile_error(format!(
                    "unsupported CICP color primaries {other}"
                )));
            }
        };
        let white_label = white_point_label(primaries.white);
        let narrow_range = !full_range;
        let enumerated = |transfer: TransferSpec, label: &str| {
            Ok(Self::Enumerated {
                primaries,
                transfer,
                primaries_label: primaries_label.to_owned(),
                white_point_label: white_label.clone(),
                transfer_label: label.to_owned(),
                narrow_range,
            })
        };
        match transfer_code {
            1 | 6 | 14 | 15 => enumerated(TransferSpec::Bt709, "BT.709"),
            2 | 13 => enumerated(TransferSpec::Srgb, "sRGB"),
            4 => enumerated(TransferSpec::Gamma(2.2), "Gamma 2.2"),
            5 => enumerated(TransferSpec::Gamma(2.8), "Gamma 2.8"),
            8 => enumerated(TransferSpec::Linear, "Linear"),
            16 => enumerated(TransferSpec::Pq, "PQ"),
            18 => enumerated(TransferSpec::Hlg, "HLG"),
            7 | 9 | 10 | 11 | 12 | 17 => {
                let transfer =
                    TransferCharacteristics::try_from(transfer_code).map_err(profile_error)?;
                let transfer_label = match transfer_code {
                    7 => "SMPTE 240M",
                    9 => "Log 100",
                    10 => "Log 100*sqrt(10)",
                    11 => "IEC 61966-2-4",
                    12 => "BT.1361",
                    17 => "SMPTE ST 428",
                    _ => "CICP",
                };
                Ok(Self::CicpFallback {
                    primaries: cicp_primaries,
                    transfer,
                    primaries_label: primaries_label.to_owned(),
                    white_point_label: white_label,
                    transfer_label: transfer_label.to_owned(),
                    narrow_range,
                })
            }
            other => Err(profile_error(format!(
                "unsupported CICP transfer characteristics {other}"
            ))),
        }
    }

    /// Resolves an embedded ICC profile without taking ownership if its `cicp`
    /// tag declares PQ or HLG. Returns `Ok(None)` for any other profile so the
    /// caller can keep or copy the bytes only when needed.
    pub(super) fn resolve_hdr_icc(
        bytes: &[u8],
        range_expanded: bool,
    ) -> Result<Option<(Self, u8)>, DecodeError> {
        let Some([primaries, transfer, matrix, full_range]) = icc_hdr_cicp(bytes)? else {
            return Ok(None);
        };
        // `from_cicp` takes unspecified primaries as sRGB, but the profile has its own.
        if primaries == 2 {
            return Err(profile_error(
                "PQ/HLG ICC profile does not specify its CICP color primaries",
            ));
        }
        let color = Self::from_cicp(
            primaries,
            transfer,
            matrix,
            full_range == 1 || range_expanded,
        )?;
        Ok(Some((color, transfer)))
    }

    /// Resolves an embedded ICC profile. One whose `cicp` tag declares PQ or HLG
    /// becomes what [`Self::from_cicp`] makes of the tag, and its transfer code is
    /// returned for [`resolve_hdr_intensity_target`]. Any other profile stays
    /// [`Self::Icc`], but one with a broken `cicp` tag is an error, because it
    /// may be such a profile.
    ///
    /// `range_expanded` tells that the codec already expanded a narrow range, so
    /// the range flag of the tag must not expand it again.
    ///
    /// INVARIANT: the LUTs of a PQ or HLG profile are never used, because they
    /// tone map to SDR (`hdr_icc_pngs_match_their_cicp_twins`).
    pub(super) fn from_icc(
        bytes: Vec<u8>,
        range_expanded: bool,
    ) -> Result<(Self, Option<u8>), DecodeError> {
        if let Some((color, transfer)) = Self::resolve_hdr_icc(&bytes, range_expanded)? {
            return Ok((color, Some(transfer)));
        }
        Ok((Self::Icc(bytes), None))
    }

    /// [`Self::from_icc`] for a profile that is still in the file, which it copies only if
    /// the colors come from it. The copy takes [`Self::copied_icc_bytes`].
    pub(super) fn from_borrowed_icc(bytes: &[u8]) -> Result<Self, DecodeError> {
        match Self::resolve_hdr_icc(bytes, false)? {
            Some((color, _)) => Ok(color),
            None => Ok(Self::Icc(copy_bytes(bytes)?)),
        }
    }

    pub(super) fn copied_icc_bytes(bytes: &[u8]) -> usize {
        if matches!(Self::resolve_hdr_icc(bytes, false), Ok(None)) {
            bytes.len()
        } else {
            0
        }
    }

    /// [`Self::from_icc`], or sRGB if [`Self::is_mismatched_icc`]. Decoders whose
    /// images are not sRGB without a profile have to check for that themselves.
    fn from_matching_icc(bytes: Vec<u8>, color_channels: usize) -> Result<Self, DecodeError> {
        let (color, _) = Self::from_icc(bytes, false)?;
        Ok(if color.is_mismatched_icc(color_channels) {
            Self::srgb()
        } else {
            color
        })
    }

    /// Whether this is a profile that [`icc_is_mismatched`].
    pub(super) fn is_mismatched_icc(&self, color_channels: usize) -> bool {
        matches!(self, Self::Icc(bytes) if icc_is_mismatched(bytes, color_channels))
    }

    /// Size of the profile that this holds.
    pub(super) fn icc_bytes(&self) -> usize {
        match self {
            Self::Icc(bytes) => bytes.len(),
            _ => 0,
        }
    }

    /// Whether the samples are codes of a narrow range that is not expanded yet.
    pub(super) const fn is_narrow_range(&self) -> bool {
        matches!(
            self,
            Self::Enumerated {
                narrow_range: true,
                ..
            } | Self::CicpFallback {
                narrow_range: true,
                ..
            }
        )
    }
}

/// Whether an ICC profile describes another number of color channels than the image
/// has: 1 for gray, 3 for RGB and 4 for CMYK. It says nothing about the samples then,
/// so the image counts as one without a profile, as in `src/decode/pipeline.rs`.
/// Profiles of any other color space are left to the CMS, which rejects them.
pub(super) fn icc_is_mismatched(icc: &[u8], color_channels: usize) -> bool {
    let channels = match icc.get(16..20) {
        Some(b"GRAY") => 1,
        Some(b"RGB ") => 3,
        Some(b"CMYK") => 4,
        _ => return false,
    };
    channels != color_channels
}

/// The color channels that a profile of an image has to describe. Some RGB decoders
/// leave an unused fourth channel.
const fn profile_channels(is_cmyk: bool, is_gray: bool) -> usize {
    if is_cmyk {
        4
    } else if is_gray {
        1
    } else {
        3
    }
}

/// The primaries, transfer, matrix and range flag in the `cicp` tag of an ICC
/// profile, if it declares PQ or HLG. `None` also for bytes that are no profile,
/// which `moxcms` rejects later.
///
/// INVARIANT: reads the bytes as ICC.1:2022 lays them out, because `moxcms` drops
/// a tag that it finds unusable, keeps only the last of several, and takes every
/// invalid range flag as narrow. The profile's SDR LUTs would then be used without
/// an error (`unusable_hdr_icc_profiles_are_errors`).
fn icc_hdr_cicp(icc: &[u8]) -> Result<Option<[u8; 4]>, DecodeError> {
    let u32_at = |bytes: &[u8], offset: usize| {
        let bytes = bytes.get(offset..)?.first_chunk()?;
        Some(usize_from_u32(u32::from_be_bytes(*bytes)))
    };
    // The tag count follows the header of 128 bytes, then 12 bytes per tag: its
    // signature, offset and size.
    let tags = || {
        let length = u32_at(icc, 128)?.checked_mul(12)?;
        icc.get(132..)?.get(..length)
    };
    let Some(tags) = tags().filter(|_| icc[36..40] == *b"acsp") else {
        return Ok(None);
    };
    let mut entries = tags
        .as_chunks::<12>()
        .0
        .iter()
        .filter(|entry| entry.starts_with(b"cicp"));
    let Some(entry) = entries.next() else {
        return Ok(None);
    };
    // `moxcms` ignores the size that the header declares. It matters only here,
    // so profiles without the tag keep opening whatever they declare.
    let tags_end = 132 + tags.len();
    let Some(profile) = u32_at(icc, 0)
        .filter(|&size| size >= tags_end)
        .and_then(|size| icc.get(..size))
    else {
        return Err(profile_error(
            "ICC profile with a cicp tag declares a wrong size",
        ));
    };
    if entries.next().is_some() {
        return Err(profile_error("ICC profile has several cicp tags"));
    }
    let tag = || {
        let offset = u32_at(entry, 4).filter(|&offset| offset >= tags_end)?;
        let data = profile.get(offset..)?;
        data.get(..u32_at(entry, 8)?)?.first_chunk::<12>()
    };
    // The type signature and four reserved bytes come before the values.
    let Some([b'c', b'i', b'c', b'p', _, _, _, _, cicp @ ..]) = tag() else {
        return Err(profile_error("ICC profile has a malformed cicp tag"));
    };
    if !matches!(cicp[1], 16 | 18) {
        return Ok(None);
    }
    if icc[16..20] != *b"RGB " {
        return Err(profile_error("only RGB ICC profiles can declare PQ or HLG"));
    }
    if !matches!(&icc[12..16], b"scnr" | b"mntr") {
        return Err(profile_error(
            "only input and display ICC profiles can declare PQ or HLG",
        ));
    }
    if cicp[3] > 1 {
        return Err(profile_error(format!(
            "invalid range flag {} in the cicp tag of an ICC profile",
            cicp[3]
        )));
    }
    Ok(Some(*cicp))
}

/// HLG (18) requires the mastering peak from `mDCv`. PQ (16) can fall back to `cLLi`
/// above reference white.
pub(super) fn resolve_hdr_intensity_target(
    transfer_code: u8,
    mdcv_max_nits: Option<f64>,
    clli_max_nits: Option<f64>,
) -> Option<SourceIntensityTarget> {
    match transfer_code {
        16 => {
            if let Some(nits) = mdcv_max_nits
                && let Some(target) = SourceIntensityTarget::new(nits)
            {
                return Some(target);
            }
            if let Some(nits) = clli_max_nits
                && nits > f64::from(HDR_REFERENCE_WHITE_NITS)
                && let Some(target) = SourceIntensityTarget::new(nits)
            {
                return Some(target);
            }
            None
        }
        18 => mdcv_max_nits.and_then(SourceIntensityTarget::new),
        _ => None,
    }
}

/// Default to 10,000 nits for PQ, 1,000 for the HLG OOTF and 203 otherwise.
fn effective_intensity_target(
    dynamic_range: SourceDynamicRange,
    declared: Option<SourceIntensityTarget>,
) -> SourceIntensityTarget {
    declared.unwrap_or_else(|| match dynamic_range {
        SourceDynamicRange::Pq => {
            SourceIntensityTarget::new(f64::from(PQ_PEAK_NITS)).expect("PQ peak nits is valid")
        }
        SourceDynamicRange::Hlg => SourceIntensityTarget::FALLBACK,
        SourceDynamicRange::Sdr | SourceDynamicRange::Linear => {
            SourceIntensityTarget::REFERENCE_WHITE
        }
    })
}

/// Format-neutral intermediate decoded image passed to [`finalize`].
pub(super) struct RawImage<'a> {
    pub(super) svg: Option<Arc<super::svg::SvgSource>>,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) pixels: PixelData,
    pub(super) alpha: AlphaMode,
    pub(super) is_cmyk: bool,
    pub(super) orientation: Orientation,
    pub(super) color: ColorSpec,
    /// Intensity target declared by the file (`None` when undeclared).
    pub(super) intensity_target: Option<SourceIntensityTarget>,
    /// Calibration of linear value `1.0` when `SourceDynamicRange::Linear`.
    pub(super) linear_unit: Option<LinearUnit>,
    pub(super) exif: Option<ExifMetadata>,
    pub(super) xmp: Option<XmpMetadata>,
    /// Linear float formats (EXR, Radiance HDR, float TIFF) can carry `NaN`,
    /// `±Inf`, or values beyond `f16::MAX`. Sanitizing avoids spurious decode
    /// failures while preserving finite negative out-of-gamut colors.
    pub(super) sanitize_non_finite: bool,
    /// Clamp integer SDR samples to `[0, 1]` before conversion.
    pub(super) clamp_to_nominal_range: bool,
    /// Optional HDR gain map to apply when the requested rendition differs from
    /// the base image's rendition.
    pub(super) gain_map: Option<GainMapCandidate<'a>>,
}

impl RawImage<'_> {
    /// The pixels and the profile, which stay until the image is converted.
    fn held_bytes(&self) -> u64 {
        u64_from_usize(self.pixels.byte_len())
            .saturating_add(u64_from_usize(self.color.icc_bytes()))
    }

    /// Detaches the image from the file's bytes, so they can be freed. Returns
    /// it unchanged if its gain map is still to be decoded from them.
    #[expect(clippy::result_large_err)] // `Err` holds the image, moved once per decode.
    pub(super) fn into_owned(self) -> Result<RawImage<'static>, Self> {
        let gain_map = match self.gain_map {
            Some(GainMapCandidate::Deferred { .. }) => return Err(self),
            Some(GainMapCandidate::Skipped(reason)) => Some(GainMapCandidate::Skipped(reason)),
            None => None,
        };
        Ok(RawImage {
            svg: self.svg,
            width: self.width,
            height: self.height,
            pixels: self.pixels,
            alpha: self.alpha,
            is_cmyk: self.is_cmyk,
            orientation: self.orientation,
            color: self.color,
            intensity_target: self.intensity_target,
            linear_unit: self.linear_unit,
            exif: self.exif,
            xmp: self.xmp,
            sanitize_non_finite: self.sanitize_non_finite,
            clamp_to_nominal_range: self.clamp_to_nominal_range,
            gain_map,
        })
    }
}

/// Strips an optional `"Exif\0\0"` prefix so [`crate::metadata::parse_exif`]
/// always sees the raw TIFF header at offset 0.
pub(super) fn strip_exif_prefix(bytes: &[u8]) -> &[u8] {
    bytes.strip_prefix(b"Exif\0\0").unwrap_or(bytes)
}

/// Extracts EXIF `Tag::Orientation` (1..=8) from raw TIFF bytes.
pub(super) fn extract_exif_orientation(raw_tiff: &[u8]) -> Orientation {
    ExifBlock::read(strip_exif_prefix(raw_tiff), &[Tag::Orientation])
        .ok()
        .and_then(|block| block.value(Tag::Orientation)?.unsigned())
        .and_then(|value| u16::try_from(value).ok())
        .map_or(Orientation::Identity, Orientation::from_exif)
}

/// Validates non-zero dimensions and overflow safety.
pub(super) fn validate_dimensions(width: u32, height: u32) -> Result<(), DecodeError> {
    if width == 0 || height == 0 {
        Err(DecodeError::InvalidDimensions { width, height })
    } else {
        checked_pixel_count(width, height)?
            .checked_mul(CANONICAL_BYTES_PER_PIXEL)
            .ok_or(DecodeError::SizeOverflow)
            .map(|_| ())
    }
}

/// Pixels that a preview keeps per thumbnail pixel in each direction when it is
/// decoded or drawn at a reduced size. Codecs and antialiasing average encoded
/// values, while the thumbnail averages light in boxes of whole pixels, so fine
/// detail changes more the smaller the preview is. With 2, small text in JPEGs
/// and thin lines in SVGs looked visibly uneven.
pub(super) const PREVIEW_OVERSAMPLING: u32 = 4;

/// What a decode produces, which decides the memory it is checked for.
#[derive(Clone, Copy, Debug)]
pub(super) enum DecodeTarget {
    /// The whole image. A prefetched one must fit `maximum_retained_bytes`.
    Image { maximum_retained_bytes: Option<u64> },
    /// Only the coarse preview, which [`finalize_preview`] makes, for a
    /// thumbnail that fits `bounds`.
    Preview { bounds: (u32, u32) },
}

impl DecodeTarget {
    /// What a decode may retain. Formats that check it themselves check a preview
    /// as a whole image, which needs more memory, and it retains nothing.
    pub(super) const fn maximum_retained_bytes(self) -> Option<u64> {
        match self {
            Self::Image {
                maximum_retained_bytes,
            } => maximum_retained_bytes,
            Self::Preview { .. } => None,
        }
    }

    /// Checks the memory for an oriented image before its decoder allocates it.
    /// `decoded_bytes` is the size of the pixels in [`RawImage`], and
    /// `codec_bytes` of what is only needed to decode them.
    ///
    /// INVARIANT: a preview is allowed whenever the whole image is, since it never
    /// holds more (`previews_are_allowed_wherever_the_image_is`). Beyond that, only
    /// previews charge `codec_bytes`. The check for a whole
    /// image includes the canonical store, which is allocated after the codec is
    /// done and leaves it room. Without that store, a decoder must name every
    /// buffer that grows with the image (`previews_charge_codec_buffers`).
    ///
    /// KNOWN EXCEPTION: a preview of an extremely wide PNG that only the check for the
    /// whole image allows can take more than the ceiling, because the row buffer of
    /// `png` holds its old copy while it grows. It was about a row in the one image that
    /// is measured (`previews_of_a_very_wide_png_count_the_rows_of_the_codec`). The
    /// buffer doubles, so wider images can take more, and one row is no general bound.
    pub(super) fn validate_memory(
        self,
        width: u32,
        height: u32,
        stored_channels: usize,
        decoded_bytes: u64,
        codec_bytes: u64,
        limits: DecodeLimits,
    ) -> Result<(), DecodeError> {
        match self {
            Self::Image {
                maximum_retained_bytes,
            } => validate_image_memory(
                width,
                height,
                stored_channels,
                decoded_bytes,
                limits,
                maximum_retained_bytes,
            ),
            Self::Preview { .. } => {
                validate_dimensions(width, height)?;
                let conversion = estimated_preview_bytes(width, height, stored_channels)?;
                let required = decoded_bytes
                    .checked_add(codec_bytes.max(conversion))
                    .ok_or(DecodeError::SizeOverflow)?;
                validate_ceiling(required, limits).or_else(|error| {
                    validate_image_memory(
                        width,
                        height,
                        stored_channels,
                        decoded_bytes,
                        limits,
                        None,
                    )
                    .map_err(|_| error)
                })
            }
        }
    }
}

pub(super) fn validate_ceiling(required: u64, limits: DecodeLimits) -> Result<(), DecodeError> {
    let limit = u64_from_usize(limits.memory_ceiling_bytes);
    if required > limit {
        return Err(DecodeError::OutputMemoryLimit { required, limit });
    }
    Ok(())
}

/// What `live_bytes` leave of the memory limit.
pub(super) fn remaining_bytes(
    limits: DecodeLimits,
    live_bytes: impl IntoIterator<Item = u64>,
) -> usize {
    let live = live_bytes.into_iter().fold(0, u64::saturating_add);
    limits
        .memory_ceiling_bytes
        .saturating_sub(usize::try_from(live).unwrap_or(usize::MAX))
}

/// Validates that the decoded intermediate buffer (if any), canonical storage
/// of `stored_channels` (see [`AlphaMode::stored_channels`]), coarse preview,
/// and conversion scratch fit within `limits` and `maximum_retained_bytes`.
pub(super) fn validate_image_memory(
    width: u32,
    height: u32,
    stored_channels: usize,
    extra_decode_bytes: u64,
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
) -> Result<(), DecodeError> {
    validate_dimensions(width, height)?;
    let retained = estimated_memory_cost_bytes(width, height, stored_channels)?;
    let scratch = estimated_conversion_scratch_bytes(width, height)?;
    let required_with_scratch = retained
        .checked_add(scratch)
        .and_then(|bytes| bytes.checked_add(extra_decode_bytes))
        .ok_or(DecodeError::SizeOverflow)?;
    validate_ceiling(required_with_scratch, limits)?;
    validate_retained_bytes(retained, maximum_retained_bytes)
}

fn validate_retained_bytes(
    retained: u64,
    maximum_retained_bytes: Option<u64>,
) -> Result<(), DecodeError> {
    if let Some(available) = maximum_retained_bytes
        && retained > available
    {
        return Err(DecodeError::PrefetchTooLarge {
            required: retained,
            available,
        });
    }
    Ok(())
}

/// Larger buffers are cleared by several threads.
pub(super) const SERIAL_CLEAR_BYTES: usize = mib_to_usize_bytes(1);

pub(super) fn allocate_vec<T: Clone + Default + Send>(
    count: usize,
    canonical: bool,
) -> Result<Vec<T>, DecodeError> {
    let required = count
        .checked_mul(size_of::<T>())
        .ok_or(DecodeError::SizeOverflow)?;
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(count).map_err(|source| {
        if canonical {
            DecodeError::OutputAllocation { required, source }
        } else {
            DecodeError::ScratchAllocation { required, source }
        }
    })?;
    if required > SERIAL_CLEAR_BYTES {
        // The first write to each page makes the kernel supply it, which takes
        // longer than the conversion of a large image when one thread does it.
        buffer.par_extend(rayon::iter::repeat_n(T::default(), count));
    } else {
        buffer.resize_with(count, T::default);
    }
    Ok(buffer)
}

/// A copy that takes no more than its size and fails if there is no memory for it.
pub(super) fn copy_bytes(bytes: &[u8]) -> Result<Vec<u8>, DecodeError> {
    let mut copy = Vec::new();
    copy.try_reserve_exact(bytes.len())
        .map_err(|source| DecodeError::ScratchAllocation {
            required: bytes.len(),
            source,
        })?;
    copy.extend_from_slice(bytes);
    Ok(copy)
}

/// How to convert the pixels of a [`RawImage`].
struct Conversion {
    processor: ColorProcessor,
    color_encoding: SourceColorEncoding,
    source_dynamic_range: SourceDynamicRange,
    color_channels: usize,
    gain_map: Option<PreparedGainMap>,
    gain_map_status: Option<GainMapStatus>,
}

impl Conversion {
    /// Checks the pixels, decodes the gain map if `rendition` needs it, and
    /// resolves the color profile. `gain_map_budget` is what the samples of the gain map
    /// may take beside everything that the conversion needs. It gets the scratch memory of
    /// the conversion if that is known, and otherwise `u64::MAX`.
    fn prepare(
        raw: &mut RawImage<'_>,
        gain_map_budget: impl FnOnce(&RawImage<'_>, u64) -> usize,
        limits: DecodeLimits,
        rendition: &dyn Fn() -> Rendition,
    ) -> Result<Self, DecodeError> {
        let (color_channels, is_gray) = validate_raw_pixels(raw)?;

        // Before the gain map, which depends on the range and space of the base.
        if let ColorSpec::Icc(bytes) = &mut raw.color {
            let channels = profile_channels(raw.is_cmyk, is_gray);
            raw.color = ColorSpec::from_matching_icc(std::mem::take(bytes), channels)?;
        }
        let base_dynamic_range = match &raw.color {
            ColorSpec::Enumerated { transfer, .. } => transfer.dynamic_range(),
            ColorSpec::XyzLinear { .. } => SourceDynamicRange::Linear,
            ColorSpec::Icc(_) | ColorSpec::CicpFallback { .. } => SourceDynamicRange::Sdr,
        };
        if raw.is_cmyk
            && matches!(
                base_dynamic_range,
                SourceDynamicRange::Pq | SourceDynamicRange::Hlg
            )
        {
            return Err(profile_error("CMYK image with a PQ or HLG profile"));
        }
        let decode_limits = DecodeLimits {
            memory_ceiling_bytes: remaining_bytes(limits, [raw.held_bytes()]),
        };
        let gain_map_candidate = raw.gain_map.take();
        let raw = &*raw;
        let gain_map_budget = |space: &gain_map::ApplicationSpace| {
            let target = space.cms_target_profile.as_ref();
            let scratch = known_scratch_bytes(raw, color_channels, is_gray, target);
            gain_map_budget(raw, scratch)
        };
        let (gain_map, gain_map_status) = gain_map::prepare(
            gain_map_candidate,
            &raw.color,
            base_dynamic_range,
            is_gray || raw.is_cmyk,
            gain_map_budget,
            decode_limits,
            rendition,
        );

        let cms_target = gain_map
            .as_ref()
            .and_then(|gm| gm.space.cms_target_profile.as_ref());
        let ResolvedColor {
            processor,
            color_encoding,
            source_dynamic_range,
        } = ColorProcessor::resolve(raw, color_channels, is_gray, cms_target)?;

        if raw.alpha == AlphaMode::Associated
            && matches!(
                source_dynamic_range,
                SourceDynamicRange::Pq | SourceDynamicRange::Hlg
            )
        {
            return Err(DecodeError::UnsupportedAssociatedAlphaEncoding);
        }
        Ok(Self {
            processor,
            color_encoding,
            source_dynamic_range,
            color_channels,
            gain_map,
            gain_map_status,
        })
    }
}

/// Converts a format-neutral [`RawImage`] into XL-View's canonical
/// [`DecodedImage`].
pub(super) fn finalize(
    mut raw: RawImage<'_>,
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
    rendition: &dyn Fn() -> Rendition,
) -> DecodeResult {
    let (out_w, out_h) = raw.orientation.oriented_dimensions(raw.width, raw.height);
    let tree_bytes = raw.svg.as_ref().map_or(0, |svg| svg.retained_bytes());
    let stored_channels = raw.alpha.stored_channels();
    // Check prefetch against the combined retained cost below. Here the
    // tree counts towards the working memory needed during conversion.
    validate_image_memory(
        out_w,
        out_h,
        stored_channels,
        u64_from_usize(tree_bytes),
        limits,
        None,
    )?;
    let retained = estimated_memory_cost_bytes(out_w, out_h, stored_channels)?
        .saturating_add(u64_from_usize(tree_bytes));
    validate_retained_bytes(retained, maximum_retained_bytes)?;
    let scratch = estimated_conversion_scratch_bytes(out_w, out_h)?;
    // INVARIANT: the gain map stays beside all of this until the image is converted
    // (`avif_gain_maps_count_beside_the_base_image`).
    let gain_map_budget = |raw: &RawImage<'_>, known_scratch: u64| {
        remaining_bytes(
            limits,
            [retained, scratch.min(known_scratch), raw.held_bytes()],
        )
    };

    let Conversion {
        processor,
        color_encoding,
        source_dynamic_range,
        color_channels,
        gain_map,
        gain_map_status,
    } = Conversion::prepare(&mut raw, gain_map_budget, limits, rendition)?;

    let linear_unit = if source_dynamic_range == SourceDynamicRange::Linear {
        Some(raw.linear_unit.unwrap_or(LinearUnit {
            nits: HDR_REFERENCE_WHITE_NITS,
            assumed: true,
        }))
    } else {
        None
    };

    let (store, stats) = convert_and_orient(
        &raw,
        out_w,
        out_h,
        &processor,
        color_channels,
        gain_map.as_ref(),
    )?;

    let effective_target = effective_intensity_target(source_dynamic_range, raw.intensity_target);
    let (source_peak, hdr_source) = resolve_peak_and_hdr(
        source_dynamic_range,
        effective_target,
        gain_map.as_ref(),
        stats.presentation_peak(),
    );

    let memory_cost_bytes = store.memory_cost_bytes().saturating_add(tree_bytes);
    validate_retained_bytes(u64_from_usize(memory_cost_bytes), maximum_retained_bytes)?;
    #[expect(clippy::cast_possible_truncation)] // ToneMappingMetadata stores f32 nits.
    let tone_mapping = raw.intensity_target.map(|target| ToneMappingMetadata {
        intensity_target_nits: target.nits() as f32,
    });
    let metadata = ImageMetadata {
        color_encoding,
        tone_mapping,
        exif: raw.exif,
        xmp: raw.xmp,
    };

    let (width, height) = raw
        .svg
        .as_ref()
        .map_or((out_w, out_h), |svg| svg.logical_dimensions());
    Ok(Arc::new(DecodedImage {
        svg: raw.svg,
        store: Arc::new(store),
        width,
        height,
        source_dynamic_range,
        source_peak,
        histogram: stats.histogram,
        intensity_target: raw.intensity_target,
        linear_unit,
        hdr_source,
        gain_map: gain_map_status,
        metadata,
        memory_cost_bytes,
    }))
}

/// Makes only the coarse preview of the SDR rendition, bit for bit the one that
/// [`finalize`] makes, without ever holding the canonical image.
pub(super) fn finalize_preview(
    mut raw: RawImage<'_>,
    limits: DecodeLimits,
) -> Result<DecodedPreview, DecodeError> {
    let (out_w, out_h) = raw.orientation.oriented_dimensions(raw.width, raw.height);
    validate_dimensions(out_w, out_h)?;
    let tree_bytes = raw.svg.as_ref().map_or(0, |svg| svg.retained_bytes());
    let required = estimated_preview_bytes(out_w, out_h, raw.alpha.stored_channels())?
        .saturating_add(u64_from_usize(raw.pixels.byte_len()))
        .saturating_add(u64_from_usize(tree_bytes));
    // The whole image keeps its pixels out of this sum, so either can be smaller.
    let retained = estimated_memory_cost_bytes(out_w, out_h, raw.alpha.stored_channels())?
        .saturating_add(u64_from_usize(tree_bytes));
    let scratch = estimated_conversion_scratch_bytes(out_w, out_h)?;
    let whole_image = retained.saturating_add(scratch);
    let limit = u64_from_usize(limits.memory_ceiling_bytes);
    let counted = if whole_image <= limit {
        whole_image
    } else {
        required
    };
    validate_ceiling(counted, limits)?;
    // Where the whole image fits with its pixels, it decides how large a gain map may be, or
    // the colors would differ.
    let fits_whole = whole_image.saturating_add(raw.held_bytes()) <= limit;
    let gain_map_budget = |raw: &RawImage<'_>, known_scratch: u64| {
        if fits_whole {
            remaining_bytes(
                limits,
                [retained, scratch.min(known_scratch), raw.held_bytes()],
            )
        } else {
            remaining_bytes(limits, [required])
        }
    };
    let conversion = Conversion::prepare(&mut raw, gain_map_budget, limits, &|| Rendition::Sdr)?;

    let (width, height, pixels, stats) = convert_preview(&raw, out_w, out_h, &conversion)?;
    let effective_target =
        effective_intensity_target(conversion.source_dynamic_range, raw.intensity_target);
    let (source_peak, _) = resolve_peak_and_hdr(
        conversion.source_dynamic_range,
        effective_target,
        conversion.gain_map.as_ref(),
        stats.presentation_peak(),
    );
    Ok(DecodedPreview {
        width,
        height,
        pixels,
        source_peak,
    })
}

fn validate_raw_pixels(raw: &RawImage<'_>) -> Result<(usize, bool), DecodeError> {
    let total_channels = raw.pixels.channels();
    let has_alpha = raw.alpha != AlphaMode::Opaque;
    let color_channels = if has_alpha {
        total_channels
            .checked_sub(1)
            .ok_or_else(|| profile_error("alpha image has zero color channels"))?
    } else {
        total_channels
    };
    let is_gray = !raw.is_cmyk && color_channels == 1;
    let expected_pixels = checked_pixel_count(raw.width, raw.height)?;
    let expected_samples = expected_pixels
        .checked_mul(total_channels)
        .ok_or(DecodeError::SizeOverflow)?;
    let actual_samples = match &raw.pixels {
        PixelData::PlanarRgb16(planes) => {
            if planes.dimensions() != (raw.width, raw.height) {
                return Err(profile_error("planar RGB dimensions do not match image"));
            }
            expected_samples
        }
        PixelData::U8 { samples, .. } => samples.len(),
        PixelData::U16 { samples, .. } => samples.len(),
        PixelData::F32 { samples, .. } => samples.len(),
    };
    if actual_samples < expected_samples {
        return Err(DecodeError::Decoder(Box::new(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "decoded pixel buffer is shorter than image dimensions",
        ))));
    }
    Ok((color_channels, is_gray))
}

fn resolve_peak_and_hdr(
    source_dynamic_range: SourceDynamicRange,
    intensity_target: SourceIntensityTarget,
    prepared_gain_map: Option<&PreparedGainMap>,
    presentation_peak: f32,
) -> (SourceIntensityTarget, bool) {
    let shows_sdr = prepared_gain_map.map_or(
        source_dynamic_range == SourceDynamicRange::Sdr,
        |gain_map| gain_map.reconstructs_sdr,
    );
    if shows_sdr {
        return (SourceIntensityTarget::REFERENCE_WHITE, false);
    }
    let peak = measured_source_peak(presentation_peak);
    let hdr = if prepared_gain_map.is_some() {
        peak.nits() > f64::from(HDR_REFERENCE_WHITE_NITS)
    } else {
        match source_dynamic_range {
            SourceDynamicRange::Sdr => false,
            SourceDynamicRange::Linear => peak.nits() > f64::from(HDR_REFERENCE_WHITE_NITS),
            SourceDynamicRange::Pq | SourceDynamicRange::Hlg => {
                intensity_target.nits() > f64::from(HDR_REFERENCE_WHITE_NITS)
            }
        }
    };
    (peak, hdr)
}

enum ColorTransformKind {
    Direct {
        transfer: TransferSpec,
        matrix: Option<[[f32; 3]; 3]>,
        narrow_range: bool,
        naive_cmyk: bool,
    },
    MoxCms {
        transform: Arc<TransformF32Executor>,
        input_channels: usize,
        input_range: Option<RangeInclusive<f32>>,
        narrow_range: bool,
        /// A matrix profile whose curves the transform computes for each pixel,
        /// which makes [`ChannelTables`] worth trying.
        computes_curves: bool,
    },
}

struct ResolvedColor {
    processor: ColorProcessor,
    color_encoding: SourceColorEncoding,
    source_dynamic_range: SourceDynamicRange,
}

struct ColorProcessor {
    kind: ColorTransformKind,
    scale: f32,
    hlg_gamma: Option<f32>,
    base_luma_weights: [f32; 3],
    associated: bool,
    sanitize_non_finite: bool,
    clamp_to_nominal_range: bool,
}

impl ColorProcessor {
    #[expect(clippy::cast_possible_truncation)] // Intensity target in nits fits f32 cleanly.
    fn resolve(
        raw: &RawImage<'_>,
        color_channels: usize,
        is_gray: bool,
        cms_target_override: Option<&ColorProfile>,
    ) -> Result<ResolvedColor, DecodeError> {
        let linear_scale = raw
            .linear_unit
            .map_or(1.0, |unit| unit.nits / HDR_REFERENCE_WHITE_NITS);

        match &raw.color {
            ColorSpec::Enumerated {
                primaries,
                transfer,
                primaries_label,
                white_point_label,
                transfer_label,
                narrow_range,
            } => {
                let dynamic_range = transfer.dynamic_range();
                let intensity =
                    effective_intensity_target(dynamic_range, raw.intensity_target).nits() as f32;
                let (scale, hlg_gamma) = match dynamic_range {
                    SourceDynamicRange::Sdr => (1.0, None),
                    SourceDynamicRange::Linear => (linear_scale, None),
                    SourceDynamicRange::Pq => (PQ_PEAK_NITS / HDR_REFERENCE_WHITE_NITS, None),
                    SourceDynamicRange::Hlg => (
                        intensity / HDR_REFERENCE_WHITE_NITS,
                        Some(hlg_system_gamma(intensity)),
                    ),
                };
                let matrix = if is_gray {
                    None
                } else {
                    primaries.to_bt2020_matrix()?
                };
                let encoding = SourceColorEncoding::Enumerated {
                    color_space: if raw.is_cmyk {
                        "CMYK"
                    } else if is_gray {
                        "Grayscale"
                    } else {
                        "RGB"
                    }
                    .to_owned(),
                    white_point: white_point_label.clone(),
                    primaries: (!is_gray).then(|| primaries_label.clone()),
                    transfer_function: transfer_label.clone(),
                };
                Ok(ResolvedColor {
                    processor: Self {
                        kind: ColorTransformKind::Direct {
                            transfer: *transfer,
                            matrix,
                            narrow_range: *narrow_range,
                            naive_cmyk: raw.is_cmyk,
                        },
                        scale,
                        hlg_gamma,
                        base_luma_weights: primaries.luminance_weights(),
                        associated: raw.alpha == AlphaMode::Associated,
                        sanitize_non_finite: raw.sanitize_non_finite,
                        clamp_to_nominal_range: raw.clamp_to_nominal_range,
                    },
                    color_encoding: encoding,
                    source_dynamic_range: dynamic_range,
                })
            }
            ColorSpec::XyzLinear {
                white,
                white_point_label,
            } => Self::resolve_xyz_linear(raw, *white, white_point_label, linear_scale),
            ColorSpec::Icc(bytes) => {
                Self::resolve_icc(raw, bytes, color_channels, cms_target_override)
            }
            ColorSpec::CicpFallback {
                primaries,
                transfer,
                primaries_label,
                white_point_label,
                transfer_label,
                narrow_range,
            } => Self::resolve_cicp_fallback(
                raw,
                *primaries,
                *transfer,
                primaries_label,
                white_point_label,
                transfer_label,
                *narrow_range,
                is_gray,
            ),
        }
    }

    fn resolve_xyz_linear(
        raw: &RawImage<'_>,
        white: [f64; 2],
        white_point_label: &str,
        linear_scale: f32,
    ) -> Result<ResolvedColor, DecodeError> {
        let matrix = xyz_to_bt2020_matrix(white)?;
        let encoding = SourceColorEncoding::Enumerated {
            color_space: "XYZ".to_owned(),
            white_point: white_point_label.to_owned(),
            primaries: Some("CIE XYZ".to_owned()),
            transfer_function: "Linear".to_owned(),
        };
        Ok(ResolvedColor {
            processor: Self {
                kind: ColorTransformKind::Direct {
                    transfer: TransferSpec::Linear,
                    matrix: Some(matrix),
                    narrow_range: false,
                    naive_cmyk: false,
                },
                scale: linear_scale,
                hlg_gamma: None,
                base_luma_weights: BT2020_LUMA_F32,
                associated: raw.alpha == AlphaMode::Associated,
                sanitize_non_finite: raw.sanitize_non_finite,
                clamp_to_nominal_range: false,
            },
            color_encoding: encoding,
            source_dynamic_range: SourceDynamicRange::Linear,
        })
    }

    fn resolve_icc(
        raw: &RawImage<'_>,
        bytes: &[u8],
        color_channels: usize,
        cms_target_override: Option<&ColorProfile>,
    ) -> Result<ResolvedColor, DecodeError> {
        let source = ColorProfile::new_from_slice(bytes).map_err(profile_error)?;
        // `ColorSpec::from_matching_icc` has already replaced these.
        if icc_hdr_cicp(bytes)?.is_some() {
            return Err(profile_error("unresolved PQ/HLG ICC profile"));
        }
        if icc_is_mismatched(bytes, profile_channels(raw.is_cmyk, color_channels == 1)) {
            return Err(profile_error("ICC profile for other color channels"));
        }
        let (input_layout, input_channels, space_label) = match source.color_space {
            DataColorSpace::Rgb => (Layout::Rgb, 3, "RGB"),
            DataColorSpace::Gray => (Layout::Gray, 1, "Grayscale"),
            DataColorSpace::Cmyk => (Layout::Rgba, 4, "CMYK"),
            _ => {
                return Err(profile_error(
                    "only RGB, grayscale, and CMYK ICC profiles are supported",
                ));
            }
        };
        let default_target;
        let target = if let Some(target_override) = cms_target_override {
            target_override
        } else {
            default_target = working_bt2020_linear_profile();
            &default_target
        };
        let lut = source.lut_a_to_b_perceptual.is_some()
            || source.lut_a_to_b_colorimetric.is_some()
            || source.lut_a_to_b_saturation.is_some();
        let transform = source
            .create_transform_f32(
                input_layout,
                target,
                Layout::Rgb,
                TransformOptions {
                    rendering_intent: profile_intent(bytes),
                    prefer_fixed_point: false,
                    allow_extended_range_rgb_xyz: true,
                    // The default rounds the input of lookup tables to 8 bits, also for
                    // 16-bit images (`icc_tables_keep_more_than_8_bits`).
                    barycentric_weight_scale: BarycentricWeightScale::High,
                    ..Default::default()
                },
            )
            .map_err(profile_error)?;
        let computes_curves =
            !lut && source.color_space == DataColorSpace::Rgb && computes_curves_from_zero(&source);
        let mut bounded_below = lut || source.color_space == DataColorSpace::Cmyk;
        let mut bounded_above = lut || source.color_space == DataColorSpace::Cmyk;
        if !bounded_below || !bounded_above {
            let support = supported_input_range(transform.as_ref(), input_channels);
            bounded_below |= !support.below_zero;
            bounded_above |= !support.above_one;
        }
        let encoding = SourceColorEncoding::Icc {
            color_space: space_label.to_owned(),
            description: source.description.as_ref().and_then(icc_description),
            profile_bytes: bytes.len(),
        };
        Ok(ResolvedColor {
            processor: Self {
                kind: ColorTransformKind::MoxCms {
                    transform,
                    input_channels,
                    input_range: input_range(bounded_below, bounded_above),
                    narrow_range: false,
                    computes_curves,
                },
                scale: 1.0,
                hlg_gamma: None,
                base_luma_weights: BT2020_LUMA_F32,
                associated: raw.alpha == AlphaMode::Associated,
                sanitize_non_finite: raw.sanitize_non_finite,
                clamp_to_nominal_range: raw.clamp_to_nominal_range,
            },
            color_encoding: encoding,
            source_dynamic_range: SourceDynamicRange::Sdr,
        })
    }

    #[expect(clippy::too_many_arguments)]
    fn resolve_cicp_fallback(
        raw: &RawImage<'_>,
        primaries: CicpColorPrimaries,
        transfer: TransferCharacteristics,
        primaries_label: &str,
        white_point_label: &str,
        transfer_label: &str,
        narrow_range: bool,
        is_gray: bool,
    ) -> Result<ResolvedColor, DecodeError> {
        let source = ColorProfile::new_from_cicp(CicpProfile {
            color_primaries: primaries,
            transfer_characteristics: transfer,
            matrix_coefficients: MatrixCoefficients::Identity,
            full_range: !narrow_range,
        });
        let target = working_bt2020_linear_profile();
        let transform = source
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
            .map_err(profile_error)?;
        let support = supported_input_range(transform.as_ref(), 3);
        let encoding = SourceColorEncoding::Enumerated {
            color_space: if is_gray { "Grayscale" } else { "RGB" }.to_owned(),
            white_point: white_point_label.to_owned(),
            primaries: (!is_gray).then(|| primaries_label.to_owned()),
            transfer_function: transfer_label.to_owned(),
        };
        Ok(ResolvedColor {
            processor: Self {
                kind: ColorTransformKind::MoxCms {
                    transform,
                    input_channels: 3,
                    input_range: input_range(!support.below_zero, !support.above_one),
                    narrow_range,
                    computes_curves: true,
                },
                scale: 1.0,
                hlg_gamma: None,
                base_luma_weights: BT2020_LUMA_F32,
                associated: raw.alpha == AlphaMode::Associated,
                sanitize_non_finite: raw.sanitize_non_finite,
                clamp_to_nominal_range: raw.clamp_to_nominal_range,
            },
            color_encoding: encoding,
            source_dynamic_range: SourceDynamicRange::Sdr,
        })
    }

    /// Whether associated color must be divided by alpha before the transfer.
    ///
    /// For linear associated alpha without a gain map, the 3x3 gamut matrix and
    /// linear scale commute with premultiplication. Keeping RGB premultiplied
    /// preserves additive emissive (`alpha == 0, RGB > 0`) `OpenEXR` pixels and
    /// prevents small-alpha bright pixels from clipping on unpremultiplication.
    fn unpremultiplies(&self, gain_map: Option<&PreparedGainMap>) -> bool {
        let linear = matches!(
            self.kind,
            ColorTransformKind::Direct {
                transfer: TransferSpec::Linear,
                ..
            }
        );
        self.associated && !(linear && gain_map.is_none())
    }

    #[inline]
    fn prepare_sample(
        &self,
        mut value: f32,
        alpha: f32,
        narrow_range: Option<(f32, f32)>,
        unpremultiply: bool,
    ) -> f32 {
        if self.sanitize_non_finite {
            value = sanitize_float(value);
        }
        if let Some((offset, scale)) = narrow_range {
            value = (value - offset) * scale;
        }
        // Expanded linear and HLG signals have valid values outside nominal range.
        if self.clamp_to_nominal_range
            && !(narrow_range.is_some()
                && matches!(
                    self.kind,
                    ColorTransformKind::Direct {
                        transfer: TransferSpec::Linear | TransferSpec::Hlg,
                        ..
                    }
                ))
        {
            value = value.clamp(0.0, 1.0);
        }
        if unpremultiply {
            value = if alpha > 0.0 { value / alpha } else { 0.0 };
        }
        if self.sanitize_non_finite {
            value = sanitize_float(value);
        }
        value
    }

    #[inline]
    fn normalize_with_weights(&self, rgb: &mut [f32; 3], luma_weights: [f32; 3]) {
        let multiplier = self.hlg_gamma.map_or(self.scale, |gamma| {
            let luminance = rgb[0].mul_add(
                luma_weights[0],
                rgb[1].mul_add(luma_weights[1], rgb[2] * luma_weights[2]),
            );
            if luminance > 0.0 {
                luminance.powf(gamma - 1.0) * self.scale
            } else {
                0.0
            }
        });
        for value in rgb {
            let scaled = *value * multiplier;
            *value = if self.sanitize_non_finite {
                sanitize_for_f16(scaled)
            } else {
                scaled
            };
        }
    }

    #[inline]
    fn normalize(&self, rgb: &mut [f32; 3]) {
        self.normalize_with_weights(rgb, BT2020_LUMA_F32);
    }
}

/// The highest code of the samples, if the image has enough of them for a table.
fn transfer_table_max(raw: &RawImage<'_>, color_channels: usize) -> Option<u16> {
    let max = match &raw.pixels {
        PixelData::PlanarRgb16(planes) => planes.max_code(),
        PixelData::U8 { .. } => u16::from(u8::MAX),
        PixelData::U16 { .. } => u16::MAX,
        PixelData::F32 { .. } => return None,
    };
    let samples = checked_pixel_count(raw.width, raw.height)
        .ok()?
        .saturating_mul(color_channels.min(3));
    (samples > usize::from(max)).then_some(max)
}

/// The linear value that [`DirectReader::linear_pixel`] computes for each integer
/// code, without interpolation. `None` when the value also depends on alpha or
/// on other channels, or when the image has fewer samples than codes.
///
/// INVARIANT: the table takes up to 4 bytes per color sample, and together with
/// the 16 bytes per pixel of `convert_band_direct` it fits into the
/// `CONVERSION_FLOATS_PER_PIXEL` that the memory checks count for a CMS.
fn integer_transfer_table(
    raw: &RawImage<'_>,
    processor: &ColorProcessor,
    color_channels: usize,
    gain_map: Option<&PreparedGainMap>,
) -> Result<Option<Vec<f32>>, DecodeError> {
    let ColorTransformKind::Direct {
        transfer,
        narrow_range,
        naive_cmyk: false,
        ..
    } = processor.kind
    else {
        return Ok(None);
    };
    if processor.unpremultiplies(gain_map) {
        return Ok(None);
    }
    let Some(max) = transfer_table_max(raw, color_channels) else {
        return Ok(None);
    };
    let codes = usize::from(max) + 1;
    let narrow_params = narrow_range.then(|| raw.pixels.narrow_range_params());
    let mut table = allocate_vec(codes, false)?;
    table
        .par_iter_mut()
        .zip(0..=max)
        .with_min_len(MIN_CODES_PER_THREAD)
        .for_each(|(entry, code)| {
            let sample = match &raw.pixels {
                PixelData::PlanarRgb16(planes) => planes.normalized(code),
                _ => f32::from(code) / f32::from(max),
            };
            // Alpha only matters for unpremultiplication.
            *entry =
                transfer.to_linear(processor.prepare_sample(sample, 1.0, narrow_params, false));
        });
    Ok(Some(table))
}

/// Whether the transform of a matrix profile computes its curves, and all of them
/// start at 0. It already looks up curves that the profile stores as tables.
///
/// INVARIANT: [`ChannelTables`] add what each channel gives while the others are
/// 0. A matrix can cancel the offsets of curves that start elsewhere, but large
/// ones take the precision, and a sample of colors can miss that
/// (`channel_tables_leave_curves_with_an_offset_to_the_cms`).
fn computes_curves_from_zero(source: &ColorProfile) -> bool {
    let starts_at_zero =
        |curve: Box<dyn ToneCurveEvaluator + Send + Sync>| curve.evaluate_value(0.0).to_bits() == 0;
    let curves = [&source.red_trc, &source.green_trc, &source.blue_trc];
    // The transform prefers the curve of a CICP tag, if there is one.
    let cicp_curve = source.cicp.as_ref().and_then(|cicp| {
        ToneReprCurve::make_cicp_linear_evaluator(cicp.transfer_characteristics).ok()
    });
    cicp_curve.is_none_or(starts_at_zero)
        && curves.into_iter().flatten().all(|curve| {
            !matches!(curve, ToneReprCurve::Lut(table) if table.len() > 1)
                && curve.make_linear_evaluator().is_ok_and(starts_at_zero)
        })
}

/// What each 8-bit code of each channel adds to the linear color. Their sum is
/// what a matrix profile's transform returns: `moxcms` 0.9 computes
/// `r * m[0] + g * m[1] + b * m[2]` one pixel at a time after the curves.
///
/// INVARIANT: the sums have the transform's exact bits
/// (`channel_tables_match_the_cms_bit_for_bit`).
struct ChannelTables([[[f32; 3]; 256]; 3]);

impl ChannelTables {
    /// Where `moxcms` fuses its multiplications and additions, it rounds once
    /// where the sums round twice. The difference can be too rare for the sample
    /// of colors in [`Self::new`], so the tables are never used there.
    const CMS_FUSES: bool = cfg!(any(target_feature = "fma", target_arch = "aarch64"));

    /// `None` when the image or the profile gains nothing from the tables, or
    /// when their sums differ from the transform for a sample of colors. The
    /// curves of a profile must also start at 0, see [`computes_curves_from_zero`].
    fn new(
        raw: &RawImage<'_>,
        processor: &ColorProcessor,
        color_channels: usize,
    ) -> Result<Option<Box<Self>>, DecodeError> {
        let ColorTransformKind::MoxCms {
            transform,
            input_channels: 3,
            input_range,
            narrow_range,
            computes_curves: true,
        } = &processor.kind
        else {
            return Ok(None);
        };
        if Self::CMS_FUSES
            || !matches!(raw.pixels, PixelData::U8 { .. })
            || color_channels != 3
            || processor.associated
            || checked_pixel_count(raw.width, raw.height)? < CHUNK_PIXELS
        {
            return Ok(None);
        }
        let narrow_params = narrow_range.then(|| raw.pixels.narrow_range_params());
        let samples = cms_input_samples(processor, narrow_params);
        if let Some(range) = input_range
            && !samples.iter().all(|sample| range.contains(sample))
        {
            return Ok(None);
        }
        let mut tables = Box::new(Self([[[0.0; 3]; 256]; 3]));
        for (channel, table) in tables.0.iter_mut().enumerate() {
            let mut input = [[samples[0]; 3]; 256];
            for (pixel, sample) in input.iter_mut().zip(samples) {
                pixel[channel] = sample;
            }
            transform
                .transform(input.as_flattened(), table.as_flattened_mut())
                .map_err(profile_error)?;
        }

        // Every code alone, every gray, and colors spread over the whole cube.
        let codes = (0..=u8::MAX).flat_map(|code| {
            let [_, a, b, c] = u32::from(code).wrapping_mul(0x9E37_79B1).to_be_bytes();
            [
                [code, 0, 0],
                [0, code, 0],
                [0, 0, code],
                [code; 3],
                [code, a, b],
                [a, code, c],
                [c, b, code],
                [a, b, c],
            ]
        });
        let input: Vec<[f32; 3]> = codes
            .clone()
            .map(|codes| codes.map(|code| samples[usize::from(code)]))
            .collect();
        let mut expected = vec![[0.0_f32; 3]; input.len()];
        transform
            .transform(input.as_flattened(), expected.as_flattened_mut())
            .map_err(profile_error)?;
        let same = codes.zip(&expected).all(|(codes, expected)| {
            tables.sum(codes).map(f32::to_bits) == expected.map(f32::to_bits)
        });
        Ok(same.then_some(tables))
    }

    fn convert_run(
        &self,
        samples: &[u8],
        channels: usize,
        geometry: &BandGeometry,
        source: SourceRun,
        rgb: &mut [[f32; 3]],
    ) {
        let start = (source.y * geometry.src_width + source.x) * channels;
        if (source.step_x, source.step_y) == (1, 0) {
            let pixels = samples[start..start + rgb.len() * channels].chunks_exact(channels);
            for (rgb, pixel) in rgb.iter_mut().zip(pixels) {
                *rgb = self.sum([pixel[0], pixel[1], pixel[2]]);
            }
        } else {
            for (rgb, (x, y)) in rgb.iter_mut().zip(source.coordinates()) {
                let pixel = &samples[(y * geometry.src_width + x) * channels..][..3];
                *rgb = self.sum([pixel[0], pixel[1], pixel[2]]);
            }
        }
    }

    #[inline]
    fn sum(&self, codes: [u8; 3]) -> [f32; 3] {
        let [red, green, blue] = &self.0;
        let red = red[usize::from(codes[0])];
        let green = green[usize::from(codes[1])];
        let blue = blue[usize::from(codes[2])];
        [
            red[0] + green[0] + blue[0],
            red[1] + green[1] + blue[1],
            red[2] + green[2] + blue[2],
        ]
    }
}

/// The CMS input for each 8-bit code. Alpha only matters for unpremultiplication.
fn cms_input_samples(processor: &ColorProcessor, narrow_params: Option<(f32, f32)>) -> [f32; 256] {
    let mut samples = [0.0; 256];
    for (value, code) in samples.iter_mut().zip(0..=u8::MAX) {
        *value = processor.prepare_sample(f32::from(code) / 255.0, 1.0, narrow_params, false);
    }
    samples
}

/// Results for each code that all bands of an image share.
struct CodeTables {
    transfer: Option<Vec<f32>>,
    channels: Option<Box<ChannelTables>>,
}

impl CodeTables {
    fn new(
        raw: &RawImage<'_>,
        processor: &ColorProcessor,
        color_channels: usize,
        gain_map: Option<&PreparedGainMap>,
    ) -> Result<Self, DecodeError> {
        Ok(Self {
            transfer: integer_transfer_table(raw, processor, color_channels, gain_map)?,
            channels: ChannelTables::new(raw, processor, color_channels)?,
        })
    }
}

fn convert_and_orient(
    raw: &RawImage<'_>,
    out_w: u32,
    out_h: u32,
    processor: &ColorProcessor,
    color_channels: usize,
    gain_map: Option<&PreparedGainMap>,
) -> Result<(DecodedTileStore, PixelStats), DecodeError> {
    let channels = raw.alpha.stored_channels();
    let sample_count = checked_pixel_count(out_w, out_h)?
        .checked_mul(channels)
        .ok_or(DecodeError::SizeOverflow)?;
    let mut samples = allocate_vec::<u16>(sample_count, true)?;
    let downsample = coarse_downsample(out_w, out_h);
    let coarse_width = out_w.div_ceil(downsample);
    let coarse_height = out_h.div_ceil(downsample);
    let mut preview =
        allocate_vec::<CoarsePixel>(checked_pixel_count(coarse_width, coarse_height)?, false)?;
    let coarse_rows_per_worker =
        usize_from_u32(coarse_height).div_ceil(conversion_workers(out_w, out_h));
    let rows_per_worker = coarse_rows_per_worker
        .checked_mul(usize_from_u32(downsample))
        .ok_or(DecodeError::SizeOverflow)?;
    let band_samples = rows_per_worker
        .checked_mul(usize_from_u32(out_w))
        .and_then(|pixels| pixels.checked_mul(channels))
        .ok_or(DecodeError::SizeOverflow)?;

    let tables = CodeTables::new(raw, processor, color_channels, gain_map)?;
    let stats = samples
        .par_chunks_mut(band_samples)
        .zip(preview.par_chunks_mut(coarse_rows_per_worker * usize_from_u32(coarse_width)))
        .enumerate()
        .map(|(band, (band_dst, band_preview))| {
            let start_row = band * rows_per_worker;
            convert_band(
                raw,
                band_dst,
                band_preview,
                start_row,
                out_w,
                out_h,
                downsample,
                processor,
                color_channels,
                gain_map,
                &tables,
            )
        })
        .try_reduce(|| PixelStats::EMPTY, |left, right| Ok(left.merge(&right)))?;

    Ok((
        DecodedTileStore::new(
            out_w,
            out_h,
            coarse_width,
            coarse_height,
            downsample,
            preview,
            samples,
            channels,
        ),
        stats,
    ))
}

/// [`convert_and_orient`] without the canonical image: each worker converts its
/// rows in strips into one small buffer and keeps only their preview. A strip
/// holds whole preview rows, so each preview pixel sums the same pixels in the
/// same order.
fn convert_preview(
    raw: &RawImage<'_>,
    out_w: u32,
    out_h: u32,
    conversion: &Conversion,
) -> Result<(u32, u32, Vec<CoarsePixel>, PixelStats), DecodeError> {
    let downsample = coarse_downsample(out_w, out_h);
    let coarse_width = out_w.div_ceil(downsample);
    let coarse_height = out_h.div_ceil(downsample);
    let mut preview =
        allocate_vec::<CoarsePixel>(checked_pixel_count(coarse_width, coarse_height)?, false)?;
    let coarse_rows_per_worker =
        usize_from_u32(coarse_height).div_ceil(conversion_workers(out_w, out_h));
    let coarse_rows_per_strip = preview_strip_coarse_rows(out_w, downsample);
    let coarse_row = usize_from_u32(coarse_width);
    let row_samples = usize_from_u32(out_w) * raw.alpha.stored_channels();
    let tables = CodeTables::new(
        raw,
        &conversion.processor,
        conversion.color_channels,
        conversion.gain_map.as_ref(),
    )?;

    let stats = preview
        .par_chunks_mut(coarse_rows_per_worker * coarse_row)
        .enumerate()
        .map(|(band, band_preview)| {
            let mut strip = Vec::new();
            let mut stats = PixelStats::EMPTY;
            for (index, strip_preview) in band_preview
                .chunks_mut(coarse_rows_per_strip * coarse_row)
                .enumerate()
            {
                let start_row = (band * coarse_rows_per_worker + index * coarse_rows_per_strip)
                    * usize_from_u32(downsample);
                let rows = (strip_preview.len() / coarse_row * usize_from_u32(downsample))
                    .min(usize_from_u32(out_h) - start_row);
                // The first strip of a band is its largest.
                if strip.is_empty() {
                    strip = allocate_vec::<u16>(rows * row_samples, false)?;
                }
                let strip_stats = convert_band(
                    raw,
                    &mut strip[..rows * row_samples],
                    strip_preview,
                    start_row,
                    out_w,
                    out_h,
                    downsample,
                    &conversion.processor,
                    conversion.color_channels,
                    conversion.gain_map.as_ref(),
                    &tables,
                )?;
                stats = stats.merge(&strip_stats);
            }
            Ok::<_, DecodeError>(stats)
        })
        .try_reduce(|| PixelStats::EMPTY, |left, right| Ok(left.merge(&right)))?;
    Ok((coarse_width, coarse_height, preview, stats))
}

/// Preview rows that a worker converts at a time: about [`CHUNK_PIXELS`], but
/// at least one row.
fn preview_strip_coarse_rows(width: u32, downsample: u32) -> usize {
    let coarse_row_pixels = usize_from_u32(width).saturating_mul(usize_from_u32(downsample));
    (CHUNK_PIXELS / coarse_row_pixels).max(1)
}

/// Pixels converted together without a CMS, unless the image is rotated by 90°.
const DIRECT_BATCH_PIXELS: usize = 1024;
/// Transfer table entries that are worth another thread.
const MIN_CODES_PER_THREAD: usize = 2_048;
/// Rows of an image rotated by 90° that are read together, so that each source row
/// is read several pixels at a time.
const TRANSPOSED_ROWS: usize = 8;

/// Pixels that follow each other in the output, by where they come from.
#[derive(Clone, Copy)]
struct SourceRun {
    x: usize,
    y: usize,
    step_x: isize,
    step_y: isize,
}

impl SourceRun {
    fn coordinates(self) -> impl Iterator<Item = (usize, usize)> {
        let (mut x, mut y) = (self.x, self.y);
        std::iter::repeat_with(move || {
            let current = (x, y);
            x = x.wrapping_add_signed(self.step_x);
            y = y.wrapping_add_signed(self.step_y);
            current
        })
    }
}

struct BandGeometry {
    orientation: Orientation,
    start_row: usize,
    out_width: usize,
    out_height: usize,
    src_width: usize,
    src_height: usize,
    opaque: bool,
    color_channels: usize,
    /// Samples per stored pixel, 3 when `opaque` and 4 otherwise.
    stored_channels: usize,
}

impl BandGeometry {
    fn transposed(&self) -> bool {
        self.orientation.swaps_axes()
    }

    /// Splits the `count` pixels after `first` in the band into runs, and calls
    /// `run` with the place of each among them. In images rotated by 90°, short
    /// runs below each other follow each other, since they are neighbors in the
    /// source.
    fn for_each_run(
        &self,
        first: usize,
        count: usize,
        mut run: impl FnMut(Range<usize>, SourceRun),
    ) {
        let width = self.out_width;
        // INVARIANT: when `count <= width`, no column repeats on two rows in
        // this batch, so vertical tiling cannot reuse cache lines and must be
        // skipped to avoid O(out_width^2) empty iterations on wide transposed
        // images (`wide_transposed_batches_do_not_tile_single_rows`).
        let length = if self.transposed() && count > width {
            TRANSPOSED_ROWS
        } else {
            width
        };
        let end = first + count;
        for left in (0..width).step_by(length) {
            for row in first / width..end.div_ceil(width) {
                let start = (row * width + left).max(first);
                let end = (row * width + (left + length).min(width)).min(end);
                if start >= end {
                    continue;
                }
                let (x, y) = self.orientation.source_coords(
                    start - row * width,
                    self.start_row + row,
                    width,
                    self.out_height,
                );
                let (step_x, step_y) = match self.orientation {
                    Orientation::Identity | Orientation::FlipVertical => (1, 0),
                    Orientation::FlipHorizontal | Orientation::Rotate180 => (-1, 0),
                    Orientation::Transpose | Orientation::Rotate270 => (0, 1),
                    Orientation::Rotate90 | Orientation::Transverse => (0, -1),
                };
                let source = SourceRun {
                    x,
                    y,
                    step_x,
                    step_y,
                };
                run(start - first..end - first, source);
            }
        }
    }
}

#[expect(clippy::too_many_arguments)]
fn convert_band(
    raw: &RawImage<'_>,
    samples: &mut [u16],
    preview: &mut [CoarsePixel],
    start_row: usize,
    out_w: u32,
    out_h: u32,
    downsample: u32,
    processor: &ColorProcessor,
    color_channels: usize,
    gain_map: Option<&PreparedGainMap>,
    tables: &CodeTables,
) -> Result<PixelStats, DecodeError> {
    let geometry = BandGeometry {
        orientation: raw.orientation,
        start_row,
        out_width: usize_from_u32(out_w),
        out_height: usize_from_u32(out_h),
        src_width: usize_from_u32(raw.width),
        src_height: usize_from_u32(raw.height),
        opaque: raw.alpha == AlphaMode::Opaque,
        color_channels,
        stored_channels: raw.alpha.stored_channels(),
    };
    let rows = samples.len() / geometry.stored_channels / geometry.out_width;
    let mut output = BandOutput {
        preview: BandPreview::new(preview, out_w, downsample, geometry.opaque)?,
        stats: PixelStats::EMPTY,
        premultiplied: false,
    };
    match &processor.kind {
        ColorTransformKind::Direct {
            transfer,
            matrix,
            narrow_range,
            naive_cmyk,
        } => {
            let unpremultiply = processor.unpremultiplies(gain_map);
            output.premultiplied = processor.associated && !unpremultiply;
            let reader = DirectReader {
                raw,
                processor,
                transfer: *transfer,
                matrix: matrix.as_ref(),
                narrow_params: narrow_range.then(|| raw.pixels.narrow_range_params()),
                naive_cmyk: *naive_cmyk,
                unpremultiply,
                gain_map,
                table: tables.transfer.as_deref(),
            };
            convert_band_direct(&reader, samples, &geometry, &mut output)?;
        }
        ColorTransformKind::MoxCms {
            transform,
            input_channels,
            input_range,
            narrow_range,
            ..
        } => {
            convert_band_cms(
                raw,
                samples,
                &geometry,
                processor,
                transform.as_ref(),
                *input_channels,
                input_range.as_ref(),
                *narrow_range,
                gain_map,
                tables.channels.as_deref(),
                &mut output,
            )?;
        }
    }
    output.preview.finish(rows);
    Ok(output.stats)
}

/// Reads pixels and converts them to linear BT.2020 without a CMS.
struct DirectReader<'a> {
    raw: &'a RawImage<'a>,
    processor: &'a ColorProcessor,
    transfer: TransferSpec,
    matrix: Option<&'a [[f32; 3]; 3]>,
    narrow_params: Option<(f32, f32)>,
    naive_cmyk: bool,
    unpremultiply: bool,
    gain_map: Option<&'a PreparedGainMap>,
    /// Linear light of each code, see [`integer_transfer_table`].
    table: Option<&'a [f32]>,
}

impl DirectReader<'_> {
    fn read_run(
        &self,
        geometry: &BandGeometry,
        source: SourceRun,
        rgb: &mut [[f32; 3]],
        alphas: &mut [f32],
    ) {
        let width = geometry.src_width;
        if !geometry.opaque {
            read_alphas(self.raw, geometry, source, alphas);
        }
        match (&self.raw.pixels, self.table) {
            (PixelData::PlanarRgb16(planes), Some(table)) => {
                let mut rows = (source.y, planes.row(source.y));
                for (rgb, (x, y)) in rgb.iter_mut().zip(source.coordinates()) {
                    if y != rows.0 {
                        rows = (y, planes.row(y));
                    }
                    *rgb = rows
                        .1
                        .map(|plane| table[usize::from(u16::from_ne_bytes(plane[x]))]);
                }
            }
            (PixelData::U8 { samples, channels }, Some(table)) => {
                map_run(samples, *channels, geometry, source, rgb, |code| {
                    table[usize::from(code)]
                });
            }
            (PixelData::U16 { samples, channels }, Some(table)) => {
                map_run(samples, *channels, geometry, source, rgb, |code| {
                    table[usize::from(code)]
                });
            }
            (PixelData::F32 { samples, channels }, _) if self.keeps_samples() => {
                let sanitize = self.processor.sanitize_non_finite;
                map_run(samples, *channels, geometry, source, rgb, |value| {
                    if sanitize {
                        sanitize_float(value)
                    } else {
                        value
                    }
                });
            }
            (pixels, _) => {
                for ((rgb, alpha), (x, y)) in rgb.iter_mut().zip(alphas).zip(source.coordinates()) {
                    let index = y * width + x;
                    *rgb = self.linear_pixel(geometry.color_channels, *alpha, |channel| {
                        pixels.sample_f32(index, channel)
                    });
                }
            }
        }

        if let Some(gain_map) = self.gain_map {
            for (rgb, (x, y)) in rgb.iter_mut().zip(source.coordinates()) {
                // Reconstruct in linear gain-map application space first, then
                // convert to linear BT.2020/D65 inside `apply_pixel`.
                self.processor
                    .normalize_with_weights(rgb, self.processor.base_luma_weights);
                *rgb = gain_map.apply_pixel(*rgb, x, y, width, geometry.src_height);
            }
        } else {
            // Compilers make faster code of two loops than of one.
            if let Some(matrix) = self.matrix {
                for rgb in rgb.iter_mut() {
                    *rgb = mat3_mul_vec3_f32(matrix, *rgb);
                }
            }
            for rgb in rgb {
                self.processor.normalize(rgb);
            }
        }
    }

    /// Whether [`Self::linear_pixel`] changes nothing but non-finite samples, as
    /// for HDR formats with linear floats.
    fn keeps_samples(&self) -> bool {
        matches!(self.transfer, TransferSpec::Linear)
            && self.narrow_params.is_none()
            && !self.processor.clamp_to_nominal_range
            && !self.unpremultiply
            && !self.naive_cmyk
    }

    /// The pixel in linear light, still in the primaries of the source.
    #[inline]
    fn linear_pixel(
        &self,
        color_channels: usize,
        alpha: f32,
        encoded: impl Fn(usize) -> f32,
    ) -> [f32; 3] {
        let sample = |channel, narrow_params| {
            self.processor.prepare_sample(
                encoded(channel),
                alpha,
                narrow_params,
                self.unpremultiply,
            )
        };
        if self.naive_cmyk {
            let [c, m, y, k] = [0, 1, 2, 3].map(|channel| sample(channel, None).clamp(0.0, 1.0));
            let inv_k = 1.0 - k;
            [c, m, y].map(|ink| self.transfer.to_linear((1.0 - ink) * inv_k))
        } else if color_channels == 1 {
            [self.transfer.to_linear(sample(0, self.narrow_params)); 3]
        } else {
            [0, 1, 2].map(|channel| self.transfer.to_linear(sample(channel, self.narrow_params)))
        }
    }
}

fn read_alphas(raw: &RawImage<'_>, geometry: &BandGeometry, source: SourceRun, alphas: &mut [f32]) {
    for (alpha, (x, y)) in alphas.iter_mut().zip(source.coordinates()) {
        let index = y * geometry.src_width + x;
        *alpha = finite_alpha(raw.pixels.sample_f32(index, geometry.color_channels));
    }
}

/// Reads pixels whose channels each depend on one sample. A gray one sets all
/// three.
fn map_run<T: Copy>(
    samples: &[T],
    channels: usize,
    geometry: &BandGeometry,
    source: SourceRun,
    rgb: &mut [[f32; 3]],
    value: impl Fn(T) -> f32,
) {
    let start = (source.y * geometry.src_width + source.x) * channels;
    if (source.step_x, source.step_y) == (1, 0) {
        let pixels = samples[start..start + rgb.len() * channels].chunks_exact(channels);
        map_pixels(pixels, geometry.color_channels, rgb, value);
    } else {
        let pixels = source
            .coordinates()
            .map(|(x, y)| &samples[(y * geometry.src_width + x) * channels..][..channels]);
        map_pixels(pixels, geometry.color_channels, rgb, value);
    }
}

fn map_pixels<'a, T: Copy + 'a>(
    pixels: impl Iterator<Item = &'a [T]>,
    color_channels: usize,
    rgb: &mut [[f32; 3]],
    value: impl Fn(T) -> f32,
) {
    if color_channels == 1 {
        for (rgb, pixel) in rgb.iter_mut().zip(pixels) {
            *rgb = [value(pixel[0]); 3];
        }
    } else {
        for (rgb, pixel) in rgb.iter_mut().zip(pixels) {
            *rgb = [pixel[0], pixel[1], pixel[2]].map(&value);
        }
    }
}

fn convert_band_direct(
    reader: &DirectReader<'_>,
    samples: &mut [u16],
    geometry: &BandGeometry,
    output: &mut BandOutput<'_>,
) -> Result<(), DecodeError> {
    let channels = geometry.stored_channels;
    let batch_pixels = if geometry.transposed() {
        (geometry.out_width * TRANSPOSED_ROWS).min(CHUNK_PIXELS)
    } else {
        DIRECT_BATCH_PIXELS
    };
    let scratch_pixels = (samples.len() / channels).min(batch_pixels);
    let mut rgb = allocate_vec::<[f32; 3]>(scratch_pixels, false)?;
    let mut alphas = allocate_vec::<f32>(scratch_pixels, false)?;
    alphas.fill(1.0);
    for (index, batch) in samples.chunks_mut(batch_pixels * channels).enumerate() {
        let first = index * batch_pixels;
        let count = batch.len() / channels;
        geometry.for_each_run(first, count, |range, source| {
            reader.read_run(
                geometry,
                source,
                &mut rgb[range.clone()],
                &mut alphas[range],
            );
        });
        output.store(first, &mut rgb[..count], &alphas[..count], batch)?;
    }
    Ok(())
}

#[expect(clippy::too_many_arguments)]
fn convert_band_cms(
    raw: &RawImage<'_>,
    samples: &mut [u16],
    geometry: &BandGeometry,
    processor: &ColorProcessor,
    transform: &TransformF32Executor,
    input_channels: usize,
    input_range: Option<&RangeInclusive<f32>>,
    narrow_range: bool,
    gain_map: Option<&PreparedGainMap>,
    channel_tables: Option<&ChannelTables>,
    output: &mut BandOutput<'_>,
) -> Result<(), DecodeError> {
    let narrow_params = narrow_range.then(|| raw.pixels.narrow_range_params());
    let unpremultiply = processor.associated;
    let channels = geometry.stored_channels;
    let scratch_pixels = (samples.len() / channels).min(CHUNK_PIXELS);
    let input_pixels = if channel_tables.is_some() {
        0
    } else {
        scratch_pixels
    };
    let mut cms_input = allocate_vec::<f32>(input_pixels * input_channels, false)?;
    let mut cms_output = allocate_vec::<[f32; 3]>(scratch_pixels, false)?;
    let mut chunk_alphas = allocate_vec::<f32>(scratch_pixels, false)?;
    chunk_alphas.fill(1.0);

    // Small enough to make for each band, unlike one for 16 bits.
    let table = (input_channels == 3 && !unpremultiply)
        .then(|| cms_input_samples(processor, narrow_params));

    // INVARIANT: the transform gets slices of `CHUNK_PIXELS` in output order. Its
    // SIMD code could round the last pixels of a slice differently than the rest.
    for (chunk_index, chunk) in samples.chunks_mut(CHUNK_PIXELS * channels).enumerate() {
        let first = chunk_index * CHUNK_PIXELS;
        let count = chunk.len() / channels;
        let rgb = &mut cms_output[..count];
        let alphas = &mut chunk_alphas[..count];
        if let (Some(tables), PixelData::U8 { samples, channels }) = (channel_tables, &raw.pixels) {
            geometry.for_each_run(first, count, |range, source| {
                if !geometry.opaque {
                    read_alphas(raw, geometry, source, &mut alphas[range.clone()]);
                }
                tables.convert_run(samples, *channels, geometry, source, &mut rgb[range]);
            });
        } else {
            let input = &mut cms_input[..count * input_channels];
            geometry.for_each_run(first, count, |range, source| {
                let alphas = &mut alphas[range.clone()];
                if !geometry.opaque {
                    read_alphas(raw, geometry, source, alphas);
                }
                let input = &mut input[range.start * input_channels..range.end * input_channels];
                if let (PixelData::U8 { samples, channels }, Some(table)) = (&raw.pixels, &table) {
                    // This also fills the three channels from a gray sample.
                    let rgb = input.as_chunks_mut::<3>().0;
                    return map_run(samples, *channels, geometry, source, rgb, |code| {
                        table[usize::from(code)]
                    });
                }
                for ((pixel, alpha), (x, y)) in input
                    .chunks_exact_mut(input_channels)
                    .zip(alphas)
                    .zip(source.coordinates())
                {
                    let index = y * geometry.src_width + x;
                    for (channel, value) in pixel.iter_mut().enumerate() {
                        let channel = channel.min(geometry.color_channels - 1);
                        let sample = raw.pixels.sample_f32(index, channel);
                        *value =
                            processor.prepare_sample(sample, *alpha, narrow_params, unpremultiply);
                    }
                }
            });
            if let Some(range) = input_range
                && input
                    .iter()
                    .any(|value| !value.is_finite() || !range.contains(value))
            {
                return Err(profile_error(
                    "extended-range samples with a range-limited ICC profile are not supported",
                ));
            }
            transform
                .transform(input, rgb.as_flattened_mut())
                .map_err(profile_error)?;
        }
        if let Some(gain_map) = gain_map {
            // CMS already targeted linear gain-map application space; apply
            // gain map here, then convert to linear BT.2020/D65.
            geometry.for_each_run(first, count, |range, source| {
                for (rgb, (x, y)) in rgb[range].iter_mut().zip(source.coordinates()) {
                    *rgb =
                        gain_map.apply_pixel(*rgb, x, y, geometry.src_width, geometry.src_height);
                }
            });
        } else {
            for rgb in rgb.iter_mut() {
                processor.normalize(rgb);
            }
        }
        output.store(first, rgb, alphas, chunk)?;
    }
    Ok(())
}

/// Where the converted pixels of a band go, in the order of the output.
struct BandOutput<'a> {
    preview: BandPreview<'a>,
    stats: PixelStats,
    /// The colors are already multiplied by alpha.
    premultiplied: bool,
}

impl BandOutput<'_> {
    /// Stores the pixels after `first` in the band as f16 `samples`, and adds
    /// them to the statistics and the preview. `alphas` are 1 for opaque images.
    ///
    /// Colors beyond the range of f16 are clamped in `rgb`, so that the preview shows
    /// what is stored. The statistics count them as they were, as in
    /// `src/decode/pipeline.rs`.
    fn store(
        &mut self,
        first: usize,
        rgb: &mut [[f32; 3]],
        alphas: &[f32],
        samples: &mut [u16],
    ) -> Result<(), DecodeError> {
        if self.preview.opaque {
            self.stats.add_all(rgb);
            if pack_batch(rgb.as_flattened(), samples)? {
                clamp_to_f16(rgb.as_flattened_mut());
            }
            self.preview.add_opaque(first, rgb);
            return Ok(());
        }
        let mut premultiplied = [[0.0; 4]; HALF_BATCH_PIXELS];
        for (index, ((rgb, alphas), samples)) in rgb
            .chunks(HALF_BATCH_PIXELS)
            .zip(alphas.chunks(HALF_BATCH_PIXELS))
            .zip(samples.chunks_mut(HALF_BATCH_PIXELS * 4))
            .enumerate()
        {
            let first = first + index * HALF_BATCH_PIXELS;
            let batch = &mut premultiplied[..rgb.len()];
            if self.premultiplied {
                for ((pixel, rgb), &alpha) in batch.iter_mut().zip(rgb).zip(alphas) {
                    add_premultiplied_stats(&mut self.stats, rgb, alpha);
                    *pixel = [rgb[0], rgb[1], rgb[2], alpha];
                }
            } else {
                if alphas.iter().all(|&alpha| alpha > 0.0) {
                    self.stats.add_all(rgb);
                } else {
                    for (rgb, _) in rgb.iter().zip(alphas).filter(|(_, alpha)| **alpha > 0.0) {
                        self.stats.add(rgb);
                    }
                }
                for ((pixel, rgb), &alpha) in batch.iter_mut().zip(rgb).zip(alphas) {
                    let [r, g, b] = premultiply(rgb, alpha);
                    *pixel = [r, g, b, alpha];
                }
            }
            if pack_batch(batch.as_flattened(), samples)? {
                clamp_to_f16(batch.as_flattened_mut());
            }
            self.preview.add_premultiplied(first, batch);
        }
        Ok(())
    }
}

/// Rounds `values` to f16 like [`half::f16::from_f32`], and clamps finite ones to its
/// range as `src/decode/pipeline.rs` does. Color divided by a tiny alpha can exceed it.
/// Infinity and NaN are errors. Returns whether any value reached the end of the range,
/// where [`clamp_to_f16`] may change it as well.
pub(super) fn pack_batch(values: &[f32], samples: &mut [u16]) -> Result<bool, DecodeError> {
    const MAGNITUDE: u16 = !half::f16::NEG_ZERO.to_bits();
    samples
        .reinterpret_cast_mut::<half::f16>()
        .convert_from_f32_slice(values);
    let largest = samples.iter().map(|bits| bits & MAGNITUDE).max();
    if largest < Some(half::f16::MAX.to_bits()) {
        return Ok(false);
    }
    for (sample, value) in samples.iter_mut().zip(values) {
        *sample = pack_sample(*value)?;
    }
    Ok(true)
}

/// One value of [`pack_batch`].
fn pack_sample(value: f32) -> Result<u16, DecodeError> {
    if !value.is_finite() {
        return Err(DecodeError::NonFiniteOutput);
    }
    let value = value.clamp(-MAX_FINITE_F16, MAX_FINITE_F16);
    Ok(half::f16::from_f32(value).to_bits())
}

fn clamp_to_f16(values: &mut [f32]) {
    for value in values {
        *value = value.clamp(-MAX_FINITE_F16, MAX_FINITE_F16);
    }
}

pub(super) fn working_bt2020_linear_profile() -> ColorProfile {
    ColorProfile::new_from_cicp(CicpProfile {
        color_primaries: CicpColorPrimaries::Bt2020,
        transfer_characteristics: TransferCharacteristics::Linear,
        matrix_coefficients: MatrixCoefficients::Identity,
        full_range: true,
    })
}

pub(super) fn profile_intent(source_icc: &[u8]) -> moxcms::RenderingIntent {
    let value = source_icc.get(64..68).map_or(1, |bytes| {
        u32::from_be_bytes(bytes.try_into().expect("four-byte intent"))
    });
    match value {
        0 => moxcms::RenderingIntent::Perceptual,
        2 => moxcms::RenderingIntent::Saturation,
        3 => moxcms::RenderingIntent::AbsoluteColorimetric,
        _ => moxcms::RenderingIntent::RelativeColorimetric,
    }
}

fn icc_description(text: &ProfileText) -> Option<String> {
    match text {
        ProfileText::PlainString(text) => normalize_text(text),
        ProfileText::Description(text) => {
            normalize_text(&text.unicode_string).or_else(|| normalize_text(&text.ascii_string))
        }
        ProfileText::Localizable(records) => {
            let english = records
                .iter()
                .filter(|record| record.language.eq_ignore_ascii_case("en"));
            english
                .chain(records)
                .find_map(|record| normalize_text(&record.value))
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct RangeSupport {
    pub(super) below_zero: bool,
    pub(super) above_one: bool,
}

pub(super) fn supported_input_range(
    transform: &TransformF32Executor,
    channels: usize,
) -> RangeSupport {
    const PROBES: [f32; 4] = [0.0, 1.0, -0.25, 2.0];
    let mut source = [0.0; 4 * PROBES.len()];
    for (pixel, value) in source
        .chunks_exact_mut(channels)
        .take(PROBES.len())
        .zip(PROBES)
    {
        pixel.fill(value);
    }
    let mut output = [[0.0_f32; 3]; PROBES.len()];
    if transform
        .transform(
            &source[..channels * PROBES.len()],
            output.as_flattened_mut(),
        )
        .is_err()
        || output.as_flattened().iter().any(|value| !value.is_finite())
    {
        return RangeSupport::default();
    }
    let [zero, one, below_zero, above_one] = output;
    RangeSupport {
        below_zero: (0..3).all(|channel| below_zero[channel] < zero[channel] - 0.0001),
        above_one: (0..3).all(|channel| above_one[channel] > one[channel] + 0.0001),
    }
}

pub(super) fn input_range(bounded_below: bool, bounded_above: bool) -> Option<RangeInclusive<f32>> {
    (bounded_below || bounded_above).then(|| {
        let lower = if bounded_below {
            0.0
        } else {
            f32::NEG_INFINITY
        };
        let upper = if bounded_above { 1.0 } else { f32::INFINITY };
        lower..=upper
    })
}

pub(super) fn profile_error(error: impl std::fmt::Display) -> DecodeError {
    DecodeError::UnsupportedColorProfile(error.to_string())
}

#[inline]
pub(super) fn srgb_eotf_f32(encoded: f32) -> f32 {
    if encoded <= 0.0 {
        0.0
    } else if encoded <= 0.040_45 {
        encoded / 12.92
    } else {
        ((encoded + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn bt709_eotf_f32(encoded: f32) -> f32 {
    // ITU-R BT.2020 10-bit continuous alpha/beta matching `moxcms`.
    const ALPHA: f32 = 1.099_296_8;
    const THRESHOLD: f32 = 4.5 * 0.018_053_97;
    if encoded <= 0.0 {
        0.0
    } else if encoded < THRESHOLD {
        encoded / 4.5
    } else {
        ((encoded + (ALPHA - 1.0)) / ALPHA).powf(1.0 / 0.45)
    }
}

#[inline]
fn sanitize_float(value: f32) -> f32 {
    if value.is_nan() {
        0.0
    } else if value == f32::INFINITY {
        MAX_FINITE_F16
    } else if value == f32::NEG_INFINITY {
        0.0
    } else {
        value
    }
}

#[inline]
fn sanitize_for_f16(value: f32) -> f32 {
    if value.is_nan() {
        0.0
    } else {
        value.clamp(-MAX_FINITE_F16, MAX_FINITE_F16)
    }
}

#[inline]
pub(super) fn finite_alpha(alpha: f32) -> f32 {
    if alpha.is_finite() {
        alpha.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
pub(super) fn premultiply(rgb: &[f32; 3], alpha: f32) -> [f32; 3] {
    if alpha > 0.0 {
        [rgb[0] * alpha, rgb[1] * alpha, rgb[2] * alpha]
    } else {
        [0.0; 3]
    }
}

pub(super) fn convert_straight_srgb_u8_rgba_row_to_canonical_rgba16f(
    src_rgba: &[u8],
    dst_rgba16f_bytes: &mut [u8],
) -> Result<(), DecodeError> {
    static LINEAR: LazyLock<[f32; 256]> = LazyLock::new(|| {
        let mut table = [0.0; 256];
        for code in 0..=u8::MAX {
            table[usize::from(code)] = srgb_eotf_f32(f32::from(code) / 255.0);
        }
        table
    });
    static MATRIX: LazyLock<[[f32; 3]; 3]> = LazyLock::new(|| {
        Primaries::BT709
            .to_bt2020_matrix()
            .expect("BT.709 primaries form a valid RGB basis")
            .expect("BT.709 and BT.2020 primaries differ")
    });
    let (src, src_tail) = src_rgba.as_chunks::<4>();
    let (dst, dst_tail) = dst_rgba16f_bytes.as_chunks_mut::<CANONICAL_BYTES_PER_PIXEL>();
    if !src_tail.is_empty() || !dst_tail.is_empty() || src.len() != dst.len() {
        return Err(profile_error("mismatched RGBA row lengths"));
    }
    let matrix = &*MATRIX;
    let table = &*LINEAR;
    let mut linear_pixels = [[0.0_f32; 4]; HALF_BATCH_PIXELS];
    let mut packed_bits = [0_u16; HALF_BATCH_PIXELS * 4];
    for (src_chunk, dst_chunk) in src
        .chunks(HALF_BATCH_PIXELS)
        .zip(dst.chunks_mut(HALF_BATCH_PIXELS))
    {
        if src_chunk.iter().all(|pixel| pixel[3] == 0) {
            dst_chunk.fill([0_u8; CANONICAL_BYTES_PER_PIXEL]);
            continue;
        }
        let count = src_chunk.len();
        let floats = &mut linear_pixels[..count];
        for (&[r, g, b, a], pixel) in src_chunk.iter().zip(floats.iter_mut()) {
            if a == 0 {
                *pixel = [0.0; 4];
                continue;
            }
            let linear = [r, g, b].map(|code| table[usize::from(code)]);
            let rgb = mat3_mul_vec3_f32(matrix, linear);
            let alpha = f32::from(a) / 255.0;
            let [pr, pg, pb] = premultiply(&rgb, alpha);
            *pixel = [pr, pg, pb, alpha];
        }
        let packed = &mut packed_bits[..count * 4];
        pack_batch(floats.as_flattened(), packed)?;
        if cfg!(target_endian = "little") {
            dst_chunk
                .as_flattened_mut()
                .copy_from_slice(bytemuck::cast_slice(packed));
        } else {
            for (dst_pixel, bits) in dst_chunk.iter_mut().zip(packed.as_chunks::<4>().0) {
                *dst_pixel = bytemuck::cast(bits.map(u16::to_le));
            }
        }
    }
    Ok(())
}

pub(super) fn pack_premultiplied(
    rgb: &[f32; 3],
    alpha: f32,
) -> Result<CanonicalPixel, DecodeError> {
    let premul = premultiply(rgb, alpha);
    pack_already_premultiplied(&premul, alpha)
}

pub(super) fn pack_already_premultiplied(
    rgb: &[f32; 3],
    alpha: f32,
) -> Result<CanonicalPixel, DecodeError> {
    let [red, green, blue] = *rgb;
    Ok([
        pack_sample(red)?,
        pack_sample(green)?,
        pack_sample(blue)?,
        pack_sample(alpha)?,
    ])
}

pub(super) fn measured_source_peak(observed_peak_linear: f32) -> SourceIntensityTarget {
    let peak_linear = if observed_peak_linear <= 1.0 + 1.0 / 2048.0 {
        1.0
    } else {
        observed_peak_linear
    };
    let nits = (peak_linear * HDR_REFERENCE_WHITE_NITS).min(PQ_PEAK_NITS);
    SourceIntensityTarget::new(f64::from(nits))
        .expect("measured peaks lie between reference white and 10,000 nits")
}

pub(super) struct PixelStats {
    peak: f32,
    histogram: Histogram,
}

impl PixelStats {
    pub(super) const EMPTY: Self = Self {
        peak: 0.0,
        histogram: [0; HISTOGRAM_BINS],
    };

    pub(super) fn add(&mut self, rgb: &[f32; 3]) {
        let value = brightness(rgb);
        self.peak = self.peak.max(value);
        self.histogram[histogram_bin(value)] += 1;
    }

    /// [`Self::add`] for each pixel. Finding the bins apart from counting them
    /// lets compilers use SIMD.
    pub(super) fn add_all(&mut self, pixels: &[[f32; 3]]) {
        let mut bins = [0; 64];
        for pixels in pixels.chunks(bins.len()) {
            for (bin, rgb) in bins.iter_mut().zip(pixels) {
                let value = brightness(rgb);
                self.peak = self.peak.max(value);
                *bin = histogram_bin(value);
            }
            for &bin in &bins[..pixels.len()] {
                self.histogram[bin] += 1;
            }
        }
    }

    pub(super) fn merge(mut self, other: &Self) -> Self {
        self.peak = self.peak.max(other.peak);
        for (count, other) in self.histogram.iter_mut().zip(other.histogram) {
            *count += other;
        }
        self
    }

    pub(super) fn presentation_peak(&self) -> f32 {
        let glints = self.histogram.iter().sum::<u64>() / 10_000;
        let mut brighter = 0;
        for (bin, count) in self.histogram.iter().enumerate().rev() {
            if brighter + count > glints {
                return if brighter == 0 {
                    self.peak
                } else {
                    histogram_bin_end(bin)
                };
            }
            brighter += count;
        }
        self.peak
    }
}

/// The largest channel. Negative and NaN ones count as 0, and so does infinity.
#[inline]
fn brightness(rgb: &[f32; 3]) -> f32 {
    let value = rgb.iter().copied().fold(0.0_f32, f32::max);
    if value.is_finite() { value } else { 0.0 }
}

fn histogram_bin(value: f32) -> usize {
    const EXPONENT_SHIFT: u32 = f32::MANTISSA_DIGITS - 1;
    const BELOW_EDGE: f32 = 1.0 - 1.0 / 256.0;
    let reference_white = usize_from_u32(1.0_f32.to_bits() >> EXPONENT_SHIFT);
    // Clamp before raising to the 8th power so very bright linear float values
    // cannot overflow f32 to +Inf (exponent 255 still maps to last bin safely,
    // but clamping avoids Inf * BELOW_EDGE surprises).
    let clamped = value.clamp(0.0, PQ_PEAK_NITS / HDR_REFERENCE_WHITE_NITS);
    let square = clamped * clamped;
    let fourth = square * square;
    let power = fourth * fourth * BELOW_EDGE;
    let eighths = usize_from_u32(power.to_bits() >> EXPONENT_SHIFT);
    (eighths + HISTOGRAM_REFERENCE_WHITE_BIN)
        .saturating_sub(reference_white)
        .min(HISTOGRAM_BINS - 1)
}

#[expect(clippy::cast_precision_loss)] // A histogram has 125 bins.
fn histogram_bin_end(bin: usize) -> f32 {
    let bins = (bin + 1) as f32 - HISTOGRAM_REFERENCE_WHITE_BIN as f32;
    (bins / HISTOGRAM_BINS_PER_STOP as f32).exp2()
}

struct BandPreview<'a> {
    preview: &'a mut [CoarsePixel],
    width: usize,
    downsample: usize,
    coarse_width: usize,
    opaque: bool,
    sums: Vec<[f64; 4]>,
    coarse_y: usize,
}

impl<'a> BandPreview<'a> {
    fn new(
        preview: &'a mut [CoarsePixel],
        width: u32,
        downsample: u32,
        opaque: bool,
    ) -> Result<Self, DecodeError> {
        let width = usize_from_u32(width);
        let downsample = usize_from_u32(downsample);
        let coarse_width = width.div_ceil(downsample);
        let accumulator_width = if downsample == 1 { 0 } else { coarse_width };
        Ok(Self {
            preview,
            width,
            downsample,
            coarse_width,
            opaque,
            sums: allocate_vec(accumulator_width, false)?,
            coarse_y: 0,
        })
    }

    fn add_opaque(&mut self, first: usize, pixels: &[[f32; 3]]) {
        if self.downsample == 1 {
            for (coarse, &[r, g, b]) in self.preview[first..].iter_mut().zip(pixels) {
                *coarse = [r, g, b, 1.0];
            }
        } else {
            self.accumulate(first, pixels, |rgb| (*rgb, 1.0));
        }
    }

    /// Keep preview sums premultiplied to match `src/decode/pipeline.rs`.
    fn add_premultiplied(&mut self, first: usize, pixels: &[[f32; 4]]) {
        if self.downsample == 1 {
            self.preview[first..first + pixels.len()].copy_from_slice(pixels);
        } else {
            self.accumulate(first, pixels, |&[r, g, b, alpha]| ([r, g, b], alpha));
        }
    }

    /// INVARIANT: adds the pixels in the order of the output, because sums of
    /// floats depend on it.
    fn accumulate<P>(
        &mut self,
        first: usize,
        mut pixels: &[P],
        premultiplied: impl Fn(&P) -> ([f32; 3], f32),
    ) {
        let (mut row, mut x) = (first / self.width, first % self.width);
        while !pixels.is_empty() {
            if row / self.downsample != self.coarse_y {
                self.finish_row(self.downsample);
            }
            let (mut rest, below) = pixels.split_at((self.width - x).min(pixels.len()));
            let mut length = self.downsample - x % self.downsample;
            for sum in &mut self.sums[x / self.downsample..] {
                let (cell, right) = rest.split_at(length.min(rest.len()));
                for pixel in cell {
                    let (rgb, alpha) = premultiplied(pixel);
                    accumulate_coarse_pixel(sum, &rgb, alpha, self.opaque);
                }
                rest = right;
                if rest.is_empty() {
                    break;
                }
                length = self.downsample;
            }
            pixels = below;
            row += 1;
            x = 0;
        }
    }

    fn finish(mut self, rows: usize) {
        if self.downsample > 1 {
            self.finish_row(rows - self.coarse_y * self.downsample);
        }
    }

    fn finish_row(&mut self, rows: usize) {
        let start = self.coarse_y * self.coarse_width;
        finish_preview_row(
            &self.sums,
            &mut self.preview[start..start + self.coarse_width],
            self.width,
            self.downsample,
            rows,
            self.opaque,
        );
        self.sums.fill([0.0; 4]);
        self.coarse_y += 1;
    }
}

#[expect(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn finish_preview_row(
    sums: &[[f64; 4]],
    preview: &mut [CoarsePixel],
    width: usize,
    downsample: usize,
    rows: usize,
    opaque: bool,
) {
    for (x, (sum, pixel)) in sums.iter().zip(preview).enumerate() {
        let count = (width - x * downsample).min(downsample) as f64 * rows as f64;
        *pixel = [
            (sum[0] / count) as f32,
            (sum[1] / count) as f32,
            (sum[2] / count) as f32,
            if opaque { 1.0 } else { (sum[3] / count) as f32 },
        ];
    }
}

pub(super) fn checked_pixel_count(width: u32, height: u32) -> Result<usize, DecodeError> {
    usize_from_u32(width)
        .checked_mul(usize_from_u32(height))
        .ok_or(DecodeError::SizeOverflow)
}

/// Size of an 8-bit RGBA image.
pub(super) fn rgba_byte_len(width: u32, height: u32) -> Result<usize, DecodeError> {
    checked_pixel_count(width, height)?
        .checked_mul(4)
        .ok_or(DecodeError::SizeOverflow)
}

fn coarse_downsample(width: u32, height: u32) -> u32 {
    let mut minimum = 1_u32;
    let mut maximum = width.max(height).max(1);
    while minimum < maximum {
        let candidate = minimum + (maximum - minimum) / 2;
        let (w, h) = (width.div_ceil(candidate), height.div_ceil(candidate));
        if w <= MAX_COARSE_DIMENSION
            && h <= MAX_COARSE_DIMENSION
            && u64::from(w) * u64::from(h) * u64_from_usize(size_of::<CoarsePixel>())
                <= MAX_COARSE_BYTES
        {
            maximum = candidate;
        } else {
            minimum = candidate + 1;
        }
    }
    minimum
}

/// Size of the coarse preview of a `width` x `height` image.
pub(super) fn coarse_dimensions(width: u32, height: u32) -> (u32, u32) {
    let downsample = coarse_downsample(width, height);
    (width.div_ceil(downsample), height.div_ceil(downsample))
}

fn conversion_workers(width: u32, height: u32) -> usize {
    rayon::current_num_threads()
        .min(MAX_WORKERS)
        .min(
            checked_pixel_count(width, height)
                .unwrap_or(usize::MAX)
                .div_ceil(CHUNK_PIXELS),
        )
        .min(usize_from_u32(
            height.div_ceil(coarse_downsample(width, height)),
        ))
        .max(1)
}

/// Checks the memory for a converted frame, and for its copy at the size of
/// `target` if that differs. Returns the bytes of the frame.
fn check_frame_output(
    output: (u32, u32),
    target: (u32, u32),
    limits: DecodeLimits,
) -> Result<usize, DecodeError> {
    let bytes = |(width, height)| {
        validate_dimensions(width, height)?;
        checked_pixel_count(width, height)?
            .checked_mul(CANONICAL_BYTES_PER_PIXEL)
            .ok_or(DecodeError::SizeOverflow)
    };
    let out_bytes = bytes(output)?;
    let target_bytes = if target == output { 0 } else { bytes(target)? };
    let required = out_bytes
        .checked_add(target_bytes)
        .ok_or(DecodeError::SizeOverflow)?;
    validate_ceiling(u64_from_usize(required), limits)?;
    Ok(out_bytes)
}

/// How many threads convert a frame, and the memory check for it. Every thread
/// allocates `worker_bytes`, so fewer run when memory is short.
///
/// INVARIANT: the threads' memory fits beside the `out_bytes` of the frame, also
/// that of a single thread, which can take more than a small frame
/// (`frame_workers_fit_the_remaining_memory`).
fn frame_workers(
    (out_w, out_h): (u32, u32),
    out_bytes: usize,
    worker_bytes: usize,
    limit: usize,
) -> Result<usize, DecodeError> {
    let required = out_bytes
        .checked_add(worker_bytes)
        .ok_or(DecodeError::SizeOverflow)?;
    validate_ceiling(
        u64_from_usize(required),
        DecodeLimits {
            memory_ceiling_bytes: limit,
        },
    )?;
    let affordable = (limit - out_bytes)
        .checked_div(worker_bytes)
        .unwrap_or(usize::MAX);
    Ok(conversion_workers(out_w, out_h).min(affordable))
}

/// Size of [`FrameColorConverter::u16_table`].
pub(super) const U16_TABLE_BYTES: usize = (u16::MAX as usize + 1) * size_of::<f32>();

pub(super) fn estimated_memory_cost_bytes(
    width: u32,
    height: u32,
    stored_channels: usize,
) -> Result<u64, DecodeError> {
    let canonical = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|pixels| pixels.checked_mul(u64_from_usize(stored_channels * size_of::<u16>())))
        .ok_or(DecodeError::SizeOverflow)?;
    let downsample = coarse_downsample(width, height);
    canonical
        .checked_add(
            u64::from(width.div_ceil(downsample))
                * u64::from(height.div_ceil(downsample))
                * u64_from_usize(size_of::<CoarsePixel>()),
        )
        .ok_or(DecodeError::SizeOverflow)
}

fn estimated_conversion_scratch_bytes(width: u32, height: u32) -> Result<u64, DecodeError> {
    let pixels = checked_pixel_count(width, height)?.min(CHUNK_PIXELS);
    let downsample = coarse_downsample(width, height);
    let row = if downsample == 1 {
        0
    } else {
        usize_from_u32(width.div_ceil(downsample)) * size_of::<[f64; 4]>()
    };
    Ok(u64_from_usize(
        (pixels * CONVERSION_FLOATS_PER_PIXEL * size_of::<f32>() + row)
            * conversion_workers(width, height),
    ))
}

/// What the conversion of an image with a CMYK profile takes beside
/// [`estimated_conversion_scratch_bytes`], which counts seven numbers for each pixel. The CMS
/// gets four and gives three, and alpha is one more
/// (`cmyk_images_count_the_scratch_memory_of_the_cms`).
pub(super) fn cmyk_scratch_bytes(has_cmyk_profile: bool, width: u32, height: u32) -> u64 {
    let pixels = checked_pixel_count(width, height).unwrap_or(usize::MAX);
    let batches = CHUNK_PIXELS * conversion_workers(width, height);
    let bytes = u64_from_usize(batches.min(pixels) * size_of::<f32>());
    if has_cmyk_profile { bytes } else { 0 }
}

/// What the conversion takes beside the image if that is less than
/// [`estimated_conversion_scratch_bytes`], and otherwise `u64::MAX`. A gain map gets the
/// rest, and would be left out for memory that nothing takes. `cms_target` is the space in
/// which it applies.
///
/// INVARIANT: counts what [`convert_band_direct`], [`BandPreview`] and [`CodeTables`]
/// allocate, and of [`convert_band_cms`] what it takes with [`ChannelTables`]
/// (`jpeg_gain_maps_are_kept_where_they_fit`).
fn known_scratch_bytes(
    raw: &RawImage<'_>,
    color_channels: usize,
    is_gray: bool,
    cms_target: Option<&ColorProfile>,
) -> u64 {
    let (width, height) = raw.orientation.oriented_dimensions(raw.width, raw.height);
    let (batch, table_bytes) = match &raw.color {
        ColorSpec::Enumerated { .. } | ColorSpec::XyzLinear { .. } => {
            let codes =
                transfer_table_max(raw, color_channels).map_or(0, |max| usize::from(max) + 1);
            let batch = if raw.orientation.swaps_axes() {
                usize_from_u32(width)
                    .saturating_mul(TRANSPOSED_ROWS)
                    .min(CHUNK_PIXELS)
            } else {
                DIRECT_BATCH_PIXELS
            };
            (batch, codes * size_of::<f32>())
        }
        ColorSpec::Icc(_) | ColorSpec::CicpFallback { .. } => {
            let tables = ColorProcessor::resolve(raw, color_channels, is_gray, cms_target)
                .and_then(|color| ChannelTables::new(raw, &color.processor, color_channels));
            if !matches!(tables, Ok(Some(_))) {
                return u64::MAX;
            }
            (CHUNK_PIXELS, size_of::<ChannelTables>())
        }
    };
    let downsample = coarse_downsample(width, height);
    let row = if downsample == 1 {
        0
    } else {
        usize_from_u32(width.div_ceil(downsample)) * size_of::<[f64; 4]>()
    };
    let pixel_bytes = size_of::<[f32; 3]>() + size_of::<f32>();
    let workers = conversion_workers(width, height);
    // No worker reads more pixels at once than it has, and the last one can have fewer rows
    // (`known_scratch_memory_is_that_of_each_worker`).
    let rows =
        usize_from_u32(height.div_ceil(downsample)).div_ceil(workers) * usize_from_u32(downsample);
    let pixels = |rows: usize| rows.saturating_mul(usize_from_u32(width)).min(batch);
    let height = usize_from_u32(height);
    let batches = (height / rows) * pixels(rows) + pixels(height % rows);
    u64_from_usize(batches * pixel_bytes + row * workers + table_bytes)
}

/// Size of a coarse preview, its conversion scratch, and one strip per worker
/// of [`convert_preview`].
fn estimated_preview_bytes(
    width: u32,
    height: u32,
    stored_channels: usize,
) -> Result<u64, DecodeError> {
    let downsample = coarse_downsample(width, height);
    let preview = u64::from(width.div_ceil(downsample))
        * u64::from(height.div_ceil(downsample))
        * u64_from_usize(size_of::<CoarsePixel>());
    let strip_rows = u64_from_usize(preview_strip_coarse_rows(width, downsample))
        .saturating_mul(u64::from(downsample))
        .min(u64::from(height));
    let strips = (u64::from(width) * strip_rows)
        .checked_mul(u64_from_usize(
            stored_channels * size_of::<u16>() * conversion_workers(width, height),
        ))
        .ok_or(DecodeError::SizeOverflow)?;
    estimated_conversion_scratch_bytes(width, height)?
        .checked_add(preview)
        .and_then(|bytes| bytes.checked_add(strips))
        .ok_or(DecodeError::SizeOverflow)
}

fn near_pair(left: [f64; 2], right: [f64; 2], tolerance: f64) -> bool {
    (left[0] - right[0]).abs() <= tolerance && (left[1] - right[1]).abs() <= tolerance
}

fn xy_to_xyz(xy: [f64; 2]) -> Result<[f64; 3], DecodeError> {
    let [x, y] = xy;
    if !x.is_finite() || !y.is_finite() || y <= 1.0e-6 {
        return Err(profile_error("invalid chromaticity coordinates"));
    }
    Ok([x / y, 1.0, (1.0 - x - y) / y])
}

fn rgb_to_xyz_matrix(primaries: Primaries) -> Result<[[f64; 3]; 3], DecodeError> {
    // SMPTE RP 177-1993 homogeneous primary columns `(x, y, 1 - x - y)` avoid
    // dividing by `primary.y`, supporting CIE XYZ primaries where `r.y == 0`
    // and `b.y == 0`.
    let coords = [primaries.red, primaries.green, primaries.blue];
    if coords.as_flattened().iter().any(|value| !value.is_finite()) {
        return Err(profile_error("invalid chromaticity coordinates"));
    }
    let w = xy_to_xyz(primaries.white)?;
    let [r, g, b] = coords.map(|[x, y]| [x, y, 1.0 - x - y]);
    let basis = [[r[0], g[0], b[0]], [r[1], g[1], b[1]], [r[2], g[2], b[2]]];
    let inv =
        mat3_inv(basis).ok_or_else(|| profile_error("degenerate RGB primaries chromaticities"))?;
    let scale = mat3_mul_vec3_f64(inv, w);
    if scale
        .iter()
        .any(|value| !value.is_finite() || *value <= 0.0)
    {
        return Err(profile_error("invalid RGB white point for primaries"));
    }
    Ok([
        [r[0] * scale[0], g[0] * scale[1], b[0] * scale[2]],
        [r[1] * scale[0], g[1] * scale[1], b[1] * scale[2]],
        [r[2] * scale[0], g[2] * scale[1], b[2] * scale[2]],
    ])
}

fn bradford_adaptation(
    src_white: [f64; 3],
    dst_white: [f64; 3],
) -> Result<[[f64; 3]; 3], DecodeError> {
    let src_cone = mat3_mul_vec3_f64(BRADFORD, src_white);
    let dst_cone = mat3_mul_vec3_f64(BRADFORD, dst_white);
    if src_cone
        .iter()
        .any(|value| value.abs() <= 1.0e-12 || !value.is_finite())
    {
        return Err(profile_error("invalid chromatic adaptation white point"));
    }
    let diag = [
        [dst_cone[0] / src_cone[0], 0.0, 0.0],
        [0.0, dst_cone[1] / src_cone[1], 0.0],
        [0.0, 0.0, dst_cone[2] / src_cone[2]],
    ];
    Ok(mat3_mul(BRADFORD_INV, mat3_mul(diag, BRADFORD)))
}

#[expect(clippy::many_single_char_names)]
fn mat3_inv(matrix: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let [[a, b, c], [d, e, f], [g, h, i]] = matrix;
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if !det.is_finite() || det.abs() <= 1.0e-15 {
        return None;
    }
    let inv = [
        [e * i - f * h, c * h - b * i, b * f - c * e],
        [f * g - d * i, a * i - c * g, c * d - a * f],
        [d * h - e * g, b * g - a * h, a * e - b * d],
    ]
    .map(|row| row.map(|value| value / det));
    inv.as_flattened()
        .iter()
        .all(|value| value.is_finite())
        .then_some(inv)
}

pub(super) fn mat3_mul(left: [[f64; 3]; 3], right: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|row| {
        std::array::from_fn(|col| {
            left[row][0] * right[0][col]
                + left[row][1] * right[1][col]
                + left[row][2] * right[2][col]
        })
    })
}

fn mat3_mul_vec3_f64(matrix: [[f64; 3]; 3], vec: [f64; 3]) -> [f64; 3] {
    matrix.map(|row| row[0] * vec[0] + row[1] * vec[1] + row[2] * vec[2])
}

/// Adds one pixel of a premultiplied linear source kept premultiplied (see
/// [`ColorProcessor::unpremultiplies`]): the straight color when visible,
/// emissive color when transparent.
#[inline]
fn add_premultiplied_stats(stats: &mut PixelStats, rgb: &[f32; 3], alpha: f32) {
    if alpha > 0.0 {
        let straight = rgb.map(|value| sanitize_for_f16(value / alpha));
        stats.add(&straight);
    } else if rgb.iter().any(|&value| value > 0.0) {
        stats.add(rgb);
    }
}

/// `a.mul_add(b, c)`, bit for bit, without the libm call that `f32::mul_add`
/// becomes where the target has no hardware FMA instruction.
///
/// INVARIANT: the f64 product of two f32 values is exact (24 + 24 significant
/// bits), so the f64 sum is the fused value rounded once. Rounding that to f32
/// rounds the exact value correctly unless it landed on an f32 halfway point
/// or lies outside the normal f32 range, which take the real fused
/// multiply-add (`fused_mul_add_matches_mul_add_bit_for_bit`).
#[inline]
fn fused_mul_add(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(any(target_feature = "fma", target_arch = "aarch64"))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(any(target_feature = "fma", target_arch = "aarch64")))]
    {
        const F32_HALFWAY_BITS: u64 = 0x1000_0000;
        const F32_DROPPED_BITS: u64 = 0x1FFF_FFFF;
        let wide = f64::from(a) * f64::from(b) + f64::from(c);
        let magnitude = wide.abs();
        let normal = magnitude >= f64::from(f32::MIN_POSITIVE) && magnitude <= f64::from(f32::MAX);
        if (normal && wide.to_bits() & F32_DROPPED_BITS != F32_HALFWAY_BITS) || wide == 0.0 {
            #[expect(clippy::cast_possible_truncation)] // Rounding to f32 is the point.
            let rounded = wide as f32;
            rounded
        } else {
            a.mul_add(b, c)
        }
    }
}

#[inline]
fn mat3_mul_vec3_f32(matrix: &[[f32; 3]; 3], vec: [f32; 3]) -> [f32; 3] {
    [
        fused_mul_add(
            matrix[0][0],
            vec[0],
            fused_mul_add(matrix[0][1], vec[1], matrix[0][2] * vec[2]),
        ),
        fused_mul_add(
            matrix[1][0],
            vec[0],
            fused_mul_add(matrix[1][1], vec[1], matrix[1][2] * vec[2]),
        ),
        fused_mul_add(
            matrix[2][0],
            vec[0],
            fused_mul_add(matrix[2][1], vec[1], matrix[2][2] * vec[2]),
        ),
    ]
}

pub(super) const HALF_BATCH_PIXELS: usize = 256;

/// Precomputed sanitized `f16 -> f32` lookup tables for every 16-bit bit
/// pattern, matching `sanitize_float` (color) and `finite_alpha` (alpha)
/// bit for bit.
struct HalfSanitizedTables {
    color: Box<[f32; 65_536]>,
    alpha: Box<[f32; 65_536]>,
}

fn half_sanitized_tables() -> &'static HalfSanitizedTables {
    static TABLES: OnceLock<HalfSanitizedTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let color: Vec<f32> = (0..=u16::MAX)
            .map(|bits| sanitize_float(half::f16::from_bits(bits).to_f32()))
            .collect();
        let alpha: Vec<f32> = (0..=u16::MAX)
            .map(|bits| finite_alpha(half::f16::from_bits(bits).to_f32()))
            .collect();
        HalfSanitizedTables {
            color: color
                .into_boxed_slice()
                .try_into()
                .expect("65536 f16 color entries"),
            alpha: alpha
                .into_boxed_slice()
                .try_into()
                .expect("65536 f16 alpha entries"),
        }
    })
}

/// Byte offsets of the HALF display channels within one decompressed scanline.
#[derive(Clone, Copy)]
pub(super) struct LinearHalfLineOffsets {
    pub(super) color: [usize; 3],
    pub(super) alpha: Option<usize>,
    pub(super) is_gray: bool,
}

/// Direct linear-HALF finalization plan that writes canonical RGB(A)16F
/// samples, straight-alpha coarse preview, and exact statistics straight from
/// HALF scanlines without an intermediate `Vec<f32>`.
pub(super) struct LinearHalfPlan {
    width: u32,
    height: u32,
    opaque: bool,
    stored_channels: usize,
    matrix: Option<[[f32; 3]; 3]>,
    scale: f32,
    downsample: u32,
    coarse_width: u32,
    coarse_height: u32,
    color_encoding: SourceColorEncoding,
    linear_unit: LinearUnit,
    intensity_target: Option<SourceIntensityTarget>,
}

impl LinearHalfPlan {
    pub(super) fn resolve(
        raw: &RawImage<'_>,
        color_channels: usize,
        is_gray: bool,
    ) -> Result<Self, DecodeError> {
        let ResolvedColor {
            processor,
            color_encoding,
            source_dynamic_range,
        } = ColorProcessor::resolve(raw, color_channels, is_gray, None)?;
        let ColorTransformKind::Direct {
            transfer: TransferSpec::Linear,
            matrix,
            narrow_range: false,
            naive_cmyk: false,
        } = processor.kind
        else {
            return Err(profile_error(
                "direct HALF finalization requires linear enumerated color",
            ));
        };
        if source_dynamic_range != SourceDynamicRange::Linear
            || processor.hlg_gamma.is_some()
            || !processor.sanitize_non_finite
        {
            return Err(profile_error(
                "direct HALF finalization requires sanitized linear color",
            ));
        }
        let downsample = coarse_downsample(raw.width, raw.height);
        let coarse_width = raw.width.div_ceil(downsample);
        let coarse_height = raw.height.div_ceil(downsample);
        let linear_unit = raw.linear_unit.unwrap_or(LinearUnit {
            nits: HDR_REFERENCE_WHITE_NITS,
            assumed: true,
        });
        Ok(Self {
            width: raw.width,
            height: raw.height,
            opaque: raw.alpha == AlphaMode::Opaque,
            stored_channels: raw.alpha.stored_channels(),
            matrix,
            scale: processor.scale,
            downsample,
            coarse_width,
            coarse_height,
            color_encoding,
            linear_unit,
            intensity_target: raw.intensity_target,
        })
    }

    /// Finalizes HALF scanlines in parallel across `rayon` bands directly from
    /// validated scanline slices (e.g. uncompressed `OpenEXR` rows in place).
    pub(super) fn finalize_rows_parallel<'a, F>(
        self,
        offsets: LinearHalfLineOffsets,
        decode_sample: fn([u8; 2]) -> u16,
        row_slice: F,
        maximum_retained_bytes: Option<u64>,
    ) -> DecodeResult
    where
        F: Fn(usize) -> &'a [u8] + Sync,
    {
        let width_usize = usize_from_u32(self.width);
        let sample_count = checked_pixel_count(self.width, self.height)?
            .checked_mul(self.stored_channels)
            .ok_or(DecodeError::SizeOverflow)?;
        let mut samples = allocate_vec::<u16>(sample_count, true)?;
        let mut preview = allocate_vec::<CoarsePixel>(
            checked_pixel_count(self.coarse_width, self.coarse_height)?,
            false,
        )?;
        let coarse_rows_per_worker = usize_from_u32(self.coarse_height)
            .div_ceil(conversion_workers(self.width, self.height));
        let rows_per_worker = coarse_rows_per_worker
            .checked_mul(usize_from_u32(self.downsample))
            .ok_or(DecodeError::SizeOverflow)?;
        let row_samples = width_usize
            .checked_mul(self.stored_channels)
            .ok_or(DecodeError::SizeOverflow)?;
        let band_samples = rows_per_worker
            .checked_mul(row_samples)
            .ok_or(DecodeError::SizeOverflow)?;
        let coarse_band = coarse_rows_per_worker * usize_from_u32(self.coarse_width);
        let tables = half_sanitized_tables();
        let downsample_usize = usize_from_u32(self.downsample);

        let stats = samples
            .par_chunks_mut(band_samples)
            .zip(preview.par_chunks_mut(coarse_band))
            .enumerate()
            .map(
                |(band, (band_dst, band_preview))| -> Result<PixelStats, DecodeError> {
                    let start_row = band * rows_per_worker;
                    let rows = band_dst.len() / row_samples;
                    let mut band_preview =
                        BandPreview::new(band_preview, self.width, self.downsample, self.opaque)?;
                    let mut stats = PixelStats::EMPTY;
                    for (local_y, dst_row) in band_dst.chunks_exact_mut(row_samples).enumerate() {
                        let line = row_slice(start_row + local_y);
                        if downsample_usize == 1 {
                            let preview_row = &mut band_preview.preview
                                [local_y * width_usize..(local_y + 1) * width_usize];
                            convert_half_line(
                                line,
                                dst_row,
                                width_usize,
                                offsets,
                                decode_sample,
                                self.matrix.as_ref(),
                                self.scale,
                                self.opaque,
                                tables,
                                &mut stats,
                                |x, rgb, alpha| {
                                    preview_row[x] = coarse_pixel_unit(rgb, alpha, self.opaque);
                                },
                            );
                        } else {
                            let target_coarse_y = local_y / downsample_usize;
                            if target_coarse_y != band_preview.coarse_y {
                                band_preview.finish_row(downsample_usize);
                            }
                            let sums = &mut band_preview.sums;
                            let mut cx = 0_usize;
                            let mut step = 0_usize;
                            convert_half_line(
                                line,
                                dst_row,
                                width_usize,
                                offsets,
                                decode_sample,
                                self.matrix.as_ref(),
                                self.scale,
                                self.opaque,
                                tables,
                                &mut stats,
                                |_x, rgb, alpha| {
                                    accumulate_coarse_pixel(&mut sums[cx], rgb, alpha, self.opaque);
                                    step += 1;
                                    if step == downsample_usize {
                                        step = 0;
                                        cx += 1;
                                    }
                                },
                            );
                        }
                    }
                    band_preview.finish(rows);
                    Ok(stats)
                },
            )
            .try_reduce(|| PixelStats::EMPTY, |left, right| Ok(left.merge(&right)))?;

        self.into_decoded_image(samples, preview, &stats, maximum_retained_bytes)
    }

    pub(super) fn start_block_sink(
        self,
        offsets: LinearHalfLineOffsets,
        decode_sample: fn([u8; 2]) -> u16,
        extra_used_bytes: u64,
        limits: DecodeLimits,
    ) -> Result<LinearHalfBlockSink, DecodeError> {
        let retained = estimated_memory_cost_bytes(self.width, self.height, self.stored_channels)?;
        let scratch = estimated_conversion_scratch_bytes(self.width, self.height)?;
        let base_used_bytes = retained
            .checked_add(scratch)
            .and_then(|total| total.checked_add(extra_used_bytes))
            .ok_or(DecodeError::SizeOverflow)?;
        let memory_limit = u64_from_usize(limits.memory_ceiling_bytes);
        if base_used_bytes > memory_limit {
            return Err(DecodeError::OutputMemoryLimit {
                required: base_used_bytes,
                limit: memory_limit,
            });
        }
        let partial_budget = memory_limit.saturating_sub(base_used_bytes);
        let sample_count = checked_pixel_count(self.width, self.height)?
            .checked_mul(self.stored_channels)
            .ok_or(DecodeError::SizeOverflow)?;
        let samples = allocate_vec::<u16>(sample_count, true)?;
        let preview = allocate_vec::<CoarsePixel>(
            checked_pixel_count(self.coarse_width, self.coarse_height)?,
            false,
        )?;
        let seen_rows = allocate_vec::<bool>(usize_from_u32(self.height), false)?;
        let aligned_sums = if self.downsample > 1 {
            allocate_vec::<[f64; 4]>(usize_from_u32(self.coarse_width), false)?
        } else {
            Vec::new()
        };
        Ok(LinearHalfBlockSink {
            plan: self,
            offsets,
            decode_sample,
            samples,
            preview,
            stats: PixelStats::EMPTY,
            seen_rows,
            seen_count: 0,
            aligned_sums,
            partial_coarse: BTreeMap::new(),
            partial_bytes: 0,
            partial_budget,
            base_used_bytes,
            memory_limit,
            recycled_sums: None,
        })
    }

    fn into_decoded_image(
        self,
        samples: Vec<u16>,
        preview: Vec<CoarsePixel>,
        stats: &PixelStats,
        maximum_retained_bytes: Option<u64>,
    ) -> DecodeResult {
        let store = DecodedTileStore::new(
            self.width,
            self.height,
            self.coarse_width,
            self.coarse_height,
            self.downsample,
            preview,
            samples,
            self.stored_channels,
        );
        let effective_target =
            effective_intensity_target(SourceDynamicRange::Linear, self.intensity_target);
        let (source_peak, hdr_source) = resolve_peak_and_hdr(
            SourceDynamicRange::Linear,
            effective_target,
            None,
            stats.presentation_peak(),
        );
        let memory_cost_bytes = store.memory_cost_bytes();
        validate_retained_bytes(u64_from_usize(memory_cost_bytes), maximum_retained_bytes)?;
        #[expect(clippy::cast_possible_truncation)] // ToneMappingMetadata stores f32 nits.
        let tone_mapping = self.intensity_target.map(|target| ToneMappingMetadata {
            intensity_target_nits: target.nits() as f32,
        });
        let metadata = ImageMetadata {
            color_encoding: self.color_encoding,
            tone_mapping,
            exif: None,
            xmp: None,
        };
        Ok(Arc::new(DecodedImage {
            svg: None,
            store: Arc::new(store),
            width: self.width,
            height: self.height,
            source_dynamic_range: SourceDynamicRange::Linear,
            source_peak,
            histogram: stats.histogram,
            intensity_target: self.intensity_target,
            linear_unit: Some(self.linear_unit),
            hdr_source,
            gain_map: None,
            metadata,
            memory_cost_bytes,
        }))
    }
}

struct CoarseRowAccum {
    sums: Vec<[f64; 4]>,
    remaining_rows: usize,
    total_rows: usize,
}

/// Receives decompressed HALF scanline blocks in arbitrary order and writes
/// them straight into canonical RGB(A)16F storage, coarse preview, and stats.
pub(super) struct LinearHalfBlockSink {
    plan: LinearHalfPlan,
    offsets: LinearHalfLineOffsets,
    decode_sample: fn([u8; 2]) -> u16,
    samples: Vec<u16>,
    preview: Vec<CoarsePixel>,
    stats: PixelStats,
    seen_rows: Vec<bool>,
    seen_count: usize,
    aligned_sums: Vec<[f64; 4]>,
    partial_coarse: BTreeMap<usize, CoarseRowAccum>,
    partial_bytes: u64,
    partial_budget: u64,
    base_used_bytes: u64,
    memory_limit: u64,
    recycled_sums: Option<Vec<[f64; 4]>>,
}

impl LinearHalfBlockSink {
    pub(super) fn push_block(
        &mut self,
        top: usize,
        lines: usize,
        block_data: &[u8],
        line_bytes: usize,
    ) -> Result<(), DecodeError> {
        let height = usize_from_u32(self.plan.height);
        if lines == 0
            || top.checked_add(lines).is_none_or(|bottom| bottom > height)
            || lines.checked_mul(line_bytes) != Some(block_data.len())
        {
            return Err(DecodeError::Decoder(Box::new(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "OpenEXR block lies outside its layer or has the wrong size",
            ))));
        }
        for seen in &mut self.seen_rows[top..top + lines] {
            if *seen {
                return Err(DecodeError::Decoder(Box::new(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "OpenEXR contains duplicate scanline blocks",
                ))));
            }
            *seen = true;
        }
        self.seen_count += lines;

        let tables = half_sanitized_tables();
        let downsample = usize_from_u32(self.plan.downsample);

        if downsample == 1 {
            self.push_unit_block(top, lines, block_data, line_bytes, tables);
            return Ok(());
        }

        // Split into optional leading partial coarse row, interior complete
        // coarse rows (parallelized across rayon), and optional trailing
        // partial coarse row.
        let bottom = top + lines;
        let mid_top = top.div_ceil(downsample) * downsample;
        let mid_end = if bottom == height {
            bottom
        } else {
            (bottom / downsample) * downsample
        };
        if mid_top >= mid_end {
            return self.push_unaligned_block(top, block_data, line_bytes);
        }
        if mid_top > top {
            let lead_lines = mid_top - top;
            self.push_unaligned_block(top, &block_data[..lead_lines * line_bytes], line_bytes)?;
        }
        let mid_offset = (mid_top - top) * line_bytes;
        let mid_lines = mid_end - mid_top;
        self.push_aligned_block(
            mid_top,
            mid_lines,
            &block_data[mid_offset..mid_offset + mid_lines * line_bytes],
            line_bytes,
        )?;
        if bottom > mid_end {
            let tail_offset = (mid_end - top) * line_bytes;
            self.push_unaligned_block(mid_end, &block_data[tail_offset..], line_bytes)?;
        }
        Ok(())
    }

    fn push_unit_block(
        &mut self,
        top: usize,
        lines: usize,
        block_data: &[u8],
        line_bytes: usize,
        tables: &HalfSanitizedTables,
    ) {
        let width = usize_from_u32(self.plan.width);
        let row_samples = width * self.plan.stored_channels;
        let opaque = self.plan.opaque;
        let dst_slice = &mut self.samples[top * row_samples..(top + lines) * row_samples];
        let preview_slice = &mut self.preview[top * width..(top + lines) * width];
        let matrix = self.plan.matrix.as_ref();
        let scale = self.plan.scale;
        let offsets = self.offsets;
        let decode_sample = self.decode_sample;
        if lines >= 2 && lines.saturating_mul(width) >= CHUNK_PIXELS / 4 {
            let block_stats = dst_slice
                .par_chunks_mut(row_samples)
                .zip(preview_slice.par_chunks_mut(width))
                .zip(block_data.par_chunks_exact(line_bytes))
                .map(|((dst_row, preview_row), line)| {
                    let mut row_stats = PixelStats::EMPTY;
                    convert_half_line(
                        line,
                        dst_row,
                        width,
                        offsets,
                        decode_sample,
                        matrix,
                        scale,
                        opaque,
                        tables,
                        &mut row_stats,
                        |x, rgb, alpha| {
                            preview_row[x] = coarse_pixel_unit(rgb, alpha, opaque);
                        },
                    );
                    row_stats
                })
                .reduce(|| PixelStats::EMPTY, |left, right| left.merge(&right));
            self.stats = std::mem::replace(&mut self.stats, PixelStats::EMPTY).merge(&block_stats);
        } else {
            for ((dst_row, preview_row), line) in dst_slice
                .chunks_exact_mut(row_samples)
                .zip(preview_slice.chunks_exact_mut(width))
                .zip(block_data.chunks_exact(line_bytes))
            {
                convert_half_line(
                    line,
                    dst_row,
                    width,
                    offsets,
                    decode_sample,
                    matrix,
                    scale,
                    opaque,
                    tables,
                    &mut self.stats,
                    |x, rgb, alpha| {
                        preview_row[x] = coarse_pixel_unit(rgb, alpha, opaque);
                    },
                );
            }
        }
    }

    fn push_aligned_block(
        &mut self,
        top: usize,
        lines: usize,
        block_data: &[u8],
        line_bytes: usize,
    ) -> Result<(), DecodeError> {
        let tables = half_sanitized_tables();
        let width = usize_from_u32(self.plan.width);
        let row_samples = width * self.plan.stored_channels;
        let downsample = usize_from_u32(self.plan.downsample);
        let coarse_width = usize_from_u32(self.plan.coarse_width);
        let opaque = self.plan.opaque;
        let coarse_groups = lines.div_ceil(downsample);
        let dst_slice = &mut self.samples[top * row_samples..(top + lines) * row_samples];
        let first_cy = top / downsample;
        let preview_slice =
            &mut self.preview[first_cy * coarse_width..(first_cy + coarse_groups) * coarse_width];
        let matrix = self.plan.matrix.as_ref();
        let scale = self.plan.scale;
        let offsets = self.offsets;
        let decode_sample = self.decode_sample;
        let workers = conversion_workers(self.plan.width, self.plan.height).min(coarse_groups);
        if workers > 1 && lines.saturating_mul(width) >= CHUNK_PIXELS / 4 {
            let groups_per_worker = coarse_groups.div_ceil(workers);
            let rows_per_worker = groups_per_worker * downsample;
            let block_stats = dst_slice
                .par_chunks_mut(rows_per_worker * row_samples)
                .zip(preview_slice.par_chunks_mut(groups_per_worker * coarse_width))
                .zip(block_data.par_chunks(rows_per_worker * line_bytes))
                .map(
                    |((band_dst, band_preview), band_data)| -> Result<PixelStats, DecodeError> {
                        let mut sums = allocate_vec::<[f64; 4]>(coarse_width, false)?;
                        let mut band_stats = PixelStats::EMPTY;
                        convert_aligned_coarse_band(
                            band_data,
                            band_dst,
                            band_preview,
                            &mut sums,
                            line_bytes,
                            width,
                            row_samples,
                            downsample,
                            coarse_width,
                            offsets,
                            decode_sample,
                            matrix,
                            scale,
                            opaque,
                            tables,
                            &mut band_stats,
                        );
                        Ok(band_stats)
                    },
                )
                .try_reduce(|| PixelStats::EMPTY, |left, right| Ok(left.merge(&right)))?;
            self.stats = std::mem::replace(&mut self.stats, PixelStats::EMPTY).merge(&block_stats);
            return Ok(());
        }
        convert_aligned_coarse_band(
            block_data,
            dst_slice,
            preview_slice,
            &mut self.aligned_sums,
            line_bytes,
            width,
            row_samples,
            downsample,
            coarse_width,
            offsets,
            decode_sample,
            matrix,
            scale,
            opaque,
            tables,
            &mut self.stats,
        );
        Ok(())
    }

    fn push_unaligned_block(
        &mut self,
        top: usize,
        block_data: &[u8],
        line_bytes: usize,
    ) -> Result<(), DecodeError> {
        let tables = half_sanitized_tables();
        let width = usize_from_u32(self.plan.width);
        let height = usize_from_u32(self.plan.height);
        let row_samples = width * self.plan.stored_channels;
        let downsample = usize_from_u32(self.plan.downsample);
        let coarse_width = usize_from_u32(self.plan.coarse_width);
        let opaque = self.plan.opaque;
        let coarse_row_bytes = u64_from_usize(coarse_width)
            .checked_mul(u64_from_usize(size_of::<[f64; 4]>()))
            .ok_or(DecodeError::SizeOverflow)?;
        for (dy, line) in block_data.chunks_exact(line_bytes).enumerate() {
            let y = top + dy;
            let cy = y / downsample;
            if !self.partial_coarse.contains_key(&cy) {
                let next_bytes = self
                    .partial_bytes
                    .checked_add(coarse_row_bytes)
                    .ok_or(DecodeError::SizeOverflow)?;
                if next_bytes > self.partial_budget {
                    return Err(DecodeError::OutputMemoryLimit {
                        required: self.base_used_bytes.saturating_add(next_bytes),
                        limit: self.memory_limit,
                    });
                }
                let sums = if let Some(mut reused) = self.recycled_sums.take() {
                    reused.fill([0.0; 4]);
                    reused
                } else {
                    allocate_vec::<[f64; 4]>(coarse_width, false)?
                };
                let total_rows = (height - cy * downsample).min(downsample);
                self.partial_bytes = next_bytes;
                self.partial_coarse.insert(
                    cy,
                    CoarseRowAccum {
                        sums,
                        remaining_rows: total_rows,
                        total_rows,
                    },
                );
            }
            let Some(accum) = self.partial_coarse.get_mut(&cy) else {
                continue;
            };
            let dst_row = &mut self.samples[y * row_samples..(y + 1) * row_samples];
            let sums = &mut accum.sums;
            let mut cx = 0_usize;
            let mut step = 0_usize;
            convert_half_line(
                line,
                dst_row,
                width,
                self.offsets,
                self.decode_sample,
                self.plan.matrix.as_ref(),
                self.plan.scale,
                opaque,
                tables,
                &mut self.stats,
                |_x, rgb, alpha| {
                    accumulate_coarse_pixel(&mut sums[cx], rgb, alpha, opaque);
                    step += 1;
                    if step == downsample {
                        step = 0;
                        cx += 1;
                    }
                },
            );
            accum.remaining_rows -= 1;
            if accum.remaining_rows == 0
                && let Some(done) = self.partial_coarse.remove(&cy)
            {
                self.partial_bytes = self.partial_bytes.saturating_sub(coarse_row_bytes);
                finish_preview_row(
                    &done.sums,
                    &mut self.preview[cy * coarse_width..(cy + 1) * coarse_width],
                    width,
                    downsample,
                    done.total_rows,
                    opaque,
                );
                if self.recycled_sums.is_none() {
                    self.recycled_sums = Some(done.sums);
                }
            }
        }
        Ok(())
    }

    pub(super) fn finish(self, maximum_retained_bytes: Option<u64>) -> DecodeResult {
        let height = usize_from_u32(self.plan.height);
        if self.seen_count != height || !self.partial_coarse.is_empty() {
            return Err(DecodeError::Decoder(Box::new(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "OpenEXR file is missing scanline blocks",
            ))));
        }
        self.plan.into_decoded_image(
            self.samples,
            self.preview,
            &self.stats,
            maximum_retained_bytes,
        )
    }
}

#[expect(clippy::too_many_arguments)]
fn convert_aligned_coarse_band(
    band_data: &[u8],
    band_dst: &mut [u16],
    band_preview: &mut [CoarsePixel],
    sums: &mut [[f64; 4]],
    line_bytes: usize,
    width: usize,
    row_samples: usize,
    downsample: usize,
    coarse_width: usize,
    offsets: LinearHalfLineOffsets,
    decode_sample: fn([u8; 2]) -> u16,
    matrix: Option<&[[f32; 3]; 3]>,
    scale: f32,
    opaque: bool,
    tables: &HalfSanitizedTables,
    stats: &mut PixelStats,
) {
    let band_lines = band_dst.len() / row_samples;
    let mut dy = 0_usize;
    let mut local_cy = 0_usize;
    while dy < band_lines {
        let group_rows = (band_lines - dy).min(downsample);
        sums.fill([0.0; 4]);
        for row_offset in 0..group_rows {
            let row = dy + row_offset;
            let line = &band_data[row * line_bytes..][..line_bytes];
            let dst_row = &mut band_dst[row * row_samples..(row + 1) * row_samples];
            let mut cx = 0_usize;
            let mut step = 0_usize;
            convert_half_line(
                line,
                dst_row,
                width,
                offsets,
                decode_sample,
                matrix,
                scale,
                opaque,
                tables,
                stats,
                |_x, rgb, alpha| {
                    accumulate_coarse_pixel(&mut sums[cx], rgb, alpha, opaque);
                    step += 1;
                    if step == downsample {
                        step = 0;
                        cx += 1;
                    }
                },
            );
        }
        finish_preview_row(
            sums,
            &mut band_preview[local_cy * coarse_width..(local_cy + 1) * coarse_width],
            width,
            downsample,
            group_rows,
            opaque,
        );
        dy += group_rows;
        local_cy += 1;
    }
}

#[inline]
fn coarse_pixel_unit(rgb: &[f32; 3], alpha: f32, opaque: bool) -> CoarsePixel {
    [rgb[0], rgb[1], rgb[2], if opaque { 1.0 } else { alpha }]
}

#[inline]
fn accumulate_coarse_pixel(sum: &mut [f64; 4], rgb: &[f32; 3], alpha: f32, opaque: bool) {
    sum[0] += f64::from(rgb[0]);
    sum[1] += f64::from(rgb[1]);
    sum[2] += f64::from(rgb[2]);
    sum[3] += if opaque { 1.0 } else { f64::from(alpha) };
}

#[inline]
#[expect(clippy::too_many_arguments)]
fn convert_half_line<P>(
    line: &[u8],
    dst_row: &mut [u16],
    width: usize,
    offsets: LinearHalfLineOffsets,
    decode_sample: fn([u8; 2]) -> u16,
    matrix: Option<&[[f32; 3]; 3]>,
    scale: f32,
    opaque: bool,
    tables: &HalfSanitizedTables,
    stats: &mut PixelStats,
    mut on_pixel: P,
) where
    P: FnMut(usize, &[f32; 3], f32),
{
    let color_table = &tables.color;
    let alpha_table = &tables.alpha;
    let channel_bytes = width * 2;
    let r_pairs = line[offsets.color[0]..offsets.color[0] + channel_bytes]
        .as_chunks::<2>()
        .0;
    let g_pairs = line[offsets.color[1]..offsets.color[1] + channel_bytes]
        .as_chunks::<2>()
        .0;
    let b_pairs = line[offsets.color[2]..offsets.color[2] + channel_bytes]
        .as_chunks::<2>()
        .0;
    let a_pairs = offsets
        .alpha
        .map(|offset| line[offset..offset + channel_bytes].as_chunks::<2>().0);
    let stored_channels = if opaque { 3 } else { 4 };
    let mut f32_batch = [0.0_f32; HALF_BATCH_PIXELS * 4];

    for (chunk_idx, dst_chunk) in dst_row
        .chunks_mut(HALF_BATCH_PIXELS * stored_channels)
        .enumerate()
    {
        let base_x = chunk_idx * HALF_BATCH_PIXELS;
        let batch_pixels = dst_chunk.len() / stored_channels;
        let batch_floats = &mut f32_batch[..batch_pixels * stored_channels];
        for i in 0..batch_pixels {
            let x = base_x + i;
            let mut rgb = if offsets.is_gray {
                let y = color_table[usize::from(decode_sample(r_pairs[x]))];
                [y, y, y]
            } else {
                [
                    color_table[usize::from(decode_sample(r_pairs[x]))],
                    color_table[usize::from(decode_sample(g_pairs[x]))],
                    color_table[usize::from(decode_sample(b_pairs[x]))],
                ]
            };
            let alpha = a_pairs.map_or(1.0, |pairs| {
                alpha_table[usize::from(decode_sample(pairs[x]))]
            });
            if let Some(matrix) = matrix {
                rgb = mat3_mul_vec3_f32(matrix, rgb);
            }
            rgb = [
                sanitize_for_f16(rgb[0] * scale),
                sanitize_for_f16(rgb[1] * scale),
                sanitize_for_f16(rgb[2] * scale),
            ];
            if opaque || alpha.to_bits() == 1.0_f32.to_bits() {
                stats.add(&rgb);
            } else {
                add_premultiplied_stats(stats, &rgb, alpha);
            }
            on_pixel(x, &rgb, alpha);
            let out_base = i * stored_channels;
            batch_floats[out_base] = rgb[0];
            batch_floats[out_base + 1] = rgb[1];
            batch_floats[out_base + 2] = rgb[2];
            if !opaque {
                batch_floats[out_base + 3] = alpha;
            }
        }
        // INVARIANT: every value in `batch_floats` passed through
        // `sanitize_for_f16` ([-MAX_FINITE_F16, MAX_FINITE_F16]) or
        // `finite_alpha` ([0.0, 1.0]), so conversion to f16 is always finite.
        dst_chunk
            .reinterpret_cast_mut::<half::f16>()
            .convert_from_f32_slice(batch_floats);
    }
}

/// Borrowed interleaved pixel view for zero-copy per-frame animation conversion.
#[derive(Clone, Copy)]
pub(super) enum PixelSlice<'a> {
    U8 { samples: &'a [u8], channels: usize },
    U16 { samples: &'a [u16], channels: usize },
}

impl PixelSlice<'_> {
    #[inline]
    fn narrow_range_params(self) -> (f32, f32) {
        match self {
            Self::U16 { .. } => (4_096.0 / 65_535.0, 65_535.0 / 56_064.0),
            Self::U8 { .. } => (16.0 / 255.0, 255.0 / 219.0),
        }
    }

    #[inline]
    fn sample_f32(self, pixel_index: usize, channel: usize) -> f32 {
        match self {
            Self::U8 { samples, channels } => {
                f32::from(samples[pixel_index * channels + channel]) / 255.0
            }
            Self::U16 { samples, channels } => {
                f32::from(samples[pixel_index * channels + channel]) / 65_535.0
            }
        }
    }
}

/// Writes packed native-endian RGBA16F `u16` samples into little-endian pixel bytes.
#[inline]
pub(super) fn write_rgba16f_le_bytes(
    packed_u16: &[u16],
    dst: &mut [[u8; CANONICAL_BYTES_PER_PIXEL]],
) {
    if cfg!(target_endian = "little") {
        dst.as_flattened_mut()
            .copy_from_slice(bytemuck::cast_slice(packed_u16));
    } else {
        for (dst_pixel, bits) in dst.iter_mut().zip(packed_u16.as_chunks::<4>().0) {
            *dst_pixel = bytemuck::cast(bits.map(u16::to_le));
        }
    }
}

/// Destination sink for [`FrameColorConverter`] band conversion.
trait FramePixelSink {
    fn len(&self) -> usize;

    fn store_batch(
        &mut self,
        offset: usize,
        rgb: &[[f32; 3]],
        alphas: &[f32],
        opaque: bool,
        stats: Option<&mut PixelStats>,
    ) -> Result<(), DecodeError>;
}

fn accumulate_frame_stats(stats: &mut PixelStats, rgb: &[[f32; 3]], alphas: &[f32], opaque: bool) {
    if opaque || alphas.iter().all(|&alpha| alpha > 0.0) {
        stats.add_all(rgb);
    } else {
        for (pixel, &alpha) in rgb.iter().zip(alphas) {
            if alpha > 0.0 {
                stats.add(pixel);
            }
        }
    }
}

#[inline]
fn premultiply_rgba_batch(rgb: &[[f32; 3]], alphas: &[f32], opaque: bool, out: &mut [[f32; 4]]) {
    if opaque {
        for (dst, pixel) in out.iter_mut().zip(rgb) {
            *dst = [pixel[0], pixel[1], pixel[2], 1.0];
        }
    } else {
        for ((dst, pixel), &alpha) in out.iter_mut().zip(rgb).zip(alphas) {
            let [r, g, b] = premultiply(pixel, alpha);
            *dst = [r, g, b, alpha];
        }
    }
}

impl FramePixelSink for &mut [[u8; CANONICAL_BYTES_PER_PIXEL]] {
    #[inline]
    fn len(&self) -> usize {
        (**self).len()
    }

    fn store_batch(
        &mut self,
        offset: usize,
        rgb: &[[f32; 3]],
        alphas: &[f32],
        opaque: bool,
        mut stats: Option<&mut PixelStats>,
    ) -> Result<(), DecodeError> {
        let mut premultiplied = [[0.0_f32; 4]; HALF_BATCH_PIXELS];
        let mut packed = [0_u16; HALF_BATCH_PIXELS * 4];
        let dst = &mut self[offset..offset + rgb.len()];
        for (chunk_idx, (rgb_chunk, dst_chunk)) in rgb
            .chunks(HALF_BATCH_PIXELS)
            .zip(dst.chunks_mut(HALF_BATCH_PIXELS))
            .enumerate()
        {
            let count = rgb_chunk.len();
            let alpha_chunk = if opaque {
                &[][..]
            } else {
                let start = chunk_idx * HALF_BATCH_PIXELS;
                &alphas[start..start + count]
            };
            if let Some(stats) = stats.as_deref_mut() {
                accumulate_frame_stats(stats, rgb_chunk, alpha_chunk, opaque);
            }
            let batch = &mut premultiplied[..count];
            premultiply_rgba_batch(rgb_chunk, alpha_chunk, opaque, batch);
            let packed_slice = &mut packed[..count * 4];
            pack_batch(batch.as_flattened(), packed_slice)?;
            write_rgba16f_le_bytes(packed_slice, dst_chunk);
        }
        Ok(())
    }
}

impl FramePixelSink for &mut [CanonicalPixel] {
    #[inline]
    fn len(&self) -> usize {
        (**self).len()
    }

    fn store_batch(
        &mut self,
        offset: usize,
        rgb: &[[f32; 3]],
        alphas: &[f32],
        opaque: bool,
        mut stats: Option<&mut PixelStats>,
    ) -> Result<(), DecodeError> {
        let mut premultiplied = [[0.0_f32; 4]; HALF_BATCH_PIXELS];
        let dst = &mut self[offset..offset + rgb.len()];
        for (chunk_idx, (rgb_chunk, dst_chunk)) in rgb
            .chunks(HALF_BATCH_PIXELS)
            .zip(dst.chunks_mut(HALF_BATCH_PIXELS))
            .enumerate()
        {
            let count = rgb_chunk.len();
            let alpha_chunk = if opaque {
                &[][..]
            } else {
                let start = chunk_idx * HALF_BATCH_PIXELS;
                &alphas[start..start + count]
            };
            if let Some(stats) = stats.as_deref_mut() {
                accumulate_frame_stats(stats, rgb_chunk, alpha_chunk, opaque);
            }
            let batch = &mut premultiplied[..count];
            premultiply_rgba_batch(rgb_chunk, alpha_chunk, opaque, batch);
            pack_batch(batch.as_flattened(), dst_chunk.as_flattened_mut())?;
        }
        Ok(())
    }
}

impl FramePixelSink for &mut [[f32; 4]] {
    #[inline]
    fn len(&self) -> usize {
        (**self).len()
    }

    fn store_batch(
        &mut self,
        offset: usize,
        rgb: &[[f32; 3]],
        alphas: &[f32],
        opaque: bool,
        stats: Option<&mut PixelStats>,
    ) -> Result<(), DecodeError> {
        if let Some(stats) = stats {
            accumulate_frame_stats(stats, rgb, alphas, opaque);
        }
        premultiply_rgba_batch(rgb, alphas, opaque, &mut self[offset..offset + rgb.len()]);
        Ok(())
    }
}

fn read_pixel_slice_alphas(
    pixels: PixelSlice<'_>,
    geometry: &BandGeometry,
    source: SourceRun,
    alphas: &mut [f32],
) {
    let alpha_channel = geometry.color_channels;
    match pixels {
        PixelSlice::U8 { samples, channels } => {
            if (source.step_x, source.step_y) == (1, 0) {
                let start = (source.y * geometry.src_width + source.x) * channels;
                let end = start + alphas.len() * channels;
                for (dst, pixel) in alphas
                    .iter_mut()
                    .zip(samples[start..end].chunks_exact(channels))
                {
                    *dst = f32::from(pixel[alpha_channel]) / 255.0;
                }
            } else {
                for (dst, (x, y)) in alphas.iter_mut().zip(source.coordinates()) {
                    let index = (y * geometry.src_width + x) * channels + alpha_channel;
                    *dst = f32::from(samples[index]) / 255.0;
                }
            }
        }
        PixelSlice::U16 { samples, channels } => {
            if (source.step_x, source.step_y) == (1, 0) {
                let start = (source.y * geometry.src_width + source.x) * channels;
                let end = start + alphas.len() * channels;
                for (dst, pixel) in alphas
                    .iter_mut()
                    .zip(samples[start..end].chunks_exact(channels))
                {
                    *dst = f32::from(pixel[alpha_channel]) / 65_535.0;
                }
            } else {
                for (dst, (x, y)) in alphas.iter_mut().zip(source.coordinates()) {
                    let index = (y * geometry.src_width + x) * channels + alpha_channel;
                    *dst = f32::from(samples[index]) / 65_535.0;
                }
            }
        }
    }
}

/// Reusable per-worker scratch buffers for [`FrameColorConverter::convert_linear_row`].
pub(super) struct LinearRowScratch {
    rgb: Vec<[f32; 3]>,
    alphas: Vec<f32>,
    cms_input: Vec<f32>,
}

/// Reusable per-stream color-management and orientation converter for
/// multi-frame animation decoders (APNG, WebP, etc.).
pub(super) struct FrameColorConverter {
    processor: ColorProcessor,
    orientation: Orientation,
    alpha: AlphaMode,
    source_dynamic_range: SourceDynamicRange,
    color_channels: usize,
    direct_u8_table: Option<[f32; 256]>,
    cms_u8_table: Option<[f32; 256]>,
}

impl FrameColorConverter {
    pub(super) fn new(
        color: ColorSpec,
        alpha: AlphaMode,
        orientation: Orientation,
        intensity_target: Option<SourceIntensityTarget>,
        linear_unit: Option<LinearUnit>,
        color_channels: usize,
        clamp_to_nominal_range: bool,
    ) -> Result<Self, DecodeError> {
        let is_gray = color_channels == 1;
        let color = match color {
            ColorSpec::Icc(bytes) => {
                ColorSpec::from_matching_icc(bytes, profile_channels(false, is_gray))?
            }
            color => color,
        };
        let shell = RawImage {
            svg: None,
            width: 1,
            height: 1,
            pixels: PixelData::U8 {
                samples: Vec::new(),
                channels: color_channels + usize::from(alpha != AlphaMode::Opaque),
            },
            alpha,
            is_cmyk: false,
            orientation,
            color,
            intensity_target,
            linear_unit,
            exif: None,
            xmp: None,
            sanitize_non_finite: false,
            clamp_to_nominal_range,
            gain_map: None,
        };
        let resolved = ColorProcessor::resolve(&shell, color_channels, is_gray, None)?;
        if alpha == AlphaMode::Associated
            && matches!(
                resolved.source_dynamic_range,
                SourceDynamicRange::Pq | SourceDynamicRange::Hlg
            )
        {
            return Err(DecodeError::UnsupportedAssociatedAlphaEncoding);
        }
        let processor = resolved.processor;
        let direct_u8_table = match &processor.kind {
            ColorTransformKind::Direct {
                transfer,
                narrow_range,
                naive_cmyk: false,
                ..
            } if !processor.associated => {
                let narrow_params = narrow_range.then_some((16.0 / 255.0, 255.0 / 219.0));
                let mut table = [0.0_f32; 256];
                for (entry, code) in table.iter_mut().zip(0..=u8::MAX) {
                    let sample = f32::from(code) / 255.0;
                    *entry = transfer.to_linear(processor.prepare_sample(
                        sample,
                        1.0,
                        narrow_params,
                        false,
                    ));
                }
                Some(table)
            }
            _ => None,
        };
        let cms_u8_table = match &processor.kind {
            ColorTransformKind::MoxCms { narrow_range, .. } if !processor.associated => {
                let narrow_params = narrow_range.then_some((16.0 / 255.0, 255.0 / 219.0));
                let mut table = [0.0_f32; 256];
                for (entry, code) in table.iter_mut().zip(0..=u8::MAX) {
                    let sample = f32::from(code) / 255.0;
                    *entry = processor.prepare_sample(sample, 1.0, narrow_params, false);
                }
                Some(table)
            }
            _ => None,
        };
        Ok(Self {
            processor,
            orientation,
            alpha,
            source_dynamic_range: resolved.source_dynamic_range,
            color_channels,
            direct_u8_table,
            cms_u8_table,
        })
    }

    pub(super) const fn oriented_dimensions(&self, src_w: u32, src_h: u32) -> (u32, u32) {
        self.orientation.oriented_dimensions(src_w, src_h)
    }

    #[inline]
    pub(super) const fn tracks_peak(&self) -> bool {
        !matches!(self.source_dynamic_range, SourceDynamicRange::Sdr)
    }

    #[inline]
    fn needs_normalize(&self) -> bool {
        self.processor.hlg_gamma.is_some()
            || self.processor.scale.to_bits() != 1.0_f32.to_bits()
            || self.processor.sanitize_non_finite
    }

    /// The linear light of each 16-bit code, for a caller with `available_bytes`
    /// left. `None` if it does not fit or is not worth it. Without a table, each
    /// sample is converted on its own, with the same result.
    ///
    /// INVARIANT: the table counts as [`U16_TABLE_BYTES`] for as long as the caller
    /// keeps it (`frames_make_a_transfer_table_only_where_it_fits`,
    /// `an_apng_gives_up_its_transfer_table_when_memory_is_short`).
    pub(super) fn u16_table(
        &self,
        pixel_count: usize,
        available_bytes: usize,
    ) -> Result<Option<Vec<f32>>, DecodeError> {
        let ColorTransformKind::Direct {
            transfer,
            narrow_range,
            naive_cmyk: false,
            ..
        } = self.processor.kind
        else {
            return Ok(None);
        };
        let codes = usize::from(u16::MAX) + 1;
        if self.processor.associated
            || available_bytes < U16_TABLE_BYTES
            || pixel_count.saturating_mul(self.color_channels.min(3)) < codes
        {
            return Ok(None);
        }
        let narrow_params = narrow_range.then_some((4_096.0 / 65_535.0, 65_535.0 / 56_064.0));
        let mut table = allocate_vec::<f32>(codes, false)?;
        table
            .par_iter_mut()
            .zip(0..=u16::MAX)
            .with_min_len(MIN_CODES_PER_THREAD)
            .for_each(|(entry, code)| {
                let sample = f32::from(code) / 65_535.0;
                *entry = transfer.to_linear(self.processor.prepare_sample(
                    sample,
                    1.0,
                    narrow_params,
                    false,
                ));
            });
        Ok(Some(table))
    }

    /// What each thread of [`Self::convert_frame`] allocates.
    fn worker_bytes(&self, out_width: usize, out_count: usize) -> usize {
        let alpha = usize::from(self.alpha != AlphaMode::Opaque);
        let (batch_pixels, floats) = match &self.processor.kind {
            ColorTransformKind::Direct { .. } => (
                oriented_batch_pixels(self.orientation, out_width),
                3 + alpha,
            ),
            ColorTransformKind::MoxCms { input_channels, .. } => {
                (CHUNK_PIXELS, input_channels + 3 + alpha)
            }
        };
        out_count.min(batch_pixels) * floats * size_of::<f32>()
    }

    /// How many threads convert a frame, and the transfer table for its samples if
    /// they leave room for one.
    fn frame_resources(
        &self,
        (out_w, out_h): (u32, u32),
        out_bytes: usize,
        pixels: PixelSlice<'_>,
        limits: DecodeLimits,
    ) -> Result<(usize, Option<Vec<f32>>), DecodeError> {
        let count = checked_pixel_count(out_w, out_h)?;
        let worker_bytes = self.worker_bytes(usize_from_u32(out_w), count);
        let limit = limits.memory_ceiling_bytes;
        let workers = frame_workers((out_w, out_h), out_bytes, worker_bytes, limit)?;
        let room = limit
            .saturating_sub(out_bytes)
            .saturating_sub(workers.saturating_mul(worker_bytes));
        let table = match pixels {
            PixelSlice::U16 { .. } => self.u16_table(count, room)?,
            PixelSlice::U8 { .. } => None,
        };
        Ok((workers, table))
    }

    /// Converts one full composited frame into tightly packed little-endian
    /// premultiplied linear BT.2020 RGBA16F bytes at `(target_w, target_h)`,
    /// returning `(bytes, source_peak_nits)`.
    pub(super) fn convert_frame(
        &self,
        pixels: PixelSlice<'_>,
        src_w: u32,
        src_h: u32,
        target_w: u32,
        target_h: u32,
        limits: DecodeLimits,
    ) -> Result<(Vec<u8>, f32), DecodeError> {
        let (out_w, out_h) = self.oriented_dimensions(src_w, src_h);
        validate_dimensions(out_w, out_h)?;
        let out_count = checked_pixel_count(out_w, out_h)?;
        let scaling = (target_w, target_h) != (out_w, out_h);
        let out_bytes = check_frame_output((out_w, out_h), (target_w, target_h), limits)?;

        let out_width = usize_from_u32(out_w);
        let out_height = usize_from_u32(out_h);
        let src_width = usize_from_u32(src_w);
        let src_height = usize_from_u32(src_h);
        let opaque = self.alpha == AlphaMode::Opaque;
        let track_stats = self.tracks_peak();
        let (workers, u16_table) =
            self.frame_resources((out_w, out_h), out_bytes, pixels, limits)?;
        let rows_per_band = out_height.div_ceil(workers).max(1);
        let band_pixels = rows_per_band
            .checked_mul(out_width)
            .ok_or(DecodeError::SizeOverflow)?;
        if !scaling {
            let mut output = allocate_vec::<u8>(out_bytes, true)?;
            let band_bytes = band_pixels
                .checked_mul(CANONICAL_BYTES_PER_PIXEL)
                .ok_or(DecodeError::SizeOverflow)?;
            let stats = output
                .par_chunks_mut(band_bytes)
                .enumerate()
                .map(|(band, dst_band)| -> Result<PixelStats, DecodeError> {
                    let start_row = band * rows_per_band;
                    let mut sink = dst_band.as_chunks_mut::<CANONICAL_BYTES_PER_PIXEL>().0;
                    self.convert_band_pixels(
                        pixels,
                        &mut sink,
                        start_row,
                        out_width,
                        out_height,
                        src_width,
                        src_height,
                        opaque,
                        track_stats,
                        u16_table.as_deref(),
                    )
                })
                .try_reduce(|| PixelStats::EMPTY, |left, right| Ok(left.merge(&right)))?;
            return Ok((output, self.frame_peak(&stats)));
        }

        let mut canonical = allocate_vec::<CanonicalPixel>(out_count, true)?;
        let stats = canonical
            .par_chunks_mut(band_pixels)
            .enumerate()
            .map(|(band, mut dst_band)| -> Result<PixelStats, DecodeError> {
                let start_row = band * rows_per_band;
                self.convert_band_pixels(
                    pixels,
                    &mut dst_band,
                    start_row,
                    out_width,
                    out_height,
                    src_width,
                    src_height,
                    opaque,
                    track_stats,
                    u16_table.as_deref(),
                )
            })
            .try_reduce(|| PixelStats::EMPTY, |left, right| Ok(left.merge(&right)))?;
        // The scaled copy takes its place.
        drop(u16_table);

        let source_peak_nits = self.frame_peak(&stats);
        let remaining_limits = DecodeLimits {
            memory_ceiling_bytes: limits.memory_ceiling_bytes.saturating_sub(out_bytes),
        };
        let bytes = downscale_canonical_rgba16f(
            &canonical,
            out_w,
            out_h,
            target_w,
            target_h,
            remaining_limits,
        )?;
        Ok((bytes, source_peak_nits))
    }

    /// What [`Self::new_linear_row_scratch`] allocates.
    pub(super) fn linear_row_scratch_bytes(&self, max_row_width: usize) -> usize {
        let alpha = usize::from(self.alpha != AlphaMode::Opaque);
        let (pixels, floats) = match &self.processor.kind {
            ColorTransformKind::Direct { .. } => (DIRECT_BATCH_PIXELS, 3 + alpha),
            ColorTransformKind::MoxCms { input_channels, .. } => {
                (CHUNK_PIXELS, input_channels + 3 + alpha)
            }
        };
        max_row_width.min(pixels) * floats * size_of::<f32>()
    }

    /// Allocates reusable scratch buffers for one worker converting rows of up
    /// to `max_row_width` pixels via [`Self::convert_linear_row`].
    pub(super) fn new_linear_row_scratch(
        &self,
        max_row_width: usize,
    ) -> Result<LinearRowScratch, DecodeError> {
        let opaque = self.alpha == AlphaMode::Opaque;
        match &self.processor.kind {
            ColorTransformKind::Direct { .. } => {
                let scratch_pixels = max_row_width.min(DIRECT_BATCH_PIXELS);
                Ok(LinearRowScratch {
                    rgb: allocate_vec::<[f32; 3]>(scratch_pixels, false)?,
                    alphas: if opaque {
                        Vec::new()
                    } else {
                        allocate_vec::<f32>(scratch_pixels, false)?
                    },
                    cms_input: Vec::new(),
                })
            }
            ColorTransformKind::MoxCms { input_channels, .. } => {
                let scratch_pixels = max_row_width.min(CHUNK_PIXELS);
                let input_len = scratch_pixels
                    .checked_mul(*input_channels)
                    .ok_or(DecodeError::SizeOverflow)?;
                Ok(LinearRowScratch {
                    rgb: allocate_vec::<[f32; 3]>(scratch_pixels, false)?,
                    alphas: if opaque {
                        Vec::new()
                    } else {
                        allocate_vec::<f32>(scratch_pixels, false)?
                    },
                    cms_input: allocate_vec::<f32>(input_len, false)?,
                })
            }
        }
    }

    // APNG composites in source order and applies orientation only to the finished canvas.
    pub(super) fn convert_linear_row(
        &self,
        pixels: PixelSlice<'_>,
        mut row: &mut [[f32; 4]],
        scratch: &mut LinearRowScratch,
        u16_table: Option<&[f32]>,
    ) -> Result<(), DecodeError> {
        let width = row.len();
        let geometry = BandGeometry {
            orientation: self.orientation,
            start_row: 0,
            out_width: width,
            out_height: 1,
            src_width: width,
            src_height: 1,
            opaque: self.alpha == AlphaMode::Opaque,
            color_channels: self.color_channels,
            stored_channels: 4,
        };
        match &self.processor.kind {
            ColorTransformKind::Direct {
                transfer,
                matrix,
                narrow_range,
                naive_cmyk: _,
            } => {
                self.convert_band_pixels_direct_with_scratch(
                    pixels,
                    &mut row,
                    &geometry,
                    *transfer,
                    matrix.as_ref(),
                    *narrow_range,
                    false,
                    u16_table,
                    &mut scratch.rgb,
                    &mut scratch.alphas,
                )?;
            }
            ColorTransformKind::MoxCms {
                transform,
                input_channels,
                input_range,
                narrow_range,
                ..
            } => {
                self.convert_band_pixels_cms_with_scratch(
                    pixels,
                    &mut row,
                    &geometry,
                    transform.as_ref(),
                    *input_channels,
                    input_range.as_ref(),
                    *narrow_range,
                    false,
                    &mut scratch.cms_input,
                    &mut scratch.rgb,
                    &mut scratch.alphas,
                )?;
            }
        }
        Ok(())
    }

    pub(super) fn frame_peak(&self, stats: &PixelStats) -> f32 {
        #[expect(clippy::cast_possible_truncation)]
        if self.source_dynamic_range == SourceDynamicRange::Sdr {
            HDR_REFERENCE_WHITE_NITS
        } else {
            measured_source_peak(stats.presentation_peak()).nits() as f32
        }
    }

    #[expect(clippy::too_many_arguments)]
    fn convert_band_pixels<S: FramePixelSink>(
        &self,
        pixels: PixelSlice<'_>,
        sink: &mut S,
        start_row: usize,
        out_width: usize,
        out_height: usize,
        src_width: usize,
        src_height: usize,
        opaque: bool,
        track_stats: bool,
        u16_table: Option<&[f32]>,
    ) -> Result<PixelStats, DecodeError> {
        let geometry = BandGeometry {
            orientation: self.orientation,
            start_row,
            out_width,
            out_height,
            src_width,
            src_height,
            opaque,
            color_channels: self.color_channels,
            stored_channels: 4,
        };
        match &self.processor.kind {
            ColorTransformKind::Direct {
                transfer,
                matrix,
                narrow_range,
                naive_cmyk: _,
            } => self.convert_band_pixels_direct(
                pixels,
                sink,
                &geometry,
                *transfer,
                matrix.as_ref(),
                *narrow_range,
                track_stats,
                u16_table,
            ),
            ColorTransformKind::MoxCms {
                transform,
                input_channels,
                input_range,
                narrow_range,
                ..
            } => self.convert_band_pixels_cms(
                pixels,
                sink,
                &geometry,
                transform.as_ref(),
                *input_channels,
                input_range.as_ref(),
                *narrow_range,
                track_stats,
            ),
        }
    }

    #[expect(clippy::too_many_arguments)]
    fn read_direct_run(
        &self,
        pixels: PixelSlice<'_>,
        geometry: &BandGeometry,
        source: SourceRun,
        run_rgb: &mut [[f32; 3]],
        run_alphas: &[f32],
        transfer: TransferSpec,
        narrow_params: Option<(f32, f32)>,
        table: Option<&[f32]>,
    ) {
        match (pixels, table) {
            (PixelSlice::U8 { samples, channels }, Some(table)) => {
                map_run(samples, channels, geometry, source, run_rgb, |code| {
                    table[usize::from(code)]
                });
            }
            (PixelSlice::U16 { samples, channels }, Some(table)) => {
                map_run(samples, channels, geometry, source, run_rgb, |code| {
                    table[usize::from(code)]
                });
            }
            _ => {
                let opaque = geometry.opaque;
                let unpremultiply = self.processor.associated;
                for (i, (dst_rgb, (x, y))) in
                    run_rgb.iter_mut().zip(source.coordinates()).enumerate()
                {
                    let src_index = y * geometry.src_width + x;
                    let alpha = if opaque { 1.0 } else { run_alphas[i] };
                    *dst_rgb = if self.color_channels == 1 {
                        let v = self.processor.prepare_sample(
                            pixels.sample_f32(src_index, 0),
                            alpha,
                            narrow_params,
                            unpremultiply,
                        );
                        [transfer.to_linear(v); 3]
                    } else {
                        [0, 1, 2].map(|c| {
                            let v = self.processor.prepare_sample(
                                pixels.sample_f32(src_index, c),
                                alpha,
                                narrow_params,
                                unpremultiply,
                            );
                            transfer.to_linear(v)
                        })
                    };
                }
            }
        }
    }

    #[expect(clippy::too_many_arguments)]
    fn convert_band_pixels_direct<S: FramePixelSink>(
        &self,
        pixels: PixelSlice<'_>,
        sink: &mut S,
        geometry: &BandGeometry,
        transfer: TransferSpec,
        matrix: Option<&[[f32; 3]; 3]>,
        narrow_range: bool,
        track_stats: bool,
        u16_table: Option<&[f32]>,
    ) -> Result<PixelStats, DecodeError> {
        let total = sink.len();
        if total == 0 {
            return Ok(PixelStats::EMPTY);
        }
        let batch_pixels = oriented_batch_pixels(geometry.orientation, geometry.out_width);
        let scratch_pixels = total.min(batch_pixels);
        let mut rgb = allocate_vec::<[f32; 3]>(scratch_pixels, false)?;
        let mut alphas = if geometry.opaque {
            Vec::new()
        } else {
            allocate_vec::<f32>(scratch_pixels, false)?
        };
        self.convert_band_pixels_direct_with_scratch(
            pixels,
            sink,
            geometry,
            transfer,
            matrix,
            narrow_range,
            track_stats,
            u16_table,
            &mut rgb,
            &mut alphas,
        )
    }

    #[expect(clippy::too_many_arguments)]
    fn convert_band_pixels_direct_with_scratch<S: FramePixelSink>(
        &self,
        pixels: PixelSlice<'_>,
        sink: &mut S,
        geometry: &BandGeometry,
        transfer: TransferSpec,
        matrix: Option<&[[f32; 3]; 3]>,
        narrow_range: bool,
        track_stats: bool,
        u16_table: Option<&[f32]>,
        rgb: &mut [[f32; 3]],
        alphas: &mut [f32],
    ) -> Result<PixelStats, DecodeError> {
        let total = sink.len();
        if total == 0 {
            return Ok(PixelStats::EMPTY);
        }
        let mut stats = PixelStats::EMPTY;
        let narrow_params = narrow_range.then(|| pixels.narrow_range_params());
        let opaque = geometry.opaque;
        let needs_normalize = self.needs_normalize();
        let batch_pixels = rgb.len();
        let table = match pixels {
            PixelSlice::U8 { .. } => self.direct_u8_table.as_ref().map(<[f32; 256]>::as_slice),
            PixelSlice::U16 { .. } => u16_table,
        };

        for first in (0..total).step_by(batch_pixels) {
            let count = (total - first).min(batch_pixels);
            let rgb_batch = &mut rgb[..count];
            let alpha_batch = if opaque {
                &mut [][..]
            } else {
                &mut alphas[..count]
            };
            geometry.for_each_run(first, count, |range, source| {
                if !opaque {
                    read_pixel_slice_alphas(
                        pixels,
                        geometry,
                        source,
                        &mut alpha_batch[range.clone()],
                    );
                }
                let run_alphas = if opaque {
                    &[][..]
                } else {
                    &alpha_batch[range.clone()]
                };
                self.read_direct_run(
                    pixels,
                    geometry,
                    source,
                    &mut rgb_batch[range],
                    run_alphas,
                    transfer,
                    narrow_params,
                    table,
                );
            });
            if let Some(matrix) = matrix {
                for pixel in rgb_batch.iter_mut() {
                    *pixel = mat3_mul_vec3_f32(matrix, *pixel);
                }
            }
            if needs_normalize {
                for pixel in rgb_batch.iter_mut() {
                    self.processor.normalize(pixel);
                }
            }
            sink.store_batch(
                first,
                rgb_batch,
                alpha_batch,
                opaque,
                track_stats.then_some(&mut stats),
            )?;
        }
        Ok(stats)
    }

    #[expect(clippy::too_many_arguments)]
    fn read_cms_run(
        &self,
        pixels: PixelSlice<'_>,
        geometry: &BandGeometry,
        source: SourceRun,
        run_in: &mut [f32],
        run_alphas: &[f32],
        input_channels: usize,
        narrow_params: Option<(f32, f32)>,
    ) {
        if let (PixelSlice::U8 { samples, channels }, Some(table)) = (pixels, &self.cms_u8_table) {
            if input_channels == 3 {
                let rgb_in = run_in.as_chunks_mut::<3>().0;
                map_run(samples, channels, geometry, source, rgb_in, |code| {
                    table[usize::from(code)]
                });
                return;
            }
            if input_channels == 1 {
                if (source.step_x, source.step_y) == (1, 0) {
                    let start = (source.y * geometry.src_width + source.x) * channels;
                    let end = start + run_in.len() * channels;
                    for (dst, pixel) in run_in
                        .iter_mut()
                        .zip(samples[start..end].chunks_exact(channels))
                    {
                        *dst = table[usize::from(pixel[0])];
                    }
                } else {
                    for (dst, (x, y)) in run_in.iter_mut().zip(source.coordinates()) {
                        *dst = table[usize::from(samples[(y * geometry.src_width + x) * channels])];
                    }
                }
                return;
            }
        }
        let opaque = geometry.opaque;
        let unpremultiply = self.processor.associated;
        for (i, (dst_in, (x, y))) in run_in
            .chunks_exact_mut(input_channels)
            .zip(source.coordinates())
            .enumerate()
        {
            let src_index = y * geometry.src_width + x;
            let alpha = if opaque { 1.0 } else { run_alphas[i] };
            for (c, sample) in dst_in.iter_mut().enumerate() {
                let src_c = c.min(self.color_channels - 1);
                *sample = self.processor.prepare_sample(
                    pixels.sample_f32(src_index, src_c),
                    alpha,
                    narrow_params,
                    unpremultiply,
                );
            }
        }
    }

    #[expect(clippy::too_many_arguments)]
    fn convert_band_pixels_cms<S: FramePixelSink>(
        &self,
        pixels: PixelSlice<'_>,
        sink: &mut S,
        geometry: &BandGeometry,
        transform: &TransformF32Executor,
        input_channels: usize,
        input_range: Option<&RangeInclusive<f32>>,
        narrow_range: bool,
        track_stats: bool,
    ) -> Result<PixelStats, DecodeError> {
        let total = sink.len();
        if total == 0 {
            return Ok(PixelStats::EMPTY);
        }
        let scratch_pixels = total.min(CHUNK_PIXELS);
        let mut cms_input = allocate_vec::<f32>(scratch_pixels * input_channels, false)?;
        let mut cms_output = allocate_vec::<[f32; 3]>(scratch_pixels, false)?;
        let mut chunk_alphas = if geometry.opaque {
            Vec::new()
        } else {
            allocate_vec::<f32>(scratch_pixels, false)?
        };
        self.convert_band_pixels_cms_with_scratch(
            pixels,
            sink,
            geometry,
            transform,
            input_channels,
            input_range,
            narrow_range,
            track_stats,
            &mut cms_input,
            &mut cms_output,
            &mut chunk_alphas,
        )
    }

    #[expect(clippy::too_many_arguments)]
    fn convert_band_pixels_cms_with_scratch<S: FramePixelSink>(
        &self,
        pixels: PixelSlice<'_>,
        sink: &mut S,
        geometry: &BandGeometry,
        transform: &TransformF32Executor,
        input_channels: usize,
        input_range: Option<&RangeInclusive<f32>>,
        narrow_range: bool,
        track_stats: bool,
        cms_input: &mut [f32],
        cms_output: &mut [[f32; 3]],
        chunk_alphas: &mut [f32],
    ) -> Result<PixelStats, DecodeError> {
        let total = sink.len();
        if total == 0 {
            return Ok(PixelStats::EMPTY);
        }
        let mut stats = PixelStats::EMPTY;
        let narrow_params = narrow_range.then(|| pixels.narrow_range_params());
        let opaque = geometry.opaque;
        let needs_normalize = self.needs_normalize();

        // INVARIANT: the transform gets slices of `CHUNK_PIXELS` in output order. Its
        // SIMD code could round the last pixels of a slice differently than the rest.
        for first in (0..total).step_by(CHUNK_PIXELS) {
            let count = (total - first).min(CHUNK_PIXELS);
            let in_slice = &mut cms_input[..count * input_channels];
            let rgb = &mut cms_output[..count];
            let alphas = if opaque {
                &mut [][..]
            } else {
                &mut chunk_alphas[..count]
            };
            geometry.for_each_run(first, count, |range, source| {
                if !opaque {
                    read_pixel_slice_alphas(pixels, geometry, source, &mut alphas[range.clone()]);
                }
                let run_alphas = if opaque {
                    &[][..]
                } else {
                    &alphas[range.clone()]
                };
                self.read_cms_run(
                    pixels,
                    geometry,
                    source,
                    &mut in_slice[range.start * input_channels..range.end * input_channels],
                    run_alphas,
                    input_channels,
                    narrow_params,
                );
            });
            if let Some(range) = input_range
                && in_slice
                    .iter()
                    .any(|value| !value.is_finite() || !range.contains(value))
            {
                return Err(profile_error(
                    "extended-range samples with a range-limited ICC profile are not supported",
                ));
            }
            transform
                .transform(in_slice, rgb.as_flattened_mut())
                .map_err(profile_error)?;
            if needs_normalize {
                for pixel in rgb.iter_mut() {
                    self.processor.normalize(pixel);
                }
            }
            sink.store_batch(
                first,
                rgb,
                alphas,
                opaque,
                track_stats.then_some(&mut stats),
            )?;
        }
        Ok(stats)
    }
}

fn accumulate_premultiplied_canvas_stats(stats: &mut PixelStats, pixels: &[[f32; 4]]) {
    let mut straight = [[0.0_f32; 3]; HALF_BATCH_PIXELS];
    for chunk in pixels.chunks(HALF_BATCH_PIXELS) {
        let mut count = 0;
        for &[red, green, blue, alpha] in chunk {
            if alpha > 0.0 {
                straight[count] = [red / alpha, green / alpha, blue / alpha];
                count += 1;
            }
        }
        if count > 0 {
            stats.add_all(&straight[..count]);
        }
    }
}

fn gather_canvas_run(
    canvas: &[[f32; 4]],
    src_width: usize,
    source: SourceRun,
    dst: &mut [[f32; 4]],
) {
    if (source.step_x, source.step_y) == (1, 0) {
        let start = source.y * src_width + source.x;
        dst.copy_from_slice(&canvas[start..start + dst.len()]);
    } else {
        for (out, (x, y)) in dst.iter_mut().zip(source.coordinates()) {
            *out = canvas[y * src_width + x];
        }
    }
}

fn pack_canvas_slice_to_bytes(
    pixels: &[[f32; 4]],
    dst: &mut [[u8; CANONICAL_BYTES_PER_PIXEL]],
    stats: Option<&mut PixelStats>,
) -> Result<(), DecodeError> {
    if let Some(stats) = stats {
        accumulate_premultiplied_canvas_stats(stats, pixels);
    }
    let mut packed = [0_u16; HALF_BATCH_PIXELS * 4];
    for (src_chunk, dst_chunk) in pixels
        .chunks(HALF_BATCH_PIXELS)
        .zip(dst.chunks_mut(HALF_BATCH_PIXELS))
    {
        let packed_slice = &mut packed[..src_chunk.len() * 4];
        pack_batch(src_chunk.as_flattened(), packed_slice)?;
        write_rgba16f_le_bytes(packed_slice, dst_chunk);
    }
    Ok(())
}

fn pack_canvas_slice_to_canonical(
    pixels: &[[f32; 4]],
    dst: &mut [CanonicalPixel],
    stats: Option<&mut PixelStats>,
) -> Result<(), DecodeError> {
    if let Some(stats) = stats {
        accumulate_premultiplied_canvas_stats(stats, pixels);
    }
    for (src_chunk, dst_chunk) in pixels
        .chunks(HALF_BATCH_PIXELS)
        .zip(dst.chunks_mut(HALF_BATCH_PIXELS))
    {
        pack_batch(src_chunk.as_flattened(), dst_chunk.as_flattened_mut())?;
    }
    Ok(())
}

/// Pixels that are converted together, which are whole blocks of
/// [`TRANSPOSED_ROWS`] in images rotated by 90°.
fn oriented_batch_pixels(orientation: Orientation, out_width: usize) -> usize {
    if orientation.swaps_axes() {
        (out_width * TRANSPOSED_ROWS).min(CHUNK_PIXELS)
    } else {
        DIRECT_BATCH_PIXELS
    }
}

#[expect(clippy::too_many_arguments)]
fn pack_canvas_band<T>(
    canvas: &[[f32; 4]],
    dst: &mut [T],
    orientation: Orientation,
    start_row: usize,
    out_width: usize,
    out_height: usize,
    src_width: usize,
    src_height: usize,
    track_stats: bool,
    pack_slice: impl Fn(&[[f32; 4]], &mut [T], Option<&mut PixelStats>) -> Result<(), DecodeError>,
) -> Result<PixelStats, DecodeError> {
    let mut stats = PixelStats::EMPTY;
    if orientation == Orientation::Identity {
        let offset = start_row * out_width;
        pack_slice(
            &canvas[offset..offset + dst.len()],
            dst,
            track_stats.then_some(&mut stats),
        )?;
        return Ok(stats);
    }
    let geometry = BandGeometry {
        orientation,
        start_row,
        out_width,
        out_height,
        src_width,
        src_height,
        opaque: false,
        color_channels: 3,
        stored_channels: 4,
    };
    let batch_pixels = oriented_batch_pixels(orientation, out_width);
    let mut scratch = allocate_vec::<[f32; 4]>(dst.len().min(batch_pixels), false)?;
    for first in (0..dst.len()).step_by(batch_pixels) {
        let count = (dst.len() - first).min(batch_pixels);
        let batch = &mut scratch[..count];
        geometry.for_each_run(first, count, |range, source| {
            gather_canvas_run(canvas, src_width, source, &mut batch[range]);
        });
        pack_slice(
            batch,
            &mut dst[first..first + count],
            track_stats.then_some(&mut stats),
        )?;
    }
    Ok(stats)
}

/// What each thread of [`pack_premultiplied_canvas_rgba16f`] allocates to gather
/// the pixels of a turned or mirrored canvas. Up to twice its output if the image
/// is small.
pub(super) fn canvas_worker_bytes(
    orientation: Orientation,
    src_w: u32,
    src_h: u32,
) -> Result<usize, DecodeError> {
    if orientation == Orientation::Identity {
        return Ok(0);
    }
    let (out_w, out_h) = orientation.oriented_dimensions(src_w, src_h);
    let batch_pixels = oriented_batch_pixels(orientation, usize_from_u32(out_w));
    Ok(checked_pixel_count(out_w, out_h)?.min(batch_pixels) * size_of::<[f32; 4]>())
}

/// Packs a premultiplied linear BT.2020 `f32` RGBA canvas (as maintained by APNG)
/// with `orientation` applied into tightly packed little-endian RGBA16F bytes at
/// `(target_w, target_h)`, returning `(bytes, source_peak_nits)`.
#[expect(clippy::too_many_arguments)]
pub(super) fn pack_premultiplied_canvas_rgba16f(
    canvas: &[[f32; 4]],
    src_w: u32,
    src_h: u32,
    orientation: Orientation,
    target_w: u32,
    target_h: u32,
    converter: &FrameColorConverter,
    limits: DecodeLimits,
) -> Result<(Vec<u8>, f32), DecodeError> {
    let (out_w, out_h) = orientation.oriented_dimensions(src_w, src_h);
    validate_dimensions(out_w, out_h)?;
    let out_count = checked_pixel_count(out_w, out_h)?;
    let scaling = (out_w, out_h) != (target_w, target_h);
    let out_bytes = check_frame_output((out_w, out_h), (target_w, target_h), limits)?;

    let out_width = usize_from_u32(out_w);
    let out_height = usize_from_u32(out_h);
    let src_width = usize_from_u32(src_w);
    let src_height = usize_from_u32(src_h);
    let track_stats = converter.tracks_peak();
    let workers = frame_workers(
        (out_w, out_h),
        out_bytes,
        canvas_worker_bytes(orientation, src_w, src_h)?,
        limits.memory_ceiling_bytes,
    )?;
    let rows_per_band = out_height.div_ceil(workers).max(1);
    let band_pixels = rows_per_band
        .checked_mul(out_width)
        .ok_or(DecodeError::SizeOverflow)?;

    if !scaling {
        let mut output = allocate_vec::<u8>(out_bytes, true)?;
        let band_bytes = band_pixels
            .checked_mul(CANONICAL_BYTES_PER_PIXEL)
            .ok_or(DecodeError::SizeOverflow)?;
        let stats = output
            .par_chunks_mut(band_bytes)
            .enumerate()
            .map(|(band, dst_band)| {
                let dst = dst_band.as_chunks_mut::<CANONICAL_BYTES_PER_PIXEL>().0;
                pack_canvas_band(
                    canvas,
                    dst,
                    orientation,
                    band * rows_per_band,
                    out_width,
                    out_height,
                    src_width,
                    src_height,
                    track_stats,
                    pack_canvas_slice_to_bytes,
                )
            })
            .try_reduce(|| PixelStats::EMPTY, |left, right| Ok(left.merge(&right)))?;
        return Ok((output, converter.frame_peak(&stats)));
    }

    let mut canonical = allocate_vec::<CanonicalPixel>(out_count, true)?;
    let stats = canonical
        .par_chunks_mut(band_pixels)
        .enumerate()
        .map(|(band, dst)| {
            pack_canvas_band(
                canvas,
                dst,
                orientation,
                band * rows_per_band,
                out_width,
                out_height,
                src_width,
                src_height,
                track_stats,
                pack_canvas_slice_to_canonical,
            )
        })
        .try_reduce(|| PixelStats::EMPTY, |left, right| Ok(left.merge(&right)))?;
    let source_peak_nits = converter.frame_peak(&stats);
    let remaining_limits = DecodeLimits {
        memory_ceiling_bytes: limits.memory_ceiling_bytes.saturating_sub(out_bytes),
    };
    let bytes = downscale_canonical_rgba16f(
        &canonical,
        out_w,
        out_h,
        target_w,
        target_h,
        remaining_limits,
    )?;
    Ok((bytes, source_peak_nits))
}

/// Linear-light area-box downscaler for premultiplied RGBA16F frames when an
/// animation exceeds GPU texture dimension or budget limits.
#[expect(clippy::cast_precision_loss)] // Image dimensions fit accurately in f64 box weights.
pub(super) fn downscale_canonical_rgba16f(
    source: &[CanonicalPixel],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    limits: DecodeLimits,
) -> Result<Vec<u8>, DecodeError> {
    validate_dimensions(dst_w, dst_h)?;
    let dst_count = checked_pixel_count(dst_w, dst_h)?;
    let dst_bytes = dst_count
        .checked_mul(CANONICAL_BYTES_PER_PIXEL)
        .ok_or(DecodeError::SizeOverflow)?;
    if dst_bytes > limits.memory_ceiling_bytes {
        return Err(DecodeError::OutputMemoryLimit {
            required: u64_from_usize(dst_bytes),
            limit: u64_from_usize(limits.memory_ceiling_bytes),
        });
    }
    let mut output = allocate_vec::<u8>(dst_bytes, true)?;
    let src_width = usize_from_u32(src_w);
    let src_height = usize_from_u32(src_h);
    let dst_width = usize_from_u32(dst_w);
    let dst_height = usize_from_u32(dst_h);
    let dst_row_bytes = dst_width
        .checked_mul(CANONICAL_BYTES_PER_PIXEL)
        .ok_or(DecodeError::SizeOverflow)?;

    output
        .par_chunks_mut(dst_row_bytes)
        .enumerate()
        .try_for_each(|(dy, dst_row_bytes)| -> Result<(), DecodeError> {
            let y0 = (dy * src_height) / dst_height;
            let y1 = (((dy + 1) * src_height).div_ceil(dst_height))
                .max(y0 + 1)
                .min(src_height);
            let dst_row = dst_row_bytes.as_chunks_mut::<CANONICAL_BYTES_PER_PIXEL>().0;
            let mut floats = [[0.0_f32; 4]; HALF_BATCH_PIXELS];
            let mut packed = [0_u16; HALF_BATCH_PIXELS * 4];
            for (chunk_idx, dst_chunk) in dst_row.chunks_mut(HALF_BATCH_PIXELS).enumerate() {
                let base_x = chunk_idx * HALF_BATCH_PIXELS;
                let count = dst_chunk.len();
                let batch_floats = &mut floats[..count];
                for (i, dst_rgba) in batch_floats.iter_mut().enumerate() {
                    let dx = base_x + i;
                    let x0 = (dx * src_width) / dst_width;
                    let x1 = (((dx + 1) * src_width).div_ceil(dst_width))
                        .max(x0 + 1)
                        .min(src_width);
                    let mut accum = [0.0_f64; 4];
                    let mut samples = 0_u64;
                    for sy in y0..y1 {
                        let row_offset = sy * src_width;
                        for sx in x0..x1 {
                            let px = source[row_offset + sx];
                            for c in 0..4 {
                                accum[c] += f64::from(half::f16::from_bits(px[c]).to_f32());
                            }
                            samples += 1;
                        }
                    }
                    let inv = if samples > 0 {
                        1.0 / (samples as f64)
                    } else {
                        0.0
                    };
                    #[expect(clippy::cast_possible_truncation)]
                    {
                        *dst_rgba = [
                            (accum[0] * inv) as f32,
                            (accum[1] * inv) as f32,
                            (accum[2] * inv) as f32,
                            finite_alpha((accum[3] * inv) as f32),
                        ];
                    }
                }
                let packed_slice = &mut packed[..count * 4];
                pack_batch(batch_floats.as_flattened(), packed_slice)?;
                write_rgba16f_le_bytes(packed_slice, dst_chunk);
            }
            Ok(())
        })?;
    Ok(output)
}

/// Serializes canonical premultiplied RGBA16F pixels into little-endian bytes
/// ready for `TextureUploadLayout::rgba16f`.
pub(super) fn canonical_to_rgba16f_bytes(
    pixels: &[CanonicalPixel],
    limits: DecodeLimits,
) -> Result<Vec<u8>, DecodeError> {
    let byte_len = pixels
        .len()
        .checked_mul(CANONICAL_BYTES_PER_PIXEL)
        .ok_or(DecodeError::SizeOverflow)?;
    if byte_len > limits.memory_ceiling_bytes {
        return Err(DecodeError::OutputMemoryLimit {
            required: u64_from_usize(byte_len),
            limit: u64_from_usize(limits.memory_ceiling_bytes),
        });
    }
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(byte_len)
        .map_err(|source| DecodeError::OutputAllocation {
            required: byte_len,
            source,
        })?;
    if cfg!(target_endian = "little") {
        let src: &[u8] = bytemuck::cast_slice(pixels);
        if byte_len > SERIAL_CLEAR_BYTES {
            bytes.par_extend(src.par_iter().copied());
        } else {
            bytes.extend_from_slice(src);
        }
    } else {
        bytes.resize(byte_len, 0);
        for (src, dst) in pixels
            .iter()
            .zip(bytes.as_chunks_mut::<CANONICAL_BYTES_PER_PIXEL>().0)
        {
            *dst = bytemuck::cast(src.map(u16::to_le));
        }
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests;

#[test]
fn coarse_associated_pixels_stay_premultiplied_and_keep_additive_light() {
    for (alpha, energy) in [(0.5, 0.25), (0.00001, 2.0), (0.0, 1.5)] {
        let mut pixel = [[0.0; 4]];
        let mut band = BandPreview::new(&mut pixel, 1, 1, false).expect("preview");
        band.add_premultiplied(0, &[[energy, energy, energy, alpha]]);
        assert_eq!(pixel[0], [energy, energy, energy, alpha]);
    }
}

#[test]
fn downsampled_associated_preview_averages_premultiplied_channels() {
    let mut pixel = [[0.0; 4]];
    let mut band = BandPreview::new(&mut pixel, 2, 2, false).expect("preview");
    band.add_premultiplied(0, &[[0.5, 0.0, 0.0, 0.5], [0.0, 0.25, 0.0, 0.25]]);
    band.finish(1);
    assert_eq!(pixel[0], [0.25, 0.125, 0.0, 0.375]);
}

#[test]
fn animation_converter_filters_pq_glints_before_downscaling() {
    let converter = FrameColorConverter::new(
        ColorSpec::from_cicp(9, 16, 0, true).expect("PQ"),
        AlphaMode::Opaque,
        Orientation::Identity,
        resolve_hdr_intensity_target(16, None, None),
        None,
        3,
        true,
    )
    .expect("frame converter");
    let mut samples = vec![0; 10_000 * 3];
    samples[..3].fill(255);
    let (bytes, peak) = converter
        .convert_frame(
            PixelSlice::U8 {
                samples: &samples,
                channels: 3,
            },
            100,
            100,
            1,
            1,
            DecodeLimits::from_memory_ceiling_mib(64),
        )
        .expect("downscale");
    assert_eq!(peak, HDR_REFERENCE_WHITE_NITS);
    let red = half::f16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
    assert!((red - 1.0 / HDR_REFERENCE_WHITE_NITS).abs() < 0.00001);
}

#[test]
fn fused_mul_add_matches_mul_add_bit_for_bit() {
    let halfway = f32::from_bits(0x3F80_0001);
    for (a, b, c) in [
        (1.0, 1.0, f32::EPSILON / 2.0),
        (halfway, halfway, -1.0),
        (1.0e-30, 1.0e-10, 0.0),
        (f32::MAX, 2.0, -f32::MAX),
        (f32::NAN, 1.0, 0.0),
        (-0.0, 0.0, -0.0),
    ] {
        assert_eq!(fused_mul_add(a, b, c).to_bits(), a.mul_add(b, c).to_bits());
    }
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next_f32 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        #[expect(clippy::cast_possible_truncation)]
        f32::from_bits(state as u32)
    };
    for _ in 0..200_000 {
        let (a, b, c) = (next_f32(), next_f32(), next_f32());
        let expected = a.mul_add(b, c);
        let actual = fused_mul_add(a, b, c);
        if expected.is_nan() {
            assert!(actual.is_nan());
        } else {
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
    }
}

#[test]
fn half_sanitized_tables_match_scalar_functions_exhaustively() {
    let tables = half_sanitized_tables();
    for bits in 0..=u16::MAX {
        let value = half::f16::from_bits(bits).to_f32();
        assert_eq!(
            tables.color[usize::from(bits)].to_bits(),
            sanitize_float(value).to_bits()
        );
        assert_eq!(
            tables.alpha[usize::from(bits)].to_bits(),
            finite_alpha(value).to_bits()
        );
    }
}
