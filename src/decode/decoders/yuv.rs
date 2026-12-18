//! Shared 8/10/12-bit planar YUV/monochrome to interleaved RGB(A) conversion
//! used by the AVIF and HEIC backends.

use super::pipeline::{PixelData, allocate_vec};
use crate::decode::DecodeError;
use crate::units::usize_from_u32;

/// Chroma subsampling layout of planar YUV / monochrome frames.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum YuvLayout {
    Monochrome,
    Yuv420,
    Yuv422,
    Yuv444,
}

/// ITU-T H.273 matrix coefficients used for YCbCr -> RGB conversion.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum YuvMatrix {
    Identity,
    Bt709,
    Fcc,
    Bt601,
    Smpte240,
    Bt2020Ncl,
    YCgCo,
}

impl YuvMatrix {
    pub(super) const fn from_cicp(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Identity),
            1 => Some(Self::Bt709),
            4 => Some(Self::Fcc),
            2 | 5 | 6 => Some(Self::Bt601),
            7 => Some(Self::Smpte240),
            8 => Some(Self::YCgCo),
            9 => Some(Self::Bt2020Ncl),
            _ => None,
        }
    }

    /// Returns `(kr, kb)` luminance weights for standard YCbCr matrices.
    const fn kr_kb(self) -> (f32, f32) {
        match self {
            Self::Bt709 => (0.2126, 0.0722),
            Self::Fcc => (0.30, 0.11),
            Self::Bt601 => (0.299, 0.114),
            Self::Smpte240 => (0.212, 0.087),
            Self::Bt2020Ncl => (0.2627, 0.0593),
            Self::Identity | Self::YCgCo => (0.0, 0.0),
        }
    }
}

/// Borrowed view of one planar channel stored as native-endian `u8` (for 8-bit)
/// or `u16` (for >8-bit, stored in the low `bit_depth` bits).
pub(super) struct PlaneRef<'a> {
    pub(super) bytes: &'a [u8],
    pub(super) stride_bytes: usize,
    pub(super) width: u32,
    pub(super) height: u32,
}

impl PlaneRef<'_> {
    fn validate(&self, high_bit_depth: bool, label: &str) -> Result<(), DecodeError> {
        if self.width == 0 || self.height == 0 {
            return Err(DecodeError::InvalidDimensions {
                width: self.width,
                height: self.height,
            });
        }
        let bps = if high_bit_depth { 2_usize } else { 1_usize };
        let row_bytes = usize_from_u32(self.width)
            .checked_mul(bps)
            .ok_or(DecodeError::SizeOverflow)?;
        if self.stride_bytes < row_bytes {
            return Err(yuv_err(format!(
                "{label} plane stride smaller than row width"
            )));
        }
        let required = usize_from_u32(self.height - 1)
            .checked_mul(self.stride_bytes)
            .and_then(|offset| offset.checked_add(row_bytes))
            .ok_or(DecodeError::SizeOverflow)?;
        if self.bytes.len() < required {
            return Err(yuv_err(format!("{label} plane buffer truncated")));
        }
        Ok(())
    }

    #[inline]
    fn sample_u16(&self, x: usize, y: usize, high_bit_depth: bool) -> u16 {
        let clamped_x = x.min(usize_from_u32(self.width).saturating_sub(1));
        let clamped_y = y.min(usize_from_u32(self.height).saturating_sub(1));
        if high_bit_depth {
            let offset = clamped_y * self.stride_bytes + clamped_x * 2;
            u16::from_ne_bytes([self.bytes[offset], self.bytes[offset + 1]])
        } else {
            u16::from(self.bytes[clamped_y * self.stride_bytes + clamped_x])
        }
    }
}

/// Optional alpha plane attached to a YUV/monochrome frame.
pub(super) struct AlphaPlane<'a> {
    pub(super) plane: PlaneRef<'a>,
    pub(super) bit_depth: u8,
    pub(super) full_range: bool,
}

/// Parameters describing one planar YUV/monochrome image to convert.
pub(super) struct YuvFrame<'a> {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) bit_depth: u8,
    pub(super) layout: YuvLayout,
    pub(super) matrix: YuvMatrix,
    pub(super) full_range: bool,
    pub(super) y: PlaneRef<'a>,
    pub(super) u: Option<PlaneRef<'a>>,
    pub(super) v: Option<PlaneRef<'a>>,
    pub(super) alpha: Option<AlphaPlane<'a>>,
}

struct YuvCoeffs {
    y_offset: f32,
    y_scale: f32,
    uv_offset: f32,
    uv_scale: f32,
    red_from_v: f32,
    green_from_v: f32,
    green_from_u: f32,
    blue_from_u: f32,
}

impl YuvCoeffs {
    fn new(matrix: YuvMatrix, bit_depth: u8, full_range: bool) -> Self {
        let max_code = f32::from(bit_depth_max_u16(bit_depth));
        let (y_offset, y_scale, uv_offset, uv_scale) = if full_range {
            let mid = f32::from(1_u16 << (bit_depth.saturating_sub(1).min(15)));
            (0.0_f32, 1.0 / max_code, mid, 1.0 / max_code)
        } else {
            let scale_shift = f32::from(1_u16 << bit_depth.saturating_sub(8).min(8));
            (
                16.0 * scale_shift,
                1.0 / (219.0 * scale_shift),
                128.0 * scale_shift,
                1.0 / (224.0 * scale_shift),
            )
        };
        let (kr, kb) = matrix.kr_kb();
        let kg = 1.0 - kr - kb;
        let green_from_v = if kg > 0.0 {
            -2.0 * kr * (1.0 - kr) / kg
        } else {
            0.0
        };
        let green_from_u = if kg > 0.0 {
            -2.0 * kb * (1.0 - kb) / kg
        } else {
            0.0
        };
        Self {
            y_offset,
            y_scale,
            uv_offset,
            uv_scale,
            red_from_v: 2.0 * (1.0 - kr),
            green_from_v,
            green_from_u,
            blue_from_u: 2.0 * (1.0 - kb),
        }
    }

    #[inline]
    fn to_rgb(&self, matrix: YuvMatrix, y_raw: f32, u_raw: f32, v_raw: f32) -> [f32; 3] {
        match matrix {
            // ITU-T H.273 Identity (matrix 0): plane 0 = G, plane 1 = B, plane 2 = R.
            YuvMatrix::Identity => [
                (v_raw - self.y_offset) * self.y_scale,
                (y_raw - self.y_offset) * self.y_scale,
                (u_raw - self.y_offset) * self.y_scale,
            ],
            YuvMatrix::YCgCo => {
                let y = (y_raw - self.y_offset) * self.y_scale;
                let cg = (u_raw - self.uv_offset) * self.uv_scale;
                let co = (v_raw - self.uv_offset) * self.uv_scale;
                let t = y - cg;
                [t + co, y + cg, t - co]
            }
            _ => {
                let y = (y_raw - self.y_offset) * self.y_scale;
                let cb = (u_raw - self.uv_offset) * self.uv_scale;
                let cr = (v_raw - self.uv_offset) * self.uv_scale;
                [
                    y + self.red_from_v * cr,
                    y + self.green_from_v * cr + self.green_from_u * cb,
                    y + self.blue_from_u * cb,
                ]
            }
        }
    }
}

fn bit_depth_max_u16(bit_depth: u8) -> u16 {
    if bit_depth >= 16 {
        u16::MAX
    } else {
        (1_u16 << bit_depth) - 1
    }
}

fn yuv_err(message: impl Into<String>) -> DecodeError {
    DecodeError::Decoder(Box::new(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        message.into(),
    )))
}

/// Converts a planar 8/10/12-bit YUV or monochrome frame into interleaved
/// [`PixelData`] (`U8` for 8-bit, `U16` normalized to full `0..=65_535` for
/// 10/12-bit).
pub(super) fn yuv_to_pixel_data(frame: &YuvFrame<'_>) -> Result<PixelData, DecodeError> {
    yuv_region(frame, (0, 0))
}

// Offsets are in luma pixels. Add them before subsampling to preserve odd crop phase.
pub(super) fn yuv_region(
    frame: &YuvFrame<'_>,
    origin: (usize, usize),
) -> Result<PixelData, DecodeError> {
    let (left, top) = origin;
    if frame.width == 0 || frame.height == 0 {
        return Err(DecodeError::InvalidDimensions {
            width: frame.width,
            height: frame.height,
        });
    }
    let high_bit_depth = frame.bit_depth > 8;
    frame.y.validate(high_bit_depth, "Y")?;
    if let Some(alpha) = &frame.alpha {
        alpha.plane.validate(alpha.bit_depth > 8, "alpha")?;
    }
    let width = usize_from_u32(frame.width);
    let height = usize_from_u32(frame.height);
    let pixel_count = width.checked_mul(height).ok_or(DecodeError::SizeOverflow)?;
    let has_alpha = frame.alpha.is_some();
    let is_mono = frame.layout == YuvLayout::Monochrome;
    let channels = if is_mono {
        if has_alpha { 2 } else { 1 }
    } else if has_alpha {
        4
    } else {
        3
    };
    let sample_count = pixel_count
        .checked_mul(channels)
        .ok_or(DecodeError::SizeOverflow)?;
    let output_u16 = high_bit_depth || frame.alpha.as_ref().is_some_and(|a| a.bit_depth > 8);

    if is_mono {
        return convert_monochrome(frame, width, height, channels, sample_count, output_u16);
    }

    let u_plane = frame
        .u
        .as_ref()
        .ok_or_else(|| yuv_err("color YUV frame is missing U plane"))?;
    let v_plane = frame
        .v
        .as_ref()
        .ok_or_else(|| yuv_err("color YUV frame is missing V plane"))?;
    u_plane.validate(high_bit_depth, "U")?;
    v_plane.validate(high_bit_depth, "V")?;
    let coeffs = YuvCoeffs::new(frame.matrix, frame.bit_depth, frame.full_range);

    if output_u16 {
        let mut out = allocate_vec::<u16>(sample_count, false)?;
        for dy in 0..height {
            let cy = chroma_coord(top + dy, frame.layout, true);
            for dx in 0..width {
                let cx = chroma_coord(left + dx, frame.layout, false);
                let y_raw = f32::from(frame.y.sample_u16(dx, dy, high_bit_depth));
                let u_raw = f32::from(u_plane.sample_u16(cx, cy, high_bit_depth));
                let v_raw = f32::from(v_plane.sample_u16(cx, cy, high_bit_depth));
                let rgb = coeffs.to_rgb(frame.matrix, y_raw, u_raw, v_raw);
                let dst = (dy * width + dx) * channels;
                out[dst] = float_to_u16(rgb[0]);
                out[dst + 1] = float_to_u16(rgb[1]);
                out[dst + 2] = float_to_u16(rgb[2]);
                if let Some(alpha) = &frame.alpha {
                    out[dst + 3] = float_to_u16(sample_alpha_f32(alpha, dx, dy));
                }
            }
        }
        Ok(PixelData::U16 {
            samples: out,
            channels,
        })
    } else {
        let mut out = allocate_vec::<u8>(sample_count, false)?;
        for dy in 0..height {
            let cy = chroma_coord(top + dy, frame.layout, true);
            for dx in 0..width {
                let cx = chroma_coord(left + dx, frame.layout, false);
                let y_raw = f32::from(frame.y.sample_u16(dx, dy, false));
                let u_raw = f32::from(u_plane.sample_u16(cx, cy, false));
                let v_raw = f32::from(v_plane.sample_u16(cx, cy, false));
                let rgb = coeffs.to_rgb(frame.matrix, y_raw, u_raw, v_raw);
                let dst = (dy * width + dx) * channels;
                out[dst] = float_to_u8(rgb[0]);
                out[dst + 1] = float_to_u8(rgb[1]);
                out[dst + 2] = float_to_u8(rgb[2]);
                if let Some(alpha) = &frame.alpha {
                    out[dst + 3] = float_to_u8(sample_alpha_f32(alpha, dx, dy));
                }
            }
        }
        Ok(PixelData::U8 {
            samples: out,
            channels,
        })
    }
}

fn convert_monochrome(
    frame: &YuvFrame<'_>,
    width: usize,
    height: usize,
    channels: usize,
    sample_count: usize,
    output_u16: bool,
) -> Result<PixelData, DecodeError> {
    let high_bit_depth = frame.bit_depth > 8;
    let max_code = f32::from(bit_depth_max_u16(frame.bit_depth));
    let (y_offset, y_scale) = if frame.full_range {
        (0.0_f32, 1.0 / max_code)
    } else {
        let scale_shift = f32::from(1_u16 << frame.bit_depth.saturating_sub(8).min(8));
        (16.0 * scale_shift, 1.0 / (219.0 * scale_shift))
    };

    if output_u16 {
        let mut out = allocate_vec::<u16>(sample_count, false)?;
        for dy in 0..height {
            for dx in 0..width {
                let y =
                    (f32::from(frame.y.sample_u16(dx, dy, high_bit_depth)) - y_offset) * y_scale;
                let dst = (dy * width + dx) * channels;
                out[dst] = float_to_u16(y);
                if let Some(alpha) = &frame.alpha {
                    out[dst + 1] = float_to_u16(sample_alpha_f32(alpha, dx, dy));
                }
            }
        }
        Ok(PixelData::U16 {
            samples: out,
            channels,
        })
    } else {
        let mut out = allocate_vec::<u8>(sample_count, false)?;
        for dy in 0..height {
            for dx in 0..width {
                let y = (f32::from(frame.y.sample_u16(dx, dy, false)) - y_offset) * y_scale;
                let dst = (dy * width + dx) * channels;
                out[dst] = float_to_u8(y);
                if let Some(alpha) = &frame.alpha {
                    out[dst + 1] = float_to_u8(sample_alpha_f32(alpha, dx, dy));
                }
            }
        }
        Ok(PixelData::U8 {
            samples: out,
            channels,
        })
    }
}

#[inline]
const fn chroma_coord(coord: usize, layout: YuvLayout, vertical: bool) -> usize {
    match layout {
        YuvLayout::Yuv420 => coord / 2,
        YuvLayout::Yuv422 => {
            if vertical {
                coord
            } else {
                coord / 2
            }
        }
        YuvLayout::Yuv444 | YuvLayout::Monochrome => coord,
    }
}

#[inline]
fn sample_alpha_f32(alpha: &AlphaPlane<'_>, x: usize, y: usize) -> f32 {
    let raw = f32::from(alpha.plane.sample_u16(x, y, alpha.bit_depth > 8));
    if alpha.full_range {
        raw / f32::from(bit_depth_max_u16(alpha.bit_depth))
    } else {
        let scale_shift = f32::from(1_u16 << alpha.bit_depth.saturating_sub(8).min(8));
        (raw - 16.0 * scale_shift) / (219.0 * scale_shift)
    }
}

#[inline]
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn float_to_u8(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[inline]
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn float_to_u16(value: f32) -> u16 {
    (value.clamp(0.0, 1.0) * 65_535.0).round() as u16
}
