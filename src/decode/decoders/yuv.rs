//! Shared 8/10/12-bit planar YUV/monochrome to interleaved RGB(A) conversion
//! used by the AVIF and HEIC backends.

use rayon::iter::{IndexedParallelIterator, ParallelIterator};
use rayon::slice::ParallelSliceMut;

use super::pipeline::{CHUNK_PIXELS, PixelData, allocate_vec};
use crate::decode::DecodeError;
use crate::units::usize_from_u32;

/// Color pixels converted together, few enough for the first-level cache. Even,
/// so that every batch starts at the same phase of subsampled chroma.
const BATCH_PIXELS: usize = 256;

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
        validate_plane_bounds(
            self.width,
            self.height,
            self.stride_bytes,
            if high_bit_depth { 2 } else { 1 },
            self.bytes.len(),
            label,
        )
    }

    fn samples<const HIGH: bool>(&self, row: usize) -> impl Iterator<Item = f32> {
        let start = row * self.stride_bytes;
        let bytes = if HIGH { 2 } else { 1 };
        let range = start..start + usize_from_u32(self.width) * bytes;
        self.bytes[range].chunks_exact(bytes).map(|sample| {
            if HIGH {
                f32::from(u16::from_ne_bytes([sample[0], sample[1]]))
            } else {
                f32::from(sample[0])
            }
        })
    }

    /// Fills `out` with the samples of a row from column `left` on.
    fn read<const HIGH: bool>(&self, row: usize, left: usize, out: &mut [f32]) {
        let bytes = if HIGH { 2 } else { 1 };
        let start = row * self.stride_bytes + left * bytes;
        let samples = &self.bytes[start..start + out.len() * bytes];
        if HIGH {
            for (out, &sample) in out.iter_mut().zip(samples.as_chunks::<2>().0) {
                *out = f32::from(u16::from_ne_bytes(sample));
            }
        } else {
            for (out, &sample) in out.iter_mut().zip(samples) {
                *out = f32::from(sample);
            }
        }
    }
}

/// Checks that `data_len` bytes hold every row that the dimensions promise.
/// `label` names the plane in errors.
pub(super) fn validate_plane_bounds(
    width: u32,
    height: u32,
    stride: usize,
    bytes_per_pixel: usize,
    data_len: usize,
    label: &str,
) -> Result<(), DecodeError> {
    if width == 0 || height == 0 {
        return Err(DecodeError::InvalidDimensions { width, height });
    }
    let row_bytes = usize_from_u32(width)
        .checked_mul(bytes_per_pixel)
        .ok_or(DecodeError::SizeOverflow)?;
    if stride < row_bytes {
        return Err(yuv_err(format!(
            "{label} plane stride smaller than row width"
        )));
    }
    let required = usize_from_u32(height - 1)
        .checked_mul(stride)
        .and_then(|offset| offset.checked_add(row_bytes))
        .ok_or(DecodeError::SizeOverflow)?;
    if data_len < required {
        return Err(yuv_err(format!("{label} plane buffer truncated")));
    }
    Ok(())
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

    fn luma(&self, raw: f32) -> f32 {
        (raw - self.y_offset) * self.y_scale
    }

    fn identity(&self, y: f32, u: f32, v: f32) -> [f32; 3] {
        // H.273 matrix 0 stores G, B, R in plane order.
        [self.luma(v), self.luma(y), self.luma(u)]
    }

    fn ycgco(&self, raw: f32, u: f32, v: f32) -> [f32; 3] {
        let y = self.luma(raw);
        let cg = (u - self.uv_offset) * self.uv_scale;
        let co = (v - self.uv_offset) * self.uv_scale;
        let t = y - cg;
        [t + co, y + cg, t - co]
    }

    fn ycbcr(&self, raw: f32, u: f32, v: f32) -> [f32; 3] {
        let y = self.luma(raw);
        let cb = (u - self.uv_offset) * self.uv_scale;
        let cr = (v - self.uv_offset) * self.uv_scale;
        [
            y + self.red_from_v * cr,
            y + self.green_from_v * cr + self.green_from_u * cb,
            y + self.blue_from_u * cb,
        ]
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
    let width = usize_from_u32(frame.width);
    let height = usize_from_u32(frame.height);
    if width == 0 || height == 0 {
        return Err(DecodeError::InvalidDimensions {
            width: frame.width,
            height: frame.height,
        });
    }
    let high = frame.bit_depth > 8;
    let validate = |plane: &PlaneRef<'_>, high, label| {
        plane.validate(high, label)?;
        if plane.width < frame.width || plane.height < frame.height {
            return Err(yuv_err(format!("{label} plane smaller than frame")));
        }
        Ok(())
    };
    validate(&frame.y, high, "Y")?;
    if let Some(alpha) = &frame.alpha {
        validate(&alpha.plane, alpha.bit_depth > 8, "alpha")?;
    }
    let chroma = if frame.layout == YuvLayout::Monochrome {
        None
    } else {
        let (Some(u), Some(v)) = (&frame.u, &frame.v) else {
            return Err(yuv_err("color YUV frame is missing chroma"));
        };
        let sub_x = usize::from(frame.layout != YuvLayout::Yuv444);
        let sub_y = usize::from(frame.layout == YuvLayout::Yuv420);
        let right = origin
            .0
            .checked_add(width - 1)
            .ok_or(DecodeError::SizeOverflow)?;
        let bottom = origin
            .1
            .checked_add(height - 1)
            .ok_or(DecodeError::SizeOverflow)?;
        for (plane, label) in [(u, "U"), (v, "V")] {
            plane.validate(high, label)?;
            if right >> sub_x >= usize_from_u32(plane.width)
                || bottom >> sub_y >= usize_from_u32(plane.height)
            {
                return Err(yuv_err("chroma plane smaller than crop"));
            }
        }
        Some(Chroma {
            u,
            v,
            sub_x,
            sub_y,
            left: origin.0,
            top: origin.1,
        })
    };
    let channels = if chroma.is_some() { 3 } else { 1 } + usize::from(frame.alpha.is_some());
    let pixels = width.checked_mul(height).ok_or(DecodeError::SizeOverflow)?;
    let count = pixels
        .checked_mul(channels)
        .ok_or(DecodeError::SizeOverflow)?;
    let rows = Rows {
        frame,
        chroma,
        channels,
        coeffs: YuvCoeffs::new(frame.matrix, frame.bit_depth, frame.full_range),
    };
    if high || frame.alpha.as_ref().is_some_and(|a| a.bit_depth > 8) {
        let mut samples = allocate_vec::<u16>(count, false)?;
        rows.convert(&mut samples, float_to_u16);
        Ok(PixelData::U16 { samples, channels })
    } else {
        let mut samples = allocate_vec::<u8>(count, false)?;
        rows.convert(&mut samples, float_to_u8);
        Ok(PixelData::U8 { samples, channels })
    }
}

struct Chroma<'a> {
    u: &'a PlaneRef<'a>,
    v: &'a PlaneRef<'a>,
    sub_x: usize,
    sub_y: usize,
    left: usize,
    top: usize,
}

struct Rows<'a> {
    frame: &'a YuvFrame<'a>,
    chroma: Option<Chroma<'a>>,
    channels: usize,
    coeffs: YuvCoeffs,
}

impl Rows<'_> {
    fn convert<T: Copy + Default + Send>(&self, out: &mut [T], quantize: impl Fn(f32) -> T + Sync) {
        let stride = usize_from_u32(self.frame.width) * self.channels;
        let convert = |(row, dst): (usize, &mut [T])| {
            if self.frame.bit_depth > 8 {
                self.color_row::<true, T>(row, dst, &quantize);
            } else {
                self.color_row::<false, T>(row, dst, &quantize);
            }
            if let Some(alpha) = &self.frame.alpha {
                if alpha.bit_depth > 8 {
                    alpha.write_row::<true, T>(row, dst, self.channels, &quantize);
                } else {
                    alpha.write_row::<false, T>(row, dst, self.channels, &quantize);
                }
            }
        };
        if out.len() / self.channels >= CHUNK_PIXELS {
            out.par_chunks_mut(stride).enumerate().for_each(convert);
        } else {
            out.chunks_mut(stride).enumerate().for_each(convert);
        }
    }

    fn color_row<const HIGH: bool, T: Copy + Default>(
        &self,
        row: usize,
        dst: &mut [T],
        quantize: &impl Fn(f32) -> T,
    ) {
        let Some(chroma) = &self.chroma else {
            let pixels = dst.chunks_exact_mut(self.channels);
            for (pixel, raw) in pixels.zip(self.frame.y.samples::<HIGH>(row)) {
                pixel[0] = quantize(self.coeffs.luma(raw));
            }
            return;
        };
        match self.frame.matrix {
            YuvMatrix::Identity => {
                self.rgb_row::<HIGH, T>(chroma, row, dst, YuvCoeffs::identity, quantize);
            }
            YuvMatrix::YCgCo => {
                self.rgb_row::<HIGH, T>(chroma, row, dst, YuvCoeffs::ycgco, quantize);
            }
            _ => self.rgb_row::<HIGH, T>(chroma, row, dst, YuvCoeffs::ycbcr, quantize),
        }
    }

    /// Works on whole arrays, one step per loop, so that the compiler can use
    /// SIMD. Each pixel gets the same operations as on its own.
    fn rgb_row<const HIGH: bool, T: Copy + Default>(
        &self,
        chroma: &Chroma<'_>,
        row: usize,
        dst: &mut [T],
        matrix: impl Fn(&YuvCoeffs, f32, f32, f32) -> [f32; 3],
        quantize: &impl Fn(f32) -> T,
    ) {
        let chroma_row = (chroma.top + row) >> chroma.sub_y;
        // An odd crop starts on the second luma sample of the first pair.
        let phase = chroma.left & chroma.sub_x;
        let mut luma = [0.0; BATCH_PIXELS];
        let mut uv = [[0.0; BATCH_PIXELS]; 2];
        let mut pairs = [0.0; BATCH_PIXELS / 2 + 1];
        let mut rgb = [[T::default(); BATCH_PIXELS]; 3];
        for (batch, pixels) in dst.chunks_mut(BATCH_PIXELS * self.channels).enumerate() {
            let first = batch * BATCH_PIXELS;
            let count = pixels.len() / self.channels;
            self.frame.y.read::<HIGH>(row, first, &mut luma[..count]);
            let left = (chroma.left + first) >> chroma.sub_x;
            for (plane, out) in [chroma.u, chroma.v].into_iter().zip(&mut uv) {
                if chroma.sub_x == 0 {
                    plane.read::<HIGH>(chroma_row, left, &mut out[..count]);
                } else {
                    let pairs = &mut pairs[..(phase + count).div_ceil(2)];
                    plane.read::<HIGH>(chroma_row, left, pairs);
                    let (single, doubled) = out[..count].split_at_mut(phase);
                    single.fill(pairs[0]);
                    for (out, &sample) in doubled.chunks_mut(2).zip(&pairs[phase..]) {
                        out.fill(sample);
                    }
                }
            }

            // Converting the unused end of the last batch too keeps the length constant.
            let [u, v] = &uv;
            let [red, green, blue] = &mut rgb;
            for x in 0..BATCH_PIXELS {
                let color = matrix(&self.coeffs, luma[x], u[x], v[x]);
                red[x] = quantize(color[0]);
                green[x] = quantize(color[1]);
                blue[x] = quantize(color[2]);
            }
            for (x, pixel) in pixels.chunks_exact_mut(self.channels).enumerate() {
                pixel[0] = red[x];
                pixel[1] = green[x];
                pixel[2] = blue[x];
            }
        }
    }
}

impl AlphaPlane<'_> {
    fn write_row<const HIGH: bool, T>(
        &self,
        row: usize,
        dst: &mut [T],
        channels: usize,
        quantize: &impl Fn(f32) -> T,
    ) {
        // Preserve division (rather than multiplying by a reciprocal) at rounding boundaries.
        let (offset, range) = if self.full_range {
            (0.0, f32::from(bit_depth_max_u16(self.bit_depth)))
        } else {
            let shift = f32::from(1_u16 << self.bit_depth.saturating_sub(8).min(8));
            (16.0 * shift, 219.0 * shift)
        };
        for (pixel, raw) in dst
            .chunks_exact_mut(channels)
            .zip(self.plane.samples::<HIGH>(row))
        {
            pixel[channels - 1] = quantize((raw - offset) / range);
        }
    }
}

/// `value.round()` for 0 to 65,535, without the function call that `round` is
/// on CPUs without SSE4.1.
///
/// INVARIANT: same results as `round`, which `value + 0.5` does not give
/// (`round_code_matches_round`). The fraction is exact, so the comparison is too.
#[inline]
#[expect(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn round_code(value: f32) -> i32 {
    let whole = value as i32;
    whole + i32::from(value - whole as f32 >= 0.5)
}

#[inline]
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn float_to_u8(value: f32) -> u8 {
    round_code(value.clamp(0.0, 1.0) * 255.0) as u8
}

#[inline]
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub(super) fn float_to_u16(value: f32) -> u16 {
    round_code(value.clamp(0.0, 1.0) * 65_535.0) as u16
}

#[cfg(test)]
mod tests {
    use super::{
        AlphaPlane, PixelData, PlaneRef, YuvCoeffs, YuvFrame, YuvLayout, YuvMatrix,
        bit_depth_max_u16, float_to_u8, float_to_u16, round_code, yuv_region,
    };

    fn samples(data: PixelData) -> Vec<u16> {
        match data {
            PixelData::U8 { samples, .. } => samples.into_iter().map(u16::from).collect(),
            PixelData::U16 { samples, .. } => samples,
            _ => panic!("expected interleaved integer output"),
        }
    }

    #[test]
    fn round_code_matches_round() {
        #[expect(clippy::cast_possible_truncation)] // Codes fit i32.
        let same = |value: f32| round_code(value) == value.round() as i32;
        // The results can only differ next to whole and half codes.
        for code in 0..=u16::MAX {
            for value in [f32::from(code), f32::from(code) + 0.5] {
                assert!(same(value) && same(value.next_down().max(0.0)) && same(value.next_up()));
            }
        }
        for bits in (0..65_535.0_f32.to_bits()).step_by(9_973) {
            assert!(same(f32::from_bits(bits)), "{:e}", f32::from_bits(bits));
        }
    }

    #[test]
    fn odd_crops_match_scalar_sampling_with_padded_rows() {
        for depth in [8, 10, 12] {
            for full in [false, true] {
                for layout in [
                    YuvLayout::Monochrome,
                    YuvLayout::Yuv420,
                    YuvLayout::Yuv422,
                    YuvLayout::Yuv444,
                ] {
                    for matrix in [YuvMatrix::Identity, YuvMatrix::YCgCo, YuvMatrix::Bt2020Ncl] {
                        for alpha in [false, true] {
                            // One short batch, and two whole ones with a short third.
                            for width in [7, 519] {
                                check_crop(width, depth, full, layout, matrix, alpha);
                            }
                        }
                    }
                }
            }
        }
    }

    fn check_crop(
        width: u16,
        depth: u8,
        full: bool,
        layout: YuvLayout,
        matrix: YuvMatrix,
        alpha: bool,
    ) {
        let stride = width + 4;
        let max = bit_depth_max_u16(depth);
        let mut bytes = Vec::new();
        let code = |i: u16| i.wrapping_mul(173) & max;
        for i in 0..stride * 8 {
            if depth > 8 {
                bytes.extend_from_slice(&code(i).to_ne_bytes());
            } else {
                bytes.push(u8::try_from(code(i)).expect("8-bit sample"));
            }
        }
        let bps = if depth > 8 { 2 } else { 1 };
        let plane = |offset: usize| PlaneRef {
            bytes: &bytes[offset * bps..],
            stride_bytes: usize::from(stride) * bps,
            width: u32::from(width) + 1,
            height: 6,
        };
        let frame = YuvFrame {
            width: u32::from(width),
            height: 5,
            bit_depth: depth,
            layout,
            matrix,
            full_range: full,
            y: plane(0),
            u: Some(plane(1)),
            v: Some(plane(2)),
            alpha: alpha.then(|| AlphaPlane {
                plane: plane(3),
                bit_depth: depth,
                full_range: full,
            }),
        };
        let coeffs = YuvCoeffs::new(matrix, depth, full);
        let quantize = |value| {
            if depth == 8 {
                u16::from(float_to_u8(value))
            } else {
                float_to_u16(value)
            }
        };
        let mut expected = Vec::new();
        for row in 0..5 {
            for x in 0..width {
                let index = row * stride + x;
                let luma = f32::from(code(index));
                if layout == YuvLayout::Monochrome {
                    expected.push(quantize(coeffs.luma(luma)));
                } else {
                    let cx = if layout == YuvLayout::Yuv444 {
                        x + 1
                    } else {
                        x.div_ceil(2)
                    };
                    let cy = if layout == YuvLayout::Yuv420 {
                        row.div_ceil(2)
                    } else {
                        row + 1
                    };
                    let u = f32::from(code(cy * stride + cx + 1));
                    let v = f32::from(code(cy * stride + cx + 2));
                    let rgb = match matrix {
                        YuvMatrix::Identity => coeffs.identity(luma, u, v),
                        YuvMatrix::YCgCo => coeffs.ycgco(luma, u, v),
                        _ => coeffs.ycbcr(luma, u, v),
                    };
                    expected.extend(rgb.map(quantize));
                }
                if alpha {
                    let raw = f32::from(code(index + 3));
                    let shift = f32::from(1_u16 << (depth - 8));
                    let value = if full {
                        raw / f32::from(max)
                    } else {
                        (raw - 16.0 * shift) / (219.0 * shift)
                    };
                    expected.push(quantize(value));
                }
            }
        }
        let actual = yuv_region(&frame, (1, 1)).expect("valid crop");
        assert_eq!(
            samples(actual),
            expected,
            "{width} {layout:?} {matrix:?} {depth} {full} {alpha}"
        );
    }
}
