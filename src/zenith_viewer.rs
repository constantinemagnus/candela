//! Platform-agnostic viewer hooks for Zenith (`wasm32-wasip3`) and native hosts.
//!
//! A decode worker calls [`decode_bytes_to_stream`], which streams one image's
//! pixel rows and ends the stream with a [`DecodedMeta`] footer. The UI side
//! uploads those rows into an [`ImageRenderer`], which draws the image with the
//! desktop viewer's tone mapping, gamut mapping, exposure, background and
//! pan/zoom.
//!
//! The rows are canonical premultiplied linear BT.2020 RGBA16F, or, for images
//! the GPU can finalize ([`StreamPixelFormat`]), the decoded source pixels,
//! which the renderer orients and converts on upload. The stream layout is:
//!
//! ```text
//! rows: DecodedMeta::pixel_bytes() bytes (stream_dimensions x bytes_per_pixel)
//! meta: footer_len bytes (DecodedMeta::encode_footer)
//! trailer: footer_len: u32 LE, PAYLOAD_FOOTER_MAGIC
//! ```

#![cfg_attr(not(test), warn(clippy::unwrap_used))]

use std::sync::Arc;

use crate::color::{HDR_REFERENCE_WHITE_NITS, PQ_PEAK_NITS, pq_oetf};
use crate::decode::{
    CANONICAL_BYTES_PER_PIXEL, DecodeLimits, DecodedImage, GainMapStatus, HISTOGRAM_BINS,
    Histogram, Rendition, SourceColorEncoding,
};
use crate::units::usize_from_u32;

/// Last four bytes of every decoded stream.
pub const PAYLOAD_FOOTER_MAGIC: [u8; 4] = *b"CNDL";
/// Exposure range in stops either side of zero, like the desktop viewer's.
pub const MAX_EXPOSURE_STOPS: f32 = 6.0;

/// Version of the [`DecodedMeta`] footer layout. Version 2 adds the
/// [`StreamPixelFormat`].
const FOOTER_VERSION: u8 = 2;
/// Trailer after the footer: its length and the magic.
const TRAILER_BYTES: usize = 8;
/// Bound on one footer string, which only describes the image.
const MAX_FOOTER_STRING_BYTES: usize = 4_096;
/// Bound on a whole footer, checked before it is buffered.
const MAX_FOOTER_BYTES: u32 = 64 * 1_024;
/// Target size of one streamed pixel chunk. Rows longer than this are sent
/// one at a time.
pub(crate) const STREAM_CHUNK_BYTES: usize = 64 * 1_024;

const MIN_SCALE: f64 = 1.0 / 64.0;
const MAX_SCALE: f64 = 64.0;
const MAX_ZOOM_FROM_FIT: f64 = 16.0;

/// The backdrop composited under transparent pixels.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Background {
    #[default]
    Black,
    MiddleGray,
    White,
    Checkerboard,
}

impl Background {
    /// The shader's code, matching `BACKGROUND_*` in `viewer.wgsl` and
    /// `presentation.wgsl`.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        match self {
            Self::Black => 0,
            Self::Checkerboard => 1,
            Self::White => 2,
            Self::MiddleGray => 3,
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Black => "Black",
            Self::MiddleGray => "Middle gray",
            Self::White => "White",
            Self::Checkerboard => "Checkerboard",
        }
    }

    /// The next background in the desktop viewer's cycle order.
    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Black => Self::MiddleGray,
            Self::MiddleGray => Self::White,
            Self::White => Self::Checkerboard,
            Self::Checkerboard => Self::Black,
        }
    }
}

/// What a renderer needs to know about a streamed image.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedMeta {
    /// Size the view lays out, in image pixels. For SVGs, the canvas.
    pub logical_width: u32,
    pub logical_height: u32,
    /// Size of the streamed pixels, at most the worker's texture limit.
    pub upload_width: u32,
    pub upload_height: u32,
    /// Presentation peak relative to HDR reference white, in nits.
    pub source_peak_nits: f32,
    pub hdr_source: bool,
    pub is_svg: bool,
    pub color_summary: String,
    pub dynamic_range_label: String,
    pub histogram: Histogram,
    /// Layout of the streamed pixel rows.
    pub pixel_format: StreamPixelFormat,
}

/// Transfer function of a raw stream, as `decoders::pipeline` evaluates it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GpuTransfer {
    Linear,
    Srgb,
    Bt709,
    Gamma(f32),
}

impl GpuTransfer {
    /// The shader's code, matching `TRANSFER_*` in `finalize.wgsl`.
    const fn code(self) -> u32 {
        match self {
            Self::Linear => 0,
            Self::Srgb => 1,
            Self::Bt709 => 2,
            Self::Gamma(_) => 3,
        }
    }

    const fn gamma(self) -> f32 {
        match self {
            Self::Gamma(gamma) => gamma,
            Self::Linear | Self::Srgb | Self::Bt709 => 0.0,
        }
    }
}

/// How the renderer turns a raw stream into the canonical premultiplied linear
/// BT.2020 RGBA16F texture: the decoder pipeline's direct color conversion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuFinalizeParams {
    /// Size of the streamed, unoriented source pixels.
    pub src_width: u32,
    pub src_height: u32,
    /// EXIF orientation, `1..=8`, from the source to `upload_*`.
    pub orientation: u8,
    pub transfer: GpuTransfer,
    /// Linear source RGB to linear BT.2020/D65; identity when already BT.2020.
    pub matrix: [[f32; 3]; 3],
    /// Linear BT.2020 multiplier, so `1.0` is HDR reference white.
    pub linear_scale: f32,
    /// Whether the source color is already premultiplied by its alpha.
    pub premultiplied_source: bool,
    /// Whether linear color clamps to the finite f16 range.
    pub sanitize_non_finite: bool,
}

impl GpuFinalizeParams {
    /// Size of the canonical texture, after orientation.
    #[must_use]
    pub const fn oriented_dimensions(&self) -> (u32, u32) {
        if self.orientation >= 5 {
            (self.src_height, self.src_width)
        } else {
            (self.src_width, self.src_height)
        }
    }

    /// Whether the color matrix is not the identity.
    fn has_matrix(&self) -> bool {
        self.matrix != [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    }

    fn validate(&self, upload_width: u32, upload_height: u32) -> Result<(), String> {
        if self.src_width == 0 || self.src_height == 0 {
            return Err("the raw stream has an empty source dimension".to_owned());
        }
        if !(1..=8).contains(&self.orientation) {
            return Err(format!(
                "the raw stream orientation {} is outside 1..=8",
                self.orientation
            ));
        }
        if self.oriented_dimensions() != (upload_width, upload_height) {
            return Err(format!(
                "the {}x{} raw source does not orient to the {upload_width}x{upload_height} upload",
                self.src_width, self.src_height
            ));
        }
        let finite = self
            .matrix
            .as_flattened()
            .iter()
            .all(|value| value.is_finite())
            && self.linear_scale.is_finite()
            && self.transfer.gamma().is_finite();
        if !finite {
            return Err("the raw stream color parameters are not finite".to_owned());
        }
        Ok(())
    }
}

/// Layout of the streamed pixel rows.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum StreamPixelFormat {
    /// Premultiplied linear BT.2020 RGBA16F at the upload size, 8 bytes per
    /// pixel, ready for the image texture.
    #[default]
    CanonicalRgba16F,
    /// Unoriented 8-bit straight-alpha source RGBA (`Rgba8Unorm`), 4 bytes per
    /// pixel, finalized on the GPU.
    RawRgba8(GpuFinalizeParams),
    /// Unoriented linear source-primaries RGBA16F (`Rgba16Float`) with finite,
    /// sanitized samples, 8 bytes per pixel, finalized on the GPU.
    RawLinearRgba16F(GpuFinalizeParams),
}

impl StreamPixelFormat {
    /// The finalize parameters of a raw stream.
    #[must_use]
    pub const fn finalize_params(&self) -> Option<&GpuFinalizeParams> {
        match self {
            Self::CanonicalRgba16F => None,
            Self::RawRgba8(params) | Self::RawLinearRgba16F(params) => Some(params),
        }
    }

    const fn code(&self) -> u8 {
        match self {
            Self::CanonicalRgba16F => 0,
            Self::RawRgba8(_) => 1,
            Self::RawLinearRgba16F(_) => 2,
        }
    }
}

impl DecodedMeta {
    /// Bytes of one streamed pixel.
    #[must_use]
    pub const fn bytes_per_pixel(&self) -> u32 {
        match self.pixel_format {
            StreamPixelFormat::RawRgba8(_) => 4,
            StreamPixelFormat::CanonicalRgba16F | StreamPixelFormat::RawLinearRgba16F(_) => 8,
        }
    }

    /// Size of the streamed pixels: the upload size, or the unoriented source
    /// size of a raw stream.
    #[must_use]
    pub const fn stream_dimensions(&self) -> (u32, u32) {
        match self.pixel_format.finalize_params() {
            Some(params) => (params.src_width, params.src_height),
            None => (self.upload_width, self.upload_height),
        }
    }

    /// Size of the streamed pixel rows.
    #[must_use]
    pub fn pixel_bytes(&self) -> u64 {
        let (width, height) = self.stream_dimensions();
        u64::from(width) * u64::from(height) * u64::from(self.bytes_per_pixel())
    }

    /// Size of one streamed pixel row.
    ///
    /// # Panics
    ///
    /// Panics if the row size overflows `u32`, which a validated footer or a
    /// texture-limited upload cannot produce.
    #[must_use]
    pub fn bytes_per_row(&self) -> u32 {
        self.checked_bytes_per_row()
            .expect("stream rows fit u32 bytes")
    }

    fn checked_bytes_per_row(&self) -> Option<u32> {
        self.stream_dimensions()
            .0
            .checked_mul(self.bytes_per_pixel())
    }

    /// Checks the sizes and raw stream parameters for consistency.
    fn validate_layout(&self) -> Result<(), String> {
        if [
            self.logical_width,
            self.logical_height,
            self.upload_width,
            self.upload_height,
        ]
        .contains(&0)
        {
            return Err("the image has an empty dimension".to_owned());
        }
        if let Some(params) = self.pixel_format.finalize_params() {
            params.validate(self.upload_width, self.upload_height)?;
        }
        if self.upload_width.checked_mul(8).is_none() || self.checked_bytes_per_row().is_none() {
            return Err("the image row size overflows".to_owned());
        }
        Ok(())
    }

    /// Serializes the meta, followed by the trailer that
    /// [`Self::parse_trailer`] reads.
    ///
    /// # Panics
    ///
    /// Panics only if the encoded size overflows `u32`, which the bounded
    /// strings and histogram cannot reach.
    #[must_use]
    pub fn encode_footer(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(
            64 + self.color_summary.len()
                + self.dynamic_range_label.len()
                + HISTOGRAM_BINS * size_of::<u64>(),
        );
        bytes.push(FOOTER_VERSION);
        for value in [
            self.logical_width,
            self.logical_height,
            self.upload_width,
            self.upload_height,
        ] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes.extend_from_slice(&self.source_peak_nits.to_le_bytes());
        bytes.push(u8::from(self.hdr_source) | (u8::from(self.is_svg) << 1));
        for text in [&self.color_summary, &self.dynamic_range_label] {
            let text = truncate_utf8(text, MAX_FOOTER_STRING_BYTES);
            let len = u32::try_from(text.len()).expect("bounded footer string");
            bytes.extend_from_slice(&len.to_le_bytes());
            bytes.extend_from_slice(text.as_bytes());
        }
        for count in self.histogram {
            bytes.extend_from_slice(&count.to_le_bytes());
        }
        bytes.push(self.pixel_format.code());
        if let Some(params) = self.pixel_format.finalize_params() {
            bytes.extend_from_slice(&params.src_width.to_le_bytes());
            bytes.extend_from_slice(&params.src_height.to_le_bytes());
            bytes.push(params.orientation);
            bytes.push(u8::try_from(params.transfer.code()).expect("transfer codes fit u8"));
            for value in [params.transfer.gamma(), params.linear_scale]
                .into_iter()
                .chain(params.matrix.into_iter().flatten())
            {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            bytes.push(
                u8::from(params.premultiplied_source) | (u8::from(params.sanitize_non_finite) << 1),
            );
        }
        let footer_len = u32::try_from(bytes.len()).expect("bounded footer");
        bytes.extend_from_slice(&footer_len.to_le_bytes());
        bytes.extend_from_slice(&PAYLOAD_FOOTER_MAGIC);
        bytes
    }

    /// Reads the last eight bytes of a stream and returns the length of the
    /// footer before them.
    ///
    /// # Errors
    ///
    /// Returns an error when the magic is missing or the length is implausible.
    pub fn parse_trailer(trailer: &[u8; 8]) -> Result<u32, String> {
        let (len, magic) = trailer.split_at(4);
        if magic != PAYLOAD_FOOTER_MAGIC {
            return Err("decoded stream does not end with the CNDL footer magic".to_owned());
        }
        let footer_len = u32::from_le_bytes([len[0], len[1], len[2], len[3]]);
        if footer_len == 0 || footer_len > MAX_FOOTER_BYTES {
            return Err(format!(
                "decoded stream footer length {footer_len} is outside 1..={MAX_FOOTER_BYTES}"
            ));
        }
        Ok(footer_len)
    }

    /// Parses a footer: either the `footer_len` bytes before the trailer, or
    /// the whole output of [`Self::encode_footer`] including the trailer.
    ///
    /// # Errors
    ///
    /// Returns an error for a truncated, oversized or inconsistent footer.
    pub fn decode_footer(bytes: &[u8]) -> Result<Self, String> {
        let body = strip_trailer(bytes)?;
        let mut reader = FooterReader { bytes: body };
        let version = reader.u8()?;
        if version != FOOTER_VERSION {
            return Err(format!(
                "unsupported decoded stream footer version {version}"
            ));
        }
        let logical_width = reader.u32()?;
        let logical_height = reader.u32()?;
        let upload_width = reader.u32()?;
        let upload_height = reader.u32()?;
        let source_peak_nits = f32::from_bits(reader.u32()?);
        let flags = reader.u8()?;
        if flags & !0b11 != 0 {
            return Err(format!("unknown decoded stream footer flags {flags:#04x}"));
        }
        let color_summary = reader.string()?;
        let dynamic_range_label = reader.string()?;
        let mut histogram = [0; HISTOGRAM_BINS];
        for count in &mut histogram {
            *count = reader.u64()?;
        }
        let pixel_format = reader.pixel_format()?;
        if !reader.bytes.is_empty() {
            return Err("decoded stream footer has trailing bytes".to_owned());
        }
        if !source_peak_nits.is_finite() || source_peak_nits <= 0.0 {
            return Err("decoded stream footer has an invalid source peak".to_owned());
        }
        let meta = Self {
            logical_width,
            logical_height,
            upload_width,
            upload_height,
            source_peak_nits,
            hdr_source: flags & 1 != 0,
            is_svg: flags & 2 != 0,
            color_summary,
            dynamic_range_label,
            histogram,
            pixel_format,
        };
        meta.validate_layout()
            .map_err(|reason| format!("decoded stream footer is invalid: {reason}"))?;
        Ok(meta)
    }
}

fn strip_trailer(bytes: &[u8]) -> Result<&[u8], String> {
    if let Some((body, trailer)) = bytes.split_last_chunk::<TRAILER_BYTES>()
        && trailer[4..] == PAYLOAD_FOOTER_MAGIC
        && u32::from_le_bytes([trailer[0], trailer[1], trailer[2], trailer[3]])
            .try_into()
            .is_ok_and(|len: usize| len == body.len())
    {
        return Ok(body);
    }
    if bytes.len() > MAX_FOOTER_BYTES as usize {
        return Err("decoded stream footer is too large".to_owned());
    }
    Ok(bytes)
}

fn truncate_utf8(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let mut end = max_bytes;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

struct FooterReader<'a> {
    bytes: &'a [u8],
}

impl FooterReader<'_> {
    fn take<const N: usize>(&mut self) -> Result<[u8; N], String> {
        let (head, rest) = self
            .bytes
            .split_first_chunk::<N>()
            .ok_or_else(|| "decoded stream footer is truncated".to_owned())?;
        self.bytes = rest;
        Ok(*head)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take::<1>()?[0])
    }

    fn u32(&mut self) -> Result<u32, String> {
        self.take().map(u32::from_le_bytes)
    }

    fn u64(&mut self) -> Result<u64, String> {
        self.take().map(u64::from_le_bytes)
    }

    fn f32(&mut self) -> Result<f32, String> {
        self.u32().map(f32::from_bits)
    }

    fn pixel_format(&mut self) -> Result<StreamPixelFormat, String> {
        let code = self.u8()?;
        match code {
            0 => return Ok(StreamPixelFormat::CanonicalRgba16F),
            1 | 2 => {}
            other => return Err(format!("unknown decoded stream pixel format {other}")),
        }
        let src_width = self.u32()?;
        let src_height = self.u32()?;
        let orientation = self.u8()?;
        let transfer_code = self.u8()?;
        let gamma = self.f32()?;
        let linear_scale = self.f32()?;
        let mut matrix = [[0.0; 3]; 3];
        for value in matrix.as_flattened_mut() {
            *value = self.f32()?;
        }
        let flags = self.u8()?;
        if flags & !0b11 != 0 {
            return Err(format!(
                "unknown decoded stream finalize flags {flags:#04x}"
            ));
        }
        let transfer = match transfer_code {
            0 => GpuTransfer::Linear,
            1 => GpuTransfer::Srgb,
            2 => GpuTransfer::Bt709,
            3 => GpuTransfer::Gamma(gamma),
            other => return Err(format!("unknown decoded stream transfer {other}")),
        };
        let params = GpuFinalizeParams {
            src_width,
            src_height,
            orientation,
            transfer,
            matrix,
            linear_scale,
            premultiplied_source: flags & 1 != 0,
            sanitize_non_finite: flags & 2 != 0,
        };
        Ok(if code == 1 {
            StreamPixelFormat::RawRgba8(params)
        } else {
            StreamPixelFormat::RawLinearRgba16F(params)
        })
    }

    fn string(&mut self) -> Result<String, String> {
        let len = usize_from_u32(self.u32()?);
        if len > MAX_FOOTER_STRING_BYTES || len > self.bytes.len() {
            return Err("decoded stream footer string is truncated or too long".to_owned());
        }
        let (text, rest) = self.bytes.split_at(len);
        self.bytes = rest;
        String::from_utf8(text.to_vec())
            .map_err(|_| "decoded stream footer string is not UTF-8".to_owned())
    }
}

/// Decodes `bytes` and streams the result to `write_chunk`: the pixel rows of
/// [`DecodedMeta::pixel_bytes`], then [`DecodedMeta::encode_footer`].
///
/// Pixels are tightly packed little-endian rows in chunks of about 64 KiB, in
/// the meta's [`StreamPixelFormat`]: unoriented raw RGBA8 for plain 8-bit SDR
/// images, unoriented raw linear RGBA16F for flat HALF `OpenEXR`, and
/// premultiplied linear BT.2020 RGBA16F otherwise. The renderer finalizes raw
/// streams on the GPU to the same canonical pixels. An image larger than
/// `max_texture_dim` in either axis streams its canonical coarse preview
/// instead, downscaled further if needed, while the meta keeps its logical
/// size.
///
/// # Errors
///
/// Returns an error when decoding fails, `is_cancelled` reports cancellation
/// before a chunk, or `write_chunk` fails. Chunks already written stay written.
pub fn decode_bytes_to_stream(
    bytes: &[u8],
    limits: DecodeLimits,
    rendition: Rendition,
    max_texture_dim: u32,
    is_cancelled: &mut dyn FnMut() -> bool,
    write_chunk: &mut dyn FnMut(&[u8]) -> Result<(), String>,
) -> Result<DecodedMeta, String> {
    if max_texture_dim == 0 {
        return Err("maximum texture dimension must be positive".to_owned());
    }
    if is_cancelled() {
        return Err(CANCELLED.to_owned());
    }
    let mut sink = ChunkSink {
        is_cancelled,
        write_chunk,
    };
    let output = WorkerOutput::decode(bytes, limits, rendition, max_texture_dim, &mut |chunk| {
        sink.write(chunk)
    })?;
    let decoded = match output {
        WorkerOutput::Streamed(stream) => {
            let meta = describe_raw(&stream);
            sink.write(&meta.encode_footer())?;
            return Ok(meta);
        }
        WorkerOutput::Canonical(decoded) => decoded,
    };
    let (width, height) = decoded.store.dimensions();
    let (upload_width, upload_height) = if width <= max_texture_dim && height <= max_texture_dim {
        stream_full_resolution(&decoded, &mut sink)?;
        (width, height)
    } else {
        stream_coarse_preview(&decoded, max_texture_dim, &mut sink)?
    };
    let meta = describe(&decoded, upload_width, upload_height);
    sink.write(&meta.encode_footer())?;
    Ok(meta)
}

const CANCELLED: &str = "decode cancelled";

/// What the worker decode produced; its constructor `WorkerOutput::decode`
/// lives beside the private decoders in `decode/decoders/mod.rs`.
pub(crate) enum WorkerOutput {
    /// Raw pixel rows were already written; the GPU finalizes them.
    Streamed(Box<RawStream>),
    /// A canonical image, with nothing written yet.
    Canonical(Arc<DecodedImage>),
}

/// A raw stream's description, measured by the decoder like `finalize` would.
pub(crate) struct RawStream {
    /// Oriented size: logical, upload and canonical texture size.
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) source_peak_nits: f32,
    pub(crate) hdr_source: bool,
    pub(crate) color_encoding: SourceColorEncoding,
    pub(crate) histogram: Histogram,
    pub(crate) pixel_format: StreamPixelFormat,
}

struct ChunkSink<'a> {
    is_cancelled: &'a mut dyn FnMut() -> bool,
    write_chunk: &'a mut dyn FnMut(&[u8]) -> Result<(), String>,
}

impl ChunkSink<'_> {
    fn write(&mut self, chunk: &[u8]) -> Result<(), String> {
        if (self.is_cancelled)() {
            return Err(CANCELLED.to_owned());
        }
        (self.write_chunk)(chunk)
    }
}

/// Buffers whole rows into chunks of about [`STREAM_CHUNK_BYTES`].
pub(crate) fn row_chunk_buffer(row_bytes: usize) -> Result<(Vec<u8>, usize), String> {
    let rows_per_chunk = (STREAM_CHUNK_BYTES / row_bytes.max(1)).max(1);
    let len = rows_per_chunk
        .checked_mul(row_bytes)
        .ok_or_else(|| "stream chunk size overflowed".to_owned())?;
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(len)
        .map_err(|error| format!("failed to reserve the stream chunk: {error}"))?;
    buffer.resize(len, 0);
    Ok((buffer, rows_per_chunk))
}

fn stream_full_resolution(decoded: &DecodedImage, sink: &mut ChunkSink<'_>) -> Result<(), String> {
    let store = &decoded.store;
    let (width, height) = store.dimensions();
    let row_bytes = usize_from_u32(width)
        .checked_mul(CANONICAL_BYTES_PER_PIXEL)
        .ok_or_else(|| "row size overflowed".to_owned())?;
    let (mut buffer, rows_per_chunk) = row_chunk_buffer(row_bytes)?;
    let mut row = 0;
    while row < height {
        let rows = (height - row).min(u32::try_from(rows_per_chunk).unwrap_or(u32::MAX));
        let chunk = &mut buffer[..usize_from_u32(rows) * row_bytes];
        for (offset, destination) in (0..rows).zip(chunk.chunks_exact_mut(row_bytes)) {
            store
                .read_rgba16f_row(row + offset, destination)
                .map_err(|error| error.to_string())?;
        }
        sink.write(chunk)?;
        row += rows;
    }
    Ok(())
}

/// Streams the straight-alpha `f32` coarse preview premultiplied, box
/// filtered by a whole factor when it still exceeds `max_texture_dim`.
fn stream_coarse_preview(
    decoded: &DecodedImage,
    max_texture_dim: u32,
    sink: &mut ChunkSink<'_>,
) -> Result<(u32, u32), String> {
    let store = &decoded.store;
    let (coarse_width, coarse_height) = store.coarse_dimensions();
    let pixels = store.coarse_pixels();
    let expected = usize_from_u32(coarse_width)
        .checked_mul(usize_from_u32(coarse_height))
        .and_then(|count| count.checked_mul(4));
    if coarse_width == 0 || coarse_height == 0 || expected != Some(pixels.len()) {
        return Err("decoded coarse preview is incomplete".to_owned());
    }
    let factor = coarse_width
        .max(coarse_height)
        .div_ceil(max_texture_dim)
        .max(1);
    let upload_width = coarse_width.div_ceil(factor);
    let upload_height = coarse_height.div_ceil(factor);
    let row_bytes = usize_from_u32(upload_width) * CANONICAL_BYTES_PER_PIXEL;
    let (mut buffer, rows_per_chunk) = row_chunk_buffer(row_bytes)?;
    let source_row_samples = usize_from_u32(coarse_width) * 4;
    let mut buffered_rows = 0;
    for y in 0..upload_height {
        let destination = &mut buffer[buffered_rows * row_bytes..][..row_bytes];
        let top = y * factor;
        let bottom = (top + factor).min(coarse_height);
        for (x, encoded) in
            (0..upload_width).zip(destination.as_chunks_mut::<CANONICAL_BYTES_PER_PIXEL>().0)
        {
            let left = x * factor;
            let right = (left + factor).min(coarse_width);
            let mut sum = [0.0_f32; 4];
            for source_y in top..bottom {
                let row = &pixels[usize_from_u32(source_y) * source_row_samples..];
                for source_x in left..right {
                    let rgba = &row[usize_from_u32(source_x) * 4..][..4];
                    let premultiplied = premultiply(rgba);
                    for (total, value) in sum.iter_mut().zip(premultiplied) {
                        *total += value;
                    }
                }
            }
            #[expect(clippy::cast_precision_loss)] // At most 2^32 small counts.
            let count = ((bottom - top) * (right - left)) as f32;
            let bytes = sum.map(|total| half::f16::from_f32(total / count).to_bits().to_le_bytes());
            *encoded = bytemuck::cast(bytes);
        }
        buffered_rows += 1;
        if buffered_rows == rows_per_chunk || y + 1 == upload_height {
            sink.write(&buffer[..buffered_rows * row_bytes])?;
            buffered_rows = 0;
        }
    }
    Ok((upload_width, upload_height))
}

/// Premultiplies one straight-alpha preview pixel, sanitizing like the
/// desktop viewer's coarse upload.
fn premultiply(rgba: &[f32]) -> [f32; 4] {
    let alpha = if rgba[3].is_finite() {
        rgba[3].clamp(0.0, 1.0)
    } else {
        0.0
    };
    let finite = |value: f32| if value.is_finite() { value } else { 0.0 };
    [
        finite(rgba[0]) * alpha,
        finite(rgba[1]) * alpha,
        finite(rgba[2]) * alpha,
        alpha,
    ]
}

#[expect(clippy::cast_possible_truncation)] // Peaks are at most 10,000 nits.
fn describe(decoded: &DecodedImage, upload_width: u32, upload_height: u32) -> DecodedMeta {
    let (color_summary, transfer) = source_encoding_details(&decoded.metadata.color_encoding);
    let gain_map_applied = matches!(decoded.gain_map, Some(GainMapStatus::Applied { .. }));
    DecodedMeta {
        logical_width: decoded.width,
        logical_height: decoded.height,
        upload_width,
        upload_height,
        source_peak_nits: decoded.source_peak.nits() as f32,
        hdr_source: decoded.hdr_source,
        is_svg: decoded.svg.is_some(),
        color_summary,
        dynamic_range_label: source_range_summary(decoded.hdr_source, &transfer, gain_map_applied),
        histogram: decoded.histogram,
        pixel_format: StreamPixelFormat::CanonicalRgba16F,
    }
}

/// [`describe`] for a raw stream, which never carries an SVG or an applied
/// gain map.
fn describe_raw(stream: &RawStream) -> DecodedMeta {
    let (color_summary, transfer) = source_encoding_details(&stream.color_encoding);
    DecodedMeta {
        logical_width: stream.width,
        logical_height: stream.height,
        upload_width: stream.width,
        upload_height: stream.height,
        source_peak_nits: stream.source_peak_nits,
        hdr_source: stream.hdr_source,
        is_svg: false,
        color_summary,
        dynamic_range_label: source_range_summary(stream.hdr_source, &transfer, false),
        histogram: stream.histogram,
        pixel_format: stream.pixel_format,
    }
}

/// The color space and transfer rows of the desktop sidebar (`app/info.rs`).
fn source_encoding_details(encoding: &SourceColorEncoding) -> (String, String) {
    match encoding {
        SourceColorEncoding::Enumerated {
            color_space,
            white_point,
            primaries,
            transfer_function,
        } => {
            let primaries = primaries
                .as_ref()
                .map_or_else(String::new, |primaries| format!(", {primaries} primaries"));
            (
                format!("{color_space}{primaries}, {white_point} white"),
                transfer_function.clone(),
            )
        }
        SourceColorEncoding::Icc {
            color_space,
            description,
            profile_bytes,
        } => {
            let name = description
                .as_ref()
                .map_or_else(String::new, |name| format!("{name}, "));
            (
                format!("{name}ICC profile ({color_space}, {profile_bytes} bytes)"),
                "ICC-defined".to_owned(),
            )
        }
    }
}

/// The range row of the desktop sidebar (`app/info.rs`).
fn source_range_summary(hdr: bool, transfer_function: &str, gain_map_applied: bool) -> String {
    let range = if hdr { "HDR" } else { "SDR" };
    let gain_map = if gain_map_applied { " + gain map" } else { "" };
    format!("{range} ({transfer_function} transfer{gain_map})")
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ViewMode {
    Fit,
    OneToOne,
    Manual,
}

/// Pan and zoom of one image in a viewport, in physical pixels. The same math
/// as the desktop viewer's `gpu::view::ViewTransform`, without `winit`.
#[derive(Clone, Copy, Debug)]
pub struct ViewState {
    image: (u32, u32),
    viewport: (u32, u32),
    center: (f64, f64),
    scale: f64,
    mode: ViewMode,
}

impl ViewState {
    #[must_use]
    pub fn fit(
        image_width: u32,
        image_height: u32,
        viewport_width: u32,
        viewport_height: u32,
    ) -> Self {
        let mut view = Self {
            image: (image_width, image_height),
            viewport: (viewport_width, viewport_height),
            center: (0.0, 0.0),
            scale: 1.0,
            mode: ViewMode::Fit,
        };
        view.refit();
        view
    }

    pub fn set_viewport(&mut self, viewport_width: u32, viewport_height: u32) {
        self.viewport = (viewport_width, viewport_height);
        if self.mode == ViewMode::Fit {
            self.refit();
        } else {
            self.clamp_center();
        }
    }

    pub fn set_fit(&mut self) {
        self.mode = ViewMode::Fit;
        self.refit();
    }

    pub fn set_one_to_one(&mut self) {
        self.mode = ViewMode::OneToOne;
        self.scale = 1.0;
        self.clamp_center();
    }

    /// Zooms by `factor` around a viewport point. Returns whether this zoom
    /// snapped to the fit stop.
    pub fn zoom_at(&mut self, cursor_x: f64, cursor_y: f64, factor: f64) -> bool {
        if !factor.is_finite() || factor <= 0.0 || !cursor_x.is_finite() || !cursor_y.is_finite() {
            return false;
        }
        let old_scale = self.scale;
        let fit_scale = self.fit_scale();
        let requested_scale = old_scale * factor;
        // Make fit an exact zoom stop instead of skipping across its arbitrary scale.
        if (old_scale > fit_scale && requested_scale <= fit_scale)
            || (old_scale < fit_scale && requested_scale >= fit_scale)
        {
            self.set_fit();
            return true;
        }
        // Anchor on the rendered center, which is snapped at 1:1, so the
        // image point shown under the cursor stays there.
        let (rendered_x, rendered_y) = self.center();
        let (half_width, half_height) = self.half_viewport();
        let image_x = rendered_x + (cursor_x - half_width) / old_scale;
        let image_y = rendered_y + (cursor_y - half_height) / old_scale;
        // Fit can exceed the usual limit for tiny images, so the first zoom-in
        // never makes a fitted image smaller.
        let maximum_scale = self.maximum_manual_scale().max(old_scale);
        // Keep fit reachable when a very large image needs a scale below the usual minimum.
        self.scale = requested_scale.clamp(MIN_SCALE.min(fit_scale), maximum_scale);
        self.center = (
            image_x - (cursor_x - half_width) / self.scale,
            image_y - (cursor_y - half_height) / self.scale,
        );
        self.mode = ViewMode::Manual;
        self.clamp_center();
        false
    }

    /// Moves the image by a viewport-pixel delta.
    pub fn pan_by(&mut self, delta_x: f64, delta_y: f64) {
        if !delta_x.is_finite() || !delta_y.is_finite() {
            return;
        }
        self.mode = ViewMode::Manual;
        self.center.0 -= delta_x / self.scale;
        self.center.1 -= delta_y / self.scale;
        self.clamp_center();
    }

    /// The image point at the viewport center. At scale 1.0 it is snapped so
    /// image pixel centers land on screen pixel centers, and bilinear
    /// sampling copies pixels exactly instead of averaging neighbors.
    #[must_use]
    pub fn center(&self) -> (f64, f64) {
        if self.scale.to_bits() != 1.0_f64.to_bits() {
            return self.center;
        }
        let snap = |center: f64, viewport: u32| {
            let half_viewport = f64::from(viewport) / 2.0;
            (center - half_viewport).round() + half_viewport
        };
        (
            snap(self.center.0, self.viewport.0),
            snap(self.center.1, self.viewport.1),
        )
    }

    /// Viewport pixels per image pixel.
    #[must_use]
    pub fn scale(&self) -> f64 {
        self.scale
    }

    #[must_use]
    pub fn is_fit(&self) -> bool {
        self.mode == ViewMode::Fit
    }

    #[must_use]
    pub fn is_one_to_one(&self) -> bool {
        self.mode == ViewMode::OneToOne
    }

    fn half_viewport(&self) -> (f64, f64) {
        (
            f64::from(self.viewport.0) / 2.0,
            f64::from(self.viewport.1) / 2.0,
        )
    }

    fn refit(&mut self) {
        self.scale = self.fit_scale();
        self.center = (f64::from(self.image.0) / 2.0, f64::from(self.image.1) / 2.0);
    }

    fn fit_scale(&self) -> f64 {
        let width_scale = f64::from(self.viewport.0.max(1)) / f64::from(self.image.0.max(1));
        let height_scale = f64::from(self.viewport.1.max(1)) / f64::from(self.image.1.max(1));
        width_scale.min(height_scale).max(f64::MIN_POSITIVE)
    }

    fn maximum_manual_scale(&self) -> f64 {
        MAX_SCALE.max(self.fit_scale() * MAX_ZOOM_FROM_FIT)
    }

    fn clamp_center(&mut self) {
        self.center.0 = clamp_axis(self.center.0, self.image.0, self.viewport.0, self.scale);
        self.center.1 = clamp_axis(self.center.1, self.image.1, self.viewport.1, self.scale);
    }
}

fn clamp_axis(center: f64, image: u32, viewport: u32, scale: f64) -> f64 {
    let image = f64::from(image);
    let visible = f64::from(viewport) / scale;
    if visible >= image {
        image / 2.0
    } else {
        center.clamp(visible / 2.0, image - visible / 2.0)
    }
}

/// The viewer pass's WGSL: the desktop color transform and dither, then the
/// viewer's own entry points.
pub(crate) const VIEWER_SHADER: &str = concat!(
    include_str!("gpu/shaders/color_transform.wgsl"),
    "\n",
    include_str!("gpu/shaders/dither.wgsl"),
    "\n",
    include_str!("zenith_viewer/viewer.wgsl"),
);
/// Coverage-aware linear-light mip generator for Zenith (handles odd dimensions
/// without dropping edge texels, leaving the frozen desktop shader untouched).
pub(crate) const MIPMAP_SHADER: &str = include_str!("zenith_viewer/mipmap_box.wgsl");
/// Orients and converts a raw stream into the canonical mip 0.
pub(crate) const FINALIZE_SHADER: &str = include_str!("zenith_viewer/finalize.wgsl");

/// Entries of each 8-bit code table in `finalize.wgsl`.
const FINALIZE_TABLE_ENTRIES: usize = 256;
/// Scalars and matrix rows before the tables in `finalize.wgsl`.
const FINALIZE_HEADER_WORDS: usize = 24;
const FINALIZE_UNIFORM_WORDS: usize = FINALIZE_HEADER_WORDS + 2 * FINALIZE_TABLE_ENTRIES;

/// The uniform block of `finalize.wgsl`.
struct FinalizeUniforms {
    params: GpuFinalizeParams,
    destination: (u32, u32),
    /// Whether the source is 8-bit, read through the exact code tables.
    code_tables: bool,
}

impl FinalizeUniforms {
    fn to_words(&self) -> Vec<u32> {
        let params = &self.params;
        let mut words = Vec::with_capacity(FINALIZE_UNIFORM_WORDS);
        words.extend([
            params.src_width,
            params.src_height,
            self.destination.0,
            self.destination.1,
            u32::from(params.orientation),
            params.transfer.code(),
            params.transfer.gamma().to_bits(),
            params.linear_scale.to_bits(),
            u32::from(params.premultiplied_source),
            u32::from(params.sanitize_non_finite),
            u32::from(params.has_matrix()),
            u32::from(self.code_tables),
        ]);
        for row in params.matrix {
            words.extend(row.map(f32::to_bits));
            words.push(0);
        }
        if self.code_tables {
            words.extend(params.transfer.linear_u8_table().map(f32::to_bits));
            words.extend((0..=u8::MAX).map(|code| (f32::from(code) / 255.0).to_bits()));
        } else {
            words.resize(FINALIZE_UNIFORM_WORDS, 0);
        }
        words
    }
}

fn finalize_uniform_bytes() -> u64 {
    (FINALIZE_UNIFORM_WORDS * size_of::<u32>()) as u64
}

/// Linear grey shown without an image, the desktop empty state's.
const EMPTY_STATE_GREY: f64 = 0.012;
const UNIFORM_WORDS: usize = 16;

/// The uniform block of `viewer.wgsl`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ViewerUniforms {
    viewport: (f32, f32),
    image: (f32, f32),
    center: (f32, f32),
    scale: f32,
    exposure_scale: f32,
    effective_source_peak_nits: f32,
    output_peak_nits: f32,
    background: u32,
    encode_srgb: bool,
}

impl ViewerUniforms {
    /// Mirrors `effective_source_peak_nits` of the desktop SDR output, whose
    /// white and peak are both HDR reference white.
    #[expect(clippy::cast_possible_truncation)] // View values are display-sized.
    fn new(
        meta: &DecodedMeta,
        view: &ViewState,
        viewport: (u32, u32),
        exposure_stops: f32,
        background: Background,
        format: wgpu::TextureFormat,
    ) -> Self {
        let exposure_scale = exposure_stops.exp2();
        let output_peak_nits = HDR_REFERENCE_WHITE_NITS;
        let source_peak = if meta.source_peak_nits.is_finite() {
            meta.source_peak_nits
        } else {
            HDR_REFERENCE_WHITE_NITS
        };
        let (center_x, center_y) = view.center();
        #[expect(clippy::cast_precision_loss)] // Dimensions are far below 2^24.
        let to_f32 = |value: u32| value as f32;
        Self {
            viewport: (to_f32(viewport.0), to_f32(viewport.1)),
            image: (to_f32(meta.logical_width), to_f32(meta.logical_height)),
            center: (center_x as f32, center_y as f32),
            scale: view.scale() as f32,
            exposure_scale,
            effective_source_peak_nits: output_peak_nits.max(source_peak * exposure_scale),
            output_peak_nits,
            background: background.as_u32(),
            encode_srgb: !format.is_srgb(),
        }
    }

    fn to_words(self) -> [u32; UNIFORM_WORDS] {
        [
            self.viewport.0.to_bits(),
            self.viewport.1.to_bits(),
            self.image.0.to_bits(),
            self.image.1.to_bits(),
            self.center.0.to_bits(),
            self.center.1.to_bits(),
            self.scale.to_bits(),
            self.exposure_scale.to_bits(),
            self.effective_source_peak_nits.to_bits(),
            self.output_peak_nits.to_bits(),
            pq_oetf(self.effective_source_peak_nits / PQ_PEAK_NITS).to_bits(),
            pq_oetf(self.output_peak_nits / PQ_PEAK_NITS).to_bits(),
            self.background,
            u32::from(self.encode_srgb),
            0,
            0,
        ]
    }
}

/// One canonical image texture with its full mip chain, ready to draw. Made by
/// [`ImageRenderer::prepare_image_with`] and drawn only by the renderer that
/// made it, whose uniforms and sampler its bind group uses.
pub struct GpuImage {
    meta: DecodedMeta,
    bind_group: wgpu::BindGroup,
    // Kept alive for the bind group's view (and inspected in GPU tests).
    #[cfg_attr(not(test), expect(dead_code))]
    texture: wgpu::Texture,
    vram_bytes: u64,
}

impl GpuImage {
    #[must_use]
    pub fn meta(&self) -> &DecodedMeta {
        &self.meta
    }

    /// Total GPU VRAM bytes occupied by this texture's full mip chain.
    #[must_use]
    pub fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }
}

struct InstalledImage {
    image: GpuImage,
    view: ViewState,
}

struct MipGenerator {
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

struct FinalizeGenerator {
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

/// Bytes of an `Rgba16Float` texture with `mip_level_count` levels.
fn mip_chain_bytes(width: u32, height: u32, mip_level_count: u32) -> u64 {
    (0..mip_level_count)
        .map(|level| {
            u64::from((width >> level).max(1))
                * u64::from((height >> level).max(1))
                * CANONICAL_BYTES_PER_PIXEL as u64
        })
        .sum()
}

/// Draws one decoded image with the desktop viewer's SDR presentation:
/// BT.2408 PQ Hermite tone mapping, BT.2446 `ICtCp` gamut mapping to BT.709,
/// exposure, background and pan/zoom.
///
/// It needs no optional wgpu features, so a WebGPU host's default device
/// suffices.
pub struct ImageRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    format: wgpu::TextureFormat,
    viewport: (u32, u32),
    exposure_stops: f32,
    background: Background,
    shader: wgpu::ShaderModule,
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    pipeline: Option<(wgpu::TextureFormat, wgpu::RenderPipeline)>,
    sampler: wgpu::Sampler,
    uniform_buffer: wgpu::Buffer,
    mip_generator: Option<MipGenerator>,
    finalize_generator: Option<FinalizeGenerator>,
    image: Option<InstalledImage>,
}

impl ImageRenderer {
    #[must_use]
    pub fn new(device: wgpu::Device, queue: wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zenith viewer shader"),
            source: wgpu::ShaderSource::Wgsl(VIEWER_SHADER.into()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zenith viewer bind group layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(uniform_bytes()),
                    },
                    count: None,
                },
                texture_entry(1),
                sampler_entry(2),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zenith viewer pipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("zenith viewer image sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("zenith viewer uniforms"),
            size: uniform_bytes(),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            device,
            queue,
            format,
            viewport: (1, 1),
            exposure_stops: 0.0,
            background: Background::default(),
            shader,
            bind_group_layout,
            pipeline_layout,
            pipeline: None,
            sampler,
            uniform_buffer,
            mip_generator: None,
            finalize_generator: None,
            image: None,
        }
    }

    /// Changes the target format, for example after the surface is
    /// reconfigured. The pipeline is rebuilt on the next pass.
    pub fn set_format(&mut self, format: wgpu::TextureFormat) {
        self.format = format;
    }

    pub fn set_viewport(&mut self, width: u32, height: u32) {
        self.viewport = (width.max(1), height.max(1));
        if let Some(image) = &mut self.image {
            image.view.set_viewport(self.viewport.0, self.viewport.1);
        }
    }

    /// Replaces the image: [`Self::prepare_image_with`], then
    /// [`Self::install_prepared`], dropping the previous image.
    ///
    /// `preserve_view` keeps the pan and zoom when the new image has the same
    /// logical size, such as the next frame or a re-rasterized SVG.
    ///
    /// Meta that [`Self::validate_meta`] rejects is ignored: `upload_mip0` is
    /// not called and the current image stays.
    ///
    /// # Errors
    ///
    /// Returns the error of `upload_mip0`, leaving the current image intact.
    pub fn install_image_with<E>(
        &mut self,
        meta: DecodedMeta,
        preserve_view: bool,
        upload_mip0: impl FnOnce(&wgpu::Queue, &wgpu::Texture, u32, u32, u32) -> Result<(), E>,
    ) -> Result<(), E> {
        if let Some(image) = self.prepare_image_with(meta, upload_mip0)? {
            self.install_prepared(image, preserve_view);
        }
        Ok(())
    }

    /// Uploads pixels (running GPU finalize when needed) and generates mips into
    /// a standalone `GpuImage` without replacing the currently displayed image.
    /// Returns `Ok(None)` if `validate_meta(&meta)` rejects the metadata.
    ///
    /// Allocates an `Rgba16Float` texture of `meta.upload_width` by
    /// `meta.upload_height` with a full mip chain. `upload_mip0(queue,
    /// texture, width, height, bytes_per_row)` fills the texture it is given
    /// with [`DecodedMeta::pixel_bytes`] of stream rows: level 0 itself for a
    /// canonical stream, or, for a raw stream, a transient source texture of
    /// [`DecodedMeta::stream_dimensions`] that the finalize pass orients and
    /// converts into level 0. Finalize and mip generation go to the GPU in one
    /// submission.
    ///
    /// # Errors
    ///
    /// Returns the error of `upload_mip0`.
    pub fn prepare_image_with<E>(
        &mut self,
        meta: DecodedMeta,
        upload_mip0: impl FnOnce(&wgpu::Queue, &wgpu::Texture, u32, u32, u32) -> Result<(), E>,
    ) -> Result<Option<GpuImage>, E> {
        if let Err(reason) = self.validate_meta(&meta) {
            tracing::warn!("ignoring an image the renderer cannot hold: {reason}");
            return Ok(None);
        }
        let (width, height) = (meta.upload_width, meta.upload_height);
        let mip_level_count = width.max(height).bit_width().max(1);
        let texture = self.create_image_texture(width, height, mip_level_count);
        let (stream_width, stream_height) = meta.stream_dimensions();
        let source = match meta.pixel_format {
            StreamPixelFormat::CanonicalRgba16F => {
                upload_mip0(&self.queue, &texture, width, height, meta.bytes_per_row())?;
                None
            }
            StreamPixelFormat::RawRgba8(params) | StreamPixelFormat::RawLinearRgba16F(params) => {
                let code_tables = matches!(meta.pixel_format, StreamPixelFormat::RawRgba8(_));
                let format = if code_tables {
                    wgpu::TextureFormat::Rgba8Unorm
                } else {
                    wgpu::TextureFormat::Rgba16Float
                };
                let source = self.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("zenith viewer raw source"),
                    size: wgpu::Extent3d {
                        width: stream_width,
                        height: stream_height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                });
                upload_mip0(
                    &self.queue,
                    &source,
                    stream_width,
                    stream_height,
                    meta.bytes_per_row(),
                )?;
                let uniforms = FinalizeUniforms {
                    params,
                    destination: (width, height),
                    code_tables,
                };
                Some((source, uniforms))
            }
        };
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("zenith viewer image encoder"),
            });
        if let Some((source, uniforms)) = &source {
            self.record_finalize(&mut encoder, source, uniforms, &texture);
        }
        if mip_level_count > 1 {
            self.record_mips(&mut encoder, &texture, mip_level_count);
        }
        self.queue.submit([encoder.finish()]);
        // The queue keeps the transient source alive until the GPU is done.
        drop(source);
        let texture_view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zenith viewer bind group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&texture_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        Ok(Some(GpuImage {
            meta,
            bind_group,
            texture,
            vram_bytes: mip_chain_bytes(width, height, mip_level_count),
        }))
    }

    /// Installs a prepared `GpuImage` as active, returning the previous active
    /// `GpuImage` if any so callers can retain it in a bounded GPU cache.
    ///
    /// `preserve_view` keeps the pan and zoom when the new image has the same
    /// logical size as the previous one. `image` must come from this renderer.
    pub fn install_prepared(&mut self, image: GpuImage, preserve_view: bool) -> Option<GpuImage> {
        let (logical_width, logical_height) = (image.meta.logical_width, image.meta.logical_height);
        let previous_view = self.image.as_ref().and_then(|installed| {
            (preserve_view
                && (
                    installed.image.meta.logical_width,
                    installed.image.meta.logical_height,
                ) == (logical_width, logical_height))
                .then_some(installed.view)
        });
        let mut view = previous_view.unwrap_or_else(|| {
            ViewState::fit(
                logical_width,
                logical_height,
                self.viewport.0,
                self.viewport.1,
            )
        });
        view.set_viewport(self.viewport.0, self.viewport.1);
        self.image
            .replace(InstalledImage { image, view })
            .map(|previous| previous.image)
    }

    /// Clears and returns the active `GpuImage`, if any.
    pub fn take_image(&mut self) -> Option<GpuImage> {
        self.image.take().map(|installed| installed.image)
    }

    /// Checks that `meta` describes textures this device can allocate: the
    /// upload size and, for a raw stream, its source size too.
    ///
    /// # Errors
    ///
    /// Returns why the image cannot be installed.
    pub fn validate_meta(&self, meta: &DecodedMeta) -> Result<(), String> {
        meta.validate_layout()?;
        let limit = self.device.limits().max_texture_dimension_2d;
        let (stream_width, stream_height) = meta.stream_dimensions();
        for (width, height) in [
            (meta.upload_width, meta.upload_height),
            (stream_width, stream_height),
        ] {
            if width > limit || height > limit {
                return Err(format!(
                    "{width}x{height} exceeds the {limit}-pixel texture limit"
                ));
            }
        }
        Ok(())
    }

    pub fn clear_image(&mut self) {
        self.image = None;
    }

    #[must_use]
    pub fn has_image(&self) -> bool {
        self.image.is_some()
    }

    #[must_use]
    pub fn image_meta(&self) -> Option<&DecodedMeta> {
        self.image.as_ref().map(|installed| &installed.image.meta)
    }

    #[must_use]
    pub fn view(&self) -> Option<&ViewState> {
        self.image.as_ref().map(|image| &image.view)
    }

    pub fn view_mut(&mut self) -> Option<&mut ViewState> {
        self.image.as_mut().map(|image| &mut image.view)
    }

    #[must_use]
    pub fn exposure_stops(&self) -> f32 {
        self.exposure_stops
    }

    /// Sets the exposure, clamped to [`MAX_EXPOSURE_STOPS`] either way. A
    /// non-finite value resets it.
    pub fn set_exposure(&mut self, stops: f32) {
        self.exposure_stops = if stops.is_finite() {
            stops.clamp(-MAX_EXPOSURE_STOPS, MAX_EXPOSURE_STOPS)
        } else {
            0.0
        };
    }

    pub fn adjust_exposure(&mut self, delta_stops: f32) {
        self.set_exposure(self.exposure_stops + delta_stops);
    }

    #[must_use]
    pub fn background(&self) -> Background {
        self.background
    }

    pub fn set_background(&mut self, bg: Background) {
        self.background = bg;
    }

    pub fn cycle_background(&mut self) {
        self.background = self.background.next();
    }

    /// Records the viewer pass into `target`, which it clears first. Without
    /// an image it shows the empty-state grey. A host draws its UI on top in
    /// a later pass.
    pub fn record_pass(&mut self, encoder: &mut wgpu::CommandEncoder, target: &wgpu::TextureView) {
        let clear = self.clear_color();
        let draw = if let Some(installed) = &self.image {
            let uniforms = ViewerUniforms::new(
                &installed.image.meta,
                &installed.view,
                self.viewport,
                self.exposure_stops,
                self.background,
                self.format,
            );
            self.queue.write_buffer(
                &self.uniform_buffer,
                0,
                bytemuck::cast_slice(&uniforms.to_words()),
            );
            true
        } else {
            false
        };
        if draw {
            self.ensure_pipeline();
        }
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("zenith viewer pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(clear),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        if let (Some(installed), Some((_, pipeline))) = (&self.image, &self.pipeline)
            && draw
        {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &installed.image.bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
    }

    fn clear_color(&self) -> wgpu::Color {
        // An sRGB attachment takes linear clear values and encodes them.
        let grey = if self.format.is_srgb() {
            EMPTY_STATE_GREY
        } else {
            crate::color::srgb_oetf(EMPTY_STATE_GREY)
        };
        wgpu::Color {
            r: grey,
            g: grey,
            b: grey,
            a: 1.0,
        }
    }

    fn ensure_pipeline(&mut self) {
        if self
            .pipeline
            .as_ref()
            .is_some_and(|(format, _)| *format == self.format)
        {
            return;
        }
        let pipeline = fullscreen_pipeline(
            &self.device,
            "zenith viewer pipeline",
            &self.pipeline_layout,
            &self.shader,
            self.format,
        );
        self.pipeline = Some((self.format, pipeline));
    }

    /// The canonical `Rgba16Float` image texture.
    fn create_image_texture(&self, width: u32, height: u32, mip_level_count: u32) -> wgpu::Texture {
        #[cfg(test)]
        let usage = wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::RENDER_ATTACHMENT;
        #[cfg(not(test))]
        let usage = wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::RENDER_ATTACHMENT;
        self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("zenith viewer image"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage,
            view_formats: &[],
        })
    }

    /// Records the finalize pass from a raw `source` into mip 0 of `texture`.
    fn record_finalize(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        source: &wgpu::Texture,
        uniforms: &FinalizeUniforms,
        texture: &wgpu::Texture,
    ) {
        let device = &self.device;
        let generator = self.finalize_generator.get_or_insert_with(|| {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("zenith viewer finalize shader"),
                source: wgpu::ShaderSource::Wgsl(FINALIZE_SHADER.into()),
            });
            let bind_group_layout =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("zenith viewer finalize bind group layout"),
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Uniform,
                                has_dynamic_offset: false,
                                min_binding_size: wgpu::BufferSize::new(finalize_uniform_bytes()),
                            },
                            count: None,
                        },
                        texture_entry(1),
                    ],
                });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("zenith viewer finalize pipeline layout"),
                bind_group_layouts: &[Some(&bind_group_layout)],
                immediate_size: 0,
            });
            let pipeline = fullscreen_pipeline(
                device,
                "zenith viewer finalize pipeline",
                &layout,
                &shader,
                wgpu::TextureFormat::Rgba16Float,
            );
            FinalizeGenerator {
                pipeline,
                bind_group_layout,
            }
        });
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("zenith viewer finalize uniforms"),
            size: finalize_uniform_bytes(),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(
            &uniform_buffer,
            0,
            bytemuck::cast_slice(&uniforms.to_words()),
        );
        let source_view = source.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zenith viewer finalize bind group"),
            layout: &generator.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
            ],
        });
        let destination = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("zenith viewer finalize target"),
            dimension: Some(wgpu::TextureViewDimension::D2),
            base_mip_level: 0,
            mip_level_count: Some(1),
            ..Default::default()
        });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("zenith viewer finalize pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &destination,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        pass.set_pipeline(&generator.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.draw(0..3, 0..1);
    }

    /// Records the passes that fill mip levels `1..mip_level_count` of
    /// `texture` from level 0.
    fn record_mips(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        texture: &wgpu::Texture,
        mip_level_count: u32,
    ) {
        let device = &self.device;
        let generator = self.mip_generator.get_or_insert_with(|| {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("zenith viewer mip shader"),
                source: wgpu::ShaderSource::Wgsl(MIPMAP_SHADER.into()),
            });
            let bind_group_layout =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("zenith viewer mip bind group layout"),
                    entries: &[texture_entry(0)],
                });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("zenith viewer mip pipeline layout"),
                bind_group_layouts: &[Some(&bind_group_layout)],
                immediate_size: 0,
            });
            let pipeline = fullscreen_pipeline(
                device,
                "zenith viewer mip pipeline",
                &layout,
                &shader,
                wgpu::TextureFormat::Rgba16Float,
            );
            MipGenerator {
                pipeline,
                bind_group_layout,
            }
        });
        let level_view = |level: u32| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("zenith viewer mip level"),
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_mip_level: level,
                mip_level_count: Some(1),
                ..Default::default()
            })
        };
        for destination_level in 1..mip_level_count {
            let source = level_view(destination_level - 1);
            let destination = level_view(destination_level);
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("zenith viewer mip bind group"),
                layout: &generator.bind_group_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source),
                }],
            });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("zenith viewer mip pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &destination,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&generator.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}

fn uniform_bytes() -> u64 {
    (UNIFORM_WORDS * size_of::<u32>()) as u64
}

const fn texture_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

const fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

fn fullscreen_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(format.into())],
        }),
        multiview_mask: None,
        cache: None,
    })
}

#[cfg(test)]
mod tests;
