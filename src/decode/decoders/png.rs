//! PNG decoder backend powered by `png` 0.18, supporting cICP/mDCv/cLLi HDR,
//! iCCP, sRGB, gAMA+cHRM, eXIf, iTXt XMP, 16-bit samples, and APNG first-frame
//! decoding.

use std::borrow::Cow;
use std::io::{self, BufRead, Cursor, Read, Seek, SeekFrom};

use flate2::{Crc, Decompress, FlushDecompress, Status};
use png::{BitDepth, ColorType, Decoder, Limits, Reader, Transformations};

use super::pipeline::{
    AlphaMode, ColorSpec, DecodeTarget, Orientation, PixelData, Primaries, RawImage, TransferSpec,
    allocate_vec, extract_exif_orientation, remaining_bytes, resolve_hdr_intensity_target,
    stored_channels, strip_exif_prefix, white_point_label,
};
use crate::color::{HDR_REFERENCE_WHITE_NITS, SourceIntensityTarget};
use crate::decode::{DecodeError, DecodeLimits, LinearUnit};
use crate::metadata::{MAX_METADATA_BYTES, XmpMetadata, parse_exif, parse_xmp_within};
use crate::units::{u64_from_usize, usize_from_u32};

pub(super) fn decode(
    bytes: &[u8],
    limits: DecodeLimits,
    target: DecodeTarget,
) -> Result<RawImage<'_>, DecodeError> {
    let mut reader = open_reader(Cursor::new(bytes), limits, limits.memory_ceiling_bytes)?;

    let PngHeaderMetadata {
        color,
        intensity_target,
        exif,
        orientation,
    } = extract_header_metadata(reader.info(), bytes, limits)?;

    let (header_w, header_h) = reader
        .info()
        .frame_control
        .map_or((reader.info().width, reader.info().height), |fc| {
            (fc.width, fc.height)
        });
    let (out_w, out_h) = orientation.oriented_dimensions(header_w, header_h);
    let frame_bytes = reader
        .output_buffer_size()
        .ok_or(DecodeError::SizeOverflow)?;
    // EXPAND turns tRNS into an alpha channel, which the output color type includes.
    let (color_type, bit_depth) = reader.output_color_type();
    let has_alpha = matches!(color_type, ColorType::GrayscaleAlpha | ColorType::Rgba);
    // `png` keeps up to six encoded rows in a buffer that grows to twice that, and
    // a copy of one. Interlaced images also need a decoded row of the full width.
    // Only extremely wide images have rows that matter.
    let row_bytes = u64_from_usize(reader.info().raw_row_length());
    let interlaced_row_bytes = if reader.info().interlaced {
        let row = reader.output_line_size(reader.info().width);
        u64_from_usize(row.ok_or(DecodeError::SizeOverflow)?)
    } else {
        0
    };
    let codec_bytes = row_bytes
        .saturating_mul(u64::from(header_h.min(6)) * 2 + 1)
        .saturating_add(interlaced_row_bytes);
    // `decode_pixel_buffer` copies 16-bit samples to change their byte order.
    let copied_bytes = if bit_depth == BitDepth::Sixteen {
        frame_bytes
    } else {
        0
    };
    // The profile stays until the pixels are converted.
    let decoded_bytes = u64_from_usize(frame_bytes)
        .checked_add(u64_from_usize(color.icc_bytes()))
        .ok_or(DecodeError::SizeOverflow)?;
    target.validate_memory(
        out_w,
        out_h,
        stored_channels(has_alpha),
        decoded_bytes,
        u64_from_usize(copied_bytes).max(codec_bytes),
        limits,
    )?;

    let mut buf = allocate_vec::<u8>(frame_bytes, false)?;
    // On APNG, `next_frame` decodes only the first frame.
    let output_info = reader
        .next_frame(&mut buf)
        .map_err(|error| map_png_error(error, limits))?;
    buf.truncate(output_info.buffer_size());

    // Its rows must not stay beside the metadata and the copy of 16-bit samples.
    drop(reader);
    let room = remaining_bytes(limits, [decoded_bytes]);
    let xmp = read_xmp(bytes, room);
    let exif = exif.map(|raw| parse_exif(strip_exif_prefix(raw), 0));

    let (channels, alpha) = match output_info.color_type {
        ColorType::Grayscale => (1, AlphaMode::Opaque),
        ColorType::GrayscaleAlpha => (2, AlphaMode::Straight),
        ColorType::Rgb => (3, AlphaMode::Opaque),
        ColorType::Rgba => (4, AlphaMode::Straight),
        ColorType::Indexed => {
            return Err(DecodeError::Decoder(Box::new(std::io::Error::other(
                "indexed PNG was not expanded",
            ))));
        }
    };

    let pixels = decode_pixel_buffer(buf, output_info.bit_depth, channels)?;

    let linear_unit = assumed_linear_unit(&color);

    Ok(RawImage {
        svg: None,
        width: output_info.width,
        height: output_info.height,
        pixels,
        alpha,
        is_cmyk: false,
        orientation,
        color,
        intensity_target,
        linear_unit,
        exif,
        xmp,
        sanitize_non_finite: false,
        clamp_to_nominal_range: true,
        gain_map: None,
    })
}

/// Reads the header. `budget_bytes` limits what the `png` crate allocates, and
/// errors report the limit in `limits`.
pub(super) fn open_reader<R: BufRead + Seek>(
    input: R,
    limits: DecodeLimits,
    budget_bytes: usize,
) -> Result<Reader<R>, DecodeError> {
    let mut decoder = Decoder::new_with_limits(
        input,
        Limits {
            bytes: budget_bytes,
        },
    );
    // Expand sub-8-bit grayscale, palettes, and tRNS while keeping 16-bit intact.
    decoder.set_transformations(Transformations::EXPAND);
    // `read_icc_profile` reads it instead.
    decoder.set_ignore_iccp_chunk(true);
    decoder
        .read_info()
        .map_err(|error| map_png_error(error, limits))
}

/// Most chunks [`may_be_animated`] looks at before it leaves the answer to the
/// decoder.
pub(super) const MAX_PROBED_CHUNKS: usize = 1_024;

/// Whether a PNG can be animated, which takes an `acTL` chunk before `IDAT`.
/// Reads only chunk headers, so a static file is not read whole to find out.
/// A broken or very long chunk list counts as animated, and the decoder
/// decides. Restores the position of `input`.
pub(super) fn may_be_animated(input: &mut (impl Read + Seek)) -> io::Result<bool> {
    let saved_position = input.stream_position()?;
    let mut animated = true;
    let mut offset = 8_u64; // The signature.
    for _ in 0..MAX_PROBED_CHUNKS {
        let mut header = [0_u8; 8];
        if input.seek(SeekFrom::Start(offset)).is_err() || input.read_exact(&mut header).is_err() {
            break;
        }
        let [l0, l1, l2, l3, chunk_type @ ..] = header;
        match &chunk_type {
            b"acTL" => break,
            b"IDAT" => {
                animated = false;
                break;
            }
            _ => {}
        }
        // The length does not count itself, the type and the checksum. The
        // chunk cap keeps the sum far below overflow.
        offset += u64::from(u32::from_be_bytes([l0, l1, l2, l3])) + 12;
    }
    input.seek(SeekFrom::Start(saved_position))?;
    Ok(animated)
}

/// PNG does not calibrate linear samples, so 1.0 is taken as reference white.
pub(super) fn assumed_linear_unit(color: &ColorSpec) -> Option<LinearUnit> {
    matches!(
        color,
        ColorSpec::Enumerated {
            transfer: TransferSpec::Linear,
            ..
        } | ColorSpec::XyzLinear { .. }
    )
    .then_some(LinearUnit {
        nits: HDR_REFERENCE_WHITE_NITS,
        assumed: true,
    })
}

fn decode_pixel_buffer(
    buf: Vec<u8>,
    bit_depth: BitDepth,
    channels: usize,
) -> Result<PixelData, DecodeError> {
    match bit_depth {
        BitDepth::Eight => Ok(PixelData::U8 {
            samples: buf,
            channels,
        }),
        BitDepth::Sixteen => {
            if !buf.len().is_multiple_of(2) {
                return Err(DecodeError::Decoder(Box::new(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "16-bit PNG frame has an odd byte count",
                ))));
            }
            let sample_count = buf.len() / 2;
            let mut samples = allocate_vec::<u16>(sample_count, false)?;
            for (dst, chunk) in samples.iter_mut().zip(buf.as_chunks::<2>().0) {
                *dst = u16::from_be_bytes(*chunk);
            }
            Ok(PixelData::U16 { samples, channels })
        }
        other => Err(DecodeError::Decoder(Box::new(std::io::Error::other(
            format!("unexpected expanded PNG bit depth {other:?}"),
        )))),
    }
}

pub(super) struct PngHeaderMetadata<'a> {
    pub(super) color: ColorSpec,
    pub(super) intensity_target: Option<SourceIntensityTarget>,
    /// Still in the file.
    exif: Option<&'a [u8]>,
    pub(super) orientation: Orientation,
}

/// Color channels of the decoded pixels, where a palette has become RGB.
const fn color_channels(color_type: ColorType) -> usize {
    match color_type {
        ColorType::Grayscale | ColorType::GrayscaleAlpha => 1,
        ColorType::Rgb | ColorType::Rgba | ColorType::Indexed => 3,
    }
}

/// Resolves PNG color encoding using strict PNG 3rd Edition precedence:
/// `cICP` > `iCCP` > `sRGB` > `gAMA` + `cHRM` > default sRGB. An `iCCP` profile for
/// other color channels does not count.
pub(super) fn extract_header_metadata<'a>(
    info: &png::Info<'_>,
    bytes: &'a [u8],
    limits: DecodeLimits,
) -> Result<PngHeaderMetadata<'a>, DecodeError> {
    let max_exif = limits.memory_ceiling_bytes.min(MAX_METADATA_BYTES);
    let exif = find_exif(info, bytes, max_exif);
    let orientation = exif.map_or_else(Default::default, extract_exif_orientation);

    let mut cicp_error = None;
    if let Some(cicp) = info.coding_independent_code_points {
        match ColorSpec::from_cicp(
            cicp.color_primaries,
            cicp.transfer_function,
            cicp.matrix_coefficients,
            cicp.is_video_full_range_image,
        ) {
            Ok(color) => {
                return Ok(PngHeaderMetadata {
                    color,
                    intensity_target: png_intensity_target(info, cicp.transfer_function),
                    exif,
                    orientation,
                });
            }
            // A usable `iCCP` profile overrides an unsupported `cICP` tuple.
            Err(error) => cicp_error = Some(error),
        }
    }

    if let Some(icc) = read_icc_profile(bytes, limits)? {
        let (color, hdr_transfer) = ColorSpec::from_icc(icc, false)?;
        if !color.is_mismatched_icc(color_channels(info.color_type)) {
            return Ok(PngHeaderMetadata {
                color,
                intensity_target: hdr_transfer
                    .and_then(|transfer| png_intensity_target(info, transfer)),
                exif,
                orientation,
            });
        }
    }

    if let Some(error) = cicp_error {
        return Err(error);
    }

    let color = if info.srgb.is_some() {
        ColorSpec::srgb()
    } else if info.gama_chunk.is_some() || info.chrm_chunk.is_some() {
        gama_chrm_color(info)
    } else {
        ColorSpec::srgb()
    };

    Ok(PngHeaderMetadata {
        color,
        intensity_target: None,
        exif,
        orientation,
    })
}

/// The profile of the `iCCP` chunk. A broken one does not count.
///
/// INVARIANT: `png` never sees it. It would keep a copy as long as its reader, whose
/// buffer takes up to three times the size of the profile while it grows, and leave
/// out a profile above its limit without an error, which changes the colors
/// (`images_count_every_copy_of_a_profile`, `animations_count_every_copy_of_a_profile`).
fn read_icc_profile(bytes: &[u8], limits: DecodeLimits) -> Result<Option<Vec<u8>>, DecodeError> {
    find_icc_stream(bytes).map_or(Ok(None), |compressed| {
        inflate_whole(compressed, limits.memory_ceiling_bytes)
    })
}

/// The zlib stream in the first `iCCP` chunk before the pixels that has a correct
/// checksum, as `png` chooses it.
fn find_icc_stream(bytes: &[u8]) -> Option<&[u8]> {
    const MAX_NAME_BYTES: usize = 80;
    let chunk = chunks(bytes)
        .take_while(|chunk| chunk.kind != b"IDAT")
        .find(|chunk| chunk.kind == b"iCCP" && chunk.is_intact())?;
    let (name, stream) = split_at_nul(chunk.data)?;
    if name.is_empty() || name.len() > MAX_NAME_BYTES {
        return None;
    }
    // 0 is the only compression method.
    stream.strip_prefix(&[0])
}

struct Chunk<'a> {
    kind: &'a [u8; 4],
    data: &'a [u8],
    /// The type and the data.
    checked: &'a [u8],
    checksum: u32,
}

impl Chunk<'_> {
    fn is_intact(&self) -> bool {
        crc(self.checked) == self.checksum
    }
}

fn crc(bytes: &[u8]) -> u32 {
    let mut crc = Crc::new();
    crc.update(bytes);
    crc.sum()
}

/// The chunks of a PNG up to `IEND`, or up to the first one that is cut short.
fn chunks(bytes: &[u8]) -> impl Iterator<Item = Chunk<'_>> {
    let mut rest = bytes.get(8..).unwrap_or_default(); // The signature.
    std::iter::from_fn(move || {
        let (length, after) = rest.split_first_chunk()?;
        let length = usize_from_u32(u32::from_be_bytes(*length));
        let (checked, after) = after.split_at_checked(length.checked_add(4)?)?;
        let (checksum, after) = after.split_first_chunk()?;
        let (kind, data) = checked.split_first_chunk()?;
        rest = after;
        Some(Chunk {
            kind,
            data,
            checked,
            checksum: u32::from_be_bytes(*checksum),
        })
    })
    .take_while(|chunk| chunk.kind != b"IEND")
}

/// What is before the first zero byte, and what is behind it.
fn split_at_nul(bytes: &[u8]) -> Option<(&[u8], &[u8])> {
    let mut parts = bytes.splitn(2, |&byte| byte == 0);
    Some((parts.next()?, parts.next()?))
}

/// Decompresses a zlib stream into a buffer of the exact size, or returns an error if
/// that is more than `limit`. `None` if the stream is broken.
fn inflate_whole(compressed: &[u8], limit: usize) -> Result<Option<Vec<u8>>, DecodeError> {
    let mut length = 0_usize;
    let is_whole = inflate(compressed, |output| {
        length = length.saturating_add(output.len());
        if length > limit {
            return Err(DecodeError::DecoderMemoryLimit { limit });
        }
        Ok(())
    })?;
    if !is_whole {
        return Ok(None);
    }
    let mut whole = Vec::new();
    whole
        .try_reserve_exact(length)
        .map_err(|source| DecodeError::ScratchAllocation {
            required: length,
            source,
        })?;
    inflate(compressed, |output| {
        whole.extend_from_slice(output);
        Ok(())
    })?;
    Ok(Some(whole))
}

/// Hands a decompressed zlib stream to `output` in small pieces. Returns whether the
/// stream is whole and correct.
fn inflate(
    mut input: &[u8],
    mut output: impl FnMut(&[u8]) -> Result<(), DecodeError>,
) -> Result<bool, DecodeError> {
    let mut decompress = Decompress::new(true);
    let mut buffer = [0; 4_096];
    loop {
        let (read, written) = (decompress.total_in(), decompress.total_out());
        let status = decompress.decompress(input, &mut buffer, FlushDecompress::None);
        let count = |after: u64, before: u64| {
            usize::try_from(after - before).expect("at most the length of a slice")
        };
        let read = count(decompress.total_in(), read);
        let written = count(decompress.total_out(), written);
        input = &input[read..];
        output(&buffer[..written])?;
        match status {
            Ok(Status::StreamEnd) => return Ok(true),
            Ok(_) if read > 0 || written > 0 => {}
            Ok(_) | Err(_) => return Ok(false),
        }
    }
}

fn gama_chrm_color(info: &png::Info<'_>) -> ColorSpec {
    let primaries = info.chrm_chunk.map_or(Primaries::BT709, |chrm| Primaries {
        white: [
            f64::from(chrm.white.0.into_value()),
            f64::from(chrm.white.1.into_value()),
        ],
        red: [
            f64::from(chrm.red.0.into_value()),
            f64::from(chrm.red.1.into_value()),
        ],
        green: [
            f64::from(chrm.green.0.into_value()),
            f64::from(chrm.green.1.into_value()),
        ],
        blue: [
            f64::from(chrm.blue.0.into_value()),
            f64::from(chrm.blue.1.into_value()),
        ],
    });
    let (transfer, transfer_label) = match info.gama_chunk {
        Some(gama) if gama.into_value() > 0.0 => {
            let display_gamma = 1.0 / gama.into_value();
            if (display_gamma - 1.0).abs() <= 1.0e-4 {
                (TransferSpec::Linear, "Linear".to_owned())
            } else {
                let formatted = format!("{display_gamma:.2}");
                let label = format!(
                    "Gamma {}",
                    formatted.trim_end_matches('0').trim_end_matches('.')
                );
                (TransferSpec::Gamma(display_gamma), label)
            }
        }
        _ => (TransferSpec::Srgb, "sRGB".to_owned()),
    };
    ColorSpec::Enumerated {
        primaries,
        transfer,
        primaries_label: primaries.label(),
        white_point_label: white_point_label(primaries.white),
        transfer_label,
        narrow_range: false,
    }
}

fn png_intensity_target(info: &png::Info<'_>, transfer: u8) -> Option<SourceIntensityTarget> {
    let mdcv_nits = info
        .mastering_display_color_volume
        .filter(|mdcv| mdcv.max_luminance > 0)
        .map(|mdcv| f64::from(mdcv.max_luminance) / 10_000.0);
    let clli_nits = info
        .content_light_level
        .filter(|clli| clli.max_content_light_level > 0)
        .map(|clli| f64::from(clli.max_content_light_level) / 10_000.0);
    resolve_hdr_intensity_target(transfer, mdcv_nits, clli_nits)
}

/// Most packets that [`read_xmp`] tries, compressed or not.
const MAX_XMP_PACKETS: usize = 8;

/// Reads the first XMP packet that is not broken. Takes up to `max_bytes`.
///
/// INVARIANT: a few kilobytes can hold text of any size, so it is decompressed only up to
/// a limit, and parsed only if what the parser takes fits beside it. A file can also have
/// many packets that fail only at their end, so only the first [`MAX_XMP_PACKETS`] of any
/// kind are tried. Without a readable one, or if one is too large, this is an error of the
/// metadata, and the image still opens (`png_text_is_decompressed_only_as_far_as_it_fits`,
/// `broken_png_xmp_counts_what_the_parser_takes`, `png_text_is_read_only_where_it_fits`,
/// `png_xmp_does_not_depend_on_other_chunks`).
fn read_xmp(bytes: &[u8], max_bytes: usize) -> Option<XmpMetadata> {
    let mut packets = chunks(bytes)
        .take_while(|chunk| chunk.kind != b"IDAT")
        .filter_map(|chunk| xmp_packet(&chunk))
        .peekable();
    packets.peek()?;
    for (is_compressed, text) in packets.take(MAX_XMP_PACKETS) {
        let (text, room) = if is_compressed {
            match inflate_whole(text, MAX_METADATA_BYTES.min(max_bytes)) {
                Ok(Some(text)) if str::from_utf8(&text).is_ok() => {
                    let room = max_bytes - text.len();
                    (Cow::Owned(text), room)
                }
                Ok(_) => continue, // Broken.
                Err(_) => break,
            }
        } else {
            (Cow::Borrowed(text), max_bytes) // Still in the file.
        };
        match parse_xmp_within(&text, room) {
            Some(xmp) => return Some(xmp),
            None => break,
        }
    }
    Some(XmpMetadata {
        parse_error: Some("XMP is broken or too large to read".to_owned()),
        ..XmpMetadata::default()
    })
}

/// The text of an XMP chunk, and whether it is compressed. `None` for other chunks, and
/// for those that `png` leaves out.
fn xmp_packet<'a>(chunk: &Chunk<'a>) -> Option<(bool, &'a [u8])> {
    let text = chunk.data.strip_prefix(b"XML:com.adobe.xmp\0")?;
    let ([flag, method], text) = text.split_first_chunk()?;
    let (language, text) = split_at_nul(text)?;
    let (translated_keyword, text) = split_at_nul(text)?;
    let is_compressed = *flag == 1;
    let is_valid = chunk.kind == b"iTXt"
        && match flag {
            0 => str::from_utf8(text).is_ok(),
            1 => *method == 0,
            _ => false,
        }
        && language.is_ascii()
        && str::from_utf8(translated_keyword).is_ok()
        && chunk.is_intact();
    is_valid.then_some((is_compressed, text))
}

pub(super) fn map_png_error(error: png::DecodingError, limits: DecodeLimits) -> DecodeError {
    match error {
        png::DecodingError::LimitsExceeded => DecodeError::DecoderMemoryLimit {
            limit: limits.memory_ceiling_bytes,
        },
        other => DecodeError::Decoder(Box::new(other)),
    }
}

/// The `eXIf` chunk that `png` read, and otherwise the first one of the file, which can be
/// behind the pixels. `None` if it is larger than `max_bytes`.
fn find_exif<'a>(info: &png::Info<'_>, bytes: &'a [u8], max_bytes: usize) -> Option<&'a [u8]> {
    let known = info.exif_metadata.as_deref();
    let known = known.filter(|known| known.len() <= max_bytes);
    chunks(bytes)
        .filter(|chunk| chunk.kind == b"eXIf")
        .map(|chunk| chunk.data)
        .find(|&data| known.is_none_or(|known| known == data))
        .filter(|data| data.len() <= max_bytes)
}

#[test]
fn trailing_exif_obeys_chunk_bounds_and_budget() {
    let png = b"\x89PNG\r\n\x1a\n\0\0\0\0IDAT\0\0\0\0\0\0\0\x04eXIfdata\0\0\0\0";
    let info = png::Info::default();
    assert_eq!(find_exif(&info, png, 4), Some(&b"data"[..]));
    assert_eq!(find_exif(&info, png, 3), None);
    assert_eq!(find_exif(&info, &png[..png.len() - 1], 4), None);

    // What `png` read comes first, unless it is too large.
    let mut info = info;
    info.exif_metadata = Some(b"large".into());
    let file = [&png[..], b"\0\0\0\x05eXIflarge\0\0\0\0"].concat();
    assert_eq!(find_exif(&info, &file, 5), Some(&b"large"[..]));
    assert_eq!(find_exif(&info, &file, 4), Some(&b"data"[..]));
}

/// Only beside images of more than 100 MB does the ceiling leave less room than a text
/// takes that `png` accepts, so this gives the room itself.
#[test]
fn png_text_is_read_only_where_it_fits() {
    let packet = r#"<a xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:Rating="4"/>"#;
    for compressed in [false, true] {
        let mut text = png::text_metadata::ITXtChunk::new("XML:com.adobe.xmp", packet);
        text.compressed = compressed;
        let mut file = Vec::new();
        let mut writer = png::Encoder::new(&mut file, 1, 1)
            .write_header()
            .expect("header");
        writer.write_text_chunk(&text).expect("text");
        writer.write_image_data(&[0]).expect("pixel");
        writer.finish().expect("end");
        let read = |room| read_xmp(&file, room).expect("XMP");

        // The text, if it is not in the file, and what the parser takes for three copies,
        // one element and two attributes.
        let copies = if compressed { 4 } else { 3 };
        let needed = copies * packet.len() + 24 + 2 * 66;
        assert_eq!(read(needed).rating, Some(4.0));
        let cut = read(needed - 1);
        assert!(cut.rating.is_none() && cut.parse_error.is_some());
    }
}

/// A 1 x 1 PNG with `before` in front of the pixel, `behind` it, and `after_end`.
#[cfg(test)]
fn png_with_chunks(before: &[u8], behind: &[u8], after_end: &[u8]) -> Vec<u8> {
    let mut image = Vec::new();
    let mut writer = png::Encoder::new(&mut image, 1, 1)
        .write_header()
        .expect("header");
    writer.write_image_data(&[0]).expect("pixel");
    writer.finish().expect("end");
    let (header, pixel) = image.split_at(33);
    let (pixel, end) = pixel.split_at(pixel.len() - 12);
    [header, before, pixel, behind, end, after_end].concat()
}

#[cfg(test)]
fn png_chunk(kind: [u8; 4], data: &[u8]) -> Vec<u8> {
    let chunk = [&kind, data].concat();
    let length = u32::try_from(data.len()).expect("small chunk");
    [
        &length.to_be_bytes(),
        &chunk[..],
        &crc(&chunk).to_be_bytes(),
    ]
    .concat()
}

#[cfg(test)]
fn zlib(data: &[u8]) -> Vec<u8> {
    use std::io::Write;
    let mut encoder = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::best());
    encoder.write_all(data).expect("compress");
    encoder.finish().expect("compress")
}

#[test]
fn png_xmp_does_not_depend_on_other_chunks() {
    const PACKET: &[u8] = br#"<a xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:Rating="4"/>"#;
    let limits = DecodeLimits::from_memory_ceiling_mib(1);
    let read = |before: &[Vec<u8>], behind: &[u8], after_end: &[u8]| {
        let file = png_with_chunks(&before.concat(), behind, after_end);
        let target = DecodeTarget::Image {
            maximum_retained_bytes: None,
        };
        decode(&file, limits, target).expect("PNG").xmp
    };
    let itxt = |fields: &[u8], text: &[u8]| png_chunk(*b"iTXt", &[fields, text].concat());
    let compressed = |stream: &[u8]| itxt(b"XML:com.adobe.xmp\0\x01\0\0\0", stream);
    let is_read = |xmp: Option<XmpMetadata>| {
        let xmp = xmp.expect("XMP");
        assert_eq!(xmp.rating.is_some(), xmp.parse_error.is_none());
        xmp.rating == Some(4.0)
    };

    let stream = zlib(PACKET);
    let plain = itxt(b"XML:com.adobe.xmp\0\0\0\0\0", PACKET);
    let good = compressed(&stream);
    let large_text = itxt(b"Comment\0\0\0\0\0", &vec![b' '; 1_000 << 10]);
    for packet in [&plain, &good] {
        let packet = std::slice::from_ref(packet);
        assert!(is_read(read(packet, b"", b"")));
        assert!(is_read(read(packet, b"", b"\x7f\xff\xff\xffiTXt")), "tail");
        assert!(is_read(read(packet, b"", &large_text)), "text behind IEND");
        assert!(is_read(read(packet, &large_text, b"")), "unrelated text");
    }

    // A broken packet does not hide a later one.
    let cut = compressed(&stream[..stream.len() - 1]);
    let not_text = compressed(&zlib(b"\xff"));
    for broken in [&cut, &not_text] {
        assert!(is_read(read(&[broken.clone(), good.clone()], b"", b"")));
        assert!(!is_read(read(std::slice::from_ref(broken), b"", b"")));
    }
    // One that is only too large must not be replaced by another.
    let too_large = compressed(&zlib(&vec![b' '; 1 << 20]));
    assert!(!is_read(read(&[too_large, good.clone()], b"", b"")));
    // Broken ones can take long, so only some of them are tried.
    let tried = |broken| {
        let mut packets = vec![cut.clone(); broken];
        packets.push(good.clone());
        is_read(read(&packets, b"", b""))
    };
    assert!(tried(7));
    assert!(!tried(8));

    // `png` decides which chunks hold text, and leaves out these.
    let mut wrong_checksum = good.clone();
    *wrong_checksum.last_mut().expect("checksum") ^= 1;
    for ignored in [
        wrong_checksum,
        png_chunk(*b"tEXt", &[b"XML:com.adobe.xmp\0", PACKET].concat()),
        itxt(b"XML:com.adobe.xmp", b""),
        itxt(b"XML:com.adobe.xmp\0\0", b""),
        itxt(b"XML:com.adobe.xmp\0\0\0\0", b""),
        itxt(b"XML:com.adobe.xmp\0\x02\0\0\0", PACKET),
        itxt(b"XML:com.adobe.xmp\0\x01\x01\0\0", &stream),
        itxt(b"XML:com.adobe.xmp\0\0\0\xff\0\0", PACKET),
        itxt(b"XML:com.adobe.xmp\0\0\0\0\xff\0", PACKET),
        itxt(b"XML:com.adobe.xmp\0\0\0\0\0", b"\xff"),
        itxt(b"XML:com.adobe.xmp2\0\0\0\0\0", PACKET),
    ] {
        assert_eq!(read(std::slice::from_ref(&ignored), b"", b""), None);
        assert!(is_read(read(&[ignored, good.clone()], b"", b"")));
    }
    // It ignores the compression method of text that is not compressed.
    let unused_method = itxt(b"XML:com.adobe.xmp\0\0\x01en\0XMP\0", PACKET);
    assert!(is_read(read(&[unused_method], b"", b"")));
    assert_eq!(read(&[], &plain, b""), None);
}

/// The first one in front of the pixels that `png` accepts, and otherwise the first
/// one of all, whatever its checksum is.
#[test]
fn png_exif_is_chosen_like_png_chooses_it() {
    use super::tests::build_exif_tiff;

    let orientation_within = |mib, before: &[&[u8]], behind: &[&[u8]], after_end: &[u8]| {
        let limits = DecodeLimits::from_memory_ceiling_mib(mib);
        let file = png_with_chunks(&before.concat(), &behind.concat(), after_end);
        let target = DecodeTarget::Image {
            maximum_retained_bytes: None,
        };
        let image = decode(&file, limits, target).expect("PNG");
        let exif = image
            .exif
            .map(|exif| exif.orientation.expect("orientation"));
        assert_eq!(
            image.orientation,
            exif.map_or_else(Default::default, |value| {
                super::pipeline::Orientation::from_exif(u16::try_from(value).expect("1 to 8"))
            })
        );
        exif
    };
    let orientation = |before: &[&[u8]], behind: &[&[u8]], after_end: &[u8]| {
        orientation_within(1, before, behind, after_end)
    };
    let exif = |value| png_chunk(*b"eXIf", &build_exif_tiff(value, ""));
    let (three, six, eight) = (exif(3), exif(6), exif(8));
    let mut broken = three.clone();
    *broken.last_mut().expect("checksum") ^= 1;

    assert_eq!(orientation(&[], &[], b""), None);
    assert_eq!(orientation(&[], &[], &six), None);
    assert_eq!(orientation(&[&six], &[&eight], b""), Some(6));
    assert_eq!(orientation(&[&six, &eight], &[], b""), Some(6));
    assert_eq!(orientation(&[], &[&eight], b""), Some(8));
    assert_eq!(orientation(&[&broken, &six], &[], b""), Some(6));
    assert_eq!(orientation(&[&broken], &[&six], b""), Some(3));
    let prefixed = [&b"Exif\0\0"[..], &build_exif_tiff(6, "")].concat();
    assert_eq!(
        orientation(&[&png_chunk(*b"eXIf", &prefixed)], &[], b""),
        Some(6)
    );
    // As large as the memory limit or as 16 MiB, and larger.
    for (mib, most) in [(1, 1 << 20), (64, MAX_METADATA_BYTES)] {
        for (length, expected) in [(most, Some(6)), (most + 1, None)] {
            let mut large = build_exif_tiff(6, "");
            large.resize(length, 0);
            let large = png_chunk(*b"eXIf", &large);
            assert_eq!(orientation_within(mib, &[], &[&large], b""), expected);
        }
    }
}

/// [`read_icc_profile`] and `png` agree about which profiles are broken.
#[test]
fn png_profiles_are_read_like_png_reads_them() {
    // Behind the header, or behind the pixel.
    let insert = |before: &[u8], behind: &[u8]| png_with_chunks(before, behind, b"");
    let limits = DecodeLimits::from_memory_ceiling_mib(1);
    let check = |file: &[u8]| {
        let reader = Decoder::new(Cursor::new(file)).read_info().expect("PNG");
        let expected = reader.info().icc_profile.as_deref();
        let profile = read_icc_profile(file, limits).expect("small profile");
        assert_eq!(profile.as_deref(), expected);
        profile
    };

    let icc = moxcms::ColorProfile::new_display_p3()
        .encode()
        .expect("profile");
    let stream = zlib(&icc);
    let named = |name: &[u8], method: u8, stream: &[u8]| {
        png_chunk(*b"iCCP", &[name, &[0, method], stream].concat())
    };
    let valid = named(b"P3", 0, &stream);
    let broken = named(b"P3", 0, &stream[..stream.len() - 1]);
    let mut wrong_checksum = valid.clone();
    *wrong_checksum.last_mut().expect("checksum") ^= 1;

    let found = |chunks: &[&[u8]]| check(&insert(&chunks.concat(), b"")).is_some();
    assert_eq!(check(&insert(&valid, b"")).as_deref(), Some(&icc[..]));
    assert!(found(&[
        &png_chunk(*b"tEXt", b"a\0b"),
        &wrong_checksum,
        &valid
    ]));
    assert!(found(&[&named(&[b'a'; 80], 0, &stream)]));
    assert!(found(&[&named(b"P3", 0, &[&stream[..], b"rest"].concat())]));
    assert!(found(&[&named(b"P3", 0, &zlib(b""))]));
    assert!(!found(&[]));
    assert!(!found(&[&wrong_checksum]));
    assert!(!found(&[&broken, &valid]));
    assert!(!found(&[&named(b"", 0, &stream)]));
    assert!(!found(&[&named(&[b'a'; 81], 0, &stream)]));
    assert!(!found(&[&named(b"P3", 1, &stream)]));
    for data in [&b""[..], b"P3", b"P3\0", b"P3\0\0"] {
        assert!(!found(&[&png_chunk(*b"iCCP", data)]));
    }
    assert!(check(&insert(b"", &valid)).is_none());

    let tight = DecodeLimits {
        memory_ceiling_bytes: icc.len() - 1,
    };
    assert!(matches!(
        read_icc_profile(&insert(&valid, b""), tight),
        Err(DecodeError::DecoderMemoryLimit { limit }) if limit == icc.len() - 1
    ));
}
