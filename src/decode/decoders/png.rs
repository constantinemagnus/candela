//! PNG decoder backend powered by `png` 0.18, supporting cICP/mDCv/cLLi HDR,
//! iCCP, sRGB, gAMA+cHRM, eXIf, iTXt XMP, 16-bit samples, and APNG first-frame
//! decoding.

use std::io::{self, BufRead, Cursor, Read, Seek, SeekFrom};

use flate2::{Crc, Decompress, FlushDecompress, Status};
use png::{BitDepth, ColorType, Decoder, Limits, Reader, Transformations};

use super::avif::remaining_bytes;
use super::pipeline::{
    AlphaMode, ColorSpec, DecodeTarget, PixelData, Primaries, RawImage, TransferSpec, allocate_vec,
    extract_exif_orientation, resolve_hdr_intensity_target, stored_channels, strip_exif_prefix,
    white_point_label,
};
use crate::color::{HDR_REFERENCE_WHITE_NITS, SourceIntensityTarget};
use crate::decode::{DecodeError, DecodeLimits, LinearUnit};
use crate::metadata::{MAX_METADATA_BYTES, XmpMetadata, parse_exif, parse_xmp};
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
        exif_raw,
    } = extract_header_metadata(reader.info(), bytes, limits)?;
    let orientation = exif_raw
        .as_deref()
        .map_or_else(Default::default, extract_exif_orientation);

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

    let live_bytes = [
        decoded_bytes,
        codec_bytes,
        u64_from_usize(exif_raw.as_ref().map_or(0, Vec::len)),
    ];
    let xmp = read_xmp(reader.info(), bytes, remaining_bytes(limits, live_bytes));
    // Its rows must not stay beside the copy of 16-bit samples.
    drop(reader);
    let exif = exif_raw
        .as_deref()
        .map(|raw| parse_exif(strip_exif_prefix(raw), 0));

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

pub(super) struct PngHeaderMetadata {
    pub(super) color: ColorSpec,
    pub(super) intensity_target: Option<SourceIntensityTarget>,
    pub(super) exif_raw: Option<Vec<u8>>,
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
pub(super) fn extract_header_metadata(
    info: &png::Info<'_>,
    bytes: &[u8],
    limits: DecodeLimits,
) -> Result<PngHeaderMetadata, DecodeError> {
    let exif_raw = png_exif(info, bytes, limits);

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
                    exif_raw,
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
                exif_raw,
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
        exif_raw,
    })
}

/// The profile of the `iCCP` chunk. A broken one does not count.
///
/// INVARIANT: `png` never sees it. It would keep a copy as long as its reader, whose
/// buffer takes up to three times the size of the profile while it grows, and leave
/// out a profile above its limit without an error, which changes the colors
/// (`images_count_every_copy_of_a_profile`, `animations_count_every_copy_of_a_profile`).
fn read_icc_profile(bytes: &[u8], limits: DecodeLimits) -> Result<Option<Vec<u8>>, DecodeError> {
    let limit = limits.memory_ceiling_bytes;
    let Some(compressed) = find_icc_stream(bytes) else {
        return Ok(None);
    };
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
    let mut profile = Vec::new();
    profile
        .try_reserve_exact(length)
        .map_err(|source| DecodeError::ScratchAllocation {
            required: length,
            source,
        })?;
    inflate(compressed, |output| {
        profile.extend_from_slice(output);
        Ok(())
    })?;
    Ok(Some(profile))
}

/// The zlib stream in the first `iCCP` chunk before the pixels that has a correct
/// checksum, as `png` chooses it.
fn find_icc_stream(bytes: &[u8]) -> Option<&[u8]> {
    const MAX_NAME_BYTES: usize = 80;
    let mut chunks = bytes.get(8..)?; // The signature.
    loop {
        let (length, rest) = chunks.split_first_chunk()?;
        let length = usize_from_u32(u32::from_be_bytes(*length));
        // The checksum covers the type and the data.
        let (chunk, rest) = rest.split_at_checked(length.checked_add(4)?)?;
        let (checksum, rest) = rest.split_first_chunk()?;
        match chunk.split_at(4) {
            (b"IDAT", _) => return None,
            (b"iCCP", data) if crc(chunk) == u32::from_be_bytes(*checksum) => {
                let mut name_and_data = data.splitn(2, |&byte| byte == 0);
                let name = name_and_data.next()?;
                if name.is_empty() || name.len() > MAX_NAME_BYTES {
                    return None;
                }
                // 0 is the only compression method.
                return name_and_data.next()?.strip_prefix(&[0]);
            }
            _ => chunks = rest,
        }
    }
}

fn crc(bytes: &[u8]) -> u32 {
    let mut crc = Crc::new();
    crc.update(bytes);
    crc.sum()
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

/// Reads the first XMP packet, with copies of up to `max_bytes`.
///
/// INVARIANT: a few kilobytes can hold text of any size, so it is decompressed only up to
/// a limit, and only once however many packets there are. One that is broken or too large
/// is an error of the metadata, and the image still opens
/// (`png_text_is_decompressed_only_as_far_as_it_fits`, `png_text_is_read_only_where_it_fits`).
fn read_xmp(info: &png::Info<'_>, bytes: &[u8], max_bytes: usize) -> Option<XmpMetadata> {
    let mut chunks = info.utf8_text.iter();
    let chunk = chunks.find(|chunk| chunk.keyword == "XML:com.adobe.xmp")?;
    // `png` does not tell how long the text is. This leaves room for a copy of it.
    let room = max_bytes.checked_sub(longest_itxt_chunk(bytes));
    // The buffer of `png` grows to twice its size while the old one is still there.
    let limit = MAX_METADATA_BYTES.min(room.unwrap_or(0) / 3);
    let text = if room.is_none() {
        None
    } else if chunk.compressed {
        let mut chunk = chunk.clone();
        let result = chunk.decompress_text_with_limit(limit);
        result.and_then(|()| chunk.get_text()).ok()
    } else {
        chunk.get_text().ok()
    };
    Some(text.map_or_else(
        || XmpMetadata {
            parse_error: Some("XMP is broken or too large to decompress".to_owned()),
            ..XmpMetadata::default()
        },
        |text| parse_xmp(text.as_bytes()),
    ))
}

/// Size of the largest `iTXt` chunk, which no text in one exceeds unless it is compressed.
fn longest_itxt_chunk(bytes: &[u8]) -> usize {
    let mut longest = 0;
    let mut chunks = bytes.get(8..).unwrap_or_default(); // The signature.
    while let Some((header, rest)) = chunks.split_first_chunk::<8>() {
        let [l0, l1, l2, l3, kind @ ..] = *header;
        let length = usize_from_u32(u32::from_be_bytes([l0, l1, l2, l3]));
        if kind == *b"iTXt" {
            longest = longest.max(length);
        }
        // The data and its checksum.
        chunks = length
            .checked_add(4)
            .and_then(|end| rest.get(end..))
            .unwrap_or_default();
    }
    longest
}

pub(super) fn map_png_error(error: png::DecodingError, limits: DecodeLimits) -> DecodeError {
    match error {
        png::DecodingError::LimitsExceeded => DecodeError::DecoderMemoryLimit {
            limit: limits.memory_ceiling_bytes,
        },
        other => DecodeError::Decoder(Box::new(other)),
    }
}

fn png_exif(info: &png::Info<'_>, bytes: &[u8], limits: DecodeLimits) -> Option<Vec<u8>> {
    let max_exif = limits.memory_ceiling_bytes.min(MAX_METADATA_BYTES);
    info.exif_metadata
        .as_deref()
        .filter(|raw| raw.len() <= max_exif)
        .map(Vec::from)
        .or_else(|| find_png_exif_chunk(bytes, max_exif))
}

/// Scans PNG chunk framing for an `eXIf` chunk (including post-IDAT `eXIf`).
fn find_png_exif_chunk(bytes: &[u8], max_bytes: usize) -> Option<Vec<u8>> {
    if bytes.len() < 8 || !bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        return None;
    }
    let mut pos = 8_usize;
    while pos.saturating_add(12) <= bytes.len() {
        let len = usize_from_u32(u32::from_be_bytes([
            bytes[pos],
            bytes[pos + 1],
            bytes[pos + 2],
            bytes[pos + 3],
        ]));
        let chunk_type = &bytes[pos + 4..pos + 8];
        let data_start = pos + 8;
        let data_end = data_start.checked_add(len)?;
        let next_pos = data_end.checked_add(4)?;
        if next_pos > bytes.len() {
            return None;
        }
        if chunk_type == b"eXIf" {
            if len > max_bytes {
                return None;
            }
            return Some(bytes[data_start..data_end].to_vec());
        }
        if chunk_type == b"IEND" {
            break;
        }
        pos = next_pos;
    }
    None
}

#[test]
fn trailing_exif_obeys_chunk_bounds_and_budget() {
    let png = b"\x89PNG\r\n\x1a\n\0\0\0\0IDAT\0\0\0\0\0\0\0\x04eXIfdata\0\0\0\0";
    assert_eq!(find_png_exif_chunk(png, 4), Some(b"data".to_vec()));
    assert_eq!(find_png_exif_chunk(png, 3), None);
    assert_eq!(find_png_exif_chunk(&png[..png.len() - 1], 4), None);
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
        let reader = Decoder::new(Cursor::new(&file)).read_info().expect("PNG");
        let read = |room| read_xmp(reader.info(), &file, room).expect("XMP");

        let chunk = longest_itxt_chunk(&file);
        let copies = if compressed { 3 * packet.len() } else { 0 };
        assert!(chunk > 22, "{chunk}");
        assert_eq!(read(chunk + copies).rating, Some(4.0));
        let cut = read(chunk + copies - 1);
        assert!(cut.rating.is_none() && cut.parse_error.is_some());
    }
}

/// [`read_icc_profile`] and `png` agree about which profiles are broken.
#[test]
fn png_profiles_are_read_like_png_reads_them() {
    let chunk = |kind: &[u8; 4], data: &[u8]| {
        let chunk = [kind, data].concat();
        let length = u32::try_from(data.len())
            .expect("small chunk")
            .to_be_bytes();
        [&length, &chunk[..], &crc(&chunk).to_be_bytes()].concat()
    };
    let mut image = Vec::new();
    let mut writer = png::Encoder::new(&mut image, 1, 1)
        .write_header()
        .expect("header");
    writer.write_image_data(&[0]).expect("pixel");
    writer.finish().expect("end");
    // Behind the header, or behind the pixel, which takes 22 to 24 bytes.
    let end = image.len() - 12;
    let insert = |at: usize, chunks: &[u8]| [&image[..at], chunks, &image[at..]].concat();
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
    let compress = |data: &[u8]| {
        use std::io::Write;
        let mut encoder = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::best());
        encoder.write_all(data).expect("compress");
        encoder.finish().expect("compress")
    };
    let stream = compress(&icc);
    let named = |name: &[u8], method: u8, stream: &[u8]| {
        chunk(b"iCCP", &[name, &[0, method], stream].concat())
    };
    let valid = named(b"P3", 0, &stream);
    let broken = named(b"P3", 0, &stream[..stream.len() - 1]);
    let mut wrong_checksum = valid.clone();
    *wrong_checksum.last_mut().expect("checksum") ^= 1;

    let found = |chunks: &[&[u8]]| check(&insert(33, &chunks.concat())).is_some();
    assert_eq!(check(&insert(33, &valid)).as_deref(), Some(&icc[..]));
    assert!(found(&[&chunk(b"tEXt", b"a\0b"), &wrong_checksum, &valid]));
    assert!(found(&[&named(&[b'a'; 80], 0, &stream)]));
    assert!(found(&[&named(b"P3", 0, &[&stream[..], b"rest"].concat())]));
    assert!(found(&[&named(b"P3", 0, &compress(b""))]));
    assert!(!found(&[]));
    assert!(!found(&[&wrong_checksum]));
    assert!(!found(&[&broken, &valid]));
    assert!(!found(&[&named(b"", 0, &stream)]));
    assert!(!found(&[&named(&[b'a'; 81], 0, &stream)]));
    assert!(!found(&[&named(b"P3", 1, &stream)]));
    for data in [&b""[..], b"P3", b"P3\0", b"P3\0\0"] {
        assert!(!found(&[&chunk(b"iCCP", data)]));
    }
    assert!(check(&insert(end, &valid)).is_none());

    let tight = DecodeLimits {
        memory_ceiling_bytes: icc.len() - 1,
    };
    assert!(matches!(
        read_icc_profile(&insert(33, &valid), tight),
        Err(DecodeError::DecoderMemoryLimit { limit }) if limit == icc.len() - 1
    ));
}
