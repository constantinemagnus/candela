use std::io::{Cursor, Write as _};

use super::*;
use crate::decode::{DecodedTileStore, decode_memory_with_rendition};
use crate::test_utils::fixture_path;

fn limits() -> DecodeLimits {
    DecodeLimits::from_memory_ceiling_mib(256)
}

fn sample_meta() -> DecodedMeta {
    let mut histogram = [0; HISTOGRAM_BINS];
    histogram[0] = 7;
    histogram[HISTOGRAM_BINS - 1] = u64::MAX;
    DecodedMeta {
        logical_width: 4_000,
        logical_height: 3_000,
        upload_width: 256,
        upload_height: 192,
        source_peak_nits: 1_234.5,
        hdr_source: true,
        is_svg: false,
        color_summary: "RGB, BT.2020 primaries, D65 white — ✓".to_owned(),
        dynamic_range_label: "HDR (PQ transfer)".to_owned(),
        histogram,
        pixel_format: StreamPixelFormat::default(),
    }
}

fn sample_params() -> GpuFinalizeParams {
    GpuFinalizeParams {
        src_width: 192,
        src_height: 256,
        orientation: 6,
        transfer: GpuTransfer::Gamma(2.2),
        matrix: [[0.6, 0.3, 0.1], [0.1, 0.8, 0.1], [0.0, 0.1, 0.9]],
        linear_scale: 1.5,
        premultiplied_source: true,
        sanitize_non_finite: true,
    }
}

struct Stream {
    chunks: Vec<Vec<u8>>,
}

impl Stream {
    fn bytes(&self) -> Vec<u8> {
        self.chunks.concat()
    }
}

fn stream(bytes: &[u8], max_texture_dim: u32) -> (Result<DecodedMeta, String>, Stream) {
    let mut chunks = Vec::new();
    let result = decode_bytes_to_stream(
        bytes,
        limits(),
        Rendition::Hdr,
        max_texture_dim,
        &mut || false,
        &mut |chunk| {
            chunks.push(chunk.to_vec());
            Ok(())
        },
    );
    (result, Stream { chunks })
}

/// Checks the stream layout and returns the pixel bytes.
fn split_stream(meta: &DecodedMeta, stream: &Stream) -> Vec<u8> {
    let bytes = stream.bytes();
    let trailer = bytes.last_chunk::<8>().unwrap();
    let footer_len = usize_from_u32(DecodedMeta::parse_trailer(trailer).unwrap());
    let pixel_len = bytes.len() - 8 - footer_len;
    assert_eq!(u64::try_from(pixel_len).unwrap(), meta.pixel_bytes());
    let footer = &bytes[pixel_len..bytes.len() - 8];
    assert_eq!(&DecodedMeta::decode_footer(footer).unwrap(), meta);
    assert_eq!(
        &DecodedMeta::decode_footer(&bytes[pixel_len..]).unwrap(),
        meta
    );
    // The footer is its own chunk, and pixel chunks hold whole rows of
    // about 64 KiB.
    assert_eq!(stream.chunks.last().unwrap(), &meta.encode_footer());
    let row_bytes = usize_from_u32(meta.bytes_per_row());
    for chunk in &stream.chunks[..stream.chunks.len() - 1] {
        assert_eq!(chunk.len() % row_bytes, 0);
        assert!(chunk.len() <= STREAM_CHUNK_BYTES.max(row_bytes));
    }
    bytes[..pixel_len].to_vec()
}

fn store_rows(store: &DecodedTileStore) -> Vec<u8> {
    let (width, height) = store.dimensions();
    let mut row = vec![0; usize_from_u32(width) * 8];
    let mut rows = Vec::new();
    for y in 0..height {
        store.read_rgba16f_row(y, &mut row).unwrap();
        rows.extend_from_slice(&row);
    }
    rows
}

/// `Orientation::source_coords`, written out again for the reference.
fn oriented_source(
    orientation: u8,
    dx: usize,
    dy: usize,
    width: usize,
    height: usize,
) -> (usize, usize) {
    match orientation {
        2 => (width - 1 - dx, dy),
        3 => (width - 1 - dx, height - 1 - dy),
        4 => (dx, height - 1 - dy),
        5 => (dy, dx),
        6 => (dy, width - 1 - dx),
        7 => (height - 1 - dy, width - 1 - dx),
        8 => (height - 1 - dy, dx),
        _ => (dx, dy),
    }
}

fn f16_bits_to_f32(low: u8, high: u8) -> f32 {
    half::f16::from_bits(u16::from_le_bytes([low, high])).to_f32()
}

/// A CPU mirror of `finalize.wgsl`: the canonical rows the GPU makes from a
/// raw stream.
fn reference_finalize(meta: &DecodedMeta, raw: &[u8]) -> Vec<u8> {
    let params = *meta.pixel_format.finalize_params().unwrap();
    let rgba8 = matches!(meta.pixel_format, StreamPixelFormat::RawRgba8(_));
    let table = params.transfer.linear_u8_table();
    let (width, height) = (
        usize_from_u32(meta.upload_width),
        usize_from_u32(meta.upload_height),
    );
    let source_width = usize_from_u32(params.src_width);
    let bytes_per_pixel = usize_from_u32(meta.bytes_per_pixel());
    let mut rows = Vec::with_capacity(width * height * 8);
    for dy in 0..height {
        for dx in 0..width {
            let (sx, sy) = oriented_source(params.orientation, dx, dy, width, height);
            let texel = &raw[(sy * source_width + sx) * bytes_per_pixel..][..bytes_per_pixel];
            let (mut rgb, alpha) = if rgba8 {
                (
                    [0, 1, 2].map(|channel| table[usize::from(texel[channel])]),
                    f32::from(texel[3]) / 255.0,
                )
            } else {
                assert_eq!(params.transfer, GpuTransfer::Linear);
                let [r, g, b, a] =
                    [0, 2, 4, 6].map(|offset| f16_bits_to_f32(texel[offset], texel[offset + 1]));
                ([r, g, b], a)
            };
            if params.has_matrix() {
                let m = params.matrix;
                rgb = [0, 1, 2].map(|row| {
                    m[row][0].mul_add(rgb[0], m[row][1].mul_add(rgb[1], m[row][2] * rgb[2]))
                });
            }
            rgb = rgb.map(|value| value * params.linear_scale);
            if params.sanitize_non_finite {
                rgb = rgb.map(|value| value.clamp(-65_504.0, 65_504.0));
            }
            if !params.premultiplied_source {
                rgb = if alpha > 0.0 {
                    rgb.map(|value| value * alpha)
                } else {
                    [0.0; 3]
                };
            }
            for value in [rgb[0], rgb[1], rgb[2], alpha] {
                rows.extend_from_slice(&half::f16::from_f32(value).to_bits().to_le_bytes());
            }
        }
    }
    rows
}

/// The canonical rows a stream installs, finalizing raw streams like the GPU.
fn canonical_pixels(meta: &DecodedMeta, pixels: &[u8]) -> Vec<u8> {
    if meta.pixel_format == StreamPixelFormat::CanonicalRgba16F {
        pixels.to_vec()
    } else {
        reference_finalize(meta, pixels)
    }
}

/// Streams at full resolution and checks the footer and the finalized pixels
/// against the native CPU decode.
fn assert_streams_full_resolution(bytes: &[u8]) -> DecodedMeta {
    let decoded = decode_memory_with_rendition(bytes, limits(), Rendition::Hdr).unwrap();
    let (meta, stream) = stream(bytes, 16_384);
    let meta = meta.unwrap();
    let (width, height) = decoded.store.dimensions();
    assert_eq!((meta.upload_width, meta.upload_height), (width, height));
    // Everything but the pixel format matches the canonical description:
    // sizes, peak, HDR flag, labels and the exact histogram.
    let expected = DecodedMeta {
        pixel_format: meta.pixel_format,
        ..describe(&decoded, width, height)
    };
    assert_eq!(meta, expected);
    let pixels = split_stream(&meta, &stream);
    assert_eq!(canonical_pixels(&meta, &pixels), store_rows(&decoded.store));
    meta
}

fn encode_png_typed(
    width: u32,
    height: u32,
    color: png::ColorType,
    depth: png::BitDepth,
    samples: &[u8],
    chunks: &[([u8; 4], Vec<u8>)],
) -> Vec<u8> {
    let mut bytes = Vec::new();
    let mut encoder = png::Encoder::new(&mut bytes, width, height);
    encoder.set_color(color);
    encoder.set_depth(depth);
    let mut writer = encoder.write_header().unwrap();
    writer.write_image_data(samples).unwrap();
    writer.finish().unwrap();
    // Extra chunks go right after IHDR (8 + 4 + 4 + 13 + 4 = 33 bytes).
    let mut out = bytes[..33].to_vec();
    for (kind, payload) in chunks {
        out.extend_from_slice(&u32::try_from(payload.len()).unwrap().to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(payload);
        let mut crc = flate2::Crc::new();
        crc.update(kind);
        crc.update(payload);
        out.extend_from_slice(&crc.sum().to_be_bytes());
    }
    out.extend_from_slice(&bytes[33..]);
    out
}

fn encode_png(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    encode_png_typed(
        width,
        height,
        png::ColorType::Rgba,
        png::BitDepth::Eight,
        rgba,
        &[],
    )
}

/// A little-endian TIFF holding only an EXIF orientation.
fn exif_orientation(orientation: u16) -> Vec<u8> {
    let mut tiff = vec![b'I', b'I', 42, 0, 8, 0, 0, 0, 1, 0];
    tiff.extend_from_slice(&0x0112_u16.to_le_bytes());
    tiff.extend_from_slice(&3_u16.to_le_bytes());
    tiff.extend_from_slice(&1_u32.to_le_bytes());
    tiff.extend_from_slice(&orientation.to_le_bytes());
    tiff.extend_from_slice(&[0; 6]);
    tiff
}

fn display_p3_iccp() -> Vec<u8> {
    let icc = moxcms::ColorProfile::new_display_p3().encode().unwrap();
    let mut zlib = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    zlib.write_all(&icc).unwrap();
    let mut payload = b"Display P3\0\0".to_vec();
    payload.extend_from_slice(&zlib.finish().unwrap());
    payload
}

/// Deterministic bytes covering every code and odd neighbors.
fn pattern(len: usize) -> Vec<u8> {
    (0..len)
        .map(|index| u8::try_from((index * 37 + index / 7) % 256).unwrap())
        .collect()
}

/// A baseline 4:4:4 RGB JPEG (Adobe transform 0) of solid 8x8 blocks, with
/// optional APP segments.
fn encode_solid_jpeg(
    blocks_x: u16,
    blocks_y: u16,
    colors: &[[u8; 3]],
    apps: &[(u8, Vec<u8>)],
) -> Vec<u8> {
    const DC_CODES: [(u16, u8); 12] = [
        (0b00, 2),
        (0b010, 3),
        (0b011, 3),
        (0b100, 3),
        (0b101, 3),
        (0b110, 3),
        (0b1110, 4),
        (0b1_1110, 5),
        (0b11_1110, 6),
        (0b111_1110, 7),
        (0b1111_1110, 8),
        (0b1_1111_1110, 9),
    ];
    let mut out = vec![0xFF, 0xD8, 0xFF, 0xEE, 0x00, 0x0E];
    out.extend_from_slice(b"Adobe");
    out.extend_from_slice(&[0x00, 0x64, 0x00, 0x00, 0x00, 0x00, 0x00]);
    for (marker, payload) in apps {
        out.extend_from_slice(&[0xFF, *marker]);
        out.extend_from_slice(&u16::try_from(payload.len() + 2).unwrap().to_be_bytes());
        out.extend_from_slice(payload);
    }
    out.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
    out.extend_from_slice(&[1; 64]);
    out.extend_from_slice(&[0xFF, 0xC0, 0x00, 0x11, 0x08]);
    out.extend_from_slice(&(blocks_y * 8).to_be_bytes());
    out.extend_from_slice(&(blocks_x * 8).to_be_bytes());
    out.extend_from_slice(&[3, 1, 0x11, 0x00, 2, 0x11, 0x00, 3, 0x11, 0x00]);
    out.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x1F, 0x00]);
    out.extend_from_slice(&[0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]);
    out.extend_from_slice(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
    out.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x14, 0x10, 1]);
    out.extend_from_slice(&[0; 16]);
    out.extend_from_slice(&[
        0xFF, 0xDA, 0x00, 0x0C, 0x03, 0x01, 0x00, 0x02, 0x00, 0x03, 0x00, 0x00, 0x3F, 0x00,
    ]);
    let mut bits = 0_u32;
    let mut count = 0_u8;
    let mut push = |value: u16, len: u8, out: &mut Vec<u8>| {
        bits = (bits << len) | u32::from(value);
        count += len;
        while count >= 8 {
            count -= 8;
            let byte = u8::try_from((bits >> count) & 0xFF).unwrap();
            out.push(byte);
            if byte == 0xFF {
                out.push(0);
            }
        }
    };
    let mut previous = [0_i32; 3];
    for rgb in colors {
        for (channel, &sample) in rgb.iter().enumerate() {
            let dc = (i32::from(sample) - 128) * 8;
            let diff = dc - previous[channel];
            previous[channel] = dc;
            let category = usize::try_from(32 - diff.unsigned_abs().leading_zeros()).unwrap();
            let (code, len) = DC_CODES[category];
            push(code, len, &mut out);
            if category > 0 {
                let extra = if diff > 0 {
                    diff
                } else {
                    (1 << category) - 1 + diff
                };
                push(
                    u16::try_from(extra).unwrap(),
                    u8::try_from(category).unwrap(),
                    &mut out,
                );
            }
            push(0, 1, &mut out);
        }
    }
    push(0x7F, 7, &mut out);
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

fn jpeg_colors(count: usize) -> Vec<[u8; 3]> {
    pattern(count * 3).as_chunks::<3>().0.to_vec()
}

#[test]
fn footer_round_trips_with_and_without_trailer() {
    let meta = sample_meta();
    let encoded = meta.encode_footer();
    assert_eq!(encoded.last_chunk::<4>().unwrap(), &PAYLOAD_FOOTER_MAGIC);
    let footer_len = DecodedMeta::parse_trailer(encoded.last_chunk::<8>().unwrap()).unwrap();
    assert_eq!(usize_from_u32(footer_len), encoded.len() - 8);
    assert_eq!(DecodedMeta::decode_footer(&encoded).unwrap(), meta);
    assert_eq!(
        DecodedMeta::decode_footer(&encoded[..encoded.len() - 8]).unwrap(),
        meta
    );
    assert_eq!(meta.bytes_per_row(), 256 * 8);
    assert_eq!(meta.pixel_bytes(), 256 * 192 * 8);
    assert_eq!(meta.stream_dimensions(), (256, 192));
}

#[test]
fn raw_stream_footers_round_trip_with_their_source_layout() {
    for (pixel_format, bytes_per_pixel) in [
        (StreamPixelFormat::RawRgba8(sample_params()), 4),
        (StreamPixelFormat::RawLinearRgba16F(sample_params()), 8),
    ] {
        let meta = DecodedMeta {
            pixel_format,
            ..sample_meta()
        };
        assert_eq!(
            DecodedMeta::decode_footer(&meta.encode_footer()).unwrap(),
            meta
        );
        // Rows are the unoriented 192x256 source, not the 256x192 upload.
        assert_eq!(meta.bytes_per_pixel(), bytes_per_pixel);
        assert_eq!(meta.stream_dimensions(), (192, 256));
        assert_eq!(meta.bytes_per_row(), 192 * bytes_per_pixel);
        assert_eq!(meta.pixel_bytes(), 192 * 256 * u64::from(bytes_per_pixel));
    }
    let params = GpuFinalizeParams {
        transfer: GpuTransfer::Srgb,
        orientation: 1,
        src_width: 256,
        src_height: 192,
        ..sample_params()
    };
    let meta = DecodedMeta {
        pixel_format: StreamPixelFormat::RawRgba8(params),
        ..sample_meta()
    };
    assert_eq!(
        DecodedMeta::decode_footer(&meta.encode_footer()).unwrap(),
        meta
    );
}

#[test]
fn footer_rejects_corrupt_input() {
    let meta = sample_meta();
    let encoded = meta.encode_footer();
    let mut trailer = *encoded.last_chunk::<8>().unwrap();
    trailer[7] = b'X';
    assert!(DecodedMeta::parse_trailer(&trailer).is_err());
    let mut huge = *encoded.last_chunk::<8>().unwrap();
    huge[..4].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(DecodedMeta::parse_trailer(&huge).is_err());

    let body = &encoded[..encoded.len() - 8];
    assert!(DecodedMeta::decode_footer(&body[..body.len() - 1]).is_err());
    assert!(DecodedMeta::decode_footer(&[]).is_err());
    let mut version = body.to_vec();
    version[0] = 99;
    assert!(DecodedMeta::decode_footer(&version).is_err());
    let mut version_1 = body.to_vec();
    version_1[0] = 1;
    assert!(DecodedMeta::decode_footer(&version_1).is_err());
    let mut trailing = body.to_vec();
    trailing.push(0);
    assert!(DecodedMeta::decode_footer(&trailing).is_err());
    let mut unknown_format = body.to_vec();
    *unknown_format.last_mut().unwrap() = 3;
    assert!(DecodedMeta::decode_footer(&unknown_format).is_err());
    let empty = DecodedMeta {
        upload_width: 0,
        ..sample_meta()
    };
    assert!(DecodedMeta::decode_footer(&empty.encode_footer()).is_err());
}

#[test]
fn footer_rejects_inconsistent_raw_parameters() {
    let reject = |params: GpuFinalizeParams| {
        let meta = DecodedMeta {
            pixel_format: StreamPixelFormat::RawRgba8(params),
            ..sample_meta()
        };
        assert!(
            DecodedMeta::decode_footer(&meta.encode_footer()).is_err(),
            "{params:?}"
        );
    };
    for orientation in [0, 9, 255] {
        reject(GpuFinalizeParams {
            orientation,
            ..sample_params()
        });
    }
    // Orientation 1 keeps 192x256, which is not the 256x192 upload.
    reject(GpuFinalizeParams {
        orientation: 1,
        ..sample_params()
    });
    reject(GpuFinalizeParams {
        src_width: 0,
        ..sample_params()
    });
    reject(GpuFinalizeParams {
        linear_scale: f32::INFINITY,
        ..sample_params()
    });
    reject(GpuFinalizeParams {
        transfer: GpuTransfer::Gamma(f32::NAN),
        ..sample_params()
    });
    let mut matrix = sample_params().matrix;
    matrix[1][2] = f32::NAN;
    reject(GpuFinalizeParams {
        matrix,
        ..sample_params()
    });
    // Rows of u32::MAX / 2 RGBA8 pixels overflow u32 bytes.
    let wide = DecodedMeta {
        upload_width: 1,
        upload_height: u32::MAX / 2,
        pixel_format: StreamPixelFormat::RawRgba8(GpuFinalizeParams {
            src_width: u32::MAX / 2,
            src_height: 1,
            ..sample_params()
        }),
        ..sample_meta()
    };
    assert!(DecodedMeta::decode_footer(&wide.encode_footer()).is_err());

    let meta = DecodedMeta {
        pixel_format: StreamPixelFormat::RawRgba8(sample_params()),
        ..sample_meta()
    };
    let body = meta.encode_footer();
    let body = &body[..body.len() - 8];
    let mut flags = body.to_vec();
    *flags.last_mut().unwrap() |= 0b100;
    assert!(DecodedMeta::decode_footer(&flags).is_err());
    // The transfer code follows the format code, sizes and orientation.
    let transfer_at = body.len() - 1 - 11 * 4 - 1;
    let mut transfer = body.to_vec();
    transfer[transfer_at] = 9;
    assert!(DecodedMeta::decode_footer(&transfer).is_err());
}

#[test]
fn footer_truncates_long_strings_on_a_character_boundary() {
    let meta = DecodedMeta {
        color_summary: "é".repeat(MAX_FOOTER_STRING_BYTES),
        ..sample_meta()
    };
    let decoded = DecodedMeta::decode_footer(&meta.encode_footer()).unwrap();
    assert_eq!(decoded.color_summary.len(), MAX_FOOTER_STRING_BYTES);
    assert!(decoded.color_summary.chars().all(|c| c == 'é'));
}

#[test]
fn background_codes_and_cycle_match_the_desktop_viewer() {
    assert_eq!(Background::default(), Background::Black);
    assert_eq!(
        [
            Background::Black,
            Background::Checkerboard,
            Background::White,
            Background::MiddleGray
        ]
        .map(Background::as_u32),
        [0, 1, 2, 3]
    );
    let mut background = Background::Black;
    let mut seen = Vec::new();
    for _ in 0..4 {
        seen.push(background.label());
        background = background.next();
    }
    assert_eq!(background, Background::Black);
    assert_eq!(seen, ["Black", "Middle gray", "White", "Checkerboard"]);
}

#[test]
fn jxl_streams_full_resolution_rows_and_footer() {
    let bytes = std::fs::read(fixture_path("test_pattern-PQ.jxl")).unwrap();
    let meta = assert_streams_full_resolution(&bytes);
    assert_eq!(meta.pixel_format, StreamPixelFormat::CanonicalRgba16F);
    assert!(meta.hdr_source);
    assert!(meta.dynamic_range_label.starts_with("HDR"));
    assert!(!meta.is_svg);
}

#[test]
fn png_streams_raw_rgba8_rows_that_finalize_to_the_canonical_pixels() {
    // Wide enough that one row exceeds a chunk, and with partial alpha.
    let (width, height) = (9_000_u32, 2_u32);
    let rgba = (0..width * height)
        .flat_map(|index| [255, 128, 0, u8::try_from(index % 256).unwrap()])
        .collect::<Vec<_>>();
    let png = encode_png(width, height, &rgba);
    let meta = assert_streams_full_resolution(&png);
    let StreamPixelFormat::RawRgba8(params) = meta.pixel_format else {
        panic!("8-bit sRGB PNG streams raw RGBA8: {:?}", meta.pixel_format);
    };
    assert_eq!((params.src_width, params.src_height), (width, height));
    assert_eq!(params.transfer, GpuTransfer::Srgb);
    assert!(params.has_matrix() && !params.premultiplied_source);
    // Half the bytes of the canonical stream.
    assert_eq!(meta.pixel_bytes(), u64::from(width * height) * 4);
    assert!(!meta.hdr_source);
    assert_eq!(meta.dynamic_range_label, "SDR (sRGB transfer)");
}

#[test]
fn every_8_bit_png_layout_streams_raw_rgba8_with_exact_histograms() {
    let (width, height) = (61_u32, 37_u32);
    let pixels = usize_from_u32(width * height);
    for (color, channels) in [
        (png::ColorType::Grayscale, 1),
        (png::ColorType::GrayscaleAlpha, 2),
        (png::ColorType::Rgb, 3),
        (png::ColorType::Rgba, 4),
    ] {
        let png = encode_png_typed(
            width,
            height,
            color,
            png::BitDepth::Eight,
            &pattern(pixels * channels),
            &[],
        );
        let meta = assert_streams_full_resolution(&png);
        assert!(
            matches!(meta.pixel_format, StreamPixelFormat::RawRgba8(_)),
            "{color:?}"
        );
        assert_eq!(meta.pixel_bytes(), u64::from(width * height) * 4);
    }
}

#[test]
fn raw_streams_follow_every_exif_orientation() {
    let (width, height) = (7_u32, 5_u32);
    let rgba = pattern(usize_from_u32(width * height) * 4);
    for orientation in 1..=8_u16 {
        let png = encode_png_typed(
            width,
            height,
            png::ColorType::Rgba,
            png::BitDepth::Eight,
            &rgba,
            &[(*b"eXIf", exif_orientation(orientation))],
        );
        let meta = assert_streams_full_resolution(&png);
        let params = *meta.pixel_format.finalize_params().unwrap();
        assert_eq!(u16::from(params.orientation), orientation);
        assert_eq!((params.src_width, params.src_height), (width, height));
        let swapped = orientation >= 5;
        assert_eq!(
            (meta.upload_width, meta.upload_height),
            if swapped {
                (height, width)
            } else {
                (width, height)
            }
        );
    }
}

#[test]
fn jpeg_streams_raw_rgba8_including_exif_orientation() {
    let colors = jpeg_colors(6);
    let plain = encode_solid_jpeg(3, 2, &colors, &[]);
    let meta = assert_streams_full_resolution(&plain);
    assert!(matches!(meta.pixel_format, StreamPixelFormat::RawRgba8(_)));
    assert_eq!(meta.pixel_bytes(), 24 * 16 * 4);

    let mut app1 = b"Exif\0\0".to_vec();
    app1.extend_from_slice(&exif_orientation(6));
    let rotated = encode_solid_jpeg(3, 2, &colors, &[(0xE1, app1)]);
    let meta = assert_streams_full_resolution(&rotated);
    assert_eq!(meta.pixel_format.finalize_params().unwrap().orientation, 6);
    assert_eq!((meta.upload_width, meta.upload_height), (16, 24));
}

#[test]
fn icc_and_16_bit_sources_fall_back_to_canonical_rows() {
    let (width, height) = (9_u32, 4_u32);
    let rgb = pattern(usize_from_u32(width * height) * 3);
    let icc_png = encode_png_typed(
        width,
        height,
        png::ColorType::Rgb,
        png::BitDepth::Eight,
        &rgb,
        &[(*b"iCCP", display_p3_iccp())],
    );
    let meta = assert_streams_full_resolution(&icc_png);
    assert_eq!(meta.pixel_format, StreamPixelFormat::CanonicalRgba16F);
    assert!(meta.color_summary.contains("ICC"), "{}", meta.color_summary);

    let icc = moxcms::ColorProfile::new_display_p3().encode().unwrap();
    let mut app2 = b"ICC_PROFILE\0\x01\x01".to_vec();
    app2.extend_from_slice(&icc);
    let icc_jpeg = encode_solid_jpeg(2, 1, &jpeg_colors(2), &[(0xE2, app2)]);
    let meta = assert_streams_full_resolution(&icc_jpeg);
    assert_eq!(meta.pixel_format, StreamPixelFormat::CanonicalRgba16F);

    let sixteen_bit = encode_png_typed(
        width,
        height,
        png::ColorType::Rgb,
        png::BitDepth::Sixteen,
        &pattern(usize_from_u32(width * height) * 6),
        &[],
    );
    let meta = assert_streams_full_resolution(&sixteen_bit);
    assert_eq!(meta.pixel_format, StreamPixelFormat::CanonicalRgba16F);
}

#[test]
fn oversized_raw_candidates_stream_the_canonical_coarse_preview() {
    let png = encode_png(64, 16, &pattern(64 * 16 * 4));
    let (meta, stream) = stream(&png, 32);
    let meta = meta.unwrap();
    assert_eq!(meta.pixel_format, StreamPixelFormat::CanonicalRgba16F);
    assert!(meta.upload_width <= 32 && meta.upload_height <= 32);
    assert_eq!((meta.logical_width, meta.logical_height), (64, 16));
    split_stream(&meta, &stream);
}

mod exr_fixtures {
    use exr::prelude::*;

    use super::*;

    pub(super) fn write(image: &Image<Layer<AnyChannels<FlatSamples>>>) -> Vec<u8> {
        let mut bytes = Vec::new();
        image.write().to_buffered(Cursor::new(&mut bytes)).unwrap();
        bytes
    }

    pub(super) fn image(
        size: (usize, usize),
        channels: Vec<AnyChannel<FlatSamples>>,
        encoding: Encoding,
    ) -> Image<Layer<AnyChannels<FlatSamples>>> {
        Image::from_layer(Layer::new(
            size,
            LayerAttributes::named("main"),
            encoding,
            AnyChannels::sort(SmallVec::from_vec(channels)),
        ))
    }

    pub(super) fn half(name: &str, values: &[f32]) -> AnyChannel<FlatSamples> {
        AnyChannel::new(
            name,
            FlatSamples::F16(values.iter().copied().map(f16::from_f32).collect()),
        )
    }

    pub(super) fn half_bits(name: &str, bits: &[u16]) -> AnyChannel<FlatSamples> {
        AnyChannel::new(
            name,
            FlatSamples::F16(bits.iter().copied().map(f16::from_bits).collect()),
        )
    }

    /// Every awkward HALF value: NaN, both infinities, negatives, subnormals,
    /// the largest finite value and emissive transparent pixels.
    pub(super) fn special_rgba(width: usize, height: usize) -> Vec<AnyChannel<FlatSamples>> {
        const COLOR: [u16; 12] = [
            0x7E00, 0x7C00, 0xFC00, 0xB800, 0x0001, 0x7BFF, 0x3C00, 0x4900, 0x0000, 0x8000, 0x5640,
            0x3555,
        ];
        const ALPHA: [u16; 9] = [
            0x0000, 0x3800, 0x3C00, 0x4000, 0xB400, 0x7E00, 0x7C00, 0x8000, 0x1400,
        ];
        let pixels = width * height;
        let pick = |table: &[u16], index: usize, stride: usize| {
            (0..pixels)
                .map(|pixel| table[(pixel * stride + index) % table.len()])
                .collect::<Vec<_>>()
        };
        vec![
            half_bits("R", &pick(&COLOR, 0, 1)),
            half_bits("G", &pick(&COLOR, 5, 7)),
            half_bits("B", &pick(&COLOR, 3, 5)),
            half_bits("A", &pick(&ALPHA, 0, 1)),
        ]
    }

    pub(super) fn ramp(pixels: usize, scale: f32) -> Vec<f32> {
        #[expect(clippy::cast_precision_loss)]
        (0..pixels)
            .map(|index| (index % 97) as f32 * scale)
            .collect()
    }
}

#[test]
fn f32_exr_falls_back_to_canonical_rows() {
    use exr::prelude::WritableImage;
    use exr::prelude::{Encoding, Image, Layer, LayerAttributes, SpecificChannels, Vec2};

    let channels = SpecificChannels::rgba(|Vec2(x, y): Vec2<usize>| {
        #[expect(clippy::cast_precision_loss)]
        let value = (x + y) as f32;
        (value, 0.5, 0.25, 1.0)
    });
    let layer = Layer::new(
        (37, 21),
        LayerAttributes::named("main"),
        Encoding::UNCOMPRESSED,
        channels,
    );
    let mut bytes = Vec::new();
    Image::from_layer(layer)
        .write()
        .to_buffered(Cursor::new(&mut bytes))
        .unwrap();
    let meta = assert_streams_full_resolution(&bytes);
    assert_eq!(meta.pixel_format, StreamPixelFormat::CanonicalRgba16F);
    assert!(meta.hdr_source);
    assert!(meta.source_peak_nits > HDR_REFERENCE_WHITE_NITS);
}

#[test]
fn half_exr_streams_sanitized_raw_rows_with_exact_statistics() {
    use exr_fixtures::*;

    let (width, height) = (23, 11);
    let bytes = write(&image(
        (width, height),
        special_rgba(width, height),
        exr::prelude::Encoding::UNCOMPRESSED,
    ));
    let meta = assert_streams_full_resolution(&bytes);
    let StreamPixelFormat::RawLinearRgba16F(params) = meta.pixel_format else {
        panic!("HALF EXR streams raw RGBA16F: {:?}", meta.pixel_format);
    };
    assert!(params.premultiplied_source && params.sanitize_non_finite);
    assert_eq!(params.transfer, GpuTransfer::Linear);
    assert!(meta.hdr_source);
    // The streamed samples hold no NaN or infinity, and alpha lies in [0, 1].
    let (_, stream) = stream(&bytes, 16_384);
    for pixel in split_stream(&meta, &stream).as_chunks::<8>().0 {
        let [r, g, b, a] =
            [0, 2, 4, 6].map(|offset| f16_bits_to_f32(pixel[offset], pixel[offset + 1]));
        assert!([r, g, b, a].iter().all(|value| value.is_finite()));
        assert!((0.0..=1.0).contains(&a), "{a}");
    }
}

#[test]
fn half_exr_layouts_orders_and_colors_match_the_cpu_pipeline() {
    use exr::meta::attribute::Chromaticities;
    use exr::prelude::{Compression, Encoding, LineOrder, Vec2};
    use exr_fixtures::*;

    let (width, height) = (40, 33);
    let pixels = width * height;
    let bright = ramp(pixels, 0.37);
    let dim = ramp(pixels, 0.011);
    let z = exr::prelude::AnyChannel::new("Z", exr::prelude::FlatSamples::F32(bright.clone()));
    let cases = [
        // An extra F32 channel after the display channels in each line.
        (
            "rgb+Z",
            vec![half("R", &bright), half("G", &dim), half("B", &bright), z],
            Encoding::UNCOMPRESSED,
        ),
        ("luma", vec![half("Y", &bright)], Encoding::UNCOMPRESSED),
        (
            "luma+alpha",
            vec![half("Y", &bright), half("A", &dim)],
            Encoding::UNCOMPRESSED,
        ),
        // Blocks arrive bottom-up, so every one waits for the rows above it.
        (
            "zip decreasing",
            special_rgba(width, height),
            Encoding {
                compression: Compression::ZIP16,
                line_order: LineOrder::Decreasing,
                ..Encoding::UNCOMPRESSED
            },
        ),
        (
            "rle increasing",
            special_rgba(width, height),
            Encoding {
                compression: Compression::RLE,
                ..Encoding::UNCOMPRESSED
            },
        ),
    ];
    for (name, channels, encoding) in cases {
        let bytes = write(&image((width, height), channels, encoding));
        let meta = assert_streams_full_resolution(&bytes);
        assert!(
            matches!(meta.pixel_format, StreamPixelFormat::RawLinearRgba16F(_)),
            "{name}: {:?}",
            meta.pixel_format
        );
    }

    // Display P3 chromaticities and a 400-nit white map through the matrix
    // and the linear scale.
    let mut image = image(
        (width, height),
        special_rgba(width, height),
        Encoding::UNCOMPRESSED,
    );
    image.attributes.chromaticities = Some(Chromaticities {
        red: Vec2(0.680, 0.320),
        green: Vec2(0.265, 0.690),
        blue: Vec2(0.150, 0.060),
        white: Vec2(0.3127, 0.3290),
    });
    image.layer_data.attributes.white_luminance = Some(400.0);
    let meta = assert_streams_full_resolution(&write(&image));
    let params = *meta.pixel_format.finalize_params().unwrap();
    assert!(params.has_matrix());
    assert!((params.linear_scale - 400.0 / 203.0).abs() < 1e-6);
}

#[test]
fn non_streamable_exr_falls_back_to_canonical_rows() {
    use exr::prelude::{Blocks, Encoding, Vec2};
    use exr_fixtures::*;

    let (width, height) = (40, 33);
    let tiled = write(&image(
        (width, height),
        special_rgba(width, height),
        Encoding {
            blocks: Blocks::Tiles(Vec2(16, 16)),
            ..Encoding::UNCOMPRESSED
        },
    ));
    let meta = assert_streams_full_resolution(&tiled);
    assert_eq!(meta.pixel_format, StreamPixelFormat::CanonicalRgba16F);

    // A float alpha beside HALF color needs the CPU path too.
    let ramp = ramp(width * height, 0.01);
    let mixed = write(&image(
        (width, height),
        vec![
            half("R", &ramp),
            half("G", &ramp),
            half("B", &ramp),
            exr::prelude::AnyChannel::new("A", exr::prelude::FlatSamples::F32(ramp.clone())),
        ],
        Encoding::UNCOMPRESSED,
    ));
    let meta = assert_streams_full_resolution(&mixed);
    assert_eq!(meta.pixel_format, StreamPixelFormat::CanonicalRgba16F);

    // Beyond the texture limit, the canonical coarse preview streams.
    let rows = write(&image(
        (width, height),
        special_rgba(width, height),
        Encoding::UNCOMPRESSED,
    ));
    let (meta, stream) = stream(&rows, 16);
    let meta = meta.unwrap();
    assert_eq!(meta.pixel_format, StreamPixelFormat::CanonicalRgba16F);
    assert!(meta.upload_width <= 16 && meta.upload_height <= 16);
    split_stream(&meta, &stream);
}

#[test]
fn oversized_images_stream_a_bounded_coarse_preview() {
    let bytes = std::fs::read(fixture_path("test_pattern-sRGB.jxl")).unwrap();
    let decoded = decode_memory_with_rendition(&bytes, limits(), Rendition::Hdr).unwrap();
    let (width, height) = decoded.store.dimensions();
    let max_texture_dim = width.max(height) / 5;
    let (meta, stream) = stream(&bytes, max_texture_dim);
    let meta = meta.unwrap();
    assert!(meta.upload_width <= max_texture_dim && meta.upload_height <= max_texture_dim);
    assert!(meta.upload_width > 0 && meta.upload_height > 0);
    assert_eq!(
        (meta.logical_width, meta.logical_height),
        (decoded.width, decoded.height)
    );
    let pixels = split_stream(&meta, &stream);
    for pixel in pixels.as_chunks::<8>().0 {
        let [red, green, blue, alpha] = std::array::from_fn(|channel| {
            half::f16::from_bits(u16::from_le_bytes([
                pixel[channel * 2],
                pixel[channel * 2 + 1],
            ]))
            .to_f32()
        });
        assert!(
            [red, green, blue, alpha]
                .iter()
                .all(|value| value.is_finite())
        );
        assert!((0.0..=1.0).contains(&alpha));
        // Premultiplied color never exceeds alpha for SDR content.
        assert!(red.max(green).max(blue) <= alpha + 1e-2);
    }
}

#[test]
fn cancellation_stops_before_the_next_chunk() {
    let (width, height) = (4_096_u32, 64_u32);
    let png = encode_png(
        width,
        height,
        &vec![200; usize_from_u32(width * height) * 4],
    );
    let mut checks = 0;
    let mut writes = 0;
    let result = decode_bytes_to_stream(
        &png,
        limits(),
        Rendition::Hdr,
        16_384,
        &mut || {
            checks += 1;
            checks > 3
        },
        &mut |_| {
            writes += 1;
            Ok(())
        },
    );
    assert_eq!(result.unwrap_err(), CANCELLED);
    // One check before decoding, then one before each of two written chunks.
    assert_eq!(writes, 2);

    let mut writes = 0;
    let result = decode_bytes_to_stream(
        &png,
        limits(),
        Rendition::Hdr,
        16_384,
        &mut || true,
        &mut |_| {
            writes += 1;
            Ok(())
        },
    );
    assert_eq!(result.unwrap_err(), CANCELLED);
    assert_eq!(writes, 0);
}

#[test]
fn write_errors_and_bad_input_are_reported() {
    let png = encode_png(2, 2, &[255; 16]);
    let result = decode_bytes_to_stream(
        &png,
        limits(),
        Rendition::Hdr,
        16_384,
        &mut || false,
        &mut |_| Err("pipe closed".to_owned()),
    );
    assert_eq!(result.unwrap_err(), "pipe closed");
    assert!(stream(b"not an image", 16_384).0.is_err());
    assert!(stream(&png, 0).0.is_err());
}

fn assert_near(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-9, "{actual} != {expected}");
}

#[test]
fn view_fit_letterboxes_without_cropping() {
    let view = ViewState::fit(4_000, 2_000, 1_000, 1_000);
    assert_near(view.scale(), 0.25);
    assert_eq!(view.center(), (2_000.0, 1_000.0));
    assert!(view.is_fit());
    assert!(!view.is_one_to_one());
}

#[test]
fn view_one_to_one_snaps_pixel_centers() {
    for (viewport, expected) in [(1_023, (2_000.5, 1_500.5)), (1_024, (2_000.0, 1_500.0))] {
        let mut view = ViewState::fit(4_000, 3_000, viewport, viewport);
        view.set_one_to_one();
        assert!(view.is_one_to_one());
        assert_eq!(view.center(), expected, "{viewport}");
    }
}

#[test]
fn view_cursor_zoom_preserves_the_image_point() {
    let mut view = ViewState::fit(1_000, 1_000, 1_000, 1_000);
    assert!(!view.zoom_at(750.0, 500.0, 2.0));
    assert_near(view.scale(), 2.0);
    assert_eq!(view.center(), (625.0, 500.0));
    assert!(!view.is_fit());
    assert!(!view.zoom_at(0.0, 0.0, f64::NAN));
    assert!(!view.zoom_at(0.0, 0.0, 0.0));
}

#[test]
fn view_zoom_out_stops_at_fit() {
    let mut view = ViewState::fit(3_000, 2_000, 1_000, 1_000);
    view.set_one_to_one();
    for _ in 0..4 {
        view.zoom_at(500.0, 500.0, 0.8);
    }
    assert_near(view.scale(), 0.4096);
    assert!(view.zoom_at(500.0, 500.0, 0.8));
    assert_near(view.scale(), 1.0 / 3.0);
    assert_eq!(view.center(), (1_500.0, 1_000.0));
    assert!(view.is_fit());
}

#[test]
fn view_pan_clamps_and_viewport_refits() {
    let mut view = ViewState::fit(4_000, 3_000, 1_024, 1_024);
    view.set_one_to_one();
    view.pan_by(-0.3, 0.0);
    assert_eq!(view.center(), (2_000.0, 1_500.0));
    for _ in 0..3 {
        view.pan_by(-0.3, 0.0);
    }
    assert_eq!(view.center(), (2_001.0, 1_500.0));
    view.pan_by(-1e9, 1e9);
    assert_eq!(view.center(), (4_000.0 - 512.0, 512.0));
    view.pan_by(f64::INFINITY, 0.0);
    assert_eq!(view.center(), (4_000.0 - 512.0, 512.0));

    view.set_fit();
    view.set_viewport(2_000, 3_000);
    assert_near(view.scale(), 0.5);
    assert_eq!(view.center(), (2_000.0, 1_500.0));
}

#[test]
fn viewer_shaders_parse_and_validate_without_optional_capabilities() {
    for source in [VIEWER_SHADER, MIPMAP_SHADER, FINALIZE_SHADER] {
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap();
    }
}

fn shader_struct(source: &str, name: &str) -> (Vec<(String, u32)>, u32) {
    let module = naga::front::wgsl::parse_str(source).unwrap();
    let (_, ty) = module
        .types
        .iter()
        .find(|(_, ty)| ty.name.as_deref() == Some(name))
        .unwrap();
    let naga::TypeInner::Struct { members, span } = &ty.inner else {
        panic!("{name} is a struct");
    };
    (
        members
            .iter()
            .map(|member| (member.name.clone().unwrap(), member.offset))
            .collect(),
        *span,
    )
}

#[test]
fn uniform_words_match_the_shader_struct() {
    let (members, span) = shader_struct(VIEWER_SHADER, "ViewerParams");
    assert_eq!(usize_from_u32(span), UNIFORM_WORDS * 4);
    assert_eq!(uniform_bytes(), u64::from(span));
    let names = members
        .iter()
        .map(|(name, _)| name.as_str())
        .collect::<Vec<_>>();
    assert_eq!(
        names,
        [
            "viewport_width",
            "viewport_height",
            "image_width",
            "image_height",
            "view_center_x",
            "view_center_y",
            "view_scale",
            "exposure_scale",
            "effective_source_peak_nits",
            "output_peak_nits",
            "effective_source_peak_pq",
            "output_peak_pq",
            "background_mode",
            "encode_srgb",
            "reserved_0",
            "reserved_1",
        ]
    );
    for (index, (_, offset)) in members.iter().enumerate() {
        assert_eq!(usize_from_u32(*offset), index * 4);
    }
}

#[test]
fn finalize_uniform_words_match_the_shader_struct() {
    let (members, span) = shader_struct(FINALIZE_SHADER, "FinalizeParams");
    assert_eq!(usize_from_u32(span), FINALIZE_UNIFORM_WORDS * 4);
    assert_eq!(finalize_uniform_bytes(), u64::from(span));
    let expected = [
        ("src_width", 0),
        ("src_height", 1),
        ("dst_width", 2),
        ("dst_height", 3),
        ("orientation", 4),
        ("transfer", 5),
        ("gamma", 6),
        ("linear_scale", 7),
        ("premultiplied_source", 8),
        ("sanitize_non_finite", 9),
        ("apply_matrix", 10),
        ("use_code_tables", 11),
        ("matrix_row_0", 12),
        ("matrix_row_1", 16),
        ("matrix_row_2", 20),
        ("transfer_table", FINALIZE_HEADER_WORDS),
        (
            "alpha_table",
            FINALIZE_HEADER_WORDS + FINALIZE_TABLE_ENTRIES,
        ),
    ];
    let actual = members
        .iter()
        .map(|(name, offset)| (name.as_str(), usize_from_u32(*offset) / 4))
        .collect::<Vec<_>>();
    assert_eq!(actual, expected);

    // The words land where the shader reads them.
    let params = sample_params();
    let words = FinalizeUniforms {
        params,
        destination: (256, 192),
        code_tables: true,
    }
    .to_words();
    assert_eq!(words.len(), FINALIZE_UNIFORM_WORDS);
    assert_eq!(
        words[..6],
        [192, 256, 256, 192, 6, GpuTransfer::Gamma(2.2).code()]
    );
    assert_eq!(f32::from_bits(words[6]), 2.2);
    assert_eq!(f32::from_bits(words[7]), 1.5);
    assert_eq!(words[8..12], [1, 1, 1, 1]);
    assert_eq!(f32::from_bits(words[16 + 1]), params.matrix[1][1]);
    assert_eq!(words[19], 0);
    let table = params.transfer.linear_u8_table();
    assert_eq!(
        f32::from_bits(words[FINALIZE_HEADER_WORDS + 200]),
        table[200]
    );
    let alpha = &words[FINALIZE_HEADER_WORDS + FINALIZE_TABLE_ENTRIES..];
    assert_eq!(f32::from_bits(alpha[0]), 0.0);
    assert_eq!(f32::from_bits(alpha[51]), 0.2);
    assert_eq!(f32::from_bits(alpha[255]), 1.0);
}

#[test]
fn uniforms_follow_the_desktop_sdr_peak_and_target_encoding() {
    let meta = DecodedMeta {
        source_peak_nits: 1_000.0,
        ..sample_meta()
    };
    let view = ViewState::fit(meta.logical_width, meta.logical_height, 800, 600);
    let words = ViewerUniforms::new(
        &meta,
        &view,
        (800, 600),
        1.0,
        Background::White,
        wgpu::TextureFormat::Bgra8Unorm,
    )
    .to_words();
    assert_eq!(f32::from_bits(words[7]), 2.0);
    assert_eq!(f32::from_bits(words[8]), 2_000.0);
    assert_eq!(f32::from_bits(words[9]), HDR_REFERENCE_WHITE_NITS);
    assert_eq!(words[12], Background::White.as_u32());
    assert_eq!(words[13], 1);
    let dark = ViewerUniforms::new(
        &meta,
        &view,
        (800, 600),
        -MAX_EXPOSURE_STOPS,
        Background::Black,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    )
    .to_words();
    // The tone mapper never maps from below the output white.
    assert_eq!(f32::from_bits(dark[8]), HDR_REFERENCE_WHITE_NITS);
    assert_eq!(dark[13], 0);
}

#[test]
fn mip_chain_bytes_count_every_level() {
    assert_eq!(mip_chain_bytes(1, 1, 1), 8);
    assert_eq!(mip_chain_bytes(2, 2, 2), 4 * 8 + 8);
    assert_eq!(mip_chain_bytes(5, 3, 3), (15 + 2 + 1) * 8);
    // A 4K image: 66.4 MB for level 0 plus about a third more.
    let total = mip_chain_bytes(3_840, 2_160, 12);
    assert!(total > 3_840 * 2_160 * 8 && total < 3_840 * 2_160 * 8 * 4 / 3 + 64);
}

/// A PNG whose inflated `kind` chunk would allocate 70 MiB inside `png`.
fn png_with_inflated_chunk(kind: [u8; 4], prefix: &[u8]) -> Vec<u8> {
    let mut zlib = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::best());
    let block = vec![0_u8; 64 * 1024];
    for _ in 0..(70 * 1024 / 64) {
        zlib.write_all(&block).unwrap();
    }
    let mut payload = prefix.to_vec();
    payload.extend_from_slice(&zlib.finish().unwrap());
    encode_png_typed(
        1,
        1,
        png::ColorType::Rgb,
        png::BitDepth::Eight,
        &[128, 64, 32],
        &[(kind, payload)],
    )
}

#[test]
fn png_inflated_icc_and_xmp_chunks_are_rejected_before_png_allocates() {
    let limits = DecodeLimits {
        memory_ceiling_bytes: 88 * 1024 * 1024,
    };
    for (kind, prefix) in [
        (*b"iCCP", b"huge\0\0".as_slice()),
        (*b"iTXt", b"XML:com.adobe.xmp\0\x01\x00\0\0".as_slice()),
    ] {
        let png = png_with_inflated_chunk(kind, prefix);
        let err = crate::decode::decode_memory(&png, limits)
            .expect_err("a 70 MiB inflated chunk must be rejected before png allocates");
        assert!(
            matches!(err, crate::decode::DecodeError::DecoderMemoryLimit { .. }),
            "expected DecoderMemoryLimit, got {err:?}"
        );
        // The worker's raw RGBA8 path decodes through the same guard.
        let mut writes = 0;
        let streamed = decode_bytes_to_stream(
            &png,
            limits,
            Rendition::Hdr,
            16_384,
            &mut || false,
            &mut |_| {
                writes += 1;
                Ok(())
            },
        );
        assert_eq!(streamed.unwrap_err(), err.to_string());
        assert_eq!(writes, 0);
    }
    // The checked-in bench bombs, when present, take the same path.
    for name in ["bomb_70m_iccp.png", "bomb_70m_itxt.png"] {
        let path = std::path::Path::new(BENCH_FIXTURES).join(name);
        if let Ok(png) = std::fs::read(&path) {
            let result = decode_bytes_to_stream(
                &png,
                limits,
                Rendition::Hdr,
                16_384,
                &mut || false,
                &mut |_| Ok(()),
            );
            assert!(result.is_err(), "{name} must be rejected");
        }
    }
}

const BENCH_FIXTURES: &str = "/tmp/candela-bench-fixtures";

#[cfg(not(target_arch = "wasm32"))]
mod gpu {
    use super::*;

    fn request_device() -> (wgpu::Device, wgpu::Queue) {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .expect("zenith viewer GPU test requires a native GPU adapter");
        // Default limits and no optional features, like a WebGPU host.
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).unwrap()
    }

    fn uniform_image(rgba: [f32; 4]) -> (DecodedMeta, Vec<u8>) {
        let meta = DecodedMeta {
            logical_width: 2,
            logical_height: 2,
            upload_width: 2,
            upload_height: 2,
            source_peak_nits: HDR_REFERENCE_WHITE_NITS,
            hdr_source: false,
            ..sample_meta()
        };
        let pixel: [u8; 8] =
            bytemuck::cast(rgba.map(|value| half::f16::from_f32(value).to_bits().to_le()));
        (meta, pixel.repeat(4))
    }

    /// Uploads tightly packed `pixels` into whatever texture the renderer
    /// hands out, like the Zenith host's blob upload.
    fn write_pixels(
        pixels: &[u8],
    ) -> impl FnOnce(&wgpu::Queue, &wgpu::Texture, u32, u32, u32) -> Result<(), String> + '_ {
        move |queue, texture, width, height, bytes_per_row| {
            queue.write_texture(
                texture.as_image_copy(),
                pixels,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(height),
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
            Ok(())
        }
    }

    /// Copies a texture region out, returning tightly packed rows.
    fn readback(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        mip_level: u32,
        (width, height): (u32, u32),
        bytes_per_pixel: u32,
    ) -> Vec<u8> {
        let row_bytes = width * bytes_per_pixel;
        let padded = row_bytes.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("zenith viewer test readback"),
            size: u64::from(padded) * u64::from(height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([encoder.finish()]);
        let (sender, receiver) = std::sync::mpsc::channel();
        buffer.map_async(wgpu::MapMode::Read, .., move |result| {
            sender.send(result).unwrap();
        });
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        receiver.recv().unwrap().unwrap();
        let mapped = buffer.get_mapped_range(..).unwrap();
        mapped
            .chunks(usize_from_u32(padded))
            .flat_map(|row| &row[..usize_from_u32(row_bytes)])
            .copied()
            .collect()
    }

    fn render_sized(
        renderer: &mut ImageRenderer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        (width, height): (u32, u32),
    ) -> Vec<u8> {
        renderer.set_format(format);
        renderer.set_viewport(width, height);
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("zenith viewer test target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        renderer.record_pass(
            &mut encoder,
            &target.create_view(&wgpu::TextureViewDescriptor::default()),
        );
        queue.submit([encoder.finish()]);
        readback(device, queue, &target, 0, (width, height), 4)
    }

    fn render(
        renderer: &mut ImageRenderer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
    ) -> Vec<[u8; 4]> {
        render_sized(renderer, device, queue, format, (4, 4))
            .as_chunks::<4>()
            .0
            .to_vec()
    }

    fn install(renderer: &mut ImageRenderer, rgba: [f32; 4]) {
        let (meta, pixels) = uniform_image(rgba);
        renderer
            .install_image_with(meta, false, write_pixels(&pixels))
            .unwrap();
    }

    fn assert_channels_near(pixels: &[[u8; 4]], expected: u8) {
        for pixel in pixels {
            for &channel in &pixel[..3] {
                assert!(
                    channel.abs_diff(expected) <= 1,
                    "{pixel:?} differs from {expected}"
                );
            }
            assert_eq!(pixel[3], 255);
        }
    }

    #[test]
    #[ignore = "requires a native GPU adapter for viewer readback"]
    fn renderer_draws_sdr_with_background_and_encodes_per_target() {
        let (device, queue) = request_device();
        let mut renderer = ImageRenderer::new(
            device.clone(),
            queue.clone(),
            wgpu::TextureFormat::Rgba8Unorm,
        );
        // The empty state clears to its grey, sRGB encoded: 0.012 -> 0.1121.
        assert!(!renderer.has_image());
        let empty = render(
            &mut renderer,
            &device,
            &queue,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        assert_channels_near(&empty, 29);

        // Linear 0.18 encodes to 0.4614, 117.7 of 255, with 8-bit dither.
        install(&mut renderer, [0.18, 0.18, 0.18, 1.0]);
        assert!(renderer.has_image());
        assert!(renderer.view().unwrap().is_fit());
        let gray = render(
            &mut renderer,
            &device,
            &queue,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        assert_channels_near(&gray, 118);
        let srgb = render(
            &mut renderer,
            &device,
            &queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        );
        assert_channels_near(&srgb, 118);

        // One stop of exposure doubles linear light: 0.36 encodes to 0.6343.
        renderer.adjust_exposure(1.0);
        let exposed = render(
            &mut renderer,
            &device,
            &queue,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        assert_channels_near(&exposed, 162);
        renderer.set_exposure(f32::NAN);
        assert_eq!(renderer.exposure_stops(), 0.0);

        // Transparent pixels show the background.
        install(&mut renderer, [0.0; 4]);
        renderer.set_background(Background::White);
        let white = render(
            &mut renderer,
            &device,
            &queue,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        assert_channels_near(&white, 255);

        // A failed upload keeps the installed image.
        let (meta, _) = uniform_image([1.0; 4]);
        let failed = renderer.install_image_with(meta, false, |_, _, _, _, _| Err("lost"));
        assert_eq!(failed, Err("lost"));
        let kept = render(
            &mut renderer,
            &device,
            &queue,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        assert_channels_near(&kept, 255);

        renderer.clear_image();
        assert!(renderer.image_meta().is_none());
    }

    #[test]
    #[ignore = "requires a native GPU adapter for viewer readback"]
    fn gpu_images_prepare_install_and_take_without_disturbing_the_view() {
        let (device, queue) = request_device();
        let mut renderer = ImageRenderer::new(
            device.clone(),
            queue.clone(),
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let (small_meta, small_pixels) = uniform_image([0.18, 0.18, 0.18, 1.0]);
        let small = renderer
            .prepare_image_with(small_meta.clone(), write_pixels(&small_pixels))
            .unwrap()
            .unwrap();
        assert_eq!(small.meta(), &small_meta);
        assert_eq!(small.vram_bytes(), 4 * 8 + 8);
        // Preparing never installs.
        assert!(!renderer.has_image());
        assert!(renderer.install_prepared(small, false).is_none());
        assert_eq!(renderer.image_meta(), Some(&small_meta));

        let (width, height) = (4, 4);
        let big_meta = DecodedMeta {
            logical_width: width,
            logical_height: height,
            upload_width: width,
            upload_height: height,
            ..small_meta.clone()
        };
        let big_pixels = vec![0; 4 * 4 * 8];
        let big = renderer
            .prepare_image_with(big_meta.clone(), write_pixels(&big_pixels))
            .unwrap()
            .unwrap();
        assert_eq!(big.vram_bytes(), (16 + 4 + 1) * 8);
        // The displayed image stays until the prepared one is installed.
        assert_eq!(renderer.image_meta(), Some(&small_meta));
        let previous = renderer.install_prepared(big, true).unwrap();
        assert_eq!(previous.meta(), &small_meta);
        assert_eq!(renderer.image_meta(), Some(&big_meta));
        assert!(renderer.view().unwrap().is_fit());

        // A cached image installs again with its view preserved for the
        // same logical size.
        renderer.view_mut().unwrap().set_one_to_one();
        let again = renderer
            .prepare_image_with(big_meta.clone(), write_pixels(&big_pixels))
            .unwrap()
            .unwrap();
        let replaced = renderer.install_prepared(again, true).unwrap();
        assert_eq!(replaced.meta(), &big_meta);
        assert!(renderer.view().unwrap().is_one_to_one());
        renderer.install_prepared(previous, true);
        assert!(renderer.view().unwrap().is_fit());

        let taken = renderer.take_image().unwrap();
        assert_eq!(taken.meta(), &small_meta);
        assert!(!renderer.has_image() && renderer.take_image().is_none());

        // Rejected meta never calls the upload.
        let empty = DecodedMeta {
            upload_width: 0,
            ..small_meta
        };
        let prepared = renderer
            .prepare_image_with(empty, |_, _, _, _, _| -> Result<(), String> {
                panic!("the upload must not run for rejected meta")
            })
            .unwrap();
        assert!(prepared.is_none());
        let failed = renderer.prepare_image_with(big_meta, |_, _, _, _, _| Err::<(), _>("lost"));
        assert_eq!(failed.err(), Some("lost"));
    }

    #[test]
    #[ignore = "requires a native GPU adapter for viewer readback"]
    fn validate_meta_checks_raw_source_sizes_against_the_device() {
        let (device, queue) = request_device();
        let renderer = ImageRenderer::new(device.clone(), queue, wgpu::TextureFormat::Rgba8Unorm);
        let limit = device.limits().max_texture_dimension_2d;
        let params = GpuFinalizeParams {
            src_width: limit + 1,
            src_height: 1,
            orientation: 6,
            ..sample_params()
        };
        let meta = DecodedMeta {
            upload_width: 1,
            upload_height: limit + 1,
            pixel_format: StreamPixelFormat::RawRgba8(params),
            ..sample_meta()
        };
        assert!(renderer.validate_meta(&meta).is_err());
        let fits = DecodedMeta {
            upload_width: 1,
            upload_height: limit,
            pixel_format: StreamPixelFormat::RawRgba8(GpuFinalizeParams {
                src_width: limit,
                ..params
            }),
            ..sample_meta()
        };
        assert!(renderer.validate_meta(&fits).is_ok());
    }

    #[test]
    #[ignore = "requires a native GPU adapter for viewer readback"]
    fn odd_sized_mip_chain_preserves_asymmetric_rgb_and_alpha() {
        let (device, queue) = request_device();
        let mut renderer = ImageRenderer::new(
            device.clone(),
            queue.clone(),
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let encode_px = |rgba: [f32; 4]| -> [u8; 8] {
            bytemuck::cast(rgba.map(|v| half::f16::from_f32(v).to_bits().to_le()))
        };
        let install_rgba16f = |renderer: &mut ImageRenderer, width, height, pixels: &[u8]| {
            let meta = DecodedMeta {
                logical_width: width,
                logical_height: height,
                upload_width: width,
                upload_height: height,
                source_peak_nits: HDR_REFERENCE_WHITE_NITS,
                hdr_source: false,
                ..sample_meta()
            };
            renderer
                .install_image_with(meta, false, write_pixels(pixels))
                .unwrap();
        };
        let mip1 = |renderer: &ImageRenderer, size| -> Vec<[f32; 4]> {
            let texture = &renderer.image.as_ref().unwrap().image.texture;
            readback(&device, &queue, texture, 1, size, 8)
                .as_chunks::<8>()
                .0
                .iter()
                .map(|px| [0, 2, 4, 6].map(|offset| f16_bits_to_f32(px[offset], px[offset + 1])))
                .collect()
        };

        // 3x3 with an opaque white center and 8 transparent surrounding pixels:
        // exact coverage-weighted box filtering yields 1/9 in all channels.
        let mut pixels_3x3 = Vec::with_capacity(9 * 8);
        for y in 0..3 {
            for x in 0..3 {
                let rgba = if (x, y) == (1, 1) { [1.0; 4] } else { [0.0; 4] };
                pixels_3x3.extend_from_slice(&encode_px(rgba));
            }
        }
        install_rgba16f(&mut renderer, 3, 3, &pixels_3x3);
        let mip_1x1 = mip1(&renderer, (1, 1));
        for (c, &actual) in mip_1x1[0].iter().enumerate() {
            assert!(
                (actual - 1.0 / 9.0).abs() < 0.005,
                "3x3->1x1 channel {c}: got {actual}, expected 1/9"
            );
        }

        // 5x3 asymmetric RGB/alpha test -> mip 1 is 2x1: far bottom-right pixel
        // (4, 2) must contribute exact area weight (2/5)*(1/3) = 2/15 to dst (1, 0).
        let mut pixels_5x3 = Vec::with_capacity(15 * 8);
        for y in 0..3 {
            for x in 0..5 {
                let rgba = if (x, y) == (4, 2) {
                    [1.0, 0.0, 0.0, 1.0]
                } else {
                    [0.0; 4]
                };
                pixels_5x3.extend_from_slice(&encode_px(rgba));
            }
        }
        install_rgba16f(&mut renderer, 5, 3, &pixels_5x3);
        let mip_2x1 = mip1(&renderer, (2, 1));
        assert_eq!(mip_2x1[0], [0.0; 4]);
        assert!(
            (mip_2x1[1][0] - 2.0 / 15.0).abs() < 0.005,
            "5x3->2x1 red: got {}, expected 2/15",
            mip_2x1[1][0]
        );
        assert!(
            (mip_2x1[1][3] - 2.0 / 15.0).abs() < 0.005,
            "5x3->2x1 alpha: got {}, expected 2/15",
            mip_2x1[1][3]
        );
    }

    fn fnv1a(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        })
    }

    /// Distance between two f16 values in units in the last place.
    fn ulps(a: u16, b: u16) -> u32 {
        let ordered = |bits: u16| {
            if bits & 0x8000 == 0 {
                i32::from(bits)
            } else {
                -i32::from(bits & 0x7FFF)
            }
        };
        ordered(a).abs_diff(ordered(b))
    }

    struct Parity {
        mismatches: usize,
        max_ulps: u32,
        min: f32,
        max: f32,
    }

    fn compare_rgba16f(gpu: &[u8], cpu: &[u8]) -> Parity {
        assert_eq!(gpu.len(), cpu.len());
        let mut parity = Parity {
            mismatches: 0,
            max_ulps: 0,
            min: f32::INFINITY,
            max: f32::NEG_INFINITY,
        };
        for (gpu, cpu) in gpu.as_chunks::<2>().0.iter().zip(cpu.as_chunks::<2>().0) {
            let (gpu, cpu) = (u16::from_le_bytes(*gpu), u16::from_le_bytes(*cpu));
            if gpu != cpu {
                parity.mismatches += 1;
                parity.max_ulps = parity.max_ulps.max(ulps(gpu, cpu));
            }
            let value = half::f16::from_bits(cpu).to_f32();
            parity.min = parity.min.min(value);
            parity.max = parity.max.max(value);
        }
        parity
    }

    /// Streams `bytes`, finalizes on the GPU, and compares canonical mip 0 and
    /// the rendered viewer output with the CPU-finalized canonical image.
    /// Returns whether the stream was raw.
    fn assert_gpu_parity(
        renderer: &mut ImageRenderer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        name: &str,
        bytes: &[u8],
        limits: DecodeLimits,
    ) -> bool {
        let decoded = decode_memory_with_rendition(bytes, limits, Rendition::Hdr).unwrap();
        let mut chunks = Vec::new();
        let meta = decode_bytes_to_stream(
            bytes,
            limits,
            Rendition::Hdr,
            device.limits().max_texture_dimension_2d,
            &mut || false,
            &mut |chunk| {
                chunks.push(chunk.to_vec());
                Ok(())
            },
        )
        .unwrap();
        let pixels = split_stream(&meta, &Stream { chunks });
        let size = (meta.upload_width, meta.upload_height);
        assert_eq!(size, decoded.store.dimensions(), "{name}");
        let cpu_rows = store_rows(&decoded.store);
        let image = renderer
            .prepare_image_with(meta.clone(), write_pixels(&pixels))
            .unwrap()
            .unwrap();
        let gpu_rows = readback(device, queue, &image.texture, 0, size, 8);
        let parity = compare_rgba16f(&gpu_rows, &cpu_rows);
        let histogram_equal = meta.histogram == decoded.histogram;
        #[expect(clippy::cast_possible_truncation)]
        let peak_equal = meta.source_peak_nits.to_bits()
            == (decoded.source_peak.nits() as f32).to_bits()
            && meta.hdr_source == decoded.hdr_source;

        renderer.install_prepared(image, false);
        let gpu_render = render_sized(
            renderer,
            device,
            queue,
            wgpu::TextureFormat::Rgba8Unorm,
            (256, 192),
        );
        let canonical = DecodedMeta {
            pixel_format: StreamPixelFormat::CanonicalRgba16F,
            ..meta.clone()
        };
        renderer
            .install_image_with(canonical, false, write_pixels(&cpu_rows))
            .unwrap();
        let cpu_render = render_sized(
            renderer,
            device,
            queue,
            wgpu::TextureFormat::Rgba8Unorm,
            (256, 192),
        );
        let render_diff = gpu_render
            .iter()
            .zip(&cpu_render)
            .map(|(gpu, cpu)| gpu.abs_diff(*cpu))
            .max()
            .unwrap_or(0);
        let format = match meta.pixel_format {
            StreamPixelFormat::CanonicalRgba16F => "canonical",
            StreamPixelFormat::RawRgba8(_) => "raw-rgba8",
            StreamPixelFormat::RawLinearRgba16F(_) => "raw-rgba16f",
        };
        println!(
            "{name:<22} {format:<11} {}x{} stream={}B mip0 fnv gpu={:016x} cpu={:016x} \
             mismatches={} max_ulps={} min={:.6} max={:.3} render fnv gpu={:016x} cpu={:016x} \
             max_diff={render_diff} histogram_equal={histogram_equal} peak={}nits/{} equal={peak_equal}",
            size.0,
            size.1,
            meta.pixel_bytes(),
            fnv1a(&gpu_rows),
            fnv1a(&cpu_rows),
            parity.mismatches,
            parity.max_ulps,
            parity.min,
            parity.max,
            fnv1a(&gpu_render),
            fnv1a(&cpu_render),
            meta.source_peak_nits,
            meta.hdr_source,
        );
        assert_eq!(
            parity.mismatches, 0,
            "{name}: GPU mip 0 differs from the CPU"
        );
        assert_eq!(render_diff, 0, "{name}: rendered output differs");
        assert!(histogram_equal && peak_equal, "{name}: statistics differ");
        meta.pixel_format != StreamPixelFormat::CanonicalRgba16F
    }

    /// Synthetic raw-stream sources: every 8-bit PNG layout and orientation,
    /// a gamma PNG, a JPEG, and HALF EXRs with awkward values, block orders,
    /// luma only, and P3 primaries with a 400-nit white.
    fn synthetic_raw_cases() -> Vec<(String, Vec<u8>)> {
        use exr::meta::attribute::Chromaticities;
        use exr::prelude::{Compression, Encoding, LineOrder, Vec2};
        use exr_fixtures::*;

        let (width, height) = (61_u32, 37_u32);
        let pixels = usize_from_u32(width * height);
        let mut cases = Vec::new();
        for (name, color, channels) in [
            ("png gray", png::ColorType::Grayscale, 1),
            ("png gray+alpha", png::ColorType::GrayscaleAlpha, 2),
            ("png rgb", png::ColorType::Rgb, 3),
            ("png rgba", png::ColorType::Rgba, 4),
        ] {
            let png = encode_png_typed(
                width,
                height,
                color,
                png::BitDepth::Eight,
                &pattern(pixels * channels),
                &[],
            );
            cases.push((name.to_owned(), png));
        }
        for orientation in 1..=8 {
            let png = encode_png_typed(
                width,
                height,
                png::ColorType::Rgba,
                png::BitDepth::Eight,
                &pattern(pixels * 4),
                &[(*b"eXIf", exif_orientation(orientation))],
            );
            cases.push((format!("png orientation {orientation}"), png));
        }
        // A gamma 2.2 PNG takes the table for a non-sRGB transfer.
        let gamma = 45_455_u32.to_be_bytes().to_vec();
        cases.push((
            "png gAMA 2.2".to_owned(),
            encode_png_typed(
                width,
                height,
                png::ColorType::Rgb,
                png::BitDepth::Eight,
                &pattern(pixels * 3),
                &[(*b"gAMA", gamma)],
            ),
        ));
        cases.push((
            "jpeg".to_owned(),
            encode_solid_jpeg(5, 3, &jpeg_colors(15), &[]),
        ));
        let (exr_width, exr_height) = (40, 33);
        let bright = ramp(exr_width * exr_height, 0.37);
        cases.push((
            "exr special rgba".to_owned(),
            write(&image(
                (exr_width, exr_height),
                special_rgba(exr_width, exr_height),
                Encoding::UNCOMPRESSED,
            )),
        ));
        cases.push((
            "exr zip decreasing".to_owned(),
            write(&image(
                (exr_width, exr_height),
                special_rgba(exr_width, exr_height),
                Encoding {
                    compression: Compression::ZIP16,
                    line_order: LineOrder::Decreasing,
                    ..Encoding::UNCOMPRESSED
                },
            )),
        ));
        cases.push((
            "exr luma".to_owned(),
            write(&image(
                (exr_width, exr_height),
                vec![half("Y", &bright)],
                Encoding::UNCOMPRESSED,
            )),
        ));
        let mut p3 = image(
            (exr_width, exr_height),
            special_rgba(exr_width, exr_height),
            Encoding::UNCOMPRESSED,
        );
        p3.attributes.chromaticities = Some(Chromaticities {
            red: Vec2(0.680, 0.320),
            green: Vec2(0.265, 0.690),
            blue: Vec2(0.150, 0.060),
            white: Vec2(0.3127, 0.3290),
        });
        p3.layer_data.attributes.white_luminance = Some(400.0);
        cases.push(("exr P3 400 nits".to_owned(), write(&p3)));
        cases
    }

    #[test]
    #[ignore = "requires a native GPU adapter for viewer readback"]
    fn gpu_finalize_matches_cpu_finalize_bit_for_bit() {
        let (device, queue) = request_device();
        let mut renderer = ImageRenderer::new(
            device.clone(),
            queue.clone(),
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let cases = synthetic_raw_cases();
        for (name, bytes) in &cases {
            assert!(
                assert_gpu_parity(&mut renderer, &device, &queue, name, bytes, limits()),
                "{name} streams raw"
            );
        }

        // The real benchmark fixtures, when present.
        let fixture_limits = DecodeLimits::from_memory_ceiling_mib(2_048);
        for name in [
            "photo_4k.png",
            "photo_4k.jpg",
            "photo_2k.jxl",
            "photo_4k.jxl",
            "test_pattern-PQ.jxl",
            "hdr_2k.exr",
            "hdr_4k.exr",
        ] {
            let path = std::path::Path::new(BENCH_FIXTURES).join(name);
            let Ok(bytes) = std::fs::read(&path) else {
                println!("{name:<22} skipped: {} is missing", path.display());
                continue;
            };
            let raw =
                assert_gpu_parity(&mut renderer, &device, &queue, name, &bytes, fixture_limits);
            let jxl = std::path::Path::new(name)
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("jxl"));
            assert_eq!(raw, !jxl, "{name} stream format");
        }
    }
}
