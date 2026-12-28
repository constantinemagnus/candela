use std::io::Cursor;

use moxcms::ColorProfile;
use png::{BitDepth, ColorType as PngColorType, Encoder as PngEncoder};

use super::pipeline::{DecodeTarget, finalize_preview};
use super::{
    FILE_READ_CHUNK_BYTES, ImageFormat, decode_file, decode_file_preview,
    decode_file_with_rendition, decode_memory, decode_memory_with_rendition, decode_raw,
    detect_format, fit_dimensions, open_file, read_exact_or_eof, read_remaining_bounded,
};
use crate::color::{HDR_REFERENCE_WHITE_NITS, PQ_PEAK_NITS, SourceDynamicRange, pq_oetf};
use crate::decode::{
    DecodeError, DecodeLimits, DecodedImage, DecodedPreview, GainMapStatus, LinearUnit,
    MAX_FINITE_F16, Rendition, SourceColorEncoding, SvgViewportRenderError,
};
use crate::test_utils::{TestTempDir, fixture_path};

fn limits() -> DecodeLimits {
    DecodeLimits::from_memory_ceiling_mib(64)
}

fn assert_near(actual: f32, expected: f32, tolerance: f32, context: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{context}: expected {expected}, got {actual} (tolerance {tolerance})"
    );
}

fn assert_near_f64(actual: f64, expected: f64, tolerance: f64, context: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{context}: expected {expected}, got {actual} (tolerance {tolerance})"
    );
}

fn coarse_pixel(image: &DecodedImage, x: u32, y: u32) -> [f32; 4] {
    assert_eq!(image.store.coarse_downsample(), 1);
    let (width, _) = image.store.coarse_dimensions();
    let idx = (y as usize * width as usize + x as usize) * 4;
    let slice = image.store.coarse_pixels();
    [slice[idx], slice[idx + 1], slice[idx + 2], slice[idx + 3]]
}

fn canonical_pixel(image: &DecodedImage, x: u32, y: u32) -> [f32; 4] {
    let mut row = [0.0_f32; 4];
    image
        .store
        .read_canonical_row_range_rgba_f32(y, x, &mut row)
        .expect("canonical pixel inside decoded bounds");
    row
}

/// Encodes a simple PNG with optional extra pre-IDAT chunks.
fn encode_png(
    width: u32,
    height: u32,
    color_type: PngColorType,
    bit_depth: BitDepth,
    data: &[u8],
    extra_chunks: &[([u8; 4], Vec<u8>)],
) -> Vec<u8> {
    let mut base = Vec::new();
    {
        let mut encoder = PngEncoder::new(&mut base, width, height);
        encoder.set_color(color_type);
        encoder.set_depth(bit_depth);
        let mut writer = encoder.write_header().expect("valid PNG header");
        writer.write_image_data(data).expect("valid PNG data");
    }
    if extra_chunks.is_empty() {
        return base;
    }
    // Insert extra chunks immediately after IHDR (offset 8 + 4 + 4 + 13 + 4 = 33).
    let insert_at = 33;
    let mut out = Vec::with_capacity(base.len() + 256);
    out.extend_from_slice(&base[..insert_at]);
    for (chunk_type, payload) in extra_chunks {
        write_png_chunk(&mut out, *chunk_type, payload);
    }
    out.extend_from_slice(&base[insert_at..]);
    out
}

fn write_png_chunk(out: &mut Vec<u8>, chunk_type: [u8; 4], payload: &[u8]) {
    let len = u32::try_from(payload.len()).expect("chunk fits u32");
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(&chunk_type);
    out.extend_from_slice(payload);
    let crc = crc32(chunk_type, payload);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn crc32(chunk_type: [u8; 4], payload: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &byte in chunk_type.iter().chain(payload.iter()) {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Wraps `data` in a valid uncompressed zlib stream (stored DEFLATE blocks + Adler-32).
fn zlib_stored(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01];
    let chunks: Vec<&[u8]> = if data.is_empty() {
        vec![&[]]
    } else {
        data.chunks(65_535).collect()
    };
    for (idx, chunk) in chunks.iter().enumerate() {
        let is_final = u8::from(idx + 1 == chunks.len());
        let len = u16::try_from(chunk.len()).expect("chunk <= 65535");
        out.push(is_final);
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(chunk);
    }
    let mut s1 = 1_u32;
    let mut s2 = 0_u32;
    for &b in data {
        s1 = (s1 + u32::from(b)) % 65_521;
        s2 = (s2 + s1) % 65_521;
    }
    out.extend_from_slice(&((s2 << 16) | s1).to_be_bytes());
    out
}

fn write_jpeg_headers(
    out: &mut Vec<u8>,
    components: u8,
    (width, height): (u16, u16),
    app_segments: &[(u8, Vec<u8>)],
) {
    // SOI + Adobe APP14 (transform = 0 -> RGB or CMYK so components decode without
    // YCbCr rounding).
    out.extend_from_slice(&[0xFF, 0xD8, 0xFF, 0xEE, 0x00, 0x0E]);
    out.extend_from_slice(b"Adobe");
    out.extend_from_slice(&[0x00, 0x64, 0x00, 0x00, 0x00, 0x00, 0x00]);
    for (app_marker, payload) in app_segments {
        let len = u16::try_from(payload.len() + 2).expect("APP segment fits u16");
        out.extend_from_slice(&[0xFF, *app_marker]);
        out.extend_from_slice(&len.to_be_bytes());
        out.extend_from_slice(payload);
    }
    // DQT (table 0, all ones) + SOF0 (8-bit, 1x1 sampling).
    out.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
    out.extend_from_slice(&[1_u8; 64]);
    out.extend_from_slice(&[0xFF, 0xC0, 0x00, 8 + 3 * components, 0x08]);
    out.extend_from_slice(&height.to_be_bytes());
    out.extend_from_slice(&width.to_be_bytes());
    out.push(components);
    out.extend((1..=components).flat_map(|id| [id, 0x11, 0x00]));
    // DHT DC table 0 (Annex K luminance DC) + AC table 0 (EOB-only).
    let dc_bits: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
    let dc_vals: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    out.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x1F, 0x00]);
    out.extend_from_slice(&dc_bits);
    out.extend_from_slice(&dc_vals);
    let mut ac_bits = [0_u8; 16];
    ac_bits[0] = 1;
    out.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x14, 0x10]);
    out.extend_from_slice(&ac_bits);
    out.push(0x00);
    // SOS: all components using DC 0 / AC 0.
    out.extend_from_slice(&[0xFF, 0xDA, 0x00, 6 + 2 * components, components]);
    out.extend((1..=components).flat_map(|id| [id, 0x00]));
    out.extend_from_slice(&[0x00, 0x3F, 0x00]);
}

/// Builds a valid baseline 4:4:4 RGB or CMYK JPEG composed of `blocks_x` x
/// `blocks_y` solid-color 8x8 MCUs and optional APP segments.
fn encode_solid_blocks_jpeg<const COMPONENTS: usize>(
    blocks_x: u16,
    blocks_y: u16,
    block_colors: &[[u8; COMPONENTS]],
    app_segments: &[(u8, Vec<u8>)],
) -> Vec<u8> {
    assert_eq!(
        block_colors.len(),
        usize::from(blocks_x) * usize::from(blocks_y)
    );
    let mut out = Vec::new();
    let components = u8::try_from(COMPONENTS).expect("component count fits u8");
    let size = (blocks_x * 8, blocks_y * 8);
    write_jpeg_headers(&mut out, components, size, app_segments);

    let dc_codes: [(u16, u8); 12] = [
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
    let mut bit_buf = 0_u32;
    let mut bit_count = 0_u8;
    let push_bits =
        |bits: u16, len: u8, bit_buf: &mut u32, bit_count: &mut u8, dst: &mut Vec<u8>| {
            *bit_buf = (*bit_buf << len) | u32::from(bits);
            *bit_count += len;
            while *bit_count >= 8 {
                *bit_count -= 8;
                let byte = ((*bit_buf >> *bit_count) & 0xFF) as u8;
                dst.push(byte);
                if byte == 0xFF {
                    dst.push(0x00);
                }
            }
        };
    let mut prev_dc = [0_i32; COMPONENTS];
    for color in block_colors {
        for (c, &sample) in color.iter().enumerate() {
            let dc = (i32::from(sample) - 128) * 8;
            let diff = dc - prev_dc[c];
            prev_dc[c] = dc;
            let abs_diff = diff.unsigned_abs();
            let category = if abs_diff == 0 {
                0_usize
            } else {
                (32 - abs_diff.leading_zeros()) as usize
            };
            let (code, code_len) = dc_codes[category];
            push_bits(code, code_len, &mut bit_buf, &mut bit_count, &mut out);
            if category > 0 {
                let raw = if diff > 0 {
                    diff
                } else {
                    (1_i32 << category) - 1 + diff
                };
                let extra = u16::try_from(raw).expect("JPEG DC extra bits fit u16");
                let cat_bits = u8::try_from(category).expect("JPEG category <= 11");
                push_bits(extra, cat_bits, &mut bit_buf, &mut bit_count, &mut out);
            }
            push_bits(0, 1, &mut bit_buf, &mut bit_count, &mut out);
        }
    }
    if bit_count > 0 {
        let pad = 8 - bit_count;
        push_bits(
            (1_u16 << pad) - 1,
            pad,
            &mut bit_buf,
            &mut bit_count,
            &mut out,
        );
    }
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

/// Builds a minimal little-endian TIFF EXIF payload with `Orientation` and `Make`.
pub(super) fn build_exif_tiff(orientation: u16, make: &str) -> Vec<u8> {
    let mut data = vec![b'I', b'I', 42, 0, 8, 0, 0, 0];
    // IFD0: 2 entries (Make 0x010F, Orientation 0x0112).
    data.extend_from_slice(&2_u16.to_le_bytes());
    let entry_start = data.len();
    data.resize(entry_start + 2 * 12 + 4, 0);
    let make_offset = u32::try_from(data.len()).expect("offset fits u32");
    data.extend_from_slice(make.as_bytes());
    data.push(0);
    let make_len = u32::try_from(make.len() + 1).expect("len fits u32");
    // Entry 0: Make (ASCII = 2)
    data[entry_start..entry_start + 2].copy_from_slice(&0x010F_u16.to_le_bytes());
    data[entry_start + 2..entry_start + 4].copy_from_slice(&2_u16.to_le_bytes());
    data[entry_start + 4..entry_start + 8].copy_from_slice(&make_len.to_le_bytes());
    data[entry_start + 8..entry_start + 12].copy_from_slice(&make_offset.to_le_bytes());
    // Entry 1: Orientation (SHORT = 3, count = 1, inline value)
    let e1 = entry_start + 12;
    data[e1..e1 + 2].copy_from_slice(&0x0112_u16.to_le_bytes());
    data[e1 + 2..e1 + 4].copy_from_slice(&3_u16.to_le_bytes());
    data[e1 + 4..e1 + 8].copy_from_slice(&1_u32.to_le_bytes());
    data[e1 + 8..e1 + 10].copy_from_slice(&orientation.to_le_bytes());
    data
}

#[test]
fn magic_byte_dispatch_overrides_wrong_or_missing_extension_and_preserves_jxl() {
    let png_bytes = encode_png(2, 2, PngColorType::Rgb, BitDepth::Eight, &[255; 12], &[]);
    assert_eq!(detect_format(&png_bytes, None), Some(ImageFormat::Png));

    let dir = TestTempDir::new("xl-view-magic-dispatch");
    let misnamed = dir.path().join("actually_png.jxl");
    let extensionless = dir.path().join("no_extension_file");
    std::fs::write(&misnamed, &png_bytes).expect("write misnamed PNG");
    std::fs::write(&extensionless, &png_bytes).expect("write extensionless PNG");

    for path in [&misnamed, &extensionless] {
        let decoded = decode_file(path, limits()).expect("PNG decodes regardless of extension");
        assert_eq!((decoded.width, decoded.height), (2, 2));
        assert_eq!(decoded.source_dynamic_range, SourceDynamicRange::Sdr);
        let px = coarse_pixel(&decoded, 0, 0);
        assert_near(px[0], 1.0, 1.0e-4, "white R");
        assert_near(px[1], 1.0, 1.0e-4, "white G");
        assert_near(px[2], 1.0, 1.0e-4, "white B");
    }

    // Zero JXL regression: sRGB, PQ, and gain-map fixtures keep exact behavior.
    let srgb_jxl = decode_file(&fixture_path("jxl/pattern-srgb.jxl"), limits()).expect("sRGB JXL");
    assert_eq!(srgb_jxl.source_dynamic_range, SourceDynamicRange::Sdr);
    assert!(!srgb_jxl.hdr_source);

    let pq_jxl = decode_file(&fixture_path("jxl/pattern-pq.jxl"), limits()).expect("PQ JXL");
    assert_eq!(pq_jxl.source_dynamic_range, SourceDynamicRange::Pq);
    assert!(pq_jxl.hdr_source);

    let gm_bytes = std::fs::read(fixture_path("jxl/pattern-gain-map.jxl")).expect("gain map JXL");
    let hdr_rendition =
        decode_memory_with_rendition(&gm_bytes, limits(), Rendition::Hdr).expect("GM HDR");
    assert!(matches!(
        hdr_rendition.gain_map,
        Some(GainMapStatus::Applied { .. })
    ));
    assert!(hdr_rendition.hdr_source);
    let sdr_rendition =
        decode_memory_with_rendition(&gm_bytes, limits(), Rendition::Sdr).expect("GM SDR");
    assert!(matches!(
        sdr_rendition.gain_map,
        Some(GainMapStatus::Available { .. })
    ));
    assert!(!sdr_rendition.hdr_source);
}

#[test]
fn jpeg_exif_orientation_rotates_90_and_270_with_correct_corners() {
    // 16x8 image: left 8x8 block is pure red, right 8x8 block is pure blue.
    let blocks = [[255, 0, 0], [0, 0, 255]];

    let make_app1 = |orientation: u16| {
        let mut payload = b"Exif\0\0".to_vec();
        payload.extend_from_slice(&build_exif_tiff(orientation, "CamCo"));
        (0xE1_u8, payload)
    };

    // Orientation 6 (90° CW): 16x8 -> 8x16; left (red) rotates to top, right (blue) to bottom.
    let jpeg_90 = encode_solid_blocks_jpeg(2, 1, &blocks, &[make_app1(6)]);
    let img_90 = decode_memory(&jpeg_90, limits()).expect("decode 90 CW JPEG");
    assert_eq!((img_90.width, img_90.height), (8, 16));
    assert_eq!(
        img_90
            .metadata
            .exif
            .as_ref()
            .and_then(|e| e.camera_make.as_deref()),
        Some("CamCo")
    );
    let top = coarse_pixel(&img_90, 4, 2);
    let bottom = coarse_pixel(&img_90, 4, 12);
    assert!(top[0] > 0.5 && top[2] < 0.05, "top should be red: {top:?}");
    assert!(
        bottom[2] > 0.7 && bottom[0] < 0.1,
        "bottom should be blue: {bottom:?}"
    );

    // Orientation 8 (270° CW): 16x8 -> 8x16; right (blue) rotates to top, left (red) to bottom.
    let jpeg_270 = encode_solid_blocks_jpeg(2, 1, &blocks, &[make_app1(8)]);
    let img_270 = decode_memory(&jpeg_270, limits()).expect("decode 270 CW JPEG");
    assert_eq!((img_270.width, img_270.height), (8, 16));
    let top = coarse_pixel(&img_270, 4, 2);
    let bottom = coarse_pixel(&img_270, 4, 12);
    assert!(top[2] > 0.7 && top[0] < 0.1, "top should be blue: {top:?}");
    assert!(
        bottom[0] > 0.5 && bottom[2] < 0.05,
        "bottom should be red: {bottom:?}"
    );
}

#[test]
fn display_p3_icc_profile_transforms_primaries_to_linear_bt2020() {
    let p3_icc = ColorProfile::new_display_p3()
        .encode()
        .expect("encode Display P3 ICC");

    // 1. JPEG with APP2 ICC_PROFILE chunk + saturated red (255, 0, 0).
    let mut app2_icc = b"ICC_PROFILE\0".to_vec();
    app2_icc.push(1);
    app2_icc.push(1);
    app2_icc.extend_from_slice(&p3_icc);
    let jpeg_p3 = encode_solid_blocks_jpeg(1, 1, &[[255, 0, 0]], &[(0xE2, app2_icc)]);
    let decoded_p3 = decode_memory(&jpeg_p3, limits()).expect("decode P3 JPEG");
    assert!(matches!(
        decoded_p3.metadata.color_encoding,
        SourceColorEncoding::Icc { .. }
    ));

    // Compare against untagged sRGB JPEG of the same (255, 0, 0).
    let jpeg_srgb = encode_solid_blocks_jpeg(1, 1, &[[255, 0, 0]], &[]);
    let decoded_srgb = decode_memory(&jpeg_srgb, limits()).expect("decode sRGB JPEG");

    let p3_red = coarse_pixel(&decoded_p3, 4, 4);
    let srgb_red = coarse_pixel(&decoded_srgb, 4, 4);
    // Display P3 red in linear BT.2020 has R ~ 0.7538, vs sRGB red R ~ 0.6274.
    assert_near(srgb_red[0], 0.6274, 0.01, "sRGB red in BT.2020");
    assert_near(p3_red[0], 0.7538, 0.015, "Display P3 red in BT.2020");
    assert!(
        p3_red[0] > srgb_red[0] + 0.10,
        "Display P3 red ({p3_red:?}) must exceed sRGB red ({srgb_red:?}) in BT.2020"
    );
}

#[test]
fn hdr_cicp_pq_png_beats_iccp_and_produces_expected_linear_nits() {
    // Encode 1,000-nit BT.2020 white in 16-bit PQ.
    let target_nits = 1_000.0_f32;
    let pq_signal = pq_oetf(target_nits / PQ_PEAK_NITS);
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let code = (pq_signal * 65_535.0).round() as u16;
    let mut pixel_bytes = Vec::with_capacity(4 * 6);
    for _ in 0..4 {
        for _ in 0..3 {
            pixel_bytes.extend_from_slice(&code.to_be_bytes());
        }
    }

    // Include cICP (BT.2020=9, PQ=16, Identity=0, full_range=1), cLLi (1000 nits),
    // mDCv (4000 nits), AND an sRGB iCCP chunk to verify cICP > iCCP precedence
    // and mDCv > cLLi intensity_target precedence.
    let cicp_payload = vec![9_u8, 16, 0, 1];
    let mut clli_payload = Vec::new();
    clli_payload.extend_from_slice(&(1_000_u32 * 10_000).to_be_bytes());
    clli_payload.extend_from_slice(&(400_u32 * 10_000).to_be_bytes());
    let mut mdcv_payload = Vec::with_capacity(24);
    for coord in [
        35_400_u16, 14_600, 8_500, 39_850, 6_550, 2_300, 15_635, 16_450,
    ] {
        mdcv_payload.extend_from_slice(&coord.to_be_bytes());
    }
    mdcv_payload.extend_from_slice(&(4_000_u32 * 10_000).to_be_bytes());
    mdcv_payload.extend_from_slice(&50_u32.to_be_bytes());
    let srgb_icc = ColorProfile::new_srgb().encode().expect("encode sRGB ICC");
    let mut iccp_payload = b"sRGB\0\0".to_vec();
    iccp_payload.extend_from_slice(&zlib_stored(&srgb_icc));

    let png_bytes = encode_png(
        2,
        2,
        PngColorType::Rgb,
        BitDepth::Sixteen,
        &pixel_bytes,
        &[
            (*b"cICP", cicp_payload),
            (*b"cLLI", clli_payload),
            (*b"mDCV", mdcv_payload),
            (*b"iCCP", iccp_payload),
        ],
    );

    let decoded = decode_memory(&png_bytes, limits()).expect("decode PQ cICP PNG");
    assert_eq!(decoded.source_dynamic_range, SourceDynamicRange::Pq);
    assert!(decoded.hdr_source);
    assert_near_f64(
        decoded.intensity_target.expect("intensity target").nits(),
        4_000.0,
        0.5,
        "mDCv intensity target",
    );
    assert!(matches!(
        decoded.metadata.color_encoding,
        SourceColorEncoding::Enumerated { ref transfer_function, .. } if transfer_function == "PQ"
    ));

    let expected_linear = target_nits / HDR_REFERENCE_WHITE_NITS;
    let px = coarse_pixel(&decoded, 0, 0);
    assert_near(px[0], expected_linear, 0.01, "PQ linear R");
    assert_near(px[1], expected_linear, 0.01, "PQ linear G");
    assert_near(px[2], expected_linear, 0.01, "PQ linear B");
    assert_near_f64(
        decoded.source_peak.nits(),
        f64::from(target_nits),
        2.0,
        "PQ source peak nits",
    );
}

#[test]
fn linear_exr_handles_highlights_rec709_conversion_associated_alpha_and_nan_safety() {
    use exr::prelude::{
        Encoding, Image, Layer, LayerAttributes, SpecificChannels, Vec2, WritableImage,
    };

    // 4x1 RGBA f32 OpenEXR (no chromaticities -> Rec.709 default; associated alpha by spec):
    // x=0: bright Rec.709 red (4.0, 0.0, 0.0, 1.0)
    // x=1: associated-alpha 50% white (0.5, 0.5, 0.5, 0.5) -> straight white 1.0, premult 0.5
    // x=2: non-finite (NaN, +Inf, -Inf, 1.0) -> sanitized cleanly
    // x=3: negative out-of-gamut (-0.2, 0.5, 0.5, 1.0) -> preserved finite
    let source_pixels: [(f32, f32, f32, f32); 4] = [
        (4.0, 0.0, 0.0, 1.0),
        (0.5, 0.5, 0.5, 0.5),
        (f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0),
        (-0.2, 0.5, 0.5, 1.0),
    ];
    let channels = SpecificChannels::rgba(|Vec2(x, _y)| source_pixels[x]);
    let layer = Layer::new(
        (4, 1),
        LayerAttributes::named("main"),
        Encoding::UNCOMPRESSED,
        channels,
    );
    let image = Image::from_layer(layer);
    let mut exr_bytes = Vec::new();
    image
        .write()
        .to_buffered(Cursor::new(&mut exr_bytes))
        .expect("encode EXR");

    let decoded = decode_memory(&exr_bytes, limits()).expect("decode EXR");
    assert_eq!((decoded.width, decoded.height), (4, 1));
    assert_eq!(decoded.source_dynamic_range, SourceDynamicRange::Linear);
    assert!(decoded.hdr_source);
    assert!(decoded.store.coarse_pixels().iter().all(|v| v.is_finite()));

    // Pixel 0: Rec.709 red (4, 0, 0) -> BT.2020 (~2.5096, ~0.2764, ~0.0656).
    let p0 = coarse_pixel(&decoded, 0, 0);
    assert_near(p0[0], 4.0 * 0.627_403_9, 1.0e-3, "EXR Rec.709->BT.2020 R");
    assert_near(p0[1], 4.0 * 0.069_097_3, 1.0e-3, "EXR Rec.709->BT.2020 G");
    assert_near(p0[2], 4.0 * 0.016_391_4, 1.0e-3, "EXR Rec.709->BT.2020 B");

    // Pixel 1: EXR associated alpha -> premultiplied coarse preview (0.5) and
    // premultiplied canonical (0.5), NOT double-premultiplied (0.25).
    let p1_coarse = coarse_pixel(&decoded, 1, 0);
    assert_near(p1_coarse[0], 0.5, 1.0e-3, "EXR premult coarse R");
    assert_near(p1_coarse[3], 0.5, 1.0e-3, "EXR premult coarse A");
    let p1_canonical = canonical_pixel(&decoded, 1, 0);
    assert_near(p1_canonical[0], 0.5, 2.0e-3, "EXR premult canonical R");
    assert_near(p1_canonical[3], 0.5, 2.0e-3, "EXR premult canonical A");

    // Pixel 2 & 3: finite canonical samples after NaN/Inf/negative input.
    let p2 = canonical_pixel(&decoded, 2, 0);
    assert!(
        p2.iter().all(|v| v.is_finite()),
        "sanitized pixel 2: {p2:?}"
    );
    let p3 = canonical_pixel(&decoded, 3, 0);
    assert!(p3.iter().all(|v| v.is_finite()), "negative pixel 3: {p3:?}");
}

#[test]
fn radiance_hdr_applies_exposure_and_detects_linear_hdr_highlights() {
    // Radiance RGBE encoding: value = (mantissa / 256) * 2^(exp - 128).
    // Raw (128, 128, 128, 132) = 0.5 * 2^4 = 8.0. With EXPOSURE=2.0 -> radiance = 4.0.
    let mut hdr = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\nEXPOSURE=2.0\n\n-Y 1 +X 2\n".to_vec();
    hdr.extend_from_slice(&[128, 128, 128, 132]); // pixel 0: 8.0 / 2.0 = 4.0
    hdr.extend_from_slice(&[128, 128, 128, 129]); // pixel 1: 1.0 / 2.0 = 0.5

    let decoded = decode_memory(&hdr, limits()).expect("decode Radiance HDR");
    assert_eq!((decoded.width, decoded.height), (2, 1));
    assert_eq!(decoded.source_dynamic_range, SourceDynamicRange::Linear);
    assert!(decoded.hdr_source);

    let p0 = coarse_pixel(&decoded, 0, 0);
    let p1 = coarse_pixel(&decoded, 1, 0);
    assert_near(p0[0], 4.0, 1.0e-3, "HDR pixel 0 R");
    assert_near(p1[0], 0.5, 1.0e-3, "HDR pixel 1 R");
    assert_near_f64(
        decoded.source_peak.nits(),
        4.0 * f64::from(HDR_REFERENCE_WHITE_NITS),
        2.0,
        "HDR peak nits",
    );
}

#[test]
fn webp_decodes_lossless_rgba() {
    // 1. WebP RGBA (lossless).
    let mut webp_bytes = Vec::new();
    let webp_pixels = [255_u8, 255, 255, 128, 0, 0, 0, 255];
    image_webp::WebPEncoder::new(&mut webp_bytes)
        .encode(&webp_pixels, 2, 1, image_webp::ColorType::Rgba8)
        .expect("encode WebP");
    let webp = decode_memory(&webp_bytes, limits()).expect("decode WebP");
    assert_eq!((webp.width, webp.height), (2, 1));
    let wp0_coarse = coarse_pixel(&webp, 0, 0);
    let wp0_canon = canonical_pixel(&webp, 0, 0);
    assert_near(
        wp0_coarse[0],
        128.0 / 255.0,
        2.0e-3,
        "WebP premult coarse R",
    );
    assert_near(
        wp0_coarse[3],
        128.0 / 255.0,
        2.0e-3,
        "WebP premult coarse A",
    );
    assert_near(
        wp0_canon[0],
        128.0 / 255.0,
        3.0e-3,
        "WebP premult canonical R",
    );
}

#[test]
fn tiff_decodes_grayscale_and_alpha_modes() {
    // 2. TIFF grayscale 8-bit.
    let mut tiff_gray_bytes = Vec::new();
    {
        let mut enc = tiff::encoder::TiffEncoder::new(Cursor::new(&mut tiff_gray_bytes))
            .expect("create TIFF encoder");
        enc.write_image::<tiff::encoder::colortype::Gray8>(2, 1, &[255, 0])
            .expect("encode gray TIFF");
    }
    let tiff_gray = decode_memory(&tiff_gray_bytes, limits()).expect("decode gray TIFF");
    assert_eq!((tiff_gray.width, tiff_gray.height), (2, 1));
    assert_near(
        coarse_pixel(&tiff_gray, 0, 0)[0],
        1.0,
        1.0e-4,
        "TIFF gray white",
    );
    assert_near(
        coarse_pixel(&tiff_gray, 1, 0)[0],
        0.0,
        1.0e-4,
        "TIFF gray black",
    );

    // 3. TIFF RGBA with ExtraSamples = 1 (Associated) vs 2 (Unassociated).
    // Pixel: sRGB ~50% premultiplied white (128, 128, 128, 128) vs straight white (255, 255, 255, 128).
    let encode_tiff_rgba = |extra_sample: u16, px: [u8; 4]| {
        let mut bytes = Vec::new();
        let mut enc =
            tiff::encoder::TiffEncoder::new(Cursor::new(&mut bytes)).expect("TIFF encoder");
        let mut img = enc
            .new_image::<tiff::encoder::colortype::RGBA8>(1, 1)
            .expect("TIFF RGBA image");
        img.encoder()
            .write_tag(tiff::tags::Tag::ExtraSamples, &[extra_sample][..])
            .expect("write ExtraSamples");
        img.write_data(&px).expect("write TIFF RGBA data");
        bytes
    };
    let tiff_assoc = decode_memory(&encode_tiff_rgba(1, [128, 128, 128, 128]), limits())
        .expect("decode associated-alpha TIFF");
    let tiff_straight = decode_memory(&encode_tiff_rgba(2, [255, 255, 255, 128]), limits())
        .expect("decode straight-alpha TIFF");
    // Both represent straight white (1.0) at ~50% alpha: premultiplied coarse and canonical are ~0.5.
    assert_near(
        coarse_pixel(&tiff_assoc, 0, 0)[0],
        0.5,
        1.0e-2,
        "TIFF assoc premult coarse R",
    );
    assert_near(
        canonical_pixel(&tiff_assoc, 0, 0)[0],
        0.5,
        2.0e-2,
        "TIFF assoc canonical R",
    );
    assert_near(
        coarse_pixel(&tiff_straight, 0, 0)[0],
        0.5,
        1.0e-2,
        "TIFF straight premult coarse R",
    );
    assert_near(
        canonical_pixel(&tiff_straight, 0, 0)[0],
        0.5,
        2.0e-2,
        "TIFF straight canonical R",
    );
}

#[test]
fn qoi_distinguishes_srgb_and_linear() {
    // 4. QOI sRGB vs Linear flags.
    let qoi_srgb_bytes = qoi::Encoder::new(&[128_u8, 128, 128], 1, 1)
        .expect("QOI sRGB encoder")
        .with_colorspace(qoi::ColorSpace::Srgb)
        .encode_to_vec()
        .expect("encode QOI sRGB");
    let qoi_srgb = decode_memory(&qoi_srgb_bytes, limits()).expect("decode QOI sRGB");
    assert_eq!(qoi_srgb.source_dynamic_range, SourceDynamicRange::Sdr);
    assert_near(
        coarse_pixel(&qoi_srgb, 0, 0)[0],
        0.2159,
        2.0e-3,
        "QOI sRGB mid-gray",
    );

    let qoi_linear_bytes = qoi::Encoder::new(&[128_u8, 128, 128, 128], 1, 1)
        .expect("QOI Linear encoder")
        .with_colorspace(qoi::ColorSpace::Linear)
        .encode_to_vec()
        .expect("encode QOI Linear");
    let qoi_linear = decode_memory(&qoi_linear_bytes, limits()).expect("decode QOI Linear");
    assert_eq!(qoi_linear.source_dynamic_range, SourceDynamicRange::Linear);
    assert!(!qoi_linear.hdr_source);
    assert_near(
        coarse_pixel(&qoi_linear, 0, 0)[0],
        (128.0 / 255.0) * (128.0 / 255.0),
        2.0e-3,
        "QOI linear premult coarse R",
    );
    assert_near(
        canonical_pixel(&qoi_linear, 0, 0)[0],
        (128.0 / 255.0) * (128.0 / 255.0),
        3.0e-3,
        "QOI linear premult canonical R",
    );
}

#[test]
fn whole_file_reads_keep_every_byte_and_the_limit() {
    const HEADER_BYTES: usize = 512;
    let dir = TestTempDir::new("xl-view-read-bounded");
    let read = |path: &std::path::Path, limit: usize| {
        let mut file = open_file(path).unwrap();
        let header = read_exact_or_eof(&mut file, HEADER_BYTES, path).unwrap();
        let limits = DecodeLimits {
            memory_ceiling_bytes: limit,
        };
        read_remaining_bounded(file, header, path, limits)
    };

    let path = dir.path().join("file.bin");
    let chunk = FILE_READ_CHUNK_BYTES;
    for len in [
        1,
        HEADER_BYTES,
        HEADER_BYTES + chunk - 1,
        HEADER_BYTES + chunk,
        HEADER_BYTES + chunk + 1,
        3 * chunk + 7,
    ] {
        // 251 is prime, so a repeated or skipped chunk shows.
        let bytes: Vec<u8> = (0..=250).cycle().take(len).collect();
        std::fs::write(&path, &bytes).unwrap();
        assert!(read(&path, len).unwrap() == bytes, "{len} bytes");
        assert!(matches!(
            read(&path, len - 1),
            Err(DecodeError::DecoderMemoryLimit { limit }) if limit == len - 1
        ));
    }

    // Reports a length of 0, like a file that grows after its length was read.
    #[cfg(target_os = "linux")]
    {
        let path = std::path::Path::new("/proc/self/maps");
        assert_eq!(path.metadata().unwrap().len(), 0);
        assert!(read(path, 64 << 20).unwrap().len() > HEADER_BYTES);
        assert!(matches!(
            read(path, HEADER_BYTES),
            Err(DecodeError::DecoderMemoryLimit {
                limit: HEADER_BYTES
            })
        ));
    }
}

#[test]
fn preallocation_memory_limits_reject_oversized_headers() {
    // 256x256 PNG needs > 512 KiB canonical storage; reject cleanly under a 1 KiB ceiling.
    let data = vec![0_u8; 256 * 256 * 3];
    let png_bytes = encode_png(256, 256, PngColorType::Rgb, BitDepth::Eight, &data, &[]);
    let tiny_limits = DecodeLimits {
        memory_ceiling_bytes: 1024,
    };
    let result = decode_memory(&png_bytes, tiny_limits);
    assert!(
        matches!(
            result,
            Err(DecodeError::OutputMemoryLimit { .. } | DecodeError::DecoderMemoryLimit { .. })
        ),
        "expected memory limit error, got {result:?}"
    );
}

// ---------------------------------------------------------------------------
// Phase 2 tests: Ultra HDR JPEG, AVIF, and HEIC / Apple HDR gain maps
// ---------------------------------------------------------------------------

struct TestIsoChannel {
    gain_min: (i32, u32),
    gain_max: (i32, u32),
    gamma: (u32, u32),
    base_offset: (i32, u32),
    alt_offset: (i32, u32),
}

/// Encodes an ISO 21496-1 v0 metadata block (starting at `minimum_version`).
fn encode_iso21496_v0(
    use_base_color_space: bool,
    base_headroom: (u32, u32),
    alternate_headroom: (u32, u32),
    channels: &[TestIsoChannel],
) -> Vec<u8> {
    assert!(channels.len() == 1 || channels.len() == 3);
    let mut out = Vec::new();
    out.extend_from_slice(&0_u16.to_be_bytes()); // minimum_version
    out.extend_from_slice(&0_u16.to_be_bytes()); // writer_version
    let mut flags = 0_u8;
    if channels.len() == 3 {
        flags |= 0x80;
    }
    if use_base_color_space {
        flags |= 0x40;
    }
    out.push(flags);
    out.extend_from_slice(&base_headroom.0.to_be_bytes());
    out.extend_from_slice(&base_headroom.1.to_be_bytes());
    out.extend_from_slice(&alternate_headroom.0.to_be_bytes());
    out.extend_from_slice(&alternate_headroom.1.to_be_bytes());
    for ch in channels {
        out.extend_from_slice(&ch.gain_min.0.to_be_bytes());
        out.extend_from_slice(&ch.gain_min.1.to_be_bytes());
        out.extend_from_slice(&ch.gain_max.0.to_be_bytes());
        out.extend_from_slice(&ch.gain_max.1.to_be_bytes());
        out.extend_from_slice(&ch.gamma.0.to_be_bytes());
        out.extend_from_slice(&ch.gamma.1.to_be_bytes());
        out.extend_from_slice(&ch.base_offset.0.to_be_bytes());
        out.extend_from_slice(&ch.base_offset.1.to_be_bytes());
        out.extend_from_slice(&ch.alt_offset.0.to_be_bytes());
        out.extend_from_slice(&ch.alt_offset.1.to_be_bytes());
    }
    out
}

/// Builds a two-image APP2 `MPF\0` segment pointing to a secondary JPEG that
/// immediately follows the primary JPEG.
fn build_mpf_app2(primary_len: u32, secondary_len: u32, mpf_origin: u32) -> (u8, Vec<u8>) {
    let mut tiff = Vec::new();
    // Little-endian TIFF header + IFD at offset 8.
    tiff.extend_from_slice(b"II\x2a\x00");
    tiff.extend_from_slice(&8_u32.to_le_bytes());
    // IFD: 2 entries (0xB001 NumberOfImages, 0xB002 MPEntry).
    tiff.extend_from_slice(&2_u16.to_le_bytes());
    // Entry 0: 0xB001 = 2
    tiff.extend_from_slice(&0xB001_u16.to_le_bytes());
    tiff.extend_from_slice(&4_u16.to_le_bytes());
    tiff.extend_from_slice(&1_u32.to_le_bytes());
    tiff.extend_from_slice(&2_u32.to_le_bytes());
    // Entry 1: 0xB002 -> 32 bytes right after IFD (offset = 8 + 2 + 24 + 4 = 38).
    tiff.extend_from_slice(&0xB002_u16.to_le_bytes());
    tiff.extend_from_slice(&7_u16.to_le_bytes());
    tiff.extend_from_slice(&32_u32.to_le_bytes());
    tiff.extend_from_slice(&38_u32.to_le_bytes());
    tiff.extend_from_slice(&0_u32.to_le_bytes()); // next IFD
    // MP Entry 0 (primary): attrs, size, offset=0, deps=0
    tiff.extend_from_slice(&0x0003_0000_u32.to_le_bytes());
    tiff.extend_from_slice(&primary_len.to_le_bytes());
    tiff.extend_from_slice(&0_u32.to_le_bytes());
    tiff.extend_from_slice(&0_u32.to_le_bytes());
    // MP Entry 1 (gain map): attrs, size, relative offset from mpf_origin
    let rel_offset = primary_len
        .checked_sub(mpf_origin)
        .expect("primary JPEG larger than MPF offset");
    tiff.extend_from_slice(&0_u32.to_le_bytes());
    tiff.extend_from_slice(&secondary_len.to_le_bytes());
    tiff.extend_from_slice(&rel_offset.to_le_bytes());
    tiff.extend_from_slice(&0_u32.to_le_bytes());

    let mut payload = b"MPF\0".to_vec();
    payload.extend_from_slice(&tiff);
    (0xE2, payload)
}

/// Builds an Ultra HDR JPEG with ISO 21496-1 APP2 + MPF and optional primary
/// extra APP segments (such as EXIF orientation or Display P3 ICC).
fn build_ultrahdr_iso_jpeg(
    blocks_x: u16,
    blocks_y: u16,
    base_blocks: &[[u8; 3]],
    gm_blocks: &[[u8; 3]],
    iso_meta: &[u8],
    extra_primary_apps: &[(u8, Vec<u8>)],
) -> Vec<u8> {
    let mut gm_app2 = b"urn:iso:std:iso:ts:21496:-1\0".to_vec();
    gm_app2.extend_from_slice(iso_meta);
    let gm_jpeg = encode_solid_blocks_jpeg(blocks_x, blocks_y, gm_blocks, &[(0xE2, gm_app2)]);
    let gm_len = u32::try_from(gm_jpeg.len()).expect("gain map JPEG fits u32");

    // Primary carries a 4-byte ISO 21496-1 version stub + MPF directory.
    let mut stub_app2 = b"urn:iso:std:iso:ts:21496:-1\0".to_vec();
    stub_app2.extend_from_slice(&[0, 0, 0, 0]);

    // First pass with placeholder MPF to find exact primary length and MPF origin.
    let mut apps_pass1 = extra_primary_apps.to_vec();
    apps_pass1.push((0xE2, stub_app2.clone()));
    apps_pass1.push(build_mpf_app2(10_000, gm_len, 100));
    let primary_pass1 = encode_solid_blocks_jpeg(blocks_x, blocks_y, base_blocks, &apps_pass1);
    let mpf_sig_pos = primary_pass1
        .windows(4)
        .position(|w| w == b"MPF\0")
        .expect("MPF marker present");
    let mpf_origin = u32::try_from(mpf_sig_pos + 4).expect("MPF origin fits u32");
    let primary_len = u32::try_from(primary_pass1.len()).expect("primary JPEG fits u32");

    let mut apps_final = extra_primary_apps.to_vec();
    apps_final.push((0xE2, stub_app2));
    apps_final.push(build_mpf_app2(primary_len, gm_len, mpf_origin));
    let mut combined = encode_solid_blocks_jpeg(blocks_x, blocks_y, base_blocks, &apps_final);
    assert_eq!(combined.len(), primary_len as usize);
    combined.extend_from_slice(&gm_jpeg);
    combined
}

#[test]
fn ultrahdr_iso21496_jpeg_reconstructs_in_base_space_with_orientation() {
    // 16x8 Display P3 JPEG rotated 90° CW via EXIF Orientation 6 (secondary gain
    // map omits EXIF). Left 8x8 block is pure P3 red (255, 0, 0) with max gain
    // (+2 stops = 4x); right 8x8 block is neutral mid-gray with zero gain (1x).
    //
    // Using a non-zero `base_offset = 0.25` and `alternate_offset = 0.25` makes
    // linear base-space (Display P3) reconstruction measurably distinct from
    // linear BT.2020-space reconstruction:
    //   In linear Display P3: R_p3 = (1.0 + 0.25)*4 - 0.25 = 4.75,
    //                         G_p3 = (0.0 + 0.25)*4 - 0.25 = 0.75,
    //                         B_p3 = (0.0 + 0.25)*4 - 0.25 = 0.75.
    //   Converting [4.75, 0.75, 0.75] P3 -> BT.2020 yields a different G/B than
    //   converting [1, 0, 0] P3 -> BT.2020 first and then applying +0.25 offset!
    let p3_icc = ColorProfile::new_display_p3()
        .encode()
        .expect("encode Display P3 ICC");
    let mut icc_app2 = b"ICC_PROFILE\0".to_vec();
    icc_app2.push(1);
    icc_app2.push(1);
    icc_app2.extend_from_slice(&p3_icc);

    let mut exif_app1 = b"Exif\0\0".to_vec();
    exif_app1.extend_from_slice(&build_exif_tiff(6, "UltraCam"));

    let iso_meta = encode_iso21496_v0(
        true,
        (0, 1),
        (2, 1),
        &[TestIsoChannel {
            gain_min: (0, 1),
            gain_max: (2, 1),
            gamma: (1, 1),
            base_offset: (1, 4),
            alt_offset: (1, 4),
        }],
    );
    let file = build_ultrahdr_iso_jpeg(
        2,
        1,
        &[[255, 0, 0], [188, 188, 188]],
        &[[255, 255, 255], [0, 0, 0]],
        &iso_meta,
        &[(0xE1, exif_app1), (0xE2, icc_app2)],
    );

    // 1. SDR rendition leaves SDR base untouched and reports Available.
    let sdr = decode_memory_with_rendition(&file, limits(), Rendition::Sdr)
        .expect("decode Ultra HDR JPEG SDR");
    assert_eq!((sdr.width, sdr.height), (8, 16));
    assert!(!sdr.hdr_source);
    assert_eq!(
        sdr.gain_map,
        Some(GainMapStatus::Available {
            base: Rendition::Sdr
        })
    );
    assert_near_f64(
        sdr.source_peak.nits(),
        f64::from(HDR_REFERENCE_WHITE_NITS),
        0.5,
        "Ultra HDR SDR peak",
    );

    // 2. HDR rendition applies gain map in linear Display P3 before BT.2020,
    // and rotates both base and gain map 90° CW -> red boosted block at top!
    let hdr = decode_memory_with_rendition(&file, limits(), Rendition::Hdr)
        .expect("decode Ultra HDR JPEG HDR");
    assert_eq!((hdr.width, hdr.height), (8, 16));
    assert!(hdr.hdr_source);
    assert!(
        hdr.source_peak.nits() > f64::from(HDR_REFERENCE_WHITE_NITS) * 3.0,
        "expected HDR peak well above 203 nits, got {}",
        hdr.source_peak.nits()
    );
    assert!(matches!(
        hdr.gain_map,
        Some(GainMapStatus::Applied {
            base: Rendition::Sdr,
            headroom_stops
        }) if (headroom_stops - 2.0).abs() < 1.0e-4
    ));

    // Top block (y=2) is the boosted Display P3 red block -> linear P3 [4.75, 0.75, 0.75].
    // Independent ITU-R/CSS Color 4 Display P3 -> BT.2020/D65 reference coordinates:
    // [3.76533, 0.93298, 0.74516].
    let top = coarse_pixel(&hdr, 4, 2);
    assert_near(top[0], 3.765_33, 0.05, "Ultra HDR P3-base top R");
    assert_near(top[1], 0.932_98, 0.03, "Ultra HDR P3-base top G");
    assert_near(top[2], 0.745_16, 0.03, "Ultra HDR P3-base top B");

    // Bottom block (y=12) had gain=0 -> 1x boost, staying SDR (~0.5 linear gray).
    let bottom = coarse_pixel(&hdr, 4, 12);
    assert!(
        bottom[0] > 0.3 && bottom[0] < 0.7,
        "unboosted bottom block should stay SDR gray: {bottom:?}"
    );
}

#[test]
fn ultrahdr_legacy_hdrgm_xmp_jpeg_supports_sdr_and_hdr_renditions() {
    let gm_xmp = concat!(
        "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">",
        "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">",
        "<rdf:Description xmlns:hdrgm=\"http://ns.adobe.com/hdr-gain-map/1.0/\" ",
        "hdrgm:Version=\"1.0\" hdrgm:GainMapMin=\"0\" hdrgm:GainMapMax=\"2.0\" ",
        "hdrgm:Gamma=\"1.0\" hdrgm:OffsetSDR=\"0\" hdrgm:OffsetHDR=\"0\" ",
        "hdrgm:HDRCapacityMin=\"0\" hdrgm:HDRCapacityMax=\"2.0\" ",
        "hdrgm:BaseRenditionIsHDR=\"False\"/>",
        "</rdf:RDF></x:xmpmeta>"
    );
    let mut gm_xmp_app1 = b"http://ns.adobe.com/xap/1.0/\0".to_vec();
    gm_xmp_app1.extend_from_slice(gm_xmp.as_bytes());
    let gm_jpeg = encode_solid_blocks_jpeg(1, 1, &[[255, 255, 255]], &[(0xE1, gm_xmp_app1)]);

    let prim_xmp = format!(
        concat!(
            "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">",
            "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">",
            "<rdf:Description xmlns:Container=\"http://ns.google.com/photos/1.0/container/\" ",
            "xmlns:Item=\"http://ns.google.com/photos/1.0/container/item/\">",
            "<Container:Directory><rdf:Seq>",
            "<rdf:li rdf:parseType=\"Resource\"><Container:Item Item:Semantic=\"Primary\" Item:Mime=\"image/jpeg\"/></rdf:li>",
            "<rdf:li rdf:parseType=\"Resource\"><Container:Item Item:Semantic=\"GainMap\" Item:Mime=\"image/jpeg\" Item:Length=\"{}\"/></rdf:li>",
            "</rdf:Seq></Container:Directory>",
            "</rdf:Description></rdf:RDF></x:xmpmeta>"
        ),
        gm_jpeg.len()
    );
    let mut prim_xmp_app1 = b"http://ns.adobe.com/xap/1.0/\0".to_vec();
    prim_xmp_app1.extend_from_slice(prim_xmp.as_bytes());

    let mut file = encode_solid_blocks_jpeg(1, 1, &[[188, 188, 188]], &[(0xE1, prim_xmp_app1)]);
    file.extend_from_slice(&gm_jpeg);

    let sdr = decode_memory_with_rendition(&file, limits(), Rendition::Sdr)
        .expect("decode legacy hdrgm SDR");
    assert_eq!(
        sdr.gain_map,
        Some(GainMapStatus::Available {
            base: Rendition::Sdr
        })
    );
    assert!(!sdr.hdr_source);
    let sdr_px = coarse_pixel(&sdr, 0, 0);

    let hdr = decode_memory_with_rendition(&file, limits(), Rendition::Hdr)
        .expect("decode legacy hdrgm HDR");
    assert!(hdr.hdr_source);
    assert!(matches!(
        hdr.gain_map,
        Some(GainMapStatus::Applied {
            base: Rendition::Sdr,
            headroom_stops
        }) if (headroom_stops - 2.0).abs() < 1.0e-4
    ));
    let hdr_px = coarse_pixel(&hdr, 0, 0);
    // GainMapMax = 2.0 stops (4x linear boost) with zero offsets.
    assert_near(hdr_px[0], sdr_px[0] * 4.0, 0.05, "legacy hdrgm 4x boost R");
    assert!(
        hdr.source_peak.nits() > f64::from(HDR_REFERENCE_WHITE_NITS) * 1.5,
        "expected legacy hdrgm peak > 300 nits, got {}",
        hdr.source_peak.nits()
    );
}

// ---------------------------------------------------------------------------
// Compact lossless AV1 OBU vectors + programmatic ISOBMFF AVIF builder
// ---------------------------------------------------------------------------

// 4x4 10-bit 4:4:4 BT.2020 PQ limited range: Y=768, U=512, V=512.
const AV1_PQ_10BIT_LIM: &[u8] = &[
    18, 0, 10, 8, 56, 4, 125, 188, 36, 64, 36, 64, 50, 10, 16, 0, 0, 0, 15, 248, 142, 152, 63, 192,
];
// 4x4 10-bit 4:4:4 BT.2020 PQ full range: Y=768, U=512, V=512.
const AV1_PQ_10BIT_FULL: &[u8] = &[
    18, 0, 10, 8, 56, 4, 125, 188, 36, 64, 38, 64, 50, 10, 16, 0, 0, 0, 15, 248, 142, 152, 63, 192,
];
// 4x4 10-bit 4:4:4 BT.2020 HLG full range: Y=800, U=512, V=512.
const AV1_HLG_10BIT_FULL: &[u8] = &[
    18, 0, 10, 8, 56, 4, 125, 188, 36, 72, 38, 64, 50, 10, 16, 0, 0, 0, 15, 248, 141, 252, 232, 48,
];
// 4x2 8-bit 4:4:4 BT.709 sRGB full range: TL=Red, TR=Green, BL=Blue, BR=White.
const AV1_QUADRANTS_4X2: &[u8] = &[
    18, 0, 10, 8, 56, 4, 59, 104, 8, 104, 12, 128, 50, 49, 16, 0, 0, 0, 166, 118, 233, 99, 15, 93,
    26, 229, 178, 76, 218, 175, 6, 6, 190, 79, 255, 254, 154, 227, 211, 10, 247, 15, 243, 97, 140,
    67, 228, 84, 26, 88, 27, 134, 134, 184, 110, 224, 21, 123, 8, 101, 224, 161, 80,
];
// 4x2 8-bit monochrome full range: Y=128 (~50% alpha).
const AV1_ALPHA_4X2_HALF: &[u8] = &[18, 0, 10, 5, 24, 4, 59, 106, 128, 50, 3, 16, 0, 12];
// 4x4 8-bit monochrome full range: Y=255 (max gain map sample 1.0).
const AV1_GM_4X4_MAX: &[u8] = &[
    18, 0, 10, 5, 24, 4, 125, 181, 64, 50, 8, 16, 0, 0, 24, 222, 162, 149, 80,
];
// 4x4 8-bit 4:4:4 BT.709 sRGB full range: Y=200, U=128, V=128 (neutral gray).
const AV1_SDR_4X4_GRAY: &[u8] = &[
    18, 0, 10, 8, 56, 4, 125, 180, 4, 52, 6, 64, 50, 9, 16, 0, 0, 0, 15, 248, 142, 171, 73,
];
// 4x4 8-bit 4:4:4 BT.709 sRGB full range: pure Red / pure Green tiles.
const AV1_TILE_4X4_RED: &[u8] = &[
    18, 0, 10, 8, 56, 4, 125, 180, 4, 52, 6, 64, 50, 18, 16, 0, 0, 0, 15, 250, 62, 154, 229, 76,
    122, 158, 8, 4, 253, 175, 26, 3,
];
const AV1_TILE_4X4_GREEN: &[u8] = &[
    18, 0, 10, 8, 56, 4, 125, 180, 4, 52, 6, 64, 50, 19, 16, 0, 0, 0, 15, 248, 144, 118, 110, 46,
    107, 14, 37, 148, 21, 76, 140, 195, 64,
];

fn mp4_box(box_type: [u8; 4], payload: &[u8]) -> Vec<u8> {
    let total = u32::try_from(payload.len() + 8).expect("box fits u32");
    let mut out = Vec::with_capacity(total as usize);
    out.extend_from_slice(&total.to_be_bytes());
    out.extend_from_slice(&box_type);
    out.extend_from_slice(payload);
    out
}

fn mp4_full_box(box_type: [u8; 4], version: u8, flags: u32, payload: &[u8]) -> Vec<u8> {
    let mut body = Vec::with_capacity(4 + payload.len());
    let vf = (u32::from(version) << 24) | (flags & 0x00FF_FFFF);
    body.extend_from_slice(&vf.to_be_bytes());
    body.extend_from_slice(payload);
    mp4_box(box_type, &body)
}

fn box_ispe(w: u32, h: u32) -> Vec<u8> {
    let mut p = Vec::with_capacity(8);
    p.extend_from_slice(&w.to_be_bytes());
    p.extend_from_slice(&h.to_be_bytes());
    mp4_full_box(*b"ispe", 0, 0, &p)
}

fn box_colr_nclx(primaries: u16, transfer: u16, matrix: u16, full_range: bool) -> Vec<u8> {
    let mut p = b"nclx".to_vec();
    p.extend_from_slice(&primaries.to_be_bytes());
    p.extend_from_slice(&transfer.to_be_bytes());
    p.extend_from_slice(&matrix.to_be_bytes());
    p.push(if full_range { 0x80 } else { 0x00 });
    mp4_box(*b"colr", &p)
}

fn box_irot(angle: u8) -> Vec<u8> {
    mp4_box(*b"irot", &[angle & 3])
}

fn box_imir(axis: u8) -> Vec<u8> {
    mp4_box(*b"imir", &[axis & 1])
}

/// An `av1C` with a profile and its bit depth flags.
fn box_av1c(profile: u8, depth_flags: u8) -> Vec<u8> {
    mp4_box(*b"av1C", &[0x81, profile << 5, depth_flags, 0])
}

const AV1C_10_BIT: u8 = 0x40;
const AV1C_12_BIT: u8 = 0x60;
const AV1C_MONOCHROME: u8 = 0x10;

fn box_auxc(urn: &str) -> Vec<u8> {
    let mut p = urn.as_bytes().to_vec();
    p.push(0);
    mp4_full_box(*b"auxC", 0, 0, &p)
}

struct TestAvifItem {
    id: u16,
    item_type: [u8; 4],
    data: Vec<u8>,
    props: Vec<usize>, // 1-based ipco indices
}

struct TestAvifBuilder {
    primary_id: u16,
    items: Vec<TestAvifItem>,
    ipco_boxes: Vec<Vec<u8>>,
    irefs: Vec<([u8; 4], u16, Vec<u16>)>,
    altr_groups: Vec<Vec<u32>>,
}

impl TestAvifBuilder {
    fn new(primary_id: u16) -> Self {
        Self {
            primary_id,
            items: Vec::new(),
            ipco_boxes: Vec::new(),
            irefs: Vec::new(),
            altr_groups: Vec::new(),
        }
    }

    fn add_prop(&mut self, prop_box: Vec<u8>) -> usize {
        self.ipco_boxes.push(prop_box);
        self.ipco_boxes.len()
    }

    fn add_item(&mut self, id: u16, item_type: [u8; 4], data: Vec<u8>, props: Vec<usize>) {
        self.items.push(TestAvifItem {
            id,
            item_type,
            data,
            props,
        });
    }

    fn add_iref(&mut self, kind: [u8; 4], from: u16, to: Vec<u16>) {
        self.irefs.push((kind, from, to));
    }

    fn build(self) -> Vec<u8> {
        let heic = self.items.iter().any(|item| item.item_type == *b"hvc1");
        let brands = if heic {
            b"heic\0\0\0\0mif1miafheic"
        } else {
            b"avif\0\0\0\0mif1miafavif"
        };
        let ftyp = mp4_box(*b"ftyp", brands);
        let pitm = mp4_full_box(*b"pitm", 0, 0, &self.primary_id.to_be_bytes());
        let iinf = build_test_iinf(&self.items);
        let iprp = build_test_iprp(&self.ipco_boxes, &self.items);
        let iref = build_test_iref(&self.irefs);
        let grpl = build_test_grpl(&self.altr_groups);
        let (iloc, idat) = build_test_iloc_and_idat(&self.items);

        let mut meta_children = Vec::new();
        if heic {
            let mut handler = [0; 21];
            handler[4..8].copy_from_slice(b"pict");
            meta_children.extend_from_slice(&mp4_full_box(*b"hdlr", 0, 0, &handler));
        }
        meta_children.extend_from_slice(&pitm);
        meta_children.extend_from_slice(&iinf);
        meta_children.extend_from_slice(&iloc);
        meta_children.extend_from_slice(&iprp);
        meta_children.extend_from_slice(&iref);
        meta_children.extend_from_slice(&grpl);
        meta_children.extend_from_slice(&idat);
        let meta = mp4_full_box(*b"meta", 0, 0, &meta_children);

        let mut file = ftyp;
        file.extend_from_slice(&meta);
        file
    }
}

fn build_test_iinf(items: &[TestAvifItem]) -> Vec<u8> {
    let mut body = u16::try_from(items.len())
        .expect("item count fits u16")
        .to_be_bytes()
        .to_vec();
    for item in items {
        let mut infe = Vec::new();
        infe.extend_from_slice(&item.id.to_be_bytes());
        infe.extend_from_slice(&0_u16.to_be_bytes());
        infe.extend_from_slice(&item.item_type);
        infe.push(0);
        if item.item_type == *b"mime" {
            infe.extend_from_slice(b"application/rdf+xml\0");
        }
        body.extend_from_slice(&mp4_full_box(*b"infe", 2, 0, &infe));
    }
    mp4_full_box(*b"iinf", 0, 0, &body)
}

fn build_test_iprp(ipco_boxes: &[Vec<u8>], items: &[TestAvifItem]) -> Vec<u8> {
    let mut ipco_body = Vec::new();
    for p in ipco_boxes {
        ipco_body.extend_from_slice(p);
    }
    let ipco = mp4_box(*b"ipco", &ipco_body);
    let mut ipma_body = u32::try_from(items.len())
        .expect("ipma entries fit u32")
        .to_be_bytes()
        .to_vec();
    for item in items {
        ipma_body.extend_from_slice(&item.id.to_be_bytes());
        ipma_body.push(u8::try_from(item.props.len()).expect("assoc count fits u8"));
        for &prop_idx in &item.props {
            ipma_body.push(u8::try_from(prop_idx).expect("prop index fits 7 bits"));
        }
    }
    let ipma = mp4_full_box(*b"ipma", 0, 0, &ipma_body);
    let mut body = ipco;
    body.extend_from_slice(&ipma);
    mp4_box(*b"iprp", &body)
}

fn build_test_iref(irefs: &[([u8; 4], u16, Vec<u16>)]) -> Vec<u8> {
    if irefs.is_empty() {
        return Vec::new();
    }
    let mut body = Vec::new();
    for (kind, from, to_list) in irefs {
        let mut payload = Vec::new();
        payload.extend_from_slice(&from.to_be_bytes());
        payload.extend_from_slice(
            &u16::try_from(to_list.len())
                .expect("ref count fits u16")
                .to_be_bytes(),
        );
        for &to in to_list {
            payload.extend_from_slice(&to.to_be_bytes());
        }
        body.extend_from_slice(&mp4_box(*kind, &payload));
    }
    mp4_full_box(*b"iref", 0, 0, &body)
}

fn build_test_grpl(altr_groups: &[Vec<u32>]) -> Vec<u8> {
    if altr_groups.is_empty() {
        return Vec::new();
    }
    let mut body = Vec::new();
    for (idx, group) in altr_groups.iter().enumerate() {
        let mut payload = Vec::new();
        payload.extend_from_slice(
            &u32::try_from(idx + 100)
                .expect("group id fits u32")
                .to_be_bytes(),
        );
        payload.extend_from_slice(
            &u32::try_from(group.len())
                .expect("group len fits u32")
                .to_be_bytes(),
        );
        for &entity in group {
            payload.extend_from_slice(&entity.to_be_bytes());
        }
        body.extend_from_slice(&mp4_full_box(*b"altr", 0, 0, &payload));
    }
    mp4_box(*b"grpl", &body)
}

fn build_test_iloc_and_idat(items: &[TestAvifItem]) -> (Vec<u8>, Vec<u8>) {
    let mut idat_bytes = Vec::new();
    let mut iloc_body = vec![0x44, 0x00];
    iloc_body.extend_from_slice(
        &u16::try_from(items.len())
            .expect("iloc count fits u16")
            .to_be_bytes(),
    );
    for item in items {
        let offset = u32::try_from(idat_bytes.len()).expect("idat offset fits u32");
        let len = u32::try_from(item.data.len()).expect("item len fits u32");
        idat_bytes.extend_from_slice(&item.data);
        iloc_body.extend_from_slice(&item.id.to_be_bytes());
        iloc_body.extend_from_slice(&1_u16.to_be_bytes()); // construction_method = 1 (idat)
        iloc_body.extend_from_slice(&0_u16.to_be_bytes());
        iloc_body.extend_from_slice(&1_u16.to_be_bytes());
        iloc_body.extend_from_slice(&offset.to_be_bytes());
        iloc_body.extend_from_slice(&len.to_be_bytes());
    }
    (
        mp4_full_box(*b"iloc", 1, 0, &iloc_body),
        mp4_box(*b"idat", &idat_bytes),
    )
}

#[test]
fn avif_10bit_pq_hlg_cicp_fallback_and_yuv_range() {
    // 1. 10-bit PQ limited range with explicit container `nclx` (9/16/9, limited).
    let mut b_lim = TestAvifBuilder::new(1);
    let p_ispe = b_lim.add_prop(box_ispe(4, 4));
    let p_nclx = b_lim.add_prop(box_colr_nclx(9, 16, 9, false));
    b_lim.add_item(1, *b"av01", AV1_PQ_10BIT_LIM.to_vec(), vec![p_ispe, p_nclx]);
    let pq_lim = decode_memory(&b_lim.build(), limits()).expect("decode 10-bit PQ limited AVIF");
    assert_eq!(pq_lim.source_dynamic_range, SourceDynamicRange::Pq);
    assert!(pq_lim.hdr_source);

    // 2. Same Y=768 10-bit PQ OBU without ANY container `colr` box: falls back to
    // AV1 sequence-header CICP (9/16/9, full range) and yields a lower luminance
    // than limited range because 768/1023 < (768-64)/876.
    let mut b_full = TestAvifBuilder::new(1);
    let p_ispe_f = b_full.add_prop(box_ispe(4, 4));
    b_full.add_item(1, *b"av01", AV1_PQ_10BIT_FULL.to_vec(), vec![p_ispe_f]);
    let pq_full = decode_memory(&b_full.build(), limits()).expect("decode 10-bit PQ full AVIF");
    assert_eq!(pq_full.source_dynamic_range, SourceDynamicRange::Pq);
    assert!(pq_full.hdr_source);
    let lim_y = coarse_pixel(&pq_lim, 0, 0)[0];
    let full_y = coarse_pixel(&pq_full, 0, 0)[0];
    // Independent ST 2084 PQ EOTF reference at 10-bit Y=768:
    // - Limited [64, 940]: E' = 704/876 = 0.803653 -> 1608.14 nits (7.9219 working units).
    // - Full [0, 1023]:    E' = 768/1023 = 0.750733 -> 990.01 nits (4.8769 working units).
    assert_near(lim_y, 7.9219, 0.05, "10-bit PQ limited Y=768");
    assert_near(full_y, 4.8769, 0.04, "10-bit PQ full Y=768");

    // 3. 10-bit HLG with NO container `colr` box (bitstream CICP fallback 9/18/9).
    // Independent BT.2100 HLG OOTF (L_W=1000 nits, gamma=1.2) at 10-bit full Y=800:
    // 247.37 nits (1.2186 working units).
    let mut b_hlg = TestAvifBuilder::new(1);
    let p_ispe_h = b_hlg.add_prop(box_ispe(4, 4));
    b_hlg.add_item(1, *b"av01", AV1_HLG_10BIT_FULL.to_vec(), vec![p_ispe_h]);
    let hlg = decode_memory(&b_hlg.build(), limits()).expect("decode 10-bit HLG AVIF");
    assert_eq!(hlg.source_dynamic_range, SourceDynamicRange::Hlg);
    assert!(hlg.hdr_source);
    assert_near(
        coarse_pixel(&hlg, 0, 0)[0],
        1.2186,
        0.02,
        "10-bit HLG full Y=800",
    );
    assert_near_f64(hlg.source_peak.nits(), 247.37, 2.5, "10-bit HLG peak nits");
}

#[test]
fn avif_grid_tile_crop_to_ispe() {
    // 2x1 grid of 4x4 tiles (raw 8x4) cropped by `ispe` to 6x3:
    // left 4 columns = Red, right 2 columns = Green.
    let mut b = TestAvifBuilder::new(1);
    let p_grid_ispe = b.add_prop(box_ispe(6, 3));
    let p_tile_ispe = b.add_prop(box_ispe(4, 4));
    // Grid descriptor: version=0, flags=0 (16-bit dims), rows-1=0, cols-1=1, w=8, h=4.
    let mut grid_desc = vec![0, 0, 0, 1];
    grid_desc.extend_from_slice(&8_u16.to_be_bytes());
    grid_desc.extend_from_slice(&4_u16.to_be_bytes());
    b.add_item(1, *b"grid", grid_desc, vec![p_grid_ispe]);
    b.add_item(2, *b"av01", AV1_TILE_4X4_RED.to_vec(), vec![p_tile_ispe]);
    b.add_item(3, *b"av01", AV1_TILE_4X4_GREEN.to_vec(), vec![p_tile_ispe]);
    b.add_iref(*b"dimg", 1, vec![2, 3]);

    let decoded = decode_memory(&b.build(), limits()).expect("decode cropped AVIF grid");
    assert_eq!((decoded.width, decoded.height), (6, 3));
    let left = coarse_pixel(&decoded, 0, 0);
    let right = coarse_pixel(&decoded, 5, 2);
    assert!(
        left[0] > 0.5 && left[1] < 0.2,
        "left tile should be red: {left:?}"
    );
    assert!(
        right[1] > 0.5 && right[0] < 0.4,
        "right tile should be green: {right:?}"
    );
}

#[test]
fn parallel_grid_matches_serial_decode_with_clipped_edges() {
    let mut builder = TestAvifBuilder::new(1);
    let extent = builder.add_prop(box_ispe(11, 10));
    let tile = builder.add_prop(box_ispe(4, 4));
    builder.add_item(1, *b"grid", vec![0, 0, 2, 2, 0, 12, 0, 12], vec![extent]);
    for id in 2..=10 {
        let obu = if id % 2 == 0 {
            AV1_TILE_4X4_RED
        } else {
            AV1_TILE_4X4_GREEN
        };
        builder.add_item(id, *b"av01", obu.to_vec(), vec![tile]);
    }
    builder.add_iref(*b"dimg", 1, (2..=10).collect());
    let bytes = builder.build();
    let decode = |threads| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("test pool");
        pool.install(|| decode_memory(&bytes, limits()))
            .expect("decode grid")
    };
    let serial = decode(1);
    let parallel = decode(4);
    assert_eq!((parallel.width, parallel.height), (11, 10));
    assert_eq!(serial.store.coarse_pixels(), parallel.store.coarse_pixels());
    assert_eq!(serial.histogram, parallel.histogram);
}

#[test]
fn avif_irot_imir_ipma_order_and_ignores_exif_orientation() {
    // 4x2 quadrants: TL=Red, TR=Green, BL=Blue, BR=White.
    // Embed conflicting EXIF Orientation = 6 (90° CW) and verify MIAF ignores it
    // while still parsing camera_make from EXIF.
    let mut exif_item = 0_u32.to_be_bytes().to_vec(); // exif_tiff_header_offset = 0
    exif_item.extend_from_slice(&build_exif_tiff(6, "AvifCam"));

    // Order A: irot(1) [90° CCW] THEN imir(0) [top-to-bottom flip].
    // After irot(1): 2x4 where top row = (Green, White), bottom row = (Red, Blue).
    // After imir(0) (vertical flip): top row = (Red, Blue), bottom row = (Green, White).
    let mut b_a = TestAvifBuilder::new(1);
    let p_ispe = b_a.add_prop(box_ispe(4, 2));
    let p_irot = b_a.add_prop(box_irot(1));
    let p_imir = b_a.add_prop(box_imir(0));
    b_a.add_item(
        1,
        *b"av01",
        AV1_QUADRANTS_4X2.to_vec(),
        vec![p_ispe, p_irot, p_imir],
    );
    b_a.add_item(2, *b"Exif", exif_item.clone(), vec![]);
    b_a.add_iref(*b"cdsc", 2, vec![1]);
    let img_a = decode_memory(&b_a.build(), limits()).expect("decode AVIF irot->imir");
    assert_eq!((img_a.width, img_a.height), (2, 4));
    assert_eq!(
        img_a
            .metadata
            .exif
            .as_ref()
            .and_then(|e| e.camera_make.as_deref()),
        Some("AvifCam")
    );
    let top_left_a = coarse_pixel(&img_a, 0, 0);
    let top_right_a = coarse_pixel(&img_a, 1, 0);
    assert!(
        top_left_a[0] > 0.5 && top_left_a[2] < 0.1,
        "order A TL should be red: {top_left_a:?}"
    );
    assert!(
        top_right_a[2] > 0.6 && top_right_a[0] < 0.1,
        "order A TR should be blue: {top_right_a:?}"
    );

    // Order B: imir(0) [top-to-bottom flip] THEN irot(1) [90° CCW].
    // After imir(0): 4x2 where top = (Blue, White), bottom = (Red, Green).
    // After irot(1): 2x4 where top row = (White, Green), bottom row = (Blue, Red).
    let mut b_b = TestAvifBuilder::new(1);
    let p_ispe = b_b.add_prop(box_ispe(4, 2));
    let p_imir = b_b.add_prop(box_imir(0));
    let p_irot = b_b.add_prop(box_irot(1));
    b_b.add_item(
        1,
        *b"av01",
        AV1_QUADRANTS_4X2.to_vec(),
        vec![p_ispe, p_imir, p_irot],
    );
    b_b.add_item(2, *b"Exif", exif_item, vec![]);
    b_b.add_iref(*b"cdsc", 2, vec![1]);
    let img_b = decode_memory(&b_b.build(), limits()).expect("decode AVIF imir->irot");
    assert_eq!((img_b.width, img_b.height), (2, 4));
    let top_left_b = coarse_pixel(&img_b, 0, 0);
    let bottom_left_b = coarse_pixel(&img_b, 0, 3);
    assert!(
        top_left_b[0] > 0.9 && top_left_b[1] > 0.9 && top_left_b[2] > 0.9,
        "order B TL should be white: {top_left_b:?}"
    );
    assert!(
        bottom_left_b[2] > 0.6 && bottom_left_b[0] < 0.1,
        "order B BL should be blue: {bottom_left_b:?}"
    );
}

#[test]
fn avif_alpha_straight_and_premultiplied() {
    // Use valid premultiplied color == alpha == 128/255 (~0.502) so straight vs.
    // premultiplied decoding produce genuinely distinct linear values:
    // - Straight: encoded 128/255 -> linear 0.2159, canonical premul 0.2159 * 0.502 = 0.1084.
    // - Premultiplied (`prem`): unpremultiplied (128/255)/(128/255) = 1.0 -> linear 1.0,
    //   canonical premul 1.0 * 0.502 = 0.502.
    let build_with_alpha = |premultiplied: bool| {
        let mut b = TestAvifBuilder::new(1);
        let p_ispe = b.add_prop(box_ispe(4, 2));
        let p_auxc = b.add_prop(box_auxc(super::isobmff::ALPHA_AUX_URN));
        b.add_item(1, *b"av01", AV1_ALPHA_4X2_HALF.to_vec(), vec![p_ispe]);
        b.add_item(
            2,
            *b"av01",
            AV1_ALPHA_4X2_HALF.to_vec(),
            vec![p_ispe, p_auxc],
        );
        b.add_iref(*b"auxl", 2, vec![1]);
        if premultiplied {
            b.add_iref(*b"prem", 1, vec![2]);
        }
        decode_memory(&b.build(), limits()).expect("decode AVIF with alpha")
    };

    let straight = build_with_alpha(false);
    assert_near(
        coarse_pixel(&straight, 0, 0)[0],
        0.1084,
        0.02,
        "AVIF straight premult coarse Y",
    );
    assert_near(
        coarse_pixel(&straight, 0, 0)[3],
        0.5020,
        0.02,
        "AVIF straight alpha",
    );
    assert_near(
        canonical_pixel(&straight, 0, 0)[0],
        0.1084,
        0.02,
        "AVIF straight canonical Y",
    );

    let premult = build_with_alpha(true);
    let p_coarse = coarse_pixel(&premult, 0, 0);
    let p_canon = canonical_pixel(&premult, 0, 0);
    assert_near(p_coarse[0], 0.5020, 0.02, "AVIF prem coarse premult Y");
    assert_near(p_coarse[3], 0.5020, 0.02, "AVIF prem alpha");
    assert_near(p_canon[0], 0.5020, 0.02, "AVIF prem canonical Y");
}

fn two_stop_tmap() -> Vec<u8> {
    let mut tmap_payload = vec![0_u8]; // tmap version = 0
    tmap_payload.extend_from_slice(&encode_iso21496_v0(
        true,
        (0, 1),
        (2, 1),
        &[TestIsoChannel {
            gain_min: (0, 1),
            gain_max: (2, 1),
            gamma: (1, 1),
            base_offset: (0, 1),
            alt_offset: (0, 1),
        }],
    ));

    tmap_payload
}

#[test]
fn avif_tmap_gain_map_sdr_and_hdr_renditions() {
    let tmap_payload = two_stop_tmap();
    let mut b = TestAvifBuilder::new(1);
    let p_ispe = b.add_prop(box_ispe(4, 4));
    let p_srgb = b.add_prop(box_colr_nclx(1, 13, 1, true));
    b.add_item(1, *b"av01", AV1_SDR_4X4_GRAY.to_vec(), vec![p_ispe, p_srgb]);
    b.add_item(2, *b"av01", AV1_GM_4X4_MAX.to_vec(), vec![p_ispe]);
    b.add_item(3, *b"tmap", tmap_payload, vec![p_ispe]);
    b.add_iref(*b"dimg", 3, vec![1, 2]);
    b.altr_groups.push(vec![3, 1]);
    let file = b.build();

    let sdr = decode_memory_with_rendition(&file, limits(), Rendition::Sdr)
        .expect("decode AVIF tmap SDR");
    assert_eq!(
        sdr.gain_map,
        Some(GainMapStatus::Available {
            base: Rendition::Sdr
        })
    );
    assert!(!sdr.hdr_source);
    let sdr_luma = coarse_pixel(&sdr, 0, 0)[0];

    let hdr = decode_memory_with_rendition(&file, limits(), Rendition::Hdr)
        .expect("decode AVIF tmap HDR");
    assert!(hdr.hdr_source);
    assert!(matches!(
        hdr.gain_map,
        Some(GainMapStatus::Applied {
            base: Rendition::Sdr,
            headroom_stops
        }) if (headroom_stops - 2.0).abs() < 1.0e-4
    ));
    let hdr_luma = coarse_pixel(&hdr, 0, 0)[0];
    assert_near(hdr_luma, sdr_luma * 4.0, 0.05, "AVIF tmap 4x HDR boost");
    assert!(
        hdr.source_peak.nits() > f64::from(HDR_REFERENCE_WHITE_NITS) * 2.0,
        "expected AVIF tmap HDR peak > 406 nits, got {}",
        hdr.source_peak.nits()
    );
}

#[test]
fn isobmff_sniffing_separates_avif_from_heic_and_reports_disabled_feature() {
    // AVIF with generic `mif1` major brand and `avif` compatible brand -> MUST stay Avif!
    let mut mif_avif = Vec::new();
    mif_avif.extend_from_slice(&28_u32.to_be_bytes());
    mif_avif.extend_from_slice(b"ftypmif1\0\0\0\0miafavifheic");
    assert_eq!(detect_format(&mif_avif, None), Some(ImageFormat::Avif));

    // Pure HEIC -> Heic.
    let mut heic_hdr = Vec::new();
    heic_hdr.extend_from_slice(&24_u32.to_be_bytes());
    heic_hdr.extend_from_slice(b"ftypheic\0\0\0\0mif1heic");
    assert_eq!(detect_format(&heic_hdr, None), Some(ImageFormat::Heic));

    #[cfg(not(feature = "heic"))]
    {
        let err = decode_memory(&heic_hdr, limits()).expect_err("HEIC without feature must error");
        let msg = err.to_string();
        assert!(
            msg.contains("--features heic"),
            "expected clear `--features heic` message, got: {msg}"
        );
    }

    #[cfg(feature = "heic")]
    {
        assert!(super::SUPPORTED_EXTENSIONS.contains(&"heic"));
        assert!(super::SUPPORTED_EXTENSIONS.contains(&"heif"));
    }
}

#[test]
fn apple_hdr_linear_gain_map_equation_and_headroom_parsers() {
    // 1. Apple XMP `HDRGainMapHeadroom` parsing (attribute & element forms).
    let xmp_attr = br#"<x:xmpmeta><rdf:RDF><rdf:Description apdi:HDRGainMapVersion="131072" apdi:HDRGainMapHeadroom="4.0"/></rdf:RDF></x:xmpmeta>"#;
    assert_near(
        super::gain_map::parse_apple_xmp_headroom(xmp_attr).expect("XMP attr headroom"),
        4.0,
        1.0e-5,
        "Apple XMP attr headroom",
    );
    let xmp_elem = br"<x:xmpmeta><rdf:RDF><rdf:Description><HDRGainMap:HDRGainMapHeadroom>2.5</HDRGainMap:HDRGainMapHeadroom></rdf:Description></rdf:RDF></x:xmpmeta>";
    assert_near(
        super::gain_map::parse_apple_xmp_headroom(xmp_elem).expect("XMP elem headroom"),
        2.5,
        1.0e-5,
        "Apple XMP elem headroom",
    );

    // 2. Apple MakerNote IFD tags 33 & 48 parsing and piecewise stops formula.
    let build_apple_makernote =
        |m33_num: i32, m33_den: i32, m48_num: i32, m48_den: i32| -> Vec<u8> {
            let mut mn = b"Apple iOS\0\x00\x01MM".to_vec();
            mn.extend_from_slice(&2_u16.to_be_bytes()); // 2 entries
            let val_offset_33 = 16_u32 + 2 * 12;
            let val_offset_48 = val_offset_33 + 8;
            // Tag 33 (SRATIONAL = 10)
            mn.extend_from_slice(&33_u16.to_be_bytes());
            mn.extend_from_slice(&10_u16.to_be_bytes());
            mn.extend_from_slice(&1_u32.to_be_bytes());
            mn.extend_from_slice(&val_offset_33.to_be_bytes());
            // Tag 48 (SRATIONAL = 10)
            mn.extend_from_slice(&48_u16.to_be_bytes());
            mn.extend_from_slice(&10_u16.to_be_bytes());
            mn.extend_from_slice(&1_u32.to_be_bytes());
            mn.extend_from_slice(&val_offset_48.to_be_bytes());
            mn.extend_from_slice(&m33_num.to_be_bytes());
            mn.extend_from_slice(&m33_den.to_be_bytes());
            mn.extend_from_slice(&m48_num.to_be_bytes());
            mn.extend_from_slice(&m48_den.to_be_bytes());
            mn
        };
    // maker33 >= 1.0, maker48 = 0.0 -> stops = 3.0 -> headroom = 2^3 = 8.0.
    let mn_high = build_apple_makernote(2, 1, 0, 1);
    assert_near(
        super::gain_map::parse_apple_makernote_headroom(&mn_high).expect("MakerNote high"),
        8.0,
        1.0e-4,
        "MakerNote 33>=1, 48=0",
    );
    // maker33 < 1.0, maker48 = 0.0 -> stops = 1.8 -> headroom = 2^1.8.
    let mn_low = build_apple_makernote(0, 1, 0, 1);
    assert_near(
        super::gain_map::parse_apple_makernote_headroom(&mn_low).expect("MakerNote low"),
        1.8_f32.exp2(),
        1.0e-4,
        "MakerNote 33<1, 48=0",
    );
    // Independent precomputed Apple MakerNote headroom reference constants:
    // - (0.5, 0.5)  -> 2^1.5505 = 2.929186
    // - (1.5, 0.5)  -> 2^2.1515 = 4.442895
    assert_near(
        super::gain_map::apple_makernote_headroom_from_tags(0.5, 0.5),
        2.929_186,
        1.0e-4,
        "MakerNote branch 33<1, 48>0.01",
    );
    assert_near(
        super::gain_map::apple_makernote_headroom_from_tags(1.5, 0.5),
        4.442_895,
        1.0e-4,
        "MakerNote branch 33>=1, 48>0.01",
    );

    // Verify EXIF TIFF MakerNote extraction + XMP precedence through `parse_apple_hdr_headroom`.
    let build_exif_with_makernote = |mn: &[u8]| -> Vec<u8> {
        let mut tiff = vec![b'I', b'I', 42, 0, 8, 0, 0, 0];
        // IFD0 -> ExifIFDPointer (0x8769) at offset 26.
        tiff.extend_from_slice(&1_u16.to_le_bytes());
        tiff.extend_from_slice(&0x8769_u16.to_le_bytes());
        tiff.extend_from_slice(&4_u16.to_le_bytes()); // LONG
        tiff.extend_from_slice(&1_u32.to_le_bytes());
        tiff.extend_from_slice(&26_u32.to_le_bytes());
        tiff.extend_from_slice(&0_u32.to_le_bytes()); // next IFD
        // ExifIFD at offset 26 -> MakerNote (0x927C) at offset 44.
        tiff.extend_from_slice(&1_u16.to_le_bytes());
        tiff.extend_from_slice(&0x927C_u16.to_le_bytes());
        tiff.extend_from_slice(&7_u16.to_le_bytes()); // UNDEFINED
        tiff.extend_from_slice(&u32::try_from(mn.len()).expect("mn len").to_le_bytes());
        tiff.extend_from_slice(&44_u32.to_le_bytes());
        tiff.extend_from_slice(&0_u32.to_le_bytes());
        tiff.extend_from_slice(mn);
        tiff
    };
    let exif_mn_high = build_exif_with_makernote(&mn_high);
    assert_near(
        super::gain_map::parse_apple_hdr_headroom(None, None, Some(&exif_mn_high))
            .expect("EXIF MakerNote fallback headroom"),
        8.0,
        1.0e-4,
        "Apple EXIF MakerNote fallback",
    );
    // Explicit XMP headroom takes precedence over MakerNote fallback.
    assert_near(
        super::gain_map::parse_apple_hdr_headroom(Some(xmp_attr), None, Some(&exif_mn_high))
            .expect("XMP overrides MakerNote"),
        4.0,
        1.0e-4,
        "Apple XMP takes precedence over MakerNote",
    );
}

#[test]
fn apple_makernote_single_tag_and_piecewise_boundaries() {
    assert_near(
        super::gain_map::apple_makernote_headroom_from_tags(0.5, 0.01),
        3.031_433,
        1.0e-4,
        "MakerNote boundary 33<1, 48=0.01",
    );
    assert_near(
        super::gain_map::apple_makernote_headroom_from_tags(1.5, 0.01),
        4.924_578,
        1.0e-4,
        "MakerNote boundary 33>=1, 48=0.01",
    );
    assert_near(
        super::gain_map::apple_makernote_headroom_from_tags(0.5, 20.0),
        1.0,
        1.0e-4,
        "MakerNote negative stops clamped to 1.0",
    );

    // Single-tag MakerNote (only tag 33 present, tag 48 defaults to 0.0 -> 2^3 = 8.0).
    let mut mn_tag33_only = b"Apple iOS\0\x00\x01MM".to_vec();
    mn_tag33_only.extend_from_slice(&1_u16.to_be_bytes());
    mn_tag33_only.extend_from_slice(&33_u16.to_be_bytes());
    mn_tag33_only.extend_from_slice(&10_u16.to_be_bytes()); // SRATIONAL
    mn_tag33_only.extend_from_slice(&1_u32.to_be_bytes());
    mn_tag33_only.extend_from_slice(&(16_u32 + 12).to_be_bytes());
    mn_tag33_only.extend_from_slice(&2_i32.to_be_bytes());
    mn_tag33_only.extend_from_slice(&1_i32.to_be_bytes());
    assert_near(
        super::gain_map::parse_apple_makernote_headroom(&mn_tag33_only)
            .expect("single-tag MakerNote 33"),
        8.0,
        1.0e-4,
        "MakerNote tag 33 only defaults tag 48 to 0",
    );
}

#[test]
fn apple_hdr_linear_gain_map_equation_applies_in_linear_space() {
    // Verify Apple linear gain equation through `pipeline::finalize`:
    //    hdr = sdr * (1.0 + (headroom - 1.0) * srgb_to_linear(gain_map))
    //    For gain_map = 128/255 (≈0.50196), srgb_to_linear ≈ 0.21586;
    //    with headroom = 4.0, multiplier ≈ 1.0 + 3.0 * 0.21586 ≈ 1.64758
    //    (distinct from ISO 21496-1's 2^(2 * 0.50196) ≈ 2.0054!).
    let headroom = 4.0_f32;
    let gm_byte = 128_u8;

    let make_apple_raw = || super::pipeline::RawImage {
        svg: None,
        width: 2,
        height: 2,
        pixels: super::pipeline::PixelData::U8 {
            samples: vec![255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            channels: 3,
        },
        alpha: super::pipeline::AlphaMode::Opaque,
        is_cmyk: false,
        orientation: super::pipeline::Orientation::Identity,
        color: super::pipeline::ColorSpec::srgb(),
        intensity_target: None,
        linear_unit: None,
        exif: None,
        xmp: None,
        sanitize_non_finite: false,
        clamp_to_nominal_range: true,
        gain_map: Some(super::gain_map::GainMapCandidate::Deferred {
            metadata: super::gain_map::GainMapMetadata {
                use_base_color_space: true,
                equation: super::gain_map::GainMapEquation::AppleLinear { headroom },
                alternate_color: None,
            },
            decode: Box::new(move |_budget, _limits| {
                super::gain_map::GainMapPixels::from_u8(1, 1, 1, &[gm_byte])
            }),
        }),
    };

    let sdr = super::pipeline::finalize(make_apple_raw(), limits(), None, &|| Rendition::Sdr)
        .expect("Apple gain map SDR");
    assert_eq!(
        sdr.gain_map,
        Some(GainMapStatus::Available {
            base: Rendition::Sdr
        })
    );
    assert!(!sdr.hdr_source);
    assert_near(coarse_pixel(&sdr, 0, 0)[0], 1.0, 1.0e-3, "Apple SDR white");

    let hdr = super::pipeline::finalize(make_apple_raw(), limits(), None, &|| Rendition::Hdr)
        .expect("Apple gain map HDR");
    assert!(hdr.hdr_source);
    assert!(matches!(
        hdr.gain_map,
        Some(GainMapStatus::Applied {
            base: Rendition::Sdr,
            headroom_stops
        }) if (headroom_stops - 2.0).abs() < 1.0e-4
    ));
    // Independent reference: srgb_to_linear(128/255) = 0.2158605;
    // 1.0 + (4.0 - 1.0) * 0.2158605 = 1.647582.
    assert_near(
        coarse_pixel(&hdr, 0, 0)[0],
        1.647_582,
        1.0e-3,
        "Apple linear gain formula (1 + (H-1)*srgb_to_linear(gm))",
    );
}

#[test]
fn detaching_from_the_file_never_drops_a_gain_map() {
    use super::gain_map::{GainMapCandidate, GainMapEquation, GainMapMetadata, GainMapPixels};
    use super::pipeline::{AlphaMode, ColorSpec, Orientation, PixelData, RawImage};
    use crate::decode::GainMapSkipReason;

    let file = vec![128_u8];
    let raw = |gain_map| RawImage {
        svg: None,
        width: 1,
        height: 1,
        pixels: PixelData::U8 {
            samples: vec![255; 3],
            channels: 3,
        },
        alpha: AlphaMode::Opaque,
        is_cmyk: false,
        orientation: Orientation::Identity,
        color: ColorSpec::srgb(),
        intensity_target: None,
        linear_unit: None,
        exif: None,
        xmp: None,
        sanitize_non_finite: false,
        clamp_to_nominal_range: true,
        gain_map,
    };

    let deferred = raw(Some(GainMapCandidate::Deferred {
        metadata: GainMapMetadata {
            use_base_color_space: true,
            equation: GainMapEquation::AppleLinear { headroom: 4.0 },
            alternate_color: None,
        },
        decode: Box::new(|_, _| GainMapPixels::from_u8(1, 1, 1, &file)),
    }));
    let Err(kept) = deferred.into_owned() else {
        panic!("a deferred gain map still needs the file");
    };
    assert!(matches!(
        kept.gain_map,
        Some(GainMapCandidate::Deferred { .. })
    ));

    let reason = GainMapSkipReason::Malformed;
    let Ok(skipped) = raw(Some(GainMapCandidate::Skipped(reason))).into_owned() else {
        panic!("a skipped gain map does not need the file");
    };
    assert!(matches!(
        skipped.gain_map,
        Some(GainMapCandidate::Skipped(GainMapSkipReason::Malformed))
    ));
    assert!(
        raw(None)
            .into_owned()
            .is_ok_and(|raw| raw.gain_map.is_none())
    );
}

#[test]
fn exr_cie_xyz_matches_rec709_and_preserves_emissive_associated_alpha() {
    use exr::meta::attribute::Chromaticities;
    use exr::prelude::{
        Encoding, Image, Layer, LayerAttributes, SpecificChannels, Vec2, WritableImage,
    };

    // 1. Rec.709 [1.0, 0.5, 0.25] has CIE XYZ (D65) [0.636303, 0.588271, 0.316561],
    // both mapping to linear BT.2020 [0.80287, 0.53171, 0.28430] with zero
    // Illuminant E -> D65 Bradford shift on OpenEXR CIE XYZ chromaticities.
    let rec709_layer = Layer::new(
        (2, 1),
        LayerAttributes::named("main"),
        Encoding::UNCOMPRESSED,
        SpecificChannels::rgb(|_pos: Vec2<usize>| (1.0_f32, 0.5_f32, 0.25_f32)),
    );
    let mut rec709_bytes = Vec::new();
    Image::from_layer(rec709_layer)
        .write()
        .to_buffered(std::io::Cursor::new(&mut rec709_bytes))
        .expect("encode Rec709 EXR");

    let xyz_layer = Layer::new(
        (2, 1),
        LayerAttributes::named("main"),
        Encoding::UNCOMPRESSED,
        SpecificChannels::rgb(|_pos: Vec2<usize>| (0.636_303_f32, 0.588_271_f32, 0.316_561_f32)),
    );
    let mut xyz_img = Image::from_layer(xyz_layer);
    xyz_img.attributes.chromaticities = Some(Chromaticities {
        red: Vec2(1.0, 0.0),
        green: Vec2(0.0, 1.0),
        blue: Vec2(0.0, 0.0),
        white: Vec2(1.0 / 3.0, 1.0 / 3.0),
    });
    let mut xyz_bytes = Vec::new();
    xyz_img
        .write()
        .to_buffered(std::io::Cursor::new(&mut xyz_bytes))
        .expect("encode CIE XYZ EXR");

    let rec709 = decode_memory(&rec709_bytes, limits()).expect("decode Rec709 EXR");
    let xyz = decode_memory(&xyz_bytes, limits()).expect("decode CIE XYZ EXR");
    let p_709 = coarse_pixel(&rec709, 0, 0);
    let p_xyz = coarse_pixel(&xyz, 0, 0);
    assert_near(p_709[0], 0.802_87, 0.002, "Rec709 EXR BT.2020 R");
    assert_near(p_709[1], 0.531_71, 0.002, "Rec709 EXR BT.2020 G");
    assert_near(p_709[2], 0.284_30, 0.002, "Rec709 EXR BT.2020 B");
    assert_near(p_xyz[0], p_709[0], 0.002, "XYZ EXR matches Rec709 R");
    assert_near(p_xyz[1], p_709[1], 0.002, "XYZ EXR matches Rec709 G");
    assert_near(p_xyz[2], p_709[2], 0.002, "XYZ EXR matches Rec709 B");

    // 2. Linear associated-alpha emissive pixel (alpha == 0, RGB > 0) and
    // small-alpha bright pixel (R = 2.0, alpha = 1e-4) stay preserved in
    // canonical RGBA16F without darkening or zeroing.
    let emissive_pixels: [(f32, f32, f32, f32); 2] =
        [(3.0, 3.0, 3.0, 0.0), (2.0, 2.0, 2.0, 1.0e-4)];
    let emissive_layer = Layer::new(
        (2, 1),
        LayerAttributes::named("main"),
        Encoding::UNCOMPRESSED,
        SpecificChannels::rgba(|Vec2(x, _y)| emissive_pixels[x]),
    );
    let mut emissive_bytes = Vec::new();
    Image::from_layer(emissive_layer)
        .write()
        .to_buffered(std::io::Cursor::new(&mut emissive_bytes))
        .expect("encode emissive EXR");
    let decoded = decode_memory(&emissive_bytes, limits()).expect("decode emissive EXR");
    assert!(decoded.hdr_source);
    let c0 = canonical_pixel(&decoded, 0, 0);
    assert_near(c0[0], 3.0, 0.02, "emissive canonical R preserved");
    assert_near(c0[3], 0.0, 1.0e-4, "emissive canonical A == 0");
    let p0 = coarse_pixel(&decoded, 0, 0);
    assert!(
        p0.iter().all(|v| v.is_finite()),
        "emissive coarse pixel finite"
    );
    assert_near(p0[3], 0.0, 1.0e-4, "emissive coarse A == 0");

    let c1 = canonical_pixel(&decoded, 1, 0);
    assert_near(
        c1[0],
        2.0,
        0.02,
        "small-alpha bright canonical R not darkened",
    );
}

#[test]
fn isobmff_iloc_zero_byte_extent_bomb_and_truncated_grpl_rejected() {
    // 1. iloc v0 with offset_size=0, length_size=0, base_offset_size=0,
    // item_count=64, extent_count=4096 (0 input bytes per extent).
    let mut iloc_body = vec![0_u8, 0_u8]; // sizes1=0, sizes2=0
    iloc_body.extend_from_slice(&64_u16.to_be_bytes());
    for id in 1..=64_u16 {
        iloc_body.extend_from_slice(&id.to_be_bytes());
        iloc_body.extend_from_slice(&0_u16.to_be_bytes()); // data_ref_index
        iloc_body.extend_from_slice(&4096_u16.to_be_bytes()); // extent_count bomb
    }
    let pitm = mp4_full_box(*b"pitm", 0, 0, &1_u16.to_be_bytes());
    let iloc = mp4_full_box(*b"iloc", 0, 0, &iloc_body);
    let mut meta_children = pitm.clone();
    meta_children.extend_from_slice(&iloc);
    let mut bomb_file = mp4_box(*b"ftyp", b"avif\0\0\0\0mif1avif");
    bomb_file.extend_from_slice(&mp4_full_box(*b"meta", 0, 0, &meta_children));

    let small_limits = DecodeLimits::from_memory_ceiling_mib(1);
    assert!(
        super::isobmff::AvifContainer::parse(&bomb_file, small_limits).is_err(),
        "zero-byte-extent iloc bomb must be rejected immediately"
    );

    // 2. Truncated grpl/altr declaring 65_000 entities with 0 bytes left.
    let mut altr_body = Vec::new();
    altr_body.extend_from_slice(&1_u32.to_be_bytes()); // group_id
    altr_body.extend_from_slice(&65_000_u32.to_be_bytes()); // count
    let grpl = mp4_box(*b"grpl", &mp4_full_box(*b"altr", 0, 0, &altr_body));
    let mut grpl_meta = pitm;
    grpl_meta.extend_from_slice(&grpl);
    let mut grpl_file = mp4_box(*b"ftyp", b"avif\0\0\0\0mif1avif");
    grpl_file.extend_from_slice(&mp4_full_box(*b"meta", 0, 0, &grpl_meta));
    assert!(
        super::isobmff::AvifContainer::parse(&grpl_file, small_limits).is_err(),
        "truncated grpl/altr must be rejected without allocating"
    );
}

#[test]
fn isobmff_long_ftyp_and_ma1b_sniff_as_avif() {
    // 1. ftyp > 64 bytes: major = mif1, 15 dummy compatible brands, then `avif` at byte 76.
    let mut payload = b"mif1\0\0\0\0".to_vec();
    for _ in 0..15 {
        payload.extend_from_slice(b"xxxx");
    }
    payload.extend_from_slice(b"avif");
    let long_ftyp = mp4_box(*b"ftyp", &payload);
    assert!(long_ftyp.len() > 64);
    assert_eq!(detect_format(&long_ftyp, None), Some(ImageFormat::Avif));

    // Also verify file-probing path reads past 64 bytes for `ftyp`.
    let temp = std::env::temp_dir().join("xl_view_long_ftyp_test.bin");
    std::fs::write(&temp, &long_ftyp).expect("write temp long ftyp");
    let probed = super::probe_file_format(&temp).expect("probe long ftyp");
    let _ = std::fs::remove_file(&temp);
    assert_eq!(probed, ImageFormat::Avif);

    // 2. `mif1` + `MA1B` (AVIF Main profile) without explicit `avif` brand.
    let ma1b_ftyp = mp4_box(*b"ftyp", b"mif1\0\0\0\0miafMA1B");
    assert_eq!(detect_format(&ma1b_ftyp, None), Some(ImageFormat::Avif));
}

#[test]
fn yuv_malformed_and_truncated_planes_return_error_without_panic() {
    use super::yuv::{PlaneRef, YuvFrame, YuvLayout, YuvMatrix, yuv_to_pixel_data};

    let truncated_y = YuvFrame {
        width: 4,
        height: 4,
        bit_depth: 8,
        layout: YuvLayout::Monochrome,
        matrix: YuvMatrix::Bt601,
        full_range: true,
        y: PlaneRef {
            bytes: &[128_u8; 4], // needs 16 bytes
            stride_bytes: 4,
            width: 4,
            height: 4,
        },
        u: None,
        v: None,
        alpha: None,
    };
    assert!(yuv_to_pixel_data(&truncated_y).is_err());

    let bad_stride_10bit = YuvFrame {
        width: 4,
        height: 2,
        bit_depth: 10,
        layout: YuvLayout::Yuv420,
        matrix: YuvMatrix::Bt2020Ncl,
        full_range: false,
        y: PlaneRef {
            bytes: &[0_u8; 16],
            stride_bytes: 4, // 10-bit 4px requires stride >= 8
            width: 4,
            height: 2,
        },
        u: Some(PlaneRef {
            bytes: &[0_u8; 4],
            stride_bytes: 4,
            width: 2,
            height: 1,
        }),
        v: Some(PlaneRef {
            bytes: &[0_u8; 4],
            stride_bytes: 4,
            width: 2,
            height: 1,
        }),
        alpha: None,
    };
    assert!(yuv_to_pixel_data(&bad_stride_10bit).is_err());

    for (stride, bytes_per_pixel, data_len, fits) in [
        (4, 1, 15, false),
        (3, 1, 64, false),
        (8, 2, 31, false),
        (8, 2, 32, true),
    ] {
        let result =
            super::yuv::validate_plane_bounds(4, 4, stride, bytes_per_pixel, data_len, "HEIC");
        assert_eq!(
            result.is_ok(),
            fits,
            "{stride} {bytes_per_pixel} {data_len}"
        );
    }
}

#[test]
fn avif_rotated_tmap_preserves_miaf_orientation_and_gain_map_alignment() {
    // Primary item is `tmap` (item 3) referencing `color_id=1` (4x2 quadrants,
    // irot(3) = 90° CW -> 2x4) and `gm_id=2` (4x2 max gain, irot(3) = 90° CW).
    // Because both base and gain map carry irot(3), `gm_orient.then(base_orient.inverse())`
    // is Identity and `raw.orientation` is Rotate90 -> output is 2x4 portrait,
    // NOT double-rotated back to 4x2!
    let mut tmap_payload = vec![0_u8];
    tmap_payload.extend_from_slice(&encode_iso21496_v0(
        true,
        (0, 1),
        (2, 1),
        &[TestIsoChannel {
            gain_min: (0, 1),
            gain_max: (2, 1),
            gamma: (1, 1),
            base_offset: (0, 1),
            alt_offset: (0, 1),
        }],
    ));

    let mut b = TestAvifBuilder::new(3); // primary_id == tmap_id!
    let p_ispe_4x2 = b.add_prop(box_ispe(4, 2));
    let p_ispe_2x4 = b.add_prop(box_ispe(2, 4));
    let p_srgb = b.add_prop(box_colr_nclx(1, 13, 1, true));
    let p_irot_cw90 = b.add_prop(box_irot(3));
    b.add_item(
        1,
        *b"av01",
        AV1_QUADRANTS_4X2.to_vec(),
        vec![p_ispe_4x2, p_srgb, p_irot_cw90],
    );
    b.add_item(
        2,
        *b"av01",
        AV1_ALPHA_4X2_HALF.to_vec(),
        vec![p_ispe_4x2, p_irot_cw90],
    );
    b.add_item(3, *b"tmap", tmap_payload, vec![p_ispe_2x4]);
    b.add_iref(*b"dimg", 3, vec![1, 2]);
    let file = b.build();

    let hdr = decode_memory_with_rendition(&file, limits(), Rendition::Hdr)
        .expect("decode rotated primary tmap AVIF");
    assert_eq!((hdr.width, hdr.height), (2, 4));
    assert!(hdr.hdr_source);
    // Unoriented 4x2 quadrants: TL=Red, TR=Green, BL=Blue, BR=White.
    // After 90° CW (Rotate90): TL=(0,0) is BL(Blue), TR=(1,0) is TL(Red),
    // BL=(0,3) is BR(White), BR=(1,3) is TR(Green).
    let tl = coarse_pixel(&hdr, 0, 0);
    let tr = coarse_pixel(&hdr, 1, 0);
    let bl = coarse_pixel(&hdr, 0, 3);
    assert!(
        tl[2] > 1.5 && tl[0] < 0.2,
        "rotated tmap TL should be boosted blue: {tl:?}"
    );
    assert!(
        tr[0] > 1.2 && tr[2] < 0.2,
        "rotated tmap TR should be boosted red: {tr:?}"
    );
    assert!(
        bl[0] > 1.8 && bl[1] > 1.8 && bl[2] > 1.8,
        "rotated tmap BL should be boosted white: {bl:?}"
    );
}

#[test]
fn png_16bit_narrow_range_cicp_pq_maps_legal_bounds_accurately() {
    // 2x1 16-bit narrow-range PQ PNG (`cICP = 9/16/0/0`):
    // x=0: legal 16-bit peak 235<<8 = 60160 -> E'=1.0 -> 10,000 nits (49.261 ws).
    // x=1: legal 16-bit black 16<<8 = 4096  -> E'=0.0 -> 0.0 nits.
    let mut pixel_bytes = Vec::with_capacity(12);
    for code in [60_160_u16, 4_096_u16] {
        for _ in 0..3 {
            pixel_bytes.extend_from_slice(&code.to_be_bytes());
        }
    }
    let png_bytes = encode_png(
        2,
        1,
        PngColorType::Rgb,
        BitDepth::Sixteen,
        &pixel_bytes,
        &[(*b"cICP", vec![9_u8, 16, 0, 0])],
    );
    let decoded = decode_memory(&png_bytes, limits()).expect("decode 16-bit narrow PQ PNG");
    assert_eq!(decoded.source_dynamic_range, SourceDynamicRange::Pq);
    assert!(decoded.hdr_source);
    assert_eq!(decoded.intensity_target, None);
    assert_eq!(decoded.metadata.tone_mapping, None);
    let peak_px = coarse_pixel(&decoded, 0, 0);
    let black_px = coarse_pixel(&decoded, 1, 0);
    assert_near(
        peak_px[0],
        49.261,
        0.05,
        "16-bit narrow PQ peak maps to 10,000 nits",
    );
    assert_near(
        black_px[0],
        0.0,
        1.0e-4,
        "16-bit narrow PQ black maps to 0.0",
    );
}

#[test]
fn hlg_uses_mdcv_not_clli_for_ootf_display_peak() {
    // 1. AVIF HLG with low cLLi (150 nits) and mDCv (1000 nits):
    // HLG OOTF must use mDCv = 1000 nits, NOT cLLi = 150 nits.
    let mut clli_box = Vec::new();
    clli_box.extend_from_slice(&150_u16.to_be_bytes());
    clli_box.extend_from_slice(&80_u16.to_be_bytes());
    let mut mdcv_box = vec![0_u8; 16];
    mdcv_box.extend_from_slice(&(1_000_u32 * 10_000).to_be_bytes());
    mdcv_box.extend_from_slice(&50_u32.to_be_bytes());

    let mut b = TestAvifBuilder::new(1);
    let p_ispe = b.add_prop(box_ispe(4, 4));
    let p_clli = b.add_prop(mp4_box(*b"clli", &clli_box));
    let p_mdcv = b.add_prop(mp4_box(*b"mdcv", &mdcv_box));
    b.add_item(
        1,
        *b"av01",
        AV1_HLG_10BIT_FULL.to_vec(),
        vec![p_ispe, p_clli, p_mdcv],
    );
    let avif = decode_memory(&b.build(), limits()).expect("decode HLG AVIF with low cLLi");
    assert_eq!(avif.source_dynamic_range, SourceDynamicRange::Hlg);
    assert!(avif.hdr_source);
    assert_near_f64(
        avif.intensity_target.expect("intensity target").nits(),
        1_000.0,
        0.5,
        "HLG AVIF uses mDCv",
    );
    assert_near(
        coarse_pixel(&avif, 0, 0)[0],
        1.2186,
        0.02,
        "HLG AVIF 1000-nit OOTF",
    );

    // 2. PNG HLG with low cLLI (150 nits) and NO mDCV: must fall back to 1000 nits, never cLLI.
    let mut png_clli = Vec::new();
    png_clli.extend_from_slice(&(150_u32 * 10_000).to_be_bytes());
    png_clli.extend_from_slice(&(80_u32 * 10_000).to_be_bytes());
    let code = 49_200_u16; // ~0.75074 -> 204.06 nits (1.0052 ws) at 1000-nit OOTF
    let mut px = Vec::with_capacity(6);
    for _ in 0..3 {
        px.extend_from_slice(&code.to_be_bytes());
    }
    let png_bytes = encode_png(
        1,
        1,
        PngColorType::Rgb,
        BitDepth::Sixteen,
        &px,
        &[(*b"cICP", vec![9_u8, 18, 0, 1]), (*b"cLLI", png_clli)],
    );
    let png = decode_memory(&png_bytes, limits()).expect("decode HLG PNG with low cLLi");
    assert_eq!(png.source_dynamic_range, SourceDynamicRange::Hlg);
    assert!(png.hdr_source);
    assert_eq!(png.intensity_target, None);
    assert_eq!(png.metadata.tone_mapping, None);
    assert_near(
        coarse_pixel(&png, 0, 0)[0],
        1.0052,
        0.02,
        "HLG PNG 1000-nit OOTF",
    );
}

#[test]
fn gain_map_hdr_base_to_lower_hdr_alternate_and_f16_clamp() {
    use super::gain_map::{
        GainMapCandidate, GainMapEquation, GainMapMetadata, GainMapPixels, IsoChannel,
    };
    use super::pipeline::{AlphaMode, ColorSpec, Orientation, PixelData, RawImage, finalize};

    // 1. HDR base (base_headroom=3.0) -> lower-headroom HDR alternate (alternate_headroom=1.0):
    // `reconstructs_sdr` must be false so `hdr_source == true` and `source_peak > 203 nits`.
    let make_hdr_base = || RawImage {
        svg: None,
        width: 1,
        height: 1,
        pixels: PixelData::F32 {
            samples: vec![8.0, 8.0, 8.0], // 8 * 203 = 1624 nits linear BT.2020
            channels: 3,
        },
        alpha: AlphaMode::Opaque,
        is_cmyk: false,
        orientation: Orientation::Identity,
        color: ColorSpec::linear_primaries(super::pipeline::Primaries::BT2020),
        intensity_target: Some(
            crate::color::SourceIntensityTarget::new(2_000.0).expect("valid nits"),
        ),
        linear_unit: None,
        exif: None,
        xmp: None,
        sanitize_non_finite: true,
        clamp_to_nominal_range: false,
        gain_map: Some(GainMapCandidate::Deferred {
            metadata: GainMapMetadata {
                use_base_color_space: true,
                equation: GainMapEquation::Iso21496 {
                    channels: [IsoChannel::validated(0.0, 2.0, 1.0, 0.0, 0.0).expect("chan"); 3],
                    base_headroom: 3.0,
                    alternate_headroom: 1.0,
                },
                alternate_color: None,
            },
            decode: Box::new(|_, _| GainMapPixels::from_u8(1, 1, 1, &[255])),
        }),
    };
    // Requesting Rendition::Sdr reconstructs the lower-headroom HDR alternate: 8 * 2^(-2) = 2.0 (406 nits).
    let alt = finalize(make_hdr_base(), limits(), None, &|| Rendition::Sdr)
        .expect("decode HDR-base to lower-HDR-alternate");
    assert!(
        alt.hdr_source,
        "alternate_headroom=1.0 must remain hdr_source"
    );
    assert_near(
        coarse_pixel(&alt, 0, 0)[0],
        2.0,
        0.02,
        "reconstructed lower HDR alternate",
    );
    assert_near_f64(
        alt.source_peak.nits(),
        406.0,
        2.0,
        "reconstructed lower HDR peak",
    );

    // 2. Extreme gain_max (30 stops) must clamp to MAX_FINITE_F16 instead of NonFiniteOutput.
    let extreme_raw = RawImage {
        svg: None,
        width: 1,
        height: 1,
        pixels: PixelData::U8 {
            samples: vec![255, 255, 255],
            channels: 3,
        },
        alpha: AlphaMode::Opaque,
        is_cmyk: false,
        orientation: Orientation::Identity,
        color: ColorSpec::srgb(),
        intensity_target: None,
        linear_unit: None,
        exif: None,
        xmp: None,
        sanitize_non_finite: false,
        clamp_to_nominal_range: true,
        gain_map: Some(GainMapCandidate::Deferred {
            metadata: GainMapMetadata {
                use_base_color_space: true,
                equation: GainMapEquation::Iso21496 {
                    channels: [IsoChannel::validated(0.0, 30.0, 1.0, 0.0, 0.0).expect("chan"); 3],
                    base_headroom: 0.0,
                    alternate_headroom: 30.0,
                },
                alternate_color: None,
            },
            decode: Box::new(|_, _| GainMapPixels::from_u8(1, 1, 1, &[255])),
        }),
    };
    let clamped = finalize(extreme_raw, limits(), None, &|| Rendition::Hdr)
        .expect("extreme gain map must clamp cleanly to MAX_FINITE_F16");
    assert!(
        canonical_pixel(&clamped, 0, 0)
            .iter()
            .all(|v| v.is_finite())
    );
}

#[test]
fn gain_map_icc_linear_twin_preserves_negative_and_custom_xmp_prefix() {
    use super::gain_map::{
        AlternateColor, GainMapCandidate, GainMapEquation, GainMapMetadata, GainMapPixels,
        IsoChannel, parse_hdrgm_xmp,
    };
    use super::pipeline::{AlphaMode, ColorSpec, Orientation, PixelData, RawImage, finalize};

    // Linear-twin ICC with `use_base_color_space == false` (Display P3 base -> sRGB alt ICC)
    // must preserve negative out-of-gamut channels rather than clipping to 0.
    let p3_icc = ColorProfile::new_display_p3()
        .encode()
        .expect("encode P3 ICC");
    let srgb_icc = ColorProfile::new_srgb().encode().expect("encode sRGB ICC");
    let wide_to_narrow_raw = RawImage {
        svg: None,
        width: 1,
        height: 1,
        pixels: PixelData::U8 {
            samples: vec![255, 0, 0], // saturated Display P3 red -> negative G/B in linear sRGB
            channels: 3,
        },
        alpha: AlphaMode::Opaque,
        is_cmyk: false,
        orientation: Orientation::Identity,
        color: ColorSpec::Icc(p3_icc),
        intensity_target: None,
        linear_unit: None,
        exif: None,
        xmp: None,
        sanitize_non_finite: false,
        clamp_to_nominal_range: true,
        gain_map: Some(GainMapCandidate::Deferred {
            metadata: GainMapMetadata {
                use_base_color_space: false,
                equation: GainMapEquation::Iso21496 {
                    channels: [IsoChannel::validated(0.0, 1.0, 1.0, 0.0, 0.0).expect("chan"); 3],
                    base_headroom: 0.0,
                    alternate_headroom: 1.0,
                },
                alternate_color: Some(AlternateColor::Icc(srgb_icc)),
            },
            decode: Box::new(|_, _| GainMapPixels::from_u8(1, 1, 1, &[255])),
        }),
    };
    let wide_hdr = finalize(wide_to_narrow_raw, limits(), None, &|| Rendition::Hdr)
        .expect("P3 base -> sRGB alt ICC gain map");
    let px = coarse_pixel(&wide_hdr, 0, 0);
    // Display P3 red boosted 2x in linear sRGB without negative clipping maps back to
    // 2 * P3_red in BT.2020: [1.5077, 0.0915, -0.0024]. If linear-twin clipped negative
    // sRGB green (~-0.046 -> 0), BT.2020 green would jump to ~0.18+!
    assert_near(px[0], 1.5077, 0.03, "unclipped P3->sRGB->BT2020 R");
    assert_near(px[1], 0.0915, 0.02, "unclipped P3->sRGB->BT2020 G");

    // 4. Custom XML prefix bound to `http://ns.adobe.com/hdr-gain-map/1.0/`.
    let custom_xmp = br#"<x:xmpmeta xmlns:x="adobe:ns:meta/">
        <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
            <rdf:Description xmlns:gm="http://ns.adobe.com/hdr-gain-map/1.0/"
                gm:Version="1.0" gm:GainMapMax="2.5" gm:HDRCapacityMax="2.5"/>
        </rdf:RDF></x:xmpmeta>"#;
    let parsed = parse_hdrgm_xmp(custom_xmp)
        .expect("parse custom prefix XMP")
        .expect("custom prefix hdrgm detected");
    let GainMapEquation::Iso21496 {
        alternate_headroom, ..
    } = parsed.equation
    else {
        panic!("expected ISO 21496 equation");
    };
    assert_near_f64(alternate_headroom, 2.5, 1.0e-4, "custom prefix headroom");
}

#[test]
fn radiance_hdr_rejects_column_major_plus_x_minus_y() {
    let mut hdr = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n+X 4 -Y 2\n".to_vec();
    // 8 uncompressed RGBE pixels.
    hdr.extend_from_slice(&[128_u8; 8 * 4]);
    let err = decode_memory(&hdr, limits()).expect_err("column-major +X -Y HDR must error");
    assert!(
        err.to_string().contains("orientation"),
        "expected orientation error, got: {err}"
    );
}

#[test]
fn exif_orientations_2_3_4_5_7_place_corners_correctly() {
    use super::pipeline::{AlphaMode, ColorSpec, Orientation, PixelData, RawImage, finalize};

    // Asymmetric 3x2 grid with distinct R values per pixel:
    // row 0: [10, 20, 30], row 1: [40, 50, 60] (stored as linear f32 for exact matching).
    let make_grid = |orientation: Orientation| RawImage {
        svg: None,
        width: 3,
        height: 2,
        pixels: PixelData::F32 {
            samples: vec![
                1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 3.0, 0.0, 0.0, 4.0, 0.0, 0.0, 5.0, 0.0, 0.0, 6.0,
                0.0, 0.0,
            ],
            channels: 3,
        },
        alpha: AlphaMode::Opaque,
        is_cmyk: false,
        orientation,
        color: ColorSpec::linear_primaries(super::pipeline::Primaries::BT2020),
        intensity_target: None,
        linear_unit: None,
        exif: None,
        xmp: None,
        sanitize_non_finite: false,
        clamp_to_nominal_range: false,
        gain_map: None,
    };

    // Expected (width, height, TL, TR, BL, BR) for EXIF 2, 3, 4, 5, 7:
    let cases: [(u16, u32, u32, f32, f32, f32, f32); 5] = [
        (2, 3, 2, 3.0, 1.0, 6.0, 4.0), // FlipHorizontal
        (3, 3, 2, 6.0, 4.0, 3.0, 1.0), // Rotate180
        (4, 3, 2, 4.0, 6.0, 1.0, 3.0), // FlipVertical
        (5, 2, 3, 1.0, 4.0, 3.0, 6.0), // Transpose
        (7, 2, 3, 6.0, 3.0, 4.0, 1.0), // Transverse
    ];
    for (exif_val, exp_w, exp_h, tl, tr, bl, br) in cases {
        let orient = Orientation::from_exif(exif_val);
        let decoded = finalize(make_grid(orient), limits(), None, &|| Rendition::Hdr)
            .expect("decode oriented grid");
        assert_eq!(
            (decoded.width, decoded.height),
            (exp_w, exp_h),
            "EXIF {exif_val} dims"
        );
        assert_near(coarse_pixel(&decoded, 0, 0)[0], tl, 1.0e-3, "TL");
        assert_near(coarse_pixel(&decoded, exp_w - 1, 0)[0], tr, 1.0e-3, "TR");
        assert_near(coarse_pixel(&decoded, 0, exp_h - 1)[0], bl, 1.0e-3, "BL");
        assert_near(
            coarse_pixel(&decoded, exp_w - 1, exp_h - 1)[0],
            br,
            1.0e-3,
            "BR",
        );
        assert_eq!(orient.then(orient.inverse()), Orientation::Identity);
    }
}

#[test]
fn ultrahdr_mpf_skips_thumbnail_before_gain_map() {
    // Primary JPEG carries legacy `hdrgm:*` XMP (max=1.0) AND MPF pointing to:
    // - Entry 1: an SDR thumbnail JPEG with NO gain-map metadata (black, 0)
    // - Entry 2: the real gain-map JPEG with ISO 21496-1 APP2 (max=2.0, white=255)
    // Pass 1 must choose Entry 2 (ISO 2.0 stops) instead of mistaking Entry 1 for the gain map.
    let thumb_jpeg = encode_solid_blocks_jpeg(1, 1, &[[0, 0, 0]], &[]);
    let iso_payload = encode_iso21496_v0(
        true,
        (0, 1),
        (2, 1),
        &[TestIsoChannel {
            gain_min: (0, 1),
            gain_max: (2, 1),
            gamma: (1, 1),
            base_offset: (0, 1),
            alt_offset: (0, 1),
        }],
    );
    let mut gm_iso_app2 = b"urn:iso:std:iso:ts:21496:-1\0".to_vec();
    gm_iso_app2.extend_from_slice(&iso_payload);
    let gm_jpeg = encode_solid_blocks_jpeg(1, 1, &[[255, 255, 255]], &[(0xE2, gm_iso_app2)]);

    let prim_xmp = concat!(
        "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">",
        "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">",
        "<rdf:Description xmlns:hdrgm=\"http://ns.adobe.com/hdr-gain-map/1.0/\" ",
        "hdrgm:Version=\"1.0\" hdrgm:GainMapMax=\"1.0\" hdrgm:HDRCapacityMax=\"1.0\"/>",
        "</rdf:RDF></x:xmpmeta>"
    );
    let mut prim_xmp_app1 = b"http://ns.adobe.com/xap/1.0/\0".to_vec();
    prim_xmp_app1.extend_from_slice(prim_xmp.as_bytes());

    // Build 3-entry MPF (primary + thumb + gain_map).
    let build_mpf3 = |prim_len: u32, thumb_off: u32, thumb_len: u32, gm_off: u32, gm_len: u32| {
        let mut p = b"MPF\0".to_vec();
        p.extend_from_slice(b"MM\x00\x2a");
        p.extend_from_slice(&8_u32.to_be_bytes());
        p.extend_from_slice(&2_u16.to_be_bytes()); // 2 IFD entries
        // 0xB001 NumberOfImages = 3
        p.extend_from_slice(&0xB001_u16.to_be_bytes());
        p.extend_from_slice(&4_u16.to_be_bytes());
        p.extend_from_slice(&1_u32.to_be_bytes());
        p.extend_from_slice(&3_u32.to_be_bytes());
        // 0xB002 MPEntry = 48 bytes at offset 38 (8 + 2 + 24 + 4)
        p.extend_from_slice(&0xB002_u16.to_be_bytes());
        p.extend_from_slice(&7_u16.to_be_bytes());
        p.extend_from_slice(&48_u32.to_be_bytes());
        p.extend_from_slice(&38_u32.to_be_bytes());
        p.extend_from_slice(&0_u32.to_be_bytes());
        // Entry 0: Primary
        p.extend_from_slice(&0x0003_0000_u32.to_be_bytes());
        p.extend_from_slice(&prim_len.to_be_bytes());
        p.extend_from_slice(&0_u32.to_be_bytes());
        p.extend_from_slice(&0_u32.to_be_bytes());
        // Entry 1: Thumbnail
        p.extend_from_slice(&0x0001_0001_u32.to_be_bytes());
        p.extend_from_slice(&thumb_len.to_be_bytes());
        p.extend_from_slice(&thumb_off.to_be_bytes());
        p.extend_from_slice(&0_u32.to_be_bytes());
        // Entry 2: Gain map
        p.extend_from_slice(&0_u32.to_be_bytes());
        p.extend_from_slice(&gm_len.to_be_bytes());
        p.extend_from_slice(&gm_off.to_be_bytes());
        p.extend_from_slice(&0_u32.to_be_bytes());
        p
    };

    let dummy_mpf = build_mpf3(0, 0, 0, 0, 0);
    let prim_dummy = encode_solid_blocks_jpeg(
        1,
        1,
        &[[255, 255, 255]],
        &[(0xE1, prim_xmp_app1.clone()), (0xE2, dummy_mpf)],
    );
    let mpf_sig_pos = prim_dummy
        .windows(4)
        .position(|w| w == b"MPF\0")
        .expect("MPF marker present");
    let mpf_origin = mpf_sig_pos + 4;
    let thumb_off = u32::try_from(prim_dummy.len() - mpf_origin).expect("thumb_off fits u32");
    let thumb_len = u32::try_from(thumb_jpeg.len()).expect("thumb_len fits u32");
    let gm_off = thumb_off + thumb_len;
    let gm_len = u32::try_from(gm_jpeg.len()).expect("gm_len fits u32");
    let real_mpf = build_mpf3(
        u32::try_from(prim_dummy.len()).expect("prim len"),
        thumb_off,
        thumb_len,
        gm_off,
        gm_len,
    );
    let mut file = encode_solid_blocks_jpeg(
        1,
        1,
        &[[255, 255, 255]],
        &[(0xE1, prim_xmp_app1), (0xE2, real_mpf)],
    );
    file.extend_from_slice(&thumb_jpeg);
    file.extend_from_slice(&gm_jpeg);

    let hdr = decode_memory_with_rendition(&file, limits(), Rendition::Hdr)
        .expect("decode Ultra HDR JPEG with MPF thumbnail before gain map");
    assert!(hdr.hdr_source);
    assert!(matches!(
        hdr.gain_map,
        Some(GainMapStatus::Applied {
            base: Rendition::Sdr,
            headroom_stops
        }) if (headroom_stops - 2.0).abs() < 1.0e-4
    ));
    assert_near(
        coarse_pixel(&hdr, 0, 0)[0],
        4.0,
        0.15,
        "selected Entry 2 gain map (4x)",
    );
}

// ============================================================================
// Phase 3 tests: JXR, GIF, BMP, ICO, SVG/SVGZ, Netpbm/PFM, sniffing & bombs
// ============================================================================

#[test]
fn jxr_scrgb_hdr_f16_preserves_80nit_scale_highlights_and_negative_wide_gamut() {
    use jxr::{ChannelLayout, EncodeRequest, PixelFormat, SourceImage, SourceSamples};

    // 4x1 scRGB 16-bit float pixels (BT.709 primaries, 1.0 = 80 nits):
    //   (0, 0): (1.0, 1.0, 1.0)    -> 80 nits white = 80/203 = 0.3941
    //   (1, 0): (5.0, 5.0, 5.0)    -> 400 nits HDR highlight = 400/203 = 1.9704
    //   (2, 0): (-0.25, 1.0, 0.0)  -> wide-gamut negative Rec.709 R surviving BT.709->BT.2020:
    //                                 BT.2020 = (0.17243, 0.90227, 0.08392)
    //                                 scaled 80/203 = (0.06795, 0.35557, 0.03307)
    //                                 (clamping -0.25 before matrix would give R=0.12977)
    //   (3, 0): (0.0, 0.0, 0.0)    -> black
    let f16_pixels: Vec<u16> = [
        1.0_f32, 1.0, 1.0, 5.0, 5.0, 5.0, -0.25, 1.0, 0.0, 0.0, 0.0, 0.0,
    ]
    .into_iter()
    .map(|v| half::f16::from_f32(v).to_bits())
    .collect();

    let source = SourceImage::new(
        4,
        1,
        PixelFormat::F16(ChannelLayout::Rgb),
        SourceSamples::F16(&f16_pixels),
    )
    .expect("valid JXR F16 source");
    let encoded =
        jxr::encode(&source, &EncodeRequest::lossless()).expect("encode lossless F16 JXR");
    assert_eq!(detect_format(&encoded, None), Some(ImageFormat::Jxr));

    let decoded = decode_memory(&encoded, limits()).expect("decode JXR scRGB F16");
    assert_eq!(decoded.width, 4);
    assert_eq!(decoded.height, 1);
    assert_eq!(decoded.source_dynamic_range, SourceDynamicRange::Linear);
    assert!(decoded.hdr_source);
    assert_eq!(
        decoded.linear_unit,
        Some(LinearUnit {
            nits: 80.0,
            assumed: true,
        })
    );

    let p0 = coarse_pixel(&decoded, 0, 0);
    assert_near(p0[0], 0.394_09, 0.002, "80-nit white R");
    assert_near(p0[1], 0.394_09, 0.002, "80-nit white G");
    assert_near(p0[2], 0.394_09, 0.002, "80-nit white B");
    assert_near(p0[3], 1.0, 1.0e-5, "opaque alpha");

    let p1 = coarse_pixel(&decoded, 1, 0);
    assert_near(p1[0], 1.970_44, 0.01, "400-nit HDR highlight R");
    assert_near(p1[1], 1.970_44, 0.01, "400-nit HDR highlight G");
    assert_near(p1[2], 1.970_44, 0.01, "400-nit HDR highlight B");

    let p2 = coarse_pixel(&decoded, 2, 0);
    assert_near(
        p2[0],
        0.067_95,
        0.002,
        "wide-gamut negative R post-matrix R",
    );
    assert_near(
        p2[1],
        0.355_57,
        0.002,
        "wide-gamut negative R post-matrix G",
    );
    assert_near(
        p2[2],
        0.033_07,
        0.002,
        "wide-gamut negative R post-matrix B",
    );
}

#[test]
fn jxr_scrgb_f32_overflow_and_non_finite_safety() {
    use jxr::{ChannelLayout, EncodeRequest, PixelFormat, SourceImage, SourceSamples};

    // 2x1 32-bit float JXR with extreme finite magnitudes that overflow f16.
    let f32_pixels = [1.0e10_f32, -1.0e10, 0.0, 2.5, 2.5, 2.5];
    let source = SourceImage::new(
        2,
        1,
        PixelFormat::F32(ChannelLayout::Rgb),
        SourceSamples::F32(&f32_pixels),
    )
    .expect("valid JXR F32 source");
    let encoded =
        jxr::encode(&source, &EncodeRequest::lossless()).expect("encode lossless F32 JXR");
    let decoded = decode_memory(&encoded, limits()).expect("decode JXR scRGB F32");

    let extreme = canonical_pixel(&decoded, 0, 0);
    for (idx, value) in extreme[..3].iter().enumerate() {
        assert!(
            value.is_finite() && (-MAX_FINITE_F16..=MAX_FINITE_F16).contains(value),
            "channel {idx} out of finite f16 range: {value}"
        );
    }
    let white = coarse_pixel(&decoded, 1, 0);
    // 2.5 * 80 / 203 = 0.98522
    assert_near(white[0], 0.985_22, 0.005, "200-nit F32 JXR R");

    // Also verify NaN/+Inf/-Inf sanitization in the linear scRGB pipeline contract.
    let raw = super::pipeline::RawImage {
        svg: None,
        width: 2,
        height: 1,
        pixels: super::pipeline::PixelData::F32 {
            samples: vec![
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                1.0e38,
                -1.0e38,
                f32::NAN,
            ],
            channels: 3,
        },
        alpha: super::pipeline::AlphaMode::Opaque,
        is_cmyk: false,
        orientation: super::pipeline::Orientation::Identity,
        color: super::pipeline::ColorSpec::linear_rec709(),
        intensity_target: None,
        linear_unit: Some(LinearUnit {
            nits: 80.0,
            assumed: true,
        }),
        exif: None,
        xmp: None,
        sanitize_non_finite: true,
        clamp_to_nominal_range: false,
        gain_map: None,
    };
    let sanitized = super::pipeline::finalize(raw, limits(), None, &|| Rendition::Hdr)
        .expect("sanitize NaN/Inf");
    for x in 0..2 {
        let px = canonical_pixel(&sanitized, x, 0);
        for value in px {
            assert!(
                value.is_finite() && (-MAX_FINITE_F16..=MAX_FINITE_F16).contains(&value),
                "non-finite or out-of-range pixel at x={x}: {px:?}"
            );
        }
    }
}

#[test]
fn jxr_sdr_u8_and_u16_decode_as_sdr() {
    use jxr::{ChannelLayout, EncodeRequest, PixelFormat, SourceImage, SourceSamples};

    // 2x1 8-bit SDR sRGB: pure red + pure white.
    let u8_pixels = [255_u8, 0, 0, 255, 255, 255];
    let src8 = SourceImage::new(
        2,
        1,
        PixelFormat::U8(ChannelLayout::Rgb),
        SourceSamples::U8(&u8_pixels),
    )
    .expect("valid U8 JXR");
    let enc8 = jxr::encode(&src8, &EncodeRequest::lossless()).expect("encode U8 JXR");
    let dec8 = decode_memory(&enc8, limits()).expect("decode U8 JXR");
    assert_eq!(dec8.source_dynamic_range, SourceDynamicRange::Sdr);
    assert!(!dec8.hdr_source);
    assert_eq!(dec8.linear_unit, None);
    let red = coarse_pixel(&dec8, 0, 0);
    assert_near(red[0], 0.6274, 0.005, "JXR U8 sRGB red -> BT.2020 R");
    assert_near(red[1], 0.0691, 0.005, "JXR U8 sRGB red -> BT.2020 G");
    assert_near(red[2], 0.0164, 0.005, "JXR U8 sRGB red -> BT.2020 B");

    // 1x1 16-bit unsigned SDR sRGB: pure green.
    let u16_pixels = [0_u16, 65_535, 0];
    let src16 = SourceImage::new(
        1,
        1,
        PixelFormat::U16(ChannelLayout::Rgb),
        SourceSamples::U16(&u16_pixels),
    )
    .expect("valid U16 JXR");
    let enc16 = jxr::encode(&src16, &EncodeRequest::lossless()).expect("encode U16 JXR");
    let dec16 = decode_memory(&enc16, limits()).expect("decode U16 JXR");
    assert_eq!(dec16.source_dynamic_range, SourceDynamicRange::Sdr);
    assert!(!dec16.hdr_source);
    let green = coarse_pixel(&dec16, 0, 0);
    assert_near(green[0], 0.3293, 0.005, "JXR U16 sRGB green -> BT.2020 R");
    assert_near(green[1], 0.9195, 0.005, "JXR U16 sRGB green -> BT.2020 G");
    assert_near(green[2], 0.0880, 0.005, "JXR U16 sRGB green -> BT.2020 B");
}

#[test]
fn gif_composites_offset_frame_1_and_transparency_onto_logical_canvas() {
    let palette = [
        0_u8, 0, 0, // index 0: transparent
        255, 0, 0, // index 1: pure red
        0, 0, 255, // index 2: pure blue
    ];
    let mut gif_bytes = Vec::new();
    {
        let mut encoder = gif::Encoder::new(&mut gif_bytes, 4, 4, &palette).expect("gif encoder");
        let mut frame = gif::Frame {
            width: 2,
            height: 2,
            left: 1,
            top: 2,
            transparent: Some(0),
            buffer: std::borrow::Cow::Borrowed(&[0, 1, 2, 0]),
            ..gif::Frame::default()
        };
        frame.dispose = gif::DisposalMethod::Keep;
        encoder.write_frame(&frame).expect("write gif frame");
    }
    assert_eq!(detect_format(&gif_bytes, None), Some(ImageFormat::Gif));

    let decoded = decode_memory(&gif_bytes, limits()).expect("decode offset transparent GIF");
    assert_eq!((decoded.width, decoded.height), (4, 4));
    assert_eq!(decoded.source_dynamic_range, SourceDynamicRange::Sdr);

    // Outside frame 1 rect -> transparent canvas.
    assert_eq!(coarse_pixel(&decoded, 0, 0), [0.0, 0.0, 0.0, 0.0]);
    assert_eq!(coarse_pixel(&decoded, 3, 3), [0.0, 0.0, 0.0, 0.0]);
    // Inside frame 1 at (1, 2) = index 0 (transparent).
    assert_eq!(coarse_pixel(&decoded, 1, 2), [0.0, 0.0, 0.0, 0.0]);
    // Inside frame 1 at (2, 2) = index 1 (pure sRGB red).
    let red = coarse_pixel(&decoded, 2, 2);
    assert_near(red[0], 0.6274, 0.005, "GIF red R");
    assert_near(red[1], 0.0691, 0.005, "GIF red G");
    assert_near(red[2], 0.0164, 0.005, "GIF red B");
    assert_near(red[3], 1.0, 1.0e-5, "GIF red A");
    // Inside frame 1 at (1, 3) = index 2 (pure sRGB blue).
    let blue = coarse_pixel(&decoded, 1, 3);
    assert_near(blue[0], 0.0433, 0.005, "GIF blue R");
    assert_near(blue[1], 0.0114, 0.005, "GIF blue G");
    assert_near(blue[2], 0.8956, 0.005, "GIF blue B");
    assert_near(blue[3], 1.0, 1.0e-5, "GIF blue A");
}

fn build_bmp(
    width: i32,
    height: i32,
    bpp: u16,
    compression: u32,
    extra_dib: &[u8],
    pixels: &[u8],
) -> Vec<u8> {
    let dib_size = u32::try_from(40 + extra_dib.len()).expect("dib size fits u32");
    let pixel_offset = 14 + dib_size;
    let file_size = pixel_offset + u32::try_from(pixels.len()).expect("pixel len fits u32");
    let mut out = Vec::with_capacity(file_size as usize);
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&file_size.to_le_bytes());
    out.extend_from_slice(&0_u32.to_le_bytes());
    out.extend_from_slice(&pixel_offset.to_le_bytes());
    // BITMAPINFOHEADER (40 bytes)
    out.extend_from_slice(&dib_size.to_le_bytes());
    out.extend_from_slice(&width.to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    out.extend_from_slice(&1_u16.to_le_bytes()); // planes
    out.extend_from_slice(&bpp.to_le_bytes());
    out.extend_from_slice(&compression.to_le_bytes());
    out.extend_from_slice(&0_u32.to_le_bytes()); // image size
    out.extend_from_slice(&0_u32.to_le_bytes()); // xppm
    out.extend_from_slice(&0_u32.to_le_bytes()); // yppm
    out.extend_from_slice(&0_u32.to_le_bytes()); // colors used
    out.extend_from_slice(&0_u32.to_le_bytes()); // important colors
    out.extend_from_slice(extra_dib);
    out.extend_from_slice(pixels);
    out
}

#[test]
fn bmp_handles_bottom_up_top_down_alpha_and_rle8() {
    // 1. Bottom-up 2x2 24-bit BMP (row stride = 8 bytes: 2*3 + 2 pad).
    // Row 0 in file = bottom row: (blue, white). Row 1 in file = top row: (red, green).
    let pixels_24 = [
        255_u8, 0, 0, 255, 255, 255, 0, 0, // bottom row (BGR)
        0, 0, 255, 0, 255, 0, 0, 0, // top row (BGR)
    ];
    let bmp_bu = build_bmp(2, 2, 24, 0, &[], &pixels_24);
    assert_eq!(detect_format(&bmp_bu, None), Some(ImageFormat::Bmp));
    let dec_bu = decode_memory(&bmp_bu, limits()).expect("decode bottom-up 24-bit BMP");
    assert_near(
        coarse_pixel(&dec_bu, 0, 0)[0],
        0.6274,
        0.005,
        "BMP top-left red",
    );
    assert_near(
        coarse_pixel(&dec_bu, 0, 1)[2],
        0.8956,
        0.005,
        "BMP bottom-left blue",
    );

    // 2. Top-down 2x1 32-bit BMP (height = -1) with straight alpha (BGRA).
    // Pixel 0: white @ 50.2% alpha (128/255 = 0.50196), Pixel 1: fully transparent.
    let pixels_32 = [255_u8, 255, 255, 128, 0, 0, 255, 0];
    let bmp_td = build_bmp(2, -1, 32, 0, &[], &pixels_32);
    let dec_td = decode_memory(&bmp_td, limits()).expect("decode top-down 32-bit BMP");
    let semi = coarse_pixel(&dec_td, 0, 0);
    assert_near(semi[0], 0.501_96, 0.005, "BMP premultiplied coarse white R");
    assert_near(semi[3], 0.501_96, 0.003, "BMP premultiplied coarse A");
    let canon = canonical_pixel(&dec_td, 0, 0);
    assert_near(canon[0], 0.501_96, 0.005, "BMP premultiplied canonical R");
    assert_eq!(coarse_pixel(&dec_td, 1, 0), [0.0, 0.0, 0.0, 0.0]);

    // 3. 8-bit BI_RLE8 2x2 BMP with 2-entry palette (0 = blue, 1 = red).
    let mut rle_bmp = Vec::new();
    let palette = [
        255_u8, 0, 0, 0, // index 0 = blue (BGRA)
        0, 0, 255, 0, // index 1 = red (BGRA)
    ];
    let rle_data = [
        2_u8, 0, // bottom row: 2x index 0 (blue)
        0, 0, // EOL
        2, 1, // top row: 2x index 1 (red)
        0, 1, // EOB
    ];
    let pixel_offset = u32::try_from(14 + 40 + palette.len()).expect("offset fits u32");
    let file_size = pixel_offset + u32::try_from(rle_data.len()).expect("rle len fits u32");
    rle_bmp.extend_from_slice(b"BM");
    rle_bmp.extend_from_slice(&file_size.to_le_bytes());
    rle_bmp.extend_from_slice(&0_u32.to_le_bytes());
    rle_bmp.extend_from_slice(&pixel_offset.to_le_bytes());
    rle_bmp.extend_from_slice(&40_u32.to_le_bytes());
    rle_bmp.extend_from_slice(&2_i32.to_le_bytes());
    rle_bmp.extend_from_slice(&2_i32.to_le_bytes());
    rle_bmp.extend_from_slice(&1_u16.to_le_bytes());
    rle_bmp.extend_from_slice(&8_u16.to_le_bytes());
    rle_bmp.extend_from_slice(&1_u32.to_le_bytes()); // BI_RLE8
    rle_bmp.extend_from_slice(&0_u32.to_le_bytes());
    rle_bmp.extend_from_slice(&0_u32.to_le_bytes());
    rle_bmp.extend_from_slice(&0_u32.to_le_bytes());
    rle_bmp.extend_from_slice(&2_u32.to_le_bytes()); // colors_used
    rle_bmp.extend_from_slice(&0_u32.to_le_bytes());
    rle_bmp.extend_from_slice(&palette);
    rle_bmp.extend_from_slice(&rle_data);

    let dec_rle = decode_memory(&rle_bmp, limits()).expect("decode BI_RLE8 BMP");
    assert_near(
        coarse_pixel(&dec_rle, 0, 0)[0],
        0.6274,
        0.005,
        "RLE8 top row red",
    );
    assert_near(
        coarse_pixel(&dec_rle, 0, 1)[2],
        0.8956,
        0.005,
        "RLE8 bottom row blue",
    );
}

fn build_ico(entries: &[(u8, u8, u16, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&0_u16.to_le_bytes()); // reserved
    out.extend_from_slice(&1_u16.to_le_bytes()); // type = ICO
    let entry_count = u16::try_from(entries.len()).expect("entry count fits u16");
    out.extend_from_slice(&entry_count.to_le_bytes());
    let mut offset = 6_u32 + u32::from(entry_count) * 16;
    for &(w, h, bpp, data) in entries {
        let data_len = u32::try_from(data.len()).expect("data len fits u32");
        out.push(w);
        out.push(h);
        out.push(0); // color count
        out.push(0); // reserved
        out.extend_from_slice(&1_u16.to_le_bytes()); // planes
        out.extend_from_slice(&bpp.to_le_bytes());
        out.extend_from_slice(&data_len.to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
        offset += data_len;
    }
    for &(_, _, _, data) in entries {
        out.extend_from_slice(data);
    }
    out
}

#[test]
fn ico_selects_highest_resolution_png_and_supports_dib_with_and_mask() {
    // 1. Build a 2x1 24-bit ICO DIB (doubled height = 2) with AND mask:
    //    pixel (0, 0) = green, AND mask bit = 1 (transparent)
    //    pixel (1, 0) = red,   AND mask bit = 0 (opaque)
    let mut dib = Vec::new();
    dib.extend_from_slice(&40_u32.to_le_bytes());
    dib.extend_from_slice(&2_i32.to_le_bytes()); // width = 2
    dib.extend_from_slice(&2_i32.to_le_bytes()); // doubled height = 2 (actual = 1)
    dib.extend_from_slice(&1_u16.to_le_bytes());
    dib.extend_from_slice(&24_u16.to_le_bytes());
    dib.extend_from_slice(&0_u32.to_le_bytes()); // BI_RGB
    dib.extend_from_slice(&0_u32.to_le_bytes());
    dib.extend_from_slice(&0_u32.to_le_bytes());
    dib.extend_from_slice(&0_u32.to_le_bytes());
    dib.extend_from_slice(&0_u32.to_le_bytes());
    dib.extend_from_slice(&0_u32.to_le_bytes());
    // XOR row (2 pixels * 3 bytes + 2 pad = 8 bytes): BGR green, BGR red
    dib.extend_from_slice(&[0, 255, 0, 0, 0, 255, 0, 0]);
    // AND mask row (4-byte aligned): MSB=1 (transparent), bit 6=0 (opaque) -> 0x80
    dib.extend_from_slice(&[0x80, 0, 0, 0]);

    let ico_dib = build_ico(&[(2, 1, 24, &dib)]);
    assert_eq!(detect_format(&ico_dib, None), Some(ImageFormat::Ico));
    let dec_dib = decode_memory(&ico_dib, limits()).expect("decode DIB ICO with AND mask");
    assert_eq!((dec_dib.width, dec_dib.height), (2, 1));
    assert_eq!(coarse_pixel(&dec_dib, 0, 0), [0.0, 0.0, 0.0, 0.0]);
    let p1 = coarse_pixel(&dec_dib, 1, 0);
    assert_near(p1[0], 0.6274, 0.005, "ICO DIB opaque red R");
    assert_near(p1[3], 1.0, 1.0e-5, "ICO DIB opaque red A");

    // 2. Multi-entry ICO with the 2x1 DIB + a larger 4x4 embedded PNG (pure blue).
    let png_pixels = [0_u8, 0, 255, 255].repeat(16);
    let embedded_png = encode_png(4, 4, PngColorType::Rgba, BitDepth::Eight, &png_pixels, &[]);
    let ico_multi = build_ico(&[(2, 1, 24, &dib), (4, 4, 32, &embedded_png)]);
    let dec_multi = decode_memory(&ico_multi, limits()).expect("decode multi-entry ICO");
    assert_eq!((dec_multi.width, dec_multi.height), (4, 4));
    let blue = coarse_pixel(&dec_multi, 0, 0);
    assert_near(blue[2], 0.8956, 0.005, "ICO selected 4x4 PNG blue B");
}

fn viewport_pixel(bytes: &[u8], width: usize, x: usize, y: usize) -> [f32; 4] {
    let offset = (y * width + x) * crate::decode::CANONICAL_BYTES_PER_PIXEL;
    std::array::from_fn(|channel| {
        let i = offset + channel * 2;
        half::f16::from_le_bytes([bytes[i], bytes[i + 1]]).to_f32()
    })
}

#[test]
fn svg_preview_floor_respects_decode_and_prefetch_limits() {
    let square = br#"<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24"/>"#;
    let wide = br#"<svg xmlns="http://www.w3.org/2000/svg" width="48" height="24"/>"#;
    for (bytes, width, height) in [(square, 24, 1024), (wide, 48, 512)] {
        let image = decode_memory(bytes, limits()).expect("decode icon");
        assert_eq!((image.width, image.height), (width, 24));
        assert_eq!(image.store.dimensions(), (1024, height));
        let source = image.svg.as_ref().expect("retained SVG");
        assert_eq!(source.logical_dimensions(), (width, 24));
        assert_eq!(source.limits(), limits());
        assert!(source.retained_bytes() >= bytes.len() * 2);
        assert_eq!(
            image.memory_cost_bytes,
            image.store.memory_cost_bytes() + source.retained_bytes()
        );
    }

    let tight = DecodeLimits::from_memory_ceiling_mib(1);
    let image = decode_memory(square, tight).expect("reduce preview to fit");
    let (w, h) = image.store.dimensions();
    assert_eq!(w, h);
    assert!((24..1024).contains(&w));
    let tree_bytes =
        crate::units::u64_from_usize(image.svg.as_ref().expect("retained tree").retained_bytes());
    super::pipeline::validate_image_memory(
        w,
        h,
        4,
        u64::from(w) * u64::from(h) * 4 + tree_bytes,
        tight,
        None,
    )
    .expect("tree, pixmap and conversion fit");
    let xml_floor = square.len() * 2;
    let tiny = DecodeLimits {
        memory_ceiling_bytes: xml_floor - 1,
    };
    assert!(matches!(
        decode_memory(square, tiny),
        Err(DecodeError::OutputMemoryLimit { required, limit })
            if required == crate::units::u64_from_usize(xml_floor) && limit == required - 1
    ));
    let prefetch = |budget| {
        super::decode_non_jxl(ImageFormat::Svg, square, limits(), Some(budget), &|| {
            Rendition::Hdr
        })
    };
    let budget = 24 * 128 * 128 + tree_bytes;
    let image = prefetch(budget).expect("reduce preview for prefetch");
    assert_eq!(image.store.dimensions(), (128, 128));
    assert_eq!(
        crate::units::u64_from_usize(image.memory_cost_bytes),
        budget
    );
    let smaller = prefetch(budget - 1).expect("shrink preview by one pixel per axis");
    assert_eq!(smaller.store.dimensions(), (127, 127));
    assert!(crate::units::u64_from_usize(smaller.memory_cost_bytes) < budget);
    for (cap, expected) in [
        (tree_bytes - 1, tree_bytes),
        (tree_bytes + 23, tree_bytes + 24),
    ] {
        assert!(matches!(prefetch(cap),
            Err(DecodeError::PrefetchTooLarge { required, available }) if required == expected && available == cap
        ));
    }
}

#[test]
fn svg_nested_use_charges_expanded_paths_against_decode_and_prefetch_limits() {
    use std::fmt::Write;

    let mut xml = String::from(
        r#"<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
            width="1024" height="1"><defs><path id="p0" d="M0 0H1V1Z"/>"#,
    );
    for i in 1..=11 {
        let prev = i - 1;
        write!(
            xml,
            r##"<g id="p{i}"><use xlink:href="#p{prev}"/><use xlink:href="#p{prev}"/></g>"##
        )
        .expect("write nested use");
    }
    xml.push_str(r##"</defs><use xlink:href="#p11"/></svg>"##);
    let image = decode_memory(xml.as_bytes(), limits()).expect("decode expanded SVG");
    let retained = image.svg.as_ref().expect("retained tree").retained_bytes();
    assert!(retained >= 2048 * size_of::<resvg::usvg::Path>());

    let cap = 64 * 1024;
    assert!(xml.len() * 2 < cap);
    let tight = DecodeLimits {
        memory_ceiling_bytes: cap,
    };
    assert!(matches!(
        decode_memory(xml.as_bytes(), tight),
        Err(DecodeError::DecoderMemoryLimit { limit }) if limit == cap
    ));
    let prefetch = super::svg::decode(
        xml.as_bytes(),
        limits(),
        DecodeTarget::Image {
            maximum_retained_bytes: Some(crate::units::u64_from_usize(cap)),
        },
    );
    assert!(matches!(
        prefetch,
        Err(DecodeError::PrefetchTooLarge { required, .. })
            if required == crate::units::u64_from_usize(retained)
    ));
}

#[test]
fn svg_logical_dimensions_cap_extreme_canvases_proportionally() {
    let svg = br#"<svg xmlns="http://www.w3.org/2000/svg" width="1e9" height="5e8"/>"#;
    let image = decode_memory(svg, DecodeLimits::from_memory_ceiling_mib(2)).expect("large SVG");
    let source = image.svg.as_ref().expect("retained tree");
    assert_eq!(source.intrinsic_size(), (1.0e9, 5.0e8));
    assert_eq!(source.logical_dimensions(), (262_144, 131_072));
    assert_eq!((image.width, image.height), source.logical_dimensions());
    assert!(image.store.dimensions().0 <= 8192);
}

#[test]
fn svg_viewport_aligns_fractional_canvas_and_matches_canonical_color() {
    let svg = br##"<svg xmlns="http://www.w3.org/2000/svg" width="4.4" height="2.2">
        <rect width="2.2" height="2.2" fill="white"/>
        <rect x="2.2" width="1.1" height="2.2" fill="#00ff00" fill-opacity="0.5"/>
        <rect x="3.3" width="1.1" height="2.2" fill="#808080"/>
    </svg>"##;
    for rendition in [Rendition::Hdr, Rendition::Sdr] {
        let image = decode_memory_with_rendition(svg, limits(), rendition).expect("decode SVG");
        let source = image.svg.as_ref().expect("retained SVG");
        assert_eq!(source.logical_dimensions(), (4, 2));
        assert_eq!(source.intrinsic_size(), (4.4, 2.2));
        let green = canonical_pixel(&image, 640, 256);
        let gray = canonical_pixel(&image, 896, 256);
        assert_near(green[3], 0.502, 0.001, "alpha");
        assert_near(
            green[1],
            0.9195 * green[3],
            0.001,
            "premultiplied BT.2020 green",
        );
        assert_near(gray[0], 0.21586, 0.001, "linear gray");
        let mut output = vec![255; 8 * 8 * 8];
        // Expected rows show opaque white, half-alpha green, gray and transparent margins.
        for (viewport, center, scale, visible_rows, row) in [
            ((8, 8), (2.0, 1.0), 2.0, 2..6, "WWWWGGgg"), // letterboxed fit
            ((7, 5), (1.5, 0.5), 1.0, 2..4, "..WWGg."),  // snapped 1:1
            ((8, 4), (2.0, 1.0), 4.0, 0..4, "WWWWGGGG"), // zoom
            ((6, 4), (3.25, 1.25), 4.0, 0..4, "GGgggg"), // pan
        ] {
            let bytes = source
                .render_viewport_rgba16f(viewport, center, scale, &mut output, || false)
                .expect("render viewport");
            assert_eq!(bytes, row.trim_matches('.').len() * visible_rows.len() * 4);
            let (w, h) = (viewport.0 as usize, viewport.1 as usize);
            assert_eq!(output.len(), w * h * 8);
            assert_eq!(row.len(), w);
            for y in 0..h {
                for (x, color) in row.bytes().enumerate() {
                    let expected = match color {
                        _ if !visible_rows.contains(&y) => [0.0; 4],
                        b'.' => [0.0; 4],
                        b'W' => [1.0; 4],
                        b'G' => green,
                        b'g' => gray,
                        _ => unreachable!("unknown test color"),
                    };
                    assert_eq!(
                        viewport_pixel(&output, w, x, y),
                        expected,
                        "{viewport:?} ({x}, {y})"
                    );
                }
            }
        }
    }
}

#[test]
fn svg_viewport_clips_overdraw_by_pixel_center_and_clears_reused_output() {
    let svg = br#"<svg xmlns="http://www.w3.org/2000/svg" width="2" height="2">
        <rect x="-10" y="-10" width="20" height="20" fill="white"/>
    </svg>"#;
    let image = decode_memory(svg, DecodeLimits::from_memory_ceiling_mib(1)).expect("decode SVG");
    let source = image.svg.as_ref().expect("retained tree");
    let mut output = Vec::new();
    let bytes = source
        .render_viewport_rgba16f((3, 3), (1.0, 1.0), 1.0, &mut output, || false)
        .expect("half-pixel translation");
    assert_eq!(bytes, 16);
    assert_eq!(viewport_pixel(&output, 3, 0, 0), [1.0; 4]);
    assert_eq!(viewport_pixel(&output, 3, 2, 1), [0.0; 4]);
    assert_eq!(viewport_pixel(&output, 3, 0, 2), [0.0; 4]);
    let bytes = source
        .render_viewport_rgba16f((3, 3), (10.0, 10.0), 1.0, &mut output, || false)
        .expect("off screen");
    assert_eq!(bytes, 0);
    assert_eq!(output, [0; 72]);
}

#[test]
fn svg_viewport_rejects_invalid_geometry_before_rendering() {
    let svg = br#"<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1"/>"#;
    let image = decode_memory(svg, DecodeLimits::from_memory_ceiling_mib(1)).expect("decode SVG");
    let source = image.svg.as_ref().expect("retained tree");
    let mut output = Vec::new();
    for (viewport, center, scale) in [
        ((0, 1), (0.5, 0.5), 1.0),
        ((1, 0), (0.5, 0.5), 1.0),
        ((1, 1), (f64::NAN, 0.5), 1.0),
        ((1, 1), (0.5, f64::INFINITY), 1.0),
        ((1, 1), (0.5, 0.5), 0.0),
        ((1, 1), (0.5, 0.5), f64::NAN),
        ((1, 1), (0.5, 0.5), f64::MAX),
        ((u32::MAX, u32::MAX), (0.5, 0.5), 1.0),
    ] {
        assert!(matches!(
            source.render_viewport_rgba16f(viewport, center, scale, &mut output, || false),
            Err(SvgViewportRenderError::Failed(_))
        ));
    }
}

#[test]
fn svg_viewport_budgets_tree_and_full_output_before_allocating_pixmap() {
    let svg = br#"<svg xmlns="http://www.w3.org/2000/svg" width="128" height="128"/>"#;
    // Output and pixmap alone fit exactly, leaving no room for the tree.
    let tight = DecodeLimits {
        memory_ceiling_bytes: 128 * 128 * (8 + 4),
    };
    let image = decode_memory(svg, tight).expect("decode smaller preview");
    let source = image.svg.as_ref().expect("retained tree");
    let mut output = Vec::new();
    for (viewport, center) in [
        ((128, 128), (64.0, 64.0)),
        // Even an offscreen canvas needs the entire transparent output.
        ((256, 128), (-256.0, 64.0)),
    ] {
        assert!(matches!(
            source.render_viewport_rgba16f(viewport, center, 1.0, &mut output, || false),
            Err(SvgViewportRenderError::EffectBudgetExceeded(
                DecodeError::DecoderMemoryLimit { .. }
            ))
        ));
        assert_eq!(output.capacity(), 0);
    }
    source
        .render_viewport_rgba16f((127, 128), (64.0, 64.0), 1.0, &mut output, || false)
        .expect("smaller viewport fits");
}

#[test]
fn svg_viewport_rejects_expensive_effects_and_can_render_again() {
    let pattern = br#"<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16">
        <defs><pattern id="p" width="256" height="256" patternUnits="userSpaceOnUse">
            <rect width="16" height="16" fill="red"/>
        </pattern></defs>
        <rect width="16" height="16" fill="url(#p)"/>
    </svg>"#;
    // The isolated parent spans both i32 extremes. Its nested filter must
    // still be charged against the budget after clipping to the viewport.
    let filter = br#"<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16">
        <defs><filter id="f" x="-200%" y="-200%" width="500%" height="500%">
            <feGaussianBlur stdDeviation="1"/>
        </filter></defs>
        <g opacity="0.9"><rect width="16" height="16" filter="url(#f)"/></g>
    </svg>"#;
    for bytes in [pattern.as_slice(), filter.as_slice()] {
        let image = decode_memory(bytes, DecodeLimits::from_memory_ceiling_mib(2))
            .expect("retry at intrinsic size");
        assert_eq!(image.store.dimensions(), (16, 16));
        let source = image.svg.as_ref().expect("retained tree");
        let mut output = Vec::new();
        let result =
            source.render_viewport_rgba16f((128, 128), (7.0, 9.0), 1.0e9, &mut output, || false);
        assert!(
            matches!(result, Err(SvgViewportRenderError::EffectBudgetExceeded(_))),
            "{result:?}"
        );
        assert_eq!(
            output.capacity(),
            0,
            "reject before allocating viewport output"
        );
        source
            .render_viewport_rgba16f((16, 16), (8.0, 8.0), 1.0, &mut output, || false)
            .expect("recover at 1:1");
    }
}

#[test]
fn svg_viewport_budgets_every_link_of_mask_and_clip_path_chains() {
    // At 1024x1024 each RGBA pixmap is 4 MiB. resvg keeps every link of a
    // chain alive while it applies the next, and adds a 1 MiB alpha mask.
    // Beside the 8 MiB output about 16.5 MiB remain: the canvas, the group
    // layer and one link (13 MiB) fit, but a second link (17 MiB) doesn't.
    let limits = DecodeLimits {
        memory_ceiling_bytes: 49 * 512 * 1024,
    };
    let masks = r#"<mask id="a"><rect width="64" height="64" fill="white"/></mask>
        <mask id="b" mask="url(#a)"><rect width="64" height="64" fill="white"/></mask>"#;
    let clip_paths = r#"<clipPath id="a"><rect width="64" height="64"/></clipPath>
        <clipPath id="b" clip-path="url(#a)"><rect width="64" height="64"/></clipPath>"#;
    for (defs, property) in [(masks, "mask"), (clip_paths, "clip-path")] {
        for (id, fits) in [("a", true), ("b", false)] {
            let svg = format!(
                r#"<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64">
                    <defs>{defs}</defs>
                    <rect width="64" height="64" {property}="url(#{id})"/>
                </svg>"#
            );
            let image = decode_memory(svg.as_bytes(), limits).expect("decode a preview");
            let source = image.svg.as_ref().expect("retained tree");
            let mut output = Vec::new();
            let result = source.render_viewport_rgba16f(
                (1024, 1024),
                (32.0, 32.0),
                16.0,
                &mut output,
                || false,
            );
            if fits {
                assert_eq!(result.expect("one link fits"), 1024 * 1024 * 4);
            } else {
                assert!(
                    matches!(
                        result,
                        Err(SvgViewportRenderError::EffectBudgetExceeded(
                            DecodeError::DecoderMemoryLimit { .. }
                        ))
                    ),
                    "{property}: {result:?}"
                );
            }
        }
    }
}

#[test]
fn svg_patterns_are_sized_at_their_paint_sites() {
    // The viewBox maps the 8192-unit tile to 32 px, so filling 512x512 needs
    // a 512 px tile, not the 131072 px one the canvas transform alone implies.
    let svg =
        br#"<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32" viewBox="0 0 8192 8192">
        <defs><pattern id="p" width="8192" height="8192" patternUnits="userSpaceOnUse">
            <rect width="4096" height="4096" fill="white"/>
        </pattern></defs>
        <rect width="8192" height="8192" fill="url(#p)"/>
    </svg>"#;
    let image = decode_memory(svg, limits()).expect("decode SVG");
    let source = image.svg.as_ref().expect("retained tree");
    let mut output = Vec::new();
    source
        .render_viewport_rgba16f((512, 512), (16.0, 16.0), 16.0, &mut output, || false)
        .expect("render the tile sharply");
    for (x, y, expected) in [
        (250, 250, [1.0; 4]),
        (262, 250, [0.0; 4]),
        (250, 262, [0.0; 4]),
        (500, 500, [0.0; 4]),
    ] {
        assert_eq!(viewport_pixel(&output, 512, x, y), expected, "({x}, {y})");
    }
}

#[test]
fn svg_viewport_keeps_the_preview_when_a_pattern_tile_vanishes() {
    let svg = br#"<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024">
        <defs><pattern id="p" width="1" height="1" patternUnits="userSpaceOnUse">
            <rect width="1" height="1" fill="white"/>
        </pattern></defs>
        <rect width="1024" height="1024" fill="url(#p)"/>
    </svg>"#;
    let image = decode_memory(svg, limits()).expect("decode with 1 px tiles");
    let source = image.svg.as_ref().expect("retained tree");
    let mut output = Vec::new();
    // At 0.25x each tile rounds to zero pixels, and resvg would skip the fill.
    let result =
        source.render_viewport_rgba16f((256, 256), (512.0, 512.0), 0.25, &mut output, || false);
    assert!(
        matches!(result, Err(SvgViewportRenderError::Unfaithful(_))),
        "{result:?}"
    );
    source
        .render_viewport_rgba16f((256, 256), (128.0, 128.0), 1.0, &mut output, || false)
        .expect("1 px tiles render");
    assert_eq!(viewport_pixel(&output, 256, 100, 100), [1.0; 4]);
}

#[test]
fn svg_viewport_keeps_the_preview_when_a_filter_offset_reaches_past_the_margin() {
    // The copy lands 500 units right of its source. resvg crops filter
    // layers two render sizes beyond the view, so a 100 px wide view at 2x
    // loses the source, while a 1000 px wide one keeps it.
    let offset = br#"<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="100">
        <defs><filter id="f" filterUnits="userSpaceOnUse" x="0" y="0" width="1000" height="100">
            <feOffset dx="500"/>
        </filter></defs>
        <rect width="10" height="100" fill="white" filter="url(#f)"/>
    </svg>"#;
    let image = decode_memory(offset, limits()).expect("decode offset filter");
    let source = image.svg.as_ref().expect("retained tree");
    let mut output = Vec::new();
    let result =
        source.render_viewport_rgba16f((100, 100), (505.0, 50.0), 2.0, &mut output, || false);
    assert!(
        matches!(result, Err(SvgViewportRenderError::Unfaithful(_))),
        "{result:?}"
    );
    source
        .render_viewport_rgba16f((1000, 100), (500.0, 50.0), 1.0, &mut output, || false)
        .expect("source within the margin");
    assert_eq!(viewport_pixel(&output, 1000, 505, 50), [1.0; 4]);

    // A drop shadow's layer reaches far past the crop at 64x too, but its
    // 2-unit offset and blur stay local.
    let shadow = br#"<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="100">
        <defs><filter id="f">
            <feGaussianBlur in="SourceAlpha" stdDeviation="1"/>
            <feOffset dx="2" dy="2"/>
            <feMerge><feMergeNode/><feMergeNode in="SourceGraphic"/></feMerge>
        </filter></defs>
        <rect width="1000" height="100" fill="white" filter="url(#f)"/>
    </svg>"#;
    let image = decode_memory(shadow, limits()).expect("decode drop shadow");
    let source = image.svg.as_ref().expect("retained tree");
    source
        .render_viewport_rgba16f((100, 100), (505.0, 50.0), 64.0, &mut output, || false)
        .expect("render the drop shadow sharply");
    assert_eq!(viewport_pixel(&output, 100, 50, 50), [1.0; 4]);
}

#[test]
fn svg_viewport_keeps_the_preview_when_a_tile_cell_is_filled_from_past_the_crop() {
    // At 2x around x = 505, resvg crops the layer to x = 380..630. The tile
    // cell at 615..625 lies inside it, but the offset fills the cell from
    // 665..675, past the crop. The 50-unit move alone fits the margin.
    let svg = |cell_x: i32, dx: i32| {
        let x = cell_x - dx;
        format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="100">
                <defs><filter id="f" filterUnits="userSpaceOnUse" x="0" y="0" width="1000" height="100">
                    <feOffset dx="{dx}" x="{cell_x}" width="10" result="cell"/>
                    <feTile in="cell"/>
                </filter></defs>
                <rect x="{x}" width="10" height="100" fill="white" filter="url(#f)"/>
            </svg>"#
        )
    };
    let mut output = Vec::new();

    let image = decode_memory(svg(615, -50).as_bytes(), limits()).expect("decode tiled offset");
    // The preview tiles the cell across the canvas, view center included.
    assert_eq!(canonical_pixel(&image, 512, 51), [1.0; 4]);
    let source = image.svg.as_ref().expect("retained tree");
    let result =
        source.render_viewport_rgba16f((100, 100), (505.0, 50.0), 2.0, &mut output, || false);
    assert!(
        matches!(result, Err(SvgViewportRenderError::Unfaithful(_))),
        "{result:?}"
    );

    // A cell at 560..570, filled from 510..520, needs nothing past the crop
    // in either direction of the move.
    let image = decode_memory(svg(560, 50).as_bytes(), limits()).expect("decode tiled offset");
    let source = image.svg.as_ref().expect("retained tree");
    source
        .render_viewport_rgba16f((100, 100), (505.0, 50.0), 2.0, &mut output, || false)
        .expect("cell filled from inside the crop");
    assert_eq!(viewport_pixel(&output, 100, 50, 50), [1.0; 4]);
}

#[test]
fn svg_viewport_takes_the_farthest_of_merged_filter_branches() {
    // At 2x the 100 px view keeps a 200 px margin. Each branch moves pixels
    // 120 px, which fits, though the two together would not. One chain of
    // the same moves does reach 240 px.
    let merged = r#"<feOffset in="SourceGraphic" dx="60" result="right"/>
        <feDropShadow in="SourceGraphic" dx="-60" dy="0" stdDeviation="0" result="left"/>
        <feMerge>
            <feMergeNode in="right"/><feMergeNode in="left"/><feMergeNode in="SourceGraphic"/>
        </feMerge>"#;
    let chained = r#"<feOffset dx="60"/><feOffset dx="60"/>
        <feMerge><feMergeNode/><feMergeNode in="SourceGraphic"/></feMerge>"#;
    for (primitives, fits) in [(merged, true), (chained, false)] {
        let svg = format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="100">
                <defs><filter id="f">{primitives}</filter></defs>
                <rect width="1000" height="100" fill="white" filter="url(#f)"/>
            </svg>"#
        );
        let image = decode_memory(svg.as_bytes(), limits()).expect("decode filter branches");
        let source = image.svg.as_ref().expect("retained tree");
        let mut output = Vec::new();
        let result =
            source.render_viewport_rgba16f((100, 100), (505.0, 50.0), 2.0, &mut output, || false);
        if fits {
            result.expect("render merged branches sharply");
            assert_eq!(viewport_pixel(&output, 100, 50, 50), [1.0; 4]);
        } else {
            assert!(
                matches!(result, Err(SvgViewportRenderError::Unfaithful(_))),
                "{result:?}"
            );
        }
    }
}

#[test]
fn svg_viewport_ignores_what_an_empty_tile_cell_lost() {
    // The first tile's cell is filled from 665..675, past the crop at
    // 380..630, but its own subregion is empty. filtra floods the second
    // tile, whose cell that subregion is, transparent either way.
    let svg = br#"<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="100">
        <defs><filter id="f" filterUnits="userSpaceOnUse" x="0" y="0" width="1000" height="100">
            <feOffset dx="-50" x="615" width="10" result="cell"/>
            <feTile in="cell" width="0" result="lost"/>
            <feTile in="lost" result="empty"/>
            <feMerge><feMergeNode in="empty"/><feMergeNode in="SourceGraphic"/></feMerge>
        </filter></defs>
        <rect width="1000" height="100" fill="white" filter="url(#f)"/>
    </svg>"#;
    let image = decode_memory(svg, limits()).expect("decode empty tile cell");
    assert_eq!(canonical_pixel(&image, 512, 51), [1.0; 4]);
    let source = image.svg.as_ref().expect("retained tree");
    let mut output = Vec::new();
    source
        .render_viewport_rgba16f((100, 100), (505.0, 50.0), 2.0, &mut output, || false)
        .expect("render past an empty tile cell sharply");
    assert_eq!(viewport_pixel(&output, 100, 50, 50), [1.0; 4]);
}

#[test]
fn svg_merge_limits_free_list_scans_after_wide_merge() {
    use std::fmt::Write;

    // Each flood needs its own live buffer until the merge. Each following
    // offset scans all 256 freed buffers, even though they all fit. With
    // 512 offsets the scans alone cost twice the entire planner budget.
    let mut floods = String::new();
    let mut inputs = String::new();
    for i in 0..256 {
        write!(floods, r#"<feFlood result="f{i}"/>"#).expect("write flood");
        write!(inputs, r#"<feMergeNode in="f{i}"/>"#).expect("write merge input");
    }
    for (offsets, fits) in [(8, true), (512, false)] {
        let chain = "<feOffset/>".repeat(offsets);
        let svg = format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1">
                <filter id="f" color-interpolation-filters="sRGB">
                    {floods}<feMerge>{inputs}</feMerge>{chain}
                </filter>
                <rect width="1" height="1" filter="url(#f)"/>
            </svg>"#
        );
        let result = decode_memory(svg.as_bytes(), limits());
        if fits {
            result.expect("short chain fits the planner budget");
        } else {
            assert!(matches!(result, Err(DecodeError::Decoder(error))
                if error.to_string().contains("filter planner work limit")));
        }
    }
}

#[test]
fn svg_merge_budgets_sources_and_row_slices() {
    // Repeating SourceGraphic keeps the image buffers constant. The 1x1
    // layer and the merge destination each cost four bytes.
    let count = 4096;
    let inputs = r#"<feMergeNode in="SourceGraphic"/>"#.repeat(count);
    let svg = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1">
            <filter id="f" filterUnits="userSpaceOnUse" x="0" y="0" width="1" height="1">
                <feMerge color-interpolation-filters="sRGB">{inputs}</feMerge>
            </filter>
            <rect width="1" height="1" filter="url(#f)"/>
        </svg>"#
    );
    // The XML floor dominates the tree estimate. Include the RGBA16F
    // output, RGBA8 canvas, both 1x1 images and the small scratch reserve.
    let fixed = 2 * svg.len() + 1024 * (8 + 4) + 2 * 4 + 64 * 1024;
    // Two slices, a stride, a two-coordinate origin and four rectangle edges.
    let per_input = 5 * size_of::<usize>() + 6 * size_of::<i32>();
    let exact = fixed + count * per_input;
    for (ceiling, fits) in [(exact, true), (exact - 1, false)] {
        let limits = DecodeLimits {
            memory_ceiling_bytes: ceiling,
        };
        let image = decode_memory(svg.as_bytes(), limits).expect("decode a preview");
        let source = image.svg.as_ref().expect("retained tree");
        let result =
            source.render_viewport_rgba16f((1024, 1), (512.0, 0.5), 1.0, &mut Vec::new(), || false);
        if fits {
            result.expect("merge scratch fits exactly");
        } else {
            assert!(matches!(
                result,
                Err(SvgViewportRenderError::EffectBudgetExceeded(
                    DecodeError::DecoderMemoryLimit { .. }
                ))
            ));
        }
    }
}

#[test]
fn svg_viewport_budgets_filtra_buffers_across_color_spaces_and_branches() {
    // filtra keeps nine full-size buffers for these six nodes: shadow
    // copies, SourceAlpha, and sRGB/linearRGB conversions that branches
    // read later. At 1024x1024 each is 4 MiB. Beside the 8 MiB output, the
    // canvas and the filtered layer, seven (28 MiB) would fit in 47 MiB,
    // but nine (36 MiB) don't.
    let svg = br#"<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64">
        <defs><filter id="f" filterUnits="userSpaceOnUse" x="0" y="0" width="64" height="64">
            <feDropShadow in="SourceGraphic" dx="0" dy="0" stdDeviation="0" color-interpolation-filters="linearRGB" result="r0"/>
            <feDisplacementMap in="r0" in2="SourceAlpha" scale="0" color-interpolation-filters="linearRGB" result="r1"/>
            <feDisplacementMap in="r0" in2="SourceAlpha" scale="0" color-interpolation-filters="linearRGB" result="r2"/>
            <feColorMatrix in="SourceAlpha" type="saturate" values="0.5" color-interpolation-filters="sRGB" result="r3"/>
            <feDropShadow in="r1" dx="0" dy="0" stdDeviation="0" color-interpolation-filters="sRGB" result="r4"/>
            <feMerge color-interpolation-filters="linearRGB">
                <feMergeNode in="r1"/><feMergeNode in="r3"/><feMergeNode in="r2"/>
                <feMergeNode in="SourceAlpha"/><feMergeNode in="r0"/><feMergeNode in="r4"/>
                <feMergeNode in="SourceGraphic"/>
            </feMerge>
        </filter></defs>
        <rect width="64" height="64" fill="white" filter="url(#f)"/>
    </svg>"#;
    for (ceiling_mib, fits) in [(64, true), (47, false)] {
        let limits = DecodeLimits {
            memory_ceiling_bytes: ceiling_mib * 1024 * 1024,
        };
        let image = decode_memory(svg, limits).expect("decode a preview");
        let source = image.svg.as_ref().expect("retained tree");
        let mut output = Vec::new();
        let result =
            source.render_viewport_rgba16f((1024, 1024), (32.0, 32.0), 16.0, &mut output, || false);
        if fits {
            assert_eq!(result.expect("nine buffers fit"), 1024 * 1024 * 4);
        } else {
            assert!(
                matches!(
                    result,
                    Err(SvgViewportRenderError::EffectBudgetExceeded(
                        DecodeError::DecoderMemoryLimit { .. }
                    ))
                ),
                "{ceiling_mib} MiB: {result:?}"
            );
        }
    }
}

#[test]
fn svg_fe_image_content_is_validated_where_resvg_renders_it() {
    // resvg draws `feImage` content from the subregion's corner at 600,600
    // and culls it only to the subregion. In the filtered layer's own
    // coordinates the isolated group sits 600 px outside the layer.
    let svg = |paint: &str| {
        format!(
            r##"<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="1024" height="1024">
                <defs>
                    <pattern id="huge" width="1" height="1" patternUnits="userSpaceOnUse" patternTransform="scale(10000)">
                        <rect width="1" height="1" fill="white"/>
                    </pattern>
                    <g id="content" opacity="0.5"><rect width="100" height="100" fill="{paint}"/></g>
                    <filter id="f" filterUnits="userSpaceOnUse" x="600" y="600" width="100" height="100">
                        <feImage xlink:href="#content"/>
                    </filter>
                </defs>
                <rect x="600" y="600" width="100" height="100" fill="black" filter="url(#f)"/>
            </svg>"##
        )
    };
    let image = decode_memory(svg("white").as_bytes(), limits()).expect("decode feImage");
    // Half-transparent white, premultiplied.
    for (channel, value) in canonical_pixel(&image, 650, 650).into_iter().enumerate() {
        assert_near(
            value,
            0.502,
            0.01,
            &format!("feImage content channel {channel}"),
        );
    }
    assert_eq!(canonical_pixel(&image, 50, 50), [0.0; 4]);

    // The same group filled with a 10000x10000 px pattern tile (400 MB).
    let err = decode_memory(svg("url(#huge)").as_bytes(), limits())
        .expect_err("over-budget pattern inside feImage content rejected");
    assert!(
        matches!(
            err,
            DecodeError::DecoderMemoryLimit { .. } | DecodeError::SizeOverflow
        ),
        "unexpected error: {err:?}"
    );
}

#[test]
fn svg_pattern_tiles_round_in_f32_like_resvg() {
    // 0.01 * 50 is 0.49999998 in f64 but 0.5 in f32, so resvg renders a
    // 1 px outer tile, and inside it a 10000x10000 px inner tile (400 MB).
    // At scale(49.99) both round to nothing and resvg skips the fill.
    let svg = |scale: &str| {
        format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024">
                <defs>
                    <pattern id="inner" width="1" height="1" patternUnits="userSpaceOnUse" patternTransform="scale(100)">
                        <rect width="1" height="1" fill="white"/>
                    </pattern>
                    <pattern id="outer" width="0.01" height="0.01" patternUnits="userSpaceOnUse" patternTransform="scale({scale})">
                        <rect width="0.01" height="0.01" fill="url(#inner)"/>
                    </pattern>
                </defs>
                <rect width="1024" height="1024" fill="url(#outer)"/>
            </svg>"#
        )
    };
    assert_eq!(0.01_f32 * 50.0_f32, 0.5);
    assert!(f64::from(0.01_f32) * 50.0 < 0.5);
    let err = decode_memory(svg("50").as_bytes(), limits())
        .expect_err("inner pattern of a 1 px outer tile rejected");
    assert!(
        matches!(
            err,
            DecodeError::DecoderMemoryLimit { .. } | DecodeError::SizeOverflow
        ),
        "unexpected error: {err:?}"
    );
    decode_memory(svg("49.99").as_bytes(), limits()).expect("collapsed outer tile is skipped");
}

#[test]
fn svg_and_svgz_decode_straight_alpha_and_reject_zip_bombs() {
    use std::io::Write;

    let svg = concat!(
        r##"<?xml version="1.0" encoding="UTF-8"?>"##,
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="4" height="4">"##,
        r##"<rect x="0" y="0" width="2" height="4" fill="#00ff00"/>"##,
        r##"<rect x="2" y="0" width="1" height="4" fill="#ffffff" fill-opacity="0.5"/>"##,
        r##"</svg>"##,
    );
    assert_eq!(detect_format(svg.as_bytes(), None), Some(ImageFormat::Svg));

    let dec_svg = decode_memory(svg.as_bytes(), limits()).expect("decode plain SVG");
    assert_eq!((dec_svg.width, dec_svg.height), (4, 4));
    assert_eq!(dec_svg.source_dynamic_range, SourceDynamicRange::Sdr);
    assert_eq!(dec_svg.store.dimensions(), (1024, 1024));
    let (w, h) = dec_svg.store.coarse_dimensions();
    let green = coarse_pixel(&dec_svg, w / 4, h / 2);
    assert_near(green[0], 0.3293, 0.01, "SVG green R");
    assert_near(green[1], 0.9195, 0.01, "SVG green G");
    assert_near(green[2], 0.0880, 0.01, "SVG green B");
    assert_near(green[3], 1.0, 1.0e-4, "SVG green A");

    let semi = coarse_pixel(&dec_svg, w * 5 / 8, h / 2);
    assert_near(semi[0], 0.502, 0.02, "SVG premultiplied white R");
    assert_near(semi[3], 0.502, 0.01, "SVG half-alpha A");
    assert_eq!(
        coarse_pixel(&dec_svg, w * 7 / 8, h / 2),
        [0.0, 0.0, 0.0, 0.0]
    );

    // Gzipped .svgz decodes identically.
    let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    gz.write_all(svg.as_bytes()).expect("compress svgz");
    let svgz = gz.finish().expect("finish svgz");
    assert_eq!(detect_format(&svgz, None), Some(ImageFormat::Svg));
    let dec_svgz = decode_memory(&svgz, limits()).expect("decode svgz");
    assert_eq!((dec_svgz.width, dec_svgz.height), (4, 4));
    assert_eq!(dec_svgz.store.dimensions(), dec_svg.store.dimensions());
    assert_eq!(dec_svgz.memory_cost_bytes, dec_svg.memory_cost_bytes);
    let mut viewport = Vec::new();
    dec_svgz
        .svg
        .as_ref()
        .expect("SVGZ tree")
        .render_viewport_rgba16f((4, 4), (2.0, 2.0), 1.0, &mut viewport, || false)
        .expect("render SVGZ at intrinsic scale");
    assert_eq!(
        viewport_pixel(&viewport, 4, 2, 0),
        canonical_pixel(&dec_svg, w * 5 / 8, h / 2)
    );
    assert_near(
        coarse_pixel(&dec_svgz, 0, 0)[1],
        0.9195,
        0.01,
        "SVGZ green G",
    );

    // Zip-bomb .svgz: 2 MiB of zeros compresses to ~2 KiB, rejected under a 1 MiB ceiling.
    let mut bomb_enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::best());
    bomb_enc
        .write_all(&vec![b' '; 2 * 1024 * 1024])
        .expect("compress zip bomb");
    let bomb = bomb_enc.finish().expect("finish zip bomb");
    assert!(bomb.len() < 16 * 1024);
    let err = decode_memory(&bomb, DecodeLimits::from_memory_ceiling_mib(1))
        .expect_err("oversized svgz zip bomb must be rejected");
    assert!(
        matches!(err, DecodeError::DecoderMemoryLimit { .. }),
        "expected DecoderMemoryLimit, got {err:?}"
    );

    // Huge intrinsic SVG canvas clamps safely to fit DecodeLimits while keeping aspect ratio.
    let huge_svg = br##"<svg xmlns="http://www.w3.org/2000/svg" width="20000" height="10000"><rect width="20000" height="10000" fill="#ff0000"/></svg>"##;
    let tight = DecodeLimits::from_memory_ceiling_mib(4);
    let clamped = decode_memory(huge_svg, tight).expect("huge SVG should clamp safely");
    assert_eq!((clamped.width, clamped.height), (20_000, 10_000));
    let (w, h) = clamped.store.dimensions();
    assert!((2..=8192).contains(&w) && (1..=4096).contains(&h));
    assert!(clamped.memory_cost_bytes <= tight.memory_ceiling_bytes);
    let ratio = f64::from(w) / f64::from(h);
    assert_near_f64(ratio, 2.0, 0.05, "clamped SVG preserves 2:1 aspect ratio");
}

#[test]
fn pnm_and_pfm_decode_endianness_flip_hdr_and_ppm() {
    // 1. Binary P6 PPM (2x1): pure red + pure green.
    let mut ppm = b"P6\n# comment\n2 1\n255\n".to_vec();
    ppm.extend_from_slice(&[255, 0, 0, 0, 255, 0]);
    assert_eq!(detect_format(&ppm, None), Some(ImageFormat::Pnm));
    let dec_ppm = decode_memory(&ppm, limits()).expect("decode P6 PPM");
    assert_eq!((dec_ppm.width, dec_ppm.height), (2, 1));
    assert_eq!(dec_ppm.source_dynamic_range, SourceDynamicRange::Sdr);
    assert_near(coarse_pixel(&dec_ppm, 0, 0)[0], 0.6274, 0.005, "PPM red R");
    assert_near(
        coarse_pixel(&dec_ppm, 1, 0)[1],
        0.9195,
        0.005,
        "PPM green G",
    );

    // 2. PBM P1 polarity: 0 = white (1.0), 1 = black (0.0).
    let pbm = b"P1\n2 1\n0 1\n";
    assert_eq!(detect_format(pbm, None), Some(ImageFormat::Pnm));
    let bitmap_img = decode_memory(pbm, limits()).expect("decode P1 PBM");
    assert_near(
        coarse_pixel(&bitmap_img, 0, 0)[0],
        1.0,
        0.005,
        "PBM 0 = white",
    );
    assert_near(
        coarse_pixel(&bitmap_img, 1, 0)[0],
        0.0,
        0.005,
        "PBM 1 = black",
    );

    // 3. PFM (PF) little-endian (-1.0) AND big-endian (+1.0), 1x2:
    //    File row 0 (bottom): (2.0, 2.0, 2.0) -> HDR highlight > 1.0
    //    File row 1 (top):    (0.5, 0.0, 0.0) -> linear Rec.709 red -> BT.2020 (0.3137, 0.0345, 0.0082)
    for (scale, little_endian) in [("-1.0", true), ("1.0", false)] {
        let mut pfm = format!("PF\n1 2\n{scale}\n").into_bytes();
        for sample in [2.0_f32, 2.0, 2.0, 0.5, 0.0, 0.0] {
            if little_endian {
                pfm.extend_from_slice(&sample.to_le_bytes());
            } else {
                pfm.extend_from_slice(&sample.to_be_bytes());
            }
        }
        assert_eq!(detect_format(&pfm, None), Some(ImageFormat::Pnm));
        let dec = decode_memory(&pfm, limits()).expect("decode PFM");
        assert_eq!((dec.width, dec.height), (1, 2));
        assert_eq!(dec.source_dynamic_range, SourceDynamicRange::Linear);
        assert!(dec.hdr_source);
        assert_eq!(
            dec.linear_unit,
            Some(LinearUnit {
                nits: HDR_REFERENCE_WHITE_NITS,
                assumed: true,
            })
        );
        // Top row (y = 0) came from file row 1 (bottom-to-top flip).
        let top = coarse_pixel(&dec, 0, 0);
        assert_near(top[0], 0.3137, 0.002, "PFM top linear red R");
        assert_near(top[1], 0.0345, 0.002, "PFM top linear red G");
        assert_near(top[2], 0.0082, 0.002, "PFM top linear red B");
        // Bottom row (y = 1) came from file row 0 (HDR highlight 2.0).
        let bottom = coarse_pixel(&dec, 0, 1);
        assert_near(bottom[0], 2.0, 0.005, "PFM bottom HDR white R");
        assert_near(bottom[1], 2.0, 0.005, "PFM bottom HDR white G");
        assert_near(bottom[2], 2.0, 0.005, "PFM bottom HDR white B");
    }
}

#[test]
fn phase3_malformed_headers_allocation_bombs_and_text_sniffing_safety() {
    // 1. Malformed UTF-8 and binary payloads must never crash or mis-sniff as SVG/PNM.
    assert_eq!(
        detect_format(&[0xFF, 0xFE, 0x80, 0x00, b'<', b's', b'v', b'g'], None),
        None
    );
    assert_eq!(detect_format(b"<svg\x00width=\"1\">", None), None);
    assert_eq!(detect_format(b"P6\xff\xfe\xfd", None), None);
    assert_eq!(detect_format(b"P1 is not a netpbm file", None), None);
    // 256-byte big-endian ISOBMFF `ftyp` box starts with `00 00 01 00` — must sniff as AVIF, not ICO!
    let mut ftyp_256 = Vec::new();
    ftyp_256.extend_from_slice(&256_u32.to_be_bytes());
    ftyp_256.extend_from_slice(b"ftypavif");
    ftyp_256.extend_from_slice(&0_u32.to_be_bytes());
    ftyp_256.extend_from_slice(b"avifmif1");
    assert_eq!(detect_format(&ftyp_256, None), Some(ImageFormat::Avif));

    // 2. Allocation-bomb BMP (100_000 x 100_000) rejected before allocation.
    let bomb_bmp = build_bmp(100_000, 100_000, 24, 0, &[], &[]);
    let err = decode_memory(&bomb_bmp, limits()).expect_err("bomb BMP must fail");
    assert!(matches!(
        err,
        DecodeError::OutputMemoryLimit { .. } | DecodeError::SizeOverflow
    ));

    // 3. BMP with height == i32::MIN or truncated header must error without panicking.
    let bad_h_bmp = build_bmp(2, i32::MIN, 24, 0, &[], &[]);
    assert!(decode_memory(&bad_h_bmp, limits()).is_err());
    assert!(
        decode_memory(
            b"BM\x00\x00\x00\x00\x00\x00\x00\x00\x36\x00\x00\x00\x28\x00\x00\x00",
            limits()
        )
        .is_err()
    );

    // 4. Allocation-bomb P6 PPM & PFM rejected before allocation.
    assert!(matches!(
        decode_memory(b"P6\n100000 100000\n255\n", limits()),
        Err(DecodeError::OutputMemoryLimit { .. } | DecodeError::SizeOverflow)
    ));
    assert!(matches!(
        decode_memory(b"PF\n100000 100000\n-1.0\n", limits()),
        Err(DecodeError::OutputMemoryLimit { .. } | DecodeError::SizeOverflow)
    ));

    // 5. Truncated JXR, GIF, ICO, PFM, SVG rejected cleanly without panicking.
    assert!(decode_memory(b"II\xbc\x01\x08\x00\x00\x00", limits()).is_err());
    assert!(decode_memory(b"WMPHOTO\0\x00\x01", limits()).is_err());
    assert!(decode_memory(b"GIF89a\x04\x00\x04\x00\x00", limits()).is_err());
    let mut bad_ico = vec![0x00, 0x00, 0x01, 0x00, 0x01, 0x00];
    bad_ico.extend_from_slice(&[
        16, 16, 0, 0, 1, 0, 32, 0, 0xFF, 0xFF, 0, 0, 0xFF, 0xFF, 0, 0,
    ]);
    assert!(decode_memory(&bad_ico, limits()).is_err());
    assert!(decode_memory(b"PF\n2 2\n0.0\n", limits()).is_err());
    assert!(decode_memory(b"<svg xmlns=\"http://www.w3.org/2000/svg\">", limits()).is_err());
}

#[test]
fn jxr_and_gif_reject_oversized_images() {
    // 6. JXR oversized header rejected against tight DecodeLimits before full decode.
    {
        use jxr::{ChannelLayout, EncodeRequest, PixelFormat, SourceImage, SourceSamples};
        let pixels = vec![0_u8; 512 * 512 * 3];
        let src = SourceImage::new(
            512,
            512,
            PixelFormat::U8(ChannelLayout::Rgb),
            SourceSamples::U8(&pixels),
        )
        .expect("valid 512x512 JXR");
        let enc = jxr::encode(&src, &EncodeRequest::lossless()).expect("encode 512x512 JXR");
        // 512x512 canonical RGBA16F alone needs >= 2 MiB + coarse preview; a 1 MiB ceiling must reject.
        let err = decode_memory(&enc, DecodeLimits::from_memory_ceiling_mib(1))
            .expect_err("JXR exceeding memory ceiling must fail before decode");
        assert!(matches!(
            err,
            DecodeError::OutputMemoryLimit { .. } | DecodeError::DecoderMemoryLimit { .. }
        ));
    }

    // 7. GIF oversized logical screen rejected against tight DecodeLimits.
    {
        let mut bomb_gif = Vec::new();
        {
            let mut enc = gif::Encoder::new(&mut bomb_gif, 4_000, 4_000, &[0, 0, 0])
                .expect("bomb gif encoder");
            let frame = gif::Frame::from_indexed_pixels(1, 1, [0], None);
            enc.write_frame(&frame)
                .expect("write 1x1 frame on huge canvas");
        }
        let err = decode_memory(&bomb_gif, DecodeLimits::from_memory_ceiling_mib(1))
            .expect_err("GIF exceeding memory ceiling must fail before decode");
        assert!(
            matches!(
                err,
                DecodeError::OutputMemoryLimit { .. } | DecodeError::DecoderMemoryLimit { .. }
            ),
            "expected memory limit error, got {err:?}"
        );
    }
}

#[test]
fn pam_and_pfm_round_trip() {
    // 8. PAM RGB_ALPHA and grayscale Pf PFM round-trip.
    {
        let mut pam =
            b"P7\nWIDTH 2\nHEIGHT 1\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n".to_vec();
        pam.extend_from_slice(&[255, 0, 0, 255, 0, 0, 255, 0]);
        assert_eq!(detect_format(&pam, None), Some(ImageFormat::Pnm));
        let dec = decode_memory(&pam, limits()).expect("decode P7 PAM RGB_ALPHA");
        assert_near(coarse_pixel(&dec, 0, 0)[0], 0.6274, 0.005, "PAM red R");
        assert_eq!(coarse_pixel(&dec, 1, 0), [0.0, 0.0, 0.0, 0.0]);

        let mut pf = b"Pf\n1 2\n-1.0\n".to_vec();
        pf.extend_from_slice(&3.0_f32.to_le_bytes()); // bottom row (y = 1)
        pf.extend_from_slice(&0.25_f32.to_le_bytes()); // top row (y = 0)
        assert_eq!(detect_format(&pf, None), Some(ImageFormat::Pnm));
        let dec_pf = decode_memory(&pf, limits()).expect("decode Pf grayscale PFM");
        assert_eq!(dec_pf.source_dynamic_range, SourceDynamicRange::Linear);
        assert!(dec_pf.hdr_source);
        assert_near(coarse_pixel(&dec_pf, 0, 0)[0], 0.25, 0.002, "Pf top gray");
        assert_near(
            coarse_pixel(&dec_pf, 0, 1)[0],
            3.0,
            0.01,
            "Pf bottom HDR gray",
        );
    }

    // 9. All Phase 3 extensions are advertised in SUPPORTED_EXTENSIONS.
    for ext in [
        "jxr", "wdp", "gif", "bmp", "ico", "svg", "svgz", "ppm", "pgm", "pbm", "pam", "pfm",
    ] {
        assert!(
            super::SUPPORTED_EXTENSIONS.contains(&ext),
            "missing extension {ext}"
        );
    }
}

#[test]
fn review_regressions_svg_resolvers_doctype_and_extreme_aspect_ratio() {
    // Finding #1: `<image href="/dev/zero"/>` and inline `data:` image URLs
    // must be blocked so untrusted SVGs cannot read local files, hang/OOM on
    // device nodes, or bypass DecodeLimits via inline data URLs.
    let hostile_svg = concat!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="4" height="4">"##,
        r##"<rect width="4" height="4" fill="#ff0000"/>"##,
        r##"<image href="/dev/zero" width="4" height="4"/>"##,
        r##"<image href="data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSI0IiBoZWlnaHQ9IjQiPjxyZWN0IHdpZHRoPSI0IiBoZWlnaHQ9IjQiIGZpbGw9IiMwMGZmMDAiLz48L3N2Zz4=" width="4" height="4"/>"##,
        r##"</svg>"##,
    );
    let dec =
        decode_memory(hostile_svg.as_bytes(), limits()).expect("hostile SVG must decode safely");
    assert_eq!((dec.width, dec.height), (4, 4));
    // Red background must survive intact (the green inline data:image/svg+xml was ignored).
    let px = coarse_pixel(&dec, 0, 0);
    assert_near(px[0], 0.6274, 0.01, "blocked data:image/svg+xml left red R");
    assert_near(px[1], 0.0691, 0.01, "blocked data:image/svg+xml left red G");

    // Finding #6: offset-0 `<!DOCTYPE svg>` with `<svg` past byte 512 must sniff as SVG.
    let comment_pad = "x".repeat(600);
    let doctype_svg = format!(
        r##"<!DOCTYPE svg PUBLIC "-//W3C//DTD SVG 1.1//EN" "http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd"><!-- {comment_pad} --><svg xmlns="http://www.w3.org/2000/svg" width="2" height="2"><rect width="2" height="2" fill="#0000ff"/></svg>"##
    );
    assert_eq!(
        detect_format(doctype_svg.as_bytes(), None),
        Some(ImageFormat::Svg)
    );
    let dec_dt = decode_memory(doctype_svg.as_bytes(), limits()).expect("decode DOCTYPE SVG");
    assert_near(
        coarse_pixel(&dec_dt, 0, 0)[2],
        0.8956,
        0.01,
        "DOCTYPE SVG blue B",
    );

    // Extreme aspect ratio SVG (100000x1) clamps safely without panicking.
    let strip_svg = br##"<svg xmlns="http://www.w3.org/2000/svg" width="100000" height="1"><rect width="100000" height="1" fill="#ffffff"/></svg>"##;
    let dec_strip = decode_memory(strip_svg, limits()).expect("decode 100000x1 SVG");
    assert_eq!((dec_strip.width, dec_strip.height), (100_000, 1));
    assert_eq!(dec_strip.store.dimensions(), (8192, 1));
}

#[test]
fn review_regressions_jxr_output_clr_fmt_rgbe_i16_and_bgra() {
    use jxr::{ChannelLayout, EncodeRequest, PixelFormat, SourceImage, SourceSamples};

    // Findings #2 & #4: bare T.832 RGBE codestream (`OUTPUT_CLR_FMT = 8`, no Annex-A)
    // with bright pure-red pixel [255, 0, 0, 140]:
    //   R_709 = 255.5 * 2^(140 - 136) = 4088.0, G_709 = 0.0, B_709 = 0.0.
    //   BT.2020: R = 4088 * 0.6274039 = 2564.83, G = 4088 * 0.0690973 = 282.47, B = 4088 * 0.0163914 = 67.01.
    //   (Injecting +0.5 into G=0/B=0 would have added +8.0 to G_709/B_709, pushing G_2020 to ~290.)
    let rgbe_words = [u32::from_le_bytes([255, 0, 0, 140])];
    let rgbe_src = SourceImage::new(1, 1, PixelFormat::Rgbe, SourceSamples::Rgbe(&rgbe_words))
        .expect("valid RGBE JXR source");
    let bare_rgbe = jxr::encode_codestream(&rgbe_src, &EncodeRequest::lossless())
        .expect("encode bare T.832 RGBE");
    assert!(bare_rgbe.starts_with(b"WMPHOTO\0"));
    assert_eq!(detect_format(&bare_rgbe, None), Some(ImageFormat::Jxr));
    let dec_rgbe = decode_memory(&bare_rgbe, limits()).expect("decode bare RGBE JXR");
    assert_eq!(dec_rgbe.source_dynamic_range, SourceDynamicRange::Linear);
    assert!(dec_rgbe.hdr_source);
    let p_rgbe = coarse_pixel(&dec_rgbe, 0, 0);
    assert_near(p_rgbe[0], 2_564.8, 2.0, "RGBE pure-red BT.2020 R");
    assert_near(
        p_rgbe[1],
        282.5,
        0.5,
        "RGBE zero-mantissa G must not leak light",
    );
    assert_near(
        p_rgbe[2],
        67.0,
        0.5,
        "RGBE zero-mantissa B must not leak light",
    );

    // Finding #2: `INTERNAL_CLR_FMT = YONLY` (Luma) with `OUTPUT_CLR_FMT = RGB` (7).
    let luma_src = SourceImage::new(
        2,
        1,
        PixelFormat::U8(ChannelLayout::Luma),
        SourceSamples::U8(&[255, 0]),
    )
    .expect("valid Luma JXR");
    let mut luma_to_rgb =
        jxr::encode_codestream(&luma_src, &EncodeRequest::lossless()).expect("encode Luma JXR");
    // Patch byte 11 high nibble (`OUTPUT_CLR_FMT`) from 0 (Luma) to 7 (Rgb).
    luma_to_rgb[11] = (7 << 4) | (luma_to_rgb[11] & 0x0F);
    let dec_l2r = decode_memory(&luma_to_rgb, limits()).expect("decode Luma->Rgb JXR");
    assert_near(
        coarse_pixel(&dec_l2r, 0, 0)[0],
        1.0,
        0.005,
        "Luma->Rgb white",
    );
    assert_near(
        coarse_pixel(&dec_l2r, 1, 0)[0],
        0.0,
        0.005,
        "Luma->Rgb black",
    );

    // JXR I16 fixed-point scRGB (S2.13: 8192 = 1.0 = 80 nits, -2048 = -0.25 wide-gamut).
    let i16_samples = [8_192_i16, 8_192, 8_192, -2_048, 8_192, 0];
    let i16_src = SourceImage::new(
        2,
        1,
        PixelFormat::I16(ChannelLayout::Rgb),
        SourceSamples::I16(&i16_samples),
    )
    .expect("valid I16 JXR");
    let enc_i16 = jxr::encode(&i16_src, &EncodeRequest::lossless()).expect("encode I16 JXR");
    let dec_i16 = decode_memory(&enc_i16, limits()).expect("decode I16 fixed-point JXR");
    assert_eq!(dec_i16.source_dynamic_range, SourceDynamicRange::Linear);
    assert_eq!(
        dec_i16.linear_unit,
        Some(LinearUnit {
            nits: 80.0,
            assumed: true,
        })
    );
    assert_near(
        coarse_pixel(&dec_i16, 0, 0)[0],
        0.394_09,
        0.002,
        "I16 80-nit white",
    );
    assert_near(
        coarse_pixel(&dec_i16, 1, 0)[0],
        0.067_95,
        0.002,
        "I16 wide-gamut R",
    );

    // JXR BGRA channel ordering: pure red in BGRA is [B=0, G=0, R=255, A=128].
    let bgra_src = SourceImage::new(
        1,
        1,
        PixelFormat::U8(ChannelLayout::Bgra),
        SourceSamples::U8(&[0, 0, 255, 128]),
    )
    .expect("valid BGRA JXR");
    let enc_bgra = jxr::encode(&bgra_src, &EncodeRequest::lossless()).expect("encode BGRA JXR");
    let dec_bgra = decode_memory(&enc_bgra, limits()).expect("decode BGRA JXR");
    let p_bgra = coarse_pixel(&dec_bgra, 0, 0);
    assert_near(
        p_bgra[0],
        0.6274 * (128.0 / 255.0),
        0.005,
        "BGRA JXR premultiplied red R (not swapped to blue)",
    );
    assert_near(p_bgra[3], 0.501_96, 0.005, "BGRA JXR alpha");
}

#[test]
fn bmp_v4_os2_and_bitfield_masks() {
    // Finding #3a: 16-bit BI_RGB BITMAPV4HEADER (108 bytes) with zeroed masks must
    // fall back to default X1R5G5B5 masks rather than decoding solid black.
    let v4_extra = [0_u8; 68]; // 40 + 68 = 108 bytes (zeroed RGBA masks + color space)
    let x1r5g5b5_red = [0x00_u8, 0x7C, 0x00, 0x00]; // 0x7C00 = R=31, G=0, B=0 + 2-byte row pad
    let bmp_v4_16 = build_bmp(1, 1, 16, 0, &v4_extra, &x1r5g5b5_red);
    let dec_v4_16 = decode_memory(&bmp_v4_16, limits()).expect("decode 16-bit BI_RGB V4 BMP");
    assert_near(
        coarse_pixel(&dec_v4_16, 0, 0)[0],
        0.6274,
        0.005,
        "V4 16-bit BI_RGB red R",
    );

    // Finding #3b: 64-byte OS/2 BITMAPINFOHEADER2 with non-zero metadata at offsets 40..56
    // must NOT treat OS/2 metadata as RGBA bitmasks.
    let mut os2_extra = [0_u8; 24]; // 40 + 24 = 64 bytes
    os2_extra[0..16].fill(0x55); // non-zero OS/2 metadata where V2/V3 masks would sit
    let bmp_os2_16 = build_bmp(1, 1, 16, 0, &os2_extra, &x1r5g5b5_red);
    let dec_os2_16 = decode_memory(&bmp_os2_16, limits()).expect("decode 64-byte OS/2 16-bit BMP");
    assert_near(
        coarse_pixel(&dec_os2_16, 0, 0)[0],
        0.6274,
        0.005,
        "OS/2 64-byte 16-bit red R",
    );

    // Finding #3c: 52-byte BITMAPV2INFOHEADER with BI_ALPHABITFIELDS (6) reads trailing alpha mask.
    let mut v2_masks = Vec::new();
    v2_masks.extend_from_slice(&0x00FF_0000_u32.to_le_bytes()); // R (40..44)
    v2_masks.extend_from_slice(&0x0000_FF00_u32.to_le_bytes()); // G (44..48)
    v2_masks.extend_from_slice(&0x0000_00FF_u32.to_le_bytes()); // B (48..52)
    // Build with dib_size = 52 and trailing 4-byte alpha mask before pixel_offset = 14 + 56.
    let mut bmp_v2_ab = Vec::new();
    bmp_v2_ab.extend_from_slice(b"BM");
    bmp_v2_ab.extend_from_slice(&(14_u32 + 56 + 4).to_le_bytes());
    bmp_v2_ab.extend_from_slice(&0_u32.to_le_bytes());
    bmp_v2_ab.extend_from_slice(&(14_u32 + 56).to_le_bytes()); // pixel offset after alpha mask
    bmp_v2_ab.extend_from_slice(&52_u32.to_le_bytes()); // BITMAPV2INFOHEADER
    bmp_v2_ab.extend_from_slice(&1_i32.to_le_bytes());
    bmp_v2_ab.extend_from_slice(&1_i32.to_le_bytes());
    bmp_v2_ab.extend_from_slice(&1_u16.to_le_bytes());
    bmp_v2_ab.extend_from_slice(&32_u16.to_le_bytes());
    bmp_v2_ab.extend_from_slice(&6_u32.to_le_bytes()); // BI_ALPHABITFIELDS
    bmp_v2_ab.extend_from_slice(&[0_u8; 20]);
    bmp_v2_ab.extend_from_slice(&v2_masks);
    bmp_v2_ab.extend_from_slice(&0xFF00_0000_u32.to_le_bytes()); // trailing alpha mask (52..56)
    bmp_v2_ab.extend_from_slice(&[255_u8, 255, 255, 128]); // white @ 50.2% alpha
    let dec_v2_ab = decode_memory(&bmp_v2_ab, limits()).expect("decode V2 BI_ALPHABITFIELDS BMP");
    assert_near(
        coarse_pixel(&dec_v2_ab, 0, 0)[3],
        0.501_96,
        0.005,
        "V2 BI_ALPHABITFIELDS alpha",
    );

    // Finding #7: non-contiguous BI_BITFIELDS mask (0x0081_0000) must be rejected.
    let mut bad_masks = Vec::new();
    bad_masks.extend_from_slice(&0x0081_0000_u32.to_le_bytes()); // non-contiguous!
    bad_masks.extend_from_slice(&0x0000_FF00_u32.to_le_bytes());
    bad_masks.extend_from_slice(&0x0000_00FF_u32.to_le_bytes());
    let mut bmp_bad_mask = Vec::new();
    bmp_bad_mask.extend_from_slice(b"BM");
    bmp_bad_mask.extend_from_slice(&(14_u32 + 52 + 4).to_le_bytes());
    bmp_bad_mask.extend_from_slice(&0_u32.to_le_bytes());
    bmp_bad_mask.extend_from_slice(&(14_u32 + 52).to_le_bytes());
    bmp_bad_mask.extend_from_slice(&40_u32.to_le_bytes());
    bmp_bad_mask.extend_from_slice(&1_i32.to_le_bytes());
    bmp_bad_mask.extend_from_slice(&1_i32.to_le_bytes());
    bmp_bad_mask.extend_from_slice(&1_u16.to_le_bytes());
    bmp_bad_mask.extend_from_slice(&32_u16.to_le_bytes());
    bmp_bad_mask.extend_from_slice(&3_u32.to_le_bytes()); // BI_BITFIELDS
    bmp_bad_mask.extend_from_slice(&[0_u8; 20]);
    bmp_bad_mask.extend_from_slice(&bad_masks);
    bmp_bad_mask.extend_from_slice(&[0, 0, 255, 255]);
    assert!(decode_memory(&bmp_bad_mask, limits()).is_err());
}

#[test]
fn bmp_xrgb_core_and_rle4() {
    // 32-bit BI_RGB with all-zero alpha bytes must decode as opaque (XRGB).
    let bmp_xrgb = build_bmp(1, 1, 32, 0, &[], &[0, 255, 0, 0]);
    let dec_xrgb = decode_memory(&bmp_xrgb, limits()).expect("decode 32-bit XRGB BMP");
    assert_near(
        coarse_pixel(&dec_xrgb, 0, 0)[1],
        0.9195,
        0.005,
        "32-bit XRGB green G",
    );
    assert_near(
        coarse_pixel(&dec_xrgb, 0, 0)[3],
        1.0,
        1.0e-5,
        "32-bit XRGB all-zero alpha -> opaque",
    );

    // BITMAPCOREHEADER (12-byte) 1x1 24-bit BMP (pure blue).
    let mut core_bmp = Vec::new();
    core_bmp.extend_from_slice(b"BM");
    core_bmp.extend_from_slice(&(14_u32 + 12 + 4).to_le_bytes());
    core_bmp.extend_from_slice(&0_u32.to_le_bytes());
    core_bmp.extend_from_slice(&(14_u32 + 12).to_le_bytes());
    core_bmp.extend_from_slice(&12_u32.to_le_bytes());
    core_bmp.extend_from_slice(&1_u16.to_le_bytes());
    core_bmp.extend_from_slice(&1_u16.to_le_bytes());
    core_bmp.extend_from_slice(&1_u16.to_le_bytes());
    core_bmp.extend_from_slice(&24_u16.to_le_bytes());
    core_bmp.extend_from_slice(&[255, 0, 0, 0]);
    let dec_core = decode_memory(&core_bmp, limits()).expect("decode BITMAPCOREHEADER BMP");
    assert_near(
        coarse_pixel(&dec_core, 0, 0)[2],
        0.8956,
        0.005,
        "COREHEADER blue B",
    );

    // 4-bit BI_RLE4 BMP + malformed truncated RLE4 escape rejected cleanly.
    let mut rle4_bmp = Vec::new();
    let pal4 = [255_u8, 0, 0, 0, 0, 0, 255, 0]; // 0 = blue, 1 = red
    let rle4_data = [2_u8, 0x01, 0, 1]; // 2 pixels alternating 0 (blue), 1 (red), then EOB
    let rle4_off = u32::try_from(14 + 40 + pal4.len()).expect("offset fits");
    rle4_bmp.extend_from_slice(b"BM");
    rle4_bmp.extend_from_slice(
        &(rle4_off + u32::try_from(rle4_data.len()).expect("len")).to_le_bytes(),
    );
    rle4_bmp.extend_from_slice(&0_u32.to_le_bytes());
    rle4_bmp.extend_from_slice(&rle4_off.to_le_bytes());
    rle4_bmp.extend_from_slice(&40_u32.to_le_bytes());
    rle4_bmp.extend_from_slice(&2_i32.to_le_bytes());
    rle4_bmp.extend_from_slice(&1_i32.to_le_bytes());
    rle4_bmp.extend_from_slice(&1_u16.to_le_bytes());
    rle4_bmp.extend_from_slice(&4_u16.to_le_bytes());
    rle4_bmp.extend_from_slice(&2_u32.to_le_bytes()); // BI_RLE4
    rle4_bmp.extend_from_slice(&[0_u8; 12]);
    rle4_bmp.extend_from_slice(&2_u32.to_le_bytes());
    rle4_bmp.extend_from_slice(&0_u32.to_le_bytes());
    rle4_bmp.extend_from_slice(&pal4);
    rle4_bmp.extend_from_slice(&rle4_data);
    let dec_rle4 = decode_memory(&rle4_bmp, limits()).expect("decode BI_RLE4 BMP");
    assert_near(
        coarse_pixel(&dec_rle4, 0, 0)[2],
        0.8956,
        0.005,
        "RLE4 pixel 0 blue",
    );
    assert_near(
        coarse_pixel(&dec_rle4, 1, 0)[0],
        0.6274,
        0.005,
        "RLE4 pixel 1 red",
    );
}

#[test]
fn bmp_v5_checks_dimensions_before_copying_icc() {
    // Finding #8: V5 BMP with oversized dimensions + embedded ICC profile rejects before copying ICC.
    let mut v5_extra = [0_u8; 84]; // 40 + 84 = 124 (BITMAPV5HEADER)
    // bV5CSType at DIB offset 56 (v5_extra offset 16): LCS_PROFILE_EMBEDDED = 0x4D42_4544
    v5_extra[16..20].copy_from_slice(&0x4D42_4544_u32.to_le_bytes());
    // bV5ProfileData at DIB offset 112 (v5_extra offset 72) = 124
    v5_extra[72..76].copy_from_slice(&124_u32.to_le_bytes());
    // bV5ProfileSize at DIB offset 116 (v5_extra offset 76) = 16 bytes
    v5_extra[76..80].copy_from_slice(&16_u32.to_le_bytes());
    let bomb_v5 = build_bmp(100_000, 100_000, 24, 0, &v5_extra, &[0_u8; 16]);
    let v5_err = decode_memory(&bomb_v5, limits()).expect_err("V5 bomb BMP must fail");
    assert!(matches!(
        v5_err,
        DecodeError::OutputMemoryLimit { .. } | DecodeError::SizeOverflow
    ));
}

#[test]
fn pnm_comments_pam_bw_and_pfm_scale() {
    // Finding #5: `#` comment attached directly to final header token before binary payload.
    let mut p6_comment = b"P6\n2 1\n255#inline comment\n".to_vec();
    p6_comment.extend_from_slice(&[255, 0, 0, 0, 255, 0]);
    let dec_p6c =
        decode_memory(&p6_comment, limits()).expect("decode P6 with comment after maxval");
    assert_near(
        coarse_pixel(&dec_p6c, 0, 0)[0],
        0.6274,
        0.005,
        "P6 comment red",
    );
    assert_near(
        coarse_pixel(&dec_p6c, 1, 0)[1],
        0.9195,
        0.005,
        "P6 comment green",
    );

    let mut p4_comment = b"P4\n2 1#comment after height\n".to_vec();
    p4_comment.push(0b1000_0000); // pixel 0 = 1 (black), pixel 1 = 0 (white)
    let dec_p4c =
        decode_memory(&p4_comment, limits()).expect("decode P4 with comment after height");
    assert_near(
        coarse_pixel(&dec_p4c, 0, 0)[0],
        0.0,
        0.005,
        "P4 bit 1 = black",
    );
    assert_near(
        coarse_pixel(&dec_p4c, 1, 0)[0],
        1.0,
        0.005,
        "P4 bit 0 = white",
    );

    // Netpbm maxval != 255 (maxval = 15) + PAM BLACKANDWHITE (0 = black, 1 = white).
    let pgm_15 = b"P2\n2 1\n15\n0 15\n";
    let dec_pgm15 = decode_memory(pgm_15, limits()).expect("decode P2 maxval=15");
    assert_near(coarse_pixel(&dec_pgm15, 0, 0)[0], 0.0, 0.005, "PGM 0/15");
    assert_near(coarse_pixel(&dec_pgm15, 1, 0)[0], 1.0, 0.005, "PGM 15/15");

    let mut pam_bw =
        b"P7\nWIDTH 2\nHEIGHT 1\nDEPTH 1\nMAXVAL 1\nTUPLTYPE BLACKANDWHITE\nENDHDR\n".to_vec();
    pam_bw.extend_from_slice(&[0, 1]);
    let dec_pam_bw = decode_memory(&pam_bw, limits()).expect("decode PAM BLACKANDWHITE");
    assert_near(
        coarse_pixel(&dec_pam_bw, 0, 0)[0],
        0.0,
        0.005,
        "PAM BLACKANDWHITE 0 = black",
    );
    assert_near(
        coarse_pixel(&dec_pam_bw, 1, 0)[0],
        1.0,
        0.005,
        "PAM BLACKANDWHITE 1 = white",
    );

    // PFM with |scale| = 2.0 and NaN/Inf sanitization.
    let mut pfm_scaled = b"PF\n2 1\n-2.0\n".to_vec();
    for sample in [
        1.5_f32,
        1.5,
        1.5,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        pfm_scaled.extend_from_slice(&sample.to_le_bytes());
    }
    let dec_pfm = decode_memory(&pfm_scaled, limits()).expect("decode scaled PFM with NaN/Inf");
    assert_near(
        coarse_pixel(&dec_pfm, 0, 0)[0],
        3.0,
        0.01,
        "PFM |scale|=2.0 * 1.5 = 3.0",
    );
    for value in canonical_pixel(&dec_pfm, 1, 0) {
        assert!(
            value.is_finite() && (-MAX_FINITE_F16..=MAX_FINITE_F16).contains(&value),
            "PFM NaN/Inf must sanitize to finite f16: {value}"
        );
    }
}

#[test]
fn ico_prefers_alpha_and_ranks_large_entries() {
    // ICO 32-bit DIB with non-zero alpha takes precedence over AND mask; `0 => 256` entry ranks highest.
    let mut dib32 = Vec::new();
    dib32.extend_from_slice(&40_u32.to_le_bytes());
    dib32.extend_from_slice(&1_i32.to_le_bytes());
    dib32.extend_from_slice(&2_i32.to_le_bytes()); // doubled height = 2 (actual = 1)
    dib32.extend_from_slice(&1_u16.to_le_bytes());
    dib32.extend_from_slice(&32_u16.to_le_bytes());
    dib32.extend_from_slice(&[0_u8; 24]);
    dib32.extend_from_slice(&[0, 0, 255, 128]); // red @ 50.2% alpha
    dib32.extend_from_slice(&[0x80, 0, 0, 0]); // AND mask = 1 (would hide if used)
    let ico32 = build_ico(&[(1, 1, 32, &dib32)]);
    let dec_ico32 = decode_memory(&ico32, limits()).expect("decode 32-bit alpha ICO DIB");
    assert_near(
        coarse_pixel(&dec_ico32, 0, 0)[3],
        0.501_96,
        0.005,
        "ICO 32-bit alpha beats AND mask",
    );

    let png256 = encode_png(
        256,
        256,
        PngColorType::Rgba,
        BitDepth::Eight,
        &[0_u8, 255, 0, 255].repeat(256 * 256),
        &[],
    );
    let ico_256 = build_ico(&[(1, 1, 32, &dib32), (0, 0, 32, &png256)]);
    let dec_256 = decode_memory(&ico_256, limits()).expect("decode ICO with 0=>256 entry");
    assert_eq!((dec_256.width, dec_256.height), (256, 256));
}

#[test]
fn gif_clips_frames_and_handles_empty_logical_screen() {
    // GIF 0x0 logical screen fallback + out-of-bounds frame rect clipping without panicking.
    let mut gif_oob = Vec::new();
    {
        let mut enc = gif::Encoder::new(&mut gif_oob, 2, 2, &[255, 0, 0]).expect("gif oob enc");
        let frame = gif::Frame {
            width: 3,
            height: 3,
            left: 1,
            top: 1,
            buffer: std::borrow::Cow::Borrowed(&[0; 9]),
            ..gif::Frame::default()
        };
        enc.write_frame(&frame).expect("write oob gif frame");
    }
    let dec_oob = decode_memory(&gif_oob, limits()).expect("decode GIF with OOB frame rect");
    assert_eq!((dec_oob.width, dec_oob.height), (2, 2));
    assert_eq!(coarse_pixel(&dec_oob, 0, 0), [0.0, 0.0, 0.0, 0.0]);
    assert_near(
        coarse_pixel(&dec_oob, 1, 1)[0],
        0.6274,
        0.005,
        "GIF OOB clipped visible pixel",
    );

    // GIF 0x0 logical screen falls back to frame 1 dimensions.
    let mut gif_zero_screen = Vec::new();
    {
        let mut enc = gif::Encoder::new(&mut gif_zero_screen, 2, 1, &[0, 255, 0]).expect("gif enc");
        let frame = gif::Frame::from_indexed_pixels(2, 1, [0, 0], None);
        enc.write_frame(&frame).expect("write 2x1 frame");
    }
    gif_zero_screen[6..10].copy_from_slice(&[0, 0, 0, 0]);
    let dec_zero = decode_memory(&gif_zero_screen, limits()).expect("decode GIF with 0x0 screen");
    assert_eq!((dec_zero.width, dec_zero.height), (2, 1));
    assert_near(
        coarse_pixel(&dec_zero, 0, 0)[1],
        0.9195,
        0.005,
        "GIF 0x0 fallback green",
    );
}

#[cfg(feature = "heic")]
fn heic_config_64x64() -> Vec<u8> {
    mp4_box(
        *b"hvcC",
        &[
            1, 3, 112, 0, 0, 0, 144, 0, 0, 0, 0, 0, 30, 240, 0, 252, 253, 248, 248, 0, 0, 15, 3,
            96, 0, 1, 0, 24, 64, 1, 12, 1, 255, 255, 3, 112, 0, 0, 3, 0, 144, 0, 0, 3, 0, 0, 3, 0,
            30, 186, 2, 64, 97, 0, 1, 0, 43, 66, 1, 1, 3, 112, 0, 0, 3, 0, 144, 0, 0, 3, 0, 0, 3,
            0, 30, 160, 32, 129, 5, 150, 234, 73, 41, 174, 110, 2, 26, 12, 8, 0, 0, 3, 0, 200, 0,
            0, 3, 0, 8, 64, 98, 0, 1, 0, 7, 68, 1, 193, 114, 176, 34, 64,
        ],
    )
}

#[cfg(feature = "heic")]
fn white_heic(transfer: u16, matrix: u16, extra: Vec<Vec<u8>>, gain: bool) -> Vec<u8> {
    white_heic_with(transfer, matrix, extra, gain.then(Vec::new))
}

/// `gain` holds more properties of the `tmap` item of a gain map.
#[cfg(feature = "heic")]
fn white_heic_with(
    transfer: u16,
    matrix: u16,
    extra: Vec<Vec<u8>>,
    gain: Option<Vec<Vec<u8>>>,
) -> Vec<u8> {
    // 64x64 white PNG encoded with heif-enc -q 100. Keep only hvcC and the slice.
    let mut b = TestAvifBuilder::new(1);
    let ispe = b.add_prop(box_ispe(64, 64));
    let config = b.add_prop(heic_config_64x64());
    let slice = [
        0, 0, 0, 18, 40, 1, 175, 6, 184, 99, 226, 155, 20, 255, 181, 20, 89, 31, 17, 22, 131, 248,
    ]
    .to_vec();
    let color = b.add_prop(box_colr_nclx(9, transfer, matrix, true));
    let mut props = vec![ispe, config, color];
    for property in extra {
        props.push(b.add_prop(property));
    }
    b.add_item(1, *b"hvc1", slice.clone(), props);
    if let Some(gain) = gain {
        let mut tmap = vec![ispe];
        for property in gain {
            tmap.push(b.add_prop(property));
        }
        b.add_item(2, *b"hvc1", slice, vec![ispe, config]);
        b.add_item(3, *b"tmap", two_stop_tmap(), tmap);
        b.add_iref(*b"dimg", 3, vec![1, 2]);
        b.altr_groups.push(vec![3, 1]);
    }
    b.build()
}

/// `libheif` reads the file as well, but the limits must hold for both. It still opens
/// files whose boxes only our parser finds broken.
#[cfg(feature = "heic")]
#[test]
fn heic_reports_a_container_above_the_limit() {
    let small = white_heic(1, 1, vec![], false);
    // Each profile fits, and only our parser keeps both.
    let mut profile = moxcms::ColorProfile::new_display_p3()
        .encode()
        .expect("profile");
    profile.resize(300 * 1024, 0);
    let length = u32::try_from(profile.len()).expect("small profile");
    profile[..4].copy_from_slice(&length.to_be_bytes());
    let property = mp4_box(*b"colr", &[b"prof", &profile[..]].concat());
    let file = white_heic(1, 1, vec![property; 2], false);
    decode_memory(&file, limits()).expect("HEIC");
    let ceiling = DecodeLimits {
        memory_ceiling_bytes: 512 * 1024,
    };
    decode_memory(&small, ceiling).expect("small HEIC");
    let error = decode_memory(&file, ceiling).expect_err("large container");
    assert!(
        matches!(error, DecodeError::DecoderMemoryLimit { limit } if limit == 512 * 1024),
        "{error}"
    );
}

#[cfg(feature = "heic")]
#[test]
fn heic_preserves_pq_and_hlg() {
    for (transfer, range, peak) in [
        (16, SourceDynamicRange::Pq, 10000.0),
        (18, SourceDynamicRange::Hlg, 1000.0),
    ] {
        let file = white_heic(transfer, 9, vec![], false);
        let img = decode_memory(&file, limits()).expect("HDR HEIC");
        assert_eq!(img.source_dynamic_range, range);
        assert_near(
            coarse_pixel(&img, 0, 0)[0],
            peak / 203.0,
            0.02,
            "HEIC white",
        );
    }
}

#[cfg(feature = "heic")]
#[test]
fn heic_mastering_and_content_light() {
    let mut mdcv = vec![0; 24];
    mdcv[16..20].copy_from_slice(&20_000_000_u32.to_be_bytes());
    let clli = mp4_box(*b"clli", &[4, 176, 0, 80]);
    let file = white_heic(18, 9, vec![clli.clone(), mp4_box(*b"mdcv", &mdcv)], false);
    let img = decode_memory(&file, limits()).expect("HLG mastering");
    assert_near_f64(
        img.intensity_target.expect("intensity target").nits(),
        2000.0,
        0.0,
        "mdcv",
    );
    assert_near(
        coarse_pixel(&img, 0, 0)[0],
        2000.0 / 203.0,
        0.005,
        "HLG white",
    );
    let pq =
        decode_memory(&white_heic(16, 9, vec![clli], false), limits()).expect("PQ content light");
    assert_near_f64(
        pq.intensity_target.expect("intensity target").nits(),
        1200.0,
        0.0,
        "clli",
    );
}

#[cfg(feature = "heic")]
#[test]
fn heic_iso_gain_map_renditions() {
    let file = white_heic(13, 9, vec![], true);
    let sdr = decode_memory_with_rendition(&file, limits(), Rendition::Sdr).expect("SDR base");
    assert_eq!(
        sdr.gain_map,
        Some(GainMapStatus::Available {
            base: Rendition::Sdr
        })
    );
    let hdr = decode_memory_with_rendition(&file, limits(), Rendition::Hdr).expect("HDR alternate");
    assert!(
        matches!(hdr.gain_map, Some(GainMapStatus::Applied { base: Rendition::Sdr, headroom_stops }) if headroom_stops.to_bits() == 2.0_f32.to_bits()),
        "{:?}",
        hdr.gain_map
    );
    assert_near(coarse_pixel(&hdr, 0, 0)[0], 4.0, 0.002, "ISO white");
}

#[cfg(feature = "heic")]
#[test]
fn heic_iso_gain_map_item_orientation() {
    // Black left half, white right half, encoded with heif-enc -q 100.
    let split = vec![
        0, 0, 0, 27, 40, 1, 175, 6, 184, 99, 226, 155, 73, 255, 181, 192, 152, 248, 3, 111, 243,
        188, 33, 136, 199, 164, 171, 255, 58, 25, 120,
    ];
    let mut b = TestAvifBuilder::new(1);
    let ispe = b.add_prop(box_ispe(64, 64));
    let config = b.add_prop(heic_config_64x64());
    let color = b.add_prop(box_colr_nclx(9, 13, 9, true));
    let ccw = b.add_prop(box_irot(1));
    b.add_item(1, *b"hvc1", split.clone(), vec![ispe, config, color, ccw]);
    b.add_item(2, *b"hvc1", split, vec![ispe, config]);
    b.add_item(3, *b"tmap", two_stop_tmap(), vec![ispe]);
    b.add_iref(*b"dimg", 3, vec![1, 2]);
    b.altr_groups.push(vec![3, 1]);
    let file = b.build();

    // In tmap space the top half is white and the right half gains two stops.
    let sdr = decode_memory_with_rendition(&file, limits(), Rendition::Sdr).expect("SDR base");
    let hdr = decode_memory_with_rendition(&file, limits(), Rendition::Hdr).expect("HDR alternate");
    for y in 0..64 {
        for x in 0..64 {
            let base = if y < 32 { 1.0 } else { 0.0 };
            let gain = if x < 32 { 1.0 } else { 4.0 };
            for channel in 0..3 {
                assert_near(coarse_pixel(&sdr, x, y)[channel], base, 0.002, "SDR");
                assert_near(coarse_pixel(&hdr, x, y)[channel], base * gain, 0.002, "HDR");
            }
        }
    }
}

/// `libheif` turns the image, but not the gain map, which has no property for that.
#[cfg(feature = "heic")]
#[test]
fn heic_apple_gain_maps_turn_with_the_image() {
    // Black left half, white right half, encoded with heif-enc -q 100.
    let split = vec![
        0, 0, 0, 27, 40, 1, 175, 6, 184, 99, 226, 155, 73, 255, 181, 192, 152, 248, 3, 111, 243,
        188, 33, 136, 199, 164, 171, 255, 58, 25, 120,
    ];
    let white = vec![
        0, 0, 0, 18, 40, 1, 175, 6, 184, 99, 226, 155, 20, 255, 181, 20, 89, 31, 17, 22, 131, 248,
    ];
    for image_turns in [0, 1] {
        for gain_map_turns in [0, 1] {
            let mut b = TestAvifBuilder::new(1);
            let ispe = b.add_prop(box_ispe(64, 64));
            let config = b.add_prop(heic_config_64x64());
            let color = b.add_prop(box_colr_nclx(9, 13, 9, true));
            let turns = [image_turns, gain_map_turns].map(|turns| b.add_prop(box_irot(turns)));
            let kind = b.add_prop(box_auxc("urn:com:apple:photo:2020:aux:hdrgainmap"));
            let image = vec![ispe, config, color, turns[0]];
            b.add_item(1, *b"hvc1", white.clone(), image);
            let gain_map = vec![ispe, config, turns[1], kind];
            b.add_item(2, *b"hvc1", split.clone(), gain_map);
            let xmp = br#"<a HDRGainMapHeadroom="4"/>"#.to_vec();
            b.add_item(3, *b"mime", xmp, vec![]);
            b.add_iref(*b"auxl", 2, vec![1]);
            b.add_iref(*b"cdsc", 3, vec![2]);
            let image = decode_memory(&b.build(), limits()).expect("HEIC");
            for (x, y) in [(16, 16), (48, 16), (16, 48), (48, 48)] {
                // A quarter turn to the left brings the right half to the top.
                let is_brighter = if image_turns == 0 { x > 32 } else { y < 32 };
                let expected = if is_brighter { 4.0 } else { 1.0 };
                let name = format!("{image_turns}, {gain_map_turns}: {x}, {y}");
                assert_near(coarse_pixel(&image, x, y)[0], expected, 0.02, &name);
            }
        }
    }
}

#[cfg(feature = "heic")]
#[test]
fn heic_rejects_unsupported_matrices() {
    for code in [10, 14] {
        let err = decode_memory(&white_heic(18, code, vec![], false), limits())
            .expect_err("unsupported matrix");
        assert!(
            matches!(err, DecodeError::UnsupportedColorProfile(ref msg) if msg == &format!("unsupported HEIC matrix coefficients {code}")),
            "{err}"
        );
    }
}

#[test]
fn av1_matrix_fallback_and_rejection() {
    for code in [2, 10, 14] {
        let mut data = AV1_HLG_10BIT_FULL.to_vec();
        data[10] = (code << 2) | 2;
        let mut b = TestAvifBuilder::new(1);
        let ispe = b.add_prop(box_ispe(4, 4));
        b.add_item(1, *b"av01", data, vec![ispe]);
        let result = decode_memory(&b.build(), limits());
        if code == 2 {
            let img = result.expect("unspecified matrix");
            assert_near(coarse_pixel(&img, 0, 0)[0], 1.2186, 0.02, "neutral HLG");
        } else {
            let err = result.expect_err("unsupported matrix");
            assert!(
                matches!(err, DecodeError::UnsupportedColorProfile(ref msg) if msg == &format!("unsupported AVIF matrix coefficients {code}")),
                "{err}"
            );
        }
    }
}

fn radiance_samples(width: u32, pixels: &[u8]) -> Vec<f32> {
    let mut file = format!("#?RGBE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X {width}\n").into_bytes();
    file.extend_from_slice(pixels);
    let raw = super::hdr::decode(&file, limits(), None).expect("decode Radiance samples");
    let super::pipeline::PixelData::F32 {
        samples,
        channels: 3,
    } = raw.pixels
    else {
        panic!("expected float RGB");
    };
    samples
}

#[test]
fn radiance_full_exponent_range() {
    for exponent in 0..=255_u8 {
        let samples = radiance_samples(1, &[128, 64, 32, exponent]);
        let expected = if exponent == 0 {
            0.0
        } else {
            2.0_f64.powi(i32::from(exponent) - 129)
        };
        for (actual, divisor) in samples.iter().zip([1.0, 2.0, 4.0]) {
            assert_near_f64(f64::from(*actual), expected / divisor, 0.0, "RGBE exponent");
        }
    }
}

#[test]
fn radiance_planar_and_legacy_runs() {
    let planar = [2, 2, 0, 8, 136, 128, 136, 64, 136, 32, 2, 96, 160, 134, 129];
    let samples = radiance_samples(8, &planar);
    assert_eq!(samples[0].to_bits(), 94 << 23);
    assert_eq!(samples[3].to_bits(), 158 << 23);
    assert_eq!(&samples[6..], [1.0, 0.5, 0.25].repeat(6));
    let legacy = [128, 64, 32, 129, 1, 1, 1, 0, 1, 1, 1, 1];
    assert_eq!(radiance_samples(257, &legacy), [1.0, 0.5, 0.25].repeat(257));
}

#[test]
fn radiance_batches_keep_every_scanline_in_place() {
    // More than two batches, with a planar scanline after each flat one. Red
    // starts at 2, because the pixel (1, 1, 1) marks a run.
    let (width, height) = (9_u8, 131_u8);
    let mut file =
        format!("#?RGBE\nFORMAT=32-bit_rle_rgbe\n\n-Y {height} +X {width}\n").into_bytes();
    let mut expected = Vec::new();
    for y in 0..height {
        let row: Vec<[u8; 4]> = (0..width).map(|x| [y + 2, x, y ^ x, 120 + x]).collect();
        if y % 2 == 0 {
            file.extend_from_slice(row.as_flattened());
        } else {
            file.extend_from_slice(&[2, 2, 0, width]);
            for channel in 0..4 {
                file.push(width);
                file.extend(row.iter().map(|pixel| pixel[channel]));
            }
        }
        for [r, g, b, e] in row {
            let scale = 2.0_f32.powi(i32::from(e) - 136);
            expected.extend([r, g, b].map(|value| f32::from(value) * scale));
        }
    }
    let decode = |file: &[u8]| {
        super::hdr::decode(file, limits(), None).map(|raw| match raw.pixels {
            super::pipeline::PixelData::F32 { samples, .. } => samples,
            _ => panic!("expected float RGB"),
        })
    };
    assert_eq!(decode(&file).expect("decode Radiance"), expected);
    file.pop();
    assert!(decode(&file).is_err(), "the last scanline is truncated");
}

#[test]
fn radiance_rejects_bad_runs_and_excess_memory() {
    let header = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 8\n";
    for (data, message) in [
        (&[2, 2, 0, 8, 137][..], "invalid Radiance packet length"),
        (&[2, 2, 0, 8, 136], "truncated Radiance scanline"),
        (&[1, 1, 1, 1], "invalid Radiance repeat marker"),
    ] {
        let file = [header.as_slice(), data].concat();
        let Err(DecodeError::Decoder(err)) = super::hdr::decode(&file, limits(), None) else {
            panic!("expected malformed Radiance error");
        };
        assert_eq!(err.to_string(), message);
    }
    let small = DecodeLimits {
        memory_ceiling_bytes: 32,
    };
    assert!(
        matches!(super::hdr::decode(header, small, None), Err(DecodeError::OutputMemoryLimit { required, limit: 32 }) if required >= 128)
    );
}

#[test]
fn unsupported_png_cicp_uses_display_p3_iccp() {
    let profile = ColorProfile::new_display_p3().encode().expect("P3 profile");
    let mut iccp = b"P3\0\0".to_vec();
    iccp.extend_from_slice(&zlib_stored(&profile));
    let bytes = encode_png(
        1,
        1,
        PngColorType::Rgb,
        BitDepth::Eight,
        &[255, 0, 0],
        &[(*b"cICP", vec![10, 17, 0, 1]), (*b"iCCP", iccp)],
    );
    let decoded = decode_memory(&bytes, limits()).expect("ICC fallback");
    assert!(matches!(
        decoded.metadata.color_encoding,
        SourceColorEncoding::Icc { .. }
    ));
    assert_near(canonical_pixel(&decoded, 0, 0)[0], 0.7538, 0.001, "P3 red");
}

#[test]
fn narrow_png_preserves_linear_footroom_and_hlg_headroom() {
    let scene = crate::color::hlg_inverse_oetf(230.0 / 219.0);
    let hlg =
        scene.powf(crate::color::hlg_system_gamma(1000.0)) * 1000.0 / HDR_REFERENCE_WHITE_NITS;
    for (transfer, code, expected) in [(8, 0, -16.0 / 219.0), (18, 246, hlg)] {
        let bytes = encode_png(
            1,
            1,
            PngColorType::Rgb,
            BitDepth::Eight,
            &[code; 3],
            &[(*b"cICP", vec![9, transfer, 0, 0])],
        );
        let decoded = decode_memory(&bytes, limits()).expect("narrow PNG");
        assert_near(
            coarse_pixel(&decoded, 0, 0)[0],
            expected,
            0.0001,
            "expanded signal",
        );
    }
}

#[test]
fn tiff_gray_multiband_respects_associated_and_straight_alpha() {
    use tiff::tags::ExtraSamples;
    for (kind, gray) in [
        (ExtraSamples::AssociatedAlpha, 128),
        (ExtraSamples::UnassociatedAlpha, 255),
    ] {
        let mut bytes = Vec::new();
        {
            let mut encoder =
                tiff::encoder::TiffEncoder::new(Cursor::new(&mut bytes)).expect("TIFF");
            let mut image = encoder
                .new_image::<tiff::encoder::colortype::Gray8>(1, 1)
                .expect("gray");
            image.extra_samples(&[kind]).expect("alpha");
            image.write_data(&[gray, 128]).expect("gray + alpha");
        }
        let decoded = decode_memory(&bytes, limits()).expect("two samples");
        for channel in canonical_pixel(&decoded, 0, 0) {
            assert_near(channel, 128.0 / 255.0, 0.0005, "associated white");
        }
    }
}

#[test]
fn avif_item_clap_selects_right_column_before_rotation() {
    let mut builder = TestAvifBuilder::new(1);
    let size = builder.add_prop(box_ispe(4, 2));
    let payload: Vec<u8> = [1_i32, 1, 2, 1, 3, 2, 0, 1]
        .into_iter()
        .flat_map(i32::to_be_bytes)
        .collect();
    let aperture = builder.add_prop(mp4_box(*b"clap", &payload));
    let rotation = builder.add_prop(box_irot(3));
    builder.add_item(
        1,
        *b"av01",
        AV1_QUADRANTS_4X2.to_vec(),
        vec![size, aperture, rotation],
    );
    let decoded = decode_memory(&builder.build(), limits()).expect("AVIF clap");
    assert_eq!((decoded.width, decoded.height), (2, 1));
    assert_near(
        canonical_pixel(&decoded, 0, 0)[0],
        1.0,
        0.001,
        "bottom right white",
    );
    assert_near(
        canonical_pixel(&decoded, 1, 0)[1],
        0.9195,
        0.001,
        "top right green",
    );
}

struct RawTiffEntry {
    tag: u16,
    field_type: u16,
    count: u32,
    value_or_offset: u32,
}

fn build_raw_tiff_le(entries: &[(u16, u16, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42_u16.to_le_bytes());
    out.extend_from_slice(&8_u32.to_le_bytes());
    let mut sorted: Vec<_> = entries.iter().collect();
    sorted.sort_by_key(|(tag, _, _)| *tag);
    out.extend_from_slice(&u16::try_from(sorted.len()).expect("count").to_le_bytes());
    let mut next_data_offset = 8 + 2 + sorted.len() * 12 + 4;
    let mut trailing = Vec::new();
    let mut parsed = Vec::with_capacity(sorted.len());
    for &&(tag, field_type, data) in &sorted {
        let elem_size = match field_type {
            1 | 2 | 7 => 1,
            3 => 2,
            4 | 11 => 4,
            12 => 8,
            _ => panic!("unsupported test TIFF type {field_type}"),
        };
        let count = u32::try_from(data.len() / elem_size).expect("count");
        let value_or_offset = if data.len() <= 4 {
            let mut buf = [0_u8; 4];
            buf[..data.len()].copy_from_slice(data);
            u32::from_le_bytes(buf)
        } else {
            let off = u32::try_from(next_data_offset).expect("offset");
            trailing.extend_from_slice(data);
            next_data_offset += data.len();
            if !next_data_offset.is_multiple_of(2) {
                trailing.push(0);
                next_data_offset += 1;
            }
            off
        };
        parsed.push(RawTiffEntry {
            tag,
            field_type,
            count,
            value_or_offset,
        });
    }
    for e in parsed {
        out.extend_from_slice(&e.tag.to_le_bytes());
        out.extend_from_slice(&e.field_type.to_le_bytes());
        out.extend_from_slice(&e.count.to_le_bytes());
        out.extend_from_slice(&e.value_or_offset.to_le_bytes());
    }
    out.extend_from_slice(&0_u32.to_le_bytes());
    out.extend_from_slice(&trailing);
    out
}

fn build_gray_tiff_raw(
    width: u32,
    height: u32,
    bits: u16,
    sample_format: u16,
    data: &[u8],
) -> Vec<u8> {
    let w = width.to_le_bytes();
    let h = height.to_le_bytes();
    let bps = bits.to_le_bytes();
    let one = 1_u16.to_le_bytes();
    let sf = sample_format.to_le_bytes();
    let byte_count = u32::try_from(data.len()).expect("len").to_le_bytes();
    // Placeholder strip offset patched after serializing IFD.
    let strip_off_placeholder = 0_u32.to_le_bytes();
    let mut tiff = build_raw_tiff_le(&[
        (256, 4, &w),
        (257, 4, &h),
        (258, 3, &bps),
        (259, 3, &one), // Compression = None
        (262, 3, &one), // Photometric = BlackIsZero
        (273, 4, &strip_off_placeholder),
        (277, 3, &one), // SamplesPerPixel = 1
        (278, 4, &h),   // RowsPerStrip
        (279, 4, &byte_count),
        (339, 3, &sf),
    ]);
    let data_offset = u32::try_from(tiff.len()).expect("offset");
    tiff.extend_from_slice(data);
    // Patch StripOffsets (tag 273) value_or_offset field in the IFD.
    let count = usize::from(u16::from_le_bytes([tiff[8], tiff[9]]));
    for i in 0..count {
        let off = 10 + i * 12;
        if u16::from_le_bytes([tiff[off], tiff[off + 1]]) == 273 {
            tiff[off + 8..off + 12].copy_from_slice(&data_offset.to_le_bytes());
        }
    }
    tiff
}

#[test]
fn tiff_ifd0_precheck_rejects_oversized_entries_and_strip_tables() {
    // Classic TIFF claiming 500 entries exceeds 1 KiB ceiling before Decoder::new.
    let mut classic = Vec::new();
    classic.extend_from_slice(b"II");
    classic.extend_from_slice(&42_u16.to_le_bytes());
    classic.extend_from_slice(&8_u32.to_le_bytes());
    classic.extend_from_slice(&500_u16.to_le_bytes());
    let err = decode_memory(
        &classic,
        DecodeLimits {
            memory_ceiling_bytes: 1_024,
        },
    )
    .expect_err("oversized classic IFD count");
    assert!(matches!(
        err,
        DecodeError::DecoderMemoryLimit { limit: 1_024 }
    ));

    // BigTIFF claiming 1_000_000 entries exceeds 4 KiB ceiling.
    let mut bigtiff = Vec::new();
    bigtiff.extend_from_slice(b"II");
    bigtiff.extend_from_slice(&43_u16.to_le_bytes());
    bigtiff.extend_from_slice(&8_u16.to_le_bytes());
    bigtiff.extend_from_slice(&0_u16.to_le_bytes());
    bigtiff.extend_from_slice(&16_u64.to_le_bytes());
    bigtiff.extend_from_slice(&1_000_000_u64.to_le_bytes());
    let err = decode_memory(
        &bigtiff,
        DecodeLimits {
            memory_ceiling_bytes: 4_096,
        },
    )
    .expect_err("oversized BigTIFF IFD count");
    assert!(matches!(
        err,
        DecodeError::DecoderMemoryLimit { limit: 4_096 }
    ));

    // Classic TIFF with 1 entry: StripOffsets (tag 273) claiming 10_000 offsets (~80 KiB).
    let mut strips = Vec::new();
    strips.extend_from_slice(b"II");
    strips.extend_from_slice(&42_u16.to_le_bytes());
    strips.extend_from_slice(&8_u32.to_le_bytes());
    strips.extend_from_slice(&1_u16.to_le_bytes());
    strips.extend_from_slice(&273_u16.to_le_bytes());
    strips.extend_from_slice(&4_u16.to_le_bytes()); // LONG
    strips.extend_from_slice(&10_000_u32.to_le_bytes());
    strips.extend_from_slice(&0_u32.to_le_bytes());
    let err = decode_memory(
        &strips,
        DecodeLimits {
            memory_ceiling_bytes: 4_096,
        },
    )
    .expect_err("oversized StripOffsets table");
    assert!(matches!(
        err,
        DecodeError::DecoderMemoryLimit { limit: 4_096 }
    ));
}

/// Such a table cannot be checked against the limit.
#[test]
fn tiff_ifd0_precheck_refuses_a_table_that_is_cut_short() {
    let file = build_gray_tiff_raw(2, 1, 8, 1, &[0, 255]);
    decode_memory(&file, limits()).expect("whole TIFF");
    // The table has 10 entries behind the header and their count.
    for length in [10, 11, 10 + 10 * 12 - 1] {
        let error = decode_memory(&file[..length], limits()).expect_err("cut table");
        assert!(
            matches!(error, DecodeError::DecoderMemoryLimit { .. }),
            "{length} bytes: {error}"
        );
    }
}

#[test]
fn tiff_skips_oversized_or_wrong_type_icc_and_xmp_tags() {
    let one_u32 = 1_u32.to_le_bytes();
    let one_u16 = 1_u16.to_le_bytes();
    let eight_u16 = 8_u16.to_le_bytes();
    let pixel = [128_u8];
    let byte_count = 1_u32.to_le_bytes();
    let mut tiff = build_raw_tiff_le(&[
        (256, 4, &one_u32),
        (257, 4, &one_u32),
        (258, 3, &eight_u16),
        (259, 3, &one_u16),
        (262, 3, &one_u16),
        (273, 4, &0_u32.to_le_bytes()),
        (277, 3, &one_u16),
        (278, 4, &one_u32),
        (279, 4, &byte_count),
        (700, 1, b"stub"),    // XMP (patched to > MAX_METADATA_BYTES)
        (34_675, 7, b"stub"), // ICC (patched to > MAX_METADATA_BYTES)
    ]);
    let data_offset = u32::try_from(tiff.len()).expect("offset");
    tiff.extend_from_slice(&pixel);
    let huge = u32::try_from(crate::metadata::MAX_METADATA_BYTES + 1).expect("huge");
    let count = usize::from(u16::from_le_bytes([tiff[8], tiff[9]]));
    for i in 0..count {
        let off = 10 + i * 12;
        let tag = u16::from_le_bytes([tiff[off], tiff[off + 1]]);
        if tag == 273 {
            tiff[off + 8..off + 12].copy_from_slice(&data_offset.to_le_bytes());
        } else if tag == 700 || tag == 34_675 {
            tiff[off + 4..off + 8].copy_from_slice(&huge.to_le_bytes());
        }
    }
    let decoded = decode_memory(&tiff, limits()).expect("oversized ICC/XMP skipped cleanly");
    assert!(decoded.metadata.xmp.is_none());
}

#[test]
fn tiff_dual_buffer_budget_counts_f16_u32_f64_conversion() {
    let (w, h) = (64_u32, 64_u32);
    let pixels = usize::try_from(w * h).expect("pixels");
    let u16_tiff = build_gray_tiff_raw(w, h, 16, 1, &vec![0_u8; pixels * 2]);
    let f16_tiff = build_gray_tiff_raw(w, h, 16, 3, &vec![0_u8; pixels * 2]);
    let u32_tiff = build_gray_tiff_raw(w, h, 32, 1, &vec![0_u8; pixels * 4]);
    let f64_tiff = build_gray_tiff_raw(w, h, 64, 3, &vec![0_u8; pixels * 8]);

    let required_for = |bytes: &[u8]| -> u64 {
        match decode_memory(
            bytes,
            DecodeLimits {
                memory_ceiling_bytes: 16 * 1024,
            },
        ) {
            Err(DecodeError::OutputMemoryLimit { required, .. }) => required,
            other => panic!("expected OutputMemoryLimit, got {other:?}"),
        }
    };
    let u16_req = required_for(&u16_tiff);
    let f16_req = required_for(&f16_tiff);
    let u32_req = required_for(&u32_tiff);
    let f64_req = required_for(&f64_tiff);
    let pixels_u64 = u64::from(w * h);
    // U16 has 2 Bpp raw; F16 adds 4 Bpp f32 output (6 Bpp total).
    assert_eq!(f16_req - u16_req, pixels_u64 * 4);
    // U32 has 4 Bpp raw + 4 Bpp f32 output (8 Bpp total, +6 Bpp over U16).
    assert_eq!(u32_req - u16_req, pixels_u64 * 6);
    // F64 has 8 Bpp raw + 4 Bpp f32 output (12 Bpp total, +10 Bpp over U16).
    assert_eq!(f64_req - u16_req, pixels_u64 * 10);
}

#[test]
fn tiff_unpacks_subbyte_1_2_4_bit_grayscale() {
    // 1-bit 3x1: MSB bits 1, 0, 1 -> 0xA0 -> normalized 255, 0, 255.
    let g1 = build_gray_tiff_raw(3, 1, 1, 1, &[0b1010_0000]);
    let d1 = decode_memory(&g1, limits()).expect("1-bit gray TIFF");
    assert_near(coarse_pixel(&d1, 0, 0)[0], 1.0, 0.005, "1-bit px 0");
    assert_near(coarse_pixel(&d1, 1, 0)[0], 0.0, 0.005, "1-bit px 1");
    assert_near(coarse_pixel(&d1, 2, 0)[0], 1.0, 0.005, "1-bit px 2");

    // 2-bit 4x1: 0, 1, 2, 3 -> 0b00_01_10_11 -> 0, 85, 170, 255.
    let g2 = build_gray_tiff_raw(4, 1, 2, 1, &[0b0001_1011]);
    let d2 = decode_memory(&g2, limits()).expect("2-bit gray TIFF");
    for (x, byte) in [0_u8, 85, 170, 255].into_iter().enumerate() {
        let x_u32 = u32::try_from(x).expect("x");
        let lin = super::pipeline::srgb_eotf_f32(f32::from(byte) / 255.0);
        assert_near(coarse_pixel(&d2, x_u32, 0)[0], lin, 0.005, "2-bit gray");
    }

    // 4-bit 3x1: 0, 8, 15 -> [0x08, 0xF0] -> 0, 136, 255.
    let g4 = build_gray_tiff_raw(3, 1, 4, 1, &[0x08, 0xF0]);
    let d4 = decode_memory(&g4, limits()).expect("4-bit gray TIFF");
    for (x, byte) in [0_u8, 136, 255].into_iter().enumerate() {
        let x_u32 = u32::try_from(x).expect("x");
        let lin = super::pipeline::srgb_eotf_f32(f32::from(byte) / 255.0);
        assert_near(coarse_pixel(&d4, x_u32, 0)[0], lin, 0.005, "4-bit gray");
    }
}

#[test]
fn tiff_reads_and_interleaves_planar_rgb_and_rgba() {
    let build_planar = |planes: &[&[u8]], with_alpha: bool| -> Vec<u8> {
        let w = 2_u32.to_le_bytes();
        let h = 1_u32.to_le_bytes();
        let spp = u16::try_from(planes.len()).expect("spp").to_le_bytes();
        let bps: Vec<u8> = vec![8_u16; planes.len()]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        let one = 1_u16.to_le_bytes();
        let two = 2_u16.to_le_bytes();
        let offsets_placeholder = vec![0_u8; planes.len() * 4];
        let counts: Vec<u8> = planes
            .iter()
            .flat_map(|p| u32::try_from(p.len()).expect("len").to_le_bytes())
            .collect();
        let mut entries: Vec<(u16, u16, &[u8])> = vec![
            (256, 4, &w),
            (257, 4, &h),
            (258, 3, &bps),
            (259, 3, &one),
            (262, 3, &two), // RGB
            (273, 4, &offsets_placeholder),
            (277, 3, &spp),
            (278, 4, &h),
            (279, 4, &counts),
            (284, 3, &two), // PlanarConfiguration = Separate
        ];
        if with_alpha {
            entries.push((338, 3, &two)); // ExtraSamples = UnassociatedAlpha
        }
        let mut tiff = build_raw_tiff_le(&entries);
        let mut offsets = Vec::new();
        for plane in planes {
            offsets.push(u32::try_from(tiff.len()).expect("off"));
            tiff.extend_from_slice(plane);
        }
        let count = usize::from(u16::from_le_bytes([tiff[8], tiff[9]]));
        for i in 0..count {
            let off = 10 + i * 12;
            if u16::from_le_bytes([tiff[off], tiff[off + 1]]) == 273 {
                let table_off = usize::try_from(u32::from_le_bytes([
                    tiff[off + 8],
                    tiff[off + 9],
                    tiff[off + 10],
                    tiff[off + 11],
                ]))
                .expect("table_off");
                for (p, &poff) in offsets.iter().enumerate() {
                    tiff[table_off + p * 4..table_off + p * 4 + 4]
                        .copy_from_slice(&poff.to_le_bytes());
                }
            }
        }
        tiff
    };

    // Planar RGB: px0 = red (255,0,0), px1 = blue (0,0,255).
    let rgb = build_planar(&[&[255, 0], &[0, 0], &[0, 255]], false);
    let dec_rgb = decode_memory(&rgb, limits()).expect("planar RGB TIFF");
    assert_near(
        coarse_pixel(&dec_rgb, 0, 0)[0],
        0.6274,
        0.005,
        "planar RGB px0 red",
    );
    assert_near(
        coarse_pixel(&dec_rgb, 1, 0)[2],
        0.8956,
        0.005,
        "planar RGB px1 blue",
    );

    // Planar RGBA: px0 = white @ 50% alpha, px1 = transparent.
    let rgba = build_planar(&[&[255, 0], &[255, 0], &[255, 0], &[128, 0]], true);
    let dec_rgba = decode_memory(&rgba, limits()).expect("planar RGBA TIFF");
    assert_near(
        coarse_pixel(&dec_rgba, 0, 0)[3],
        128.0 / 255.0,
        0.005,
        "planar RGBA px0 alpha",
    );
    assert_near(
        coarse_pixel(&dec_rgba, 1, 0)[3],
        0.0,
        0.001,
        "planar RGBA px1 alpha",
    );
}

#[test]
fn bmp_rle8_and_rle4_reject_premature_eof_and_unpadded_absolute_runs() {
    let build_rle_bmp =
        |width: i32, height: i32, bpp: u16, compression: u32, data: &[u8]| -> Vec<u8> {
            let palette = [
                0_u8, 0, 255, 0, // 0: red
                0, 255, 0, 0, // 1: green
            ];
            let pixel_offset = u32::try_from(14 + 40 + palette.len()).expect("off");
            let file_size = pixel_offset + u32::try_from(data.len()).expect("len");
            let mut out = Vec::new();
            out.extend_from_slice(b"BM");
            out.extend_from_slice(&file_size.to_le_bytes());
            out.extend_from_slice(&0_u32.to_le_bytes());
            out.extend_from_slice(&pixel_offset.to_le_bytes());
            out.extend_from_slice(&40_u32.to_le_bytes());
            out.extend_from_slice(&width.to_le_bytes());
            out.extend_from_slice(&height.to_le_bytes());
            out.extend_from_slice(&1_u16.to_le_bytes());
            out.extend_from_slice(&bpp.to_le_bytes());
            out.extend_from_slice(&compression.to_le_bytes());
            out.extend_from_slice(&u32::try_from(data.len()).expect("img").to_le_bytes());
            out.extend_from_slice(&[0_u8; 8]);
            out.extend_from_slice(&2_u32.to_le_bytes()); // biClrUsed
            out.extend_from_slice(&0_u32.to_le_bytes());
            out.extend_from_slice(&palette);
            out.extend_from_slice(data);
            out
        };

    // RLE8 missing EOB (ends after EOL).
    let rle8_no_eob = build_rle_bmp(2, 1, 8, 1, &[2, 0, 0, 0]);
    assert!(decode_memory(&rle8_no_eob, limits()).is_err());

    // RLE8 odd absolute run (3 bytes) missing required pad byte.
    let rle8_no_pad = build_rle_bmp(3, 1, 8, 1, &[0, 3, 0, 1, 0]);
    assert!(decode_memory(&rle8_no_pad, limits()).is_err());

    // RLE8 odd absolute run WITH pad byte + EOB succeeds.
    let rle8_ok = build_rle_bmp(3, 1, 8, 1, &[0, 3, 0, 1, 0, 0, 0, 1]);
    assert!(decode_memory(&rle8_ok, limits()).is_ok());

    // RLE4 missing EOB.
    let rle4_no_eob = build_rle_bmp(2, 1, 4, 2, &[2, 0x01, 0, 0]);
    assert!(decode_memory(&rle4_no_eob, limits()).is_err());

    // RLE4 odd-byte absolute run (5 nibbles = 3 bytes) missing required pad byte.
    let rle4_no_pad = build_rle_bmp(5, 1, 4, 2, &[0, 5, 0x01, 0x01, 0x00]);
    assert!(decode_memory(&rle4_no_pad, limits()).is_err());

    // RLE4 odd-byte absolute run WITH pad byte + EOB succeeds.
    let rle4_ok = build_rle_bmp(5, 1, 4, 2, &[0, 5, 0x01, 0x01, 0x00, 0x00, 0, 1]);
    assert!(decode_memory(&rle4_ok, limits()).is_ok());
}

// ---------------------------------------------------------------------------
// Slice 3A regression tests
// ---------------------------------------------------------------------------

#[test]
fn large_generic_ftyp_requires_linear_brand_work() {
    let dir = TestTempDir::new("linear-ftyp");
    let path = dir.path().join("extensionless");
    let brands = 300_000;
    let mut payload = b"mif1\0\0\0\0".to_vec();
    payload.extend_from_slice(&b"miaf".repeat(brands));
    payload.extend_from_slice(b"avis");
    std::fs::write(&path, mp4_box(*b"ftyp", &payload)).expect("write ftyp");
    super::isobmff::BRANDS_SCANNED.set(0);
    assert_eq!(
        super::probe_file_format(&path).expect("probe file"),
        ImageFormat::Avif
    );
    let scanned = super::isobmff::BRANDS_SCANNED.get();
    assert!(
        (brands..=3 * brands).contains(&scanned),
        "{scanned} brands scanned"
    );
}

#[cfg(unix)]
#[test]
fn magic_probe_rejects_special_files() {
    let dir = TestTempDir::new("special-files");
    let fifo = dir.path().join("pipe");
    assert!(
        std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .expect("create FIFO")
            .success()
    );
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = sender.send(super::is_supported_image_file(&fifo));
    });
    assert!(
        !receiver
            .recv_timeout(std::time::Duration::from_secs(3))
            .expect("probe blocked opening a FIFO")
    );
    let socket = dir.path().join("socket");
    let _listener = std::os::unix::net::UnixListener::bind(&socket).expect("bind test socket");
    assert!(!super::is_supported_image_file(&socket));
    assert!(!super::is_supported_image_file(std::path::Path::new(
        "/dev/zero"
    )));
}

#[test]
fn p3_l1_long_ftyp_file_and_memory_probes_agree() {
    // Build a >1,024-byte `ftyp` box with generic `mif1` major brand and `avif`
    // compatible brand placed beyond byte 2,048.
    let mut ftyp = Vec::new();
    let pad_brands = 600_usize; // 600 * 4 = 2,400 bytes of padding brands
    let total_size = u32::try_from(16 + pad_brands * 4 + 4).expect("ftyp size");
    ftyp.extend_from_slice(&total_size.to_be_bytes());
    ftyp.extend_from_slice(b"ftyp");
    ftyp.extend_from_slice(b"mif1");
    ftyp.extend_from_slice(&0_u32.to_be_bytes());
    for _ in 0..pad_brands {
        ftyp.extend_from_slice(b"miaf");
    }
    ftyp.extend_from_slice(b"avif");

    assert_eq!(detect_format(&ftyp, None), Some(ImageFormat::Avif));

    // A truncated 1,024-byte prefix with `has_more = true` must be inconclusive,
    // not prematurely committed to HEIC.
    assert_eq!(
        super::isobmff::probe_isobmff_brand(&ftyp[..1_024], true),
        super::isobmff::IsobmffProbe::Incomplete
    );

    let dir = TestTempDir::new("p3-l1-long-ftyp");
    let path = dir.path().join("extensionless");
    std::fs::write(&path, &ftyp).expect("write ftyp");
    assert!(super::is_supported_image_file(&path));

    // File probe via `probe_file_and_detect` must classify as AVIF, matching memory.
    let mut file = std::fs::File::open(&path).expect("open ftyp");
    let (_, probed) =
        super::probe_file_and_detect(&mut file, &path, 64 * 1024, true).expect("probe file");
    assert_eq!(probed, Some(ImageFormat::Avif));

    // Decoding the file must NOT fail with the HEIC-disabled error; it must dispatch
    // to AVIF (and report missing `meta` box).
    let file_err = decode_file(&path, limits()).expect_err("stub avif fails decode");
    let mem_err = decode_memory(&ftyp, limits()).expect_err("stub avif fails decode");
    let file_msg = file_err.to_string();
    let mem_msg = mem_err.to_string();
    assert!(
        !file_msg.contains("HEIC"),
        "file dispatched to HEIC: {file_msg}"
    );
    assert_eq!(file_msg, mem_msg);
}

#[test]
fn p3_l2_pnm_probe_handles_comments_beyond_512_bytes() {
    let mut ppm = Vec::new();
    ppm.extend_from_slice(b"P6\n# ");
    ppm.extend(std::iter::repeat_n(b'c', 1_200));
    ppm.extend_from_slice(b"\n1 1\n255\n");
    ppm.extend_from_slice(&[255, 0, 0]);

    assert_eq!(
        super::pnm::probe_header(&ppm[..512]),
        super::pnm::PnmProbe::Incomplete
    );
    assert_eq!(detect_format(&ppm, None), Some(ImageFormat::Pnm));
    assert!(decode_memory(&ppm, limits()).is_ok());

    let dir = TestTempDir::new("p3-l2-pnm-comment");
    let path = dir.path().join("no_ext");
    std::fs::write(&path, &ppm).expect("write ppm");
    assert!(super::is_supported_image_file(&path));
    assert!(decode_file(&path, limits()).is_ok());

    // Invalid token after long comment must still be rejected as Invalid (not Incomplete).
    let mut not_ppm = Vec::new();
    not_ppm.extend_from_slice(b"P6\n# ");
    not_ppm.extend(std::iter::repeat_n(b'x', 800));
    not_ppm.extend_from_slice(b"\nnot_a_number\n");
    assert_eq!(
        super::pnm::probe_header(&not_ppm),
        super::pnm::PnmProbe::Invalid
    );
    assert_eq!(detect_format(&not_ppm, None), None);
}

#[test]
fn p3_l3_svg_probe_handles_long_comment_without_doctype() {
    let comment = "a".repeat(1_200);
    let svg = format!(
        "<?xml version=\"1.0\"?><!-- {comment} --><svg xmlns=\"http://www.w3.org/2000/svg\" width=\"2\" height=\"2\"><rect width=\"2\" height=\"2\" fill=\"red\"/></svg>"
    );
    let bytes = svg.as_bytes();
    assert_eq!(
        super::svg::probe_xml_prologue(&bytes[..512]),
        super::svg::SvgProbe::Incomplete
    );
    assert_eq!(detect_format(bytes, None), Some(ImageFormat::Svg));
    assert!(decode_memory(bytes, limits()).is_ok());

    let dir = TestTempDir::new("p3-l3-svg-comment");
    let path = dir.path().join("no_ext");
    std::fs::write(&path, bytes).expect("write svg");
    assert!(super::is_supported_image_file(&path));
    assert!(decode_file(&path, limits()).is_ok());

    // Long comment followed by non-SVG root must still be rejected.
    let xml = format!("<!-- {comment} --><html><body>hi</body></html>");
    assert_eq!(detect_format(xml.as_bytes(), None), None);
}

#[test]
fn p3b_h1_svg_pattern_and_filter_allocation_bounds() {
    let tight = DecodeLimits {
        memory_ceiling_bytes: 2 * 1024 * 1024,
    };

    // Valid small <pattern> renders cleanly.
    let valid_pattern = r#"<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16">
        <defs><pattern id="p" width="4" height="4" patternUnits="userSpaceOnUse">
            <rect width="2" height="2" fill="red"/>
        </pattern></defs>
        <rect width="16" height="16" fill="url(#p)"/>
    </svg>"#;
    assert!(decode_memory(valid_pattern.as_bytes(), tight).is_ok());

    // Valid small <filter> renders cleanly.
    let valid_filter = r#"<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16">
        <defs><filter id="f"><feGaussianBlur stdDeviation="1"/></filter></defs>
        <rect width="16" height="16" fill="blue" filter="url(#f)"/>
    </svg>"#;
    assert!(decode_memory(valid_filter.as_bytes(), tight).is_ok());

    // Over-budget transformed <pattern> (4096x4096 * 4 = 64 MiB > 2 MiB) is rejected.
    let huge_pattern = r#"<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16">
        <defs><pattern id="p" width="4096" height="4096" patternUnits="userSpaceOnUse">
            <rect width="1" height="1" fill="red"/>
        </pattern></defs>
        <rect width="16" height="16" fill="url(#p)"/>
    </svg>"#;
    let err = decode_memory(huge_pattern.as_bytes(), tight).expect_err("huge pattern rejected");
    assert!(
        matches!(
            err,
            DecodeError::DecoderMemoryLimit { .. } | DecodeError::SizeOverflow
        ),
        "unexpected error: {err:?}"
    );

    // Over-budget scaled <pattern> via patternTransform is also rejected.
    let scaled_pattern = r#"<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16">
        <defs><pattern id="p" width="4" height="4" patternUnits="userSpaceOnUse" patternTransform="scale(1024)">
            <rect width="1" height="1" fill="red"/>
        </pattern></defs>
        <rect width="16" height="16" fill="url(#p)"/>
    </svg>"#;
    let err = decode_memory(scaled_pattern.as_bytes(), tight).expect_err("scaled pattern rejected");
    assert!(
        matches!(
            err,
            DecodeError::DecoderMemoryLimit { .. } | DecodeError::SizeOverflow
        ),
        "unexpected error: {err:?}"
    );

    // Over-budget <filter> layer (256x256 canvas with 5x filter region = 1280x1280 * 4 = 6.25 MiB)
    // is rejected under a 2 MiB ceiling.
    let huge_filter = r#"<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256">
        <defs><filter id="f" x="-200%" y="-200%" width="500%" height="500%">
            <feGaussianBlur stdDeviation="1"/>
        </filter></defs>
        <rect width="256" height="256" fill="green" filter="url(#f)"/>
    </svg>"#;
    let err = decode_memory(huge_filter.as_bytes(), tight).expect_err("huge filter rejected");
    assert!(
        matches!(
            err,
            DecodeError::DecoderMemoryLimit { .. } | DecodeError::SizeOverflow
        ),
        "unexpected error: {err:?}"
    );
}

#[test]
fn p3b_h2_jxr_oversized_tile_directory_rejected_pre_parse() {
    // Minimal bare T.832 codestream claiming 4096x4096 tiles in frequency mode
    // with `index_table_present = 1` (67,108,864 entries = 512 MiB Vec), while
    // only containing a ~8 KiB header + startcode.
    let cols_minus_1: u16 = 4095;
    let rows_minus_1: u16 = 4095;
    let mut cs = Vec::new();
    cs.extend_from_slice(b"WMPHOTO\0");
    cs.push(0x10); // RESERVED_B = 1
    cs.push(0x80 | 0x40 | 0x04); // tiling | frequency_mode | index_table_present
    cs.push(0x80); // short_header = 1
    cs.push(0x70); // RGB, 8-bit
    cs.extend_from_slice(&0xFFFF_u16.to_be_bytes()); // width_minus1
    cs.extend_from_slice(&0xFFFF_u16.to_be_bytes()); // height_minus1
    // 12-bit cols_minus_1 + 12-bit rows_minus_1
    cs.push(u8::try_from(cols_minus_1 >> 4).expect("12-bit"));
    cs.push(u8::try_from(((cols_minus_1 & 0x0F) << 4) | (rows_minus_1 >> 8)).expect("12-bit"));
    cs.push(u8::try_from(rows_minus_1 & 0xFF).expect("12-bit"));
    // Tile widths & heights (1 byte each since short_header = 1)
    cs.extend(std::iter::repeat_n(
        1_u8,
        usize::from(cols_minus_1) + usize::from(rows_minus_1),
    ));
    // IMAGE_PLANE_HEADER first byte: internal_color=0, scaled=0, bands_present=0 (All -> 4 bands)
    cs.push(0x00);
    // INDEX_TABLE_STARTCODE = 0x0001
    cs.extend_from_slice(&[0x00, 0x01]);

    let err = super::jxr::prevalidate_tile_directory(&cs, limits())
        .expect_err("oversized tile table must be rejected before JxrView::parse");
    assert!(
        err.to_string()
            .contains("tile packet index table exceeds input bounds"),
        "unexpected error: {err}"
    );

    // Also verify the memory-ceiling check when enough 0xFF 1-byte VLWs are present
    // in the input slice (16x16 = 256 tiles * 4 bands = 1024 entries = 8 KiB Vec<u64>).
    let mut mem_cs = Vec::new();
    mem_cs.extend_from_slice(b"WMPHOTO\0");
    mem_cs.push(0x10);
    mem_cs.push(0x80 | 0x40 | 0x04);
    mem_cs.push(0x80);
    mem_cs.push(0x70);
    mem_cs.extend_from_slice(&255_u16.to_be_bytes());
    mem_cs.extend_from_slice(&255_u16.to_be_bytes());
    let c1: u16 = 15;
    let r1: u16 = 15;
    mem_cs.push(u8::try_from(c1 >> 4).expect("12-bit"));
    mem_cs.push(u8::try_from(((c1 & 0x0F) << 4) | (r1 >> 8)).expect("12-bit"));
    mem_cs.push(u8::try_from(r1 & 0xFF).expect("12-bit"));
    mem_cs.extend(std::iter::repeat_n(1_u8, 30));
    mem_cs.push(0x00); // All (4 bands)
    mem_cs.extend_from_slice(&[0x00, 0x01]);
    mem_cs.extend(std::iter::repeat_n(0xFF_u8, 1_024));

    let tiny = DecodeLimits {
        memory_ceiling_bytes: 4_096,
    };
    let err = super::jxr::prevalidate_tile_directory(&mem_cs, tiny)
        .expect_err("tile table exceeding memory ceiling must be rejected");
    assert!(matches!(
        err,
        DecodeError::DecoderMemoryLimit { limit: 4_096 }
    ));
    assert!(super::jxr::prevalidate_tile_directory(&mem_cs, limits()).is_ok());
}

#[test]
fn p3b_m1_m2_isobmff_meta_budget_caps_iinf_and_empty_records() {
    fn make_box(fourcc: [u8; 4], payload: &[u8]) -> Vec<u8> {
        let len = u32::try_from(8 + payload.len()).expect("box len");
        let mut out = Vec::with_capacity(8 + payload.len());
        out.extend_from_slice(&len.to_be_bytes());
        out.extend_from_slice(&fourcc);
        out.extend_from_slice(payload);
        out
    }

    // M1: `iinf` with many MIME entries (each with invalid UTF-8 bytes that expand 3x).
    let mut iinf_payload = vec![0, 0, 0, 0]; // version 0, flags 0
    let entry_count: u16 = 200;
    iinf_payload.extend_from_slice(&entry_count.to_be_bytes());
    for id in 1..=entry_count {
        let mut infe = vec![2, 0, 0, 0]; // version 2
        infe.extend_from_slice(&id.to_be_bytes());
        infe.extend_from_slice(&0_u16.to_be_bytes());
        infe.extend_from_slice(b"mime");
        infe.push(0); // empty item_name
        infe.extend(std::iter::repeat_n(0xFF_u8, 64)); // 64 invalid UTF-8 bytes -> 192 worst-case
        infe.push(0);
        iinf_payload.extend_from_slice(&make_box(*b"infe", &infe));
    }
    let pitm = make_box(*b"pitm", &[0, 0, 0, 0, 0, 1]);
    let mut meta_payload = vec![0, 0, 0, 0];
    meta_payload.extend_from_slice(&pitm);
    meta_payload.extend_from_slice(&make_box(*b"iinf", &iinf_payload));
    let meta = make_box(*b"meta", &meta_payload);

    let tiny = DecodeLimits {
        memory_ceiling_bytes: 1_024,
    };
    assert!(matches!(
        super::isobmff::AvifContainer::parse(&meta, tiny),
        Err(DecodeError::DecoderMemoryLimit { .. })
    ));

    // M2: `iloc` with many zero-extent items (enclosing HashMap entries must be charged).
    let mut iloc_payload = vec![0, 0, 0, 0]; // version 0
    iloc_payload.push(0); // offset_size=0, length_size=0
    iloc_payload.push(0); // base_offset_size=0
    let iloc_count: u16 = 500;
    iloc_payload.extend_from_slice(&iloc_count.to_be_bytes());
    for id in 1..=iloc_count {
        iloc_payload.extend_from_slice(&id.to_be_bytes());
        iloc_payload.extend_from_slice(&0_u16.to_be_bytes()); // data_ref_index
        iloc_payload.extend_from_slice(&0_u16.to_be_bytes()); // extent_count = 0
    }
    let mut meta2 = vec![0, 0, 0, 0];
    meta2.extend_from_slice(&pitm);
    meta2.extend_from_slice(&make_box(*b"iloc", &iloc_payload));
    assert!(matches!(
        super::isobmff::AvifContainer::parse(&make_box(*b"meta", &meta2), tiny),
        Err(DecodeError::DecoderMemoryLimit { .. })
    ));

    // M2: `ipco` with many empty/unknown property boxes.
    let mut ipco_payload = Vec::new();
    for _ in 0..500 {
        ipco_payload.extend_from_slice(&make_box(*b"xxxx", &[]));
    }
    let mut meta3 = vec![0, 0, 0, 0];
    meta3.extend_from_slice(&pitm);
    meta3.extend_from_slice(&make_box(*b"iprp", &make_box(*b"ipco", &ipco_payload)));
    assert!(matches!(
        super::isobmff::AvifContainer::parse(&make_box(*b"meta", &meta3), tiny),
        Err(DecodeError::DecoderMemoryLimit { .. })
    ));

    // M2: `grpl` with many empty `altr` groups.
    let mut grpl_payload = Vec::new();
    for gid in 1..=500_u32 {
        let mut altr = vec![0, 0, 0, 0];
        altr.extend_from_slice(&gid.to_be_bytes());
        altr.extend_from_slice(&0_u32.to_be_bytes()); // count = 0
        grpl_payload.extend_from_slice(&make_box(*b"altr", &altr));
    }
    let mut meta4 = vec![0, 0, 0, 0];
    meta4.extend_from_slice(&pitm);
    meta4.extend_from_slice(&make_box(*b"grpl", &grpl_payload));
    assert!(matches!(
        super::isobmff::AvifContainer::parse(&make_box(*b"meta", &meta4), tiny),
        Err(DecodeError::DecoderMemoryLimit { .. })
    ));
}

#[cfg(feature = "heic")]
#[test]
fn p3b_heic_preflight_security_limits_and_depth_budgeting() {
    // H3: Tiny transformed crop (16x16) over a huge coded `ispe` (4096x4096)
    // must be rejected when coded dimensions exceed `memory_ceiling_bytes`.
    let tight = DecodeLimits {
        memory_ceiling_bytes: 2 * 1024 * 1024,
    };
    let whole = DecodeTarget::Image {
        maximum_retained_bytes: None,
    };
    let err = super::heic::check_heic_preflight(16, 16, 4096, 4096, 4, 3, tight, whole)
        .expect_err("oversized ispe coded dimensions must be rejected");
    assert!(matches!(err, DecodeError::OutputMemoryLimit { .. }));
    assert!(super::heic::check_heic_preflight(16, 16, 16, 16, 4, 3, tight, whole).is_ok());

    // M3: `SecurityLimits` caps `max_color_profile_size`, `max_memory_block_size`,
    // `max_total_memory`, and `max_image_size_pixels` without setting 0 (unlimited).
    let sec = super::heic::build_security_limits(512 * 1024, Some(100_000));
    assert!(sec.max_color_profile_size() > 0 && sec.max_color_profile_size() <= 512 * 1024);
    assert!(sec.max_memory_block_size() > 0 && sec.max_memory_block_size() <= 512 * 1024);
    assert!(sec.max_total_memory() > 0 && sec.max_total_memory() <= 512 * 1024);
    assert!(sec.max_image_size_pixels() > 0 && sec.max_image_size_pixels() <= 100_000);

    // Also bounded by `MAX_METADATA_BYTES` when memory ceiling is larger.
    let sec_big = super::heic::build_security_limits(512 * 1024 * 1024, None);
    let max_meta = u32::try_from(crate::metadata::MAX_METADATA_BYTES).expect("u32");
    assert!(sec_big.max_color_profile_size() > 0 && sec_big.max_color_profile_size() <= max_meta);

    // M4: 8-bit color (4 ch) with >8-bit alpha (e.g. 10-bit) promotes to u16 (8 B/px).
    assert_eq!(
        super::heic::output_storage_bytes(100, 100, 4, 8).expect("bytes"),
        40_000
    );
    assert_eq!(
        super::heic::output_storage_bytes(100, 100, 4, 10).expect("bytes"),
        80_000
    );
    assert_eq!(
        super::heic::output_storage_bytes(100, 100, 3, 8).expect("bytes"),
        30_000
    );
    assert_eq!(
        super::heic::output_storage_bytes(100, 100, 2, 12).expect("bytes"),
        40_000
    );
}

/// Retained bytes of an image small enough for a full-resolution coarse
/// preview: its canonical samples plus one straight RGBA `f32` per pixel.
fn small_image_cost(width: u32, height: u32, stored_bytes_per_pixel: usize) -> usize {
    let pixels = width as usize * height as usize;
    pixels * (stored_bytes_per_pixel + size_of::<[f32; 4]>())
}

fn canonical_rows(image: &DecodedImage) -> Vec<u32> {
    let (width, height) = image.store.dimensions();
    let mut rows = vec![0.0_f32; width as usize * height as usize * 4];
    for (row, destination) in (0..height).zip(rows.chunks_exact_mut(width as usize * 4)) {
        image
            .store
            .read_canonical_row_range_rgba_f32(row, 0, destination)
            .expect("row inside decoded bounds");
    }
    rows.into_iter().map(f32::to_bits).collect()
}

#[test]
fn opaque_decodes_store_rgb16f_and_read_back_with_alpha_one() {
    let (width, height) = (5_u32, 3_u32);
    let rgb = (0..width * height * 3)
        .map(|index| u8::try_from(index * 17 % 256).expect("byte"))
        .collect::<Vec<_>>();
    let rgba = rgb
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|&[red, green, blue]| [red, green, blue, u8::MAX])
        .collect::<Vec<_>>();

    // The same colors with an alpha channel of 255 keep RGBA16F, and must read
    // back identically to every opaque RGB16F store.
    let reference = decode_memory(
        &encode_png(
            width,
            height,
            PngColorType::Rgba,
            BitDepth::Eight,
            &rgba,
            &[],
        ),
        limits(),
    )
    .expect("decode RGBA PNG");
    assert_eq!(reference.store.stored_bytes_per_pixel(), 8);
    assert_eq!(
        reference.store.memory_cost_bytes(),
        small_image_cost(width, height, 8)
    );
    let reference_rows = canonical_rows(&reference);
    let reference_tile = reference.store.read_tile_rgba16f(0, 0).expect("tile");

    let png = encode_png(width, height, PngColorType::Rgb, BitDepth::Eight, &rgb, &[]);
    let mut ppm = format!("P6\n{width} {height}\n255\n").into_bytes();
    ppm.extend_from_slice(&rgb);
    let qoi = qoi::Encoder::new(&rgb, width, height)
        .expect("QOI encoder")
        .encode_to_vec()
        .expect("encode QOI");
    // Top-down BGR rows, each padded to four bytes.
    let bmp_pixels = rgb
        .chunks_exact(width as usize * 3)
        .flat_map(|row| {
            let mut bgr = row
                .as_chunks::<3>()
                .0
                .iter()
                .flat_map(|&[red, green, blue]| [blue, green, red])
                .collect::<Vec<_>>();
            bgr.resize(bgr.len().next_multiple_of(4), 0);
            bgr
        })
        .collect::<Vec<_>>();
    let bmp = build_bmp(5, -3, 24, 0, &[], &bmp_pixels);

    let one = half::f16::ONE.to_bits().to_le_bytes();
    for (name, bytes) in [("PNG", png), ("PPM", ppm), ("QOI", qoi), ("BMP", bmp)] {
        let image = decode_memory(&bytes, limits()).expect(name);
        assert_eq!(image.store.stored_bytes_per_pixel(), 6, "{name}");
        let cost = small_image_cost(width, height, 6);
        assert_eq!(image.store.memory_cost_bytes(), cost, "{name}");
        assert_eq!(image.memory_cost_bytes, cost, "{name}");
        assert_eq!(canonical_rows(&image), reference_rows, "{name} rows");
        let rows = canonical_rows(&image);
        assert!(
            rows.as_chunks::<4>()
                .0
                .iter()
                .all(|pixel| pixel[3] == 1.0_f32.to_bits()),
            "{name} rows read alpha 1"
        );
        let tile = image.store.read_tile_rgba16f(0, 0).expect("tile");
        assert!(
            tile.as_chunks::<8>()
                .0
                .iter()
                .all(|pixel| pixel[6..] == one),
            "{name} tiles read alpha 1"
        );
        assert_eq!(tile, reference_tile, "{name} tile");
    }
}

#[test]
fn opaque_prefetch_budget_charges_rgb16f_storage_exactly() {
    let (width, height) = (16_u32, 8_u32);
    let pixels = (width * height) as usize;
    for (color_type, channels, bytes_per_pixel) in
        [(PngColorType::Rgb, 3, 6), (PngColorType::Rgba, 4, 8)]
    {
        let png = encode_png(
            width,
            height,
            color_type,
            BitDepth::Eight,
            &vec![90; pixels * channels],
            &[],
        );
        let prefetch = |budget| {
            super::decode_non_jxl(ImageFormat::Png, &png, limits(), Some(budget), &|| {
                Rendition::Hdr
            })
        };
        let cost = crate::units::u64_from_usize(small_image_cost(width, height, bytes_per_pixel));
        let image = prefetch(cost).expect("an image fits a budget of its exact cost");
        assert_eq!(image.store.stored_bytes_per_pixel(), bytes_per_pixel);
        assert_eq!(crate::units::u64_from_usize(image.memory_cost_bytes), cost);
        assert!(matches!(
            prefetch(cost - 1),
            Err(DecodeError::PrefetchTooLarge { required, available })
                if required == cost && available == cost - 1
        ));
    }
}

#[test]
fn alpha_decodes_keep_rgba16f_storage() {
    // 32-bit BMP: semi-transparent white and a fully transparent pixel.
    let bmp = build_bmp(2, -1, 32, 0, &[], &[255, 255, 255, 128, 0, 0, 255, 0]);
    let image = decode_memory(&bmp, limits()).expect("decode 32-bit BMP");
    assert_eq!(image.store.stored_bytes_per_pixel(), 8);
    assert_eq!(image.memory_cost_bytes, small_image_cost(2, 1, 8));
    assert_near(
        canonical_pixel(&image, 0, 0)[3],
        0.501_96,
        0.003,
        "BMP alpha",
    );
    assert_eq!(canonical_pixel(&image, 1, 0), [0.0; 4]);

    // A 32-bit BMP whose alpha bytes are all zero is opaque, although the
    // header alone could not tell before decoding.
    let bmp = build_bmp(2, -1, 32, 0, &[], &[255, 255, 255, 0, 0, 0, 255, 0]);
    let image = decode_memory(&bmp, limits()).expect("decode 32-bit BMP without alpha");
    assert_eq!(image.store.stored_bytes_per_pixel(), 6);
    assert_eq!(image.memory_cost_bytes, small_image_cost(2, 1, 6));
    assert_eq!(canonical_pixel(&image, 1, 0)[3], 1.0);

    let qoi = qoi::Encoder::new(&[255_u8, 0, 0, 64], 1, 1)
        .expect("QOI encoder")
        .encode_to_vec()
        .expect("encode QOI");
    let image = decode_memory(&qoi, limits()).expect("decode RGBA QOI");
    assert_eq!(image.store.stored_bytes_per_pixel(), 8);
    assert_eq!(image.memory_cost_bytes, small_image_cost(1, 1, 8));

    let svg = br#"<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24"/>"#;
    let image = decode_memory(svg, limits()).expect("decode SVG");
    let (width, height) = image.store.dimensions();
    assert_eq!(image.store.stored_bytes_per_pixel(), 8);
    assert_eq!(
        image.store.memory_cost_bytes(),
        small_image_cost(width, height, 8)
    );
}

#[test]
fn cropped_avif_prefetch_admits_retained_clean_aperture_not_coded_frame() {
    let mut builder = TestAvifBuilder::new(1);
    let size = builder.add_prop(box_ispe(4, 2));
    // A 1x1 clean aperture at (2, 1) of the opaque 4x2 coded frame.
    let payload: Vec<u8> = [1_i32, 1, 1, 1, 1, 2, 1, 2]
        .into_iter()
        .flat_map(i32::to_be_bytes)
        .collect();
    let aperture = builder.add_prop(mp4_box(*b"clap", &payload));
    builder.add_item(
        1,
        *b"av01",
        AV1_QUADRANTS_4X2.to_vec(),
        vec![size, aperture],
    );
    let bytes = builder.build();
    let prefetch = |budget| {
        super::decode_non_jxl(ImageFormat::Avif, &bytes, limits(), Some(budget), &|| {
            Rendition::Hdr
        })
    };
    let cost = crate::units::u64_from_usize(small_image_cost(1, 1, 6));
    // The coded frame has more pixels than a `budget / 8` frame size limit
    // would let dav1d decode.
    assert!(cost / 8 < 4 * 2);
    let image = prefetch(cost).expect("the clean aperture fits its exact cost");
    assert_eq!((image.width, image.height), (1, 1));
    assert_eq!(image.store.stored_bytes_per_pixel(), 6);
    assert_eq!(crate::units::u64_from_usize(image.memory_cost_bytes), cost);
    // A budget below the retained cost must fail with the typed error that the
    // coordinator retries when the prefetch is promoted to a demand decode.
    assert!(matches!(
        prefetch(cost - 1),
        Err(DecodeError::PrefetchTooLarge { required, available })
            if required == cost && available == cost - 1
    ));
}

fn assert_same_preview(preview: &DecodedPreview, full: &DecodedImage, name: &str) {
    let bits = |pixels: &[f32]| {
        pixels
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        (preview.width, preview.height),
        full.store.coarse_dimensions(),
        "{name}"
    );
    assert!(
        bits(preview.pixels.as_flattened()) == bits(full.store.coarse_pixels()),
        "{name} pixels"
    );
    assert_eq!(preview.source_peak, full.source_peak, "{name} peak");
}

#[test]
fn previews_of_jxl_files_match_their_sdr_image() {
    for name in [
        "jxl/pattern-gain-map.jxl",
        "jxl/pattern-pq.jxl",
        "jxl/alpha.jxl",
    ] {
        let path = fixture_path(name);
        let full = decode_file_with_rendition(&path, limits(), Rendition::Sdr).expect(name);
        let preview = decode_file_preview(&path, limits(), (80, 56)).expect(name);
        assert_same_preview(&preview, &full, name);
    }
}

const PREVIEW: DecodeTarget = DecodeTarget::Preview { bounds: (80, 56) };

fn decode_preview(bytes: &[u8], limits: DecodeLimits) -> Result<DecodedPreview, DecodeError> {
    decode_preview_target(bytes, limits, PREVIEW)
}

fn decode_preview_target(
    bytes: &[u8],
    limits: DecodeLimits,
    target: DecodeTarget,
) -> Result<DecodedPreview, DecodeError> {
    let format = detect_format(bytes, None).expect("known format");
    decode_raw(format, bytes.into(), limits, target, |raw| {
        finalize_preview(raw, limits)
    })
}

/// The pixels fill several strips per worker, and rows end inside the last
/// SIMD vector of a color transform.
#[test]
#[expect(clippy::too_many_lines)] // One raw image per conversion path.
fn previews_match_the_full_conversion_bit_for_bit() {
    use super::gain_map::{
        GainMapCandidate, GainMapEquation, GainMapMetadata, GainMapPixels, IsoChannel,
    };
    use super::pipeline::{AlphaMode, ColorSpec, Orientation, PixelData, RawImage, finalize};

    type MakeRaw<'a> = &'a dyn Fn() -> RawImage<'static>;
    const LONG: u32 = 4_201;
    const SHORT: u32 = 151;
    let count = LONG as usize * SHORT as usize;
    let codes = |channels: usize| {
        (0..count * channels).map(|i| u16::try_from(i * 7_919 % 65_521).expect("16-bit code"))
    };
    let u8_samples = |channels| PixelData::U8 {
        samples: codes(channels).map(|v| v.to_le_bytes()[0]).collect(),
        channels,
    };
    let u16_samples = |channels| PixelData::U16 {
        samples: codes(channels).collect(),
        channels,
    };
    let f32_samples = |channels| PixelData::F32 {
        samples: codes(channels).map(|v| f32::from(v) / 30_000.0).collect(),
        channels,
    };
    let raw = |pixels, alpha, color| RawImage {
        svg: None,
        width: LONG,
        height: SHORT,
        pixels,
        alpha,
        is_cmyk: false,
        orientation: Orientation::Identity,
        color,
        intensity_target: Some(
            crate::color::SourceIntensityTarget::new(1_000.0).expect("valid nits"),
        ),
        linear_unit: None,
        exif: None,
        xmp: None,
        sanitize_non_finite: false,
        clamp_to_nominal_range: true,
        gain_map: None,
    };
    let opaque = AlphaMode::Opaque;
    let icc = || {
        ColorSpec::Icc(
            ColorProfile::new_display_p3()
                .encode()
                .expect("encode P3 ICC"),
        )
    };
    let pq = || ColorSpec::from_cicp(9, 16, 0, true).expect("PQ");
    let linear = || ColorSpec::linear_primaries(super::pipeline::Primaries::BT2020);
    let rotated = |mut raw: RawImage<'static>, orientation| {
        (raw.width, raw.height) = (SHORT, LONG);
        raw.orientation = orientation;
        raw
    };
    let gain_map_from_hdr_base = || RawImage {
        gain_map: Some(GainMapCandidate::Deferred {
            metadata: GainMapMetadata {
                use_base_color_space: true,
                equation: GainMapEquation::Iso21496 {
                    channels: [IsoChannel::validated(0.0, 2.0, 1.0, 0.0, 0.0).expect("chan"); 3],
                    base_headroom: 2.0,
                    alternate_headroom: 0.0,
                },
                alternate_color: None,
            },
            decode: Box::new(|_, _| GainMapPixels::from_u8(2, 2, 1, &[0, 80, 160, 255])),
        }),
        ..raw(f32_samples(3), opaque, linear())
    };
    let cases: [(&str, MakeRaw<'_>); 11] = [
        ("opaque 8-bit", &|| {
            raw(u8_samples(3), opaque, ColorSpec::srgb())
        }),
        ("opaque 16-bit", &|| {
            raw(u16_samples(3), opaque, ColorSpec::srgb())
        }),
        ("straight alpha", &|| {
            raw(u8_samples(4), AlphaMode::Straight, ColorSpec::srgb())
        }),
        ("associated linear alpha", &|| {
            raw(f32_samples(4), AlphaMode::Associated, linear())
        }),
        ("ICC", &|| raw(u8_samples(3), opaque, icc())),
        ("ICC with alpha", &|| {
            raw(u8_samples(4), AlphaMode::Straight, icc())
        }),
        ("CMYK", &|| RawImage {
            is_cmyk: true,
            ..raw(u8_samples(4), opaque, ColorSpec::srgb())
        }),
        ("gray", &|| raw(u8_samples(1), opaque, ColorSpec::srgb())),
        ("PQ", &|| raw(u16_samples(3), opaque, pq())),
        ("rotated ICC", &|| {
            rotated(raw(u8_samples(3), opaque, icc()), Orientation::Rotate90)
        }),
        ("gain map on an HDR base", &gain_map_from_hdr_base),
    ];
    let limits = DecodeLimits::from_memory_ceiling_mib(256);
    for (name, make) in cases {
        let full = finalize(make(), limits, None, &|| Rendition::Sdr).expect(name);
        assert_eq!(full.store.coarse_downsample(), 2, "{name}");
        let preview = finalize_preview(make(), limits).expect(name);
        assert_same_preview(&preview, &full, name);
        let above_white = full.source_peak.nits() > f64::from(HDR_REFERENCE_WHITE_NITS);
        assert_eq!(
            above_white,
            ["PQ", "associated linear alpha"].contains(&name),
            "{name}"
        );
    }
}

#[test]
fn previews_of_decoded_files_match_their_sdr_image() {
    let samples: Vec<u8> = (0..=250).cycle().take(64 * 48 * 8).collect();
    let png = |color, depth, channels: usize| {
        encode_png(64, 48, color, depth, &samples[..64 * 48 * channels], &[])
    };
    let mut avif = TestAvifBuilder::new(1);
    let extent = avif.add_prop(box_ispe(4, 2));
    let rotation = avif.add_prop(box_irot(1));
    let alpha = avif.add_prop(box_auxc(super::isobmff::ALPHA_AUX_URN));
    avif.add_item(
        1,
        *b"av01",
        AV1_QUADRANTS_4X2.to_vec(),
        vec![extent, rotation],
    );
    avif.add_item(
        2,
        *b"av01",
        AV1_ALPHA_4X2_HALF.to_vec(),
        vec![extent, alpha],
    );
    avif.add_iref(*b"auxl", 2, vec![1]);
    let mut webp = Vec::new();
    image_webp::WebPEncoder::new(&mut webp)
        .encode(
            &samples[..64 * 48 * 4],
            64,
            48,
            image_webp::ColorType::Rgba8,
        )
        .expect("encode WebP");
    let files = [
        ("PNG", png(PngColorType::Rgb, BitDepth::Eight, 3)),
        ("16-bit PNG", png(PngColorType::Rgba, BitDepth::Sixteen, 8)),
        ("rotated AVIF with alpha", avif.build()),
        ("WebP", webp),
        #[cfg(feature = "heic")]
        ("HEIC with a gain map", white_heic(13, 1, Vec::new(), true)),
    ];
    for (name, bytes) in files {
        let full = decode_memory_with_rendition(&bytes, limits(), Rendition::Sdr).expect(name);
        let preview = decode_preview(&bytes, limits()).expect(name);
        assert_same_preview(&preview, &full, name);
    }
}

const THUMBNAIL_CEILING_MIB: u64 = 512;

/// An 8-bit AVIF that declares `width` x `height`, but holds a 4x2 picture.
fn avif_declaring(item_type: [u8; 4], width: u32, height: u32) -> Vec<u8> {
    let mut avif = TestAvifBuilder::new(1);
    let extent = avif.add_prop(box_ispe(width, height));
    let config = avif.add_prop(box_av1c(0, 0));
    avif.add_item(
        1,
        item_type,
        AV1_ALPHA_4X2_HALF.to_vec(),
        vec![extent, config],
    );
    avif.build()
}

#[test]
fn a_50_megapixel_avif_fits_the_thumbnail_limit_only_as_a_preview() {
    let limits = DecodeLimits::from_memory_ceiling_mib(THUMBNAIL_CEILING_MIB);
    let too_large = |result: Result<(), DecodeError>| {
        assert!(
            matches!(result, Err(DecodeError::OutputMemoryLimit { .. })),
            "{result:?}"
        );
    };
    let avif = avif_declaring(*b"av01", 8_688, 5_792);
    too_large(decode_memory(&avif, limits).map(drop));
    decode_preview(&avif, limits).expect("the planes and the preview fit");

    // A grid's first tile may need as much as its canvas.
    let grid = avif_declaring(*b"grid", 8_688, 5_792);
    too_large(decode_preview(&grid, limits).map(drop));
    let oversized = avif_declaring(*b"av01", 12_000, 8_000);
    too_large(decode_preview(&oversized, limits).map(drop));
}

/// Without the canonical store in the check, only the named buffers keep these
/// headers from taking more than the limit.
#[test]
fn previews_charge_codec_buffers() {
    let limits = DecodeLimits::from_memory_ceiling_mib(THUMBNAIL_CEILING_MIB);
    let validate =
        |decoded, codec| PREVIEW.validate_memory(8_688, 5_792, 3, decoded, codec, limits);
    let half = crate::units::u64_from_usize(limits.memory_ceiling_bytes) / 2;
    validate(half, 0).expect("the conversion fits beside the pixels");
    validate(half, half).expect("the conversion starts after the codec is done");
    assert!(matches!(
        validate(half, half + 1),
        Err(DecodeError::OutputMemoryLimit { required, .. }) if required == 2 * half + 1
    ));

    // 16-bit samples are held twice while their byte order changes.
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut header = [8_688_u32, 5_792].map(u32::to_be_bytes).concat();
    header.extend([16, 2, 0, 0, 0]);
    write_png_chunk(&mut png, *b"IHDR", &header);
    write_png_chunk(&mut png, *b"IDAT", &[]);

    // Lossless with alpha: 14 bits each for the size, then the alpha flag.
    let bits = (8_688_u32 - 1) | ((5_792 - 1) << 14) | (1 << 28);
    let mut webp = b"RIFF\x12\0\0\0WEBPVP8L\x05\0\0\0\x2f".to_vec();
    webp.extend(bits.to_le_bytes());
    webp.push(0);
    for (name, bytes) in [("PNG", png), ("WebP", webp)] {
        let result = decode_preview(&bytes, limits);
        assert!(
            matches!(result, Err(DecodeError::OutputMemoryLimit { .. })),
            "{name}: {result:?}"
        );
    }
    #[cfg(feature = "heic")]
    {
        let preflight = |bytes_per_pixel, target| {
            super::heic::check_heic_preflight(
                8_688,
                5_792,
                8_688,
                5_792,
                bytes_per_pixel,
                3,
                limits,
                target,
            )
        };
        preflight(4, PREVIEW).expect("8-bit planes, held twice");
        assert!(preflight(8, PREVIEW).is_err());
    }
}

/// A thumbnail holds less than the whole image, whose check counts less of what
/// the codec needs. Files that open must not lose their thumbnail.
#[test]
fn previews_are_allowed_wherever_the_image_is() {
    let whole = DecodeTarget::Image {
        maximum_retained_bytes: None,
    };
    let pixels = 6_144 * 5_120_u64;
    let check = |target: DecodeTarget, codec_bytes: u64, mib: u64| {
        let limits = DecodeLimits::from_memory_ceiling_mib(mib);
        target
            .validate_memory(6_144, 5_120, 3, pixels * 6, codec_bytes, limits)
            .is_ok()
    };
    for mib in (128..=1_024).step_by(32) {
        for codec_bytes in [0, pixels * 6, pixels * 12, u64::MAX / 2] {
            assert!(
                check(PREVIEW, codec_bytes, mib) || !check(whole, codec_bytes, mib),
                "{codec_bytes} codec bytes in {mib} MiB"
            );
        }
    }
    // A tiled 10-bit 4:4:4 AVIF at the strip's limit, and one that needs more.
    assert!(check(PREVIEW, pixels * 12, THUMBNAIL_CEILING_MIB));
    assert!(!check(PREVIEW, pixels * 12, 400));
}

/// dav1d holds a picture twice while it applies film grain. Outside profile 0
/// that can take more than the estimated 6 bytes per pixel, and a file without a
/// valid `av1C` may be that.
#[test]
fn avif_previews_leave_room_for_film_grain() {
    let limits = DecodeLimits::from_memory_ceiling_mib(THUMBNAIL_CEILING_MIB);
    let is_too_large = |avif: TestAvifBuilder| {
        let result = decode_preview(&avif.build(), limits);
        matches!(result, Err(DecodeError::OutputMemoryLimit { .. }))
    };
    let still = |config: Vec<u8>, alpha_config: Option<Vec<u8>>| {
        // With alpha, the estimate is 8 bytes per pixel.
        let height = if alpha_config.is_some() { 4_096 } else { 5_792 };
        let mut avif = TestAvifBuilder::new(1);
        let extent = avif.add_prop(box_ispe(8_688, height));
        let config = avif.add_prop(config);
        let picture = AV1_ALPHA_4X2_HALF.to_vec();
        avif.add_item(1, *b"av01", picture, vec![extent, config]);
        if let Some(alpha_config) = alpha_config {
            let config = avif.add_prop(alpha_config);
            let auxiliary = avif.add_prop(box_auxc(super::isobmff::ALPHA_AUX_URN));
            let picture = AV1_ALPHA_4X2_HALF.to_vec();
            avif.add_item(2, *b"av01", picture, vec![extent, config, auxiliary]);
            avif.add_iref(*b"auxl", 2, vec![1]);
        }
        avif
    };
    let grid = |tile_config: Vec<u8>| {
        let mut avif = TestAvifBuilder::new(1);
        let extent = avif.add_prop(box_ispe(8_688, 4_800));
        let config = avif.add_prop(tile_config);
        // One row of two tiles.
        let mut descriptor = vec![0, 0, 0, 1];
        descriptor.extend([8_688_u16, 4_800].map(u16::to_be_bytes).concat());
        avif.add_item(1, *b"grid", descriptor, vec![extent]);
        for tile in [2, 3] {
            avif.add_item(tile, *b"av01", AV1_ALPHA_4X2_HALF.to_vec(), vec![config]);
        }
        avif.add_iref(*b"dimg", 1, vec![2, 3]);
        avif
    };

    let small = [
        ("8-bit 4:2:0", box_av1c(0, 0)),
        ("10-bit 4:2:0", box_av1c(0, AV1C_10_BIT)),
        ("10-bit gray", box_av1c(0, AV1C_10_BIT | AV1C_MONOCHROME)),
    ];
    let large = [
        ("10-bit 4:4:4", box_av1c(1, AV1C_10_BIT)),
        ("10-bit 4:2:2", box_av1c(2, AV1C_10_BIT)),
        ("12-bit", box_av1c(2, AV1C_12_BIT)),
        ("no av1C", mp4_box(*b"free", &[])),
        ("truncated av1C", mp4_box(*b"av1C", &[0x81])),
        ("unknown av1C version", mp4_box(*b"av1C", &[0x82, 0, 0, 0])),
    ];
    let cases = small
        .map(|case| (case, false))
        .into_iter()
        .chain(large.map(|case| (case, true)));
    for ((name, config), too_large) in cases {
        assert_eq!(
            is_too_large(still(config.clone(), None)),
            too_large,
            "{name}"
        );
        assert_eq!(is_too_large(grid(config.clone())), too_large, "{name} grid");
        let with_alpha = still(box_av1c(0, 0), Some(config));
        assert_eq!(is_too_large(with_alpha), too_large, "{name} alpha");
    }
    // Whole images already have room for it in their canonical storage.
    let whole = |avif: TestAvifBuilder| {
        let limits = DecodeLimits::from_memory_ceiling_mib(2_048);
        decode_memory(&avif.build(), limits).expect("whole image")
    };
    whole(still(box_av1c(1, AV1C_10_BIT), None));
    whole(still(mp4_box(*b"av1C", &[0x81]), None));
}

#[test]
fn avif_previews_do_not_trust_a_wrong_av1c() {
    let limits = DecodeLimits::from_memory_ceiling_mib(THUMBNAIL_CEILING_MIB);
    let fits = |picture: Vec<u8>| {
        let mut avif = TestAvifBuilder::new(1);
        let extent = avif.add_prop(box_ispe(8_688, 5_792));
        let config = avif.add_prop(box_av1c(0, 0));
        avif.add_item(1, *b"av01", picture, vec![extent, config]);
        !matches!(
            decode_preview(&avif.build(), limits),
            Err(DecodeError::OutputMemoryLimit { .. })
        )
    };
    let picture = AV1_ALPHA_4X2_HALF;
    assert!(fits(picture.to_vec()));
    // The sequence header is the second unit. Its first bits are the profile.
    assert_eq!(picture[2..4], [1 << 3 | 2, 5]);
    for profile in [1, 2] {
        let mut wrong = picture.to_vec();
        wrong[4] |= profile << 5;
        assert!(!fits(wrong.clone()), "profile {profile}");
        assert!(!fits([picture, &wrong].concat()), "a later header");
    }
    assert!(!fits(picture[..2].to_vec()), "no sequence header");
    assert!(!fits(picture[..5].to_vec()), "truncated");
}

/// Tiles and samples can overlap. A file of 20 MB could list its bytes as a
/// quarter of a million samples, and must not be read as often.
#[test]
fn grain_checks_do_not_read_overlapping_units_again() {
    const TILES: u16 = 8;
    let limits = DecodeLimits::from_memory_ceiling_mib(THUMBNAIL_CEILING_MIB);
    let mut avif = TestAvifBuilder::new(1);
    let extent = avif.add_prop(box_ispe(8_688, 4_800));
    let config = avif.add_prop(box_av1c(0, 0));
    // One row of tiles.
    let mut descriptor = vec![0, 0, 0, TILES.to_be_bytes()[1] - 1];
    descriptor.extend([8_688_u16, 4_800].map(u16::to_be_bytes).concat());
    avif.add_item(1, *b"grid", descriptor, vec![extent]);
    // Padding units outweigh the headers of the file.
    let mut picture = AV1_ALPHA_4X2_HALF.to_vec();
    picture.extend([0x7A, 0].repeat(4_096));
    for tile in 0..TILES {
        avif.add_item(2 + tile, *b"av01", picture.clone(), vec![config]);
    }
    avif.add_iref(*b"dimg", 1, (2..2 + TILES).collect());
    let mut file = avif.build();
    let is_too_large = |file: &[u8]| {
        let result = decode_preview(file, limits);
        matches!(result, Err(DecodeError::OutputMemoryLimit { .. }))
    };
    assert!(!is_too_large(&file));

    // Now every tile is made of all of them. An entry of 16 bytes ends with the
    // offset and the length, and the first one is the grid's.
    let table = file.windows(4).position(|kind| kind == b"iloc");
    let entries = table.expect("iloc") + 12;
    let first: [u8; 4] = file[entries + 16 + 8..][..4].try_into().expect("offset");
    let length = picture.len() * usize::from(TILES);
    let length = u32::try_from(length).expect("length").to_be_bytes();
    for tile in 1..=usize::from(TILES) {
        let extent = &mut file[entries + tile * 16 + 8..][..8];
        extent.copy_from_slice(&[first, length].concat());
    }
    assert!(is_too_large(&file));
}

/// A few kilobytes can hold one row of hundreds of megabytes, and `png` keeps
/// several of them.
#[test]
fn png_previews_charge_the_rows_of_the_codec() {
    let result = |width: u32, height: u32| {
        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut header = [width, height].map(u32::to_be_bytes).concat();
        header.extend([8, 6, 0, 0, 0]);
        write_png_chunk(&mut png, *b"IHDR", &header);
        write_png_chunk(&mut png, *b"eXIf", &build_exif_tiff(6, "")[..]);
        write_png_chunk(&mut png, *b"IDAT", &[]);
        decode_preview(&png, DecodeLimits::from_memory_ceiling_mib(160))
    };
    // One row of 64 MB, and an ordinary image of 36 MB.
    assert!(matches!(
        result(16_000_000, 1),
        Err(DecodeError::OutputMemoryLimit { required, .. }) if required >= 4 * 64_000_000
    ));
    assert!(matches!(result(3_000, 3_000), Err(DecodeError::Decoder(_))));
    // Six rows in a buffer that can grow to twice that, and a copy of one.
    assert!(matches!(
        result(16_000_000, 12),
        Err(DecodeError::OutputMemoryLimit { required, .. })
            if required >= (12 + 6 * 2 + 1) * 64_000_000
    ));

    // One bit per pixel in the file, and four bytes in the decoded row.
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut header = [32_000_000_u32, 1].map(u32::to_be_bytes).concat();
    header.extend([1, 3, 0, 0, 1]);
    write_png_chunk(&mut png, *b"IHDR", &header);
    write_png_chunk(&mut png, *b"PLTE", &[1, 2, 3]);
    write_png_chunk(&mut png, *b"tRNS", &[128]);
    write_png_chunk(&mut png, *b"eXIf", &build_exif_tiff(6, "")[..]);
    write_png_chunk(&mut png, *b"IDAT", &[]);
    let result = decode_preview(&png, DecodeLimits::from_memory_ceiling_mib(160));
    assert!(
        matches!(
            result,
            Err(DecodeError::OutputMemoryLimit { required, .. }) if required >= 2 * 128_000_000
        ),
        "{result:?}"
    );
}

#[cfg(feature = "heic")]
#[test]
fn heic_codec_threads_do_not_multiply_with_tiles() {
    let threads_with = |color: [u8; 4], alpha: Option<[u8; 4]>, alpha_urn: &str| {
        let mut heic = TestAvifBuilder::new(1);
        let extent = heic.add_prop(box_ispe(4, 2));
        heic.add_item(1, color, vec![0], vec![extent]);
        if let Some(alpha) = alpha {
            let auxiliary = heic.add_prop(box_auxc(alpha_urn));
            heic.add_item(2, alpha, vec![0], vec![extent, auxiliary]);
            heic.add_iref(*b"auxl", 2, vec![1]);
        }
        let file = heic.build();
        let container = super::isobmff::AvifContainer::parse(&file, limits()).expect("container");
        super::heic::codec_threads(Some(&container), 1, alpha.is_some())
    };
    let threads = |color, alpha| threads_with(color, alpha, super::isobmff::ALPHA_AUX_URN);
    let most = threads(*b"hvc1", None);
    assert_eq!(threads(*b"hvc1", Some(*b"hvc1")), most);
    let default = super::heic::codec_threads(None, 1, false);
    assert_eq!(threads(*b"hvc1", Some(*b"grid")), default);
    let hevc_alpha = "urn:mpeg:hevc:2015:auxid:1";
    assert_eq!(threads_with(*b"hvc1", Some(*b"hvc1"), hevc_alpha), most);
    assert_eq!(threads_with(*b"hvc1", Some(*b"grid"), hevc_alpha), default);
    // Alpha that only `libheif` recognizes could be anything.
    assert_eq!(threads_with(*b"hvc1", Some(*b"hvc1"), "urn:other"), default);
    assert_eq!(threads(*b"grid", None), default);
    assert_ne!(most, default);
}

const JPEG_BLOCKS: (u16, u16) = (40, 24);
/// Shrinks [`JPEG_BLOCKS`] to 15x9 pixels, or 5x9 when turned.
const JPEG_PREVIEW: DecodeTarget = DecodeTarget::Preview { bounds: (16, 9) };

/// Neighboring blocks differ in every component.
fn jpeg_block_colors<const COMPONENTS: usize>(seed: usize) -> Vec<[u8; COMPONENTS]> {
    let count = usize::from(JPEG_BLOCKS.0) * usize::from(JPEG_BLOCKS.1);
    (0..count)
        .map(|block| {
            std::array::from_fn(|component| {
                u8::try_from((block * 37 + component * 91 + seed) % 256).expect("byte")
            })
        })
        .collect()
}

fn exif_orientation_app1(orientation: u16) -> (u8, Vec<u8>) {
    let mut payload = b"Exif\0\0".to_vec();
    payload.extend(build_exif_tiff(orientation, "Test"));
    (0xE1, payload)
}

fn colored_jpeg(app_segments: &[(u8, Vec<u8>)]) -> Vec<u8> {
    let colors = jpeg_block_colors::<3>(0);
    encode_solid_blocks_jpeg(JPEG_BLOCKS.0, JPEG_BLOCKS.1, &colors, app_segments)
}

/// Declares another size, whose blocks may then be cut off or missing.
fn set_jpeg_size(jpeg: &mut [u8], width: u16, height: u16) {
    let frame = jpeg
        .windows(2)
        .position(|marker| marker == [0xFF, 0xC0])
        .expect("SOF0");
    jpeg[frame + 5..frame + 7].copy_from_slice(&height.to_be_bytes());
    jpeg[frame + 7..frame + 9].copy_from_slice(&width.to_be_bytes());
}

/// Every pixel of `preview` must be the one in the middle of the `scale` pixels
/// it stands for, which all lie in one solid block.
fn assert_scaled_preview(jpeg: &[u8], scale: u32, name: &str) {
    let full = decode_memory_with_rendition(jpeg, limits(), Rendition::Sdr).expect(name);
    let preview = decode_preview_target(jpeg, limits(), JPEG_PREVIEW).expect(name);
    assert_eq!(
        (preview.width, preview.height),
        (full.width.div_ceil(scale), full.height.div_ceil(scale)),
        "{name}"
    );
    assert_eq!(preview.source_peak, full.source_peak, "{name}");
    for (index, pixel) in (0..).zip(&preview.pixels) {
        let (x, y) = (index % preview.width, index / preview.width);
        let expected = coarse_pixel(
            &full,
            (x * scale + scale / 2).min(full.width - 1),
            (y * scale + scale / 2).min(full.height - 1),
        );
        for (actual, expected) in pixel.iter().zip(expected) {
            assert_near(*actual, expected, 0.02, &format!("{name} at {x}, {y}"));
        }
    }
}

#[test]
fn jpeg_previews_are_decoded_at_a_reduced_size() {
    for orientation in 1..=8 {
        let jpeg = colored_jpeg(&[exif_orientation_app1(orientation)]);
        // The bounds are wide, so a turned image has a smaller thumbnail.
        let scale = if orientation < 5 { 4 } else { 8 };
        assert_scaled_preview(&jpeg, scale, &format!("orientation {orientation}"));
    }
    let mut icc = b"ICC_PROFILE\0\x01\x01".to_vec();
    icc.extend(ColorProfile::new_display_p3().encode().expect("P3 ICC"));
    assert_scaled_preview(&colored_jpeg(&[(0xE2, icc)]), 4, "ICC");
    let iso_meta = encode_iso21496_v0(
        true,
        (0, 1),
        (2, 1),
        &[TestIsoChannel {
            gain_min: (0, 1),
            gain_max: (2, 1),
            gamma: (1, 1),
            base_offset: (0, 1),
            alt_offset: (0, 1),
        }],
    );
    let ultra_hdr = build_ultrahdr_iso_jpeg(
        JPEG_BLOCKS.0,
        JPEG_BLOCKS.1,
        &jpeg_block_colors(0),
        &jpeg_block_colors(5),
        &iso_meta,
        &[],
    );
    assert_scaled_preview(&ultra_hdr, 4, "SDR base of a gain map file");
    for (width, height) in [(319, 191), (314, 185)] {
        let mut jpeg = colored_jpeg(&[]);
        set_jpeg_size(&mut jpeg, width, height);
        assert_scaled_preview(&jpeg, 4, "cut blocks");
    }
}

#[test]
fn jpeg_previews_with_too_few_pixels_keep_the_full_size() {
    for (width, height) in [(1, 1), (1, 192), (320, 1), (7, 9), (17, 9), (320, 3)] {
        let mut jpeg = colored_jpeg(&[]);
        set_jpeg_size(&mut jpeg, width, height);
        let name = format!("{width}x{height}");
        let full = decode_memory(&jpeg, limits()).expect(&name);
        let preview = decode_preview_target(&jpeg, limits(), JPEG_PREVIEW).expect(&name);
        assert_same_preview(&preview, &full, &name);
    }
}

/// A reduced size is rounded up, which can shift the aspect ratio enough to
/// round the thumbnail's size differently.
#[test]
fn reduced_jpeg_previews_keep_the_thumbnail_size() {
    let whole = DecodeTarget::Image {
        maximum_retained_bytes: None,
    };
    let sizes = [313, 314, 317, 319]
        .into_iter()
        .flat_map(|width| [185, 187, 190, 192].map(|height| (width, height)));
    let mut reduced = 0;
    for orientation in 1..=8 {
        let mut jpeg = colored_jpeg(&[exif_orientation_app1(orientation)]);
        for (width, height) in sizes.clone() {
            set_jpeg_size(&mut jpeg, width, height);
            for bounds in [(20, 14), (9, 13)] {
                let size = |target| {
                    let raw = super::jpeg::decode(&jpeg, limits(), target).expect("JPEG");
                    raw.orientation.oriented_dimensions(raw.width, raw.height)
                };
                let (full, preview) = (size(whole), size(DecodeTarget::Preview { bounds }));
                assert_eq!(
                    fit_dimensions(preview.0, preview.1, bounds),
                    fit_dimensions(full.0, full.1, bounds),
                    "{width}x{height}, orientation {orientation}, bounds {bounds:?}"
                );
                reduced += u32::from(preview != full);
            }
        }
    }
    assert!(reduced > 200, "only {reduced} previews were reduced");
}

#[test]
fn damaged_jpeg_previews_fail_only_where_the_image_does() {
    let jpeg = colored_jpeg(&[exif_orientation_app1(6)]);
    for length in (3..jpeg.len()).step_by(97) {
        let full = decode_memory(&jpeg[..length], limits());
        let preview = decode_preview_target(&jpeg[..length], limits(), JPEG_PREVIEW);
        assert_eq!(preview.is_ok(), full.is_ok(), "{length} bytes");
    }
    // The coefficients of a progressive file take full-size memory, so the
    // reduced size does not admit larger files.
    let mut jpeg = colored_jpeg(&[]);
    set_jpeg_size(&mut jpeg, 12_000, 8_000);
    let limits = DecodeLimits::from_memory_ceiling_mib(THUMBNAIL_CEILING_MIB);
    let result = decode_preview_target(&jpeg, limits, JPEG_PREVIEW);
    assert!(matches!(result, Err(DecodeError::OutputMemoryLimit { .. })));
}

#[test]
fn cmyk_jpeg_previews_invert_the_same_channels() {
    use super::pipeline::PixelData;

    // Only the header is read before the color conversion.
    let mut profile = ColorProfile::new_display_p3().encode().expect("ICC");
    profile[16..20].copy_from_slice(b"CMYK");
    let mut icc = b"ICC_PROFILE\0\x01\x01".to_vec();
    icc.extend(profile);
    let colors = jpeg_block_colors::<4>(0);
    let cmyk = encode_solid_blocks_jpeg(JPEG_BLOCKS.0, JPEG_BLOCKS.1, &colors, &[(0xE2, icc)]);
    let mut ycck = cmyk.clone();
    let adobe_transform = ycck
        .windows(5)
        .position(|bytes| bytes == b"Adobe")
        .expect("APP14")
        + 11;
    ycck[adobe_transform] = 2;
    for (name, jpeg) in [("CMYK", cmyk), ("YCCK", ycck)] {
        let decode = |target| {
            let raw = super::jpeg::decode(&jpeg, limits(), target).expect(name);
            assert!(raw.is_cmyk, "{name}");
            let PixelData::U8 { samples, .. } = raw.pixels else {
                panic!("{name} has 8-bit samples");
            };
            (raw.width as usize, samples)
        };
        let whole = DecodeTarget::Image {
            maximum_retained_bytes: None,
        };
        let (full_width, full) = decode(whole);
        let (width, reduced) = decode(JPEG_PREVIEW);
        assert_eq!((full_width, width), (320, 80), "{name}");
        for (index, pixel) in reduced.as_chunks::<4>().0.iter().enumerate() {
            let (x, y) = (index % width * 4 + 2, index / width * 4 + 2);
            let expected = &full.as_chunks::<4>().0[y * full_width + x];
            assert!(
                pixel.iter().zip(expected).all(|(a, b)| a.abs_diff(*b) <= 1),
                "{name} at {x}, {y}: {pixel:?} instead of {expected:?}"
            );
        }
    }
}

#[test]
fn svg_previews_are_drawn_at_a_reduced_size() {
    let svg = |width: u32, height: u32, content: &str| {
        format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">{content}</svg>"#
        )
    };
    let sizes = |svg: &str| {
        let full = decode_memory(svg.as_bytes(), limits()).expect("SVG");
        let preview = decode_preview(svg.as_bytes(), limits()).expect("SVG preview");
        (
            full.store.coarse_dimensions(),
            (preview.width, preview.height),
        )
    };
    // The bounds are 80x56. Small icons are enlarged, and extreme shapes keep
    // the few pixels they have.
    let square = r##"<rect width="50%" height="100%" fill="#c42"/>"##;
    assert_eq!(sizes(&svg(24, 16, square)), ((1024, 683), (320, 212)));
    assert_eq!(sizes(&svg(1200, 600, square)), ((1200, 600), (320, 160)));
    assert_eq!(sizes(&svg(1, 1, square)), ((1024, 1024), (224, 224)));
    assert_eq!(sizes(&svg(2000, 1, square)), ((2000, 1), (320, 1)));

    let icon = svg(24, 16, square);
    let full = decode_memory(icon.as_bytes(), limits()).expect("SVG");
    let preview = decode_preview(icon.as_bytes(), limits()).expect("SVG preview");
    for (x, full_x) in [(80, 256), (240, 768)] {
        let pixel = preview.pixels[100 * 320 + x];
        assert_eq!(pixel, coarse_pixel(&full, full_x, 320));
    }

    // Tiles of one pixel would round to nothing at the smaller size, where
    // resvg leaves them out.
    let pattern = r#"<defs><pattern id="p" width="1" height="1" patternUnits="userSpaceOnUse"><rect width="1" height="1"/></pattern></defs><rect width="100%" height="100%" fill="url(#p)"/>"#;
    let pattern = svg(1200, 800, pattern);
    let full = decode_memory(pattern.as_bytes(), limits()).expect("SVG");
    assert!(full.store.coarse_pixels()[3] > 0.0);
    let preview = decode_preview(pattern.as_bytes(), limits()).expect("SVG preview");
    assert_same_preview(&preview, &full, "pattern with tiny tiles");

    // Without antialiasing, a stripe under half a pixel wide is not drawn at all.
    let stripes = |rendering: &str| {
        let content = format!(
            r##"<defs><pattern id="p" width="8" height="8" patternUnits="userSpaceOnUse"><rect width="1" height="8" fill="#f00" {rendering}/></pattern></defs><rect width="100%" height="100%" fill="url(#p)"/>"##
        );
        svg(1024, 1024, &content)
    };
    for rendering in ["crispEdges", "optimizeSpeed"] {
        let svg = stripes(&format!(r#"shape-rendering="{rendering}""#));
        let full = decode_memory(svg.as_bytes(), limits()).expect("SVG");
        let preview = decode_preview(svg.as_bytes(), limits()).expect("SVG preview");
        assert!(preview.pixels.iter().any(|pixel| pixel[3] > 0.0));
        assert_same_preview(&preview, &full, rendering);
    }
    assert_eq!(sizes(&stripes("")), ((1024, 1024), (224, 224)));
}

#[test]
fn svg_previews_keep_the_effect_budget() {
    // Every group needs its own layer while the inner ones are drawn.
    let nested = |depth: usize| {
        format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="4000" height="4000">{}<rect width="4000" height="4000"/>{}</svg>"#,
            r#"<g opacity="0.9">"#.repeat(depth),
            "</g>".repeat(depth)
        )
    };
    let limits = DecodeLimits::from_memory_ceiling_mib(8);
    decode_preview(nested(20).as_bytes(), limits).expect("20 layers of 224x224");
    let result = decode_preview(nested(50).as_bytes(), limits);
    assert!(
        matches!(result, Err(DecodeError::DecoderMemoryLimit { .. })),
        "{result:?}"
    );
    for damaged in [&nested(1)[..90], "<svg", "<svg width='0' height='0'/>"] {
        assert!(
            decode_raw(
                ImageFormat::Svg,
                damaged.as_bytes().into(),
                limits,
                PREVIEW,
                |raw| finalize_preview(raw, limits)
            )
            .is_err()
        );
    }
}

/// An RGB profile whose `cicp` tag is `[primaries, transfer, matrix, full_range]`.
/// As in the profiles that Chromium writes for HDR, a LUT describes something
/// else. Here it gives the same gray for every color.
pub(super) fn cicp_icc([primaries, transfer, matrix, full_range]: [u8; 4]) -> Vec<u8> {
    use moxcms::{CicpProfile, DataColorSpace, LutDataType, LutStore, LutType, LutWarehouse};

    let mut profile = ColorProfile::new_srgb();
    // Without colorants and curves, only the LUT is left for a CMS.
    for colorant in [
        &mut profile.red_colorant,
        &mut profile.green_colorant,
        &mut profile.blue_colorant,
    ] {
        *colorant = moxcms::Xyzd::default();
    }
    (profile.red_trc, profile.green_trc, profile.blue_trc) = (None, None, None);
    profile.cicp = Some(CicpProfile {
        color_primaries: primaries.try_into().expect("primaries"),
        transfer_characteristics: transfer.try_into().expect("transfer"),
        matrix_coefficients: matrix.try_into().expect("matrix"),
        full_range: full_range == 1,
    });
    let ramps = [0, u16::MAX].repeat(3);
    profile.pcs = DataColorSpace::Lab;
    profile.lut_a_to_b_perceptual = Some(LutWarehouse::Lut(LutDataType {
        num_input_channels: 3,
        num_output_channels: 3,
        num_clut_grid_points: 2,
        matrix: moxcms::Matrix3d::IDENTITY,
        num_input_table_entries: 2,
        num_output_table_entries: 2,
        input_table: LutStore::Store16(ramps.clone()),
        clut_table: LutStore::Store16(vec![0x8000; 2 * 2 * 2 * 3]),
        output_table: LutStore::Store16(ramps),
        lut_type: LutType::Lut16,
    }));
    profile.encode().expect("encode ICC")
}

pub(super) fn iccp_chunk(icc: &[u8]) -> ([u8; 4], Vec<u8>) {
    (*b"iCCP", [b"icc\0\0", &zlib_stored(icc)[..]].concat())
}

fn assert_same_image(actual: &DecodedImage, expected: &DecodedImage, name: &str) {
    let canonical = |image: &DecodedImage| {
        let (width, height) = image.store.dimensions();
        let mut row = vec![0.0; width as usize * 4];
        let mut bits = Vec::new();
        for y in 0..height {
            image
                .store
                .read_canonical_row_range_rgba_f32(y, 0, &mut row)
                .expect("row");
            bits.extend(row.iter().map(|value| value.to_bits()));
        }
        bits
    };
    let coarse = |image: &DecodedImage| -> Vec<u32> {
        let pixels = image.store.coarse_pixels().iter();
        pixels.map(|value| value.to_bits()).collect()
    };
    assert_eq!(
        actual.store.dimensions(),
        expected.store.dimensions(),
        "{name}"
    );
    assert!(canonical(actual) == canonical(expected), "{name} pixels");
    assert!(coarse(actual) == coarse(expected), "{name} preview");
    assert_eq!(
        actual.source_dynamic_range, expected.source_dynamic_range,
        "{name}"
    );
    assert_eq!(actual.hdr_source, expected.hdr_source, "{name}");
    assert_eq!(actual.source_peak, expected.source_peak, "{name}");
    assert_eq!(actual.intensity_target, expected.intensity_target, "{name}");
    assert_eq!(actual.histogram, expected.histogram, "{name}");
    assert_eq!(actual.gain_map, expected.gain_map, "{name}");
    // The sidebar names the encoding and the range from these.
    assert_eq!(actual.metadata, expected.metadata, "{name}");
}

#[test]
fn hdr_icc_pngs_match_their_cicp_twins() {
    let samples: Vec<u8> = (0_u32..32 * 24 * 8)
        .map(|index| index.wrapping_mul(0x9E37_79B1).to_be_bytes()[0])
        .collect();
    let nits = |value: u32| (value * 10_000).to_be_bytes();
    let clli = (*b"cLLI", [nits(600), nits(200)].concat());
    let mdcv = (
        *b"mDCV",
        [&[0; 16][..], &nits(1_500), &[0, 0, 0, 50]].concat(),
    );
    let dir = TestTempDir::new("candela-hdr-icc");
    let path = dir.path().join("image.png");
    for cicp in [
        [9, 16, 0, 1],
        [9, 16, 0, 0],
        [12, 16, 0, 1],
        [1, 16, 0, 1],
        [9, 18, 0, 1],
        [9, 18, 0, 0],
        [12, 18, 0, 1],
    ] {
        let (range, label) = if cicp[1] == 16 {
            (SourceDynamicRange::Pq, "PQ")
        } else {
            (SourceDynamicRange::Hlg, "HLG")
        };
        let pq = cicp[1] == 16;
        for (light, target) in [
            (vec![], None),
            (vec![clli.clone()], pq.then_some(600.0)),
            (vec![clli.clone(), mdcv.clone()], Some(1_500.0)),
        ] {
            for (color_type, depth, bytes) in [
                (PngColorType::Rgb, BitDepth::Sixteen, 6),
                (PngColorType::Rgba, BitDepth::Sixteen, 8),
                (PngColorType::Rgb, BitDepth::Eight, 3),
                (PngColorType::Grayscale, BitDepth::Eight, 1),
            ] {
                let name = format!("{cicp:?} {color_type:?} {depth:?} {target:?}");
                let png = |color| {
                    let chunks = [&[color], &light[..]].concat();
                    let samples = &samples[..32 * 24 * bytes];
                    encode_png(32, 24, color_type, depth, samples, &chunks)
                };
                let tagged = png(iccp_chunk(&cicp_icc(cicp)));
                let actual = decode_memory(&tagged, limits()).expect(&name);
                let twin = decode_memory(&png((*b"cICP", cicp.to_vec())), limits()).expect(&name);
                assert_same_image(&actual, &twin, &name);
                assert_eq!(actual.source_dynamic_range, range, "{name}");
                assert!(actual.hdr_source, "{name}");
                let nits = actual
                    .intensity_target
                    .map(crate::color::SourceIntensityTarget::nits);
                assert_eq!(nits, target, "{name}");
                assert!(
                    matches!(
                        &actual.metadata.color_encoding,
                        SourceColorEncoding::Enumerated { transfer_function, .. }
                            if transfer_function == label
                    ),
                    "{name}"
                );

                std::fs::write(&path, &tagged).expect("write PNG");
                let preview = decode_file_preview(&path, limits(), (80, 56)).expect(&name);
                assert_same_preview(&preview, &actual, &name);
            }
        }
    }

    // A valid cICP chunk goes first, and an SDR `cicp` tag leaves the profile to the CMS.
    let decode = |chunks: &[_]| {
        let samples = &samples[..32 * 24 * 3];
        let png = encode_png(32, 24, PngColorType::Rgb, BitDepth::Eight, samples, chunks);
        decode_memory(&png, limits()).expect("PNG")
    };
    let both = decode(&[
        (*b"cICP", vec![1, 13, 0, 1]),
        iccp_chunk(&cicp_icc([9, 16, 0, 1])),
    ]);
    assert_eq!(both.source_dynamic_range, SourceDynamicRange::Sdr);
    let sdr = decode(&[iccp_chunk(&cicp_icc([9, 13, 0, 1])), clli]);
    assert_eq!(sdr.source_dynamic_range, SourceDynamicRange::Sdr);
    assert_eq!(sdr.intensity_target, None);
    assert!(matches!(
        sdr.metadata.color_encoding,
        SourceColorEncoding::Icc { .. }
    ));
    assert_eq!(coarse_pixel(&sdr, 0, 0), coarse_pixel(&sdr, 1, 0), "LUT");
}

#[test]
#[expect(clippy::too_many_lines)] // One table of broken profiles.
fn unusable_hdr_icc_profiles_are_errors() {
    use super::pipeline::ColorSpec;

    let with_header = |offset: usize, value: &[u8; 4]| {
        let mut icc = cicp_icc([9, 16, 0, 1]);
        icc[offset..offset + 4].copy_from_slice(value);
        icc
    };
    // Changes the entry of the tag in the table, or the tag itself.
    let entry = |icc: &[u8], tag: &[u8; 4]| {
        let entries = icc[132..].as_chunks::<12>().0;
        132 + 12
            * entries
                .iter()
                .take_while(|entry| !entry.starts_with(tag))
                .count()
    };
    let with_entry = |transfer, field: usize, value: u32| {
        let mut icc = cicp_icc([9, transfer, 0, 1]);
        let at = entry(&icc, b"cicp") + field;
        icc[at..at + 4].copy_from_slice(&value.to_be_bytes());
        icc
    };
    let with_tag = |transfer, field: usize, value: u8| {
        let mut icc = cicp_icc([9, transfer, 0, 1]);
        let at = entry(&icc, b"cicp") + 4;
        let offset = u32::from_be_bytes(icc[at..at + 4].try_into().expect("offset"));
        icc[offset as usize + field] = value;
        icc
    };
    let with_two_tags = |transfer| {
        let mut icc = cicp_icc([9, transfer, 0, 1]);
        let at = entry(&icc, b"wtpt");
        icc[at..at + 4].copy_from_slice(b"cicp");
        icc
    };
    let with_size = |mut icc: Vec<u8>, size: usize| {
        let size = u32::try_from(size).expect("size");
        icc[..4].copy_from_slice(&size.to_be_bytes());
        icc
    };
    // The end of the tag table, and of the `cicp` tag.
    let extents = |icc: &[u8]| {
        let u32_at = |at: usize| u32::from_be_bytes(icc[at..at + 4].try_into().expect("u32"));
        let offset = u32_at(entry(icc, b"cicp") + 4) as usize;
        (132 + 12 * u32_at(128) as usize, offset + 12)
    };
    // A valid tag in the reserved bytes of the header, where none may be.
    let in_header = |transfer| {
        let mut icc = with_entry(transfer, 4, 100);
        icc[100..112].copy_from_slice(&[b'c', b'i', b'c', b'p', 0, 0, 0, 0, 9, transfer, 0, 1]);
        icc
    };
    let mut broken = Vec::new();
    // Nothing tells whether a broken tag is an SDR one.
    for transfer in [13, 16, 18] {
        broken.extend([
            (with_two_tags(transfer), "several cicp tags"),
            (with_entry(transfer, 8, 11), "malformed cicp tag"),
            (with_entry(transfer, 8, 0), "malformed cicp tag"),
            (with_entry(transfer, 8, u32::MAX), "malformed cicp tag"),
            (with_entry(transfer, 4, u32::MAX), "malformed cicp tag"),
            (with_tag(transfer, 0, b'x'), "malformed cicp tag"),
            (in_header(transfer), "malformed cicp tag"),
        ]);
        let icc = cicp_icc([9, transfer, 0, 1]);
        let (table_end, tag_end) = extents(&icc);
        broken.extend([
            (with_entry(transfer, 4, 128), "malformed cicp tag"),
            (
                with_entry(transfer, 4, u32::try_from(table_end - 1).expect("offset")),
                "malformed cicp tag",
            ),
            // The tag, or the table, is there but outside of the declared size.
            (with_size(icc.clone(), tag_end - 1), "malformed cicp tag"),
            (with_size(icc.clone(), table_end - 1), "wrong size"),
            (with_size(icc.clone(), 131), "wrong size"),
            (with_size(icc.clone(), 0), "wrong size"),
            (with_size(icc.clone(), icc.len() + 1), "wrong size"),
        ]);
        // What follows the declared size does not matter.
        let mut padded = with_size(icc, tag_end);
        padded.extend([0; 7]);
        assert!(ColorSpec::from_icc(padded, false).is_ok());
    }
    for (icc, message) in broken.into_iter().chain([
        (cicp_icc([9, 16, 9, 1]), "matrix coefficients 9"),
        (cicp_icc([9, 18, 1, 1]), "matrix coefficients 1"),
        (cicp_icc([3, 16, 0, 1]), "color primaries"),
        (cicp_icc([10, 18, 0, 1]), "XYZ primaries"),
        (cicp_icc([2, 16, 0, 1]), "does not specify"),
        (with_header(16, b"YCbr"), "only RGB"),
        (with_header(16, b"CMYK"), "only RGB"),
        (with_header(16, b"GRAY"), "only RGB"),
        (with_header(12, b"prtr"), "only input and display"),
        (with_header(12, b"spac"), "only input and display"),
        (with_tag(16, 11, 2), "invalid range flag 2"),
        (with_tag(18, 11, 255), "invalid range flag 255"),
    ]) {
        let chunks = [iccp_chunk(&icc)];
        let png = encode_png(
            1,
            1,
            PngColorType::Rgb,
            BitDepth::Eight,
            &[9, 9, 9],
            &chunks,
        );
        for error in [
            decode_memory(&png, limits()).expect_err(message),
            decode_preview(&png, limits()).expect_err(message),
        ] {
            assert!(
                matches!(&error, DecodeError::UnsupportedColorProfile(text) if text.contains(message)),
                "{message}: {error}"
            );
        }
    }

    // SDR profiles stay as they are, whatever else is unusual about them.
    let srgb = || {
        let mut profile = ColorProfile::new_srgb();
        profile.cicp = None;
        profile.encode().expect("sRGB ICC")
    };
    let mut printer = cicp_icc([9, 13, 0, 1]);
    printer[12..16].copy_from_slice(b"prtr");
    for icc in [
        cicp_icc([9, 13, 0, 1]),
        cicp_icc([2, 2, 9, 0]),
        with_tag(13, 11, 2),
        printer,
        ColorProfile::new_srgb().encode().expect("sRGB ICC"),
        srgb(),
        with_size(srgb(), 0),
        with_size(srgb(), srgb().len() + 1),
        b"no profile".to_vec(),
        Vec::new(),
    ] {
        let resolved = ColorSpec::from_icc(icc.clone(), false).expect("SDR profile");
        assert!(matches!(resolved, (ColorSpec::Icc(bytes), None) if bytes == icc));
    }
}

#[test]
fn hdr_icc_profiles_need_an_rgb_image_without_associated_alpha() {
    use super::pipeline::{
        AlphaMode, ColorSpec, FrameColorConverter, Orientation, PixelData, RawImage, finalize,
    };

    for transfer in [16, 18] {
        let icc = || ColorSpec::Icc(cicp_icc([9, transfer, 0, 1]));
        let raw = |alpha, is_cmyk| RawImage {
            svg: None,
            width: 1,
            height: 1,
            pixels: PixelData::U8 {
                samples: vec![100; 4],
                channels: 4,
            },
            alpha,
            is_cmyk,
            orientation: Orientation::Identity,
            color: icc(),
            intensity_target: None,
            linear_unit: None,
            exif: None,
            xmp: None,
            sanitize_non_finite: false,
            clamp_to_nominal_range: true,
            gain_map: None,
        };
        let decode = |raw| finalize(raw, limits(), None, &|| Rendition::Hdr);
        decode(raw(AlphaMode::Straight, false)).expect("straight alpha");
        assert!(matches!(
            decode(raw(AlphaMode::Associated, false)),
            Err(DecodeError::UnsupportedAssociatedAlphaEncoding)
        ));
        assert!(matches!(
            decode(raw(AlphaMode::Opaque, true)),
            Err(DecodeError::UnsupportedColorProfile(_))
        ));
        let frames = |alpha| {
            FrameColorConverter::new(icc(), alpha, Orientation::Identity, None, None, 3, true)
        };
        assert!(frames(AlphaMode::Straight).is_ok());
        assert!(matches!(
            frames(AlphaMode::Associated),
            Err(DecodeError::UnsupportedAssociatedAlphaEncoding)
        ));
    }
}

#[test]
fn gain_maps_apply_to_hdr_icc_bases() {
    use super::gain_map::{
        AlternateColor, GainMapCandidate, GainMapEquation, GainMapMetadata, GainMapPixels,
        IsoChannel,
    };
    use super::pipeline::{
        AlphaMode, ColorSpec, Orientation, PixelData, Primaries, RawImage, finalize,
    };

    let p3 = ColorProfile::new_display_p3().encode().expect("P3 ICC");
    for transfer in [16, 18] {
        for (use_base_color_space, alternate_color) in [
            (true, None),
            (false, Some(AlternateColor::Primaries(Primaries::BT709))),
            (false, Some(AlternateColor::Icc(p3.clone()))),
        ] {
            let decode = |color, rendition| {
                let raw = RawImage {
                    svg: None,
                    width: 2,
                    height: 1,
                    pixels: PixelData::U8 {
                        samples: vec![200, 150, 100, 90, 160, 210],
                        channels: 3,
                    },
                    alpha: AlphaMode::Opaque,
                    is_cmyk: false,
                    orientation: Orientation::Identity,
                    color,
                    intensity_target: None,
                    linear_unit: None,
                    exif: None,
                    xmp: None,
                    sanitize_non_finite: false,
                    clamp_to_nominal_range: true,
                    gain_map: Some(GainMapCandidate::Deferred {
                        metadata: GainMapMetadata {
                            use_base_color_space,
                            equation: GainMapEquation::Iso21496 {
                                channels: [IsoChannel::validated(0.0, 2.0, 1.0, 0.0, 0.0)
                                    .expect("channel");
                                    3],
                                base_headroom: 2.0,
                                alternate_headroom: 0.0,
                            },
                            alternate_color: alternate_color.clone(),
                        },
                        decode: Box::new(|_, _| GainMapPixels::from_u8(2, 1, 1, &[80, 255])),
                    }),
                };
                finalize(raw, limits(), None, &|| rendition).expect("gain map")
            };
            let icc = || ColorSpec::Icc(cicp_icc([12, transfer, 0, 1]));
            let cicp = || ColorSpec::from_cicp(12, transfer, 0, true).expect("CICP");
            let name = format!("{transfer} {alternate_color:?}");
            let base = decode(icc(), Rendition::Hdr);
            assert!(base.hdr_source, "{name}");
            assert_same_image(&base, &decode(cicp(), Rendition::Hdr), &name);
            let sdr = decode(icc(), Rendition::Sdr);
            assert!(
                matches!(sdr.gain_map, Some(GainMapStatus::Applied { base, .. }) if base == Rendition::Hdr),
                "{name}: {:?}",
                sdr.gain_map
            );
            assert_same_image(&sdr, &decode(cicp(), Rendition::Sdr), &name);
        }
    }
}

/// The range flag of the profile does not matter, because the YUV conversion
/// already expanded the range of the coded picture.
#[test]
fn hdr_icc_avifs_match_their_nclx_twins() {
    let clli = mp4_box(*b"clli", &[4, 176, 0, 80]);
    for (transfer, picture, full_range, target) in [
        (16, AV1_PQ_10BIT_LIM, false, Some(1_200.0)),
        (16, AV1_PQ_10BIT_FULL, true, Some(1_200.0)),
        (18, AV1_HLG_10BIT_FULL, true, None),
    ] {
        let decode = |icc: Option<Vec<u8>>| {
            let mut b = TestAvifBuilder::new(1);
            let mut props = vec![
                b.add_prop(box_ispe(4, 4)),
                b.add_prop(box_colr_nclx(9, u16::from(transfer), 9, full_range)),
                b.add_prop(clli.clone()),
            ];
            if let Some(icc) = icc {
                props.push(b.add_prop(mp4_box(*b"colr", &[b"prof", &icc[..]].concat())));
            }
            b.add_item(1, *b"av01", picture.to_vec(), props);
            decode_memory(&b.build(), limits()).expect("AVIF")
        };
        let twin = decode(None);
        assert_eq!(
            twin.intensity_target
                .map(crate::color::SourceIntensityTarget::nits),
            target
        );
        for flag in [0, 1] {
            let tagged = decode(Some(cicp_icc([9, transfer, 0, flag])));
            assert_same_image(&tagged, &twin, &format!("{transfer} {flag}"));
        }
    }
}

#[cfg(feature = "heic")]
#[test]
fn hdr_icc_heics_match_their_nclx_twins() {
    let clli = mp4_box(*b"clli", &[4, 176, 0, 80]);
    for transfer in [16, 18] {
        let twin = decode_memory(
            &white_heic(u16::from(transfer), 9, vec![clli.clone()], false),
            limits(),
        )
        .expect("nclx HEIC");
        let icc = cicp_icc([9, transfer, 0, 0]);
        let icc = mp4_box(*b"colr", &[b"prof", &icc[..]].concat());
        let file = white_heic(u16::from(transfer), 9, vec![clli.clone(), icc], false);
        let tagged = decode_memory(&file, limits()).expect("ICC HEIC");
        assert_same_image(&tagged, &twin, &transfer.to_string());
    }
}

/// The LUTs of an HDR alternate's profile are not needed, only its primaries.
#[test]
fn gain_maps_apply_in_the_primaries_of_an_hdr_icc_alternate() {
    use super::gain_map::{
        AlternateColor, GainMapCandidate, GainMapEquation, GainMapMetadata, GainMapPixels,
        IsoChannel,
    };
    use super::pipeline::{
        AlphaMode, ColorSpec, Orientation, PixelData, Primaries, RawImage, finalize,
    };

    let decode = |color, use_base_color_space, alternate, rendition| {
        let raw = RawImage {
            svg: None,
            width: 2,
            height: 1,
            pixels: PixelData::U8 {
                samples: vec![255, 0, 0, 90, 160, 210],
                channels: 3,
            },
            alpha: AlphaMode::Opaque,
            is_cmyk: false,
            orientation: Orientation::Identity,
            color,
            intensity_target: None,
            linear_unit: None,
            exif: None,
            xmp: None,
            sanitize_non_finite: false,
            clamp_to_nominal_range: true,
            gain_map: Some(GainMapCandidate::Deferred {
                metadata: GainMapMetadata {
                    use_base_color_space,
                    equation: GainMapEquation::Iso21496 {
                        // Different gains make the result depend on the primaries.
                        channels: [1.0, 2.0, 3.0].map(|maximum| {
                            IsoChannel::validated(0.0, maximum, 1.0, 0.1, 0.1).expect("channel")
                        }),
                        base_headroom: 0.0,
                        alternate_headroom: 2.0,
                    },
                    alternate_color: Some(alternate),
                },
                decode: Box::new(|_, _| GainMapPixels::from_u8(2, 1, 1, &[80, 255])),
            }),
        };
        finalize(raw, limits(), None, &|| rendition).expect("the base always decodes")
    };
    let p3 = ColorProfile::new_display_p3().encode().expect("P3 ICC");
    for base in [ColorSpec::srgb(), ColorSpec::Icc(p3)] {
        for transfer in [16, 18] {
            let [bt2020, p3] = [(9, Primaries::BT2020), (12, Primaries::DISPLAY_P3)].map(
                |(code, primaries)| {
                    let name = format!("{base:?} {code} {transfer}");
                    let icc = AlternateColor::Icc(cicp_icc([code, transfer, 0, 1]));
                    let actual = decode(base.clone(), false, icc, Rendition::Hdr);
                    assert!(
                        matches!(actual.gain_map, Some(GainMapStatus::Applied { base, .. }) if base == Rendition::Sdr),
                        "{name}: {:?}",
                        actual.gain_map
                    );
                    let twin = AlternateColor::Primaries(primaries);
                    let twin = decode(base.clone(), false, twin, Rendition::Hdr);
                    assert_same_image(&actual, &twin, &name);
                    canonical_pixel(&actual, 0, 0)
                },
            );
            assert_ne!(bt2020, p3);
        }

        // An unusable alternate costs only the gain map, and nothing if unused.
        for cicp in [[9, 16, 9, 1], [2, 18, 0, 1]] {
            let icc = || AlternateColor::Icc(cicp_icc(cicp));
            for rendition in [Rendition::Sdr, Rendition::Hdr] {
                let image = decode(base.clone(), false, icc(), rendition);
                assert_eq!(
                    image.gain_map,
                    Some(GainMapStatus::NotApplied(
                        crate::decode::GainMapSkipReason::UnsupportedProfile
                    ))
                );
                assert_eq!(image.source_dynamic_range, SourceDynamicRange::Sdr);
            }
            let image = decode(base.clone(), true, icc(), Rendition::Hdr);
            assert!(matches!(
                image.gain_map,
                Some(GainMapStatus::Applied { .. })
            ));
        }
    }
}

/// Adds an ICC profile to a JPEG XR file, in a new directory at its end.
fn with_jxr_icc(mut file: Vec<u8>, icc: &[u8]) -> Vec<u8> {
    let u32_len = |bytes: &[u8]| u32::try_from(bytes.len()).expect("size");
    let directory = u32::from_le_bytes(file[4..8].try_into().expect("offset")) as usize;
    let count = u16::from_le_bytes([file[directory], file[directory + 1]]);
    let entries = file[directory + 2..][..usize::from(count) * 12].to_vec();
    let profile = u32_len(&file);
    file.extend(icc);
    file.resize(file.len().next_multiple_of(2), 0);
    let directory = u32_len(&file);
    file[4..8].copy_from_slice(&directory.to_le_bytes());
    file.extend((count + 1).to_le_bytes());
    // The tags are sorted, and all others are larger.
    file.extend(0x8773_u16.to_le_bytes());
    file.extend(7_u16.to_le_bytes());
    file.extend(u32_len(icc).to_le_bytes());
    file.extend(profile.to_le_bytes());
    file.extend(entries);
    file.extend([0; 4]);
    file
}

/// Black, midtones and the peak of a narrow range, and codes beyond both ends.
#[test]
fn narrow_ranges_of_other_depths_keep_their_endpoints() {
    use jxr::{EncodeRequest, PixelFormat, SourceImage, SourceSamples};
    use tiff::encoder::colortype::RGB32;
    use tiff::tags::{ExtraSamples, Tag};

    let codes = [64_u16, 940, 502, 300, 721, 65, 0, 1_023];
    let width = u32::try_from(codes.len()).expect("width");
    let png = |cicp: [u8; 4]| {
        let samples: Vec<u8> = codes
            .iter()
            .flat_map(|code| (code << 6).to_be_bytes().repeat(3))
            .collect();
        let chunks = [(*b"cICP", cicp.to_vec())];
        let depth = BitDepth::Sixteen;
        let png = encode_png(width, 1, PngColorType::Rgb, depth, &samples, &chunks);
        decode_memory(&png, limits()).expect("PNG")
    };
    let words: Vec<u32> = codes
        .iter()
        .map(|&code| u32::from(code) * (1 << 20 | 1 << 10 | 1))
        .collect();
    let format = PixelFormat::Rgb101010;
    let source = SourceImage::new(width, 1, format, SourceSamples::Rgb101010(&words))
        .expect("10-bit source");
    let jxr = jxr::encode(&source, &EncodeRequest::lossless()).expect("10-bit JXR");
    let decode_jxr = |cicp| {
        let file = with_jxr_icc(jxr.clone(), &cicp_icc(cicp));
        decode_memory(&file, limits()).expect("JXR")
    };
    let decode_tiff = |cicp| {
        let mut file = Cursor::new(Vec::new());
        let mut encoder = tiff::encoder::TiffEncoder::new(&mut file).expect("TIFF");
        let mut image = encoder.new_image::<RGB32>(width, 1).expect("image");
        let icc = cicp_icc(cicp);
        let tag = Tag::Unknown(34_675);
        image.encoder().write_tag(tag, &icc[..]).expect("ICC");
        let samples: Vec<u32> = codes
            .iter()
            .flat_map(|&code| [u32::from(code) << 22; 3])
            .collect();
        image.write_data(&samples).expect("samples");
        decode_memory(file.get_ref(), limits()).expect("TIFF")
    };

    for transfer in [16, 18] {
        let narrow = [9, transfer, 0, 0];
        let expected = png(narrow);
        assert_same_image(&decode_jxr(narrow), &expected, "10-bit JXR");
        let tiff = decode_tiff(narrow);
        assert_eq!(tiff.source_dynamic_range, expected.source_dynamic_range);
        for x in 0..width {
            let [actual, expected] = [&tiff, &expected].map(|image| canonical_pixel(image, x, 0));
            for (actual, expected) in actual.into_iter().zip(expected) {
                // HLG keeps codes above the peak, and all are rounded to f16.
                assert_near(actual, expected, expected.abs() / 1_024.0, "32-bit TIFF");
            }
        }
        for image in [&decode_jxr(narrow), &tiff] {
            assert_eq!(canonical_pixel(image, 0, 0), [0.0, 0.0, 0.0, 1.0], "black");
            let peak = if transfer == 16 {
                PQ_PEAK_NITS
            } else {
                1_000.0
            };
            let peak = peak / HDR_REFERENCE_WHITE_NITS;
            assert_near(canonical_pixel(image, 1, 0)[0], peak, 0.03, "peak");
        }
        // The largest code of a full range is still its peak.
        let full = decode_jxr([9, transfer, 0, 1]);
        let peak = canonical_pixel(&full, width - 1, 0)[0];
        assert_near(
            peak,
            canonical_pixel(&tiff, 1, 0)[0],
            0.03,
            "full-range peak",
        );
    }

    // Alpha has a full range beside narrow colors.
    let mut file = Cursor::new(Vec::new());
    let mut encoder = tiff::encoder::TiffEncoder::new(&mut file).expect("TIFF");
    let mut image = encoder.new_image::<RGB32>(2, 1).expect("image");
    image
        .extra_samples(&[ExtraSamples::UnassociatedAlpha])
        .expect("alpha");
    let icc = cicp_icc([9, 16, 0, 0]);
    let tag = Tag::Unknown(34_675);
    image.encoder().write_tag(tag, &icc[..]).expect("ICC");
    let peak = 235 << 24;
    let samples = [peak, peak, peak, u32::MAX, peak, peak, peak, 1 << 31];
    image.write_data(&samples).expect("samples");
    let image = decode_memory(file.get_ref(), limits()).expect("TIFF with alpha");
    assert_eq!(canonical_pixel(&image, 0, 0)[3], 1.0);
    assert_eq!(canonical_pixel(&image, 1, 0)[3], 0.5);

    // `tiff` leaves other depths packed, so they are errors and need no range.
    let packed = build_gray_tiff_raw(4, 1, 12, 1, &[0; 6]);
    assert!(decode_memory(&packed, limits()).is_err());
}

/// Copying a borrowed AVIF SDR ICC profile counts against `DecodeLimits`, while
/// an HDR `cicp` profile is resolved from the borrowed slice without copying.
#[test]
fn avif_icc_copy_respects_memory_ceiling_and_hdr_cicp_skips_copy() {
    let pad_profile = |mut profile: Vec<u8>, target_len: usize| {
        profile.resize(target_len, 0);
        let len = u32::try_from(target_len).expect("u32");
        profile[0..4].copy_from_slice(&len.to_be_bytes());
        profile
    };
    let build_avif = |icc: Vec<u8>| {
        let mut b = TestAvifBuilder::new(1);
        let props = vec![
            b.add_prop(box_ispe(4, 4)),
            b.add_prop(box_colr_nclx(9, 16, 9, true)),
            b.add_prop(mp4_box(*b"colr", &[b"prof", &icc[..]].concat())),
        ];
        b.add_item(1, *b"av01", AV1_PQ_10BIT_FULL.to_vec(), props);
        b.build()
    };

    let sdr_icc = pad_profile(
        ColorProfile::new_display_p3().encode().expect("Display P3"),
        600 * 1_024,
    );
    let hdr_icc = pad_profile(cicp_icc([9, 16, 0, 1]), 600 * 1_024);

    // 1 MiB ceiling: container parsing fits a 600 KiB profile, but cloning an
    // SDR copy while the container copy is still live exceeds 1 MiB, whereas
    // resolving the HDR `cicp` profile from the borrowed slice succeeds.
    let tight = DecodeLimits::from_memory_ceiling_mib(1);
    assert!(matches!(
        decode_memory(&build_avif(sdr_icc), tight),
        Err(DecodeError::OutputMemoryLimit { .. })
    ));
    let decoded = decode_memory(&build_avif(hdr_icc), tight).expect("borrowed HDR ICC AVIF");
    assert_eq!(decoded.source_dynamic_range, SourceDynamicRange::Pq);
}

/// A profile with nothing but a LUT, which gives a Lab color for each corner of its
/// device space.
fn lut_icc(space: moxcms::DataColorSpace, lab: impl Fn(&[f64]) -> [f64; 3]) -> Vec<u8> {
    use moxcms::{DataColorSpace, LutDataType, LutStore, LutType, LutWarehouse};

    let channels = match space {
        DataColorSpace::Cmyk => 4_u8,
        _ => 3,
    };
    // The first channel varies slowest.
    let clut = (0..1_u8 << channels)
        .flat_map(|corner| {
            let device: Vec<f64> = (0..channels)
                .rev()
                .map(|channel| f64::from(corner >> channel & 1))
                .collect();
            let [l, a, b] = lab(&device);
            [l * 652.8, (a + 128.0) * 256.0, (b + 128.0) * 256.0]
        })
        .map(|value| {
            #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let code = value.round() as u16; // Saturates.
            code
        })
        .collect();
    let ramps = |count: u8| LutStore::Store16([0, u16::MAX].repeat(usize::from(count)));
    let mut profile = ColorProfile::new_srgb();
    for colorant in [
        &mut profile.red_colorant,
        &mut profile.green_colorant,
        &mut profile.blue_colorant,
    ] {
        *colorant = moxcms::Xyzd::default();
    }
    (profile.red_trc, profile.green_trc, profile.blue_trc) = (None, None, None);
    profile.cicp = None;
    profile.color_space = space;
    profile.pcs = DataColorSpace::Lab;
    profile.lut_a_to_b_perceptual = Some(LutWarehouse::Lut(LutDataType {
        num_input_channels: channels,
        num_output_channels: 3,
        num_clut_grid_points: 2,
        matrix: moxcms::Matrix3d::IDENTITY,
        num_input_table_entries: 2,
        num_output_table_entries: 2,
        input_table: ramps(channels),
        clut_table: LutStore::Store16(clut),
        output_table: ramps(3),
        lut_type: LutType::Lut16,
    }));
    profile.encode().expect("encode ICC")
}

/// Inks on white paper. Each has a color of its own, and black hides the others.
fn cmyk_icc() -> Vec<u8> {
    lut_icc(moxcms::DataColorSpace::Cmyk, |inks| {
        let [cyan, magenta, yellow, black] = inks else {
            panic!("four inks");
        };
        let light = 1.0 - black;
        [
            100.0 * light * (1.0 - 0.3 * cyan - 0.4 * magenta - 0.1 * yellow),
            light * (60.0 * magenta - 40.0 * cyan),
            light * (70.0 * yellow - 40.0 * cyan),
        ]
    })
}

fn raw_pixels(
    pixels: super::pipeline::PixelData,
    (width, height): (u32, u32),
    is_cmyk: bool,
    color: super::pipeline::ColorSpec,
) -> super::pipeline::RawImage<'static> {
    use super::pipeline::{AlphaMode, Orientation, RawImage};

    RawImage {
        svg: None,
        width,
        height,
        pixels,
        alpha: AlphaMode::Opaque,
        is_cmyk,
        orientation: Orientation::Identity,
        color,
        intensity_target: None,
        linear_unit: None,
        exif: None,
        xmp: None,
        sanitize_non_finite: false,
        clamp_to_nominal_range: true,
        gain_map: None,
    }
}

fn icc_app2(icc: &[u8]) -> (u8, Vec<u8>) {
    (0xE2, [b"ICC_PROFILE\0\x01\x01", icc].concat())
}

/// Adobe writes YCCK as the YCbCr transform of the plain C, M and Y inks beside the
/// inverted K, and CMYK as four inverted inks.
#[test]
fn ycck_jpegs_with_a_cmyk_profile_keep_their_colors() {
    use super::pipeline::{ColorSpec, PixelData, finalize};

    let icc = cmyk_icc();
    let names = ["paper", "cyan", "magenta", "yellow", "black", "mixed"];
    let inks: [[u8; 4]; 6] = [
        [0, 0, 0, 0],
        [255, 0, 0, 0],
        [0, 255, 0, 0],
        [0, 0, 255, 0],
        [0, 0, 0, 255],
        [40, 90, 160, 60],
    ];
    let blocks = u16::try_from(inks.len()).expect("blocks");
    let ycck = inks.map(|[c, m, y, k]| {
        let [red, green, blue] = [c, m, y].map(f64::from);
        let luma = 0.299 * red + 0.587 * green + 0.114 * blue;
        let code = |value: f64| {
            #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let code = value.round() as u8; // Saturates.
            code
        };
        let blue_difference = (blue - luma) / 1.772 + 128.0;
        let red_difference = (red - luma) / 1.402 + 128.0;
        [
            code(luma),
            code(blue_difference),
            code(red_difference),
            255 - k,
        ]
    });
    let mut ycck = encode_solid_blocks_jpeg(blocks, 1, &ycck, &[icc_app2(&icc)]);
    let adobe = ycck.windows(5).position(|bytes| bytes == b"Adobe");
    ycck[adobe.expect("APP14") + 11] = 2;
    let inverted = inks.map(|inks| inks.map(|ink| 255 - ink));
    let cmyk = encode_solid_blocks_jpeg(blocks, 1, &inverted, &[icc_app2(&icc)]);

    let samples = PixelData::U8 {
        samples: inks.as_flattened().to_vec(),
        channels: 4,
    };
    let raw = raw_pixels(samples, (6, 1), true, ColorSpec::Icc(icc));
    let expected = finalize(raw, limits(), None, &|| Rendition::Hdr).expect("inks");
    for (format, jpeg) in [("YCCK", ycck), ("CMYK", cmyk)] {
        let image = decode_memory(&jpeg, limits()).expect(format);
        assert!(matches!(
            &image.metadata.color_encoding,
            SourceColorEncoding::Icc { color_space, .. } if color_space == "CMYK"
        ));
        let colors = [0_u32, 1, 2, 3, 4, 5].map(|block| canonical_pixel(&image, block * 8 + 4, 4));
        for (index, color) in (0_u32..).zip(&colors) {
            let expected = canonical_pixel(&expected, index, 0);
            for (actual, expected) in color.iter().zip(expected) {
                let name = format!("{format} {}", names[index as usize]);
                assert_near(*actual, expected, 0.02, &name);
            }
        }
        // The colors themselves, however the profile is applied.
        let [paper, cyan, magenta, yellow, black, _] = colors;
        assert!(paper[..3].iter().all(|value| *value > 0.9), "{paper:?}");
        assert!(black[..3].iter().all(|value| *value < 0.02), "{black:?}");
        assert!(cyan[0] < cyan[1] && cyan[0] < cyan[2], "{cyan:?}");
        assert!(magenta[1] < magenta[0] && magenta[1] < magenta[2]);
        assert!(yellow[2] < yellow[0] && yellow[2] < yellow[1]);
    }
}

/// `moxcms` rounds the input of a LUT to 8 bits unless it is told not to.
#[test]
fn icc_tables_keep_more_than_8_bits() {
    use super::pipeline::{ColorSpec, PixelData, finalize};

    let gray = lut_icc(moxcms::DataColorSpace::Rgb, |rgb| {
        [100.0 * rgb.iter().sum::<f64>() / 3.0, 0.0, 0.0]
    });
    for (name, icc, channels) in [("RGB", gray, 3_usize), ("CMYK", cmyk_icc(), 4)] {
        let ramp = (0..4_096_u16).map(|step| step * 16);
        let samples = ramp
            .flat_map(|code| match channels {
                3 => vec![code; 3],
                _ => vec![0, 0, 0, code],
            })
            .collect();
        let pixels = PixelData::U16 { samples, channels };
        let raw = raw_pixels(pixels, (4_096, 1), channels == 4, ColorSpec::Icc(icc));
        let image = finalize(raw, limits(), None, &|| Rendition::Hdr).expect(name);
        let mut row = vec![0.0; 4_096 * 4];
        image
            .store
            .read_canonical_row_range_rgba_f32(0, 0, &mut row)
            .expect("row");
        let levels: std::collections::BTreeSet<_> = row
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pixel| pixel[1].to_bits())
            .collect();
        assert!(levels.len() > 1_000, "{name}: {} levels", levels.len());
    }
}

/// A profile for other color channels than the image has says nothing about it.
#[test]
fn icc_profiles_for_other_channels_are_ignored() {
    use super::pipeline::{
        AlphaMode, ColorSpec, FrameColorConverter, Orientation, PixelData, RawImage, finalize,
    };

    let profiles = [
        (1, ColorProfile::new_gray_with_gamma(1.0).encode()),
        (3, ColorProfile::new_display_p3().encode()),
        (4, Ok(cmyk_icc())),
    ]
    .map(|(channels, icc)| (channels, icc.expect("encode ICC")));
    for (name, channels) in [("gray", 1_usize), ("RGB", 3), ("CMYK", 4)] {
        for alpha in [
            AlphaMode::Opaque,
            AlphaMode::Straight,
            AlphaMode::Associated,
        ] {
            let stored = channels + usize::from(alpha != AlphaMode::Opaque);
            let raw = |color| {
                let samples = (0..32 * 24 * stored)
                    .map(|index| u8::try_from(index * 73 % 251).expect("u8"))
                    .collect();
                let pixels = PixelData::U8 {
                    samples,
                    channels: stored,
                };
                RawImage {
                    alpha,
                    ..raw_pixels(pixels, (32, 24), channels == 4, color)
                }
            };
            let decode = |color| {
                let image = finalize(raw(color), limits(), None, &|| Rendition::Hdr);
                image.expect(name)
            };
            let unprofiled = decode(ColorSpec::srgb());
            for (profile_channels, icc) in &profiles {
                let name = format!("{name} {alpha:?}, profile for {profile_channels}");
                let color = || ColorSpec::Icc(icc.clone());
                let is_match = *profile_channels == channels;
                // Unpremultiplied samples may be outside of the range of a LUT.
                if is_match && alpha == AlphaMode::Associated {
                    continue;
                }
                let image = decode(color());
                let encoding = &image.metadata.color_encoding;
                let used = matches!(encoding, SourceColorEncoding::Icc { .. });
                assert_eq!(used, is_match, "{name}");
                if !is_match {
                    assert_same_image(&image, &unprofiled, &name);
                }
                let preview = finalize_preview(raw(color()), limits()).expect(&name);
                assert_same_preview(&preview, &image, &name);
                if channels < 4 {
                    FrameColorConverter::new(
                        color(),
                        alpha,
                        Orientation::Identity,
                        None,
                        None,
                        channels,
                        true,
                    )
                    .expect(&name);
                }
            }
        }
    }
}

/// What an image is without a profile depends on its format and its other metadata.
#[test]
fn files_with_an_icc_profile_for_other_channels_open_like_without_it() {
    use tiff::encoder::{TiffEncoder, colortype};
    use tiff::tags::Tag;

    let gray_icc = ColorProfile::new_gray_with_gamma(1.0)
        .encode()
        .expect("ICC");
    let rgb_icc = ColorProfile::new_display_p3().encode().expect("ICC");
    let cmyk_icc = cmyk_icc();
    let samples: Vec<u8> = (0..4 * 4 * 4_u8).map(|index| index * 3).collect();
    let compare = |name: &str, with: &[u8], without: &[u8]| {
        let image = decode_memory(with, limits()).expect(name);
        assert!(
            matches!(
                image.metadata.color_encoding,
                SourceColorEncoding::Enumerated { .. }
            ),
            "{name}"
        );
        assert_same_image(&image, &decode_memory(without, limits()).expect(name), name);
        image
    };

    for (color_type, channels, icc) in [
        (PngColorType::Rgb, 3, &gray_icc),
        (PngColorType::Rgb, 3, &cmyk_icc),
        (PngColorType::Rgba, 4, &cmyk_icc),
        (PngColorType::Grayscale, 1, &rgb_icc),
        (PngColorType::GrayscaleAlpha, 2, &cmyk_icc),
    ] {
        // Linear light, which is not the default.
        let gamma = (*b"gAMA", 100_000_u32.to_be_bytes().to_vec());
        for others in [vec![], vec![gamma]] {
            let png = |chunks: &[_]| {
                let samples = &samples[..4 * 4 * channels];
                encode_png(4, 4, color_type, BitDepth::Eight, samples, chunks)
            };
            let with = png(&[&[iccp_chunk(icc)], &others[..]].concat());
            let name = format!("PNG {color_type:?} {}", others.len());
            let image = compare(&name, &with, &png(&others));
            let linear = image.source_dynamic_range == SourceDynamicRange::Linear;
            assert_eq!(linear, !others.is_empty(), "{name}");
        }
    }

    let jpeg = |segments: &[_]| encode_solid_blocks_jpeg(1, 1, &[[200, 100, 50]], segments);
    for icc in [&gray_icc, &cmyk_icc] {
        compare("JPEG", &jpeg(&[icc_app2(icc)]), &jpeg(&[]));
    }
    let gray_jpeg = |segments: &[_]| encode_solid_blocks_jpeg(1, 1, &[[90]], segments);
    let with = gray_jpeg(&[icc_app2(&rgb_icc)]);
    compare("gray JPEG", &with, &gray_jpeg(&[]));

    macro_rules! tiff {
        ($color:ty, $samples:expr, $icc:expr) => {{
            let mut bytes = Vec::new();
            let mut encoder = TiffEncoder::new(Cursor::new(&mut bytes)).expect("TIFF");
            let mut image = encoder.new_image::<$color>(2, 2).expect("image");
            let icc: Option<&Vec<u8>> = $icc;
            if let Some(icc) = icc {
                let directory = image.encoder();
                directory
                    .write_tag(Tag::Unknown(34_675), &icc[..])
                    .expect("ICC tag");
            }
            image.write_data($samples).expect("samples");
            bytes
        }};
    }
    let rgb = &samples[..12];
    let without = tiff!(colortype::RGB8, rgb, None);
    for icc in [&gray_icc, &cmyk_icc] {
        compare("TIFF", &tiff!(colortype::RGB8, rgb, Some(icc)), &without);
    }
    let with = tiff!(colortype::CMYK8, &samples[..16], Some(&rgb_icc));
    let without = tiff!(colortype::CMYK8, &samples[..16], None);
    compare("CMYK TIFF", &with, &without);
    // Floats are linear without a profile.
    let floats: Vec<f32> = rgb.iter().map(|code| f32::from(*code) / 20.0).collect();
    let with = tiff!(colortype::RGB32Float, &floats, Some(&gray_icc));
    let without = tiff!(colortype::RGB32Float, &floats, None);
    let image = compare("float TIFF", &with, &without);
    assert_eq!(image.source_dynamic_range, SourceDynamicRange::Linear);
    assert!(image.linear_unit.is_some());

    let avif = |picture: &[u8], icc: Option<&Vec<u8>>| {
        let mut b = TestAvifBuilder::new(1);
        let mut props = vec![b.add_prop(box_ispe(4, 4))];
        if let Some(icc) = icc {
            props.push(b.add_prop(mp4_box(*b"colr", &[b"prof", &icc[..]].concat())));
        }
        b.add_item(1, *b"av01", picture.to_vec(), props);
        b.build()
    };
    for (picture, icc, range) in [
        (AV1_GM_4X4_MAX, &rgb_icc, SourceDynamicRange::Sdr),
        (AV1_SDR_4X4_GRAY, &gray_icc, SourceDynamicRange::Sdr),
        (AV1_PQ_10BIT_FULL, &cmyk_icc, SourceDynamicRange::Pq),
    ] {
        let image = compare("AVIF", &avif(picture, Some(icc)), &avif(picture, None));
        assert_eq!(image.source_dynamic_range, range);
    }

    #[cfg(feature = "heic")]
    {
        let icc = mp4_box(*b"colr", &[b"prof", &gray_icc[..]].concat());
        let with = white_heic(16, 9, vec![icc], false);
        compare("HEIC", &with, &white_heic(16, 9, vec![], false));
    }
}

#[test]
fn mismatched_icc_still_preserves_png_cicp_and_tiff_hdr_errors() {
    use tiff::encoder::{TiffEncoder, colortype};
    use tiff::tags::Tag;

    let gray_icc = ColorProfile::new_gray_with_gamma(1.0)
        .encode()
        .expect("ICC");
    let rgb_icc = ColorProfile::new_display_p3().encode().expect("ICC");
    let samples = [128_u8; 16];

    // Unsupported `cICP` still fails when an ignored mismatched `iCCP` is present.
    let bad_cicp = (*b"cICP", vec![1, 99, 0, 1]);
    let with_mismatched_icc = encode_png(
        2,
        2,
        PngColorType::Rgb,
        BitDepth::Eight,
        &samples[..12],
        &[bad_cicp.clone(), iccp_chunk(&gray_icc)],
    );
    assert!(matches!(
        decode_memory(&with_mismatched_icc, limits()),
        Err(DecodeError::UnsupportedColorProfile(_))
    ));
    let with_matching_icc = encode_png(
        2,
        2,
        PngColorType::Rgb,
        BitDepth::Eight,
        &samples[..12],
        &[bad_cicp, iccp_chunk(&rgb_icc)],
    );
    decode_memory(&with_matching_icc, limits()).expect("matching iCCP overrides unsupported cICP");

    // CMYK TIFF still validates PQ/HLG and malformed `cicp` tags on ICC profiles.
    let pq_icc = cicp_icc([9, 16, 0, 1]);
    let mut cmyk_pq_tiff = Vec::new();
    let mut encoder = TiffEncoder::new(Cursor::new(&mut cmyk_pq_tiff)).expect("TIFF");
    let mut image = encoder.new_image::<colortype::CMYK8>(2, 2).expect("image");
    image
        .encoder()
        .write_tag(Tag::Unknown(34_675), &pq_icc[..])
        .expect("ICC tag");
    image.write_data(&samples[..16]).expect("samples");
    assert!(matches!(
        decode_memory(&cmyk_pq_tiff, limits()),
        Err(DecodeError::UnsupportedColorProfile(_))
    ));
}

/// The lowest memory limit at which the alternate profile of a gain map is kept.
fn alternate_profile_ceiling(file: &[u8]) -> usize {
    use super::gain_map::GainMapCandidate;

    let keeps_profile = |memory_ceiling_bytes| {
        let limits = DecodeLimits {
            memory_ceiling_bytes,
        };
        let target = DecodeTarget::Image {
            maximum_retained_bytes: None,
        };
        let raw = match detect_format(file, None) {
            #[cfg(feature = "heic")]
            Some(ImageFormat::Heic) => super::heic::decode(file, limits, target),
            _ => super::avif::decode(file, limits, target),
        };
        raw.is_ok_and(|raw| matches!(raw.gain_map, Some(GainMapCandidate::Deferred { .. })))
    };
    let (mut low, mut high) = (0, 256 << 20);
    assert!(keeps_profile(high));
    while high - low > 1 {
        let middle = low + (high - low) / 2;
        if keeps_profile(middle) {
            high = middle;
        } else {
            low = middle;
        }
    }
    high
}

#[test]
fn alternate_profiles_fit_beside_everything_in_memory() {
    const BASE: usize = 700_000;
    const ALTERNATE: usize = 900_000;
    const TMAP_PAD: usize = 16_384;
    const PIXELS: usize = 4 * 2;
    let profile = |length: usize| mp4_box(*b"colr", &[b"prof", &vec![0; length][..]].concat());
    let ceiling = |base_icc: bool, alpha: bool, crop: bool, alt_icc: bool, tmap_pad: usize| {
        let mut b = TestAvifBuilder::new(1);
        let extent = b.add_prop(box_ispe(4, 2));
        let mut base = vec![extent];
        if crop {
            let aperture = [1_i32, 1, 2, 1, 3, 2, 0, 1].map(i32::to_be_bytes);
            base.push(b.add_prop(mp4_box(*b"clap", aperture.as_flattened())));
        }
        if base_icc {
            base.push(b.add_prop(profile(BASE)));
        }
        let mut tmap_props = vec![extent];
        if alt_icc {
            tmap_props.push(b.add_prop(profile(ALTERNATE)));
        }
        let mut tmap = two_stop_tmap();
        tmap.resize(tmap.len() + tmap_pad, 0);
        let auxiliary = b.add_prop(box_auxc(super::isobmff::ALPHA_AUX_URN));
        b.add_item(1, *b"av01", AV1_QUADRANTS_4X2.to_vec(), base);
        b.add_item(2, *b"av01", AV1_QUADRANTS_4X2.to_vec(), vec![extent]);
        b.add_item(3, *b"tmap", tmap, tmap_props);
        b.add_iref(*b"dimg", 3, vec![1, 2]);
        if alpha {
            let picture = AV1_ALPHA_4X2_HALF.to_vec();
            b.add_item(4, *b"av01", picture, vec![extent, auxiliary]);
            b.add_iref(*b"auxl", 4, vec![1]);
        }
        alternate_profile_ceiling(&b.build())
    };
    let plain = ceiling(false, false, false, true, 0);
    // The copy in the container, the new one, the RGB pixels and at least as large planes.
    assert!(
        plain >= 2 * ALTERNATE + 2 * 3 * PIXELS + two_stop_tmap().len(),
        "{plain}"
    );
    // The container and the image each have a copy.
    assert_eq!(ceiling(true, false, false, true, 0), plain + 2 * BASE);
    // One more channel in the pixels, and the plane that it comes from.
    assert!(ceiling(false, true, false, true, 0) >= plain + 2 * PIXELS);
    // An aperture of one column leaves out pixels, but none of the planes.
    assert_eq!(
        ceiling(false, false, true, true, 0),
        plain - 3 * (PIXELS - 2)
    );
    // `tmap_bytes` is counted beside the alternate ICC copy.
    assert_eq!(
        ceiling(false, false, false, true, TMAP_PAD),
        plain + TMAP_PAD
    );
    // `tmap_bytes` is bounded by the remaining ceiling even without an alternate ICC.
    let no_alt = ceiling(false, false, false, false, TMAP_PAD);
    assert_eq!(
        ceiling(false, false, false, false, 2 * TMAP_PAD),
        no_alt + TMAP_PAD
    );
}

#[cfg(feature = "heic")]
#[test]
fn alternate_heic_profiles_fit_beside_everything_in_memory() {
    const BASE: usize = 700_000;
    const ALTERNATE: usize = 900_000;
    const META_PAD: usize = 32_768;
    const PIXELS: usize = 64 * 64;
    let profile = |length: usize| mp4_box(*b"colr", &[b"prof", &vec![0; length][..]].concat());
    let mut exif_tiff = build_exif_tiff(1, "HeicCam");
    exif_tiff.resize(META_PAD, 0);
    let mut exif_item = 0_u32.to_be_bytes().to_vec();
    exif_item.extend_from_slice(&exif_tiff);
    let mut xmp_item = b"<x:xmpmeta></x:xmpmeta>".to_vec();
    xmp_item.resize(META_PAD, b' ');
    let ceiling = |base_icc: bool, with_exif: bool, with_xmp: bool| {
        let mut b = TestAvifBuilder::new(1);
        let ispe = b.add_prop(box_ispe(64, 64));
        let config = b.add_prop(heic_config_64x64());
        let slice = [
            0, 0, 0, 18, 40, 1, 175, 6, 184, 99, 226, 155, 20, 255, 181, 20, 89, 31, 17, 22, 131,
            248,
        ]
        .to_vec();
        let color = b.add_prop(box_colr_nclx(9, 13, 9, true));
        let mut props = vec![ispe, config, color];
        if base_icc {
            props.push(b.add_prop(profile(BASE)));
        }
        let alternate = b.add_prop(profile(ALTERNATE));
        b.add_item(1, *b"hvc1", slice.clone(), props);
        b.add_item(2, *b"hvc1", slice, vec![ispe, config]);
        b.add_item(3, *b"tmap", two_stop_tmap(), vec![ispe, alternate]);
        b.add_iref(*b"dimg", 3, vec![1, 2]);
        b.altr_groups.push(vec![3, 1]);
        if with_exif {
            b.add_item(4, *b"Exif", exif_item.clone(), vec![]);
            b.add_iref(*b"cdsc", 4, vec![1]);
        }
        if with_xmp {
            b.add_item(5, *b"mime", xmp_item.clone(), vec![]);
            b.add_iref(*b"cdsc", 5, vec![1]);
        }
        alternate_profile_ceiling(&b.build())
    };
    let plain = ceiling(false, false, false);
    // The planes are free by then.
    assert!(plain >= 2 * ALTERNATE + 3 * PIXELS, "{plain}");
    // The tables of the container can be larger as well.
    for (ceiling, more) in [
        (ceiling(true, false, false), 2 * BASE),
        (ceiling(false, true, false), exif_item.len()),
        (ceiling(false, false, true), xmp_item.len()),
    ] {
        let expected = plain + more;
        assert!((expected..expected + 1024).contains(&ceiling), "{ceiling}");
    }
}
