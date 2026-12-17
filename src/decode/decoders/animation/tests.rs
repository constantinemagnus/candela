use std::io::Write;
use std::path::Path;
use std::time::Duration;

use flate2::Compression;
use flate2::write::ZlibEncoder;
use gif::{DisposalMethod, Encoder as GifEncoder, Frame as GifFrame, Repeat};
use image_webp::{ColorType as WebpColorType, WebPEncoder};

use super::{
    AnimationStream, LEGACY_FALLBACK_DELAY, LoopPolicy, MIN_FRAME_DELAY, can_path_animate,
    clamp_apng_delay, clamp_gif_delay_cs, clamp_jxl_delay_ms, clamp_webp_delay_ms,
};
use crate::color::{HDR_REFERENCE_WHITE_NITS, PQ_PEAK_NITS, pq_eotf};
use crate::decode::decoders::decode_file_for_key;
use crate::decode::decoders::pipeline::{Primaries, srgb_eotf_f32};
use crate::decode::{CANONICAL_BYTES_PER_PIXEL, DecodeError, DecodeLimits, ImageKey, Rendition, can_image_animate};
use crate::test_utils::{TestTempDir, fixture_path};

fn decode_rgba16f_pixel(pixels: &[u8], width: u32, x: u32, y: u32) -> [f32; 4] {
    let idx = (usize::try_from(y).unwrap() * usize::try_from(width).unwrap()
        + usize::try_from(x).unwrap())
        * CANONICAL_BYTES_PER_PIXEL;
    std::array::from_fn(|c| {
        let off = idx + c * 2;
        half::f16::from_bits(u16::from_le_bytes([pixels[off], pixels[off + 1]])).to_f32()
    })
}

fn expected_srgb_to_bt2020_premul(rgba: [u8; 4]) -> [f32; 4] {
    let alpha = f32::from(rgba[3]) / 255.0;
    if alpha == 0.0 {
        return [0.0; 4];
    }
    let m = Primaries::BT709.to_bt2020_matrix().unwrap().unwrap();
    let lin = [
        srgb_eotf_f32(f32::from(rgba[0]) / 255.0),
        srgb_eotf_f32(f32::from(rgba[1]) / 255.0),
        srgb_eotf_f32(f32::from(rgba[2]) / 255.0),
    ];
    let r = m[0][0] * lin[0] + m[0][1] * lin[1] + m[0][2] * lin[2];
    let g = m[1][0] * lin[0] + m[1][1] * lin[1] + m[1][2] * lin[2];
    let b = m[2][0] * lin[0] + m[2][1] * lin[1] + m[2][2] * lin[2];
    [r * alpha, g * alpha, b * alpha, alpha]
}

fn assert_rgba_approx(actual: [f32; 4], expected: [f32; 4], tol: f32) {
    for (c, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tol,
            "channel {c} mismatch: actual={a}, expected={e} (actual={actual:?}, expected={expected:?})"
        );
    }
}

#[test]
fn delay_clamping_rules_match_per_format_contracts() {
    // GIF: <= 10 ms (<= 1 cs) -> 100 ms.
    assert_eq!(clamp_gif_delay_cs(0), LEGACY_FALLBACK_DELAY);
    assert_eq!(clamp_gif_delay_cs(1), LEGACY_FALLBACK_DELAY);
    assert_eq!(clamp_gif_delay_cs(2), Duration::from_millis(20));
    assert_eq!(clamp_gif_delay_cs(50), Duration::from_millis(500));

    // APNG: delay_den == 0 means 100; delay_num == 0 -> 100 ms; tiny > 0 -> 10 ms floor.
    assert_eq!(clamp_apng_delay(0, 100), LEGACY_FALLBACK_DELAY);
    assert_eq!(clamp_apng_delay(0, 0), LEGACY_FALLBACK_DELAY);
    assert_eq!(clamp_apng_delay(5, 0), Duration::from_millis(50));
    assert_eq!(clamp_apng_delay(1, 1000), MIN_FRAME_DELAY);
    assert_eq!(clamp_apng_delay(1, 20), Duration::from_millis(50));
    let fps60 = clamp_apng_delay(1, 60);
    assert!(fps60 >= Duration::from_millis(16) && fps60 <= Duration::from_millis(17));

    // WebP: <= 10 ms -> 100 ms.
    assert_eq!(clamp_webp_delay_ms(0), LEGACY_FALLBACK_DELAY);
    assert_eq!(clamp_webp_delay_ms(10), LEGACY_FALLBACK_DELAY);
    assert_eq!(clamp_webp_delay_ms(11), Duration::from_millis(11));
    assert_eq!(clamp_webp_delay_ms(33), Duration::from_millis(33));

    // JXL: 10 ms floor, preserves valid higher durations.
    assert_eq!(clamp_jxl_delay_ms(0.0), MIN_FRAME_DELAY);
    assert_eq!(clamp_jxl_delay_ms(-5.0), MIN_FRAME_DELAY);
    assert_eq!(clamp_jxl_delay_ms(f64::NAN), MIN_FRAME_DELAY);
    assert_eq!(clamp_jxl_delay_ms(4.0), MIN_FRAME_DELAY);
    assert_eq!(clamp_jxl_delay_ms(40.0), Duration::from_millis(40));
}

#[test]
fn can_path_animate_skips_known_static_formats_without_io() {
    for static_name in [
        "photo.jpg",
        "photo.JPEG",
        "render.exr",
        "scan.tiff",
        "clip.avif",
        "icon.bmp",
        "vector.svg",
        "hdr.hdr",
        "qoi.qoi",
    ] {
        assert!(!can_path_animate(Path::new(static_name)), "{static_name}");
    }
    for anim_name in ["a.gif", "a.PNG", "a.webp", "a.jxl", "extensionless"] {
        assert!(can_path_animate(Path::new(anim_name)), "{anim_name}");
    }
}

struct GifTestFrame {
    left: u16,
    top: u16,
    width: u16,
    height: u16,
    delay: u16,
    dispose: DisposalMethod,
    pixels: Vec<[u8; 4]>,
}

fn build_test_gif(
    width: u16,
    height: u16,
    repeat: Repeat,
    frames: &[GifTestFrame],
) -> Vec<u8> {
    // Fixed lossless palette: 0=transparent, 1=red, 2=green, 3=blue, 4=white.
    let palette: [u8; 15] = [
        0, 0, 0, // 0: transparent
        255, 0, 0, // 1: red
        0, 255, 0, // 2: green
        0, 0, 255, // 3: blue
        255, 255, 255, // 4: white
    ];
    let mut out = Vec::new();
    {
        let mut encoder = GifEncoder::new(&mut out, width, height, &palette).unwrap();
        encoder.set_repeat(repeat).unwrap();
        for spec in frames {
            let indices: Vec<u8> = spec
                .pixels
                .iter()
                .map(|px| match *px {
                    [_, _, _, 0] => 0,
                    [255, 0, 0, 255] => 1,
                    [0, 255, 0, 255] => 2,
                    [0, 0, 255, 255] => 3,
                    [255, 255, 255, 255] => 4,
                    other => panic!("unexpected test GIF color {other:?}"),
                })
                .collect();
            let mut frame = GifFrame::from_indexed_pixels(spec.width, spec.height, indices, Some(0));
            frame.left = spec.left;
            frame.top = spec.top;
            frame.delay = spec.delay;
            frame.dispose = spec.dispose;
            encoder.write_frame(&frame).unwrap();
        }
    }
    out
}

#[test]
fn gif_compositing_handles_disposal_transparency_oob_clipping_and_loops() {
    // 2x2 canvas:
    // Frame 0 (Keep, delay 0 cs -> 100 ms): full red [255, 0, 0, 255]
    // Frame 1 (Previous, delay 5 cs -> 50 ms): 1x1 blue at (1,0) over red
    // Frame 2 (Background, delay 3 cs -> 30 ms): 2x2 with (0,0) transparent (keeps red),
    //         (1,0) transparent (restored from Previous back to red!), (0,1) green, (1,1) transparent
    // Frame 3 (Keep, delay 4 cs -> 40 ms): 2x2 placed at left=1, top=1 (OOB clipped to 1x1 at (1,1)),
    //         opaque white -> after Frame 2's Background disposal cleared whole canvas, only (1,1) is white!
    let red = [255, 0, 0, 255];
    let blue = [0, 0, 255, 255];
    let green = [0, 255, 0, 255];
    let white = [255, 255, 255, 255];
    let clear = [0, 0, 0, 0];

    let f0 = vec![red, red, red, red];
    let f1 = vec![blue];
    let f2 = vec![clear, clear, green, clear];
    let f3 = vec![white, white, white, white];

    let bytes = build_test_gif(
        2,
        2,
        Repeat::Finite(2),
        &[
            GifTestFrame {
                left: 0,
                top: 0,
                width: 2,
                height: 2,
                delay: 0,
                dispose: DisposalMethod::Keep,
                pixels: f0,
            },
            GifTestFrame {
                left: 1,
                top: 0,
                width: 1,
                height: 1,
                delay: 5,
                dispose: DisposalMethod::Previous,
                pixels: f1,
            },
            GifTestFrame {
                left: 0,
                top: 0,
                width: 2,
                height: 2,
                delay: 3,
                dispose: DisposalMethod::Background,
                pixels: f2,
            },
            GifTestFrame {
                left: 1,
                top: 1,
                width: 2,
                height: 2,
                delay: 4,
                dispose: DisposalMethod::Keep,
                pixels: f3,
            },
        ],
    );

    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    let mut stream = AnimationStream::open_memory(bytes, limits)
        .unwrap()
        .expect("4-frame GIF must open as animation");
    assert_eq!(stream.info().source_width, 2);
    assert_eq!(stream.info().source_height, 2);
    // GIF Finite(2) means 2 additional repeats = 3 total plays.
    assert_eq!(stream.info().loop_policy, LoopPolicy::TotalPlays(3));

    let exp_red = expected_srgb_to_bt2020_premul(red);
    let exp_blue = expected_srgb_to_bt2020_premul(blue);
    let exp_green = expected_srgb_to_bt2020_premul(green);
    let exp_white = expected_srgb_to_bt2020_premul(white);

    // Frame 0: all red, 0 cs clamped to 100 ms.
    let fr0 = stream.next_frame().unwrap().unwrap();
    assert_eq!(fr0.index, 0);
    assert_eq!(fr0.delay, LEGACY_FALLBACK_DELAY);
    assert_rgba_approx(decode_rgba16f_pixel(&fr0.pixels, 2, 0, 0), exp_red, 0.01);
    assert_rgba_approx(decode_rgba16f_pixel(&fr0.pixels, 2, 1, 0), exp_red, 0.01);

    // Frame 1: (1,0) becomes blue, (0,0) stays red (Keep).
    let fr1 = stream.next_frame().unwrap().unwrap();
    assert_eq!(fr1.index, 1);
    assert_eq!(fr1.delay, Duration::from_millis(50));
    assert_rgba_approx(decode_rgba16f_pixel(&fr1.pixels, 2, 0, 0), exp_red, 0.01);
    assert_rgba_approx(decode_rgba16f_pixel(&fr1.pixels, 2, 1, 0), exp_blue, 0.01);

    // Frame 2: Previous disposal restored (1,0) back to red; binary transparency keeps red at (0,0)/(1,0), green at (0,1).
    let fr2 = stream.next_frame().unwrap().unwrap();
    assert_eq!(fr2.index, 2);
    assert_eq!(fr2.delay, Duration::from_millis(30));
    assert_rgba_approx(decode_rgba16f_pixel(&fr2.pixels, 2, 0, 0), exp_red, 0.01);
    assert_rgba_approx(decode_rgba16f_pixel(&fr2.pixels, 2, 1, 0), exp_red, 0.01);
    assert_rgba_approx(decode_rgba16f_pixel(&fr2.pixels, 2, 0, 1), exp_green, 0.01);

    // Frame 3: Background disposal cleared whole 2x2 canvas; OOB 2x2 at (1,1) clipped to (1,1) white.
    let fr3 = stream.next_frame().unwrap().unwrap();
    assert_eq!(fr3.index, 3);
    assert_eq!(fr3.delay, Duration::from_millis(40));
    assert_rgba_approx(decode_rgba16f_pixel(&fr3.pixels, 2, 0, 0), [0.0; 4], 0.001);
    assert_rgba_approx(decode_rgba16f_pixel(&fr3.pixels, 2, 1, 1), exp_white, 0.01);

    // End of pass discovers exact frame count.
    assert!(stream.next_frame().unwrap().is_none());
    assert_eq!(stream.discovered_frame_count(), Some(4));

    // Rewind replays frame 0 cleanly.
    stream.rewind().unwrap();
    let fr0_again = stream.next_frame().unwrap().unwrap();
    assert_eq!(fr0_again.index, 0);
    assert_eq!(fr0_again.pixels, fr0.pixels);
}

// --- Minimal APNG encoder helpers for deterministic tests ---

fn crc32(chunk_type: [u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &byte in chunk_type.iter().chain(data.iter()) {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn push_png_chunk(out: &mut Vec<u8>, chunk_type: [u8; 4], data: &[u8]) {
    let len = u32::try_from(data.len()).unwrap();
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(&chunk_type);
    out.extend_from_slice(data);
    out.extend_from_slice(&crc32(chunk_type, data).to_be_bytes());
}

fn zlib_compress_scanlines(width: u32, height: u32, bytes_per_pixel: usize, raw: &[u8]) -> Vec<u8> {
    let row_bytes = usize::try_from(width).unwrap() * bytes_per_pixel;
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
    for y in 0..usize::try_from(height).unwrap() {
        encoder.write_all(&[0_u8]).unwrap(); // Filter type 0 (None)
        encoder
            .write_all(&raw[y * row_bytes..(y + 1) * row_bytes])
            .unwrap();
    }
    encoder.finish().unwrap()
}

struct ApngTestFrame {
    width: u32,
    height: u32,
    x_offset: u32,
    y_offset: u32,
    delay_num: u16,
    delay_den: u16,
    dispose_op: u8,
    blend_op: u8,
    raw_pixels: Vec<u8>,
}

struct ApngTestSpec<'a> {
    width: u32,
    height: u32,
    bit_depth: u8,
    color_type: u8,
    num_plays: u32,
    extra_chunks: &'a [([u8; 4], Vec<u8>)],
    fallback_idat: Option<Vec<u8>>,
    frames: &'a [ApngTestFrame],
}

fn build_apng(spec: &ApngTestSpec<'_>) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&spec.width.to_be_bytes());
    ihdr.extend_from_slice(&spec.height.to_be_bytes());
    ihdr.push(spec.bit_depth);
    ihdr.push(spec.color_type);
    ihdr.push(0); // compression
    ihdr.push(0); // filter
    ihdr.push(0); // interlace
    push_png_chunk(&mut out, *b"IHDR", &ihdr);

    for (tag, payload) in spec.extra_chunks {
        push_png_chunk(&mut out, *tag, payload);
    }

    let mut actl = Vec::with_capacity(8);
    actl.extend_from_slice(&u32::try_from(spec.frames.len()).unwrap().to_be_bytes());
    actl.extend_from_slice(&spec.num_plays.to_be_bytes());
    push_png_chunk(&mut out, *b"acTL", &actl);

    let channels: usize = match spec.color_type {
        0 => 1,
        2 => 3,
        4 => 2,
        6 => 4,
        _ => panic!("unsupported test color_type"),
    };
    let bpp = channels * usize::from(spec.bit_depth / 8);

    let mut seq = 0_u32;
    if let Some(idat_raw) = &spec.fallback_idat {
        let compressed = zlib_compress_scanlines(spec.width, spec.height, bpp, idat_raw);
        push_png_chunk(&mut out, *b"IDAT", &compressed);
    }

    for (idx, frame) in spec.frames.iter().enumerate() {
        let mut fctl = Vec::with_capacity(26);
        fctl.extend_from_slice(&seq.to_be_bytes());
        seq += 1;
        fctl.extend_from_slice(&frame.width.to_be_bytes());
        fctl.extend_from_slice(&frame.height.to_be_bytes());
        fctl.extend_from_slice(&frame.x_offset.to_be_bytes());
        fctl.extend_from_slice(&frame.y_offset.to_be_bytes());
        fctl.extend_from_slice(&frame.delay_num.to_be_bytes());
        fctl.extend_from_slice(&frame.delay_den.to_be_bytes());
        fctl.push(frame.dispose_op);
        fctl.push(frame.blend_op);
        push_png_chunk(&mut out, *b"fcTL", &fctl);

        let compressed = zlib_compress_scanlines(frame.width, frame.height, bpp, &frame.raw_pixels);
        if idx == 0 && fallback_idat_none_check(&out) {
            push_png_chunk(&mut out, *b"IDAT", &compressed);
        } else {
            let mut fdat = Vec::with_capacity(4 + compressed.len());
            fdat.extend_from_slice(&seq.to_be_bytes());
            seq += 1;
            fdat.extend_from_slice(&compressed);
            push_png_chunk(&mut out, *b"fdAT", &fdat);
        }
    }

    push_png_chunk(&mut out, *b"IEND", &[]);
    out
}

fn fallback_idat_none_check(png_so_far: &[u8]) -> bool {
    !png_so_far.windows(4).any(|w| w == b"IDAT")
}

#[test]
fn apng_compositing_blend_dispose_and_frame0_previous_fallback() {
    // 2x1 RGBA8 APNG, 2 plays:
    // Frame 0 (DisposeOp::Previous=2 -> spec requires Background on frame 0!, BlendOp::Source=0):
    //         red at (0,0), green at (1,0), delay 4/100 s = 40 ms
    // Frame 1 (DisposeOp::None=0, BlendOp::Source=0):
    //         after frame 0 disposed to Background, canvas is transparent; writes opaque blue at (0,0) only -> (1,0) transparent
    // Frame 2 (DisposeOp::Previous=2, BlendOp::Over=1):
    //         50% white [255,255,255,128] Over blue [0,0,255,255] at (0,0)
    // Frame 3 (DisposeOp::None=0, BlendOp::Source=0):
    //         Previous restored (0,0) back to opaque blue; writes green at (1,0)
    let f0 = ApngTestFrame {
        width: 2,
        height: 1,
        x_offset: 0,
        y_offset: 0,
        delay_num: 4,
        delay_den: 0, // 0 => 100 -> 40 ms
        dispose_op: 2, // Previous on frame 0 => Background!
        blend_op: 0,   // Source
        raw_pixels: vec![255, 0, 0, 255, 0, 255, 0, 255],
    };
    let f1 = ApngTestFrame {
        width: 1,
        height: 1,
        x_offset: 0,
        y_offset: 0,
        delay_num: 5,
        delay_den: 100,
        dispose_op: 0, // None
        blend_op: 0,   // Source
        raw_pixels: vec![0, 0, 255, 255],
    };
    let f2 = ApngTestFrame {
        width: 1,
        height: 1,
        x_offset: 0,
        y_offset: 0,
        delay_num: 6,
        delay_den: 100,
        dispose_op: 2, // Previous (saves opaque blue at (0,0))
        blend_op: 1,   // Over
        raw_pixels: vec![255, 255, 255, 128],
    };
    let f3 = ApngTestFrame {
        width: 1,
        height: 1,
        x_offset: 1,
        y_offset: 0,
        delay_num: 7,
        delay_den: 100,
        dispose_op: 0, // None
        blend_op: 0,   // Source
        raw_pixels: vec![0, 255, 0, 255],
    };

    let bytes = build_apng(&ApngTestSpec {
        width: 2,
        height: 1,
        bit_depth: 8,
        color_type: 6,
        num_plays: 2,
        extra_chunks: &[],
        fallback_idat: None,
        frames: &[f0, f1, f2, f3],
    });
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    let mut stream = AnimationStream::open_memory(bytes, limits)
        .unwrap()
        .expect("APNG must open");
    assert_eq!(stream.info().frame_count, Some(4));
    assert_eq!(stream.info().loop_policy, LoopPolicy::TotalPlays(2));
    assert!(!stream.info().first_frame_differs_from_static);

    let exp_red = expected_srgb_to_bt2020_premul([255, 0, 0, 255]);
    let exp_green = expected_srgb_to_bt2020_premul([0, 255, 0, 255]);
    let exp_blue = expected_srgb_to_bt2020_premul([0, 0, 255, 255]);
    // Porter-Duff Over in 8-bit encoded space: src_a = 128/255, dst = (0,0,255,255)
    // out_r = round(255 * 128/255) = 128, out_g = 128, out_b = 255, out_a = 255.
    let exp_over = expected_srgb_to_bt2020_premul([128, 128, 255, 255]);

    let fr0 = stream.next_frame().unwrap().unwrap();
    assert_eq!(fr0.delay, Duration::from_millis(40));
    assert_rgba_approx(decode_rgba16f_pixel(&fr0.pixels, 2, 0, 0), exp_red, 0.01);
    assert_rgba_approx(decode_rgba16f_pixel(&fr0.pixels, 2, 1, 0), exp_green, 0.01);

    let fr1 = stream.next_frame().unwrap().unwrap();
    assert_eq!(fr1.delay, Duration::from_millis(50));
    assert_rgba_approx(decode_rgba16f_pixel(&fr1.pixels, 2, 0, 0), exp_blue, 0.01);
    assert_rgba_approx(decode_rgba16f_pixel(&fr1.pixels, 2, 1, 0), [0.0; 4], 0.001);

    let fr2 = stream.next_frame().unwrap().unwrap();
    assert_eq!(fr2.delay, Duration::from_millis(60));
    assert_rgba_approx(decode_rgba16f_pixel(&fr2.pixels, 2, 0, 0), exp_over, 0.01);

    let fr3 = stream.next_frame().unwrap().unwrap();
    assert_eq!(fr3.delay, Duration::from_millis(70));
    // Previous disposal restored (0,0) back to pure opaque blue!
    assert_rgba_approx(decode_rgba16f_pixel(&fr3.pixels, 2, 0, 0), exp_blue, 0.01);
    assert_rgba_approx(decode_rgba16f_pixel(&fr3.pixels, 2, 1, 0), exp_green, 0.01);

    assert!(stream.next_frame().unwrap().is_none());
}

#[test]
fn apng_skips_non_animation_idat_fallback_immediately() {
    let fallback_red = vec![255, 0, 0, 255];
    let f0_green = ApngTestFrame {
        width: 1,
        height: 1,
        x_offset: 0,
        y_offset: 0,
        delay_num: 2,
        delay_den: 100,
        dispose_op: 0,
        blend_op: 0,
        raw_pixels: vec![0, 255, 0, 255],
    };
    let f1_blue = ApngTestFrame {
        width: 1,
        height: 1,
        x_offset: 0,
        y_offset: 0,
        delay_num: 3,
        delay_den: 100,
        dispose_op: 0,
        blend_op: 0,
        raw_pixels: vec![0, 0, 255, 255],
    };
    let bytes = build_apng(&ApngTestSpec {
        width: 1,
        height: 1,
        bit_depth: 8,
        color_type: 6,
        num_plays: 0,
        extra_chunks: &[],
        fallback_idat: Some(fallback_red),
        frames: &[f0_green, f1_blue],
    });
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    let mut stream = AnimationStream::open_memory(bytes, limits)
        .unwrap()
        .expect("APNG with IDAT fallback must open");
    assert!(stream.info().first_frame_differs_from_static);
    assert_eq!(stream.info().loop_policy, LoopPolicy::Infinite);

    let fr0 = stream.next_frame().unwrap().unwrap();
    assert_eq!(fr0.index, 0);
    assert_eq!(fr0.delay, Duration::from_millis(20));
    assert_rgba_approx(
        decode_rgba16f_pixel(&fr0.pixels, 1, 0, 0),
        expected_srgb_to_bt2020_premul([0, 255, 0, 255]),
        0.01,
    );

    let fr1 = stream.next_frame().unwrap().unwrap();
    assert_eq!(fr1.index, 1);
    assert_eq!(fr1.delay, Duration::from_millis(30));
    assert_rgba_approx(
        decode_rgba16f_pixel(&fr1.pixels, 1, 0, 0),
        expected_srgb_to_bt2020_premul([0, 0, 255, 255]),
        0.01,
    );
}

#[test]
fn apng_16bit_hdr_pq_preserves_hdr_luminance_and_avoids_u16_overflow() {
    // cICP: BT.2020 primaries (9), PQ transfer (16), Identity matrix (0), full range (1).
    let cicp = vec![9, 16, 0, 1];
    // mDCv: 24 bytes (primaries + white + max 1000 nits = 10_000_000, min 0).
    let mut mdcv = vec![0_u8; 24];
    mdcv[16..20].copy_from_slice(&10_000_000_u32.to_be_bytes());

    // PQ code 0.7518 ~= 1000 nits -> u16 ~ 49270.
    let pq_1000_u16: u16 = 49_270;
    let pq_500_u16: u16 = 44_300;
    let half_alpha_u16: u16 = 32_768;

    let pack_be = |rgba: [u16; 4]| -> Vec<u8> {
        rgba.into_iter().flat_map(u16::to_be_bytes).collect()
    };

    let f0 = ApngTestFrame {
        width: 1,
        height: 1,
        x_offset: 0,
        y_offset: 0,
        delay_num: 5,
        delay_den: 100,
        dispose_op: 0, // None
        blend_op: 0,   // Source
        raw_pixels: pack_be([pq_500_u16, pq_500_u16, pq_500_u16, u16::MAX]),
    };
    let f1 = ApngTestFrame {
        width: 1,
        height: 1,
        x_offset: 0,
        y_offset: 0,
        delay_num: 5,
        delay_den: 100,
        dispose_op: 0,
        blend_op: 1, // Over in f64 on 16-bit HDR values!
        raw_pixels: pack_be([pq_1000_u16, pq_1000_u16, pq_1000_u16, half_alpha_u16]),
    };

    let bytes = build_apng(&ApngTestSpec {
        width: 1,
        height: 1,
        bit_depth: 16,
        color_type: 6,
        num_plays: 1,
        extra_chunks: &[(*b"cICP", cicp), (*b"mDCv", mdcv)],
        fallback_idat: None,
        frames: &[f0, f1],
    });
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    let mut stream = AnimationStream::open_memory(bytes, limits)
        .unwrap()
        .expect("16-bit HDR APNG must open");

    let fr0 = stream.next_frame().unwrap().unwrap();
    let expected_lin0 =
        pq_eotf(f32::from(pq_500_u16) / 65_535.0) * (PQ_PEAK_NITS / HDR_REFERENCE_WHITE_NITS);
    assert!(fr0.source_peak_nits > HDR_REFERENCE_WHITE_NITS * 2.0);
    assert_rgba_approx(
        decode_rgba16f_pixel(&fr0.pixels, 1, 0, 0),
        [expected_lin0, expected_lin0, expected_lin0, 1.0],
        0.02,
    );

    let fr1 = stream.next_frame().unwrap().unwrap();
    let sa = f64::from(half_alpha_u16) / 65_535.0;
    #[expect(clippy::cast_possible_truncation)]
    let blended_code = (f64::from(pq_1000_u16) / 65_535.0 * sa
        + f64::from(pq_500_u16) / 65_535.0 * (1.0 - sa)) as f32;
    let expected_lin1 = pq_eotf(blended_code) * (PQ_PEAK_NITS / HDR_REFERENCE_WHITE_NITS);
    assert!(fr1.source_peak_nits > fr0.source_peak_nits);
    assert_rgba_approx(
        decode_rgba16f_pixel(&fr1.pixels, 1, 0, 0),
        [expected_lin1, expected_lin1, expected_lin1, 1.0],
        0.03,
    );
}

fn encode_vp8l_chunk(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    let mut webp = Vec::new();
    WebPEncoder::new(&mut webp)
        .encode(rgba, width, height, WebpColorType::Rgba8)
        .unwrap();
    // Strip the 12-byte RIFF....WEBP header to obtain the raw VP8L chunk.
    assert_eq!(&webp[0..4], b"RIFF");
    assert_eq!(&webp[8..12], b"WEBP");
    assert_eq!(&webp[12..16], b"VP8L");
    webp[12..].to_vec()
}

fn build_animated_webp(width: u32, height: u32, loop_count: u16, frames: &[(u32, Vec<u8>)]) -> Vec<u8> {
    let mut payload = Vec::new();

    // VP8X chunk (10 bytes): flags = animation (0x02) | alpha (0x10)
    let mut vp8x = [0_u8; 10];
    vp8x[0] = 0x12;
    let w_minus_1 = width - 1;
    let h_minus_1 = height - 1;
    vp8x[4..7].copy_from_slice(&w_minus_1.to_le_bytes()[..3]);
    vp8x[7..10].copy_from_slice(&h_minus_1.to_le_bytes()[..3]);
    payload.extend_from_slice(b"VP8X");
    payload.extend_from_slice(&10_u32.to_le_bytes());
    payload.extend_from_slice(&vp8x);

    // ANIM chunk (6 bytes): BGRA clear color + u16 loop_count
    let mut anim = [0_u8; 6];
    anim[4..6].copy_from_slice(&loop_count.to_le_bytes());
    payload.extend_from_slice(b"ANIM");
    payload.extend_from_slice(&6_u32.to_le_bytes());
    payload.extend_from_slice(&anim);

    for (duration_ms, rgba) in frames {
        let lossless_chunk = encode_vp8l_chunk(width, height, rgba);
        let mut anmf = Vec::with_capacity(16 + lossless_chunk.len());
        anmf.extend_from_slice(&[0, 0, 0]); // frame_x / 2
        anmf.extend_from_slice(&[0, 0, 0]); // frame_y / 2
        anmf.extend_from_slice(&w_minus_1.to_le_bytes()[..3]);
        anmf.extend_from_slice(&h_minus_1.to_le_bytes()[..3]);
        anmf.extend_from_slice(&duration_ms.to_le_bytes()[..3]);
        anmf.push(0x02); // do not blend (replace), do not dispose
        anmf.extend_from_slice(&lossless_chunk);

        payload.extend_from_slice(b"ANMF");
        payload.extend_from_slice(&u32::try_from(anmf.len()).unwrap().to_le_bytes());
        payload.extend_from_slice(&anmf);
        if !anmf.len().is_multiple_of(2) {
            payload.push(0);
        }
    }

    let mut riff = Vec::with_capacity(12 + payload.len());
    riff.extend_from_slice(b"RIFF");
    riff.extend_from_slice(&u32::try_from(4 + payload.len()).unwrap().to_le_bytes());
    riff.extend_from_slice(b"WEBP");
    riff.extend_from_slice(&payload);
    riff
}

#[test]
fn webp_animation_decodes_frames_and_rewinds() {
    let red = [255, 0, 0, 255];
    let green = [0, 255, 0, 255];
    let bytes = build_animated_webp(
        2,
        2,
        2,
        &[
            (0, [red, red, red, red].concat()), // 0 ms -> clamped to 100 ms
            (45, [green, green, green, green].concat()),
        ],
    );
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    let mut stream = AnimationStream::open_memory(bytes, limits)
        .unwrap()
        .expect("animated WebP must open");
    assert_eq!(stream.info().frame_count, Some(2));
    assert_eq!(stream.info().loop_policy, LoopPolicy::TotalPlays(2));

    let fr0 = stream.next_frame().unwrap().unwrap();
    assert_eq!(fr0.index, 0);
    assert_eq!(fr0.delay, LEGACY_FALLBACK_DELAY);
    assert_rgba_approx(
        decode_rgba16f_pixel(&fr0.pixels, 2, 0, 0),
        expected_srgb_to_bt2020_premul(red),
        0.01,
    );

    let fr1 = stream.next_frame().unwrap().unwrap();
    assert_eq!(fr1.index, 1);
    assert_eq!(fr1.delay, Duration::from_millis(45));
    assert_rgba_approx(
        decode_rgba16f_pixel(&fr1.pixels, 2, 1, 1),
        expected_srgb_to_bt2020_premul(green),
        0.01,
    );

    assert!(stream.next_frame().unwrap().is_none());

    // Rewind replays frame 0 identically.
    stream.rewind().unwrap();
    let fr0_again = stream.next_frame().unwrap().unwrap();
    assert_eq!(fr0_again.index, 0);
    assert_eq!(fr0_again.pixels, fr0.pixels);
}

#[test]
fn jxl_animation_multi_frame_decodes_and_rewinds() {
    let path = fixture_path("animation-multi-frame.jxl");
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    let mut stream = AnimationStream::open_file(&path, limits)
        .unwrap()
        .expect("animation-multi-frame.jxl must open as animation");
    assert_eq!(stream.info().source_width, 2);
    assert_eq!(stream.info().source_height, 2);
    assert_eq!(stream.info().loop_policy, LoopPolicy::Infinite);

    let fr0 = stream.next_frame().unwrap().unwrap();
    assert_eq!(fr0.index, 0);
    assert_eq!(fr0.delay, Duration::from_millis(100));

    let fr1 = stream.next_frame().unwrap().unwrap();
    assert_eq!(fr1.index, 1);
    assert_eq!(fr1.delay, Duration::from_millis(100));
    assert_ne!(fr0.pixels, fr1.pixels);

    assert!(stream.next_frame().unwrap().is_none());
    assert_eq!(stream.discovered_frame_count(), Some(2));

    // Rewind replays frame 0 identically.
    stream.rewind().unwrap();
    let fr0_again = stream.next_frame().unwrap().unwrap();
    assert_eq!(fr0_again.index, 0);
    assert_eq!(fr0_again.pixels, fr0.pixels);
}

#[test]
fn jxl_single_visible_frame_animation_reports_frame_count_one() {
    let path = fixture_path("animation.jxl");
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    let mut stream = AnimationStream::open_file(&path, limits)
        .unwrap()
        .expect("animation.jxl has an animation header");
    let fr0 = stream.next_frame().unwrap().unwrap();
    assert_eq!(fr0.index, 0);
    assert!(stream.next_frame().unwrap().is_none());
    assert_eq!(stream.discovered_frame_count(), Some(1));
}

#[test]
fn animation_target_downscaling_outputs_requested_dimensions() {
    let red = [255, 0, 0, 255];
    let green = [0, 255, 0, 255];
    let f0 = vec![red; 16];
    let f1 = vec![green; 16];
    let bytes = build_test_gif(
        4,
        4,
        Repeat::Infinite,
        &[
            GifTestFrame {
                left: 0,
                top: 0,
                width: 4,
                height: 4,
                delay: 5,
                dispose: DisposalMethod::Keep,
                pixels: f0,
            },
            GifTestFrame {
                left: 0,
                top: 0,
                width: 4,
                height: 4,
                delay: 5,
                dispose: DisposalMethod::Keep,
                pixels: f1,
            },
        ],
    );
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    let mut stream = AnimationStream::open_memory(bytes, limits).unwrap().unwrap();
    stream.set_target_dimensions(2, 2);

    let fr0 = stream.next_frame().unwrap().unwrap();
    assert_eq!((fr0.width, fr0.height), (2, 2));
    assert_eq!(fr0.pixels.len(), 2 * 2 * CANONICAL_BYTES_PER_PIXEL);
    assert_rgba_approx(
        decode_rgba16f_pixel(&fr0.pixels, 2, 0, 0),
        expected_srgb_to_bt2020_premul(red),
        0.01,
    );
}

#[test]
fn odd_dimension_non_uniform_premultiplied_downscale_averages_box_cells() {
    // 5x3 checkerboard with transparent right/bottom edges -> downscale to 3x2.
    // Box mapping in `downscale_canonical_rgba16f`:
    //   dx=0 -> x in 0..2, dx=1 -> x in 1..4, dx=2 -> x in 3..5
    //   dy=0 -> y in 0..2, dy=1 -> y in 1..3
    let red = [255, 0, 0, 255];
    let green = [0, 255, 0, 255];
    let clear = [0, 0, 0, 0];
    let f0 = vec![
        red, green, red, green, clear, // y=0
        green, red, green, red, clear, // y=1
        clear, clear, clear, clear, clear, // y=2
    ];
    let f1 = vec![green; 15];
    let bytes = build_test_gif(
        5,
        3,
        Repeat::Infinite,
        &[
            GifTestFrame {
                left: 0,
                top: 0,
                width: 5,
                height: 3,
                delay: 5,
                dispose: DisposalMethod::Keep,
                pixels: f0.clone(),
            },
            GifTestFrame {
                left: 0,
                top: 0,
                width: 5,
                height: 3,
                delay: 5,
                dispose: DisposalMethod::Keep,
                pixels: f1,
            },
        ],
    );
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    let mut stream = AnimationStream::open_memory(bytes, limits).unwrap().unwrap();
    stream.set_target_dimensions(3, 2);

    let fr0 = stream.next_frame().unwrap().unwrap();
    assert_eq!((fr0.width, fr0.height), (3, 2));

    let src_premul: Vec<[f32; 4]> = f0
        .iter()
        .map(|&px| expected_srgb_to_bt2020_premul(px))
        .collect();
    for dy in 0..2_usize {
        let y0 = (dy * 3) / 2;
        let y1 = (((dy + 1) * 3).div_ceil(2)).max(y0 + 1).min(3);
        for dx in 0..3_usize {
            let x0 = (dx * 5) / 3;
            let x1 = (((dx + 1) * 5).div_ceil(3)).max(x0 + 1).min(5);
            let mut sum = [0.0_f32; 4];
            let mut count = 0_u16;
            for sy in y0..y1 {
                for sx in x0..x1 {
                    let px = src_premul[sy * 5 + sx];
                    for c in 0..4 {
                        sum[c] += px[c];
                    }
                    count += 1;
                }
            }
            let expected = sum.map(|v| v / f32::from(count));
            let actual = decode_rgba16f_pixel(
                &fr0.pixels,
                3,
                u32::try_from(dx).unwrap(),
                u32::try_from(dy).unwrap(),
            );
            assert_rgba_approx(actual, expected, 0.01);
        }
    }
}

fn zlib_compress_adam7_rgba8(width: u32, height: u32, raw_rgba: &[u8]) -> Vec<u8> {
    const PASS_START_X: [usize; 7] = [0, 4, 0, 2, 0, 1, 0];
    const PASS_START_Y: [usize; 7] = [0, 0, 4, 0, 2, 0, 1];
    const PASS_STEP_X: [usize; 7] = [8, 8, 4, 4, 2, 2, 1];
    const PASS_STEP_Y: [usize; 7] = [8, 8, 8, 4, 4, 2, 2];

    let w = usize::try_from(width).unwrap();
    let h = usize::try_from(height).unwrap();
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
    for pass in 0..7 {
        let mut y = PASS_START_Y[pass];
        while y < h {
            let mut row_bytes = Vec::new();
            let mut x = PASS_START_X[pass];
            while x < w {
                let off = (y * w + x) * 4;
                row_bytes.extend_from_slice(&raw_rgba[off..off + 4]);
                x += PASS_STEP_X[pass];
            }
            if !row_bytes.is_empty() {
                encoder.write_all(&[0_u8]).unwrap(); // Filter 0 (None)
                encoder.write_all(&row_bytes).unwrap();
            }
            y += PASS_STEP_Y[pass];
        }
    }
    encoder.finish().unwrap()
}

#[test]
fn interlaced_apng_narrower_subframe_preserves_canvas_stride() {
    // 4x2 interlaced RGBA8 APNG:
    // Frame 0: full 4x2 solid blue
    // Frame 1: narrower 2x2 sub-frame at x_offset=1, y_offset=0 with distinct corners:
    //   (0,0)=red, (1,0)=green, (0,1)=white, (1,1)=red
    let red = [255_u8, 0, 0, 255];
    let green = [0, 255, 0, 255];
    let blue = [0, 0, 255, 255];
    let white = [255, 255, 255, 255];

    let f0_raw: Vec<u8> = [blue; 8].into_iter().flatten().collect();
    let f1_raw: Vec<u8> = [red, green, white, red].into_iter().flatten().collect();

    let mut out = Vec::new();
    out.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&4_u32.to_be_bytes());
    ihdr.extend_from_slice(&2_u32.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 1]); // 8-bit RGBA, Adam7 interlaced=1
    push_png_chunk(&mut out, *b"IHDR", &ihdr);

    let mut actl = Vec::with_capacity(8);
    actl.extend_from_slice(&2_u32.to_be_bytes());
    actl.extend_from_slice(&0_u32.to_be_bytes());
    push_png_chunk(&mut out, *b"acTL", &actl);

    // Frame 0 fcTL + IDAT
    let mut fctl0 = Vec::with_capacity(26);
    fctl0.extend_from_slice(&0_u32.to_be_bytes());
    fctl0.extend_from_slice(&4_u32.to_be_bytes());
    fctl0.extend_from_slice(&2_u32.to_be_bytes());
    fctl0.extend_from_slice(&0_u32.to_be_bytes());
    fctl0.extend_from_slice(&0_u32.to_be_bytes());
    fctl0.extend_from_slice(&5_u16.to_be_bytes());
    fctl0.extend_from_slice(&100_u16.to_be_bytes());
    fctl0.extend_from_slice(&[0, 0]);
    push_png_chunk(&mut out, *b"fcTL", &fctl0);
    push_png_chunk(&mut out, *b"IDAT", &zlib_compress_adam7_rgba8(4, 2, &f0_raw));

    // Frame 1 fcTL (2x2 at x=1, y=0) + fdAT
    let mut fctl1 = Vec::with_capacity(26);
    fctl1.extend_from_slice(&1_u32.to_be_bytes());
    fctl1.extend_from_slice(&2_u32.to_be_bytes());
    fctl1.extend_from_slice(&2_u32.to_be_bytes());
    fctl1.extend_from_slice(&1_u32.to_be_bytes());
    fctl1.extend_from_slice(&0_u32.to_be_bytes());
    fctl1.extend_from_slice(&5_u16.to_be_bytes());
    fctl1.extend_from_slice(&100_u16.to_be_bytes());
    fctl1.extend_from_slice(&[0, 0]);
    push_png_chunk(&mut out, *b"fcTL", &fctl1);
    let comp1 = zlib_compress_adam7_rgba8(2, 2, &f1_raw);
    let mut fdat1 = Vec::with_capacity(4 + comp1.len());
    fdat1.extend_from_slice(&2_u32.to_be_bytes());
    fdat1.extend_from_slice(&comp1);
    push_png_chunk(&mut out, *b"fdAT", &fdat1);
    push_png_chunk(&mut out, *b"IEND", &[]);

    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    let mut stream = AnimationStream::open_memory(out, limits).unwrap().unwrap();
    let _fr0 = stream.next_frame().unwrap().unwrap();
    let fr1 = stream.next_frame().unwrap().unwrap();

    // Row 0: blue, red, green, blue
    // Row 1: blue, white, red, blue
    let expected_grid = [
        [blue, red, green, blue],
        [blue, white, red, blue],
    ];
    for (y, row) in expected_grid.iter().enumerate() {
        for (x, &rgba) in row.iter().enumerate() {
            assert_rgba_approx(
                decode_rgba16f_pixel(
                    &fr1.pixels,
                    4,
                    u32::try_from(x).unwrap(),
                    u32::try_from(y).unwrap(),
                ),
                expected_srgb_to_bt2020_premul(rgba),
                0.01,
            );
        }
    }
}

#[test]
fn apng_honors_post_idat_exif_orientation() {
    // Minimal little-endian TIFF EXIF with Orientation = 6 (Rotate90 CW).
    let exif_tiff: Vec<u8> = vec![
        b'I', b'I', 0x2A, 0x00, 0x08, 0x00, 0x00, 0x00, // TIFF header -> IFD0 at 8
        0x01, 0x00, // 1 entry
        0x12, 0x01, // Tag 0x0112 (Orientation)
        0x03, 0x00, // Type SHORT
        0x01, 0x00, 0x00, 0x00, // Count 1
        0x06, 0x00, 0x00, 0x00, // Value 6 (Rotate90)
        0x00, 0x00, 0x00, 0x00, // Next IFD = 0
    ];
    // 2x1 APNG with red at (0,0) and green at (1,0), rotated 90 CW -> 1x2 with red at (0,0), green at (0,1).
    let f0 = ApngTestFrame {
        width: 2,
        height: 1,
        x_offset: 0,
        y_offset: 0,
        delay_num: 5,
        delay_den: 100,
        dispose_op: 0,
        blend_op: 0,
        raw_pixels: vec![255, 0, 0, 255, 0, 255, 0, 255],
    };
    let f1 = ApngTestFrame {
        width: 2,
        height: 1,
        x_offset: 0,
        y_offset: 0,
        delay_num: 5,
        delay_den: 100,
        dispose_op: 0,
        blend_op: 0,
        raw_pixels: vec![0, 0, 255, 255, 255, 255, 255, 255],
    };
    let mut bytes = build_apng(&ApngTestSpec {
        width: 2,
        height: 1,
        bit_depth: 8,
        color_type: 6,
        num_plays: 1,
        extra_chunks: &[],
        fallback_idat: None,
        frames: &[f0, f1],
    });
    // Insert `eXIf` chunk right before `IEND` (12 bytes at tail) so it is strictly post-IDAT.
    let iend = bytes.split_off(bytes.len() - 12);
    push_png_chunk(&mut bytes, *b"eXIf", &exif_tiff);
    bytes.extend_from_slice(&iend);

    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    let mut stream = AnimationStream::open_memory(bytes, limits).unwrap().unwrap();
    assert_eq!(stream.info().source_width, 1);
    assert_eq!(stream.info().source_height, 2);

    let fr0 = stream.next_frame().unwrap().unwrap();
    assert_eq!((fr0.width, fr0.height), (1, 2));
    assert_rgba_approx(
        decode_rgba16f_pixel(&fr0.pixels, 1, 0, 0),
        expected_srgb_to_bt2020_premul([255, 0, 0, 255]),
        0.01,
    );
    assert_rgba_approx(
        decode_rgba16f_pixel(&fr0.pixels, 1, 0, 1),
        expected_srgb_to_bt2020_premul([0, 255, 0, 255]),
        0.01,
    );
}

#[test]
fn misnamed_animated_gif_with_jpg_extension_is_marked_animatable_and_opens() {
    let dir = TestTempDir::new("xl-view-misnamed-anim");
    let path = dir.path().join("misnamed.jpg");
    let red = [255, 0, 0, 255];
    let blue = [0, 0, 255, 255];
    let gif_bytes = build_test_gif(
        2,
        2,
        Repeat::Infinite,
        &[
            GifTestFrame {
                left: 0,
                top: 0,
                width: 2,
                height: 2,
                delay: 4,
                dispose: DisposalMethod::Keep,
                pixels: vec![red; 4],
            },
            GifTestFrame {
                left: 0,
                top: 0,
                width: 2,
                height: 2,
                delay: 4,
                dispose: DisposalMethod::Keep,
                pixels: vec![blue; 4],
            },
        ],
    );
    std::fs::write(&path, &gif_bytes).unwrap();

    let key = ImageKey::from_path(&path).unwrap();
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    let _static_img = decode_file_for_key(&key, limits, None, &|| Rendition::Sdr).unwrap();
    assert!(can_image_animate(&key, &path));

    let mut stream = AnimationStream::open_file(&path, limits)
        .unwrap()
        .expect("misnamed animated GIF with .jpg extension must animate");
    let fr0 = stream.next_frame().unwrap().unwrap();
    let fr1 = stream.next_frame().unwrap().unwrap();
    assert_ne!(fr0.pixels, fr1.pixels);
}

#[test]
fn webp_animation_enforces_internal_decoder_buffer_budget() {
    // 64x64 RGBA animated WebP:
    // out_bytes = 16 KiB, canonical = 32 KiB, internal webp canvas+frame = 32 KiB.
    // A 64 KiB ceiling fits out_bytes + canonical (48 KiB) but must reject once
    // internal image-webp buffers (8 Bpp) + output bytes are included!
    let red = [255, 0, 0, 255];
    let blue = [0, 0, 255, 255];
    let f0: Vec<u8> = vec![red; 64 * 64].into_iter().flatten().collect();
    let f1: Vec<u8> = vec![blue; 64 * 64].into_iter().flatten().collect();
    let bytes = build_animated_webp(64, 64, 1, &[(40, f0), (40, f1)]);
    let tight_limits = DecodeLimits {
        memory_ceiling_bytes: 64 * 1024,
    };
    let result = AnimationStream::open_memory(bytes, tight_limits);
    assert!(matches!(result, Err(DecodeError::OutputMemoryLimit { .. })));
}
