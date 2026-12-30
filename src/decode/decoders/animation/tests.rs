use std::io::{Cursor, Write};
use std::time::Duration;

use flate2::Compression;
use flate2::write::ZlibEncoder;
use gif::{DisposalMethod, Encoder as GifEncoder, Frame as GifFrame, Repeat};
use image_webp::{ColorType as WebpColorType, WebPEncoder};

use super::{
    AnimationStream, LEGACY_FALLBACK_DELAY, LoopPolicy, MIN_FRAME_DELAY, clamp_apng_delay,
    clamp_gif_delay_cs, clamp_jxl_delay_ms, clamp_webp_delay_ms,
};
use crate::color::{
    HDR_REFERENCE_WHITE_NITS, PQ_PEAK_NITS, hlg_inverse_oetf, hlg_system_gamma, pq_eotf,
};
use crate::decode::decoders::decode_file_for_key;
use crate::decode::decoders::pipeline::{Primaries, srgb_eotf_f32};
use crate::decode::decoders::png::{MAX_PROBED_CHUNKS, may_be_animated};
use crate::decode::decoders::webp;
use crate::decode::{
    CANONICAL_BYTES_PER_PIXEL, DecodeError, DecodeLimits, ImageKey, Rendition, can_image_animate,
};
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

struct GifTestFrame {
    left: u16,
    top: u16,
    width: u16,
    height: u16,
    delay: u16,
    dispose: DisposalMethod,
    pixels: Vec<[u8; 4]>,
}

fn build_test_gif(width: u16, height: u16, repeat: Repeat, frames: &[GifTestFrame]) -> Vec<u8> {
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
            let mut frame =
                GifFrame::from_indexed_pixels(spec.width, spec.height, indices, Some(0));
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
        delay_den: 0,  // 0 => 100 -> 40 ms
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
    let exp_over = exp_blue.map(|v| 128.0 / 255.0 + v * (127.0 / 255.0));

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

fn build_static_png(extra_chunks: &[([u8; 4], Vec<u8>)]) -> Vec<u8> {
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    push_png_chunk(&mut out, *b"IHDR", &[0, 0, 0, 1, 0, 0, 0, 1, 8, 6, 0, 0, 0]);
    for (tag, payload) in extra_chunks {
        push_png_chunk(&mut out, *tag, payload);
    }
    let compressed = zlib_compress_scanlines(1, 1, 4, &[255, 0, 0, 255]);
    push_png_chunk(&mut out, *b"IDAT", &compressed);
    push_png_chunk(&mut out, *b"IEND", &[]);
    out
}

fn build_two_frame_apng(extra_chunks: &[([u8; 4], Vec<u8>)]) -> Vec<u8> {
    let frame = |raw_pixels| ApngTestFrame {
        width: 1,
        height: 1,
        x_offset: 0,
        y_offset: 0,
        delay_num: 5,
        delay_den: 100,
        dispose_op: 0,
        blend_op: 0,
        raw_pixels,
    };
    build_apng(&ApngTestSpec {
        width: 1,
        height: 1,
        bit_depth: 8,
        color_type: 6,
        num_plays: 0,
        extra_chunks,
        fallback_idat: None,
        frames: &[frame(vec![255, 0, 0, 255]), frame(vec![0, 0, 255, 255])],
    })
}

#[test]
fn static_png_skips_the_animation_worker_and_apng_does_not() {
    let dir = TestTempDir::new("xl-view-png-probe");
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    let text = (*b"tEXt", b"Comment\0acTL".to_vec());

    let static_path = dir.path().join("static.png");
    let static_png = build_static_png(std::slice::from_ref(&text));
    std::fs::write(&static_path, &static_png).unwrap();
    let key = ImageKey::from_path(&static_path).unwrap();
    decode_file_for_key(&key, limits, None, &|| Rendition::Sdr).unwrap();
    assert!(!can_image_animate(&key));
    // The whole file does not fit this limit, so `None` means it was not read.
    let too_small_to_read = DecodeLimits {
        memory_ceiling_bytes: static_png.len() - 1,
    };
    assert!(
        AnimationStream::open_for_key(&key, too_small_to_read)
            .unwrap()
            .is_none()
    );

    for (name, extra_chunks) in [("first.png", vec![]), ("after-text.png", vec![text])] {
        let path = dir.path().join(name);
        std::fs::write(&path, build_two_frame_apng(&extra_chunks)).unwrap();
        let key = ImageKey::from_path(&path).unwrap();
        decode_file_for_key(&key, limits, None, &|| Rendition::Sdr).unwrap();
        assert!(can_image_animate(&key), "{name}");
        let mut stream = AnimationStream::open_for_key(&key, limits)
            .unwrap()
            .expect("APNG must animate");
        let first = stream.next_frame().unwrap().unwrap();
        let second = stream.next_frame().unwrap().unwrap();
        assert_ne!(first.pixels, second.pixels, "{name}");
    }
}

#[test]
fn png_probe_leaves_doubtful_chunk_lists_to_the_decoder() {
    let probe = |bytes: &[u8]| {
        let mut input = Cursor::new(bytes);
        input.set_position(3);
        let animated = may_be_animated(&mut input).unwrap();
        assert_eq!(input.position(), 3, "the probe must restore the position");
        animated
    };
    let static_png = build_static_png(&[]);
    assert!(!probe(&static_png));
    assert!(probe(&build_two_frame_apng(&[])));

    // Ends before, in and right after the `IHDR` chunk, and in the next header.
    for len in [0, 8, 12, 20, 33, 40] {
        assert!(probe(&static_png[..len]), "{len} bytes");
    }
    // The first chunk claims more data than the file has.
    let mut broken = static_png;
    broken[8..12].copy_from_slice(&u32::MAX.to_be_bytes());
    assert!(probe(&broken));

    // `IHDR`, the extra chunks and `IDAT` just fit the cap, then exceed it.
    let mut extra = vec![(*b"tEXt", b"a\0b".to_vec()); MAX_PROBED_CHUNKS - 2];
    assert!(!probe(&build_static_png(&extra)));
    extra.push(extra[0].clone());
    assert!(probe(&build_static_png(&extra)));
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

    let pack_be =
        |rgba: [u16; 4]| -> Vec<u8> { rgba.into_iter().flat_map(u16::to_be_bytes).collect() };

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
    let sa = f32::from(half_alpha_u16) / 65_535.0;
    let foreground =
        pq_eotf(f32::from(pq_1000_u16) / 65_535.0) * (PQ_PEAK_NITS / HDR_REFERENCE_WHITE_NITS);
    let expected_lin1 = foreground * sa + expected_lin0 * (1.0 - sa);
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

fn build_animated_webp(
    width: u32,
    height: u32,
    loop_count: u16,
    frames: &[(u32, Vec<u8>)],
) -> Vec<u8> {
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
fn static_webp_skips_the_animation_worker_and_animated_webp_does_not() {
    let dir = TestTempDir::new("xl-view-webp-probe");
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    let red = vec![255, 0, 0, 255];
    let blue = vec![0, 0, 255, 255];

    let mut plain = b"RIFF\0\0\0\0WEBP".to_vec();
    plain.extend_from_slice(&encode_vp8l_chunk(1, 1, &red));
    let riff_size = u32::try_from(plain.len() - 8).unwrap();
    plain[4..8].copy_from_slice(&riff_size.to_le_bytes());

    // The extended header without the animation flag, then the same image.
    let mut extended = plain[..12].to_vec();
    extended.extend_from_slice(b"VP8X\x0a\0\0\0\x10\0\0\0\0\0\0\0\0\0");
    extended.extend_from_slice(&plain[12..]);
    extended[4..8].copy_from_slice(&(riff_size + 18).to_le_bytes());

    let one_frame = build_animated_webp(1, 1, 0, &[(50, red.clone())]);
    let two_frames = build_animated_webp(1, 1, 0, &[(50, red), (50, blue)]);
    // One frame with the flag set is static, but only the decoder can tell.
    for (name, bytes, recorded, animated) in [
        ("plain.webp", &plain, false, false),
        ("extended.webp", &extended, false, false),
        ("one-frame.webp", &one_frame, true, false),
        ("two-frames.webp", &two_frames, true, true),
    ] {
        let path = dir.path().join(name);
        std::fs::write(&path, bytes).unwrap();
        let key = ImageKey::from_path(&path).unwrap();
        decode_file_for_key(&key, limits, None, &|| Rendition::Sdr).unwrap();
        assert_eq!(can_image_animate(&key), recorded, "{name}");
        let stream = AnimationStream::open_for_key(&key, limits).unwrap();
        assert_eq!(stream.is_some(), animated, "{name}");
    }

    // Too short to hold the chunk name or the flags, or an unknown first chunk.
    for len in [0, 12, 15, 20] {
        assert!(webp::may_be_animated(&extended[..len]), "{len} bytes");
    }
    let mut unknown = plain;
    unknown[12..16].copy_from_slice(b"JUNK");
    assert!(webp::may_be_animated(&unknown));
}

#[test]
fn jxl_animation_multi_frame_decodes_and_rewinds() {
    let path = fixture_path("jxl/animation.jxl");
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    let mut stream = AnimationStream::open_file(&path, limits)
        .unwrap()
        .expect("jxl/animation.jxl must open as animation");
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

/// The poster comes from `src/decode/jxl.rs`, and the frames from a decoder of their own.
#[test]
fn hdr_icc_animations_match_the_encoding_they_name() {
    use crate::color::SourceDynamicRange;

    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    let play = |name: &str, dynamic_range| {
        let path = fixture_path(name);
        let poster = crate::decode::decode_file(&path, limits).expect(name);
        let stream = AnimationStream::open_file(&path, limits).expect(name);
        let mut stream = stream.expect("an animation");
        let mut frames = Vec::new();
        while let Some(frame) = stream.next_frame().expect(name) {
            frames.push((frame.pixels, frame.source_peak_nits.to_bits()));
        }
        assert_eq!(frames.len(), 2, "{name}");

        let mut row = [0.0_f32; 12];
        let store = &poster.store;
        store
            .read_canonical_row_range_rgba_f32(0, 0, &mut row)
            .expect("poster row");
        let first = [0, 1, 2].map(|x| decode_rgba16f_pixel(&frames[0].0, 3, x, 0));
        assert_eq!(first.as_flattened(), row, "{name}");
        assert_eq!(poster.source_dynamic_range, dynamic_range, "{name}");
        assert!(poster.hdr_source, "{name}");
        (poster.metadata.color_encoding.clone(), frames)
    };
    // Lossless, so both files hold the same samples.
    for (icc, named, dynamic_range) in [
        (
            "hdr-animation-icc.jxl",
            "hdr-animation.jxl",
            SourceDynamicRange::Pq,
        ),
        (
            "hdr-animation-hlg-icc.jxl",
            "hdr-animation-hlg.jxl",
            SourceDynamicRange::Hlg,
        ),
    ] {
        assert_eq!(play(icc, dynamic_range), play(named, dynamic_range));
    }
}

#[test]
fn jxl_single_visible_frame_animation_reports_frame_count_one() {
    let path = fixture_path("jxl/animation-hidden-frame.jxl");
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    let mut stream = AnimationStream::open_file(&path, limits)
        .unwrap()
        .expect("jxl/animation-hidden-frame.jxl has an animation header");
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
    let mut stream = AnimationStream::open_memory(bytes, limits)
        .unwrap()
        .unwrap();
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
    let mut stream = AnimationStream::open_memory(bytes, limits)
        .unwrap()
        .unwrap();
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
    push_png_chunk(
        &mut out,
        *b"IDAT",
        &zlib_compress_adam7_rgba8(4, 2, &f0_raw),
    );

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
    let expected_grid = [[blue, red, green, blue], [blue, white, red, blue]];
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

    let still = crate::decode::decode_memory(&bytes, DecodeLimits::from_memory_ceiling_mib(64))
        .expect("static trailing EXIF");
    assert_eq!((still.width, still.height), (1, 2));
    assert!(still.store.coarse_pixels()[0] > 0.62);
    assert!(still.store.coarse_pixels()[5] > 0.91);

    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    let mut stream = AnimationStream::open_memory(bytes, limits)
        .unwrap()
        .unwrap();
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
    assert!(can_image_animate(&key));

    // Keep the decoded poster alive while unrelated decodes evict its hint.
    {
        // Isolate the eviction from concurrently running static-format tests.
        let mut cache = super::super::recorded_animatable_formats()
            .lock()
            .expect("format cache");
        let mut isolated = cache.clone();
        for index in 0..super::super::MAX_RECORDED_FORMAT_KEYS {
            let mut other = key.clone();
            other.normalized_path = dir.path().join(format!("other-{index}.jpg"));
            super::super::remember_format(&mut isolated, &other, false);
        }
        assert!(!isolated.iter().any(|(cached, _)| cached == &key));
        cache.retain(|(cached, _)| cached != &key);
    }
    assert!(can_image_animate(&key));
    let mut stream = AnimationStream::open_for_key(&key, limits)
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

#[test]
fn webp_conversion_fits_beside_the_frame_and_its_canvas() {
    const PIXELS: usize = 16 * 16;
    let frame = |color: [u8; 4]| (40, color.repeat(PIXELS));
    let bytes = build_animated_webp(16, 16, 1, &[frame([200; 4]), frame([90; 4])]);
    let play = |memory_ceiling_bytes| {
        let limits = DecodeLimits {
            memory_ceiling_bytes,
        };
        let mut stream = AnimationStream::open_memory(bytes.clone(), limits)
            .expect("open")
            .expect("animated");
        stream
            .next_frame()
            .map(|frame| frame.expect("frame").pixels)
    };
    // The frame, the canvas of `image-webp`, the output, and colors with alpha.
    let least = PIXELS * (4 + 4 + 8 + 16);
    assert!(play(least).expect("enough memory") == play(1 << 26).expect("room"));
    assert!(matches!(
        play(least - 1),
        Err(DecodeError::OutputMemoryLimit { .. })
    ));
}

// ---------------------------------------------------------------------------
// Phase 4b tests: animated AVIF (`.avis` / `msf1`)
// ---------------------------------------------------------------------------

// Compact lossless AV1 OBU temporal units (matching `decoders/tests.rs`).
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
// 4x4 8-bit 4:4:4 BT.709 sRGB full range: Y=200, U=128, V=128 (neutral gray).
const AV1_SDR_4X4_GRAY: &[u8] = &[
    18, 0, 10, 8, 56, 4, 125, 180, 4, 52, 6, 64, 50, 9, 16, 0, 0, 0, 15, 248, 142, 171, 73,
];
// 4x4 8-bit 4:4:4 BT.709 sRGB full range: pure Red / pure Green.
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

fn box_colr_nclx(primaries: u16, transfer: u16, matrix: u16, full_range: bool) -> Vec<u8> {
    let mut p = b"nclx".to_vec();
    p.extend_from_slice(&primaries.to_be_bytes());
    p.extend_from_slice(&transfer.to_be_bytes());
    p.extend_from_slice(&matrix.to_be_bytes());
    p.push(if full_range { 0x80 } else { 0x00 });
    mp4_box(*b"colr", &p)
}

fn box_mdcv(max_luminance_10000: u32) -> Vec<u8> {
    let mut p = vec![0_u8; 16];
    p.extend_from_slice(&max_luminance_10000.to_be_bytes());
    p.extend_from_slice(&0_u32.to_be_bytes());
    mp4_box(*b"mdcv", &p)
}

fn box_clli(max_cll: u16, max_fall: u16) -> Vec<u8> {
    let mut p = Vec::with_capacity(4);
    p.extend_from_slice(&max_cll.to_be_bytes());
    p.extend_from_slice(&max_fall.to_be_bytes());
    mp4_box(*b"clli", &p)
}

fn box_auxc_alpha() -> Vec<u8> {
    let mut p = b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha".to_vec();
    p.push(0);
    mp4_full_box(*b"auxC", 0, 0, &p)
}

fn box_av1c(high_bitdepth: bool, monochrome: bool) -> Vec<u8> {
    let b0 = 0x81_u8;
    let b1 = 0x00_u8;
    let mut b2 = 0x00_u8;
    if high_bitdepth {
        b2 |= 0x40;
    }
    if monochrome {
        b2 |= 0x10;
    }
    mp4_box(*b"av1C", &[b0, b1, b2, 0x00])
}

const IDENTITY_MATRIX: [i32; 9] = [0x0001_0000, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000];
const ROTATE_90_MATRIX: [i32; 9] = [0, 0x0001_0000, 0, -0x0001_0000, 0, 0, 0, 0, 0x4000_0000];
const ROTATE_180_MATRIX: [i32; 9] = [-0x0001_0000, 0, 0, 0, -0x0001_0000, 0, 0, 0, 0x4000_0000];
const FLIP_H_MATRIX: [i32; 9] = [-0x0001_0000, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000];

#[derive(Clone)]
struct AvisTestTrack<'a> {
    track_id: u32,
    handler: [u8; 4],
    width: u16,
    height: u16,
    timescale: u32,
    tkhd_duration: u32,
    matrix: [i32; 9],
    elst: Option<(u32, u32)>, // (flags, segment_duration)
    tref_auxl: Option<u32>,
    tref_prem: Option<u32>,
    av01_extra_boxes: Vec<Vec<u8>>,
    samples: Vec<(&'a [u8], u32)>, // (obu_bytes, stts_delta)
    ctts: Option<(u8, Vec<i32>)>,  // (version 0 or 1, offsets per sample)
    use_co64: bool,
    use_stz2_u8: bool,
}

impl<'a> AvisTestTrack<'a> {
    fn color(
        track_id: u32,
        width: u16,
        height: u16,
        timescale: u32,
        samples: Vec<(&'a [u8], u32)>,
    ) -> Self {
        Self {
            track_id,
            handler: *b"pict",
            width,
            height,
            timescale,
            tkhd_duration: 0,
            matrix: IDENTITY_MATRIX,
            elst: None,
            tref_auxl: None,
            tref_prem: None,
            av01_extra_boxes: vec![box_av1c(false, false)],
            samples,
            ctts: None,
            use_co64: false,
            use_stz2_u8: false,
        }
    }

    fn alpha(
        track_id: u32,
        target_track_id: u32,
        width: u16,
        height: u16,
        timescale: u32,
        samples: Vec<(&'a [u8], u32)>,
    ) -> Self {
        Self {
            track_id,
            handler: *b"auxv",
            width,
            height,
            timescale,
            tkhd_duration: 0,
            matrix: IDENTITY_MATRIX,
            elst: None,
            tref_auxl: Some(target_track_id),
            tref_prem: None,
            av01_extra_boxes: vec![box_av1c(false, true), box_auxc_alpha()],
            samples,
            ctts: None,
            use_co64: false,
            use_stz2_u8: false,
        }
    }
}

fn build_avis_trak(track: &AvisTestTrack<'_>, chunk_offsets: &[u64]) -> Vec<u8> {
    let mut tkhd_p = Vec::new();
    tkhd_p.extend_from_slice(&0_u32.to_be_bytes()); // creation
    tkhd_p.extend_from_slice(&0_u32.to_be_bytes()); // modification
    tkhd_p.extend_from_slice(&track.track_id.to_be_bytes());
    tkhd_p.extend_from_slice(&0_u32.to_be_bytes()); // reserved
    tkhd_p.extend_from_slice(&track.tkhd_duration.to_be_bytes());
    tkhd_p.extend_from_slice(&[0_u8; 8]); // reserved
    tkhd_p.extend_from_slice(&0_i16.to_be_bytes()); // layer
    tkhd_p.extend_from_slice(&0_i16.to_be_bytes()); // alt_group
    tkhd_p.extend_from_slice(&0_i16.to_be_bytes()); // volume
    tkhd_p.extend_from_slice(&0_u16.to_be_bytes()); // reserved
    for elem in track.matrix {
        tkhd_p.extend_from_slice(&elem.to_be_bytes());
    }
    tkhd_p.extend_from_slice(&(u32::from(track.width) << 16).to_be_bytes());
    tkhd_p.extend_from_slice(&(u32::from(track.height) << 16).to_be_bytes());
    let tkhd = mp4_full_box(*b"tkhd", 0, 3, &tkhd_p);

    let mut trak_body = tkhd;

    if track.tref_auxl.is_some() || track.tref_prem.is_some() {
        let mut tref_body = Vec::new();
        if let Some(target) = track.tref_auxl {
            tref_body.extend_from_slice(&mp4_box(*b"auxl", &target.to_be_bytes()));
        }
        if let Some(target) = track.tref_prem {
            tref_body.extend_from_slice(&mp4_box(*b"prem", &target.to_be_bytes()));
        }
        trak_body.extend_from_slice(&mp4_box(*b"tref", &tref_body));
    }

    if let Some((flags, seg_dur)) = track.elst {
        let mut elst_p = Vec::new();
        elst_p.extend_from_slice(&1_u32.to_be_bytes());
        elst_p.extend_from_slice(&seg_dur.to_be_bytes());
        elst_p.extend_from_slice(&0_i32.to_be_bytes()); // media_time = 0
        elst_p.extend_from_slice(&1_i16.to_be_bytes()); // rate = 1.0
        elst_p.extend_from_slice(&0_i16.to_be_bytes());
        let elst = mp4_full_box(*b"elst", 0, flags, &elst_p);
        trak_body.extend_from_slice(&mp4_box(*b"edts", &elst));
    }

    let mut mdhd_p = Vec::new();
    mdhd_p.extend_from_slice(&0_u32.to_be_bytes());
    mdhd_p.extend_from_slice(&0_u32.to_be_bytes());
    mdhd_p.extend_from_slice(&track.timescale.to_be_bytes());
    let total_dur: u32 = track.samples.iter().map(|(_, d)| *d).sum();
    mdhd_p.extend_from_slice(&total_dur.to_be_bytes());
    mdhd_p.extend_from_slice(&0_u32.to_be_bytes()); // lang + pre_defined
    let mdhd = mp4_full_box(*b"mdhd", 0, 0, &mdhd_p);

    let mut hdlr_p = Vec::new();
    hdlr_p.extend_from_slice(&0_u32.to_be_bytes());
    hdlr_p.extend_from_slice(&track.handler);
    hdlr_p.extend_from_slice(&[0_u8; 12]);
    hdlr_p.push(0);
    let hdlr = mp4_full_box(*b"hdlr", 0, 0, &hdlr_p);

    let stbl = build_avis_stbl(track, chunk_offsets);
    let minf = mp4_box(*b"minf", &stbl);
    let mut mdia_body = Vec::new();
    mdia_body.extend_from_slice(&mdhd);
    mdia_body.extend_from_slice(&hdlr);
    mdia_body.extend_from_slice(&minf);
    let mdia = mp4_box(*b"mdia", &mdia_body);
    trak_body.extend_from_slice(&mdia);
    mp4_box(*b"trak", &trak_body)
}

fn build_avis_stbl(track: &AvisTestTrack<'_>, chunk_offsets: &[u64]) -> Vec<u8> {
    let mut av01_p = vec![0_u8; 78];
    av01_p[6..8].copy_from_slice(&1_u16.to_be_bytes()); // data_reference_index
    av01_p[24..26].copy_from_slice(&track.width.to_be_bytes());
    av01_p[26..28].copy_from_slice(&track.height.to_be_bytes());
    av01_p[28..32].copy_from_slice(&0x0048_0000_u32.to_be_bytes());
    av01_p[32..36].copy_from_slice(&0x0048_0000_u32.to_be_bytes());
    av01_p[40..42].copy_from_slice(&1_u16.to_be_bytes());
    av01_p[74..76].copy_from_slice(&24_u16.to_be_bytes());
    av01_p[76..78].copy_from_slice(&(-1_i16).to_be_bytes());
    for extra in &track.av01_extra_boxes {
        av01_p.extend_from_slice(extra);
    }
    let av01 = mp4_box(*b"av01", &av01_p);
    let mut desc_payload = Vec::new();
    desc_payload.extend_from_slice(&1_u32.to_be_bytes());
    desc_payload.extend_from_slice(&av01);
    let sample_desc_box = mp4_full_box(*b"stsd", 0, 0, &desc_payload);

    let mut time_payload = Vec::new();
    time_payload.extend_from_slice(&u32::try_from(track.samples.len()).unwrap().to_be_bytes());
    for &(_, delta) in &track.samples {
        time_payload.extend_from_slice(&1_u32.to_be_bytes());
        time_payload.extend_from_slice(&delta.to_be_bytes());
    }
    let time_to_sample_box = mp4_full_box(*b"stts", 0, 0, &time_payload);

    let mut chunk_map_payload = Vec::new();
    if track.samples.is_empty() {
        chunk_map_payload.extend_from_slice(&0_u32.to_be_bytes());
    } else {
        chunk_map_payload.extend_from_slice(&1_u32.to_be_bytes());
        chunk_map_payload.extend_from_slice(&1_u32.to_be_bytes()); // first_chunk = 1
        chunk_map_payload.extend_from_slice(&1_u32.to_be_bytes()); // 1 sample per chunk
        chunk_map_payload.extend_from_slice(&1_u32.to_be_bytes()); // sample_desc_index = 1
    }
    let chunk_map_box = mp4_full_box(*b"stsc", 0, 0, &chunk_map_payload);

    let size_box = if track.use_stz2_u8 {
        let mut p = Vec::new();
        p.extend_from_slice(&[0, 0, 0, 8]); // field_size = 8
        p.extend_from_slice(&u32::try_from(track.samples.len()).unwrap().to_be_bytes());
        for &(data, _) in &track.samples {
            p.push(u8::try_from(data.len()).unwrap());
        }
        mp4_full_box(*b"stz2", 0, 0, &p)
    } else {
        let mut p = Vec::new();
        p.extend_from_slice(&0_u32.to_be_bytes()); // variable sizes
        p.extend_from_slice(&u32::try_from(track.samples.len()).unwrap().to_be_bytes());
        for &(data, _) in &track.samples {
            p.extend_from_slice(&u32::try_from(data.len()).unwrap().to_be_bytes());
        }
        mp4_full_box(*b"stsz", 0, 0, &p)
    };

    let offset_box = if track.use_co64 {
        let mut p = Vec::new();
        p.extend_from_slice(&u32::try_from(chunk_offsets.len()).unwrap().to_be_bytes());
        for &off in chunk_offsets {
            p.extend_from_slice(&off.to_be_bytes());
        }
        mp4_full_box(*b"co64", 0, 0, &p)
    } else {
        let mut p = Vec::new();
        p.extend_from_slice(&u32::try_from(chunk_offsets.len()).unwrap().to_be_bytes());
        for &off in chunk_offsets {
            p.extend_from_slice(&u32::try_from(off).unwrap().to_be_bytes());
        }
        mp4_full_box(*b"stco", 0, 0, &p)
    };

    let mut stbl_body = Vec::new();
    stbl_body.extend_from_slice(&sample_desc_box);
    stbl_body.extend_from_slice(&time_to_sample_box);
    if let Some((ver, offsets)) = &track.ctts {
        let mut ctts_p = Vec::new();
        ctts_p.extend_from_slice(&u32::try_from(offsets.len()).unwrap().to_be_bytes());
        for &off in offsets {
            ctts_p.extend_from_slice(&1_u32.to_be_bytes());
            if *ver == 0 {
                ctts_p.extend_from_slice(&u32::try_from(off).unwrap().to_be_bytes());
            } else {
                ctts_p.extend_from_slice(&off.to_be_bytes());
            }
        }
        stbl_body.extend_from_slice(&mp4_full_box(*b"ctts", *ver, 0, &ctts_p));
    }
    stbl_body.extend_from_slice(&chunk_map_box);
    stbl_body.extend_from_slice(&size_box);
    stbl_body.extend_from_slice(&offset_box);
    mp4_box(*b"stbl", &stbl_body)
}

fn build_avis(tracks: &[AvisTestTrack<'_>], extra_top_boxes: &[Vec<u8>]) -> Vec<u8> {
    let ftyp = mp4_box(*b"ftyp", b"avis\0\0\0\0msf1miafavifavis");
    let mut mdat_payload = Vec::new();
    let mut rel_offsets: Vec<Vec<u64>> = Vec::with_capacity(tracks.len());
    for track in tracks {
        let mut offs = Vec::with_capacity(track.samples.len());
        for &(data, _) in &track.samples {
            offs.push(u64::try_from(mdat_payload.len()).unwrap());
            mdat_payload.extend_from_slice(data);
        }
        rel_offsets.push(offs);
    }

    // Two-pass build so chunk offsets point accurately into `mdat` after `moov`.
    let build_moov = |base: u64| -> Vec<u8> {
        let mut moov_body = Vec::new();
        for (track, rels) in tracks.iter().zip(&rel_offsets) {
            let abs: Vec<u64> = rels.iter().map(|&r| base + r).collect();
            moov_body.extend_from_slice(&build_avis_trak(track, &abs));
        }
        mp4_box(*b"moov", &moov_body)
    };

    let extra_len: usize = extra_top_boxes.iter().map(Vec::len).sum();
    let dummy_moov = build_moov(0);
    let mdat_data_start = u64::try_from(ftyp.len() + extra_len + dummy_moov.len() + 8).unwrap();
    let final_moov = build_moov(mdat_data_start);
    assert_eq!(final_moov.len(), dummy_moov.len());

    let mut out = ftyp;
    for extra in extra_top_boxes {
        out.extend_from_slice(extra);
    }
    out.extend_from_slice(&final_moov);
    out.extend_from_slice(&mp4_box(*b"mdat", &mdat_payload));
    out
}

fn build_minimal_still_avif_meta(item_data: &[u8], width: u32, height: u32) -> (Vec<u8>, Vec<u8>) {
    let pitm = mp4_full_box(*b"pitm", 0, 0, &1_u16.to_be_bytes());
    let mut infe_p = Vec::new();
    infe_p.extend_from_slice(&1_u16.to_be_bytes());
    infe_p.extend_from_slice(&0_u16.to_be_bytes());
    infe_p.extend_from_slice(b"av01");
    infe_p.push(0);
    let infe = mp4_full_box(*b"infe", 2, 0, &infe_p);
    let mut iinf_p = 1_u16.to_be_bytes().to_vec();
    iinf_p.extend_from_slice(&infe);
    let iinf = mp4_full_box(*b"iinf", 0, 0, &iinf_p);

    let mut ispe_p = Vec::new();
    ispe_p.extend_from_slice(&width.to_be_bytes());
    ispe_p.extend_from_slice(&height.to_be_bytes());
    let ispe = mp4_full_box(*b"ispe", 0, 0, &ispe_p);
    let ipco = mp4_box(*b"ipco", &ispe);
    let mut ipma_p = Vec::new();
    ipma_p.extend_from_slice(&1_u32.to_be_bytes());
    ipma_p.extend_from_slice(&1_u16.to_be_bytes());
    ipma_p.push(1);
    ipma_p.push(1);
    let ipma = mp4_full_box(*b"ipma", 0, 0, &ipma_p);
    let mut iprp_body = ipco;
    iprp_body.extend_from_slice(&ipma);
    let iprp = mp4_box(*b"iprp", &iprp_body);

    // Store item bytes inline inside `idat` (construction_method = 1) so offsets stay independent.
    let idat = mp4_box(*b"idat", item_data);
    let mut iloc_p = Vec::new();
    iloc_p.push(0x44); // offset_size = 4, length_size = 4
    iloc_p.push(0x00); // base_offset_size = 0, index_size = 0
    iloc_p.extend_from_slice(&1_u16.to_be_bytes()); // item_count = 1
    iloc_p.extend_from_slice(&1_u16.to_be_bytes()); // item_id = 1
    iloc_p.extend_from_slice(&1_u16.to_be_bytes()); // construction_method = 1 (idat)
    iloc_p.extend_from_slice(&0_u16.to_be_bytes()); // data_ref_index = 0
    iloc_p.extend_from_slice(&1_u16.to_be_bytes()); // extent_count = 1
    iloc_p.extend_from_slice(&0_u32.to_be_bytes()); // offset = 0
    iloc_p.extend_from_slice(&u32::try_from(item_data.len()).unwrap().to_be_bytes());
    let iloc = mp4_full_box(*b"iloc", 1, 0, &iloc_p);

    let mut meta_body = Vec::new();
    meta_body.extend_from_slice(&pitm);
    meta_body.extend_from_slice(&iinf);
    meta_body.extend_from_slice(&iprp);
    meta_body.extend_from_slice(&iloc);
    meta_body.extend_from_slice(&idat);
    let meta = mp4_full_box(*b"meta", 0, 0, &meta_body);
    let ftyp = mp4_box(*b"ftyp", b"avif\0\0\0\0mif1miafavif");
    let mut full = ftyp;
    full.extend_from_slice(&meta);
    (meta, full)
}

#[test]
fn avis_multiframe_stts_timing_elst_loops_co64_stz2_and_rewind() {
    // 3-frame 4x4 AVIS using co64 + stz2(8-bit) and variable stts deltas:
    // 5 ms (clamped to 10 ms floor), 16 ms (~60 fps preserved), 40 ms.
    let mut track = AvisTestTrack::color(
        1,
        4,
        4,
        1_000,
        vec![
            (AV1_TILE_4X4_RED, 5),
            (AV1_TILE_4X4_GREEN, 16),
            (AV1_SDR_4X4_GRAY, 40),
        ],
    );
    track.tkhd_duration = 122; // 2x elst segment_duration (61) -> 2 total plays.
    track.elst = Some((1, 61));
    track.use_co64 = true;
    track.use_stz2_u8 = true;

    let bytes = build_avis(&[track], &[]);
    let limits = DecodeLimits::from_memory_ceiling_mib(64);

    // Pure-moov `.avis` without `meta`/`pitm` must still decode statically to frame 0!
    let static_img = crate::decode::decode_memory(&bytes, limits)
        .expect("static decode must fall back cleanly to moov frame 0");
    assert_eq!((static_img.width, static_img.height), (4, 4));

    let mut stream = AnimationStream::open_memory(bytes, limits)
        .unwrap()
        .expect("3-frame AVIS must open as animation");
    assert_eq!(stream.info().source_width, 4);
    assert_eq!(stream.info().source_height, 4);
    assert_eq!(stream.info().frame_count, Some(3));
    assert_eq!(stream.info().loop_policy, LoopPolicy::TotalPlays(2));
    assert!(!stream.info().first_frame_differs_from_static);

    let exp_red = expected_srgb_to_bt2020_premul([255, 0, 0, 255]);
    let exp_green = expected_srgb_to_bt2020_premul([0, 255, 0, 255]);
    let exp_gray = expected_srgb_to_bt2020_premul([200, 200, 200, 255]);

    let fr0 = stream.next_frame().unwrap().unwrap();
    assert_eq!(fr0.index, 0);
    assert_eq!(fr0.delay, MIN_FRAME_DELAY);
    assert_rgba_approx(decode_rgba16f_pixel(&fr0.pixels, 4, 0, 0), exp_red, 0.02);

    let fr1 = stream.next_frame().unwrap().unwrap();
    assert_eq!(fr1.index, 1);
    assert_eq!(fr1.delay, Duration::from_millis(16));
    assert_rgba_approx(decode_rgba16f_pixel(&fr1.pixels, 4, 0, 0), exp_green, 0.02);

    let fr2 = stream.next_frame().unwrap().unwrap();
    assert_eq!(fr2.index, 2);
    assert_eq!(fr2.delay, Duration::from_millis(40));
    assert_rgba_approx(decode_rgba16f_pixel(&fr2.pixels, 4, 0, 0), exp_gray, 0.02);

    assert!(stream.next_frame().unwrap().is_none());
    assert_eq!(stream.discovered_frame_count(), Some(3));

    // Rewind resets dav1d and replays frame 0 identically.
    stream.rewind().unwrap();
    let fr0_again = stream.next_frame().unwrap().unwrap();
    assert_eq!(fr0_again.index, 0);
    assert_eq!(fr0_again.delay, fr0.delay);
    assert_eq!(fr0_again.pixels, fr0.pixels);
}

#[test]
fn avis_frame_threading_keeps_frames_order_and_errors() {
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    let colors = [
        (AV1_TILE_4X4_RED, [255, 0, 0, 255]),
        (AV1_TILE_4X4_GREEN, [0, 255, 0, 255]),
        (AV1_SDR_4X4_GRAY, [200, 200, 200, 255]),
    ];
    let open = |samples: Vec<(&'static [u8], u32)>| {
        let track = AvisTestTrack::color(1, 4, 4, 1_000, samples);
        AnimationStream::open_memory(build_avis(&[track], &[]), limits)
            .unwrap()
            .unwrap()
    };
    let assert_frames = |stream: &mut AnimationStream, count: usize| {
        for index in 0..count {
            let frame = stream.next_frame().unwrap().expect("frame was dropped");
            assert_eq!(usize::try_from(frame.index).unwrap(), index);
            assert_eq!(frame.delay, Duration::from_millis(20 + index as u64));
            let expected = expected_srgb_to_bt2020_premul(colors[index % 3].1);
            let pixel = decode_rgba16f_pixel(&frame.pixels, 4, 0, 0);
            assert_rgba_approx(pixel, expected, 0.02);
        }
    };
    let samples = |count: usize| -> Vec<(&'static [u8], u32)> {
        (0..count)
            .map(|i| (colors[i % 3].0, 20 + u32::try_from(i).unwrap()))
            .collect()
    };

    // Every frame arrives, also after a rewind with frames in flight.
    for count in 2..=8 {
        let mut stream = open(samples(count));
        for rewind_after in [1, count] {
            assert_frames(&mut stream, rewind_after);
            stream.rewind().unwrap();
        }
        assert_frames(&mut stream, count);
        assert!(stream.next_frame().unwrap().is_none());
    }

    // The frames before a broken sample arrive before its error.
    for good in 1..=4 {
        let mut broken = samples(good);
        broken.push((&[0xFF; 14], 20));
        broken.extend(samples(2));
        let mut stream = open(broken);
        assert_frames(&mut stream, good);
        assert!(stream.next_frame().is_err());
    }
}

#[test]
fn avis_ctts_v0_and_v1_reorder_presentation_frames_and_durations() {
    // Decode order: [RED (DTS=0), GREEN (DTS=40), GRAY (DTS=80)].
    // ctts v1 signed offsets: [+50, -40, +40] -> PTS = [50, 0, 120].
    // Expected presentation order: GREEN (PTS=0, dur=50), RED (PTS=50, dur=70), GRAY (PTS=120, dur=40).
    let mut track_v1 = AvisTestTrack::color(
        1,
        4,
        4,
        1_000,
        vec![
            (AV1_TILE_4X4_RED, 40),
            (AV1_TILE_4X4_GREEN, 40),
            (AV1_SDR_4X4_GRAY, 40),
        ],
    );
    track_v1.ctts = Some((1, vec![50, -40, 40]));

    let bytes_v1 = build_avis(&[track_v1], &[]);
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    let exp_red = expected_srgb_to_bt2020_premul([255, 0, 0, 255]);
    let exp_green = expected_srgb_to_bt2020_premul([0, 255, 0, 255]);
    let exp_gray = expected_srgb_to_bt2020_premul([200, 200, 200, 255]);

    // Static fallback must also decode presentation-order frame 0 (GREEN), not decode-order frame 0 (RED).
    let static_img = crate::decode::decode_memory(&bytes_v1, limits).unwrap();
    let static_px = &static_img.store.coarse_pixels()[0..4];
    assert!(
        static_px[1] > static_px[0] * 2.0,
        "expected static moov fallback to decode presentation-order frame 0 (GREEN), got {static_px:?}"
    );

    let mut stream = AnimationStream::open_memory(bytes_v1, limits)
        .unwrap()
        .unwrap();
    assert_eq!(stream.info().loop_policy, LoopPolicy::Infinite);

    let fr0 = stream.next_frame().unwrap().unwrap();
    assert_eq!(fr0.delay, Duration::from_millis(50));
    assert_rgba_approx(decode_rgba16f_pixel(&fr0.pixels, 4, 0, 0), exp_green, 0.02);

    let fr1 = stream.next_frame().unwrap().unwrap();
    assert_eq!(fr1.delay, Duration::from_millis(70));
    assert_rgba_approx(decode_rgba16f_pixel(&fr1.pixels, 4, 0, 0), exp_red, 0.02);

    let fr2 = stream.next_frame().unwrap().unwrap();
    assert_eq!(fr2.delay, Duration::from_millis(40));
    assert_rgba_approx(decode_rgba16f_pixel(&fr2.pixels, 4, 0, 0), exp_gray, 0.02);

    assert!(stream.next_frame().unwrap().is_none());

    // ctts v0 unsigned offsets: [100, 0, 60] with DTS [0, 40, 80] -> PTS [100, 40, 140].
    // Presentation order: GREEN (40, dur 60), RED (100, dur 40), GRAY (140, dur 40).
    let mut track_v0 = AvisTestTrack::color(
        1,
        4,
        4,
        1_000,
        vec![
            (AV1_TILE_4X4_RED, 40),
            (AV1_TILE_4X4_GREEN, 40),
            (AV1_SDR_4X4_GRAY, 40),
        ],
    );
    track_v0.ctts = Some((0, vec![100, 0, 60]));
    let bytes_v0 = build_avis(&[track_v0], &[]);
    let mut stream_v0 = AnimationStream::open_memory(bytes_v0, limits)
        .unwrap()
        .unwrap();
    let g0 = stream_v0.next_frame().unwrap().unwrap();
    assert_eq!(g0.delay, Duration::from_millis(60));
    assert_rgba_approx(decode_rgba16f_pixel(&g0.pixels, 4, 0, 0), exp_green, 0.02);
    let r1 = stream_v0.next_frame().unwrap().unwrap();
    assert_eq!(r1.delay, Duration::from_millis(40));
    assert_rgba_approx(decode_rgba16f_pixel(&r1.pixels, 4, 0, 0), exp_red, 0.02);
}

#[test]
fn avis_tkhd_rotation_and_mirror_orient_frames_accurately() {
    // 4x2 quadrants: TL=(0,0)=Red, TR=(3,0)=Green, BL=(0,1)=Blue, BR=(3,1)=White.
    let exp_red = expected_srgb_to_bt2020_premul([255, 0, 0, 255]);
    let exp_green = expected_srgb_to_bt2020_premul([0, 255, 0, 255]);
    let exp_blue = expected_srgb_to_bt2020_premul([0, 0, 255, 255]);
    let exp_white = expected_srgb_to_bt2020_premul([255, 255, 255, 255]);
    let limits = DecodeLimits::from_memory_ceiling_mib(64);

    // 1. 90 CW -> 2x4: (1,0)=Red, (1,3)=Green, (0,0)=Blue, (0,3)=White.
    let mut rot90 = AvisTestTrack::color(
        1,
        4,
        2,
        1_000,
        vec![(AV1_QUADRANTS_4X2, 30), (AV1_QUADRANTS_4X2, 30)],
    );
    rot90.matrix = ROTATE_90_MATRIX;
    let bytes90 = build_avis(&[rot90], &[]);
    let mut stream90 = AnimationStream::open_memory(bytes90, limits)
        .unwrap()
        .unwrap();
    assert_eq!(
        (stream90.info().source_width, stream90.info().source_height),
        (2, 4)
    );
    let fr = stream90.next_frame().unwrap().unwrap();
    assert_rgba_approx(decode_rgba16f_pixel(&fr.pixels, 2, 1, 0), exp_red, 0.02);
    assert_rgba_approx(decode_rgba16f_pixel(&fr.pixels, 2, 1, 3), exp_green, 0.02);
    assert_rgba_approx(decode_rgba16f_pixel(&fr.pixels, 2, 0, 0), exp_blue, 0.02);
    assert_rgba_approx(decode_rgba16f_pixel(&fr.pixels, 2, 0, 3), exp_white, 0.02);

    // 2. 180 -> 4x2: (3,1)=Red, (0,1)=Green, (3,0)=Blue, (0,0)=White.
    let mut rot180 = AvisTestTrack::color(
        1,
        4,
        2,
        1_000,
        vec![(AV1_QUADRANTS_4X2, 30), (AV1_QUADRANTS_4X2, 30)],
    );
    rot180.matrix = ROTATE_180_MATRIX;
    let mut stream180 = AnimationStream::open_memory(build_avis(&[rot180], &[]), limits)
        .unwrap()
        .unwrap();
    let fr180 = stream180.next_frame().unwrap().unwrap();
    assert_rgba_approx(decode_rgba16f_pixel(&fr180.pixels, 4, 3, 1), exp_red, 0.02);
    assert_rgba_approx(
        decode_rgba16f_pixel(&fr180.pixels, 4, 0, 0),
        exp_white,
        0.02,
    );

    // 3. Horizontal mirror -> 4x2: (3,0)=Red, (0,0)=Green, (3,1)=Blue, (0,1)=White.
    let mut flip_h = AvisTestTrack::color(
        1,
        4,
        2,
        1_000,
        vec![(AV1_QUADRANTS_4X2, 30), (AV1_QUADRANTS_4X2, 30)],
    );
    flip_h.matrix = FLIP_H_MATRIX;
    let mut stream_flip = AnimationStream::open_memory(build_avis(&[flip_h], &[]), limits)
        .unwrap()
        .unwrap();
    let fr_flip = stream_flip.next_frame().unwrap().unwrap();
    assert_rgba_approx(
        decode_rgba16f_pixel(&fr_flip.pixels, 4, 3, 0),
        exp_red,
        0.02,
    );
    assert_rgba_approx(
        decode_rgba16f_pixel(&fr_flip.pixels, 4, 0, 0),
        exp_green,
        0.02,
    );
}

#[test]
fn avis_auxl_alpha_track_decodes_straight_and_premultiplied_with_pts_pairing() {
    // 2-frame 4x2 color + paired `auxl` alpha track with `ctts` reordering on both tracks
    // and different timescales (color 1000 vs alpha 2000) to prove PTS-based pairing.
    let mut color = AvisTestTrack::color(
        1,
        4,
        2,
        1_000,
        vec![(AV1_QUADRANTS_4X2, 40), (AV1_QUADRANTS_4X2, 40)],
    );
    color.ctts = Some((1, vec![40, -40])); // PTS = [40, 0]

    let mut alpha = AvisTestTrack::alpha(
        2,
        1,
        4,
        2,
        2_000,
        vec![(AV1_ALPHA_4X2_HALF, 80), (AV1_ALPHA_4X2_HALF, 80)],
    );
    alpha.ctts = Some((1, vec![80, -80])); // PTS = [80, 0] (in timescale 2000 == [40, 0] in 1000!)
    alpha.av01_extra_boxes.push(box_colr_nclx(2, 2, 2, true));

    let bytes = build_avis(&[color, alpha], &[]);
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    let mut stream = AnimationStream::open_memory(bytes, limits)
        .unwrap()
        .unwrap();

    let exp_tl = expected_srgb_to_bt2020_premul([255, 0, 0, 128]);
    let exp_br = expected_srgb_to_bt2020_premul([255, 255, 255, 128]);

    let fr0 = stream.next_frame().unwrap().unwrap();
    assert_rgba_approx(decode_rgba16f_pixel(&fr0.pixels, 4, 0, 0), exp_tl, 0.02);
    assert_rgba_approx(decode_rgba16f_pixel(&fr0.pixels, 4, 3, 1), exp_br, 0.02);

    let fr1 = stream.next_frame().unwrap().unwrap();
    assert_rgba_approx(decode_rgba16f_pixel(&fr1.pixels, 4, 0, 0), exp_tl, 0.02);
    assert!(stream.next_frame().unwrap().is_none());

    // Premultiplied (`tref` -> `prem`) alpha track: Y=128 (sRGB ~0.502), A=128 (~0.502)
    // unpremultiplies to 1.0 before sRGB EOTF, then premultiplies in linear BT.2020 to ~0.502!
    let mut prem_color = AvisTestTrack::color(
        1,
        4,
        2,
        1_000,
        vec![(AV1_ALPHA_4X2_HALF, 40), (AV1_ALPHA_4X2_HALF, 40)],
    );
    prem_color.tref_prem = Some(2);
    let prem_alpha = AvisTestTrack::alpha(
        2,
        1,
        4,
        2,
        1_000,
        vec![(AV1_ALPHA_4X2_HALF, 40), (AV1_ALPHA_4X2_HALF, 40)],
    );
    let mut prem_stream =
        AnimationStream::open_memory(build_avis(&[prem_color, prem_alpha], &[]), limits)
            .unwrap()
            .unwrap();
    let pfr0 = prem_stream.next_frame().unwrap().unwrap();
    let px = decode_rgba16f_pixel(&pfr0.pixels, 4, 0, 0);
    assert_rgba_approx(px, [128.0 / 255.0; 4], 0.02);
}

#[test]
fn avis_10bit_pq_and_hlg_preserve_hdr_linear_bt2020_and_monotonic_peak() {
    let limits = DecodeLimits::from_memory_ceiling_mib(64);

    // PQ sequence: Frame 0 = full-range Y=768 (~1242 nits, ~6.12 linear),
    // Frame 1 = limited-range Y=768 (~2033 nits, ~10.01 linear, brighter!),
    // Frame 2 = full-range Y=768 (dimmer than Frame 1, but `source_peak_nits` stays monotonic).
    let mut pq_track = AvisTestTrack::color(
        1,
        4,
        4,
        60,
        vec![
            (AV1_PQ_10BIT_FULL, 1),
            (AV1_PQ_10BIT_LIM, 1),
            (AV1_PQ_10BIT_FULL, 1),
        ],
    );
    pq_track.av01_extra_boxes = vec![
        box_av1c(true, false),
        box_mdcv(40_000_000), // 4000 nits
        box_clli(2000, 500),
    ];
    let mut pq_stream = AnimationStream::open_memory(build_avis(&[pq_track], &[]), limits)
        .unwrap()
        .unwrap();

    let exp_full_lin = pq_eotf(768.0 / 1023.0) * (PQ_PEAK_NITS / HDR_REFERENCE_WHITE_NITS);
    let exp_lim_lin = pq_eotf((768.0 - 64.0) / 876.0) * (PQ_PEAK_NITS / HDR_REFERENCE_WHITE_NITS);
    assert!(exp_full_lin > 1.0 && exp_lim_lin > exp_full_lin);

    let fr0 = pq_stream.next_frame().unwrap().unwrap();
    assert!(fr0.delay >= Duration::from_millis(16) && fr0.delay <= Duration::from_millis(17));
    assert_rgba_approx(
        decode_rgba16f_pixel(&fr0.pixels, 4, 0, 0),
        [exp_full_lin, exp_full_lin, exp_full_lin, 1.0],
        0.15,
    );
    assert!(fr0.source_peak_nits > HDR_REFERENCE_WHITE_NITS * 4.0);

    let fr1 = pq_stream.next_frame().unwrap().unwrap();
    assert_rgba_approx(
        decode_rgba16f_pixel(&fr1.pixels, 4, 0, 0),
        [exp_lim_lin, exp_lim_lin, exp_lim_lin, 1.0],
        0.2,
    );
    assert!(fr1.source_peak_nits > fr0.source_peak_nits);

    let fr2 = pq_stream.next_frame().unwrap().unwrap();
    assert!(
        fr2.source_peak_nits >= fr1.source_peak_nits,
        "source_peak_nits must remain monotonic across frames"
    );

    // 10-bit HLG sequence with 1000-nit `mdcv`.
    let mut hlg_track = AvisTestTrack::color(
        1,
        4,
        4,
        100,
        vec![(AV1_HLG_10BIT_FULL, 1), (AV1_HLG_10BIT_FULL, 1)],
    );
    hlg_track.av01_extra_boxes = vec![
        box_av1c(true, false),
        box_colr_nclx(9, 18, 9, true),
        box_mdcv(10_000_000), // 1000 nits
    ];
    let mut hlg_stream = AnimationStream::open_memory(build_avis(&[hlg_track], &[]), limits)
        .unwrap()
        .unwrap();
    let h0 = hlg_stream.next_frame().unwrap().unwrap();
    assert_eq!(h0.delay, MIN_FRAME_DELAY); // 1/100 s == 10 ms preserved
    let h0_px = decode_rgba16f_pixel(&h0.pixels, 4, 0, 0);
    let hlg_scene = hlg_inverse_oetf(800.0 / 1023.0);
    let exp_hlg_lin =
        hlg_scene.powf(hlg_system_gamma(1_000.0)) * (1_000.0 / HDR_REFERENCE_WHITE_NITS);
    assert!(exp_hlg_lin > 1.0);
    assert_rgba_approx(h0_px, [exp_hlg_lin, exp_hlg_lin, exp_hlg_lin, 1.0], 0.02);
    assert!(h0.source_peak_nits > HDR_REFERENCE_WHITE_NITS);
}

#[test]
fn avis_static_pitm_alongside_moov_and_static_avif_fast_skip() {
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    let (meta_box, static_avif_bytes) = build_minimal_still_avif_meta(AV1_TILE_4X4_RED, 4, 4);

    // 1. Static single-frame `.avif` (no `moov`) exits immediately with `Ok(None)`
    // and is marked non-animatable after `decode_file_for_key`.
    let dir = TestTempDir::new("xl-view-static-avif-probe");
    let static_path = dir.path().join("still.avif");
    std::fs::write(&static_path, &static_avif_bytes).unwrap();
    let key = ImageKey::from_path(&static_path).unwrap();
    let _still = decode_file_for_key(&key, limits, None, &|| Rendition::Hdr).unwrap();
    assert!(
        !can_image_animate(&key),
        "static single-frame AVIF without moov must skip animation worker"
    );
    assert!(
        AnimationStream::open_file(&static_path, limits)
            .unwrap()
            .is_none()
    );
    assert!(
        AnimationStream::open_memory(static_avif_bytes, limits)
            .unwrap()
            .is_none()
    );

    // 2. Hybrid `.avis` with BOTH `meta`/`pitm` (RED) AND `moov` sequence (GREEN, GRAY).
    let track = AvisTestTrack::color(
        1,
        4,
        4,
        1_000,
        vec![(AV1_TILE_4X4_GREEN, 30), (AV1_SDR_4X4_GRAY, 30)],
    );
    let hybrid = build_avis(&[track], &[meta_box]);
    let still_hybrid = crate::decode::decode_memory(&hybrid, limits).unwrap();
    // Static decode displays the `pitm` RED poster.
    let poster = &still_hybrid.store.coarse_pixels()[0..4];
    assert!(
        poster[0] > poster[1] * 2.0,
        "expected RED pitm poster, got {poster:?}"
    );

    let mut stream = AnimationStream::open_memory(hybrid, limits)
        .unwrap()
        .expect("hybrid AVIS with meta+moov must animate");
    assert!(stream.info().first_frame_differs_from_static);
    let fr0 = stream.next_frame().unwrap().unwrap();
    assert_rgba_approx(
        decode_rgba16f_pixel(&fr0.pixels, 4, 0, 0),
        expected_srgb_to_bt2020_premul([0, 255, 0, 255]),
        0.02,
    );
}

#[test]
fn avis_single_frame_elst_once_and_mismatched_alpha_guards() {
    let limits = DecodeLimits::from_memory_ceiling_mib(64);

    // 1. 1-sample `.avis` settles cleanly to static (`Ok(None)`), while static decode succeeds.
    let one_frame = build_avis(
        &[AvisTestTrack::color(
            1,
            4,
            4,
            1_000,
            vec![(AV1_TILE_4X4_RED, 40)],
        )],
        &[],
    );
    assert!(
        AnimationStream::open_memory(one_frame.clone(), limits)
            .unwrap()
            .is_none()
    );
    let static_one = crate::decode::decode_memory(&one_frame, limits).unwrap();
    assert_eq!((static_one.width, static_one.height), (4, 4));

    // 2. 0-sample `.avis` settles cleanly to static (`Ok(None)`).
    let zero_frames = build_avis(&[AvisTestTrack::color(1, 4, 4, 1_000, vec![])], &[]);
    assert!(
        AnimationStream::open_memory(zero_frames, limits)
            .unwrap()
            .is_none()
    );

    // 3. `elst` flags=0 (non-repeating) -> LoopPolicy::TotalPlays(1).
    let mut once_track = AvisTestTrack::color(
        1,
        4,
        4,
        1_000,
        vec![(AV1_TILE_4X4_RED, 40), (AV1_TILE_4X4_GREEN, 40)],
    );
    once_track.elst = Some((0, 80));
    once_track.tkhd_duration = 80;
    let once_stream = AnimationStream::open_memory(build_avis(&[once_track], &[]), limits)
        .unwrap()
        .unwrap();
    assert_eq!(once_stream.info().loop_policy, LoopPolicy::TotalPlays(1));

    // 4. Mismatched alpha/color track sample counts must fail.
    let color_2 = AvisTestTrack::color(
        1,
        4,
        2,
        1_000,
        vec![(AV1_QUADRANTS_4X2, 40), (AV1_QUADRANTS_4X2, 40)],
    );
    let alpha_1 = AvisTestTrack::alpha(2, 1, 4, 2, 1_000, vec![(AV1_ALPHA_4X2_HALF, 40)]);
    let mismatched = build_avis(&[color_2, alpha_1], &[]);
    assert!(AnimationStream::open_memory(mismatched, limits).is_err());
}

fn build_crafted_avis_stbl(stbl_children: &[Vec<u8>]) -> Vec<u8> {
    let ftyp = mp4_box(*b"ftyp", b"avis\0\0\0\0msf1avis");
    let mut tkhd_p = vec![0_u8; 80];
    tkhd_p[8..12].copy_from_slice(&1_u32.to_be_bytes());
    tkhd_p[36..40].copy_from_slice(&0x0001_0000_u32.to_be_bytes());
    tkhd_p[52..56].copy_from_slice(&0x0001_0000_u32.to_be_bytes());
    tkhd_p[68..72].copy_from_slice(&0x4000_0000_u32.to_be_bytes());
    let tkhd = mp4_full_box(*b"tkhd", 0, 3, &tkhd_p);

    let mut mdhd_p = vec![0_u8; 20];
    mdhd_p[8..12].copy_from_slice(&1_000_u32.to_be_bytes());
    let mdhd = mp4_full_box(*b"mdhd", 0, 0, &mdhd_p);

    let mut hdlr_p = vec![0_u8; 21];
    hdlr_p[4..8].copy_from_slice(b"pict");
    let hdlr = mp4_full_box(*b"hdlr", 0, 0, &hdlr_p);

    let mut av01_p = vec![0_u8; 78];
    av01_p[24..26].copy_from_slice(&4_u16.to_be_bytes());
    av01_p[26..28].copy_from_slice(&4_u16.to_be_bytes());
    let mut desc_p = 1_u32.to_be_bytes().to_vec();
    desc_p.extend_from_slice(&mp4_box(*b"av01", &av01_p));
    let sample_desc = mp4_full_box(*b"stsd", 0, 0, &desc_p);

    let mut stbl_body = sample_desc;
    for b in stbl_children {
        stbl_body.extend_from_slice(b);
    }
    let minf = mp4_box(*b"minf", &mp4_box(*b"stbl", &stbl_body));
    let mut mdia_body = mdhd;
    mdia_body.extend_from_slice(&hdlr);
    mdia_body.extend_from_slice(&minf);
    let mut trak_body = tkhd;
    trak_body.extend_from_slice(&mp4_box(*b"mdia", &mdia_body));
    let moov = mp4_box(*b"moov", &mp4_box(*b"trak", &trak_body));
    let mut out = ftyp;
    out.extend_from_slice(&moov);
    out
}

#[test]
fn avis_malformed_dos_tables_reject_without_oom() {
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    let ok_time_table = mp4_full_box(*b"stts", 0, 0, &[0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 40]);
    let ok_chunk_map = mp4_full_box(
        *b"stsc",
        0,
        0,
        &[0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 1],
    );
    let ok_size_table = mp4_full_box(*b"stsz", 0, 0, &[0, 0, 0, 8, 0, 0, 0, 2]);
    let ok_offset_table = mp4_full_box(*b"stco", 0, 0, &[0, 0, 0, 1, 0, 0, 0, 0]);

    // 1. Inflated `stsz` sample count (u32::MAX) must fail cleanly without OOM.
    let bomb_sizes = mp4_full_box(*b"stsz", 0, 0, &[0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF]);
    assert!(
        AnimationStream::open_memory(
            build_crafted_avis_stbl(&[
                ok_time_table.clone(),
                ok_chunk_map.clone(),
                bomb_sizes,
                ok_offset_table.clone(),
            ]),
            limits,
        )
        .is_err()
    );

    // 2. Inflated `stts` cumulative sample_count (u32::MAX in 1 entry) must fail cleanly.
    let bomb_times = mp4_full_box(
        *b"stts",
        0,
        0,
        &[0, 0, 0, 1, 0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 40],
    );
    assert!(
        AnimationStream::open_memory(
            build_crafted_avis_stbl(&[
                bomb_times,
                ok_chunk_map.clone(),
                ok_size_table.clone(),
                ok_offset_table.clone(),
            ]),
            limits,
        )
        .is_err()
    );

    // 3. Inflated `stsc` entry count on tiny buffer must fail cleanly.
    let bomb_chunks = mp4_full_box(*b"stsc", 0, 0, &[0x00, 0x03, 0x00, 0x00]);
    assert!(
        AnimationStream::open_memory(
            build_crafted_avis_stbl(&[
                ok_time_table.clone(),
                bomb_chunks,
                ok_size_table.clone(),
                ok_offset_table,
            ]),
            limits,
        )
        .is_err()
    );

    // 4. Truncated `stco` and out-of-bounds `co64` offset must fail cleanly.
    let trunc_offsets = mp4_full_box(*b"stco", 0, 0, &[0, 0, 0, 10, 0, 0, 0, 0]);
    assert!(
        AnimationStream::open_memory(
            build_crafted_avis_stbl(&[
                ok_time_table.clone(),
                ok_chunk_map.clone(),
                ok_size_table.clone(),
                trunc_offsets,
            ]),
            limits,
        )
        .is_err()
    );
    let oob_offsets64 = mp4_full_box(
        *b"co64",
        0,
        0,
        &[0, 0, 0, 1, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0x00],
    );
    assert!(
        AnimationStream::open_memory(
            build_crafted_avis_stbl(&[ok_time_table, ok_chunk_map, ok_size_table, oob_offsets64]),
            limits,
        )
        .is_err()
    );
}

#[test]
fn avis_wide_gamut_display_p3_nclx_and_icc_profiles() {
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    let m_p3 = Primaries::DISPLAY_P3.to_bt2020_matrix().unwrap().unwrap();
    let exp_p3_red = [m_p3[0][0], m_p3[1][0], m_p3[2][0], 1.0];

    // 1. Display P3 via `colr` `nclx` (primaries=12, transfer=13, matrix=1, full=true)
    // plus `elst` `flags=1` with `tkhd.duration = u32::MAX` -> `LoopPolicy::Infinite`.
    let mut p3_nclx = AvisTestTrack::color(
        1,
        4,
        4,
        1_000,
        vec![(AV1_TILE_4X4_RED, 25), (AV1_TILE_4X4_GREEN, 25)],
    );
    p3_nclx.elst = Some((1, 50));
    p3_nclx.tkhd_duration = u32::MAX;
    p3_nclx
        .av01_extra_boxes
        .push(box_colr_nclx(12, 13, 1, true));
    let mut stream_nclx = AnimationStream::open_memory(build_avis(&[p3_nclx], &[]), limits)
        .unwrap()
        .unwrap();
    assert_eq!(stream_nclx.info().loop_policy, LoopPolicy::Infinite);
    let fr0_nclx = stream_nclx.next_frame().unwrap().unwrap();
    assert_rgba_approx(
        decode_rgba16f_pixel(&fr0_nclx.pixels, 4, 0, 0),
        exp_p3_red,
        0.02,
    );

    // 2. Display P3 via embedded ICC profile (`colr` `prof`).
    let icc_bytes = moxcms::ColorProfile::new_display_p3().encode().unwrap();
    let mut colr_prof = b"prof".to_vec();
    colr_prof.extend_from_slice(&icc_bytes);
    let mut p3_icc = AvisTestTrack::color(
        1,
        4,
        4,
        1_000,
        vec![(AV1_TILE_4X4_RED, 25), (AV1_TILE_4X4_GREEN, 25)],
    );
    p3_icc.av01_extra_boxes.push(mp4_box(*b"colr", &colr_prof));
    let mut stream_icc = AnimationStream::open_memory(build_avis(&[p3_icc], &[]), limits)
        .unwrap()
        .unwrap();
    let fr0_icc = stream_icc.next_frame().unwrap().unwrap();
    assert_rgba_approx(
        decode_rgba16f_pixel(&fr0_icc.pixels, 4, 0, 0),
        exp_p3_red,
        0.03,
    );
}

const FLIP_V_MATRIX: [i32; 9] = [0x0001_0000, 0, 0, 0, -0x0001_0000, 0, 0, 0, 0x4000_0000];
const ROTATE_270_MATRIX: [i32; 9] = [0, -0x0001_0000, 0, 0x0001_0000, 0, 0, 0, 0, 0x4000_0000];
const TRANSPOSE_MATRIX: [i32; 9] = [0, 0x0001_0000, 0, 0x0001_0000, 0, 0, 0, 0, 0x4000_0000];
const TRANSVERSE_MATRIX: [i32; 9] = [0, -0x0001_0000, 0, -0x0001_0000, 0, 0, 0, 0, 0x4000_0000];

fn box_clap(
    width: (u32, u32),
    height: (u32, u32),
    horiz_off: (i32, u32),
    vert_off: (i32, u32),
) -> Vec<u8> {
    let mut p = Vec::with_capacity(32);
    p.extend_from_slice(&width.0.to_be_bytes());
    p.extend_from_slice(&width.1.to_be_bytes());
    p.extend_from_slice(&height.0.to_be_bytes());
    p.extend_from_slice(&height.1.to_be_bytes());
    p.extend_from_slice(&horiz_off.0.to_be_bytes());
    p.extend_from_slice(&horiz_off.1.to_be_bytes());
    p.extend_from_slice(&vert_off.0.to_be_bytes());
    p.extend_from_slice(&vert_off.1.to_be_bytes());
    mp4_box(*b"clap", &p)
}

fn box_auxi_alpha() -> Vec<u8> {
    let mut p = b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha".to_vec();
    p.push(0);
    mp4_full_box(*b"auxi", 0, 0, &p)
}

#[test]
fn cropped_avis_prefetch_admits_retained_clean_aperture_not_coded_frame() {
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    // A 1x1 clean aperture at (2, 1) of the opaque 4x2 coded frames.
    let mut color = AvisTestTrack::color(
        1,
        4,
        2,
        1_000,
        vec![(AV1_QUADRANTS_4X2, 30), (AV1_QUADRANTS_4X2, 30)],
    );
    color
        .av01_extra_boxes
        .push(box_clap((1, 1), (1, 1), (1, 2), (1, 2)));
    let bytes = build_avis(&[color], &[]);
    let prefetch = |budget| {
        super::super::decode_non_jxl(
            super::super::ImageFormat::Avif,
            &bytes,
            limits,
            Some(budget),
            &|| Rendition::Hdr,
        )
    };
    // One RGB16F pixel and its RGBA f32 coarse preview pixel.
    let cost = 6 + 16;
    // The coded frame has more pixels than a `budget / 8` frame size limit
    // would let dav1d decode.
    assert!(cost / 8 < 4 * 2);
    let image = prefetch(cost).expect("the clean aperture fits its exact cost");
    assert_eq!((image.width, image.height), (1, 1));
    assert_eq!(image.store.stored_bytes_per_pixel(), 6);
    assert_eq!(image.memory_cost_bytes, 22);
    assert!(matches!(
        prefetch(cost - 1),
        Err(DecodeError::PrefetchTooLarge { required, available })
            if required == cost && available == cost - 1
    ));
}

#[test]
fn avis_clap_crop_alpha_fallback_overflow_and_zero_denom() {
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    // Origin-aligned 2x2 crop of 4x2 quadrants: left = (4 - 2)/2 + (-1) = 0, top = (2 - 2)/2 + 0 = 0.
    // Captures left half: (0,0)=Red, (1,0)=Red, (0,1)=Blue, (1,1)=Blue.
    let origin_clap = box_clap((2, 1), (2, 1), (-1, 1), (0, 1));

    // Finding #5: color track carries `clap` while paired `auxl` alpha omits `clap`.
    let mut color = AvisTestTrack::color(
        1,
        4,
        2,
        1_000,
        vec![(AV1_QUADRANTS_4X2, 30), (AV1_QUADRANTS_4X2, 30)],
    );
    color.av01_extra_boxes.push(origin_clap);
    let mut alpha = AvisTestTrack::alpha(
        2,
        1,
        4,
        2,
        1_000,
        vec![(AV1_ALPHA_4X2_HALF, 30), (AV1_ALPHA_4X2_HALF, 30)],
    );
    // Also exercise standard ISO/IEC 23008-12 `auxi` box and limited-range alpha (`full_range = false`).
    alpha.av01_extra_boxes = vec![
        box_av1c(false, true),
        box_auxi_alpha(),
        box_colr_nclx(2, 2, 2, false),
    ];

    let bytes = build_avis(&[color, alpha], &[]);
    let lim_alpha = (128.0 - 16.0) / 219.0;
    let m_bt709 = Primaries::BT709.to_bt2020_matrix().unwrap().unwrap();
    let exp_red_lim = [
        m_bt709[0][0] * lim_alpha,
        m_bt709[1][0] * lim_alpha,
        m_bt709[2][0] * lim_alpha,
        lim_alpha,
    ];

    // Both static fallback (`decode_avis_first_frame_planes`) and `AnimationStream` must crop to 2x2.
    let static_img = crate::decode::decode_memory(&bytes, limits).unwrap();
    assert_eq!((static_img.width, static_img.height), (2, 2));
    assert!((static_img.store.coarse_pixels()[3] - lim_alpha).abs() <= 0.02);

    let mut stream = AnimationStream::open_memory(bytes, limits)
        .unwrap()
        .unwrap();
    assert_eq!(
        (stream.info().source_width, stream.info().source_height),
        (2, 2)
    );
    let fr0 = stream.next_frame().unwrap().unwrap();
    assert_rgba_approx(
        decode_rgba16f_pixel(&fr0.pixels, 2, 0, 0),
        exp_red_lim,
        0.02,
    );

    // Finding #1: crafted `clap` with `width_n = u32::MAX, horiz_off_d = u32::MAX` must NOT panic/overflow.
    let mut overflow_clap_track = AvisTestTrack::color(
        1,
        4,
        2,
        1_000,
        vec![(AV1_QUADRANTS_4X2, 30), (AV1_QUADRANTS_4X2, 30)],
    );
    overflow_clap_track.av01_extra_boxes.push(box_clap(
        (u32::MAX, 1),
        (u32::MAX, 1),
        (i32::MIN, u32::MAX),
        (i32::MIN, u32::MAX),
    ));
    let mut stream_ovf =
        AnimationStream::open_memory(build_avis(&[overflow_clap_track], &[]), limits)
            .unwrap()
            .unwrap();
    assert_eq!(
        (
            stream_ovf.info().source_width,
            stream_ovf.info().source_height
        ),
        (4, 2)
    );
    assert!(stream_ovf.next_frame().unwrap().is_some());

    // Zero denominator in `clap` or zero spacing in `pasp` must fail cleanly.
    let mut bad_clap = AvisTestTrack::color(
        1,
        4,
        4,
        1_000,
        vec![(AV1_TILE_4X4_RED, 30), (AV1_TILE_4X4_GREEN, 30)],
    );
    bad_clap
        .av01_extra_boxes
        .push(box_clap((2, 0), (2, 1), (0, 1), (0, 1)));
    assert!(AnimationStream::open_memory(build_avis(&[bad_clap], &[]), limits).is_err());

    let mut bad_pasp = AvisTestTrack::color(
        1,
        4,
        4,
        1_000,
        vec![(AV1_TILE_4X4_RED, 30), (AV1_TILE_4X4_GREEN, 30)],
    );
    bad_pasp
        .av01_extra_boxes
        .push(mp4_box(*b"pasp", &[0, 0, 0, 0, 0, 0, 0, 1]));
    assert!(AnimationStream::open_memory(build_avis(&[bad_pasp], &[]), limits).is_err());
}

#[test]
fn avis_non_reordering_ctts_durations_and_reorder_memory_limit() {
    let limits = DecodeLimits::from_memory_ceiling_mib(64);

    // Finding #4: uniform `stts` [40, 40, 40] + non-reordering `ctts` [0, 20, 0]
    // -> PTS [0, 60, 80] -> presentation durations [60 ms, 20 ms, 40 ms].
    let mut track = AvisTestTrack::color(
        1,
        4,
        4,
        1_000,
        vec![
            (AV1_TILE_4X4_RED, 40),
            (AV1_TILE_4X4_GREEN, 40),
            (AV1_SDR_4X4_GRAY, 40),
        ],
    );
    track.ctts = Some((0, vec![0, 20, 0]));
    let mut stream = AnimationStream::open_memory(build_avis(&[track], &[]), limits)
        .unwrap()
        .unwrap();
    assert_eq!(
        stream.next_frame().unwrap().unwrap().delay,
        Duration::from_millis(60)
    );
    assert_eq!(
        stream.next_frame().unwrap().unwrap().delay,
        Duration::from_millis(20)
    );
    assert_eq!(
        stream.next_frame().unwrap().unwrap().delay,
        Duration::from_millis(40)
    );
    assert!(stream.next_frame().unwrap().is_none());

    // Finding #2: `ctts` reorder buffer enforces `DecodeLimits::memory_ceiling_bytes`
    // on retained `dav1d::Picture` plane bytes (not just frame count).
    let samples = vec![(AV1_TILE_4X4_RED, 10); 12];
    let mut reorder_track = AvisTestTrack::color(1, 4, 4, 1_000, samples);
    // Samples 0..11 have PTS 1000..1110; sample 11 has PTS 0 -> forces buffering 11 Pictures.
    reorder_track.ctts = Some((
        1,
        vec![
            1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, -110,
        ],
    ));
    let bytes = build_avis(&[reorder_track], &[]);
    let tight_limits = DecodeLimits {
        memory_ceiling_bytes: 4_096,
    };
    let mut tight_stream = AnimationStream::open_memory(bytes, tight_limits)
        .unwrap()
        .unwrap();
    let err = tight_stream
        .next_frame()
        .expect_err("retaining 11 dav1d pictures must exceed 4 KiB ceiling");
    assert!(
        matches!(err, DecodeError::DecoderMemoryLimit { limit: 4_096 }),
        "expected DecoderMemoryLimit, got {err:?}"
    );
}

/// `dav1d` shares its pictures, so each of them is in memory once.
#[test]
fn avis_first_frame_counts_the_color_and_the_alpha_picture_once() {
    use super::avis::decode_avis_first_frame_planes;
    use crate::decode::decoders::isobmff::{AvisSequence, TrackSample};

    let color = AvisTestTrack::color(1, 4, 2, 1_000, vec![(AV1_QUADRANTS_4X2, 40)]);
    let alpha = AvisTestTrack::alpha(2, 1, 4, 2, 1_000, vec![(AV1_ALPHA_4X2_HALF, 40)]);
    let bytes = build_avis(&[color, alpha], &[]);
    let picture_bytes = |memory_ceiling_bytes| {
        let roomy = DecodeLimits::from_memory_ceiling_mib(1);
        let mut sequence = AvisSequence::parse(&bytes, roomy).unwrap().unwrap();
        let limits = DecodeLimits {
            memory_ceiling_bytes,
        };
        let (color, alpha) = decode_avis_first_frame_planes(&bytes, &mut sequence, limits)?;
        Ok::<_, DecodeError>(color.plane_bytes() + alpha.unwrap().plane_bytes())
    };
    // Beside them are a copy of the file, and the only alpha sample with its time.
    let sample = size_of::<TrackSample>() + size_of::<i64>();
    let required = bytes.len() + picture_bytes(1 << 20).unwrap() + sample;
    picture_bytes(required).unwrap();
    assert!(matches!(
        picture_bytes(required - 1),
        Err(DecodeError::DecoderMemoryLimit { limit }) if limit == required - 1
    ));
}

/// Pictures that wait for their turn are in memory beside the tables of all tracks and the
/// profile. Those that do not fit are refused before a frame is converted, which is checked
/// with an error of its own.
#[test]
fn avis_tables_and_the_profile_count_beside_the_pictures() {
    use super::avis::decode_avis_first_frame_planes;
    use crate::decode::decoders::isobmff::{AvisSequence, TrackSample};

    const SAMPLES: usize = 12;
    let profile = moxcms::ColorProfile::new_display_p3().encode().unwrap();
    // The last sample is shown first, so all others wait for it.
    let mut offsets = vec![1_000; SAMPLES];
    offsets[SAMPLES - 1] = -110;
    let samples = vec![(AV1_TILE_4X4_RED, 10); SAMPLES];
    let mut color = AvisTestTrack::color(1, 4, 4, 1_000, samples.clone());
    let boxed_profile = mp4_box(*b"colr", &[b"prof", &profile[..]].concat());
    color.av01_extra_boxes.push(boxed_profile);
    let mut alpha = AvisTestTrack::alpha(2, 1, 4, 4, 1_000, samples);
    for track in [&mut color, &mut alpha] {
        track.ctts = Some((1, offsets.clone()));
    }

    for tracks in [vec![color.clone()], vec![color, alpha]] {
        let bytes = build_avis(&tracks, &[]);
        let roomy = DecodeLimits::from_memory_ceiling_mib(1);
        let mut sequence = AvisSequence::parse(&bytes, roomy).unwrap().unwrap();
        let (picture, _) = decode_avis_first_frame_planes(&bytes, &mut sequence, roomy).unwrap();
        let sample = picture.plane_bytes() + size_of::<TrackSample>() + size_of::<i64>();
        let required = tracks.len() * SAMPLES * sample + profile.len();
        let error = |memory_ceiling_bytes| {
            let limits = DecodeLimits {
                memory_ceiling_bytes,
            };
            let stream = AnimationStream::open_memory(bytes.clone(), limits);
            stream.unwrap().unwrap().next_frame().unwrap_err()
        };
        assert!(matches!(
            error(required - 1),
            DecodeError::DecoderMemoryLimit { .. }
        ));
        assert!(matches!(
            error(required),
            DecodeError::OutputMemoryLimit { .. }
        ));
    }
}

/// Alpha pictures that wait are in memory while the color is decoded.
#[test]
fn avis_colors_count_beside_waiting_alpha_pictures() {
    use super::avis::decode_avis_first_frame_planes;
    use crate::decode::decoders::isobmff::{AvisSequence, TrackSample};

    const SAMPLES: usize = 12;
    let samples = vec![(AV1_TILE_4X4_RED, 10); SAMPLES];
    let mut color = AvisTestTrack::color(1, 4, 4, 1_000, samples.clone());
    let mut alpha = AvisTestTrack::alpha(2, 1, 4, 4, 1_000, samples);
    // Both show the times 0 and 1000 to 1100. The first alpha picture comes last, and the
    // second color picture.
    let mut offsets = vec![1_000; SAMPLES];
    offsets[SAMPLES - 1] = -110;
    alpha.ctts = Some((1, offsets.clone()));
    offsets[0] = 0;
    offsets[SAMPLES - 1] = 890;
    color.ctts = Some((1, offsets));
    let bytes = build_avis(&[color, alpha], &[]);

    let roomy = DecodeLimits::from_memory_ceiling_mib(1);
    let mut sequence = AvisSequence::parse(&bytes, roomy).unwrap().unwrap();
    let (picture, _) = decode_avis_first_frame_planes(&bytes, &mut sequence, roomy).unwrap();
    let tables = 2 * SAMPLES * (size_of::<TrackSample>() + size_of::<i64>());
    // For the second frame, all but one picture of each track.
    let required = 2 * (SAMPLES - 1) * picture.plane_bytes() + tables;
    let second_frame = |memory_ceiling_bytes| {
        let limits = DecodeLimits {
            memory_ceiling_bytes,
        };
        let stream = AnimationStream::open_memory(bytes.clone(), limits);
        let mut stream = stream.unwrap().unwrap();
        stream.next_frame().unwrap().unwrap();
        stream.next_frame().unwrap_err()
    };
    assert!(matches!(
        second_frame(required - 1),
        DecodeError::DecoderMemoryLimit { .. }
    ));
    assert!(matches!(
        second_frame(required),
        DecodeError::OutputMemoryLimit { .. }
    ));
}

#[test]
fn avis_elst_v1_empty_edits_and_aux_urn_budget_cap() {
    let limits = DecodeLimits::from_memory_ceiling_mib(64);

    // Finding #7: `elst` v1 with an empty edit (media_time = -1, dur = 50) + media edit (media_time = 0, dur = 50)
    // -> total segment duration = 100; tkhd.duration = 200 -> TotalPlays(2) (not 4).
    let mut elst_v1_p = Vec::new();
    elst_v1_p.extend_from_slice(&2_u32.to_be_bytes());
    elst_v1_p.extend_from_slice(&50_u64.to_be_bytes());
    elst_v1_p.extend_from_slice(&(-1_i64).to_be_bytes());
    elst_v1_p.extend_from_slice(&1_i16.to_be_bytes());
    elst_v1_p.extend_from_slice(&0_i16.to_be_bytes());
    elst_v1_p.extend_from_slice(&50_u64.to_be_bytes());
    elst_v1_p.extend_from_slice(&0_i64.to_be_bytes());
    elst_v1_p.extend_from_slice(&1_i16.to_be_bytes());
    elst_v1_p.extend_from_slice(&0_i16.to_be_bytes());
    let edts_v1 = mp4_box(*b"edts", &mp4_full_box(*b"elst", 1, 1, &elst_v1_p));

    // Splice custom `edts` v1 box into a 2-frame track with tkhd_duration = 200.
    let mut base_track = AvisTestTrack::color(
        1,
        4,
        4,
        1_000,
        vec![(AV1_TILE_4X4_RED, 50), (AV1_TILE_4X4_GREEN, 50)],
    );
    base_track.tkhd_duration = 200;
    let ftyp = mp4_box(*b"ftyp", b"avis\0\0\0\0msf1avis");
    let mut mdat_p = Vec::new();
    mdat_p.extend_from_slice(AV1_TILE_4X4_RED);
    mdat_p.extend_from_slice(AV1_TILE_4X4_GREEN);
    let build_with_edts = |base_off: u64| -> Vec<u8> {
        let raw_trak = build_avis_trak(
            &base_track,
            &[
                base_off,
                base_off + u64::try_from(AV1_TILE_4X4_RED.len()).unwrap(),
            ],
        );
        let mut trak_inner = raw_trak[8..].to_vec();
        trak_inner.extend_from_slice(&edts_v1);
        mp4_box(*b"moov", &mp4_box(*b"trak", &trak_inner))
    };
    let dummy_moov = build_with_edts(0);
    let final_moov = build_with_edts(u64::try_from(ftyp.len() + dummy_moov.len() + 8).unwrap());
    let mut elst_bytes = ftyp;
    elst_bytes.extend_from_slice(&final_moov);
    elst_bytes.extend_from_slice(&mp4_box(*b"mdat", &mdat_p));
    let stream_elst = AnimationStream::open_memory(elst_bytes, limits)
        .unwrap()
        .unwrap();
    assert_eq!(stream_elst.info().loop_policy, LoopPolicy::TotalPlays(2));

    // Finding #6: oversized invalid-UTF-8 `auxC` payload is capped and charged against `MetaBudget`.
    let mut huge_invalid = vec![0xFF_u8; 4_096];
    huge_invalid.push(0);
    let mut color = AvisTestTrack::color(
        1,
        4,
        2,
        1_000,
        vec![(AV1_QUADRANTS_4X2, 30), (AV1_QUADRANTS_4X2, 30)],
    );
    color
        .av01_extra_boxes
        .push(mp4_full_box(*b"auxC", 0, 0, &huge_invalid));
    let bytes_aux = build_avis(&[color], &[]);
    let tiny_budget = DecodeLimits {
        memory_ceiling_bytes: 2_048,
    };
    assert!(matches!(
        AnimationStream::open_memory(bytes_aux, tiny_budget),
        Err(DecodeError::DecoderMemoryLimit { .. })
    ));
}

#[test]
fn avis_remaining_tkhd_orientations_and_static_parity() {
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    let exp_red = expected_srgb_to_bt2020_premul([255, 0, 0, 255]);
    let exp_green = expected_srgb_to_bt2020_premul([0, 255, 0, 255]);
    let exp_blue = expected_srgb_to_bt2020_premul([0, 0, 255, 255]);
    let exp_white = expected_srgb_to_bt2020_premul([255, 255, 255, 255]);

    // 4x2 source: TL=Red, TR=Green, BL=Blue, BR=White.
    let cases = [
        // FlipVertical -> 4x2: (0,0)=Blue, (3,0)=White, (0,1)=Red, (3,1)=Green.
        (
            FLIP_V_MATRIX,
            (4_u32, 2_u32),
            (0, 0),
            exp_blue,
            (3, 1),
            exp_green,
        ),
        // Rotate270 -> 2x4: (0,0)=Green, (0,3)=Red, (1,0)=White, (1,3)=Blue.
        (
            ROTATE_270_MATRIX,
            (2_u32, 4_u32),
            (0, 0),
            exp_green,
            (1, 3),
            exp_blue,
        ),
        // Transpose -> 2x4: (0,0)=Red, (0,3)=Green, (1,0)=Blue, (1,3)=White.
        (
            TRANSPOSE_MATRIX,
            (2_u32, 4_u32),
            (0, 0),
            exp_red,
            (1, 3),
            exp_white,
        ),
        // Transverse -> 2x4: (0,0)=White, (0,3)=Blue, (1,0)=Green, (1,3)=Red.
        (
            TRANSVERSE_MATRIX,
            (2_u32, 4_u32),
            (0, 0),
            exp_white,
            (1, 3),
            exp_red,
        ),
    ];

    for (matrix, dims, p_a, exp_a, p_b, exp_b) in cases {
        let mut track = AvisTestTrack::color(
            1,
            4,
            2,
            1_000,
            vec![(AV1_QUADRANTS_4X2, 30), (AV1_QUADRANTS_4X2, 30)],
        );
        track.matrix = matrix;
        let bytes = build_avis(&[track], &[]);

        let static_img = crate::decode::decode_memory(&bytes, limits).unwrap();
        assert_eq!((static_img.width, static_img.height), dims);

        let mut stream = AnimationStream::open_memory(bytes, limits)
            .unwrap()
            .unwrap();
        assert_eq!(
            (stream.info().source_width, stream.info().source_height),
            dims
        );
        let fr0 = stream.next_frame().unwrap().unwrap();
        assert_rgba_approx(
            decode_rgba16f_pixel(&fr0.pixels, dims.0, p_a.0, p_a.1),
            exp_a,
            0.02,
        );
        assert_rgba_approx(
            decode_rgba16f_pixel(&fr0.pixels, dims.0, p_b.0, p_b.1),
            exp_b,
            0.02,
        );
    }
}

#[test]
fn avis_open_file_seek_probe_zero_visible_and_alpha_mismatches() {
    let limits = DecodeLimits::from_memory_ceiling_mib(64);

    // 1. On-disk `AnimationStream::open_file` with a 64-bit `size32 == 1` `free` box before `moov`
    // and `size32 == 0` `mdat` at EOF (exercises `file_has_moov_box == true` + seek restoration).
    let dir = TestTempDir::new("xl-view-avis-open-file");
    let path = dir.path().join("anim.avis");
    let track = AvisTestTrack::color(
        1,
        4,
        4,
        1_000,
        vec![(AV1_TILE_4X4_RED, 20), (AV1_TILE_4X4_GREEN, 20)],
    );
    let mut large_free = Vec::new();
    large_free.extend_from_slice(&1_u32.to_be_bytes());
    large_free.extend_from_slice(b"free");
    large_free.extend_from_slice(&24_u64.to_be_bytes());
    large_free.extend_from_slice(&[0_u8; 8]);
    let mut avis_bytes = build_avis(&[track], &[large_free]);
    // Rewrite final `mdat` size32 to `0` (extends to EOF).
    let mdat_pos = avis_bytes.windows(4).rposition(|w| w == b"mdat").unwrap() - 4;
    avis_bytes[mdat_pos..mdat_pos + 4].copy_from_slice(&0_u32.to_be_bytes());
    std::fs::write(&path, &avis_bytes).unwrap();

    let key = ImageKey::from_path(&path).unwrap();
    let _static = decode_file_for_key(&key, limits, None, &|| Rendition::Hdr).unwrap();
    assert!(can_image_animate(&key));
    let mut file_stream = AnimationStream::open_file(&path, limits).unwrap().unwrap();
    let f0 = file_stream.next_frame().unwrap().unwrap();
    let f1 = file_stream.next_frame().unwrap().unwrap();
    assert_ne!(f0.pixels, f1.pixels);
    assert!(file_stream.next_frame().unwrap().is_none());

    // 2. 0-visible-frame `.avis` (2 zero-size samples) returns `Ok(None)` cleanly with discovered count 0.
    let zero_vis = build_avis(
        &[AvisTestTrack::color(
            1,
            4,
            4,
            1_000,
            vec![(&[], 20), (&[], 20)],
        )],
        &[],
    );
    let mut zv_stream = AnimationStream::open_memory(zero_vis, limits)
        .unwrap()
        .unwrap();
    assert!(zv_stream.next_frame().unwrap().is_none());
    assert_eq!(zv_stream.discovered_frame_count(), Some(0));

    // 3. Mismatched alpha PTS (color PTS [0, 40], alpha PTS [0, 80]) and mismatched dimensions fail cleanly.
    let color_pts = AvisTestTrack::color(
        1,
        4,
        2,
        1_000,
        vec![(AV1_QUADRANTS_4X2, 40), (AV1_QUADRANTS_4X2, 40)],
    );
    let mut alpha_bad_pts = AvisTestTrack::alpha(
        2,
        1,
        4,
        2,
        1_000,
        vec![(AV1_ALPHA_4X2_HALF, 80), (AV1_ALPHA_4X2_HALF, 80)],
    );
    let mut bad_pts_stream =
        AnimationStream::open_memory(build_avis(&[color_pts, alpha_bad_pts.clone()], &[]), limits)
            .unwrap()
            .unwrap();
    assert!(bad_pts_stream.next_frame().unwrap().is_some());
    assert!(bad_pts_stream.next_frame().is_err());

    alpha_bad_pts.width = 8;
    let color_dim = AvisTestTrack::color(
        1,
        4,
        2,
        1_000,
        vec![(AV1_QUADRANTS_4X2, 40), (AV1_QUADRANTS_4X2, 40)],
    );
    assert!(
        AnimationStream::open_memory(build_avis(&[color_dim, alpha_bad_pts], &[]), limits).is_err()
    );
}

#[test]
fn avis_stz2_4bit_nibbles_and_giant_samples_per_chunk() {
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    // `stz2` 4-bit nibble packing for odd (3) and even (2) counts (`AV1_ALPHA_4X2_HALF` is 14 bytes = 0xE).
    for count in [2_usize, 3_usize] {
        let mut nibbles = vec![0_u8; count.div_ceil(2)];
        for i in 0..count {
            let v = u8::try_from(AV1_ALPHA_4X2_HALF.len()).unwrap();
            if i % 2 == 0 {
                nibbles[i / 2] |= v << 4;
            } else {
                nibbles[i / 2] |= v & 0x0F;
            }
        }
        let mut stz2_p = vec![0, 0, 0, 4];
        stz2_p.extend_from_slice(&u32::try_from(count).unwrap().to_be_bytes());
        stz2_p.extend_from_slice(&nibbles);
        let stz2_box = mp4_full_box(*b"stz2", 0, 0, &stz2_p);
        let stts_box = mp4_full_box(
            *b"stts",
            0,
            0,
            &[
                0,
                0,
                0,
                1,
                0,
                0,
                0,
                u8::try_from(count).unwrap(),
                0,
                0,
                0,
                20,
            ],
        );
        // Giant `samples_per_chunk = u32::MAX` must also terminate at `sample_count` without hanging.
        let giant_stsc = mp4_full_box(
            *b"stsc",
            0,
            0,
            &[0, 0, 0, 1, 0, 0, 0, 1, 0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 1],
        );
        let mut mdat_body = Vec::new();
        for _ in 0..count {
            mdat_body.extend_from_slice(AV1_ALPHA_4X2_HALF);
        }
        let dummy = build_crafted_avis_stbl(&[
            stts_box.clone(),
            giant_stsc.clone(),
            stz2_box.clone(),
            mp4_full_box(*b"stco", 0, 0, &[0, 0, 0, 1, 0, 0, 0, 0]),
        ]);
        let mdat_off = u32::try_from(dummy.len() + 8).unwrap();
        let mut stco_p = 1_u32.to_be_bytes().to_vec();
        stco_p.extend_from_slice(&mdat_off.to_be_bytes());
        let mut file = build_crafted_avis_stbl(&[
            stts_box,
            giant_stsc,
            stz2_box,
            mp4_full_box(*b"stco", 0, 0, &stco_p),
        ]);
        file.extend_from_slice(&mp4_box(*b"mdat", &mdat_body));
        let mut stz2_stream = AnimationStream::open_memory(file, limits).unwrap().unwrap();
        let mut decoded = 0;
        while stz2_stream.next_frame().unwrap().is_some() {
            decoded += 1;
        }
        assert_eq!(decoded, count);
    }
}

#[test]
fn avis_rejects_zero_timescale_and_malformed_stsc_ordering() {
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    let ok_time = mp4_full_box(*b"stts", 0, 0, &[0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 40]);
    let ok_size = mp4_full_box(*b"stsz", 0, 0, &[0, 0, 0, 4, 0, 0, 0, 2]);
    let ok_off = mp4_full_box(*b"stco", 0, 0, &[0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 4]);

    // 1. `stsc` with `first_chunk == 0` must fail.
    let zero_chunk_stsc = mp4_full_box(
        *b"stsc",
        0,
        0,
        &[0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 1],
    );
    assert!(
        AnimationStream::open_memory(
            build_crafted_avis_stbl(&[
                ok_time.clone(),
                zero_chunk_stsc,
                ok_size.clone(),
                ok_off.clone()
            ]),
            limits,
        )
        .is_err()
    );

    // 2. Out-of-order `stsc` chunks (`first_chunk = [2, 1]`) must fail.
    let mut ooo_p = 2_u32.to_be_bytes().to_vec();
    ooo_p.extend_from_slice(&[0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 1]);
    ooo_p.extend_from_slice(&[0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]);
    let ooo_stsc = mp4_full_box(*b"stsc", 0, 0, &ooo_p);
    assert!(
        AnimationStream::open_memory(
            build_crafted_avis_stbl(&[ok_time, ooo_stsc, ok_size, ok_off]),
            limits,
        )
        .is_err()
    );

    // 3. `mdhd` `timescale == 0` must fail without dividing by zero.
    let zero_ts = build_avis(
        &[AvisTestTrack::color(
            1,
            4,
            4,
            0,
            vec![(AV1_TILE_4X4_RED, 20), (AV1_TILE_4X4_GREEN, 20)],
        )],
        &[],
    );
    assert!(AnimationStream::open_memory(zero_ts, limits).is_err());
}

/// An animated GIF of one pixel, with an ICC profile.
fn build_icc_gif(profile: &[u8], colors: &[[u8; 3]]) -> Vec<u8> {
    let frames: Vec<_> = colors
        .iter()
        .map(|&[red, green, blue]| GifTestFrame {
            left: 0,
            top: 0,
            width: 1,
            height: 1,
            delay: 5,
            dispose: DisposalMethod::Keep,
            pixels: vec![[red, green, blue, 255]],
        })
        .collect();
    let mut bytes = build_test_gif(1, 1, Repeat::Infinite, &frames);
    let mut extension = b"\x21\xff\x0bICCRGBG1012".to_vec();
    for block in profile.chunks(255) {
        extension.push(u8::try_from(block.len()).expect("GIF block size"));
        extension.extend_from_slice(block);
    }
    extension.push(0);
    let start = 13 + (6 << (bytes[10] & 7));
    bytes.splice(start..start, extension);
    bytes
}

#[test]
fn hdr_icc_gifs_keep_the_peak_of_each_frame() {
    use crate::decode::decoders::tests::cicp_icc;

    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    let play = |bytes: Vec<u8>| {
        let mut stream = AnimationStream::open_memory(bytes, limits)
            .expect("GIF")
            .expect("animated");
        [(); 2].map(|()| stream.next_frame().expect("decode").expect("frame"))
    };
    for transfer in [16, 18] {
        let profile = cicp_icc([9, transfer, 0, 1]);
        let mut bytes = build_icc_gif(&profile, &[[255; 3], [0, 255, 0]]);
        // Two grays instead of white and green in the palette after the header.
        bytes[13 + 4 * 3..][..3].fill(230);
        bytes[13 + 2 * 3..][..3].fill(250);
        let still = crate::decode::decode_memory(&bytes, limits).expect("GIF");
        let [first, second] = play(bytes);
        assert!(still.source_peak.nits() > f64::from(HDR_REFERENCE_WHITE_NITS));
        #[expect(clippy::cast_possible_truncation)] // Peaks in nits fit f32.
        let still_peak = still.source_peak.nits() as f32;
        assert_eq!(first.source_peak_nits.to_bits(), still_peak.to_bits());
        assert!(second.source_peak_nits > first.source_peak_nits);
        let pixel = decode_rgba16f_pixel(&first.pixels, 1, 0, 0);
        assert_rgba_approx(pixel, still.store.coarse_pixels().try_into().unwrap(), 0.01);
    }
    let profile = moxcms::ColorProfile::new_display_p3().encode().unwrap();
    for frame in play(build_icc_gif(&profile, &[[255; 3], [255, 0, 0]])) {
        assert_eq!(frame.source_peak_nits, HDR_REFERENCE_WHITE_NITS);
    }
}

#[test]
fn gif_display_p3_icc_matches_static_and_playback() {
    let profile = moxcms::ColorProfile::new_display_p3()
        .encode()
        .expect("Display P3");
    let bytes = build_icc_gif(&profile, &[[255, 0, 0]; 2]);
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    let still = crate::decode::decode_memory(&bytes, limits).expect("GIF");
    assert!((still.store.coarse_pixels()[0] - 0.7538).abs() < 0.001);
    let mut stream = AnimationStream::open_memory(bytes, limits)
        .expect("GIF")
        .expect("animated");
    let frame = stream.next_frame().expect("decode").expect("red");
    assert!((decode_rgba16f_pixel(&frame.pixels, 1, 0, 0)[0] - 0.7538).abs() < 0.001);
}

#[test]
fn apng_rejects_isolated_pq_glint_without_clipping_pixels() {
    let frame = |glints: usize| {
        let mut raw_pixels = vec![0; 100 * 100 * 3];
        raw_pixels[..glints * 3].fill(255);
        ApngTestFrame {
            width: 100,
            height: 100,
            x_offset: 0,
            y_offset: 0,
            delay_num: 1,
            delay_den: 10,
            dispose_op: 0,
            blend_op: 0,
            raw_pixels,
        }
    };
    let bytes = build_apng(&ApngTestSpec {
        width: 100,
        height: 100,
        bit_depth: 8,
        color_type: 2,
        num_plays: 1,
        extra_chunks: &[(*b"cICP", vec![9, 16, 0, 1])],
        fallback_idat: None,
        frames: &[frame(1), frame(2)],
    });
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    let mut stream = AnimationStream::open_memory(bytes, limits)
        .expect("APNG")
        .expect("animated");
    let first = stream.next_frame().expect("decode").expect("glint");
    assert_eq!(first.source_peak_nits, HDR_REFERENCE_WHITE_NITS);
    assert!(
        (decode_rgba16f_pixel(&first.pixels, 100, 0, 0)[0]
            - PQ_PEAK_NITS / HDR_REFERENCE_WHITE_NITS)
            .abs()
            < 0.02
    );
    let second = stream
        .next_frame()
        .expect("decode")
        .expect("two highlights");
    assert!((second.source_peak_nits - PQ_PEAK_NITS).abs() < 0.01);
}

#[test]
fn hdr_icc_apngs_match_their_cicp_twins() {
    use crate::decode::decoders::tests::{cicp_icc, iccp_chunk};

    let frame = |shift: u8| ApngTestFrame {
        width: 16,
        height: 16,
        x_offset: 0,
        y_offset: 0,
        delay_num: 1,
        delay_den: 10,
        dispose_op: 0,
        blend_op: 1,
        raw_pixels: (0..=u8::MAX)
            .flat_map(|code| [code, code.wrapping_mul(7), code ^ shift, !code])
            .collect(),
    };
    let mut mdcv = vec![0; 24];
    mdcv[16..20].copy_from_slice(&20_000_000_u32.to_be_bytes());
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    for cicp in [[9, 16, 0, 1], [9, 16, 0, 0], [12, 18, 0, 1]] {
        let frames = |color| {
            let bytes = build_apng(&ApngTestSpec {
                width: 16,
                height: 16,
                bit_depth: 8,
                color_type: 6,
                num_plays: 1,
                extra_chunks: &[color, (*b"mDCV", mdcv.clone())],
                fallback_idat: None,
                frames: &[frame(1), frame(90)],
            });
            let mut stream = AnimationStream::open_memory(bytes, limits)
                .expect("APNG")
                .expect("animated");
            [(); 2].map(|()| {
                let frame = stream.next_frame().expect("decode").expect("frame");
                (frame.pixels, frame.source_peak_nits.to_bits())
            })
        };
        let actual = frames(iccp_chunk(&cicp_icc(cicp)));
        assert!(actual == frames((*b"cICP", cicp.to_vec())), "{cicp:?}");
        assert!(f32::from_bits(actual[0].1) > HDR_REFERENCE_WHITE_NITS);
    }
}

/// Like `avif_previews_leave_room_for_film_grain`, for the first frame of a
/// sequence.
#[test]
fn avis_previews_leave_room_for_film_grain() {
    use crate::decode::decoders::pipeline::{DecodeTarget, finalize_preview};
    use crate::decode::decoders::{ImageFormat, decode_raw};

    let limits = DecodeLimits::from_memory_ceiling_mib(512);
    let is_too_large = |color_config: &[u8], alpha_config: Option<&[u8]>| {
        // With alpha, the estimate is 8 bytes per pixel.
        let height = if alpha_config.is_some() { 4_096 } else { 5_792 };
        let mut color =
            AvisTestTrack::color(1, 8_688, height, 1000, vec![(AV1_ALPHA_4X2_HALF, 30)]);
        color.av01_extra_boxes = vec![mp4_box(*b"av1C", color_config)];
        let mut tracks = vec![color];
        if let Some(config) = alpha_config {
            let samples = vec![(AV1_ALPHA_4X2_HALF, 30)];
            let mut alpha = AvisTestTrack::alpha(2, 1, 8_688, height, 1000, samples);
            alpha.av01_extra_boxes[0] = mp4_box(*b"av1C", config);
            tracks.push(alpha);
        }
        let bytes = build_avis(&tracks, &[]);
        let target = DecodeTarget::Preview { bounds: (80, 56) };
        let result = decode_raw(ImageFormat::Avif, bytes.into(), limits, target, |raw| {
            finalize_preview(raw, limits)
        });
        matches!(result, Err(DecodeError::OutputMemoryLimit { .. }))
    };
    let (narrow, wide) = ([0x81, 0, 0x40, 0], [0x81, 1 << 5, 0x40, 0]);
    assert!(!is_too_large(&narrow, None));
    assert!(is_too_large(&wide, None));
    assert!(!is_too_large(&narrow, Some(&narrow)));
    assert!(is_too_large(&narrow, Some(&wide)));
}

#[test]
fn avis_420_odd_clap_aligns_auxl_before_rotation() {
    // Lossless 6x4 AV1. Y and Cr = 128, Cb = [64,128,192; 192,64,128].
    // Alpha increases by eight per pixel starting at 32.
    let color_obu: &[u8] = &[
        18, 0, 10, 9, 0, 0, 0, 1, 13, 205, 175, 152, 132, 50, 27, 16, 0, 128, 0, 3, 105, 47, 255,
        255, 255, 168, 145, 138, 127, 71, 149, 100, 229, 90, 86, 146, 157, 121, 86, 146, 173, 154,
    ];
    let alpha_obu: &[u8] = &[
        18, 0, 10, 9, 0, 0, 0, 1, 13, 205, 175, 154, 160, 50, 25, 16, 0, 128, 0, 135, 11, 205, 247,
        187, 46, 125, 236, 189, 6, 238, 116, 49, 7, 130, 70, 17, 159, 34, 98, 128,
    ];
    let mut color = AvisTestTrack::color(1, 6, 4, 1000, vec![(color_obu, 30); 2]);
    color.matrix = ROTATE_90_MATRIX;
    color.av01_extra_boxes = vec![
        mp4_box(*b"av1C", &[0x81, 0, 12, 0]),
        box_colr_nclx(1, 13, 1, true),
        box_clap((3, 1), (2, 1), (-1, 2), (0, 1)),
    ];
    let mut alpha = AvisTestTrack::alpha(2, 1, 6, 4, 1000, vec![(alpha_obu, 30); 2]);
    alpha.av01_extra_boxes.push(box_colr_nclx(2, 2, 2, true));
    let bytes = build_avis(&[color, alpha], &[]);
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    let still = crate::decode::decode_memory(&bytes, limits).expect("static AVIS");
    assert_eq!((still.width, still.height), (2, 3));
    let mut stream = AnimationStream::open_memory(bytes, limits)
        .expect("AVIS")
        .expect("animated");
    let frame = stream.next_frame().expect("decode").expect("crop");
    assert_eq!((frame.width, frame.height), (2, 3));
    // Source rectangle (1,1)..(4,3), BT.709 full range, rotated clockwise.
    for (x, y, green, blue, opacity) in [
        (0, 0, 116, 247, 136),
        (1, 0, 140, 9, 88),
        (0, 1, 140, 9, 144),
        (1, 1, 128, 128, 96),
        (0, 2, 140, 9, 152),
        (1, 2, 128, 128, 104),
    ] {
        let expected = expected_srgb_to_bt2020_premul([128, green, blue, opacity]);
        let mut pixel = [0.0; 4];
        still
            .store
            .read_canonical_row_range_rgba_f32(y, x, &mut pixel)
            .expect("pixel");
        assert_rgba_approx(pixel, expected, 0.0005);
        assert_rgba_approx(
            decode_rgba16f_pixel(&frame.pixels, 2, x, y),
            expected,
            0.0005,
        );
    }
}

#[test]
fn apng_previous_restores_translucent_linear_canvas() {
    let frame = |rgba: [u8; 4], dispose_op, blend_op| ApngTestFrame {
        width: 1,
        height: 1,
        x_offset: 0,
        y_offset: 0,
        delay_num: 1,
        delay_den: 10,
        dispose_op,
        blend_op,
        raw_pixels: rgba.to_vec(),
    };
    let bytes = build_apng(&ApngTestSpec {
        width: 1,
        height: 1,
        bit_depth: 8,
        color_type: 6,
        num_plays: 1,
        extra_chunks: &[(*b"cICP", vec![9, 13, 0, 1])],
        fallback_idat: None,
        frames: &[
            frame([128, 0, 0, 128], 0, 0),
            frame([0, 255, 0, 128], 2, 1),
            frame([0, 0, 255, 128], 0, 1),
        ],
    });
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    let mut stream = AnimationStream::open_memory(bytes, limits)
        .expect("APNG")
        .expect("animated");
    let alpha = 128.0 / 255.0;
    let red = srgb_eotf_f32(alpha) * alpha;
    let remaining = 1.0 - alpha;
    let opacity = alpha + alpha * remaining;
    for expected in [
        [red, 0.0, 0.0, alpha],
        [red * remaining, alpha, 0.0, opacity],
        [red * remaining, 0.0, alpha, opacity],
    ] {
        let frame = stream.next_frame().expect("decode").expect("frame");
        assert_rgba_approx(
            decode_rgba16f_pixel(&frame.pixels, 1, 0, 0),
            expected,
            0.0003,
        );
    }
}

#[test]
fn gif_and_apng_memory_budget_accounts_for_all_live_buffers() {
    // 64x64 (4096 px) GIF: canvas (4) + backup (4) + frame (4) + canonical (8) + serialized (8) = 28 Bpp (112 KiB).
    let gif_px = vec![[255, 0, 0, 255]; 64 * 64];
    let gif_bytes = build_test_gif(
        64,
        64,
        Repeat::Infinite,
        &[
            GifTestFrame {
                left: 0,
                top: 0,
                width: 64,
                height: 64,
                delay: 10,
                dispose: DisposalMethod::Previous,
                pixels: gif_px.clone(),
            },
            GifTestFrame {
                left: 0,
                top: 0,
                width: 64,
                height: 64,
                delay: 10,
                dispose: DisposalMethod::Keep,
                pixels: gif_px,
            },
        ],
    );
    let gif_err = AnimationStream::open_memory(
        gif_bytes,
        DecodeLimits {
            memory_ceiling_bytes: 96 * 1024,
        },
    );
    assert!(
        matches!(gif_err, Err(DecodeError::OutputMemoryLimit { required, .. }) if required >= 112 * 1024),
        "expected GIF OutputMemoryLimit >= 112 KiB"
    );

    // 64x64 (4096 px) RGBA8 APNG: canvas (16) + backup (16) + frame (4) + canonical (8) + serialized (8) = 52 Bpp (208 KiB).
    let make_apng_frame = || ApngTestFrame {
        width: 64,
        height: 64,
        x_offset: 0,
        y_offset: 0,
        delay_num: 1,
        delay_den: 10,
        dispose_op: 2,
        blend_op: 0,
        raw_pixels: vec![255_u8; 64 * 64 * 4],
    };
    let apng_bytes = build_apng(&ApngTestSpec {
        width: 64,
        height: 64,
        bit_depth: 8,
        color_type: 6,
        num_plays: 0,
        extra_chunks: &[],
        fallback_idat: None,
        frames: &[make_apng_frame(), make_apng_frame()],
    });
    let apng_err = AnimationStream::open_memory(
        apng_bytes,
        DecodeLimits {
            memory_ceiling_bytes: 192 * 1024,
        },
    );
    assert!(
        matches!(apng_err, Err(DecodeError::OutputMemoryLimit { required, .. }) if required >= 208 * 1024),
        "expected APNG OutputMemoryLimit >= 208 KiB"
    );
}

#[test]
fn a_gif_keeps_its_place_when_the_output_does_not_fit() {
    let (red, blue) = ([255, 0, 0, 255], [0, 0, 255, 255]);
    let frame = |size: u16, dispose, color| GifTestFrame {
        left: 0,
        top: 0,
        width: size,
        height: size,
        delay: 10,
        dispose,
        pixels: vec![color; usize::from(size) * usize::from(size)],
    };
    let bytes = build_test_gif(
        32,
        32,
        Repeat::Infinite,
        &[
            frame(32, DisposalMethod::Background, red),
            frame(1, DisposalMethod::Keep, blue),
        ],
    );
    let limits = DecodeLimits::from_memory_ceiling_mib(1);
    let mut stream = AnimationStream::open_memory(bytes, limits)
        .expect("GIF")
        .expect("animation");
    stream.set_target_dimensions(512, 512);
    assert!(matches!(
        stream.next_frame(),
        Err(DecodeError::OutputMemoryLimit { .. })
    ));
    stream.set_target_dimensions(32, 32);
    let frame = stream.next_frame().expect("frame").expect("second frame");
    assert_eq!(frame.index, 1);
    assert_ne!(frame.pixels[..8], [0; 8]);
    assert!(
        frame.pixels[8..].iter().all(|&byte| byte == 0),
        "the first frame was disposed of"
    );
}

/// A backup that grows by a little must not take twice the memory.
#[test]
fn growing_gif_backups_fit_the_memory_that_was_checked() {
    let frame = |width: u16, dispose| GifTestFrame {
        left: 0,
        top: 0,
        width,
        height: 128,
        delay: 10,
        dispose,
        pixels: vec![[255, 0, 0, 255]; usize::from(width) * 128],
    };
    let bytes = build_test_gif(
        256,
        128,
        Repeat::Infinite,
        &[
            frame(256, DisposalMethod::Keep),
            frame(250, DisposalMethod::Previous),
            frame(256, DisposalMethod::Previous),
        ],
    );
    let limits = DecodeLimits::from_memory_ceiling_mib(1);
    let mut stream = AnimationStream::open_memory(bytes, limits)
        .expect("GIF")
        .expect("animation");
    for index in 0..3 {
        let frame = stream.next_frame().expect("frame").expect("three frames");
        assert_eq!(frame.index, index);
    }
}

/// An ICC GIF backup that grows by a column must reserve exact capacity so it
/// does not double past the checked memory ceiling.
#[test]
fn growing_icc_gif_backups_fit_the_memory_that_was_checked() {
    let profile = moxcms::ColorProfile::new_display_p3()
        .encode()
        .expect("Display P3");
    let frame = |width: u16, dispose| GifTestFrame {
        left: 0,
        top: 0,
        width,
        height: 144,
        delay: 10,
        dispose,
        pixels: vec![[255, 0, 0, 255]; usize::from(width) * 144],
    };
    let mut bytes = build_test_gif(
        160,
        144,
        Repeat::Infinite,
        &[
            frame(160, DisposalMethod::Keep),
            frame(159, DisposalMethod::Previous),
            frame(160, DisposalMethod::Previous),
        ],
    );
    let mut extension = b"\x21\xff\x0bICCRGBG1012".to_vec();
    for block in profile.chunks(255) {
        extension.push(u8::try_from(block.len()).expect("GIF block size"));
        extension.extend_from_slice(block);
    }
    extension.push(0);
    let start = 13 + (6 << (bytes[10] & 7));
    bytes.splice(start..start, extension);

    let limits = DecodeLimits::from_memory_ceiling_mib(1);
    let mut stream = AnimationStream::open_memory(bytes, limits)
        .expect("ICC GIF")
        .expect("animation");
    for index in 0..3 {
        let frame = stream.next_frame().expect("frame").expect("three frames");
        assert_eq!(frame.index, index);
    }
}

#[test]
fn webp_initial_decode_checks_canvas_before_allocating() {
    let mut bytes = build_animated_webp(1, 1, 0, &[(40, vec![0; 4]), (40, vec![0; 4])]);
    // Only change the VP8X canvas. Each actual frame is still a single pixel.
    bytes[24..30].copy_from_slice(&[255, 255, 0, 255, 63, 0]);
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    assert!(matches!(
        crate::decode::decoders::decode_memory(&bytes, limits),
        Err(DecodeError::SizeOverflow)
    ));
    assert!(matches!(
        AnimationStream::open_memory(bytes, limits),
        Err(DecodeError::SizeOverflow)
    ));
}

#[test]
fn webp_metadata_is_bounded_before_poster_and_animation_decode() {
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    for tag in [b"ICCP", b"EXIF", b"XMP "] {
        let mut bytes = build_animated_webp(1, 1, 0, &[(40, vec![0; 4]), (40, vec![0; 4])]);
        bytes.extend_from_slice(tag);
        bytes.extend_from_slice(&17_000_000_u32.to_le_bytes());
        let len = u32::try_from(bytes.len() - 8).expect("tiny RIFF");
        bytes[4..8].copy_from_slice(&len.to_le_bytes());
        assert!(matches!(
            crate::decode::decoders::decode_memory(&bytes, limits),
            Err(DecodeError::DecoderMemoryLimit {
                limit: crate::metadata::MAX_METADATA_BYTES
            })
        ));
        assert!(matches!(
            AnimationStream::open_memory(bytes, limits),
            Err(DecodeError::DecoderMemoryLimit { .. })
        ));
    }

    let mut limits = limits;
    limits.memory_ceiling_bytes = 6;
    let chunks = b"RIFF....WEBPICCP\x04\0\0\0abcdEXIF\x04\0\0\0";
    assert!(matches!(
        super::super::webp::read_metadata(chunks, limits),
        Err(DecodeError::DecoderMemoryLimit { .. })
    ));
    limits.memory_ceiling_bytes = 8;
    assert!(matches!(
        super::super::webp::read_metadata(chunks, limits),
        Err(DecodeError::Decoder(_))
    ));
}

#[test]
fn webp_canvas_u32_overflow_is_rejected() {
    assert!(matches!(
        super::super::webp::checked_webp_canvas_bytes(65_536, 16_384),
        Err(DecodeError::SizeOverflow)
    ));
    assert!(matches!(
        super::super::webp::checked_webp_canvas_bytes((u32::MAX / 4) + 1, 1),
        Err(DecodeError::SizeOverflow)
    ));
    assert_eq!(
        super::super::webp::checked_webp_canvas_bytes(1024, 1024).unwrap(),
        4_194_304
    );
}

#[test]
fn jxl_frame_budget_includes_scratch_and_downscale_buffers() {
    // One 65_536-pixel chunk (512 KiB frame) needs 65_536 * 7 * 4 = 1792 KiB f32 scratch -> 2304 KiB total.
    let single_chunk = super::jxl::jxl_frame_budget(65_536, 256, 256, 256, 256, 3, true).unwrap();
    assert!(single_chunk >= 2304 * 1024, "got {single_chunk}");

    // Only frames with alpha need it unpacked.
    let opaque = super::jxl::jxl_frame_budget(65_536, 256, 256, 256, 256, 3, false).unwrap();
    assert_eq!(opaque, 65_536 * (8 + 6 * 4));
    assert_eq!(single_chunk, 65_536 * (8 + 7 * 4));

    // Downscaling holds source pixel_buf + scaled + serialized simultaneously.
    let scaled = super::jxl::jxl_frame_budget(1_000_000, 1_000, 1_000, 900, 900, 1, false).unwrap();
    let expected_output_peak = 1_000_000 * 8 + 2 * (900 * 900 * 8);
    assert!(
        scaled >= expected_output_peak,
        "got {scaled}, expected >= {expected_output_peak}"
    );
}

#[test]
fn avis_memory_budget_and_static_fallback_input_cap() {
    // 64x64 (4096 px) 8-bit 2-frame AVIS: yuv (3) + interleaved (3) + canonical (8) + serialized (8) = 22 Bpp (90_112) + suffix_min_pts (16).
    let track = AvisTestTrack::color(
        1,
        64,
        64,
        1_000,
        vec![(AV1_TILE_4X4_RED, 50), (AV1_TILE_4X4_GREEN, 50)],
    );
    let bytes = build_avis(&[track], &[]);
    let err = AnimationStream::open_memory(
        bytes,
        DecodeLimits {
            memory_ceiling_bytes: 64 * 1024,
        },
    );
    assert!(
        matches!(err, Err(DecodeError::OutputMemoryLimit { required, .. }) if required >= 90_128),
        "expected AVIS OutputMemoryLimit >= 90_128"
    );

    // Static AVIS fallback must check owned input byte copy against memory_ceiling_bytes.
    let small_track = AvisTestTrack::color(
        1,
        4,
        4,
        1_000,
        vec![(AV1_TILE_4X4_RED, 50), (AV1_TILE_4X4_GREEN, 50)],
    );
    let padding = mp4_box(*b"free", &vec![0_u8; 8 * 1024]);
    let mut padded_avis = build_avis(&[small_track], &[]);
    padded_avis.extend_from_slice(&padding);
    let limit = padded_avis.len() - 1;
    let fallback_err = crate::decode::decoders::decode_memory(
        &padded_avis,
        DecodeLimits {
            memory_ceiling_bytes: limit,
        },
    );
    assert!(
        matches!(
            fallback_err,
            Err(DecodeError::OutputMemoryLimit { .. } | DecodeError::DecoderMemoryLimit { .. })
        ),
        "expected static AVIS fallback memory limit error"
    );
}

// Two-frame 2x1 animations with associated alpha, encoded by `cjxl --premultiply=1`
// (libjxl 0.13.0) from an APNG whose first frame holds a half-transparent and an
// opaque pixel. Lossless (`-d 0`) files keep the original profile, lossy (`-d 1`)
// files are XYB. `-x color_space` tags PQ, HLG and linear sRGB.
const JXL_ASSOC_GRAY: &[u8] = &[
    255, 10, 0, 112, 193, 0, 6, 64, 20, 183, 4, 8, 0, 32, 10, 0, 0, 68, 0, 75, 24, 139, 21, 194,
    73, 38, 194, 5, 14, 0, 4, 0, 32, 127, 68, 15, 8, 0, 32, 74, 0, 0, 80, 0, 75, 24, 139, 21, 194,
    9, 108, 92, 194, 249, 2, 7, 0, 4, 128, 200, 200, 213, 219, 32,
];
const JXL_ASSOC_SRGB: &[u8] = &[
    255, 10, 0, 112, 193, 0, 6, 64, 19, 8, 0, 32, 10, 0, 0, 92, 0, 75, 24, 139, 21, 194, 9, 108,
    92, 134, 250, 2, 34, 0, 28, 82, 247, 53, 1, 28, 165, 67, 193, 0, 8, 0, 32, 74, 0, 0, 96, 0, 75,
    24, 139, 21, 194, 17, 236, 152, 20, 199, 5, 68, 0, 128, 100, 132, 157, 105, 252, 111, 154, 231,
    47, 3,
];
const JXL_ASSOC_PQ: &[u8] = &[
    255, 10, 0, 112, 193, 0, 6, 64, 144, 71, 143, 56, 28, 0, 0, 0, 0, 2, 8, 0, 32, 10, 0, 0, 92, 0,
    75, 24, 139, 21, 194, 9, 108, 92, 134, 250, 2, 34, 0, 28, 82, 247, 53, 1, 28, 165, 67, 193, 0,
    8, 0, 32, 74, 0, 0, 96, 0, 75, 24, 139, 21, 194, 17, 236, 152, 20, 199, 5, 68, 0, 128, 100,
    132, 157, 105, 252, 111, 154, 231, 47, 3,
];
const JXL_ASSOC_HLG: &[u8] = &[
    255, 10, 0, 112, 193, 0, 6, 64, 144, 103, 32, 208, 99, 0, 0, 0, 0, 8, 8, 0, 32, 10, 0, 0, 92,
    0, 75, 24, 139, 21, 194, 9, 108, 92, 134, 250, 2, 34, 0, 28, 82, 247, 53, 1, 28, 165, 67, 193,
    0, 8, 0, 32, 74, 0, 0, 96, 0, 75, 24, 139, 21, 194, 17, 236, 152, 20, 199, 5, 68, 0, 128, 100,
    132, 157, 105, 252, 111, 154, 231, 47, 3,
];
const JXL_ASSOC_XYB_SDR: &[u8] = &[
    255, 10, 0, 112, 193, 0, 6, 192, 19, 0, 76, 0, 81, 128, 2, 0, 200, 0, 181, 159, 224, 37, 140,
    205, 246, 92, 40, 24, 36, 36, 28, 122, 92, 222, 156, 1, 212, 223, 28, 15, 33, 124, 96, 177,
    170, 168, 36, 145, 16, 97, 231, 74, 18, 32, 116, 94, 238, 191, 128, 55, 0, 246, 210, 3, 52, 0,
    25, 4, 0, 140, 0, 81, 162, 0, 0, 228, 0, 181, 159, 224, 37, 140, 205, 246, 92, 40, 24, 36, 36,
    156, 193, 198, 133, 231, 60, 3, 232, 215, 156, 99, 95, 60, 25, 168, 102, 84, 146, 72, 73, 228,
    237, 204, 75, 128, 194, 170, 162, 243, 18, 232, 2, 176, 139, 76, 96, 0, 80, 113, 249, 21, 56,
    0, 96, 9,
];
const JXL_ASSOC_XYB_LINEAR: &[u8] = &[
    255, 10, 0, 112, 193, 0, 6, 192, 80, 180, 18, 0, 76, 0, 81, 128, 2, 0, 184, 0, 181, 159, 224,
    37, 140, 205, 246, 92, 40, 24, 36, 36, 28, 122, 92, 222, 156, 1, 212, 223, 156, 21, 38, 62, 8,
    178, 106, 168, 36, 145, 10, 113, 55, 185, 128, 224, 20, 237, 11, 116, 0, 46, 178, 64, 0, 24, 0,
    140, 0, 81, 162, 0, 0, 224, 0, 181, 159, 224, 37, 140, 205, 246, 92, 40, 24, 36, 36, 156, 193,
    198, 133, 231, 60, 3, 232, 215, 28, 108, 95, 188, 25, 168, 38, 84, 146, 72, 73, 228, 237, 228,
    141, 2, 139, 146, 162, 63, 3, 118, 0, 204, 168, 5, 20, 0, 35, 30, 62, 1, 151, 0, 52,
];
const JXL_ASSOC_XYB_PQ: &[u8] = &[
    255, 10, 0, 112, 193, 0, 6, 192, 144, 71, 143, 56, 28, 0, 0, 0, 0, 2, 0, 84, 0, 81, 128, 2, 0,
    208, 0, 181, 159, 224, 37, 140, 205, 246, 92, 40, 24, 36, 36, 156, 194, 198, 5, 209, 120, 6,
    144, 191, 57, 226, 199, 99, 64, 53, 168, 36, 177, 0, 194, 206, 33, 0, 68, 137, 232, 60, 220,
    255, 29, 240, 34, 0, 91, 161, 24, 2, 45, 0, 18, 0, 148, 0, 81, 162, 0, 0, 252, 0, 181, 159,
    224, 37, 140, 205, 246, 92, 40, 24, 36, 36, 156, 194, 198, 5, 241, 246, 4, 80, 191, 230, 156,
    185, 179, 55, 249, 128, 106, 80, 73, 98, 1, 34, 111, 135, 7, 128, 40, 21, 43, 139, 218, 93, 1,
    175, 1, 112, 35, 38, 15, 0, 75, 0, 12, 226, 155, 86, 129, 242, 0, 108, 2,
];
const JXL_ASSOC_XYB_HLG: &[u8] = &[
    255, 10, 0, 112, 193, 0, 6, 192, 144, 103, 32, 208, 99, 0, 0, 0, 0, 8, 0, 84, 0, 81, 128, 2, 0,
    216, 0, 181, 159, 224, 37, 140, 205, 246, 92, 40, 24, 36, 36, 28, 130, 243, 38, 165, 206, 231,
    0, 230, 111, 30, 190, 101, 116, 32, 234, 83, 73, 34, 49, 130, 183, 253, 142, 131, 75, 66, 81,
    185, 251, 19, 240, 10, 128, 243, 50, 27, 96, 1, 64, 167, 8, 0, 148, 0, 81, 162, 0, 0, 240, 0,
    181, 159, 224, 37, 140, 205, 246, 92, 40, 24, 36, 36, 28, 194, 198, 133, 231, 247, 4, 80, 191,
    230, 228, 218, 216, 205, 29, 176, 170, 84, 146, 72, 77, 228, 237, 240, 128, 65, 89, 152, 42,
    38, 94, 4, 38, 1, 56, 139, 69, 19, 216, 0, 80, 113, 237, 67, 96, 24, 128, 38,
];

#[test]
fn animated_jxl_associated_alpha_matches_static_poster_support() {
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    for (name, bytes) in [
        ("original-profile gray", JXL_ASSOC_GRAY),
        ("original-profile sRGB", JXL_ASSOC_SRGB),
        ("original-profile PQ", JXL_ASSOC_PQ),
        ("original-profile HLG", JXL_ASSOC_HLG),
        ("XYB SDR", JXL_ASSOC_XYB_SDR),
        ("XYB linear", JXL_ASSOC_XYB_LINEAR),
    ] {
        let poster = crate::decode::decode_memory(bytes, limits).expect(name);
        let mut expected = [0.0_f32; 8];
        poster
            .store
            .read_canonical_row_range_rgba_f32(0, 0, &mut expected)
            .expect("poster row");
        let mut stream = AnimationStream::open_memory(bytes.to_vec(), limits)
            .expect(name)
            .expect("animated JXL");
        let frame = stream.next_frame().expect(name).expect("first frame");
        // Playback converts like the static decoder, so the first frame
        // matches the poster exactly.
        let actual = [0, 1]
            .map(|x| decode_rgba16f_pixel(&frame.pixels, 2, x, 0))
            .as_flattened()
            .to_vec();
        assert_eq!(actual, expected, "{name} pixels");
        assert!(
            (f64::from(frame.source_peak_nits) - poster.source_peak.nits()).abs() < 1e-3,
            "{name} peak"
        );
        assert!(stream.next_frame().expect(name).is_some(), "{name} frame 2");
    }
    for (name, bytes) in [("XYB PQ", JXL_ASSOC_XYB_PQ), ("XYB HLG", JXL_ASSOC_XYB_HLG)] {
        assert!(
            matches!(
                crate::decode::decode_memory(bytes, limits),
                Err(DecodeError::UnsupportedAssociatedAlphaEncoding)
            ),
            "{name} poster"
        );
        assert!(
            matches!(
                AnimationStream::open_memory(bytes.to_vec(), limits),
                Err(DecodeError::UnsupportedAssociatedAlphaEncoding)
            ),
            "{name} animation"
        );
    }
}

#[test]
#[expect(clippy::too_many_lines)]
fn apng_parallel_bands_icc_blend_dispose_rotate_and_hdr16_match_exact() {
    use std::io::Write;
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    let (width, height) = (280_u32, 260_u32); // 72_800 px > CHUNK_PIXELS (exercises parallel bands)
    let count = usize::try_from(width * height).expect("pixel count");

    // Build an iCCP chunk containing Display P3.
    let p3_icc = moxcms::ColorProfile::new_display_p3()
        .encode()
        .expect("encode p3 icc");
    let mut iccp = Vec::new();
    iccp.extend_from_slice(b"Display P3\0");
    iccp.push(0); // zlib deflate
    let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    enc.write_all(&p3_icc).expect("zlib icc");
    iccp.extend_from_slice(&enc.finish().expect("finish zlib"));

    // EXIF Orientation = 6 (Rotate90 CW).
    let exif_tiff: Vec<u8> = vec![
        b'I', b'I', 0x2A, 0x00, 0x08, 0x00, 0x00, 0x00, 0x01, 0x00, 0x12, 0x01, 0x03, 0x00, 0x01,
        0x00, 0x00, 0x00, 0x06, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    ];

    let mut f0_raw = Vec::with_capacity(count * 4);
    for idx in 0..count {
        let red = u8::try_from((idx * 17 + 13) % 256).expect("r");
        let green = u8::try_from((idx * 31 + 7) % 256).expect("g");
        let blue = u8::try_from((idx * 53 + 29) % 256).expect("b");
        let alpha = if idx % 11 == 0 { 0 } else { 255 };
        f0_raw.extend_from_slice(&[red, green, blue, alpha]);
    }
    // Frame 1: semi-transparent green overlay blended Over frame 0, then disposed to Previous.
    let f1_raw = [0, 200, 0, 128].repeat(count);
    // Frame 2: partial sub-rect after DisposeOp::Previous so f0 restoration is visible outside f2.
    let f2_raw = [0, 0, 255, 255].repeat(10 * 10);
    // Frame 3: full-canvas BlendOp::Source after DisposeOp::Background (exercises skip_disposal).
    let f3_raw = [200, 100, 50, 255].repeat(count);

    let bytes = build_apng(&ApngTestSpec {
        width,
        height,
        bit_depth: 8,
        color_type: 6,
        num_plays: 1,
        extra_chunks: &[(*b"iCCP", iccp), (*b"eXIf", exif_tiff)],
        fallback_idat: None,
        frames: &[
            ApngTestFrame {
                width,
                height,
                x_offset: 0,
                y_offset: 0,
                delay_num: 1,
                delay_den: 25,
                dispose_op: 0, // None
                blend_op: 0,   // Source
                raw_pixels: f0_raw,
            },
            ApngTestFrame {
                width,
                height,
                x_offset: 0,
                y_offset: 0,
                delay_num: 1,
                delay_den: 25,
                dispose_op: 2, // Previous (saves f0)
                blend_op: 1,   // Over
                raw_pixels: f1_raw,
            },
            ApngTestFrame {
                width: 10,
                height: 10,
                x_offset: 0,
                y_offset: 0,
                delay_num: 1,
                delay_den: 25,
                dispose_op: 1, // Background on 10x10
                blend_op: 0,   // Source
                raw_pixels: f2_raw,
            },
            ApngTestFrame {
                width,
                height,
                x_offset: 0,
                y_offset: 0,
                delay_num: 1,
                delay_den: 25,
                dispose_op: 0,
                blend_op: 0,
                raw_pixels: f3_raw,
            },
        ],
    });

    // Frame 0 of rotated Display P3 ICC APNG must match static decode pixel-for-pixel.
    let still = crate::decode::decode_memory(&bytes, limits).expect("static ICC APNG");
    assert_eq!((still.width, still.height), (height, width));
    let mut stream = AnimationStream::open_memory(bytes, limits)
        .expect("open ICC APNG")
        .expect("is animated");
    let fr0 = stream.next_frame().expect("fr0").expect("some");
    assert_eq!((fr0.width, fr0.height), (height, width));
    let mut still_row = vec![0.0_f32; usize::try_from(height).expect("w") * 4];
    for row_y in [0_u32, 1, 139, width - 1] {
        still
            .store
            .read_canonical_row_range_rgba_f32(row_y, 0, &mut still_row)
            .expect("row");
        for col_x in [0_u32, 13, 129, height - 1] {
            let actual = decode_rgba16f_pixel(&fr0.pixels, height, col_x, row_y);
            let base = usize::try_from(col_x).expect("x") * 4;
            let expected = [
                still_row[base],
                still_row[base + 1],
                still_row[base + 2],
                still_row[base + 3],
            ];
            assert_rgba_approx(actual, expected, 1e-4);
        }
    }

    let fr1 = stream.next_frame().expect("fr1").expect("some");
    assert_ne!(fr1.pixels, fr0.pixels, "fr1 should blend green Over f0");

    // Frame 2 restored f0 via DisposeOp::Previous outside the 10x10 top-left source rect.
    // Under Rotate90 CW, source (200, 150) maps to oriented (height - 1 - 150, 200) = (109, 200).
    let fr2 = stream.next_frame().expect("fr2").expect("some");
    let restored_px = decode_rgba16f_pixel(&fr2.pixels, height, height - 1 - 150, 200);
    let initial_px = decode_rgba16f_pixel(&fr0.pixels, height, height - 1 - 150, 200);
    assert_eq!(
        restored_px, initial_px,
        "DisposeOp::Previous must restore exact f0 pixels"
    );

    // Frame 3: downscale target exercises scaling path on rotated canvas.
    stream.set_target_dimensions(height / 2, width / 2);
    let fr3 = stream.next_frame().expect("fr3").expect("some");
    assert_eq!((fr3.width, fr3.height), (height / 2, width / 2));
    assert!(decode_rgba16f_pixel(&fr3.pixels, height / 2, 0, 0)[0] > 0.3);

    // Large 16-bit HDR PQ APNG (>= 65_536 samples) exercises cached 16-bit LUT + HDR stats.
    let cicp = vec![9_u8, 16, 0, 1]; // BT.2020 PQ full range
    let mut hdr_frame0 = Vec::with_capacity(count * 6);
    for idx in 0..count {
        let code: u16 = if idx % 2 == 0 { 49_000 } else { 32_768 };
        for _ in 0..3 {
            hdr_frame0.extend_from_slice(&code.to_be_bytes());
        }
    }
    let hdr_frame1 = hdr_frame0.clone();
    let pq_bytes = build_apng(&ApngTestSpec {
        width,
        height,
        bit_depth: 16,
        color_type: 2,
        num_plays: 1,
        extra_chunks: &[(*b"cICP", cicp)],
        fallback_idat: None,
        frames: &[
            ApngTestFrame {
                width,
                height,
                x_offset: 0,
                y_offset: 0,
                delay_num: 1,
                delay_den: 25,
                dispose_op: 0,
                blend_op: 0,
                raw_pixels: hdr_frame0,
            },
            ApngTestFrame {
                width,
                height,
                x_offset: 0,
                y_offset: 0,
                delay_num: 1,
                delay_den: 25,
                dispose_op: 0,
                blend_op: 0,
                raw_pixels: hdr_frame1,
            },
        ],
    });
    let pq_still = crate::decode::decode_memory(&pq_bytes, limits).expect("static PQ16 APNG");
    let mut pq_stream = AnimationStream::open_memory(pq_bytes, limits)
        .expect("open PQ16 APNG")
        .expect("is animated");
    let pq0 = pq_stream.next_frame().expect("pq0").expect("some");
    let pq1 = pq_stream.next_frame().expect("pq1").expect("some");
    assert_eq!(pq0.pixels, pq1.pixels);
    assert_eq!(
        pq0.source_peak_nits.to_bits(),
        pq1.source_peak_nits.to_bits()
    );
    assert!(
        (f64::from(pq0.source_peak_nits) - pq_still.source_peak.nits()).abs() < 1e-3,
        "PQ16 APNG peak {} != static {}",
        pq0.source_peak_nits,
        pq_still.source_peak.nits()
    );
}

#[test]
fn gif_indexed_local_palette_oob_index_disposal_downscale_and_rewind() {
    let mut bytes = Vec::new();
    {
        // Global palette: only 2 colors (idx 0 = red, idx 1 = green).
        let global_palette = [255_u8, 0, 0, 0, 255, 0];
        let mut encoder = gif::Encoder::new(&mut bytes, 4, 2, &global_palette).expect("gif enc");
        encoder.set_repeat(gif::Repeat::Infinite).expect("repeat");

        // Frame 0: global palette, all red (idx 0), Keep.
        let mut f0 = gif::Frame::from_indexed_pixels(4, 2, vec![0; 8], None);
        f0.delay = 5;
        f0.dispose = DisposalMethod::Keep;
        encoder.write_frame(&f0).expect("f0");

        // Frame 1: local 2-color palette (idx 0 = blue, idx 1 = white), transparent = Some(1),
        // pixel 0 = idx 0 (blue), pixel 1 = idx 1 (transparent -> stays red),
        // pixel 2 = idx 3 (out-of-range >= 2 -> must act transparent -> stays red),
        // pixel 3 = idx 0 (blue). Dispose = Previous (restores red canvas for frame 2).
        let mut f1 = gif::Frame::from_indexed_pixels(4, 1, vec![0, 1, 3, 0], Some(1));
        f1.palette = Some(vec![0, 0, 255, 255, 255, 255]);
        f1.delay = 5;
        f1.dispose = DisposalMethod::Previous;
        encoder.write_frame(&f1).expect("f1");

        // Frame 2: global palette, single green pixel at (1, 0), Dispose = Background.
        let mut f2 = gif::Frame::from_indexed_pixels(1, 1, vec![1], None);
        f2.left = 1;
        f2.top = 0;
        f2.delay = 5;
        f2.dispose = DisposalMethod::Background;
        encoder.write_frame(&f2).expect("f2");

        // Frame 3: transparent pixel at (1, 0) reveals Background-cleared pixel.
        let mut f3 = gif::Frame::from_indexed_pixels(1, 1, vec![0], Some(0));
        f3.left = 1;
        f3.top = 0;
        f3.delay = 5;
        f3.dispose = DisposalMethod::Keep;
        encoder.write_frame(&f3).expect("f3");
    }

    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    let mut stream = AnimationStream::open_memory(bytes, limits)
        .expect("open gif")
        .expect("is animated");
    let red = expected_srgb_to_bt2020_premul([255, 0, 0, 255]);
    let green = expected_srgb_to_bt2020_premul([0, 255, 0, 255]);
    let blue = expected_srgb_to_bt2020_premul([0, 0, 255, 255]);

    let fr0 = stream.next_frame().expect("f0").expect("some");
    let fr1 = stream.next_frame().expect("f1").expect("some");
    assert_rgba_approx(decode_rgba16f_pixel(&fr1.pixels, 4, 0, 0), blue, 1e-3);
    assert_rgba_approx(decode_rgba16f_pixel(&fr1.pixels, 4, 1, 0), red, 1e-3);
    assert_rgba_approx(decode_rgba16f_pixel(&fr1.pixels, 4, 2, 0), red, 1e-3);
    assert_rgba_approx(decode_rgba16f_pixel(&fr1.pixels, 4, 3, 0), blue, 1e-3);

    // Frame 2: Previous restored (0,0) back to red, and blitted green at (1,0).
    let fr2 = stream.next_frame().expect("f2").expect("some");
    assert_rgba_approx(decode_rgba16f_pixel(&fr2.pixels, 4, 0, 0), red, 1e-3);
    assert_rgba_approx(decode_rgba16f_pixel(&fr2.pixels, 4, 1, 0), green, 1e-3);

    // Frame 3: Background cleared (1,0) to transparent [0,0,0,0].
    let fr3 = stream.next_frame().expect("f3").expect("some");
    assert_rgba_approx(decode_rgba16f_pixel(&fr3.pixels, 4, 1, 0), [0.0; 4], 1e-6);
    assert_rgba_approx(decode_rgba16f_pixel(&fr3.pixels, 4, 0, 0), red, 1e-3);
    assert!(stream.next_frame().expect("eof").is_none());

    // Rewind must reproduce frame 0 and frame 1 bit-for-bit, and downscaling works.
    stream.rewind().expect("rewind");
    assert_eq!(
        stream.next_frame().expect("f0'").expect("some").pixels,
        fr0.pixels
    );
    assert_eq!(
        stream.next_frame().expect("f1'").expect("some").pixels,
        fr1.pixels
    );
    stream.set_target_dimensions(2, 1);
    let scaled = stream.next_frame().expect("scaled").expect("some");
    assert_eq!((scaled.width, scaled.height), (2, 1));
}
