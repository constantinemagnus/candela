//! Compares the batched conversion of whole bands with the scalar functions.

use super::super::gain_map::{
    AlternateColor, GainMapEquation, GainMapMetadata, GainMapPixels, IsoChannel,
};
use super::*;

/// The samples, preview bits and statistics of an image.
type Band = (Vec<u16>, Vec<u32>, PixelStats);

fn raw_image(
    (width, height): (u32, u32),
    pixels: PixelData,
    alpha: AlphaMode,
    color: ColorSpec,
) -> RawImage<'static> {
    let linear_floats = matches!(pixels, PixelData::F32 { .. });
    RawImage {
        svg: None,
        width,
        height,
        pixels,
        alpha,
        is_cmyk: false,
        orientation: Orientation::Identity,
        color,
        intensity_target: SourceIntensityTarget::FALLBACK,
        linear_unit: None,
        exif: None,
        xmp: None,
        sanitize_non_finite: linear_floats,
        clamp_to_nominal_range: !linear_floats,
        gain_map: None,
    }
}

/// The samples, preview and statistics of `raw` as one band.
fn band(
    raw: &RawImage<'_>,
    conversion: &Conversion,
    downsample: u32,
    table: Option<&[f32]>,
) -> Band {
    let (width, height) = raw.orientation.oriented_dimensions(raw.width, raw.height);
    let count = checked_pixel_count(width, height).expect("size");
    let mut samples = vec![0; count * raw.alpha.stored_channels()];
    let coarse = width.div_ceil(downsample) * height.div_ceil(downsample);
    let mut preview = vec![[0.0; 4]; usize_from_u32(coarse)];
    let stats = convert_band(
        raw,
        &mut samples,
        &mut preview,
        0,
        width,
        height,
        downsample,
        &conversion.processor,
        conversion.color_channels,
        conversion.gain_map.as_ref(),
        table,
    )
    .expect("convert band");
    (samples, bytemuck::cast_vec(preview), stats)
}

/// The linear pixels of an image, before the gamut matrix, in the order of
/// `sources`.
fn scalar_linear_pixels(
    raw: &RawImage<'_>,
    conversion: &Conversion,
    sources: &[(usize, usize)],
    alphas: &[f32],
    unpremultiply: bool,
) -> Vec<[f32; 3]> {
    let sample = |pixel: usize, channel: usize, narrow: bool| {
        let (x, y) = sources[pixel];
        let index = y * usize_from_u32(raw.width) + x;
        conversion.processor.prepare_sample(
            raw.pixels.sample_f32(index, channel),
            alphas[pixel],
            narrow.then(|| raw.pixels.narrow_range_params()),
            unpremultiply,
        )
    };
    let channels = [0, 1, 2].map(|channel| channel.min(conversion.color_channels - 1));
    match &conversion.processor.kind {
        ColorTransformKind::Direct {
            transfer,
            narrow_range,
            naive_cmyk,
            ..
        } => (0..sources.len())
            .map(|pixel| {
                channels.map(|channel| {
                    if *naive_cmyk {
                        let ink = |channel| sample(pixel, channel, false).clamp(0.0, 1.0);
                        transfer.to_linear((1.0 - ink(channel)) * (1.0 - ink(3)))
                    } else {
                        transfer.to_linear(sample(pixel, channel, *narrow_range))
                    }
                })
            })
            .collect(),
        ColorTransformKind::MoxCms { transform, .. } => {
            assert!(sources.len() <= CHUNK_PIXELS);
            let input: Vec<f32> = (0..sources.len())
                .flat_map(|pixel| channels.map(|channel| sample(pixel, channel, false)))
                .collect();
            let mut output = vec![[0.0; 3]; sources.len()];
            transform
                .transform(&input, output.as_flattened_mut())
                .expect("transform");
            output
        }
    }
}

/// [`band`] one pixel at a time, with only the scalar functions.
fn scalar_band(raw: &RawImage<'_>, conversion: &Conversion, downsample: u32) -> Band {
    let (out_w, out_h) = raw.orientation.oriented_dimensions(raw.width, raw.height);
    let [width, height, src_width, src_height, downsample] =
        [out_w, out_h, raw.width, raw.height, downsample].map(usize_from_u32);
    let processor = &conversion.processor;
    let opaque = raw.alpha == AlphaMode::Opaque;
    let sources: Vec<_> = (0..height)
        .flat_map(|y| (0..width).map(move |x| (x, y)))
        .map(|(x, y)| raw.orientation.source_coords(x, y, width, height))
        .collect();
    let alpha = |&(x, y): &(usize, usize)| {
        let sample = |channel| raw.pixels.sample_f32(y * src_width + x, channel);
        if opaque {
            1.0
        } else {
            finite_alpha(sample(conversion.color_channels))
        }
    };
    let alphas: Vec<f32> = sources.iter().map(alpha).collect();
    let (direct, linear, matrix) = match &processor.kind {
        ColorTransformKind::Direct {
            transfer, matrix, ..
        } => (true, *transfer == TransferSpec::Linear, matrix.as_ref()),
        ColorTransformKind::MoxCms { .. } => (false, false, None),
    };
    let premultiplied = processor.associated && linear && conversion.gain_map.is_none();
    let unpremultiply = processor.associated && !premultiplied;
    let mut pixels = scalar_linear_pixels(raw, conversion, &sources, &alphas, unpremultiply);

    let coarse_width = width.div_ceil(downsample);
    let mut sums = vec![[0.0_f64; 4]; coarse_width * height.div_ceil(downsample)];
    let mut preview = vec![[0.0; 4]; sums.len()];
    let mut stats = PixelStats::EMPTY;
    let mut samples = Vec::new();
    for (pixel, (rgb, &alpha)) in pixels.iter_mut().zip(&alphas).enumerate() {
        if let Some(gain_map) = &conversion.gain_map {
            if direct {
                processor.normalize_with_weights(rgb, processor.base_luma_weights);
            }
            let (x, y) = sources[pixel];
            *rgb = gain_map.apply_pixel(*rgb, x, y, src_width, src_height);
        } else {
            if let Some(matrix) = matrix {
                *rgb = mat3_mul_vec3_f32(matrix, *rgb);
            }
            processor.normalize(rgb);
        }
        let stored = if premultiplied {
            add_premultiplied_stats(&mut stats, rgb, alpha);
            *rgb
        } else {
            if alpha > 0.0 {
                stats.add(rgb);
            }
            premultiply(rgb, alpha)
        };
        samples.extend(stored.map(|value| half::f16::from_f32(value).to_bits()));
        if !opaque {
            samples.push(half::f16::from_f32(alpha).to_bits());
        }
        if downsample > 1 {
            let cell = pixel / width / downsample * coarse_width + pixel % width / downsample;
            accumulate_coarse_pixel(&mut sums[cell], &stored, alpha, opaque);
        } else if premultiplied {
            preview[pixel] = coarse_pixel_unit(rgb, alpha, false);
        } else if alpha > 0.0 {
            preview[pixel] = [rgb[0], rgb[1], rgb[2], alpha];
        }
    }
    if downsample > 1 {
        let rows = sums
            .chunks(coarse_width)
            .zip(preview.chunks_mut(coarse_width));
        for (y, (sums, preview)) in rows.enumerate() {
            let rows = downsample.min(height - y * downsample);
            finish_preview_row(sums, preview, width, downsample, rows, opaque);
        }
    }
    (samples, bytemuck::cast_vec(preview), stats)
}

fn assert_same_band(actual: &Band, expected: &Band, name: &str) {
    // Not `assert_eq!`, which would print every pixel.
    assert!(actual.0 == expected.0, "{name}: samples");
    assert!(actual.1 == expected.1, "{name}: preview");
    assert_eq!(actual.2.histogram, expected.2.histogram, "{name}");
    assert_eq!(actual.2.peak.to_bits(), expected.2.peak.to_bits(), "{name}");
}

fn prepare(raw: &mut RawImage<'_>) -> Conversion {
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    Conversion::prepare(raw, limits.memory_ceiling_bytes, limits, &|| Rendition::Hdr)
        .expect("prepare conversion")
}

const SIZE: (u32, u32) = (61, 43);

/// `raw` with a gain map that has fewer pixels than the image.
fn with_gain_map(raw: RawImage<'static>, maximums: [f64; 3]) -> RawImage<'static> {
    let channels = maximums
        .map(|maximum| IsoChannel::validated(0.0, maximum, 1.5, 0.01, 0.02).expect("channel"));
    let metadata = GainMapMetadata {
        use_base_color_space: false,
        equation: GainMapEquation::Iso21496 {
            channels,
            base_headroom: 0.0,
            alternate_headroom: 2.0,
        },
        alternate_color: Some(AlternateColor::Primaries(Primaries::DISPLAY_P3)),
    };
    RawImage {
        gain_map: Some(GainMapCandidate::Deferred {
            metadata,
            decode: Box::new(|_, _| GainMapPixels::from_u8(3, 2, 1, &[0, 80, 160, 255, 30, 7])),
        }),
        ..raw
    }
}

/// An image for each path of the conversion.
fn images() -> Vec<(&'static str, RawImage<'static>)> {
    let codes = |channels: usize| {
        let count = 61 * 43 * channels;
        (0..count).map(|index| u16::try_from(index * 7_919 % 65_536).expect("16-bit code"))
    };
    // Samples include 0 and the largest code, also as alpha.
    let rgb8 = |channels| PixelData::U8 {
        samples: codes(channels).map(|code| code.to_le_bytes()[1]).collect(),
        channels,
    };
    let rgb16 = |channels| PixelData::U16 {
        samples: codes(channels).collect(),
        channels,
    };
    let floats = |channels| PixelData::F32 {
        samples: codes(channels)
            .map(|code| match code % 41 {
                0 => f32::NAN,
                1 => f32::INFINITY,
                2 => 0.0,
                _ => f32::from(code) / 40_000.0 - 0.1,
            })
            .collect(),
        channels,
    };
    let (opaque, straight, associated) = (
        AlphaMode::Opaque,
        AlphaMode::Straight,
        AlphaMode::Associated,
    );
    let cicp = |transfer, full| ColorSpec::from_cicp(1, transfer, 0, full).expect("supported CICP");
    let icc = || {
        let profile = ColorProfile::new_display_p3().encode();
        ColorSpec::Icc(profile.expect("encode ICC"))
    };
    let raw = |pixels, alpha, color| raw_image(SIZE, pixels, alpha, color);
    let mut cases = vec![
        ("8-bit", raw(rgb8(3), opaque, ColorSpec::srgb())),
        ("unused channel", raw(rgb8(4), opaque, ColorSpec::srgb())),
        ("alpha", raw(rgb8(4), straight, ColorSpec::srgb())),
        ("gray alpha", raw(rgb8(2), straight, cicp(4, true))),
        ("narrow", raw(rgb8(3), opaque, cicp(1, false))),
        ("associated", raw(rgb8(4), associated, ColorSpec::srgb())),
        (
            "associated linear",
            raw(rgb8(4), associated, cicp(8, false)),
        ),
        ("16-bit PQ", raw(rgb16(3), opaque, cicp(16, true))),
        ("HLG", raw(rgb8(4), straight, cicp(18, false))),
        ("floats", raw(floats(3), opaque, cicp(8, true))),
        ("float alpha", raw(floats(4), associated, cicp(8, true))),
        ("encoded floats", raw(floats(4), associated, cicp(13, true))),
        ("ICC", raw(rgb8(3), opaque, icc())),
        ("ICC alpha", raw(rgb16(4), straight, icc())),
        (
            "gain map",
            with_gain_map(raw(rgb8(4), straight, ColorSpec::srgb()), [2.0; 3]),
        ),
        (
            "gain map with ICC",
            with_gain_map(raw(rgb8(3), opaque, icc()), [1.0, 2.0, 3.0]),
        ),
    ];
    cases.push((
        "CMYK",
        RawImage {
            is_cmyk: true,
            ..raw(rgb8(4), opaque, ColorSpec::srgb())
        },
    ));
    cases
}

/// Rows, batches, preview cells and rotated runs all end at different pixels.
#[test]
fn bands_match_the_scalar_functions_bit_for_bit() {
    const ORIENTATIONS: [Orientation; 8] = [
        Orientation::Identity,
        Orientation::FlipHorizontal,
        Orientation::Rotate180,
        Orientation::FlipVertical,
        Orientation::Transpose,
        Orientation::Rotate90,
        Orientation::Transverse,
        Orientation::Rotate270,
    ];
    for (name, mut raw) in images() {
        let conversion = prepare(&mut raw);
        assert_eq!(conversion.gain_map.is_some(), name.contains("gain"));
        let table = integer_transfer_table(
            &raw,
            &conversion.processor,
            conversion.color_channels,
            conversion.gain_map.as_ref(),
        )
        .expect("table");
        for orientation in ORIENTATIONS {
            raw.orientation = orientation;
            for downsample in [1, 3] {
                let actual = band(&raw, &conversion, downsample, table.as_deref());
                let expected = scalar_band(&raw, &conversion, downsample);
                let name = format!("{name}, {orientation:?}, 1/{downsample}");
                assert_same_band(&actual, &expected, &name);
            }
        }
    }
}

#[test]
fn integer_transfer_tables_match_the_scalar_transfer_at_every_code() {
    // Exercise every code in each channel, with distinct values for R, G and B.
    let codes = |channels: usize| {
        (0..=u16::MAX).flat_map(move |code| {
            let channels = [code, !code, code.rotate_left(5), code.rotate_left(9)]
                .into_iter()
                .take(channels);
            channels.collect::<Vec<_>>()
        })
    };
    let u8_samples = |channels| PixelData::U8 {
        samples: codes(channels).map(|code| code.to_le_bytes()[0]).collect(),
        channels,
    };
    let u16_samples = |channels| PixelData::U16 {
        samples: codes(channels).collect(),
        channels,
    };
    let (opaque, straight) = (AlphaMode::Opaque, AlphaMode::Straight);
    for (pixels, alpha, primaries, transfer, full_range) in [
        (u8_samples(3), opaque, 1, 13, true),
        (u16_samples(3), opaque, 9, 16, true),
        (u8_samples(4), straight, 1, 1, false),
        (u16_samples(1), opaque, 1, 13, true),
        (u16_samples(4), straight, 9, 18, false),
    ] {
        let color = ColorSpec::from_cicp(primaries, transfer, 0, full_range).expect("CICP");
        let mut raw = raw_image((256, 256), pixels, alpha, color);
        let conversion = prepare(&mut raw);
        let table =
            integer_transfer_table(&raw, &conversion.processor, conversion.color_channels, None)
                .expect("build transfer table")
                .expect("images with more samples than codes use a table");
        assert_same_band(
            &band(&raw, &conversion, 1, Some(&table)),
            &band(&raw, &conversion, 1, None),
            &format!("transfer {transfer}"),
        );
    }
}

#[test]
fn conversion_buffers_fit_the_memory_estimate() {
    for codes in [256_usize, 65_536] {
        for color_channels in [1, 3] {
            // The smallest image that gets a table of this size.
            let pixels = codes.div_ceil(color_channels);
            let buffers = codes * size_of::<f32>()
                + pixels.min(CHUNK_PIXELS) * (size_of::<[f32; 3]>() + size_of::<f32>());
            let width = u32::try_from(pixels).expect("width");
            let estimate = estimated_conversion_scratch_bytes(width, 1).expect("estimate");
            assert!(
                u64_from_usize(buffers) <= estimate,
                "{codes} {color_channels}"
            );
        }
    }
}

#[test]
fn preview_sums_follow_the_output_order() {
    let values = [1.0e-11_f32, 65_504.0, -65_504.0];
    let sum = |values: [f32; 3]| values.map(f64::from).into_iter().fold(0.0, |a, b| a + b);
    let [first, second, third] = values;
    assert_ne!(sum(values), sum([third, second, first]));
    let mut pixel = [[0.0; 4]];
    let mut band = BandPreview::new(&mut pixel, 3, 3, true).expect("preview");
    band.add_opaque(0, &values.map(|value| [value; 3]));
    band.finish(1);
    #[expect(clippy::cast_possible_truncation)] // Previews hold f32.
    let expected = (sum(values) / 3.0) as f32;
    assert_eq!(pixel, [[expected, expected, expected, 1.0]]);
}

#[test]
fn packed_batches_match_single_f16_conversions() {
    // Every finite f16, both values next to it in f32, and the halfway points.
    let values: Vec<f32> = (0..=u16::MAX)
        .map(half::f16::from_bits)
        .filter(|value| value.is_finite())
        .flat_map(|value| {
            let exact = value.to_f32();
            let next = half::f16::from_bits(value.to_bits() ^ 1).to_f32();
            let halfway = if next.is_finite() {
                f32::midpoint(exact, next)
            } else {
                exact
            };
            [exact, exact.next_up(), exact.next_down(), halfway]
        })
        .collect();
    // An odd length leaves values that do not fill a SIMD vector.
    let values = &values[..values.len() - 1];
    let mut packed = vec![0; values.len()];
    pack_batch(values, &mut packed).expect("finite");
    for (value, bits) in values.iter().zip(packed) {
        assert_eq!(bits, half::f16::from_f32(*value).to_bits(), "{value:e}");
    }
    // 65,520 is the first value that rounds to infinity.
    assert!(pack_batch(&[0.0, 65_519.99], &mut [0; 2]).is_ok());
    for value in [65_520.0, -65_520.0, f32::INFINITY, f32::NAN] {
        for position in [0, 7, 9] {
            let mut values = [0.5; 10];
            values[position] = value;
            assert!(matches!(
                pack_batch(&values, &mut [0; 10]),
                Err(DecodeError::NonFiniteOutput)
            ));
        }
    }
}

#[test]
fn wide_transposed_batches_do_not_tile_single_rows() {
    let out_width = 100_000_000;
    let out_height = 2;
    let count = CHUNK_PIXELS;
    for orientation in [
        Orientation::Transpose,
        Orientation::Rotate90,
        Orientation::Transverse,
        Orientation::Rotate270,
    ] {
        let geometry = BandGeometry {
            orientation,
            start_row: 0,
            out_width,
            out_height,
            src_width: out_height,
            src_height: out_width,
            opaque: true,
            color_channels: 1,
            stored_channels: 3,
        };
        for first in [0, out_width / 2, out_width - 17] {
            let mut runs = Vec::new();
            geometry.for_each_run(first, count, |range, source| runs.push((range, source)));
            let expected_runs = usize::from(first % out_width + count > out_width) + 1;
            assert_eq!(runs.len(), expected_runs, "{orientation:?} at {first}");
            let mut covered = 0;
            for (range, source) in runs {
                assert_eq!(range.start, covered);
                let len = range.len();
                let first_pixel = first + range.start;
                let last_pixel = first + range.end - 1;
                let expected_first = orientation.source_coords(
                    first_pixel % out_width,
                    first_pixel / out_width,
                    out_width,
                    out_height,
                );
                let expected_last = orientation.source_coords(
                    last_pixel % out_width,
                    last_pixel / out_width,
                    out_width,
                    out_height,
                );
                assert_eq!((source.x, source.y), expected_first);
                let actual_last = (
                    source.x.wrapping_add_signed(
                        source.step_x * isize::try_from(len - 1).expect("run length"),
                    ),
                    source.y.wrapping_add_signed(
                        source.step_y * isize::try_from(len - 1).expect("run length"),
                    ),
                );
                assert_eq!(actual_last, expected_last);
                covered = range.end;
            }
            assert_eq!(covered, count);
        }
    }
}

#[test]
fn srgb_u8_rgba_row_conversion_matches_scalar_bit_for_bit() {
    // 256 all-transparent pixels + 256 mixed pixels (all 256 alphas) + 17 tail pixels.
    let mut src = Vec::with_capacity((HALF_BATCH_PIXELS * 2 + 17) * 4);
    for _ in 0..HALF_BATCH_PIXELS {
        src.extend_from_slice(&[123, 45, 200, 0]);
    }
    for a in 0..=u8::MAX {
        src.extend_from_slice(&[a.wrapping_mul(3), a.wrapping_mul(7), a.wrapping_mul(11), a]);
    }
    for i in 0..17_u8 {
        let a = if i % 3 == 0 { 0 } else { 255 - i * 10 };
        src.extend_from_slice(&[i * 13, 255 - i * 9, i * 5, a]);
    }

    let matrix = Primaries::BT709
        .to_bt2020_matrix()
        .unwrap()
        .expect("BT.709 matrix");
    let mut expected = Vec::with_capacity(src.len() * 2);
    for &[r, g, b, a] in src.as_chunks::<4>().0 {
        let linear = [r, g, b].map(|code| srgb_eotf_f32(f32::from(code) / 255.0));
        let rgb = mat3_mul_vec3_f32(&matrix, linear);
        let packed = pack_premultiplied(&rgb, f32::from(a) / 255.0).unwrap();
        for bits in packed {
            expected.extend_from_slice(&bits.to_le_bytes());
        }
    }

    let mut actual = vec![0xAA_u8; expected.len()];
    convert_straight_srgb_u8_rgba_row_to_canonical_rgba16f(&src, &mut actual).unwrap();
    assert_eq!(actual, expected);
}
