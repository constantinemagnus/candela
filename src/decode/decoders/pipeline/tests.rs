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
        intensity_target: Some(SourceIntensityTarget::FALLBACK),
        linear_unit: None,
        exif: None,
        xmp: None,
        sanitize_non_finite: linear_floats,
        clamp_to_nominal_range: !linear_floats,
        gain_map: None,
    }
}

/// The samples, preview and statistics of `raw` as one band.
fn band(raw: &RawImage<'_>, conversion: &Conversion, downsample: u32, tables: &CodeTables) -> Band {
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
        tables,
    )
    .expect("convert band");
    (samples, bytemuck::cast_vec(preview), stats)
}

fn code_tables(raw: &RawImage<'_>, conversion: &Conversion) -> CodeTables {
    CodeTables::new(
        raw,
        &conversion.processor,
        conversion.color_channels,
        conversion.gain_map.as_ref(),
    )
    .expect("tables")
}

const NO_TABLES: CodeTables = CodeTables {
    transfer: None,
    channels: None,
};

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
        } else {
            preview[pixel] = coarse_pixel_unit(&stored, alpha, opaque);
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
    Conversion::prepare(raw, |_, _| limits.memory_ceiling_bytes, limits, &|| {
        Rendition::Hdr
    })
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
    for (name, mut raw) in images() {
        let conversion = prepare(&mut raw);
        assert_eq!(conversion.gain_map.is_some(), name.contains("gain"));
        let tables = code_tables(&raw, &conversion);
        for orientation in ORIENTATIONS {
            raw.orientation = orientation;
            for downsample in [1, 3] {
                let actual = band(&raw, &conversion, downsample, &tables);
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
        let tables = code_tables(&raw, &conversion);
        assert!(
            tables.transfer.is_some(),
            "images with more samples than codes use a table"
        );
        assert_same_band(
            &band(&raw, &conversion, 1, &tables),
            &band(&raw, &conversion, 1, &NO_TABLES),
            &format!("transfer {transfer}"),
        );
    }
}

/// An 8-bit image of [`CHUNK_PIXELS`] pixels with an ICC profile.
fn icc_image(profile: &ColorProfile, alpha: AlphaMode) -> RawImage<'static> {
    let channels = alpha.stored_channels();
    let samples = (0_u32..)
        .map(|index| index.wrapping_mul(0x9E37_79B1).to_be_bytes()[0])
        .take(CHUNK_PIXELS * channels)
        .collect();
    let icc = ColorSpec::Icc(profile.encode().expect("encode ICC"));
    raw_image((256, 256), PixelData::U8 { samples, channels }, alpha, icc)
}

fn with_curves([red, green, blue]: [ToneReprCurve; 3]) -> ColorProfile {
    let mut profile = ColorProfile::new_display_p3();
    profile.cicp = None;
    profile.red_trc = Some(red);
    profile.green_trc = Some(green);
    profile.blue_trc = Some(blue);
    profile
}

#[test]
fn channel_tables_match_the_cms_bit_for_bit() {
    let gamma = |value| ToneReprCurve::Lut(vec![value]);
    let (opaque, straight) = (AlphaMode::Opaque, AlphaMode::Straight);
    let gamma_22 = with_curves([563; 3].map(gamma));
    let gammas = with_curves([461, 512, 563].map(gamma));
    let cases = [
        ("sRGB", icc_image(&ColorProfile::new_srgb(), opaque)),
        ("P3", icc_image(&ColorProfile::new_display_p3(), straight)),
        ("Adobe", icc_image(&ColorProfile::new_adobe_rgb(), opaque)),
        (
            "ProPhoto",
            icc_image(&ColorProfile::new_pro_photo_rgb(), opaque),
        ),
        ("gamma", icc_image(&gamma_22, opaque)),
        ("different gammas", icc_image(&gammas, opaque)),
        (
            "gain map",
            with_gain_map(icc_image(&gamma_22, opaque), [1.0, 2.0, 3.0]),
        ),
    ];
    for (name, mut raw) in cases {
        let conversion = prepare(&mut raw);
        let tables = code_tables(&raw, &conversion);
        assert_eq!(
            tables.channels.is_some(),
            !ChannelTables::CMS_FUSES,
            "{name}"
        );
        for orientation in ORIENTATIONS {
            raw.orientation = orientation;
            assert_same_band(
                &band(&raw, &conversion, 3, &tables),
                &scalar_band(&raw, &conversion, 3),
                &format!("{name}, {orientation:?}"),
            );
        }
    }
}

#[test]
fn channel_tables_leave_other_transforms_to_the_cms() {
    type Step = fn(f32) -> f32;
    /// Adds up like a matrix profile, and then changes the sum.
    struct Changed(Step);
    impl moxcms::TransformExecutor<f32> for Changed {
        fn transform(&self, source: &[f32], output: &mut [f32]) -> Result<(), moxcms::CmsError> {
            let pixels = source.as_chunks::<3>().0;
            for (output, [red, green, blue]) in output.as_chunks_mut::<3>().0.iter_mut().zip(pixels)
            {
                *output = [self.0(red * 0.5 + green * 0.25 + blue * 0.125); 3];
            }
            Ok(())
        }
    }
    let built = |raw: &RawImage<'_>, conversion: &Conversion| {
        code_tables(raw, conversion).channels.is_some()
    };
    let steps: [(Step, bool); 4] = [
        (|sum| sum, true),
        (|sum| sum + 0.01, false),
        (|sum| sum.min(0.8), false),
        (f32::next_up, false),
    ];
    let mut raw = icc_image(&ColorProfile::new_srgb(), AlphaMode::Opaque);
    let mut conversion = prepare(&mut raw);
    for (index, (step, additive)) in steps.into_iter().enumerate() {
        let ColorTransformKind::MoxCms { transform, .. } = &mut conversion.processor.kind else {
            panic!("ICC profiles use the CMS");
        };
        *transform = Arc::new(Changed(step));
        let expected = additive && !ChannelTables::CMS_FUSES;
        assert_eq!(built(&raw, &conversion), expected, "step {index}");
    }

    let curve = ToneReprCurve::Lut((0..=u16::MAX).step_by(257).collect());
    let stored_curves = with_curves([curve.clone(), curve.clone(), curve]);
    let mut raw = icc_image(&stored_curves, AlphaMode::Opaque);
    let conversion = prepare(&mut raw);
    assert!(!built(&raw, &conversion), "the CMS looks these curves up");

    let mut raw = icc_image(&ColorProfile::new_srgb(), AlphaMode::Opaque);
    raw.height -= 1;
    let conversion = prepare(&mut raw);
    assert!(!built(&raw, &conversion), "too few pixels");
}

/// Each curve is 32,767 for all but the last two codes. The matrix cancels that
/// out, and the tables lose what the last two codes add.
#[test]
fn channel_tables_leave_curves_with_an_offset_to_the_cms() {
    let curve = [
        2.0,
        1.0,
        -65_278.0 / 65_536.0,
        0.0,
        65_152.0 / 65_536.0,
        0.0,
        32_767.0,
    ];
    let mut profile = with_curves([(); 3].map(|()| ToneReprCurve::Parametric(curve.to_vec())));
    for (colorant, x) in [
        (&mut profile.red_colorant, 16_000.0),
        (&mut profile.green_colorant, -8_000.0),
        (&mut profile.blue_colorant, -8_000.0),
    ] {
        *colorant = moxcms::Xyzd::new(x, 0.0, 0.0);
    }
    let mut raw = icc_image(&profile, AlphaMode::Opaque);
    let PixelData::U8 { samples, .. } = &mut raw.pixels else {
        panic!("the image has 8-bit samples");
    };
    for pixel in samples.as_chunks_mut::<3>().0 {
        *pixel = [255, 254, 254];
    }
    let conversion = prepare(&mut raw);
    assert_same_band(
        &band(&raw, &conversion, 1, &code_tables(&raw, &conversion)),
        &scalar_band(&raw, &conversion, 1),
        "curves with an offset",
    );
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
    let buffers =
        size_of::<ChannelTables>() + CHUNK_PIXELS * (size_of::<[f32; 3]>() + size_of::<f32>());
    let width = u32::try_from(CHUNK_PIXELS).expect("width");
    let estimate = estimated_conversion_scratch_bytes(width, 1).expect("estimate");
    assert!(u64_from_usize(buffers) <= estimate, "channel tables");
}

#[test]
fn cmyk_scratch_memory_counts_for_each_worker() {
    let bytes = |threads, has_profile, side| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
        pool.expect("threads")
            .install(|| cmyk_scratch_bytes(has_profile, side, side))
    };
    let batch = u64_from_usize(CHUNK_PIXELS * size_of::<f32>());
    assert_eq!(bytes(1, true, 1_024), batch);
    assert_eq!(bytes(3, true, 1_024), 3 * batch);
    // Fewer pixels than a batch.
    assert_eq!(bytes(3, true, 100), 40_000);
    assert_eq!(bytes(3, false, 1_024), 0);
}

/// Two workers get eight rows and one row of the turned image, and read eight at once.
#[test]
fn known_scratch_memory_is_that_of_each_worker() {
    let (width, height) = (9, 14_336);
    let pixels = PixelData::U8 {
        samples: vec![120; 9 * 14_336 * 3],
        channels: 3,
    };
    let raw = RawImage {
        orientation: Orientation::Rotate90,
        ..raw_image(
            (width, height),
            pixels,
            AlphaMode::Opaque,
            ColorSpec::srgb(),
        )
    };
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build();
    let known = pool
        .expect("threads")
        .install(|| known_scratch_bytes(&raw, 3, false, None));
    let row = coarse_dimensions(height, width).0;
    let rows = 2 * u64::from(row) * u64_from_usize(size_of::<[f64; 4]>());
    let table = 256 * 4;
    assert_eq!(known, (65_536 + 14_336) * 16 + rows + table);
}

/// A gain map that is dropped for lack of memory changes the thumbnail's colors.
#[test]
fn previews_give_gain_maps_the_memory_that_the_image_gives() {
    let budget = |preview: bool, eight_bit: bool, mib: u64| {
        let budget = Arc::new(std::sync::Mutex::new(0));
        let seen = Arc::clone(&budget);
        let channel = IsoChannel::validated(0.0, 1.0, 1.0, 0.0, 0.0).expect("channel");
        let count = 2_048 * 2_048 * 3;
        // Decoded 16-bit samples are as large as the canonical image, others smaller.
        let pixels = if eight_bit {
            PixelData::U8 {
                samples: vec![120; count],
                channels: 3,
            }
        } else {
            PixelData::U16 {
                samples: vec![30_000; count],
                channels: 3,
            }
        };
        let pq = ColorSpec::from_cicp(9, 16, 0, true).expect("PQ");
        let raw = RawImage {
            gain_map: Some(GainMapCandidate::Deferred {
                metadata: GainMapMetadata {
                    use_base_color_space: true,
                    equation: GainMapEquation::Iso21496 {
                        channels: [channel; 3],
                        base_headroom: 2.0,
                        alternate_headroom: 0.0,
                    },
                    alternate_color: None,
                },
                decode: Box::new(move |bytes, _| {
                    *seen.lock().expect("budget") = bytes;
                    GainMapPixels::from_u8(1, 1, 1, &[128])
                }),
            }),
            ..raw_image((2_048, 2_048), pixels, AlphaMode::Opaque, pq)
        };
        let limits = DecodeLimits::from_memory_ceiling_mib(mib);
        if preview {
            finalize_preview(raw, limits).map(drop).expect("preview");
        } else {
            finalize(raw, limits, None, &|| Rendition::Sdr)
                .map(drop)
                .expect("image");
        }
        *budget.lock().expect("budget")
    };
    for eight_bit in [true, false] {
        for mib in [192, 256] {
            let whole = budget(false, eight_bit, mib);
            assert!(whole > 0);
            assert_eq!(budget(true, eight_bit, mib), whole, "{mib} MiB");
        }
    }
}

#[test]
fn frame_workers_fit_the_remaining_memory() {
    let size = (4_096, 4_096);
    let most = conversion_workers(size.0, size.1);
    let workers = |limit| frame_workers(size, 1_000, 100, limit);
    assert_eq!(workers(1_000 + 100 * most).expect("room for all"), most);
    for count in 1..most {
        let limit = 1_000 + 100 * count;
        assert_eq!(workers(limit).expect("room for some"), count);
        assert_eq!(workers(limit + 99).expect("room for some"), count);
    }
    assert!(workers(1_099).is_err());
    // One thread can take more than the frame, and counts as a whole.
    assert_eq!(frame_workers(size, 1_000, 5_000, 6_000).expect("one"), 1);
    assert!(frame_workers(size, 1_000, 5_000, 5_999).is_err());
    assert_eq!(
        frame_workers(size, 1_000, 0, 1_000).expect("no scratch"),
        most
    );
}

#[test]
fn frames_make_a_transfer_table_only_where_it_fits() {
    let (width, height) = (256_u32, 128_u32);
    let count = usize_from_u32(width * height);
    let samples: Vec<u16> = (0..width * height * 4)
        .map(|index| {
            let [high, low, ..] = index.wrapping_mul(0x9E37_79B1).to_be_bytes();
            u16::from_be_bytes([high, low])
        })
        .collect();
    let pixels = PixelSlice::U16 {
        samples: &samples,
        channels: 4,
    };
    for (transfer, full_range) in [(16, true), (16, false), (18, false), (13, true)] {
        let converter = FrameColorConverter::new(
            ColorSpec::from_cicp(9, transfer, 0, full_range).expect("CICP"),
            AlphaMode::Straight,
            Orientation::Rotate90,
            None,
            None,
            3,
            true,
        )
        .expect("converter");
        let table = |available| converter.u16_table(count, available).expect("table");
        assert!(table(U16_TABLE_BYTES - 1).is_none());
        let made = table(U16_TABLE_BYTES).expect("the table fits");
        assert_eq!(made.capacity() * size_of::<f32>(), U16_TABLE_BYTES);

        let (out_w, out_h) = converter.oriented_dimensions(width, height);
        // Also scaled, where the table is gone before the scaled copy is made.
        for (target_w, target_h) in [(out_w, out_h), (out_w / 2, out_h / 2)] {
            let convert = |memory_ceiling_bytes| {
                let limits = DecodeLimits {
                    memory_ceiling_bytes,
                };
                converter.convert_frame(pixels, width, height, target_w, target_h, limits)
            };
            let frame_bytes = count * CANONICAL_BYTES_PER_PIXEL;
            let worker_bytes = converter.worker_bytes(usize_from_u32(out_w), count);
            let least = frame_bytes + worker_bytes.max(frame_bytes / 4);
            // The frame, its threads and the table never take more than the limit.
            let mut tables = [0; 2];
            for memory_ceiling_bytes in (least..least + (1 << 20)).step_by(9_973) {
                let limits = DecodeLimits {
                    memory_ceiling_bytes,
                };
                let (workers, table) = converter
                    .frame_resources((out_w, out_h), frame_bytes, pixels, limits)
                    .expect("room for the frame");
                let used = frame_bytes + workers * worker_bytes;
                let fits = used + U16_TABLE_BYTES <= memory_ceiling_bytes;
                assert_eq!(table.is_some(), fits, "{memory_ceiling_bytes}");
                tables[usize::from(fits)] += 1;
            }
            assert!(tables[0] > 0 && tables[1] > 0, "{tables:?}");
            let (without_table, few_peak) = convert(least).expect("no room for a table");
            let (with_table, peak) = convert(1 << 30).expect("a table");
            assert!(without_table == with_table, "{transfer} {full_range}");
            assert_eq!(few_peak.to_bits(), peak.to_bits());
        }
    }
}

#[test]
fn row_scratch_takes_the_bytes_that_are_counted() {
    let icc = ColorSpec::Icc(ColorProfile::new_display_p3().encode().expect("ICC"));
    for color in [ColorSpec::srgb(), icc] {
        for alpha in [AlphaMode::Opaque, AlphaMode::Straight] {
            let converter = FrameColorConverter::new(
                color.clone(),
                alpha,
                Orientation::Identity,
                None,
                None,
                3,
                true,
            )
            .expect("converter");
            for width in [1, 1_000, 5_000, 100_000] {
                let scratch = converter.new_linear_row_scratch(width).expect("scratch");
                let bytes = scratch.rgb.capacity() * size_of::<[f32; 3]>()
                    + (scratch.alphas.capacity() + scratch.cms_input.capacity()) * size_of::<f32>();
                assert_eq!(converter.linear_row_scratch_bytes(width), bytes, "{width}");
            }
        }
    }
}

/// Every orientation, with and without a CMS, in as little memory as is allowed.
#[test]
fn frames_convert_the_same_in_little_memory() {
    // In the second one, a thread of a turned frame takes more than the frame.
    for (width, height) in [(1_024_u32, 300_u32), (8, 4_096)] {
        let samples: Vec<u8> = (0..width * height * 4)
            .map(|index| index.wrapping_mul(0x9E37_79B1).to_be_bytes()[0])
            .collect();
        let pixels = PixelSlice::U8 {
            samples: &samples,
            channels: 4,
        };
        let frame_bytes = usize_from_u32(width * height) * CANONICAL_BYTES_PER_PIXEL;
        let icc = || ColorSpec::Icc(ColorProfile::new_display_p3().encode().expect("ICC"));
        let colors: [fn() -> ColorSpec; 1] = [ColorSpec::srgb];
        for color in colors.into_iter().map(|color| color()).chain([icc()]) {
            for orientation in ORIENTATIONS {
                let converter = FrameColorConverter::new(
                    color.clone(),
                    AlphaMode::Straight,
                    orientation,
                    None,
                    None,
                    3,
                    true,
                )
                .expect("converter");
                let (out_w, out_h) = converter.oriented_dimensions(width, height);
                let convert = |memory_ceiling_bytes| {
                    let limits = DecodeLimits {
                        memory_ceiling_bytes,
                    };
                    converter.convert_frame(pixels, width, height, out_w, out_h, limits)
                };
                let count = usize_from_u32(width * height);
                let worker_bytes = converter.worker_bytes(usize_from_u32(out_w), count);
                assert!(worker_bytes > 0);
                let least = frame_bytes + worker_bytes;
                let (few, few_peak) = convert(least).expect("one thread");
                let (many, many_peak) = convert(1 << 30).expect("all threads");
                assert!(few == many, "{orientation:?}");
                assert_eq!(few_peak.to_bits(), many_peak.to_bits(), "{orientation:?}");
                assert!(convert(least - 1).is_err(), "{orientation:?}");
            }
        }
    }
}

/// `docs/INVARIANTS.md` allows previews other slices for the CMS than the whole
/// image has, because it converts each pixel on its own.
#[test]
fn cms_results_do_not_depend_on_the_slices() {
    let samples: Vec<f32> = (0_u32..3 * 5_000)
        .map(|index| {
            let [high, low, ..] = index.wrapping_mul(0x9E37_79B1).to_be_bytes();
            f32::from(u16::from_be_bytes([high, low])) / 65_535.0
        })
        .collect();
    let table = ToneReprCurve::Lut((0..=u16::MAX).step_by(257).collect());
    let stored_curves = with_curves([table.clone(), table.clone(), table]);
    for profile in [ColorProfile::new_srgb(), stored_curves] {
        let raw = icc_image(&profile, AlphaMode::Opaque);
        let ResolvedColor { processor, .. } =
            ColorProcessor::resolve(&raw, 3, false, None).expect("profile");
        let ColorTransformKind::MoxCms { transform, .. } = &processor.kind else {
            panic!("ICC profiles use the CMS");
        };
        let convert = |slice: usize| {
            let mut output = vec![0.0_f32; samples.len()];
            for (input, output) in samples.chunks(slice * 3).zip(output.chunks_mut(slice * 3)) {
                transform.transform(input, output).expect("transform");
            }
            output.into_iter().map(f32::to_bits).collect::<Vec<_>>()
        };
        let whole = convert(5_000);
        for slice in [1, 3, 7, 8, 17, 4_999] {
            assert!(convert(slice) == whole, "slices of {slice}");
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
    assert!(!pack_batch(&[0.0, 65_000.0], &mut [0; 2]).expect("in range"));
    for position in [0, 7, 9] {
        let pack = |value: f32| {
            let mut values = [0.5; 10];
            values[position] = value;
            let mut packed = [0; 10];
            let reached_limit = pack_batch(&values, &mut packed)?;
            Ok::<_, DecodeError>((reached_limit, packed.map(half::f16::from_bits)))
        };
        // 65,520 is the first value that rounds to infinity.
        for value in [MAX_FINITE_F16, 65_519.99, 65_520.0, f32::MAX] {
            for (value, limit) in [(value, half::f16::MAX), (-value, half::f16::MIN)] {
                let mut expected = [half::f16::from_f32(0.5); 10];
                expected[position] = limit;
                assert_eq!(pack(value).expect("finite"), (true, expected), "{value:e}");
            }
        }
        for value in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            assert!(matches!(pack(value), Err(DecodeError::NonFiniteOutput)));
        }
    }
}

/// Associated color divided by a tiny alpha can exceed the range of f16.
#[test]
fn colors_beyond_f16_are_clamped_in_pixels_and_preview() {
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    let decode = |raw| finalize(raw, limits, None, &|| Rendition::Hdr);
    let pixel = |image: &DecodedImage, x: u32| {
        let mut pixel = [0.0; 4];
        let store = &image.store;
        store
            .read_canonical_row_range_rgba_f32(0, x, &mut pixel)
            .expect("pixel");
        pixel
    };
    let tiny_alpha = 1.0 / 65_535.0;
    let samples = vec![
        u16::MAX,
        u16::MAX,
        u16::MAX,
        1,
        9_000,
        9_000,
        9_000,
        u16::MAX,
    ];
    let pixels = PixelData::U16 {
        samples,
        channels: 4,
    };
    let raw = raw_image((2, 1), pixels, AlphaMode::Associated, ColorSpec::srgb());
    let image = decode(raw).expect("finite colors");
    let stored_alpha = half::f16::from_f32(tiny_alpha).to_f32();
    let white = [MAX_FINITE_F16, MAX_FINITE_F16, MAX_FINITE_F16, stored_alpha];
    assert_eq!(pixel(&image, 0), white);
    assert_eq!(image.store.coarse_pixels()[..3], white[..3]);
    assert_eq!(image.histogram.iter().sum::<u64>(), 2);
    // The other pixel is not affected.
    let gray = srgb_eotf_f32(9_000.0 / 65_535.0);
    for value in &pixel(&image, 1)[..3] {
        assert!((value - gray).abs() < 1.0e-4, "{value} instead of {gray}");
    }

    // Straight and opaque colors are clamped in the same way. Infinity and NaN are
    // errors, unless alpha hides them.
    let floats = |value: f32, alpha: Option<f32>| {
        let mode = alpha.map_or(AlphaMode::Opaque, |_| AlphaMode::Straight);
        let samples: Vec<f32> = [value; 3].into_iter().chain(alpha).collect();
        let pixels = PixelData::F32 {
            channels: samples.len(),
            samples,
        };
        let color = ColorSpec::linear_primaries(Primaries::BT2020);
        decode(RawImage {
            sanitize_non_finite: false,
            ..raw_image((1, 1), pixels, mode, color)
        })
    };
    for alpha in [None, Some(1.0)] {
        for (value, limit) in [(1.0e9, MAX_FINITE_F16), (-1.0e9, -MAX_FINITE_F16)] {
            let image = floats(value, alpha).expect("finite color");
            assert_eq!(pixel(&image, 0), [limit, limit, limit, 1.0]);
            assert_eq!(image.store.coarse_pixels(), [limit, limit, limit, 1.0]);
        }
        for value in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            let result = floats(value, alpha);
            assert!(matches!(result, Err(DecodeError::NonFiniteOutput)));
        }
    }
    let hidden = floats(f32::NAN, Some(0.0)).expect("transparent");
    assert_eq!(pixel(&hidden, 0), [0.0; 4]);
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

#[expect(clippy::too_many_lines)]
fn scalar_frame_convert(
    converter: &FrameColorConverter,
    pixels: PixelSlice<'_>,
    src_w: u32,
    src_h: u32,
) -> (Vec<u8>, f32) {
    let (out_w, out_h) = converter.oriented_dimensions(src_w, src_h);
    let [width, height, src_width] = [out_w, out_h, src_w].map(usize_from_u32);
    let opaque = converter.alpha == AlphaMode::Opaque;
    let unpremultiply = converter.processor.associated;
    let alpha_channel = converter.color_channels;
    let mut canonical = vec![[0_u16; 4]; width * height];
    let mut stats = PixelStats::EMPTY;
    match &converter.processor.kind {
        ColorTransformKind::Direct {
            transfer,
            matrix,
            narrow_range,
            ..
        } => {
            let narrow_params = narrow_range.then(|| pixels.narrow_range_params());
            for (pos, dst) in canonical.iter_mut().enumerate() {
                let (sx, sy) =
                    converter
                        .orientation
                        .source_coords(pos % width, pos / width, width, height);
                let src_index = sy * src_width + sx;
                let alpha = if opaque {
                    1.0
                } else {
                    finite_alpha(pixels.sample_f32(src_index, alpha_channel))
                };
                let mut rgb = if converter.color_channels == 1 {
                    let v = converter.processor.prepare_sample(
                        pixels.sample_f32(src_index, 0),
                        alpha,
                        narrow_params,
                        unpremultiply,
                    );
                    [transfer.to_linear(v); 3]
                } else {
                    [0, 1, 2].map(|c| {
                        let v = converter.processor.prepare_sample(
                            pixels.sample_f32(src_index, c),
                            alpha,
                            narrow_params,
                            unpremultiply,
                        );
                        transfer.to_linear(v)
                    })
                };
                if let Some(matrix) = matrix {
                    rgb = mat3_mul_vec3_f32(matrix, rgb);
                }
                converter.processor.normalize(&mut rgb);
                if alpha > 0.0 {
                    stats.add(&rgb);
                }
                *dst = pack_premultiplied(&rgb, alpha).expect("finite");
            }
        }
        ColorTransformKind::MoxCms {
            transform,
            input_channels,
            narrow_range,
            ..
        } => {
            let narrow_params = narrow_range.then(|| pixels.narrow_range_params());
            assert!(canonical.len() <= CHUNK_PIXELS);
            let mut input = vec![0.0_f32; canonical.len() * *input_channels];
            let mut output = vec![0.0_f32; canonical.len() * 3];
            let mut alphas = vec![1.0_f32; canonical.len()];
            for (pos, (dst_in, dst_alpha)) in input
                .chunks_exact_mut(*input_channels)
                .zip(alphas.iter_mut())
                .enumerate()
            {
                let (sx, sy) =
                    converter
                        .orientation
                        .source_coords(pos % width, pos / width, width, height);
                let src_index = sy * src_width + sx;
                let alpha = if opaque {
                    1.0
                } else {
                    finite_alpha(pixels.sample_f32(src_index, alpha_channel))
                };
                *dst_alpha = alpha;
                for (c, sample) in dst_in.iter_mut().enumerate() {
                    let src_c = c.min(converter.color_channels - 1);
                    *sample = converter.processor.prepare_sample(
                        pixels.sample_f32(src_index, src_c),
                        alpha,
                        narrow_params,
                        unpremultiply,
                    );
                }
            }
            transform.transform(&input, &mut output).expect("cms");
            for ((dst, rgb_slice), &alpha) in canonical
                .iter_mut()
                .zip(output.as_chunks::<3>().0)
                .zip(alphas.iter())
            {
                let mut rgb = *rgb_slice;
                converter.processor.normalize(&mut rgb);
                if alpha > 0.0 {
                    stats.add(&rgb);
                }
                *dst = pack_premultiplied(&rgb, alpha).expect("finite");
            }
        }
    }
    let mut bytes = Vec::with_capacity(canonical.len() * CANONICAL_BYTES_PER_PIXEL);
    for px in canonical {
        for bits in px {
            bytes.extend_from_slice(&bits.to_le_bytes());
        }
    }
    (bytes, converter.frame_peak(&stats))
}

struct FrameCase {
    name: &'static str,
    color: ColorSpec,
    alpha: AlphaMode,
    color_channels: usize,
    u8_buf: Vec<u8>,
    u16_buf: Vec<u16>,
}

impl FrameCase {
    fn slice(&self) -> PixelSlice<'_> {
        let channels = self.color_channels + usize::from(self.alpha != AlphaMode::Opaque);
        if self.u16_buf.is_empty() {
            PixelSlice::U8 {
                samples: &self.u8_buf,
                channels,
            }
        } else {
            PixelSlice::U16 {
                samples: &self.u16_buf,
                channels,
            }
        }
    }
}

#[test]
#[expect(clippy::too_many_lines)]
fn frame_color_converter_matches_scalar_bit_for_bit() {
    let (w, h) = (37_u32, 29_u32);
    let make_u8 = |channels: usize| -> Vec<u8> {
        (0..usize_from_u32(w * h) * channels)
            .map(|i| u8::try_from((i * 73 + 19) % 256).expect("u8"))
            .collect()
    };
    let make_u16 = |channels: usize, count: usize| -> Vec<u16> {
        (0..count * channels)
            .map(|i| u16::try_from((i * 7_919 + 31) % 65_536).expect("u16"))
            .collect()
    };
    let p3_icc = ColorProfile::new_display_p3().encode().expect("p3 icc");
    let gray_icc = ColorProfile::new_gray_with_gamma(2.2)
        .encode()
        .expect("gray icc");
    let cicp = |p, t, full| ColorSpec::from_cicp(p, t, 0, full).expect("cicp");
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    let u8_case = |name, color, alpha, color_channels| FrameCase {
        name,
        color,
        alpha,
        color_channels,
        u8_buf: make_u8(color_channels + usize::from(alpha != AlphaMode::Opaque)),
        u16_buf: Vec::new(),
    };
    let u16_case = |name, color, alpha, color_channels| FrameCase {
        name,
        color,
        alpha,
        color_channels,
        u8_buf: Vec::new(),
        u16_buf: make_u16(
            color_channels + usize::from(alpha != AlphaMode::Opaque),
            usize_from_u32(w * h),
        ),
    };

    let cases = [
        u8_case("srgb u8 opaque", ColorSpec::srgb(), AlphaMode::Opaque, 3),
        u8_case(
            "srgb u8 straight",
            ColorSpec::srgb(),
            AlphaMode::Straight,
            3,
        ),
        u8_case(
            "srgb u8 associated",
            ColorSpec::srgb(),
            AlphaMode::Associated,
            3,
        ),
        u8_case("gray u8 narrow", cicp(1, 1, false), AlphaMode::Straight, 1),
        u16_case("pq u16 opaque", cicp(9, 16, true), AlphaMode::Opaque, 3),
        u16_case(
            "hlg u16 narrow straight",
            cicp(9, 18, false),
            AlphaMode::Straight,
            3,
        ),
        u8_case(
            "p3 icc u8 straight",
            ColorSpec::Icc(p3_icc.clone()),
            AlphaMode::Straight,
            3,
        ),
        // The CMS gets three channels from one.
        u8_case("SMPTE 240M u8 gray", cicp(1, 7, true), AlphaMode::Opaque, 1),
        u16_case(
            "p3 icc u16 straight",
            ColorSpec::Icc(p3_icc),
            AlphaMode::Straight,
            3,
        ),
        u8_case(
            "gray icc u8 opaque",
            ColorSpec::Icc(gray_icc.clone()),
            AlphaMode::Opaque,
            1,
        ),
        u8_case(
            "gray icc u8 straight",
            ColorSpec::Icc(gray_icc),
            AlphaMode::Straight,
            1,
        ),
    ];

    for case in &cases {
        let pixels = case.slice();
        for orientation in ORIENTATIONS {
            let converter = FrameColorConverter::new(
                case.color.clone(),
                case.alpha,
                orientation,
                Some(SourceIntensityTarget::FALLBACK),
                None,
                case.color_channels,
                true,
            )
            .expect("converter");
            let (out_w, out_h) = converter.oriented_dimensions(w, h);
            let actual = converter
                .convert_frame(pixels, w, h, out_w, out_h, limits)
                .expect("convert_frame");
            let expected = scalar_frame_convert(&converter, pixels, w, h);
            assert!(
                actual.0 == expected.0,
                "{} {orientation:?}: pixel mismatch",
                case.name
            );
            assert_eq!(
                actual.1.to_bits(),
                expected.1.to_bits(),
                "{} {orientation:?}: peak mismatch",
                case.name
            );
        }
    }

    // Exercise the 65_536-entry U16 transfer table path (>= 65_536 samples) in two
    // frames, which each make their own table.
    let (lw, lh) = (256_u32, 128_u32);
    let large_u16 = make_u16(3, usize_from_u32(lw * lh));
    let converter = FrameColorConverter::new(
        cicp(9, 16, true),
        AlphaMode::Opaque,
        Orientation::Rotate90,
        Some(SourceIntensityTarget::FALLBACK),
        None,
        3,
        true,
    )
    .expect("large u16 converter");
    let pixels = PixelSlice::U16 {
        samples: &large_u16,
        channels: 3,
    };
    let (out_w, out_h) = converter.oriented_dimensions(lw, lh);
    let expected = scalar_frame_convert(&converter, pixels, lw, lh);
    for frame in 0..2 {
        let actual = converter
            .convert_frame(pixels, lw, lh, out_w, out_h, limits)
            .expect("large u16 frame");
        assert!(actual.0 == expected.0, "large u16 frame {frame}: pixels");
        assert_eq!(
            actual.1.to_bits(),
            expected.1.to_bits(),
            "large u16 frame {frame}: peak"
        );
    }
}
