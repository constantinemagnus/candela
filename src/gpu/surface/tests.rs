use super::*;
use crate::gpu::presentation::MAX_BLUR_PANELS;
use crate::gpu::test_utils::request_native_test_gpu;
use crate::test_utils::fixture_path;
use wgpu::util::DeviceExt as _;
use wgpu::{SurfaceColorSpace, TextureFormat};
use xl_view::color::{
    HDR_REFERENCE_WHITE_NITS, OutputEncoding, OutputPeak, OutputTransform, SourceIntensityTarget,
    composite_linear, srgb_eotf, srgb_oetf,
};
use xl_view::decode::{DecodeLimits, decode_file, decode_memory};

const RENDERING_OPTIONS: RenderingOptions = RenderingOptions {
    exposure_stops: 0.0,
    background: BackgroundMode::Black,
};

fn test_surface_selection(candidate: SurfaceCandidate, peak_nits: f32) -> SurfaceSelection {
    test_surface_selection_with_output(candidate, OutputLuminance::fixed_white(peak_nits))
}

fn test_surface_selection_with_output(
    candidate: SurfaceCandidate,
    output: OutputLuminance,
) -> SurfaceSelection {
    let display_target = Ok(output);
    let capabilities = [wgpu::SurfaceFormatCapabilities {
        format: candidate.format,
        color_spaces: candidate
            .color_space
            .to_color_spaces()
            .expect("tests use an explicit color space"),
    }];
    select_required_surface(
        &capabilities,
        if candidate.color_space == SurfaceColorSpace::Bt2100Pq {
            OutputMode::Pq
        } else {
            OutputMode::Sdr
        },
        display_target,
    )
    .unwrap()
}

#[cfg(target_os = "linux")]
#[test]
fn forced_pq_bootstraps_until_wayland_identifies_the_window_output() {
    let capabilities = [
        wgpu::SurfaceFormatCapabilities {
            format: TextureFormat::Rgb10a2Unorm,
            color_spaces: wgpu::SurfaceColorSpaces::BT2100_PQ,
        },
        wgpu::SurfaceFormatCapabilities {
            format: TextureFormat::Bgra8UnormSrgb,
            color_spaces: wgpu::SurfaceColorSpaces::SRGB,
        },
    ];
    let unmatched = Err(HdrUnavailableReason::OutputUnmatched);

    let bootstrap =
        select_surface_with_wayland_bootstrap(&capabilities, OutputMode::Pq, unmatched, None)
            .unwrap();
    assert_eq!(bootstrap.candidate().color_space, SurfaceColorSpace::Srgb);
    assert_eq!(bootstrap.display_target(), unmatched);

    assert_eq!(
        select_surface_with_wayland_bootstrap(
            &capabilities,
            OutputMode::Pq,
            unmatched,
            Some("DP-1"),
        ),
        Err(SurfaceOutputError::HdrTargetUnavailable(
            HdrUnavailableReason::OutputUnmatched
        ))
    );
    assert_eq!(
        select_surface_with_wayland_bootstrap(
            &capabilities,
            OutputMode::Pq,
            Err(HdrUnavailableReason::MissingDisplayInformation),
            None,
        ),
        Err(SurfaceOutputError::HdrTargetUnavailable(
            HdrUnavailableReason::MissingDisplayInformation
        ))
    );
}

#[test]
fn device_prefers_low_memory_usage_and_allows_the_largest_window() {
    let descriptor = viewer_device_descriptor(wgpu::Limits {
        max_texture_dimension_2d: 16_384,
        ..Default::default()
    });

    assert!(
        descriptor
            .required_features
            .contains(wgpu::Features::CLEAR_TEXTURE)
    );
    assert!(matches!(
        descriptor.memory_hints,
        wgpu::MemoryHints::MemoryUsage
    ));
    assert_eq!(descriptor.required_limits.max_texture_dimension_2d, 16_384);
}

#[test]
fn hdr_metadata_describes_only_the_mapped_pq_output_peak() {
    // On Wayland the mapped peak differs from the display's own peak. The
    // metadata describes the encoded pixels, so it carries the mapped one.
    let pq_selection = test_surface_selection_with_output(
        SurfaceCandidate {
            color_space: SurfaceColorSpace::Bt2100Pq,
            format: TextureFormat::Rgb10a2Unorm,
        },
        OutputLuminance {
            peak_nits: 406.0,
            white_nits: HDR_REFERENCE_WHITE_NITS,
            display_peak_nits: 600.0,
        },
    );
    let sdr_selection = test_surface_selection(
        SurfaceCandidate {
            color_space: SurfaceColorSpace::Srgb,
            format: TextureFormat::Bgra8UnormSrgb,
        },
        750.0,
    );

    assert_eq!(
        output_hdr_metadata(pq_selection),
        Some(HdrMetadata::display_mapped_bt2020(406.0))
    );
    assert_eq!(output_hdr_metadata(sdr_selection), None);
}

#[test]
fn unavailable_native_backend_has_a_distinct_category_and_guidance() {
    let error = GpuInitializationError::BackendUnavailable(wgpu::RequestAdapterError::EnvNotSet);

    assert_eq!(error.category(), "gpu_backend_unavailable");
    assert!(
        error
            .to_string()
            .starts_with(super::super::BACKEND_UNAVAILABLE_MESSAGE)
    );

    let output_error = GpuInitializationError::from(SurfaceOutputError::SrgbSurfaceUnavailable);
    assert_eq!(output_error.category(), "gpu_output_unavailable");
}

#[test]
fn output_spaces_keep_the_working_white_and_source_peak() {
    for (color_space, format, peak_nits) in [
        (
            SurfaceColorSpace::Srgb,
            TextureFormat::Bgra8UnormSrgb,
            HDR_REFERENCE_WHITE_NITS,
        ),
        (
            SurfaceColorSpace::Bt2100Pq,
            TextureFormat::Rgb10a2Unorm,
            600.0,
        ),
    ] {
        let parameters = shader_parameters(
            test_surface_selection(
                SurfaceCandidate {
                    color_space,
                    format,
                },
                peak_nits,
            ),
            RENDERING_OPTIONS,
            None,
            HLG_PATTERN_SOURCE_PEAK_NITS,
            (1_920, 1_080),
            None,
            true,
        );
        assert_eq!(
            parameters.presentation_white_nits.to_bits(),
            HDR_REFERENCE_WHITE_NITS.to_bits()
        );
        assert_eq!(
            parameters.effective_source_peak_nits.to_bits(),
            HLG_PATTERN_SOURCE_PEAK_NITS.to_bits()
        );
    }
}

#[test]
fn output_status_says_why_hdr_is_off() {
    let format = |format, color_space: SurfaceColorSpace| wgpu::SurfaceFormatCapabilities {
        format,
        color_spaces: color_space.to_color_spaces().unwrap(),
    };
    let pq = format(TextureFormat::Rgb10a2Unorm, SurfaceColorSpace::Bt2100Pq);
    let srgb = format(TextureFormat::Bgra8UnormSrgb, SurfaceColorSpace::Srgb);
    let status = |capabilities: &[wgpu::SurfaceFormatCapabilities],
                  output_mode,
                  display_target,
                  metadata_failed| {
        let selection = select_required_surface(capabilities, output_mode, display_target).unwrap();
        output_status(selection, output_mode, metadata_failed)
    };
    let both = [pq, srgb];
    // The sidebar shows the display's own peak, which on Wayland differs from
    // the peak the output is mapped to.
    let available = Ok(OutputLuminance {
        peak_nits: 297.0,
        white_nits: HDR_REFERENCE_WHITE_NITS,
        display_peak_nits: 600.0,
    });

    let hdr = status(&both, OutputMode::Auto, available, false);
    assert_eq!(
        hdr,
        OutputStatus {
            hdr: true,
            detail: "600 nits peak".to_owned(),
            problem: None,
        }
    );
    let without_metadata = status(&both, OutputMode::Auto, available, true);
    assert!(without_metadata.problem.unwrap().contains("too dark"));

    let detail = |status: OutputStatus| {
        assert!(!status.hdr && status.problem.is_none());
        status.detail
    };
    let no_headroom = Err(super::super::display_target::HdrUnavailableReason::DisplayReportsSdr);
    assert_eq!(
        detail(status(&both, OutputMode::Auto, no_headroom, false)),
        "Display is in SDR mode"
    );
    assert_eq!(
        detail(status(&both, OutputMode::Sdr, available, false)),
        "Chosen with --output sdr"
    );
    assert_eq!(
        detail(status(&[srgb], OutputMode::Auto, available, false)),
        "GPU has no HDR output format"
    );
}

#[test]
fn shader_parameters_carry_exposure_as_a_uniform() {
    let options = RenderingOptions {
        exposure_stops: -1.25,
        ..RENDERING_OPTIONS
    };
    let parameters = shader_parameters(
        test_surface_selection(
            SurfaceCandidate {
                color_space: SurfaceColorSpace::Srgb,
                format: TextureFormat::Bgra8UnormSrgb,
            },
            HDR_REFERENCE_WHITE_NITS,
        ),
        options,
        None,
        HLG_PATTERN_SOURCE_PEAK_NITS,
        (1_920, 1_080),
        None,
        true,
    );
    assert_eq!(
        parameters.exposure_scale.to_bits(),
        (-1.25_f32).exp2().to_bits()
    );
    let effective_source_peak =
        HDR_REFERENCE_WHITE_NITS.max(HLG_PATTERN_SOURCE_PEAK_NITS * (-1.25_f32).exp2());
    assert_eq!(
        parameters.effective_source_peak_nits.to_bits(),
        effective_source_peak.to_bits(),
    );
    assert_eq!(
        parameters.effective_source_peak_pq.to_bits(),
        pq_oetf(effective_source_peak / 10_000.0).to_bits(),
    );
    assert_eq!(
        parameters.output_peak_pq.to_bits(),
        pq_oetf(HDR_REFERENCE_WHITE_NITS / 10_000.0).to_bits(),
    );
}

#[test]
fn the_view_center_is_split_without_losing_a_pixel() {
    let last = f64::from(u32::MAX);
    for (center, expected) in [
        (0.0, (0, 0.0)),
        (0.5, (0, 0.5)),
        (2_000.0, (2_000, 0.0)),
        (16_777_217.0, (16_777_217, 0.0)),
        (16_777_217.5, (16_777_217, 0.5)),
        (35_000_001.25, (35_000_001, 0.25)),
        // Right below a pixel, the position inside the one before it is
        // rounded. The pixel itself is not.
        (16_777_217.0 - 1e-8, (16_777_216, 1.0)),
        (f64::from(i32::MAX) - 0.5, (2_147_483_646, 0.5)),
        (f64::from(i32::MAX), (2_147_483_647, 0.0)),
        (f64::from(i32::MAX) + 1.5, (2_147_483_648, 0.5)),
        (last - 0.5, (u32::MAX - 1, 0.5)),
        // The end of the image belongs to its last pixel.
        (last, (u32::MAX - 1, 1.0)),
        // No view has such a center.
        (last + 1.5, (u32::MAX - 1, 1.0)),
        (f64::INFINITY, (u32::MAX - 1, 1.0)),
        (-0.0, (0, 0.0)),
        (-0.25, (0, 0.0)),
        (f64::NEG_INFINITY, (0, 0.0)),
        (f64::NAN, (0, 0.0)),
    ] {
        assert_eq!(split_center(center, u32::MAX), expected, "{center}");
    }
    assert_eq!(split_center(12.0, 12), (11, 1.0));
    assert_eq!(split_center(13.5, 12), (11, 1.0));
}

#[test]
fn shader_parameters_keep_the_center_of_a_long_image_exact() {
    let image = (1, 70_000_001);
    // An odd side of the window puts its middle into the middle of a pixel.
    for (viewport, quarter_turns, expected) in [
        ((800, 601), 0, (0, 0.0, 35_000_001, 0.5)),
        ((800, 601), 1, (0, 0.5, 35_000_001, 0.0)),
        ((800, 601), 2, (0, 0.0, 35_000_001, 0.5)),
        ((800, 601), 3, (0, 0.5, 35_000_001, 0.0)),
        ((800, 600), 0, (0, 0.0, 35_000_001, 0.0)),
    ] {
        let view = ViewTransform::fit(image.into(), viewport.into());
        let mut view = view_after_turns(view, quarter_turns);
        view.set_one_to_one();
        // From 35,000,000.5, which is snapped to a pixel afterwards.
        pan_to(&mut view, (0.5, 35_000_001.25));
        let params = LongImageTest::params(Some(image), viewport, Some(view));
        let actual = (
            params.view_center_pixel_x,
            params.view_center_fraction_x,
            params.view_center_pixel_y,
            params.view_center_fraction_y,
        );
        assert_eq!(actual, expected, "{viewport:?}, {quarter_turns} turns");
    }
}

#[test]
fn shader_parameters_scale_the_source_peak_with_the_presentation_white() {
    let candidate = SurfaceCandidate {
        color_space: SurfaceColorSpace::Bt2100Pq,
        format: TextureFormat::Rgb10a2Unorm,
    };
    for white_nits in [120.0_f32, 300.0] {
        // The display peak differs, so the test fails if the shader takes it.
        let output = OutputLuminance {
            peak_nits: 600.0,
            white_nits,
            display_peak_nits: 900.0,
        };
        let parameters = shader_parameters(
            test_surface_selection_with_output(candidate, output),
            RENDERING_OPTIONS,
            Some((800, 600)),
            1_000.0,
            (1_920, 1_080),
            None,
            false,
        );
        // The scaled peak stays above white, so it is the effective peak.
        let source_peak_nits = 1_000.0 * (white_nits / HDR_REFERENCE_WHITE_NITS);
        assert_eq!(
            parameters.presentation_white_nits.to_bits(),
            white_nits.to_bits()
        );
        assert_eq!(
            parameters.effective_source_peak_nits.to_bits(),
            source_peak_nits.to_bits()
        );
        assert_eq!(
            parameters.effective_source_peak_pq.to_bits(),
            pq_oetf(source_peak_nits / 10_000.0).to_bits()
        );
        assert_eq!(parameters.output_peak_nits.to_bits(), 600.0_f32.to_bits());
    }

    // Three stops darker, the scaled peak falls below white. White is then
    // the effective peak, so nothing below it is tone-mapped.
    let darkened = shader_parameters(
        test_surface_selection_with_output(
            candidate,
            OutputLuminance {
                peak_nits: 600.0,
                white_nits: 300.0,
                display_peak_nits: 600.0,
            },
        ),
        RenderingOptions {
            exposure_stops: -3.0,
            ..RENDERING_OPTIONS
        },
        Some((800, 600)),
        1_000.0,
        (1_920, 1_080),
        None,
        false,
    );
    assert_eq!(
        darkened.effective_source_peak_nits.to_bits(),
        300.0_f32.to_bits()
    );
}

#[test]
fn shader_constants_mirror_the_working_white_and_hlg_pattern_peak() {
    let shader = include_str!("../shaders/presentation.wgsl");
    for expected in [
        format!("const WORKING_REFERENCE_WHITE_NITS: f32 = {HDR_REFERENCE_WHITE_NITS:?};"),
        format!("const HLG_PATTERN_SOURCE_PEAK_NITS: f32 = {HLG_PATTERN_SOURCE_PEAK_NITS:?};"),
    ] {
        assert!(
            shader.contains(&expected),
            "shader must contain `{expected}`"
        );
    }
}

#[test]
fn diagnostics_pattern_requires_the_explicit_startup_option() {
    let candidate = SurfaceCandidate {
        color_space: SurfaceColorSpace::Srgb,
        format: TextureFormat::Bgra8UnormSrgb,
    };
    let parameters = |image_dimensions, diagnostics_pattern| {
        shader_parameters(
            test_surface_selection(candidate, HDR_REFERENCE_WHITE_NITS),
            RenderingOptions {
                exposure_stops: 1.0,
                ..RENDERING_OPTIONS
            },
            image_dimensions,
            HLG_PATTERN_SOURCE_PEAK_NITS,
            (1_920, 1_080),
            None,
            diagnostics_pattern,
        )
    };

    assert_eq!(
        parameters(None, false).content_mode,
        ContentMode::EmptyState
    );
    // The welcome screen has no image to expose.
    assert_eq!(
        parameters(None, false).exposure_scale.to_bits(),
        1.0_f32.to_bits()
    );
    assert_eq!(
        parameters(None, true).content_mode,
        ContentMode::DiagnosticsPattern
    );
    assert_eq!(
        parameters(Some((800, 600)), true).content_mode,
        ContentMode::DecodedImage
    );
}

#[test]
fn unloaded_source_peak_matches_the_visible_content() {
    assert_eq!(
        unloaded_source_peak_nits(false).to_bits(),
        HDR_REFERENCE_WHITE_NITS.to_bits()
    );
    assert_eq!(
        unloaded_source_peak_nits(true).to_bits(),
        HLG_PATTERN_SOURCE_PEAK_NITS.to_bits()
    );
}

#[test]
fn background_modes_have_stable_shader_values_and_cycle() {
    let shader = include_str!("../shaders/presentation.wgsl");
    let modes = [
        (BackgroundMode::Black, "BACKGROUND_BLACK"),
        (BackgroundMode::MiddleGray, "BACKGROUND_MIDDLE_GRAY"),
        (BackgroundMode::White, "BACKGROUND_WHITE"),
        (BackgroundMode::Checkerboard, "BACKGROUND_CHECKERBOARD"),
    ];
    for (index, &(mode, shader_name)) in modes.iter().enumerate() {
        let expected = format!(
            "const {shader_name}: u32 = {}u;",
            background_shader_mode(mode)
        );
        assert!(
            shader.contains(&expected),
            "shader must contain `{expected}`"
        );
        assert_eq!(next_background(mode), modes[(index + 1) % modes.len()].0);
    }
}

#[test]
fn resampling_reserves_gpu_memory_before_tiles() {
    let viewport = (3840, 2160);
    let view = ViewTransform::fit(
        PhysicalSize::new(8000, 4000),
        PhysicalSize::new(viewport.0, viewport.1),
    );
    let required =
        required_resampling_gpu_bytes(viewport, view.scale(), 16_384, false).expect("non-1:1 view");
    let coarse_bytes = 32 * 1024 * 1024;
    let total_bytes = coarse_bytes + required;
    let reservation = resampling_reservation(
        viewport,
        Some(view),
        16_384,
        total_bytes - coarse_bytes,
        false,
    );
    let reserved = reservation.bytes();

    assert_eq!(reservation, ResamplingReservation::Reserved(required));
    assert_eq!(reserved, required);
    assert_eq!(
        maximum_capacity(100, total_bytes - coarse_bytes - reserved, u32::MAX),
        0
    );
    assert_eq!(
        resampling_reservation(viewport, Some(view), 16_384, required - 1, false),
        ResamplingReservation::Insufficient {
            required,
            available: required - 1,
        }
    );

    let one_tile = rgba16f_texture_budget_bytes(
        tile_texture_extent(),
        tile_texture_extent(),
        crate::gpu::tiles::TILE_MIP_LEVEL_COUNT,
        1,
    );
    assert_eq!(maximum_capacity(100, one_tile - 1, u32::MAX), 0);
    assert_eq!(maximum_capacity(100, one_tile, u32::MAX), 1);

    let unit_view = ViewTransform::fit(
        PhysicalSize::new(viewport.0, viewport.1),
        PhysicalSize::new(viewport.0, viewport.1),
    );
    assert_eq!(
        resampling_reservation(viewport, Some(unit_view), 16_384, u64::MAX, false),
        ResamplingReservation::NotRequired
    );
    assert_eq!(
        resampling_reservation(viewport, Some(unit_view), 16_384, required, true),
        ResamplingReservation::Reserved(required)
    );
}

/// A window whose resampled texture takes one MiB more once it is turned,
/// because texture rows are padded.
const VIEWPORT_THAT_GROWS_WHEN_TURNED: (u32, u32) = (1_928, 1_025);

#[test]
fn a_rotated_viewport_fits_its_own_reservation() {
    let viewport = VIEWPORT_THAT_GROWS_WHEN_TURNED;
    let bytes = |(width, height)| rgba16f_texture_budget_bytes(width, height, 1, 1);
    assert!(bytes((viewport.1, viewport.0)) > bytes(viewport));

    let mut view = ViewTransform::fit(PhysicalSize::new(600, 400), viewport.into());
    for quarter_turns in 0..4 {
        assert_eq!(view.rotation().quarter_turns(), quarter_turns);
        assert_eq!(
            resampling_reservation(viewport, Some(view), 16_384, u64::MAX, false),
            ResamplingReservation::Reserved(bytes(turned_sides(quarter_turns, viewport))),
            "{quarter_turns} turns"
        );
        view.rotate_clockwise();
    }
}

#[test]
fn tile_cache_keeps_in_budget_slots_when_viewport_shrinks() {
    let tile_bytes = |slots: u32| {
        rgba16f_texture_budget_bytes(
            tile_texture_extent(),
            tile_texture_extent(),
            crate::gpu::tiles::TILE_MIP_LEVEL_COUNT,
            slots,
        )
    };
    let large_budget = 900 * 1024 * 1024;
    let current = working_set_capacity(96, (2049, 1537), large_budget, u32::MAX);
    let smaller = working_set_capacity(96, (2048, 1536), large_budget, u32::MAX);
    assert!(current > smaller);

    // Same capacity and within budget: no rebuild.
    assert!(!tile_cache_needs_rebuild(
        current,
        tile_bytes(current),
        current,
        large_budget,
    ));
    // Viewport shrank across a 512 px tile boundary, but the existing cache
    // still fits `tile_gpu_bytes`: keep resident tiles instead of rebuilding.
    assert!(!tile_cache_needs_rebuild(
        current,
        tile_bytes(current),
        smaller,
        large_budget,
    ));
    // Viewport grew and needs more slots than the cache holds: must rebuild.
    assert!(tile_cache_needs_rebuild(
        smaller,
        tile_bytes(smaller),
        current,
        large_budget,
    ));
    // Tightening `tile_gpu_bytes` below the current cache's footprint MUST
    // shrink/rebuild even when `current > desired`, preserving the GPU limit.
    let tight_budget = tile_bytes(smaller);
    assert!(tile_cache_needs_rebuild(
        current,
        tile_bytes(current),
        smaller,
        tight_budget,
    ));
    // Dropping to zero budget rebuilds an active cache back to fallback.
    assert!(tile_cache_needs_rebuild(smaller, tile_bytes(smaller), 0, 0,));
}

#[test]
fn svg_views_resample_immediately_while_rasters_stay_debounced() {
    assert_eq!(resampling_timing(true), ResamplingTiming::Immediate);
    assert_eq!(resampling_timing(false), ResamplingTiming::Debounced);
}

#[test]
fn image_sampler_filters_linearly_at_every_stage() {
    let descriptor = image_sampler_descriptor();
    assert_eq!(descriptor.mag_filter, wgpu::FilterMode::Linear);
    assert_eq!(descriptor.min_filter, wgpu::FilterMode::Linear);
    assert_eq!(descriptor.mipmap_filter, wgpu::MipmapFilterMode::Linear);
}

#[test]
fn svg_one_to_one_uses_the_snapped_intrinsic_canvas() {
    let svg = br#"<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24">
        <rect width="24" height="24" fill="white"/>
    </svg>"#;
    let image = decode_memory(svg, DecodeLimits::from_memory_ceiling_mib(2)).expect("SVG");
    let mut view = ViewTransform::fit(
        PhysicalSize::new(image.width, image.height),
        PhysicalSize::new(51, 49),
    );
    assert!(view.scale() > 2.0);
    view.set_one_to_one();
    assert_eq!(view.scale(), 1.0);
    let center = view.center();
    assert_eq!(center, PhysicalPosition::new(11.5, 11.5));
    let mut output = Vec::new();
    let bytes = image
        .svg
        .as_ref()
        .expect("SVG source")
        .render_viewport_rgba16f(
            (51, 49),
            (center.x, center.y),
            view.scale(),
            &mut output,
            || false,
        )
        .expect("render 1:1");
    assert_eq!(bytes, 24 * 24 * 4);
    let opaque = |x: usize, y: usize| output[(y * 51 + x) * 8 + 7] != 0;
    assert!(!opaque(13, 13));
    assert!(opaque(14, 13));
    assert!(opaque(37, 36));
    assert!(!opaque(38, 36));
}

#[test]
#[ignore = "requires a native GPU adapter for viewport uploads"]
fn svg_viewport_upload_falls_back_to_coarse_and_recovers() {
    let bytes = br#"<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64">
        <defs><pattern id="p" width="16" height="16" patternUnits="userSpaceOnUse">
            <rect width="8" height="8" fill="red"/>
        </pattern></defs>
        <rect width="64" height="64" fill="url(#p)"/>
    </svg>"#;
    let image = decode_memory(bytes, DecodeLimits::from_memory_ceiling_mib(2)).expect("SVG");
    let (device, queue) = request_native_test_gpu(
        wgpu::Features::empty(),
        "SVG resampling requires a native GPU adapter",
    );
    let (sender, ready) = std::sync::mpsc::channel();
    let workers = WorkerContext {
        device,
        queue,
        work_ready: Arc::new(move || {
            let _ = sender.send(());
        }),
        submission_lock: Arc::new(Mutex::new(())),
    };
    let size = PhysicalSize::new(64, 64);
    let mut view = ViewTransform::fit(size, size);
    let thread = ResamplingThread::spawn(workers.clone()).expect("spawn resampling thread");
    let (mut state, reservation) = create_image_state(
        &workers,
        Some(&thread),
        (64, 64),
        64 * 1024 * 1024,
        &image,
        view,
    )
    .expect("create SVG state");
    assert!(state.is_svg);
    assert!(reservation.bytes() > 0);
    assert_eq!(state.bindings.tile_cache.tile_columns(), 0);
    let resampler = &mut state.bindings.viewport_resampler;
    let mut render = |view, timing| {
        resampler.request_view(&workers.device, (64, 64), Some(view), 16_384, timing);
        assert!(!resampler.is_active());
        ready
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("worker completion");
        resampler.process_completions(&workers.device);
        resampler.is_active()
    };
    assert!(render(view, ResamplingTiming::Immediate));
    view.zoom_at(PhysicalPosition::new(32.0, 32.0), 64.0);
    assert!(!render(view, ResamplingTiming::Debounced));
    assert_eq!(
        state.bindings.coarse_texture.width(),
        image.store.coarse_dimensions().0
    );
    view.set_one_to_one();
    assert!(render(view, ResamplingTiming::Immediate));
    assert_eq!(resampler.texture().width(), 64);
}

#[test]
#[ignore = "requires a native GPU adapter for offscreen tile-boundary execution"]
fn tiled_shader_matches_continuous_sampling_across_boundaries() {
    const IMAGE_WIDTH: u32 = TILE_SIZE * 2;
    const IMAGE_HEIGHT: u32 = 2;
    const VIEWPORT_WIDTH: u32 = 8;
    const VIEWPORT_HEIGHT: u32 = 2;

    let (device, queue) = request_native_test_gpu(
        wgpu::Features::empty(),
        "tile-boundary test requires a native GPU adapter",
    );

    let mut fixture = Vec::with_capacity(usize::try_from(IMAGE_WIDTH * IMAGE_HEIGHT * 4).unwrap());
    for _ in 0..IMAGE_HEIGHT {
        for x in 0..IMAGE_WIDTH {
            let value = f32::from(u16::try_from(x).unwrap())
                / f32::from(u16::try_from(IMAGE_WIDTH - 1).unwrap());
            fixture.extend_from_slice(&[value, 0.25, 1.0 - value, 1.0]);
        }
    }
    let cache =
        TileCache::from_canonical_pixels(&device, &queue, &fixture, IMAGE_WIDTH, IMAGE_HEIGHT);

    for scale in [0.5, 0.75, 1.0, 1.5, 2.0] {
        let mut view = ViewTransform::fit(
            PhysicalSize::new(IMAGE_WIDTH, IMAGE_HEIGHT),
            PhysicalSize::new(VIEWPORT_WIDTH, VIEWPORT_HEIGHT),
        );
        let center = PhysicalPosition::new(
            f64::from(VIEWPORT_WIDTH) / 2.0,
            f64::from(VIEWPORT_HEIGHT) / 2.0,
        );
        view.zoom_at(center, scale / view.scale());
        let desired_center = 511.5 + 1.5 / scale;
        view.pan_by((512.0 - desired_center) * scale, 0.0);
        let reference = render_offscreen_scene(
            &device,
            &queue,
            SurfaceColorSpace::Srgb,
            TextureFormat::Rgba8UnormSrgb,
            OutputLuminance::fixed_white(HDR_REFERENCE_WHITE_NITS),
            BackgroundMode::Black,
            0.0,
            HDR_REFERENCE_WHITE_NITS,
            Some(&fixture),
            None,
            None,
            &[],
            (IMAGE_WIDTH, IMAGE_HEIGHT),
            (VIEWPORT_WIDTH, VIEWPORT_HEIGHT),
            Some(view),
        );
        let tiled = render_offscreen_scene(
            &device,
            &queue,
            SurfaceColorSpace::Srgb,
            TextureFormat::Rgba8UnormSrgb,
            OutputLuminance::fixed_white(HDR_REFERENCE_WHITE_NITS),
            BackgroundMode::Black,
            0.0,
            HDR_REFERENCE_WHITE_NITS,
            None,
            None,
            Some(&cache),
            &[],
            (IMAGE_WIDTH, IMAGE_HEIGHT),
            (VIEWPORT_WIDTH, VIEWPORT_HEIGHT),
            Some(view),
        );
        for (pixel, (reference, tiled)) in reference.iter().zip(&tiled).enumerate() {
            for (channel, (&reference, &tiled)) in reference.iter().zip(tiled).enumerate() {
                assert!(
                    (reference - tiled).abs() <= 5.0e-3,
                    "scale {scale}, pixel {pixel}, channel {channel}: reference {reference}, tiled {tiled}",
                );
            }
        }
    }
}

#[test]
#[ignore = "requires a native GPU adapter for offscreen image-edge execution"]
fn a_fragment_on_the_far_image_edge_shows_the_background() {
    const IMAGE_WIDTH: u32 = TILE_SIZE * 5;
    const IMAGE_HEIGHT: u32 = 2;
    const SCALE: f64 = 0.25;
    // At this scale the centered image spans viewport pixels 0 to 639, and
    // pixel 640 is centered exactly on the image's right edge.
    const VIEWPORT_WIDTH: u32 = 641;
    const EDGE_PIXEL: usize = 640;

    let (device, queue) = request_native_test_gpu(
        wgpu::Features::empty(),
        "image-edge test requires a native GPU adapter",
    );
    let fixture =
        [0.5, 0.25, 0.75, 1.0].repeat(usize::try_from(IMAGE_WIDTH * IMAGE_HEIGHT).unwrap());
    let cache =
        TileCache::from_canonical_pixels(&device, &queue, &fixture, IMAGE_WIDTH, IMAGE_HEIGHT);
    let mut view = ViewTransform::fit(
        PhysicalSize::new(IMAGE_WIDTH, IMAGE_HEIGHT),
        PhysicalSize::new(VIEWPORT_WIDTH, 1),
    );
    let center = PhysicalPosition::new(f64::from(VIEWPORT_WIDTH) / 2.0, 0.5);
    view.zoom_at(center, SCALE / view.scale());

    for (path, canonical_pixels, tiled_resources) in [
        ("coarse", Some(fixture.as_slice()), None),
        ("tiled", None, Some(&cache)),
    ] {
        let actual = render_offscreen_scene(
            &device,
            &queue,
            SurfaceColorSpace::Srgb,
            TextureFormat::Rgba8UnormSrgb,
            OutputLuminance::fixed_white(HDR_REFERENCE_WHITE_NITS),
            BackgroundMode::Black,
            0.0,
            HDR_REFERENCE_WHITE_NITS,
            canonical_pixels,
            None,
            tiled_resources,
            &[],
            (IMAGE_WIDTH, IMAGE_HEIGHT),
            (VIEWPORT_WIDTH, 1),
            Some(view),
        );
        for pixel in [0, EDGE_PIXEL - 1] {
            assert!(
                actual[pixel][..3].iter().all(|&channel| channel > 0.1),
                "{path} pixel {pixel} should show the image: {:?}",
                actual[pixel],
            );
        }
        assert!(
            actual[EDGE_PIXEL][..3]
                .iter()
                .all(|&channel| channel == 0.0),
            "{path} pixel {EDGE_PIXEL} should show the background: {:?}",
            actual[EDGE_PIXEL],
        );
    }
}

#[test]
#[ignore = "requires a native GPU adapter for offscreen 1:1 sampling execution"]
fn one_to_one_copies_image_pixels_exactly() {
    const IMAGE_WIDTH: u32 = 8;
    const IMAGE_HEIGHT: u32 = 2;
    // An odd viewport puts the unsnapped centers between image pixels.
    const VIEWPORT_WIDTH: u32 = 7;
    const TOLERANCE: f32 = 2.0 / 255.0;

    let (device, queue) = request_native_test_gpu(
        wgpu::Features::empty(),
        "1:1 sampling test requires a native GPU adapter",
    );
    // One-pixel black and white columns: averaging neighbors gives gray.
    let fixture = (0..IMAGE_WIDTH * IMAGE_HEIGHT)
        .flat_map(|index| {
            let level = f32::from(u8::try_from(index % IMAGE_WIDTH % 2).unwrap());
            [level, level, level, 1.0]
        })
        .collect::<Vec<_>>();
    let cache =
        TileCache::from_canonical_pixels(&device, &queue, &fixture, IMAGE_WIDTH, IMAGE_HEIGHT);
    let mut view = ViewTransform::fit(
        PhysicalSize::new(IMAGE_WIDTH, IMAGE_HEIGHT),
        PhysicalSize::new(VIEWPORT_WIDTH, 1),
    );
    view.set_one_to_one();

    for (path, canonical_pixels, tiled_resources) in [
        ("coarse", Some(fixture.as_slice()), None),
        ("tiled", None, Some(&cache)),
    ] {
        let actual = render_offscreen_scene(
            &device,
            &queue,
            SurfaceColorSpace::Srgb,
            TextureFormat::Rgba8UnormSrgb,
            OutputLuminance::fixed_white(HDR_REFERENCE_WHITE_NITS),
            BackgroundMode::Black,
            0.0,
            HDR_REFERENCE_WHITE_NITS,
            canonical_pixels,
            None,
            tiled_resources,
            &[],
            (IMAGE_WIDTH, IMAGE_HEIGHT),
            (VIEWPORT_WIDTH, 1),
            Some(view),
        );
        for (x, pixel) in actual.iter().enumerate() {
            let expected = if pixel[0] > 0.5 { 1.0 } else { 0.0 };
            assert!(
                pixel[..3]
                    .iter()
                    .all(|&channel| (channel - expected).abs() <= TOLERANCE),
                "{path} pixel {x} should be black or white: {pixel:?}",
            );
        }
        assert!(
            actual
                .windows(2)
                .all(|pair| (pair[0][0] - pair[1][0]).abs() > 0.5),
            "{path} columns should alternate: {actual:?}",
        );
    }
}

#[test]
#[ignore = "requires a native GPU adapter for offscreen magnification execution"]
fn magnified_coarse_preview_interpolates_linearly() {
    const IMAGE_WIDTH: u32 = 2;
    const SCALE: f64 = 8.0;
    const VIEWPORT_WIDTH: u32 = 16;
    // One sRGB code near white spans less than 0.01 of linear light.
    const TOLERANCE: f64 = 0.02;

    let (device, queue) = request_native_test_gpu(
        wgpu::Features::empty(),
        "magnification test requires a native GPU adapter",
    );
    // One black and one white pixel: nearest-neighbor shows only the two levels.
    let fixture = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let mut view = ViewTransform::fit(
        PhysicalSize::new(IMAGE_WIDTH, 1),
        PhysicalSize::new(VIEWPORT_WIDTH, 1),
    );
    let center = PhysicalPosition::new(f64::from(VIEWPORT_WIDTH) / 2.0, 0.5);
    view.zoom_at(center, SCALE / view.scale());
    assert_eq!(view.scale(), SCALE);
    // render_offscreen_scene keeps these defaults: the coarse preview, not a
    // resampled viewport, is what the screen magnifies.
    let params = shader_parameters(
        test_surface_selection(
            SurfaceCandidate {
                color_space: SurfaceColorSpace::Srgb,
                format: TextureFormat::Rgba8UnormSrgb,
            },
            HDR_REFERENCE_WHITE_NITS,
        ),
        RENDERING_OPTIONS,
        Some((IMAGE_WIDTH, 1)),
        HDR_REFERENCE_WHITE_NITS,
        (VIEWPORT_WIDTH, 1),
        Some(view),
        false,
    );
    assert!(!params.resampled_viewport);
    assert!(!params.tiled_image);

    let actual = render_offscreen_scene(
        &device,
        &queue,
        SurfaceColorSpace::Srgb,
        TextureFormat::Rgba8UnormSrgb,
        OutputLuminance::fixed_white(HDR_REFERENCE_WHITE_NITS),
        BackgroundMode::Black,
        0.0,
        HDR_REFERENCE_WHITE_NITS,
        Some(&fixture),
        None,
        None,
        &[],
        (IMAGE_WIDTH, 1),
        (VIEWPORT_WIDTH, 1),
        Some(view),
    );
    for (x, pixel) in actual.iter().enumerate() {
        // Bilinear weight between the texel centers at 0.5 and 1.5,
        // clamped to the edge texels outside them.
        let image_x = (f64::from(u32::try_from(x).unwrap()) + 0.5) / SCALE;
        let expected = (image_x - 0.5).clamp(0.0, 1.0);
        assert!(
            pixel[..3]
                .iter()
                .all(|&channel| (f64::from(channel) - expected).abs() <= TOLERANCE),
            "pixel {x} should interpolate to {expected}: {pixel:?}",
        );
    }
    let intermediate = actual
        .iter()
        .filter(|pixel| (0.05..=0.95).contains(&pixel[0]))
        .count();
    assert!(
        intermediate >= 6,
        "magnification must not step like nearest-neighbor: {actual:?}",
    );
    assert!(
        actual.windows(2).all(|pair| pair[1][0] >= pair[0][0]),
        "the ramp should rise monotonically: {actual:?}",
    );
}

const OFFSCREEN_WIDTH: u32 = 7;
const OFFSCREEN_HEIGHT: u32 = 2;
const PATCH_NITS: [f32; 7] = [
    0.0,
    100.0,
    HDR_REFERENCE_WHITE_NITS,
    1_000.0,
    4_000.0,
    10_000.0,
    12_000.0,
];

struct OffscreenTestGpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

#[derive(Clone, Copy)]
struct OffscreenRenderRequest<'a> {
    color_space: SurfaceColorSpace,
    format: TextureFormat,
    peak_nits: f32,
    background: BackgroundMode,
    source_peak_nits: f32,
    canonical_pixels: Option<&'a [f32]>,
    /// Drawn by egui over the whole viewport.
    ui_pixel: Option<egui::Color32>,
    tiled_resources: Option<&'a TileCache>,
    blur_panels: &'a [BlurPanel],
}

#[derive(Clone, Copy)]
struct OffscreenOutputCase {
    color_space: SurfaceColorSpace,
    format: TextureFormat,
    encoding: OutputEncoding,
    peak_nits: f32,
    /// Allowed error in the target's code values, where the GPU rounds.
    tolerance: f64,
}

impl OffscreenOutputCase {
    /// The GPU may store either code next to the exact value, and near white
    /// one sRGB code spans more than 2/255 of linear light. So pixels are
    /// compared in code values, not in the decoded readback. Rounding undoes
    /// the f32 readback error, so a GPU code is exact again.
    fn assert_pixel(self, context: &str, actual: &[f32; 4], expected: [f64; 4]) {
        assert_rgba_close(
            &format!("{context}, in codes"),
            self.codes(actual.map(f64::from)).map(f64::round),
            self.codes(expected),
            self.tolerance,
        );
    }

    /// Maps a pixel to code values, clamped like a UNORM store. The 2-bit
    /// alpha of a 10-bit target is scaled like its color channels.
    fn codes(self, rgba: [f64; 4]) -> [f64; 4] {
        let unorm = |value: f64| value.clamp(0.0, 1.0);
        match self.format {
            TextureFormat::Rgba8UnormSrgb => {
                let [red, green, blue, alpha] = rgba.map(unorm);
                [
                    srgb_oetf(red) * 255.0,
                    srgb_oetf(green) * 255.0,
                    srgb_oetf(blue) * 255.0,
                    alpha * 255.0,
                ]
            }
            TextureFormat::Rgb10a2Unorm => rgba.map(|value| unorm(value) * 1_023.0),
            _ => unreachable!("offscreen test used unsupported target format"),
        }
    }
}

impl OffscreenTestGpu {
    fn new() -> Self {
        // Production image state clears tile textures, as the real device allows.
        let (device, queue) = request_native_test_gpu(
            wgpu::Features::CLEAR_TEXTURE,
            "offscreen color test requires a native GPU adapter",
        );
        Self { device, queue }
    }

    fn render(&self, request: OffscreenRenderRequest<'_>) -> Vec<[f32; 4]> {
        self.render_with_exposure(request, 0.0)
    }

    fn render_with_exposure(
        &self,
        request: OffscreenRenderRequest<'_>,
        exposure_stops: f32,
    ) -> Vec<[f32; 4]> {
        self.render_with_output(request, exposure_stops, HDR_REFERENCE_WHITE_NITS)
    }

    fn render_with_output(
        &self,
        request: OffscreenRenderRequest<'_>,
        exposure_stops: f32,
        white_nits: f32,
    ) -> Vec<[f32; 4]> {
        let has_image = request.canonical_pixels.is_some() || request.tiled_resources.is_some();
        render_offscreen_scene(
            &self.device,
            &self.queue,
            request.color_space,
            request.format,
            OutputLuminance {
                peak_nits: request.peak_nits,
                white_nits,
                display_peak_nits: request.peak_nits,
            },
            request.background,
            exposure_stops,
            request.source_peak_nits,
            request.canonical_pixels,
            request.ui_pixel,
            request.tiled_resources,
            request.blur_panels,
            (OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT),
            (OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT),
            has_image.then(|| {
                ViewTransform::fit(
                    PhysicalSize::new(OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT),
                    PhysicalSize::new(OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT),
                )
            }),
        )
    }
}

#[test]
#[ignore = "requires a native GPU adapter for offscreen shader execution"]
fn offscreen_shader_pixels_match_cpu_reference() {
    let gpu = OffscreenTestGpu::new();
    let luminance_fixture = canonical_luminance_fixture();

    assert_tiled_sampling_matches_canonical(&gpu);
    assert_output_transforms_match_reference(&gpu, &luminance_fixture);
    assert_exposure_matches_reference(&gpu, &luminance_fixture);
    assert_hdr_color_mapping_matches_reference(&gpu);
    assert_alpha_compositing_matches_reference(&gpu);
    assert_exposure_leaves_the_background_unexposed(&gpu);
    assert_transparent_pixels_use_background(&gpu);
    assert_ui_composition_matches_reference(&gpu, &luminance_fixture);
    assert_translucent_ui_blends_in_linear_light(&gpu);
    assert_sdr_white_matches_reference(&gpu);
    assert_presentation_white_matches_reference(&gpu, &luminance_fixture);
    assert_sdr_chromatic_fallback_matches_reference(&gpu);
    assert_negative_pixels_match_reference(&gpu);
    assert_measured_linear_peak_reaches_presentation(&gpu);
    assert_frosted_panels_compress_the_backdrop(&gpu);
}

fn canonical_luminance_fixture() -> Vec<f32> {
    let mut fixture =
        Vec::with_capacity(usize::try_from(OFFSCREEN_WIDTH * OFFSCREEN_HEIGHT * 4).unwrap());
    for _ in 0..OFFSCREEN_HEIGHT {
        for nits in PATCH_NITS {
            let working = nits / HDR_REFERENCE_WHITE_NITS;
            fixture.extend_from_slice(&[working, working, working, 1.0]);
        }
    }
    fixture
}

fn tiled_color_fixture() -> Vec<f32> {
    (0..usize::try_from(OFFSCREEN_WIDTH * OFFSCREEN_HEIGHT).unwrap())
        .flat_map(|index| {
            let alpha = [0.25, 0.5, 0.75, 1.0][index % 4];
            [
                f32::from(
                    u16::try_from(index % usize::try_from(OFFSCREEN_WIDTH).unwrap()).unwrap(),
                ) / 8.0,
                f32::from(
                    u16::try_from(index / usize::try_from(OFFSCREEN_WIDTH).unwrap()).unwrap(),
                ) / 2.0,
                0.125,
                alpha,
            ]
        })
        .collect()
}

fn assert_tiled_sampling_matches_canonical(gpu: &OffscreenTestGpu) {
    let fixture = tiled_color_fixture();
    let tiled_cache = TileCache::from_canonical_pixels(
        &gpu.device,
        &gpu.queue,
        &fixture,
        OFFSCREEN_WIDTH,
        OFFSCREEN_HEIGHT,
    );
    let reference = gpu.render(OffscreenRenderRequest {
        color_space: SurfaceColorSpace::Srgb,
        format: TextureFormat::Rgba8UnormSrgb,
        peak_nits: HDR_REFERENCE_WHITE_NITS,
        background: BackgroundMode::Checkerboard,
        source_peak_nits: HDR_REFERENCE_WHITE_NITS,
        canonical_pixels: Some(&fixture),
        ui_pixel: None,
        tiled_resources: None,
        blur_panels: &[],
    });
    let tiled = gpu.render(OffscreenRenderRequest {
        color_space: SurfaceColorSpace::Srgb,
        format: TextureFormat::Rgba8UnormSrgb,
        peak_nits: HDR_REFERENCE_WHITE_NITS,
        background: BackgroundMode::Checkerboard,
        source_peak_nits: HDR_REFERENCE_WHITE_NITS,
        canonical_pixels: None,
        ui_pixel: None,
        tiled_resources: Some(&tiled_cache),
        blur_panels: &[],
    });

    for (index, (reference, tiled)) in reference.iter().zip(&tiled).enumerate() {
        assert_rgba_close(
            &format!("tiled shader pixel {index}"),
            tiled.map(f64::from),
            reference.map(f64::from),
            1.0e-3,
        );
    }
}

fn assert_output_transforms_match_reference(gpu: &OffscreenTestGpu, fixture: &[f32]) {
    let cases = [
        OffscreenOutputCase {
            color_space: SurfaceColorSpace::Bt2100Pq,
            format: TextureFormat::Rgb10a2Unorm,
            encoding: OutputEncoding::Pq,
            peak_nits: 600.0,
            tolerance: 2.0,
        },
        OffscreenOutputCase {
            color_space: SurfaceColorSpace::Srgb,
            format: TextureFormat::Rgba8UnormSrgb,
            encoding: OutputEncoding::SdrSrgbHardware,
            peak_nits: HDR_REFERENCE_WHITE_NITS,
            tolerance: 2.0,
        },
    ];

    for case in cases {
        let actual = gpu.render(OffscreenRenderRequest {
            color_space: case.color_space,
            format: case.format,
            peak_nits: case.peak_nits,
            background: BackgroundMode::Black,
            source_peak_nits: HLG_PATTERN_SOURCE_PEAK_NITS,
            canonical_pixels: Some(fixture),
            ui_pixel: None,
            tiled_resources: None,
            blur_panels: &[],
        });
        let reference = output_reference(case, 1_000.0);
        for (index, nits) in PATCH_NITS.map(f64::from).into_iter().enumerate() {
            let working = nits / f64::from(HDR_REFERENCE_WHITE_NITS);
            case.assert_pixel(
                &format!("{:?} patch {nits}", case.color_space),
                &actual[index],
                reference.transform([working, working, working, 1.0]),
            );
        }
    }
}

fn assert_exposure_matches_reference(gpu: &OffscreenTestGpu, fixture: &[f32]) {
    let cases = [
        OffscreenOutputCase {
            color_space: SurfaceColorSpace::Bt2100Pq,
            format: TextureFormat::Rgb10a2Unorm,
            encoding: OutputEncoding::Pq,
            peak_nits: HDR_REFERENCE_WHITE_NITS,
            tolerance: 2.0,
        },
        OffscreenOutputCase {
            color_space: SurfaceColorSpace::Srgb,
            format: TextureFormat::Rgba8UnormSrgb,
            encoding: OutputEncoding::SdrSrgbHardware,
            peak_nits: HDR_REFERENCE_WHITE_NITS,
            tolerance: 2.0,
        },
    ];
    for case in cases {
        for (source_peak_nits, exposure_stops) in [(1_000.0, -1.0), (HDR_REFERENCE_WHITE_NITS, 1.0)]
        {
            let actual = gpu.render_with_exposure(
                OffscreenRenderRequest {
                    color_space: case.color_space,
                    format: case.format,
                    peak_nits: case.peak_nits,
                    background: BackgroundMode::Black,
                    source_peak_nits,
                    canonical_pixels: Some(fixture),
                    ui_pixel: None,
                    tiled_resources: None,
                    blur_panels: &[],
                },
                exposure_stops,
            );
            let reference = OutputTransform {
                exposure_stops: f64::from(exposure_stops),
                ..output_reference(case, source_peak_nits)
            };
            for (index, nits) in PATCH_NITS.map(f64::from).into_iter().enumerate() {
                let working = nits / f64::from(HDR_REFERENCE_WHITE_NITS);
                case.assert_pixel(
                    &format!(
                        "{:?} source peak {source_peak_nits} exposure {exposure_stops:+.1}, patch {nits}",
                        case.color_space
                    ),
                    &actual[index],
                    reference.transform([working, working, working, 1.0]));
            }
        }
    }
}

fn assert_hdr_color_mapping_matches_reference(gpu: &OffscreenTestGpu) {
    let colors_nits = [
        [1_000.0, 250.0, 40.0],
        [50.0, 600.0, 120.0],
        [40.0, 200.0, 1_000.0],
        [400.0, 400.0, 400.0],
        [203.0, 203.0, 203.0],
        [20.0, 5.0, 1.0],
        [0.0, 0.0, 0.0],
    ];
    let fixture = (0..OFFSCREEN_HEIGHT)
        .flat_map(|_| {
            colors_nits.into_iter().flat_map(|rgb| {
                [
                    rgb[0] / HDR_REFERENCE_WHITE_NITS,
                    rgb[1] / HDR_REFERENCE_WHITE_NITS,
                    rgb[2] / HDR_REFERENCE_WHITE_NITS,
                    1.0,
                ]
            })
        })
        .collect::<Vec<_>>();
    for case in [
        OffscreenOutputCase {
            color_space: SurfaceColorSpace::Bt2100Pq,
            format: TextureFormat::Rgb10a2Unorm,
            encoding: OutputEncoding::Pq,
            peak_nits: 600.0,
            tolerance: 2.0,
        },
        OffscreenOutputCase {
            color_space: SurfaceColorSpace::Srgb,
            format: TextureFormat::Rgba8UnormSrgb,
            encoding: OutputEncoding::SdrSrgbHardware,
            peak_nits: HDR_REFERENCE_WHITE_NITS,
            tolerance: 2.0,
        },
    ] {
        // At the display peak the curve is off, and brighter colors still clip.
        for source_peak_nits in [HLG_PATTERN_SOURCE_PEAK_NITS, case.peak_nits] {
            let actual = gpu.render(OffscreenRenderRequest {
                color_space: case.color_space,
                format: case.format,
                peak_nits: case.peak_nits,
                background: BackgroundMode::Black,
                source_peak_nits,
                canonical_pixels: Some(&fixture),
                ui_pixel: None,
                tiled_resources: None,
                blur_panels: &[],
            });
            let reference = output_reference(case, source_peak_nits);
            for (index, rgb) in colors_nits.into_iter().enumerate() {
                let working = rgb.map(|channel| f64::from(channel / HDR_REFERENCE_WHITE_NITS));
                case.assert_pixel(
                    &format!(
                        "{:?} source peak {source_peak_nits}, HDR color {index}",
                        case.color_space
                    ),
                    &actual[index],
                    reference.transform([working[0], working[1], working[2], 1.0]),
                );
            }
        }
    }
}

fn assert_alpha_compositing_matches_reference(gpu: &OffscreenTestGpu) {
    let mut fixture =
        vec![0.0_f32; usize::try_from(OFFSCREEN_WIDTH * OFFSCREEN_HEIGHT * 4).unwrap()];
    for row in 0..usize::try_from(OFFSCREEN_HEIGHT).unwrap() {
        for (x, alpha) in [0.0, 0.5, 1.0].into_iter().enumerate() {
            let offset = (row * usize::try_from(OFFSCREEN_WIDTH).unwrap() + x) * 4;
            fixture[offset..offset + 4].copy_from_slice(&[alpha, 0.0, 0.0, alpha]);
        }
    }
    let actual = gpu.render(OffscreenRenderRequest {
        color_space: SurfaceColorSpace::Srgb,
        format: TextureFormat::Rgba8UnormSrgb,
        peak_nits: HDR_REFERENCE_WHITE_NITS,
        background: BackgroundMode::Checkerboard,
        source_peak_nits: HLG_PATTERN_SOURCE_PEAK_NITS,
        canonical_pixels: Some(&fixture),
        ui_pixel: None,
        tiled_resources: None,
        blur_panels: &[],
    });
    let case = OffscreenOutputCase {
        color_space: SurfaceColorSpace::Srgb,
        format: TextureFormat::Rgba8UnormSrgb,
        encoding: OutputEncoding::SdrSrgbHardware,
        peak_nits: HDR_REFERENCE_WHITE_NITS,
        tolerance: 2.0,
    };
    let reference = output_reference(case, 1_000.0);
    for (x, alpha) in [0.0, 0.5, 1.0].into_iter().enumerate() {
        let composite = composite_linear([1.0, 0.0, 0.0, alpha], [0.18; 3]);
        case.assert_pixel(
            &format!("alpha {alpha}"),
            &actual[x],
            reference.transform([composite[0], composite[1], composite[2], 1.0]),
        );
    }
}

fn assert_exposure_leaves_the_background_unexposed(gpu: &OffscreenTestGpu) {
    const EXPOSURE_STOPS: f32 = -1.0;
    const SOURCE_PEAK_NITS: f32 = 1_000.0;
    const BACKGROUND: f64 = 0.18;
    let mut fixture =
        vec![0.0_f32; usize::try_from(OFFSCREEN_WIDTH * OFFSCREEN_HEIGHT * 4).unwrap()];
    for row in 0..usize::try_from(OFFSCREEN_HEIGHT).unwrap() {
        for (x, alpha) in [0.0, 0.5, 1.0].into_iter().enumerate() {
            let offset = (row * usize::try_from(OFFSCREEN_WIDTH).unwrap() + x) * 4;
            fixture[offset..offset + 4].copy_from_slice(&[alpha, 0.0, 0.0, alpha]);
        }
    }
    let case = OffscreenOutputCase {
        color_space: SurfaceColorSpace::Srgb,
        format: TextureFormat::Rgba8UnormSrgb,
        encoding: OutputEncoding::SdrSrgbHardware,
        peak_nits: HDR_REFERENCE_WHITE_NITS,
        tolerance: 2.0,
    };
    let actual = gpu.render_with_exposure(
        OffscreenRenderRequest {
            color_space: case.color_space,
            format: case.format,
            peak_nits: case.peak_nits,
            background: BackgroundMode::MiddleGray,
            source_peak_nits: SOURCE_PEAK_NITS,
            canonical_pixels: Some(&fixture),
            ui_pixel: None,
            tiled_resources: None,
            blur_panels: &[],
        },
        EXPOSURE_STOPS,
    );
    let reference = OutputTransform {
        exposure_stops: f64::from(EXPOSURE_STOPS),
        ..output_reference(case, SOURCE_PEAK_NITS)
    };
    // The reference exposes all of its input. Dividing the background by the
    // exposure scale cancels that, so only the image is exposed.
    let background = BACKGROUND / f64::from(EXPOSURE_STOPS).exp2();
    for (x, alpha) in [0.0, 0.5, 1.0].into_iter().enumerate() {
        let composite = composite_linear([1.0, 0.0, 0.0, alpha], [background; 3]);
        case.assert_pixel(
            &format!("alpha {alpha} at {EXPOSURE_STOPS:+} stops over middle gray"),
            &actual[x],
            reference.transform([composite[0], composite[1], composite[2], 1.0]),
        );
    }
}

fn assert_transparent_pixels_use_background(gpu: &OffscreenTestGpu) {
    let fixture = vec![0.0_f32; usize::try_from(OFFSCREEN_WIDTH * OFFSCREEN_HEIGHT * 4).unwrap()];
    let case = OffscreenOutputCase {
        color_space: SurfaceColorSpace::Srgb,
        format: TextureFormat::Rgba8UnormSrgb,
        encoding: OutputEncoding::SdrSrgbHardware,
        peak_nits: HDR_REFERENCE_WHITE_NITS,
        tolerance: 2.0,
    };
    let reference = output_reference(case, 1_000.0);
    for (background, level) in [
        (BackgroundMode::Black, 0.0),
        (BackgroundMode::Checkerboard, 0.18),
        (BackgroundMode::White, 1.0),
        (BackgroundMode::MiddleGray, 0.18),
    ] {
        let actual = gpu.render(OffscreenRenderRequest {
            color_space: case.color_space,
            format: case.format,
            peak_nits: case.peak_nits,
            background,
            source_peak_nits: HLG_PATTERN_SOURCE_PEAK_NITS,
            canonical_pixels: Some(&fixture),
            ui_pixel: None,
            tiled_resources: None,
            blur_panels: &[],
        });
        case.assert_pixel(
            &format!("{background:?} background"),
            &actual[0],
            reference.transform([level, level, level, 1.0]),
        );
    }
}

fn assert_ui_composition_matches_reference(gpu: &OffscreenTestGpu, fixture: &[f32]) {
    let cases = [
        OffscreenOutputCase {
            color_space: SurfaceColorSpace::Bt2100Pq,
            format: TextureFormat::Rgb10a2Unorm,
            encoding: OutputEncoding::Pq,
            peak_nits: 600.0,
            tolerance: 2.0,
        },
        OffscreenOutputCase {
            color_space: SurfaceColorSpace::Srgb,
            format: TextureFormat::Rgba8UnormSrgb,
            encoding: OutputEncoding::SdrSrgbHardware,
            peak_nits: HDR_REFERENCE_WHITE_NITS,
            tolerance: 1.0,
        },
    ];

    for case in cases {
        let actual = gpu.render(OffscreenRenderRequest {
            color_space: case.color_space,
            format: case.format,
            peak_nits: case.peak_nits,
            background: BackgroundMode::Black,
            source_peak_nits: HLG_PATTERN_SOURCE_PEAK_NITS,
            canonical_pixels: Some(fixture),
            ui_pixel: Some(egui::Color32::WHITE),
            tiled_resources: None,
            blur_panels: &[],
        });
        let expected = output_reference(case, HDR_REFERENCE_WHITE_NITS).transform([1.0; 4]);
        case.assert_pixel(
            &format!("{:?} UI pixel", case.color_space),
            &actual[0],
            expected,
        );
    }
}

/// egui premultiplies its sRGB-encoded colors by alpha. Half transparent
/// white must still add half of UI white in linear light, not the much
/// darker value that decoding the premultiplied color gives.
fn assert_translucent_ui_blends_in_linear_light(gpu: &OffscreenTestGpu) {
    let black = vec![0.0_f32; usize::try_from(OFFSCREEN_WIDTH * OFFSCREEN_HEIGHT * 4).unwrap()];
    let cases = [
        OffscreenOutputCase {
            color_space: SurfaceColorSpace::Bt2100Pq,
            format: TextureFormat::Rgb10a2Unorm,
            encoding: OutputEncoding::Pq,
            peak_nits: 600.0,
            tolerance: 2.0,
        },
        OffscreenOutputCase {
            color_space: SurfaceColorSpace::Srgb,
            format: TextureFormat::Rgba8UnormSrgb,
            encoding: OutputEncoding::SdrSrgbHardware,
            peak_nits: HDR_REFERENCE_WHITE_NITS,
            tolerance: 1.0,
        },
    ];
    for case in cases {
        let actual = gpu.render(OffscreenRenderRequest {
            color_space: case.color_space,
            format: case.format,
            peak_nits: case.peak_nits,
            background: BackgroundMode::Black,
            source_peak_nits: HDR_REFERENCE_WHITE_NITS,
            canonical_pixels: Some(&black),
            ui_pixel: Some(egui::Color32::from_white_alpha(128)),
            tiled_resources: None,
            blur_panels: &[],
        });
        let half = 128.0 / 255.0;
        let expected =
            output_reference(case, HDR_REFERENCE_WHITE_NITS).transform([half, half, half, 1.0]);
        case.assert_pixel(
            &format!("{:?} half transparent UI", case.color_space),
            &actual[0],
            expected,
        );
    }
}

fn assert_sdr_white_matches_reference(gpu: &OffscreenTestGpu) {
    let fixture = vec![1.0_f32; usize::try_from(OFFSCREEN_WIDTH * OFFSCREEN_HEIGHT * 4).unwrap()];
    let cases = [
        OffscreenOutputCase {
            color_space: SurfaceColorSpace::Bt2100Pq,
            format: TextureFormat::Rgb10a2Unorm,
            encoding: OutputEncoding::Pq,
            peak_nits: 600.0,
            tolerance: 2.0,
        },
        OffscreenOutputCase {
            color_space: SurfaceColorSpace::Srgb,
            format: TextureFormat::Rgba8UnormSrgb,
            encoding: OutputEncoding::SdrSrgbHardware,
            peak_nits: HDR_REFERENCE_WHITE_NITS,
            tolerance: 1.0,
        },
    ];

    for case in cases {
        let actual = gpu.render(OffscreenRenderRequest {
            color_space: case.color_space,
            format: case.format,
            peak_nits: case.peak_nits,
            background: BackgroundMode::Black,
            source_peak_nits: HDR_REFERENCE_WHITE_NITS,
            canonical_pixels: Some(&fixture),
            ui_pixel: None,
            tiled_resources: None,
            blur_panels: &[],
        });
        let reference = output_reference(case, HDR_REFERENCE_WHITE_NITS);
        case.assert_pixel(
            &format!("{:?} SDR white", case.color_space),
            &actual[0],
            reference.transform([1.0; 4]),
        );
    }
}

/// With a platform SDR white, such as from the Windows brightness slider,
/// working-space white, HDR highlights and UI white all follow that white.
fn assert_presentation_white_matches_reference(gpu: &OffscreenTestGpu, fixture: &[f32]) {
    // White, display peak, source peak and exposure. At +1 EV the patches
    // land in the middle of the tone curve. The last two cases are SDR images:
    // on a dim Windows display with 80-nit white and a 200-nit peak, which used
    // to fall back to sRGB, and on macOS without EDR headroom.
    for (white_nits, peak_nits, source_peak_nits, exposure_stops) in [
        (120.0, 600.0, 1_000.0, 0.0),
        (300.0, 600.0, 1_000.0, 0.0),
        (300.0, 600.0, 1_000.0, 1.0),
        (80.0, 200.0, HDR_REFERENCE_WHITE_NITS, 0.0),
        (100.0, 100.0, HDR_REFERENCE_WHITE_NITS, 0.0),
    ] {
        let case = OffscreenOutputCase {
            color_space: SurfaceColorSpace::Bt2100Pq,
            format: TextureFormat::Rgb10a2Unorm,
            encoding: OutputEncoding::Pq,
            peak_nits,
            tolerance: 2.0,
        };
        let request = OffscreenRenderRequest {
            color_space: case.color_space,
            format: case.format,
            peak_nits,
            background: BackgroundMode::Black,
            source_peak_nits,
            canonical_pixels: Some(fixture),
            ui_pixel: None,
            tiled_resources: None,
            blur_panels: &[],
        };
        let context =
            format!("{white_nits}-nit white, {peak_nits}-nit peak, {exposure_stops:+} EV");
        let image = gpu.render_with_output(request, exposure_stops, white_nits);
        let reference = OutputTransform {
            presentation_white_nits: f64::from(white_nits),
            exposure_stops: f64::from(exposure_stops),
            ..output_reference(case, source_peak_nits)
        };
        for (index, nits) in PATCH_NITS.map(f64::from).into_iter().enumerate() {
            let working = nits / f64::from(HDR_REFERENCE_WHITE_NITS);
            case.assert_pixel(
                &format!("{context}, patch {nits}"),
                &image[index],
                reference.transform([working, working, working, 1.0]),
            );
        }

        // Exposure leaves the UI alone, so its white is the unexposed white.
        let ui = gpu.render_with_output(
            OffscreenRenderRequest {
                ui_pixel: Some(egui::Color32::WHITE),
                ..request
            },
            exposure_stops,
            white_nits,
        );
        let ui_white = OutputTransform {
            presentation_white_nits: f64::from(white_nits),
            ..output_reference(case, HDR_REFERENCE_WHITE_NITS)
        };
        case.assert_pixel(
            &format!("{context}, UI pixel"),
            &ui[0],
            ui_white.transform([1.0; 4]),
        );
    }
}

fn assert_sdr_chromatic_fallback_matches_reference(gpu: &OffscreenTestGpu) {
    let working = [
        500.0 / HDR_REFERENCE_WHITE_NITS,
        0.0,
        800.0 / HDR_REFERENCE_WHITE_NITS,
        1.0,
    ];
    let fixture = working
        .into_iter()
        .cycle()
        .take(usize::try_from(OFFSCREEN_WIDTH * OFFSCREEN_HEIGHT * 4).unwrap())
        .collect::<Vec<_>>();
    let case = OffscreenOutputCase {
        color_space: SurfaceColorSpace::Srgb,
        format: TextureFormat::Rgba8UnormSrgb,
        encoding: OutputEncoding::SdrSrgbHardware,
        peak_nits: HDR_REFERENCE_WHITE_NITS,
        tolerance: 1.0,
    };
    let actual = gpu.render(OffscreenRenderRequest {
        color_space: case.color_space,
        format: case.format,
        peak_nits: case.peak_nits,
        background: BackgroundMode::Black,
        source_peak_nits: HDR_REFERENCE_WHITE_NITS,
        canonical_pixels: Some(&fixture),
        ui_pixel: None,
        tiled_resources: None,
        blur_panels: &[],
    });
    let reference = output_reference(case, HDR_REFERENCE_WHITE_NITS);
    case.assert_pixel(
        "SDR chromatic fallback",
        &actual[0],
        reference.transform(working.map(f64::from)),
    );
}

fn assert_negative_pixels_match_reference(gpu: &OffscreenTestGpu) {
    let patches = [
        [-0.25, 0.5, 0.5, 0.5],
        [-0.25, 0.5, 0.5, 1.0],
        [0.5, -0.25, 0.5, 1.0],
        [0.5, 0.5, -0.25, 1.0],
        [0.25, 0.5, 0.5, 1.0],
        [-0.25, 0.5, 0.5, 0.0],
        [1.0, 1.0, 1.0, 1.0],
    ];
    let premultiplied =
        patches.map(|[red, green, blue, alpha]| [red * alpha, green * alpha, blue * alpha, alpha]);
    let fixture: Vec<f32> = premultiplied
        .into_iter()
        .flatten()
        .cycle()
        .take(56)
        .collect();
    for (color_space, format, encoding) in [
        (
            SurfaceColorSpace::Srgb,
            TextureFormat::Rgba8UnormSrgb,
            OutputEncoding::SdrSrgbHardware,
        ),
        (
            SurfaceColorSpace::Bt2100Pq,
            TextureFormat::Rgb10a2Unorm,
            OutputEncoding::Pq,
        ),
    ] {
        let case = OffscreenOutputCase {
            color_space,
            format,
            encoding,
            peak_nits: HDR_REFERENCE_WHITE_NITS,
            tolerance: 2.0,
        };
        let actual = gpu.render(OffscreenRenderRequest {
            color_space,
            format,
            peak_nits: HDR_REFERENCE_WHITE_NITS,
            background: BackgroundMode::White,
            source_peak_nits: HDR_REFERENCE_WHITE_NITS,
            canonical_pixels: Some(&fixture),
            ui_pixel: None,
            tiled_resources: None,
            blur_panels: &[],
        });
        let reference = output_reference(case, HDR_REFERENCE_WHITE_NITS);
        for (index, patch) in patches.into_iter().enumerate() {
            let composite = composite_linear(patch.map(f64::from), [1.0; 3]);
            case.assert_pixel(
                "negative image RGB",
                &actual[index],
                reference.transform([composite[0], composite[1], composite[2], 1.0]),
            );
        }
    }
}

fn assert_measured_linear_peak_reaches_presentation(gpu: &OffscreenTestGpu) {
    const MEASURED_PEAK_NITS: f32 = 812.0;
    let image = decode_file(
        &fixture_path("jxl/linear-highlights.jxl"),
        DecodeLimits::from_memory_ceiling_mib(4),
    )
    .unwrap();
    let viewport = (OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT);
    assert_eq!((image.width, image.height), viewport);
    let workers = WorkerContext {
        device: gpu.device.clone(),
        queue: gpu.queue.clone(),
        work_ready: Arc::new(|| {}),
        submission_lock: Arc::new(Mutex::new(())),
    };
    let (state, _) = create_image_state(
        &workers,
        None,
        viewport,
        64 * 1024 * 1024,
        &image,
        ViewTransform::fit(
            PhysicalSize::new(image.width, image.height),
            PhysicalSize::new(viewport.0, viewport.1),
        ),
    )
    .unwrap();
    assert_eq!(
        state.source_peak_nits.to_bits(),
        MEASURED_PEAK_NITS.to_bits(),
        "image state peak {} nits",
        state.source_peak_nits
    );

    let case = OffscreenOutputCase {
        color_space: SurfaceColorSpace::Srgb,
        format: TextureFormat::Rgba8UnormSrgb,
        encoding: OutputEncoding::SdrSrgbHardware,
        peak_nits: HDR_REFERENCE_WHITE_NITS,
        tolerance: 2.0,
    };
    let patches: Vec<[f64; 4]> = image
        .store
        .coarse_pixels()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|pixel| std::array::from_fn(|c| f64::from(pixel[c])))
        .collect();
    let reference = output_reference(case, MEASURED_PEAK_NITS);
    // The 255-nit metadata, 1,000-nit fallback and SDR white each move some
    // patch by more than twice the tolerance, so routing one would fail.
    for wrong_peak in [255.0, 1_000.0, HDR_REFERENCE_WHITE_NITS] {
        let wrong = output_reference(case, wrong_peak);
        assert!(patches.iter().any(|&patch| {
            let (expected, other) = (
                case.codes(reference.transform(patch)),
                case.codes(wrong.transform(patch)),
            );
            (0..3).any(|c| (expected[c] - other[c]).abs() > 2.0 * case.tolerance)
        }));
    }
    let actual = gpu.render(OffscreenRenderRequest {
        color_space: case.color_space,
        format: case.format,
        peak_nits: case.peak_nits,
        background: BackgroundMode::Black,
        source_peak_nits: state.source_peak_nits,
        canonical_pixels: Some(image.store.coarse_pixels()),
        ui_pixel: None,
        tiled_resources: None,
        blur_panels: &[],
    });
    for (pixel, patch) in actual.iter().zip(patches) {
        case.assert_pixel("measured linear peak", pixel, reference.transform(patch));
    }
}

/// Under a panel the image is replaced by its blurred backdrop, whose
/// brightest channel is compressed toward 0.6 of reference white. A fading
/// panel mixes both before tone mapping.
fn assert_frosted_panels_compress_the_backdrop(gpu: &OffscreenTestGpu) {
    const LEVEL: f32 = 4.0;
    const PEAK: f64 = 0.6;
    let compress = |level: f64| level * PEAK / (PEAK + level);
    let panel = |opacity| BlurPanel {
        left: 0.0,
        top: 0.0,
        right: 4.0,
        bottom: 2.0,
        corner_radius: 0.0,
        opacity,
    };
    let case = OffscreenOutputCase {
        color_space: SurfaceColorSpace::Srgb,
        format: TextureFormat::Rgba8UnormSrgb,
        encoding: OutputEncoding::SdrSrgbHardware,
        peak_nits: HDR_REFERENCE_WHITE_NITS,
        tolerance: 2.0,
    };
    let source_peak_nits = LEVEL * HDR_REFERENCE_WHITE_NITS;
    let reference = output_reference(case, source_peak_nits);
    let grey = |level: f64| reference.transform([level, level, level, 1.0]);
    let uniform = |level: f32, alpha: f32| {
        [level, level, level, alpha]
            .repeat(usize::try_from(OFFSCREEN_WIDTH * OFFSCREEN_HEIGHT).unwrap())
    };
    let render = |pixels: &[f32], background, panels: &[BlurPanel]| {
        gpu.render(OffscreenRenderRequest {
            color_space: case.color_space,
            format: case.format,
            peak_nits: case.peak_nits,
            background,
            source_peak_nits,
            canonical_pixels: Some(pixels),
            ui_pixel: None,
            tiled_resources: None,
            blur_panels: panels,
        })
    };

    let image = uniform(LEVEL, 1.0);
    let level = f64::from(LEVEL);
    let frosted = render(&image, BackgroundMode::Black, &[panel(1.0)]);
    case.assert_pixel("under the panel", &frosted[2], grey(compress(level)));
    case.assert_pixel("beside the panel", &frosted[5], grey(level));

    let fading = render(&image, BackgroundMode::Black, &[panel(0.5)]);
    let mixed = 0.5 * level + 0.5 * compress(level);
    case.assert_pixel("under a fading panel", &fading[2], grey(mixed));

    // A blurred checkerboard is its mean grey.
    let transparent = uniform(0.0, 0.0);
    let checker = render(&transparent, BackgroundMode::Checkerboard, &[panel(1.0)]);
    case.assert_pixel("over the checkerboard", &checker[2], grey(compress(0.25)));
}

fn output_reference(case: OffscreenOutputCase, source_peak_nits: f32) -> OutputTransform {
    OutputTransform {
        encoding: case.encoding,
        source_peak: SourceIntensityTarget::new(f64::from(source_peak_nits)).unwrap(),
        output_peak: OutputPeak::new(f64::from(case.peak_nits)).unwrap(),
        presentation_white_nits: f64::from(HDR_REFERENCE_WHITE_NITS),
        exposure_stops: 0.0,
    }
}

fn assert_rgba_close(context: &str, actual: [f64; 4], expected: [f64; 4], tolerance: f64) {
    for (channel, (actual, expected)) in actual.into_iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{context} channel {channel}: expected {expected}, got {actual}",
        );
    }
}

#[expect(clippy::too_many_arguments)] // The offscreen harness keeps every shader binding visible to its callers.
fn render_offscreen_scene(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    color_space: SurfaceColorSpace,
    format: TextureFormat,
    output: OutputLuminance,
    background: BackgroundMode,
    exposure_stops: f32,
    source_peak_nits: f32,
    canonical_pixels: Option<&[f32]>,
    ui_pixel: Option<egui::Color32>,
    tiled_resources: Option<&TileCache>,
    blur_panels: &[BlurPanel],
    image_dimensions: (u32, u32),
    viewport_dimensions: (u32, u32),
    view_transform: Option<ViewTransform>,
) -> Vec<[f32; 4]> {
    let (image_width, image_height) = image_dimensions;
    let (viewport_width, viewport_height) = viewport_dimensions;
    let candidate = SurfaceCandidate {
        color_space,
        format,
    };
    let rendering_options = RenderingOptions {
        exposure_stops,
        background,
    };
    let coarse_texture = canonical_pixels
        .map_or_else(
            || create_coarse_texture(device, queue, &[0.0; 4], 1, 1),
            |pixels| create_coarse_texture(device, queue, pixels, image_width, image_height),
        )
        .unwrap();
    // The production sampler, so offscreen tests check its filtering too.
    let image_sampler = device.create_sampler(&image_sampler_descriptor());
    // A new UI layer is transparent until egui draws into it.
    let mut ui_layer = crate::gpu::egui_layer::EguiLayer::new(device, 1, 1);
    if let Some(color) = ui_pixel {
        let size = [viewport_width, viewport_height];
        ui_layer.render(device, queue, egui_frame(size, color), size);
    }
    let has_image = canonical_pixels.is_some() || tiled_resources.is_some();
    // Without the diagnostics pattern, as the app normally builds the pipeline.
    let diagnostics_pattern = false;
    let mut params = shader_parameters(
        test_surface_selection_with_output(candidate, output),
        rendering_options,
        has_image.then_some(image_dimensions),
        source_peak_nits,
        viewport_dimensions,
        view_transform,
        diagnostics_pattern,
    );
    let fallback_tile_cache;
    let selected_tile_cache = if let Some(tile_cache) = tiled_resources {
        params.tiled_image = true;
        params.tile_columns = tile_cache.tile_columns();
        tile_cache
    } else {
        fallback_tile_cache = TileCache::fallback(device);
        &fallback_tile_cache
    };
    let mut presentation = PresentationResources::new(
        device,
        candidate,
        diagnostics_pattern,
        params,
        &PresentationBindings {
            coarse_texture: &coarse_texture,
            tile_cache: selected_tile_cache,
            resampled_texture: &coarse_texture,
            ui_texture: ui_layer.texture(),
            image_sampler: &image_sampler,
        },
    );
    presentation.set_blur_panels(
        queue,
        BlurPanels {
            panels: blur_panels.to_vec(),
            // A small blur keeps the checked pixels away from the edges of
            // the 7x2 image.
            radius: 0.5,
        },
    );
    read_presentation(device, queue, &presentation, format, viewport_dimensions)
}

/// Draws `presentation` like a frame and reads the first row of its pixels.
fn read_presentation(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    presentation: &PresentationResources,
    format: TextureFormat,
    viewport: (u32, u32),
) -> Vec<[f32; 4]> {
    read_presentation_rows(device, queue, presentation, format, viewport).swap_remove(0)
}

/// Draws `presentation` like a frame and reads all rows of its pixels.
fn read_presentation_rows(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    presentation: &PresentationResources,
    format: TextureFormat,
    (viewport_width, viewport_height): (u32, u32),
) -> Vec<Vec<[f32; 4]>> {
    let pixel_bytes = match format {
        TextureFormat::Rgba8UnormSrgb | TextureFormat::Rgb10a2Unorm => 4,
        _ => unreachable!("offscreen test used unsupported target format"),
    };
    let bytes_per_row =
        (viewport_width * pixel_bytes).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("offscreen color reference target"),
        size: wgpu::Extent3d {
            width: viewport_width,
            height: viewport_height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("offscreen color reference readback"),
        size: u64::from(bytes_per_row * viewport_height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("offscreen color reference pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        pass.set_pipeline(&presentation.pipeline);
        pass.set_bind_group(0, &presentation.bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(viewport_height),
            },
        },
        wgpu::Extent3d {
            width: viewport_width,
            height: viewport_height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);

    let (sender, receiver) = std::sync::mpsc::channel();
    readback.map_async(wgpu::MapMode::Read, .., move |result| {
        sender.send(result).unwrap();
    });
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    receiver.recv().unwrap().unwrap();
    let mapped = readback.get_mapped_range(..).unwrap();
    let rows = mapped
        .chunks(usize::try_from(bytes_per_row).unwrap())
        .map(|row| decode_readback_row(row, format, viewport_width))
        .collect();
    drop(mapped);
    readback.unmap();
    rows
}

/// The pixel of a `width` by `height` picture that is at `(x, y)` after so many
/// clockwise quarter turns.
fn pixel_before_turning(
    quarter_turns: u32,
    (width, height): (u32, u32),
    (x, y): (u32, u32),
) -> (u32, u32) {
    match quarter_turns {
        0 => (x, y),
        1 => (y, height - 1 - x),
        2 => (width - 1 - x, height - 1 - y),
        3 => (width - 1 - y, x),
        _ => unreachable!("a picture has four sides"),
    }
}

const fn turned_sides(quarter_turns: u32, (width, height): (u32, u32)) -> (u32, u32) {
    if quarter_turns.is_multiple_of(2) {
        (width, height)
    } else {
        (height, width)
    }
}

/// The one source of pixels that a test frame shows. The others are black or
/// missing.
#[derive(Clone, Copy, Debug)]
enum SamplingPath {
    Coarse,
    Tiles,
    Resampled,
}

/// Presents images like the application, but without a window.
struct RotationTest {
    workers: WorkerContext,
    work_ready: std::sync::mpsc::Receiver<()>,
    resampling_thread: ResamplingThread,
    ui_layer: EguiLayer,
    image_sampler: wgpu::Sampler,
}

impl RotationTest {
    const TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

    fn new() -> Self {
        let OffscreenTestGpu { device, queue } = OffscreenTestGpu::new();
        let (sender, work_ready) = std::sync::mpsc::channel();
        let workers = WorkerContext {
            device: device.clone(),
            queue,
            work_ready: Arc::new(move || {
                let _ = sender.send(());
            }),
            submission_lock: Arc::new(Mutex::new(())),
        };
        Self {
            resampling_thread: ResamplingThread::spawn(workers.clone()).unwrap(),
            workers,
            work_ready,
            ui_layer: EguiLayer::new(&device, 1, 1),
            image_sampler: device.create_sampler(&image_sampler_descriptor()),
        }
    }

    fn image_state(
        &self,
        image: &DecodedImage,
        path: SamplingPath,
        view: ViewTransform,
        viewport: (u32, u32),
    ) -> ImageState {
        let WorkerContext { device, queue, .. } = &self.workers;
        let (mut state, _) = create_image_state(
            &self.workers,
            Some(&self.resampling_thread),
            viewport,
            128 * BYTES_PER_MIB,
            image,
            view,
        )
        .unwrap();
        let bindings = &mut state.bindings;
        if !matches!(path, SamplingPath::Coarse) {
            bindings.coarse_texture =
                create_coarse_texture(device, queue, &[0.0; 4], 1, 1).unwrap();
        }
        if matches!(path, SamplingPath::Tiles) {
            bindings.tile_cache.request_view(queue, view);
            assert!(bindings.tile_cache.misses() > 0);
            for _ in 0..bindings.tile_cache.misses() {
                self.work_ready.recv_timeout(Self::TIMEOUT).unwrap();
            }
            bindings.tile_cache.process_completions(queue).unwrap();
        } else {
            bindings.tile_cache = TileCache::fallback(device);
        }
        if matches!(path, SamplingPath::Resampled) {
            let timing = ResamplingTiming::Immediate;
            let resampler = &mut bindings.viewport_resampler;
            resampler.request_view(device, viewport, Some(view), 16_384, timing);
            self.work_ready
                .recv_timeout(Self::TIMEOUT)
                .expect("the view should be resampled");
            resampler.process_completions(device);
            assert!(resampler.is_active(), "{:?} stays soft", view.rotation());
        }
        state
    }

    fn present(
        &self,
        state: ImageState,
        viewport: (u32, u32),
        blur_panels: BlurPanels,
    ) -> Vec<Vec<[f32; 4]>> {
        let WorkerContext { device, queue, .. } = &self.workers;
        let candidate = SurfaceCandidate {
            color_space: SurfaceColorSpace::Srgb,
            format: TextureFormat::Rgba8UnormSrgb,
        };
        let context = PresentationContext {
            selection: test_surface_selection(candidate, HDR_REFERENCE_WHITE_NITS),
            rendering_options: RENDERING_OPTIONS,
            viewport_dimensions: viewport,
            diagnostics_pattern: false,
            ui_texture: self.ui_layer.texture(),
            image_sampler: &self.image_sampler,
        };
        let image = ImageResources::Loaded(state);
        let bindings = image
            .bindings()
            .presentation(context.ui_texture, context.image_sampler);
        let params = context.params(&image);
        let mut presentation =
            PresentationResources::new(device, candidate, false, params, &bindings);
        presentation.set_blur_panels(queue, blur_panels);
        read_presentation_rows(device, queue, &presentation, candidate.format, viewport)
    }
}

/// The sRGB color of a pixel, which differs from those around it.
fn asymmetric_color(x: u32, y: u32) -> [u8; 3] {
    [40 + 35 * (x % 7), 30 + 20 * (y % 12), 60 + 60 * (x / 7 % 4)]
        .map(|channel| u8::try_from(channel.min(255)).unwrap())
}

fn asymmetric_raster((width, height): (u32, u32)) -> Arc<DecodedImage> {
    let mut file = format!("P6\n{width} {height}\n255\n").into_bytes();
    for y in 0..height {
        for x in 0..width {
            file.extend(asymmetric_color(x, y));
        }
    }
    decode_memory(&file, DecodeLimits::from_memory_ceiling_mib(64)).unwrap()
}

/// The first column of [`asymmetric_raster`], but as long as needed.
fn asymmetric_column(height: u32) -> Arc<DecodedImage> {
    let repeated: Vec<u8> = (0..12).flat_map(|y| asymmetric_color(0, y)).collect();
    let mut file = format!("P6\n1 {height}\n255\n").into_bytes();
    let header = file.len();
    let height = usize::try_from(height).unwrap();
    file.extend(repeated.repeat(height.div_ceil(12)));
    file.truncate(header + height * 3);
    decode_memory(&file, DecodeLimits::from_memory_ceiling_mib(256)).unwrap()
}

fn asymmetric_svg((width, height): (u32, u32)) -> Arc<DecodedImage> {
    use std::fmt::Write as _;

    let mut file =
        format!(r#"<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">"#);
    for y in 0..height {
        for x in 0..width {
            let [red, green, blue] = asymmetric_color(x, y);
            write!(
                file,
                r#"<rect x="{x}" y="{y}" width="1" height="1" fill="rgb({red},{green},{blue})"/>"#
            )
            .unwrap();
        }
    }
    file.push_str("</svg>");
    decode_memory(file.as_bytes(), DecodeLimits::from_memory_ceiling_mib(64)).unwrap()
}

fn view_after_turns(mut view: ViewTransform, quarter_turns: u32) -> ViewTransform {
    for _ in 0..quarter_turns {
        view.rotate_clockwise();
    }
    assert_eq!(view.rotation().quarter_turns(), quarter_turns);
    view
}

/// At 1:1 every image pixel is one window pixel, so the frame must hold the
/// very pixels of the image, turned.
#[test]
#[ignore = "requires a native GPU adapter for offscreen rotation"]
fn rotated_images_show_every_pixel_in_its_place() {
    // Even sizes put image pixels on window pixels without snapping.
    const SMALL: (u32, u32) = (6, 4);
    // Too large for a full-size coarse preview, so it is shown in tiles.
    const STRIP: (u32, u32) = (4_608, 12);
    // An f32 holds only every second pixel around the middle of its view.
    const LONG_COLUMN: (u32, u32) = (1, (1 << 24) + 1_024);
    let test = RotationTest::new();
    let small = asymmetric_raster(SMALL);
    let svg = asymmetric_svg(SMALL);
    let strip = asymmetric_raster(STRIP);
    let long_column = asymmetric_column(LONG_COLUMN.1);
    // In the middle of the last two views is a border between two tiles.
    for (image, path, middle, viewport) in [
        (&small, SamplingPath::Coarse, (3, 2), (10, 8)),
        (&svg, SamplingPath::Resampled, (3, 2), (10, 8)),
        (&strip, SamplingPath::Tiles, (1_024, 6), (40, 24)),
        (
            &long_column,
            SamplingPath::Tiles,
            (0, (1 << 24) + 512),
            (40, 24),
        ),
    ] {
        let size = (image.width, image.height);
        let mut view = ViewTransform::fit(size.into(), viewport.into());
        view.set_one_to_one();
        pan_to(&mut view, (middle.0.into(), middle.1.into()));
        for quarter_turns in 0..4 {
            let view = view_after_turns(view, quarter_turns);
            let state = test.image_state(image, path, view, viewport);
            let frame = test.present(state, viewport, BlurPanels::default());

            let (width, height) = turned_sides(quarter_turns, size);
            // The same point in the turned image.
            let (middle_x, middle_y) = match quarter_turns {
                0 => middle,
                1 => (size.1 - middle.1, middle.0),
                2 => (size.0 - middle.0, size.1 - middle.1),
                _ => (middle.1, size.0 - middle.0),
            };
            for (window_y, row) in (0_u32..).zip(&frame) {
                for (window_x, pixel) in (0_u32..).zip(row) {
                    let x = (middle_x + window_x).checked_sub(viewport.0 / 2);
                    let y = (middle_y + window_y).checked_sub(viewport.1 / 2);
                    let expected = x.zip(y).filter(|&(x, y)| x < width && y < height).map_or(
                        [0; 3],
                        |position| {
                            let (x, y) = pixel_before_turning(quarter_turns, size, position);
                            asymmetric_color(x, y)
                        },
                    );
                    for (channel, code) in pixel.iter().zip(expected) {
                        let actual = srgb_oetf(f64::from(*channel)) * 255.0;
                        assert!(
                            (actual - f64::from(code)).abs() <= 2.0,
                            "{path:?}, {quarter_turns} turns, window pixel ({window_x}, \
                             {window_y}): expected {expected:?}, got {actual} in {pixel:?}"
                        );
                    }
                }
            }
        }
    }
}

/// At other scales pixels are filtered. The frame must be the upright one of a
/// window with swapped sides, turned.
#[test]
#[ignore = "requires a native GPU adapter for offscreen rotation"]
fn rotated_images_are_filtered_like_upright_ones() {
    const VIEWPORT: (u32, u32) = (70, 33);
    let test = RotationTest::new();
    let raster = asymmetric_raster((24, 10));
    let svg = asymmetric_svg((24, 10));
    let strip = asymmetric_raster((4_608, 12));
    for (image, path, frosted) in [
        (&raster, SamplingPath::Coarse, false),
        (&raster, SamplingPath::Coarse, true),
        (&raster, SamplingPath::Resampled, false),
        (&svg, SamplingPath::Resampled, false),
        (&strip, SamplingPath::Tiles, false),
    ] {
        let panels = if frosted {
            // Larger than the window, so its edges are not in the frame.
            let panel = BlurPanel {
                left: -10.0,
                top: -10.0,
                right: 1_000.0,
                bottom: 1_000.0,
                corner_radius: 0.0,
                opacity: 1.0,
            };
            BlurPanels {
                panels: vec![panel],
                radius: 3.0,
            }
        } else {
            BlurPanels::default()
        };
        for quarter_turns in 0..4 {
            let sides = turned_sides(quarter_turns, VIEWPORT);
            let view = |viewport: (u32, u32)| {
                let mut view =
                    ViewTransform::fit((image.width, image.height).into(), viewport.into());
                if matches!(path, SamplingPath::Tiles) {
                    // Shows a border between two tiles.
                    let middle = (f64::from(viewport.0) / 2.0, f64::from(viewport.1) / 2.0);
                    view.zoom_at(middle.into(), 0.75 / view.scale());
                    view.pan_by(1_280.0 * 0.75, 0.0);
                }
                view
            };
            let upright = test.present(
                test.image_state(image, path, view(sides), sides),
                sides,
                panels.clone(),
            );
            let turned = view_after_turns(view(VIEWPORT), quarter_turns);
            let turned = test.present(
                test.image_state(image, path, turned, VIEWPORT),
                VIEWPORT,
                panels.clone(),
            );
            let colors: std::collections::HashSet<_> = upright
                .iter()
                .flatten()
                .map(|pixel| pixel.map(f32::to_bits))
                .collect();
            assert!(colors.len() > 20, "{path:?} shows {} colors", colors.len());
            for (y, row) in (0_u32..).zip(&turned) {
                for (x, pixel) in (0_u32..).zip(row) {
                    let source = pixel_before_turning(quarter_turns, sides, (x, y));
                    let [source_x, source_y] =
                        [source.0, source.1].map(|index| usize::try_from(index).unwrap());
                    let expected = upright[source_y][source_x];
                    assert_rgba_close(
                        &format!("{path:?}, {quarter_turns} turns, window pixel ({x}, {y}),"),
                        pixel.map(|channel| srgb_oetf(f64::from(channel)) * 255.0),
                        expected.map(|channel| srgb_oetf(f64::from(channel)) * 255.0),
                        2.0,
                    );
                }
            }
        }
    }
}

/// Shows parts of images that are too long to be held in memory. The real
/// shader reads a tile table of the full length, but only three tiles exist.
struct LongImageTest {
    gpu: OffscreenTestGpu,
    presentation: PresentationResources,
    tile_table: wgpu::Buffer,
    tiles: wgpu::Texture,
    first_tile: u32,
}

impl LongImageTest {
    const TILES: u32 = 3;
    const FORMAT: TextureFormat = TextureFormat::Rgba8UnormSrgb;

    /// `coarse` is the color of the whole preview, and `tile_count` the number
    /// of tiles in the longest image.
    fn new(coarse: [f32; 4], tile_count: u32) -> Self {
        let gpu = OffscreenTestGpu::new();
        let OffscreenTestGpu { device, queue } = &gpu;
        let coarse_texture = create_coarse_texture(device, queue, &coarse, 1, 1).unwrap();
        let ui_layer = EguiLayer::new(device, 1, 1);
        let image_sampler = device.create_sampler(&image_sampler_descriptor());
        let candidate = SurfaceCandidate {
            color_space: SurfaceColorSpace::Srgb,
            format: Self::FORMAT,
        };
        let mut presentation = PresentationResources::new(
            device,
            candidate,
            false,
            Self::params(None, (1, 1), None),
            &PresentationBindings {
                coarse_texture: &coarse_texture,
                tile_cache: &TileCache::fallback(device),
                resampled_texture: &coarse_texture,
                ui_texture: ui_layer.texture(),
                image_sampler: &image_sampler,
            },
        );
        let missing = vec![u32::MAX; usize::try_from(tile_count).unwrap()];
        let tile_table = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tile table of a long image"),
            contents: bytemuck::cast_slice(&missing),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let extent = tile_texture_extent();
        let tiles = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("tiles of a long image"),
            size: wgpu::Extent3d {
                width: extent,
                height: extent,
                depth_or_array_layers: Self::TILES,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let blur_panels = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("no blur panels"),
            size: u64::try_from((4 + 8 * MAX_BLUR_PANELS) * 4).unwrap(),
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });
        let view =
            |texture: &wgpu::Texture| texture.create_view(&wgpu::TextureViewDescriptor::default());
        let coarse_view = view(&coarse_texture);
        let entries = [
            presentation.params_buffer.as_entire_binding(),
            wgpu::BindingResource::TextureView(&coarse_view),
            wgpu::BindingResource::Sampler(&image_sampler),
            wgpu::BindingResource::TextureView(&view(ui_layer.texture())),
            wgpu::BindingResource::TextureView(&view(&tiles)),
            tile_table.as_entire_binding(),
            wgpu::BindingResource::TextureView(&coarse_view),
            blur_panels.as_entire_binding(),
        ];
        let entries: Vec<_> = (0..)
            .zip(entries)
            .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
            .collect();
        presentation.bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("presentation of a long image"),
            layout: &presentation.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        Self {
            gpu,
            presentation,
            tile_table,
            tiles,
            first_tile: 0,
        }
    }

    fn params(
        image: Option<(u32, u32)>,
        viewport: (u32, u32),
        view: Option<ViewTransform>,
    ) -> PresentationParams {
        let candidate = SurfaceCandidate {
            color_space: SurfaceColorSpace::Srgb,
            format: Self::FORMAT,
        };
        shader_parameters(
            test_surface_selection(candidate, HDR_REFERENCE_WHITE_NITS),
            RENDERING_OPTIONS,
            image,
            HDR_REFERENCE_WHITE_NITS,
            viewport,
            view,
            false,
        )
    }

    /// The sRGB gray of a pixel. It differs from that of the pixels around it
    /// and of those a power of two away, and repeats every 12 pixels.
    fn code(x: u32, y: u32) -> u8 {
        u8::try_from(15 + 20 * ((x % 12 + y % 12 * 5) % 12)).unwrap()
    }

    /// Replaces the resident tiles by those of `image` from `first_tile` on,
    /// counted along its long side.
    fn load_tiles(&mut self, image: (u32, u32), first_tile: u32) {
        let queue = &self.gpu.queue;
        let set_slots = |first: u32, slots: [u32; Self::TILES as usize]| {
            let offset = u64::from(first) * 4;
            queue.write_buffer(&self.tile_table, offset, bytemuck::cast_slice(&slots));
        };
        set_slots(self.first_tile, [u32::MAX; Self::TILES as usize]);
        set_slots(first_tile, [0, 1, 2]);
        self.first_tile = first_tile;

        let grays: Vec<_> = (0..=u8::MAX)
            .map(|code| half::f16::from_f64(srgb_eotf(f64::from(code) / 255.0)).to_le_bytes())
            .collect();
        let opaque = half::f16::ONE.to_le_bytes();
        let extent = tile_texture_extent();
        for layer in 0..Self::TILES {
            let origin = (first_tile + layer) * TILE_SIZE;
            let origin = if image.0 > image.1 {
                (origin, 0)
            } else {
                (0, origin)
            };
            let source = |origin: u32, position: u32, side: u32| {
                (origin + position)
                    .saturating_sub(TILE_GUTTER)
                    .min(side - 1)
            };
            let mut pixels = Vec::new();
            for y in 0..extent {
                let y = source(origin.1, y, image.1);
                for x in 0..extent {
                    let gray = grays[usize::from(Self::code(source(origin.0, x, image.0), y))];
                    for channel in [gray, gray, gray, opaque] {
                        pixels.extend(channel);
                    }
                }
            }
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.tiles,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: layer,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                &pixels,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(extent * 8),
                    rows_per_image: Some(extent),
                },
                wgpu::Extent3d {
                    width: extent,
                    height: extent,
                    depth_or_array_layers: 1,
                },
            );
        }
    }

    /// The red channel of every window pixel, as an sRGB code.
    fn present(
        &self,
        image: (u32, u32),
        viewport: (u32, u32),
        view: ViewTransform,
        tiled: bool,
    ) -> Vec<Vec<f64>> {
        let OffscreenTestGpu { device, queue } = &self.gpu;
        let mut params = Self::params(Some(image), viewport, Some(view));
        params.tiled_image = tiled;
        params.tile_columns = image.0.div_ceil(TILE_SIZE);
        queue.write_buffer(
            &self.presentation.params_buffer,
            0,
            params.to_ne_bytes().as_flattened(),
        );
        read_presentation_rows(device, queue, &self.presentation, Self::FORMAT, viewport)
            .into_iter()
            .map(|row| {
                row.into_iter()
                    .map(|pixel| srgb_oetf(f64::from(pixel[0])) * 255.0)
                    .collect()
            })
            .collect()
    }
}

/// Pans until the image point is in the middle of the window, or as near as the
/// image's edges allow.
fn pan_to(view: &mut ViewTransform, point: (f64, f64)) {
    let center = view.center();
    let scale = view.scale();
    let (x, y) = ((center.x - point.0) * scale, (center.y - point.1) * scale);
    let (x, y) = match view.rotation().quarter_turns() {
        0 => (x, y),
        1 => (-y, x),
        2 => (-x, -y),
        _ => (y, -x),
    };
    view.pan_by(x, y);
}

/// A long image that lies or stands.
fn long_image(long: u32, short: u32, stands: bool) -> (u32, u32) {
    if stands { (short, long) } else { (long, short) }
}

/// An f32 holds only every second pixel above 2^24, and no pixel center above
/// 2^23.
#[test]
#[ignore = "requires a native GPU adapter for offscreen 1:1 sampling execution"]
fn one_to_one_is_exact_in_images_longer_than_f32_can_count() {
    const LONGEST: u32 = 3_000_000_001;
    let mut test = LongImageTest::new([0.0; 4], LONGEST.div_ceil(TILE_SIZE));
    for long in [(1 << 24) + 1_000, i32::MAX.unsigned_abs(), LONGEST] {
        for stands in [false, true] {
            let image = long_image(long, 12, stands);
            let last_tile = (long - 1) / TILE_SIZE;
            test.load_tiles(image, last_tile - 2);
            let border = (last_tile - 1) * TILE_SIZE;
            for (middle, viewport, quarter_turns) in [border, long]
                .into_iter()
                .flat_map(|middle| [(40, 24), (39, 23)].map(|viewport| (middle, viewport)))
                .flat_map(|(middle, viewport)| {
                    (0..4).map(move |quarter_turns| (middle, viewport, quarter_turns))
                })
            {
                let view = ViewTransform::fit(image.into(), viewport.into());
                let mut view = view_after_turns(view, quarter_turns);
                view.set_one_to_one();
                let point = long_image(middle, 6, stands);
                pan_to(&mut view, (point.0.into(), point.1.into()));

                // The image pixel in the corner of the window that shows the
                // smallest coordinates.
                let sides = turned_sides(quarter_turns, viewport);
                let center = view.center();
                let corner = [(center.x, sides.0), (center.y, sides.1)].map(|(center, side)| {
                    let first = center - f64::from(side) / 2.0;
                    assert_eq!(first.fract(), 0.0);
                    #[expect(clippy::cast_possible_truncation)] // A whole number.
                    let first = first as i64;
                    first
                });
                let (first, side) = if stands {
                    (corner[1], sides.1)
                } else {
                    (corner[0], sides.0)
                };
                let end = first + i64::from(side);
                if middle == long {
                    assert_eq!(end, i64::from(long));
                } else {
                    assert!(first < i64::from(border) && i64::from(border) < end);
                }

                let frame = test.present(image, viewport, view, true);
                for (window_y, row) in (0_u32..).zip(&frame) {
                    for (window_x, &actual) in (0_u32..).zip(row) {
                        let (x, y) =
                            pixel_before_turning(quarter_turns, sides, (window_x, window_y));
                        let x = u32::try_from(corner[0] + i64::from(x)).ok();
                        let y = u32::try_from(corner[1] + i64::from(y)).ok();
                        let expected = x
                            .zip(y)
                            .filter(|&(x, y)| x < image.0 && y < image.1)
                            .map_or(0, |(x, y)| LongImageTest::code(x, y));
                        assert!(
                            (actual - f64::from(expected)).abs() <= 2.0,
                            "{image:?} around {middle} in {viewport:?}, {quarter_turns} turns, \
                             window pixel ({window_x}, {window_y}) shows ({x:?}, {y:?}): \
                             expected {expected}, got {actual}"
                        );
                    }
                }
            }
        }
    }
}

/// Everything about a position except its whole pixel is the same in a short
/// image, whose positions an f32 holds with room to spare.
#[test]
#[ignore = "requires a native GPU adapter for offscreen magnification execution"]
fn long_images_are_magnified_like_short_ones() {
    // The colors repeat every 12 pixels and the tiles every 512.
    const REPEAT: u32 = 3 * TILE_SIZE;
    const SHORT_LENGTH: u32 = REPEAT + 1_000;
    const LONG_LENGTH: u32 = SHORT_LENGTH + 20_000 * REPEAT;
    let mut test = LongImageTest::new([0.0; 4], LONG_LENGTH.div_ceil(TILE_SIZE));
    // Where the middle of the window is, from the border between two tiles.
    // The second of each pair is so close to the first that it looks the same,
    // but other pixels count as the one shown: the f32 position inside them is
    // rounded to 1.0, for the view's center or for the window pixels a quarter
    // of a pixel before it, which exist at 2x.
    let pairs = [
        [0.0, -(2.0_f64.powi(-27))],
        [0.25, 0.25 - 2.0_f64.powi(-26)],
        [-0.625, -0.625],
    ];
    for stands in [false, true] {
        let [short, long] = [SHORT_LENGTH, LONG_LENGTH].map(|length| {
            let image = long_image(length, 12, stands);
            let last_tile = (length - 1) / TILE_SIZE;
            test.load_tiles(image, last_tile - 2);
            let border = f64::from((last_tile - 1) * TILE_SIZE);
            let mut frames = Vec::new();
            for scale in [1.5, 2.0, 3.0] {
                for viewport in [(40, 24), (39, 23)] {
                    for quarter_turns in 0..4 {
                        for middle in pairs.into_iter().flatten() {
                            let view = ViewTransform::fit(image.into(), viewport.into());
                            let mut view = view_after_turns(view, quarter_turns);
                            view.set_one_to_one();
                            view.zoom_at(PhysicalPosition::new(0.0, 0.0), scale);
                            assert_eq!(view.scale(), scale);
                            let point = border + middle;
                            let point = if stands { (6.0, point) } else { (point, 6.0) };
                            pan_to(&mut view, point);
                            let context =
                                format!("{scale}x, {viewport:?}, {quarter_turns} turns, {middle}");
                            frames.push((context, test.present(image, viewport, view, true)));
                        }
                    }
                }
            }
            frames
        });
        let assert_same = |context: &str, actual: &[Vec<f64>], expected: &[Vec<f64>]| {
            for (y, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                for (x, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                    assert!(
                        (actual - expected).abs() <= 2.0,
                        "stands: {stands}, {context}, window pixel ({x}, {y}): expected \
                         {expected}, got {actual}"
                    );
                }
            }
        };
        for ((context, long), (_, short)) in long.iter().zip(&short) {
            assert_same(context, long, short);
        }
        for pair in short
            .as_chunks::<2>()
            .0
            .iter()
            .chain(long.as_chunks::<2>().0)
        {
            let [(_, first), (context, second)] = pair;
            assert_same(context, second, first);
        }
    }
}

/// In these windows, an f32 distance to a pixel that is exactly on the edge is
/// rounded into the image.
#[test]
#[ignore = "requires a native GPU adapter for offscreen image-edge execution"]
fn a_rounded_distance_never_adds_a_row_or_a_column() {
    // The whole preview is white, so a window pixel tells whether it is inside.
    let test = LongImageTest::new([1.0; 4], 1);
    // The window that the image is fitted into, the zoom, the final window, and
    // where the image starts and ends in it, all along the image's x axis. The
    // pixels at the start and at the end are both centered on an edge.
    for (image, fitted, zoom, window, covered) in [
        ((1_000, 1_000), (1_201, 808), 1.0, (1_201, 808), 196..1_004),
        ((33_554_433, 1), (512, 41), 1.25, (801, 41), 80..720),
    ] {
        for stands in [false, true] {
            let turned = |(x, y): (u32, u32)| if stands { (y, x) } else { (x, y) };
            let image = turned(image);
            for quarter_turns in 0..4 {
                let [fitted, viewport] =
                    [fitted, window].map(|window| turned_sides(quarter_turns, turned(window)));
                let view = ViewTransform::fit(image.into(), fitted.into());
                let mut view = view_after_turns(view, quarter_turns);
                if zoom > 1.0 {
                    let middle = (f64::from(fitted.0) / 2.0, f64::from(fitted.1) / 2.0);
                    view.zoom_at(middle.into(), zoom);
                }
                view.set_viewport(viewport.into());

                let sides = turned_sides(quarter_turns, viewport);
                let frame = test.present(image, viewport, view, false);
                for (window_y, row) in (0_u32..).zip(&frame) {
                    for (window_x, &actual) in (0_u32..).zip(row) {
                        let (x, y) = turned(pixel_before_turning(
                            quarter_turns,
                            sides,
                            (window_x, window_y),
                        ));
                        // The other side fills the window or shows in one row.
                        let inside = covered.contains(&x) && (image.0 == image.1 || y == 20);
                        let expected = if inside { 255.0 } else { 0.0 };
                        assert!(
                            (actual - expected).abs() <= 1.0,
                            "{image:?} in {viewport:?}, {quarter_turns} turns, window pixel \
                             ({window_x}, {window_y}): expected {expected}, got {actual}"
                        );
                    }
                }
            }
        }
    }
}

/// An f32 distance to a window pixel right inside the image is rounded past its
/// edge. The pixel shows the edge like the one beside it.
#[test]
#[ignore = "requires a native GPU adapter for offscreen image-edge execution"]
fn rounding_at_the_edges_keeps_the_edge_pixels() {
    let mut test = LongImageTest::new([0.0; 4], LongImageTest::TILES);
    // Along the image's x axis: the window that the image is fitted into, the
    // steps of the keyboard zoom, the final window, the window pixel at the edge
    // and the one beside it. The first ones are exactly on the edge, and rounded
    // out of the image whether a GPU divides or multiplies by the reciprocal.
    // The last one is 0.00002 window pixels inside, and pixel 512 of its image
    // would be in a tile that does not exist.
    for (image, fitted, steps, window, edge, beside) in [
        ((25, 10), (106, 42), 0, (106, 42), 0, 1),
        ((30, 10), (64, 21), 0, (64, 21), 0, 1),
        ((60, 12), (126, 25), 0, (126, 25), 0, 1),
        ((512, 509), (240, 227), 8, (1_362, 40), 1_361, 1_360),
    ] {
        for stands in [false, true] {
            let turned = |(x, y): (u32, u32)| if stands { (y, x) } else { (x, y) };
            let image = turned(image);
            test.load_tiles(image, 0);
            let missing = [u32::MAX; 2].map(u32::to_ne_bytes);
            let queue = &test.gpu.queue;
            queue.write_buffer(&test.tile_table, 4, missing.as_flattened());
            for quarter_turns in 0..4 {
                let [fitted, viewport] =
                    [fitted, window].map(|window| turned_sides(quarter_turns, turned(window)));
                let view = ViewTransform::fit(image.into(), fitted.into());
                let mut view = view_after_turns(view, quarter_turns);
                for _ in 0..steps {
                    let middle = (f64::from(fitted.0) / 2.0, f64::from(fitted.1) / 2.0);
                    view.zoom_at(middle.into(), 1.25);
                }
                view.set_viewport(viewport.into());

                let sides = turned_sides(quarter_turns, viewport);
                let frame = test.present(image, viewport, view, true);
                let mut shown = vec![[0.0; 2]; usize::try_from(window.1).unwrap()];
                for (window_y, row) in (0_u32..).zip(&frame) {
                    for (window_x, &actual) in (0_u32..).zip(row) {
                        let position = (window_x, window_y);
                        let (x, y) = turned(pixel_before_turning(quarter_turns, sides, position));
                        let y = usize::try_from(y).unwrap();
                        if x == edge {
                            shown[y][0] = actual;
                        } else if x == beside {
                            shown[y][1] = actual;
                        }
                    }
                }
                for (y, [edge, beside]) in shown.into_iter().enumerate() {
                    assert!(
                        beside > 10.0 && (edge - beside).abs() <= 2.0,
                        "{image:?}, {quarter_turns} turns, row {y}: expected {beside}, got {edge}"
                    );
                }
            }
        }
    }
}

/// Far outside the image, positions exceed what integers hold.
#[test]
#[ignore = "requires a native GPU adapter for offscreen image-edge execution"]
fn a_far_larger_window_shows_a_long_image_only_once() {
    // The whole preview is white, so a window pixel tells whether it is inside.
    let test = LongImageTest::new([1.0; 4], 1);
    let limit = f64::from(i32::MAX);
    for (long, stands, quarter_turns) in [i32::MAX.unsigned_abs(), 3_000_000_001, u32::MAX]
        .into_iter()
        .flat_map(|long| [false, true].map(|stands| (long, stands)))
        .flat_map(|(long, stands)| (0..4).map(move |turns| (long, stands, turns)))
    {
        let image = long_image(long, 1, stands);
        // The sizes of the window, given along the image's sides.
        let window =
            |long: u32, short: u32| turned_sides(quarter_turns, long_image(long, short, stands));
        let zoomed_view = |viewport: (u32, u32), zoom: f64| {
            let view = ViewTransform::fit(image.into(), viewport.into());
            let mut view = view_after_turns(view, quarter_turns);
            let middle = (f64::from(viewport.0) / 2.0, f64::from(viewport.1) / 2.0);
            view.zoom_at(middle.into(), zoom);
            view
        };

        // The window was enlarged, so the background is beside the long side.
        let enlarged = window(640, 41);
        let mut beside = zoomed_view(window(100, 41), 1.5);
        beside.set_viewport(enlarged.into());

        // The end of the image, with most of the window above and below it.
        let tall = window(64, 1_601);
        let mut end = zoomed_view(tall, 8.0);
        let last = (f64::from(image.0), f64::from(image.1));
        pan_to(&mut end, last);
        let center = if stands {
            end.center().y
        } else {
            end.center().x
        };
        assert_eq!(center.floor() > limit, long > 3_000_000_000);

        for (name, viewport, view) in [("beside", enlarged, beside), ("end", tall, end)] {
            let sides = turned_sides(quarter_turns, viewport);
            let center = view.center();
            let scale = view.scale();
            let frame = test.present(image, viewport, view, false);
            let (mut inside_count, mut farthest) = (0, [0.0_f64; 2]);
            for (window_y, row) in (0_u32..).zip(&frame) {
                for (window_x, &actual) in (0_u32..).zip(row) {
                    let (x, y) = pixel_before_turning(quarter_turns, sides, (window_x, window_y));
                    let position = [(center.x, x, sides.0), (center.y, y, sides.1)].map(
                        |(center, pixel, side)| {
                            let distance = (f64::from(pixel) + 0.5 - f64::from(side) / 2.0) / scale;
                            farthest = [farthest[0].min(distance), farthest[1].max(distance)];
                            center + distance
                        },
                    );
                    let inside = position[0] >= 0.0
                        && position[1] >= 0.0
                        && position[0] < f64::from(image.0)
                        && position[1] < f64::from(image.1);
                    inside_count += u32::from(inside);
                    let expected = if inside { 255.0 } else { 0.0 };
                    assert!(
                        (actual - expected).abs() <= 1.0,
                        "{name}, {image:?}, {quarter_turns} turns, window pixel ({window_x}, \
                         {window_y}) at {position:?}: expected {expected}, got {actual}"
                    );
                }
            }
            assert!(inside_count >= 60, "{name}: {inside_count}");
            assert!(farthest[0] < -limit && farthest[1] > limit, "{farthest:?}");
        }
    }
}

/// The sidebar, the toolbar, the toast, the context menu and its submenu.
#[test]
#[ignore = "requires a native GPU adapter for offscreen panels"]
fn five_panels_are_blurred_at_once_and_overlaps_count_once() {
    const VIEWPORT: (u32, u32) = (140, 32);
    const PANEL_WIDTH: usize = 20;
    // Black and white columns, two pixels wide.
    let mut file = format!("P6\n{} {}\n255\n", VIEWPORT.0, VIEWPORT.1).into_bytes();
    for _ in 0..VIEWPORT.1 {
        for x in 0..VIEWPORT.0 {
            file.extend([if x % 4 < 2 { 0 } else { 255 }; 3]);
        }
    }
    let image = decode_memory(&file, DecodeLimits::from_memory_ceiling_mib(64)).unwrap();
    let test = RotationTest::new();
    let view = ViewTransform::fit(VIEWPORT.into(), VIEWPORT.into());
    let render = |panels: Vec<BlurPanel>| {
        let state = test.image_state(&image, SamplingPath::Coarse, view, VIEWPORT);
        let panels = BlurPanels {
            panels,
            radius: 8.0,
        };
        test.present(state, VIEWPORT, panels).swap_remove(16)
    };
    #[expect(clippy::cast_precision_loss)] // A few pixels.
    let panel = |slot: usize, opacity| BlurPanel {
        left: (slot * PANEL_WIDTH) as f32,
        top: 0.0,
        right: ((slot + 1) * PANEL_WIDTH) as f32,
        bottom: 32.0,
        corner_radius: 0.0,
        opacity,
    };
    // How much neighboring pixels differ in a slot, away from its edges.
    let contrast = |row: &[[f32; 4]], slot: usize| {
        let inner = &row[slot * PANEL_WIDTH + 4..(slot + 1) * PANEL_WIDTH - 4];
        let values = inner.iter().map(|pixel| pixel[0]);
        values.clone().fold(0.0, f32::max) - values.fold(1.0, f32::min)
    };

    // A sixth panel is one too many. The last slot has none.
    let row = render((0..6).map(|slot| panel(slot, 1.0)).collect());
    for slot in 0..7 {
        let contrast = contrast(&row, slot);
        if slot < 5 {
            assert!(contrast < 0.05, "panel {slot} is sharp: {contrast}");
        } else {
            assert!(contrast > 0.95, "slot {slot} is blurred: {contrast}");
        }
    }

    // Two half faded panels in the same place frost it like one of them.
    let one = render(vec![panel(2, 0.5)]);
    let mut stacked = vec![panel(0, 0.0); 3];
    stacked.extend([panel(2, 0.5); 2]);
    let both = render(stacked);
    assert!((0.2..0.8).contains(&contrast(&one, 2)));
    assert_eq!(both, one);
}

#[test]
#[ignore = "requires a native GPU adapter for viewport uploads"]
fn rotated_views_become_sharp_and_half_a_turn_stays_sharp() {
    let viewport = VIEWPORT_THAT_GROWS_WHEN_TURNED;
    let test = RotationTest::new();
    let raster = asymmetric_raster((24, 10));
    let svg = asymmetric_svg((24, 10));
    for image in [&raster, &svg] {
        for quarter_turns in 0..4 {
            let view = ViewTransform::fit((24, 10).into(), viewport.into());
            let mut view = view_after_turns(view, quarter_turns);
            let mut state = test.image_state(image, SamplingPath::Resampled, view, viewport);

            view.rotate_clockwise();
            view.rotate_clockwise();
            let resampler = &mut state.bindings.viewport_resampler;
            let timing = ResamplingTiming::Debounced;
            let device = &test.workers.device;
            assert!(!resampler.request_view(device, viewport, Some(view), 16_384, timing));
            assert!(resampler.is_active());
        }
    }
}

#[test]
#[ignore = "requires a native GPU adapter for presenting without an image"]
fn a_cleared_image_leaves_the_empty_state_and_another_can_be_installed() {
    const SIZE: (u32, u32) = (4, 4);
    let OffscreenTestGpu { device, queue } = OffscreenTestGpu::new();
    let workers = WorkerContext {
        device: device.clone(),
        queue: queue.clone(),
        work_ready: Arc::new(|| {}),
        submission_lock: Arc::new(Mutex::new(())),
    };
    let candidate = SurfaceCandidate {
        color_space: SurfaceColorSpace::Srgb,
        format: TextureFormat::Rgba8UnormSrgb,
    };
    let ui_layer = crate::gpu::egui_layer::EguiLayer::new(&device, 1, 1);
    let context = PresentationContext {
        selection: test_surface_selection(candidate, HDR_REFERENCE_WHITE_NITS),
        rendering_options: RenderingOptions {
            exposure_stops: 0.0,
            background: BackgroundMode::Black,
        },
        viewport_dimensions: SIZE,
        diagnostics_pattern: false,
        ui_texture: ui_layer.texture(),
        image_sampler: &device.create_sampler(&image_sampler_descriptor()),
    };
    let install = |rgb: [u8; 3]| {
        let mut file = b"P6\n4 4\n255\n".to_vec();
        file.extend(rgb.repeat(16));
        let limits = xl_view::decode::DecodeLimits::from_memory_ceiling_mib(4);
        let image = xl_view::decode::decode_memory(&file, limits).unwrap();
        let size = PhysicalSize::new(SIZE.0, SIZE.1);
        let view = ViewTransform::fit(size, size);
        let budget = 64 * BYTES_PER_MIB;
        let (state, _) = create_image_state(&workers, None, SIZE, budget, &image, view).unwrap();
        ImageResources::Loaded(state)
    };

    let mut image = install([255, 255, 255]);
    let mut presentation = PresentationResources::new(
        &device,
        candidate,
        false,
        context.params(&image),
        &image
            .bindings()
            .presentation(context.ui_texture, context.image_sampler),
    );
    let assert_shown = |presentation: &PresentationResources, what, expected: [f64; 3]| {
        let row = read_presentation(&device, &queue, presentation, candidate.format, SIZE);
        let [red, green, blue] = expected;
        for pixel in row {
            let pixel = pixel.map(f64::from);
            assert_rgba_close(what, pixel, [red, green, blue, 1.0], 0.005);
        }
    };
    assert_shown(&presentation, "the first image", [1.0; 3]);

    let shown = image.loaded_mut().unwrap();
    shown.view_transform.rotate_clockwise();
    assert_eq!(context.params(&image).quarter_turns, 1);

    context.clear_image(&workers, &mut presentation, &mut image);
    assert!(image.loaded().is_none());
    assert_eq!(context.params(&image).quarter_turns, 0);
    // EMPTY_STATE_GREY in presentation.wgsl.
    assert_shown(&presentation, "the empty state", [0.012; 3]);

    image = install([0, 0, 255]);
    let bindings = image
        .bindings()
        .presentation(context.ui_texture, context.image_sampler);
    presentation.rebuild_bind_group(&device, &bindings);
    context.write_params(&queue, &presentation, &image);
    assert_shown(&presentation, "the next image", [0.0, 0.0, 1.0]);
}

/// One egui pass that fills the whole viewport with `color`.
#[expect(clippy::cast_precision_loss)] // A test viewport of a few pixels.
fn egui_frame(size: [u32; 2], color: egui::Color32) -> UiFrame {
    let ctx = egui::Context::default();
    let screen =
        egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(size[0] as f32, size[1] as f32));
    let input = egui::RawInput {
        screen_rect: Some(screen),
        ..egui::RawInput::default()
    };
    let output = ctx.run_ui(input, |ui| {
        // Larger than the screen, so its antialiased edges lie outside.
        ui.painter().rect_filled(screen.expand(4.0), 0.0, color);
    });
    UiFrame {
        primitives: ctx.tessellate(output.shapes, output.pixels_per_point),
        textures_delta: output.textures_delta,
        pixels_per_point: output.pixels_per_point,
    }
}

#[expect(clippy::cast_possible_truncation, clippy::cast_precision_loss)] // Packed values are at most ten bits. Decoded sRGB fits f32.
fn decode_readback_row(bytes: &[u8], format: TextureFormat, width: u32) -> Vec<[f32; 4]> {
    let width = width as usize;
    match format {
        TextureFormat::Rgba8UnormSrgb => bytes[..width * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pixel| {
                let encoded =
                    [pixel[0], pixel[1], pixel[2]].map(|channel| f64::from(channel) / 255.0);
                [
                    srgb_eotf(encoded[0]) as f32,
                    srgb_eotf(encoded[1]) as f32,
                    srgb_eotf(encoded[2]) as f32,
                    f32::from(pixel[3]) / 255.0,
                ]
            })
            .collect(),
        TextureFormat::Rgb10a2Unorm => bytes[..width * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pixel| {
                let packed = u32::from_le_bytes(*pixel);
                [
                    (packed & 0x3ff) as f32 / 1_023.0,
                    ((packed >> 10) & 0x3ff) as f32 / 1_023.0,
                    ((packed >> 20) & 0x3ff) as f32 / 1_023.0,
                    ((packed >> 30) & 0x3) as f32 / 3.0,
                ]
            })
            .collect(),
        _ => unreachable!("offscreen test used unsupported readback format"),
    }
}

#[test]
fn gpu_failures_have_actionable_messages() {
    let device_lost = GpuFailure::DeviceLost {
        reason: wgpu::DeviceLostReason::Unknown,
        message: "driver reset".to_owned(),
    };
    assert_eq!(
        device_lost.to_string(),
        "the GPU device was lost (Unknown): driver reset. Restart Candela"
    );
    assert_eq!(device_lost.category(), "gpu_device_lost");
    let out_of_memory = GpuFailure::OutOfMemory;
    assert!(out_of_memory.to_string().contains("smaller image"));
    assert_eq!(out_of_memory.category(), "gpu_out_of_memory");
    assert_eq!(
        GpuFailure::Validation("bad binding".to_owned()).to_string(),
        "the GPU rejected a rendering operation: bad binding"
    );
    assert_eq!(
        GpuFailure::Internal("queue failure".to_owned()).to_string(),
        "an internal GPU error occurred: queue failure"
    );
}

#[test]
fn gain_map_images_use_their_sdr_base_until_the_surface_is_hdr() {
    assert_eq!(gain_map_rendition(OutputMode::Auto, false), Rendition::Sdr);
    assert_eq!(gain_map_rendition(OutputMode::Auto, true), Rendition::Hdr);
    assert_eq!(gain_map_rendition(OutputMode::Sdr, false), Rendition::Sdr);
    // Forced PQ may start on an SDR surface until Wayland identifies the
    // window's output, but it never stays there.
    assert_eq!(gain_map_rendition(OutputMode::Pq, false), Rendition::Hdr);
    assert_eq!(gain_map_rendition(OutputMode::Pq, true), Rendition::Hdr);
}

#[test]
fn animation_activation_updates_logical_dimensions_and_refits_view_when_poster_differs() {
    let viewport = PhysicalSize::new(1024, 768);
    let mut dimensions = (512, 512);
    let mut view = ViewTransform::fit(PhysicalSize::new(512, 512), viewport);
    view.pan_by(40.0, -20.0);

    // Matching dimensions preserve existing zoom/pan.
    assert!(!reconcile_animation_logical_dimensions(
        &mut dimensions,
        &mut view,
        512,
        512,
        viewport,
    ));
    assert_eq!(dimensions, (512, 512));

    // Hybrid AVIS with widescreen animation track updates logical dimensions and refits view.
    assert!(reconcile_animation_logical_dimensions(
        &mut dimensions,
        &mut view,
        1920,
        1080,
        viewport,
    ));
    assert_eq!(dimensions, (1920, 1080));
    let expected = ViewTransform::fit(PhysicalSize::new(1920, 1080), viewport);
    assert!((view.scale() - expected.scale()).abs() < 1.0e-9);
    assert!((view.center().x - expected.center().x).abs() < 1.0e-9);
    assert!((view.center().y - expected.center().y).abs() < 1.0e-9);
}

#[test]
fn animation_frames_keep_the_rotation() {
    let viewport = PhysicalSize::new(1024, 768);
    let mut dimensions = (512, 512);
    let mut view = ViewTransform::fit(dimensions.into(), viewport);
    view.rotate_clockwise();
    // Both frames of the poster's size and the first one of another size.
    for (width, height, changes) in [(512, 512, false), (1920, 1080, true)] {
        assert_eq!(
            reconcile_animation_logical_dimensions(
                &mut dimensions,
                &mut view,
                width,
                height,
                viewport,
            ),
            changes
        );
        assert_eq!(view.rotation().quarter_turns(), 1);
    }
    assert!((view.scale() - 768.0 / 1920.0).abs() < 1.0e-9);
}
