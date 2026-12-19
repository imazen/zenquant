use zenquant::{_internals::compute_mpe_rgba, *};

#[test]
fn shared_palette_rejects_incomplete_strided_frames() {
    let rgb = [RGB::new(13, 61, 171); 5];
    let rgba = [RGBA::new(13, 61, 171, 255); 5];
    let config = QuantizeConfig::new(OutputFormat::Png);
    let error = build_palette(
        &[
            ImgRef::new(&rgb[..2], 2, 1),
            ImgRef::new_stride(&rgb, 2, 2, 4),
        ],
        &config,
    )
    .expect_err("short buffer");
    assert!(matches!(
        error.error(),
        QuantizeError::InvalidFrameLayout {
            index: 1,
            width: 2,
            height: 2,
            stride: 4,
            len: 5
        }
    ));
    let trace = format!("{}", error.full_trace());
    assert!(trace.contains("frame 1 has an invalid layout"));
    assert!(trace.contains("validate shared palette frames"));
    assert!(error.frames().filter_map(|frame| frame.location()).count() >= 2);

    for stride in [4, usize::MAX] {
        let error = build_palette_rgba(&[ImgRef::new_stride(&rgba, 2, 2, stride)], &config)
            .expect_err("invalid frame layout");
        assert!(matches!(
            error.error(),
            QuantizeError::InvalidFrameLayout { index: 0, width: 2, height: 2, stride: actual, len: 5 }
            if *actual == stride
        ));
    }
}

#[test]
fn shared_palette_rejects_transparency_without_a_transparent_entry() {
    let opaque = [RGBA::new(203, 83, 17, 255), RGBA::new(28, 137, 227, 255)];
    let mixed = [opaque[0], RGBA::new(0, 0, 0, 0)];
    for format in [
        OutputFormat::Gif,
        OutputFormat::Png,
        OutputFormat::WebpLossless,
    ] {
        let config = QuantizeConfig::new(format);
        let shared = build_palette_rgba(&[ImgRef::new(&opaque, 2, 1)], &config).unwrap();
        assert!(shared.transparent_index().is_none());
        for result in [
            shared.remap_rgba(&mixed, 2, 1, &config),
            shared.remap_rgba_with_stop(&mixed, 2, 1, &config, &enough::Unstoppable),
            shared.remap_rgba_with_prev(&mixed, 2, 1, &config, &[0, 1]),
        ] {
            let error = result.expect_err("no transparent entry");
            assert!(matches!(error.error(), QuantizeError::NoTransparentColor));
            assert!(error.frames().next().is_some());
        }
    }
}

#[test]
fn later_frames_contribute_colors_and_transparency_to_the_shared_palette() {
    let first = [RGBA::new(203, 83, 17, 255); 2];
    let visible = RGBA::new(28, 137, 227, 255);
    let transparent = RGBA::new(0, 0, 0, 0);
    let padded = [visible, RGBA::new(255, 255, 0, 255), transparent];
    for format in [
        OutputFormat::Gif,
        OutputFormat::Png,
        OutputFormat::WebpLossless,
    ] {
        let config = QuantizeConfig::new(format)
            .with_max_colors(3)
            ._with_no_dither();
        let shared = build_palette_rgba(
            &[
                ImgRef::new(&first, 2, 1),
                ImgRef::new_stride(&padded, 1, 2, 2),
            ],
            &config,
        )
        .unwrap();
        assert_eq!(shared.palette_len(), 3);
        let remapped = shared
            .remap_rgba(&[visible, transparent], 1, 2, &config)
            .unwrap();
        assert_eq!(remapped.palette_rgba(), shared.palette_rgba());
        for (source, &index) in [visible, transparent].iter().zip(remapped.indices()) {
            assert_eq!(
                remapped.palette_rgba()[usize::from(index)],
                [source.r, source.g, source.b, source.a],
            );
        }
    }
}

#[test]
fn nonfinite_quality_settings_report_errors() {
    let pixels = [RGB::new(13, 61, 171)];
    let rgba = [RGBA::new(13, 61, 171, 255)];
    let config = QuantizeConfig::new(OutputFormat::Png);
    let shared = quantize(&pixels, 1, 1, &config).unwrap();
    for score in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for (setting, invalid) in [
            ("target_ssim2", config.clone().with_target_ssim2(score)),
            ("min_ssim2", config.clone().with_min_ssim2(score)),
        ] {
            for result in [
                quantize(&pixels, 1, 1, &invalid),
                quantize_rgba(&rgba, 1, 1, &invalid),
                shared.remap(&pixels, 1, 1, &invalid),
                shared.remap_rgba(&rgba, 1, 1, &invalid),
            ] {
                let error = result.expect_err("non-finite quality score");
                assert!(matches!(
                    error.error(),
                    QuantizeError::InvalidQualityScore { setting: name, value }
                    if *name == setting && value.to_bits() == score.to_bits()
                ));
            }
        }
    }
}

#[test]
fn dispatch_error_exposes_typed_cause_and_printable_trace() {
    use core::error::Error;

    let config = QuantizeConfig::new(OutputFormat::Gif);
    let error = quantize_with_dispatch(&[], 1, 1, &config, &enough::Unstoppable)
        .expect_err("missing pixel");
    let traced = &error.error;
    assert!(matches!(
        traced.error(),
        QuantizeError::DimensionMismatch {
            len: 0,
            width: 1,
            height: 1
        }
    ));
    assert!(core::ptr::eq(
        error
            .source()
            .unwrap()
            .downcast_ref::<QuantizeError>()
            .unwrap(),
        traced.error()
    ));
    assert!(error.dispatch.is_none());
    let info = traced.crate_info().unwrap();
    assert_eq!(info.name(), "zenquant");
    assert_eq!(info.repo(), Some("https://github.com/imazen/zenquant"));
    assert!(info.commit().is_some_and(|commit| !commit.is_empty()));
    assert!(traced.frames().any(|frame| frame.location().is_some()));
    let trace = format!("{}", traced.full_trace());
    assert!(trace.contains("pixel buffer length 0"));
    assert!(trace.contains("validate input"));
    assert!(
        traced
            .frames()
            .filter_map(|frame| frame.location())
            .all(|loc| loc.file().rsplit(['/', '\\']).next() == Some("lib.rs"))
    );
}

#[test]
fn exact_rgb_and_rgba_respect_an_impossible_quality_floor() {
    let config = QuantizeConfig::new(OutputFormat::Png).with_min_ssim2(101.0);
    for result in [
        quantize(&[RGB::new(0, 0, 0)], 1, 1, &config),
        quantize_rgba(&[RGBA::new(0, 0, 0, 255)], 1, 1, &config),
    ] {
        let error = result.expect_err("even exact palettes cannot exceed 100");
        assert!(matches!(
            error.error(),
            QuantizeError::QualityNotMet {
                achieved_ssim2: 100.0,
                ..
            }
        ));
    }
}

#[test]
fn binary_alpha_loss_affects_the_exact_palette_quality_score() {
    let pixels = [RGBA::new(0, 0, 0, 64)];
    let config = QuantizeConfig::new(OutputFormat::Gif).with_compute_quality_metric(true);
    let result = quantize_rgba(&pixels, 1, 1, &config).unwrap();
    let expected = compute_mpe_rgba(&pixels, result.palette_rgba(), result.indices(), 1, 1, None);
    assert!(expected.ssimulacra2_estimate < 100.0);
    assert_eq!(
        result.ssimulacra2_estimate(),
        Some(expected.ssimulacra2_estimate)
    );
    let error = quantize_rgba(&pixels, 1, 1, &config.with_min_ssim2(99.0))
        .expect_err("reducing alpha to one bit lowers quality");
    assert!(matches!(error.error(), QuantizeError::QualityNotMet { .. }));
}

#[test]
fn rgb_remap_quality_measurement_cancels_cooperatively() {
    use core::sync::atomic::{AtomicUsize, Ordering};

    struct CancelAfter {
        polls: AtomicUsize,
        limit: usize,
    }
    impl enough::Stop for CancelAfter {
        fn check(&self) -> core::result::Result<(), enough::StopReason> {
            if self.polls.fetch_add(1, Ordering::Relaxed) >= self.limit {
                Err(enough::StopReason::Cancelled)
            } else {
                Ok(())
            }
        }
    }

    let (width, height) = (128, 128);
    let pixels: Vec<_> = (0..width * height)
        .map(|i| {
            RGB::new(
                (i % 256) as u8,
                ((i / 128) * 2) as u8,
                ((i * 7) % 256) as u8,
            )
        })
        .collect();
    let base_config = QuantizeConfig::new(OutputFormat::Png)
        .with_quality(Quality::Fast)
        .with_max_colors(16)
        ._with_no_dither();
    let shared = quantize(&pixels, width, height, &base_config).unwrap();

    let no_metric = CancelAfter {
        polls: AtomicUsize::new(0),
        limit: usize::MAX,
    };
    shared
        .remap_with_stop(&pixels, width, height, &base_config, &no_metric)
        .unwrap();
    let baseline_polls = no_metric.polls.load(Ordering::Relaxed);

    let metric_config = base_config.clone().with_compute_quality_metric(true);
    let with_metric = CancelAfter {
        polls: AtomicUsize::new(0),
        limit: usize::MAX,
    };
    let remapped = shared
        .remap_with_stop(&pixels, width, height, &metric_config, &with_metric)
        .unwrap();
    let expected = zenquant::_internals::compute_mpe(
        &pixels,
        remapped.palette(),
        remapped.indices(),
        width,
        height,
        None,
    );
    assert_eq!(remapped.mpe_score(), Some(expected.score));
    assert!(
        with_metric.polls.load(Ordering::Relaxed) > baseline_polls + 2,
        "RGB remap metric pass must poll stop during measurement"
    );

    // Cancel inside the metric pass (after remap polls complete, before final post-metric check).
    let cancel_in_metric = CancelAfter {
        polls: AtomicUsize::new(0),
        limit: baseline_polls + 1,
    };
    let error = shared
        .remap_with_stop(&pixels, width, height, &metric_config, &cancel_in_metric)
        .expect_err("stop during RGB remap metric must cancel");
    assert!(matches!(error.error(), QuantizeError::Cancelled(_)));
    let trace = format!("{}", error.full_trace());
    assert!(
        trace.contains("measure RGB remap quality"),
        "trace: {trace}"
    );
}

#[cfg(feature = "joint")]
#[test]
fn joint_rgba_quality_reports_the_final_indices_and_enforces_the_floor() {
    let pixels: Vec<_> = (0..1024)
        .map(|i| RGBA::new((i * 17) as u8, (i * 53) as u8, (i * 101) as u8, 255))
        .collect();
    let config = QuantizeConfig::new(OutputFormat::PngJoint)
        .with_max_colors(8)
        ._with_joint_tolerance(0.5)
        .with_compute_quality_metric(true);
    let (optimized, dispatch) =
        quantize_rgba_with_dispatch(&pixels, 128, 8, &config, &enough::Unstoppable).unwrap();
    assert!(dispatch.joint_used);
    let measured = compute_mpe_rgba(
        &pixels,
        optimized.palette_rgba(),
        optimized.indices(),
        128,
        8,
        None,
    );
    assert_eq!(
        optimized.ssimulacra2_estimate(),
        Some(measured.ssimulacra2_estimate)
    );

    let minimal =
        quantize_rgba(&pixels, 128, 8, &config.clone()._with_joint_tolerance(0.0)).unwrap();
    assert_ne!(minimal.indices(), optimized.indices());
    let before = minimal.ssimulacra2_estimate().unwrap();
    let floor = (measured.ssimulacra2_estimate + before) / 2.0;
    assert!(floor > measured.ssimulacra2_estimate && floor < before);
    let error = quantize_rgba_with_dispatch(
        &pixels,
        128,
        8,
        &config.with_min_ssim2(floor),
        &enough::Unstoppable,
    )
    .expect_err("optimized output falls below its floor");
    assert!(error.dispatch.unwrap().joint_used);
    assert!(matches!(
        error.error.error(),
        QuantizeError::QualityNotMet { min_ssim2, achieved_ssim2 }
        if *min_ssim2 == floor && *achieved_ssim2 == measured.ssimulacra2_estimate
    ));
}
