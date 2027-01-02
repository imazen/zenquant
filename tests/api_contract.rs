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
        .with_effort(Effort::Fast)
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
    #[allow(deprecated)]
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

#[test]
fn optimize_for_quality_resolves_dispatch_and_works_across_formats_and_entry_points() {
    use core::sync::atomic::{AtomicUsize, Ordering};

    let (w, h) = (64usize, 64usize);
    let rgb: Vec<RGB<u8>> = (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            RGB::new((x * 4) as u8, (y * 4) as u8, ((x + y) * 2) as u8)
        })
        .collect();
    let rgba_full: Vec<RGBA<u8>> = rgb
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let a = if i % 17 == 0 {
                0
            } else {
                ((i * 7) % 255 + 1) as u8
            };
            RGBA::new(p.r, p.g, p.b, a)
        })
        .collect();

    for fmt in [
        OutputFormat::Png,
        OutputFormat::Gif,
        OutputFormat::WebpLossless,
    ] {
        for e in [Effort::Fast, Effort::Balanced, Effort::Best] {
            let cfg = QuantizeConfig::new(fmt)
                .with_effort(e)
                .with_optimize_for(OptimizeFor::Quality)
                .with_max_colors(32)
                .with_compute_quality_metric(true);

            let (res, disp) =
                quantize_with_dispatch(&rgb, w, h, &cfg, &enough::Unstoppable).unwrap();
            assert_eq!(disp.optimize_for, OptimizeFor::Quality);
            assert_eq!(disp.dither, "FloydSteinbergIgn");
            assert_eq!(disp.dither_strength, 0.75);
            assert_eq!(disp.run_priority, "Quality");
            assert_eq!(disp.run_lambda, 0.0);
            assert!(res.palette().len() <= 32);
            assert_eq!(res.indices().len(), w * h);
            assert!(res.mpe_score().is_some());

            let (res_rgba, disp_rgba) =
                quantize_rgba_with_dispatch(&rgba_full, w, h, &cfg, &enough::Unstoppable).unwrap();
            assert_eq!(disp_rgba.optimize_for, OptimizeFor::Quality);
            assert_eq!(disp_rgba.dither, "FloydSteinbergIgn");
            assert_eq!(disp_rgba.dither_strength, 0.75);
            assert!(res_rgba.palette_rgba().len() <= 32);
            let t_idx = res_rgba.transparent_index().expect("transparent entry");
            for (px, &idx) in rgba_full.iter().zip(res_rgba.indices()) {
                if px.a == 0 {
                    assert_eq!(idx, t_idx);
                }
            }
        }
    }

    // Shared palette + remap (with and without metrics, exercising zero-weights remap path)
    let cfg_no_metric = QuantizeConfig::new(OutputFormat::Png)
        .with_optimize_for(OptimizeFor::Quality)
        .with_max_colors(32);
    let shared_rgb = build_palette(&[ImgRef::new(&rgb, w, h)], &cfg_no_metric).unwrap();
    let remapped_rgb = shared_rgb.remap(&rgb, w, h, &cfg_no_metric).unwrap();
    assert_eq!(remapped_rgb.indices().len(), w * h);
    let remapped_rgb_m = shared_rgb
        .remap(
            &rgb,
            w,
            h,
            &cfg_no_metric.clone().with_compute_quality_metric(true),
        )
        .unwrap();
    assert!(remapped_rgb_m.mpe_score().is_some());

    let shared_rgba = build_palette_rgba(&[ImgRef::new(&rgba_full, w, h)], &cfg_no_metric).unwrap();
    let remapped_rgba = shared_rgba
        .remap_rgba(&rgba_full, w, h, &cfg_no_metric)
        .unwrap();
    assert_eq!(remapped_rgba.indices().len(), w * h);

    // Explicit dither override wins over OptimizeFor::Quality default,
    // while PngMinSize's implicit BlueNoise does NOT block OptimizeFor::Quality.
    let explicit_no_dither = QuantizeConfig::new(OutputFormat::Png)
        .with_optimize_for(OptimizeFor::Quality)
        ._with_no_dither();
    let (_, disp) =
        quantize_with_dispatch(&rgb, w, h, &explicit_no_dither, &enough::Unstoppable).unwrap();
    assert_eq!(disp.dither, "None");

    #[cfg(feature = "joint")]
    #[allow(deprecated)]
    {
        let min_size_override = QuantizeConfig::new(OutputFormat::PngMinSize)
            .with_optimize_for(OptimizeFor::Quality)
            .with_max_colors(32);
        let (_, disp) =
            quantize_with_dispatch(&rgb, w, h, &min_size_override, &enough::Unstoppable).unwrap();
        assert_eq!(disp.dither, "FloydSteinbergIgn");
        assert_eq!(disp.dither_strength, 0.75);
    }

    // Cooperative cancellation inside OptimizeFor::Quality
    struct StopAfter(AtomicUsize);
    impl enough::Stop for StopAfter {
        fn check(&self) -> core::result::Result<(), enough::StopReason> {
            if self.0.fetch_sub(1, Ordering::Relaxed) == 0 {
                Err(enough::StopReason::Cancelled)
            } else {
                Ok(())
            }
        }
    }
    let err = quantize_with_stop(&rgb, w, h, &cfg_no_metric, &StopAfter(AtomicUsize::new(5)))
        .expect_err("must cancel");
    assert!(matches!(err.error(), QuantizeError::Cancelled(_)));

    // Sparse/nearly-transparent RGBA image must terminate cleanly under MacQueen
    let mut sparse = vec![RGBA::new(0, 0, 0, 0); w * h];
    for i in 0..40 {
        sparse[i * 10] = RGBA::new((i * 6) as u8, 120, 200, 255);
    }
    let gif_q = QuantizeConfig::new(OutputFormat::Gif)
        .with_optimize_for(OptimizeFor::Quality)
        .with_max_colors(16);
    let sparse_res = quantize_rgba(&sparse, w, h, &gif_q).unwrap();
    assert_eq!(sparse_res.indices().len(), w * h);
}

#[test]
fn dither_override_resolves_dispatch_and_works_across_paths() {
    let (w, h) = (32usize, 32usize);
    let rgb: Vec<RGB<u8>> = (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            RGB::new((x * 8) as u8, (y * 8) as u8, ((x + y) * 4) as u8)
        })
        .collect();
    let rgba_full: Vec<RGBA<u8>> = rgb
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let a = if i % 19 == 0 {
                0
            } else if i % 5 == 0 {
                128
            } else {
                255
            };
            RGBA::new(p.r, p.g, p.b, a)
        })
        .collect();

    // Default Dither::Auto preserves existing format/quality dispatch.
    assert_eq!(Dither::default(), Dither::Auto);
    let base_cfg = QuantizeConfig::new(OutputFormat::Png).with_max_colors(32);
    let (base_res, base_disp) =
        quantize_with_dispatch(&rgb, w, h, &base_cfg, &enough::Unstoppable).unwrap();
    let reset_cfg = base_cfg
        .clone()
        .with_dither(Dither::OrderedIgn)
        .with_dither(Dither::Auto);
    let (reset_res, reset_disp) =
        quantize_with_dispatch(&rgb, w, h, &reset_cfg, &enough::Unstoppable).unwrap();
    assert_eq!(reset_disp.dither, base_disp.dither);
    assert_eq!(reset_res.indices(), base_res.indices());

    for (dither, expected_name) in [
        (Dither::None, "None"),
        (Dither::OrderedIgn, "OrderedIgn"),
        (Dither::BlueNoise, "BlueNoise"),
        (Dither::FloydSteinberg, "FloydSteinberg"),
        (Dither::FloydSteinbergIgn, "FloydSteinbergIgn"),
        (Dither::Ordered, "OrderedAdaptive"),
        (Dither::OrderedFast, "OrderedFast"),
    ] {
        for opt in [
            OptimizeFor::Balanced,
            OptimizeFor::Quality,
            OptimizeFor::Size,
        ] {
            for e in [Effort::Fast, Effort::Balanced] {
                let cfg = QuantizeConfig::new(OutputFormat::Png)
                    .with_effort(e)
                    .with_optimize_for(opt)
                    .with_max_colors(24)
                    .with_dither(dither)
                    .with_compute_quality_metric(true);

                let (res, disp) =
                    quantize_with_dispatch(&rgb, w, h, &cfg, &enough::Unstoppable).unwrap();
                assert_eq!(disp.dither, expected_name);
                assert_eq!(res.indices().len(), w * h);
                assert!(res.mpe_score().is_some());

                let (res_rgba, disp_rgba) =
                    quantize_rgba_with_dispatch(&rgba_full, w, h, &cfg, &enough::Unstoppable)
                        .unwrap();
                assert_eq!(disp_rgba.dither, expected_name);
                assert_eq!(res_rgba.indices().len(), w * h);
                assert!(res_rgba.mpe_score().is_some());
                let t_idx = res_rgba.transparent_index().expect("transparent entry");
                for (px, &idx) in rgba_full.iter().zip(res_rgba.indices()) {
                    if px.a == 0 {
                        assert_eq!(idx, t_idx);
                    } else if px.a == 255 {
                        assert_eq!(res_rgba.palette_rgba()[idx as usize][3], 255);
                    }
                }
            }
        }

        // Shared palette remap + temporal remapper accept explicit Dither overrides.
        let cfg = QuantizeConfig::new(OutputFormat::Png)
            .with_max_colors(24)
            .with_dither(dither);
        let shared = build_palette(&[ImgRef::new(&rgb, w, h)], &cfg).unwrap();
        let remapped = shared.remap(&rgb, w, h, &cfg).unwrap();
        assert_eq!(remapped.indices().len(), w * h);

        let mut temporal = remapped.temporal_remapper(&cfg);
        let t1 = temporal.remap(&rgb, w, h).unwrap();
        let t2 = temporal.remap(&rgb, w, h).unwrap();
        assert_eq!(t1, t2);
    }

    // Effort::Fast/Balanced/Best and deprecated Quality alias produce identical results.
    #[allow(deprecated)]
    for (e, q) in [
        (Effort::Fast, Quality::Fast),
        (Effort::Balanced, Quality::Balanced),
        (Effort::Best, Quality::Best),
    ] {
        let ce = QuantizeConfig::new(OutputFormat::Png)
            .with_effort(e)
            .with_max_colors(16);
        let cq = QuantizeConfig::new(OutputFormat::Png)
            .with_quality(q)
            .with_max_colors(16);
        let (re, de) = quantize_with_dispatch(&rgb, w, h, &ce, &enough::Unstoppable).unwrap();
        let (rq, dq) = quantize_with_dispatch(&rgb, w, h, &cq, &enough::Unstoppable).unwrap();
        assert_eq!(de.effort, e);
        assert_eq!(dq.effort, e);
        assert_eq!(re.indices(), rq.indices());
    }

    // OptimizeFor::Size works across Gif, Png, WebpLossless; with_joint overrides Png joint.
    for fmt in [
        OutputFormat::Gif,
        OutputFormat::Png,
        OutputFormat::WebpLossless,
    ] {
        let cfg = QuantizeConfig::new(fmt)
            .with_optimize_for(OptimizeFor::Size)
            .with_max_colors(24);
        let (res, disp) = quantize_with_dispatch(&rgb, w, h, &cfg, &enough::Unstoppable).unwrap();
        assert_eq!(disp.optimize_for, OptimizeFor::Size);
        assert_eq!(disp.dither, "Adaptive");
        assert_eq!(disp.run_priority, "Compression");
        assert_eq!(
            disp.joint_used,
            cfg!(feature = "joint") && fmt == OutputFormat::Png
        );
        if disp.joint_used {
            assert_eq!(disp.run_refinement, None);
        } else {
            assert_eq!(disp.run_refinement, Some("viterbi"));
            assert!(disp.run_lambda > 0.0);
        }
        assert_eq!(res.indices().len(), w * h);

        // Effort::Fast + OptimizeFor::Size runs fast run-extend (and skips heavy joint by default).
        let fast_cfg = cfg.clone().with_effort(Effort::Fast);
        let (_, fast_disp) =
            quantize_with_dispatch(&rgb, w, h, &fast_cfg, &enough::Unstoppable).unwrap();
        assert_eq!(fast_disp.run_refinement, Some("run-extend"));
        assert!(fast_disp.run_lambda > 0.0);
        assert!(!fast_disp.joint_used);
    }

    // H4: target_ssim2 overrides OptimizeFor and reports Balanced honestly.
    let target_size = QuantizeConfig::new(OutputFormat::Png)
        .with_optimize_for(OptimizeFor::Size)
        .with_target_ssim2(70.0)
        .with_max_colors(24);
    let (_, disp_target) =
        quantize_with_dispatch(&rgb, w, h, &target_size, &enough::Unstoppable).unwrap();
    assert_eq!(disp_target.optimize_for, OptimizeFor::Balanced);
    assert!(disp_target.target_tier.is_some());

    // M4: Ordered and OrderedFast default to strength 1.0 and report accurately.
    for dither in [Dither::Ordered, Dither::OrderedFast] {
        let cfg = QuantizeConfig::new(OutputFormat::Png)
            .with_optimize_for(OptimizeFor::Size)
            .with_dither(dither)
            .with_max_colors(24);
        let (_, disp) = quantize_with_dispatch(&rgb, w, h, &cfg, &enough::Unstoppable).unwrap();
        assert_eq!(disp.dither_strength, 1.0);
    }

    // M9: Behavioral check — OptimizeFor::Size produces strictly smaller encoded
    // PNG and GIF bytes than OptimizeFor::Balanced on a real gradient+texture image.
    {
        let (bw, bh) = (128usize, 128usize);
        let mut img = Vec::with_capacity(bw * bh);
        let mut s = 0xCAFE_BABEu32;
        for y in 0..bh {
            for x in 0..bw {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                let n = ((s >> 28) as i32) - 8;
                let r = ((x * 2) as i32 + n).clamp(0, 255) as u8;
                let g = ((y * 2) as i32 - n).clamp(0, 255) as u8;
                let b = (((x + y) % 256) as i32 + n / 2).clamp(0, 255) as u8;
                img.push(RGB::new(r, g, b));
            }
        }
        let enc_png = |res: &zenquant::QuantizeResult| -> usize {
            let mut buf = Vec::new();
            let mut enc = png::Encoder::new(&mut buf, bw as u32, bh as u32);
            enc.set_color(png::ColorType::Indexed);
            enc.set_depth(png::BitDepth::Eight);
            let flat: Vec<u8> = res
                .palette()
                .iter()
                .flat_map(|c| c.iter().copied())
                .collect();
            enc.set_palette(flat);
            let mut w = enc.write_header().unwrap();
            w.write_image_data(res.indices()).unwrap();
            drop(w);
            buf.len()
        };
        let enc_gif = |res: &zenquant::QuantizeResult| -> usize {
            let mut buf = Vec::new();
            let flat: Vec<u8> = res
                .palette()
                .iter()
                .flat_map(|c| c.iter().copied())
                .collect();
            let mut enc = gif::Encoder::new(&mut buf, bw as u16, bh as u16, &flat).unwrap();
            let frame =
                gif::Frame::from_indexed_pixels(bw as u16, bh as u16, res.indices().to_vec(), None);
            enc.write_frame(&frame).unwrap();
            drop(enc);
            buf.len()
        };

        for effort in [Effort::Fast, Effort::Best] {
            let bal_png = quantize(
                &img,
                bw,
                bh,
                &QuantizeConfig::new(OutputFormat::Png)
                    .with_effort(effort)
                    .with_optimize_for(OptimizeFor::Balanced),
            )
            .unwrap();
            let size_png = quantize(
                &img,
                bw,
                bh,
                &QuantizeConfig::new(OutputFormat::Png)
                    .with_effort(effort)
                    .with_optimize_for(OptimizeFor::Size),
            )
            .unwrap();
            assert!(
                enc_png(&size_png) < enc_png(&bal_png),
                "PNG Size must be smaller than Balanced at {effort:?}: size={} bal={}",
                enc_png(&size_png),
                enc_png(&bal_png)
            );

            let bal_gif = quantize(
                &img,
                bw,
                bh,
                &QuantizeConfig::new(OutputFormat::Gif)
                    .with_effort(effort)
                    .with_optimize_for(OptimizeFor::Balanced),
            )
            .unwrap();
            let size_gif = quantize(
                &img,
                bw,
                bh,
                &QuantizeConfig::new(OutputFormat::Gif)
                    .with_effort(effort)
                    .with_optimize_for(OptimizeFor::Size),
            )
            .unwrap();
            assert!(
                enc_gif(&size_gif) < enc_gif(&bal_gif),
                "GIF Size must be smaller than Balanced at {effort:?}: size={} bal={}",
                enc_gif(&size_gif),
                enc_gif(&bal_gif)
            );
        }
    }
    let png_no_joint = QuantizeConfig::new(OutputFormat::Png)
        .with_optimize_for(OptimizeFor::Size)
        .with_joint(false)
        .with_max_colors(24);
    let (_, disp_no_joint) =
        quantize_with_dispatch(&rgb, w, h, &png_no_joint, &enough::Unstoppable).unwrap();
    assert!(!disp_no_joint.joint_used);

    #[cfg(feature = "joint")]
    #[allow(deprecated)]
    {
        for (dither, expected_name) in [
            (Dither::OrderedIgn, "OrderedIgn"),
            (Dither::FloydSteinberg, "FloydSteinberg"),
            (Dither::FloydSteinbergIgn, "FloydSteinbergIgn"),
        ] {
            let cfg = QuantizeConfig::new(OutputFormat::PngMinSize)
                .with_max_colors(24)
                .with_dither(dither);
            let (_, disp) = quantize_with_dispatch(&rgb, w, h, &cfg, &enough::Unstoppable).unwrap();
            assert_eq!(disp.dither, expected_name);
        }

        let reset_min_size = QuantizeConfig::new(OutputFormat::PngMinSize)
            .with_max_colors(24)
            .with_dither(Dither::OrderedIgn)
            .with_dither(Dither::Auto);
        let (_, disp) =
            quantize_with_dispatch(&rgb, w, h, &reset_min_size, &enough::Unstoppable).unwrap();
        assert_eq!(disp.dither, "BlueNoise");

        // J1: Effort::Fast with joint (PngJoint/Fast and Size/Fast + with_joint(true))
        // computes AQ masking weights so smooth gradients are not damaged.
        let (gw, gh) = (96usize, 96usize);
        let mut grad = Vec::with_capacity(gw * gh);
        for y in 0..gh {
            for x in 0..gw {
                grad.push(rgb::RGB::new(
                    ((x * 255) / (gw - 1)) as u8,
                    ((y * 255) / (gh - 1)) as u8,
                    (((x + y) * 127) / (gw + gh - 2)) as u8,
                ));
            }
        }
        for fast_joint_cfg in [
            QuantizeConfig::new(OutputFormat::PngJoint)
                .with_effort(Effort::Fast)
                .with_compute_quality_metric(true),
            QuantizeConfig::new(OutputFormat::Png)
                .with_effort(Effort::Fast)
                .with_optimize_for(OptimizeFor::Size)
                .with_joint(true)
                .with_compute_quality_metric(true),
        ] {
            let (res, disp) =
                quantize_with_dispatch(&grad, gw, gh, &fast_joint_cfg, &enough::Unstoppable)
                    .unwrap();
            let base = quantize(&grad, gw, gh, &fast_joint_cfg.clone().with_joint(false)).unwrap();
            assert!(disp.joint_used);
            assert!(
                disp.masking,
                "joint at Effort::Fast must compute AQ masking"
            );
            let ss2 = res.ssimulacra2_estimate().unwrap();
            let base_ss2 = base.ssimulacra2_estimate().unwrap();
            assert!(
                ss2 >= base_ss2 - 2.0,
                "joint at Effort::Fast damaged smooth gradient: joint={ss2:.2} vs base={base_ss2:.2}"
            );
        }

        // J3: Sub-byte (<=16 colors) PNG Size/Best keeps 1D Viterbi before joint,
        // while 8-bit (>16 colors) skips redundant 1D Viterbi and reports joint_lambda.
        let subbyte_cfg = QuantizeConfig::new(OutputFormat::Png)
            .with_effort(Effort::Best)
            .with_optimize_for(OptimizeFor::Size)
            .with_max_colors(16);
        let (_, subbyte_disp) =
            quantize_with_dispatch(&grad, gw, gh, &subbyte_cfg, &enough::Unstoppable).unwrap();
        assert!(subbyte_disp.joint_used);
        assert_eq!(subbyte_disp.run_refinement, Some("viterbi"));
        assert!((subbyte_disp.joint_tolerance.unwrap() - 0.035).abs() < 1e-6);
    }
}
