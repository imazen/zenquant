use super::*;
use crate::QuantizeConfig;
use alloc::{format, vec::Vec};
#[derive(Default)]
struct Observer {
    capture: Capture,
    dither: Option<(&'static str, &'static str, f32)>,
    run: Option<(f32, bool)>,
    joint: Option<f32>,
}
impl Sink for Observer {
    fn resolved(&mut self, r: &ResolvedConfig) {
        self.capture.resolved(r);
    }
    fn exact(&mut self) {
        self.capture.exact();
    }
    fn masking(&mut self, u: bool, i: usize) {
        self.capture.masking(u, i);
    }
    fn dither(&mut self, p: &dither::DitherParams<'_>) {
        // A distinct test observer reads the actual kernel argument, rather
        // than deriving an expectation from the requested configuration.
        self.dither = Some((
            match p.mode {
                dither::DitherMode::None => "None",
                dither::DitherMode::Adaptive => "Adaptive",
                dither::DitherMode::SierraLite => "SierraLite",
                dither::DitherMode::BlueNoise => "BlueNoise",
                dither::DitherMode::Linear => "Linear",
                dither::DitherMode::Ordered => "Ordered",
                dither::DitherMode::FloydSteinberg => "FloydSteinberg",
                dither::DitherMode::OrderedIgn => "OrderedIgn",
                dither::DitherMode::FloydSteinbergIgn => "FloydSteinbergIgn",
                dither::DitherMode::OrderedAdaptive => "OrderedAdaptive",
                dither::DitherMode::OrderedFast => "OrderedFast",
            },
            match p.run_priority {
                remap::RunPriority::Quality => "Quality",
                remap::RunPriority::Balanced => "Balanced",
                remap::RunPriority::Compression => "Compression",
            },
            p.dither_strength,
        ));
        self.capture.dither(p);
    }
    fn refinement(&mut self, l: f32, v: bool) {
        self.run = Some((l, v));
        self.capture.refinement(l, v);
    }
    #[cfg(feature = "joint")]
    fn joint(&mut self, t: f32) {
        self.joint = Some(t);
        self.capture.joint(t);
    }
}
fn modes(c: QuantizeConfig, d: usize) -> QuantizeConfig {
    match d {
        0 => c._with_no_dither(),
        1 => c._with_adaptive_dither(),
        2 => c._with_sierra_lite_dither(),
        3 => c._with_blue_noise_dither(),
        4 => c._with_linear_dither(),
        5 => c._with_ordered_dither(),
        6 => c.with_dither(crate::Dither::OrderedIgn),
        7 => c.with_dither(crate::Dither::FloydSteinberg),
        8 => c.with_dither(crate::Dither::FloydSteinbergIgn),
        9 => c.with_dither(crate::Dither::Ordered),
        _ => c.with_dither(crate::Dither::OrderedFast),
    }
}
#[test]
#[allow(deprecated)]
fn report_observes_actual_kernel_parameters_across_full_dispatch_grid() {
    let pixels: Vec<_> = (0..128)
        .map(|i| rgb::RGBA::new((i * 17) as u8, (i * 53) as u8, (i * 101) as u8, 255))
        .collect();
    let rgb: Vec<_> = pixels
        .iter()
        .map(|p| rgb::RGB::new(p.r, p.g, p.b))
        .collect();
    for f in [
        OutputFormat::Png,
        OutputFormat::PngJoint,
        OutputFormat::PngMinSize,
        OutputFormat::Gif,
        OutputFormat::WebpLossless,
    ] {
        for e in [Effort::Fast, Effort::Balanced, Effort::Best] {
            for d in 0..11 {
                for target in [None, Some(95.), Some(85.), Some(75.), Some(65.), Some(60.)] {
                    let mut c = modes(QuantizeConfig::new(f).with_effort(e).with_max_colors(4), d);
                    if let Some(t) = target {
                        c = c.with_target_ssim2(t);
                    }
                    for rgba in [false, true] {
                        let mut observed = Observer::default();
                        let srgb = crate::color_space::ColorTransform::srgb();
                        if rgba {
                            crate::quantize_rgba_impl::<Observer>(
                                &pixels,
                                16,
                                8,
                                &c,
                                &srgb,
                                &enough::Unstoppable,
                                &mut observed,
                            )
                            .unwrap()
                        } else {
                            crate::quantize_impl::<Observer>(
                                &rgb,
                                16,
                                8,
                                &c,
                                &srgb,
                                &enough::Unstoppable,
                                &mut observed,
                            )
                            .unwrap()
                        };
                        let report = observed.capture.0.unwrap();
                        let (dither, priority, strength) = observed.dither.unwrap();
                        assert_eq!(
                            (report.dither, report.run_priority, report.dither_strength),
                            (dither, priority, strength)
                        );
                        assert_eq!(report.dither_used, observed.dither.is_some());
                        assert_eq!(report.joint_used, observed.joint.is_some());
                        assert_eq!(report.joint_tolerance, observed.joint);
                        assert_eq!(
                            report.run_refinement,
                            observed
                                .run
                                .map(|(_, v)| if v { "viterbi" } else { "run-extend" })
                        );
                        assert_eq!(report.run_lambda, observed.run.map_or(0., |(l, _)| l));
                        assert!(!report.joint_deflate_effort_used);
                        assert_eq!(report.metric, target.is_some());
                        if e == Effort::Fast && d == 1 && target.is_none() {
                            assert_eq!(report.dither, "Ordered");
                        }
                        if let Some(t) = target {
                            let tier = if t > 90. {
                                "best-quality"
                            } else if t > 82. {
                                "best-balanced"
                            } else if t > 74. {
                                "best-compression"
                            } else if t > 60. {
                                "balanced-compression"
                            } else {
                                "fast-compression"
                            };
                            assert_eq!(report.target_tier, Some(tier));
                        }
                    }
                }
            }
        }
    }
}
#[test]
#[allow(deprecated)]
fn exact_palette_bypass_and_target_strength_scaling_are_explicit() {
    let pixels = alloc::vec![rgb::RGBA::new(1,2,3,255);8];
    let c = QuantizeConfig::new(OutputFormat::PngJoint)
        .with_target_ssim2(50.)
        ._with_dither_strength(0.5);
    let (_, r) =
        crate::quantize_rgba_with_dispatch(&pixels, 4, 2, &c, &enough::Unstoppable).unwrap();
    assert!(r.exact_palette && r.metric && !r.dither_used && !r.masking && !r.joint_used);
    assert_eq!(r.dither_strength, 0.3);
    assert_eq!(r.kmeans_iterations, 0);
    assert_eq!(r.run_refinement, None);
    assert_eq!(r.effort, Effort::Fast);
    assert_eq!(format!("{:?}", r.quality), "Fast");
}

#[test]
fn optimize_for_size_and_with_joint_are_orthogonal() {
    let pixels: Vec<_> = (0..128)
        .map(|i| rgb::RGBA::new((i * 17) as u8, (i * 53) as u8, (i * 101) as u8, 255))
        .collect();
    // Png + OptimizeFor::Size selects low-strength Adaptive + Compression + joint (when enabled)
    let c_png_size = QuantizeConfig::new(OutputFormat::Png)
        .with_optimize_for(OptimizeFor::Size)
        .with_max_colors(4);
    let (_, r_png) =
        crate::quantize_rgba_with_dispatch(&pixels, 16, 8, &c_png_size, &enough::Unstoppable)
            .unwrap();
    assert_eq!(r_png.optimize_for, OptimizeFor::Size);
    assert_eq!(r_png.dither, "Adaptive");
    assert_eq!(r_png.dither_strength, 0.15);
    assert_eq!(r_png.run_priority, "Compression");
    assert_eq!(r_png.joint_used, cfg!(feature = "joint"));
    // Sub-byte palettes (<=16 colors) keep 1D Viterbi before joint.
    assert_eq!(r_png.run_refinement, Some("viterbi"));
    assert!(r_png.run_lambda > 0.0);

    // 8-bit palettes (>16 colors) skip redundant 1D Viterbi when 2D joint runs at Best.
    let (_, r_png_8bit) = crate::quantize_rgba_with_dispatch(
        &pixels,
        16,
        8,
        &c_png_size.clone().with_max_colors(24),
        &enough::Unstoppable,
    )
    .unwrap();
    assert_eq!(r_png_8bit.joint_used, cfg!(feature = "joint"));
    if cfg!(feature = "joint") {
        assert_eq!(r_png_8bit.run_refinement, None);
    } else {
        assert_eq!(r_png_8bit.run_refinement, Some("viterbi"));
    }

    // Effort::Fast + OptimizeFor::Size keeps fast run-extend active (and skips heavy joint)
    let (_, r_fast) = crate::quantize_rgba_with_dispatch(
        &pixels,
        16,
        8,
        &c_png_size.clone().with_effort(Effort::Fast),
        &enough::Unstoppable,
    )
    .unwrap();
    assert_eq!(r_fast.dither, "Ordered");
    assert_eq!(r_fast.run_refinement, Some("run-extend"));
    assert!(r_fast.run_lambda > 0.0);
    assert!(!r_fast.joint_used);

    // Explicit with_joint(false) disables joint and falls back to 1D Viterbi at Best
    let (_, r_no_joint) = crate::quantize_rgba_with_dispatch(
        &pixels,
        16,
        8,
        &c_png_size.clone().with_joint(false),
        &enough::Unstoppable,
    )
    .unwrap();
    assert!(!r_no_joint.joint_used);
    assert_eq!(r_no_joint.run_refinement, Some("viterbi"));
    assert!(r_no_joint.run_lambda > 0.0);

    // Gif + OptimizeFor::Size works cleanly without PNG joint
    let c_gif_size = QuantizeConfig::new(OutputFormat::Gif)
        .with_optimize_for(OptimizeFor::Size)
        .with_max_colors(4);
    let (_, r_gif) =
        crate::quantize_rgba_with_dispatch(&pixels, 16, 8, &c_gif_size, &enough::Unstoppable)
            .unwrap();
    assert_eq!(r_gif.optimize_for, OptimizeFor::Size);
    assert_eq!(r_gif.dither, "Adaptive");
    assert_eq!(r_gif.dither_strength, 0.2);
    assert_eq!(r_gif.run_priority, "Compression");
    assert!(!r_gif.joint_used);
}

#[test]
#[allow(deprecated)]
fn quality_floor_failure_retains_actual_dispatch_but_early_error_does_not() {
    let p: Vec<_> = (0..128)
        .map(|i| rgb::RGBA::new((i * 17) as u8, (i * 53) as u8, (i * 101) as u8, 255))
        .collect();
    let c = QuantizeConfig::new(OutputFormat::PngJoint)
        .with_max_colors(2)
        .with_min_ssim2(100.);
    let failure =
        crate::quantize_rgba_with_dispatch(&p, 16, 8, &c, &enough::Unstoppable).unwrap_err();
    assert!(matches!(
        failure.error.error(),
        crate::QuantizeError::QualityNotMet { .. }
    ));
    assert!(failure.error.frames().next().is_some());
    assert!(format!("{:?}", failure.error).contains("check quantization quality floor"));
    assert!(
        core::error::Error::source(&failure)
            .and_then(|source| source.downcast_ref::<crate::QuantizeError>())
            .is_some()
    );
    let report = failure.dispatch.unwrap();
    assert!(report.metric && report.dither_used && !report.joint_used);
    assert!(
        crate::quantize_rgba_with_dispatch(&p, 0, 8, &c, &enough::Unstoppable)
            .unwrap_err()
            .dispatch
            .is_none()
    );
}
