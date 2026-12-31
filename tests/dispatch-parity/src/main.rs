//! Internal dispatch-reporting parity across ordinary and `_with_dispatch` entry points.
macro_rules! config {
    ($k:ident,$fmt:expr,$quality:expr,$opt:expr,$dither:expr,$target:expr,$colors:expr) => {{
        let f = match $fmt {
            0 => $k::OutputFormat::Png,
            1 => $k::OutputFormat::PngJoint,
            2 => $k::OutputFormat::PngMinSize,
            _ => $k::OutputFormat::Gif,
        };
        let q = match $quality {
            0 => $k::Quality::Fast,
            1 => $k::Quality::Balanced,
            _ => $k::Quality::Best,
        };
        let o = match $opt {
            0 => $k::OptimizeFor::Balanced,
            _ => $k::OptimizeFor::Quality,
        };
        let c = $k::QuantizeConfig::new(f)
            .with_quality(q)
            .with_optimize_for(o)
            .with_max_colors($colors);
        let c = match $dither {
            0 => c._with_no_dither(),
            1 => c._with_adaptive_dither(),
            2 => c._with_sierra_lite_dither(),
            3 => c._with_blue_noise_dither(),
            4 => c._with_linear_dither(),
            5 => c._with_ordered_dither(),
            6 => c.with_dither($k::Dither::Auto),
            7 => c.with_dither($k::Dither::OrderedIgn),
            8 => c.with_dither($k::Dither::FloydSteinberg),
            _ => c.with_dither($k::Dither::FloydSteinbergIgn),
        };
        if let Some(t) = $target {
            c.with_target_ssim2(t)
        } else {
            c
        }
    }};
}
fn image(w: usize, h: usize, kind: u8) -> Vec<rgb::RGBA<u8>> {
    let mut state = 17u32;
    (0..w * h)
        .map(|i| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let (r, g, b) = match kind {
                0 => (((i % w) * 255 / w) as u8, ((i / w) * 255 / h) as u8, 128),
                1 => ((state >> 24) as u8, (state >> 16) as u8, (state >> 8) as u8),
                _ => {
                    if i % 2 == 0 {
                        (0, 0, 0)
                    } else {
                        (255, 255, 255)
                    }
                }
            };
            rgb::RGBA::new(r, g, b, 255)
        })
        .collect()
}
fn parity() {
    let mut count = 0;
    for (w, h) in [(8, 8), (37, 19)] {
        for kind in 0..3 {
            let p = image(w, h, kind);
            let rgb: Vec<_> = p.iter().map(|c| rgb::RGB::new(c.r, c.g, c.b)).collect();
            for fmt in 0..4 {
                for quality in 0..3 {
                    for opt in 0..2 {
                        for dither in 0..10 {
                            for target in
                                [None, Some(95.), Some(85.), Some(75.), Some(65.), Some(60.)]
                            {
                                let c = config!(candidate, fmt, quality, opt, dither, target, 8);
                                let normal = candidate::quantize_rgba(&p, w, h, &c).unwrap();
                                let (actual, report) = candidate::quantize_rgba_with_dispatch(
                                    &p,
                                    w,
                                    h,
                                    &c,
                                    &enough::Unstoppable,
                                )
                                .unwrap();
                                assert_eq!(
                                    actual.indices(),
                                    normal.indices(),
                                    "rgba dispatch indices {w} {kind} {fmt} {quality} {opt} {dither} {target:?}"
                                );
                                assert_eq!(
                                    actual.palette_rgba(),
                                    normal.palette_rgba(),
                                    "rgba dispatch palette"
                                );
                                let (a, rgb_report) = candidate::quantize_with_dispatch(
                                    &rgb,
                                    w,
                                    h,
                                    &c,
                                    &enough::Unstoppable,
                                )
                                .unwrap();
                                let ordinary = candidate::quantize(&rgb, w, h, &c).unwrap();
                                assert_eq!(
                                    a.indices(),
                                    ordinary.indices(),
                                    "rgb dispatch indices {w} {kind} {fmt} {quality} {opt} {dither} {target:?}"
                                );
                                assert_eq!(
                                    a.palette_rgba(),
                                    ordinary.palette_rgba(),
                                    "rgb dispatch palette"
                                );
                                assert_eq!(
                                    report.optimize_for,
                                    if opt == 0 {
                                        candidate::OptimizeFor::Balanced
                                    } else {
                                        candidate::OptimizeFor::Quality
                                    }
                                );
                                assert_eq!(rgb_report.optimize_for, report.optimize_for);
                                assert_eq!(
                                    report.joint_used,
                                    cfg!(feature = "joint")
                                        && matches!(fmt, 1 | 2)
                                        && !report.exact_palette
                                );
                                if opt == 0 && quality == 0 && dither == 1 && target.is_none() {
                                    assert_eq!(report.dither, "Ordered");
                                }
                                if kind == 2 {
                                    assert!(
                                        report.exact_palette
                                            && !report.dither_used
                                            && !report.joint_used
                                    );
                                }
                                count += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    println!(
        "dispatch_parity PASS cases={count} rgb_and_rgba=true joint={}",
        cfg!(feature = "joint")
    );
}
fn main() {
    parity()
}
