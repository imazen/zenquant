use alloc::vec;

use super::dither_map::compute_dither_map;
use super::*;
use crate::blue_noise;
use crate::oklab::srgb_to_oklab;
use core::sync::atomic::{AtomicUsize, Ordering};
struct Timeout(AtomicUsize);
impl enough::Stop for Timeout {
    fn check(&self) -> Result<(), enough::StopReason> {
        if self.0.fetch_sub(1, Ordering::Relaxed) == 1 {
            return Err(enough::StopReason::TimedOut);
        }
        Ok(())
    }
}

#[test]
fn wide_mapping_checks_inside_forward_and_reverse_rows() {
    let width = POLL_PIXELS * 2 + 3;
    let height = 2;
    let len = width * height;
    let rgb = make_gradient(len);
    let rgba: Vec<_> = rgb
        .iter()
        .map(|p| crate::packed::Rgba8::new(p.r, p.g, p.b, 255))
        .collect();
    let labs: Vec<_> = rgb.iter().map(|p| srgb_to_oklab(p.r, p.g, p.b)).collect();
    let palette = make_test_palette();
    let weights = vec![1.0; len];
    let checks = width.div_ceil(POLL_PIXELS) * height;
    for mode in [
        DitherMode::BlueNoise,
        DitherMode::OrderedIgn,
        DitherMode::Adaptive,
        DitherMode::Linear,
        DitherMode::SierraLite,
        DitherMode::Ordered,
        DitherMode::FloydSteinberg,
        DitherMode::FloydSteinbergIgn,
    ] {
        let params = DitherParams {
            width,
            height,
            weights: &weights,
            palette: &palette,
            mode,
            run_priority: RunPriority::Quality,
            dither_strength: 0.5,
            prev_indices: None,
            precomputed_labs: Some(&labs),
        };
        // RGB and binary RGBA ordered modes first build a separate full map.
        let extra = if matches!(mode, DitherMode::BlueNoise | DitherMode::OrderedIgn) {
            checks
        } else {
            0
        };
        let check = |result: crate::Result<Vec<u8>>| {
            let Err(error) = result else {
                panic!("missed final chunk in {mode:?}")
            };
            assert!(matches!(
                error.error(),
                crate::QuantizeError::Cancelled(enough::StopReason::TimedOut)
            ));
        };
        check(dither_image(
            &rgb,
            &params,
            None,
            &Timeout((checks + extra).into()),
        ));
        check(dither_image_rgba(
            &rgba,
            &params,
            None,
            &Timeout((checks + extra).into()),
        ));
        check(dither_image_rgba_alpha(
            &rgba,
            &params,
            None,
            &Timeout(checks.into()),
        ));
    }
}

#[test]
fn wide_dither_map_polls_inside_every_row_and_preserves_edges() {
    let width = POLL_PIXELS * 2 + 3;
    for height in [1, 2, 3, 5] {
        let mut labs = vec![OKLab::new(0.0, 0.0, 0.0); width * height];
        labs[POLL_PIXELS] = OKLab::new(1.0, 0.0, 0.0);
        let polls = width.div_ceil(POLL_PIXELS) * height;
        for n in 1..=polls {
            let err = compute_dither_map(&labs, width, height, &Timeout(n.into())).unwrap_err();
            assert!(matches!(
                err.error(),
                crate::QuantizeError::Cancelled(enough::StopReason::TimedOut)
            ));
        }
        let map = compute_dither_map(&labs, width, height, &Timeout(usize::MAX.into())).unwrap();
        assert_eq!(map.len(), labs.len());
        for (i, weight) in map.into_iter().enumerate() {
            let edge = (i % width).abs_diff(POLL_PIXELS) + i / width <= 1;
            let expected = if edge { 0.4 } else { 1.0 };
            assert!((weight - expected).abs() < 1e-6, "pixel {i}");
        }
    }
}

fn make_gradient(width: usize) -> Vec<crate::packed::Rgb8> {
    (0..width)
        .map(|x| {
            let v = (x * 255 / width.max(1)) as u8;
            crate::packed::Rgb8 { r: v, g: v, b: v }
        })
        .collect()
}

fn make_test_palette() -> Palette {
    let centroids = vec![
        srgb_to_oklab(0, 0, 0),
        srgb_to_oklab(85, 85, 85),
        srgb_to_oklab(170, 170, 170),
        srgb_to_oklab(255, 255, 255),
    ];
    Palette::from_centroids(centroids, false)
}

#[test]
fn opaque_index_zero_participates_in_rgba_run_selection() {
    let palette = Palette::from_centroids_sorted(
        vec![srgb_to_oklab(0, 0, 0), srgb_to_oklab(255, 255, 255)],
        false,
        crate::palette::PaletteSortStrategy::Luminance,
    );
    let rgb = [
        crate::packed::Rgb8::new(0, 0, 0),
        crate::packed::Rgb8::new(104, 104, 104),
    ];
    let rgba = [
        crate::packed::Rgba8::new(0, 0, 0, 255),
        crate::packed::Rgba8::new(104, 104, 104, 255),
    ];
    let params = DitherParams {
        width: 2,
        height: 1,
        weights: &[0.0, 0.0],
        palette: &palette,
        mode: DitherMode::BlueNoise,
        run_priority: RunPriority::Compression,
        dither_strength: 0.0,
        prev_indices: None,
        precomputed_labs: None,
    };
    let stop = &enough::Unstoppable;
    assert_eq!(dither_image(&rgb, &params, None, stop).unwrap(), [0, 0]);
    assert_eq!(
        dither_image_rgba(&rgba, &params, None, stop).unwrap(),
        [0, 0]
    );
    assert_eq!(
        dither_image_rgba_alpha(&rgba, &params, None, stop).unwrap(),
        [0, 0]
    );
}

#[test]
fn no_dither_produces_valid_indices() {
    let palette = make_test_palette();
    let pixels = make_gradient(64);
    let weights = vec![1.0; 64];
    let params = DitherParams {
        width: 64,
        height: 1,
        weights: &weights,
        palette: &palette,
        mode: DitherMode::None,
        run_priority: RunPriority::Quality,
        dither_strength: 0.5,
        prev_indices: None,
        precomputed_labs: None,
    };
    let indices = dither_image(&pixels, &params, None, &enough::Unstoppable).unwrap();
    assert_eq!(indices.len(), 64);
    for &idx in &indices {
        assert!((idx as usize) < palette.len());
    }
}

#[test]
fn ordered_dither_produces_valid_indices() {
    let palette = make_test_palette();
    let width = 16;
    let height = 16;
    let mut pixels = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            let v = ((x + y) * 255 / (width + height)) as u8;
            pixels.push(crate::packed::Rgb8 { r: v, g: v, b: v });
        }
    }
    let weights = vec![0.5; width * height];
    let params = DitherParams {
        width,
        height,
        weights: &weights,
        palette: &palette,
        mode: DitherMode::Ordered,
        run_priority: RunPriority::Balanced,
        dither_strength: 0.5,
        prev_indices: None,
        precomputed_labs: None,
    };
    let indices = dither_image(&pixels, &params, None, &enough::Unstoppable).unwrap();
    assert_eq!(indices.len(), width * height);
    for &idx in &indices {
        assert!((idx as usize) < palette.len());
    }
}

#[test]
fn adaptive_dither_produces_valid_indices() {
    let palette = make_test_palette();
    let width = 16;
    let height = 16;
    let mut pixels = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            let v = ((x + y) * 255 / (width + height)) as u8;
            pixels.push(crate::packed::Rgb8 { r: v, g: v, b: v });
        }
    }
    let weights = vec![0.5; width * height];
    let params = DitherParams {
        width,
        height,
        weights: &weights,
        palette: &palette,
        mode: DitherMode::Adaptive,
        run_priority: RunPriority::Balanced,
        dither_strength: 0.5,
        prev_indices: None,
        precomputed_labs: None,
    };
    let indices = dither_image(&pixels, &params, None, &enough::Unstoppable).unwrap();
    assert_eq!(indices.len(), width * height);
    for &idx in &indices {
        assert!((idx as usize) < palette.len());
    }
}

#[test]
fn serpentine_ign_phase_matches_ign_threshold() {
    for &(width, height) in &[(1usize, 1usize), (7, 5), (32, 19)] {
        for y in 0..height {
            let forward = y % 2 == 0;
            let mut ign_u = if forward {
                (y as u32).wrapping_mul(blue_noise::IGN_KY)
            } else {
                (y as u32)
                    .wrapping_mul(blue_noise::IGN_KY)
                    .wrapping_add(((width - 1) as u32).wrapping_mul(blue_noise::IGN_KX))
            };
            for x_step in 0..width {
                let x = if forward { x_step } else { width - 1 - x_step };
                let got = blue_noise::ign_from_phase(ign_u);
                let expected = blue_noise::ign_threshold(x, y);
                assert_eq!(
                    got.to_bits(),
                    expected.to_bits(),
                    "phase mismatch at ({x}, {y}) in {width}x{height}"
                );
                ign_u = if forward {
                    ign_u.wrapping_add(blue_noise::IGN_KX)
                } else {
                    ign_u.wrapping_sub(blue_noise::IGN_KX)
                };
            }
        }
    }
}

#[test]
fn ordered_ign_and_fs_ign_produce_valid_indices_across_rgb_and_rgba() {
    let palette = make_test_palette();
    let palette_alpha = Palette::from_centroids_alpha(
        vec![
            srgb_to_oklab(0, 0, 0).with_alpha(1.0),
            srgb_to_oklab(85, 85, 85).with_alpha(0.5),
            srgb_to_oklab(170, 170, 170).with_alpha(1.0),
            srgb_to_oklab(255, 255, 255).with_alpha(0.25),
        ],
        true,
        crate::palette::PaletteSortStrategy::Luminance,
    );
    let width = 16;
    let height = 16;
    let mut rgb = Vec::with_capacity(width * height);
    let mut rgba = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            let v = ((x * 13 + y * 11) % 256) as u8;
            let a = if (x + y) % 11 == 0 {
                0
            } else if (x + y) % 3 == 0 {
                128
            } else {
                255
            };
            rgb.push(crate::packed::Rgb8::new(v, v, v));
            rgba.push(crate::packed::Rgba8::new(v, v, v, a));
        }
    }
    let weights = vec![0.75; width * height];
    let stop = &enough::Unstoppable;

    let run_rgb = |mode: DitherMode, run_priority: RunPriority| {
        let params = DitherParams {
            width,
            height,
            weights: &weights,
            palette: &palette,
            mode,
            run_priority,
            dither_strength: 0.75,
            prev_indices: None,
            precomputed_labs: None,
        };
        let mut acc = MpeAccumulator::new(width, height);
        let indices = dither_image(&rgb, &params, Some(&mut acc), stop).unwrap();
        assert_eq!(indices.len(), width * height);
        for &idx in &indices {
            assert!((idx as usize) < palette.len());
        }
        assert!(acc.finalize().score.is_finite());
        indices
    };

    let bn_rgb = run_rgb(DitherMode::BlueNoise, RunPriority::Quality);
    let ign_rgb = run_rgb(DitherMode::OrderedIgn, RunPriority::Quality);
    let ign_rgb_2 = run_rgb(DitherMode::OrderedIgn, RunPriority::Quality);
    assert_eq!(ign_rgb, ign_rgb_2, "OrderedIgn must be deterministic");
    assert_ne!(ign_rgb, bn_rgb, "OrderedIgn must differ from BlueNoise");

    let fs_rgb = run_rgb(DitherMode::FloydSteinberg, RunPriority::Quality);
    let fs_ign_rgb = run_rgb(DitherMode::FloydSteinbergIgn, RunPriority::Quality);
    let fs_ign_rgb_2 = run_rgb(DitherMode::FloydSteinbergIgn, RunPriority::Quality);
    assert_eq!(
        fs_ign_rgb, fs_ign_rgb_2,
        "FloydSteinbergIgn must be deterministic"
    );
    assert_ne!(
        fs_ign_rgb, fs_rgb,
        "FloydSteinbergIgn must differ from plain FloydSteinberg"
    );

    // Exercise non-Quality run_priority (run_bias > 0) for FS and both new modes too.
    let _ = run_rgb(DitherMode::FloydSteinberg, RunPriority::Compression);
    let _ = run_rgb(DitherMode::OrderedIgn, RunPriority::Compression);
    let _ = run_rgb(DitherMode::FloydSteinbergIgn, RunPriority::Compression);

    // Binary RGBA and full-alpha RGBA (including transparent preservation & MPE).
    let t_idx = palette_alpha.transparent_index().unwrap();
    for mode in [DitherMode::OrderedIgn, DitherMode::FloydSteinbergIgn] {
        for run_priority in [RunPriority::Quality, RunPriority::Balanced] {
            let params = DitherParams {
                width,
                height,
                weights: &weights,
                palette: &palette_alpha,
                mode,
                run_priority,
                dither_strength: 0.75,
                prev_indices: None,
                precomputed_labs: None,
            };
            let mut acc_bin = MpeAccumulator::new(width, height);
            let bin = dither_image_rgba(&rgba, &params, Some(&mut acc_bin), stop).unwrap();
            assert_eq!(bin.len(), width * height);
            assert!(acc_bin.finalize().score.is_finite());

            let mut acc_full = MpeAccumulator::new(width, height);
            let full = dither_image_rgba_alpha(&rgba, &params, Some(&mut acc_full), stop).unwrap();
            assert_eq!(full.len(), width * height);
            assert!(acc_full.finalize().score.is_finite());

            for (px, (&bi, &fi)) in rgba.iter().zip(bin.iter().zip(full.iter())) {
                assert!((bi as usize) < palette_alpha.len());
                assert!((fi as usize) < palette_alpha.len());
                if px.a == 0 {
                    assert_eq!(bi, t_idx);
                    assert_eq!(fi, t_idx);
                }
            }
        }
    }

    // Empty (0x0) and 1x1 edge cases.
    for mode in [DitherMode::OrderedIgn, DitherMode::FloydSteinbergIgn] {
        let empty_params = DitherParams {
            width: 0,
            height: 0,
            weights: &[],
            palette: &palette,
            mode,
            run_priority: RunPriority::Quality,
            dither_strength: 0.75,
            prev_indices: None,
            precomputed_labs: None,
        };
        assert!(
            dither_image(&[], &empty_params, None, stop)
                .unwrap()
                .is_empty()
        );
        assert!(
            dither_image_rgba(&[], &empty_params, None, stop)
                .unwrap()
                .is_empty()
        );
        assert!(
            dither_image_rgba_alpha(&[], &empty_params, None, stop)
                .unwrap()
                .is_empty()
        );

        let one_params = DitherParams {
            width: 1,
            height: 1,
            weights: &[1.0],
            palette: &palette_alpha,
            mode,
            run_priority: RunPriority::Quality,
            dither_strength: 0.75,
            prev_indices: None,
            precomputed_labs: None,
        };
        assert_eq!(
            dither_image(&rgb[..1], &one_params, None, stop)
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            dither_image_rgba(&rgba[..1], &one_params, None, stop)
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            dither_image_rgba_alpha(&rgba[..1], &one_params, None, stop)
                .unwrap()
                .len(),
            1
        );
    }
}

#[test]
fn fs_incoming_error_clamp_caps_3d_and_4d_radius_and_pins_opaque_alpha() {
    let orig = OKLab::new(0.5, 0.05, -0.05);
    // Large 3D error is scaled onto the 0.05 sphere.
    let c3 = clamp_fs_in_err_3ch(orig, 0.3, 0.4, 0.0);
    let d3 = ((c3.l - orig.l).powi(2) + (c3.a - orig.a).powi(2) + (c3.b - orig.b).powi(2)).sqrt();
    assert!((d3 - 0.05).abs() < 1e-5, "3D radius {d3}");

    // Opaque 4D clamp ignores alpha error, pins alpha=1.0, and matches 3D bit-for-bit.
    let (c4_op, a4_op) = clamp_fs_in_err_4ch(orig, 1.0, 0.3, 0.4, 0.0, -0.5, true);
    assert_eq!(c4_op, c3);
    assert_eq!(a4_op, 1.0);

    // Semi-transparent 4D clamp caps combined (L, a, b, alpha) norm to 0.05.
    let (c4_semi, a4_semi) = clamp_fs_in_err_4ch(orig, 0.5, 0.2, 0.2, 0.2, 0.2, false);
    let d4 = ((c4_semi.l - orig.l).powi(2)
        + (c4_semi.a - orig.a).powi(2)
        + (c4_semi.b - orig.b).powi(2)
        + (a4_semi - 0.5).powi(2))
    .sqrt();
    assert!((d4 - 0.05).abs() < 1e-5, "4D radius {d4}");
    assert!((0.0..=1.0).contains(&a4_semi));
}
