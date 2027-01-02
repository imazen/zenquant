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
        DitherMode::OrderedAdaptive,
        DitherMode::OrderedFast,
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
        let check = |result: crate::Result<Vec<u8>>| {
            let Err(error) = result else {
                panic!("missed final chunk in {mode:?}")
            };
            assert!(matches!(
                error.error(),
                crate::QuantizeError::Cancelled(enough::StopReason::TimedOut)
            ));
        };
        check(dither_image(&rgb, &params, None, &Timeout(checks.into())));
        check(dither_image_rgba(
            &rgba,
            &params,
            None,
            &Timeout(checks.into()),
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
    for mode in [
        DitherMode::OrderedIgn,
        DitherMode::FloydSteinbergIgn,
        DitherMode::OrderedAdaptive,
        DitherMode::OrderedFast,
    ] {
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
    for mode in [
        DitherMode::OrderedIgn,
        DitherMode::FloydSteinbergIgn,
        DitherMode::OrderedAdaptive,
        DitherMode::OrderedFast,
    ] {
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

#[test]
fn dither_none_matches_bruteforce_nearest_for_rgb_binary_rgba_and_full_alpha() {
    use crate::palette::PaletteSortStrategy;

    let mut centroids = Vec::new();
    for r in (0..=255).step_by(51) {
        for g in (0..=255).step_by(85) {
            for b in (0..=255).step_by(85) {
                centroids.push(srgb_to_oklab(r, g, b));
            }
        }
    }
    let mut pal_rgb =
        Palette::from_centroids_sorted(centroids.clone(), false, PaletteSortStrategy::Luminance);
    pal_rgb.build_nn_cache();

    let mut pal_bin =
        Palette::from_centroids_sorted(centroids.clone(), true, PaletteSortStrategy::Luminance);
    pal_bin.build_nn_cache();

    let alpha_centroids: Vec<crate::oklab::OKLabA> = centroids
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            let a = if i % 3 == 0 {
                1.0
            } else {
                ((i % 5) as f32 + 1.0) * 0.18
            };
            c.with_alpha(a)
        })
        .collect();
    let pal_alpha =
        Palette::from_centroids_alpha(alpha_centroids, true, PaletteSortStrategy::Luminance);

    let (w, h) = (32, 16);
    let mut state = 0x1234_5678u32;
    let rgb: Vec<crate::packed::Rgb8> = (0..w * h)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            crate::packed::Rgb8::new((state >> 24) as u8, (state >> 16) as u8, (state >> 8) as u8)
        })
        .collect();
    let rgba: Vec<crate::packed::Rgba8> = rgb
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let a = match i % 7 {
                0 => 0,
                1 | 2 => 255,
                k => (k as u8) * 38,
            };
            crate::packed::Rgba8::new(p.r, p.g, p.b, a)
        })
        .collect();
    let weights = vec![1.0f32; w * h];
    let stop = &enough::Unstoppable;

    // 1. RGB with nn_cache built must match exact brute-force OKLab nearest.
    let params_rgb = DitherParams {
        width: w,
        height: h,
        weights: &weights,
        palette: &pal_rgb,
        mode: DitherMode::None,
        run_priority: RunPriority::Quality,
        dither_strength: 0.0,
        prev_indices: None,
        precomputed_labs: None,
    };
    let got_rgb = dither_image(&rgb, &params_rgb, None, stop).unwrap();
    for (i, (&p, &idx)) in rgb.iter().zip(&got_rgb).enumerate() {
        let lab = srgb_to_oklab(p.r, p.g, p.b);
        let best = pal_rgb.nearest(lab);
        let d_got = lab.distance_sq(pal_rgb.entries_oklab()[idx as usize]);
        let d_best = lab.distance_sq(pal_rgb.entries_oklab()[best as usize]);
        assert!(
            d_got <= d_best + 1e-7,
            "RGB pixel {i} non-nearest: got={idx} ({d_got}) best={best} ({d_best})"
        );
    }

    // 2. Binary RGBA with nn_cache built.
    let params_bin = DitherParams {
        palette: &pal_bin,
        ..params_rgb.clone()
    };
    let got_bin = dither_image_rgba(&rgba, &params_bin, None, stop).unwrap();
    let bin_t = pal_bin.transparent_index().unwrap();
    for (i, (&p, &idx)) in rgba.iter().zip(&got_bin).enumerate() {
        if p.a == 0 {
            assert_eq!(idx, bin_t);
        } else {
            let lab = srgb_to_oklab(p.r, p.g, p.b);
            let best = pal_bin.nearest(lab);
            let d_got = lab.distance_sq(pal_bin.entries_oklab()[idx as usize]);
            let d_best = lab.distance_sq(pal_bin.entries_oklab()[best as usize]);
            assert!(
                d_got <= d_best + 1e-7,
                "binary RGBA pixel {i} non-nearest: got={idx} ({d_got}) best={best} ({d_best})"
            );
        }
    }

    // 3. Full-alpha RGBA.
    let params_alpha = DitherParams {
        palette: &pal_alpha,
        ..params_rgb
    };
    let got_alpha = dither_image_rgba_alpha(&rgba, &params_alpha, None, stop).unwrap();
    let alpha_t = pal_alpha.transparent_index().unwrap();
    for (i, (&p, &idx)) in rgba.iter().zip(&got_alpha).enumerate() {
        if p.a == 0 {
            assert_eq!(idx, alpha_t);
        } else {
            let q = srgb_to_oklab(p.r, p.g, p.b).with_alpha(p.a as f32 / 255.0);
            let req_opaque = p.a == 255;
            let mut best_d = f32::INFINITY;
            for (ci, (&el, &er)) in pal_alpha
                .entries_oklab()
                .iter()
                .zip(pal_alpha.entries_rgba())
                .enumerate()
            {
                if ci as u8 == alpha_t || (req_opaque && er[3] != 255) {
                    continue;
                }
                let d = q.distance_sq(el.with_alpha(er[3] as f32 / 255.0));
                if d < best_d {
                    best_d = d;
                }
            }
            let er = pal_alpha.entries_rgba()[idx as usize];
            if req_opaque {
                assert_eq!(er[3], 255);
            }
            let d_got = q.distance_sq(
                pal_alpha.entries_oklab()[idx as usize].with_alpha(er[3] as f32 / 255.0),
            );
            assert!(
                d_got <= best_d + 1e-7,
                "full-alpha pixel {i} non-nearest: got={idx} ({d_got}) best={best_d}"
            );
        }
    }
}

#[test]
fn b2_ordered_projection_never_writes_transparent_index_for_opaque_rgb() {
    use crate::palette::PaletteSortStrategy;

    // Dark palette with a transparent slot at index 0 (stored as OKLab black).
    let centroids = vec![
        srgb_to_oklab(10, 10, 10),
        srgb_to_oklab(28, 24, 22),
        srgb_to_oklab(55, 45, 40),
        srgb_to_oklab(90, 75, 65),
        srgb_to_oklab(135, 115, 100),
        srgb_to_oklab(180, 165, 150),
        srgb_to_oklab(230, 225, 220),
    ];
    let mut pal = Palette::from_centroids_sorted(centroids, true, PaletteSortStrategy::Luminance);
    pal.build_nn_cache();
    let tidx = pal.transparent_index().expect("transparent slot");

    let (w, h) = (128, 128);
    let mut rgb = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let v = ((x + y) / 6).min(45) as u8;
            rgb.push(crate::packed::Rgb8::new(v, v.saturating_sub(2), v / 2));
        }
    }
    let weights = vec![1.0f32; w * h];
    let stop = &enough::Unstoppable;

    for mode in [
        DitherMode::None,
        DitherMode::OrderedIgn,
        DitherMode::BlueNoise,
        DitherMode::FloydSteinberg,
        DitherMode::FloydSteinbergIgn,
        DitherMode::OrderedAdaptive,
        DitherMode::OrderedFast,
        DitherMode::Adaptive,
        DitherMode::Ordered,
    ] {
        for run_priority in [RunPriority::Quality, RunPriority::Compression] {
            let params = DitherParams {
                width: w,
                height: h,
                weights: &weights,
                palette: &pal,
                mode,
                run_priority,
                dither_strength: 1.0,
                prev_indices: None,
                precomputed_labs: None,
            };
            let idx = dither_image(&rgb, &params, None, stop).unwrap();
            let holes = idx.iter().filter(|&&i| i == tidx).count();
            assert_eq!(
                holes, 0,
                "opaque RGB remap wrote {holes} transparent holes in {mode:?} ({run_priority:?})"
            );
        }
    }
}

#[test]
fn h5_equal_luminance_alpha_ramp_does_not_flip_at_midpoint() {
    use crate::palette::PaletteSortStrategy;

    // Pure black drop shadow with equal lightness L=0 and two/three alpha stops.
    let black = srgb_to_oklab(0, 0, 0);
    let centroids = vec![
        black.with_alpha(100.0 / 255.0),
        black.with_alpha(126.0 / 255.0),
        black.with_alpha(152.0 / 255.0),
        black.with_alpha(1.0),
    ];
    let pal = Palette::from_centroids_alpha(centroids, true, PaletteSortStrategy::Luminance);

    let (w, h) = (64, 64);
    let weights = vec![1.0f32; w * h];
    let stop = &enough::Unstoppable;
    let below = vec![crate::packed::Rgba8::new(0, 0, 0, 112); w * h];
    let above = vec![crate::packed::Rgba8::new(0, 0, 0, 114); w * h];

    for mode in [DitherMode::OrderedFast, DitherMode::OrderedAdaptive] {
        let params = DitherParams {
            width: w,
            height: h,
            weights: &weights,
            palette: &pal,
            mode,
            run_priority: RunPriority::Quality,
            dither_strength: 1.0,
            prev_indices: None,
            precomputed_labs: None,
        };
        let i_below = dither_image_rgba_alpha(&below, &params, None, stop).unwrap();
        let i_above = dither_image_rgba_alpha(&above, &params, None, stop).unwrap();
        let changed = i_below
            .iter()
            .zip(&i_above)
            .filter(|&(a, b)| a != b)
            .count();
        let frac = changed as f32 / (w * h) as f32;
        assert!(
            frac < 0.25,
            "{mode:?} flipped {:.1}% of pixels across equal-L alpha midpoint (expected smooth <25%)",
            frac * 100.0
        );
    }
}

#[test]
fn h7_full_alpha_projection_cost_is_non_negative_at_low_alpha() {
    let entries = [
        OKLab::new(0.4, 0.0, 0.0),
        OKLab::new(0.6, 0.0, 0.0),
        OKLab::new(0.4, 0.2, 0.0),
    ];
    let entries_rgba = [[90, 90, 90, 26], [140, 140, 140, 26], [120, 60, 90, 26]];
    let orig = OKLab::new(0.46, 0.0, 0.0);
    let orig_a = 26.0 / 255.0; // ~0.102
    let a0 = entries_rgba[0][3] as f32 / 255.0;
    let w_c = 0.5 * (orig_a + a0);
    let d0 = w_c * (orig.l - entries[0].l).powi(2);
    let lam = 0.25f32;
    let inv_oml = 0.5 / (1.0 - lam);
    let n_idx = [1u8, 2, 0, 0, 0, 0, 0, 0];

    let (best_c1, best_t1, _, best_cost) = adaptive_ordered::select_best_partner_alpha(
        orig,
        orig_a,
        0,
        entries[0],
        a0,
        w_c,
        d0,
        (d0 * 4.0).max(0.055 * 0.055),
        lam,
        inv_oml,
        &n_idx,
        2,
        &entries,
        &entries_rgba,
    );
    assert!(
        best_cost >= 0.0,
        "projected cost must never be negative at low alpha, got {best_cost}"
    );
    assert_eq!(best_c1, 1);
    // Verify against direct scalar evaluation under the same w_c metric.
    let v_l = entries[1].l - entries[0].l;
    let v2 = w_c * v_l * v_l;
    let e0_l = orig.l - entries[0].l;
    let residual = w_c * (e0_l - best_t1 * v_l).powi(2);
    let var_pen = lam * best_t1 * (1.0 - best_t1) * v2;
    assert!((best_cost - (residual + var_pen)).abs() < 1e-7);
}

#[test]
fn h6_fs_ign_run_bias_never_violates_salt_guard() {
    use crate::palette::PaletteSortStrategy;

    // 16-color spread palette with enough contrast to trigger FS+IGN salt guard.
    let mut centroids = Vec::new();
    for r in [10u8, 95, 180, 250] {
        for g in [15u8, 125] {
            for b in [20u8, 220] {
                centroids.push(srgb_to_oklab(r, g, b));
            }
        }
    }
    let mut pal =
        Palette::from_centroids_sorted(centroids.clone(), false, PaletteSortStrategy::Luminance);
    pal.build_nn_cache();

    let (w, h) = (96, 96);
    let mut state = 0x5EED_CAFEu32;
    let mut rgb = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let r = if (x / 8 + y / 8) % 2 == 0 {
                20 + (state >> 26) as u8
            } else {
                210 + (state >> 27) as u8
            };
            let g = ((x * 2 + y) % 256) as u8;
            let b = ((state >> 16) as u8).clamp(30, 225);
            rgb.push(crate::packed::Rgb8::new(r, g, b));
        }
    }
    let weights = vec![0.3f32; w * h];
    let stop = &enough::Unstoppable;

    // Compare run-bias vs no-run-bias: no pixel may violate the salt-guard bound
    // d(orig, chosen) > max(4 * d(orig, nearest_seeded), FS_IGN_SALT_FLOOR_SQ).
    let params = DitherParams {
        width: w,
        height: h,
        weights: &weights,
        palette: &pal,
        mode: DitherMode::FloydSteinbergIgn,
        run_priority: RunPriority::Compression,
        dither_strength: 0.75,
        prev_indices: None,
        precomputed_labs: None,
    };
    let idx = dither_image(&rgb, &params, None, stop).unwrap();
    let entries = pal.entries_oklab();
    let mut violations = 0usize;
    for (&p, &chosen) in rgb.iter().zip(&idx) {
        let orig = srgb_to_oklab(p.r, p.g, p.b);
        let d_chosen = orig.distance_sq(entries[chosen as usize]);
        if d_chosen > FS_IGN_SALT_FLOOR_SQ {
            let best = pal.nearest(orig);
            let d_best = orig.distance_sq(entries[best as usize]);
            if d_chosen > d_best * 4.0 + 1e-6 {
                violations += 1;
            }
        }
    }
    assert_eq!(
        violations, 0,
        "FS+IGN with Compression run bias violated salt guard on {violations} pixels"
    );
}

#[test]
fn m4_ordered_projection_respects_dither_strength() {
    let pal = make_test_palette();
    let (w, h) = (64, 64);
    let rgb = make_gradient(w * h);
    let weights = vec![1.0f32; w * h];
    let stop = &enough::Unstoppable;

    for mode in [DitherMode::OrderedFast, DitherMode::OrderedAdaptive] {
        let run = |strength: f32| {
            let params = DitherParams {
                width: w,
                height: h,
                weights: &weights,
                palette: &pal,
                mode,
                run_priority: RunPriority::Quality,
                dither_strength: strength,
                prev_indices: None,
                precomputed_labs: None,
            };
            dither_image(&rgb, &params, None, stop).unwrap()
        };
        let s0 = run(0.0);
        let s05 = run(0.5);
        let s1 = run(1.0);
        let diff_0_1 = s0.iter().zip(&s1).filter(|&(a, b)| a != b).count();
        let diff_0_05 = s0.iter().zip(&s05).filter(|&(a, b)| a != b).count();
        assert!(
            diff_0_1 > w * h / 10,
            "{mode:?}: strength 1.0 must visibly dither vs 0.0 (diff={diff_0_1})"
        );
        assert!(
            diff_0_05 > 0 && diff_0_05 < diff_0_1,
            "{mode:?}: strength 0.5 should be intermediate (0..0.5={diff_0_05}, 0..1.0={diff_0_1})"
        );
    }
}

#[test]
fn fs_ign_blocks_cross_hue_green_speckles_on_warm_skin() {
    use crate::palette::PaletteSortStrategy;

    // Warm peach skin palette entries plus nearby mint-green background entries
    // (mirrors portrait skin sitting on the boundary of a green backdrop).
    let skin_a = [239u8, 192, 170];
    let skin_b = [226u8, 187, 170];
    let skin_c = [215u8, 168, 146];
    let mint_a = [200u8, 210, 202];
    let mint_b = [207u8, 216, 209];
    let mint_c = [193u8, 199, 184];
    let centroids: Vec<OKLab> = [skin_a, skin_b, skin_c, mint_a, mint_b, mint_c]
        .into_iter()
        .map(|[r, g, b]| srgb_to_oklab(r, g, b))
        .collect();
    let mut pal = Palette::from_centroids_sorted(centroids, false, PaletteSortStrategy::Luminance);
    pal.build_nn_cache();

    // Pale pinkish-warm cheek patch slightly cooler than skin_a/skin_b so
    // unguarded error diffusion accumulates negative `a` error toward mint green.
    let (w, h) = (64, 64);
    let mut rgb = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let r = 228u8.saturating_add((x % 5) as u8);
            let g = 194u8.saturating_add((y % 4) as u8);
            let b = 183u8.saturating_add(((x + y) % 3) as u8);
            rgb.push(crate::packed::Rgb8::new(r, g, b));
        }
    }
    let weights = vec![1.0f32; w * h];
    let stop = &enough::Unstoppable;

    let params_ign = DitherParams {
        width: w,
        height: h,
        weights: &weights,
        palette: &pal,
        mode: DitherMode::FloydSteinbergIgn,
        run_priority: RunPriority::Quality,
        dither_strength: 0.75,
        prev_indices: None,
        precomputed_labs: None,
    };
    let idx_ign = dither_image(&rgb, &params_ign, None, stop).unwrap();
    let entries_rgb = pal.entries_rgba();
    let green_speckles = idx_ign
        .iter()
        .filter(|&&i| {
            let c = entries_rgb[i as usize];
            c[1] > c[0]
        })
        .count();
    assert_eq!(
        green_speckles, 0,
        "FS+IGN must not emit cross-hue green speckles on warm skin (got {green_speckles})"
    );

    // Same check on full-alpha RGBA path.
    let rgba: Vec<crate::packed::Rgba8> = rgb
        .iter()
        .map(|p| crate::packed::Rgba8::new(p.r, p.g, p.b, 255))
        .collect();
    let pal_rgba_centroids: Vec<crate::oklab::OKLabA> =
        [skin_a, skin_b, skin_c, mint_a, mint_b, mint_c]
            .into_iter()
            .map(|[r, g, b]| srgb_to_oklab(r, g, b).with_alpha(1.0))
            .collect();
    let pal_rgba =
        Palette::from_centroids_alpha(pal_rgba_centroids, false, PaletteSortStrategy::Luminance);
    let params_rgba = DitherParams {
        width: w,
        height: h,
        weights: &weights,
        palette: &pal_rgba,
        mode: DitherMode::FloydSteinbergIgn,
        run_priority: RunPriority::Quality,
        dither_strength: 0.75,
        prev_indices: None,
        precomputed_labs: None,
    };
    let idx_rgba = dither_image_rgba_alpha(&rgba, &params_rgba, None, stop).unwrap();
    let entries_rgba = pal_rgba.entries_rgba();
    let green_rgba = idx_rgba
        .iter()
        .filter(|&&i| {
            let c = entries_rgba[i as usize];
            c[1] > c[0]
        })
        .count();
    assert_eq!(
        green_rgba, 0,
        "FS+IGN RGBA must not emit cross-hue green speckles on warm skin (got {green_rgba})"
    );
}

#[test]
fn ordered_projection_attenuates_sharp_edge_ringing_halos() {
    use crate::palette::PaletteSortStrategy;

    // Sharp black polygon on pure white background with a 2 px ringing halo
    // (RGB 253) right outside the polygon border, plus an off-white palette
    // entry (247, 248, 248) that unguarded ordered dithering would scatter
    // onto the white background.
    let centroids: Vec<OKLab> = [
        [10u8, 10, 10],
        [120, 120, 120],
        [235, 226, 233],
        [247, 248, 248],
        [255, 255, 255],
    ]
    .into_iter()
    .map(|[r, g, b]| srgb_to_oklab(r, g, b))
    .collect();
    let mut pal = Palette::from_centroids_sorted(centroids, false, PaletteSortStrategy::Luminance);
    pal.build_nn_cache();

    let (w, h) = (32, 32);
    let mut rgb = vec![crate::packed::Rgb8::new(255, 255, 255); w * h];
    for y in 0..h {
        for x in 0..w {
            if x < 14 {
                rgb[y * w + x] = crate::packed::Rgb8::new(10, 10, 10);
            } else if x == 14 || x == 15 {
                // 1-2 px ringing halo outside the dark polygon edge.
                rgb[y * w + x] = crate::packed::Rgb8::new(253, 253, 253);
            }
        }
    }
    let weights = vec![1.0f32; w * h];
    let stop = &enough::Unstoppable;
    let entries_rgb = pal.entries_rgba();

    for mode in [DitherMode::OrderedAdaptive, DitherMode::OrderedFast] {
        let params = DitherParams {
            width: w,
            height: h,
            weights: &weights,
            palette: &pal,
            mode,
            run_priority: RunPriority::Quality,
            dither_strength: 1.0,
            prev_indices: None,
            precomputed_labs: None,
        };
        let idx = dither_image(&rgb, &params, None, stop).unwrap();
        let mut halo_gray = 0usize;
        for y in 0..h {
            for x in [14usize, 15] {
                if entries_rgb[idx[y * w + x] as usize][0] < 255 {
                    halo_gray += 1;
                }
            }
        }
        assert_eq!(
            halo_gray, 0,
            "{mode:?} emitted {halo_gray} detached gray halo pixels outside sharp polygon edge"
        );
    }
}

#[test]
fn fs_ign_and_ordered_find_exact_nearest_past_16_lut_neighbors() {
    use crate::palette::PaletteSortStrategy;

    // 20 closely spaced mint-green background entries clustered around the
    // 5-bit RGB LUT cell center of [243, 208, 192] (i.e. [244, 212, 196]),
    // pushing the true nearest warm skin highlight [239, 192, 170] past the
    // 16-neighbor NbrBlock of the LUT seed.
    let mut centroids: Vec<OKLab> = Vec::new();
    for i in 0..20u8 {
        let r = 198 + (i % 5) * 3;
        let g = 212 + ((i / 5) % 4) * 3;
        let b = 204 + (i % 4) * 3;
        centroids.push(srgb_to_oklab(r, g, b));
    }
    centroids.push(srgb_to_oklab(239, 192, 170));
    centroids.push(srgb_to_oklab(226, 187, 170));

    let mut pal = Palette::from_centroids_sorted(centroids, false, PaletteSortStrategy::Luminance);
    pal.build_nn_cache();

    let (w, h) = (32, 32);
    let rgb = vec![crate::packed::Rgb8::new(243, 208, 192); w * h];
    let weights = vec![1.0f32; w * h];
    let stop = &enough::Unstoppable;
    let entries_rgb = pal.entries_rgba();

    for mode in [
        DitherMode::FloydSteinbergIgn,
        DitherMode::OrderedAdaptive,
        DitherMode::OrderedFast,
    ] {
        let params = DitherParams {
            width: w,
            height: h,
            weights: &weights,
            palette: &pal,
            mode,
            run_priority: RunPriority::Quality,
            dither_strength: 0.75,
            prev_indices: None,
            precomputed_labs: None,
        };
        let idx = dither_image(&rgb, &params, None, stop).unwrap();
        let mint_dots = idx
            .iter()
            .filter(|&&i| {
                let c = entries_rgb[i as usize];
                c[1] > c[0]
            })
            .count();
        assert_eq!(
            mint_dots, 0,
            "{mode:?} emitted {mint_dots} mint-green nose-tip pixels past 16-neighbor LUT block"
        );
    }
}

#[test]
fn fs_ign_blocks_perp_hue_red_measles_on_warm_cheek() {
    use crate::palette::PaletteSortStrategy;

    // Warm golden-tan cheek palette stops (slightly cooler than source) plus
    // rose/lip-red entries that unguarded FS error diffusion otherwise sprays
    // onto the cheek as magenta-red measles.
    let centroids: Vec<OKLab> = [
        [154u8, 105, 84],
        [176, 117, 89],
        [144, 91, 72],
        [166, 77, 73],
        [204, 99, 93],
        [213, 112, 108],
    ]
    .into_iter()
    .map(|[r, g, b]| srgb_to_oklab(r, g, b))
    .collect();
    let mut pal = Palette::from_centroids_sorted(centroids, false, PaletteSortStrategy::Luminance);
    pal.build_nn_cache();

    let (w, h) = (48, 48);
    let rgb = vec![crate::packed::Rgb8::new(164, 98, 68); w * h];
    let weights = vec![1.0f32; w * h];
    let stop = &enough::Unstoppable;
    let params = DitherParams {
        width: w,
        height: h,
        weights: &weights,
        palette: &pal,
        mode: DitherMode::FloydSteinbergIgn,
        run_priority: RunPriority::Quality,
        dither_strength: 0.75,
        prev_indices: None,
        precomputed_labs: None,
    };
    let idx = dither_image(&rgb, &params, None, stop).unwrap();
    let entries_rgb = pal.entries_rgba();
    let lip_red_dots = idx
        .iter()
        .filter(|&&i| {
            let c = entries_rgb[i as usize];
            c == [166, 77, 73, 255] || c == [204, 99, 93, 255] || c == [213, 112, 108, 255]
        })
        .count();
    assert_eq!(
        lip_red_dots, 0,
        "FS+IGN emitted {lip_red_dots} lip-red measles dots on warm golden-tan cheek"
    );
}
