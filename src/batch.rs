//! Shared multi-frame palette construction and per-frame remapping.

extern crate alloc;
use alloc::vec;
use alloc::vec::Vec;

use whereat::{ResultAtExt, at};

use crate::config::{
    AlphaMode, QuantizeTuning, check_pixel_cap, check_quality_floor, gentle_aq_weights,
    macqueen_samples, resolve_config, validate_prev_indices, validate_quality_settings,
};
use crate::error::{QuantizeError, Result, check_stop};
use crate::view::Raster;
use crate::{
    CANCEL_STRIDE, OptimizeFor, Quality, QuantizeConfig, QuantizeResult, color_space, dither,
    histogram, masking, median_cut, metric, oklab, palette, remap, simd,
};

pub(crate) fn build_palette_core(
    frames: &[impl Raster<crate::packed::Rgb8>],
    config: &QuantizeConfig,
    transform: &color_space::ColorTransform,
    stop: &dyn enough::Stop,
) -> Result<QuantizeResult> {
    let total = validate_palette_frames(frames, config)
        .at()
        .at_str("validate shared palette frames")?;

    let tuning = QuantizeTuning::from_config(config);
    let max_colors = config.max_colors as usize;

    // Fast path: all frames combined have ≤max_colors unique colors
    let all_exact = detect_exact_palette_multi_rgb(frames, max_colors, stop).at()?;
    if let Some(exact_colors) = all_exact {
        let centroids = simd::batch_oklab_with_transform(&exact_colors, transform);
        let mut pal = palette::Palette::from_centroids_sorted_in(
            centroids,
            false,
            tuning.sort_strategy,
            transform.clone(),
        );
        pal.build_nn_cache();
        return Ok(QuantizeResult {
            palette: pal,
            indices: Vec::new(),
            mpe_result: None,
        });
    }

    let use_masking = matches!(config.quality, Quality::Balanced | Quality::Best);
    let kmeans_iters: usize = match config.quality {
        Quality::Best => 8,
        Quality::Balanced => 2,
        Quality::Fast => 0,
    };
    let quality_first =
        config.optimize_for == OptimizeFor::Quality && config.target_ssim2.is_none();

    // Build merged histogram from all frames
    let mut merged_hist: Vec<(oklab::OKLab, f32)> = Vec::new();
    let retained = if kmeans_iters > 0 { total } else { 0 };
    let mut all_pixels = Vec::with_capacity(if quality_first { 0 } else { retained });
    let mut all_labs = Vec::with_capacity(retained);
    let mut all_weights = Vec::with_capacity(retained);

    for frame in frames {
        check_stop(stop)?;
        if quality_first || kmeans_iters == 0 {
            all_pixels.clear();
            all_pixels.reserve(frame.width() * frame.height());
        }
        let start = all_pixels.len();
        append_frame(&mut all_pixels, frame, stop).at()?;
        let pixels = &all_pixels[start..];
        let w = frame.width();
        let h = frame.height();

        let labs = simd::batch_oklab_with_transform_and_stop(pixels, transform, stop).at()?;
        let weights = if use_masking {
            let aq =
                masking::compute_masking_weights_from_labs_with_stop(&labs, w, h, stop).at()?;
            if quality_first {
                gentle_aq_weights(&aq)
            } else {
                aq
            }
        } else {
            vec![1.0f32; pixels.len()]
        };

        let (hist, _) =
            histogram::build_histogram_from_labs_with_stop(&labs, &weights, max_colors, stop)
                .at()?;
        merged_hist.extend_from_slice(&hist);

        if kmeans_iters > 0 {
            append_samples(&mut all_labs, &labs, stop).at()?;
            append_samples(&mut all_weights, &weights, stop).at()?;
        }
    }

    let mut pal = if quality_first {
        let mut centroids =
            median_cut::wu_quantize_with_stop(merged_hist, max_colors, true, stop).at()?;
        if kmeans_iters > 0 {
            let samples = macqueen_samples(config, config.quality);
            centroids = median_cut::refine_macqueen_from_labs(
                centroids,
                &all_labs,
                &all_weights,
                samples,
                stop,
            )
            .at()?;
        }
        palette::Palette::from_centroids_sorted_in(
            centroids,
            false,
            tuning.sort_strategy,
            transform.clone(),
        )
    } else {
        // Farthest-point seeding on merged histogram
        let mut centroids =
            median_cut::farthest_point_quantize(merged_hist, max_colors, stop).at()?;

        // K-means refinement against all pixels (reusing precomputed OKLab)
        if kmeans_iters > 0 {
            centroids = median_cut::refine_against_pixels_from_labs_in(
                centroids,
                &all_pixels,
                &all_labs,
                &all_weights,
                kmeans_iters,
                config.kmeans_sample_cap,
                transform,
                stop,
            )
            .at()?;
        }

        palette::Palette::from_centroids_sorted_in(
            centroids,
            false,
            tuning.sort_strategy,
            transform.clone(),
        )
    };
    pal.build_nn_cache();

    // Releasing the combined buffers can take longer than a conversion batch.
    check_stop(stop)?;
    drop(all_labs);
    check_stop(stop)?;
    drop(all_pixels);
    drop(all_weights);
    check_stop(stop)?;

    Ok(QuantizeResult {
        palette: pal,
        indices: Vec::new(),
        mpe_result: None,
    })
}

pub(crate) fn build_palette_rgba_core(
    frames: &[impl Raster<crate::packed::Rgba8>],
    config: &QuantizeConfig,
    transform: &color_space::ColorTransform,
    stop: &dyn enough::Stop,
) -> Result<QuantizeResult> {
    let total = validate_palette_frames(frames, config)
        .at()
        .at_str("validate shared palette frames")?;

    let tuning = QuantizeTuning::from_config(config);
    let max_colors = config.max_colors as usize;

    // Fast path: all frames combined have ≤max_colors unique colors
    let all_exact = detect_exact_palette_multi_rgba(frames, max_colors, stop).at()?;
    if let Some((exact_colors, has_transparent)) = all_exact {
        if tuning.alpha_mode == AlphaMode::Full {
            let rgb_colors: Vec<crate::packed::Rgb8> = exact_colors
                .iter()
                .map(|c| crate::packed::Rgb8::new(c.r, c.g, c.b))
                .collect();
            let labs = simd::batch_oklab_with_transform(&rgb_colors, transform);
            let centroids: Vec<oklab::OKLabA> = labs
                .into_iter()
                .zip(exact_colors.iter())
                .map(|(lab, c)| lab.with_alpha(c.a as f32 / 255.0))
                .collect();
            let mut pal = palette::Palette::from_centroids_alpha_in(
                centroids,
                has_transparent,
                tuning.sort_strategy,
                transform.clone(),
            );
            pal.build_nn_cache();
            return Ok(QuantizeResult {
                palette: pal,
                indices: Vec::new(),
                mpe_result: None,
            });
        } else {
            let rgb_colors: Vec<crate::packed::Rgb8> = exact_colors
                .iter()
                .map(|c| crate::packed::Rgb8::new(c.r, c.g, c.b))
                .collect();
            let centroids = simd::batch_oklab_with_transform(&rgb_colors, transform);
            let mut pal = palette::Palette::from_centroids_sorted_in(
                centroids,
                has_transparent,
                tuning.sort_strategy,
                transform.clone(),
            );
            pal.build_nn_cache();
            return Ok(QuantizeResult {
                palette: pal,
                indices: Vec::new(),
                mpe_result: None,
            });
        }
    }

    let use_masking = matches!(config.quality, Quality::Balanced | Quality::Best);
    let kmeans_iters: usize = match config.quality {
        Quality::Best => 8,
        Quality::Balanced => 2,
        Quality::Fast => 0,
    };
    let quality_first =
        config.optimize_for == OptimizeFor::Quality && config.target_ssim2.is_none();

    let mut all_pixels = Vec::with_capacity(total);
    let mut all_labs = Vec::with_capacity(total);
    let mut all_weights = Vec::with_capacity(total);

    // Collect pixels and weights from all frames (masking is per-frame/spatial)
    for frame in frames {
        check_stop(stop)?;
        let start = all_pixels.len();
        append_frame(&mut all_pixels, frame, stop).at()?;
        let pixels = &all_pixels[start..];
        let w = frame.width();
        let h = frame.height();

        let labs = simd::batch_oklab_with_transform_and_stop(pixels, transform, stop).at()?;
        let weights = if use_masking {
            let aq =
                masking::compute_masking_weights_from_labs_with_stop(&labs, w, h, stop).at()?;
            if quality_first {
                gentle_aq_weights(&aq)
            } else {
                aq
            }
        } else {
            vec![1.0f32; pixels.len()]
        };

        append_samples(&mut all_labs, &labs, stop).at()?;
        append_samples(&mut all_weights, &weights, stop).at()?;
    }

    let pal = if tuning.alpha_mode == AlphaMode::Full {
        // Full alpha: 4D OKLabA histogram and median cut
        let (merged_hist, has_transparent) =
            histogram::build_histogram_alpha_from_labs(&all_pixels, &all_labs, &all_weights, stop)
                .at()?;
        let colors = max_colors - usize::from(has_transparent);
        let mut centroids = median_cut::wu_quantize_alpha(merged_hist, colors, true, stop).at()?;

        if kmeans_iters > 0 {
            if quality_first {
                let samples = macqueen_samples(config, config.quality);
                centroids = median_cut::refine_macqueen_alpha_from_labs(
                    centroids,
                    &all_pixels,
                    &all_labs,
                    &all_weights,
                    samples,
                    stop,
                )
                .at()?;
            } else {
                centroids = median_cut::refine_against_pixels_alpha_from_labs(
                    centroids,
                    &all_pixels,
                    &all_labs,
                    &all_weights,
                    kmeans_iters,
                    config.kmeans_sample_cap,
                    stop,
                )
                .at()?;
            }
        }

        let mut p = palette::Palette::from_centroids_alpha_in(
            centroids,
            has_transparent,
            tuning.sort_strategy,
            transform.clone(),
        );
        p.build_nn_cache();
        p
    } else {
        // Binary alpha: 3D OKLab histogram, transparent pixels excluded
        let (merged_hist, has_transparent) = histogram::build_histogram_rgba_from_labs_with_stop(
            &all_pixels,
            &all_labs,
            &all_weights,
            stop,
        )
        .at()?;

        let opaque_colors = if has_transparent {
            max_colors.saturating_sub(1)
        } else {
            max_colors
        };

        let mut p = if quality_first {
            let mut centroids =
                median_cut::wu_quantize_with_stop(merged_hist, opaque_colors, true, stop).at()?;
            if kmeans_iters > 0 {
                let samples = macqueen_samples(config, config.quality);
                centroids = median_cut::refine_macqueen_rgba_from_labs(
                    centroids,
                    &all_pixels,
                    &all_labs,
                    &all_weights,
                    samples,
                    stop,
                )
                .at()?;
            }
            palette::Palette::from_centroids_sorted_in(
                centroids,
                has_transparent,
                tuning.sort_strategy,
                transform.clone(),
            )
        } else {
            let mut centroids =
                median_cut::farthest_point_quantize(merged_hist, opaque_colors, stop).at()?;

            if kmeans_iters > 0 {
                centroids = median_cut::refine_against_pixels_rgba_from_labs_in(
                    centroids,
                    &all_pixels,
                    &all_labs,
                    &all_weights,
                    kmeans_iters,
                    config.kmeans_sample_cap,
                    transform,
                    stop,
                )
                .at()?;
            }

            palette::Palette::from_centroids_sorted_in(
                centroids,
                has_transparent,
                tuning.sort_strategy,
                transform.clone(),
            )
        };
        p.build_nn_cache();
        p
    };

    // Releasing the combined buffers can take longer than a conversion batch.
    check_stop(stop)?;
    drop(all_labs);
    check_stop(stop)?;
    drop(all_pixels);
    drop(all_weights);
    check_stop(stop)?;

    Ok(QuantizeResult {
        palette: pal,
        indices: Vec::new(),
        mpe_result: None,
    })
}

// Reserve the validated total once. Growing these buffers between frames
// can otherwise copy the entire animation without a cancellation check.
pub(crate) fn append_samples<T: Copy>(
    dst: &mut Vec<T>,
    samples: &[T],
    stop: &dyn enough::Stop,
) -> Result<()> {
    if let Some(stop) = stop.live() {
        for chunk in samples.chunks(CANCEL_STRIDE) {
            check_stop(stop)?;
            dst.extend_from_slice(chunk);
        }
    } else {
        dst.extend_from_slice(samples);
    }
    Ok(())
}

pub(crate) fn append_frame<T: Copy + 'static>(
    dst: &mut Vec<T>,
    frame: &impl Raster<T>,
    stop: &dyn enough::Stop,
) -> Result<()> {
    let count = frame.width() * frame.height();
    if let Some(packed) = frame.packed() {
        return append_samples(dst, packed, stop).at();
    }

    // Skip row padding even when a batch spans many short rows.
    let mut pixels = frame.pixels();
    for start in (0..count).step_by(CANCEL_STRIDE) {
        check_stop(stop)?;
        dst.extend(pixels.by_ref().take((count - start).min(CANCEL_STRIDE)));
    }
    Ok(())
}

fn validate_palette_frames<T: Copy + 'static>(
    frames: &[impl Raster<T>],
    config: &QuantizeConfig,
) -> Result<usize> {
    if frames.is_empty() {
        return Err(at!(QuantizeError::ZeroDimension));
    }
    // The per-frame pixels are concatenated into one `all_pixels` buffer, so the
    // scratch allocations scale with the *total* across frames, not the largest
    // frame — cap the sum.
    let mut total_pixels = 0usize;
    for frame in frames {
        if frame.width() == 0 || frame.height() == 0 {
            return Err(at!(QuantizeError::ZeroDimension));
        }
        let frame_pixels = frame.width().checked_mul(frame.height()).ok_or_else(|| {
            at!(QuantizeError::DimensionOverflow {
                width: frame.width(),
                height: frame.height(),
            })
        })?;
        total_pixels = total_pixels.checked_add(frame_pixels).ok_or_else(|| {
            at!(QuantizeError::DimensionOverflow {
                width: frame.width(),
                height: frame.height(),
            })
        })?;
    }
    if config.max_colors < 2 || config.max_colors > 256 {
        return Err(at!(QuantizeError::InvalidMaxColors(config.max_colors)));
    }
    check_pixel_cap(total_pixels, config).at()?;

    for (index, frame) in frames.iter().enumerate() {
        frame.validate_layout(index)?;
    }
    Ok(total_pixels)
}

/// Internal: remap RGB pixels against an existing palette.
pub(crate) fn remap_rgb_impl(
    source_palette: &palette::Palette,
    pixels: &[crate::packed::Rgb8],
    width: usize,
    height: usize,
    config: &QuantizeConfig,
    prev_indices: Option<&[u8]>,
    stop: &dyn enough::Stop,
) -> Result<QuantizeResult> {
    if width == 0 || height == 0 {
        return Err(at!(QuantizeError::ZeroDimension));
    }
    let expected = width
        .checked_mul(height)
        .ok_or_else(|| at!(QuantizeError::DimensionOverflow { width, height }))?;
    // Checked on the declared dimensions, before the buffer-length check: an
    // out-of-policy frame size is rejected without reasoning about a buffer
    // that large in the first place.
    check_pixel_cap(expected, config).at()?;
    if pixels.len() != expected {
        return Err(at!(QuantizeError::DimensionMismatch {
            len: pixels.len(),
            width,
            height,
        }));
    }
    if let Some(prev) = prev_indices {
        validate_prev_indices(prev, expected, source_palette.len()).at()?;
    }

    validate_quality_settings(config).at()?;
    check_stop(stop)?;
    // A transparent-only palette has no valid seed for color search.
    // Reject visible input instead of indexing beyond its sole entry or
    // silently replacing visible pixels with transparency.
    if source_palette
        .entries_rgba()
        .iter()
        .all(|entry| entry[3] == 0)
    {
        return Err(at!(QuantizeError::NoVisibleColors));
    }

    let (effective_config, tuning, needs_metric, quality_first) = resolve_config(config);
    let effective_quality = effective_config.quality;
    let effective_run_priority = effective_config.run_priority;

    let mut pal = source_palette.clone();
    if !pal.has_nn_cache() {
        pal.build_nn_cache();
    }

    let use_masking = matches!(effective_quality, Quality::Balanced | Quality::Best);
    let use_viterbi = matches!(effective_quality, Quality::Best);

    let run_lambda = if use_masking {
        config
            .viterbi_lambda
            .unwrap_or(match effective_run_priority {
                remap::RunPriority::Quality => 0.0,
                remap::RunPriority::Balanced => 0.01,
                remap::RunPriority::Compression => 0.02,
            })
            * tuning.viterbi_lambda_scale
    } else {
        config.viterbi_lambda.unwrap_or(0.0)
    };

    // Compute OKLab once — shared across masking, dither, viterbi
    let labs = simd::batch_oklab_with_transform_and_stop(pixels, pal.transform(), stop).at()?;

    let need_weights = !(quality_first
        && !needs_metric
        && matches!(
            effective_config.resolved_dither_mode(),
            dither::DitherMode::FloydSteinberg | dither::DitherMode::FloydSteinbergIgn
        )
        && run_lambda == 0.0);
    let weights = if need_weights {
        if use_masking {
            masking::compute_masking_weights_from_labs_with_stop(&labs, width, height, stop).at()?
        } else {
            vec![1.0f32; pixels.len()]
        }
    } else {
        Vec::new()
    };

    let dither_params = dither::DitherParams {
        width,
        height,
        weights: &weights,
        palette: &pal,
        mode: effective_config.resolved_dither_mode(),
        run_priority: effective_run_priority,
        dither_strength: tuning.dither_strength,
        prev_indices,
        precomputed_labs: Some(&labs),
    };
    let mut indices = dither::dither_image(pixels, &dither_params, None, stop).at()?;

    if run_lambda > 0.0 {
        if use_viterbi {
            remap::viterbi_refine_with_labs(
                pixels,
                &labs,
                width,
                height,
                &weights,
                &pal,
                &mut indices,
                run_lambda,
                stop,
            )
            .at()?;
        } else {
            remap::run_extend_refine_with_labs(
                &labs,
                width,
                height,
                &weights,
                &pal,
                &mut indices,
                run_lambda,
                stop,
            )
            .at()?;
        }
    }

    // Compute MPE quality metric if requested
    let mpe_result = if needs_metric {
        #[cfg(feature = "color-spaces")]
        let non_srgb = !pal.transform().is_srgb();
        #[cfg(not(feature = "color-spaces"))]
        let non_srgb = false;

        if non_srgb {
            let mpe_weights;
            let w_slice: &[f32] = if use_masking {
                &weights
            } else {
                mpe_weights = masking::compute_masking_weights_from_labs_with_stop(
                    &labs, width, height, stop,
                )
                .at()?;
                &mpe_weights
            };
            Some(
                metric::compute_rgb_from_labs(
                    &labs,
                    pal.entries_oklab(),
                    &indices,
                    width,
                    height,
                    w_slice,
                    stop,
                )
                .at()
                .at_str("measure RGB remap quality")?,
            )
        } else {
            Some(
                metric::compute_mpe_with_stop(
                    pixels,
                    pal.entries(),
                    &indices,
                    width,
                    height,
                    if use_masking { Some(&weights) } else { None },
                    stop,
                )
                .at()
                .at_str("measure RGB remap quality")?,
            )
        }
    } else {
        None
    };

    check_stop(stop)?;

    check_quality_floor(config, mpe_result.as_ref())
        .at()
        .at_str("check remap quality floor")?;

    Ok(QuantizeResult {
        palette: pal,
        indices,
        mpe_result,
    })
}

/// Internal: remap RGBA pixels against an existing palette.
pub(crate) fn remap_rgba_impl(
    source_palette: &palette::Palette,
    pixels: &[crate::packed::Rgba8],
    width: usize,
    height: usize,
    config: &QuantizeConfig,
    prev_indices: Option<&[u8]>,
    stop: &dyn enough::Stop,
) -> Result<QuantizeResult> {
    if width == 0 || height == 0 {
        return Err(at!(QuantizeError::ZeroDimension));
    }
    let expected = width
        .checked_mul(height)
        .ok_or_else(|| at!(QuantizeError::DimensionOverflow { width, height }))?;
    // Checked on the declared dimensions, before the buffer-length check: an
    // out-of-policy frame size is rejected without reasoning about a buffer
    // that large in the first place.
    check_pixel_cap(expected, config).at()?;
    if pixels.len() != expected {
        return Err(at!(QuantizeError::DimensionMismatch {
            len: pixels.len(),
            width,
            height,
        }));
    }
    if let Some(prev) = prev_indices {
        validate_prev_indices(prev, expected, source_palette.len()).at()?;
    }

    validate_quality_settings(config).at()?;
    check_stop(stop)?;
    let unsupported_alpha = if source_palette.transparent_index().is_none() {
        Some((false, QuantizeError::NoTransparentColor))
    } else if source_palette.len() == 1 {
        Some((true, QuantizeError::NoVisibleColors))
    } else {
        None
    };
    if let Some((visible, error)) = unsupported_alpha {
        for chunk in pixels.chunks(CANCEL_STRIDE) {
            if chunk.iter().any(|p| (p.a != 0) == visible) {
                return Err(at!(error));
            }
            check_stop(stop)?;
        }
    }

    let (effective_config, tuning, needs_metric, quality_first) = resolve_config(config);
    let effective_quality = effective_config.quality;
    let effective_run_priority = effective_config.run_priority;

    let mut pal = source_palette.clone();
    if !pal.has_nn_cache() {
        pal.build_nn_cache();
    }

    let use_masking = matches!(effective_quality, Quality::Balanced | Quality::Best);
    let use_viterbi = matches!(effective_quality, Quality::Best);

    let run_lambda = if use_masking {
        config
            .viterbi_lambda
            .unwrap_or(match effective_run_priority {
                remap::RunPriority::Quality => 0.0,
                remap::RunPriority::Balanced => 0.01,
                remap::RunPriority::Compression => 0.02,
            })
            * tuning.viterbi_lambda_scale
    } else {
        config.viterbi_lambda.unwrap_or(0.0)
    };

    // Compute OKLab once from RGB channels — shared across masking, dither, viterbi
    let labs = simd::batch_oklab_with_transform_and_stop(pixels, pal.transform(), stop).at()?;

    let need_weights = !(quality_first
        && !needs_metric
        && matches!(
            effective_config.resolved_dither_mode(),
            dither::DitherMode::FloydSteinberg | dither::DitherMode::FloydSteinbergIgn
        )
        && run_lambda == 0.0);
    let weights = if need_weights {
        if use_masking {
            masking::compute_masking_weights_from_labs_with_stop(&labs, width, height, stop).at()?
        } else {
            vec![1.0f32; pixels.len()]
        }
    } else {
        Vec::new()
    };

    // Detect alpha mode from the palette: if any entry has alpha between 1-254,
    // the palette was built with full alpha quantization.
    let has_full_alpha = pal.entries_rgba().iter().any(|e| e[3] > 0 && e[3] < 255);

    let dither_params = dither::DitherParams {
        width,
        height,
        weights: &weights,
        palette: &pal,
        mode: effective_config.resolved_dither_mode(),
        run_priority: effective_run_priority,
        dither_strength: tuning.dither_strength,
        prev_indices,
        precomputed_labs: Some(&labs),
    };
    let mut indices = if has_full_alpha {
        dither::dither_image_rgba_alpha(pixels, &dither_params, None, stop).at()?
    } else {
        dither::dither_image_rgba(pixels, &dither_params, None, stop).at()?
    };

    if run_lambda > 0.0 {
        if use_viterbi {
            remap::viterbi_refine_rgba_with_labs(
                pixels,
                &labs,
                width,
                height,
                &weights,
                &pal,
                &mut indices,
                run_lambda,
                stop,
            )
            .at()?;
        } else {
            remap::run_extend_refine_rgba_with_labs(
                pixels,
                &labs,
                width,
                height,
                &weights,
                &pal,
                &mut indices,
                run_lambda,
                stop,
            )
            .at()?;
        }
    }

    // Compute MPE quality metric if requested
    let mpe_result = if needs_metric {
        Some(
            metric::compute_mpe_rgba_with_transform_and_stop(
                pixels,
                pal.entries_rgba(),
                &indices,
                width,
                height,
                None,
                pal.transform(),
                stop,
            )
            .at()
            .at_str("measure RGBA remap quality")?,
        )
    } else {
        None
    };

    check_stop(stop)?;

    check_quality_floor(config, mpe_result.as_ref())
        .at()
        .at_str("check remap quality floor")?;

    Ok(QuantizeResult {
        palette: pal,
        indices,
        mpe_result,
    })
}

/// Detect if all RGB frames combined have ≤max_colors unique colors.
pub(crate) fn detect_exact_palette_multi_rgb(
    frames: &[impl Raster<crate::packed::Rgb8>],
    max_colors: usize,
    stop: &dyn enough::Stop,
) -> Result<Option<Vec<crate::packed::Rgb8>>> {
    let mut seen = alloc::collections::BTreeSet::new();
    for frame in frames {
        let mut pixels = frame.pixels();
        let count = frame.width() * frame.height();
        for start in (0..count).step_by(CANCEL_STRIDE) {
            check_stop(stop)?;
            for p in pixels.by_ref().take((count - start).min(CANCEL_STRIDE)) {
                let key = (p.r as u32) << 16 | (p.g as u32) << 8 | p.b as u32;
                seen.insert(key);
                if seen.len() > max_colors {
                    return Ok(None);
                }
            }
        }
    }
    Ok(Some(
        seen.into_iter()
            .map(|k| crate::packed::Rgb8 {
                r: (k >> 16) as u8,
                g: (k >> 8) as u8,
                b: k as u8,
            })
            .collect(),
    ))
}

/// Detect if all RGBA frames combined have ≤max_colors unique opaque colors.
/// Returns the palette and whether any fully-transparent pixels exist.
pub(crate) fn detect_exact_palette_multi_rgba(
    frames: &[impl Raster<crate::packed::Rgba8>],
    max_colors: usize,
    stop: &dyn enough::Stop,
) -> Result<Option<histogram::RgbaExactPalette>> {
    let mut seen = alloc::collections::BTreeSet::new();
    let mut has_transparent = false;
    for frame in frames {
        let mut pixels = frame.pixels();
        let count = frame.width() * frame.height();
        for start in (0..count).step_by(CANCEL_STRIDE) {
            check_stop(stop)?;
            for p in pixels.by_ref().take((count - start).min(CANCEL_STRIDE)) {
                if p.a == 0 {
                    has_transparent = true;
                    if seen.len() + 1 > max_colors {
                        return Ok(None);
                    }
                    continue;
                }
                let key = (p.r as u32) << 24 | (p.g as u32) << 16 | (p.b as u32) << 8 | p.a as u32;
                seen.insert(key);
                if seen.len() + usize::from(has_transparent) > max_colors {
                    return Ok(None);
                }
            }
        }
    }
    let colors = seen
        .into_iter()
        .map(|k| crate::packed::Rgba8 {
            r: (k >> 24) as u8,
            g: (k >> 16) as u8,
            b: (k >> 8) as u8,
            a: k as u8,
        })
        .collect();
    Ok(Some((colors, has_transparent)))
}
