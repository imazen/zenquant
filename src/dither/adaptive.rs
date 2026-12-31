extern crate alloc;
use alloc::vec;
use alloc::vec::Vec;
use whereat::ResultAtExt;

use super::dither_map::compute_dither_map_row;
use super::{
    DitherMode, DitherParams, RowPoll, diffuse_err_3ch, diffuse_err_4ch, load_oklab_row,
    load_oklaba_row,
};
use crate::metric::MpeAccumulator;
use crate::oklab::OKLab;
use crate::palette::Palette;

pub(super) fn dither_image_adaptive(
    pixels: &[crate::packed::Rgb8],
    params: &DitherParams<'_>,
    mpe_acc: Option<&mut MpeAccumulator>,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<u8>> {
    let DitherParams {
        palette,
        mode,
        run_priority,
        dither_strength,
        precomputed_labs,
        ..
    } = *params;
    let run_bias = run_priority.bias();
    let linear = mode == DitherMode::Linear;

    let owned_labs;
    let labs: &[OKLab] = if let Some(labs) = precomputed_labs {
        labs
    } else {
        owned_labs =
            crate::simd::batch_oklab_with_transform_and_stop(pixels, palette.transform(), stop)
                .at()?;
        &owned_labs
    };

    let mut indices = vec![0u8; pixels.len()];
    let use_fallback = !linear && dither_strength > 0.4;
    let use_damping = !linear && dither_strength > 0.3;
    let max_err_sq = 0.005 * dither_strength;
    let adaptive = matches!(
        mode,
        DitherMode::Adaptive | DitherMode::SierraLite | DitherMode::Linear
    );
    let use_sierra = mode == DitherMode::SierraLite;

    archmage::attuned!(
        dither_image_rows_tier(
            pixels,
            labs,
            &mut indices,
            params,
            run_bias,
            linear,
            use_fallback,
            use_damping,
            max_err_sq,
            adaptive,
            use_sierra,
            mpe_acc,
            stop
        ),
        [_v3, _neon, _wasm128, _scalar]
    )?;

    Ok(indices)
}

/// Register-carried serpentine Adaptive Floyd-Steinberg (`SIERRA = false`) or
/// Sierra Lite (`SIERRA = true`) loop for the common RGB calls (cached palette,
/// no temporal lock, no inline MPE, non-linear).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn dither_adaptive_fast_rows<
    T: magetypes::simd::backends::F32x8Convert,
    const SIERRA: bool,
    const RUN_BIAS: bool,
>(
    token: T,
    pixels: &[crate::packed::Rgb8],
    labs: &[OKLab],
    weights: &[f32],
    palette: &Palette,
    width: usize,
    height: usize,
    run_bias: f32,
    dither_strength: f32,
    use_fallback: bool,
    use_damping: bool,
    max_err_sq: f32,
    indices: &mut [u8],
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    let entries = palette.entries_oklab();
    let half_min_sep = palette.half_min_sep_sq();
    let mut cur_err = vec![[0.0f32; 3]; width];
    let mut next_err = vec![[0.0f32; 3]; width];
    let mut dither_map_row = vec![1.0f32; width];
    let mut poll = RowPoll::new(width, stop);

    for y in 0..height {
        poll.check(y, stop)?;
        compute_dither_map_row(token, labs, width, height, y, &mut dither_map_row);

        let row_start = y * width;
        let row_px = &pixels[row_start..row_start + width];
        let row_labs = &labs[row_start..row_start + width];
        let row_w = &weights[row_start..row_start + width];
        let row_idx = &mut indices[row_start..row_start + width];
        let has_next = y + 1 < height;

        let mut carry_l = 0.0f32;
        let mut carry_a = 0.0f32;
        let mut carry_b = 0.0f32;
        let mut nr_prev_l = 0.0f32;
        let mut nr_prev_a = 0.0f32;
        let mut nr_prev_b = 0.0f32;
        let mut nr_curr_l = 0.0f32;
        let mut nr_curr_a = 0.0f32;
        let mut nr_curr_b = 0.0f32;
        let mut prev_index: Option<u8> = None;

        macro_rules! process_pixel {
            ($x:expr) => {{
                let x = $x;
                let orig_lab = row_labs[x];
                let ce = cur_err[x];
                let w_in = row_w[x];
                let cur_l = (orig_lab.l + (ce[0] + carry_l) * w_in).clamp(-0.05, 1.05);
                let cur_a = (orig_lab.a + (ce[1] + carry_a) * w_in).clamp(-0.55, 0.55);
                let cur_b = (orig_lab.b + (ce[2] + carry_b) * w_in).clamp(-0.55, 0.55);
                let current = OKLab::new(cur_l, cur_a, cur_b);

                let p = row_px[x];
                let seed = palette.nearest_cached(p.r, p.g, p.b);
                let (dithered_best, dithered_dist) =
                    crate::simd::nearest_seeded_oklab_fallback_simd(token, palette, current, seed);

                let (best, best_dist) = if use_fallback {
                    let d_dithered = orig_lab.distance_sq(entries[dithered_best as usize]);
                    if d_dithered < half_min_sep[dithered_best as usize] {
                        (dithered_best, dithered_dist)
                    } else {
                        let (undithered_best, d_undithered) =
                            crate::simd::nearest_seeded_simd(token, palette, orig_lab, seed);
                        if dithered_best == undithered_best || d_dithered <= d_undithered * 4.0 {
                            (dithered_best, dithered_dist)
                        } else if RUN_BIAS {
                            (
                                undithered_best,
                                current.distance_sq(entries[undithered_best as usize]),
                            )
                        } else {
                            (undithered_best, 0.0)
                        }
                    }
                } else {
                    (dithered_best, dithered_dist)
                };

                let chosen = if RUN_BIAS {
                    let threshold = run_bias * best_dist * 2.0 * (1.1 - w_in);
                    let mut alt_idx = best;
                    if let Some(prev) = prev_index {
                        let d = current.distance_sq(entries[prev as usize]);
                        if d < best_dist + threshold && d < best_dist {
                            alt_idx = prev;
                        }
                    }
                    prev_index = Some(alt_idx);
                    alt_idx
                } else {
                    best
                };

                row_idx[x] = chosen;
                let chosen_lab = entries[chosen as usize];
                let scale = dither_strength * dither_map_row[x];
                let mut err_l = (cur_l - chosen_lab.l) * scale;
                let mut err_a = (cur_a - chosen_lab.a) * scale;
                let mut err_b = (cur_b - chosen_lab.b) * scale;

                if use_damping {
                    let err_mag = err_l * err_l + err_a * err_a + err_b * err_b;
                    if err_mag > max_err_sq {
                        err_l *= 0.75;
                        err_a *= 0.75;
                        err_b *= 0.75;
                    }
                }

                let w_right = if SIERRA { 0.5 } else { 7.0 / 16.0 };
                carry_l = err_l * w_right;
                carry_a = err_a * w_right;
                carry_b = err_b * w_right;
                (err_l, err_a, err_b)
            }};
        }

        if y % 2 == 0 {
            for x in 0..width {
                RowPoll::check_step(x, stop)?;
                let (err_l, err_a, err_b) = process_pixel!(x);
                if has_next {
                    if SIERRA {
                        let q_l = err_l * 0.25;
                        let q_a = err_a * 0.25;
                        let q_b = err_b * 0.25;
                        if x > 0 {
                            next_err[x - 1] = [nr_prev_l + q_l, nr_prev_a + q_a, nr_prev_b + q_b];
                        }
                        nr_prev_l = q_l;
                        nr_prev_a = q_a;
                        nr_prev_b = q_b;
                    } else {
                        if x > 0 {
                            next_err[x - 1] = [
                                nr_prev_l + err_l * (3.0 / 16.0),
                                nr_prev_a + err_a * (3.0 / 16.0),
                                nr_prev_b + err_b * (3.0 / 16.0),
                            ];
                        }
                        nr_prev_l = nr_curr_l + err_l * (5.0 / 16.0);
                        nr_prev_a = nr_curr_a + err_a * (5.0 / 16.0);
                        nr_prev_b = nr_curr_b + err_b * (5.0 / 16.0);
                        nr_curr_l = err_l * (1.0 / 16.0);
                        nr_curr_a = err_a * (1.0 / 16.0);
                        nr_curr_b = err_b * (1.0 / 16.0);
                    }
                }
            }
            if has_next {
                next_err[width - 1] = [nr_prev_l, nr_prev_a, nr_prev_b];
            }
        } else {
            for x in (0..width).rev() {
                RowPoll::check_step(width - 1 - x, stop)?;
                let (err_l, err_a, err_b) = process_pixel!(x);
                if has_next {
                    if SIERRA {
                        let q_l = err_l * 0.25;
                        let q_a = err_a * 0.25;
                        let q_b = err_b * 0.25;
                        if x + 1 < width {
                            next_err[x + 1] = [nr_prev_l + q_l, nr_prev_a + q_a, nr_prev_b + q_b];
                        }
                        nr_prev_l = q_l;
                        nr_prev_a = q_a;
                        nr_prev_b = q_b;
                    } else {
                        if x + 1 < width {
                            next_err[x + 1] = [
                                nr_prev_l + err_l * (3.0 / 16.0),
                                nr_prev_a + err_a * (3.0 / 16.0),
                                nr_prev_b + err_b * (3.0 / 16.0),
                            ];
                        }
                        nr_prev_l = nr_curr_l + err_l * (5.0 / 16.0);
                        nr_prev_a = nr_curr_a + err_a * (5.0 / 16.0);
                        nr_prev_b = nr_curr_b + err_b * (5.0 / 16.0);
                        nr_curr_l = err_l * (1.0 / 16.0);
                        nr_curr_a = err_a * (1.0 / 16.0);
                        nr_curr_b = err_b * (1.0 / 16.0);
                    }
                }
            }
            if has_next {
                next_err[0] = [nr_prev_l, nr_prev_a, nr_prev_b];
            }
        }
        core::mem::swap(&mut cur_err, &mut next_err);
    }

    Ok(())
}

#[allow(clippy::too_many_arguments, unused_mut)]
#[archmage::attune(_*_t)]
fn dither_image_rows_tier(
    token: Token,
    pixels: &[crate::packed::Rgb8],
    labs: &[OKLab],
    indices: &mut [u8],
    params: &DitherParams<'_>,
    run_bias: f32,
    linear: bool,
    use_fallback: bool,
    use_damping: bool,
    max_err_sq: f32,
    adaptive: bool,
    use_sierra: bool,
    mut mpe_acc: Option<&mut MpeAccumulator>,
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    let DitherParams {
        width,
        height,
        weights,
        palette,
        dither_strength,
        prev_indices,
        ..
    } = *params;
    if width == 0 || height == 0 {
        return Ok(());
    }
    let has_cache = palette.has_nn_cache();

    if has_cache && !linear && adaptive && prev_indices.is_none() && mpe_acc.is_none() {
        return match (use_sierra, run_bias > 0.0) {
            (false, false) => dither_adaptive_fast_rows::<_, false, false>(
                token,
                pixels,
                labs,
                weights,
                palette,
                width,
                height,
                run_bias,
                dither_strength,
                use_fallback,
                use_damping,
                max_err_sq,
                indices,
                stop,
            ),
            (false, true) => dither_adaptive_fast_rows::<_, false, true>(
                token,
                pixels,
                labs,
                weights,
                palette,
                width,
                height,
                run_bias,
                dither_strength,
                use_fallback,
                use_damping,
                max_err_sq,
                indices,
                stop,
            ),
            (true, false) => dither_adaptive_fast_rows::<_, true, false>(
                token,
                pixels,
                labs,
                weights,
                palette,
                width,
                height,
                run_bias,
                dither_strength,
                use_fallback,
                use_damping,
                max_err_sq,
                indices,
                stop,
            ),
            (true, true) => dither_adaptive_fast_rows::<_, true, true>(
                token,
                pixels,
                labs,
                weights,
                palette,
                width,
                height,
                run_bias,
                dither_strength,
                use_fallback,
                use_damping,
                max_err_sq,
                indices,
                stop,
            ),
        };
    }

    let entries = palette.entries_oklab();
    let half_min_sep = palette.half_min_sep_sq();

    let mut cur_row = vec![[0.0f32; 3]; width];
    let mut next_row = vec![[0.0f32; 3]; width];
    let mut dither_map_row = if linear {
        Vec::new()
    } else {
        vec![1.0f32; width]
    };
    load_oklab_row(labs, 0, &mut cur_row);

    let mut poll = RowPoll::new(width, stop);
    for y in 0..height {
        poll.check(y, stop)?;
        let row_start = y * width;
        let next_row_start = row_start + width;
        if y + 1 < height {
            load_oklab_row(labs, next_row_start, &mut next_row);
        }
        if !linear {
            compute_dither_map_row(token, labs, width, height, y, &mut dither_map_row);
        }

        // Serpentine: even rows L→R, odd rows R→L. Linear: always L→R.
        let forward = linear || y % 2 == 0;
        let mut prev_index: Option<u8> = None;

        for x_step in 0..width {
            RowPoll::check_step(x_step, stop)?;
            let x = if forward { x_step } else { width - 1 - x_step };
            let idx = row_start + x;
            let current = OKLab::new(cur_row[x][0], cur_row[x][1], cur_row[x][2]);

            let p = pixels[idx];
            let orig_lab = labs[idx];
            let seed = if has_cache || prev_indices.is_some() {
                palette.nearest_cached(p.r, p.g, p.b)
            } else {
                0
            };

            // Temporal clamping: if undithered nearest matches prev frame, lock it
            let locked = prev_indices.is_some_and(|pi| seed == pi[idx]);

            let chosen = if locked {
                prev_indices.unwrap()[idx]
            } else {
                let (dithered_best, dithered_dist) = if has_cache {
                    crate::simd::nearest_seeded_oklab_fallback_simd(token, palette, current, seed)
                } else {
                    let b = crate::simd::palette_nearest_with_token(
                        token,
                        palette.simd_layout(),
                        current,
                    );
                    (b, current.distance_sq(entries[b as usize]))
                };

                let (best, best_dist) = if use_fallback {
                    let d_dithered = orig_lab.distance_sq(entries[dithered_best as usize]);
                    if d_dithered < half_min_sep[dithered_best as usize] {
                        (dithered_best, dithered_dist)
                    } else {
                        let (undithered_best, d_undithered) = if has_cache {
                            crate::simd::nearest_seeded_simd(token, palette, orig_lab, seed)
                        } else {
                            let b = crate::simd::palette_nearest_with_token(
                                token,
                                palette.simd_layout(),
                                orig_lab,
                            );
                            (b, orig_lab.distance_sq(entries[b as usize]))
                        };
                        if dithered_best == undithered_best || d_dithered <= d_undithered * 4.0 {
                            (dithered_best, dithered_dist)
                        } else {
                            (
                                undithered_best,
                                current.distance_sq(entries[undithered_best as usize]),
                            )
                        }
                    }
                } else {
                    (dithered_best, dithered_dist)
                };

                if run_bias > 0.0 {
                    let w = weights[idx];
                    let threshold = run_bias * best_dist * 2.0 * (1.1 - w);

                    // Collect candidates: horizontal (prev) and vertical (above)
                    let mut alt_idx = best;
                    let mut alt_dist = best_dist;

                    if let Some(prev) = prev_index {
                        let d = current.distance_sq(entries[prev as usize]);
                        if d < best_dist + threshold && d < alt_dist {
                            alt_idx = prev;
                            alt_dist = d;
                        }
                    }

                    // Vertical bias (Linear only): prefer above-row index for
                    // PNG Up filter — zero residual when index matches above.
                    if linear && y > 0 {
                        let above = indices[(y - 1) * width + x];
                        let d = current.distance_sq(entries[above as usize]);
                        if d < best_dist + threshold && d < alt_dist {
                            alt_idx = above;
                        }
                    }

                    alt_idx
                } else {
                    best
                }
            };

            indices[idx] = chosen;
            prev_index = Some(chosen);

            let chosen_lab = entries[chosen as usize];

            if let Some(acc) = mpe_acc.as_deref_mut() {
                acc.accumulate_xy(x, y, orig_lab, chosen_lab, weights[idx]);
            }

            // Error diffusion: flows through both locked and unlocked pixels
            let scale = if linear {
                dither_strength
            } else {
                dither_strength * dither_map_row[x]
            };
            let mut err_l = (current.l - chosen_lab.l) * scale;
            let mut err_a = (current.a - chosen_lab.a) * scale;
            let mut err_b = (current.b - chosen_lab.b) * scale;

            if use_damping {
                let err_mag = err_l * err_l + err_a * err_a + err_b * err_b;
                if err_mag > max_err_sq {
                    err_l *= 0.75;
                    err_a *= 0.75;
                    err_b *= 0.75;
                }
            }

            let diffuse_err = diffuse_err_3ch;

            if use_sierra {
                diffuse_kernel_3ch_2row!(
                    forward,
                    x,
                    y,
                    width,
                    height,
                    next_row_start,
                    cur_row,
                    next_row,
                    diffuse_err,
                    weights,
                    adaptive,
                    err_l,
                    err_a,
                    err_b,
                    2.0 / 4.0,
                    1.0 / 4.0,
                    1.0 / 4.0
                );
            } else {
                diffuse_kernel_3ch_2row!(
                    forward,
                    x,
                    y,
                    width,
                    height,
                    next_row_start,
                    cur_row,
                    next_row,
                    diffuse_err,
                    weights,
                    adaptive,
                    err_l,
                    err_a,
                    err_b,
                    7.0 / 16.0,
                    3.0 / 16.0,
                    5.0 / 16.0,
                    1.0 / 16.0
                );
            }
        }
        core::mem::swap(&mut cur_row, &mut next_row);
    }

    Ok(())
}

pub(super) fn dither_image_rgba_adaptive(
    pixels: &[crate::packed::Rgba8],
    params: &DitherParams<'_>,
    transparent_index: Option<u8>,
    transparent_idx: u8,
    mpe_acc: Option<&mut MpeAccumulator>,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<u8>> {
    let DitherParams {
        palette,
        mode,
        run_priority,
        dither_strength,
        precomputed_labs,
        ..
    } = *params;
    let run_bias = run_priority.bias();
    let linear = mode == DitherMode::Linear;
    let max_err_sq = 0.005 * dither_strength;
    let adaptive = matches!(
        mode,
        DitherMode::Adaptive | DitherMode::SierraLite | DitherMode::Linear
    );
    let use_fallback = !linear && dither_strength > 0.4;
    let use_damping = !linear && dither_strength > 0.3;
    let use_sierra = mode == DitherMode::SierraLite;

    let owned_labs;
    let labs: &[OKLab] = if let Some(labs) = precomputed_labs {
        labs
    } else {
        owned_labs =
            crate::simd::batch_oklab_with_transform_and_stop(pixels, palette.transform(), stop)
                .at()?;
        &owned_labs
    };

    let mut indices = vec![0u8; pixels.len()];

    archmage::attuned!(
        dither_image_rgba_rows_tier(
            pixels,
            labs,
            &mut indices,
            params,
            transparent_index,
            transparent_idx,
            run_bias,
            linear,
            use_fallback,
            use_damping,
            max_err_sq,
            adaptive,
            use_sierra,
            mpe_acc,
            stop
        ),
        [_v3, _neon, _wasm128, _scalar]
    )?;

    Ok(indices)
}

#[allow(clippy::too_many_arguments, unused_mut)]
#[archmage::attune(_*_t)]
fn dither_image_rgba_rows_tier(
    token: Token,
    pixels: &[crate::packed::Rgba8],
    labs: &[OKLab],
    indices: &mut [u8],
    params: &DitherParams<'_>,
    transparent_index: Option<u8>,
    transparent_idx: u8,
    run_bias: f32,
    linear: bool,
    use_fallback: bool,
    use_damping: bool,
    max_err_sq: f32,
    adaptive: bool,
    use_sierra: bool,
    mut mpe_acc: Option<&mut MpeAccumulator>,
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    let DitherParams {
        width,
        height,
        weights,
        palette,
        dither_strength,
        prev_indices,
        ..
    } = *params;
    if width == 0 || height == 0 {
        return Ok(());
    }
    let has_cache = palette.has_nn_cache();
    let entries = palette.entries_oklab();
    let half_min_sep = palette.half_min_sep_sq();

    let mut cur_row = vec![[0.0f32; 3]; width];
    let mut next_row = vec![[0.0f32; 3]; width];
    let mut dither_map_row = if linear {
        Vec::new()
    } else {
        vec![1.0f32; width]
    };
    load_oklab_row(labs, 0, &mut cur_row);

    let mut poll = RowPoll::new(width, stop);
    for y in 0..height {
        poll.check(y, stop)?;
        let row_start = y * width;
        let next_row_start = row_start + width;
        if y + 1 < height {
            load_oklab_row(labs, next_row_start, &mut next_row);
        }
        if !linear {
            compute_dither_map_row(token, labs, width, height, y, &mut dither_map_row);
        }

        let forward = linear || y % 2 == 0;
        let mut prev_index: Option<u8> = None;

        for x_step in 0..width {
            RowPoll::check_step(x_step, stop)?;
            let x = if forward { x_step } else { width - 1 - x_step };
            let idx = row_start + x;

            if pixels[idx].a == 0 {
                indices[idx] = transparent_idx;
                prev_index = Some(transparent_idx);
                continue;
            }

            let current = OKLab::new(cur_row[x][0], cur_row[x][1], cur_row[x][2]);
            let p = pixels[idx];
            let orig_lab = labs[idx];
            let seed = if has_cache || prev_indices.is_some() {
                palette.nearest_cached(p.r, p.g, p.b)
            } else {
                0
            };

            // Temporal clamping: if undithered nearest matches prev frame, lock it
            let locked = prev_indices.is_some_and(|pi| seed == pi[idx]);

            let chosen = if locked {
                prev_indices.unwrap()[idx]
            } else {
                let (dithered_best, dithered_dist) = if has_cache {
                    crate::simd::nearest_seeded_oklab_fallback_simd(token, palette, current, seed)
                } else {
                    let b = crate::simd::palette_nearest_with_token(
                        token,
                        palette.simd_layout(),
                        current,
                    );
                    (b, current.distance_sq(entries[b as usize]))
                };

                let (best, best_dist) = if use_fallback {
                    let d_dithered = orig_lab.distance_sq(entries[dithered_best as usize]);
                    if d_dithered < half_min_sep[dithered_best as usize] {
                        (dithered_best, dithered_dist)
                    } else {
                        let (undithered_best, d_undithered) = if has_cache {
                            crate::simd::nearest_seeded_simd(token, palette, orig_lab, seed)
                        } else {
                            let b = crate::simd::palette_nearest_with_token(
                                token,
                                palette.simd_layout(),
                                orig_lab,
                            );
                            (b, orig_lab.distance_sq(entries[b as usize]))
                        };
                        if dithered_best == undithered_best || d_dithered <= d_undithered * 4.0 {
                            (dithered_best, dithered_dist)
                        } else {
                            (
                                undithered_best,
                                current.distance_sq(entries[undithered_best as usize]),
                            )
                        }
                    }
                } else {
                    (dithered_best, dithered_dist)
                };

                if run_bias > 0.0 {
                    let w = weights[idx];
                    let threshold = run_bias * best_dist * 2.0 * (1.1 - w);

                    let mut alt_idx = best;
                    let mut alt_dist = best_dist;

                    if let Some(prev) = prev_index
                        && Some(prev) != transparent_index
                    {
                        let d = current.distance_sq(entries[prev as usize]);
                        if d < best_dist + threshold && d < alt_dist {
                            alt_idx = prev;
                            alt_dist = d;
                        }
                    }

                    if linear && y > 0 {
                        let above = indices[(y - 1) * width + x];
                        if Some(above) != transparent_index {
                            let d = current.distance_sq(entries[above as usize]);
                            if d < best_dist + threshold && d < alt_dist {
                                alt_idx = above;
                            }
                        }
                    }

                    alt_idx
                } else {
                    best
                }
            };

            indices[idx] = chosen;
            prev_index = Some(chosen);

            let chosen_lab = entries[chosen as usize];

            if let Some(acc) = mpe_acc.as_deref_mut() {
                acc.accumulate_xy(x, y, orig_lab, chosen_lab, weights[idx]);
            }

            // Error diffusion: flows through both locked and unlocked pixels
            let scale = if linear {
                dither_strength
            } else {
                dither_strength * dither_map_row[x]
            };
            let mut err_l = (current.l - chosen_lab.l) * scale;
            let mut err_a = (current.a - chosen_lab.a) * scale;
            let mut err_b = (current.b - chosen_lab.b) * scale;

            if use_damping {
                let err_mag = err_l * err_l + err_a * err_a + err_b * err_b;
                if err_mag > max_err_sq {
                    err_l *= 0.75;
                    err_a *= 0.75;
                    err_b *= 0.75;
                }
            }

            let diffuse_err = diffuse_err_3ch;

            if use_sierra {
                diffuse_kernel_3ch_opaque_2row!(
                    forward,
                    x,
                    y,
                    width,
                    height,
                    next_row_start,
                    cur_row,
                    next_row,
                    diffuse_err,
                    weights,
                    adaptive,
                    pixels,
                    err_l,
                    err_a,
                    err_b,
                    2.0 / 4.0,
                    1.0 / 4.0,
                    1.0 / 4.0
                );
            } else {
                diffuse_kernel_3ch_opaque_2row!(
                    forward,
                    x,
                    y,
                    width,
                    height,
                    next_row_start,
                    cur_row,
                    next_row,
                    diffuse_err,
                    weights,
                    adaptive,
                    pixels,
                    err_l,
                    err_a,
                    err_b,
                    7.0 / 16.0,
                    3.0 / 16.0,
                    5.0 / 16.0,
                    1.0 / 16.0
                );
            }
        }
        core::mem::swap(&mut cur_row, &mut next_row);
    }

    Ok(())
}

pub(super) fn dither_image_rgba_alpha_adaptive(
    pixels: &[crate::packed::Rgba8],
    params: &DitherParams<'_>,
    transparent_index: Option<u8>,
    transparent_idx: u8,
    mpe_acc: Option<&mut MpeAccumulator>,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<u8>> {
    let DitherParams {
        palette,
        mode,
        run_priority,
        dither_strength,
        precomputed_labs,
        ..
    } = *params;
    let run_bias = run_priority.bias();
    let linear = mode == DitherMode::Linear;
    let max_err_sq = 0.005 * dither_strength;
    let adaptive = matches!(
        mode,
        DitherMode::Adaptive | DitherMode::SierraLite | DitherMode::Linear
    );
    let use_fallback = !linear && dither_strength > 0.4;
    let use_damping = !linear && dither_strength > 0.3;
    let use_sierra = mode == DitherMode::SierraLite;

    let owned_labs;
    let labs: &[OKLab] = if let Some(labs) = precomputed_labs {
        labs
    } else {
        owned_labs =
            crate::simd::batch_oklab_with_transform_and_stop(pixels, palette.transform(), stop)
                .at()?;
        &owned_labs
    };

    let pal_alpha = crate::simd::PaletteSimdAlpha::from_palette(palette);
    let mut indices = vec![0u8; pixels.len()];

    archmage::attuned!(
        dither_image_rgba_alpha_rows_tier(
            pixels,
            labs,
            &pal_alpha,
            &mut indices,
            params,
            transparent_index,
            transparent_idx,
            run_bias,
            linear,
            use_fallback,
            use_damping,
            max_err_sq,
            adaptive,
            use_sierra,
            mpe_acc,
            stop
        ),
        [_v3, _neon, _wasm128, _scalar]
    )?;

    Ok(indices)
}

#[allow(clippy::too_many_arguments, unused_mut)]
#[archmage::attune(_*_t)]
fn dither_image_rgba_alpha_rows_tier(
    token: Token,
    pixels: &[crate::packed::Rgba8],
    labs: &[OKLab],
    pal_alpha: &crate::simd::PaletteSimdAlpha,
    indices: &mut [u8],
    params: &DitherParams<'_>,
    transparent_index: Option<u8>,
    transparent_idx: u8,
    run_bias: f32,
    linear: bool,
    use_fallback: bool,
    use_damping: bool,
    max_err_sq: f32,
    adaptive: bool,
    use_sierra: bool,
    mut mpe_acc: Option<&mut MpeAccumulator>,
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    let DitherParams {
        width,
        height,
        weights,
        palette,
        dither_strength,
        prev_indices,
        ..
    } = *params;
    if width == 0 || height == 0 {
        return Ok(());
    }
    let entries = palette.entries_oklab();
    let entries_rgba = palette.entries_rgba();
    let half_min_sep = palette.half_min_sep_sq();
    let has_opaque_entries = pal_alpha.has_opaque_entries();

    let mut cur_row = vec![[0.0f32; 4]; width];
    let mut next_row = vec![[0.0f32; 4]; width];
    let mut dither_map_row = if linear {
        Vec::new()
    } else {
        vec![1.0f32; width]
    };
    load_oklaba_row(labs, pixels, 0, &mut cur_row);

    let mut poll = RowPoll::new(width, stop);
    for y in 0..height {
        poll.check(y, stop)?;
        let row_start = y * width;
        let next_row_start = row_start + width;
        if y + 1 < height {
            load_oklaba_row(labs, pixels, next_row_start, &mut next_row);
        }
        if !linear {
            compute_dither_map_row(token, labs, width, height, y, &mut dither_map_row);
        }

        let forward = linear || y % 2 == 0;
        let mut prev_index: Option<u8> = None;

        for x_step in 0..width {
            RowPoll::check_step(x_step, stop)?;
            let x = if forward { x_step } else { width - 1 - x_step };
            let idx = row_start + x;

            // Fully transparent
            if pixels[idx].a == 0 {
                indices[idx] = transparent_idx;
                prev_index = Some(transparent_idx);
                continue;
            }

            let cur = cur_row[x];
            let current = OKLab::new(cur[0], cur[1], cur[2]);
            let require_opaque = pixels[idx].a == 255;
            let current_alpha = if require_opaque { 1.0 } else { cur[3] };
            let orig_lab = labs[idx];
            let orig_alpha = pixels[idx].a as f32 / 255.0;

            let mut undithered_cached: Option<u8> = None;
            let locked = if let Some(pi) = prev_indices {
                let u = crate::simd::nearest_alpha_for_pixel_simd(
                    token,
                    pal_alpha,
                    orig_lab,
                    orig_alpha,
                    require_opaque,
                );
                undithered_cached = Some(u);
                u == pi[idx]
            } else {
                false
            };

            let chosen = if locked {
                prev_indices.unwrap()[idx]
            } else {
                let dithered_best = crate::simd::nearest_alpha_for_pixel_simd(
                    token,
                    pal_alpha,
                    current,
                    current_alpha,
                    require_opaque,
                );
                let orig_laba = orig_lab.with_alpha(orig_alpha);

                let best = if use_fallback {
                    if require_opaque && has_opaque_entries {
                        // Exact opaque Voronoi skip: `dithered_best` is opaque and
                        // `half_min_sep[dithered_best]` is a lower bound on the squared
                        // half-distance to any other opaque entry (where 4D == 3D).
                        let d_dithered = orig_lab.distance_sq(entries[dithered_best as usize]);
                        if d_dithered < half_min_sep[dithered_best as usize] {
                            dithered_best
                        } else {
                            let undithered_nearest = undithered_cached.unwrap_or_else(|| {
                                crate::simd::nearest_alpha_for_pixel_simd(
                                    token, pal_alpha, orig_lab, 1.0, true,
                                )
                            });
                            if dithered_best == undithered_nearest {
                                dithered_best
                            } else {
                                let d_undithered =
                                    orig_lab.distance_sq(entries[undithered_nearest as usize]);
                                if d_dithered <= d_undithered * 4.0 {
                                    dithered_best
                                } else {
                                    undithered_nearest
                                }
                            }
                        }
                    } else {
                        let db_a = entries_rgba[dithered_best as usize][3] as f32 / 255.0;
                        let d_dithered =
                            orig_laba.distance_sq(entries[dithered_best as usize].with_alpha(db_a));
                        let undithered_nearest = undithered_cached.unwrap_or_else(|| {
                            crate::simd::nearest_alpha_for_pixel_simd(
                                token,
                                pal_alpha,
                                orig_lab,
                                orig_alpha,
                                require_opaque,
                            )
                        });
                        if dithered_best == undithered_nearest {
                            dithered_best
                        } else {
                            let un_a = entries_rgba[undithered_nearest as usize][3] as f32 / 255.0;
                            let d_undithered = orig_laba
                                .distance_sq(entries[undithered_nearest as usize].with_alpha(un_a));
                            if d_dithered <= d_undithered * 4.0 {
                                dithered_best
                            } else {
                                undithered_nearest
                            }
                        }
                    }
                } else {
                    dithered_best
                };

                if run_bias > 0.0 {
                    let cur_laba = current.with_alpha(current_alpha);
                    let best_a = entries_rgba[best as usize][3] as f32 / 255.0;
                    let best_dist = cur_laba.distance_sq(entries[best as usize].with_alpha(best_a));
                    let w = weights[idx];
                    let threshold = run_bias * best_dist * 2.0 * (1.1 - w);

                    let mut alt_idx = best;
                    let mut alt_dist = best_dist;

                    if let Some(prev) = prev_index
                        && Some(prev) != transparent_index
                    {
                        let pa_u8 = entries_rgba[prev as usize][3];
                        if pa_u8 > 0 && (!require_opaque || pa_u8 == 255) {
                            let d = cur_laba.distance_sq(
                                entries[prev as usize].with_alpha(pa_u8 as f32 / 255.0),
                            );
                            if d < best_dist + threshold && d < alt_dist {
                                alt_idx = prev;
                                alt_dist = d;
                            }
                        }
                    }

                    if linear && y > 0 {
                        let above = indices[(y - 1) * width + x];
                        if Some(above) != transparent_index {
                            let aa_u8 = entries_rgba[above as usize][3];
                            if aa_u8 > 0 && (!require_opaque || aa_u8 == 255) {
                                let d = cur_laba.distance_sq(
                                    entries[above as usize].with_alpha(aa_u8 as f32 / 255.0),
                                );
                                if d < best_dist + threshold && d < alt_dist {
                                    alt_idx = above;
                                }
                            }
                        }
                    }

                    alt_idx
                } else {
                    best
                }
            };

            indices[idx] = chosen;
            prev_index = Some(chosen);

            let chosen_lab = entries[chosen as usize];
            let chosen_alpha = entries_rgba[chosen as usize][3] as f32 / 255.0;

            if let Some(acc) = mpe_acc.as_deref_mut() {
                acc.accumulate_xy(x, y, orig_lab, chosen_lab, weights[idx]);
            }

            // Error diffusion: flows through both locked and unlocked pixels
            let scale = if linear {
                dither_strength
            } else {
                dither_strength * dither_map_row[x]
            };
            let mut err_l = (current.l - chosen_lab.l) * scale;
            let mut err_a = (current.a - chosen_lab.a) * scale;
            let mut err_b = (current.b - chosen_lab.b) * scale;
            let mut err_al = (current_alpha - chosen_alpha) * scale;

            if use_damping {
                let err_mag = err_l * err_l + err_a * err_a + err_b * err_b;
                if err_mag > max_err_sq {
                    err_l *= 0.75;
                    err_a *= 0.75;
                    err_b *= 0.75;
                    err_al *= 0.75;
                }
            }

            let diffuse_err = diffuse_err_4ch;

            if use_sierra {
                diffuse_kernel_4ch_opaque_2row!(
                    forward,
                    x,
                    y,
                    width,
                    height,
                    next_row_start,
                    cur_row,
                    next_row,
                    diffuse_err,
                    weights,
                    adaptive,
                    pixels,
                    err_l,
                    err_a,
                    err_b,
                    err_al,
                    2.0 / 4.0,
                    1.0 / 4.0,
                    1.0 / 4.0
                );
            } else {
                diffuse_kernel_4ch_opaque_2row!(
                    forward,
                    x,
                    y,
                    width,
                    height,
                    next_row_start,
                    cur_row,
                    next_row,
                    diffuse_err,
                    weights,
                    adaptive,
                    pixels,
                    err_l,
                    err_a,
                    err_b,
                    err_al,
                    7.0 / 16.0,
                    3.0 / 16.0,
                    5.0 / 16.0,
                    1.0 / 16.0
                );
            }
        }
        core::mem::swap(&mut cur_row, &mut next_row);
    }

    Ok(())
}
