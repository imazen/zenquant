extern crate alloc;
use alloc::vec;
use alloc::vec::Vec;
use whereat::ResultAtExt;

use super::{
    DitherParams, RowPoll, clamp_fs_ign_in_err_3ch, clamp_fs_ign_in_err_4ch, clamp_fs_in_err_3ch,
    clamp_fs_in_err_4ch, diffuse_err_3ch, diffuse_err_4ch, find_flat_exact_pixel, load_oklab_row,
    load_oklaba_row, salt_guard_3ch, salt_guard_4ch,
};
use crate::blue_noise;
use crate::metric::MpeAccumulator;
use crate::oklab::OKLab;
use crate::palette::Palette;

/// FS kernel (7/16, 3/16, 5/16, 1/16) in OKLab space using a full-image buffer
/// for maximum quality.
pub(super) fn dither_image_ordered(
    pixels: &[crate::packed::Rgb8],
    params: &DitherParams<'_>,
    adaptive: bool,
    ign_jitter: bool,
    mpe_acc: Option<&mut MpeAccumulator>,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<u8>> {
    let run_bias = params.run_priority.bias();
    let mut indices = vec![0u8; pixels.len()];

    archmage::attuned!(
        dither_image_ordered_rows_tier(
            pixels,
            &mut indices,
            params,
            run_bias,
            adaptive,
            ign_jitter,
            mpe_acc,
            stop
        ),
        [_v3, _neon, _wasm128, _scalar]
    )?;

    Ok(indices)
}

/// Register-carried serpentine Floyd-Steinberg loop over precomputed OKLab rows.
///
/// Carries the horizontal 7/16 error and the 2-slot below-row error pipeline in
/// registers, reducing memory traffic from 5 loads + 5 stores per pixel to
/// 2 loads + 1 store per pixel and eliminating `load_oklab_row` copies.
/// When `ADAPTIVE` is true, applies `weights[idx]` once on incoming error via
/// distributivity `(e_left + e_above) * w[idx]`.
/// When `IGN_JITTER` is true, applies Ulichney (1987) weight perturbation driven
/// by fixed-point Interleaved Gradient Noise (`(7+d, 3-d, 5-d, 1+d)/16`, exact sum 1.0).
#[allow(clippy::too_many_arguments)]
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn dither_ordered_fast_rows<
    T: magetypes::simd::backends::F32x8Convert,
    const ADAPTIVE: bool,
    const RUN_BIAS: bool,
    const IGN_JITTER: bool,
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
    indices: &mut [u8],
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    let entries = palette.entries_oklab();
    let mut cur_err = vec![[0.0f32; 3]; width];
    let mut next_err = vec![[0.0f32; 3]; width];
    let mut poll = RowPoll::new(width, stop);

    for y in 0..height {
        poll.check(y, stop)?;
        let row_start = y * width;
        let row_px = &pixels[row_start..row_start + width];
        let row_labs = &labs[row_start..row_start + width];
        let row_w = if ADAPTIVE || RUN_BIAS {
            &weights[row_start..row_start + width]
        } else {
            &[]
        };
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
        let mut ign = blue_noise::IgnRow::new(y, width, y % 2 == 0);

        macro_rules! process_pixel {
            ($x:expr, $forward:expr) => {{
                let x = $x;
                let lab = row_labs[x];
                let ce = cur_err[x];
                let w_in = if ADAPTIVE { row_w[x] } else { 1.0 };
                let in_l = (ce[0] + carry_l) * w_in;
                let in_a = (ce[1] + carry_a) * w_in;
                let in_b = (ce[2] + carry_b) * w_in;
                let current = if !ADAPTIVE {
                    if IGN_JITTER {
                        clamp_fs_ign_in_err_3ch(lab, in_l, in_a, in_b)
                    } else {
                        clamp_fs_in_err_3ch(lab, in_l, in_a, in_b)
                    }
                } else {
                    OKLab::new(
                        (lab.l + in_l).clamp(-0.05, 1.05),
                        (lab.a + in_a).clamp(-0.55, 0.55),
                        (lab.b + in_b).clamp(-0.55, 0.55),
                    )
                };

                let p = row_px[x];
                let seed = palette.nearest_cached(p.r, p.g, p.b);
                let flat_exact_idx = if IGN_JITTER && !ADAPTIVE {
                    find_flat_exact_pixel(token, palette, row_px, x, lab, seed, true)
                } else {
                    None
                };
                let flat_exact = flat_exact_idx.is_some();

                let (chosen, salt_guarded) = if let Some(exact_idx) = flat_exact_idx {
                    if RUN_BIAS {
                        prev_index = Some(exact_idx);
                    }
                    (exact_idx, false)
                } else {
                    let (dith_best, dith_dist) = crate::simd::nearest_seeded_oklab_fallback_simd(
                        token, palette, current, seed,
                    );

                    let (best, best_dist, salt_guarded) = if IGN_JITTER && !ADAPTIVE {
                        salt_guard_3ch(
                            token, palette, lab, current, seed, true, dith_best, dith_dist,
                        )
                    } else {
                        (dith_best, dith_dist, false)
                    };

                    let chosen = if RUN_BIAS {
                        let mut alt_idx = best;
                        if !salt_guarded && let Some(prev) = prev_index {
                            let threshold = run_bias * best_dist * 2.0 * (1.1 - row_w[x]);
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
                    (chosen, salt_guarded)
                };

                row_idx[x] = chosen;

                let chosen_lab = entries[chosen as usize];
                let err_scale = if flat_exact {
                    0.0
                } else if salt_guarded {
                    dither_strength * 0.5
                } else {
                    dither_strength
                };
                let err_l = (current.l - chosen_lab.l) * err_scale;
                let err_a = (current.a - chosen_lab.a) * err_scale;
                let err_b = (current.b - chosen_lab.b) * err_scale;

                let (w_r, w_bl, w_b, w_br) = if IGN_JITTER {
                    blue_noise::fs_ign_weights(ign.next($forward))
                } else {
                    (7.0 / 16.0, 3.0 / 16.0, 5.0 / 16.0, 1.0 / 16.0)
                };

                carry_l = err_l * w_r;
                carry_a = err_a * w_r;
                carry_b = err_b * w_r;
                (err_l, err_a, err_b, w_bl, w_b, w_br)
            }};
        }

        if y % 2 == 0 {
            for x in 0..width {
                RowPoll::check_step(x, stop)?;
                let (err_l, err_a, err_b, w_bl, w_b, w_br) = process_pixel!(x, true);
                if has_next {
                    if x > 0 {
                        next_err[x - 1] = [
                            nr_prev_l + err_l * w_bl,
                            nr_prev_a + err_a * w_bl,
                            nr_prev_b + err_b * w_bl,
                        ];
                    }
                    nr_prev_l = nr_curr_l + err_l * w_b;
                    nr_prev_a = nr_curr_a + err_a * w_b;
                    nr_prev_b = nr_curr_b + err_b * w_b;
                    nr_curr_l = err_l * w_br;
                    nr_curr_a = err_a * w_br;
                    nr_curr_b = err_b * w_br;
                }
            }
            if has_next {
                next_err[width - 1] = [nr_prev_l, nr_prev_a, nr_prev_b];
            }
        } else {
            for x in (0..width).rev() {
                RowPoll::check_step(width - 1 - x, stop)?;
                let (err_l, err_a, err_b, w_bl, w_b, w_br) = process_pixel!(x, false);
                if has_next {
                    if x + 1 < width {
                        next_err[x + 1] = [
                            nr_prev_l + err_l * w_bl,
                            nr_prev_a + err_a * w_bl,
                            nr_prev_b + err_b * w_bl,
                        ];
                    }
                    nr_prev_l = nr_curr_l + err_l * w_b;
                    nr_prev_a = nr_curr_a + err_a * w_b;
                    nr_prev_b = nr_curr_b + err_b * w_b;
                    nr_curr_l = err_l * w_br;
                    nr_curr_a = err_a * w_br;
                    nr_curr_b = err_b * w_br;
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
fn dither_image_ordered_rows_tier(
    token: Token,
    pixels: &[crate::packed::Rgb8],
    indices: &mut [u8],
    params: &DitherParams<'_>,
    run_bias: f32,
    adaptive: bool,
    ign_jitter: bool,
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
        precomputed_labs,
        ..
    } = *params;
    if width == 0 || height == 0 {
        return Ok(());
    }
    let has_cache = palette.has_nn_cache();

    // Fast path for the common `Quality::Fast` and `OptimizeFor::Quality` calls:
    // precomputed OKLab + cached palette + no temporal lock + no inline MPE.
    if let Some(labs) = precomputed_labs
        && has_cache
        && prev_indices.is_none()
        && mpe_acc.is_none()
    {
        return match (adaptive, run_bias > 0.0, ign_jitter) {
            (true, false, _) => dither_ordered_fast_rows::<_, true, false, false>(
                token,
                pixels,
                labs,
                weights,
                palette,
                width,
                height,
                run_bias,
                dither_strength,
                indices,
                stop,
            ),
            (true, true, _) => dither_ordered_fast_rows::<_, true, true, false>(
                token,
                pixels,
                labs,
                weights,
                palette,
                width,
                height,
                run_bias,
                dither_strength,
                indices,
                stop,
            ),
            (false, false, false) => dither_ordered_fast_rows::<_, false, false, false>(
                token,
                pixels,
                labs,
                weights,
                palette,
                width,
                height,
                run_bias,
                dither_strength,
                indices,
                stop,
            ),
            (false, true, false) => dither_ordered_fast_rows::<_, false, true, false>(
                token,
                pixels,
                labs,
                weights,
                palette,
                width,
                height,
                run_bias,
                dither_strength,
                indices,
                stop,
            ),
            (false, false, true) => dither_ordered_fast_rows::<_, false, false, true>(
                token,
                pixels,
                labs,
                weights,
                palette,
                width,
                height,
                run_bias,
                dither_strength,
                indices,
                stop,
            ),
            (false, true, true) => dither_ordered_fast_rows::<_, false, true, true>(
                token,
                pixels,
                labs,
                weights,
                palette,
                width,
                height,
                run_bias,
                dither_strength,
                indices,
                stop,
            ),
        };
    }

    if ign_jitter {
        dither_ordered_fallback_rows::<_, true>(
            token, pixels, indices, params, run_bias, adaptive, mpe_acc, stop,
        )
    } else {
        dither_ordered_fallback_rows::<_, false>(
            token, pixels, indices, params, run_bias, adaptive, mpe_acc, stop,
        )
    }
}

#[allow(clippy::too_many_arguments, unused_mut)]
#[inline(always)]
fn dither_ordered_fallback_rows<
    T: magetypes::simd::backends::F32x8Convert,
    const IGN_JITTER: bool,
>(
    token: T,
    pixels: &[crate::packed::Rgb8],
    indices: &mut [u8],
    params: &DitherParams<'_>,
    run_bias: f32,
    adaptive: bool,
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
        precomputed_labs,
        ..
    } = *params;
    let has_cache = palette.has_nn_cache();
    let entries = palette.entries_oklab();

    let mut cur_row = vec![[0.0f32; 3]; width];
    let mut next_row = vec![[0.0f32; 3]; width];
    if let Some(labs) = precomputed_labs {
        load_oklab_row(labs, 0, &mut cur_row);
    } else {
        crate::simd::batch_oklab_with_transform_slice(
            &pixels[..width],
            palette.transform(),
            &mut cur_row,
        );
    }

    let mut poll = RowPoll::new(width, stop);
    for y in 0..height {
        poll.check(y, stop)?;
        let row_start = y * width;
        let next_row_start = row_start + width;
        if y + 1 < height {
            if let Some(labs) = precomputed_labs {
                load_oklab_row(labs, next_row_start, &mut next_row);
            } else {
                crate::simd::batch_oklab_with_transform_slice(
                    &pixels[next_row_start..next_row_start + width],
                    palette.transform(),
                    &mut next_row,
                );
            }
        }

        let forward = y % 2 == 0;
        let mut prev_index: Option<u8> = None;
        let mut ign = blue_noise::IgnRow::new(y, width, forward);

        for x_step in 0..width {
            RowPoll::check_step(x_step, stop)?;
            let x = if forward { x_step } else { width - 1 - x_step };
            let idx = row_start + x;
            let p = pixels[idx];
            let orig_lab = precomputed_labs.map_or_else(
                || palette.transform().rgb8_to_oklab(p.r, p.g, p.b),
                |labs| labs[idx],
            );
            let current = if !adaptive {
                if IGN_JITTER {
                    clamp_fs_ign_in_err_3ch(
                        orig_lab,
                        cur_row[x][0] - orig_lab.l,
                        cur_row[x][1] - orig_lab.a,
                        cur_row[x][2] - orig_lab.b,
                    )
                } else {
                    clamp_fs_in_err_3ch(
                        orig_lab,
                        cur_row[x][0] - orig_lab.l,
                        cur_row[x][1] - orig_lab.a,
                        cur_row[x][2] - orig_lab.b,
                    )
                }
            } else {
                OKLab::new(cur_row[x][0], cur_row[x][1], cur_row[x][2])
            };
            let seed = if has_cache || prev_indices.is_some() {
                palette.nearest_cached(p.r, p.g, p.b)
            } else {
                0
            };

            // Temporal clamping
            let locked = prev_indices.is_some_and(|pi| seed == pi[idx]);
            let row_px = &pixels[row_start..row_start + width];
            let flat_exact_idx = if !locked && IGN_JITTER && !adaptive {
                find_flat_exact_pixel(token, palette, row_px, x, orig_lab, seed, has_cache)
            } else {
                None
            };
            let flat_exact = flat_exact_idx.is_some();

            let mut salt_guarded = false;
            let chosen = if locked {
                prev_indices.unwrap()[idx]
            } else if let Some(exact_idx) = flat_exact_idx {
                exact_idx
            } else {
                let (dith_best, dith_dist) = if has_cache {
                    crate::simd::nearest_seeded_oklab_fallback_simd(token, palette, current, seed)
                } else {
                    let b = crate::simd::palette_nearest_with_token(
                        token,
                        palette.simd_layout(),
                        current,
                    );
                    (b, current.distance_sq(entries[b as usize]))
                };
                let (best, best_dist, guarded) = if IGN_JITTER && !adaptive {
                    salt_guard_3ch(
                        token, palette, orig_lab, current, seed, has_cache, dith_best, dith_dist,
                    )
                } else {
                    (dith_best, dith_dist, false)
                };
                salt_guarded = guarded;

                if run_bias > 0.0 && !salt_guarded {
                    let w = weights[idx];
                    let threshold = run_bias * best_dist * 2.0 * (1.1 - w);

                    let mut alt_idx = best;
                    let mut alt_dist = best_dist;

                    if let Some(prev) = prev_index {
                        let d = current.distance_sq(entries[prev as usize]);
                        if d < best_dist + threshold && d < alt_dist {
                            alt_idx = prev;
                            alt_dist = d;
                        }
                    }
                    let _ = alt_dist;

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

            // Error diffusion — no damping, no dither map modulation
            let err_scale = if flat_exact {
                0.0
            } else if salt_guarded {
                dither_strength * 0.5
            } else {
                dither_strength
            };
            let err_l = (current.l - chosen_lab.l) * err_scale;
            let err_a = (current.a - chosen_lab.a) * err_scale;
            let err_b = (current.b - chosen_lab.b) * err_scale;

            let (w_r, w_bl, w_b, w_br) = if IGN_JITTER {
                blue_noise::fs_ign_weights(ign.next(forward))
            } else {
                (7.0 / 16.0, 3.0 / 16.0, 5.0 / 16.0, 1.0 / 16.0)
            };

            diffuse_kernel_3ch_2row!(
                forward,
                x,
                y,
                width,
                height,
                next_row_start,
                cur_row,
                next_row,
                diffuse_err_3ch,
                weights,
                adaptive,
                err_l,
                err_a,
                err_b,
                w_r,
                w_bl,
                w_b,
                w_br
            );
        }
        core::mem::swap(&mut cur_row, &mut next_row);
    }

    Ok(())
}

/// Fast OKLab Floyd-Steinberg dithering for RGBA images (binary transparency).
pub(super) fn dither_image_rgba_ordered(
    pixels: &[crate::packed::Rgba8],
    params: &DitherParams<'_>,
    adaptive: bool,
    ign_jitter: bool,
    mpe_acc: Option<&mut MpeAccumulator>,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<u8>> {
    let transparent_index = params.palette.transparent_index();
    let transparent_idx = transparent_index.unwrap_or(0);
    let run_bias = params.run_priority.bias();
    let mut indices = vec![0u8; pixels.len()];

    archmage::attuned!(
        dither_image_rgba_ordered_rows_tier(
            pixels,
            &mut indices,
            params,
            transparent_index,
            transparent_idx,
            run_bias,
            adaptive,
            ign_jitter,
            mpe_acc,
            stop
        ),
        [_v3, _neon, _wasm128, _scalar]
    )?;

    Ok(indices)
}

#[allow(clippy::too_many_arguments, unused_mut)]
#[inline(always)]
fn dither_rgba_ordered_rows<T: magetypes::simd::backends::F32x8Convert, const IGN_JITTER: bool>(
    token: T,
    pixels: &[crate::packed::Rgba8],
    indices: &mut [u8],
    params: &DitherParams<'_>,
    transparent_index: Option<u8>,
    transparent_idx: u8,
    run_bias: f32,
    adaptive: bool,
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
        precomputed_labs,
        ..
    } = *params;
    if width == 0 || height == 0 {
        return Ok(());
    }
    let has_cache = palette.has_nn_cache();
    let entries = palette.entries_oklab();

    let mut cur_row = vec![[0.0f32; 3]; width];
    let mut next_row = vec![[0.0f32; 3]; width];
    if let Some(labs) = precomputed_labs {
        load_oklab_row(labs, 0, &mut cur_row);
    } else {
        crate::simd::batch_oklab_with_transform_slice(
            &pixels[..width],
            palette.transform(),
            &mut cur_row,
        );
    }

    let mut poll = RowPoll::new(width, stop);
    for y in 0..height {
        poll.check(y, stop)?;
        let row_start = y * width;
        let next_row_start = row_start + width;
        if y + 1 < height {
            if let Some(labs) = precomputed_labs {
                load_oklab_row(labs, next_row_start, &mut next_row);
            } else {
                crate::simd::batch_oklab_with_transform_slice(
                    &pixels[next_row_start..next_row_start + width],
                    palette.transform(),
                    &mut next_row,
                );
            }
        }

        let forward = y % 2 == 0;
        let mut prev_index: Option<u8> = None;
        let mut ign = blue_noise::IgnRow::new(y, width, forward);

        for x_step in 0..width {
            RowPoll::check_step(x_step, stop)?;
            let x = if forward { x_step } else { width - 1 - x_step };
            let idx = row_start + x;

            if pixels[idx].a == 0 {
                if IGN_JITTER {
                    ign.advance(forward);
                }
                indices[idx] = transparent_idx;
                prev_index = Some(transparent_idx);
                continue;
            }

            let p = pixels[idx];
            let orig_lab = precomputed_labs.map_or_else(
                || palette.transform().rgb8_to_oklab(p.r, p.g, p.b),
                |labs| labs[idx],
            );
            let current = if !adaptive {
                if IGN_JITTER {
                    clamp_fs_ign_in_err_3ch(
                        orig_lab,
                        cur_row[x][0] - orig_lab.l,
                        cur_row[x][1] - orig_lab.a,
                        cur_row[x][2] - orig_lab.b,
                    )
                } else {
                    clamp_fs_in_err_3ch(
                        orig_lab,
                        cur_row[x][0] - orig_lab.l,
                        cur_row[x][1] - orig_lab.a,
                        cur_row[x][2] - orig_lab.b,
                    )
                }
            } else {
                OKLab::new(cur_row[x][0], cur_row[x][1], cur_row[x][2])
            };
            let seed = if has_cache || prev_indices.is_some() {
                palette.nearest_cached(p.r, p.g, p.b)
            } else {
                0
            };

            let locked = prev_indices.is_some_and(|pi| seed == pi[idx]);
            let row_px = &pixels[row_start..row_start + width];
            let flat_exact_idx = if !locked && IGN_JITTER && !adaptive {
                find_flat_exact_pixel(token, palette, row_px, x, orig_lab, seed, has_cache)
            } else {
                None
            };
            let flat_exact = flat_exact_idx.is_some();

            let mut salt_guarded = false;
            let chosen = if locked {
                prev_indices.unwrap()[idx]
            } else if let Some(exact_idx) = flat_exact_idx {
                exact_idx
            } else {
                let (dith_best, dith_dist) = if has_cache {
                    crate::simd::nearest_seeded_oklab_fallback_simd(token, palette, current, seed)
                } else {
                    let b = crate::simd::palette_nearest_with_token(
                        token,
                        palette.simd_layout(),
                        current,
                    );
                    (b, current.distance_sq(entries[b as usize]))
                };
                let (best, best_dist, guarded) = if IGN_JITTER && !adaptive {
                    salt_guard_3ch(
                        token, palette, orig_lab, current, seed, has_cache, dith_best, dith_dist,
                    )
                } else {
                    (dith_best, dith_dist, false)
                };
                salt_guarded = guarded;

                if run_bias > 0.0 && !salt_guarded {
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
                    let _ = alt_dist;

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

            let err_scale = if flat_exact {
                0.0
            } else if salt_guarded {
                dither_strength * 0.5
            } else {
                dither_strength
            };
            let err_l = (current.l - chosen_lab.l) * err_scale;
            let err_a = (current.a - chosen_lab.a) * err_scale;
            let err_b = (current.b - chosen_lab.b) * err_scale;

            let (w_r, w_bl, w_b, w_br) = if IGN_JITTER {
                blue_noise::fs_ign_weights(ign.next(forward))
            } else {
                (7.0 / 16.0, 3.0 / 16.0, 5.0 / 16.0, 1.0 / 16.0)
            };

            diffuse_kernel_3ch_opaque_2row!(
                forward,
                x,
                y,
                width,
                height,
                next_row_start,
                cur_row,
                next_row,
                diffuse_err_3ch,
                weights,
                adaptive,
                pixels,
                err_l,
                err_a,
                err_b,
                w_r,
                w_bl,
                w_b,
                w_br
            );
        }
        core::mem::swap(&mut cur_row, &mut next_row);
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[archmage::attune(_*_t)]
fn dither_image_rgba_ordered_rows_tier(
    token: Token,
    pixels: &[crate::packed::Rgba8],
    indices: &mut [u8],
    params: &DitherParams<'_>,
    transparent_index: Option<u8>,
    transparent_idx: u8,
    run_bias: f32,
    adaptive: bool,
    ign_jitter: bool,
    mpe_acc: Option<&mut MpeAccumulator>,
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    if ign_jitter {
        dither_rgba_ordered_rows::<_, true>(
            token,
            pixels,
            indices,
            params,
            transparent_index,
            transparent_idx,
            run_bias,
            adaptive,
            mpe_acc,
            stop,
        )
    } else {
        dither_rgba_ordered_rows::<_, false>(
            token,
            pixels,
            indices,
            params,
            transparent_index,
            transparent_idx,
            run_bias,
            adaptive,
            mpe_acc,
            stop,
        )
    }
}

/// Fast OKLab Floyd-Steinberg dithering for RGBA with full alpha quantization.
pub(super) fn dither_image_rgba_alpha_ordered(
    pixels: &[crate::packed::Rgba8],
    params: &DitherParams<'_>,
    adaptive: bool,
    ign_jitter: bool,
    mpe_acc: Option<&mut MpeAccumulator>,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<u8>> {
    let transparent_index = params.palette.transparent_index();
    let transparent_idx = transparent_index.unwrap_or(0);
    let run_bias = params.run_priority.bias();

    let owned_labs;
    let labs: &[OKLab] = if let Some(labs) = params.precomputed_labs {
        labs
    } else {
        owned_labs = crate::simd::batch_oklab_with_transform_and_stop(
            pixels,
            params.palette.transform(),
            stop,
        )
        .at()?;
        &owned_labs
    };

    let pal_alpha = crate::simd::PaletteSimdAlpha::from_palette(params.palette);
    let mut indices = vec![0u8; pixels.len()];

    archmage::attuned!(
        dither_image_rgba_alpha_ordered_rows_tier(
            pixels,
            labs,
            &pal_alpha,
            &mut indices,
            params,
            transparent_index,
            transparent_idx,
            run_bias,
            adaptive,
            ign_jitter,
            mpe_acc,
            stop
        ),
        [_v3, _neon, _wasm128, _scalar]
    )?;

    Ok(indices)
}

#[allow(clippy::too_many_arguments, unused_mut)]
#[inline(always)]
fn dither_rgba_alpha_ordered_rows<
    T: magetypes::simd::backends::F32x8Convert,
    const IGN_JITTER: bool,
>(
    token: T,
    pixels: &[crate::packed::Rgba8],
    labs: &[OKLab],
    pal_alpha: &crate::simd::PaletteSimdAlpha,
    indices: &mut [u8],
    params: &DitherParams<'_>,
    transparent_index: Option<u8>,
    transparent_idx: u8,
    run_bias: f32,
    adaptive: bool,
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

    let mut cur_row = vec![[0.0f32; 4]; width];
    let mut next_row = vec![[0.0f32; 4]; width];
    load_oklaba_row(labs, pixels, 0, &mut cur_row);

    let mut poll = RowPoll::new(width, stop);
    for y in 0..height {
        poll.check(y, stop)?;
        let row_start = y * width;
        let next_row_start = row_start + width;
        if y + 1 < height {
            load_oklaba_row(labs, pixels, next_row_start, &mut next_row);
        }

        let forward = y % 2 == 0;
        let mut prev_index: Option<u8> = None;
        let mut ign = blue_noise::IgnRow::new(y, width, forward);

        for x_step in 0..width {
            RowPoll::check_step(x_step, stop)?;
            let x = if forward { x_step } else { width - 1 - x_step };
            let idx = row_start + x;

            if pixels[idx].a == 0 {
                if IGN_JITTER {
                    ign.advance(forward);
                }
                indices[idx] = transparent_idx;
                prev_index = Some(transparent_idx);
                continue;
            }

            let cur = cur_row[x];
            let orig_lab = labs[idx];
            let require_opaque = pixels[idx].a == 255;
            let orig_alpha = pixels[idx].a as f32 / 255.0;
            let (current, current_alpha) = if !adaptive {
                if IGN_JITTER {
                    clamp_fs_ign_in_err_4ch(
                        orig_lab,
                        orig_alpha,
                        cur[0] - orig_lab.l,
                        cur[1] - orig_lab.a,
                        cur[2] - orig_lab.b,
                        cur[3] - orig_alpha,
                        require_opaque,
                    )
                } else {
                    clamp_fs_in_err_4ch(
                        orig_lab,
                        orig_alpha,
                        cur[0] - orig_lab.l,
                        cur[1] - orig_lab.a,
                        cur[2] - orig_lab.b,
                        cur[3] - orig_alpha,
                        require_opaque,
                    )
                }
            } else {
                (
                    OKLab::new(cur[0], cur[1], cur[2]),
                    if require_opaque { 1.0 } else { cur[3] },
                )
            };

            let locked = prev_indices.is_some_and(|pi| {
                crate::simd::nearest_alpha_for_pixel_simd(
                    token,
                    pal_alpha,
                    orig_lab,
                    orig_alpha,
                    require_opaque,
                ) == pi[idx]
            });

            let mut salt_guarded = false;
            let chosen = if locked {
                prev_indices.unwrap()[idx]
            } else {
                let dith_best = crate::simd::nearest_alpha_for_pixel_simd(
                    token,
                    pal_alpha,
                    current,
                    current_alpha,
                    require_opaque,
                );
                let (best, guarded) = if IGN_JITTER && !adaptive {
                    salt_guard_4ch(
                        token,
                        pal_alpha,
                        entries,
                        entries_rgba,
                        orig_lab,
                        orig_alpha,
                        require_opaque,
                        dith_best,
                    )
                } else {
                    (dith_best, false)
                };
                salt_guarded = guarded;

                if run_bias > 0.0 && !salt_guarded {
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
                    let _ = alt_dist;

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

            let err_scale = if salt_guarded {
                dither_strength * 0.5
            } else {
                dither_strength
            };
            let err_l = (current.l - chosen_lab.l) * err_scale;
            let err_a = (current.a - chosen_lab.a) * err_scale;
            let err_b = (current.b - chosen_lab.b) * err_scale;
            let err_al = (current_alpha - chosen_alpha) * err_scale;

            let (w_r, w_bl, w_b, w_br) = if IGN_JITTER {
                blue_noise::fs_ign_weights(ign.next(forward))
            } else {
                (7.0 / 16.0, 3.0 / 16.0, 5.0 / 16.0, 1.0 / 16.0)
            };

            diffuse_kernel_4ch_opaque_2row!(
                forward,
                x,
                y,
                width,
                height,
                next_row_start,
                cur_row,
                next_row,
                diffuse_err_4ch,
                weights,
                adaptive,
                pixels,
                err_l,
                err_a,
                err_b,
                err_al,
                w_r,
                w_bl,
                w_b,
                w_br
            );
        }
        core::mem::swap(&mut cur_row, &mut next_row);
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[archmage::attune(_*_t)]
fn dither_image_rgba_alpha_ordered_rows_tier(
    token: Token,
    pixels: &[crate::packed::Rgba8],
    labs: &[OKLab],
    pal_alpha: &crate::simd::PaletteSimdAlpha,
    indices: &mut [u8],
    params: &DitherParams<'_>,
    transparent_index: Option<u8>,
    transparent_idx: u8,
    run_bias: f32,
    adaptive: bool,
    ign_jitter: bool,
    mpe_acc: Option<&mut MpeAccumulator>,
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    if ign_jitter {
        dither_rgba_alpha_ordered_rows::<_, true>(
            token,
            pixels,
            labs,
            pal_alpha,
            indices,
            params,
            transparent_index,
            transparent_idx,
            run_bias,
            adaptive,
            mpe_acc,
            stop,
        )
    } else {
        dither_rgba_alpha_ordered_rows::<_, false>(
            token,
            pixels,
            labs,
            pal_alpha,
            indices,
            params,
            transparent_index,
            transparent_idx,
            run_bias,
            adaptive,
            mpe_acc,
            stop,
        )
    }
}
