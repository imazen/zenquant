//! Temporal dithering kernels (3-channel RGB/binary-RGBA and 4-channel full-alpha RGBA).

extern crate alloc;

use alloc::vec;

use super::{POLL_PIXELS, transparent_sentinel};
use crate::blue_noise;
use crate::dither::{
    DitherMode, EdgeSpanRing, NeighborTable3ch, NeighborTableAlpha, adaptive_fallback_3ch,
    apply_ordered_run_bias_3ch, apply_ordered_run_bias_rgba_alpha, clamp_fs_ign_in_err_3ch,
    clamp_fs_ign_in_err_4ch, clamp_fs_in_err_3ch, clamp_fs_in_err_4ch, compute_dither_map_row,
    find_flat_exact_pixel, project_pixel_3ch, project_pixel_rgba_alpha, salt_guard_3ch,
    salt_guard_4ch,
};
use crate::error::{Result, check_stop};
use crate::oklab::OKLab;
use crate::packed::Pixel3ch;
use crate::palette::Palette;
use crate::simd::{self, PaletteSimdAlpha};

#[allow(clippy::too_many_arguments)]
#[archmage::attune(_*_t)]
pub(super) fn temporal_dither_rgb_tier(
    token: Token,
    pixels: &[crate::packed::Rgb8],
    labs: &[OKLab],
    weights: &[f32],
    palette: &Palette,
    nbrs_3ch: Option<&NeighborTable3ch>,
    width: usize,
    height: usize,
    mode: DitherMode,
    run_bias: f32,
    dither_strength: f32,
    prev_indices: Option<&[u8]>,
    tol_sq: f32,
    ref_lab: &mut [OKLab],
    locked_mask: &mut [u8],
    indices: &mut [u8],
    stop: &dyn enough::Stop,
) -> Result<()> {
    temporal_dither_3ch(
        token,
        pixels,
        labs,
        weights,
        palette,
        nbrs_3ch,
        width,
        height,
        mode,
        run_bias,
        dither_strength,
        prev_indices,
        tol_sq,
        ref_lab,
        locked_mask,
        indices,
        stop,
    )
}

#[allow(clippy::too_many_arguments)]
#[archmage::attune(_*_t)]
pub(super) fn temporal_dither_rgba_binary_tier(
    token: Token,
    pixels: &[crate::packed::Rgba8],
    labs: &[OKLab],
    weights: &[f32],
    palette: &Palette,
    nbrs_3ch: Option<&NeighborTable3ch>,
    width: usize,
    height: usize,
    mode: DitherMode,
    run_bias: f32,
    dither_strength: f32,
    prev_indices: Option<&[u8]>,
    tol_sq: f32,
    ref_lab: &mut [OKLab],
    locked_mask: &mut [u8],
    indices: &mut [u8],
    stop: &dyn enough::Stop,
) -> Result<()> {
    temporal_dither_3ch(
        token,
        pixels,
        labs,
        weights,
        palette,
        nbrs_3ch,
        width,
        height,
        mode,
        run_bias,
        dither_strength,
        prev_indices,
        tol_sq,
        ref_lab,
        locked_mask,
        indices,
        stop,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn temporal_dither_3ch<
    T: magetypes::simd::backends::F32x8Convert,
    P: Pixel3ch + crate::simd::SrgbPixel + PartialEq,
>(
    token: T,
    pixels: &[P],
    labs: &[OKLab],
    weights: &[f32],
    palette: &Palette,
    nbrs_3ch: Option<&NeighborTable3ch>,
    width: usize,
    height: usize,
    mode: DitherMode,
    run_bias: f32,
    dither_strength: f32,
    prev_indices: Option<&[u8]>,
    tol_sq: f32,
    ref_lab: &mut [OKLab],
    locked_mask: &mut [u8],
    indices: &mut [u8],
    stop: &dyn enough::Stop,
) -> Result<()> {
    let transparent_index = if P::HAS_BINARY_ALPHA {
        palette.transparent_index()
    } else {
        None
    };
    let transparent_idx = transparent_index.unwrap_or(0);
    let poll_stride = (POLL_PIXELS / width.max(1)).max(1);

    if mode == DitherMode::None {
        for y in 0..height {
            if y % poll_stride == 0 {
                check_stop(stop)?;
            }
            let row = y * width;
            for x in 0..width {
                let i = row + x;
                let p = pixels[i];
                if p.is_transparent() {
                    indices[i] = transparent_idx;
                    ref_lab[i] = transparent_sentinel();
                    locked_mask[i] = 1;
                    continue;
                }
                let orig = labs[i];
                if let Some(prev) = prev_indices
                    && orig.distance_sq(ref_lab[i]) <= tol_sq
                {
                    indices[i] = prev[i];
                    locked_mask[i] = 1;
                    continue;
                }
                let (r, g, b) = p.rgb();
                let seed = palette.nearest_cached(r, g, b);
                let chosen = simd::nearest_exact_seeded_simd(token, palette, orig, seed);
                indices[i] = chosen;
                ref_lab[i] = orig;
                locked_mask[i] = 0;
            }
        }
        return Ok(());
    }

    if matches!(mode, DitherMode::OrderedAdaptive | DitherMode::OrderedFast) {
        let nbrs = nbrs_3ch.expect("NeighborTable3ch must be built for ordered projection modes");
        if mode == DitherMode::OrderedAdaptive {
            return temporal_proj_ordered_3ch::<_, _, true>(
                token,
                pixels,
                labs,
                weights,
                palette,
                nbrs,
                width,
                height,
                run_bias,
                dither_strength,
                prev_indices,
                tol_sq,
                ref_lab,
                locked_mask,
                indices,
                poll_stride,
                stop,
            );
        }
        return temporal_proj_ordered_3ch::<_, _, false>(
            token,
            pixels,
            labs,
            weights,
            palette,
            nbrs,
            width,
            height,
            run_bias,
            dither_strength,
            prev_indices,
            tol_sq,
            ref_lab,
            locked_mask,
            indices,
            poll_stride,
            stop,
        );
    }

    if matches!(mode, DitherMode::BlueNoise | DitherMode::OrderedIgn) {
        if mode == DitherMode::OrderedIgn {
            return temporal_ordered_3ch::<_, _, true>(
                token,
                pixels,
                labs,
                weights,
                palette,
                width,
                height,
                run_bias,
                dither_strength,
                prev_indices,
                tol_sq,
                ref_lab,
                locked_mask,
                indices,
                poll_stride,
                stop,
            );
        }
        return temporal_ordered_3ch::<_, _, false>(
            token,
            pixels,
            labs,
            weights,
            palette,
            width,
            height,
            run_bias,
            dither_strength,
            prev_indices,
            tol_sq,
            ref_lab,
            locked_mask,
            indices,
            poll_stride,
            stop,
        );
    }

    if mode == DitherMode::FloydSteinbergIgn {
        temporal_diffuse_3ch::<_, _, true>(
            token,
            pixels,
            labs,
            weights,
            palette,
            transparent_index,
            transparent_idx,
            width,
            height,
            mode,
            run_bias,
            dither_strength,
            prev_indices,
            tol_sq,
            ref_lab,
            locked_mask,
            indices,
            poll_stride,
            stop,
        )
    } else {
        temporal_diffuse_3ch::<_, _, false>(
            token,
            pixels,
            labs,
            weights,
            palette,
            transparent_index,
            transparent_idx,
            width,
            height,
            mode,
            run_bias,
            dither_strength,
            prev_indices,
            tol_sq,
            ref_lab,
            locked_mask,
            indices,
            poll_stride,
            stop,
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn temporal_proj_ordered_3ch<
    T: magetypes::simd::backends::F32x8Convert,
    P: Pixel3ch,
    const THREE_COL: bool,
>(
    token: T,
    pixels: &[P],
    labs: &[OKLab],
    weights: &[f32],
    palette: &Palette,
    nbrs: &NeighborTable3ch,
    width: usize,
    height: usize,
    run_bias: f32,
    dither_strength: f32,
    prev_indices: Option<&[u8]>,
    tol_sq: f32,
    ref_lab: &mut [OKLab],
    locked_mask: &mut [u8],
    indices: &mut [u8],
    poll_stride: usize,
    stop: &dyn enough::Stop,
) -> Result<()> {
    let transparent_index = palette.transparent_index();
    let transparent_idx = transparent_index.unwrap_or(0);
    let entries = palette.entries_oklab();
    let has_cache = palette.has_nn_cache();
    let mut edge_ring = EdgeSpanRing::new(labs, width, height);

    for y in 0..height {
        if y % poll_stride == 0 {
            check_stop(stop)?;
        }
        if dither_strength > 0.0 {
            edge_ring.prepare_row(token, labs, y);
        }
        let row = y * width;
        let mut prev_index: Option<u8> = None;
        for x in 0..width {
            let i = row + x;
            let p = pixels[i];
            if p.is_transparent() {
                indices[i] = transparent_idx;
                ref_lab[i] = transparent_sentinel();
                locked_mask[i] = u8::from(prev_indices.is_some_and(|pr| pr[i] == transparent_idx));
                prev_index = Some(transparent_idx);
                continue;
            }
            let orig = labs[i];
            if let Some(prev) = prev_indices
                && orig.distance_sq(ref_lab[i]) <= tol_sq
            {
                let chosen = prev[i];
                indices[i] = chosen;
                locked_mask[i] = 1;
                prev_index = Some(chosen);
                continue;
            }
            let (c0, d0) = if has_cache {
                let (r, g, b) = p.rgb();
                let seed = palette.nearest_cached(r, g, b);
                simd::nearest_exact_seeded_with_dist_simd(token, palette, orig, seed)
            } else {
                let c = simd::palette_nearest_with_token(token, palette.simd_layout(), orig);
                (c, orig.distance_sq(entries[c as usize]))
            };
            let best = if d0 < 1e-7 || dither_strength <= 0.0 {
                c0
            } else {
                let eff_strength = dither_strength * edge_ring.scale_at(x);
                project_pixel_3ch::<_, THREE_COL>(
                    token,
                    x,
                    y,
                    orig,
                    c0,
                    d0,
                    entries,
                    nbrs,
                    eff_strength,
                )
            };
            let w = if run_bias > 0.0 { weights[i] } else { 1.0 };
            let chosen = apply_ordered_run_bias_3ch(
                orig,
                best,
                prev_index,
                transparent_index,
                entries,
                run_bias,
                w,
            );
            indices[i] = chosen;
            ref_lab[i] = orig;
            locked_mask[i] = 0;
            prev_index = Some(chosen);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn temporal_ordered_3ch<
    T: magetypes::simd::backends::F32x8Convert,
    P: Pixel3ch,
    const USE_IGN: bool,
>(
    token: T,
    pixels: &[P],
    labs: &[OKLab],
    weights: &[f32],
    palette: &Palette,
    width: usize,
    height: usize,
    run_bias: f32,
    dither_strength: f32,
    prev_indices: Option<&[u8]>,
    tol_sq: f32,
    ref_lab: &mut [OKLab],
    locked_mask: &mut [u8],
    indices: &mut [u8],
    poll_stride: usize,
    stop: &dyn enough::Stop,
) -> Result<()> {
    let transparent_index = palette.transparent_index();
    let transparent_idx = transparent_index.unwrap_or(0);
    let entries = palette.entries_oklab();
    let has_cache = palette.has_nn_cache();
    let mut dither_map_row = vec![1.0f32; width];
    let noise_l = dither_strength * 0.15;
    let noise_ab = dither_strength * 0.06;
    for y in 0..height {
        if y % poll_stride == 0 {
            check_stop(stop)?;
        }
        let row = y * width;
        let mut row_map_ready = false;
        let mut prev_index: Option<u8> = None;
        let mut ign = blue_noise::IgnRow::new(y, width, true);
        for x in 0..width {
            let i = row + x;
            let p = pixels[i];
            if p.is_transparent() {
                if USE_IGN {
                    ign.advance(true);
                }
                indices[i] = transparent_idx;
                ref_lab[i] = transparent_sentinel();
                locked_mask[i] = 1;
                prev_index = Some(transparent_idx);
                continue;
            }
            let orig = labs[i];
            if let Some(prev) = prev_indices
                && orig.distance_sq(ref_lab[i]) <= tol_sq
            {
                if USE_IGN {
                    ign.advance(true);
                }
                let chosen = prev[i];
                indices[i] = chosen;
                locked_mask[i] = 1;
                prev_index = Some(chosen);
                continue;
            }
            if !row_map_ready {
                compute_dither_map_row(token, labs, width, height, y, &mut dither_map_row);
                row_map_ready = true;
            }
            let raw_t = if USE_IGN {
                ign.next(true)
            } else {
                blue_noise::threshold(x, y)
            };
            let t = raw_t * dither_map_row[x];
            let noisy = OKLab::new(
                (orig.l + t * noise_l).clamp(-0.05, 1.05),
                (orig.a + t * noise_ab).clamp(-0.55, 0.55),
                (orig.b + t * noise_ab).clamp(-0.55, 0.55),
            );
            let best = if has_cache {
                let (r, g, b) = p.rgb();
                let seed = palette.nearest_cached(r, g, b);
                simd::nearest_seeded_oklab_fallback_simd(token, palette, noisy, seed).0
            } else {
                simd::palette_nearest_with_token(token, palette.simd_layout(), noisy)
            };
            let w = if run_bias > 0.0 { weights[i] } else { 1.0 };
            let chosen = apply_ordered_run_bias_3ch(
                noisy,
                best,
                prev_index,
                transparent_index,
                entries,
                run_bias,
                w,
            );
            indices[i] = chosen;
            ref_lab[i] = orig;
            locked_mask[i] = 0;
            prev_index = Some(chosen);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn temporal_diffuse_3ch<
    T: magetypes::simd::backends::F32x8Convert,
    P: Pixel3ch + PartialEq,
    const IGN_JITTER: bool,
>(
    token: T,
    pixels: &[P],
    labs: &[OKLab],
    weights: &[f32],
    palette: &Palette,
    transparent_index: Option<u8>,
    transparent_idx: u8,
    width: usize,
    height: usize,
    mode: DitherMode,
    run_bias: f32,
    dither_strength: f32,
    prev_indices: Option<&[u8]>,
    tol_sq: f32,
    ref_lab: &mut [OKLab],
    locked_mask: &mut [u8],
    indices: &mut [u8],
    poll_stride: usize,
    stop: &dyn enough::Stop,
) -> Result<()> {
    let entries = palette.entries_oklab();
    let adaptive = matches!(
        mode,
        DitherMode::Adaptive | DitherMode::SierraLite | DitherMode::Linear | DitherMode::Ordered
    );
    let is_fs_quality = matches!(
        mode,
        DitherMode::FloydSteinberg | DitherMode::FloydSteinbergIgn
    );
    let use_sierra = mode == DitherMode::SierraLite;
    let linear = mode == DitherMode::Linear;
    let use_fallback =
        matches!(mode, DitherMode::Adaptive | DitherMode::SierraLite) && dither_strength > 0.4;
    let use_damping =
        matches!(mode, DitherMode::Adaptive | DitherMode::SierraLite) && dither_strength > 0.3;
    let max_err_sq = 0.005 * dither_strength;

    let mut cur_err = vec![[0.0f32; 3]; width];
    let mut next_err = vec![[0.0f32; 3]; width];

    for y in 0..height {
        if y % poll_stride == 0 {
            check_stop(stop)?;
        }
        let row_start = y * width;
        let has_next = y + 1 < height;
        let forward = linear || y % 2 == 0;

        let mut carry_l = 0.0f32;
        let mut carry_a = 0.0f32;
        let mut carry_b = 0.0f32;
        let mut nr_prev_l = 0.0f32;
        let mut nr_prev_a = 0.0f32;
        let mut nr_prev_b = 0.0f32;
        let mut nr_curr_l = 0.0f32;
        let mut nr_curr_a = 0.0f32;
        let mut nr_curr_b = 0.0f32;
        let mut prev_idx_run: Option<u8> = None;
        let mut ign = blue_noise::IgnRow::new(y, width, forward);

        for step in 0..width {
            let x = if forward { step } else { width - 1 - step };
            let i = row_start + x;
            let p = pixels[i];

            let (chosen, mut err_l, mut err_a, mut err_b) = if p.is_transparent() {
                ref_lab[i] = transparent_sentinel();
                locked_mask[i] = 1;
                (transparent_idx, 0.0, 0.0, 0.0)
            } else {
                let orig = labs[i];
                let locked = prev_indices.is_some() && orig.distance_sq(ref_lab[i]) <= tol_sq;
                if locked {
                    let c = prev_indices.unwrap()[i];
                    let cl = entries[c as usize];
                    locked_mask[i] = 1;
                    (
                        c,
                        (orig.l - cl.l) * dither_strength,
                        (orig.a - cl.a) * dither_strength,
                        (orig.b - cl.b) * dither_strength,
                    )
                } else {
                    let ce = cur_err[x];
                    let w_in = if adaptive { weights[i] } else { 1.0 };
                    let in_l = (ce[0] + carry_l) * w_in;
                    let in_a = (ce[1] + carry_a) * w_in;
                    let in_b = (ce[2] + carry_b) * w_in;
                    let current = if is_fs_quality {
                        if IGN_JITTER {
                            clamp_fs_ign_in_err_3ch(orig, in_l, in_a, in_b)
                        } else {
                            clamp_fs_in_err_3ch(orig, in_l, in_a, in_b)
                        }
                    } else {
                        OKLab::new(
                            (orig.l + in_l).clamp(-0.05, 1.05),
                            (orig.a + in_a).clamp(-0.55, 0.55),
                            (orig.b + in_b).clamp(-0.55, 0.55),
                        )
                    };

                    let (r, g, b) = p.rgb();
                    let seed = palette.nearest_cached(r, g, b);
                    let row_px = &pixels[row_start..row_start + width];
                    let flat_exact_idx = if IGN_JITTER && is_fs_quality {
                        find_flat_exact_pixel(token, palette, row_px, x, orig, seed, true)
                    } else {
                        None
                    };
                    let flat_exact = flat_exact_idx.is_some();
                    let (best, best_dist, salt_guarded) = if let Some(exact_idx) = flat_exact_idx {
                        (exact_idx, 0.0, false)
                    } else {
                        let (dithered_best, dithered_dist) =
                            simd::nearest_seeded_oklab_fallback_simd(token, palette, current, seed);

                        if IGN_JITTER && is_fs_quality {
                            salt_guard_3ch(
                                token,
                                palette,
                                orig,
                                current,
                                seed,
                                true,
                                dithered_best,
                                dithered_dist,
                            )
                        } else if use_fallback {
                            adaptive_fallback_3ch(
                                token,
                                palette,
                                orig,
                                current,
                                seed,
                                true,
                                dithered_best,
                                dithered_dist,
                            )
                        } else {
                            (dithered_best, dithered_dist, false)
                        }
                    };

                    let c = if run_bias > 0.0 && !salt_guarded && !flat_exact {
                        let w = weights[i];
                        let threshold = run_bias * best_dist * 2.0 * (1.1 - w);
                        let mut alt = best;
                        if let Some(pr) = prev_idx_run
                            && (!P::HAS_BINARY_ALPHA || Some(pr) != transparent_index)
                        {
                            let d = current.distance_sq(entries[pr as usize]);
                            if d < best_dist + threshold && d < best_dist {
                                alt = pr;
                            }
                        }
                        alt
                    } else {
                        best
                    };

                    ref_lab[i] = orig;
                    locked_mask[i] = 0;
                    let cl = entries[c as usize];
                    let err_scale = if flat_exact {
                        0.0
                    } else if salt_guarded {
                        dither_strength * 0.5
                    } else {
                        dither_strength
                    };
                    (
                        c,
                        (current.l - cl.l) * err_scale,
                        (current.a - cl.a) * err_scale,
                        (current.b - cl.b) * err_scale,
                    )
                }
            };

            indices[i] = chosen;
            prev_idx_run = Some(chosen);

            if use_damping {
                let err_mag = err_l * err_l + err_a * err_a + err_b * err_b;
                if err_mag > max_err_sq {
                    err_l *= 0.75;
                    err_a *= 0.75;
                    err_b *= 0.75;
                }
            }

            let (w_r, w_bl, w_b, w_br) = if IGN_JITTER {
                if p.is_transparent() {
                    ign.advance(forward);
                    (0.0, 0.0, 0.0, 0.0)
                } else {
                    blue_noise::fs_ign_weights(ign.next(forward))
                }
            } else {
                (7.0 / 16.0, 3.0 / 16.0, 5.0 / 16.0, 1.0 / 16.0)
            };
            let w_right = if use_sierra { 0.5 } else { w_r };
            carry_l = err_l * w_right;
            carry_a = err_a * w_right;
            carry_b = err_b * w_right;

            if has_next {
                if use_sierra {
                    let ql = err_l * 0.25;
                    let qa = err_a * 0.25;
                    let qb = err_b * 0.25;
                    if forward {
                        if x > 0 {
                            next_err[x - 1] = [nr_prev_l + ql, nr_prev_a + qa, nr_prev_b + qb];
                        }
                    } else if x + 1 < width {
                        next_err[x + 1] = [nr_prev_l + ql, nr_prev_a + qa, nr_prev_b + qb];
                    }
                    nr_prev_l = ql;
                    nr_prev_a = qa;
                    nr_prev_b = qb;
                } else {
                    if forward {
                        if x > 0 {
                            next_err[x - 1] = [
                                nr_prev_l + err_l * w_bl,
                                nr_prev_a + err_a * w_bl,
                                nr_prev_b + err_b * w_bl,
                            ];
                        }
                    } else if x + 1 < width {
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
        }
        if has_next {
            if forward {
                next_err[width - 1] = [nr_prev_l, nr_prev_a, nr_prev_b];
            } else {
                next_err[0] = [nr_prev_l, nr_prev_a, nr_prev_b];
            }
        }
        core::mem::swap(&mut cur_err, &mut next_err);
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[archmage::attune(_*_t)]
pub(super) fn temporal_dither_rgba_alpha_tier(
    token: Token,
    pixels: &[crate::packed::Rgba8],
    labs: &[OKLab],
    weights: &[f32],
    palette: &Palette,
    pal_alpha: &PaletteSimdAlpha,
    nbrs_alpha: Option<&NeighborTableAlpha>,
    width: usize,
    height: usize,
    mode: DitherMode,
    run_bias: f32,
    dither_strength: f32,
    prev_indices: Option<&[u8]>,
    tol: f32,
    tol_sq: f32,
    ref_lab: &mut [OKLab],
    ref_alpha: &mut [f32],
    locked_mask: &mut [u8],
    indices: &mut [u8],
    stop: &dyn enough::Stop,
) -> Result<()> {
    let transparent_idx = palette.transparent_index().unwrap_or(0);
    let poll_stride = (POLL_PIXELS / width.max(1)).max(1);

    if mode == DitherMode::None {
        for y in 0..height {
            if y % poll_stride == 0 {
                check_stop(stop)?;
            }
            let row = y * width;
            for x in 0..width {
                let i = row + x;
                let p = pixels[i];
                if p.a == 0 {
                    indices[i] = transparent_idx;
                    ref_lab[i] = transparent_sentinel();
                    ref_alpha[i] = 0.0;
                    locked_mask[i] = 1;
                    continue;
                }
                let orig = labs[i];
                let orig_a = p.a as f32 / 255.0;
                if let Some(prev) = prev_indices
                    && orig.distance_sq(ref_lab[i]) <= tol_sq
                    && (orig_a - ref_alpha[i]).abs() <= tol
                {
                    indices[i] = prev[i];
                    locked_mask[i] = 1;
                    continue;
                }
                let chosen =
                    simd::nearest_alpha_for_pixel_simd(token, pal_alpha, orig, orig_a, p.a == 255);
                indices[i] = chosen;
                ref_lab[i] = orig;
                ref_alpha[i] = orig_a;
                locked_mask[i] = 0;
            }
        }
        return Ok(());
    }

    if matches!(mode, DitherMode::OrderedAdaptive | DitherMode::OrderedFast) {
        let nbrs =
            nbrs_alpha.expect("NeighborTableAlpha must be built for ordered projection modes");
        if mode == DitherMode::OrderedAdaptive {
            return temporal_proj_ordered_rgba_alpha::<_, true>(
                token,
                pixels,
                labs,
                weights,
                palette,
                pal_alpha,
                nbrs,
                width,
                height,
                run_bias,
                dither_strength,
                prev_indices,
                tol,
                tol_sq,
                ref_lab,
                ref_alpha,
                locked_mask,
                indices,
                poll_stride,
                stop,
            );
        }
        return temporal_proj_ordered_rgba_alpha::<_, false>(
            token,
            pixels,
            labs,
            weights,
            palette,
            pal_alpha,
            nbrs,
            width,
            height,
            run_bias,
            dither_strength,
            prev_indices,
            tol,
            tol_sq,
            ref_lab,
            ref_alpha,
            locked_mask,
            indices,
            poll_stride,
            stop,
        );
    }

    if matches!(mode, DitherMode::BlueNoise | DitherMode::OrderedIgn) {
        if mode == DitherMode::OrderedIgn {
            return temporal_ordered_rgba_alpha::<_, true>(
                token,
                pixels,
                labs,
                weights,
                palette,
                pal_alpha,
                width,
                height,
                run_bias,
                dither_strength,
                prev_indices,
                tol,
                tol_sq,
                ref_lab,
                ref_alpha,
                locked_mask,
                indices,
                poll_stride,
                stop,
            );
        }
        return temporal_ordered_rgba_alpha::<_, false>(
            token,
            pixels,
            labs,
            weights,
            palette,
            pal_alpha,
            width,
            height,
            run_bias,
            dither_strength,
            prev_indices,
            tol,
            tol_sq,
            ref_lab,
            ref_alpha,
            locked_mask,
            indices,
            poll_stride,
            stop,
        );
    }

    if mode == DitherMode::FloydSteinbergIgn {
        temporal_diffuse_rgba_alpha::<_, true>(
            token,
            pixels,
            labs,
            weights,
            palette,
            pal_alpha,
            transparent_idx,
            width,
            height,
            mode,
            dither_strength,
            prev_indices,
            tol,
            tol_sq,
            ref_lab,
            ref_alpha,
            locked_mask,
            indices,
            poll_stride,
            stop,
        )
    } else {
        temporal_diffuse_rgba_alpha::<_, false>(
            token,
            pixels,
            labs,
            weights,
            palette,
            pal_alpha,
            transparent_idx,
            width,
            height,
            mode,
            dither_strength,
            prev_indices,
            tol,
            tol_sq,
            ref_lab,
            ref_alpha,
            locked_mask,
            indices,
            poll_stride,
            stop,
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn temporal_proj_ordered_rgba_alpha<
    T: magetypes::simd::backends::F32x8Convert,
    const THREE_COL: bool,
>(
    token: T,
    pixels: &[crate::packed::Rgba8],
    labs: &[OKLab],
    weights: &[f32],
    palette: &Palette,
    pal_alpha: &PaletteSimdAlpha,
    nbrs: &NeighborTableAlpha,
    width: usize,
    height: usize,
    run_bias: f32,
    dither_strength: f32,
    prev_indices: Option<&[u8]>,
    tol: f32,
    tol_sq: f32,
    ref_lab: &mut [OKLab],
    ref_alpha: &mut [f32],
    locked_mask: &mut [u8],
    indices: &mut [u8],
    poll_stride: usize,
    stop: &dyn enough::Stop,
) -> Result<()> {
    let transparent_index = palette.transparent_index();
    let transparent_idx = transparent_index.unwrap_or(0);
    let entries = palette.entries_oklab();
    let entries_rgba = palette.entries_rgba();
    let mut edge_ring = EdgeSpanRing::new(labs, width, height);

    for y in 0..height {
        if y % poll_stride == 0 {
            check_stop(stop)?;
        }
        if dither_strength > 0.0 {
            edge_ring.prepare_row(token, labs, y);
        }
        let row = y * width;
        let mut prev_index: Option<u8> = None;
        for x in 0..width {
            let i = row + x;
            let p = pixels[i];
            if p.a == 0 {
                indices[i] = transparent_idx;
                ref_lab[i] = transparent_sentinel();
                ref_alpha[i] = 0.0;
                locked_mask[i] = u8::from(prev_indices.is_some_and(|pr| pr[i] == transparent_idx));
                prev_index = Some(transparent_idx);
                continue;
            }
            let orig = labs[i];
            let orig_a = p.a as f32 / 255.0;
            if let Some(prev) = prev_indices
                && orig.distance_sq(ref_lab[i]) <= tol_sq
                && (orig_a - ref_alpha[i]).abs() <= tol
            {
                let chosen = prev[i];
                indices[i] = chosen;
                locked_mask[i] = 1;
                prev_index = Some(chosen);
                continue;
            }
            let req_opaque = p.a == 255;
            let c0 = simd::nearest_alpha_for_pixel_simd(token, pal_alpha, orig, orig_a, req_opaque);
            let eff_strength = if dither_strength > 0.0 {
                dither_strength * edge_ring.scale_at(x)
            } else {
                0.0
            };
            let best = project_pixel_rgba_alpha::<THREE_COL>(
                x,
                y,
                orig,
                orig_a,
                req_opaque,
                c0,
                entries,
                entries_rgba,
                nbrs,
                eff_strength,
            );
            let w = if run_bias > 0.0 { weights[i] } else { 1.0 };
            let chosen = apply_ordered_run_bias_rgba_alpha(
                orig.with_alpha(orig_a),
                req_opaque,
                best,
                prev_index,
                transparent_index,
                entries,
                entries_rgba,
                run_bias,
                w,
            );
            indices[i] = chosen;
            ref_lab[i] = orig;
            ref_alpha[i] = orig_a;
            locked_mask[i] = 0;
            prev_index = Some(chosen);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn temporal_ordered_rgba_alpha<T: magetypes::simd::backends::F32x8Convert, const USE_IGN: bool>(
    token: T,
    pixels: &[crate::packed::Rgba8],
    labs: &[OKLab],
    weights: &[f32],
    palette: &Palette,
    pal_alpha: &PaletteSimdAlpha,
    width: usize,
    height: usize,
    run_bias: f32,
    dither_strength: f32,
    prev_indices: Option<&[u8]>,
    tol: f32,
    tol_sq: f32,
    ref_lab: &mut [OKLab],
    ref_alpha: &mut [f32],
    locked_mask: &mut [u8],
    indices: &mut [u8],
    poll_stride: usize,
    stop: &dyn enough::Stop,
) -> Result<()> {
    let transparent_index = palette.transparent_index();
    let transparent_idx = transparent_index.unwrap_or(0);
    let entries = palette.entries_oklab();
    let entries_rgba = palette.entries_rgba();
    let mut dither_map_row = vec![1.0f32; width];
    let noise_l = dither_strength * 0.15;
    let noise_ab = dither_strength * 0.06;
    let noise_al = dither_strength * 0.10;
    for y in 0..height {
        if y % poll_stride == 0 {
            check_stop(stop)?;
        }
        let row = y * width;
        let mut row_map_ready = false;
        let mut prev_index: Option<u8> = None;
        let mut ign = blue_noise::IgnRow::new(y, width, true);
        for x in 0..width {
            let i = row + x;
            let p = pixels[i];
            if p.a == 0 {
                if USE_IGN {
                    ign.advance(true);
                }
                indices[i] = transparent_idx;
                ref_lab[i] = transparent_sentinel();
                ref_alpha[i] = 0.0;
                locked_mask[i] = 1;
                prev_index = Some(transparent_idx);
                continue;
            }
            let orig = labs[i];
            let orig_a = p.a as f32 / 255.0;
            if let Some(prev) = prev_indices
                && orig.distance_sq(ref_lab[i]) <= tol_sq
                && (orig_a - ref_alpha[i]).abs() <= tol
            {
                if USE_IGN {
                    ign.advance(true);
                }
                let chosen = prev[i];
                indices[i] = chosen;
                locked_mask[i] = 1;
                prev_index = Some(chosen);
                continue;
            }
            if !row_map_ready {
                compute_dither_map_row(token, labs, width, height, y, &mut dither_map_row);
                row_map_ready = true;
            }
            let raw_t = if USE_IGN {
                ign.next(true)
            } else {
                blue_noise::threshold(x, y)
            };
            let t = raw_t * dither_map_row[x];
            let noisy = OKLab::new(
                (orig.l + t * noise_l).clamp(-0.05, 1.05),
                (orig.a + t * noise_ab).clamp(-0.55, 0.55),
                (orig.b + t * noise_ab).clamp(-0.55, 0.55),
            );
            let require_opaque = p.a == 255;
            let noisy_a = if require_opaque {
                1.0
            } else {
                (orig_a + t * noise_al).clamp(0.0, 1.0)
            };
            let best = simd::nearest_alpha_for_pixel_simd(
                token,
                pal_alpha,
                noisy,
                noisy_a,
                require_opaque,
            );
            let w = if run_bias > 0.0 { weights[i] } else { 1.0 };
            let chosen = apply_ordered_run_bias_rgba_alpha(
                noisy.with_alpha(noisy_a),
                require_opaque,
                best,
                prev_index,
                transparent_index,
                entries,
                entries_rgba,
                run_bias,
                w,
            );
            indices[i] = chosen;
            ref_lab[i] = orig;
            ref_alpha[i] = orig_a;
            locked_mask[i] = 0;
            prev_index = Some(chosen);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn temporal_diffuse_rgba_alpha<
    T: magetypes::simd::backends::F32x8Convert,
    const IGN_JITTER: bool,
>(
    token: T,
    pixels: &[crate::packed::Rgba8],
    labs: &[OKLab],
    weights: &[f32],
    palette: &Palette,
    pal_alpha: &PaletteSimdAlpha,
    transparent_idx: u8,
    width: usize,
    height: usize,
    mode: DitherMode,
    dither_strength: f32,
    prev_indices: Option<&[u8]>,
    tol: f32,
    tol_sq: f32,
    ref_lab: &mut [OKLab],
    ref_alpha: &mut [f32],
    locked_mask: &mut [u8],
    indices: &mut [u8],
    poll_stride: usize,
    stop: &dyn enough::Stop,
) -> Result<()> {
    let entries = palette.entries_oklab();
    let entries_rgba = palette.entries_rgba();
    let adaptive = matches!(
        mode,
        DitherMode::Adaptive | DitherMode::SierraLite | DitherMode::Linear | DitherMode::Ordered
    );
    let is_fs_quality = matches!(
        mode,
        DitherMode::FloydSteinberg | DitherMode::FloydSteinbergIgn
    );
    let use_sierra = mode == DitherMode::SierraLite;
    let linear = mode == DitherMode::Linear;
    let use_damping =
        matches!(mode, DitherMode::Adaptive | DitherMode::SierraLite) && dither_strength > 0.3;
    let max_err_sq = 0.005 * dither_strength;

    let mut cur_err = vec![[0.0f32; 4]; width];
    let mut next_err = vec![[0.0f32; 4]; width];

    for y in 0..height {
        if y % poll_stride == 0 {
            check_stop(stop)?;
        }
        let row_start = y * width;
        let has_next = y + 1 < height;
        let forward = linear || y % 2 == 0;

        let mut carry = [0.0f32; 4];
        let mut nr_prev = [0.0f32; 4];
        let mut nr_curr = [0.0f32; 4];
        let mut ign = blue_noise::IgnRow::new(y, width, forward);

        for step in 0..width {
            let x = if forward { step } else { width - 1 - step };
            let i = row_start + x;
            let p = pixels[i];

            let (chosen, mut err) = if p.a == 0 {
                ref_lab[i] = transparent_sentinel();
                ref_alpha[i] = 0.0;
                locked_mask[i] = 1;
                (transparent_idx, [0.0; 4])
            } else {
                let orig = labs[i];
                let orig_a = p.a as f32 / 255.0;
                let locked = prev_indices.is_some()
                    && orig.distance_sq(ref_lab[i]) <= tol_sq
                    && (orig_a - ref_alpha[i]).abs() <= tol;
                if locked {
                    let c = prev_indices.unwrap()[i];
                    let cl = entries[c as usize];
                    let cal = entries_rgba[c as usize][3] as f32 / 255.0;
                    locked_mask[i] = 1;
                    (
                        c,
                        [
                            (orig.l - cl.l) * dither_strength,
                            (orig.a - cl.a) * dither_strength,
                            (orig.b - cl.b) * dither_strength,
                            (orig_a - cal) * dither_strength,
                        ],
                    )
                } else {
                    let ce = cur_err[x];
                    let w_in = if adaptive { weights[i] } else { 1.0 };
                    let require_opaque = p.a == 255;
                    let in_l = (ce[0] + carry[0]) * w_in;
                    let in_a = (ce[1] + carry[1]) * w_in;
                    let in_b = (ce[2] + carry[2]) * w_in;
                    let in_al = (ce[3] + carry[3]) * w_in;
                    let (current, cur_al) = if is_fs_quality {
                        if IGN_JITTER {
                            clamp_fs_ign_in_err_4ch(
                                orig,
                                orig_a,
                                in_l,
                                in_a,
                                in_b,
                                in_al,
                                require_opaque,
                            )
                        } else {
                            clamp_fs_in_err_4ch(
                                orig,
                                orig_a,
                                in_l,
                                in_a,
                                in_b,
                                in_al,
                                require_opaque,
                            )
                        }
                    } else {
                        (
                            OKLab::new(
                                (orig.l + in_l).clamp(-0.05, 1.05),
                                (orig.a + in_a).clamp(-0.55, 0.55),
                                (orig.b + in_b).clamp(-0.55, 0.55),
                            ),
                            if require_opaque {
                                1.0
                            } else {
                                (orig_a + in_al).clamp(0.0, 1.0)
                            },
                        )
                    };

                    let dith_c = simd::nearest_alpha_for_pixel_simd(
                        token,
                        pal_alpha,
                        current,
                        cur_al,
                        require_opaque,
                    );
                    let (c, salt_guarded) = if IGN_JITTER && is_fs_quality {
                        salt_guard_4ch(
                            token,
                            pal_alpha,
                            entries,
                            entries_rgba,
                            orig,
                            orig_a,
                            require_opaque,
                            dith_c,
                        )
                    } else {
                        (dith_c, false)
                    };
                    ref_lab[i] = orig;
                    ref_alpha[i] = orig_a;
                    locked_mask[i] = 0;

                    let cl = entries[c as usize];
                    let cal = entries_rgba[c as usize][3] as f32 / 255.0;
                    let err_scale = if salt_guarded {
                        dither_strength * 0.5
                    } else {
                        dither_strength
                    };
                    (
                        c,
                        [
                            (current.l - cl.l) * err_scale,
                            (current.a - cl.a) * err_scale,
                            (current.b - cl.b) * err_scale,
                            (cur_al - cal) * err_scale,
                        ],
                    )
                }
            };

            indices[i] = chosen;

            if use_damping {
                let err_mag = err[0] * err[0] + err[1] * err[1] + err[2] * err[2] + err[3] * err[3];
                if err_mag > max_err_sq {
                    for e in &mut err {
                        *e *= 0.75;
                    }
                }
            }

            let (w_r, w_bl, w_b, w_br) = if IGN_JITTER {
                if p.a == 0 {
                    ign.advance(forward);
                    (0.0, 0.0, 0.0, 0.0)
                } else {
                    blue_noise::fs_ign_weights(ign.next(forward))
                }
            } else {
                (7.0 / 16.0, 3.0 / 16.0, 5.0 / 16.0, 1.0 / 16.0)
            };
            let w_right = if use_sierra { 0.5 } else { w_r };
            carry = [
                err[0] * w_right,
                err[1] * w_right,
                err[2] * w_right,
                err[3] * w_right,
            ];

            if has_next {
                if use_sierra {
                    let q = [err[0] * 0.25, err[1] * 0.25, err[2] * 0.25, err[3] * 0.25];
                    if forward {
                        if x > 0 {
                            next_err[x - 1] = [
                                nr_prev[0] + q[0],
                                nr_prev[1] + q[1],
                                nr_prev[2] + q[2],
                                nr_prev[3] + q[3],
                            ];
                        }
                    } else if x + 1 < width {
                        next_err[x + 1] = [
                            nr_prev[0] + q[0],
                            nr_prev[1] + q[1],
                            nr_prev[2] + q[2],
                            nr_prev[3] + q[3],
                        ];
                    }
                    nr_prev = q;
                } else {
                    if forward {
                        if x > 0 {
                            next_err[x - 1] = [
                                nr_prev[0] + err[0] * w_bl,
                                nr_prev[1] + err[1] * w_bl,
                                nr_prev[2] + err[2] * w_bl,
                                nr_prev[3] + err[3] * w_bl,
                            ];
                        }
                    } else if x + 1 < width {
                        next_err[x + 1] = [
                            nr_prev[0] + err[0] * w_bl,
                            nr_prev[1] + err[1] * w_bl,
                            nr_prev[2] + err[2] * w_bl,
                            nr_prev[3] + err[3] * w_bl,
                        ];
                    }
                    nr_prev = [
                        nr_curr[0] + err[0] * w_b,
                        nr_curr[1] + err[1] * w_b,
                        nr_curr[2] + err[2] * w_b,
                        nr_curr[3] + err[3] * w_b,
                    ];
                    nr_curr = [err[0] * w_br, err[1] * w_br, err[2] * w_br, err[3] * w_br];
                }
            }
        }
        if has_next {
            if forward {
                next_err[width - 1] = nr_prev;
            } else {
                next_err[0] = nr_prev;
            }
        }
        core::mem::swap(&mut cur_err, &mut next_err);
    }

    Ok(())
}
