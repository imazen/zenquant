//! Position-deterministic ordered dithering (64×64 blue noise and Interleaved Gradient Noise).

extern crate alloc;
use alloc::vec;
use alloc::vec::Vec;
use whereat::ResultAtExt;

use super::dither_map::{compute_dither_map, compute_dither_map_row};
use super::{DitherParams, RowPoll};
use crate::blue_noise;
use crate::metric::MpeAccumulator;
use crate::oklab::OKLab;
use crate::packed::Pixel3ch;

/// Blue noise (`USE_IGN = false`) or Interleaved Gradient Noise (`USE_IGN = true`)
/// ordered dithering for 3-channel RGB or binary-transparency RGBA images.
///
/// Each pixel gets a position-deterministic threshold modulated by the
/// edge-aware dither map. No error propagation — each pixel is independent
/// when `run_priority == Quality`.
pub(super) fn dither_image_ordered_noise<
    P: Pixel3ch + crate::simd::SrgbPixel,
    const USE_IGN: bool,
>(
    pixels: &[P],
    params: &DitherParams<'_>,
    mut mpe_acc: Option<&mut MpeAccumulator>,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<u8>> {
    let DitherParams {
        width,
        height,
        weights,
        palette,
        run_priority,
        dither_strength,
        precomputed_labs,
        ..
    } = *params;
    let transparent_index = if P::HAS_BINARY_ALPHA {
        palette.transparent_index()
    } else {
        None
    };
    let transparent_idx = transparent_index.unwrap_or(0);
    let run_bias = run_priority.bias();

    let owned_labs;
    let labs = if let Some(labs) = precomputed_labs {
        labs
    } else {
        owned_labs =
            crate::simd::batch_oklab_with_transform_and_stop(pixels, palette.transform(), stop)
                .at()?;
        &owned_labs
    };
    let dither_map = compute_dither_map(labs, width, height, stop).at()?;
    let mut indices = vec![0u8; pixels.len()];

    // Noise scales: L has wider perceptual range than a,b
    let noise_l = dither_strength * 0.15;
    let noise_ab = dither_strength * 0.06;

    let mut poll = RowPoll::new(width, stop);
    for y in 0..height {
        poll.check(y, stop)?;
        let mut prev_index: Option<u8> = None;
        let mut ign = blue_noise::IgnRow::new(y, width, true);

        for x in 0..width {
            RowPoll::check_step(x, stop)?;
            let idx = y * width + x;
            let p = pixels[idx];

            if p.is_transparent() {
                if USE_IGN {
                    ign.advance(true);
                }
                indices[idx] = transparent_idx;
                prev_index = Some(transparent_idx);
                continue;
            }

            let raw_t = if USE_IGN {
                ign.next(true)
            } else {
                blue_noise::threshold(x, y)
            };
            let orig_lab = labs[idx];
            let t = raw_t * dither_map[idx];

            let noisy = OKLab::new(
                (orig_lab.l + t * noise_l).clamp(-0.05, 1.05),
                (orig_lab.a + t * noise_ab).clamp(-0.55, 0.55),
                (orig_lab.b + t * noise_ab).clamp(-0.55, 0.55),
            );

            let (r, g, b) = p.rgb();
            let seed = palette.nearest_cached(r, g, b);
            let seed2 = palette.nearest_cached_oklab(noisy);
            let best = palette.nearest_seeded_2(noisy, seed, seed2);

            let chosen = if run_bias > 0.0 {
                if let Some(prev) = prev_index
                    && (!P::HAS_BINARY_ALPHA || Some(prev) != transparent_index)
                {
                    let best_lab = palette.entries_oklab()[best as usize];
                    let prev_dist = noisy.distance_sq(palette.entries_oklab()[prev as usize]);
                    let best_dist = noisy.distance_sq(best_lab);
                    let w = weights[idx];
                    let threshold = run_bias * best_dist * 2.0 * (1.1 - w);
                    if prev_dist < best_dist + threshold {
                        prev
                    } else {
                        best
                    }
                } else {
                    best
                }
            } else {
                best
            };

            indices[idx] = chosen;
            prev_index = Some(chosen);

            if let Some(acc) = mpe_acc.as_deref_mut() {
                let chosen_lab = palette.entries_oklab()[chosen as usize];
                acc.accumulate_xy(x, y, orig_lab, chosen_lab, weights[idx]);
            }
        }
    }

    Ok(indices)
}

/// Blue noise (`USE_IGN = false`) or IGN (`USE_IGN = true`) ordered dithering
/// for RGBA images with full alpha channel.
/// Applies noise to alpha as well (for palettes with per-entry alpha).
pub(super) fn dither_image_rgba_alpha_blue_noise<const USE_IGN: bool>(
    pixels: &[crate::packed::Rgba8],
    params: &DitherParams<'_>,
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
        dither_image_rgba_alpha_blue_noise_rows_tier(
            pixels,
            labs,
            &pal_alpha,
            &mut indices,
            params,
            transparent_index,
            transparent_idx,
            run_bias,
            USE_IGN,
            mpe_acc,
            stop
        ),
        [_v3, _neon, _wasm128, _scalar]
    )?;

    Ok(indices)
}

#[allow(clippy::too_many_arguments, unused_mut)]
#[inline(always)]
fn ordered_rgba_alpha_rows<T: magetypes::simd::backends::F32x8Convert, const USE_IGN: bool>(
    token: T,
    pixels: &[crate::packed::Rgba8],
    labs: &[OKLab],
    pal_alpha: &crate::simd::PaletteSimdAlpha,
    indices: &mut [u8],
    params: &DitherParams<'_>,
    transparent_index: Option<u8>,
    transparent_idx: u8,
    run_bias: f32,
    mut mpe_acc: Option<&mut MpeAccumulator>,
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    let DitherParams {
        width,
        height,
        weights,
        palette,
        dither_strength,
        ..
    } = *params;
    if width == 0 || height == 0 {
        return Ok(());
    }
    let entries = palette.entries_oklab();
    let entries_rgba = palette.entries_rgba();
    let mut dither_map_row = vec![1.0f32; width];

    let noise_l = dither_strength * 0.15;
    let noise_ab = dither_strength * 0.06;
    let noise_alpha = dither_strength * 0.10;

    let mut poll = RowPoll::new(width, stop);
    for y in 0..height {
        poll.check(y, stop)?;
        compute_dither_map_row(token, labs, width, height, y, &mut dither_map_row);
        let row_start = y * width;
        let mut prev_index: Option<u8> = None;
        let mut ign = blue_noise::IgnRow::new(y, width, true);

        for (x, &dither_w) in dither_map_row.iter().enumerate().take(width) {
            RowPoll::check_step(x, stop)?;
            let idx = row_start + x;

            if pixels[idx].a == 0 {
                if USE_IGN {
                    ign.advance(true);
                }
                indices[idx] = transparent_idx;
                prev_index = Some(transparent_idx);
                continue;
            }

            let raw_t = if USE_IGN {
                ign.next(true)
            } else {
                blue_noise::threshold(x, y)
            };
            let orig_lab = labs[idx];
            let require_opaque = pixels[idx].a == 255;
            let orig_alpha = pixels[idx].a as f32 / 255.0;
            let t = raw_t * dither_w;

            let noisy = OKLab::new(
                (orig_lab.l + t * noise_l).clamp(-0.05, 1.05),
                (orig_lab.a + t * noise_ab).clamp(-0.55, 0.55),
                (orig_lab.b + t * noise_ab).clamp(-0.55, 0.55),
            );
            let noisy_alpha = if require_opaque {
                1.0
            } else {
                (orig_alpha + t * noise_alpha).clamp(0.0, 1.0)
            };

            let best = crate::simd::nearest_alpha_for_pixel_simd(
                token,
                pal_alpha,
                noisy,
                noisy_alpha,
                require_opaque,
            );

            let chosen = if run_bias > 0.0 {
                if let Some(prev) = prev_index
                    && Some(prev) != transparent_index
                {
                    let pa_u8 = entries_rgba[prev as usize][3];
                    if pa_u8 > 0 && (!require_opaque || pa_u8 == 255) {
                        let noisy_laba = noisy.with_alpha(noisy_alpha);
                        let best_a = entries_rgba[best as usize][3] as f32 / 255.0;
                        let prev_dist = noisy_laba
                            .distance_sq(entries[prev as usize].with_alpha(pa_u8 as f32 / 255.0));
                        let best_dist =
                            noisy_laba.distance_sq(entries[best as usize].with_alpha(best_a));
                        let w = weights[idx];
                        let threshold = run_bias * best_dist * 2.0 * (1.1 - w);
                        if prev_dist < best_dist + threshold {
                            prev
                        } else {
                            best
                        }
                    } else {
                        best
                    }
                } else {
                    best
                }
            } else {
                best
            };

            indices[idx] = chosen;
            prev_index = Some(chosen);

            if let Some(acc) = mpe_acc.as_deref_mut() {
                let chosen_lab = entries[chosen as usize];
                acc.accumulate_xy(x, y, orig_lab, chosen_lab, weights[idx]);
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[archmage::attune(_*_t)]
fn dither_image_rgba_alpha_blue_noise_rows_tier(
    token: Token,
    pixels: &[crate::packed::Rgba8],
    labs: &[OKLab],
    pal_alpha: &crate::simd::PaletteSimdAlpha,
    indices: &mut [u8],
    params: &DitherParams<'_>,
    transparent_index: Option<u8>,
    transparent_idx: u8,
    run_bias: f32,
    use_ign: bool,
    mpe_acc: Option<&mut MpeAccumulator>,
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    if use_ign {
        ordered_rgba_alpha_rows::<_, true>(
            token,
            pixels,
            labs,
            pal_alpha,
            indices,
            params,
            transparent_index,
            transparent_idx,
            run_bias,
            mpe_acc,
            stop,
        )
    } else {
        ordered_rgba_alpha_rows::<_, false>(
            token,
            pixels,
            labs,
            pal_alpha,
            indices,
            params,
            transparent_index,
            transparent_idx,
            run_bias,
            mpe_acc,
            stop,
        )
    }
}
