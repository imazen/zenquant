extern crate alloc;
use alloc::vec;
use alloc::vec::Vec;

#[cfg(test)]
use crate::oklab::srgb_to_oklab;
use crate::oklab::{OKLab, OKLabA};
use crate::palette::Palette;

/// True when the palette contains at least one semi-transparent entry
/// (`0 < alpha < 255`), requiring 4D `(L, a, b, alpha)` distance instead of
/// 3D OKLab distance during scanline refinement.
#[inline]
pub(crate) fn palette_has_partial_alpha(palette: &Palette) -> bool {
    palette
        .entries_rgba()
        .iter()
        .any(|e| e[3] > 0 && e[3] < 255)
}

/// 4D OKLabA squared distance between a pixel and a palette entry.
#[inline]
pub(crate) fn rgba_entry_distance_sq(lab: OKLab, pixel_a: u8, palette: &Palette, idx: u8) -> f32 {
    let i = idx as usize;
    let pa = pixel_a as f32 * (1.0 / 255.0);
    let ea = palette.entries_rgba()[i][3] as f32 * (1.0 / 255.0);
    lab.with_alpha(pa)
        .distance_sq(palette.entries_oklab()[i].with_alpha(ea))
}

/// How aggressively to prefer extending runs over quality.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RunPriority {
    /// Pure quality — no run bias.
    Quality,
    /// Balance quality and run length.
    Balanced,
    /// Aggressive run extension for better compression.
    Compression,
}

impl RunPriority {
    /// Bias factor: 0.0 = quality only, higher = prefer runs.
    pub fn bias(self) -> f32 {
        match self {
            Self::Quality => 0.0,
            Self::Balanced => 0.3,
            Self::Compression => 0.7,
        }
    }
}

/// Map RGB pixels to palette indices with run-biased selection.
///
/// The AQ weights modulate the run-extension threshold:
/// - Smooth regions (high weight): lower threshold → prefer quality
/// - Textured regions (low weight): higher threshold → prefer runs
#[cfg(test)]
pub fn remap_pixels(
    pixels: &[rgb::RGB<u8>],
    weights: &[f32],
    palette: &Palette,
    run_priority: RunPriority,
) -> Vec<u8> {
    let bias = run_priority.bias();
    let k = if bias > 0.0 { 4 } else { 1 };

    let mut indices = vec![0u8; pixels.len()];
    let mut prev_index: Option<u8> = None;

    for (i, pixel) in pixels.iter().enumerate() {
        let lab = srgb_to_oklab(pixel.r, pixel.g, pixel.b);

        if bias == 0.0 {
            // Pure quality mode — just find nearest
            indices[i] = palette.nearest(lab);
        } else {
            let candidates = palette.k_nearest(lab, k);
            let best = candidates[0];
            let best_dist = palette.distance_sq(lab, best);

            // AQ-modulated threshold: smooth (high weight) → low threshold,
            // textured (low weight) → high threshold
            let w = weights[i];
            let max_acceptable = best_dist * 2.0; // base error budget
            let threshold = bias * max_acceptable * (1.1 - w);

            if let Some(prev) = prev_index.filter(|p| candidates.contains(p)) {
                let prev_dist = palette.distance_sq(lab, prev);
                if prev_dist < best_dist + threshold {
                    indices[i] = prev;
                    prev_index = Some(prev);
                    continue;
                }
            }

            indices[i] = best;
        }

        prev_index = Some(indices[i]);
    }

    indices
}

/// Pre-allocated buffers for Viterbi scanline processing.
/// Reused across scanlines to avoid per-scanline allocation.
struct ViterbiBufs {
    candidates: Vec<[u8; 5]>,
    cand_counts: Vec<u8>,
    quality_costs: Vec<[f32; 5]>,
    backptrs: Vec<[u8; 5]>,
}

impl ViterbiBufs {
    fn new(capacity: usize) -> Self {
        Self {
            candidates: vec![[0u8; 5]; capacity],
            cand_counts: vec![0; capacity],
            quality_costs: vec![[0.0f32; 5]; capacity],
            backptrs: vec![[0u8; 5]; capacity],
        }
    }

    fn ensure_capacity(&mut self, n: usize) {
        if self.candidates.len() < n {
            self.candidates.resize(n, [0u8; 5]);
            self.cand_counts.resize(n, 0);
            self.quality_costs.resize(n, [0.0f32; 5]);
            self.backptrs.resize(n, [0u8; 5]);
        }
    }
}

/// Per-scanline Viterbi DP using pre-computed OKLab values and hoisted SIMD
/// seeded neighbor search + exact dominated-candidate pruning.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn viterbi_scanline_with_labs_simd<T: magetypes::simd::backends::F32x8Convert, P>(
    token: T,
    pixels: &[P],
    rgb_of: impl Fn(&P) -> (u8, u8, u8),
    labs: &[OKLab],
    weights: &[f32],
    palette: &Palette,
    indices: &mut [u8],
    locked: Option<&[u8]>,
    lambda: f32,
    k: usize,
    bufs: &mut ViterbiBufs,
) {
    let n = pixels.len();
    if n == 0 {
        return;
    }

    bufs.ensure_capacity(n);
    let max_cands = k + 1;
    let candidates = &mut bufs.candidates[..n];
    let cand_counts = &mut bufs.cand_counts[..n];
    let quality_costs = &mut bufs.quality_costs[..n];

    let mut knn_idx = [0u8; 4];
    let mut knn_dist = [0.0f32; 4];
    let has_cache = palette.has_nn_cache();
    let mut any_multi = false;

    for x in 0..n {
        let current_idx = indices[x];
        if locked.is_some_and(|m| m[x] != 0) {
            candidates[x][0] = current_idx;
            cand_counts[x] = 1;
            quality_costs[x][0] = 0.0;
            continue;
        }
        let w = weights[x];
        // Exact pruning bound: switching away from `current_idx` (emission cost 0)
        // can save at most the transition cost entering x plus the transition cost
        // leaving x. Any alternative candidate with `w * dist_sq > budget` is
        // strictly dominated and cannot appear on an optimal path.
        let trans_in = if x > 0 { lambda * (1.0 - w) } else { 0.0 };
        let trans_out = if x + 1 < n {
            lambda * (1.0 - weights[x + 1])
        } else {
            0.0
        };
        let budget = trans_in + trans_out;

        if budget <= 0.0 {
            candidates[x][0] = current_idx;
            cand_counts[x] = 1;
            quality_costs[x][0] = 0.0;
            continue;
        }

        let max_dist_sq = if w > 0.0 { budget / w } else { f32::INFINITY };
        let lab = labs[x];
        let found = if has_cache {
            let (r, g, b) = rgb_of(&pixels[x]);
            let seed = palette.nearest_cached(r, g, b);
            crate::simd::k_nearest_seeded_dists_simd(
                token,
                palette,
                lab,
                seed,
                max_dist_sq,
                &mut knn_idx[..k],
                &mut knn_dist[..k],
            )
        } else {
            let f = palette.k_nearest_into(lab, &mut knn_idx[..k]);
            for j in 0..f {
                knn_dist[j] = palette.distance_sq(lab, knn_idx[j]);
            }
            f
        };

        let mut count = 0usize;
        let mut dith_pos = None;

        for j in 0..found {
            let cand = knn_idx[j];
            let dist = knn_dist[j];
            if cand == current_idx {
                candidates[x][count] = cand;
                quality_costs[x][count] = 0.0;
                dith_pos = Some(count);
                count += 1;
            } else if dist <= max_dist_sq {
                candidates[x][count] = cand;
                quality_costs[x][count] = w * dist;
                count += 1;
            }
        }

        if dith_pos.is_none() {
            if count >= max_cands {
                count -= 1;
            }
            candidates[x][count] = current_idx;
            quality_costs[x][count] = 0.0;
            count += 1;
        }

        if count > 1 {
            any_multi = true;
        }
        cand_counts[x] = count as u8;
    }

    if !any_multi {
        return;
    }

    viterbi_dp_solve(n, weights, lambda, indices, bufs);
}

/// Per-scanline Viterbi DP for RGBA images with partial-alpha palettes using
/// 4D `OKLabA::distance_sq` and preserving exact opacity for `a == 255` pixels.
#[allow(clippy::too_many_arguments)]
fn viterbi_scanline_rgba_alpha_with_labs(
    pixels: &[rgb::RGBA<u8>],
    labs: &[OKLab],
    weights: &[f32],
    palette: &Palette,
    entry_alphas: &[f32; 256],
    entry_alpha_u8: &[u8; 256],
    indices: &mut [u8],
    locked: Option<&[u8]>,
    lambda: f32,
    k: usize,
    bufs: &mut ViterbiBufs,
) {
    let n = pixels.len();
    if n <= 1 || lambda <= 0.0 {
        return;
    }

    bufs.ensure_capacity(n);
    let max_cands = k + 1;
    let candidates = &mut bufs.candidates[..n];
    let cand_counts = &mut bufs.cand_counts[..n];
    let quality_costs = &mut bufs.quality_costs[..n];
    let entries_oklab = palette.entries_oklab();
    let pal_len = entries_oklab.len().min(256);

    let mut knn_idx = [0u8; 4];
    let mut knn_dist = [f32::INFINITY; 4];
    let mut any_multi = false;

    for x in 0..n {
        let current_idx = indices[x];
        if locked.is_some_and(|m| m[x] != 0) {
            candidates[x][0] = current_idx;
            cand_counts[x] = 1;
            quality_costs[x][0] = 0.0;
            continue;
        }
        let w = weights[x];
        let trans_in = if x > 0 { lambda * (1.0 - w) } else { 0.0 };
        let trans_out = if x + 1 < n {
            lambda * (1.0 - weights[x + 1])
        } else {
            0.0
        };
        let budget = trans_in + trans_out;

        if budget <= 0.0 {
            candidates[x][0] = current_idx;
            cand_counts[x] = 1;
            quality_costs[x][0] = 0.0;
            continue;
        }

        let max_dist_sq = if w > 0.0 { budget / w } else { f32::INFINITY };
        let pa_u8 = pixels[x].a;
        let pa = pa_u8 as f32 * (1.0 / 255.0);
        let pixel_laba = labs[x].with_alpha(pa);
        let require_opaque = pa_u8 == 255;

        let mut found = 0usize;
        for idx in 0..pal_len {
            let ea_u8 = entry_alpha_u8[idx];
            if ea_u8 == 0 || (require_opaque && ea_u8 < 255) {
                continue;
            }
            let ea = entry_alphas[idx];
            let da = pa - ea;
            let alpha_sq = da * da;
            let cutoff = if found == k {
                knn_dist[k - 1].min(max_dist_sq)
            } else {
                max_dist_sq
            };
            if alpha_sq > cutoff {
                continue;
            }
            let dist = pixel_laba.distance_sq(OKLabA {
                lab: entries_oklab[idx],
                alpha: ea,
            });
            if dist > cutoff {
                continue;
            }
            let pos = if found < k {
                let p = found;
                found += 1;
                p
            } else {
                k - 1
            };
            let mut insert = pos;
            while insert > 0 && dist < knn_dist[insert - 1] {
                knn_dist[insert] = knn_dist[insert - 1];
                knn_idx[insert] = knn_idx[insert - 1];
                insert -= 1;
            }
            knn_dist[insert] = dist;
            knn_idx[insert] = idx as u8;
        }

        let mut count = 0usize;
        let mut dith_pos = None;
        for j in 0..found {
            let cand = knn_idx[j];
            let dist = knn_dist[j];
            if cand == current_idx {
                candidates[x][count] = cand;
                quality_costs[x][count] = 0.0;
                dith_pos = Some(count);
                count += 1;
            } else if dist <= max_dist_sq {
                candidates[x][count] = cand;
                quality_costs[x][count] = w * dist;
                count += 1;
            }
        }

        if dith_pos.is_none() {
            if count >= max_cands {
                count -= 1;
            }
            candidates[x][count] = current_idx;
            quality_costs[x][count] = 0.0;
            count += 1;
        }

        if count > 1 {
            any_multi = true;
        }
        cand_counts[x] = count as u8;
    }

    if !any_multi {
        return;
    }

    viterbi_dp_solve(n, weights, lambda, indices, bufs);
}

/// Shared O(K) Potts Viterbi forward/backtrack solver over `bufs`.
fn viterbi_dp_solve(
    n: usize,
    weights: &[f32],
    lambda: f32,
    indices: &mut [u8],
    bufs: &mut ViterbiBufs,
) {
    let candidates = &bufs.candidates[..n];
    let cand_counts = &bufs.cand_counts[..n];
    let quality_costs = &bufs.quality_costs[..n];

    let k0 = cand_counts[0] as usize;
    let mut dp = [f32::MAX; 5];
    dp[..k0].copy_from_slice(&quality_costs[0][..k0]);
    let backptrs = &mut bufs.backptrs[..n];

    for x in 1..n {
        let k_cur = cand_counts[x] as usize;
        let k_prev = cand_counts[x - 1] as usize;
        let w = weights[x];
        let trans_cost = lambda * (1.0 - w);

        if k_cur == 1 && k_prev == 1 {
            let transition = if candidates[x - 1][0] == candidates[x][0] {
                0.0
            } else {
                trans_cost
            };
            dp[0] += quality_costs[x][0] + transition;
            backptrs[x][0] = 0;
            continue;
        }

        // O(K) Potts transition: min_i (dp[i] + (prev[i] != cand_j) * trans_cost)
        // equals min(min_dp_prev + trans_cost, dp[match_i]) where match_i is the
        // unique predecessor with prev[match_i] == cand_j (if any).
        let mut min_dp_prev = dp[0];
        let mut min_prev_i = 0u8;
        for (i, &val) in dp.iter().enumerate().take(k_prev).skip(1) {
            if val < min_dp_prev {
                min_dp_prev = val;
                min_prev_i = i as u8;
            }
        }
        let switch_base = min_dp_prev + trans_cost;

        let prev_cands = &candidates[x - 1];
        let cur_cands = &candidates[x];
        let cur_q = &quality_costs[x];

        let mut new_dp = [f32::MAX; 5];
        let mut bp = [0u8; 5];

        for j in 0..k_cur {
            let cand_j = cur_cands[j];
            let mut best_prev = switch_base;
            let mut best_i = min_prev_i;

            for i in 0..k_prev {
                if prev_cands[i] == cand_j && dp[i] < best_prev {
                    best_prev = dp[i];
                    best_i = i as u8;
                    break;
                }
            }
            new_dp[j] = best_prev + cur_q[j];
            bp[j] = best_i;
        }

        dp = new_dp;
        backptrs[x] = bp;
    }

    let k_last = cand_counts[n - 1] as usize;
    let mut best_j = 0;
    let mut best_cost = f32::MAX;
    for (j, &cost) in dp[..k_last].iter().enumerate() {
        if cost < best_cost {
            best_cost = cost;
            best_j = j;
        }
    }

    indices[n - 1] = candidates[n - 1][best_j];
    let mut j = best_j;
    for x in (1..n).rev() {
        j = backptrs[x][j] as usize;
        indices[x - 1] = candidates[x - 1][j];
    }
}

#[allow(clippy::too_many_arguments)]
#[archmage::attune(_*_t)]
fn viterbi_refine_rgb_tier(
    token: Token,
    pixels: &[rgb::RGB<u8>],
    labs: &[OKLab],
    width: usize,
    height: usize,
    weights: &[f32],
    palette: &Palette,
    indices: &mut [u8],
    locked: Option<&[u8]>,
    lambda: f32,
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    const K: usize = 4;
    let mut bufs = ViterbiBufs::new(width);

    for y in 0..height {
        // Poll between scanlines.
        crate::error::check_stop(stop)?;
        let row_start = y * width;
        let row = &pixels[row_start..row_start + width];
        let row_labs = &labs[row_start..row_start + width];
        let row_weights = &weights[row_start..row_start + width];
        let row_indices = &mut indices[row_start..row_start + width];
        let row_locked = locked.map(|m| &m[row_start..row_start + width]);

        viterbi_scanline_with_labs_simd(
            token,
            row,
            |p| (p.r, p.g, p.b),
            row_labs,
            row_weights,
            palette,
            row_indices,
            row_locked,
            lambda,
            K,
            &mut bufs,
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[archmage::attune(_*_t)]
fn viterbi_refine_rgba_tier(
    token: Token,
    pixels: &[rgb::RGBA<u8>],
    labs: &[OKLab],
    width: usize,
    height: usize,
    weights: &[f32],
    palette: &Palette,
    indices: &mut [u8],
    locked: Option<&[u8]>,
    lambda: f32,
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    const K: usize = 4;
    let transparent_idx = palette.transparent_index().unwrap_or(0);
    let has_partial_alpha = palette_has_partial_alpha(palette);
    let mut entry_alphas = [0.0f32; 256];
    let mut entry_alpha_u8 = [0u8; 256];
    if has_partial_alpha {
        for (i, e) in palette.entries_rgba().iter().enumerate().take(256) {
            entry_alpha_u8[i] = e[3];
            entry_alphas[i] = e[3] as f32 * (1.0 / 255.0);
        }
    }
    let mut bufs = ViterbiBufs::new(width);

    for y in 0..height {
        // Poll between scanlines.
        crate::error::check_stop(stop)?;
        let row_start = y * width;

        let mut seg_start = None;
        for x in 0..=width {
            let is_transparent = x < width && pixels[row_start + x].a == 0;
            let past_end = x == width;

            if past_end || is_transparent {
                if let Some(start) = seg_start {
                    let seg_len = x - start;
                    if seg_len > 1 {
                        let seg_pixels = &pixels[row_start + start..row_start + x];
                        let seg_labs = &labs[row_start + start..row_start + x];
                        let seg_weights = &weights[row_start + start..row_start + x];
                        let seg_indices = &mut indices[row_start + start..row_start + x];
                        let seg_locked = locked.map(|m| &m[row_start + start..row_start + x]);

                        bufs.ensure_capacity(seg_len);
                        if has_partial_alpha {
                            viterbi_scanline_rgba_alpha_with_labs(
                                seg_pixels,
                                seg_labs,
                                seg_weights,
                                palette,
                                &entry_alphas,
                                &entry_alpha_u8,
                                seg_indices,
                                seg_locked,
                                lambda,
                                K,
                                &mut bufs,
                            );
                        } else {
                            viterbi_scanline_with_labs_simd(
                                token,
                                seg_pixels,
                                |p| (p.r, p.g, p.b),
                                seg_labs,
                                seg_weights,
                                palette,
                                seg_indices,
                                seg_locked,
                                lambda,
                                K,
                                &mut bufs,
                            );
                        }
                    }
                    seg_start = None;
                }

                if is_transparent {
                    indices[row_start + x] = transparent_idx;
                }
            } else if seg_start.is_none() {
                seg_start = Some(x);
            }
        }
    }
    Ok(())
}

/// Per-scanline Viterbi DP using pre-computed OKLab values.
///
/// Same as `viterbi_refine` but skips sRGB→OKLab conversion.
#[allow(clippy::too_many_arguments)]
pub fn viterbi_refine_with_labs(
    pixels: &[rgb::RGB<u8>],
    labs: &[OKLab],
    width: usize,
    height: usize,
    weights: &[f32],
    palette: &Palette,
    indices: &mut [u8],
    lambda: f32,
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    viterbi_refine_locked_with_labs(
        pixels, labs, width, height, weights, palette, indices, None, lambda, stop,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn viterbi_refine_locked_with_labs(
    pixels: &[rgb::RGB<u8>],
    labs: &[OKLab],
    width: usize,
    height: usize,
    weights: &[f32],
    palette: &Palette,
    indices: &mut [u8],
    locked: Option<&[u8]>,
    lambda: f32,
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    if width <= 1 || lambda <= 0.0 {
        return Ok(());
    }
    archmage::attuned!(
        viterbi_refine_rgb_tier(
            pixels, labs, width, height, weights, palette, indices, locked, lambda, stop
        ),
        [_v3, _neon, _wasm128, _scalar]
    )
}

/// Per-scanline Viterbi DP for RGBA images using pre-computed OKLab values.
#[allow(clippy::too_many_arguments)]
pub fn viterbi_refine_rgba_with_labs(
    pixels: &[rgb::RGBA<u8>],
    labs: &[OKLab],
    width: usize,
    height: usize,
    weights: &[f32],
    palette: &Palette,
    indices: &mut [u8],
    lambda: f32,
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    viterbi_refine_rgba_locked_with_labs(
        pixels, labs, width, height, weights, palette, indices, None, lambda, stop,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn viterbi_refine_rgba_locked_with_labs(
    pixels: &[rgb::RGBA<u8>],
    labs: &[OKLab],
    width: usize,
    height: usize,
    weights: &[f32],
    palette: &Palette,
    indices: &mut [u8],
    locked: Option<&[u8]>,
    lambda: f32,
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    if width <= 1 || lambda <= 0.0 {
        return Ok(());
    }
    archmage::attuned!(
        viterbi_refine_rgba_tier(
            pixels, labs, width, height, weights, palette, indices, locked, lambda, stop
        ),
        [_v3, _neon, _wasm128, _scalar]
    )
}

/// Lightweight run-extension post-pass using pre-computed OKLab values.
#[allow(clippy::too_many_arguments)]
pub fn run_extend_refine_with_labs(
    labs: &[OKLab],
    width: usize,
    height: usize,
    weights: &[f32],
    palette: &Palette,
    indices: &mut [u8],
    lambda: f32,
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    run_extend_refine_locked_with_labs(
        labs, width, height, weights, palette, indices, None, lambda, stop,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_extend_refine_locked_with_labs(
    labs: &[OKLab],
    width: usize,
    height: usize,
    weights: &[f32],
    palette: &Palette,
    indices: &mut [u8],
    locked: Option<&[u8]>,
    lambda: f32,
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    if width <= 1 || lambda <= 0.0 {
        return Ok(());
    }

    for y in 0..height {
        // Poll between scanlines.
        crate::error::check_stop(stop)?;
        let row_start = y * width;
        for x in 1..width {
            let i = row_start + x;
            if locked.is_some_and(|m| m[i] != 0) {
                continue;
            }
            if indices[i] != indices[i - 1] {
                let w = weights[i];
                if w > 0.7 {
                    continue;
                }
                let lab = labs[i];
                let curr_dist = palette.distance_sq(lab, indices[i]);
                let prev_dist = palette.distance_sq(lab, indices[i - 1]);
                let threshold = lambda * (1.0 - w);
                if prev_dist <= curr_dist + threshold {
                    indices[i] = indices[i - 1];
                }
            }
        }
    }
    Ok(())
}

/// Lightweight run-extension post-pass for RGBA using pre-computed OKLab.
#[allow(clippy::too_many_arguments)]
pub fn run_extend_refine_rgba_with_labs(
    pixels: &[rgb::RGBA<u8>],
    labs: &[OKLab],
    width: usize,
    height: usize,
    weights: &[f32],
    palette: &Palette,
    indices: &mut [u8],
    lambda: f32,
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    run_extend_refine_rgba_locked_with_labs(
        pixels, labs, width, height, weights, palette, indices, None, lambda, stop,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_extend_refine_rgba_locked_with_labs(
    pixels: &[rgb::RGBA<u8>],
    labs: &[OKLab],
    width: usize,
    height: usize,
    weights: &[f32],
    palette: &Palette,
    indices: &mut [u8],
    locked: Option<&[u8]>,
    lambda: f32,
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    if width <= 1 || lambda <= 0.0 {
        return Ok(());
    }

    let has_partial_alpha = palette_has_partial_alpha(palette);
    let entries_rgba = palette.entries_rgba();

    for y in 0..height {
        // Poll between scanlines.
        crate::error::check_stop(stop)?;
        let row_start = y * width;
        for x in 1..width {
            let i = row_start + x;
            if locked.is_some_and(|m| m[i] != 0) || pixels[i].a == 0 || pixels[i - 1].a == 0 {
                continue;
            }
            if indices[i] != indices[i - 1] {
                let w = weights[i];
                if w > 0.7 {
                    continue;
                }
                let lab = labs[i];
                let (curr_dist, prev_dist) = if has_partial_alpha {
                    let prev_a = entries_rgba[indices[i - 1] as usize][3];
                    if prev_a == 0 || (pixels[i].a == 255 && prev_a < 255) {
                        continue;
                    }
                    (
                        rgba_entry_distance_sq(lab, pixels[i].a, palette, indices[i]),
                        rgba_entry_distance_sq(lab, pixels[i].a, palette, indices[i - 1]),
                    )
                } else {
                    (
                        palette.distance_sq(lab, indices[i]),
                        palette.distance_sq(lab, indices[i - 1]),
                    )
                };
                let threshold = lambda * (1.0 - w);
                if prev_dist <= curr_dist + threshold {
                    indices[i] = indices[i - 1];
                }
            }
        }
    }
    Ok(())
}

/// Count the number of runs in an index stream.
pub fn count_runs(indices: &[u8]) -> usize {
    if indices.is_empty() {
        return 0;
    }
    let mut runs = 1;
    for i in 1..indices.len() {
        if indices[i] != indices[i - 1] {
            runs += 1;
        }
    }
    runs
}

/// Average run length.
pub fn average_run_length(indices: &[u8]) -> f32 {
    if indices.is_empty() {
        return 0.0;
    }
    indices.len() as f32 / count_runs(indices) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_palette() -> Palette {
        use crate::oklab::srgb_to_oklab;
        let centroids = vec![
            srgb_to_oklab(0, 0, 0),
            srgb_to_oklab(85, 85, 85),
            srgb_to_oklab(170, 170, 170),
            srgb_to_oklab(255, 255, 255),
        ];
        Palette::from_centroids(centroids, false)
    }

    #[test]
    fn quality_mode_finds_nearest() {
        let palette = make_test_palette();
        let pixels = vec![
            rgb::RGB { r: 0, g: 0, b: 0 },
            rgb::RGB {
                r: 255,
                g: 255,
                b: 255,
            },
        ];
        let weights = vec![1.0; 2];
        let indices = remap_pixels(&pixels, &weights, &palette, RunPriority::Quality);
        assert_eq!(indices.len(), 2);
        // Black and white should map to different indices
        assert_ne!(indices[0], indices[1]);
    }

    #[test]
    fn compression_mode_extends_runs() {
        let palette = make_test_palette();
        // Sequence of very similar colors that straddle two palette entries
        let mut pixels = Vec::new();
        for i in 0..20 {
            // Oscillate between 84 and 86 — straddles the 85/170 boundary area
            let v = if i % 2 == 0 { 84 } else { 86 };
            pixels.push(rgb::RGB { r: v, g: v, b: v });
        }
        let weights = vec![0.2; 20]; // low weight = textured

        let quality_indices = remap_pixels(&pixels, &weights, &palette, RunPriority::Quality);
        let compression_indices =
            remap_pixels(&pixels, &weights, &palette, RunPriority::Compression);

        let quality_runs = count_runs(&quality_indices);
        let compression_runs = count_runs(&compression_indices);

        // Compression mode should produce fewer runs (longer runs)
        assert!(
            compression_runs <= quality_runs,
            "compression mode should have ≤ runs: quality={quality_runs}, compression={compression_runs}"
        );
    }

    #[test]
    fn count_runs_basic() {
        assert_eq!(count_runs(&[]), 0);
        assert_eq!(count_runs(&[1]), 1);
        assert_eq!(count_runs(&[1, 1, 1]), 1);
        assert_eq!(count_runs(&[1, 2, 3]), 3);
        assert_eq!(count_runs(&[1, 1, 2, 2, 3, 3]), 3);
    }

    #[test]
    fn viterbi_and_run_extend_rgba_preserve_opaque_alpha_with_partial_alpha_palette() {
        // Palette has a semi-transparent gray (120, 120, 120, a=128) that is
        // closer in 3D OKLab to pixel (121, 121, 121, a=255) than the opaque
        // entry (110, 110, 110, a=255). Both Viterbi and run-extend must keep
        // opaque pixels mapped to opaque palette entries (issue #36).
        let centroids = vec![
            srgb_to_oklab(110, 110, 110).with_alpha(1.0),
            srgb_to_oklab(120, 120, 120).with_alpha(128.0 / 255.0),
        ];
        let mut pal = Palette::from_centroids_alpha(
            centroids,
            true,
            crate::palette::PaletteSortStrategy::Luminance,
        );
        pal.build_nn_cache();

        let opaque_idx = pal
            .entries_rgba()
            .iter()
            .position(|e| e[3] == 255)
            .expect("opaque entry") as u8;
        let semi_idx = pal
            .entries_rgba()
            .iter()
            .position(|e| e[3] > 0 && e[3] < 255)
            .expect("semi-transparent entry") as u8;

        let width = 8;
        // Row: 2 semi-transparent pixels followed by 6 opaque pixels whose RGB
        // matches the semi-transparent entry closer than the opaque entry.
        let mut pixels = vec![rgb::RGBA::new(121, 121, 121, 255); width];
        pixels[0] = rgb::RGBA::new(120, 120, 120, 128);
        pixels[1] = rgb::RGBA::new(120, 120, 120, 128);
        let labs: Vec<OKLab> = pixels
            .iter()
            .map(|p| srgb_to_oklab(p.r, p.g, p.b))
            .collect();
        let weights = vec![0.1; width];

        let mut initial = vec![opaque_idx; width];
        initial[0] = semi_idx;
        initial[1] = semi_idx;

        let mut viterbi_indices = initial.clone();
        viterbi_refine_rgba_with_labs(
            &pixels,
            &labs,
            width,
            1,
            &weights,
            &pal,
            &mut viterbi_indices,
            0.05,
            &enough::Unstoppable,
        )
        .unwrap();
        for (x, &idx) in viterbi_indices.iter().enumerate().take(width).skip(2) {
            assert_eq!(
                pal.entries_rgba()[idx as usize][3],
                255,
                "viterbi turned opaque pixel x={x} semi-transparent: idx={idx}"
            );
        }

        let mut run_indices = initial;
        run_extend_refine_rgba_with_labs(
            &pixels,
            &labs,
            width,
            1,
            &weights,
            &pal,
            &mut run_indices,
            0.05,
            &enough::Unstoppable,
        )
        .unwrap();
        for (x, &idx) in run_indices.iter().enumerate().take(width).skip(2) {
            assert_eq!(
                pal.entries_rgba()[idx as usize][3],
                255,
                "run_extend turned opaque pixel x={x} semi-transparent: idx={idx}"
            );
        }
    }

    #[test]
    fn viterbi_rgba_does_not_overwrite_semi_transparent_with_opaque_match() {
        // Two entries with identical RGB (180, 90, 40) but different alphas
        // (64 vs 255). Semi-transparent pixels must stay on the a=64 entry
        // even when surrounded by opaque pixels with large lambda.
        let centroids = vec![
            srgb_to_oklab(180, 90, 40).with_alpha(64.0 / 255.0),
            srgb_to_oklab(180, 90, 40).with_alpha(1.0),
        ];
        let pal = Palette::from_centroids_alpha(
            centroids,
            false,
            crate::palette::PaletteSortStrategy::Luminance,
        );
        let semi_idx = pal
            .entries_rgba()
            .iter()
            .position(|e| e[3] < 128)
            .expect("semi entry") as u8;
        let opaque_idx = pal
            .entries_rgba()
            .iter()
            .position(|e| e[3] == 255)
            .expect("opaque entry") as u8;

        let pixels = vec![
            rgb::RGBA::new(180, 90, 40, 255),
            rgb::RGBA::new(180, 90, 40, 64),
            rgb::RGBA::new(180, 90, 40, 255),
        ];
        let labs: Vec<OKLab> = pixels
            .iter()
            .map(|p| srgb_to_oklab(p.r, p.g, p.b))
            .collect();
        let weights = vec![0.5; 3];
        let mut indices = vec![opaque_idx, semi_idx, opaque_idx];

        viterbi_refine_rgba_with_labs(
            &pixels,
            &labs,
            3,
            1,
            &weights,
            &pal,
            &mut indices,
            0.02,
            &enough::Unstoppable,
        )
        .unwrap();
        assert_eq!(
            indices[1], semi_idx,
            "semi-transparent pixel alpha was corrupted"
        );
    }
}
