extern crate alloc;
use alloc::vec;
use alloc::vec::Vec;

use crate::oklab::OKLab;
#[cfg(test)]
use crate::oklab::srgb_to_oklab;
use crate::palette::Palette;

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
    pixels: &[crate::packed::Rgb8],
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
    pixels: &[crate::packed::Rgb8],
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
    pixels: &[crate::packed::Rgba8],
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
    pixels: &[crate::packed::Rgb8],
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
    pixels: &[crate::packed::Rgb8],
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
    pixels: &[crate::packed::Rgba8],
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
    pixels: &[crate::packed::Rgba8],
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
    pixels: &[crate::packed::Rgba8],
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
    pixels: &[crate::packed::Rgba8],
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
            if locked.is_some_and(|m| m[i] != 0) || pixels[i].a == 0 || pixels[i - 1].a == 0 {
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
            crate::packed::Rgb8 { r: 0, g: 0, b: 0 },
            crate::packed::Rgb8 {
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
            pixels.push(crate::packed::Rgb8 { r: v, g: v, b: v });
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
}
