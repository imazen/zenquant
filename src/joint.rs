//! Joint deflate+quantization optimization for PNG.
//!
//! After normal quantization produces indices and AQ weights, this module
//! post-processes them: for each pixel with multiple perceptually acceptable
//! palette candidates, it picks the candidate that compresses best under
//! PNG scanline filters.
//!
//! Single-pass approach with a vendored LZ77 predictor:
//!  1. Pre-score all 5 PNG filters per row → keep top K=3.
//!  2. For each top-K filter, run DP index optimization.
//!  3. Feed (filter, optimized indices) through the predictor → size estimate.
//!  4. Row-pair lookahead defers decisions using predictor snapshots.
//!
//! The predictor uses Huffman code length estimation over LZ77 match frequencies,
//! which closely models actual deflate output for relative ranking.

extern crate alloc;
use whereat::ResultAtExt;

use alloc::vec;
use alloc::vec::Vec;

use crate::dither::is_disallowed_substitute_color;
use crate::joint_predict::{Predictor, PredictorSnapshot};
use crate::oklab::OKLab;
use crate::palette::Palette;
use crate::remap::palette_has_partial_alpha;

/// Maximum candidates per pixel. Higher = more options but slower.
const MAX_CANDIDATES: usize = 6;

/// Number of top-scoring filters to fully evaluate per row.
const TOP_K_FILTERS: usize = 3;

// ── PNG bit-depth and packing (duplicated from zenpng to avoid cross-dep) ──

fn select_bit_depth(n_colors: usize) -> u8 {
    if n_colors <= 2 {
        1
    } else if n_colors <= 4 {
        2
    } else if n_colors <= 16 {
        4
    } else {
        8
    }
}

fn packed_row_bytes(width: usize, bit_depth: u8) -> usize {
    match bit_depth {
        8 => width,
        4 => width.div_ceil(2),
        2 => width.div_ceil(4),
        1 => width.div_ceil(8),
        _ => width,
    }
}

/// Pack a single row of indices into bit-packed PNG format.
fn pack_row(indices: &[u8], bit_depth: u8, out: &mut [u8]) {
    if bit_depth == 8 {
        out[..indices.len()].copy_from_slice(indices);
        return;
    }
    let ppb = 8 / bit_depth as usize;
    let mask = (1u8 << bit_depth) - 1;
    for b in out.iter_mut() {
        *b = 0;
    }
    for (x, &idx) in indices.iter().enumerate() {
        let byte_pos = x / ppb;
        let bit_offset = (ppb - 1 - x % ppb) * bit_depth as usize;
        out[byte_pos] |= (idx & mask) << bit_offset;
    }
}

// ── PNG filter math (bpp=1 for indexed) ──

/// Standard PNG Paeth predictor.
#[inline]
fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let a_i = a as i16;
    let b_i = b as i16;
    let c_i = c as i16;
    let p = a_i + b_i - c_i;
    let pa = (p - a_i).unsigned_abs();
    let pb = (p - b_i).unsigned_abs();
    let pc = (p - c_i).unsigned_abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// Compute the filtered byte value for a given filter type (bpp=1).
#[inline]
fn compute_filtered_byte(filter: u8, raw: u8, left: u8, above: u8, above_left: u8) -> u8 {
    match filter {
        0 => raw,                                                        // None
        1 => raw.wrapping_sub(left),                                     // Sub
        2 => raw.wrapping_sub(above),                                    // Up
        3 => raw.wrapping_sub(((left as u16 + above as u16) / 2) as u8), // Average
        4 => raw.wrapping_sub(paeth_predictor(left, above, above_left)), // Paeth
        _ => raw,
    }
}

/// Apply a PNG filter to a packed row, writing into a pre-allocated slice.
/// Returns the number of bytes written (row.len() + 1).
fn apply_filter_bpp1_into(filter: u8, row: &[u8], prev_row: &[u8], out: &mut [u8]) -> usize {
    out[0] = filter;
    for (x, &raw) in row.iter().enumerate() {
        let left = if x > 0 { row[x - 1] } else { 0 };
        let above = prev_row[x];
        let above_left = if x > 0 { prev_row[x - 1] } else { 0 };
        out[1 + x] = compute_filtered_byte(filter, raw, left, above, above_left);
    }
    row.len() + 1
}

// ── Top-K filter pre-selection ──

/// Cheap heuristic score for a filter (no LZ77, just byte statistics).
/// Higher score = more compressible.
fn filter_prescore(filter: u8, packed: &[u8], prev: &[u8]) -> u32 {
    if filter == 0 {
        // For Filter::None on indexed data, DEFLATE exploits exact horizontal
        // runs (left) and exact vertical 2D copies (above), NOT zero bytes.
        let mut exact = 0u32;
        for x in 0..packed.len() {
            let raw = packed[x];
            let left_match = x > 0 && raw == packed[x - 1];
            let up_match = raw == prev[x];
            if left_match || up_match {
                exact += 1;
            }
        }
        return exact * 256;
    }

    let mut zeros = 0u32;
    let mut near_zero = 0u32;

    for x in 0..packed.len() {
        let left = if x > 0 { packed[x - 1] } else { 0 };
        let above = prev[x];
        let above_left = if x > 0 { prev[x - 1] } else { 0 };
        let filtered = compute_filtered_byte(filter, packed[x], left, above, above_left);
        if filtered == 0 {
            zeros += 1;
        }
        // Symmetric residual: bytes near 0 or 255 compress well
        let dist_from_zero = filtered.min(filtered.wrapping_neg());
        if dist_from_zero <= 2 {
            near_zero += 1;
        }
    }

    // Weight zeros heavily, near-zero bytes less so
    zeros * 256 + near_zero * 64
}

/// Select top-K filters: always evaluate None (0, 2D horizontal/vertical LZ77),
/// Up (2, pure vertical correlation), and the highest-scoring left-predictive
/// filter from {Sub=1, Average=3, Paeth=4}.
fn select_top_k_filters(packed: &[u8], prev: &[u8]) -> [u8; TOP_K_FILTERS] {
    let s1 = filter_prescore(1, packed, prev);
    let s3 = filter_prescore(3, packed, prev);
    let s4 = filter_prescore(4, packed, prev);
    let best_pred = if s4 >= s1 && s4 >= s3 {
        4
    } else if s1 >= s3 {
        1
    } else {
        3
    };
    [0, 2, best_pred]
}

// ── Candidate building ──

/// Per-pixel candidate set: up to MAX_CANDIDATES palette indices within the
/// AQ-masked RD pruning budget, plus exact perceptual distortion cost `w * d²`.
struct Candidates {
    /// For each pixel, up to MAX_CANDIDATES palette indices (nearest candidates
    /// within budget, always including `initial_indices[i]`).
    indices: Vec<[u8; MAX_CANDIDATES]>,
    /// Exact perceptual cost `w * (dist_sq - min_dist_sq)` for each candidate.
    q_costs: Vec<[f32; MAX_CANDIDATES]>,
    /// Per-pixel transition budget `lambda * (1.0 - w)` (0 in smooth areas -> zero banding).
    trans_costs: Vec<f32>,
    /// How many candidates each pixel has.
    counts: Vec<u8>,
}

#[allow(clippy::too_many_arguments)]
#[archmage::attune(_*_t)]
fn build_candidates_rgba_alpha_tier(
    token: Token,
    pixel_oklab: &[OKLab],
    rgba: &[crate::packed::Rgba8],
    weights: &[f32],
    palette: &Palette,
    pal_alpha: &crate::simd::PaletteSimdAlpha,
    initial_indices: &[u8],
    lambda: f32,
    min_one_minus_w: f32,
    indices: &mut [[u8; MAX_CANDIDATES]],
    q_costs: &mut [[f32; MAX_CANDIDATES]],
    trans_costs: &mut [f32],
    counts: &mut [u8],
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    const CANCEL_STRIDE: usize = 8192;
    let n = pixel_oklab.len();
    let entries = palette.entries_oklab();
    let entries_rgba = palette.entries_rgba();
    let mut best_idx = [0u8; MAX_CANDIDATES];
    let mut best_dists = [f32::INFINITY; MAX_CANDIDATES];

    for start in (0..n).step_by(CANCEL_STRIDE) {
        crate::error::check_stop(stop)?;
        for i in start..start.saturating_add(CANCEL_STRIDE).min(n) {
            let seed = initial_indices[i];
            indices[i][0] = seed;
            q_costs[i][0] = 0.0;

            let pa_u8 = rgba[i].a;
            if pa_u8 == 0 {
                trans_costs[i] = 0.0;
                counts[i] = 1;
                continue;
            }

            let w = weights[i].clamp(0.05, 1.0);
            let trans = lambda * (1.0 - w).max(min_one_minus_w);
            trans_costs[i] = trans;
            // Heuristic pruning bound: switching away from nearest saves ~2 * trans
            // in local residual terms (approximate because the right neighbor also shifts).
            let budget = 2.0 * trans;
            if budget <= 1e-9 {
                counts[i] = 1;
                continue;
            }
            let max_dist_sq = budget / w;
            let pa = pa_u8 as f32 / 255.0;
            let require_opaque = pa_u8 == 255;

            let mut count = crate::simd::k_nearest_alpha_simd(
                token,
                pal_alpha,
                pixel_oklab[i],
                pa,
                require_opaque,
                max_dist_sq,
                &mut best_idx,
                &mut best_dists,
            );
            if count == 0 {
                counts[i] = 1;
                continue;
            }
            // Keep nearest entry `best_idx[0]` unconditionally; drop substitutes
            // that would inject cross-hue, hue-orthogonal, or neutral-tint salt.
            let orig = pixel_oklab[i];
            let p0 = entries[best_idx[0] as usize];
            let d_min = best_dists[0];
            let filter_hue = entries.len() > 16 && pa > 0.25;
            let mut kept = 1usize;
            indices[i][0] = best_idx[0];
            q_costs[i][0] = 0.0;
            for c in 1..count {
                let ci = best_idx[c];
                let ca_u8 = entries_rgba[ci as usize][3];
                if filter_hue
                    && ca_u8 > 64
                    && is_disallowed_substitute_color(orig, p0, entries[ci as usize])
                {
                    continue;
                }
                indices[i][kept] = ci;
                q_costs[i][kept] = w * (best_dists[c] - d_min).max(0.0);
                kept += 1;
            }
            count = kept;
            if !indices[i][..count].contains(&seed) {
                let seed_a_u8 = entries_rgba[seed as usize][3];
                let seed_bad = filter_hue
                    && seed_a_u8 > 64
                    && is_disallowed_substitute_color(orig, p0, entries[seed as usize]);
                if !seed_bad {
                    let sa = seed_a_u8 as f32 / 255.0;
                    let d_seed = orig
                        .with_alpha(pa)
                        .distance_sq(entries[seed as usize].with_alpha(sa));
                    let q_seed = w * (d_seed - d_min).max(0.0);
                    if count < MAX_CANDIDATES {
                        indices[i][count] = seed;
                        q_costs[i][count] = q_seed;
                        count += 1;
                    } else {
                        indices[i][MAX_CANDIDATES - 1] = seed;
                        q_costs[i][MAX_CANDIDATES - 1] = q_seed;
                    }
                }
            }
            counts[i] = count as u8;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[archmage::attune(_*_t)]
fn build_candidates_rgb_tier(
    token: Token,
    pixel_oklab: &[OKLab],
    weights: &[f32],
    palette: &Palette,
    initial_indices: &[u8],
    lambda: f32,
    min_one_minus_w: f32,
    indices: &mut [[u8; MAX_CANDIDATES]],
    q_costs: &mut [[f32; MAX_CANDIDATES]],
    trans_costs: &mut [f32],
    counts: &mut [u8],
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    const CANCEL_STRIDE: usize = 8192;
    let n = pixel_oklab.len();
    let entries = palette.entries_oklab();
    let mut buf = [0u8; MAX_CANDIDATES];
    let mut dists = [f32::INFINITY; MAX_CANDIDATES];

    for start in (0..n).step_by(CANCEL_STRIDE) {
        crate::error::check_stop(stop)?;
        for i in start..start.saturating_add(CANCEL_STRIDE).min(n) {
            let seed = initial_indices[i];
            indices[i][0] = seed;
            q_costs[i][0] = 0.0;

            let w = weights[i].clamp(0.05, 1.0);
            let trans = lambda * (1.0 - w).max(min_one_minus_w);
            trans_costs[i] = trans;
            let budget = 2.0 * trans;
            if budget <= 1e-9 {
                counts[i] = 1;
                continue;
            }
            let max_dist_sq = budget / w;

            let mut count = crate::simd::k_nearest_seeded_within_simd(
                token,
                palette,
                pixel_oklab[i],
                seed,
                max_dist_sq,
                &mut buf,
                &mut dists,
            );
            if count == 0 {
                counts[i] = 1;
                continue;
            }
            // Keep nearest entry `buf[0]` unconditionally; drop substitutes
            // that would inject cross-hue, hue-orthogonal, or neutral-tint salt.
            let orig = pixel_oklab[i];
            let p0 = entries[buf[0] as usize];
            let d_min = dists[0];
            let filter_hue = entries.len() > 16;
            let mut kept = 1usize;
            indices[i][0] = buf[0];
            q_costs[i][0] = 0.0;
            for c in 1..count {
                let ci = buf[c];
                if filter_hue && is_disallowed_substitute_color(orig, p0, entries[ci as usize]) {
                    continue;
                }
                indices[i][kept] = ci;
                q_costs[i][kept] = w * (dists[c] - d_min).max(0.0);
                kept += 1;
            }
            count = kept;
            if !indices[i][..count].contains(&seed)
                && (!filter_hue
                    || !is_disallowed_substitute_color(orig, p0, entries[seed as usize]))
            {
                let d_seed = orig.distance_sq(entries[seed as usize]);
                let q_seed = w * (d_seed - d_min).max(0.0);
                if count < MAX_CANDIDATES {
                    indices[i][count] = seed;
                    q_costs[i][count] = q_seed;
                    count += 1;
                } else {
                    indices[i][MAX_CANDIDATES - 1] = seed;
                    q_costs[i][MAX_CANDIDATES - 1] = q_seed;
                }
            }
            counts[i] = count as u8;
        }
    }
    Ok(())
}

/// Build per-pixel candidate sets with AQ-masked RD pruning.
#[allow(clippy::too_many_arguments)]
fn build_candidates(
    pixel_oklab: &[OKLab],
    pixels_rgba: Option<&[crate::packed::Rgba8]>,
    weights: &[f32],
    palette: &Palette,
    initial_indices: &[u8],
    lambda: f32,
    min_one_minus_w: f32,
    stop: &dyn enough::Stop,
) -> crate::Result<Candidates> {
    let n = pixel_oklab.len();
    let mut indices = vec![[0u8; MAX_CANDIDATES]; n];
    let mut q_costs = vec![[0.0f32; MAX_CANDIDATES]; n];
    let mut trans_costs = vec![0.0f32; n];
    let mut counts = vec![1u8; n];
    if let Some(rgba) = pixels_rgba
        && palette_has_partial_alpha(palette)
    {
        let pal_alpha = crate::simd::PaletteSimdAlpha::from_palette(palette);
        archmage::attuned!(
            build_candidates_rgba_alpha_tier(
                pixel_oklab,
                rgba,
                weights,
                palette,
                &pal_alpha,
                initial_indices,
                lambda,
                min_one_minus_w,
                &mut indices,
                &mut q_costs,
                &mut trans_costs,
                &mut counts,
                stop
            ),
            [_v3, _neon, _wasm128, _scalar]
        )?;
        return Ok(Candidates {
            indices,
            q_costs,
            trans_costs,
            counts,
        });
    }

    archmage::attuned!(
        build_candidates_rgb_tier(
            pixel_oklab,
            weights,
            palette,
            initial_indices,
            lambda,
            min_one_minus_w,
            &mut indices,
            &mut q_costs,
            &mut trans_costs,
            &mut counts,
            stop
        ),
        [_v3, _neon, _wasm128, _scalar]
    )?;

    Ok(Candidates {
        indices,
        q_costs,
        trans_costs,
        counts,
    })
}

// ── DP row optimization ──

/// Normalized concave DEFLATE residual factor `phi(filtered) in [0.0, 1.0]`.
/// Multiplied by `trans_cost = lambda * (1 - w)` inside the AQ-masked RD DP:
/// `0` (exact match / LZ77 zero run) costs `0.0`; `±1` costs `0.55`; `±2` costs
/// `0.80`; larger non-zero literals saturate at `1.0` so DP never wastes
/// perceptual quality shrinking e.g. `14 -> 10`.
#[inline(always)]
fn deflate_residual_phi(b: u8) -> f32 {
    let d = b.min(b.wrapping_neg());
    match d {
        0 => 0.0,
        1 => 0.55,
        2 => 0.80,
        3..=4 => 0.92,
        _ => 1.0,
    }
}

/// For a given filter type, select the best candidate index per pixel using
/// AQ-masked rate-distortion dynamic programming over neighbor dependencies.
#[allow(clippy::too_many_arguments)]
fn dp_row_optimize_into(
    width: usize,
    filter: u8,
    candidates: &Candidates,
    initial_row: &[u8],
    row_start: usize,
    above_packed: &[u8],
    has_real_above: bool,
    bit_depth: u8,
    row_bytes: usize,
    backptrs: &mut [[u8; MAX_CANDIDATES]],
    result_indices: &mut [u8],
) {
    if bit_depth == 8 {
        match filter {
            0 => dp_row_optimize_8bit_none(
                width,
                candidates,
                row_start,
                if has_real_above { above_packed } else { &[] },
                backptrs,
                result_indices,
            ),
            2 => {
                // Up filter has no left-dependency: independent per-pixel choice.
                let has_above = !above_packed.is_empty();
                for x in 0..width {
                    let pixel_idx = row_start + x;
                    let n_cands = candidates.counts[pixel_idx] as usize;
                    let cands = &candidates.indices[pixel_idx];
                    let q_c = &candidates.q_costs[pixel_idx];
                    let trans = candidates.trans_costs[pixel_idx];
                    let above = if has_above { above_packed[x] } else { 0 };
                    let mut best_c = 0usize;
                    let mut best_cost = f32::INFINITY;
                    for c in 0..n_cands {
                        let filtered = cands[c].wrapping_sub(above);
                        let cost = q_c[c] + trans * deflate_residual_phi(filtered);
                        if cost < best_cost {
                            best_cost = cost;
                            best_c = c;
                        }
                    }
                    result_indices[x] = cands[best_c];
                }
            }
            #[cfg(target_arch = "wasm32")]
            _ => dp_row_optimize_8bit_runtime(
                filter,
                width,
                candidates,
                row_start,
                above_packed,
                backptrs,
                result_indices,
            ),
            #[cfg(not(target_arch = "wasm32"))]
            1 => dp_row_optimize_8bit_spec::<1>(
                width,
                candidates,
                row_start,
                above_packed,
                backptrs,
                result_indices,
            ),
            #[cfg(not(target_arch = "wasm32"))]
            3 => dp_row_optimize_8bit_spec::<3>(
                width,
                candidates,
                row_start,
                above_packed,
                backptrs,
                result_indices,
            ),
            #[cfg(not(target_arch = "wasm32"))]
            4 => dp_row_optimize_8bit_spec::<4>(
                width,
                candidates,
                row_start,
                above_packed,
                backptrs,
                result_indices,
            ),
            #[cfg(not(target_arch = "wasm32"))]
            _ => dp_row_optimize_8bit_spec::<1>(
                width,
                candidates,
                row_start,
                above_packed,
                backptrs,
                result_indices,
            ),
        }
        return;
    }

    if filter == 2 {
        if bit_depth == 4 {
            // Exact joint 2-pixel byte optimization for 4-bit Up: both nibbles
            // move together so coordinate-descent cannot deadlock on half-built bytes.
            for byte_pos in 0..row_bytes {
                let x0 = byte_pos * 2;
                let x1 = x0 + 1;
                let above = if !above_packed.is_empty() {
                    above_packed[byte_pos]
                } else {
                    0
                };
                let p0 = row_start + x0;
                let n0 = candidates.counts[p0] as usize;
                let t0 = candidates.trans_costs[p0];
                if x1 < width {
                    let p1 = row_start + x1;
                    let n1 = candidates.counts[p1] as usize;
                    let t_pair = t0 + candidates.trans_costs[p1];
                    let mut best = (0usize, 0usize);
                    let mut best_cost = f32::INFINITY;
                    for c0 in 0..n0 {
                        let hi = (candidates.indices[p0][c0] & 0x0F) << 4;
                        let q0 = candidates.q_costs[p0][c0];
                        for c1 in 0..n1 {
                            let packed_byte = hi | (candidates.indices[p1][c1] & 0x0F);
                            let filtered = packed_byte.wrapping_sub(above);
                            let cost = q0
                                + candidates.q_costs[p1][c1]
                                + t_pair * deflate_residual_phi(filtered);
                            if cost < best_cost {
                                best_cost = cost;
                                best = (c0, c1);
                            }
                        }
                    }
                    result_indices[x0] = candidates.indices[p0][best.0];
                    result_indices[x1] = candidates.indices[p1][best.1];
                } else {
                    let mut best_c = 0usize;
                    let mut best_cost = f32::INFINITY;
                    for c0 in 0..n0 {
                        let packed_byte = (candidates.indices[p0][c0] & 0x0F) << 4;
                        let filtered = packed_byte.wrapping_sub(above);
                        let cost = candidates.q_costs[p0][c0] + t0 * deflate_residual_phi(filtered);
                        if cost < best_cost {
                            best_cost = cost;
                            best_c = c0;
                        }
                    }
                    result_indices[x0] = candidates.indices[p0][best_c];
                }
            }
        } else {
            let mut packed_row = vec![0u8; row_bytes];
            pack_row(initial_row, bit_depth, &mut packed_row);
            for (x, out) in result_indices.iter_mut().enumerate().take(width) {
                let pixel_idx = row_start + x;
                let n_cands = candidates.counts[pixel_idx] as usize;
                let trans = candidates.trans_costs[pixel_idx];
                let mut best_c = 0usize;
                let mut best_cost = f32::INFINITY;

                for c in 0..n_cands {
                    let cand_idx = candidates.indices[pixel_idx][c];
                    let packed_byte = pack_candidate(bit_depth, &packed_row, x, cand_idx);
                    let byte_pos = x / (8 / bit_depth as usize);
                    let above = if !above_packed.is_empty() {
                        above_packed[byte_pos]
                    } else {
                        0
                    };
                    let filtered = compute_filtered_byte(2, packed_byte, 0, above, 0);
                    let cost =
                        candidates.q_costs[pixel_idx][c] + trans * deflate_residual_phi(filtered);
                    if cost < best_cost {
                        best_cost = cost;
                        best_c = c;
                    }
                }

                let chosen = candidates.indices[pixel_idx][best_c];
                *out = chosen;
                write_packed(bit_depth, &mut packed_row, x, chosen);
            }
        }
    } else {
        dp_row_optimize_subbyte(
            width,
            filter,
            candidates,
            initial_row,
            row_start,
            above_packed,
            has_real_above,
            bit_depth,
            row_bytes,
            result_indices,
        );
    }
}

/// AQ-masked 2D RD DP for `Filter::None` (8-bit indexed): jointly optimizes
/// horizontal RLE (`raw == left`) and vertical 2D LZ77 row-copy matches
/// (`raw == above`).
#[inline(always)]
#[allow(clippy::needless_range_loop)]
fn dp_row_optimize_8bit_none(
    width: usize,
    candidates: &Candidates,
    row_start: usize,
    above_packed: &[u8],
    backptrs: &mut [[u8; MAX_CANDIDATES]],
    result: &mut [u8],
) {
    let mut dp_prev = [f32::INFINITY; MAX_CANDIDATES];
    let has_above = !above_packed.is_empty();
    let row_cands = &candidates.indices[row_start..row_start + width];
    let row_q = &candidates.q_costs[row_start..row_start + width];
    let row_trans = &candidates.trans_costs[row_start..row_start + width];
    let row_counts = &candidates.counts[row_start..row_start + width];

    let n0 = row_counts[0] as usize;
    let c0 = &row_cands[0];
    let q0 = &row_q[0];
    let t0 = row_trans[0];
    for c in 0..n0 {
        let raw = c0[c];
        let phi = if has_above && raw == above_packed[0] {
            0.12
        } else {
            1.0
        };
        dp_prev[c] = q0[c] + t0 * phi;
    }

    for x in 1..width {
        let n_cands = row_counts[x] as usize;
        let n_prev = row_counts[x - 1] as usize;
        let cur_cands = &row_cands[x];
        let cur_q = &row_q[x];
        let prev_cands = &row_cands[x - 1];
        let trans = row_trans[x];
        let above = if has_above { above_packed[x] } else { 0 };
        let bp = &mut backptrs[x];

        if n_cands == 1 && n_prev == 1 {
            let raw = cur_cands[0];
            let left = prev_cands[0];
            let phi = if raw == left && has_above && raw == above {
                0.0
            } else if raw == left {
                0.08
            } else if has_above && raw == above {
                0.12
            } else {
                1.0
            };
            dp_prev[0] += cur_q[0] + trans * phi;
            bp[0] = 0;
            continue;
        }

        // O(K) Potts minimum over predecessor states:
        // switching from any `prev != raw` pays `min_prev_dp + trans * (0.12 if up else 1.0)`;
        // matching `prev == raw` pays `dp_prev[pc] + trans * (0.0 if up else 0.08)`.
        let mut min_dp = dp_prev[0];
        let mut min_i = 0u8;
        for pc in 1..n_prev {
            if dp_prev[pc] < min_dp {
                min_dp = dp_prev[pc];
                min_i = pc as u8;
            }
        }

        let mut dp_cur = [f32::INFINITY; MAX_CANDIDATES];
        for c in 0..n_cands {
            let raw = cur_cands[c];
            let up_match = has_above && raw == above;
            let switch_phi = if up_match { 0.12 } else { 1.0 };
            let match_phi = if up_match { 0.0 } else { 0.08 };
            let mut best_cost = min_dp + trans * switch_phi;
            let mut best_prev = min_i;

            for pc in 0..n_prev {
                if prev_cands[pc] == raw {
                    let cand_cost = dp_prev[pc] + trans * match_phi;
                    if cand_cost < best_cost {
                        best_cost = cand_cost;
                        best_prev = pc as u8;
                    }
                    break;
                }
            }

            dp_cur[c] = best_cost + cur_q[c];
            bp[c] = best_prev;
        }
        dp_prev = dp_cur;
    }

    let n_last = row_counts[width - 1] as usize;
    let mut best_c = 0usize;
    let mut best_cost = f32::INFINITY;
    for c in 0..n_last {
        if dp_prev[c] < best_cost {
            best_cost = dp_prev[c];
            best_c = c;
        }
    }

    result[width - 1] = row_cands[width - 1][best_c];
    let mut cur_c = best_c;
    for x in (1..width).rev() {
        let prev_c = backptrs[x][cur_c] as usize;
        result[x - 1] = row_cands[x - 1][prev_c];
        cur_c = prev_c;
    }
}

/// Runtime-filter AQ-masked RD DP for 8-bit depth on `wasm32`, avoiding 3×
/// code duplication of the Sub/Avg/Paeth DP body in `dp_row_optimize_into`.
#[cfg(target_arch = "wasm32")]
#[inline(never)]
#[allow(clippy::needless_range_loop)]
fn dp_row_optimize_8bit_runtime(
    filter: u8,
    width: usize,
    candidates: &Candidates,
    row_start: usize,
    above_packed: &[u8],
    backptrs: &mut [[u8; MAX_CANDIDATES]],
    result: &mut [u8],
) {
    let mut dp_prev = [f32::INFINITY; MAX_CANDIDATES];
    let has_above = !above_packed.is_empty();
    let row_cands = &candidates.indices[row_start..row_start + width];
    let row_q = &candidates.q_costs[row_start..row_start + width];
    let row_trans = &candidates.trans_costs[row_start..row_start + width];
    let row_counts = &candidates.counts[row_start..row_start + width];

    let above_0 = if has_above { above_packed[0] } else { 0 };
    let n0 = row_counts[0] as usize;
    let c0 = &row_cands[0];
    let q0 = &row_q[0];
    let t0 = row_trans[0];
    for c in 0..n0 {
        let filtered = compute_filtered_byte(filter, c0[c], 0, above_0, 0);
        dp_prev[c] = q0[c] + t0 * deflate_residual_phi(filtered);
    }

    for x in 1..width {
        let n_cands = row_counts[x] as usize;
        let n_prev = row_counts[x - 1] as usize;
        let cur_cands = &row_cands[x];
        let cur_q = &row_q[x];
        let prev_cands = &row_cands[x - 1];
        let trans = row_trans[x];
        let above = if has_above { above_packed[x] } else { 0 };
        let above_left = if has_above { above_packed[x - 1] } else { 0 };
        let bp = &mut backptrs[x];

        if n_cands == 1 && n_prev == 1 {
            let raw = cur_cands[0];
            let left = prev_cands[0];
            let filtered = match filter {
                1 => raw.wrapping_sub(left),
                3 => raw.wrapping_sub(((left as u16 + above as u16) >> 1) as u8),
                4 => raw.wrapping_sub(paeth_predictor(left, above, above_left)),
                _ => raw.wrapping_sub(left),
            };
            dp_prev[0] += cur_q[0] + trans * deflate_residual_phi(filtered);
            bp[0] = 0;
            continue;
        }

        let mut dp_cur = [f32::INFINITY; MAX_CANDIDATES];
        for c in 0..n_cands {
            let raw = cur_cands[c];
            let qc = cur_q[c];
            let mut best_cost = f32::INFINITY;
            let mut best_prev = 0u8;

            for pc in 0..n_prev {
                let left = prev_cands[pc];
                let filtered = match filter {
                    1 => raw.wrapping_sub(left),
                    3 => raw.wrapping_sub(((left as u16 + above as u16) >> 1) as u8),
                    4 => raw.wrapping_sub(paeth_predictor(left, above, above_left)),
                    _ => raw.wrapping_sub(left),
                };
                let cost = dp_prev[pc] + qc + trans * deflate_residual_phi(filtered);
                if cost < best_cost {
                    best_cost = cost;
                    best_prev = pc as u8;
                }
            }

            dp_cur[c] = best_cost;
            bp[c] = best_prev;
        }
        dp_prev = dp_cur;
    }

    let n_last = row_counts[width - 1] as usize;
    let mut best_c = 0usize;
    let mut best_cost = f32::INFINITY;
    for c in 0..n_last {
        if dp_prev[c] < best_cost {
            best_cost = dp_prev[c];
            best_c = c;
        }
    }

    result[width - 1] = row_cands[width - 1][best_c];
    let mut cur_c = best_c;
    for x in (1..width).rev() {
        let prev_c = backptrs[x][cur_c] as usize;
        result[x - 1] = row_cands[x - 1][prev_c];
        cur_c = prev_c;
    }
}

/// Filter-specialized AQ-masked RD DP for 8-bit depth with reused backpointer scratch.
#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
#[allow(clippy::needless_range_loop)]
fn dp_row_optimize_8bit_spec<const FILTER: u8>(
    width: usize,
    candidates: &Candidates,
    row_start: usize,
    above_packed: &[u8],
    backptrs: &mut [[u8; MAX_CANDIDATES]],
    result: &mut [u8],
) {
    let mut dp_prev = [f32::INFINITY; MAX_CANDIDATES];
    let has_above = !above_packed.is_empty();
    let row_cands = &candidates.indices[row_start..row_start + width];
    let row_q = &candidates.q_costs[row_start..row_start + width];
    let row_trans = &candidates.trans_costs[row_start..row_start + width];
    let row_counts = &candidates.counts[row_start..row_start + width];

    // Pixel 0: no left neighbor, so left=0, above_left=0
    let above_0 = if has_above { above_packed[0] } else { 0 };
    let n0 = row_counts[0] as usize;
    let c0 = &row_cands[0];
    let q0 = &row_q[0];
    let t0 = row_trans[0];
    for c in 0..n0 {
        let filtered = compute_filtered_byte(FILTER, c0[c], 0, above_0, 0);
        dp_prev[c] = q0[c] + t0 * deflate_residual_phi(filtered);
    }

    // Forward pass: pixels 1..width-1
    for x in 1..width {
        let n_cands = row_counts[x] as usize;
        let n_prev = row_counts[x - 1] as usize;
        let cur_cands = &row_cands[x];
        let cur_q = &row_q[x];
        let prev_cands = &row_cands[x - 1];
        let trans = row_trans[x];
        let above = if has_above { above_packed[x] } else { 0 };
        let above_left = if has_above { above_packed[x - 1] } else { 0 };
        let bp = &mut backptrs[x];

        if n_cands == 1 && n_prev == 1 {
            let raw = cur_cands[0];
            let left = prev_cands[0];
            let filtered = match FILTER {
                1 => raw.wrapping_sub(left),
                3 => raw.wrapping_sub(((left as u16 + above as u16) >> 1) as u8),
                4 => raw.wrapping_sub(paeth_predictor(left, above, above_left)),
                _ => raw,
            };
            dp_prev[0] += cur_q[0] + trans * deflate_residual_phi(filtered);
            bp[0] = 0;
            continue;
        }

        let mut dp_cur = [f32::INFINITY; MAX_CANDIDATES];
        for c in 0..n_cands {
            let raw = cur_cands[c];
            let qc = cur_q[c];
            let mut best_cost = f32::INFINITY;
            let mut best_prev = 0u8;

            for pc in 0..n_prev {
                let left = prev_cands[pc];
                let filtered = match FILTER {
                    1 => raw.wrapping_sub(left),
                    3 => raw.wrapping_sub(((left as u16 + above as u16) >> 1) as u8),
                    4 => raw.wrapping_sub(paeth_predictor(left, above, above_left)),
                    _ => raw,
                };
                let cost = dp_prev[pc] + qc + trans * deflate_residual_phi(filtered);
                if cost < best_cost {
                    best_cost = cost;
                    best_prev = pc as u8;
                }
            }

            dp_cur[c] = best_cost;
            bp[c] = best_prev;
        }
        dp_prev = dp_cur;
    }

    // Backward pass: find minimum-cost final candidate, trace back
    let n_last = row_counts[width - 1] as usize;
    let mut best_c = 0usize;
    let mut best_cost = f32::INFINITY;
    for c in 0..n_last {
        if dp_prev[c] < best_cost {
            best_cost = dp_prev[c];
            best_c = c;
        }
    }

    result[width - 1] = row_cands[width - 1][best_c];
    let mut cur_c = best_c;
    for x in (1..width).rev() {
        let prev_c = backptrs[x][cur_c] as usize;
        result[x - 1] = row_cands[x - 1][prev_c];
        cur_c = prev_c;
    }
}

/// Pack a candidate index into a byte value for the given pixel position.
/// Returns the full packed byte that would result from placing this candidate.
#[inline]
fn pack_candidate(bit_depth: u8, packed_row: &[u8], x: usize, cand_idx: u8) -> u8 {
    if bit_depth == 8 {
        return cand_idx;
    }
    let ppb = 8 / bit_depth as usize;
    let byte_pos = x / ppb;
    let bit_offset = (ppb - 1 - x % ppb) * bit_depth as usize;
    let mask = (1u8 << bit_depth) - 1;
    let mut bv = packed_row[byte_pos];
    bv &= !(mask << bit_offset);
    bv |= (cand_idx & mask) << bit_offset;
    bv
}

/// Write a candidate index into the packed row at pixel position x.
#[inline]
fn write_packed(bit_depth: u8, packed_row: &mut [u8], x: usize, cand_idx: u8) {
    if bit_depth == 8 {
        packed_row[x] = cand_idx;
        return;
    }
    let ppb = 8 / bit_depth as usize;
    let byte_pos = x / ppb;
    let bit_offset = (ppb - 1 - x % ppb) * bit_depth as usize;
    let mask = (1u8 << bit_depth) - 1;
    packed_row[byte_pos] &= !(mask << bit_offset);
    packed_row[byte_pos] |= (cand_idx & mask) << bit_offset;
}

/// DP for sub-byte bit depths (<8). Only boundary pixels participate in DP;
/// non-boundary pixels preserve `initial_row[x]`.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn dp_row_optimize_subbyte(
    width: usize,
    filter: u8,
    candidates: &Candidates,
    initial_row: &[u8],
    row_start: usize,
    above_packed: &[u8],
    has_real_above: bool,
    bit_depth: u8,
    row_bytes: usize,
    result: &mut [u8],
) {
    let ppb = 8 / bit_depth as usize;
    let has_none_above = has_real_above && !above_packed.is_empty();

    // Collect boundary pixel positions (last pixel in each packed byte)
    let mut boundaries: Vec<usize> = Vec::new();
    for x in 0..width {
        let is_boundary = (x % ppb == ppb - 1) || x == width - 1;
        if is_boundary {
            boundaries.push(x);
        }
    }

    if boundaries.is_empty() {
        result[..width].copy_from_slice(&initial_row[..width]);
        return;
    }

    // For sub-byte DP, state is the packed byte value produced by the boundary
    // pixel's candidate choice. We build a packed row as we go.
    let mut packed_row = vec![0u8; row_bytes];

    // First, fill in all non-boundary pixels with initial indices
    for x in 0..width {
        let is_boundary = (x % ppb == ppb - 1) || x == width - 1;
        if !is_boundary {
            let initial = initial_row[x];
            result[x] = initial;
            write_packed(bit_depth, &mut packed_row, x, initial);
        }
    }

    // DP over boundary pixels
    let mut dp_prev = [f32::INFINITY; MAX_CANDIDATES];
    let mut dp_cur = [f32::INFINITY; MAX_CANDIDATES];
    let mut backptrs: Vec<[u8; MAX_CANDIDATES]> = vec![[0; MAX_CANDIDATES]; boundaries.len()];

    // First boundary pixel
    let bx0 = boundaries[0];
    let byte_pos0 = bx0 / ppb;
    let above_0 = if !above_packed.is_empty() {
        above_packed[byte_pos0]
    } else {
        0
    };
    let above_left_0 = if byte_pos0 > 0 && !above_packed.is_empty() {
        above_packed[byte_pos0 - 1]
    } else {
        0
    };
    let left_0 = if byte_pos0 > 0 {
        packed_row[byte_pos0 - 1]
    } else {
        0
    };
    let n0 = candidates.counts[row_start + bx0] as usize;
    let t0 = candidates.trans_costs[row_start + bx0];

    for c in 0..n0 {
        let cand = candidates.indices[row_start + bx0][c];
        let packed_byte = pack_candidate(bit_depth, &packed_row, bx0, cand);
        let qc = candidates.q_costs[row_start + bx0][c];
        let phi = if filter == 0 {
            if has_none_above && packed_byte == above_0 {
                0.25
            } else {
                1.0
            }
        } else {
            let filtered =
                compute_filtered_byte(filter, packed_byte, left_0, above_0, above_left_0);
            deflate_residual_phi(filtered)
        };
        dp_prev[c] = qc + t0 * phi;
    }

    // Forward pass over remaining boundaries
    for bi in 1..boundaries.len() {
        let bx = boundaries[bi];
        let byte_pos = bx / ppb;
        let n_cands = candidates.counts[row_start + bx] as usize;
        let n_prev_cands = candidates.counts[row_start + boundaries[bi - 1]] as usize;
        let trans = candidates.trans_costs[row_start + bx];
        let above = if !above_packed.is_empty() {
            above_packed[byte_pos]
        } else {
            0
        };
        let above_left = if byte_pos > 0 && !above_packed.is_empty() {
            above_packed[byte_pos - 1]
        } else {
            0
        };

        for c in 0..n_cands {
            let cand = candidates.indices[row_start + bx][c];
            let packed_byte = pack_candidate(bit_depth, &packed_row, bx, cand);
            let qc = candidates.q_costs[row_start + bx][c];
            let mut best_cost = f32::INFINITY;
            let mut best_prev = 0u8;

            for pc in 0..n_prev_cands {
                if !dp_prev[pc].is_finite() {
                    continue;
                }
                // The left byte is determined by the previous boundary's candidate
                let prev_cand = candidates.indices[row_start + boundaries[bi - 1]][pc];
                let left = pack_candidate(bit_depth, &packed_row, boundaries[bi - 1], prev_cand);
                let phi = if filter == 0 {
                    let up_match = has_none_above && packed_byte == above;
                    if packed_byte == left && up_match {
                        0.0
                    } else if packed_byte == left || up_match {
                        0.20
                    } else {
                        1.0
                    }
                } else {
                    let filtered =
                        compute_filtered_byte(filter, packed_byte, left, above, above_left);
                    deflate_residual_phi(filtered)
                };
                let cost = dp_prev[pc] + qc + trans * phi;
                if cost < best_cost {
                    best_cost = cost;
                    best_prev = pc as u8;
                }
            }

            dp_cur[c] = best_cost;
            backptrs[bi][c] = best_prev;
        }
        for c in n_cands..MAX_CANDIDATES {
            dp_cur[c] = f32::INFINITY;
        }

        dp_prev = dp_cur;
        dp_cur = [f32::INFINITY; MAX_CANDIDATES];
    }

    // Backward pass: find best final boundary candidate, trace back
    let last_bi = boundaries.len() - 1;
    let last_bx = boundaries[last_bi];
    let n_last = candidates.counts[row_start + last_bx] as usize;
    let mut best_c = 0usize;
    let mut best_cost = f32::INFINITY;
    for c in 0..n_last {
        if dp_prev[c] < best_cost {
            best_cost = dp_prev[c];
            best_c = c;
        }
    }

    // Write boundary choices backward
    let mut cur_c = best_c;
    for bi in (0..=last_bi).rev() {
        let bx = boundaries[bi];
        let chosen = candidates.indices[row_start + bx][cur_c];
        result[bx] = chosen;
        write_packed(bit_depth, &mut packed_row, bx, chosen);
        if bi > 0 {
            cur_c = backptrs[bi][cur_c] as usize;
        }
    }
}

// ── Top-level optimizer ──

/// Joint deflate+quantization optimization for RGB images.
///
/// Returns optimized indices. The downstream PNG encoder handles filter
/// selection and compression through its standard pipeline.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn optimize_rgb(
    pixels: &[crate::packed::Rgb8],
    width: usize,
    height: usize,
    weights: &[f32],
    palette: &Palette,
    initial_indices: &[u8],
    _deflate_effort: u32,
    base_tolerance: f32,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<u8>> {
    let pixel_oklab = crate::simd::batch_srgb_to_oklab_vec(pixels);

    optimize_inner(
        &pixel_oklab,
        None,
        width,
        height,
        weights,
        palette,
        initial_indices,
        None,
        base_tolerance,
        0.0,
        stop,
    )
    .at()
}

/// Joint deflate+quantization optimization for RGB with pre-computed OKLab.
#[allow(clippy::too_many_arguments)]
pub(crate) fn optimize_rgb_with_labs(
    pixel_oklab: &[OKLab],
    width: usize,
    height: usize,
    weights: &[f32],
    palette: &Palette,
    initial_indices: &[u8],
    _deflate_effort: u32,
    base_tolerance: f32,
    min_budget_floor: f32,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<u8>> {
    optimize_inner(
        pixel_oklab,
        None,
        width,
        height,
        weights,
        palette,
        initial_indices,
        None,
        base_tolerance,
        min_budget_floor,
        stop,
    )
    .at()
}

/// Joint deflate+quantization optimization for RGBA with pre-computed OKLab.
#[allow(clippy::too_many_arguments)]
pub(crate) fn optimize_rgba_with_labs(
    pixels: &[crate::packed::Rgba8],
    pixel_oklab: &[OKLab],
    width: usize,
    height: usize,
    weights: &[f32],
    palette: &Palette,
    initial_indices: &[u8],
    _deflate_effort: u32,
    base_tolerance: f32,
    min_budget_floor: f32,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<u8>> {
    let transparent_index = palette.transparent_index();

    optimize_inner(
        pixel_oklab,
        Some(pixels),
        width,
        height,
        weights,
        palette,
        initial_indices,
        transparent_index,
        base_tolerance,
        min_budget_floor,
        stop,
    )
    .at()
}

/// Core single-pass optimization.
///
/// Merges filter selection and index optimization into one pass using the
/// vendored LZ77 predictor. For each row:
/// 1. Pre-score 5 filters → keep top K=3
/// 2. For each top-K filter: run DP index optimization → get optimized indices
/// 3. Feed (filter, optimized indices) through predictor → size estimate
/// 4. Row-pair lookahead defers decisions using predictor snapshots
#[allow(clippy::too_many_arguments)]
fn optimize_inner(
    pixel_oklab: &[OKLab],
    pixels_rgba: Option<&[crate::packed::Rgba8]>,
    width: usize,
    height: usize,
    weights: &[f32],
    palette: &Palette,
    initial_indices: &[u8],
    transparent_index: Option<u8>,
    base_tolerance: f32,
    min_budget_floor: f32,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<u8>> {
    let n_colors = palette.len();
    let bit_depth = select_bit_depth(n_colors);
    let row_bytes = packed_row_bytes(width, bit_depth);
    let filtered_row_size = row_bytes + 1;

    let mut candidates = build_candidates(
        pixel_oklab,
        pixels_rgba,
        weights,
        palette,
        initial_indices,
        base_tolerance,
        min_budget_floor,
        stop,
    )
    .at()?;

    // Pin transparent pixels to their index
    if let Some(ti) = transparent_index {
        for (i, &idx) in initial_indices.iter().enumerate() {
            if idx == ti {
                candidates.indices[i] = [ti; MAX_CANDIDATES];
                candidates.counts[i] = 1;
            }
        }
    }

    // ═══════════════════════════════════════════════════════════════════════
    // Single-pass: merged filter selection + index optimization
    // with row-pair lookahead via predictor snapshots
    // ═══════════════════════════════════════════════════════════════════════

    let mut optimized_indices = initial_indices.to_vec();
    let zero_row = vec![0u8; row_bytes];

    // Working buffers reused across all rows and filters (zero per-row allocations)
    let mut filtered_buf = vec![0u8; filtered_row_size];
    let mut backptrs = vec![[0u8; MAX_CANDIDATES]; width];
    let mut packed_init = vec![0u8; row_bytes];
    let mut opt_row_buf = vec![0u8; width];
    let mut packed_opt_buf = vec![0u8; row_bytes];
    let mut best_opt_indices = vec![0u8; width];
    let mut best_opt_packed = vec![0u8; row_bytes];
    let mut best_init_indices = vec![0u8; width];
    let mut best_init_packed = vec![0u8; row_bytes];
    let mut best_opt_cur_indices = vec![0u8; width];
    let mut best_opt_cur_packed = vec![0u8; row_bytes];

    // The predictor tracks cumulative LZ77 state.
    let mut predictor = Predictor::new();
    // Single reusable 256 KB snapshot buffer so row-pair deferral does at most
    // ONE memcpy per deferred pair and ZERO 256 KB heap allocs after first use.
    let mut saved_snap: Option<PredictorSnapshot> = None;

    // Committed state: the packed row for the last committed row (used as "above")
    let mut committed_packed = vec![0u8; row_bytes];

    // Pending row-pair lookahead state (predictor itself holds the `opt` branch;
    // `saved_snap` holds the `init` branch, swapped in O(1) via Box pointer swap,
    // with `filtered_init`/`filtered_opt` restoring the diverged tail bytes in `data`).
    struct Pending {
        packed_init: Vec<u8>,
        filtered_init: Vec<u8>,
        bits_init: u64,
        packed_opt: Vec<u8>,
        filtered_opt: Vec<u8>,
        bits_opt: u64,
        pending_y: usize,
        opt_indices: Vec<u8>,
    }

    let mut pending: Option<Pending> = None;

    for y in 0..height {
        // Poll at the scanline boundary outside the per-pixel DP.
        crate::error::check_stop(stop)?;

        // Compact predictor buffer to bound memory (keeps last 32KB window).
        // Skip when pending snapshots exist — they reference data that compact
        // would trim, causing swap_snapshot() to produce inconsistent state.
        if pending.is_none() {
            predictor.compact();
        }

        let row_start = y * width;

        // Pack initial row
        let initial_row = &initial_indices[row_start..row_start + width];
        pack_row(initial_row, bit_depth, &mut packed_init);

        if let Some(pend) = pending.take() {
            // Resolve the pending row by evaluating current row under both paths
            // using zero-clone `feed_row_trial_bits` and O(1) pointer `swap_snapshot`.
            // At entry: `predictor` holds the prev=opt branch and `saved_snap` holds prev=init.

            // 1. Evaluate current row under prev=opt path (0 copies!).
            let above_opt = &pend.packed_opt;
            let top_opt = select_top_k_filters(&packed_init, above_opt);

            let mut best_on_opt: Option<(u64, u8)> = None;
            for &f in &top_opt {
                let n = apply_filter_bpp1_into(f, &packed_init, above_opt, &mut filtered_buf);
                let s = predictor.feed_row_trial_bits(&filtered_buf[..n]);
                if best_on_opt.is_none_or(|(bs, _)| s < bs) {
                    best_on_opt = Some((s, f));
                    best_opt_cur_indices.copy_from_slice(initial_row);
                    best_opt_cur_packed.copy_from_slice(&packed_init);
                }

                dp_row_optimize_into(
                    width,
                    f,
                    &candidates,
                    initial_row,
                    row_start,
                    above_opt,
                    true,
                    bit_depth,
                    row_bytes,
                    &mut backptrs,
                    &mut opt_row_buf,
                );
                pack_row(&opt_row_buf, bit_depth, &mut packed_opt_buf);
                if packed_opt_buf != packed_init {
                    let n =
                        apply_filter_bpp1_into(f, &packed_opt_buf, above_opt, &mut filtered_buf);
                    let s = predictor.feed_row_trial_bits(&filtered_buf[..n]);
                    if best_on_opt.is_none_or(|(bs, _)| s < bs) {
                        best_on_opt = Some((s, f));
                        best_opt_cur_indices.copy_from_slice(&opt_row_buf);
                        best_opt_cur_packed.copy_from_slice(&packed_opt_buf);
                    }
                }
            }

            // 2. O(1) pointer swap: predictor -> prev=init, saved_snap -> prev=opt,
            // and restore init's filtered scanline bytes in predictor's shared data tail.
            let snap = saved_snap.as_mut().unwrap();
            predictor.swap_snapshot(snap);
            predictor.restore_tail_bytes(&pend.filtered_init);
            let above_init = &pend.packed_init;
            let top_init = select_top_k_filters(&packed_init, above_init);

            let mut best_on_init: Option<(u64, u8)> = None;
            for &f in &top_init {
                let n = apply_filter_bpp1_into(f, &packed_init, above_init, &mut filtered_buf);
                let s = predictor.feed_row_trial_bits(&filtered_buf[..n]);
                if best_on_init.is_none_or(|(bs, _)| s < bs) {
                    best_on_init = Some((s, f));
                    best_init_indices.copy_from_slice(initial_row);
                    best_init_packed.copy_from_slice(&packed_init);
                }

                dp_row_optimize_into(
                    width,
                    f,
                    &candidates,
                    initial_row,
                    row_start,
                    above_init,
                    true,
                    bit_depth,
                    row_bytes,
                    &mut backptrs,
                    &mut opt_row_buf,
                );
                pack_row(&opt_row_buf, bit_depth, &mut packed_opt_buf);
                if packed_opt_buf != packed_init {
                    let n =
                        apply_filter_bpp1_into(f, &packed_opt_buf, above_init, &mut filtered_buf);
                    let s = predictor.feed_row_trial_bits(&filtered_buf[..n]);
                    if best_on_init.is_none_or(|(bs, _)| s < bs) {
                        best_on_init = Some((s, f));
                        best_init_indices.copy_from_slice(&opt_row_buf);
                        best_init_packed.copy_from_slice(&packed_opt_buf);
                    }
                }
            }

            // Compare true cumulative bits after BOTH rows (y-1 and y) without double-counting y-1.
            let total_init = best_on_init.map_or(u64::MAX, |b| b.0);
            let total_opt = best_on_opt.map_or(u64::MAX, |b| b.0);

            let prev_start = pend.pending_y * width;
            if total_opt < total_init {
                // Swap back to prev=opt in O(1) and restore opt's filtered tail bytes.
                predictor.swap_snapshot(snap);
                predictor.restore_tail_bytes(&pend.filtered_opt);
                optimized_indices[prev_start..prev_start + width]
                    .copy_from_slice(&pend.opt_indices);
                committed_packed.copy_from_slice(&pend.packed_opt);

                if let Some((_, cur_f)) = best_on_opt {
                    if best_opt_cur_indices.as_slice() != initial_row {
                        optimized_indices[row_start..row_start + width]
                            .copy_from_slice(&best_opt_cur_indices);
                    }
                    let n = apply_filter_bpp1_into(
                        cur_f,
                        &best_opt_cur_packed,
                        above_opt,
                        &mut filtered_buf,
                    );
                    predictor.feed_row_bits(&filtered_buf[..n]);
                    committed_packed.copy_from_slice(&best_opt_cur_packed);
                }
            } else {
                // Predictor is ALREADY at prev=init (0 copies!).
                committed_packed.copy_from_slice(&pend.packed_init);

                if let Some((_, cur_f)) = best_on_init {
                    if best_init_indices.as_slice() != initial_row {
                        optimized_indices[row_start..row_start + width]
                            .copy_from_slice(&best_init_indices);
                    }
                    let n = apply_filter_bpp1_into(
                        cur_f,
                        &best_init_packed,
                        above_init,
                        &mut filtered_buf,
                    );
                    predictor.feed_row_bits(&filtered_buf[..n]);
                    committed_packed.copy_from_slice(&best_init_packed);
                }
            }
            continue;
        }

        // Determine the "above" row for filter context
        let above = if y > 0 {
            &committed_packed[..]
        } else {
            &zero_row[..]
        };

        // Top-K filter selection
        let top_filters = select_top_k_filters(&packed_init, above);

        let mut best_init: Option<(u8, u64)> = None;
        let mut best_opt: Option<(u8, u64)> = None;

        for &f in &top_filters {
            let n = apply_filter_bpp1_into(f, &packed_init, above, &mut filtered_buf);
            let bits_init = predictor.feed_row_trial_bits(&filtered_buf[..n]);

            if best_init.is_none_or(|(_, bs)| bits_init < bs) {
                best_init = Some((f, bits_init));
            }

            dp_row_optimize_into(
                width,
                f,
                &candidates,
                initial_row,
                row_start,
                above,
                y > 0,
                bit_depth,
                row_bytes,
                &mut backptrs,
                &mut opt_row_buf,
            );
            pack_row(&opt_row_buf, bit_depth, &mut packed_opt_buf);

            if packed_opt_buf != packed_init {
                let n = apply_filter_bpp1_into(f, &packed_opt_buf, above, &mut filtered_buf);
                let bits_opt = predictor.feed_row_trial_bits(&filtered_buf[..n]);

                if best_opt.is_none_or(|(_, bs)| bits_opt < bs) {
                    best_opt = Some((f, bits_opt));
                    best_opt_indices.copy_from_slice(&opt_row_buf);
                    best_opt_packed.copy_from_slice(&packed_opt_buf);
                }
            }
        }

        let (bi_filter, bi_bits) = best_init.unwrap();
        let indices_differ = best_opt.is_some() && best_opt_packed != packed_init;

        if indices_differ {
            let (bo_filter, bo_bits) = best_opt.unwrap();

            // Defer decision to next row whenever optimization saves >= 4 bits (0.5 byte)
            if bo_bits + 4 < bi_bits {
                match saved_snap.as_mut() {
                    Some(dst) => predictor.snapshot_into(dst),
                    None => saved_snap = Some(predictor.snapshot()),
                }

                let n = apply_filter_bpp1_into(bi_filter, &packed_init, above, &mut filtered_buf);
                let filtered_init = filtered_buf[..n].to_vec();
                let bits_init = predictor.feed_row_bits(&filtered_init);

                predictor.swap_snapshot(saved_snap.as_mut().unwrap());

                let n =
                    apply_filter_bpp1_into(bo_filter, &best_opt_packed, above, &mut filtered_buf);
                let filtered_opt = filtered_buf[..n].to_vec();
                let bits_opt = predictor.feed_row_bits(&filtered_opt);

                pending = Some(Pending {
                    packed_init: packed_init.clone(),
                    filtered_init,
                    bits_init,
                    packed_opt: best_opt_packed.clone(),
                    filtered_opt,
                    bits_opt,
                    pending_y: y,
                    opt_indices: best_opt_indices.clone(),
                });
                continue;
            }
        }

        // Commit best initial (predictor is already at pre-row state — zero restore!)
        let n = apply_filter_bpp1_into(bi_filter, &packed_init, above, &mut filtered_buf);
        predictor.feed_row_bits(&filtered_buf[..n]);
        committed_packed.copy_from_slice(&packed_init);
    }

    // Resolve any pending last row
    if let Some(pend) = pending {
        let prev_start = pend.pending_y * width;
        if pend.bits_opt < pend.bits_init {
            optimized_indices[prev_start..prev_start + width].copy_from_slice(&pend.opt_indices);
        }
    }

    Ok(optimized_indices)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn paeth_predictor_basic() {
        assert_eq!(paeth_predictor(100, 100, 100), 100);
        assert_eq!(paeth_predictor(10, 20, 15), 15);
        assert_eq!(paeth_predictor(0, 0, 0), 0);
    }

    #[test]
    fn filter_none_is_identity() {
        assert_eq!(compute_filtered_byte(0, 42, 0, 0, 0), 42);
        assert_eq!(compute_filtered_byte(0, 255, 100, 200, 50), 255);
    }

    #[test]
    fn filter_sub() {
        assert_eq!(compute_filtered_byte(1, 100, 50, 0, 0), 50);
        assert_eq!(compute_filtered_byte(1, 10, 20, 0, 0), 246);
    }

    #[test]
    fn filter_up() {
        assert_eq!(compute_filtered_byte(2, 100, 0, 50, 0), 50);
    }

    #[test]
    fn select_bit_depth_correct() {
        assert_eq!(select_bit_depth(2), 1);
        assert_eq!(select_bit_depth(4), 2);
        assert_eq!(select_bit_depth(16), 4);
        assert_eq!(select_bit_depth(17), 8);
        assert_eq!(select_bit_depth(256), 8);
    }

    #[test]
    fn pack_row_8bit() {
        let indices = [0, 1, 2, 3];
        let mut out = [0u8; 4];
        pack_row(&indices, 8, &mut out);
        assert_eq!(out, [0, 1, 2, 3]);
    }

    #[test]
    fn pack_row_4bit() {
        let indices = [0x0A, 0x0B, 0x0C];
        let mut out = [0u8; 2];
        pack_row(&indices, 4, &mut out);
        assert_eq!(out[0], 0xAB);
        assert_eq!(out[1], 0xC0);
    }

    #[test]
    fn top_k_filter_selection() {
        // All zeros — None filter should score well (already 0)
        let packed = vec![0u8; 100];
        let prev = vec![0u8; 100];
        let top = select_top_k_filters(&packed, &prev);
        // Filter 0 (None) should be in top 3 since all bytes are 0
        assert!(
            top.contains(&0),
            "filter None should be top-K for all-zero data"
        );
    }

    #[test]
    fn optimize_rgb_produces_valid_output() {
        let pixels: Vec<crate::packed::Rgb8> = vec![
            crate::packed::Rgb8::new(255, 0, 0),
            crate::packed::Rgb8::new(0, 255, 0),
            crate::packed::Rgb8::new(0, 0, 255),
            crate::packed::Rgb8::new(255, 255, 0),
            crate::packed::Rgb8::new(255, 0, 0),
            crate::packed::Rgb8::new(0, 255, 0),
            crate::packed::Rgb8::new(0, 0, 255),
            crate::packed::Rgb8::new(255, 255, 0),
        ];
        let width = 4;
        let height = 2;
        let weights = vec![1.0f32; 8];

        let centroids: Vec<OKLab> = [
            crate::packed::Rgb8::new(255u8, 0, 0),
            crate::packed::Rgb8::new(0, 255, 0),
            crate::packed::Rgb8::new(0, 0, 255),
            crate::packed::Rgb8::new(255, 255, 0),
        ]
        .iter()
        .map(|c| crate::oklab::srgb_to_oklab(c.r, c.g, c.b))
        .collect();
        let pal = Palette::from_centroids_sorted(
            centroids,
            false,
            crate::palette::PaletteSortStrategy::Luminance,
        );

        let indices: Vec<u8> = pixels
            .iter()
            .map(|p| {
                let lab = crate::oklab::srgb_to_oklab(p.r, p.g, p.b);
                pal.nearest(lab)
            })
            .collect();

        let opt_indices = optimize_rgb(
            &pixels,
            width,
            height,
            &weights,
            &pal,
            &indices,
            7,
            0.01,
            &enough::Unstoppable,
        )
        .unwrap();

        assert_eq!(opt_indices.len(), width * height);
        for &idx in &opt_indices {
            assert!((idx as usize) < pal.len(), "invalid index {idx}");
        }

        // Cancellation during candidate construction aborts the DP.
        let cancelled = optimize_rgb(
            &pixels,
            width,
            height,
            &weights,
            &pal,
            &indices,
            7,
            0.01,
            &AlwaysStop,
        );
        assert!(matches!(
            cancelled.unwrap_err().error(),
            crate::QuantizeError::Cancelled(_)
        ));
    }

    /// A [`enough::Stop`] that is already cancelled.
    struct AlwaysStop;

    impl enough::Stop for AlwaysStop {
        fn check(&self) -> Result<(), enough::StopReason> {
            Err(enough::StopReason::Cancelled)
        }
    }

    /// A [`enough::Stop`] that never stops but records how often it was polled.
    struct CountingStop(core::sync::atomic::AtomicUsize);

    impl enough::Stop for CountingStop {
        fn check(&self) -> Result<(), enough::StopReason> {
            self.0.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            Ok(())
        }
    }

    /// The joint optimizer must poll `stop` at every scanline boundary *and*
    /// while building the per-pixel candidate table. Counting the polls pins
    /// both check sites: dropping either one takes the count below the bound.
    #[test]
    fn joint_polls_stop_per_scanline_and_while_building_candidates() {
        // 8x16 keeps the row loop long enough that a per-row poll dominates.
        let (width, height) = (8usize, 16usize);
        let mut pixels = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                pixels.push(crate::packed::Rgb8::new(
                    (x * 31) as u8,
                    (y * 15) as u8,
                    ((x + y) * 7) as u8,
                ));
            }
        }
        let weights = vec![1.0f32; width * height];

        let centroids: Vec<OKLab> = [
            crate::packed::Rgb8::new(255u8, 0, 0),
            crate::packed::Rgb8::new(0, 255, 0),
            crate::packed::Rgb8::new(0, 0, 255),
            crate::packed::Rgb8::new(255, 255, 0),
        ]
        .iter()
        .map(|c| crate::oklab::srgb_to_oklab(c.r, c.g, c.b))
        .collect();
        let pal = Palette::from_centroids_sorted(
            centroids,
            false,
            crate::palette::PaletteSortStrategy::Luminance,
        );
        let indices: Vec<u8> = pixels
            .iter()
            .map(|p| pal.nearest(crate::oklab::srgb_to_oklab(p.r, p.g, p.b)))
            .collect();

        let stop = CountingStop(core::sync::atomic::AtomicUsize::new(0));
        let out = optimize_rgb(
            &pixels, width, height, &weights, &pal, &indices, 7, 0.01, &stop,
        )
        .unwrap();
        assert_eq!(out.len(), width * height);

        // 1 poll for the (single-stride) candidate pass + 1 per scanline.
        let polls = stop.0.load(core::sync::atomic::Ordering::Relaxed);
        assert!(
            polls > height,
            "expected at least {} stop polls (1 candidate-pass + {height} scanlines), got {polls}",
            height + 1
        );
    }

    #[test]
    fn filter_none_preserves_mid_palette_runs_instead_of_pulling_toward_zero() {
        // Palette indices near 128: old Filter::None DP minimized sym_dist(idx),
        // pulling every pixel toward 0 or 255. Fixed Filter::None DP must keep
        // horizontal/vertical exact matches intact.
        let width = 8usize;
        let mut indices = vec![[0u8; MAX_CANDIDATES]; width];
        let mut q_costs = vec![[0.0f32; MAX_CANDIDATES]; width];
        let trans_costs = vec![0.05f32; width];
        let counts = vec![2u8; width];
        let above_row = [128u8; 8];
        for x in 0..width {
            // Candidate 0 is the exact match 128; candidate 1 is index 0 (smaller
            // sym_dist) with tiny distortion cost.
            indices[x][0] = 128;
            indices[x][1] = 0;
            q_costs[x][0] = 0.0;
            q_costs[x][1] = 0.001;
        }
        let cands = Candidates {
            indices,
            q_costs,
            trans_costs,
            counts,
        };
        let mut backptrs = vec![[0u8; MAX_CANDIDATES]; width];
        let mut out = vec![0u8; width];
        dp_row_optimize_8bit_none(width, &cands, 0, &above_row, &mut backptrs, &mut out);
        assert_eq!(
            out, [128u8; 8],
            "Filter::None DP must preserve exact 2D run"
        );
    }

    #[test]
    fn subbyte_joint_preserves_initial_non_boundary_pixels() {
        // 4-bit depth (ppb=2): even x are non-boundary, odd x are boundary.
        // Even when candidate slot 0 differs from initial_row[x] (e.g. from dithering),
        // non-boundary pixels must preserve initial_row[x].
        let width = 6usize;
        let mut indices = vec![[0u8; MAX_CANDIDATES]; width];
        let mut q_costs = vec![[0.0f32; MAX_CANDIDATES]; width];
        let trans_costs = vec![0.03f32; width];
        let counts = vec![2u8; width];
        let initial_row = [5u8, 6, 7, 8, 9, 10];
        for x in 0..width {
            indices[x][0] = 1; // nearest != initial
            indices[x][1] = initial_row[x];
            q_costs[x][0] = 0.0;
            q_costs[x][1] = 0.001;
        }
        let cands = Candidates {
            indices,
            q_costs,
            trans_costs,
            counts,
        };
        let mut out = vec![0u8; width];
        dp_row_optimize_subbyte(
            width,
            0,
            &cands,
            &initial_row,
            0,
            &[0u8; 3],
            false,
            4,
            3,
            &mut out,
        );
        assert_eq!(out[0], initial_row[0]);
        assert_eq!(out[2], initial_row[2]);
        assert_eq!(out[4], initial_row[4]);
    }

    #[test]
    fn rgba_binary_and_full_alpha_joint_preserves_transparency_and_opaqueness() {
        let (width, height) = (16usize, 8usize);
        let mut pixels = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                let a = if x < 4 {
                    0u8
                } else if x < 8 {
                    128u8
                } else {
                    255u8
                };
                pixels.push(crate::packed::Rgba8::new(
                    (40 + x * 12) as u8,
                    (60 + y * 20) as u8,
                    180,
                    a,
                ));
            }
        }
        let cfg = crate::QuantizeConfig::new(crate::OutputFormat::Png)
            .with_optimize_for(crate::OptimizeFor::Size)
            .with_effort(crate::Effort::Best)
            .with_max_colors(32);
        let res = crate::quantize_rgba(
            &pixels
                .iter()
                .map(|p| rgb::RGBA {
                    r: p.r,
                    g: p.g,
                    b: p.b,
                    a: p.a,
                })
                .collect::<Vec<_>>(),
            width,
            height,
            &cfg,
        )
        .unwrap();
        let pal = res.palette_rgba();
        for (i, p) in pixels.iter().enumerate() {
            let entry = pal[res.indices()[i] as usize];
            if p.a == 0 {
                assert_eq!(entry[3], 0, "transparent pixel {i} turned opaque");
            } else if p.a == 255 {
                assert_eq!(entry[3], 255, "opaque pixel {i} turned translucent");
            }
        }

        // Also test binary-alpha (only 0 and 255, no partial alpha in palette)
        let bin_pixels: Vec<rgb::RGBA<u8>> = pixels
            .iter()
            .map(|p| rgb::RGBA {
                r: p.r,
                g: p.g,
                b: p.b,
                a: if p.a == 0 { 0 } else { 255 },
            })
            .collect();
        let bin_res = crate::quantize_rgba(&bin_pixels, width, height, &cfg).unwrap();
        let bin_pal = bin_res.palette_rgba();
        for (i, p) in bin_pixels.iter().enumerate() {
            let entry = bin_pal[bin_res.indices()[i] as usize];
            if p.a == 0 {
                assert_eq!(entry[3], 0, "binary transparent pixel {i} turned opaque");
            } else {
                assert_eq!(entry[3], 255, "binary opaque pixel {i} turned transparent");
            }
        }
    }

    #[test]
    fn aq_masked_joint_preserves_smooth_weight_one_pixels() {
        // With varying weights (not all 1.0), smooth pixels (w = 1.0) have zero
        // transition budget and must keep their initial indices untouched.
        let (width, height) = (8usize, 4usize);
        let mut pixels = Vec::with_capacity(width * height);
        let mut weights = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                let v = (60 + x * 12 + y * 5) as u8;
                pixels.push(crate::packed::Rgb8::new(v, v, v));
                // Top half smooth (w=1.0), bottom half textured (w=0.2)
                weights.push(if y < 2 { 1.0 } else { 0.2 });
            }
        }
        let centroids: Vec<OKLab> = (0..16)
            .map(|i| {
                let v = (i * 17) as u8;
                crate::oklab::srgb_to_oklab(v, v, v)
            })
            .collect();
        let pal = Palette::from_centroids_sorted(
            centroids,
            false,
            crate::palette::PaletteSortStrategy::Luminance,
        );
        let init: Vec<u8> = pixels
            .iter()
            .map(|p| pal.nearest(crate::oklab::srgb_to_oklab(p.r, p.g, p.b)))
            .collect();
        let out = optimize_rgb(
            &pixels,
            width,
            height,
            &weights,
            &pal,
            &init,
            7,
            0.035,
            &enough::Unstoppable,
        )
        .unwrap();
        assert_eq!(
            &out[..width * 2],
            &init[..width * 2],
            "smooth w=1.0 pixels must not be distorted by AQ-masked joint pass"
        );
    }
}
