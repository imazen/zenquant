use whereat::ResultAtExt;

extern crate alloc;
use alloc::vec;
use alloc::vec::Vec;

#[allow(unused_imports)]
use num_traits::Float;

use crate::oklab::{OKLab, OKLabA};

/// Sampled-pixel stride between stop checks inside the per-pixel
/// k-means assignment passes — same cadence as `CANCEL_STRIDE` in `joint.rs`.
const CANCEL_STRIDE: usize = 8192;

// Old median cut kept for comparison tests only.
#[cfg(test)]
/// A box of color entries for median cut subdivision.
#[derive(Debug, Clone)]
struct ColorBox {
    entries: Vec<(OKLab, f32)>, // (color, accumulated_weight)
}

#[cfg(test)]
impl ColorBox {
    fn new(entries: Vec<(OKLab, f32)>) -> Self {
        Self { entries }
    }

    fn total_weight(&self) -> f32 {
        self.entries.iter().map(|(_, w)| w).sum()
    }

    /// Compute the range (max - min) along each OKLab axis.
    fn ranges(&self) -> (f32, f32, f32) {
        let mut l_min = f32::MAX;
        let mut l_max = f32::MIN;
        let mut a_min = f32::MAX;
        let mut a_max = f32::MIN;
        let mut b_min = f32::MAX;
        let mut b_max = f32::MIN;

        for (lab, _) in &self.entries {
            l_min = l_min.min(lab.l);
            l_max = l_max.max(lab.l);
            a_min = a_min.min(lab.a);
            a_max = a_max.max(lab.a);
            b_min = b_min.min(lab.b);
            b_max = b_max.max(lab.b);
        }

        (l_max - l_min, a_max - a_min, b_max - b_min)
    }

    /// Volume of this box (product of ranges).
    fn volume(&self) -> f32 {
        let (rl, ra, rb) = self.ranges();
        rl * ra * rb
    }

    /// Split priority: larger weighted boxes with more color variation split first.
    fn priority(&self) -> f32 {
        self.total_weight() * self.volume()
    }

    /// Weighted centroid of all entries.
    fn centroid(&self) -> OKLab {
        let mut l_sum = 0.0f32;
        let mut a_sum = 0.0f32;
        let mut b_sum = 0.0f32;
        let mut w_sum = 0.0f32;

        for (lab, w) in &self.entries {
            l_sum += lab.l * w;
            a_sum += lab.a * w;
            b_sum += lab.b * w;
            w_sum += w;
        }

        if w_sum < 1e-10 {
            return OKLab::new(0.0, 0.0, 0.0);
        }

        OKLab::new(l_sum / w_sum, a_sum / w_sum, b_sum / w_sum)
    }

    /// Split this box along the axis with the largest range at the weighted median.
    fn split(mut self) -> (ColorBox, ColorBox) {
        let (rl, ra, rb) = self.ranges();

        // Choose split axis
        let axis = if rl >= ra && rl >= rb {
            0 // L
        } else if ra >= rb {
            1 // a
        } else {
            2 // b
        };

        // Sort by chosen axis
        self.entries.sort_unstable_by(|a, b| {
            let va = match axis {
                0 => a.0.l,
                1 => a.0.a,
                _ => a.0.b,
            };
            let vb = match axis {
                0 => b.0.l,
                1 => b.0.a,
                _ => b.0.b,
            };
            va.partial_cmp(&vb).unwrap_or(core::cmp::Ordering::Equal)
        });

        // Find weighted median split point
        let half_weight = self.total_weight() / 2.0;
        let mut accumulated = 0.0f32;
        let mut split_idx = 1; // At least one entry per side

        for (i, (_, w)) in self.entries.iter().enumerate() {
            accumulated += w;
            if accumulated >= half_weight && i + 1 < self.entries.len() {
                split_idx = i + 1;
                break;
            }
        }

        // Ensure at least one entry per side
        split_idx = split_idx.max(1).min(self.entries.len() - 1);

        let right = self.entries.split_off(split_idx);
        (ColorBox::new(self.entries), ColorBox::new(right))
    }
}

#[cfg(test)]
/// Perform weighted median cut quantization.
///
/// Takes histogram entries (OKLab color, accumulated weight) and produces
/// up to `max_colors` palette centroids in OKLab space.
///
/// If `refine` is true, performs k-means refinement after median cut.
pub fn median_cut(histogram: Vec<(OKLab, f32)>, max_colors: usize, refine: bool) -> Vec<OKLab> {
    if histogram.is_empty() {
        return Vec::new();
    }

    if histogram.len() <= max_colors {
        return histogram.into_iter().map(|(lab, _)| lab).collect();
    }

    let mut boxes = Vec::with_capacity(max_colors);
    boxes.push(ColorBox::new(histogram));

    while boxes.len() < max_colors {
        // Find the box with highest priority to split
        let best_idx = boxes
            .iter()
            .enumerate()
            .filter(|(_, b)| b.entries.len() >= 2)
            .max_by(|(_, a), (_, b)| {
                a.priority()
                    .partial_cmp(&b.priority())
                    .unwrap_or(core::cmp::Ordering::Equal)
            })
            .map(|(i, _)| i);

        let Some(idx) = best_idx else {
            break; // No more splittable boxes
        };

        let to_split = boxes.swap_remove(idx);
        let (left, right) = to_split.split();
        boxes.push(left);
        boxes.push(right);
    }

    let mut palette: Vec<OKLab> = boxes.iter().map(|b| b.centroid()).collect();

    if refine {
        // Collect all histogram entries for refinement
        let all_entries: Vec<(OKLab, f32)> = boxes.into_iter().flat_map(|b| b.entries).collect();
        palette = kmeans_refine(palette, &all_entries, &enough::Unstoppable)
            .expect("unstoppable refinement");
    }

    palette
}

/// Weighted k-means refinement with convergence checking.
/// Runs up to 32 iterations, stops early if centroids stabilize.
fn kmeans_refine(
    mut centroids: Vec<OKLab>,
    entries: &[(OKLab, f32)],
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<OKLab>> {
    const MAX_ITERS: usize = 32;
    const CONVERGENCE_THRESHOLD: f32 = 1e-6; // max centroid movement² to stop

    let k = centroids.len();
    let use_simd = k <= 256;
    let entry_labs: Vec<OKLab> = if use_simd {
        entries.iter().map(|(lab, _)| *lab).collect()
    } else {
        Vec::new()
    };
    let mut assign_buf = if use_simd {
        vec![0u8; entries.len().min(CANCEL_STRIDE)]
    } else {
        Vec::new()
    };
    let mut sums_l = vec![0.0f32; k];
    let mut sums_a = vec![0.0f32; k];
    let mut sums_b = vec![0.0f32; k];
    let mut weights = vec![0.0f32; k];

    for _ in 0..MAX_ITERS {
        // Cooperative cancellation at the iteration boundary, and inside the
        // per-entry pass at CANCEL_STRIDE cadence — one iteration over a large
        // histogram is tens of ms of nearest-centroid lookups.
        crate::error::check_stop(stop)?;
        sums_l.fill(0.0);
        sums_a.fill(0.0);
        sums_b.fill(0.0);
        weights.fill(0.0);

        if use_simd {
            let simd_layout = crate::simd::PaletteSimd::from_oklab_slice(&centroids, 0);
            for (chunk_idx, chunk) in entries.chunks(CANCEL_STRIDE).enumerate() {
                crate::error::check_stop(stop)?;
                let start = chunk_idx * CANCEL_STRIDE;
                let end = start + chunk.len();
                let assigned = &mut assign_buf[..chunk.len()];
                simd_layout.nearest_batch(&entry_labs[start..end], assigned);
                for (&(lab, w), &nearest) in chunk.iter().zip(assigned.iter()) {
                    let ni = nearest as usize;
                    sums_l[ni] += lab.l * w;
                    sums_a[ni] += lab.a * w;
                    sums_b[ni] += lab.b * w;
                    weights[ni] += w;
                }
            }
        } else {
            // Assign each entry to nearest centroid
            for chunk in entries.chunks(CANCEL_STRIDE) {
                crate::error::check_stop(stop)?;
                for &(lab, w) in chunk {
                    let nearest = find_nearest(&centroids, lab);
                    sums_l[nearest] += lab.l * w;
                    sums_a[nearest] += lab.a * w;
                    sums_b[nearest] += lab.b * w;
                    weights[nearest] += w;
                }
            }
        }

        // Recompute centroids and track movement
        let mut max_movement = 0.0f32;
        for i in 0..k {
            if weights[i] > 1e-10 {
                let new_centroid = OKLab::new(
                    sums_l[i] / weights[i],
                    sums_a[i] / weights[i],
                    sums_b[i] / weights[i],
                );
                max_movement = max_movement.max(centroids[i].distance_sq(new_centroid));
                centroids[i] = new_centroid;
            }
        }

        if max_movement < CONVERGENCE_THRESHOLD {
            break;
        }
    }

    Ok(centroids)
}

// =====================================================================
// Variance-minimizing quantization (direct entry-based, Wu-style splitting)
// =====================================================================

/// Get a specific axis value from an OKLab color.
#[inline]
#[allow(dead_code)] // Used by wu_quantize (test-only)
fn get_axis_3d(lab: &OKLab, axis: u8) -> f32 {
    match axis {
        0 => lab.l,
        1 => lab.a,
        _ => lab.b,
    }
}

/// Compute weighted variance of histogram entries: Var = sum(x²w)/W - (sum(xw)/W)² per axis.
#[allow(dead_code)] // Used by wu_quantize (test-only)
fn variance_from_stats_3d(w: f64, sl: f64, sa: f64, sb: f64, sl2: f64, sa2: f64, sb2: f64) -> f64 {
    if w < 1e-10 {
        return 0.0;
    }
    (sl2 - sl * sl / w) + (sa2 - sa * sa / w) + (sb2 - sb * sb / w)
}

/// Variance-minimizing quantization (Wu-style greedy splitting on histogram entries).
///
/// Operates directly on floating-point OKLab histogram entries — no fixed-resolution
/// grid, so there's no binning precision loss. Greedily splits the highest-variance
/// cluster at the position minimizing total within-cluster variance.
///
/// If `refine` is true, follows up with k-means refinement on histogram entries.
#[allow(dead_code)]
pub fn wu_quantize(histogram: Vec<(OKLab, f32)>, max_colors: usize, refine: bool) -> Vec<OKLab> {
    wu_quantize_with_stop(histogram, max_colors, refine, &enough::Unstoppable)
        .expect("unstoppable wu_quantize")
}

/// Variance-minimizing Wu quantization with cooperative cancellation.
pub(crate) fn wu_quantize_with_stop(
    histogram: Vec<(OKLab, f32)>,
    max_colors: usize,
    refine: bool,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<OKLab>> {
    crate::error::check_stop(stop)?;
    if histogram.is_empty() {
        return Ok(Vec::new());
    }

    if histogram.len() <= max_colors {
        return Ok(histogram.into_iter().map(|(lab, _)| lab).collect());
    }

    let n = histogram.len();
    let mut indices: Vec<usize> = (0..n).collect();

    // Compute initial total stats
    let mut tw = 0.0f64;
    let mut tl = 0.0f64;
    let mut ta = 0.0f64;
    let mut tb = 0.0f64;
    let mut tl2 = 0.0f64;
    let mut ta2 = 0.0f64;
    let mut tb2 = 0.0f64;
    for &(lab, w) in &histogram {
        let w64 = w as f64;
        tw += w64;
        let (l, a, b) = (lab.l as f64, lab.a as f64, lab.b as f64);
        tl += l * w64;
        ta += a * w64;
        tb += b * w64;
        tl2 += l * l * w64;
        ta2 += a * a * w64;
        tb2 += b * b * w64;
    }
    let initial_var = variance_from_stats_3d(tw, tl, ta, tb, tl2, ta2, tb2);

    // Each box: (start, end, variance) — contiguous range in `indices`
    let mut boxes: Vec<(usize, usize, f64)> = vec![(0, n, initial_var)];
    let mut buf: Vec<usize> = Vec::with_capacity(n);
    let mut best_sorted: Vec<usize> = Vec::with_capacity(n);

    while boxes.len() < max_colors {
        crate::error::check_stop(stop)?;
        // Find splittable box with highest variance
        let best = boxes
            .iter()
            .enumerate()
            .filter(|(_, (s, e, _))| e - s >= 2)
            .max_by(|(_, a), (_, b)| a.2.partial_cmp(&b.2).unwrap_or(core::cmp::Ordering::Equal));
        let Some((box_idx, &(start, end, box_var))) = best else {
            break;
        };
        if box_var < 1e-12 {
            break;
        }

        let m = end - start;
        buf.clear();
        buf.extend_from_slice(&indices[start..end]);

        // Total stats for this box
        let (bw, bl, ba, bb, bl2, ba2, bb2) = {
            let (mut w, mut sl, mut sa, mut sb, mut sl2, mut sa2, mut sb2) =
                (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for &i in &buf {
                let (lab, wt) = &histogram[i];
                let w64 = *wt as f64;
                w += w64;
                let (l, a, b) = (lab.l as f64, lab.a as f64, lab.b as f64);
                sl += l * w64;
                sa += a * w64;
                sb += b * w64;
                sl2 += l * l * w64;
                sa2 += a * a * w64;
                sb2 += b * b * w64;
            }
            (w, sl, sa, sb, sl2, sa2, sb2)
        };

        let mut best_var = f64::MAX;
        let mut best_split = 1usize;

        for axis in 0..3u8 {
            buf.sort_unstable_by(|&a, &b| {
                get_axis_3d(&histogram[a].0, axis)
                    .partial_cmp(&get_axis_3d(&histogram[b].0, axis))
                    .unwrap_or(core::cmp::Ordering::Equal)
            });

            // Running left accumulation
            let mut lw = 0.0f64;
            let mut ll = 0.0f64;
            let mut la = 0.0f64;
            let mut lb = 0.0f64;
            let mut ll2 = 0.0f64;
            let mut la2 = 0.0f64;
            let mut lb2 = 0.0f64;

            for pos in 0..m - 1 {
                let i = buf[pos];
                let (lab, w) = &histogram[i];
                let w64 = *w as f64;
                lw += w64;
                let (l, a, b) = (lab.l as f64, lab.a as f64, lab.b as f64);
                ll += l * w64;
                la += a * w64;
                lb += b * w64;
                ll2 += l * l * w64;
                la2 += a * a * w64;
                lb2 += b * b * w64;

                let rw = bw - lw;
                if lw < 1e-10 || rw < 1e-10 {
                    continue;
                }

                let lvar = variance_from_stats_3d(lw, ll, la, lb, ll2, la2, lb2);
                let rvar = variance_from_stats_3d(
                    rw,
                    bl - ll,
                    ba - la,
                    bb - lb,
                    bl2 - ll2,
                    ba2 - la2,
                    bb2 - lb2,
                );
                let total = lvar + rvar;

                if total < best_var {
                    best_var = total;
                    best_split = pos + 1;
                    best_sorted.clear();
                    best_sorted.extend_from_slice(&buf);
                }
            }
        }

        if best_var >= f64::MAX {
            break;
        }

        // Apply the best split
        indices[start..end].copy_from_slice(&best_sorted);
        let mid = start + best_split;

        let lvar = {
            let (mut w, mut sl, mut sa, mut sb, mut sl2, mut sa2, mut sb2) =
                (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for &i in &indices[start..mid] {
                let (lab, wt) = &histogram[i];
                let w64 = *wt as f64;
                w += w64;
                let (l, a, b) = (lab.l as f64, lab.a as f64, lab.b as f64);
                sl += l * w64;
                sa += a * w64;
                sb += b * w64;
                sl2 += l * l * w64;
                sa2 += a * a * w64;
                sb2 += b * b * w64;
            }
            variance_from_stats_3d(w, sl, sa, sb, sl2, sa2, sb2)
        };
        let rvar = {
            let (mut w, mut sl, mut sa, mut sb, mut sl2, mut sa2, mut sb2) =
                (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for &i in &indices[mid..end] {
                let (lab, wt) = &histogram[i];
                let w64 = *wt as f64;
                w += w64;
                let (l, a, b) = (lab.l as f64, lab.a as f64, lab.b as f64);
                sl += l * w64;
                sa += a * w64;
                sb += b * w64;
                sl2 += l * l * w64;
                sa2 += a * a * w64;
                sb2 += b * b * w64;
            }
            variance_from_stats_3d(w, sl, sa, sb, sl2, sa2, sb2)
        };

        boxes.swap_remove(box_idx);
        boxes.push((start, mid, lvar));
        boxes.push((mid, end, rvar));
    }

    // Extract centroids
    let mut palette: Vec<OKLab> = boxes
        .iter()
        .map(|&(s, e, _)| {
            let (mut w, mut sl, mut sa, mut sb) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for &i in &indices[s..e] {
                let (lab, wt) = &histogram[i];
                let w64 = *wt as f64;
                w += w64;
                sl += lab.l as f64 * w64;
                sa += lab.a as f64 * w64;
                sb += lab.b as f64 * w64;
            }
            if w < 1e-10 {
                OKLab::new(0.0, 0.0, 0.0)
            } else {
                OKLab::new((sl / w) as f32, (sa / w) as f32, (sb / w) as f32)
            }
        })
        .collect();

    if refine {
        palette = kmeans_refine(palette, &histogram, stop).at()?;
    }

    Ok(palette)
}

// =====================================================================
// Farthest-point seeding (deterministic k-means++)
// =====================================================================

/// Farthest-point seeding: deterministic k-means++ on histogram entries.
///
/// 1. First centroid = highest-weight entry
/// 2. Each subsequent = entry with max `sqrt(weight) * min_dist_sq` to existing centroids
/// 3. O(K*N) — trivial for 256 × 600-4000 histogram entries
pub fn farthest_point_seed(
    histogram: &[(OKLab, f32)],
    k: usize,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<OKLab>> {
    if histogram.is_empty() || k == 0 {
        return Ok(Vec::new());
    }

    let n = histogram.len();
    if n <= k {
        return Ok(histogram.iter().map(|(lab, _)| *lab).collect());
    }

    // Precompute sqrt(weight) once instead of K-1 times per entry, and fuse
    // distance update with next-best selection into one pass per centroid.
    let sqrt_w: Vec<f32> = histogram.iter().map(|(_, w)| w.sqrt()).collect();
    let mut min_dist = vec![f32::MAX; n];
    let mut centroids = Vec::with_capacity(k);

    // First centroid = highest-weight entry
    let first = histogram
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.1.partial_cmp(&b.1).unwrap_or(core::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0);
    centroids.push(histogram[first].0);

    // Update min distances from first centroid and find second centroid in one pass
    let mut best_idx = 0usize;
    let mut best_score = -1.0f32;
    let c0 = centroids[0];
    for i in 0..n {
        let d = histogram[i].0.distance_sq(c0);
        min_dist[i] = d;
        let score = sqrt_w[i] * d;
        if score > best_score {
            best_score = score;
            best_idx = i;
        }
    }

    for iter in 1..k {
        // Check for cancellation at each seed boundary.
        crate::error::check_stop(stop)?;
        let new_centroid = histogram[best_idx].0;
        centroids.push(new_centroid);

        if iter + 1 == k {
            break;
        }

        // Update min distances and pick next farthest entry in one pass
        best_idx = 0;
        best_score = -1.0f32;
        for i in 0..n {
            let d = histogram[i].0.distance_sq(new_centroid);
            let md = if d < min_dist[i] {
                min_dist[i] = d;
                d
            } else {
                min_dist[i]
            };
            let score = sqrt_w[i] * md;
            if score > best_score {
                best_score = score;
                best_idx = i;
            }
        }
    }

    Ok(centroids)
}

/// Quantize using farthest-point seeding + histogram-level k-means refinement.
///
/// Alternative to [`wu_quantize`]. Seeds centroids via farthest-point (deterministic
/// k-means++) then refines with k-means on histogram entries.
pub fn farthest_point_quantize(
    histogram: Vec<(OKLab, f32)>,
    max_colors: usize,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<OKLab>> {
    if histogram.is_empty() {
        return Ok(Vec::new());
    }
    if histogram.len() <= max_colors {
        // Few histogram entries — use them all as seeds but still run k-means
        // refinement so centroids snap to weighted means of their Voronoi cells.
        let seeds: Vec<OKLab> = histogram.iter().map(|(lab, _)| *lab).collect();
        return kmeans_refine(seeds, &histogram, stop).at();
    }

    let centroids = farthest_point_seed(&histogram, max_colors, stop).at()?;
    kmeans_refine(centroids, &histogram, stop).at()
}

// =====================================================================
// Variance-minimizing quantization — 4D alpha-aware variant
// =====================================================================

/// Get a specific axis value from an OKLabA color.
#[inline]
fn get_axis_4d(laba: &OKLabA, axis: u8) -> f32 {
    match axis {
        0 => laba.lab.l,
        1 => laba.lab.a,
        2 => laba.lab.b,
        _ => laba.alpha,
    }
}

/// Compute weighted variance of 4D (L, a, b, alpha) entries.
#[allow(clippy::too_many_arguments)]
fn variance_from_stats_4d(
    w: f64,
    sl: f64,
    sa: f64,
    sb: f64,
    sal: f64,
    sl2: f64,
    sa2: f64,
    sb2: f64,
    sal2: f64,
) -> f64 {
    if w < 1e-10 {
        return 0.0;
    }
    (sl2 - sl * sl / w) + (sa2 - sa * sa / w) + (sb2 - sb * sb / w) + (sal2 - sal * sal / w)
}

/// Variance-minimizing quantization with alpha as a 4th dimension.
///
/// Operates directly on floating-point OKLabA histogram entries.
/// If `refine` is true, follows up with k-means refinement on histogram entries.
pub fn wu_quantize_alpha(
    histogram: Vec<(OKLabA, f32)>,
    max_colors: usize,
    refine: bool,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<OKLabA>> {
    if histogram.is_empty() {
        return Ok(Vec::new());
    }

    if histogram.len() <= max_colors {
        return Ok(histogram.into_iter().map(|(laba, _)| laba).collect());
    }

    let n = histogram.len();
    let mut indices: Vec<usize> = (0..n).collect();

    // Compute initial total stats
    let mut tw = 0.0f64;
    let mut tl = 0.0f64;
    let mut ta = 0.0f64;
    let mut tb = 0.0f64;
    let mut tal = 0.0f64;
    let mut tl2 = 0.0f64;
    let mut ta2 = 0.0f64;
    let mut tb2 = 0.0f64;
    let mut tal2 = 0.0f64;
    for &(laba, w) in &histogram {
        let w64 = w as f64;
        tw += w64;
        let (l, a, b, al) = (
            laba.lab.l as f64,
            laba.lab.a as f64,
            laba.lab.b as f64,
            laba.alpha as f64,
        );
        tl += l * w64;
        ta += a * w64;
        tb += b * w64;
        tal += al * w64;
        tl2 += l * l * w64;
        ta2 += a * a * w64;
        tb2 += b * b * w64;
        tal2 += al * al * w64;
    }
    let initial_var = variance_from_stats_4d(tw, tl, ta, tb, tal, tl2, ta2, tb2, tal2);

    let mut boxes: Vec<(usize, usize, f64)> = vec![(0, n, initial_var)];
    let mut buf: Vec<usize> = Vec::with_capacity(n);
    let mut best_sorted: Vec<usize> = Vec::with_capacity(n);

    while boxes.len() < max_colors {
        // Check for cancellation before splitting the next box.
        crate::error::check_stop(stop)?;
        let best = boxes
            .iter()
            .enumerate()
            .filter(|(_, (s, e, _))| e - s >= 2)
            .max_by(|(_, a), (_, b)| a.2.partial_cmp(&b.2).unwrap_or(core::cmp::Ordering::Equal));
        let Some((box_idx, &(start, end, box_var))) = best else {
            break;
        };
        if box_var < 1e-12 {
            break;
        }

        let m = end - start;
        buf.clear();
        buf.extend_from_slice(&indices[start..end]);

        // Total stats for this box
        let (bw, bl, ba, bb, bal, bl2, ba2, bb2, bal2) = {
            let (mut w, mut sl, mut sa, mut sb, mut sal, mut sl2, mut sa2, mut sb2, mut sal2) = (
                0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64,
            );
            for &i in &buf {
                let (laba, wt) = &histogram[i];
                let w64 = *wt as f64;
                w += w64;
                let (l, a, b, al) = (
                    laba.lab.l as f64,
                    laba.lab.a as f64,
                    laba.lab.b as f64,
                    laba.alpha as f64,
                );
                sl += l * w64;
                sa += a * w64;
                sb += b * w64;
                sal += al * w64;
                sl2 += l * l * w64;
                sa2 += a * a * w64;
                sb2 += b * b * w64;
                sal2 += al * al * w64;
            }
            (w, sl, sa, sb, sal, sl2, sa2, sb2, sal2)
        };

        let mut best_var = f64::MAX;
        let mut best_split = 1usize;

        for axis in 0..4u8 {
            buf.sort_unstable_by(|&a, &b| {
                get_axis_4d(&histogram[a].0, axis)
                    .partial_cmp(&get_axis_4d(&histogram[b].0, axis))
                    .unwrap_or(core::cmp::Ordering::Equal)
            });

            let mut lw = 0.0f64;
            let mut ll = 0.0f64;
            let mut la = 0.0f64;
            let mut lb = 0.0f64;
            let mut lal = 0.0f64;
            let mut ll2 = 0.0f64;
            let mut la2 = 0.0f64;
            let mut lb2 = 0.0f64;
            let mut lal2 = 0.0f64;

            for pos in 0..m - 1 {
                let i = buf[pos];
                let (laba, w) = &histogram[i];
                let w64 = *w as f64;
                lw += w64;
                let (l, a, b, al) = (
                    laba.lab.l as f64,
                    laba.lab.a as f64,
                    laba.lab.b as f64,
                    laba.alpha as f64,
                );
                ll += l * w64;
                la += a * w64;
                lb += b * w64;
                lal += al * w64;
                ll2 += l * l * w64;
                la2 += a * a * w64;
                lb2 += b * b * w64;
                lal2 += al * al * w64;

                let rw = bw - lw;
                if lw < 1e-10 || rw < 1e-10 {
                    continue;
                }

                let lvar = variance_from_stats_4d(lw, ll, la, lb, lal, ll2, la2, lb2, lal2);
                let rvar = variance_from_stats_4d(
                    rw,
                    bl - ll,
                    ba - la,
                    bb - lb,
                    bal - lal,
                    bl2 - ll2,
                    ba2 - la2,
                    bb2 - lb2,
                    bal2 - lal2,
                );
                let total = lvar + rvar;

                if total < best_var {
                    best_var = total;
                    best_split = pos + 1;
                    best_sorted.clear();
                    best_sorted.extend_from_slice(&buf);
                }
            }
        }

        if best_var >= f64::MAX {
            break;
        }

        indices[start..end].copy_from_slice(&best_sorted);
        let mid = start + best_split;

        let lvar = {
            let (mut w, mut sl, mut sa, mut sb, mut sal, mut sl2, mut sa2, mut sb2, mut sal2) = (
                0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64,
            );
            for &i in &indices[start..mid] {
                let (laba, wt) = &histogram[i];
                let w64 = *wt as f64;
                w += w64;
                let (l, a, b, al) = (
                    laba.lab.l as f64,
                    laba.lab.a as f64,
                    laba.lab.b as f64,
                    laba.alpha as f64,
                );
                sl += l * w64;
                sa += a * w64;
                sb += b * w64;
                sal += al * w64;
                sl2 += l * l * w64;
                sa2 += a * a * w64;
                sb2 += b * b * w64;
                sal2 += al * al * w64;
            }
            variance_from_stats_4d(w, sl, sa, sb, sal, sl2, sa2, sb2, sal2)
        };
        let rvar = {
            let (mut w, mut sl, mut sa, mut sb, mut sal, mut sl2, mut sa2, mut sb2, mut sal2) = (
                0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64,
            );
            for &i in &indices[mid..end] {
                let (laba, wt) = &histogram[i];
                let w64 = *wt as f64;
                w += w64;
                let (l, a, b, al) = (
                    laba.lab.l as f64,
                    laba.lab.a as f64,
                    laba.lab.b as f64,
                    laba.alpha as f64,
                );
                sl += l * w64;
                sa += a * w64;
                sb += b * w64;
                sal += al * w64;
                sl2 += l * l * w64;
                sa2 += a * a * w64;
                sb2 += b * b * w64;
                sal2 += al * al * w64;
            }
            variance_from_stats_4d(w, sl, sa, sb, sal, sl2, sa2, sb2, sal2)
        };

        boxes.swap_remove(box_idx);
        boxes.push((start, mid, lvar));
        boxes.push((mid, end, rvar));
    }

    let mut palette: Vec<OKLabA> = boxes
        .iter()
        .map(|&(s, e, _)| {
            let (mut w, mut sl, mut sa, mut sb, mut sal) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for &i in &indices[s..e] {
                let (laba, wt) = &histogram[i];
                let w64 = *wt as f64;
                w += w64;
                sl += laba.lab.l as f64 * w64;
                sa += laba.lab.a as f64 * w64;
                sb += laba.lab.b as f64 * w64;
                sal += laba.alpha as f64 * w64;
            }
            if w < 1e-10 {
                OKLabA::new(0.0, 0.0, 0.0, 1.0)
            } else {
                OKLabA::new(
                    (sl / w) as f32,
                    (sa / w) as f32,
                    (sb / w) as f32,
                    (sal / w) as f32,
                )
            }
        })
        .collect();

    if refine {
        palette = kmeans_refine_alpha(palette, &histogram, stop).at()?;
    }

    Ok(palette)
}

/// Refine centroids against original pixel data.
///
/// Performs k-means refinement by scanning original pixels and recomputing
/// centroids from pixel-to-centroid assignments. This is more accurate than
/// refining against histogram entries alone, since it accounts for the actual
/// pixel distribution rather than pre-quantized histogram approximations.
///
/// When `pixels.len() > max_samples`, stride-subsamples internally with a
/// rotating offset per iteration to cover different pixels. Stops early if
/// <0.5% of sampled pixels changed assignment.
///
/// Uses three acceleration techniques:
/// 1. **Pre-computed grid**: 4096 sRGB→OKLab values computed once (not per iteration)
/// 2. **Incremental rebuild**: NN cache and neighbors updated seeded/selectively
/// 3. **Triangle-inequality skip**: pixels whose distance to their assigned centroid
///    is less than 1/4 of that centroid's distance to its nearest neighbor are
///    guaranteed to not change cluster and skip the search entirely.
#[cfg(test)]
pub fn refine_against_pixels(
    centroids: Vec<OKLab>,
    pixels: &[crate::packed::Rgb8],
    weights: &[f32],
    iterations: usize,
    max_samples: usize,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<OKLab>> {
    crate::error::check_stop(stop)?;
    let labs = crate::simd::batch_oklab_with_stop(pixels, stop).at()?;
    refine_against_pixels_from_labs(
        centroids,
        pixels,
        &labs,
        weights,
        iterations,
        max_samples,
        stop,
    )
    .at()
}

/// Fill pre-gathered SoA `NbrBlock`s and separate L1-friendly Voronoi radii
/// for all centroids from their neighbor lists.
fn fill_centroid_nbr_blocks(
    centroids: &[OKLab],
    neighbors: &[[u8; 16]],
    half_min_sep_sq: &mut Vec<f32>,
    blocks: &mut Vec<crate::palette::NbrBlock>,
) {
    let k = centroids.len();
    let count = k.saturating_sub(1).min(16);
    half_min_sep_sq.clear();
    half_min_sep_sq.reserve(k);
    blocks.clear();
    blocks.reserve(k);
    for i in 0..k {
        half_min_sep_sq.push(if count > 0 {
            centroids[i].distance_sq(centroids[neighbors[i][0] as usize]) * 0.25
        } else {
            f32::INFINITY
        });
        let quarter_sep_8 = if count > 8 {
            // `rebuild_neighbors_incremental` keeps slightly stale neighbor orders,
            // so take the exact minimum over `8..count` for a sound lower bound.
            let mut min_hi = f32::INFINITY;
            for &ni in &neighbors[i][8..count] {
                let d = centroids[i].distance_sq(centroids[ni as usize]);
                if d < min_hi {
                    min_hi = d;
                }
            }
            min_hi * 0.249
        } else {
            f32::INFINITY
        };
        let mut blk = crate::palette::NbrBlock {
            l0: [f32::INFINITY; 8],
            a0: [f32::INFINITY; 8],
            b0: [f32::INFINITY; 8],
            idx0: [0u8; 8],
            quarter_sep_8,
            quarter_sep_16: 0.0,
            count: count as u8,
            _pad0: [0u8; 15],
            l1: [f32::INFINITY; 8],
            a1: [f32::INFINITY; 8],
            b1: [f32::INFINITY; 8],
            idx1: [0u8; 8],
            _pad1: [0u8; 24],
        };
        for j in 0..count {
            let ni = neighbors[i][j];
            let e = centroids[ni as usize];
            if j < 8 {
                blk.idx0[j] = ni;
                blk.l0[j] = e.l;
                blk.a0[j] = e.a;
                blk.b0[j] = e.b;
            } else {
                let hi = j - 8;
                blk.idx1[hi] = ni;
                blk.l1[hi] = e.l;
                blk.a1[hi] = e.a;
                blk.b1[hi] = e.b;
            }
        }
        blocks.push(blk);
    }
}

#[allow(clippy::too_many_arguments)]
#[archmage::attune(_*_t)]
fn refine_rgb_assign_tier(
    token: Token,
    centroids: &[OKLab],
    half_min_sep_sq: &[f32],
    blocks: &[crate::palette::NbrBlock],
    grid_labs: &[OKLab],
    nn_cache: &mut [u8; 4096],
    rebuild_cache: bool,
    pixels: &[crate::packed::Rgb8],
    labs: &[OKLab],
    weights: &[f32],
    assignments: &mut [u8],
    iter: usize,
    offset: usize,
    stride: usize,
    accum: &mut [[f64; 4]],
    stop: &dyn enough::Stop,
) -> crate::Result<(usize, usize)> {
    if rebuild_cache {
        for (slot, lab) in nn_cache.iter_mut().zip(grid_labs.iter()) {
            let seed = *slot;
            *slot = crate::simd::nearest_seeded_raw_simd(
                token,
                centroids,
                half_min_sep_sq,
                blocks,
                *lab,
                seed,
            )
            .0;
        }
    }

    let n = pixels.len();
    let use_assignments = !assignments.is_empty();
    let mut changed_count: usize = 0;
    let mut sampled_count: usize = 0;
    let mut i = offset;

    if use_assignments && iter > 0 {
        while i < n {
            crate::error::check_stop(stop)?;
            let band_end = i
                .saturating_add(stride.saturating_mul(CANCEL_STRIDE))
                .min(n);
            while i < band_end {
                let pixel = &pixels[i];
                let weight = weights[i];
                let lab = labs[i];
                sampled_count += 1;

                let prev = assignments[i] as usize;
                let nearest = if lab.distance_sq(centroids[prev]) < half_min_sep_sq[prev] {
                    prev
                } else {
                    let idx = ((pixel.r as usize >> 4) << 8)
                        | ((pixel.g as usize >> 4) << 4)
                        | (pixel.b as usize >> 4);
                    let seed = nn_cache[idx];
                    let found = crate::simd::nearest_seeded_raw_simd(
                        token,
                        centroids,
                        half_min_sep_sq,
                        blocks,
                        lab,
                        seed,
                    )
                    .0 as usize;
                    if found != prev {
                        changed_count += 1;
                        assignments[i] = found as u8;
                    }
                    found
                };

                let w = weight as f64;
                let acc = &mut accum[nearest];
                acc[0] += lab.l as f64 * w;
                acc[1] += lab.a as f64 * w;
                acc[2] += lab.b as f64 * w;
                acc[3] += w;

                i += stride;
            }
        }
    } else if use_assignments {
        while i < n {
            crate::error::check_stop(stop)?;
            let band_end = i
                .saturating_add(stride.saturating_mul(CANCEL_STRIDE))
                .min(n);
            while i < band_end {
                let pixel = &pixels[i];
                let weight = weights[i];
                let lab = labs[i];
                sampled_count += 1;

                let idx = ((pixel.r as usize >> 4) << 8)
                    | ((pixel.g as usize >> 4) << 4)
                    | (pixel.b as usize >> 4);
                let seed = nn_cache[idx];
                let nearest = crate::simd::nearest_seeded_raw_simd(
                    token,
                    centroids,
                    half_min_sep_sq,
                    blocks,
                    lab,
                    seed,
                )
                .0 as usize;
                assignments[i] = nearest as u8;

                let w = weight as f64;
                let acc = &mut accum[nearest];
                acc[0] += lab.l as f64 * w;
                acc[1] += lab.a as f64 * w;
                acc[2] += lab.b as f64 * w;
                acc[3] += w;

                i += stride;
            }
        }
    } else {
        while i < n {
            crate::error::check_stop(stop)?;
            let band_end = i
                .saturating_add(stride.saturating_mul(CANCEL_STRIDE))
                .min(n);
            while i < band_end {
                let pixel = &pixels[i];
                let weight = weights[i];
                let lab = labs[i];
                sampled_count += 1;

                let idx = ((pixel.r as usize >> 4) << 8)
                    | ((pixel.g as usize >> 4) << 4)
                    | (pixel.b as usize >> 4);
                let seed = nn_cache[idx];
                let nearest = crate::simd::nearest_seeded_raw_simd(
                    token,
                    centroids,
                    half_min_sep_sq,
                    blocks,
                    lab,
                    seed,
                )
                .0 as usize;

                let w = weight as f64;
                let acc = &mut accum[nearest];
                acc[0] += lab.l as f64 * w;
                acc[1] += lab.a as f64 * w;
                acc[2] += lab.b as f64 * w;
                acc[3] += w;

                i += stride;
            }
        }
    }

    Ok((changed_count, sampled_count))
}

#[allow(clippy::too_many_arguments)]
#[archmage::attune(_*_t)]
fn refine_rgba_assign_tier(
    token: Token,
    centroids: &[OKLab],
    half_min_sep_sq: &[f32],
    blocks: &[crate::palette::NbrBlock],
    grid_labs: &[OKLab],
    nn_cache: &mut [u8; 4096],
    rebuild_cache: bool,
    pixels: &[crate::packed::Rgba8],
    labs: &[OKLab],
    weights: &[f32],
    assignments: &mut [u8],
    iter: usize,
    offset: usize,
    stride: usize,
    accum: &mut [[f64; 4]],
    stop: &dyn enough::Stop,
) -> crate::Result<(usize, usize)> {
    if rebuild_cache {
        for (slot, lab) in nn_cache.iter_mut().zip(grid_labs.iter()) {
            let seed = *slot;
            *slot = crate::simd::nearest_seeded_raw_simd(
                token,
                centroids,
                half_min_sep_sq,
                blocks,
                *lab,
                seed,
            )
            .0;
        }
    }

    let n = pixels.len();
    let use_assignments = !assignments.is_empty();
    let mut changed_count: usize = 0;
    let mut sampled_count: usize = 0;
    let mut i = offset;

    if use_assignments && iter > 0 {
        while i < n {
            crate::error::check_stop(stop)?;
            let band_end = i
                .saturating_add(stride.saturating_mul(CANCEL_STRIDE))
                .min(n);
            while i < band_end {
                let pixel = &pixels[i];
                if pixel.a == 0 {
                    i += stride;
                    continue;
                }
                let weight = weights[i];
                let lab = labs[i];
                sampled_count += 1;

                let prev = assignments[i] as usize;
                let nearest = if lab.distance_sq(centroids[prev]) < half_min_sep_sq[prev] {
                    prev
                } else {
                    let idx = ((pixel.r as usize >> 4) << 8)
                        | ((pixel.g as usize >> 4) << 4)
                        | (pixel.b as usize >> 4);
                    let seed = nn_cache[idx];
                    let found = crate::simd::nearest_seeded_raw_simd(
                        token,
                        centroids,
                        half_min_sep_sq,
                        blocks,
                        lab,
                        seed,
                    )
                    .0 as usize;
                    if found != prev {
                        changed_count += 1;
                        assignments[i] = found as u8;
                    }
                    found
                };

                let w = weight as f64;
                let acc = &mut accum[nearest];
                acc[0] += lab.l as f64 * w;
                acc[1] += lab.a as f64 * w;
                acc[2] += lab.b as f64 * w;
                acc[3] += w;

                i += stride;
            }
        }
    } else {
        while i < n {
            crate::error::check_stop(stop)?;
            let band_end = i
                .saturating_add(stride.saturating_mul(CANCEL_STRIDE))
                .min(n);
            while i < band_end {
                let pixel = &pixels[i];
                if pixel.a == 0 {
                    i += stride;
                    continue;
                }
                let weight = weights[i];
                let lab = labs[i];
                sampled_count += 1;

                let idx = ((pixel.r as usize >> 4) << 8)
                    | ((pixel.g as usize >> 4) << 4)
                    | (pixel.b as usize >> 4);
                let seed = nn_cache[idx];
                let nearest = crate::simd::nearest_seeded_raw_simd(
                    token,
                    centroids,
                    half_min_sep_sq,
                    blocks,
                    lab,
                    seed,
                )
                .0 as usize;
                if use_assignments {
                    assignments[i] = nearest as u8;
                }

                let w = weight as f64;
                let acc = &mut accum[nearest];
                acc[0] += lab.l as f64 * w;
                acc[1] += lab.a as f64 * w;
                acc[2] += lab.b as f64 * w;
                acc[3] += w;

                i += stride;
            }
        }
    }

    Ok((changed_count, sampled_count))
}

/// Pixel-level k-means refinement using pre-computed OKLab values.
///
/// Same as [`refine_against_pixels`] but skips the sRGB→OKLab batch conversion.
/// The `pixels` parameter is still needed for the sRGB NN cache lookup.
#[cfg(any(test, feature = "_dev"))]
pub fn refine_against_pixels_from_labs(
    centroids: Vec<OKLab>,
    pixels: &[crate::packed::Rgb8],
    labs: &[OKLab],
    weights: &[f32],
    iterations: usize,
    max_samples: usize,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<OKLab>> {
    refine_against_pixels_from_labs_in(
        centroids,
        pixels,
        labs,
        weights,
        iterations,
        max_samples,
        &crate::color_space::ColorTransform::srgb(),
        stop,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn refine_against_pixels_from_labs_in(
    mut centroids: Vec<OKLab>,
    pixels: &[crate::packed::Rgb8],
    labs: &[OKLab],
    weights: &[f32],
    iterations: usize,
    max_samples: usize,
    transform: &crate::color_space::ColorTransform,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<OKLab>> {
    let k = centroids.len();
    if k == 0 {
        return Ok(centroids);
    }

    let n = pixels.len();

    crate::error::check_stop(stop)?;

    // Pre-compute grid OKLab values once (4096 entries; static cached for sRGB under std)
    let grid_labs = crate::simd::nn_grid_labs_for(transform);

    // Persistent acceleration structures, reused across iterations
    let mut nn_cache = build_centroid_nn_cache(&centroids, &grid_labs);
    let mut neighbors = build_centroid_neighbors(&centroids);
    let mut half_min_sep_sq = Vec::with_capacity(k);
    let mut blocks = Vec::with_capacity(k);
    fill_centroid_nbr_blocks(&centroids, &neighbors, &mut half_min_sep_sq, &mut blocks);
    let mut old_centroids = centroids.clone();

    // Subsampling: if we have more pixels than max_samples, stride through them.
    // The stride offset rotates each iteration to cover different pixels.
    let needs_subsample = n > max_samples && max_samples > 0;
    let stride = if needs_subsample { n / max_samples } else { 1 };
    // Prime for rotating offset each iteration
    const OFFSET_PRIME: usize = 7;

    // Only track per-pixel assignments when stride == 1 (rotating subsampling
    // visits disjoint pixel sets each iteration so cached assignments are stale).
    let mut assignments = if stride == 1 {
        vec![0u8; n]
    } else {
        Vec::new()
    };

    let mut accum = vec![[0.0f64; 4]; k];

    for iter in 0..iterations {
        // Poll before each iteration and in batches during pixel assignment.
        crate::error::check_stop(stop)?;
        if iter > 0 {
            rebuild_neighbors_incremental(&centroids, &old_centroids, &mut neighbors);
            fill_centroid_nbr_blocks(&centroids, &neighbors, &mut half_min_sep_sq, &mut blocks);
        }

        accum.fill([0.0; 4]);

        let offset = if needs_subsample {
            (iter * OFFSET_PRIME) % stride
        } else {
            0
        };

        let (changed_count, sampled_count) = archmage::attuned!(
            refine_rgb_assign_tier(
                &centroids,
                &half_min_sep_sq,
                &blocks,
                &grid_labs,
                &mut nn_cache,
                iter > 0,
                pixels,
                labs,
                weights,
                &mut assignments,
                iter,
                offset,
                stride,
                &mut accum,
                stop
            ),
            [_v3, _neon, _wasm128, _scalar]
        )?;

        // Save centroids before update (for incremental neighbor rebuild next iter)
        old_centroids.copy_from_slice(&centroids);

        let mut max_movement = 0.0f32;
        for i in 0..k {
            let tw = accum[i][3];
            if tw > 1e-10 {
                let new_centroid = OKLab::new(
                    (accum[i][0] / tw) as f32,
                    (accum[i][1] / tw) as f32,
                    (accum[i][2] / tw) as f32,
                );
                max_movement = max_movement.max(centroids[i].distance_sq(new_centroid));
                centroids[i] = new_centroid;
            }
        }

        if max_movement < 1e-6 {
            break;
        }

        // Early convergence: if <0.5% of sampled pixels changed assignment, stop.
        if !assignments.is_empty()
            && iter > 0
            && sampled_count > 0
            && changed_count * 200 < sampled_count
        {
            break;
        }
    }

    Ok(centroids)
}

/// Refine centroids against original RGBA pixel data.
/// Transparent pixels (alpha == 0) are skipped.
/// When `pixels.len() > max_samples`, stride-subsamples internally.
#[cfg_attr(not(any(test, feature = "_dev")), allow(dead_code))]
pub fn refine_against_pixels_rgba(
    centroids: Vec<OKLab>,
    pixels: &[crate::packed::Rgba8],
    weights: &[f32],
    iterations: usize,
    max_samples: usize,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<OKLab>> {
    // Batch-convert RGB channels, then zero out transparent pixels.
    crate::error::check_stop(stop)?;
    let mut labs = crate::simd::batch_oklab_with_stop(pixels, stop).at()?;
    for (labs, pixels) in labs
        .chunks_mut(CANCEL_STRIDE)
        .zip(pixels.chunks(CANCEL_STRIDE))
    {
        crate::error::check_stop(stop)?;
        for (lab, pixel) in labs.iter_mut().zip(pixels) {
            if pixel.a == 0 {
                *lab = OKLab::new(0.0, 0.0, 0.0);
            }
        }
    }
    crate::error::check_stop(stop)?;
    refine_against_pixels_rgba_from_labs(
        centroids,
        pixels,
        &labs,
        weights,
        iterations,
        max_samples,
        stop,
    )
    .at()
}

/// Pixel-level k-means refinement for RGBA using pre-computed OKLab values.
///
/// Same as [`refine_against_pixels_rgba`] but skips the sRGB→OKLab batch conversion.
/// Transparent pixels in `labs` should already be zeroed by the caller.
#[allow(clippy::too_many_arguments)]
pub fn refine_against_pixels_rgba_from_labs(
    centroids: Vec<OKLab>,
    pixels: &[crate::packed::Rgba8],
    labs: &[OKLab],
    weights: &[f32],
    iterations: usize,
    max_samples: usize,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<OKLab>> {
    refine_against_pixels_rgba_from_labs_in(
        centroids,
        pixels,
        labs,
        weights,
        iterations,
        max_samples,
        &crate::color_space::ColorTransform::srgb(),
        stop,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn refine_against_pixels_rgba_from_labs_in(
    mut centroids: Vec<OKLab>,
    pixels: &[crate::packed::Rgba8],
    labs: &[OKLab],
    weights: &[f32],
    iterations: usize,
    max_samples: usize,
    transform: &crate::color_space::ColorTransform,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<OKLab>> {
    let k = centroids.len();
    if k == 0 {
        return Ok(centroids);
    }

    let n = pixels.len();

    crate::error::check_stop(stop)?;

    // Pre-compute grid OKLab values once (4096 entries; static cached for sRGB under std)
    let grid_labs = crate::simd::nn_grid_labs_for(transform);

    // Persistent acceleration structures, reused across iterations
    let mut nn_cache = build_centroid_nn_cache(&centroids, &grid_labs);
    let mut neighbors = build_centroid_neighbors(&centroids);
    let mut half_min_sep_sq = Vec::with_capacity(k);
    let mut blocks = Vec::with_capacity(k);
    fill_centroid_nbr_blocks(&centroids, &neighbors, &mut half_min_sep_sq, &mut blocks);
    let mut old_centroids = centroids.clone();

    let needs_subsample = n > max_samples && max_samples > 0;
    let stride = if needs_subsample { n / max_samples } else { 1 };
    const OFFSET_PRIME: usize = 7;

    let mut assignments = if stride == 1 {
        vec![0u8; n]
    } else {
        Vec::new()
    };

    let mut accum = vec![[0.0f64; 4]; k];

    for iter in 0..iterations {
        // Poll before each iteration and in batches during pixel assignment.
        crate::error::check_stop(stop)?;
        if iter > 0 {
            rebuild_neighbors_incremental(&centroids, &old_centroids, &mut neighbors);
            fill_centroid_nbr_blocks(&centroids, &neighbors, &mut half_min_sep_sq, &mut blocks);
        }

        accum.fill([0.0; 4]);

        let offset = if needs_subsample {
            (iter * OFFSET_PRIME) % stride
        } else {
            0
        };

        let (changed_count, sampled_count) = archmage::attuned!(
            refine_rgba_assign_tier(
                &centroids,
                &half_min_sep_sq,
                &blocks,
                &grid_labs,
                &mut nn_cache,
                iter > 0,
                pixels,
                labs,
                weights,
                &mut assignments,
                iter,
                offset,
                stride,
                &mut accum,
                stop
            ),
            [_v3, _neon, _wasm128, _scalar]
        )?;

        // Save centroids before update (for incremental neighbor rebuild next iter)
        old_centroids.copy_from_slice(&centroids);

        let mut max_movement = 0.0f32;
        for i in 0..k {
            let tw = accum[i][3];
            if tw > 1e-10 {
                let new_centroid = OKLab::new(
                    (accum[i][0] / tw) as f32,
                    (accum[i][1] / tw) as f32,
                    (accum[i][2] / tw) as f32,
                );
                max_movement = max_movement.max(centroids[i].distance_sq(new_centroid));
                centroids[i] = new_centroid;
            }
        }

        if max_movement < 1e-6 {
            break;
        }

        if !assignments.is_empty()
            && iter > 0
            && sampled_count > 0
            && changed_count * 200 < sampled_count
        {
            break;
        }
    }

    Ok(centroids)
}

// =====================================================================
// Online MacQueen k-means refinement (for quality-first mode)
// =====================================================================

const MACQUEEN_CANCEL_STRIDE: usize = 4096;
const MACQUEEN_SEED: u64 = 0x9e37_79b9_7f4a_7c15;

#[inline(always)]
fn macqueen_next_idx(state: &mut u64, n: usize) -> usize {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (((*state as u128) * (n as u128)) >> 64) as usize
}

/// Contiguous 8-wide AoSoA chunk of 3D OKLab centroids sorted by initial `L`.
#[derive(Debug, Clone, Copy)]
#[repr(C, align(32))]
struct Chunk3 {
    l: [f32; 8],
    a: [f32; 8],
    b: [f32; 8],
    orig_idx: [u8; 8],
}

#[allow(clippy::too_many_arguments)]
#[archmage::attune(_*_t, define(f32x8))]
fn macqueen_3d_tier(
    token: Token,
    chunks: &mut [Chunk3],
    chunk_min_l: &mut [f32; 32],
    chunk_max_l: &mut [f32; 32],
    l_to_chunk: &[u8; 256],
    counts: &mut [f32],
    labs: &[OKLab],
    weights: &[f32],
    rgba_alpha: Option<&[crate::packed::Rgba8]>,
    samples: usize,
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    let n = labs.len();
    let num_chunks = chunks.len();
    let bound_groups = num_chunks.div_ceil(8);
    let zero = f32x8::splat_t(token, 0.0);
    let mut state = MACQUEEN_SEED;
    let max_attempts = if rgba_alpha.is_some() {
        samples.saturating_mul(8)
    } else {
        samples
    };
    let mut processed = 0usize;
    let mut attempt = 0usize;

    macro_rules! eval_chunk {
        ($ci:expr, $ql:expr, $qa:expr, $qb:expr, $best_d:expr, $best_chunk:expr, $best_lane:expr, $best_orig:expr) => {{
            let c = &chunks[$ci];
            let dl = $ql - f32x8::load_t(token, &c.l);
            let da = $qa - f32x8::load_t(token, &c.a);
            let db = $qb - f32x8::load_t(token, &c.b);
            let dist = dl * dl + da * da + db * db;
            let m = dist.reduce_min();
            if m <= $best_d {
                let mut mask = dist
                    .simd_eq(f32x8::splat_t(token, m))
                    .bitcast_to_i32()
                    .bitmask();
                if m < $best_d {
                    $best_d = m;
                    let mut winner_lane = mask.trailing_zeros() as usize;
                    let mut winner_orig = c.orig_idx[winner_lane];
                    mask &= mask - 1;
                    while mask != 0 {
                        let lane = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        let oi = c.orig_idx[lane];
                        if oi < winner_orig {
                            winner_orig = oi;
                            winner_lane = lane;
                        }
                    }
                    $best_chunk = $ci;
                    $best_lane = winner_lane;
                    $best_orig = winner_orig;
                } else {
                    while mask != 0 {
                        let lane = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        let oi = c.orig_idx[lane];
                        if oi < $best_orig {
                            $best_chunk = $ci;
                            $best_lane = lane;
                            $best_orig = oi;
                        }
                    }
                }
            }
        }};
    }

    while processed < samples && attempt < max_attempts {
        crate::error::check_stop(stop)?;
        let band_end = attempt
            .saturating_add(MACQUEEN_CANCEL_STRIDE)
            .min(max_attempts);
        while processed < samples && attempt < band_end {
            attempt += 1;
            let idx = macqueen_next_idx(&mut state, n);
            if let Some(px) = rgba_alpha
                && px[idx].a == 0
            {
                continue;
            }
            processed += 1;

            let lab = labs[idx];
            let w = weights[idx];
            let ql = f32x8::splat_t(token, lab.l);
            let qa = f32x8::splat_t(token, lab.a);
            let qb = f32x8::splat_t(token, lab.b);

            let l_bin = ((lab.l.clamp(0.0, 1.0) * 255.0) + 0.5) as usize;
            let c0 = l_to_chunk[l_bin.min(255)] as usize;

            let mut best_d = f32::INFINITY;
            let mut best_chunk = c0;
            let mut best_lane = 0usize;
            let mut best_orig = u8::MAX;

            eval_chunk!(c0, ql, qa, qb, best_d, best_chunk, best_lane, best_orig);

            // SIMD chunk-bound filter over contiguous [f32; 32] min_l/max_l:
            // skips ~85-90% of chunks where (L-gap)^2 > best_d while staying
            // 100% immune to monotone centroid drift and bit-exact on ties.
            let mut active: u32 = 0;
            let bd_v = f32x8::splat_t(token, best_d);
            for g in 0..bound_groups {
                let off = g * 8;
                let mn = f32x8::load_t(
                    token,
                    <&[f32; 8]>::try_from(&chunk_min_l[off..off + 8]).unwrap(),
                );
                let mx = f32x8::load_t(
                    token,
                    <&[f32; 8]>::try_from(&chunk_max_l[off..off + 8]).unwrap(),
                );
                let gap = (mn - ql).max(ql - mx).max(zero);
                let m = (gap * gap).simd_le(bd_v).bitcast_to_i32().bitmask();
                active |= m << off;
            }
            active &= !(1u32 << c0);

            while active != 0 {
                let ci = active.trailing_zeros() as usize;
                active &= active - 1;
                // Re-check scalar bound in case best_d shrank further during this scan.
                let mn = chunk_min_l[ci];
                let mx = chunk_max_l[ci];
                let gap = if lab.l < mn {
                    mn - lab.l
                } else if lab.l > mx {
                    lab.l - mx
                } else {
                    0.0
                };
                if gap * gap > best_d {
                    continue;
                }
                eval_chunk!(ci, ql, qa, qb, best_d, best_chunk, best_lane, best_orig);
            }

            let orig = best_orig as usize;
            let cnt = counts[orig] + w;
            counts[orig] = cnt;
            let rate = if cnt > 0.0 {
                (w / cnt.sqrt()).min(1.0)
            } else {
                0.0
            };
            let new_l =
                chunks[best_chunk].l[best_lane] + rate * (lab.l - chunks[best_chunk].l[best_lane]);
            chunks[best_chunk].l[best_lane] = new_l;
            chunks[best_chunk].a[best_lane] += rate * (lab.a - chunks[best_chunk].a[best_lane]);
            chunks[best_chunk].b[best_lane] += rate * (lab.b - chunks[best_chunk].b[best_lane]);
            // Monotone widening preserves exact lower-bound soundness in O(1).
            if new_l < chunk_min_l[best_chunk] {
                chunk_min_l[best_chunk] = new_l;
            }
            if new_l > chunk_max_l[best_chunk] {
                chunk_max_l[best_chunk] = new_l;
            }
        }
    }

    Ok(())
}

/// Online MacQueen k-means refinement for RGB pixels in OKLab space.
///
/// Uses a single stochastic pass with decaying per-centroid learning rate
/// `w / sqrt(count)` and exact L-slab-pruned AoSoA SIMD nearest-centroid
/// assignment, escaping batch-Lloyd local minima while staying deterministic
/// and bit-identical across SIMD tiers.
pub(crate) fn refine_macqueen_from_labs(
    centroids: Vec<OKLab>,
    labs: &[OKLab],
    weights: &[f32],
    max_samples: usize,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<OKLab>> {
    refine_macqueen_3d(centroids, labs, weights, None, max_samples, stop)
}

/// Online MacQueen k-means refinement for RGBA pixels (binary alpha; skips `a == 0`).
pub(crate) fn refine_macqueen_rgba_from_labs(
    centroids: Vec<OKLab>,
    pixels: &[crate::packed::Rgba8],
    labs: &[OKLab],
    weights: &[f32],
    max_samples: usize,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<OKLab>> {
    refine_macqueen_3d(centroids, labs, weights, Some(pixels), max_samples, stop)
}

fn refine_macqueen_3d(
    centroids: Vec<OKLab>,
    labs: &[OKLab],
    weights: &[f32],
    rgba_alpha: Option<&[crate::packed::Rgba8]>,
    max_samples: usize,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<OKLab>> {
    let k = centroids.len();
    if k == 0 || labs.is_empty() {
        return Ok(centroids);
    }
    debug_assert!(k <= 256);
    crate::error::check_stop(stop)?;

    // Sort centroids by initial L so each 8-wide chunk covers a tight L slab.
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_unstable_by(|&a, &b| {
        centroids[a]
            .l
            .total_cmp(&centroids[b].l)
            .then_with(|| a.cmp(&b))
    });

    let num_chunks = k.div_ceil(8);
    let mut chunks = vec![
        Chunk3 {
            l: [f32::INFINITY; 8],
            a: [f32::INFINITY; 8],
            b: [f32::INFINITY; 8],
            orig_idx: [u8::MAX; 8],
        };
        num_chunks
    ];
    let mut chunk_min_l = [f32::INFINITY; 32];
    let mut chunk_max_l = [f32::NEG_INFINITY; 32];
    for (pos, &orig) in order.iter().enumerate() {
        let ci = pos >> 3;
        let lane = pos & 7;
        let c = centroids[orig];
        chunks[ci].l[lane] = c.l;
        chunks[ci].a[lane] = c.a;
        chunks[ci].b[lane] = c.b;
        chunks[ci].orig_idx[lane] = orig as u8;
        if c.l < chunk_min_l[ci] {
            chunk_min_l[ci] = c.l;
        }
        if c.l > chunk_max_l[ci] {
            chunk_max_l[ci] = c.l;
        }
    }

    let mut l_to_chunk = [0u8; 256];
    for (bin, slot) in l_to_chunk.iter_mut().enumerate() {
        let target = bin as f32 / 255.0;
        let mut best_c = 0usize;
        let mut best_gap = f32::INFINITY;
        let mut best_mid_diff = f32::INFINITY;
        for ci in 0..num_chunks {
            let mn = chunk_min_l[ci];
            let mx = chunk_max_l[ci];
            let gap = if target < mn {
                mn - target
            } else if target > mx {
                target - mx
            } else {
                0.0
            };
            let mid_diff = (0.5 * (mn + mx) - target).abs();
            if gap < best_gap || (gap == best_gap && mid_diff < best_mid_diff) {
                best_gap = gap;
                best_mid_diff = mid_diff;
                best_c = ci;
            }
        }
        *slot = best_c as u8;
    }

    let mut counts = vec![0.0f32; k];
    let samples = if max_samples == 0 {
        labs.len()
    } else {
        labs.len().min(max_samples)
    };

    archmage::attuned!(
        macqueen_3d_tier(
            &mut chunks,
            &mut chunk_min_l,
            &mut chunk_max_l,
            &l_to_chunk,
            &mut counts,
            labs,
            weights,
            rgba_alpha,
            samples,
            stop
        ),
        [_v3, _neon, _wasm128, _scalar]
    )?;

    let mut out = vec![OKLab::new(0.0, 0.0, 0.0); k];
    for c in &chunks {
        for lane in 0..8 {
            let orig = c.orig_idx[lane] as usize;
            if orig < k {
                out[orig] = OKLab::new(c.l[lane], c.a[lane], c.b[lane]);
            }
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
#[archmage::attune(_*_t, define(f32x8))]
fn macqueen_4d_tier(
    token: Token,
    chunks: &mut [crate::simd::AlphaChunk],
    counts: &mut [f32],
    pixels: &[crate::packed::Rgba8],
    labs: &[OKLab],
    weights: &[f32],
    samples: usize,
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    let n = pixels.len();
    let half = f32x8::splat_t(token, 0.5);
    let init0 = f32x8::from_array_t(token, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    let init1 = f32x8::from_array_t(token, [8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0]);
    let sixteen = f32x8::splat_t(token, 16.0);
    let mut state = MACQUEEN_SEED;
    let max_attempts = samples.saturating_mul(8);
    let mut processed = 0usize;
    let mut attempt = 0usize;

    while processed < samples && attempt < max_attempts {
        crate::error::check_stop(stop)?;
        let band_end = attempt
            .saturating_add(MACQUEEN_CANCEL_STRIDE)
            .min(max_attempts);
        while processed < samples && attempt < band_end {
            attempt += 1;
            let idx = macqueen_next_idx(&mut state, n);
            let px = pixels[idx];
            if px.a == 0 {
                continue;
            }
            processed += 1;

            let lab = labs[idx];
            let alpha = px.a as f32 * (1.0 / 255.0);
            let w = weights[idx];
            let ql = f32x8::splat_t(token, lab.l);
            let qa = f32x8::splat_t(token, lab.a);
            let qb = f32x8::splat_t(token, lab.b);
            let qal = f32x8::splat_t(token, alpha);

            let mut best_d0 = f32x8::splat_t(token, f32::INFINITY);
            let mut best_i0 = f32x8::splat_t(token, f32::INFINITY);
            let mut best_d1 = f32x8::splat_t(token, f32::INFINITY);
            let mut best_i1 = f32x8::splat_t(token, f32::INFINITY);
            let mut cur_i0 = init0;
            let mut cur_i1 = init1;

            let (pairs, rem) = chunks.as_chunks::<2>();
            for [c0, c1] in pairs {
                let dl0 = ql - f32x8::load_t(token, &c0.l);
                let da0 = qa - f32x8::load_t(token, &c0.a);
                let db0 = qb - f32x8::load_t(token, &c0.b);
                let cal0 = f32x8::load_t(token, &c0.alpha);
                let dal0 = qal - cal0;
                let avg0 = (qal + cal0) * half;
                let dist0 = (dl0 * dl0 + da0 * da0 + db0 * db0) * avg0 + dal0 * dal0;
                let imp0 = dist0.simd_lt(best_d0);
                best_i0 = f32x8::blend(imp0, cur_i0, best_i0);
                best_d0 = f32x8::blend(imp0, dist0, best_d0);

                let dl1 = ql - f32x8::load_t(token, &c1.l);
                let da1 = qa - f32x8::load_t(token, &c1.a);
                let db1 = qb - f32x8::load_t(token, &c1.b);
                let cal1 = f32x8::load_t(token, &c1.alpha);
                let dal1 = qal - cal1;
                let avg1 = (qal + cal1) * half;
                let dist1 = (dl1 * dl1 + da1 * da1 + db1 * db1) * avg1 + dal1 * dal1;
                let imp1 = dist1.simd_lt(best_d1);
                best_i1 = f32x8::blend(imp1, cur_i1, best_i1);
                best_d1 = f32x8::blend(imp1, dist1, best_d1);

                cur_i0 += sixteen;
                cur_i1 += sixteen;
            }
            if let Some(c0) = rem.first() {
                let dl0 = ql - f32x8::load_t(token, &c0.l);
                let da0 = qa - f32x8::load_t(token, &c0.a);
                let db0 = qb - f32x8::load_t(token, &c0.b);
                let cal0 = f32x8::load_t(token, &c0.alpha);
                let dal0 = qal - cal0;
                let avg0 = (qal + cal0) * half;
                let dist0 = (dl0 * dl0 + da0 * da0 + db0 * db0) * avg0 + dal0 * dal0;
                let imp0 = dist0.simd_lt(best_d0);
                best_i0 = f32x8::blend(imp0, cur_i0, best_i0);
                best_d0 = f32x8::blend(imp0, dist0, best_d0);
            }

            let take1 =
                best_d1.simd_lt(best_d0) | (best_d1.simd_eq(best_d0) & best_i1.simd_lt(best_i0));
            let best_d = f32x8::blend(take1, best_d1, best_d0);
            let best_i = f32x8::blend(take1, best_i1, best_i0);

            let min_d = best_d.reduce_min();
            let ds = best_d.to_array();
            let is = best_i.to_array();
            let mut best_idx = 0usize;
            let mut best_packed = f32::INFINITY;
            for (&d, &i) in ds.iter().zip(is.iter()) {
                if d == min_d && i < best_packed {
                    best_packed = i;
                    best_idx = i as usize;
                }
            }

            let chunk = best_idx >> 3;
            let lane = best_idx & 7;
            let cnt = counts[best_idx] + w;
            counts[best_idx] = cnt;
            let rate = if cnt > 0.0 {
                (w / cnt.sqrt()).min(1.0)
            } else {
                0.0
            };
            chunks[chunk].l[lane] += rate * (lab.l - chunks[chunk].l[lane]);
            chunks[chunk].a[lane] += rate * (lab.a - chunks[chunk].a[lane]);
            chunks[chunk].b[lane] += rate * (lab.b - chunks[chunk].b[lane]);
            chunks[chunk].alpha[lane] = (chunks[chunk].alpha[lane]
                + rate * (alpha - chunks[chunk].alpha[lane]))
                .clamp(0.0, 1.0);
        }
    }

    Ok(())
}

/// Online MacQueen k-means refinement for full-alpha RGBA pixels in 4D OKLabA space.
pub(crate) fn refine_macqueen_alpha_from_labs(
    centroids: Vec<OKLabA>,
    pixels: &[crate::packed::Rgba8],
    labs: &[OKLab],
    weights: &[f32],
    max_samples: usize,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<OKLabA>> {
    let k = centroids.len();
    if k == 0 || pixels.is_empty() {
        return Ok(centroids);
    }
    crate::error::check_stop(stop)?;

    let num_chunks = k.div_ceil(8);
    let mut chunks = vec![
        crate::simd::AlphaChunk {
            l: [f32::INFINITY; 8],
            a: [0.0; 8],
            b: [0.0; 8],
            alpha: [1.0; 8],
        };
        num_chunks
    ];
    for (i, c) in centroids.iter().enumerate() {
        chunks[i >> 3].l[i & 7] = c.lab.l;
        chunks[i >> 3].a[i & 7] = c.lab.a;
        chunks[i >> 3].b[i & 7] = c.lab.b;
        chunks[i >> 3].alpha[i & 7] = c.alpha;
    }
    let mut counts = vec![0.0f32; num_chunks * 8];
    let samples = if max_samples == 0 {
        pixels.len()
    } else {
        pixels.len().min(max_samples)
    };

    archmage::attuned!(
        macqueen_4d_tier(
            &mut chunks,
            &mut counts,
            pixels,
            labs,
            weights,
            samples,
            stop
        ),
        [_v3, _neon, _wasm128, _scalar]
    )?;

    Ok((0..k)
        .map(|i| {
            let c = &chunks[i >> 3];
            let lane = i & 7;
            OKLabA::new(c.l[lane], c.a[lane], c.b[lane], c.alpha[lane])
        })
        .collect())
}

/// Find the index of the nearest centroid to a given color.
#[inline]
fn find_nearest(centroids: &[OKLab], color: OKLab) -> usize {
    let mut best_idx = 0;
    let mut best_dist = f32::MAX;
    for (i, c) in centroids.iter().enumerate() {
        let d = color.distance_sq(*c);
        if d < best_dist {
            best_dist = d;
            best_idx = i;
        }
    }
    best_idx
}

// =====================================================================
// Seeded nearest-neighbor acceleration for k-means
// =====================================================================

/// Pre-compute OKLab values for the 4-bit sRGB grid (16×16×16 = 4096 entries).
/// Called once before the k-means loop to avoid recomputing cube roots every iteration.
/// Build a 4-bit sRGB→centroid cache (16×16×16 = 4KB) using SIMD brute-force.
/// Used for the first k-means iteration (no previous cache to seed from).
fn build_centroid_nn_cache(
    centroids: &[OKLab],
    grid_labs: &[OKLab],
) -> alloc::boxed::Box<[u8; 4096]> {
    let simd_layout = crate::simd::PaletteSimd::from_oklab_slice(centroids, 0);
    let mut cache = alloc::boxed::Box::new([0u8; 4096]);
    simd_layout.nearest_batch(grid_labs, &mut cache[..]);
    cache
}

/// Compute 16 nearest neighbors for each centroid (brute-force, first iteration).
fn build_centroid_neighbors(centroids: &[OKLab]) -> Vec<[u8; 16]> {
    let n = centroids.len();
    let mut neighbors = vec![[0u8; 16]; n];

    for (i, nbr) in neighbors.iter_mut().enumerate().take(n) {
        rebuild_neighbors_for(i, centroids, nbr);
    }

    neighbors
}

/// Rebuild neighbor list for a single centroid using a stack buffer and
/// partial selection (`O(n)` instead of `O(n log n)` heap sort).
fn rebuild_neighbors_for(i: usize, centroids: &[OKLab], out: &mut [u8; 16]) {
    const K: usize = 16;

    let mut dists = [(0u8, 0.0f32); 256];
    let mut len = 0usize;
    let ci = centroids[i];
    for (j, &cj) in centroids.iter().enumerate() {
        if j != i {
            dists[len] = (j as u8, ci.distance_sq(cj));
            len += 1;
        }
    }
    let slice = &mut dists[..len];
    let count = len.min(K);
    if len > count {
        slice.select_nth_unstable_by(count, |a, b| {
            a.1.partial_cmp(&b.1).unwrap_or(core::cmp::Ordering::Equal)
        });
    }
    slice[..count]
        .sort_unstable_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(core::cmp::Ordering::Equal));
    for k in 0..count {
        out[k] = slice[k].0;
    }
}

/// Incrementally rebuild neighbor lists only for centroids that moved or whose
/// neighbors moved. Returns the updated neighbors in-place.
fn rebuild_neighbors_incremental(
    centroids: &[OKLab],
    old_centroids: &[OKLab],
    neighbors: &mut [[u8; 16]],
) {
    let k = centroids.len();
    let neighbor_count = (k - 1).min(16);

    // Which centroids moved more than a small threshold?
    let moved: Vec<bool> = (0..k)
        .map(|i| old_centroids[i].distance_sq(centroids[i]) > 1e-5)
        .collect();

    for i in 0..k {
        // Rebuild if this centroid moved, or any of its current neighbors moved
        let needs_rebuild = moved[i]
            || neighbors[i][..neighbor_count]
                .iter()
                .any(|&n| moved[n as usize]);

        if needs_rebuild {
            rebuild_neighbors_for(i, centroids, &mut neighbors[i]);
        }
    }
}

// =====================================================================
// Old median_cut_alpha removed — replaced by wu_quantize_alpha above.

#[allow(clippy::too_many_arguments)]
#[archmage::attune(_*_t)]
fn kmeans_refine_alpha_iter_tier(
    token: Token,
    pal_alpha: &crate::simd::PaletteSimdAlpha,
    entries: &[(OKLabA, f32)],
    sums_l: &mut [f32],
    sums_a: &mut [f32],
    sums_b: &mut [f32],
    sums_al: &mut [f32],
    weights: &mut [f32],
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    for chunk in entries.chunks(CANCEL_STRIDE) {
        crate::error::check_stop(stop)?;
        for &(laba, w) in chunk {
            let nearest =
                crate::simd::nearest_alpha_simd(token, pal_alpha, laba.lab, laba.alpha) as usize;
            sums_l[nearest] += laba.lab.l * w;
            sums_a[nearest] += laba.lab.a * w;
            sums_b[nearest] += laba.lab.b * w;
            sums_al[nearest] += laba.alpha * w;
            weights[nearest] += w;
        }
    }
    Ok(())
}

/// K-means refinement in 4D OKLabA space.
fn kmeans_refine_alpha(
    mut centroids: Vec<OKLabA>,
    entries: &[(OKLabA, f32)],
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<OKLabA>> {
    const MAX_ITERS: usize = 32;
    const CONVERGENCE_THRESHOLD: f32 = 1e-6;

    let k = centroids.len();
    let mut sums_l = vec![0.0f32; k];
    let mut sums_a = vec![0.0f32; k];
    let mut sums_b = vec![0.0f32; k];
    let mut sums_al = vec![0.0f32; k];
    let mut weights = vec![0.0f32; k];

    for _ in 0..MAX_ITERS {
        crate::error::check_stop(stop)?;
        sums_l.fill(0.0);
        sums_a.fill(0.0);
        sums_b.fill(0.0);
        sums_al.fill(0.0);
        weights.fill(0.0);

        let pal_alpha = crate::simd::PaletteSimdAlpha::from_oklaba_slice(&centroids);
        archmage::attuned!(
            kmeans_refine_alpha_iter_tier(
                &pal_alpha,
                entries,
                &mut sums_l,
                &mut sums_a,
                &mut sums_b,
                &mut sums_al,
                &mut weights,
                stop
            ),
            [_v3, _neon, _wasm128, _scalar]
        )?;

        let mut max_movement = 0.0f32;
        for i in 0..k {
            if weights[i] > 1e-10 {
                let new_centroid = OKLabA::new(
                    sums_l[i] / weights[i],
                    sums_a[i] / weights[i],
                    sums_b[i] / weights[i],
                    sums_al[i] / weights[i],
                );
                max_movement = max_movement.max(centroids[i].distance_sq(new_centroid));
                centroids[i] = new_centroid;
            }
        }

        if max_movement < CONVERGENCE_THRESHOLD {
            break;
        }
    }

    Ok(centroids)
}

#[allow(clippy::too_many_arguments)]
#[archmage::attune(_*_t)]
fn refine_alpha_assign_tier(
    token: Token,
    centroids: &[OKLabA],
    opaque_voronoi_sq: &[f32],
    pal_alpha: &crate::simd::PaletteSimdAlpha,
    pixels: &[crate::packed::Rgba8],
    labs: &[OKLab],
    weights: &[f32],
    assignments: &mut [u8],
    iter: usize,
    offset: usize,
    stride: usize,
    accum: &mut [[f64; 5]],
    stop: &dyn enough::Stop,
) -> crate::Result<(usize, usize)> {
    let n = pixels.len();
    let mut changed_count: usize = 0;
    let mut sampled_count: usize = 0;
    let mut i = offset;

    if iter > 0 {
        while i < n {
            crate::error::check_stop(stop)?;
            let band_end = i
                .saturating_add(stride.saturating_mul(CANCEL_STRIDE))
                .min(n);
            while i < band_end {
                let px = pixels[i];
                if px.a == 0 {
                    i += stride;
                    continue;
                }
                let lab = labs[i];
                let alpha = px.a as f32 / 255.0;
                let weight = weights[i];
                sampled_count += 1;

                let prev = assignments[i] as usize;
                let seed = if stride > 1 && iter < stride {
                    assignments[i.saturating_sub(1)] as usize
                } else {
                    prev
                };
                let d_seed = lab.with_alpha(alpha).distance_sq(centroids[seed]);
                let nearest = if px.a == 255 && d_seed < opaque_voronoi_sq[seed] {
                    if seed != prev {
                        changed_count += 1;
                        assignments[i] = seed as u8;
                    }
                    seed
                } else {
                    let found = crate::simd::nearest_alpha_seeded_simd(
                        token, pal_alpha, lab, alpha, d_seed, seed as u8,
                    ) as usize;
                    if found != prev {
                        changed_count += 1;
                        assignments[i] = found as u8;
                    }
                    found
                };

                let w = weight as f64;
                let acc = &mut accum[nearest];
                acc[0] += lab.l as f64 * w;
                acc[1] += lab.a as f64 * w;
                acc[2] += lab.b as f64 * w;
                acc[3] += alpha as f64 * w;
                acc[4] += w;

                i += stride;
            }
        }
    } else {
        while i < n {
            crate::error::check_stop(stop)?;
            let band_end = i
                .saturating_add(stride.saturating_mul(CANCEL_STRIDE))
                .min(n);
            while i < band_end {
                let px = pixels[i];
                if px.a == 0 {
                    i += stride;
                    continue;
                }
                let lab = labs[i];
                let alpha = px.a as f32 / 255.0;
                let weight = weights[i];
                sampled_count += 1;

                let nearest =
                    crate::simd::nearest_alpha_simd(token, pal_alpha, lab, alpha) as usize;
                assignments[i] = nearest as u8;

                let w = weight as f64;
                let acc = &mut accum[nearest];
                acc[0] += lab.l as f64 * w;
                acc[1] += lab.a as f64 * w;
                acc[2] += lab.b as f64 * w;
                acc[3] += alpha as f64 * w;
                acc[4] += w;

                i += stride;
            }
        }
    }
    Ok((changed_count, sampled_count))
}

/// Refine alpha-aware centroids against original RGBA pixel data using
/// pre-computed OKLab values, opaque Voronoi skipping, and seeded slab-pruned
/// 4D SIMD search.
pub(crate) fn refine_against_pixels_alpha_from_labs(
    mut centroids: Vec<OKLabA>,
    pixels: &[crate::packed::Rgba8],
    labs: &[OKLab],
    weights: &[f32],
    iterations: usize,
    max_samples: usize,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<OKLabA>> {
    let k = centroids.len();
    if k == 0 {
        return Ok(centroids);
    }

    let n = pixels.len();
    let needs_subsample = n > max_samples && max_samples > 0;
    let stride = if needs_subsample { n / max_samples } else { 1 };
    const OFFSET_PRIME: usize = 7;

    let mut assignments = vec![0u8; n];
    let mut accum = vec![[0.0f64; 5]; k];
    let mut opaque_voronoi_sq = vec![0.0f32; k];

    for iter in 0..iterations {
        crate::error::check_stop(stop)?;
        accum.fill([0.0; 5]);

        // For opaque centroids (alpha == 1.0), precompute an exact safe Voronoi
        // skip threshold: min(0.249 * min_dist_sq_to_other_opaque, 0.999 * (1 - max_semi_alpha)^2).
        // Non-opaque centroids get 0.0 so they always enter seeded slab search.
        if iter > 0 {
            let mut max_semi_alpha = 0.0f32;
            for c in &centroids {
                if c.alpha < 1.0 && c.alpha > max_semi_alpha {
                    max_semi_alpha = c.alpha;
                }
            }
            let min_semi_gap_sq = if max_semi_alpha > 0.0 {
                let g = 1.0 - max_semi_alpha;
                g * g * 0.999
            } else {
                f32::INFINITY
            };
            for i in 0..k {
                if centroids[i].alpha >= 1.0 {
                    let ci = centroids[i].lab;
                    let mut min_d = f32::INFINITY;
                    for (j, cj) in centroids.iter().enumerate() {
                        if j != i && cj.alpha >= 1.0 {
                            let d = ci.distance_sq(cj.lab);
                            if d < min_d {
                                min_d = d;
                            }
                        }
                    }
                    opaque_voronoi_sq[i] = (min_d * 0.249).min(min_semi_gap_sq);
                } else {
                    opaque_voronoi_sq[i] = 0.0;
                }
            }
        }

        let pal_alpha = crate::simd::PaletteSimdAlpha::from_oklaba_slice(&centroids);
        let offset = if needs_subsample {
            (iter * OFFSET_PRIME) % stride
        } else {
            0
        };

        let (changed_count, sampled_count) = archmage::attuned!(
            refine_alpha_assign_tier(
                &centroids,
                &opaque_voronoi_sq,
                &pal_alpha,
                pixels,
                labs,
                weights,
                &mut assignments,
                iter,
                offset,
                stride,
                &mut accum,
                stop
            ),
            [_v3, _neon, _wasm128, _scalar]
        )?;

        let mut max_movement = 0.0f32;
        for i in 0..k {
            let tw = accum[i][4];
            if tw > 1e-10 {
                let new_centroid = OKLabA::new(
                    (accum[i][0] / tw) as f32,
                    (accum[i][1] / tw) as f32,
                    (accum[i][2] / tw) as f32,
                    (accum[i][3] / tw) as f32,
                );
                max_movement = max_movement.max(centroids[i].distance_sq(new_centroid));
                centroids[i] = new_centroid;
            }
        }

        if max_movement < 1e-6 {
            break;
        }

        if !assignments.is_empty()
            && iter > 0
            && sampled_count > 0
            && changed_count * 200 < sampled_count
        {
            break;
        }
    }

    Ok(centroids)
}

/// Refine alpha-aware centroids against original RGBA pixel data.
/// When `pixels.len() > max_samples`, stride-subsamples internally.
#[cfg_attr(not(any(test, feature = "_dev")), allow(dead_code))]
pub fn refine_against_pixels_alpha(
    centroids: Vec<OKLabA>,
    pixels: &[crate::packed::Rgba8],
    weights: &[f32],
    iterations: usize,
    max_samples: usize,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<OKLabA>> {
    if centroids.is_empty() {
        return Ok(centroids);
    }
    crate::error::check_stop(stop)?;
    let labs = crate::simd::batch_oklab_with_stop(pixels, stop).at()?;
    refine_against_pixels_alpha_from_labs(
        centroids,
        pixels,
        &labs,
        weights,
        iterations,
        max_samples,
        stop,
    )
    .at()
}

#[cfg(test)]
mod cancellation_tests {
    use super::*;

    /// A [`enough::Stop`] that is already cancelled.
    struct AlwaysStop;

    impl enough::Stop for AlwaysStop {
        fn check(&self) -> Result<(), enough::StopReason> {
            Err(enough::StopReason::Cancelled)
        }
    }

    /// Two well-separated color clusters, fully opaque.
    fn two_cluster_rgba() -> Vec<crate::packed::Rgba8> {
        let mut px = Vec::with_capacity(256);
        for i in 0..128 {
            px.push(crate::packed::Rgba8::new(200 + (i % 16) as u8, 20, 20, 255));
            px.push(crate::packed::Rgba8::new(20, 20, 200 + (i % 16) as u8, 255));
        }
        px
    }

    /// Centroids deliberately parked away from either cluster, so one k-means
    /// iteration is guaranteed to move them.
    fn offset_centroids() -> Vec<OKLab> {
        vec![OKLab::new(0.5, 0.0, 0.0), OKLab::new(0.55, 0.01, 0.01)]
    }

    /// A [`enough::Stop`] that never stops but records how often it was polled.
    struct CountingStop(core::sync::atomic::AtomicUsize);

    impl CountingStop {
        fn new() -> Self {
            Self(core::sync::atomic::AtomicUsize::new(0))
        }
        fn polls(&self) -> usize {
            self.0.load(core::sync::atomic::Ordering::Relaxed)
        }
    }

    impl enough::Stop for CountingStop {
        fn check(&self) -> Result<(), enough::StopReason> {
            self.0.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            Ok(())
        }
    }

    /// 64 distinct histogram entries spread across OKLab.
    fn spread_histogram() -> Vec<(OKLab, f32)> {
        (0..64)
            .map(|i| {
                let t = i as f32 / 64.0;
                (OKLab::new(t, t * 0.4 - 0.2, 0.2 - t * 0.4), 1.0 + t)
            })
            .collect()
    }

    fn spread_histogram_alpha() -> Vec<(OKLabA, f32)> {
        (0..64)
            .map(|i| {
                let t = i as f32 / 64.0;
                (
                    OKLabA::new(t, t * 0.4 - 0.2, 0.2 - t * 0.4, 0.5 + t * 0.5),
                    1.0 + t,
                )
            })
            .collect()
    }

    /// `farthest_point_quantize` runs two long loops over the histogram — the
    /// farthest-point seed loop and the k-means refine. Both must poll.
    #[test]
    fn farthest_point_quantize_honors_stop() {
        const K: usize = 8;

        let stopped = farthest_point_quantize(spread_histogram(), K, &AlwaysStop);
        assert!(matches!(
            stopped.unwrap_err().error(),
            crate::QuantizeError::Cancelled(_)
        ));

        let full = farthest_point_quantize(spread_histogram(), K, &enough::Unstoppable).unwrap();
        assert_eq!(full.len(), K, "an uncancelled run must produce K centroids");

        // K-1 polls from the seed loop plus at least one from the refine loop.
        // Dropping the refine poll leaves exactly K-1 and fails this bound.
        let counting = CountingStop::new();
        farthest_point_quantize(spread_histogram(), K, &counting).unwrap();
        assert!(
            counting.polls() >= K,
            "expected at least {K} polls ({} seed + >=1 refine), got {}",
            K - 1,
            counting.polls()
        );
    }

    /// `wu_quantize_alpha` runs the box-split loop and then the 4D k-means
    /// refine. Both must poll.
    #[test]
    fn wu_quantize_alpha_honors_stop() {
        const K: usize = 8;

        let stopped = wu_quantize_alpha(spread_histogram_alpha(), K, true, &AlwaysStop);
        assert!(matches!(
            stopped.unwrap_err().error(),
            crate::QuantizeError::Cancelled(_)
        ));

        let full =
            wu_quantize_alpha(spread_histogram_alpha(), K, true, &enough::Unstoppable).unwrap();
        assert_eq!(full.len(), K, "an uncancelled run must produce K centroids");

        // Same histogram and max_colors both times, so the split loop polls the
        // same number of times; the extra polls can only come from the refine.
        let with_refine = CountingStop::new();
        wu_quantize_alpha(spread_histogram_alpha(), K, true, &with_refine).unwrap();
        let without_refine = CountingStop::new();
        wu_quantize_alpha(spread_histogram_alpha(), K, false, &without_refine).unwrap();
        assert!(
            without_refine.polls() >= 2,
            "the split loop must poll per split, got {}",
            without_refine.polls()
        );
        assert!(
            with_refine.polls() > without_refine.polls(),
            "the 4D k-means refine must poll too: {} with refine vs {} without",
            with_refine.polls(),
            without_refine.polls()
        );
    }

    #[test]
    fn refine_against_pixels_honors_stop() {
        let px: Vec<crate::packed::Rgb8> = two_cluster_rgba()
            .iter()
            .map(|p| crate::packed::Rgb8::new(p.r, p.g, p.b))
            .collect();
        let weights = vec![1.0f32; px.len()];
        let start = offset_centroids();

        let stopped =
            refine_against_pixels(start.clone(), &px, &weights, 8, usize::MAX, &AlwaysStop);
        assert!(matches!(
            stopped.unwrap_err().error(),
            crate::QuantizeError::Cancelled(_)
        ));

        let ran = refine_against_pixels(
            start.clone(),
            &px,
            &weights,
            8,
            usize::MAX,
            &enough::Unstoppable,
        )
        .unwrap();
        assert_ne!(
            ran, start,
            "test setup is only meaningful if an uncancelled refine moves the centroids"
        );
    }

    #[test]
    fn refine_against_pixels_rgba_honors_stop() {
        let px = two_cluster_rgba();
        let weights = vec![1.0f32; px.len()];
        let start = offset_centroids();

        let stopped =
            refine_against_pixels_rgba(start.clone(), &px, &weights, 8, usize::MAX, &AlwaysStop);
        assert!(matches!(
            stopped.unwrap_err().error(),
            crate::QuantizeError::Cancelled(_)
        ));

        let ran = refine_against_pixels_rgba(
            start.clone(),
            &px,
            &weights,
            8,
            usize::MAX,
            &enough::Unstoppable,
        )
        .unwrap();
        assert_ne!(
            ran, start,
            "test setup is only meaningful if an uncancelled refine moves the centroids"
        );
    }

    #[test]
    fn refine_against_pixels_alpha_honors_stop() {
        let px = two_cluster_rgba();
        let weights = vec![1.0f32; px.len()];
        let start = vec![
            OKLabA::new(0.5, 0.0, 0.0, 1.0),
            OKLabA::new(0.55, 0.01, 0.01, 1.0),
        ];

        let stopped =
            refine_against_pixels_alpha(start.clone(), &px, &weights, 8, usize::MAX, &AlwaysStop);
        assert!(matches!(
            stopped.unwrap_err().error(),
            crate::QuantizeError::Cancelled(_)
        ));

        let ran = refine_against_pixels_alpha(
            start.clone(),
            &px,
            &weights,
            8,
            usize::MAX,
            &enough::Unstoppable,
        )
        .unwrap();
        assert_ne!(
            ran, start,
            "test setup is only meaningful if an uncancelled refine moves the centroids"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_histogram() {
        let result = median_cut(Vec::new(), 16, false);
        assert!(result.is_empty());
    }

    #[test]
    fn fewer_colors_than_max() {
        let hist = vec![
            (OKLab::new(0.5, 0.0, 0.0), 10.0),
            (OKLab::new(0.8, 0.0, 0.0), 10.0),
        ];
        let result = median_cut(hist, 16, false);
        assert_eq!(result.len(), 2);
    }

    #[test]
    fn produces_requested_count() {
        let mut hist = Vec::new();
        for i in 0..100 {
            let l = i as f32 / 100.0;
            hist.push((OKLab::new(l, 0.0, 0.0), 1.0));
        }
        let result = median_cut(hist, 8, false);
        assert_eq!(result.len(), 8);
    }

    #[test]
    fn weighted_entries_influence_centroids() {
        // Two color clusters: one with high weight, one with low
        let mut hist = Vec::new();
        // Heavy cluster near L=0.2
        for i in 0..10 {
            let l = 0.2 + i as f32 * 0.01;
            hist.push((OKLab::new(l, 0.0, 0.0), 10.0)); // high weight
        }
        // Light cluster near L=0.8
        for i in 0..10 {
            let l = 0.8 + i as f32 * 0.01;
            hist.push((OKLab::new(l, 0.0, 0.0), 0.1)); // low weight
        }

        let result = median_cut(hist, 4, false);
        assert_eq!(result.len(), 4);

        // The heavy cluster should get more palette entries
        let dark_count = result.iter().filter(|c| c.l < 0.5).count();
        let light_count = result.iter().filter(|c| c.l >= 0.5).count();
        assert!(
            dark_count >= light_count,
            "expected more entries for heavy cluster: dark={dark_count}, light={light_count}"
        );
    }

    #[test]
    fn refinement_improves_centroids() {
        let mut hist = Vec::new();
        for i in 0..50 {
            let l = i as f32 / 50.0;
            hist.push((
                OKLab::new(l, (i as f32).sin() * 0.1, (i as f32).cos() * 0.1),
                1.0,
            ));
        }

        let unrefined = median_cut(hist.clone(), 8, false);
        let refined = median_cut(hist.clone(), 8, true);

        assert_eq!(unrefined.len(), 8);
        assert_eq!(refined.len(), 8);

        // Refinement should produce lower total error
        let err_unrefined = total_error(&hist, &unrefined);
        let err_refined = total_error(&hist, &refined);
        assert!(
            err_refined <= err_unrefined,
            "refinement should not increase error: unrefined={err_unrefined}, refined={err_refined}"
        );
    }

    #[test]
    fn convergence_stops_early() {
        // All identical entries — should converge in 1 iteration
        let hist: Vec<(OKLab, f32)> = (0..100).map(|_| (OKLab::new(0.5, 0.0, 0.0), 1.0)).collect();
        let result = median_cut(hist, 4, true);
        assert!(!result.is_empty());
    }

    /// Helper: compute total weighted quantization error
    fn total_error(entries: &[(OKLab, f32)], centroids: &[OKLab]) -> f32 {
        entries
            .iter()
            .map(|&(lab, w)| {
                let min_dist = centroids
                    .iter()
                    .map(|c| lab.distance_sq(*c))
                    .fold(f32::MAX, f32::min);
                min_dist * w
            })
            .sum()
    }

    // --- Wu's quantization tests ---

    #[test]
    fn wu_empty_histogram() {
        let result = wu_quantize(Vec::new(), 16, false);
        assert!(result.is_empty());
    }

    #[test]
    fn wu_fewer_colors_than_max() {
        let hist = vec![
            (OKLab::new(0.5, 0.0, 0.0), 10.0),
            (OKLab::new(0.8, 0.0, 0.0), 10.0),
        ];
        let result = wu_quantize(hist, 16, false);
        assert_eq!(result.len(), 2);
    }

    #[test]
    fn wu_produces_requested_count() {
        let mut hist = Vec::new();
        for i in 0..100 {
            let l = i as f32 / 100.0;
            hist.push((OKLab::new(l, 0.0, 0.0), 1.0));
        }
        let result = wu_quantize(hist, 8, false);
        assert_eq!(result.len(), 8);
    }

    #[test]
    fn wu_refinement_improves_centroids() {
        let mut hist = Vec::new();
        for i in 0..50 {
            let l = i as f32 / 50.0;
            hist.push((
                OKLab::new(l, (i as f32).sin() * 0.1, (i as f32).cos() * 0.1),
                1.0,
            ));
        }

        let unrefined = wu_quantize(hist.clone(), 8, false);
        let refined = wu_quantize(hist.clone(), 8, true);

        assert_eq!(unrefined.len(), 8);
        assert_eq!(refined.len(), 8);

        let err_unrefined = total_error(&hist, &unrefined);
        let err_refined = total_error(&hist, &refined);
        assert!(
            err_refined <= err_unrefined + 1e-6,
            "refinement should not increase error: unrefined={err_unrefined}, refined={err_refined}"
        );
    }

    #[test]
    fn wu_beats_or_matches_median_cut() {
        // Wu should produce equal or lower total error than median cut
        let mut hist = Vec::new();
        for i in 0..200 {
            let l = (i as f32 / 200.0).clamp(0.0, 1.0);
            let a = ((i as f32 * 0.07).sin() * 0.3).clamp(-0.4, 0.4);
            let b = ((i as f32 * 0.13).cos() * 0.3).clamp(-0.4, 0.4);
            hist.push((OKLab::new(l, a, b), (i % 5 + 1) as f32));
        }

        let mc = median_cut(hist.clone(), 16, true);
        let wu = wu_quantize(hist.clone(), 16, true);

        let err_mc = total_error(&hist, &mc);
        let err_wu = total_error(&hist, &wu);
        // Wu should be at least as good (allowing small float tolerance)
        assert!(
            err_wu <= err_mc * 1.05,
            "Wu should not be much worse than median cut: mc={err_mc}, wu={err_wu}"
        );
    }
}

#[cfg(test)]
mod interrupted_refinement_tests {
    use super::*;
    use core::sync::atomic::{AtomicUsize, Ordering};

    struct StopAfter(AtomicUsize);
    impl enough::Stop for StopAfter {
        fn check(&self) -> Result<(), enough::StopReason> {
            if self.0.fetch_sub(1, Ordering::Relaxed) == 0 {
                Err(enough::StopReason::TimedOut)
            } else {
                Ok(())
            }
        }
    }

    #[test]
    fn incomplete_histogram_assignment_reports_cancellation() {
        let seed = vec![OKLab::new(0.5, 0.0, 0.0)];
        let entries: Vec<_> = (0..16384)
            .map(|i| (OKLab::new(if i < 8192 { 0.1 } else { 0.9 }, 0.0, 0.0), 1.0))
            .collect();
        let got = kmeans_refine(seed.clone(), &entries, &StopAfter(AtomicUsize::new(2)));
        assert!(matches!(
            got.unwrap_err().error(),
            crate::QuantizeError::Cancelled(_)
        ));
        let seed_alpha = vec![OKLabA {
            lab: seed[0],
            alpha: 1.0,
        }];
        let entries_alpha: Vec<_> = entries
            .iter()
            .map(|&(lab, w)| (OKLabA { lab, alpha: 1.0 }, w))
            .collect();
        let got = kmeans_refine_alpha(seed_alpha, &entries_alpha, &StopAfter(AtomicUsize::new(2)));
        assert!(matches!(
            got.unwrap_err().error(),
            crate::QuantizeError::Cancelled(_)
        ));
    }

    #[test]
    fn macqueen_and_wu_honor_stop() {
        let labs: Vec<OKLab> = (0..16_384)
            .map(|i| {
                OKLab::new(
                    (i % 256) as f32 / 255.0,
                    ((i / 256) as f32 / 64.0) * 0.4 - 0.2,
                    0.0,
                )
            })
            .collect();
        let weights = vec![1.0f32; labs.len()];
        let seeds: Vec<OKLab> = (0..16)
            .map(|i| OKLab::new(i as f32 / 15.0, 0.0, 0.0))
            .collect();

        let err = refine_macqueen_from_labs(
            seeds.clone(),
            &labs,
            &weights,
            65_536,
            &StopAfter(AtomicUsize::new(2)),
        )
        .expect_err("macqueen 3d must cancel");
        assert!(matches!(err.error(), crate::QuantizeError::Cancelled(_)));

        let rgba: Vec<crate::packed::Rgba8> = (0..labs.len())
            .map(|i| crate::packed::Rgba8::new(i as u8, 128, 64, 200))
            .collect();
        let seeds_a: Vec<OKLabA> = seeds.iter().map(|&l| l.with_alpha(0.8)).collect();
        let err = refine_macqueen_alpha_from_labs(
            seeds_a,
            &rgba,
            &labs,
            &weights,
            65_536,
            &StopAfter(AtomicUsize::new(2)),
        )
        .expect_err("macqueen 4d must cancel");
        assert!(matches!(err.error(), crate::QuantizeError::Cancelled(_)));

        let hist: Vec<(OKLab, f32)> = (0..256)
            .map(|i| (OKLab::new(i as f32 / 255.0, 0.0, 0.0), 1.0))
            .collect();
        let err = wu_quantize_with_stop(hist, 16, true, &StopAfter(AtomicUsize::new(3)))
            .expect_err("wu must cancel");
        assert!(matches!(err.error(), crate::QuantizeError::Cancelled(_)));
    }

    #[test]
    fn macqueen_3d_256_centroids_hits_index_255_and_matches_scalar_bruteforce() {
        // 256 centroids with index 255 at bright white (L=0.99, a=0.05, b=-0.05)
        // so samples near index 255 MUST update centroid 255 (not lane 0).
        let seeds: Vec<OKLab> = (0..256)
            .map(|i| {
                let l = i as f32 / 260.0;
                let a = ((i % 16) as f32 - 7.5) * 0.01;
                let b = ((i / 16) as f32 - 7.5) * 0.01;
                OKLab::new(l, a, b)
            })
            .collect();
        // Put half of the samples right next to centroid 255 (shifted slightly) and
        // half spread across the palette.
        let labs: Vec<OKLab> = (0..2048)
            .map(|i| {
                if i % 2 == 0 {
                    let c = seeds[255];
                    OKLab::new(c.l + 0.012, c.a + 0.008, c.b - 0.006)
                } else {
                    let c = seeds[i % 256];
                    OKLab::new(c.l + 0.001, c.a - 0.001, c.b + 0.001)
                }
            })
            .collect();
        let weights = vec![1.0f32; labs.len()];
        let samples = 4096usize;

        let got = refine_macqueen_from_labs(
            seeds.clone(),
            &labs,
            &weights,
            samples,
            &enough::Unstoppable,
        )
        .unwrap();

        // Scalar brute-force reference matching the exact LCG + update equations.
        let mut expected = seeds.clone();
        let mut counts = vec![0.0f32; 256];
        let mut state = MACQUEEN_SEED;
        let run_samples = labs.len().min(samples);
        for _ in 0..run_samples {
            let idx = macqueen_next_idx(&mut state, labs.len());
            let lab = labs[idx];
            let w = weights[idx];
            let mut best = 0usize;
            let mut best_d = f32::INFINITY;
            for (ci, c) in expected.iter().enumerate() {
                let d = lab.distance_sq(*c);
                if d < best_d {
                    best_d = d;
                    best = ci;
                }
            }
            counts[best] += w;
            let rate = if counts[best] > 0.0 {
                (w / counts[best].sqrt()).min(1.0)
            } else {
                0.0
            };
            expected[best].l += rate * (lab.l - expected[best].l);
            expected[best].a += rate * (lab.a - expected[best].a);
            expected[best].b += rate * (lab.b - expected[best].b);
        }

        // Centroid 255 must have moved toward the shifted samples!
        assert!(
            (got[255].l - seeds[255].l).abs() > 0.005,
            "centroid 255 did not move: seed={:?} got={:?}",
            seeds[255],
            got[255]
        );
        for i in 0..256 {
            assert_eq!(
                got[i].l.to_bits(),
                expected[i].l.to_bits(),
                "L mismatch at centroid {i}"
            );
            assert_eq!(
                got[i].a.to_bits(),
                expected[i].a.to_bits(),
                "a mismatch at centroid {i}"
            );
            assert_eq!(
                got[i].b.to_bits(),
                expected[i].b.to_bits(),
                "b mismatch at centroid {i}"
            );
        }
    }
}
