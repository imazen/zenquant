extern crate alloc;
use alloc::vec;
use alloc::vec::Vec;

#[allow(unused_imports)]
use num_traits::Float;

use crate::color_space::ColorTransform;
use crate::oklab::{OKLab, OKLabA};

/// Strategy for ordering palette entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PaletteSortStrategy {
    /// Greedy nearest-neighbor TSP from darkest entry. Good for delta-coded formats (WebP, JXL).
    DeltaMinimize,
    /// Sort by OKLab L (lightness). Good for PNG scanline filters (sub/up predict neighbors).
    Luminance,
}

/// Pre-gathered SoA block of up to 16 nearest palette neighbors for one entry.
///
/// Cache-line-split 256-byte (`align(64)`) layout:
/// - Bytes 0..128 (2 cache lines): nearest 8 neighbors (`l0/a0/b0/idx0`) plus
///   `quarter_sep_8` (`dist_sq(entry, nbr[8]) * 0.249`). Whenever
///   `dist_sq(query, entry) < quarter_sep_8`, no neighbor in `8..16` can
///   strictly beat the seed by the triangle inequality, so bytes 128..256 are
///   never touched.
/// - Bytes 128..256 (2 cache lines): neighbors `8..16` (`l1/a1/b1/idx1`).
///
/// Unused slots beyond `count` are padded with `f32::INFINITY`.
#[derive(Debug, Clone, Copy)]
#[repr(C, align(64))]
pub(crate) struct NbrBlock {
    pub(crate) l0: [f32; 8],
    pub(crate) a0: [f32; 8],
    pub(crate) b0: [f32; 8],
    pub(crate) idx0: [u8; 8],
    pub(crate) quarter_sep_8: f32,
    pub(crate) quarter_sep_16: f32,
    pub(crate) count: u8,
    pub(crate) _pad0: [u8; 15],
    pub(crate) l1: [f32; 8],
    pub(crate) a1: [f32; 8],
    pub(crate) b1: [f32; 8],
    pub(crate) idx1: [u8; 8],
    pub(crate) _pad1: [u8; 24],
}

const _: () = assert!(core::mem::size_of::<NbrBlock>() == 256);

/// A quantized color palette with OKLab-space acceleration.
#[derive(Debug, Clone)]
pub struct Palette {
    /// sRGB palette entries, sorted per strategy.
    entries_srgb: Vec<[u8; 3]>,
    /// RGBA palette entries (same order). Alpha from quantization or 255 for opaque.
    entries_rgba: Vec<[u8; 4]>,
    /// OKLab values for each palette entry (same order as entries_srgb).
    entries_oklab: Vec<OKLab>,
    /// Transparent index, if any.
    transparent_index: Option<u8>,
    /// 4-bit sRGB nearest-neighbor cache: 16x16x16 = 4096 entries.
    nn_cache: Option<alloc::boxed::Box<[u8; 4096]>>,
    /// 4-bit OKLab nearest-neighbor cache: 16x16x16 = 4096 entries.
    /// Avoids `oklab_to_srgb` round-trips when seeding error-adjusted pixels.
    oklab_cache: Option<alloc::boxed::Box<[u8; 4096]>>,
    /// Per-entry K nearest palette neighbors (for seeded dither search).
    /// neighbors[i] = up to K closest palette indices to entry i.
    neighbors: Vec<[u8; 16]>,
    neighbor_counts: Vec<u8>,
    /// `dist_sq(entry, nearest_other) * 0.25`: exact Voronoi ball radius²
    /// kept separate (<= 1 KB) so early exits stay L1d-resident without
    /// touching the `nbr_blocks` table.
    half_min_sep_sq: Vec<f32>,
    /// Pre-gathered SoA neighbor blocks for branch-free 2×`f32x8` SIMD lookup.
    nbr_blocks: Vec<NbrBlock>,
    /// AoSoA SIMD layout for fast nearest-neighbor search.
    simd_layout: crate::simd::PaletteSimd,
    /// RGB8 ↔ OKLab transform (sRGB by default; wide-gamut SDR under `color-spaces`).
    transform: ColorTransform,
    /// OKLab cache gamut mapping `(a_min, b_min, inv_span)`.
    oklab_bounds: (f32, f32, f32),
}

const SRGB_OKLAB_BOUNDS: (f32, f32, f32) = (-0.26, -0.34, 15.0 / 0.56);
#[cfg(feature = "color-spaces")]
const WIDE_OKLAB_BOUNDS: (f32, f32, f32) = (-0.38, -0.38, 15.0 / 0.78);

fn oklab_bounds_for(transform: &ColorTransform) -> (f32, f32, f32) {
    #[cfg(feature = "color-spaces")]
    if !transform.is_srgb() {
        return WIDE_OKLAB_BOUNDS;
    }
    let _ = transform;
    SRGB_OKLAB_BOUNDS
}

impl Palette {
    /// Build a palette from OKLab centroids with the specified sort strategy.
    #[cfg(test)]
    pub fn from_centroids(centroids: Vec<OKLab>, has_transparency: bool) -> Self {
        Self::from_centroids_sorted(
            centroids,
            has_transparency,
            PaletteSortStrategy::DeltaMinimize,
        )
    }

    /// Build a palette from OKLab centroids, applying the given sort strategy.
    ///
    /// Each entry's stored OKLab value is snapped to the exact 8-bit sRGB color
    /// it renders as so error diffusion compensates for `f32 -> u8` rounding.
    #[cfg(any(test, feature = "_dev"))]
    pub fn from_centroids_sorted(
        centroids: Vec<OKLab>,
        has_transparency: bool,
        strategy: PaletteSortStrategy,
    ) -> Self {
        Self::from_centroids_sorted_in(
            centroids,
            has_transparency,
            strategy,
            ColorTransform::srgb(),
        )
    }

    pub(crate) fn from_centroids_sorted_in(
        centroids: Vec<OKLab>,
        has_transparency: bool,
        strategy: PaletteSortStrategy,
        transform: ColorTransform,
    ) -> Self {
        // Even without opaque centroids, transparency needs a real entry.
        // Convert to encoded RGB8 and pair with the snapped OKLab value of the rendered byte triple.
        let mut pairs: Vec<(OKLab, [u8; 3])> = transform.snap_centroids(&centroids);

        let sorted = match strategy {
            PaletteSortStrategy::DeltaMinimize => delta_minimize_sort(&mut pairs),
            PaletteSortStrategy::Luminance => luminance_sort(&mut pairs),
        };

        let mut entries_srgb: Vec<[u8; 3]> = sorted.iter().map(|(_, srgb)| *srgb).collect();
        let mut entries_rgba: Vec<[u8; 4]> = entries_srgb
            .iter()
            .map(|[r, g, b]| [*r, *g, *b, 255])
            .collect();
        let mut entries_oklab: Vec<OKLab> = sorted.iter().map(|(lab, _)| *lab).collect();

        let transparent_index = if has_transparency {
            // Reserve index 0 for transparency
            entries_srgb.insert(0, [0, 0, 0]);
            entries_rgba.insert(0, [0, 0, 0, 0]);
            entries_oklab.insert(0, OKLab::new(0.0, 0.0, 0.0));
            Some(0)
        } else {
            None
        };

        let (neighbors, neighbor_counts, half_min_sep_sq, nbr_blocks) =
            Self::compute_neighbors(&entries_oklab, transparent_index);
        let oklab_bounds = oklab_bounds_for(&transform);

        let mut pal = Self {
            entries_srgb,
            entries_rgba,
            entries_oklab,
            transparent_index,
            nn_cache: None,
            oklab_cache: None,
            neighbors,
            neighbor_counts,
            half_min_sep_sq,
            nbr_blocks,
            simd_layout: crate::simd::PaletteSimd::empty(),
            transform,
            oklab_bounds,
        };
        pal.simd_layout = crate::simd::PaletteSimd::from_palette(&pal);
        pal
    }

    /// Build a palette from alpha-aware centroids (4D quantization result).
    ///
    /// Each centroid has its own alpha value which becomes the palette entry's
    /// alpha byte. Sort strategy applies to color channels only. Stored OKLab
    /// values are snapped to the exact 8-bit RGB color each entry renders as.
    #[cfg(any(test, feature = "_dev"))]
    pub fn from_centroids_alpha(
        centroids: Vec<OKLabA>,
        has_transparency: bool,
        strategy: PaletteSortStrategy,
    ) -> Self {
        Self::from_centroids_alpha_in(
            centroids,
            has_transparency,
            strategy,
            ColorTransform::srgb(),
        )
    }

    pub(crate) fn from_centroids_alpha_in(
        centroids: Vec<OKLabA>,
        has_transparency: bool,
        strategy: PaletteSortStrategy,
        transform: ColorTransform,
    ) -> Self {
        // Even without nonzero-alpha centroids, transparency needs a real entry.
        // Convert to RGB8+alpha and pair with the snapped OKLab value.
        let centroid_labs: Vec<OKLab> = centroids.iter().map(|c| c.lab).collect();
        let snapped = transform.snap_centroids(&centroid_labs);
        let pairs: Vec<(OKLab, [u8; 3], u8)> = snapped
            .into_iter()
            .zip(centroids.iter())
            .map(|((lab, rgb), laba)| {
                let a = (laba.alpha * 255.0).round().clamp(0.0, 255.0) as u8;
                (lab, rgb, a)
            })
            .collect();

        // Sort by color channels (reusing the sort functions on the OKLab+RGB part)
        let mut color_pairs: Vec<(OKLab, [u8; 3])> =
            pairs.iter().map(|(lab, srgb, _)| (*lab, *srgb)).collect();

        let sorted_colors = match strategy {
            PaletteSortStrategy::DeltaMinimize => delta_minimize_sort(&mut color_pairs),
            PaletteSortStrategy::Luminance => luminance_sort(&mut color_pairs),
        };

        // Build a mapping from sorted position to original position
        // by matching on OKLab values (they're unique enough)
        let mut used = vec![false; pairs.len()];
        let mut sorted_with_alpha: Vec<(OKLab, [u8; 3], u8)> = Vec::with_capacity(pairs.len());
        for (lab, srgb) in &sorted_colors {
            for (j, (olab, _, alpha)) in pairs.iter().enumerate() {
                if !used[j] && lab.distance_sq(*olab) < 1e-10 {
                    sorted_with_alpha.push((*lab, *srgb, *alpha));
                    used[j] = true;
                    break;
                }
            }
        }

        let mut entries_srgb: Vec<[u8; 3]> = sorted_with_alpha.iter().map(|(_, s, _)| *s).collect();
        let mut entries_rgba: Vec<[u8; 4]> = sorted_with_alpha
            .iter()
            .map(|(_, [r, g, b], a)| [*r, *g, *b, *a])
            .collect();
        let mut entries_oklab: Vec<OKLab> =
            sorted_with_alpha.iter().map(|(lab, _, _)| *lab).collect();

        let transparent_index = if has_transparency {
            entries_srgb.insert(0, [0, 0, 0]);
            entries_rgba.insert(0, [0, 0, 0, 0]);
            entries_oklab.insert(0, OKLab::new(0.0, 0.0, 0.0));
            Some(0)
        } else {
            None
        };

        let (neighbors, neighbor_counts, half_min_sep_sq, nbr_blocks) =
            Self::compute_neighbors(&entries_oklab, transparent_index);
        let oklab_bounds = oklab_bounds_for(&transform);

        let mut pal = Self {
            entries_srgb,
            entries_rgba,
            entries_oklab,
            transparent_index,
            nn_cache: None,
            oklab_cache: None,
            neighbors,
            neighbor_counts,
            half_min_sep_sq,
            nbr_blocks,
            simd_layout: crate::simd::PaletteSimd::empty(),
            transform,
            oklab_bounds,
        };
        pal.simd_layout = crate::simd::PaletteSimd::from_palette(&pal);
        pal
    }

    #[inline]
    pub(crate) fn transform(&self) -> &ColorTransform {
        &self.transform
    }

    /// Get sRGB palette entries.
    pub fn entries(&self) -> &[[u8; 3]] {
        &self.entries_srgb
    }

    /// Get RGBA palette entries. Alpha is 255 for opaque entries, 0 for the
    /// transparent index (binary transparency), or the quantized alpha value
    /// (full alpha mode).
    pub fn entries_rgba(&self) -> &[[u8; 4]] {
        &self.entries_rgba
    }

    /// Get OKLab palette entries.
    pub fn entries_oklab(&self) -> &[OKLab] {
        &self.entries_oklab
    }

    /// Get transparent index, if any.
    pub fn transparent_index(&self) -> Option<u8> {
        self.transparent_index
    }

    /// Number of palette entries.
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.entries_srgb.len()
    }

    /// Whether the palette is empty.
    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.entries_srgb.is_empty()
    }

    /// Find the nearest palette index for an OKLab color.
    /// Uses SoA layout for better cache behavior.
    #[inline]
    pub fn nearest(&self, color: OKLab) -> u8 {
        let start = if self.transparent_index.is_some() {
            1 // skip transparent entry
        } else {
            0
        };
        let mut best_idx = start;
        let mut best_dist = f32::MAX;

        for (i, &entry) in self.entries_oklab.iter().enumerate().skip(start) {
            let d = color.distance_sq(entry);
            if d < best_dist {
                best_dist = d;
                best_idx = i;
            }
        }

        best_idx as u8
    }

    /// Find nearest palette entry using a seed + neighbor refinement.
    /// The seed is a good initial guess (e.g. from NN cache); we only check
    /// the seed and its precomputed K=16 nearest palette neighbors.
    /// Returns (index, distance_sq).
    #[inline]
    #[allow(dead_code)]
    pub fn nearest_seeded(&self, color: OKLab, seed: u8) -> u8 {
        let seed_idx = seed as usize;
        let mut best_idx = seed_idx;
        let mut best_dist = color.distance_sq(self.entries_oklab[seed_idx]);

        let count = self.neighbor_counts[seed_idx] as usize;
        let nbrs = &self.neighbors[seed_idx];
        for &nbr in &nbrs[..count] {
            let ni = nbr as usize;
            let d = color.distance_sq(self.entries_oklab[ni]);
            if d < best_dist {
                best_dist = d;
                best_idx = ni;
            }
        }

        best_idx as u8
    }

    /// Find nearest palette entry using two seeds + neighbor refinement.
    /// Checks neighbors of both seeds, deduplicating overlaps.
    /// Use when the error-adjusted pixel may have crossed a palette boundary
    /// relative to the original pixel's cache cell.
    #[inline]
    #[cfg(feature = "_dev")]
    pub fn nearest_seeded_2(&self, color: OKLab, seed1: u8, seed2: u8) -> u8 {
        // Start with seed1
        let s1 = seed1 as usize;
        let mut best_idx = s1;
        let mut best_dist = color.distance_sq(self.entries_oklab[s1]);

        // Check seed1's neighbors
        let count1 = self.neighbor_counts[s1] as usize;
        let nbrs1 = &self.neighbors[s1];
        for &nbr in &nbrs1[..count1] {
            let ni = nbr as usize;
            let d = color.distance_sq(self.entries_oklab[ni]);
            if d < best_dist {
                best_dist = d;
                best_idx = ni;
            }
        }

        // If seeds differ, also check seed2 and its neighbors
        if seed2 != seed1 {
            let s2 = seed2 as usize;
            let d = color.distance_sq(self.entries_oklab[s2]);
            if d < best_dist {
                best_dist = d;
                best_idx = s2;
            }

            let count2 = self.neighbor_counts[s2] as usize;
            let nbrs2 = &self.neighbors[s2];
            for &nbr in &nbrs2[..count2] {
                let ni = nbr as usize;
                let d = color.distance_sq(self.entries_oklab[ni]);
                if d < best_dist {
                    best_dist = d;
                    best_idx = ni;
                }
            }
        }

        best_idx as u8
    }

    /// Compute K=16 nearest neighbors for each palette entry and pack them into
    /// pre-gathered SoA [`NbrBlock`]s for branch-free 2×`f32x8` SIMD lookup.
    fn compute_neighbors(
        entries: &[OKLab],
        transparent_index: Option<u8>,
    ) -> (Vec<[u8; 16]>, Vec<u8>, Vec<f32>, Vec<NbrBlock>) {
        let n = entries.len();
        let mut neighbors = vec![[0u8; 16]; n];
        let mut counts = vec![0u8; n];
        let mut half_min_sep_sq = Vec::with_capacity(n);
        let mut blocks = Vec::with_capacity(n);
        const K: usize = 16;

        let mut dists = [(0.0f32, 0u32); 256];
        for i in 0..n {
            let mut len = 0usize;
            let ei = entries[i];
            for (j, &ej) in entries.iter().enumerate() {
                if j != i && Some(j as u8) != transparent_index {
                    dists[len] = (ei.distance_sq(ej), j as u32);
                    len += 1;
                }
            }
            let slice = &mut dists[..len];
            let count = len.min(K);
            crate::simd::sort_f32_u32(slice);

            half_min_sep_sq.push(if count > 0 {
                slice[0].0 * 0.25
            } else {
                f32::INFINITY
            });
            let quarter_sep_8 = if count > 8 {
                slice[8].0 * 0.249
            } else {
                f32::INFINITY
            };
            let quarter_sep_16 = if len > K {
                slice[K].0 * 0.249
            } else {
                f32::INFINITY
            };
            let mut blk = NbrBlock {
                l0: [f32::INFINITY; 8],
                a0: [f32::INFINITY; 8],
                b0: [f32::INFINITY; 8],
                idx0: [0u8; 8],
                quarter_sep_8,
                quarter_sep_16,
                count: count as u8,
                _pad0: [0u8; 15],
                l1: [f32::INFINITY; 8],
                a1: [f32::INFINITY; 8],
                b1: [f32::INFINITY; 8],
                idx1: [0u8; 8],
                _pad1: [0u8; 24],
            };
            for (k, &(_, ni_u32)) in slice.iter().take(count).enumerate() {
                let ni = ni_u32 as u8;
                neighbors[i][k] = ni;
                let e = entries[ni as usize];
                if k < 8 {
                    blk.idx0[k] = ni;
                    blk.l0[k] = e.l;
                    blk.a0[k] = e.a;
                    blk.b0[k] = e.b;
                } else {
                    let j = k - 8;
                    blk.idx1[j] = ni;
                    blk.l1[j] = e.l;
                    blk.a1[j] = e.a;
                    blk.b1[j] = e.b;
                }
            }
            counts[i] = count as u8;
            blocks.push(blk);
        }

        (neighbors, counts, half_min_sep_sq, blocks)
    }

    /// Pre-gathered SoA neighbor blocks (one per palette entry).
    #[inline(always)]
    pub(crate) fn nbr_blocks(&self) -> &[NbrBlock] {
        &self.nbr_blocks
    }

    /// Per-entry Voronoi ball radius² (`dist_sq(entry, nearest_other) * 0.25`).
    #[inline(always)]
    pub(crate) fn half_min_sep_sq(&self) -> &[f32] {
        &self.half_min_sep_sq
    }

    /// Pre-built 8-wide SIMD layout for exact full-palette nearest-neighbor search.
    #[inline(always)]
    pub(crate) fn simd_layout(&self) -> &crate::simd::PaletteSimd {
        &self.simd_layout
    }

    /// Find the K nearest palette indices for an OKLab color.
    /// Returns up to K indices sorted by distance (nearest first).
    #[cfg(test)]
    pub fn k_nearest(&self, color: OKLab, k: usize) -> Vec<u8> {
        let start = if self.transparent_index.is_some() {
            1
        } else {
            0
        };

        let mut dists: Vec<(u8, f32)> = (start..self.entries_oklab.len())
            .map(|i| (i as u8, color.distance_sq(self.entries_oklab[i])))
            .collect();

        dists.sort_unstable_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(core::cmp::Ordering::Equal));

        dists.iter().take(k).map(|(idx, _)| *idx).collect()
    }

    /// Find the K nearest palette indices without allocation.
    /// Writes indices to `out` and returns how many were written (up to K and out.len()).
    /// Uses partial insertion sort — O(N*K) where N=palette size, K=candidates.
    pub fn k_nearest_into(&self, color: OKLab, out: &mut [u8]) -> usize {
        let k = out.len();
        if k == 0 {
            return 0;
        }

        let start = if self.transparent_index.is_some() {
            1
        } else {
            0
        };

        // Track K best as (index, distance) pairs
        let mut best = [(0u8, f32::MAX); 8]; // Max K=8, stack-allocated
        let slots = k.min(best.len());
        let mut filled = 0usize;

        for (i, &entry) in self.entries_oklab.iter().enumerate().skip(start) {
            let d = color.distance_sq(entry);

            if filled < slots {
                // Still filling — insert in sorted position
                let mut pos = filled;
                while pos > 0 && best[pos - 1].1 > d {
                    best[pos] = best[pos - 1];
                    pos -= 1;
                }
                best[pos] = (i as u8, d);
                filled += 1;
            } else if d < best[slots - 1].1 {
                // Better than worst — insert in sorted position
                let mut pos = slots - 1;
                while pos > 0 && best[pos - 1].1 > d {
                    best[pos] = best[pos - 1];
                    pos -= 1;
                }
                best[pos] = (i as u8, d);
            }
        }

        for i in 0..filled.min(k) {
            out[i] = best[i].0;
        }
        filled.min(k)
    }

    /// Find K nearest palette indices using seed + neighbor refinement.
    /// Searches seed + 16 neighbors (17 candidates), returns top-K.
    /// Much faster than `k_nearest_into()` which scans all 256 entries.
    #[allow(dead_code)]
    pub fn k_nearest_seeded(&self, color: OKLab, seed: u8, out: &mut [u8]) -> usize {
        let k = out.len();
        if k == 0 {
            return 0;
        }

        let seed_idx = seed as usize;
        let count = self.neighbor_counts[seed_idx] as usize;
        let nbrs = &self.neighbors[seed_idx];

        // Track K best via insertion sort (same approach as k_nearest_into)
        let mut best = [(0u8, f32::MAX); 8];
        let slots = k.min(best.len());

        // Check seed first
        let d = color.distance_sq(self.entries_oklab[seed_idx]);
        best[0] = (seed, d);
        let mut filled = 1usize;

        // Check all neighbors
        for &nbr in &nbrs[..count] {
            let ni = nbr as usize;
            let d = color.distance_sq(self.entries_oklab[ni]);

            if filled < slots {
                let mut pos = filled;
                while pos > 0 && best[pos - 1].1 > d {
                    best[pos] = best[pos - 1];
                    pos -= 1;
                }
                best[pos] = (nbr, d);
                filled += 1;
            } else if d < best[slots - 1].1 {
                let mut pos = slots - 1;
                while pos > 0 && best[pos - 1].1 > d {
                    best[pos] = best[pos - 1];
                    pos -= 1;
                }
                best[pos] = (nbr, d);
            }
        }

        for i in 0..filled.min(k) {
            out[i] = best[i].0;
        }
        filled.min(k)
    }

    /// Whether the nearest-neighbor cache has been built.
    pub fn has_nn_cache(&self) -> bool {
        self.nn_cache.is_some()
    }

    /// Build the nearest-neighbor cache for fast lookups.
    /// Uses a 4-bit (16x16x16) sRGB grid — 4KB cache that maps each
    /// grid cell center to its nearest palette index. Only used as a seed
    /// for neighbor-refined searches, so lower resolution is fine.
    pub fn build_nn_cache(&mut self) {
        const TOTAL: usize = 4096;

        let grid_labs = crate::simd::nn_grid_labs_for(&self.transform);
        let mut cache = alloc::boxed::Box::new([0u8; TOTAL]);
        self.simd_layout.nearest_batch(&grid_labs, &mut cache[..]);
        self.nn_cache = Some(cache);

        let oklab_grid = crate::simd::oklab_grid_labs_for(self.oklab_bounds);
        let mut oklab_cache = alloc::boxed::Box::new([0u8; TOTAL]);
        self.simd_layout
            .nearest_batch(&oklab_grid, &mut oklab_cache[..]);
        self.oklab_cache = Some(oklab_cache);
    }

    /// Fast nearest-neighbor seed lookup directly from OKLab coordinates.
    #[inline(always)]
    pub(crate) fn nearest_cached_oklab(&self, lab: OKLab) -> u8 {
        if let Some(cache) = &self.oklab_cache {
            let (a_min, b_min, inv_span) = self.oklab_bounds;
            let a_off = -a_min * inv_span + 0.5;
            let b_off = -b_min * inv_span + 0.5;
            let li = (lab.l * 15.0 + 0.5).clamp(0.0, 15.0) as usize;
            let ai = (lab.a * inv_span + a_off).clamp(0.0, 15.0) as usize;
            let bi = (lab.b * inv_span + b_off).clamp(0.0, 15.0) as usize;
            cache[((li & 15) << 8) | ((ai & 15) << 4) | (bi & 15)]
        } else {
            self.nearest(lab)
        }
    }

    /// Fast nearest-neighbor lookup using the RGB cache.
    /// Falls back to brute-force if cache isn't built.
    #[inline(always)]
    pub fn nearest_cached(&self, r: u8, g: u8, b: u8) -> u8 {
        if let Some(cache) = &self.nn_cache {
            let ri = (r >> 4) as usize;
            let gi = (g >> 4) as usize;
            let bi = (b >> 4) as usize;
            cache[(ri << 8) | (gi << 4) | bi]
        } else {
            let lab = self.transform.rgb8_to_oklab(r, g, b);
            self.nearest(lab)
        }
    }

    /// Distance from a color to a palette entry.
    pub fn distance_sq(&self, color: OKLab, index: u8) -> f32 {
        color.distance_sq(self.entries_oklab[index as usize])
    }

    /// Find the nearest palette index considering both color and alpha.
    /// Used for alpha-aware quantization paths.
    pub fn nearest_with_alpha(&self, color: OKLab, alpha: f32) -> u8 {
        let start = if self.transparent_index.is_some() {
            1
        } else {
            0
        };

        let query = OKLabA::new(color.l, color.a, color.b, alpha);
        let mut best_idx = start;
        let mut best_dist = f32::MAX;

        for i in start..self.entries_oklab.len() {
            let entry_alpha = self.entries_rgba[i][3] as f32 / 255.0;
            let entry = OKLabA::new(
                self.entries_oklab[i].l,
                self.entries_oklab[i].a,
                self.entries_oklab[i].b,
                entry_alpha,
            );
            let d = query.distance_sq(entry);
            if d < best_dist {
                best_dist = d;
                best_idx = i;
            }
        }

        best_idx as u8
    }
}

/// Delta-minimizing sort: greedy nearest-neighbor TSP.
/// Start from the darkest entry, always jump to the closest unvisited.
fn delta_minimize_sort(pairs: &mut [(OKLab, [u8; 3])]) -> Vec<(OKLab, [u8; 3])> {
    let n = pairs.len();
    if n <= 1 {
        return pairs.to_vec();
    }

    let mut visited = vec![false; n];
    let mut result = Vec::with_capacity(n);

    // Start from darkest (lowest L)
    let start = pairs
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            a.0.l
                .partial_cmp(&b.0.l)
                .unwrap_or(core::cmp::Ordering::Equal)
        })
        .map(|(i, _)| i)
        .unwrap_or(0);

    visited[start] = true;
    result.push(pairs[start]);
    let mut current = start;

    for _ in 1..n {
        let mut best_idx = 0;
        let mut best_dist = f32::MAX;

        for (j, visited_j) in visited.iter().enumerate() {
            if !visited_j {
                let d = pairs[current].0.distance_sq(pairs[j].0);
                if d < best_dist {
                    best_dist = d;
                    best_idx = j;
                }
            }
        }

        visited[best_idx] = true;
        result.push(pairs[best_idx]);
        current = best_idx;
    }

    result
}

/// Luminance sort: order palette entries by OKLab L (lightness), ascending.
/// Good for PNG where scanline filters (sub, up) predict from spatial neighbors,
/// and spatially close pixels tend to have similar lightness.
fn luminance_sort(pairs: &mut [(OKLab, [u8; 3])]) -> Vec<(OKLab, [u8; 3])> {
    let mut keys: Vec<(f32, u32)> = pairs
        .iter()
        .enumerate()
        .map(|(i, p)| (p.0.l, i as u32))
        .collect();
    crate::simd::sort_f32_u32(&mut keys);
    keys.iter().map(|&(_, i)| pairs[i as usize]).collect()
}

/// Reorder palette entries by descending usage frequency, remapping indices.
///
/// Most-common colors get lowest indices, which helps LZW dictionary
/// construction in GIF. The transparent index (if any) stays at index 0.
pub(crate) fn reorder_by_frequency(palette: &Palette, indices: &mut [u8]) -> Palette {
    let transparent_idx = palette.transparent_index();
    let start = if transparent_idx.is_some() { 1 } else { 0 };
    let n = palette.len();

    // Count frequency of each palette index
    let mut freq = vec![0u32; n];
    for &idx in indices.iter() {
        freq[idx as usize] += 1;
    }

    // Build sorted order of non-transparent indices by descending frequency
    // (stable insertion sort over <= 256 entries avoids instantiating driftsort).
    let mut order: Vec<usize> = (start..n).collect();
    for i in 1..order.len() {
        let key_idx = order[i];
        let key_freq = freq[key_idx];
        let mut j = i;
        while j > 0 && freq[order[j - 1]] < key_freq {
            order[j] = order[j - 1];
            j -= 1;
        }
        order[j] = key_idx;
    }

    // Build old→new mapping
    let mut old_to_new = vec![0u8; n];
    if transparent_idx.is_some() {
        old_to_new[0] = 0; // transparent stays at 0
    }
    for (new_pos, &old_idx) in order.iter().enumerate() {
        old_to_new[old_idx] = (new_pos + start) as u8;
    }

    // Remap indices
    for idx in indices.iter_mut() {
        *idx = old_to_new[*idx as usize];
    }

    // Build reordered palette
    let mut new_srgb = Vec::with_capacity(n);
    let mut new_rgba = Vec::with_capacity(n);
    let mut new_oklab = Vec::with_capacity(n);

    if transparent_idx.is_some() {
        new_srgb.push(palette.entries_srgb[0]);
        new_rgba.push(palette.entries_rgba[0]);
        new_oklab.push(palette.entries_oklab[0]);
    }
    for &old_idx in &order {
        new_srgb.push(palette.entries_srgb[old_idx]);
        new_rgba.push(palette.entries_rgba[old_idx]);
        new_oklab.push(palette.entries_oklab[old_idx]);
    }

    let (neighbors, neighbor_counts, half_min_sep_sq, nbr_blocks) =
        Palette::compute_neighbors(&new_oklab, transparent_idx);

    let mut pal = Palette {
        entries_srgb: new_srgb,
        entries_rgba: new_rgba,
        entries_oklab: new_oklab,
        transparent_index: transparent_idx,
        nn_cache: None,
        oklab_cache: None,
        neighbors,
        neighbor_counts,
        half_min_sep_sq,
        nbr_blocks,
        simd_layout: crate::simd::PaletteSimd::empty(),
        transform: palette.transform.clone(),
        oklab_bounds: palette.oklab_bounds,
    };
    pal.simd_layout = crate::simd::PaletteSimd::from_palette(&pal);
    pal
}

/// Compute sum of squared index deltas — metric for compression friendliness.
pub fn index_delta_score(indices: &[u8]) -> u64 {
    if indices.len() < 2 {
        return 0;
    }
    indices
        .windows(2)
        .map(|w| {
            let delta = (w[1] as i16 - w[0] as i16).unsigned_abs() as u64;
            delta * delta
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_palette() {
        let p = Palette::from_centroids(Vec::new(), false);
        assert!(p.is_empty());
        assert_eq!(p.len(), 0);
    }

    #[test]
    fn single_entry() {
        let p = Palette::from_centroids(vec![OKLab::new(0.5, 0.0, 0.0)], false);
        assert_eq!(p.len(), 1);
        assert_eq!(p.nearest(OKLab::new(0.5, 0.0, 0.0)), 0);
    }

    #[test]
    fn delta_sort_produces_smooth_ordering() {
        // Create entries scattered across lightness range
        let centroids: Vec<OKLab> = (0..8)
            .map(|i| {
                // Deliberately unsorted
                let l = match i {
                    0 => 0.8,
                    1 => 0.2,
                    2 => 0.6,
                    3 => 0.1,
                    4 => 0.9,
                    5 => 0.4,
                    6 => 0.3,
                    7 => 0.7,
                    _ => unreachable!(),
                };
                OKLab::new(l, 0.0, 0.0)
            })
            .collect();

        let palette = Palette::from_centroids(centroids, false);
        let labs = palette.entries_oklab();

        // After delta sort, adjacent entries should be close in lightness
        let mut total_delta = 0.0f32;
        for i in 1..labs.len() {
            total_delta += (labs[i].l - labs[i - 1].l).abs();
        }

        // Worst case (random) delta sum would be much higher than sorted
        // Sorted should traverse the range approximately once: ~0.8
        assert!(
            total_delta < 1.5,
            "delta sort produced high total delta: {total_delta}"
        );
    }

    #[test]
    fn nearest_finds_closest() {
        let centroids = vec![
            OKLab::new(0.2, 0.0, 0.0),
            OKLab::new(0.5, 0.0, 0.0),
            OKLab::new(0.8, 0.0, 0.0),
        ];
        let palette = Palette::from_centroids(centroids, false);

        // Query near 0.2 → should find the dark entry
        let idx = palette.nearest(OKLab::new(0.19, 0.0, 0.0));
        let lab = palette.entries_oklab()[idx as usize];
        assert!(
            (lab.l - 0.2).abs() < 0.05,
            "expected entry near L=0.2, got L={}",
            lab.l
        );
    }

    #[test]
    fn transparency_reserves_index_zero() {
        let centroids = vec![OKLab::new(0.5, 0.0, 0.0), OKLab::new(0.8, 0.0, 0.0)];
        let palette = Palette::from_centroids(centroids, true);
        assert_eq!(palette.len(), 3); // 2 + transparent
        assert_eq!(palette.transparent_index(), Some(0));
    }

    #[test]
    fn k_nearest_returns_sorted() {
        let centroids = vec![
            OKLab::new(0.1, 0.0, 0.0),
            OKLab::new(0.5, 0.0, 0.0),
            OKLab::new(0.9, 0.0, 0.0),
        ];
        let palette = Palette::from_centroids(centroids, false);
        let query = OKLab::new(0.5, 0.0, 0.0);
        let k = palette.k_nearest(query, 3);
        assert_eq!(k.len(), 3);
        // First result should be closest to 0.5
        let first_lab = palette.entries_oklab()[k[0] as usize];
        assert!(
            (first_lab.l - 0.5).abs() < 0.05,
            "expected nearest to L=0.5, got L={}",
            first_lab.l
        );
    }

    #[test]
    fn compute_neighbors_excludes_transparent_index_for_dark_entries() {
        let centroids = vec![
            crate::oklab::srgb_to_oklab(0, 0, 0),
            crate::oklab::srgb_to_oklab(4, 4, 4),
            crate::oklab::srgb_to_oklab(12, 12, 12),
            crate::oklab::srgb_to_oklab(200, 200, 200),
        ];
        let pal = Palette::from_centroids(centroids, true);
        assert_eq!(pal.transparent_index(), Some(0));
        for (i, blk) in pal.nbr_blocks().iter().enumerate().skip(1) {
            let count = blk.count as usize;
            let lo = count.min(8);
            let hi = count.saturating_sub(8);
            assert!(
                !blk.idx0[..lo].contains(&0) && !blk.idx1[..hi].contains(&0),
                "opaque entry {i} must not include transparent index 0 in nbr_blocks"
            );
        }
        // Seeded k-nearest for opaque black must never propose transparent index 0.
        let mut out = [0u8; 4];
        let found = pal.k_nearest_seeded(crate::oklab::srgb_to_oklab(2, 2, 2), 1, &mut out);
        assert!(found > 0);
        assert!(
            !out[..found].contains(&0),
            "k_nearest_seeded proposed transparent index 0: {:?}",
            &out[..found]
        );
    }
}
