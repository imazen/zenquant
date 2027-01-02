//! Aperiodic void-and-cluster blue-noise adaptive ordered dithering.
//!
//! Uses a precomputed `K = 8` nearest-neighbor OKLab table per palette entry
//! (SoA layout, ~32 KiB for 256 colors) to evaluate variance-penalized exact
//! 2-color (`THREE_COL = false`, [`super::DitherMode::OrderedFast`]) or 3-color
//! triangle (`THREE_COL = true`, [`super::DitherMode::OrderedAdaptive`])
//! projections in a single SIMD `f32x8` pass per pixel.
//!
//! Properties:
//! - Exact-match early exit (`||e0||^2 < 1e-7`) preserves flat UI/text areas.
//! - Variance penalty + additive-floor salt guard prevents isolated high-contrast speckles.
//! - Total-order `(L, alpha, a, b, index)` threshold sorting driven by
//!   [`crate::blue_noise::aperiodic_u01`] eliminates IGN diagonal lattices,
//!   64-px tiling spikes, equal-luminance midpoint seams, and temporal shimmer.
//! - 100% stateless across pixels and frames (zero temporal flicker when
//!   `run_priority == Quality`).

extern crate alloc;
use alloc::vec;
use alloc::vec::Vec;
use magetypes::simd::backends::F32x8Convert;
use magetypes::simd::generic::f32x8;
use whereat::ResultAtExt;

use super::{
    DitherParams, RowPoll, is_cross_hue_jump, is_perp_hue_candidate, is_perp_hue_violated,
};
use crate::blue_noise;
use crate::metric::MpeAccumulator;
use crate::oklab::{OKLab, OKLabA};
use crate::packed::Pixel3ch;
use crate::palette::Palette;

const K: usize = 8;

/// Squared 5×5 local OKLab span thresholds for edge/halo dither attenuation.
///
/// Below `EDGE_SPAN_LO_SQ` (`0.12²`), local color varies smoothly so spatial
/// ordered dithering averages cleanly (`scale = 1.0`). Above `EDGE_SPAN_HI_SQ`
/// (`0.24²`), the pixel sits on a sharp high-contrast edge or within a 2 px
/// ringing halo where spatial dithering cannot average and would otherwise
/// inject detached edge speckles (`scale = 0.0`).
const EDGE_SPAN_LO_SQ: f32 = 0.12 * 0.12;
const EDGE_SPAN_HI_SQ: f32 = 0.24 * 0.24;
const INV_EDGE_SPAN_RANGE: f32 = 1.0 / (EDGE_SPAN_HI_SQ - EDGE_SPAN_LO_SQ);

/// Reject ordered-dither partner `pi` when it would introduce a cross-hue
/// speckle (e.g. mint-green on warm skin), tint a neutral edge pixel with a
/// saturated color (e.g. gray border → tan), or drop a clearly saturated pixel
/// to neutral gray while `p0` already preserves chroma. Zero `sqrt` calls.
#[inline(always)]
fn is_disallowed_partner_color(
    orig: OKLab,
    p0: OKLab,
    pi: OKLab,
    d0: f32,
    large_palette: bool,
) -> bool {
    let c_orig_sq = orig.a * orig.a + orig.b * orig.b;
    let c_p0_sq = p0.a * p0.a + p0.b * p0.b;
    let c_pi_sq = pi.a * pi.a + pi.b * pi.b;

    // Neutral source & neutral nearest entry: do not mix in a saturated color.
    if c_orig_sq < 0.012 * 0.012 && c_p0_sq < 0.016 * 0.016 && c_pi_sq > 0.028 * 0.028 {
        return true;
    }

    // On tiny (<= 16c) palettes, allow cross-hue mixing whenever the nearest
    // palette entry is far from `orig` so missing hues can be dithered cleanly.
    if !large_palette && d0 >= 0.035 * 0.035 {
        return false;
    }

    let da0 = orig.a - p0.a;
    let db0 = orig.b - p0.b;
    let dc0 = da0 * da0 + db0 * db0;

    let dai = orig.a - pi.a;
    let dbi = orig.b - pi.b;
    let dc_pi = dai * dai + dbi * dbi;

    if is_cross_hue_jump(orig, pi, dc_pi) && dc_pi > dc0 * 2.25 {
        return true;
    }
    if is_perp_hue_candidate(orig, pi) && is_perp_hue_violated(orig, p0, pi, dc0, dc_pi) {
        return true;
    }

    // Clearly chromatic source & chromatic nearest entry: do not drop to neutral gray
    // when the chroma error is much worse than `p0`.
    if c_orig_sq > 0.035 * 0.035
        && c_p0_sq > 0.025 * 0.025
        && c_pi_sq < 0.012 * 0.012
        && dc_pi > 0.030 * 0.030
        && dc_pi > dc0 * 2.25
    {
        return true;
    }

    false
}

/// Separable 5×5 local OKLab-span ring buffer in SoA layout (`5 * 6 * width`
/// floats) with 8-wide SIMD horizontal and vertical passes.
///
/// Precomputes the full row of edge-attenuation factors `row_scale[0..width]`
/// once per row in `prepare_row`, so the hot pixel loop only reads one `f32`.
/// Uses pure IEEE-754 `min`/`max`/`+`/`-`/`*` (no FMA) for bit-exact parity
/// across all SIMD tiers.
pub(crate) struct EdgeSpanRing {
    width: usize,
    height: usize,
    /// Flat SoA storage: slot `s` occupies `[s * 6 * width .. (s + 1) * 6 * width]`,
    /// laid out as `[min_l, max_l, min_a, max_a, min_b, max_b]` each of length `width`.
    buf: Vec<f32>,
    /// Padded 1-row SoA scratch (`width + 4` per channel) for branchless SIMD 5-tap horizontal pass.
    pad_l: Vec<f32>,
    pad_a: Vec<f32>,
    pad_b: Vec<f32>,
    /// Precomputed per-pixel edge-attenuation scale in `[0.0, 1.0]` for the active row.
    row_scale: Vec<f32>,
    /// Which source row index is currently stored in each of the 5 ring slots.
    loaded_y: [usize; 5],
}

impl EdgeSpanRing {
    pub(crate) fn new(_labs: &[OKLab], width: usize, height: usize) -> Self {
        let pad_len = if width > 0 { width + 4 } else { 0 };
        Self {
            width,
            height,
            buf: vec![0.0f32; 5 * 6 * width],
            pad_l: vec![0.0f32; pad_len],
            pad_a: vec![0.0f32; pad_len],
            pad_b: vec![0.0f32; pad_len],
            row_scale: vec![1.0f32; width],
            loaded_y: [usize::MAX; 5],
        }
    }

    /// Ensure ring slots hold clamped source rows `[y-2 ..= y+2]` and compute
    /// `row_scale[0..width]` for row `y` using 8-wide SIMD.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    pub(crate) fn prepare_row<T: F32x8Convert>(&mut self, token: T, labs: &[OKLab], y: usize) {
        let w = self.width;
        if w == 0 || self.height == 0 {
            return;
        }
        let max_y = self.height - 1;
        for offset in 0..5usize {
            let src_y = (y + offset).saturating_sub(2).min(max_y);
            let slot = src_y % 5;
            if self.loaded_y[slot] != src_y {
                self.fill_horiz_row(token, &labs[src_y * w..(src_y + 1) * w], slot);
                self.loaded_y[slot] = src_y;
            }
        }
        self.compute_vertical_scale(token, y);
    }

    #[inline(always)]
    fn fill_horiz_channel<T: F32x8Convert>(
        token: T,
        pad: &[f32],
        dst_min: &mut [f32],
        dst_max: &mut [f32],
    ) {
        let w = dst_min.len();
        if w >= 8 {
            let mut x = 0usize;
            loop {
                let ix = x.min(w - 8);
                let v0 = f32x8::load_t(token, <&[f32; 8]>::try_from(&pad[ix..ix + 8]).unwrap());
                let v1 = f32x8::load_t(token, <&[f32; 8]>::try_from(&pad[ix + 1..ix + 9]).unwrap());
                let v2 =
                    f32x8::load_t(token, <&[f32; 8]>::try_from(&pad[ix + 2..ix + 10]).unwrap());
                let v3 =
                    f32x8::load_t(token, <&[f32; 8]>::try_from(&pad[ix + 3..ix + 11]).unwrap());
                let v4 =
                    f32x8::load_t(token, <&[f32; 8]>::try_from(&pad[ix + 4..ix + 12]).unwrap());
                let mn = v0.min(v1).min(v2).min(v3).min(v4);
                let mx = v0.max(v1).max(v2).max(v3).max(v4);
                dst_min[ix..ix + 8].copy_from_slice(&mn.to_array());
                dst_max[ix..ix + 8].copy_from_slice(&mx.to_array());
                if ix + 8 == w {
                    break;
                }
                x += 8;
            }
        } else {
            for x in 0..w {
                let (a, b, c, d, e) = (pad[x], pad[x + 1], pad[x + 2], pad[x + 3], pad[x + 4]);
                dst_min[x] = a.min(b).min(c).min(d).min(e);
                dst_max[x] = a.max(b).max(c).max(d).max(e);
            }
        }
    }

    #[inline(always)]
    fn fill_horiz_row<T: F32x8Convert>(&mut self, token: T, src: &[OKLab], slot: usize) {
        let w = self.width;
        let first = src[0];
        let last = src[w - 1];
        self.pad_l[0] = first.l;
        self.pad_l[1] = first.l;
        self.pad_a[0] = first.a;
        self.pad_a[1] = first.a;
        self.pad_b[0] = first.b;
        self.pad_b[1] = first.b;
        for (i, &p) in src.iter().enumerate() {
            self.pad_l[i + 2] = p.l;
            self.pad_a[i + 2] = p.a;
            self.pad_b[i + 2] = p.b;
        }
        self.pad_l[w + 2] = last.l;
        self.pad_l[w + 3] = last.l;
        self.pad_a[w + 2] = last.a;
        self.pad_a[w + 3] = last.a;
        self.pad_b[w + 2] = last.b;
        self.pad_b[w + 3] = last.b;

        let base = slot * 6 * w;
        let (s_min_l, rest) = self.buf[base..base + 6 * w].split_at_mut(w);
        let (s_max_l, rest) = rest.split_at_mut(w);
        let (s_min_a, rest) = rest.split_at_mut(w);
        let (s_max_a, rest) = rest.split_at_mut(w);
        let (s_min_b, s_max_b) = rest.split_at_mut(w);

        Self::fill_horiz_channel(token, &self.pad_l, s_min_l, s_max_l);
        Self::fill_horiz_channel(token, &self.pad_a, s_min_a, s_max_a);
        Self::fill_horiz_channel(token, &self.pad_b, s_min_b, s_max_b);
    }

    #[inline(always)]
    fn compute_vertical_scale<T: F32x8Convert>(&mut self, token: T, y: usize) {
        let w = self.width;
        let max_y = self.height - 1;
        let slots = [
            (y.saturating_sub(2).min(max_y) % 5) * 6 * w,
            (y.saturating_sub(1).min(max_y) % 5) * 6 * w,
            (y.min(max_y) % 5) * 6 * w,
            ((y + 1).min(max_y) % 5) * 6 * w,
            ((y + 2).min(max_y) % 5) * 6 * w,
        ];
        let buf = &self.buf;

        if w >= 8 {
            let hi_v = f32x8::splat_t(token, EDGE_SPAN_HI_SQ);
            let inv_v = f32x8::splat_t(token, INV_EDGE_SPAN_RANGE);
            let zero_v = f32x8::splat_t(token, 0.0);
            let one_v = f32x8::splat_t(token, 1.0);

            let mut x = 0usize;
            loop {
                let ix = x.min(w - 8);
                let mut span_sq = zero_v;
                for ch in 0..3usize {
                    let mn_off = ch * 2 * w + ix;
                    let mx_off = (ch * 2 + 1) * w + ix;
                    let mut mn = f32x8::load_t(
                        token,
                        <&[f32; 8]>::try_from(&buf[slots[0] + mn_off..slots[0] + mn_off + 8])
                            .unwrap(),
                    );
                    let mut mx = f32x8::load_t(
                        token,
                        <&[f32; 8]>::try_from(&buf[slots[0] + mx_off..slots[0] + mx_off + 8])
                            .unwrap(),
                    );
                    for &s in &slots[1..] {
                        mn = mn.min(f32x8::load_t(
                            token,
                            <&[f32; 8]>::try_from(&buf[s + mn_off..s + mn_off + 8]).unwrap(),
                        ));
                        mx = mx.max(f32x8::load_t(
                            token,
                            <&[f32; 8]>::try_from(&buf[s + mx_off..s + mx_off + 8]).unwrap(),
                        ));
                    }
                    let d = mx - mn;
                    span_sq = if ch == 0 { d * d } else { span_sq + d * d };
                }
                let scale = ((hi_v - span_sq) * inv_v).max(zero_v).min(one_v);
                self.row_scale[ix..ix + 8].copy_from_slice(&scale.to_array());
                if ix + 8 == w {
                    break;
                }
                x += 8;
            }
        } else {
            for (x, slot) in self.row_scale.iter_mut().enumerate().take(w) {
                let mut span_sq = 0.0f32;
                for ch in 0..3usize {
                    let mn_off = ch * 2 * w + x;
                    let mx_off = (ch * 2 + 1) * w + x;
                    let mut mn = buf[slots[0] + mn_off];
                    let mut mx = buf[slots[0] + mx_off];
                    for &s in &slots[1..] {
                        mn = mn.min(buf[s + mn_off]);
                        mx = mx.max(buf[s + mx_off]);
                    }
                    let d = mx - mn;
                    span_sq += d * d;
                }
                *slot = ((EDGE_SPAN_HI_SQ - span_sq) * INV_EDGE_SPAN_RANGE).clamp(0.0, 1.0);
            }
        }
    }

    /// Return the precomputed edge-attenuated dither strength factor in `[0.0, 1.0]`.
    #[inline(always)]
    pub(crate) fn scale_at(&self, x: usize) -> f32 {
        self.row_scale[x]
    }
}

/// Total-order key for deterministic threshold assignment independent of which
/// palette entry happens to be nearest (`(L, alpha, a, b, index)`).
#[derive(Clone, Copy)]
struct OrderKey {
    l: f32,
    alpha: u8,
    a: f32,
    b: f32,
    idx: u8,
}

impl OrderKey {
    #[inline(always)]
    fn of_3ch(p: OKLab, idx: u8) -> Self {
        Self {
            l: p.l,
            alpha: 255,
            a: p.a,
            b: p.b,
            idx,
        }
    }

    #[inline(always)]
    fn of_alpha(p: OKLab, alpha: u8, idx: u8) -> Self {
        Self {
            l: p.l,
            alpha,
            a: p.a,
            b: p.b,
            idx,
        }
    }

    #[inline(always)]
    fn lt(self, other: Self) -> bool {
        self.l
            .total_cmp(&other.l)
            .then_with(|| self.alpha.cmp(&other.alpha))
            .then_with(|| self.a.total_cmp(&other.a))
            .then_with(|| self.b.total_cmp(&other.b))
            .then_with(|| self.idx.cmp(&other.idx))
            .is_lt()
    }
}

/// Select between two palette entries `c0` (weight `1 - t1`) and `c1` (weight `t1`)
/// using threshold `u` and a total order that ignores which entry is nearest.
#[inline(always)]
fn pick_two_ordered(u: f32, c0: u8, k0: OrderKey, c1: u8, k1: OrderKey, t1: f32) -> u8 {
    if k0.lt(k1) {
        if u < 1.0 - t1 { c0 } else { c1 }
    } else if u < t1 {
        c1
    } else {
        c0
    }
}

/// Select among three palette entries `(c0, c1, c2)` with weights
/// `((1 - t2)(1 - t1), (1 - t2)t1, t2)` sorted by a total order that ignores
/// which entry is nearest.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn pick_three_ordered(
    u: f32,
    c0: u8,
    k0: OrderKey,
    c1: u8,
    k1: OrderKey,
    c2: u8,
    k2: OrderKey,
    t1: f32,
    t2: f32,
) -> u8 {
    let w0 = (1.0 - t2) * (1.0 - t1);
    let w1 = (1.0 - t2) * t1;
    let w2 = t2;
    let mut tri = [(k0, c0, w0), (k1, c1, w1), (k2, c2, w2)];
    if tri[1].0.lt(tri[0].0) {
        tri.swap(0, 1);
    }
    if tri[2].0.lt(tri[1].0) {
        tri.swap(1, 2);
    }
    if tri[1].0.lt(tri[0].0) {
        tri.swap(0, 1);
    }
    if u < tri[0].2 {
        tri[0].1
    } else if u < tri[0].2 + tri[1].2 {
        tri[1].1
    } else {
        tri[2].1
    }
}

/// Weighted 4D inner product `w_c * (l1*l2 + a1*a2 + b1*b2) + al1*al2` using one
/// fixed per-pixel color weight `w_c >= 0` so all distances, dot products, and
/// norms share a single positive semi-definite metric.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn wdot4(
    w_c: f32,
    l1: f32,
    a1: f32,
    b1: f32,
    al1: f32,
    l2: f32,
    a2: f32,
    b2: f32,
    al2: f32,
) -> f32 {
    w_c * (l1 * l2 + a1 * a2 + b1 * b2) + al1 * al2
}

/// Weighted 4D squared norm under per-pixel color weight `w_c`.
#[inline(always)]
fn wnorm4_sq(w_c: f32, l: f32, a: f32, b: f32, al: f32) -> f32 {
    w_c * (l * l + a * a + b * b) + al * al
}

/// Precomputed `K = 8` nearest OKLab neighbors for each palette entry (SoA layout).
#[derive(Debug, Clone)]
pub(crate) struct NeighborTable3ch {
    idx: Vec<[u8; K]>,
    pl: Vec<[f32; K]>,
    pa: Vec<[f32; K]>,
    pb: Vec<[f32; K]>,
    vl: Vec<[f32; K]>,
    va: Vec<[f32; K]>,
    vb: Vec<[f32; K]>,
    v2: Vec<[f32; K]>,
    valid_mask: Vec<[f32; K]>,
}

impl NeighborTable3ch {
    pub(crate) fn build(palette: &Palette) -> Self {
        let skip_transparent = palette.transparent_index();
        let entries = palette.entries_oklab();
        let n = entries.len();
        let mut idx = vec![[0u8; K]; n];
        let mut pl = vec![[0.0f32; K]; n];
        let mut pa = vec![[0.0f32; K]; n];
        let mut pb = vec![[0.0f32; K]; n];
        let mut vl = vec![[0.0f32; K]; n];
        let mut va = vec![[0.0f32; K]; n];
        let mut vb = vec![[0.0f32; K]; n];
        let mut v2 = vec![[1.0f32; K]; n];
        let mut valid_mask = vec![[f32::INFINITY; K]; n];

        let mut tmp: Vec<(f32, u32)> = Vec::with_capacity(n);
        for (i, &p0) in entries.iter().enumerate() {
            if skip_transparent == Some(i as u8) {
                continue;
            }
            tmp.clear();
            for (j, &pj) in entries.iter().enumerate() {
                if i == j || skip_transparent == Some(j as u8) {
                    continue;
                }
                let d2 = p0.distance_sq(pj);
                if d2 > 1e-10 {
                    tmp.push((d2, j as u32));
                }
            }
            crate::simd::sort_f32_u32(&mut tmp);
            let m = tmp.len().min(K);
            for k in 0..m {
                let (d2, j_u32) = tmp[k];
                let j = j_u32 as u8;
                let pj = entries[j as usize];
                idx[i][k] = j;
                pl[i][k] = pj.l;
                pa[i][k] = pj.a;
                pb[i][k] = pj.b;
                vl[i][k] = pj.l - p0.l;
                va[i][k] = pj.a - p0.a;
                vb[i][k] = pj.b - p0.b;
                v2[i][k] = d2;
                valid_mask[i][k] = 0.0;
            }
        }
        Self {
            idx,
            pl,
            pa,
            pb,
            vl,
            va,
            vb,
            v2,
            valid_mask,
        }
    }
}

/// Evaluate all `K = 8` precomputed neighbors in one `f32x8` SIMD pass to pick
/// the minimum-cost partner `(best_c1, best_t1, best_k1)` with variance penalty
/// `lambda_var` and salt guard `max_d1`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn select_best_partner_simd<T: F32x8Convert>(
    token: T,
    nbrs: &NeighborTable3ch,
    entries: &[OKLab],
    orig: OKLab,
    p0: OKLab,
    ci: usize,
    e0_l: f32,
    e0_a: f32,
    e0_b: f32,
    d0: f32,
    max_d1: f32,
    lambda_var: f32,
    inv_one_minus_lam: f32,
) -> (u8, f32, usize) {
    let vl = f32x8::from_array_t(token, nbrs.vl[ci]);
    let va = f32x8::from_array_t(token, nbrs.va[ci]);
    let vb = f32x8::from_array_t(token, nbrs.vb[ci]);
    let v2 = f32x8::from_array_t(token, nbrs.v2[ci]);
    let pad = f32x8::from_array_t(token, nbrs.valid_mask[ci]);

    let el = f32x8::splat_t(token, e0_l);
    let ea = f32x8::splat_t(token, e0_a);
    let eb = f32x8::splat_t(token, e0_b);
    let d0_v = f32x8::splat_t(token, d0);
    let two = f32x8::splat_t(token, 2.0);
    let lam = f32x8::splat_t(token, lambda_var);
    let one_m_lam = f32x8::splat_t(token, 1.0 - lambda_var);
    let inv_oml = f32x8::splat_t(token, inv_one_minus_lam);
    let half = f32x8::splat_t(token, 0.5);
    let zero = f32x8::splat_t(token, 0.0);

    // dot = e0 · v
    let dot = el * vl + ea * va + eb * vb;
    // d1 = ||orig - c1||^2 = d0 - 2*dot + v2
    let d1 = d0_v - two * dot + v2;
    // num = 2*dot - lambda * v2
    let lam_v2 = lam * v2;
    let num = two * dot - lam_v2;
    // t = clamp(num / (2*(1 - lambda)*v2), 0.0, 0.5)
    let t = (num * inv_oml / v2).max(zero).min(half);
    // cost = d0 + (lambda*v2 - 2*dot)*t + (1 - lambda)*v2*t^2 + pad
    let cost = d0_v + (lam_v2 - two * dot) * t + one_m_lam * v2 * t * t + pad;

    let max_d1_v = f32x8::splat_t(token, max_d1);
    let mut cand_mask = (num.simd_gt(zero) & d1.simd_le(max_d1_v) & cost.simd_lt(d0_v))
        .bitcast_to_i32()
        .bitmask();
    if cand_mask == 0 {
        return (ci as u8, 0.0, usize::MAX);
    }

    let costs = cost.to_array();
    let ts = t.to_array();
    let idxs = nbrs.idx[ci];

    let mut best_cost = d0;
    let mut best_c1 = ci as u8;
    let mut best_t = 0.0f32;
    let mut best_k = usize::MAX;

    let large_palette = entries.len() > 16;
    while cand_mask != 0 {
        let k = cand_mask.trailing_zeros() as usize;
        cand_mask &= cand_mask - 1;
        if costs[k] < best_cost
            && !is_disallowed_partner_color(orig, p0, entries[idxs[k] as usize], d0, large_palette)
        {
            best_cost = costs[k];
            best_c1 = idxs[k];
            best_t = ts[k];
            best_k = k;
        }
    }

    (best_c1, best_t, best_k)
}

/// Project a single non-transparent 3-channel pixel `(x, y)` onto 2 (`THREE_COL = false`)
/// or 3 (`THREE_COL = true`) palette neighbors using aperiodic blue noise.
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn project_pixel_3ch<T: F32x8Convert, const THREE_COL: bool>(
    token: T,
    x: usize,
    y: usize,
    orig: OKLab,
    c0: u8,
    d0: f32,
    entries: &[OKLab],
    nbrs: &NeighborTable3ch,
    dither_strength: f32,
) -> u8 {
    let strength = dither_strength.clamp(0.0, 1.0);
    if d0 < 1e-7 || strength <= 0.0 {
        return c0;
    }

    let lambda_var: f32 = if THREE_COL { 0.18 } else { 0.25 };
    let inv_one_minus_lam = 0.5 / (1.0 - lambda_var);
    let floor_sq: f32 = if THREE_COL {
        0.058 * 0.058
    } else {
        0.055 * 0.055
    };

    let ci = c0 as usize;
    let p0 = entries[ci];
    let e0_l = orig.l - p0.l;
    let e0_a = orig.a - p0.a;
    let e0_b = orig.b - p0.b;
    let max_d1 = (d0 * 4.0).max(floor_sq);

    let (best_c1, raw_t1, best_k1) = select_best_partner_simd(
        token,
        nbrs,
        entries,
        orig,
        p0,
        ci,
        e0_l,
        e0_a,
        e0_b,
        d0,
        max_d1,
        lambda_var,
        inv_one_minus_lam,
    );

    if best_c1 == c0 {
        return c0;
    }

    let p1 = entries[best_c1 as usize];
    let k0 = OrderKey::of_3ch(p0, c0);
    let k1 = OrderKey::of_3ch(p1, best_c1);

    if !THREE_COL {
        let u = blue_noise::aperiodic_u01(x, y);
        return pick_two_ordered(u, c0, k0, best_c1, k1, raw_t1 * strength);
    }

    let ml = p0.l + raw_t1 * (p1.l - p0.l);
    let ma = p0.a + raw_t1 * (p1.a - p0.a);
    let mb = p0.b + raw_t1 * (p1.b - p0.b);
    let rl = orig.l - ml;
    let ra = orig.a - ma;
    let rb = orig.b - mb;
    let r2 = rl * rl + ra * ra + rb * rb;

    let mut best_c2 = c0;
    let mut raw_t2 = 0.0f32;
    if r2 > 0.15 * d0 {
        let pl = f32x8::from_array_t(token, nbrs.pl[ci]);
        let pa = f32x8::from_array_t(token, nbrs.pa[ci]);
        let pb = f32x8::from_array_t(token, nbrs.pb[ci]);
        let pad = f32x8::from_array_t(token, nbrs.valid_mask[ci]);

        let ol_v = f32x8::splat_t(token, orig.l);
        let oa_v = f32x8::splat_t(token, orig.a);
        let ob_v = f32x8::splat_t(token, orig.b);
        let dl2 = ol_v - pl;
        let da2 = oa_v - pa;
        let db2 = ob_v - pb;
        let d2 = dl2 * dl2 + da2 * da2 + db2 * db2;

        let ul = pl - f32x8::splat_t(token, ml);
        let ua = pa - f32x8::splat_t(token, ma);
        let ub = pb - f32x8::splat_t(token, mb);
        let dot2 = f32x8::splat_t(token, rl) * ul
            + f32x8::splat_t(token, ra) * ua
            + f32x8::splat_t(token, rb) * ub;
        let u2 = ul * ul + ua * ua + ub * ub;

        let zero = f32x8::splat_t(token, 0.0);
        let two = f32x8::splat_t(token, 2.0);
        let lam = f32x8::splat_t(token, lambda_var);
        let one_m_lam = f32x8::splat_t(token, 1.0 - lambda_var);
        let inv_oml = f32x8::splat_t(token, inv_one_minus_lam);
        let r2_v = f32x8::splat_t(token, r2);

        let lam_u2 = lam * u2;
        let num = two * dot2 - lam_u2;
        let t2 = (num * inv_oml / u2).min(f32x8::splat_t(token, 0.4));
        let cost2 = r2_v + (lam_u2 - two * dot2) * t2 + one_m_lam * u2 * t2 * t2 + pad;

        let mut cand_mask = (d2.simd_le(f32x8::splat_t(token, max_d1))
            & dot2.simd_gt(zero)
            & u2.simd_ge(f32x8::splat_t(token, 1e-10))
            & num.simd_gt(zero)
            & cost2.simd_lt(r2_v))
        .bitcast_to_i32()
        .bitmask();
        cand_mask &= !(1u32 << best_k1);

        if cand_mask != 0 {
            let costs2 = cost2.to_array();
            let ts2 = t2.to_array();
            let n_idx = nbrs.idx[ci];
            let mut best_cost2 = r2;
            let large_palette = entries.len() > 16;
            while cand_mask != 0 {
                let k = cand_mask.trailing_zeros() as usize;
                cand_mask &= cand_mask - 1;
                let c2_idx = n_idx[k];
                if costs2[k] < best_cost2
                    && !is_disallowed_partner_color(
                        orig,
                        p0,
                        entries[c2_idx as usize],
                        d0,
                        large_palette,
                    )
                {
                    best_cost2 = costs2[k];
                    best_c2 = c2_idx;
                    raw_t2 = ts2[k];
                }
            }
        }
    }

    let u = blue_noise::aperiodic_u01(x, y);
    let t1 = raw_t1 * strength;
    let t2 = raw_t2 * strength;
    if t2 <= 0.0 || best_c2 == c0 || best_c2 == best_c1 {
        pick_two_ordered(u, c0, k0, best_c1, k1, t1)
    } else {
        let k2 = OrderKey::of_3ch(entries[best_c2 as usize], best_c2);
        pick_three_ordered(u, c0, k0, best_c1, k1, best_c2, k2, t1, t2)
    }
}

/// Apply horizontal run-length bias for an ordered-dithered 3-channel pixel.
#[inline(always)]
pub(crate) fn apply_ordered_run_bias_3ch(
    orig: OKLab,
    best: u8,
    prev_index: Option<u8>,
    skip_transparent: Option<u8>,
    entries: &[OKLab],
    run_bias: f32,
    weight: f32,
) -> u8 {
    if run_bias > 0.0
        && let Some(prev) = prev_index
        && Some(prev) != skip_transparent
    {
        let best_dist = orig.distance_sq(entries[best as usize]);
        let prev_dist = orig.distance_sq(entries[prev as usize]);
        let threshold = run_bias * best_dist * 2.0 * (1.1 - weight);
        if prev_dist < best_dist + threshold {
            return prev;
        }
    }
    best
}

/// SIMD-accelerated 3-channel (RGB or binary-alpha RGBA) aperiodic blue-noise
/// adaptive ordered dithering (`THREE_COL = false`: `OrderedFast` / Proj2-K8;
/// `THREE_COL = true`: `OrderedAdaptive` / Proj3-K8).
pub(crate) fn dither_image_proj_ordered<
    P: Pixel3ch + crate::simd::SrgbPixel,
    const THREE_COL: bool,
>(
    pixels: &[P],
    params: &DitherParams<'_>,
    mpe_acc: Option<&mut MpeAccumulator>,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<u8>> {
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

    // Always exclude palette.transparent_index() from neighbor tables even for
    // opaque RGB input so remapping RGB frames onto an RGBA palette never picks
    // the transparent slot as a dither partner.
    let nbrs = NeighborTable3ch::build(params.palette);
    let mut indices = vec![0u8; pixels.len()];

    archmage::attuned!(
        dither_proj_3ch_tier(
            pixels,
            labs,
            &nbrs,
            &mut indices,
            params,
            THREE_COL,
            mpe_acc,
            stop
        ),
        [_v3, _neon, _wasm128, _scalar]
    )?;

    Ok(indices)
}

#[allow(clippy::too_many_arguments)]
#[archmage::attune(_*_t)]
fn dither_proj_3ch_tier<P: Pixel3ch + crate::simd::SrgbPixel>(
    token: Token,
    pixels: &[P],
    labs: &[OKLab],
    nbrs: &NeighborTable3ch,
    indices: &mut [u8],
    params: &DitherParams<'_>,
    three_col: bool,
    mpe_acc: Option<&mut MpeAccumulator>,
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    if three_col {
        dither_proj_3ch_rows::<_, P, true>(
            token, pixels, labs, nbrs, indices, params, mpe_acc, stop,
        )
    } else {
        dither_proj_3ch_rows::<_, P, false>(
            token, pixels, labs, nbrs, indices, params, mpe_acc, stop,
        )
    }
}

#[allow(clippy::too_many_arguments, unused_mut)]
#[inline(always)]
fn dither_proj_3ch_rows<T: F32x8Convert, P: Pixel3ch, const THREE_COL: bool>(
    token: T,
    pixels: &[P],
    labs: &[OKLab],
    nbrs: &NeighborTable3ch,
    indices: &mut [u8],
    params: &DitherParams<'_>,
    mut mpe_acc: Option<&mut MpeAccumulator>,
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    let DitherParams {
        width,
        height,
        weights,
        palette,
        run_priority,
        dither_strength,
        ..
    } = *params;
    if width == 0 || height == 0 {
        return Ok(());
    }
    let transparent_index = palette.transparent_index();
    let transparent_idx = transparent_index.unwrap_or(0);
    let entries = palette.entries_oklab();
    let has_cache = palette.has_nn_cache();
    let run_bias = run_priority.bias();

    let mut edge_ring = EdgeSpanRing::new(labs, width, height);
    let mut poll = RowPoll::new(width, stop);
    for y in 0..height {
        poll.check(y, stop)?;
        if dither_strength > 0.0 {
            edge_ring.prepare_row(token, labs, y);
        }
        let row_start = y * width;
        let mut prev_index: Option<u8> = None;

        for x in 0..width {
            RowPoll::check_step(x, stop)?;
            let idx = row_start + x;
            let p = pixels[idx];

            if p.is_transparent() {
                indices[idx] = transparent_idx;
                prev_index = Some(transparent_idx);
                continue;
            }

            let orig = labs[idx];
            let (c0, d0) = if has_cache {
                let (r, g, b) = p.rgb();
                let seed = palette.nearest_cached(r, g, b);
                crate::simd::nearest_exact_seeded_with_dist_simd(token, palette, orig, seed)
            } else {
                let c = crate::simd::palette_nearest_with_token(token, palette.simd_layout(), orig);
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
            let chosen = apply_ordered_run_bias_3ch(
                orig,
                best,
                prev_index,
                transparent_index,
                entries,
                run_bias,
                weights[idx],
            );

            indices[idx] = chosen;
            prev_index = Some(chosen);

            if let Some(acc) = mpe_acc.as_deref_mut() {
                acc.accumulate_xy(x, y, orig, entries[chosen as usize], weights[idx]);
            }
        }
    }

    Ok(())
}

/// Precomputed `K = 8` nearest 4D OKLabA neighbors per palette entry,
/// split into general neighbors (any non-transparent entry) and opaque-only
/// neighbors (`a == 255`, used when `require_opaque == true`).
#[derive(Debug, Clone)]
pub(crate) struct NeighborTableAlpha {
    idx_all: Vec<[u8; K]>,
    count_all: Vec<usize>,
    idx_opaque: Vec<[u8; K]>,
    count_opaque: Vec<usize>,
}

impl NeighborTableAlpha {
    pub(crate) fn build(palette: &Palette) -> Self {
        let entries = palette.entries_oklab();
        let entries_rgba = palette.entries_rgba();
        let n = entries.len();
        let mut idx_all = vec![[0u8; K]; n];
        let mut count_all = vec![0usize; n];
        let mut idx_opaque = vec![[0u8; K]; n];
        let mut count_opaque = vec![0usize; n];
        let mut tmp_all: Vec<(f32, u32)> = Vec::with_capacity(n);
        let mut tmp_op: Vec<(f32, u32)> = Vec::with_capacity(n);

        for i in 0..n {
            if entries_rgba[i][3] == 0 {
                continue;
            }
            let p0 = entries[i].with_alpha(entries_rgba[i][3] as f32 / 255.0);
            tmp_all.clear();
            tmp_op.clear();
            for j in 0..n {
                if i == j || entries_rgba[j][3] == 0 {
                    continue;
                }
                let pj = entries[j].with_alpha(entries_rgba[j][3] as f32 / 255.0);
                let d2 = p0.distance_sq(pj);
                if d2 > 1e-10 {
                    tmp_all.push((d2, j as u32));
                    if entries_rgba[j][3] == 255 {
                        tmp_op.push((d2, j as u32));
                    }
                }
            }
            crate::simd::sort_f32_u32(&mut tmp_all);
            let ma = tmp_all.len().min(K);
            count_all[i] = ma;
            for (k, &(_, j)) in tmp_all.iter().take(ma).enumerate() {
                idx_all[i][k] = j as u8;
            }
            crate::simd::sort_f32_u32(&mut tmp_op);
            let mo = tmp_op.len().min(K);
            count_opaque[i] = mo;
            for (k, &(_, j)) in tmp_op.iter().take(mo).enumerate() {
                idx_opaque[i][k] = j as u8;
            }
        }
        Self {
            idx_all,
            count_all,
            idx_opaque,
            count_opaque,
        }
    }
}

/// Evaluate partner `(best_c1, raw_t1, best_k1, best_cost)` in a single
/// consistent weighted 4D metric `w_c = (orig_a + a0) * 0.5`.
///
/// Exposed `pub(crate)` for unit-testing non-negative costs at low alpha.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn select_best_partner_alpha(
    orig: OKLab,
    orig_a: f32,
    c0: u8,
    p0: OKLab,
    a0: f32,
    w_c: f32,
    d0: f32,
    max_d1: f32,
    lambda_var: f32,
    inv_one_minus_lam: f32,
    n_idx: &[u8; K],
    m: usize,
    entries: &[OKLab],
    entries_rgba: &[[u8; 4]],
) -> (u8, f32, usize, f32) {
    let e0_l = orig.l - p0.l;
    let e0_a = orig.a - p0.a;
    let e0_b = orig.b - p0.b;
    let e0_al = orig_a - a0;

    let mut best_cost = d0;
    let mut best_c1 = c0;
    let mut best_t1 = 0.0f32;
    let mut best_k1 = usize::MAX;

    for (k, &c1_idx) in n_idx.iter().enumerate().take(m) {
        let pi = entries[c1_idx as usize];
        let ai = entries_rgba[c1_idx as usize][3] as f32 / 255.0;
        let d1 = wnorm4_sq(
            w_c,
            orig.l - pi.l,
            orig.a - pi.a,
            orig.b - pi.b,
            orig_a - ai,
        );
        if d1 > max_d1 || is_disallowed_partner_color(orig, p0, pi, d0, entries.len() > 16) {
            continue;
        }
        let vl = pi.l - p0.l;
        let va = pi.a - p0.a;
        let vb = pi.b - p0.b;
        let val = ai - a0;
        let dot = wdot4(w_c, e0_l, e0_a, e0_b, e0_al, vl, va, vb, val);
        if dot <= 0.0 {
            continue;
        }
        let v2 = wnorm4_sq(w_c, vl, va, vb, val);
        if v2 < 1e-10 {
            continue;
        }
        let num = 2.0 * dot - lambda_var * v2;
        if num <= 0.0 {
            continue;
        }
        let t = (num * inv_one_minus_lam / v2).min(0.5);
        let cost = d0 + (lambda_var * v2 - 2.0 * dot) * t + (1.0 - lambda_var) * v2 * t * t;
        if cost < best_cost {
            best_cost = cost;
            best_c1 = c1_idx;
            best_t1 = t;
            best_k1 = k;
        }
    }

    (best_c1, best_t1, best_k1, best_cost)
}

/// Project a single non-transparent full-alpha RGBA pixel `(x, y)` onto 2
/// (`THREE_COL = false`) or 3 (`THREE_COL = true`) palette neighbors using a
/// consistent alpha-weighted 4D metric and aperiodic blue noise.
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn project_pixel_rgba_alpha<const THREE_COL: bool>(
    x: usize,
    y: usize,
    orig: OKLab,
    orig_a: f32,
    req_opaque: bool,
    c0: u8,
    entries: &[OKLab],
    entries_rgba: &[[u8; 4]],
    nbrs: &NeighborTableAlpha,
    dither_strength: f32,
) -> u8 {
    let strength = dither_strength.clamp(0.0, 1.0);
    let p0 = entries[c0 as usize];
    let a0_u8 = entries_rgba[c0 as usize][3];
    let a0 = a0_u8 as f32 / 255.0;
    let w_c = 0.5 * (orig_a + a0);
    let d0 = wnorm4_sq(
        w_c,
        orig.l - p0.l,
        orig.a - p0.a,
        orig.b - p0.b,
        orig_a - a0,
    );
    if d0 < 1e-7 || strength <= 0.0 {
        return c0;
    }

    let lambda_var: f32 = if THREE_COL { 0.18 } else { 0.25 };
    let inv_one_minus_lam = 0.5 / (1.0 - lambda_var);
    let floor_sq: f32 = if THREE_COL {
        0.058 * 0.058
    } else {
        0.055 * 0.055
    };

    let ci = c0 as usize;
    let (n_idx, m) = if req_opaque {
        (&nbrs.idx_opaque[ci], nbrs.count_opaque[ci])
    } else {
        (&nbrs.idx_all[ci], nbrs.count_all[ci])
    };
    let max_d1 = (d0 * 4.0).max(floor_sq);

    let (best_c1, raw_t1, best_k1, _) = select_best_partner_alpha(
        orig,
        orig_a,
        c0,
        p0,
        a0,
        w_c,
        d0,
        max_d1,
        lambda_var,
        inv_one_minus_lam,
        n_idx,
        m,
        entries,
        entries_rgba,
    );

    if best_c1 == c0 {
        return c0;
    }

    let p1 = entries[best_c1 as usize];
    let a1_u8 = entries_rgba[best_c1 as usize][3];
    let k0 = OrderKey::of_alpha(p0, a0_u8, c0);
    let k1 = OrderKey::of_alpha(p1, a1_u8, best_c1);

    if !THREE_COL {
        let u = blue_noise::aperiodic_u01(x, y);
        return pick_two_ordered(u, c0, k0, best_c1, k1, raw_t1 * strength);
    }

    let a1 = a1_u8 as f32 / 255.0;
    let ml = p0.l + raw_t1 * (p1.l - p0.l);
    let ma = p0.a + raw_t1 * (p1.a - p0.a);
    let mb = p0.b + raw_t1 * (p1.b - p0.b);
    let mal = a0 + raw_t1 * (a1 - a0);
    let rl = orig.l - ml;
    let ra = orig.a - ma;
    let rb = orig.b - mb;
    let ral = orig_a - mal;
    let r2 = wnorm4_sq(w_c, rl, ra, rb, ral);

    let mut best_c2 = c0;
    let mut raw_t2 = 0.0f32;
    if r2 > 0.15 * d0 {
        let mut best_cost2 = r2;
        for (k, &c2_idx) in n_idx.iter().enumerate().take(m) {
            if k == best_k1 {
                continue;
            }
            let p2 = entries[c2_idx as usize];
            let a2 = entries_rgba[c2_idx as usize][3] as f32 / 255.0;
            let d2 = wnorm4_sq(
                w_c,
                orig.l - p2.l,
                orig.a - p2.a,
                orig.b - p2.b,
                orig_a - a2,
            );
            if d2 > max_d1 || is_disallowed_partner_color(orig, p0, p2, d0, entries.len() > 16) {
                continue;
            }
            let ul = p2.l - ml;
            let ua = p2.a - ma;
            let ub = p2.b - mb;
            let ual = a2 - mal;
            let dot2 = wdot4(w_c, rl, ra, rb, ral, ul, ua, ub, ual);
            if dot2 <= 0.0 {
                continue;
            }
            let u2 = wnorm4_sq(w_c, ul, ua, ub, ual);
            if u2 < 1e-10 {
                continue;
            }
            let num = 2.0 * dot2 - lambda_var * u2;
            if num <= 0.0 {
                continue;
            }
            let t2 = (num * inv_one_minus_lam / u2).min(0.4);
            let cost2 =
                r2 + (lambda_var * u2 - 2.0 * dot2) * t2 + (1.0 - lambda_var) * u2 * t2 * t2;
            if cost2 < best_cost2 {
                best_cost2 = cost2;
                best_c2 = c2_idx;
                raw_t2 = t2;
            }
        }
    }

    let u = blue_noise::aperiodic_u01(x, y);
    let t1 = raw_t1 * strength;
    let t2 = raw_t2 * strength;
    if t2 <= 0.0 || best_c2 == c0 || best_c2 == best_c1 {
        pick_two_ordered(u, c0, k0, best_c1, k1, t1)
    } else {
        let k2 = OrderKey::of_alpha(
            entries[best_c2 as usize],
            entries_rgba[best_c2 as usize][3],
            best_c2,
        );
        pick_three_ordered(u, c0, k0, best_c1, k1, best_c2, k2, t1, t2)
    }
}

/// Apply horizontal run-length bias for an ordered-dithered full-alpha RGBA pixel.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_ordered_run_bias_rgba_alpha(
    q: OKLabA,
    req_opaque: bool,
    best: u8,
    prev_index: Option<u8>,
    transparent_index: Option<u8>,
    entries: &[OKLab],
    entries_rgba: &[[u8; 4]],
    run_bias: f32,
    weight: f32,
) -> u8 {
    if run_bias > 0.0
        && let Some(prev) = prev_index
        && Some(prev) != transparent_index
    {
        let pa_u8 = entries_rgba[prev as usize][3];
        if pa_u8 > 0 && (!req_opaque || pa_u8 == 255) {
            let best_a = entries_rgba[best as usize][3] as f32 / 255.0;
            let best_dist = q.distance_sq(entries[best as usize].with_alpha(best_a));
            let prev_dist = q.distance_sq(entries[prev as usize].with_alpha(pa_u8 as f32 / 255.0));
            let threshold = run_bias * best_dist * 2.0 * (1.1 - weight);
            if prev_dist < best_dist + threshold {
                return prev;
            }
        }
    }
    best
}

/// Full-alpha RGBA aperiodic blue-noise adaptive ordered dithering in 4D OKLabA.
///
/// Preserves `a == 0` (transparent index) and `a == 255` (opaque-only palette
/// entries) invariants while mixing 2 (`THREE_COL = false`) or 3
/// (`THREE_COL = true`) palette neighbors via variance-penalized projection.
pub(crate) fn dither_image_rgba_alpha_proj_ordered<const THREE_COL: bool>(
    pixels: &[crate::packed::Rgba8],
    params: &DitherParams<'_>,
    mpe_acc: Option<&mut MpeAccumulator>,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<u8>> {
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
    let nbrs = NeighborTableAlpha::build(params.palette);
    let mut indices = vec![0u8; pixels.len()];

    archmage::attuned!(
        dither_proj_rgba_alpha_tier(
            pixels,
            labs,
            &pal_alpha,
            &nbrs,
            &mut indices,
            params,
            THREE_COL,
            mpe_acc,
            stop
        ),
        [_v3, _neon, _wasm128, _scalar]
    )?;

    Ok(indices)
}

#[allow(clippy::too_many_arguments)]
#[archmage::attune(_*_t)]
fn dither_proj_rgba_alpha_tier(
    token: Token,
    pixels: &[crate::packed::Rgba8],
    labs: &[OKLab],
    pal_alpha: &crate::simd::PaletteSimdAlpha,
    nbrs: &NeighborTableAlpha,
    indices: &mut [u8],
    params: &DitherParams<'_>,
    three_col: bool,
    mpe_acc: Option<&mut MpeAccumulator>,
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    if three_col {
        dither_proj_rgba_alpha_rows::<_, true>(
            token, pixels, labs, pal_alpha, nbrs, indices, params, mpe_acc, stop,
        )
    } else {
        dither_proj_rgba_alpha_rows::<_, false>(
            token, pixels, labs, pal_alpha, nbrs, indices, params, mpe_acc, stop,
        )
    }
}

#[allow(clippy::too_many_arguments, unused_mut)]
#[inline(always)]
fn dither_proj_rgba_alpha_rows<T: F32x8Convert, const THREE_COL: bool>(
    token: T,
    pixels: &[crate::packed::Rgba8],
    labs: &[OKLab],
    pal_alpha: &crate::simd::PaletteSimdAlpha,
    nbrs: &NeighborTableAlpha,
    indices: &mut [u8],
    params: &DitherParams<'_>,
    mut mpe_acc: Option<&mut MpeAccumulator>,
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    let DitherParams {
        width,
        height,
        weights,
        palette,
        run_priority,
        dither_strength,
        ..
    } = *params;
    if width == 0 || height == 0 {
        return Ok(());
    }
    let transparent_index = palette.transparent_index();
    let transparent_idx = transparent_index.unwrap_or(0);
    let entries = palette.entries_oklab();
    let entries_rgba = palette.entries_rgba();
    let run_bias = run_priority.bias();

    let mut edge_ring = EdgeSpanRing::new(labs, width, height);
    let mut poll = RowPoll::new(width, stop);
    for y in 0..height {
        poll.check(y, stop)?;
        if dither_strength > 0.0 {
            edge_ring.prepare_row(token, labs, y);
        }
        let row_start = y * width;
        let mut prev_index: Option<u8> = None;

        for x in 0..width {
            RowPoll::check_step(x, stop)?;
            let idx = row_start + x;
            let pa = pixels[idx].a;

            if pa == 0 {
                indices[idx] = transparent_idx;
                prev_index = Some(transparent_idx);
                continue;
            }

            let orig = labs[idx];
            let req_opaque = pa == 255;
            let orig_a = pa as f32 / 255.0;
            let q = orig.with_alpha(orig_a);

            let c0 = crate::simd::nearest_alpha_for_pixel_simd(
                token, pal_alpha, orig, orig_a, req_opaque,
            );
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
            let chosen = apply_ordered_run_bias_rgba_alpha(
                q,
                req_opaque,
                best,
                prev_index,
                transparent_index,
                entries,
                entries_rgba,
                run_bias,
                weights[idx],
            );

            indices[idx] = chosen;
            prev_index = Some(chosen);

            if let Some(acc) = mpe_acc.as_deref_mut() {
                acc.accumulate_xy(x, y, orig, entries[chosen as usize], weights[idx]);
            }
        }
    }

    Ok(())
}
