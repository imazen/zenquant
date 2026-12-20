//! SIMD-accelerated batch operations for color conversion and palette search.
//!
//! Uses archmage for runtime CPU dispatch (AVX2+FMA on x86_64, NEON on aarch64,
//! scalar fallback everywhere else) and magetypes for portable SIMD abstractions.

extern crate alloc;
use alloc::vec;
use alloc::vec::Vec;

use archmage::incant;
use magemath::{SimdMath, cbrtf::CbrtfOptions};
use magetypes::simd::backends::F32x8Convert;
use magetypes::simd::generic::f32x8;

use crate::oklab::OKLab;

// The LMS rows use nonnegative coefficients summing to about one. An
// 8-bit sRGB LUT value is either zero or normal, so no subnormals enter.
const OKLAB_ROOT: CbrtfOptions = CbrtfOptions::new()
    .input_range(0.0, 1.01)
    .reject_subnormals()
    .assume_in_bounds()
    .caller();

#[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
fn relaxed_madd_fuses(token: archmage::Wasm128Token) -> bool {
    use archmage::{SimdToken, Wasm128RelaxedToken};
    use core::{
        hint::black_box,
        sync::atomic::{AtomicU8, Ordering},
    };
    use magetypes::simd::generic::f32x4;

    // The engine's rounding choice is fixed per operator. Check admission
    // outside the loops, including when testable dispatch disables the token.
    // 0 = untested, 1 = rounds twice, 2 = fuses.
    static FUSION: AtomicU8 = AtomicU8::new(0);
    if Wasm128RelaxedToken::summon().is_none() {
        return false;
    }
    match FUSION.load(Ordering::Relaxed) {
        0 => {
            // (1 + 2^-12)^2 - (1 + 2^-11) is 2^-24 if fused, 0 otherwise.
            let x = f32x4::splat_t(token, black_box(1.0 + 1.0 / 4096.0));
            let c = f32x4::splat_t(token, black_box(-(1.0 + 1.0 / 2048.0)));
            let fused = x.mul_add_relaxed(x, c).to_array()[0] == 1.0 / 16_777_216.0;
            FUSION.store(if fused { 2 } else { 1 }, Ordering::Relaxed);
            fused
        }
        state => state == 2,
    }
}

#[inline(always)]
fn fused_madd<T: F32x8Convert, const RELAXED_FUSES: bool>(
    a: f32x8<T>,
    b: f32x8<T>,
    c: f32x8<T>,
) -> f32x8<T> {
    #[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
    if RELAXED_FUSES {
        return a.mul_add_relaxed(b, c);
    }
    a.mul_add_fused(b, c)
}

// ============================================================================
// Batch sRGB → OKLab conversion
// ============================================================================

/// Pixel input trait for unified RGB/RGBA batch sRGB→OKLab conversion.
trait SrgbPixel {
    fn rgb(&self) -> (u8, u8, u8);
}

impl SrgbPixel for rgb::RGB<u8> {
    #[inline(always)]
    fn rgb(&self) -> (u8, u8, u8) {
        (self.r, self.g, self.b)
    }
}

impl SrgbPixel for rgb::RGBA<u8> {
    #[inline(always)]
    fn rgb(&self) -> (u8, u8, u8) {
        (self.r, self.g, self.b)
    }
}

/// Output slot trait for unified `[f32; 3]` / `OKLab` batch writes.
trait LabSlot {
    fn from_lab(l: f32, a: f32, b: f32) -> Self;
}

impl LabSlot for [f32; 3] {
    #[inline(always)]
    fn from_lab(l: f32, a: f32, b: f32) -> Self {
        [l, a, b]
    }
}

impl LabSlot for OKLab {
    #[inline(always)]
    fn from_lab(l: f32, a: f32, b: f32) -> Self {
        OKLab::new(l, a, b)
    }
}

/// Convert a slice of sRGB pixels to OKLab, writing `[L, a, b]` triples.
///
/// Uses batches of eight lanes, including the padded tail, with one rounding
/// per multiply-add on every backend.
pub(crate) fn batch_srgb_to_oklab(pixels: &[rgb::RGB<u8>], out: &mut [[f32; 3]]) {
    assert_eq!(pixels.len(), out.len());
    incant!(
        batch_srgb_to_oklab_dispatch(pixels, out),
        [v3, neon, wasm128, scalar]
    );
}

/// Batch conversion for the fast dither path shares the same OKLab kernel.
pub(crate) fn batch_srgb_to_oklab_fast(pixels: &[rgb::RGB<u8>], out: &mut [[f32; 3]]) {
    batch_srgb_to_oklab(pixels, out);
}

/// Convert a slice of sRGB pixels directly to a `Vec<OKLab>` without an
/// intermediate `Vec<[f32; 3]>` copy.
pub(crate) fn batch_srgb_to_oklab_vec(pixels: &[rgb::RGB<u8>]) -> Vec<OKLab> {
    let mut out = vec![OKLab::new(0.0, 0.0, 0.0); pixels.len()];
    incant!(
        batch_srgb_to_oklab_dispatch(pixels, &mut out),
        [v3, neon, wasm128, scalar]
    );
    out
}

/// Convert a slice of sRGB RGBA pixels directly to a `Vec<OKLab>` (ignoring
/// alpha) without allocating an intermediate `Vec<RGB<u8>>` or `Vec<[f32; 3]>`.
pub(crate) fn batch_srgb_rgba_to_oklab_vec(pixels: &[rgb::RGBA<u8>]) -> Vec<OKLab> {
    let mut out = vec![OKLab::new(0.0, 0.0, 0.0); pixels.len()];
    incant!(
        batch_srgb_to_oklab_dispatch(pixels, &mut out),
        [v3, neon, wasm128, scalar]
    );
    out
}

/// Convert a slice of sRGB RGBA pixels to `[L, a, b]` triples without an
/// intermediate `Vec<RGB<u8>>`.
pub(crate) fn batch_srgb_rgba_to_oklab(pixels: &[rgb::RGBA<u8>], out: &mut [[f32; 3]]) {
    assert_eq!(pixels.len(), out.len());
    incant!(
        batch_srgb_to_oklab_dispatch(pixels, out),
        [v3, neon, wasm128, scalar]
    );
}

// --- Platform-specific entry points ---

#[cfg(target_arch = "x86_64")]
#[archmage::arcane]
fn batch_srgb_to_oklab_dispatch_v3<P: SrgbPixel, O: LabSlot>(
    token: archmage::X64V3Token,
    pixels: &[P],
    out: &mut [O],
) {
    batch_srgb_to_oklab_generic::<_, P, O, false>(token, pixels, out);
}

#[cfg(target_arch = "aarch64")]
#[archmage::arcane]
fn batch_srgb_to_oklab_dispatch_neon<P: SrgbPixel, O: LabSlot>(
    token: archmage::NeonToken,
    pixels: &[P],
    out: &mut [O],
) {
    batch_srgb_to_oklab_generic::<_, P, O, false>(token, pixels, out);
}

#[cfg(target_arch = "wasm32")]
#[archmage::arcane]
fn batch_srgb_to_oklab_dispatch_wasm128<P: SrgbPixel, O: LabSlot>(
    token: archmage::Wasm128Token,
    pixels: &[P],
    out: &mut [O],
) {
    #[cfg(target_feature = "relaxed-simd")]
    {
        if relaxed_madd_fuses(token) {
            batch_srgb_to_oklab_generic::<_, P, O, true>(token, pixels, out);
        } else {
            // The scalar backend uses software FMA without another probe.
            batch_srgb_to_oklab_dispatch_scalar(archmage::ScalarToken, pixels, out);
        }
    }
    #[cfg(not(target_feature = "relaxed-simd"))]
    batch_srgb_to_oklab_generic::<_, P, O, false>(token, pixels, out);
}

fn batch_srgb_to_oklab_dispatch_scalar<P: SrgbPixel, O: LabSlot>(
    token: archmage::ScalarToken,
    pixels: &[P],
    out: &mut [O],
) {
    batch_srgb_to_oklab_generic::<_, P, O, false>(token, pixels, out);
}

// --- Generic SIMD implementation ---

#[inline(always)]
fn batch_srgb_to_oklab_generic<
    T: F32x8Convert,
    P: SrgbPixel,
    O: LabSlot,
    const RELAXED_FUSES: bool,
>(
    token: T,
    pixels: &[P],
    out: &mut [O],
) {
    let chunks = pixels.len() / 8;
    let remainder = pixels.len() % 8;

    for c in 0..chunks {
        let base = c * 8;

        // Scalar LUT gather: 24 lookups into sRGB→linear table
        let mut lin_r = [0.0f32; 8];
        let mut lin_g = [0.0f32; 8];
        let mut lin_b = [0.0f32; 8];
        for i in 0..8 {
            let (r, g, b) = pixels[base + i].rgb();
            lin_r[i] = linear_srgb::default::srgb_u8_to_linear(r);
            lin_g[i] = linear_srgb::default::srgb_u8_to_linear(g);
            lin_b[i] = linear_srgb::default::srgb_u8_to_linear(b);
        }

        let (l_out, a_out, b_out) =
            srgb_to_oklab_8x::<_, RELAXED_FUSES>(token, lin_r, lin_g, lin_b);

        for i in 0..8 {
            out[base + i] = O::from_lab(l_out[i], a_out[i], b_out[i]);
        }
    }

    // Remainder: pad to 8 and run through SIMD to keep consistent precision
    if remainder > 0 {
        let base = chunks * 8;
        let mut lin_r = [0.0f32; 8];
        let mut lin_g = [0.0f32; 8];
        let mut lin_b = [0.0f32; 8];
        for i in 0..remainder {
            let (r, g, b) = pixels[base + i].rgb();
            lin_r[i] = linear_srgb::default::srgb_u8_to_linear(r);
            lin_g[i] = linear_srgb::default::srgb_u8_to_linear(g);
            lin_b[i] = linear_srgb::default::srgb_u8_to_linear(b);
        }
        let (l_out, a_out, b_out) =
            srgb_to_oklab_8x::<_, RELAXED_FUSES>(token, lin_r, lin_g, lin_b);
        for i in 0..remainder {
            out[base + i] = O::from_lab(l_out[i], a_out[i], b_out[i]);
        }
    }
}

/// SIMD OKLab conversion for 8 pixels at once.
///
/// Takes linearized R, G, B arrays (8 values each), returns L, a, b arrays.
/// Uses fused M1 and M2 matrices and the same cube-root graph on every backend.
#[inline(always)]
#[allow(clippy::excessive_precision)]
fn srgb_to_oklab_8x<T: F32x8Convert, const RELAXED_FUSES: bool>(
    token: T,
    lin_r: [f32; 8],
    lin_g: [f32; 8],
    lin_b: [f32; 8],
) -> ([f32; 8], [f32; 8], [f32; 8]) {
    let r = f32x8::from_array_t(token, lin_r);
    let g = f32x8::from_array_t(token, lin_g);
    let b = f32x8::from_array_t(token, lin_b);

    let dot = |x, y, z, a, b, c| {
        fused_madd::<_, RELAXED_FUSES>(
            f32x8::splat_t(token, a),
            x,
            fused_madd::<_, RELAXED_FUSES>(
                f32x8::splat_t(token, b),
                y,
                f32x8::splat_t(token, c) * z,
            ),
        )
    };
    let cube_root = |value: f32x8<T>| {
        #[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
        if RELAXED_FUSES {
            return value.cbrt::<{ OKLAB_ROOT.backend_dependent().bits() }>();
        }
        value.cbrt::<{ OKLAB_ROOT.bits() }>()
    };

    // Linear sRGB to LMS, then LMS^(1/3) to OKLab.
    let l = cube_root(dot(r, g, b, 0.4122214708, 0.5363325363, 0.0514459929));
    let m = cube_root(dot(r, g, b, 0.2119034982, 0.6806995451, 0.1073969566));
    let s = cube_root(dot(r, g, b, 0.0883024619, 0.2817188376, 0.6299787005));

    let ok_l = dot(l, m, s, 0.2104542553, 0.7936177850, -0.0040720468);
    let ok_a = dot(l, m, s, 1.9779984951, -2.4285922050, 0.4505937099);
    let ok_b = dot(l, m, s, 0.0259040371, 0.7827717662, -0.8086757660);

    (ok_l.to_array(), ok_a.to_array(), ok_b.to_array())
}

// ============================================================================
// PaletteSimd: AoSoA layout for SIMD nearest-neighbor search
// ============================================================================

/// Palette in AoSoA (Array of Structures of Arrays) layout for SIMD search.
///
/// Channels are split into groups of 8 for f32x8 processing. Unused lanes
/// and the transparent index (if any) are padded with `f32::INFINITY` so
/// they never win a nearest-neighbor comparison.
#[derive(Debug, Clone)]
pub(crate) struct PaletteSimd {
    l: Vec<[f32; 8]>,
    a: Vec<[f32; 8]>,
    b: Vec<[f32; 8]>,
    /// Kept for the invariant it documents, not read on the hot path: unused
    /// slots are `f32::INFINITY`-padded, so `palette_nearest_generic` cannot
    /// select one and does not need a bounds check against this.
    #[allow(dead_code)]
    num_entries: usize,
    start: usize, // 1 if transparent index present, else 0
}

impl PaletteSimd {
    /// Create an empty PaletteSimd (placeholder before real data is available).
    pub(crate) fn empty() -> Self {
        Self {
            l: Vec::new(),
            a: Vec::new(),
            b: Vec::new(),
            num_entries: 0,
            start: 0,
        }
    }

    /// Build from a palette's OKLab entries.
    pub(crate) fn from_palette(palette: &crate::palette::Palette) -> Self {
        let entries = palette.entries_oklab();
        let start = if palette.transparent_index().is_some() {
            1
        } else {
            0
        };
        let num_entries = entries.len();
        let num_groups = num_entries.saturating_sub(start).div_ceil(8);

        let mut l = vec![[f32::INFINITY; 8]; num_groups];
        let mut a = vec![[f32::INFINITY; 8]; num_groups];
        let mut b = vec![[f32::INFINITY; 8]; num_groups];

        for (i, entry) in entries[start..].iter().enumerate() {
            let group = i / 8;
            let lane = i % 8;
            l[group][lane] = entry.l;
            a[group][lane] = entry.a;
            b[group][lane] = entry.b;
        }

        Self {
            l,
            a,
            b,
            num_entries,
            start,
        }
    }

    /// Build from a raw slice of OKLab entries (e.g. centroids during k-means).
    pub(crate) fn from_oklab_slice(entries: &[OKLab], start: usize) -> Self {
        let num_entries = entries.len();
        let num_groups = num_entries.saturating_sub(start).div_ceil(8);

        let mut l = vec![[f32::INFINITY; 8]; num_groups];
        let mut a = vec![[f32::INFINITY; 8]; num_groups];
        let mut b = vec![[f32::INFINITY; 8]; num_groups];

        for (i, entry) in entries[start..].iter().enumerate() {
            let group = i / 8;
            let lane = i % 8;
            l[group][lane] = entry.l;
            a[group][lane] = entry.a;
            b[group][lane] = entry.b;
        }

        Self {
            l,
            a,
            b,
            num_entries,
            start,
        }
    }

    /// Find the nearest palette index to the given OKLab color.
    ///
    /// `_dev`-only: every production caller batches through
    /// [`nearest_batch`](Self::nearest_batch); the per-call dispatch remains
    /// for the `kernel_tiers` bench, which measures this exact call shape.
    #[cfg(any(feature = "_dev", test))]
    pub(crate) fn nearest(&self, color: OKLab) -> u8 {
        incant!(
            palette_nearest_dispatch(self, color),
            [v3, neon, wasm128, scalar]
        )
    }

    /// Fill `out[i]` with the nearest palette index to `labs[i]`.
    ///
    /// Resolves the tier once for the whole batch instead of re-dispatching
    /// inside [`nearest`](Self::nearest) at every pixel — identical kernel
    /// per element, identical results (each tier fn loops
    /// [`palette_nearest_generic`], and the aarch64
    /// [`NEON_MIN_PALETTE_ENTRIES`] gate depends only on `num_entries`).
    pub(crate) fn nearest_batch(&self, labs: &[OKLab], out: &mut [u8]) {
        assert_eq!(labs.len(), out.len());
        incant!(
            palette_nearest_batch_dispatch(self, labs, out),
            [v3, neon, wasm128, scalar]
        )
    }
}

// --- Platform-specific nearest entry points ---
// `_dev`-only: production dispatches once per batch via
// `palette_nearest_batch_dispatch_*`; these per-call entries back
// `PaletteSimd::nearest` for the `kernel_tiers` bench.

#[cfg(all(any(feature = "_dev", test), target_arch = "x86_64"))]
#[archmage::arcane]
fn palette_nearest_dispatch_v3(token: archmage::X64V3Token, pal: &PaletteSimd, color: OKLab) -> u8 {
    palette_nearest_generic::<_, false>(token, pal, color)
}

/// Smallest palette at which the NEON tier is measured to BEAT the scalar tier.
///
/// NEON is BASELINE on aarch64, so the "scalar" tier here is autovectorized
/// too — and for small palettes it is substantially FASTER, because this
/// kernel's per-call setup (building the broadcast colour vectors, the running
/// min/index state) is amortized over too few entries. Measured at 1 MP,
/// neon vs forced scalar, `benches/kernel_tiers.rs`:
///
/// | entries | neon    | scalar  | ratio |
/// |---------|---------|---------|-------|
/// |   8     | 18.3 ms | 11.8 ms | 0.64x |
/// |  16     | 20.8 ms | 12.0 ms | 0.58x |
/// |  32     | 23.7 ms | 17.0 ms | 0.72x |
/// |  64     | 29.7 ms | 26.6 ms | 0.90x |
/// |  96     | 34.8 ms | 33.1 ms | 0.95x |
/// | 104     | 35.8 ms | 34.8 ms | 0.97x |
/// | 112     | 36.7 ms | 42.2 ms | 1.15x |
/// | 128     | 39.0 ms | 50.6 ms | 1.30x |
/// | 256     | 60.7 ms | 76.0 ms | 1.25x |
///
/// The crossover sits between 104 and 112, so that is where this is set. Below
/// it the neon arm hands off to the same generic kernel with a scalar token —
/// identical code and identical lane structure (both are `f32x8`), so the
/// result is unchanged; only the backend differs.
///
/// This is aarch64-only. x86 is NOT gated, because its tier ratio has not been
/// measured on this host and AVX2 is genuinely wider than the scalar fallback
/// there rather than being the same baseline.
#[cfg(target_arch = "aarch64")]
const NEON_MIN_PALETTE_ENTRIES: usize = 112;

#[cfg(all(any(feature = "_dev", test), target_arch = "aarch64"))]
#[archmage::arcane]
fn palette_nearest_dispatch_neon(
    token: archmage::NeonToken,
    pal: &PaletteSimd,
    color: OKLab,
) -> u8 {
    if pal.num_entries < NEON_MIN_PALETTE_ENTRIES {
        return palette_nearest_generic::<_, false>(archmage::ScalarToken, pal, color);
    }
    palette_nearest_generic::<_, false>(token, pal, color)
}

#[cfg(all(any(feature = "_dev", test), target_arch = "wasm32"))]
#[archmage::arcane]
fn palette_nearest_dispatch_wasm128(
    token: archmage::Wasm128Token,
    pal: &PaletteSimd,
    color: OKLab,
) -> u8 {
    #[cfg(target_feature = "relaxed-simd")]
    {
        if relaxed_madd_fuses(token) {
            palette_nearest_generic::<_, true>(token, pal, color)
        } else {
            palette_nearest_dispatch_scalar(archmage::ScalarToken, pal, color)
        }
    }
    #[cfg(not(target_feature = "relaxed-simd"))]
    palette_nearest_generic::<_, false>(token, pal, color)
}

#[cfg(any(feature = "_dev", test))]
fn palette_nearest_dispatch_scalar(
    token: archmage::ScalarToken,
    pal: &PaletteSimd,
    color: OKLab,
) -> u8 {
    palette_nearest_generic::<_, false>(token, pal, color)
}

// --- Batch nearest entry points (one dispatch per batch) ---

#[cfg(target_arch = "x86_64")]
#[archmage::arcane]
fn palette_nearest_batch_dispatch_v3(
    token: archmage::X64V3Token,
    pal: &PaletteSimd,
    labs: &[OKLab],
    out: &mut [u8],
) {
    palette_nearest_batch::<_, false>(token, pal, labs, out);
}

#[cfg(target_arch = "aarch64")]
#[archmage::arcane]
fn palette_nearest_batch_dispatch_neon(
    token: archmage::NeonToken,
    pal: &PaletteSimd,
    labs: &[OKLab],
    out: &mut [u8],
) {
    if pal.num_entries < NEON_MIN_PALETTE_ENTRIES {
        palette_nearest_batch_dispatch_scalar(archmage::ScalarToken, pal, labs, out);
        return;
    }
    palette_nearest_batch::<_, false>(token, pal, labs, out);
}

#[cfg(target_arch = "wasm32")]
#[archmage::arcane]
fn palette_nearest_batch_dispatch_wasm128(
    token: archmage::Wasm128Token,
    pal: &PaletteSimd,
    labs: &[OKLab],
    out: &mut [u8],
) {
    #[cfg(target_feature = "relaxed-simd")]
    {
        if relaxed_madd_fuses(token) {
            palette_nearest_batch::<_, true>(token, pal, labs, out);
        } else {
            palette_nearest_batch_dispatch_scalar(archmage::ScalarToken, pal, labs, out);
        }
    }
    #[cfg(not(target_feature = "relaxed-simd"))]
    palette_nearest_batch::<_, false>(token, pal, labs, out);
}

fn palette_nearest_batch_dispatch_scalar(
    token: archmage::ScalarToken,
    pal: &PaletteSimd,
    labs: &[OKLab],
    out: &mut [u8],
) {
    palette_nearest_batch::<_, false>(token, pal, labs, out);
}

#[inline(always)]
fn palette_nearest_batch<T: F32x8Convert, const RELAXED_FUSES: bool>(
    token: T,
    pal: &PaletteSimd,
    labs: &[OKLab],
    out: &mut [u8],
) {
    for (&color, o) in labs.iter().zip(out.iter_mut()) {
        *o = palette_nearest_generic::<_, RELAXED_FUSES>(token, pal, color);
    }
}

/// Generic SIMD nearest-neighbor search.
///
/// Processes 8 palette entries per iteration: computes squared distances with
/// FMA, then keeps a running per-lane minimum and its index. The horizontal
/// reduce happens ONCE, after the loop.
///
/// The previous shape did a `reduce_min()` per group plus, whenever the group
/// improved, a `to_array()` and a scalar lane scan. Both are cross-lane work
/// inside the loop-carried dependency chain: the next group's compare could
/// not start until this group's horizontal reduce retired, and `to_array()`
/// spills the vector to the stack. Going vertical makes the loop body pure
/// element-wise SIMD (sub/FMA/compare/blend) with a short dependency chain.
/// Measured on aarch64/NEON at 1 MP: see benchmarks/palette_nearest_argmin_*.
///
/// BIT-IDENTICAL to the previous shape, including tie-breaking. Both return
/// the LOWEST index among all entries achieving the minimum distance:
///  - `simd_lt` is strict, so within a lane the earliest group wins ties, and
///    the final scan takes the smallest packed index among tied lanes.
///  - Unused palette slots are padded with `f32::INFINITY` by both
///    constructors, so a padding lane's distance is `inf` and can never win.
///    That is what made the old `idx < pal.num_entries` guard removable rather
///    than something to reproduce.
#[inline(always)]
fn palette_nearest_generic<T: F32x8Convert, const RELAXED_FUSES: bool>(
    token: T,
    pal: &PaletteSimd,
    color: OKLab,
) -> u8 {
    let ql = f32x8::splat_t(token, color.l);
    let qa = f32x8::splat_t(token, color.a);
    let qb = f32x8::splat_t(token, color.b);

    // Per-lane running minimum and the packed index (group * 8 + lane) that
    // produced it. Indices ride in f32: the palette is at most 256 entries, so
    // every value is exactly representable.
    let mut best_d = f32x8::splat_t(token, f32::INFINITY);
    let mut best_i = f32x8::splat_t(token, f32::INFINITY);

    // Index vector carried as an accumulator rather than recomputed as
    // `splat(gi * 8) + lane_ids` each group: that recompute is an integer
    // multiply, an int->float convert and a splat per iteration, which at
    // small palettes (pal8 is ONE group) is a large fraction of the loop body.
    // Adding 8.0 is exact for every index a u8 palette can hold.
    let mut idx = f32x8::from_array_t(token, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    let eight = f32x8::splat_t(token, 8.0);

    for ((pl, pa), pb) in pal.l.iter().zip(pal.a.iter()).zip(pal.b.iter()) {
        let pl = f32x8::load_t(token, pl);
        let pa = f32x8::load_t(token, pa);
        let pb = f32x8::load_t(token, pb);

        // Squared distance: (ql-pl)^2 + (qa-pa)^2 + (qb-pb)^2
        let dl = ql - pl;
        let da = qa - pa;
        let db = qb - pb;
        let dist =
            fused_madd::<_, RELAXED_FUSES>(dl, dl, fused_madd::<_, RELAXED_FUSES>(da, da, db * db));

        let improves = dist.simd_lt(best_d);
        best_i = f32x8::blend(improves, idx, best_i);
        best_d = f32x8::blend(improves, dist, best_d);
        idx += eight;
    }

    // Single horizontal pass: smallest distance, and the smallest index among
    // lanes tied at it.
    let min_d = best_d.reduce_min();
    let ds = best_d.to_array();
    let is = best_i.to_array();
    let mut best_idx = pal.start;
    let mut best_packed = f32::INFINITY;
    for (d, i) in ds.iter().zip(is.iter()) {
        if *d == min_d && *i < best_packed {
            best_packed = *i;
            best_idx = *i as usize + pal.start;
        }
    }

    best_idx as u8
}

// ============================================================================
// SIMD seeded neighbor searches (called inside hoisted #[archmage::attune] loops)
// ============================================================================

/// Exact zero-`sqrt` triangle-inequality pruning check: returns `true` iff
/// `sqrt(a) + sqrt(b) < sqrt(c)`.
///
/// Used with `c = min_sep_sq * 0.9999` (slight safety margin for 1-ULP rounding)
/// so no neighbor at squared distance `>= c` from the seed can be at squared
/// distance `<= b` from a query at squared distance `a` from the seed.
#[inline(always)]
pub(crate) fn triangle_prunes(a: f32, b: f32, c: f32) -> bool {
    let rem = c - a - b;
    rem > 0.0 && 4.0 * a * b < rem * rem
}

/// Evaluate 8 pre-gathered neighbor squared distances using 1×`f32x8`.
/// Matches `OKLab::distance_sq` arithmetic (`dl*dl + da*da + db*db`) exactly.
#[inline(always)]
fn nbr_dists_8<T: F32x8Convert>(token: T, blk: &crate::palette::Nbr8, color: OKLab) -> f32x8<T> {
    let ql = f32x8::splat_t(token, color.l);
    let qa = f32x8::splat_t(token, color.a);
    let qb = f32x8::splat_t(token, color.b);

    let dl = ql - f32x8::load_t(token, &blk.l);
    let da = qa - f32x8::load_t(token, &blk.a);
    let db = qb - f32x8::load_t(token, &blk.b);
    dl * dl + da * da + db * db
}

#[inline(always)]
fn update_best_from_8<T: F32x8Convert>(
    token: T,
    blk: &crate::palette::Nbr8,
    idx8: &[u8],
    color: OKLab,
    best_idx: &mut u8,
    best_dist: &mut f32,
) {
    let d = nbr_dists_8(token, blk, color);
    let m = d.reduce_min();
    if m < *best_dist {
        let mv = f32x8::splat_t(token, m);
        let mask = d.simd_eq(mv).bitcast_to_i32().bitmask();
        let k = (mask.trailing_zeros() as usize) & 7;
        *best_dist = m;
        *best_idx = idx8[k];
    }
}

/// Evaluate 8 near neighbors (L1d-resident), then conditionally evaluate 8 far
/// neighbors only when the exact triangle inequality does not rule them out.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn update_best_from_nbrs<T: F32x8Convert>(
    token: T,
    nbr_near: &crate::palette::Nbr8,
    nbr_far: &crate::palette::Nbr8,
    nbr_idx: &[u8; 16],
    min_sep8_sq: f32,
    d_seed: f32,
    color: OKLab,
    best_idx: &mut u8,
    best_dist: &mut f32,
) {
    update_best_from_8(token, nbr_near, &nbr_idx[..8], color, best_idx, best_dist);
    if !min_sep8_sq.is_infinite() && !triangle_prunes(d_seed, *best_dist, min_sep8_sq) {
        update_best_from_8(token, nbr_far, &nbr_idx[8..16], color, best_idx, best_dist);
    }
}

/// SIMD seeded nearest-neighbor search over raw `(centroids, half_min_sep_sq,
/// min_sep8_sq, nbr_near, nbr_far, neighbors)`.
/// Shared by `median_cut` k-means pixel refinement and `Palette`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn nearest_seeded_raw_simd<T: F32x8Convert>(
    token: T,
    entries: &[OKLab],
    half_min_sep_sq: &[f32],
    min_sep8_sq: &[f32],
    nbr_near: &[crate::palette::Nbr8],
    nbr_far: &[crate::palette::Nbr8],
    neighbors: &[[u8; 16]],
    color: OKLab,
    seed: u8,
) -> (u8, f32) {
    let s = seed as usize;
    let mut best_idx = seed;
    let d_seed = color.distance_sq(entries[s]);
    let mut best_dist = d_seed;
    if best_dist < half_min_sep_sq[s] {
        return (best_idx, best_dist);
    }
    update_best_from_nbrs(
        token,
        &nbr_near[s],
        &nbr_far[s],
        &neighbors[s],
        min_sep8_sq[s],
        d_seed,
        color,
        &mut best_idx,
        &mut best_dist,
    );
    (best_idx, best_dist)
}

/// SIMD seeded nearest-neighbor search returning `(best_idx, best_dist_sq)`.
/// Uses Voronoi ball early exit before touching the neighbor block.
#[inline(always)]
pub(crate) fn nearest_seeded_simd<T: F32x8Convert>(
    token: T,
    palette: &crate::palette::Palette,
    color: OKLab,
    seed: u8,
) -> (u8, f32) {
    nearest_seeded_raw_simd(
        token,
        palette.entries_oklab(),
        palette.half_min_sep_sq(),
        palette.min_sep8_sq(),
        palette.nbr_near(),
        palette.nbr_far(),
        palette.neighbor_indices(),
        color,
        seed,
    )
}

/// SIMD two-seed nearest-neighbor search returning `(best_idx, best_dist_sq)`.
///
/// Checks the exact Voronoi ball on `seed1` BEFORE computing the secondary
/// OKLab-cache seed, saving the float-to-int OKLab cache lookup on every
/// Voronoi-hit pixel. On miss, evaluates L1d-resident near neighbors first and
/// skips far neighbors via exact triangle inequality.
#[inline(always)]
pub(crate) fn nearest_seeded_oklab_fallback_simd<T: F32x8Convert>(
    token: T,
    palette: &crate::palette::Palette,
    color: OKLab,
    seed1: u8,
) -> (u8, f32) {
    let entries = palette.entries_oklab();
    let half_min_sep = palette.half_min_sep_sq();
    let s1 = seed1 as usize;
    let mut best_idx = seed1;
    let d1 = color.distance_sq(entries[s1]);
    let mut best_dist = d1;
    if best_dist < half_min_sep[s1] {
        return (best_idx, best_dist);
    }

    let seed2 = palette.nearest_cached_oklab(color);
    let nbr_near = palette.nbr_near();
    let nbr_far = palette.nbr_far();
    let neighbors = palette.neighbor_indices();
    let min_sep8 = palette.min_sep8_sq();

    if seed2 != seed1 {
        let s2 = seed2 as usize;
        let d2 = color.distance_sq(entries[s2]);
        if d2 < half_min_sep[s2] {
            return (seed2, d2);
        }
        if d2 < best_dist {
            best_dist = d2;
            best_idx = seed2;
        }
        update_best_from_nbrs(
            token,
            &nbr_near[s1],
            &nbr_far[s1],
            &neighbors[s1],
            min_sep8[s1],
            d1,
            color,
            &mut best_idx,
            &mut best_dist,
        );
        update_best_from_nbrs(
            token,
            &nbr_near[s2],
            &nbr_far[s2],
            &neighbors[s2],
            min_sep8[s2],
            d2,
            color,
            &mut best_idx,
            &mut best_dist,
        );
    } else {
        update_best_from_nbrs(
            token,
            &nbr_near[s1],
            &nbr_far[s1],
            &neighbors[s1],
            min_sep8[s1],
            d1,
            color,
            &mut best_idx,
            &mut best_dist,
        );
    }

    (best_idx, best_dist)
}

/// SIMD seeded top-4 search returning both indices and squared distances,
/// pruning any neighbor whose distance strictly exceeds `max_dist_sq`.
///
/// Uses exact zero-`sqrt` triangle-inequality early exits for both the near
/// (0..8) and far (8..16) neighbor tiers, plus SIMD bitmasks and 4 register
/// slots instead of a stack insertion-sort loop.
#[inline(always)]
pub(crate) fn k_nearest_seeded_dists_simd<T: F32x8Convert>(
    token: T,
    palette: &crate::palette::Palette,
    color: OKLab,
    seed: u8,
    max_dist_sq: f32,
    out_idx: &mut [u8],
    out_dist: &mut [f32],
) -> usize {
    let slots = out_idx.len().min(4);
    if slots == 0 {
        return 0;
    }

    let entries = palette.entries_oklab();
    let s = seed as usize;
    let d_seed = color.distance_sq(entries[s]);

    let mut d0_best = f32::MAX;
    let mut d1_best = f32::MAX;
    let mut d2_best = f32::MAX;
    let mut d3_best = f32::MAX;
    let mut i0_best = 0u8;
    let mut i1_best = 0u8;
    let mut i2_best = 0u8;
    let mut i3_best = 0u8;
    let mut filled = 0usize;

    if d_seed <= max_dist_sq {
        d0_best = d_seed;
        i0_best = seed;
        filled = 1;
    }

    let count = palette.neighbor_counts()[s];
    if count > 0 {
        // Exact triangle inequality against the nearest other palette entry:
        // if no other entry can lie within `max_dist_sq`, skip both neighbor blocks.
        let min_sep0_sq = palette.half_min_sep_sq()[s] * (4.0 * 0.9999);
        if triangle_prunes(d_seed, max_dist_sq, min_sep0_sq) {
            if filled > 0 {
                out_idx[0] = i0_best;
                out_dist[0] = d0_best;
            }
            return filled;
        }

        let nbr_idx = &palette.neighbor_indices()[s];
        let vmax = f32x8::splat_t(token, max_dist_sq);

        macro_rules! insert4 {
            ($d:expr, $idx:expr) => {{
                let d = $d;
                let idx = $idx;
                if d < d3_best {
                    if d < d1_best {
                        if d < d0_best {
                            d3_best = d2_best;
                            i3_best = i2_best;
                            d2_best = d1_best;
                            i2_best = i1_best;
                            d1_best = d0_best;
                            i1_best = i0_best;
                            d0_best = d;
                            i0_best = idx;
                        } else {
                            d3_best = d2_best;
                            i3_best = i2_best;
                            d2_best = d1_best;
                            i2_best = i1_best;
                            d1_best = d;
                            i1_best = idx;
                        }
                    } else if d < d2_best {
                        d3_best = d2_best;
                        i3_best = i2_best;
                        d2_best = d;
                        i2_best = idx;
                    } else {
                        d3_best = d;
                        i3_best = idx;
                    }
                    if filled < slots {
                        filled += 1;
                    }
                }
            }};
        }

        let vd0 = nbr_dists_8(token, &palette.nbr_near()[s], color);
        let mut m0 = vd0.simd_le(vmax).bitcast_to_i32().bitmask();
        if m0 != 0 {
            let a0 = vd0.to_array();
            while m0 != 0 {
                let k = m0.trailing_zeros() as usize;
                m0 &= m0 - 1;
                insert4!(a0[k], nbr_idx[k]);
            }
        }

        let min_sep8_sq = palette.min_sep8_sq()[s];
        if !min_sep8_sq.is_infinite() && !triangle_prunes(d_seed, max_dist_sq, min_sep8_sq) {
            let vd1 = nbr_dists_8(token, &palette.nbr_far()[s], color);
            let mut m1 = vd1.simd_le(vmax).bitcast_to_i32().bitmask();
            if m1 != 0 {
                let a1 = vd1.to_array();
                while m1 != 0 {
                    let k = m1.trailing_zeros() as usize;
                    m1 &= m1 - 1;
                    insert4!(a1[k], nbr_idx[8 + k]);
                }
            }
        }
    }

    let idxs = [i0_best, i1_best, i2_best, i3_best];
    let dists = [d0_best, d1_best, d2_best, d3_best];
    for ((oi, od), (&i, &d)) in out_idx[..filled]
        .iter_mut()
        .zip(&mut out_dist[..filled])
        .zip(idxs.iter().zip(dists.iter()))
    {
        *oi = i;
        *od = d;
    }
    filled
}

/// 8-wide AoSoA chunk of 4D OKLabA palette entries (128 bytes = 2 cache lines).
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub(crate) struct AlphaChunk {
    pub(crate) l: [f32; 8],
    pub(crate) a: [f32; 8],
    pub(crate) b: [f32; 8],
    pub(crate) alpha: [f32; 8],
}

/// 4D OKLabA palette in contiguous AoSoA layout for 2-way unrolled SIMD search.
///
/// Unused lanes are padded with `l = f32::INFINITY, alpha = 1.0` so
/// `(ql - l)^2 * avg_alpha` is always `+inf` (never NaN even at `alpha = 0`).
#[derive(Debug, Clone)]
pub(crate) struct PaletteSimdAlpha {
    chunks: Vec<AlphaChunk>,
    start: usize,
}

impl PaletteSimdAlpha {
    pub(crate) fn from_palette(palette: &crate::palette::Palette) -> Self {
        let entries_lab = palette.entries_oklab();
        let entries_rgba = palette.entries_rgba();
        let start = usize::from(palette.transparent_index().is_some());
        let visible = entries_lab.len().saturating_sub(start);
        let num_chunks = visible.div_ceil(8);
        let mut chunks = vec![
            AlphaChunk {
                l: [f32::INFINITY; 8],
                a: [0.0; 8],
                b: [0.0; 8],
                alpha: [1.0; 8],
            };
            num_chunks
        ];
        for i in 0..visible {
            let c = i >> 3;
            let lane = i & 7;
            let lab = entries_lab[start + i];
            chunks[c].l[lane] = lab.l;
            chunks[c].a[lane] = lab.a;
            chunks[c].b[lane] = lab.b;
            chunks[c].alpha[lane] = entries_rgba[start + i][3] as f32 / 255.0;
        }
        Self { chunks, start }
    }

    pub(crate) fn from_oklaba_slice(entries: &[crate::oklab::OKLabA]) -> Self {
        let num_chunks = entries.len().div_ceil(8);
        let mut chunks = vec![
            AlphaChunk {
                l: [f32::INFINITY; 8],
                a: [0.0; 8],
                b: [0.0; 8],
                alpha: [1.0; 8],
            };
            num_chunks
        ];
        for (i, e) in entries.iter().enumerate() {
            let c = i >> 3;
            let lane = i & 7;
            chunks[c].l[lane] = e.lab.l;
            chunks[c].a[lane] = e.lab.a;
            chunks[c].b[lane] = e.lab.b;
            chunks[c].alpha[lane] = e.alpha;
        }
        Self { chunks, start: 0 }
    }
}

/// 2-way unrolled SIMD 4D OKLabA nearest-neighbor search (called inside hoisted
/// `#[archmage::attune]` loops). Matches `Palette::nearest_with_alpha` and
/// `OKLabA::distance_sq` arithmetic and lowest-index tie-breaking exactly.
#[inline(always)]
pub(crate) fn nearest_alpha_simd<T: F32x8Convert>(
    token: T,
    pal: &PaletteSimdAlpha,
    color: OKLab,
    alpha: f32,
) -> u8 {
    let ql = f32x8::splat_t(token, color.l);
    let qa = f32x8::splat_t(token, color.a);
    let qb = f32x8::splat_t(token, color.b);
    let qal = f32x8::splat_t(token, alpha);
    let half = f32x8::splat_t(token, 0.5);

    let init0 = f32x8::from_array_t(token, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    let init1 = f32x8::from_array_t(token, [8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0]);
    let sixteen = f32x8::splat_t(token, 16.0);

    let mut best_d0 = f32x8::splat_t(token, f32::INFINITY);
    let mut best_i0 = f32x8::splat_t(token, f32::INFINITY);
    let mut best_d1 = f32x8::splat_t(token, f32::INFINITY);
    let mut best_i1 = f32x8::splat_t(token, f32::INFINITY);
    let mut idx0 = init0;
    let mut idx1 = init1;

    let (pairs, rem) = pal.chunks.as_chunks::<2>();
    for [c0, c1] in pairs {
        let dl0 = ql - f32x8::load_t(token, &c0.l);
        let da0 = qa - f32x8::load_t(token, &c0.a);
        let db0 = qb - f32x8::load_t(token, &c0.b);
        let cal0 = f32x8::load_t(token, &c0.alpha);
        let dal0 = qal - cal0;
        let avg0 = (qal + cal0) * half;
        let dist0 = (dl0 * dl0 + da0 * da0 + db0 * db0) * avg0 + dal0 * dal0;
        let imp0 = dist0.simd_lt(best_d0);
        best_i0 = f32x8::blend(imp0, idx0, best_i0);
        best_d0 = f32x8::blend(imp0, dist0, best_d0);

        let dl1 = ql - f32x8::load_t(token, &c1.l);
        let da1 = qa - f32x8::load_t(token, &c1.a);
        let db1 = qb - f32x8::load_t(token, &c1.b);
        let cal1 = f32x8::load_t(token, &c1.alpha);
        let dal1 = qal - cal1;
        let avg1 = (qal + cal1) * half;
        let dist1 = (dl1 * dl1 + da1 * da1 + db1 * db1) * avg1 + dal1 * dal1;
        let imp1 = dist1.simd_lt(best_d1);
        best_i1 = f32x8::blend(imp1, idx1, best_i1);
        best_d1 = f32x8::blend(imp1, dist1, best_d1);

        idx0 += sixteen;
        idx1 += sixteen;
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
        best_i0 = f32x8::blend(imp0, idx0, best_i0);
        best_d0 = f32x8::blend(imp0, dist0, best_d0);
    }

    // Merge odd/even lanes preserving lowest-index tie-breaking:
    // lane i in best_d1 wins if strictly less OR (equal AND idx1 < idx0).
    let d1_lt = best_d1.simd_lt(best_d0);
    let d1_eq_lower = best_d1.simd_eq(best_d0) & best_i1.simd_lt(best_i0);
    let take1 = d1_lt | d1_eq_lower;
    let best_d = f32x8::blend(take1, best_d1, best_d0);
    let best_i = f32x8::blend(take1, best_i1, best_i0);

    let min_d = best_d.reduce_min();
    let ds = best_d.to_array();
    let is = best_i.to_array();
    let mut best_idx = pal.start;
    let mut best_packed = f32::INFINITY;
    for (&d, &i) in ds.iter().zip(is.iter()) {
        if d == min_d && i < best_packed {
            best_packed = i;
            best_idx = i as usize + pal.start;
        }
    }
    best_idx as u8
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::oklab;
    use crate::palette::{Palette, PaletteSortStrategy};

    #[test]
    fn batch_conversion_matches_scalar_bits() {
        let pixels: Vec<_> = (0..33)
            .map(|i| rgb::RGB::new((7 * i) as u8, (13 * i) as u8, (19 * i) as u8))
            .collect();
        let mut actual = [[0.0; 3]; 33];
        let mut scalar = [[0.0; 3]; 33];
        batch_srgb_to_oklab(&pixels, &mut actual);
        batch_srgb_to_oklab_dispatch_scalar(archmage::ScalarToken, &pixels, &mut scalar);
        assert_eq!(
            actual.map(|pixel| pixel.map(f32::to_bits)),
            scalar.map(|pixel| pixel.map(f32::to_bits)),
        );
    }

    #[test]
    fn scalar_palette_search_keeps_first_index_on_ties() {
        let mut entries = [OKLab::new(0.0, 0.0, 0.0); 10];
        entries[1] = OKLab::new(0.75, 0.0, 0.0);
        entries[8] = OKLab::new(0.5, 0.0, 0.0);
        entries[9] = entries[1];
        let palette = PaletteSimd::from_oklab_slice(&entries, 0);
        let queries = [
            OKLab::new(0.625, 0.0, 0.0),
            entries[9],
            entries[8],
            entries[0],
        ];
        let expected = [1, 1, 8, 0];
        let mut scalar = [0; 4];
        let mut dispatched = [0; 4];

        palette_nearest_batch_dispatch_scalar(
            archmage::ScalarToken,
            &palette,
            &queries,
            &mut scalar,
        );
        palette.nearest_batch(&queries, &mut dispatched);
        assert_eq!(scalar, expected);
        assert_eq!(dispatched, expected);
        assert_eq!(
            queries.map(|color| {
                palette_nearest_dispatch_scalar(archmage::ScalarToken, &palette, color)
            }),
            expected,
        );
    }

    #[test]
    fn batch_conversion_black_white_primaries() {
        let pixels = vec![
            rgb::RGB::new(0, 0, 0),       // black
            rgb::RGB::new(255, 255, 255), // white
            rgb::RGB::new(255, 0, 0),     // red
            rgb::RGB::new(0, 255, 0),     // green
            rgb::RGB::new(0, 0, 255),     // blue
            rgb::RGB::new(128, 128, 128), // mid gray
            rgb::RGB::new(255, 255, 0),   // yellow
            rgb::RGB::new(0, 255, 255),   // cyan
            rgb::RGB::new(255, 0, 255),   // magenta
        ];

        let mut out = vec![[0.0f32; 3]; pixels.len()];
        batch_srgb_to_oklab(&pixels, &mut out);

        for (i, px) in pixels.iter().enumerate() {
            let scalar = oklab::srgb_to_oklab(px.r, px.g, px.b);
            let [l, a, b] = out[i];
            assert!(
                (l - scalar.l).abs() < 2e-4
                    && (a - scalar.a).abs() < 2e-4
                    && (b - scalar.b).abs() < 2e-4,
                "pixel {i} ({},{},{}) SIMD [{l}, {a}, {b}] vs scalar [{}, {}, {}] — diff [{}, {}, {}]",
                px.r,
                px.g,
                px.b,
                scalar.l,
                scalar.a,
                scalar.b,
                (l - scalar.l).abs(),
                (a - scalar.a).abs(),
                (b - scalar.b).abs(),
            );
        }
    }

    #[test]
    fn batch_conversion_all_grays() {
        // Test all 256 gray values — exercises every LUT entry
        let pixels: Vec<rgb::RGB<u8>> = (0..=255).map(|v| rgb::RGB::new(v, v, v)).collect();
        let mut out = vec![[0.0f32; 3]; 256];
        batch_srgb_to_oklab(&pixels, &mut out);

        for (i, px) in pixels.iter().enumerate() {
            let scalar = oklab::srgb_to_oklab(px.r, px.g, px.b);
            let [l, a, b] = out[i];
            assert!(
                (l - scalar.l).abs() < 5e-4
                    && (a - scalar.a).abs() < 5e-4
                    && (b - scalar.b).abs() < 5e-4,
                "gray {i}: SIMD [{l}, {a}, {b}] vs scalar [{}, {}, {}]",
                scalar.l,
                scalar.a,
                scalar.b,
            );
        }
    }

    #[test]
    fn batch_conversion_remainder_handling() {
        // Non-multiple-of-8 lengths
        for len in [1, 3, 7, 9, 15, 17] {
            let pixels: Vec<rgb::RGB<u8>> = (0..len)
                .map(|i| {
                    let v = (i as u16 * 37 % 256) as u8;
                    rgb::RGB::new(v, 255 - v, ((v as u16 * 3) % 256) as u8)
                })
                .collect();
            let mut out = vec![[0.0f32; 3]; len];
            batch_srgb_to_oklab(&pixels, &mut out);

            for (i, px) in pixels.iter().enumerate() {
                let scalar = oklab::srgb_to_oklab(px.r, px.g, px.b);
                let [l, a, b] = out[i];
                assert!(
                    (l - scalar.l).abs() < 5e-4
                        && (a - scalar.a).abs() < 5e-4
                        && (b - scalar.b).abs() < 5e-4,
                    "len={len} pixel {i}: SIMD [{l}, {a}, {b}] vs scalar [{}, {}, {}]",
                    scalar.l,
                    scalar.a,
                    scalar.b,
                );
            }
        }
    }

    #[test]
    fn batch_vec_matches_array_output() {
        let pixels: Vec<rgb::RGB<u8>> = (0..20)
            .map(|i| {
                let v = (i as u16 * 47 % 256) as u8;
                rgb::RGB::new(
                    v,
                    ((v as u16 + 80) % 256) as u8,
                    ((v as u16 + 160) % 256) as u8,
                )
            })
            .collect();

        let vec_result = batch_srgb_to_oklab_vec(&pixels);
        let mut arr_result = vec![[0.0f32; 3]; pixels.len()];
        batch_srgb_to_oklab(&pixels, &mut arr_result);

        for (i, (lab, arr)) in vec_result.iter().zip(arr_result.iter()).enumerate() {
            assert!(
                (lab.l - arr[0]).abs() < 1e-10
                    && (lab.a - arr[1]).abs() < 1e-10
                    && (lab.b - arr[2]).abs() < 1e-10,
                "pixel {i}: vec {:?} vs arr {:?}",
                lab,
                arr,
            );
        }
    }

    #[test]
    fn simd_nearest_matches_scalar() {
        // Build a 200-entry palette from diverse colors
        let centroids: Vec<OKLab> = (0..200)
            .map(|i| {
                let r = ((i * 37) % 256) as u8;
                let g = ((i * 73) % 256) as u8;
                let b = ((i * 131) % 256) as u8;
                oklab::srgb_to_oklab(r, g, b)
            })
            .collect();
        let palette =
            Palette::from_centroids_sorted(centroids, false, PaletteSortStrategy::DeltaMinimize);
        let simd_pal = PaletteSimd::from_palette(&palette);

        // Query a grid of colors
        for r in (0..=255).step_by(17) {
            for g in (0..=255).step_by(51) {
                for b in (0..=255).step_by(51) {
                    let color = oklab::srgb_to_oklab(r as u8, g as u8, b as u8);
                    let scalar_idx = palette.nearest(color);
                    let simd_idx = simd_pal.nearest(color);
                    assert_eq!(
                        scalar_idx, simd_idx,
                        "mismatch for sRGB({r},{g},{b}): scalar={scalar_idx}, simd={simd_idx}"
                    );
                }
            }
        }
    }

    #[test]
    fn simd_nearest_with_transparency() {
        // Palette with transparent index — should skip index 0
        let centroids: Vec<OKLab> = (0..50)
            .map(|i| {
                let v = (i * 5) as u8;
                oklab::srgb_to_oklab(v, v, v)
            })
            .collect();
        let palette = Palette::from_centroids_sorted(
            centroids,
            true, // has_transparency → index 0 reserved
            PaletteSortStrategy::Luminance,
        );
        let simd_pal = PaletteSimd::from_palette(&palette);

        // Every query should return a non-zero index
        for v in (0..=255).step_by(7) {
            let color = oklab::srgb_to_oklab(v as u8, v as u8, v as u8);
            let scalar_idx = palette.nearest(color);
            let simd_idx = simd_pal.nearest(color);
            assert_ne!(
                simd_idx, 0,
                "SIMD nearest returned transparent index for gray {v}"
            );
            assert_eq!(scalar_idx, simd_idx, "mismatch for gray {v}");
        }
    }
}

#[cfg(test)]
mod tier_equality_tests {
    #[cfg(target_arch = "aarch64")]
    use super::*;

    /// The aarch64 gate hands palettes below `NEON_MIN_PALETTE_ENTRIES` to the
    /// SAME generic kernel with a scalar token. That is only safe if the two
    /// backends return the identical index — a different pick is a different
    /// quantized pixel, not a rounding difference.
    ///
    /// Both paths are `f32x8`, so the lane structure and the order of the
    /// distance computation are identical and only the backend differs; this
    /// asserts that rather than assuming it, across the sizes that straddle the
    /// gate and colours that produce near-ties (where an argmin would diverge
    /// first if it were going to).
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_and_scalar_backends_pick_the_same_palette_index() {
        use archmage::SimdToken;
        let Some(neon) = archmage::NeonToken::summon() else {
            panic!("aarch64 build without a NEON token");
        };

        let mut st = 0x243F_6A88_85A3_08D3u64;
        let mut next = move || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            (st >> 40) as f32 / 16_777_216.0
        };

        for &n in &[
            1usize, 2, 7, 8, 9, 16, 31, 32, 64, 96, 104, 111, 112, 128, 200, 256,
        ] {
            let entries: Vec<OKLab> = (0..n)
                .map(|_| OKLab {
                    l: next(),
                    a: next() * 2.0 - 1.0,
                    b: next() * 2.0 - 1.0,
                })
                .collect();
            let pal = PaletteSimd::from_oklab_slice(&entries, 0);

            for _ in 0..64 {
                // Random probes, plus exact palette entries and midpoints —
                // the near-tie cases where two entries are equidistant.
                let probes = [
                    OKLab {
                        l: next(),
                        a: next() * 2.0 - 1.0,
                        b: next() * 2.0 - 1.0,
                    },
                    entries[(next() * n as f32) as usize % n],
                    {
                        let x = entries[0];
                        let y = entries[n - 1];
                        OKLab {
                            l: (x.l + y.l) * 0.5,
                            a: (x.a + y.a) * 0.5,
                            b: (x.b + y.b) * 0.5,
                        }
                    },
                ];
                for c in probes {
                    let via_neon = palette_nearest_generic::<_, false>(neon, &pal, c);
                    let via_scalar =
                        palette_nearest_generic::<_, false>(archmage::ScalarToken, &pal, c);
                    assert_eq!(
                        via_neon, via_scalar,
                        "backend disagreement at n={n} for {c:?}"
                    );
                }
            }
        }
    }
}
