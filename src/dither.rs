extern crate alloc;
use whereat::ResultAtExt;

use alloc::vec::Vec;

#[allow(unused_imports)]
use num_traits::Float;

use crate::metric::MpeAccumulator;
use crate::oklab::OKLab;
use crate::palette::Palette;
use crate::remap::RunPriority;

const POLL_PIXELS: usize = 8192;

struct RowPoll {
    next_row: usize,
    stride: usize,
}

impl RowPoll {
    fn new(width: usize, stop: &dyn enough::Stop) -> Self {
        Self {
            next_row: if stop.may_stop() { 0 } else { usize::MAX },
            stride: (POLL_PIXELS / width.max(1)).max(1),
        }
    }

    #[inline]
    #[track_caller]
    fn check(&mut self, row: usize, stop: &dyn enough::Stop) -> crate::Result<()> {
        if row == self.next_row {
            crate::error::check_stop(stop)?;
            self.next_row += self.stride;
        }
        Ok(())
    }

    // The row check covers the first block. Count pixels in scan order so
    // reverse rows and transparent runs have the same cancellation cadence.
    #[inline]
    #[track_caller]
    fn check_step(step: usize, stop: &dyn enough::Stop) -> crate::Result<()> {
        if step != 0 && step.is_multiple_of(POLL_PIXELS) && stop.may_stop() {
            crate::error::check_stop(stop)?;
        }
        Ok(())
    }
}

/// Dithering mode.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DitherMode {
    /// No dithering — nearest color only.
    None,
    /// AQ-adaptive Floyd-Steinberg dithering — modulated by masking weights.
    Adaptive,
    /// Sierra Lite (Sierra-2-4-A) — lighter error diffusion with 3 neighbors,
    /// less temporal cascade than Floyd-Steinberg. Good for animation.
    SierraLite,
    /// Position-deterministic blue noise ordered dithering — zero temporal
    /// flicker, slightly lower single-frame quality than error diffusion.
    BlueNoise,
    /// Unidirectional Floyd-Steinberg — always scans left-to-right, no
    /// edge-aware dither map, no error damping, no undithered fallback.
    /// Creates highly row-coherent error patterns that compress well with
    /// PNG's Up filter and deflate. Best at low strength (0.1–0.3).
    Linear,
    /// Fast OKLab Floyd-Steinberg — streamlined for speed.
    ///
    /// Uses fast_cbrt (~3x faster OKLab conversion), no edge-aware dither map,
    /// no error damping, no undithered fallback. Serpentine scan with 2-row
    /// error buffer. Good quality for 256-color palettes at ~3-5x the speed
    /// of Adaptive.
    Ordered,
    /// Unattenuated serpentine OKLab Floyd-Steinberg — prioritizes visual
    /// fidelity over compressed file size.
    ///
    /// Like [`Ordered`](Self::Ordered) (serpentine 2-row buffer, no edge map,
    /// no error damping, no undithered fallback), except diffused error is NOT
    /// attenuated by AQ masking weights.
    FloydSteinberg,
    /// Position-deterministic Interleaved Gradient Noise ordered dithering.
    ///
    /// Zero lookup-table memory, zero temporal flicker across animation frames,
    /// uniform value distribution, and better PNG/DEFLATE compressibility than
    /// blue noise on smooth gradients.
    OrderedIgn,
    /// Unattenuated serpentine OKLab Floyd-Steinberg with Interleaved Gradient
    /// Noise weight perturbation (Ulichney 1987, exact `16/16` error sum),
    /// anisotropic OKLab chroma clamping, and floor-guarded salt suppression.
    FloydSteinbergIgn,
    /// Stateless aperiodic void-and-cluster blue-noise adaptive ordered
    /// dithering using 3-color triangle projection over `K = 8` precomputed
    /// OKLab palette neighbors (luminance-sorted thresholds, zero temporal
    /// flicker, zero IGN lattice).
    OrderedAdaptive,
    /// Fast stateless aperiodic void-and-cluster blue-noise adaptive ordered
    /// dithering using 2-color exact projection over `K = 8` precomputed OKLab
    /// palette neighbors.
    OrderedFast,
}

/// 2-row L1-resident 3-channel error diffusion kernel (horizontal in `cur_row`,
/// below-row in `next_row`).
macro_rules! diffuse_kernel_3ch_2row {
    ($forward:expr, $x:expr, $y:expr, $width:expr, $height:expr, $next_row_start:expr,
     $cur_row:expr, $next_row:expr, $diffuse_err:expr, $weights:expr, $adaptive:expr,
     $err_l:expr, $err_a:expr, $err_b:expr,
     $w_right:expr, $w_below_back:expr, $w_below:expr $(, $w_below_fwd:expr)?) => {{
        #[allow(unused_variables)]
        let (forward, x, y, width, height, next_row_start) =
            ($forward, $x, $y, $width, $height, $next_row_start);
        if forward {
            if x + 1 < width {
                let w = if $adaptive { $weights[y * width + x + 1] } else { 1.0 };
                ($diffuse_err)(&mut *$cur_row, x + 1, $w_right, $err_l, $err_a, $err_b, w);
            }
            if y + 1 < height {
                if x > 0 {
                    let w = if $adaptive { $weights[next_row_start + x - 1] } else { 1.0 };
                    ($diffuse_err)(&mut *$next_row, x - 1, $w_below_back, $err_l, $err_a, $err_b, w);
                }
                {
                    let w = if $adaptive { $weights[next_row_start + x] } else { 1.0 };
                    ($diffuse_err)(&mut *$next_row, x, $w_below, $err_l, $err_a, $err_b, w);
                }
                $(
                    if x + 1 < width {
                        let w = if $adaptive { $weights[next_row_start + x + 1] } else { 1.0 };
                        ($diffuse_err)(&mut *$next_row, x + 1, $w_below_fwd, $err_l, $err_a, $err_b, w);
                    }
                )?
            }
        } else {
            if x > 0 {
                let w = if $adaptive { $weights[y * width + x - 1] } else { 1.0 };
                ($diffuse_err)(&mut *$cur_row, x - 1, $w_right, $err_l, $err_a, $err_b, w);
            }
            if y + 1 < height {
                if x + 1 < width {
                    let w = if $adaptive { $weights[next_row_start + x + 1] } else { 1.0 };
                    ($diffuse_err)(&mut *$next_row, x + 1, $w_below_back, $err_l, $err_a, $err_b, w);
                }
                {
                    let w = if $adaptive { $weights[next_row_start + x] } else { 1.0 };
                    ($diffuse_err)(&mut *$next_row, x, $w_below, $err_l, $err_a, $err_b, w);
                }
                $(
                    if x > 0 {
                        let w = if $adaptive { $weights[next_row_start + x - 1] } else { 1.0 };
                        ($diffuse_err)(&mut *$next_row, x - 1, $w_below_fwd, $err_l, $err_a, $err_b, w);
                    }
                )?
            }
        }
    }};
}

/// 2-row L1-resident 3-channel error diffusion kernel with opacity guard.
macro_rules! diffuse_kernel_3ch_opaque_2row {
    ($forward:expr, $x:expr, $y:expr, $width:expr, $height:expr, $next_row_start:expr,
     $cur_row:expr, $next_row:expr, $diffuse_err:expr, $weights:expr, $adaptive:expr,
     $pixels:expr, $err_l:expr, $err_a:expr, $err_b:expr,
     $w_right:expr, $w_below_back:expr, $w_below:expr $(, $w_below_fwd:expr)?) => {{
        #[allow(unused_variables)]
        let (forward, x, y, width, height, next_row_start) =
            ($forward, $x, $y, $width, $height, $next_row_start);
        if forward {
            if x + 1 < width && $pixels[y * width + x + 1].a > 0 {
                let w = if $adaptive { $weights[y * width + x + 1] } else { 1.0 };
                ($diffuse_err)(&mut *$cur_row, x + 1, $w_right, $err_l, $err_a, $err_b, w);
            }
            if y + 1 < height {
                if x > 0 {
                    let ti = next_row_start + x - 1;
                    if $pixels[ti].a > 0 {
                        let w = if $adaptive { $weights[ti] } else { 1.0 };
                        ($diffuse_err)(&mut *$next_row, x - 1, $w_below_back, $err_l, $err_a, $err_b, w);
                    }
                }
                {
                    let ti = next_row_start + x;
                    if $pixels[ti].a > 0 {
                        let w = if $adaptive { $weights[ti] } else { 1.0 };
                        ($diffuse_err)(&mut *$next_row, x, $w_below, $err_l, $err_a, $err_b, w);
                    }
                }
                $(
                    if x + 1 < width {
                        let ti = next_row_start + x + 1;
                        if $pixels[ti].a > 0 {
                            let w = if $adaptive { $weights[ti] } else { 1.0 };
                            ($diffuse_err)(&mut *$next_row, x + 1, $w_below_fwd, $err_l, $err_a, $err_b, w);
                        }
                    }
                )?
            }
        } else {
            if x > 0 && $pixels[y * width + x - 1].a > 0 {
                let w = if $adaptive { $weights[y * width + x - 1] } else { 1.0 };
                ($diffuse_err)(&mut *$cur_row, x - 1, $w_right, $err_l, $err_a, $err_b, w);
            }
            if y + 1 < height {
                if x + 1 < width {
                    let ti = next_row_start + x + 1;
                    if $pixels[ti].a > 0 {
                        let w = if $adaptive { $weights[ti] } else { 1.0 };
                        ($diffuse_err)(&mut *$next_row, x + 1, $w_below_back, $err_l, $err_a, $err_b, w);
                    }
                }
                {
                    let ti = next_row_start + x;
                    if $pixels[ti].a > 0 {
                        let w = if $adaptive { $weights[ti] } else { 1.0 };
                        ($diffuse_err)(&mut *$next_row, x, $w_below, $err_l, $err_a, $err_b, w);
                    }
                }
                $(
                    if x > 0 {
                        let ti = next_row_start + x - 1;
                        if $pixels[ti].a > 0 {
                            let w = if $adaptive { $weights[ti] } else { 1.0 };
                            ($diffuse_err)(&mut *$next_row, x - 1, $w_below_fwd, $err_l, $err_a, $err_b, w);
                        }
                    }
                )?
            }
        }
    }};
}

/// 2-row L1-resident 4-channel (L,a,b,alpha) error diffusion kernel with opacity guard.
macro_rules! diffuse_kernel_4ch_opaque_2row {
    ($forward:expr, $x:expr, $y:expr, $width:expr, $height:expr, $next_row_start:expr,
     $cur_row:expr, $next_row:expr, $diffuse_err:expr, $weights:expr, $adaptive:expr,
     $pixels:expr, $err_l:expr, $err_a:expr, $err_b:expr, $err_al:expr,
     $w_right:expr, $w_below_back:expr, $w_below:expr $(, $w_below_fwd:expr)?) => {{
        #[allow(unused_variables)]
        let (forward, x, y, width, height, next_row_start) =
            ($forward, $x, $y, $width, $height, $next_row_start);
        if forward {
            if x + 1 < width && $pixels[y * width + x + 1].a > 0 {
                let w = if $adaptive { $weights[y * width + x + 1] } else { 1.0 };
                ($diffuse_err)(&mut *$cur_row, x + 1, $w_right, $err_l, $err_a, $err_b, $err_al, w);
            }
            if y + 1 < height {
                if x > 0 {
                    let ti = next_row_start + x - 1;
                    if $pixels[ti].a > 0 {
                        let w = if $adaptive { $weights[ti] } else { 1.0 };
                        ($diffuse_err)(&mut *$next_row, x - 1, $w_below_back, $err_l, $err_a, $err_b, $err_al, w);
                    }
                }
                {
                    let ti = next_row_start + x;
                    if $pixels[ti].a > 0 {
                        let w = if $adaptive { $weights[ti] } else { 1.0 };
                        ($diffuse_err)(&mut *$next_row, x, $w_below, $err_l, $err_a, $err_b, $err_al, w);
                    }
                }
                $(
                    if x + 1 < width {
                        let ti = next_row_start + x + 1;
                        if $pixels[ti].a > 0 {
                            let w = if $adaptive { $weights[ti] } else { 1.0 };
                            ($diffuse_err)(&mut *$next_row, x + 1, $w_below_fwd, $err_l, $err_a, $err_b, $err_al, w);
                        }
                    }
                )?
            }
        } else {
            if x > 0 && $pixels[y * width + x - 1].a > 0 {
                let w = if $adaptive { $weights[y * width + x - 1] } else { 1.0 };
                ($diffuse_err)(&mut *$cur_row, x - 1, $w_right, $err_l, $err_a, $err_b, $err_al, w);
            }
            if y + 1 < height {
                if x + 1 < width {
                    let ti = next_row_start + x + 1;
                    if $pixels[ti].a > 0 {
                        let w = if $adaptive { $weights[ti] } else { 1.0 };
                        ($diffuse_err)(&mut *$next_row, x + 1, $w_below_back, $err_l, $err_a, $err_b, $err_al, w);
                    }
                }
                {
                    let ti = next_row_start + x;
                    if $pixels[ti].a > 0 {
                        let w = if $adaptive { $weights[ti] } else { 1.0 };
                        ($diffuse_err)(&mut *$next_row, x, $w_below, $err_l, $err_a, $err_b, $err_al, w);
                    }
                }
                $(
                    if x > 0 {
                        let ti = next_row_start + x - 1;
                        if $pixels[ti].a > 0 {
                            let w = if $adaptive { $weights[ti] } else { 1.0 };
                            ($diffuse_err)(&mut *$next_row, x - 1, $w_below_fwd, $err_l, $err_a, $err_b, $err_al, w);
                        }
                    }
                )?
            }
        }
    }};
}

/// Cold slow path for [`diffuse_err_3ch`] when a channel would exceed gamut
/// bounds: scales all three error components uniformly to preserve hue.
#[cold]
#[inline(never)]
fn diffuse_err_3ch_clamp(v: &mut [f32; 3], dl: f32, da: f32, db: f32) {
    let new_l = v[0] + dl;
    let new_a = v[1] + da;
    let new_b = v[2] + db;
    let mut ratio = 1.0f32;
    if dl != 0.0 {
        if new_l > 1.05 {
            ratio = ratio.min((1.05 - v[0]) / dl);
        }
        if new_l < -0.05 {
            ratio = ratio.min((-0.05 - v[0]) / dl);
        }
    }
    if da != 0.0 {
        if new_a > 0.55 {
            ratio = ratio.min((0.55 - v[1]) / da);
        }
        if new_a < -0.55 {
            ratio = ratio.min((-0.55 - v[1]) / da);
        }
    }
    if db != 0.0 {
        if new_b > 0.55 {
            ratio = ratio.min((0.55 - v[2]) / db);
        }
        if new_b < -0.55 {
            ratio = ratio.min((-0.55 - v[2]) / db);
        }
    }
    ratio = ratio.max(0.0);
    v[0] += dl * ratio;
    v[1] += da * ratio;
    v[2] += db * ratio;
}

/// 3-channel error diffusion with proportional overflow control and gamut clamping.
///
/// The in-gamut fast path (~99.9% of pixels) inlines cleanly with zero calls;
/// out-of-gamut scaling stays in a cold outlined helper to keep code size small.
#[inline(always)]
fn diffuse_err_3ch(
    buf: &mut [[f32; 3]],
    target_idx: usize,
    fraction: f32,
    el: f32,
    ea: f32,
    eb: f32,
    w_mod: f32,
) {
    let f = fraction * w_mod;
    let v = &mut buf[target_idx];
    let dl = el * f;
    let da = ea * f;
    let db = eb * f;
    let new_l = v[0] + dl;
    let new_a = v[1] + da;
    let new_b = v[2] + db;
    if (new_l - 0.5).abs() <= 0.55 && new_a.abs() <= 0.55 && new_b.abs() <= 0.55 {
        v[0] = new_l;
        v[1] = new_a;
        v[2] = new_b;
    } else {
        diffuse_err_3ch_clamp(v, dl, da, db);
    }
}

#[cold]
#[inline(never)]
fn diffuse_err_4ch_clamp(v: &mut [f32; 4], dl: f32, da: f32, db: f32, dal: f32) {
    let new_l = v[0] + dl;
    let new_a = v[1] + da;
    let new_b = v[2] + db;
    let new_al = v[3] + dal;
    let mut ratio = 1.0f32;
    if dl != 0.0 {
        if new_l > 1.05 {
            ratio = ratio.min((1.05 - v[0]) / dl);
        }
        if new_l < -0.05 {
            ratio = ratio.min((-0.05 - v[0]) / dl);
        }
    }
    if da != 0.0 {
        if new_a > 0.55 {
            ratio = ratio.min((0.55 - v[1]) / da);
        }
        if new_a < -0.55 {
            ratio = ratio.min((-0.55 - v[1]) / da);
        }
    }
    if db != 0.0 {
        if new_b > 0.55 {
            ratio = ratio.min((0.55 - v[2]) / db);
        }
        if new_b < -0.55 {
            ratio = ratio.min((-0.55 - v[2]) / db);
        }
    }
    if dal != 0.0 {
        if new_al > 1.05 {
            ratio = ratio.min((1.05 - v[3]) / dal);
        }
        if new_al < -0.05 {
            ratio = ratio.min((-0.05 - v[3]) / dal);
        }
    }
    ratio = ratio.max(0.0);
    v[0] += dl * ratio;
    v[1] += da * ratio;
    v[2] += db * ratio;
    v[3] += dal * ratio;
}

/// 4-channel error diffusion with proportional overflow control and gamut clamping.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn diffuse_err_4ch(
    buf: &mut [[f32; 4]],
    target_idx: usize,
    fraction: f32,
    el: f32,
    ea: f32,
    eb: f32,
    eal: f32,
    w_mod: f32,
) {
    let f = fraction * w_mod;
    let v = &mut buf[target_idx];
    let dl = el * f;
    let da = ea * f;
    let db = eb * f;
    let dal = eal * f;
    let new_l = v[0] + dl;
    let new_a = v[1] + da;
    let new_b = v[2] + db;
    let new_al = v[3] + dal;
    if (new_l - 0.5).abs() <= 0.55
        && new_a.abs() <= 0.55
        && new_b.abs() <= 0.55
        && (new_al - 0.5).abs() <= 0.55
    {
        v[0] = new_l;
        v[1] = new_a;
        v[2] = new_b;
        v[3] = new_al;
    } else {
        diffuse_err_4ch_clamp(v, dl, da, db, dal);
    }
}

#[inline(always)]
fn load_oklab_row(labs: &[OKLab], row_start: usize, dst: &mut [[f32; 3]]) {
    let width = dst.len();
    for (d, src) in dst.iter_mut().zip(&labs[row_start..row_start + width]) {
        *d = [src.l, src.a, src.b];
    }
}

#[inline(always)]
fn load_oklaba_row(
    labs: &[OKLab],
    pixels: &[crate::packed::Rgba8],
    row_start: usize,
    dst: &mut [[f32; 4]],
) {
    let width = dst.len();
    for ((d, lab), p) in dst
        .iter_mut()
        .zip(&labs[row_start..row_start + width])
        .zip(&pixels[row_start..row_start + width])
    {
        *d = [lab.l, lab.a, lab.b, p.a as f32 / 255.0];
    }
}

/// Bundled parameters for dither functions, reducing argument counts.
///
/// Groups the image dimensions, masking weights, palette, dither mode,
/// run priority, dither strength, and optional previous-frame indices
/// that are shared across all dither entry points.
#[derive(Debug, Clone)]
pub struct DitherParams<'a> {
    /// Image width in pixels.
    pub width: usize,
    /// Image height in pixels.
    pub height: usize,
    /// Per-pixel AQ masking weights (length = width * height).
    pub weights: &'a [f32],
    /// Quantized palette to dither against.
    pub palette: &'a Palette,
    /// Dithering algorithm to use.
    pub mode: DitherMode,
    /// Run-length optimization priority.
    pub run_priority: RunPriority,
    /// Error diffusion strength (0.0 = none, 0.5 = half, 1.0 = full).
    pub dither_strength: f32,
    /// Previous frame's index buffer for temporal consistency (APNG).
    pub prev_indices: Option<&'a [u8]>,
    /// Pre-computed OKLab values. If Some, skip batch sRGB→OKLab conversion.
    /// The buffer is copied internally since error diffusion mutates it.
    pub precomputed_labs: Option<&'a [OKLab]>,
}

/// Incoming OKLab error-radius cap (`0.05` radius) for unattenuated Floyd-Steinberg modes.
pub(crate) const MAX_FS_IN_ERR_SQ: f32 = 0.0025;

/// Anisotropic OKLab incoming-error caps for [`DitherMode::FloydSteinbergIgn`] v2:
/// full `0.05` luminance range for smooth gradient dithering, tighter `0.025`
/// chroma circle to suppress chromatic salt spikes.
pub(crate) const MAX_FS_IGN_IN_ERR_L: f32 = 0.05;
pub(crate) const MAX_FS_IGN_IN_ERR_C: f32 = 0.025;
pub(crate) const MAX_FS_IGN_IN_ERR_C_SQ: f32 = MAX_FS_IGN_IN_ERR_C * MAX_FS_IGN_IN_ERR_C;

/// Additive floor (`0.055^2`) for [`DitherMode::FloydSteinbergIgn`] v2's
/// relative jump guard (`d_dith > max(4 * d_orig, floor_sq)`). Pixels whose
/// dithered color stays within `0.055` OKLab of the source skip the second
/// nearest-palette lookup entirely (zero dead zone on smooth ramps).
pub(crate) const FS_IGN_SALT_FLOOR_SQ: f32 = 0.055 * 0.055;

/// Floor-guarded salt protection for [`DitherMode::FloydSteinbergIgn`] v2 (3-channel).
///
/// Returns `(chosen_idx, dist_to_current, salt_guarded)`. Callers must skip
/// run-length bias when `salt_guarded` is true so a rejected salt pixel cannot
/// be reinstated, and scale diffused error by `0.5`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn salt_guard_3ch<T: magetypes::simd::backends::F32x8Convert>(
    token: T,
    palette: &Palette,
    orig: OKLab,
    current: OKLab,
    seed: u8,
    has_cache: bool,
    dith_best: u8,
    dith_dist: f32,
) -> (u8, f32, bool) {
    let entries = palette.entries_oklab();
    let d_dith = orig.distance_sq(entries[dith_best as usize]);
    if d_dith <= FS_IGN_SALT_FLOOR_SQ {
        return (dith_best, dith_dist, false);
    }
    let (orig_idx, d_orig) = if has_cache {
        crate::simd::nearest_seeded_simd(token, palette, orig, seed)
    } else {
        let b = crate::simd::palette_nearest_with_token(token, palette.simd_layout(), orig);
        (b, orig.distance_sq(entries[b as usize]))
    };
    if dith_best == orig_idx || d_dith <= d_orig * 4.0 {
        (dith_best, dith_dist, false)
    } else {
        (
            orig_idx,
            current.distance_sq(entries[orig_idx as usize]),
            true,
        )
    }
}

/// Floor-guarded salt protection for [`DitherMode::FloydSteinbergIgn`] v2 (full-alpha RGBA).
///
/// Returns `(chosen_idx, salt_guarded)`. Callers must skip run-length bias when
/// `salt_guarded` is true and scale diffused error by `0.5`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn salt_guard_4ch<T: magetypes::simd::backends::F32x8Convert>(
    token: T,
    pal_alpha: &crate::simd::PaletteSimdAlpha,
    entries: &[OKLab],
    entries_rgba: &[[u8; 4]],
    orig: OKLab,
    orig_a: f32,
    require_opaque: bool,
    dith_best: u8,
) -> (u8, bool) {
    let q_orig = orig.with_alpha(orig_a);
    let da_dith = entries_rgba[dith_best as usize][3] as f32 / 255.0;
    let d_dith = q_orig.distance_sq(entries[dith_best as usize].with_alpha(da_dith));
    if d_dith <= FS_IGN_SALT_FLOOR_SQ {
        return (dith_best, false);
    }
    let orig_idx =
        crate::simd::nearest_alpha_for_pixel_simd(token, pal_alpha, orig, orig_a, require_opaque);
    let da_orig = entries_rgba[orig_idx as usize][3] as f32 / 255.0;
    let d_orig = q_orig.distance_sq(entries[orig_idx as usize].with_alpha(da_orig));
    if dith_best == orig_idx || d_dith <= d_orig * 4.0 {
        (dith_best, false)
    } else {
        (orig_idx, true)
    }
}

/// Clamp incoming 3D OKLab error anisotropically (`|L| <= 0.05`, `||(a,b)|| <= 0.025`).
#[inline(always)]
pub(crate) fn clamp_fs_ign_in_err_3ch(
    orig: OKLab,
    in_l: f32,
    mut in_a: f32,
    mut in_b: f32,
) -> OKLab {
    let clamped_l = in_l.clamp(-MAX_FS_IGN_IN_ERR_L, MAX_FS_IGN_IN_ERR_L);
    let c2 = in_a * in_a + in_b * in_b;
    if c2 > MAX_FS_IGN_IN_ERR_C_SQ {
        let s = MAX_FS_IGN_IN_ERR_C / c2.sqrt();
        in_a *= s;
        in_b *= s;
    }
    OKLab::new(
        (orig.l + clamped_l).clamp(-0.05, 1.05),
        (orig.a + in_a).clamp(-0.55, 0.55),
        (orig.b + in_b).clamp(-0.55, 0.55),
    )
}

/// Clamp incoming 4D OKLabA error anisotropically (`|L| <= 0.05`, `||(a,b)|| <= 0.025`,
/// `|alpha| <= 0.05`). Pins alpha to `1.0` when `require_opaque` is true.
#[inline(always)]
pub(crate) fn clamp_fs_ign_in_err_4ch(
    orig: OKLab,
    orig_alpha: f32,
    in_l: f32,
    in_a: f32,
    in_b: f32,
    in_al: f32,
    require_opaque: bool,
) -> (OKLab, f32) {
    let lab = clamp_fs_ign_in_err_3ch(orig, in_l, in_a, in_b);
    if require_opaque {
        return (lab, 1.0);
    }
    let clamped_al = in_al.clamp(-MAX_FS_IGN_IN_ERR_L, MAX_FS_IGN_IN_ERR_L);
    (lab, (orig_alpha + clamped_al).clamp(0.0, 1.0))
}

/// Clamp incoming 3D OKLab diffused error to radius `0.05` and apply gamut bounds.
#[inline(always)]
pub(crate) fn clamp_fs_in_err_3ch(
    orig: OKLab,
    mut in_l: f32,
    mut in_a: f32,
    mut in_b: f32,
) -> OKLab {
    let m2 = in_l * in_l + in_a * in_a + in_b * in_b;
    if m2 > MAX_FS_IN_ERR_SQ {
        let s = (MAX_FS_IN_ERR_SQ / m2).sqrt();
        in_l *= s;
        in_a *= s;
        in_b *= s;
    }
    OKLab::new(
        (orig.l + in_l).clamp(-0.05, 1.05),
        (orig.a + in_a).clamp(-0.55, 0.55),
        (orig.b + in_b).clamp(-0.55, 0.55),
    )
}

/// Clamp incoming 4D OKLabA diffused error to radius `0.05` and apply gamut/alpha bounds.
///
/// For fully opaque pixels (`require_opaque == true`), alpha is pinned to `1.0`
/// (`in_al = 0.0`) so clamping reduces identically to [`clamp_fs_in_err_3ch`].
#[inline(always)]
pub(crate) fn clamp_fs_in_err_4ch(
    orig: OKLab,
    orig_alpha: f32,
    mut in_l: f32,
    mut in_a: f32,
    mut in_b: f32,
    in_al: f32,
    require_opaque: bool,
) -> (OKLab, f32) {
    if require_opaque {
        return (clamp_fs_in_err_3ch(orig, in_l, in_a, in_b), 1.0);
    }
    let mut in_al = in_al;
    let m2 = in_l * in_l + in_a * in_a + in_b * in_b + in_al * in_al;
    if m2 > MAX_FS_IN_ERR_SQ {
        let s = (MAX_FS_IN_ERR_SQ / m2).sqrt();
        in_l *= s;
        in_a *= s;
        in_b *= s;
        in_al *= s;
    }
    (
        OKLab::new(
            (orig.l + in_l).clamp(-0.05, 1.05),
            (orig.a + in_a).clamp(-0.55, 0.55),
            (orig.b + in_b).clamp(-0.55, 0.55),
        ),
        (orig_alpha + in_al).clamp(0.0, 1.0),
    )
}

mod adaptive;
mod adaptive_ordered;
mod dither_map;
mod floyd_steinberg;
mod ordered;
mod remap;
#[cfg(test)]
mod tests;

pub(crate) use adaptive_ordered::{
    NeighborTable3ch, NeighborTableAlpha, apply_ordered_run_bias_3ch,
    apply_ordered_run_bias_rgba_alpha, project_pixel_3ch, project_pixel_rgba_alpha,
};
pub(crate) use dither_map::compute_dither_map_row;
pub(crate) use remap::{exact_remap_rgb, exact_remap_rgba};

/// Apply serpentine Floyd-Steinberg error diffusion with AQ modulation.
///
/// `dither_strength` controls the fraction of quantization error to diffuse
/// (0.0 = no dithering, 0.5 = half-strength, 1.0 = standard Floyd-Steinberg).
///
/// Improvements over naive Floyd-Steinberg:
/// - Edge-aware dither map: pixels near edges generate less error, preventing
///   error diffusion from bleeding across color boundaries.
/// - Serpentine scanning: alternates L→R and R→L each row, preventing
///   directional banding artifacts visible at higher dither strengths.
/// - Error magnitude reduction: when accumulated error exceeds a threshold,
///   it's damped by 75% to prevent runaway error accumulation.
/// - OKLab gamut clamping: prevents error-adjusted values from drifting
///   outside the representable color space.
pub fn dither_image(
    pixels: &[crate::packed::Rgb8],
    params: &DitherParams<'_>,
    mpe_acc: Option<&mut MpeAccumulator>,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<u8>> {
    match params.mode {
        DitherMode::None => {
            let indices =
                remap::simple_remap(pixels, params.precomputed_labs, params.palette, stop).at()?;
            if let Some(acc) = mpe_acc {
                remap::measure_remap(pixels, &indices, params, acc, stop, |pixel| {
                    Some([pixel.r, pixel.g, pixel.b])
                })
                .at()?;
            }
            Ok(indices)
        }
        DitherMode::BlueNoise => {
            ordered::dither_image_ordered_noise::<_, false>(pixels, params, mpe_acc, stop).at()
        }
        DitherMode::OrderedIgn => {
            ordered::dither_image_ordered_noise::<_, true>(pixels, params, mpe_acc, stop).at()
        }
        DitherMode::OrderedAdaptive => {
            adaptive_ordered::dither_image_proj_ordered::<_, true>(pixels, params, mpe_acc, stop)
                .at()
        }
        DitherMode::OrderedFast => {
            adaptive_ordered::dither_image_proj_ordered::<_, false>(pixels, params, mpe_acc, stop)
                .at()
        }
        DitherMode::Ordered | DitherMode::FloydSteinberg | DitherMode::FloydSteinbergIgn => {
            floyd_steinberg::dither_image_ordered(
                pixels,
                params,
                params.mode == DitherMode::Ordered,
                params.mode == DitherMode::FloydSteinbergIgn,
                mpe_acc,
                stop,
            )
            .at()
        }
        DitherMode::Adaptive | DitherMode::SierraLite | DitherMode::Linear => {
            adaptive::dither_image_adaptive(pixels, params, mpe_acc, stop).at()
        }
    }
}

/// Apply serpentine Floyd-Steinberg dithering for RGBA images.
/// Transparent pixels pass through unchanged.
pub fn dither_image_rgba(
    pixels: &[crate::packed::Rgba8],
    params: &DitherParams<'_>,
    mpe_acc: Option<&mut MpeAccumulator>,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<u8>> {
    let transparent_index = params.palette.transparent_index();
    let transparent_idx = transparent_index.unwrap_or(0);

    match params.mode {
        DitherMode::None => {
            let indices = remap::simple_remap_rgba(
                pixels,
                params.precomputed_labs,
                params.palette,
                transparent_idx,
                stop,
            )
            .at()?;
            if let Some(acc) = mpe_acc {
                remap::measure_remap(pixels, &indices, params, acc, stop, |pixel| {
                    (pixel.a != 0).then_some([pixel.r, pixel.g, pixel.b])
                })
                .at()?;
            }
            Ok(indices)
        }
        DitherMode::BlueNoise => {
            ordered::dither_image_ordered_noise::<_, false>(pixels, params, mpe_acc, stop).at()
        }
        DitherMode::OrderedIgn => {
            ordered::dither_image_ordered_noise::<_, true>(pixels, params, mpe_acc, stop).at()
        }
        DitherMode::OrderedAdaptive => {
            adaptive_ordered::dither_image_proj_ordered::<_, true>(pixels, params, mpe_acc, stop)
                .at()
        }
        DitherMode::OrderedFast => {
            adaptive_ordered::dither_image_proj_ordered::<_, false>(pixels, params, mpe_acc, stop)
                .at()
        }
        DitherMode::Ordered | DitherMode::FloydSteinberg | DitherMode::FloydSteinbergIgn => {
            floyd_steinberg::dither_image_rgba_ordered(
                pixels,
                params,
                params.mode == DitherMode::Ordered,
                params.mode == DitherMode::FloydSteinbergIgn,
                mpe_acc,
                stop,
            )
            .at()
        }
        DitherMode::Adaptive | DitherMode::SierraLite | DitherMode::Linear => {
            adaptive::dither_image_rgba_adaptive(
                pixels,
                params,
                transparent_index,
                transparent_idx,
                mpe_acc,
                stop,
            )
            .at()
        }
    }
}

/// Alpha-aware serpentine dithering: error diffusion includes alpha channel.
/// Used when the palette has per-entry alpha values (PNG, WebP, JXL, Generic).
pub fn dither_image_rgba_alpha(
    pixels: &[crate::packed::Rgba8],
    params: &DitherParams<'_>,
    mpe_acc: Option<&mut MpeAccumulator>,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<u8>> {
    let transparent_index = params.palette.transparent_index();
    let transparent_idx = transparent_index.unwrap_or(0);

    match params.mode {
        DitherMode::None => {
            let indices = remap::simple_remap_rgba_alpha(
                pixels,
                params.precomputed_labs,
                params.palette,
                transparent_idx,
                stop,
            )
            .at()?;
            if let Some(acc) = mpe_acc {
                remap::measure_remap(pixels, &indices, params, acc, stop, |pixel| {
                    (pixel.a != 0).then_some([pixel.r, pixel.g, pixel.b])
                })
                .at()?;
            }
            Ok(indices)
        }
        DitherMode::BlueNoise => {
            ordered::dither_image_rgba_alpha_blue_noise::<false>(pixels, params, mpe_acc, stop).at()
        }
        DitherMode::OrderedIgn => {
            ordered::dither_image_rgba_alpha_blue_noise::<true>(pixels, params, mpe_acc, stop).at()
        }
        DitherMode::OrderedAdaptive => {
            adaptive_ordered::dither_image_rgba_alpha_proj_ordered::<true>(
                pixels, params, mpe_acc, stop,
            )
            .at()
        }
        DitherMode::OrderedFast => adaptive_ordered::dither_image_rgba_alpha_proj_ordered::<false>(
            pixels, params, mpe_acc, stop,
        )
        .at(),
        DitherMode::Ordered | DitherMode::FloydSteinberg | DitherMode::FloydSteinbergIgn => {
            floyd_steinberg::dither_image_rgba_alpha_ordered(
                pixels,
                params,
                params.mode == DitherMode::Ordered,
                params.mode == DitherMode::FloydSteinbergIgn,
                mpe_acc,
                stop,
            )
            .at()
        }
        DitherMode::Adaptive | DitherMode::SierraLite | DitherMode::Linear => {
            adaptive::dither_image_rgba_alpha_adaptive(
                pixels,
                params,
                transparent_index,
                transparent_idx,
                mpe_acc,
                stop,
            )
            .at()
        }
    }
}
