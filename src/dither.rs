extern crate alloc;
use whereat::ResultAtExt;

use alloc::vec;
use alloc::vec::Vec;

#[allow(unused_imports)]
use num_traits::Float;

use crate::blue_noise;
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
    /// Noise weight perturbation (Ulichney 1987, exact `16/16` error sum) to
    /// break worm and checkerboard limit cycles without hurting exact pixels.
    FloydSteinbergIgn,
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

/// Compute a per-pixel dither ratio based on local edge contrast.
///
/// Pixels near edges (high contrast to neighbors) get reduced dither strength
/// to prevent error diffusion from bleeding across color boundaries. Smooth
/// areas keep full dither strength for clean gradient rendering.
fn compute_dither_map(
    lab_buf: &[OKLab],
    width: usize,
    height: usize,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<f32>> {
    let mut poll = RowPoll::new(width, stop);
    let len = width * height;
    // Append each weight once. A full-image fill here would precede the first poll.
    let mut map = Vec::with_capacity(len);
    let chunk_width = if stop.may_stop() {
        POLL_PIXELS
    } else {
        usize::MAX
    };

    // Thresholds in squared OKLab distance.
    // Below edge_low: fully smooth, ratio = 1.0
    // Above edge_high: hard edge, ratio = min_ratio
    const EDGE_LOW: f32 = 0.003;
    const EDGE_HIGH: f32 = 0.05;
    const MIN_RATIO: f32 = 0.4;
    const INV_RANGE: f32 = 1.0 / (EDGE_HIGH - EDGE_LOW);
    const ATTEN: f32 = 1.0 - MIN_RATIO;

    #[inline(always)]
    fn dist_sq3(a: OKLab, b: OKLab) -> f32 {
        let dl = a.l - b.l;
        let da = a.a - b.a;
        let db = a.b - b.b;
        dl * dl + da * da + db * db
    }

    #[inline(always)]
    fn edge_weight(max_dist_sq: f32) -> f32 {
        if max_dist_sq > EDGE_LOW {
            let t = ((max_dist_sq - EDGE_LOW) * INV_RANGE).min(1.0);
            1.0 - t * ATTEN
        } else {
            1.0
        }
    }

    for y in 0..height {
        poll.check(y, stop)?;
        let row = y * width;
        let cur = &lab_buf[row..row + width];
        for (block, chunk) in cur.chunks(chunk_width).enumerate() {
            if block != 0 {
                crate::error::check_stop(stop)?;
            }
            let start = block * chunk_width;
            let end = start + chunk.len();
            if y > 0 && y + 1 < height && width >= 3 {
                let prev = &lab_buf[row - width..row];
                let next = &lab_buf[row + width..row + 2 * width];
                // Only the two image edges lack a neighbor. Chunk edges
                // must see the same pixels as the uninterrupted row.
                if start == 0 {
                    map.push(edge_weight(
                        dist_sq3(cur[0], cur[1])
                            .max(dist_sq3(cur[0], prev[0]))
                            .max(dist_sq3(cur[0], next[0])),
                    ));
                }
                map.extend((start.max(1)..end.min(width - 1)).map(|x| {
                    let c = cur[x];
                    edge_weight(
                        dist_sq3(c, cur[x - 1])
                            .max(dist_sq3(c, cur[x + 1]))
                            .max(dist_sq3(c, prev[x]))
                            .max(dist_sq3(c, next[x])),
                    )
                }));
                if end == width {
                    let x = width - 1;
                    map.push(edge_weight(
                        dist_sq3(cur[x], cur[x - 1])
                            .max(dist_sq3(cur[x], prev[x]))
                            .max(dist_sq3(cur[x], next[x])),
                    ));
                }
            } else {
                for x in start..end {
                    let c = cur[x];
                    let mut d = 0.0f32;
                    if x > 0 {
                        d = d.max(dist_sq3(c, cur[x - 1]));
                    }
                    if x + 1 < width {
                        d = d.max(dist_sq3(c, cur[x + 1]));
                    }
                    if y > 0 {
                        d = d.max(dist_sq3(c, lab_buf[row + x - width]));
                    }
                    if y + 1 < height {
                        d = d.max(dist_sq3(c, lab_buf[row + x + width]));
                    }
                    map.push(edge_weight(d));
                }
            }
        }
    }

    Ok(map)
}

/// Compute one row of the edge-aware dither map directly from `&[OKLab]` into
/// an L1-resident scratch buffer using hoisted `f32x8` SIMD on interior pixels.
#[inline(always)]
fn compute_dither_map_row<T: magetypes::simd::backends::F32x8Convert>(
    token: T,
    labs: &[OKLab],
    width: usize,
    height: usize,
    y: usize,
    out_row: &mut [f32],
) {
    use magetypes::simd::generic::f32x8;

    const EDGE_LOW: f32 = 0.003;
    const EDGE_HIGH: f32 = 0.05;
    const MIN_RATIO: f32 = 0.4;
    const INV_RANGE: f32 = 1.0 / (EDGE_HIGH - EDGE_LOW);
    const ATTEN: f32 = 1.0 - MIN_RATIO;

    #[inline(always)]
    fn edge_weight(max_dist_sq: f32) -> f32 {
        if max_dist_sq > EDGE_LOW {
            let t = ((max_dist_sq - EDGE_LOW) * INV_RANGE).min(1.0);
            1.0 - t * ATTEN
        } else {
            1.0
        }
    }

    let row = y * width;
    if y > 0 && y + 1 < height && width >= 3 {
        let prev_row = &labs[row - width..row];
        let cur_row = &labs[row..row + width];
        let next_row = &labs[row + width..row + 2 * width];

        let c0 = cur_row[0];
        let d0 = c0
            .distance_sq(cur_row[1])
            .max(c0.distance_sq(prev_row[0]))
            .max(c0.distance_sq(next_row[0]));
        out_row[0] = edge_weight(d0);

        let v_low = f32x8::splat_t(token, EDGE_LOW);
        let v_inv = f32x8::splat_t(token, INV_RANGE);
        let v_atten = f32x8::splat_t(token, ATTEN);
        let v_zero = f32x8::splat_t(token, 0.0);
        let v_one = f32x8::splat_t(token, 1.0);

        let simd_end = width - 1;
        let mut x = 1usize;
        while x + 8 <= simd_end {
            let mut cl = [0.0f32; 8];
            let mut ca = [0.0f32; 8];
            let mut cb = [0.0f32; 8];
            let mut ll = [0.0f32; 8];
            let mut la = [0.0f32; 8];
            let mut lb = [0.0f32; 8];
            let mut rl = [0.0f32; 8];
            let mut ra = [0.0f32; 8];
            let mut rb = [0.0f32; 8];
            let mut ul = [0.0f32; 8];
            let mut ua = [0.0f32; 8];
            let mut ub = [0.0f32; 8];
            let mut dl = [0.0f32; 8];
            let mut da = [0.0f32; 8];
            let mut db = [0.0f32; 8];
            for i in 0..8 {
                let xi = x + i;
                let c = cur_row[xi];
                let l = cur_row[xi - 1];
                let r = cur_row[xi + 1];
                let u = prev_row[xi];
                let d = next_row[xi];
                cl[i] = c.l;
                ca[i] = c.a;
                cb[i] = c.b;
                ll[i] = l.l;
                la[i] = l.a;
                lb[i] = l.b;
                rl[i] = r.l;
                ra[i] = r.a;
                rb[i] = r.b;
                ul[i] = u.l;
                ua[i] = u.a;
                ub[i] = u.b;
                dl[i] = d.l;
                da[i] = d.a;
                db[i] = d.b;
            }
            let vcl = f32x8::from_array_t(token, cl);
            let vca = f32x8::from_array_t(token, ca);
            let vcb = f32x8::from_array_t(token, cb);

            let d_left = {
                let x0 = vcl - f32x8::from_array_t(token, ll);
                let x1 = vca - f32x8::from_array_t(token, la);
                let x2 = vcb - f32x8::from_array_t(token, lb);
                x0 * x0 + x1 * x1 + x2 * x2
            };
            let d_right = {
                let x0 = vcl - f32x8::from_array_t(token, rl);
                let x1 = vca - f32x8::from_array_t(token, ra);
                let x2 = vcb - f32x8::from_array_t(token, rb);
                x0 * x0 + x1 * x1 + x2 * x2
            };
            let d_up = {
                let x0 = vcl - f32x8::from_array_t(token, ul);
                let x1 = vca - f32x8::from_array_t(token, ua);
                let x2 = vcb - f32x8::from_array_t(token, ub);
                x0 * x0 + x1 * x1 + x2 * x2
            };
            let d_down = {
                let x0 = vcl - f32x8::from_array_t(token, dl);
                let x1 = vca - f32x8::from_array_t(token, da);
                let x2 = vcb - f32x8::from_array_t(token, db);
                x0 * x0 + x1 * x1 + x2 * x2
            };
            let max_d = d_left.max(d_right).max(d_up).max(d_down);
            let t = ((max_d - v_low) * v_inv).max(v_zero).min(v_one);
            let w = v_one - t * v_atten;
            out_row[x..x + 8].copy_from_slice(&w.to_array());
            x += 8;
        }
        while x < simd_end {
            let c = cur_row[x];
            let d = c
                .distance_sq(cur_row[x - 1])
                .max(c.distance_sq(cur_row[x + 1]))
                .max(c.distance_sq(prev_row[x]))
                .max(c.distance_sq(next_row[x]));
            out_row[x] = edge_weight(d);
            x += 1;
        }

        let last = width - 1;
        let cl = cur_row[last];
        let dl = cl
            .distance_sq(cur_row[last - 1])
            .max(cl.distance_sq(prev_row[last]))
            .max(cl.distance_sq(next_row[last]));
        out_row[last] = edge_weight(dl);
    } else {
        for (x, slot) in out_row.iter_mut().enumerate().take(width) {
            let idx = row + x;
            let c = labs[idx];
            let mut max_dist_sq = 0.0f32;
            if x > 0 {
                max_dist_sq = max_dist_sq.max(c.distance_sq(labs[idx - 1]));
            }
            if x + 1 < width {
                max_dist_sq = max_dist_sq.max(c.distance_sq(labs[idx + 1]));
            }
            if y > 0 {
                max_dist_sq = max_dist_sq.max(c.distance_sq(labs[idx - width]));
            }
            if y + 1 < height {
                max_dist_sq = max_dist_sq.max(c.distance_sq(labs[idx + width]));
            }
            *slot = edge_weight(max_dist_sq);
        }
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
    let DitherParams {
        palette,
        mode,
        run_priority,
        dither_strength,
        precomputed_labs,
        ..
    } = *params;
    if mode == DitherMode::None {
        let indices = simple_remap(pixels, palette, stop).at()?;
        if let Some(acc) = mpe_acc {
            measure_remap(pixels, &indices, params, acc, stop, |pixel| {
                Some([pixel.r, pixel.g, pixel.b])
            })
            .at()?;
        }
        return Ok(indices);
    }

    if mode == DitherMode::BlueNoise {
        return dither_image_blue_noise::<false>(pixels, params, mpe_acc, stop).at();
    }

    if mode == DitherMode::OrderedIgn {
        return dither_image_blue_noise::<true>(pixels, params, mpe_acc, stop).at();
    }

    if matches!(
        mode,
        DitherMode::Ordered | DitherMode::FloydSteinberg | DitherMode::FloydSteinbergIgn
    ) {
        return dither_image_ordered(
            pixels,
            params,
            mode == DitherMode::Ordered,
            mode == DitherMode::FloydSteinbergIgn,
            mpe_acc,
            stop,
        )
        .at();
    }

    let run_bias = run_priority.bias();
    let linear = mode == DitherMode::Linear;

    // Borrow precomputed OKLab directly or convert once via SIMD.
    // Error diffusion uses a 2-row L1-resident ring buffer instead of copying
    // the entire image into a mutable full-frame buffer.
    let owned_labs;
    let labs: &[OKLab] = if let Some(labs) = precomputed_labs {
        labs
    } else {
        owned_labs =
            crate::simd::batch_oklab_with_transform_and_stop(pixels, palette.transform(), stop)
                .at()?;
        &owned_labs
    };

    let mut indices = vec![0u8; pixels.len()];

    // Feature gates by dither strength:
    // - Serpentine + dither map: always on for Adaptive/SierraLite, off for Linear
    // - Undithered fallback: > 0.4 (prevents hue-shift speckles at high strength)
    // - Error damping: > 0.3 (prevents runaway accumulation)
    // Linear mode disables all of these for maximum row coherence.
    let use_fallback = !linear && dither_strength > 0.4;
    let use_damping = !linear && dither_strength > 0.3;

    // Error magnitude threshold — errors beyond this get damped.
    let max_err_sq = 0.005 * dither_strength;

    let adaptive = matches!(
        mode,
        DitherMode::Adaptive | DitherMode::SierraLite | DitherMode::Linear
    );
    let use_sierra = mode == DitherMode::SierraLite;

    archmage::attuned!(
        dither_image_rows_tier(
            pixels,
            labs,
            &mut indices,
            params,
            run_bias,
            linear,
            use_fallback,
            use_damping,
            max_err_sq,
            adaptive,
            use_sierra,
            mpe_acc,
            stop
        ),
        [_v3, _neon, _wasm128, _scalar]
    )?;

    Ok(indices)
}

/// Register-carried serpentine Adaptive Floyd-Steinberg (`SIERRA = false`) or
/// Sierra Lite (`SIERRA = true`) loop for the common RGB calls (cached palette,
/// no temporal lock, no inline MPE, non-linear).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn dither_adaptive_fast_rows<
    T: magetypes::simd::backends::F32x8Convert,
    const SIERRA: bool,
    const RUN_BIAS: bool,
>(
    token: T,
    pixels: &[crate::packed::Rgb8],
    labs: &[OKLab],
    weights: &[f32],
    palette: &Palette,
    width: usize,
    height: usize,
    run_bias: f32,
    dither_strength: f32,
    use_fallback: bool,
    use_damping: bool,
    max_err_sq: f32,
    indices: &mut [u8],
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    let entries = palette.entries_oklab();
    let half_min_sep = palette.half_min_sep_sq();
    let mut cur_err = vec![[0.0f32; 3]; width];
    let mut next_err = vec![[0.0f32; 3]; width];
    let mut dither_map_row = vec![1.0f32; width];
    let mut poll = RowPoll::new(width, stop);

    for y in 0..height {
        poll.check(y, stop)?;
        compute_dither_map_row(token, labs, width, height, y, &mut dither_map_row);

        let row_start = y * width;
        let row_px = &pixels[row_start..row_start + width];
        let row_labs = &labs[row_start..row_start + width];
        let row_w = &weights[row_start..row_start + width];
        let row_idx = &mut indices[row_start..row_start + width];
        let has_next = y + 1 < height;

        let mut carry_l = 0.0f32;
        let mut carry_a = 0.0f32;
        let mut carry_b = 0.0f32;
        let mut nr_prev_l = 0.0f32;
        let mut nr_prev_a = 0.0f32;
        let mut nr_prev_b = 0.0f32;
        let mut nr_curr_l = 0.0f32;
        let mut nr_curr_a = 0.0f32;
        let mut nr_curr_b = 0.0f32;
        let mut prev_index: Option<u8> = None;

        macro_rules! process_pixel {
            ($x:expr) => {{
                let x = $x;
                let orig_lab = row_labs[x];
                let ce = cur_err[x];
                let w_in = row_w[x];
                let cur_l = (orig_lab.l + (ce[0] + carry_l) * w_in).clamp(-0.05, 1.05);
                let cur_a = (orig_lab.a + (ce[1] + carry_a) * w_in).clamp(-0.55, 0.55);
                let cur_b = (orig_lab.b + (ce[2] + carry_b) * w_in).clamp(-0.55, 0.55);
                let current = OKLab::new(cur_l, cur_a, cur_b);

                let p = row_px[x];
                let seed = palette.nearest_cached(p.r, p.g, p.b);
                let (dithered_best, dithered_dist) =
                    crate::simd::nearest_seeded_oklab_fallback_simd(token, palette, current, seed);

                let (best, best_dist) = if use_fallback {
                    let d_dithered = orig_lab.distance_sq(entries[dithered_best as usize]);
                    if d_dithered < half_min_sep[dithered_best as usize] {
                        (dithered_best, dithered_dist)
                    } else {
                        let (undithered_best, d_undithered) =
                            crate::simd::nearest_seeded_simd(token, palette, orig_lab, seed);
                        if dithered_best == undithered_best || d_dithered <= d_undithered * 4.0 {
                            (dithered_best, dithered_dist)
                        } else if RUN_BIAS {
                            (
                                undithered_best,
                                current.distance_sq(entries[undithered_best as usize]),
                            )
                        } else {
                            (undithered_best, 0.0)
                        }
                    }
                } else {
                    (dithered_best, dithered_dist)
                };

                let chosen = if RUN_BIAS {
                    let threshold = run_bias * best_dist * 2.0 * (1.1 - w_in);
                    let mut alt_idx = best;
                    if let Some(prev) = prev_index {
                        let d = current.distance_sq(entries[prev as usize]);
                        if d < best_dist + threshold && d < best_dist {
                            alt_idx = prev;
                        }
                    }
                    prev_index = Some(alt_idx);
                    alt_idx
                } else {
                    best
                };

                row_idx[x] = chosen;
                let chosen_lab = entries[chosen as usize];
                let scale = dither_strength * dither_map_row[x];
                let mut err_l = (cur_l - chosen_lab.l) * scale;
                let mut err_a = (cur_a - chosen_lab.a) * scale;
                let mut err_b = (cur_b - chosen_lab.b) * scale;

                if use_damping {
                    let err_mag = err_l * err_l + err_a * err_a + err_b * err_b;
                    if err_mag > max_err_sq {
                        err_l *= 0.75;
                        err_a *= 0.75;
                        err_b *= 0.75;
                    }
                }

                let w_right = if SIERRA { 0.5 } else { 7.0 / 16.0 };
                carry_l = err_l * w_right;
                carry_a = err_a * w_right;
                carry_b = err_b * w_right;
                (err_l, err_a, err_b)
            }};
        }

        if y % 2 == 0 {
            for x in 0..width {
                RowPoll::check_step(x, stop)?;
                let (err_l, err_a, err_b) = process_pixel!(x);
                if has_next {
                    if SIERRA {
                        let q_l = err_l * 0.25;
                        let q_a = err_a * 0.25;
                        let q_b = err_b * 0.25;
                        if x > 0 {
                            next_err[x - 1] = [nr_prev_l + q_l, nr_prev_a + q_a, nr_prev_b + q_b];
                        }
                        nr_prev_l = q_l;
                        nr_prev_a = q_a;
                        nr_prev_b = q_b;
                    } else {
                        if x > 0 {
                            next_err[x - 1] = [
                                nr_prev_l + err_l * (3.0 / 16.0),
                                nr_prev_a + err_a * (3.0 / 16.0),
                                nr_prev_b + err_b * (3.0 / 16.0),
                            ];
                        }
                        nr_prev_l = nr_curr_l + err_l * (5.0 / 16.0);
                        nr_prev_a = nr_curr_a + err_a * (5.0 / 16.0);
                        nr_prev_b = nr_curr_b + err_b * (5.0 / 16.0);
                        nr_curr_l = err_l * (1.0 / 16.0);
                        nr_curr_a = err_a * (1.0 / 16.0);
                        nr_curr_b = err_b * (1.0 / 16.0);
                    }
                }
            }
            if has_next {
                next_err[width - 1] = [nr_prev_l, nr_prev_a, nr_prev_b];
            }
        } else {
            for x in (0..width).rev() {
                RowPoll::check_step(width - 1 - x, stop)?;
                let (err_l, err_a, err_b) = process_pixel!(x);
                if has_next {
                    if SIERRA {
                        let q_l = err_l * 0.25;
                        let q_a = err_a * 0.25;
                        let q_b = err_b * 0.25;
                        if x + 1 < width {
                            next_err[x + 1] = [nr_prev_l + q_l, nr_prev_a + q_a, nr_prev_b + q_b];
                        }
                        nr_prev_l = q_l;
                        nr_prev_a = q_a;
                        nr_prev_b = q_b;
                    } else {
                        if x + 1 < width {
                            next_err[x + 1] = [
                                nr_prev_l + err_l * (3.0 / 16.0),
                                nr_prev_a + err_a * (3.0 / 16.0),
                                nr_prev_b + err_b * (3.0 / 16.0),
                            ];
                        }
                        nr_prev_l = nr_curr_l + err_l * (5.0 / 16.0);
                        nr_prev_a = nr_curr_a + err_a * (5.0 / 16.0);
                        nr_prev_b = nr_curr_b + err_b * (5.0 / 16.0);
                        nr_curr_l = err_l * (1.0 / 16.0);
                        nr_curr_a = err_a * (1.0 / 16.0);
                        nr_curr_b = err_b * (1.0 / 16.0);
                    }
                }
            }
            if has_next {
                next_err[0] = [nr_prev_l, nr_prev_a, nr_prev_b];
            }
        }
        core::mem::swap(&mut cur_err, &mut next_err);
    }

    Ok(())
}

#[allow(clippy::too_many_arguments, unused_mut)]
#[archmage::attune(_*_t)]
fn dither_image_rows_tier(
    token: Token,
    pixels: &[crate::packed::Rgb8],
    labs: &[OKLab],
    indices: &mut [u8],
    params: &DitherParams<'_>,
    run_bias: f32,
    linear: bool,
    use_fallback: bool,
    use_damping: bool,
    max_err_sq: f32,
    adaptive: bool,
    use_sierra: bool,
    mut mpe_acc: Option<&mut MpeAccumulator>,
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    let DitherParams {
        width,
        height,
        weights,
        palette,
        dither_strength,
        prev_indices,
        ..
    } = *params;
    if width == 0 || height == 0 {
        return Ok(());
    }
    let has_cache = palette.has_nn_cache();

    if has_cache && !linear && adaptive && prev_indices.is_none() && mpe_acc.is_none() {
        return match (use_sierra, run_bias > 0.0) {
            (false, false) => dither_adaptive_fast_rows::<_, false, false>(
                token,
                pixels,
                labs,
                weights,
                palette,
                width,
                height,
                run_bias,
                dither_strength,
                use_fallback,
                use_damping,
                max_err_sq,
                indices,
                stop,
            ),
            (false, true) => dither_adaptive_fast_rows::<_, false, true>(
                token,
                pixels,
                labs,
                weights,
                palette,
                width,
                height,
                run_bias,
                dither_strength,
                use_fallback,
                use_damping,
                max_err_sq,
                indices,
                stop,
            ),
            (true, false) => dither_adaptive_fast_rows::<_, true, false>(
                token,
                pixels,
                labs,
                weights,
                palette,
                width,
                height,
                run_bias,
                dither_strength,
                use_fallback,
                use_damping,
                max_err_sq,
                indices,
                stop,
            ),
            (true, true) => dither_adaptive_fast_rows::<_, true, true>(
                token,
                pixels,
                labs,
                weights,
                palette,
                width,
                height,
                run_bias,
                dither_strength,
                use_fallback,
                use_damping,
                max_err_sq,
                indices,
                stop,
            ),
        };
    }

    let entries = palette.entries_oklab();
    let half_min_sep = palette.half_min_sep_sq();

    let mut cur_row = vec![[0.0f32; 3]; width];
    let mut next_row = vec![[0.0f32; 3]; width];
    let mut dither_map_row = if linear {
        Vec::new()
    } else {
        vec![1.0f32; width]
    };
    load_oklab_row(labs, 0, &mut cur_row);

    let mut poll = RowPoll::new(width, stop);
    for y in 0..height {
        poll.check(y, stop)?;
        let row_start = y * width;
        let next_row_start = row_start + width;
        if y + 1 < height {
            load_oklab_row(labs, next_row_start, &mut next_row);
        }
        if !linear {
            compute_dither_map_row(token, labs, width, height, y, &mut dither_map_row);
        }

        // Serpentine: even rows L→R, odd rows R→L. Linear: always L→R.
        let forward = linear || y % 2 == 0;
        let mut prev_index: Option<u8> = None;

        for x_step in 0..width {
            RowPoll::check_step(x_step, stop)?;
            let x = if forward { x_step } else { width - 1 - x_step };
            let idx = row_start + x;
            let current = OKLab::new(cur_row[x][0], cur_row[x][1], cur_row[x][2]);

            let p = pixels[idx];
            let orig_lab = labs[idx];
            let seed = if has_cache || prev_indices.is_some() {
                palette.nearest_cached(p.r, p.g, p.b)
            } else {
                0
            };

            // Temporal clamping: if undithered nearest matches prev frame, lock it
            let locked = prev_indices.is_some_and(|pi| seed == pi[idx]);

            let chosen = if locked {
                prev_indices.unwrap()[idx]
            } else {
                let (dithered_best, dithered_dist) = if has_cache {
                    crate::simd::nearest_seeded_oklab_fallback_simd(token, palette, current, seed)
                } else {
                    let b = crate::simd::palette_nearest_with_token(
                        token,
                        palette.simd_layout(),
                        current,
                    );
                    (b, current.distance_sq(entries[b as usize]))
                };

                let (best, best_dist) = if use_fallback {
                    let d_dithered = orig_lab.distance_sq(entries[dithered_best as usize]);
                    if d_dithered < half_min_sep[dithered_best as usize] {
                        (dithered_best, dithered_dist)
                    } else {
                        let (undithered_best, d_undithered) = if has_cache {
                            crate::simd::nearest_seeded_simd(token, palette, orig_lab, seed)
                        } else {
                            let b = crate::simd::palette_nearest_with_token(
                                token,
                                palette.simd_layout(),
                                orig_lab,
                            );
                            (b, orig_lab.distance_sq(entries[b as usize]))
                        };
                        if dithered_best == undithered_best || d_dithered <= d_undithered * 4.0 {
                            (dithered_best, dithered_dist)
                        } else {
                            (
                                undithered_best,
                                current.distance_sq(entries[undithered_best as usize]),
                            )
                        }
                    }
                } else {
                    (dithered_best, dithered_dist)
                };

                if run_bias > 0.0 {
                    let w = weights[idx];
                    let threshold = run_bias * best_dist * 2.0 * (1.1 - w);

                    // Collect candidates: horizontal (prev) and vertical (above)
                    let mut alt_idx = best;
                    let mut alt_dist = best_dist;

                    if let Some(prev) = prev_index {
                        let d = current.distance_sq(entries[prev as usize]);
                        if d < best_dist + threshold && d < alt_dist {
                            alt_idx = prev;
                            alt_dist = d;
                        }
                    }

                    // Vertical bias (Linear only): prefer above-row index for
                    // PNG Up filter — zero residual when index matches above.
                    if linear && y > 0 {
                        let above = indices[(y - 1) * width + x];
                        let d = current.distance_sq(entries[above as usize]);
                        if d < best_dist + threshold && d < alt_dist {
                            alt_idx = above;
                        }
                    }

                    alt_idx
                } else {
                    best
                }
            };

            indices[idx] = chosen;
            prev_index = Some(chosen);

            let chosen_lab = entries[chosen as usize];

            if let Some(acc) = mpe_acc.as_deref_mut() {
                acc.accumulate_xy(x, y, orig_lab, chosen_lab, weights[idx]);
            }

            // Error diffusion: flows through both locked and unlocked pixels
            let scale = if linear {
                dither_strength
            } else {
                dither_strength * dither_map_row[x]
            };
            let mut err_l = (current.l - chosen_lab.l) * scale;
            let mut err_a = (current.a - chosen_lab.a) * scale;
            let mut err_b = (current.b - chosen_lab.b) * scale;

            if use_damping {
                let err_mag = err_l * err_l + err_a * err_a + err_b * err_b;
                if err_mag > max_err_sq {
                    err_l *= 0.75;
                    err_a *= 0.75;
                    err_b *= 0.75;
                }
            }

            let diffuse_err = diffuse_err_3ch;

            if use_sierra {
                diffuse_kernel_3ch_2row!(
                    forward,
                    x,
                    y,
                    width,
                    height,
                    next_row_start,
                    cur_row,
                    next_row,
                    diffuse_err,
                    weights,
                    adaptive,
                    err_l,
                    err_a,
                    err_b,
                    2.0 / 4.0,
                    1.0 / 4.0,
                    1.0 / 4.0
                );
            } else {
                diffuse_kernel_3ch_2row!(
                    forward,
                    x,
                    y,
                    width,
                    height,
                    next_row_start,
                    cur_row,
                    next_row,
                    diffuse_err,
                    weights,
                    adaptive,
                    err_l,
                    err_a,
                    err_b,
                    7.0 / 16.0,
                    3.0 / 16.0,
                    5.0 / 16.0,
                    1.0 / 16.0
                );
            }
        }
        core::mem::swap(&mut cur_row, &mut next_row);
    }

    Ok(())
}

/// Apply serpentine Floyd-Steinberg dithering for RGBA images.
/// Transparent pixels pass through unchanged.
pub fn dither_image_rgba(
    pixels: &[crate::packed::Rgba8],
    params: &DitherParams<'_>,
    mpe_acc: Option<&mut MpeAccumulator>,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<u8>> {
    let DitherParams {
        palette,
        mode,
        run_priority,
        dither_strength,
        precomputed_labs,
        ..
    } = *params;
    let transparent_index = palette.transparent_index();
    let transparent_idx = transparent_index.unwrap_or(0);

    if mode == DitherMode::None {
        let indices = simple_remap_rgba(pixels, palette, transparent_idx, stop).at()?;
        if let Some(acc) = mpe_acc {
            measure_remap(pixels, &indices, params, acc, stop, |pixel| {
                (pixel.a != 0).then_some([pixel.r, pixel.g, pixel.b])
            })
            .at()?;
        }
        return Ok(indices);
    }

    if mode == DitherMode::BlueNoise {
        return dither_image_rgba_blue_noise::<false>(pixels, params, mpe_acc, stop).at();
    }

    if mode == DitherMode::OrderedIgn {
        return dither_image_rgba_blue_noise::<true>(pixels, params, mpe_acc, stop).at();
    }

    if matches!(
        mode,
        DitherMode::Ordered | DitherMode::FloydSteinberg | DitherMode::FloydSteinbergIgn
    ) {
        return dither_image_rgba_ordered(
            pixels,
            params,
            mode == DitherMode::Ordered,
            mode == DitherMode::FloydSteinbergIgn,
            mpe_acc,
            stop,
        )
        .at();
    }

    let run_bias = run_priority.bias();
    let linear = mode == DitherMode::Linear;
    let max_err_sq = 0.005 * dither_strength;
    let adaptive = matches!(
        mode,
        DitherMode::Adaptive | DitherMode::SierraLite | DitherMode::Linear
    );
    let use_fallback = !linear && dither_strength > 0.4;
    let use_damping = !linear && dither_strength > 0.3;
    let use_sierra = mode == DitherMode::SierraLite;

    let owned_labs;
    let labs: &[OKLab] = if let Some(labs) = precomputed_labs {
        labs
    } else {
        owned_labs =
            crate::simd::batch_oklab_with_transform_and_stop(pixels, palette.transform(), stop)
                .at()?;
        &owned_labs
    };

    let mut indices = vec![0u8; pixels.len()];

    archmage::attuned!(
        dither_image_rgba_rows_tier(
            pixels,
            labs,
            &mut indices,
            params,
            transparent_index,
            transparent_idx,
            run_bias,
            linear,
            use_fallback,
            use_damping,
            max_err_sq,
            adaptive,
            use_sierra,
            mpe_acc,
            stop
        ),
        [_v3, _neon, _wasm128, _scalar]
    )?;

    Ok(indices)
}

#[allow(clippy::too_many_arguments, unused_mut)]
#[archmage::attune(_*_t)]
fn dither_image_rgba_rows_tier(
    token: Token,
    pixels: &[crate::packed::Rgba8],
    labs: &[OKLab],
    indices: &mut [u8],
    params: &DitherParams<'_>,
    transparent_index: Option<u8>,
    transparent_idx: u8,
    run_bias: f32,
    linear: bool,
    use_fallback: bool,
    use_damping: bool,
    max_err_sq: f32,
    adaptive: bool,
    use_sierra: bool,
    mut mpe_acc: Option<&mut MpeAccumulator>,
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    let DitherParams {
        width,
        height,
        weights,
        palette,
        dither_strength,
        prev_indices,
        ..
    } = *params;
    if width == 0 || height == 0 {
        return Ok(());
    }
    let has_cache = palette.has_nn_cache();
    let entries = palette.entries_oklab();
    let half_min_sep = palette.half_min_sep_sq();

    let mut cur_row = vec![[0.0f32; 3]; width];
    let mut next_row = vec![[0.0f32; 3]; width];
    let mut dither_map_row = if linear {
        Vec::new()
    } else {
        vec![1.0f32; width]
    };
    load_oklab_row(labs, 0, &mut cur_row);

    let mut poll = RowPoll::new(width, stop);
    for y in 0..height {
        poll.check(y, stop)?;
        let row_start = y * width;
        let next_row_start = row_start + width;
        if y + 1 < height {
            load_oklab_row(labs, next_row_start, &mut next_row);
        }
        if !linear {
            compute_dither_map_row(token, labs, width, height, y, &mut dither_map_row);
        }

        let forward = linear || y % 2 == 0;
        let mut prev_index: Option<u8> = None;

        for x_step in 0..width {
            RowPoll::check_step(x_step, stop)?;
            let x = if forward { x_step } else { width - 1 - x_step };
            let idx = row_start + x;

            if pixels[idx].a == 0 {
                indices[idx] = transparent_idx;
                prev_index = Some(transparent_idx);
                continue;
            }

            let current = OKLab::new(cur_row[x][0], cur_row[x][1], cur_row[x][2]);
            let p = pixels[idx];
            let orig_lab = labs[idx];
            let seed = if has_cache || prev_indices.is_some() {
                palette.nearest_cached(p.r, p.g, p.b)
            } else {
                0
            };

            // Temporal clamping: if undithered nearest matches prev frame, lock it
            let locked = prev_indices.is_some_and(|pi| seed == pi[idx]);

            let chosen = if locked {
                prev_indices.unwrap()[idx]
            } else {
                let (dithered_best, dithered_dist) = if has_cache {
                    crate::simd::nearest_seeded_oklab_fallback_simd(token, palette, current, seed)
                } else {
                    let b = crate::simd::palette_nearest_with_token(
                        token,
                        palette.simd_layout(),
                        current,
                    );
                    (b, current.distance_sq(entries[b as usize]))
                };

                let (best, best_dist) = if use_fallback {
                    let d_dithered = orig_lab.distance_sq(entries[dithered_best as usize]);
                    if d_dithered < half_min_sep[dithered_best as usize] {
                        (dithered_best, dithered_dist)
                    } else {
                        let (undithered_best, d_undithered) = if has_cache {
                            crate::simd::nearest_seeded_simd(token, palette, orig_lab, seed)
                        } else {
                            let b = crate::simd::palette_nearest_with_token(
                                token,
                                palette.simd_layout(),
                                orig_lab,
                            );
                            (b, orig_lab.distance_sq(entries[b as usize]))
                        };
                        if dithered_best == undithered_best || d_dithered <= d_undithered * 4.0 {
                            (dithered_best, dithered_dist)
                        } else {
                            (
                                undithered_best,
                                current.distance_sq(entries[undithered_best as usize]),
                            )
                        }
                    }
                } else {
                    (dithered_best, dithered_dist)
                };

                if run_bias > 0.0 {
                    let w = weights[idx];
                    let threshold = run_bias * best_dist * 2.0 * (1.1 - w);

                    let mut alt_idx = best;
                    let mut alt_dist = best_dist;

                    if let Some(prev) = prev_index
                        && Some(prev) != transparent_index
                    {
                        let d = current.distance_sq(entries[prev as usize]);
                        if d < best_dist + threshold && d < alt_dist {
                            alt_idx = prev;
                            alt_dist = d;
                        }
                    }

                    if linear && y > 0 {
                        let above = indices[(y - 1) * width + x];
                        if Some(above) != transparent_index {
                            let d = current.distance_sq(entries[above as usize]);
                            if d < best_dist + threshold && d < alt_dist {
                                alt_idx = above;
                            }
                        }
                    }

                    alt_idx
                } else {
                    best
                }
            };

            indices[idx] = chosen;
            prev_index = Some(chosen);

            let chosen_lab = entries[chosen as usize];

            if let Some(acc) = mpe_acc.as_deref_mut() {
                acc.accumulate_xy(x, y, orig_lab, chosen_lab, weights[idx]);
            }

            // Error diffusion: flows through both locked and unlocked pixels
            let scale = if linear {
                dither_strength
            } else {
                dither_strength * dither_map_row[x]
            };
            let mut err_l = (current.l - chosen_lab.l) * scale;
            let mut err_a = (current.a - chosen_lab.a) * scale;
            let mut err_b = (current.b - chosen_lab.b) * scale;

            if use_damping {
                let err_mag = err_l * err_l + err_a * err_a + err_b * err_b;
                if err_mag > max_err_sq {
                    err_l *= 0.75;
                    err_a *= 0.75;
                    err_b *= 0.75;
                }
            }

            let diffuse_err = diffuse_err_3ch;

            if use_sierra {
                diffuse_kernel_3ch_opaque_2row!(
                    forward,
                    x,
                    y,
                    width,
                    height,
                    next_row_start,
                    cur_row,
                    next_row,
                    diffuse_err,
                    weights,
                    adaptive,
                    pixels,
                    err_l,
                    err_a,
                    err_b,
                    2.0 / 4.0,
                    1.0 / 4.0,
                    1.0 / 4.0
                );
            } else {
                diffuse_kernel_3ch_opaque_2row!(
                    forward,
                    x,
                    y,
                    width,
                    height,
                    next_row_start,
                    cur_row,
                    next_row,
                    diffuse_err,
                    weights,
                    adaptive,
                    pixels,
                    err_l,
                    err_a,
                    err_b,
                    7.0 / 16.0,
                    3.0 / 16.0,
                    5.0 / 16.0,
                    1.0 / 16.0
                );
            }
        }
        core::mem::swap(&mut cur_row, &mut next_row);
    }

    Ok(())
}

/// Alpha-aware serpentine dithering: error diffusion includes alpha channel.
/// Used when the palette has per-entry alpha values (PNG, WebP, JXL, Generic).
pub fn dither_image_rgba_alpha(
    pixels: &[crate::packed::Rgba8],
    params: &DitherParams<'_>,
    mpe_acc: Option<&mut MpeAccumulator>,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<u8>> {
    let DitherParams {
        palette,
        mode,
        run_priority,
        dither_strength,
        precomputed_labs,
        ..
    } = *params;
    let transparent_index = palette.transparent_index();
    let transparent_idx = transparent_index.unwrap_or(0);

    if mode == DitherMode::None {
        let indices = simple_remap_rgba_alpha(pixels, palette, transparent_idx, stop).at()?;
        if let Some(acc) = mpe_acc {
            measure_remap(pixels, &indices, params, acc, stop, |pixel| {
                (pixel.a != 0).then_some([pixel.r, pixel.g, pixel.b])
            })
            .at()?;
        }
        return Ok(indices);
    }

    if mode == DitherMode::BlueNoise {
        return dither_image_rgba_alpha_blue_noise::<false>(pixels, params, mpe_acc, stop).at();
    }

    if mode == DitherMode::OrderedIgn {
        return dither_image_rgba_alpha_blue_noise::<true>(pixels, params, mpe_acc, stop).at();
    }

    if matches!(
        mode,
        DitherMode::Ordered | DitherMode::FloydSteinberg | DitherMode::FloydSteinbergIgn
    ) {
        return dither_image_rgba_alpha_ordered(
            pixels,
            params,
            mode == DitherMode::Ordered,
            mode == DitherMode::FloydSteinbergIgn,
            mpe_acc,
            stop,
        )
        .at();
    }

    let run_bias = run_priority.bias();
    let linear = mode == DitherMode::Linear;
    let max_err_sq = 0.005 * dither_strength;
    let adaptive = matches!(
        mode,
        DitherMode::Adaptive | DitherMode::SierraLite | DitherMode::Linear
    );
    let use_fallback = !linear && dither_strength > 0.4;
    let use_damping = !linear && dither_strength > 0.3;
    let use_sierra = mode == DitherMode::SierraLite;

    let owned_labs;
    let labs: &[OKLab] = if let Some(labs) = precomputed_labs {
        labs
    } else {
        owned_labs =
            crate::simd::batch_oklab_with_transform_and_stop(pixels, palette.transform(), stop)
                .at()?;
        &owned_labs
    };

    let pal_alpha = crate::simd::PaletteSimdAlpha::from_palette(palette);
    let mut indices = vec![0u8; pixels.len()];

    archmage::attuned!(
        dither_image_rgba_alpha_rows_tier(
            pixels,
            labs,
            &pal_alpha,
            &mut indices,
            params,
            transparent_index,
            transparent_idx,
            run_bias,
            linear,
            use_fallback,
            use_damping,
            max_err_sq,
            adaptive,
            use_sierra,
            mpe_acc,
            stop
        ),
        [_v3, _neon, _wasm128, _scalar]
    )?;

    Ok(indices)
}

#[allow(clippy::too_many_arguments, unused_mut)]
#[archmage::attune(_*_t)]
fn dither_image_rgba_alpha_rows_tier(
    token: Token,
    pixels: &[crate::packed::Rgba8],
    labs: &[OKLab],
    pal_alpha: &crate::simd::PaletteSimdAlpha,
    indices: &mut [u8],
    params: &DitherParams<'_>,
    transparent_index: Option<u8>,
    transparent_idx: u8,
    run_bias: f32,
    linear: bool,
    use_fallback: bool,
    use_damping: bool,
    max_err_sq: f32,
    adaptive: bool,
    use_sierra: bool,
    mut mpe_acc: Option<&mut MpeAccumulator>,
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    let DitherParams {
        width,
        height,
        weights,
        palette,
        dither_strength,
        prev_indices,
        ..
    } = *params;
    if width == 0 || height == 0 {
        return Ok(());
    }
    let entries = palette.entries_oklab();
    let entries_rgba = palette.entries_rgba();
    let half_min_sep = palette.half_min_sep_sq();
    let has_opaque_entries = pal_alpha.has_opaque_entries();

    let mut cur_row = vec![[0.0f32; 4]; width];
    let mut next_row = vec![[0.0f32; 4]; width];
    let mut dither_map_row = if linear {
        Vec::new()
    } else {
        vec![1.0f32; width]
    };
    load_oklaba_row(labs, pixels, 0, &mut cur_row);

    let mut poll = RowPoll::new(width, stop);
    for y in 0..height {
        poll.check(y, stop)?;
        let row_start = y * width;
        let next_row_start = row_start + width;
        if y + 1 < height {
            load_oklaba_row(labs, pixels, next_row_start, &mut next_row);
        }
        if !linear {
            compute_dither_map_row(token, labs, width, height, y, &mut dither_map_row);
        }

        let forward = linear || y % 2 == 0;
        let mut prev_index: Option<u8> = None;

        for x_step in 0..width {
            RowPoll::check_step(x_step, stop)?;
            let x = if forward { x_step } else { width - 1 - x_step };
            let idx = row_start + x;

            // Fully transparent
            if pixels[idx].a == 0 {
                indices[idx] = transparent_idx;
                prev_index = Some(transparent_idx);
                continue;
            }

            let cur = cur_row[x];
            let current = OKLab::new(cur[0], cur[1], cur[2]);
            let require_opaque = pixels[idx].a == 255;
            let current_alpha = if require_opaque { 1.0 } else { cur[3] };
            let orig_lab = labs[idx];
            let orig_alpha = pixels[idx].a as f32 / 255.0;

            let mut undithered_cached: Option<u8> = None;
            let locked = if let Some(pi) = prev_indices {
                let u = crate::simd::nearest_alpha_for_pixel_simd(
                    token,
                    pal_alpha,
                    orig_lab,
                    orig_alpha,
                    require_opaque,
                );
                undithered_cached = Some(u);
                u == pi[idx]
            } else {
                false
            };

            let chosen = if locked {
                prev_indices.unwrap()[idx]
            } else {
                let dithered_best = crate::simd::nearest_alpha_for_pixel_simd(
                    token,
                    pal_alpha,
                    current,
                    current_alpha,
                    require_opaque,
                );
                let orig_laba = orig_lab.with_alpha(orig_alpha);

                let best = if use_fallback {
                    if require_opaque && has_opaque_entries {
                        // Exact opaque Voronoi skip: `dithered_best` is opaque and
                        // `half_min_sep[dithered_best]` is a lower bound on the squared
                        // half-distance to any other opaque entry (where 4D == 3D).
                        let d_dithered = orig_lab.distance_sq(entries[dithered_best as usize]);
                        if d_dithered < half_min_sep[dithered_best as usize] {
                            dithered_best
                        } else {
                            let undithered_nearest = undithered_cached.unwrap_or_else(|| {
                                crate::simd::nearest_alpha_for_pixel_simd(
                                    token, pal_alpha, orig_lab, 1.0, true,
                                )
                            });
                            if dithered_best == undithered_nearest {
                                dithered_best
                            } else {
                                let d_undithered =
                                    orig_lab.distance_sq(entries[undithered_nearest as usize]);
                                if d_dithered <= d_undithered * 4.0 {
                                    dithered_best
                                } else {
                                    undithered_nearest
                                }
                            }
                        }
                    } else {
                        let db_a = entries_rgba[dithered_best as usize][3] as f32 / 255.0;
                        let d_dithered =
                            orig_laba.distance_sq(entries[dithered_best as usize].with_alpha(db_a));
                        let undithered_nearest = undithered_cached.unwrap_or_else(|| {
                            crate::simd::nearest_alpha_for_pixel_simd(
                                token,
                                pal_alpha,
                                orig_lab,
                                orig_alpha,
                                require_opaque,
                            )
                        });
                        if dithered_best == undithered_nearest {
                            dithered_best
                        } else {
                            let un_a = entries_rgba[undithered_nearest as usize][3] as f32 / 255.0;
                            let d_undithered = orig_laba
                                .distance_sq(entries[undithered_nearest as usize].with_alpha(un_a));
                            if d_dithered <= d_undithered * 4.0 {
                                dithered_best
                            } else {
                                undithered_nearest
                            }
                        }
                    }
                } else {
                    dithered_best
                };

                if run_bias > 0.0 {
                    let cur_laba = current.with_alpha(current_alpha);
                    let best_a = entries_rgba[best as usize][3] as f32 / 255.0;
                    let best_dist = cur_laba.distance_sq(entries[best as usize].with_alpha(best_a));
                    let w = weights[idx];
                    let threshold = run_bias * best_dist * 2.0 * (1.1 - w);

                    let mut alt_idx = best;
                    let mut alt_dist = best_dist;

                    if let Some(prev) = prev_index
                        && Some(prev) != transparent_index
                    {
                        let pa_u8 = entries_rgba[prev as usize][3];
                        if pa_u8 > 0 && (!require_opaque || pa_u8 == 255) {
                            let d = cur_laba.distance_sq(
                                entries[prev as usize].with_alpha(pa_u8 as f32 / 255.0),
                            );
                            if d < best_dist + threshold && d < alt_dist {
                                alt_idx = prev;
                                alt_dist = d;
                            }
                        }
                    }

                    if linear && y > 0 {
                        let above = indices[(y - 1) * width + x];
                        if Some(above) != transparent_index {
                            let aa_u8 = entries_rgba[above as usize][3];
                            if aa_u8 > 0 && (!require_opaque || aa_u8 == 255) {
                                let d = cur_laba.distance_sq(
                                    entries[above as usize].with_alpha(aa_u8 as f32 / 255.0),
                                );
                                if d < best_dist + threshold && d < alt_dist {
                                    alt_idx = above;
                                }
                            }
                        }
                    }

                    alt_idx
                } else {
                    best
                }
            };

            indices[idx] = chosen;
            prev_index = Some(chosen);

            let chosen_lab = entries[chosen as usize];
            let chosen_alpha = entries_rgba[chosen as usize][3] as f32 / 255.0;

            if let Some(acc) = mpe_acc.as_deref_mut() {
                acc.accumulate_xy(x, y, orig_lab, chosen_lab, weights[idx]);
            }

            // Error diffusion: flows through both locked and unlocked pixels
            let scale = if linear {
                dither_strength
            } else {
                dither_strength * dither_map_row[x]
            };
            let mut err_l = (current.l - chosen_lab.l) * scale;
            let mut err_a = (current.a - chosen_lab.a) * scale;
            let mut err_b = (current.b - chosen_lab.b) * scale;
            let mut err_al = (current_alpha - chosen_alpha) * scale;

            if use_damping {
                let err_mag = err_l * err_l + err_a * err_a + err_b * err_b;
                if err_mag > max_err_sq {
                    err_l *= 0.75;
                    err_a *= 0.75;
                    err_b *= 0.75;
                    err_al *= 0.75;
                }
            }

            let diffuse_err = diffuse_err_4ch;

            if use_sierra {
                diffuse_kernel_4ch_opaque_2row!(
                    forward,
                    x,
                    y,
                    width,
                    height,
                    next_row_start,
                    cur_row,
                    next_row,
                    diffuse_err,
                    weights,
                    adaptive,
                    pixels,
                    err_l,
                    err_a,
                    err_b,
                    err_al,
                    2.0 / 4.0,
                    1.0 / 4.0,
                    1.0 / 4.0
                );
            } else {
                diffuse_kernel_4ch_opaque_2row!(
                    forward,
                    x,
                    y,
                    width,
                    height,
                    next_row_start,
                    cur_row,
                    next_row,
                    diffuse_err,
                    weights,
                    adaptive,
                    pixels,
                    err_l,
                    err_a,
                    err_b,
                    err_al,
                    7.0 / 16.0,
                    3.0 / 16.0,
                    5.0 / 16.0,
                    1.0 / 16.0
                );
            }
        }
        core::mem::swap(&mut cur_row, &mut next_row);
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Ordered (fast) dithering — streamlined OKLab Floyd-Steinberg
// ---------------------------------------------------------------------------

/// Fast OKLab Floyd-Steinberg dithering for RGB images.
///
/// Uses fast_cbrt batch conversion, serpentine scan, no edge-aware dither map,
/// no error damping, no undithered fallback. Error is diffused via the standard
/// FS kernel (7/16, 3/16, 5/16, 1/16) in OKLab space using a full-image buffer
/// for maximum quality.
fn dither_image_ordered(
    pixels: &[crate::packed::Rgb8],
    params: &DitherParams<'_>,
    adaptive: bool,
    ign_jitter: bool,
    mpe_acc: Option<&mut MpeAccumulator>,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<u8>> {
    let run_bias = params.run_priority.bias();
    let mut indices = vec![0u8; pixels.len()];

    archmage::attuned!(
        dither_image_ordered_rows_tier(
            pixels,
            &mut indices,
            params,
            run_bias,
            adaptive,
            ign_jitter,
            mpe_acc,
            stop
        ),
        [_v3, _neon, _wasm128, _scalar]
    )?;

    Ok(indices)
}

/// Incoming OKLab error-radius cap (`0.05` radius) for unattenuated Floyd-Steinberg modes.
pub(crate) const MAX_FS_IN_ERR_SQ: f32 = 0.0025;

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

/// Register-carried serpentine Floyd-Steinberg loop over precomputed OKLab rows.
///
/// Carries the horizontal 7/16 error and the 2-slot below-row error pipeline in
/// registers, reducing memory traffic from 5 loads + 5 stores per pixel to
/// 2 loads + 1 store per pixel and eliminating `load_oklab_row` copies.
/// When `ADAPTIVE` is true, applies `weights[idx]` once on incoming error via
/// distributivity `(e_left + e_above) * w[idx]`.
/// When `IGN_JITTER` is true, applies Ulichney (1987) weight perturbation driven
/// by fixed-point Interleaved Gradient Noise (`(7+d, 3-d, 5-d, 1+d)/16`, exact sum 1.0).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn dither_ordered_fast_rows<
    T: magetypes::simd::backends::F32x8Convert,
    const ADAPTIVE: bool,
    const RUN_BIAS: bool,
    const IGN_JITTER: bool,
>(
    token: T,
    pixels: &[crate::packed::Rgb8],
    labs: &[OKLab],
    weights: &[f32],
    palette: &Palette,
    width: usize,
    height: usize,
    run_bias: f32,
    dither_strength: f32,
    indices: &mut [u8],
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    let entries = palette.entries_oklab();
    let mut cur_err = vec![[0.0f32; 3]; width];
    let mut next_err = vec![[0.0f32; 3]; width];
    let mut poll = RowPoll::new(width, stop);

    for y in 0..height {
        poll.check(y, stop)?;
        let row_start = y * width;
        let row_px = &pixels[row_start..row_start + width];
        let row_labs = &labs[row_start..row_start + width];
        let row_w = if ADAPTIVE || RUN_BIAS {
            &weights[row_start..row_start + width]
        } else {
            &[]
        };
        let row_idx = &mut indices[row_start..row_start + width];
        let has_next = y + 1 < height;

        let mut carry_l = 0.0f32;
        let mut carry_a = 0.0f32;
        let mut carry_b = 0.0f32;
        let mut nr_prev_l = 0.0f32;
        let mut nr_prev_a = 0.0f32;
        let mut nr_prev_b = 0.0f32;
        let mut nr_curr_l = 0.0f32;
        let mut nr_curr_a = 0.0f32;
        let mut nr_curr_b = 0.0f32;
        let mut prev_index: Option<u8> = None;
        let mut ign = blue_noise::IgnRow::new(y, width, y % 2 == 0);

        macro_rules! process_pixel {
            ($x:expr, $forward:expr) => {{
                let x = $x;
                let lab = row_labs[x];
                let ce = cur_err[x];
                let w_in = if ADAPTIVE { row_w[x] } else { 1.0 };
                let in_l = (ce[0] + carry_l) * w_in;
                let in_a = (ce[1] + carry_a) * w_in;
                let in_b = (ce[2] + carry_b) * w_in;
                let current = if !ADAPTIVE {
                    clamp_fs_in_err_3ch(lab, in_l, in_a, in_b)
                } else {
                    OKLab::new(
                        (lab.l + in_l).clamp(-0.05, 1.05),
                        (lab.a + in_a).clamp(-0.55, 0.55),
                        (lab.b + in_b).clamp(-0.55, 0.55),
                    )
                };

                let p = row_px[x];
                let seed = palette.nearest_cached(p.r, p.g, p.b);
                let (best, best_dist) =
                    crate::simd::nearest_seeded_oklab_fallback_simd(token, palette, current, seed);

                let chosen = if RUN_BIAS {
                    let threshold = run_bias * best_dist * 2.0 * (1.1 - row_w[x]);
                    let mut alt_idx = best;
                    if let Some(prev) = prev_index {
                        let d = current.distance_sq(entries[prev as usize]);
                        if d < best_dist + threshold && d < best_dist {
                            alt_idx = prev;
                        }
                    }
                    prev_index = Some(alt_idx);
                    alt_idx
                } else {
                    best
                };

                row_idx[x] = chosen;

                let chosen_lab = entries[chosen as usize];
                let err_l = (current.l - chosen_lab.l) * dither_strength;
                let err_a = (current.a - chosen_lab.a) * dither_strength;
                let err_b = (current.b - chosen_lab.b) * dither_strength;

                let (w_r, w_bl, w_b, w_br) = if IGN_JITTER {
                    blue_noise::fs_ign_weights(ign.next($forward))
                } else {
                    (7.0 / 16.0, 3.0 / 16.0, 5.0 / 16.0, 1.0 / 16.0)
                };

                carry_l = err_l * w_r;
                carry_a = err_a * w_r;
                carry_b = err_b * w_r;
                (err_l, err_a, err_b, w_bl, w_b, w_br)
            }};
        }

        if y % 2 == 0 {
            for x in 0..width {
                RowPoll::check_step(x, stop)?;
                let (err_l, err_a, err_b, w_bl, w_b, w_br) = process_pixel!(x, true);
                if has_next {
                    if x > 0 {
                        next_err[x - 1] = [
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
            if has_next {
                next_err[width - 1] = [nr_prev_l, nr_prev_a, nr_prev_b];
            }
        } else {
            for x in (0..width).rev() {
                RowPoll::check_step(width - 1 - x, stop)?;
                let (err_l, err_a, err_b, w_bl, w_b, w_br) = process_pixel!(x, false);
                if has_next {
                    if x + 1 < width {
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
            if has_next {
                next_err[0] = [nr_prev_l, nr_prev_a, nr_prev_b];
            }
        }
        core::mem::swap(&mut cur_err, &mut next_err);
    }

    Ok(())
}

#[allow(clippy::too_many_arguments, unused_mut)]
#[archmage::attune(_*_t)]
fn dither_image_ordered_rows_tier(
    token: Token,
    pixels: &[crate::packed::Rgb8],
    indices: &mut [u8],
    params: &DitherParams<'_>,
    run_bias: f32,
    adaptive: bool,
    ign_jitter: bool,
    mut mpe_acc: Option<&mut MpeAccumulator>,
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    let DitherParams {
        width,
        height,
        weights,
        palette,
        dither_strength,
        prev_indices,
        precomputed_labs,
        ..
    } = *params;
    if width == 0 || height == 0 {
        return Ok(());
    }
    let has_cache = palette.has_nn_cache();

    // Fast path for the common `Quality::Fast` and `OptimizeFor::Quality` calls:
    // precomputed OKLab + cached palette + no temporal lock + no inline MPE.
    if let Some(labs) = precomputed_labs
        && has_cache
        && prev_indices.is_none()
        && mpe_acc.is_none()
    {
        return match (adaptive, run_bias > 0.0, ign_jitter) {
            (true, false, _) => dither_ordered_fast_rows::<_, true, false, false>(
                token,
                pixels,
                labs,
                weights,
                palette,
                width,
                height,
                run_bias,
                dither_strength,
                indices,
                stop,
            ),
            (true, true, _) => dither_ordered_fast_rows::<_, true, true, false>(
                token,
                pixels,
                labs,
                weights,
                palette,
                width,
                height,
                run_bias,
                dither_strength,
                indices,
                stop,
            ),
            (false, false, false) => dither_ordered_fast_rows::<_, false, false, false>(
                token,
                pixels,
                labs,
                weights,
                palette,
                width,
                height,
                run_bias,
                dither_strength,
                indices,
                stop,
            ),
            (false, true, false) => dither_ordered_fast_rows::<_, false, true, false>(
                token,
                pixels,
                labs,
                weights,
                palette,
                width,
                height,
                run_bias,
                dither_strength,
                indices,
                stop,
            ),
            (false, false, true) => dither_ordered_fast_rows::<_, false, false, true>(
                token,
                pixels,
                labs,
                weights,
                palette,
                width,
                height,
                run_bias,
                dither_strength,
                indices,
                stop,
            ),
            (false, true, true) => dither_ordered_fast_rows::<_, false, true, true>(
                token,
                pixels,
                labs,
                weights,
                palette,
                width,
                height,
                run_bias,
                dither_strength,
                indices,
                stop,
            ),
        };
    }

    if ign_jitter {
        dither_ordered_fallback_rows::<_, true>(
            token, pixels, indices, params, run_bias, adaptive, mpe_acc, stop,
        )
    } else {
        dither_ordered_fallback_rows::<_, false>(
            token, pixels, indices, params, run_bias, adaptive, mpe_acc, stop,
        )
    }
}

#[allow(clippy::too_many_arguments, unused_mut)]
#[inline(always)]
fn dither_ordered_fallback_rows<
    T: magetypes::simd::backends::F32x8Convert,
    const IGN_JITTER: bool,
>(
    token: T,
    pixels: &[crate::packed::Rgb8],
    indices: &mut [u8],
    params: &DitherParams<'_>,
    run_bias: f32,
    adaptive: bool,
    mut mpe_acc: Option<&mut MpeAccumulator>,
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    let DitherParams {
        width,
        height,
        weights,
        palette,
        dither_strength,
        prev_indices,
        precomputed_labs,
        ..
    } = *params;
    let has_cache = palette.has_nn_cache();
    let entries = palette.entries_oklab();

    let mut cur_row = vec![[0.0f32; 3]; width];
    let mut next_row = vec![[0.0f32; 3]; width];
    if let Some(labs) = precomputed_labs {
        load_oklab_row(labs, 0, &mut cur_row);
    } else {
        crate::simd::batch_oklab_with_transform_slice(
            &pixels[..width],
            palette.transform(),
            &mut cur_row,
        );
    }

    let mut poll = RowPoll::new(width, stop);
    for y in 0..height {
        poll.check(y, stop)?;
        let row_start = y * width;
        let next_row_start = row_start + width;
        if y + 1 < height {
            if let Some(labs) = precomputed_labs {
                load_oklab_row(labs, next_row_start, &mut next_row);
            } else {
                crate::simd::batch_oklab_with_transform_slice(
                    &pixels[next_row_start..next_row_start + width],
                    palette.transform(),
                    &mut next_row,
                );
            }
        }

        let forward = y % 2 == 0;
        let mut prev_index: Option<u8> = None;
        let mut ign = blue_noise::IgnRow::new(y, width, forward);

        for x_step in 0..width {
            RowPoll::check_step(x_step, stop)?;
            let x = if forward { x_step } else { width - 1 - x_step };
            let idx = row_start + x;
            let p = pixels[idx];
            let current = if !adaptive {
                let orig = precomputed_labs.map_or_else(
                    || palette.transform().rgb8_to_oklab(p.r, p.g, p.b),
                    |labs| labs[idx],
                );
                clamp_fs_in_err_3ch(
                    orig,
                    cur_row[x][0] - orig.l,
                    cur_row[x][1] - orig.a,
                    cur_row[x][2] - orig.b,
                )
            } else {
                OKLab::new(cur_row[x][0], cur_row[x][1], cur_row[x][2])
            };
            let seed = if has_cache || prev_indices.is_some() {
                palette.nearest_cached(p.r, p.g, p.b)
            } else {
                0
            };

            // Temporal clamping
            let locked = prev_indices.is_some_and(|pi| seed == pi[idx]);

            let chosen = if locked {
                prev_indices.unwrap()[idx]
            } else {
                let (best, best_dist) = if has_cache {
                    crate::simd::nearest_seeded_oklab_fallback_simd(token, palette, current, seed)
                } else {
                    let b = crate::simd::palette_nearest_with_token(
                        token,
                        palette.simd_layout(),
                        current,
                    );
                    (b, current.distance_sq(entries[b as usize]))
                };

                if run_bias > 0.0 {
                    let w = weights[idx];
                    let threshold = run_bias * best_dist * 2.0 * (1.1 - w);

                    let mut alt_idx = best;
                    let mut alt_dist = best_dist;

                    if let Some(prev) = prev_index {
                        let d = current.distance_sq(entries[prev as usize]);
                        if d < best_dist + threshold && d < alt_dist {
                            alt_idx = prev;
                            alt_dist = d;
                        }
                    }
                    let _ = alt_dist;

                    alt_idx
                } else {
                    best
                }
            };

            indices[idx] = chosen;
            prev_index = Some(chosen);

            let chosen_lab = entries[chosen as usize];

            if let Some(acc) = mpe_acc.as_deref_mut() {
                let orig_lab = precomputed_labs.map_or_else(
                    || palette.transform().rgb8_to_oklab(p.r, p.g, p.b),
                    |labs| labs[idx],
                );
                acc.accumulate_xy(x, y, orig_lab, chosen_lab, weights[idx]);
            }

            // Error diffusion — no damping, no dither map modulation
            let err_l = (current.l - chosen_lab.l) * dither_strength;
            let err_a = (current.a - chosen_lab.a) * dither_strength;
            let err_b = (current.b - chosen_lab.b) * dither_strength;

            let (w_r, w_bl, w_b, w_br) = if IGN_JITTER {
                blue_noise::fs_ign_weights(ign.next(forward))
            } else {
                (7.0 / 16.0, 3.0 / 16.0, 5.0 / 16.0, 1.0 / 16.0)
            };

            diffuse_kernel_3ch_2row!(
                forward,
                x,
                y,
                width,
                height,
                next_row_start,
                cur_row,
                next_row,
                diffuse_err_3ch,
                weights,
                adaptive,
                err_l,
                err_a,
                err_b,
                w_r,
                w_bl,
                w_b,
                w_br
            );
        }
        core::mem::swap(&mut cur_row, &mut next_row);
    }

    Ok(())
}

/// Fast OKLab Floyd-Steinberg dithering for RGBA images (binary transparency).
fn dither_image_rgba_ordered(
    pixels: &[crate::packed::Rgba8],
    params: &DitherParams<'_>,
    adaptive: bool,
    ign_jitter: bool,
    mpe_acc: Option<&mut MpeAccumulator>,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<u8>> {
    let transparent_index = params.palette.transparent_index();
    let transparent_idx = transparent_index.unwrap_or(0);
    let run_bias = params.run_priority.bias();
    let mut indices = vec![0u8; pixels.len()];

    archmage::attuned!(
        dither_image_rgba_ordered_rows_tier(
            pixels,
            &mut indices,
            params,
            transparent_index,
            transparent_idx,
            run_bias,
            adaptive,
            ign_jitter,
            mpe_acc,
            stop
        ),
        [_v3, _neon, _wasm128, _scalar]
    )?;

    Ok(indices)
}

#[allow(clippy::too_many_arguments, unused_mut)]
#[inline(always)]
fn dither_rgba_ordered_rows<T: magetypes::simd::backends::F32x8Convert, const IGN_JITTER: bool>(
    token: T,
    pixels: &[crate::packed::Rgba8],
    indices: &mut [u8],
    params: &DitherParams<'_>,
    transparent_index: Option<u8>,
    transparent_idx: u8,
    run_bias: f32,
    adaptive: bool,
    mut mpe_acc: Option<&mut MpeAccumulator>,
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    let DitherParams {
        width,
        height,
        weights,
        palette,
        dither_strength,
        prev_indices,
        precomputed_labs,
        ..
    } = *params;
    if width == 0 || height == 0 {
        return Ok(());
    }
    let has_cache = palette.has_nn_cache();
    let entries = palette.entries_oklab();

    let mut cur_row = vec![[0.0f32; 3]; width];
    let mut next_row = vec![[0.0f32; 3]; width];
    if let Some(labs) = precomputed_labs {
        load_oklab_row(labs, 0, &mut cur_row);
    } else {
        crate::simd::batch_oklab_with_transform_slice(
            &pixels[..width],
            palette.transform(),
            &mut cur_row,
        );
    }

    let mut poll = RowPoll::new(width, stop);
    for y in 0..height {
        poll.check(y, stop)?;
        let row_start = y * width;
        let next_row_start = row_start + width;
        if y + 1 < height {
            if let Some(labs) = precomputed_labs {
                load_oklab_row(labs, next_row_start, &mut next_row);
            } else {
                crate::simd::batch_oklab_with_transform_slice(
                    &pixels[next_row_start..next_row_start + width],
                    palette.transform(),
                    &mut next_row,
                );
            }
        }

        let forward = y % 2 == 0;
        let mut prev_index: Option<u8> = None;
        let mut ign = blue_noise::IgnRow::new(y, width, forward);

        for x_step in 0..width {
            RowPoll::check_step(x_step, stop)?;
            let x = if forward { x_step } else { width - 1 - x_step };
            let idx = row_start + x;

            if pixels[idx].a == 0 {
                if IGN_JITTER {
                    ign.advance(forward);
                }
                indices[idx] = transparent_idx;
                prev_index = Some(transparent_idx);
                continue;
            }

            let p = pixels[idx];
            let current = if !adaptive {
                let orig = precomputed_labs.map_or_else(
                    || palette.transform().rgb8_to_oklab(p.r, p.g, p.b),
                    |labs| labs[idx],
                );
                clamp_fs_in_err_3ch(
                    orig,
                    cur_row[x][0] - orig.l,
                    cur_row[x][1] - orig.a,
                    cur_row[x][2] - orig.b,
                )
            } else {
                OKLab::new(cur_row[x][0], cur_row[x][1], cur_row[x][2])
            };
            let seed = if has_cache || prev_indices.is_some() {
                palette.nearest_cached(p.r, p.g, p.b)
            } else {
                0
            };

            let locked = prev_indices.is_some_and(|pi| seed == pi[idx]);

            let chosen = if locked {
                prev_indices.unwrap()[idx]
            } else {
                let (best, best_dist) = if has_cache {
                    crate::simd::nearest_seeded_oklab_fallback_simd(token, palette, current, seed)
                } else {
                    let b = crate::simd::palette_nearest_with_token(
                        token,
                        palette.simd_layout(),
                        current,
                    );
                    (b, current.distance_sq(entries[b as usize]))
                };

                if run_bias > 0.0 {
                    let w = weights[idx];
                    let threshold = run_bias * best_dist * 2.0 * (1.1 - w);

                    let mut alt_idx = best;
                    let mut alt_dist = best_dist;

                    if let Some(prev) = prev_index
                        && Some(prev) != transparent_index
                    {
                        let d = current.distance_sq(entries[prev as usize]);
                        if d < best_dist + threshold && d < alt_dist {
                            alt_idx = prev;
                            alt_dist = d;
                        }
                    }
                    let _ = alt_dist;

                    alt_idx
                } else {
                    best
                }
            };

            indices[idx] = chosen;
            prev_index = Some(chosen);

            let chosen_lab = entries[chosen as usize];

            if let Some(acc) = mpe_acc.as_deref_mut() {
                let orig_lab = precomputed_labs.map_or_else(
                    || palette.transform().rgb8_to_oklab(p.r, p.g, p.b),
                    |labs| labs[idx],
                );
                acc.accumulate_xy(x, y, orig_lab, chosen_lab, weights[idx]);
            }

            let err_l = (current.l - chosen_lab.l) * dither_strength;
            let err_a = (current.a - chosen_lab.a) * dither_strength;
            let err_b = (current.b - chosen_lab.b) * dither_strength;

            let (w_r, w_bl, w_b, w_br) = if IGN_JITTER {
                blue_noise::fs_ign_weights(ign.next(forward))
            } else {
                (7.0 / 16.0, 3.0 / 16.0, 5.0 / 16.0, 1.0 / 16.0)
            };

            diffuse_kernel_3ch_opaque_2row!(
                forward,
                x,
                y,
                width,
                height,
                next_row_start,
                cur_row,
                next_row,
                diffuse_err_3ch,
                weights,
                adaptive,
                pixels,
                err_l,
                err_a,
                err_b,
                w_r,
                w_bl,
                w_b,
                w_br
            );
        }
        core::mem::swap(&mut cur_row, &mut next_row);
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[archmage::attune(_*_t)]
fn dither_image_rgba_ordered_rows_tier(
    token: Token,
    pixels: &[crate::packed::Rgba8],
    indices: &mut [u8],
    params: &DitherParams<'_>,
    transparent_index: Option<u8>,
    transparent_idx: u8,
    run_bias: f32,
    adaptive: bool,
    ign_jitter: bool,
    mpe_acc: Option<&mut MpeAccumulator>,
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    if ign_jitter {
        dither_rgba_ordered_rows::<_, true>(
            token,
            pixels,
            indices,
            params,
            transparent_index,
            transparent_idx,
            run_bias,
            adaptive,
            mpe_acc,
            stop,
        )
    } else {
        dither_rgba_ordered_rows::<_, false>(
            token,
            pixels,
            indices,
            params,
            transparent_index,
            transparent_idx,
            run_bias,
            adaptive,
            mpe_acc,
            stop,
        )
    }
}

/// Fast OKLab Floyd-Steinberg dithering for RGBA with full alpha quantization.
fn dither_image_rgba_alpha_ordered(
    pixels: &[crate::packed::Rgba8],
    params: &DitherParams<'_>,
    adaptive: bool,
    ign_jitter: bool,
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
        dither_image_rgba_alpha_ordered_rows_tier(
            pixels,
            labs,
            &pal_alpha,
            &mut indices,
            params,
            transparent_index,
            transparent_idx,
            run_bias,
            adaptive,
            ign_jitter,
            mpe_acc,
            stop
        ),
        [_v3, _neon, _wasm128, _scalar]
    )?;

    Ok(indices)
}

#[allow(clippy::too_many_arguments, unused_mut)]
#[inline(always)]
fn dither_rgba_alpha_ordered_rows<
    T: magetypes::simd::backends::F32x8Convert,
    const IGN_JITTER: bool,
>(
    token: T,
    pixels: &[crate::packed::Rgba8],
    labs: &[OKLab],
    pal_alpha: &crate::simd::PaletteSimdAlpha,
    indices: &mut [u8],
    params: &DitherParams<'_>,
    transparent_index: Option<u8>,
    transparent_idx: u8,
    run_bias: f32,
    adaptive: bool,
    mut mpe_acc: Option<&mut MpeAccumulator>,
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    let DitherParams {
        width,
        height,
        weights,
        palette,
        dither_strength,
        prev_indices,
        ..
    } = *params;
    if width == 0 || height == 0 {
        return Ok(());
    }
    let entries = palette.entries_oklab();
    let entries_rgba = palette.entries_rgba();

    let mut cur_row = vec![[0.0f32; 4]; width];
    let mut next_row = vec![[0.0f32; 4]; width];
    load_oklaba_row(labs, pixels, 0, &mut cur_row);

    let mut poll = RowPoll::new(width, stop);
    for y in 0..height {
        poll.check(y, stop)?;
        let row_start = y * width;
        let next_row_start = row_start + width;
        if y + 1 < height {
            load_oklaba_row(labs, pixels, next_row_start, &mut next_row);
        }

        let forward = y % 2 == 0;
        let mut prev_index: Option<u8> = None;
        let mut ign = blue_noise::IgnRow::new(y, width, forward);

        for x_step in 0..width {
            RowPoll::check_step(x_step, stop)?;
            let x = if forward { x_step } else { width - 1 - x_step };
            let idx = row_start + x;

            if pixels[idx].a == 0 {
                if IGN_JITTER {
                    ign.advance(forward);
                }
                indices[idx] = transparent_idx;
                prev_index = Some(transparent_idx);
                continue;
            }

            let cur = cur_row[x];
            let orig_lab = labs[idx];
            let require_opaque = pixels[idx].a == 255;
            let orig_alpha = pixels[idx].a as f32 / 255.0;
            let (current, current_alpha) = if !adaptive {
                clamp_fs_in_err_4ch(
                    orig_lab,
                    orig_alpha,
                    cur[0] - orig_lab.l,
                    cur[1] - orig_lab.a,
                    cur[2] - orig_lab.b,
                    cur[3] - orig_alpha,
                    require_opaque,
                )
            } else {
                (
                    OKLab::new(cur[0], cur[1], cur[2]),
                    if require_opaque { 1.0 } else { cur[3] },
                )
            };

            let locked = prev_indices.is_some_and(|pi| {
                crate::simd::nearest_alpha_for_pixel_simd(
                    token,
                    pal_alpha,
                    orig_lab,
                    orig_alpha,
                    require_opaque,
                ) == pi[idx]
            });

            let chosen = if locked {
                prev_indices.unwrap()[idx]
            } else {
                let best = crate::simd::nearest_alpha_for_pixel_simd(
                    token,
                    pal_alpha,
                    current,
                    current_alpha,
                    require_opaque,
                );

                if run_bias > 0.0 {
                    let cur_laba = current.with_alpha(current_alpha);
                    let best_a = entries_rgba[best as usize][3] as f32 / 255.0;
                    let best_dist = cur_laba.distance_sq(entries[best as usize].with_alpha(best_a));
                    let w = weights[idx];
                    let threshold = run_bias * best_dist * 2.0 * (1.1 - w);

                    let mut alt_idx = best;
                    let mut alt_dist = best_dist;

                    if let Some(prev) = prev_index
                        && Some(prev) != transparent_index
                    {
                        let pa_u8 = entries_rgba[prev as usize][3];
                        if pa_u8 > 0 && (!require_opaque || pa_u8 == 255) {
                            let d = cur_laba.distance_sq(
                                entries[prev as usize].with_alpha(pa_u8 as f32 / 255.0),
                            );
                            if d < best_dist + threshold && d < alt_dist {
                                alt_idx = prev;
                                alt_dist = d;
                            }
                        }
                    }
                    let _ = alt_dist;

                    alt_idx
                } else {
                    best
                }
            };

            indices[idx] = chosen;
            prev_index = Some(chosen);

            let chosen_lab = entries[chosen as usize];
            let chosen_alpha = entries_rgba[chosen as usize][3] as f32 / 255.0;

            if let Some(acc) = mpe_acc.as_deref_mut() {
                acc.accumulate_xy(x, y, orig_lab, chosen_lab, weights[idx]);
            }

            let err_l = (current.l - chosen_lab.l) * dither_strength;
            let err_a = (current.a - chosen_lab.a) * dither_strength;
            let err_b = (current.b - chosen_lab.b) * dither_strength;
            let err_al = (current_alpha - chosen_alpha) * dither_strength;

            let (w_r, w_bl, w_b, w_br) = if IGN_JITTER {
                blue_noise::fs_ign_weights(ign.next(forward))
            } else {
                (7.0 / 16.0, 3.0 / 16.0, 5.0 / 16.0, 1.0 / 16.0)
            };

            diffuse_kernel_4ch_opaque_2row!(
                forward,
                x,
                y,
                width,
                height,
                next_row_start,
                cur_row,
                next_row,
                diffuse_err_4ch,
                weights,
                adaptive,
                pixels,
                err_l,
                err_a,
                err_b,
                err_al,
                w_r,
                w_bl,
                w_b,
                w_br
            );
        }
        core::mem::swap(&mut cur_row, &mut next_row);
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[archmage::attune(_*_t)]
fn dither_image_rgba_alpha_ordered_rows_tier(
    token: Token,
    pixels: &[crate::packed::Rgba8],
    labs: &[OKLab],
    pal_alpha: &crate::simd::PaletteSimdAlpha,
    indices: &mut [u8],
    params: &DitherParams<'_>,
    transparent_index: Option<u8>,
    transparent_idx: u8,
    run_bias: f32,
    adaptive: bool,
    ign_jitter: bool,
    mpe_acc: Option<&mut MpeAccumulator>,
    stop: &dyn enough::Stop,
) -> crate::Result<()> {
    if ign_jitter {
        dither_rgba_alpha_ordered_rows::<_, true>(
            token,
            pixels,
            labs,
            pal_alpha,
            indices,
            params,
            transparent_index,
            transparent_idx,
            run_bias,
            adaptive,
            mpe_acc,
            stop,
        )
    } else {
        dither_rgba_alpha_ordered_rows::<_, false>(
            token,
            pixels,
            labs,
            pal_alpha,
            indices,
            params,
            transparent_index,
            transparent_idx,
            run_bias,
            adaptive,
            mpe_acc,
            stop,
        )
    }
}

// ---------------------------------------------------------------------------
// Position-deterministic ordered dithering (blue noise or Interleaved Gradient Noise)
// ---------------------------------------------------------------------------

/// Blue noise (`USE_IGN = false`) or Interleaved Gradient Noise (`USE_IGN = true`)
/// ordered dithering for RGB images.
///
/// Each pixel gets a position-deterministic threshold modulated by the
/// edge-aware dither map. No error propagation — each pixel is independent,
/// so the result is fully deterministic per position with zero temporal flicker.
fn dither_image_blue_noise<const USE_IGN: bool>(
    pixels: &[crate::packed::Rgb8],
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
    let run_bias = run_priority.bias();

    // Convert to OKLab for dither map computation (read-only after this)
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
            let orig_lab = labs[idx];

            // Position-deterministic threshold modulated by edge-aware map
            let raw_t = if USE_IGN {
                ign.next(true)
            } else {
                blue_noise::threshold(x, y)
            };
            let t = raw_t * dither_map[idx];

            // Add noise in OKLab, clamp to gamut bounds
            let noisy = OKLab::new(
                (orig_lab.l + t * noise_l).clamp(-0.05, 1.05),
                (orig_lab.a + t * noise_ab).clamp(-0.55, 0.55),
                (orig_lab.b + t * noise_ab).clamp(-0.55, 0.55),
            );

            // Two-seed palette search
            let seed = palette.nearest_cached(p.r, p.g, p.b);
            let seed2 = palette.nearest_cached_oklab(noisy);
            let best = palette.nearest_seeded_2(noisy, seed, seed2);

            // Run-priority bias
            let chosen = if run_bias > 0.0 {
                if let Some(prev) = prev_index {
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
/// for RGBA images with binary transparency.
/// Transparent pixels (alpha == 0) map to transparent_idx.
fn dither_image_rgba_blue_noise<const USE_IGN: bool>(
    pixels: &[crate::packed::Rgba8],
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
    let transparent_index = palette.transparent_index();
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
            let p = pixels[idx];
            let orig_lab = labs[idx];
            let t = raw_t * dither_map[idx];

            let noisy = OKLab::new(
                (orig_lab.l + t * noise_l).clamp(-0.05, 1.05),
                (orig_lab.a + t * noise_ab).clamp(-0.55, 0.55),
                (orig_lab.b + t * noise_ab).clamp(-0.55, 0.55),
            );

            let seed = palette.nearest_cached(p.r, p.g, p.b);
            let seed2 = palette.nearest_cached_oklab(noisy);
            let best = palette.nearest_seeded_2(noisy, seed, seed2);

            let chosen = if run_bias > 0.0 {
                if let Some(prev) = prev_index {
                    if Some(prev) != transparent_index {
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
fn dither_image_rgba_alpha_blue_noise<const USE_IGN: bool>(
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
                if let Some(prev) = prev_index {
                    if Some(prev) != transparent_index {
                        let pa_u8 = entries_rgba[prev as usize][3];
                        if pa_u8 > 0 && (!require_opaque || pa_u8 == 255) {
                            let noisy_laba = noisy.with_alpha(noisy_alpha);
                            let best_a = entries_rgba[best as usize][3] as f32 / 255.0;
                            let prev_dist = noisy_laba.distance_sq(
                                entries[prev as usize].with_alpha(pa_u8 as f32 / 255.0),
                            );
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

/// Exact-palette O(1) remap for RGB images with at most 256 unique colors.
///
/// Pre-populates a stack-allocated 1024-slot open-addressed lookup table from
/// `palette.entries()`. Any color whose OKLab roundtrip shifted by ±1 falls
/// back to `palette.nearest` once and caches the resolved index in the table,
/// keeping output bit-identical to [`simple_remap`] at ~150× the throughput.
pub(crate) fn exact_remap_rgb(
    pixels: &[crate::packed::Rgb8],
    palette: &Palette,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<u8>> {
    const TABLE_BITS: u32 = 10;
    const TABLE_LEN: usize = 1 << TABLE_BITS;
    const TABLE_MASK: usize = TABLE_LEN - 1;
    const EMPTY: u32 = u32::MAX;

    let mut keys = [EMPTY; TABLE_LEN];
    let mut vals = [0u8; TABLE_LEN];
    let start = usize::from(palette.transparent_index().is_some());
    for (i, &[r, g, b]) in palette.entries().iter().enumerate().skip(start) {
        let key = (r as u32) << 16 | (g as u32) << 8 | b as u32;
        let mut slot = ((key.wrapping_mul(0x9E37_79B1)) >> (32 - TABLE_BITS)) as usize;
        loop {
            if keys[slot] == key {
                break; // Keep lowest index on duplicate sRGB entries (matches nearest())
            }
            if keys[slot] == EMPTY {
                keys[slot] = key;
                vals[slot] = i as u8;
                break;
            }
            slot = (slot + 1) & TABLE_MASK;
        }
    }

    let mut last_key = EMPTY;
    let mut last_idx = 0u8;
    map_indices(pixels, stop, |p| {
        let key = (p.r as u32) << 16 | (p.g as u32) << 8 | p.b as u32;
        if key == last_key {
            return last_idx;
        }
        let mut slot = ((key.wrapping_mul(0x9E37_79B1)) >> (32 - TABLE_BITS)) as usize;
        let idx = loop {
            let entry = keys[slot];
            if entry == key {
                break vals[slot];
            }
            if entry == EMPTY {
                let resolved = palette.nearest(palette.transform().rgb8_to_oklab(p.r, p.g, p.b));
                keys[slot] = key;
                vals[slot] = resolved;
                break resolved;
            }
            slot = (slot + 1) & TABLE_MASK;
        };
        last_key = key;
        last_idx = idx;
        idx
    })
    .at()
}

/// Exact-palette O(1) remap for RGBA images with at most 256 unique colors.
///
/// When `full_alpha` is true, keys include alpha (`(r,g,b,a)`); otherwise
/// keys are RGB-only and alpha == 0 maps directly to `transparent_idx`.
pub(crate) fn exact_remap_rgba(
    pixels: &[crate::packed::Rgba8],
    palette: &Palette,
    transparent_idx: u8,
    full_alpha: bool,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<u8>> {
    const TABLE_BITS: u32 = 10;
    const TABLE_LEN: usize = 1 << TABLE_BITS;
    const TABLE_MASK: usize = TABLE_LEN - 1;

    if full_alpha {
        // Non-transparent keys always have low byte `a != 0`, so 0 is an exact empty sentinel.
        let mut keys = [0u32; TABLE_LEN];
        let mut vals = [0u8; TABLE_LEN];
        let start = usize::from(palette.transparent_index().is_some());
        for (i, &[r, g, b, a]) in palette.entries_rgba().iter().enumerate().skip(start) {
            if a == 0 {
                continue;
            }
            let key = (r as u32) << 24 | (g as u32) << 16 | (b as u32) << 8 | a as u32;
            let mut slot = ((key.wrapping_mul(0x9E37_79B1)) >> (32 - TABLE_BITS)) as usize;
            loop {
                if keys[slot] == key {
                    break;
                }
                if keys[slot] == 0 {
                    keys[slot] = key;
                    vals[slot] = i as u8;
                    break;
                }
                slot = (slot + 1) & TABLE_MASK;
            }
        }
        let mut last_key = 0u32;
        let mut last_idx = 0u8;
        map_indices(pixels, stop, |p| {
            if p.a == 0 {
                return transparent_idx;
            }
            let key = (p.r as u32) << 24 | (p.g as u32) << 16 | (p.b as u32) << 8 | p.a as u32;
            if key == last_key {
                return last_idx;
            }
            let mut slot = ((key.wrapping_mul(0x9E37_79B1)) >> (32 - TABLE_BITS)) as usize;
            let idx = loop {
                let entry = keys[slot];
                if entry == key {
                    break vals[slot];
                }
                if entry == 0 {
                    let resolved = palette.nearest_with_alpha(
                        palette.transform().rgb8_to_oklab(p.r, p.g, p.b),
                        p.a as f32 / 255.0,
                    );
                    keys[slot] = key;
                    vals[slot] = resolved;
                    break resolved;
                }
                slot = (slot + 1) & TABLE_MASK;
            };
            last_key = key;
            last_idx = idx;
            idx
        })
        .at()
    } else {
        let mut keys = [u32::MAX; TABLE_LEN];
        let mut vals = [0u8; TABLE_LEN];
        let start = usize::from(palette.transparent_index().is_some());
        for (i, &[r, g, b]) in palette.entries().iter().enumerate().skip(start) {
            let key = (r as u32) << 16 | (g as u32) << 8 | b as u32;
            let mut slot = ((key.wrapping_mul(0x9E37_79B1)) >> (32 - TABLE_BITS)) as usize;
            loop {
                if keys[slot] == key {
                    break;
                }
                if keys[slot] == u32::MAX {
                    keys[slot] = key;
                    vals[slot] = i as u8;
                    break;
                }
                slot = (slot + 1) & TABLE_MASK;
            }
        }
        let mut last_key = u32::MAX;
        let mut last_idx = 0u8;
        map_indices(pixels, stop, |p| {
            if p.a == 0 {
                return transparent_idx;
            }
            let key = (p.r as u32) << 16 | (p.g as u32) << 8 | p.b as u32;
            if key == last_key {
                return last_idx;
            }
            let mut slot = ((key.wrapping_mul(0x9E37_79B1)) >> (32 - TABLE_BITS)) as usize;
            let idx = loop {
                let entry = keys[slot];
                if entry == key {
                    break vals[slot];
                }
                if entry == u32::MAX {
                    let resolved =
                        palette.nearest(palette.transform().rgb8_to_oklab(p.r, p.g, p.b));
                    keys[slot] = key;
                    vals[slot] = resolved;
                    break resolved;
                }
                slot = (slot + 1) & TABLE_MASK;
            };
            last_key = key;
            last_idx = idx;
            idx
        })
        .at()
    }
}

#[archmage::attune(_*_t)]
fn simple_remap_rgba_alpha_tier(
    token: Token,
    pixels: &[crate::packed::Rgba8],
    labs: &[OKLab],
    pal_alpha: &crate::simd::PaletteSimdAlpha,
    transparent_idx: u8,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<u8>> {
    let mut indices = Vec::with_capacity(pixels.len());
    let may_stop = stop.may_stop();
    for (pchunk, lchunk) in pixels.chunks(POLL_PIXELS).zip(labs.chunks(POLL_PIXELS)) {
        if may_stop {
            crate::error::check_stop(stop)?;
        }
        for (p, &lab) in pchunk.iter().zip(lchunk) {
            if p.a == 0 {
                indices.push(transparent_idx);
            } else {
                let alpha = p.a as f32 / 255.0;
                indices.push(crate::simd::nearest_alpha_for_pixel_simd(
                    token,
                    pal_alpha,
                    lab,
                    alpha,
                    p.a == 255,
                ));
            }
        }
    }
    Ok(indices)
}

/// Simple nearest-color remap for alpha-aware palettes.
pub(crate) fn simple_remap_rgba_alpha(
    pixels: &[crate::packed::Rgba8],
    palette: &Palette,
    transparent_idx: u8,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<u8>> {
    let labs =
        crate::simd::batch_oklab_with_transform_and_stop(pixels, palette.transform(), stop).at()?;
    let pal_alpha = crate::simd::PaletteSimdAlpha::from_palette(palette);
    archmage::attuned!(
        simple_remap_rgba_alpha_tier(pixels, &labs, &pal_alpha, transparent_idx, stop),
        [_v3, _neon, _wasm128, _scalar]
    )
    .at()
}

/// Simple nearest-color remap without dithering.
pub(crate) fn simple_remap(
    pixels: &[crate::packed::Rgb8],
    palette: &Palette,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<u8>> {
    if palette.has_nn_cache() {
        map_indices(pixels, stop, |p| palette.nearest_cached(p.r, p.g, p.b)).at()
    } else {
        let transform = palette.transform();
        map_indices(pixels, stop, |p| {
            let lab = transform.rgb8_to_oklab(p.r, p.g, p.b);
            palette.nearest(lab)
        })
        .at()
    }
}

pub(crate) fn simple_remap_rgba(
    pixels: &[crate::packed::Rgba8],
    palette: &Palette,
    transparent_idx: u8,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<u8>> {
    let transform = palette.transform();
    map_indices(pixels, stop, |p| {
        if p.a == 0 {
            transparent_idx
        } else {
            let lab = transform.rgb8_to_oklab(p.r, p.g, p.b);
            palette.nearest(lab)
        }
    })
    .at()
}

fn measure_remap<P>(
    pixels: &[P],
    indices: &[u8],
    params: &DitherParams<'_>,
    acc: &mut MpeAccumulator,
    stop: &dyn enough::Stop,
    rgb: impl Fn(&P) -> Option<[u8; 3]>,
) -> crate::Result<()> {
    let colors = params.palette.entries_oklab();
    let transform = params.palette.transform();
    let may_stop = stop.may_stop();
    for (batch, indices) in indices.chunks(POLL_PIXELS).enumerate() {
        if may_stop {
            crate::error::check_stop(stop)?;
        }
        let start = batch * POLL_PIXELS;
        for (i, (pixel, &idx)) in (start..).zip(pixels[start..].iter().zip(indices)) {
            if let Some([r, g, b]) = rgb(pixel) {
                let original = params
                    .precomputed_labs
                    .map_or_else(|| transform.rgb8_to_oklab(r, g, b), |labs| labs[i]);
                acc.accumulate(i, original, colors[idx as usize], params.weights[i]);
            }
        }
    }
    Ok(())
}

fn map_indices<P>(
    pixels: &[P],
    stop: &dyn enough::Stop,
    mut nearest: impl FnMut(&P) -> u8,
) -> crate::Result<Vec<u8>> {
    if !stop.may_stop() {
        return Ok(pixels.iter().map(nearest).collect());
    }
    let mut indices = Vec::with_capacity(pixels.len());
    for chunk in pixels.chunks(POLL_PIXELS) {
        crate::error::check_stop(stop)?;
        indices.extend(chunk.iter().map(&mut nearest));
    }
    Ok(indices)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::oklab::srgb_to_oklab;
    use core::sync::atomic::{AtomicUsize, Ordering};
    struct Timeout(AtomicUsize);
    impl enough::Stop for Timeout {
        fn check(&self) -> Result<(), enough::StopReason> {
            if self.0.fetch_sub(1, Ordering::Relaxed) == 1 {
                return Err(enough::StopReason::TimedOut);
            }
            Ok(())
        }
    }

    #[test]
    fn wide_mapping_checks_inside_forward_and_reverse_rows() {
        let width = POLL_PIXELS * 2 + 3;
        let height = 2;
        let len = width * height;
        let rgb = make_gradient(len);
        let rgba: Vec<_> = rgb
            .iter()
            .map(|p| crate::packed::Rgba8::new(p.r, p.g, p.b, 255))
            .collect();
        let labs: Vec<_> = rgb.iter().map(|p| srgb_to_oklab(p.r, p.g, p.b)).collect();
        let palette = make_test_palette();
        let weights = vec![1.0; len];
        let checks = width.div_ceil(POLL_PIXELS) * height;
        for mode in [
            DitherMode::BlueNoise,
            DitherMode::OrderedIgn,
            DitherMode::Adaptive,
            DitherMode::Linear,
            DitherMode::SierraLite,
            DitherMode::Ordered,
            DitherMode::FloydSteinberg,
            DitherMode::FloydSteinbergIgn,
        ] {
            let params = DitherParams {
                width,
                height,
                weights: &weights,
                palette: &palette,
                mode,
                run_priority: RunPriority::Quality,
                dither_strength: 0.5,
                prev_indices: None,
                precomputed_labs: Some(&labs),
            };
            // RGB and binary RGBA ordered modes first build a separate full map.
            let extra = if matches!(mode, DitherMode::BlueNoise | DitherMode::OrderedIgn) {
                checks
            } else {
                0
            };
            let check = |result: crate::Result<Vec<u8>>| {
                let Err(error) = result else {
                    panic!("missed final chunk in {mode:?}")
                };
                assert!(matches!(
                    error.error(),
                    crate::QuantizeError::Cancelled(enough::StopReason::TimedOut)
                ));
            };
            check(dither_image(
                &rgb,
                &params,
                None,
                &Timeout((checks + extra).into()),
            ));
            check(dither_image_rgba(
                &rgba,
                &params,
                None,
                &Timeout((checks + extra).into()),
            ));
            check(dither_image_rgba_alpha(
                &rgba,
                &params,
                None,
                &Timeout(checks.into()),
            ));
        }
    }

    #[test]
    fn wide_dither_map_polls_inside_every_row_and_preserves_edges() {
        let width = POLL_PIXELS * 2 + 3;
        for height in [1, 2, 3, 5] {
            let mut labs = vec![OKLab::new(0.0, 0.0, 0.0); width * height];
            labs[POLL_PIXELS] = OKLab::new(1.0, 0.0, 0.0);
            let polls = width.div_ceil(POLL_PIXELS) * height;
            for n in 1..=polls {
                let err = compute_dither_map(&labs, width, height, &Timeout(n.into())).unwrap_err();
                assert!(matches!(
                    err.error(),
                    crate::QuantizeError::Cancelled(enough::StopReason::TimedOut)
                ));
            }
            let map =
                compute_dither_map(&labs, width, height, &Timeout(usize::MAX.into())).unwrap();
            assert_eq!(map.len(), labs.len());
            for (i, weight) in map.into_iter().enumerate() {
                let edge = (i % width).abs_diff(POLL_PIXELS) + i / width <= 1;
                let expected = if edge { 0.4 } else { 1.0 };
                assert!((weight - expected).abs() < 1e-6, "pixel {i}");
            }
        }
    }

    fn make_gradient(width: usize) -> Vec<crate::packed::Rgb8> {
        (0..width)
            .map(|x| {
                let v = (x * 255 / width.max(1)) as u8;
                crate::packed::Rgb8 { r: v, g: v, b: v }
            })
            .collect()
    }

    fn make_test_palette() -> Palette {
        let centroids = vec![
            srgb_to_oklab(0, 0, 0),
            srgb_to_oklab(85, 85, 85),
            srgb_to_oklab(170, 170, 170),
            srgb_to_oklab(255, 255, 255),
        ];
        Palette::from_centroids(centroids, false)
    }

    #[test]
    fn opaque_index_zero_participates_in_rgba_run_selection() {
        let palette = Palette::from_centroids_sorted(
            vec![srgb_to_oklab(0, 0, 0), srgb_to_oklab(255, 255, 255)],
            false,
            crate::palette::PaletteSortStrategy::Luminance,
        );
        let rgb = [
            crate::packed::Rgb8::new(0, 0, 0),
            crate::packed::Rgb8::new(104, 104, 104),
        ];
        let rgba = [
            crate::packed::Rgba8::new(0, 0, 0, 255),
            crate::packed::Rgba8::new(104, 104, 104, 255),
        ];
        let params = DitherParams {
            width: 2,
            height: 1,
            weights: &[0.0, 0.0],
            palette: &palette,
            mode: DitherMode::BlueNoise,
            run_priority: RunPriority::Compression,
            dither_strength: 0.0,
            prev_indices: None,
            precomputed_labs: None,
        };
        let stop = &enough::Unstoppable;
        assert_eq!(dither_image(&rgb, &params, None, stop).unwrap(), [0, 0]);
        assert_eq!(
            dither_image_rgba(&rgba, &params, None, stop).unwrap(),
            [0, 0]
        );
        assert_eq!(
            dither_image_rgba_alpha(&rgba, &params, None, stop).unwrap(),
            [0, 0]
        );
    }

    #[test]
    fn no_dither_produces_valid_indices() {
        let palette = make_test_palette();
        let pixels = make_gradient(64);
        let weights = vec![1.0; 64];
        let params = DitherParams {
            width: 64,
            height: 1,
            weights: &weights,
            palette: &palette,
            mode: DitherMode::None,
            run_priority: RunPriority::Quality,
            dither_strength: 0.5,
            prev_indices: None,
            precomputed_labs: None,
        };
        let indices = dither_image(&pixels, &params, None, &enough::Unstoppable).unwrap();
        assert_eq!(indices.len(), 64);
        for &idx in &indices {
            assert!((idx as usize) < palette.len());
        }
    }

    #[test]
    fn ordered_dither_produces_valid_indices() {
        let palette = make_test_palette();
        let width = 16;
        let height = 16;
        let mut pixels = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                let v = ((x + y) * 255 / (width + height)) as u8;
                pixels.push(crate::packed::Rgb8 { r: v, g: v, b: v });
            }
        }
        let weights = vec![0.5; width * height];
        let params = DitherParams {
            width,
            height,
            weights: &weights,
            palette: &palette,
            mode: DitherMode::Ordered,
            run_priority: RunPriority::Balanced,
            dither_strength: 0.5,
            prev_indices: None,
            precomputed_labs: None,
        };
        let indices = dither_image(&pixels, &params, None, &enough::Unstoppable).unwrap();
        assert_eq!(indices.len(), width * height);
        for &idx in &indices {
            assert!((idx as usize) < palette.len());
        }
    }

    #[test]
    fn adaptive_dither_produces_valid_indices() {
        let palette = make_test_palette();
        let width = 16;
        let height = 16;
        let mut pixels = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                let v = ((x + y) * 255 / (width + height)) as u8;
                pixels.push(crate::packed::Rgb8 { r: v, g: v, b: v });
            }
        }
        let weights = vec![0.5; width * height];
        let params = DitherParams {
            width,
            height,
            weights: &weights,
            palette: &palette,
            mode: DitherMode::Adaptive,
            run_priority: RunPriority::Balanced,
            dither_strength: 0.5,
            prev_indices: None,
            precomputed_labs: None,
        };
        let indices = dither_image(&pixels, &params, None, &enough::Unstoppable).unwrap();
        assert_eq!(indices.len(), width * height);
        for &idx in &indices {
            assert!((idx as usize) < palette.len());
        }
    }

    #[test]
    fn serpentine_ign_phase_matches_ign_threshold() {
        for &(width, height) in &[(1usize, 1usize), (7, 5), (32, 19)] {
            for y in 0..height {
                let forward = y % 2 == 0;
                let mut ign_u = if forward {
                    (y as u32).wrapping_mul(blue_noise::IGN_KY)
                } else {
                    (y as u32)
                        .wrapping_mul(blue_noise::IGN_KY)
                        .wrapping_add(((width - 1) as u32).wrapping_mul(blue_noise::IGN_KX))
                };
                for x_step in 0..width {
                    let x = if forward { x_step } else { width - 1 - x_step };
                    let got = blue_noise::ign_from_phase(ign_u);
                    let expected = blue_noise::ign_threshold(x, y);
                    assert_eq!(
                        got.to_bits(),
                        expected.to_bits(),
                        "phase mismatch at ({x}, {y}) in {width}x{height}"
                    );
                    ign_u = if forward {
                        ign_u.wrapping_add(blue_noise::IGN_KX)
                    } else {
                        ign_u.wrapping_sub(blue_noise::IGN_KX)
                    };
                }
            }
        }
    }

    #[test]
    fn ordered_ign_and_fs_ign_produce_valid_indices_across_rgb_and_rgba() {
        let palette = make_test_palette();
        let palette_alpha = Palette::from_centroids_alpha(
            vec![
                srgb_to_oklab(0, 0, 0).with_alpha(1.0),
                srgb_to_oklab(85, 85, 85).with_alpha(0.5),
                srgb_to_oklab(170, 170, 170).with_alpha(1.0),
                srgb_to_oklab(255, 255, 255).with_alpha(0.25),
            ],
            true,
            crate::palette::PaletteSortStrategy::Luminance,
        );
        let width = 16;
        let height = 16;
        let mut rgb = Vec::with_capacity(width * height);
        let mut rgba = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                let v = ((x * 13 + y * 11) % 256) as u8;
                let a = if (x + y) % 11 == 0 {
                    0
                } else if (x + y) % 3 == 0 {
                    128
                } else {
                    255
                };
                rgb.push(crate::packed::Rgb8::new(v, v, v));
                rgba.push(crate::packed::Rgba8::new(v, v, v, a));
            }
        }
        let weights = vec![0.75; width * height];
        let stop = &enough::Unstoppable;

        let run_rgb = |mode: DitherMode, run_priority: RunPriority| {
            let params = DitherParams {
                width,
                height,
                weights: &weights,
                palette: &palette,
                mode,
                run_priority,
                dither_strength: 0.75,
                prev_indices: None,
                precomputed_labs: None,
            };
            let mut acc = MpeAccumulator::new(width, height);
            let indices = dither_image(&rgb, &params, Some(&mut acc), stop).unwrap();
            assert_eq!(indices.len(), width * height);
            for &idx in &indices {
                assert!((idx as usize) < palette.len());
            }
            assert!(acc.finalize().score.is_finite());
            indices
        };

        let bn_rgb = run_rgb(DitherMode::BlueNoise, RunPriority::Quality);
        let ign_rgb = run_rgb(DitherMode::OrderedIgn, RunPriority::Quality);
        let ign_rgb_2 = run_rgb(DitherMode::OrderedIgn, RunPriority::Quality);
        assert_eq!(ign_rgb, ign_rgb_2, "OrderedIgn must be deterministic");
        assert_ne!(ign_rgb, bn_rgb, "OrderedIgn must differ from BlueNoise");

        let fs_rgb = run_rgb(DitherMode::FloydSteinberg, RunPriority::Quality);
        let fs_ign_rgb = run_rgb(DitherMode::FloydSteinbergIgn, RunPriority::Quality);
        let fs_ign_rgb_2 = run_rgb(DitherMode::FloydSteinbergIgn, RunPriority::Quality);
        assert_eq!(
            fs_ign_rgb, fs_ign_rgb_2,
            "FloydSteinbergIgn must be deterministic"
        );
        assert_ne!(
            fs_ign_rgb, fs_rgb,
            "FloydSteinbergIgn must differ from plain FloydSteinberg"
        );

        // Exercise non-Quality run_priority (run_bias > 0) for FS and both new modes too.
        let _ = run_rgb(DitherMode::FloydSteinberg, RunPriority::Compression);
        let _ = run_rgb(DitherMode::OrderedIgn, RunPriority::Compression);
        let _ = run_rgb(DitherMode::FloydSteinbergIgn, RunPriority::Compression);

        // Binary RGBA and full-alpha RGBA (including transparent preservation & MPE).
        let t_idx = palette_alpha.transparent_index().unwrap();
        for mode in [DitherMode::OrderedIgn, DitherMode::FloydSteinbergIgn] {
            for run_priority in [RunPriority::Quality, RunPriority::Balanced] {
                let params = DitherParams {
                    width,
                    height,
                    weights: &weights,
                    palette: &palette_alpha,
                    mode,
                    run_priority,
                    dither_strength: 0.75,
                    prev_indices: None,
                    precomputed_labs: None,
                };
                let mut acc_bin = MpeAccumulator::new(width, height);
                let bin = dither_image_rgba(&rgba, &params, Some(&mut acc_bin), stop).unwrap();
                assert_eq!(bin.len(), width * height);
                assert!(acc_bin.finalize().score.is_finite());

                let mut acc_full = MpeAccumulator::new(width, height);
                let full =
                    dither_image_rgba_alpha(&rgba, &params, Some(&mut acc_full), stop).unwrap();
                assert_eq!(full.len(), width * height);
                assert!(acc_full.finalize().score.is_finite());

                for (px, (&bi, &fi)) in rgba.iter().zip(bin.iter().zip(full.iter())) {
                    assert!((bi as usize) < palette_alpha.len());
                    assert!((fi as usize) < palette_alpha.len());
                    if px.a == 0 {
                        assert_eq!(bi, t_idx);
                        assert_eq!(fi, t_idx);
                    }
                }
            }
        }

        // Empty (0x0) and 1x1 edge cases.
        for mode in [DitherMode::OrderedIgn, DitherMode::FloydSteinbergIgn] {
            let empty_params = DitherParams {
                width: 0,
                height: 0,
                weights: &[],
                palette: &palette,
                mode,
                run_priority: RunPriority::Quality,
                dither_strength: 0.75,
                prev_indices: None,
                precomputed_labs: None,
            };
            assert!(
                dither_image(&[], &empty_params, None, stop)
                    .unwrap()
                    .is_empty()
            );
            assert!(
                dither_image_rgba(&[], &empty_params, None, stop)
                    .unwrap()
                    .is_empty()
            );
            assert!(
                dither_image_rgba_alpha(&[], &empty_params, None, stop)
                    .unwrap()
                    .is_empty()
            );

            let one_params = DitherParams {
                width: 1,
                height: 1,
                weights: &[1.0],
                palette: &palette_alpha,
                mode,
                run_priority: RunPriority::Quality,
                dither_strength: 0.75,
                prev_indices: None,
                precomputed_labs: None,
            };
            assert_eq!(
                dither_image(&rgb[..1], &one_params, None, stop)
                    .unwrap()
                    .len(),
                1
            );
            assert_eq!(
                dither_image_rgba(&rgba[..1], &one_params, None, stop)
                    .unwrap()
                    .len(),
                1
            );
            assert_eq!(
                dither_image_rgba_alpha(&rgba[..1], &one_params, None, stop)
                    .unwrap()
                    .len(),
                1
            );
        }
    }

    #[test]
    fn fs_incoming_error_clamp_caps_3d_and_4d_radius_and_pins_opaque_alpha() {
        let orig = OKLab::new(0.5, 0.05, -0.05);
        // Large 3D error is scaled onto the 0.05 sphere.
        let c3 = clamp_fs_in_err_3ch(orig, 0.3, 0.4, 0.0);
        let d3 =
            ((c3.l - orig.l).powi(2) + (c3.a - orig.a).powi(2) + (c3.b - orig.b).powi(2)).sqrt();
        assert!((d3 - 0.05).abs() < 1e-5, "3D radius {d3}");

        // Opaque 4D clamp ignores alpha error, pins alpha=1.0, and matches 3D bit-for-bit.
        let (c4_op, a4_op) = clamp_fs_in_err_4ch(orig, 1.0, 0.3, 0.4, 0.0, -0.5, true);
        assert_eq!(c4_op, c3);
        assert_eq!(a4_op, 1.0);

        // Semi-transparent 4D clamp caps combined (L, a, b, alpha) norm to 0.05.
        let (c4_semi, a4_semi) = clamp_fs_in_err_4ch(orig, 0.5, 0.2, 0.2, 0.2, 0.2, false);
        let d4 = ((c4_semi.l - orig.l).powi(2)
            + (c4_semi.a - orig.a).powi(2)
            + (c4_semi.b - orig.b).powi(2)
            + (a4_semi - 0.5).powi(2))
        .sqrt();
        assert!((d4 - 0.05).abs() < 1e-5, "4D radius {d4}");
        assert!((0.0..=1.0).contains(&a4_semi));
    }
}
