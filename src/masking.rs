extern crate alloc;
use whereat::ResultAtExt;

use alloc::vec;
use alloc::vec::Vec;

#[allow(unused_imports)]
use num_traits::Float;

use crate::oklab::srgb_to_oklab_l_fast;
use crate::{Result, error::check_stop};

/// Compute per-pixel AQ masking weights from an RGB image.
///
/// Returns weights in [0.1, 1.0] where:
/// - High weight (≈1.0) = smooth region → protect quality, allocate palette entries
/// - Low weight (≈0.1) = textured region → error is masked, allow more quantization
#[allow(dead_code)] // reachable via the feature-gated `_dev` module
pub fn compute_masking_weights(
    pixels: &[crate::packed::Rgb8],
    width: usize,
    height: usize,
) -> Vec<f32> {
    compute_masking_weights_with_stop(pixels, width, height, &enough::Unstoppable)
        .expect("Unstoppable::check never fails")
}

/// [`compute_masking_weights`] with a [`stop`](enough::Stop) token: checked at
/// row stride inside each O(pixels) phase; on stop the partial weights are
/// discarded and the [`StopReason`](enough::StopReason) is returned.
pub fn compute_masking_weights_with_stop(
    pixels: &[crate::packed::Rgb8],
    width: usize,
    height: usize,
    stop: &dyn enough::Stop,
) -> Result<Vec<f32>> {
    let luminance = extract_luminance(pixels);
    let contrast = compute_local_contrast(&luminance, width, height, stop).at()?;
    let block_w = width.div_ceil(4);
    let block_h = height.div_ceil(4);
    let block_masking = erode_to_blocks(&contrast, width, height, block_w, block_h, stop).at()?;
    upscale_and_weights(&block_masking, block_w, block_h, width, height, stop).at()
}

/// Compute masking weights from pre-computed OKLab values.
///
/// Extracts L from `labs[i].l` instead of converting sRGB per pixel.
#[allow(dead_code)] // reachable via the feature-gated `_dev` module
pub fn compute_masking_weights_from_labs(
    labs: &[crate::oklab::OKLab],
    width: usize,
    height: usize,
) -> Vec<f32> {
    compute_masking_weights_from_labs_with_stop(labs, width, height, &enough::Unstoppable)
        .expect("Unstoppable::check never fails")
}

/// [`compute_masking_weights_from_labs`] with a [`stop`](enough::Stop) token.
/// Streams luminance → local contrast → 4×4 block erosion in L1-resident row
/// strips, avoiding both full-frame `luminance` and `contrast` allocations.
pub fn compute_masking_weights_from_labs_with_stop(
    labs: &[crate::oklab::OKLab],
    width: usize,
    height: usize,
    stop: &dyn enough::Stop,
) -> Result<Vec<f32>> {
    if width == 0 || height == 0 {
        return Ok(Vec::new());
    }
    let block_w = width.div_ceil(4);
    let block_h = height.div_ceil(4);
    let block_masking =
        compute_blocks_from_labs_streaming(labs, width, height, block_w, block_h, stop).at()?;
    upscale_and_weights(&block_masking, block_w, block_h, width, height, stop).at()
}

/// Same as above but for RGBA input.
#[allow(dead_code)] // reachable via the feature-gated `_dev` module
pub fn compute_masking_weights_rgba(
    pixels: &[crate::packed::Rgba8],
    width: usize,
    height: usize,
) -> Vec<f32> {
    compute_masking_weights_rgba_with_stop(pixels, width, height, &enough::Unstoppable)
        .expect("Unstoppable::check never fails")
}

/// [`compute_masking_weights_rgba`] with a [`stop`](enough::Stop) token. See
/// [`compute_masking_weights_with_stop`].
pub fn compute_masking_weights_rgba_with_stop(
    pixels: &[crate::packed::Rgba8],
    width: usize,
    height: usize,
    stop: &dyn enough::Stop,
) -> Result<Vec<f32>> {
    let luminance = extract_luminance_rgba(pixels);
    let contrast = compute_local_contrast(&luminance, width, height, stop).at()?;
    let block_w = width.div_ceil(4);
    let block_h = height.div_ceil(4);
    let block_masking = erode_to_blocks(&contrast, width, height, block_w, block_h, stop).at()?;
    upscale_and_weights(&block_masking, block_w, block_h, width, height, stop).at()
}

/// Extract OKLab L (lightness) channel from RGB pixels.
/// Uses fast_cbrt (~3x faster than f32::cbrt, ~22 bits precision).
fn extract_luminance(pixels: &[crate::packed::Rgb8]) -> Vec<f32> {
    pixels
        .iter()
        .map(|p| srgb_to_oklab_l_fast(p.r, p.g, p.b))
        .collect()
}

fn extract_luminance_rgba(pixels: &[crate::packed::Rgba8]) -> Vec<f32> {
    pixels
        .iter()
        .map(|p| srgb_to_oklab_l_fast(p.r, p.g, p.b))
        .collect()
}

/// Rows between cancellation checks inside the O(pixels) masking phases.
/// 64 rows ≈ 32K pixels of work — well under any useful stop granularity.
const ROW_CANCEL_STRIDE: usize = 64;

#[archmage::attune(_*_t, define(f32x8))]
fn compute_local_contrast_interior_tier(
    token: Token,
    luminance: &[f32],
    contrast: &mut [f32],
    width: usize,
    height: usize,
    stop: &dyn enough::Stop,
) -> Result<()> {
    let quarter = f32x8::splat_t(token, 0.25);
    let cap = f32x8::splat_t(token, 0.2);

    for y in 1..height - 1 {
        if y % ROW_CANCEL_STRIDE == 0 {
            check_stop(stop)?;
        }
        let row = y * width;
        let prev = &luminance[row - width..row];
        let cur = &luminance[row..row + width];
        let next = &luminance[row + width..row + 2 * width];
        let out = &mut contrast[row..row + width];

        // Left border (x = 0, 3 neighbors)
        let diff0 = cur[0] - (cur[1] + prev[0] + next[0]) * (1.0 / 3.0);
        out[0] = (diff0 * diff0).min(0.2);

        // Interior (1..width - 1, 4 neighbors): 8-wide SIMD with overlapping tail
        let simd_end = width - 1;
        if simd_end >= 9 {
            let mut x = 1usize;
            loop {
                let ix = x.min(simd_end - 8);
                let vc = f32x8::load_t(token, <&[f32; 8]>::try_from(&cur[ix..ix + 8]).unwrap());
                let vl = f32x8::load_t(token, <&[f32; 8]>::try_from(&cur[ix - 1..ix + 7]).unwrap());
                let vr = f32x8::load_t(token, <&[f32; 8]>::try_from(&cur[ix + 1..ix + 9]).unwrap());
                let vu = f32x8::load_t(token, <&[f32; 8]>::try_from(&prev[ix..ix + 8]).unwrap());
                let vd = f32x8::load_t(token, <&[f32; 8]>::try_from(&next[ix..ix + 8]).unwrap());
                let avg = ((vl + vr) + (vu + vd)) * quarter;
                let diff = vc - avg;
                let sq = (diff * diff).min(cap);
                out[ix..ix + 8].copy_from_slice(&sq.to_array());
                if ix + 8 == simd_end {
                    break;
                }
                x += 8;
            }
        } else {
            for x in 1..simd_end {
                let avg = ((cur[x - 1] + cur[x + 1]) + (prev[x] + next[x])) * 0.25;
                let diff = cur[x] - avg;
                out[x] = (diff * diff).min(0.2);
            }
        }

        // Right border (x = width - 1, 3 neighbors)
        let last = width - 1;
        let diffl = cur[last] - (cur[last - 1] + prev[last] + next[last]) * (1.0 / 3.0);
        out[last] = (diffl * diffl).min(0.2);
    }

    Ok(())
}

/// Compute local contrast: (L - avg_4_neighbors)², clamped to [0, 0.2].
fn compute_local_contrast(
    luminance: &[f32],
    width: usize,
    height: usize,
    stop: &dyn enough::Stop,
) -> Result<Vec<f32>> {
    let mut contrast = vec![0.0f32; luminance.len()];

    if width >= 3 && height >= 3 {
        check_stop(stop)?;
        // Top and bottom border rows
        for &y in &[0usize, height - 1] {
            for x in 0..width {
                let idx = y * width + x;
                let center = luminance[idx];
                let mut sum = 0.0f32;
                let mut count = 0u32;
                if x > 0 {
                    sum += luminance[idx - 1];
                    count += 1;
                }
                if x + 1 < width {
                    sum += luminance[idx + 1];
                    count += 1;
                }
                if y > 0 {
                    sum += luminance[idx - width];
                    count += 1;
                }
                if y + 1 < height {
                    sum += luminance[idx + width];
                    count += 1;
                }
                let diff = center - sum / count as f32;
                contrast[idx] = (diff * diff).min(0.2);
            }
        }
        archmage::attuned!(
            compute_local_contrast_interior_tier(luminance, &mut contrast, width, height, stop),
            [_v3, _neon, _wasm128, _scalar]
        )?;
        return Ok(contrast);
    }

    for y in 0..height {
        if y % ROW_CANCEL_STRIDE == 0 {
            check_stop(stop)?;
        }
        for x in 0..width {
            let idx = y * width + x;
            let center = luminance[idx];

            let mut sum = 0.0f32;
            let mut count = 0u32;

            if x > 0 {
                sum += luminance[idx - 1];
                count += 1;
            }
            if x + 1 < width {
                sum += luminance[idx + 1];
                count += 1;
            }
            if y > 0 {
                sum += luminance[idx - width];
                count += 1;
            }
            if y + 1 < height {
                sum += luminance[idx + width];
                count += 1;
            }

            let avg = if count > 0 {
                sum / count as f32
            } else {
                center
            };
            let diff = center - avg;
            contrast[idx] = (diff * diff).min(0.2);
        }
    }

    Ok(contrast)
}

/// Min-biased erosion: for each block, take the weighted average of the 4 smallest contrast values.
/// Weights: [0.40, 0.25, 0.20, 0.15] — heavier min-bias for banding protection.
fn erode_to_blocks(
    contrast: &[f32],
    width: usize,
    height: usize,
    block_w: usize,
    block_h: usize,
    stop: &dyn enough::Stop,
) -> Result<Vec<f32>> {
    const WEIGHTS: [f32; 4] = [0.40, 0.25, 0.20, 0.15];

    let mut blocks = vec![0.0f32; block_w * block_h];

    for by in 0..block_h {
        // One block row covers 4 pixel rows — quarter the pixel-row stride.
        if by % (ROW_CANCEL_STRIDE / 4) == 0 {
            check_stop(stop)?;
        }
        let y_start = by * 4;
        let y_end = (y_start + 4).min(height);
        let full_y = y_end - y_start == 4;

        for bx in 0..block_w {
            let x_start = bx * 4;
            let x_end = (x_start + 4).min(width);

            // Track the 4 smallest contrast values in registers (avoids sorting all 16).
            let mut m0 = f32::INFINITY;
            let mut m1 = f32::INFINITY;
            let mut m2 = f32::INFINITY;
            let mut m3 = f32::INFINITY;

            macro_rules! push_min4 {
                ($v:expr) => {{
                    let v = $v;
                    if v < m3 {
                        if v < m1 {
                            if v < m0 {
                                m3 = m2;
                                m2 = m1;
                                m1 = m0;
                                m0 = v;
                            } else {
                                m3 = m2;
                                m2 = m1;
                                m1 = v;
                            }
                        } else if v < m2 {
                            m3 = m2;
                            m2 = v;
                        } else {
                            m3 = v;
                        }
                    }
                }};
            }

            if full_y && x_end - x_start == 4 {
                let r0 = &contrast[y_start * width + x_start..y_start * width + x_start + 4];
                let r1 =
                    &contrast[(y_start + 1) * width + x_start..(y_start + 1) * width + x_start + 4];
                let r2 =
                    &contrast[(y_start + 2) * width + x_start..(y_start + 2) * width + x_start + 4];
                let r3 =
                    &contrast[(y_start + 3) * width + x_start..(y_start + 3) * width + x_start + 4];
                for &v in r0 {
                    push_min4!(v);
                }
                for &v in r1 {
                    push_min4!(v);
                }
                for &v in r2 {
                    push_min4!(v);
                }
                for &v in r3 {
                    push_min4!(v);
                }
                blocks[by * block_w + bx] =
                    m0 * WEIGHTS[0] + m1 * WEIGHTS[1] + m2 * WEIGHTS[2] + m3 * WEIGHTS[3];
            } else {
                let mut count = 0usize;
                for y in y_start..y_end {
                    for x in x_start..x_end {
                        push_min4!(contrast[y * width + x]);
                        count += 1;
                    }
                }
                if count == 0 {
                    continue;
                }
                let mins = [m0, m1, m2, m3];
                let n = count.min(4);
                let mut weighted_sum = 0.0f32;
                let mut weight_sum = 0.0f32;
                for i in 0..n {
                    weighted_sum += mins[i] * WEIGHTS[i];
                    weight_sum += WEIGHTS[i];
                }
                blocks[by * block_w + bx] = weighted_sum / weight_sum;
            }
        }
    }

    Ok(blocks)
}

#[inline(always)]
fn extract_lab_l_row(labs: &[crate::oklab::OKLab], y: usize, width: usize, dst: &mut [f32]) {
    let row = &labs[y * width..(y + 1) * width];
    for (d, lab) in dst.iter_mut().zip(row) {
        *d = lab.l;
    }
}

#[inline(always)]
fn compute_contrast_row_border(
    prev: Option<&[f32]>,
    cur: &[f32],
    next: Option<&[f32]>,
    out: &mut [f32],
) {
    let width = cur.len();
    for x in 0..width {
        let center = cur[x];
        let mut sum = 0.0f32;
        let mut count = 0u32;
        if x > 0 {
            sum += cur[x - 1];
            count += 1;
        }
        if x + 1 < width {
            sum += cur[x + 1];
            count += 1;
        }
        if let Some(p) = prev {
            sum += p[x];
            count += 1;
        }
        if let Some(n) = next {
            sum += n[x];
            count += 1;
        }
        let avg = if count > 0 {
            sum / count as f32
        } else {
            center
        };
        let diff = center - avg;
        out[x] = (diff * diff).min(0.2);
    }
}

#[inline(always)]
fn erode_strip_row<T: magetypes::simd::backends::F32x8Convert>(
    token: T,
    contrast_rows: &[f32],
    rows_in_strip: usize,
    width: usize,
    block_w: usize,
    out_blocks: &mut [f32],
) {
    use magetypes::simd::generic::f32x8;

    const WEIGHTS: [f32; 4] = [0.40, 0.25, 0.20, 0.15];
    let full_y = rows_in_strip == 4;

    let mut bx = 0usize;
    if full_y {
        let w0 = f32x8::splat_t(token, WEIGHTS[0]);
        let w1 = f32x8::splat_t(token, WEIGHTS[1]);
        let w2 = f32x8::splat_t(token, WEIGHTS[2]);
        let w3 = f32x8::splat_t(token, WEIGHTS[3]);
        let inf = f32x8::splat_t(token, f32::INFINITY);

        // Process 8 full 4×4 blocks (32 pixels wide) per iteration using a
        // branchless min/max insertion network in f32x8.
        let simd_blocks = width / 4;
        while bx + 8 <= simd_blocks {
            let mut m0 = inf;
            let mut m1 = inf;
            let mut m2 = inf;
            let mut m3 = inf;
            let base_x = bx * 4;
            for r in 0..4 {
                let row = &contrast_rows[r * width + base_x..r * width + base_x + 32];
                for c in 0..4 {
                    let v = f32x8::from_array_t(
                        token,
                        [
                            row[c],
                            row[4 + c],
                            row[8 + c],
                            row[12 + c],
                            row[16 + c],
                            row[20 + c],
                            row[24 + c],
                            row[28 + c],
                        ],
                    );
                    let t0 = m0.min(v);
                    let v1 = m0.max(v);
                    let t1 = m1.min(v1);
                    let v2 = m1.max(v1);
                    let t2 = m2.min(v2);
                    let v3 = m2.max(v2);
                    m3 = m3.min(v3);
                    m2 = t2;
                    m1 = t1;
                    m0 = t0;
                }
            }
            let res = m0 * w0 + m1 * w1 + m2 * w2 + m3 * w3;
            out_blocks[bx..bx + 8].copy_from_slice(&res.to_array());
            bx += 8;
        }
    }

    for (off, out_slot) in out_blocks[bx..block_w].iter_mut().enumerate() {
        let bx_cur = bx + off;
        let x_start = bx_cur * 4;
        let x_end = (x_start + 4).min(width);

        let mut m0 = f32::INFINITY;
        let mut m1 = f32::INFINITY;
        let mut m2 = f32::INFINITY;
        let mut m3 = f32::INFINITY;

        macro_rules! push_min4 {
            ($v:expr) => {{
                let v = $v;
                if v < m3 {
                    if v < m1 {
                        if v < m0 {
                            m3 = m2;
                            m2 = m1;
                            m1 = m0;
                            m0 = v;
                        } else {
                            m3 = m2;
                            m2 = m1;
                            m1 = v;
                        }
                    } else if v < m2 {
                        m3 = m2;
                        m2 = v;
                    } else {
                        m3 = v;
                    }
                }
            }};
        }

        if full_y && x_end - x_start == 4 {
            let r0 = &contrast_rows[x_start..x_start + 4];
            let r1 = &contrast_rows[width + x_start..width + x_start + 4];
            let r2 = &contrast_rows[2 * width + x_start..2 * width + x_start + 4];
            let r3 = &contrast_rows[3 * width + x_start..3 * width + x_start + 4];
            for &v in r0 {
                push_min4!(v);
            }
            for &v in r1 {
                push_min4!(v);
            }
            for &v in r2 {
                push_min4!(v);
            }
            for &v in r3 {
                push_min4!(v);
            }
            *out_slot = m0 * WEIGHTS[0] + m1 * WEIGHTS[1] + m2 * WEIGHTS[2] + m3 * WEIGHTS[3];
        } else {
            let mut count = 0usize;
            for r in 0..rows_in_strip {
                for &v in &contrast_rows[r * width + x_start..r * width + x_end] {
                    push_min4!(v);
                    count += 1;
                }
            }
            if count == 0 {
                continue;
            }
            let mins = [m0, m1, m2, m3];
            let n = count.min(4);
            let mut weighted_sum = 0.0f32;
            let mut weight_sum = 0.0f32;
            for i in 0..n {
                weighted_sum += mins[i] * WEIGHTS[i];
                weight_sum += WEIGHTS[i];
            }
            *out_slot = weighted_sum / weight_sum;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[archmage::attune(_*_t, define(f32x8))]
fn compute_blocks_from_labs_tier(
    token: Token,
    labs: &[crate::oklab::OKLab],
    width: usize,
    height: usize,
    block_w: usize,
    block_h: usize,
    blocks: &mut [f32],
    stop: &dyn enough::Stop,
) -> Result<()> {
    let quarter = f32x8::splat_t(token, 0.25);
    let cap = f32x8::splat_t(token, 0.2);

    // 3-row luminance ring buffer + 4-row contrast strip (both L1d-resident).
    let mut prev_l = vec![0.0f32; width];
    let mut cur_l = vec![0.0f32; width];
    let mut next_l = vec![0.0f32; width];
    let mut contrast_strip = vec![0.0f32; 4 * width];

    extract_lab_l_row(labs, 0, width, &mut cur_l);
    if height > 1 {
        extract_lab_l_row(labs, 1, width, &mut next_l);
    }

    for by in 0..block_h {
        if by % (ROW_CANCEL_STRIDE / 4) == 0 {
            check_stop(stop)?;
        }
        let y_start = by * 4;
        let y_end = (y_start + 4).min(height);
        let rows_in_strip = y_end - y_start;

        for (r, y) in (y_start..y_end).enumerate() {
            let out = &mut contrast_strip[r * width..(r + 1) * width];
            if width >= 3 && y > 0 && y + 1 < height {
                let diff0 = cur_l[0] - (cur_l[1] + prev_l[0] + next_l[0]) * (1.0 / 3.0);
                out[0] = (diff0 * diff0).min(0.2);

                let simd_end = width - 1;
                if simd_end >= 9 {
                    let mut x = 1usize;
                    loop {
                        let ix = x.min(simd_end - 8);
                        let vc = f32x8::load_t(
                            token,
                            <&[f32; 8]>::try_from(&cur_l[ix..ix + 8]).unwrap(),
                        );
                        let vl = f32x8::load_t(
                            token,
                            <&[f32; 8]>::try_from(&cur_l[ix - 1..ix + 7]).unwrap(),
                        );
                        let vr = f32x8::load_t(
                            token,
                            <&[f32; 8]>::try_from(&cur_l[ix + 1..ix + 9]).unwrap(),
                        );
                        let vu = f32x8::load_t(
                            token,
                            <&[f32; 8]>::try_from(&prev_l[ix..ix + 8]).unwrap(),
                        );
                        let vd = f32x8::load_t(
                            token,
                            <&[f32; 8]>::try_from(&next_l[ix..ix + 8]).unwrap(),
                        );
                        let avg = ((vl + vr) + (vu + vd)) * quarter;
                        let diff = vc - avg;
                        let sq = (diff * diff).min(cap);
                        out[ix..ix + 8].copy_from_slice(&sq.to_array());
                        if ix + 8 == simd_end {
                            break;
                        }
                        x += 8;
                    }
                } else {
                    for x in 1..simd_end {
                        let avg = ((cur_l[x - 1] + cur_l[x + 1]) + (prev_l[x] + next_l[x])) * 0.25;
                        let diff = cur_l[x] - avg;
                        out[x] = (diff * diff).min(0.2);
                    }
                }

                let last = width - 1;
                let diffl =
                    cur_l[last] - (cur_l[last - 1] + prev_l[last] + next_l[last]) * (1.0 / 3.0);
                out[last] = (diffl * diffl).min(0.2);
            } else {
                let p_opt = (y > 0).then_some(prev_l.as_slice());
                let n_opt = (y + 1 < height).then_some(next_l.as_slice());
                compute_contrast_row_border(p_opt, &cur_l, n_opt, out);
            }

            // Advance 3-row luminance ring buffer: prev ← cur ← next ← labs[y + 2].
            core::mem::swap(&mut prev_l, &mut cur_l);
            core::mem::swap(&mut cur_l, &mut next_l);
            if y + 2 < height {
                extract_lab_l_row(labs, y + 2, width, &mut next_l);
            }
        }

        erode_strip_row(
            token,
            &contrast_strip,
            rows_in_strip,
            width,
            block_w,
            &mut blocks[by * block_w..(by + 1) * block_w],
        );
    }

    Ok(())
}

fn compute_blocks_from_labs_streaming(
    labs: &[crate::oklab::OKLab],
    width: usize,
    height: usize,
    block_w: usize,
    block_h: usize,
    stop: &dyn enough::Stop,
) -> Result<Vec<f32>> {
    let mut blocks = vec![0.0f32; block_w * block_h];
    archmage::attuned!(
        compute_blocks_from_labs_tier(labs, width, height, block_w, block_h, &mut blocks, stop),
        [_v3, _neon, _wasm128, _scalar]
    )?;
    Ok(blocks)
}

#[allow(clippy::too_many_arguments)]
#[archmage::attune(_*_t, define(f32x8))]
fn upscale_and_weights_tier(
    token: Token,
    blocks: &[f32],
    block_w: usize,
    block_h: usize,
    width: usize,
    height: usize,
    output: &mut [f32],
    stop: &dyn enough::Stop,
) -> Result<()> {
    const K: f32 = 8.0;
    let vk = f32x8::splat_t(token, K);
    let v01 = f32x8::splat_t(token, 0.1);
    let v09 = f32x8::splat_t(token, 0.9);
    let v10 = f32x8::splat_t(token, 1.0);
    let w_a = f32x8::from_array_t(token, [1.0, 0.75, 0.5, 0.25, 1.0, 0.75, 0.5, 0.25]);
    let w_b = f32x8::from_array_t(token, [0.0, 0.25, 0.5, 0.75, 0.0, 0.25, 0.5, 0.75]);

    // Pre-interpolate vertically along `block_w` once per scanline (1.4 KB for 2K wide),
    // then horizontally interpolate 2 blocks (8 pixels) per SIMD iteration with zero tables.
    let mut row_y = vec![0.0f32; block_w];
    let max_bx = block_w - 1;
    let max_by = block_h - 1;

    for y in 0..height {
        if y % ROW_CANCEL_STRIDE == 0 {
            check_stop(stop)?;
        }
        let by_f = (y as f32 - 2.0) * 0.25;
        let by0 = (by_f.floor() as isize).max(0) as usize;
        let by1 = (by0 + 1).min(max_by);
        let fy = (by_f - by0 as f32).clamp(0.0, 1.0);
        let one_minus_fy = 1.0 - fy;

        let row0 = &blocks[by0 * block_w..(by0 + 1) * block_w];
        let row1 = &blocks[by1 * block_w..(by1 + 1) * block_w];

        let mut bx = 0usize;
        let v_fy = f32x8::splat_t(token, fy);
        let v_1mfy = f32x8::splat_t(token, one_minus_fy);
        while bx + 8 <= block_w {
            let r0 = f32x8::load_t(token, <&[f32; 8]>::try_from(&row0[bx..bx + 8]).unwrap());
            let r1 = f32x8::load_t(token, <&[f32; 8]>::try_from(&row1[bx..bx + 8]).unwrap());
            let interp = r0 * v_1mfy + r1 * v_fy;
            row_y[bx..bx + 8].copy_from_slice(&interp.to_array());
            bx += 8;
        }
        while bx < block_w {
            row_y[bx] = row0[bx] * one_minus_fy + row1[bx] * fy;
            bx += 1;
        }

        let out_row = &mut output[y * width..(y + 1) * width];

        // Left border: x = 0, 1 clamp to bx0 = 0, fx = 0.0 -> m = row_y[0].
        let w_left = (0.1 + 0.9 / (1.0 + K * row_y[0].sqrt())).clamp(0.1, 1.0);
        let left_end = width.min(2);
        for slot in &mut out_row[..left_end] {
            *slot = w_left;
        }

        // Interior: for block pair (bx, bx + 1) where bx + 2 <= max_bx,
        // pixels x = 4*bx + 2 .. 4*bx + 10 interpolate linearly between
        // (row_y[bx], row_y[bx + 1]) and (row_y[bx + 1], row_y[bx + 2]).
        let mut x = 2usize;
        let mut b = 0usize;
        while b + 2 <= max_bx && x + 8 <= width {
            let v0 = row_y[b];
            let v1 = row_y[b + 1];
            let v2 = row_y[b + 2];
            let va = f32x8::from_array_t(token, [v0, v0, v0, v0, v1, v1, v1, v1]);
            let vb = f32x8::from_array_t(token, [v1, v1, v1, v1, v2, v2, v2, v2]);
            let vm = va * w_a + vb * w_b;
            let w = (v01 + v09 / (v10 + vk * vm.sqrt())).max(v01).min(v10);
            out_row[x..x + 8].copy_from_slice(&w.to_array());
            x += 8;
            b += 2;
        }

        // Right tail (up to 9 pixels).
        while x < width {
            let bx_f = (x as f32 - 2.0) * 0.25;
            let bx0 = (bx_f.floor() as isize).max(0) as usize;
            let bx1 = (bx0 + 1).min(max_bx);
            let fx = (bx_f - bx0 as f32).clamp(0.0, 1.0);
            let m = row_y[bx0] * (1.0 - fx) + row_y[bx1] * fx;
            out_row[x] = (0.1 + 0.9 / (1.0 + K * m.sqrt())).clamp(0.1, 1.0);
            x += 1;
        }
    }

    Ok(())
}

/// Fused bilinear upscale from block grid to per-pixel masking weights.
/// Eliminates an intermediate full-image `Vec<f32>` allocation and vectorizes
/// `sqrt` + reciprocal weight computation.
fn upscale_and_weights(
    blocks: &[f32],
    block_w: usize,
    block_h: usize,
    width: usize,
    height: usize,
    stop: &dyn enough::Stop,
) -> Result<Vec<f32>> {
    if width == 0 || height == 0 || block_w == 0 || block_h == 0 {
        return Ok(Vec::new());
    }
    let mut output = vec![0.0f32; width * height];
    archmage::attuned!(
        upscale_and_weights_tier(blocks, block_w, block_h, width, height, &mut output, stop),
        [_v3, _neon, _wasm128, _scalar]
    )?;
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat_image(r: u8, g: u8, b: u8, width: usize, height: usize) -> Vec<crate::packed::Rgb8> {
        vec![crate::packed::Rgb8 { r, g, b }; width * height]
    }

    #[test]
    fn flat_image_high_weights() {
        let pixels = flat_image(128, 128, 128, 16, 16);
        let weights = compute_masking_weights(&pixels, 16, 16);
        assert_eq!(weights.len(), 256);
        // All pixels identical → zero contrast → weight should be ~1.0
        for &w in &weights {
            assert!(w > 0.95, "expected high weight for flat image, got {w}");
        }
    }

    #[test]
    fn checkerboard_low_weights() {
        let mut pixels = Vec::with_capacity(16 * 16);
        for y in 0..16 {
            for x in 0..16 {
                if (x + y) % 2 == 0 {
                    pixels.push(crate::packed::Rgb8 { r: 0, g: 0, b: 0 });
                } else {
                    pixels.push(crate::packed::Rgb8 {
                        r: 255,
                        g: 255,
                        b: 255,
                    });
                }
            }
        }
        let weights = compute_masking_weights(&pixels, 16, 16);
        assert_eq!(weights.len(), 256);
        let mean: f32 = weights.iter().sum::<f32>() / weights.len() as f32;
        // High contrast checkerboard → low mean weight
        assert!(
            mean < 0.5,
            "expected low mean weight for checkerboard, got {mean}"
        );
    }

    #[test]
    fn weights_in_valid_range() {
        let mut pixels = Vec::with_capacity(32 * 32);
        for i in 0..(32 * 32) {
            let v = (i % 256) as u8;
            pixels.push(crate::packed::Rgb8 { r: v, g: v, b: v });
        }
        let weights = compute_masking_weights(&pixels, 32, 32);
        for &w in &weights {
            assert!(
                (0.1..=1.0).contains(&w),
                "weight {w} out of range [0.1, 1.0]"
            );
        }
    }
}
