#[cfg(test)]
extern crate alloc;
#[cfg(test)]
use alloc::vec::Vec;

#[cfg(test)]
use super::{POLL_PIXELS, RowPoll};
use crate::oklab::OKLab;

/// Reference full-image edge-aware dither map (used by unit tests to verify
/// parity against the streaming L1-resident SIMD [`compute_dither_map_row`]).
#[cfg(test)]
pub(super) fn compute_dither_map(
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
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
pub(crate) fn compute_dither_map_row<T: magetypes::simd::backends::F32x8Convert>(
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

        // Interior (1..width - 1): 8-wide SIMD with overlapping tail (zero scalar tail loop).
        let simd_end = width - 1;
        if simd_end >= 9 {
            let v_low = f32x8::splat_t(token, EDGE_LOW);
            let v_inv = f32x8::splat_t(token, INV_RANGE);
            let v_atten = f32x8::splat_t(token, ATTEN);
            let v_zero = f32x8::splat_t(token, 0.0);
            let v_one = f32x8::splat_t(token, 1.0);

            let mut x = 1usize;
            loop {
                let ix = x.min(simd_end - 8);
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
                    let xi = ix + i;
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
                out_row[ix..ix + 8].copy_from_slice(&w.to_array());
                if ix + 8 == simd_end {
                    break;
                }
                x += 8;
            }
        } else {
            for x in 1..simd_end {
                let c = cur_row[x];
                let d = c
                    .distance_sq(cur_row[x - 1])
                    .max(c.distance_sq(cur_row[x + 1]))
                    .max(c.distance_sq(prev_row[x]))
                    .max(c.distance_sq(next_row[x]));
                out_row[x] = edge_weight(d);
            }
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
