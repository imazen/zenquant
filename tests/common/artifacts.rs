//! Palette-aware perceptual artifact detector for quantization & dithering tests.
//!
//! Catches the concrete dither & lookup defects that aggregate metrics (PSNR,
//! SSIM2, MPE) dilute away:
//!
//! 1. **Cross-hue salt (`cross_hue_salt`)**: wide `>= 45°` OKLab hue jumps on
//!    chromatic pixels (e.g. mint-green dots on warm skin, or LUT-seed misses
//!    past the 16-neighbor block) when the true nearest palette entry is closer
//!    in chroma.
//! 2. **Hue-orthogonal salt (`perp_hue_salt`)**: side-hue excursions where the
//!    hue-perpendicular chroma error exceeds `0.025` OKLab and is `> 3×` worse
//!    than the exact nearest palette entry (e.g. lip-red measles on warm
//!    golden-tan skin, or `30°–44°` olive dots on peach skin), without false
//!    positives on same-hue 16–64c gradients.
//! 3. **Neutral-tint salt (`neutral_tint_salt`)**: neutral source pixels whose
//!    exact nearest entry is also neutral, quantized to a saturated color (e.g.
//!    tan or cyan dots on a neutral gray polygon border).
//! 4. **Flat-background edge-halo specks (`bg_halo_specks`)**: near-exact
//!    pixels (`d_near < 0.012`) sitting on a flat background (`>= 3` of 8
//!    immediate 3×3 source neighbors within `0.006` OKLab of `nearest`) within
//!    2 px of a sharp high-contrast edge (`5×5` OKLab span `> 0.20`), where
//!    dithering jumps `> 0.015` OKLab away from `nearest` (e.g. floating gray
//!    dots outside aliased polygons or chart lines).
//! 5. **Flat-field bleed (`flat_exact_bleed`)**: pixels whose source color is
//!    an exact palette match (`d_near < 1e-4`) yet output jumps `> 0.015`
//!    OKLab (e.g. error-diffusion bleed onto pure white backgrounds).

use rgb::{RGB, RGBA};
use zenquant::_internals::srgb_to_oklab;

/// Single worst-offending pixel for actionable failure diagnostics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArtifactHotspot {
    pub x: usize,
    pub y: usize,
    pub orig: [u8; 3],
    pub quant: [u8; 3],
    pub nearest: [u8; 3],
    pub score: f32,
}

/// Per-image counts and worst hotspots across all five artifact classes.
#[derive(Debug, Clone, Default)]
pub struct ArtifactAudit {
    pub cross_hue_salt: usize,
    pub perp_hue_salt: usize,
    pub neutral_tint_salt: usize,
    pub bg_halo_specks: usize,
    pub flat_exact_bleed: usize,
    pub worst_hue_salt: Option<ArtifactHotspot>,
    pub worst_halo: Option<ArtifactHotspot>,
}

impl ArtifactAudit {
    /// Combined cross-hue + hue-orthogonal salt count.
    pub fn total_hue_salt(&self) -> usize {
        self.cross_hue_salt + self.perp_hue_salt
    }
}

#[inline(always)]
fn dist_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dl = a[0] - b[0];
    let da = a[1] - b[1];
    let db = a[2] - b[2];
    dl * dl + da * da + db * db
}

#[inline(always)]
fn to_lab(r: u8, g: u8, b: u8) -> [f32; 3] {
    let l = srgb_to_oklab(r, g, b);
    [l.l, l.a, l.b]
}

fn exact_nearest_idx(orig: [f32; 3], pal_labs: &[[f32; 3]]) -> (usize, f32) {
    let mut best_i = 0usize;
    let mut best_d2 = f32::INFINITY;
    for (i, &p) in pal_labs.iter().enumerate() {
        let d2 = dist_sq(orig, p);
        if d2 < best_d2 {
            best_d2 = d2;
            best_i = i;
        }
    }
    (best_i, best_d2)
}

/// Compute separable 5×5 OKLab `(L_max-L_min)^2 + (a_max-a_min)^2 + (b_max-b_min)^2`.
fn compute_span5_sq(labs: &[[f32; 3]], width: usize, height: usize) -> Vec<f32> {
    let n = width * height;
    if n == 0 {
        return Vec::new();
    }
    let mut hmin = vec![[0.0f32; 3]; n];
    let mut hmax = vec![[0.0f32; 3]; n];
    let last_x = width - 1;
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let mut mn = [f32::INFINITY; 3];
            let mut mx = [f32::NEG_INFINITY; 3];
            for dx in 0..5usize {
                let sx = (x + dx).saturating_sub(2).min(last_x);
                let p = labs[row + sx];
                for c in 0..3 {
                    mn[c] = mn[c].min(p[c]);
                    mx[c] = mx[c].max(p[c]);
                }
            }
            hmin[row + x] = mn;
            hmax[row + x] = mx;
        }
    }

    let mut span_sq = vec![0.0f32; n];
    let last_y = height - 1;
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let mut mn = [f32::INFINITY; 3];
            let mut mx = [f32::NEG_INFINITY; 3];
            for dy in 0..5usize {
                let sy = (y + dy).saturating_sub(2).min(last_y);
                let idx = sy * width + x;
                for c in 0..3 {
                    mn[c] = mn[c].min(hmin[idx][c]);
                    mx[c] = mx[c].max(hmax[idx][c]);
                }
            }
            let dl = mx[0] - mn[0];
            let da = mx[1] - mn[1];
            let db = mx[2] - mn[2];
            span_sq[row + x] = dl * dl + da * da + db * db;
        }
    }
    span_sq
}

/// Audit a quantized RGB image against its original pixels and palette.
pub fn audit_rgb(
    orig: &[RGB<u8>],
    indices: &[u8],
    palette: &[[u8; 3]],
    width: usize,
    height: usize,
) -> ArtifactAudit {
    let valid = vec![true; width * height];
    let orig_rgb: Vec<[u8; 3]> = orig.iter().map(|p| [p.r, p.g, p.b]).collect();
    audit_core(&orig_rgb, indices, palette, &valid, width, height)
}

/// Audit a quantized RGBA image (evaluates opaque pixels `a == 255` against
/// opaque palette entries `a == 255`, matching the encoder's opacity invariant).
pub fn audit_rgba(
    orig: &[RGBA<u8>],
    indices: &[u8],
    palette_rgba: &[[u8; 4]],
    width: usize,
    height: usize,
) -> ArtifactAudit {
    let orig_rgb: Vec<[u8; 3]> = orig.iter().map(|p| [p.r, p.g, p.b]).collect();
    let valid: Vec<bool> = orig.iter().map(|p| p.a == 255).collect();
    let pal_rgb: Vec<[u8; 3]> = palette_rgba.iter().map(|c| [c[0], c[1], c[2]]).collect();
    let pal_opaque: Vec<bool> = palette_rgba.iter().map(|c| c[3] == 255).collect();
    audit_core_filtered(
        &orig_rgb,
        indices,
        &pal_rgb,
        &pal_opaque,
        &valid,
        width,
        height,
    )
}

fn audit_core(
    orig_rgb: &[[u8; 3]],
    indices: &[u8],
    palette: &[[u8; 3]],
    valid: &[bool],
    width: usize,
    height: usize,
) -> ArtifactAudit {
    let pal_valid = vec![true; palette.len()];
    audit_core_filtered(orig_rgb, indices, palette, &pal_valid, valid, width, height)
}

fn audit_core_filtered(
    orig_rgb: &[[u8; 3]],
    indices: &[u8],
    palette: &[[u8; 3]],
    pal_valid: &[bool],
    valid: &[bool],
    width: usize,
    height: usize,
) -> ArtifactAudit {
    assert_eq!(orig_rgb.len(), width * height);
    assert_eq!(indices.len(), width * height);

    let orig_labs: Vec<[f32; 3]> = orig_rgb.iter().map(|&[r, g, b]| to_lab(r, g, b)).collect();
    let pal_labs: Vec<[f32; 3]> = palette
        .iter()
        .enumerate()
        .map(|(i, &[r, g, b])| {
            if pal_valid[i] {
                to_lab(r, g, b)
            } else {
                [1e6, 1e6, 1e6]
            }
        })
        .collect();
    let span5_sq = compute_span5_sq(&orig_labs, width, height);

    let mut report = ArtifactAudit::default();
    let mut worst_hue_score = 0.0f32;
    let mut worst_halo_score = 0.0f32;

    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            if !valid[idx] {
                continue;
            }
            let qi = indices[idx] as usize;
            if qi >= pal_labs.len() || !pal_valid[qi] {
                continue;
            }

            let o = orig_labs[idx];
            let q = pal_labs[qi];
            let (ni, d_near_sq) = exact_nearest_idx(o, &pal_labs);
            let n = pal_labs[ni];

            let dq_sq = dist_sq(o, q);
            let dc_q_sq = (q[1] - o[1]).powi(2) + (q[2] - o[2]).powi(2);
            let dc_n_sq = (n[1] - o[1]).powi(2) + (n[2] - o[2]).powi(2);
            let c_o_sq = o[1] * o[1] + o[2] * o[2];
            let c_q_sq = q[1] * q[1] + q[2] * q[2];
            let c_n_sq = n[1] * n[1] + n[2] * n[2];

            // 1. Wide cross-hue salt (>= 45 deg, dc_q > 0.028, dc_q > 1.25 * dc_n).
            let dot = o[1] * q[1] + o[2] * q[2];
            let is_cross = c_o_sq > 0.020 * 0.020
                && c_q_sq > 0.010 * 0.010
                && dc_q_sq > 0.028 * 0.028
                && dc_q_sq > (1.25 * 1.25) * dc_n_sq
                && (dot <= 0.0 || dot * dot < 0.50 * c_o_sq * c_q_sq);

            if is_cross {
                report.cross_hue_salt += 1;
                let sc = dc_q_sq.sqrt();
                if sc > worst_hue_score {
                    worst_hue_score = sc;
                    report.worst_hue_salt = Some(ArtifactHotspot {
                        x,
                        y,
                        orig: orig_rgb[idx],
                        quant: palette[qi],
                        nearest: palette[ni],
                        score: sc,
                    });
                }
            } else if c_o_sq > 0.020 * 0.020 && dc_q_sq > dc_n_sq {
                // 2. Hue-orthogonal side-hue salt (d_perp_q > 0.025, > 3x d_perp_n).
                let cross_q = o[1] * q[2] - o[2] * q[1];
                let cross_n = o[1] * n[2] - o[2] * n[1];
                let cq2 = cross_q * cross_q;
                if cq2 > (0.025 * 0.025) * c_o_sq && cq2 > 9.0 * cross_n * cross_n {
                    report.perp_hue_salt += 1;
                    let sc = (cq2 / c_o_sq).sqrt();
                    if sc > worst_hue_score {
                        worst_hue_score = sc;
                        report.worst_hue_salt = Some(ArtifactHotspot {
                            x,
                            y,
                            orig: orig_rgb[idx],
                            quant: palette[qi],
                            nearest: palette[ni],
                            score: sc,
                        });
                    }
                }
            }

            // 3. Neutral-to-chromatic tint salt.
            if c_o_sq < 0.012 * 0.012 && c_n_sq < 0.016 * 0.016 && c_q_sq > 0.030 * 0.030 {
                report.neutral_tint_salt += 1;
            }

            // 4. Flat-background sharp-edge halo specks.
            let step_qn_sq = dist_sq(q, n);
            if d_near_sq < 0.012 * 0.012
                && span5_sq[idx] > 0.20 * 0.20
                && step_qn_sq > 0.015 * 0.015
                && dq_sq > (1.5 * 1.5) * d_near_sq
            {
                let mut flat_nbrs = 0u32;
                for dy in -1isize..=1 {
                    let sy = (y as isize + dy).clamp(0, height as isize - 1) as usize;
                    for dx in -1isize..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let sx = (x as isize + dx).clamp(0, width as isize - 1) as usize;
                        if dist_sq(orig_labs[sy * width + sx], n) < 0.006 * 0.006 {
                            flat_nbrs += 1;
                        }
                    }
                }
                if flat_nbrs >= 3 {
                    report.bg_halo_specks += 1;
                    let sc = step_qn_sq.sqrt();
                    if sc > worst_halo_score {
                        worst_halo_score = sc;
                        report.worst_halo = Some(ArtifactHotspot {
                            x,
                            y,
                            orig: orig_rgb[idx],
                            quant: palette[qi],
                            nearest: palette[ni],
                            score: sc,
                        });
                    }
                }
            }

            // 5. Exact-palette flat-field bleed.
            if d_near_sq < 1e-8 && dq_sq > 0.015 * 0.015 {
                report.flat_exact_bleed += 1;
            }
        }
    }

    report
}
