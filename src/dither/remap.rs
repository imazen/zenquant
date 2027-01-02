extern crate alloc;
use alloc::vec::Vec;
use whereat::ResultAtExt;

use super::{DitherParams, POLL_PIXELS};
use crate::metric::MpeAccumulator;
use crate::oklab::OKLab;
use crate::palette::Palette;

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
    precomputed_labs: Option<&[OKLab]>,
    palette: &Palette,
    transparent_idx: u8,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<u8>> {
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
    archmage::attuned!(
        simple_remap_rgba_alpha_tier(pixels, labs, &pal_alpha, transparent_idx, stop),
        [_v3, _neon, _wasm128, _scalar]
    )
    .at()
}

#[archmage::attune(_*_t)]
fn simple_remap_3ch_tier<P: crate::packed::Pixel3ch>(
    token: Token,
    pixels: &[P],
    labs: &[OKLab],
    palette: &Palette,
    transparent_idx: u8,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<u8>> {
    let mut indices = Vec::with_capacity(pixels.len());
    let has_cache = palette.has_nn_cache();
    let may_stop = stop.may_stop();
    for (pchunk, lchunk) in pixels.chunks(POLL_PIXELS).zip(labs.chunks(POLL_PIXELS)) {
        if may_stop {
            crate::error::check_stop(stop)?;
        }
        if has_cache {
            for (p, &lab) in pchunk.iter().zip(lchunk) {
                if p.is_transparent() {
                    indices.push(transparent_idx);
                } else {
                    let (r, g, b) = p.rgb();
                    let seed = palette.nearest_cached(r, g, b);
                    indices.push(crate::simd::nearest_exact_seeded_simd(
                        token, palette, lab, seed,
                    ));
                }
            }
        } else {
            let layout = palette.simd_layout();
            for (p, &lab) in pchunk.iter().zip(lchunk) {
                if p.is_transparent() {
                    indices.push(transparent_idx);
                } else {
                    indices.push(crate::simd::palette_nearest_with_token(token, layout, lab));
                }
            }
        }
    }
    Ok(indices)
}

/// Simple exact nearest-color remap without dithering (RGB).
pub(crate) fn simple_remap(
    pixels: &[crate::packed::Rgb8],
    precomputed_labs: Option<&[OKLab]>,
    palette: &Palette,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<u8>> {
    let owned_labs;
    let labs: &[OKLab] = if let Some(labs) = precomputed_labs {
        labs
    } else {
        owned_labs =
            crate::simd::batch_oklab_with_transform_and_stop(pixels, palette.transform(), stop)
                .at()?;
        &owned_labs
    };
    archmage::attuned!(
        simple_remap_3ch_tier(pixels, labs, palette, 0, stop),
        [_v3, _neon, _wasm128, _scalar]
    )
    .at()
}

/// Simple exact nearest-color remap without dithering (binary-alpha RGBA).
pub(crate) fn simple_remap_rgba(
    pixels: &[crate::packed::Rgba8],
    precomputed_labs: Option<&[OKLab]>,
    palette: &Palette,
    transparent_idx: u8,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<u8>> {
    let owned_labs;
    let labs: &[OKLab] = if let Some(labs) = precomputed_labs {
        labs
    } else {
        owned_labs =
            crate::simd::batch_oklab_with_transform_and_stop(pixels, palette.transform(), stop)
                .at()?;
        &owned_labs
    };
    archmage::attuned!(
        simple_remap_3ch_tier(pixels, labs, palette, transparent_idx, stop),
        [_v3, _neon, _wasm128, _scalar]
    )
    .at()
}

pub(super) fn measure_remap<P>(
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
