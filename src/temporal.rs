//! Stateful temporal remapping for video and animation sequences.
//!
//! [`TemporalRemapper`] keeps the shared palette (with its lookup caches and
//! 4D alpha slab structure) and per-pixel reference OKLab values across frames:
//!
//! - Every pixel tracks `ref_lab[i]`, the source OKLab color at the most recent
//!   frame where pixel `i` was unlocked and re-quantized.
//! - On each subsequent frame, if `orig_lab[i].distance_sq(ref_lab[i]) <= tol²`
//!   (and `|orig_alpha - ref_alpha| <= tol` for full-alpha palettes), pixel `i`
//!   keeps its previous palette index — locking **all** static dithered pixels
//!   (not just undithered nearest matches), eliminating static-background
//!   shimmer, and absorbing minor video compression noise.
//! - Because distance is measured against `ref_lab[i]` (when the lock was set)
//!   rather than frame `t - 1`, slow fades and gradual lighting changes unlock
//!   automatically once cumulative drift exceeds `tol`, preventing ghosting.
//! - Locked pixels emit only their own static residual error into neighboring
//!   unlocked pixels, and post-dither Viterbi / run-extension refinement never
//!   flips locked pixels.

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;

#[allow(unused_imports)]
use num_traits::Float;
use whereat::{ResultAtExt, at};

use crate::blue_noise;
use crate::dither::{DitherMode, clamp_fs_in_err_3ch, clamp_fs_in_err_4ch};
use crate::error::{QuantizeError, Result, check_stop};
use crate::masking;
use crate::oklab::OKLab;
use crate::palette::Palette;
use crate::remap;
use crate::simd::{self, PaletteSimdAlpha};
use crate::{Quality, QuantizeConfig, QuantizeTuning, resolve_config};

/// Default OKLab Euclidean distance threshold (~1.3 sRGB steps) for locking
/// static and near-static pixels across frames.
pub(crate) const DEFAULT_TEMPORAL_TOLERANCE: f32 = 0.005;

const POLL_PIXELS: usize = 8192;

// Only modify staging storage until the frame has passed its final stop check.
// A retry must discard any partially staged reference left by cancellation.
fn stage_reference<T: Copy>(
    staging: &mut Vec<T>,
    previous: Option<&[T]>,
    len: usize,
    fill: T,
    stop: &dyn enough::Stop,
) -> Result<()> {
    staging.clear();
    staging.reserve(len);
    if let Some(previous) = previous {
        return crate::append_samples(staging, previous, stop).at();
    }
    if let Some(stop) = stop.live() {
        while staging.len() < len {
            check_stop(stop)?;
            staging.resize((staging.len() + POLL_PIXELS).min(len), fill);
        }
    } else {
        staging.resize(len, fill);
    }
    Ok(())
}

/// Sentinel stored in `ref_lab[i]` for transparent (`a == 0`) pixels so that
/// any transition from transparent to opaque fails `distance_sq <= tol_sq`
/// (NaN comparisons are always `false`) and unlocks cleanly.
#[inline(always)]
fn transparent_sentinel() -> OKLab {
    OKLab::new(f32::NAN, 0.0, 0.0)
}

/// Stateful per-frame remapper against a shared palette with anti-ghosting
/// temporal stabilization.
///
/// Create via [`QuantizeResult::temporal_remapper`](crate::QuantizeResult::temporal_remapper)
/// after building a shared palette with [`crate::build_palette_views`]. Call [`reset`](Self::reset)
/// on scene cuts (for example at frame indices returned by
/// [`crate::detect_scene_cuts_views`]).
#[derive(Debug, Clone)]
pub struct TemporalRemapper {
    palette: Palette,
    pal_alpha: Option<PaletteSimdAlpha>,
    config: QuantizeConfig,
    effective_config: QuantizeConfig,
    tuning: QuantizeTuning,
    quality_first: bool,
    has_full_alpha: bool,
    tolerance: f32,

    // Committed previous-frame state
    width: usize,
    height: usize,
    has_prev: bool,
    prev_indices: Vec<u8>,
    ref_lab: Vec<OKLab>,
    ref_alpha: Vec<f32>,

    // Reusable staging & scratch buffers (swapped into committed state on Ok)
    staging_ref_lab: Vec<OKLab>,
    staging_ref_alpha: Vec<f32>,
    locked_mask: Vec<u8>,
}

impl TemporalRemapper {
    pub(crate) fn from_palette(source_palette: &Palette, config: &QuantizeConfig) -> Self {
        let (effective_config, tuning, _needs_metric, quality_first) = resolve_config(config);
        let mut pal = source_palette.clone();
        if !pal.has_nn_cache() {
            pal.build_nn_cache();
        }
        let has_full_alpha = pal.entries_rgba().iter().any(|e| e[3] > 0 && e[3] < 255);
        let pal_alpha = has_full_alpha.then(|| PaletteSimdAlpha::from_palette(&pal));

        Self {
            palette: pal,
            pal_alpha,
            config: config.clone(),
            effective_config,
            tuning,
            quality_first,
            has_full_alpha,
            tolerance: DEFAULT_TEMPORAL_TOLERANCE,
            width: 0,
            height: 0,
            has_prev: false,
            prev_indices: Vec::new(),
            ref_lab: Vec::new(),
            ref_alpha: Vec::new(),
            staging_ref_lab: Vec::new(),
            staging_ref_alpha: Vec::new(),
            locked_mask: Vec::new(),
        }
    }

    /// Set the OKLab Euclidean distance threshold for locking static/near-static
    /// pixels across frames.
    ///
    /// - Default: `0.005` (~1.3 sRGB steps — absorbs minor video noise while
    ///   staying imperceptible on CVVDP).
    /// - `0.0`: locks only bit-identical source pixels (zero approximation).
    /// - Larger values (e.g. `0.007`–`0.010`): stronger shimmer suppression and
    ///   smaller delta frames on noisy live-action video.
    ///
    /// Negative finite values are clamped to `0.0`. Non-finite values (`NaN` or
    /// infinity) cause remap calls to return [`QuantizeError::InvalidQualityScore`].
    #[must_use]
    pub fn with_tolerance(mut self, tolerance: f32) -> Self {
        self.tolerance = if tolerance.is_finite() {
            tolerance.max(0.0)
        } else {
            tolerance
        };
        self
    }

    /// Clear previous-frame temporal state (for example at a scene cut or
    /// non-contiguous seek). The palette and its caches are retained.
    pub fn reset(&mut self) {
        self.has_prev = false;
    }

    /// The shared RGB palette entries (`[r, g, b]`).
    #[must_use]
    pub fn palette(&self) -> &[[u8; 3]] {
        self.palette.entries()
    }

    /// The shared RGBA palette entries (`[r, g, b, a]`).
    #[must_use]
    pub fn palette_rgba(&self) -> &[[u8; 4]] {
        self.palette.entries_rgba()
    }

    /// Index reserved for full transparency (`a == 0`), if present.
    #[must_use]
    pub fn transparent_index(&self) -> Option<u8> {
        self.palette.transparent_index()
    }

    /// Canonical RGB color space (`AlphaMode::None`) of the shared palette bytes.
    #[must_use]
    pub fn color_space(&self) -> zenpixels::ColorSpace {
        self.palette.transform().color_space()
    }

    #[inline]
    pub(crate) fn palette_transform(&self) -> &crate::color_space::ColorTransform {
        self.palette.transform()
    }

    /// Remap the next RGB frame against the shared palette with temporal locking.
    #[cfg(feature = "rgb-interop")]
    pub fn remap(
        &mut self,
        pixels: &[rgb::RGB<u8>],
        width: usize,
        height: usize,
    ) -> Result<Vec<u8>> {
        self.remap_with_stop(pixels, width, height, &enough::Unstoppable)
    }

    /// Same as [`remap`](Self::remap) with cooperative cancellation.
    ///
    /// If cancelled or errored, previously committed frame state is left intact.
    #[cfg(feature = "rgb-interop")]
    pub fn remap_with_stop(
        &mut self,
        pixels: &[rgb::RGB<u8>],
        width: usize,
        height: usize,
        stop: &dyn enough::Stop,
    ) -> Result<Vec<u8>> {
        if !self.palette.transform().is_srgb() {
            check_stop(stop)?;
            return Err(at!(QuantizeError::UnsupportedPixelFormat));
        }
        self.remap_packed(pixels, width, height, stop)
    }

    pub(crate) fn remap_packed(
        &mut self,
        pixels: &[crate::packed::Rgb8],
        width: usize,
        height: usize,
        stop: &dyn enough::Stop,
    ) -> Result<Vec<u8>> {
        let expected = self.validate_common(pixels.len(), width, height, stop)?;
        if self
            .palette
            .entries_rgba()
            .iter()
            .all(|entry| entry[3] == 0)
        {
            return Err(at!(QuantizeError::NoVisibleColors));
        }

        let labs =
            simd::batch_oklab_with_transform_and_stop(pixels, self.palette.transform(), stop)
                .at()?;
        check_stop(stop)?;

        let use_masking = matches!(
            self.effective_config.quality,
            Quality::Balanced | Quality::Best
        );
        let run_lambda = self.effective_run_lambda(use_masking);
        let need_weights = !(self.quality_first
            && matches!(
                self.effective_config.resolved_dither_mode(),
                DitherMode::FloydSteinberg | DitherMode::FloydSteinbergIgn
            )
            && run_lambda == 0.0);
        let weights = if need_weights {
            if use_masking {
                masking::compute_masking_weights_from_labs_with_stop(&labs, width, height, stop)
                    .at()?
            } else {
                vec![1.0f32; expected]
            }
        } else {
            Vec::new()
        };

        let same_dims = self.has_prev && self.width == width && self.height == height;
        stage_reference(
            &mut self.staging_ref_lab,
            same_dims.then_some(self.ref_lab.as_slice()),
            expected,
            OKLab::new(0.0, 0.0, 0.0),
            stop,
        )
        .at()?;
        self.locked_mask.resize(expected, 0);
        let mut indices = vec![0u8; expected];

        let prev_idx_slice: Option<&[u8]> = same_dims.then_some(self.prev_indices.as_slice());
        let tol_sq = self.tolerance * self.tolerance;

        archmage::attuned!(
            temporal_dither_rgb_tier(
                pixels,
                &labs,
                &weights,
                &self.palette,
                width,
                height,
                self.effective_config.resolved_dither_mode(),
                self.effective_config.run_priority.bias(),
                self.tuning.dither_strength,
                prev_idx_slice,
                tol_sq,
                &mut self.staging_ref_lab,
                &mut self.locked_mask,
                &mut indices,
                stop
            ),
            [_v3, _neon, _wasm128, _scalar]
        )?;

        if run_lambda > 0.0 {
            let locked = same_dims.then_some(self.locked_mask.as_slice());
            if matches!(self.effective_config.quality, Quality::Best) {
                remap::viterbi_refine_locked_with_labs(
                    pixels,
                    &labs,
                    width,
                    height,
                    &weights,
                    &self.palette,
                    &mut indices,
                    locked,
                    run_lambda,
                    stop,
                )
                .at()?;
            } else {
                remap::run_extend_refine_locked_with_labs(
                    &labs,
                    width,
                    height,
                    &weights,
                    &self.palette,
                    &mut indices,
                    locked,
                    run_lambda,
                    stop,
                )
                .at()?;
            }
        }

        drop(labs);
        drop(weights);
        check_stop(stop)?;

        // Atomic commit after full frame succeeds
        core::mem::swap(&mut self.ref_lab, &mut self.staging_ref_lab);
        self.prev_indices.resize(expected, 0);
        self.prev_indices.copy_from_slice(&indices);
        self.width = width;
        self.height = height;
        self.has_prev = true;

        Ok(indices)
    }

    /// Remap the next RGBA frame against the shared palette with temporal locking.
    #[cfg(feature = "rgb-interop")]
    pub fn remap_rgba(
        &mut self,
        pixels: &[rgb::RGBA<u8>],
        width: usize,
        height: usize,
    ) -> Result<Vec<u8>> {
        self.remap_rgba_with_stop(pixels, width, height, &enough::Unstoppable)
    }

    /// Same as [`remap_rgba`](Self::remap_rgba) with cooperative cancellation.
    ///
    /// If cancelled or errored, previously committed frame state is left intact.
    #[cfg(feature = "rgb-interop")]
    pub fn remap_rgba_with_stop(
        &mut self,
        pixels: &[rgb::RGBA<u8>],
        width: usize,
        height: usize,
        stop: &dyn enough::Stop,
    ) -> Result<Vec<u8>> {
        if !self.palette.transform().is_srgb() {
            check_stop(stop)?;
            return Err(at!(QuantizeError::UnsupportedPixelFormat));
        }
        self.remap_rgba_packed(pixels, width, height, stop)
    }

    pub(crate) fn remap_rgba_packed(
        &mut self,
        pixels: &[crate::packed::Rgba8],
        width: usize,
        height: usize,
        stop: &dyn enough::Stop,
    ) -> Result<Vec<u8>> {
        let expected = self.validate_common(pixels.len(), width, height, stop)?;

        let unsupported_alpha = if self.palette.transparent_index().is_none() {
            Some((false, QuantizeError::NoTransparentColor))
        } else if self.palette.len() == 1 {
            Some((true, QuantizeError::NoVisibleColors))
        } else {
            None
        };
        if let Some((visible, error)) = unsupported_alpha {
            for chunk in pixels.chunks(POLL_PIXELS) {
                if chunk.iter().any(|p| (p.a != 0) == visible) {
                    return Err(at!(error));
                }
                check_stop(stop)?;
            }
        }

        let labs =
            simd::batch_oklab_with_transform_and_stop(pixels, self.palette.transform(), stop)
                .at()?;
        check_stop(stop)?;

        let use_masking = matches!(
            self.effective_config.quality,
            Quality::Balanced | Quality::Best
        );
        let run_lambda = self.effective_run_lambda(use_masking);
        let need_weights = !(self.quality_first
            && matches!(
                self.effective_config.resolved_dither_mode(),
                DitherMode::FloydSteinberg | DitherMode::FloydSteinbergIgn
            )
            && run_lambda == 0.0);
        let weights = if need_weights {
            if use_masking {
                masking::compute_masking_weights_from_labs_with_stop(&labs, width, height, stop)
                    .at()?
            } else {
                vec![1.0f32; expected]
            }
        } else {
            Vec::new()
        };

        let same_dims = self.has_prev && self.width == width && self.height == height;
        stage_reference(
            &mut self.staging_ref_lab,
            same_dims.then_some(self.ref_lab.as_slice()),
            expected,
            transparent_sentinel(),
            stop,
        )
        .at()?;
        if self.has_full_alpha {
            stage_reference(
                &mut self.staging_ref_alpha,
                (same_dims && self.ref_alpha.len() == expected)
                    .then_some(self.ref_alpha.as_slice()),
                expected,
                0.0,
                stop,
            )
            .at()?;
        }
        self.locked_mask.resize(expected, 0);
        let mut indices = vec![0u8; expected];

        let prev_idx_slice: Option<&[u8]> = same_dims.then_some(self.prev_indices.as_slice());
        let tol = self.tolerance;
        let tol_sq = tol * tol;

        if let Some(pal_alpha) = self.pal_alpha.as_ref() {
            archmage::attuned!(
                temporal_dither_rgba_alpha_tier(
                    pixels,
                    &labs,
                    &weights,
                    &self.palette,
                    pal_alpha,
                    width,
                    height,
                    self.effective_config.resolved_dither_mode(),
                    self.tuning.dither_strength,
                    prev_idx_slice,
                    tol,
                    tol_sq,
                    &mut self.staging_ref_lab,
                    &mut self.staging_ref_alpha,
                    &mut self.locked_mask,
                    &mut indices,
                    stop
                ),
                [_v3, _neon, _wasm128, _scalar]
            )?;
        } else {
            archmage::attuned!(
                temporal_dither_rgba_binary_tier(
                    pixels,
                    &labs,
                    &weights,
                    &self.palette,
                    width,
                    height,
                    self.effective_config.resolved_dither_mode(),
                    self.effective_config.run_priority.bias(),
                    self.tuning.dither_strength,
                    prev_idx_slice,
                    tol_sq,
                    &mut self.staging_ref_lab,
                    &mut self.locked_mask,
                    &mut indices,
                    stop
                ),
                [_v3, _neon, _wasm128, _scalar]
            )?;
        }

        if run_lambda > 0.0 {
            let locked = same_dims.then_some(self.locked_mask.as_slice());
            if matches!(self.effective_config.quality, Quality::Best) {
                remap::viterbi_refine_rgba_locked_with_labs(
                    pixels,
                    &labs,
                    width,
                    height,
                    &weights,
                    &self.palette,
                    &mut indices,
                    locked,
                    run_lambda,
                    stop,
                )
                .at()?;
            } else {
                remap::run_extend_refine_rgba_locked_with_labs(
                    pixels,
                    &labs,
                    width,
                    height,
                    &weights,
                    &self.palette,
                    &mut indices,
                    locked,
                    run_lambda,
                    stop,
                )
                .at()?;
            }
        }

        drop(labs);
        drop(weights);
        check_stop(stop)?;

        // Atomic commit after full frame succeeds
        core::mem::swap(&mut self.ref_lab, &mut self.staging_ref_lab);
        if self.has_full_alpha {
            core::mem::swap(&mut self.ref_alpha, &mut self.staging_ref_alpha);
        }
        self.prev_indices.resize(expected, 0);
        self.prev_indices.copy_from_slice(&indices);
        self.width = width;
        self.height = height;
        self.has_prev = true;

        Ok(indices)
    }

    pub(crate) fn validate_common(
        &self,
        len: usize,
        width: usize,
        height: usize,
        stop: &dyn enough::Stop,
    ) -> Result<usize> {
        if !self.tolerance.is_finite() {
            return Err(at!(QuantizeError::InvalidQualityScore {
                setting: "temporal_tolerance",
                value: self.tolerance,
            }));
        }
        if width == 0 || height == 0 {
            return Err(at!(QuantizeError::ZeroDimension));
        }
        let expected = width
            .checked_mul(height)
            .ok_or_else(|| at!(QuantizeError::DimensionOverflow { width, height }))?;
        crate::check_pixel_cap(expected, &self.config).at()?;
        if len != expected {
            return Err(at!(QuantizeError::DimensionMismatch { len, width, height }));
        }
        check_stop(stop)?;
        Ok(expected)
    }

    fn effective_run_lambda(&self, use_masking: bool) -> f32 {
        if use_masking {
            self.config
                .viterbi_lambda
                .unwrap_or(match self.effective_config.run_priority {
                    remap::RunPriority::Quality => 0.0,
                    remap::RunPriority::Balanced => 0.01,
                    remap::RunPriority::Compression => 0.02,
                })
                * self.tuning.viterbi_lambda_scale
        } else {
            self.config.viterbi_lambda.unwrap_or(0.0)
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[archmage::attune(_*_t)]
fn temporal_dither_rgb_tier(
    token: Token,
    pixels: &[crate::packed::Rgb8],
    labs: &[OKLab],
    weights: &[f32],
    palette: &Palette,
    width: usize,
    height: usize,
    mode: DitherMode,
    run_bias: f32,
    dither_strength: f32,
    prev_indices: Option<&[u8]>,
    tol_sq: f32,
    ref_lab: &mut [OKLab],
    locked_mask: &mut [u8],
    indices: &mut [u8],
    stop: &dyn enough::Stop,
) -> Result<()> {
    let poll_stride = (POLL_PIXELS / width.max(1)).max(1);

    if mode == DitherMode::None {
        for y in 0..height {
            if y % poll_stride == 0 {
                check_stop(stop)?;
            }
            let row = y * width;
            for x in 0..width {
                let i = row + x;
                let orig = labs[i];
                if let Some(prev) = prev_indices
                    && orig.distance_sq(ref_lab[i]) <= tol_sq
                {
                    indices[i] = prev[i];
                    locked_mask[i] = 1;
                    continue;
                }
                let p = pixels[i];
                let seed = palette.nearest_cached(p.r, p.g, p.b);
                let (chosen, _) = simd::nearest_seeded_simd(token, palette, orig, seed);
                indices[i] = chosen;
                ref_lab[i] = orig;
                locked_mask[i] = 0;
            }
        }
        return Ok(());
    }

    if matches!(mode, DitherMode::BlueNoise | DitherMode::OrderedIgn) {
        if mode == DitherMode::OrderedIgn {
            return temporal_ordered_rgb::<_, true>(
                token,
                pixels,
                labs,
                palette,
                width,
                height,
                dither_strength,
                prev_indices,
                tol_sq,
                ref_lab,
                locked_mask,
                indices,
                poll_stride,
                stop,
            );
        }
        return temporal_ordered_rgb::<_, false>(
            token,
            pixels,
            labs,
            palette,
            width,
            height,
            dither_strength,
            prev_indices,
            tol_sq,
            ref_lab,
            locked_mask,
            indices,
            poll_stride,
            stop,
        );
    }

    if mode == DitherMode::FloydSteinbergIgn {
        temporal_diffuse_rgb::<_, true>(
            token,
            pixels,
            labs,
            weights,
            palette,
            width,
            height,
            mode,
            run_bias,
            dither_strength,
            prev_indices,
            tol_sq,
            ref_lab,
            locked_mask,
            indices,
            poll_stride,
            stop,
        )
    } else {
        temporal_diffuse_rgb::<_, false>(
            token,
            pixels,
            labs,
            weights,
            palette,
            width,
            height,
            mode,
            run_bias,
            dither_strength,
            prev_indices,
            tol_sq,
            ref_lab,
            locked_mask,
            indices,
            poll_stride,
            stop,
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn temporal_ordered_rgb<T: magetypes::simd::backends::F32x8Convert, const USE_IGN: bool>(
    token: T,
    pixels: &[crate::packed::Rgb8],
    labs: &[OKLab],
    palette: &Palette,
    width: usize,
    height: usize,
    dither_strength: f32,
    prev_indices: Option<&[u8]>,
    tol_sq: f32,
    ref_lab: &mut [OKLab],
    locked_mask: &mut [u8],
    indices: &mut [u8],
    poll_stride: usize,
    stop: &dyn enough::Stop,
) -> Result<()> {
    let noise_l = dither_strength * 0.15;
    let noise_ab = dither_strength * 0.06;
    for y in 0..height {
        if y % poll_stride == 0 {
            check_stop(stop)?;
        }
        let row = y * width;
        let mut ign = blue_noise::IgnRow::new(y, width, true);
        for x in 0..width {
            let i = row + x;
            let orig = labs[i];
            if let Some(prev) = prev_indices
                && orig.distance_sq(ref_lab[i]) <= tol_sq
            {
                if USE_IGN {
                    ign.advance(true);
                }
                indices[i] = prev[i];
                locked_mask[i] = 1;
                continue;
            }
            let t = if USE_IGN {
                ign.next(true)
            } else {
                blue_noise::threshold(x, y)
            };
            let noisy = OKLab::new(
                (orig.l + t * noise_l).clamp(-0.05, 1.05),
                (orig.a + t * noise_ab).clamp(-0.55, 0.55),
                (orig.b + t * noise_ab).clamp(-0.55, 0.55),
            );
            let p = pixels[i];
            let seed = palette.nearest_cached(p.r, p.g, p.b);
            let (chosen, _) = simd::nearest_seeded_oklab_fallback_simd(token, palette, noisy, seed);
            indices[i] = chosen;
            ref_lab[i] = orig;
            locked_mask[i] = 0;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn temporal_diffuse_rgb<T: magetypes::simd::backends::F32x8Convert, const IGN_JITTER: bool>(
    token: T,
    pixels: &[crate::packed::Rgb8],
    labs: &[OKLab],
    weights: &[f32],
    palette: &Palette,
    width: usize,
    height: usize,
    mode: DitherMode,
    run_bias: f32,
    dither_strength: f32,
    prev_indices: Option<&[u8]>,
    tol_sq: f32,
    ref_lab: &mut [OKLab],
    locked_mask: &mut [u8],
    indices: &mut [u8],
    poll_stride: usize,
    stop: &dyn enough::Stop,
) -> Result<()> {
    let entries = palette.entries_oklab();
    let half_min_sep = palette.half_min_sep_sq();
    let adaptive = matches!(
        mode,
        DitherMode::Adaptive | DitherMode::SierraLite | DitherMode::Linear | DitherMode::Ordered
    );
    let is_fs_quality = matches!(
        mode,
        DitherMode::FloydSteinberg | DitherMode::FloydSteinbergIgn
    );
    let use_sierra = mode == DitherMode::SierraLite;
    let linear = mode == DitherMode::Linear;
    let use_fallback =
        matches!(mode, DitherMode::Adaptive | DitherMode::SierraLite) && dither_strength > 0.4;
    let use_damping =
        matches!(mode, DitherMode::Adaptive | DitherMode::SierraLite) && dither_strength > 0.3;
    let max_err_sq = 0.005 * dither_strength;

    let mut cur_err = vec![[0.0f32; 3]; width];
    let mut next_err = vec![[0.0f32; 3]; width];

    for y in 0..height {
        if y % poll_stride == 0 {
            check_stop(stop)?;
        }
        let row_start = y * width;
        let has_next = y + 1 < height;
        let forward = linear || y % 2 == 0;

        let mut carry_l = 0.0f32;
        let mut carry_a = 0.0f32;
        let mut carry_b = 0.0f32;
        let mut nr_prev_l = 0.0f32;
        let mut nr_prev_a = 0.0f32;
        let mut nr_prev_b = 0.0f32;
        let mut nr_curr_l = 0.0f32;
        let mut nr_curr_a = 0.0f32;
        let mut nr_curr_b = 0.0f32;
        let mut prev_idx_run: Option<u8> = None;
        let mut ign = blue_noise::IgnRow::new(y, width, forward);

        for step in 0..width {
            let x = if forward { step } else { width - 1 - step };
            let i = row_start + x;
            let orig = labs[i];

            let locked = prev_indices.is_some() && orig.distance_sq(ref_lab[i]) <= tol_sq;
            let (chosen, mut err_l, mut err_a, mut err_b) = if locked {
                let c = prev_indices.unwrap()[i];
                let cl = entries[c as usize];
                locked_mask[i] = 1;
                (
                    c,
                    (orig.l - cl.l) * dither_strength,
                    (orig.a - cl.a) * dither_strength,
                    (orig.b - cl.b) * dither_strength,
                )
            } else {
                let ce = cur_err[x];
                let w_in = if adaptive { weights[i] } else { 1.0 };
                let in_l = (ce[0] + carry_l) * w_in;
                let in_a = (ce[1] + carry_a) * w_in;
                let in_b = (ce[2] + carry_b) * w_in;
                let current = if is_fs_quality {
                    clamp_fs_in_err_3ch(orig, in_l, in_a, in_b)
                } else {
                    OKLab::new(
                        (orig.l + in_l).clamp(-0.05, 1.05),
                        (orig.a + in_a).clamp(-0.55, 0.55),
                        (orig.b + in_b).clamp(-0.55, 0.55),
                    )
                };

                let p = pixels[i];
                let seed = palette.nearest_cached(p.r, p.g, p.b);
                let (dithered_best, dithered_dist) =
                    simd::nearest_seeded_oklab_fallback_simd(token, palette, current, seed);

                let (best, best_dist) = if use_fallback {
                    let d_dith = orig.distance_sq(entries[dithered_best as usize]);
                    if d_dith < half_min_sep[dithered_best as usize] {
                        (dithered_best, dithered_dist)
                    } else {
                        let (undith, d_undith) =
                            simd::nearest_seeded_simd(token, palette, orig, seed);
                        if dithered_best == undith || d_dith <= d_undith * 4.0 {
                            (dithered_best, dithered_dist)
                        } else {
                            (undith, current.distance_sq(entries[undith as usize]))
                        }
                    }
                } else {
                    (dithered_best, dithered_dist)
                };

                let c = if run_bias > 0.0 {
                    let w = weights[i];
                    let threshold = run_bias * best_dist * 2.0 * (1.1 - w);
                    let mut alt = best;
                    if let Some(pr) = prev_idx_run {
                        let d = current.distance_sq(entries[pr as usize]);
                        if d < best_dist + threshold && d < best_dist {
                            alt = pr;
                        }
                    }
                    alt
                } else {
                    best
                };

                ref_lab[i] = orig;
                locked_mask[i] = 0;
                let cl = entries[c as usize];
                (
                    c,
                    (current.l - cl.l) * dither_strength,
                    (current.a - cl.a) * dither_strength,
                    (current.b - cl.b) * dither_strength,
                )
            };

            indices[i] = chosen;
            prev_idx_run = Some(chosen);

            if use_damping {
                let err_mag = err_l * err_l + err_a * err_a + err_b * err_b;
                if err_mag > max_err_sq {
                    err_l *= 0.75;
                    err_a *= 0.75;
                    err_b *= 0.75;
                }
            }

            let (w_r, w_bl, w_b, w_br) = if IGN_JITTER {
                blue_noise::fs_ign_weights(ign.next(forward))
            } else {
                (7.0 / 16.0, 3.0 / 16.0, 5.0 / 16.0, 1.0 / 16.0)
            };
            let w_right = if use_sierra { 0.5 } else { w_r };
            carry_l = err_l * w_right;
            carry_a = err_a * w_right;
            carry_b = err_b * w_right;

            if has_next {
                if use_sierra {
                    let ql = err_l * 0.25;
                    let qa = err_a * 0.25;
                    let qb = err_b * 0.25;
                    if forward {
                        if x > 0 {
                            next_err[x - 1] = [nr_prev_l + ql, nr_prev_a + qa, nr_prev_b + qb];
                        }
                    } else if x + 1 < width {
                        next_err[x + 1] = [nr_prev_l + ql, nr_prev_a + qa, nr_prev_b + qb];
                    }
                    nr_prev_l = ql;
                    nr_prev_a = qa;
                    nr_prev_b = qb;
                } else {
                    if forward {
                        if x > 0 {
                            next_err[x - 1] = [
                                nr_prev_l + err_l * w_bl,
                                nr_prev_a + err_a * w_bl,
                                nr_prev_b + err_b * w_bl,
                            ];
                        }
                    } else if x + 1 < width {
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
        }
        if has_next {
            if forward {
                next_err[width - 1] = [nr_prev_l, nr_prev_a, nr_prev_b];
            } else {
                next_err[0] = [nr_prev_l, nr_prev_a, nr_prev_b];
            }
        }
        core::mem::swap(&mut cur_err, &mut next_err);
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[archmage::attune(_*_t)]
fn temporal_dither_rgba_binary_tier(
    token: Token,
    pixels: &[crate::packed::Rgba8],
    labs: &[OKLab],
    weights: &[f32],
    palette: &Palette,
    width: usize,
    height: usize,
    mode: DitherMode,
    run_bias: f32,
    dither_strength: f32,
    prev_indices: Option<&[u8]>,
    tol_sq: f32,
    ref_lab: &mut [OKLab],
    locked_mask: &mut [u8],
    indices: &mut [u8],
    stop: &dyn enough::Stop,
) -> Result<()> {
    let transparent_index = palette.transparent_index();
    let transparent_idx = transparent_index.unwrap_or(0);
    let poll_stride = (POLL_PIXELS / width.max(1)).max(1);

    if mode == DitherMode::None {
        for y in 0..height {
            if y % poll_stride == 0 {
                check_stop(stop)?;
            }
            let row = y * width;
            for x in 0..width {
                let i = row + x;
                let p = pixels[i];
                if p.a == 0 {
                    indices[i] = transparent_idx;
                    ref_lab[i] = transparent_sentinel();
                    locked_mask[i] = 1;
                    continue;
                }
                let orig = labs[i];
                if let Some(prev) = prev_indices
                    && orig.distance_sq(ref_lab[i]) <= tol_sq
                {
                    indices[i] = prev[i];
                    locked_mask[i] = 1;
                    continue;
                }
                let seed = palette.nearest_cached(p.r, p.g, p.b);
                let (chosen, _) = simd::nearest_seeded_simd(token, palette, orig, seed);
                indices[i] = chosen;
                ref_lab[i] = orig;
                locked_mask[i] = 0;
            }
        }
        return Ok(());
    }

    if matches!(mode, DitherMode::BlueNoise | DitherMode::OrderedIgn) {
        if mode == DitherMode::OrderedIgn {
            return temporal_ordered_rgba_binary::<_, true>(
                token,
                pixels,
                labs,
                palette,
                transparent_idx,
                width,
                height,
                dither_strength,
                prev_indices,
                tol_sq,
                ref_lab,
                locked_mask,
                indices,
                poll_stride,
                stop,
            );
        }
        return temporal_ordered_rgba_binary::<_, false>(
            token,
            pixels,
            labs,
            palette,
            transparent_idx,
            width,
            height,
            dither_strength,
            prev_indices,
            tol_sq,
            ref_lab,
            locked_mask,
            indices,
            poll_stride,
            stop,
        );
    }

    if mode == DitherMode::FloydSteinbergIgn {
        temporal_diffuse_rgba_binary::<_, true>(
            token,
            pixels,
            labs,
            weights,
            palette,
            transparent_index,
            transparent_idx,
            width,
            height,
            mode,
            run_bias,
            dither_strength,
            prev_indices,
            tol_sq,
            ref_lab,
            locked_mask,
            indices,
            poll_stride,
            stop,
        )
    } else {
        temporal_diffuse_rgba_binary::<_, false>(
            token,
            pixels,
            labs,
            weights,
            palette,
            transparent_index,
            transparent_idx,
            width,
            height,
            mode,
            run_bias,
            dither_strength,
            prev_indices,
            tol_sq,
            ref_lab,
            locked_mask,
            indices,
            poll_stride,
            stop,
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn temporal_ordered_rgba_binary<T: magetypes::simd::backends::F32x8Convert, const USE_IGN: bool>(
    token: T,
    pixels: &[crate::packed::Rgba8],
    labs: &[OKLab],
    palette: &Palette,
    transparent_idx: u8,
    width: usize,
    height: usize,
    dither_strength: f32,
    prev_indices: Option<&[u8]>,
    tol_sq: f32,
    ref_lab: &mut [OKLab],
    locked_mask: &mut [u8],
    indices: &mut [u8],
    poll_stride: usize,
    stop: &dyn enough::Stop,
) -> Result<()> {
    let noise_l = dither_strength * 0.15;
    let noise_ab = dither_strength * 0.06;
    for y in 0..height {
        if y % poll_stride == 0 {
            check_stop(stop)?;
        }
        let row = y * width;
        let mut ign = blue_noise::IgnRow::new(y, width, true);
        for x in 0..width {
            let i = row + x;
            let p = pixels[i];
            if p.a == 0 {
                if USE_IGN {
                    ign.advance(true);
                }
                indices[i] = transparent_idx;
                ref_lab[i] = transparent_sentinel();
                locked_mask[i] = 1;
                continue;
            }
            let orig = labs[i];
            if let Some(prev) = prev_indices
                && orig.distance_sq(ref_lab[i]) <= tol_sq
            {
                if USE_IGN {
                    ign.advance(true);
                }
                indices[i] = prev[i];
                locked_mask[i] = 1;
                continue;
            }
            let t = if USE_IGN {
                ign.next(true)
            } else {
                blue_noise::threshold(x, y)
            };
            let noisy = OKLab::new(
                (orig.l + t * noise_l).clamp(-0.05, 1.05),
                (orig.a + t * noise_ab).clamp(-0.55, 0.55),
                (orig.b + t * noise_ab).clamp(-0.55, 0.55),
            );
            let seed = palette.nearest_cached(p.r, p.g, p.b);
            let (chosen, _) = simd::nearest_seeded_oklab_fallback_simd(token, palette, noisy, seed);
            indices[i] = chosen;
            ref_lab[i] = orig;
            locked_mask[i] = 0;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn temporal_diffuse_rgba_binary<
    T: magetypes::simd::backends::F32x8Convert,
    const IGN_JITTER: bool,
>(
    token: T,
    pixels: &[crate::packed::Rgba8],
    labs: &[OKLab],
    weights: &[f32],
    palette: &Palette,
    transparent_index: Option<u8>,
    transparent_idx: u8,
    width: usize,
    height: usize,
    mode: DitherMode,
    run_bias: f32,
    dither_strength: f32,
    prev_indices: Option<&[u8]>,
    tol_sq: f32,
    ref_lab: &mut [OKLab],
    locked_mask: &mut [u8],
    indices: &mut [u8],
    poll_stride: usize,
    stop: &dyn enough::Stop,
) -> Result<()> {
    let entries = palette.entries_oklab();
    let half_min_sep = palette.half_min_sep_sq();
    let adaptive = matches!(
        mode,
        DitherMode::Adaptive | DitherMode::SierraLite | DitherMode::Linear | DitherMode::Ordered
    );
    let is_fs_quality = matches!(
        mode,
        DitherMode::FloydSteinberg | DitherMode::FloydSteinbergIgn
    );
    let use_sierra = mode == DitherMode::SierraLite;
    let linear = mode == DitherMode::Linear;
    let use_fallback =
        matches!(mode, DitherMode::Adaptive | DitherMode::SierraLite) && dither_strength > 0.4;
    let use_damping =
        matches!(mode, DitherMode::Adaptive | DitherMode::SierraLite) && dither_strength > 0.3;
    let max_err_sq = 0.005 * dither_strength;

    let mut cur_err = vec![[0.0f32; 3]; width];
    let mut next_err = vec![[0.0f32; 3]; width];

    for y in 0..height {
        if y % poll_stride == 0 {
            check_stop(stop)?;
        }
        let row_start = y * width;
        let has_next = y + 1 < height;
        let forward = linear || y % 2 == 0;

        let mut carry_l = 0.0f32;
        let mut carry_a = 0.0f32;
        let mut carry_b = 0.0f32;
        let mut nr_prev_l = 0.0f32;
        let mut nr_prev_a = 0.0f32;
        let mut nr_prev_b = 0.0f32;
        let mut nr_curr_l = 0.0f32;
        let mut nr_curr_a = 0.0f32;
        let mut nr_curr_b = 0.0f32;
        let mut prev_idx_run: Option<u8> = None;
        let mut ign = blue_noise::IgnRow::new(y, width, forward);

        for step in 0..width {
            let x = if forward { step } else { width - 1 - step };
            let i = row_start + x;
            let p = pixels[i];

            let (chosen, mut err_l, mut err_a, mut err_b) = if p.a == 0 {
                ref_lab[i] = transparent_sentinel();
                locked_mask[i] = 1;
                (transparent_idx, 0.0, 0.0, 0.0)
            } else {
                let orig = labs[i];
                let locked = prev_indices.is_some() && orig.distance_sq(ref_lab[i]) <= tol_sq;
                if locked {
                    let c = prev_indices.unwrap()[i];
                    let cl = entries[c as usize];
                    locked_mask[i] = 1;
                    (
                        c,
                        (orig.l - cl.l) * dither_strength,
                        (orig.a - cl.a) * dither_strength,
                        (orig.b - cl.b) * dither_strength,
                    )
                } else {
                    let ce = cur_err[x];
                    let w_in = if adaptive { weights[i] } else { 1.0 };
                    let in_l = (ce[0] + carry_l) * w_in;
                    let in_a = (ce[1] + carry_a) * w_in;
                    let in_b = (ce[2] + carry_b) * w_in;
                    let current = if is_fs_quality {
                        clamp_fs_in_err_3ch(orig, in_l, in_a, in_b)
                    } else {
                        OKLab::new(
                            (orig.l + in_l).clamp(-0.05, 1.05),
                            (orig.a + in_a).clamp(-0.55, 0.55),
                            (orig.b + in_b).clamp(-0.55, 0.55),
                        )
                    };

                    let seed = palette.nearest_cached(p.r, p.g, p.b);
                    let (dithered_best, dithered_dist) =
                        simd::nearest_seeded_oklab_fallback_simd(token, palette, current, seed);

                    let (best, best_dist) = if use_fallback {
                        let d_dith = orig.distance_sq(entries[dithered_best as usize]);
                        if d_dith < half_min_sep[dithered_best as usize] {
                            (dithered_best, dithered_dist)
                        } else {
                            let (undith, d_undith) =
                                simd::nearest_seeded_simd(token, palette, orig, seed);
                            if dithered_best == undith || d_dith <= d_undith * 4.0 {
                                (dithered_best, dithered_dist)
                            } else {
                                (undith, current.distance_sq(entries[undith as usize]))
                            }
                        }
                    } else {
                        (dithered_best, dithered_dist)
                    };

                    let c = if run_bias > 0.0 {
                        let w = weights[i];
                        let threshold = run_bias * best_dist * 2.0 * (1.1 - w);
                        let mut alt = best;
                        if let Some(pr) = prev_idx_run
                            && Some(pr) != transparent_index
                        {
                            let d = current.distance_sq(entries[pr as usize]);
                            if d < best_dist + threshold && d < best_dist {
                                alt = pr;
                            }
                        }
                        alt
                    } else {
                        best
                    };

                    ref_lab[i] = orig;
                    locked_mask[i] = 0;
                    let cl = entries[c as usize];
                    (
                        c,
                        (current.l - cl.l) * dither_strength,
                        (current.a - cl.a) * dither_strength,
                        (current.b - cl.b) * dither_strength,
                    )
                }
            };

            indices[i] = chosen;
            prev_idx_run = Some(chosen);

            if use_damping {
                let err_mag = err_l * err_l + err_a * err_a + err_b * err_b;
                if err_mag > max_err_sq {
                    err_l *= 0.75;
                    err_a *= 0.75;
                    err_b *= 0.75;
                }
            }

            let (w_r, w_bl, w_b, w_br) = if IGN_JITTER {
                if p.a == 0 {
                    ign.advance(forward);
                    (0.0, 0.0, 0.0, 0.0)
                } else {
                    blue_noise::fs_ign_weights(ign.next(forward))
                }
            } else {
                (7.0 / 16.0, 3.0 / 16.0, 5.0 / 16.0, 1.0 / 16.0)
            };
            let w_right = if use_sierra { 0.5 } else { w_r };
            carry_l = err_l * w_right;
            carry_a = err_a * w_right;
            carry_b = err_b * w_right;

            if has_next {
                if use_sierra {
                    let ql = err_l * 0.25;
                    let qa = err_a * 0.25;
                    let qb = err_b * 0.25;
                    if forward {
                        if x > 0 {
                            next_err[x - 1] = [nr_prev_l + ql, nr_prev_a + qa, nr_prev_b + qb];
                        }
                    } else if x + 1 < width {
                        next_err[x + 1] = [nr_prev_l + ql, nr_prev_a + qa, nr_prev_b + qb];
                    }
                    nr_prev_l = ql;
                    nr_prev_a = qa;
                    nr_prev_b = qb;
                } else {
                    if forward {
                        if x > 0 {
                            next_err[x - 1] = [
                                nr_prev_l + err_l * w_bl,
                                nr_prev_a + err_a * w_bl,
                                nr_prev_b + err_b * w_bl,
                            ];
                        }
                    } else if x + 1 < width {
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
        }
        if has_next {
            if forward {
                next_err[width - 1] = [nr_prev_l, nr_prev_a, nr_prev_b];
            } else {
                next_err[0] = [nr_prev_l, nr_prev_a, nr_prev_b];
            }
        }
        core::mem::swap(&mut cur_err, &mut next_err);
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[archmage::attune(_*_t)]
fn temporal_dither_rgba_alpha_tier(
    token: Token,
    pixels: &[crate::packed::Rgba8],
    labs: &[OKLab],
    weights: &[f32],
    palette: &Palette,
    pal_alpha: &PaletteSimdAlpha,
    width: usize,
    height: usize,
    mode: DitherMode,
    dither_strength: f32,
    prev_indices: Option<&[u8]>,
    tol: f32,
    tol_sq: f32,
    ref_lab: &mut [OKLab],
    ref_alpha: &mut [f32],
    locked_mask: &mut [u8],
    indices: &mut [u8],
    stop: &dyn enough::Stop,
) -> Result<()> {
    let transparent_idx = palette.transparent_index().unwrap_or(0);
    let poll_stride = (POLL_PIXELS / width.max(1)).max(1);

    if mode == DitherMode::None {
        for y in 0..height {
            if y % poll_stride == 0 {
                check_stop(stop)?;
            }
            let row = y * width;
            for x in 0..width {
                let i = row + x;
                let p = pixels[i];
                if p.a == 0 {
                    indices[i] = transparent_idx;
                    ref_lab[i] = transparent_sentinel();
                    ref_alpha[i] = 0.0;
                    locked_mask[i] = 1;
                    continue;
                }
                let orig = labs[i];
                let orig_a = p.a as f32 / 255.0;
                if let Some(prev) = prev_indices
                    && orig.distance_sq(ref_lab[i]) <= tol_sq
                    && (orig_a - ref_alpha[i]).abs() <= tol
                {
                    indices[i] = prev[i];
                    locked_mask[i] = 1;
                    continue;
                }
                let chosen =
                    simd::nearest_alpha_for_pixel_simd(token, pal_alpha, orig, orig_a, p.a == 255);
                indices[i] = chosen;
                ref_lab[i] = orig;
                ref_alpha[i] = orig_a;
                locked_mask[i] = 0;
            }
        }
        return Ok(());
    }

    if matches!(mode, DitherMode::BlueNoise | DitherMode::OrderedIgn) {
        if mode == DitherMode::OrderedIgn {
            return temporal_ordered_rgba_alpha::<_, true>(
                token,
                pixels,
                labs,
                pal_alpha,
                transparent_idx,
                width,
                height,
                dither_strength,
                prev_indices,
                tol,
                tol_sq,
                ref_lab,
                ref_alpha,
                locked_mask,
                indices,
                poll_stride,
                stop,
            );
        }
        return temporal_ordered_rgba_alpha::<_, false>(
            token,
            pixels,
            labs,
            pal_alpha,
            transparent_idx,
            width,
            height,
            dither_strength,
            prev_indices,
            tol,
            tol_sq,
            ref_lab,
            ref_alpha,
            locked_mask,
            indices,
            poll_stride,
            stop,
        );
    }

    if mode == DitherMode::FloydSteinbergIgn {
        temporal_diffuse_rgba_alpha::<_, true>(
            token,
            pixels,
            labs,
            weights,
            palette,
            pal_alpha,
            transparent_idx,
            width,
            height,
            mode,
            dither_strength,
            prev_indices,
            tol,
            tol_sq,
            ref_lab,
            ref_alpha,
            locked_mask,
            indices,
            poll_stride,
            stop,
        )
    } else {
        temporal_diffuse_rgba_alpha::<_, false>(
            token,
            pixels,
            labs,
            weights,
            palette,
            pal_alpha,
            transparent_idx,
            width,
            height,
            mode,
            dither_strength,
            prev_indices,
            tol,
            tol_sq,
            ref_lab,
            ref_alpha,
            locked_mask,
            indices,
            poll_stride,
            stop,
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn temporal_ordered_rgba_alpha<T: magetypes::simd::backends::F32x8Convert, const USE_IGN: bool>(
    token: T,
    pixels: &[crate::packed::Rgba8],
    labs: &[OKLab],
    pal_alpha: &PaletteSimdAlpha,
    transparent_idx: u8,
    width: usize,
    height: usize,
    dither_strength: f32,
    prev_indices: Option<&[u8]>,
    tol: f32,
    tol_sq: f32,
    ref_lab: &mut [OKLab],
    ref_alpha: &mut [f32],
    locked_mask: &mut [u8],
    indices: &mut [u8],
    poll_stride: usize,
    stop: &dyn enough::Stop,
) -> Result<()> {
    let noise_l = dither_strength * 0.15;
    let noise_ab = dither_strength * 0.06;
    let noise_al = dither_strength * 0.10;
    for y in 0..height {
        if y % poll_stride == 0 {
            check_stop(stop)?;
        }
        let row = y * width;
        let mut ign = blue_noise::IgnRow::new(y, width, true);
        for x in 0..width {
            let i = row + x;
            let p = pixels[i];
            if p.a == 0 {
                if USE_IGN {
                    ign.advance(true);
                }
                indices[i] = transparent_idx;
                ref_lab[i] = transparent_sentinel();
                ref_alpha[i] = 0.0;
                locked_mask[i] = 1;
                continue;
            }
            let orig = labs[i];
            let orig_a = p.a as f32 / 255.0;
            if let Some(prev) = prev_indices
                && orig.distance_sq(ref_lab[i]) <= tol_sq
                && (orig_a - ref_alpha[i]).abs() <= tol
            {
                if USE_IGN {
                    ign.advance(true);
                }
                indices[i] = prev[i];
                locked_mask[i] = 1;
                continue;
            }
            let t = if USE_IGN {
                ign.next(true)
            } else {
                blue_noise::threshold(x, y)
            };
            let noisy = OKLab::new(
                (orig.l + t * noise_l).clamp(-0.05, 1.05),
                (orig.a + t * noise_ab).clamp(-0.55, 0.55),
                (orig.b + t * noise_ab).clamp(-0.55, 0.55),
            );
            let require_opaque = p.a == 255;
            let noisy_a = if require_opaque {
                1.0
            } else {
                (orig_a + t * noise_al).clamp(0.0, 1.0)
            };
            let chosen = simd::nearest_alpha_for_pixel_simd(
                token,
                pal_alpha,
                noisy,
                noisy_a,
                require_opaque,
            );
            indices[i] = chosen;
            ref_lab[i] = orig;
            ref_alpha[i] = orig_a;
            locked_mask[i] = 0;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn temporal_diffuse_rgba_alpha<
    T: magetypes::simd::backends::F32x8Convert,
    const IGN_JITTER: bool,
>(
    token: T,
    pixels: &[crate::packed::Rgba8],
    labs: &[OKLab],
    weights: &[f32],
    palette: &Palette,
    pal_alpha: &PaletteSimdAlpha,
    transparent_idx: u8,
    width: usize,
    height: usize,
    mode: DitherMode,
    dither_strength: f32,
    prev_indices: Option<&[u8]>,
    tol: f32,
    tol_sq: f32,
    ref_lab: &mut [OKLab],
    ref_alpha: &mut [f32],
    locked_mask: &mut [u8],
    indices: &mut [u8],
    poll_stride: usize,
    stop: &dyn enough::Stop,
) -> Result<()> {
    let entries = palette.entries_oklab();
    let entries_rgba = palette.entries_rgba();
    let adaptive = matches!(
        mode,
        DitherMode::Adaptive | DitherMode::SierraLite | DitherMode::Linear | DitherMode::Ordered
    );
    let is_fs_quality = matches!(
        mode,
        DitherMode::FloydSteinberg | DitherMode::FloydSteinbergIgn
    );
    let use_sierra = mode == DitherMode::SierraLite;
    let linear = mode == DitherMode::Linear;
    let use_damping =
        matches!(mode, DitherMode::Adaptive | DitherMode::SierraLite) && dither_strength > 0.3;
    let max_err_sq = 0.005 * dither_strength;

    let mut cur_err = vec![[0.0f32; 4]; width];
    let mut next_err = vec![[0.0f32; 4]; width];

    for y in 0..height {
        if y % poll_stride == 0 {
            check_stop(stop)?;
        }
        let row_start = y * width;
        let has_next = y + 1 < height;
        let forward = linear || y % 2 == 0;

        let mut carry = [0.0f32; 4];
        let mut nr_prev = [0.0f32; 4];
        let mut nr_curr = [0.0f32; 4];
        let mut ign = blue_noise::IgnRow::new(y, width, forward);

        for step in 0..width {
            let x = if forward { step } else { width - 1 - step };
            let i = row_start + x;
            let p = pixels[i];

            let (chosen, mut err) = if p.a == 0 {
                ref_lab[i] = transparent_sentinel();
                ref_alpha[i] = 0.0;
                locked_mask[i] = 1;
                (transparent_idx, [0.0; 4])
            } else {
                let orig = labs[i];
                let orig_a = p.a as f32 / 255.0;
                let locked = prev_indices.is_some()
                    && orig.distance_sq(ref_lab[i]) <= tol_sq
                    && (orig_a - ref_alpha[i]).abs() <= tol;
                if locked {
                    let c = prev_indices.unwrap()[i];
                    let cl = entries[c as usize];
                    let cal = entries_rgba[c as usize][3] as f32 / 255.0;
                    locked_mask[i] = 1;
                    (
                        c,
                        [
                            (orig.l - cl.l) * dither_strength,
                            (orig.a - cl.a) * dither_strength,
                            (orig.b - cl.b) * dither_strength,
                            (orig_a - cal) * dither_strength,
                        ],
                    )
                } else {
                    let ce = cur_err[x];
                    let w_in = if adaptive { weights[i] } else { 1.0 };
                    let require_opaque = p.a == 255;
                    let in_l = (ce[0] + carry[0]) * w_in;
                    let in_a = (ce[1] + carry[1]) * w_in;
                    let in_b = (ce[2] + carry[2]) * w_in;
                    let in_al = (ce[3] + carry[3]) * w_in;
                    let (current, cur_al) = if is_fs_quality {
                        clamp_fs_in_err_4ch(orig, orig_a, in_l, in_a, in_b, in_al, require_opaque)
                    } else {
                        (
                            OKLab::new(
                                (orig.l + in_l).clamp(-0.05, 1.05),
                                (orig.a + in_a).clamp(-0.55, 0.55),
                                (orig.b + in_b).clamp(-0.55, 0.55),
                            ),
                            if require_opaque {
                                1.0
                            } else {
                                (orig_a + in_al).clamp(0.0, 1.0)
                            },
                        )
                    };

                    let c = simd::nearest_alpha_for_pixel_simd(
                        token,
                        pal_alpha,
                        current,
                        cur_al,
                        require_opaque,
                    );
                    ref_lab[i] = orig;
                    ref_alpha[i] = orig_a;
                    locked_mask[i] = 0;

                    let cl = entries[c as usize];
                    let cal = entries_rgba[c as usize][3] as f32 / 255.0;
                    (
                        c,
                        [
                            (current.l - cl.l) * dither_strength,
                            (current.a - cl.a) * dither_strength,
                            (current.b - cl.b) * dither_strength,
                            (cur_al - cal) * dither_strength,
                        ],
                    )
                }
            };

            indices[i] = chosen;

            if use_damping {
                let err_mag = err[0] * err[0] + err[1] * err[1] + err[2] * err[2] + err[3] * err[3];
                if err_mag > max_err_sq {
                    for e in &mut err {
                        *e *= 0.75;
                    }
                }
            }

            let (w_r, w_bl, w_b, w_br) = if IGN_JITTER {
                if p.a == 0 {
                    ign.advance(forward);
                    (0.0, 0.0, 0.0, 0.0)
                } else {
                    blue_noise::fs_ign_weights(ign.next(forward))
                }
            } else {
                (7.0 / 16.0, 3.0 / 16.0, 5.0 / 16.0, 1.0 / 16.0)
            };
            let w_right = if use_sierra { 0.5 } else { w_r };
            carry = [
                err[0] * w_right,
                err[1] * w_right,
                err[2] * w_right,
                err[3] * w_right,
            ];

            if has_next {
                if use_sierra {
                    let q = [err[0] * 0.25, err[1] * 0.25, err[2] * 0.25, err[3] * 0.25];
                    if forward {
                        if x > 0 {
                            next_err[x - 1] = [
                                nr_prev[0] + q[0],
                                nr_prev[1] + q[1],
                                nr_prev[2] + q[2],
                                nr_prev[3] + q[3],
                            ];
                        }
                    } else if x + 1 < width {
                        next_err[x + 1] = [
                            nr_prev[0] + q[0],
                            nr_prev[1] + q[1],
                            nr_prev[2] + q[2],
                            nr_prev[3] + q[3],
                        ];
                    }
                    nr_prev = q;
                } else {
                    if forward {
                        if x > 0 {
                            next_err[x - 1] = [
                                nr_prev[0] + err[0] * w_bl,
                                nr_prev[1] + err[1] * w_bl,
                                nr_prev[2] + err[2] * w_bl,
                                nr_prev[3] + err[3] * w_bl,
                            ];
                        }
                    } else if x + 1 < width {
                        next_err[x + 1] = [
                            nr_prev[0] + err[0] * w_bl,
                            nr_prev[1] + err[1] * w_bl,
                            nr_prev[2] + err[2] * w_bl,
                            nr_prev[3] + err[3] * w_bl,
                        ];
                    }
                    nr_prev = [
                        nr_curr[0] + err[0] * w_b,
                        nr_curr[1] + err[1] * w_b,
                        nr_curr[2] + err[2] * w_b,
                        nr_curr[3] + err[3] * w_b,
                    ];
                    nr_curr = [err[0] * w_br, err[1] * w_br, err[2] * w_br, err[3] * w_br];
                }
            }
        }
        if has_next {
            if forward {
                next_err[width - 1] = nr_prev;
            } else {
                next_err[0] = nr_prev;
            }
        }
        core::mem::swap(&mut cur_err, &mut next_err);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{OutputFormat, build_palette, build_palette_rgba};
    use imgref::ImgRef;

    #[test]
    fn static_dithered_gradient_locks_completely_across_motion() {
        let (w, h) = (64, 64);
        let make_frame = |box_y: usize| -> Vec<crate::packed::Rgb8> {
            let mut px = Vec::with_capacity(w * h);
            for y in 0..h {
                for x in 0..w {
                    if x < 12 && y >= box_y && y < box_y + 12 {
                        px.push(crate::packed::Rgb8::new(250, 220, 40));
                    } else {
                        // Smooth gradient that requires dithering with 16 colors
                        px.push(crate::packed::Rgb8::new(
                            (40 + x * 2) as u8,
                            (60 + y * 2) as u8,
                            140,
                        ));
                    }
                }
            }
            px
        };

        let f0 = make_frame(4);
        let f1 = make_frame(28);
        let cfg = QuantizeConfig::new(OutputFormat::Gif)
            .with_quality(Quality::Best)
            .with_max_colors(16);
        let refs = [ImgRef::new(&f0, w, h), ImgRef::new(&f1, w, h)];
        let shared = build_palette(&refs, &cfg).unwrap();

        let mut remapper = shared.temporal_remapper(&cfg).with_tolerance(0.0);
        let i0 = remapper.remap(&f0, w, h).unwrap();
        let i1 = remapper.remap(&f1, w, h).unwrap();

        // Every pixel on the right half (x >= 16) is identical between f0 and f1
        // and MUST remain 100% locked even with Viterbi active!
        let mut flipped = 0usize;
        for y in 0..h {
            for x in 16..w {
                if i0[y * w + x] != i1[y * w + x] {
                    flipped += 1;
                }
            }
        }
        assert_eq!(
            flipped, 0,
            "static dithered region should have zero shimmer"
        );
    }

    #[test]
    fn slow_fade_unlocks_without_ghosting() {
        let (w, h) = (32, 32);
        let dark = vec![crate::packed::Rgb8::new(30, 30, 30); w * h];
        let bright = vec![crate::packed::Rgb8::new(220, 220, 220); w * h];
        let cfg = QuantizeConfig::new(OutputFormat::Png)
            .with_quality(Quality::Fast)
            .with_max_colors(16);
        let shared = build_palette(
            &[ImgRef::new(&dark, w, h), ImgRef::new(&bright, w, h)],
            &cfg,
        )
        .unwrap();
        let mut remapper = shared.temporal_remapper(&cfg).with_tolerance(0.005);

        let mut last = Vec::new();
        // Ramp by +2 sRGB per frame for 80 frames (30 -> 188)
        for step in 0..80u8 {
            let v = 30 + step * 2;
            let frame = vec![crate::packed::Rgb8::new(v, v, v); w * h];
            last = remapper.remap(&frame, w, h).unwrap();
        }
        let pal = remapper.palette();
        let mean_r: f32 =
            last.iter().map(|&i| pal[i as usize][0] as f32).sum::<f32>() / (w * h) as f32;
        assert!(
            mean_r > 160.0,
            "slow fade must unlock and track target brightness (188), got mean_r={mean_r}"
        );
    }

    #[test]
    fn rgba_transparency_transitions_and_full_alpha() {
        let (w, h) = (32, 32);
        let mut f0 = vec![crate::packed::Rgba8::new(40, 120, 200, 255); w * h];
        let mut f1 = vec![crate::packed::Rgba8::new(40, 120, 200, 255); w * h];
        // Left quarter transparent in f0, semi-transparent in f1; middle semi in f0, transparent in f1
        for y in 0..h {
            for x in 0..8 {
                f0[y * w + x] = crate::packed::Rgba8::new(0, 0, 0, 0);
                f1[y * w + x] = crate::packed::Rgba8::new(220, 80, 40, 128);
            }
            for x in 8..16 {
                f0[y * w + x] = crate::packed::Rgba8::new(220, 80, 40, 128);
                f1[y * w + x] = crate::packed::Rgba8::new(0, 0, 0, 0);
            }
        }
        let cfg = QuantizeConfig::new(OutputFormat::Png)
            .with_quality(Quality::Balanced)
            .with_max_colors(32);
        let shared =
            build_palette_rgba(&[ImgRef::new(&f0, w, h), ImgRef::new(&f1, w, h)], &cfg).unwrap();
        let tidx = shared.transparent_index().expect("transparent slot");

        let mut remapper = shared.temporal_remapper(&cfg);
        let i0 = remapper.remap_rgba(&f0, w, h).unwrap();
        let i1 = remapper.remap_rgba(&f1, w, h).unwrap();

        assert_eq!(i0[0], tidx);
        assert_ne!(i1[0], tidx, "transparent -> semi-transparent must unlock");
        assert_ne!(i0[10], tidx);
        assert_eq!(
            i1[10], tidx,
            "semi-transparent -> transparent must become transparent"
        );
        // Static opaque right half stays locked
        assert_eq!(i0[20], i1[20]);
    }

    #[test]
    fn reference_staging_can_stop_mid_batch_sequence_and_retry() {
        use core::sync::atomic::{AtomicUsize, Ordering};
        struct Timeout(AtomicUsize);
        impl enough::Stop for Timeout {
            fn check(&self) -> core::result::Result<(), enough::StopReason> {
                if self.0.fetch_add(1, Ordering::Relaxed) == 1 {
                    return Err(enough::StopReason::TimedOut);
                }
                Ok(())
            }
        }

        let previous = vec![7u8; POLL_PIXELS + 1];
        let mut staging = Vec::new();
        for source in [None, Some(previous.as_slice())] {
            let stop = Timeout(AtomicUsize::new(0));
            let err = stage_reference(&mut staging, source, previous.len(), 0, &stop).unwrap_err();
            assert!(matches!(
                err.error(),
                QuantizeError::Cancelled(enough::StopReason::TimedOut)
            ));
            assert_eq!(staging.len(), POLL_PIXELS);
            assert_eq!(stop.0.load(Ordering::Relaxed), 2);
            stage_reference(&mut staging, Some(&previous), previous.len(), 0, &stop).unwrap();
            assert_eq!(staging, previous);
        }
    }

    #[test]
    fn cancelled_frame_preserves_committed_state() {
        struct AlwaysStop;
        impl enough::Stop for AlwaysStop {
            fn check(&self) -> core::result::Result<(), enough::StopReason> {
                Err(enough::StopReason::Cancelled)
            }
        }
        let (w, h) = (32, 32);
        let f0 = vec![crate::packed::Rgb8::new(100, 150, 200); w * h];
        let f1 = vec![crate::packed::Rgb8::new(220, 60, 40); w * h];
        let cfg = QuantizeConfig::new(OutputFormat::Png).with_max_colors(16);
        let shared =
            build_palette(&[ImgRef::new(&f0, w, h), ImgRef::new(&f1, w, h)], &cfg).unwrap();
        let mut remapper = shared.temporal_remapper(&cfg);

        let i0 = remapper.remap(&f0, w, h).unwrap();
        let err = remapper
            .remap_with_stop(&f1, w, h, &AlwaysStop)
            .unwrap_err();
        assert!(matches!(err.error(), QuantizeError::Cancelled(_)));
        // Re-remapping f0 after cancelled f1 must still lock cleanly to i0
        let i0_again = remapper.remap(&f0, w, h).unwrap();
        assert_eq!(i0, i0_again);
    }

    #[test]
    fn rejects_nonfinite_tolerance() {
        let f0 = vec![crate::packed::Rgb8::new(10, 20, 30); 16];
        let cfg = QuantizeConfig::new(OutputFormat::Png).with_max_colors(8);
        let shared = build_palette(&[ImgRef::new(&f0, 4, 4)], &cfg).unwrap();
        let mut remapper = shared.temporal_remapper(&cfg).with_tolerance(f32::NAN);
        let err = remapper.remap(&f0, 4, 4).unwrap_err();
        assert!(matches!(
            err.error(),
            QuantizeError::InvalidQualityScore {
                setting: "temporal_tolerance",
                ..
            }
        ));
    }
}
