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

use crate::dither::DitherMode;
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
            kernels::temporal_dither_rgb_tier(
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
                kernels::temporal_dither_rgba_alpha_tier(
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
                kernels::temporal_dither_rgba_binary_tier(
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

mod kernels;
#[cfg(test)]
mod tests;
