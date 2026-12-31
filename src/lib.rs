//! AQ-informed color quantization for indexed image formats.
//!
//! zenquant reduces truecolor images to 256-color palettes using perceptual
//! masking (butteraugli-inspired AQ weights), OKLab color space, and optional
//! Viterbi DP for run-length–friendly index ordering.
//!
//! The default `imgref-interop` feature includes `rgb-interop`. Disable default
//! features to use the native view API without either adapter. Enable `std`
//! independently for standard-library support.
//!
//! # Quick start
//!
//! ```
//! use zenquant::{OutputFormat, QuantizeConfig, zenpixels::{PixelView, PixelFormat}};
//!
//! fn main() -> zenquant::Result<()> {
//!     let pixels = [[255u8,0,0],[0,0,255]];
//!     let view = PixelView::from_bytes(pixels.as_flattened(), 2, 1, PixelFormat::RGB8_SRGB).unwrap();
//!     let config = QuantizeConfig::new(OutputFormat::Png);
//!     let indexed = zenquant::quantize_view(view, &config, None)?;
//!
//!     assert_eq!(indexed.palette().len(), 2);
//!     assert_eq!(indexed.indices().len(), pixels.len());
//!     Ok(())
//! }
//! ```
//!
//! # Features
//!
//! - **Perceptual masking**: concentrates palette entries where human vision
//!   is most sensitive (smooth gradients, skin tones) rather than wasting
//!   entries on noisy textures.
//! - **OKLab color space**: all clustering happens in a perceptually uniform
//!   space, so "nearest color" actually looks nearest.
//! - **Format-aware tuning**: palette sorting and dither strength are
//!   optimized per output format (GIF, PNG, WebP lossless).
//! - **Shared palettes**: [`build_palette_views`] builds
//!   a single palette from multiple frames, then [`QuantizeResult::remap_view`]
//!   maps each frame against it.
//! - **`no_std` + `alloc`**: always `no_std`; works in WASM and embedded contexts.
//!
//! Fallible operations return [`Result`] with a [`whereat::At<QuantizeError>`].
//! Match on `error.error()` for the typed cause and format `error.full_trace()`
//! to include source locations and context in logs.

#![forbid(unsafe_code)]
#![no_std]

extern crate alloc;
use alloc::vec;
use whereat::{ResultAtExt, at};

use crate::error::check_stop;

whereat::define_at_crate_info!();

// When _dev is enabled, expose internal modules as pub for profiling examples.
// Otherwise keep them pub(crate).
macro_rules! dev_modules {
    ($($mod:ident),* $(,)?) => {
        $(
            #[cfg(feature = "_dev")]
            pub mod $mod;
            #[cfg(not(feature = "_dev"))]
            pub(crate) mod $mod;
        )*
    };
}
pub(crate) mod blue_noise;
pub(crate) mod color_space;
dev_modules!(
    dither, histogram, masking, median_cut, metric, oklab, palette, remap
);
pub mod error;
#[cfg(feature = "joint")]
pub(crate) mod joint;
#[cfg(feature = "joint")]
mod joint_predict;
mod packed;
mod scene;
mod view;
pub use how_far;
pub use scene::detect_scene_cuts_views;
pub use view::{
    build_palette_rgba_views, build_palette_views, quantize_rgba_view, quantize_view,
    quantize_view_with_dispatch,
};
pub use zenpixels;
mod batch;
mod config;
#[cfg(test)]
mod lib_tests;
pub(crate) mod simd;
mod temporal;
// #[cfg(feature = "zennode")]
// pub mod zennode_defs;

pub use error::{QuantizeError, Result};
#[cfg(feature = "imgref-interop")]
pub use imgref::{Img, ImgRef, ImgVec};
#[cfg(feature = "rgb-interop")]
pub use rgb::{RGB, RGBA};
pub use scene::SceneDetector;
#[cfg(feature = "imgref-interop")]
pub use scene::{
    detect_scene_cuts, detect_scene_cuts_rgba, detect_scene_cuts_rgba_with_stop,
    detect_scene_cuts_with_stop,
};
pub use temporal::TemporalRemapper;

// Re-export internal helpers used by tests and benchmarking examples.
// Not part of the public API — may change without notice.
#[doc(hidden)]
pub mod _internals {
    pub use crate::dither::DitherMode;
    #[cfg(feature = "rgb-interop")]
    pub use crate::masking::compute_masking_weights;
    pub use crate::metric::MpeResult;
    #[cfg(feature = "rgb-interop")]
    pub use crate::metric::{compute_mpe, compute_mpe_rgba};
    pub use crate::oklab::srgb_to_oklab;
    pub use crate::palette::index_delta_score;
    pub use crate::remap::{RunPriority, average_run_length};
}

// When _dev is enabled, re-export internal modules via _dev for backwards compat
// with profiling examples that use `zenquant::_dev::module`.
#[cfg(feature = "_dev")]
#[doc(hidden)]
pub mod _dev {
    pub use crate::{dither, histogram, masking, median_cut, metric, oklab, palette, remap};

    /// Kernel-level access for `benches/kernel_tiers.rs`.
    ///
    /// NOT public API. The two SIMD kernels are `pub(crate)`; these are thin
    /// forwarders so the bench can measure them individually without widening
    /// their visibility. The end-to-end `tier_isolation.rs` bench cannot show
    /// a single kernel losing to its own scalar fallback -- the faster kernel
    /// averages it away.
    pub mod kernels {
        use crate::oklab::OKLab;
        use crate::simd::PaletteSimd;

        /// Wraps the `pub(crate)` SIMD palette layout.
        pub struct Pal(PaletteSimd);

        impl Pal {
            #[must_use]
            pub fn from_oklab(entries: &[OKLab]) -> Self {
                Self(PaletteSimd::from_oklab_slice(entries, 0))
            }

            /// The per-call `nearest` dispatch shape production used to run
            /// (now `nearest_batch`): kept so the bench can measure the
            /// single-color kernel itself.
            pub fn map(&self, colors: &[OKLab], out: &mut [u8]) {
                for (c, o) in colors.iter().zip(out.iter_mut()) {
                    *o = self.0.nearest(*c);
                }
            }
        }

        pub fn batch_srgb_to_oklab(pixels: &[rgb::RGB<u8>], out: &mut [[f32; 3]]) {
            crate::simd::batch_srgb_to_oklab(pixels, out);
        }
    }
}

use alloc::vec::Vec;

/// Pixel-iteration stride between `stop.check()` calls inside lib.rs's own
/// O(pixels) scans — same cadence as `CANCEL_STRIDE` in `joint.rs`.
const CANCEL_STRIDE: usize = 8192;

pub(crate) use batch::{
    append_frame, append_samples, build_palette_core, build_palette_rgba_core, remap_rgb_impl,
    remap_rgba_impl,
};
pub(crate) use config::{
    AlphaMode, QuantizeTuning, check_pixel_cap, check_quality_floor, gentle_aq_weights,
    macqueen_samples, resolve_config, validate_quality_settings,
};
pub use config::{Dither, OptimizeFor, OutputFormat, Quality, QuantizeConfig};

mod dispatch;
pub use dispatch::{DispatchError, EffectiveDispatch};

/// Result of palette quantization.
///
/// Contains an optimized palette and per-pixel indices into that palette.
/// Use [`palette()`](Self::palette) for RGB or [`palette_rgba()`](Self::palette_rgba) for RGBA,
/// and [`indices()`](Self::indices) for the index map.
#[derive(Debug)]
pub struct QuantizeResult {
    palette: palette::Palette,
    indices: Vec<u8>,
    mpe_result: Option<metric::MpeResult>,
}

impl QuantizeResult {
    /// sRGB palette entries, sorted for the target output format.
    #[must_use]
    pub fn palette(&self) -> &[[u8; 3]] {
        self.palette.entries()
    }

    /// Palette index for each pixel, in row-major order: `pixel = y * width + x`.
    #[must_use]
    pub fn indices(&self) -> &[u8] {
        &self.indices
    }

    /// Get the transparent palette index, if any.
    #[must_use]
    pub fn transparent_index(&self) -> Option<u8> {
        self.palette.transparent_index()
    }

    /// Canonical RGB color space (`AlphaMode::None`) of the encoded palette bytes.
    #[must_use]
    pub fn color_space(&self) -> zenpixels::ColorSpace {
        self.palette.transform().color_space()
    }

    /// Number of colors in the palette.
    #[must_use]
    pub fn palette_len(&self) -> usize {
        self.palette.len()
    }

    /// Get RGBA palette entries. Each entry has alpha: 255 for opaque,
    #[must_use]
    /// 0 for the transparent index, or the quantized alpha value.
    pub fn palette_rgba(&self) -> &[[u8; 4]] {
        self.palette.entries_rgba()
    }

    /// Get the alpha table suitable for a PNG tRNS chunk.
    #[must_use]
    ///
    /// Returns alpha values for each palette index, truncated at the last
    /// non-255 value. Returns `None` if all entries are fully opaque (no tRNS needed).
    pub fn alpha_table(&self) -> Option<Vec<u8>> {
        let rgba = self.palette.entries_rgba();
        let alphas: Vec<u8> = rgba.iter().map(|e| e[3]).collect();

        // Find last non-255 alpha
        let last_non_opaque = alphas.iter().rposition(|&a| a != 255);
        last_non_opaque.map(|pos| alphas[..=pos].to_vec())
    }

    /// Per-block and global MPE quality metric, if computed.
    #[must_use]
    ///
    /// Returns `Some` when [`QuantizeConfig::with_compute_quality_metric`] was used.
    pub fn mpe_result(&self) -> Option<&metric::MpeResult> {
        self.mpe_result.as_ref()
    }

    /// Global MPE quality score (lower is better), if computed.
    #[must_use]
    ///
    /// Convenience accessor — equivalent to `self.mpe_result().map(|r| r.score)`.
    pub fn mpe_score(&self) -> Option<f32> {
        self.mpe_result.as_ref().map(|r| r.score)
    }

    /// Estimated SSIMULACRA2 score (100 = identical), if metric was computed.
    #[must_use]
    pub fn ssimulacra2_estimate(&self) -> Option<f32> {
        self.mpe_result.as_ref().map(|r| r.ssimulacra2_estimate)
    }

    /// Estimated butteraugli distance, if metric was computed.
    #[must_use]
    pub fn butteraugli_estimate(&self) -> Option<f32> {
        self.mpe_result.as_ref().map(|r| r.butteraugli_estimate)
    }

    /// Remap an RGB image against this result's palette.
    ///
    /// Skips palette construction — uses the existing palette and applies
    /// dithering + run optimization from `config`. The palette order is
    /// preserved (no frequency reorder), making this suitable for animation
    /// frames that share a palette. A transparent-only palette returns
    /// [`QuantizeError::NoVisibleColors`] for RGB input.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use zenquant::{QuantizeConfig, OutputFormat};
    ///
    /// # let combined: Vec<rgb::RGB<u8>> = vec![];
    /// # let frame: Vec<rgb::RGB<u8>> = vec![];
    /// # let (w, h) = (64, 64);
    /// // Build a shared palette from a representative sample
    /// let config = QuantizeConfig::new(OutputFormat::Png);
    /// let shared = zenquant::quantize(&combined, w * 2, h, &config).unwrap();
    ///
    /// // Remap each frame against the shared palette
    /// let frame_result = shared.remap(&frame, w, h, &config).unwrap();
    /// ```
    #[cfg(feature = "rgb-interop")]
    pub fn remap(
        &self,
        pixels: &[rgb::RGB<u8>],
        width: usize,
        height: usize,
        config: &QuantizeConfig,
    ) -> Result<QuantizeResult> {
        self.remap_with_stop(pixels, width, height, config, &enough::Unstoppable)
    }

    /// Same as [`remap`](Self::remap) but takes a [`stop`](enough::Stop) token,
    /// polled during dithering and scanline refinement.
    /// Returns a traced [`QuantizeError::Cancelled`] if a poll signals a stop.
    #[cfg(feature = "rgb-interop")]
    pub fn remap_with_stop(
        &self,
        pixels: &[rgb::RGB<u8>],
        width: usize,
        height: usize,
        config: &QuantizeConfig,
        stop: &dyn enough::Stop,
    ) -> Result<QuantizeResult> {
        if !self.palette.transform().is_srgb() {
            check_stop(stop)?;
            return Err(at!(QuantizeError::UnsupportedPixelFormat));
        }
        remap_rgb_impl(&self.palette, pixels, width, height, config, None, stop).at()
    }

    /// Remap an RGBA image against this result's palette.
    ///
    /// Skips palette construction — uses the existing palette and applies
    /// dithering + run optimization from `config`. The palette order is
    /// preserved (no frequency reorder), making this suitable for GIF
    /// animation frames that share a global color table.
    /// A transparent-only palette returns [`QuantizeError::NoVisibleColors`]
    /// when any input pixel has nonzero alpha. If the frame contains fully
    /// transparent pixels, the palette must include a transparent entry.
    /// Otherwise this returns [`QuantizeError::NoTransparentColor`].
    ///
    /// # Example
    ///
    /// ```no_run
    /// use zenquant::{QuantizeConfig, OutputFormat};
    ///
    /// # let combined: Vec<rgb::RGBA<u8>> = vec![];
    /// # let frames: Vec<Vec<rgb::RGBA<u8>>> = vec![];
    /// # let (w, h) = (64usize, 64usize);
    /// // Build a shared palette from sampled frames
    /// let config = QuantizeConfig::new(OutputFormat::Gif);
    /// let shared = zenquant::quantize_rgba(&combined, w * 4, h, &config).unwrap();
    ///
    /// // Remap each frame
    /// for frame in &frames {
    ///     let result = shared.remap_rgba(frame, w, h, &config).unwrap();
    ///     // result.palette() is identical across all frames
    /// }
    /// ```
    #[cfg(feature = "rgb-interop")]
    pub fn remap_rgba(
        &self,
        pixels: &[rgb::RGBA<u8>],
        width: usize,
        height: usize,
        config: &QuantizeConfig,
    ) -> Result<QuantizeResult> {
        self.remap_rgba_with_stop(pixels, width, height, config, &enough::Unstoppable)
    }

    /// Same as [`remap_rgba`](Self::remap_rgba) but takes a
    /// [`stop`](enough::Stop) token. See [`remap_with_stop`](Self::remap_with_stop)
    /// for the cancellation semantics.
    #[cfg(feature = "rgb-interop")]
    pub fn remap_rgba_with_stop(
        &self,
        pixels: &[rgb::RGBA<u8>],
        width: usize,
        height: usize,
        config: &QuantizeConfig,
        stop: &dyn enough::Stop,
    ) -> Result<QuantizeResult> {
        if !self.palette.transform().is_srgb() {
            check_stop(stop)?;
            return Err(at!(QuantizeError::UnsupportedPixelFormat));
        }
        remap_rgba_impl(&self.palette, pixels, width, height, config, None, stop).at()
    }

    /// Create a stateful [`TemporalRemapper`] bound to this palette and config
    /// for temporally stable video and animation remapping.
    ///
    /// Keeps the palette lookup caches and per-pixel reference OKLab values
    /// across frames, locking static and near-static dithered pixels without
    /// slow-fade ghosting and avoiding per-frame palette clones.
    #[must_use]
    pub fn temporal_remapper(&self, config: &QuantizeConfig) -> TemporalRemapper {
        TemporalRemapper::from_palette(&self.palette, config)
    }

    /// Remap with temporal clamping. Pixels whose undithered nearest palette
    /// match matches `prev_indices[i]` retain that index, preventing flicker.
    ///
    /// Both `pixels` and `prev_indices` must be full-frame buffers
    /// (`width × height` elements). Subframe cropping and disposal are the
    /// caller's responsibility — composite subframes onto the full canvas
    /// before calling this. Blue noise dithering relies on frame-absolute
    /// pixel coordinates for position-deterministic patterns; passing a
    /// cropped subregion would shift the noise tile and break temporal
    /// stability.
    #[doc(hidden)]
    #[cfg(feature = "rgb-interop")]
    pub fn remap_with_prev(
        &self,
        pixels: &[rgb::RGB<u8>],
        width: usize,
        height: usize,
        config: &QuantizeConfig,
        prev_indices: &[u8],
    ) -> Result<QuantizeResult> {
        if !self.palette.transform().is_srgb() {
            return Err(at!(QuantizeError::UnsupportedPixelFormat));
        }
        remap_rgb_impl(
            &self.palette,
            pixels,
            width,
            height,
            config,
            Some(prev_indices),
            &enough::Unstoppable,
        )
    }

    /// Remap RGBA with temporal clamping. See [`remap_with_prev`](Self::remap_with_prev)
    /// for full-frame buffer requirements.
    #[doc(hidden)]
    #[cfg(feature = "rgb-interop")]
    pub fn remap_rgba_with_prev(
        &self,
        pixels: &[rgb::RGBA<u8>],
        width: usize,
        height: usize,
        config: &QuantizeConfig,
        prev_indices: &[u8],
    ) -> Result<QuantizeResult> {
        if !self.palette.transform().is_srgb() {
            return Err(at!(QuantizeError::UnsupportedPixelFormat));
        }
        remap_rgba_impl(
            &self.palette,
            pixels,
            width,
            height,
            config,
            Some(prev_indices),
            &enough::Unstoppable,
        )
    }
}

/// Quantize an RGB image to an indexed palette.
///
/// Returns a [`QuantizeResult`] with palette entries and per-pixel indices.
/// Indices are in row-major order: `index = y * width + x`.
///
/// This is the no-cancellation equivalent of [`quantize_with_stop`]; use that
/// variant if you need to cooperatively cancel a long-running quantization.
///
/// # Example
///
/// ```no_run
/// use zenquant::{QuantizeConfig, OutputFormat};
///
/// # let pixels: Vec<rgb::RGB<u8>> = vec![];
/// # let (width, height) = (64, 64);
/// let config = QuantizeConfig::new(OutputFormat::Png);
/// let result = zenquant::quantize(&pixels, width, height, &config).unwrap();
///
/// let palette = result.palette();   // &[[u8; 3]] — sRGB palette
/// let indices = result.indices();   // &[u8] — row-major palette indices
/// ```
#[cfg(feature = "rgb-interop")]
pub fn quantize(
    pixels: &[rgb::RGB<u8>],
    width: usize,
    height: usize,
    config: &QuantizeConfig,
) -> Result<QuantizeResult> {
    quantize_with_stop(pixels, width, height, config, &enough::Unstoppable)
}

/// Quantize an RGB image to an indexed palette, with cooperative cancellation.
///
/// Same as [`quantize`] but takes a [`stop`](enough::Stop) token: when it
/// signals cancellation at a phase boundary, this returns
/// [`QuantizeError::Cancelled`] with the partial work discarded.
#[cfg(feature = "rgb-interop")]
pub fn quantize_with_stop(
    pixels: &[rgb::RGB<u8>],
    width: usize,
    height: usize,
    config: &QuantizeConfig,
    stop: &dyn enough::Stop,
) -> Result<QuantizeResult> {
    quantize_packed(
        pixels,
        width,
        height,
        config,
        &color_space::ColorTransform::srgb(),
        stop,
    )
}

fn quantize_packed(
    pixels: &[crate::packed::Rgb8],
    width: usize,
    height: usize,
    config: &QuantizeConfig,
    transform: &color_space::ColorTransform,
    stop: &dyn enough::Stop,
) -> Result<QuantizeResult> {
    quantize_impl(
        pixels,
        width,
        height,
        config,
        transform,
        stop,
        &mut dispatch::NoopSink,
    )
}

/// Quantize with an opt-in report of resolved settings and executed stages.
///
/// The result is identical to [`quantize_with_stop`]. Reporting adds no state or
/// branches to ordinary quantize calls. Errors retain the observation available
/// at failure in [`DispatchError`]; cancellation behavior is inherited. Palette construction/remapping
/// entry points do not participate in this per-call report.
#[cfg(feature = "rgb-interop")]
pub fn quantize_with_dispatch(
    pixels: &[rgb::RGB<u8>],
    width: usize,
    height: usize,
    config: &QuantizeConfig,
    stop: &dyn enough::Stop,
) -> core::result::Result<(QuantizeResult, EffectiveDispatch), DispatchError> {
    let mut report = dispatch::Capture::default();
    let result = quantize_impl(
        pixels,
        width,
        height,
        config,
        &color_space::ColorTransform::srgb(),
        stop,
        &mut report,
    );
    report.complete(result)
}
fn quantize_impl<S: dispatch::Sink>(
    pixels: &[crate::packed::Rgb8],
    width: usize,
    height: usize,
    config: &QuantizeConfig,
    transform: &color_space::ColorTransform,
    stop: &dyn enough::Stop,
    report: &mut S,
) -> Result<QuantizeResult> {
    validate_inputs(pixels.len(), width, height, config)
        .at()
        .at_str("validate input")?;

    let (effective_config, tuning, needs_metric, quality_first) = resolve_config(config);
    let effective_quality = effective_config.quality;
    let effective_run_priority = effective_config.run_priority;
    report.resolved(&effective_config, &tuning);
    let max_colors = config.max_colors as usize;

    // Fast path: image already has ≤max_colors unique colors
    if let Some(exact_colors) = histogram::detect_exact_palette(pixels, max_colors, stop)
        .at()
        .at_str("detect exact RGB palette")?
    {
        let centroids = simd::batch_oklab_with_transform(&exact_colors, transform);
        let pal = palette::Palette::from_centroids_sorted_in(
            centroids,
            false,
            tuning.sort_strategy,
            transform.clone(),
        );
        let mut indices = dither::exact_remap_rgb(pixels, &pal, stop)
            .at()
            .at_str("map exact RGB palette")?;
        let pal = if tuning.gif_frequency_reorder {
            palette::reorder_by_frequency(&pal, &mut indices)
        } else {
            pal
        };
        let mpe_result = if needs_metric {
            Some(metric::MpeResult::zero(width, height))
        } else {
            None
        };
        report.exact();
        check_quality_floor(config, mpe_result.as_ref())
            .at()
            .at_str("check quantization quality floor")?;
        return Ok(QuantizeResult {
            palette: pal,
            indices,
            mpe_result,
        });
    }

    // Pipeline tiers based on quality:
    //   Fast:     no masking, histogram-only k-means, no Viterbi
    //   Balanced: masking + light pixel k-means (2 iters) + run extension
    //   Best:     masking + full pixel k-means (8 iters) + Viterbi DP
    let use_masking = matches!(effective_quality, Quality::Balanced | Quality::Best);
    let kmeans_iters: usize = match effective_quality {
        Quality::Best => 8,
        Quality::Balanced => 2,
        Quality::Fast => 0,
    };

    report.masking(use_masking, kmeans_iters);

    // Compute OKLab once — shared across masking, histogram, k-means, dither, viterbi, joint
    let labs = simd::batch_oklab_with_transform_and_stop(pixels, transform, stop).at()?;

    // 1. Compute AQ masking weights (skip for fast mode — uniform weights)
    let weights = if use_masking {
        masking::compute_masking_weights_from_labs_with_stop(&labs, width, height, stop)
            .at()
            .at_str("compute masking weights")?
    } else {
        vec![1.0f32; pixels.len()]
    };

    // 2. Build weighted histogram + palette seeding & pixel refinement
    let pal = if quality_first {
        let pal_weights = if use_masking {
            gentle_aq_weights(&weights)
        } else {
            weights.clone()
        };
        let (hist, _hist_bumped) =
            histogram::build_histogram_from_labs_with_stop(&labs, &pal_weights, max_colors, stop)
                .at()
                .at_str("build RGB histogram")?;
        let mut centroids = median_cut::wu_quantize_with_stop(hist, max_colors, true, stop)
            .at()
            .at_str("split and refine palette")?;
        if kmeans_iters > 0 {
            let samples = macqueen_samples(config, effective_quality);
            centroids = median_cut::refine_macqueen_from_labs(
                centroids,
                &labs,
                &pal_weights,
                samples,
                stop,
            )
            .at()
            .at_str("refine RGB palette")?;
        }
        check_stop(stop).at_str("after RGB palette refinement")?;
        let mut pal = palette::Palette::from_centroids_sorted_in(
            centroids,
            false,
            tuning.sort_strategy,
            transform.clone(),
        );
        pal.build_nn_cache();
        pal
    } else {
        let (hist, _hist_bumped) =
            histogram::build_histogram_from_labs_with_stop(&labs, &weights, max_colors, stop)
                .at()
                .at_str("build RGB histogram")?;

        // 3. Farthest-point seeding with histogram-level k-means refinement
        let mut centroids = median_cut::farthest_point_quantize(hist, max_colors, stop)
            .at()
            .at_str("seed and refine palette")?;

        // 3b. Pixel-level k-means refinement (skip for Fast — histogram refinement suffices).
        if kmeans_iters > 0 {
            centroids = median_cut::refine_against_pixels_from_labs_in(
                centroids,
                pixels,
                &labs,
                &weights,
                kmeans_iters,
                config.kmeans_sample_cap,
                transform,
                stop,
            )
            .at()
            .at_str("refine RGB palette")?;
        }

        // Phase boundary: decide cancellation after the k-means refine step.
        check_stop(stop).at_str("after RGB palette refinement")?;

        // 4. Build palette with format-specific sort
        let mut pal = palette::Palette::from_centroids_sorted_in(
            centroids,
            false,
            tuning.sort_strategy,
            transform.clone(),
        );
        // Build sRGB nearest-neighbor cache — always pays for itself
        // (32K cells vs 262K+ pixels, each saving 256 distance checks)
        pal.build_nn_cache();
        pal
    };

    // 5. Dither / remap
    // Keep greedy run-bias during dithering even when Viterbi will run.
    // The greedy bias shapes error diffusion favorably, and Viterbi can
    // further optimize the index sequence post-hoc.
    let dither_params = dither::DitherParams {
        width,
        height,
        weights: &weights,
        palette: &pal,
        mode: effective_config.resolved_dither_mode(),
        run_priority: effective_run_priority,
        dither_strength: tuning.dither_strength,
        prev_indices: None,
        precomputed_labs: Some(&labs),
    };
    report.dither(&dither_params);
    let mut indices = dither::dither_image(pixels, &dither_params, None, stop)
        .at()
        .at_str("dither RGB")?;

    // 5b. Run optimization
    //   Best:     full Viterbi DP (optimal run extension, ~26ms)
    //   Balanced: fast run-extend post-pass (greedy bidirectional, ~1ms)
    //   Fast:     none (dither-level greedy run-bias only)
    let use_viterbi = matches!(effective_quality, Quality::Best);
    let run_lambda = if use_masking {
        config
            .viterbi_lambda
            .unwrap_or(match effective_run_priority {
                remap::RunPriority::Quality => 0.0,
                remap::RunPriority::Balanced => 0.01,
                remap::RunPriority::Compression => 0.02,
            })
            * tuning.viterbi_lambda_scale
    } else {
        config.viterbi_lambda.unwrap_or(0.0)
    };
    if run_lambda > 0.0 {
        report.refinement(run_lambda, use_viterbi);
        if use_viterbi {
            remap::viterbi_refine_with_labs(
                pixels,
                &labs,
                width,
                height,
                &weights,
                &pal,
                &mut indices,
                run_lambda,
                stop,
            )
            .at()
            .at_str("refine RGB scanlines with Viterbi")?;
        } else {
            remap::run_extend_refine_with_labs(
                &labs,
                width,
                height,
                &weights,
                &pal,
                &mut indices,
                run_lambda,
                stop,
            )
            .at()
            .at_str("extend RGB runs")?;
        }
    }

    // Phase boundary: decide cancellation after the dither/remap step.
    check_stop(stop).at_str("after RGB scanline processing")?;

    // 6. GIF frequency reorder (post-dither)
    let pal = if tuning.gif_frequency_reorder {
        palette::reorder_by_frequency(&pal, &mut indices)
    } else {
        pal
    };

    let measure = |indices: &[u8]| {
        metric::compute_rgb_from_labs(
            &labs,
            pal.entries_oklab(),
            indices,
            width,
            height,
            &weights,
            stop,
        )
    };
    let mpe_result = if needs_metric {
        Some(measure(&indices).at().at_str("measure RGB quality")?)
    } else {
        None
    };
    check_quality_floor(config, mpe_result.as_ref())
        .at()
        .at_str("check quantization quality floor")?;

    // 7. Joint deflate+quantization optimization
    #[cfg(feature = "joint")]
    let (indices, mpe_result) = if matches!(
        config.output_format,
        OutputFormat::PngJoint | OutputFormat::PngMinSize
    ) {
        report.joint(config.joint_tolerance);
        let optimized = joint::optimize_rgb_with_labs(
            &labs,
            width,
            height,
            &weights,
            &pal,
            &indices,
            config.joint_deflate_effort,
            config.joint_tolerance,
            stop,
        )
        .at()
        .at_str("optimize RGB for DEFLATE")?;
        let mpe_result = if needs_metric && optimized != indices {
            Some(
                measure(&optimized)
                    .at()
                    .at_str("measure optimized RGB quality")?,
            )
        } else {
            mpe_result
        };
        check_quality_floor(config, mpe_result.as_ref())
            .at()
            .at_str("check optimized quality floor")?;
        (optimized, mpe_result)
    } else {
        (indices, mpe_result)
    };

    Ok(QuantizeResult {
        palette: pal,
        indices,
        mpe_result,
    })
}

/// Quantize an RGBA image to an indexed palette.
///
/// Transparent pixels (alpha == 0) get a dedicated transparent palette index,
/// accessible via [`QuantizeResult::transparent_index()`]. For formats with
/// per-index alpha (PNG tRNS, WebP), use [`QuantizeResult::palette_rgba()`]
/// and [`QuantizeResult::alpha_table()`].
///
/// This is the no-cancellation equivalent of [`quantize_rgba_with_stop`]; use
/// that variant if you need to cooperatively cancel a long-running quantization.
///
/// # Example
///
/// ```no_run
/// use zenquant::{QuantizeConfig, OutputFormat};
///
/// # let pixels: Vec<rgb::RGBA<u8>> = vec![];
/// # let (width, height) = (64, 64);
/// let config = QuantizeConfig::new(OutputFormat::Gif);
/// let result = zenquant::quantize_rgba(&pixels, width, height, &config).unwrap();
///
/// let palette = result.palette();            // &[[u8; 3]]
/// let indices = result.indices();            // &[u8]
/// let transparent = result.transparent_index(); // Option<u8>
/// ```
#[cfg(feature = "rgb-interop")]
pub fn quantize_rgba(
    pixels: &[rgb::RGBA<u8>],
    width: usize,
    height: usize,
    config: &QuantizeConfig,
) -> Result<QuantizeResult> {
    quantize_rgba_with_stop(pixels, width, height, config, &enough::Unstoppable)
}

/// Quantize an RGBA image to an indexed palette, with cooperative cancellation.
///
/// Same as [`quantize_rgba`] but takes a [`stop`](enough::Stop) token: when it
/// signals cancellation at a phase boundary, this returns
/// [`QuantizeError::Cancelled`] with the partial work discarded.
#[cfg(feature = "rgb-interop")]
pub fn quantize_rgba_with_stop(
    pixels: &[rgb::RGBA<u8>],
    width: usize,
    height: usize,
    config: &QuantizeConfig,
    stop: &dyn enough::Stop,
) -> Result<QuantizeResult> {
    quantize_rgba_packed(
        pixels,
        width,
        height,
        config,
        &color_space::ColorTransform::srgb(),
        stop,
    )
}

fn quantize_rgba_packed(
    pixels: &[crate::packed::Rgba8],
    width: usize,
    height: usize,
    config: &QuantizeConfig,
    transform: &color_space::ColorTransform,
    stop: &dyn enough::Stop,
) -> Result<QuantizeResult> {
    quantize_rgba_impl(
        pixels,
        width,
        height,
        config,
        transform,
        stop,
        &mut dispatch::NoopSink,
    )
}

/// Quantize with an opt-in report of resolved settings and executed stages.
///
/// The result is identical to [`quantize_rgba_with_stop`]. Reporting adds no state or
/// branches to ordinary quantize calls. Errors retain the observation available
/// at failure in [`DispatchError`]; cancellation behavior is inherited. Palette construction/remapping
/// entry points do not participate in this per-call report.
#[cfg(feature = "rgb-interop")]
pub fn quantize_rgba_with_dispatch(
    pixels: &[rgb::RGBA<u8>],
    width: usize,
    height: usize,
    config: &QuantizeConfig,
    stop: &dyn enough::Stop,
) -> core::result::Result<(QuantizeResult, EffectiveDispatch), DispatchError> {
    let mut report = dispatch::Capture::default();
    let result = quantize_rgba_impl(
        pixels,
        width,
        height,
        config,
        &color_space::ColorTransform::srgb(),
        stop,
        &mut report,
    );
    report.complete(result)
}
fn quantize_rgba_impl<S: dispatch::Sink>(
    pixels: &[crate::packed::Rgba8],
    width: usize,
    height: usize,
    config: &QuantizeConfig,
    transform: &color_space::ColorTransform,
    stop: &dyn enough::Stop,
    report: &mut S,
) -> Result<QuantizeResult> {
    validate_inputs(pixels.len(), width, height, config)
        .at()
        .at_str("validate input")?;

    let (effective_config, tuning, needs_metric, quality_first) = resolve_config(config);
    let effective_quality = effective_config.quality;
    let effective_run_priority = effective_config.run_priority;
    report.resolved(&effective_config, &tuning);
    let max_colors = config.max_colors as usize;

    // Fast path: image already has ≤max_colors unique colors
    if let Some((exact_colors, has_transparent)) =
        histogram::detect_exact_palette_rgba(pixels, max_colors, stop)
            .at()
            .at_str("detect exact RGBA palette")?
    {
        let rgb_colors: Vec<crate::packed::Rgb8> = exact_colors
            .iter()
            .map(|c| crate::packed::Rgb8::new(c.r, c.g, c.b))
            .collect();
        let centroids = simd::batch_oklab_with_transform(&rgb_colors, transform);
        let pal = if tuning.alpha_mode == AlphaMode::Full {
            let centroids = centroids
                .into_iter()
                .zip(&exact_colors)
                .map(|(lab, p)| lab.with_alpha(p.a as f32 / 255.0))
                .collect();
            palette::Palette::from_centroids_alpha_in(
                centroids,
                has_transparent,
                tuning.sort_strategy,
                transform.clone(),
            )
        } else {
            palette::Palette::from_centroids_sorted_in(
                centroids,
                has_transparent,
                tuning.sort_strategy,
                transform.clone(),
            )
        };
        let transparent_idx = pal.transparent_index().unwrap_or(0);
        let mut indices = dither::exact_remap_rgba(
            pixels,
            &pal,
            transparent_idx,
            tuning.alpha_mode == AlphaMode::Full,
            stop,
        )
        .at()
        .at_str("map exact RGBA palette")?;
        let pal = if tuning.gif_frequency_reorder {
            palette::reorder_by_frequency(&pal, &mut indices)
        } else {
            pal
        };
        let mpe_result = if needs_metric {
            if tuning.alpha_mode == AlphaMode::Binary && exact_colors.iter().any(|c| c.a != 255) {
                Some(
                    metric::compute_mpe_rgba_with_transform_and_stop(
                        pixels,
                        pal.entries_rgba(),
                        &indices,
                        width,
                        height,
                        None,
                        transform,
                        stop,
                    )
                    .at()
                    .at_str("measure binary alpha quality")?,
                )
            } else {
                Some(metric::MpeResult::zero(width, height))
            }
        } else {
            None
        };
        report.exact();
        check_quality_floor(config, mpe_result.as_ref())
            .at()
            .at_str("check quantization quality floor")?;
        return Ok(QuantizeResult {
            palette: pal,
            indices,
            mpe_result,
        });
    }

    let use_masking = matches!(effective_quality, Quality::Balanced | Quality::Best);
    let use_viterbi = matches!(effective_quality, Quality::Best);
    let kmeans_iters: usize = match effective_quality {
        Quality::Best => 8,
        Quality::Balanced => 2,
        Quality::Fast => 0,
    };

    report.masking(use_masking, kmeans_iters);

    // Compute OKLab once from RGB channels — shared across masking, histogram, dither, viterbi, joint, k-means
    let labs = simd::batch_oklab_with_transform_and_stop(pixels, transform, stop).at()?;

    let weights = if use_masking {
        masking::compute_masking_weights_from_labs_with_stop(&labs, width, height, stop)
            .at()
            .at_str("compute RGBA masking weights")?
    } else {
        vec![1.0f32; pixels.len()]
    };

    let (pal, mut indices) = if tuning.alpha_mode == AlphaMode::Full {
        // Full alpha quantization: 4D OKLabA pipeline
        let pal = if quality_first {
            let pal_weights = if use_masking {
                gentle_aq_weights(&weights)
            } else {
                weights.clone()
            };
            let (hist, has_transparent) =
                histogram::build_histogram_alpha_from_labs(pixels, &labs, &pal_weights, stop)
                    .at()
                    .at_str("build alpha histogram")?;
            let opaque_colors = if has_transparent {
                max_colors.saturating_sub(1)
            } else {
                max_colors
            };
            let mut centroids = median_cut::wu_quantize_alpha(hist, opaque_colors, true, stop)
                .at()
                .at_str("split and refine alpha palette")?;
            if kmeans_iters > 0 {
                let samples = macqueen_samples(config, effective_quality);
                centroids = median_cut::refine_macqueen_alpha_from_labs(
                    centroids,
                    pixels,
                    &labs,
                    &pal_weights,
                    samples,
                    stop,
                )
                .at()
                .at_str("refine alpha palette")?;
            }
            check_stop(stop).at_str("after alpha palette refinement")?;
            palette::Palette::from_centroids_alpha_in(
                centroids,
                has_transparent,
                tuning.sort_strategy,
                transform.clone(),
            )
        } else {
            let (hist, has_transparent) =
                histogram::build_histogram_alpha_from_labs(pixels, &labs, &weights, stop)
                    .at()
                    .at_str("build alpha histogram")?;
            let opaque_colors = if has_transparent {
                max_colors.saturating_sub(1)
            } else {
                max_colors
            };
            let mut centroids = median_cut::wu_quantize_alpha(hist, opaque_colors, true, stop)
                .at()
                .at_str("split and refine alpha palette")?;

            if kmeans_iters > 0 {
                centroids = median_cut::refine_against_pixels_alpha_from_labs(
                    centroids,
                    pixels,
                    &labs,
                    &weights,
                    kmeans_iters,
                    config.kmeans_sample_cap,
                    stop,
                )
                .at()
                .at_str("refine alpha palette")?;
            }

            // Phase boundary: decide cancellation after the k-means refine step.
            check_stop(stop).at_str("after alpha palette refinement")?;

            palette::Palette::from_centroids_alpha_in(
                centroids,
                has_transparent,
                tuning.sort_strategy,
                transform.clone(),
            )
        };

        let viterbi_lambda = if use_masking {
            config
                .viterbi_lambda
                .unwrap_or(match effective_run_priority {
                    remap::RunPriority::Quality => 0.0,
                    remap::RunPriority::Balanced => 0.01,
                    remap::RunPriority::Compression => 0.02,
                })
                * tuning.viterbi_lambda_scale
        } else {
            config.viterbi_lambda.unwrap_or(0.0)
        };
        let dither_params = dither::DitherParams {
            width,
            height,
            weights: &weights,
            palette: &pal,
            mode: effective_config.resolved_dither_mode(),
            run_priority: effective_run_priority,
            dither_strength: tuning.dither_strength,
            prev_indices: None,
            precomputed_labs: Some(&labs),
        };
        report.dither(&dither_params);
        let mut indices = dither::dither_image_rgba_alpha(pixels, &dither_params, None, stop)
            .at()
            .at_str("dither with alpha diffusion")?;

        if viterbi_lambda > 0.0 {
            report.refinement(viterbi_lambda, use_viterbi);
            if use_viterbi {
                remap::viterbi_refine_rgba_with_labs(
                    pixels,
                    &labs,
                    width,
                    height,
                    &weights,
                    &pal,
                    &mut indices,
                    viterbi_lambda,
                    stop,
                )
                .at()
                .at_str("refine RGBA scanlines with Viterbi")?;
            } else {
                remap::run_extend_refine_rgba_with_labs(
                    pixels,
                    &labs,
                    width,
                    height,
                    &weights,
                    &pal,
                    &mut indices,
                    viterbi_lambda,
                    stop,
                )
                .at()
                .at_str("extend RGBA runs")?;
            }
        }

        (pal, indices)
    } else {
        // Binary transparency: opaque pipeline with transparent index
        let pal = if quality_first {
            let pal_weights = if use_masking {
                gentle_aq_weights(&weights)
            } else {
                weights.clone()
            };
            let (hist, has_transparent) = histogram::build_histogram_rgba_from_labs_with_stop(
                pixels,
                &labs,
                &pal_weights,
                stop,
            )
            .at()
            .at_str("build RGBA histogram")?;
            let opaque_colors = if has_transparent {
                max_colors.saturating_sub(1)
            } else {
                max_colors
            };
            let mut centroids = median_cut::wu_quantize_with_stop(hist, opaque_colors, true, stop)
                .at()
                .at_str("split and refine RGBA palette")?;
            if kmeans_iters > 0 {
                let samples = macqueen_samples(config, effective_quality);
                centroids = median_cut::refine_macqueen_rgba_from_labs(
                    centroids,
                    pixels,
                    &labs,
                    &pal_weights,
                    samples,
                    stop,
                )
                .at()
                .at_str("refine RGBA palette")?;
            }
            check_stop(stop).at_str("after RGBA palette refinement")?;
            let mut pal = palette::Palette::from_centroids_sorted_in(
                centroids,
                has_transparent,
                tuning.sort_strategy,
                transform.clone(),
            );
            pal.build_nn_cache();
            pal
        } else {
            let (hist, has_transparent) =
                histogram::build_histogram_rgba_from_labs_with_stop(pixels, &labs, &weights, stop)
                    .at()
                    .at_str("build RGBA histogram")?;
            let opaque_colors = if has_transparent {
                max_colors.saturating_sub(1)
            } else {
                max_colors
            };
            let mut centroids = median_cut::farthest_point_quantize(hist, opaque_colors, stop)
                .at()
                .at_str("seed and refine palette")?;

            if kmeans_iters > 0 {
                centroids = median_cut::refine_against_pixels_rgba_from_labs_in(
                    centroids,
                    pixels,
                    &labs,
                    &weights,
                    kmeans_iters,
                    config.kmeans_sample_cap,
                    transform,
                    stop,
                )
                .at()
                .at_str("refine RGBA palette")?;
            }

            // Phase boundary: decide cancellation after the k-means refine step.
            check_stop(stop).at_str("after RGBA palette refinement")?;

            let mut pal = palette::Palette::from_centroids_sorted_in(
                centroids,
                has_transparent,
                tuning.sort_strategy,
                transform.clone(),
            );
            pal.build_nn_cache();
            pal
        };

        let viterbi_lambda = if use_masking {
            config
                .viterbi_lambda
                .unwrap_or(match effective_run_priority {
                    remap::RunPriority::Quality => 0.0,
                    remap::RunPriority::Balanced => 0.01,
                    remap::RunPriority::Compression => 0.02,
                })
                * tuning.viterbi_lambda_scale
        } else {
            config.viterbi_lambda.unwrap_or(0.0)
        };
        let dither_params = dither::DitherParams {
            width,
            height,
            weights: &weights,
            palette: &pal,
            mode: effective_config.resolved_dither_mode(),
            run_priority: effective_run_priority,
            dither_strength: tuning.dither_strength,
            prev_indices: None,
            precomputed_labs: Some(&labs),
        };
        report.dither(&dither_params);
        let mut indices = dither::dither_image_rgba(pixels, &dither_params, None, stop)
            .at()
            .at_str("dither RGBA")?;

        if viterbi_lambda > 0.0 {
            report.refinement(viterbi_lambda, use_viterbi);
            if use_viterbi {
                remap::viterbi_refine_rgba_with_labs(
                    pixels,
                    &labs,
                    width,
                    height,
                    &weights,
                    &pal,
                    &mut indices,
                    viterbi_lambda,
                    stop,
                )
                .at()
                .at_str("refine RGBA scanlines with Viterbi")?;
            } else {
                remap::run_extend_refine_rgba_with_labs(
                    pixels,
                    &labs,
                    width,
                    height,
                    &weights,
                    &pal,
                    &mut indices,
                    viterbi_lambda,
                    stop,
                )
                .at()
                .at_str("extend RGBA runs")?;
            }
        }

        (pal, indices)
    };

    // GIF frequency reorder (post-dither)
    let pal = if tuning.gif_frequency_reorder {
        palette::reorder_by_frequency(&pal, &mut indices)
    } else {
        pal
    };

    let measure = |indices: &[u8]| {
        metric::compute_mpe_rgba_with_transform_and_stop(
            pixels,
            pal.entries_rgba(),
            indices,
            width,
            height,
            None,
            transform,
            stop,
        )
    };
    let mpe_result = if needs_metric {
        Some(measure(&indices).at().at_str("measure RGBA quality")?)
    } else {
        None
    };

    check_stop(stop).at_str("after RGBA scanline processing and quality measurement")?;
    check_quality_floor(config, mpe_result.as_ref())
        .at()
        .at_str("check quantization quality floor")?;

    // Joint deflate+quantization optimization
    #[cfg(feature = "joint")]
    let (indices, mpe_result) = if matches!(
        config.output_format,
        OutputFormat::PngJoint | OutputFormat::PngMinSize
    ) {
        report.joint(config.joint_tolerance);
        let optimized = joint::optimize_rgba_with_labs(
            pixels,
            &labs,
            width,
            height,
            &weights,
            &pal,
            &indices,
            config.joint_deflate_effort,
            config.joint_tolerance,
            stop,
        )
        .at()
        .at_str("optimize RGBA for DEFLATE")?;
        let mpe_result = if needs_metric && optimized != indices {
            Some(
                measure(&optimized)
                    .at()
                    .at_str("measure optimized RGBA quality")?,
            )
        } else {
            mpe_result
        };
        check_quality_floor(config, mpe_result.as_ref())
            .at()
            .at_str("check optimized quality floor")?;
        (optimized, mpe_result)
    } else {
        (indices, mpe_result)
    };

    Ok(QuantizeResult {
        palette: pal,
        indices,
        mpe_result,
    })
}

/// Build a shared palette from multiple RGB frames.
///
/// Each frame can have different dimensions. Returns a [`QuantizeResult`] whose
/// palette is optimized across all frames. Call [`QuantizeResult::remap()`] on
/// each frame to produce per-frame indices against the shared palette.
///
/// The returned result has empty indices. Per-frame quality settings apply during remapping.
///
/// # Example
///
/// ```no_run
/// use zenquant::{QuantizeConfig, OutputFormat, ImgRef};
///
/// # let buf1 = vec![rgb::RGB::new(0u8,0,0); 64];
/// # let buf2 = vec![rgb::RGB::new(0u8,0,0); 64];
/// # let frame1 = ImgRef::new(&buf1, 8, 8);
/// # let frame2 = ImgRef::new(&buf2, 8, 8);
/// let config = QuantizeConfig::new(OutputFormat::Png);
/// let shared = zenquant::build_palette(&[frame1, frame2], &config).unwrap();
///
/// // Remap each frame against the shared palette
/// for frame in &[frame1, frame2] {
///     let pixels: Vec<_> = frame.pixels().collect();
///     let result = shared.remap(&pixels, frame.width(), frame.height(), &config).unwrap();
/// }
/// ```
#[cfg(feature = "imgref-interop")]
pub fn build_palette(
    frames: &[ImgRef<'_, rgb::RGB<u8>>],
    config: &QuantizeConfig,
) -> Result<QuantizeResult> {
    build_palette_with_stop(frames, config, &enough::Unstoppable)
}

/// Same as [`build_palette`] with cooperative cancellation. An observed stop
/// returns [`QuantizeError::Cancelled`] with the stop reason and its location.
#[cfg(feature = "imgref-interop")]
pub fn build_palette_with_stop(
    frames: &[ImgRef<'_, rgb::RGB<u8>>],
    config: &QuantizeConfig,
    stop: &dyn enough::Stop,
) -> Result<QuantizeResult> {
    build_palette_core(frames, config, &color_space::ColorTransform::srgb(), stop)
}

/// Build a shared palette from multiple RGBA frames.
///
/// Each frame can have different dimensions. Returns a [`QuantizeResult`] whose
/// palette is optimized across all frames. Call [`QuantizeResult::remap_rgba()`]
/// on each frame to produce per-frame indices against the shared palette.
///
/// The returned result has empty indices. Per-frame quality settings apply during remapping.
///
/// # Example
///
/// ```no_run
/// use zenquant::{QuantizeConfig, OutputFormat, ImgRef};
///
/// # let buf1 = vec![rgb::RGBA::new(0u8,0,0,255); 64];
/// # let buf2 = vec![rgb::RGBA::new(0u8,0,0,255); 48];
/// # let frame1 = ImgRef::new(&buf1, 8, 8);
/// # let frame2 = ImgRef::new(&buf2, 8, 6);
/// let config = QuantizeConfig::new(OutputFormat::Gif);
/// let shared = zenquant::build_palette_rgba(&[frame1, frame2], &config).unwrap();
///
/// // Remap each frame against the shared palette
/// for frame in &[frame1, frame2] {
///     let pixels: Vec<_> = frame.pixels().collect();
///     let result = shared.remap_rgba(&pixels, frame.width(), frame.height(), &config).unwrap();
/// }
/// ```
#[cfg(feature = "imgref-interop")]
pub fn build_palette_rgba(
    frames: &[ImgRef<'_, rgb::RGBA<u8>>],
    config: &QuantizeConfig,
) -> Result<QuantizeResult> {
    build_palette_rgba_with_stop(frames, config, &enough::Unstoppable)
}

/// Same as [`build_palette_rgba`] but takes a [`stop`](enough::Stop) token. See
/// [`build_palette_with_stop`] for the cancellation semantics.
#[cfg(feature = "imgref-interop")]
pub fn build_palette_rgba_with_stop(
    frames: &[ImgRef<'_, rgb::RGBA<u8>>],
    config: &QuantizeConfig,
    stop: &dyn enough::Stop,
) -> Result<QuantizeResult> {
    build_palette_rgba_core(frames, config, &color_space::ColorTransform::srgb(), stop)
}

pub(crate) fn validate_inputs(
    pixel_count: usize,
    width: usize,
    height: usize,
    config: &QuantizeConfig,
) -> Result<()> {
    if width == 0 || height == 0 {
        return Err(at!(QuantizeError::ZeroDimension));
    }
    let expected = width
        .checked_mul(height)
        .ok_or_else(|| at!(QuantizeError::DimensionOverflow { width, height }))?;
    // See the note in `remap_rgb_impl`: the cap is a policy check on the
    // declared dimensions, so it runs before the buffer-length check.
    check_pixel_cap(expected, config).at()?;
    if pixel_count != expected {
        return Err(at!(QuantizeError::DimensionMismatch {
            len: pixel_count,
            width,
            height,
        }));
    }
    if config.max_colors < 2 || config.max_colors > 256 {
        return Err(at!(QuantizeError::InvalidMaxColors(config.max_colors)));
    }
    validate_quality_settings(config).at()
}
