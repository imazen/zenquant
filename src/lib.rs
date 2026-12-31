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
use view::Raster;
pub use view::{
    build_palette_rgba_views, build_palette_views, quantize_rgba_view, quantize_view,
    quantize_view_with_dispatch,
};
pub use zenpixels;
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

/// Quality preset — controls k-means iterations, AQ masking, and Viterbi optimization.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Quality {
    /// Fast mode — no masking, histogram-only k-means. Roughly 16ms per 512x512 image.
    Fast,
    /// Balanced — AQ masking + 2 k-means iterations + greedy run extension.
    Balanced,
    /// Best quality — AQ masking + 8 k-means iterations + Viterbi DP.
    #[default]
    Best,
}

/// Optimization priority between visual quality and compressed file size.
///
/// Orthogonal to [`OutputFormat`] (which controls container/codec conventions
/// like palette sorting, binary vs full alpha, and GIF frequency reordering)
/// and [`Quality`] (which controls compute budget).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum OptimizeFor {
    /// Balance visual quality with compressed file size (default).
    ///
    /// Uses AQ-attenuated adaptive dithering, format-tuned dither strength,
    /// and run-length optimization for smaller PNG/GIF/WebP files.
    #[default]
    Balanced,
    /// Prioritize perceptual visual fidelity over compressed file size.
    ///
    /// Uses variance-minimizing Wu seeding, online MacQueen k-means refinement,
    /// sRGB-snapped palette entries, and unattenuated serpentine Floyd-Steinberg
    /// dithering. Produces higher SSIMULACRA2 and Zensim scores (especially on
    /// high-resolution photographs and low color counts) at ~5–10% larger
    /// compressed size than [`Balanced`](Self::Balanced).
    Quality,
}

/// Dithering strategy override for [`QuantizeConfig::with_dither`].
///
/// By default ([`Dither::Auto`]), zenquant chooses the dithering algorithm
/// automatically from [`OutputFormat`], [`Quality`], and [`OptimizeFor`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Dither {
    /// Select automatically from [`OutputFormat`], [`Quality`], and
    /// [`OptimizeFor`] (default).
    #[default]
    Auto,
    /// Disable dithering (nearest palette entry only).
    None,
    /// Position-deterministic Interleaved Gradient Noise ordered dithering.
    ///
    /// Zero lookup-table memory, uniform value distribution, and better
    /// PNG/DEFLATE compressibility than blue noise on smooth gradients.
    /// Independent per pixel with zero temporal flicker under
    /// [`TemporalRemapper`] and when post-dither run/joint passes are disabled
    /// (formats with scanline coupling such as [`OutputFormat::PngMinSize`] or
    /// [`QuantizeConfig::with_target_ssim2`] still run their post-passes).
    OrderedIgn,
    /// Position-deterministic 64×64 blue-noise ordered dithering.
    ///
    /// Isotropic grain; independent per pixel with zero temporal flicker under
    /// [`TemporalRemapper`] and when post-dither run/joint passes are disabled.
    BlueNoise,
    /// Unattenuated serpentine OKLab Floyd-Steinberg error diffusion with
    /// incoming error-radius clamping (`0.05` OKLab).
    FloydSteinberg,
    /// Serpentine OKLab Floyd-Steinberg error diffusion with Interleaved
    /// Gradient Noise weight perturbation (Ulichney 1987, exact `16/16` error
    /// sum) to suppress worm and checkerboard limit-cycle artifacts while
    /// preserving exact-palette colors.
    FloydSteinbergIgn,
}

/// Target output format — controls palette sorting, dither strength, and compression tuning.
///
/// Different image formats have fundamentally different compression algorithms,
/// so the optimal palette ordering and dithering strategy varies per format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum OutputFormat {
    /// GIF: LZW compression, binary transparency only.
    /// Uses delta-minimize sort + post-remap frequency reorder.
    Gif,
    /// PNG: Deflate + scanline filters, per-index alpha via tRNS.
    /// Uses luminance sort for spatial locality.
    Png,
    /// PNG with joint deflate+quantization optimization.
    ///
    /// Same tuning as [`Png`](OutputFormat::Png) (luminance sort, full alpha),
    /// but runs a post-processing pass that jointly selects palette indices and
    /// PNG filter types per scanline to minimize deflate-compressed size while
    /// keeping every pixel within its perceptual tolerance budget.
    ///
    /// The optimized indices are returned in the normal [`QuantizeResult::indices()`];
    /// downstream encoders compress them through their standard pipeline.
    ///
    /// Requires the `joint` feature.
    PngJoint,
    /// PNG optimized for minimum file size. Uses position-deterministic
    /// blue noise dithering at very low strength, aggressive run extension,
    /// and joint deflate+quantization optimization.
    ///
    /// Requires the `joint` feature.
    PngMinSize,
    /// WebP VP8L: Delta palette encoding + spatial prediction.
    /// Uses delta-minimize sort. Full RGBA palette.
    WebpLossless,
}

/// Internal tuning parameters derived from OutputFormat + user overrides.
#[derive(Debug, Clone)]
pub(crate) struct QuantizeTuning {
    pub(crate) dither_strength: f32,
    pub(crate) sort_strategy: palette::PaletteSortStrategy,
    pub(crate) gif_frequency_reorder: bool,
    pub(crate) alpha_mode: AlphaMode,
    pub(crate) viterbi_lambda_scale: f32,
}

/// How to handle alpha in quantization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AlphaMode {
    /// Binary: alpha==0 → transparent index, else opaque.
    Binary,
    /// Full alpha quantization: alpha is a quantizable dimension.
    Full,
}

impl QuantizeTuning {
    pub(crate) fn from_config(config: &QuantizeConfig) -> Self {
        // Per-format tuning:
        //   dither_strength: lower = fewer broken runs, better compression
        //   sort_strategy: Luminance for PNG (sub filter), DeltaMinimize for others
        //   viterbi_lambda_scale: multiplier on the run-extension lambda
        //     GIF/WebP benefit heavily from longer runs (LZW/entropy coding)
        let (default_dither, sort, gif_reorder, alpha, lambda_scale) = match config.output_format {
            OutputFormat::Gif => (
                0.35,
                palette::PaletteSortStrategy::DeltaMinimize,
                true,
                AlphaMode::Binary,
                3.0, // GIF's LZW rewards long runs heavily
            ),
            OutputFormat::Png => (
                0.7,
                palette::PaletteSortStrategy::Luminance,
                false,
                AlphaMode::Full,
                1.0,
            ),
            OutputFormat::PngJoint => (
                0.3, // lower dither — joint exploits compressible patterns better
                palette::PaletteSortStrategy::Luminance,
                false,
                AlphaMode::Full,
                1.0,
            ),
            OutputFormat::PngMinSize => (
                0.1, // minimal dither — just enough to break banding
                palette::PaletteSortStrategy::Luminance,
                false,
                AlphaMode::Full,
                2.5, // aggressive run extension for deflate
            ),
            OutputFormat::WebpLossless => (
                0.4,
                palette::PaletteSortStrategy::DeltaMinimize,
                false,
                AlphaMode::Full,
                2.0, // WebP entropy coding also benefits from runs
            ),
        };

        let quality_first =
            config.optimize_for == OptimizeFor::Quality && config.target_ssim2.is_none();
        let default_dither = if quality_first { 0.75 } else { default_dither };
        let lambda_scale = if quality_first && config.viterbi_lambda.is_none() {
            0.0
        } else {
            lambda_scale
        };

        Self {
            dither_strength: config.dither_strength.unwrap_or(default_dither),
            sort_strategy: sort,
            gif_frequency_reorder: gif_reorder,
            alpha_mode: alpha,
            viterbi_lambda_scale: lambda_scale,
        }
    }
}

/// Resolve effective configuration, tuning, metric requirement, and quality-first flag.
pub(crate) fn resolve_config(
    config: &QuantizeConfig,
) -> (QuantizeConfig, QuantizeTuning, bool, bool) {
    let needs_metric =
        config.compute_metric || config.target_ssim2.is_some() || config.min_ssim2.is_some();
    let quality_first =
        config.optimize_for == OptimizeFor::Quality && config.target_ssim2.is_none();

    let (effective_quality, effective_run_priority, effective_dither_strength) =
        if let Some(target) = config.target_ssim2 {
            let tier = select_compression_tier(target);
            (
                tier.quality,
                tier.run_priority,
                config
                    .dither_strength
                    .map(|s| s * tier.dither_strength_mult),
            )
        } else if quality_first {
            (
                config.quality,
                remap::RunPriority::Quality,
                config.dither_strength,
            )
        } else {
            (config.quality, config.run_priority, config.dither_strength)
        };

    let effective_dither_mode = match config.dither_mode {
        None if quality_first => dither::DitherMode::FloydSteinberg,
        None if config.output_format == OutputFormat::PngMinSize => dither::DitherMode::BlueNoise,
        None if effective_quality == Quality::Fast => dither::DitherMode::Ordered,
        None => dither::DitherMode::Adaptive,
        Some(dither::DitherMode::Adaptive) if effective_quality == Quality::Fast => {
            dither::DitherMode::Ordered
        }
        Some(mode) => mode,
    };

    let effective_config = QuantizeConfig {
        quality: effective_quality,
        run_priority: effective_run_priority,
        dither_strength: effective_dither_strength,
        dither_mode: Some(effective_dither_mode),
        compute_metric: needs_metric,
        ..config.clone()
    };
    let tuning = QuantizeTuning::from_config(&effective_config);
    (effective_config, tuning, needs_metric, quality_first)
}

/// Gentle AQ palette weights (`[0.5, 1.0]`): keeps smooth-region priority
/// without starving textured areas of palette entries.
fn gentle_aq_weights(weights: &[f32]) -> alloc::vec::Vec<f32> {
    weights.iter().map(|&w| 0.5 + 0.5 * w).collect()
}

/// Sample count for online MacQueen k-means in quality-first mode.
fn macqueen_samples(config: &QuantizeConfig, quality: Quality) -> usize {
    if config.kmeans_sample_cap_explicit {
        config.kmeans_sample_cap
    } else {
        match quality {
            Quality::Best => 262_144,
            Quality::Balanced => 131_072,
            Quality::Fast => 0,
        }
    }
}

/// Configuration for palette quantization.
///
/// Create with [`QuantizeConfig::new`], then optionally set quality and max colors.
///
/// # Example
///
/// ```
/// use zenquant::{QuantizeConfig, OutputFormat, Quality};
///
/// let config = QuantizeConfig::new(OutputFormat::Png)
///     .with_quality(Quality::Best)
///     .with_max_colors(128);
/// ```
#[derive(Debug, Clone)]
pub struct QuantizeConfig {
    max_colors: u32,
    quality: Quality,
    optimize_for: OptimizeFor,
    output_format: OutputFormat,
    // Internal knobs — not part of the public API.
    run_priority: remap::RunPriority,
    /// `None` represents [`Dither::Auto`]; `Some(mode)` is an explicit override.
    dither_mode: Option<dither::DitherMode>,
    dither_strength: Option<f32>,
    viterbi_lambda: Option<f32>,
    compute_metric: bool,
    target_ssim2: Option<f32>,
    min_ssim2: Option<f32>,
    /// Deflate effort for the joint evaluation pass (1–22). Default: 10.
    /// (Retained for API compatibility; the vendored predictor ignores this.)
    joint_deflate_effort: u32,
    /// Base OKLab distance tolerance for joint candidate selection. Default: 0.015.
    joint_tolerance: f32,
    /// Maximum pixels sampled per k-means iteration. Larger images are
    /// stride-subsampled internally. Default: 131072.
    kmeans_sample_cap: usize,
    kmeans_sample_cap_explicit: bool,
    /// Maximum total pixels (`width × height`) accepted by [`quantize_view`]. Bounds
    /// the secondary full-image scratch allocations (OKLab/masking/histogram
    /// buffers, ~12–16 B/px on top of the caller's input) when dimensions come
    /// from untrusted input. Default: `Some(120_000_000)` (120 MP — admits
    /// 108 MP photos); `None` disables the cap.
    max_pixels: Option<usize>,
}

impl QuantizeConfig {
    /// Resolve the dither mode stored in this config (always `Some` after `resolve_config`).
    #[inline]
    pub(crate) fn resolved_dither_mode(&self) -> dither::DitherMode {
        self.dither_mode.unwrap_or(match self.output_format {
            OutputFormat::PngMinSize => dither::DitherMode::BlueNoise,
            _ => dither::DitherMode::Adaptive,
        })
    }

    /// Check a proposed packed input before allocating or converting it.
    /// `pixel_count` counts pixels, excluding padding. This applies the same
    /// dimension, pixel budget and configuration checks as quantization.
    pub fn validate_input(&self, width: usize, height: usize, pixel_count: usize) -> Result<()> {
        validate_inputs(pixel_count, width, height, self).at()
    }

    /// Create a new config for the given output format.
    ///
    /// Defaults: 256 colors, [`Quality::Best`], [`OptimizeFor::Balanced`], adaptive dithering.
    #[must_use]
    pub fn new(format: OutputFormat) -> Self {
        Self {
            max_colors: 256,
            quality: Quality::Best,
            optimize_for: OptimizeFor::Balanced,
            output_format: format,
            run_priority: match format {
                OutputFormat::PngMinSize => remap::RunPriority::Compression,
                _ => remap::RunPriority::Quality,
            },
            dither_mode: None,
            dither_strength: None,
            viterbi_lambda: None,
            compute_metric: false,
            target_ssim2: None,
            min_ssim2: None,
            joint_deflate_effort: 10,
            joint_tolerance: 0.01,
            kmeans_sample_cap: 131_072,
            kmeans_sample_cap_explicit: false,
            max_pixels: Some(120_000_000),
        }
    }

    /// Maximum palette colors (2–256). Default: 256.
    ///
    /// GIF, PNG, and WebP lossless all support up to 256 palette entries.
    #[must_use]
    pub fn with_max_colors(mut self, n: u32) -> Self {
        self.max_colors = n;
        self
    }

    /// Quality preset. Default: [`Quality::Best`].
    #[must_use]
    pub fn with_quality(mut self, q: Quality) -> Self {
        self.quality = q;
        self
    }

    /// Optimization priority between visual quality and compressed file size.
    ///
    /// Default: [`OptimizeFor::Balanced`]. Pass [`OptimizeFor::Quality`] to
    /// maximize visual fidelity (SSIMULACRA2/Zensim/Butteraugli) over file size.
    #[must_use]
    pub fn with_optimize_for(mut self, target: OptimizeFor) -> Self {
        self.optimize_for = target;
        self
    }

    /// Override the dithering algorithm.
    ///
    /// Defaults to [`Dither::Auto`], which selects the dither strategy from
    /// [`OutputFormat`], [`Quality`], and [`OptimizeFor`]. Passing an explicit
    /// variant overrides automatic dither selection; passing [`Dither::Auto`]
    /// restores automatic selection.
    #[must_use]
    pub fn with_dither(mut self, dither: Dither) -> Self {
        self.dither_mode = match dither {
            Dither::Auto => None,
            Dither::None => Some(dither::DitherMode::None),
            Dither::OrderedIgn => Some(dither::DitherMode::OrderedIgn),
            Dither::BlueNoise => Some(dither::DitherMode::BlueNoise),
            Dither::FloydSteinberg => Some(dither::DitherMode::FloydSteinberg),
            Dither::FloydSteinbergIgn => Some(dither::DitherMode::FloydSteinbergIgn),
        };
        self
    }

    /// Compute MPE quality metric during quantization.
    ///
    /// When enabled, the result includes per-block and global quality scores
    /// accessible via [`QuantizeResult::mpe_result()`] and [`QuantizeResult::mpe_score()`].
    /// Measures the final palette and indices. Default: `false`.
    #[must_use]
    pub fn with_compute_quality_metric(mut self, enable: bool) -> Self {
        self.compute_metric = enable;
        self
    }

    /// Set target SSIM2 quality level (0–100, higher = better).
    ///
    /// Selects compression settings from the target score. Use
    /// [`Self::with_min_ssim2`] to enforce a quality floor. Color count stays
    /// fixed. Implicitly enables metric computation. The score must be finite.
    #[must_use]
    pub fn with_target_ssim2(mut self, score: f32) -> Self {
        self.target_ssim2 = Some(score);
        self
    }

    /// Set minimum acceptable SSIM2 quality level (0–100, higher = better).
    ///
    /// Returns [`QuantizeError::QualityNotMet`] if the estimated score falls
    /// below this value. Implicitly enables metric computation. The score must
    /// be finite.
    #[must_use]
    pub fn with_min_ssim2(mut self, score: f32) -> Self {
        self.min_ssim2 = Some(score);
        self
    }

    /// Maximum pixels sampled per k-means iteration. Default: 131072.
    ///
    /// Images with more pixels than this are stride-subsampled internally
    /// during pixel-level k-means refinement. The stride rotates each
    /// iteration to cover different pixels. Set to 0 to disable subsampling.
    #[must_use]
    pub fn with_kmeans_sample_cap(mut self, cap: usize) -> Self {
        self.kmeans_sample_cap = cap;
        self.kmeans_sample_cap_explicit = true;
        self
    }

    /// Maximum total pixels (`width × height`) accepted by [`quantize_view`].
    ///
    /// Bounds the secondary full-image scratch allocations from
    /// attacker-controlled dimensions. Default: `Some(120_000_000)` (120 MP).
    /// Pass `None` to disable the cap (not recommended for untrusted input).
    #[must_use]
    pub fn with_max_pixels(mut self, max: Option<usize>) -> Self {
        self.max_pixels = max;
        self
    }

    // --- Hidden expert methods (not public API) ---

    /// Override dither mode. Not part of the public API.
    #[doc(hidden)]
    #[must_use]
    pub fn _with_no_dither(mut self) -> Self {
        self.dither_mode = Some(dither::DitherMode::None);
        self
    }

    /// Use adaptive Floyd-Steinberg dithering (the default for most formats).
    #[doc(hidden)]
    #[must_use]
    pub fn _with_adaptive_dither(mut self) -> Self {
        self.dither_mode = Some(dither::DitherMode::Adaptive);
        self
    }

    /// Set run priority to Quality (no run bias). Not part of the public API.
    #[doc(hidden)]
    #[must_use]
    pub fn _with_run_priority_quality(mut self) -> Self {
        self.run_priority = remap::RunPriority::Quality;
        self
    }

    /// Set run priority to Compression (aggressive runs). Not part of the public API.
    #[doc(hidden)]
    #[must_use]
    pub fn _with_run_priority_compression(mut self) -> Self {
        self.run_priority = remap::RunPriority::Compression;
        self
    }

    /// Override dither strength (0.0–1.0). Not part of the public API.
    #[doc(hidden)]
    #[must_use]
    pub fn _with_dither_strength(mut self, strength: f32) -> Self {
        self.dither_strength = Some(strength);
        self
    }

    /// Override Viterbi lambda. Not part of the public API.
    #[doc(hidden)]
    #[must_use]
    pub fn _with_viterbi_lambda(mut self, lambda: f32) -> Self {
        self.viterbi_lambda = Some(lambda);
        self
    }

    /// Use blue noise dithering (position-deterministic, zero flicker).
    #[doc(hidden)]
    #[must_use]
    pub fn _with_blue_noise_dither(mut self) -> Self {
        self.dither_mode = Some(dither::DitherMode::BlueNoise);
        self
    }

    /// Use Sierra Lite dithering (lighter error diffusion, less temporal cascade).
    #[doc(hidden)]
    #[must_use]
    pub fn _with_sierra_lite_dither(mut self) -> Self {
        self.dither_mode = Some(dither::DitherMode::SierraLite);
        self
    }

    /// Use linear dithering (unidirectional Floyd-Steinberg, no serpentine,
    /// no edge-aware dither map). Creates row-coherent patterns ideal for
    /// PNG compression. Best at low strength (0.1–0.3).
    #[doc(hidden)]
    #[must_use]
    pub fn _with_linear_dither(mut self) -> Self {
        self.dither_mode = Some(dither::DitherMode::Linear);
        self
    }

    /// Use ordered (fast) dithering — streamlined OKLab Floyd-Steinberg with
    /// fast_cbrt, no edge map, no damping, no undithered fallback.
    /// Automatically used for [`Quality::Fast`] when dither mode is Adaptive.
    #[doc(hidden)]
    #[must_use]
    pub fn _with_ordered_dither(mut self) -> Self {
        self.dither_mode = Some(dither::DitherMode::Ordered);
        self
    }

    /// Override joint deflate effort (clamped to 1–22). Not part of the public API.
    /// (Retained for API compatibility; the vendored predictor ignores this.)
    #[doc(hidden)]
    #[must_use]
    pub fn _with_joint_deflate_effort(mut self, effort: u32) -> Self {
        self.joint_deflate_effort = effort.clamp(1, 22);
        self
    }

    /// Override joint base OKLab distance tolerance. Not part of the public API.
    #[doc(hidden)]
    #[must_use]
    pub fn _with_joint_tolerance(mut self, tolerance: f32) -> Self {
        self.joint_tolerance = tolerance;
        self
    }
}

// The ordinary expansion contains the original pipeline with no observer
// storage, calls, branches or altered return ABI. Both paths share one body.
macro_rules! dispatch_call {
    (plain,$observer:ident,$method:ident $(,$args:expr)*)=>{};
    (capture,$observer:ident,$method:ident $(,$args:expr)*)=>{$observer.$method($($args),*);};
}
macro_rules! dispatch_result {
    (plain,$observer:ident,$value:expr) => {
        $value
    };
    (capture,$observer:ident,$value:expr) => {
        $value
    };
}
macro_rules! quantize_body {
    ($mode:ident,$observer:ident,$pixels:ident,$width:ident,$height:ident,$config:ident,$transform:ident,$stop:ident, [$($signature:tt)*]) => {
        $($signature)* {
        validate_inputs($pixels.len(), $width, $height, $config).at().at_str("validate input")?;

        let (effective_config, tuning, needs_metric, quality_first) = resolve_config($config);
        let effective_quality = effective_config.quality;
        let effective_run_priority = effective_config.run_priority;
        dispatch_call!($mode, $observer, resolved, &effective_config, &tuning);
        let max_colors = $config.max_colors as usize;

        // Fast path: image already has ≤max_colors unique colors
        if let Some(exact_colors) = histogram::detect_exact_palette($pixels, max_colors, $stop).at().at_str("detect exact RGB palette")?
        {
            let centroids = simd::batch_oklab_with_transform(&exact_colors, $transform);
            let pal = palette::Palette::from_centroids_sorted_in(
                centroids,
                false,
                tuning.sort_strategy,
                $transform.clone(),
            );
            let mut indices = dither::exact_remap_rgb($pixels, &pal, $stop).at().at_str("map exact RGB palette")?;
            let pal = if tuning.gif_frequency_reorder {
                palette::reorder_by_frequency(&pal, &mut indices)
            } else {
                pal
            };
            let mpe_result = if needs_metric {
                Some(metric::MpeResult::zero($width, $height))
            } else {
                None
            };
            dispatch_call!($mode, $observer, exact);
            check_quality_floor($config, mpe_result.as_ref()).at().at_str("check quantization quality floor")?;
            return Ok(dispatch_result!(
                $mode,
                $observer,
                QuantizeResult {
                    palette: pal,
                    indices,
                    mpe_result,
                }
            ));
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

        dispatch_call!($mode, $observer, masking, use_masking, kmeans_iters);

        // Compute OKLab once — shared across masking, histogram, k-means, dither, viterbi, joint
        let labs = simd::batch_oklab_with_transform_and_stop($pixels, $transform, $stop).at()?;

        // 1. Compute AQ masking weights (skip for fast mode — uniform weights)
        let weights = if use_masking {
            masking::compute_masking_weights_from_labs_with_stop(&labs, $width, $height, $stop).at().at_str("compute masking weights")?
        } else {
            vec![1.0f32; $pixels.len()]
        };

        // 2. Build weighted histogram + palette seeding & pixel refinement
        let pal = if quality_first {
            let pal_weights = if use_masking {
                gentle_aq_weights(&weights)
            } else {
                weights.clone()
            };
            let (hist, _hist_bumped) =
                histogram::build_histogram_from_labs_with_stop(&labs, &pal_weights, max_colors, $stop)
                    .at()
                    .at_str("build RGB histogram")?;
            let mut centroids = median_cut::wu_quantize_with_stop(hist, max_colors, true, $stop)
                .at()
                .at_str("split and refine palette")?;
            if kmeans_iters > 0 {
                let samples = macqueen_samples($config, effective_quality);
                centroids = median_cut::refine_macqueen_from_labs(
                    centroids,
                    &labs,
                    &pal_weights,
                    samples,
                    $stop,
                )
                .at()
                .at_str("refine RGB palette")?;
            }
            check_stop($stop).at_str("after RGB palette refinement")?;
            let mut pal = palette::Palette::from_centroids_sorted_in(
                centroids,
                false,
                tuning.sort_strategy,
                $transform.clone(),
            );
            pal.build_nn_cache();
            pal
        } else {
            let (hist, _hist_bumped) =
                histogram::build_histogram_from_labs_with_stop(&labs, &weights, max_colors, $stop)
                    .at()
                    .at_str("build RGB histogram")?;

            // 3. Farthest-point seeding with histogram-level k-means refinement
            let mut centroids = median_cut::farthest_point_quantize(hist, max_colors, $stop)
                .at()
                .at_str("seed and refine palette")?;

            // 3b. Pixel-level k-means refinement (skip for Fast — histogram refinement suffices).
            if kmeans_iters > 0 {
                centroids = median_cut::refine_against_pixels_from_labs_in(
                    centroids,
                    $pixels,
                    &labs,
                    &weights,
                    kmeans_iters,
                    $config.kmeans_sample_cap,
                    $transform,
                    $stop,
                )
                .at()
                .at_str("refine RGB palette")?;
            }

            // Phase boundary: decide cancellation after the k-means refine step.
            check_stop($stop).at_str("after RGB palette refinement")?;

            // 4. Build palette with format-specific sort
            let mut pal = palette::Palette::from_centroids_sorted_in(
                centroids,
                false,
                tuning.sort_strategy,
                $transform.clone(),
            );
            // Build sRGB nearest-neighbor cache — always pays for itself
            // (32K cells vs 262K+ $pixels, each saving 256 distance checks)
            pal.build_nn_cache();
            pal
        };

        // 5. Dither / remap
        // Keep greedy run-bias during dithering even when Viterbi will run.
        // The greedy bias shapes error diffusion favorably, and Viterbi can
        // further optimize the index sequence post-hoc.
        let dither_params = dither::DitherParams {
            $width,
            $height,
            weights: &weights,
            palette: &pal,
            mode: effective_config.resolved_dither_mode(),
            run_priority: effective_run_priority,
            dither_strength: tuning.dither_strength,
            prev_indices: None,
            precomputed_labs: Some(&labs),
        };
        dispatch_call!($mode, $observer, dither, &dither_params);
        let mut indices = dither::dither_image($pixels, &dither_params, None, $stop).at().at_str("dither RGB")?;

        // 5b. Run optimization
        //   Best:     full Viterbi DP (optimal run extension, ~26ms)
        //   Balanced: fast run-extend post-pass (greedy bidirectional, ~1ms)
        //   Fast:     none (dither-level greedy run-bias only)
        let use_viterbi = matches!(effective_quality, Quality::Best);
        let run_lambda = if use_masking {
            $config
                .viterbi_lambda
                .unwrap_or(match effective_run_priority {
                    remap::RunPriority::Quality => 0.0,
                    remap::RunPriority::Balanced => 0.01,
                    remap::RunPriority::Compression => 0.02,
                })
                * tuning.viterbi_lambda_scale
        } else {
            $config.viterbi_lambda.unwrap_or(0.0)
        };
        if run_lambda > 0.0 {
            dispatch_call!($mode, $observer, refinement, run_lambda, use_viterbi);
            if use_viterbi {
                remap::viterbi_refine_with_labs(
                    $pixels,
                    &labs,
                    $width,
                    $height,
                    &weights,
                    &pal,
                    &mut indices,
                    run_lambda,
                    $stop,
                ).at().at_str("refine RGB scanlines with Viterbi")?;
            } else {
                remap::run_extend_refine_with_labs(
                    &labs,
                    $width,
                    $height,
                    &weights,
                    &pal,
                    &mut indices,
                    run_lambda,
                    $stop,
                ).at().at_str("extend RGB runs")?;
            }
        }

        // Phase boundary: decide cancellation after the dither/remap step.
        check_stop($stop).at_str("after RGB scanline processing")?;

        // 6. GIF frequency reorder (post-dither)
        let pal = if tuning.gif_frequency_reorder {
            palette::reorder_by_frequency(&pal, &mut indices)
        } else {
            pal
        };

        let measure = |indices: &[u8]| {
            metric::compute_rgb_from_labs(
                &labs, pal.entries_oklab(), indices, $width, $height, &weights, $stop,
            )
        };
        let mpe_result = if needs_metric {
            Some(measure(&indices).at().at_str("measure RGB quality")?)
        } else {
            None
        };
        check_quality_floor($config, mpe_result.as_ref()).at().at_str("check quantization quality floor")?;

        // 7. Joint deflate+quantization optimization
        #[cfg(feature = "joint")]
        let (indices, mpe_result) = if matches!(
            $config.output_format,
            OutputFormat::PngJoint | OutputFormat::PngMinSize
        ) {
            dispatch_call!($mode, $observer, joint, $config.joint_tolerance);
            let optimized = joint::optimize_rgb_with_labs(
                &labs,
                $width,
                $height,
                &weights,
                &pal,
                &indices,
                $config.joint_deflate_effort,
                $config.joint_tolerance,
                $stop,
            ).at().at_str("optimize RGB for DEFLATE")?;
            let mpe_result = if needs_metric && optimized != indices {
                Some(measure(&optimized).at().at_str("measure optimized RGB quality")?)
            } else {
                mpe_result
            };
            check_quality_floor($config, mpe_result.as_ref()).at().at_str("check optimized quality floor")?;
            (optimized, mpe_result)
        } else {
            (indices, mpe_result)
        };

        Ok(dispatch_result!(
            $mode,
            $observer,
            QuantizeResult {
                palette: pal,
                indices,
                mpe_result,
            }
        ))
        }
    };
}

macro_rules! quantize_rgba_body {
    ($mode:ident,$observer:ident,$pixels:ident,$width:ident,$height:ident,$config:ident,$transform:ident,$stop:ident, [$($signature:tt)*]) => {
        $($signature)* {
        validate_inputs($pixels.len(), $width, $height, $config).at().at_str("validate input")?;

        let (effective_config, tuning, needs_metric, quality_first) = resolve_config($config);
        let effective_quality = effective_config.quality;
        let effective_run_priority = effective_config.run_priority;
        dispatch_call!($mode, $observer, resolved, &effective_config, &tuning);
        let max_colors = $config.max_colors as usize;

        // Fast path: image already has ≤max_colors unique colors
        if let Some((exact_colors, has_transparent)) =
            histogram::detect_exact_palette_rgba($pixels, max_colors, $stop).at().at_str("detect exact RGBA palette")?
        {
            let rgb_colors: Vec<crate::packed::Rgb8> = exact_colors
                .iter()
                .map(|c| crate::packed::Rgb8::new(c.r, c.g, c.b))
                .collect();
            let centroids = simd::batch_oklab_with_transform(&rgb_colors, $transform);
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
                    $transform.clone(),
                )
            } else {
                palette::Palette::from_centroids_sorted_in(
                    centroids,
                    has_transparent,
                    tuning.sort_strategy,
                    $transform.clone(),
                )
            };
            let transparent_idx = pal.transparent_index().unwrap_or(0);
            let mut indices = dither::exact_remap_rgba(
                $pixels,
                &pal,
                transparent_idx,
                tuning.alpha_mode == AlphaMode::Full,
                $stop,
            )
            .at()
            .at_str("map exact RGBA palette")?;
            let pal = if tuning.gif_frequency_reorder {
                palette::reorder_by_frequency(&pal, &mut indices)
            } else {
                pal
            };
            let mpe_result = if needs_metric {
                if tuning.alpha_mode == AlphaMode::Binary
                    && exact_colors.iter().any(|c| c.a != 255)
                {
                    Some(metric::compute_mpe_rgba_with_transform_and_stop(
                        $pixels, pal.entries_rgba(), &indices, $width, $height, None, $transform, $stop,
                    ).at().at_str("measure binary alpha quality")?)
                } else {
                    Some(metric::MpeResult::zero($width, $height))
                }
            } else {
                None
            };
            dispatch_call!($mode, $observer, exact);
            check_quality_floor($config, mpe_result.as_ref()).at().at_str("check quantization quality floor")?;
            return Ok(dispatch_result!(
                $mode,
                $observer,
                QuantizeResult {
                    palette: pal,
                    indices,
                    mpe_result,
                }
            ));
        }

        let use_masking = matches!(effective_quality, Quality::Balanced | Quality::Best);
        let use_viterbi = matches!(effective_quality, Quality::Best);
        let kmeans_iters: usize = match effective_quality {
            Quality::Best => 8,
            Quality::Balanced => 2,
            Quality::Fast => 0,
        };

        dispatch_call!($mode, $observer, masking, use_masking, kmeans_iters);

        // Compute OKLab once from RGB channels — shared across masking, histogram, dither, viterbi, joint, k-means
        let labs = simd::batch_oklab_with_transform_and_stop($pixels, $transform, $stop).at()?;

        let weights = if use_masking {
            masking::compute_masking_weights_from_labs_with_stop(&labs, $width, $height, $stop).at().at_str("compute RGBA masking weights")?
        } else {
            vec![1.0f32; $pixels.len()]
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
                    histogram::build_histogram_alpha_from_labs($pixels, &labs, &pal_weights, $stop)
                        .at()
                        .at_str("build alpha histogram")?;
                let opaque_colors = if has_transparent {
                    max_colors.saturating_sub(1)
                } else {
                    max_colors
                };
                let mut centroids =
                    median_cut::wu_quantize_alpha(hist, opaque_colors, true, $stop)
                        .at()
                        .at_str("split and refine alpha palette")?;
                if kmeans_iters > 0 {
                    let samples = macqueen_samples($config, effective_quality);
                    centroids = median_cut::refine_macqueen_alpha_from_labs(
                        centroids,
                        $pixels,
                        &labs,
                        &pal_weights,
                        samples,
                        $stop,
                    )
                    .at()
                    .at_str("refine alpha palette")?;
                }
                check_stop($stop).at_str("after alpha palette refinement")?;
                palette::Palette::from_centroids_alpha_in(
                    centroids,
                    has_transparent,
                    tuning.sort_strategy,
                    $transform.clone(),
                )
            } else {
                let (hist, has_transparent) =
                    histogram::build_histogram_alpha_from_labs($pixels, &labs, &weights, $stop)
                        .at()
                        .at_str("build alpha histogram")?;
                let opaque_colors = if has_transparent {
                    max_colors.saturating_sub(1)
                } else {
                    max_colors
                };
                let mut centroids =
                    median_cut::wu_quantize_alpha(hist, opaque_colors, true, $stop)
                        .at()
                        .at_str("split and refine alpha palette")?;

                if kmeans_iters > 0 {
                    centroids = median_cut::refine_against_pixels_alpha_from_labs(
                        centroids,
                        $pixels,
                        &labs,
                        &weights,
                        kmeans_iters,
                        $config.kmeans_sample_cap,
                        $stop,
                    )
                    .at()
                    .at_str("refine alpha palette")?;
                }

                // Phase boundary: decide cancellation after the k-means refine step.
                check_stop($stop).at_str("after alpha palette refinement")?;

                palette::Palette::from_centroids_alpha_in(
                    centroids,
                    has_transparent,
                    tuning.sort_strategy,
                    $transform.clone(),
                )
            };

            let viterbi_lambda = if use_masking {
                $config
                    .viterbi_lambda
                    .unwrap_or(match effective_run_priority {
                        remap::RunPriority::Quality => 0.0,
                        remap::RunPriority::Balanced => 0.01,
                        remap::RunPriority::Compression => 0.02,
                    })
                    * tuning.viterbi_lambda_scale
            } else {
                $config.viterbi_lambda.unwrap_or(0.0)
            };
            let dither_params = dither::DitherParams {
                $width,
                $height,
                weights: &weights,
                palette: &pal,
                mode: effective_config.resolved_dither_mode(),
                run_priority: effective_run_priority,
                dither_strength: tuning.dither_strength,
                prev_indices: None,
                precomputed_labs: Some(&labs),
            };
            dispatch_call!($mode, $observer, dither, &dither_params);
            let mut indices = dither::dither_image_rgba_alpha($pixels, &dither_params, None, $stop).at().at_str("dither with alpha diffusion")?;

            if viterbi_lambda > 0.0 {
                dispatch_call!($mode, $observer, refinement, viterbi_lambda, use_viterbi);
                if use_viterbi {
                    remap::viterbi_refine_rgba_with_labs(
                        $pixels,
                        &labs,
                        $width,
                        $height,
                        &weights,
                        &pal,
                        &mut indices,
                        viterbi_lambda,
                        $stop,
                    ).at().at_str("refine RGBA scanlines with Viterbi")?;
                } else {
                    remap::run_extend_refine_rgba_with_labs(
                        $pixels,
                        &labs,
                        $width,
                        $height,
                        &weights,
                        &pal,
                        &mut indices,
                        viterbi_lambda,
                        $stop,
                    ).at().at_str("extend RGBA runs")?;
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
                let (hist, has_transparent) =
                    histogram::build_histogram_rgba_from_labs_with_stop(
                        $pixels,
                        &labs,
                        &pal_weights,
                        $stop,
                    )
                    .at()
                    .at_str("build RGBA histogram")?;
                let opaque_colors = if has_transparent {
                    max_colors.saturating_sub(1)
                } else {
                    max_colors
                };
                let mut centroids =
                    median_cut::wu_quantize_with_stop(hist, opaque_colors, true, $stop)
                        .at()
                        .at_str("split and refine RGBA palette")?;
                if kmeans_iters > 0 {
                    let samples = macqueen_samples($config, effective_quality);
                    centroids = median_cut::refine_macqueen_rgba_from_labs(
                        centroids,
                        $pixels,
                        &labs,
                        &pal_weights,
                        samples,
                        $stop,
                    )
                    .at()
                    .at_str("refine RGBA palette")?;
                }
                check_stop($stop).at_str("after RGBA palette refinement")?;
                let mut pal = palette::Palette::from_centroids_sorted_in(
                    centroids,
                    has_transparent,
                    tuning.sort_strategy,
                    $transform.clone(),
                );
                pal.build_nn_cache();
                pal
            } else {
                let (hist, has_transparent) =
                    histogram::build_histogram_rgba_from_labs_with_stop(
                        $pixels, &labs, &weights, $stop,
                    )
                    .at()
                    .at_str("build RGBA histogram")?;
                let opaque_colors = if has_transparent {
                    max_colors.saturating_sub(1)
                } else {
                    max_colors
                };
                let mut centroids =
                    median_cut::farthest_point_quantize(hist, opaque_colors, $stop)
                        .at()
                        .at_str("seed and refine palette")?;

                if kmeans_iters > 0 {
                    centroids = median_cut::refine_against_pixels_rgba_from_labs_in(
                        centroids,
                        $pixels,
                        &labs,
                        &weights,
                        kmeans_iters,
                        $config.kmeans_sample_cap,
                        $transform,
                        $stop,
                    )
                    .at()
                    .at_str("refine RGBA palette")?;
                }

                // Phase boundary: decide cancellation after the k-means refine step.
                check_stop($stop).at_str("after RGBA palette refinement")?;

                let mut pal = palette::Palette::from_centroids_sorted_in(
                    centroids,
                    has_transparent,
                    tuning.sort_strategy,
                    $transform.clone(),
                );
                pal.build_nn_cache();
                pal
            };

            let viterbi_lambda = if use_masking {
                $config
                    .viterbi_lambda
                    .unwrap_or(match effective_run_priority {
                        remap::RunPriority::Quality => 0.0,
                        remap::RunPriority::Balanced => 0.01,
                        remap::RunPriority::Compression => 0.02,
                    })
                    * tuning.viterbi_lambda_scale
            } else {
                $config.viterbi_lambda.unwrap_or(0.0)
            };
            let dither_params = dither::DitherParams {
                $width,
                $height,
                weights: &weights,
                palette: &pal,
                mode: effective_config.resolved_dither_mode(),
                run_priority: effective_run_priority,
                dither_strength: tuning.dither_strength,
                prev_indices: None,
                precomputed_labs: Some(&labs),
            };
            dispatch_call!($mode, $observer, dither, &dither_params);
            let mut indices = dither::dither_image_rgba($pixels, &dither_params, None, $stop).at().at_str("dither RGBA")?;

            if viterbi_lambda > 0.0 {
                dispatch_call!($mode, $observer, refinement, viterbi_lambda, use_viterbi);
                if use_viterbi {
                    remap::viterbi_refine_rgba_with_labs(
                        $pixels,
                        &labs,
                        $width,
                        $height,
                        &weights,
                        &pal,
                        &mut indices,
                        viterbi_lambda,
                        $stop,
                    ).at().at_str("refine RGBA scanlines with Viterbi")?;
                } else {
                    remap::run_extend_refine_rgba_with_labs(
                        $pixels,
                        &labs,
                        $width,
                        $height,
                        &weights,
                        &pal,
                        &mut indices,
                        viterbi_lambda,
                        $stop,
                    ).at().at_str("extend RGBA runs")?;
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
                $pixels, pal.entries_rgba(), indices, $width, $height, None, $transform, $stop,
            )
        };
        let mpe_result = if needs_metric {
            Some(measure(&indices).at().at_str("measure RGBA quality")?)
        } else {
            None
        };

        check_stop($stop).at_str("after RGBA scanline processing and quality measurement")?;
        check_quality_floor($config, mpe_result.as_ref()).at().at_str("check quantization quality floor")?;

        // Joint deflate+quantization optimization
        #[cfg(feature = "joint")]
        let (indices, mpe_result) = if matches!(
            $config.output_format,
            OutputFormat::PngJoint | OutputFormat::PngMinSize
        ) {
            dispatch_call!($mode, $observer, joint, $config.joint_tolerance);
            let optimized = joint::optimize_rgba_with_labs(
                $pixels,
                &labs,
                $width,
                $height,
                &weights,
                &pal,
                &indices,
                $config.joint_deflate_effort,
                $config.joint_tolerance,
                $stop,
            ).at().at_str("optimize RGBA for DEFLATE")?;
            let mpe_result = if needs_metric && optimized != indices {
                Some(measure(&optimized).at().at_str("measure optimized RGBA quality")?)
            } else {
                mpe_result
            };
            check_quality_floor($config, mpe_result.as_ref()).at().at_str("check optimized quality floor")?;
            (optimized, mpe_result)
        } else {
            (indices, mpe_result)
        };

        Ok(dispatch_result!(
            $mode,
            $observer,
            QuantizeResult {
                palette: pal,
                indices,
                mpe_result,
            }
        ))
        }
    };
}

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
        remap_rgb_impl(&self.palette, pixels, width, height, config, None, stop)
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
        remap_rgba_impl(&self.palette, pixels, width, height, config, None, stop)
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

/// Compression tier: combination of knobs that trade quality for compression.
///
/// Higher tiers = more aggressive compression, lower quality.
/// Calibrated thresholds based on MPE → SSIM2 lookup table measurements.
#[derive(Debug, Clone, Copy)]
struct CompressionTier {
    quality: Quality,
    run_priority: remap::RunPriority,
    /// Multiplied against format-default dither strength.
    dither_strength_mult: f32,
}

const COMPRESSION_TIERS: [CompressionTier; 5] = [
    // Tier 0: Maximum quality, no run optimization
    CompressionTier {
        quality: Quality::Best,
        run_priority: remap::RunPriority::Quality,
        dither_strength_mult: 1.0,
    },
    // Tier 1: Default Best settings
    CompressionTier {
        quality: Quality::Best,
        run_priority: remap::RunPriority::Balanced,
        dither_strength_mult: 1.0,
    },
    // Tier 2: Aggressive run optimization
    CompressionTier {
        quality: Quality::Best,
        run_priority: remap::RunPriority::Compression,
        dither_strength_mult: 1.0,
    },
    // Tier 3: Balanced quality + aggressive runs + reduced dither
    CompressionTier {
        quality: Quality::Balanced,
        run_priority: remap::RunPriority::Compression,
        dither_strength_mult: 0.8,
    },
    // Tier 4: Maximum compression
    CompressionTier {
        quality: Quality::Fast,
        run_priority: remap::RunPriority::Compression,
        dither_strength_mult: 0.6,
    },
];

/// Select a compression tier based on target SSIM2 score.
///
/// Uses conservative thresholds with safety margin so the resulting
/// quality stays above the target. Each tier step costs roughly 3–8
/// SSIM2 points based on calibration data.
fn select_compression_tier(target_ssim2: f32) -> &'static CompressionTier {
    // Conservative thresholds — tier is selected only if target allows
    // enough headroom. Based on MPE→SSIM2 calibration:
    //   Tier 0→1 costs ~2–4 SSIM2 points (run bias only)
    //   Tier 1→2 costs ~3–5 SSIM2 points (aggressive runs)
    //   Tier 2→3 costs ~5–8 SSIM2 points (fewer k-means iters)
    //   Tier 3→4 costs ~8–12 SSIM2 points (no masking)
    if target_ssim2 > 90.0 {
        &COMPRESSION_TIERS[0] // Can't afford any quality loss
    } else if target_ssim2 > 82.0 {
        &COMPRESSION_TIERS[1] // Default balanced runs
    } else if target_ssim2 > 74.0 {
        &COMPRESSION_TIERS[2] // Aggressive runs
    } else if target_ssim2 > 60.0 {
        &COMPRESSION_TIERS[3] // Balanced quality + compression
    } else {
        &COMPRESSION_TIERS[4] // Maximum compression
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

quantize_body!(plain,unused,pixels,width,height,config,transform,stop, [
fn quantize_packed(
    pixels: &[crate::packed::Rgb8],
    width: usize,
    height: usize,
    config: &QuantizeConfig,
    transform: &color_space::ColorTransform,
    stop: &dyn enough::Stop,
) -> Result<QuantizeResult>
]);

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
quantize_body!(capture,report,pixels,width,height,config,transform,stop, [
fn quantize_impl<S: dispatch::Sink>(
    pixels: &[crate::packed::Rgb8],
    width: usize,
    height: usize,
    config: &QuantizeConfig,
    transform: &color_space::ColorTransform,
    stop: &dyn enough::Stop,
    report: &mut S,
) -> Result<QuantizeResult>
]);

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

quantize_rgba_body!(plain,unused,pixels,width,height,config,transform,stop, [
fn quantize_rgba_packed(
    pixels: &[crate::packed::Rgba8],
    width: usize,
    height: usize,
    config: &QuantizeConfig,
    transform: &color_space::ColorTransform,
    stop: &dyn enough::Stop,
) -> Result<QuantizeResult>
]);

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
quantize_rgba_body!(capture,report,pixels,width,height,config,transform,stop, [
fn quantize_rgba_impl<S: dispatch::Sink>(
    pixels: &[crate::packed::Rgba8],
    width: usize,
    height: usize,
    config: &QuantizeConfig,
    transform: &color_space::ColorTransform,
    stop: &dyn enough::Stop,
    report: &mut S,
) -> Result<QuantizeResult>
]);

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

fn build_palette_core(
    frames: &[impl Raster<crate::packed::Rgb8>],
    config: &QuantizeConfig,
    transform: &color_space::ColorTransform,
    stop: &dyn enough::Stop,
) -> Result<QuantizeResult> {
    let total = validate_palette_frames(frames, config)
        .at()
        .at_str("validate shared palette frames")?;

    let tuning = QuantizeTuning::from_config(config);
    let max_colors = config.max_colors as usize;

    // Fast path: all frames combined have ≤max_colors unique colors
    let all_exact = detect_exact_palette_multi_rgb(frames, max_colors, stop).at()?;
    if let Some(exact_colors) = all_exact {
        let centroids = simd::batch_oklab_with_transform(&exact_colors, transform);
        let mut pal = palette::Palette::from_centroids_sorted_in(
            centroids,
            false,
            tuning.sort_strategy,
            transform.clone(),
        );
        pal.build_nn_cache();
        return Ok(QuantizeResult {
            palette: pal,
            indices: Vec::new(),
            mpe_result: None,
        });
    }

    let use_masking = matches!(config.quality, Quality::Balanced | Quality::Best);
    let kmeans_iters: usize = match config.quality {
        Quality::Best => 8,
        Quality::Balanced => 2,
        Quality::Fast => 0,
    };
    let quality_first =
        config.optimize_for == OptimizeFor::Quality && config.target_ssim2.is_none();

    // Build merged histogram from all frames
    let mut merged_hist: Vec<(oklab::OKLab, f32)> = Vec::new();
    let retained = if kmeans_iters > 0 { total } else { 0 };
    let mut all_pixels = Vec::with_capacity(if quality_first { 0 } else { retained });
    let mut all_labs = Vec::with_capacity(retained);
    let mut all_weights = Vec::with_capacity(retained);

    for frame in frames {
        check_stop(stop)?;
        if quality_first || kmeans_iters == 0 {
            all_pixels.clear();
            all_pixels.reserve(frame.width() * frame.height());
        }
        let start = all_pixels.len();
        append_frame(&mut all_pixels, frame, stop).at()?;
        let pixels = &all_pixels[start..];
        let w = frame.width();
        let h = frame.height();

        let labs = simd::batch_oklab_with_transform_and_stop(pixels, transform, stop).at()?;
        let weights = if use_masking {
            let aq =
                masking::compute_masking_weights_from_labs_with_stop(&labs, w, h, stop).at()?;
            if quality_first {
                gentle_aq_weights(&aq)
            } else {
                aq
            }
        } else {
            vec![1.0f32; pixels.len()]
        };

        let (hist, _) =
            histogram::build_histogram_from_labs_with_stop(&labs, &weights, max_colors, stop)
                .at()?;
        merged_hist.extend_from_slice(&hist);

        if kmeans_iters > 0 {
            append_samples(&mut all_labs, &labs, stop).at()?;
            append_samples(&mut all_weights, &weights, stop).at()?;
        }
    }

    let mut pal = if quality_first {
        let mut centroids =
            median_cut::wu_quantize_with_stop(merged_hist, max_colors, true, stop).at()?;
        if kmeans_iters > 0 {
            let samples = macqueen_samples(config, config.quality);
            centroids = median_cut::refine_macqueen_from_labs(
                centroids,
                &all_labs,
                &all_weights,
                samples,
                stop,
            )
            .at()?;
        }
        palette::Palette::from_centroids_sorted_in(
            centroids,
            false,
            tuning.sort_strategy,
            transform.clone(),
        )
    } else {
        // Farthest-point seeding on merged histogram
        let mut centroids =
            median_cut::farthest_point_quantize(merged_hist, max_colors, stop).at()?;

        // K-means refinement against all pixels (reusing precomputed OKLab)
        if kmeans_iters > 0 {
            centroids = median_cut::refine_against_pixels_from_labs_in(
                centroids,
                &all_pixels,
                &all_labs,
                &all_weights,
                kmeans_iters,
                config.kmeans_sample_cap,
                transform,
                stop,
            )
            .at()?;
        }

        palette::Palette::from_centroids_sorted_in(
            centroids,
            false,
            tuning.sort_strategy,
            transform.clone(),
        )
    };
    pal.build_nn_cache();

    // Releasing the combined buffers can take longer than a conversion batch.
    check_stop(stop)?;
    drop(all_labs);
    check_stop(stop)?;
    drop(all_pixels);
    drop(all_weights);
    check_stop(stop)?;

    Ok(QuantizeResult {
        palette: pal,
        indices: Vec::new(),
        mpe_result: None,
    })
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

fn build_palette_rgba_core(
    frames: &[impl Raster<crate::packed::Rgba8>],
    config: &QuantizeConfig,
    transform: &color_space::ColorTransform,
    stop: &dyn enough::Stop,
) -> Result<QuantizeResult> {
    let total = validate_palette_frames(frames, config)
        .at()
        .at_str("validate shared palette frames")?;

    let tuning = QuantizeTuning::from_config(config);
    let max_colors = config.max_colors as usize;

    // Fast path: all frames combined have ≤max_colors unique colors
    let all_exact = detect_exact_palette_multi_rgba(frames, max_colors, stop).at()?;
    if let Some((exact_colors, has_transparent)) = all_exact {
        if tuning.alpha_mode == AlphaMode::Full {
            let rgb_colors: Vec<crate::packed::Rgb8> = exact_colors
                .iter()
                .map(|c| crate::packed::Rgb8::new(c.r, c.g, c.b))
                .collect();
            let labs = simd::batch_oklab_with_transform(&rgb_colors, transform);
            let centroids: Vec<oklab::OKLabA> = labs
                .into_iter()
                .zip(exact_colors.iter())
                .map(|(lab, c)| lab.with_alpha(c.a as f32 / 255.0))
                .collect();
            let mut pal = palette::Palette::from_centroids_alpha_in(
                centroids,
                has_transparent,
                tuning.sort_strategy,
                transform.clone(),
            );
            pal.build_nn_cache();
            return Ok(QuantizeResult {
                palette: pal,
                indices: Vec::new(),
                mpe_result: None,
            });
        } else {
            let rgb_colors: Vec<crate::packed::Rgb8> = exact_colors
                .iter()
                .map(|c| crate::packed::Rgb8::new(c.r, c.g, c.b))
                .collect();
            let centroids = simd::batch_oklab_with_transform(&rgb_colors, transform);
            let mut pal = palette::Palette::from_centroids_sorted_in(
                centroids,
                has_transparent,
                tuning.sort_strategy,
                transform.clone(),
            );
            pal.build_nn_cache();
            return Ok(QuantizeResult {
                palette: pal,
                indices: Vec::new(),
                mpe_result: None,
            });
        }
    }

    let use_masking = matches!(config.quality, Quality::Balanced | Quality::Best);
    let kmeans_iters: usize = match config.quality {
        Quality::Best => 8,
        Quality::Balanced => 2,
        Quality::Fast => 0,
    };
    let quality_first =
        config.optimize_for == OptimizeFor::Quality && config.target_ssim2.is_none();

    let mut all_pixels = Vec::with_capacity(total);
    let mut all_labs = Vec::with_capacity(total);
    let mut all_weights = Vec::with_capacity(total);

    // Collect pixels and weights from all frames (masking is per-frame/spatial)
    for frame in frames {
        check_stop(stop)?;
        let start = all_pixels.len();
        append_frame(&mut all_pixels, frame, stop).at()?;
        let pixels = &all_pixels[start..];
        let w = frame.width();
        let h = frame.height();

        let labs = simd::batch_oklab_with_transform_and_stop(pixels, transform, stop).at()?;
        let weights = if use_masking {
            let aq =
                masking::compute_masking_weights_from_labs_with_stop(&labs, w, h, stop).at()?;
            if quality_first {
                gentle_aq_weights(&aq)
            } else {
                aq
            }
        } else {
            vec![1.0f32; pixels.len()]
        };

        append_samples(&mut all_labs, &labs, stop).at()?;
        append_samples(&mut all_weights, &weights, stop).at()?;
    }

    let pal = if tuning.alpha_mode == AlphaMode::Full {
        // Full alpha: 4D OKLabA histogram and median cut
        let (merged_hist, has_transparent) =
            histogram::build_histogram_alpha_from_labs(&all_pixels, &all_labs, &all_weights, stop)
                .at()?;
        let colors = max_colors - usize::from(has_transparent);
        let mut centroids = median_cut::wu_quantize_alpha(merged_hist, colors, true, stop).at()?;

        if kmeans_iters > 0 {
            if quality_first {
                let samples = macqueen_samples(config, config.quality);
                centroids = median_cut::refine_macqueen_alpha_from_labs(
                    centroids,
                    &all_pixels,
                    &all_labs,
                    &all_weights,
                    samples,
                    stop,
                )
                .at()?;
            } else {
                centroids = median_cut::refine_against_pixels_alpha_from_labs(
                    centroids,
                    &all_pixels,
                    &all_labs,
                    &all_weights,
                    kmeans_iters,
                    config.kmeans_sample_cap,
                    stop,
                )
                .at()?;
            }
        }

        let mut p = palette::Palette::from_centroids_alpha_in(
            centroids,
            has_transparent,
            tuning.sort_strategy,
            transform.clone(),
        );
        p.build_nn_cache();
        p
    } else {
        // Binary alpha: 3D OKLab histogram, transparent pixels excluded
        let (merged_hist, has_transparent) = histogram::build_histogram_rgba_from_labs_with_stop(
            &all_pixels,
            &all_labs,
            &all_weights,
            stop,
        )
        .at()?;

        let opaque_colors = if has_transparent {
            max_colors.saturating_sub(1)
        } else {
            max_colors
        };

        let mut p = if quality_first {
            let mut centroids =
                median_cut::wu_quantize_with_stop(merged_hist, opaque_colors, true, stop).at()?;
            if kmeans_iters > 0 {
                let samples = macqueen_samples(config, config.quality);
                centroids = median_cut::refine_macqueen_rgba_from_labs(
                    centroids,
                    &all_pixels,
                    &all_labs,
                    &all_weights,
                    samples,
                    stop,
                )
                .at()?;
            }
            palette::Palette::from_centroids_sorted_in(
                centroids,
                has_transparent,
                tuning.sort_strategy,
                transform.clone(),
            )
        } else {
            let mut centroids =
                median_cut::farthest_point_quantize(merged_hist, opaque_colors, stop).at()?;

            if kmeans_iters > 0 {
                centroids = median_cut::refine_against_pixels_rgba_from_labs_in(
                    centroids,
                    &all_pixels,
                    &all_labs,
                    &all_weights,
                    kmeans_iters,
                    config.kmeans_sample_cap,
                    transform,
                    stop,
                )
                .at()?;
            }

            palette::Palette::from_centroids_sorted_in(
                centroids,
                has_transparent,
                tuning.sort_strategy,
                transform.clone(),
            )
        };
        p.build_nn_cache();
        p
    };

    // Releasing the combined buffers can take longer than a conversion batch.
    check_stop(stop)?;
    drop(all_labs);
    check_stop(stop)?;
    drop(all_pixels);
    drop(all_weights);
    check_stop(stop)?;

    Ok(QuantizeResult {
        palette: pal,
        indices: Vec::new(),
        mpe_result: None,
    })
}

// Reserve the validated total once. Growing these buffers between frames
// can otherwise copy the entire animation without a cancellation check.
fn append_samples<T: Copy>(dst: &mut Vec<T>, samples: &[T], stop: &dyn enough::Stop) -> Result<()> {
    if let Some(stop) = stop.live() {
        for chunk in samples.chunks(CANCEL_STRIDE) {
            check_stop(stop)?;
            dst.extend_from_slice(chunk);
        }
    } else {
        dst.extend_from_slice(samples);
    }
    Ok(())
}

fn append_frame<T: Copy + 'static>(
    dst: &mut Vec<T>,
    frame: &impl Raster<T>,
    stop: &dyn enough::Stop,
) -> Result<()> {
    let count = frame.width() * frame.height();
    if let Some(packed) = frame.packed() {
        return append_samples(dst, packed, stop).at();
    }

    // Skip row padding even when a batch spans many short rows.
    let mut pixels = frame.pixels();
    for start in (0..count).step_by(CANCEL_STRIDE) {
        check_stop(stop)?;
        dst.extend(pixels.by_ref().take((count - start).min(CANCEL_STRIDE)));
    }
    Ok(())
}

fn validate_palette_frames<T: Copy + 'static>(
    frames: &[impl Raster<T>],
    config: &QuantizeConfig,
) -> Result<usize> {
    if frames.is_empty() {
        return Err(at!(QuantizeError::ZeroDimension));
    }
    // The per-frame pixels are concatenated into one `all_pixels` buffer, so the
    // scratch allocations scale with the *total* across frames, not the largest
    // frame — cap the sum.
    let mut total_pixels = 0usize;
    for frame in frames {
        if frame.width() == 0 || frame.height() == 0 {
            return Err(at!(QuantizeError::ZeroDimension));
        }
        let frame_pixels = frame.width().checked_mul(frame.height()).ok_or_else(|| {
            at!(QuantizeError::DimensionOverflow {
                width: frame.width(),
                height: frame.height(),
            })
        })?;
        total_pixels = total_pixels.checked_add(frame_pixels).ok_or_else(|| {
            at!(QuantizeError::DimensionOverflow {
                width: frame.width(),
                height: frame.height(),
            })
        })?;
    }
    if config.max_colors < 2 || config.max_colors > 256 {
        return Err(at!(QuantizeError::InvalidMaxColors(config.max_colors)));
    }
    check_pixel_cap(total_pixels, config).at()?;

    for (index, frame) in frames.iter().enumerate() {
        frame.validate_layout(index)?;
    }
    Ok(total_pixels)
}

/// Internal: remap RGB pixels against an existing palette.
fn remap_rgb_impl(
    source_palette: &palette::Palette,
    pixels: &[crate::packed::Rgb8],
    width: usize,
    height: usize,
    config: &QuantizeConfig,
    prev_indices: Option<&[u8]>,
    stop: &dyn enough::Stop,
) -> Result<QuantizeResult> {
    if width == 0 || height == 0 {
        return Err(at!(QuantizeError::ZeroDimension));
    }
    let expected = width
        .checked_mul(height)
        .ok_or_else(|| at!(QuantizeError::DimensionOverflow { width, height }))?;
    // Checked on the declared dimensions, before the buffer-length check: an
    // out-of-policy frame size is rejected without reasoning about a buffer
    // that large in the first place.
    check_pixel_cap(expected, config).at()?;
    if pixels.len() != expected {
        return Err(at!(QuantizeError::DimensionMismatch {
            len: pixels.len(),
            width,
            height,
        }));
    }
    if let Some(prev) = prev_indices {
        validate_prev_indices(prev, expected, source_palette.len()).at()?;
    }

    validate_quality_settings(config).at()?;
    check_stop(stop)?;
    // A transparent-only palette has no valid seed for color search.
    // Reject visible input instead of indexing beyond its sole entry or
    // silently replacing visible pixels with transparency.
    if source_palette
        .entries_rgba()
        .iter()
        .all(|entry| entry[3] == 0)
    {
        return Err(at!(QuantizeError::NoVisibleColors));
    }

    let (effective_config, tuning, needs_metric, quality_first) = resolve_config(config);
    let effective_quality = effective_config.quality;
    let effective_run_priority = effective_config.run_priority;

    let mut pal = source_palette.clone();
    if !pal.has_nn_cache() {
        pal.build_nn_cache();
    }

    let use_masking = matches!(effective_quality, Quality::Balanced | Quality::Best);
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

    // Compute OKLab once — shared across masking, dither, viterbi
    let labs = simd::batch_oklab_with_transform_and_stop(pixels, pal.transform(), stop).at()?;

    let need_weights = !(quality_first
        && !needs_metric
        && matches!(
            effective_config.resolved_dither_mode(),
            dither::DitherMode::FloydSteinberg | dither::DitherMode::FloydSteinbergIgn
        )
        && run_lambda == 0.0);
    let weights = if need_weights {
        if use_masking {
            masking::compute_masking_weights_from_labs_with_stop(&labs, width, height, stop).at()?
        } else {
            vec![1.0f32; pixels.len()]
        }
    } else {
        Vec::new()
    };

    let dither_params = dither::DitherParams {
        width,
        height,
        weights: &weights,
        palette: &pal,
        mode: effective_config.resolved_dither_mode(),
        run_priority: effective_run_priority,
        dither_strength: tuning.dither_strength,
        prev_indices,
        precomputed_labs: Some(&labs),
    };
    let mut indices = dither::dither_image(pixels, &dither_params, None, stop).at()?;

    if run_lambda > 0.0 {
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
            .at()?;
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
            .at()?;
        }
    }

    // Compute MPE quality metric if requested
    let mpe_result = if needs_metric {
        #[cfg(feature = "color-spaces")]
        let non_srgb = !pal.transform().is_srgb();
        #[cfg(not(feature = "color-spaces"))]
        let non_srgb = false;

        if non_srgb {
            let mpe_weights;
            let w_slice: &[f32] = if use_masking {
                &weights
            } else {
                mpe_weights = masking::compute_masking_weights_from_labs_with_stop(
                    &labs, width, height, stop,
                )
                .at()?;
                &mpe_weights
            };
            Some(
                metric::compute_rgb_from_labs(
                    &labs,
                    pal.entries_oklab(),
                    &indices,
                    width,
                    height,
                    w_slice,
                    stop,
                )
                .at()
                .at_str("measure RGB remap quality")?,
            )
        } else {
            Some(
                metric::compute_mpe_with_stop(
                    pixels,
                    pal.entries(),
                    &indices,
                    width,
                    height,
                    if use_masking { Some(&weights) } else { None },
                    stop,
                )
                .at()
                .at_str("measure RGB remap quality")?,
            )
        }
    } else {
        None
    };

    check_stop(stop)?;

    check_quality_floor(config, mpe_result.as_ref())
        .at()
        .at_str("check remap quality floor")?;

    Ok(QuantizeResult {
        palette: pal,
        indices,
        mpe_result,
    })
}

/// Internal: remap RGBA pixels against an existing palette.
fn remap_rgba_impl(
    source_palette: &palette::Palette,
    pixels: &[crate::packed::Rgba8],
    width: usize,
    height: usize,
    config: &QuantizeConfig,
    prev_indices: Option<&[u8]>,
    stop: &dyn enough::Stop,
) -> Result<QuantizeResult> {
    if width == 0 || height == 0 {
        return Err(at!(QuantizeError::ZeroDimension));
    }
    let expected = width
        .checked_mul(height)
        .ok_or_else(|| at!(QuantizeError::DimensionOverflow { width, height }))?;
    // Checked on the declared dimensions, before the buffer-length check: an
    // out-of-policy frame size is rejected without reasoning about a buffer
    // that large in the first place.
    check_pixel_cap(expected, config).at()?;
    if pixels.len() != expected {
        return Err(at!(QuantizeError::DimensionMismatch {
            len: pixels.len(),
            width,
            height,
        }));
    }
    if let Some(prev) = prev_indices {
        validate_prev_indices(prev, expected, source_palette.len()).at()?;
    }

    validate_quality_settings(config).at()?;
    check_stop(stop)?;
    let unsupported_alpha = if source_palette.transparent_index().is_none() {
        Some((false, QuantizeError::NoTransparentColor))
    } else if source_palette.len() == 1 {
        Some((true, QuantizeError::NoVisibleColors))
    } else {
        None
    };
    if let Some((visible, error)) = unsupported_alpha {
        for chunk in pixels.chunks(CANCEL_STRIDE) {
            if chunk.iter().any(|p| (p.a != 0) == visible) {
                return Err(at!(error));
            }
            check_stop(stop)?;
        }
    }

    let (effective_config, tuning, needs_metric, quality_first) = resolve_config(config);
    let effective_quality = effective_config.quality;
    let effective_run_priority = effective_config.run_priority;

    let mut pal = source_palette.clone();
    if !pal.has_nn_cache() {
        pal.build_nn_cache();
    }

    let use_masking = matches!(effective_quality, Quality::Balanced | Quality::Best);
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

    // Compute OKLab once from RGB channels — shared across masking, dither, viterbi
    let labs = simd::batch_oklab_with_transform_and_stop(pixels, pal.transform(), stop).at()?;

    let need_weights = !(quality_first
        && !needs_metric
        && matches!(
            effective_config.resolved_dither_mode(),
            dither::DitherMode::FloydSteinberg | dither::DitherMode::FloydSteinbergIgn
        )
        && run_lambda == 0.0);
    let weights = if need_weights {
        if use_masking {
            masking::compute_masking_weights_from_labs_with_stop(&labs, width, height, stop).at()?
        } else {
            vec![1.0f32; pixels.len()]
        }
    } else {
        Vec::new()
    };

    // Detect alpha mode from the palette: if any entry has alpha between 1-254,
    // the palette was built with full alpha quantization.
    let has_full_alpha = pal.entries_rgba().iter().any(|e| e[3] > 0 && e[3] < 255);

    let dither_params = dither::DitherParams {
        width,
        height,
        weights: &weights,
        palette: &pal,
        mode: effective_config.resolved_dither_mode(),
        run_priority: effective_run_priority,
        dither_strength: tuning.dither_strength,
        prev_indices,
        precomputed_labs: Some(&labs),
    };
    let mut indices = if has_full_alpha {
        dither::dither_image_rgba_alpha(pixels, &dither_params, None, stop).at()?
    } else {
        dither::dither_image_rgba(pixels, &dither_params, None, stop).at()?
    };

    if run_lambda > 0.0 {
        if use_viterbi {
            remap::viterbi_refine_rgba_with_labs(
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
            .at()?;
        } else {
            remap::run_extend_refine_rgba_with_labs(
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
            .at()?;
        }
    }

    // Compute MPE quality metric if requested
    let mpe_result = if needs_metric {
        Some(
            metric::compute_mpe_rgba_with_transform_and_stop(
                pixels,
                pal.entries_rgba(),
                &indices,
                width,
                height,
                None,
                pal.transform(),
                stop,
            )
            .at()
            .at_str("measure RGBA remap quality")?,
        )
    } else {
        None
    };

    check_stop(stop)?;

    check_quality_floor(config, mpe_result.as_ref())
        .at()
        .at_str("check remap quality floor")?;

    Ok(QuantizeResult {
        palette: pal,
        indices,
        mpe_result,
    })
}

/// Detect if all RGB frames combined have ≤max_colors unique colors.
fn detect_exact_palette_multi_rgb(
    frames: &[impl Raster<crate::packed::Rgb8>],
    max_colors: usize,
    stop: &dyn enough::Stop,
) -> Result<Option<Vec<crate::packed::Rgb8>>> {
    let mut seen = alloc::collections::BTreeSet::new();
    for frame in frames {
        let mut pixels = frame.pixels();
        let count = frame.width() * frame.height();
        for start in (0..count).step_by(CANCEL_STRIDE) {
            check_stop(stop)?;
            for p in pixels.by_ref().take((count - start).min(CANCEL_STRIDE)) {
                let key = (p.r as u32) << 16 | (p.g as u32) << 8 | p.b as u32;
                seen.insert(key);
                if seen.len() > max_colors {
                    return Ok(None);
                }
            }
        }
    }
    Ok(Some(
        seen.into_iter()
            .map(|k| crate::packed::Rgb8 {
                r: (k >> 16) as u8,
                g: (k >> 8) as u8,
                b: k as u8,
            })
            .collect(),
    ))
}

/// Detect if all RGBA frames combined have ≤max_colors unique opaque colors.
/// Returns the palette and whether any fully-transparent pixels exist.
fn detect_exact_palette_multi_rgba(
    frames: &[impl Raster<crate::packed::Rgba8>],
    max_colors: usize,
    stop: &dyn enough::Stop,
) -> Result<Option<histogram::RgbaExactPalette>> {
    let mut seen = alloc::collections::BTreeSet::new();
    let mut has_transparent = false;
    for frame in frames {
        let mut pixels = frame.pixels();
        let count = frame.width() * frame.height();
        for start in (0..count).step_by(CANCEL_STRIDE) {
            check_stop(stop)?;
            for p in pixels.by_ref().take((count - start).min(CANCEL_STRIDE)) {
                if p.a == 0 {
                    has_transparent = true;
                    if seen.len() + 1 > max_colors {
                        return Ok(None);
                    }
                    continue;
                }
                let key = (p.r as u32) << 24 | (p.g as u32) << 16 | (p.b as u32) << 8 | p.a as u32;
                seen.insert(key);
                if seen.len() + usize::from(has_transparent) > max_colors {
                    return Ok(None);
                }
            }
        }
    }
    let colors = seen
        .into_iter()
        .map(|k| crate::packed::Rgba8 {
            r: (k >> 24) as u8,
            g: (k >> 16) as u8,
            b: (k >> 8) as u8,
            a: k as u8,
        })
        .collect();
    Ok(Some((colors, has_transparent)))
}

/// Validate a caller-supplied `prev_indices` buffer used by the temporal-clamping
/// remap APIs (`remap_with_prev` / `remap_rgba_with_prev`).
///
/// The buffer must be exactly `expected_len` (full-frame) and every entry must
/// be a valid index into a palette of size `palette_len`. Returning `Err` here
/// prevents downstream slice-OOB panics in the dither path.
fn validate_prev_indices(prev: &[u8], expected_len: usize, palette_len: usize) -> Result<()> {
    if prev.len() != expected_len {
        return Err(at!(QuantizeError::DimensionMismatch {
            len: prev.len(),
            width: expected_len,
            height: 1,
        }));
    }
    if let Some(&bad) = prev.iter().find(|&&i| (i as usize) >= palette_len) {
        return Err(at!(QuantizeError::InvalidIndex {
            index: bad as u32,
            palette_len,
        }));
    }
    Ok(())
}

fn validate_inputs(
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

fn validate_quality_settings(config: &QuantizeConfig) -> Result<()> {
    if let Some(value) = config.target_ssim2
        && !value.is_finite()
    {
        return Err(at!(QuantizeError::InvalidQualityScore {
            setting: "target_ssim2",
            value
        }));
    }
    if let Some(value) = config.min_ssim2
        && !value.is_finite()
    {
        return Err(at!(QuantizeError::InvalidQualityScore {
            setting: "min_ssim2",
            value
        }));
    }
    Ok(())
}

fn check_quality_floor(config: &QuantizeConfig, metric: Option<&metric::MpeResult>) -> Result<()> {
    if let Some(min_ssim2) = config.min_ssim2 {
        let achieved_ssim2 = metric.map_or(100.0, |result| result.ssimulacra2_estimate);
        if achieved_ssim2 < min_ssim2 {
            return Err(at!(QuantizeError::QualityNotMet {
                min_ssim2,
                achieved_ssim2
            }));
        }
    }
    Ok(())
}

/// Cap total pixels to bound the secondary full-image scratch allocations
/// (OKLab, masking-weight, histogram and dither buffers — 12-16 B/px on top of
/// the caller's own buffer) that every entry point sizes straight from the
/// input dimensions.
///
/// Applies to `quantize`, `remap` and `build_palette` alike: each one allocates
/// that scratch, so capping only `quantize` would leave the other two open to
/// the same untrusted-dimension pressure.
pub(crate) fn check_pixel_cap(pixels: usize, config: &QuantizeConfig) -> Result<()> {
    if let Some(max) = config.max_pixels
        && pixels > max
    {
        return Err(at!(QuantizeError::TooManyPixels { pixels, max }));
    }
    Ok(())
}

/// Each `*_with_stop` entry point must actually hand its token to the long loops
/// underneath. Counting polls is what pins that: if the entry point forwards
/// `Unstoppable` instead of the caller's token, the count stays zero.
#[cfg(test)]
mod with_stop_entry_point_tests {
    use super::*;

    struct CountingStop(core::sync::atomic::AtomicUsize);

    impl CountingStop {
        fn new() -> Self {
            Self(core::sync::atomic::AtomicUsize::new(0))
        }
        fn polls(&self) -> usize {
            self.0.load(core::sync::atomic::Ordering::Relaxed)
        }
    }

    impl enough::Stop for CountingStop {
        fn check(&self) -> core::result::Result<(), enough::StopReason> {
            self.0.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            Ok(())
        }
    }

    /// A gradient with far more unique colors than the palette, so the
    /// exact-palette fast path (which skips k-means entirely) cannot trigger.
    fn gradient_rgb(width: usize, height: usize) -> Vec<crate::packed::Rgb8> {
        let mut px = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                px.push(crate::packed::Rgb8::new(
                    (x * 255 / width) as u8,
                    (y * 255 / height) as u8,
                    ((x + y) * 255 / (width + height)) as u8,
                ));
            }
        }
        px
    }

    fn gradient_rgba(width: usize, height: usize) -> Vec<crate::packed::Rgba8> {
        gradient_rgb(width, height)
            .into_iter()
            .map(|p| crate::packed::Rgba8::new(p.r, p.g, p.b, 255))
            .collect()
    }

    fn refine_config(format: OutputFormat) -> QuantizeConfig {
        QuantizeConfig::new(format)
            .with_quality(Quality::Best)
            .with_max_colors(8)
    }

    /// A [`enough::Stop`] that is already cancelled.
    struct AlwaysStop;

    impl enough::Stop for AlwaysStop {
        fn check(&self) -> core::result::Result<(), enough::StopReason> {
            Err(enough::StopReason::Cancelled)
        }
    }

    /// Entry points propagate cancellation before returning a palette or image.
    #[test]
    fn cancelled_entry_points_report_cancelled_instead_of_degrading() {
        let (w, h) = (32usize, 32usize);
        let px = gradient_rgb(w, h);
        let px_rgba = gradient_rgba(w, h);
        let frame = ImgRef::new(&px, w, h);
        let frame_rgba = ImgRef::new(&px_rgba, w, h);
        let cfg = refine_config(OutputFormat::Png);
        let cfg_rgba = refine_config(OutputFormat::Gif);

        assert!(
            matches!(
                build_palette_with_stop(&[frame], &cfg, &AlwaysStop)
                    .as_ref()
                    .map_err(whereat::At::error),
                Err(QuantizeError::Cancelled(_))
            ),
            "build_palette_with_stop must report cancellation"
        );
        assert!(
            matches!(
                build_palette_rgba_with_stop(&[frame_rgba], &cfg_rgba, &AlwaysStop)
                    .as_ref()
                    .map_err(whereat::At::error),
                Err(QuantizeError::Cancelled(_))
            ),
            "build_palette_rgba_with_stop must report cancellation"
        );

        let shared = quantize(&px, w, h, &cfg).expect("quantize must succeed");
        assert!(
            matches!(
                shared
                    .remap_with_stop(&px, w, h, &cfg, &AlwaysStop)
                    .as_ref()
                    .map_err(whereat::At::error),
                Err(QuantizeError::Cancelled(_))
            ),
            "remap_with_stop must report cancellation"
        );

        let shared_rgba = quantize_rgba(&px_rgba, w, h, &cfg_rgba).expect("quantize_rgba");
        assert!(
            matches!(
                shared_rgba
                    .remap_rgba_with_stop(&px_rgba, w, h, &cfg_rgba, &AlwaysStop)
                    .as_ref()
                    .map_err(whereat::At::error),
                Err(QuantizeError::Cancelled(_))
            ),
            "remap_rgba_with_stop must report cancellation"
        );
    }

    #[test]
    fn shared_palettes_ignore_padding_across_conversion_batches() {
        let (w, h) = (127, 71);
        let packed = gradient_rgb(w, h);
        let mut padded = Vec::new();
        for row in packed.chunks_exact(w) {
            padded.extend_from_slice(row);
            padded.push(RGB::new(0, 255, 0));
        }
        padded.pop(); // No trailing padding after the final row.
        let dense = ImgRef::new(&packed, w, h);
        let strided = ImgRef::new_stride(&padded, w, h, w + 1);
        let small = ImgRef::new(&packed[..2], 2, 1);
        for target in [OptimizeFor::Balanced, OptimizeFor::Quality] {
            let cfg = QuantizeConfig::new(OutputFormat::Png)
                .with_max_colors(16)
                .with_optimize_for(target);
            let expected = build_palette(&[dense, small], &cfg).unwrap();
            let actual =
                build_palette_with_stop(&[strided, small], &cfg, &CountingStop::new()).unwrap();
            assert_eq!(actual.palette_rgba(), expected.palette_rgba());
        }
    }

    #[test]
    fn batched_conversion_preserves_rgb_and_rgba_bits_across_tails() {
        let rgb = gradient_rgb(257, 65);
        let rgba: Vec<_> = rgb
            .iter()
            .enumerate()
            .map(|(i, p)| crate::packed::Rgba8::new(p.r, p.g, p.b, i as u8))
            .collect();
        let bits = |lab: &oklab::OKLab| [lab.l, lab.a, lab.b].map(f32::to_bits);
        for n in [
            CANCEL_STRIDE,
            CANCEL_STRIDE + 1,
            2 * CANCEL_STRIDE,
            rgb.len(),
        ] {
            let expected = simd::batch_srgb_to_oklab_vec(&rgb[..n]);
            let stop = CountingStop::new();
            let rgb_labs = simd::batch_oklab_with_stop(&rgb[..n], &stop).unwrap();
            let rgba_labs = simd::batch_oklab_with_stop(&rgba[..n], &stop).unwrap();
            for labs in [rgb_labs, rgba_labs] {
                assert!(labs.iter().map(bits).eq(expected.iter().map(bits)));
            }
            if n > CANCEL_STRIDE {
                assert!(stop.polls() >= 2 * (n.div_ceil(CANCEL_STRIDE) - 1));
            }
        }
    }

    #[test]
    fn timeout_inside_conversion_reaches_callers_and_preserves_temporal_state() {
        use core::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Default)]
        struct ConversionTimeout(AtomicUsize);
        impl enough::Stop for ConversionTimeout {
            #[track_caller]
            fn check(&self) -> core::result::Result<(), enough::StopReason> {
                if core::panic::Location::caller().file().ends_with("simd.rs")
                    && self.0.fetch_add(1, Ordering::Relaxed) == 1
                {
                    return Err(enough::StopReason::TimedOut);
                }
                Ok(())
            }
        }

        fn times_out<T>(f: impl FnOnce(&dyn enough::Stop) -> Result<T>) {
            let stop = ConversionTimeout::default();
            let err = f(&stop).err().expect("must poll during conversion");
            assert!(matches!(
                err.error(),
                QuantizeError::Cancelled(enough::StopReason::TimedOut)
            ));
            let origin = err.frames().next().unwrap().location().unwrap();
            assert!(origin.file().ends_with("simd.rs"), "{origin}");
            assert_eq!(stop.0.load(Ordering::Relaxed), 2);
        }

        let (w, h) = (257, 65);
        let rgb = gradient_rgb(w, h);
        let rgba = gradient_rgba(w, h);
        let cfg = QuantizeConfig::new(OutputFormat::Png).with_max_colors(16);
        times_out(|s| quantize_with_stop(&rgb, w, h, &cfg, s));
        times_out(|s| quantize_rgba_with_stop(&rgba, w, h, &cfg, s));
        times_out(|s| build_palette_with_stop(&[ImgRef::new(&rgb, w, h)], &cfg, s));
        times_out(|s| build_palette_rgba_with_stop(&[ImgRef::new(&rgba, w, h)], &cfg, s));

        let shared = build_palette(&[ImgRef::new(&rgb, w, h)], &cfg).unwrap();
        times_out(|s| shared.remap_with_stop(&rgb, w, h, &cfg, s));
        times_out(|s| shared.remap_rgba_with_stop(&rgba, w, h, &cfg, s));
        let mut temporal = shared.temporal_remapper(&cfg);
        let first = temporal.remap(&rgb, w, h).unwrap();
        let mut changed = rgb.clone();
        changed.reverse();
        times_out(|s| temporal.remap_with_stop(&changed, w, h, s));
        assert_eq!(first, temporal.remap(&rgb, w, h).unwrap());
        let mut temporal = shared.temporal_remapper(&cfg);
        let first = temporal.remap_rgba(&rgba, w, h).unwrap();
        let mut changed = rgba.clone();
        changed.reverse();
        times_out(|s| temporal.remap_rgba_with_stop(&changed, w, h, s));
        assert_eq!(first, temporal.remap_rgba(&rgba, w, h).unwrap());
    }

    #[test]
    fn one_shot_dither_stop_keeps_its_origin_and_reason() {
        use core::sync::atomic::{AtomicUsize, Ordering};

        struct StopOnSecondPoll(AtomicUsize);
        impl enough::Stop for StopOnSecondPoll {
            fn check(&self) -> core::result::Result<(), enough::StopReason> {
                if self.0.fetch_add(1, Ordering::Relaxed) == 1 {
                    Err(enough::StopReason::TimedOut)
                } else {
                    Ok(())
                }
            }
        }

        let (w, h) = (32, 32);
        let px = gradient_rgb(w, h);
        let config = QuantizeConfig::new(OutputFormat::Png).with_quality(Quality::Fast);
        let shared = quantize(&px, w, h, &config).unwrap();
        for config in [
            config.clone()._with_ordered_dither(),
            config.clone()._with_linear_dither(),
            config._with_no_dither(),
        ] {
            // Stop during pixel mapping after the initial remap poll.
            let stop = StopOnSecondPoll(AtomicUsize::new(0));
            let err = shared
                .remap_with_stop(&px, w, h, &config, &stop)
                .unwrap_err();
            assert!(matches!(
                err.error(),
                QuantizeError::Cancelled(enough::StopReason::TimedOut)
            ));
            let mut frames = err.frames();
            let origin = frames.next().and_then(|frame| frame.location()).unwrap();
            let source_is = |path: &str, filename| {
                let mut parts = path.rsplit(['/', '\\']);
                parts.next() == Some(filename) && parts.next() == Some("src")
            };
            let in_dither_module = |path: &str| {
                let mut parts = path.rsplit(['/', '\\']);
                match (parts.next(), parts.next(), parts.next()) {
                    (Some("dither.rs"), Some("src"), _) => true,
                    (Some(file), Some("dither"), Some("src")) if file.ends_with(".rs") => true,
                    _ => false,
                }
            };
            assert!(in_dither_module(origin.file()), "{origin}");
            assert!(frames.any(|frame| {
                frame
                    .location()
                    .is_some_and(|site| source_is(site.file(), "lib.rs"))
            }));
            assert_eq!(stop.0.load(Ordering::Relaxed), 2);
        }
    }

    #[test]
    fn build_palette_with_stop_forwards_the_token() {
        let (w, h) = (32usize, 32usize);
        let px = gradient_rgb(w, h);
        let frame = ImgRef::new(&px, w, h);
        let cfg = refine_config(OutputFormat::Png);

        let stop = CountingStop::new();
        build_palette_with_stop(&[frame], &cfg, &stop).expect("build_palette must succeed");
        assert!(
            stop.polls() > 0,
            "build_palette_with_stop must hand its token to the k-means refine"
        );
    }

    #[test]
    fn build_palette_rgba_with_stop_forwards_the_token() {
        let (w, h) = (32usize, 32usize);
        let px = gradient_rgba(w, h);
        let frame = ImgRef::new(&px, w, h);
        let cfg = refine_config(OutputFormat::Gif);

        let stop = CountingStop::new();
        build_palette_rgba_with_stop(&[frame], &cfg, &stop)
            .expect("build_palette_rgba must succeed");
        assert!(
            stop.polls() > 0,
            "build_palette_rgba_with_stop must hand its token to the k-means refine"
        );
    }

    #[test]
    fn remap_with_stop_forwards_the_token() {
        let (w, h) = (32usize, 32usize);
        let px = gradient_rgb(w, h);
        // Compression run-priority gives a non-zero Viterbi lambda; with the
        // default Quality priority lambda is 0 and the scanline refine is
        // skipped entirely, so there would be nothing to poll.
        let cfg = refine_config(OutputFormat::Png)._with_run_priority_compression();
        let shared = quantize(&px, w, h, &cfg).expect("quantize must succeed");

        let stop = CountingStop::new();
        shared
            .remap_with_stop(&px, w, h, &cfg, &stop)
            .expect("remap must succeed");
        assert!(
            stop.polls() > 0,
            "remap_with_stop must hand its token to the scanline refine"
        );
    }

    #[test]
    fn remap_rgba_with_stop_forwards_the_token() {
        let (w, h) = (32usize, 32usize);
        let px = gradient_rgba(w, h);
        let cfg = refine_config(OutputFormat::Gif)._with_run_priority_compression();
        let shared = quantize_rgba(&px, w, h, &cfg).expect("quantize_rgba must succeed");

        let stop = CountingStop::new();
        shared
            .remap_rgba_with_stop(&px, w, h, &cfg, &stop)
            .expect("remap_rgba must succeed");
        assert!(
            stop.polls() > 0,
            "remap_rgba_with_stop must hand its token to the scanline refine"
        );
    }

    /// The pre-k-means phases (exact-palette scan, masking weights, histogram
    /// aggregation) are O(pixels) loops that used to run to completion with no
    /// token at all — on multi-frame palette builds that showed up as >1s
    /// unpolled stretches under the PollMeter harness. They must propagate a
    /// stop instead of silently finishing.
    #[test]
    fn pre_kmeans_phases_propagate_stop() {
        // 256×256 = 65536 px reaches the dedup histogram path (>= 65_536).
        let (w, h) = (256usize, 256usize);
        let px = gradient_rgb(w, h);
        let weights = vec![1.0f32; px.len()];
        let px_rgba = gradient_rgba(w, h);
        let weights_rgba = vec![1.0f32; px_rgba.len()];

        assert!(
            matches!(
                histogram::build_histogram_with_stop(&px, &weights, &AlwaysStop)
                    .as_ref()
                    .map_err(whereat::At::error),
                Err(QuantizeError::Cancelled(enough::StopReason::Cancelled))
            ),
            "RGB histogram build must propagate stop"
        );
        assert!(
            matches!(
                histogram::build_histogram_rgba_with_stop(&px_rgba, &weights_rgba, &AlwaysStop)
                    .as_ref()
                    .map_err(whereat::At::error),
                Err(QuantizeError::Cancelled(enough::StopReason::Cancelled))
            ),
            "RGBA histogram build must propagate stop"
        );
        assert!(
            matches!(
                masking::compute_masking_weights_with_stop(&px, w, h, &AlwaysStop)
                    .as_ref()
                    .map_err(whereat::At::error),
                Err(QuantizeError::Cancelled(enough::StopReason::Cancelled))
            ),
            "RGB masking pass must propagate stop"
        );
        assert!(
            matches!(
                masking::compute_masking_weights_rgba_with_stop(&px_rgba, w, h, &AlwaysStop)
                    .as_ref()
                    .map_err(whereat::At::error),
                Err(QuantizeError::Cancelled(enough::StopReason::Cancelled))
            ),
            "RGBA masking pass must propagate stop"
        );
    }

    /// Same phases, healthy token: internal polling must fire (the stride
    /// checks are inside the loops, not just at fn boundaries) and the result
    /// must be identical to the non-stop entry points.
    #[test]
    fn pre_kmeans_phases_poll_without_changing_results() {
        let (w, h) = (256usize, 256usize);
        let px = gradient_rgb(w, h);
        let weights = vec![1.0f32; px.len()];

        let stop = CountingStop::new();
        let hist = histogram::build_histogram_with_stop(&px, &weights, &stop)
            .expect("histogram must succeed");
        assert_eq!(hist, histogram::build_histogram(&px, &weights));
        assert!(
            stop.polls() >= 4,
            "histogram over 64K px must poll inside its loops, got {}",
            stop.polls()
        );

        let stop = CountingStop::new();
        let w_stop =
            masking::compute_masking_weights_with_stop(&px, w, h, &stop).expect("masking ok");
        let w_plain = masking::compute_masking_weights(&px, w, h);
        assert!(
            stop.polls() > 0,
            "masking over 64K px must poll inside its loops"
        );
        assert_eq!(
            w_stop, w_plain,
            "stop-token path must produce identical weights"
        );
    }
}

#[cfg(test)]
mod max_pixels_tests {
    use super::*;

    #[test]
    fn default_max_pixels_is_120mp() {
        assert_eq!(
            QuantizeConfig::new(OutputFormat::Png).max_pixels,
            Some(120_000_000)
        );
    }

    #[test]
    fn validate_inputs_rejects_above_pixel_cap() {
        // 12000 x 11000 = 132 MP > 120 MP default cap. pixel_count matches the
        // declared dims so it reaches the cap check (not DimensionMismatch).
        let cfg = QuantizeConfig::new(OutputFormat::Png);
        let (w, h) = (12_000usize, 11_000usize);
        assert!(matches!(
            validate_inputs(w * h, w, h, &cfg)
                .as_ref()
                .map_err(whereat::At::error),
            Err(QuantizeError::TooManyPixels { .. })
        ));
    }

    #[test]
    fn validate_inputs_accepts_108mp_within_cap() {
        let cfg = QuantizeConfig::new(OutputFormat::Png);
        let (w, h) = (12_000usize, 9_000usize); // 108 MP
        assert!(validate_inputs(w * h, w, h, &cfg).is_ok());
    }

    /// A one-pixel palette, enough to drive `remap_*` past palette construction.
    fn tiny_palette() -> QuantizeResult {
        let px = vec![
            crate::packed::Rgb8::new(0u8, 0, 0),
            crate::packed::Rgb8::new(255, 255, 255),
            crate::packed::Rgb8::new(255, 0, 0),
            crate::packed::Rgb8::new(0, 0, 255),
        ];
        let cfg = QuantizeConfig::new(OutputFormat::Png).with_max_colors(4);
        quantize(&px, 2, 2, &cfg).expect("2x2 quantize must succeed")
    }

    // 12000 x 11000 = 132 MP > the 120 MP default cap. The cap is a policy check
    // on the declared dimensions, so it fires before the buffer-length check and
    // these tests never have to allocate 132 M pixels.
    const OVER_CAP: (usize, usize) = (12_000, 11_000);

    #[test]
    fn remap_rejects_above_pixel_cap() {
        let result = tiny_palette();
        let cfg = QuantizeConfig::new(OutputFormat::Png);
        let (w, h) = OVER_CAP;
        assert!(matches!(
            result
                .remap(&[], w, h, &cfg)
                .as_ref()
                .map_err(whereat::At::error),
            Err(QuantizeError::TooManyPixels { .. })
        ));
    }

    #[test]
    fn remap_rgba_rejects_above_pixel_cap() {
        let result = tiny_palette();
        let cfg = QuantizeConfig::new(OutputFormat::Gif);
        let (w, h) = OVER_CAP;
        assert!(matches!(
            result
                .remap_rgba(&[], w, h, &cfg)
                .as_ref()
                .map_err(whereat::At::error),
            Err(QuantizeError::TooManyPixels { .. })
        ));
    }

    // `build_palette*` concatenates every frame into one buffer, so its scratch
    // allocations scale with the *sum*, not the largest frame. These use a small
    // explicit cap rather than 100-MP dimensions so the frames stay real buffers
    // whose length matches their declared size.
    #[test]
    fn build_palette_caps_the_sum_across_frames() {
        let buf = [
            crate::packed::Rgb8::new(0u8, 0, 0),
            crate::packed::Rgb8::new(255, 255, 255),
        ];
        let frame = ImgRef::new(&buf, 2, 1);

        let uncapped = QuantizeConfig::new(OutputFormat::Png);
        assert!(
            build_palette(&[frame, frame], &uncapped).is_ok(),
            "two 2x1 frames are far under the 120 MP default cap"
        );

        // Cap 3: one 2-pixel frame fits, two (4 pixels total) do not.
        let capped = QuantizeConfig::new(OutputFormat::Png).with_max_pixels(Some(3));
        assert!(
            build_palette(&[frame], &capped).is_ok(),
            "a single 2-pixel frame is under a 3-pixel cap"
        );
        assert!(
            matches!(
                build_palette(&[frame, frame], &capped)
                    .as_ref()
                    .map_err(whereat::At::error),
                Err(QuantizeError::TooManyPixels { pixels: 4, max: 3 })
            ),
            "two 2-pixel frames total 4 and must be rejected by a 3-pixel cap"
        );
    }

    #[test]
    fn build_palette_rgba_caps_the_sum_across_frames() {
        let buf = [
            crate::packed::Rgba8::new(0u8, 0, 0, 255),
            crate::packed::Rgba8::new(255, 255, 255, 255),
        ];
        let frame = ImgRef::new(&buf, 2, 1);

        let capped = QuantizeConfig::new(OutputFormat::Gif).with_max_pixels(Some(3));
        assert!(
            build_palette_rgba(&[frame], &capped).is_ok(),
            "a single 2-pixel frame is under a 3-pixel cap"
        );
        assert!(
            matches!(
                build_palette_rgba(&[frame, frame], &capped)
                    .as_ref()
                    .map_err(whereat::At::error),
                Err(QuantizeError::TooManyPixels { pixels: 4, max: 3 })
            ),
            "two 2-pixel frames total 4 and must be rejected by a 3-pixel cap"
        );
    }

    #[test]
    fn with_max_pixels_none_disables_cap() {
        let cfg = QuantizeConfig::new(OutputFormat::Png).with_max_pixels(None);
        let (w, h) = (12_000usize, 11_000usize); // 132 MP
        assert!(validate_inputs(w * h, w, h, &cfg).is_ok());
    }
}

#[cfg(test)]
mod strided_palette_scan_tests {
    use super::*;

    #[test]
    fn narrow_palette_scan_polls_per_batch() {
        struct Counter(core::sync::atomic::AtomicUsize);
        impl enough::Stop for Counter {
            fn check(&self) -> core::result::Result<(), enough::StopReason> {
                self.0.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
        }
        let pixels = vec![RGB::new(0, 0, 255); CANCEL_STRIDE + 1];
        let frame = ImgRef::new(pixels.as_slice(), 1, pixels.len());
        let stop = Counter(core::sync::atomic::AtomicUsize::new(0));
        assert_eq!(
            detect_exact_palette_multi_rgb(&[frame], 1, &stop).unwrap(),
            Some(vec![RGB::new(0, 0, 255)])
        );
        assert_eq!(stop.0.load(core::sync::atomic::Ordering::Relaxed), 2);
    }

    #[test]
    fn exact_palette_scans_exclude_row_padding_across_batches() {
        let width = CANCEL_STRIDE + 1;
        let stride = width + 3;
        let mut rgb = vec![RGB::new(255, 0, 0); stride * 2];
        let mut rgba = vec![RGBA::new(255, 0, 0, 255); stride * 2];
        for row in 0..2 {
            rgb[row * stride..row * stride + width].fill(RGB::new(0, 0, 255));
            rgba[row * stride..row * stride + width].fill(RGBA::new(0, 0, 255, 255));
        }
        let rgb_frame = ImgRef::new_stride(rgb.as_slice(), width, 2, stride);
        let rgba_frame = ImgRef::new_stride(rgba.as_slice(), width, 2, stride);
        assert_eq!(
            detect_exact_palette_multi_rgb(&[rgb_frame], 1, &enough::Unstoppable).unwrap(),
            Some(vec![RGB::new(0, 0, 255)])
        );
        assert_eq!(
            detect_exact_palette_multi_rgba(&[rgba_frame], 1, &enough::Unstoppable).unwrap(),
            Some((vec![RGBA::new(0, 0, 255, 255)], false))
        );
    }

    #[test]
    fn partial_alpha_quantize_preserves_opaque_interior_across_refinement_modes() {
        // 64x64 image with >256 distinct RGBA colors: smooth opaque interior
        // surrounded by an anti-aliased semi-transparent gradient border.
        let (w, h) = (64usize, 64usize);
        let mut pixels = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let r = ((x * 255) / (w - 1)) as u8;
                let g = ((y * 255) / (h - 1)) as u8;
                let b = (((x + y) * 127) / (w + h - 2)) as u8;
                let a = if x < 8 {
                    0
                } else if x < 24 {
                    (((x - 8) * 240) / 16 + 8) as u8
                } else {
                    255
                };
                pixels.push(RGBA::new(r, g, b, a));
            }
        }

        let with_mode = |mut c: QuantizeConfig, m: dither::DitherMode| {
            c.dither_mode = Some(m);
            c
        };
        let configs = [
            QuantizeConfig::new(OutputFormat::Png).with_quality(Quality::Best),
            QuantizeConfig::new(OutputFormat::Png).with_quality(Quality::Balanced),
            QuantizeConfig::new(OutputFormat::Png).with_quality(Quality::Fast),
            QuantizeConfig::new(OutputFormat::Png).with_target_ssim2(78.0),
            QuantizeConfig::new(OutputFormat::Png).with_target_ssim2(55.0),
            with_mode(
                QuantizeConfig::new(OutputFormat::Png).with_quality(Quality::Best),
                dither::DitherMode::BlueNoise,
            ),
            with_mode(
                QuantizeConfig::new(OutputFormat::Png).with_quality(Quality::Best),
                dither::DitherMode::Ordered,
            ),
            with_mode(
                QuantizeConfig::new(OutputFormat::Png).with_quality(Quality::Best),
                dither::DitherMode::None,
            ),
            QuantizeConfig::new(OutputFormat::Png)
                .with_quality(Quality::Best)
                .with_max_colors(16),
            #[cfg(feature = "joint")]
            QuantizeConfig::new(OutputFormat::PngJoint).with_quality(Quality::Best),
        ];

        for (ci, cfg) in configs.iter().enumerate() {
            let res = quantize_rgba(&pixels, w, h, cfg).unwrap();
            let pal = res.palette_rgba();
            let idxs = res.indices();
            // Every fully-opaque interior pixel (x >= 24) must keep alpha == 255.
            for y in 0..h {
                for x in 24..w {
                    let a = pal[idxs[y * w + x] as usize][3];
                    assert_eq!(
                        a, 255,
                        "config #{ci} corrupted opaque pixel ({x},{y}) to alpha={a}"
                    );
                }
            }
            // Every fully-transparent pixel (x < 8) must keep alpha == 0.
            for y in 0..h {
                for x in 0..8 {
                    let a = pal[idxs[y * w + x] as usize][3];
                    assert_eq!(
                        a, 0,
                        "config #{ci} corrupted transparent pixel ({x},{y}) to alpha={a}"
                    );
                }
            }
        }

        // TemporalRemapper must also preserve opaque interior pixels across
        // both default error diffusion and BlueNoise modes.
        for mode in [dither::DitherMode::Adaptive, dither::DitherMode::BlueNoise] {
            let cfg = with_mode(
                QuantizeConfig::new(OutputFormat::Png)
                    .with_quality(Quality::Best)
                    .with_max_colors(32),
                mode,
            );
            let frame = ImgRef::new(&pixels, w, h);
            let shared = build_palette_rgba(&[frame], &cfg).unwrap();
            let mut remapper = shared.temporal_remapper(&cfg);
            let idxs = remapper.remap_rgba(&pixels, w, h).unwrap();
            let pal = remapper.palette_rgba();
            for y in 0..h {
                for x in 24..w {
                    let a = pal[idxs[y * w + x] as usize][3];
                    assert_eq!(
                        a, 255,
                        "temporal {mode:?} corrupted opaque pixel ({x},{y}) to alpha={a}"
                    );
                }
            }
        }

        // Binary-alpha dark pixels must never be mapped to transparent index 0.
        let mut dark = vec![RGBA::new(0, 0, 0, 255); w * h];
        for y in 0..h {
            for x in 0..4 {
                dark[y * w + x] = RGBA::new(0, 0, 0, 0);
            }
            for x in 4..w {
                let v = ((x + y) % 16) as u8;
                dark[y * w + x] = RGBA::new(v, v, v, 255);
            }
        }
        let gif_cfg = QuantizeConfig::new(OutputFormat::Gif).with_quality(Quality::Best);
        let gif_res = quantize_rgba(&dark, w, h, &gif_cfg).unwrap();
        let gif_pal = gif_res.palette_rgba();
        for y in 0..h {
            for x in 4..w {
                assert_eq!(
                    gif_pal[gif_res.indices()[y * w + x] as usize][3],
                    255,
                    "binary-alpha dark pixel ({x},{y}) leaked to transparent"
                );
            }
        }
    }
}
