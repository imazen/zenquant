//! Quantization configuration, format tuning, and validation helpers.

extern crate alloc;

use whereat::{ResultAtExt, at};

use crate::error::{QuantizeError, Result};
#[cfg(doc)]
use crate::{QuantizeResult, TemporalRemapper, quantize_view};
use crate::{dither, metric, palette, remap};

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
pub(crate) fn gentle_aq_weights(weights: &[f32]) -> alloc::vec::Vec<f32> {
    weights.iter().map(|&w| 0.5 + 0.5 * w).collect()
}

/// Sample count for online MacQueen k-means in quality-first mode.
pub(crate) fn macqueen_samples(config: &QuantizeConfig, quality: Quality) -> usize {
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
    pub(crate) max_colors: u32,
    pub(crate) quality: Quality,
    pub(crate) optimize_for: OptimizeFor,
    pub(crate) output_format: OutputFormat,
    // Internal knobs — not part of the public API.
    pub(crate) run_priority: remap::RunPriority,
    /// `None` represents [`Dither::Auto`]; `Some(mode)` is an explicit override.
    pub(crate) dither_mode: Option<dither::DitherMode>,
    pub(crate) dither_strength: Option<f32>,
    pub(crate) viterbi_lambda: Option<f32>,
    pub(crate) compute_metric: bool,
    pub(crate) target_ssim2: Option<f32>,
    pub(crate) min_ssim2: Option<f32>,
    /// Deflate effort for the joint evaluation pass (1–22). Default: 10.
    /// (Retained for API compatibility; the vendored predictor ignores this.)
    pub(crate) joint_deflate_effort: u32,
    /// Base OKLab distance tolerance for joint candidate selection. Default: 0.015.
    pub(crate) joint_tolerance: f32,
    /// Maximum pixels sampled per k-means iteration. Larger images are
    /// stride-subsampled internally. Default: 131072.
    pub(crate) kmeans_sample_cap: usize,
    pub(crate) kmeans_sample_cap_explicit: bool,
    /// Maximum total pixels (`width × height`) accepted by [`quantize_view`]. Bounds
    /// the secondary full-image scratch allocations (OKLab/masking/histogram
    /// buffers, ~12–16 B/px on top of the caller's input) when dimensions come
    /// from untrusted input. Default: `Some(120_000_000)` (120 MP — admits
    /// 108 MP photos); `None` disables the cap.
    pub(crate) max_pixels: Option<usize>,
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
        crate::validate_inputs(pixel_count, width, height, self).at()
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

/// Validate a caller-supplied `prev_indices` buffer used by the temporal-clamping
/// remap APIs (`remap_with_prev` / `remap_rgba_with_prev`).
///
/// The buffer must be exactly `expected_len` (full-frame) and every entry must
/// be a valid index into a palette of size `palette_len`. Returning `Err` here
/// prevents downstream slice-OOB panics in the dither path.
pub(crate) fn validate_prev_indices(
    prev: &[u8],
    expected_len: usize,
    palette_len: usize,
) -> Result<()> {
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

pub(crate) fn validate_quality_settings(config: &QuantizeConfig) -> Result<()> {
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

pub(crate) fn check_quality_floor(
    config: &QuantizeConfig,
    metric: Option<&metric::MpeResult>,
) -> Result<()> {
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
