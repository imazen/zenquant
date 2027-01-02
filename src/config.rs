//! Quantization configuration, format tuning, and validation helpers.

extern crate alloc;

use whereat::{ResultAtExt, at};

use crate::error::{QuantizeError, Result};
#[cfg(doc)]
use crate::{QuantizeResult, TemporalRemapper, quantize_view};
use crate::{dither, metric, palette, remap};

/// Compute effort preset — controls masking, k-means refinement budget, and
/// post-dither optimization effort.
///
/// Separate from [`OptimizeFor`] (visual quality vs compressed file size) and
/// [`OutputFormat`] (container/codec invariants). Increasing effort invests
/// more CPU in masking, k-means refinement, and stronger post-dither passes
/// (for example Viterbi DP instead of greedy run extension under
/// [`OptimizeFor::Size`], which can shift the achieved size/quality point
/// further toward the chosen goal).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Effort {
    /// Fast mode — skips AQ masking and pixel-level k-means refinement; uses
    /// greedy run extension when [`OptimizeFor::Size`] is active.
    Fast,
    /// Balanced — AQ masking + 2 k-means iterations + greedy run extension
    /// (when run optimization is active).
    Balanced,
    /// Best — AQ masking + full k-means refinement + Viterbi DP (when run
    /// optimization is active). Default.
    #[default]
    Best,
}

/// Deprecated alias for [`Effort`].
///
/// Renamed to [`Effort`] because this axis controls compute budget rather than
/// the quality-vs-size tradeoff (which is controlled by [`OptimizeFor`]).
#[deprecated(since = "0.2.2", note = "use `Effort` instead")]
#[allow(deprecated)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Quality {
    /// Fast mode — maps to [`Effort::Fast`].
    Fast,
    /// Balanced — maps to [`Effort::Balanced`].
    Balanced,
    /// Best — maps to [`Effort::Best`].
    #[default]
    Best,
}

#[allow(deprecated)]
impl From<Quality> for Effort {
    #[inline]
    fn from(q: Quality) -> Self {
        match q {
            Quality::Fast => Self::Fast,
            Quality::Balanced => Self::Balanced,
            Quality::Best => Self::Best,
        }
    }
}

#[allow(deprecated)]
impl From<Effort> for Quality {
    #[inline]
    fn from(e: Effort) -> Self {
        match e {
            Effort::Fast => Self::Fast,
            Effort::Balanced => Self::Balanced,
            Effort::Best => Self::Best,
        }
    }
}

/// Optimization priority between visual quality and compressed file size.
///
/// Orthogonal to [`OutputFormat`] (which controls container/codec conventions
/// like palette sorting, binary vs full alpha, and GIF frequency reordering)
/// and [`Effort`] (which controls compute budget).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum OptimizeFor {
    /// Balance visual quality with compressed file size (default).
    ///
    /// Uses AQ-attenuated adaptive dithering and format-tuned dither strength
    /// without aggressive run-length distortion (post-dither run optimization
    /// activates under [`Size`](Self::Size) or intermediate/compression
    /// [`QuantizeConfig::with_target_ssim2`] tiers).
    #[default]
    Balanced,
    /// Prioritize perceptual visual fidelity over compressed file size.
    ///
    /// Uses variance-minimizing Wu seeding, online MacQueen k-means refinement,
    /// sRGB-snapped palette entries, and unattenuated serpentine error
    /// diffusion with zero run-length bias or Viterbi distortion. Produces
    /// higher SSIMULACRA2 and Zensim scores at ~5–10% larger compressed size
    /// than [`Balanced`](Self::Balanced).
    Quality,
    /// Prioritize minimum compressed file size across any [`OutputFormat`].
    ///
    /// Uses low-strength adaptive dithering (`0.15` PNG/WebP, `0.20` GIF),
    /// greedy run extension at [`Effort::Fast`]/[`Effort::Balanced`], and at
    /// [`Effort::Best`] either 2D AQ-masked joint DEFLATE+quantization
    /// optimization (for single-image [`OutputFormat::Png`] calls with the
    /// `joint` feature) or 1D Viterbi DP (for GIF, WebP, `with_joint(false)`,
    /// and `remap*`/`TemporalRemapper`). Pair with [`Dither::OrderedFast`] for
    /// stateless animation compression.
    Size,
}

/// Dithering strategy override for [`QuantizeConfig::with_dither`].
///
/// By default ([`Dither::Auto`]), zenquant chooses the dithering algorithm
/// automatically from [`OutputFormat`], [`Effort`], and [`OptimizeFor`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Dither {
    /// Select automatically from [`OutputFormat`], [`Effort`], and
    /// [`OptimizeFor`] (default).
    #[default]
    Auto,
    /// Disable dithering (nearest palette entry only).
    None,
    /// Position-deterministic Interleaved Gradient Noise ordered dithering.
    ///
    /// Zero lookup-table memory, uniform value distribution, and better
    /// PNG/DEFLATE compressibility than fixed blue noise on smooth gradients.
    /// Independent per pixel with zero temporal flicker under
    /// [`TemporalRemapper`] when post-dither run/joint passes are disabled.
    OrderedIgn,
    /// Position-deterministic 64×64 toroidal void-and-cluster blue-noise
    /// ordered dithering.
    ///
    /// Isotropic grain; independent per pixel with zero temporal flicker under
    /// [`TemporalRemapper`] when post-dither run/joint passes are disabled.
    BlueNoise,
    /// Unattenuated serpentine OKLab Floyd-Steinberg error diffusion with
    /// incoming error-radius clamping (`0.05` OKLab).
    FloydSteinberg,
    /// Serpentine OKLab Floyd-Steinberg error diffusion with Interleaved
    /// Gradient Noise weight perturbation (Ulichney 1987, exact `16/16` error
    /// sum), incoming chroma clamping, floor-guarded salt suppression (`0.055`
    /// OKLab floor), and hue-perpendicular / cross-hue speckle protection.
    ///
    /// Selected by default under [`OptimizeFor::Quality`] with [`Dither::Auto`].
    FloydSteinbergIgn,
    /// Stateless aperiodic void-and-cluster blue-noise adaptive ordered
    /// dithering using 3-color triangle projection over `K = 8` precomputed
    /// OKLab palette neighbors.
    ///
    /// Eliminates IGN diagonal lattices, 64-px tiling spikes, and isolated salt
    /// while matching error diffusion closely on gradients. Independent per
    /// pixel with zero temporal flicker under [`TemporalRemapper`] when
    /// post-dither run/joint passes are disabled (for example under
    /// [`OptimizeFor::Balanced`] or [`OptimizeFor::Quality`]).
    Ordered,
    /// Fast stateless aperiodic void-and-cluster blue-noise adaptive ordered
    /// dithering using 2-color exact projection over `K = 8` precomputed OKLab
    /// palette neighbors.
    ///
    /// Compact and independent per pixel with zero temporal flicker under
    /// [`TemporalRemapper`] when post-dither run/joint passes are disabled.
    OrderedFast,
}

/// Target output format — controls codec/container invariants (palette sorting,
/// binary vs full alpha, and GIF frequency reordering).
///
/// Use [`OptimizeFor::Size`] or [`QuantizeConfig::with_joint`] to control file-size
/// optimization rather than the deprecated PNG-specific variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum OutputFormat {
    /// GIF: LZW compression, binary transparency only.
    /// Uses delta-minimize sort + post-remap frequency reorder.
    Gif,
    /// PNG: Deflate + scanline filters, per-index alpha via tRNS.
    /// Uses luminance sort for spatial locality.
    Png,
    /// Deprecated legacy preset. Closest replacement: [`OutputFormat::Png`]
    /// with [`QuantizeConfig::with_joint(true)`](QuantizeConfig::with_joint)
    /// (output differs slightly because `PngJoint` uses a lower legacy dither
    /// strength default of `0.3` instead of `0.7`).
    #[deprecated(
        since = "0.2.2",
        note = "use `OutputFormat::Png` with `QuantizeConfig::with_joint(true)` or `OptimizeFor::Size` instead"
    )]
    PngJoint,
    /// Deprecated legacy preset. Closest replacement: [`OutputFormat::Png`]
    /// with [`OptimizeFor::Size`] (output differs because `PngMinSize` uses
    /// `Dither::BlueNoise` at strength `0.1`, whereas `OptimizeFor::Size` uses
    /// low-strength adaptive dithering).
    #[deprecated(
        since = "0.2.2",
        note = "use `OutputFormat::Png` with `OptimizeFor::Size` instead"
    )]
    PngMinSize,
    /// WebP VP8L: Delta palette encoding + spatial prediction.
    /// Uses delta-minimize sort. Full RGBA palette.
    WebpLossless,
}

/// How to handle alpha in quantization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AlphaMode {
    /// Binary: alpha==0 → transparent index, else opaque.
    Binary,
    /// Full alpha quantization: alpha is a quantizable dimension.
    Full,
}

/// Fully resolved execution parameters derived once from [`QuantizeConfig`].
///
/// Shared across single-image quantization (`lib.rs`), multi-frame palette
/// building and remapping (`batch.rs`), stateful [`TemporalRemapper`]
/// (`temporal.rs`), and [`crate::EffectiveDispatch`] reporting (`dispatch.rs`).
#[derive(Debug, Clone)]
pub(crate) struct ResolvedConfig {
    pub(crate) format: OutputFormat,
    /// Effective optimization objective (`Balanced` when overridden by `target_ssim2`).
    pub(crate) optimize_for: OptimizeFor,
    pub(crate) effort: Effort,
    pub(crate) run_priority: remap::RunPriority,
    pub(crate) dither_mode: dither::DitherMode,
    pub(crate) dither_strength: f32,
    pub(crate) sort_strategy: palette::PaletteSortStrategy,
    pub(crate) gif_frequency_reorder: bool,
    pub(crate) alpha_mode: AlphaMode,
    pub(crate) use_masking: bool,
    pub(crate) kmeans_iters: usize,
    pub(crate) kmeans_sample_cap: usize,
    pub(crate) macqueen_samples: usize,
    pub(crate) run_lambda: f32,
    pub(crate) use_viterbi: bool,
    #[cfg_attr(not(feature = "joint"), allow(dead_code))]
    pub(crate) use_joint: bool,
    #[cfg_attr(not(feature = "joint"), allow(dead_code))]
    pub(crate) joint_lambda: f32,
    #[cfg_attr(not(feature = "joint"), allow(dead_code))]
    pub(crate) joint_min_budget_floor: f32,
    pub(crate) needs_metric: bool,
    pub(crate) quality_first: bool,
    pub(crate) target_ssim2: Option<f32>,
}

impl ResolvedConfig {
    #[allow(deprecated)]
    pub(crate) fn from_config(config: &QuantizeConfig) -> Self {
        let needs_metric =
            config.compute_metric || config.target_ssim2.is_some() || config.min_ssim2.is_some();
        let quality_first =
            config.optimize_for == OptimizeFor::Quality && config.target_ssim2.is_none();
        let size_first = config.optimize_for == OptimizeFor::Size && config.target_ssim2.is_none();
        let effective_optimize_for = if config.target_ssim2.is_some() {
            OptimizeFor::Balanced
        } else {
            config.optimize_for
        };

        let (effort, run_priority, explicit_dither_strength) =
            if let Some(target) = config.target_ssim2 {
                let tier = select_compression_tier(target);
                (
                    tier.effort,
                    tier.run_priority,
                    config
                        .dither_strength
                        .map(|s| s * tier.dither_strength_mult),
                )
            } else if quality_first {
                (
                    config.effort,
                    remap::RunPriority::Quality,
                    config.dither_strength,
                )
            } else if size_first {
                (
                    config.effort,
                    remap::RunPriority::Compression,
                    config.dither_strength,
                )
            } else {
                (config.effort, config.run_priority, config.dither_strength)
            };

        let dither_mode = match config.dither_mode {
            None if quality_first => dither::DitherMode::FloydSteinbergIgn,
            None if config.output_format == OutputFormat::PngMinSize => {
                dither::DitherMode::BlueNoise
            }
            None if effort == Effort::Fast => dither::DitherMode::Ordered,
            None => dither::DitherMode::Adaptive,
            Some(dither::DitherMode::Adaptive) if effort == Effort::Fast => {
                dither::DitherMode::Ordered
            }
            Some(mode) => mode,
        };

        let (format_dither, sort_strategy, gif_frequency_reorder, alpha_mode, format_lambda_scale) =
            match config.output_format {
                OutputFormat::Gif => (
                    0.35,
                    palette::PaletteSortStrategy::DeltaMinimize,
                    true,
                    AlphaMode::Binary,
                    3.0,
                ),
                OutputFormat::Png => (
                    0.7,
                    palette::PaletteSortStrategy::Luminance,
                    false,
                    AlphaMode::Full,
                    1.0,
                ),
                OutputFormat::PngJoint => (
                    0.3,
                    palette::PaletteSortStrategy::Luminance,
                    false,
                    AlphaMode::Full,
                    1.0,
                ),
                OutputFormat::PngMinSize => (
                    0.1,
                    palette::PaletteSortStrategy::Luminance,
                    false,
                    AlphaMode::Full,
                    2.5,
                ),
                OutputFormat::WebpLossless => (
                    0.4,
                    palette::PaletteSortStrategy::DeltaMinimize,
                    false,
                    AlphaMode::Full,
                    2.0,
                ),
            };

        let default_dither_strength = if matches!(
            dither_mode,
            dither::DitherMode::OrderedAdaptive | dither::DitherMode::OrderedFast
        ) {
            // Ordered projection modes shape variance via their internal
            // lambda_var; strength scales mixing weights linearly in [0, 1].
            1.0
        } else if quality_first {
            0.75
        } else if size_first {
            match config.output_format {
                OutputFormat::Gif => 0.2,
                OutputFormat::PngMinSize => 0.1,
                _ => 0.15,
            }
        } else {
            format_dither
        };
        let dither_strength = if matches!(
            dither_mode,
            dither::DitherMode::OrderedAdaptive | dither::DitherMode::OrderedFast
        ) {
            explicit_dither_strength
                .unwrap_or(default_dither_strength)
                .clamp(0.0, 1.0)
        } else {
            explicit_dither_strength.unwrap_or(default_dither_strength)
        };

        let viterbi_lambda_scale = if quality_first && config.viterbi_lambda.is_none() {
            0.0
        } else if size_first && config.viterbi_lambda.is_none() {
            match config.output_format {
                OutputFormat::Gif => 3.5,
                _ => 2.5,
            }
        } else {
            format_lambda_scale
        };

        let is_png = matches!(
            config.output_format,
            OutputFormat::Png | OutputFormat::PngJoint | OutputFormat::PngMinSize
        );
        let use_joint = is_png
            && match config.joint_override {
                Some(enable) => enable,
                None => match config.output_format {
                    OutputFormat::PngJoint | OutputFormat::PngMinSize => true,
                    OutputFormat::Png => size_first && effort == Effort::Best,
                    _ => false,
                },
            };
        // Scale joint's AQ-masked 2D RD transition lambda from `joint_tolerance`
        // (default 0.01): 0.035 for Size / PngMinSize (replaces 1D Viterbi on
        // 8-bit palettes at Best; sub-byte <=16-color palettes keep Viterbi first),
        // 0.015 for Balanced / PngJoint.
        let joint_scale = if size_first || config.output_format == OutputFormat::PngMinSize {
            3.5
        } else {
            1.5
        };
        let joint_lambda = config.joint_tolerance * joint_scale;
        // Legacy PngMinSize uses BlueNoise dithering, which scatters isolated
        // speckles in smooth w=1.0 areas; a tiny 0.005 budget floor lets joint
        // collapse those without distorting general Size/Balanced modes.
        let joint_min_budget_floor = if config.output_format == OutputFormat::PngMinSize {
            0.005
        } else {
            0.0
        };

        // Joint's AQ-masked 2D RD DP relies on perceptual masking weights so
        // smooth regions keep w ≈ 1.0 even when called at Effort::Fast.
        let effort_masking = matches!(effort, Effort::Balanced | Effort::Best);
        let use_masking = effort_masking || (cfg!(feature = "joint") && use_joint);
        let kmeans_iters = match effort {
            Effort::Best => 8,
            Effort::Balanced => 2,
            Effort::Fast => 0,
        };
        let use_viterbi = matches!(effort, Effort::Best);
        // Enable fast greedy run extension even at Effort::Fast for OptimizeFor::Size
        // so Size never silently drops post-dither run optimization to zero.
        let run_lambda = if effort_masking || size_first {
            config.viterbi_lambda.unwrap_or(match run_priority {
                remap::RunPriority::Quality => 0.0,
                remap::RunPriority::Balanced => 0.01,
                remap::RunPriority::Compression => 0.02,
            }) * viterbi_lambda_scale
        } else {
            config.viterbi_lambda.unwrap_or(0.0)
        };

        Self {
            format: config.output_format,
            optimize_for: effective_optimize_for,
            effort,
            run_priority,
            dither_mode,
            dither_strength,
            sort_strategy,
            gif_frequency_reorder,
            alpha_mode,
            use_masking,
            kmeans_iters,
            kmeans_sample_cap: config.kmeans_sample_cap,
            macqueen_samples: macqueen_samples(config, effort),
            run_lambda,
            use_viterbi,
            use_joint,
            joint_lambda,
            joint_min_budget_floor,
            needs_metric,
            quality_first,
            target_ssim2: config.target_ssim2,
        }
    }
}

/// Gentle AQ palette weights (`[0.5, 1.0]`): keeps smooth-region priority
/// without starving textured areas of palette entries.
pub(crate) fn gentle_aq_weights(weights: &[f32]) -> alloc::vec::Vec<f32> {
    weights.iter().map(|&w| 0.5 + 0.5 * w).collect()
}

/// Sample count for online MacQueen k-means in quality-first mode.
pub(crate) fn macqueen_samples(config: &QuantizeConfig, effort: Effort) -> usize {
    if config.kmeans_sample_cap_explicit {
        config.kmeans_sample_cap
    } else {
        match effort {
            Effort::Best => 262_144,
            Effort::Balanced => 131_072,
            Effort::Fast => 0,
        }
    }
}

/// Configuration for palette quantization.
///
/// Create with [`QuantizeConfig::new`], then optionally set [`Effort`],
/// [`OptimizeFor`], [`Dither`], and max colors.
///
/// # Example
///
/// ```
/// use zenquant::{Effort, OptimizeFor, OutputFormat, QuantizeConfig};
///
/// let config = QuantizeConfig::new(OutputFormat::Png)
///     .with_effort(Effort::Best)
///     .with_optimize_for(OptimizeFor::Quality)
///     .with_max_colors(128);
/// ```
#[derive(Debug, Clone)]
pub struct QuantizeConfig {
    pub(crate) max_colors: u32,
    pub(crate) effort: Effort,
    pub(crate) optimize_for: OptimizeFor,
    pub(crate) output_format: OutputFormat,
    /// Optional explicit override for PNG joint deflate+quantization optimization.
    pub(crate) joint_override: Option<bool>,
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
    /// Check a proposed packed input before allocating or converting it.
    /// `pixel_count` counts pixels, excluding padding. This applies the same
    /// dimension, pixel budget and configuration checks as quantization.
    pub fn validate_input(&self, width: usize, height: usize, pixel_count: usize) -> Result<()> {
        crate::validate_inputs(pixel_count, width, height, self).at()
    }

    /// Create a new config for the given output format.
    ///
    /// Defaults: 256 colors, [`Effort::Best`], [`OptimizeFor::Balanced`], adaptive dithering.
    #[must_use]
    #[allow(deprecated)]
    pub fn new(format: OutputFormat) -> Self {
        Self {
            max_colors: 256,
            effort: Effort::Best,
            optimize_for: OptimizeFor::Balanced,
            output_format: format,
            joint_override: None,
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

    /// Compute effort preset. Default: [`Effort::Best`].
    ///
    /// Orthogonal to [`OptimizeFor`]: controls CPU budget (AQ masking, k-means
    /// refinement, Viterbi vs greedy run extension) without altering the
    /// quality-vs-size goal.
    #[must_use]
    pub fn with_effort(mut self, effort: Effort) -> Self {
        self.effort = effort;
        self
    }

    /// Deprecated alias for [`Self::with_effort`].
    #[deprecated(since = "0.2.2", note = "use `with_effort` instead")]
    #[allow(deprecated)]
    #[must_use]
    pub fn with_quality(mut self, q: Quality) -> Self {
        self.effort = q.into();
        self
    }

    /// Optimization priority between visual quality and compressed file size.
    ///
    /// Default: [`OptimizeFor::Balanced`]. Pass [`OptimizeFor::Quality`] to
    /// maximize visual fidelity, or [`OptimizeFor::Size`] to minimize compressed
    /// file size across any [`OutputFormat`].
    #[must_use]
    pub fn with_optimize_for(mut self, target: OptimizeFor) -> Self {
        self.optimize_for = target;
        self
    }

    /// Enable or disable 2D AQ-masked joint DEFLATE+quantization scanline
    /// optimization for PNG outputs (requires the `joint` Cargo feature;
    /// ignored for non-PNG formats or when the `joint` feature is disabled).
    ///
    /// Applies to single-image `quantize*` calls; ignored by `remap*` and
    /// [`TemporalRemapper`]. Defaults to enabled for `OutputFormat::Png` with
    /// [`OptimizeFor::Size`] at [`Effort::Best`] (replacing 1D Viterbi with a
    /// stronger 2D PNG pass) and the deprecated `PngJoint`/`PngMinSize`
    /// variants; disabled otherwise.
    #[must_use]
    pub fn with_joint(mut self, enable: bool) -> Self {
        self.joint_override = Some(enable);
        self
    }

    /// Override the dithering algorithm.
    ///
    /// Defaults to [`Dither::Auto`], which selects the dither strategy from
    /// [`OutputFormat`], [`Effort`], and [`OptimizeFor`]. Passing an explicit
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
            Dither::Ordered => Some(dither::DitherMode::OrderedAdaptive),
            Dither::OrderedFast => Some(dither::DitherMode::OrderedFast),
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
    /// Selects a compression tier from the target score, overriding [`Effort`]
    /// and [`OptimizeFor`] (resolving as [`OptimizeFor::Balanced`] at the
    /// tier's effort and run priority across quantization, shared-palette
    /// building, and remapping). Use [`Self::with_min_ssim2`] to enforce a
    /// quality floor without overriding the tier. Color count stays fixed.
    /// Implicitly enables metric computation. The score must be finite.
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
        self.joint_tolerance = if tolerance.is_finite() {
            tolerance.max(0.0)
        } else {
            0.0
        };
        self
    }
}

/// Compression tier: combination of knobs that trade quality for compression.
///
/// Higher tiers = more aggressive compression, lower quality.
/// Calibrated thresholds based on MPE → SSIM2 lookup table measurements.
#[derive(Debug, Clone, Copy)]
struct CompressionTier {
    effort: Effort,
    run_priority: remap::RunPriority,
    /// Multiplied against format-default dither strength.
    dither_strength_mult: f32,
}

const COMPRESSION_TIERS: [CompressionTier; 5] = [
    // Tier 0: Maximum quality, no run optimization
    CompressionTier {
        effort: Effort::Best,
        run_priority: remap::RunPriority::Quality,
        dither_strength_mult: 1.0,
    },
    // Tier 1: Default Best settings
    CompressionTier {
        effort: Effort::Best,
        run_priority: remap::RunPriority::Balanced,
        dither_strength_mult: 1.0,
    },
    // Tier 2: Aggressive run optimization
    CompressionTier {
        effort: Effort::Best,
        run_priority: remap::RunPriority::Compression,
        dither_strength_mult: 1.0,
    },
    // Tier 3: Balanced effort + aggressive runs + reduced dither
    CompressionTier {
        effort: Effort::Balanced,
        run_priority: remap::RunPriority::Compression,
        dither_strength_mult: 0.8,
    },
    // Tier 4: Maximum compression
    CompressionTier {
        effort: Effort::Fast,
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
