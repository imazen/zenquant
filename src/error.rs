use thiserror::Error;
use whereat::At;

/// The result of a quantization operation with a location-traced error.
pub type Result<T> = core::result::Result<T, At<QuantizeError>>;

#[inline]
#[track_caller]
pub(crate) fn check_stop(stop: &dyn enough::Stop) -> Result<()> {
    if let Err(reason) = stop.check() {
        return Err(cancelled_at(reason));
    }
    Ok(())
}

#[cold]
#[inline(never)]
#[track_caller]
fn cancelled_at(reason: enough::StopReason) -> At<QuantizeError> {
    At::wrap(QuantizeError::Cancelled(reason))
        .set_crate_info(crate::at_crate_info())
        .at()
}

/// Error returned from palette quantization operations.
#[derive(Debug, Clone, Error)]
#[non_exhaustive]
pub enum QuantizeError {
    /// The view does not use a supported SDR RGB8 or straight RGBA8 format,
    /// its color space requires the `color-spaces` feature, or it does not
    /// match the palette's color space.
    #[error(
        "expected matching SDR RGB8 or straight RGBA8 views without HDR metadata (non-sRGB requires the `color-spaces` feature)"
    )]
    UnsupportedPixelFormat,
    /// Could not allocate a tight copy of a strided view.
    #[error("unable to allocate packed pixel storage")]
    PackingFailed,
    /// Image dimensions cannot be zero.
    #[error("image dimensions cannot be zero")]
    ZeroDimension,

    /// Pixel buffer length does not match the declared width and height.
    #[error("pixel buffer length {len} does not match dimensions {width}x{height}")]
    DimensionMismatch {
        /// Actual length of the pixel buffer.
        len: usize,
        /// Declared image width.
        width: usize,
        /// Declared image height.
        height: usize,
    },

    /// `max_colors` must be between 2 and 256.
    #[error("max_colors must be between 2 and 256, got {0}")]
    InvalidMaxColors(u32),

    /// A palette with no visible color entries cannot remap visible pixels.
    #[error("palette has no visible color entries for the supplied pixels")]
    NoVisibleColors,

    /// An RGBA frame contains a transparent pixel and the palette has no transparent entry.
    #[error(
        "palette has no transparent entry; include transparent pixels when building the shared palette"
    )]
    NoTransparentColor,

    /// The stride and backing buffer cannot represent a frame in a shared palette request.
    #[error(
        "frame {index} has an invalid layout: {width}x{height}, stride {stride}, buffer length {len}"
    )]
    InvalidFrameLayout {
        /// Zero-based frame position in the request.
        index: usize,
        /// Declared frame width in pixels.
        width: usize,
        /// Declared frame height in pixels.
        height: usize,
        /// Row stride in pixels.
        stride: usize,
        /// Actual backing buffer length in pixels.
        len: usize,
    },

    /// The SSIM2 target or floor is NaN or infinite.
    #[error("{setting} must be finite, got {value}")]
    InvalidQualityScore {
        /// Quality setting that was invalid.
        setting: &'static str,
        /// Value supplied by the caller.
        value: f32,
    },

    /// The quantized image did not meet the minimum SSIM2 quality threshold.
    #[error("quality target not met: wanted SSIM2 >= {min_ssim2:.1}, got {achieved_ssim2:.1}")]
    QualityNotMet {
        /// The minimum SSIM2 score that was required.
        min_ssim2: f32,
        /// The SSIM2 score actually achieved.
        achieved_ssim2: f32,
    },

    /// Image dimension product (`width * height`) overflows `usize`.
    #[error("image dimensions {width}x{height} overflow usize")]
    DimensionOverflow {
        /// Declared image width.
        width: usize,
        /// Declared image height.
        height: usize,
    },

    /// Image pixel count exceeds the configured `max_pixels` cap.
    ///
    /// See [`QuantizeConfig::with_max_pixels`](crate::QuantizeConfig::with_max_pixels).
    #[error("image has {pixels} pixels, exceeding the max_pixels cap of {max}")]
    TooManyPixels {
        /// Total pixels (`width * height`) of the input.
        pixels: usize,
        /// The configured maximum.
        max: usize,
    },

    /// A caller-supplied palette index is out of range for the active palette.
    #[error("palette index {index} is out of range for palette of length {palette_len}")]
    InvalidIndex {
        /// The offending index value.
        index: u32,
        /// The current palette length.
        palette_len: usize,
    },

    /// The supplied pulse or stop token cancelled the operation.
    #[error("quantize cancelled: {0:?}")]
    Cancelled(enough::StopReason),
}
