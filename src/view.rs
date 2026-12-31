//! Checked zenpixels input. Only flat kernels need to pack padded rows.
use alloc::{borrow::Cow, vec::Vec};
use bytemuck::Pod;
use how_far::{NoPulse, Pulse};
use whereat::{ResultAtExt, at};
use zenpixels::PixelView;

use crate::{
    DispatchError, EffectiveDispatch, QuantizeConfig, QuantizeError, QuantizeResult, Result,
    TemporalRemapper, check_stop,
    color_space::ColorTransform,
    packed::{Rgb8, Rgba8},
};

/// A row source for palette scans and scene signatures. The caller validates
/// the sample layout before selecting the channel type.
pub(crate) trait Raster<P: Copy + 'static> {
    fn width(&self) -> usize;
    fn height(&self) -> usize;
    fn packed(&self) -> Option<&[P]>;
    fn rows(&self) -> impl Iterator<Item = &[P]>;
    fn validate_layout(&self, index: usize) -> Result<()>;
    fn pixels(&self) -> impl Iterator<Item = P> {
        self.rows().flatten().copied()
    }
}

#[cfg(feature = "imgref-interop")]
impl<P: Copy + 'static> Raster<P> for imgref::ImgRef<'_, P> {
    fn width(&self) -> usize {
        self.width()
    }
    fn height(&self) -> usize {
        self.height()
    }
    fn packed(&self) -> Option<&[P]> {
        (self.stride() == self.width()).then(|| &self.buf()[..self.width() * self.height()])
    }
    fn rows(&self) -> impl Iterator<Item = &[P]> {
        self.rows()
    }
    fn validate_layout(&self, index: usize) -> Result<()> {
        let (width, height, stride) = (self.width(), self.height(), self.stride());
        let len = self.buf().len();
        // The last row may omit trailing padding.
        let required = (height - 1)
            .checked_mul(stride)
            .and_then(|span| span.checked_add(width));
        if stride < width || required.is_none_or(|required| len < required) {
            return Err(at!(QuantizeError::InvalidFrameLayout {
                index,
                width,
                height,
                stride,
                len
            }));
        }
        Ok(())
    }
}

impl<P: Pod> Raster<P> for PixelView<'_> {
    fn width(&self) -> usize {
        self.width() as usize
    }
    fn height(&self) -> usize {
        self.height() as usize
    }
    fn packed(&self) -> Option<&[P]> {
        self.as_contiguous_bytes()
            .map(|bytes| bytemuck::cast_slice(&bytes[..self.tight_byte_len()]))
    }
    fn rows(&self) -> impl Iterator<Item = &[P]> {
        self.rows().map(bytemuck::cast_slice)
    }
    fn validate_layout(&self, _: usize) -> Result<()> {
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Channels {
    Rgb,
    Rgba,
}

pub(crate) fn channels(view: &PixelView<'_>) -> Result<Channels> {
    let (kind, _) = ColorTransform::from_view(view)?;
    Ok(kind)
}

fn samples<'a, P: Pod>(view: &'a PixelView<'_>, stop: &dyn enough::Stop) -> Result<Cow<'a, [P]>> {
    if let Some(pixels) = view.packed() {
        return Ok(Cow::Borrowed(pixels));
    }
    let mut pixels = Vec::new();
    pixels
        .try_reserve_exact(view.tight_byte_len() / size_of::<P>())
        .map_err(|_| at!(QuantizeError::PackingFailed))?;
    crate::append_frame(&mut pixels, view, stop).at()?;
    Ok(Cow::Owned(pixels))
}

enum Input<'a> {
    Rgb(Cow<'a, [Rgb8]>, ColorTransform),
    Rgba(Cow<'a, [Rgba8]>, ColorTransform),
}

fn input<'a>(
    view: &'a PixelView<'_>,
    config: &QuantizeConfig,
    stop: &dyn enough::Stop,
) -> Result<Input<'a>> {
    check_stop(stop)?;
    let (kind, transform) = ColorTransform::from_view(view)?;
    let size = view.width() as usize * view.height() as usize;
    crate::check_pixel_cap(size, config).at()?;
    match kind {
        Channels::Rgb => Ok(Input::Rgb(samples(view, stop).at()?, transform)),
        Channels::Rgba => Ok(Input::Rgba(samples(view, stop).at()?, transform)),
    }
}

/// Quantize RGB8 or straight RGBA8 views. Packed pixels are borrowed.
/// Padded or banded input needs one tight copy after checking the pixel cap.
/// Accepts sRGB by default, or any SDR parametric RGB color space (Display P3,
/// BT.2020, AdobeRGB, custom `gAMA`/`cHRM`) when the `color-spaces` feature is
/// enabled. Pass `None` for no cancellation or adapt an existing stop with
/// [`how_far::StopOnly::borrowed`].
pub fn quantize_view(
    view: PixelView<'_>,
    config: &QuantizeConfig,
    pulse: Option<&dyn Pulse>,
) -> Result<QuantizeResult> {
    let stop = pulse.unwrap_or(&NoPulse);
    let (w, h) = (view.width() as usize, view.height() as usize);
    match input(&view, config, stop).at()? {
        Input::Rgb(px, tr) => crate::quantize_packed(&px, w, h, config, &tr, stop).at(),
        Input::Rgba(px, tr) => crate::quantize_rgba_packed(&px, w, h, config, &tr, stop).at(),
    }
}

/// Quantize only straight RGBA8 views. Use this narrower entry point in
/// RGBA-only encoders to avoid linking the RGB quantization kernels.
pub fn quantize_rgba_view(
    view: PixelView<'_>,
    config: &QuantizeConfig,
    pulse: Option<&dyn Pulse>,
) -> Result<QuantizeResult> {
    let stop = pulse.unwrap_or(&NoPulse);
    check_stop(stop)?;
    let transform = require_rgba(&view)?;
    let (w, h) = (view.width() as usize, view.height() as usize);
    crate::check_pixel_cap(w * h, config).at()?;
    crate::quantize_rgba_packed(&samples(&view, stop)?, w, h, config, &transform, stop).at()
}

fn require_rgba(view: &PixelView<'_>) -> Result<ColorTransform> {
    let (kind, transform) = ColorTransform::from_view(view)?;
    if kind != Channels::Rgba {
        return Err(at!(QuantizeError::UnsupportedPixelFormat));
    }
    Ok(transform)
}

/// Like [`quantize_view`], with the settings and stages used by the quantizer.
pub fn quantize_view_with_dispatch(
    view: PixelView<'_>,
    config: &QuantizeConfig,
    pulse: Option<&dyn Pulse>,
) -> core::result::Result<(QuantizeResult, EffectiveDispatch), DispatchError> {
    let stop = pulse.unwrap_or(&NoPulse);
    let (w, h) = (view.width() as usize, view.height() as usize);
    let mut report = crate::dispatch::Capture::default();
    let result = input(&view, config, stop).at().and_then(|data| match data {
        Input::Rgb(px, tr) => crate::quantize_impl(&px, w, h, config, &tr, stop, &mut report),
        Input::Rgba(px, tr) => crate::quantize_rgba_impl(&px, w, h, config, &tr, stop, &mut report),
    });
    report.complete(result)
}

/// Build a shared palette directly from active rows. All views must have the
/// same supported pixel format and color space. Frame dimensions and byte
/// strides may differ.
pub fn build_palette_views(
    frames: &[PixelView<'_>],
    config: &QuantizeConfig,
    pulse: Option<&dyn Pulse>,
) -> Result<QuantizeResult> {
    let stop = pulse.unwrap_or(&NoPulse);
    let first = frames
        .first()
        .ok_or_else(|| at!(QuantizeError::ZeroDimension))?;
    let (kind, transform) = ColorTransform::from_view(first)?;
    for frame in frames {
        check_stop(stop)?;
        let (frame_kind, frame_tr) = ColorTransform::from_view(frame)?;
        if frame_kind != kind || !frame_tr.matches(&transform) {
            return Err(at!(QuantizeError::UnsupportedPixelFormat));
        }
    }
    match kind {
        Channels::Rgb => crate::build_palette_core(frames, config, &transform, stop).at(),
        Channels::Rgba => crate::build_palette_rgba_core(frames, config, &transform, stop).at(),
    }
}

/// Build a shared palette for straight RGBA8 views without linking
/// the RGB palette builder.
pub fn build_palette_rgba_views(
    frames: &[PixelView<'_>],
    config: &QuantizeConfig,
    pulse: Option<&dyn Pulse>,
) -> Result<QuantizeResult> {
    let stop = pulse.unwrap_or(&NoPulse);
    let first = frames
        .first()
        .ok_or_else(|| at!(QuantizeError::ZeroDimension))?;
    let transform = require_rgba(first)?;
    for frame in frames {
        check_stop(stop)?;
        let frame_tr = require_rgba(frame)?;
        if !frame_tr.matches(&transform) {
            return Err(at!(QuantizeError::UnsupportedPixelFormat));
        }
    }
    crate::build_palette_rgba_core(frames, config, &transform, stop).at()
}

impl QuantizeResult {
    /// Remap a [`quantize_view`]-compatible frame with this palette.
    ///
    /// The view's color space must match [`Self::color_space`].
    pub fn remap_view(
        &self,
        view: PixelView<'_>,
        config: &QuantizeConfig,
        pulse: Option<&dyn Pulse>,
    ) -> Result<QuantizeResult> {
        let stop = pulse.unwrap_or(&NoPulse);
        let (w, h) = (view.width() as usize, view.height() as usize);
        match input(&view, config, stop).at()? {
            Input::Rgb(px, tr) => {
                if !tr.matches(self.palette.transform()) {
                    return Err(at!(QuantizeError::UnsupportedPixelFormat));
                }
                crate::remap_rgb_impl(&self.palette, &px, w, h, config, None, stop).at()
            }
            Input::Rgba(px, tr) => {
                if !tr.matches(self.palette.transform()) {
                    return Err(at!(QuantizeError::UnsupportedPixelFormat));
                }
                crate::remap_rgba_impl(&self.palette, &px, w, h, config, None, stop).at()
            }
        }
    }

    /// Remap only straight RGBA8 against this palette, omitting the RGB
    /// remapping kernels from RGBA-only applications.
    pub fn remap_rgba_view(
        &self,
        view: PixelView<'_>,
        config: &QuantizeConfig,
        pulse: Option<&dyn Pulse>,
    ) -> Result<QuantizeResult> {
        let stop = pulse.unwrap_or(&NoPulse);
        check_stop(stop)?;
        let tr = require_rgba(&view)?;
        if !tr.matches(self.palette.transform()) {
            return Err(at!(QuantizeError::UnsupportedPixelFormat));
        }
        let (w, h) = (view.width() as usize, view.height() as usize);
        crate::check_pixel_cap(w * h, config).at()?;
        crate::remap_rgba_impl(
            &self.palette,
            &samples(&view, stop)?,
            w,
            h,
            config,
            None,
            stop,
        )
        .at()
    }
}

impl TemporalRemapper {
    /// Remap only straight RGBA8, omitting the RGB remapping kernels
    /// from RGBA-only applications. See [`Self::remap_view`].
    pub fn remap_rgba_view(
        &mut self,
        view: PixelView<'_>,
        pulse: Option<&dyn Pulse>,
    ) -> Result<Vec<u8>> {
        let stop = pulse.unwrap_or(&NoPulse);
        check_stop(stop)?;
        let tr = require_rgba(&view)?;
        if !tr.matches(self.palette_transform()) {
            return Err(at!(QuantizeError::UnsupportedPixelFormat));
        }
        let (w, h) = (view.width() as usize, view.height() as usize);
        self.validate_common(w * h, w, h, stop).at()?;
        self.remap_rgba_packed(&samples(&view, stop)?, w, h, stop)
            .at()
    }

    /// Remap the next RGB8 or straight RGBA8 view. A failed frame
    /// leaves the previous reference intact.
    pub fn remap_view(
        &mut self,
        view: PixelView<'_>,
        pulse: Option<&dyn Pulse>,
    ) -> Result<Vec<u8>> {
        let stop = pulse.unwrap_or(&NoPulse);
        check_stop(stop)?;
        let (w, h) = (view.width() as usize, view.height() as usize);
        let (kind, tr) = ColorTransform::from_view(&view)?;
        if !tr.matches(self.palette_transform()) {
            return Err(at!(QuantizeError::UnsupportedPixelFormat));
        }
        self.validate_common(w * h, w, h, stop).at()?;
        match kind {
            Channels::Rgb => self.remap_packed(&samples(&view, stop)?, w, h, stop).at(),
            Channels::Rgba => self
                .remap_rgba_packed(&samples(&view, stop)?, w, h, stop)
                .at(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenpixels::PixelFormat;

    #[test]
    fn packed_views_borrow_the_original_storage() {
        for (width, format) in [(4, PixelFormat::RGB8_SRGB), (3, PixelFormat::RGBA8_SRGB)] {
            let data = [19u8; 24];
            let view = PixelView::from_bytes(&data, width, 2, format).unwrap();
            let config = QuantizeConfig::new(crate::OutputFormat::Gif);
            let ptr = match input(&view, &config, &NoPulse).unwrap() {
                Input::Rgb(Cow::Borrowed(px), _) => px.as_ptr().cast::<u8>(),
                Input::Rgba(Cow::Borrowed(px), _) => px.as_ptr().cast::<u8>(),
                _ => panic!("unexpected copy of tightly packed pixels"),
            };
            assert_eq!(ptr, data.as_ptr());
        }
    }
}
