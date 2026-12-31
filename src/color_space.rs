//! Color-space conversion bridge between encoded RGB8 pixels and OKLab.
//!
//! Default builds operate in sRGB with zero extra dependencies. Enabling the
//! opt-in `color-spaces` feature reuses `zenpixels-convert`'s [`OklabSpace`]
//! and SDR transfer functions so indexed PNGs (Display P3, BT.2020, AdobeRGB,
//! or custom `gAMA`/`cHRM` spaces) quantize in perceptually accurate OKLab
//! while keeping palette bytes in their native RGB encoding.

extern crate alloc;

#[cfg(feature = "color-spaces")]
use alloc::boxed::Box;
use alloc::vec::Vec;
use whereat::at;
use zenpixels::{ColorSpace, PixelFormat, PixelView};

use crate::error::{QuantizeError, Result};
use crate::oklab::{OKLab, oklab_to_srgb, srgb_to_oklab};
use crate::view::Channels;

#[cfg(feature = "color-spaces")]
#[derive(Debug, Clone)]
pub(crate) struct NonSrgbTransform {
    oklab: zenpixels_convert::oklab::OklabSpace,
    eotf_lut: [f32; 256],
    transfer: zenpixels::Transfer,
}

/// Encoded RGB8 ↔ OKLab transform carried by palettes and quantization paths.
#[derive(Debug, Clone)]
pub(crate) struct ColorTransform {
    color: ColorSpace,
    is_srgb: bool,
    #[cfg(feature = "color-spaces")]
    non_srgb: Option<Box<NonSrgbTransform>>,
}

impl ColorTransform {
    /// Standard sRGB transform (zero-cost default).
    #[inline]
    pub(crate) const fn srgb() -> Self {
        Self {
            color: ColorSpace::SRGB,
            is_srgb: true,
            #[cfg(feature = "color-spaces")]
            non_srgb: None,
        }
    }

    #[cfg(any(test, feature = "rgb-interop", feature = "color-spaces"))]
    #[inline]
    pub(crate) fn is_srgb(&self) -> bool {
        self.is_srgb
    }

    /// Canonical RGB color space (`AlphaMode::None`) of the encoded palette bytes.
    #[inline]
    pub(crate) fn color_space(&self) -> ColorSpace {
        self.color.clone()
    }

    /// Whether two transforms represent the same RGB primaries and transfer curve.
    #[inline]
    pub(crate) fn matches(&self, other: &Self) -> bool {
        if self.is_srgb && other.is_srgb {
            return true;
        }
        self.color == other.color
    }

    /// Access the non-sRGB `(eotf_lut, rgb_to_lms)` pair for SIMD batch conversion.
    #[cfg(feature = "color-spaces")]
    #[inline]
    pub(crate) fn custom_forward(&self) -> Option<(&[f32; 256], &[[f32; 3]; 3])> {
        self.non_srgb
            .as_deref()
            .map(|ns| (&ns.eotf_lut, ns.oklab.rgb_to_lms().rows()))
    }

    /// Validate a [`PixelView`] and build its `(Channels, ColorTransform)`.
    pub(crate) fn from_view(view: &PixelView<'_>) -> Result<(Channels, Self)> {
        if view.width() == 0 || view.height() == 0 {
            return Err(at!(QuantizeError::ZeroDimension));
        }
        let (width, height) = (view.width() as usize, view.height() as usize);
        view.row_bytes()
            .checked_mul(height)
            .ok_or_else(|| at!(QuantizeError::DimensionOverflow { width, height }))?;
        if view.hdr_ref().is_some() {
            return Err(at!(QuantizeError::UnsupportedPixelFormat));
        }
        Self::from_pixel_format(view.format())
    }

    /// Validate a [`PixelFormat`] and build its `(Channels, ColorTransform)`.
    pub(crate) fn from_pixel_format(format: &PixelFormat) -> Result<(Channels, Self)> {
        if format == &PixelFormat::RGB8_SRGB {
            return Ok((Channels::Rgb, Self::srgb()));
        }
        if format == &PixelFormat::RGBA8_SRGB {
            return Ok((Channels::Rgba, Self::srgb()));
        }

        #[cfg(feature = "color-spaces")]
        {
            use zenpixels::{AlphaMode, Primaries, SampleLayout, SignalRange, Transfer};
            use zenpixels_convert::oklab::OklabSpace;

            let channels = match format.layout() {
                SampleLayout::RGB8 => Channels::Rgb,
                SampleLayout::RGBA8 => Channels::Rgba,
                _ => return Err(at!(QuantizeError::UnsupportedPixelFormat)),
            };
            let color = format.color();
            match channels {
                Channels::Rgb if color.alpha() != AlphaMode::None => {
                    return Err(at!(QuantizeError::UnsupportedPixelFormat));
                }
                Channels::Rgba if color.alpha() != AlphaMode::Straight => {
                    return Err(at!(QuantizeError::UnsupportedPixelFormat));
                }
                _ => {}
            }

            let (oklab, transfer, canonical_color) = match color {
                ColorSpace::Rgb {
                    primaries,
                    transfer,
                    range,
                    diffuse_white,
                    ..
                } => {
                    if *range != SignalRange::Full
                        || transfer.is_hdr()
                        || *transfer == Transfer::Unknown
                        || diffuse_white.is_some()
                    {
                        return Err(at!(QuantizeError::UnsupportedPixelFormat));
                    }
                    if *primaries == Primaries::Bt709 && *transfer == Transfer::Srgb {
                        return Ok((channels, Self::srgb()));
                    }
                    let oklab = OklabSpace::for_primaries(*primaries)
                        .or_else(|| {
                            primaries
                                .to_custom()
                                .and_then(OklabSpace::for_custom_primaries)
                        })
                        .ok_or_else(|| at!(QuantizeError::UnsupportedPixelFormat))?;
                    let canonical = ColorSpace::SRGB
                        .with_primaries(*primaries)
                        .with_transfer(*transfer);
                    (oklab, *transfer, canonical)
                }
                ColorSpace::RgbCustom {
                    primaries,
                    transfer,
                    range,
                    diffuse_white,
                    ..
                } => {
                    if *range != SignalRange::Full
                        || transfer.is_hdr()
                        || *transfer == Transfer::Unknown
                        || diffuse_white.is_some()
                    {
                        return Err(at!(QuantizeError::UnsupportedPixelFormat));
                    }
                    let oklab = OklabSpace::for_custom_primaries(**primaries)
                        .ok_or_else(|| at!(QuantizeError::UnsupportedPixelFormat))?;
                    let canonical = ColorSpace::rgb_custom_arc(
                        alloc::sync::Arc::clone(primaries),
                        *transfer,
                        SignalRange::Full,
                        AlphaMode::None,
                        None,
                    );
                    (oklab, *transfer, canonical)
                }
                _ => return Err(at!(QuantizeError::UnsupportedPixelFormat)),
            };

            let eotf_lut = build_eotf_lut(transfer)?;
            Ok((
                channels,
                Self {
                    color: canonical_color,
                    is_srgb: false,
                    non_srgb: Some(Box::new(NonSrgbTransform {
                        oklab,
                        eotf_lut,
                        transfer,
                    })),
                },
            ))
        }

        #[cfg(not(feature = "color-spaces"))]
        Err(at!(QuantizeError::UnsupportedPixelFormat))
    }

    /// Convert a single encoded RGB8 triple to OKLab.
    #[inline]
    pub(crate) fn rgb8_to_oklab(&self, r: u8, g: u8, b: u8) -> OKLab {
        #[cfg(feature = "color-spaces")]
        if let Some(ns) = self.non_srgb.as_deref() {
            let [l, a, b] = ns.oklab.from_rgb([
                ns.eotf_lut[r as usize],
                ns.eotf_lut[g as usize],
                ns.eotf_lut[b as usize],
            ]);
            return OKLab::new(l, a, b);
        }
        srgb_to_oklab(r, g, b)
    }

    /// Convert a slice of OKLab centroids into snapped encoded RGB8 triples and
    /// their exact rendered OKLab values.
    pub(crate) fn snap_centroids(&self, labs: &[OKLab]) -> Vec<(OKLab, [u8; 3])> {
        #[cfg(feature = "color-spaces")]
        if let Some(ns) = self.non_srgb.as_deref() {
            let rgb8 = oklab_to_rgb8_non_srgb(labs, ns);
            return rgb8
                .into_iter()
                .map(|[r, g, b]| (self.rgb8_to_oklab(r, g, b), [r, g, b]))
                .collect();
        }
        labs.iter()
            .map(|&lab| {
                let (r, g, b) = oklab_to_srgb(lab);
                (srgb_to_oklab(r, g, b), [r, g, b])
            })
            .collect()
    }
}

#[cfg(feature = "color-spaces")]
fn build_eotf_lut(transfer: zenpixels::Transfer) -> Result<[f32; 256]> {
    use zenpixels::{SampleLayout, Transfer};
    use zenpixels_convert::{ConvertPolicy, PixelPlan};

    let mut lut = [0.0f32; 256];
    if transfer == Transfer::Srgb {
        for (i, slot) in lut.iter_mut().enumerate() {
            *slot = linear_srgb::default::srgb_u8_to_linear(i as u8);
        }
        return Ok(lut);
    }
    if transfer == Transfer::Linear {
        for (i, slot) in lut.iter_mut().enumerate() {
            *slot = i as f32 / 255.0;
        }
        return Ok(lut);
    }

    let src_fmt = PixelFormat::new(SampleLayout::RGB8, ColorSpace::SRGB.with_transfer(transfer))
        .map_err(|_| at!(QuantizeError::UnsupportedPixelFormat))?;

    let mut ramp = [0u8; 256 * 3];
    for i in 0..256 {
        ramp[i * 3] = i as u8;
        ramp[i * 3 + 1] = i as u8;
        ramp[i * 3 + 2] = i as u8;
    }
    let view = PixelView::from_bytes(&ramp, 256, 1, src_fmt)
        .map_err(|_| at!(QuantizeError::UnsupportedPixelFormat))?;
    let linear = PixelPlan::convert(
        &view,
        &PixelFormat::RGBF32_LINEAR,
        &ConvertPolicy::permissive(),
    )
    .map_err(|_| at!(QuantizeError::UnsupportedPixelFormat))?;
    let bytes = linear
        .as_contiguous_bytes()
        .ok_or_else(|| at!(QuantizeError::UnsupportedPixelFormat))?;
    let floats: &[f32] = bytemuck::cast_slice(&bytes[..256 * 3 * size_of::<f32>()]);
    for i in 0..256 {
        lut[i] = floats[i * 3].clamp(0.0, 1.0);
    }
    Ok(lut)
}

#[cfg(feature = "color-spaces")]
fn oklab_to_rgb8_non_srgb(labs: &[OKLab], ns: &NonSrgbTransform) -> Vec<[u8; 3]> {
    use zenpixels::{SampleLayout, Transfer};
    use zenpixels_convert::{ConvertPolicy, PixelPlan};

    if labs.is_empty() {
        return Vec::new();
    }
    if ns.transfer == Transfer::Srgb {
        return labs
            .iter()
            .map(|lab| {
                let [r, g, b] = ns.oklab.to_rgb([lab.l, lab.a, lab.b]);
                [
                    linear_srgb::default::linear_to_srgb_u8(r.clamp(0.0, 1.0)),
                    linear_srgb::default::linear_to_srgb_u8(g.clamp(0.0, 1.0)),
                    linear_srgb::default::linear_to_srgb_u8(b.clamp(0.0, 1.0)),
                ]
            })
            .collect();
    }
    if ns.transfer == Transfer::Linear {
        return labs
            .iter()
            .map(|lab| {
                let [r, g, b] = ns.oklab.to_rgb([lab.l, lab.a, lab.b]);
                let enc = |v: f32| {
                    let s = v.clamp(0.0, 1.0) * 255.0 + 0.5;
                    (s as i32).clamp(0, 255) as u8
                };
                [enc(r), enc(g), enc(b)]
            })
            .collect();
    }

    let mut linear = Vec::with_capacity(labs.len() * 3);
    for lab in labs {
        let [r, g, b] = ns.oklab.to_rgb([lab.l, lab.a, lab.b]);
        linear.push(r.clamp(0.0, 1.0));
        linear.push(g.clamp(0.0, 1.0));
        linear.push(b.clamp(0.0, 1.0));
    }
    let dst_fmt = PixelFormat::new(
        SampleLayout::RGB8,
        ColorSpace::SRGB.with_transfer(ns.transfer),
    )
    .expect("validated SDR RGB8 transfer format");
    let view = PixelView::from_bytes(
        bytemuck::cast_slice(&linear),
        labs.len() as u32,
        1,
        PixelFormat::RGBF32_LINEAR,
    )
    .expect("contiguous linear RGBF32 palette buffer");
    let encoded = PixelPlan::convert(&view, &dst_fmt, &ConvertPolicy::permissive())
        .expect("validated SDR transfer OETF conversion");
    let bytes = encoded
        .as_contiguous_bytes()
        .expect("contiguous encoded RGB8 palette");
    bytemuck::cast_slice::<u8, [u8; 3]>(&bytes[..labs.len() * 3]).to_vec()
}

#[cfg(all(test, feature = "color-spaces"))]
mod tests {
    use super::*;
    use crate::packed::Rgb8;
    use alloc::vec;
    use zenpixels::{
        AlphaMode, CustomPrimaries, Gamma, Primaries, SampleLayout, SignalRange, Transfer,
    };

    #[test]
    fn custom_simd_matches_scalar_oklab_for_wide_gamut_and_gamma() {
        let gamma22 = PixelFormat::new(
            SampleLayout::RGB8,
            ColorSpace::SRGB
                .with_primaries(Primaries::AdobeRgb)
                .with_transfer(Transfer::Gamma(Gamma::new(2.2).unwrap())),
        )
        .unwrap();
        let custom_chrm =
            CustomPrimaries::new((0.68, 0.32), (0.265, 0.69), (0.15, 0.06), (0.3127, 0.3290))
                .unwrap();
        let custom_fmt = PixelFormat::new(
            SampleLayout::RGB8,
            ColorSpace::rgb_custom(
                custom_chrm,
                Transfer::Gamma(Gamma::new(1.8).unwrap()),
                SignalRange::Full,
                AlphaMode::None,
                None,
            ),
        )
        .unwrap();

        let formats = [
            PixelFormat::RGB8_DISPLAY_P3,
            PixelFormat::new(
                SampleLayout::RGB8,
                ColorSpace::SRGB
                    .with_primaries(Primaries::Bt2020)
                    .with_transfer(Transfer::Bt709),
            )
            .unwrap(),
            PixelFormat::new(SampleLayout::RGB8, ColorSpace::LINEAR_SRGB).unwrap(),
            gamma22,
            custom_fmt,
        ];

        // 21 pixels = 2 full 8-lane SIMD batches + 5-pixel remainder, including extremes.
        let mut pixels = Vec::with_capacity(21);
        for i in 0..21u8 {
            pixels.push(Rgb8::new(
                i.wrapping_mul(13),
                255u8.wrapping_sub(i.wrapping_mul(11)),
                i.wrapping_mul(29),
            ));
        }
        pixels[0] = Rgb8::new(0, 0, 0);
        pixels[1] = Rgb8::new(255, 0, 0);
        pixels[2] = Rgb8::new(0, 255, 0);
        pixels[3] = Rgb8::new(0, 0, 255);
        pixels[4] = Rgb8::new(255, 255, 255);

        for fmt in &formats {
            let (ch, tr) = ColorTransform::from_pixel_format(fmt).unwrap();
            assert_eq!(ch, Channels::Rgb);
            assert!(!tr.is_srgb());

            let batch = crate::simd::batch_oklab_with_transform(&pixels, &tr);
            let mut slice_out = vec![[0.0f32; 3]; pixels.len()];
            crate::simd::batch_oklab_with_transform_slice(&pixels, &tr, &mut slice_out);

            for (i, p) in pixels.iter().enumerate() {
                let scalar = tr.rgb8_to_oklab(p.r, p.g, p.b);
                assert!(
                    (batch[i].l - scalar.l).abs() < 1e-5
                        && (batch[i].a - scalar.a).abs() < 1e-5
                        && (batch[i].b - scalar.b).abs() < 1e-5,
                    "batch mismatch at {i} for {fmt:?}: batch={:?}, scalar={scalar:?}",
                    batch[i]
                );
                assert_eq!(slice_out[i], [batch[i].l, batch[i].a, batch[i].b]);
            }

            // Snap round-trip stays within 1 code value on every sampled pixel.
            let snapped = tr.snap_centroids(&batch);
            for (p, (_, rgb)) in pixels.iter().zip(&snapped) {
                assert!(
                    p.r.abs_diff(rgb[0]) <= 1
                        && p.g.abs_diff(rgb[1]) <= 1
                        && p.b.abs_diff(rgb[2]) <= 1,
                    "snap round-trip drift for {fmt:?}: in=({},{},{}), out={rgb:?}",
                    p.r,
                    p.g,
                    p.b
                );
            }
        }
    }

    #[test]
    fn p3_red_has_wider_oklab_chroma_than_srgb_red() {
        let srgb = ColorTransform::srgb();
        let (_, p3) = ColorTransform::from_pixel_format(&PixelFormat::RGB8_DISPLAY_P3).unwrap();
        let srgb_red = srgb.rgb8_to_oklab(255, 0, 0);
        let p3_red = p3.rgb8_to_oklab(255, 0, 0);
        assert!(
            p3_red.a > srgb_red.a + 0.03,
            "expected Display P3 red to have noticeably higher OKLab +a chroma than sRGB: p3={p3_red:?} vs srgb={srgb_red:?}"
        );
    }

    #[test]
    fn rejects_hdr_narrow_unknown_and_premultiplied_formats() {
        let bad_formats = [
            PixelFormat::new(SampleLayout::RGB8, ColorSpace::BT2100_PQ).unwrap(),
            PixelFormat::new(SampleLayout::RGB8, ColorSpace::BT2100_HLG_SCENE).unwrap(),
            PixelFormat::new(
                SampleLayout::RGB8,
                ColorSpace::DISPLAY_P3.with_range(SignalRange::Narrow),
            )
            .unwrap(),
            PixelFormat::new(
                SampleLayout::RGB8,
                ColorSpace::DISPLAY_P3.with_transfer(Transfer::Unknown),
            )
            .unwrap(),
            PixelFormat::new(
                SampleLayout::RGBA8,
                ColorSpace::DISPLAY_P3.with_alpha(AlphaMode::Premultiplied),
            )
            .unwrap(),
            PixelFormat::GRAY8_SRGB,
        ];
        for fmt in &bad_formats {
            assert!(
                matches!(
                    ColorTransform::from_pixel_format(fmt).unwrap_err().error(),
                    QuantizeError::UnsupportedPixelFormat
                ),
                "expected UnsupportedPixelFormat for {fmt:?}"
            );
        }
    }
}
