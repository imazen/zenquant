//! Run this target with --no-default-features to exercise the native storage
//! types in a library build without either interop adapter.
#![allow(deprecated)]
use zenquant::{
    how_far::{Stop, StopOnly, StopReason},
    zenpixels::{PixelFormat, PixelView},
    *,
};

const W: usize = 137;
const H: usize = 69;

fn fixture(alpha: bool, pad: usize) -> Vec<u8> {
    let mut bytes = Vec::new();
    for y in 0..H {
        for x in 0..W {
            bytes.extend([(x * 41) as u8, (y * 23) as u8, (x + y) as u8]);
            if alpha {
                bytes.push([0, 127, 128, 255][(x + y) % 4]);
            }
        }
        if y + 1 < H {
            bytes.extend(core::iter::repeat_n(0xfa, pad));
        }
    }
    bytes
}

fn frame(data: &[u8], alpha: bool, pad: usize) -> PixelView<'_> {
    let (channels, format) = if alpha {
        (4, PixelFormat::RGBA8_SRGB)
    } else {
        (3, PixelFormat::RGB8_SRGB)
    };
    PixelView::new(data, W as u32, H as u32, W * channels + pad, format).unwrap()
}

fn same(a: &QuantizeResult, b: &QuantizeResult) {
    assert_eq!(a.palette_rgba(), b.palette_rgba());
    assert_eq!(a.indices(), b.indices());
    assert_eq!(a.transparent_index(), b.transparent_index());
    assert_eq!(
        a.mpe_score().map(f32::to_bits),
        b.mpe_score().map(f32::to_bits)
    );
}

#[test]
fn active_rows_match_dense_input_and_legacy_adapters() {
    let config = QuantizeConfig::new(OutputFormat::Png)
        .with_max_colors(16)
        .with_compute_quality_metric(true);
    for alpha in [false, true] {
        let tight = fixture(alpha, 0);
        let padded = fixture(alpha, 5);
        let dense = || frame(&tight, alpha, 0);
        let strided = || frame(&padded, alpha, 5);
        let still = quantize_view(dense(), &config, None).unwrap();
        same(&still, &quantize_view(strided(), &config, None).unwrap());
        same(
            &still,
            &quantize_view_with_dispatch(strided(), &config, None)
                .unwrap()
                .0,
        );
        let pal = build_palette_views(&[strided(), dense()], &config, None).unwrap();
        same(
            &pal,
            &build_palette_views(&[dense(), dense()], &config, None).unwrap(),
        );
        let mapped = pal.remap_view(strided(), &config, None).unwrap();
        same(&mapped, &pal.remap_view(dense(), &config, None).unwrap());
        let mut temporal = pal.temporal_remapper(&config);
        let first = temporal.remap_view(strided(), None).unwrap();
        assert_eq!(first, temporal.remap_view(dense(), None).unwrap());

        if alpha {
            same(
                &still,
                &quantize_rgba_view(strided(), &config, None).unwrap(),
            );
            same(
                &mapped,
                &pal.remap_rgba_view(strided(), &config, None).unwrap(),
            );
            let rgba = build_palette_rgba_views(&[strided(), dense()], &config, None).unwrap();
            same(&pal, &rgba);
            assert_eq!(
                first,
                rgba.temporal_remapper(&config)
                    .remap_rgba_view(strided(), None)
                    .unwrap()
            );
        } else {
            assert!(matches!(
                quantize_rgba_view(dense(), &config, None)
                    .unwrap_err()
                    .error(),
                QuantizeError::UnsupportedPixelFormat
            ));
            assert!(matches!(
                pal.remap_rgba_view(dense(), &config, None)
                    .unwrap_err()
                    .error(),
                QuantizeError::UnsupportedPixelFormat
            ));
            assert!(build_palette_rgba_views(&[strided()], &config, None).is_err());
            assert!(temporal.remap_rgba_view(dense(), None).is_err());
        }
        #[cfg(feature = "imgref-interop")]
        if alpha {
            let px: &[RGBA<u8>] = bytemuck::cast_slice(&tight);
            let f = ImgRef::new(px, W, H);
            same(&still, &quantize_rgba(px, W, H, &config).unwrap());
            let legacy = build_palette_rgba(&[f, f], &config).unwrap();
            same(&pal, &legacy);
            same(&mapped, &legacy.remap_rgba(px, W, H, &config).unwrap());
            assert_eq!(
                first,
                legacy
                    .temporal_remapper(&config)
                    .remap_rgba(px, W, H)
                    .unwrap()
            );
        } else {
            let px: &[RGB<u8>] = bytemuck::cast_slice(&tight);
            let f = ImgRef::new(px, W, H);
            same(&still, &quantize(px, W, H, &config).unwrap());
            let legacy = build_palette(&[f, f], &config).unwrap();
            same(&pal, &legacy);
            same(&mapped, &legacy.remap(px, W, H, &config).unwrap());
            assert_eq!(
                first,
                legacy.temporal_remapper(&config).remap(px, W, H).unwrap()
            );
        }
    }
}

struct Timeout;
impl Stop for Timeout {
    fn check(&self) -> core::result::Result<(), StopReason> {
        Err(StopReason::TimedOut)
    }
}

fn timeout<T>(result: Result<T>) {
    assert!(matches!(
        result.err().expect("missing cancellation").error(),
        QuantizeError::Cancelled(StopReason::TimedOut)
    ));
}

#[test]
fn rejects_misinterpreted_pixels_and_stops_before_committing() {
    let data = fixture(true, 1);
    let v = || frame(&data, true, 1);
    let config = QuantizeConfig::new(OutputFormat::Gif);
    #[cfg(not(feature = "color-spaces"))]
    {
        let p3 = PixelView::from_bytes(&[0; 4], 1, 1, PixelFormat::RGBA8_DISPLAY_P3).unwrap();
        assert!(matches!(
            quantize_view(p3, &config, None).unwrap_err().error(),
            QuantizeError::UnsupportedPixelFormat
        ));
    }
    let pq = PixelView::from_bytes(
        &[0; 3],
        1,
        1,
        PixelFormat::new(
            zenquant::zenpixels::SampleLayout::RGB8,
            zenquant::zenpixels::ColorSpace::BT2100_PQ,
        )
        .unwrap(),
    )
    .unwrap();
    assert!(matches!(
        quantize_view(pq, &config, None).unwrap_err().error(),
        QuantizeError::UnsupportedPixelFormat
    ));
    let rgb = PixelView::from_bytes(&[0; 3], 1, 1, PixelFormat::RGB8_SRGB).unwrap();
    assert!(matches!(
        build_palette_views(&[v(), rgb], &config, None)
            .unwrap_err()
            .error(),
        QuantizeError::UnsupportedPixelFormat
    ));
    assert!(matches!(
        quantize_view(v(), &config.clone().with_max_pixels(Some(1)), None)
            .unwrap_err()
            .error(),
        QuantizeError::TooManyPixels { .. }
    ));
    let token = StopOnly::borrowed(&Timeout);
    let pulse: Option<&dyn how_far::Pulse> = Some(&token);
    timeout(quantize_view(v(), &config, pulse));
    timeout(build_palette_views(&[v()], &config, pulse));
    let pal = build_palette_views(&[v()], &config, None).unwrap();
    timeout(pal.remap_view(v(), &config, pulse));
    timeout(pal.remap_rgba_view(v(), &config, pulse));
    let mut temporal = pal.temporal_remapper(&config);
    let indices = temporal.remap_view(v(), None).unwrap();
    timeout(temporal.remap_view(v(), pulse));
    timeout(temporal.remap_rgba_view(v(), pulse));
    assert_eq!(indices, temporal.remap_view(v(), None).unwrap());
}

#[test]
fn scene_detection_ignores_padding_and_retries_cancelled_frames() {
    let dark = [10, 20, 30, 255].repeat(64 * 64);
    let light = [250, 240, 230, 255].repeat(64 * 64);
    let raw = [&dark, &dark, &dark, &light, &light, &light];
    let padded: Vec<Vec<_>> = raw
        .iter()
        .map(|pixels| {
            pixels
                .as_chunks::<256>()
                .0
                .iter()
                .flat_map(|row| row.iter().copied().chain([0xee]))
                .collect()
        })
        .collect();
    let frames: Vec<_> = padded
        .iter()
        .map(|px| PixelView::new(px, 64, 64, 257, PixelFormat::RGBA8_SRGB).unwrap())
        .collect();
    let cuts = detect_scene_cuts_views(&frames, None).unwrap();
    assert_eq!(cuts, [3]);
    let mut scene = SceneDetector::new();
    let mut streamed = Vec::new();
    for f in &frames {
        timeout(scene.push_view(f.reborrow(), Some(&StopOnly::borrowed(&Timeout))));
        streamed.extend(scene.push_view(f.reborrow(), None).unwrap());
    }
    streamed.extend(scene.finish());
    assert_eq!(cuts, streamed);
    #[cfg(feature = "imgref-interop")]
    {
        let refs: Vec<_> = raw
            .iter()
            .map(|data| ImgRef::new(bytemuck::cast_slice(data), 64, 64))
            .collect();
        assert_eq!(cuts, detect_scene_cuts_rgba(&refs).unwrap());
    }
    let rgb: Vec<Vec<u8>> = raw
        .iter()
        .map(|data| {
            data.as_chunks::<4>()
                .0
                .iter()
                .flat_map(|p| [p[0], p[1], p[2]])
                .collect()
        })
        .collect();
    let views: Vec<_> = rgb
        .iter()
        .map(|data| PixelView::from_bytes(data, 64, 64, PixelFormat::RGB8_SRGB).unwrap())
        .collect();
    assert_eq!(cuts, detect_scene_cuts_views(&views, None).unwrap());
    let mixed: Vec<_> = (0..frames.len())
        .map(|i| {
            if i % 2 == 0 {
                frames[i].reborrow()
            } else {
                views[i].reborrow()
            }
        })
        .collect();
    assert_eq!(cuts, detect_scene_cuts_views(&mixed, None).unwrap());
}

#[cfg(feature = "color-spaces")]
#[test]
fn non_srgb_color_spaces_quantize_remap_and_enforce_matching_spaces() {
    use zenquant::zenpixels::{
        AlphaMode, ColorSpace, CustomPrimaries, Gamma, Primaries, SampleLayout, SignalRange,
        Transfer,
    };

    let (w, h) = (48usize, 32usize);
    let mut rgb_bytes = Vec::with_capacity(w * h * 3);
    let mut rgba_bytes = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        for x in 0..w {
            let r = (x * 255 / (w - 1)) as u8;
            let g = (y * 255 / (h - 1)) as u8;
            let b = (((x + y) * 19) % 256) as u8;
            let a = if x < 4 && y < 4 {
                0
            } else if x < 12 {
                128
            } else {
                255
            };
            rgb_bytes.extend_from_slice(&[r, g, b]);
            rgba_bytes.extend_from_slice(&[r, g, b, a]);
        }
    }

    let p3_rgb = || {
        PixelView::from_bytes(&rgb_bytes, w as u32, h as u32, PixelFormat::RGB8_DISPLAY_P3).unwrap()
    };
    let p3_rgba = || {
        PixelView::from_bytes(
            &rgba_bytes,
            w as u32,
            h as u32,
            PixelFormat::RGBA8_DISPLAY_P3,
        )
        .unwrap()
    };
    let srgb_rgb =
        || PixelView::from_bytes(&rgb_bytes, w as u32, h as u32, PixelFormat::RGB8_SRGB).unwrap();
    let srgb_rgba =
        || PixelView::from_bytes(&rgba_bytes, w as u32, h as u32, PixelFormat::RGBA8_SRGB).unwrap();

    // Exact-palette P3 keeps exact bytes and preserves Display P3 color space tag.
    let exact_bytes = [255u8, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0];
    let exact_view =
        PixelView::from_bytes(&exact_bytes, 4, 1, PixelFormat::RGB8_DISPLAY_P3).unwrap();
    let exact_cfg = QuantizeConfig::new(OutputFormat::Png).with_max_colors(16);
    let exact_res = quantize_view(exact_view, &exact_cfg, None).unwrap();
    assert_eq!(exact_res.color_space(), ColorSpace::DISPLAY_P3);
    assert_eq!(exact_res.palette().len(), 4);
    for (i, chunk) in exact_bytes.as_chunks::<3>().0.iter().enumerate() {
        assert_eq!(&exact_res.palette()[exact_res.indices()[i] as usize], chunk);
    }

    // Exercise all major quality/dither/optimize paths in Display P3 (RGB & RGBA).
    let configs = [
        QuantizeConfig::new(OutputFormat::Png)
            .with_max_colors(16)
            .with_effort(Effort::Best)
            .with_compute_quality_metric(true),
        QuantizeConfig::new(OutputFormat::Png)
            .with_max_colors(16)
            .with_effort(Effort::Balanced)
            .with_compute_quality_metric(true),
        QuantizeConfig::new(OutputFormat::Png)
            .with_max_colors(16)
            .with_effort(Effort::Fast)
            .with_compute_quality_metric(true),
        QuantizeConfig::new(OutputFormat::Png)
            .with_max_colors(16)
            .with_optimize_for(OptimizeFor::Quality)
            .with_compute_quality_metric(true),
        QuantizeConfig::new(OutputFormat::Gif)
            .with_max_colors(16)
            .with_compute_quality_metric(true),
        #[cfg(feature = "joint")]
        QuantizeConfig::new(OutputFormat::PngJoint)
            .with_max_colors(16)
            .with_compute_quality_metric(true),
    ];

    for cfg in &configs {
        let res_rgb = quantize_view(p3_rgb(), cfg, None).unwrap();
        assert_eq!(res_rgb.color_space(), ColorSpace::DISPLAY_P3);
        assert!(res_rgb.mpe_score().is_some_and(f32::is_finite));

        let res_rgba = quantize_rgba_view(p3_rgba(), cfg, None).unwrap();
        assert_eq!(res_rgba.color_space(), ColorSpace::DISPLAY_P3);
        assert!(res_rgba.mpe_score().is_some_and(f32::is_finite));
        assert!(res_rgba.transparent_index().is_some());
    }

    // Display P3 quantization uses Display P3 OKLab, not sRGB OKLab.
    let cfg = QuantizeConfig::new(OutputFormat::Png).with_max_colors(12);
    let p3_res = quantize_view(p3_rgb(), &cfg, None).unwrap();
    let srgb_res = quantize_view(srgb_rgb(), &cfg, None).unwrap();
    assert_eq!(srgb_res.color_space(), ColorSpace::SRGB);
    assert_ne!(
        p3_res.palette(),
        srgb_res.palette(),
        "Display P3 and sRGB should produce distinct OKLab-clustered palettes on wide-gamut gradients"
    );

    // Multi-frame shared palette + remap_view + remap_rgba_view + TemporalRemapper in Display P3.
    let shared_rgb = build_palette_views(&[p3_rgb(), p3_rgb()], &cfg, None).unwrap();
    assert_eq!(shared_rgb.color_space(), ColorSpace::DISPLAY_P3);
    let remapped_rgb = shared_rgb
        .remap_view(
            p3_rgb(),
            &cfg.clone().with_compute_quality_metric(true),
            None,
        )
        .unwrap();
    assert_eq!(remapped_rgb.color_space(), ColorSpace::DISPLAY_P3);
    assert!(remapped_rgb.mpe_score().is_some_and(f32::is_finite));

    let mut temp_rgb = shared_rgb.temporal_remapper(&cfg);
    assert_eq!(temp_rgb.color_space(), ColorSpace::DISPLAY_P3);
    let f0 = temp_rgb.remap_view(p3_rgb(), None).unwrap();
    let f1 = temp_rgb.remap_view(p3_rgb(), None).unwrap();
    assert_eq!(f0, f1);

    let shared_rgba = build_palette_rgba_views(&[p3_rgba(), p3_rgba()], &cfg, None).unwrap();
    assert_eq!(shared_rgba.color_space(), ColorSpace::DISPLAY_P3);
    let remapped_rgba = shared_rgba.remap_rgba_view(p3_rgba(), &cfg, None).unwrap();
    assert_eq!(remapped_rgba.color_space(), ColorSpace::DISPLAY_P3);
    let mut temp_rgba = shared_rgba.temporal_remapper(&cfg);
    assert_eq!(temp_rgba.color_space(), ColorSpace::DISPLAY_P3);
    let fa0 = temp_rgba.remap_rgba_view(p3_rgba(), None).unwrap();
    let fa1 = temp_rgba.remap_rgba_view(p3_rgba(), None).unwrap();
    assert_eq!(fa0, fa1);

    // Color-space mismatch rejection across all entry points.
    assert!(matches!(
        build_palette_views(&[p3_rgb(), srgb_rgb()], &cfg, None)
            .unwrap_err()
            .error(),
        QuantizeError::UnsupportedPixelFormat
    ));
    assert!(matches!(
        build_palette_rgba_views(&[p3_rgba(), srgb_rgba()], &cfg, None)
            .unwrap_err()
            .error(),
        QuantizeError::UnsupportedPixelFormat
    ));
    assert!(matches!(
        shared_rgb
            .remap_view(srgb_rgb(), &cfg, None)
            .unwrap_err()
            .error(),
        QuantizeError::UnsupportedPixelFormat
    ));
    assert!(matches!(
        shared_rgba
            .remap_rgba_view(srgb_rgba(), &cfg, None)
            .unwrap_err()
            .error(),
        QuantizeError::UnsupportedPixelFormat
    ));
    assert!(matches!(
        temp_rgb.remap_view(srgb_rgb(), None).unwrap_err().error(),
        QuantizeError::UnsupportedPixelFormat
    ));
    assert!(matches!(
        temp_rgba
            .remap_rgba_view(srgb_rgba(), None)
            .unwrap_err()
            .error(),
        QuantizeError::UnsupportedPixelFormat
    ));

    #[cfg(feature = "rgb-interop")]
    {
        let rgb_slice: &[RGB<u8>] = bytemuck::cast_slice(&rgb_bytes);
        let rgba_slice: &[RGBA<u8>] = bytemuck::cast_slice(&rgba_bytes);
        assert!(matches!(
            shared_rgb.remap(rgb_slice, w, h, &cfg).unwrap_err().error(),
            QuantizeError::UnsupportedPixelFormat
        ));
        assert!(matches!(
            shared_rgba
                .remap_rgba(rgba_slice, w, h, &cfg)
                .unwrap_err()
                .error(),
            QuantizeError::UnsupportedPixelFormat
        ));
        assert!(matches!(
            temp_rgb.remap(rgb_slice, w, h).unwrap_err().error(),
            QuantizeError::UnsupportedPixelFormat
        ));
        assert!(matches!(
            temp_rgba.remap_rgba(rgba_slice, w, h).unwrap_err().error(),
            QuantizeError::UnsupportedPixelFormat
        ));
    }

    // BT.2020, AdobeRGB (Gamma 2.2), Linear sRGB, and custom PNG gAMA+cHRM spaces.
    let custom_primaries =
        CustomPrimaries::new((0.64, 0.33), (0.21, 0.71), (0.15, 0.06), (0.3127, 0.3290)).unwrap();
    let custom_cs = ColorSpace::rgb_custom(
        custom_primaries,
        Transfer::Gamma(Gamma::new(2.2).unwrap()),
        SignalRange::Full,
        AlphaMode::None,
        None,
    );
    let adobe_cs = ColorSpace::SRGB
        .with_primaries(Primaries::AdobeRgb)
        .with_transfer(Transfer::Gamma(Gamma::new(2.2).unwrap()));
    let bt2020_sdr = ColorSpace::SRGB
        .with_primaries(Primaries::Bt2020)
        .with_transfer(Transfer::Bt709);
    for cs in [bt2020_sdr, ColorSpace::LINEAR_SRGB, adobe_cs, custom_cs] {
        let fmt = PixelFormat::new(SampleLayout::RGB8, cs.clone()).unwrap();
        let view = PixelView::from_bytes(&rgb_bytes, w as u32, h as u32, fmt).unwrap();
        let res = quantize_view(view, &cfg, None).unwrap();
        assert_eq!(res.color_space(), cs);
        assert_eq!(res.indices().len(), w * h);
        assert!(!res.palette().is_empty());
    }
}
