//! Run this target with --no-default-features to exercise the native storage
//! types in a library build without either interop adapter.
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
    let p3 = PixelView::from_bytes(&[0; 4], 1, 1, PixelFormat::RGBA8_DISPLAY_P3).unwrap();
    assert!(matches!(
        quantize_view(p3, &config, None).unwrap_err().error(),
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
    let mut temporal = pal.temporal_remapper(&config);
    let indices = temporal.remap_view(v(), None).unwrap();
    timeout(temporal.remap_view(v(), pulse));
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
