use super::*;
use crate::Effort;
use crate::{OutputFormat, build_palette, build_palette_rgba};
use imgref::ImgRef;

#[test]
fn static_dithered_gradient_locks_completely_across_motion() {
    let (w, h) = (64, 64);
    let make_frame = |box_y: usize| -> Vec<crate::packed::Rgb8> {
        let mut px = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                if x < 12 && y >= box_y && y < box_y + 12 {
                    px.push(crate::packed::Rgb8::new(250, 220, 40));
                } else {
                    // Smooth gradient that requires dithering with 16 colors
                    px.push(crate::packed::Rgb8::new(
                        (40 + x * 2) as u8,
                        (60 + y * 2) as u8,
                        140,
                    ));
                }
            }
        }
        px
    };

    let f0 = make_frame(4);
    let f1 = make_frame(28);
    let cfg = QuantizeConfig::new(OutputFormat::Gif)
        .with_effort(Effort::Best)
        .with_max_colors(16);
    let refs = [ImgRef::new(&f0, w, h), ImgRef::new(&f1, w, h)];
    let shared = build_palette(&refs, &cfg).unwrap();

    let mut remapper = shared.temporal_remapper(&cfg).with_tolerance(0.0);
    let i0 = remapper.remap(&f0, w, h).unwrap();
    let i1 = remapper.remap(&f1, w, h).unwrap();

    // Every pixel on the right half (x >= 16) is identical between f0 and f1
    // and MUST remain 100% locked even with Viterbi active!
    let mut flipped = 0usize;
    for y in 0..h {
        for x in 16..w {
            if i0[y * w + x] != i1[y * w + x] {
                flipped += 1;
            }
        }
    }
    assert_eq!(
        flipped, 0,
        "static dithered region should have zero shimmer"
    );
}

#[test]
fn slow_fade_unlocks_without_ghosting() {
    let (w, h) = (32, 32);
    let dark = vec![crate::packed::Rgb8::new(30, 30, 30); w * h];
    let bright = vec![crate::packed::Rgb8::new(220, 220, 220); w * h];
    let cfg = QuantizeConfig::new(OutputFormat::Png)
        .with_effort(Effort::Fast)
        .with_max_colors(16);
    let shared = build_palette(
        &[ImgRef::new(&dark, w, h), ImgRef::new(&bright, w, h)],
        &cfg,
    )
    .unwrap();
    let mut remapper = shared.temporal_remapper(&cfg).with_tolerance(0.005);

    let mut last = Vec::new();
    // Ramp by +2 sRGB per frame for 80 frames (30 -> 188)
    for step in 0..80u8 {
        let v = 30 + step * 2;
        let frame = vec![crate::packed::Rgb8::new(v, v, v); w * h];
        last = remapper.remap(&frame, w, h).unwrap();
    }
    let pal = remapper.palette();
    let mean_r: f32 = last.iter().map(|&i| pal[i as usize][0] as f32).sum::<f32>() / (w * h) as f32;
    assert!(
        mean_r > 160.0,
        "slow fade must unlock and track target brightness (188), got mean_r={mean_r}"
    );
}

#[test]
fn rgba_transparency_transitions_and_full_alpha() {
    let (w, h) = (32, 32);
    let mut f0 = vec![crate::packed::Rgba8::new(40, 120, 200, 255); w * h];
    let mut f1 = vec![crate::packed::Rgba8::new(40, 120, 200, 255); w * h];
    // Left quarter transparent in f0, semi-transparent in f1; middle semi in f0, transparent in f1
    for y in 0..h {
        for x in 0..8 {
            f0[y * w + x] = crate::packed::Rgba8::new(0, 0, 0, 0);
            f1[y * w + x] = crate::packed::Rgba8::new(220, 80, 40, 128);
        }
        for x in 8..16 {
            f0[y * w + x] = crate::packed::Rgba8::new(220, 80, 40, 128);
            f1[y * w + x] = crate::packed::Rgba8::new(0, 0, 0, 0);
        }
    }
    let cfg = QuantizeConfig::new(OutputFormat::Png)
        .with_effort(Effort::Balanced)
        .with_max_colors(32);
    let shared =
        build_palette_rgba(&[ImgRef::new(&f0, w, h), ImgRef::new(&f1, w, h)], &cfg).unwrap();
    let tidx = shared.transparent_index().expect("transparent slot");

    let mut remapper = shared.temporal_remapper(&cfg);
    let i0 = remapper.remap_rgba(&f0, w, h).unwrap();
    let i1 = remapper.remap_rgba(&f1, w, h).unwrap();

    assert_eq!(i0[0], tidx);
    assert_ne!(i1[0], tidx, "transparent -> semi-transparent must unlock");
    assert_ne!(i0[10], tidx);
    assert_eq!(
        i1[10], tidx,
        "semi-transparent -> transparent must become transparent"
    );
    // Static opaque right half stays locked
    assert_eq!(i0[20], i1[20]);
}

#[test]
fn reference_staging_can_stop_mid_batch_sequence_and_retry() {
    use core::sync::atomic::{AtomicUsize, Ordering};
    struct Timeout(AtomicUsize);
    impl enough::Stop for Timeout {
        fn check(&self) -> core::result::Result<(), enough::StopReason> {
            if self.0.fetch_add(1, Ordering::Relaxed) == 1 {
                return Err(enough::StopReason::TimedOut);
            }
            Ok(())
        }
    }

    let previous = vec![7u8; POLL_PIXELS + 1];
    let mut staging = Vec::new();
    for source in [None, Some(previous.as_slice())] {
        let stop = Timeout(AtomicUsize::new(0));
        let err = stage_reference(&mut staging, source, previous.len(), 0, &stop).unwrap_err();
        assert!(matches!(
            err.error(),
            QuantizeError::Cancelled(enough::StopReason::TimedOut)
        ));
        assert_eq!(staging.len(), POLL_PIXELS);
        assert_eq!(stop.0.load(Ordering::Relaxed), 2);
        stage_reference(&mut staging, Some(&previous), previous.len(), 0, &stop).unwrap();
        assert_eq!(staging, previous);
    }
}

#[test]
fn cancelled_frame_preserves_committed_state() {
    struct AlwaysStop;
    impl enough::Stop for AlwaysStop {
        fn check(&self) -> core::result::Result<(), enough::StopReason> {
            Err(enough::StopReason::Cancelled)
        }
    }
    let (w, h) = (32, 32);
    let f0 = vec![crate::packed::Rgb8::new(100, 150, 200); w * h];
    let f1 = vec![crate::packed::Rgb8::new(220, 60, 40); w * h];
    let cfg = QuantizeConfig::new(OutputFormat::Png).with_max_colors(16);
    let shared = build_palette(&[ImgRef::new(&f0, w, h), ImgRef::new(&f1, w, h)], &cfg).unwrap();
    let mut remapper = shared.temporal_remapper(&cfg);

    let i0 = remapper.remap(&f0, w, h).unwrap();
    let err = remapper
        .remap_with_stop(&f1, w, h, &AlwaysStop)
        .unwrap_err();
    assert!(matches!(err.error(), QuantizeError::Cancelled(_)));
    // Re-remapping f0 after cancelled f1 must still lock cleanly to i0
    let i0_again = remapper.remap(&f0, w, h).unwrap();
    assert_eq!(i0, i0_again);
}

#[test]
fn rejects_nonfinite_tolerance() {
    let f0 = vec![crate::packed::Rgb8::new(10, 20, 30); 16];
    let cfg = QuantizeConfig::new(OutputFormat::Png).with_max_colors(8);
    let shared = build_palette(&[ImgRef::new(&f0, 4, 4)], &cfg).unwrap();
    let mut remapper = shared.temporal_remapper(&cfg).with_tolerance(f32::NAN);
    let err = remapper.remap(&f0, 4, 4).unwrap_err();
    assert!(matches!(
        err.error(),
        QuantizeError::InvalidQualityScore {
            setting: "temporal_tolerance",
            ..
        }
    ));
}

#[test]
fn b2_temporal_remapper_never_writes_transparent_index_for_opaque_rgb() {
    use crate::{Dither, OptimizeFor};

    let (w, h) = (64, 64);
    let mut rgba_pal_src = Vec::with_capacity(w * h);
    let mut rgb_dark = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            if x < 4 && y < 4 {
                rgba_pal_src.push(crate::packed::Rgba8::new(0, 0, 0, 0));
            } else {
                let v = ((x + y) / 4).min(60) as u8;
                rgba_pal_src.push(crate::packed::Rgba8::new(v, v / 2, v / 3, 255));
            }
            let d = ((x + y) / 6).min(36) as u8;
            rgb_dark.push(crate::packed::Rgb8::new(d, d / 2, d / 3));
        }
    }

    for fmt in [OutputFormat::Gif, OutputFormat::Png] {
        let pal_cfg = QuantizeConfig::new(fmt).with_max_colors(16);
        let shared = build_palette_rgba(&[ImgRef::new(&rgba_pal_src, w, h)], &pal_cfg).unwrap();
        let tidx = shared.transparent_index().expect("transparent slot");

        for dither in [
            Dither::Auto,
            Dither::None,
            Dither::OrderedIgn,
            Dither::BlueNoise,
            Dither::FloydSteinberg,
            Dither::FloydSteinbergIgn,
            Dither::Ordered,
            Dither::OrderedFast,
        ] {
            let cfg = QuantizeConfig::new(fmt)
                .with_optimize_for(OptimizeFor::Size)
                .with_dither(dither);
            let mut tr = shared.temporal_remapper(&cfg);
            let idx = tr.remap(&rgb_dark, w, h).unwrap();
            let holes = idx.iter().filter(|&&i| i == tidx).count();
            assert_eq!(
                holes, 0,
                "TemporalRemapper::remap wrote {holes} transparent holes ({fmt:?}, {dither:?})"
            );
        }
    }
}

#[test]
fn h3_first_frame_temporal_parity_with_remap() {
    use crate::{Dither, OptimizeFor};

    let (w, h) = (48, 32);
    let mut rgb = Vec::with_capacity(w * h);
    let mut rgba_bin = Vec::with_capacity(w * h);
    let mut rgba_full = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let r = (x * 5) as u8;
            let g = (y * 7) as u8;
            let b = ((x * 3 + y * 5) % 256) as u8;
            rgb.push(crate::packed::Rgb8::new(r, g, b));
            let a_bin = if x < 4 && y < 4 { 0 } else { 255 };
            rgba_bin.push(crate::packed::Rgba8::new(r, g, b, a_bin));
            let a_full = if x < 4 && y < 4 {
                0
            } else if x < 24 {
                255
            } else {
                (64 + ((x * 7 + y * 3) % 160)) as u8
            };
            rgba_full.push(crate::packed::Rgba8::new(r, g, b, a_full));
        }
    }

    let pal_rgb = build_palette(
        &[ImgRef::new(&rgb, w, h)],
        &QuantizeConfig::new(OutputFormat::Png).with_max_colors(16),
    )
    .unwrap();
    let pal_bin = build_palette_rgba(
        &[ImgRef::new(&rgba_bin, w, h)],
        &QuantizeConfig::new(OutputFormat::Gif).with_max_colors(16),
    )
    .unwrap();
    let pal_full = build_palette_rgba(
        &[ImgRef::new(&rgba_full, w, h)],
        &QuantizeConfig::new(OutputFormat::Png).with_max_colors(16),
    )
    .unwrap();

    for dither in [
        Dither::Ordered,
        Dither::OrderedFast,
        Dither::OrderedIgn,
        Dither::BlueNoise,
    ] {
        for opt in [
            OptimizeFor::Quality,
            OptimizeFor::Balanced,
            OptimizeFor::Size,
        ] {
            for effort in [Effort::Fast, Effort::Balanced, Effort::Best] {
                let cfg_png = QuantizeConfig::new(OutputFormat::Png)
                    .with_effort(effort)
                    .with_optimize_for(opt)
                    .with_dither(dither);
                let r_rgb = pal_rgb.remap(&rgb, w, h, &cfg_png).unwrap();
                let mut tr_rgb = pal_rgb.temporal_remapper(&cfg_png);
                assert_eq!(
                    tr_rgb.remap(&rgb, w, h).unwrap(),
                    r_rgb.indices(),
                    "RGB frame-0 mismatch: {dither:?} {opt:?} {effort:?}"
                );

                let cfg_gif = QuantizeConfig::new(OutputFormat::Gif)
                    .with_effort(effort)
                    .with_optimize_for(opt)
                    .with_dither(dither);
                let r_bin = pal_bin.remap_rgba(&rgba_bin, w, h, &cfg_gif).unwrap();
                let mut tr_bin = pal_bin.temporal_remapper(&cfg_gif);
                assert_eq!(
                    tr_bin.remap_rgba(&rgba_bin, w, h).unwrap(),
                    r_bin.indices(),
                    "binary RGBA frame-0 mismatch: {dither:?} {opt:?} {effort:?}"
                );

                let r_full = pal_full.remap_rgba(&rgba_full, w, h, &cfg_png).unwrap();
                let mut tr_full = pal_full.temporal_remapper(&cfg_png);
                assert_eq!(
                    tr_full.remap_rgba(&rgba_full, w, h).unwrap(),
                    r_full.indices(),
                    "full-alpha RGBA frame-0 mismatch: {dither:?} {opt:?} {effort:?}"
                );
            }
        }
    }
}
