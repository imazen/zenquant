use super::*;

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
            .with_effort(Effort::Best)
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
        let config = QuantizeConfig::new(OutputFormat::Png).with_effort(Effort::Fast);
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
            batch::detect_exact_palette_multi_rgb(&[frame], 1, &stop).unwrap(),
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
            batch::detect_exact_palette_multi_rgb(&[rgb_frame], 1, &enough::Unstoppable).unwrap(),
            Some(vec![RGB::new(0, 0, 255)])
        );
        assert_eq!(
            batch::detect_exact_palette_multi_rgba(&[rgba_frame], 1, &enough::Unstoppable).unwrap(),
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
            QuantizeConfig::new(OutputFormat::Png).with_effort(Effort::Best),
            QuantizeConfig::new(OutputFormat::Png).with_effort(Effort::Balanced),
            QuantizeConfig::new(OutputFormat::Png).with_effort(Effort::Fast),
            QuantizeConfig::new(OutputFormat::Png).with_target_ssim2(78.0),
            QuantizeConfig::new(OutputFormat::Png).with_target_ssim2(55.0),
            with_mode(
                QuantizeConfig::new(OutputFormat::Png).with_effort(Effort::Best),
                dither::DitherMode::BlueNoise,
            ),
            with_mode(
                QuantizeConfig::new(OutputFormat::Png).with_effort(Effort::Best),
                dither::DitherMode::Ordered,
            ),
            with_mode(
                QuantizeConfig::new(OutputFormat::Png).with_effort(Effort::Best),
                dither::DitherMode::None,
            ),
            QuantizeConfig::new(OutputFormat::Png)
                .with_effort(Effort::Best)
                .with_max_colors(16),
            #[cfg(feature = "joint")]
            QuantizeConfig::new(OutputFormat::Png)
                .with_joint(true)
                .with_effort(Effort::Best),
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
                    .with_effort(Effort::Best)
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
        let gif_cfg = QuantizeConfig::new(OutputFormat::Gif).with_effort(Effort::Best);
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
