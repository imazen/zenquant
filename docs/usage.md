# Using zenquant

[Quick start](../README.md#quick-start)

Zenquant groups colors in OKLab. Perceptual masking weights help preserve
smooth gradients, and format-specific palette sorting and dithering help
compress the indexed output.

## Input pixel types

`quantize` and `quantize_rgba` take typed RGB8 and RGBA8 pixel slices.

The element types `rgb::RGB<u8>` / `rgb::RGBA<u8>` are re-exported as
`zenquant::RGB` / `zenquant::RGBA`. If you already hold a flat `Vec<u8>` (3 bytes
per RGB pixel, 4 per RGBA), reinterpret it in place with the `rgb` crate's
`FromSlice` adapter — no copy, no allocation:

```rust
use rgb::FromSlice; // brings `as_rgb` / `as_rgba` into scope

// RGB: width * height * 3 bytes
let pixels: &[rgb::RGB<u8>] = rgb_bytes.as_rgb();

// RGBA: width * height * 4 bytes
let pixels_rgba: &[rgb::RGBA<u8>] = rgba_bytes.as_rgba();
```

Add `rgb = "0.8.53"` (the same `rgb` crate zenquant depends on) as a direct
dependency so these element types — and the `FromSlice` adapter — are in scope.

## Quantize RGBA (GIF with transparency)

```rust
use zenquant::{QuantizeConfig, OutputFormat};
use rgb::FromSlice;

// `rgba_bytes` is a Vec<u8> of width * height * 4 bytes
let pixels: &[rgb::RGBA<u8>] = rgba_bytes.as_rgba();

let config = QuantizeConfig::new(OutputFormat::Gif);
let result = zenquant::quantize_rgba(pixels, width, height, &config).unwrap();

// Reading the result:
let palette: &[[u8; 3]] = result.palette();        // sRGB triples
let palette_rgba: &[[u8; 4]] = result.palette_rgba(); // same entries, with alpha
let indices: &[u8] = result.indices();             // one index per pixel, row-major

// Binary transparency: one palette entry reserved for transparent pixels
if let Some(idx) = result.transparent_index() {    // Option<u8>
    // pixels with alpha == 0 map to this index
}
```

`palette()` returns `&[[u8; 3]]` even on the RGBA path; use `palette_rgba()`
(`&[[u8; 4]]`) when you need the per-entry alpha, or `alpha_table()`
(`Option<Vec<u8>>`) for a PNG `tRNS` chunk.

## Write an indexed PNG

```rust
use zenquant::{QuantizeConfig, OutputFormat};
use rgb::FromSlice;

let pixels: &[rgb::RGB<u8>] = rgb_bytes.as_rgb();

let config = QuantizeConfig::new(OutputFormat::Png);
let result = zenquant::quantize(pixels, width, height, &config).unwrap();

let mut encoder = png::Encoder::new(file, width as u32, height as u32);
encoder.set_color(png::ColorType::Indexed);
encoder.set_depth(png::BitDepth::Eight);
encoder.set_palette(result.palette().iter().flat_map(|c| *c).collect::<Vec<_>>());

if let Some(trns) = result.alpha_table() {
    encoder.set_trns(trns);
}

let mut writer = encoder.write_header().unwrap();
writer.write_image_data(result.indices()).unwrap();
```

## Shared palette for animations

Build one palette from multiple frames, then remap each frame against it:

```rust
use zenquant::{ImgRef, OutputFormat, QuantizeConfig, QuantizeError};

let config = QuantizeConfig::new(OutputFormat::Gif);

// `frame_data` is a slice of per-frame RGBA pixel buffers: &[&[rgb::RGBA<u8>]]
// (use `rgb::FromSlice::as_rgba` to get each &[rgb::RGBA<u8>] from a Vec<u8>).
// Build a shared palette from representative frames:
let frames: Vec<ImgRef<'_, rgb::RGBA<u8>>> = frame_data.iter()
    .map(|&pixels| ImgRef::new(pixels, width, height))
    .collect();
let shared = zenquant::build_palette_rgba(&frames, &config).unwrap();

// Remap each frame with temporal locking to eliminate dither shimmer
let mut remapper = shared.temporal_remapper(&config);
for &frame_pixels in frame_data {
    let indices = remapper.remap_rgba(frame_pixels, width, height).unwrap();
    // remapper.palette() is the same across all frames
    // static regions stay locked to the previous frame's indices
}
```

For multi-scene animations or video, use `detect_scene_cuts_rgba` (or streaming
`SceneDetector`) to split shared palettes at scene boundaries while ignoring
single-frame flashes:

```rust
let cuts = zenquant::detect_scene_cuts_rgba(&frames).unwrap();
// Build one shared palette per scene slice between `cuts`
```

For stateless per-frame remapping with an estimated quality floor, use
`remap_rgba` with `with_min_ssim2`.
When the estimate falls below that floor, the encoder can fall back to
truecolor for that frame.

```rust
let remap_config = config.clone().with_min_ssim2(75.0);

for &frame_pixels in frame_data {
    match shared.remap_rgba(frame_pixels, width, height, &remap_config) {
        Ok(result) => {
            let ssim2 = result.ssimulacra2_estimate().unwrap();
            // encode as indexed
        }
        Err(error) => match error.error() {
            QuantizeError::QualityNotMet { min_ssim2, achieved_ssim2 } => {
                // this frame needs truecolor (wanted `min_ssim2`, got `achieved_ssim2`)
            }
            _ => panic!("{error}"),
        },
    }
}
```

## Quality targets

`with_target_ssim2` selects a tuning preset based on a target estimated
SSIMULACRA2 score. Use `with_min_ssim2` to enforce a floor on the estimate.

```rust
use zenquant::{QuantizeConfig, OutputFormat};

// Pick compression settings for an estimated SSIMULACRA2 target of 80.
let config = QuantizeConfig::new(OutputFormat::Png)
    .with_max_colors(256)
    .with_target_ssim2(80.0);

let result = zenquant::quantize(&pixels, width, height, &config).unwrap();

// Quality metrics are computed automatically when a target is set
let ssim2 = result.ssimulacra2_estimate().unwrap(); // 100 means identical
let ba = result.butteraugli_estimate().unwrap();       // 0+, lower = better
```

An estimate below the configured floor returns `QuantizeError::QualityNotMet`. An animation encoder can use this result to decide when to fall back to truecolor.

```rust
use zenquant::{QuantizeConfig, QuantizeError, OutputFormat};

let config = QuantizeConfig::new(OutputFormat::Png)
    .with_max_colors(256)
    .with_min_ssim2(75.0);

match zenquant::quantize(&pixels, width, height, &config) {
    Ok(result) => { /* quality met, use indexed */ }
    Err(error) => match error.error() {
        QuantizeError::QualityNotMet { min_ssim2, achieved_ssim2 } => {
            // Fall back to truecolor for this frame
        }
        _ => { /* other error */ }
    },
}
```

Quality metrics and `with_min_ssim2` enforcement also work on the `remap()` path, so you get per-frame quality measurement when using shared palettes for animation.

## Effort, optimization target, and dithering

```rust
use zenquant::{Dither, Effort, OptimizeFor, OutputFormat, QuantizeConfig};

// Effort controls CPU budget independently of the output goal:
// Fast uses uniform weights and histogram-level refinement.
let fast = QuantizeConfig::new(OutputFormat::Png).with_effort(Effort::Fast);

// Balanced adds AQ masking and two pixel-level refinement iterations.
let balanced = QuantizeConfig::new(OutputFormat::Png).with_effort(Effort::Balanced);

// Best adds eight pixel-level refinement iterations and DP / joint optimization.
let best = QuantizeConfig::new(OutputFormat::Png).with_effort(Effort::Best);

// OptimizeFor selects the visual quality vs compressed size goal:
let quality = QuantizeConfig::new(OutputFormat::Png)
    .with_optimize_for(OptimizeFor::Quality);

// OptimizeFor::Size works across Gif, Png (with `joint` at Effort::Best), and WebpLossless.
let small = QuantizeConfig::new(OutputFormat::Png)
    .with_effort(Effort::Best)
    .with_optimize_for(OptimizeFor::Size);

// Override the dithering algorithm directly if desired:
let ordered = QuantizeConfig::new(OutputFormat::Png)
    .with_dither(Dither::Ordered);
```

When `target_ssim2` is set, it overrides the effort preset, run priority, and dither strength with auto-tuned values based on calibrated compression tier data.

## Output formats

The `OutputFormat` controls palette sorting and dither tuning for each format's compression algorithm:

- **`Gif`** — LZW compression. Delta-minimize palette sort + post-remap frequency reorder. Binary transparency.
- **`Png`** — Deflate + scanline filters. Luminance sort for spatial locality. Full alpha via tRNS. Combine with `.with_joint(true)` or `.with_optimize_for(OptimizeFor::Size)` (with the `joint` feature) to enable the AQ-masked 2D rate-distortion DEFLATE post-pass.
- **`WebpLossless`** — VP8L delta palette encoding. Delta-minimize sort.
- **`PngJoint` / `PngMinSize` (deprecated)** — legacy aliases for `OutputFormat::Png` with `with_joint(true)` or `OptimizeFor::Size` (retained for compatibility).

## Resource limits

`quantize`/`quantize_rgba` allocate several full-image scratch buffers sized from the input dimensions. To bound that, every config carries a pixel-count cap, checked before allocating scratch buffers.

```rust
use zenquant::{QuantizeConfig, QuantizeError, OutputFormat};

// Default cap is 120 million pixels. This caps images at 64 million pixels.
let config = QuantizeConfig::new(OutputFormat::Png)
    .with_max_pixels(Some(64_000_000));
// .with_max_pixels(None)                     // disable the cap entirely

match zenquant::quantize(&pixels, width, height, &config) {
    Err(error) => match error.error() {
        QuantizeError::TooManyPixels { pixels, max } => {
            // width * height (`pixels`) exceeded `max`
        }
        _ => { /* other error */ }
    },
    Ok(result) => { /* within the limit */ }
}
```

## Errors and cancellation

Fallible operations return `zenquant::Result<T>` with a `whereat::At<QuantizeError>`
error. Match on `error.error()` to inspect the variant. Format
`error.full_trace()` to log the error message, source locations, and context.
The dispatch API exposes the same traced error in `DispatchError::error`.

`quantize_with_stop` and `quantize_rgba_with_stop` take an
[`enough::Stop`](https://github.com/imazen/enough) token and propagate a traced
`QuantizeError::Cancelled` when a checkpoint observes a stop. The shared
palette builders and remap methods also accept a stop token via
their `_with_stop` entry points.

```rust
use zenquant::QuantizeError;

// stop is an &dyn enough::Stop supplied by the caller.
match zenquant::quantize_with_stop(&pixels, width, height, &config, stop) {
    Ok(result) => { /* finished before cancellation */ }
    Err(error) => {
        match error.error() {
            QuantizeError::Cancelled(reason) => { /* stop fired */ }
            _ => { /* other error */ }
        }
        eprintln!("{}", error.full_trace());
    }
}
```
