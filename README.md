# <img src="https://raw.githubusercontent.com/imazen/zenquant/main/assets/icon.svg" width="32" height="32" align="absmiddle" alt=""> zenquant

<!-- crates.io:skip-start -->
[![CI](https://img.shields.io/github/actions/workflow/status/imazen/zenquant/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/imazen/zenquant/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/zenquant?style=flat-square)](https://crates.io/crates/zenquant)
[![docs.rs](https://img.shields.io/docsrs/zenquant/latest?style=flat-square)](https://docs.rs/zenquant/latest/zenquant/)
[![deps.rs](https://deps.rs/crate/zenquant/latest/status.svg?style=flat-square)](https://deps.rs/crate/zenquant)
[![MSRV](https://img.shields.io/badge/MSRV-1.93-52525b?style=flat-square)](https://github.com/imazen/zenquant/blob/main/Cargo.toml)
[![codecov](https://img.shields.io/codecov/c/github/imazen/zenquant/main?style=flat-square)](https://codecov.io/gh/imazen/zenquant)
[![crates.io downloads](https://img.shields.io/crates/d/zenquant?style=flat-square)](https://crates.io/crates/zenquant)
<!-- crates.io:skip-end -->

<a href="#license--support">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://www.imazen.io/badges/zenquant-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://www.imazen.io/badges/zenquant-light.svg">
    <img alt="Imazen Tier 1 support, evolving API, safe Rust, no_std, supported targets and licensing" src="https://www.imazen.io/badges/zenquant.svg">
  </picture>
</a>

zenquant converts truecolor images into palettes of up to 256 colors, using perceptual masking to preserve subtle gradients and format-specific tuning to reduce indexed image size.

Pure safe-Rust · `no_std` + `alloc` · Rust 1.93 · x86-64, AArch64 and wasm32 SIMD · commercial or AGPL-3.0

## Quick start

```toml
[dependencies]
zenquant = "0.3.0"
```

```rust
use zenquant::{OutputFormat, QuantizeConfig, RGB};

fn main() -> zenquant::Result<()> {
    let pixels = [RGB::new(255, 0, 0), RGB::new(0, 0, 255)];
    let config = QuantizeConfig::new(OutputFormat::Png);
    let indexed = zenquant::quantize(&pixels, 2, 1, &config)?;

    assert_eq!(indexed.palette().len(), 2);
    assert_eq!(indexed.indices().len(), pixels.len());
    Ok(())
}
```

## Status

**Preview.** APIs can change in 0.x minor releases. Zenquant accepts decoded RGB8 and RGBA8 pixels and returns a palette and row-major indices. Use a codec such as [zenpng], [zengif], or [zenwebp] to read and write files. [Changelog](https://github.com/imazen/zenquant/blob/main/CHANGELOG.md)

## Usage

Use `quantize_view(view, &config, None)` with a zenpixels `PixelView` in
sRGB RGB8 or straight sRGB RGBA8 (or any SDR parametric RGB color space such
as Display P3, BT.2020, AdobeRGB, or custom PNG `gAMA`/`cHRM` when the
opt-in `color-spaces` feature is enabled). For animations use
`build_palette_views`, `TemporalRemapper::remap_view` and
`SceneDetector::push_view`. Packed frames are borrowed. Palette and scene
scans skip padding directly. A strided frame needs one tight copy for
single-image quantization or remapping. Pass
`Some(&how_far::StopOnly::borrowed(stop))` to cancel with a stop token.
Encoders that always supply RGBA8 can use `quantize_rgba_view`,
`build_palette_rgba_views`, `QuantizeResult::remap_rgba_view` and
`TemporalRemapper::remap_rgba_view` to keep unused RGB kernels out of the
binary.

- **Transparency and animation.** Use `quantize_rgba` for per-entry alpha or GIF transparency. Use `build_palette_rgba` with `QuantizeResult::temporal_remapper` for shimmer-free frame remapping, and `SceneDetector` / `detect_scene_cuts_rgba` to split palettes at scene cuts.
- **Effort, optimization goal, and dithering.** Separate compute budget (`Effort::Fast`, `Balanced`, `Best` via `with_effort`) from output goal (`OptimizeFor::Balanced`, `Quality`, or `Size` via `with_optimize_for`), toggle PNG joint DEFLATE optimization with `with_joint(true)` (`joint` feature), or choose a dithering strategy directly with `with_dither` (`Dither::Ordered`, `OrderedFast`, `FloydSteinbergIgn`, `None`, etc.).
- **Quality targets and resource limits.** Auto-tune to an estimated quality target with `with_target_ssim2`, enforce a floor with `with_min_ssim2`, and cap input size with `with_max_pixels` (default 120 million pixels).
- **Errors and cancellation.** `zenquant::Result<T>` carries `whereat::At<QuantizeError>`. Use `error.error()` to inspect the variant and `error.full_trace()` to log the origin and context. The `*_with_stop` entry points accept an `enough::Stop` token and record where a stop was observed.

[Usage guide and examples](https://github.com/imazen/zenquant/blob/main/docs/usage.md)

## Features

- `std` (default) enables standard-library integrations in math and error tracing. Use `default-features = false` for `no_std` + `alloc`.
- `rgb-interop` enables the `rgb` slice APIs. `imgref-interop` (default) includes it and adds the `ImgRef` adapters. With defaults disabled, enable the adapters you use explicitly. The native view API needs neither feature.
- `joint` enables joint index selection and DEFLATE optimization for indexed PNG.
- `color-spaces` (opt-in, powered by `zenpixels-convert`) enables non-sRGB SDR parametric RGB views (Display P3, BT.2020, AdobeRGB, Linear RGB, and custom `gAMA`/`cHRM`) while keeping palette bytes in their native color space.

<!-- crates.io:skip-start -->
## Benchmarks

The historical March 2026 comparison measures palette quality and encoded PNG and GIF sizes across five quantizers on 50 images. The visual comparison includes the original images, per-image scores, and zoomable output.

[Results and reproduction](https://github.com/imazen/zenquant/blob/main/benchmarks/README.md) · [Interactive comparison](https://imageflow-resources.s3.us-west-2.amazonaws.com/demos/zenquant/2026-03-04/index.html)
<!-- crates.io:skip-end -->

## AI-Generated Code Notice

Developed with AI coding assistance. Not all code has been manually line-reviewed; review critical paths before production use.

## License & Support

**Imazen-Supported Tier 1** · **Evolving API**

Imazen has maintained open-source imaging software since 2011. Commercial licenses and support plans help fund its continued maintenance.

**Engineering & QA.** CI checks Rust 1.93 and tests across Linux, macOS, and Windows. Coverage and versioned output-parity checks run on GitHub Actions.

- **Commercial permissive ($1+).** Eligible startups and open-source projects can get a $1 license. Subscription pricing scales by organization size and includes commercial use under Apache-like terms. [Commercial license](https://github.com/imazen/zenquant/blob/main/LICENSE-COMMERCIAL) · [Pricing and 60-day trial](https://www.imazen.io/pricing)
- **AGPL-3.0.** Use under the GNU Affero General Public License. [License text](https://github.com/imazen/zenquant/blob/main/LICENSE-AGPL3)

### Production Supply Chain

- **Imazen-maintained.** `zenpixels` (plus optional `zenpixels-convert` under `color-spaces`) provides pixel views and color-space definitions. `linear-srgb` and `magemath` handle color math. `archmage` and `magetypes` provide SIMD dispatch and vector types. `how-far` and `enough` provide cooperative cancellation, and `whereat` records error locations.
- **External direct dependencies.** `bytemuck` provides safe pixel casts. `num-traits` exposes portable math backed by `libm` for `no_std`. `thiserror` (and `thiserror-impl`) derives error implementations. Optional `rgb` and `imgref` provide slice and strided image adapters.
- **Transitive dependencies.** `safe_unaligned_simd` supplies SIMD loads and stores; remaining transitive crates handle compile-time macros and platform CPU feature detection.

## Part of the Imazen Ecosystem

| | |
|:--|:--|
| **Codecs** ¹ | [zenjpeg] · [zenpng] · [zenwebp] · [zengif] · [zenavif] · [zenjxl] · [zenjxl-decoder] · [jxl-encoder] · [zenbitmaps] · [zentiff] |
| Internals & compression | [rav1d-safe] · [zenavif-parse] · [zenavif-serialize] · [zenav1-svt] · [zenflate] · [zenzstd] · [zenhash] |
| Processing & color | [zenresize] · **zenquant** · [zenblend] · [zenfilters] · [zensally] · [zentone] · [zenpixels] · [zenpixels-convert] · [linear-srgb] · [garb] · [zenyuv] · [lcms] |
| Pipeline, metrics & ML | [zenpipe] · [zencodec] · [zencodecs] · [zenlayout] · [zennode] · [zenwasm] · [zensim] · [zensim-regress] · [fast-ssim2] · [butteraugli] · [zenanalyze] · [zenpredict] · [zenpicker] · [zenanalyze-api] · [imazen-26] |
| Rust foundations | [archmage] · [magetypes] · [magemath] · [enough] · [how-far] · [how-far-really] · [whereat] · [zenbench] · [winarm-cpufeatures] · [cargo-copter] · [cargo-read] |
| Products & catalog | [Imageflow] ([.NET][imageflow-dotnet] · [Node][imageflow-node] · [Go][imageflow-go]) · [Imageflow Server] · [ImageResizer] (C#) · [All 80+ crates & support tiers](https://www.imazen.io/open-source) · [All Products Pack](https://www.imazen.io/pricing) |

<sub>¹ 100% safe, pure-Rust codecs</sub>

[Imazen Open Source](https://www.imazen.io/open-source) · [All Products Pack ($1+)](https://www.imazen.io/pricing) · [@imazen](https://github.com/imazen) · [@lilith](https://github.com/lilith) · [lib.rs/~lilith](https://lib.rs/~lilith)

[zenjpeg]: https://github.com/imazen/zenjpeg
[zenpng]: https://github.com/imazen/zenpng
[zenwebp]: https://github.com/imazen/zenwebp
[zengif]: https://github.com/imazen/zengif
[zenavif]: https://github.com/imazen/zenavif
[zenjxl]: https://github.com/imazen/zenjxl
[zenjxl-decoder]: https://github.com/imazen/zenjxl-decoder
[jxl-encoder]: https://github.com/imazen/jxl-encoder
[zenbitmaps]: https://github.com/imazen/zenbitmaps
[zentiff]: https://github.com/imazen/zenextras
[rav1d-safe]: https://github.com/imazen/rav1d-safe
[zenavif-parse]: https://github.com/imazen/zenavif
[zenavif-serialize]: https://github.com/imazen/zenavif
[zenav1-svt]: https://github.com/imazen/zenav1-svt
[zenflate]: https://github.com/imazen/zenflate
[zenzstd]: https://github.com/imazen/zenzstd
[zenhash]: https://github.com/imazen/zenhash
[zenresize]: https://github.com/imazen/zenresize
[zenblend]: https://github.com/imazen/zenblend
[zenfilters]: https://github.com/imazen/zenpipe
[zensally]: https://github.com/imazen/zensally
[zentone]: https://github.com/imazen/zentone
[zenpixels]: https://github.com/imazen/zenpixels
[zenpixels-convert]: https://github.com/imazen/zenpixels
[linear-srgb]: https://github.com/imazen/linear-srgb
[garb]: https://github.com/imazen/garb
[zenyuv]: https://github.com/imazen/zenjpeg
[lcms]: https://github.com/imazen/lcms
[zenpipe]: https://github.com/imazen/zenpipe
[zencodec]: https://github.com/imazen/zencodec
[zencodecs]: https://github.com/imazen/zenpipe
[zenlayout]: https://github.com/imazen/zenpipe
[zennode]: https://github.com/imazen/zennode
[zenwasm]: https://github.com/imazen/zenwasm
[zensim]: https://github.com/imazen/zensim
[zensim-regress]: https://github.com/imazen/zensim
[fast-ssim2]: https://github.com/imazen/fast-ssim2
[butteraugli]: https://github.com/imazen/butteraugli
[zenanalyze]: https://github.com/imazen/zenanalyze
[zenpredict]: https://github.com/imazen/zenanalyze
[zenpicker]: https://github.com/imazen/zenanalyze
[zenanalyze-api]: https://github.com/imazen/zenanalyze
[imazen-26]: https://github.com/imazen/imazen-26
[archmage]: https://github.com/imazen/archmage
[magetypes]: https://github.com/imazen/archmage
[magemath]: https://github.com/imazen/archmage
[enough]: https://github.com/imazen/enough
[how-far]: https://github.com/imazen/how-far
[how-far-really]: https://github.com/imazen/how-far
[whereat]: https://github.com/lilith/whereat
[zenbench]: https://github.com/imazen/zenbench
[winarm-cpufeatures]: https://github.com/imazen/winarm-cpufeatures
[cargo-copter]: https://github.com/imazen/cargo-copter
[cargo-read]: https://github.com/imazen/cargo-read
[Imageflow]: https://github.com/imazen/imageflow
[Imageflow Server]: https://github.com/imazen/imageflow-dotnet-server
[ImageResizer]: https://github.com/imazen/resizer
[imageflow-dotnet]: https://github.com/imazen/imageflow-dotnet
[imageflow-node]: https://github.com/imazen/imageflow-node
[imageflow-go]: https://github.com/imazen/imageflow-go
