# Changelog

[![commits since latest release](https://img.shields.io/github/commits-since/imazen/zenquant/latest?style=flat-square)](https://github.com/imazen/zenquant/releases)

## [Unreleased]

### Added

- Configurable dithering via `Dither` (`Auto`, `None`, `OrderedIgn`, `BlueNoise`, `FloydSteinberg`, `FloydSteinbergIgn`) and `QuantizeConfig::with_dither`: adds exact `no_std` fixed-point Interleaved Gradient Noise ordered dithering (`OrderedIgn`) and serpentine OKLab Floyd-Steinberg with IGN weight perturbation (`FloydSteinbergIgn`) across RGB, binary-alpha RGBA, full-alpha RGBA, and `TemporalRemapper`.

### Fixed

- **3D MacQueen k-means index-255 bug (#39 regression)**: initialize `winner_lane`/`winner_orig` from `mask.trailing_zeros()` instead of `u8::MAX` with strict `<`, restoring bit-exact updates when centroid `255` is nearest at 256 colors.
- **`Dither::None` (`_with_no_dither`) exact nearest RGB remap**: refine the 16×16×16 `nn_cache` seed with exact Voronoi/triangle-inequality SIMD search (`nearest_exact_seeded_simd`, falling back to full SIMD scan outside `quarter_sep_16`) instead of returning the coarse grid seed directly (fixing 74% non-nearest RGB pixels and raising `Dither::None` SSIMULACRA2 on photos from ~53 to ~84). Note: `_with_no_dither` output changes to match true nearest OKLab.
- Apply the `0.05` OKLab(A) incoming error-radius clamp consistently to binary-alpha and full-alpha RGBA `FloydSteinberg` / `FloydSteinbergIgn` paths (matching RGB and preventing error runaway across sparse alpha ramps while keeping `a == 255` opaque pixels pinned to `alpha = 1.0`).
- Quantize sRGB RGB8 and straight RGBA8 zenpixels views, build shared palettes, remap frames (`remap_view` / `remap_rgba_view`) and detect scene cuts with one optional pulse. Packed views borrow the caller's pixels.
- Opt-in `color-spaces` feature (backed by `zenpixels-convert`) for non-sRGB SDR parametric RGB views (Display P3, BT.2020, AdobeRGB, Linear RGB, and custom PNG `gAMA`/`cHRM`), quantizing in accurate OKLab while preserving native palette byte encoding and reporting `color_space()` on `QuantizeResult` and `TemporalRemapper`.

### Performance

- Bit-exact pipeline speedups (measured with paired `zenbench`, runtime AVX2/FMA dispatch, no `target-cpu=native`; see `performance.md`):
  - `PngJoint` **2.12× faster** (-52.8%): undo-log `Predictor::feed_row_trial`, O(1) `Box<HcMatchfinder>` pointer swaps with a single reused snapshot buffer, direct-sum stack Huffman bit estimation, dead pending-row pass removal, filter-specialized scratch-reusing DP, and SIMD RGB candidate building.
  - Display P3 (`color-spaces`) **1.72× faster** (-42.0%): eliminated closures inside `#[archmage::arcane]` `batch_custom_to_oklab_generic` so all SIMD ops inline (bringing Display P3 within 1% of sRGB).
  - `OptimizeFor::Quality` **1.31× faster** (-23.5%): L-sorted AoSoA chunks with 4×`f32x8` SIMD chunk-bound bitmask pruning in 3D MacQueen k-means.
  - Small images (64×64) **1.22× faster** (-18.2%) and general RGB/RGBA **1.02–1.06× faster**: static `OnceLock` caching of the constant 4096-entry sRGB/OKLab NN grids under `std`, 2-query-at-a-time `PaletteSimd::nearest_batch`, 256-byte cache-line-split `NbrBlock` with `quarter_sep_8` half-block skipping, AoS k-means accumulators, and opaque Voronoi + seeded slab pruning in 4D alpha refinement.

### QUEUED BREAKING CHANGES

- With default features disabled, enable `rgb-interop` for RGB slice APIs or `imgref-interop` for both adapters. Default builds continue to expose both.

## [0.2.1] - 2026-12-20

### Added

- **Stateful temporal remapping (`TemporalRemapper`)** for animations and video
  (`19b4e14`, #32): call `QuantizeResult::temporal_remapper(&config)` and
  `remap` / `remap_rgba` (plus `_with_stop` variants) to lock perceptually
  unchanged pixels (`with_tolerance`, default `0.005` OKLab) to the previous
  frame's palette index. Eliminates dither shimmer on static regions, cuts
  frame-differenced GIF delta sizes, and speeds up multi-frame remapping, with
  atomic rollback on cancellation and locked-pixel guards in Viterbi/run-extend
  refinement.
- **Lightweight scene-cut detection (`SceneDetector`, `detect_scene_cuts*`)**
  (`19b4e14`, #32): streaming and batch RGB/RGBA scene-cut detection
  (~0.03–0.11 ms/frame, <2 KiB RAM, `no_std`) using 4×4 tiled luma AHD,
  continuous per-tile RGB shift, and 64-bin global color histograms with
  1-frame flash rejection and single-split cross-fade handling.
- **Perceptual fidelity mode (`OptimizeFor::Quality`)** (`174f7ed`, #27;
  `fd5642a`, #31): `QuantizeConfig::with_optimize_for(OptimizeFor::Quality)`
  (and `EffectiveDispatch::optimize_for`) pairs variance-minimizing Wu seeding,
  online MacQueen k-means, sRGB-snapped palettes, and serpentine
  Floyd-Steinberg dithering with an incoming error-radius clamp (`0.05` OKLab)
  to maximize perceptual fidelity when quality is preferred over compressed size.

### Changed

- Snap `Palette` OKLab lookup entries to the OKLab coordinates of their actual
  8-bit rendered sRGB entries (`9fa0fd7`, #28), aligning nearest-color search
  and dithering error diffusion with quantized output pixels.

### Performance

- Hoisted SIMD dispatch and added OKLab conversion caches across pipeline hot
  paths (`adefd27`, #26).
- Added exact stack-backed remapping for `<=256`-color images, streaming
  perceptual masking (-39% peak RSS), split alpha-sorted semi + luminance-sorted
  opaque slabs for full-alpha RGBA (3.6–9.1× faster), and register-carried SIMD
  dithering (1.6–1.9× faster dither kernels, 1.3–1.5× faster end-to-end RGB)
  (`c9559a7`, #30).

## [0.2.0] - 2026-12-19

### Breaking changes

- Fallible quantization, palette construction, and remapping return
  `zenquant::Result<T>` with `whereat::At<QuantizeError>` as the error.
  `DispatchError::error` carries the same traced error. Use `error.error()`
  to match the underlying variant or `error.decompose()` to take ownership of
  the error and trace. Format `error.full_trace()` for source locations and context.
  `DispatchError` loses the `UnwindSafe` and
  `RefUnwindSafe` auto traits.

### Fixed

- A stop observed during palette refinement, dithering, or scanline optimization
  aborts the operation and records the cancellation site in the error trace.
- Shared palette construction reports a typed error for invalid strided frames.
  RGBA remapping reports an error when a fully transparent pixel has no
  transparent palette entry. Opaque index zero participates in run selection.
- Reject non-finite SSIM2 settings and enforce the quality floor in exact paths.
  GIF scoring accounts for reduced alpha precision, and quality measurement
  follows scanline refinement and any successful joint DEFLATE optimization.
- Use fused OKLab conversion and palette distances across CPU tiers. WebAssembly
  checks whether relaxed multiply-add fuses once, then selects the hardware or
  software path before each batch. This can change palette bytes.

### Changed

- Refreshed the 0.2.0 quick start and linked the full usage guide and historical
  benchmark results.
- Updated the comparison examples to use pixel views with fast-ssim2 0.9.

## [0.1.4] - 2026-12-09

### Added
- `quantize_with_stop` / `quantize_rgba_with_stop`, `build_palette_with_stop` / `build_palette_rgba_with_stop`, and `QuantizeResult::remap_with_stop` / `remap_rgba_with_stop` for cooperative cancellation via `enough::Stop` (returning `QuantizeError::Cancelled`).
- `QuantizeConfig::with_max_pixels` resource cap (default 120 MP) and `QuantizeError::TooManyPixels`, enforced across `quantize*`, `build_palette*`, and `remap*`.
- Opt-in `quantize_with_dispatch` / `quantize_rgba_with_dispatch` returning an additive `EffectiveDispatch` observation and `DispatchError` on failure, with zero overhead on ordinary calls (`d439bdfe`).
- `QuantizeError::NoVisibleColors` when remapping RGB or nonzero-alpha pixels against a transparent-only palette, avoiding out-of-bounds seed lookups and silent erasure of visible pixels.
- Versioned public-API surface snapshot at `docs/public-api/zenquant.txt`, regenerated via the standalone `apidoc/` package (`just api-doc` / `just api-doc-check`).
- SIMD tier-isolation and kernel microbenchmarks (`benches/tier_isolation.rs`, `benches/kernel_tiers.rs`, `benches/dither_quant.rs`).

### Changed
- Upgraded `linear-srgb` to `0.7.1` (default-features disabled, forwarding `linear-srgb/std` under `std`).
- Upgraded `archmage` and `magetypes` to `0.9.33` (including `tests/dispatch-parity/Cargo.lock`) and migrated deprecated `mul_add` calls to `mul_add_relaxed`.
- Bumped dependencies (`enough` 0.4.5, `almost-enough` 0.4.5, `zenbench` 0.1.12), switched dev-deps to published `zengif`/`zenwebp`/`zenpng`, and refreshed `Cargo.lock`.
- Restored manifest version to `0.1.4` (after an accidental regression to `0.1.2` post-`v0.1.3`).
- Extended cooperative cancellation polling to palette seeding, histogram k-means, RGBA/full-alpha k-means refinement, masking, exact-palette scans, and the `joint` deflate optimizer while preserving output byte parity.
- Vertical argmin SIMD path in `palette_nearest` (with NEON gating for small palettes), outlined `diffuse_err`, and batched nearest-color dispatch.
- Fixed published package `include` list to ship `LICENSE-AGPL3`, `LICENSE-COMMERCIAL`, `README.crates.md`, and `CHANGELOG.md`, excluding stray files.

### Fixed
- Transparent-only frames now contain a real transparent palette entry, avoiding a GIF frequency-sort panic on unchanged animation frames; exact RGBA palettes retain partial alpha, and transparent slots are reserved within `max_colors` even when transparency appears last.
- Interrupted k-means refinement retains the last complete centroid set; uncancellable sRGB-to-OKLab conversion retains its single-buffer path.
- Validated `prev_indices` and dimension arithmetic in palette remap (`#3`), checking `max_pixels` from declared dimensions before buffer length.
- CI: keyed concurrency group on `github.ref` so pushes to `main` cancel superseded runs; passed `CROSS_CONTAINER_OPTS="--security-opt seccomp=unconfined"` for `i686` cross tests; satisfied Rust 1.100 clippy lints in tests and examples.
- Docs: README overhaul (`Quick start`, typed `rgb::RGB<u8>`/`RGBA<u8>` slice guidance, Viridian spec plate, icon, ecosystem footer, generated `README.crates.md`).

### Notes
- The failed `Dependabot Updates` run from 2026-04-22 (`GHSA-cq8v-f236-94qc` on `rand`) was resolved in May 2026 and has zero open alerts; standalone `cargo metadata` resolves cleanly.

## 0.1.1 (2026-03-25)

### Fixed
- Added `scalar` fallback tier to `incant!` dispatch, fixing archmage deprecation warnings
- CI: replaced broken `git =` zensim dependency with published `version = "0.2.0"`

### Changed
- Bumped `archmage` 0.9.3 → 0.9.12
- Bumped `magetypes` 0.9.3 → 0.9.12
- Bumped `linear-srgb` 0.6.0 → 0.6.4 (path dep replaced with crates.io)

## 0.1.0 (2026-03-05)

Initial public release.
