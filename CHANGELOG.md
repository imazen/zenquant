# Changelog

[![commits since latest release](https://img.shields.io/github/commits-since/imazen/zenquant/latest?style=flat-square)](https://github.com/imazen/zenquant/releases)

## Unreleased: transparent-only palette remapping

- Reject RGB or nonzero-alpha input remapped against a transparent-only palette with `QuantizeError::NoVisibleColors`. This avoids an out-of-bounds nearest-color seed and refuses silent erasure of visible pixels. Fully transparent remapping remains valid.

## [Unreleased]

### Changed

- Upgrade `archmage` and `magetypes` to `0.9.33` (including `tests/dispatch-parity/Cargo.lock`).
- Bump dependencies (`linear-srgb` 0.6.12, `enough` 0.4.5, `almost-enough`
  0.4.5, `zenbench` 0.1.11), use published `zengif`/`zenwebp`/`zenpng` dev-deps
  and `dssim-core` default features, and refresh `Cargo.lock` (preserving
  `tests/dispatch-parity` baseline pins).
- Pass `CROSS_CONTAINER_OPTS="--security-opt seccomp=unconfined"` in the
  `i686` CI job.

- Accept the archmage and magetypes 0.9.31 stable release.

- Admit archmage/magetypes 0.9.31-beta.1 alongside compatible stable versions; use explicit-token aliases where needed. Formatting, strict library lint and library tests pass (`6fe8ad4f`).

### QUEUED BREAKING CHANGES

None.

### Added
- Opt-in `quantize_with_dispatch` / `quantize_rgba_with_dispatch` return an
  additive `EffectiveDispatch` observation of actual automatic choices and
  executed stages. Ordinary calls expand the shared pipeline without observer code. No
  quantization or output-byte changes; published-output parity covers both
  build variants. `DispatchError` preserves observations for failures, including
  quality-floor outcomes (`d439bdfe`). Public signatures await PR review.


### Fixed
- Transparent-only frames now contain a real transparent palette entry, avoiding
  a GIF frequency-sort panic on unchanged animation frames. Exact RGBA palettes
  retain partial alpha, and both single-frame and shared palettes reserve the
  transparent slot within `max_colors`, including when transparency appears last.
  The three regressions in `tests/animation_palettes.rs` fail on the prior source.
- Cancellation polls run between histogram, candidate-search, and refinement
  batches, outside pixel loops; subsampling and accumulation order are unchanged
  (f9d41f3). All 48 cases in `output_fingerprint` matched a3e61b8 byte hashes.
- Interrupted refinement retains the last complete centroid set; uncancellable
  sRGB-to-OKLab conversion retains its single-buffer path (937e1c1).
- Exact-palette scans poll between logical pixel batches and support strided frames
  (f9d41f3). Masking polls at row boundaries; public non-stop signatures remain
  unchanged.

### Changed
- **Manifest version corrected to `0.1.4`** — it had regressed to `0.1.2` in
  `6b0dedb` ("deps: bump fast-ssim2") after the `v0.1.3` release commit, leaving
  main claiming an older version than the latest published release. `0.1.4` is
  the next publishable version and what sibling crates (`zengif`) now require
  for the `*_with_stop` APIs.
- **`Cargo.lock` refreshed within the existing requirements — third-party crates only.** 57 registry packages moved (`palette 0.7.6 -> 0.7.7`, `imgref 1.12.2 -> 1.12.3`, `flate2 1.1.9 -> 1.1.10`, `libc 0.2.186 -> 0.2.189`, `bytemuck 1.25.0 -> 1.25.2`, `serde 1.0.228 -> 1.0.229`, `wasm-bindgen 0.2.123 -> 0.2.127` among them). No manifest requirement changed, and no zen-family dependency moved: `archmage`, `magetypes`, `zencodec`, `zenpixels`, `zenpixels-convert`, `zengif`, `zenpng`, `zenwebp` all had newer versions available and were deliberately held at their locked revisions, so the lock diff contains no zen-family line. Verified with the full local suite, which is wider than CI's `--lib`: 215 tests across `--lib`, `--lib --features joint`, and every integration target (`basic`, `cancellation`, `integration`, `quality`, `regress`, `security_regression`) — all counts identical to the pre-update baseline, including `simd::tier_equality_tests::neon_and_scalar_backends_pick_the_same_palette_index`. `clippy --lib` (plain and `--features joint`) and `fmt --check` are clean.

### Notes
- **The failed `Dependabot Updates` run from 2026-04-22 is stale, and nothing here
  is broken.** Investigated 2026-08-29 as part of a workspace-wide sweep of six
  repos showing the same red workflow. The finding for this repo is "no action":
  - The single failed run (`24804292125`, `event: dynamic` — a GitHub-side job;
    there is no workflow file and no `.github/dependabot.yml` here) was triggered
    by one advisory, **GHSA-cq8v-f236-94qc** on `rand`, opened
    `2026-04-22T21:39Z` against `Cargo.lock` (vulnerable `>= 0.9.0, < 0.9.3`,
    fixed in `0.9.3`). That alert reached **`state: fixed` on 2026-05-08**, and
    this repo has **zero open Dependabot alerts** today.
  - Its log is past GitHub's 90-day retention (`/actions/runs/24804292125/logs` →
    HTTP 410), so the exact error text is unrecoverable. What *is* checkable is
    whether the condition still exists, and it does not: `cargo metadata` in a
    **fresh standalone clone** of `main` exits 0. That is the environment
    Dependabot runs in — a lone checkout with no sibling repositories — so a run
    today would resolve fine.
  - Neither of the two mechanisms found in the sibling repos applies here: no path
    dependency escapes the repository root (the two `../` entries in `Cargo.toml`
    are commented out), and the only other tracked lockfile, `apidoc/Cargo.lock`,
    belongs to a directory that declares its own `[workspace]`, so cargo genuinely
    owns it rather than resolving it against the root.
  - **Decision: leave Dependabot enabled and change nothing.** The red mark is the
    residue of one advisory resolved in May, not a broken integration. Adding a
    `.github/dependabot.yml` would not have prevented it (security updates need no
    config file) and would only stand up a second version-update bot.

### Fixed
- **Pushes to `main` now cancel their superseded CI runs.** `ci.yml` keyed its concurrency group on `${{ github.head_ref || github.run_id }}`. `github.head_ref` is populated only for `pull_request` events, so on a push it was empty and the group fell through to `github.run_id` — unique per run, so no two pushes ever shared a group and `cancel-in-progress` could never fire. Every push started a full matrix that ran to completion even when several commits landed seconds apart. Now keyed on `${{ github.ref }}`, which is set for both event types (`refs/heads/main` on push, `refs/pull/N/merge` on a PR), so PR cancellation is unchanged and consecutive pushes supersede each other.

### Added
- `build_palette_with_stop`, `build_palette_rgba_with_stop`,
  `QuantizeResult::remap_with_stop` and `QuantizeResult::remap_rgba_with_stop` —
  the remaining entry points that run k-means refinement and per-scanline
  Viterbi/run-extension work now accept an `enough::Stop` token, matching
  `quantize_with_stop`/`quantize_rgba_with_stop`. A cancelled call returns
  `QuantizeError::Cancelled` rather than a quietly degraded palette or image.
  Purely additive; the existing no-token functions delegate with
  `enough::Unstoppable`.
- Versioned public-API surface snapshot at `docs/public-api/zenquant.txt`,
  regenerated by the standalone `apidoc/` package (`just api-doc`;
  `just api-doc-check` runs it with `ZEN_API_DOC=check` to verify the committed
  snapshot is current). Note: `apidoc/` has its own manifest and **no CI job runs
  it**, so the snapshot does not self-verify on push — regenerate it in the same
  commit as any public-API change.

### Changed
- The `max_pixels` cap (default 120 MP, `QuantizeConfig::with_max_pixels`) now
  covers `QuantizeResult::remap`/`remap_rgba`/`remap_with_prev`/`remap_rgba_with_prev`
  and `build_palette`/`build_palette_rgba`, not just `quantize`/`quantize_rgba` —
  all of them size the same 12-16 B/px scratch buffers from the input dimensions.
  `build_palette*` caps the **sum** across frames, since the frames are
  concatenated into one buffer. The cap is now checked from the declared
  dimensions before the buffer-length check, so an over-cap request reports
  `TooManyPixels` rather than `DimensionMismatch`.
- Cooperative cancellation now also reaches the palette *seeding* and
  histogram-level k-means: the farthest-point seed loop, `kmeans_refine`,
  `wu_quantize_alpha`'s box-split loop and `kmeans_refine_alpha`. These run up to
  32 iterations over the whole histogram with an O(k) nearest search per entry,
  and previously ignored the `stop` token entirely. Cancelling yields the
  centroids seeded/converged so far — a short palette is still a valid palette.
- Cooperative cancellation now reaches the RGBA and full-alpha k-means refine
  loops (`refine_against_pixels_rgba`, `refine_against_pixels_rgba_from_labs`,
  `refine_against_pixels_alpha`), which previously ran all their iterations
  regardless of the `stop` token that `quantize_rgba_with_stop` carries. The RGB
  path already polled. Cancelling returns the centroids refined so far.
- Cooperative cancellation now reaches the `joint` feature's deflate+quantization
  optimizer: the `stop` token passed to `quantize_with_stop` /
  `quantize_rgba_with_stop` is polled at every scanline boundary of the row DP and
  while building the per-pixel candidate table. Cancelling mid-pass returns valid
  indices (already-committed rows keep their optimized values, the rest keep their
  initial ones) rather than running to completion. No public API change — `joint`
  is `pub(crate)`.
- Fixed published package include list: LICENSE-AGPL3 and LICENSE-COMMERCIAL now correctly included; added CHANGELOG.md (bba2630f)

### Fixed
- docs: README overhaul — added `## Quick start`, `lib.rs` badge, dual-license badge, the `with_max_pixels`/`TooManyPixels` resource cap and `quantize_with_stop` cancellation paths, and `PngJoint`/`PngMinSize` formats; split the crates.io README into generated `README.crates.md` (`readme =`), wrapped the benchmark table in `crates.io:skip`, and added `benchmarks/README.md` methodology
- docs(readme): state quantize input element type (`&[rgb::RGB<u8>]` / `&[rgb::RGBA<u8>]`, not `&[u8]`) and show converting a `Vec<u8>` via `rgb::FromSlice::as_rgb`/`as_rgba`; document `palette()`/`palette_rgba()`/`indices()`/`transparent_index()` accessor types; reconcile the `QualityNotMet { min_ssim2, achieved_ssim2 }` field set across examples — fixes a first-try compile gap found by an insulated-developer usability test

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
