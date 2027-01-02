# Performance Log

All timings below are paired, interleaved `zenbench` measurements without
`-C target-cpu=native` (runtime `archmage` SIMD dispatch), verifying bit-exact
output parity (`palette_rgba()` and `indices()`) on every workload.

## 2026-12-31 — Pipeline & Joint Optimization Pass

- **Hardware:** AMD Ryzen 9 5900XT (Zen 3, x86-64 AVX2/FMA; not measured on Zen 5).
- **Fixture:** `CID22/CID22-512/training/1001682.png` (512×512 RGB, derived partial-alpha RGBA, Display P3, and 64×64 crop).
- **Baseline:** `main` (`67d4715`).

| Workload | Before | After | 95% CI vs base |
|:--|:--|:--|:--|
| `png_joint_512` (`PngJoint`, `Best`) | 213.7 ms | 100.9 ms | -52.9% to -52.6% (2.12×) |
| `p3_best_512` (Display P3, `Best`) | 53.9 ms | 31.3 ms | -42.2% to -41.8% (1.72×) |
| `rgb_quality_512` (`OptimizeFor::Quality`) | 25.6 ms | 19.5 ms | -23.7% to -23.3% (1.31×) |
| `small64_balanced` (64×64, `Balanced`) | 344.9 µs | 282.1 µs | -18.5% to -18.0% (1.22×) |
| `rgb_best_512` (`Png`, `Best`) | 32.8 ms | 31.0 ms | -5.9% to -4.9% (1.06×) |
| `rgba_partial_512` (partial alpha, `Best`) | 61.3 ms | 58.9 ms | -4.1% to -3.8% (1.04×) |
| `rgb_balanced_512` (`Png`, `Balanced`) | 19.0 ms | 18.6 ms | -2.4% to -2.0% (1.02×) |
| `rgb_fast_512` (`Png`, `Fast`) | 9.64 ms | 9.57 ms | -0.8% to -0.5% (1.01×) |

### Key Changes

1. **`PngJoint` LZ77 predictor & DP (`src/joint_predict.rs`, `src/joint.rs`):**
   - Added `Predictor::feed_row_trial` with reusable undo logs (`undo_h3`, `undo_h4`, `undo_next`) so trial filter evaluations never copy the 256 KB `HcMatchfinder` (~98.5% of rows).
   - Replaced `Arc<HcMatchfinder>` snapshot clones with O(1) `Box<HcMatchfinder>` pointer swaps (`swap_snapshot`) and a single reusable snapshot buffer (`snapshot_into`), cutting deferred row-pair copies from 18 to 1.
   - Removed a dead pre-evaluation pass in `optimize_inner` when resolving a pending row pair.
   - Replaced 4 heap allocations/call in Huffman length estimation with stack-allocated direct-sum `huffman_weighted_bits`.
   - Filter-specialized 8-bit DP with reused scratch buffers and a 1-candidate fast path, plus 8-slot SIMD `k_nearest_seeded_within_simd` for RGB candidate building.
2. **Custom color-space SIMD inlining (`src/simd.rs`):**
   - Replaced closures inside `#[archmage::arcane]` `batch_custom_to_oklab_generic` with `#[inline(always)] fn custom_to_oklab_8x` and hoisted matrix splats; LLVM had refused to inline AVX2 intrinsics into closures (~35% of `p3_best`). Display P3 now runs within 1% of sRGB.
3. **3D MacQueen k-means (`src/median_cut.rs`):**
   - Sorted initial centroids by `L` into AoSoA chunks with contiguous `[f32; 32]` `min_l`/`max_l` bounds and 4×`f32x8` SIMD active-chunk bitmask pruning (~85–90% of chunks skipped). Note: PR #39 initially had an index-255 tie-init bug (`winner_orig = u8::MAX` with strict `<`), fixed in follow-up commit to restore exact scalar bit-identity at 256 colors.
4. **NN grid caching, `NbrBlock` layout, and k-means refinement (`src/simd.rs`, `src/palette.rs`, `src/median_cut.rs`):**
   - Cached the constant 4096-entry sRGB→OKLab and OKLab NN grids in `OnceLock` under `std`.
   - 2-query-at-a-time `PaletteSimd::nearest_batch` (halving L1d palette loads).
   - Split `NbrBlock` into a 256-byte `align(64)` layout with `quarter_sep_8` triangle-inequality pruning to skip neighbors `8..16` (bytes 128..256) whenever provably unreachable.
   - Combined k-means accumulators into AoS `[f64; 4]` / `[f64; 5]` buffers, hoisted loop-invariant branches, and added exact opaque Voronoi skip + seeded slab pruning (`nearest_alpha_seeded_simd`) to 4D alpha refinement.
