# zenquant benchmarks — methodology & reproduction

How zenquant's comparisons are run, and how to read the committed result files.
The cross-library table comes from the `quantizer_comparison` example. The
other files here document internal A/B optimization runs.

## What the cross-library comparison measures

`examples/quantizer_comparison.rs` quantizes the same decoded images with every
contender, then scores and (optionally) times each one. Contenders:

- **zenquant** — `Quality::Fast`, `Balanced`, `Best`
- **quantette** — k-means mode
- **imagequant** — `s1 d50`, `s1 d100`, `s4 d100` (speed/dither variants)
- **quantizr**
- **color_quant**

Quality is scored with three independent metrics so no single bias dominates:
**butteraugli**, **SSIMULACRA2** (via `fast-ssim2`), and **DSSIM** (via
`dssim-core`). Encoded size is measured by actually encoding: PNG through
[zenpng](https://github.com/imazen/zenpng)'s aggressive deflate, GIF through the
`gif` crate. All contenders get identical inputs — same images, same dimensions,
same 256-color budget, same default dithering — so the comparison is
apples-to-apples.

## Historical comparison from 2026-03-04

The comparison averages 50 images from [CID22](https://zenodo.org/records/11186568),
[CLIC 2025](https://storage.googleapis.com/clic2025), and screenshots. Each
configuration used a 256-color budget. Butteraugli and DSSIM score lower for
closer matches. SSIMULACRA2 scores higher. The timing column contains
approximate measurements from the multi-threaded report.

| Quantizer | Butteraugli | SSIMULACRA2 | DSSIM | PNG size | GIF size | ~ms |
|-----------|-------------|-------------|-------|----------|----------|-----|
| quantette (k-means) | 3.86 | **83.9** | **0.00050** | 616 KB | 799 KB | 265 |
| imagequant s1 d100 | 4.10 | 82.2 | 0.00056 | 637 KB | 848 KB | 546 |
| imagequant s4 d100 | 4.39 | 81.9 | 0.00057 | 640 KB | 854 KB | 315 |
| **zenquant** (Best) | **3.17** | 82.9 | 0.00058 | 586 KB | 764 KB | 542 |
| imagequant s1 d50 | 4.15 | 82.0 | 0.00060 | 627 KB | 836 KB | 465 |
| **zenquant** (Balanced) | 3.21 | 82.9 | 0.00064 | **579 KB** | 751 KB | 453 |
| **zenquant** (Fast) | 3.29 | 82.6 | 0.00069 | 582 KB | **749 KB** | 321 |
| quantizr | 4.44 | 79.7 | 0.00098 | 584 KB | 764 KB | 544 |
| color_quant | 8.96 | 72.1 | 0.00141 | 625 KB | 841 KB | 180 |

[Interactive comparison](https://imageflow-resources.s3.us-west-2.amazonaws.com/demos/zenquant/2026-03-04/index.html) includes the originals, indexed outputs, and
per-image scores.

## Fairness guarantees (`--benchmark` mode)

The default run is multi-threaded across images and reports **approximate** times
(printed as `~ms`) — fine for the quality columns, not for timing claims. Pass
`--benchmark` for honest timing; it changes the timing discipline to:

- **Single-thread.** `--benchmark` forces one worker thread, so each quantizer is
  timed without contention. Never compare a thread-pooled run against a
  single-threaded one.
- **Warm-up + best-of.** Each quantizer runs 5 times per image; the first run is
  a discarded warm-up, and the fastest of the remaining timed runs is reported
  (min-of-runs rejects scheduler/turbo noise toward the slow side).
- **No I/O in the timed region.** Images are decoded into in-RAM pixel buffers
  *before* timing starts. The timed closure calls only the quantizer; no file
  open/read/decode/encode/write is measured. The result is kept (not dropped) so
  it isn't optimized away.
- **No `-C target-cpu=native`.** Builds use archmage's runtime SIMD dispatch
  (AVX2+FMA / NEON / WASM128 with scalar fallback), which is what ships. Native
  builds bake in ISA extensions and give misleading numbers.

This harness reports a per-quantizer best-of-N rather than the interleaved,
paired A/B statistics that [zenbench](https://github.com/imazen/zenbench)
provides. Porting `quantizer_comparison`'s timing loop to zenbench is the way to
get tight relative-speed confidence intervals and publishable SVG charts; it's
the preferred path for new timing benchmarks in this family.

## Reproduce

```sh
git clone https://github.com/imazen/zenquant && cd zenquant
git checkout <commit>      # the commit named in the result you're reproducing

# quality table + interactive HTML report (multi-threaded, approximate timing):
cargo run --example quantizer_comparison --release -- gb82-sc,cid22,clic2025 /tmp/output 20

# rigorous timing (single-thread, warm-up + best-of, I/O excluded):
cargo run --example quantizer_comparison --release -- cid22 /tmp/output 20 --benchmark
```

Corpus names (`gb82-sc`, `cid22`, `clic2025`) are resolved through the
`codec-corpus` dev-dependency. Competitors are dev-dependencies, so `cargo` pins
them for you; the versions used for committed results (pin these if reproducing
elsewhere):

| Crate | Version | Role |
|-------|---------|------|
| [`imagequant`](https://crates.io/crates/imagequant) | 4 | competitor quantizer |
| [`quantizr`](https://crates.io/crates/quantizr) | 1 | competitor quantizer |
| [`quantette`](https://crates.io/crates/quantette) | 0.5 (`kmeans`, `std`) | competitor quantizer |
| [`color_quant`](https://crates.io/crates/color_quant) | 1 | competitor quantizer |
| [`butteraugli`](https://crates.io/crates/butteraugli) | 0.9 | quality metric |
| [`fast-ssim2`](https://crates.io/crates/fast-ssim2) | 0.8.0 | SSIMULACRA2 metric |
| [`dssim-core`](https://crates.io/crates/dssim-core) | 3 | DSSIM metric |
| [`zenpng`](https://github.com/imazen/zenpng) | git | PNG size oracle |
| [`gif`](https://crates.io/crates/gif) | 0.14 | GIF size oracle |

For new runs, record the CPU, RAM, OS, and `rustc -V` in the result file.

## Result files

Each committed run lands as `benchmarks/<topic>_<YYYY-MM-DD>.md` (this directory's
`*.md`/`*.log`/`*.csv`/`*.tsv` are gitignored *except* this README, so result
files are committed deliberately). Current files:

- `simd_bench_2026-03-03.md` — internal SIMD A/B: batch sRGB→OKLab conversion,
  palette nearest-neighbor cache, and k-means SIMD. CID22-512, WSL2/AVX2+FMA.
- `shared_oklab_buffer_2026-03-04.md` — internal A/B: compute the OKLab buffer
  once at pipeline entry and share it across masking/histogram/k-means/dither/
  viterbi/joint instead of re-converting per stage. CID22-512.

Each file states, in its header, the commit(s) and platform the numbers came
from. Do not commit numbers you didn't generate, don't extrapolate one size to
another (measure each), and report memory only from heaptrack / `time -v`, never
from estimates.

## Charts (what to plot for which decision)

| Question | Chart |
|----------|-------|
| "Which quantizer is fastest?" | horizontal **bar**, sorted by throughput (MP/s); single-thread |
| "Size vs quality?" | **RD / Pareto scatter**: x = encoded bytes (PNG/GIF), y = SSIMULACRA2 / butteraugli / DSSIM; one point per quality preset, show the frontier |
| "How does it scale with image size?" | **line**, x = pixels (log); fit `total = α + β·pixels` and report both the fixed overhead and the per-pixel slope |
| "Is the A/B delta real / how noisy?" | **violin** or PDF of per-call times, or a paired 95% CI |

Avoid pie / 3D / dual-axis charts — they obscure the comparison.
