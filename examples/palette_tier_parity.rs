//! Check whether the scalar and AVX2 kernels build the same shared GIF palette.
//!
//! Run `cargo run --release --example palette_tier_parity --features _dev`
//! on an x86-64-v3 host. See `docs/DISPATCH_REPORT.md` for the observed divergence.

use archmage::{SimdToken, X64V3Token};
use zenquant::{ImgRef, OutputFormat, Quality, QuantizeConfig, RGBA, build_palette_rgba};

fn main() {
    assert!(
        X64V3Token::summon().is_some(),
        "the palette parity check requires x86-64-v3"
    );
    let (width, height) = (193, 137);
    let pixels: Vec<_> = (0..height)
        .flat_map(|y| {
            (0..width).map(move |x| {
                RGBA::new(
                    (3 * x + y) as u8,
                    (x + 5 * y) as u8,
                    (7 * x + 13 * y) as u8,
                    255,
                )
            })
        })
        .collect();
    let frame = ImgRef::new(&pixels, width, height);
    let config = QuantizeConfig::new(OutputFormat::Gif)
        .with_quality(Quality::Best)
        ._with_no_dither();
    let build_and_remap = || {
        build_palette_rgba(&[frame], &config)
            .and_then(|palette| palette.remap_rgba(&pixels, width, height, &config))
    };
    let avx2 = build_and_remap().expect("AVX2 palette and indices");

    X64V3Token::dangerously_disable_token_process_wide(true).expect("disable AVX2 for the check");
    let scalar = build_and_remap();
    X64V3Token::dangerously_disable_token_process_wide(false).expect("restore AVX2");
    let scalar = scalar.expect("scalar palette and indices");
    assert_eq!(avx2.palette_len(), scalar.palette_len(), "palette length");
    let differing_entries = avx2
        .palette()
        .iter()
        .zip(scalar.palette())
        .filter(|(a, b)| a != b)
        .count();
    assert_eq!(
        differing_entries, 0,
        "shared palette entries differ between AVX2 and scalar"
    );
    assert_eq!(avx2.indices(), scalar.indices(), "remapped indices");
}
