//! SIMD-accelerated batch operations for color conversion and palette search.
//!
//! Uses archmage for runtime CPU dispatch (AVX2+FMA on x86_64, NEON on aarch64,
//! scalar fallback everywhere else) and magetypes for portable SIMD abstractions.

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;
use alloc::vec;
use alloc::vec::Vec;

use archmage::incant;
use magemath::{SimdMath, cbrtf::CbrtfOptions};
use magetypes::simd::backends::F32x8Convert;
use magetypes::simd::generic::f32x8;

use crate::oklab::OKLab;

// The LMS rows use nonnegative coefficients summing to about one. An
// 8-bit sRGB LUT value is either zero or normal, so no subnormals enter.
const OKLAB_ROOT: CbrtfOptions = CbrtfOptions::new()
    .input_range(0.0, 1.01)
    .reject_subnormals()
    .assume_in_bounds()
    .caller();

#[cfg(feature = "color-spaces")]
const OKLAB_ROOT_GENERAL: CbrtfOptions = CbrtfOptions::new()
    .domain(magemath::cbrtf::CbrtfDomain::Bounded)
    .midp()
    .admit_subnormals()
    .assume_in_bounds()
    .caller();

/// Shared non-inlined `(f32, u32)` sort with deterministic tie-breaking.
///
/// Compact insertion-sort + iterative in-place heapsort (`O(N log N)` worst
/// case, zero recursion) replaces `core::slice::sort::unstable`'s large
/// `quicksort` / `small_sort_network` machinery (~10 KB raw / ~3 KB Brotli).
#[inline(never)]
pub(crate) fn sort_f32_u32(slice: &mut [(f32, u32)]) {
    #[inline(always)]
    fn lt(a: (f32, u32), b: (f32, u32)) -> bool {
        match a.0.total_cmp(&b.0) {
            core::cmp::Ordering::Less => true,
            core::cmp::Ordering::Greater => false,
            core::cmp::Ordering::Equal => a.1 < b.1,
        }
    }

    let n = slice.len();
    if n <= 1 {
        return;
    }
    if n <= 24 {
        for i in 1..n {
            let key = slice[i];
            let mut j = i;
            while j > 0 && lt(key, slice[j - 1]) {
                slice[j] = slice[j - 1];
                j -= 1;
            }
            slice[j] = key;
        }
        return;
    }

    // Build max-heap bottom-up, then sift down to sort ascending.
    #[inline(always)]
    fn sift_down(s: &mut [(f32, u32)], mut root: usize, end: usize) {
        loop {
            let child = root * 2 + 1;
            if child >= end {
                break;
            }
            let right = child + 1;
            let swap = if right < end && lt(s[child], s[right]) {
                right
            } else {
                child
            };
            if lt(s[root], s[swap]) {
                s.swap(root, swap);
                root = swap;
            } else {
                break;
            }
        }
    }

    for start in (0..n / 2).rev() {
        sift_down(slice, start, n);
    }
    for end in (1..n).rev() {
        slice.swap(0, end);
        sift_down(slice, 0, end);
    }
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn wasm_madd_4x(
    a: magetypes::simd::generic::f32x4<archmage::Wasm128Token>,
    b: magetypes::simd::generic::f32x4<archmage::Wasm128Token>,
    c: magetypes::simd::generic::f32x4<archmage::Wasm128Token>,
) -> magetypes::simd::generic::f32x4<archmage::Wasm128Token> {
    #[cfg(target_feature = "relaxed-simd")]
    {
        a.mul_add_relaxed(b, c)
    }
    #[cfg(not(target_feature = "relaxed-simd"))]
    {
        a * b + c
    }
}

/// Native-width (`f32x4`) sRGB→OKLab batch conversion for `wasm32 +simd128`.
///
/// Using native 4-wide vectors avoids the ~41 `v128` local pressure and `sret`
/// stack roundtrips of emulated `f32x8` on 16-register x86-64 Wasm engines.
#[cfg(target_arch = "wasm32")]
#[inline(always)]
#[allow(clippy::excessive_precision)]
fn batch_srgb_to_oklab_wasm128_4x(
    token: archmage::Wasm128Token,
    pixels: PixelSlice<'_>,
    mut out: LabOutSlice<'_>,
) {
    use magetypes::simd::generic::f32x4;

    #[inline(always)]
    #[allow(clippy::excessive_precision)]
    fn oklab_4x(
        token: archmage::Wasm128Token,
        lin_r: [f32; 4],
        lin_g: [f32; 4],
        lin_b: [f32; 4],
    ) -> ([f32; 4], [f32; 4], [f32; 4]) {
        let r = f32x4::from_array_t(token, lin_r);
        let g = f32x4::from_array_t(token, lin_g);
        let b = f32x4::from_array_t(token, lin_b);

        let dot = |x, y, z, a, b, c| {
            wasm_madd_4x(
                f32x4::splat_t(token, a),
                x,
                wasm_madd_4x(f32x4::splat_t(token, b), y, f32x4::splat_t(token, c) * z),
            )
        };
        let l = dot(r, g, b, 0.4122214708, 0.5363325363, 0.0514459929)
            .cbrt::<{ OKLAB_ROOT.backend_dependent().bits() }>();
        let m = dot(r, g, b, 0.2119034982, 0.6806995451, 0.1073969566)
            .cbrt::<{ OKLAB_ROOT.backend_dependent().bits() }>();
        let s = dot(r, g, b, 0.0883024619, 0.2817188376, 0.6299787005)
            .cbrt::<{ OKLAB_ROOT.backend_dependent().bits() }>();

        let ok_l = dot(l, m, s, 0.2104542553, 0.7936177850, -0.0040720468);
        let ok_a = dot(l, m, s, 1.9779984951, -2.4285922050, 0.4505937099);
        let ok_b = dot(l, m, s, 0.0259040371, 0.7827717662, -0.8086757660);
        (ok_l.to_array(), ok_a.to_array(), ok_b.to_array())
    }

    let n = pixels.len().min(out.len());
    if n >= 4 {
        let mut base = 0usize;
        loop {
            let ix = base.min(n - 4);
            let (lin_r, lin_g, lin_b) = pixels.gather_srgb::<4>(ix, 4);
            let (l_out, a_out, b_out) = oklab_4x(token, lin_r, lin_g, lin_b);
            out.write_chunk(ix, 4, l_out, a_out, b_out);
            if ix + 4 == n {
                break;
            }
            base += 4;
        }
    } else if n > 0 {
        let (lin_r, lin_g, lin_b) = pixels.gather_srgb::<4>(0, n);
        let (l_out, a_out, b_out) = oklab_4x(token, lin_r, lin_g, lin_b);
        out.write_chunk(0, n, l_out, a_out, b_out);
    }
}

/// Native-width (`f32x4`) custom-matrix→OKLab batch conversion for `wasm32 +simd128`.
#[cfg(all(feature = "color-spaces", target_arch = "wasm32"))]
#[inline(always)]
fn batch_custom_to_oklab_wasm128_4x(
    token: archmage::Wasm128Token,
    pixels: PixelSlice<'_>,
    lut: &[f32; 256],
    m1: &[[f32; 3]; 3],
    mut out: LabOutSlice<'_>,
) {
    use magetypes::simd::generic::f32x4;

    #[inline(always)]
    fn custom_4x(
        token: archmage::Wasm128Token,
        m1: &[[f32; 3]; 3],
        lin_r: [f32; 4],
        lin_g: [f32; 4],
        lin_b: [f32; 4],
    ) -> ([f32; 4], [f32; 4], [f32; 4]) {
        let r = f32x4::from_array_t(token, lin_r);
        let g = f32x4::from_array_t(token, lin_g);
        let b = f32x4::from_array_t(token, lin_b);

        let dot_row = |x, y, z, row: [f32; 3]| {
            wasm_madd_4x(
                f32x4::splat_t(token, row[0]),
                x,
                wasm_madd_4x(
                    f32x4::splat_t(token, row[1]),
                    y,
                    f32x4::splat_t(token, row[2]) * z,
                ),
            )
        };
        let l = dot_row(r, g, b, m1[0]).cbrt::<{ OKLAB_ROOT_GENERAL.backend_dependent().bits() }>();
        let m = dot_row(r, g, b, m1[1]).cbrt::<{ OKLAB_ROOT_GENERAL.backend_dependent().bits() }>();
        let s = dot_row(r, g, b, m1[2]).cbrt::<{ OKLAB_ROOT_GENERAL.backend_dependent().bits() }>();

        let m2 = zenpixels_convert::oklab::OKLAB_FROM_LMS_CBRT.rows();
        let ok_l = dot_row(l, m, s, m2[0]);
        let ok_a = dot_row(l, m, s, m2[1]);
        let ok_b = dot_row(l, m, s, m2[2]);
        (ok_l.to_array(), ok_a.to_array(), ok_b.to_array())
    }

    let n = pixels.len().min(out.len());
    if n >= 4 {
        let mut base = 0usize;
        loop {
            let ix = base.min(n - 4);
            let (lin_r, lin_g, lin_b) = pixels.gather_custom::<4>(ix, 4, lut);
            let (l_out, a_out, b_out) = custom_4x(token, m1, lin_r, lin_g, lin_b);
            out.write_chunk(ix, 4, l_out, a_out, b_out);
            if ix + 4 == n {
                break;
            }
            base += 4;
        }
    } else if n > 0 {
        let (lin_r, lin_g, lin_b) = pixels.gather_custom::<4>(0, n, lut);
        let (l_out, a_out, b_out) = custom_4x(token, m1, lin_r, lin_g, lin_b);
        out.write_chunk(0, n, l_out, a_out, b_out);
    }
}

#[inline(always)]
fn fused_madd<T: F32x8Convert, const RELAXED_FUSES: bool>(
    a: f32x8<T>,
    b: f32x8<T>,
    c: f32x8<T>,
) -> f32x8<T> {
    #[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
    {
        if RELAXED_FUSES {
            a.mul_add_relaxed(b, c)
        } else {
            a.mul_add_fused(b, c)
        }
    }
    #[cfg(all(target_arch = "wasm32", not(target_feature = "relaxed-simd")))]
    {
        let _ = RELAXED_FUSES;
        a * b + c
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = RELAXED_FUSES;
        a.mul_add_fused(b, c)
    }
}

// ============================================================================
// Token downcast helper for outlined per-tier SIMD kernels
// ============================================================================

/// Compile-time token downcast: LLVM folds `TypeId` equality on concrete
/// zero-sized archmage tokens into a direct call with zero runtime branches.
#[inline(always)]
fn downcast_token<T: 'static, U: Copy + 'static>(token: T) -> Option<U> {
    (&token as &dyn core::any::Any).downcast_ref::<U>().copied()
}

/// Dispatch a generic `T: F32x8Convert` call to an outlined per-tier
/// `#[archmage::attune(_*_t, inline(never))]` function without changing caller
/// trait bounds or emitting `__simd_inner_*` wrappers.
macro_rules! dispatch_outlined_token {
    (
        $token:expr,
        $v3:ident,
        $neon:ident,
        $wasm128:ident,
        $scalar:ident,
        $fallback:expr,
        ($($arg:expr),* $(,)?)
    ) => {{
        #[cfg(target_arch = "x86_64")]
        if let Some(t) = downcast_token::<_, archmage::X64V3Token>($token) {
            return $v3(t, $($arg),*);
        }
        #[cfg(target_arch = "aarch64")]
        if let Some(t) = downcast_token::<_, archmage::NeonToken>($token) {
            return $neon(t, $($arg),*);
        }
        #[cfg(target_arch = "wasm32")]
        if let Some(t) = downcast_token::<_, archmage::Wasm128Token>($token) {
            return $wasm128(t, $($arg),*);
        }
        if let Some(t) = downcast_token::<_, archmage::ScalarToken>($token) {
            return $scalar(t, $($arg),*);
        }
        $fallback($token, $($arg),*)
    }};
}

// ============================================================================
// Batch sRGB → OKLab conversion
// ============================================================================

/// Type-erased RGB/RGBA pixel slice so OKLab batch kernels compile once per tier.
#[derive(Clone, Copy)]
pub(crate) enum PixelSlice<'a> {
    Rgb(&'a [crate::packed::Rgb8]),
    Rgba(&'a [crate::packed::Rgba8]),
}

impl<'a> PixelSlice<'a> {
    #[inline(always)]
    fn len(self) -> usize {
        match self {
            Self::Rgb(s) => s.len(),
            Self::Rgba(s) => s.len(),
        }
    }

    #[inline(always)]
    fn slice(self, range: core::ops::Range<usize>) -> Self {
        match self {
            Self::Rgb(s) => Self::Rgb(&s[range]),
            Self::Rgba(s) => Self::Rgba(&s[range]),
        }
    }

    #[inline(always)]
    fn gather_srgb<const N: usize>(
        self,
        offset: usize,
        count: usize,
    ) -> ([f32; N], [f32; N], [f32; N]) {
        let mut lin_r = [0.0f32; N];
        let mut lin_g = [0.0f32; N];
        let mut lin_b = [0.0f32; N];
        match self {
            Self::Rgb(s) => {
                for (i, p) in s[offset..offset + count].iter().enumerate() {
                    lin_r[i] = linear_srgb::default::srgb_u8_to_linear(p.r);
                    lin_g[i] = linear_srgb::default::srgb_u8_to_linear(p.g);
                    lin_b[i] = linear_srgb::default::srgb_u8_to_linear(p.b);
                }
            }
            Self::Rgba(s) => {
                for (i, p) in s[offset..offset + count].iter().enumerate() {
                    lin_r[i] = linear_srgb::default::srgb_u8_to_linear(p.r);
                    lin_g[i] = linear_srgb::default::srgb_u8_to_linear(p.g);
                    lin_b[i] = linear_srgb::default::srgb_u8_to_linear(p.b);
                }
            }
        }
        (lin_r, lin_g, lin_b)
    }

    #[cfg(feature = "color-spaces")]
    #[inline(always)]
    fn gather_custom<const N: usize>(
        self,
        offset: usize,
        count: usize,
        lut: &[f32; 256],
    ) -> ([f32; N], [f32; N], [f32; N]) {
        let mut lin_r = [0.0f32; N];
        let mut lin_g = [0.0f32; N];
        let mut lin_b = [0.0f32; N];
        match self {
            Self::Rgb(s) => {
                for (i, p) in s[offset..offset + count].iter().enumerate() {
                    lin_r[i] = lut[p.r as usize];
                    lin_g[i] = lut[p.g as usize];
                    lin_b[i] = lut[p.b as usize];
                }
            }
            Self::Rgba(s) => {
                for (i, p) in s[offset..offset + count].iter().enumerate() {
                    lin_r[i] = lut[p.r as usize];
                    lin_g[i] = lut[p.g as usize];
                    lin_b[i] = lut[p.b as usize];
                }
            }
        }
        (lin_r, lin_g, lin_b)
    }
}

/// Type-erased OKLab output slice so OKLab batch kernels compile once per tier.
enum LabOutSlice<'a> {
    OkLab(&'a mut [OKLab]),
    Triples(&'a mut [[f32; 3]]),
}

impl LabOutSlice<'_> {
    #[inline(always)]
    fn len(&self) -> usize {
        match self {
            Self::OkLab(s) => s.len(),
            Self::Triples(s) => s.len(),
        }
    }

    #[inline(always)]
    fn write_chunk<const N: usize>(
        &mut self,
        offset: usize,
        n: usize,
        ls: [f32; N],
        as_: [f32; N],
        bs: [f32; N],
    ) {
        match self {
            Self::OkLab(out) => {
                let dst = &mut out[offset..offset + n];
                for i in 0..n {
                    dst[i] = OKLab::new(ls[i], as_[i], bs[i]);
                }
            }
            Self::Triples(out) => {
                let dst = &mut out[offset..offset + n];
                for i in 0..n {
                    dst[i] = [ls[i], as_[i], bs[i]];
                }
            }
        }
    }
}

/// Pixel input trait for unified RGB/RGBA batch sRGB→OKLab conversion.
pub(crate) trait SrgbPixel: Sized {
    fn as_pixel_slice(pixels: &[Self]) -> PixelSlice<'_>;
}

impl SrgbPixel for crate::packed::Rgb8 {
    #[inline(always)]
    fn as_pixel_slice(pixels: &[Self]) -> PixelSlice<'_> {
        PixelSlice::Rgb(pixels)
    }
}

impl SrgbPixel for crate::packed::Rgba8 {
    #[inline(always)]
    fn as_pixel_slice(pixels: &[Self]) -> PixelSlice<'_> {
        PixelSlice::Rgba(pixels)
    }
}

/// Convert a slice of sRGB pixels to OKLab, writing `[L, a, b]` triples.
///
/// Uses batches of eight lanes, including the padded tail, with one rounding
/// per multiply-add on every backend.
#[cfg(any(test, all(feature = "_dev", feature = "rgb-interop")))]
pub(crate) fn batch_srgb_to_oklab(pixels: &[crate::packed::Rgb8], out: &mut [[f32; 3]]) {
    assert_eq!(pixels.len(), out.len());
    incant!(
        batch_srgb_to_oklab_dispatch(PixelSlice::Rgb(pixels), LabOutSlice::Triples(out)),
        [v3, neon, wasm128, scalar]
    );
}

fn batch_srgb_to_oklab_vec_inner(pixels: PixelSlice<'_>) -> Vec<OKLab> {
    let mut out = vec![OKLab::new(0.0, 0.0, 0.0); pixels.len()];
    incant!(
        batch_srgb_to_oklab_dispatch(pixels, LabOutSlice::OkLab(&mut out)),
        [v3, neon, wasm128, scalar]
    );
    out
}

/// Convert a slice of sRGB pixels directly to a `Vec<OKLab>` without an
/// intermediate `Vec<[f32; 3]>` copy.
#[cfg(test)]
#[inline]
pub(crate) fn batch_srgb_to_oklab_vec<P: SrgbPixel>(pixels: &[P]) -> Vec<OKLab> {
    batch_srgb_to_oklab_vec_inner(P::as_pixel_slice(pixels))
}

fn batch_oklab_with_stop_inner(
    pixels: PixelSlice<'_>,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<OKLab>> {
    use crate::CANCEL_STRIDE;
    let total = pixels.len();
    if total <= CANCEL_STRIDE || stop.live().is_none() {
        return Ok(batch_srgb_to_oklab_vec_inner(pixels));
    }

    let mut labs = Vec::with_capacity(total);
    let mut offset = 0;
    while offset < total {
        let end = (offset + CANCEL_STRIDE).min(total);
        crate::error::check_stop(stop)?;
        let start = labs.len();
        labs.resize(start + (end - offset), OKLab::new(0.0, 0.0, 0.0));
        let out = &mut labs[start..];
        incant!(
            batch_srgb_to_oklab_dispatch(pixels.slice(offset..end), LabOutSlice::OkLab(out)),
            [v3, neon, wasm128, scalar]
        );
        offset = end;
    }
    Ok(labs)
}

/// Keep the same eight-lane groups as a single dispatch, including the final
/// padded tail. Initialize only the current batch so zeroing a large output
/// cannot delay the first poll. Small inputs rely on their caller's entry poll.
#[inline]
pub(crate) fn batch_oklab_with_stop<P: SrgbPixel>(
    pixels: &[P],
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<OKLab>> {
    batch_oklab_with_stop_inner(P::as_pixel_slice(pixels), stop)
}

fn batch_oklab_with_transform_and_stop_inner(
    pixels: PixelSlice<'_>,
    transform: &crate::color_space::ColorTransform,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<OKLab>> {
    #[cfg(feature = "color-spaces")]
    if let Some((lut, m1)) = transform.custom_forward() {
        use crate::CANCEL_STRIDE;
        let total = pixels.len();
        if total <= CANCEL_STRIDE || stop.live().is_none() {
            let mut out = vec![OKLab::new(0.0, 0.0, 0.0); total];
            incant!(
                batch_custom_to_oklab_dispatch(pixels, lut, m1, LabOutSlice::OkLab(&mut out)),
                [v3, neon, wasm128, scalar]
            );
            return Ok(out);
        }
        let mut labs = Vec::with_capacity(total);
        let mut offset = 0;
        while offset < total {
            let end = (offset + CANCEL_STRIDE).min(total);
            crate::error::check_stop(stop)?;
            let start = labs.len();
            labs.resize(start + (end - offset), OKLab::new(0.0, 0.0, 0.0));
            let out = &mut labs[start..];
            incant!(
                batch_custom_to_oklab_dispatch(
                    pixels.slice(offset..end),
                    lut,
                    m1,
                    LabOutSlice::OkLab(out)
                ),
                [v3, neon, wasm128, scalar]
            );
            offset = end;
        }
        return Ok(labs);
    }
    let _ = transform;
    batch_oklab_with_stop_inner(pixels, stop)
}

/// Convert RGB/RGBA pixels to OKLab using the given [`ColorTransform`], polling
/// `stop` every `CANCEL_STRIDE` pixels.
#[inline]
pub(crate) fn batch_oklab_with_transform_and_stop<P: SrgbPixel>(
    pixels: &[P],
    transform: &crate::color_space::ColorTransform,
    stop: &dyn enough::Stop,
) -> crate::Result<Vec<OKLab>> {
    batch_oklab_with_transform_and_stop_inner(P::as_pixel_slice(pixels), transform, stop)
}

fn batch_oklab_with_transform_inner(
    pixels: PixelSlice<'_>,
    transform: &crate::color_space::ColorTransform,
) -> Vec<OKLab> {
    #[cfg(feature = "color-spaces")]
    if let Some((lut, m1)) = transform.custom_forward() {
        let mut out = vec![OKLab::new(0.0, 0.0, 0.0); pixels.len()];
        incant!(
            batch_custom_to_oklab_dispatch(pixels, lut, m1, LabOutSlice::OkLab(&mut out)),
            [v3, neon, wasm128, scalar]
        );
        return out;
    }
    let _ = transform;
    batch_srgb_to_oklab_vec_inner(pixels)
}

/// Uninterrupted batch conversion with a [`ColorTransform`] (for 4096-entry caches).
#[inline]
pub(crate) fn batch_oklab_with_transform<P: SrgbPixel>(
    pixels: &[P],
    transform: &crate::color_space::ColorTransform,
) -> Vec<OKLab> {
    batch_oklab_with_transform_inner(P::as_pixel_slice(pixels), transform)
}

fn batch_oklab_with_transform_slice_inner(
    pixels: PixelSlice<'_>,
    transform: &crate::color_space::ColorTransform,
    out: &mut [[f32; 3]],
) {
    debug_assert_eq!(pixels.len(), out.len());
    #[cfg(feature = "color-spaces")]
    if let Some((lut, m1)) = transform.custom_forward() {
        incant!(
            batch_custom_to_oklab_dispatch(pixels, lut, m1, LabOutSlice::Triples(out)),
            [v3, neon, wasm128, scalar]
        );
        return;
    }
    let _ = transform;
    incant!(
        batch_srgb_to_oklab_dispatch(pixels, LabOutSlice::Triples(out)),
        [v3, neon, wasm128, scalar]
    );
}

/// Convert a slice of RGB or RGBA pixels into `[L, a, b]` triples using a [`ColorTransform`].
#[inline]
pub(crate) fn batch_oklab_with_transform_slice<P: SrgbPixel>(
    pixels: &[P],
    transform: &crate::color_space::ColorTransform,
    out: &mut [[f32; 3]],
) {
    batch_oklab_with_transform_slice_inner(P::as_pixel_slice(pixels), transform, out);
}

/// Per-tier cube-root dispatch for `f32x8` OKLab conversion: inline hardware-FMA
/// `cbrt` on x86_64/aarch64 (tiny and hot), outlined once on `ScalarToken` so
/// software-FMA `cbrt` does not expand 3× per batch kernel.
trait SimdCbrt: F32x8Convert {
    fn oklab_cbrt<const RELAXED_FUSES: bool>(self, value: f32x8<Self>) -> f32x8<Self>;

    #[cfg(feature = "color-spaces")]
    fn oklab_cbrt_general<const RELAXED_FUSES: bool>(self, value: f32x8<Self>) -> f32x8<Self>;
}

#[cfg(target_arch = "x86_64")]
impl SimdCbrt for archmage::X64V3Token {
    #[inline(always)]
    fn oklab_cbrt<const RELAXED_FUSES: bool>(self, value: f32x8<Self>) -> f32x8<Self> {
        value.cbrt::<{ OKLAB_ROOT.bits() }>()
    }

    #[cfg(feature = "color-spaces")]
    #[inline(always)]
    fn oklab_cbrt_general<const RELAXED_FUSES: bool>(self, value: f32x8<Self>) -> f32x8<Self> {
        value.cbrt::<{ OKLAB_ROOT_GENERAL.bits() }>()
    }
}

#[cfg(target_arch = "aarch64")]
impl SimdCbrt for archmage::NeonToken {
    #[inline(always)]
    fn oklab_cbrt<const RELAXED_FUSES: bool>(self, value: f32x8<Self>) -> f32x8<Self> {
        value.cbrt::<{ OKLAB_ROOT.bits() }>()
    }

    #[cfg(feature = "color-spaces")]
    #[inline(always)]
    fn oklab_cbrt_general<const RELAXED_FUSES: bool>(self, value: f32x8<Self>) -> f32x8<Self> {
        value.cbrt::<{ OKLAB_ROOT_GENERAL.bits() }>()
    }
}

impl SimdCbrt for archmage::ScalarToken {
    #[inline(always)]
    fn oklab_cbrt<const RELAXED_FUSES: bool>(self, value: f32x8<Self>) -> f32x8<Self> {
        let _ = RELAXED_FUSES;
        oklab_cbrt_scalar(value)
    }

    #[cfg(feature = "color-spaces")]
    #[inline(always)]
    fn oklab_cbrt_general<const RELAXED_FUSES: bool>(self, value: f32x8<Self>) -> f32x8<Self> {
        let _ = RELAXED_FUSES;
        oklab_cbrt_general_scalar(value)
    }
}

#[inline(never)]
fn oklab_cbrt_scalar(value: f32x8<archmage::ScalarToken>) -> f32x8<archmage::ScalarToken> {
    #[cfg(all(target_arch = "wasm32", not(target_feature = "relaxed-simd")))]
    {
        value.cbrt::<{ OKLAB_ROOT.backend_dependent().bits() }>()
    }
    #[cfg(not(all(target_arch = "wasm32", not(target_feature = "relaxed-simd"))))]
    {
        value.cbrt::<{ OKLAB_ROOT.bits() }>()
    }
}

#[cfg(feature = "color-spaces")]
#[inline(never)]
fn oklab_cbrt_general_scalar(value: f32x8<archmage::ScalarToken>) -> f32x8<archmage::ScalarToken> {
    #[cfg(all(target_arch = "wasm32", not(target_feature = "relaxed-simd")))]
    {
        value.cbrt::<{ OKLAB_ROOT_GENERAL.backend_dependent().bits() }>()
    }
    #[cfg(not(all(target_arch = "wasm32", not(target_feature = "relaxed-simd"))))]
    {
        value.cbrt::<{ OKLAB_ROOT_GENERAL.bits() }>()
    }
}

#[cfg(all(feature = "color-spaces", target_arch = "x86_64"))]
#[archmage::attune(wrap, inline(never))]
fn batch_custom_to_oklab_dispatch_v3(
    token: archmage::X64V3Token,
    pixels: PixelSlice<'_>,
    lut: &[f32; 256],
    m1: &[[f32; 3]; 3],
    out: LabOutSlice<'_>,
) {
    batch_custom_to_oklab_generic::<_, false>(token, pixels, lut, m1, out);
}

#[cfg(all(feature = "color-spaces", target_arch = "aarch64"))]
#[archmage::attune(wrap, inline(never))]
fn batch_custom_to_oklab_dispatch_neon(
    token: archmage::NeonToken,
    pixels: PixelSlice<'_>,
    lut: &[f32; 256],
    m1: &[[f32; 3]; 3],
    out: LabOutSlice<'_>,
) {
    batch_custom_to_oklab_generic::<_, false>(token, pixels, lut, m1, out);
}

#[cfg(all(feature = "color-spaces", target_arch = "wasm32"))]
#[archmage::attune(wrap, inline(never))]
fn batch_custom_to_oklab_dispatch_wasm128(
    token: archmage::Wasm128Token,
    pixels: PixelSlice<'_>,
    lut: &[f32; 256],
    m1: &[[f32; 3]; 3],
    out: LabOutSlice<'_>,
) {
    batch_custom_to_oklab_wasm128_4x(token, pixels, lut, m1, out);
}

#[cfg(feature = "color-spaces")]
#[inline(never)]
fn batch_custom_to_oklab_dispatch_scalar(
    token: archmage::ScalarToken,
    pixels: PixelSlice<'_>,
    lut: &[f32; 256],
    m1: &[[f32; 3]; 3],
    out: LabOutSlice<'_>,
) {
    batch_custom_to_oklab_generic::<_, false>(token, pixels, lut, m1, out);
}

#[cfg(feature = "color-spaces")]
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn custom_to_oklab_8x<T: SimdCbrt, const RELAXED_FUSES: bool>(
    token: T,
    m1: &[[f32; 3]; 3],
    lin_r: [f32; 8],
    lin_g: [f32; 8],
    lin_b: [f32; 8],
) -> ([f32; 8], [f32; 8], [f32; 8]) {
    let r = f32x8::from_array_t(token, lin_r);
    let g = f32x8::from_array_t(token, lin_g);
    let b = f32x8::from_array_t(token, lin_b);

    let l_lin = fused_madd::<_, RELAXED_FUSES>(
        f32x8::splat_t(token, m1[0][0]),
        r,
        fused_madd::<_, RELAXED_FUSES>(
            f32x8::splat_t(token, m1[0][1]),
            g,
            f32x8::splat_t(token, m1[0][2]) * b,
        ),
    );
    let m_lin = fused_madd::<_, RELAXED_FUSES>(
        f32x8::splat_t(token, m1[1][0]),
        r,
        fused_madd::<_, RELAXED_FUSES>(
            f32x8::splat_t(token, m1[1][1]),
            g,
            f32x8::splat_t(token, m1[1][2]) * b,
        ),
    );
    let s_lin = fused_madd::<_, RELAXED_FUSES>(
        f32x8::splat_t(token, m1[2][0]),
        r,
        fused_madd::<_, RELAXED_FUSES>(
            f32x8::splat_t(token, m1[2][1]),
            g,
            f32x8::splat_t(token, m1[2][2]) * b,
        ),
    );

    let l = token.oklab_cbrt_general::<RELAXED_FUSES>(l_lin);
    let m = token.oklab_cbrt_general::<RELAXED_FUSES>(m_lin);
    let s = token.oklab_cbrt_general::<RELAXED_FUSES>(s_lin);

    let m2 = zenpixels_convert::oklab::OKLAB_FROM_LMS_CBRT.rows();
    let ok_l = fused_madd::<_, RELAXED_FUSES>(
        f32x8::splat_t(token, m2[0][0]),
        l,
        fused_madd::<_, RELAXED_FUSES>(
            f32x8::splat_t(token, m2[0][1]),
            m,
            f32x8::splat_t(token, m2[0][2]) * s,
        ),
    );
    let ok_a = fused_madd::<_, RELAXED_FUSES>(
        f32x8::splat_t(token, m2[1][0]),
        l,
        fused_madd::<_, RELAXED_FUSES>(
            f32x8::splat_t(token, m2[1][1]),
            m,
            f32x8::splat_t(token, m2[1][2]) * s,
        ),
    );
    let ok_b = fused_madd::<_, RELAXED_FUSES>(
        f32x8::splat_t(token, m2[2][0]),
        l,
        fused_madd::<_, RELAXED_FUSES>(
            f32x8::splat_t(token, m2[2][1]),
            m,
            f32x8::splat_t(token, m2[2][2]) * s,
        ),
    );
    (ok_l.to_array(), ok_a.to_array(), ok_b.to_array())
}

#[cfg(feature = "color-spaces")]
#[inline(always)]
#[allow(clippy::excessive_precision)]
fn batch_custom_to_oklab_generic<T: SimdCbrt, const RELAXED_FUSES: bool>(
    token: T,
    pixels: PixelSlice<'_>,
    lut: &[f32; 256],
    m1: &[[f32; 3]; 3],
    mut out: LabOutSlice<'_>,
) {
    let n = pixels.len().min(out.len());
    if n >= 8 {
        let mut base = 0usize;
        loop {
            let ix = base.min(n - 8);
            let (lin_r, lin_g, lin_b) = pixels.gather_custom::<8>(ix, 8, lut);
            let (l_out, a_out, b_out) =
                custom_to_oklab_8x::<_, RELAXED_FUSES>(token, m1, lin_r, lin_g, lin_b);
            out.write_chunk(ix, 8, l_out, a_out, b_out);
            if ix + 8 == n {
                break;
            }
            base += 8;
        }
    } else if n > 0 {
        let (lin_r, lin_g, lin_b) = pixels.gather_custom::<8>(0, n, lut);
        let (l_out, a_out, b_out) =
            custom_to_oklab_8x::<_, RELAXED_FUSES>(token, m1, lin_r, lin_g, lin_b);
        out.write_chunk(0, n, l_out, a_out, b_out);
    }
}

fn build_nn_grid_labs(transform: &crate::color_space::ColorTransform) -> Vec<OKLab> {
    const BITS: usize = 4;
    const SIZE: usize = 1 << BITS;
    const TOTAL: usize = SIZE * SIZE * SIZE;
    let shift = 8 - BITS;

    let mut grid_rgb = Vec::with_capacity(TOTAL);
    for r_idx in 0..SIZE {
        for g_idx in 0..SIZE {
            for b_idx in 0..SIZE {
                let r = ((r_idx << shift) | (1 << (shift - 1))) as u8;
                let g = ((g_idx << shift) | (1 << (shift - 1))) as u8;
                let b = ((b_idx << shift) | (1 << (shift - 1))) as u8;
                grid_rgb.push(crate::packed::Rgb8::new(r, g, b));
            }
        }
    }
    batch_oklab_with_transform(&grid_rgb, transform)
}

/// 4096-entry 4-bit RGB8→OKLab grid for NN cache construction.
///
/// Under `std`, the constant sRGB grid is computed once and shared across all
/// calls (`median_cut` and `Palette::build_nn_cache`).
pub(crate) fn nn_grid_labs_for(
    transform: &crate::color_space::ColorTransform,
) -> alloc::borrow::Cow<'static, [OKLab]> {
    #[cfg(feature = "std")]
    {
        #[cfg(feature = "color-spaces")]
        let is_srgb = transform.is_srgb();
        #[cfg(not(feature = "color-spaces"))]
        let is_srgb = true;

        if is_srgb {
            static SRGB_GRID: std::sync::OnceLock<alloc::boxed::Box<[OKLab]>> =
                std::sync::OnceLock::new();
            let slice: &'static [OKLab] = SRGB_GRID.get_or_init(|| {
                build_nn_grid_labs(&crate::color_space::ColorTransform::srgb()).into_boxed_slice()
            });
            return alloc::borrow::Cow::Borrowed(slice);
        }
    }
    alloc::borrow::Cow::Owned(build_nn_grid_labs(transform))
}

fn build_oklab_grid_labs(bounds: (f32, f32, f32)) -> Vec<OKLab> {
    const SIZE: usize = 16;
    const TOTAL: usize = SIZE * SIZE * SIZE;
    let (a_min, b_min, inv_span) = bounds;
    let step = 1.0 / inv_span;
    let mut oklab_grid = Vec::with_capacity(TOTAL);
    for li in 0..SIZE {
        let l = li as f32 / 15.0;
        for ai in 0..SIZE {
            let a = a_min + (ai as f32) * step;
            for bi in 0..SIZE {
                let b = b_min + (bi as f32) * step;
                oklab_grid.push(OKLab::new(l, a, b));
            }
        }
    }
    oklab_grid
}

/// 4096-entry 4-bit OKLab grid for secondary OKLab cache construction.
pub(crate) fn oklab_grid_labs_for(bounds: (f32, f32, f32)) -> alloc::borrow::Cow<'static, [OKLab]> {
    #[cfg(feature = "std")]
    {
        if bounds == (-0.26, -0.34, 15.0 / 0.56) {
            static SRGB_OKLAB_GRID: std::sync::OnceLock<alloc::boxed::Box<[OKLab]>> =
                std::sync::OnceLock::new();
            let slice: &'static [OKLab] =
                SRGB_OKLAB_GRID.get_or_init(|| build_oklab_grid_labs(bounds).into_boxed_slice());
            return alloc::borrow::Cow::Borrowed(slice);
        }
    }
    alloc::borrow::Cow::Owned(build_oklab_grid_labs(bounds))
}

// --- Platform-specific entry points ---

#[cfg(target_arch = "x86_64")]
#[archmage::attune(wrap, inline(never))]
fn batch_srgb_to_oklab_dispatch_v3(
    token: archmage::X64V3Token,
    pixels: PixelSlice<'_>,
    out: LabOutSlice<'_>,
) {
    batch_srgb_to_oklab_generic::<_, false>(token, pixels, out);
}

#[cfg(target_arch = "aarch64")]
#[archmage::attune(wrap, inline(never))]
fn batch_srgb_to_oklab_dispatch_neon(
    token: archmage::NeonToken,
    pixels: PixelSlice<'_>,
    out: LabOutSlice<'_>,
) {
    batch_srgb_to_oklab_generic::<_, false>(token, pixels, out);
}

#[cfg(target_arch = "wasm32")]
#[archmage::attune(wrap, inline(never))]
fn batch_srgb_to_oklab_dispatch_wasm128(
    token: archmage::Wasm128Token,
    pixels: PixelSlice<'_>,
    out: LabOutSlice<'_>,
) {
    batch_srgb_to_oklab_wasm128_4x(token, pixels, out);
}

#[inline(never)]
fn batch_srgb_to_oklab_dispatch_scalar(
    token: archmage::ScalarToken,
    pixels: PixelSlice<'_>,
    out: LabOutSlice<'_>,
) {
    batch_srgb_to_oklab_generic::<_, false>(token, pixels, out);
}

// --- Generic SIMD implementation ---

#[inline(always)]
fn batch_srgb_to_oklab_generic<T: SimdCbrt, const RELAXED_FUSES: bool>(
    token: T,
    pixels: PixelSlice<'_>,
    mut out: LabOutSlice<'_>,
) {
    let n = pixels.len().min(out.len());
    if n >= 8 {
        let mut base = 0usize;
        loop {
            let ix = base.min(n - 8);
            let (lin_r, lin_g, lin_b) = pixels.gather_srgb::<8>(ix, 8);
            let (l_out, a_out, b_out) =
                srgb_to_oklab_8x::<_, RELAXED_FUSES>(token, lin_r, lin_g, lin_b);
            out.write_chunk(ix, 8, l_out, a_out, b_out);
            if ix + 8 == n {
                break;
            }
            base += 8;
        }
    } else if n > 0 {
        let (lin_r, lin_g, lin_b) = pixels.gather_srgb::<8>(0, n);
        let (l_out, a_out, b_out) =
            srgb_to_oklab_8x::<_, RELAXED_FUSES>(token, lin_r, lin_g, lin_b);
        out.write_chunk(0, n, l_out, a_out, b_out);
    }
}

/// SIMD OKLab conversion for 8 pixels at once.
///
/// Takes linearized R, G, B arrays (8 values each), returns L, a, b arrays.
/// Uses fused M1 and M2 matrices and the same cube-root graph on every backend.
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
#[allow(clippy::excessive_precision)]
fn srgb_to_oklab_8x<T: SimdCbrt, const RELAXED_FUSES: bool>(
    token: T,
    lin_r: [f32; 8],
    lin_g: [f32; 8],
    lin_b: [f32; 8],
) -> ([f32; 8], [f32; 8], [f32; 8]) {
    let r = f32x8::from_array_t(token, lin_r);
    let g = f32x8::from_array_t(token, lin_g);
    let b = f32x8::from_array_t(token, lin_b);

    let dot = |x, y, z, a, b, c| {
        fused_madd::<_, RELAXED_FUSES>(
            f32x8::splat_t(token, a),
            x,
            fused_madd::<_, RELAXED_FUSES>(
                f32x8::splat_t(token, b),
                y,
                f32x8::splat_t(token, c) * z,
            ),
        )
    };

    // Linear sRGB to LMS, then LMS^(1/3) to OKLab.
    let l =
        token.oklab_cbrt::<RELAXED_FUSES>(dot(r, g, b, 0.4122214708, 0.5363325363, 0.0514459929));
    let m =
        token.oklab_cbrt::<RELAXED_FUSES>(dot(r, g, b, 0.2119034982, 0.6806995451, 0.1073969566));
    let s =
        token.oklab_cbrt::<RELAXED_FUSES>(dot(r, g, b, 0.0883024619, 0.2817188376, 0.6299787005));

    let ok_l = dot(l, m, s, 0.2104542553, 0.7936177850, -0.0040720468);
    let ok_a = dot(l, m, s, 1.9779984951, -2.4285922050, 0.4505937099);
    let ok_b = dot(l, m, s, 0.0259040371, 0.7827717662, -0.8086757660);

    (ok_l.to_array(), ok_a.to_array(), ok_b.to_array())
}

// ============================================================================
// PaletteSimd: AoSoA layout for SIMD nearest-neighbor search
// ============================================================================

/// Palette in AoSoA (Array of Structures of Arrays) layout for SIMD search.
///
/// Channels are split into groups of 8 for f32x8 processing. Unused lanes
/// and the transparent index (if any) are padded with `f32::INFINITY` so
/// they never win a nearest-neighbor comparison.
#[derive(Debug, Clone)]
pub(crate) struct PaletteSimd {
    l: Vec<[f32; 8]>,
    a: Vec<[f32; 8]>,
    b: Vec<[f32; 8]>,
    /// Kept for the invariant it documents, not read on the hot path: unused
    /// slots are `f32::INFINITY`-padded, so `palette_nearest_generic` cannot
    /// select one and does not need a bounds check against this.
    #[allow(dead_code)]
    num_entries: usize,
    start: usize, // 1 if transparent index present, else 0
}

impl PaletteSimd {
    /// Create an empty PaletteSimd (placeholder before real data is available).
    pub(crate) fn empty() -> Self {
        Self {
            l: Vec::new(),
            a: Vec::new(),
            b: Vec::new(),
            num_entries: 0,
            start: 0,
        }
    }

    /// Build from a palette's OKLab entries.
    pub(crate) fn from_palette(palette: &crate::palette::Palette) -> Self {
        let entries = palette.entries_oklab();
        let start = if palette.transparent_index().is_some() {
            1
        } else {
            0
        };
        let num_entries = entries.len();
        let num_groups = num_entries.saturating_sub(start).div_ceil(8);

        let mut l = vec![[f32::INFINITY; 8]; num_groups];
        let mut a = vec![[f32::INFINITY; 8]; num_groups];
        let mut b = vec![[f32::INFINITY; 8]; num_groups];

        for (i, entry) in entries[start..].iter().enumerate() {
            let group = i / 8;
            let lane = i % 8;
            l[group][lane] = entry.l;
            a[group][lane] = entry.a;
            b[group][lane] = entry.b;
        }

        Self {
            l,
            a,
            b,
            num_entries,
            start,
        }
    }

    /// Build from a raw slice of OKLab entries (e.g. centroids during k-means).
    pub(crate) fn from_oklab_slice(entries: &[OKLab], start: usize) -> Self {
        let num_entries = entries.len();
        let num_groups = num_entries.saturating_sub(start).div_ceil(8);

        let mut l = vec![[f32::INFINITY; 8]; num_groups];
        let mut a = vec![[f32::INFINITY; 8]; num_groups];
        let mut b = vec![[f32::INFINITY; 8]; num_groups];

        for (i, entry) in entries[start..].iter().enumerate() {
            let group = i / 8;
            let lane = i % 8;
            l[group][lane] = entry.l;
            a[group][lane] = entry.a;
            b[group][lane] = entry.b;
        }

        Self {
            l,
            a,
            b,
            num_entries,
            start,
        }
    }

    /// Find the nearest palette index to the given OKLab color.
    ///
    /// `_dev`-only: every production caller batches through
    /// [`nearest_batch`](Self::nearest_batch); the per-call dispatch remains
    /// for the `kernel_tiers` bench, which measures this exact call shape.
    #[cfg(any(feature = "_dev", test))]
    pub(crate) fn nearest(&self, color: OKLab) -> u8 {
        incant!(
            palette_nearest_dispatch(self, color),
            [v3, neon, wasm128, scalar]
        )
    }

    /// Fill `out[i]` with the nearest palette index to `labs[i]`.
    ///
    /// Resolves the tier once for the whole batch instead of re-dispatching
    /// inside [`nearest`](Self::nearest) at every pixel — identical kernel
    /// per element, identical results (each tier fn loops
    /// [`palette_nearest_generic`], and the aarch64
    /// [`NEON_MIN_PALETTE_ENTRIES`] gate depends only on `num_entries`).
    pub(crate) fn nearest_batch(&self, labs: &[OKLab], out: &mut [u8]) {
        assert_eq!(labs.len(), out.len());
        incant!(
            palette_nearest_batch_dispatch(self, labs, out),
            [v3, neon, wasm128, scalar]
        )
    }
}

// --- Platform-specific nearest entry points ---
// `_dev`-only: production dispatches once per batch via
// `palette_nearest_batch_dispatch_*`; these per-call entries back
// `PaletteSimd::nearest` for the `kernel_tiers` bench.

#[cfg(all(any(feature = "_dev", test), target_arch = "x86_64"))]
#[archmage::arcane]
fn palette_nearest_dispatch_v3(token: archmage::X64V3Token, pal: &PaletteSimd, color: OKLab) -> u8 {
    palette_nearest_generic::<_, false>(token, pal, color)
}

/// Smallest palette at which the NEON tier is measured to BEAT the scalar tier.
///
/// NEON is BASELINE on aarch64, so the "scalar" tier here is autovectorized
/// too — and for small palettes it is substantially FASTER, because this
/// kernel's per-call setup (building the broadcast colour vectors, the running
/// min/index state) is amortized over too few entries. Measured at 1 MP,
/// neon vs forced scalar, `benches/kernel_tiers.rs`:
///
/// | entries | neon    | scalar  | ratio |
/// |---------|---------|---------|-------|
/// |   8     | 18.3 ms | 11.8 ms | 0.64x |
/// |  16     | 20.8 ms | 12.0 ms | 0.58x |
/// |  32     | 23.7 ms | 17.0 ms | 0.72x |
/// |  64     | 29.7 ms | 26.6 ms | 0.90x |
/// |  96     | 34.8 ms | 33.1 ms | 0.95x |
/// | 104     | 35.8 ms | 34.8 ms | 0.97x |
/// | 112     | 36.7 ms | 42.2 ms | 1.15x |
/// | 128     | 39.0 ms | 50.6 ms | 1.30x |
/// | 256     | 60.7 ms | 76.0 ms | 1.25x |
///
/// The crossover sits between 104 and 112, so that is where this is set. Below
/// it the neon arm hands off to the same generic kernel with a scalar token —
/// identical code and identical lane structure (both are `f32x8`), so the
/// result is unchanged; only the backend differs.
///
/// This is aarch64-only. x86 is NOT gated, because its tier ratio has not been
/// measured on this host and AVX2 is genuinely wider than the scalar fallback
/// there rather than being the same baseline.
#[cfg(target_arch = "aarch64")]
const NEON_MIN_PALETTE_ENTRIES: usize = 112;

#[cfg(all(any(feature = "_dev", test), target_arch = "aarch64"))]
#[archmage::arcane]
fn palette_nearest_dispatch_neon(
    token: archmage::NeonToken,
    pal: &PaletteSimd,
    color: OKLab,
) -> u8 {
    if pal.num_entries < NEON_MIN_PALETTE_ENTRIES {
        return palette_nearest_generic::<_, false>(archmage::ScalarToken, pal, color);
    }
    palette_nearest_generic::<_, false>(token, pal, color)
}

#[cfg(all(any(feature = "_dev", test), target_arch = "wasm32"))]
#[archmage::arcane]
fn palette_nearest_dispatch_wasm128(
    token: archmage::Wasm128Token,
    pal: &PaletteSimd,
    color: OKLab,
) -> u8 {
    palette_nearest_generic::<_, true>(token, pal, color)
}

#[cfg(any(feature = "_dev", test))]
fn palette_nearest_dispatch_scalar(
    token: archmage::ScalarToken,
    pal: &PaletteSimd,
    color: OKLab,
) -> u8 {
    palette_nearest_generic::<_, false>(token, pal, color)
}

// --- Batch nearest entry points (one dispatch per batch) ---

#[cfg(target_arch = "x86_64")]
#[archmage::arcane]
fn palette_nearest_batch_dispatch_v3(
    token: archmage::X64V3Token,
    pal: &PaletteSimd,
    labs: &[OKLab],
    out: &mut [u8],
) {
    palette_nearest_batch::<_, false>(token, pal, labs, out);
}

#[cfg(target_arch = "aarch64")]
#[archmage::arcane]
fn palette_nearest_batch_dispatch_neon(
    token: archmage::NeonToken,
    pal: &PaletteSimd,
    labs: &[OKLab],
    out: &mut [u8],
) {
    if pal.num_entries < NEON_MIN_PALETTE_ENTRIES {
        palette_nearest_batch_dispatch_scalar(archmage::ScalarToken, pal, labs, out);
        return;
    }
    palette_nearest_batch::<_, false>(token, pal, labs, out);
}

#[cfg(target_arch = "wasm32")]
#[archmage::arcane]
fn palette_nearest_batch_dispatch_wasm128(
    token: archmage::Wasm128Token,
    pal: &PaletteSimd,
    labs: &[OKLab],
    out: &mut [u8],
) {
    palette_nearest_batch::<_, true>(token, pal, labs, out);
}

fn palette_nearest_batch_dispatch_scalar(
    token: archmage::ScalarToken,
    pal: &PaletteSimd,
    labs: &[OKLab],
    out: &mut [u8],
) {
    palette_nearest_batch::<_, false>(token, pal, labs, out);
}

#[inline(always)]
fn horizontal_argmin_u8<T: F32x8Convert>(
    token: T,
    best_d: f32x8<T>,
    best_i: f32x8<T>,
    start: usize,
) -> u8 {
    let min_d = best_d.reduce_min();
    let mut mask = best_d
        .simd_eq(f32x8::splat_t(token, min_d))
        .bitcast_to_i32()
        .bitmask();
    let is = best_i.to_array();
    let mut best_packed = f32::INFINITY;
    let mut best_idx = start;
    while mask != 0 {
        let lane = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let pi = is[lane];
        if pi < best_packed {
            best_packed = pi;
            best_idx = pi as usize + start;
        }
    }
    best_idx as u8
}

#[inline(always)]
fn palette_nearest_batch<T: F32x8Convert, const RELAXED_FUSES: bool>(
    token: T,
    pal: &PaletteSimd,
    labs: &[OKLab],
    out: &mut [u8],
) {
    let init_idx = f32x8::from_array_t(token, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    let eight = f32x8::splat_t(token, 8.0);
    let inf = f32x8::splat_t(token, f32::INFINITY);

    // Process 2 query points per pass over the palette chunks so each L1d load
    // of (pl, pa, pb) serves both queries and doubles instruction-level parallelism.
    let pairs = labs.len() / 2;
    for p in 0..pairs {
        let c0 = labs[p * 2];
        let c1 = labs[p * 2 + 1];
        let ql0 = f32x8::splat_t(token, c0.l);
        let qa0 = f32x8::splat_t(token, c0.a);
        let qb0 = f32x8::splat_t(token, c0.b);
        let ql1 = f32x8::splat_t(token, c1.l);
        let qa1 = f32x8::splat_t(token, c1.a);
        let qb1 = f32x8::splat_t(token, c1.b);

        let mut best_d0 = inf;
        let mut best_i0 = inf;
        let mut best_d1 = inf;
        let mut best_i1 = inf;
        let mut idx = init_idx;

        for ((pl, pa), pb) in pal.l.iter().zip(pal.a.iter()).zip(pal.b.iter()) {
            let pl = f32x8::load_t(token, pl);
            let pa = f32x8::load_t(token, pa);
            let pb = f32x8::load_t(token, pb);

            let dl0 = ql0 - pl;
            let da0 = qa0 - pa;
            let db0 = qb0 - pb;
            let dist0 = fused_madd::<_, RELAXED_FUSES>(
                dl0,
                dl0,
                fused_madd::<_, RELAXED_FUSES>(da0, da0, db0 * db0),
            );
            let imp0 = dist0.simd_lt(best_d0);
            best_i0 = f32x8::blend(imp0, idx, best_i0);
            best_d0 = f32x8::blend(imp0, dist0, best_d0);

            let dl1 = ql1 - pl;
            let da1 = qa1 - pa;
            let db1 = qb1 - pb;
            let dist1 = fused_madd::<_, RELAXED_FUSES>(
                dl1,
                dl1,
                fused_madd::<_, RELAXED_FUSES>(da1, da1, db1 * db1),
            );
            let imp1 = dist1.simd_lt(best_d1);
            best_i1 = f32x8::blend(imp1, idx, best_i1);
            best_d1 = f32x8::blend(imp1, dist1, best_d1);

            idx += eight;
        }

        out[p * 2] = horizontal_argmin_u8(token, best_d0, best_i0, pal.start);
        out[p * 2 + 1] = horizontal_argmin_u8(token, best_d1, best_i1, pal.start);
    }

    if labs.len() & 1 != 0 {
        let last = labs.len() - 1;
        out[last] = palette_nearest_generic::<_, RELAXED_FUSES>(token, pal, labs[last]);
    }
}

/// Generic SIMD nearest-neighbor search.
///
/// Processes 8 palette entries per iteration: computes squared distances with
/// FMA, then keeps a running per-lane minimum and its index. The horizontal
/// reduce happens ONCE, after the loop.
///
/// The previous shape did a `reduce_min()` per group plus, whenever the group
/// improved, a `to_array()` and a scalar lane scan. Both are cross-lane work
/// inside the loop-carried dependency chain: the next group's compare could
/// not start until this group's horizontal reduce retired, and `to_array()`
/// spills the vector to the stack. Going vertical makes the loop body pure
/// element-wise SIMD (sub/FMA/compare/blend) with a short dependency chain.
/// Measured on aarch64/NEON at 1 MP: see benchmarks/palette_nearest_argmin_*.
///
/// BIT-IDENTICAL to the previous shape, including tie-breaking. Both return
/// the LOWEST index among all entries achieving the minimum distance:
///  - `simd_lt` is strict, so within a lane the earliest group wins ties, and
///    the final scan takes the smallest packed index among tied lanes.
///  - Unused palette slots are padded with `f32::INFINITY` by both
///    constructors, so a padding lane's distance is `inf` and can never win.
///    That is what made the old `idx < pal.num_entries` guard removable rather
///    than something to reproduce.
#[inline(always)]
fn palette_nearest_generic<T: F32x8Convert, const RELAXED_FUSES: bool>(
    token: T,
    pal: &PaletteSimd,
    color: OKLab,
) -> u8 {
    let ql = f32x8::splat_t(token, color.l);
    let qa = f32x8::splat_t(token, color.a);
    let qb = f32x8::splat_t(token, color.b);

    // Per-lane running minimum and the packed index (group * 8 + lane) that
    // produced it. Indices ride in f32: the palette is at most 256 entries, so
    // every value is exactly representable.
    let mut best_d = f32x8::splat_t(token, f32::INFINITY);
    let mut best_i = f32x8::splat_t(token, f32::INFINITY);

    // Index vector carried as an accumulator rather than recomputed as
    // `splat(gi * 8) + lane_ids` each group: that recompute is an integer
    // multiply, an int->float convert and a splat per iteration, which at
    // small palettes (pal8 is ONE group) is a large fraction of the loop body.
    // Adding 8.0 is exact for every index a u8 palette can hold.
    let mut idx = f32x8::from_array_t(token, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    let eight = f32x8::splat_t(token, 8.0);

    for ((pl, pa), pb) in pal.l.iter().zip(pal.a.iter()).zip(pal.b.iter()) {
        let pl = f32x8::load_t(token, pl);
        let pa = f32x8::load_t(token, pa);
        let pb = f32x8::load_t(token, pb);

        // Squared distance: (ql-pl)^2 + (qa-pa)^2 + (qb-pb)^2
        let dl = ql - pl;
        let da = qa - pa;
        let db = qb - pb;
        let dist =
            fused_madd::<_, RELAXED_FUSES>(dl, dl, fused_madd::<_, RELAXED_FUSES>(da, da, db * db));

        let improves = dist.simd_lt(best_d);
        best_i = f32x8::blend(improves, idx, best_i);
        best_d = f32x8::blend(improves, dist, best_d);
        idx += eight;
    }

    // Single horizontal pass: smallest distance, and the smallest index among
    // lanes tied at it.
    let min_d = best_d.reduce_min();
    let ds = best_d.to_array();
    let is = best_i.to_array();
    let mut best_idx = pal.start;
    let mut best_packed = f32::INFINITY;
    for (d, i) in ds.iter().zip(is.iter()) {
        if *d == min_d && *i < best_packed {
            best_packed = *i;
            best_idx = *i as usize + pal.start;
        }
    }

    best_idx as u8
}

/// Exact full-palette SIMD nearest-neighbor search using an already-hoisted
/// `#[archmage::attune]` token (avoids per-pixel runtime dispatch when the
/// caller does not have an `nn_cache`).
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
pub(crate) fn palette_nearest_with_token<T: F32x8Convert>(
    token: T,
    pal: &PaletteSimd,
    color: OKLab,
) -> u8 {
    palette_nearest_generic::<_, true>(token, pal, color)
}

// ============================================================================
// SIMD seeded neighbor searches (called inside hoisted #[archmage::attune] loops)
// ============================================================================

/// Evaluate the nearest 8 pre-gathered neighbor squared distances using 1×`f32x8`.
#[inline(always)]
fn nbr_dists_lo<T: F32x8Convert>(
    token: T,
    blk: &crate::palette::NbrBlock,
    ql: f32x8<T>,
    qa: f32x8<T>,
    qb: f32x8<T>,
) -> f32x8<T> {
    let dl0 = ql - f32x8::load_t(token, &blk.l0);
    let da0 = qa - f32x8::load_t(token, &blk.a0);
    let db0 = qb - f32x8::load_t(token, &blk.b0);
    dl0 * dl0 + da0 * da0 + db0 * db0
}

/// Evaluate neighbors 8..16 pre-gathered squared distances using 1×`f32x8`.
#[inline(always)]
fn nbr_dists_hi<T: F32x8Convert>(
    token: T,
    blk: &crate::palette::NbrBlock,
    ql: f32x8<T>,
    qa: f32x8<T>,
    qb: f32x8<T>,
) -> f32x8<T> {
    let dl1 = ql - f32x8::load_t(token, &blk.l1);
    let da1 = qa - f32x8::load_t(token, &blk.a1);
    let db1 = qb - f32x8::load_t(token, &blk.b1);
    dl1 * dl1 + da1 * da1 + db1 * db1
}

/// Evaluate all 16 pre-gathered neighbor squared distances using 2×`f32x8`.
/// Matches `OKLab::distance_sq` arithmetic (`dl*dl + da*da + db*db`) exactly.
#[inline(always)]
fn nbr_dists_16<T: F32x8Convert>(
    token: T,
    blk: &crate::palette::NbrBlock,
    color: OKLab,
) -> (f32x8<T>, f32x8<T>) {
    let ql = f32x8::splat_t(token, color.l);
    let qa = f32x8::splat_t(token, color.a);
    let qb = f32x8::splat_t(token, color.b);
    (
        nbr_dists_lo(token, blk, ql, qa, qb),
        nbr_dists_hi(token, blk, ql, qa, qb),
    )
}

/// Update `(best_idx, best_dist)` from a neighbor block centered at `seed`,
/// where `d_seed == color.distance_sq(entries[seed])` and `*best_dist <= d_seed`.
///
/// Uses `blk.quarter_sep_8` (`dist_sq(seed, nbr[8]) * 0.249`) to skip loading
/// and evaluating neighbors `8..16` whenever the triangle inequality guarantees
/// none of them can beat `d_seed >= *best_dist`.
#[inline(always)]
fn update_best_from_block<T: F32x8Convert>(
    token: T,
    blk: &crate::palette::NbrBlock,
    color: OKLab,
    d_seed: f32,
    best_idx: &mut u8,
    best_dist: &mut f32,
) {
    let ql = f32x8::splat_t(token, color.l);
    let qa = f32x8::splat_t(token, color.a);
    let qb = f32x8::splat_t(token, color.b);

    let d0 = nbr_dists_lo(token, blk, ql, qa, qb);
    if d_seed < blk.quarter_sep_8 {
        let m = d0.reduce_min();
        if m < *best_dist {
            let mv = f32x8::splat_t(token, m);
            let mask = d0.simd_eq(mv).bitcast_to_i32().bitmask();
            let k = (mask.trailing_zeros() as usize) & 7;
            *best_dist = m;
            *best_idx = blk.idx0[k];
        }
        return;
    }

    let d1 = nbr_dists_hi(token, blk, ql, qa, qb);
    let m = d0.min(d1).reduce_min();
    if m < *best_dist {
        let mv = f32x8::splat_t(token, m);
        let mask0 = d0.simd_eq(mv).bitcast_to_i32().bitmask();
        if mask0 != 0 {
            let k = (mask0.trailing_zeros() as usize) & 7;
            *best_dist = m;
            *best_idx = blk.idx0[k];
        } else {
            let mask1 = d1.simd_eq(mv).bitcast_to_i32().bitmask();
            let k = (mask1.trailing_zeros() as usize) & 7;
            *best_dist = m;
            *best_idx = blk.idx1[k];
        }
    }
}

/// SIMD seeded nearest-neighbor search over raw `(centroids, half_min_sep_sq, nbr_blocks)`.
/// Shared by `median_cut` k-means pixel refinement and `Palette`.
#[inline(always)]
pub(crate) fn nearest_seeded_raw_simd<T: F32x8Convert>(
    token: T,
    entries: &[OKLab],
    half_min_sep_sq: &[f32],
    blocks: &[crate::palette::NbrBlock],
    color: OKLab,
    seed: u8,
) -> (u8, f32) {
    let s = seed as usize;
    let mut best_idx = seed;
    let mut best_dist = color.distance_sq(entries[s]);
    if best_dist < half_min_sep_sq[s] {
        return (best_idx, best_dist);
    }
    let d_seed = best_dist;
    update_best_from_block(
        token,
        &blocks[s],
        color,
        d_seed,
        &mut best_idx,
        &mut best_dist,
    );
    (best_idx, best_dist)
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn nearest_exact_seeded_miss_simd<T: F32x8Convert>(
    token: T,
    palette: &crate::palette::Palette,
    color: OKLab,
    seed: u8,
    d_seed: f32,
) -> (u8, f32) {
    let entries = palette.entries_oklab();
    let blk = &palette.nbr_blocks()[seed as usize];
    if d_seed < blk.quarter_sep_16 {
        let mut best_idx = seed;
        let mut best_dist = d_seed;
        update_best_from_block(token, blk, color, d_seed, &mut best_idx, &mut best_dist);
        return (best_idx, best_dist);
    }
    let b = palette_nearest_with_token(token, palette.simd_layout(), color);
    (b, color.distance_sq(entries[b as usize]))
}

/// Exact SIMD seeded nearest-neighbor search returning `(best_idx, best_dist_sq)`.
///
/// Uses Voronoi ball (`half_min_sep_sq`) and triangle-inequality neighbor
/// bounds (`quarter_sep_16`) to return the mathematically exact nearest entry
/// in 1–2 cache lines on almost all pixels, falling back to a full SIMD palette
/// scan only when `seed`'s 16 neighbors cannot provably contain the global
/// optimum.
#[inline(always)]
pub(crate) fn nearest_exact_seeded_with_dist_simd<T: F32x8Convert>(
    token: T,
    palette: &crate::palette::Palette,
    color: OKLab,
    seed: u8,
) -> (u8, f32) {
    let entries = palette.entries_oklab();
    let s = seed as usize;
    let d_seed = color.distance_sq(entries[s]);
    if d_seed < palette.half_min_sep_sq()[s] {
        return (seed, d_seed);
    }
    nearest_exact_seeded_miss_simd(token, palette, color, seed, d_seed)
}

/// Exact SIMD seeded nearest-neighbor search for `Dither::None` remap.
///
/// Uses Voronoi ball (`half_min_sep_sq`) and triangle-inequality neighbor
/// bounds (`quarter_sep_8`, `quarter_sep_16`) to return the mathematically
/// exact nearest entry in 1–2 cache lines on almost all pixels, falling back
/// to a full SIMD palette scan only when `seed`'s 16 neighbors cannot provably
/// contain the global optimum.
#[inline(always)]
pub(crate) fn nearest_exact_seeded_simd<T: F32x8Convert>(
    token: T,
    palette: &crate::palette::Palette,
    color: OKLab,
    seed: u8,
) -> u8 {
    nearest_exact_seeded_with_dist_simd(token, palette, color, seed).0
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn nearest_seeded_oklab_miss_simd<T: F32x8Convert>(
    token: T,
    palette: &crate::palette::Palette,
    color: OKLab,
    seed1: u8,
    d1_seed: f32,
) -> (u8, f32) {
    let entries = palette.entries_oklab();
    let half_min_sep = palette.half_min_sep_sq();
    let s1 = seed1 as usize;
    let mut best_idx = seed1;
    let mut best_dist = d1_seed;

    let seed2 = palette.nearest_cached_oklab(color);
    let blocks = palette.nbr_blocks();

    if seed2 != seed1 {
        let s2 = seed2 as usize;
        let d2 = color.distance_sq(entries[s2]);
        if d2 < half_min_sep[s2] {
            return (seed2, d2);
        }
        if d2 < best_dist {
            best_dist = d2;
            best_idx = seed2;
        }
        update_best_from_block(
            token,
            &blocks[s1],
            color,
            d1_seed,
            &mut best_idx,
            &mut best_dist,
        );
        update_best_from_block(token, &blocks[s2], color, d2, &mut best_idx, &mut best_dist);
    } else {
        update_best_from_block(
            token,
            &blocks[s1],
            color,
            d1_seed,
            &mut best_idx,
            &mut best_dist,
        );
    }

    (best_idx, best_dist)
}

/// SIMD two-seed nearest-neighbor search returning `(best_idx, best_dist_sq)`.
///
/// Checks the exact Voronoi ball on `seed1` BEFORE computing the secondary
/// OKLab-cache seed, saving the float-to-int OKLab cache lookup on every
/// Voronoi-hit pixel.
#[inline(always)]
pub(crate) fn nearest_seeded_oklab_fallback_simd<T: F32x8Convert>(
    token: T,
    palette: &crate::palette::Palette,
    color: OKLab,
    seed1: u8,
) -> (u8, f32) {
    let entries = palette.entries_oklab();
    let s1 = seed1 as usize;
    let d1_seed = color.distance_sq(entries[s1]);
    if d1_seed < palette.half_min_sep_sq()[s1] {
        return (seed1, d1_seed);
    }
    nearest_seeded_oklab_miss_simd(token, palette, color, seed1, d1_seed)
}

#[inline(always)]
fn k_nearest_seeded_dists_impl<T: F32x8Convert>(
    token: T,
    palette: &crate::palette::Palette,
    color: OKLab,
    seed: u8,
    max_dist_sq: f32,
    out_idx: &mut [u8],
    out_dist: &mut [f32],
) -> usize {
    let slots = out_idx.len().min(4);
    if slots == 0 {
        return 0;
    }

    let entries = palette.entries_oklab();
    let s = seed as usize;
    let d_seed = color.distance_sq(entries[s]);
    let blk = &palette.nbr_blocks()[s];

    let mut d0_best = f32::MAX;
    let mut d1_best = f32::MAX;
    let mut d2_best = f32::MAX;
    let mut d3_best = f32::MAX;
    let mut i0_best = 0u8;
    let mut i1_best = 0u8;
    let mut i2_best = 0u8;
    let mut i3_best = 0u8;
    let mut filled = 0usize;

    if d_seed <= max_dist_sq {
        d0_best = d_seed;
        i0_best = seed;
        filled = 1;
    }

    if blk.count > 0 {
        let (vd0, vd1) = nbr_dists_16(token, blk, color);
        let vmax = f32x8::splat_t(token, max_dist_sq);
        let mut m0 = vd0.simd_le(vmax).bitcast_to_i32().bitmask();
        let mut m1 = vd1.simd_le(vmax).bitcast_to_i32().bitmask();

        macro_rules! insert4 {
            ($d:expr, $idx:expr) => {{
                let d = $d;
                let idx = $idx;
                if d < d3_best {
                    if d < d1_best {
                        if d < d0_best {
                            d3_best = d2_best;
                            i3_best = i2_best;
                            d2_best = d1_best;
                            i2_best = i1_best;
                            d1_best = d0_best;
                            i1_best = i0_best;
                            d0_best = d;
                            i0_best = idx;
                        } else {
                            d3_best = d2_best;
                            i3_best = i2_best;
                            d2_best = d1_best;
                            i2_best = i1_best;
                            d1_best = d;
                            i1_best = idx;
                        }
                    } else if d < d2_best {
                        d3_best = d2_best;
                        i3_best = i2_best;
                        d2_best = d;
                        i2_best = idx;
                    } else {
                        d3_best = d;
                        i3_best = idx;
                    }
                    if filled < slots {
                        filled += 1;
                    }
                }
            }};
        }

        if m0 != 0 {
            let a0 = vd0.to_array();
            while m0 != 0 {
                let k = m0.trailing_zeros() as usize;
                m0 &= m0 - 1;
                insert4!(a0[k], blk.idx0[k]);
            }
        }
        if m1 != 0 {
            let a1 = vd1.to_array();
            while m1 != 0 {
                let k = m1.trailing_zeros() as usize;
                m1 &= m1 - 1;
                insert4!(a1[k], blk.idx1[k]);
            }
        }
    }

    let idxs = [i0_best, i1_best, i2_best, i3_best];
    let dists = [d0_best, d1_best, d2_best, d3_best];
    for ((oi, od), (&i, &d)) in out_idx[..filled]
        .iter_mut()
        .zip(&mut out_dist[..filled])
        .zip(idxs.iter().zip(dists.iter()))
    {
        *oi = i;
        *od = d;
    }
    filled
}

#[archmage::attune(_*_t, inline(never))]
fn k_nearest_seeded_dists_tier(
    token: Token,
    palette: &crate::palette::Palette,
    color: OKLab,
    seed: u8,
    max_dist_sq: f32,
    out_idx: &mut [u8],
    out_dist: &mut [f32],
) -> usize {
    k_nearest_seeded_dists_impl(token, palette, color, seed, max_dist_sq, out_idx, out_dist)
}

/// SIMD seeded top-4 search returning both indices and squared distances,
/// pruning any neighbor whose distance strictly exceeds `max_dist_sq`.
#[inline(always)]
pub(crate) fn k_nearest_seeded_dists_simd<T: F32x8Convert>(
    token: T,
    palette: &crate::palette::Palette,
    color: OKLab,
    seed: u8,
    max_dist_sq: f32,
    out_idx: &mut [u8],
    out_dist: &mut [f32],
) -> usize {
    dispatch_outlined_token!(
        token,
        k_nearest_seeded_dists_tier_v3_t,
        k_nearest_seeded_dists_tier_neon_t,
        k_nearest_seeded_dists_tier_wasm128_t,
        k_nearest_seeded_dists_tier_scalar_t,
        k_nearest_seeded_dists_impl,
        (palette, color, seed, max_dist_sq, out_idx, out_dist)
    )
}

#[cfg(feature = "joint")]
#[inline(always)]
fn k_nearest_seeded_within_impl<T: F32x8Convert>(
    token: T,
    palette: &crate::palette::Palette,
    color: OKLab,
    seed: u8,
    max_dist_sq: f32,
    out_idx: &mut [u8],
    out_dists: &mut [f32],
) -> usize {
    let slots = out_idx.len().min(out_dists.len()).min(8);
    if slots == 0 {
        return 0;
    }

    let entries = palette.entries_oklab();
    let s = seed as usize;
    let d_seed = color.distance_sq(entries[s]);
    let blk = &palette.nbr_blocks()[s];

    let mut best = [(0u8, f32::MAX); 8];
    let mut filled = 0usize;
    if d_seed <= max_dist_sq {
        best[0] = (seed, d_seed);
        filled = 1;
    }

    if blk.count > 0 {
        let (vd0, vd1) = nbr_dists_16(token, blk, color);
        let vmax = f32x8::splat_t(token, max_dist_sq);
        let mut m0 = vd0.simd_le(vmax).bitcast_to_i32().bitmask();
        let mut m1 = vd1.simd_le(vmax).bitcast_to_i32().bitmask();

        macro_rules! insert_k {
            ($d:expr, $idx:expr) => {{
                let d = $d;
                let idx = $idx;
                if filled < slots {
                    let mut pos = filled;
                    while pos > 0 && best[pos - 1].1 > d {
                        best[pos] = best[pos - 1];
                        pos -= 1;
                    }
                    best[pos] = (idx, d);
                    filled += 1;
                } else if d < best[slots - 1].1 {
                    let mut pos = slots - 1;
                    while pos > 0 && best[pos - 1].1 > d {
                        best[pos] = best[pos - 1];
                        pos -= 1;
                    }
                    best[pos] = (idx, d);
                }
            }};
        }

        if m0 != 0 {
            let a0 = vd0.to_array();
            while m0 != 0 {
                let k = m0.trailing_zeros() as usize;
                m0 &= m0 - 1;
                insert_k!(a0[k], blk.idx0[k]);
            }
        }
        if m1 != 0 {
            let a1 = vd1.to_array();
            while m1 != 0 {
                let k = m1.trailing_zeros() as usize;
                m1 &= m1 - 1;
                insert_k!(a1[k], blk.idx1[k]);
            }
        }
    }

    for i in 0..filled {
        out_idx[i] = best[i].0;
        out_dists[i] = best[i].1;
    }
    filled
}

#[cfg(feature = "joint")]
#[archmage::attune(_*_t, inline(never))]
fn k_nearest_seeded_within_tier(
    token: Token,
    palette: &crate::palette::Palette,
    color: OKLab,
    seed: u8,
    max_dist_sq: f32,
    out_idx: &mut [u8],
    out_dists: &mut [f32],
) -> usize {
    k_nearest_seeded_within_impl(token, palette, color, seed, max_dist_sq, out_idx, out_dists)
}

/// SIMD seeded top-K (`K <= 8`) search within `max_dist_sq`, sorted by ascending
/// distance with exact insertion-order tie-breaking matching `Palette::k_nearest_seeded`.
#[cfg(feature = "joint")]
#[inline(always)]
pub(crate) fn k_nearest_seeded_within_simd<T: F32x8Convert>(
    token: T,
    palette: &crate::palette::Palette,
    color: OKLab,
    seed: u8,
    max_dist_sq: f32,
    out_idx: &mut [u8],
    out_dists: &mut [f32],
) -> usize {
    dispatch_outlined_token!(
        token,
        k_nearest_seeded_within_tier_v3_t,
        k_nearest_seeded_within_tier_neon_t,
        k_nearest_seeded_within_tier_wasm128_t,
        k_nearest_seeded_within_tier_scalar_t,
        k_nearest_seeded_within_impl,
        (palette, color, seed, max_dist_sq, out_idx, out_dists)
    )
}

/// 8-wide AoSoA chunk of 4D OKLabA centroids (128 bytes = 2 cache lines),
/// used by 4D MacQueen k-means in `median_cut`.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub(crate) struct AlphaChunk {
    pub(crate) l: [f32; 8],
    pub(crate) a: [f32; 8],
    pub(crate) b: [f32; 8],
    pub(crate) alpha: [f32; 8],
}

/// 8-wide AoSoA slab of semi-transparent 4D OKLabA palette entries sorted by ascending alpha.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub(crate) struct AlphaSlabChunk {
    pub(crate) l: [f32; 8],
    pub(crate) a: [f32; 8],
    pub(crate) b: [f32; 8],
    pub(crate) alpha: [f32; 8],
    pub(crate) min_alpha: f32,
    pub(crate) max_alpha: f32,
    pub(crate) orig_idx: [u8; 8],
}

/// 8-wide AoSoA slab of opaque (`alpha == 1.0`) palette entries sorted by ascending `l`.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub(crate) struct OpaqueSlabChunk {
    pub(crate) l: [f32; 8],
    pub(crate) a: [f32; 8],
    pub(crate) b: [f32; 8],
    pub(crate) min_l: f32,
    pub(crate) max_l: f32,
    pub(crate) orig_idx: [u8; 8],
}

/// 4D OKLabA palette split into alpha-sorted semi-transparent slabs and
/// luminance-sorted opaque slabs for 100%-exact outward-pruning SIMD search.
///
/// For any non-negative query alpha:
/// - Semi-transparent entries (`alpha < 1.0`) are sorted by `(alpha, orig_idx)`:
///   `OKLabA::distance_sq >= (qal - cal)²`, pruning distant alpha slabs.
/// - Opaque entries (`alpha == 1.0`) are sorted by `(l, orig_idx)`:
///   `OKLabA::distance_sq >= (ql - cl)² * ((qal + 1) * 0.5) + (qal - 1)²`,
///   pruning distant luminance slabs (and skipping all opaque slabs in one
///   compare whenever `(qal - 1)² > best_dist`).
///
/// Unused lanes are padded with `l = f32::INFINITY` (and `alpha = f32::INFINITY`
/// in semi slabs) so their distance is always `+inf` for any finite query.
#[derive(Debug, Clone)]
pub(crate) struct PaletteSimdAlpha {
    semi_chunks: Vec<AlphaSlabChunk>,
    semi_alpha_to_chunk: [u8; 256],
    opaque_chunks: Vec<OpaqueSlabChunk>,
    opaque_l_to_chunk: [u8; 256],
    start: usize,
}

impl PaletteSimdAlpha {
    fn from_entries(items: Vec<(u8, OKLab, f32)>, start: usize) -> Self {
        let mut semi_items = Vec::new();
        let mut opaque_items = Vec::new();
        for (idx, lab, alpha) in items {
            if alpha == 1.0 {
                opaque_items.push((idx, lab));
            } else {
                semi_items.push((idx, lab, alpha));
            }
        }

        let mut semi_keys: Vec<(f32, u32)> = semi_items
            .iter()
            .enumerate()
            .map(|(pos, &(idx, _, alpha))| (alpha, ((idx as u32) << 16) | (pos as u32)))
            .collect();
        sort_f32_u32(&mut semi_keys);
        let semi_items: Vec<_> = semi_keys
            .iter()
            .map(|&(_, packed)| semi_items[(packed & 0xFFFF) as usize])
            .collect();

        let mut opaque_keys: Vec<(f32, u32)> = opaque_items
            .iter()
            .enumerate()
            .map(|(pos, &(idx, lab))| (lab.l, ((idx as u32) << 16) | (pos as u32)))
            .collect();
        sort_f32_u32(&mut opaque_keys);
        let opaque_items: Vec<_> = opaque_keys
            .iter()
            .map(|&(_, packed)| opaque_items[(packed & 0xFFFF) as usize])
            .collect();

        let mut semi_chunks = Vec::with_capacity(semi_items.len().div_ceil(8));
        for slice in semi_items.chunks(8) {
            let mut chunk = AlphaSlabChunk {
                l: [f32::INFINITY; 8],
                a: [0.0; 8],
                b: [0.0; 8],
                alpha: [f32::INFINITY; 8],
                min_alpha: slice[0].2,
                max_alpha: slice[slice.len() - 1].2,
                orig_idx: [u8::MAX; 8],
            };
            for (lane, &(orig_idx, lab, alpha)) in slice.iter().enumerate() {
                chunk.l[lane] = lab.l;
                chunk.a[lane] = lab.a;
                chunk.b[lane] = lab.b;
                chunk.alpha[lane] = alpha;
                chunk.orig_idx[lane] = orig_idx;
            }
            semi_chunks.push(chunk);
        }

        let mut semi_alpha_to_chunk = [0u8; 256];
        if !semi_chunks.is_empty() {
            for (bin, slot) in semi_alpha_to_chunk.iter_mut().enumerate() {
                let target = bin as f32 / 255.0;
                let mut best_c = 0usize;
                let mut best_gap = f32::INFINITY;
                let mut best_mid_diff = f32::INFINITY;
                for (ci, c) in semi_chunks.iter().enumerate() {
                    let gap = if target < c.min_alpha {
                        c.min_alpha - target
                    } else if target > c.max_alpha {
                        target - c.max_alpha
                    } else {
                        0.0
                    };
                    let mid_diff = (0.5 * (c.min_alpha + c.max_alpha) - target).abs();
                    if gap < best_gap || (gap == best_gap && mid_diff < best_mid_diff) {
                        best_gap = gap;
                        best_mid_diff = mid_diff;
                        best_c = ci;
                    }
                }
                *slot = best_c as u8;
            }
        }

        let mut opaque_chunks = Vec::with_capacity(opaque_items.len().div_ceil(8));
        for slice in opaque_items.chunks(8) {
            let mut chunk = OpaqueSlabChunk {
                l: [f32::INFINITY; 8],
                a: [0.0; 8],
                b: [0.0; 8],
                min_l: slice[0].1.l,
                max_l: slice[slice.len() - 1].1.l,
                orig_idx: [u8::MAX; 8],
            };
            for (lane, &(orig_idx, lab)) in slice.iter().enumerate() {
                chunk.l[lane] = lab.l;
                chunk.a[lane] = lab.a;
                chunk.b[lane] = lab.b;
                chunk.orig_idx[lane] = orig_idx;
            }
            opaque_chunks.push(chunk);
        }

        let mut opaque_l_to_chunk = [0u8; 256];
        if !opaque_chunks.is_empty() {
            for (bin, slot) in opaque_l_to_chunk.iter_mut().enumerate() {
                let target = bin as f32 / 255.0;
                let mut best_c = 0usize;
                let mut best_gap = f32::INFINITY;
                let mut best_mid_diff = f32::INFINITY;
                for (ci, c) in opaque_chunks.iter().enumerate() {
                    let gap = if target < c.min_l {
                        c.min_l - target
                    } else if target > c.max_l {
                        target - c.max_l
                    } else {
                        0.0
                    };
                    let mid_diff = (0.5 * (c.min_l + c.max_l) - target).abs();
                    if gap < best_gap || (gap == best_gap && mid_diff < best_mid_diff) {
                        best_gap = gap;
                        best_mid_diff = mid_diff;
                        best_c = ci;
                    }
                }
                *slot = best_c as u8;
            }
        }

        Self {
            semi_chunks,
            semi_alpha_to_chunk,
            opaque_chunks,
            opaque_l_to_chunk,
            start,
        }
    }

    pub(crate) fn from_palette(palette: &crate::palette::Palette) -> Self {
        let entries_lab = palette.entries_oklab();
        let entries_rgba = palette.entries_rgba();
        let start = usize::from(palette.transparent_index().is_some());
        let visible = entries_lab.len().saturating_sub(start);
        let mut items = Vec::with_capacity(visible);
        for i in 0..visible {
            let idx = start + i;
            items.push((
                idx as u8,
                entries_lab[idx],
                entries_rgba[idx][3] as f32 / 255.0,
            ));
        }
        Self::from_entries(items, start)
    }

    pub(crate) fn from_oklaba_slice(entries: &[crate::oklab::OKLabA]) -> Self {
        let mut items = Vec::with_capacity(entries.len());
        for (i, e) in entries.iter().enumerate() {
            items.push((i as u8, e.lab, e.alpha));
        }
        Self::from_entries(items, 0)
    }

    #[inline(always)]
    pub(crate) fn has_opaque_entries(&self) -> bool {
        !self.opaque_chunks.is_empty()
    }
}

/// Update `(best_d, best_idx)` from a chunk's 8 lane distances preserving
/// exact lowest-original-index tie-breaking.
#[inline(always)]
fn update_best_from_dist8<T: F32x8Convert>(
    token: T,
    dist: f32x8<T>,
    orig_idx: &[u8; 8],
    best_d: &mut f32,
    best_idx: &mut u8,
) {
    let m = dist.reduce_min();
    if m <= *best_d {
        let mut mask = dist
            .simd_eq(f32x8::splat_t(token, m))
            .bitcast_to_i32()
            .bitmask();
        if m < *best_d {
            *best_d = m;
            let mut winner = u8::MAX;
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                winner = winner.min(orig_idx[lane]);
            }
            *best_idx = winner;
        } else {
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                *best_idx = (*best_idx).min(orig_idx[lane]);
            }
        }
    }
}

/// Evaluate one 8-wide semi-transparent 4D OKLabA slab.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn update_best_alpha_chunk<T: F32x8Convert>(
    token: T,
    c: &AlphaSlabChunk,
    ql: f32x8<T>,
    qa: f32x8<T>,
    qb: f32x8<T>,
    qal: f32x8<T>,
    half: f32x8<T>,
    best_d: &mut f32,
    best_idx: &mut u8,
) {
    let dl = ql - f32x8::load_t(token, &c.l);
    let da = qa - f32x8::load_t(token, &c.a);
    let db = qb - f32x8::load_t(token, &c.b);
    let cal = f32x8::load_t(token, &c.alpha);
    let dal = qal - cal;
    let dist = (dl * dl + da * da + db * db) * ((qal + cal) * half) + dal * dal;
    update_best_from_dist8(token, dist, &c.orig_idx, best_d, best_idx);
}

/// Evaluate one 8-wide opaque (`alpha == 1.0`) slab with hoisted `avg` and `alpha_term`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn update_best_opaque_chunk<T: F32x8Convert>(
    token: T,
    c: &OpaqueSlabChunk,
    ql: f32x8<T>,
    qa: f32x8<T>,
    qb: f32x8<T>,
    avg_v: f32x8<T>,
    alpha_term_v: f32x8<T>,
    best_d: &mut f32,
    best_idx: &mut u8,
) {
    let dl = ql - f32x8::load_t(token, &c.l);
    let da = qa - f32x8::load_t(token, &c.a);
    let db = qb - f32x8::load_t(token, &c.b);
    let dist = (dl * dl + da * da + db * db) * avg_v + alpha_term_v;
    update_best_from_dist8(token, dist, &c.orig_idx, best_d, best_idx);
}

/// Search luminance-sorted opaque slabs outward from `color.l` using exact
/// lower bound `(l_gap)² * avg + (alpha - 1)² > best_d`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn search_opaque_slabs<T: F32x8Convert>(
    token: T,
    pal: &PaletteSimdAlpha,
    color: OKLab,
    alpha: f32,
    ql: f32x8<T>,
    qa: f32x8<T>,
    qb: f32x8<T>,
    best_d: &mut f32,
    best_idx: &mut u8,
) {
    let n = pal.opaque_chunks.len();
    if n == 0 {
        return;
    }
    let dal = alpha - 1.0;
    let alpha_term = dal * dal;
    if alpha_term > *best_d {
        return;
    }
    let avg = (alpha + 1.0) * 0.5;
    let avg_v = f32x8::splat_t(token, avg);
    let alpha_term_v = f32x8::splat_t(token, alpha_term);

    let l_bin = ((color.l.clamp(0.0, 1.0) * 255.0) + 0.5) as usize;
    let c0 = pal.opaque_l_to_chunk[l_bin.min(255)] as usize;

    update_best_opaque_chunk(
        token,
        &pal.opaque_chunks[c0],
        ql,
        qa,
        qb,
        avg_v,
        alpha_term_v,
        best_d,
        best_idx,
    );

    let mut lo = c0;
    let mut hi = c0 + 1;
    let mut lo_active = lo > 0;
    let mut hi_active = hi < n;
    while lo_active || hi_active {
        if lo_active {
            lo -= 1;
            let c = &pal.opaque_chunks[lo];
            let gap = color.l - c.max_l;
            if gap > 0.0 && (gap * gap) * avg + alpha_term > *best_d {
                lo_active = false;
            } else {
                update_best_opaque_chunk(
                    token,
                    c,
                    ql,
                    qa,
                    qb,
                    avg_v,
                    alpha_term_v,
                    best_d,
                    best_idx,
                );
                lo_active = lo > 0;
            }
        }
        if hi_active {
            let c = &pal.opaque_chunks[hi];
            let gap = c.min_l - color.l;
            if gap > 0.0 && (gap * gap) * avg + alpha_term > *best_d {
                hi_active = false;
            } else {
                update_best_opaque_chunk(
                    token,
                    c,
                    ql,
                    qa,
                    qb,
                    avg_v,
                    alpha_term_v,
                    best_d,
                    best_idx,
                );
                hi += 1;
                hi_active = hi < n;
            }
        }
    }
}

/// Search alpha-sorted semi-transparent slabs outward from `alpha`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn search_semi_slabs<T: F32x8Convert>(
    token: T,
    pal: &PaletteSimdAlpha,
    alpha: f32,
    ql: f32x8<T>,
    qa: f32x8<T>,
    qb: f32x8<T>,
    qal: f32x8<T>,
    half: f32x8<T>,
    best_d: &mut f32,
    best_idx: &mut u8,
) {
    let n = pal.semi_chunks.len();
    if n == 0 {
        return;
    }

    let bin = ((alpha.clamp(0.0, 1.0) * 255.0) + 0.5) as usize;
    let c0 = pal.semi_alpha_to_chunk[bin.min(255)] as usize;

    let first = &pal.semi_chunks[c0];
    let first_gap = if alpha > first.max_alpha {
        alpha - first.max_alpha
    } else if alpha < first.min_alpha {
        first.min_alpha - alpha
    } else {
        0.0
    };
    if first_gap > 0.0 && first_gap * first_gap > *best_d {
        return;
    }

    update_best_alpha_chunk(token, first, ql, qa, qb, qal, half, best_d, best_idx);

    let mut lo = c0;
    let mut hi = c0 + 1;
    let mut lo_active = lo > 0;
    let mut hi_active = hi < n;
    while lo_active || hi_active {
        if lo_active {
            lo -= 1;
            let c = &pal.semi_chunks[lo];
            let gap = alpha - c.max_alpha;
            if gap > 0.0 && gap * gap > *best_d {
                lo_active = false;
            } else {
                update_best_alpha_chunk(token, c, ql, qa, qb, qal, half, best_d, best_idx);
                lo_active = lo > 0;
            }
        }
        if hi_active {
            let c = &pal.semi_chunks[hi];
            let gap = c.min_alpha - alpha;
            if gap > 0.0 && gap * gap > *best_d {
                hi_active = false;
            } else {
                update_best_alpha_chunk(token, c, ql, qa, qb, qal, half, best_d, best_idx);
                hi += 1;
                hi_active = hi < n;
            }
        }
    }
}

/// Exact SIMD 4D OKLabA nearest-neighbor search (called inside hoisted
/// `#[archmage::attune]` loops). Matches `Palette::nearest_with_alpha` and
/// `OKLabA::distance_sq` arithmetic and lowest-index tie-breaking bit-for-bit.
#[inline(always)]
pub(crate) fn nearest_alpha_simd<T: F32x8Convert>(
    token: T,
    pal: &PaletteSimdAlpha,
    color: OKLab,
    alpha: f32,
) -> u8 {
    nearest_alpha_seeded_simd(token, pal, color, alpha, f32::INFINITY, pal.start as u8)
}

/// Exact SIMD 4D OKLabA nearest-neighbor search seeded with an upper-bound
/// `(init_best_d, init_best_idx)` from a known valid palette entry.
///
/// The tighter initial `best_d` immediately prunes distant alpha/luminance
/// slabs while preserving bit-identical lowest-index tie-breaking.
#[inline(always)]
pub(crate) fn nearest_alpha_seeded_simd<T: F32x8Convert>(
    token: T,
    pal: &PaletteSimdAlpha,
    color: OKLab,
    alpha: f32,
    init_best_d: f32,
    init_best_idx: u8,
) -> u8 {
    if pal.semi_chunks.is_empty() && pal.opaque_chunks.is_empty() {
        return pal.start as u8;
    }

    let ql = f32x8::splat_t(token, color.l);
    let qa = f32x8::splat_t(token, color.a);
    let qb = f32x8::splat_t(token, color.b);
    let qal = f32x8::splat_t(token, alpha);
    let half = f32x8::splat_t(token, 0.5);

    let mut best_d = init_best_d;
    let mut best_idx = init_best_idx;

    if alpha < 0.0 {
        for c in &pal.semi_chunks {
            update_best_alpha_chunk(token, c, ql, qa, qb, qal, half, &mut best_d, &mut best_idx);
        }
        let dal = alpha - 1.0;
        let avg_v = f32x8::splat_t(token, (alpha + 1.0) * 0.5);
        let alpha_term_v = f32x8::splat_t(token, dal * dal);
        for c in &pal.opaque_chunks {
            update_best_opaque_chunk(
                token,
                c,
                ql,
                qa,
                qb,
                avg_v,
                alpha_term_v,
                &mut best_d,
                &mut best_idx,
            );
        }
        return best_idx;
    }

    if alpha >= 1.0 {
        // Opaque query: search luminance-sorted opaque slabs first to establish
        // a tight bound, then prune almost all semi-transparent slabs in 1 check.
        search_opaque_slabs(
            token,
            pal,
            color,
            alpha,
            ql,
            qa,
            qb,
            &mut best_d,
            &mut best_idx,
        );
        search_semi_slabs(
            token,
            pal,
            alpha,
            ql,
            qa,
            qb,
            qal,
            half,
            &mut best_d,
            &mut best_idx,
        );
    } else {
        // Semi-transparent query: search alpha-sorted semi slabs first, then
        // skip all opaque slabs in 1 compare unless `(alpha - 1)² <= best_d`.
        search_semi_slabs(
            token,
            pal,
            alpha,
            ql,
            qa,
            qb,
            qal,
            half,
            &mut best_d,
            &mut best_idx,
        );
        search_opaque_slabs(
            token,
            pal,
            color,
            alpha,
            ql,
            qa,
            qb,
            &mut best_d,
            &mut best_idx,
        );
    }

    best_idx
}

/// Exact SIMD 4D OKLabA nearest-neighbor search with opaque-pixel preservation.
///
/// When `require_opaque` is true (`pixel.a == 255`) and the palette has at
/// least one opaque entry, searches only `opaque_chunks` so an opaque pixel
/// never turns semi-transparent and skips `semi_chunks` entirely.
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
pub(crate) fn nearest_alpha_for_pixel_simd<T: F32x8Convert>(
    token: T,
    pal: &PaletteSimdAlpha,
    color: OKLab,
    alpha: f32,
    require_opaque: bool,
) -> u8 {
    if require_opaque && !pal.opaque_chunks.is_empty() {
        let ql = f32x8::splat_t(token, color.l);
        let qa = f32x8::splat_t(token, color.a);
        let qb = f32x8::splat_t(token, color.b);
        let mut best_d = f32::INFINITY;
        let mut best_idx = pal.start as u8;
        search_opaque_slabs(
            token,
            pal,
            color,
            1.0,
            ql,
            qa,
            qb,
            &mut best_d,
            &mut best_idx,
        );
        return best_idx;
    }
    nearest_alpha_simd(token, pal, color, alpha)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn insert_topk_from_dist8<T: F32x8Convert>(
    token: T,
    dist: f32x8<T>,
    orig_idx: &[u8; 8],
    max_dist_sq: f32,
    k: usize,
    out_idx: &mut [u8],
    out_dist: &mut [f32],
    found: &mut usize,
) -> f32 {
    let mut cutoff = if *found == k {
        out_dist[k - 1].min(max_dist_sq)
    } else {
        max_dist_sq
    };
    let mut mask = dist
        .simd_le(f32x8::splat_t(token, cutoff))
        .bitcast_to_i32()
        .bitmask();
    if mask == 0 {
        return cutoff;
    }
    let arr = dist.to_array();
    while mask != 0 {
        let lane = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let d = arr[lane];
        let idx = orig_idx[lane];
        if *found == k {
            let worst_d = out_dist[k - 1];
            if d > worst_d || (d == worst_d && idx >= out_idx[k - 1]) {
                continue;
            }
        }
        let pos = if *found < k {
            let p = *found;
            *found += 1;
            p
        } else {
            k - 1
        };
        let mut insert = pos;
        while insert > 0
            && (d < out_dist[insert - 1]
                || (d == out_dist[insert - 1] && idx < out_idx[insert - 1]))
        {
            out_dist[insert] = out_dist[insert - 1];
            out_idx[insert] = out_idx[insert - 1];
            insert -= 1;
        }
        out_dist[insert] = d;
        out_idx[insert] = idx;
        if *found == k {
            cutoff = out_dist[k - 1].min(max_dist_sq);
        }
    }
    cutoff
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn opaque_chunk_dist8<T: F32x8Convert>(
    token: T,
    c: &OpaqueSlabChunk,
    ql: f32x8<T>,
    qa: f32x8<T>,
    qb: f32x8<T>,
    avg_v: f32x8<T>,
    alpha_term_v: f32x8<T>,
) -> f32x8<T> {
    let dl = ql - f32x8::load_t(token, &c.l);
    let da = qa - f32x8::load_t(token, &c.a);
    let db = qb - f32x8::load_t(token, &c.b);
    (dl * dl + da * da + db * db) * avg_v + alpha_term_v
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn semi_chunk_dist8<T: F32x8Convert>(
    token: T,
    c: &AlphaSlabChunk,
    ql: f32x8<T>,
    qa: f32x8<T>,
    qb: f32x8<T>,
    qal: f32x8<T>,
    half: f32x8<T>,
) -> f32x8<T> {
    let dl = ql - f32x8::load_t(token, &c.l);
    let da = qa - f32x8::load_t(token, &c.a);
    let db = qb - f32x8::load_t(token, &c.b);
    let cal = f32x8::load_t(token, &c.alpha);
    let dal = qal - cal;
    (dl * dl + da * da + db * db) * ((qal + cal) * half) + dal * dal
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn search_opaque_slabs_topk<T: F32x8Convert>(
    token: T,
    pal: &PaletteSimdAlpha,
    color: OKLab,
    alpha: f32,
    ql: f32x8<T>,
    qa: f32x8<T>,
    qb: f32x8<T>,
    max_dist_sq: f32,
    k: usize,
    out_idx: &mut [u8],
    out_dist: &mut [f32],
    found: &mut usize,
) {
    let n = pal.opaque_chunks.len();
    if n == 0 {
        return;
    }
    let dal = alpha - 1.0;
    let alpha_term = dal * dal;
    let mut cutoff = if *found == k {
        out_dist[k - 1].min(max_dist_sq)
    } else {
        max_dist_sq
    };
    if alpha_term > cutoff {
        return;
    }
    let avg = (alpha + 1.0) * 0.5;
    let avg_v = f32x8::splat_t(token, avg);
    let alpha_term_v = f32x8::splat_t(token, alpha_term);

    let l_bin = ((color.l.clamp(0.0, 1.0) * 255.0) + 0.5) as usize;
    let c0 = pal.opaque_l_to_chunk[l_bin.min(255)] as usize;

    let c_init = &pal.opaque_chunks[c0];
    cutoff = insert_topk_from_dist8(
        token,
        opaque_chunk_dist8(token, c_init, ql, qa, qb, avg_v, alpha_term_v),
        &c_init.orig_idx,
        max_dist_sq,
        k,
        out_idx,
        out_dist,
        found,
    );

    let mut lo = c0;
    let mut hi = c0 + 1;
    let mut lo_active = lo > 0;
    let mut hi_active = hi < n;
    while lo_active || hi_active {
        if lo_active {
            lo -= 1;
            let c = &pal.opaque_chunks[lo];
            let gap = color.l - c.max_l;
            if gap > 0.0 && (gap * gap) * avg + alpha_term > cutoff {
                lo_active = false;
            } else {
                cutoff = insert_topk_from_dist8(
                    token,
                    opaque_chunk_dist8(token, c, ql, qa, qb, avg_v, alpha_term_v),
                    &c.orig_idx,
                    max_dist_sq,
                    k,
                    out_idx,
                    out_dist,
                    found,
                );
                lo_active = lo > 0;
            }
        }
        if hi_active {
            let c = &pal.opaque_chunks[hi];
            let gap = c.min_l - color.l;
            if gap > 0.0 && (gap * gap) * avg + alpha_term > cutoff {
                hi_active = false;
            } else {
                cutoff = insert_topk_from_dist8(
                    token,
                    opaque_chunk_dist8(token, c, ql, qa, qb, avg_v, alpha_term_v),
                    &c.orig_idx,
                    max_dist_sq,
                    k,
                    out_idx,
                    out_dist,
                    found,
                );
                hi += 1;
                hi_active = hi < n;
            }
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn search_semi_slabs_topk<T: F32x8Convert>(
    token: T,
    pal: &PaletteSimdAlpha,
    alpha: f32,
    ql: f32x8<T>,
    qa: f32x8<T>,
    qb: f32x8<T>,
    qal: f32x8<T>,
    half: f32x8<T>,
    max_dist_sq: f32,
    k: usize,
    out_idx: &mut [u8],
    out_dist: &mut [f32],
    found: &mut usize,
) {
    let n = pal.semi_chunks.len();
    if n == 0 {
        return;
    }
    let mut cutoff = if *found == k {
        out_dist[k - 1].min(max_dist_sq)
    } else {
        max_dist_sq
    };
    let bin = ((alpha.clamp(0.0, 1.0) * 255.0) + 0.5) as usize;
    let c0 = pal.semi_alpha_to_chunk[bin.min(255)] as usize;
    let first = &pal.semi_chunks[c0];
    let first_gap = if alpha > first.max_alpha {
        alpha - first.max_alpha
    } else if alpha < first.min_alpha {
        first.min_alpha - alpha
    } else {
        0.0
    };
    if first_gap > 0.0 && first_gap * first_gap > cutoff {
        return;
    }

    cutoff = insert_topk_from_dist8(
        token,
        semi_chunk_dist8(token, first, ql, qa, qb, qal, half),
        &first.orig_idx,
        max_dist_sq,
        k,
        out_idx,
        out_dist,
        found,
    );

    let mut lo = c0;
    let mut hi = c0 + 1;
    let mut lo_active = lo > 0;
    let mut hi_active = hi < n;
    while lo_active || hi_active {
        if lo_active {
            lo -= 1;
            let c = &pal.semi_chunks[lo];
            let gap = alpha - c.max_alpha;
            if gap > 0.0 && gap * gap > cutoff {
                lo_active = false;
            } else {
                cutoff = insert_topk_from_dist8(
                    token,
                    semi_chunk_dist8(token, c, ql, qa, qb, qal, half),
                    &c.orig_idx,
                    max_dist_sq,
                    k,
                    out_idx,
                    out_dist,
                    found,
                );
                lo_active = lo > 0;
            }
        }
        if hi_active {
            let c = &pal.semi_chunks[hi];
            let gap = c.min_alpha - alpha;
            if gap > 0.0 && gap * gap > cutoff {
                hi_active = false;
            } else {
                cutoff = insert_topk_from_dist8(
                    token,
                    semi_chunk_dist8(token, c, ql, qa, qb, qal, half),
                    &c.orig_idx,
                    max_dist_sq,
                    k,
                    out_idx,
                    out_dist,
                    found,
                );
                hi += 1;
                hi_active = hi < n;
            }
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn k_nearest_alpha_impl<T: F32x8Convert>(
    token: T,
    pal: &PaletteSimdAlpha,
    color: OKLab,
    alpha: f32,
    require_opaque: bool,
    max_dist_sq: f32,
    out_idx: &mut [u8],
    out_dist: &mut [f32],
) -> usize {
    let k = out_idx.len().min(out_dist.len());
    if k == 0 {
        return 0;
    }

    let ql = f32x8::splat_t(token, color.l);
    let qa = f32x8::splat_t(token, color.a);
    let qb = f32x8::splat_t(token, color.b);
    let mut found = 0usize;

    if require_opaque {
        search_opaque_slabs_topk(
            token,
            pal,
            color,
            1.0,
            ql,
            qa,
            qb,
            max_dist_sq,
            k,
            out_idx,
            out_dist,
            &mut found,
        );
        return found;
    }

    let qal = f32x8::splat_t(token, alpha);
    let half = f32x8::splat_t(token, 0.5);
    search_semi_slabs_topk(
        token,
        pal,
        alpha,
        ql,
        qa,
        qb,
        qal,
        half,
        max_dist_sq,
        k,
        out_idx,
        out_dist,
        &mut found,
    );
    search_opaque_slabs_topk(
        token,
        pal,
        color,
        alpha,
        ql,
        qa,
        qb,
        max_dist_sq,
        k,
        out_idx,
        out_dist,
        &mut found,
    );
    found
}

#[archmage::attune(_*_t, inline(never))]
#[allow(clippy::too_many_arguments)]
fn k_nearest_alpha_tier(
    token: Token,
    pal: &PaletteSimdAlpha,
    color: OKLab,
    alpha: f32,
    require_opaque: bool,
    max_dist_sq: f32,
    out_idx: &mut [u8],
    out_dist: &mut [f32],
) -> usize {
    k_nearest_alpha_impl(
        token,
        pal,
        color,
        alpha,
        require_opaque,
        max_dist_sq,
        out_idx,
        out_dist,
    )
}

/// Exact SIMD 4D OKLabA K-nearest search within `max_dist_sq`, sorted by
/// ascending distance (breaking ties by lowest palette index).
///
/// When `require_opaque` is true, only `opaque_chunks` are searched so opaque
/// pixels never adopt semi-transparent palette entries.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn k_nearest_alpha_simd<T: F32x8Convert>(
    token: T,
    pal: &PaletteSimdAlpha,
    color: OKLab,
    alpha: f32,
    require_opaque: bool,
    max_dist_sq: f32,
    out_idx: &mut [u8],
    out_dist: &mut [f32],
) -> usize {
    dispatch_outlined_token!(
        token,
        k_nearest_alpha_tier_v3_t,
        k_nearest_alpha_tier_neon_t,
        k_nearest_alpha_tier_wasm128_t,
        k_nearest_alpha_tier_scalar_t,
        k_nearest_alpha_impl,
        (
            pal,
            color,
            alpha,
            require_opaque,
            max_dist_sq,
            out_idx,
            out_dist
        )
    )
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::oklab;
    use crate::palette::{Palette, PaletteSortStrategy};

    #[test]
    fn batch_conversion_matches_scalar_bits() {
        let pixels: Vec<_> = (0..33)
            .map(|i| crate::packed::Rgb8::new((7 * i) as u8, (13 * i) as u8, (19 * i) as u8))
            .collect();
        let mut actual = [[0.0; 3]; 33];
        let mut scalar = [[0.0; 3]; 33];
        batch_srgb_to_oklab(&pixels, &mut actual);
        batch_srgb_to_oklab_dispatch_scalar(
            archmage::ScalarToken,
            PixelSlice::Rgb(&pixels),
            LabOutSlice::Triples(&mut scalar),
        );
        assert_eq!(
            actual.map(|pixel| pixel.map(f32::to_bits)),
            scalar.map(|pixel| pixel.map(f32::to_bits)),
        );
    }

    #[test]
    fn scalar_palette_search_keeps_first_index_on_ties() {
        let mut entries = [OKLab::new(0.0, 0.0, 0.0); 10];
        entries[1] = OKLab::new(0.75, 0.0, 0.0);
        entries[8] = OKLab::new(0.5, 0.0, 0.0);
        entries[9] = entries[1];
        let palette = PaletteSimd::from_oklab_slice(&entries, 0);
        let queries = [
            OKLab::new(0.625, 0.0, 0.0),
            entries[9],
            entries[8],
            entries[0],
        ];
        let expected = [1, 1, 8, 0];
        let mut scalar = [0; 4];
        let mut dispatched = [0; 4];

        palette_nearest_batch_dispatch_scalar(
            archmage::ScalarToken,
            &palette,
            &queries,
            &mut scalar,
        );
        palette.nearest_batch(&queries, &mut dispatched);
        assert_eq!(scalar, expected);
        assert_eq!(dispatched, expected);
        assert_eq!(
            queries.map(|color| {
                palette_nearest_dispatch_scalar(archmage::ScalarToken, &palette, color)
            }),
            expected,
        );
    }

    #[test]
    fn batch_conversion_black_white_primaries() {
        let pixels = vec![
            crate::packed::Rgb8::new(0, 0, 0),       // black
            crate::packed::Rgb8::new(255, 255, 255), // white
            crate::packed::Rgb8::new(255, 0, 0),     // red
            crate::packed::Rgb8::new(0, 255, 0),     // green
            crate::packed::Rgb8::new(0, 0, 255),     // blue
            crate::packed::Rgb8::new(128, 128, 128), // mid gray
            crate::packed::Rgb8::new(255, 255, 0),   // yellow
            crate::packed::Rgb8::new(0, 255, 255),   // cyan
            crate::packed::Rgb8::new(255, 0, 255),   // magenta
        ];

        let mut out = vec![[0.0f32; 3]; pixels.len()];
        batch_srgb_to_oklab(&pixels, &mut out);

        for (i, px) in pixels.iter().enumerate() {
            let scalar = oklab::srgb_to_oklab(px.r, px.g, px.b);
            let [l, a, b] = out[i];
            assert!(
                (l - scalar.l).abs() < 2e-4
                    && (a - scalar.a).abs() < 2e-4
                    && (b - scalar.b).abs() < 2e-4,
                "pixel {i} ({},{},{}) SIMD [{l}, {a}, {b}] vs scalar [{}, {}, {}] — diff [{}, {}, {}]",
                px.r,
                px.g,
                px.b,
                scalar.l,
                scalar.a,
                scalar.b,
                (l - scalar.l).abs(),
                (a - scalar.a).abs(),
                (b - scalar.b).abs(),
            );
        }
    }

    #[test]
    fn batch_conversion_all_grays() {
        // Test all 256 gray values — exercises every LUT entry
        let pixels: Vec<crate::packed::Rgb8> = (0..=255)
            .map(|v| crate::packed::Rgb8::new(v, v, v))
            .collect();
        let mut out = vec![[0.0f32; 3]; 256];
        batch_srgb_to_oklab(&pixels, &mut out);

        for (i, px) in pixels.iter().enumerate() {
            let scalar = oklab::srgb_to_oklab(px.r, px.g, px.b);
            let [l, a, b] = out[i];
            assert!(
                (l - scalar.l).abs() < 5e-4
                    && (a - scalar.a).abs() < 5e-4
                    && (b - scalar.b).abs() < 5e-4,
                "gray {i}: SIMD [{l}, {a}, {b}] vs scalar [{}, {}, {}]",
                scalar.l,
                scalar.a,
                scalar.b,
            );
        }
    }

    #[test]
    fn batch_conversion_remainder_handling() {
        // Non-multiple-of-8 lengths
        for len in [1, 3, 7, 9, 15, 17] {
            let pixels: Vec<crate::packed::Rgb8> = (0..len)
                .map(|i| {
                    let v = (i as u16 * 37 % 256) as u8;
                    crate::packed::Rgb8::new(v, 255 - v, ((v as u16 * 3) % 256) as u8)
                })
                .collect();
            let mut out = vec![[0.0f32; 3]; len];
            batch_srgb_to_oklab(&pixels, &mut out);

            for (i, px) in pixels.iter().enumerate() {
                let scalar = oklab::srgb_to_oklab(px.r, px.g, px.b);
                let [l, a, b] = out[i];
                assert!(
                    (l - scalar.l).abs() < 5e-4
                        && (a - scalar.a).abs() < 5e-4
                        && (b - scalar.b).abs() < 5e-4,
                    "len={len} pixel {i}: SIMD [{l}, {a}, {b}] vs scalar [{}, {}, {}]",
                    scalar.l,
                    scalar.a,
                    scalar.b,
                );
            }
        }
    }

    #[test]
    fn batch_vec_matches_array_output() {
        let pixels: Vec<crate::packed::Rgb8> = (0..20)
            .map(|i| {
                let v = (i as u16 * 47 % 256) as u8;
                crate::packed::Rgb8::new(
                    v,
                    ((v as u16 + 80) % 256) as u8,
                    ((v as u16 + 160) % 256) as u8,
                )
            })
            .collect();

        let vec_result = batch_srgb_to_oklab_vec(&pixels);
        let mut arr_result = vec![[0.0f32; 3]; pixels.len()];
        batch_srgb_to_oklab(&pixels, &mut arr_result);

        for (i, (lab, arr)) in vec_result.iter().zip(arr_result.iter()).enumerate() {
            assert!(
                (lab.l - arr[0]).abs() < 1e-10
                    && (lab.a - arr[1]).abs() < 1e-10
                    && (lab.b - arr[2]).abs() < 1e-10,
                "pixel {i}: vec {:?} vs arr {:?}",
                lab,
                arr,
            );
        }
    }

    #[test]
    fn simd_nearest_matches_scalar() {
        // Build a 200-entry palette from diverse colors
        let centroids: Vec<OKLab> = (0..200)
            .map(|i| {
                let r = ((i * 37) % 256) as u8;
                let g = ((i * 73) % 256) as u8;
                let b = ((i * 131) % 256) as u8;
                oklab::srgb_to_oklab(r, g, b)
            })
            .collect();
        let palette =
            Palette::from_centroids_sorted(centroids, false, PaletteSortStrategy::DeltaMinimize);
        let simd_pal = PaletteSimd::from_palette(&palette);

        // Query a grid of colors
        for r in (0..=255).step_by(17) {
            for g in (0..=255).step_by(51) {
                for b in (0..=255).step_by(51) {
                    let color = oklab::srgb_to_oklab(r as u8, g as u8, b as u8);
                    let scalar_idx = palette.nearest(color);
                    let simd_idx = simd_pal.nearest(color);
                    assert_eq!(
                        scalar_idx, simd_idx,
                        "mismatch for sRGB({r},{g},{b}): scalar={scalar_idx}, simd={simd_idx}"
                    );
                }
            }
        }
    }

    #[test]
    fn simd_nearest_with_transparency() {
        // Palette with transparent index — should skip index 0
        let centroids: Vec<OKLab> = (0..50)
            .map(|i| {
                let v = (i * 5) as u8;
                oklab::srgb_to_oklab(v, v, v)
            })
            .collect();
        let palette = Palette::from_centroids_sorted(
            centroids,
            true, // has_transparency → index 0 reserved
            PaletteSortStrategy::Luminance,
        );
        let simd_pal = PaletteSimd::from_palette(&palette);

        // Every query should return a non-zero index
        for v in (0..=255).step_by(7) {
            let color = oklab::srgb_to_oklab(v as u8, v as u8, v as u8);
            let scalar_idx = palette.nearest(color);
            let simd_idx = simd_pal.nearest(color);
            assert_ne!(
                simd_idx, 0,
                "SIMD nearest returned transparent index for gray {v}"
            );
            assert_eq!(scalar_idx, simd_idx, "mismatch for gray {v}");
        }
    }

    #[test]
    fn alpha_slab_nearest_matches_scalar_exact() {
        use crate::oklab::OKLabA;

        #[archmage::attune(_*_t)]
        fn query_tier(token: Token, pal: &PaletteSimdAlpha, lab: OKLab, alpha: f32) -> u8 {
            nearest_alpha_simd(token, pal, lab, alpha)
        }

        // Case 1: varied alphas with duplicate colors at different indices & transparent slot
        for has_trans in [false, true] {
            let mut entries = Vec::new();
            for i in 0..75usize {
                let r = ((i * 53 + 17) % 256) as u8;
                let g = ((i * 97 + 41) % 256) as u8;
                let b = ((i * 29 + 83) % 256) as u8;
                // Mix semi-transparent, duplicate alphas, and opaque
                let a = if i % 5 == 0 {
                    255
                } else {
                    ((i * 19 + 7) % 255).max(1) as u8
                };
                entries.push(oklab::srgb_to_oklab(r, g, b).with_alpha(a as f32 / 255.0));
            }
            // Add an exact tie across two different indices
            entries.push(entries[5]);
            entries.push(entries[10].lab.with_alpha(0.25));
            entries.push(entries[10].lab.with_alpha(0.75));

            let palette =
                Palette::from_centroids_alpha(entries, has_trans, PaletteSortStrategy::Luminance);
            let simd_pal = PaletteSimdAlpha::from_palette(&palette);

            for q in 0..200usize {
                let r = ((q * 71 + 3) % 256) as u8;
                let g = ((q * 37 + 19) % 256) as u8;
                let b = ((q * 113 + 5) % 256) as u8;
                let alpha = if q % 7 == 0 {
                    1.0
                } else if q % 7 == 1 {
                    0.5 // exact midpoint between 0.25 and 0.75
                } else if q % 7 == 2 {
                    0.0
                } else {
                    (q % 256) as f32 / 255.0
                };
                let lab = oklab::srgb_to_oklab(r, g, b);
                let expected = palette.nearest_with_alpha(lab, alpha);
                let got_scalar = nearest_alpha_simd(archmage::ScalarToken, &simd_pal, lab, alpha);
                let got_simd = archmage::attuned!(
                    query_tier(&simd_pal, lab, alpha),
                    [_v3, _neon, _wasm128, _scalar]
                );
                assert_eq!(
                    got_scalar, expected,
                    "scalar slab mismatch (has_trans={has_trans}, q={q}, alpha={alpha})"
                );
                assert_eq!(
                    got_simd, expected,
                    "SIMD slab mismatch (has_trans={has_trans}, q={q}, alpha={alpha})"
                );
            }
        }

        // Case 2: uniform alpha palette (hits 2-way unrolled fast path)
        let entries: Vec<OKLabA> = (0..35usize)
            .map(|i| {
                let v = (i * 7) as u8;
                oklab::srgb_to_oklab(v, 255 - v, v / 2).with_alpha(1.0)
            })
            .collect();
        let palette = Palette::from_centroids_alpha(entries, false, PaletteSortStrategy::Luminance);
        let simd_pal = PaletteSimdAlpha::from_palette(&palette);
        for q in 0..64usize {
            let lab = oklab::srgb_to_oklab((q * 4) as u8, (255 - q * 4) as u8, (q * 2) as u8);
            let alpha = (q as f32) / 63.0;
            let expected = palette.nearest_with_alpha(lab, alpha);
            let got = archmage::attuned!(
                query_tier(&simd_pal, lab, alpha),
                [_v3, _neon, _wasm128, _scalar]
            );
            assert_eq!(got, expected, "uniform alpha mismatch at q={q}");
        }
    }

    #[test]
    fn k_nearest_alpha_simd_matches_bruteforce() {
        let mut entries = Vec::new();
        for i in 0..96usize {
            let r = ((i * 37) % 256) as u8;
            let g = ((i * 73) % 256) as u8;
            let b = ((i * 109) % 256) as u8;
            let a = if i % 3 == 0 {
                255
            } else {
                ((i * 19) % 240 + 8) as u8
            };
            entries.push(oklab::srgb_to_oklab(r, g, b).with_alpha(a as f32 / 255.0));
        }
        let palette = Palette::from_centroids_alpha(entries, true, PaletteSortStrategy::Luminance);
        let simd_pal = PaletteSimdAlpha::from_palette(&palette);
        let entries_lab = palette.entries_oklab();
        let entries_rgba = palette.entries_rgba();

        #[archmage::attune(_*_t)]
        fn topk_tier(
            token: Token,
            pal: &PaletteSimdAlpha,
            lab: OKLab,
            alpha: f32,
            req_opaque: bool,
            max_d: f32,
        ) -> (usize, [u8; 6], [f32; 6]) {
            let mut idx = [0u8; 6];
            let mut dist = [f32::INFINITY; 6];
            let n = k_nearest_alpha_simd(
                token, pal, lab, alpha, req_opaque, max_d, &mut idx, &mut dist,
            );
            (n, idx, dist)
        }

        for q in 0..48usize {
            let lab = oklab::srgb_to_oklab(
                ((q * 41) % 256) as u8,
                ((q * 83) % 256) as u8,
                ((q * 131) % 256) as u8,
            );
            for (pa_u8, req_opaque) in [(255u8, true), (((q * 17) % 240 + 8) as u8, false)] {
                let pa = pa_u8 as f32 / 255.0;
                let max_d = if q % 2 == 0 { 0.08 } else { f32::INFINITY };
                let (n, got_idx, got_dist) = archmage::attuned!(
                    topk_tier(&simd_pal, lab, pa, req_opaque, max_d),
                    [_v3, _neon, _wasm128, _scalar]
                );

                let mut expected: Vec<(f32, u8)> = entries_lab
                    .iter()
                    .enumerate()
                    .skip(1)
                    .filter_map(|(i, &el)| {
                        let ea_u8 = entries_rgba[i][3];
                        if ea_u8 == 0 || (req_opaque && ea_u8 < 255) {
                            return None;
                        }
                        let ea = ea_u8 as f32 / 255.0;
                        let d = lab.with_alpha(pa).distance_sq(el.with_alpha(ea));
                        (d <= max_d).then_some((d, i as u8))
                    })
                    .collect();
                expected.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                expected.truncate(6);

                assert_eq!(n, expected.len(), "count mismatch q={q} pa={pa_u8}");
                for j in 0..n {
                    assert_eq!(got_idx[j], expected[j].1, "idx mismatch q={q} j={j}");
                    assert!(
                        (got_dist[j] - expected[j].0).abs() <= 1e-6,
                        "dist mismatch q={q} j={j}: {} vs {}",
                        got_dist[j],
                        expected[j].0
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tier_equality_tests {
    #[cfg(target_arch = "aarch64")]
    use super::*;

    /// The aarch64 gate hands palettes below `NEON_MIN_PALETTE_ENTRIES` to the
    /// SAME generic kernel with a scalar token. That is only safe if the two
    /// backends return the identical index — a different pick is a different
    /// quantized pixel, not a rounding difference.
    ///
    /// Both paths are `f32x8`, so the lane structure and the order of the
    /// distance computation are identical and only the backend differs; this
    /// asserts that rather than assuming it, across the sizes that straddle the
    /// gate and colours that produce near-ties (where an argmin would diverge
    /// first if it were going to).
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_and_scalar_backends_pick_the_same_palette_index() {
        use archmage::SimdToken;
        let Some(neon) = archmage::NeonToken::summon() else {
            panic!("aarch64 build without a NEON token");
        };

        let mut st = 0x243F_6A88_85A3_08D3u64;
        let mut next = move || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            (st >> 40) as f32 / 16_777_216.0
        };

        for &n in &[
            1usize, 2, 7, 8, 9, 16, 31, 32, 64, 96, 104, 111, 112, 128, 200, 256,
        ] {
            let entries: Vec<OKLab> = (0..n)
                .map(|_| OKLab {
                    l: next(),
                    a: next() * 2.0 - 1.0,
                    b: next() * 2.0 - 1.0,
                })
                .collect();
            let pal = PaletteSimd::from_oklab_slice(&entries, 0);

            for _ in 0..64 {
                // Random probes, plus exact palette entries and midpoints —
                // the near-tie cases where two entries are equidistant.
                let probes = [
                    OKLab {
                        l: next(),
                        a: next() * 2.0 - 1.0,
                        b: next() * 2.0 - 1.0,
                    },
                    entries[(next() * n as f32) as usize % n],
                    {
                        let x = entries[0];
                        let y = entries[n - 1];
                        OKLab {
                            l: (x.l + y.l) * 0.5,
                            a: (x.a + y.a) * 0.5,
                            b: (x.b + y.b) * 0.5,
                        }
                    },
                ];
                for c in probes {
                    let via_neon = palette_nearest_generic::<_, false>(neon, &pal, c);
                    let via_scalar =
                        palette_nearest_generic::<_, false>(archmage::ScalarToken, &pal, c);
                    assert_eq!(
                        via_neon, via_scalar,
                        "backend disagreement at n={n} for {c:?}"
                    );
                }
            }
        }
    }
}
