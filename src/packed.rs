//! The kernels read packed, byte-aligned channels. With interoperability
//! enabled the external types already have this representation.
#[cfg(feature = "rgb-interop")]
pub(crate) use rgb::{RGB8 as Rgb8, RGBA8 as Rgba8};

#[cfg(not(feature = "rgb-interop"))]
mod channels {
    #[repr(C)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
    pub(crate) struct Rgb8 {
        pub r: u8,
        pub g: u8,
        pub b: u8,
    }

    impl Rgb8 {
        pub(crate) const fn new(r: u8, g: u8, b: u8) -> Self {
            Self { r, g, b }
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
    pub(crate) struct Rgba8 {
        pub r: u8,
        pub g: u8,
        pub b: u8,
        pub a: u8,
    }

    #[cfg(test)]
    impl Rgba8 {
        pub(crate) const fn new(r: u8, g: u8, b: u8, a: u8) -> Self {
            Self { r, g, b, a }
        }
    }
}

#[cfg(not(feature = "rgb-interop"))]
pub(crate) use channels::{Rgb8, Rgba8};
