# gpufft-vulkan-sys

Raw FFI bindings to [VkFFT](https://github.com/DTolm/VkFFT), vendored and built from source with the crate. [`gpufft`](https://crates.io/crates/gpufft) uses this crate internally and offers the typed API.

[![crates.io](https://img.shields.io/crates/v/gpufft-vulkan-sys.svg)](https://crates.io/crates/gpufft-vulkan-sys)
[![docs.rs](https://img.shields.io/docsrs/gpufft-vulkan-sys)](https://docs.rs/gpufft-vulkan-sys)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://github.com/alejandro-soto-franco/gpufft/blob/main/LICENSE-APACHE)

## Contents

- VkFFT v1.3.4 (header-only C++, MIT licence) under `vendor/VkFFT/`.
- A small C shim (`vkfft_shim.c`) that exposes a C ABI to Rust.
- `bindgen` bindings for the shim.
- A `cc` build step that compiles the shim and VkFFT.

Every symbol is `unsafe`. The crate does not vendor the Vulkan SDK, so Vulkan headers and the loader must exist at build time.

## Build prerequisites

- Vulkan headers and loader: `vulkan-headers` and `vulkan-loader-devel` (Fedora) or the [LunarG Vulkan SDK](https://vulkan.lunarg.com/) (Ubuntu, Debian and macOS).
- `glslang` and `SPIRV-Tools` development packages for VkFFT's SPIR-V emission.
- A C++17 compiler, invoked through `cc`.

`pkg-config` locates Vulkan. If it fails, set `VULKAN_SDK` to a directory with `include/vulkan/` and a loader library.

## Licence

`gpufft-vulkan-sys` is Apache-2.0. The vendored VkFFT sources are MIT-licensed. `vendor/VkFFT/LICENSE` in the packaged crate and the `NOTICE` file in the repository have the text.

Repository: <https://github.com/alejandro-soto-franco/gpufft>
