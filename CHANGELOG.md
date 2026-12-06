# Changelog

This file follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.4] - 2026-10-25

### Fixed

- Vulkan R2C and C2R plans check the padding shader's dispatch against the device's `maxStorageBufferRange` and `maxComputeWorkGroupCount[0]` and return `VulkanError::InvalidPlan` when it exceeds either. An R2C of more than 4,194,240 reals on llvmpipe dispatched more workgroups than the device allows, and one of more than 128 MiB bound a range past its limit. The validation layer reports both as invalid usage.
- Buffers size host copies with `size_of::<T>()`. An external `Scalar` implementation that overrode `BYTES` could make `write` and `read` copy past the caller's slice.

### Added

- `verify/`: Lean proofs that every accepted padding dispatch reads and writes inside its bindings in 32-bit arithmetic, covers every word and writes no word twice. Charon and Aeneas translate the Rust to Lean.

## [0.1.3] - 2026-05-26

### Added

- `shared` feature (Linux, `vulkan` and `cuda`) for zero-copy Vulkan and CUDA interop. The `gpufft::shared` module exports `SharedMemory` (host-visible mirror) and `SharedFftBuffer` (device-local FFT memory) on `VK_KHR_external_memory_fd` and `cudaImportExternalMemory`.
- `VulkanC2cPlan::execute_shared` and `CudaC2cPlan::execute_shared` run their FFT on a `SharedFftBuffer`.
- `VulkanDevice::raw_handles` and `CudaDevice::raw_handles` return the handles that cross-backend interop needs.
- `gpufft-cuda-sys`: the bindgen allowlist includes `cudaImportExternalMemory`, `cudaExternalMemoryGetMappedBuffer`, `cudaDestroyExternalMemory` and their handle and descriptor types.

### Changed

- `VulkanDevice::new` enables `VK_KHR_external_memory` and `VK_KHR_external_memory_fd` under `cfg(all(feature = "cuda", target_os = "linux"))`. Other builds are unaffected.

### Fixed

- `VulkanC2cPlan::execute` and `VulkanC2cPlan::execute_shared` with `PlanDesc::normalize = true` normalised wrongly from the second call onward when reused across `Buffer<Complex32>` instances. VkFFT's `VkFFTCheckUpdateBufferSet` compares `launchParams.buffer` with `app->configuration.buffer` as raw pointer addresses and does not compare the `VkBuffer` values. A stack-local slot reused across calls skipped the descriptor rebuild, and the descriptor stayed bound to the previous buffer. The plan's boxed `Inner` now has two heap-stable `u64` slots and toggles between them when the caller's `VkBuffer` handle changes, so VkFFT sees a different pointer and rebuilds the descriptor. Repeats on the same buffer keep the same slot and cost one `u64` comparison. `VulkanR2cPlan` and `VulkanC2rPlan` were unaffected because they always submit against the plan's internal heap-stable `fft_buffer`.

## [0.1.2] - 2026-04-20

### Added

- A `README.md` in each published crate (`gpufft`, `gpufft-vulkan-sys`, `gpufft-cuda-sys`) for the crates.io description page. The `*-sys` READMEs state that `gpufft` is the crate to depend on.

This release changes crates.io metadata only.

## [0.1.1] - 2026-04-19

### Changed

- The README describes the shipped v0.1 state: the CUDA backend uses cuFFT through bindgen on `gpufft-cuda-sys` and the Vulkan backend uses `ash` with no `wgpu`. It documents the compute-shader padder in `shaders/stride_copy.comp`, the R2C and C2R convention, the benchmark table, the design notes and the VkFFT C2R investigation.

This release changes crates.io metadata only.

## [Unreleased]

### Added

- Workspace of three crates: `gpufft`, `gpufft-vulkan-sys` and `gpufft-cuda-sys`.
- Vulkan backend on VkFFT v1.3.4:
  - C2C in place at 1D, 2D and 3D, `Complex32` and `Complex64`.
  - R2C forward and C2R inverse at 1D, 2D and 3D, `f32` and `f64`. The Hermitian half-spectrum lies on the contiguous (last, in ndarray row-major) axis, as in cuFFT.
- CUDA backend on cuFFT, linked from the system:
  - C2C in place, R2C forward and C2R inverse at 1D, 2D and 3D.
  - `f32` (`CUFFT_{C2C,R2C,C2R}`) and `f64` (`CUFFT_{Z2Z,D2Z,Z2D}`).
- Trait surface (`Backend`, `Device`, `BufferOps`, `C2cPlanOps`, `R2cPlanOps`, `C2rPlanOps`) with `Real` and `Complex` supertraits that pair each scalar with its partner type.
- Integration tests: C2C round trip at 1D, 2D and 3D on both backends, CUDA R2C and C2R, and Vulkan R2C and C2R including a non-cubic shape.
- `r2c_c2r` benchmark of Vulkan against CUDA at vonkarman-typical sizes.
- A stride-copy compute shader (`shaders/stride_copy.comp`, compiled to SPIR-V by `glslangValidator` at build time) replaces the multi-region `vkCmdCopyBuffer` padding step of R2C and C2R with one dispatch. On NVIDIA it runs 3× faster at 32³, 6.9× at 64³, 7.5× at 128³ and 2.8× at 256³. Vulkan now takes 2–3× the time of cuFFT, down from 10–24×.

### Fixed

- A descriptor-set crash on `VkFFTAppend`: the VkFFT configuration pointed to stack-local `u64` handle copies that left scope before the first launch. The boxed plan owns the handle storage, so the addresses stay stable for the plan's lifetime.
