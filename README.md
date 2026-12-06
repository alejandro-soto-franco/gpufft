# gpufft

GPU FFT for Rust on Vulkan through VkFFT and on CUDA through cuFFT.

[![crates.io](https://img.shields.io/crates/v/gpufft.svg)](https://crates.io/crates/gpufft)
[![docs.rs](https://img.shields.io/docsrs/gpufft)](https://docs.rs/gpufft)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE-APACHE)

## Scope

The Rust ecosystem has CPU FFT libraries (`rustfft`, `ndrustfft`) and GPU compute frameworks (`wgpu`, `cubecl`, `cudarc`), and no cross-vendor GPU FFT. gpufft offers one trait surface that runs on NVIDIA, AMD and Intel GPUs.

- The Vulkan backend wraps [VkFFT](https://github.com/DTolm/VkFFT) through a thin FFI shim (`gpufft-vulkan-sys`) on `ash` and needs no `wgpu`.
- The CUDA backend wraps [cuFFT](https://docs.nvidia.com/cuda/cufft/) through bindgen on the system CUDA Toolkit (`gpufft-cuda-sys`).
- Cargo features select the backends. Buffers and plans are typed by backend and scalar. A Vulkan buffer with a CUDA plan, or an `f32` plan with a `Complex64` buffer, fails to compile.
- Each transform kind has one plan method: `plan_c2c`, `plan_r2c` and `plan_c2r`. They cover `f32` (`Complex32`, `f32`) and `f64` (`Complex64`, `f64`) in 1D, 2D and 3D.

## Installation

```toml
[dependencies]
gpufft = { version = "0.1", features = ["vulkan"] }
# or
gpufft = { version = "0.1", features = ["cuda"] }
# or both
gpufft = { version = "0.1", features = ["vulkan", "cuda"] }
```

### System prerequisites

The Vulkan backend needs:

- Fedora: `sudo dnf install vulkan-headers vulkan-loader-devel glslang-devel spirv-tools-devel`
- Debian and Ubuntu: the [LunarG Vulkan SDK](https://vulkan.lunarg.com/).

The CUDA backend needs CUDA Toolkit 12.x or later on the build host, since bindgen reads `cufft.h` and `cuda_runtime.h`. The run host needs a matching NVIDIA driver. `CUDA_PATH` and `CUDA_HOME` override the default `/usr/local/cuda` lookup.

## Usage

Each device exposes three plan types:

| Method | Transform |
|---|---|
| `plan_c2c::<T>()` | complex-to-complex, in place |
| `plan_r2c::<F>()` | real-to-complex, forward only |
| `plan_c2r::<F>()` | complex-to-real, inverse only |

```rust
use gpufft::{
    vulkan::VulkanBackend, BufferOps, C2cPlanOps, Device, Direction, PlanDesc, Shape,
};
use num_complex::Complex32;

let device = VulkanBackend::new_device(Default::default())?;
let mut buffer = device.alloc::<Complex32>(1024)?;
buffer.write(&host_data)?;

let mut plan = device.plan_c2c::<Complex32>(&PlanDesc {
    shape: Shape::D1(1024),
    batch: 1,
    normalize: false,
})?;
plan.execute(&mut buffer, Direction::Forward)?;

let mut host_out = vec![Complex32::default(); 1024];
buffer.read(&mut host_out)?;
```

R2C and C2R use Hermitian-symmetric half-spectra on the last (contiguous) dimension, as cuFFT and VkFFT do. For `Shape::D3([nx, ny, nz])` the complex side has `nx * ny * (nz / 2 + 1)` elements.

Backend-generic code is written over `B: Backend`:

```rust
use gpufft::{Backend, C2cPlanOps, Direction};

fn forward_c2c<B: Backend>(
    plan: &mut B::C2cPlan<num_complex::Complex32>,
    buf: &mut B::Buffer<num_complex::Complex32>,
) -> Result<(), B::Error> {
    plan.execute(buf, Direction::Forward)
}
```

## Performance

The table times a 3D R2C and C2R pair in f32, 10 iterations after 3 warmup, on an NVIDIA RTX 5060 Laptop GPU with Vulkan 1.4, VkFFT 1.3.4, CUDA 13.0 and driver 580.

| Shape | cuFFT | VkFFT (gpufft) | ratio |
|---|---|---|---|
| 32³ | 25 µs | 86 µs | 3.4× |
| 64³ | 36 µs | 105 µs | 2.9× |
| 128³ | 117 µs | 386 µs | 3.3× |
| 256³ | 2.5 ms | 5.28 ms | 2.1× |

cuFFT is NVIDIA's tuned path. VkFFT runs on every vendor and is the only option on AMD and Intel GPUs. The Vulkan backend pads R2C and C2R data with a compute shader that handles the innermost-axis stride in one dispatch.

Reproduce with:

```
cargo bench --features vulkan,cuda --bench r2c_c2r
```

## Design

- C2C is zero-copy. The plan passes the caller's buffer through `VkFFTLaunchParams.buffer` at dispatch time.
- R2C and C2R use a compute-shader padder that pads the real innermost axis to VkFFT's `2 * (n/2 + 1)` stride.
- A zero-copy R2C and C2R path with `isInputFormatted = 1` and launch-time buffer overrides works for R2C. A dedicated multi-dimensional C2R plan hits an upstream VkFFT bug. [`investigations/vkfft_multidim_r2c/`](investigations/vkfft_multidim_r2c/) has a standalone C++ reproduction.
- `VkFFTConfiguration` keeps raw pointers to its handle fields for the application's lifetime. All handle storage therefore sits inside a boxed `Inner` struct with a stable heap address.

## Shared memory

On Linux with both the `vulkan` and `cuda` features, the `shared` feature enables zero-copy interop between the two backends through `VK_KHR_external_memory_fd` and CUDA's `cudaImportExternalMemory`. One physical allocation is addressable from both VkFFT and cuFFT plans. No host roundtrip or staging buffer is involved.

```toml
[dependencies]
gpufft = { version = "0.1", features = ["shared"] }
```

```rust
use gpufft::{
    cuda::CudaBackend,
    shared::SharedFftBuffer,
    vulkan::VulkanBackend,
    Backend, Direction, PlanDesc, Shape,
};

let vk_dev = VulkanBackend::new_device(Default::default())?;
let cu_dev = CudaBackend::new_device(Default::default())?;
let buf = SharedFftBuffer::new(&vk_dev, &cu_dev, 1024)?;

let mut vk_plan = vk_dev.plan_c2c::<num_complex::Complex32>(&PlanDesc {
    shape: Shape::D1(1024), batch: 1, normalize: false,
})?;
let mut cu_plan = cu_dev.plan_c2c::<num_complex::Complex32>(&PlanDesc {
    shape: Shape::D1(1024), batch: 1, normalize: false,
})?;

vk_plan.execute_shared(&buf, Direction::Forward)?;
cu_plan.execute_shared(&buf, Direction::Inverse)?;
```

Constraints:

- Linux only, since the interop uses file-descriptor external memory. Win32 and D3D handle types are unsupported.
- Both backends run on the same physical GPU. Version 0.1 checks no device UUID. A cross-GPU import fails in the driver or yields an unshared mapping.
- Only C2C has `execute_shared` in version 0.1.
- The CUDA path applies no normalisation and rejects `PlanDesc::normalize = true`. A forward and inverse pair through CUDA divides by N on the host, or runs the inverse on Vulkan.

## Verification

`verify/` has Lean proofs for the stride-copy dispatch arithmetic of the Vulkan R2C and C2R plans. [verify/README.md](verify/README.md) lists the theorems.

## Out of scope

- General GPU compute. Use `wgpu` or `cubecl`.
- Real-to-real transforms (DCT and DST), 4D and higher shapes, and auto-tuning for sizes that are not powers of two.

## Crates

| Crate | Purpose |
|---|---|
| `gpufft` | public API, trait surface, backend modules |
| `gpufft-vulkan-sys` | FFI bindings to vendored VkFFT |
| `gpufft-cuda-sys` | FFI bindings to cuFFT on the system CUDA Toolkit |

## Licence

Apache-2.0. See [LICENSE-APACHE](LICENSE-APACHE) and [NOTICE](NOTICE).
