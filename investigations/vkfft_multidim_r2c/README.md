# VkFFT multi-dimensional C2R with isInputFormatted

A standalone C++ reproduction. A dedicated C2R (complex-to-real inverse) plan configured with `performR2C = 1`, `isInputFormatted = 1`, `isOutputFormatted = 1` and launch-time buffer overrides gives wrong output on multi-dimensional shapes.

## Summary

| Mode | Configuration | 1D | 2D | 3D |
|---|---|---|---|---|
| A | `isInputFormatted = 0`, padded in-place R2C (baseline) | ✓ | ✓ | ✓ |
| B | R2C, `isInputFormatted = 1`, user buffers at init | ✓ | ✓ | ✓ |
| C | R2C, `isInputFormatted = 1`, scratch at init, user buffers through `VkFFTLaunchParams` | ✓ | ✓ | ✓ |
| D | round trip R2C then C2R, two plans, launch-parameter overrides | ✓ | ✗ | ✗ |

Modes A, B and C give bit-identical R2C spectra (L∞ = 0.0). Mode D computes `c2r(r2c(x))`, which equals `x * N` in the unnormalised convention. Modes A to C validate the R2C half, so the error lies in the C2R path.

## Measurements

NVIDIA RTX 5060 Laptop GPU, Vulkan 1.4, VkFFT 1.3.4:

```
-- Shape 1024x1x1 (Nx innermost) --
  round-trip R2C+C2R (D): L-inf(back/N - input) = 8.344650e-07  [OK]
-- Shape 64x64x1 (Nx innermost) --
  round-trip R2C+C2R (D): L-inf(back/N - input) = 2.315226e+00  [DIFFER]
-- Shape 32x32x32 (Nx innermost) --
  round-trip R2C+C2R (D): L-inf(back/N - input) = 1.963728e+00  [DIFFER]
-- Shape 16x32x64 (Nx innermost) --
  round-trip R2C+C2R (D): L-inf(back/N - input) = 3.024768e+00  [DIFFER]
```

## C2R configuration under test (mode D)

A dedicated C2R plan:

```cpp
VkFFTConfiguration cfg{};
cfg.FFTdim = 3;
cfg.size[0] = Nx; cfg.size[1] = Ny; cfg.size[2] = Nz;
cfg.performR2C          = 1;
cfg.isInputFormatted    = 1;
cfg.isOutputFormatted   = 1;
cfg.outputBufferStride[0] = Nx;
cfg.outputBufferStride[1] = Nx * Ny;
cfg.outputBufferStride[2] = Nx * Ny * Nz;
cfg.inputBuffer      = &scratch_in.buf;  // scratch, overridden per-launch
cfg.inputBufferSize  = &complex_bytes; cfg.inputBufferNum = 1;
cfg.buffer           = &scratch_mid.buf; // scratch, overridden per-launch
cfg.bufferSize       = &complex_bytes; cfg.bufferNum = 1;
cfg.outputBuffer     = &scratch_out.buf; // scratch, overridden per-launch
cfg.outputBufferSize = &real_bytes; cfg.outputBufferNum = 1;
initializeVkFFT(&app, cfg);

// Per-launch:
VkFFTLaunchParams lp{};
lp.commandBuffer = &cb;
lp.inputBuffer   = &user_complex.buf;
lp.buffer        = &intermediate.buf;
lp.outputBuffer  = &user_real.buf;
VkFFTAppend(&app, /*inverse=*/1, &lp);
```

The same launch-override pattern works for R2C in mode C, so `VkFFTLaunchParams` overrides work in general. The failure belongs to the C2R inverse direction of a standalone VkFFT application. `sample_15_precision_VkFFT_single_r2c.cpp` instead uses one application with `inverseReturnToInputBuffer = 1` for both directions.

## Hypotheses

These are unconfirmed.

1. Multi-dimensional C2R with `isInputFormatted` and `isOutputFormatted` may need `inverseReturnToInputBuffer = 1` when the plan starts with scratch buffers that launch parameters override.
2. VkFFT may assume that the forward and inverse halves of an R2C and C2R round trip share one application. The three-buffer out-of-place C2R path may need an R2C sibling in the same application.
3. The axis-upload scheduling for multi-dimensional C2R may read the wrong stride when a launch-time override meets a dedicated C2R initialisation.

## Build and run

```
make         # produces ./repro
./repro
```

The build needs the system packages of `gpufft-vulkan-sys`:

- Fedora: `vulkan-headers vulkan-loader-devel glslang-devel spirv-tools-devel`
- Debian and Ubuntu: the LunarG Vulkan SDK.

The Makefile expects the vendored VkFFT under `../../gpufft-vulkan-sys/vendor/VkFFT`. Override with `make VKFFT_ROOT=...`.

## Consequence for gpufft

The R2C-only zero-copy pattern (mode C) works and could enter the Rust backend. The C2R half of the round trip fails in C++ as well, so a zero-copy C2R in this configuration waits for a diagnosis upstream. The `gpufft` Vulkan backend keeps its compute-shader padder for R2C (input padding) and C2R (output strip), with the correctness and performance of commit `b0727de`.

The reproduction can be filed as a VkFFT issue (DTolm/VkFFT) with `repro.cpp` inlined.
