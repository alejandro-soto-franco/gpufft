# gpufft (Python)

GPU FFT for Python on two vendor libraries:

- cuFFT on NVIDIA (`backend="cuda"`)
- VkFFT on any Vulkan device (`backend="vulkan"`): AMD, Intel, Apple Silicon through MoltenVK, and NVIDIA

```bash
pip install gpufft
```

```python
import numpy as np
import gpufft

x = (np.random.randn(4096) + 1j * np.random.randn(4096)).astype(np.complex64)

# NVIDIA through cuFFT
X = gpufft.fft.fft_1d_c2c_pow2(x, log_n=12, backend="cuda")

# The same call on any Vulkan GPU through VkFFT
X = gpufft.fft.fft_1d_c2c_pow2(x, log_n=12, backend="vulkan")

# Sizes that are not powers of two
y = (np.random.randn(1000) + 1j * np.random.randn(1000)).astype(np.complex64)
Y = gpufft.fft.fft_1d_c2c(y, n=1000, backend="cuda")
```

`fft_1d_c2c_pow2` has the signature of [`ferrum-gpu`](https://pypi.org/project/ferrum-gpu/), so code written for one package runs on the other. `ferrum-gpu` is the pure-Rust kernel path and `gpufft` is the vendor-library path with near-parity performance on NVIDIA and support for other vendors.

## Persistent device handles

```python
dev = gpufft.cuda.Device(0)        # or gpufft.vulkan.Device(0)
X = gpufft.fft.fft_1d_c2c_pow2(x, log_n=12, device=dev)
```

## Runtime requirements

- NVIDIA path: an NVIDIA driver that provides `libcufft.so` (CUDA 13.x).
- Vulkan path: a Vulkan 1.x loader (`libvulkan.so.1`) and an installed ICD.

The package bundles neither library and loads both from the system at run time.

## Status

This release has 1D complex-to-complex transforms on both backends. 2D and 3D transforms, real transforms (R2C and C2R) and `f64` are planned.

Apache-2.0.
