# Paper Reproducibility Artifacts

This directory holds domain-specific helpers used to reproduce the companion
manuscript's ultrasound computed tomography (USCT) benchmarks while keeping
the general PORTER solver library (`src/`, `include/`, `python/porter/`) 100%
PDE-agnostic.

## `usct_helmholtz/helmholtz_values.cu`

Standalone 9-point dispersion-minimized Helmholtz value assembly kernel
exporting `porter_helmholtz_values` (retaining the upstream `complex64`
rounding before $h^2$ scaling used in the USCT benchmark contract).

### Standalone Compilation

```bash
# Linux (set sm_80 / sm_90 to match your GPU)
nvcc -O3 -std=c++17 -Xcompiler -fPIC -shared \
  -gencode=arch=compute_80,code=[sm_80,compute_80] \
  reproducibility/usct_helmholtz/helmholtz_values.cu \
  -o build/libusct_helmholtz.so
```

### Calling Contract Summary

See the header comment in `usct_helmholtz/helmholtz_values.cu` for all 15
parameters:
- `A`, `B`, `C`, `k`, `row`, `col`, `out` are CUDA device pointers.
- `d` and `e` are **1-element CUDA device `double*` pointers** (dereferenced on GPU).
- `nnz`, `n` (outer padded grid side; interior unknowns are `(n - 2)^2`), `h`, `g`, `b` are host scalars; `stream` is `cudaStream_t` (`void*`).
