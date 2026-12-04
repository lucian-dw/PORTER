#include "kernels.h"

#include <cmath>
#include <cuComplex.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Whole-leaf block-Thomas elimination (complex128).
// Independent leaves execute concurrently (one CTA per leaf). During the
// forward sweep, panel inverses and dual right-hand sides remain in dynamic
// shared memory; partial row pivoting uses squared magnitude |z|^2 within
// each panel (preserved for exact reference parity with the paper).

namespace {

using Z = cuDoubleComplex;
constexpr int kLeafSmemCapBytes = 114688; // 112 KiB dynamic shared-memory cap

__device__ inline Z add(Z a, Z b) {
  return cuCadd(a, b);
}
__device__ inline Z sub(Z a, Z b) {
  return cuCsub(a, b);
}
__device__ inline Z mul(Z a, Z b) {
  return cuCmul(a, b);
}
__device__ inline Z cj(Z a) {
  return cuConj(a);
}
__device__ inline Z zero() {
  return make_cuDoubleComplex(0.0, 0.0);
}
__device__ inline Z read_a(const Z *a, int e, int r, int c) {
  return r < e && c < e ? a[int64_t(r) * e + c] : make_cuDoubleComplex(r == c ? 1.0 : 0.0, 0.0);
}

__global__ void forward(const Z *aa, const Z *ec, const Z *ce, Z *xx, Z *yy, Z *tape, int *info,
                        int e, int c, int n, int nb) {
  const int64_t b = blockIdx.x;
  const int tid = threadIdx.x;
  const int nn = n * n;
  const int nc = n * c;
  const int64_t ee = int64_t(n) * nb;
  aa += b * int64_t(e) * e;
  ec += b * int64_t(e) * c;
  ce += b * int64_t(c) * e;
  xx += b * ee * c;
  yy += b * ee * c;
  tape += b * int64_t(nb) * nn;
  extern __shared__ Z sh[];
  Z *d = sh, *r = d + nn, *l = r + nn, *u = l + nn, *old = u + nn, *t = old + nn;
  Z *xp = t + nn, *yp = xp + nc, *rx = yp + nc, *ry = rx + nc, *coeff = ry + nc;
  __shared__ int pivot, bad;
  __shared__ Z pv;
  if (tid == 0)
    info[b] = 0;
  for (int j = tid; j < nc; j += blockDim.x)
    xp[j] = yp[j] = zero();
  for (int j = tid; j < nn; j += blockDim.x)
    old[j] = zero();
  __syncthreads();
  for (int step = 0; step < nb; ++step) {
    const int at = step * n;
    for (int j = tid; j < nn; j += blockDim.x) {
      const int row = j / n, col = j % n;
      d[j] = read_a(aa, e, at + row, at + col);
      l[j] = step ? read_a(aa, e, at + row, at - n + col) : zero();
      u[j] = step ? read_a(aa, e, at - n + row, at + col) : zero();
      r[j] = make_cuDoubleComplex(row == col ? 1.0 : 0.0, 0.0);
    }
    __syncthreads();
    if (step) {
      for (int j = tid; j < nn; j += blockDim.x) {
        const int row = j / n, col = j % n;
        Z s = zero();
        for (int k = 0; k < n; ++k)
          s = add(s, mul(l[row * n + k], old[k * n + col]));
        t[j] = s;
      }
      __syncthreads();
      for (int j = tid; j < nn; j += blockDim.x) {
        const int row = j / n, col = j % n;
        Z s = zero();
        for (int k = 0; k < n; ++k)
          s = add(s, mul(t[row * n + k], u[k * n + col]));
        d[j] = sub(d[j], s);
      }
    }
    for (int j = tid; j < nc; j += blockDim.x) {
      const int row = j / c, col = j % c;
      Z sx = (at + row < e) ? ec[int64_t(at + row) * c + col] : zero();
      Z sy = (at + row < e) ? cj(ce[int64_t(col) * e + at + row]) : zero();
      if (step) {
        for (int k = 0; k < n; ++k) {
          sx = sub(sx, mul(l[row * n + k], xp[k * c + col]));
          sy = sub(sy, mul(cj(u[k * n + row]), yp[k * c + col]));
        }
      }
      rx[j] = sx;
      ry[j] = sy;
    }
    __syncthreads();
    // Partial row pivoting within each narrow block-Thomas panel (|z|^2 norm).
    for (int k = 0; k < n; ++k) {
      if (tid == 0) {
        double best = -1.0;
        pivot = k;
        for (int j = k; j < n; ++j) {
          const Z z = d[j * n + k];
          const double v = z.x * z.x + z.y * z.y;
          if (v > best) {
            best = v;
            pivot = j;
          }
        }
        bad = !(best > 0.0) || !isfinite(best);
        if (bad)
          info[b] = k + 1;
      }
      __syncthreads();
      if (bad)
        return;
      if (pivot != k) {
        for (int col = tid; col < n; col += blockDim.x) {
          Z v = d[k * n + col];
          d[k * n + col] = d[pivot * n + col];
          d[pivot * n + col] = v;
          v = r[k * n + col];
          r[k * n + col] = r[pivot * n + col];
          r[pivot * n + col] = v;
        }
      }
      __syncthreads();
      if (tid == 0)
        pv = d[k * n + k];
      __syncthreads();
      for (int col = tid; col < n; col += blockDim.x) {
        d[k * n + col] = cuCdiv(d[k * n + col], pv);
        r[k * n + col] = cuCdiv(r[k * n + col], pv);
      }
      __syncthreads();
      for (int row = tid; row < n; row += blockDim.x)
        coeff[row] = d[row * n + k];
      __syncthreads();
      for (int j = tid; j < nn; j += blockDim.x) {
        const int row = j / n, col = j % n;
        if (row != k) {
          d[j] = sub(d[j], mul(coeff[row], d[k * n + col]));
          r[j] = sub(r[j], mul(coeff[row], r[k * n + col]));
        }
      }
      __syncthreads();
    }
    for (int j = tid; j < nn; j += blockDim.x) {
      old[j] = r[j];
      tape[int64_t(step) * nn + j] = r[j];
    }
    for (int j = tid; j < nc; j += blockDim.x) {
      const int row = j / c, col = j % c;
      Z sx = zero(), sy = zero();
      for (int k = 0; k < n; ++k) {
        sx = add(sx, mul(r[row * n + k], rx[k * c + col]));
        sy = add(sy, mul(cj(r[k * n + row]), ry[k * c + col]));
      }
      xp[j] = xx[int64_t(step) * nc + j] = sx;
      yp[j] = yy[int64_t(step) * nc + j] = sy;
    }
    __syncthreads();
  }
}

__global__ void backward(const Z *aa, Z *xx, Z *yy, const Z *tape, int e, int c, int n, int nb) {
  const int64_t b = blockIdx.x;
  const int tid = threadIdx.x;
  const int nn = n * n;
  const int nc = n * c;
  const int64_t ee = int64_t(n) * nb;
  aa += b * int64_t(e) * e;
  xx += b * ee * c;
  yy += b * ee * c;
  tape += b * int64_t(nb) * nn;
  extern __shared__ Z sh[];
  Z *r = sh, *u = r + nn, *l = u + nn, *tx = l + nn, *ty = tx + nn, *xn = ty + nn, *yn = xn + nc;
  for (int step = nb - 2; step >= 0; --step) {
    const int at = step * n;
    for (int j = tid; j < nn; j += blockDim.x) {
      const int row = j / n, col = j % n;
      r[j] = tape[int64_t(step) * nn + j];
      u[j] = read_a(aa, e, at + row, at + n + col);
      l[j] = read_a(aa, e, at + n + row, at + col);
    }
    for (int j = tid; j < nc; j += blockDim.x) {
      xn[j] = xx[int64_t(step + 1) * nc + j];
      yn[j] = yy[int64_t(step + 1) * nc + j];
    }
    __syncthreads();
    for (int j = tid; j < nn; j += blockDim.x) {
      const int row = j / n, col = j % n;
      Z sx = zero(), sy = zero();
      for (int k = 0; k < n; ++k) {
        sx = add(sx, mul(r[row * n + k], u[k * n + col]));
        sy = add(sy, mul(l[row * n + k], r[k * n + col]));
      }
      tx[j] = sx;
      ty[j] = sy;
    }
    __syncthreads();
    for (int j = tid; j < nc; j += blockDim.x) {
      const int row = j / c, col = j % c;
      Z sx = zero(), sy = zero();
      for (int k = 0; k < n; ++k) {
        sx = add(sx, mul(tx[row * n + k], xn[k * c + col]));
        sy = add(sy, mul(cj(ty[k * n + row]), yn[k * c + col]));
      }
      xx[int64_t(step) * nc + j] = sub(xx[int64_t(step) * nc + j], sx);
      yy[int64_t(step) * nc + j] = sub(yy[int64_t(step) * nc + j], sy);
    }
    __syncthreads();
  }
}

} // namespace

// Configure dynamic shared memory on the active CUDA device and report the
// effective per-block limit so Runtime can safely fall back on smaller-SMEM GPUs.
extern "C" int porter_leaf_initialize(int *max_smem_bytes) {
  int device = 0, available = 0;
  auto rc = cudaGetDevice(&device);
  if (rc != cudaSuccess)
    return int(rc);
  rc = cudaDeviceGetAttribute(&available, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
  if (rc != cudaSuccess)
    return int(rc);
  cudaFuncAttributes fwd_attr{}, bwd_attr{};
  rc = cudaFuncGetAttributes(&fwd_attr, forward);
  if (rc != cudaSuccess)
    return int(rc);
  rc = cudaFuncGetAttributes(&bwd_attr, backward);
  if (rc != cudaSuccess)
    return int(rc);
  const int max_static =
      int(fwd_attr.sharedSizeBytes > bwd_attr.sharedSizeBytes ? fwd_attr.sharedSizeBytes
                                                              : bwd_attr.sharedSizeBytes);
  const int max_dynamic = available > max_static ? (available - max_static) : 0;
  const int limit = max_dynamic < kLeafSmemCapBytes ? max_dynamic : kLeafSmemCapBytes;
  rc = cudaFuncSetAttribute(forward, cudaFuncAttributeMaxDynamicSharedMemorySize, limit);
  if (rc != cudaSuccess)
    return int(rc);
  rc = cudaFuncSetAttribute(backward, cudaFuncAttributeMaxDynamicSharedMemorySize, limit);
  if (rc != cudaSuccess)
    return int(rc);
  if (max_smem_bytes)
    *max_smem_bytes = limit;
  return 0;
}

extern "C" int porter_leaf_fused(const void *a, const void *ec, const void *ce, void *x, void *y,
                                 void *tape, int *info, int batch, int e, int c, int block,
                                 void *stream) {
  const int nb = (e + block - 1) / block;
  const size_t sf = porter_leaf_forward_smem_bytes(block, c);
  const size_t sb = porter_leaf_backward_smem_bytes(block, c);
  forward<<<batch, 256, sf, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const Z *>(a), static_cast<const Z *>(ec), static_cast<const Z *>(ce),
      static_cast<Z *>(x), static_cast<Z *>(y), static_cast<Z *>(tape), info, e, c, block, nb);
  auto rc = cudaGetLastError();
  if (rc != cudaSuccess)
    return int(rc);
  backward<<<batch, 256, sb, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const Z *>(a), static_cast<Z *>(x), static_cast<Z *>(y),
      static_cast<const Z *>(tape), e, c, block, nb);
  return int(cudaGetLastError());
}
