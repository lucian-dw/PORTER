#include "kernels.h"

#include <cmath>
#include <cuComplex.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Fused small-panel Gauss-Jordan inversion (n <= 32) and four-quadrant
// recursive inverse assembly (complex128).
// Partial row pivoting uses L1 magnitude |Re(z)| + |Im(z)| (preserved for
// exact reference parity with the paper).

namespace {

using Z = cuDoubleComplex;
constexpr int kMaxDenseInverseSize = 32; // Matches Runtime::kSplitCut; 32.5 KiB SMEM

__global__ void inverse_kernel(const Z *a, Z *out, int *info, int n) {
  const int64_t b = blockIdx.x;
  const int t = threadIdx.x;
  const int nn = n * n;
  extern __shared__ Z sh[];
  Z *d = sh, *r = d + nn, *coeff = r + nn;
  __shared__ int pivot, bad;
  __shared__ Z pv;
  for (int j = t; j < nn; j += blockDim.x) {
    d[j] = a[b * nn + j];
    r[j] = make_cuDoubleComplex(j / n == j % n ? 1.0 : 0.0, 0.0);
  }
  if (t == 0)
    info[b] = 0;
  __syncthreads();
  for (int k = 0; k < n; ++k) {
    if (t == 0) {
      double best = -1.0;
      pivot = k;
      for (int i = k; i < n; ++i) {
        const Z z = d[i * n + k];
        const double s = fabs(z.x) + fabs(z.y);
        if (s > best) {
          best = s;
          pivot = i;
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
      for (int col = t; col < n; col += blockDim.x) {
        Z v = d[k * n + col];
        d[k * n + col] = d[pivot * n + col];
        d[pivot * n + col] = v;
        v = r[k * n + col];
        r[k * n + col] = r[pivot * n + col];
        r[pivot * n + col] = v;
      }
    }
    __syncthreads();
    if (t == 0)
      pv = d[k * n + k];
    __syncthreads();
    for (int col = t; col < n; col += blockDim.x) {
      d[k * n + col] = cuCdiv(d[k * n + col], pv);
      r[k * n + col] = cuCdiv(r[k * n + col], pv);
    }
    __syncthreads();
    for (int row = t; row < n; row += blockDim.x)
      coeff[row] = d[row * n + k];
    __syncthreads();
    for (int j = t; j < nn; j += blockDim.x) {
      const int row = j / n, col = j % n;
      if (row != k) {
        d[j] = cuCsub(d[j], cuCmul(coeff[row], d[k * n + col]));
        r[j] = cuCsub(r[j], cuCmul(coeff[row], r[k * n + col]));
      }
    }
    __syncthreads();
  }
  for (int j = t; j < nn; j += blockDim.x)
    out[b * nn + j] = r[j];
}

// Single-pass assembly of the four 2x2 block-inversion quadrants:
//   [ r + d   | -tw ]
//   [ -wu     |  w  ]
__global__ void join_inverse(const Z *r, const Z *d, const Z *tw, const Z *wu, const Z *w, Z *out,
                             int k, int l, int64_t total) {
  const int64_t n = int64_t(k) + l;
  const int64_t nn = n * n;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += int64_t(blockDim.x) * gridDim.x) {
    const int64_t col = i % n;
    const int64_t row = (i / n) % n;
    const int64_t b = i / nn;
    Z z;
    if (row < k && col < k) {
      const int64_t idx = (b * k + row) * k + col;
      z = cuCadd(r[idx], d[idx]);
    } else if (row < k) {
      z = tw[(b * k + row) * l + (col - k)];
      z.x = -z.x;
      z.y = -z.y;
    } else if (col < k) {
      z = wu[(b * l + (row - k)) * k + col];
      z.x = -z.x;
      z.y = -z.y;
    } else {
      z = w[(b * l + (row - k)) * l + (col - k)];
    }
    out[i] = z;
  }
}

} // namespace

extern "C" int porter_dense_initialize(void) {
  int device = 0, available = 0;
  auto rc = cudaGetDevice(&device);
  if (rc != cudaSuccess)
    return int(rc);
  rc = cudaDeviceGetAttribute(&available, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
  if (rc != cudaSuccess)
    return int(rc);
  cudaFuncAttributes attr{};
  rc = cudaFuncGetAttributes(&attr, inverse_kernel);
  if (rc != cudaSuccess)
    return int(rc);
  const int max_dynamic =
      available > int(attr.sharedSizeBytes) ? (available - int(attr.sharedSizeBytes)) : 0;
  const int required =
      int((2 * kMaxDenseInverseSize * kMaxDenseInverseSize + kMaxDenseInverseSize) * sizeof(Z));
  const int limit = max_dynamic < required ? max_dynamic : required;
  return int(cudaFuncSetAttribute(inverse_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  limit));
}

extern "C" int porter_dense_inverse(const void *a, void *r, int *info, int b, int n, void *stream) {
  if (n <= 0 || n > kMaxDenseInverseSize)
    return int(cudaErrorInvalidValue);
  const size_t shared_bytes = size_t(2 * n * n + n) * sizeof(Z);
  inverse_kernel<<<b, 256, shared_bytes, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const Z *>(a), static_cast<Z *>(r), info, n);
  return int(cudaGetLastError());
}

extern "C" int porter_join_inverse(const void *r, const void *d, const void *tw, const void *wu,
                                   const void *w, void *out, int b, int k, int l, void *stream) {
  const int64_t n = int64_t(k) + l;
  const int64_t total = int64_t(b) * n * n;
  int blocks = int((total + 255) / 256);
  if (blocks > 65535)
    blocks = 65535;
  join_inverse<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const Z *>(r), static_cast<const Z *>(d), static_cast<const Z *>(tw),
      static_cast<const Z *>(wu), static_cast<const Z *>(w), static_cast<Z *>(out), k, l, total);
  return int(cudaGetLastError());
}
