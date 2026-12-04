#include "kernels.h"

#include <cmath>
#include <cuda_runtime.h>
#include <stdint.h>

// Diagonal scaling, diagonal/full-CSR gradient contraction, and symbolic affine-run kernels.

namespace {

// Fuse diagonal gather and Y * diag(d) without materializing the padded diagonal vector.
// Padded eliminated slots (elim >= num_unknowns) receive zero multiplier.
__global__ void leaf_scale(const double2 *y, const double2 *d, const int64_t *elim, double2 *out,
                           int e, int c, int num_unknowns, int64_t count) {
  const int64_t q = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (q >= count)
    return;
  const int64_t ba = q / (int64_t(c) * e);
  const int64_t j = q % e;
  const int64_t id = elim[ba * e + j];
  const double2 a = y[q];
  const double2 v = id < num_unknowns ? d[id] : make_double2(0.0, 0.0);
  out[q] = make_double2(a.x * v.x - a.y * v.y, a.x * v.y + a.y * v.x);
}

__global__ void inner_diag(const double2 *ee, const int64_t *elim, double2 *out, int e,
                           int64_t count, int num_unknowns) {
  const int64_t q = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (q >= count)
    return;
  const int64_t id = elim[q];
  if (id < num_unknowns)
    out[id] = ee[q * e + (q % e)];
}

// Contract leaf cotangent (Y^H B X) onto the eliminated diagonal.
__global__ void leaf_diagonal(const double2 *y, const double2 *bx, const int64_t *elim,
                              double2 *out, int e, int c, int64_t count, int num_unknowns) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const int64_t id = elim[i];
  if (id >= num_unknowns)
    return;
  const int64_t b = i / e;
  const int64_t j = i % e;
  double re = 0.0, im = 0.0;
  for (int k = 0; k < c; ++k) {
    const int64_t idx = (b * c + k) * e + j;
    const double2 a = y[idx];
    const double2 z = bx[idx];
    re += a.x * z.x + a.y * z.y;
    im += a.x * z.y - a.y * z.x;
  }
  out[id] = make_double2(re, im);
}

// Unpack q in [0, b * (e*e + 2*e*c)) over the three quadrants touching at least
// one eliminated variable: quad 0 = EE, quad 1 = EC, quad 2 = CE.
__device__ inline void unpack_active_quads(int64_t q, int b, int e, int c, int &ba, int &i, int &j,
                                           int &quad) {
  const int64_t e64 = e, c64 = c;
  const int64_t ee = int64_t(b) * e64 * e64;
  const int64_t ec = int64_t(b) * e64 * c64;
  if (q < ee) {
    quad = 0;
    const int64_t stride = e64 * e64;
    ba = int(q / stride);
    const int64_t rem = q % stride;
    i = int(rem / e64);
    j = int(rem % e64);
  } else if (q < ee + ec) {
    quad = 1;
    q -= ee;
    const int64_t stride = e64 * c64;
    ba = int(q / stride);
    const int64_t rem = q % stride;
    i = int(rem / c64);
    j = e + int(rem % c64);
  } else {
    quad = 2;
    q -= ee + ec;
    const int64_t stride = c64 * e64;
    ba = int(q / stride);
    const int64_t rem = q % stride;
    i = e + int(rem / e64);
    j = int(rem % e64);
  }
}

__device__ inline int csr_slot_9pt(const int *lookup, int64_t gi, int64_t gj, int num_unknowns,
                                   int grid_n) {
  if (gi >= num_unknowns || gj >= num_unknowns)
    return -1;
  const int dr = int(gj / grid_n - gi / grid_n);
  const int dc = int(gj % grid_n - gi % grid_n);
  if (dr < -1 || dr > 1 || dc < -1 || dc > 1)
    return -1;
  return lookup[gi * 9 + (dr + 1) * 3 + dc + 1];
}

// Read out full 9-point CSR gradients from already-computed interior frontal adjoints:
//   M_ee = +ee, M_ec = -ec, M_ce = -bx.
// Every non-port CSR entry belongs to a unique node's (EE, EC, CE) quadrants, so
// writes to `out[at]` are conflict-free (no atomicAdd required).
__global__ void inner_csr_grad_kernel(const double2 *ee, const double2 *ec, const double2 *bx,
                                      const int *lookup, const int64_t *elim, const int64_t *ret,
                                      double2 *out, int batch, int e, int c, int num_unknowns,
                                      int grid_n, int64_t total) {
  const int64_t q = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (q >= total)
    return;
  int ba, i, j, quad;
  unpack_active_quads(q, batch, e, c, ba, i, j, quad);
  const int64_t gi = i < e ? elim[int64_t(ba) * e + i] : ret[int64_t(ba) * c + (i - e)];
  const int64_t gj = j < e ? elim[int64_t(ba) * e + j] : ret[int64_t(ba) * c + (j - e)];
  const int at = csr_slot_9pt(lookup, gi, gj, num_unknowns, grid_n);
  if (at < 0)
    return;
  double2 z;
  if (quad == 0) {
    z = ee[(int64_t(ba) * e + i) * e + j];
  } else if (quad == 1) {
    z = ec[(int64_t(ba) * e + i) * c + (j - e)];
    z.x = -z.x;
    z.y = -z.y;
  } else {
    z = bx[(int64_t(ba) * c + (i - e)) * e + j];
    z.x = -z.x;
    z.y = -z.y;
  }
  out[at] = z;
}

// Sparse-on-demand contraction of safe leaf adjoints (Y^H BX^H, -Y^H B, -BX^H)
// directly onto the 9-point CSR nonzeros without materializing dense leaf M_ee/M_ec.
__global__ void leaf_csr_grad_kernel(const double2 *y, const double2 *bx, const double2 *B,
                                     const int *lookup, const int64_t *elim, const int64_t *ret,
                                     double2 *out, int batch, int e, int c, int num_unknowns,
                                     int grid_n, int64_t total) {
  const int64_t q = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (q >= total)
    return;
  int ba, i, j, quad;
  unpack_active_quads(q, batch, e, c, ba, i, j, quad);
  const int64_t gi = i < e ? elim[int64_t(ba) * e + i] : ret[int64_t(ba) * c + (i - e)];
  const int64_t gj = j < e ? elim[int64_t(ba) * e + j] : ret[int64_t(ba) * c + (j - e)];
  const int at = csr_slot_9pt(lookup, gi, gj, num_unknowns, grid_n);
  if (at < 0)
    return;
  if (quad == 0) {
    double re = 0.0, im = 0.0;
    for (int k = 0; k < c; ++k) {
      const double2 a = y[(int64_t(ba) * c + k) * e + i];
      const double2 z = bx[(int64_t(ba) * c + k) * e + j];
      re += a.x * z.x + a.y * z.y;
      im += a.x * z.y - a.y * z.x;
    }
    out[at] = make_double2(re, im);
  } else if (quad == 1) {
    const int col = j - e;
    double re = 0.0, im = 0.0;
    for (int k = 0; k < c; ++k) {
      const double2 a = y[(int64_t(ba) * c + k) * e + i];
      const double2 z = B[(int64_t(ba) * c + k) * c + col];
      re += a.x * z.x + a.y * z.y;
      im += a.x * z.y - a.y * z.x;
    }
    out[at] = make_double2(-re, -im);
  } else {
    const double2 z = bx[(int64_t(ba) * c + (i - e)) * e + j];
    out[at] = make_double2(-z.x, -z.y);
  }
}

// Low-rank factored CSR readout M_v = -lf @ rf^H for a single risky node.
// Holds uniformly across EE, EC, and CE quadrants with no quadrant sign flip.
__global__ void risk_csr_grad_kernel(const double2 *lf, const double2 *rf, const int *lookup,
                                     const int64_t *elim, const int64_t *ret, double2 *out, int ne,
                                     int nc, int rank, int num_unknowns, int grid_n,
                                     int64_t total) {
  const int64_t q = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (q >= total)
    return;
  int ba, i, j, quad;
  unpack_active_quads(q, 1, ne, nc, ba, i, j, quad);
  const int64_t gi = i < ne ? elim[i] : ret[i - ne];
  const int64_t gj = j < ne ? elim[j] : ret[j - ne];
  const int at = csr_slot_9pt(lookup, gi, gj, num_unknowns, grid_n);
  if (at < 0)
    return;
  double re = 0.0, im = 0.0;
  for (int m = 0; m < rank; ++m) {
    const double2 a = lf[int64_t(i) * rank + m];
    const double2 b = rf[int64_t(j) * rank + m];
    re += a.x * b.x + a.y * b.y;
    im += a.y * b.x - a.x * b.y;
  }
  out[at] = make_double2(-re, -im);
}

// Expand lossless affine runs stored in Format-1 symbolic cache blobs.
template <class IntT>
__global__ void expand_runs(const long long *runs, IntT *out, long long count) {
  for (long long r = blockIdx.x; r < count; r += gridDim.x) {
    const long long at = runs[4 * r];
    const long long len = runs[4 * r + 1];
    const long long value = runs[4 * r + 2];
    const long long stride = runs[4 * r + 3];
    for (long long i = threadIdx.x; i < len; i += blockDim.x)
      out[at + i] = IntT(value + i * stride);
  }
}

} // namespace

extern "C" int porter_leaf_scale(const void *y, const void *d, const void *elim, void *out,
                                 int batch, int e, int c, int num_unknowns, void *stream) {
  const int64_t count = int64_t(batch) * int64_t(c) * int64_t(e);
  if (count > 0) {
    const int blocks = int((count + 255) / 256);
    leaf_scale<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const double2 *>(y), static_cast<const double2 *>(d),
        static_cast<const int64_t *>(elim), static_cast<double2 *>(out), e, c, num_unknowns,
        count);
  }
  return int(cudaGetLastError());
}

extern "C" int porter_inner_diag(const void *ee, const void *elim, void *out, int e, int count,
                                 int num_unknowns, void *stream) {
  if (count > 0) {
    const int blocks = int((int64_t(count) + 255) / 256);
    inner_diag<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const double2 *>(ee), static_cast<const int64_t *>(elim),
        static_cast<double2 *>(out), e, int64_t(count), num_unknowns);
  }
  return int(cudaGetLastError());
}

extern "C" int porter_leaf_diag(const void *y, const void *bx, const void *elim, void *out, int e,
                                int c, int count, int num_unknowns, void *stream) {
  if (count > 0) {
    const int blocks = int((int64_t(count) + 255) / 256);
    leaf_diagonal<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const double2 *>(y), static_cast<const double2 *>(bx),
        static_cast<const int64_t *>(elim), static_cast<double2 *>(out), e, c, int64_t(count),
        num_unknowns);
  }
  return int(cudaGetLastError());
}

extern "C" int porter_inner_csr_grad(const void *ee, const void *ec, const void *bx,
                                     const void *lookup, const void *elim, const void *ret,
                                     void *out, int batch, int e, int c, int num_unknowns,
                                     void *stream) {
  const int grid_n = int(std::llround(std::sqrt(double(num_unknowns))));
  if (int64_t(grid_n) * grid_n != num_unknowns)
    return int(cudaErrorInvalidValue);
  const int64_t total = int64_t(batch) * (int64_t(e) * e + 2 * int64_t(e) * c);
  if (total > 0) {
    const int blocks = int((total + 255) / 256);
    inner_csr_grad_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const double2 *>(ee), static_cast<const double2 *>(ec),
        static_cast<const double2 *>(bx), static_cast<const int *>(lookup),
        static_cast<const int64_t *>(elim), static_cast<const int64_t *>(ret),
        static_cast<double2 *>(out), batch, e, c, num_unknowns, grid_n, total);
  }
  return int(cudaGetLastError());
}

extern "C" int porter_leaf_csr_grad(const void *y, const void *bx, const void *B,
                                    const void *lookup, const void *elim, const void *ret,
                                    void *out, int batch, int e, int c, int num_unknowns,
                                    void *stream) {
  const int grid_n = int(std::llround(std::sqrt(double(num_unknowns))));
  if (int64_t(grid_n) * grid_n != num_unknowns)
    return int(cudaErrorInvalidValue);
  const int64_t total = int64_t(batch) * (int64_t(e) * e + 2 * int64_t(e) * c);
  if (total > 0) {
    const int blocks = int((total + 255) / 256);
    leaf_csr_grad_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const double2 *>(y), static_cast<const double2 *>(bx),
        static_cast<const double2 *>(B), static_cast<const int *>(lookup),
        static_cast<const int64_t *>(elim), static_cast<const int64_t *>(ret),
        static_cast<double2 *>(out), batch, e, c, num_unknowns, grid_n, total);
  }
  return int(cudaGetLastError());
}

extern "C" int porter_risk_csr_grad(const void *lf, const void *rf, const void *lookup,
                                    const void *elim, const void *ret, void *out, int ne, int nc,
                                    int rank, int num_unknowns, void *stream) {
  const int grid_n = int(std::llround(std::sqrt(double(num_unknowns))));
  if (int64_t(grid_n) * grid_n != num_unknowns)
    return int(cudaErrorInvalidValue);
  const int64_t total = int64_t(ne) * ne + 2 * int64_t(ne) * nc;
  if (total > 0 && rank > 0) {
    const int blocks = int((total + 255) / 256);
    risk_csr_grad_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const double2 *>(lf), static_cast<const double2 *>(rf),
        static_cast<const int *>(lookup), static_cast<const int64_t *>(elim),
        static_cast<const int64_t *>(ret), static_cast<double2 *>(out), ne, nc, rank, num_unknowns,
        grid_n, total);
  }
  return int(cudaGetLastError());
}

extern "C" int porter_expand_symbolic_runs(const void *runs, void *out, int64_t num_runs,
                                           int restore_bytes, void *stream) {
  if (num_runs == 0)
    return 0;
  const int blocks = num_runs > 65535 ? 65535 : int(num_runs);
  if (restore_bytes == 8) {
    expand_runs<<<blocks, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const long long *>(runs), static_cast<long long *>(out), num_runs);
  } else {
    expand_runs<<<blocks, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const long long *>(runs), static_cast<int *>(out), num_runs);
  }
  return int(cudaGetLastError());
}
