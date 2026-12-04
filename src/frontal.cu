#include "kernels.h"

#include <cmath>
#include <cuda_runtime.h>
#include <stdint.h>

// Frontal four-block assembly and reverse Schur scatter kernels (complex128).
//
// Each group's frontal matrix has packed four-quadrant layout:
//   [EE (b*e*e) | EC (b*e*c) | CE (b*c*e) | CC (b*c*c)]
// Child-to-parent row maps (row0, row1) pack a 32-bit child link index in the
// upper 32 bits and the flat child retained slot in the lower 32 bits:
//   packed = (uint64_t(link) << 32) | uint32_t(child_slot)
// matching python/porter/_metadata.py.

namespace {

constexpr int kMaxGroupLinks = 32;

struct TopologyChildren {
  const double2 *p[kMaxGroupLinks];
  int width[kMaxGroupLinks];
};

__device__ void unpack_front(int64_t q, int b, int e, int c, int &ba, int &i, int &j) {
  const int64_t e64 = e, c64 = c;
  const int64_t ee = int64_t(b) * e64 * e64;
  const int64_t ec = int64_t(b) * e64 * c64;
  if (q < ee) {
    const int64_t stride = e64 * e64;
    ba = int(q / stride);
    const int64_t rem = q % stride;
    i = int(rem / e64);
    j = int(rem % e64);
  } else if (q < ee + ec) {
    q -= ee;
    const int64_t stride = e64 * c64;
    ba = int(q / stride);
    const int64_t rem = q % stride;
    i = int(rem / c64);
    j = e + int(rem % c64);
  } else if (q < ee + 2 * ec) {
    q -= ee + ec;
    const int64_t stride = e64 * c64;
    ba = int(q / stride);
    const int64_t rem = q % stride;
    i = e + int(rem / e64);
    j = int(rem % e64);
  } else {
    q -= ee + 2 * ec;
    const int64_t stride = c64 * c64;
    ba = int(q / stride);
    const int64_t rem = q % stride;
    i = e + int(rem / c64);
    j = e + int(rem % c64);
  }
}

// Mode 0: factor assembly from CSR values `v` (with identity diagonal on padded elim rows).
// Mode 1: diagonal tangent assembly from `d[N]`.
// Mode 2: full 9-point CSR tangent assembly from `d[nnz]` (zero on padded rows).
template <int Mode>
__global__ void topology_assemble(const double2 *v, const double2 *d, const int *lookup,
                                  const int64_t *elim, const int64_t *ret, const int64_t *row0,
                                  const int64_t *row1, TopologyChildren child, double2 *out,
                                  int batch, int e, int c, int num_unknowns, int grid_n,
                                  int64_t total) {
  const int64_t q = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (q >= total)
    return;
  int ba, i, j;
  unpack_front(q, batch, e, c, ba, i, j);
  const int64_t f = int64_t(e) + c;
  const int64_t gi = i < e ? elim[int64_t(ba) * e + i] : ret[int64_t(ba) * c + (i - e)];
  double2 z = make_double2(0.0, 0.0);
  if constexpr (Mode == 1) {
    if (i == j && i < e && gi < num_unknowns)
      z = d[gi];
  } else if (i < e || j < e) {
    // Only entries touching at least one eliminated variable (EE, EC, CE) read
    // directly from the input CSR matrix. Retained-retained (CC) entries stay
    // zero here so separator/port couplings are never double-counted across
    // ancestor levels; the root port block A_PP is added once in factor/tangent.
    const int64_t gj = j < e ? elim[int64_t(ba) * e + j] : ret[int64_t(ba) * c + (j - e)];
    if (gi < num_unknowns && gj < num_unknowns) {
      const int dr = int(gj / grid_n - gi / grid_n);
      const int dc = int(gj % grid_n - gi % grid_n);
      if (dr >= -1 && dr <= 1 && dc >= -1 && dc <= 1) {
        const int at = lookup[gi * 9 + (dr + 1) * 3 + dc + 1];
        if (at >= 0)
          z = (Mode == 0) ? v[at] : d[at];
      }
    } else if constexpr (Mode == 0) {
      if (i == j && i < e) {
        // Padded eliminated rows carry identity diagonal so local inversions stay nonsingular.
        z.x = 1.0;
      }
    }
  }
  const int64_t *maps[2] = {row0, row1};
#pragma unroll
  for (int s = 0; s < 2; ++s) {
    const int64_t kr = maps[s][int64_t(ba) * f + i];
    const int64_t kc = maps[s][int64_t(ba) * f + j];
    if (kr >= 0 && kc >= 0) {
      // Invariance: each binary child slot `s` maps every entry of parent batch
      // `ba` into a single `(link, child_batch)`, so `rr = child_batch * width + local_row`
      // already encodes the child batch offset while `cc % width` gives the local column.
      const unsigned link = unsigned(uint64_t(kr) >> 32);
      const int width = child.width[link];
      const uint32_t rr = uint32_t(kr);
      const uint32_t cc = uint32_t(kc);
      const double2 x = child.p[link][int64_t(rr) * width + int64_t(cc % width)];
      z.x += x.x;
      z.y += x.y;
    }
  }
  out[q] = z;
}

__global__ void topology_reverse(const double2 *ee, const double2 *ec, const double2 *ce,
                                 const double2 *cc, const int64_t *pos, double2 *out, int e, int c,
                                 int qc, int64_t total) {
  const int64_t q = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (q >= total)
    return;
  const int64_t qc64 = qc;
  const int64_t qc2 = qc64 * qc64;
  const int64_t ba = q / qc2;
  const int64_t rem = q % qc2;
  const int64_t r = pos[ba * qc64 + rem / qc64];
  const int64_t s = pos[ba * qc64 + rem % qc64];
  if (r < 0 || s < 0)
    return;
  const int64_t f = int64_t(e) + c;
  const int64_t b = r / f;
  const int64_t i = r % f;
  const int64_t j = s % f;
  double2 z;
  if (i < e) {
    if (j < e) {
      z = ee[(b * e + i) * e + j];
    } else {
      z = ec[(b * e + i) * c + (j - e)];
      z.x = -z.x;
      z.y = -z.y;
    }
  } else if (j < e) {
    z = ce[(b * c + (i - e)) * e + j];
    z.x = -z.x;
    z.y = -z.y;
  } else {
    z = cc[(b * c + (i - e)) * c + (j - e)];
  }
  out[q] = z;
}

} // namespace

extern "C" int porter_topology_assemble(const void *v, const void *d, const void *lookup,
                                        const void *elim, const void *ret, const void *r0,
                                        const void *r1, const void **children, const int *widths,
                                        int num_children, void *out, int batch, int e, int c,
                                        int num_unknowns, int tangent, void *stream) {
  if (num_children < 0 || num_children > kMaxGroupLinks)
    return int(cudaErrorInvalidValue);
  TopologyChildren p{};
  for (int k = 0; k < num_children; ++k) {
    p.p[k] = static_cast<const double2 *>(children[k]);
    p.width[k] = widths[k];
  }
  const int grid_n = int(std::llround(std::sqrt(double(num_unknowns))));
  if (int64_t(grid_n) * grid_n != num_unknowns)
    return int(cudaErrorInvalidValue);
  const int64_t f = int64_t(e) + c;
  const int64_t total = int64_t(batch) * f * f;
  const int blocks = int((total + 255) / 256);
  if (tangent == 0) {
    topology_assemble<0><<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const double2 *>(v), static_cast<const double2 *>(d),
        static_cast<const int *>(lookup), static_cast<const int64_t *>(elim),
        static_cast<const int64_t *>(ret), static_cast<const int64_t *>(r0),
        static_cast<const int64_t *>(r1), p, static_cast<double2 *>(out), batch, e, c,
        num_unknowns, grid_n, total);
  } else if (tangent == 1) {
    topology_assemble<1><<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const double2 *>(v), static_cast<const double2 *>(d),
        static_cast<const int *>(lookup), static_cast<const int64_t *>(elim),
        static_cast<const int64_t *>(ret), static_cast<const int64_t *>(r0),
        static_cast<const int64_t *>(r1), p, static_cast<double2 *>(out), batch, e, c,
        num_unknowns, grid_n, total);
  } else if (tangent == 2) {
    topology_assemble<2><<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const double2 *>(v), static_cast<const double2 *>(d),
        static_cast<const int *>(lookup), static_cast<const int64_t *>(elim),
        static_cast<const int64_t *>(ret), static_cast<const int64_t *>(r0),
        static_cast<const int64_t *>(r1), p, static_cast<double2 *>(out), batch, e, c,
        num_unknowns, grid_n, total);
  } else {
    return int(cudaErrorInvalidValue);
  }
  return int(cudaGetLastError());
}

extern "C" int porter_topology_reverse(const void *ee, const void *ec, const void *ce,
                                       const void *cc, const void *pos, void *out, int e, int c,
                                       int child_batch, int child_c, void *stream) {
  const int64_t total = int64_t(child_batch) * int64_t(child_c) * int64_t(child_c);
  const int blocks = int((total + 255) / 256);
  topology_reverse<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const double2 *>(ee), static_cast<const double2 *>(ec),
      static_cast<const double2 *>(ce), static_cast<const double2 *>(cc),
      static_cast<const int64_t *>(pos), static_cast<double2 *>(out), e, c, child_c, total);
  return int(cudaGetLastError());
}
