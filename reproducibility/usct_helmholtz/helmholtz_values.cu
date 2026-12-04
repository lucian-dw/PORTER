// Standalone 9-point dispersion-minimized Helmholtz value assembly kernel
// for reproducing the companion manuscript's USCT benchmark contract.
// Kept strictly outside the PDE-agnostic PORTER solver core.

#include <cuda_runtime.h>
#include <stdint.h>

#if defined(_WIN32)
#define PORTER_REPRO_API __declspec(dllexport)
#else
#define PORTER_REPRO_API
#endif

namespace {

__device__ double2 za(double2 a, double2 b) {
  return make_double2(a.x + b.x, a.y + b.y);
}
__device__ double2 zs(double2 a, double2 b) {
  return make_double2(a.x - b.x, a.y - b.y);
}
__device__ double2 zr(double2 a, double b) {
  return make_double2(a.x * b, a.y * b);
}
__device__ double2 zm(double2 a, double2 b) {
  return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
__device__ double2 mass_at(const double2 *C, const double2 *k, int n, int y, int x) {
  const int at = y * n + x;
  return zm(C[at], zm(k[at], k[at]));
}

__global__ void helmholtz_values(const double2 *A, const double2 *B, const double2 *C,
                                 const double2 *k, const double *d, const double *e,
                                 const int *row, const int *col, double2 *out, int64_t nnz, int n,
                                 double h, double g, double b) {
  const int64_t q = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (q >= nnz)
    return;
  const int m = n - 2;
  const int x = row[q] / m + 1;
  const int y = row[q] % m + 1;
  const int dx = col[q] / m - row[q] / m;
  const int dy = col[q] % m - row[q] % m;
  const double h2 = h * h, g2 = g * g, dd = *d, ee = *e, s = (1.0 - b) / 2.0;
  double2 v;
  if (dx == 0 && dy == 0) {
    auto ax = A[y * (n - 1) + x], al = A[y * (n - 1) + x - 1];
    auto by = B[y * n + x], bd = B[(y - 1) * n + x];
    auto z = za(za(za(ax, al), zr(by, 1.0 / g2)), zr(bd, 1.0 / g2));
    v = zs(zr(mass_at(C, k, n, y, x), 1.0 - dd - ee), zr(zr(z, b), 1.0 / h2));
  } else if (dy == 0) {
    auto av = A[y * (n - 1) + x + (dx < 0 ? -1 : 0)];
    const int xx = x + dx;
    auto z = za(zr(B[y * n + xx], 1.0 / g2), zr(B[(y - 1) * n + xx], 1.0 / g2));
    v = za(zr(zs(zr(av, b), zr(z, s)), 1.0 / h2), zr(mass_at(C, k, n, y, xx), dd / 4.0));
  } else if (dx == 0) {
    auto bv = B[(y + (dy < 0 ? -1 : 0)) * n + x];
    const int yy = y + dy;
    auto z = za(A[yy * (n - 1) + x], A[yy * (n - 1) + x - 1]);
    v = za(zr(zs(zr(zr(bv, b), 1.0 / g2), zr(z, s)), 1.0 / h2),
           zr(mass_at(C, k, n, yy, x), dd / 4.0));
  } else {
    auto av = A[(y + dy) * (n - 1) + x + (dx < 0 ? -1 : 0)];
    auto bv = B[(y + (dy < 0 ? -1 : 0)) * n + x + dx];
    v = za(zr(zr(za(av, zr(bv, 1.0 / g2)), s), 1.0 / h2),
           zr(mass_at(C, k, n, y + dy, x + dx), ee / 4.0));
  }
  // Preserves upstream complex64 rounding before h^2 scaling for USCT benchmark parity.
  out[q] = make_double2(double(float(v.x)) * h2, double(float(v.y)) * h2);
}

} // namespace

/*
 * Assemble canonical CSR values for the 9-point dispersion-minimized Helmholtz
 * operator on an (n - 2) x (n - 2) interior grid embedded in an n x n padded box.
 *
 * Device pointers (all residing on the active CUDA device):
 *   A:    complex128[n * (n - 1)] staggered x-edge PML coefficients
 *   B:    complex128[(n - 1) * n] staggered y-edge PML coefficients
 *   C, k: complex128[n * n] cell PML mass factor and complex wavenumber field
 *   d, e: device double* scalar pointers (1-element buffers; dereferenced on GPU)
 *   row, col: int32[nnz] canonical CSR coordinates in [0, (n - 2)^2)
 *   out:  complex128[nnz] output CSR values (scaled by h^2)
 *
 * Host scalars:
 *   nnz:    number of CSR nonzeros (no-op if <= 0)
 *   n:      padded outer-frame grid side (interior matrix order is (n - 2)^2)
 *   h,g,b:  grid spacing h, aspect ratio g, and 9-point stencil weight b
 *   stream: cudaStream_t cast to void*
 */
extern "C" PORTER_REPRO_API int porter_helmholtz_values(
    const void *A, const void *B, const void *C, const void *k, const void *d, const void *e,
    const void *row, const void *col, void *out, int64_t nnz, int n, double h, double g, double b,
    void *stream) {
  if (nnz <= 0)
    return 0;
  const int blocks = int((nnz + 255) / 256);
  helmholtz_values<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const double2 *>(A), static_cast<const double2 *>(B),
      static_cast<const double2 *>(C), static_cast<const double2 *>(k),
      static_cast<const double *>(d), static_cast<const double *>(e),
      static_cast<const int *>(row), static_cast<const int *>(col), static_cast<double2 *>(out),
      nnz, n, h, g, b);
  return int(cudaGetLastError());
}
