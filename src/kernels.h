#pragma once

#include <cstddef>
#include <cstdint>

// Internal CUDA kernel launch interface shared by all CUDA translation units
// and runtime.cpp. Not part of the public C ABI (see include/porter.h).

// Single source of truth for fused leaf block-Thomas dispatch limits and
// dynamic shared-memory footprints (complex128 = 16 bytes per element).
inline constexpr int kMaxFusedLeafBlock = 16;
inline constexpr int kMaxFusedLeafRetained = 64;

inline constexpr std::size_t porter_leaf_forward_smem_bytes(int block, int c) {
  return static_cast<std::size_t>(6 * block * block + 4 * block * c + block) * 16;
}

inline constexpr std::size_t porter_leaf_backward_smem_bytes(int block, int c) {
  return static_cast<std::size_t>(5 * block * block + 2 * block * c) * 16;
}

extern "C" {

int porter_dense_initialize(void);
int porter_dense_inverse(const void *a, void *r, int *info, int batch, int order, void *stream);
int porter_join_inverse(const void *r, const void *d, const void *tw, const void *wu,
                        const void *w, void *out, int batch, int k, int l, void *stream);

int porter_expand_symbolic_runs(const void *runs, void *out, int64_t num_runs, int restore_bytes,
                                void *stream);

int porter_topology_assemble(const void *v, const void *d, const void *lookup, const void *elim,
                             const void *ret, const void *r0, const void *r1,
                             const void **children, const int *widths, int num_children, void *out,
                             int batch, int e, int c, int num_unknowns, int tangent, void *stream);
int porter_topology_reverse(const void *ee, const void *ec, const void *ce, const void *cc,
                            const void *pos, void *out, int e, int c, int child_batch,
                            int child_c, void *stream);

int porter_leaf_scale(const void *y, const void *d, const void *elim, void *out, int batch, int e,
                      int c, int num_unknowns, void *stream);
int porter_inner_diag(const void *ee, const void *elim, void *out, int e, int count,
                      int num_unknowns, void *stream);
int porter_leaf_diag(const void *y, const void *bx, const void *elim, void *out, int e, int c,
                     int count, int num_unknowns, void *stream);
int porter_inner_csr_grad(const void *ee, const void *ec, const void *bx, const void *lookup,
                          const void *elim, const void *ret, void *out, int batch, int e, int c,
                          int num_unknowns, void *stream);
int porter_leaf_csr_grad(const void *y, const void *bx, const void *B, const void *lookup,
                         const void *elim, const void *ret, void *out, int batch, int e, int c,
                         int num_unknowns, void *stream);
int porter_risk_csr_grad(const void *lf, const void *rf, const void *lookup, const void *elim,
                         const void *ret, void *out, int ne, int nc, int rank, int num_unknowns,
                         void *stream);

int porter_leaf_initialize(int *max_smem_bytes);
int porter_leaf_fused(const void *a, const void *ec, const void *ce, void *x, void *y, void *tape,
                      int *info, int batch, int e, int c, int block, void *stream);

}
