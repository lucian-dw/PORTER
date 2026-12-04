#pragma once

#include <stdint.h>

#define PORTER_ABI_VERSION 1

#if defined(_WIN32)
#if defined(PORTER_BUILD_DLL)
#define PORTER_API __declspec(dllexport)
#else
#define PORTER_API __declspec(dllimport)
#endif
#else
#define PORTER_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/*
 * PORTER C ABI (version 1).
 *
 * Mathematical contract:
 *   Given an N x N complex sparse matrix A (N = grid_n^2, local 2D 9-point
 *   stencil, canonical sorted CSR; need NOT be symmetric or Hermitian) and a
 *   sorted unique port subset P of size num_ports, PORTER computes:
 *     - Forward port response (Green's matrix):
 *         G = S_P(A)^{-1} = E_P^T A^{-1} E_P   in C^{num_ports x num_ports}
 *     - Diagonal forward-mode derivative (Born / Schur JVP) for dA = diag(d):
 *         porter_tangent(d) -> dS_P             in C^{num_ports x num_ports}
 *         (caller obtains dG = -G @ dS_P @ G)
 *     - Diagonal reverse-mode derivative (VJP) for Schur cotangent B = -L R^H:
 *         porter_reverse(L, R, rank) -> g       in C^{num_unknowns}
 *         satisfying Re(g^H d) = Re(tr(B^H dS_P(d))) under the real Frobenius
 *         inner product.
 *     - Full 9-point CSR forward-mode (porter_tangent_csr) and reverse-mode
 *         (porter_reverse_csr) derivatives for arbitrary perturbations in the
 *         canonical 9-point CSR sparsity pattern (supporting off-diagonal
 *         stiffness parameters such as variable-conductivity EIT and TE-Maxwell).
 *
 * Buffer, stream, device, and error conventions:
 *   - All complex128 buffers are contiguous row-major CUDA device buffers on
 *     the CUDA device that was active when porter_create() was called.
 *   - Execution uses the caller's current LibTorch CUDA stream (the default
 *     stream 0 for pure C/C++ clients that do not use LibTorch stream guards).
 *     Clients producing inputs or consuming outputs on custom non-blocking
 *     streams (cudaStreamNonBlocking) must synchronize explicitly.
 *   - All configuration index arrays are host int64_t buffers copied by value.
 *   - All functions returning int return 0 on success and non-zero on failure.
 *   - porter_error() returns a thread-local C string describing the last error
 *     on the calling thread; it is overwritten by subsequent calls on that
 *     thread.
 *   - A handle is not thread-safe for concurrent calls.
 *   - Caller input buffers must remain alive until the CUDA stream completes.
 */

PORTER_API const char *porter_error(void);
PORTER_API int porter_abi_version(void);

/*
 * Create a solver handle bound to the current CUDA device.
 *   num_unknowns: total matrix dimension N = grid_n^2 (grid_n >= 2, NOT grid_n).
 *   num_ports:    number of retained port unknowns P (1 <= P < N).
 *   num_groups:   number of symbolic elimination groups (> 0).
 *   num_nodes:    number of elimination-tree nodes (> 0).
 */
PORTER_API void *porter_create(int num_unknowns, int num_ports, int num_groups, int num_nodes);

/*
 * Set the numerical risk threshold before the first porter_factor() call.
 * Default is 1000.0. Nodes with max(|X|, |Y|) > threshold and their ancestors
 * switch to exact low-rank factored reverse propagation.
 */
PORTER_API int porter_threshold(void *handle, double value);

/*
 * Define symbolic elimination group `group_id` (0 <= group_id < num_groups).
 * Groups must be registered deepest-first (non-increasing `depth` with `group_id`).
 *   batch: number of batched elimination-tree nodes in this group (> 0).
 *   e, c:  padded eliminated and retained front sizes (> 0).
 *   depth: tree depth (>= 0; leaves have largest depth, root has depth 0).
 *   block: power-of-two block-Thomas panel width for leaf groups (> 0; 1 for interior).
 */
PORTER_API int porter_group(void *handle, int group_id, int batch, int e, int c, int depth,
                            int block);

/*
 * Upload a named host int64_t symbolic index array (copied by value).
 *
 * Required global keys (group_id == -1):
 *   "stencil"  length 9 * num_unknowns; entry at row * 9 + (dr + 1) * 3 + (dc + 1)
 *              gives the canonical CSR data slot for neighbor (dr, dc) in {-1,0,1}^2,
 *              or -1 if absent.
 *   "ports"    length num_ports; sorted unique port unknown indices in [0, N).
 *   "pp_src"   CSR data indices of port-to-port direct entries A_{PP}.
 *   "pp_dst"   flat P*P destination offsets matching pp_src (row * P + col).
 *   "numbers"  length num_nodes; elimination-tree node ids ordered by (group, batch)
 *              for host risk-score alignment (stays on host; no device copy).
 *
 * Required per-group keys (0 <= group_id < num_groups):
 *   "elim"     length batch * e; global unknown indices (padded with N).
 *   "ret"      length batch * c; global unknown indices (padded with N).
 *   "row0",
 *   "row1"     length batch * (e + c); packed child-slot maps for the up-to-two
 *              binary children per batch item, encoding
 *                (uint64_t(link_index) << 32) | uint32_t(child_flat_slot)
 *              or -1 where unmapped.
 */
PORTER_API int porter_index(void *handle, int group_id, const char *name, const int64_t *data,
                            int64_t count);

/*
 * Register a linear Cartesian-product child-to-parent group link before the
 * first factor call. `positions` has length child.batch * child.c and maps each
 * padded child retained row to parent batch * (e + c) + row (-1 if absent).
 */
PORTER_API int porter_link_linear(void *handle, int parent_group, int child_group,
                                  const int64_t *positions, int64_t count);

/*
 * Register elimination-tree node `node_id` (0 <= node_id < num_nodes).
 *   group_id, batch: unique (group_id, batch) slot owning this node.
 *   parent_node:     parent node id, or -1 for the unique root node.
 *   ne, nc:          unpadded eliminated and retained counts (0 <= ne <= e, 0 <= nc <= c).
 */
PORTER_API int porter_node(void *handle, int node_id, int group_id, int batch, int parent_node,
                           int ne, int nc);

/*
 * Bulk transfer of node-level child position maps used along risky ancestor
 * paths. `offsets` has length count + 1 with offsets[0] == 0 and
 * offsets[count] == size; `positions` has length size.
 */
PORTER_API int porter_children(void *handle, const int64_t *parents, const int64_t *children,
                               const int64_t *offsets, const int64_t *positions, int count,
                               int64_t size);

/*
 * Identify the unique root elimination-tree node (`root.parent == -1` and
 * `root.nc == num_ports`) together with its owning `(group_id, batch)` slot.
 */
PORTER_API int porter_root(void *handle, int group_id, int batch, int node_id);

/*
 * Configuration freezes at the first porter_factor() call.
 *   csr_values: device complex128[nnz] in the plan's canonical CSR order.
 *   response:   device complex128[num_ports * num_ports] (row-major G).
 *   capture:    non-zero captures/replays an internal CUDA Graph using an
 *               owned internal input buffer copied from `csr_values`; zero
 *               executes eagerly (invalidating any previously captured graph so
 *               a later capture != 0 safely re-captures).
 * After each successful factor, call porter_checks() before reverse/tangent.
 * A failed factor or check invalidates derivative evaluation.
 */
PORTER_API int porter_factor(void *handle, const void *csr_values, int64_t nnz, void *response,
                             int capture);

/*
 * Diagonal VJP seeded by B = -left @ right^H.
 *   left, right: device complex128[num_ports, rank] (row-major, rank >= 1).
 *   diagonal:    device complex128[num_unknowns] output.
 */
PORTER_API int porter_reverse(void *handle, const void *left, const void *right, int rank,
                              void *diagonal);

/*
 * Diagonal JVP (Schur complement derivative) for dA = diag(diagonal).
 *   diagonal:        device complex128[num_unknowns] input.
 *   schur_direction: device complex128[num_ports * num_ports] output (dS_P).
 */
PORTER_API int porter_tangent(void *handle, const void *diagonal, void *schur_direction);

/*
 * Full 9-point CSR reverse-mode derivative (VJP) seeded by B = -left @ right^H.
 *   left, right: device complex128[num_ports, rank] (row-major, rank >= 1).
 *   csr_grad:    device complex128[nnz] output in the plan's canonical CSR order,
 *                satisfying Re(csr_grad^H dA_csr) = Re(tr(B^H dS_P(dA_csr))).
 */
PORTER_API int porter_reverse_csr(void *handle, const void *left, const void *right, int rank,
                                  void *csr_grad, int64_t nnz);

/*
 * Full 9-point CSR forward-mode derivative (Born / Schur JVP) for arbitrary
 * sparse perturbation dA_csr in the plan's canonical CSR sparsity pattern.
 *   csr_direction:   device complex128[nnz] input.
 *   schur_direction: device complex128[num_ports * num_ports] output (dS_P).
 */
PORTER_API int porter_tangent_csr(void *handle, const void *csr_direction, int64_t nnz,
                                  void *schur_direction);

/*
 * Evaluate per-factor pivot/finiteness checks and update the host risk closure.
 * `host_checks` MUST point to an array of at least 3 int64_t elements:
 *   host_checks[0]: non-zero if any local/root pivot failed
 *   host_checks[1]: non-zero if any diagnostic entry is non-finite
 *   host_checks[2]: count of nodes exceeding the risk threshold
 *
 * Return contract: writes all three counts to `host_checks` before validating
 * them. If `host_checks[0] != 0` or `host_checks[1] != 0`, this function sets
 * porter_error(), leaves derivatives invalidated, and returns -1.
 */
PORTER_API int porter_checks(void *handle, int64_t host_checks[3]);

/*
 * Copy the checked risk closure mask (1 byte per symbolic node: 0 or 1) into
 * host_mask[count], where count == num_nodes.
 */
PORTER_API int porter_risk_mask(void *handle, void *host_mask, int64_t count);

PORTER_API int porter_destroy(void *handle);

/*
 * Format-1 local symbolic cache serialization (integer topology only; no
 * numerical values, factors, CUDA pointers, or CUDA Graphs persist).
 * Must be called before the first factorization on a completely configured
 * handle (export validates structural completeness before encoding).
 *   Export: pass out == NULL first to query required byte count in *size,
 *           then pass a buffer with capacity >= *size to copy bytes. Any
 *           configuration mutation invalidates the staged export buffer.
 *   Import: bytes must remain alive until the current CUDA stream completes.
 */
PORTER_API int porter_symbolic_export(void *handle, void *out, int64_t capacity, int64_t *size);
PORTER_API int porter_symbolic_import(void *handle, const void *bytes, int64_t size);

#ifdef __cplusplus
}
#endif
