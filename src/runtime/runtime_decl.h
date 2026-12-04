#pragma once

#if defined(_WIN32) && !defined(NOMINMAX)
#define NOMINMAX
#endif

// Internal Runtime class declaration for src/runtime.cpp (Single-TU layout).
// Splitting declarations here (and including this header from each .inc file)
// restores full IDE/clangd parsing across src/runtime/*.inc while preserving
// inline visibility, namespace hygiene, and C ABI 1.

#include "../kernels.h"
#include "../runtime_metadata.h"
#include "porter.h"

#include <ATen/ATen.h>
#include <ATen/TensorIndexing.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace porter {

using at::Tensor;
using namespace at::indexing;
using Stream = c10::cuda::CUDAStream;

inline thread_local std::string error_text;

inline auto zopt() {
  return at::TensorOptions().device(at::kCUDA).dtype(at::kComplexDouble);
}
inline auto iopt() {
  return at::TensorOptions().device(at::kCUDA).dtype(at::kLong);
}
inline void ck(int rc) {
  if (rc) {
    const auto err = static_cast<cudaError_t>(rc);
    throw std::runtime_error(std::string("CUDA error ") + cudaGetErrorName(err) + " (" +
                             std::to_string(rc) + "): " + cudaGetErrorString(err));
  }
}
inline void *stream() {
  return c10::cuda::getCurrentCUDAStream().stream();
}
inline Tensor zview(const void *p, std::vector<int64_t> shape) {
  return at::from_blob(const_cast<void *>(p), shape, zopt());
}
inline Tensor index_copy(const int64_t *p, int64_t n) {
  if (n == 0)
    return at::empty({0}, iopt());
  return at::from_blob(const_cast<int64_t *>(p), {n}, at::kLong).clone().to(at::kCUDA);
}
inline Tensor H(const Tensor &t) {
  return t.mH();
}
inline void record(const Tensor &t, Stream s) {
  c10::cuda::CUDACachingAllocator::recordStream(t.storage().data_ptr(), s);
}

struct Link {
  int child;
  Tensor dst;
};

struct Node {
  int group = -1, batch = -1, parent = -1, ne = 0, nc = 0;
  std::vector<std::pair<int, Tensor>> children;
};

struct Group {
  int b = 0, e = 0, c = 0, depth = -1, block = 0;
  std::map<std::string, Tensor> ix;
  std::vector<Link> links;
  Tensor x, y, s, adj;
};

// Symbolic maps are immutable after the first factorization. All numeric tapes
// are refreshed on every factor() call; CUDA Graphs reuse execution schedules,
// never stale numerical factors.
struct Runtime {
  static constexpr int kSplitCut = 32;
  static constexpr int kNumWorkerStreams = 8;

  int device_index = 0;
  int leaf_max_smem = 0;
  int N = 0, P = 0;
  int root_group = -1, root_batch = -1, root_node = -1;
  double threshold = 1000.0;

  std::vector<Group> gs;
  std::vector<Node> nodes;
  std::vector<Stream> streams;
  // One event per directed stream pair; wait() binds the latest record at
  // submission so sequential traversals safely reuse events across steps.
  std::map<std::pair<cudaStream_t, cudaStream_t>, cudaEvent_t> fences;

  // `graph_values` owns the stable device input buffer baked into `graph`;
  // `values` is only bound during compute() (either to `graph_values` or to a
  // transient eager view cleared before factor() returns).
  Tensor graph_values, values, G, diagnostics;
  std::map<std::string, Tensor> ix;
  detail::HostRiskSchedule risk_schedule;
  std::vector<int64_t> score_nodes_host;

  bool configured_any = false;
  bool structure_ready = false;
  bool factor_ready = false;
  bool factor_checked = false;
  int64_t value_count = -1;

  std::unique_ptr<at::cuda::CUDAGraph> graph;
  // Immutable integer metadata pool and transient export buffer.
  Tensor symbolic_pool;
  std::vector<unsigned char> symbolic_export;

  Runtime(int num_unknowns, int num_ports, int num_groups, int num_nodes);
  ~Runtime() noexcept;

  Runtime(const Runtime &) = delete;
  Runtime &operator=(const Runtime &) = delete;

  void configure_only() const;
  void validate_structure(bool commit_schedule);
  void finalize_structure();
  void require_checked_factor() const;

  void wait(Stream to, Stream from);
  int start_level(int begin, int end, Stream main);
  Stream level_stream(int id, int begin, int active, Stream main);
  void finish_level(int active, Stream main);

  std::pair<Tensor, Tensor> inverse(Tensor a, bool allow_gj = true);
  std::tuple<Tensor, Tensor, Tensor> band(Tensor a, Tensor ec, Tensor ce, int block);

  void compute();
  void factor(const void *csr_values, int64_t nnz, void *response, bool capture);
  Tensor tangent_impl(Tensor direction, bool full_csr);
  Tensor tangent(Tensor direction);
  Tensor tangent_csr(Tensor direction_csr);
  Tensor reverse_impl(Tensor left, Tensor right, bool full_csr);
  Tensor reverse(Tensor left, Tensor right);
  Tensor reverse_csr(Tensor left, Tensor right);
  void checks(int64_t *out);
};

} // namespace porter
