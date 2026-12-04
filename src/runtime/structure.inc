// Runtime construction, destruction, immutable symbolic validation, and stream scheduling.
#include "runtime_decl.h"

namespace porter {

inline Runtime::Runtime(int num_unknowns, int num_ports, int num_groups, int num_nodes)
    : device_index(c10::cuda::current_device()),
      N(num_unknowns),
      P(num_ports),
      gs(size_t(num_groups)),
      nodes(size_t(num_nodes)) {
  ck(porter_leaf_initialize(&leaf_max_smem));
  ck(porter_dense_initialize());
  streams.reserve(kNumWorkerStreams);
  for (int i = 0; i < kNumWorkerStreams; ++i)
    streams.push_back(c10::cuda::getStreamFromPool());
}

inline Runtime::~Runtime() noexcept {
  // Never allow exceptions to escape a C++17 destructor into std::terminate().
  try {
    c10::cuda::CUDAGuard guard(device_index);
    (void)cudaDeviceSynchronize();
    graph.reset();
    for (auto &entry : fences)
      (void)cudaEventDestroy(entry.second);
    fences.clear();
  } catch (...) {
  }
}

inline void Runtime::configure_only() const {
  if (structure_ready)
    throw std::runtime_error("symbolic metadata is frozen after first factor");
}

inline void Runtime::validate_structure(bool commit_schedule) {
  for (const char *req : {"stencil", "ports", "pp_src", "pp_dst"}) {
    if (!ix.count(req))
      throw std::runtime_error(std::string("missing required global symbolic index: ") + req);
  }
  if (ix.at("ports").numel() != P)
    throw std::runtime_error("ports index length does not match num_ports");
  if (ix.at("stencil").numel() != int64_t(N) * 9)
    throw std::runtime_error("stencil lookup length must equal 9 * num_unknowns");
  if (ix.at("pp_src").numel() != ix.at("pp_dst").numel())
    throw std::runtime_error("pp_src and pp_dst lengths must match");

  std::vector<int> parent(nodes.size()), groups(nodes.size());
  std::vector<int> group_offset(gs.size());
  int batch_total = 0;
  for (std::size_t i = 0; i < gs.size(); ++i) {
    const auto &g = gs[i];
    if (g.b <= 0 || g.e <= 0 || g.c <= 0 || g.block <= 0 || g.depth < 0)
      throw std::runtime_error("incomplete/invalid group dimensions");
    if (i && gs[i - 1].depth < g.depth)
      throw std::runtime_error("groups must be ordered deepest-first");
    for (const char *req : {"elim", "ret", "row0", "row1"}) {
      if (!g.ix.count(req))
        throw std::runtime_error(std::string("missing required group symbolic index: ") + req);
    }
    if (g.ix.at("elim").numel() != int64_t(g.b) * g.e ||
        g.ix.at("ret").numel() != int64_t(g.b) * g.c ||
        g.ix.at("row0").numel() != int64_t(g.b) * (g.e + g.c) ||
        g.ix.at("row1").numel() != int64_t(g.b) * (g.e + g.c))
      throw std::runtime_error("group symbolic index length mismatch");
    group_offset[i] = batch_total;
    batch_total += g.b;
  }
  if (batch_total != static_cast<int>(nodes.size()))
    throw std::runtime_error("group batch sizes do not match node count");

  std::vector<int64_t> expected_order(nodes.size(), -1);
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    const auto &node = nodes[i];
    if (node.group < 0 || node.group >= static_cast<int>(gs.size()))
      throw std::runtime_error("uninitialized or out-of-range node group");
    const auto &g = gs[size_t(node.group)];
    if (node.batch < 0 || node.batch >= g.b || node.ne < 0 || node.ne > g.e || node.nc < 0 ||
        node.nc > g.c)
      throw std::runtime_error("invalid node dimensions");
    const int slot = group_offset[size_t(node.group)] + node.batch;
    if (expected_order[size_t(slot)] != -1)
      throw std::runtime_error("duplicate node (group, batch) assignment");
    expected_order[size_t(slot)] = int64_t(i);
    parent[i] = node.parent;
    groups[i] = node.group;
  }
  if (score_nodes_host != expected_order)
    throw std::runtime_error("numbers index does not match (group, batch) node ordering");

  if (commit_schedule) {
    risk_schedule.configure(parent, groups, score_nodes_host, static_cast<int>(gs.size()));
  } else {
    detail::HostRiskSchedule probe;
    probe.configure(parent, groups, score_nodes_host, static_cast<int>(gs.size()));
  }

  if (root_node < 0 || root_node >= static_cast<int>(nodes.size()))
    throw std::runtime_error("missing or invalid root metadata (call porter_root)");
  const auto &root = nodes[size_t(root_node)];
  if (root.parent != -1 || root.group != root_group || root.batch != root_batch || root.nc != P)
    throw std::runtime_error("invalid root metadata");
}

inline void Runtime::finalize_structure() {
  if (structure_ready)
    return;
  validate_structure(/*commit_schedule=*/true);
  structure_ready = true;
}

inline void Runtime::require_checked_factor() const {
  if (!factor_ready || !factor_checked)
    throw std::runtime_error("factor and successful checks are required before differentiation");
}

inline void Runtime::wait(Stream to, Stream from) {
  if (to == from)
    return;
  auto key = std::make_pair(to.stream(), from.stream());
  auto found = fences.find(key);
  if (found == fences.end()) {
    cudaEvent_t event;
    ck(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    found = fences.emplace(key, event).first;
  }
  ck(cudaEventRecord(found->second, from.stream()));
  ck(cudaStreamWaitEvent(to.stream(), found->second, 0));
}

// Single-group levels stay on the caller's stream; wider levels fork/join only
// active worker streams. All three traversals (factor, tangent, reverse) share
// this level-synchronous schedule.
inline int Runtime::start_level(int begin, int end, Stream main) {
  const int active = (end - begin == 1) ? 0 : std::min<int>(end - begin, int(streams.size()));
  for (int k = 0; k < active; ++k)
    wait(streams[size_t(k)], main);
  return active;
}

inline Stream Runtime::level_stream(int id, int begin, int active, Stream main) {
  return active ? streams[size_t((id - begin) % active)] : main;
}

inline void Runtime::finish_level(int active, Stream main) {
  for (int k = 0; k < active; ++k)
    wait(main, streams[size_t(k)]);
}

} // namespace porter
