// Public C ABI (version 1). Pointer, device, and exception firewall.
#include "../symbolic_codec.h"
#include "runtime_decl.h"

namespace {

porter::Runtime *runtime_checked(void *handle) {
  if (!handle)
    throw std::invalid_argument("null PORTER handle");
  auto *r = static_cast<porter::Runtime *>(handle);
  if (c10::cuda::current_device() != r->device_index)
    throw std::runtime_error("PORTER handle called from a different CUDA device");
  return r;
}

} // namespace

#define API_TRY try {
#define API_END                                                                                    \
  return 0;                                                                                        \
  }                                                                                                \
  catch (const std::exception &e) {                                                                \
    porter::error_text = e.what();                                                                 \
    return -1;                                                                                     \
  }                                                                                                \
  catch (...) {                                                                                    \
    porter::error_text = "unknown C++ exception in PORTER";                                        \
    return -1;                                                                                     \
  }

extern "C" PORTER_API const char *porter_error(void) {
  return porter::error_text.c_str();
}

extern "C" PORTER_API int porter_abi_version(void) {
  return PORTER_ABI_VERSION;
}

extern "C" PORTER_API void *porter_create(int num_unknowns, int num_ports, int num_groups,
                                          int num_nodes) {
  try {
    if (num_unknowns <= 1 || num_ports <= 0 || num_ports >= num_unknowns || num_groups <= 0 ||
        num_nodes <= 0)
      throw std::invalid_argument("invalid problem dimensions");
    const int grid_n = int(std::llround(std::sqrt(double(num_unknowns))));
    if (grid_n < 2 || int64_t(grid_n) * grid_n != num_unknowns)
      throw std::invalid_argument("num_unknowns must be a perfect square grid_n^2 (grid_n >= 2)");
    return new porter::Runtime(num_unknowns, num_ports, num_groups, num_nodes);
  } catch (const std::exception &e) {
    porter::error_text = e.what();
    return nullptr;
  } catch (...) {
    porter::error_text = "unknown C++ exception in porter_create";
    return nullptr;
  }
}

extern "C" PORTER_API int porter_threshold(void *handle, double value) {
  API_TRY
  auto *r = runtime_checked(handle);
  r->configure_only();
  if (value < 0.0 || !std::isfinite(value))
    throw std::invalid_argument("risk threshold must be finite and nonnegative");
  r->threshold = value;
  r->symbolic_export.clear();
  API_END
}

extern "C" PORTER_API int porter_group(void *handle, int group_id, int batch, int e, int c,
                                       int depth, int block) {
  API_TRY
  auto *r = runtime_checked(handle);
  r->configure_only();
  if (group_id < 0 || group_id >= int(r->gs.size()) || batch <= 0 || e <= 0 || c <= 0 ||
      depth < 0 || block <= 0)
    throw std::invalid_argument("invalid group dimensions");
  auto &g = r->gs[size_t(group_id)];
  g.b = batch;
  g.e = e;
  g.c = c;
  g.depth = depth;
  g.block = block;
  r->configured_any = true;
  r->symbolic_export.clear();
  API_END
}

extern "C" PORTER_API int porter_index(void *handle, int group_id, const char *name,
                                       const int64_t *data, int64_t count) {
  API_TRY
  auto *r = runtime_checked(handle);
  r->configure_only();
  if (!name || count < 0 || (count && !data) || group_id < -1 || group_id >= int(r->gs.size()))
    throw std::invalid_argument("invalid index metadata");
  const std::string key(name);
  r->symbolic_export.clear();
  if (group_id == -1 && key == "numbers") {
    r->score_nodes_host.clear();
    if (count)
      r->score_nodes_host.assign(data, data + count);
    r->configured_any = true;
    return 0; // Host risk-node ordering stays on host; no device copy needed.
  }
  auto t = porter::index_copy(data, count);
  if (key == "stencil")
    t = t.to(at::kInt);
  (group_id < 0 ? r->ix : r->gs[size_t(group_id)].ix)[key] = t;
  r->configured_any = true;
  API_END
}

extern "C" PORTER_API int porter_link_linear(void *handle, int parent_group, int child_group,
                                             const int64_t *positions, int64_t count) {
  API_TRY
  auto *r = runtime_checked(handle);
  r->configure_only();
  if (parent_group < 0 || parent_group >= int(r->gs.size()) || child_group < 0 ||
      child_group >= parent_group || count < 0 || (count && !positions))
    throw std::invalid_argument("invalid linear link");
  auto &g = r->gs[size_t(parent_group)];
  auto &c = r->gs[size_t(child_group)];
  if (count != int64_t(c.b) * c.c)
    throw std::invalid_argument("linear link shape mismatch");
  for (int64_t k = 0; k < count; ++k) {
    if (positions[k] < -1 || positions[k] >= int64_t(g.b) * (g.e + g.c))
      throw std::invalid_argument("linear link position out of range");
  }
  g.links.push_back({child_group, porter::index_copy(positions, count)});
  r->configured_any = true;
  r->symbolic_export.clear();
  API_END
}

extern "C" PORTER_API int porter_node(void *handle, int node_id, int group_id, int batch,
                                      int parent_node, int ne, int nc) {
  API_TRY
  auto *r = runtime_checked(handle);
  r->configure_only();
  if (node_id < 0 || node_id >= int(r->nodes.size()))
    throw std::invalid_argument("invalid node id");
  auto &node = r->nodes[size_t(node_id)];
  node.group = group_id;
  node.batch = batch;
  node.parent = parent_node;
  node.ne = ne;
  node.nc = nc;
  r->configured_any = true;
  r->symbolic_export.clear();
  API_END
}

extern "C" PORTER_API int porter_children(void *handle, const int64_t *parents,
                                          const int64_t *children, const int64_t *offsets,
                                          const int64_t *positions, int count, int64_t size) {
  API_TRY
  auto *r = runtime_checked(handle);
  r->configure_only();
  if (count < 0 || size < 0 || !offsets || (count && (!parents || !children)) ||
      (size && !positions) || offsets[0] != 0 || offsets[count] != size)
    throw std::invalid_argument("invalid packed child metadata");
  auto packed = porter::index_copy(positions, size);
  for (int i = 0; i < count; ++i) {
    if (offsets[i] < 0 || offsets[i] > offsets[i + 1] || offsets[i + 1] > size || children[i] < 0 ||
        children[i] >= static_cast<int64_t>(r->nodes.size()) || parents[i] < 0 ||
        parents[i] >= static_cast<int64_t>(r->nodes.size()))
      throw std::invalid_argument("child metadata out of range or non-monotone");
    r->nodes[size_t(parents[i])].children.push_back(
        {int(children[i]), packed.slice(0, offsets[i], offsets[i + 1])});
  }
  r->configured_any = true;
  r->symbolic_export.clear();
  API_END
}

extern "C" PORTER_API int porter_root(void *handle, int group_id, int batch, int node_id) {
  API_TRY
  auto *r = runtime_checked(handle);
  r->configure_only();
  r->root_group = group_id;
  r->root_batch = batch;
  r->root_node = node_id;
  r->configured_any = true;
  r->symbolic_export.clear();
  API_END
}

extern "C" PORTER_API int porter_factor(void *handle, const void *csr_values, int64_t nnz,
                                        void *response, int capture) {
  API_TRY
  runtime_checked(handle)->factor(csr_values, nnz, response, capture != 0);
  API_END
}

extern "C" PORTER_API int porter_reverse(void *handle, const void *left, const void *right,
                                         int rank, void *diagonal) {
  API_TRY
  auto *r = runtime_checked(handle);
  if (!left || !right || !diagonal || rank <= 0)
    throw std::invalid_argument("invalid reverse buffers/rank");
  porter::zview(diagonal, {r->N})
      .copy_(r->reverse(porter::zview(left, {r->P, rank}), porter::zview(right, {r->P, rank})));
  API_END
}

extern "C" PORTER_API int porter_tangent(void *handle, const void *diagonal,
                                         void *schur_direction) {
  API_TRY
  auto *r = runtime_checked(handle);
  if (!diagonal || !schur_direction)
    throw std::invalid_argument("invalid tangent buffers");
  porter::zview(schur_direction, {r->P, r->P}).copy_(r->tangent(porter::zview(diagonal, {r->N})));
  API_END
}

extern "C" PORTER_API int porter_reverse_csr(void *handle, const void *left, const void *right,
                                             int rank, void *csr_grad, int64_t nnz) {
  API_TRY
  auto *r = runtime_checked(handle);
  if (!left || !right || !csr_grad || rank <= 0 || nnz <= 0)
    throw std::invalid_argument("invalid reverse_csr buffers/rank/nnz");
  r->require_checked_factor();
  if (nnz != r->value_count)
    throw std::invalid_argument("CSR gradient length does not match factored nnz");
  porter::zview(csr_grad, {nnz})
      .copy_(
          r->reverse_csr(porter::zview(left, {r->P, rank}), porter::zview(right, {r->P, rank})));
  API_END
}

extern "C" PORTER_API int porter_tangent_csr(void *handle, const void *csr_direction, int64_t nnz,
                                             void *schur_direction) {
  API_TRY
  auto *r = runtime_checked(handle);
  if (!csr_direction || !schur_direction || nnz <= 0)
    throw std::invalid_argument("invalid tangent_csr buffers/nnz");
  r->require_checked_factor();
  if (nnz != r->value_count)
    throw std::invalid_argument("CSR direction length does not match factored nnz");
  porter::zview(schur_direction, {r->P, r->P})
      .copy_(r->tangent_csr(porter::zview(csr_direction, {nnz})));
  API_END
}

extern "C" PORTER_API int porter_checks(void *handle, int64_t host_checks[3]) {
  API_TRY
  runtime_checked(handle)->checks(host_checks);
  API_END
}

extern "C" PORTER_API int porter_risk_mask(void *handle, void *host_mask, int64_t count) {
  API_TRY
  auto *r = runtime_checked(handle);
  r->require_checked_factor();
  if (!host_mask || count != int64_t(r->nodes.size()))
    throw std::invalid_argument("risk mask extent mismatch");
  auto *p = static_cast<uint8_t *>(host_mask);
  for (int64_t i = 0; i < count; ++i)
    p[i] = r->risk_schedule.marked(int(i)) ? 1 : 0;
  API_END
}

extern "C" PORTER_API int porter_destroy(void *handle) {
  API_TRY
  delete static_cast<porter::Runtime *>(handle);
  API_END
}

extern "C" PORTER_API int porter_symbolic_export(void *handle, void *out, int64_t capacity,
                                                 int64_t *size) {
  API_TRY
  auto *r = runtime_checked(handle);
  r->configure_only();
  if (!size || capacity < 0)
    throw std::invalid_argument("invalid symbolic export buffer");
  if (r->symbolic_export.empty()) {
    r->validate_structure(/*commit_schedule=*/false);
    r->symbolic_export = porter_symbolic::encode(*r);
  }
  *size = int64_t(r->symbolic_export.size());
  if (out) {
    if (capacity < *size)
      throw std::invalid_argument("symbolic export buffer too small");
    std::memcpy(out, r->symbolic_export.data(), size_t(*size));
    std::vector<unsigned char>().swap(r->symbolic_export);
  }
  API_END
}

extern "C" PORTER_API int porter_symbolic_import(void *handle, const void *bytes, int64_t size) {
  API_TRY
  auto *r = runtime_checked(handle);
  r->configure_only();
  if (!bytes || size <= 0)
    throw std::invalid_argument("invalid symbolic import buffer");
  if (r->configured_any || !r->ix.empty() || r->symbolic_pool.defined())
    throw std::invalid_argument("symbolic import requires an unconfigured handle");
  r->symbolic_export.clear();
  porter_symbolic::decode(*r, bytes, size);
  r->configured_any = true;
  API_END
}
