// Forward-mode JVP (Born / Schur derivative) for either:
//   - diagonal perturbations dA = diag(direction)  (full_csr = false), or
//   - general 9-point CSR perturbations dA_csr     (full_csr = true).
// Reuses X = A_ee^{-1} A_ec and Y = A_ce A_ee^{-1} from the latest factor().
// Each group propagates dS = dA_cc - dA_ce X - Y (dA_ec - dA_ee X) bottom-up.
#include "runtime_decl.h"

namespace porter {

inline Tensor Runtime::tangent_impl(Tensor direction, bool full_csr) {
  require_checked_factor();
  auto main = c10::cuda::getCurrentCUDAStream();
  std::vector<Tensor> updates(gs.size());
  int begin = 0;
  while (begin < int(gs.size())) {
    int end = begin + 1;
    while (end < int(gs.size()) && gs[size_t(end)].depth == gs[size_t(begin)].depth)
      ++end;
    const int active = start_level(begin, end, main);
    for (int id = begin; id < end; ++id) {
      auto &g = gs[size_t(id)];
      const int b = g.b, e = g.e, c = g.c;
      auto worker = level_stream(id, begin, active, main);
      record(direction, worker);
      record(g.x, worker);
      record(g.y, worker);
      for (auto &link : g.links)
        record(updates[size_t(link.child)], worker);
      c10::cuda::CUDAStreamGuard guard(worker);
      if (!full_csr && g.links.empty()) {
        // Fast diagonal leaf path avoids allocating the full frontal perturbation block.
        // Raw-pointer CUDA kernels require resolved conjugation (contiguous()
        // alone preserves a lazy conjugate bit on singleton slices).
        auto y = g.y.resolve_conj().contiguous();
        auto scaled = at::empty_like(y);
        ck(porter_leaf_scale(y.data_ptr(), direction.data_ptr(), g.ix.at("elim").data_ptr(),
                             scaled.data_ptr(), b, e, c, N, stream()));
        updates[size_t(id)] = at::matmul(scaled, g.x);
      } else {
        const int64_t b64 = b, e64 = e, c64 = c;
        const int64_t ee_n = b64 * e64 * e64;
        const int64_t ec_n = b64 * e64 * c64;
        auto blocks = at::empty({b64 * (e64 + c64) * (e64 + c64)}, zopt());
        std::vector<const void *> children;
        std::vector<int> widths;
        children.reserve(g.links.size());
        widths.reserve(g.links.size());
        for (auto &link : g.links) {
          children.push_back(updates[size_t(link.child)].data_ptr());
          widths.push_back(gs[size_t(link.child)].c);
        }
        ck(porter_topology_assemble(nullptr, direction.data_ptr(),
                                    full_csr ? ix.at("stencil").data_ptr() : nullptr,
                                    g.ix.at("elim").data_ptr(), g.ix.at("ret").data_ptr(),
                                    g.ix.at("row0").data_ptr(), g.ix.at("row1").data_ptr(),
                                    children.data(), widths.data(), int(children.size()),
                                    blocks.data_ptr(), b, e, c, N, full_csr ? 2 : 1, stream()));
        auto ee = blocks.slice(0, 0, ee_n).view({b, e, e});
        auto ec = blocks.slice(0, ee_n, ee_n + ec_n).view({b, e, c});
        auto ce = blocks.slice(0, ee_n + ec_n, ee_n + 2 * ec_n).view({b, c, e});
        auto cc = blocks.slice(0, ee_n + 2 * ec_n).view({b, c, c});
        auto tmp = at::baddbmm(ec, ee, g.x, 1.0, -1.0);
        auto result = at::baddbmm(cc, ce, g.x, 1.0, -1.0);
        result.baddbmm_(g.y, tmp, 1.0, -1.0);
        updates[size_t(id)] = result;
      }
    }
    finish_level(active, main);
    for (int id = 0; id < begin; ++id)
      updates[size_t(id)] = Tensor();
    begin = end;
  }
  record(updates[size_t(root_group)], main);
  auto root_update = updates[size_t(root_group)][root_batch].index({Slice(0, P), Slice(0, P)});
  if (!full_csr)
    return root_update + at::diag(direction.index({ix.at("ports")}));
  auto dpp = at::zeros({int64_t(P) * P}, zopt());
  if (ix.at("pp_src").numel() > 0)
    dpp.index_put_({ix.at("pp_dst")}, direction.index({ix.at("pp_src")}));
  return root_update + dpp.view({P, P});
}

inline Tensor Runtime::tangent(Tensor direction) {
  return tangent_impl(std::move(direction), /*full_csr=*/false);
}

inline Tensor Runtime::tangent_csr(Tensor direction_csr) {
  return tangent_impl(std::move(direction_csr), /*full_csr=*/true);
}

} // namespace porter
