// Bottom-up frontal assembly, Schur elimination, and root port response G = S_P^{-1}.
// Graph replay refreshes every numeric factor and transfer tape (never stale LU).
#include "runtime_decl.h"

namespace porter {

inline void Runtime::compute() {
  auto main = c10::cuda::getCurrentCUDAStream();
  std::vector<Tensor> infos(gs.size()), scores(gs.size());
  int begin = 0;
  while (begin < int(gs.size())) {
    int end = begin + 1;
    while (end < int(gs.size()) && gs[size_t(end)].depth == gs[size_t(begin)].depth)
      ++end;
    const int active = start_level(begin, end, main);
    for (int id = begin; id < end; ++id) {
      auto &g = gs[size_t(id)];
      auto st = level_stream(id, begin, active, main);
      for (auto &l : g.links)
        record(gs[size_t(l.child)].s, st);
      c10::cuda::CUDAStreamGuard guard(st);
      const int b = g.b, e = g.e, c = g.c;
      const int64_t b64 = b, e64 = e, c64 = c;
      const int64_t ee_n = b64 * e64 * e64;
      const int64_t ec_n = b64 * e64 * c64;
      auto blocks = at::empty({b64 * (e64 + c64) * (e64 + c64)}, zopt());
      std::vector<const void *> children;
      std::vector<int> widths;
      children.reserve(g.links.size());
      widths.reserve(g.links.size());
      for (auto &l : g.links) {
        children.push_back(gs[size_t(l.child)].s.data_ptr());
        widths.push_back(gs[size_t(l.child)].c);
      }
      ck(porter_topology_assemble(values.data_ptr(), nullptr, ix.at("stencil").data_ptr(),
                                  g.ix.at("elim").data_ptr(), g.ix.at("ret").data_ptr(),
                                  g.ix.at("row0").data_ptr(), g.ix.at("row1").data_ptr(),
                                  children.data(), widths.data(), int(children.size()),
                                  blocks.data_ptr(), b, e, c, N, 0, stream()));

      auto ee = blocks.slice(0, 0, ee_n).view({b, e, e});
      auto ec = blocks.slice(0, ee_n, ee_n + ec_n).view({b, e, c});
      auto ce = blocks.slice(0, ee_n + ec_n, ee_n + 2 * ec_n).view({b, c, e});
      auto cc = blocks.slice(0, ee_n + 2 * ec_n).view({b, c, c});
      Tensor info;
      if (g.links.empty()) {
        std::tie(g.x, g.y, info) = band(ee, ec, ce, g.block);
      } else {
        auto [r, i] = inverse(ee);
        info = i;
        g.x = at::matmul(r, ec);
        g.y = at::matmul(ce, r);
      }
      g.s = cc - at::matmul(ce, g.x);
      infos[size_t(id)] = info.reshape({-1}).to(at::kDouble);
      // Local transfer growth score max(|X|, |Y|) detects near-resonant subtrees
      // whose reverse cotangent could otherwise suffer dense cancellation.
      scores[size_t(id)] = at::maximum(g.x.abs().amax({-2, -1}), g.y.abs().amax({-2, -1}));
    }
    finish_level(active, main);
    // Child Schur complements are dead once their parent level completes; keep
    // only the compact (X, Y) transfer tapes for subsequent reverse/tangent passes.
    for (int k = 0; k < begin; ++k)
      gs[size_t(k)].s = Tensor();
    begin = end;
  }
  auto pp = at::zeros({int64_t(P) * P}, zopt());
  pp.index_put_({ix.at("pp_dst")}, values.index({ix.at("pp_src")}));
  auto s =
      gs[size_t(root_group)].s[root_batch].index({Slice(0, P), Slice(0, P)}) + pp.view({P, P});
  auto res = at::linalg_inv_ex(s);
  G = std::get<0>(res);
  infos.push_back(std::get<1>(res).reshape({-1}).to(at::kDouble));
  diagnostics = at::cat({at::cat(infos), at::cat(scores)});
}

inline void Runtime::factor(const void *csr_values, int64_t nnz, void *response, bool capture) {
  factor_ready = factor_checked = false;
  finalize_structure();
  if (!csr_values || !response || nnz <= 0 || nnz > INT32_MAX)
    throw std::runtime_error("invalid CSR buffer/count");
  if (value_count >= 0 && value_count != nnz)
    throw std::runtime_error("CSR value count changed for an existing plan");
  value_count = nnz;

  if (capture) {
    if (!graph) {
      auto captured_values = zview(csr_values, {nnz}).clone();
      values = captured_values;
      try {
        auto st = c10::cuda::getStreamFromPool();
        wait(st, c10::cuda::getCurrentCUDAStream());
        // Two warmup sweeps initialize cuBLAS handles, allocator blocks, and all
        // cross-stream cudaEvent_t entries in `fences` before capture_begin()
        // (creating CUDA events during graph capture is illegal).
        {
          c10::cuda::CUDAStreamGuard guard(st);
          compute();
          compute();
        }
        ck(cudaDeviceSynchronize());
        auto captured = std::make_unique<at::cuda::CUDAGraph>();
        {
          c10::cuda::CUDAStreamGuard guard(st);
          captured->capture_begin();
          compute();
          captured->capture_end();
        }
        graph_values = std::move(captured_values);
        graph = std::move(captured);
      } catch (...) {
        values = Tensor();
        throw;
      }
      values = Tensor();
    }
    graph_values.copy_(zview(csr_values, {nnz}));
    graph->replay();
  } else {
    // Eager execution allocates fresh tensors for G, diagnostics, and gs[id].x/y,
    // which would diverge from any previously captured graph's private memory pool.
    // Release any prior graph cleanly so a later capture=true call re-captures safely.
    if (graph) {
      ck(cudaDeviceSynchronize());
      graph.reset();
      graph_values = Tensor();
    }
    values = zview(csr_values, {nnz});
    try {
      compute();
    } catch (...) {
      values = Tensor();
      throw;
    }
    values = Tensor(); // Never retain a non-owning view of caller's csr_values past return.
  }
  zview(response, {P, P}).copy_(G);
  factor_ready = true;
}

} // namespace porter
