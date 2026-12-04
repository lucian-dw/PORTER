// Reverse-mode VJP under the real Frobenius inner product:
//   B = -left @ right^H,  Re(g^H d) = Re(tr(B^H dS_P(d))).
// Supports both diagonal readout (`full_csr = false`, output length N) and full
// 9-point CSR readout (`full_csr = true`, output length nnz).
// Safe subtrees propagate dense Schur cotangents B; nodes in the ancestor-closed
// risk schedule propagate exact low-rank (left, right) factors instead to avoid
// dense cancellation near internal resonances.
#include "runtime_decl.h"

namespace porter {

inline Tensor Runtime::reverse_impl(Tensor left, Tensor right, bool full_csr) {
  require_checked_factor();
  const int nn = int(nodes.size());
  const int rank = int(left.size(1));
  auto grad = at::zeros({full_csr ? value_count : int64_t(N)}, zopt());
  auto &root = gs[size_t(root_group)];
  root.adj = at::zeros({root.b, root.c, root.c}, zopt());
  const bool root_safe = !risk_schedule.marked(root_node);
  if (full_csr) {
    if (root_safe || ix.at("pp_src").numel() > 0) {
      auto b_root = -at::matmul(left, H(right));
      if (ix.at("pp_src").numel() > 0)
        grad.index_put_({ix.at("pp_src")}, b_root.view({-1}).index({ix.at("pp_dst")}));
      if (root_safe)
        root.adj[root_batch].index_put_({Slice(0, P), Slice(0, P)}, b_root);
    }
  } else {
    grad.index_put_({ix.at("ports")}, -(left * right.conj()).sum(1));
    if (root_safe)
      root.adj[root_batch].index_put_({Slice(0, P), Slice(0, P)}, -at::matmul(left, H(right)));
  }
  std::vector<std::pair<Tensor, Tensor>> facts(static_cast<size_t>(nn));
  facts[size_t(root_node)] = {left, right};

  auto main = c10::cuda::getCurrentCUDAStream();
  int end = int(gs.size());
  while (end > 0) {
    int begin = end - 1;
    while (begin > 0 && gs[size_t(begin - 1)].depth == gs[size_t(end - 1)].depth)
      --begin;
    // Allocate child adjoint buffers on the main stream before workers write
    // disjoint node slices; unmapped slots belong to other parent writers.
    for (int id = begin; id < end; ++id) {
      for (const auto &link : gs[size_t(id)].links) {
        auto &child = gs[size_t(link.child)];
        if (!child.adj.defined())
          child.adj = at::zeros({child.b, child.c, child.c}, zopt());
      }
    }
    const int active = start_level(begin, end, main);
    for (int id = end - 1; id >= begin; --id) {
      auto &g = gs[size_t(id)];
      const int e = g.e, c = g.c;
      auto st = level_stream(id, begin, active, main);
      record(g.x, st);
      record(g.y, st);
      record(g.adj, st);
      record(grad, st);
      for (auto &l : g.links)
        record(gs[size_t(l.child)].adj, st);

      c10::cuda::CUDAStreamGuard guard(st);
      auto x = g.x.resolve_conj().contiguous();
      auto y = g.y.resolve_conj().contiguous();
      auto B = g.adj.resolve_conj().contiguous();

      // Skip dead dense work only when every node in the group is handled via
      // the exact factored risk path below.
      const bool dead_dense = risk_schedule.active(id).size() == size_t(g.b);
      if (!dead_dense) {
        auto bx = at::matmul(B, H(x)).resolve_conj().contiguous();
        if (g.links.empty()) {
          if (full_csr) {
            ck(porter_leaf_csr_grad(y.data_ptr(), bx.data_ptr(), B.data_ptr(),
                                    ix.at("stencil").data_ptr(), g.ix.at("elim").data_ptr(),
                                    g.ix.at("ret").data_ptr(), grad.data_ptr(), g.b, e, c, N,
                                    stream()));
          } else {
            ck(porter_leaf_diag(y.data_ptr(), bx.data_ptr(), g.ix.at("elim").data_ptr(),
                                grad.data_ptr(), e, c, g.b * e, N, stream()));
          }
        } else {
          auto ee = at::matmul(H(y), bx).resolve_conj().contiguous();
          auto ec = at::matmul(H(y), B).resolve_conj().contiguous();
          if (full_csr) {
            ck(porter_inner_csr_grad(ee.data_ptr(), ec.data_ptr(), bx.data_ptr(),
                                     ix.at("stencil").data_ptr(), g.ix.at("elim").data_ptr(),
                                     g.ix.at("ret").data_ptr(), grad.data_ptr(), g.b, e, c, N,
                                     stream()));
          } else {
            ck(porter_inner_diag(ee.data_ptr(), g.ix.at("elim").data_ptr(), grad.data_ptr(), e,
                                 g.b * e, N, stream()));
          }
          for (auto &l : g.links) {
            auto &ch = gs[size_t(l.child)];
            ck(porter_topology_reverse(ee.data_ptr(), ec.data_ptr(), bx.data_ptr(), B.data_ptr(),
                                       l.dst.data_ptr(), ch.adj.data_ptr(), e, c, ch.b, ch.c,
                                       stream()));
          }
        }
      }

      for (int nd : risk_schedule.active(id)) {
        auto &node = nodes[size_t(nd)];
        auto [l, r] = facts[size_t(nd)];
        record(l, st);
        record(r, st);
        const int bi = node.batch, ne = node.ne, nc = node.nc;
        auto le = -at::matmul(H(y[bi].index({Slice(0, nc), Slice(0, ne)})), l);
        auto re = -at::matmul(x[bi].index({Slice(0, ne), Slice(0, nc)}), r);
        Tensor lf, rf;
        if (full_csr) {
          lf = at::cat({le, l}).resolve_conj().contiguous();
          rf = at::cat({re, r}).resolve_conj().contiguous();
          auto elim_nd = g.ix.at("elim").view({g.b, e})[bi].slice(0, 0, ne).contiguous();
          auto ret_nd = g.ix.at("ret").view({g.b, c})[bi].slice(0, 0, nc).contiguous();
          ck(porter_risk_csr_grad(lf.data_ptr(), rf.data_ptr(), ix.at("stencil").data_ptr(),
                                  elim_nd.data_ptr(), ret_nd.data_ptr(), grad.data_ptr(), ne, nc,
                                  rank, N, stream()));
          if (node.children.empty()) {
            facts[size_t(nd)] = {};
            continue;
          }
        } else {
          grad.index_put_({g.ix.at("elim").view({g.b, e})[bi].slice(0, 0, ne)},
                          -(le * re.conj()).sum(1));
          if (node.children.empty()) {
            facts[size_t(nd)] = {};
            continue;
          }
          lf = at::cat({le, l});
          rf = at::cat({re, r});
        }
        for (auto &ch : node.children) {
          auto &cn = nodes[size_t(ch.first)];
          auto cl = lf.index({ch.second});
          auto cr = rf.index({ch.second});
          if (!risk_schedule.marked(ch.first)) {
            gs[size_t(cn.group)].adj[cn.batch].index_put_({Slice(0, cn.nc), Slice(0, cn.nc)},
                                                          -at::matmul(cl, H(cr)));
          } else {
            facts[size_t(ch.first)] = {cl, cr};
          }
        }
        facts[size_t(nd)] = {};
      }
    }
    finish_level(active, main);
    for (int id = begin; id < end; ++id)
      gs[size_t(id)].adj = Tensor();
    end = begin;
  }
  return grad;
}

inline Tensor Runtime::reverse(Tensor left, Tensor right) {
  return reverse_impl(std::move(left), std::move(right), /*full_csr=*/false);
}

inline Tensor Runtime::reverse_csr(Tensor left, Tensor right) {
  return reverse_impl(std::move(left), std::move(right), /*full_csr=*/true);
}

} // namespace porter
