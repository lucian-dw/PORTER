// Local frontal inversion (recursive block elimination + bottom Gauss-Jordan
// panels <= kSplitCut) and short-axis block-Thomas leaf elimination.
#include "runtime_decl.h"

namespace porter {

inline std::pair<Tensor, Tensor> Runtime::inverse(Tensor a, bool allow_gj) {
  if (kSplitCut > 0 && a.size(-1) > kSplitCut) {
    // Recursive 2x2 block inversion aligned to 8-element tiles for Tensor Core
    // GEMM efficiency. Pivoting stays inside the <=32 diagonal subproblems
    // (preserved for exact numerical parity with the paper).
    const int e = int(a.size(-1));
    int k = ((e / 2 + 7) / 8) * 8;
    if (k >= e)
      k = e / 2;
    auto a0 = a.index({Slice(), Slice(0, k), Slice(0, k)});
    auto b0 = a.index({Slice(), Slice(0, k), Slice(k, e)});
    auto c0 = a.index({Slice(), Slice(k, e), Slice(0, k)});
    auto d0 = a.index({Slice(), Slice(k, e), Slice(k, e)});
    auto [r0, i0] = inverse(a0, allow_gj);
    auto t = at::matmul(r0, b0);
    auto u = at::matmul(c0, r0);
    auto schur = d0 - at::matmul(c0, t);
    auto [w, i1] = inverse(schur, allow_gj);
    auto tw = at::matmul(t, w);
    auto wu = at::matmul(w, u);
    auto r = r0.contiguous();
    auto d = at::matmul(tw, u).contiguous();
    tw = tw.contiguous();
    wu = wu.contiguous();
    w = w.contiguous();
    auto out = at::empty({a.size(0), e, e}, zopt());
    ck(porter_join_inverse(r.data_ptr(), d.data_ptr(), tw.data_ptr(), wu.data_ptr(), w.data_ptr(),
                           out.data_ptr(), int(a.size(0)), k, e - k, stream()));
    return {out, i0.abs() + i1.abs()};
  }
  if (allow_gj && a.size(-1) <= kSplitCut) {
    auto input = a.contiguous();
    auto r = at::empty_like(input);
    auto info = at::empty({a.size(0)}, iopt().dtype(at::kInt));
    ck(porter_dense_inverse(input.data_ptr(), r.data_ptr(), info.data_ptr<int>(), int(a.size(0)),
                            int(a.size(-1)), stream()));
    return {r, info};
  }
  auto [l, p, i] = at::linalg_lu_factor_ex(a);
  auto r = at::linalg_lu_solve(l, p, at::eye(a.size(-1), zopt()).expand_as(a));
  return {r, i};
}

inline std::tuple<Tensor, Tensor, Tensor> Runtime::band(Tensor a, Tensor ec, Tensor ce, int block) {
  const int b = int(a.size(0));
  const int e = int(a.size(1));
  const int c = int(ec.size(2));
  const int nb = (e + block - 1) / block;
  const int ee = nb * block;
  const size_t sf = porter_leaf_forward_smem_bytes(block, c);
  const size_t sb = porter_leaf_backward_smem_bytes(block, c);

  // Dispatch the fused shared-memory block-Thomas kernel only when both sweeps
  // fit in the active device's configured dynamic shared-memory limit; smaller
  // 64 KiB GPUs or wide leaves cleanly use the exact ATen block-Thomas fallback.
  if (block <= kMaxFusedLeafBlock && c <= kMaxFusedLeafRetained && sf <= size_t(leaf_max_smem) &&
      sb <= size_t(leaf_max_smem)) {
    auto x = at::empty({b, ee, c}, zopt());
    auto y = at::empty_like(x);
    auto tape = at::empty({b, nb, block, block}, zopt());
    auto info = at::empty({b}, iopt().dtype(at::kInt));
    ck(porter_leaf_fused(a.data_ptr(), ec.data_ptr(), ce.data_ptr(), x.data_ptr(), y.data_ptr(),
                         tape.data_ptr(), info.data_ptr<int>(), b, e, c, block, stream()));
    return {x.index({Slice(), Slice(0, e)}).contiguous(),
            H(y.index({Slice(), Slice(0, e)})).contiguous(), info};
  }

  auto padded_ee = at::eye(ee, zopt()).expand({b, ee, ee}).clone();
  padded_ee.index_put_({Slice(), Slice(0, e), Slice(0, e)}, a);
  auto bx = at::zeros({b, ee, c}, zopt());
  auto by = at::zeros_like(bx);
  bx.index_put_({Slice(), Slice(0, e)}, ec);
  by.index_put_({Slice(), Slice(0, e)}, H(ce));
  std::vector<Tensor> r, vx, vy, up, lo, infos;
  for (int i = 0; i < nb; ++i) {
    auto sl = Slice(i * block, (i + 1) * block);
    auto d = padded_ee.index({Slice(), sl, sl}).clone();
    auto rx = bx.index({Slice(), sl});
    auto ry = by.index({Slice(), sl});
    if (i) {
      auto li = padded_ee.index({Slice(), sl, Slice((i - 1) * block, i * block)});
      lo.push_back(li);
      d = d - at::matmul(at::matmul(li, r.back()), up.back());
      rx = rx - at::matmul(li, vx.back());
      ry = ry - at::matmul(H(up.back()), vy.back());
    }
    auto [ri, info] = inverse(d, false);
    r.push_back(ri);
    infos.push_back(info.abs());
    vx.push_back(at::matmul(ri, rx));
    vy.push_back(at::matmul(H(ri), ry));
    if (i + 1 < nb)
      up.push_back(padded_ee.index({Slice(), sl, Slice((i + 1) * block, (i + 2) * block)}));
  }
  std::vector<Tensor> xx(static_cast<size_t>(nb)), yy(static_cast<size_t>(nb));
  xx.back() = vx.back();
  yy.back() = vy.back();
  for (int i = nb - 2; i >= 0; --i) {
    xx[size_t(i)] =
        vx[size_t(i)] - at::matmul(at::matmul(r[size_t(i)], up[size_t(i)]), xx[size_t(i + 1)]);
    yy[size_t(i)] = vy[size_t(i)] -
                    at::matmul(at::matmul(H(r[size_t(i)]), H(lo[size_t(i)])), yy[size_t(i + 1)]);
  }
  return {at::cat(xx, 1).index({Slice(), Slice(0, e)}).contiguous(),
          H(at::cat(yy, 1).index({Slice(), Slice(0, e)})).contiguous(), at::stack(infos).sum(0)};
}

} // namespace porter
