// Standalone C ABI 1 client: no Python interpreter or libpython dependency.
#include "porter.h"

#include <algorithm>
#include <complex>
#include <cuda_runtime.h>
#include <iostream>
#include <stdexcept>
#include <vector>

using Z = std::complex<double>;

static void check(int rc) {
  if (rc)
    throw std::runtime_error(porter_error());
}

static void cuda_check(cudaError_t rc) {
  if (rc != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(rc));
}

struct Buffer {
  Z *p = nullptr;
  explicit Buffer(int n) { cuda_check(cudaMalloc(&p, size_t(n) * sizeof(Z))); }
  ~Buffer() {
    if (p)
      cudaFree(p);
  }
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;

  void put(const std::vector<Z> &x) {
    cuda_check(cudaMemcpy(p, x.data(), x.size() * sizeof(Z), cudaMemcpyHostToDevice));
  }
  std::vector<Z> get(int n) const {
    std::vector<Z> x(static_cast<size_t>(n));
    cuda_check(cudaMemcpy(x.data(), p, size_t(n) * sizeof(Z), cudaMemcpyDeviceToHost));
    return x;
  }
};

int main() {
  void *h = nullptr;
  try {
    if (porter_abi_version() != PORTER_ABI_VERSION)
      throw std::runtime_error("PORTER ABI version mismatch");

    // 2x2 grid (num_unknowns = 4): three eliminated interior variables and one port.
    // The single-port case also exercises the resolved-conjugate boundary.
    h = porter_create(4, 1, 1, 1);
    if (!h)
      throw std::runtime_error(porter_error());
    check(porter_group(h, 0, 1, 3, 1, 0, 3));
    auto ix = [&](int g, const char *name, std::vector<int64_t> a) {
      check(porter_index(h, g, name, a.data(), int64_t(a.size())));
    };
    ix(-1, "ports", {3});
    ix(-1, "pp_src", {15});
    ix(-1, "pp_dst", {0});
    ix(-1, "numbers", {0});
    ix(0, "ret", {3});
    ix(0, "elim", {0, 1, 2});

    std::vector<int64_t> stencil(4 * 9, -1);
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 4; ++j)
        stencil[size_t(i * 9 + (j / 2 - i / 2 + 1) * 3 + j % 2 - i % 2 + 1)] = i * 4 + j;
    ix(-1, "stencil", stencil);
    ix(0, "row0", {-1, -1, -1, -1});
    ix(0, "row1", {-1, -1, -1, -1});
    check(porter_node(h, 0, 0, 0, -1, 3, 1));
    check(porter_root(h, 0, 0, 0));

    std::vector<Z> a = {{3, .2},    0.,         0.,          {.4, .1}, 0.,      {5, -.3},
                        0.,         {.2, -.05}, 0.,          0.,       {6, .4}, {-.15, .08},
                        {-.3, .05}, {.12, .09}, {.23, -.03}, {4, -.1}};
    std::vector<Z> perturb = {.2, -.1, .4, -.3};
    Buffer values(16), g(1), l(1), r(1), d(4), ds(1), vjp(4);
    values.put(a);
    l.put({Z(1, .2)});
    r.put({Z(.3, .4)});
    d.put(perturb);

    check(porter_factor(h, values.p, 16, g.p, 1));
    int64_t diagnostics[3] = {0, 0, 0};
    check(porter_checks(h, diagnostics));
    uint8_t risk_mask[1] = {0};
    check(porter_risk_mask(h, risk_mask, 1));
    check(porter_reverse(h, l.p, r.p, 1, vjp.p));
    check(porter_tangent(h, d.p, ds.p));

    const Z b = -Z(1, .2) * std::conj(Z(.3, .4));
    Z schur = a[15], tangent = perturb[3];
    auto grad = vjp.get(4);
    double error = std::abs(grad[3] - b);
    for (int i = 0; i < 3; ++i) {
      const Z x = a[size_t(i * 4 + 3)] / a[size_t(i * 4 + i)];
      const Z y = a[size_t(12 + i)] / a[size_t(i * 4 + i)];
      schur -= a[size_t(12 + i)] * x;
      tangent += y * perturb[size_t(i)] * x;
      error = std::max(error, std::abs(grad[size_t(i)] - b * std::conj(y * x)));
    }
    error = std::max(
        {error, std::abs(g.get(1)[0] - Z(1) / schur), std::abs(ds.get(1)[0] - tangent)});
    check(porter_destroy(h));
    h = nullptr;

    if (error > 1e-12) {
      std::cerr << "G " << g.get(1)[0] << " expected " << Z(1) / schur << "; tangent "
                << ds.get(1)[0] << " expected " << tangent << "; max error " << error << "\n";
      throw std::runtime_error("native C ABI oracle mismatch");
    }
    std::cout << "Native C ABI (v" << PORTER_ABI_VERSION << ") PASS; max abs error " << error
              << "\n";
    return 0;
  } catch (const std::exception &e) {
    if (h)
      porter_destroy(h);
    std::cerr << e.what() << "\n";
    return 1;
  }
}
