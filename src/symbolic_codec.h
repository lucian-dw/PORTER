#pragma once

// Format-1 symbolic cache codec (integer topology only).
// Included inside src/runtime.cpp after Runtime is declared.
// Portable across 64-bit little-endian Linux (GCC/Clang) and Windows (MSVC):
// uses standard checked int64/uint64 arithmetic (no compiler-specific __int128).
// Decode checks bounds, coverage, and integer overflow on all untrusted lengths.

#include "runtime/runtime_decl.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace porter_symbolic {

using porter::Runtime;
using porter::Tensor;

// ASCII "PRTSYM01" (little-endian int64) — matches SYMBOLIC_SCHEMA = 1.
constexpr int64_t MAGIC = 0x50525453594d3031LL;
constexpr int64_t kRunBytes = 32;            // 4 x int64_t per affine run
constexpr int64_t kMaxKeyBytes = 128;        // upper bound for symbolic metadata key length
constexpr int64_t kMaxMapEntries = 32;       // upper bound for keys per global/group map

// Exact int64_t subtraction without UB; returns false iff (b - a) overflows int64_t.
inline bool checked_sub_i64(int64_t b, int64_t a, int64_t &out) {
  if ((a < 0 && b > std::numeric_limits<int64_t>::max() + a) ||
      (a > 0 && b < std::numeric_limits<int64_t>::min() + a))
    return false;
  out = static_cast<int64_t>(static_cast<uint64_t>(b) - static_cast<uint64_t>(a));
  return true;
}

// Exact int64_t affine endpoint `base + step * count` (count >= 0) without UB.
inline bool checked_affine_i64(int64_t base, int64_t step, int64_t count, int64_t &out) {
  if (count == 0 || step == 0) {
    out = base;
    return true;
  }
  constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
  constexpr int64_t kMin = std::numeric_limits<int64_t>::min();
  const uint64_t ucount = static_cast<uint64_t>(count);
  if (step > 0) {
    const uint64_t ustep = static_cast<uint64_t>(step);
    const uint64_t max_delta = static_cast<uint64_t>(kMax) - static_cast<uint64_t>(base);
    if (ustep > max_delta / ucount)
      return false;
    out = static_cast<int64_t>(static_cast<uint64_t>(base) + ustep * ucount);
    return true;
  }
  const uint64_t uabs_step = 0ULL - static_cast<uint64_t>(step);
  const uint64_t max_drop = static_cast<uint64_t>(base) - static_cast<uint64_t>(kMin);
  if (uabs_step > max_drop / ucount)
    return false;
  out = static_cast<int64_t>(static_cast<uint64_t>(base) - uabs_step * ucount);
  return true;
}

struct Writer {
  std::vector<unsigned char> bytes;

  template <class T> void scalar(T x) {
    const auto *p = reinterpret_cast<const unsigned char *>(&x);
    bytes.insert(bytes.end(), p, p + sizeof(T));
  }

  void string(const std::string &s) {
    scalar<int64_t>(int64_t(s.size()));
    bytes.insert(bytes.end(), s.begin(), s.end());
  }

  void align() {
    while (bytes.size() % 64 != 0)
      bytes.push_back(0);
  }

  void tensor(const Tensor &t) {
    if (!t.defined()) {
      scalar<int64_t>(-1);
      return;
    }
    if (t.dim() != 1 || (t.scalar_type() != at::kLong && t.scalar_type() != at::kInt))
      throw std::runtime_error("only flat integer symbolic tensors can be cached");
    auto h = t.cpu().contiguous();
    bool narrow = t.scalar_type() == at::kInt;
    if (!narrow) {
      const auto *p = h.data_ptr<int64_t>();
      narrow = true;
      for (int64_t i = 0; i < h.numel(); ++i) {
        if (p[i] < INT32_MIN || p[i] > INT32_MAX) {
          narrow = false;
          break;
        }
      }
    }
    const int64_t restore = t.scalar_type() == at::kLong ? 8 : 4;
    const int64_t store = narrow ? 4 : 8;
    auto get = [&](int64_t i) {
      return h.scalar_type() == at::kLong ? h.data_ptr<int64_t>()[i]
                                          : int64_t(h.data_ptr<int>()[i]);
    };
    // Lossless affine run-length encoding for -1 padding, constant spans,
    // and regular index strides. Enabled when encoded runs occupy <= 80% of
    // raw bytes (each run is 32 B, so nr <= raw_bytes / 40 => 32*nr <= 0.8*raw).
    std::vector<std::array<int64_t, 4>> runs;
    bool compress = h.numel() >= 64;
    const int64_t limit = h.numel() * store / 40;
    if (compress) {
      for (int64_t i = 0; i < h.numel();) {
        const int64_t v = get(i);
        int64_t step = 0, len = 1;
        if (i + 1 < h.numel() && checked_sub_i64(get(i + 1), v, step)) {
          len = 2;
          int64_t expected = 0;
          while (i + len < h.numel() && checked_affine_i64(v, step, len, expected) &&
                 expected == get(i + len))
            ++len;
        }
        runs.push_back({i, len, v, step});
        i += len;
        if (int64_t(runs.size()) > limit) {
          compress = false;
          break;
        }
      }
    }
    scalar<int64_t>(restore);
    scalar<int64_t>(compress ? 0 : store);
    scalar<int64_t>(t.numel());
    if (compress) {
      scalar<int64_t>(int64_t(runs.size()));
      align();
      const auto *p = reinterpret_cast<const unsigned char *>(runs.data());
      bytes.insert(bytes.end(), p, p + runs.size() * sizeof(runs[0]));
    } else {
      align();
      if (store == 4 && h.scalar_type() == at::kLong) {
        const auto old = bytes.size();
        bytes.resize(old + size_t(h.numel()) * 4);
        auto *out = reinterpret_cast<int32_t *>(bytes.data() + old);
        const auto *p = h.data_ptr<int64_t>();
        for (int64_t i = 0; i < h.numel(); ++i)
          out[i] = int32_t(p[i]);
      } else {
        const auto *p = static_cast<const unsigned char *>(h.data_ptr());
        bytes.insert(bytes.end(), p, p + h.nbytes());
      }
    }
  }

  void map(const std::map<std::string, Tensor> &m) {
    scalar<int64_t>(int64_t(m.size()));
    for (const auto &x : m) {
      string(x.first);
      tensor(x.second);
    }
  }
};

struct Reader {
  const unsigned char *host;
  int64_t length, at = 0;
  Tensor pool;

  void require(int64_t n) {
    if (n < 0 || at > length || n > length - at)
      throw std::runtime_error("truncated symbolic cache");
  }

  template <class T> T scalar() {
    require(int64_t(sizeof(T)));
    T x;
    std::memcpy(&x, host + at, sizeof(T));
    at += int64_t(sizeof(T));
    return x;
  }

  int64_t count(int64_t limit) {
    const int64_t n = scalar<int64_t>();
    if (n < 0 || n > limit)
      throw std::runtime_error("invalid symbolic count");
    return n;
  }

  std::string string() {
    const int64_t n = count(kMaxKeyBytes);
    require(n);
    std::string s(reinterpret_cast<const char *>(host + at), size_t(n));
    at += n;
    return s;
  }

  Tensor tensor() {
    const int64_t restore = scalar<int64_t>();
    if (restore == -1)
      return Tensor();
    const int64_t store = scalar<int64_t>();
    const int64_t n = scalar<int64_t>();
    if ((restore != 4 && restore != 8) || (store != 0 && store != 4 && store != 8) || n < 0 ||
        n > INT32_MAX)
      throw std::runtime_error("invalid symbolic tensor type/size");
    if (store == 0) {
      const int64_t nr = count(n);
      at = ((at + 63) / 64) * 64;
      require(nr * kRunBytes);
      const auto *runs = reinterpret_cast<const int64_t *>(host + at);
      int64_t next = 0;
      for (int64_t i = 0; i < nr; ++i) {
        if (runs[4 * i] != next || runs[4 * i + 1] <= 0 || runs[4 * i + 1] > n - next)
          throw std::runtime_error("invalid symbolic run coverage");
        next += runs[4 * i + 1];
        int64_t end = 0;
        if (!checked_affine_i64(runs[4 * i + 2], runs[4 * i + 3], runs[4 * i + 1] - 1, end) ||
            (restore == 4 && (end < INT32_MIN || end > INT32_MAX || runs[4 * i + 2] < INT32_MIN ||
                              runs[4 * i + 2] > INT32_MAX)))
          throw std::runtime_error("symbolic run overflow");
      }
      if (next != n)
        throw std::runtime_error("incomplete symbolic runs");
      auto output = at::empty({n}, porter::iopt().dtype(restore == 8 ? at::kLong : at::kInt));
      auto packed = pool.slice(0, at, at + nr * kRunBytes);
      at += nr * kRunBytes;
      porter::ck(porter_expand_symbolic_runs(packed.data_ptr(), output.data_ptr(), nr, int(restore),
                                             porter::stream()));
      return output;
    }
    at = ((at + 63) / 64) * 64;
    require(n * store);
    auto t = pool.slice(0, at, at + n * store).view(store == 8 ? at::kLong : at::kInt);
    at += n * store;
    if (restore != store)
      t = t.to(restore == 8 ? at::kLong : at::kInt);
    return t;
  }

  std::map<std::string, Tensor> map() {
    const int64_t n = count(kMaxMapEntries);
    std::map<std::string, Tensor> m;
    for (int64_t i = 0; i < n; ++i) {
      auto k = string();
      if (m.count(k))
        throw std::runtime_error("duplicate symbolic key");
      m[k] = tensor();
    }
    return m;
  }
};

inline std::vector<unsigned char> encode(const Runtime &r) {
  Writer w;
  size_t estimate = 16 * 1024 * 1024;
  auto add = [&](const Tensor &t) {
    if (t.defined())
      estimate += t.nbytes();
  };
  for (const auto &x : r.ix)
    add(x.second);
  for (const auto &g : r.gs) {
    for (const auto &x : g.ix)
      add(x.second);
    for (const auto &l : g.links)
      add(l.dst);
  }
  for (const auto &n : r.nodes)
    for (const auto &c : n.children)
      add(c.second);
  w.bytes.reserve(std::min(estimate, size_t(64 * 1024 * 1024)));
  for (int64_t v :
       {MAGIC, int64_t(PORTER_ABI_VERSION), int64_t(r.N), int64_t(r.P), int64_t(r.gs.size()),
        int64_t(r.nodes.size()), int64_t(r.root_group), int64_t(r.root_batch),
        int64_t(r.root_node)})
    w.scalar<int64_t>(v);
  w.map(r.ix);
  w.scalar<int64_t>(int64_t(r.score_nodes_host.size()));
  for (auto v : r.score_nodes_host)
    w.scalar<int64_t>(v);
  for (const auto &g : r.gs) {
    for (int64_t v : {int64_t(g.b), int64_t(g.e), int64_t(g.c), int64_t(g.depth), int64_t(g.block)})
      w.scalar<int64_t>(v);
    w.map(g.ix);
    w.scalar<int64_t>(int64_t(g.links.size()));
    for (const auto &l : g.links) {
      w.scalar<int64_t>(l.child);
      w.tensor(l.dst);
    }
  }
  for (const auto &n : r.nodes) {
    for (int64_t v :
         {int64_t(n.group), int64_t(n.batch), int64_t(n.parent), int64_t(n.ne), int64_t(n.nc)})
      w.scalar<int64_t>(v);
    w.scalar<int64_t>(int64_t(n.children.size()));
    for (const auto &c : n.children) {
      w.scalar<int64_t>(c.first);
      w.tensor(c.second);
    }
  }
  return w.bytes;
}

inline void decode(Runtime &r, const void *blob, int64_t size) {
  Reader q{static_cast<const unsigned char *>(blob), size, 0, Tensor()};
  if (q.scalar<int64_t>() != MAGIC || q.scalar<int64_t>() != PORTER_ABI_VERSION ||
      q.scalar<int64_t>() != r.N || q.scalar<int64_t>() != r.P ||
      q.scalar<int64_t>() != int64_t(r.gs.size()) ||
      q.scalar<int64_t>() != int64_t(r.nodes.size()))
    throw std::runtime_error("native symbolic cache contract mismatch");
  const int root_group = int(q.scalar<int64_t>());
  const int root_batch = int(q.scalar<int64_t>());
  const int root_node = int(q.scalar<int64_t>());
  if (root_group < 0 || root_group >= int(r.gs.size()) || root_node < 0 ||
      root_node >= int(r.nodes.size()) || root_batch < 0)
    throw std::runtime_error("invalid symbolic root");
  r.symbolic_pool = at::from_blob(const_cast<void *>(blob), {size}, at::kByte).to(at::kCUDA);
  q.pool = r.symbolic_pool;
  r.ix = q.map();
  const int64_t score_count = q.count(int64_t(r.nodes.size()));
  r.score_nodes_host.resize(size_t(score_count));
  for (auto &v : r.score_nodes_host)
    v = q.scalar<int64_t>();
  for (auto &g : r.gs) {
    g.b = int(q.scalar<int64_t>());
    g.e = int(q.scalar<int64_t>());
    g.c = int(q.scalar<int64_t>());
    g.depth = int(q.scalar<int64_t>());
    g.block = int(q.scalar<int64_t>());
    if (g.b <= 0 || g.e <= 0 || g.c <= 0 || g.depth < 0 || g.block <= 0 || g.e > r.N ||
        g.c > r.N || g.b > int(r.nodes.size()))
      throw std::runtime_error("invalid cached group dimensions");
    g.ix = q.map();
    const int64_t count = q.count(int64_t(r.gs.size()));
    g.links.clear();
    for (int64_t i = 0; i < count; ++i) {
      const int64_t child = q.scalar<int64_t>();
      if (child < 0 || child >= int64_t(r.gs.size()))
        throw std::runtime_error("invalid cached group child");
      g.links.push_back({int(child), q.tensor()});
    }
  }
  for (auto &n : r.nodes) {
    n.group = int(q.scalar<int64_t>());
    n.batch = int(q.scalar<int64_t>());
    n.parent = int(q.scalar<int64_t>());
    n.ne = int(q.scalar<int64_t>());
    n.nc = int(q.scalar<int64_t>());
    if (n.group < 0 || n.group >= int(r.gs.size()) || n.batch < 0 || n.batch >= r.gs[n.group].b ||
        n.parent < -1 || n.parent >= int(r.nodes.size()) || n.ne < 0 || n.nc < 0)
      throw std::runtime_error("invalid cached node metadata");
    const int64_t count = q.count(int64_t(r.nodes.size()));
    n.children.clear();
    for (int64_t j = 0; j < count; ++j) {
      const int64_t child = q.scalar<int64_t>();
      if (child < 0 || child >= int64_t(r.nodes.size()))
        throw std::runtime_error("invalid cached node child");
      n.children.push_back({int(child), q.tensor()});
    }
  }
  if (q.at != size || root_batch >= r.gs[root_group].b)
    throw std::runtime_error("invalid symbolic cache extent/root");
  r.root_group = root_group;
  r.root_batch = root_batch;
  r.root_node = root_node;
}

} // namespace porter_symbolic
