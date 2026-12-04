// Per-factor local pivot/finiteness diagnostics and host risk-closure update.
#include "runtime_decl.h"

namespace porter {

inline void Runtime::checks(int64_t *out) {
  factor_checked = false;
  if (!out || !factor_ready)
    throw std::runtime_error("checks require a completed factor and output buffer");
  const int64_t nn = int64_t(nodes.size());
  auto q = at::stack({diagnostics.slice(0, 0, nn + 1).ne(0).any().to(at::kLong),
                      at::logical_not(at::isfinite(diagnostics)).any().to(at::kLong),
                      diagnostics.slice(0, nn + 1, nn + 1 + nn).gt(threshold).sum()})
               .cpu();
  std::copy(q.data_ptr<int64_t>(), q.data_ptr<int64_t>() + 3, out);
  if (out[0] || out[1]) {
    risk_schedule.clear();
    throw std::runtime_error("numeric factor certificate failed (pivot_fail=" +
                             std::to_string(out[0]) + ", nonfinite_fail=" +
                             std::to_string(out[1]) + ")");
  }
  if (out[2] == 0) {
    // All-safe state: avoid copying per-node scores to host.
    risk_schedule.clear();
  } else {
    auto scores = diagnostics.slice(0, nn + 1, nn + 1 + nn).cpu();
    risk_schedule.update(scores.data_ptr<double>(), size_t(nn), threshold);
  }
  factor_checked = true;
}

} // namespace porter
