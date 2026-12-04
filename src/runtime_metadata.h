#pragma once

// Host-only symbolic validation and ancestor-closed risk scheduling.
// Has no CUDA or LibTorch dependency.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace porter {
namespace detail {

class HostRiskSchedule {
public:
  void configure(const std::vector<int> &parents, const std::vector<int> &groups,
                 const std::vector<int64_t> &score_nodes, int group_count) {
    const int n = static_cast<int>(parents.size());
    if (n == 0 || group_count <= 0 || groups.size() != parents.size() ||
        score_nodes.size() != parents.size())
      throw std::invalid_argument("invalid risk schedule dimensions");
    std::vector<bool> seen(n, false);
    for (int i = 0; i < n; ++i) {
      if (parents[i] < -1 || parents[i] >= n || parents[i] == i || groups[i] < 0 ||
          groups[i] >= group_count)
        throw std::invalid_argument("invalid node parent/group");
      const auto id = score_nodes[i];
      if (id < 0 || id >= n || seen[id])
        throw std::invalid_argument("score-node map is not a permutation");
      seen[id] = true;
    }
    // Verify the parent links form an acyclic forest before any traversal.
    std::vector<unsigned char> color(n, 0);
    for (int i = 0; i < n; ++i) {
      int j = i;
      while (j >= 0 && color[j] == 0) {
        color[j] = 1;
        j = parents[j];
      }
      if (j >= 0 && color[j] == 1)
        throw std::invalid_argument("cyclic elimination-tree parent metadata");
      j = i;
      while (j >= 0 && color[j] == 1) {
        color[j] = 2;
        j = parents[j];
      }
    }
    parents_ = parents;
    groups_ = groups;
    score_nodes_ = score_nodes;
    marked_.assign(n, false);
    active_.assign(group_count, {});
  }

  void clear() {
    std::fill(marked_.begin(), marked_.end(), false);
    for (auto &ids : active_)
      ids.clear();
  }

  // Mark every node whose transfer norm exceeds threshold together with all of
  // its ancestors up to the root so reverse propagation stays exact along
  // near-resonant subtrees.
  void update(const double *scores, std::size_t count, double threshold) {
    if (!scores || count != parents_.size() || !std::isfinite(threshold) || threshold < 0.0)
      throw std::invalid_argument("invalid risk scores/threshold");
    clear();
    for (std::size_t i = 0; i < count; ++i) {
      if (!std::isfinite(scores[i]))
        throw std::runtime_error("nonfinite risk score");
      if (scores[i] > threshold) {
        int id = static_cast<int>(score_nodes_[i]);
        while (id >= 0 && !marked_[id]) {
          marked_[id] = true;
          id = parents_[id];
        }
      }
    }
    // Group-local active lists preserve ascending node order.
    for (std::size_t id = 0; id < marked_.size(); ++id)
      if (marked_[id])
        active_[groups_[id]].push_back(static_cast<int>(id));
  }

  bool marked(int id) const {
    return marked_.at(id);
  }
  const std::vector<int> &active(int group) const {
    return active_.at(group);
  }

private:
  std::vector<int> parents_, groups_;
  std::vector<int64_t> score_nodes_;
  std::vector<bool> marked_;
  std::vector<std::vector<int>> active_;
};

} // namespace detail
} // namespace porter
