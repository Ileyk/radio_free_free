#pragma once

#include "quadrature.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace rff {
namespace transverse {

struct Key {
  std::size_t root = 0;
  std::uint64_t path = 0;
  unsigned level = 0;
  unsigned probe = 0;

  bool operator<(const Key& other) const {
    return std::tie(root, level, path, probe) <
           std::tie(other.root, other.level, other.path, other.probe);
  }
};

class ConvergenceFailure : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct Cell {
  Key key;
  double u_min = 0.0;
  double u_max = 0.0;
  double v_min = 0.0;
  double v_max = 0.0;
  double area = 0.0;
  std::vector<long double> coarse;
  std::vector<long double> fine;
  std::vector<long double> error;
};

struct RayRequest {
  Key key;
  double u;
  double v;
  double area;
};

struct Totals {
  std::vector<long double> spectrum;
  std::vector<long double> error;
  std::vector<long double> budget;
  bool converged = false;
};

using Evaluator = std::function<std::vector<std::vector<double>>(
    const std::vector<RayRequest>&)>;
using MandatoryRefinement = std::function<bool(const Cell&)>;

class Quadtree {
 public:
  Quadtree(std::size_t nx, std::size_t ny, double u_min, double u_max,
           double v_min, double v_max, double length_scale_cm,
           std::size_t frequency_count, unsigned maximum_depth,
           std::size_t maximum_rays, std::size_t batch_size,
           double safety_factor, Evaluator evaluator)
      : frequency_count_(frequency_count), maximum_depth_(maximum_depth),
        maximum_rays_(maximum_rays), batch_size_(batch_size),
        safety_factor_(safety_factor), evaluator_(std::move(evaluator)) {
    if (nx == 0 || ny == 0 ||
        !(u_min < u_max) || !(v_min < v_max) ||
        !(length_scale_cm > 0.0) || !std::isfinite(length_scale_cm) ||
        frequency_count == 0 || maximum_depth == 0 || maximum_depth > 30 ||
        maximum_rays == 0 || batch_size == 0 || !(safety_factor >= 1.0) ||
        !std::isfinite(safety_factor) || !evaluator_) {
      throw std::invalid_argument("invalid transverse quadtree configuration");
    }
    if (nx > maximum_rays / ny || nx * ny > maximum_rays / 5) {
      throw ConvergenceFailure("transverse maximum ray count exceeded");
    }
    const long double scale = static_cast<long double>(length_scale_cm) *
                              length_scale_cm;
    for (std::size_t i = 0; i < nx; ++i) {
      for (std::size_t j = 0; j < ny; ++j) {
        const double a = u_min + (u_max - u_min) * (static_cast<double>(i) / nx);
        const double b = i + 1 == nx ? u_max :
            u_min + (u_max - u_min) * (static_cast<double>(i + 1) / nx);
        const double c = v_min + (v_max - v_min) * (static_cast<double>(j) / ny);
        const double d = j + 1 == ny ? v_max :
            v_min + (v_max - v_min) * (static_cast<double>(j + 1) / ny);
        const long double area = static_cast<long double>(b - a) * (d - c) * scale;
        const double physical_area = static_cast<double>(area);
        if (!(physical_area > 0.0) || !std::isfinite(physical_area)) {
          throw std::runtime_error("invalid transverse cell area");
        }
        leaves_.push_back({{i * ny + j, 0, 0}, a, b, c, d, physical_area,
                           {}, {}, {}});
      }
    }
    sample_cells(leaves_);
    reassess();
  }

  const std::vector<Cell>& leaves() const { return leaves_; }
  std::size_t unique_rays() const { return rays_.size(); }
  std::size_t cache_hits() const { return cache_hits_; }
  std::size_t refinement_batches() const { return refinement_batches_; }

  std::vector<RayRequest> coarse_rays() const {
    std::vector<RayRequest> requests;
    requests.reserve(leaves_.size());
    for (const Cell& cell : leaves_) requests.push_back(request(cell));
    return requests;
  }

  std::vector<RayRequest> fine_rays() const {
    std::vector<RayRequest> requests;
    requests.reserve(leaves_.size() * 4);
    for (const Cell& cell : leaves_) {
      for (const Cell& child : children(cell)) requests.push_back(request(child));
    }
    return requests;
  }

  std::vector<Cell> effective_cells() const {
    std::vector<Cell> cells;
    cells.reserve(leaves_.size() * 4);
    for (const Cell& cell : leaves_) {
      const auto descendants = children(cell);
      cells.insert(cells.end(), descendants.begin(), descendants.end());
    }
    return cells;
  }

  std::vector<RayRequest> shifted_rays() {
    std::vector<RayRequest> requests;
    for (const Cell& cell : effective_cells()) {
      if (cell.key.level + 1 > maximum_depth_) {
        throw ConvergenceFailure(
            "transverse maximum depth prevents shifted verification");
      }
      const auto centre = request(cell);
      const double du = (cell.u_max - cell.u_min) / (2 * std::sqrt(3.0));
      const double dv = (cell.v_max - cell.v_min) / (2 * std::sqrt(3.0));
      const double orientation =
          ((cell.key.root ^ cell.key.path ^ (cell.key.path >> 1)) & 1) ? -1 : 1;
      for (unsigned probe = 1; probe <= 2; ++probe) {
        const double sign = probe == 1 ? -1 : 1;
        Key key = cell.key;
        key.probe = probe;
        const double u = centre.u + sign * du;
        const double v = centre.v + sign * orientation * dv;
        if (u == centre.u || v == centre.v || !(cell.area / 2 > 0)) {
          throw ConvergenceFailure(
              "transverse shifted verification exceeds numerical precision");
        }
        requests.push_back({key, u, v, cell.area / 2});
      }
    }
    sample_requests(requests);
    return requests;
  }

  const std::vector<double>& intensity(const Key& key) const {
    return rays_.at(key);
  }

  void update(const std::vector<RayRequest>& requests,
              const std::vector<std::vector<double>>& intensities) {
    if (requests.size() != intensities.size()) {
      throw std::runtime_error("transverse validation ray count mismatch");
    }
    for (std::size_t i = 0; i < requests.size(); ++i) {
      validate_intensity(intensities[i]);
      rays_.at(requests[i].key) = intensities[i];
    }
    reassess();
  }

  Totals totals(double relative_tolerance, double absolute_tolerance) const {
    if (!std::isfinite(relative_tolerance) || relative_tolerance < 0.0 ||
        !std::isfinite(absolute_tolerance) || absolute_tolerance < 0.0) {
      throw std::invalid_argument("invalid transverse error tolerance");
    }
    Totals result;
    result.spectrum.resize(frequency_count_);
    result.error.resize(frequency_count_);
    result.budget.resize(frequency_count_);
    result.converged = true;
    for (std::size_t f = 0; f < frequency_count_; ++f) {
      CompensatedSum spectrum, error;
      for (const Cell& cell : leaves_) {
        spectrum.add(cell.fine[f]);
        error.add(cell.error[f]);
      }
      result.spectrum[f] = spectrum.value();
      result.error[f] = error.value();
      result.budget[f] = absolute_tolerance +
                         relative_tolerance * result.spectrum[f];
      if (!std::isfinite(result.spectrum[f]) || !std::isfinite(result.error[f]) ||
          !std::isfinite(result.budget[f])) {
        throw std::runtime_error("non-finite transverse quadrature");
      }
      if (result.error[f] > result.budget[f]) result.converged = false;
    }
    return result;
  }

  void refine(const std::vector<std::size_t>& indices) {
    std::vector<bool> selected(leaves_.size(), false);
    for (const auto index : indices) {
      if (index >= leaves_.size() || selected[index]) {
        throw std::invalid_argument("invalid transverse refinement selection");
      }
      if (leaves_[index].key.level + 2 > maximum_depth_) {
        throw ConvergenceFailure("transverse maximum depth prevents refinement");
      }
      selected[index] = true;
    }
    if (indices.empty()) {
      throw std::runtime_error("transverse refinement selected no cells");
    }
    std::vector<Cell> next;
    next.reserve(leaves_.size() + indices.size() * 3);
    for (std::size_t i = 0; i < leaves_.size(); ++i) {
      if (selected[i]) {
        const auto descendants = children(leaves_[i]);
        next.insert(next.end(), descendants.begin(), descendants.end());
      } else {
        next.push_back(leaves_[i]);
      }
    }
    sample_cells(next);
    reassess(next);
    leaves_.swap(next);
    ++refinement_batches_;
  }

  std::vector<std::size_t> select(
      const Totals& totals, unsigned minimum_depth,
      const MandatoryRefinement& mandatory = {}) const {
    struct Ranked {
      std::size_t index;
      bool required;
      long double priority;
    };
    std::vector<Ranked> ranked;
    for (std::size_t i = 0; i < leaves_.size(); ++i) {
      const Cell& cell = leaves_[i];
      const bool required = cell.key.level + 1 < minimum_depth ||
                            (mandatory && mandatory(cell));
      if (cell.key.level + 2 > maximum_depth_) {
        if (required) {
          throw ConvergenceFailure(
              "transverse maximum depth prevents mandatory refinement");
        }
        continue;
      }
      long double priority = 0.0L;
      for (std::size_t f = 0; f < frequency_count_; ++f) {
        if (totals.error[f] <= totals.budget[f]) continue;
        const long double score = totals.budget[f] > 0.0L
            ? cell.error[f] / totals.budget[f]
            : (cell.error[f] > 0.0L
                   ? std::numeric_limits<long double>::infinity() : 0.0L);
        priority = std::max(priority, score);
      }
      if (required || priority > 0.0L) ranked.push_back({i, required, priority});
    }
    std::stable_sort(ranked.begin(), ranked.end(),
                     [](const Ranked& a, const Ranked& b) {
      if (a.required != b.required) return a.required;
      return a.priority > b.priority;
    });
    std::vector<std::size_t> result;
    const std::size_t count = std::min(batch_size_, ranked.size());
    for (std::size_t i = 0; i < count; ++i) result.push_back(ranked[i].index);
    return result;
  }

 private:
  static RayRequest request(const Cell& cell) {
    return {cell.key, cell.u_min + (cell.u_max - cell.u_min) * 0.5,
            cell.v_min + (cell.v_max - cell.v_min) * 0.5, cell.area};
  }

  static std::array<Cell, 4> children(const Cell& cell) {
    const double u = cell.u_min + (cell.u_max - cell.u_min) * 0.5;
    const double v = cell.v_min + (cell.v_max - cell.v_min) * 0.5;
    if (!(u > cell.u_min && u < cell.u_max &&
          v > cell.v_min && v < cell.v_max && cell.area / 4.0 > 0.0)) {
      throw std::runtime_error("transverse subdivision exceeds numerical precision");
    }
    std::array<Cell, 4> result;
    for (unsigned i = 0; i < 4; ++i) {
      result[i] = {{cell.key.root, (cell.key.path << 2) | i, cell.key.level + 1},
                   (i & 2) ? u : cell.u_min, (i & 2) ? cell.u_max : u,
                   (i & 1) ? v : cell.v_min, (i & 1) ? cell.v_max : v,
                   cell.area / 4.0, {}, {}, {}};
    }
    return result;
  }

  void validate_intensity(const std::vector<double>& values) const {
    if (values.size() != frequency_count_) {
      throw std::runtime_error("transverse ray frequency count mismatch");
    }
    for (const double value : values) {
      if (!std::isfinite(value) || value < 0.0) {
        throw std::runtime_error("invalid transverse ray intensity");
      }
    }
  }

  void sample_cells(const std::vector<Cell>& cells) {
    std::vector<RayRequest> requests;
    requests.reserve(cells.size() * 5);
    for (const Cell& cell : cells) {
      requests.push_back(request(cell));
      for (const Cell& child : children(cell)) requests.push_back(request(child));
    }
    sample_requests(requests);
  }

  void sample_requests(const std::vector<RayRequest>& requests) {
    std::map<Key, RayRequest> missing;
    for (const RayRequest& ray : requests) {
      if (rays_.count(ray.key)) {
        ++cache_hits_;
      } else {
        missing.emplace(ray.key, ray);
      }
    }
    if (missing.size() > maximum_rays_ - std::min(maximum_rays_, rays_.size())) {
      throw ConvergenceFailure("transverse maximum ray count exceeded");
    }
    auto it = missing.begin();
    while (it != missing.end()) {
      std::vector<RayRequest> batch;
      batch.reserve(std::min(batch_size_, missing.size()));
      while (it != missing.end() && batch.size() < batch_size_) {
        batch.push_back(it->second);
        ++it;
      }
      const auto values = evaluator_(batch);
      if (values.size() != batch.size()) {
        throw std::runtime_error("transverse evaluator returned wrong ray count");
      }
      for (std::size_t i = 0; i < batch.size(); ++i) {
        validate_intensity(values[i]);
        rays_.emplace(batch[i].key, values[i]);
      }
    }
  }

  void reassess() {
    reassess(leaves_);
  }

  void reassess(std::vector<Cell>& cells) {
    for (Cell& cell : cells) {
      cell.coarse.resize(frequency_count_);
      cell.fine.resize(frequency_count_);
      cell.error.resize(frequency_count_);
      const auto descendants = children(cell);
      for (std::size_t f = 0; f < frequency_count_; ++f) {
        cell.coarse[f] = weighted_intensity(cell.area, rays_.at(cell.key)[f]);
        CompensatedSum fine;
        for (const Cell& child : descendants) {
          fine.add(weighted_intensity(child.area, rays_.at(child.key)[f]));
        }
        cell.fine[f] = fine.value();
        cell.error[f] = safety_factor_ * std::abs(cell.fine[f] - cell.coarse[f]);
      }
    }
  }

  std::size_t frequency_count_;
  unsigned maximum_depth_;
  std::size_t maximum_rays_;
  std::size_t batch_size_;
  double safety_factor_;
  Evaluator evaluator_;
  std::vector<Cell> leaves_;
  std::map<Key, std::vector<double>> rays_;
  std::size_t cache_hits_ = 0;
  std::size_t refinement_batches_ = 0;
};

}  // namespace transverse
}  // namespace rff
