#include "../src/transverse_quadtree.hpp"

#include <cmath>
#include <set>
#include <stdexcept>
#include <vector>

namespace {
using namespace rff::transverse;

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void test_constant_and_reuse() {
  std::size_t evaluated = 0;
  Quadtree tree(2, 3, -1, 2, -2, 2, 2, 2, 8, 1000, 3, 1,
                [&](const std::vector<RayRequest>& rays) {
    require(rays.size() <= 3, "ray batch exceeds configured size");
    evaluated += rays.size();
    return std::vector<std::vector<double>>(rays.size(), {3.0, 0.0});
  });
  require(tree.unique_rays() == 30 && evaluated == 30,
          "root quadrature requests incorrect number of rays");
  auto totals = tree.totals(0, 0);
  require(totals.converged && totals.spectrum[0] == 144.0L &&
              totals.spectrum[1] == 0.0L && totals.error[0] == 0.0L,
          "constant quadrature or zero spectrum is incorrect");
  tree.refine({0});
  require(tree.unique_rays() == 46 && evaluated == 46,
          "child centre rays were not reused");
  require(tree.cache_hits() > 0, "ray cache reuse was not counted");
  totals = tree.totals(0, 0);
  require(totals.spectrum[0] == 144.0L && totals.converged,
          "refinement did not conserve area");
  long double area = 0;
  for (const auto& ray : tree.fine_rays()) area += ray.area;
  require(area == 48.0L, "fine-ray weights do not cover the screen");
}

void test_absolute_local_errors() {
  Quadtree tree(2, 1, -1, 1, -1, 1, 1, 1, 8, 10000, 16, 1,
                [](const std::vector<RayRequest>& rays) {
    std::vector<std::vector<double>> values;
    for (const auto& ray : rays) values.push_back({2 + ray.u * ray.u * ray.u});
    return values;
  });
  const auto totals = tree.totals(0, 0);
  require(totals.spectrum[0] == 8.0L && totals.error[0] == 0.375L &&
              !totals.converged,
          "signed local differences were incorrectly cancelled");
  const auto selected = tree.select(totals, 0);
  require(!selected.empty(), "zero-budget positive error was not selected");
}

void test_failed_partial_refinement_preserves_totals() {
  Quadtree tree(2, 1, -1, 1, -1, 1, 1, 2, 8, 25, 16, 1,
                [](const std::vector<RayRequest>& rays) {
    std::vector<std::vector<double>> values;
    for (const auto& ray : rays) {
      values.push_back({2 + ray.u * ray.u, 1 + ray.v * ray.v});
    }
    return values;
  });
  const auto before = tree.totals(0.01, 0);
  bool failed = false;
  try {
    tree.refine({0});
  } catch (const ConvergenceFailure&) {
    failed = true;
  }
  require(failed, "partial refinement did not exceed maximum ray count");
  const auto after = tree.totals(0.01, 0);
  require(tree.leaves().size() == 2 && tree.refinement_batches() == 0,
          "failed refinement changed the partition");
  for (std::size_t f = 0; f < before.spectrum.size(); ++f) {
    require(std::isfinite(after.spectrum[f]) && std::isfinite(after.error[f]) &&
                std::isfinite(after.budget[f]) &&
                before.spectrum[f] == after.spectrum[f] &&
                before.error[f] == after.error[f] &&
                before.budget[f] == after.budget[f],
            "failed partial refinement changed quadrature totals");
  }
  require(before.converged == after.converged, "convergence status changed");
}

void test_gaussians_and_limits() {
  Quadtree tree(2, 3, -1, 1, -1.5, 1.5, 1, 2, 12, 200000, 32, 1,
                [](const std::vector<RayRequest>& rays) {
    std::vector<std::vector<double>> values;
    for (const auto& ray : rays) {
      values.push_back({std::exp(-ray.u * ray.u - ray.v * ray.v),
                        std::exp(-(ray.u - 0.4) * (ray.u - 0.4) -
                                 (ray.v + 0.3) * (ray.v + 0.3))});
    }

    return values;
  });
  while (true) {
    const auto totals = tree.totals(1e-4, 0);
    if (totals.converged) break;
    tree.refine(tree.select(totals, 0));
  }
  const auto totals = tree.totals(1e-4, 0);
  const double exact = std::acos(-1.0) * std::erf(1.0) * std::erf(1.5);
  require(std::abs(totals.spectrum[0] / exact - 1.0L) < 1e-4,
          "Gaussian integral failed to converge");

  bool failed = false;
  try {
    Quadtree limited(1, 1, -1, 1, -1, 1, 1, 1, 1, 5, 8, 1,
                     [](const std::vector<RayRequest>& rays) {
      return std::vector<std::vector<double>>(rays.size(), {1.0});
    });
    limited.refine({0});
  } catch (const std::runtime_error&) {
    failed = true;
  }
  require(failed, "maximum depth did not prevent verification refinement");

  failed = false;
  try {
    Quadtree limited(1, 1, -1, 1, -1, 1, 1, 1, 4, 20, 8, 1,
                     [](const std::vector<RayRequest>& rays) {
      return std::vector<std::vector<double>>(rays.size(), {1.0});
    });
    limited.refine({0});
  } catch (const std::runtime_error&) {
    failed = true;
  }
  require(failed, "maximum ray count did not prevent verification refinement");
}
void test_symmetric_alternative() {
  const auto evaluate = [](const std::vector<RayRequest>& rays) {
    std::vector<std::vector<double>> values;
    for (const auto& ray : rays) {
      values.push_back({2, 5 + ray.u + 0.3 * ray.v,
                        3 + ray.u * ray.u + ray.v * ray.v});
    }
    return values;
  };
  Quadtree tree(2, 3, -1, 2, -2, 2, 2, 3, 8, 100000, 32, 1, evaluate);
  tree.refine({0});
  const auto midpoints = tree.fine_rays();
  const auto alternatives = tree.shifted_rays();
  require(alternatives.size() == 2 * midpoints.size(),
          "alternative quadrature must have two rays per cell");
  std::set<Key> keys;
  for (const auto& ray : midpoints) keys.insert(ray.key);
  long double area = 0;
  long double quadratic_error = 0;
  bool positive_diagonal = false, negative_diagonal = false;
  for (std::size_t i = 0; i < midpoints.size(); ++i) {
    const auto& midpoint = midpoints[i];
    const auto& a = alternatives[2*i];
    const auto& b = alternatives[2*i+1];
    require(keys.insert(a.key).second && keys.insert(b.key).second,
            "alternative ray identifiers collide");
    require(std::abs(a.u + b.u - 2 * midpoint.u) < 1e-14 &&
                std::abs(a.v + b.v - 2 * midpoint.v) < 1e-14,
            "alternative probes are not symmetric");
    positive_diagonal |= (a.u - midpoint.u) * (a.v - midpoint.v) > 0;
    negative_diagonal |= (a.u - midpoint.u) * (a.v - midpoint.v) < 0;
    area += a.area + b.area;
    for (std::size_t f = 0; f < 2; ++f) {
      const long double alternative = a.area * tree.intensity(a.key)[f] +
                                      b.area * tree.intensity(b.key)[f];
      const long double midpoint_value = midpoint.area * tree.intensity(midpoint.key)[f];
      require(std::abs(alternative - midpoint_value) < 1e-12L,
              "constant or linear alternative quadrature is not exact");
    }
    quadratic_error += std::abs(
        a.area * tree.intensity(a.key)[2] + b.area * tree.intensity(b.key)[2] -
        midpoint.area * tree.intensity(midpoint.key)[2]);
  }
  require(area == 48, "alternative weights do not cover the screen");
  require(positive_diagonal && negative_diagonal,
          "alternative probe diagonals did not alternate");
  const auto repeated = tree.shifted_rays();
  for (std::size_t i = 0; i < alternatives.size(); ++i) {
    require(alternatives[i].u == repeated[i].u && alternatives[i].v == repeated[i].v &&
                !(alternatives[i].key < repeated[i].key) &&
                !(repeated[i].key < alternatives[i].key),
            "alternative sampling is not deterministic");
  }
  std::vector<std::size_t> all(tree.leaves().size());
  for (std::size_t i = 0; i < all.size(); ++i) all[i] = i;
  tree.refine(all);
  const auto fine_midpoints = tree.fine_rays();
  const auto fine_alternatives = tree.shifted_rays();
  long double fine_error = 0;
  for (std::size_t i = 0; i < fine_midpoints.size(); ++i) {
    const auto& a = fine_alternatives[2*i];
    const auto& b = fine_alternatives[2*i+1];
    const auto& midpoint = fine_midpoints[i];
    fine_error += std::abs(
        a.area * tree.intensity(a.key)[2] + b.area * tree.intensity(b.key)[2] -
        midpoint.area * tree.intensity(midpoint.key)[2]);
  }
  require(std::abs(fine_error / quadratic_error - 0.25L) < 1e-12L,
          "alternative discrepancy did not decrease at second order");

  bool failed = false;
  try {
    Quadtree limited(1, 1, -1, 1, -1, 1, 1, 1, 4, 12, 16, 1,
                     [](const std::vector<RayRequest>& rays) {
      return std::vector<std::vector<double>>(rays.size(), {1});
    });
    limited.shifted_rays();
  } catch (const ConvergenceFailure&) {
    failed = true;
  }
  require(failed, "alternative probes bypassed the ray-count safeguard");
}
}  // namespace

int main() {
  test_constant_and_reuse();
  test_absolute_local_errors();
  test_failed_partial_refinement_preserves_totals();
  test_gaussians_and_limits();
  test_symmetric_alternative();
}
