#include "../src/transverse_quadtree.hpp"

#include <cmath>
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
}  // namespace

int main() {
  test_constant_and_reuse();
  test_absolute_local_errors();
  test_gaussians_and_limits();
}
