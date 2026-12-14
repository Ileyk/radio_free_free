#pragma once

#include <cmath>
#include <stdexcept>

namespace rff {

struct CompensatedSum {
  long double sum = 0.0L;
  long double correction = 0.0L;

  void add(long double value) {
    const long double next = sum + value;
    correction += std::abs(sum) >= std::abs(value)
        ? (sum - next) + value : (value - next) + sum;
    sum = next;
  }

  long double value() const { return sum + correction; }
};

inline long double weighted_intensity(double weight, double intensity) {
  if (!std::isfinite(intensity) || intensity < 0.0) {
    throw std::runtime_error("invalid weighted intensity");
  }
  const long double product = static_cast<long double>(weight) * intensity;
  if (!std::isfinite(product) ||
      (weight > 0.0 && intensity > 0.0 && product == 0.0L)) {
    throw std::runtime_error("weighted intensity is outside the available range");
  }
  return product;
}

}  // namespace rff
