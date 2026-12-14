#include <Kokkos_Core.hpp>
#include <Python.h>
#include "longitudinal_profiler.hpp"
#include "quadrature.hpp"
#include "transverse_quadtree.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr std::array<char, 8> kMagic{{'R', 'F', 'F', 'L', 'O', 'W', '3', '\0'}};
constexpr std::array<char, 8> kPreviousMagic{{'R', 'F', 'F', 'L', 'O', 'W', '2', '\0'}};
constexpr std::array<char, 8> kLegacyMagic{{'R', 'F', 'F', 'L', 'O', 'W', '1', '\0'}};
constexpr std::size_t kFieldCount = 5;
constexpr std::size_t kPreviousFieldCount = 4;
constexpr std::size_t kLegacyFieldCount = 5;
constexpr double kPi = 3.14159265358979323846;
constexpr double kPlanck = 6.62607015e-27;
constexpr double kBoltzmann = 1.380649e-16;
constexpr double kLightSpeed = 2.99792458e10;
constexpr double kFreeFreeCoefficient = 3.692e8;
constexpr double kSolarRadiusCm = 6.957e10;
constexpr double kSqrtThreeOverPi = 1.7320508075688772935 / kPi;
constexpr std::size_t kAdaptiveSegmentFieldCount = 7;
constexpr std::size_t kMaximumAdaptiveSegmentsPerRay = 262144;
constexpr int kMaximumAdaptiveDepth = 20;
using FieldView = Kokkos::View<double****, Kokkos::LayoutRight>;
using HostFieldView =
    Kokkos::View<double****, Kokkos::LayoutRight, Kokkos::HostSpace>;
using RaySampleView = Kokkos::View<double****, Kokkos::LayoutRight>;
using AdaptiveSegmentView = Kokkos::View<double**, Kokkos::LayoutRight>;
using RayOffsetView = Kokkos::View<std::size_t*>;
using StopLocationView = Kokkos::View<double*>;

KOKKOS_INLINE_FUNCTION
double free_free_gaunt_factor(const double temperature,
                              const double frequency,
                              const double ionic_charge) {
  const double log_argument =
      Kokkos::log(ionic_charge) + Kokkos::log(frequency / 1.0e9) -
      1.5 * Kokkos::log(temperature / 1.0e4);
  const double exponent = 5.960 - kSqrtThreeOverPi * log_argument;
  if (exponent > 1.0) {
    return exponent + Kokkos::log(1.0 + Kokkos::exp(1.0 - exponent));
  }
  return 1.0 + Kokkos::log(1.0 + Kokkos::exp(exponent - 1.0));
}

KOKKOS_INLINE_FUNCTION
double one_minus_exp_negative(const double value) {
  if (value < 1.0e-5) {
    return value * (1.0 - value * (0.5 - value / 6.0));
  }
  return 1.0 - Kokkos::exp(-value);
}

KOKKOS_INLINE_FUNCTION
double exp_minus_one(const double value) {
  if (value < 1.0e-5) {
    return value * (1.0 + value * (0.5 + value / 6.0));
  }
  return Kokkos::exp(value) - 1.0;
}

KOKKOS_INLINE_FUNCTION
double planck_source_function(const double frequency,
                              const double temperature) {
  const double x_nu = kPlanck * frequency / (kBoltzmann * temperature);
  const double planck_exponent =
      x_nu < 700.0 ? exp_minus_one(x_nu) : Kokkos::exp(700.0);
  return (2.0 * kPlanck * frequency * frequency * frequency /
          (kLightSpeed * kLightSpeed)) /
         planck_exponent;
}

struct Options {
  std::string input;
  std::string output;
  std::string mode = "spectrum";
  double number_density_scale = 0.0;
  double temperature_scale = 0.0;
  double length_scale_cm = 0.0;
  double frequency_min = 0.0;
  double frequency_max = 0.0;
  double relative_intensity_threshold = 1.0e-3;
  double integration_tolerance = 1.0e-3;
  std::string longitudinal_error_normalization = "pilot_image_mean";
  double longitudinal_absolute_budget_fraction = 0.1;
  double longitudinal_compression_budget_fraction = 0.1;
  std::size_t frequency_count = 64;
  std::size_t reference_frequency_count = 0;  // Unspecified until parsing ends.
  std::size_t image_nu = 128;
  std::size_t image_nv = 128;
  std::size_t ray_samples = 128;
  std::array<double, 4> image_bounds{};
  std::array<double, 2> ray_bounds{};
  double theta_deg = 0.0;
  double phi_deg = 0.0;
  bool adaptive_longitudinal = false;
  bool adaptive_transverse = false;
  double transverse_relative_tolerance = 1e-3;
  double transverse_absolute_tolerance = 0.0;
  double transverse_error_safety_factor = 1.0;
  std::size_t transverse_minimum_depth = 0;
  std::size_t transverse_maximum_depth = 12;
  std::size_t transverse_refinement_batch_size = 64;
  std::size_t transverse_maximum_rays = 2000000;
  std::size_t transverse_opaque_boundary_minimum_depth = 4;
  bool transverse_verify_convergence = true;
  bool transverse_verify_shifted_sampling = true;
  bool integration_tolerance_given = false;
  bool image_resolution_given = false;
  bool ray_samples_given = false;
  bool image_bounds_given = false;
  bool ray_bounds_given = false;
  std::string longitudinal_profile_path;
  bool longitudinal_profile_detail = false;
  bool longitudinal_profile_given = false;
  std::string parameter_file_path;
  bool disable_longitudinal_operator_cache = false;
};

struct Grid {
  std::size_t nx;
  std::size_t ny;
  std::size_t nz;
  std::array<double, 6> bounds;
  std::vector<double> fields;
  bool has_occultation = false;
};

struct GridFieldAccessor {
  const double* values;
  std::size_t ny;
  std::size_t nz;

  KOKKOS_INLINE_FUNCTION
  double operator()(const std::size_t i, const std::size_t j,
                    const std::size_t k, const std::size_t field) const {
    return values[((i * ny + j) * nz + k) * kFieldCount + field];
  }
};

struct Vector3 {
  double x;
  double y;
  double z;
};

struct ViewGeometry {
  std::size_t nx;
  std::size_t ny;
  std::size_t nlos;
  double u_min;
  double v_min;
  double s_min;
  double du;
  double dv;
  double ds;
  Vector3 u;
  Vector3 v;
  Vector3 los;
};

struct ImageGeometry {
  std::size_t nx;
  std::size_t ny;
  double u_min;
  double v_min;
  double u_max;
  double v_max;
  double du;
  double dv;
  Vector3 u;
  Vector3 v;
  Vector3 los;
};

struct OpaqueObject {
  enum class Shape { Sphere, Cylinder };
  Shape shape;
  Vector3 center;
  double radius;
  double height = 0.0;
  Vector3 axis{};
};

struct AnalyticalModel {
  std::string filename;
  std::string module_name;
  std::string coordinates;
  std::vector<OpaqueObject> opaque_objects;
  bool owns_interpreter = false;
  PyObject* module = nullptr;
  PyObject* density = nullptr;
  PyObject* temperature = nullptr;
  PyObject* electron_per_baryon = nullptr;
  PyObject* ion_charge2_per_baryon = nullptr;
  PyObject* numpy = nullptr;
  PyObject* numpy_float64 = nullptr;

  explicit AnalyticalModel(const std::string& path);
  ~AnalyticalModel();
  AnalyticalModel(const AnalyticalModel&) = delete;
  AnalyticalModel& operator=(const AnalyticalModel&) = delete;
  void evaluate(const std::vector<Vector3>& positions,
                std::vector<double>& density_values,
                std::vector<double>& temperature_values,
                std::vector<double>& electron_values,
                std::vector<double>& ion_charge2_values,
                rff_profile::LongitudinalProfiler* profiler = nullptr,
                rff_profile::AnalyticalStage stage =
                    rff_profile::AnalyticalStage::InitialPilot) const;
};

struct FlowSample {
  double temperature = 0.0;
  double emission_measure = 0.0;
  double ionic_charge = 0.0;
  bool opaque = false;
};

std::vector<double> image_intensity_scales(
    const Grid& grid, const ViewGeometry& view, const Options& options,
    const std::vector<double>& frequencies) {
  const double dx = (grid.bounds[1] - grid.bounds[0]) / grid.nx;
  const double dy = (grid.bounds[3] - grid.bounds[2]) / grid.ny;
  const double dz = (grid.bounds[5] - grid.bounds[4]) / grid.nz;
  const double cell_volume_cm3 =
      dx * dy * dz * options.length_scale_cm * options.length_scale_cm *
      options.length_scale_cm;
  const double image_area_cm2 =
      view.nx * view.du * view.ny * view.dv * options.length_scale_cm *
      options.length_scale_cm;
  const double density_scale_squared =
      options.number_density_scale * options.number_density_scale;
  std::vector<double> scales;
  scales.reserve(frequencies.size());
  for (const double frequency : frequencies) {
    double optically_thin_flux = 0.0;
    double maximum_emitting_temperature = 0.0;
    for (std::size_t cell = 0; cell < grid.nx * grid.ny * grid.nz; ++cell) {
      const std::size_t offset = cell * kFieldCount;
      const double density_ratio = grid.fields[offset];
      const double temperature =
          options.temperature_scale * grid.fields[offset + 1];
      const double electron_abundance = grid.fields[offset + 2];
      const double ion_charge2_abundance = grid.fields[offset + 3];
      if (density_ratio <= 0.0 || temperature <= 0.0 ||
          electron_abundance <= 0.0 || ion_charge2_abundance <= 0.0) {
        continue;
      }
      const double emission_measure =
          density_scale_squared * density_ratio * density_ratio *
          electron_abundance * ion_charge2_abundance;
      maximum_emitting_temperature =
          std::max(maximum_emitting_temperature, temperature);
      const double ionic_charge =
          ion_charge2_abundance / electron_abundance;
      const double x_nu =
          kPlanck * frequency / (kBoltzmann * temperature);
      const double alpha =
          kFreeFreeCoefficient / (frequency * frequency * frequency) *
          std::sqrt(1.0 / temperature) * emission_measure *
          one_minus_exp_negative(x_nu) *
          free_free_gaunt_factor(temperature, frequency, ionic_charge);
      optically_thin_flux +=
          alpha * planck_source_function(frequency, temperature) *
          cell_volume_cm3;
    }
    const double blackbody_upper_bound =
        maximum_emitting_temperature > 0.0
            ? planck_source_function(frequency, maximum_emitting_temperature)
            : 0.0;
    const double scale = std::min(optically_thin_flux / image_area_cm2,
                                  blackbody_upper_bound);
    scales.push_back(
        scale > 0.0 && std::isfinite(scale)
            ? scale
            : std::numeric_limits<double>::min());
  }
  return scales;
}

struct AdaptiveSegment {
  double lower = 0.0;
  double upper = 0.0;
  FlowSample sample;
  int depth = 0;
};

struct SegmentOperator {
  double optical_depth = 0.0;
  double transmission = 1.0;
  double source_contribution = 0.0;
};

SegmentOperator segment_operator(
    const FlowSample& sample,
    const double frequency,
    const double length_cm,
    rff_profile::LongitudinalProfiler* profiler = nullptr,
    rff_profile::OperatorPurpose purpose =
        rff_profile::OperatorPurpose::InitialPilot,
    const bool count_request = true);

struct CachedOperatorPartition {
  struct Tracker {
    rff_profile::LongitudinalProfiler* profiler = nullptr;
    std::uint64_t live_entries = 0;
    std::uint64_t live_bytes = 0;
  };
  std::size_t frequency_count = 0;
  std::vector<SegmentOperator> values;
  std::vector<double> physical_lengths;
  std::vector<FlowSample> samples;
  std::vector<std::uint8_t> valid;
  std::uint64_t valid_entry_count = 0;
  bool enabled = true;
  Tracker* tracker = nullptr;

  CachedOperatorPartition() = default;
  CachedOperatorPartition(const CachedOperatorPartition& other)
      : frequency_count(other.frequency_count), values(other.values),
        physical_lengths(other.physical_lengths), samples(other.samples),
        valid(other.valid), valid_entry_count(other.valid_entry_count),
        enabled(other.enabled), tracker(other.tracker) {
    update_tracker(0, valid_entry_count);
    update_storage(0, storage_bytes());
  }
  CachedOperatorPartition(CachedOperatorPartition&& other) noexcept
      : frequency_count(other.frequency_count), values(std::move(other.values)),
        physical_lengths(std::move(other.physical_lengths)),
        samples(std::move(other.samples)), valid(std::move(other.valid)),
        valid_entry_count(other.valid_entry_count), enabled(other.enabled),
        tracker(other.tracker) {
    other.valid_entry_count = 0;
    other.tracker = nullptr;
  }
  CachedOperatorPartition& operator=(CachedOperatorPartition other) noexcept {
    swap(other);
    return *this;
  }
  ~CachedOperatorPartition() {
    update_tracker(valid_entry_count, 0);
    update_storage(storage_bytes(), 0);
  }

  void swap(CachedOperatorPartition& other) noexcept {
    using std::swap;
    swap(frequency_count, other.frequency_count);
    swap(values, other.values);
    swap(physical_lengths, other.physical_lengths);
    swap(samples, other.samples);
    swap(valid, other.valid);
    swap(valid_entry_count, other.valid_entry_count);
    swap(enabled, other.enabled);
    swap(tracker, other.tracker);
  }

  void update_tracker(const std::uint64_t old_count,
                      const std::uint64_t new_count) {
    if (!tracker || !tracker->profiler) return;
    tracker->live_entries -= old_count;
    tracker->live_entries += new_count;
    auto& counters = tracker->profiler->counters;
    counters.peak_operator_cache_entries =
        std::max(counters.peak_operator_cache_entries, new_count);
    counters.peak_combined_operator_cache_entries =
        std::max(counters.peak_combined_operator_cache_entries,
                 tracker->live_entries);
  }

  void attach(Tracker* new_tracker) {
    update_tracker(valid_entry_count, 0);
    update_storage(storage_bytes(), 0);
    tracker = new_tracker;
    update_tracker(0, valid_entry_count);
    update_storage(0, storage_bytes());
  }

  std::uint64_t storage_bytes() const {
    return values.capacity() * sizeof(SegmentOperator) +
           physical_lengths.capacity() * sizeof(double) +
           samples.capacity() * sizeof(FlowSample) +
           valid.capacity() * sizeof(std::uint8_t);
  }

  void update_storage(const std::uint64_t old_bytes,
                      const std::uint64_t new_bytes) {
    if (!tracker || !tracker->profiler) return;
    tracker->live_bytes -= old_bytes;
    tracker->live_bytes += new_bytes;
    auto& peak = tracker->profiler->counters.peak_combined_operator_cache_bytes;
    peak = std::max(peak, tracker->live_bytes);
  }

  void clear(const std::size_t frequencies = 0) {
    update_tracker(valid_entry_count, 0);
    frequency_count = frequencies;
    values.clear();
    physical_lengths.clear();
    samples.clear();
    valid.clear();
    valid_entry_count = 0;
  }

  void resize_replace(const std::size_t segment_count,
                      const std::size_t frequencies) {
    if (!enabled) return;
    if (frequencies == 0 || segment_count >
        std::numeric_limits<std::size_t>::max() / frequencies) {
      throw std::runtime_error(
          "operator cache segment-frequency entries overflow");
    }
    const auto old_bytes = storage_bytes();
    update_tracker(valid_entry_count, 0);
    frequency_count = frequencies;
    const std::size_t entries = segment_count * frequency_count;
    values.resize(entries);
    physical_lengths.resize(entries);
    samples.resize(entries);
    valid.assign(entries, 0);
    valid_entry_count = 0;
    update_storage(old_bytes, storage_bytes());
  }

  void resize_append(const std::size_t segment_count,
                     const std::size_t frequencies) {
    if (!enabled) return;
    if (frequencies == 0 ||
        segment_count >
            std::numeric_limits<std::size_t>::max() / frequencies) {
      throw std::runtime_error(
          "operator cache segment-frequency entries overflow");
    }
    if (frequency_count != frequencies) {
      resize_replace(segment_count, frequencies);
      return;
    }
    const std::size_t old_entries = values.size();
    const std::size_t old_segments =
        frequency_count == 0 ? 0 : old_entries / frequency_count;
    if (segment_count < old_segments) {
      resize_replace(segment_count, frequencies);
      return;
    }
    const std::size_t entries = segment_count * frequency_count;
    const auto old_bytes = storage_bytes();
    values.resize(entries);
    physical_lengths.resize(entries);
    samples.resize(entries);
    valid.resize(entries, 0);
    update_storage(old_bytes, storage_bytes());
  }

  void truncate(const std::size_t segment_count) {
    if (!enabled) return;
    const std::size_t entries = segment_count * frequency_count;
    if (entries > valid.size()) {
      throw std::runtime_error("cannot grow operator cache by truncation");
    }
    const auto old_count = valid_entry_count;
    for (std::size_t i = entries; i < valid.size(); ++i) {
      valid_entry_count -= valid[i] != 0;
    }
    update_tracker(old_count, valid_entry_count);
    values.resize(entries);
    physical_lengths.resize(entries);
    samples.resize(entries);
    valid.resize(entries);
  }

  void set(const std::vector<AdaptiveSegment>& segments,
           const std::size_t segment_index,
           const std::size_t frequency_index,
           const double length_cm,
           const SegmentOperator& operation) {
    if (!enabled) return;
    const std::size_t entry =
        segment_index * frequency_count + frequency_index;
    if (frequency_index >= frequency_count || entry >= values.size() ||
        segment_index >= segments.size()) {
      throw std::runtime_error("operator cache set index out of range");
    }
    if (valid[entry] == 0) {
      valid[entry] = 1;
      ++valid_entry_count;
      update_tracker(valid_entry_count - 1, valid_entry_count);
    }
    values[entry] = operation;
    physical_lengths[entry] = length_cm;
    samples[entry] = segments[segment_index].sample;
  }

  void copy_entry(const CachedOperatorPartition& source,
                  const std::size_t source_segment,
                  const std::size_t destination_segment,
                  const std::size_t frequency) {
    if (!enabled) return;
    const std::size_t source_entry =
        source_segment * source.frequency_count + frequency;
    const std::size_t destination_entry =
        destination_segment * frequency_count + frequency;
    if (frequency >= source.frequency_count || frequency >= frequency_count ||
        source_entry >= source.values.size() ||
        destination_entry >= values.size()) {
      throw std::runtime_error("operator cache copy index out of range");
    }
    if (source.valid[source_entry] == 0) return;
    values[destination_entry] = source.values[source_entry];
    physical_lengths[destination_entry] =
        source.physical_lengths[source_entry];
    samples[destination_entry] = source.samples[source_entry];
    if (valid[destination_entry] == 0) {
      valid[destination_entry] = 1;
      ++valid_entry_count;
      update_tracker(valid_entry_count - 1, valid_entry_count);
    }
  }

  void sort_segments(std::vector<AdaptiveSegment>& segments) {
    const auto less = [](const AdaptiveSegment& a, const AdaptiveSegment& b) {
      return a.lower < b.lower;
    };
    if (std::is_sorted(segments.begin(), segments.end(), less)) return;
    if (!enabled) {
      std::sort(segments.begin(), segments.end(), less);
      return;
    }
    std::vector<std::size_t> order(segments.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&](std::size_t a, std::size_t b) {
                return less(segments[a], segments[b]);
              });
    CachedOperatorPartition reordered;
    reordered.enabled = enabled;
    reordered.attach(tracker);
    reordered.resize_replace(segments.size(), frequency_count);
    std::vector<AdaptiveSegment> sorted;
    sorted.reserve(segments.size());
    for (std::size_t i = 0; i < order.size(); ++i) {
      sorted.push_back(segments[order[i]]);
      for (std::size_t f = 0; f < frequency_count; ++f) {
        reordered.copy_entry(*this, order[i], i, f);
      }
    }
    segments = std::move(sorted);
    *this = std::move(reordered);
  }

  bool exact_sample(const FlowSample& left,
                    const FlowSample& right) const {
    return left.temperature == right.temperature &&
           left.emission_measure == right.emission_measure &&
           left.ionic_charge == right.ionic_charge &&
           left.opaque == right.opaque;
  }

  SegmentOperator get(const std::vector<AdaptiveSegment>& segments,
                      const std::size_t segment_index,
                      const std::size_t frequency_index,
                      const std::size_t total_frequency_index,
                      const double frequency,
                      const double requested_length_cm,
                      rff_profile::OperatorPurpose purpose,
                      rff_profile::LongitudinalProfiler* profiler);

};

struct AdaptiveContext {
  double ray_intensity = 0.0;
  double ray_error_scale = 0.0;
  double incoming_intensity = 0.0;
  double foreground_transmission = 1.0;
  double pilot_interval_source = 0.0;
  double pilot_interval_transmission = 1.0;
};

struct LongitudinalRayBudget {
  const Options& options;
  const std::vector<double>& image_mean;
  std::vector<double> reference_caps;
  std::vector<double> compression_caps;
  bool contributes_to_mean = true;

  double value(std::size_t frequency, double intensity, bool compression) const {
    if (!std::isfinite(intensity) || intensity < 0.0 ||
        !std::isfinite(image_mean[frequency]) || image_mean[frequency] < 0.0) {
      throw std::runtime_error("invalid intensity in longitudinal error budget");
    }
    const double absolute = options.longitudinal_absolute_budget_fraction;
    const double fraction = compression
        ? options.longitudinal_compression_budget_fraction
        : 1.0 - options.longitudinal_compression_budget_fraction;
    const double scale = std::max((1.0 - absolute) * intensity,
                                  absolute * image_mean[frequency]);
    const double budget = options.integration_tolerance * fraction * scale;
    return std::min(budget, compression ? compression_caps[frequency]
                                        : reference_caps[frequency]);
  }
};

struct LongitudinalRayDiagnostics {
  std::vector<double> reference;
  std::vector<double> probe;
  std::vector<double> reference_budget;
  std::vector<double> reference_required;
  std::vector<double> compressed;
  std::vector<double> compression_budget;
  std::vector<double> compression_required;
  std::size_t reference_segments = 0;
  std::size_t selected_segments = 0;

  explicit LongitudinalRayDiagnostics(std::size_t frequency_count)
      : reference(frequency_count), probe(frequency_count),
        reference_budget(frequency_count), reference_required(frequency_count),
        compressed(frequency_count), compression_budget(frequency_count),
        compression_required(frequency_count) {}
};

struct GlobalPilotEmissionDiscovered {
  std::vector<double> intensities;
};

using rff::CompensatedSum;
using rff::weighted_intensity;

struct AdaptiveRaySamples {
  AdaptiveSegmentView segments;
  RayOffsetView offsets;
};

struct OpaqueIntersectionDetected {
  double position;
};

void usage(std::ostream& out) {
  out << "Usage: rff-transfer --config parameters.ini\n"
         "  Or: rff-transfer --input model.py --output result.csv"
         " --n0 cm^-3 --temperature0 K --length0 R_sun\n"
         "  Spectrum: [--mode spectrum] --frequency-min-hz Hz"
         " --frequency-max-hz Hz [--frequency-count N] [--reference-frequency-count M]\n"
         "  Stopping: [--relative-intensity-threshold (0,1)]"
         " (alias --relative_intensity_threshold; default 1e-3)\n"
         "  Analytical Python input: [--image-resolution NU NV]"
         " --image-bounds UMIN UMAX VMIN VMAX"
         " --ray-bounds SMIN SMAX [--ray-samples NS]"
         " [--adaptive-longitudinal [--integration-tolerance (0,1)]]\n"
         "  Longitudinal error: [--longitudinal-error-normalization MODE]"
         " [--longitudinal-absolute-budget-fraction 0..1]"
         " [--longitudinal-compression-budget-fraction 0..<1]\n"
         "  Transverse: [--adaptive-transverse]"
         " [--transverse-relative-tolerance VALUE]"
         " [--transverse-absolute-tolerance VALUE]"
         " [--transverse-minimum-depth N] [--transverse-maximum-depth N]"
         " [--transverse-refinement-batch-size N] [--transverse-maximum-rays N]"
         " [--transverse-error-safety-factor VALUE]"
         " [--transverse-opaque-boundary-minimum-depth N]"
         " [--transverse-verify-convergence true|false]"
         " [--transverse-verify-shifted-sampling true|false]"
         " [--no-transverse-shifted-verification]\n"
         "  Config file sections: [model], [output], [physics], [spectrum],"
         " [rays], [screen], [integration], [transverse]\n"
         "  Profiling: [--longitudinal-profile PATH]"
         " [--longitudinal-profile-detail]\n"
         "  Cache: [--disable-longitudinal-operator-cache]\n"
         "  Viewing:  [--view-theta-deg 0..180] [--view-phi-deg degrees]\n"
         "Theta is measured from +z; phi is measured from +x in the xy plane.\n";
}

double parse_finite(const std::string& value, const std::string& name) {
  std::size_t consumed = 0;
  const double parsed = std::stod(value, &consumed);
  if (consumed != value.size() || !std::isfinite(parsed)) {
    throw std::invalid_argument(name + " must be a finite number");
  }
  return parsed;
}

double parse_positive(const std::string& value, const std::string& name) {
  const double parsed = parse_finite(value, name);
  if (parsed <= 0.0) {
    throw std::invalid_argument(name + " must be positive");
  }
  return parsed;
}

std::size_t parse_integer_at_least(const std::string& value,
                                   const std::string& name,
                                   const std::size_t minimum) {
  if (value.empty() || value.front() == '-') {
    throw std::invalid_argument(name + " must be an integer >= " +
                                std::to_string(minimum));
  }
  std::size_t consumed = 0;
  const auto parsed = std::stoull(value, &consumed);
  if (consumed != value.size() ||
      parsed > std::numeric_limits<std::size_t>::max() || parsed < minimum) {
    throw std::invalid_argument(name + " must be an integer >= " +
                                std::to_string(minimum));
  }
  return static_cast<std::size_t>(parsed);
}

std::size_t parse_count(const std::string& value) {
  return parse_integer_at_least(value, "--frequency-count", 2);
}

std::string trim(const std::string& value) {
  const std::size_t first = value.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) {
    return {};
  }
  const std::size_t last = value.find_last_not_of(" \t\r\n");
  return value.substr(first, last - first + 1);
}

std::map<std::string, std::map<std::string, std::string>>
read_parameter_file(const std::string& path) {
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("cannot open parameter file: " + path);
  }
  std::map<std::string, std::map<std::string, std::string>> sections;
  std::string section;
  std::string line;
  std::size_t line_number = 0;
  while (std::getline(input, line)) {
    ++line_number;
    const std::string content = trim(line);
    if (content.empty() || content.front() == '#' || content.front() == ';') {
      continue;
    }
    if (content.front() == '[' && content.back() == ']') {
      section = trim(content.substr(1, content.size() - 2));
      if (section.empty()) {
        throw std::runtime_error("empty section in parameter file at line " +
                                 std::to_string(line_number));
      }
      if (sections.count(section) != 0) {
        throw std::runtime_error("duplicate section [" + section +
                                 "] in parameter file");
      }
      sections.emplace(section, std::map<std::string, std::string>{});
      continue;
    }
    const std::size_t equals = content.find('=');
    if (section.empty() || equals == std::string::npos) {
      throw std::runtime_error("invalid parameter file syntax at line " +
                               std::to_string(line_number));
    }
    const std::string key = trim(content.substr(0, equals));
    std::string value = trim(content.substr(equals + 1));
    if (key.empty() || value.empty()) {
      throw std::runtime_error("empty key or value in parameter file at line " +
                               std::to_string(line_number));
    }
    if (value.size() >= 2 &&
        ((value.front() == '"' && value.back() == '"') ||
         (value.front() == '\'' && value.back() == '\''))) {
      value = value.substr(1, value.size() - 2);
    }
    auto& values = sections.at(section);
    if (!values.emplace(key, value).second) {
      throw std::runtime_error("duplicate parameter '" + key + "' in [" +
                               section + "]");
    }
  }
  if (!input.eof()) {
    throw std::runtime_error("failed while reading parameter file: " + path);
  }
  return sections;
}

std::string required_parameter(
    const std::map<std::string, std::map<std::string, std::string>>& sections,
    const std::string& section, const std::string& key) {
  const auto section_it = sections.find(section);
  if (section_it == sections.end()) {
    throw std::runtime_error("parameter file is missing [" + section + "]");
  }
  const auto value_it = section_it->second.find(key);
  if (value_it == section_it->second.end()) {
    throw std::runtime_error("parameter file is missing '" + key + "' in [" +
                             section + "]");
  }
  return value_it->second;
}

std::vector<std::string> split_parameter_list(const std::string& value,
                                              const std::string& name) {
  std::vector<std::string> result;
  std::stringstream stream(value);
  std::string item;
  while (std::getline(stream, item, ',')) {
    item = trim(item);
    if (item.empty()) {
      throw std::runtime_error(name + " must be a comma-separated list");
    }
    result.push_back(item);
  }
  if (result.empty()) {
    throw std::runtime_error(name + " must not be empty");
  }
  return result;
}

std::filesystem::path resolve_parameter_path(const std::string& value,
                                             const std::string& config_path) {
  std::filesystem::path resolved(value);
  if (resolved.is_relative()) {
    resolved = std::filesystem::path(config_path).parent_path() / resolved;
  }
  return resolved.lexically_normal();
}

Options parse_command_line_options(int argc, char** argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string key(argv[i]);
    if (key == "--help" || key == "-h") {
      usage(std::cout);
      std::exit(0);
    }
    if (key == "--adaptive-longitudinal") {
      options.adaptive_longitudinal = true;
      continue;
    }
    if (key == "--adaptive-transverse") {
      options.adaptive_transverse = true;
      continue;
    }
    if (key == "--no-transverse-shifted-verification") {
      options.transverse_verify_shifted_sampling = false;
      continue;
    }
    if (key == "--disable-longitudinal-operator-cache") {
      options.disable_longitudinal_operator_cache = true;
      continue;
    }
    if (key == "--longitudinal-profile-detail") {
      options.longitudinal_profile_detail = true;
      continue;
    }
    if (key == "--image-resolution") {
      if (i + 2 >= argc) {
        throw std::invalid_argument(
            "--image-resolution requires NU and NV");
      }
      options.image_nu =
          parse_integer_at_least(argv[++i], "--image-resolution NU", 1);
      options.image_nv =
          parse_integer_at_least(argv[++i], "--image-resolution NV", 1);
      options.image_resolution_given = true;
      continue;
    }
    if (key == "--image-bounds") {
      if (i + 4 >= argc) {
        throw std::invalid_argument(
            "--image-bounds requires UMIN UMAX VMIN VMAX");
      }
      for (double& bound : options.image_bounds) {
        bound = parse_finite(argv[++i], "--image-bounds");
      }
      options.image_bounds_given = true;
      continue;
    }
    if (key == "--ray-bounds") {
      if (i + 2 >= argc) {
        throw std::invalid_argument("--ray-bounds requires SMIN and SMAX");
      }
      for (double& bound : options.ray_bounds) {
        bound = parse_finite(argv[++i], "--ray-bounds");
      }
      options.ray_bounds_given = true;
      continue;
    }
    if (i + 1 >= argc) {
      throw std::invalid_argument("missing value for " + key);
    }
    const std::string value(argv[++i]);
    if (key == "--input") {
      options.input = value;
    } else if (key == "--output") {
      options.output = value;
    } else if (key == "--mode") {
      options.mode = value;
    } else if (key == "--n0") {
      options.number_density_scale = parse_positive(value, key);
    } else if (key == "--temperature0") {
      options.temperature_scale = parse_positive(value, key);
    } else if (key == "--length0") {
      const double length0_solar_radii = parse_positive(value, key);
      if (length0_solar_radii >
          std::numeric_limits<double>::max() / kSolarRadiusCm) {
        throw std::invalid_argument("--length0 is too large");
      }
      options.length_scale_cm = length0_solar_radii * kSolarRadiusCm;
    } else if (key == "--frequency-min-hz") {
      options.frequency_min = parse_positive(value, key);
    } else if (key == "--frequency-max-hz") {
      options.frequency_max = parse_positive(value, key);
    } else if (key == "--frequency-count") {
      options.frequency_count = parse_count(value);
    } else if (key == "--reference-frequency-count") {
      options.reference_frequency_count = parse_integer_at_least(value, key, 2);
    } else if (key == "--ray-samples") {
      options.ray_samples =
          parse_integer_at_least(value, "--ray-samples", 1);
      options.ray_samples_given = true;
    } else if (key == "--relative-intensity-threshold" ||
               key == "--relative_intensity_threshold") {
      options.relative_intensity_threshold = parse_positive(value, key);
    } else if (key == "--integration-tolerance") {
      options.integration_tolerance = parse_positive(value, key);
      options.integration_tolerance_given = true;
    } else if (key == "--transverse-relative-tolerance") {
      options.transverse_relative_tolerance = parse_finite(value, key);
    } else if (key == "--transverse-absolute-tolerance") {
      options.transverse_absolute_tolerance = parse_finite(value, key);
    } else if (key == "--transverse-minimum-depth") {
      options.transverse_minimum_depth = parse_integer_at_least(value, key, 0);
    } else if (key == "--transverse-maximum-depth") {
      options.transverse_maximum_depth = parse_integer_at_least(value, key, 1);
    } else if (key == "--transverse-refinement-batch-size") {
      options.transverse_refinement_batch_size = parse_integer_at_least(value, key, 1);
    } else if (key == "--transverse-maximum-rays") {
      options.transverse_maximum_rays = parse_integer_at_least(value, key, 1);
    } else if (key == "--transverse-error-safety-factor") {
      options.transverse_error_safety_factor = parse_positive(value, key);
    } else if (key == "--transverse-opaque-boundary-minimum-depth") {
      options.transverse_opaque_boundary_minimum_depth =
          parse_integer_at_least(value, key, 0);
    } else if (key == "--transverse-verify-convergence" ||
               key == "--transverse-verify-shifted-sampling") {
      if (value != "true" && value != "false") {
        throw std::invalid_argument(key + " must be true or false");
      }
      if (key == "--transverse-verify-convergence") {
        options.transverse_verify_convergence = value == "true";
      } else {
        options.transverse_verify_shifted_sampling = value == "true";
      }
    } else if (key == "--longitudinal-error-normalization") {
      options.longitudinal_error_normalization = value;
    } else if (key == "--longitudinal-absolute-budget-fraction") {
      options.longitudinal_absolute_budget_fraction = parse_finite(value, key);
    } else if (key == "--longitudinal-compression-budget-fraction") {
      options.longitudinal_compression_budget_fraction = parse_finite(value, key);
    } else if (key == "--longitudinal-profile") {
      options.longitudinal_profile_path = value;
      options.longitudinal_profile_given = true;
    } else if (key == "--view-theta-deg") {
      options.theta_deg = parse_finite(value, key);
    } else if (key == "--view-phi-deg") {
      options.phi_deg = parse_finite(value, key);
    } else {
      throw std::invalid_argument("unknown option: " + key);
    }
  }

  if (options.input.empty() || options.output.empty() ||
      options.number_density_scale == 0.0 || options.temperature_scale == 0.0 ||
      options.length_scale_cm == 0.0) {
    throw std::invalid_argument(
        "--input, --output, --n0, --temperature0, and --length0 are required");
  }
  if (std::filesystem::path(options.input).extension() != ".py") {
    throw std::invalid_argument(
        "rff-transfer accepts only analytical Python input files (.py); "
        ".rff input is not supported");
  }
  if (options.theta_deg < 0.0 || options.theta_deg > 180.0) {
    throw std::invalid_argument("--view-theta-deg must be between 0 and 180");
  }

  if (options.mode != "spectrum") {
    throw std::invalid_argument("--mode only supports 'spectrum'");
  }
  if (options.frequency_min == 0.0 || options.frequency_max == 0.0 ||
      options.frequency_min >= options.frequency_max) {
    throw std::invalid_argument(
        "spectrum mode requires --frequency-min-hz less than "
        "--frequency-max-hz");
  }
  if (options.reference_frequency_count == 0) {
    options.reference_frequency_count = std::min<std::size_t>(7, options.frequency_count);
  } else if (options.reference_frequency_count > options.frequency_count) {
    throw std::invalid_argument(
        "--reference-frequency-count must not exceed --frequency-count");
  }
  if (options.relative_intensity_threshold >= 1.0) {
    throw std::invalid_argument(
        "--relative-intensity-threshold must be less than one");
  }
  if (options.integration_tolerance >= 1.0) {
    throw std::invalid_argument("--integration-tolerance must be less than one");
  }
  if (options.transverse_relative_tolerance < 0.0 ||
      options.transverse_absolute_tolerance < 0.0 ||
      options.transverse_error_safety_factor < 1.0 ||
      options.transverse_maximum_depth > 30 ||
      options.transverse_minimum_depth > options.transverse_maximum_depth ||
      options.transverse_opaque_boundary_minimum_depth >
          options.transverse_maximum_depth ||
      (options.adaptive_transverse && options.transverse_maximum_depth < 2)) {
    throw std::invalid_argument("invalid transverse tolerance or refinement depth");
  }
  if (options.adaptive_transverse && !options.transverse_verify_convergence) {
    throw std::invalid_argument(
        "adaptive transverse integration requires independent verification");
  }
  if (options.longitudinal_error_normalization != "legacy_slab" &&
      options.longitudinal_error_normalization != "pilot_image_mean") {
    throw std::invalid_argument(
        "--longitudinal-error-normalization must be legacy_slab or pilot_image_mean");
  }
  if (options.longitudinal_absolute_budget_fraction < 0.0 ||
      options.longitudinal_absolute_budget_fraction > 1.0) {
    throw std::invalid_argument(
        "--longitudinal-absolute-budget-fraction must be in [0,1]");
  }
  if (options.longitudinal_compression_budget_fraction < 0.0 ||
      options.longitudinal_compression_budget_fraction >= 1.0) {
    throw std::invalid_argument(
        "--longitudinal-compression-budget-fraction must be in [0,1)");
  }
  if (options.integration_tolerance_given && !options.adaptive_longitudinal) {
    throw std::invalid_argument(
        "--integration-tolerance requires --adaptive-longitudinal");
  }
  if (options.longitudinal_profile_detail &&
      !options.longitudinal_profile_given) {
    throw std::invalid_argument(
        "--longitudinal-profile-detail requires --longitudinal-profile");
  }
  if (options.longitudinal_profile_given &&
      !options.adaptive_longitudinal) {
    throw std::invalid_argument(
        "--longitudinal-profile requires --adaptive-longitudinal");
  }
  if (options.image_nu >
      std::numeric_limits<std::size_t>::max() / options.image_nv) {
    throw std::invalid_argument("--image-resolution dimensions overflow");
  }
  if (options.image_bounds_given &&
      !(options.image_bounds[0] < options.image_bounds[1] &&
        options.image_bounds[2] < options.image_bounds[3])) {
    throw std::invalid_argument(
        "--image-bounds must contain increasing U and V ranges");
  }
  if (options.ray_bounds_given &&
      !(options.ray_bounds[0] < options.ray_bounds[1])) {
    throw std::invalid_argument("--ray-bounds requires SMIN less than SMAX");
  }
  if (!options.image_bounds_given || !options.ray_bounds_given) {
    throw std::invalid_argument(
        "analytical input requires --image-bounds and --ray-bounds");
  }
  if (options.longitudinal_profile_given) {
    const std::filesystem::path profile =
        std::filesystem::absolute(options.longitudinal_profile_path)
            .lexically_normal();
    std::vector<std::filesystem::path> protected_paths;
    protected_paths.push_back(
        std::filesystem::absolute(options.output).lexically_normal());
    protected_paths.push_back(
        std::filesystem::absolute(options.input).lexically_normal());
    if (!options.parameter_file_path.empty()) {
      protected_paths.push_back(
          std::filesystem::absolute(options.parameter_file_path)
              .lexically_normal());
    }
    for (const std::filesystem::path& protected_path : protected_paths) {
      if (profile == protected_path) {
        throw std::invalid_argument(
            "--longitudinal-profile must not overwrite spectrum, input "
            "model or configuration output");
      }
    }
    if (options.adaptive_transverse) {
      const auto spectrum =
          std::filesystem::absolute(options.output).lexically_normal();
      for (const char* suffix : {"_transverse.vtk",
                                 "_transverse_diagnostics.csv",
                                 "_transverse_profile.csv",
                                 "_transverse_exploration_longitudinal.csv"}) {
        if (profile == spectrum.parent_path() /
                           (spectrum.stem().string() + suffix)) {
          throw std::invalid_argument(
              "--longitudinal-profile must not overwrite transverse output");
        }
      }
    }
    const std::filesystem::path spectrum_stem =
        std::filesystem::absolute(options.output).lexically_normal().stem();
    const std::filesystem::path profile_stem = profile.stem();
    if (profile.parent_path() ==
            std::filesystem::absolute(options.output).lexically_normal().parent_path() &&
        profile_stem.string().find(
            spectrum_stem.string() + "_stop_surface_") == 0) {
      throw std::invalid_argument(
          "--longitudinal-profile must not overwrite a generated stop "
          "surface");
    }
  }
  return options;
}

Options parse_parameter_file(const std::string& path) {
  const auto sections = read_parameter_file(path);
  const std::map<std::string, std::vector<std::string>> allowed{
      {"model", {"input"}},
      {"output", {"path"}},
      {"physics", {"n0", "temperature0", "length0"}},
      {"spectrum", {"frequency_min_hz", "frequency_max_hz",
                    "frequency_count", "reference_frequency_count"}},
      {"rays", {"ray_bounds", "ray_samples"}},
      {"screen", {"image_bounds", "image_resolution", "view_theta_deg",
                  "view_phi_deg"}},
      {"integration", {"relative_intensity_threshold",
                       "adaptive_longitudinal", "integration_tolerance",
                       "longitudinal_error_normalization",
                       "longitudinal_absolute_budget_fraction",
                       "longitudinal_compression_budget_fraction",
                       "longitudinal_profile",
                       "longitudinal_profile_detail",
                       "disable_longitudinal_operator_cache"}},
      {"transverse", {"adaptive_transverse", "relative_tolerance",
                      "absolute_tolerance", "minimum_depth", "maximum_depth",
                      "refinement_batch_size", "maximum_ray_count",
                      "error_safety_factor", "verify_convergence",
                      "verify_shifted_sampling",
                      "opaque_boundary_minimum_depth"}},
  };
  for (const auto& section : sections) {
    const auto allowed_section = allowed.find(section.first);
    if (allowed_section == allowed.end()) {
      throw std::runtime_error("unknown parameter section [" +
                               section.first + "]");
    }
    for (const auto& parameter : section.second) {
      if (std::find(allowed_section->second.begin(),
                    allowed_section->second.end(), parameter.first) ==
          allowed_section->second.end()) {
        throw std::runtime_error("unknown parameter '" + parameter.first +
                                 "' in [" + section.first + "]");
      }
    }
  }

  std::vector<std::string> arguments{
      "rff-transfer",
      "--input",
      resolve_parameter_path(required_parameter(sections, "model", "input"),
                             path)
          .string(),
      "--output",
      resolve_parameter_path(required_parameter(sections, "output", "path"),
                             path)
          .string(),
      "--n0",
      required_parameter(sections, "physics", "n0"),
      "--temperature0",
      required_parameter(sections, "physics", "temperature0"),
      "--length0",
      required_parameter(sections, "physics", "length0"),
      "--frequency-min-hz",
      required_parameter(sections, "spectrum", "frequency_min_hz"),
      "--frequency-max-hz",
      required_parameter(sections, "spectrum", "frequency_max_hz"),
  };
  const auto append_list = [&](const std::string& section,
                               const std::string& key,
                               const std::string& option) {
    const std::vector<std::string> values = split_parameter_list(
        required_parameter(sections, section, key), section + "." + key);
    arguments.push_back(option);
    arguments.insert(arguments.end(), values.begin(), values.end());
  };
  append_list("screen", "image_bounds", "--image-bounds");
  const auto screen_parameters = sections.find("screen");
  if (screen_parameters != sections.end() &&
      screen_parameters->second.count("image_resolution") != 0) {
    append_list("screen", "image_resolution", "--image-resolution");
  }
  append_list("rays", "ray_bounds", "--ray-bounds");

  const auto append_optional_scalar =
      [&](const std::string& section, const std::string& key,
          const std::string& option) {
        const auto section_it = sections.find(section);
        if (section_it == sections.end()) {
          return;
        }
        const auto value_it = section_it->second.find(key);
        if (value_it != section_it->second.end()) {
          arguments.push_back(option);
          arguments.push_back(value_it->second);
        }
      };
  append_optional_scalar("spectrum", "frequency_count", "--frequency-count");
  append_optional_scalar("spectrum", "reference_frequency_count",
                         "--reference-frequency-count");
  append_optional_scalar("rays", "ray_samples", "--ray-samples");
  append_optional_scalar("screen", "view_theta_deg", "--view-theta-deg");
  append_optional_scalar("screen", "view_phi_deg", "--view-phi-deg");
  append_optional_scalar("integration", "relative_intensity_threshold",
                         "--relative_intensity_threshold");
  append_optional_scalar("integration", "integration_tolerance",
                         "--integration-tolerance");
  append_optional_scalar("integration", "longitudinal_error_normalization",
                         "--longitudinal-error-normalization");
  append_optional_scalar("integration", "longitudinal_absolute_budget_fraction",
                         "--longitudinal-absolute-budget-fraction");
  append_optional_scalar("integration", "longitudinal_compression_budget_fraction",
                         "--longitudinal-compression-budget-fraction");
  append_optional_scalar("transverse", "relative_tolerance",
                         "--transverse-relative-tolerance");
  append_optional_scalar("transverse", "absolute_tolerance",
                         "--transverse-absolute-tolerance");
  append_optional_scalar("transverse", "minimum_depth",
                         "--transverse-minimum-depth");
  append_optional_scalar("transverse", "maximum_depth",
                         "--transverse-maximum-depth");
  append_optional_scalar("transverse", "refinement_batch_size",
                         "--transverse-refinement-batch-size");
  append_optional_scalar("transverse", "maximum_ray_count",
                         "--transverse-maximum-rays");
  append_optional_scalar("transverse", "error_safety_factor",
                         "--transverse-error-safety-factor");
  append_optional_scalar("transverse", "opaque_boundary_minimum_depth",
                         "--transverse-opaque-boundary-minimum-depth");
  const auto transverse = sections.find("transverse");
  if (transverse != sections.end()) {
    const auto flag = [&](const char* name, bool default_value) {
      const auto it = transverse->second.find(name);
      if (it == transverse->second.end()) return default_value;
      if (it->second == "true") return true;
      if (it->second == "false") return false;
      throw std::runtime_error(std::string("transverse.") + name +
                               " must be true or false");
    };
    if (flag("adaptive_transverse", false)) {
      arguments.emplace_back("--adaptive-transverse");
      if (!flag("verify_convergence", true)) {
        throw std::runtime_error(
            "adaptive transverse integration requires independent verification");
      }
    } else {
      flag("verify_convergence", true);
    }
    if (!flag("verify_shifted_sampling", true)) {
      arguments.emplace_back("--no-transverse-shifted-verification");
    }
  }
  const auto integration_profile = sections.find("integration");
  if (integration_profile != sections.end()) {
    const auto profile_path =
        integration_profile->second.find("longitudinal_profile");
    if (profile_path != integration_profile->second.end()) {
      arguments.push_back("--longitudinal-profile");
      arguments.push_back(
          resolve_parameter_path(profile_path->second, path).string());
    }
    const auto profile_detail =
        integration_profile->second.find("longitudinal_profile_detail");
    if (profile_detail != integration_profile->second.end()) {
      if (profile_detail->second == "true") {
        arguments.emplace_back("--longitudinal-profile-detail");
      } else if (profile_detail->second != "false") {
        throw std::runtime_error(
            "integration.longitudinal_profile_detail must be true or false");
      }
    }
  }
  const auto integration = sections.find("integration");
  if (integration != sections.end()) {
    const auto adaptive = integration->second.find("adaptive_longitudinal");
    if (adaptive != integration->second.end()) {
      if (adaptive->second == "true") {
        arguments.emplace_back("--adaptive-longitudinal");
      } else if (adaptive->second != "false") {
        throw std::runtime_error(
            "integration.adaptive_longitudinal must be true or false");
      }
    }
    const auto disable_cache =
        integration->second.find("disable_longitudinal_operator_cache");
    if (disable_cache != integration->second.end()) {
      if (disable_cache->second == "true") {
        arguments.emplace_back("--disable-longitudinal-operator-cache");
      } else if (disable_cache->second != "false") {
        throw std::runtime_error(
            "integration.disable_longitudinal_operator_cache must be true or false");
      }
    }
  }
  std::vector<char*> argument_pointers;
  argument_pointers.reserve(arguments.size());
  for (std::string& argument : arguments) {
    argument_pointers.push_back(argument.data());
  }
  Options parsed = parse_command_line_options(
      static_cast<int>(argument_pointers.size()), argument_pointers.data());
  parsed.parameter_file_path =
      std::filesystem::absolute(path).lexically_normal().string();
  return parsed;
}

Options parse_options(int argc, char** argv) {
  if (argc == 2 && (std::string(argv[1]) == "--help" ||
                    std::string(argv[1]) == "-h")) {
    usage(std::cout);
    std::exit(0);
  }
  if (argc == 3 &&
      (std::string(argv[1]) == "--config" ||
       std::string(argv[1]) == "--input-meta")) {
    return parse_parameter_file(argv[2]);
  }
  if (argc > 1 &&
      (std::string(argv[1]) == "--config" ||
       std::string(argv[1]) == "--input-meta")) {
    throw std::invalid_argument(
        "--config accepts one parameter-file path and cannot be combined "
        "with command-line settings");
  }
  return parse_command_line_options(argc, argv);
}

template <typename T>
T read_scalar(std::ifstream& stream, const std::string& description) {
  T value{};
  stream.read(reinterpret_cast<char*>(&value), sizeof(T));
  if (!stream) {
    throw std::runtime_error("truncated flow file while reading " + description);
  }
  return value;
}

Grid read_grid(const std::string& path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    throw std::runtime_error("cannot open flow file: " + path);
  }
  std::array<char, 8> magic{};
  stream.read(magic.data(), static_cast<std::streamsize>(magic.size()));
  if (!stream ||
      (magic != kMagic && magic != kPreviousMagic && magic != kLegacyMagic)) {
    throw std::runtime_error("invalid flow file magic/version");
  }
  const bool has_occultation_mask = magic == kMagic;
  const std::size_t input_field_count =
      magic == kPreviousMagic ? kPreviousFieldCount : kLegacyFieldCount;

  const auto nx = read_scalar<std::uint32_t>(stream, "nx");
  const auto ny = read_scalar<std::uint32_t>(stream, "ny");
  const auto nz = read_scalar<std::uint32_t>(stream, "nz");
  if (nx == 0 || ny == 0 || nz == 0) {
    throw std::runtime_error("flow grid dimensions must be non-zero");
  }
  Grid grid{nx, ny, nz, {}, {}};
  for (double& bound : grid.bounds) {
    bound = read_scalar<double>(stream, "grid bounds");
    if (!std::isfinite(bound)) {
      throw std::runtime_error("flow grid bounds must be finite");
    }
  }
  if (!(grid.bounds[0] < grid.bounds[1] && grid.bounds[2] < grid.bounds[3] &&
        grid.bounds[4] < grid.bounds[5])) {
    throw std::runtime_error("invalid flow grid bounds");
  }

  const std::size_t max_size = std::numeric_limits<std::size_t>::max();
  const std::size_t allocation_field_count =
      std::max(input_field_count, kFieldCount);
  if (static_cast<std::size_t>(nx) > max_size / ny ||
      static_cast<std::size_t>(nx) * ny >
          max_size / nz / allocation_field_count) {
    throw std::runtime_error("flow grid dimensions overflow addressable memory");
  }
  const std::size_t value_count =
      static_cast<std::size_t>(nx) * ny * nz * input_field_count;
  if (value_count > max_size / sizeof(double) ||
      value_count > static_cast<std::size_t>(
                        std::numeric_limits<std::streamsize>::max()) /
                        sizeof(double)) {
    throw std::runtime_error("flow payload is too large to read");
  }
  std::vector<double> input_fields(value_count);
  stream.read(reinterpret_cast<char*>(input_fields.data()),
              static_cast<std::streamsize>(value_count * sizeof(double)));
  if (!stream) {
    throw std::runtime_error("truncated flow field payload");
  }
  if (stream.peek() != std::char_traits<char>::eof()) {
    throw std::runtime_error("unexpected trailing data in flow file");
  }
  const std::size_t cell_count = static_cast<std::size_t>(nx) * ny * nz;
  grid.fields.resize(cell_count * kFieldCount);
  for (std::size_t cell = 0; cell < cell_count; ++cell) {
    std::copy_n(input_fields.begin() + cell * input_field_count,
                kFieldCount - 1, grid.fields.begin() + cell * kFieldCount);
    grid.fields[cell * kFieldCount + kFieldCount - 1] =
        has_occultation_mask
            ? input_fields[cell * input_field_count + kFieldCount - 1]
            : 0.0;
    grid.has_occultation |=
        grid.fields[cell * kFieldCount + kFieldCount - 1] > 0.0;
  }
  return grid;
}

Vector3 cross(const Vector3& a, const Vector3& b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z,
          a.x * b.y - a.y * b.x};
}

double dot(const Vector3& a, const Vector3& b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

Vector3 normalized(const Vector3& value) {
  const double magnitude = std::sqrt(dot(value, value));
  if (!(magnitude > 0.0) || !std::isfinite(magnitude)) {
    throw std::runtime_error("cannot construct viewing coordinate basis");
  }
  return {value.x / magnitude, value.y / magnitude, value.z / magnitude};
}

class PyObjectRef {
 public:
  explicit PyObjectRef(PyObject* value = nullptr) : value_(value) {}
  ~PyObjectRef() { Py_XDECREF(value_); }
  PyObjectRef(const PyObjectRef&) = delete;
  PyObjectRef& operator=(const PyObjectRef&) = delete;
  PyObjectRef(PyObjectRef&& other) noexcept : value_(other.release()) {}
  PyObjectRef& operator=(PyObjectRef&& other) noexcept {
    if (this != &other) {
      Py_XDECREF(value_);
      value_ = other.release();
    }
    return *this;
  }
  PyObject* get() const { return value_; }
  PyObject* release() {
    PyObject* value = value_;
    value_ = nullptr;
    return value;
  }

 private:
  PyObject* value_;
};

std::string python_error_message() {
  if (!PyErr_Occurred()) {
    return "unknown Python error";
  }
  PyObject* type = nullptr;
  PyObject* value = nullptr;
  PyObject* traceback = nullptr;
  PyErr_Fetch(&type, &value, &traceback);
  PyErr_NormalizeException(&type, &value, &traceback);
  PyObjectRef type_ref(type);
  PyObjectRef value_ref(value);
  PyObjectRef traceback_ref(traceback);
  PyObjectRef text(value != nullptr ? PyObject_Str(value) : nullptr);
  const char* utf8 =
      text.get() != nullptr ? PyUnicode_AsUTF8(text.get()) : nullptr;
  const std::string message =
      utf8 != nullptr ? utf8 : "failed to format Python exception";
  if (utf8 == nullptr) {
    PyErr_Clear();
  }
  return message;
}

[[noreturn]] void throw_python_error(const std::string& context) {
  throw std::runtime_error(context + ": " + python_error_message());
}

PyObjectRef python_attribute(PyObject* object, const char* name,
                             const std::string& context) {
  PyObjectRef value(PyObject_GetAttrString(object, name));
  if (value.get() == nullptr) {
    throw_python_error(context);
  }
  return value;
}

std::vector<double> python_number_sequence(PyObject* object,
                                           const std::size_t expected_size,
                                           const std::string& description) {
  PyObjectRef sequence(PySequence_Fast(
      object, (description + " must be a sequence").c_str()));
  if (sequence.get() == nullptr) {
    throw_python_error(description);
  }
  const Py_ssize_t size = PySequence_Fast_GET_SIZE(sequence.get());
  if (size != static_cast<Py_ssize_t>(expected_size)) {
    throw std::runtime_error(description + " must contain " +
                             std::to_string(expected_size) + " values");
  }
  std::vector<double> values;
  values.reserve(expected_size);
  PyObject** items = PySequence_Fast_ITEMS(sequence.get());
  for (std::size_t i = 0; i < expected_size; ++i) {
    const double value = PyFloat_AsDouble(items[i]);
    if (PyErr_Occurred()) {
      throw_python_error(description + " values must be numeric");
    }
    if (!std::isfinite(value)) {
      throw std::runtime_error(description + " values must be finite");
    }
    values.push_back(value);
  }
  return values;
}

double python_dictionary_number(PyObject* dictionary, const char* key,
                                const std::string& description) {
  PyObject* value = PyDict_GetItemString(dictionary, key);
  if (value == nullptr) {
    throw std::runtime_error(description + " is missing '" + key + "'");
  }
  const double number = PyFloat_AsDouble(value);
  if (PyErr_Occurred()) {
    throw_python_error(description + " field '" + key + "' must be numeric");
  }
  if (!std::isfinite(number)) {
    throw std::runtime_error(description + " field '" + key +
                             "' must be finite");
  }
  return number;
}

std::vector<OpaqueObject> parse_opaque_objects(PyObject* objects) {
  PyObjectRef sequence(
      PySequence_Fast(objects, "opaque_objects must be a sequence"));
  if (sequence.get() == nullptr) {
    throw_python_error("opaque_objects");
  }
  std::vector<OpaqueObject> parsed;
  const Py_ssize_t count = PySequence_Fast_GET_SIZE(sequence.get());
  parsed.reserve(static_cast<std::size_t>(count));
  PyObject** items = PySequence_Fast_ITEMS(sequence.get());
  for (Py_ssize_t i = 0; i < count; ++i) {
    PyObject* item = items[i];
    if (!PyDict_Check(item)) {
      throw std::runtime_error("each opaque_objects entry must be a dictionary");
    }
    const std::string description =
        "opaque_objects[" + std::to_string(i) + "]";
    PyObject* shape_value = PyDict_GetItemString(item, "shape");
    if (shape_value == nullptr || !PyUnicode_Check(shape_value)) {
      throw std::runtime_error(description + " requires a string 'shape'");
    }
    const char* shape_text = PyUnicode_AsUTF8(shape_value);
    if (shape_text == nullptr) {
      throw_python_error(description + " shape");
    }
    PyObject* center_value = PyDict_GetItemString(item, "center");
    if (center_value == nullptr) {
      throw std::runtime_error(description + " is missing 'center'");
    }
    const std::vector<double> center =
        python_number_sequence(center_value, 3, description + " center");
    OpaqueObject object{};
    object.center = {center[0], center[1], center[2]};
    object.radius = python_dictionary_number(item, "radius", description);
    if (!(object.radius > 0.0)) {
      throw std::runtime_error(description + " radius must be positive");
    }
    if (std::string(shape_text) == "sphere") {
      object.shape = OpaqueObject::Shape::Sphere;
    } else if (std::string(shape_text) == "cylinder") {
      object.shape = OpaqueObject::Shape::Cylinder;
      object.height =
          python_dictionary_number(item, "height", description);
      if (!(object.height > 0.0)) {
        throw std::runtime_error(description + " height must be positive");
      }
      PyObject* axis_value = PyDict_GetItemString(item, "axis");
      if (axis_value == nullptr) {
        throw std::runtime_error(description + " is missing 'axis'");
      }
      const std::vector<double> axis =
          python_number_sequence(axis_value, 3, description + " axis");
      object.axis = normalized({axis[0], axis[1], axis[2]});
    } else {
      throw std::runtime_error(
          description + " shape must be 'sphere' or 'cylinder'");
    }

    parsed.push_back(object);
  }
  return parsed;
}

PyObjectRef numpy_array_from_vector(PyObject* numpy, PyObject* float64,
                                    const std::vector<double>& values,
                                    rff_profile::LongitudinalProfiler* profiler =
                                        nullptr) {
  rff_profile::ScopedCategoryTimer timer(
      profiler, 1);  // python_coordinate_array_creation
  if (values.size() >
      static_cast<std::size_t>(PY_SSIZE_T_MAX) / sizeof(double)) {
    throw std::runtime_error("analytical ray batch is too large for Python");
  }
  const Py_ssize_t byte_count =
      static_cast<Py_ssize_t>(values.size() * sizeof(double));
  if (profiler) {
    profiler->counters.coordinate_bytes_copied +=
        static_cast<std::uint64_t>(byte_count);
  }
  const char* data = values.empty()
                         ? ""
                         : reinterpret_cast<const char*>(values.data());
  PyObjectRef bytes(PyBytes_FromStringAndSize(data, byte_count));
  if (bytes.get() == nullptr) {
    throw_python_error("creating analytical coordinate array");
  }
  PyObjectRef frombuffer(PyObject_GetAttrString(numpy, "frombuffer"));
  if (frombuffer.get() == nullptr) {
    throw_python_error("loading numpy.frombuffer");
  }
  PyObjectRef array(PyObject_CallFunctionObjArgs(
      frombuffer.get(), bytes.get(), float64, nullptr));
  if (array.get() == nullptr) {
    throw_python_error("creating analytical NumPy array");
  }
  return array;
}

void evaluate_python_field(PyObject* numpy, PyObject* float64,
                           PyObject* function, PyObject* arg1, PyObject* arg2,
                           PyObject* arg3, const std::size_t count,
                           const std::string& field_name,
                           std::vector<double>& output,
                           rff_profile::LongitudinalProfiler* profiler =
                               nullptr,
                           rff_profile::AnalyticalStage stage =
                               rff_profile::AnalyticalStage::InitialPilot) {
  std::size_t category = 2;
  if (field_name == "temperature") category = 3;
  else if (field_name == "electron_per_baryon") category = 4;
  else if (field_name == "ion_charge2_per_baryon") category = 5;
  if (profiler) {
    ++profiler->counters.python_field_calls;
    if (field_name == "density") ++profiler->counters.density_function_calls;
    if (field_name == "temperature") ++profiler->counters.temperature_function_calls;
    if (field_name == "electron_per_baryon") ++profiler->counters.electron_abundance_function_calls;
    if (field_name == "ion_charge2_per_baryon") ++profiler->counters.ion_abundance_function_calls;
    ++profiler->analytical_stages[static_cast<std::size_t>(stage)].python_field_calls;
  }
  const auto function_start =
      profiler && profiler->detail
          ? std::chrono::steady_clock::now()
          : std::chrono::steady_clock::time_point{};
  PyObjectRef value(PyObject_CallFunctionObjArgs(function, arg1, arg2, arg3,
                                                 nullptr));
  if (profiler && profiler->detail) {
    profiler->record_category(
        category,
        static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - function_start)
                .count()));
  }
  if (value.get() == nullptr) {
    throw_python_error("evaluating " + field_name + "()");
  }
  PyObjectRef shape(PyTuple_New(1));
  if (shape.get() == nullptr) {
    throw_python_error("constructing analytical output shape");
  }
  PyObject* dimension = PyLong_FromSize_t(count);
  if (dimension == nullptr) {
    throw_python_error("constructing analytical output shape");
  }
  PyTuple_SET_ITEM(shape.get(), 0, dimension);

  PyObjectRef broadcast_to(
      python_attribute(numpy, "broadcast_to", "loading numpy.broadcast_to"));
  PyObjectRef broadcast(PyObject_CallFunctionObjArgs(
      broadcast_to.get(), value.get(), shape.get(), nullptr));
  if (broadcast.get() == nullptr) {
    throw_python_error(field_name + "() result is not broadcastable to the "
                                   "ray batch shape");
  }
  PyObjectRef asarray(
      python_attribute(numpy, "asarray", "loading numpy.asarray"));
  PyObjectRef kwargs(PyDict_New());
  if (kwargs.get() == nullptr ||
      PyDict_SetItemString(kwargs.get(), "dtype", float64) != 0) {
    throw_python_error("converting " + field_name + "() result");
  }
  PyObjectRef arguments(PyTuple_Pack(1, broadcast.get()));
  if (arguments.get() == nullptr) {
    throw_python_error("converting " + field_name + "() result");
  }
  PyObjectRef array(PyObject_Call(asarray.get(), arguments.get(), kwargs.get()));
  if (array.get() == nullptr) {
    throw_python_error("converting " + field_name + "() result to float64");
  }
  PyObjectRef contiguous_function(python_attribute(
      numpy, "ascontiguousarray", "loading numpy.ascontiguousarray"));
  PyObjectRef contiguous(PyObject_CallFunctionObjArgs(
      contiguous_function.get(), array.get(), nullptr));
  if (contiguous.get() == nullptr) {
    throw_python_error("making " + field_name + "() result contiguous");
  }

  Py_buffer buffer{};
  if (PyObject_GetBuffer(contiguous.get(), &buffer, PyBUF_CONTIG_RO) != 0) {
    throw_python_error("reading " + field_name + "() result");
  }
  const std::size_t expected_bytes = count * sizeof(double);
  if (buffer.len < 0 ||
      static_cast<std::size_t>(buffer.len) != expected_bytes) {
    PyBuffer_Release(&buffer);
    throw std::runtime_error(field_name +
                             "() returned an incompatible array shape");
  }
  output.resize(count);
  if (expected_bytes > 0) {
    std::memcpy(output.data(), buffer.buf, expected_bytes);
    if (profiler) {
      profiler->counters.field_output_bytes_copied += expected_bytes;
    }
  }
  PyBuffer_Release(&buffer);
}

AnalyticalModel::AnalyticalModel(const std::string& path)
    : filename(std::filesystem::absolute(path).lexically_normal().string()),
      module_name("_rff_transfer_analytical_model") {
  if (!std::filesystem::is_regular_file(filename)) {
    throw std::runtime_error("cannot open analytical input file: " + filename);
  }
  if (!Py_IsInitialized()) {
    Py_Initialize();
    owns_interpreter = true;
  }
  try {
    PyObjectRef import_util(PyImport_ImportModule("importlib.util"));
    if (import_util.get() == nullptr) {
      throw_python_error("importing importlib.util");
    }
    PyObjectRef spec_from_file_location(python_attribute(
        import_util.get(), "spec_from_file_location",
        "loading importlib.util.spec_from_file_location"));
    PyObjectRef module_from_spec(python_attribute(
        import_util.get(), "module_from_spec",
        "loading importlib.util.module_from_spec"));
    PyObjectRef module_name_object(
        PyUnicode_FromString(module_name.c_str()));
    PyObjectRef filename_object(PyUnicode_FromString(filename.c_str()));
    PyObjectRef spec(PyObject_CallFunctionObjArgs(
        spec_from_file_location.get(), module_name_object.get(),
        filename_object.get(), nullptr));
    if (spec.get() == nullptr) {
      throw_python_error("loading analytical input file");
    }
    PyObjectRef loaded_module(
        PyObject_CallFunctionObjArgs(module_from_spec.get(), spec.get(),
                                     nullptr));
    if (loaded_module.get() == nullptr) {
      throw_python_error("creating analytical input module");
    }
    PyObjectRef system(PyImport_ImportModule("sys"));
    PyObjectRef modules(PyObject_GetAttrString(system.get(), "modules"));
    if (modules.get() == nullptr ||
        PyDict_SetItemString(modules.get(), module_name.c_str(),
                             loaded_module.get()) != 0) {
      throw_python_error("registering analytical input module");
    }
    PyObjectRef system_path(PyObject_GetAttrString(system.get(), "path"));
    PyObjectRef parent_path(PyUnicode_FromString(
        std::filesystem::path(filename).parent_path().string().c_str()));
    if (PyList_Insert(system_path.get(), 0, parent_path.get()) != 0) {
      throw_python_error("adding analytical input directory to sys.path");
    }
    PyObjectRef loader(PyObject_GetAttrString(spec.get(), "loader"));
    PyObjectRef execute(PyObject_GetAttrString(loader.get(), "exec_module"));
    PyObjectRef executed(PyObject_CallFunctionObjArgs(
        execute.get(), loaded_module.get(), nullptr));
    if (executed.get() == nullptr) {
      throw_python_error("executing analytical input file");
    }

    PyObjectRef coordinates_object(
        PyObject_GetAttrString(loaded_module.get(), "coordinates"));
    if (coordinates_object.get() == nullptr) {
      throw_python_error("analytical input must define 'coordinates'");
    }
    if (!PyUnicode_Check(coordinates_object.get())) {
      throw std::runtime_error(
          "analytical input must define coordinates as a string");
    }
    const char* coordinate_name =
        PyUnicode_AsUTF8(coordinates_object.get());
    if (coordinate_name == nullptr) {
      throw_python_error("reading analytical coordinates");
    }
    coordinates = coordinate_name;
    if (coordinates != "spherical" && coordinates != "cylindrical" &&
        coordinates != "cartesian") {
      throw std::runtime_error(
          "coordinates must be 'spherical', 'cylindrical', or 'cartesian'");
    }

    PyObjectRef objects_object(
        PyObject_GetAttrString(loaded_module.get(), "opaque_objects"));
    if (objects_object.get() == nullptr) {
      if (PyErr_ExceptionMatches(PyExc_AttributeError)) {
        PyErr_Clear();
        objects_object = PyObjectRef(PyList_New(0));
      } else {
        throw_python_error("reading analytical opaque_objects");
      }
    }
    if (objects_object.get() == nullptr) {
      throw_python_error("creating an empty opaque_objects list");
    }
    if (objects_object.get() != Py_None) {
      opaque_objects = parse_opaque_objects(objects_object.get());
    }

    PyObjectRef density_object(
        PyObject_GetAttrString(loaded_module.get(), "density"));
    PyObjectRef temperature_object(
        PyObject_GetAttrString(loaded_module.get(), "temperature"));
    PyObjectRef electron_object(
        PyObject_GetAttrString(loaded_module.get(), "electron_per_baryon"));
    PyObjectRef ion_charge2_object(
        PyObject_GetAttrString(loaded_module.get(),
                               "ion_charge2_per_baryon"));
    const std::array<PyObject*, 4> functions{{
        density_object.get(), temperature_object.get(), electron_object.get(),
        ion_charge2_object.get()}};
    const std::array<const char*, 4> function_names{{
        "density", "temperature", "electron_per_baryon",
        "ion_charge2_per_baryon"}};
    for (std::size_t i = 0; i < functions.size(); ++i) {
      if (functions[i] == nullptr) {
        throw_python_error(std::string("analytical input must define ") +
                           function_names[i] + "()");
      }
      if (!PyCallable_Check(functions[i])) {
        throw std::runtime_error(std::string("analytical ") +
                                 function_names[i] + " must be callable");
      }
    }

    PyObjectRef numpy_module(PyImport_ImportModule("numpy"));
    if (numpy_module.get() == nullptr) {
      throw_python_error(
          "importing NumPy; install NumPy for the embedded Python interpreter");
    }
    PyObjectRef float64_object(
        PyObject_GetAttrString(numpy_module.get(), "float64"));
    if (float64_object.get() == nullptr) {
      throw_python_error("reading numpy.float64");
    }

    module = loaded_module.release();
    density = density_object.release();
    temperature = temperature_object.release();
    electron_per_baryon = electron_object.release();
    ion_charge2_per_baryon = ion_charge2_object.release();
    numpy = numpy_module.release();
    numpy_float64 = float64_object.release();
  } catch (...) {
    if (owns_interpreter && Py_IsInitialized()) {
      PyObject* system = PyImport_ImportModule("sys");
      if (system != nullptr) {
        PyObject* modules = PyObject_GetAttrString(system, "modules");
        if (modules != nullptr) {
          if (PyDict_DelItemString(modules, module_name.c_str()) != 0) {
            PyErr_Clear();
          }
          Py_DECREF(modules);
        } else {
          PyErr_Clear();
        }
        Py_DECREF(system);
      } else {
        PyErr_Clear();
      }
      Py_FinalizeEx();
      owns_interpreter = false;
    }
    throw;
  }
}

AnalyticalModel::~AnalyticalModel() {
  if (Py_IsInitialized()) {
    if (module != nullptr) {
      PyObject* system = PyImport_ImportModule("sys");
      if (system != nullptr) {
        PyObject* modules = PyObject_GetAttrString(system, "modules");
        if (modules != nullptr) {
          if (PyDict_DelItemString(modules, module_name.c_str()) != 0) {
            PyErr_Clear();
          }
          Py_DECREF(modules);
        } else {
          PyErr_Clear();
        }
        Py_DECREF(system);
      } else {
        PyErr_Clear();
      }
    }
    Py_XDECREF(density);
    Py_XDECREF(temperature);
    Py_XDECREF(electron_per_baryon);
    Py_XDECREF(ion_charge2_per_baryon);
    Py_XDECREF(numpy_float64);
    Py_XDECREF(numpy);
    Py_XDECREF(module);
    if (owns_interpreter) {
      Py_FinalizeEx();
    }
  }
}

void AnalyticalModel::evaluate(
    const std::vector<Vector3>& positions,
    std::vector<double>& density_values,
    std::vector<double>& temperature_values,
    std::vector<double>& electron_values,
    std::vector<double>& ion_charge2_values,
    rff_profile::LongitudinalProfiler* profiler,
    rff_profile::AnalyticalStage stage) const {
  const auto coordinate_start =
      profiler && profiler->detail
          ? std::chrono::steady_clock::now()
          : std::chrono::steady_clock::time_point{};
  std::array<std::vector<double>, 3> coordinates_values;
  for (auto& values : coordinates_values) {
    values.reserve(positions.size());
  }
  for (const Vector3& position : positions) {
    if (profiler) ++profiler->counters.coordinate_values_transformed;
    if (coordinates == "cartesian") {
      coordinates_values[0].push_back(position.x);
      coordinates_values[1].push_back(position.y);
      coordinates_values[2].push_back(position.z);
    } else {
      const double cylindrical_radius = std::hypot(position.x, position.y);
      double azimuth = std::atan2(position.y, position.x);
      if (azimuth < 0.0) {
        azimuth += 2.0 * kPi;
      }
      if (coordinates == "cylindrical") {
        coordinates_values[0].push_back(cylindrical_radius);
        coordinates_values[1].push_back(azimuth);
        coordinates_values[2].push_back(position.z);
      } else {
        coordinates_values[0].push_back(
            std::hypot(cylindrical_radius, position.z));
        coordinates_values[1].push_back(
            std::atan2(cylindrical_radius, position.z));
        coordinates_values[2].push_back(azimuth);
      }
    }
    if (profiler && profiler->detail) {
      profiler->record_category(
          0,
          static_cast<std::uint64_t>(
              std::chrono::duration_cast<std::chrono::nanoseconds>(
                  std::chrono::steady_clock::now() - coordinate_start)
                  .count()));
    }
  }
  PyObjectRef arg1(numpy_array_from_vector(
      numpy, numpy_float64, coordinates_values[0], profiler));
  PyObjectRef arg2(numpy_array_from_vector(
      numpy, numpy_float64, coordinates_values[1], profiler));
  PyObjectRef arg3(numpy_array_from_vector(
      numpy, numpy_float64, coordinates_values[2], profiler));
  evaluate_python_field(numpy, numpy_float64, density, arg1.get(), arg2.get(),
                        arg3.get(), positions.size(), "density",
                        density_values, profiler, stage);
  evaluate_python_field(numpy, numpy_float64, temperature, arg1.get(),
                        arg2.get(), arg3.get(), positions.size(),
                        "temperature", temperature_values, profiler, stage);
  evaluate_python_field(numpy, numpy_float64, electron_per_baryon, arg1.get(),
                        arg2.get(), arg3.get(), positions.size(),
                        "electron_per_baryon", electron_values, profiler,
                        stage);
  evaluate_python_field(numpy, numpy_float64, ion_charge2_per_baryon,
                        arg1.get(), arg2.get(), arg3.get(), positions.size(),
                        "ion_charge2_per_baryon", ion_charge2_values,
                        profiler, stage);
}

std::size_t samples_for_span(const double span, const double spacing) {
  const double count = std::ceil(span / spacing);
  if (!std::isfinite(count) || count < 1.0 ||
      count > static_cast<double>(std::numeric_limits<std::size_t>::max())) {
    throw std::runtime_error("projected view grid is too large");
  }
  return static_cast<std::size_t>(count);
}

ViewGeometry make_view_geometry(const Grid& grid, const Options& options) {
  const double theta = options.theta_deg * kPi / 180.0;
  const double phi = options.phi_deg * kPi / 180.0;
  const Vector3 los{std::sin(theta) * std::cos(phi),
                    std::sin(theta) * std::sin(phi), std::cos(theta)};

  Vector3 reference{1.0, 0.0, 0.0};
  Vector3 horizontal{reference.x - dot(reference, los) * los.x,
                     reference.y - dot(reference, los) * los.y,
                     reference.z - dot(reference, los) * los.z};
  if (dot(horizontal, horizontal) < 1.0e-24) {
    reference = {0.0, 1.0, 0.0};
    horizontal = {reference.x - dot(reference, los) * los.x,
                  reference.y - dot(reference, los) * los.y,
                  reference.z - dot(reference, los) * los.z};
  }
  const Vector3 u = normalized(horizontal);
  const Vector3 v = normalized(cross(los, u));

  double u_min = std::numeric_limits<double>::infinity();
  double u_max = -u_min;
  double v_min = u_min;
  double v_max = -u_min;
  double s_min = u_min;
  double s_max = -u_min;
  for (int corner = 0; corner < 8; ++corner) {
    const Vector3 point{
        grid.bounds[(corner & 1) ? 1 : 0],
        grid.bounds[(corner & 2) ? 3 : 2],
        grid.bounds[(corner & 4) ? 5 : 4],
    };
    const double pu = dot(point, u);
    const double pv = dot(point, v);
    const double ps = dot(point, los);
    u_min = std::min(u_min, pu);
    u_max = std::max(u_max, pu);
    v_min = std::min(v_min, pv);
    v_max = std::max(v_max, pv);
    s_min = std::min(s_min, ps);
    s_max = std::max(s_max, ps);
  }

  const double dx = (grid.bounds[1] - grid.bounds[0]) / grid.nx;
  const double dy = (grid.bounds[3] - grid.bounds[2]) / grid.ny;
  const double dz = (grid.bounds[5] - grid.bounds[4]) / grid.nz;
  const double sampling_spacing = std::min({dx, dy, dz});
  const std::size_t nx = samples_for_span(u_max - u_min, sampling_spacing);
  const std::size_t ny = samples_for_span(v_max - v_min, sampling_spacing);
  const std::size_t nlos = samples_for_span(s_max - s_min, sampling_spacing);
  if (nx > std::numeric_limits<std::size_t>::max() / ny) {
    throw std::runtime_error("projected image dimensions overflow");
  }
  return {nx, ny, nlos, u_min, v_min, s_min,
          (u_max - u_min) / nx, (v_max - v_min) / ny,
          (s_max - s_min) / nlos, u, v, los};
}

ImageGeometry make_image_geometry(const Options& options) {
  const double theta = options.theta_deg * kPi / 180.0;
  const double phi = options.phi_deg * kPi / 180.0;
  const Vector3 los{std::sin(theta) * std::cos(phi),
                    std::sin(theta) * std::sin(phi), std::cos(theta)};

  Vector3 reference{1.0, 0.0, 0.0};
  Vector3 horizontal{reference.x - dot(reference, los) * los.x,
                     reference.y - dot(reference, los) * los.y,
                     reference.z - dot(reference, los) * los.z};
  if (dot(horizontal, horizontal) < 1.0e-24) {
    reference = {0.0, 1.0, 0.0};
    horizontal = {reference.x - dot(reference, los) * los.x,
                  reference.y - dot(reference, los) * los.y,
                  reference.z - dot(reference, los) * los.z};
  }
  const Vector3 u = normalized(horizontal);
  const Vector3 v = normalized(cross(los, u));
  const double u_min = options.image_bounds[0];
  const double u_max = options.image_bounds[1];
  const double v_min = options.image_bounds[2];
  const double v_max = options.image_bounds[3];
  return {options.image_nu, options.image_nv, u_min, v_min, u_max, v_max,
          (u_max - u_min) / options.image_nu,
          (v_max - v_min) / options.image_nv, u, v, los};
}

double opaque_object_extent(const OpaqueObject& object,
                            const Vector3& direction) {
  if (object.shape == OpaqueObject::Shape::Sphere) {
    return object.radius;
  }
  const double axis_projection = dot(object.axis, direction);
  return 0.5 * object.height * std::abs(axis_projection) +
         object.radius *
             std::sqrt(std::max(0.0, 1.0 - axis_projection * axis_projection));
}

void validate_opaque_objects(const std::vector<OpaqueObject>& objects,
                             const ImageGeometry& image,
                             const std::array<double, 2>& ray_bounds) {
  for (std::size_t i = 0; i < objects.size(); ++i) {
    const OpaqueObject& object = objects[i];
    const auto validate_axis = [&](const Vector3& direction,
                                   const double lower_bound,
                                   const double upper_bound,
                                   const char* axis_name) {
      const double center_projection = dot(object.center, direction);
      const double extent = opaque_object_extent(object, direction);
      const double tolerance =
          1.0e-12 *
          std::max({1.0, std::abs(lower_bound), std::abs(upper_bound),
                    std::abs(center_projection) + extent});
      if (center_projection - extent < lower_bound - tolerance ||
          center_projection + extent > upper_bound + tolerance) {
        throw std::runtime_error(
            "opaque_objects[" + std::to_string(i) +
            "] must lie entirely inside the observer domain on " + axis_name);
      }
    };
    validate_axis(image.u, image.u_min, image.u_max, "u");
    validate_axis(image.v, image.v_min, image.v_max, "v");
    validate_axis(image.los, ray_bounds[0], ray_bounds[1], "s");
  }
}

bool ray_object_interval(const Vector3& origin, const Vector3& direction,
                         const OpaqueObject& object, double& s_min,
                         double& s_max) {
  const Vector3 offset{origin.x - object.center.x,
                       origin.y - object.center.y,
                       origin.z - object.center.z};
  if (object.shape == OpaqueObject::Shape::Sphere) {
    const double linear = dot(offset, direction);
    const double constant = dot(offset, offset) - object.radius * object.radius;
    const double discriminant = linear * linear - constant;
    if (discriminant < 0.0) {
      return false;
    }
    const double root = std::sqrt(std::max(0.0, discriminant));
    s_min = -linear - root;
    s_max = -linear + root;
    return true;
  }

  const double axial_origin = dot(offset, object.axis);
  const double axial_direction = dot(direction, object.axis);
  const Vector3 radial_origin{
      offset.x - axial_origin * object.axis.x,
      offset.y - axial_origin * object.axis.y,
      offset.z - axial_origin * object.axis.z};
  const double radial_direction_projection =
      dot(direction, object.axis);
  const Vector3 radial_direction{
      direction.x - radial_direction_projection * object.axis.x,
      direction.y - radial_direction_projection * object.axis.y,
      direction.z - radial_direction_projection * object.axis.z};
  const double radial_a = dot(radial_direction, radial_direction);
  const double radial_b = 2.0 * dot(radial_origin, radial_direction);
  const double radial_c =
      dot(radial_origin, radial_origin) - object.radius * object.radius;
  double radial_min = -std::numeric_limits<double>::infinity();
  double radial_max = std::numeric_limits<double>::infinity();
  if (radial_a < 1.0e-28) {
    if (radial_c > 0.0) {
      return false;
    }
  } else {
    const double discriminant =
        radial_b * radial_b - 4.0 * radial_a * radial_c;
    if (discriminant < 0.0) {
      return false;
    }
    const double root = std::sqrt(std::max(0.0, discriminant));
    radial_min = (-radial_b - root) / (2.0 * radial_a);
    radial_max = (-radial_b + root) / (2.0 * radial_a);
  }

  double cap_min = -std::numeric_limits<double>::infinity();
  double cap_max = std::numeric_limits<double>::infinity();
  const double half_height = object.height * 0.5;
  if (std::abs(axial_direction) < 1.0e-14) {
    if (std::abs(axial_origin) > half_height) {
      return false;
    }
  } else {
    cap_min = (-half_height - axial_origin) / axial_direction;
    cap_max = (half_height - axial_origin) / axial_direction;
    if (cap_min > cap_max) {
      std::swap(cap_min, cap_max);
    }
  }
  s_min = std::max(radial_min, cap_min);
  s_max = std::min(radial_max, cap_max);
  return s_min <= s_max;
}

bool visible_ray_interval(const Vector3& origin, const Vector3& direction,
                          const std::vector<OpaqueObject>& objects,
                          const double domain_min, const double domain_max,
                          double& visible_min) {
  visible_min = domain_min;
  const double boundary_epsilon =
      1.0e-12 * std::max(1.0, std::abs(domain_max));
  for (const OpaqueObject& object : objects) {
    double object_min = 0.0;
    double object_max = 0.0;
    if (!ray_object_interval(origin, direction, object, object_min,
                             object_max) ||
        object_max < domain_min || object_min > domain_max) {
      continue;
    }
    if (object_min <= domain_max + boundary_epsilon &&
        object_max >= domain_max - boundary_epsilon) {
      return false;
    }
    if (object_max > domain_min) {
      visible_min = std::max(visible_min, object_max);
    }
  }
  return visible_min < domain_max;
}

template <typename FieldViewType>
KOKKOS_INLINE_FUNCTION
double sample_field(const FieldViewType& fields, const double x,
                    const double y, const double z, const std::size_t field,
                    const std::size_t nx, const std::size_t ny,
                    const std::size_t nz, const double x_min,
                    const double x_max, const double y_min,
                    const double y_max, const double z_min,
                    const double z_max, const double dx, const double dy,
                    const double dz) {
  if (x < x_min || x > x_max || y < y_min || y > y_max || z < z_min ||
      z > z_max) {
    return 0.0;
  }
  double gx = (x - (x_min + 0.5 * dx)) / dx;
  double gy = (y - (y_min + 0.5 * dy)) / dy;
  double gz = (z - (z_min + 0.5 * dz)) / dz;
  gx = gx < 0.0 ? 0.0 : (gx > nx - 1 ? nx - 1 : gx);
  gy = gy < 0.0 ? 0.0 : (gy > ny - 1 ? ny - 1 : gy);
  gz = gz < 0.0 ? 0.0 : (gz > nz - 1 ? nz - 1 : gz);

  const std::size_t ix0 = static_cast<std::size_t>(gx);
  const std::size_t iy0 = static_cast<std::size_t>(gy);
  const std::size_t iz0 = static_cast<std::size_t>(gz);
  const std::size_t ix1 = ix0 + 1 < nx ? ix0 + 1 : ix0;
  const std::size_t iy1 = iy0 + 1 < ny ? iy0 + 1 : iy0;
  const std::size_t iz1 = iz0 + 1 < nz ? iz0 + 1 : iz0;
  const double tx = gx - ix0;
  const double ty = gy - iy0;
  const double tz = gz - iz0;

  double result = 0.0;
  for (int i = 0; i < 2; ++i) {
    const std::size_t ix = i == 0 ? ix0 : ix1;
    const double wx = i == 0 ? 1.0 - tx : tx;
    for (int j = 0; j < 2; ++j) {
      const std::size_t iy = j == 0 ? iy0 : iy1;
      const double wy = j == 0 ? 1.0 - ty : ty;
      for (int k = 0; k < 2; ++k) {
        const std::size_t iz = k == 0 ? iz0 : iz1;
        const double wz = k == 0 ? 1.0 - tz : tz;
        result += wx * wy * wz * fields(ix, iy, iz, field);
      }
    }
  }
  return result;
}

template <typename FieldViewType>
FlowSample sample_flow(const FieldViewType& fields, const Grid& grid,
                       const Options& options, const double x,
                       const double y, const double z) {
  const std::size_t nx = grid.nx;
  const std::size_t ny = grid.ny;
  const std::size_t nz = grid.nz;
  const double x_min = grid.bounds[0];
  const double x_max = grid.bounds[1];
  const double y_min = grid.bounds[2];
  const double y_max = grid.bounds[3];
  const double z_min = grid.bounds[4];
  const double z_max = grid.bounds[5];
  const double dx = (x_max - x_min) / nx;
  const double dy = (y_max - y_min) / ny;
  const double dz = (z_max - z_min) / nz;
  const double mask =
      sample_field(fields, x, y, z, 4, nx, ny, nz, x_min, x_max, y_min,
                   y_max, z_min, z_max, dx, dy, dz);
  if (mask > 0.5) {
    return {0.0, 0.0, 0.0, true};
  }
  const double density_ratio =
      sample_field(fields, x, y, z, 0, nx, ny, nz, x_min, x_max, y_min,
                   y_max, z_min, z_max, dx, dy, dz);
  if (density_ratio == 0.0) {
    return {};
  }
  const double temperature_ratio =
      sample_field(fields, x, y, z, 1, nx, ny, nz, x_min, x_max, y_min,
                   y_max, z_min, z_max, dx, dy, dz);
  const double electron_abundance =
      sample_field(fields, x, y, z, 2, nx, ny, nz, x_min, x_max, y_min,
                   y_max, z_min, z_max, dx, dy, dz);
  const double ion_charge2_abundance =
      sample_field(fields, x, y, z, 3, nx, ny, nz, x_min, x_max, y_min,
                   y_max, z_min, z_max, dx, dy, dz);
  const double baryon_number_density =
      options.number_density_scale * density_ratio;
  const double electron_density = baryon_number_density * electron_abundance;
  const double ion_charge2_density =
      baryon_number_density * ion_charge2_abundance;
  return {options.temperature_scale * temperature_ratio,
          electron_density * ion_charge2_density,
          electron_abundance > 0.0
              ? ion_charge2_abundance / electron_abundance
              : 0.0,
          false};
}

double integrate_adaptive_ray(
    const std::vector<AdaptiveSegment>& segments,
    const double frequency,
    const double length_scale_cm,
    rff_profile::LongitudinalProfiler* profiler,
    rff_profile::OperatorPurpose purpose,
    CachedOperatorPartition* cache,
    const std::size_t frequency_index);

inline double integrate_adaptive_ray(
    const std::vector<AdaptiveSegment>& segments,
    const double frequency,
    const double length_scale_cm) {
  return integrate_adaptive_ray(
      segments, frequency, length_scale_cm, nullptr,
      rff_profile::OperatorPurpose::ReferenceRayIntegration, nullptr, 0);
}

inline double integrate_adaptive_ray(
    const std::vector<AdaptiveSegment>& segments,
    const double frequency,
    const double length_scale_cm,
    rff_profile::LongitudinalProfiler* profiler,
    rff_profile::OperatorPurpose purpose) {
  return integrate_adaptive_ray(
      segments, frequency, length_scale_cm, profiler, purpose, nullptr, 0);
}

template <typename Sampler>
bool clip_to_nearest_opaque_boundary(const double clipped_min,
                                     const double clipped_max,
                                     const double base_step,
                                     Sampler&& sample_at,
                                     double& visible_min) {
  const std::size_t scan_count =
      samples_for_span(clipped_max - clipped_min, base_step * 0.5);
  const double scan_step = (clipped_max - clipped_min) / scan_count;
  double transparent_s = clipped_max;
  if (sample_at(transparent_s).opaque) {
    return false;
  }
  for (std::size_t i = 1; i <= scan_count; ++i) {
    const double sample_s =
        i == scan_count ? clipped_min : clipped_max - i * scan_step;
    if (sample_at(sample_s).opaque) {
      double opaque_s = sample_s;
      double clear_s = transparent_s;
      for (int iteration = 0; iteration < 64; ++iteration) {
        const double middle = opaque_s + (clear_s - opaque_s) * 0.5;
        if (!(middle > opaque_s && middle < clear_s)) {
          break;
        }
        if (sample_at(middle).opaque) {
          opaque_s = middle;
        } else {
          clear_s = middle;
        }
      }
      visible_min = clear_s;
      return visible_min < clipped_max;
    }
    transparent_s = sample_s;
  }
  visible_min = clipped_min;
  return true;
}

SegmentOperator segment_operator(const FlowSample& sample,
                                 const double frequency,
                                 const double length_cm,
                                 rff_profile::LongitudinalProfiler* profiler,
                                 rff_profile::OperatorPurpose purpose,
                                  const bool count_request) {
  rff_profile::ScopedCategoryTimer operator_timer(profiler, 9);
  if (profiler) {
    if (count_request) {
      ++profiler->counters.operator_requests;
      ++profiler->counters.operator_purpose_requests[
          static_cast<std::size_t>(purpose)];
    }
    ++profiler->counters.operator_constructions;
    ++profiler->counters.operator_purpose_constructions[
        static_cast<std::size_t>(purpose)];
    if (profiler->detail) {
      ++profiler->ray(profiler->current_ray).operator_constructions;
    }
  }
  if (sample.opaque || sample.temperature <= 0.0 ||
      sample.emission_measure <= 0.0 || sample.ionic_charge <= 0.0) {
    if (profiler) ++profiler->counters.identity_operator_constructions;
    return {};
  }
  const double x_nu =
      kPlanck * frequency / (kBoltzmann * sample.temperature);
  const double alpha =
      kFreeFreeCoefficient / (frequency * frequency * frequency) *
      Kokkos::sqrt(1.0 / sample.temperature) * sample.emission_measure *
      one_minus_exp_negative(x_nu) *
      free_free_gaunt_factor(sample.temperature, frequency,
                             sample.ionic_charge);
  const double optical_depth = alpha * length_cm;
  const double absorption = one_minus_exp_negative(optical_depth);
  if (profiler) {
    ++profiler->counters.nontrivial_operator_constructions;
  }
  return {optical_depth, Kokkos::exp(-optical_depth),
          planck_source_function(frequency, sample.temperature) * absorption};
}

SegmentOperator CachedOperatorPartition::get(
    const std::vector<AdaptiveSegment>& segments,
    const std::size_t segment_index,
    const std::size_t frequency_index,
    const std::size_t,
    const double frequency,
    const double requested_length_cm,
    rff_profile::OperatorPurpose purpose,
    rff_profile::LongitudinalProfiler* profiler) {
  if (segment_index >= segments.size()) {
    throw std::runtime_error("operator cache segment index out of range");
  }
  if (!enabled) {
    return segment_operator(segments[segment_index].sample, frequency,
                            requested_length_cm, profiler, purpose, true);
  }
  if (frequency_count == 0 || frequency_index >= frequency_count) {
    return segment_operator(segments[segment_index].sample, frequency,
                            requested_length_cm, profiler, purpose, true);
  }
  const std::size_t entry =
      segment_index * frequency_count + frequency_index;
  if (entry >= values.size()) {
    return segment_operator(segments[segment_index].sample, frequency,
                            requested_length_cm, profiler, purpose, true);
  }
  if (profiler) {
    ++profiler->counters.operator_requests;
    ++profiler->counters.operator_purpose_requests[
        static_cast<std::size_t>(purpose)];
  }
  const FlowSample& sample = segments[segment_index].sample;
  if (valid[entry] &&
      exact_sample(samples[entry], sample) &&
      physical_lengths[entry] == requested_length_cm) {
    if (profiler) {
      ++profiler->counters.operator_cache_hits;
      ++profiler->counters.operator_purpose_cache_hits[
          static_cast<std::size_t>(purpose)];
    }
    return values[entry];
  }
  if (valid[entry] && exact_sample(samples[entry], sample) &&
      physical_lengths[entry] != requested_length_cm &&
      profiler) {
    ++profiler->counters.operator_cache_length_misses;
  }
  const SegmentOperator constructed =
      segment_operator(sample, frequency, requested_length_cm,
                       profiler, purpose, false);
  values[entry] = constructed;
  physical_lengths[entry] = requested_length_cm;
  samples[entry] = sample;
  if (valid[entry] == 0) {
    valid[entry] = 1;
    ++valid_entry_count;
    update_tracker(valid_entry_count - 1, valid_entry_count);
  }
  return constructed;
}

double relative_difference(const double first, const double second) {
  if (first == second) {
    return 0.0;
  }
  const double scale = std::max(std::abs(first), std::abs(second));
  if (scale == 0.0) {
    return 0.0;
  }
  if (!std::isfinite(scale)) {
    return std::numeric_limits<double>::infinity();
  }
  return std::abs(first - second) / scale;
}

std::vector<std::vector<AdaptiveContext>> build_pilot_contexts(
    const std::vector<FlowSample>& samples,
    const std::vector<double>& frequencies, const double interval_length_cm,
    const std::vector<double>& image_scales,
    rff_profile::LongitudinalProfiler* profiler = nullptr) {
  std::vector<std::vector<AdaptiveContext>> contexts(
      samples.size(), std::vector<AdaptiveContext>(frequencies.size()));
  for (std::size_t frequency_index = 0;
       frequency_index < frequencies.size(); ++frequency_index) {
    const double frequency = frequencies[frequency_index];
    std::vector<SegmentOperator> operations;
    operations.reserve(samples.size());
    double pilot_intensity = 0.0;
    for (std::size_t i = 0; i < samples.size(); ++i) {
      contexts[i][frequency_index].incoming_intensity = pilot_intensity;
      const SegmentOperator operation =
          segment_operator(samples[i], frequency, interval_length_cm,
                           profiler,
                           rff_profile::OperatorPurpose::InitialPilot);
      operations.push_back(operation);
      contexts[i][frequency_index].pilot_interval_source =
          operation.source_contribution;
      contexts[i][frequency_index].pilot_interval_transmission =
          operation.transmission;
      pilot_intensity =
          operation.transmission * pilot_intensity +
          operation.source_contribution;
    }
    double foreground_transmission = 1.0;
    for (std::size_t i = samples.size(); i > 0; --i) {
      AdaptiveContext& context = contexts[i - 1][frequency_index];
      context.ray_intensity = pilot_intensity;
      context.ray_error_scale =
          std::max(pilot_intensity, image_scales[frequency_index]);
      context.foreground_transmission = foreground_transmission;
      foreground_transmission *= operations[i - 1].transmission;
    }
  }
  return contexts;
}

std::vector<std::vector<AdaptiveContext>> build_segment_pilot_contexts(
    const std::vector<AdaptiveSegment>& segments,
    const std::vector<double>& frequencies, const double length_scale_cm,
    const std::vector<double>& image_scales,
    rff_profile::LongitudinalProfiler* profiler = nullptr,
    rff_profile::OperatorPurpose purpose =
        rff_profile::OperatorPurpose::ReferenceContext,
    CachedOperatorPartition* cache = nullptr,
    const LongitudinalRayBudget* budget = nullptr,
    bool compression = false) {
  if (cache) {
      cache->resize_append(segments.size(), frequencies.size());
  }
  std::vector<std::vector<AdaptiveContext>> contexts(
      segments.size(), std::vector<AdaptiveContext>(frequencies.size()));
  for (std::size_t frequency_index = 0;
       frequency_index < frequencies.size(); ++frequency_index) {
    const double frequency = frequencies[frequency_index];
    std::vector<SegmentOperator> operations;
    operations.reserve(segments.size());
    double pilot_intensity = 0.0;
    for (std::size_t i = 0; i < segments.size(); ++i) {
      contexts[i][frequency_index].incoming_intensity = pilot_intensity;
      const SegmentOperator operation =
          cache
              ? cache->get(segments, i, frequency_index, frequency_index,
                           frequency,
                           (segments[i].upper - segments[i].lower) *
                               length_scale_cm,
                           purpose, profiler)
              : segment_operator(
                    segments[i].sample, frequency,
                    (segments[i].upper - segments[i].lower) * length_scale_cm,
                    profiler, purpose);
      operations.push_back(operation);
      contexts[i][frequency_index].pilot_interval_source =
          operation.source_contribution;
      contexts[i][frequency_index].pilot_interval_transmission =
          operation.transmission;
      pilot_intensity =
          operation.transmission * pilot_intensity +
          operation.source_contribution;
    }
    double foreground_transmission = 1.0;
    for (std::size_t i = segments.size(); i > 0; --i) {
      AdaptiveContext& context = contexts[i - 1][frequency_index];
      context.ray_intensity = pilot_intensity;
      context.ray_error_scale = budget
          ? budget->value(frequency_index, pilot_intensity, compression)
          : std::max(pilot_intensity, image_scales[frequency_index]);
      context.foreground_transmission = foreground_transmission;
      foreground_transmission *= operations[i - 1].transmission;
    }
  }
  return contexts;
}

bool refinement_criteria_pass(
    const FlowSample& center, const FlowSample& left,
    const FlowSample& right, const double interval_length,
    const double total_ray_length_cm, const double length_scale_cm,
    const std::vector<double>& frequencies,
    const std::vector<AdaptiveContext>& contexts, const double tolerance,
    std::vector<SegmentOperator>& left_operations,
    std::vector<SegmentOperator>& right_operations,
    bool& pilot_missed_emission,
    const bool detect_pilot_missed_emission = true,
    rff_profile::LongitudinalProfiler* profiler = nullptr,
    rff_profile::OperatorPurpose coarse_purpose =
        rff_profile::OperatorPurpose::RefinementCoarse,
    rff_profile::OperatorPurpose fine_purpose =
        rff_profile::OperatorPurpose::RefinementFine,
    CachedOperatorPartition* coarse_cache = nullptr,
    const std::vector<AdaptiveSegment>* coarse_segments = nullptr,
    const std::size_t coarse_segment_index = 0,
    double* fine_construction_length = nullptr,
    std::vector<double>* required_budget = nullptr) {
  bool passes = true;
  left_operations.clear();
  right_operations.clear();
  left_operations.reserve(frequencies.size());
  right_operations.reserve(frequencies.size());
  const double half_length_cm = interval_length * length_scale_cm * 0.5;
  if (fine_construction_length) *fine_construction_length = half_length_cm;
  const double interval_fraction =
      interval_length * length_scale_cm / total_ray_length_cm;
  for (std::size_t i = 0; i < frequencies.size(); ++i) {
    const double frequency = frequencies[i];
    const SegmentOperator coarse =
        coarse_cache && coarse_segments
            ? coarse_cache->get(*coarse_segments, coarse_segment_index, i, i,
                                frequency,
                                interval_length * length_scale_cm,
                                coarse_purpose, profiler)
            : segment_operator(center, frequency,
                               interval_length * length_scale_cm, profiler,
                               coarse_purpose);
    const SegmentOperator left_half =
        segment_operator(left, frequency, half_length_cm, profiler,
                         fine_purpose);
    const SegmentOperator right_half =
        segment_operator(right, frequency, half_length_cm, profiler,
                         fine_purpose);
    left_operations.push_back(left_half);
    right_operations.push_back(right_half);

    const double fine_transmission =
        right_half.transmission * left_half.transmission;
    const double fine_source =
        right_half.transmission * left_half.source_contribution +
        right_half.source_contribution;
    const AdaptiveContext& context = contexts[i];
    if (detect_pilot_missed_emission &&
        context.pilot_interval_source == 0.0 &&
        (coarse.source_contribution > 0.0 || fine_source > 0.0)) {
      pilot_missed_emission = true;
      return false;
    }
    const double local_error =
        context.foreground_transmission *
        (std::abs(coarse.source_contribution - fine_source) +
         std::abs(coarse.transmission - fine_transmission) *
             std::abs(context.incoming_intensity));
    const double local_budget =
        tolerance * context.ray_error_scale * interval_fraction;
    if (required_budget) {
      if (!(interval_fraction > 0.0) || !std::isfinite(local_error)) {
        throw std::runtime_error("invalid adaptive reference error estimate");
      }
      const double required = local_error / interval_fraction;
      if (!std::isfinite(required)) {
        throw std::runtime_error("adaptive reference error estimate overflow");
      }
      (*required_budget)[i] = std::max((*required_budget)[i], required);
    }
    if (local_error > local_budget) {
      passes = false;
    }
  }
  return passes;
}

void validate_and_copy_fields(const Grid& grid, FieldView* fields) {
  HostFieldView host_fields;
  if (fields != nullptr) {
    host_fields = Kokkos::create_mirror_view(*fields);
  }
  for (std::size_t i = 0; i < grid.nx; ++i) {
    for (std::size_t j = 0; j < grid.ny; ++j) {
      for (std::size_t k = 0; k < grid.nz; ++k) {
        const std::size_t cell = ((i * grid.ny + j) * grid.nz + k) * kFieldCount;
        for (std::size_t f = 0; f < kFieldCount; ++f) {
          const double value = grid.fields[cell + f];
          if (!std::isfinite(value)) {
            throw std::runtime_error("flow fields must contain finite values");
          }
          if ((f == 0 || f == 2 || f == 3) && value < 0.0) {
            throw std::runtime_error("density and abundances must be non-negative");
          }
          if (f == 1 && value < 0.0) {
            throw std::runtime_error("temperature must be non-negative");
          }
          if (f == 4 && (value < 0.0 || value > 1.0)) {
            throw std::runtime_error(
                "occultation mask values must be between zero and one");
          }
          if (fields != nullptr) {
            host_fields(i, j, k, f) = value;
          }
        }
        if (grid.fields[cell] > 0.0 && grid.fields[cell + 1] <= 0.0) {
          throw std::runtime_error(
              "temperature must be positive where density is non-zero");
        }
      }
    }
  }
  if (fields != nullptr) {
    Kokkos::deep_copy(*fields, host_fields);
  }
}

RaySampleView precompute_ray_samples(const Grid& grid, const FieldView& fields,
                                     const ViewGeometry& view,
                                     const Options& options,
                                     const bool has_occultation) {
  RaySampleView samples("ray_samples", view.nx, view.ny, view.nlos, 5);
  const double number_density0 = options.number_density_scale;
  const double temperature0 = options.temperature_scale;
  const std::size_t nx = grid.nx;
  const std::size_t ny = grid.ny;
  const std::size_t nz = grid.nz;
  const std::size_t image_ny = view.ny;
  const std::size_t nlos = view.nlos;
  const double x_min = grid.bounds[0];
  const double x_max = grid.bounds[1];
  const double y_min = grid.bounds[2];
  const double y_max = grid.bounds[3];
  const double z_min = grid.bounds[4];
  const double z_max = grid.bounds[5];
  const double dx = (x_max - x_min) / nx;
  const double dy = (y_max - y_min) / ny;
  const double dz = (z_max - z_min) / nz;
  const double u_min = view.u_min;
  const double v_min = view.v_min;
  const double s_min = view.s_min;
  const double du = view.du;
  const double dv = view.dv;
  const double ds = view.ds;
  const double ux = view.u.x;
  const double uy = view.u.y;
  const double uz = view.u.z;
  const double vx = view.v.x;
  const double vy = view.v.y;
  const double vz = view.v.z;
  const double losx = view.los.x;
  const double losy = view.los.y;
  const double losz = view.los.z;

  Kokkos::parallel_for(
      "precompute_ray_samples",
      Kokkos::RangePolicy<Kokkos::IndexType<std::size_t>>(
          0, view.nx * view.ny),
      KOKKOS_LAMBDA(const std::size_t pixel) {
        const std::size_t i = pixel / image_ny;
        const std::size_t j = pixel % image_ny;
        const double u_coord = u_min + (i + 0.5) * du;
        const double v_coord = v_min + (j + 0.5) * dv;
        for (std::size_t k = 0; k < nlos; ++k) {
          const double s_coord = s_min + (k + 0.5) * ds;
          const double x = ux * u_coord + vx * v_coord + losx * s_coord;
          const double y = uy * u_coord + vy * v_coord + losy * s_coord;
          const double z = uz * u_coord + vz * v_coord + losz * s_coord;
          const double occultation_mask =
              has_occultation
                  ? sample_field(fields, x, y, z, 4, nx, ny, nz, x_min, x_max,
                                 y_min, y_max, z_min, z_max, dx, dy, dz)
                  : 0.0;
          samples(i, j, k, 2) = occultation_mask;
          samples(i, j, k, 3) = 0.0;
          if (occultation_mask > 0.5) {
            samples(i, j, k, 0) = 0.0;
            samples(i, j, k, 1) = 0.0;
            continue;
          }
          const double density_ratio = sample_field(
              fields, x, y, z, 0, nx, ny, nz, x_min, x_max, y_min, y_max,
              z_min, z_max, dx, dy, dz);
          const double baryon_number_density =
              number_density0 * density_ratio;
          if (baryon_number_density == 0.0) {
            samples(i, j, k, 0) = 0.0;
            samples(i, j, k, 1) = 0.0;
            continue;
          }
          const double temperature_ratio = sample_field(
              fields, x, y, z, 1, nx, ny, nz, x_min, x_max, y_min, y_max,
              z_min, z_max, dx, dy, dz);
          const double electron_abundance = sample_field(
              fields, x, y, z, 2, nx, ny, nz, x_min, x_max, y_min, y_max,
              z_min, z_max, dx, dy, dz);
          const double ion_charge2_abundance = sample_field(
              fields, x, y, z, 3, nx, ny, nz, x_min, x_max, y_min, y_max,
              z_min, z_max, dx, dy, dz);
          const double temperature = temperature0 * temperature_ratio;
          const double electron_density =
              baryon_number_density * electron_abundance;
          const double ion_charge2_density =
              baryon_number_density * ion_charge2_abundance;
          samples(i, j, k, 0) = temperature;
          samples(i, j, k, 1) = electron_density * ion_charge2_density;
          samples(i, j, k, 3) =
              electron_abundance > 0.0
                  ? ion_charge2_abundance / electron_abundance
                  : 0.0;
        }
        double maximum_remaining_temperature = 0.0;
        for (std::size_t k = 0; k < nlos; ++k) {
          samples(i, j, k, 4) = maximum_remaining_temperature;
          const double temperature = samples(i, j, k, 0);
          if (temperature > maximum_remaining_temperature) {
            maximum_remaining_temperature = temperature;
          }
        }
      });
  Kokkos::fence();
  return samples;
}

std::vector<double> spectrum_frequencies(const Options& options) {
  std::vector<double> frequencies(options.frequency_count);
  const double log_min = std::log(options.frequency_min);
  const double log_max = std::log(options.frequency_max);
  for (std::size_t i = 0; i < options.frequency_count; ++i) {
    const double fraction =
        static_cast<double>(i) / (options.frequency_count - 1);
    frequencies[i] = std::exp(log_min + fraction * (log_max - log_min));
  }
  frequencies.front() = options.frequency_min;
  frequencies.back() = options.frequency_max;
  return frequencies;
}

std::vector<std::size_t> adaptive_reference_frequency_indices(
    const Options& options) {
  const auto count = options.reference_frequency_count;
  std::vector<std::size_t> indices;
  indices.reserve(count);
  // Round each ideal log-grid index independently, breaking ties upward.
  for (std::size_t i = 0; i < count; ++i) {
    const auto index = static_cast<std::size_t>(std::round(
        static_cast<long double>(i) * (options.frequency_count - 1) / (count - 1)));
    indices.push_back(index);
  }
  return indices;
}

std::vector<double> adaptive_reference_frequencies(const Options& options) {
  const auto spectrum = spectrum_frequencies(options);
  const auto indices = adaptive_reference_frequency_indices(options);
  std::vector<double> references;
  references.reserve(indices.size());
  for (const auto index : indices) references.push_back(spectrum[index]);
  return references;
}

template <typename Sampler>
std::vector<AdaptiveSegment> refine_reference_ray(
    const double s_min, const double s_max, const double base_step,
    const std::vector<double>& frequencies, const double length_scale_cm,
    const std::vector<double>& image_scales, const double tolerance,
    const std::size_t pilot_subdivisions, bool& pilot_missed_emission,
    Sampler&& sample_at) {
  std::vector<AdaptiveSegment> segments;
  const std::size_t interval_count = samples_for_span(s_max - s_min, base_step);
  const double interval_step = (s_max - s_min) / interval_count;
  const double ray_length_cm = (s_max - s_min) * length_scale_cm;
  if (interval_count >
      kMaximumAdaptiveSegmentsPerRay / pilot_subdivisions) {
    throw std::runtime_error(
        "adaptive pilot integration exceeds the segment limit");
  }
  const std::size_t pilot_count = interval_count * pilot_subdivisions;
  const double pilot_step = (s_max - s_min) / pilot_count;
  std::vector<FlowSample> pilot_samples;
  pilot_samples.reserve(pilot_count);
  double nearest_opaque = -std::numeric_limits<double>::infinity();
  for (std::size_t i = 0; i < pilot_count; ++i) {
    const double midpoint = s_min + (i + 0.5) * pilot_step;
    const FlowSample sample = sample_at(midpoint);
    if (sample.opaque) {
      nearest_opaque = midpoint;
    }
    pilot_samples.push_back(sample);
  }
  if (std::isfinite(nearest_opaque)) {
    throw OpaqueIntersectionDetected{nearest_opaque};
  }
  const std::vector<std::vector<AdaptiveContext>> fine_pilot_contexts =
      build_pilot_contexts(pilot_samples, frequencies,
                           pilot_step * length_scale_cm, image_scales);
  std::vector<std::vector<AdaptiveContext>> pilot_contexts(
      interval_count, std::vector<AdaptiveContext>(frequencies.size()));
  for (std::size_t interval = 0; interval < interval_count; ++interval) {
    const std::size_t first = interval * pilot_subdivisions;
    const std::size_t last = first + pilot_subdivisions - 1;
    for (std::size_t frequency_index = 0;
         frequency_index < frequencies.size(); ++frequency_index) {
      AdaptiveContext context = fine_pilot_contexts[first][frequency_index];
      context.foreground_transmission =
          fine_pilot_contexts[last][frequency_index].foreground_transmission;
      double interval_source = 0.0;
      double interval_transmission = 1.0;
      for (std::size_t sample = first; sample <= last; ++sample) {
        const AdaptiveContext& sample_context =
            fine_pilot_contexts[sample][frequency_index];
        interval_source =
            sample_context.pilot_interval_transmission * interval_source +
            sample_context.pilot_interval_source;
        interval_transmission *=
            sample_context.pilot_interval_transmission;
      }
      context.pilot_interval_source = interval_source;
      context.pilot_interval_transmission = interval_transmission;
      pilot_contexts[interval][frequency_index] = context;
    }
  }

  auto append_segment = [&](const double lower, const double upper,
                            const FlowSample& sample) {
    if (segments.size() >= kMaximumAdaptiveSegmentsPerRay) {
      throw std::runtime_error(
          "adaptive longitudinal ray exceeds the segment limit");
    }
    segments.push_back({lower, upper, sample});
  };
  auto refine = [&](auto&& self, const double lower, const double upper,
                    const int depth,
                    const std::vector<AdaptiveContext>& contexts) -> void {
    if (pilot_missed_emission) {
      return;
    }
    const double middle = lower + (upper - lower) * 0.5;
    const FlowSample center_sample = sample_at(middle);
    const double left_middle = lower + (middle - lower) * 0.5;
    const double right_middle = middle + (upper - middle) * 0.5;
    const FlowSample left_sample = sample_at(left_middle);
    const FlowSample right_sample = sample_at(right_middle);
    if (center_sample.opaque || left_sample.opaque || right_sample.opaque) {
      double nearest_opaque = -std::numeric_limits<double>::infinity();
      if (center_sample.opaque) {
        nearest_opaque = middle;
      }
      if (left_sample.opaque) {
        nearest_opaque = std::max(nearest_opaque, left_middle);
      }
      if (right_sample.opaque) {
        nearest_opaque = std::max(nearest_opaque, right_middle);
      }
      throw OpaqueIntersectionDetected{nearest_opaque};
    }
    std::vector<SegmentOperator> left_operations;
    std::vector<SegmentOperator> right_operations;
    const bool passes = refinement_criteria_pass(
        center_sample, left_sample, right_sample, upper - lower,
        ray_length_cm, length_scale_cm, frequencies, contexts, tolerance,
        left_operations, right_operations, pilot_missed_emission);
    if (passes) {
      append_segment(lower, middle, left_sample);
      append_segment(middle, upper, right_sample);
      return;
    }
    if (pilot_missed_emission) {
      return;
    }
    if (depth >= kMaximumAdaptiveDepth || !(middle > lower && middle < upper)) {
      throw std::runtime_error(
          "adaptive longitudinal refinement did not converge");
    }
    std::vector<AdaptiveContext> left_contexts(contexts.size());
    std::vector<AdaptiveContext> right_contexts(contexts.size());
    for (std::size_t i = 0; i < contexts.size(); ++i) {
      left_contexts[i] = contexts[i];
      left_contexts[i].foreground_transmission =
          contexts[i].foreground_transmission *
          right_operations[i].transmission;

      right_contexts[i] = contexts[i];
      right_contexts[i].incoming_intensity =
          left_operations[i].transmission *
              contexts[i].incoming_intensity +
          left_operations[i].source_contribution;
      right_contexts[i].foreground_transmission =
          contexts[i].foreground_transmission;
    }
    self(self, lower, middle, depth + 1, left_contexts);
    self(self, middle, upper, depth + 1, right_contexts);
  };

  for (std::size_t i = 0; i < interval_count; ++i) {
    const double lower = s_min + i * interval_step;
    const double upper = i + 1 == interval_count
                             ? s_max
                             : s_min + (i + 1) * interval_step;
    refine(refine, lower, upper, 0, pilot_contexts[i]);
    if (pilot_missed_emission) {
      return {};
    }
  }
  return segments;
}


template <typename Sampler>
void verify_reference_ray(std::vector<AdaptiveSegment>& segments,
                          const double ray_length_cm,
                          const std::vector<double>& frequencies,
                          const std::vector<double>& image_scales,
                          const double length_scale_cm,
                          const double tolerance, Sampler&& sample_at) {
  for (int iteration = 0; iteration <= kMaximumAdaptiveDepth; ++iteration) {
    const std::vector<std::vector<AdaptiveContext>> contexts =
        build_segment_pilot_contexts(segments, frequencies, length_scale_cm,
                                     image_scales);
    std::vector<AdaptiveSegment> refined;
    std::vector<AdaptiveSegment> probe_refined;
    refined.reserve(segments.size());
    probe_refined.reserve(segments.size() * 2);
    bool needs_refinement = false;
    for (std::size_t i = 0; i < segments.size(); ++i) {
      const AdaptiveSegment& segment = segments[i];
      const double middle =
          segment.lower + (segment.upper - segment.lower) * 0.5;
      const double left_middle = segment.lower + (middle - segment.lower) * 0.5;
      const double right_middle = middle + (segment.upper - middle) * 0.5;
      const FlowSample left_sample = sample_at(left_middle);
      const FlowSample right_sample = sample_at(right_middle);
      if (segment.sample.opaque || left_sample.opaque || right_sample.opaque) {
        double nearest_opaque = -std::numeric_limits<double>::infinity();
        if (segment.sample.opaque) {
          nearest_opaque = middle;
        }
        if (left_sample.opaque) {
          nearest_opaque = std::max(nearest_opaque, left_middle);
        }
        if (right_sample.opaque) {
          nearest_opaque = std::max(nearest_opaque, right_middle);
        }
        throw OpaqueIntersectionDetected{nearest_opaque};
      }
      probe_refined.push_back({segment.lower, middle, left_sample});
      probe_refined.push_back({middle, segment.upper, right_sample});

      const FlowSample& center_sample = segment.sample;
      std::vector<SegmentOperator> left_operations;
      std::vector<SegmentOperator> right_operations;
      bool pilot_missed_emission = false;
      if (refinement_criteria_pass(
              center_sample, left_sample, right_sample,
              segment.upper - segment.lower, ray_length_cm, length_scale_cm,
              frequencies, contexts[i], tolerance, left_operations,
              right_operations, pilot_missed_emission, false)) {
        refined.push_back(segment);
        continue;
      }

      const double split = middle;
      if (iteration == kMaximumAdaptiveDepth ||
          !(split > segment.lower && split < segment.upper)) {
        throw std::runtime_error(
            "adaptive longitudinal refinement did not converge");
      }
      if (refined.size() + (segments.size() - i) + 1 >
          kMaximumAdaptiveSegmentsPerRay) {
        throw std::runtime_error(
            "adaptive longitudinal ray exceeds the segment limit");
      }
      refined.push_back({segment.lower, split, left_sample});
      refined.push_back({split, segment.upper, right_sample});
      needs_refinement = true;
    }

    bool globally_converged = true;
    for (std::size_t i = 0; i < frequencies.size(); ++i) {
      const double current_intensity = integrate_adaptive_ray(
          segments, frequencies[i], length_scale_cm);
      const double refined_intensity = integrate_adaptive_ray(
          probe_refined, frequencies[i], length_scale_cm);
      const double absolute_budget =
          tolerance * contexts.front()[i].ray_error_scale;
      const double intensity_scale =
          std::max(std::abs(current_intensity), std::abs(refined_intensity));
      if (std::abs(current_intensity - refined_intensity) > absolute_budget ||
          (intensity_scale > absolute_budget &&
           relative_difference(current_intensity, refined_intensity) >
               tolerance)) {
        globally_converged = false;
        break;
      }
    }
    if (!needs_refinement && globally_converged) {
      return;
    }
    if (needs_refinement) {
      segments = std::move(refined);
    } else {
      if (probe_refined.size() > kMaximumAdaptiveSegmentsPerRay) {
        throw std::runtime_error(
            "adaptive longitudinal ray exceeds the segment limit");
      }
      segments = std::move(probe_refined);
    }
  }
  throw std::runtime_error(
      "adaptive longitudinal refinement did not converge");
}

bool merged_operator_matches(const std::vector<AdaptiveSegment>& reference,
                             const std::size_t begin, const std::size_t end,
                             const AdaptiveSegment& candidate,
                             const std::vector<double>& frequencies,
                             const std::vector<std::vector<AdaptiveContext>>&
                                 contexts,
                             const double total_ray_length_cm,
                             const double length_scale_cm,
                             const double tolerance,
                             rff_profile::LongitudinalProfiler* profiler =
                                 nullptr,
                              CachedOperatorPartition* existing_cache =
                                 nullptr,
                              std::vector<SegmentOperator>* candidate_operations =
                                 nullptr,
                              std::vector<double>* required_budget = nullptr) {
  const double interval_fraction =
      (reference[end - 1].upper - reference[begin].lower) *
      length_scale_cm / total_ray_length_cm;
  if (required_budget) required_budget->assign(frequencies.size(), 0.0);
  for (std::size_t frequency_index = 0;
       frequency_index < frequencies.size(); ++frequency_index) {
    const double frequency = frequencies[frequency_index];
    double reference_transmission = 1.0;
    double reference_source = 0.0;
    for (std::size_t i = begin; i < end; ++i) {
      const SegmentOperator operation =
          existing_cache
              ? existing_cache->get(
                    reference, i, frequency_index, frequency_index,
                    frequency,
                    (reference[i].upper - reference[i].lower) *
                        length_scale_cm,
                    rff_profile::OperatorPurpose::
                        CompressionExistingSegment,
                    profiler)
              : segment_operator(
                    reference[i].sample, frequency,
                    (reference[i].upper - reference[i].lower) *
                        length_scale_cm,
                    profiler,
                    rff_profile::OperatorPurpose::
                        CompressionExistingSegment);
      reference_source =
          operation.transmission * reference_source +
          operation.source_contribution;
      reference_transmission *= operation.transmission;
    }
    const SegmentOperator candidate_operation = segment_operator(
        candidate.sample, frequency,
        (candidate.upper - candidate.lower) * length_scale_cm, profiler,
        rff_profile::OperatorPurpose::CompressionCandidate);
    if (candidate_operations) {
      if (frequency_index == 0) candidate_operations->clear();
      candidate_operations->push_back(candidate_operation);
    }
    const AdaptiveContext& incoming =
        contexts[begin][frequency_index];
    const AdaptiveContext& outgoing =
        contexts[end - 1][frequency_index];
    const double local_budget =
        tolerance * incoming.ray_error_scale * interval_fraction;
    const double local_error =
        outgoing.foreground_transmission *
        (std::abs(reference_source -
                  candidate_operation.source_contribution) +
         std::abs(reference_transmission -
                  candidate_operation.transmission) *
             std::abs(incoming.incoming_intensity));
    if (required_budget) {
      if (!(interval_fraction > 0.0) || !std::isfinite(local_error)) {
        throw std::runtime_error("invalid compression error estimate");
      }
      const double required = local_error / interval_fraction;
      if (!std::isfinite(required)) {
        throw std::runtime_error("compression error estimate overflow");
      }
      (*required_budget)[frequency_index] = required;
    }
    if (local_error > local_budget) {
      return false;
    }
  }
  return true;
}

template <typename Sampler>
std::vector<AdaptiveSegment> compress_ray_segments(
    const std::vector<AdaptiveSegment>& reference,
    const std::vector<double>& frequencies,
    const std::vector<std::vector<AdaptiveContext>>& contexts,
    const double total_ray_length_cm, const double length_scale_cm,
    const double tolerance, Sampler&& sample_at) {
  std::vector<AdaptiveSegment> compressed;
  std::size_t begin = 0;
  while (begin < reference.size()) {
    if (reference[begin].sample.opaque) {
      compressed.push_back(reference[begin]);
      ++begin;
      continue;
    }
    std::size_t run_end = begin;
    while (run_end < reference.size() &&
           !reference[run_end].sample.opaque) {
      ++run_end;
    }
    std::size_t accepted_end = begin + 1;
    AdaptiveSegment accepted = reference[begin];
    for (std::size_t end = begin + 2; end <= run_end; ++end) {
      const double lower = reference[begin].lower;
      const double upper = reference[end - 1].upper;
      const AdaptiveSegment candidate{
          lower, upper, sample_at(lower + (upper - lower) * 0.5)};
      if (candidate.sample.opaque ||
          !merged_operator_matches(reference, begin, end, candidate,
                                   frequencies, contexts,
                                   total_ray_length_cm, length_scale_cm,
                                   tolerance)) {
        break;
      }
      accepted = candidate;
      accepted_end = end;
    }
    compressed.push_back(accepted);
    begin = accepted_end;
  }
  return compressed;
}

double integrate_adaptive_ray(const std::vector<AdaptiveSegment>& segments,
                              const double frequency,
                              const double length_scale_cm,
                              rff_profile::LongitudinalProfiler* profiler,
                              rff_profile::OperatorPurpose purpose,
                              CachedOperatorPartition* cache,
                              const std::size_t frequency_index) {
  double intensity = 0.0;
  double foreground_optical_depth = 0.0;
  for (std::size_t i = segments.size(); i > 0; --i) {
    const AdaptiveSegment& segment = segments[i - 1];
    if (segment.sample.opaque) {
      break;
    }
    const SegmentOperator operation =
        cache
            ? cache->get(segments, i - 1, frequency_index, frequency_index,
                         frequency,
                         (segment.upper - segment.lower) * length_scale_cm,
                         purpose, profiler)
            : segment_operator(
                  segment.sample, frequency,
                  (segment.upper - segment.lower) * length_scale_cm,
                  profiler, purpose);
    intensity += Kokkos::exp(-foreground_optical_depth) *
                 operation.source_contribution;
    foreground_optical_depth += operation.optical_depth;
  }
  return intensity;
}

AdaptiveRaySamples build_adaptive_ray_samples(
    const Grid& grid, const ViewGeometry& view, const Options& options,
    const std::vector<double>& frequencies) {
  const std::size_t pixel_count = view.nx * view.ny;
  std::vector<std::array<double, kAdaptiveSegmentFieldCount>> packed_segments;
  std::vector<std::size_t> host_offsets(pixel_count + 1, 0);
  const GridFieldAccessor fields{grid.fields.data(), grid.ny, grid.nz};
  const double ray_s_min = view.s_min;
  const double ray_s_max = view.s_min + view.nlos * view.ds;
  const double losx = view.los.x;
  const double losy = view.los.y;
  const double losz = view.los.z;
  const double ux = view.u.x;
  const double uy = view.u.y;
  const double uz = view.u.z;
  const double vx = view.v.x;
  const double vy = view.v.y;
  const double vz = view.v.z;
  const double x_min = grid.bounds[0];
  const double x_max = grid.bounds[1];
  const double y_min = grid.bounds[2];
  const double y_max = grid.bounds[3];
  const double z_min = grid.bounds[4];
  const double z_max = grid.bounds[5];
  const std::vector<double> image_scales =
      image_intensity_scales(grid, view, options, frequencies);

  for (std::size_t pixel = 0; pixel < pixel_count; ++pixel) {
    const std::size_t i = pixel / view.ny;
    const std::size_t j = pixel % view.ny;
    const double u_coord = view.u_min + (i + 0.5) * view.du;
    const double v_coord = view.v_min + (j + 0.5) * view.dv;
    const double origin_x = ux * u_coord + vx * v_coord;
    const double origin_y = uy * u_coord + vy * v_coord;
    const double origin_z = uz * u_coord + vz * v_coord;
    double clipped_min = ray_s_min;
    double clipped_max = ray_s_max;
    const std::array<double, 3> origins{{origin_x, origin_y, origin_z}};
    const std::array<double, 3> directions{{losx, losy, losz}};
    const std::array<double, 3> lower_bounds{{x_min, y_min, z_min}};
    const std::array<double, 3> upper_bounds{{x_max, y_max, z_max}};
    bool intersects_grid = true;
    for (std::size_t axis = 0; axis < 3; ++axis) {
      if (std::abs(directions[axis]) < 1.0e-14) {
        if (origins[axis] < lower_bounds[axis] ||
            origins[axis] > upper_bounds[axis]) {
          intersects_grid = false;
          break;
        }
        continue;
      }
      double first =
          (lower_bounds[axis] - origins[axis]) / directions[axis];
      double second =
          (upper_bounds[axis] - origins[axis]) / directions[axis];
      if (first > second) {
        std::swap(first, second);
      }
      clipped_min = std::max(clipped_min, first);
      clipped_max = std::min(clipped_max, second);
      if (clipped_min >= clipped_max) {
        intersects_grid = false;
        break;
      }
    }
    if (intersects_grid) {
      const auto sample_at = [&](const double s) {
        return sample_flow(fields, grid, options, origin_x + losx * s,
                           origin_y + losy * s, origin_z + losz * s);
      };
      double visible_min = clipped_min;
      bool has_visible_material = clip_to_nearest_opaque_boundary(
          clipped_min, clipped_max, view.ds, sample_at, visible_min);
      if (has_visible_material) {
        std::vector<AdaptiveSegment> reference;
        int occultation_recoveries = 0;
        while (true) {
          try {
            std::size_t pilot_subdivisions = 1;
            const std::size_t interval_count =
                samples_for_span(clipped_max - visible_min, view.ds);
            const std::size_t maximum_pilot_subdivisions =
                kMaximumAdaptiveSegmentsPerRay / interval_count;
            while (true) {
              bool pilot_missed_emission = false;
              reference = refine_reference_ray(
                  visible_min, clipped_max, view.ds, frequencies,
                  options.length_scale_cm, image_scales,
                  options.integration_tolerance, pilot_subdivisions,
                  pilot_missed_emission, sample_at);
              if (!pilot_missed_emission) {
                break;
              }
              if (pilot_subdivisions > maximum_pilot_subdivisions / 2) {
                throw std::runtime_error(
                    "adaptive pilot refinement could not resolve emission "
                    "missed by the initial pilot");
              }
              pilot_subdivisions *= 2;
            }
            verify_reference_ray(
                reference, (clipped_max - visible_min) *
                               options.length_scale_cm,
                frequencies, image_scales, options.length_scale_cm,
                options.integration_tolerance, sample_at);
            break;
          } catch (const OpaqueIntersectionDetected& intersection) {
            if (++occultation_recoveries > 8) {
              throw std::runtime_error(
                  "could not recover the nearest opaque boundary on an "
                  "adaptive ray");
            }
            double recovered_min = visible_min;
            const double recovery_spacing =
                view.ds / std::pow(2.0, occultation_recoveries);
            has_visible_material = clip_to_nearest_opaque_boundary(
                intersection.position, clipped_max, recovery_spacing,
                sample_at, recovered_min);
            if (!has_visible_material) {
              break;
            }
            visible_min = recovered_min;
          }
        }
        if (!has_visible_material) {
          host_offsets[pixel + 1] = packed_segments.size();
          continue;
        }
        const std::vector<std::vector<AdaptiveContext>> reference_contexts =
            build_segment_pilot_contexts(reference, frequencies,
                                         options.length_scale_cm,
                                         image_scales);
        const std::vector<AdaptiveSegment> compressed =
            compress_ray_segments(
                reference, frequencies, reference_contexts,
                (clipped_max - visible_min) * options.length_scale_cm,
                options.length_scale_cm,
                options.integration_tolerance, sample_at);
        bool compressed_is_accurate = true;
        for (std::size_t frequency_index = 0;
             frequency_index < frequencies.size(); ++frequency_index) {
          const double frequency = frequencies[frequency_index];
          const double reference_intensity = integrate_adaptive_ray(
              reference, frequency, options.length_scale_cm);
          const double compressed_intensity = integrate_adaptive_ray(
              compressed, frequency, options.length_scale_cm);
          const double verification_budget =
              options.integration_tolerance *
              reference_contexts.front()[frequency_index].ray_error_scale;
          const double verification_scale =
              std::max(std::abs(reference_intensity),
                       std::abs(compressed_intensity));
          if (std::abs(reference_intensity - compressed_intensity) >
                  verification_budget ||
              (verification_scale > verification_budget &&
               relative_difference(reference_intensity,
                                    compressed_intensity) >
                   options.integration_tolerance)) {
            compressed_is_accurate = false;
            break;
          }
        }
        const std::vector<AdaptiveSegment>& selected =
            compressed_is_accurate ? compressed : reference;
        double maximum_remaining_temperature = 0.0;
        for (const AdaptiveSegment& segment : selected) {
          packed_segments.push_back(
              {{segment.sample.temperature, segment.sample.emission_measure,
                segment.sample.ionic_charge,
                segment.upper - segment.lower,
                segment.sample.opaque ? 1.0 : 0.0,
                maximum_remaining_temperature,
                segment.lower}});
          if (!segment.sample.opaque &&
              segment.sample.temperature > maximum_remaining_temperature) {
            maximum_remaining_temperature = segment.sample.temperature;
          }
        }
      }
    }
    host_offsets[pixel + 1] = packed_segments.size();
  }

  AdaptiveSegmentView device_segments("adaptive_ray_segments",
                                      packed_segments.size(),
                                      kAdaptiveSegmentFieldCount);
  auto host_segments = Kokkos::create_mirror_view(device_segments);
  for (std::size_t i = 0; i < packed_segments.size(); ++i) {
    for (std::size_t field = 0; field < kAdaptiveSegmentFieldCount; ++field) {
      host_segments(i, field) = packed_segments[i][field];
    }
  }
  Kokkos::deep_copy(device_segments, host_segments);

  RayOffsetView device_offsets("adaptive_ray_offsets", pixel_count + 1);
  auto offsets = Kokkos::create_mirror_view(device_offsets);
  for (std::size_t i = 0; i < host_offsets.size(); ++i) {
    offsets(i) = host_offsets[i];
  }
  Kokkos::deep_copy(device_offsets, offsets);
  return {device_segments, device_offsets};
}

std::vector<FlowSample> evaluate_analytical_samples(
    const AnalyticalModel& model, const std::vector<Vector3>& positions,
    const Options& options,
    rff_profile::LongitudinalProfiler* profiler = nullptr,
    rff_profile::AnalyticalStage stage =
        rff_profile::AnalyticalStage::RecursiveRefinement) {
  if (positions.empty()) {
    return {};
  }
  if (profiler) {
    profiler->record_analytical_request(stage, positions.size());
  }
  rff_profile::ScopedAnalyticalTimer analytical_timer(profiler, stage);
  std::vector<double> density_values;
  std::vector<double> temperature_values;
  std::vector<double> electron_values;
  std::vector<double> ion_charge2_values;
  model.evaluate(positions, density_values, temperature_values, electron_values,
                 ion_charge2_values, profiler, stage);
  if (density_values.size() != positions.size() ||
      temperature_values.size() != positions.size() ||
      electron_values.size() != positions.size() ||
      ion_charge2_values.size() != positions.size()) {
    throw std::runtime_error(
        "analytical flow functions returned incompatible batch sizes");
  }

  std::vector<FlowSample> samples(positions.size());
  const auto normalization_start =
      profiler && profiler->detail
          ? std::chrono::steady_clock::now()
          : std::chrono::steady_clock::time_point{};
  for (std::size_t i = 0; i < positions.size(); ++i) {
    const double density_ratio = density_values[i];
    const double temperature_ratio = temperature_values[i];
    const double electron_abundance = electron_values[i];
    const double ion_charge2_abundance = ion_charge2_values[i];
    if (!std::isfinite(density_ratio) || density_ratio < 0.0 ||
        !std::isfinite(temperature_ratio) || temperature_ratio < 0.0 ||
        !std::isfinite(electron_abundance) || electron_abundance < 0.0 ||
        !std::isfinite(ion_charge2_abundance) ||
        ion_charge2_abundance < 0.0) {
      throw std::runtime_error(
          "analytical flow functions must return finite, non-negative values");
    }
    if (density_ratio > 0.0 && temperature_ratio <= 0.0) {
      throw std::runtime_error(
          "temperature must be positive where density is non-zero");
    }
    const double temperature =
        options.temperature_scale * temperature_ratio;
    const double baryon_density =
        options.number_density_scale * density_ratio;
    const double electron_density = baryon_density * electron_abundance;
    const double ion_charge2_density =
        baryon_density * ion_charge2_abundance;
    const double emission_measure = electron_density * ion_charge2_density;
    const double ionic_charge =
        electron_abundance > 0.0
            ? ion_charge2_abundance / electron_abundance
            : 0.0;
    if (!std::isfinite(temperature) || !std::isfinite(emission_measure) ||
        !std::isfinite(ionic_charge)) {
      throw std::runtime_error(
          "analytical flow values overflow physical normalization");
    }
    samples[i] = {temperature, emission_measure, ionic_charge, false};
  }
  if (profiler && profiler->detail) {
    profiler->record_category(
        8,
        static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - normalization_start)
                .count()));
  }
  return samples;
}

std::vector<double> analytical_intensity_scales(
    const Options& options, const std::vector<double>& frequencies) {
  const double reference_temperature = options.temperature_scale;
  const double reference_emission_measure =
      options.number_density_scale * options.number_density_scale;
  const double reference_path_cm =
      (options.ray_bounds[1] - options.ray_bounds[0]) *
      options.length_scale_cm;
  std::vector<double> scales;
  scales.reserve(frequencies.size());
  for (const double frequency : frequencies) {
    const double x_nu =
        kPlanck * frequency / (kBoltzmann * reference_temperature);
    const double alpha =
        kFreeFreeCoefficient / (frequency * frequency * frequency) *
        std::sqrt(1.0 / reference_temperature) *
        reference_emission_measure * one_minus_exp_negative(x_nu) *
        free_free_gaunt_factor(reference_temperature, frequency, 1.0);
    const double optical_depth = alpha * reference_path_cm;
    const double scale =
        planck_source_function(frequency, reference_temperature) *
        one_minus_exp_negative(optical_depth);
    scales.push_back(
        scale > 0.0 && std::isfinite(scale)
            ? scale
            : std::numeric_limits<double>::min());
  }
  return scales;
}

struct AnalyticalAdaptiveTrial {
  double lower = 0.0;
  double upper = 0.0;
  FlowSample center;
  int depth = 0;
  std::vector<AdaptiveContext> contexts;
};

struct AnalyticalAdaptiveRay {
  Vector3 origin{};
  double visible_min = 0.0;
  double domain_max = 0.0;
  bool visible = false;
  std::vector<AnalyticalAdaptiveTrial> active;
  std::vector<AdaptiveSegment> segments;
  CachedOperatorPartition operator_cache;
};

struct AnalyticalInitialInterval {
  double lower = 0.0;
  double upper = 0.0;
  std::size_t center_index = 0;
  std::size_t left_index = 0;
  std::size_t right_index = 0;
  std::vector<std::size_t> pilot_indices;
};

std::pair<double, double> initial_visible_interval(
    const Options& options, std::size_t index, double visible_min,
    double base_step) {
  const double domain_min = options.ray_bounds[0];
  const double lower = std::max(
      domain_min + static_cast<double>(index) * base_step, visible_min);
  const double upper = index + 1 == options.ray_samples
      ? options.ray_bounds[1]
      : domain_min + static_cast<double>(index + 1) * base_step;
  return {lower, upper};
}

double initial_pilot_coordinate(double lower, double upper,
                                std::size_t sample, std::size_t count) {
  return lower + (static_cast<double>(sample) + 0.5) *
                     (upper - lower) / count;
}

std::vector<AdaptiveRaySamples> build_globally_normalized_rays(
    const AnalyticalModel& model, const ImageGeometry& image,
    const Options& options,
    const std::vector<std::array<double, 2>>& ray_coordinates,
    const std::vector<double>& frequencies, const std::vector<double>& weights,
    rff_profile::LongitudinalProfiler* profiler,
    std::vector<LongitudinalRayDiagnostics>* output_diagnostics = nullptr);

std::vector<std::vector<AdaptiveSegment>> compress_analytical_rays(
    const AnalyticalModel& model, const ImageGeometry& image,
    const Options& options, std::vector<AnalyticalAdaptiveRay>& rays,
    const std::vector<double>& frequencies,
    const std::vector<double>& image_scales,
    rff_profile::LongitudinalProfiler* profiler = nullptr,
    std::size_t global_ray_offset = 0,
    const LongitudinalRayBudget* budget_policy = nullptr,
    LongitudinalRayDiagnostics* diagnostics = nullptr) {
  const std::size_t ray_count = rays.size();
  const auto compression_start =
      profiler ? std::chrono::steady_clock::now()
               : std::chrono::steady_clock::time_point{};
  std::vector<std::vector<AdaptiveSegment>> reference(ray_count);
  std::vector<std::vector<std::vector<AdaptiveContext>>> reference_contexts(
      ray_count);
  std::vector<std::vector<AdaptiveSegment>> compressed(ray_count);
  std::vector<CachedOperatorPartition> compressed_caches(ray_count);
  std::vector<CachedOperatorPartition> reference_caches(ray_count);
  for (std::size_t ray = 0; ray < ray_count; ++ray) {
    rays[ray].operator_cache.sort_segments(rays[ray].segments);
    reference[ray] = rays[ray].segments;
    if (diagnostics) diagnostics->reference_segments = reference[ray].size();
    if (profiler) {
      profiler->counters.reference_segments_before_compression +=
          reference[ray].size();
      if (profiler->detail) {
        profiler->ray(global_ray_offset + ray).reference_segments =
            reference[ray].size();
      }
    }
    compressed[ray] = reference[ray];
    reference_caches[ray] = std::move(rays[ray].operator_cache);
    if (!reference[ray].empty()) {
      reference_contexts[ray] = build_segment_pilot_contexts(
          reference[ray], frequencies, options.length_scale_cm, image_scales,
          profiler, rff_profile::OperatorPurpose::CompressionContext,
          &reference_caches[ray], budget_policy, true);
      if (budget_policy && diagnostics) {
        for (auto& context : reference_contexts[ray]) {
          for (std::size_t f = 0; f < frequencies.size(); ++f) {
            context[f].ray_error_scale =
                budget_policy->value(f, diagnostics->reference[f], true);
          }
        }
      }
    }
    compressed_caches[ray] = reference_caches[ray];
  }

  struct MergeCandidate {
    std::size_t ray;
    std::size_t first_segment;
  };
  for (int pass = 0;
       pass < kMaximumAdaptiveDepth &&
           (!budget_policy || options.longitudinal_compression_budget_fraction > 0.0);
       ++pass) {
    if (profiler) {
      ++profiler->counters.compression_passes;
      for (std::size_t ray = 0; ray < ray_count; ++ray) {
        if (profiler->detail) {
          ++profiler->ray(global_ray_offset + ray).compression_passes;
        }
      }
    }
    std::vector<Vector3> positions;
    std::vector<MergeCandidate> candidates;
    std::vector<std::vector<std::vector<AdaptiveContext>>> contexts(
        ray_count);
    std::vector<std::vector<bool>> accepted(ray_count);
    for (std::size_t ray = 0; ray < ray_count; ++ray) {
      const auto& segments = compressed[ray];
      accepted[ray].assign(segments.size() > 0 ? segments.size() - 1 : 0,
                           false);
      if (segments.size() < 2) {
        continue;
      }
      contexts[ray] = build_segment_pilot_contexts(
          segments, frequencies, options.length_scale_cm, image_scales,
          profiler, rff_profile::OperatorPurpose::CompressionContext,
          &compressed_caches[ray]);
      if (budget_policy) {
        for (auto& context : contexts[ray]) {
          for (std::size_t f = 0; f < frequencies.size(); ++f) {
            context[f].ray_error_scale =
                reference_contexts[ray].front()[f].ray_error_scale;
          }
        }
      }
      for (std::size_t first = 0; first + 1 < segments.size(); ++first) {
        if (profiler) ++profiler->counters.adjacent_segment_pairs_considered;
        if (segments[first].sample.opaque ||
            segments[first + 1].sample.opaque) {
          continue;
        }
        const double lower = segments[first].lower;
        const double upper = segments[first + 1].upper;
        const double middle = lower + (upper - lower) * 0.5;
        positions.push_back(
            {rays[ray].origin.x + image.los.x * middle,
             rays[ray].origin.y + image.los.y * middle,
             rays[ray].origin.z + image.los.z * middle});
        if (profiler) ++profiler->counters.candidate_midpoint_evaluations;
        candidates.push_back({ray, first});
      }
    }
    if (candidates.empty()) {
      break;
    }
    const std::vector<FlowSample> samples =
        evaluate_analytical_samples(
            model, positions, options, profiler,
            rff_profile::AnalyticalStage::Compression);
    std::vector<std::vector<AdaptiveSegment>> merged_candidates(ray_count);
    for (std::size_t ray = 0; ray < ray_count; ++ray) {
      merged_candidates[ray].resize(accepted[ray].size());
    }
    std::vector<std::vector<SegmentOperator>> merged_candidate_operators(
        ray_count);
    std::vector<std::vector<double>> merged_candidate_budgets(ray_count);
    for (std::size_t ray = 0; ray < ray_count; ++ray) {
      if (!options.disable_longitudinal_operator_cache) {
        merged_candidate_operators[ray].resize(
            accepted[ray].size() * frequencies.size());
      }
      if (diagnostics) {
        merged_candidate_budgets[ray].resize(
            accepted[ray].size() * frequencies.size());
      }
    }
    bool any_merge = false;
    std::vector<SegmentOperator> candidate_operations;
    candidate_operations.reserve(frequencies.size());
    std::vector<double> candidate_required;
    if (diagnostics) {
      candidate_required.reserve(frequencies.size());
      if (profiler) {
        std::uint64_t bytes = candidate_required.capacity() * sizeof(double);
        for (const auto& values : merged_candidate_budgets) {
          bytes += values.capacity() * sizeof(double);
        }
        profiler->counters.peak_compression_budget_scratch_bytes =
            std::max(profiler->counters.peak_compression_budget_scratch_bytes, bytes);
      }
    }
    for (std::size_t candidate_index = 0;
         candidate_index < candidates.size(); ++candidate_index) {
      if (profiler) ++profiler->counters.merger_candidates_assessed;
      const MergeCandidate& candidate = candidates[candidate_index];
      const auto& segments = compressed[candidate.ray];
      const std::size_t first = candidate.first_segment;
      const AdaptiveSegment merged{
          segments[first].lower, segments[first + 1].upper,
          samples[candidate_index]};
      const double total_ray_length_cm =
          (rays[candidate.ray].domain_max -
           rays[candidate.ray].visible_min) *
          options.length_scale_cm;
      if (merged_operator_matches(
              segments, first, first + 2, merged, frequencies,
              contexts[candidate.ray], total_ray_length_cm,
              options.length_scale_cm,
              budget_policy ? 1.0 : options.integration_tolerance,
              profiler,
              &compressed_caches[candidate.ray],
              &candidate_operations,
              diagnostics ? &candidate_required : nullptr)) {
        if (profiler) {
          ++profiler->counters.merger_candidates_satisfied;
        }
        accepted[candidate.ray][first] = true;
        merged_candidates[candidate.ray][first] = merged;
        if (!options.disable_longitudinal_operator_cache) {
          std::copy(candidate_operations.begin(), candidate_operations.end(),
                    merged_candidate_operators[candidate.ray].begin() +
                        first * frequencies.size());
        }
        if (diagnostics) {
          std::copy(candidate_required.begin(), candidate_required.end(),
                    merged_candidate_budgets[candidate.ray].begin() +
                        first * frequencies.size());
        }
        any_merge = true;
      }
    }
    if (!any_merge) {
      break;
    }
    if (profiler) ++profiler->counters.compression_passes_with_mergers;

    std::vector<CachedOperatorPartition> next_compressed_caches(ray_count);
    for (std::size_t ray = 0; ray < ray_count; ++ray) {
      next_compressed_caches[ray].enabled = compressed_caches[ray].enabled;
      next_compressed_caches[ray].attach(compressed_caches[ray].tracker);
      next_compressed_caches[ray].resize_replace(
          compressed[ray].size(), frequencies.size());
    }
    for (std::size_t ray = 0; ray < ray_count; ++ray) {
      std::vector<AdaptiveSegment> next;
      next.reserve(compressed[ray].size());
      std::size_t segment = 0;
      std::size_t next_segment = 0;
      while (segment < compressed[ray].size()) {
        if (segment + 1 < compressed[ray].size() &&
            accepted[ray][segment]) {
          if (segment + 1 < accepted[ray].size() &&
              accepted[ray][segment + 1]) {
            if (profiler) {
              ++profiler->counters.overlap_candidates_not_applied;
              if (profiler->detail) {
                ++profiler->ray(global_ray_offset + ray)
                      .overlap_candidates_not_applied;
              }
            }
          }
          if (profiler) {
            ++profiler->counters.mergers_applied;
            if (profiler->detail) {
              ++profiler->ray(global_ray_offset + ray).mergers_applied;
            }
          }
          next.push_back(merged_candidates[ray][segment]);
          for (std::size_t frequency = 0;
               frequency < frequencies.size(); ++frequency) {
            if (diagnostics) {
              diagnostics->compression_required[frequency] = std::max(
                  diagnostics->compression_required[frequency],
                  merged_candidate_budgets[ray][
                      segment * frequencies.size() + frequency]);
            }
            if (next_compressed_caches[ray].enabled) {
              next_compressed_caches[ray].set(
                  next, next_segment, frequency,
                  (next.back().upper - next.back().lower) *
                      options.length_scale_cm,
                  merged_candidate_operators[ray][
                      segment * frequencies.size() + frequency]);
            }
          }
          segment += 2;
          ++next_segment;
        } else {
          next.push_back(compressed[ray][segment]);
          for (std::size_t frequency = 0;
               frequency < frequencies.size(); ++frequency) {
            next_compressed_caches[ray].copy_entry(
                compressed_caches[ray], segment, next_segment, frequency);
          }
          ++segment;
          ++next_segment;
        }
      }
      next_compressed_caches[ray].truncate(next.size());
      compressed[ray] = std::move(next);
      compressed_caches[ray] = std::move(next_compressed_caches[ray]);
    }
  }

  if (profiler) {
    for (std::size_t ray = 0; ray < ray_count; ++ray) {
      profiler->counters.candidate_compressed_segments +=
          compressed[ray].size();
    }
  }
  for (std::size_t ray = 0; ray < ray_count; ++ray) {
    if (reference[ray].empty()) {
      continue;
    }
    for (std::size_t frequency_index = 0;
         frequency_index < frequencies.size(); ++frequency_index) {
      const double frequency = frequencies[frequency_index];
      const double reference_intensity = integrate_adaptive_ray(
          reference[ray], frequency, options.length_scale_cm,
          profiler,
          rff_profile::OperatorPurpose::FinalCompressionReference,
          &reference_caches[ray], frequency_index);
      const double compressed_intensity = integrate_adaptive_ray(
          compressed[ray], frequency, options.length_scale_cm,
          profiler,
          rff_profile::OperatorPurpose::FinalCompressionCandidate,
          &compressed_caches[ray], frequency_index);
      if (budget_policy &&
          (!std::isfinite(reference_intensity) || reference_intensity < 0.0 ||
           !std::isfinite(compressed_intensity) || compressed_intensity < 0.0)) {
        throw std::runtime_error("invalid compression intensity estimate");
      }
      const double budget = (budget_policy ? 1.0 : options.integration_tolerance) *
          reference_contexts[ray].front()[frequency_index].ray_error_scale;
      if (diagnostics) {
        diagnostics->compressed[frequency_index] = compressed_intensity;
        diagnostics->compression_budget[frequency_index] = budget;
      }
      if (profiler) ++profiler->counters.global_compression_comparisons;
      if (std::abs(reference_intensity - compressed_intensity) > budget) {
        if (diagnostics) {
          diagnostics->compressed = diagnostics->reference;
          diagnostics->selected_segments = reference[ray].size();
          std::fill(diagnostics->compression_required.begin(),
                    diagnostics->compression_required.end(), 0.0);
          for (std::size_t f = 0; f < frequencies.size(); ++f) {
            diagnostics->compression_budget[f] =
                budget_policy->value(f, diagnostics->reference[f], true);
          }
        }
        if (profiler) {
          ++profiler->counters.global_compression_failures;
          ++profiler->counters.compression_fallbacks;
          profiler->counters.final_retained_segments +=
              reference[ray].size();
        }
        if (profiler) {
          profiler->record_stage(
              rff_profile::Stage::Compression,
              static_cast<std::uint64_t>(
                  std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now() - compression_start)
                      .count()));
        }
        return reference;
      }
    }
  }
  if (profiler) {
    for (std::size_t ray = 0; ray < ray_count; ++ray) {
      profiler->counters.final_retained_segments += compressed[ray].size();
    }
  }
  if (diagnostics) diagnostics->selected_segments = compressed.front().size();
  if (profiler) {
    profiler->record_stage(
        rff_profile::Stage::Compression,
        static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - compression_start)
                .count()));
  }
  return compressed;
}

AdaptiveRaySamples build_adaptive_analytical_ray_samples(
    const AnalyticalModel& model, const ImageGeometry& image,
    const Options& options,
    const std::vector<std::array<double, 2>>& ray_coordinates,
    const std::vector<double>& frequencies,
    rff_profile::LongitudinalProfiler* profiler = nullptr,
    bool top_level = true,
    std::size_t global_ray_offset = 0,
    const LongitudinalRayBudget* budget_policy = nullptr,
    LongitudinalRayDiagnostics* diagnostics = nullptr,
    bool count_ray_geometry = true,
    const std::vector<double>* quadrature_weights = nullptr,
    std::vector<LongitudinalRayDiagnostics>* batch_diagnostics = nullptr) {
  const std::size_t ray_count = ray_coordinates.size();
  std::vector<std::size_t> visible_ray_ids;
  if (top_level && profiler) {
    const std::uint64_t submitted = ray_count;
    profiler->counters.rays_submitted += submitted;
  }
  if (top_level && profiler) {
    profiler->begin_total();
  }
  const auto ray_construction_start =
      profiler && profiler->detail
          ? std::chrono::steady_clock::now()
          : std::chrono::steady_clock::time_point{};
  const bool global_normalization =
      top_level && options.longitudinal_error_normalization == "pilot_image_mean";
  if (ray_count > 1 || global_normalization) {
    std::vector<AdaptiveRaySamples> normalized_rays;
    if (global_normalization) {
      const double area = image.du * image.dv *
                          options.length_scale_cm * options.length_scale_cm;
      if (!quadrature_weights && (!(area > 0.0) || !std::isfinite(area))) {
        throw std::runtime_error("invalid image quadrature area");
      }
      const std::vector<double> regular_weights =
          quadrature_weights ? std::vector<double>{} :
                               std::vector<double>(ray_count, area);
      normalized_rays = build_globally_normalized_rays(
          model, image, options, ray_coordinates, frequencies,
          quadrature_weights ? *quadrature_weights : regular_weights, profiler,
          batch_diagnostics);
    }
    std::vector<std::array<double, kAdaptiveSegmentFieldCount>>
        packed_segments;
    std::vector<std::size_t> host_offsets(ray_count + 1, 0);
    for (std::size_t ray = 0; ray < ray_count; ++ray) {
      if (profiler) profiler->current_ray = global_ray_offset + ray;
      const AdaptiveRaySamples single_ray = global_normalization
          ? normalized_rays[ray]
          : build_adaptive_analytical_ray_samples(
                model, image, options, {ray_coordinates[ray]}, frequencies,
                profiler, false, global_ray_offset + ray);
      const auto host_segments = Kokkos::create_mirror_view_and_copy(
          Kokkos::HostSpace(), single_ray.segments);
      const auto host_offsets_view = Kokkos::create_mirror_view_and_copy(
          Kokkos::HostSpace(), single_ray.offsets);
      const std::size_t segment_count = host_offsets_view(1);
      if (profiler) {
        profiler->counters.host_mirror_creation_requests += 2;
        profiler->counters.mirror_view_and_copy_calls += 2;
        profiler->counters.maximum_individual_ray_segments =
            std::max(profiler->counters.maximum_individual_ray_segments,
                     static_cast<std::uint64_t>(segment_count));
        profiler->counters.logical_payload_bytes +=
            segment_count * kAdaptiveSegmentFieldCount * sizeof(double);
      }
      if (segment_count >
          std::numeric_limits<std::size_t>::max() -
              packed_segments.size()) {
        throw std::runtime_error(
            "adaptive analytical ray segment count overflows");
      }
      for (std::size_t segment = 0; segment < segment_count; ++segment) {
        std::array<double, kAdaptiveSegmentFieldCount> packed;
        for (std::size_t field = 0;
             field < kAdaptiveSegmentFieldCount; ++field) {
          packed[field] = host_segments(segment, field);
        }
        packed_segments.push_back(packed);
      }
      host_offsets[ray + 1] = packed_segments.size();
      if (profiler && profiler->detail) {
        profiler->ray(global_ray_offset + ray).segments =
            host_offsets[ray + 1] - host_offsets[ray];
      }
    }

    const auto global_packing_start =
        profiler ? std::chrono::steady_clock::now()
                 : std::chrono::steady_clock::time_point{};
    AdaptiveSegmentView device_segments(
        "adaptive_analytical_ray_segments", packed_segments.size(),
        kAdaptiveSegmentFieldCount);
    if (profiler) {
       ++profiler->counters.global_segment_view_allocations;
      ++profiler->counters.host_mirror_creation_requests;
      profiler->counters.logical_payload_bytes +=
          packed_segments.size() * kAdaptiveSegmentFieldCount * sizeof(double);
      profiler->counters.total_final_packed_segments =
          packed_segments.size();
    }
    auto host_segment_view = Kokkos::create_mirror_view(device_segments);
    for (std::size_t i = 0; i < packed_segments.size(); ++i) {
      for (std::size_t field = 0; field < kAdaptiveSegmentFieldCount;
           ++field) {
        host_segment_view(i, field) = packed_segments[i][field];
      }
    }
    Kokkos::deep_copy(device_segments, host_segment_view);
    if (profiler) ++profiler->counters.deep_copy_calls;

    RayOffsetView device_offsets("adaptive_analytical_ray_offsets",
                                 ray_count + 1);
    if (profiler) {
       ++profiler->counters.global_offset_view_allocations;
      ++profiler->counters.host_mirror_creation_requests;
      profiler->counters.logical_payload_bytes +=
          (ray_count + 1) * sizeof(std::size_t);
    }
    auto host_offset_view = Kokkos::create_mirror_view(device_offsets);
    for (std::size_t i = 0; i < host_offsets.size(); ++i) {
      host_offset_view(i) = host_offsets[i];
    }
    Kokkos::deep_copy(device_offsets, host_offset_view);
    if (profiler) {
      profiler->record_stage(
          rff_profile::Stage::GlobalPacking,
          static_cast<std::uint64_t>(
              std::chrono::duration_cast<std::chrono::nanoseconds>(
                  std::chrono::steady_clock::now() - global_packing_start)
                  .count()));
    }
    if (profiler) ++profiler->counters.deep_copy_calls;
    if (top_level && profiler) profiler->end_total();
    return {device_segments, device_offsets};
  }
  const std::vector<double> image_scales = budget_policy
      ? std::vector<double>(frequencies.size(), 0.0)
      : analytical_intensity_scales(options, frequencies);
  const double domain_min = options.ray_bounds[0];
  const double domain_max = options.ray_bounds[1];
  const double base_step =
      (domain_max - domain_min) / static_cast<double>(options.ray_samples);
  if (!(base_step > 0.0) || !std::isfinite(base_step)) {
    throw std::runtime_error(
        "adaptive ray interval length is not finite and positive");
  }
  const auto ray_geometry_start =
      profiler ? std::chrono::steady_clock::now()
               : std::chrono::steady_clock::time_point{};

  std::size_t pilot_subdivisions = 1;
  while (true) {
    visible_ray_ids.clear();
    const bool first_pilot_attempt = pilot_subdivisions == 1;
    if (options.ray_samples >
        kMaximumAdaptiveSegmentsPerRay / pilot_subdivisions) {
      throw std::runtime_error(
          "adaptive pilot integration exceeds the segment limit");
    }
    const std::size_t samples_per_base_interval = pilot_subdivisions + 3;
    if (ray_count >
        std::numeric_limits<std::size_t>::max() / options.ray_samples /
            samples_per_base_interval) {
      throw std::runtime_error(
          "adaptive pilot sample count overflows addressable memory");
    }
    std::vector<CachedOperatorPartition::Tracker> cache_trackers(ray_count);
    std::vector<AnalyticalAdaptiveRay> rays(ray_count);
    std::vector<std::vector<AnalyticalInitialInterval>> initial_intervals(
        ray_count);
    std::vector<Vector3> initial_positions;
    for (std::size_t ray = 0; ray < ray_count; ++ray) {
      if (profiler) profiler->current_ray = global_ray_offset + ray;
      const double u_coordinate = ray_coordinates[ray][0];
      const double v_coordinate = ray_coordinates[ray][1];
      AnalyticalAdaptiveRay& state = rays[ray];
      cache_trackers[ray].profiler = profiler;
      state.operator_cache.attach(&cache_trackers[ray]);
      state.operator_cache.enabled =
          !options.disable_longitudinal_operator_cache;
      state.origin = {
          image.u.x * u_coordinate + image.v.x * v_coordinate,
          image.u.y * u_coordinate + image.v.y * v_coordinate,
          image.u.z * u_coordinate + image.v.z * v_coordinate};
      state.domain_max = domain_max;
      state.visible = visible_ray_interval(
          state.origin, image.los, model.opaque_objects, domain_min,
          domain_max, state.visible_min);
      if (!state.visible) {
        if (profiler && first_pilot_attempt && count_ray_geometry) {
          ++profiler->counters.occulted_rays;
        }
        continue;
      }
      if (profiler && first_pilot_attempt && count_ray_geometry) {
        ++profiler->counters.visible_rays;
        if (profiler->detail) {
          profiler->ray(global_ray_offset + ray).visible = 1;
        }
      }
      visible_ray_ids.push_back(global_ray_offset + ray);

      for (std::size_t base_index = 0; base_index < options.ray_samples;
           ++base_index) {
        const auto [lower, upper] = initial_visible_interval(
            options, base_index, state.visible_min, base_step);
        if (!(upper > lower)) {
          if (profiler) ++profiler->counters.discarded_visible_intervals;
          continue;
        }
        if (profiler) ++profiler->counters.initial_intervals;
        const double middle = lower + (upper - lower) * 0.5;
        AnalyticalInitialInterval interval;
        interval.lower = lower;
        interval.upper = upper;
        interval.center_index = initial_positions.size();
        initial_positions.push_back(
            {state.origin.x + image.los.x * middle,
             state.origin.y + image.los.y * middle,
             state.origin.z + image.los.z * middle});
        if (profiler) ++profiler->counters.initial_midpoint_requests;
        const double left_middle = lower + (middle - lower) * 0.5;
        interval.left_index = initial_positions.size();
        initial_positions.push_back(
            {state.origin.x + image.los.x * left_middle,
             state.origin.y + image.los.y * left_middle,
             state.origin.z + image.los.z * left_middle});
        if (profiler) ++profiler->counters.initial_quarter_point_requests;
        const double right_middle = middle + (upper - middle) * 0.5;
        interval.right_index = initial_positions.size();
        initial_positions.push_back(
            {state.origin.x + image.los.x * right_middle,
             state.origin.y + image.los.y * right_middle,
             state.origin.z + image.los.z * right_middle});
        if (profiler) ++profiler->counters.initial_quarter_point_requests;
        interval.pilot_indices.reserve(pilot_subdivisions);
        for (std::size_t pilot = 0; pilot < pilot_subdivisions; ++pilot) {
          const double pilot_s = initial_pilot_coordinate(
              lower, upper, pilot, pilot_subdivisions);
          interval.pilot_indices.push_back(initial_positions.size());
          initial_positions.push_back(
              {state.origin.x + image.los.x * pilot_s,
               state.origin.y + image.los.y * pilot_s,
               state.origin.z + image.los.z * pilot_s});
          if (profiler) ++profiler->counters.initial_pilot_point_requests;
        }
        if (profiler) {
          profiler->counters.pilot_subintervals += pilot_subdivisions;
          profiler->counters.maximum_pilot_subdivision =
              std::max(profiler->counters.maximum_pilot_subdivision,
                       static_cast<std::uint64_t>(pilot_subdivisions));
        }
        initial_intervals[ray].push_back(std::move(interval));
      }
    }

    if (profiler) {
      profiler->record_stage(
          rff_profile::Stage::RayGeometry,
          static_cast<std::uint64_t>(
              std::chrono::duration_cast<std::chrono::nanoseconds>(
                  std::chrono::steady_clock::now() - ray_geometry_start)
                  .count()));
    }
    const auto initial_sampling_start =
        profiler ? std::chrono::steady_clock::now()
                 : std::chrono::steady_clock::time_point{};
    if (profiler) {
      profiler->counters.pilot_attempts += visible_ray_ids.size();
      if (profiler->detail) {
        for (const std::size_t ray_index : visible_ray_ids) {
          ++profiler->ray(ray_index).pilot_attempts;
        }
      }
    }
    const std::vector<FlowSample> initial_samples =
        evaluate_analytical_samples(
            model, initial_positions, options, profiler,
            rff_profile::AnalyticalStage::InitialPilot);
    if (profiler) {
      profiler->record_stage(
          rff_profile::Stage::InitialSampling,
          static_cast<std::uint64_t>(
              std::chrono::duration_cast<std::chrono::nanoseconds>(
                  std::chrono::steady_clock::now() - initial_sampling_start)
                  .count()));
    }
    const auto pilot_integration_start =
        profiler ? std::chrono::steady_clock::now()
                 : std::chrono::steady_clock::time_point{};
    bool pilot_missed_emission = false;
    std::size_t missed_pilot_ray = global_ray_offset + ray_count;
    auto assess_trial = [&](const std::size_t ray_index, const double lower,
                            const double upper, const FlowSample& center,
                            const FlowSample& left, const FlowSample& right,
                            const int depth,
                            const std::vector<AdaptiveContext>& contexts,
                            std::vector<AnalyticalAdaptiveTrial>& next) {
      AnalyticalAdaptiveRay& ray = rays[ray_index];
      std::vector<SegmentOperator> left_operations;
      std::vector<SegmentOperator> right_operations;
      bool missed_emission = false;
      const double ray_length_cm =
          (domain_max - ray.visible_min) * options.length_scale_cm;
      const bool passes = refinement_criteria_pass(
          center, left, right, upper - lower, ray_length_cm,
          options.length_scale_cm, frequencies, contexts,
          budget_policy ? 1.0 : options.integration_tolerance,
          left_operations, right_operations,
          missed_emission, true, profiler);
      if (profiler) {
        ++profiler->counters.refinement_trials;
        if (profiler->detail) {
          ++profiler->ray(global_ray_offset + ray_index).refinement_trials;
        }
        profiler->counters.maximum_refinement_depth =
            std::max(profiler->counters.maximum_refinement_depth,
                     static_cast<std::uint64_t>(depth));
      }
      if (missed_emission) {
        if (profiler) ++profiler->counters.aborted_trials;
        pilot_missed_emission = true;
        missed_pilot_ray = global_ray_offset + ray_index;
        return;
      }
      const double middle = lower + (upper - lower) * 0.5;
      if (passes) {
        if (profiler) {
          ++profiler->counters.accepted_trials;
          profiler->counters.segments_accepted += 2;
        }
        if (ray.segments.size() + 2 > kMaximumAdaptiveSegmentsPerRay) {
          throw std::runtime_error(
              "adaptive longitudinal ray exceeds the segment limit");
        }
        const std::size_t left_index = ray.segments.size();
        ray.segments.push_back({lower, middle, left, depth + 1});
        ray.segments.push_back({middle, upper, right, depth + 1});
        ray.operator_cache.enabled =
            !options.disable_longitudinal_operator_cache;
        ray.operator_cache.resize_append(ray.segments.size(), frequencies.size());
        const double half_length_cm =
            (upper - lower) * options.length_scale_cm * 0.5;
        for (std::size_t frequency_index = 0;
             frequency_index < frequencies.size(); ++frequency_index) {
          ray.operator_cache.set(ray.segments, left_index,
                                 frequency_index, half_length_cm,
                                 left_operations[frequency_index]);
          ray.operator_cache.set(ray.segments, left_index + 1,
                                 frequency_index, half_length_cm,
                                 right_operations[frequency_index]);
        }
        return;
      }
      if (profiler) ++profiler->counters.rejected_trials;
      if (depth >= kMaximumAdaptiveDepth ||
          !(middle > lower && middle < upper)) {
        throw std::runtime_error(
            "adaptive longitudinal refinement did not converge");
      }
      AnalyticalAdaptiveTrial left_trial{
          lower, middle, left, depth + 1, contexts};
      AnalyticalAdaptiveTrial right_trial{
          middle, upper, right, depth + 1, contexts};
      if (profiler) profiler->counters.child_trials_created += 2;
      for (std::size_t frequency = 0; frequency < frequencies.size();
           ++frequency) {
        AdaptiveContext& left_context = left_trial.contexts[frequency];
        left_context.foreground_transmission *=
            right_operations[frequency].transmission;

        AdaptiveContext& right_context = right_trial.contexts[frequency];
        right_context.incoming_intensity =
            left_operations[frequency].transmission *
                contexts[frequency].incoming_intensity +
            left_operations[frequency].source_contribution;
      }
      next.push_back(std::move(left_trial));
      next.push_back(std::move(right_trial));
    };

    for (std::size_t ray = 0; ray < ray_count; ++ray) {
      const auto& intervals = initial_intervals[ray];
      if (intervals.empty()) {
        continue;
      }
      std::vector<std::vector<AdaptiveContext>> contexts(
          intervals.size(), std::vector<AdaptiveContext>(frequencies.size()));
      for (std::size_t frequency_index = 0;
           frequency_index < frequencies.size(); ++frequency_index) {
        const double frequency = frequencies[frequency_index];
        double incoming_intensity = 0.0;
        for (std::size_t i = 0; i < intervals.size(); ++i) {
          const AnalyticalInitialInterval& interval = intervals[i];
          AdaptiveContext& context = contexts[i][frequency_index];
          context.incoming_intensity = incoming_intensity;
          double interval_source = 0.0;
          double interval_transmission = 1.0;
          const double pilot_length_cm =
              (interval.upper - interval.lower) /
              pilot_subdivisions * options.length_scale_cm;
          for (const std::size_t sample_index : interval.pilot_indices) {
            const SegmentOperator operation = segment_operator(
                initial_samples[sample_index], frequency, pilot_length_cm,
                profiler, rff_profile::OperatorPurpose::InitialPilot);
            interval_source =
                operation.transmission * interval_source +
                operation.source_contribution;
            interval_transmission *= operation.transmission;
          }
          context.pilot_interval_source = interval_source;
          context.pilot_interval_transmission = interval_transmission;
          incoming_intensity =
              interval_transmission * incoming_intensity + interval_source;
        }
        const double ray_intensity =
            std::max(incoming_intensity, image_scales[frequency_index]);
        double foreground_transmission = 1.0;
        for (std::size_t i = intervals.size(); i > 0; --i) {
          AdaptiveContext& context = contexts[i - 1][frequency_index];
          context.ray_intensity = incoming_intensity;
          context.ray_error_scale = budget_policy
              ? budget_policy->value(frequency_index, incoming_intensity, false)
              : ray_intensity;
          context.foreground_transmission = foreground_transmission;
          foreground_transmission *= context.pilot_interval_transmission;
        }
      }
      for (std::size_t i = 0; i < intervals.size(); ++i) {
        const AnalyticalInitialInterval& interval = intervals[i];
        assess_trial(ray, interval.lower, interval.upper,
                     initial_samples[interval.center_index],
                     initial_samples[interval.left_index],
                     initial_samples[interval.right_index], 0, contexts[i],
                     rays[ray].active);
        if (pilot_missed_emission) {
          break;
        }
      }
      if (pilot_missed_emission) {
        break;
      }
    }

    if (profiler) {
      profiler->record_stage(
          rff_profile::Stage::PilotIntegration,
          static_cast<std::uint64_t>(
              std::chrono::duration_cast<std::chrono::nanoseconds>(
                  std::chrono::steady_clock::now() - pilot_integration_start)
                  .count()));
    }
    const auto adaptive_refinement_start =
        profiler ? std::chrono::steady_clock::now()
                 : std::chrono::steady_clock::time_point{};
    while (!pilot_missed_emission) {
      bool has_active_trials = false;
      std::vector<Vector3> probe_positions;
      struct TrialProbe {
        std::size_t ray;
        std::size_t trial;
        std::size_t left_index;
        std::size_t right_index;
      };
      std::vector<TrialProbe> probes;
      for (std::size_t ray = 0; ray < ray_count; ++ray) {
        for (std::size_t trial = 0; trial < rays[ray].active.size(); ++trial) {
          has_active_trials = true;
          const AnalyticalAdaptiveTrial& active = rays[ray].active[trial];
          const double middle =
              active.lower + (active.upper - active.lower) * 0.5;
          const double left_middle =
              active.lower + (middle - active.lower) * 0.5;
          const double right_middle =
              middle + (active.upper - middle) * 0.5;
          const std::size_t left_index = probe_positions.size();
          probe_positions.push_back(
              {rays[ray].origin.x + image.los.x * left_middle,
               rays[ray].origin.y + image.los.y * left_middle,
               rays[ray].origin.z + image.los.z * left_middle});
          const std::size_t right_index = probe_positions.size();
          probe_positions.push_back(
              {rays[ray].origin.x + image.los.x * right_middle,
               rays[ray].origin.y + image.los.y * right_middle,
               rays[ray].origin.z + image.los.z * right_middle});
          probes.push_back({ray, trial, left_index, right_index});
        }
      }
      if (profiler && has_active_trials) {
        ++profiler->counters.refinement_rounds;
        std::uint64_t active_count = 0;
        for (std::size_t ray = 0; ray < ray_count; ++ray) {
          active_count += rays[ray].active.size();
        }
        profiler->counters.maximum_active_trials =
            std::max(profiler->counters.maximum_active_trials, active_count);
      }
      if (!has_active_trials) {
        break;
      }
      const std::vector<FlowSample> probe_samples =
          evaluate_analytical_samples(
              model, probe_positions, options, profiler,
              rff_profile::AnalyticalStage::RecursiveRefinement);
      std::vector<std::vector<AnalyticalAdaptiveTrial>> next_active(ray_count);
      for (const TrialProbe& probe : probes) {
        const AnalyticalAdaptiveTrial& trial =
            rays[probe.ray].active[probe.trial];
        assess_trial(probe.ray, trial.lower, trial.upper, trial.center,
                     probe_samples[probe.left_index],
                     probe_samples[probe.right_index], trial.depth,
                     trial.contexts, next_active[probe.ray]);
        if (pilot_missed_emission) {
          break;
        }
      }
      if (pilot_missed_emission) {
        break;
      }
      for (std::size_t ray = 0; ray < ray_count; ++ray) {
        if (rays[ray].segments.size() + next_active[ray].size() >
            kMaximumAdaptiveSegmentsPerRay) {
          throw std::runtime_error(
              "adaptive longitudinal ray exceeds the segment limit");
        }
        rays[ray].active = std::move(next_active[ray]);
      }
    }
    if (profiler) {
      profiler->record_stage(
          rff_profile::Stage::AdaptiveRefinement,
          static_cast<std::uint64_t>(
              std::chrono::duration_cast<std::chrono::nanoseconds>(
                  std::chrono::steady_clock::now() - adaptive_refinement_start)
                  .count()));
    }

    if (pilot_missed_emission) {
      if (profiler) {
        ++profiler->counters.pilot_restarts;
        ++profiler->counters.pilot_failures;
        if (missed_pilot_ray < ray_count + global_ray_offset) {
          if (profiler->detail) {
            ++profiler->ray(missed_pilot_ray).pilot_restarts;
          }
        }
      }
      const std::size_t maximum_pilot_subdivisions =
          kMaximumAdaptiveSegmentsPerRay / options.ray_samples;
      if (pilot_subdivisions > (maximum_pilot_subdivisions - 1) / 2) {
        throw std::runtime_error(
            "adaptive pilot refinement could not resolve emission missed "
            "by the initial pilot");
      }
      pilot_subdivisions = pilot_subdivisions * 2 + 1;
      continue;
    }

    bool restart_with_finer_pilot = false;
    bool reference_converged = false;
    const auto reference_verification_start =
        profiler ? std::chrono::steady_clock::now()
                 : std::chrono::steady_clock::time_point{};
    for (int iteration = 0; iteration <= kMaximumAdaptiveDepth; ++iteration) {
      if (profiler) ++profiler->counters.reference_verification_iterations;
      std::vector<std::vector<std::vector<AdaptiveContext>>> contexts(
          ray_count);
      std::vector<Vector3> verification_positions;
      struct VerificationProbe {
        std::size_t ray;
        std::size_t segment;
        std::size_t left_index;
        std::size_t right_index;
      };
      std::vector<VerificationProbe> probes;
      for (std::size_t ray = 0; ray < ray_count; ++ray) {
        auto& segments = rays[ray].segments;
        rays[ray].operator_cache.sort_segments(segments);
        if (segments.empty()) {
          continue;
        }
        contexts[ray] = build_segment_pilot_contexts(
            segments, frequencies, options.length_scale_cm, image_scales,
            profiler, rff_profile::OperatorPurpose::ReferenceContext,
            &rays[ray].operator_cache, budget_policy);
        for (std::size_t segment = 0; segment < segments.size(); ++segment) {
          const AdaptiveSegment& current = segments[segment];
          const double middle =
              current.lower + (current.upper - current.lower) * 0.5;
          const double left_middle =
              current.lower + (middle - current.lower) * 0.5;
          const double right_middle =
              middle + (current.upper - middle) * 0.5;
          const std::size_t left_index = verification_positions.size();
          verification_positions.push_back(
              {rays[ray].origin.x + image.los.x * left_middle,
               rays[ray].origin.y + image.los.y * left_middle,
               rays[ray].origin.z + image.los.z * left_middle});
          const std::size_t right_index = verification_positions.size();
          verification_positions.push_back(
              {rays[ray].origin.x + image.los.x * right_middle,
               rays[ray].origin.y + image.los.y * right_middle,
               rays[ray].origin.z + image.los.z * right_middle});
          probes.push_back({ray, segment, left_index, right_index});
        }
      }
      const std::vector<FlowSample> verification_samples =
          evaluate_analytical_samples(
              model, verification_positions, options, profiler,
              rff_profile::AnalyticalStage::ReferenceVerification);
      std::vector<std::vector<AdaptiveSegment>> verified_segments(ray_count);
      std::vector<std::vector<AdaptiveSegment>> probe_segments(ray_count);
      std::vector<CachedOperatorPartition> probe_caches(ray_count);
      std::vector<CachedOperatorPartition> verified_caches(ray_count);
      std::vector<std::vector<bool>> local_refinement(ray_count);
      std::vector<std::vector<double>> local_requirements(ray_count);
      std::vector<bool> ray_needs_refinement(ray_count, false);
      for (std::size_t ray = 0; ray < ray_count; ++ray) {
        verified_segments[ray].reserve(rays[ray].segments.size());
        probe_segments[ray].reserve(rays[ray].segments.size() * 2);
        local_refinement[ray].assign(rays[ray].segments.size(), false);
        if (budget_policy) {
          local_requirements[ray].resize(
              rays[ray].segments.size() * frequencies.size());
        }
        probe_caches[ray].enabled = rays[ray].operator_cache.enabled;
        verified_caches[ray].enabled = rays[ray].operator_cache.enabled;
        probe_caches[ray].attach(&cache_trackers[ray]);
        verified_caches[ray].attach(&cache_trackers[ray]);
        probe_caches[ray].resize_append(
            rays[ray].segments.size() * 2, frequencies.size());
        verified_caches[ray].resize_append(
            rays[ray].segments.size() * 2, frequencies.size());
      }
      std::vector<std::vector<double>> required_budget(
          ray_count, std::vector<double>(frequencies.size(), 0.0));
      std::vector<double> segment_required(
          budget_policy ? frequencies.size() : 0, 0.0);
      for (const VerificationProbe& probe : probes) {
        if (profiler) {
          ++profiler->counters.reference_segments_inspected;
          ++profiler->counters.local_verification_evaluations;
        }
        const AdaptiveSegment& segment =
            rays[probe.ray].segments[probe.segment];
        const FlowSample& left = verification_samples[probe.left_index];
        const FlowSample& right = verification_samples[probe.right_index];
        probe_segments[probe.ray].push_back(
            {segment.lower, segment.lower + (segment.upper - segment.lower) *
                                                0.5,
             left, segment.depth + 1});
        probe_segments[probe.ray].push_back(
            {segment.lower + (segment.upper - segment.lower) * 0.5,
             segment.upper, right, segment.depth + 1});
        const std::size_t probe_left_index =
            probe_segments[probe.ray].size() - 2;
        if (profiler) {
          profiler->counters.probe_segments_generated += 2;
          if (profiler->detail) {
            profiler->ray(global_ray_offset + probe.ray)
                .probe_segments_generated += 2;
          }
        }
        std::vector<SegmentOperator> left_operations;
        std::vector<SegmentOperator> right_operations;
        bool missed_emission = false;
        const double ray_length_cm =
            (rays[probe.ray].domain_max - rays[probe.ray].visible_min) *
            options.length_scale_cm;
        double fine_construction_length = 0.0;
        std::fill(segment_required.begin(), segment_required.end(), 0.0);
        const bool passes = refinement_criteria_pass(
            segment.sample, left, right, segment.upper - segment.lower,
            ray_length_cm, options.length_scale_cm, frequencies,
            contexts[probe.ray][probe.segment],
            budget_policy ? 1.0 : options.integration_tolerance,
            left_operations, right_operations, missed_emission, false,
            profiler,
            rff_profile::OperatorPurpose::ReferenceVerificationCoarse,
            rff_profile::OperatorPurpose::ReferenceVerificationFine,
            &rays[probe.ray].operator_cache,
            &rays[probe.ray].segments,
            probe.segment, &fine_construction_length,
            budget_policy ? &segment_required : nullptr);
        for (std::size_t frequency_index = 0;
             frequency_index < frequencies.size(); ++frequency_index) {
          if (budget_policy) {
            local_requirements[probe.ray][probe.segment * frequencies.size() +
                                          frequency_index] =
                segment_required[frequency_index];
            required_budget[probe.ray][frequency_index] = std::max(
                required_budget[probe.ray][frequency_index],
                segment_required[frequency_index]);
          }
          probe_caches[probe.ray].set(
              probe_segments[probe.ray], probe_left_index, frequency_index,
              fine_construction_length, left_operations[frequency_index]);
          probe_caches[probe.ray].set(
              probe_segments[probe.ray], probe_left_index + 1,
              frequency_index, fine_construction_length,
              right_operations[frequency_index]);
        }
        if (missed_emission) {
          restart_with_finer_pilot = true;
          break;
        }
        if (!passes) {
          if (profiler) ++profiler->counters.locally_failing_segments;
          if (segment.depth >= kMaximumAdaptiveDepth) {
            throw std::runtime_error(
                "adaptive longitudinal refinement did not converge");
          }
          local_refinement[probe.ray][probe.segment] = true;
          ray_needs_refinement[probe.ray] = true;
          if (profiler) {
            profiler->counters.reference_segments_subdivided += 1;
            if (profiler->detail) {
              profiler->ray(global_ray_offset + probe.ray)
                  .reference_segments_subdivided += 1;
            }
          }
        }
      }
      if (restart_with_finer_pilot) {
        break;
      }

      std::vector<double> discovered_emission(
          budget_policy ? frequencies.size() : 0, 0.0);
      for (std::size_t ray = 0; ray < ray_count; ++ray) {
        if (rays[ray].segments.empty()) {
          continue;
        }
        for (std::size_t frequency_index = 0;
             frequency_index < frequencies.size(); ++frequency_index) {
          const double frequency = frequencies[frequency_index];
          const double current_intensity = integrate_adaptive_ray(
              rays[ray].segments, frequency,
              options.length_scale_cm, profiler,
              rff_profile::OperatorPurpose::ReferenceRayIntegration,
              &rays[ray].operator_cache, frequency_index);
          const double probe_intensity = integrate_adaptive_ray(
              probe_segments[ray], frequency,
              options.length_scale_cm, profiler,
              rff_profile::OperatorPurpose::ProbeRayIntegration,
              &probe_caches[ray], frequency_index);
          if (budget_policy &&
              (!std::isfinite(current_intensity) || current_intensity < 0.0 ||
               !std::isfinite(probe_intensity) || probe_intensity < 0.0)) {
            throw std::runtime_error("invalid reference intensity estimate");
          }
          if (budget_policy && budget_policy->contributes_to_mean &&
              budget_policy->image_mean[frequency_index] == 0.0) {
            discovered_emission[frequency_index] =
                std::max(current_intensity, probe_intensity);
          }
          if (profiler) ++profiler->counters.global_intensity_comparisons;
          const double budget = budget_policy
              ? budget_policy->value(frequency_index,
                                     std::min(current_intensity, probe_intensity),
                                     false)
              : options.integration_tolerance *
                    contexts[ray].front()[frequency_index].ray_error_scale;
          if (diagnostics) {
            diagnostics->reference[frequency_index] = current_intensity;
            diagnostics->probe[frequency_index] = probe_intensity;
            diagnostics->reference_budget[frequency_index] = budget;
            diagnostics->reference_required[frequency_index] =
                std::max(required_budget[ray][frequency_index],
                         std::abs(current_intensity - probe_intensity));
          }
          if (budget_policy) {
            for (std::size_t segment = 0;
                 segment < rays[ray].segments.size(); ++segment) {
              if (!local_refinement[ray][segment] &&
                  local_requirements[ray][segment * frequencies.size() +
                                          frequency_index] > budget) {
                if (rays[ray].segments[segment].depth >= kMaximumAdaptiveDepth) {
                  throw std::runtime_error(
                      "adaptive longitudinal refinement did not converge");
                }
                local_refinement[ray][segment] = true;
                ray_needs_refinement[ray] = true;
                if (profiler) {
                  ++profiler->counters.tightened_reference_segments;
                  ++profiler->counters.locally_failing_segments;
                  ++profiler->counters.reference_segments_subdivided;
                  if (profiler->detail) {
                    ++profiler->ray(global_ray_offset + ray)
                          .reference_segments_subdivided;
                  }
                }
              }
            }
          }
          if (std::abs(current_intensity - probe_intensity) > budget) {
            if (profiler) ++profiler->counters.global_intensity_comparison_failures;
            ray_needs_refinement[ray] = true;
          }
        }
      }
      if (budget_policy &&
          std::any_of(discovered_emission.begin(), discovered_emission.end(),
                      [](double value) { return value > 0.0; })) {
        throw GlobalPilotEmissionDiscovered{std::move(discovered_emission)};
      }

      bool all_rays_converged = true;
      for (std::size_t ray = 0; ray < ray_count; ++ray) {
        if (profiler &&
            std::any_of(local_refinement[ray].begin(),
                        local_refinement[ray].end(),
                        [](const bool value) { return value; })) {
          ++profiler->counters.rays_requiring_local_refinement;
        }
        if (!ray_needs_refinement[ray]) {
          continue;
        }
        all_rays_converged = false;
        if (iteration == kMaximumAdaptiveDepth) {
          throw std::runtime_error(
              "adaptive longitudinal refinement did not converge");
        }
        if (std::none_of(local_refinement[ray].begin(),
                         local_refinement[ray].end(),
                         [](const bool value) { return value; })) {
          if (profiler) {
            ++profiler->counters.full_probe_refinement_iterations;
            profiler->counters.reference_segments_subdivided +=
                rays[ray].segments.size();
            if (profiler->detail) {
              profiler->ray(global_ray_offset + ray)
                  .reference_segments_subdivided +=
                  rays[ray].segments.size();
              profiler->ray(global_ray_offset + ray)
                  .reference_verification_iterations++;
            }
          }
          if (probe_segments[ray].size() > kMaximumAdaptiveSegmentsPerRay) {
            throw std::runtime_error(
                "adaptive longitudinal ray exceeds the segment limit");
          }
          rays[ray].segments = std::move(probe_segments[ray]);
          rays[ray].operator_cache =
              std::move(probe_caches[ray]);
        } else {
          for (std::size_t segment = 0;
               segment < rays[ray].segments.size(); ++segment) {
            const std::size_t destination = verified_segments[ray].size();
            if (local_refinement[ray][segment]) {
              verified_segments[ray].push_back(probe_segments[ray][2 * segment]);
              verified_segments[ray].push_back(probe_segments[ray][2 * segment + 1]);
              for (std::size_t f = 0; f < frequencies.size(); ++f) {
                verified_caches[ray].copy_entry(
                    probe_caches[ray], 2 * segment, destination, f);
                verified_caches[ray].copy_entry(
                    probe_caches[ray], 2 * segment + 1, destination + 1, f);
              }
            } else {
              verified_segments[ray].push_back(rays[ray].segments[segment]);
              for (std::size_t f = 0; f < frequencies.size(); ++f) {
                verified_caches[ray].copy_entry(
                    rays[ray].operator_cache, segment, destination, f);
              }
            }
          }
          if (verified_segments[ray].size() > kMaximumAdaptiveSegmentsPerRay) {
            throw std::runtime_error(
                "adaptive longitudinal ray exceeds the segment limit");
          }
          verified_caches[ray].truncate(verified_segments[ray].size());
          rays[ray].segments = std::move(verified_segments[ray]);
          rays[ray].operator_cache =
              std::move(verified_caches[ray]);
        }
      }
      if (all_rays_converged) {
        if (profiler) {
          profiler->counters.converged_reference_rays += ray_count;
          profiler->counters.final_reference_segments +=
              std::accumulate(
                  rays.begin(), rays.end(), std::uint64_t{0},
                  [](std::uint64_t sum, const AnalyticalAdaptiveRay& ray) {
                    return sum + ray.segments.size();
                  });
        }
        reference_converged = true;
        break;
      }
    }

    if (restart_with_finer_pilot) {
      const std::size_t maximum_pilot_subdivisions =
          kMaximumAdaptiveSegmentsPerRay / options.ray_samples;
      if (pilot_subdivisions > (maximum_pilot_subdivisions - 1) / 2) {
        throw std::runtime_error(
            "adaptive pilot refinement could not resolve emission missed "
            "by the initial pilot");
      }
      pilot_subdivisions = pilot_subdivisions * 2 + 1;
      continue;
    }
    if (!reference_converged) {
      throw std::runtime_error(
          "adaptive longitudinal refinement did not converge");
    }
    if (profiler) {
      profiler->record_stage(
          rff_profile::Stage::ReferenceVerification,
          static_cast<std::uint64_t>(
              std::chrono::duration_cast<std::chrono::nanoseconds>(
                  std::chrono::steady_clock::now() -
                  reference_verification_start)
                  .count()));
    }
    const std::vector<std::vector<AdaptiveSegment>> selected_segments =
        compress_analytical_rays(model, image, options, rays, frequencies,
                                 image_scales, profiler, global_ray_offset,
                                 budget_policy, diagnostics);

    const auto ray_packing_start =
        profiler ? std::chrono::steady_clock::now()
                 : std::chrono::steady_clock::time_point{};
    std::vector<std::array<double, kAdaptiveSegmentFieldCount>>
        packed_segments;
    std::vector<std::size_t> host_offsets(ray_count + 1, 0);
    for (std::size_t ray = 0; ray < ray_count; ++ray) {
      const auto& segments = selected_segments[ray];
      double maximum_remaining_temperature = 0.0;
      for (const AdaptiveSegment& segment : segments) {
        packed_segments.push_back(
            {{segment.sample.temperature, segment.sample.emission_measure,
              segment.sample.ionic_charge, segment.upper - segment.lower, 0.0,
              maximum_remaining_temperature, segment.lower}});
        maximum_remaining_temperature =
            std::max(maximum_remaining_temperature,
                     segment.sample.temperature);
      }
      host_offsets[ray + 1] = packed_segments.size();
    }

    AdaptiveSegmentView device_segments(
        "adaptive_analytical_ray_segments", packed_segments.size(),
        kAdaptiveSegmentFieldCount);
    if (profiler) {
      ++profiler->counters.individual_segment_view_allocations;
      ++profiler->counters.host_mirror_creation_requests;
      profiler->counters.logical_payload_bytes +=
          packed_segments.size() * kAdaptiveSegmentFieldCount * sizeof(double);
      profiler->counters.total_final_packed_segments =
          packed_segments.size();
    }
    auto host_segments = Kokkos::create_mirror_view(device_segments);
    for (std::size_t i = 0; i < packed_segments.size(); ++i) {
      for (std::size_t field = 0; field < kAdaptiveSegmentFieldCount;
           ++field) {
        host_segments(i, field) = packed_segments[i][field];
      }
    }
    Kokkos::deep_copy(device_segments, host_segments);
    if (profiler) ++profiler->counters.deep_copy_calls;

    RayOffsetView device_offsets("adaptive_analytical_ray_offsets",
                                 ray_count + 1);
    if (profiler) {
      ++profiler->counters.individual_offset_view_allocations;
      ++profiler->counters.host_mirror_creation_requests;
      profiler->counters.logical_payload_bytes +=
          (ray_count + 1) * sizeof(std::size_t);
    }
    auto host_offsets_view = Kokkos::create_mirror_view(device_offsets);
    for (std::size_t i = 0; i < host_offsets.size(); ++i) {
      host_offsets_view(i) = host_offsets[i];
    }
    Kokkos::deep_copy(device_offsets, host_offsets_view);
    if (profiler) {
      profiler->record_stage(
          rff_profile::Stage::RayPacking,
          static_cast<std::uint64_t>(
              std::chrono::duration_cast<std::chrono::nanoseconds>(
                  std::chrono::steady_clock::now() - ray_packing_start)
                  .count()));
    }
    if (profiler) ++profiler->counters.deep_copy_calls;
    if (profiler && profiler->detail) {
      profiler->ray(global_ray_offset).milliseconds_ns =
          static_cast<std::uint64_t>(
              std::chrono::duration_cast<std::chrono::nanoseconds>(
                  std::chrono::steady_clock::now() - ray_construction_start)
                  .count());
    }
    if (top_level && profiler) profiler->end_total();
    return {device_segments, device_offsets};
  }
}

std::vector<AdaptiveRaySamples> build_globally_normalized_rays(
    const AnalyticalModel& model, const ImageGeometry& image,
    const Options& options,
    const std::vector<std::array<double, 2>>& ray_coordinates,
    const std::vector<double>& frequencies, const std::vector<double>& weights,
    rff_profile::LongitudinalProfiler* profiler,
    std::vector<LongitudinalRayDiagnostics>* output_diagnostics) {
  const std::size_t ray_count = ray_coordinates.size();
  const std::size_t frequency_count = frequencies.size();
  if (weights.size() != ray_count || ray_count == 0) {
    throw std::runtime_error("invalid image quadrature weights");
  }
  CompensatedSum weight_sum;
  for (const double weight : weights) {
    if (!std::isfinite(weight) || weight < 0.0) {
      throw std::runtime_error("image quadrature weights must be finite and non-negative");
    }
    weight_sum.add(weight);
  }
  const long double total_weight = weight_sum.value();
  if (!(total_weight > 0.0L) || !std::isfinite(total_weight)) {
    throw std::runtime_error("image quadrature weight sum must be finite and positive");
  }
  const auto pilot_start = std::chrono::steady_clock::now();
  std::vector<std::vector<double>> pilot(ray_count,
                                         std::vector<double>(frequency_count));
  const double domain_min = options.ray_bounds[0];
  const double domain_max = options.ray_bounds[1];
  const double step = (domain_max - domain_min) / options.ray_samples;
  if (!(step > 0.0) || !std::isfinite(step)) {
    throw std::runtime_error("invalid global pilot interval length");
  }
  const auto evaluate_pilot = [&](const std::size_t subdivisions,
                                  std::vector<std::vector<double>>& intensities) {
    if (options.ray_samples >
        std::numeric_limits<std::size_t>::max() / subdivisions) {
      throw std::runtime_error("global pilot sample count overflows");
    }
    for (std::size_t ray = 0; ray < ray_count; ++ray) {
      if (profiler) profiler->current_ray = ray;
      const double u = ray_coordinates[ray][0];
      const double v = ray_coordinates[ray][1];
      const Vector3 origin{
          image.u.x * u + image.v.x * v,
          image.u.y * u + image.v.y * v,
          image.u.z * u + image.v.z * v};
      double visible_min = domain_min;
      if (!visible_ray_interval(origin, image.los, model.opaque_objects,
                                domain_min, domain_max, visible_min)) {
        continue;
      }
      std::vector<Vector3> positions;
      std::vector<double> lengths;
      positions.reserve(options.ray_samples * subdivisions);
      lengths.reserve(options.ray_samples * subdivisions);
      for (std::size_t i = 0; i < options.ray_samples; ++i) {
        const auto [lower, upper] = initial_visible_interval(
            options, i, visible_min, step);
        if (!(upper > lower)) continue;
        for (std::size_t sub = 0; sub < subdivisions; ++sub) {
          const double s = initial_pilot_coordinate(
              lower, upper, sub, subdivisions);
          positions.push_back({origin.x + image.los.x * s,
                               origin.y + image.los.y * s,
                               origin.z + image.los.z * s});
          lengths.push_back((upper - lower) / subdivisions *
                            options.length_scale_cm);
        }
      }
      const auto samples = evaluate_analytical_samples(
          model, positions, options, profiler,
          rff_profile::AnalyticalStage::GlobalPilot);
      for (std::size_t f = 0; f < frequency_count; ++f) {
        double intensity = 0.0;
        for (std::size_t i = 0; i < samples.size(); ++i) {
          const auto operation = segment_operator(
              samples[i], frequencies[f], lengths[i], profiler,
              rff_profile::OperatorPurpose::GlobalPilot);
          intensity = operation.transmission * intensity +
                      operation.source_contribution;
        }
        if (!std::isfinite(intensity) || intensity < 0.0) {
          throw std::runtime_error("global pilot produced an invalid intensity");
        }
        intensities[ray][f] = intensity;
      }
      if (profiler) {
        const std::uint64_t bytes = positions.capacity() * sizeof(Vector3) +
            lengths.capacity() * sizeof(double) +
            samples.capacity() * sizeof(FlowSample);
        profiler->counters.global_pilot_extra_bytes =
            std::max(profiler->counters.global_pilot_extra_bytes, bytes);
      }
    }
  };
  evaluate_pilot(1, pilot);
  std::vector<double> initial_mean(frequency_count);
  for (std::size_t f = 0; f < frequency_count; ++f) {
    CompensatedSum sum;
    for (std::size_t ray = 0; ray < ray_count; ++ray) {
      sum.add(weighted_intensity(weights[ray], pilot[ray][f]));
    }
    initial_mean[f] = static_cast<double>(sum.value() / total_weight);
    if (!std::isfinite(initial_mean[f]) || initial_mean[f] < 0.0 ||
        (sum.value() > 0.0L && initial_mean[f] == 0.0)) {
      throw std::runtime_error("invalid mean global pilot intensity");
    }
  }
  std::vector<double> mean = initial_mean;
  if (std::any_of(mean.begin(), mean.end(), [](double value) { return value == 0.0; })) {
    std::vector<std::vector<double>> probe_pilot(
        ray_count, std::vector<double>(frequency_count));
    evaluate_pilot(2, probe_pilot);
    if (profiler) {
      profiler->counters.global_pilot_extra_bytes +=
          ray_count * frequency_count * sizeof(double);
    }
    for (std::size_t f = 0; f < frequency_count; ++f) {
      if (mean[f] != 0.0) continue;
      CompensatedSum sum;
      for (std::size_t ray = 0; ray < ray_count; ++ray) {
        sum.add(weighted_intensity(weights[ray], probe_pilot[ray][f]));
      }
      mean[f] = static_cast<double>(sum.value() / total_weight);
      if (!std::isfinite(mean[f]) || mean[f] < 0.0 ||
          (sum.value() > 0.0L && mean[f] == 0.0)) {
        throw std::runtime_error("invalid subdivided pilot intensity");
      }
    }
    if (profiler) ++profiler->counters.global_normalization_passes;
  }
  if (profiler) {
    profiler->record_stage(rff_profile::Stage::GlobalPilot,
                           rff_profile::LongitudinalProfiler::duration_ns(pilot_start));
  }
  const double infinity = std::numeric_limits<double>::infinity();
  std::vector<std::vector<double>> reference_caps(
      ray_count, std::vector<double>(frequency_count, infinity));
  std::vector<std::vector<double>> compression_caps(
      ray_count, std::vector<double>(frequency_count, infinity));
  std::vector<LongitudinalRayDiagnostics> diagnostics;
  diagnostics.reserve(ray_count);
  for (std::size_t ray = 0; ray < ray_count; ++ray) {
    diagnostics.emplace_back(frequency_count);
  }
  std::vector<AdaptiveRaySamples> results(ray_count);
  if (profiler) {
    profiler->counters.global_normalization_payload_bytes =
        ray_count * frequency_count * 10 * sizeof(double) +
        ray_count * (sizeof(AdaptiveRaySamples) +
                     sizeof(LongitudinalRayDiagnostics) +
                     3 * sizeof(std::vector<double>)) +
        3 * frequency_count * sizeof(double);
  }
  auto process_ray = [&](std::size_t ray, bool first_pass) {
    if (profiler) profiler->current_ray = ray;
    diagnostics[ray] = LongitudinalRayDiagnostics(frequency_count);
    const LongitudinalRayBudget policy{
        options, mean, reference_caps[ray], compression_caps[ray],
        weights[ray] > 0.0};
    results[ray] = build_adaptive_analytical_ray_samples(
        model, image, options, {ray_coordinates[ray]}, frequencies,
        profiler, false, ray, &policy, &diagnostics[ray], first_pass);
  };
  std::vector<bool> finished(ray_count, false);
  const auto run_ray = [&](std::size_t ray, bool first_pass) {
    for (std::size_t attempt = 0; attempt <= frequency_count; ++attempt) {
      try {
        process_ray(ray, first_pass);
        finished[ray] = true;
        return;
      } catch (const GlobalPilotEmissionDiscovered& discovered) {
        first_pass = false;
        bool updated = false;
        for (std::size_t f = 0; f < frequency_count; ++f) {
          if (mean[f] != 0.0 || discovered.intensities[f] == 0.0) continue;
          if (weights[ray] == 0.0) {
            throw std::runtime_error(
                "emission on a zero-weight ray has a zero global normalization");
          }
          for (std::size_t other = 0; other < ray_count; ++other) {
            if (other == ray || !finished[other]) continue;
            reference_caps[other][f] = std::min(
                reference_caps[other][f], diagnostics[other].reference_budget[f]);
            compression_caps[other][f] = std::min(
                compression_caps[other][f], diagnostics[other].compression_budget[f]);
          }
          mean[f] = static_cast<double>(
              weighted_intensity(weights[ray], discovered.intensities[f]) /
              total_weight);
          if (!(mean[f] > 0.0) || !std::isfinite(mean[f])) {
            throw std::runtime_error("discovered emission has an invalid global mean");
          }
          updated = true;
        }
        if (!updated) {
          throw std::runtime_error("failed to update the zero pilot normalization");
        }
        if (profiler) ++profiler->counters.global_normalization_passes;
      }
    }
    throw std::runtime_error("global pilot emission discovery did not converge");
  };
  for (std::size_t ray = 0; ray < ray_count; ++ray) run_ray(ray, true);

  constexpr std::size_t maximum_global_passes = 16;
  bool converged = false;
  for (std::size_t pass = 0; pass < maximum_global_passes; ++pass) {
    if (profiler) ++profiler->counters.global_normalization_passes;
    std::vector<CompensatedSum> probes(frequency_count);
    std::vector<CompensatedSum> errors(frequency_count);
    std::vector<CompensatedSum> budgets(frequency_count);
    bool passes = true;
    for (std::size_t f = 0; f < frequency_count; ++f) {
      for (std::size_t ray = 0; ray < ray_count; ++ray) {
        const auto& d = diagnostics[ray];
        const double weight = weights[ray];
        probes[f].add(weighted_intensity(weight, d.probe[f]));
        errors[f].add(weighted_intensity(
            weight, std::abs(d.reference[f] - d.probe[f])));
        errors[f].add(weighted_intensity(
            weight, std::abs(d.compressed[f] - d.reference[f])));
        budgets[f].add(weighted_intensity(weight, d.reference_budget[f]));
        budgets[f].add(weighted_intensity(weight, d.compression_budget[f]));
      }
      if (!std::isfinite(probes[f].value()) || !std::isfinite(errors[f].value()) ||
          !std::isfinite(budgets[f].value())) {
        throw std::runtime_error("non-finite posterior spectral diagnostic");
      }
      const long double limit = options.integration_tolerance * probes[f].value();
      if (errors[f].value() > limit || budgets[f].value() > limit) passes = false;
      if (mean[f] == 0.0 && probes[f].value() > 0.0L) passes = false;
    }
    if (passes) {
      for (const auto& d : diagnostics) {
        for (std::size_t f = 0; f < frequency_count; ++f) {
          if (d.reference_required[f] > d.reference_budget[f]) {
            throw std::runtime_error(
                "accepted reference ray exceeds its allocated error budget");
          }
        }
      }
      converged = true;
      break;
    }
    for (std::size_t f = 0; f < frequency_count; ++f) {
      mean[f] = static_cast<double>(probes[f].value() / total_weight);
      if (!std::isfinite(mean[f]) || mean[f] < 0.0 ||
          (probes[f].value() > 0.0L && mean[f] == 0.0)) {
        throw std::runtime_error("invalid posterior mean intensity");
      }
      CompensatedSum proposed;
      for (std::size_t ray = 0; ray < ray_count; ++ray) {
        const LongitudinalRayBudget policy{
            options, mean, reference_caps[ray], compression_caps[ray],
            weights[ray] > 0.0};
        auto& d = diagnostics[ray];
        reference_caps[ray][f] = std::min(
            d.reference_budget[f],
            policy.value(f, std::min(d.reference[f], d.probe[f]), false));
        compression_caps[ray][f] = std::min(
            d.compression_budget[f],
            policy.value(f, d.reference[f], true));
        proposed.add(weighted_intensity(weights[ray], reference_caps[ray][f]));
        proposed.add(weighted_intensity(weights[ray], compression_caps[ray][f]));
      }
      const long double limit = options.integration_tolerance * probes[f].value();
      if (proposed.value() > limit) {
        const long double factor = limit / proposed.value();
        for (std::size_t ray = 0; ray < ray_count; ++ray) {
          reference_caps[ray][f] = std::nextafter(
              static_cast<double>(reference_caps[ray][f] * factor), 0.0);
          compression_caps[ray][f] = std::nextafter(
              static_cast<double>(compression_caps[ray][f] * factor), 0.0);
        }
      }
    }
    for (std::size_t ray = 0; ray < ray_count; ++ray) {
      bool reverify = false;
      const LongitudinalRayBudget policy{
          options, mean, reference_caps[ray], compression_caps[ray],
          weights[ray] > 0.0};
      for (std::size_t f = 0; f < frequency_count; ++f) {
        auto& d = diagnostics[ray];
        const double ref_budget = policy.value(
            f, std::min(d.reference[f], d.probe[f]), false);
        const double comp_budget = policy.value(f, d.reference[f], true);
        if (d.reference_required[f] > ref_budget ||
            std::abs(d.compressed[f] - d.reference[f]) > comp_budget ||
            d.compression_required[f] > comp_budget) {
          reverify = true;
        }
        d.reference_budget[f] = ref_budget;
        d.compression_budget[f] = comp_budget;
      }
      if (reverify) {
        if (profiler) ++profiler->counters.posterior_rays_reverified;
        const auto start = profiler ? std::chrono::steady_clock::now()
                                    : std::chrono::steady_clock::time_point{};
        run_ray(ray, false);
        if (profiler) {
          profiler->posterior_reprocessing_seconds_ns +=
              rff_profile::LongitudinalProfiler::duration_ns(start);
        }
      }
    }
  }
  if (!converged) {
    throw std::runtime_error("global longitudinal error budget did not converge");
  }
  if (profiler) {
    profiler->counters.converged_reference_rays = ray_count;
    profiler->counters.final_reference_segments = 0;
    profiler->counters.reference_segments_before_compression = 0;
    profiler->counters.final_retained_segments = 0;
    for (const auto& d : diagnostics) {
      profiler->counters.final_reference_segments += d.reference_segments;
      profiler->counters.reference_segments_before_compression += d.reference_segments;
      profiler->counters.final_retained_segments += d.selected_segments;
    }
    profiler->counters.global_pilot_extra_bytes +=
        ray_count * frequency_count * sizeof(double);
    profiler->spectral_errors.resize(frequency_count);
    const auto checked_diagnostic = [](long double value) {
      const double result = static_cast<double>(value);
      if (!std::isfinite(result) || (value != 0.0L && result == 0.0)) {
        throw std::runtime_error("spectral diagnostic is outside the double range");
      }
      return result;
    };
    for (std::size_t f = 0; f < frequency_count; ++f) {
      auto& report = profiler->spectral_errors[f];
      report.frequency = frequencies[f];
      report.initial_mean = initial_mean[f];
      CompensatedSum p, r, q, c, er, ec, rb, cb;
      std::size_t absolute_rays = 0;
      for (std::size_t ray = 0; ray < ray_count; ++ray) {
        const auto& d = diagnostics[ray];
        const double weight = weights[ray];
        p.add(weighted_intensity(weight, pilot[ray][f]));
        r.add(weighted_intensity(weight, d.reference[f]));
        q.add(weighted_intensity(weight, d.probe[f]));
        c.add(weighted_intensity(weight, d.compressed[f]));
        er.add(weighted_intensity(weight, std::abs(d.reference[f] - d.probe[f])));
        ec.add(weighted_intensity(weight, std::abs(d.compressed[f] - d.reference[f])));
        rb.add(weighted_intensity(weight, d.reference_budget[f]));
        cb.add(weighted_intensity(weight, d.compression_budget[f]));
        if (options.longitudinal_absolute_budget_fraction * mean[f] >
            (1.0 - options.longitudinal_absolute_budget_fraction) *
                std::min(d.reference[f], d.probe[f])) {
          ++absolute_rays;
        }
      }
      report.posterior_mean = checked_diagnostic(q.value() / total_weight);
      report.pilot = checked_diagnostic(p.value());
      report.reference = checked_diagnostic(r.value());
      report.probe = checked_diagnostic(q.value());
      report.compressed = checked_diagnostic(c.value());
      report.reference_discrepancy = checked_diagnostic(er.value());
      report.compression_discrepancy = checked_diagnostic(ec.value());
      report.reference_budget = checked_diagnostic(rb.value());
      report.compression_budget = checked_diagnostic(cb.value());
      report.allocated_budget = checked_diagnostic(rb.value() + cb.value());
      report.relative_discrepancy = q.value() > 0.0L
          ? checked_diagnostic((er.value() + ec.value()) / q.value()) : 0.0;
      report.signed_discrepancy = checked_diagnostic(c.value() - q.value());
      report.absolute_ray_fraction = static_cast<double>(absolute_rays) / ray_count;
    }
  }
  if (output_diagnostics) *output_diagnostics = std::move(diagnostics);
  return results;
}

AdaptiveRaySamples build_analytical_ray_samples(
    const AnalyticalModel& model, const ImageGeometry& image,
    const Options& options,
    const std::vector<std::array<double, 2>>& ray_coordinates,
    rff_profile::LongitudinalProfiler* profiler = nullptr,
    const std::vector<double>* quadrature_weights = nullptr,
    std::vector<LongitudinalRayDiagnostics>* batch_diagnostics = nullptr) {
  if (batch_diagnostics) batch_diagnostics->clear();
  if (quadrature_weights && quadrature_weights->size() != ray_coordinates.size()) {
    throw std::invalid_argument("ray quadrature weight count mismatch");
  }
  if (options.adaptive_longitudinal) {
    return build_adaptive_analytical_ray_samples(
        model, image, options, ray_coordinates,
        adaptive_reference_frequencies(options), profiler, true, 0, nullptr,
        nullptr, true, quadrature_weights, batch_diagnostics);
  }
  const std::size_t ray_count = ray_coordinates.size();
  if (ray_count >
      std::numeric_limits<std::size_t>::max() / options.ray_samples) {
    throw std::runtime_error("analytical ray segment count overflows");
  }
  const std::size_t maximum_segments = ray_count * options.ray_samples;
  std::vector<std::size_t> host_offsets(ray_count + 1, 0);
  std::vector<Vector3> positions;
  std::vector<double> segment_lengths;
  std::vector<double> segment_lower_coordinates;
  positions.reserve(maximum_segments);
  segment_lengths.reserve(maximum_segments);
  segment_lower_coordinates.reserve(maximum_segments);

  for (std::size_t ray = 0; ray < ray_count; ++ray) {
    const double u_coordinate = ray_coordinates[ray][0];
    const double v_coordinate = ray_coordinates[ray][1];
    const Vector3 origin{
        image.u.x * u_coordinate + image.v.x * v_coordinate,
        image.u.y * u_coordinate + image.v.y * v_coordinate,
        image.u.z * u_coordinate + image.v.z * v_coordinate};
    const double domain_min = options.ray_bounds[0];
    const double domain_max = options.ray_bounds[1];
    double visible_min = domain_min;
    if (visible_ray_interval(origin, image.los, model.opaque_objects,
                             domain_min, domain_max, visible_min)) {
      const double segment_length =
          (domain_max - visible_min) / options.ray_samples;
      if (segment_length > 0.0 && std::isfinite(segment_length)) {
        for (std::size_t sample = 0; sample < options.ray_samples; ++sample) {
          const double s = visible_min + (sample + 0.5) * segment_length;
          positions.push_back(
              {origin.x + image.los.x * s,
               origin.y + image.los.y * s,
               origin.z + image.los.z * s});
          segment_lengths.push_back(segment_length);
          segment_lower_coordinates.push_back(
              visible_min + sample * segment_length);
        }
      }
    }
    host_offsets[ray + 1] = positions.size();
  }

  std::vector<double> density_values;
  std::vector<double> temperature_values;
  std::vector<double> electron_values;
  std::vector<double> ion_charge2_values;
  model.evaluate(positions, density_values, temperature_values, electron_values,
                 ion_charge2_values);

  std::vector<std::array<double, kAdaptiveSegmentFieldCount>> host_segments(
      positions.size());
  for (std::size_t i = 0; i < positions.size(); ++i) {
    const double density_ratio = density_values[i];
    const double temperature_ratio = temperature_values[i];
    const double electron_abundance = electron_values[i];
    const double ion_charge2_abundance = ion_charge2_values[i];
    if (!std::isfinite(density_ratio) || density_ratio < 0.0 ||
        !std::isfinite(temperature_ratio) || temperature_ratio < 0.0 ||
        !std::isfinite(electron_abundance) || electron_abundance < 0.0 ||
        !std::isfinite(ion_charge2_abundance) ||
        ion_charge2_abundance < 0.0) {
      throw std::runtime_error(
          "analytical flow functions must return finite, non-negative values");
    }
    if (density_ratio > 0.0 && temperature_ratio <= 0.0) {
      throw std::runtime_error(
          "temperature must be positive where density is non-zero");
    }
    const double temperature =
        options.temperature_scale * temperature_ratio;
    const double baryon_density =
        options.number_density_scale * density_ratio;
    const double electron_density = baryon_density * electron_abundance;
    const double ion_charge2_density =
        baryon_density * ion_charge2_abundance;
    const double emission_measure = electron_density * ion_charge2_density;
    const double ionic_charge =
        electron_abundance > 0.0
            ? ion_charge2_abundance / electron_abundance
            : 0.0;
    if (!std::isfinite(temperature) || !std::isfinite(emission_measure) ||
        !std::isfinite(ionic_charge)) {
      throw std::runtime_error(
          "analytical flow values overflow physical normalization");
    }
    host_segments[i] = {{
        temperature,
        emission_measure,
        ionic_charge,
        segment_lengths[i],
        0.0,
        0.0,
        segment_lower_coordinates[i],
    }};
  }
  for (std::size_t ray = 0; ray < ray_count; ++ray) {
    double maximum_remaining_temperature = 0.0;
    for (std::size_t segment = host_offsets[ray];
         segment < host_offsets[ray + 1]; ++segment) {
      host_segments[segment][5] = maximum_remaining_temperature;
      maximum_remaining_temperature =
          std::max(maximum_remaining_temperature,
                   host_segments[segment][0]);
    }
  }

  AdaptiveSegmentView device_segments("analytical_ray_segments",
                                      host_segments.size(),
                                      kAdaptiveSegmentFieldCount);
  auto device_segment_host = Kokkos::create_mirror_view(device_segments);
  for (std::size_t i = 0; i < host_segments.size(); ++i) {
    for (std::size_t field = 0; field < kAdaptiveSegmentFieldCount; ++field) {
      device_segment_host(i, field) = host_segments[i][field];
    }
  }
  Kokkos::deep_copy(device_segments, device_segment_host);

  RayOffsetView device_offsets("analytical_ray_offsets", ray_count + 1);
  auto device_offsets_host = Kokkos::create_mirror_view(device_offsets);
  for (std::size_t i = 0; i < host_offsets.size(); ++i) {
    device_offsets_host(i) = host_offsets[i];
  }
  Kokkos::deep_copy(device_offsets, device_offsets_host);
  return {device_segments, device_offsets};
}

std::vector<std::array<double, 2>> regular_image_ray_coordinates(
    const ImageGeometry& image) {
  std::vector<std::array<double, 2>> coordinates;
  coordinates.reserve(image.nx * image.ny);
  for (std::size_t i = 0; i < image.nx; ++i) {
    for (std::size_t j = 0; j < image.ny; ++j) {
      coordinates.push_back({{
          image.u_min + (i + 0.5) * image.du,
          image.v_min + (j + 0.5) * image.dv,
      }});
    }
  }
  return coordinates;
}

Kokkos::View<double**> compute_image(const RaySampleView& samples,
                                     const ViewGeometry& view,
                                     const double frequency,
                                     const double length_scale_cm,
                                     const double relative_intensity_threshold) {
  Kokkos::View<double**> image("intensity_image", view.nx, view.ny);
  const double prefactor =
      kFreeFreeCoefficient / (frequency * frequency * frequency);
  const std::size_t image_ny = view.ny;
  const std::size_t nlos = view.nlos;
  const double step = view.ds * length_scale_cm;

  Kokkos::parallel_for(
      "free_free_ray_transfer",
      Kokkos::RangePolicy<Kokkos::IndexType<std::size_t>>(
          0, view.nx * view.ny),
      KOKKOS_LAMBDA(const std::size_t pixel) {
        const std::size_t i = pixel / image_ny;
        const std::size_t j = pixel % image_ny;
        double intensity = 0.0;
        double foreground_optical_depth = 0.0;
        for (std::size_t sample = nlos; sample > 0; --sample) {
          const std::size_t k = sample - 1;
          if (samples(i, j, k, 2) > 0.5) {
            // Stop at the first opaque sample, retaining only foreground light.
            break;
          }
          const double temperature = samples(i, j, k, 0);
          const double emission_measure = samples(i, j, k, 1);
          const double ionic_charge = samples(i, j, k, 3);
          if (temperature > 0.0 && emission_measure > 0.0 &&
              ionic_charge > 0.0) {
            const double gaunt_factor =
                free_free_gaunt_factor(temperature, frequency, ionic_charge);
            const double x_nu =
                kPlanck * frequency / (kBoltzmann * temperature);
            const double stimulated_emission = one_minus_exp_negative(x_nu);
            const double alpha =
                prefactor * Kokkos::sqrt(1.0 / temperature) *
                emission_measure * stimulated_emission *
                gaunt_factor;
            const double tau = alpha * step;
            const double emitted_fraction = one_minus_exp_negative(tau);
            const double source =
                planck_source_function(frequency, temperature);
            intensity += Kokkos::exp(-foreground_optical_depth) * source *
                         emitted_fraction;
            foreground_optical_depth += tau;
          }
          const double remaining_temperature_bound =
              samples(i, j, k, 4);
          if (remaining_temperature_bound == 0.0) {
            break;
          }
          const double remaining_source_bound = planck_source_function(
              frequency, remaining_temperature_bound);
          const double omitted_intensity_bound =
              Kokkos::exp(-foreground_optical_depth) *
              remaining_source_bound;
          if (omitted_intensity_bound <
              relative_intensity_threshold * intensity) {
            break;
          }
        }
        image(i, j) = intensity;
      });
  Kokkos::fence();
  return image;
}

template <typename OutputView>
void compute_adaptive_rays_into(
    const AdaptiveRaySamples& samples, const std::size_t ray_count,
    const double frequency, const double length_scale_cm,
    const double relative_intensity_threshold,
    const OutputView& output, const std::size_t image_ny,
    StopLocationView stop_locations = {}) {
  if (samples.offsets.extent(0) != ray_count + 1) {
    throw std::invalid_argument("ray offsets do not match ray count");
  }
  if (stop_locations.extent(0) != 0 &&
      stop_locations.extent(0) != ray_count) {
    throw std::invalid_argument("stop locations do not match ray count");
  }
  const double prefactor =
      kFreeFreeCoefficient / (frequency * frequency * frequency);
  const bool record_stop_locations =
      stop_locations.extent(0) == ray_count && ray_count > 0;
  const double no_stop_location = std::numeric_limits<double>::quiet_NaN();

  Kokkos::parallel_for(
      "adaptive_free_free_ray_transfer",
      Kokkos::RangePolicy<Kokkos::IndexType<std::size_t>>(
          0, ray_count),
      KOKKOS_LAMBDA(const std::size_t pixel) {
        if (record_stop_locations) {
          stop_locations(pixel) = no_stop_location;
        }
        const std::size_t begin = samples.offsets(pixel);
        const std::size_t end = samples.offsets(pixel + 1);
        double intensity = 0.0;
        double foreground_optical_depth = 0.0;
        for (std::size_t position = end; position > begin; --position) {
          const std::size_t segment = position - 1;
          if (samples.segments(segment, 4) > 0.5) {
            break;
          }
          const double temperature = samples.segments(segment, 0);
          const double emission_measure = samples.segments(segment, 1);
          const double ionic_charge = samples.segments(segment, 2);
          if (temperature > 0.0 && emission_measure > 0.0 &&
              ionic_charge > 0.0) {
            const double gaunt_factor =
                free_free_gaunt_factor(temperature, frequency, ionic_charge);
            const double x_nu =
                kPlanck * frequency / (kBoltzmann * temperature);
            const double alpha =
                prefactor * Kokkos::sqrt(1.0 / temperature) *
                emission_measure * one_minus_exp_negative(x_nu) *
                gaunt_factor;
            const double tau =
                alpha * samples.segments(segment, 3) * length_scale_cm;
            const double source =
                planck_source_function(frequency, temperature);
            intensity += Kokkos::exp(-foreground_optical_depth) * source *
                         one_minus_exp_negative(tau);
            foreground_optical_depth += tau;
          }
          const double remaining_temperature_bound =
              samples.segments(segment, 5);
          if (remaining_temperature_bound == 0.0) {
            break;
          }
          const double remaining_source_bound = planck_source_function(
              frequency, remaining_temperature_bound);
          if (Kokkos::exp(-foreground_optical_depth) *
                  remaining_source_bound <
              relative_intensity_threshold * intensity) {
            if (record_stop_locations) {
              stop_locations(pixel) = samples.segments(segment, 6);
            }
            break;
          }
        }
        if constexpr (OutputView::rank == 1) {
          output(pixel) = intensity;
        } else {
          output(pixel / image_ny, pixel % image_ny) = intensity;
        }
      });
  Kokkos::fence();
}

[[maybe_unused]] Kokkos::View<double*> compute_adaptive_ray_intensities(
    const AdaptiveRaySamples& samples, const double frequency,
    const double length_scale_cm, const double relative_intensity_threshold,
    StopLocationView stop_locations = {}) {
  if (samples.offsets.extent(0) == 0) {
    throw std::invalid_argument("ray offsets are missing");
  }
  const std::size_t ray_count = samples.offsets.extent(0) - 1;
  Kokkos::View<double*> intensities("adaptive_ray_intensities", ray_count);
  compute_adaptive_rays_into(samples, ray_count, frequency, length_scale_cm,
                             relative_intensity_threshold, intensities, 0,
                             stop_locations);
  return intensities;
}

template <typename ImageGeometryType>
Kokkos::View<double**> compute_adaptive_image(
    const AdaptiveRaySamples& samples, const ImageGeometryType& view,
    const double frequency, const double length_scale_cm,
    const double relative_intensity_threshold,
    StopLocationView stop_locations = {}) {
  Kokkos::View<double**> image("adaptive_intensity_image", view.nx, view.ny);
  compute_adaptive_rays_into(samples, view.nx * view.ny, frequency,
                             length_scale_cm, relative_intensity_threshold,
                             image, view.ny, stop_locations);
  return image;
}

void write_flow_grid_metadata(std::ostream& out, const Grid& grid) {
  out << "# flow_resolution: " << grid.nx << ',' << grid.ny << ',' << grid.nz
      << '\n';
  out << "# flow_bounds_r0: ";
  for (std::size_t i = 0; i < grid.bounds.size(); ++i) {
    if (i > 0) {
      out << ',';
    }
    out << grid.bounds[i];
  }
  out << '\n';
}

void create_output_parent_directories(const std::string& path) {
  const std::filesystem::path parent =
      std::filesystem::path(path).parent_path();
  if (!parent.empty()) {
    std::filesystem::create_directories(parent);
  }
}

void write_stop_surface_vtk(const std::string& path,
                            const ImageGeometry& image,
                            const double frequency,
                            const std::vector<double>& stop_coordinates) {
  const std::size_t ray_count = image.nx * image.ny;
  if (stop_coordinates.size() != ray_count) {
    throw std::runtime_error(
        "stop-location array does not match the image resolution");
  }
  const std::size_t missing_index = std::numeric_limits<std::size_t>::max();
  std::vector<std::size_t> point_for_ray(ray_count, missing_index);
  std::vector<Vector3> points;
  std::vector<double> stop_values;
  std::vector<double> u_values;
  std::vector<double> v_values;
  points.reserve(ray_count);
  stop_values.reserve(ray_count);
  u_values.reserve(ray_count);
  v_values.reserve(ray_count);
  for (std::size_t i = 0; i < image.nx; ++i) {
    for (std::size_t j = 0; j < image.ny; ++j) {
      const std::size_t ray = i * image.ny + j;
      const double s = stop_coordinates[ray];
      if (!std::isfinite(s)) {
        continue;
      }
      const double u = image.u_min + (static_cast<double>(i) + 0.5) * image.du;
      const double v = image.v_min + (static_cast<double>(j) + 0.5) * image.dv;
      point_for_ray[ray] = points.size();
      points.push_back({
          image.u.x * u + image.v.x * v + image.los.x * s,
          image.u.y * u + image.v.y * v + image.los.y * s,
          image.u.z * u + image.v.z * v + image.los.z * s,
      });
      stop_values.push_back(s);
      u_values.push_back(u);
      v_values.push_back(v);
    }
  }

  std::vector<std::vector<std::size_t>> polygons;
  if (image.nx > 1 && image.ny > 1) {
    for (std::size_t i = 0; i + 1 < image.nx; ++i) {
      for (std::size_t j = 0; j + 1 < image.ny; ++j) {
        const std::array<std::size_t, 4> corners{{
            i * image.ny + j,
            (i + 1) * image.ny + j,
            (i + 1) * image.ny + j + 1,
            i * image.ny + j + 1,
        }};
        std::vector<std::size_t> polygon;
        polygon.reserve(4);
        for (const std::size_t corner : corners) {
          if (point_for_ray[corner] != missing_index) {
            polygon.push_back(point_for_ray[corner]);
          }
        }
        if (polygon.size() >= 3) {
          polygons.push_back(std::move(polygon));
        }
      }
    }
  }

  create_output_parent_directories(path);
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("cannot open VTK stop surface: " + path);
  }
  out << std::setprecision(17);
  out << "# vtk DataFile Version 3.0\n";
  out << "rff-transfer background cutoff surface; frequency_hz="
      << frequency << '\n';
  out << "ASCII\n";
  out << "DATASET POLYDATA\n";
  out << "POINTS " << points.size() << " double\n";
  for (const Vector3& point : points) {
    out << point.x << ' ' << point.y << ' ' << point.z << '\n';
  }
  std::size_t polygon_size = 0;
  for (const auto& polygon : polygons) {
    polygon_size += polygon.size() + 1;
  }
  out << "POLYGONS " << polygons.size() << ' ' << polygon_size << '\n';
  for (const auto& polygon : polygons) {
    out << polygon.size();
    for (const std::size_t index : polygon) {
      out << ' ' << index;
    }
    out << '\n';
  }
  if (!points.empty()) {
    out << "POINT_DATA " << points.size() << '\n';
    out << "SCALARS stop_s_R0 double 1\n";
    out << "LOOKUP_TABLE default\n";
    for (const double value : stop_values) {
      out << value << '\n';
    }
    out << "SCALARS reference_frequency_hz double 1\n";
    out << "LOOKUP_TABLE default\n";
    for (std::size_t point = 0; point < points.size(); ++point) {
      out << frequency << '\n';
    }
    out << "SCALARS screen_u_R0 double 1\n";
    out << "LOOKUP_TABLE default\n";
    for (const double value : u_values) {
      out << value << '\n';
    }
    out << "SCALARS screen_v_R0 double 1\n";
    out << "LOOKUP_TABLE default\n";
    for (const double value : v_values) {
      out << value << '\n';
    }
  }
  if (!out) {
    throw std::runtime_error("failed while writing VTK stop surface: " + path);
  }
}

std::string stop_surface_filename(const std::string& spectrum_path,
                                  const std::size_t frequency_index) {
  const std::filesystem::path spectrum(spectrum_path);
  std::ostringstream filename;
  filename << spectrum.stem().string() << "_stop_surface_" << std::setw(3)
           << std::setfill('0') << frequency_index << ".vtk";
  return (spectrum.parent_path() / filename.str()).string();
}

template <typename ImageGeometryType>
double integrate_image(const Kokkos::View<double**>& image,
                       const ImageGeometryType& view,
                       const double length_scale) {
  auto host_image = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace(), image);
  const double pixel_area_cm2 =
      view.du * view.dv * length_scale * length_scale;
  double projected_intensity_area = 0.0;
  for (std::size_t i = 0; i < view.nx; ++i) {
    for (std::size_t j = 0; j < view.ny; ++j) {
      projected_intensity_area += host_image(i, j) * pixel_area_cm2;
    }
  }
  return projected_intensity_area;
}

void write_spectrum(const std::string& path, const std::vector<double>& frequencies,
                    const std::vector<double>& projected_intensity_areas,
                    const ViewGeometry& view, const Grid& grid,
                    const Options& options) {
  create_output_parent_directories(path);
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("cannot open output spectrum: " + path);
  }
  out << std::setprecision(17);
  out << "# projected intensity-area units: erg s^-1 Hz^-1\n";
  out << "# n0_cm^-3: " << options.number_density_scale << '\n';
  out << "# temperature0_k: " << options.temperature_scale << '\n';
  out << "# length0_cm: " << options.length_scale_cm << '\n';
  out << "# longitudinal_integration: "
      << (options.adaptive_longitudinal ? "adaptive" : "fixed") << '\n';
  if (options.adaptive_longitudinal) {
    out << "# integration_tolerance: " << options.integration_tolerance << '\n';
  }
  write_flow_grid_metadata(out, grid);
  out << "# line_of_sight: " << view.los.x << ',' << view.los.y << ','
      << view.los.z << '\n';
  out << "frequency_hz,projected_intensity_area\n";
  for (std::size_t i = 0; i < frequencies.size(); ++i) {
    out << frequencies[i] << ',' << projected_intensity_areas[i] << '\n';
  }
  if (!out) {
    throw std::runtime_error("failed while writing output spectrum: " + path);
  }
}

struct TransverseSpectrumMetadata {
  std::size_t terminal_cells;
  std::size_t effective_rays;
  std::size_t unique_rays;
  unsigned maximum_depth;
  std::vector<double> reference_frequencies;
  std::vector<std::size_t> reference_indices;
};

void write_analytical_spectrum(
    const std::string& path, const std::vector<double>& frequencies,
    const std::vector<double>& projected_intensity_areas,
    const ImageGeometry& image, const AnalyticalModel& model,
    const Options& options,
    const TransverseSpectrumMetadata* transverse = nullptr) {
  create_output_parent_directories(path);
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("cannot open output spectrum: " + path);
  }
  out << std::setprecision(17);
  out << "# projected intensity-area units: erg s^-1 Hz^-1\n";
  out << "# n0_cm^-3: " << options.number_density_scale << '\n';
  out << "# temperature0_k: " << options.temperature_scale << '\n';
  out << "# length0_cm: " << options.length_scale_cm << '\n';
  out << "# analytical_input: " << model.filename << '\n';
  out << "# coordinates: " << model.coordinates << '\n';
  out << "# image_resolution: " << image.nx << ',' << image.ny << '\n';
  if (transverse) {
    out << "# transverse_integration: adaptive_quadtree\n"
        << "# transverse_root_resolution: " << image.nx << ',' << image.ny << '\n'
        << "# transverse_relative_tolerance: "
        << options.transverse_relative_tolerance << '\n'
        << "# transverse_absolute_tolerance: "
        << options.transverse_absolute_tolerance << '\n'
        << "# transverse_error_safety_factor: "
        << options.transverse_error_safety_factor << '\n'
        << "# transverse_minimum_depth: "
        << options.transverse_minimum_depth << '\n'
        << "# transverse_terminal_cells: " << transverse->terminal_cells << '\n'
        << "# transverse_effective_rays: " << transverse->effective_rays << '\n'
        << "# transverse_unique_rays: " << transverse->unique_rays << '\n'
        << "# transverse_maximum_depth: " << transverse->maximum_depth << '\n'
        << "# transverse_independent_verification: passed\n"
        << "# transverse_shifted_verification: "
        << (options.transverse_verify_shifted_sampling ? "passed" : "disabled")
        << '\n'
        << "# transverse_convergence: passed_at_reference_frequencies\n"
        << "# transverse_reference_frequencies_hz: ";
    for (std::size_t i = 0; i < transverse->reference_frequencies.size(); ++i) {
      if (i) out << ',';
      out << transverse->reference_frequencies[i];
    }
    out << "\n# transverse_reference_frequency_indices: ";
    for (std::size_t i = 0; i < transverse->reference_indices.size(); ++i) {
      if (i) out << ',';
      out << transverse->reference_indices[i];
    }
    out << '\n';
  }
  out << "# ray_samples: " << options.ray_samples << '\n';
  out << "# ray_segment_length_units: R0\n";
  out << "# image_bounds_r0: " << image.u_min << ',' << image.u_max << ','
      << image.v_min << ',' << image.v_max << '\n';
  out << "# ray_bounds_r0: " << options.ray_bounds[0] << ','
      << options.ray_bounds[1] << '\n';
  out << "# longitudinal_integration: "
      << (options.adaptive_longitudinal ? "adaptive_refinement"
                                        : "uniform_midpoint")
      << '\n';
  const std::string surface_prefix =
      (std::filesystem::path(options.output).stem().string() +
       "_stop_surface");
  out << "# stop_surface_pattern: " << surface_prefix << "_%03d.vtk\n";
  out << "# stop_surface_reference_frequency_count: "
      << options.reference_frequency_count << '\n';
  if (options.adaptive_longitudinal) {
    out << "# integration_tolerance: " << options.integration_tolerance << '\n';
    out << "# adaptive_reference_frequency_selection: nearest_log_grid_index\n";
    out << "# longitudinal_error_normalization: "
        << options.longitudinal_error_normalization << '\n';
    out << "# longitudinal_absolute_budget_fraction: "
        << options.longitudinal_absolute_budget_fraction << '\n';
    out << "# longitudinal_compression_budget_fraction: "
        << options.longitudinal_compression_budget_fraction << '\n';
    out << "# relative_intensity_threshold: "
        << options.relative_intensity_threshold << '\n';
  }
  out << "# line_of_sight: " << image.los.x << ',' << image.los.y << ','
      << image.los.z << '\n';
  out << "frequency_hz,projected_intensity_area\n";
  for (std::size_t i = 0; i < frequencies.size(); ++i) {
    out << frequencies[i] << ',' << projected_intensity_areas[i] << '\n';
  }
  if (!out) {
    throw std::runtime_error("failed while writing output spectrum: " + path);
  }
}

#include "transverse_solver.hpp"

void run_analytical(const Options& options) {
  const AnalyticalModel model(options.input);
  const ImageGeometry image = make_image_geometry(options);
  validate_opaque_objects(model.opaque_objects, image, options.ray_bounds);
  const std::vector<std::array<double, 2>> ray_coordinates =
      regular_image_ray_coordinates(image);
  rff_profile::LongitudinalProfiler profiler(
      options.longitudinal_profile_detail);
  rff_profile::LongitudinalProfiler* profiler_context =
      options.longitudinal_profile_given ? &profiler : nullptr;
  if (profiler_context) {
    profiler_context->image_resolution =
        std::to_string(image.nx) + "x" + std::to_string(image.ny);
    profiler_context->ray_bounds =
        std::to_string(options.ray_bounds[0]) + "," +
        std::to_string(options.ray_bounds[1]);
    profiler_context->image_bounds =
        std::to_string(image.u_min) + "," + std::to_string(image.u_max) +
        "," + std::to_string(image.v_min) + "," + std::to_string(image.v_max);
    profiler_context->initial_ray_samples = options.ray_samples;
    profiler_context->integration_tolerance =
        [] (double value) {
          std::ostringstream stream;
          stream << std::setprecision(17) << value;
          return stream.str();
        }(options.integration_tolerance);
    profiler_context->longitudinal_error_normalization =
        options.longitudinal_error_normalization;
    const auto precise = [](double value) {
      std::ostringstream stream;
      stream << std::setprecision(17) << value;
      return stream.str();
    };
    profiler_context->longitudinal_absolute_budget_fraction =
        precise(options.longitudinal_absolute_budget_fraction);
    profiler_context->longitudinal_compression_budget_fraction =
        precise(options.longitudinal_compression_budget_fraction);
    profiler_context->number_density_scale =
        [] (double value) {
          std::ostringstream stream;
          stream << std::setprecision(17) << value;
          return stream.str();
        }(options.number_density_scale);
    profiler_context->temperature_scale =
        [] (double value) {
          std::ostringstream stream;
          stream << std::setprecision(17) << value;
          return stream.str();
        }(options.temperature_scale);
    profiler_context->length_scale_cm =
        [] (double value) {
          std::ostringstream stream;
          stream << std::setprecision(17) << value;
          return stream.str();
        }(options.length_scale_cm);
    profiler_context->model_identifier = model.filename;
    profiler_context->kokkos_backend =
        Kokkos::DefaultExecutionSpace::name();
    const std::vector<double> profile_reference_frequencies =
        adaptive_reference_frequencies(options);
    for (std::size_t i = 0; i < profile_reference_frequencies.size(); ++i) {
      if (i > 0) profiler_context->reference_frequencies += ",";
      std::ostringstream stream;
      stream << std::setprecision(17) << profile_reference_frequencies[i];
      profiler_context->reference_frequencies += stream.str();
    }
  }
  if (options.adaptive_transverse) {
    run_transverse_analytical(model, image, options, profiler_context);
    return;
  }
  const AdaptiveRaySamples ray_samples = build_analytical_ray_samples(
      model, image, options, ray_coordinates,
      profiler_context);
  if (profiler_context) {
    profiler_context->write_report(options.longitudinal_profile_path);
  }
  const std::vector<double> frequencies = spectrum_frequencies(options);
  std::vector<double> projected_intensity_areas;
  projected_intensity_areas.reserve(frequencies.size());
  for (const double frequency : frequencies) {
    const auto intensity_image = compute_adaptive_image(
        ray_samples, image, frequency, options.length_scale_cm,
        options.relative_intensity_threshold);
    projected_intensity_areas.push_back(
        integrate_image(intensity_image, image, options.length_scale_cm));
  }
  const std::vector<double> reference_frequencies =
      adaptive_reference_frequencies(options);
  for (std::size_t frequency_index = 0;
       frequency_index < reference_frequencies.size(); ++frequency_index) {
    const double frequency = reference_frequencies[frequency_index];
    StopLocationView stop_locations("background_stop_locations",
                                   image.nx * image.ny);
    compute_adaptive_image(
        ray_samples, image, frequency, options.length_scale_cm,
        options.relative_intensity_threshold, stop_locations);
    const auto host_stop_locations = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), stop_locations);
    std::vector<double> stop_coordinates(image.nx * image.ny);
    for (std::size_t ray = 0; ray < stop_coordinates.size(); ++ray) {
      stop_coordinates[ray] = host_stop_locations(ray);
    }
    const std::string surface_path =
        stop_surface_filename(options.output, frequency_index);
    write_stop_surface_vtk(surface_path, image, frequency, stop_coordinates);
    std::cout << "Wrote background cutoff surface to " << surface_path
              << '\n';
  }
  write_analytical_spectrum(options.output, frequencies,
                            projected_intensity_areas, image, model, options);
  std::cout << "Wrote " << frequencies.size()
            << " logarithmically spaced spectrum samples to " << options.output
            << '\n';
}

void run(const Options& options) {
  if (std::filesystem::path(options.input).extension() == ".py") {
    run_analytical(options);
    return;
  }
  const Grid grid = read_grid(options.input);
  FieldView fields;
  if (!options.adaptive_longitudinal) {
    fields = FieldView("flow_fields", grid.nx, grid.ny, grid.nz, kFieldCount);
  }
  validate_and_copy_fields(
      grid, options.adaptive_longitudinal ? nullptr : &fields);
  const ViewGeometry view = make_view_geometry(grid, options);
  const std::vector<double> frequencies = spectrum_frequencies(options);
  std::vector<double> projected_intensity_areas;
  projected_intensity_areas.reserve(frequencies.size());
  if (options.adaptive_longitudinal) {
    const std::vector<double> reference_frequencies =
        adaptive_reference_frequencies(options);
    const AdaptiveRaySamples ray_samples = build_adaptive_ray_samples(
        grid, view, options, reference_frequencies);
    for (const double frequency : frequencies) {
      const auto image = compute_adaptive_image(
          ray_samples, view, frequency, options.length_scale_cm,
          options.relative_intensity_threshold);
      projected_intensity_areas.push_back(
          integrate_image(image, view, options.length_scale_cm));
    }
  } else {
    const RaySampleView ray_samples = precompute_ray_samples(
        grid, fields, view, options, grid.has_occultation);
    for (const double frequency : frequencies) {
      const auto image =
          compute_image(ray_samples, view, frequency, options.length_scale_cm,
                        options.relative_intensity_threshold);
      projected_intensity_areas.push_back(
          integrate_image(image, view, options.length_scale_cm));
    }
  }
  write_spectrum(options.output, frequencies, projected_intensity_areas, view,
                 grid, options);
  std::cout << "Wrote " << frequencies.size() << " logarithmically spaced "
            << "spectrum samples to " << options.output << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options options = parse_options(argc, argv);
    Kokkos::initialize(argc, argv);
    try {
      run(options);
    } catch (...) {
      Kokkos::finalize();
      throw;
    }
    Kokkos::finalize();
  } catch (const std::exception& error) {
    std::cerr << "rff-transfer: " << error.what() << '\n';
    usage(std::cerr);
    return 1;
  }
  return 0;
}
