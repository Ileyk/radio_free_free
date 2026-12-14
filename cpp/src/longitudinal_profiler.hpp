#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace rff_profile {

inline std::string csv_escape(const std::string& value) {
  bool quote = value.find_first_of(",\"\r\n") != std::string::npos;
  if (!quote) return value;
  std::string escaped;
  escaped.reserve(value.size() + 2);
  escaped.push_back('"');
  for (char ch : value) {
    if (ch == '"') escaped.push_back('"');
    escaped.push_back(ch);
  }
  escaped.push_back('"');
  return escaped;
}

enum class Stage : std::size_t {
  RayGeometry = 0,
  InitialSampling,
  PilotIntegration,
  AdaptiveRefinement,
  ReferenceVerification,
  Compression,
  RayPacking,
  GlobalPacking,
  Other,
  GlobalPilot,
  Count
};

enum class AnalyticalStage : std::size_t {
  InitialPilot = 0,
  RecursiveRefinement,
  ReferenceVerification,
  Compression,
  GlobalPilot,
  Count
};

enum class OperatorPurpose : std::size_t {
  InitialPilot = 0,
  RefinementCoarse,
  RefinementFine,
  ReferenceContext,
  ReferenceVerificationCoarse,
  ReferenceVerificationFine,
  ReferenceRayIntegration,
  ProbeRayIntegration,
  CompressionContext,
  CompressionExistingSegment,
  CompressionCandidate,
  FinalCompressionVerification,
  FinalCompressionReference,
  FinalCompressionCandidate,
  GlobalPilot,
  Count
};

struct StageStats {
  std::uint64_t inclusive_seconds_ns = 0;
};

struct BatchStats {
  std::uint64_t batch_calls = 0;
  std::uint64_t points_requested = 0;
  std::uint64_t points_evaluated = 0;
  std::uint64_t python_field_calls = 0;
  std::uint64_t inclusive_seconds_ns = 0;
  std::uint64_t min_batch = 0;
  std::uint64_t max_batch = 0;
};

struct SpectralErrorDiagnostic {
  double frequency = 0.0;
  double initial_mean = 0.0;
  double posterior_mean = 0.0;
  double pilot = 0.0;
  double reference = 0.0;
  double probe = 0.0;
  double compressed = 0.0;
  double reference_discrepancy = 0.0;
  double compression_discrepancy = 0.0;
  double reference_budget = 0.0;
  double compression_budget = 0.0;
  double allocated_budget = 0.0;
  double relative_discrepancy = 0.0;
  double signed_discrepancy = 0.0;
  double absolute_ray_fraction = 0.0;
};

struct LongitudinalCounters {
  std::uint64_t global_normalization_passes = 0;
  std::uint64_t posterior_rays_reverified = 0;
  std::uint64_t global_pilot_extra_bytes = 0;
  std::uint64_t global_normalization_payload_bytes = 0;
  std::uint64_t peak_compression_budget_scratch_bytes = 0;
  std::uint64_t rays_submitted = 0;
  std::uint64_t visible_rays = 0;
  std::uint64_t occulted_rays = 0;
  std::uint64_t pilot_attempts = 0;
  std::uint64_t pilot_restarts = 0;
  std::uint64_t pilot_failures = 0;
  std::uint64_t initial_intervals = 0;
  std::uint64_t pilot_subintervals = 0;
  std::uint64_t initial_midpoint_requests = 0;
  std::uint64_t initial_quarter_point_requests = 0;
  std::uint64_t initial_pilot_point_requests = 0;
  std::uint64_t discarded_visible_intervals = 0;
  std::uint64_t maximum_pilot_subdivision = 0;

  std::uint64_t refinement_trials = 0;
  std::uint64_t accepted_trials = 0;
  std::uint64_t rejected_trials = 0;
  std::uint64_t aborted_trials = 0;
  std::uint64_t child_trials_created = 0;
  std::uint64_t segments_accepted = 0;
  std::uint64_t refinement_rounds = 0;
  std::uint64_t maximum_refinement_depth = 0;
  std::uint64_t maximum_active_trials = 0;

  std::uint64_t reference_verification_iterations = 0;
  std::uint64_t reference_segments_inspected = 0;
  std::uint64_t local_verification_evaluations = 0;
  std::uint64_t locally_failing_segments = 0;
  std::uint64_t tightened_reference_segments = 0;
  std::uint64_t global_intensity_comparisons = 0;
  std::uint64_t global_intensity_comparison_failures = 0;
  std::uint64_t rays_requiring_local_refinement = 0;
  std::uint64_t full_probe_refinement_iterations = 0;
  std::uint64_t probe_segments_generated = 0;
  std::uint64_t reference_segments_subdivided = 0;
  std::uint64_t converged_reference_rays = 0;
  std::uint64_t final_reference_segments = 0;

  std::uint64_t compression_passes = 0;
  std::uint64_t compression_passes_with_mergers = 0;
  std::uint64_t adjacent_segment_pairs_considered = 0;
  std::uint64_t candidate_midpoint_evaluations = 0;
  std::uint64_t merger_candidates_assessed = 0;
  std::uint64_t merger_candidates_satisfied = 0;
  std::uint64_t mergers_applied = 0;
  std::uint64_t overlap_candidates_not_applied = 0;
  std::uint64_t global_compression_comparisons = 0;
  std::uint64_t global_compression_failures = 0;
  std::uint64_t compression_fallbacks = 0;
  std::uint64_t reference_segments_before_compression = 0;
  std::uint64_t candidate_compressed_segments = 0;
  std::uint64_t final_retained_segments = 0;

  std::uint64_t analytical_batch_calls = 0;
  std::uint64_t analytical_points_requested = 0;
  std::uint64_t analytical_points_evaluated = 0;
  std::uint64_t python_field_calls = 0;
  std::uint64_t density_function_calls = 0;
  std::uint64_t temperature_function_calls = 0;
  std::uint64_t electron_abundance_function_calls = 0;
  std::uint64_t ion_abundance_function_calls = 0;
  std::uint64_t coordinate_values_transformed = 0;
  std::uint64_t coordinate_bytes_copied = 0;
  std::uint64_t field_output_bytes_copied = 0;
  std::uint64_t analytical_batch_min = 0;
  std::uint64_t analytical_batch_max = 0;
  std::uint64_t analytical_batch_size_sum = 0;

  std::uint64_t operator_requests = 0;
  std::uint64_t operator_constructions = 0;
  std::uint64_t operator_cache_hits = 0;
  std::uint64_t operator_cache_length_misses = 0;
  std::uint64_t peak_operator_cache_entries = 0;
  std::uint64_t peak_combined_operator_cache_entries = 0;
  std::uint64_t peak_combined_operator_cache_bytes = 0;
  std::uint64_t nontrivial_operator_constructions = 0;
  std::uint64_t identity_operator_constructions = 0;

  std::uint64_t individual_segment_view_allocations = 0;
  std::uint64_t individual_offset_view_allocations = 0;
  std::uint64_t global_segment_view_allocations = 0;
  std::uint64_t global_offset_view_allocations = 0;
  std::uint64_t host_mirror_creation_requests = 0;
  std::uint64_t deep_copy_calls = 0;
  std::uint64_t mirror_view_and_copy_calls = 0;
  std::uint64_t logical_payload_bytes = 0;
  std::uint64_t maximum_individual_ray_segments = 0;
  std::uint64_t total_final_packed_segments = 0;

  std::array<std::uint64_t,
             static_cast<std::size_t>(OperatorPurpose::Count)>
      operator_purpose_requests{};
  std::array<std::uint64_t,
             static_cast<std::size_t>(OperatorPurpose::Count)>
      operator_purpose_constructions{};
  std::array<std::uint64_t,
             static_cast<std::size_t>(OperatorPurpose::Count)>
      operator_purpose_cache_hits{};
};

struct RayProfile {
  std::uint64_t ray_index = 0;
  std::uint64_t visible = 0;
  std::uint64_t pilot_attempts = 0;
  std::uint64_t pilot_restarts = 0;
  std::uint64_t refinement_trials = 0;
  std::uint64_t segments = 0;
  std::uint64_t analytical_points_requested = 0;
  std::uint64_t analytical_points_evaluated = 0;
  std::uint64_t operator_constructions = 0;
  std::uint64_t milliseconds_ns = 0;
  std::uint64_t reference_verification_iterations = 0;
  std::uint64_t probe_segments_generated = 0;
  std::uint64_t reference_segments_subdivided = 0;
  std::uint64_t reference_segments = 0;
  std::uint64_t compression_passes = 0;
  std::uint64_t mergers_applied = 0;
  std::uint64_t overlap_candidates_not_applied = 0;
};

class LongitudinalProfiler {
 public:
  explicit LongitudinalProfiler(bool detail_mode = false)
      : detail(detail_mode) {}

  bool enabled = true;
  bool detail = false;

  LongitudinalCounters counters;
  std::array<StageStats, static_cast<std::size_t>(Stage::Count)> stages{};
  std::array<StageStats, 24> categories{};
  std::array<BatchStats, static_cast<std::size_t>(AnalyticalStage::Count)>
      analytical_stages{};
  std::vector<RayProfile> rays;
  std::vector<SpectralErrorDiagnostic> spectral_errors;
  std::uint64_t total_seconds_ns = 0;
  std::uint64_t posterior_reprocessing_seconds_ns = 0;
  std::uint64_t other_seconds_ns = 0;
  std::size_t current_ray = 0;
  std::string image_resolution;
  std::string ray_bounds;
  std::string image_bounds;
  std::uint64_t initial_ray_samples = 0;
  std::string integration_tolerance;
  std::string longitudinal_error_normalization;
  std::string longitudinal_absolute_budget_fraction;
  std::string longitudinal_compression_budget_fraction;
  std::string number_density_scale;
  std::string temperature_scale;
  std::string length_scale_cm;
  std::string reference_frequencies;
  std::string model_identifier;
  std::string kokkos_backend;

  std::chrono::steady_clock::time_point total_start;

  void begin_total() {
    total_start = std::chrono::steady_clock::now();
  }

  void end_total() {
    total_seconds_ns += duration_ns(total_start);
  }

  static std::uint64_t duration_ns(
      const std::chrono::steady_clock::time_point& start) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start)
            .count());
  }

  void record_stage(Stage stage,
                    std::uint64_t elapsed_ns) {
    stages[static_cast<std::size_t>(stage)].inclusive_seconds_ns += elapsed_ns;
  }

  void record_category(std::size_t category,
                       std::uint64_t elapsed_ns) {
    if (category < categories.size()) {
      categories[category].inclusive_seconds_ns += elapsed_ns;
    }
  }

  void record_analytical_request(AnalyticalStage stage,
                                 std::size_t count) {
    ++counters.analytical_batch_calls;
    counters.analytical_points_requested += count;
    counters.analytical_points_evaluated += count;
    counters.analytical_batch_size_sum += count;
    if (counters.analytical_batch_min == 0 || count < counters.analytical_batch_min) {
      counters.analytical_batch_min = count;
    }
    if (count > counters.analytical_batch_max) {
      counters.analytical_batch_max = count;
    }
    BatchStats& stats =
        analytical_stages[static_cast<std::size_t>(stage)];
    ++stats.batch_calls;
    stats.points_requested += count;
    stats.points_evaluated += count;
    if (stats.min_batch == 0 || count < stats.min_batch) {
      stats.min_batch = count;
    }
    if (count > stats.max_batch) {
      stats.max_batch = count;
    }
    if (detail) {
      rays.resize(std::max(rays.size(), current_ray + 1));
      rays[current_ray].analytical_points_requested += count;
      rays[current_ray].analytical_points_evaluated += count;
    }
  }

  RayProfile& ray(std::size_t ray_index) {
    if (rays.size() <= ray_index) {
      rays.resize(ray_index + 1);
    }
    RayProfile& profile = rays[ray_index];
    profile.ray_index = ray_index;
    return profile;
  }

  void write_report(const std::string& path) const;
};

inline const char* stage_name(Stage stage) {
  static const char* names[] = {
      "ray_geometry", "initial_sampling", "pilot_integration",
      "adaptive_refinement", "reference_verification", "compression",
      "ray_packing", "global_packing", "other", "global_pilot"};
  return names[static_cast<std::size_t>(stage)];
}

inline const char* analytical_stage_name(AnalyticalStage stage) {
  static const char* names[] = {
      "initial_pilot", "recursive_adaptive_refinement",
      "reference_ray_verification", "longitudinal_compression", "global_pilot"};
  return names[static_cast<std::size_t>(stage)];
}

inline void LongitudinalProfiler::write_report(const std::string& path) const {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("cannot open longitudinal profiling report: " + path);
  }
  out << std::setprecision(17);
  out << "section,key,ray,value\n";
  out << "metadata,detailed,all," << (detail ? 1 : 0) << '\n';
  out << "metadata,schema_version,all,2\n";
  out << "metadata,time_unit,all,nanoseconds\n";
  out << "metadata,image_resolution,all,"
      << csv_escape(image_resolution) << '\n';
  out << "metadata,ray_bounds,all," << csv_escape(ray_bounds) << '\n';
  out << "metadata,image_bounds,all," << csv_escape(image_bounds) << '\n';
  out << "metadata,initial_ray_samples,all," << initial_ray_samples << '\n';
  out << "metadata,integration_tolerance,all," << integration_tolerance << '\n';
  out << "metadata,longitudinal_error_normalization,all,"
      << csv_escape(longitudinal_error_normalization) << '\n';
  out << "metadata,longitudinal_absolute_budget_fraction,all,"
      << longitudinal_absolute_budget_fraction << '\n';
  out << "metadata,longitudinal_compression_budget_fraction,all,"
      << longitudinal_compression_budget_fraction << '\n';
  out << "metadata,n0,all," << number_density_scale << '\n';
  out << "metadata,temperature0,all," << temperature_scale << '\n';
  out << "metadata,length0_cm,all," << length_scale_cm << '\n';
  out << "metadata,reference_frequencies,all,"
      << csv_escape(reference_frequencies) << '\n';
  out << "metadata,model_identifier,all,"
      << csv_escape(model_identifier) << '\n';
  out << "metadata,kokkos_backend,all,"
      << csv_escape(kokkos_backend) << '\n';
  out << "timing,total_seconds_ns,all," << total_seconds_ns << '\n';

#define RFF_PROFILE_COUNTER(name) \
  out << "counter," #name ",all," << counters.name << '\n'

  RFF_PROFILE_COUNTER(rays_submitted);
  RFF_PROFILE_COUNTER(global_normalization_passes);
  RFF_PROFILE_COUNTER(posterior_rays_reverified);
  RFF_PROFILE_COUNTER(global_pilot_extra_bytes);
  RFF_PROFILE_COUNTER(global_normalization_payload_bytes);
  RFF_PROFILE_COUNTER(peak_compression_budget_scratch_bytes);
  RFF_PROFILE_COUNTER(visible_rays);
  RFF_PROFILE_COUNTER(occulted_rays);
  RFF_PROFILE_COUNTER(pilot_attempts);
  RFF_PROFILE_COUNTER(pilot_restarts);
  RFF_PROFILE_COUNTER(pilot_failures);
  RFF_PROFILE_COUNTER(initial_intervals);
  RFF_PROFILE_COUNTER(pilot_subintervals);
  RFF_PROFILE_COUNTER(initial_midpoint_requests);
  RFF_PROFILE_COUNTER(initial_quarter_point_requests);
  RFF_PROFILE_COUNTER(initial_pilot_point_requests);
  RFF_PROFILE_COUNTER(discarded_visible_intervals);
  RFF_PROFILE_COUNTER(maximum_pilot_subdivision);
  RFF_PROFILE_COUNTER(refinement_trials);
  RFF_PROFILE_COUNTER(accepted_trials);
  RFF_PROFILE_COUNTER(rejected_trials);
  RFF_PROFILE_COUNTER(aborted_trials);
  RFF_PROFILE_COUNTER(child_trials_created);
  RFF_PROFILE_COUNTER(segments_accepted);
  RFF_PROFILE_COUNTER(refinement_rounds);
  RFF_PROFILE_COUNTER(maximum_refinement_depth);
  RFF_PROFILE_COUNTER(maximum_active_trials);
  RFF_PROFILE_COUNTER(reference_verification_iterations);
  RFF_PROFILE_COUNTER(reference_segments_inspected);
  RFF_PROFILE_COUNTER(local_verification_evaluations);
  RFF_PROFILE_COUNTER(locally_failing_segments);
  RFF_PROFILE_COUNTER(tightened_reference_segments);
  RFF_PROFILE_COUNTER(global_intensity_comparisons);
  RFF_PROFILE_COUNTER(global_intensity_comparison_failures);
  RFF_PROFILE_COUNTER(rays_requiring_local_refinement);
  RFF_PROFILE_COUNTER(full_probe_refinement_iterations);
  RFF_PROFILE_COUNTER(probe_segments_generated);
  RFF_PROFILE_COUNTER(reference_segments_subdivided);
  RFF_PROFILE_COUNTER(converged_reference_rays);
  RFF_PROFILE_COUNTER(final_reference_segments);
  RFF_PROFILE_COUNTER(compression_passes);
  RFF_PROFILE_COUNTER(compression_passes_with_mergers);
  RFF_PROFILE_COUNTER(adjacent_segment_pairs_considered);
  RFF_PROFILE_COUNTER(candidate_midpoint_evaluations);
  RFF_PROFILE_COUNTER(merger_candidates_assessed);
  RFF_PROFILE_COUNTER(merger_candidates_satisfied);
  RFF_PROFILE_COUNTER(mergers_applied);
  RFF_PROFILE_COUNTER(overlap_candidates_not_applied);
  RFF_PROFILE_COUNTER(global_compression_comparisons);
  RFF_PROFILE_COUNTER(global_compression_failures);
  RFF_PROFILE_COUNTER(compression_fallbacks);
  RFF_PROFILE_COUNTER(reference_segments_before_compression);
  RFF_PROFILE_COUNTER(candidate_compressed_segments);
  RFF_PROFILE_COUNTER(final_retained_segments);
  RFF_PROFILE_COUNTER(analytical_batch_calls);
  RFF_PROFILE_COUNTER(analytical_points_requested);
  RFF_PROFILE_COUNTER(analytical_points_evaluated);
  RFF_PROFILE_COUNTER(python_field_calls);
  RFF_PROFILE_COUNTER(density_function_calls);
  RFF_PROFILE_COUNTER(temperature_function_calls);
  RFF_PROFILE_COUNTER(electron_abundance_function_calls);
  RFF_PROFILE_COUNTER(ion_abundance_function_calls);
  RFF_PROFILE_COUNTER(coordinate_values_transformed);
  RFF_PROFILE_COUNTER(coordinate_bytes_copied);
  RFF_PROFILE_COUNTER(field_output_bytes_copied);
  RFF_PROFILE_COUNTER(analytical_batch_size_sum);
  RFF_PROFILE_COUNTER(analytical_batch_min);
  RFF_PROFILE_COUNTER(analytical_batch_max);
  RFF_PROFILE_COUNTER(operator_requests);
  RFF_PROFILE_COUNTER(operator_constructions);
  RFF_PROFILE_COUNTER(operator_cache_hits);
  RFF_PROFILE_COUNTER(operator_cache_length_misses);
  RFF_PROFILE_COUNTER(peak_operator_cache_entries);
  RFF_PROFILE_COUNTER(peak_combined_operator_cache_entries);
  RFF_PROFILE_COUNTER(peak_combined_operator_cache_bytes);
  RFF_PROFILE_COUNTER(nontrivial_operator_constructions);
  RFF_PROFILE_COUNTER(identity_operator_constructions);
  RFF_PROFILE_COUNTER(individual_segment_view_allocations);
  RFF_PROFILE_COUNTER(individual_offset_view_allocations);
  RFF_PROFILE_COUNTER(global_segment_view_allocations);
  RFF_PROFILE_COUNTER(global_offset_view_allocations);
  RFF_PROFILE_COUNTER(host_mirror_creation_requests);
  RFF_PROFILE_COUNTER(deep_copy_calls);
  RFF_PROFILE_COUNTER(mirror_view_and_copy_calls);
  RFF_PROFILE_COUNTER(logical_payload_bytes);
  RFF_PROFILE_COUNTER(maximum_individual_ray_segments);
  RFF_PROFILE_COUNTER(total_final_packed_segments);
#undef RFF_PROFILE_COUNTER

  static const char* operator_purpose_names[] = {
      "initial_pilot",
      "refinement_coarse",
      "refinement_fine",
      "reference_context",
      "reference_verification_coarse",
      "reference_verification_fine",
      "reference_ray_integration",
      "probe_ray_integration",
      "compression_context",
      "compression_existing_segment",
      "compression_candidate",
      "final_compression_verification",
      "final_compression_reference",
      "final_compression_candidate",
      "global_pilot"};
  for (std::size_t i = 0;
       i < static_cast<std::size_t>(OperatorPurpose::Count); ++i) {
    out << "operator_purpose_requests," << operator_purpose_names[i] << ",all,"
        << counters.operator_purpose_requests[i] << '\n';
    out << "operator_purpose_constructions,"
        << operator_purpose_names[i] << ",all,"
        << counters.operator_purpose_constructions[i] << '\n';
    out << "operator_purpose_cache_hits,"
        << operator_purpose_names[i] << ",all,"
        << counters.operator_purpose_cache_hits[i] << '\n';
  }

  const double compression_factor =
      counters.final_retained_segments > 0
          ? static_cast<double>(counters.reference_segments_before_compression) /
                static_cast<double>(counters.final_retained_segments)
          : 0.0;
  out << "derived,global_compression_factor,all,"
      << compression_factor << '\n';
  const double removed_fraction =
      counters.reference_segments_before_compression > 0
          ? 1.0 -
                static_cast<double>(counters.final_retained_segments) /
                    static_cast<double>(
                        counters.reference_segments_before_compression)
          : 0.0;
  out << "derived,segment_fraction_removed,all,"
      << removed_fraction << '\n';
  const double hit_fraction =
      counters.operator_requests > 0
          ? static_cast<double>(counters.operator_cache_hits) /
                static_cast<double>(counters.operator_requests)
          : 0.0;
  out << "derived,operator_cache_hit_fraction,all,"
      << hit_fraction << '\n';

  for (std::size_t i = 0; i < stages.size(); ++i) {
    out << "inclusive_stage," << stage_name(static_cast<Stage>(i)) << ",all,"
        << stages[i].inclusive_seconds_ns << '\n';
  }
  out << "inclusive_stage,posterior_reprocessing,all,"
      << posterior_reprocessing_seconds_ns << '\n';
  std::uint64_t stage_sum = 0;
  for (const StageStats& stage : stages) {
    stage_sum += stage.inclusive_seconds_ns;
  }
  const std::uint64_t unattributed =
      stage_sum < total_seconds_ns ? total_seconds_ns - stage_sum : 0;
  out << "timing,unattributed_seconds_ns,all," << unattributed << '\n';
  const std::int64_t residual =
      static_cast<std::int64_t>(total_seconds_ns) -
      static_cast<std::int64_t>(stage_sum);
  out << "timing,stage_timing_residual_seconds_ns,all,"
      << residual << '\n';
  static const char* category_names[] = {
      "coordinate_transformation",
      "python_coordinate_array_creation",
      "python_density_evaluation",
      "python_temperature_evaluation",
      "python_electron_abundance_evaluation",
      "python_ion_abundance_evaluation",
      "python_output_conversion",
      "python_output_copy",
      "physical_sample_normalization",
      "segment_operator_construction",
      "pilot_context_construction",
      "refinement_error_evaluation",
      "child_context_construction",
      "reference_ray_integration",
      "probe_ray_integration",
      "compression_candidate_evaluation",
      "compressed_ray_integration",
      "sample_request_construction",
      "refinement_frontier_construction",
      "verification_buffer_construction",
      "compression_buffer_construction",
      "segment_sorting",
      "kokkos_view_allocation",
      "kokkos_host_device_transfer"};
  for (std::size_t i = 0; i < categories.size(); ++i) {
    out << "exclusive_category," << category_names[i] << ",all,"
        << categories[i].inclusive_seconds_ns << '\n';
  }
  for (std::size_t i = 0;
       i < static_cast<std::size_t>(AnalyticalStage::Count); ++i) {
    const BatchStats& stats =
        analytical_stages[i];
    const double mean = stats.batch_calls > 0
                            ? static_cast<double>(stats.points_evaluated) /
                                  static_cast<double>(stats.batch_calls)
                            : 0.0;
    out << "analytical_stage,"
        << analytical_stage_name(static_cast<AnalyticalStage>(i))
        << ",all,batches=" << stats.batch_calls
        << ";points_requested=" << stats.points_requested
        << ";points_evaluated=" << stats.points_evaluated
        << ";python_field_calls=" << stats.python_field_calls
        << ";mean_batch=" << mean
        << ";min_batch=" << stats.min_batch
        << ";max_batch=" << stats.max_batch
        << ";inclusive_ns=" << stats.inclusive_seconds_ns << '\n';
  }
  for (const auto& diagnostic : spectral_errors) {
#define RFF_SPECTRAL(field) \
    out << "spectral_diagnostic," #field "," << diagnostic.frequency << ',' \
        << diagnostic.field << '\n'
    RFF_SPECTRAL(initial_mean);
    RFF_SPECTRAL(posterior_mean);
    RFF_SPECTRAL(pilot);
    RFF_SPECTRAL(reference);
    RFF_SPECTRAL(probe);
    RFF_SPECTRAL(compressed);
    RFF_SPECTRAL(reference_discrepancy);
    RFF_SPECTRAL(compression_discrepancy);
    RFF_SPECTRAL(reference_budget);
    RFF_SPECTRAL(compression_budget);
    RFF_SPECTRAL(allocated_budget);
    RFF_SPECTRAL(relative_discrepancy);
    RFF_SPECTRAL(signed_discrepancy);
    RFF_SPECTRAL(absolute_ray_fraction);
#undef RFF_SPECTRAL
  }
  if (detail) {
    for (const RayProfile& ray_profile : rays) {
      out << "ray," << ray_profile.ray_index << ",pilot_attempts,"
          << ray_profile.pilot_attempts << '\n';
      out << "ray," << ray_profile.ray_index << ",pilot_restarts,"
          << ray_profile.pilot_restarts << '\n';
      out << "ray," << ray_profile.ray_index << ",visible,"
          << ray_profile.visible << '\n';
      out << "ray," << ray_profile.ray_index << ",refinement_trials,"
          << ray_profile.refinement_trials << '\n';
      out << "ray," << ray_profile.ray_index
          << ",reference_verification_iterations,"
          << ray_profile.reference_verification_iterations << '\n';
      out << "ray," << ray_profile.ray_index << ",probe_segments_generated,"
          << ray_profile.probe_segments_generated << '\n';
      out << "ray," << ray_profile.ray_index
          << ",reference_segments_subdivided,"
          << ray_profile.reference_segments_subdivided << '\n';
      out << "ray," << ray_profile.ray_index << ",segments,"
          << ray_profile.segments << '\n';
      out << "ray," << ray_profile.ray_index << ",compression_passes,"
          << ray_profile.compression_passes << '\n';
      out << "ray," << ray_profile.ray_index << ",mergers_applied,"
          << ray_profile.mergers_applied << '\n';
      out << "ray," << ray_profile.ray_index
          << ",overlap_candidates_not_applied,"
          << ray_profile.overlap_candidates_not_applied << '\n';
      out << "ray," << ray_profile.ray_index << ",analytical_points_requested,"
          << ray_profile.analytical_points_requested << '\n';
      out << "ray," << ray_profile.ray_index << ",analytical_points_evaluated,"
          << ray_profile.analytical_points_evaluated << '\n';
      out << "ray," << ray_profile.ray_index << ",operator_constructions,"
          << ray_profile.operator_constructions << '\n';
      out << "ray," << ray_profile.ray_index << ",sampling_seconds_ns,"
          << ray_profile.milliseconds_ns << '\n';
    }
  }
  if (!out) {
    throw std::runtime_error("failed while writing longitudinal profiling report");
  }
}

class ScopedAnalyticalTimer {
 public:
  ScopedAnalyticalTimer(LongitudinalProfiler* profiler,
                        AnalyticalStage stage)
      : profiler(profiler && profiler->enabled && profiler->detail
                    ? profiler : nullptr),
        stage(stage),
        start(profiler && profiler->enabled && profiler->detail
                  ? std::chrono::steady_clock::now()
                  : std::chrono::steady_clock::time_point{}) {}
  ~ScopedAnalyticalTimer() {
    if (profiler && profiler->detail) {
      const std::uint64_t elapsed =
          static_cast<std::uint64_t>(
              std::chrono::duration_cast<std::chrono::nanoseconds>(
                  std::chrono::steady_clock::now() - start)
                  .count());
      profiler->analytical_stages[static_cast<std::size_t>(stage)]
          .inclusive_seconds_ns += elapsed;
    }
  }
 private:
  LongitudinalProfiler* profiler;
  AnalyticalStage stage;
  std::chrono::steady_clock::time_point start;
};

class ScopedProfileTimer {
 public:
  ScopedProfileTimer(LongitudinalProfiler* profiler,
                     Stage stage)
      : profiler(profiler && profiler->enabled ? profiler : nullptr),
        stage(stage),
        start(profiler && profiler->enabled
                  ? std::chrono::steady_clock::now()
                  : std::chrono::steady_clock::time_point{}) {}

  ~ScopedProfileTimer() {
    if (profiler) {
      profiler->record_stage(
          stage,
          static_cast<std::uint64_t>(
              std::chrono::duration_cast<std::chrono::nanoseconds>(
                  std::chrono::steady_clock::now() - start)
                  .count()));
    }
  }

 private:
  LongitudinalProfiler* profiler;
  Stage stage;
  std::chrono::steady_clock::time_point start;
};

class ScopedCategoryTimer {
 public:
  ScopedCategoryTimer(LongitudinalProfiler* profiler,
                      std::size_t category)
      : profiler(profiler && profiler->enabled && profiler->detail
                    ? profiler : nullptr),
        category(category),
        start(profiler && profiler->enabled && profiler->detail
                  ? std::chrono::steady_clock::now()
                  : std::chrono::steady_clock::time_point{}) {}

  ~ScopedCategoryTimer() {
    if (profiler && profiler->detail) {
      profiler->record_category(
          category,
          static_cast<std::uint64_t>(
              std::chrono::duration_cast<std::chrono::nanoseconds>(
                  std::chrono::steady_clock::now() - start)
                  .count()));
    }
  }

 private:
  LongitudinalProfiler* profiler;
  std::size_t category;
  std::chrono::steady_clock::time_point start;
};

}  // namespace rff_profile
