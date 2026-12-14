#define main rff_transfer_main
#include "../src/main.cpp"
#undef main

namespace {
void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

bool same_operator(const SegmentOperator& a, const SegmentOperator& b) {
  return a.optical_depth == b.optical_depth &&
         a.transmission == b.transmission &&
         a.source_contribution == b.source_contribution;
}

void test_reference_frequencies() {
  Options options;
  options.frequency_min = 1e9;
  options.frequency_max = 1e12;
  options.frequency_count = 100;
  options.reference_frequency_count = 7;
  const auto grid = spectrum_frequencies(options);
  const auto refs = adaptive_reference_frequencies(options);
  require(adaptive_reference_frequency_indices(options) ==
              std::vector<std::size_t>{0, 17, 33, 50, 66, 83, 99},
          "reference spectrum indices differ");
  require(refs == std::vector<double>{grid[0], grid[17], grid[33], grid[50],
                                      grid[66], grid[83], grid[99]},
          "references must be the nearest spectrum entries");
  options.reference_frequency_count = 2;
  require(adaptive_reference_frequencies(options) ==
              std::vector<double>{grid.front(), grid.back()},
          "two references must select both endpoints");
  options.reference_frequency_count = options.frequency_count;
  require(adaptive_reference_frequencies(options) == grid,
          "all spectrum entries must be selectable");
}

void test_cache() {
  CompensatedSum sum;
  sum.add(1.0e20L);
  for (std::size_t i = 0; i < 32768; ++i) sum.add(1.0L);
  require(sum.value() > 1.0e20L, "quadrature summation lost faint contributions");
  require(weighted_intensity(1.0, std::numeric_limits<double>::denorm_min()) > 0.0L,
          "small positive intensity was lost");
  rff_profile::LongitudinalProfiler profiler;
  CachedOperatorPartition::Tracker tracker{&profiler};
  {
    const double lower = 0.1, upper = 0.7, scale = 6.957e10;
    const double middle = lower + (upper - lower) * 0.5;
    const FlowSample center{1e4, 1e10, 1.0, false};
    const FlowSample left{1.1e4, 2e10, 1.2, false};
    const FlowSample right{0.9e4, 3e10, 1.4, false};
    const std::vector<double> frequencies{1e9, 1e10};
    std::vector<AdaptiveContext> contexts(frequencies.size());
    for (auto& context : contexts) context.ray_error_scale = 1.0;
    std::vector<SegmentOperator> left_ops, right_ops;
    bool missed = false;
    double construction_length = 0.0;
    refinement_criteria_pass(center, left, right, upper - lower,
                             (upper - lower) * scale, scale, frequencies,
                             contexts, 1.0, left_ops, right_ops, missed, false,
                             nullptr, rff_profile::OperatorPurpose::RefinementCoarse,
                             rff_profile::OperatorPurpose::RefinementFine,
                             nullptr, nullptr, 0, &construction_length);
    require(construction_length == (upper - lower) * scale * 0.5,
            "wrong construction length");
    const std::vector<AdaptiveSegment> children{
        {lower, middle, left}, {middle, upper, right}};
    const auto contexts_with_floor = build_segment_pilot_contexts(
        children, frequencies, scale, std::vector<double>(frequencies.size(), 1.0));
    for (std::size_t f = 0; f < frequencies.size(); ++f) {
      const auto first = segment_operator(
          left, frequencies[f], (middle - lower) * scale);
      const auto second = segment_operator(
          right, frequencies[f], (upper - middle) * scale);
      const double physical_intensity =
          second.transmission * first.source_contribution +
          second.source_contribution;
      require(contexts_with_floor[0][f].ray_intensity == physical_intensity,
              "physical ray intensity includes the legacy error floor");
      require(contexts_with_floor[0][f].ray_error_scale == 1.0,
              "legacy error scale was not preserved");
    }
    CachedOperatorPartition cache;
    cache.attach(&tracker);
    cache.resize_replace(2, frequencies.size());
    for (std::size_t f = 0; f < frequencies.size(); ++f) {
      cache.set(children, 0, f, construction_length, left_ops[f]);
      cache.set(children, 1, f, construction_length, right_ops[f]);
    }
    CachedOperatorPartition probe = cache;
    CachedOperatorPartition selective;
    selective.attach(&tracker);
    selective.resize_replace(2, frequencies.size());
    for (std::size_t f = 0; f < frequencies.size(); ++f) {
      selective.copy_entry(probe, 0, 0, f);
      selective.copy_entry(probe, 1, 1, f);
    }
    CachedOperatorPartition full_reference = std::move(probe);
    CachedOperatorPartition selective_reference = std::move(selective);
    for (CachedOperatorPartition* partition :
         {&full_reference, &selective_reference}) {
      for (std::size_t i = 0; i < children.size(); ++i) {
        for (std::size_t f = 0; f < frequencies.size(); ++f) {
          const std::size_t entry = i * frequencies.size() + f;
          require(partition->physical_lengths[entry] == construction_length,
                  "refinement propagation lost construction length");
          const double explicit_length =
              (children[i].upper - children[i].lower) * scale;
          const auto result = partition->get(
              children, i, f, f, frequencies[f], explicit_length,
              rff_profile::OperatorPurpose::ReferenceContext, &profiler);
          require(same_operator(result, segment_operator(
                      children[i].sample, frequencies[f], explicit_length)),
                  "refined partition reused mismatched operator");
        }
      }
    }
    const auto previous_misses = profiler.counters.operator_cache_length_misses;
    for (std::size_t i = 0; i < children.size(); ++i) {
      const double explicit_length =
          (children[i].upper - children[i].lower) * scale;
      require(explicit_length != construction_length, "expected length mismatch");
      for (std::size_t f = 0; f < frequencies.size(); ++f) {
        const auto actual = cache.get(
            children, i, f, f, frequencies[f], explicit_length,
            rff_profile::OperatorPurpose::ProbeRayIntegration, &profiler);
        require(same_operator(actual, segment_operator(
                    children[i].sample, frequencies[f], explicit_length)),
                "mismatched operator was reused");
      }
    }
    require(profiler.counters.operator_cache_length_misses == previous_misses + 4,
            "length misses not counted");

    std::vector<AdaptiveSegment> reversed{children[1], children[0]};
    CachedOperatorPartition reordered;
    reordered.attach(&tracker);
    reordered.resize_replace(2, frequencies.size());
    for (std::size_t f = 0; f < frequencies.size(); ++f) {
      reordered.copy_entry(cache, 1, 0, f);
      reordered.copy_entry(cache, 0, 1, f);
    }
    reordered.sort_segments(reversed);
    require(reversed[0].lower == lower, "segments not sorted");
    for (std::size_t i = 0; i < reversed.size(); ++i) {
      for (std::size_t f = 0; f < frequencies.size(); ++f) {
        const auto before = profiler.counters.operator_cache_hits;
        reordered.get(reversed, i, f, f, frequencies[f],
                      (reversed[i].upper - reversed[i].lower) * scale,
                      rff_profile::OperatorPurpose::CompressionContext,
                      &profiler);
        require(profiler.counters.operator_cache_hits == before + 1,
                "sorting lost an operator");
      }
    }
    reordered.truncate(1);
    require(reordered.valid_entry_count == frequencies.size(),
            "truncation lost retained entries");
    const auto hits = profiler.counters.operator_cache_hits;
    reordered.get(reversed, 0, 0, 0, frequencies[0],
                  (middle - lower) * scale,
                  rff_profile::OperatorPurpose::CompressionContext, &profiler);
    require(profiler.counters.operator_cache_hits == hits + 1,
            "truncation invalidated retained operator");
    require(profiler.counters.peak_combined_operator_cache_entries >
                profiler.counters.peak_operator_cache_entries,
            "combined cache peak not tracked");
    require(profiler.counters.peak_combined_operator_cache_bytes > 0,
            "cache storage not tracked");
  }
  require(tracker.live_entries == 0 && tracker.live_bytes == 0,
          "cache lifetime accounting unbalanced");
  require(profiler.counters.operator_requests ==
              profiler.counters.operator_constructions +
                  profiler.counters.operator_cache_hits,
          "operator accounting inconsistent");
}

void compare_partitions(const char* parameter_file, bool expect_fallback) {
  Options options = parse_parameter_file(parameter_file);
  const AnalyticalModel model(options.input);
  const ImageGeometry image = make_image_geometry(options);
  {
    Options fixed = options;
    fixed.adaptive_longitudinal = false;
    fixed.number_density_scale = 1e10;
    const std::vector<std::array<double, 2>> irregular{
        {-0.9, 0.1}, {0.15, -0.65}, {0.7, 0.4},
        {0.1, 0.9}, {-0.2, -0.4}, {0.53, -0.32}};
    const auto samples = build_analytical_ray_samples(model, image, fixed, irregular);
    auto rectangular = image;
    rectangular.nx = 2;
    rectangular.ny = 3;
    for (const double frequency : adaptive_reference_frequencies(options)) {
      StopLocationView ray_stops("ray_stops", irregular.size());
      StopLocationView image_stops("image_stops", irregular.size());
      const auto rays = compute_adaptive_ray_intensities(
          samples, frequency, fixed.length_scale_cm, 1e-3, ray_stops);
      const auto regular = compute_adaptive_image(
          samples, rectangular, frequency, fixed.length_scale_cm, 1e-3,
          image_stops);
      const auto host_rays =
          Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rays);
      const auto host_image =
          Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), regular);
      const auto host_ray_stops =
          Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ray_stops);
      const auto host_image_stops =
          Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), image_stops);
      for (std::size_t ray = 0; ray < irregular.size(); ++ray) {
        require(host_rays(ray) == host_image(ray / 3, ray % 3),
                "arbitrary-ray intensity differs from regular image");
        require(host_ray_stops(ray) == host_image_stops(ray) ||
                    (std::isnan(host_ray_stops(ray)) &&
                     std::isnan(host_image_stops(ray))),
                "arbitrary-ray cutoff differs from regular image");
      }
    }
    bool rejected = false;
    try {
      compute_adaptive_ray_intensities(
          samples, options.frequency_min, fixed.length_scale_cm, 1e-3,
          StopLocationView("wrong_stop_count", 1));
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    require(rejected, "mismatched arbitrary-ray cutoff view was accepted");
  }
  const auto coordinates = regular_image_ray_coordinates(image);
  const auto frequencies = adaptive_reference_frequencies(options);
  rff_profile::LongitudinalProfiler cached_profile, uncached_profile;
  options.disable_longitudinal_operator_cache = false;
  const auto cached = build_adaptive_analytical_ray_samples(
      model, image, options, coordinates, frequencies, &cached_profile);
  options.disable_longitudinal_operator_cache = true;
  const auto uncached = build_adaptive_analytical_ray_samples(
      model, image, options, coordinates, frequencies, &uncached_profile);
  const auto cached_offsets = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace(), cached.offsets);
  const auto uncached_offsets = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace(), uncached.offsets);
  require(cached_offsets.extent(0) == uncached_offsets.extent(0),
          "ray counts differ");
  for (std::size_t i = 0; i < cached_offsets.extent(0); ++i) {
    require(cached_offsets(i) == uncached_offsets(i), "ray partitions differ");
  }
  const auto cached_segments = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace(), cached.segments);
  const auto uncached_segments = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace(), uncached.segments);
  require(cached_segments.extent(0) == uncached_segments.extent(0),
          "segment counts differ");
  for (std::size_t i = 0; i < cached_segments.extent(0); ++i) {
    for (std::size_t field = 0; field < kAdaptiveSegmentFieldCount; ++field) {
      require(cached_segments(i, field) == uncached_segments(i, field),
              "segment values differ");
    }
  }
  require(cached_profile.counters.compression_fallbacks ==
              uncached_profile.counters.compression_fallbacks,
          "compression fallback decisions differ");
  if (expect_fallback) {
    require(cached_profile.counters.locally_failing_segments > 0,
            "fixture did not exercise selective refinement");
    require(cached_profile.counters.compression_fallbacks > 0,
            "fixture did not exercise compression fallback");
    require(cached_profile.counters.operator_cache_length_misses > 0,
            "fixture did not exercise exact-length misses");

    options.longitudinal_error_normalization = "pilot_image_mean";
    options.longitudinal_compression_budget_fraction = 0.0;
    const std::vector<std::array<double, 2>> weighted_rays{{0.0, 0.0}, {0.5, 0.0}};
    options.longitudinal_absolute_budget_fraction = 0.0;
    const std::vector<double> mean(frequencies.size(), 0.0);
    const std::vector<double> caps(frequencies.size(),
                                   std::numeric_limits<double>::infinity());
    const LongitudinalRayBudget policy{options, mean, caps, caps, false};
    LongitudinalRayDiagnostics diagnostics(frequencies.size());
    build_adaptive_analytical_ray_samples(
        model, image, options, {weighted_rays[0]}, frequencies, nullptr,
        false, 0, &policy, &diagnostics);
    for (std::size_t f = 0; f < frequencies.size(); ++f) {
      require(diagnostics.reference[f] > 0.0,
              "reference budget fixture must emit");
      require(diagnostics.reference_required[f] <= diagnostics.reference_budget[f],
              "reference local requirement exceeds accepted budget");
    }
    options.longitudinal_absolute_budget_fraction = 0.1;
    rff_profile::LongitudinalProfiler combined, first, second;
    build_globally_normalized_rays(model, image, options, weighted_rays,
                                   frequencies, {1.0, 3.0}, &combined);
    build_globally_normalized_rays(model, image, options, {weighted_rays[0]},
                                   frequencies, {1.0}, &first);
    build_globally_normalized_rays(model, image, options, {weighted_rays[1]},
                                   frequencies, {1.0}, &second);
    rff_profile::LongitudinalProfiler packed_profile;
    const std::vector<double> weights{1.0, 3.0};
    std::vector<LongitudinalRayDiagnostics> packed_diagnostics;
    build_analytical_ray_samples(model, image, options, weighted_rays,
                                 &packed_profile, &weights, &packed_diagnostics);
    require(packed_diagnostics.size() == weighted_rays.size(),
            "packed ray diagnostics are missing");
    for (std::size_t f = 0; f < frequencies.size(); ++f) {
      require(first.spectral_errors[f].pilot != second.spectral_errors[f].pilot,
              "weighted fixture must have unequal ray intensities");
      const auto expected = (first.spectral_errors[f].pilot +
                             3.0 * second.spectral_errors[f].pilot) / 4.0;
      const auto actual = combined.spectral_errors[f].initial_mean;
      require(std::abs(actual - expected) <= std::abs(expected) * 1e-14,
              "unequal quadrature weights produced an incorrect mean");
      require(packed_profile.spectral_errors[f].initial_mean == actual,
              "packed ray builder ignored supplied quadrature weights");
      for (const auto& diagnostic : packed_diagnostics) {
        require(diagnostic.reference_required[f] <= diagnostic.reference_budget[f],
                "packed ray diagnostics exceed reference budget");
      }
      require(combined.spectral_errors[f].compression_discrepancy == 0.0,
              "zero compression budget changed the reference ray");
    }
    options.longitudinal_compression_budget_fraction = 0.1;
    options.disable_longitudinal_operator_cache = false;
    const auto with_cache = build_globally_normalized_rays(
        model, image, options, weighted_rays, frequencies, {1.0, 3.0}, nullptr);
    options.disable_longitudinal_operator_cache = true;
    const auto without_cache = build_globally_normalized_rays(
        model, image, options, weighted_rays, frequencies, {1.0, 3.0}, nullptr);
    for (std::size_t ray = 0; ray < weighted_rays.size(); ++ray) {
      const auto a = Kokkos::create_mirror_view_and_copy(
          Kokkos::HostSpace(), with_cache[ray].segments);
      const auto b = Kokkos::create_mirror_view_and_copy(
          Kokkos::HostSpace(), without_cache[ray].segments);
      require(a.extent(0) == b.extent(0),
              "globally normalized partition sizes differ");
      for (std::size_t i = 0; i < a.extent(0); ++i) {
        for (std::size_t field = 0; field < kAdaptiveSegmentFieldCount; ++field) {
          require(a(i, field) == b(i, field),
                  "globally normalized partitions differ");
        }
      }
    }
  }
}
}  // namespace

int main(int argc, char** argv) {
  test_reference_frequencies();
  test_cache();
  if (argc > 1) {
    Kokkos::initialize(argc, argv);
    {
      compare_partitions(argv[1], argc > 2 &&
                                    std::string(argv[2]) == "--expect-fallback");
    }
    Kokkos::finalize();
  }
}
