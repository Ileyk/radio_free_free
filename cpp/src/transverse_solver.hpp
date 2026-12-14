#pragma once

struct TransverseRayEvaluation {
  AdaptiveRaySamples samples;
  std::vector<std::vector<double>> intensity;
  std::vector<std::vector<double>> stops;
};

struct TransverseTiming {
  std::uint64_t longitudinal_ns = 0;
  std::uint64_t reference_transfer_ns = 0;
  std::uint64_t tree_ns = 0;
  std::uint64_t tree_construction_refinement_ns = 0;
  std::uint64_t verification_ns = 0;
  std::uint64_t final_spectrum_ns = 0;
  std::size_t reconstructed_rays = 0;
  std::size_t verification_rays = 0;
  std::size_t geometric_refinements = 0;
  std::size_t peak_exploratory_batch_bytes = 0;
};

std::string transverse_filename(const std::string& spectrum,
                                const std::string& suffix) {
  const std::filesystem::path path(spectrum);
  return (path.parent_path() / (path.stem().string() + suffix)).string();
}

TransverseRayEvaluation evaluate_transverse_rays(
    const AnalyticalModel& model, const ImageGeometry& image,
    const Options& options, const std::vector<rff::transverse::RayRequest>& rays,
    const std::vector<double>& frequencies,
    rff_profile::LongitudinalProfiler* profiler, TransverseTiming& timing,
    bool cumulative_profile = false) {
  std::vector<std::array<double, 2>> coordinates;
  std::vector<double> weights;
  coordinates.reserve(rays.size());
  weights.reserve(rays.size());
  for (const auto& ray : rays) {
    coordinates.push_back({ray.u, ray.v});
    weights.push_back(ray.area);
  }
  const auto longitudinal_start = std::chrono::steady_clock::now();
  TransverseRayEvaluation result;
  const auto previous = profiler ? profiler->counters
                                 : rff_profile::LongitudinalCounters{};
  if (profiler && cumulative_profile) {
    profiler->counters.global_pilot_extra_bytes = 0;
  }
  result.samples = build_analytical_ray_samples(
      model, image, options, coordinates, profiler, &weights);
  if (profiler && cumulative_profile) {
    auto& counters = profiler->counters;
    if (options.longitudinal_error_normalization == "pilot_image_mean") {
      counters.converged_reference_rays += previous.converged_reference_rays;
      counters.final_reference_segments += previous.final_reference_segments;
      counters.reference_segments_before_compression +=
          previous.reference_segments_before_compression;
      counters.final_retained_segments += previous.final_retained_segments;
    }
    counters.total_final_packed_segments += previous.total_final_packed_segments;
    counters.global_normalization_payload_bytes = std::max(
        counters.global_normalization_payload_bytes,
        previous.global_normalization_payload_bytes);
    counters.global_pilot_extra_bytes = std::max(
        counters.global_pilot_extra_bytes, previous.global_pilot_extra_bytes);
    profiler->spectral_errors.clear();
  }
  timing.longitudinal_ns +=
      rff_profile::LongitudinalProfiler::duration_ns(longitudinal_start);
  timing.reconstructed_rays += rays.size();
  result.intensity.assign(rays.size(), std::vector<double>(frequencies.size()));
  result.stops.assign(rays.size(), std::vector<double>(frequencies.size()));
  const auto transfer_start = std::chrono::steady_clock::now();
  for (std::size_t f = 0; f < frequencies.size(); ++f) {
    StopLocationView stops("transverse_reference_stops", rays.size());
    const auto intensities = compute_adaptive_ray_intensities(
        result.samples, frequencies[f], options.length_scale_cm,
        options.relative_intensity_threshold, stops);
    const auto host_intensities =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), intensities);
    const auto host_stops =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), stops);
    for (std::size_t ray = 0; ray < rays.size(); ++ray) {
      result.intensity[ray][f] = host_intensities(ray);
      result.stops[ray][f] = host_stops(ray);
    }
  }
  timing.reference_transfer_ns +=
      rff_profile::LongitudinalProfiler::duration_ns(transfer_start);
  return result;
}

void validate_transverse_screen_area(
    const std::vector<rff::transverse::RayRequest>& rays,
    const ImageGeometry& image, const Options& options) {
  CompensatedSum sum;
  for (const auto& ray : rays) {
    if (!(ray.area > 0.0) || !std::isfinite(ray.area)) {
      throw std::runtime_error("invalid transverse quadrature weight");
    }
    sum.add(ray.area);
  }
  const long double expected =
      static_cast<long double>(image.u_max - image.u_min) *
      (image.v_max - image.v_min) * options.length_scale_cm *
      options.length_scale_cm;
  if (!(expected > 0.0L) || !std::isfinite(expected) ||
      std::abs(sum.value() - expected) >
          128 * std::numeric_limits<double>::epsilon() * expected) {
    throw std::runtime_error("transverse quadrature does not cover the screen");
  }
}

bool transverse_geometry_requires_refinement(
    const rff::transverse::Cell& cell, const AnalyticalModel& model,
    const ImageGeometry& image, unsigned minimum_depth) {
  if (cell.key.level + 1 >= minimum_depth) return false;
  for (const auto& object : model.opaque_objects) {
    double radius = object.radius;
    if (object.shape == OpaqueObject::Shape::Cylinder) {
      radius = std::hypot(radius, object.height * 0.5);
    }
    radius = std::nextafter(radius, std::numeric_limits<double>::infinity());
    const auto projection = [&](const Vector3& axis) {
      const long double x = static_cast<long double>(object.center.x) * axis.x;
      const long double y = static_cast<long double>(object.center.y) * axis.y;
      const long double z = static_cast<long double>(object.center.z) * axis.z;
      const long double axis_norm = std::sqrt(
          static_cast<long double>(axis.x) * axis.x +
          static_cast<long double>(axis.y) * axis.y +
          static_cast<long double>(axis.z) * axis.z);
      const long double extent = radius * axis_norm;
      const long double error = 64 * std::numeric_limits<double>::epsilon() *
                                (std::abs(x) + std::abs(y) + std::abs(z) + extent);
      return std::pair<long double, long double>{x + y + z, extent + error};
    };
    const auto u = projection(image.u);
    const auto v = projection(image.v);
    if (cell.u_min <= u.first + u.second && cell.u_max >= u.first - u.second &&
        cell.v_min <= v.first + v.second && cell.v_max >= v.first - v.second) {
      return true;
    }
  }
  return false;
}

void write_transverse_vtk(
    const std::string& path, const rff::transverse::Quadtree& tree,
    const ImageGeometry& image, const std::vector<double>& frequencies) {
  create_output_parent_directories(path);
  std::ofstream out(path);
  if (!out) throw std::runtime_error("cannot open transverse VTK: " + path);
  out << std::setprecision(17)
      << "# vtk DataFile Version 3.0\ntransverse quadrature\nASCII\n"
      << "DATASET UNSTRUCTURED_GRID\nPOINTS " << 4 * tree.leaves().size()
      << " double\n";
  for (const auto& cell : tree.leaves()) {
    const std::array<std::array<double, 2>, 4> corners{{
        {cell.u_min, cell.v_min}, {cell.u_max, cell.v_min},
        {cell.u_max, cell.v_max}, {cell.u_min, cell.v_max}}};
    for (const auto& point : corners) {
      out << image.u.x * point[0] + image.v.x * point[1] << ' '
          << image.u.y * point[0] + image.v.y * point[1] << ' '
          << image.u.z * point[0] + image.v.z * point[1] << '\n';
    }
  }
  out << "CELLS " << tree.leaves().size() << ' ' << 5 * tree.leaves().size()
      << '\n';
  for (std::size_t i = 0; i < tree.leaves().size(); ++i) {
    out << "4 " << 4*i << ' ' << 4*i+1 << ' ' << 4*i+2 << ' ' << 4*i+3 << '\n';
  }
  out << "CELL_TYPES " << tree.leaves().size() << '\n';
  for (std::size_t i = 0; i < tree.leaves().size(); ++i) out << "9\n";
  out << "CELL_DATA " << tree.leaves().size()
      << "\nSCALARS area_cm2 double 1\nLOOKUP_TABLE default\n";
  for (const auto& cell : tree.leaves()) out << cell.area << '\n';
  out << "SCALARS refinement_depth int 1\nLOOKUP_TABLE default\n";
  for (const auto& cell : tree.leaves()) out << cell.key.level << '\n';
  for (std::size_t f = 0; f < frequencies.size(); ++f) {
    out << "SCALARS intensity_reference_" << f
        << " double 1\nLOOKUP_TABLE default\n";
    for (const auto& cell : tree.leaves()) out << cell.fine[f] / cell.area << '\n';
    out << "SCALARS error_reference_" << f
        << " double 1\nLOOKUP_TABLE default\n";
    for (const auto& cell : tree.leaves()) out << cell.error[f] << '\n';
  }
  if (!out) throw std::runtime_error("failed writing transverse VTK: " + path);
}

void write_transverse_stop_points(
    const std::string& path, const ImageGeometry& image, double frequency,
    const std::vector<rff::transverse::RayRequest>& rays,
    const std::vector<std::vector<double>>& stops, std::size_t frequency_index) {
  std::vector<Vector3> points;
  for (std::size_t i = 0; i < rays.size(); ++i) {
    const double s = stops[i][frequency_index];
    if (!std::isfinite(s)) continue;
    points.push_back({image.u.x*rays[i].u + image.v.x*rays[i].v + image.los.x*s,
                      image.u.y*rays[i].u + image.v.y*rays[i].v + image.los.y*s,
                      image.u.z*rays[i].u + image.v.z*rays[i].v + image.los.z*s});
  }
  create_output_parent_directories(path);
  std::ofstream out(path);
  if (!out) throw std::runtime_error("cannot open transverse stop points: " + path);
  out << std::setprecision(17)
      << "# vtk DataFile Version 3.0\nbackground cutoff frequency_hz="
      << frequency << "\nASCII\nDATASET POLYDATA\nPOINTS " << points.size()
      << " double\n";
  for (const auto& p : points) out << p.x << ' ' << p.y << ' ' << p.z << '\n';
  out << "VERTICES " << points.size() << ' ' << 2 * points.size() << '\n';
  for (std::size_t i = 0; i < points.size(); ++i) out << "1 " << i << '\n';
  if (!out) throw std::runtime_error("failed writing transverse stop points: " + path);
}

void run_transverse_analytical(
    const AnalyticalModel& model, const ImageGeometry& image,
    const Options& options, rff_profile::LongitudinalProfiler* final_profiler) {
  using rff::transverse::Cell;
  using rff::transverse::RayRequest;
  using rff::transverse::Totals;
  using rff::transverse::ConvergenceFailure;
  const auto overall_start = std::chrono::steady_clock::now();
  const auto reference_frequencies = adaptive_reference_frequencies(options);
  const auto reference_indices = adaptive_reference_frequency_indices(options);
  const auto frequencies = spectrum_frequencies(options);
  TransverseTiming timing;
  rff_profile::LongitudinalProfiler exploratory_profiler =
      final_profiler ? *final_profiler : rff_profile::LongitudinalProfiler(false);
  exploratory_profiler.detail = false;
  auto* exploratory = final_profiler ? &exploratory_profiler : nullptr;
  const auto evaluator = [&](const std::vector<RayRequest>& requests) {
    auto evaluated = evaluate_transverse_rays(
        model, image, options, requests, reference_frequencies, exploratory, timing,
        true);
    const std::size_t bytes = evaluated.samples.segments.span() * sizeof(double) +
                              evaluated.samples.offsets.extent(0) * sizeof(std::size_t);
    timing.peak_exploratory_batch_bytes =
        std::max(timing.peak_exploratory_batch_bytes, bytes);
    return evaluated.intensity;
  };
  std::unique_ptr<rff::transverse::Quadtree> tree_ptr;
  const long double unavailable = std::numeric_limits<long double>::quiet_NaN();
  std::vector<long double> verification_signed(reference_frequencies.size(), unavailable);
  std::vector<long double> verification_error(reference_frequencies.size(), unavailable);
  std::vector<long double> shifted_error(reference_frequencies.size(), unavailable);
  bool pending_uniform_failure = false;
  bool pending_shifted_failure = false;
  try {
  const auto tree_start = std::chrono::steady_clock::now();
  const auto tree_nested_before = timing.longitudinal_ns + timing.reference_transfer_ns;
  tree_ptr = std::make_unique<rff::transverse::Quadtree>(
      image.nx, image.ny, image.u_min, image.u_max, image.v_min, image.v_max,
      options.length_scale_cm, reference_frequencies.size(),
      static_cast<unsigned>(options.transverse_maximum_depth),
      options.transverse_maximum_rays, options.transverse_refinement_batch_size,
      options.transverse_error_safety_factor, evaluator);
  auto& tree = *tree_ptr;
  const auto record_tree_work = [&](const auto& start, std::uint64_t previous_nested) {
    const auto elapsed = rff_profile::LongitudinalProfiler::duration_ns(start);
    const auto nested = timing.longitudinal_ns + timing.reference_transfer_ns -
                        previous_nested;
    if (nested > elapsed) {
      throw std::runtime_error("inconsistent transverse profiling intervals");
    }
    timing.tree_construction_refinement_ns += elapsed - nested;
  };
  record_tree_work(tree_start, tree_nested_before);
  const auto mandatory = [&](const Cell& cell) {
    return transverse_geometry_requires_refinement(
        cell, model, image,
        static_cast<unsigned>(options.transverse_opaque_boundary_minimum_depth));
  };
  const auto refine = [&](const std::vector<std::size_t>& selected) {
    for (const std::size_t index : selected) {
      if (mandatory(tree.leaves()[index])) ++timing.geometric_refinements;
    }
    const auto start = std::chrono::steady_clock::now();
    const auto nested_before = timing.longitudinal_ns + timing.reference_transfer_ns;
    tree.refine(selected);
    record_tree_work(start, nested_before);
  };
  const auto validate = [&](const std::vector<RayRequest>& requests,
                            rff_profile::LongitudinalProfiler* profiler) {
    validate_transverse_screen_area(requests, image, options);
    timing.verification_rays += requests.size();
    return evaluate_transverse_rays(
        model, image, options, requests, reference_frequencies, profiler, timing,
        profiler && profiler == exploratory);
  };

  TransverseRayEvaluation final_rays;
  std::vector<RayRequest> final_requests;
  Totals final_totals;
  for (;;) {
    Totals totals = tree.totals(options.transverse_relative_tolerance,
                                options.transverse_absolute_tolerance);
    auto selected = tree.select(
        totals, static_cast<unsigned>(options.transverse_minimum_depth), mandatory);
    if (!selected.empty()) {
      refine(selected);
      continue;
    }
    if (!totals.converged) {
      throw ConvergenceFailure("transverse maximum depth prevents convergence");
    }

    const auto verification_start = std::chrono::steady_clock::now();
    auto coarse_requests = tree.coarse_rays();
    auto coarse = validate(coarse_requests, exploratory);
    tree.update(coarse_requests, coarse.intensity);
    coarse = {};
    auto fine_requests = tree.fine_rays();
    auto fine = validate(fine_requests, exploratory);
    tree.update(fine_requests, fine.intensity);
    fine = {};
    totals = tree.totals(options.transverse_relative_tolerance,
                         options.transverse_absolute_tolerance);
    selected = tree.select(
        totals, static_cast<unsigned>(options.transverse_minimum_depth), mandatory);
    if (!selected.empty() || !totals.converged) {
      timing.verification_ns +=
          rff_profile::LongitudinalProfiler::duration_ns(verification_start);
      if (selected.empty()) {
        throw ConvergenceFailure("transverse maximum depth prevents validation");
      }
      refine(selected);
      continue;
    }

    const auto previous_spectrum = totals.spectrum;
    std::vector<std::size_t> all(tree.leaves().size());
    std::iota(all.begin(), all.end(), 0);
    refine(all);
    final_requests = tree.fine_rays();
    final_rays = validate(final_requests, exploratory);
    tree.update(final_requests, final_rays.intensity);
    final_totals = tree.totals(options.transverse_relative_tolerance,
                               options.transverse_absolute_tolerance);
    bool verification_passes = final_totals.converged;
    for (std::size_t f = 0; f < reference_frequencies.size(); ++f) {
      verification_signed[f] = final_totals.spectrum[f] - previous_spectrum[f];
      CompensatedSum local;
      for (const auto& cell : tree.leaves()) {
        local.add(std::abs(cell.fine[f] - cell.coarse[f]));
      }
      verification_error[f] = local.value();
      if (verification_error[f] > final_totals.budget[f]) {
        verification_passes = false;
      }
    }
    if (!verification_passes) {
      pending_uniform_failure = true;
      timing.verification_ns +=
          rff_profile::LongitudinalProfiler::duration_ns(verification_start);
      continue;
    }
    pending_uniform_failure = false;

    std::fill(shifted_error.begin(), shifted_error.end(), unavailable);
    if (options.transverse_verify_shifted_sampling) {
      const auto shifted = tree.shifted_rays();
      const auto shifted_values = validate(shifted, exploratory);
      tree.update(shifted, shifted_values.intensity);
      std::vector<std::vector<long double>> local(
          tree.leaves().size(), std::vector<long double>(reference_frequencies.size()));
      std::vector<CompensatedSum> errors(reference_frequencies.size());
      for (std::size_t ray = 0; ray < final_requests.size(); ++ray) {
        for (std::size_t f = 0; f < reference_frequencies.size(); ++f) {
          const long double difference = std::abs(
              weighted_intensity(shifted[2 * ray].area,
                                 shifted_values.intensity[2 * ray][f]) +
              weighted_intensity(shifted[2 * ray + 1].area,
                                 shifted_values.intensity[2 * ray + 1][f]) -
              weighted_intensity(final_requests[ray].area, final_rays.intensity[ray][f]));
          local[ray / 4][f] += difference;
          errors[f].add(difference);
        }
      }
      bool shifted_passes = true;
      for (std::size_t f = 0; f < reference_frequencies.size(); ++f) {
        shifted_error[f] = errors[f].value();
        if (shifted_error[f] > final_totals.budget[f]) shifted_passes = false;
      }
      if (!shifted_passes) {
        pending_shifted_failure = true;
        std::vector<std::pair<long double, std::size_t>> ranked;
        for (std::size_t i = 0; i < local.size(); ++i) {
          long double priority = 0.0L;
          for (std::size_t f = 0; f < reference_frequencies.size(); ++f) {
            if (shifted_error[f] <= final_totals.budget[f]) continue;
            const long double value = final_totals.budget[f] > 0.0L
                ? local[i][f] / final_totals.budget[f]
                : (local[i][f] > 0.0L
                    ? std::numeric_limits<long double>::infinity() : 0.0L);
            priority = std::max(priority, value);
          }
          if (priority > 0.0L) ranked.emplace_back(priority, i);
        }
        std::stable_sort(ranked.begin(), ranked.end(),
                         [](const auto& a, const auto& b) {
                           return a.first > b.first;
                         });
        selected.clear();
        for (std::size_t i = 0;
             i < std::min(options.transverse_refinement_batch_size, ranked.size()); ++i) {
          selected.push_back(ranked[i].second);
        }
        timing.verification_ns +=
            rff_profile::LongitudinalProfiler::duration_ns(verification_start);
        if (selected.empty()) throw ConvergenceFailure("shifted verification stalled");
        refine(selected);
        continue;
      }
      pending_shifted_failure = false;
    }
    if (final_profiler) {
      auto profiled_final = validate(final_requests, final_profiler);
      if (profiled_final.intensity != final_rays.intensity) {
        throw std::runtime_error(
            "final longitudinal profiling changed reference intensities");
      }
      final_rays = std::move(profiled_final);
    }
    timing.verification_ns +=
        rff_profile::LongitudinalProfiler::duration_ns(verification_start);
    break;
  }

  const auto final_start = std::chrono::steady_clock::now();
  std::vector<double> spectrum;
  spectrum.reserve(frequencies.size());
  for (std::size_t frequency_index = 0;
       frequency_index < frequencies.size(); ++frequency_index) {
    const double frequency = frequencies[frequency_index];
    const auto reference = std::find(reference_indices.begin(),
                                     reference_indices.end(), frequency_index);
    CompensatedSum sum;
    if (reference != reference_indices.end()) {
      const std::size_t index = reference - reference_indices.begin();
      for (std::size_t ray = 0; ray < final_requests.size(); ++ray) {
        sum.add(weighted_intensity(final_requests[ray].area,
                                   final_rays.intensity[ray][index]));
      }
    } else {
      const auto intensity = compute_adaptive_ray_intensities(
          final_rays.samples, frequency, options.length_scale_cm,
          options.relative_intensity_threshold);
      const auto host = Kokkos::create_mirror_view_and_copy(
          Kokkos::HostSpace(), intensity);
      for (std::size_t ray = 0; ray < final_requests.size(); ++ray) {
        sum.add(weighted_intensity(final_requests[ray].area, host(ray)));
      }
    }
    const double value = static_cast<double>(sum.value());
    if (!std::isfinite(value) || (sum.value() > 0.0L && value == 0.0)) {
      throw std::runtime_error("transverse spectrum outside double range");
    }
    spectrum.push_back(value);
  }
  timing.final_spectrum_ns =
      rff_profile::LongitudinalProfiler::duration_ns(final_start);
  timing.tree_ns = rff_profile::LongitudinalProfiler::duration_ns(overall_start);
  unsigned maximum_depth = 0;
  for (const auto& cell : tree.leaves()) {
    maximum_depth = std::max(maximum_depth, cell.key.level + 1);
  }
  const TransverseSpectrumMetadata metadata{
      tree.leaves().size(), final_requests.size(), tree.unique_rays(),
      maximum_depth, reference_frequencies, reference_indices};
  write_analytical_spectrum(options.output, frequencies, spectrum, image,
                            model, options, &metadata);
  for (std::size_t f = 0; f < reference_frequencies.size(); ++f) {
    write_transverse_stop_points(
        stop_surface_filename(options.output, f), image,
        reference_frequencies[f], final_requests, final_rays.stops, f);
  }
  write_transverse_vtk(transverse_filename(options.output, "_transverse.vtk"),
                       tree, image, reference_frequencies);
  const std::string diagnostics_path =
      transverse_filename(options.output, "_transverse_diagnostics.csv");
  std::ofstream diagnostics(diagnostics_path);
  if (!diagnostics) throw std::runtime_error("cannot open transverse diagnostics");
  diagnostics << std::setprecision(17)
              << "frequency_hz,integrated_spectrum,estimated_absolute_error,"
                 "estimated_relative_error,verification_signed_difference,"
                 "verification_absolute_difference,verification_local_error,"
                 "shifted_local_error,budget,converged\n";
  for (std::size_t f = 0; f < reference_frequencies.size(); ++f) {
    const long double relative = final_totals.spectrum[f] > 0.0L
        ? final_totals.error[f] / final_totals.spectrum[f] : 0.0L;
    diagnostics << reference_frequencies[f] << ',' << final_totals.spectrum[f]
                << ',' << final_totals.error[f] << ',' << relative
                << ',' << verification_signed[f] << ','
                << std::abs(verification_signed[f]) << ','
                << verification_error[f]
                << ',' << shifted_error[f] << ',' << final_totals.budget[f]
                << ",true\n";
  }
  if (!diagnostics) throw std::runtime_error("failed writing transverse diagnostics");
  const std::string profile_path =
      transverse_filename(options.output, "_transverse_profile.csv");
  std::ofstream profile(profile_path);
  if (!profile) throw std::runtime_error("cannot open transverse profile");
  profile << "metric,value\n"
          << "unique_ray_evaluations," << tree.unique_rays() << '\n'
          << "cache_hits," << tree.cache_hits() << '\n'
          << "longitudinal_ray_constructions," << timing.reconstructed_rays << '\n'
          << "longitudinal_reconstructions,"
          << timing.reconstructed_rays - tree.unique_rays() << '\n'
          << "longitudinal_reverifications," << timing.verification_rays << '\n'
          << "refinement_batches," << tree.refinement_batches() << '\n'
          << "mandatory_geometric_refinements," << timing.geometric_refinements << '\n'
          << "verification_rays," << timing.verification_rays << '\n'
          << "longitudinal_sampling_ns," << timing.longitudinal_ns << '\n'
          << "reference_transfer_ns," << timing.reference_transfer_ns << '\n'
          << "tree_construction_refinement_ns,"
          << timing.tree_construction_refinement_ns << '\n'
          << "transverse_total_inclusive_ns," << timing.tree_ns << '\n'
          << "verification_inclusive_ns," << timing.verification_ns << '\n'
          << "final_full_spectrum_ns," << timing.final_spectrum_ns << '\n'
          << "peak_exploratory_batch_longitudinal_payload_bytes,"
          << timing.peak_exploratory_batch_bytes << '\n';
  if (!profile) throw std::runtime_error("failed writing transverse profile");
  if (final_profiler) {
    final_profiler->write_report(options.longitudinal_profile_path);
    exploratory_profiler.write_report(
        transverse_filename(options.output, "_transverse_exploration_longitudinal.csv"));
  }
  } catch (const ConvergenceFailure& failure) {
    Totals totals;
    unsigned maximum_depth = 0;
    if (tree_ptr) {
      totals = tree_ptr->totals(options.transverse_relative_tolerance,
                                options.transverse_absolute_tolerance);
      for (const auto& cell : tree_ptr->leaves()) {
        maximum_depth = std::max(maximum_depth, cell.key.level + 1);
      }
    }
    const std::string path =
        transverse_filename(options.output, "_transverse_diagnostics.csv");
    create_output_parent_directories(path);
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot open transverse failure diagnostics: " + path);
    std::string reason = failure.what();
    if (pending_uniform_failure) reason += "; uniform verification failed";
    if (pending_shifted_failure) reason += "; alternative verification failed";
    out << std::setprecision(17)
        << "frequency_hz,integrated_spectrum,estimated_absolute_error,"
           "estimated_relative_error,verification_signed_difference,"
           "verification_absolute_difference,verification_local_error,"
           "shifted_local_error,budget,converged,maximum_depth,reason\n";
    for (std::size_t f = 0; f < reference_frequencies.size(); ++f) {
      const auto spectrum = tree_ptr ? totals.spectrum[f] : unavailable;
      const auto error = tree_ptr ? totals.error[f] : unavailable;
      const auto budget = tree_ptr ? totals.budget[f] : unavailable;
      const auto relative = spectrum > 0 ? error / spectrum : unavailable;
      out << reference_frequencies[f] << ',' << spectrum << ',' << error << ','
          << relative << ',' << verification_signed[f] << ','
          << std::abs(verification_signed[f]) << ',' << verification_error[f] << ','
          << shifted_error[f] << ',' << budget << ",false," << maximum_depth << ','
          << rff_profile::csv_escape(reason) << '\n';
    }
    if (!out) throw std::runtime_error("failed writing transverse failure diagnostics: " + path);
    throw;
  }
}
