import csv
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from radio_free_free.plot import read_radio_output


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
TRANSFER_BINARY = Path(
    os.environ.get("RFF_TRANSFER_BINARY", REPOSITORY_ROOT / "build" / "rff-transfer")
)


@unittest.skipUnless(TRANSFER_BINARY.is_file(), "build rff-transfer first")
class AnalyticalTransferTests(unittest.TestCase):
    def write_model(self, directory, coordinates="cartesian", opaque_objects="[]"):
        model_path = directory / "model.py"
        model_path.write_text(
            "\n".join(
                [
                    "import numpy as np",
                    f"coordinates = {coordinates!r}",
                    f"opaque_objects = {opaque_objects}",
                    "def density(x1, x2, x3):",
                    "    return np.ones_like(x1)",
                    "def temperature(x1, x2, x3):",
                    "    return 1.0",
                    "def electron_per_baryon(x1, x2, x3):",
                    "    return 1.0",
                    "def ion_charge2_per_baryon(x1, x2, x3):",
                    "    return 1.0",
                    "",
                ]
            )
        )
        return model_path

    def run_transfer(
        self,
        input_path,
        output_path,
        image_resolution,
        ray_samples,
        extra_options=(),
        image_bounds=(-1, 1, -1, 1),
        ray_bounds=(-1, 1),
    ):
        subprocess.run(
            [
                str(TRANSFER_BINARY),
                "--input",
                str(input_path),
                "--output",
                str(output_path),
                "--n0",
                "1e5",
                "--temperature0",
                "1e4",
                "--length0",
                "1",
                "--frequency-min-hz",
                "1e9",
                "--frequency-max-hz",
                "1e10",
                "--frequency-count",
                "3",
                "--view-theta-deg",
                "0",
                *extra_options,
                "--image-resolution",
                str(image_resolution),
                str(image_resolution),
                "--ray-samples",
                str(ray_samples),
                "--image-bounds",
                *(str(bound) for bound in image_bounds),
                "--ray-bounds",
                *(str(bound) for bound in ray_bounds),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        rows = [
            row
            for row in output_path.read_text().splitlines()
            if not row.startswith("#")
        ]
        values = np.asarray(
            [
                float(row["projected_intensity_area"])
                for row in csv.DictReader(rows)
            ]
        )
        return values, output_path.read_text()

    def test_parameter_file_configures_transfer_with_relative_paths(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            self.write_model(directory)
            config_path = directory / "parameters.ini"
            config_path.write_text(
                "\n".join(
                    [
                        "[model]",
                        "input = model.py",
                        "[output]",
                        "path = spectrum.csv",
                        "[physics]",
                        "n0 = 1e5",
                        "temperature0 = 1e4",
                        "length0 = 1",
                        "[spectrum]",
                        "frequency_min_hz = 1e9",
                        "frequency_max_hz = 1e10",
                        "frequency_count = 3",
                        "[rays]",
                        "ray_bounds = -1, 1",
                        "ray_samples = 8",
                        "[screen]",
                        "image_bounds = -1, 1, -1, 1",
                        "image_resolution = 2, 2",
                        "view_theta_deg = 0",
                        "view_phi_deg = 0",
                        "[integration]",
                        "relative_intensity_threshold = 1e-3",
                        "adaptive_longitudinal = true",
                        "integration_tolerance = 1e-3",
                        "longitudinal_profile = profiling.csv",
                        "longitudinal_profile_detail = true",
                        "",
                    ]
                )
            )
            result = subprocess.run(
                [str(TRANSFER_BINARY), "--config", str(config_path)],
                check=True,
                capture_output=True,
                text=True,
            )
            output_path = directory / "spectrum.csv"
            output = read_radio_output(output_path)
            metadata = output_path.read_text()
            profiling_path = directory / "profiling.csv"
            profiling = profiling_path.read_text()

        self.assertIn("Wrote 3", result.stdout)
        self.assertEqual(output.observer_sampling.image_resolution, (2, 2))
        self.assertEqual(output.observer_sampling.ray_samples, 8)
        self.assertIn(
            "# longitudinal_integration: adaptive_refinement",
            metadata,
        )
        self.assertIn("rays_submitted", profiling)

    def test_adaptive_profiling_report_is_written(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            model_path = self.write_model(directory)
            report_path = directory / "profiling.csv"
            detailed_values, metadata = self.run_transfer(
                model_path,
                directory / "profiled.csv",
                2,
                4,
                (
                    "--adaptive-longitudinal",
                    "--longitudinal-profile",
                    str(report_path),
                    "--longitudinal-profile-detail",
                ),
            )
            ordinary_report_path = directory / "ordinary.csv"
            ordinary_values, _ = self.run_transfer(
                model_path,
                directory / "ordinary-profiled.csv",
                2,
                4,
                (
                    "--adaptive-longitudinal",
                    "--longitudinal-profile",
                    str(ordinary_report_path),
                ),
            )
            disabled_values, _ = self.run_transfer(
                model_path,
                directory / "disabled-profiled.csv",
                2,
                4,
                ("--adaptive-longitudinal",),
            )
            report = report_path.read_text()
            ordinary_report = ordinary_report_path.read_text()
            report_rows = list(csv.reader(report.splitlines()))
            uncached_report_path = directory / "uncached.csv"
            uncached_values, _ = self.run_transfer(
                model_path,
                directory / "uncached-profiled.csv",
                2,
                4,
                (
                    "--adaptive-longitudinal",
                    "--disable-longitudinal-operator-cache",
                    "--longitudinal-profile",
                    str(uncached_report_path),
                    "--longitudinal-profile-detail",
                ),
            )
            uncached_report = uncached_report_path.read_text()

        np.testing.assert_array_equal(detailed_values, ordinary_values)
        np.testing.assert_array_equal(detailed_values, disabled_values)
        np.testing.assert_array_equal(detailed_values, uncached_values)
        self.assertIn("rays_submitted", report)
        self.assertIn("inclusive_stage,ray_geometry", report)
        self.assertIn("analytical_stage,initial_pilot", report)
        self.assertIn("metadata,detailed,all,1", report)
        self.assertNotIn("\nray,", ordinary_report)
        self.assertIn("counter,rays_submitted,all,4", report)
        self.assertIn("counter,visible_rays,all,4", report)
        self.assertIn("counter,occulted_rays,all,0", report)
        self.assertIn("counter,pilot_attempts,all,4", report)
        self.assertIn("counter,operator_cache_hits,all,0", uncached_report)
        counters = {(row[0], row[1]): int(row[3]) for row in report_rows[1:]
                    if row[0] == "counter" or row[0].startswith("operator_purpose_")}
        self.assertEqual(counters["counter", "operator_requests"],
                         counters["counter", "operator_constructions"] +
                         counters["counter", "operator_cache_hits"])
        for section, purpose in counters:
            if section == "operator_purpose_requests":
                self.assertEqual(
                    counters[section, purpose],
                    counters["operator_purpose_constructions", purpose] +
                    counters["operator_purpose_cache_hits", purpose],
                )
        self.assertEqual(
            counters["operator_purpose_constructions", "compression_context"], 0
        )
        self.assertGreater(counters["operator_purpose_cache_hits", "compression_context"], 0)
        self.assertTrue(all(len(row) == 4 for row in report_rows))
        self.assertIn("counter,individual_segment_view_allocations,all,4", report)
        self.assertIn("counter,individual_offset_view_allocations,all,4", report)
        self.assertIn("counter,global_segment_view_allocations,all,1", report)
        self.assertIn("counter,global_offset_view_allocations,all,1", report)
        self.assertIn("counter,deep_copy_calls,all,10", report)
        self.assertIn("counter,mirror_view_and_copy_calls,all,8", report)
        ray0_timing = next(
            int(line.rsplit(",", 1)[1])
            for line in report.splitlines()
            if line.startswith("ray,0,sampling_seconds_ns,")
        )
        self.assertGreater(ray0_timing, 0)
        merger_satisfied = int(
            next(
                line.rsplit(",", 1)[1]
                for line in report.splitlines()
                if line.startswith("counter,merger_candidates_satisfied,")
            )
        )
        mergers_applied = int(
            next(
                line.rsplit(",", 1)[1]
                for line in report.splitlines()
                if line.startswith("counter,mergers_applied,")
            )
        )
        overlap_skipped = int(
            next(
                line.rsplit(",", 1)[1]
                for line in report.splitlines()
                if line.startswith("counter,overlap_candidates_not_applied,")
            )
        )
        self.assertEqual(
            merger_satisfied, mergers_applied + overlap_skipped
        )

    def test_non_dyadic_varying_flow_cache_and_fallback(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            model_path = self.write_model(directory)
            model_path.write_text(
                model_path.read_text()
                .replace("return np.ones_like(x1)",
                         "return np.exp(-30*(x3-0.123)**2)+0.01")
                .replace("return 1.0\ndef electron",
                         "return 1.0 + 0.2*np.cos(3*x3)\ndef electron")
                .replace("return 1.0\ndef ion_",
                         "return 0.9 + 0.1*np.sin(x3)\ndef ion_")
                .replace("    return 1.0\n",
                         "    return 1.1 + 0.1*np.cos(x3)\n")
            )
            results = []
            for name, extra in (("cached", ()),
                                ("uncached", ("--disable-longitudinal-operator-cache",))):
                report_path = directory / f"{name}-profile.csv"
                output_path = directory / f"{name}.csv"
                values, _ = self.run_transfer(
                    model_path, output_path, 1, 5,
                    ("--adaptive-longitudinal", "--integration-tolerance", "0.1",
                     "--longitudinal-profile", str(report_path), *extra),
                    ray_bounds=(-0.73, 1.19),
                )
                with report_path.open(newline="") as stream:
                    rows = list(csv.reader(stream))
                counters = {row[1]: int(row[3]) for row in rows
                            if row[0] == "counter"}
                surfaces = [p.read_text() for p in
                            sorted(directory.glob(f"{name}_stop_surface_*.vtk"))]
                results.append((values, counters, surfaces))

        cached, uncached = results
        np.testing.assert_array_equal(cached[0], uncached[0])
        self.assertEqual(cached[2], uncached[2])
        for key in ("reference_verification_iterations", "locally_failing_segments",
                    "reference_segments_subdivided", "final_reference_segments",
                    "merger_candidates_satisfied", "mergers_applied",
                    "candidate_compressed_segments", "compression_fallbacks",
                    "final_retained_segments"):
            self.assertEqual(cached[1][key], uncached[1][key], key)
        self.assertGreater(cached[1]["locally_failing_segments"], 0)
        self.assertGreater(cached[1]["compression_fallbacks"], 0)
        self.assertGreater(cached[1]["operator_cache_length_misses"], 0)

    def test_uniform_analytical_transfer_converges_with_sampling(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            model_path = self.write_model(directory)
            coarse, _ = self.run_transfer(
                model_path, directory / "coarse.csv", 1, 1
            )
            fine, metadata = self.run_transfer(
                model_path, directory / "fine.csv", 8, 24
            )
            parsed = read_radio_output(directory / "fine.csv")
            coarse_surfaces = sorted(directory.glob("coarse_stop_surface_*.vtk"))
            fine_surfaces = sorted(directory.glob("fine_stop_surface_*.vtk"))

        np.testing.assert_allclose(fine, coarse, rtol=2e-12, atol=0)
        self.assertIn("# image_resolution: 8,8", metadata)
        self.assertIn("# ray_samples: 24", metadata)
        self.assertIn("# image_bounds_r0: -1,1,-1,1", metadata)
        self.assertIn("# ray_bounds_r0: -1,1", metadata)
        self.assertIn("# analytical_input:", metadata)
        self.assertIn("# line_of_sight:", metadata)
        self.assertIsNone(parsed.flow_grid)
        self.assertEqual(parsed.observer_sampling.image_resolution, (8, 8))
        self.assertEqual(parsed.observer_sampling.image_bounds, (-1, 1, -1, 1))
        self.assertEqual(parsed.observer_sampling.ray_samples, 24)
        self.assertEqual(parsed.observer_sampling.ray_bounds, (-1, 1))
        self.assertGreater(len(coarse_surfaces), 0)
        self.assertGreater(len(fine_surfaces), 0)
        np.testing.assert_allclose(parsed.projected_intensity_area, fine)

    def test_adaptive_uniform_flow_matches_fixed_transfer(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            model_path = self.write_model(directory)
            fixed, _ = self.run_transfer(
                model_path, directory / "fixed.csv", 4, 8
            )
            adaptive, metadata = self.run_transfer(
                model_path,
                directory / "adaptive.csv",
                4,
                8,
                ("--adaptive-longitudinal",),
            )
            surfaces = sorted(directory.glob("adaptive_stop_surface_*.vtk"))
            surface_contents = [surface.read_text() for surface in surfaces]

        np.testing.assert_allclose(adaptive, fixed, rtol=2e-12, atol=0)
        self.assertIn("# longitudinal_integration: adaptive_refinement", metadata)
        self.assertIn("# integration_tolerance: 0.001", metadata)
        self.assertIn(
            "# adaptive_reference_frequency_spacing_decades: 0.5", metadata
        )
        self.assertEqual(len(surfaces), 3)
        self.assertTrue(
            all("POINTS 0 double" in content for content in surface_contents)
        )

    def test_pilot_restart_is_profiled_per_ray(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            model_path = directory / "thin-layer.py"
            model_path.write_text(
                "\n".join(
                    [
                        "import numpy as np",
                        "coordinates = 'cartesian'",
                        "opaque_objects = []",
                        "def density(x, y, z):",
                        "    scaled = (z - 0.25) / 0.15",
                        "    return np.where(",
                        "        np.abs(scaled) < 1.0,"
                        "        (1.0 - scaled**2)**2,"
                        "        0.0",
                        "    )",
                        "def temperature(x, y, z):",
                        "    return 1.0",
                        "def electron_per_baryon(x, y, z):",
                        "    return 1.0",
                        "def ion_charge2_per_baryon(x, y, z):",
                        "    return 1.0",
                        "",
                    ]
                )
            )
            report_path = directory / "thin-profile.csv"
            self.run_transfer(
                model_path,
                directory / "thin.csv",
                1,
                1,
                (
                    "--adaptive-longitudinal",
                    "--longitudinal-profile",
                    str(report_path),
                    "--longitudinal-profile-detail",
                ),
                image_bounds=(-0.5, 0.5, -0.5, 0.5),
                ray_bounds=(0.0, 1.0),
            )
            report = report_path.read_text()

        self.assertIn("counter,pilot_restarts,all,", report)
        pilot_restarts = int(
            next(
                line.rsplit(",", 1)[1]
                for line in report.splitlines()
                if line.startswith("counter,pilot_restarts,")
            )
        )
        ray_restarts = int(
            next(
                line.rsplit(",", 1)[1]
                for line in report.splitlines()
                if line.startswith("ray,0,pilot_restarts,")
            )
        )
        self.assertGreater(pilot_restarts, 0)
        self.assertEqual(pilot_restarts, ray_restarts)

    def test_fixed_background_cutoff_writes_a_vtk_surface_per_reference(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            model_path = directory / "stratified.py"
            model_path.write_text(
                "\n".join(
                    [
                        "import numpy as np",
                        "coordinates = 'cartesian'",
                        "opaque_objects = []",
                        "def density(x, y, z):",
                        "    return 1.0",
                        "def temperature(x, y, z):",
                        "    return np.where(z > 0, 1.0, 100.0)",
                        "def electron_per_baryon(x, y, z):",
                        "    return 1.0",
                        "def ion_charge2_per_baryon(x, y, z):",
                        "    return 1.0",
                        "",
                    ]
                )
            )
            _, _ = self.run_transfer(
                model_path,
                directory / "cutoff.csv",
                2,
                8,
                (
                    "--n0",
                    "1e9",
                    "--relative_intensity_threshold",
                    "0.9",
                ),
                image_bounds=(-1, 1, -1, 1),
                ray_bounds=(-1, 1),
            )
            _, _ = self.run_transfer(
                model_path,
                directory / "adaptive-cutoff.csv",
                2,
                8,
                (
                    "--n0",
                    "1e9",
                    "--relative_intensity_threshold",
                    "0.9",
                    "--adaptive-longitudinal",
                ),
                image_bounds=(-1, 1, -1, 1),
                ray_bounds=(-1, 1),
            )
            surfaces = sorted(directory.glob("cutoff_stop_surface_*.vtk"))
            surface_contents = [surface.read_text() for surface in surfaces]
            adaptive_surfaces = sorted(
                directory.glob("adaptive-cutoff_stop_surface_*.vtk")
            )

        self.assertEqual(len(surfaces), 3)
        self.assertEqual(len(adaptive_surfaces), 3)
        for content in surface_contents:
            self.assertIn("DATASET POLYDATA", content)
            self.assertIn("POINTS 4 double", content)
            self.assertIn("POLYGONS 1 5", content)
            self.assertIn("SCALARS stop_s_R0 double 1", content)
            self.assertIn("SCALARS reference_frequency_hz double 1", content)
            stop_values = content.split(
                "SCALARS stop_s_R0 double 1\nLOOKUP_TABLE default\n", 1
            )[1].split("SCALARS ", 1)[0].strip().splitlines()
            self.assertEqual(set(stop_values), {"0.75"})

    def test_adaptive_refinement_recovers_a_thin_emitting_layer(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            model_path = directory / "thin-layer.py"
            model_path.write_text(
                "\n".join(
                    [
                        "import numpy as np",
                        "coordinates = 'cartesian'",
                        "opaque_objects = []",
                        "def density(x1, x2, x3):",
                        "    scaled = (x3 - 0.25) / 0.15",
                        "    return np.where(",
                        "        np.abs(scaled) < 1.0, (1.0 - scaled**2)**2, 0.0",
                        "    )",
                        "def temperature(x1, x2, x3):",
                        "    return 1.0",
                        "def electron_per_baryon(x1, x2, x3):",
                        "    return 1.0",
                        "def ion_charge2_per_baryon(x1, x2, x3):",
                        "    return 1.0",
                        "",
                    ]
                )
            )
            bounds = (-0.5, 0.5, -0.5, 0.5)
            ray_bounds = (0.0, 1.0)
            fixed, _ = self.run_transfer(
                model_path,
                directory / "fixed.csv",
                1,
                1,
                image_bounds=bounds,
                ray_bounds=ray_bounds,
            )
            adaptive, _ = self.run_transfer(
                model_path,
                directory / "adaptive.csv",
                1,
                1,
                ("--adaptive-longitudinal",),
                bounds,
                ray_bounds,
            )
            fine, _ = self.run_transfer(
                model_path,
                directory / "fine.csv",
                1,
                256,
                image_bounds=bounds,
                ray_bounds=ray_bounds,
            )

        self.assertTrue(np.all(fixed == 0.0))
        self.assertTrue(np.all(adaptive > 0.0))
        np.testing.assert_allclose(adaptive, fine, rtol=2e-2, atol=0)

    def test_adaptive_refinement_is_independent_for_multiple_rays(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            model_path = directory / "per-ray.py"
            model_path.write_text(
                "\n".join(
                    [
                        "import numpy as np",
                        "coordinates = 'cartesian'",
                        "opaque_objects = []",
                        "def density(x, y, z):",
                        "    scaled = (z - 0.25) / 0.15",
                        "    return np.where(",
                        "        np.abs(scaled) < 1.0,"
                        "        (1.0 - scaled**2)**2,"
                        "        0.0",
                        "    )",
                        "def temperature(x, y, z):",
                        "    return 1.0",
                        "def electron_per_baryon(x, y, z):",
                        "    return 1.0",
                        "def ion_charge2_per_baryon(x, y, z):",
                        "    return 1.0",
                        "",
                    ]
                )
            )
            fixed, _ = self.run_transfer(
                model_path,
                directory / "fixed.csv",
                4,
                256,
                image_bounds=(-0.5, 0.5, -0.5, 0.5),
                ray_bounds=(0.0, 1.0),
            )
            adaptive, _ = self.run_transfer(
                model_path,
                directory / "adaptive.csv",
                4,
                1,
                ("--adaptive-longitudinal",),
                image_bounds=(-0.5, 0.5, -0.5, 0.5),
                ray_bounds=(0.0, 1.0),
            )

        np.testing.assert_allclose(adaptive, fixed, rtol=3e-2, atol=0)

    def test_adaptive_refinement_starts_at_analytic_opaque_boundary(self):
        sphere = '[{"shape": "sphere", "center": (0, 0, 0), "radius": 0.5}]'
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            model_path = self.write_model(directory, opaque_objects=sphere)
            bounds = (-0.5, 0.5, -0.5, 0.5)
            ray_bounds = (-1.0, 1.0)
            fixed, _ = self.run_transfer(
                model_path,
                directory / "fixed.csv",
                1,
                8,
                image_bounds=bounds,
                ray_bounds=ray_bounds,
            )
            adaptive, _ = self.run_transfer(
                model_path,
                directory / "adaptive.csv",
                1,
                8,
                ("--adaptive-longitudinal",),
                bounds,
                ray_bounds,
            )

        np.testing.assert_allclose(adaptive, fixed, rtol=2e-12, atol=0)

    def test_spherical_wind_spectrum_converges_with_image_and_ray_sampling(self):
        model_path = REPOSITORY_ROOT / "runs" / "1" / "model.py"
        physical_options = (
            "--n0",
            "1e9",
            "--temperature0",
            "3e5",
            "--length0",
            "70",
            "--frequency-min-hz",
            "1e9",
            "--frequency-max-hz",
            "1e12",
            "--frequency-count",
            "8",
            "--view-theta-deg",
            "53",
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            coarse, _ = self.run_transfer(
                model_path,
                directory / "coarse.csv",
                96,
                128,
                physical_options,
                (-10, 10, -10, 10),
                (-10, 10),
            )
            ray_refined, _ = self.run_transfer(
                model_path,
                directory / "ray-refined.csv",
                96,
                256,
                physical_options,
                (-10, 10, -10, 10),
                (-10, 10),
            )
            image_refined, _ = self.run_transfer(
                model_path,
                directory / "image-refined.csv",
                192,
                128,
                physical_options,
                (-10, 10, -10, 10),
                (-10, 10),
            )

        np.testing.assert_allclose(ray_refined, coarse, rtol=3e-4, atol=0)
        np.testing.assert_allclose(image_refined, coarse, rtol=2e-2, atol=0)

    def test_spherical_cylindrical_and_cartesian_coordinates_agree(self):
        profiles = {
            "cartesian": "1 / (1 + x1**2 + x2**2 + x3**2)",
            "cylindrical": "1 / (1 + x1**2 + x3**2)",
            "spherical": "1 / (1 + x1**2)",
        }
        results = []
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            for coordinates, density_expression in profiles.items():
                model_path = directory / f"{coordinates}.py"
                model_path.write_text(
                    "\n".join(
                        [
                            "import numpy as np",
                            f"coordinates = {coordinates!r}",
                            "opaque_objects = []",
                            "def density(x1, x2, x3):",
                            f"    return {density_expression}",
                            "def temperature(x1, x2, x3):",
                            "    return 1.0",
                            "def electron_per_baryon(x1, x2, x3):",
                            "    return 1.0",
                            "def ion_charge2_per_baryon(x1, x2, x3):",
                            "    return 1.0",
                            "",
                        ]
                    )
                )
                values, _ = self.run_transfer(
                    model_path, directory / f"{coordinates}.csv", 4, 12
                )
                results.append(values)

        np.testing.assert_allclose(results[1], results[0], rtol=1e-12, atol=0)
        np.testing.assert_allclose(results[2], results[0], rtol=1e-12, atol=0)

    def test_analytic_sphere_and_cylinder_clip_the_visible_ray(self):
        sphere = (
            '[{"shape": "sphere", "center": (0, 0, 0), "radius": 0.5}]'
        )
        cylinder = (
            '[{"shape": "cylinder", "center": (0, 0, 0), "radius": 0.5, '
            '"height": 1.0, "axis": (0, 0, 1)}]'
        )
        boundary_sphere = (
            '[{"shape": "sphere", "center": (0, 0, 0), "radius": 1.0}]'
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            spectra = []
            for name, objects, theta in (
                ("clear", "[]", "0"),
                ("sphere", sphere, "0"),
                ("cylinder_caps", cylinder, "0"),
                ("cylinder_lateral", cylinder, "90"),
                ("boundary", boundary_sphere, "0"),
            ):
                model_path = self.write_model(
                    directory, opaque_objects=objects
                )
                values, _ = self.run_transfer(
                    model_path,
                    directory / f"{name}.csv",
                    1,
                    16,
                    ("--view-theta-deg", theta),
                )
                spectra.append(values)

        clear, sphere_values, cap_values, lateral_values, boundary_values = (
            spectra
        )
        self.assertTrue(np.all(sphere_values > 0))
        self.assertTrue(np.all(sphere_values < clear))
        self.assertTrue(np.all(cap_values > 0))
        self.assertTrue(np.all(cap_values < clear))
        self.assertTrue(np.all(lateral_values > 0))
        self.assertTrue(np.all(lateral_values < clear))
        np.testing.assert_array_equal(boundary_values, np.zeros_like(clear))

    def test_opaque_objects_must_fit_the_observer_integration_domain(self):
        object_outside_ray_bounds = (
            '[{"shape": "sphere", "center": (0, 0, 0.8), "radius": 0.5}]'
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            model_path = self.write_model(
                directory, opaque_objects=object_outside_ray_bounds
            )
            with self.assertRaises(subprocess.CalledProcessError) as error:
                self.run_transfer(
                    model_path, directory / "invalid.csv", 1, 4
                )

        self.assertIn("observer domain on s", error.exception.stderr)

if __name__ == "__main__":
    unittest.main()
