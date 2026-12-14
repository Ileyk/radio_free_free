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

    def test_transverse_uniform_fixed_and_adaptive_longitudinal(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            model = self.write_model(directory)
            for adaptive in (False, True):
                with self.subTest(adaptive_longitudinal=adaptive):
                    common = ("--frequency-count", "5",
                              "--reference-frequency-count", "2",
                              "--relative-intensity-threshold", "1e-12")
                    if adaptive:
                        common += ("--adaptive-longitudinal",)
                    regular, _ = self.run_transfer(
                        model, directory / "regular.csv", 2, 4, common)
                    output = directory / "adaptive.csv"
                    values, metadata = self.run_transfer(
                        model, output, 2, 4, (*common, "--adaptive-transverse"))
                    np.testing.assert_allclose(values, regular, rtol=2e-15, atol=0)
                    self.assertIn("# transverse_effective_rays: 64", metadata)
                    self.assertIn("# transverse_maximum_depth: 2", metadata)
                    self.assertIn("# transverse_reference_frequency_indices: 0,4",
                                  metadata)
                    self.assertIn("# transverse_independent_verification: passed",
                                  metadata)
                    with (directory / "adaptive_transverse_diagnostics.csv").open(
                            newline="") as stream:
                        rows = list(csv.DictReader(stream))
                    self.assertEqual(len(rows), 2)
                    self.assertTrue(all(row["converged"] == "true" for row in rows))
                    self.assertIn("DATASET UNSTRUCTURED_GRID",
                                  (directory / "adaptive_transverse.vtk").read_text())
                    self.assertIn("VERTICES", (directory /
                                  "adaptive_stop_surface_000.vtk").read_text())
                    try:
                        import meshio
                    except ImportError:
                        pass
                    else:
                        mesh = meshio.read(directory / "adaptive_transverse.vtk")
                        self.assertEqual(len(mesh.cells[0].data), 16)
                        self.assertAlmostEqual(
                            float(np.sum(mesh.cell_data["area_cm2"][0])) /
                            (4 * 6.957e10**2), 1.0, places=14)
            self.run_transfer(model, directory / "thick.csv", 1, 32,
                              ("--n0", "1e10", "--adaptive-transverse"))
            points = (directory / "thick_stop_surface_000.vtk").read_text().splitlines()
            point_header = next(line for line in points if line.startswith("POINTS "))
            self.assertGreater(int(point_header.split()[1]), 0)
            self.assertTrue(any(line.startswith("VERTICES ") for line in points))
            self.assertFalse(any(line.startswith("POLYGONS ") for line in points))

    def test_transverse_nonisothermal_flow_matches_converged_screen(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            model = self.write_model(directory)
            model.write_text(
                model.read_text()
                .replace("return np.ones_like(x1)",
                         "return (0.1+2*np.exp(-4*(x1-0.25)**2"
                         "-3*(x2+0.15)**2))*(0.8+0.2*np.sin(3*x3))")
                .replace("return 1.0\ndef electron",
                         "return 0.8+0.4*np.cos(x3)\ndef electron")
                .replace("return 1.0\ndef ion_",
                         "return 0.8+0.1*np.cos(x1)\ndef ion_"))
            common = ("--relative-intensity-threshold", "1e-12",
                      "--frequency-count", "7", "--reference-frequency-count", "3",
                      "--longitudinal-error-normalization", "pilot_image_mean")
            coarse, _ = self.run_transfer(model, directory / "dense.csv",
                                          64, 128, common)
            reference, _ = self.run_transfer(model, directory / "denser.csv",
                                             128, 256, common)
            self.assertLess(float(np.max(np.abs(coarse / reference - 1))), 0.002)
            outputs = []
            for cache in ((), ("--disable-longitudinal-operator-cache",)):
                values, _ = self.run_transfer(
                    model, directory / "adaptive.csv", 2, 8,
                    (*common, "--adaptive-longitudinal",
                     "--integration-tolerance", "0.001",
                     "--adaptive-transverse", "--transverse-relative-tolerance",
                     "0.04", "--no-transverse-shifted-verification", *cache))
                self.assertLess(float(np.max(np.abs(values / reference - 1))), 0.02)
                outputs.append(values)
            np.testing.assert_array_equal(*outputs)
            for transverse, longitudinal, references, safety in (
                (0.1, 0.01, 2, 1), (0.01, 0.001, 3, 1),
                (0.04, 0.001, 7, 1),
                (0.1, 0.001, 3, 1), (0.01, 0.01, 3, 1),
                (0.01, 0.003, 3, 1)
            ):
                with self.subTest(transverse=transverse, longitudinal=longitudinal,
                                  references=references, safety=safety):
                    values, _ = self.run_transfer(
                        model, directory / "sweep.csv", 2, 8,
                        (*common, "--reference-frequency-count", str(references),
                         "--adaptive-longitudinal", "--integration-tolerance",
                         str(longitudinal), "--adaptive-transverse",
                         "--transverse-relative-tolerance", str(transverse),
                         "--transverse-error-safety-factor", str(safety),
                         "--transverse-refinement-batch-size", "1",
                         "--no-transverse-shifted-verification"))
                    self.assertLess(float(np.max(np.abs(values / reference - 1))),
                                    0.02)
                    with (directory / "sweep_transverse_diagnostics.csv").open(
                            newline="") as stream:
                        rows = list(csv.DictReader(stream))
                    self.assertEqual(len(rows), references)
                    for row in rows:
                        self.assertLessEqual(
                            float(row["verification_local_error"]),
                            float(row["budget"]) * (1 + 1e-14))

    def test_transverse_zero_and_safeguard(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            model = self.write_model(directory)
            model.write_text(model.read_text().replace(
                "return np.ones_like(x1)", "return np.zeros_like(x1)"))
            values, _ = self.run_transfer(
                model, directory / "zero.csv", 1, 4,
                ("--adaptive-transverse", "--transverse-relative-tolerance", "0"))
            np.testing.assert_array_equal(values, np.zeros(3))
            with self.assertRaises(subprocess.CalledProcessError) as failure:
                self.run_transfer(
                    model, directory / "limited.csv", 2, 4,
                    ("--adaptive-transverse", "--transverse-maximum-rays", "10"))
            self.assertIn("maximum ray count", failure.exception.stderr)
            with (directory / "limited_transverse_diagnostics.csv").open(
                    newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertTrue(all(row["converged"] == "false" and
                                "maximum ray count" in row["reason"] for row in rows))
            self.assertTrue(all(np.isnan(float(row["integrated_spectrum"])) for row in rows))
            depth_options = ("--adaptive-transverse", "--transverse-maximum-depth",
                             "2", "--transverse-opaque-boundary-minimum-depth", "0")
            self.run_transfer(model, directory / "depth-ok.csv", 1, 4,
                              (*depth_options, "--no-transverse-shifted-verification"))
            with self.assertRaises(subprocess.CalledProcessError) as failure:
                self.run_transfer(model, directory / "depth-limit.csv", 1, 4,
                                  depth_options)
            self.assertIn("maximum depth prevents shifted verification",
                          failure.exception.stderr)
            with (directory / "depth-limit_transverse_diagnostics.csv").open(
                    newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertTrue(all(row["converged"] == "false" and
                                row["maximum_depth"] == "2" and
                                "shifted verification" in row["reason"] for row in rows))
            self.assertTrue(all(float(row["integrated_spectrum"]) == 0 for row in rows))
            with self.assertRaises(subprocess.CalledProcessError) as failure:
                self.run_transfer(model, directory / "probe-limit.csv", 1, 4,
                                  ("--adaptive-transverse",
                                   "--transverse-maximum-rays", "21"))
            self.assertIn("maximum ray count", failure.exception.stderr)
            with (directory / "probe-limit_transverse_diagnostics.csv").open(
                    newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertTrue(all(row["converged"] == "false" and
                                row["maximum_depth"] == "2" for row in rows))

    def test_transverse_weighted_longitudinal_revalidation(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            model = self.write_model(directory)
            model.write_text(
                model.read_text()
                .replace("return np.ones_like(x1)",
                         "return 0.05+3*np.exp(-30*(x1-0.65)**2"
                         "-30*(x2-0.35)**2)*(0.8+0.2*np.sin(3*x3))")
                .replace("return 1.0\ndef electron",
                         "return 0.8+0.4*np.cos(x3)\ndef electron"))
            diagnostics = []
            for mode in ("regular", "adaptive"):
                profile = directory / f"{mode}-profile.csv"
                options = ("--adaptive-longitudinal", "--integration-tolerance",
                           "0.01", "--longitudinal-error-normalization",
                           "pilot_image_mean", "--longitudinal-profile", str(profile))
                if mode == "adaptive":
                    options += ("--adaptive-transverse",
                                "--transverse-relative-tolerance", "0.08",
                                "--transverse-refinement-batch-size", "1",
                                "--no-transverse-shifted-verification")
                self.run_transfer(model, directory / f"{mode}.csv", 2, 4, options)
                with profile.open(newline="") as stream:
                    rows = list(csv.reader(stream))
                diagnostics.append({(r[1], r[2]): float(r[3]) for r in rows
                                    if r[0] == "spectral_diagnostic"})
                if mode == "adaptive":
                    with (directory / "adaptive_transverse_profile.csv").open(
                            newline="") as stream:
                        transverse = {row["metric"]: int(row["value"])
                                      for row in csv.DictReader(stream)}
                    with (directory / "adaptive_transverse_exploration_longitudinal.csv").open(
                            newline="") as stream:
                        exploration = list(csv.reader(stream))
                    counters = {r[1]: int(r[3]) for r in exploration
                                if r[0] == "counter"}
                    final_counters = {r[1]: int(r[3]) for r in rows
                                      if r[0] == "counter"}
                    self.assertGreaterEqual(
                        counters["rays_submitted"],
                        transverse["verification_rays"] -
                        final_counters["rays_submitted"])
            regular, adaptive = diagnostics
            frequencies = {f for name, f in adaptive if name == "probe"}
            self.assertEqual(len(frequencies), 3)
            for frequency in frequencies:
                self.assertGreater(
                    abs(regular["initial_mean", frequency] /
                        adaptive["initial_mean", frequency] - 1), 0.1)
                probe = adaptive["probe", frequency]
                self.assertLessEqual(adaptive["allocated_budget", frequency],
                                     0.01 * probe * (1 + 1e-14))
                error = (adaptive["reference_discrepancy", frequency] +
                         adaptive["compression_discrepancy", frequency])
                self.assertLessEqual(error, 0.01 * probe * (1 + 1e-14))

    def test_transverse_partial_refinement_ray_limit_diagnostics(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            model = self.write_model(directory)
            model.write_text(model.read_text().replace(
                "return np.ones_like(x1)", "return 1 + 0.5*x1*x1"))
            output = directory / "limited.csv"
            with self.assertRaises(subprocess.CalledProcessError) as failure:
                self.run_transfer(
                    model, output, 2, 4,
                    ("--adaptive-transverse", "--transverse-relative-tolerance",
                     "0.001", "--transverse-refinement-batch-size", "1",
                     "--transverse-maximum-rays", "20"))
            self.assertIn("maximum ray count", failure.exception.stderr)
            self.assertFalse(output.exists())
            with (directory / "limited_transverse_diagnostics.csv").open(
                    newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 3)
            for row in rows:
                self.assertEqual(row["converged"], "false")
                self.assertIn("maximum ray count", row["reason"])
                self.assertEqual(row["maximum_depth"], "1")
                for field in ("integrated_spectrum", "estimated_absolute_error",
                              "budget"):
                    self.assertTrue(np.isfinite(float(row[field])))
                    self.assertGreater(float(row[field]), 0)

    def test_transverse_tight_tolerances_against_converged_spectrum(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            model = self.write_model(directory)
            model.write_text(
                model.read_text()
                .replace("return np.ones_like(x1)",
                         "return 1+0.25*np.cos(np.pi*x1)+0.15*np.sin(np.pi*x2)")
                .replace("return 1.0\ndef electron",
                         "return 1+0.2*np.sin(np.pi*x1)*np.cos(np.pi*x2)\ndef electron")
                .replace("return 1.0\ndef ion_",
                         "return 0.9+0.1*np.cos(np.pi*x2)\ndef ion_"))
            common = ("--n0", "1e7", "--relative-intensity-threshold", "1e-12")
            coarse, _ = self.run_transfer(model, directory / "coarse.csv", 32, 8,
                                          common)
            reference, _ = self.run_transfer(model, directory / "reference.csv",
                                             128, 16, common)
            self.assertLess(float(np.max(np.abs(coarse / reference - 1))), 1e-7)
            for tolerance, reference_count, shifted in ((1e-3, 2, True),
                                                        (1e-4, 3, False)):
                with self.subTest(tolerance=tolerance, shifted=shifted):
                    options = (*common, "--reference-frequency-count",
                               str(reference_count), "--adaptive-longitudinal",
                               "--integration-tolerance", "1e-5",
                               "--longitudinal-error-normalization", "pilot_image_mean",
                               "--adaptive-transverse", "--transverse-relative-tolerance",
                               str(tolerance))
                    if not shifted:
                        options += ("--no-transverse-shifted-verification",)
                    output = directory / "tight.csv"
                    values, _ = self.run_transfer(model, output, 2, 4, options)
                    self.assertLess(float(np.max(np.abs(values / reference - 1))),
                                    0.05 * tolerance)
                    with (directory / "tight_transverse_profile.csv").open(
                            newline="") as stream:
                        profile = {row["metric"]: int(row["value"])
                                   for row in csv.DictReader(stream)}
                    self.assertGreater(profile["unique_ray_evaluations"], 0)
                    self.assertGreater(profile["longitudinal_reconstructions"], 0)

    def test_transverse_opaque_boundaries_and_compact_clump(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            objects = (
                "[{'shape':'sphere','center':(0.35,-0.2,0),'radius':0.16},"
                "{'shape':'cylinder','center':(-0.4,0.2,0),'radius':0.1,"
                "'height':0.7,'axis':(0.7,0.0,0.7)}]")
            model = self.write_model(directory, opaque_objects=objects)
            common = ("--relative-intensity-threshold", "1e-12")
            coarse, _ = self.run_transfer(model, directory / "coarse.csv", 128, 32,
                                          common)
            reference, _ = self.run_transfer(model, directory / "reference.csv",
                                             256, 32, common)
            self.assertLess(float(np.max(np.abs(coarse / reference - 1))), 0.001)
            adaptive, _ = self.run_transfer(
                model, directory / "opaque.csv", 2, 16,
                (*common, "--adaptive-transverse",
                 "--transverse-relative-tolerance", "0.02",
                 "--no-transverse-shifted-verification"))
            self.assertLess(float(np.max(np.abs(adaptive / reference - 1))), 0.02)
            with (directory / "opaque_transverse_profile.csv").open(newline="") as stream:
                profile = {row["metric"]: int(row["value"])
                           for row in csv.DictReader(stream)}
            self.assertGreater(profile["mandatory_geometric_refinements"], 0)

            clump = directory / "clump.py"
            clump.write_text(
                self.write_model(directory).read_text().replace(
                    "return np.ones_like(x1)",
                    "return np.where((x1-0.3125)**2+(x2+0.4375)**2"
                    " < 0.04**2, 1.0, 0.0)"))
            common += ("--adaptive-transverse", "--transverse-relative-tolerance",
                       "0.1", "--no-transverse-shifted-verification")
            missed, _ = self.run_transfer(clump, directory / "missed.csv", 2, 4,
                                          common)
            recovered, _ = self.run_transfer(
                clump, directory / "recovered.csv", 2, 4,
                (*common, "--transverse-minimum-depth", "3"))
            np.testing.assert_array_equal(missed, np.zeros(3))
            self.assertTrue(np.all(recovered > 0))

    def test_transverse_shifted_probe_finds_missed_clump(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            model = self.write_model(directory)
            model.write_text(model.read_text().replace(
                "return np.ones_like(x1)",
                "return np.where((x1-(0.25-0.25/np.sqrt(3)))**2+"
                "(x2-(0.25-0.25/np.sqrt(3)))**2 < 0.06**2, 1.0, 0.0)"))
            options = ("--adaptive-transverse", "--transverse-relative-tolerance",
                       "0.2", "--relative-intensity-threshold", "1e-12")
            missed, _ = self.run_transfer(
                model, directory / "missed.csv", 1, 4,
                (*options, "--no-transverse-shifted-verification"))
            detected, _ = self.run_transfer(
                model, directory / "detected.csv", 1, 4, options)
            repeated, _ = self.run_transfer(
                model, directory / "repeated.csv", 1, 4, options)
            np.testing.assert_array_equal(missed, np.zeros(3))
            self.assertTrue(np.all(detected > 0))
            np.testing.assert_array_equal(detected, repeated)
            with self.assertRaises(subprocess.CalledProcessError):
                self.run_transfer(model, directory / "failed.csv", 1, 4,
                                  (*options, "--transverse-maximum-depth", "3",
                                   "--transverse-opaque-boundary-minimum-depth", "0"))
            with (directory / "failed_transverse_diagnostics.csv").open(
                    newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertTrue(all(row["converged"] == "false" and
                                "alternative verification failed" in row["reason"] and
                                float(row["shifted_local_error"]) > 0 for row in rows))

    def test_transverse_spherical_wind_and_inclined_disk(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            common = ("--relative-intensity-threshold", "1e-12")
            wind = REPOSITORY_ROOT / "runs" / "1" / "model.py"
            wind_bounds = (-3, 3, -3, 3)
            wind_coarse, _ = self.run_transfer(
                wind, directory / "wind-coarse.csv", 64, 64, common,
                image_bounds=wind_bounds, ray_bounds=(-3, 3))
            wind_reference, _ = self.run_transfer(
                wind, directory / "wind-reference.csv", 128, 128, common,
                image_bounds=wind_bounds, ray_bounds=(-3, 3))
            self.assertLess(float(np.max(np.abs(wind_coarse / wind_reference - 1))),
                            0.001)
            wind_adaptive, _ = self.run_transfer(
                wind, directory / "wind-adaptive.csv", 4, 16,
                (*common, "--adaptive-longitudinal", "--integration-tolerance",
                 "0.001", "--longitudinal-error-normalization", "pilot_image_mean",
                 "--adaptive-transverse", "--transverse-relative-tolerance",
                 "0.03", "--no-transverse-shifted-verification"),
                image_bounds=wind_bounds, ray_bounds=(-3, 3))
            self.assertLess(float(np.max(np.abs(wind_adaptive / wind_reference - 1))),
                            0.01)

            model = self.write_model(directory)
            model.write_text(
                model.read_text()
                .replace("return np.ones_like(x1)",
                         "return 0.02+np.exp(-2*(x1*x1+x2*x2))*"
                         "np.exp(-((0.6*x1+0.8*x3)/0.12)**2)")
                .replace("return 1.0\ndef electron",
                         "return 0.8+0.3*np.cos(x3)\ndef electron")
                .replace("return 1.0\ndef ion_",
                         "return 0.8+0.1*np.cos(x1)\ndef ion_"))
            disk_coarse, _ = self.run_transfer(
                model, directory / "disk-coarse.csv", 48, 256, common)
            disk_reference, _ = self.run_transfer(
                model, directory / "disk-reference.csv", 96, 512, common)
            self.assertLess(float(np.max(np.abs(disk_coarse / disk_reference - 1))),
                            0.001)
            disk_adaptive, _ = self.run_transfer(
                model, directory / "disk-adaptive.csv", 2, 16,
                (*common, "--adaptive-longitudinal", "--integration-tolerance",
                 "0.001", "--longitudinal-error-normalization", "pilot_image_mean",
                 "--adaptive-transverse", "--transverse-relative-tolerance", "0.05",
                 "--transverse-minimum-depth", "2",
                 "--no-transverse-shifted-verification"))
            self.assertLess(float(np.max(np.abs(disk_adaptive / disk_reference - 1))),
                            0.01)

    def test_transverse_hot_core_and_cool_envelope(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            model = self.write_model(directory)
            model.write_text(
                model.read_text()
                .replace("return np.ones_like(x1)",
                         "return (0.12+2*np.exp(-30*((x1-0.25)**2"
                         "+(x2+0.125)**2)))*(0.8+0.2*np.sin(3*x3))")
                .replace("return 1.0\ndef electron",
                         "return (0.5+2*np.exp(-30*((x1-0.25)**2"
                         "+(x2+0.125)**2)))*(1+0.15*np.cos(x3))\ndef electron")
                .replace("return 1.0\ndef ion_",
                         "return 0.8+0.1*np.cos(x1)\ndef ion_"))
            common = ("--relative-intensity-threshold", "1e-12")
            coarse, _ = self.run_transfer(model, directory / "coarse.csv",
                                          64, 128, common)
            reference, _ = self.run_transfer(model, directory / "reference.csv",
                                             128, 256, common)
            self.assertLess(float(np.max(np.abs(coarse / reference - 1))), 1e-5)
            adaptive, _ = self.run_transfer(
                model, directory / "adaptive.csv", 2, 8,
                (*common, "--adaptive-longitudinal", "--integration-tolerance",
                 "0.001", "--longitudinal-error-normalization", "pilot_image_mean",
                 "--adaptive-transverse", "--transverse-relative-tolerance",
                 "0.04", "--transverse-minimum-depth", "2",
                 "--no-transverse-shifted-verification"))
            self.assertLess(float(np.max(np.abs(adaptive / reference - 1))), 0.01)

    def test_transverse_parameter_file(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            self.write_model(directory)
            config = directory / "parameters.ini"
            config.write_text(
                "[model]\ninput = model.py\n"
                "[output]\npath = out.csv\n"
                "[physics]\nn0 = 1e5\ntemperature0 = 1e4\nlength0 = 1\n"
                "[spectrum]\nfrequency_min_hz = 1e9\nfrequency_max_hz = 1e10\n"
                "frequency_count = 3\nreference_frequency_count = 2\n"
                "[screen]\nimage_bounds = -1, 1, -1, 1\nimage_resolution = 1, 1\n"
                "[rays]\nray_bounds = -1, 1\nray_samples = 4\n"
                "[transverse]\nadaptive_transverse = true\n"
                "relative_tolerance = 0.01\nabsolute_tolerance = 0\n"
                "minimum_depth = 0\nmaximum_depth = 5\n"
                "refinement_batch_size = 8\nmaximum_ray_count = 10000\n"
                "error_safety_factor = 1\nverify_convergence = true\n"
                "verify_shifted_sampling = false\nopaque_boundary_minimum_depth = 2\n")
            subprocess.run([str(TRANSFER_BINARY), "--config", str(config)],
                           check=True, capture_output=True, text=True)
            self.assertIn("# transverse_convergence: passed_at_reference_frequencies",
                          (directory / "out.csv").read_text())
            config.write_text(config.read_text().replace(
                "verify_convergence = true", "verify_convergence = false"))
            result = subprocess.run([str(TRANSFER_BINARY), "--config", str(config)],
                                    capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("requires independent verification", result.stderr)

    def test_transverse_invalid_options(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            model = self.write_model(directory)
            invalid = (
                ("--transverse-relative-tolerance", "-1"),
                ("--transverse-error-safety-factor", "0.5"),
                ("--transverse-absolute-tolerance", "-1"),
                ("--transverse-refinement-batch-size", "0"),
                ("--transverse-maximum-depth", "1"),
                ("--transverse-verify-convergence", "false"),
                ("--transverse-verify-shifted-sampling", "sometimes"),
            )
            for arguments in invalid:
                with self.subTest(arguments=arguments):
                    with self.assertRaises(subprocess.CalledProcessError):
                        self.run_transfer(model, directory / "out.csv", 1, 4,
                                          ("--adaptive-transverse", *arguments))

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
                "--longitudinal-error-normalization",
                "legacy_slab",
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
                        "reference_frequency_count = 2",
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
                        "longitudinal_error_normalization = pilot_image_mean",
                        "longitudinal_absolute_budget_fraction = 0.5",
                        "longitudinal_compression_budget_fraction = 0",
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
        self.assertIn("# stop_surface_reference_frequency_count: 2", metadata)
        self.assertEqual(output.observer_sampling.image_resolution, (2, 2))
        self.assertEqual(output.observer_sampling.ray_samples, 8)
        self.assertIn(
            "# longitudinal_integration: adaptive_refinement",
            metadata,
        )
        self.assertIn("rays_submitted", profiling)
        self.assertIn("# longitudinal_absolute_budget_fraction: 0.5", metadata)
        self.assertIn("# longitudinal_compression_budget_fraction: 0", metadata)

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

    def test_global_budget_corrects_overestimated_pilot(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            model = self.write_model(directory)
            model.write_text(model.read_text().replace(
                "return np.ones_like(x1)", "return 1.1*(1+0.9*np.sin(10*x3))"))
            outputs = []
            for name, cache_option in (
                ("cached", ()),
                ("uncached", ("--disable-longitudinal-operator-cache",)),
            ):
                report = directory / f"{name}-profile.csv"
                values, metadata = self.run_transfer(
                    model, directory / f"{name}.csv", 2, 2,
                    ("--adaptive-longitudinal",
                     "--longitudinal-error-normalization", "pilot_image_mean",
                     "--longitudinal-absolute-budget-fraction", "1",
                     "--integration-tolerance", "0.01",
                     "--longitudinal-profile", str(report), *cache_option),
                    ray_bounds=(-0.73, 1.19),
                )
                with report.open(newline="") as stream:
                    rows = list(csv.reader(stream))
                counters = {r[1]: int(r[3]) for r in rows if r[0] == "counter"}
                diagnostics = {(r[1], r[2]): float(r[3]) for r in rows
                               if r[0] == "spectral_diagnostic"}
                purposes = {(r[0], r[1]): int(r[3]) for r in rows
                            if r[0].startswith("operator_purpose_")}
                posterior_ns = int(next(
                    r[3] for r in rows
                    if r[:3] == ["inclusive_stage", "posterior_reprocessing", "all"]))
                self.assertGreater(posterior_ns, 0)
                self.assertEqual(counters["operator_requests"],
                                 counters["operator_constructions"] +
                                 counters["operator_cache_hits"])
                for section, purpose in purposes:
                    if section == "operator_purpose_requests":
                        self.assertEqual(
                            purposes[section, purpose],
                            purposes["operator_purpose_constructions", purpose] +
                            purposes["operator_purpose_cache_hits", purpose])
                outputs.append((values, counters, diagnostics))
                self.assertIn("# longitudinal_error_normalization: pilot_image_mean",
                              metadata)

        np.testing.assert_array_equal(outputs[0][0], outputs[1][0])
        for _, counters, diagnostics in outputs:
            self.assertGreater(counters["global_normalization_passes"], 1)
            self.assertGreater(counters["posterior_rays_reverified"], 0)
            self.assertEqual(counters["rays_submitted"], 4)
            self.assertEqual(counters["visible_rays"], 4)
            frequencies = {f for name, f in diagnostics if name == "probe"}
            self.assertEqual(len(frequencies), 3)
            for frequency in frequencies:
                probe = diagnostics["probe", frequency]
                self.assertGreater(diagnostics["pilot", frequency], probe)
                self.assertLessEqual(
                    diagnostics["allocated_budget", frequency],
                    0.01 * probe * (1 + 1e-14),
                )
                error = (diagnostics["reference_discrepancy", frequency] +
                         diagnostics["compression_discrepancy", frequency])
                self.assertLessEqual(error, 0.01 * probe * (1 + 1e-14))
                self.assertLessEqual(
                    diagnostics["reference_discrepancy", frequency],
                    diagnostics["reference_budget", frequency] * (1 + 1e-14))
                self.assertLessEqual(
                    diagnostics["compression_discrepancy", frequency],
                    diagnostics["compression_budget", frequency] * (1 + 1e-14))

    def test_mixed_budget_against_dense_multilayer_spectrum(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            model = self.write_model(directory)
            model.write_text(
                model.read_text()
                .replace("return np.ones_like(x1)",
                         "return (0.25+2*np.exp(-4*(x1-0.5)**2-4*(x2-0.5)**2))"
                         "*(0.6+0.4*np.sin(2.5*x3))")
                .replace("return 1.0\ndef electron",
                         "return 0.3+1.5/(1+np.exp(8*(x3-0.1)))\ndef electron")
                .replace("return 1.0\ndef ion_",
                         "return 0.7+0.2*np.cos(x3)\ndef ion_")
                .replace("    return 1.0\n",
                         "    return 0.8+0.3*np.sin(x3)\n")
            )
            common = ("--frequency-count", "9", "--relative-intensity-threshold",
                      "1e-12")
            reference, _ = self.run_transfer(
                model, directory / "reference.csv", 2, 8192, common,
                ray_bounds=(-0.73, 1.19))
            finer_reference, _ = self.run_transfer(
                model, directory / "finer-reference.csv", 2, 16384, common,
                ray_bounds=(-0.73, 1.19))
            self.assertLess(float(np.max(np.abs(reference / finer_reference - 1))),
                            1e-7)
            reference = finer_reference
            for tolerance in (1e-3, 1e-4, 1e-5):
                for fraction in (0, 0.01, 0.1, 0.5, 1):
                    with self.subTest(tolerance=tolerance, fraction=fraction):
                        values, _ = self.run_transfer(
                            model, directory / "adaptive.csv", 2, 8,
                            (*common, "--adaptive-longitudinal",
                             "--longitudinal-error-normalization", "pilot_image_mean",
                             "--integration-tolerance", str(tolerance),
                             "--longitudinal-absolute-budget-fraction", str(fraction)),
                            ray_bounds=(-0.73, 1.19))
                        self.assertLess(
                            float(np.max(np.abs(values / reference - 1))),
                            tolerance)

    def test_reference_local_budget_uses_conservative_probe_intensity(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            model = self.write_model(directory)
            model.write_text(
                model.read_text()
                .replace("return np.ones_like(x1)",
                         "return 1+0.49508917984277984*"
                         "np.sin(11.02973028644525*x3-1.6201478206069957)")
                .replace("return 1.0\ndef electron",
                         "return 1+0.8*np.cos(5.183973234629267*x3"
                         "-1.6201478206069957)\ndef electron"))
            outputs = []
            for name, cache_option in (
                ("cached", ()),
                ("uncached", ("--disable-longitudinal-operator-cache",)),
            ):
                report = directory / f"{name}-profile.csv"
                values, _ = self.run_transfer(
                    model, directory / f"{name}.csv", 1, 2,
                    ("--n0", "1e8", "--adaptive-longitudinal",
                     "--longitudinal-error-normalization", "pilot_image_mean",
                     "--longitudinal-absolute-budget-fraction", "0",
                     "--integration-tolerance", "0.07",
                     "--longitudinal-profile", str(report), *cache_option),
                    ray_bounds=(-0.73, 1.19))
                with report.open(newline="") as stream:
                    counters = {r[1]: int(r[3]) for r in csv.reader(stream)
                                if r[0] == "counter"}
                self.assertGreater(counters["tightened_reference_segments"], 0)
                self.assertEqual(counters["global_normalization_passes"], 1)
                outputs.append(values)
            np.testing.assert_array_equal(*outputs)

    def test_bright_core_faint_envelope_spectral_budget(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            template = self.write_model(directory).read_text()

            def model_for(amplitude):
                path = directory / f"envelope-{amplitude}.py"
                path.write_text(
                    template.replace(
                        "return np.ones_like(x1)",
                        "return np.where(x1*x1+x2*x2<0.04,1.0,"
                        f"{amplitude})*(1+0.7*np.sin(8*x3))")
                    .replace("return 1.0\ndef electron",
                             "return 1.1+0.55*np.sin(5*x3+0.3)\ndef electron"))
                return path

            common = ("--n0", "1e5", "--frequency-count", "9",
                      "--relative-intensity-threshold", "1e-12")
            bounds = (-0.73, 1.19)
            core, _ = self.run_transfer(model_for(0), directory / "core.csv",
                                        8, 16384, common, ray_bounds=bounds)
            for amplitude in (0.2, 0.005):
                model = model_for(amplitude)
                reference, _ = self.run_transfer(
                    model, directory / "reference.csv", 8, 8192, common,
                    ray_bounds=bounds)
                finer, _ = self.run_transfer(
                    model, directory / "finer.csv", 8, 16384, common,
                    ray_bounds=bounds)
                self.assertLess(float(np.max(np.abs(reference / finer - 1))), 1e-7)
                envelope_fraction = (finer - core) / finer
                envelope_to_core_ray = ((finer - core) / 60) / (core / 4)
                self.assertLess(float(np.max(envelope_to_core_ray)), 0.05)
                if amplitude == 0.2:
                    self.assertGreater(float(np.min(envelope_fraction)), 0.3)
                else:
                    self.assertLess(float(np.max(envelope_fraction)), 0.001)
                envelope_segments = {}
                for mode, fraction in (("legacy_slab", None),
                                       ("pilot_image_mean", 0),
                                       ("pilot_image_mean", 0.1),
                                       ("pilot_image_mean", 0.5),
                                       ("pilot_image_mean", 1)):
                    with self.subTest(amplitude=amplitude, mode=mode,
                                      fraction=fraction):
                        report = directory / "profile.csv"
                        options = (*common, "--adaptive-longitudinal",
                                   "--longitudinal-error-normalization", mode,
                                   "--integration-tolerance", "0.001",
                                   "--longitudinal-profile", str(report),
                                   "--longitudinal-profile-detail")
                        if fraction is not None:
                            options += ("--longitudinal-absolute-budget-fraction",
                                        str(fraction))
                        values, _ = self.run_transfer(
                            model, directory / "adaptive.csv", 8, 8, options,
                            ray_bounds=bounds)
                        self.assertLess(float(np.max(np.abs(values / finer - 1))),
                                        0.001)
                        with report.open(newline="") as stream:
                            rows = list(csv.reader(stream))
                        rays = {int(r[1]): int(r[3]) for r in rows
                                if r[0] == "ray" and r[2] == "segments"}
                        if fraction is not None:
                            envelope_segments[fraction] = rays[0]
                if amplitude == 0.005:
                    self.assertLess(envelope_segments[1],
                                    envelope_segments[0] / 5)

    def test_posterior_correction_only_reprocesses_affected_rays(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            model = self.write_model(directory)
            model.write_text(model.read_text().replace(
                "return np.ones_like(x1)",
                "return (1+0.9*np.sin(10*x3))"
                "*(0.01+np.exp(-10*(x1-0.5)**2))"))
            report = directory / "profile.csv"
            self.run_transfer(
                model, directory / "out.csv", 3, 2,
                ("--adaptive-longitudinal", "--longitudinal-error-normalization",
                 "pilot_image_mean", "--longitudinal-absolute-budget-fraction", "1",
                 "--integration-tolerance", "0.01", "--longitudinal-profile",
                 str(report)), ray_bounds=(-0.73, 1.19))
            with report.open(newline="") as stream:
                counters = {r[1]: int(r[3]) for r in csv.reader(stream)
                            if r[0] == "counter"}
        self.assertEqual(counters["rays_submitted"], 9)
        self.assertEqual(counters["global_normalization_passes"], 2)
        self.assertGreater(counters["posterior_rays_reverified"], 0)
        self.assertLess(counters["posterior_rays_reverified"], 9)

    def test_mixed_budget_homogeneous_slab_analytic_solution(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            model = self.write_model(directory)
            values, _ = self.run_transfer(
                model, directory / "slab.csv", 2, 4,
                ("--adaptive-longitudinal", "--longitudinal-error-normalization",
                 "pilot_image_mean", "--relative-intensity-threshold", "1e-12"))
        frequencies = np.geomspace(1e9, 1e10, 3)
        temperature = 1e4
        x = 6.62607015e-27 * frequencies / (1.380649e-16 * temperature)
        gaunt = np.logaddexp(
            5.960 - np.sqrt(3) / np.pi * np.log(frequencies / 1e9), 1.0)
        alpha = (3.692e8 / frequencies**3 * np.sqrt(1 / temperature) *
                 1e10 * -np.expm1(-x) * gaunt)
        planck = (2 * 6.62607015e-27 * frequencies**3 /
                  (2.99792458e10**2 * np.expm1(x)))
        expected = (planck * -np.expm1(-alpha * 2 * 6.957e10) *
                    4 * (6.957e10**2))
        np.testing.assert_allclose(values, expected, rtol=1e-11, atol=0)

    def test_mixed_budget_cold_absorbing_foreground(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            model = self.write_model(directory)
            model.write_text(model.read_text()
                             .replace("return np.ones_like(x1)",
                                      "return np.where(x3 > 0, 3.0, 1.0)")
                             .replace("return 1.0\ndef electron",
                                      "return np.where(x3 > 0, 0.4, 2.0)\ndef electron"))
            common = ("--n0", "1e9", "--relative-intensity-threshold", "1e-12",
                      "--frequency-count", "9")
            reference, _ = self.run_transfer(model, directory / "reference.csv",
                                             1, 8192, common)
            adaptive, _ = self.run_transfer(
                model, directory / "adaptive.csv", 1, 8,
                (*common, "--adaptive-longitudinal",
                 "--longitudinal-error-normalization", "pilot_image_mean",
                 "--integration-tolerance", "1e-4"))
        np.testing.assert_allclose(adaptive, reference, rtol=1e-4, atol=0)

    def test_zero_pilot_and_zero_compression_budget(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            model = self.write_model(directory)
            model.write_text(model.read_text().replace(
                "return np.ones_like(x1)",
                "return np.where(np.abs((x3-0.25)/0.15)<1, "
                "(1-((x3-0.25)/0.15)**2)**2, 0)"))
            report = directory / "profile.csv"
            values, _ = self.run_transfer(
                model, directory / "out.csv", 1, 1,
                ("--adaptive-longitudinal", "--longitudinal-error-normalization",
                 "pilot_image_mean", "--longitudinal-absolute-budget-fraction", "1",
                 "--longitudinal-compression-budget-fraction", "0",
                 "--longitudinal-profile", str(report)),
                ray_bounds=(0, 1))
            with report.open(newline="") as stream:
                rows = list(csv.reader(stream))
            counters = {r[1]: int(r[3]) for r in rows if r[0] == "counter"}
            diagnostics = {(r[1], r[2]): float(r[3]) for r in rows
                           if r[0] == "spectral_diagnostic"}
            self.assertTrue(np.all(values > 0))
            self.assertGreater(counters["pilot_restarts"], 0)
            self.assertEqual(counters["mergers_applied"], 0)
            self.assertEqual(counters["final_retained_segments"],
                             counters["reference_segments_before_compression"])
            for name, frequency in diagnostics:
                if name == "initial_mean":
                    self.assertEqual(diagnostics[name, frequency], 0)
                    self.assertGreater(diagnostics["probe", frequency], 0)
                    self.assertEqual(
                        diagnostics["compression_discrepancy", frequency], 0)
            model.write_text(model.read_text().replace("x3-0.25", "x3-0.125")
                             .replace("/0.15", "/0.04"))
            deeper, _ = self.run_transfer(
                model, directory / "deeper.csv", 1, 1,
                ("--adaptive-longitudinal", "--longitudinal-error-normalization",
                 "pilot_image_mean", "--longitudinal-absolute-budget-fraction", "1",
                 "--longitudinal-profile", str(report)),
                ray_bounds=(0, 1))
            deeper_uncached, _ = self.run_transfer(
                model, directory / "deeper-uncached.csv", 1, 1,
                ("--adaptive-longitudinal", "--longitudinal-error-normalization",
                 "pilot_image_mean", "--longitudinal-absolute-budget-fraction", "1",
                 "--disable-longitudinal-operator-cache"),
                ray_bounds=(0, 1))
            np.testing.assert_array_equal(deeper, deeper_uncached)
            self.assertTrue(np.all(deeper > 0))
            with report.open(newline="") as stream:
                rows = list(csv.reader(stream))
            diagnostics = {(r[1], r[2]): float(r[3]) for r in rows
                           if r[0] == "spectral_diagnostic"}
            for name, frequency in diagnostics:
                if name == "initial_mean":
                    self.assertEqual(diagnostics[name, frequency], 0)
                    self.assertGreater(diagnostics["probe", frequency], 0)

    def test_empty_occulted_global_pilot(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            model = self.write_model(
                directory, opaque_objects="[{'shape': 'sphere', "
                "'center': (0, 0, 0), 'radius': 1.0}]")
            model.write_text(model.read_text().replace(
                "return np.ones_like(x1)", "return np.zeros_like(x1)"))
            report = directory / "profile.csv"
            values, _ = self.run_transfer(
                model, directory / "empty.csv", 1, 4,
                ("--adaptive-longitudinal", "--longitudinal-error-normalization",
                 "pilot_image_mean", "--longitudinal-profile", str(report)))
            with report.open(newline="") as stream:
                rows = list(csv.reader(stream))
            counters = {r[1]: int(r[3]) for r in rows if r[0] == "counter"}
            self.assertEqual(counters["occulted_rays"], 1)
            self.assertTrue(np.all(values == 0))
            for row in rows:
                if row[0] == "spectral_diagnostic":
                    self.assertTrue(np.isfinite(float(row[3])))
                    self.assertEqual(float(row[3]), 0)

    def test_mixed_budget_is_invariant_to_physical_normalization(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            first = self.write_model(directory)
            first.write_text(first.read_text()
                             .replace("return np.ones_like(x1)",
                                      "return 1 + 0.3*np.sin(x3)")
                             .replace("return 1.0\ndef electron",
                                      "return 0.8 + 0.1*np.cos(x3)\ndef electron"))
            second = directory / "rescaled.py"
            second.write_text(first.read_text()
                              .replace("return 1 + 0.3*np.sin(x3)",
                                       "return (1 + 0.3*np.sin(x3)) / 2")
                              .replace("return 0.8 + 0.1*np.cos(x3)",
                                       "return (0.8 + 0.1*np.cos(x3)) / 2"))
            options = ("--adaptive-longitudinal", "--longitudinal-error-normalization",
                       "pilot_image_mean", "--relative-intensity-threshold", "1e-12")
            first_values, _ = self.run_transfer(
                first, directory / "first.csv", 2, 8, options,
                ray_bounds=(-0.73, 1.19))
            second_values, _ = self.run_transfer(
                second, directory / "second.csv", 2, 8,
                (*options, "--n0", "2e5", "--temperature0", "2e4"),
                ray_bounds=(-0.73, 1.19))
        np.testing.assert_array_equal(first_values, second_values)

    def test_mixed_budget_option_validation(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            model = self.write_model(directory)
            for option, value in (
                ("--longitudinal-error-normalization", "unknown"),
                ("--longitudinal-absolute-budget-fraction", "-0.1"),
                ("--longitudinal-absolute-budget-fraction", "1.1"),
                ("--longitudinal-compression-budget-fraction", "-0.1"),
                ("--longitudinal-compression-budget-fraction", "1"),
            ):
                with self.subTest(option=option, value=value):
                    with self.assertRaises(subprocess.CalledProcessError):
                        self.run_transfer(model, directory / "out.csv", 1, 4,
                                          (option, value))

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
            "# adaptive_reference_frequency_selection: nearest_log_grid_index", metadata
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
