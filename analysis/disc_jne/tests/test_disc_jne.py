import ast
import csv
import json
import math
import os
import subprocess
import tempfile
import unittest
from collections import Counter
from pathlib import Path
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common import compare_numeric_csv, included_rows, read_manifest, sem
from config import (DEEP_LAYER_IT_CT_POPULATIONS, FIG2_CROP_STIM_ONSET_MS,
                    FIG2_MANIFEST, FIG3_MANIFEST, POPULATION_GROUPS,
                    STIM_ONSET_MS)
from verify_fig2_overlay import verify_overlay_source

EXPECTED = Path(__file__).resolve().parent / "expected"
EXPECTED_DRIVE = {"Peak": 20.0, "Mid": 16.0, "Low": 8.0, "Off-best": 3.0}
EXPECTED_CONNSEED = {"Peak": 1, "Mid": 2, "Low": 3, "Off-best": 4}
EXPECTED_POPULATIONS = ("L2/3 IT", "L4 SS", "L4 IT", "L5 IT", "L5 PT",
                        "Deep-layer IT/CT", "PV", "SST", "VIP", "NGF")


class DiscJneTests(unittest.TestCase):
    def setUp(self):
        self.fig2 = included_rows(FIG2_MANIFEST)
        self.fig2_stim = [row for row in self.fig2 if row["row_type"] == "stimulated"]
        self.fig3 = included_rows(FIG3_MANIFEST)

    def test_historical_mne_import_is_unused(self):
        source = (ROOT / "legacy/gozde/DISC/sim_utils.py").read_text()
        tree = ast.parse(source)
        imported = any(isinstance(node, ast.Import) and
                       any(alias.name == "mne" for alias in node.names)
                       for node in ast.walk(tree))
        loaded = any(isinstance(node, ast.Name) and node.id == "mne" and
                     isinstance(node.ctx, ast.Load) for node in ast.walk(tree))
        self.assertTrue(imported)
        self.assertFalse(loaded)

    def test_figure2_crop_relative_onset_is_explicit(self):
        self.assertEqual(STIM_ONSET_MS, 3000.0)
        self.assertEqual(FIG2_CROP_STIM_ONSET_MS, 100.0)

    def test_figure2_black_waveforms_are_lfp(self):
        result = verify_overlay_source(
            ROOT / "legacy/gozde/DISC/figure2bcversion2.py")
        self.assertTrue(result["pass"], result["checks"])
        self.assertEqual(result["lfp_overlay_scale"], 20.0)

    def test_frozen_manifest_counts_and_conditions(self):
        counts = Counter(row["condition"] for row in self.fig2_stim)
        self.assertEqual(counts, Counter({condition: 25 for condition in EXPECTED_DRIVE}))
        self.assertEqual(sum(row["row_type"] == "baseline" for row in self.fig2), 4)
        self.assertEqual(len(self.fig3), 25)

    def test_condition_drive_and_connseed_mapping(self):
        for row in self.fig2_stim:
            self.assertEqual(float(row["drive_value"]), EXPECTED_DRIVE[row["condition"]])
            self.assertEqual(int(row["connseed"]), EXPECTED_CONNSEED[row["condition"]])

    def test_no_duplicate_included_seed_tuples(self):
        identities = [(row["condition"], int(row["connseed"]), int(row["stimseed"]))
                      for row in self.fig2_stim]
        self.assertEqual(len(identities), len(set(identities)))

    def test_figure3_is_exact_figure2_peak_subset(self):
        peak = {(int(row["connseed"]), int(row["stimseed"])) for row in self.fig2_stim
                if row["condition"] == "Peak"}
        fig3 = {(int(row["connseed"]), int(row["stimseed"])) for row in self.fig3}
        self.assertEqual(fig3, peak)
        self.assertEqual(sorted(int(row["trial"]) for row in self.fig3),
                         list(range(1, 22)) + [23, 24, 25, 26])

    def test_population_classes(self):
        self.assertEqual(tuple(POPULATION_GROUPS), EXPECTED_POPULATIONS)
        self.assertEqual(DEEP_LAYER_IT_CT_POPULATIONS,
                         ("IT6", "CT5A", "CT5B", "CT6"))
        self.assertEqual(POPULATION_GROUPS["Deep-layer IT/CT"],
                         DEEP_LAYER_IT_CT_POPULATIONS)
        members = [member for group in POPULATION_GROUPS.values() for member in group]
        self.assertEqual(len(members), len(set(members)))

    def test_figure2a_source_and_graphic_repair_contract(self):
        wrapper = (ROOT / "fig2_panel_a_final.py").read_text()
        source = (ROOT / "legacy/gozde/DISC/figure2_panel_A.py").read_text()
        for text in ("Thalamic drive", "Peak", "Mid", "Low", "Off-best",
                     "Outputs (all simulations)"):
            self.assertIn(text, source)
        for contract in ("network_edge_line_count", "all_network_edges_unclipped",
                         "minimum_network_edge_zorder", "scientific_text_unchanged",
                         "missing_line_issue_resolved"):
            self.assertIn(contract, wrapper)

    def test_figure2a_exports_and_artist_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            environment = os.environ.copy()
            environment["PYTHONDONTWRITEBYTECODE"] = "1"
            subprocess.run(
                [sys.executable, str(ROOT / "fig2_panel_a_final.py"),
                 "--output-root", directory],
                check=True, cwd=str(ROOT), env=environment,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            output = Path(directory)
            for suffix in ("png", "pdf", "svg"):
                artifact = output / ("fig2_panel_a_final." + suffix)
                self.assertTrue(artifact.is_file())
                self.assertGreater(artifact.stat().st_size, 0)
            with Image.open(str(output / "fig2_panel_a_final.png")) as image:
                self.assertGreaterEqual(round(image.info["dpi"][0]), 600)
                self.assertGreater(image.width, 6000)
            svg = (output / "fig2_panel_a_final.svg").read_text()
            self.assertIn("<text", svg)
            self.assertIn("Matched baseline", svg)
            with (output / "fig2a_graphic_repair_verification.json").open() as handle:
                verification = json.load(handle)
            self.assertTrue(verification["pass"])
            self.assertTrue(verification["scientific_text_unchanged"])
            self.assertTrue(verification["missing_line_issue_resolved"])
            self.assertEqual(verification["artist_audit"]["network_box_count"], 8)
            self.assertEqual(verification["artist_audit"]["network_edge_line_count"], 112)

    def test_frozen_expected_values_are_finite(self):
        for path in EXPECTED.glob("*.csv"):
            for row in read_manifest(path):
                for key, value in row.items():
                    if key in ("condition", "metric", "population") or value == "":
                        continue
                    self.assertTrue(math.isfinite(float(value)), "%s %s" % (path, key))

    def test_preserved_final_summaries_match_frozen_expected(self):
        specs = [
            (ROOT / "legacy/gozde/DISC/sim_figures/figure2bcversion2/figure2_response_metrics_summary_0_25ms.csv",
             EXPECTED / "fig2_summary_expected.csv", ("condition", "metric")),
            (ROOT / "legacy/gozde/DISC/figure3_outputs/FINAL_PAPER/B_LFP/figure3_panel_B_summary_0_25ms.csv",
             EXPECTED / "fig3B_summary_expected.csv", ("population",)),
            (ROOT / "legacy/gozde/DISC/figure3_outputs/FINAL_PAPER/C_CSD/figure3_panel_C_summary_0_25ms.csv",
             EXPECTED / "fig3C_summary_expected.csv", ("population",)),
            (ROOT / "legacy/gozde/DISC/figure3_outputs/FINAL_PAPER/D_MUA/figure3_panel_D_summary_0_25ms.csv",
             EXPECTED / "fig3D_summary_expected.csv", ("population",)),
        ]
        for actual, expected, keys in specs:
            self.assertTrue(compare_numeric_csv(actual, expected, keys, atol=1e-12, rtol=1e-12)["match"])

    def test_recreated_summaries_when_requested(self):
        root_value = os.environ.get("DISC_JNE_REPRODUCED_ROOT")
        if not root_value:
            self.skipTest("set DISC_JNE_REPRODUCED_ROOT for reproduced-value test")
        reproduced = Path(root_value)
        specs = [
            (reproduced / "fig2_numerical_summary.csv", EXPECTED / "fig2_summary_expected.csv",
             ("condition", "metric")),
            (reproduced / "figure3_panels/B_LFP/figure3_panel_B_summary_0_25ms.csv",
             EXPECTED / "fig3B_summary_expected.csv", ("population",)),
            (reproduced / "figure3_panels/C_CSD/figure3_panel_C_summary_0_25ms.csv",
             EXPECTED / "fig3C_summary_expected.csv", ("population",)),
            (reproduced / "figure3_panels/D_MUA/figure3_panel_D_summary_0_25ms.csv",
             EXPECTED / "fig3D_summary_expected.csv", ("population",)),
        ]
        for actual, expected, keys in specs:
            if "figure3_panels" not in str(actual):
                self.assertTrue(compare_numeric_csv(actual, expected, keys,
                                                    atol=1e-9, rtol=1e-9)["match"])
                continue
            with tempfile.TemporaryDirectory() as directory:
                normalized = Path(directory) / actual.name
                normalized.write_text(actual.read_text().replace(
                    "Deep-layer IT/CT", "L6 CT"))
                self.assertTrue(compare_numeric_csv(normalized, expected, keys,
                                                    atol=1e-9, rtol=1e-9)["match"])

        verification_path = reproduced / "fig3_label_change_verification.json"
        with verification_path.open() as handle:
            verification = json.load(handle)
        self.assertTrue(verification["pass"])
        self.assertEqual(verification["old_label"], "L6 CT")
        self.assertEqual(verification["new_label"], "Deep-layer IT/CT")
        self.assertEqual(tuple(verification["group_membership"]),
                         DEEP_LAYER_IT_CT_POPULATIONS)
        final_metadata = "\n".join(
            path.read_text(errors="ignore")
            for path in [reproduced / "fig3_numerical_summary.csv",
                         reproduced / "fig3_population_contributions.csv",
                         reproduced / "fig3_method.json",
                         reproduced / "fig3_final.svg"])
        self.assertNotIn("L6 CT", final_metadata)
        self.assertIn("Deep-layer IT/CT", final_metadata)
        for suffix in ("png", "pdf", "svg"):
            artifact = reproduced / ("fig3_final." + suffix)
            self.assertTrue(artifact.is_file())
            self.assertGreater(artifact.stat().st_size, 0)
        with Image.open(str(reproduced / "fig3_final.png")) as image:
            self.assertGreaterEqual(round(image.info["dpi"][0]), 600)
            self.assertGreater(image.width, 6000)
        final_svg = (reproduced / "fig3_final.svg").read_text()
        self.assertIn("<text", final_svg)
        self.assertIn("Deep-layer IT/CT", final_svg)

    def test_sem(self):
        self.assertAlmostEqual(sem([1, 2, 3, 4]), 0.6454972243679028)

    def test_numeric_csv_tolerance(self):
        with tempfile.TemporaryDirectory() as directory:
            actual = Path(directory) / "actual.csv"; expected = Path(directory) / "expected.csv"
            for path, value in ((actual, "1.000000001"), (expected, "1.0")):
                with path.open("w", newline="") as handle:
                    writer = csv.writer(handle); writer.writerow(["key", "value"]); writer.writerow(["a", value])
            self.assertTrue(compare_numeric_csv(actual, expected, ("key",), atol=1e-8)["match"])


if __name__ == "__main__":
    unittest.main()
