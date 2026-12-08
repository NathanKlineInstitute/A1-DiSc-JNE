#!/usr/bin/env python3
"""Create the display-polished Figure 2 with frozen numerical verification."""
from __future__ import print_function

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from common import compare_numeric_csv, sha256_file, software_versions, write_json
from config import (DISPLAY_WINDOW_MS, FIG2_CROP_STIM_ONSET_MS, FIG2_MANIFEST,
                    HERE, LEGACY_DIR, RESPONSE_WINDOW_MS, SAMPLING_RATE_HZ,
                    STIM_ONSET_MS)
from fig2 import path_from_cli_or_env, write_input_identities


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--manifest", type=Path, default=FIG2_MANIFEST)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--example-trial", type=int, default=1)
    args = parser.parse_args()
    data_root = path_from_cli_or_env(args.data_root, "DISC_JNE_FIG2_DATA_ROOT",
                                     parser, "--data-root")
    args.output_root.mkdir(parents=True, exist_ok=True)

    from common import included_rows
    rows = included_rows(args.manifest)
    folders = [Path(row["simdata_path"]).parent.name for row in rows]
    if len(folders) != len(set(folders)):
        raise RuntimeError("frozen Figure 2 manifest contains duplicate included folders")
    missing = [str(data_root / folder / name) for folder in folders
               for name in ("simData.pkl", "simConfig.pkl")
               if not (data_root / folder / name).is_file()]
    if missing:
        raise FileNotFoundError("missing frozen inputs: %s" % missing)

    legacy = LEGACY_DIR / "figure2bcversion2.py"
    runner = HERE / "fig2_polished_runner.py"
    compat_dir = HERE / "compat"
    panel_dir = args.output_root / "figure2_final_panels"
    panel_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="fig2_final_manifest_view_",
                                     dir=str(args.output_root)) as temporary:
        view = Path(temporary)
        for folder in folders:
            target = view / folder
            target.mkdir()
            (target / "simData.pkl").symlink_to(data_root / folder / "simData.pkl")
            (target / "simConfig.pkl").symlink_to(data_root / folder / "simConfig.pkl")
        command = [sys.executable, str(runner), str(legacy), str(view),
                   "--output-dir", str(panel_dir),
                   "--sampling-rate", str(SAMPLING_RATE_HZ),
                   "--stim-onset-ms", str(FIG2_CROP_STIM_ONSET_MS),
                   "--example-trial", str(args.example_trial),
                   "--tmin", str(DISPLAY_WINDOW_MS[0]),
                   "--tmax", str(DISPLAY_WINDOW_MS[1]),
                   "--response-start", str(RESPONSE_WINDOW_MS[0]),
                   "--response-end", str(RESPONSE_WINDOW_MS[1]),
                   "--clip-mua-at-zero"]
        environment = os.environ.copy()
        environment.update(MPLBACKEND="Agg", OMP_NUM_THREADS="1",
                           OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                           NUMEXPR_NUM_THREADS="1")
        environment["PYTHONPATH"] = (str(compat_dir) + os.pathsep +
                                     environment.get("PYTHONPATH", ""))
        subprocess.run(command, check=True, cwd=str(LEGACY_DIR), env=environment)

    main_stem = panel_dir / "figure2_MAIN_panel_C_mean_sem_CSD_heatmap"
    for suffix in ("png", "pdf", "svg"):
        source = main_stem.with_suffix("." + suffix)
        if not source.is_file():
            raise FileNotFoundError(source)
        shutil.copy2(str(source), str(args.output_root / ("fig2_final." + suffix)))

    summary = panel_dir / "figure2_response_metrics_summary_0_25ms.csv"
    trial = panel_dir / "figure2_response_metrics_trial_level_0_25ms.csv"
    expected_summary = HERE / "tests" / "expected" / "fig2_summary_expected.csv"
    expected_trial = (LEGACY_DIR / "sim_figures" / "figure2bcversion2" /
                      "figure2_response_metrics_trial_level_0_25ms.csv")
    summary_comparison = compare_numeric_csv(
        summary, expected_summary, ("condition", "metric"), atol=0.0, rtol=0.0)
    trial_comparison = compare_numeric_csv(
        trial, expected_trial, ("condition", "trial"), atol=0.0, rtol=0.0)
    comparison = {
        "pass": summary_comparison["match"] and trial_comparison["match"],
        "calculation_changed": False,
        "summary_against_frozen_expected": summary_comparison,
        "trial_level_against_preserved_reference": trial_comparison,
        "display_only_changes": [
            "LFP overlay linewidth increased from 0.85 to 1.15 points",
            "LFP overlay opacity increased from 0.78 to 0.96",
            "first CSD panel labels the black waveforms as LFP using one global scale",
            "title identifies replicates as stochastic stimulus/input realizations",
        ],
    }
    write_json(args.output_root / "fig2_final_numeric_comparison.json", comparison)
    if not comparison["pass"]:
        raise RuntimeError("display-polished Figure 2 changed frozen numerical outputs")

    shutil.copy2(str(summary), str(args.output_root / "fig2_final_numerical_summary.csv"))
    method = {
        "figure": 2,
        "status": "display-only polish of the frozen audited calculation",
        "source_variable": "simData['LFP'] total extracellular LFP",
        "biological_stimulus_onset_ms": STIM_ONSET_MS,
        "legacy_crop_stimulus_onset_ms": FIG2_CROP_STIM_ONSET_MS,
        "display_window_ms": list(DISPLAY_WINDOW_MS),
        "baseline_window_ms_half_open": [-50.0, 0.0],
        "response_window_ms": list(RESPONSE_WINDOW_MS),
        "sampling_rate_hz": SAMPLING_RATE_HZ,
        "csd_heatmap": "mean baseline-corrected CSD, shared color scale",
        "black_waveforms": {
            "signal": "mean baseline-corrected LFP at corresponding depths",
            "normalization": "none",
            "global_display_scale": 20.0,
            "label": "LFP (one global scale)",
        },
        "mua": {
            "term": "model-derived MUA envelope",
            "source": "total extracellular LFP",
            "highpass_hz": 300.0,
            "filter": "fourth-order zero-phase Butterworth",
            "rectification": "full-wave absolute value",
            "gaussian_sigma_ms": 1.0,
            "baseline": "per-contact prestimulus mean",
            "clip_negative_to_zero": True,
            "aggregation": "mean over contacts",
        },
        "replication": {
            "condition_specific_connectivity_realizations": 4,
            "stimulus_input_realizations_per_condition": 25,
            "sem_over": "stochastic stimulus/input realizations within condition",
            "matched_baselines": 4,
        },
        "software": software_versions(),
        "legacy_source_sha256": sha256_file(legacy),
        "polish_runner_sha256": sha256_file(runner),
        "manifest_sha256": sha256_file(args.manifest),
        "numeric_comparison": "fig2_final_numeric_comparison.json",
    }
    write_json(args.output_root / "fig2_final_method.json", method)
    write_input_identities(args.output_root / "fig2_final_input_hashes.txt", rows,
                           data_root)


if __name__ == "__main__":
    main()
