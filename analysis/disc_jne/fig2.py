#!/usr/bin/env python3
"""Manifest-gated wrapper around the byte-preserved final Figure 2 source."""
from __future__ import print_function

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from common import (included_rows, metadata_sha256, sha256_file,
                    software_versions, write_json)
from config import (DISPLAY_WINDOW_MS, FIG2_CROP_STIM_ONSET_MS, FIG2_MANIFEST,
                    HERE, LEGACY_DIR, RESPONSE_WINDOW_MS, SAMPLING_RATE_HZ,
                    STIM_ONSET_MS)


def path_from_cli_or_env(value, environment_name, parser, option):
    chosen = value or os.environ.get(environment_name)
    if not chosen:
        parser.error("%s is required (or set %s)" % (option, environment_name))
    return Path(chosen)


def write_input_identities(path, rows, data_root):
    repo_root = HERE.parents[1]
    lines = [
        "# DISC/JNE Figure 2 input identities",
        "# simData.pkl uses metadata_sha256(path|size|mtime_ns) to avoid a second 1.2 TB read.",
        "# Small simConfig/config/source files use content SHA-256.",
        "algorithm\tkind\tdigest\tsize_bytes\tmtime_ns\tpath",
    ]
    seen = set()
    for row in rows:
        folder = Path(row["simdata_path"]).parent.name
        for kind, source in (("simData", data_root / folder / "simData.pkl"),
                             ("simConfig", data_root / folder / "simConfig.pkl")):
            if source in seen:
                continue
            seen.add(source)
            if kind == "simData":
                digest, stat = metadata_sha256(source)
                algorithm = "metadata_sha256"
            else:
                stat = source.stat(); digest = sha256_file(source); algorithm = "sha256"
            lines.append("%s\t%s\t%s\t%d\t%d\t%s" %
                         (algorithm, kind, digest, stat.st_size, stat.st_mtime_ns, source))
        relative_config = row.get("legacy_config_path", "")
        if relative_config:
            source = repo_root / relative_config
            if source.is_file() and source not in seen:
                seen.add(source); stat = source.stat()
                lines.append("sha256\tlegacy_config\t%s\t%d\t%d\t%s" %
                             (sha256_file(source), stat.st_size, stat.st_mtime_ns, source))
    legacy = LEGACY_DIR / "figure2bcversion2.py"
    stat = legacy.stat()
    lines.append("sha256\tlegacy_source\t%s\t%d\t%d\t%s" %
                 (sha256_file(legacy), stat.st_size, stat.st_mtime_ns, legacy))
    path.write_text("\n".join(lines) + "\n")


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
    compat_dir = HERE / "compat"
    panel_dir = args.output_root / "figure2_panels"
    panel_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="fig2_manifest_view_",
                                     dir=str(args.output_root)) as temporary:
        view = Path(temporary)
        for folder in folders:
            target = view / folder
            target.mkdir()
            (target / "simData.pkl").symlink_to(data_root / folder / "simData.pkl")
            (target / "simConfig.pkl").symlink_to(data_root / folder / "simConfig.pkl")
        command = [sys.executable, str(legacy), str(view),
                   "--output-dir", str(panel_dir),
                   "--sampling-rate", str(SAMPLING_RATE_HZ),
                   "--stim-onset-ms", str(FIG2_CROP_STIM_ONSET_MS),
                   "--example-trial", str(args.example_trial),
                   "--tmin", str(DISPLAY_WINDOW_MS[0]), "--tmax", str(DISPLAY_WINDOW_MS[1]),
                   "--response-start", str(RESPONSE_WINDOW_MS[0]),
                   "--response-end", str(RESPONSE_WINDOW_MS[1]),
                   "--clip-mua-at-zero"]
        environment = os.environ.copy()
        environment.update(MPLBACKEND="Agg", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                           MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
        environment["PYTHONPATH"] = str(compat_dir) + os.pathsep + environment.get("PYTHONPATH", "")
        subprocess.run(command, check=True, cwd=str(LEGACY_DIR), env=environment)

    main_stem = panel_dir / "figure2_MAIN_panel_C_mean_sem_CSD_heatmap"
    for suffix in ("png", "pdf"):
        source = main_stem.with_suffix("." + suffix)
        if not source.is_file():
            raise FileNotFoundError(source)
        shutil.copy2(str(source), str(args.output_root / ("fig2_recreated." + suffix)))
    summary = panel_dir / "figure2_response_metrics_summary_0_25ms.csv"
    shutil.copy2(str(summary), str(args.output_root / "fig2_numerical_summary.csv"))

    method = {
        "figure": 2,
        "source_variable": "simData['LFP'] total extracellular LFP",
        "biological_stimulus_onset_ms": STIM_ONSET_MS,
        "legacy_crop_stimulus_onset_ms": FIG2_CROP_STIM_ONSET_MS,
        "saved_lfp_window_ms_observed": [2900.1, 3100.0],
        "time_alignment": "historical script synthesizes 0-based time for the 200 ms saved crop; 100 ms is crop-relative onset",
        "display_window_ms": list(DISPLAY_WINDOW_MS),
        "baseline_window_ms_half_open": [-50.0, 0.0],
        "response_window_ms_half_open": list(RESPONSE_WINDOW_MS),
        "sampling_rate_hz": SAMPLING_RATE_HZ,
        "lfp": {"depths_um": [1100, 1700], "baseline": "per-depth prestimulus mean",
                "summary_metric": "RMS over 0-25 ms", "overlay_normalization": "none"},
        "csd": {"source": "depth-ordered total LFP", "implementation": "legacy sim_utils.compute_csd_from_lfp",
                "baseline": "per-depth prestimulus mean", "summary_metric": "RMS over time and all depths",
                "display_scale": 1e8, "units": "legacy/arbitrary display units"},
        "high_frequency_signal": {"term": "model-derived MUA envelope",
                "highpass_hz": 300.0, "filter": "Butterworth", "order": 4, "phase": "zero-phase",
                "rectification": "absolute value", "gaussian_sigma_ms": 1.0,
                "baseline": "contact-wise prestimulus mean", "clip_negative_to_zero": True,
                "aggregation": "mean over contacts"},
        "replication": {"stimulated_n_per_condition": 25, "sem_over": "stimseed realizations",
                "independent_networks_per_condition": 1,
                "baselines": "one condition-matched no-NetStim run reused for each condition's 25 stimseeds"},
        "software": software_versions(),
        "legacy_source_sha256": sha256_file(legacy),
        "compatibility": {
            "mne": "local placeholder for unused import in preserved sim_utils.py; no MNE API is called"
        },
        "manifest_sha256": sha256_file(args.manifest),
    }
    write_json(args.output_root / "fig2_method.json", method)
    write_input_identities(args.output_root / "fig2_input_hashes.txt", rows, data_root)


if __name__ == "__main__":
    main()
