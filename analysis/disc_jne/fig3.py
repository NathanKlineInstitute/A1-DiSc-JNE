#!/usr/bin/env python3
"""Manifest-gated Figure 3 offline calculations and vector final rendering."""
from __future__ import print_function

import argparse
import csv
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import (included_rows, metadata_sha256, sha256_file,
                    software_versions, write_json)
from config import (DEEP_LAYER_IT_CT_POPULATIONS, FIG3_MANIFEST, LEGACY_DIR,
                    POPULATION_GROUPS,
                    RESPONSE_WINDOW_MS, STIM_ONSET_MS)


OLD_DEEP_LABEL = "L6 CT"
NEW_DEEP_LABEL = "Deep-layer IT/CT"
GROUP_COLORS = {
    "L2/3 IT": "#8E63C7", "L4 SS": "#4F7DD4", "L4 IT": "#6B9BE8",
    "L5 IT": "#E5484D", "L5 PT": "#B83232", NEW_DEEP_LABEL: "#4AA564",
    "PV": "#F28E2B", "SST": "#F4C542", "VIP": "#E377C2", "NGF": "#BDBDBD",
}


def required_path(value, environment_name, parser, option):
    chosen = value or os.environ.get(environment_name)
    if not chosen:
        parser.error("%s is required (or set %s)" % (option, environment_name))
    return Path(chosen)


def run(command, cwd):
    environment = os.environ.copy()
    environment.update(MPLBACKEND="Agg", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    subprocess.run(command, check=True, cwd=str(cwd), env=environment)


def label_corrected_runtime_source(source_path, runtime_dir):
    """Create a label-only runtime copy while preserving the legacy source."""
    source = source_path.read_text()
    quoted_old_label = '"%s"' % OLD_DEEP_LABEL
    count = source.count(quoted_old_label)
    if count != 2:
        raise RuntimeError("expected two Figure 3 label constants in %s, found %d" %
                           (source_path, count))
    corrected = source.replace(quoted_old_label, '"%s"' % NEW_DEEP_LABEL)
    runtime_path = runtime_dir / source_path.name
    runtime_path.write_text(corrected)
    return runtime_path


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def read_summary(path):
    rows = read_csv(path)
    return [row["population"] for row in rows], [float(row["mean_percent"]) for row in rows]


def panel_e(panel_root):
    names, lfp = read_summary(panel_root / "B_LFP/figure3_panel_B_summary_0_25ms.csv")
    names_c, csd = read_summary(panel_root / "C_CSD/figure3_panel_C_summary_0_25ms.csv")
    names_m, mua = read_summary(panel_root / "D_MUA/figure3_panel_D_summary_0_25ms.csv")
    if names != names_c or names != names_m:
        raise RuntimeError("Figure 3 B-D population order differs")
    values = np.column_stack([lfp, csd, mua])
    out = panel_root / "E_HEATMAP"; out.mkdir(parents=True, exist_ok=True)
    with (out / "figure3_panel_E_values_0_25ms.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["population", "LFP", "CSD", "MUA"])
        writer.writerows([[name] + ["%.10g" % value for value in row]
                          for name, row in zip(names, values)])
    fig, axis = plt.subplots(figsize=(7.8, 9.5))
    image = axis.imshow(values, cmap="Blues", aspect="auto", vmin=0, vmax=65)
    axis.set_xticks(range(3)); axis.set_xticklabels(["LFP", "CSD", "MUA"])
    axis.set_yticks(range(len(names))); axis.set_yticklabels(names)
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            axis.text(column, row, "%.1f" % values[row, column], ha="center", va="center",
                      color="white" if values[row, column] > 32.5 else "black")
    fig.colorbar(image, ax=axis, label="Mean contribution (%)")
    fig.tight_layout()
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(str(out / ("figure3_panel_E_heatmap_0_25ms." + suffix)),
                    dpi=600 if suffix == "png" else None)
    plt.close(fig)


def write_summaries(panel_root, output_root):
    summary_specs = [
        ("LFP", "B_LFP/figure3_panel_B_summary_0_25ms.csv"),
        ("CSD", "C_CSD/figure3_panel_C_summary_0_25ms.csv"),
        ("MUA-like", "D_MUA/figure3_panel_D_summary_0_25ms.csv"),
    ]
    with (output_root / "fig3_numerical_summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["signal", "population", "mean_percent", "sem_percent", "n_trials", "metric"])
        for signal, relative in summary_specs:
            for row in read_csv(panel_root / relative):
                writer.writerow([signal, row["population"], row["mean_percent"], row["sem_percent"],
                                 row["n_trials"], row.get("metric", "rms")])
    trial_specs = [
        ("LFP", "B_LFP/figure3_panel_B_trial_percentages_0_25ms.csv"),
        ("CSD", "C_CSD/figure3_panel_C_trial_percentages_0_25ms.csv"),
        ("MUA-like", "D_MUA/figure3_panel_D_trial_percentages_0_25ms.csv"),
    ]
    with (output_root / "fig3_population_contributions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["signal", "trial", "population", "percent"])
        for signal, relative in trial_specs:
            for row in read_csv(panel_root / relative):
                for population in POPULATION_GROUPS:
                    writer.writerow([signal, row["trial"], population, row[population]])


def combine_panels(panel_root, output_root):
    paths = [panel_root / "B_LFP/figure3_panel_B_LFP_0_25ms.png",
             panel_root / "C_CSD/figure3_panel_C_CSD_0_25ms.png",
             panel_root / "D_MUA/figure3_panel_D_MUA_0_25ms.png",
             panel_root / "E_HEATMAP/figure3_panel_E_heatmap_0_25ms.png"]
    if not all(path.is_file() for path in paths):
        raise FileNotFoundError("one or more Figure 3 panel images are missing")
    fig, axes = plt.subplots(1, 4, figsize=(32, 9))
    for label, path, axis in zip(("B", "C", "D", "E"), paths, axes):
        axis.imshow(plt.imread(str(path))); axis.axis("off"); axis.set_title(label, loc="left", fontsize=24)
    fig.tight_layout()
    fig.savefig(str(output_root / "fig3_recreated.png"), dpi=300, facecolor="white")
    fig.savefig(str(output_root / "fig3_recreated.pdf"), facecolor="white")
    plt.close(fig)


def render_final_figure(panel_root, output_root):
    """Render the publication Figure 3 directly from unchanged numeric CSVs."""
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42,
                         "svg.fonttype": "none", "font.family": "DejaVu Sans"})
    specs = [
        ("A", "Contribution to LFP", "B_LFP/figure3_panel_B_summary_0_25ms.csv"),
        ("B", "Contribution to CSD", "C_CSD/figure3_panel_C_summary_0_25ms.csv"),
        ("C", "Contribution to MUA", "D_MUA/figure3_panel_D_summary_0_25ms.csv"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 11.0), constrained_layout=True)
    for axis, (panel, title, relative) in zip(axes.flat[:3], specs):
        rows = read_csv(panel_root / relative)
        names = [row["population"] for row in rows]
        means = np.asarray([float(row["mean_percent"]) for row in rows])
        sems = np.asarray([float(row["sem_percent"]) for row in rows])
        display_names = names[::-1]
        positions = np.arange(len(display_names))
        axis.barh(positions, means[::-1], xerr=sems[::-1],
                  color=[GROUP_COLORS[name] for name in display_names],
                  edgecolor="black", linewidth=0.55, capsize=2.5,
                  error_kw={"elinewidth": 0.8, "capthick": 0.8})
        axis.set_yticks(positions)
        axis.set_yticklabels(display_names, fontsize=12)
        axis.set_xlim(0, 65)
        axis.set_xlabel("Percent contribution (mean ± SEM)", fontsize=12)
        axis.set_title("%s  %s" % (panel, title), loc="left", fontsize=16,
                       fontweight="normal", pad=8)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.tick_params(axis="x", labelsize=11)
        axis.tick_params(axis="y", length=0, pad=5)
        axis.xaxis.grid(True, linestyle=":", linewidth=0.5, alpha=0.20)
        axis.set_axisbelow(True)

    names, lfp = read_summary(panel_root / "B_LFP/figure3_panel_B_summary_0_25ms.csv")
    names_c, csd = read_summary(panel_root / "C_CSD/figure3_panel_C_summary_0_25ms.csv")
    names_m, mua = read_summary(panel_root / "D_MUA/figure3_panel_D_summary_0_25ms.csv")
    if names != names_c or names != names_m:
        raise RuntimeError("Figure 3 final population order differs across signals")
    values = np.column_stack([lfp, csd, mua])
    axis = axes.flat[3]
    image = axis.imshow(values, cmap="Blues", aspect="auto", vmin=0, vmax=65)
    axis.set_xticks(range(3)); axis.set_xticklabels(["LFP", "CSD", "MUA"], fontsize=12)
    axis.set_yticks(range(len(names))); axis.set_yticklabels(names, fontsize=12)
    axis.set_title("D  Relative contributions across signals", loc="left",
                   fontsize=16, fontweight="normal", pad=8)
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            axis.text(column, row, "%.1f" % values[row, column],
                      ha="center", va="center", fontsize=10,
                      color="white" if values[row, column] > 32.5 else "black")
    colorbar = fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    colorbar.set_label("Mean contribution (%)", fontsize=11)
    colorbar.ax.tick_params(labelsize=10)
    fig.suptitle("Population-specific contributions to extracellular signals",
                 fontsize=18, fontweight="bold")
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(str(output_root / ("fig3_final." + suffix)),
                    dpi=600 if suffix == "png" else None,
                    facecolor="white", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(str(output_root / "fig3_final_preview.png"), dpi=160,
                facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def normalized_label_rows(path, old_to_new=False):
    rows = read_csv(path)
    if old_to_new:
        for row in rows:
            for key, value in list(row.items()):
                if value == OLD_DEEP_LABEL:
                    row[key] = NEW_DEEP_LABEL
    return rows


def verify_label_change(before_summary, before_trials, output_root):
    after_summary = output_root / "fig3_numerical_summary.csv"
    after_trials = output_root / "fig3_population_contributions.csv"
    before_summary_rows = normalized_label_rows(before_summary, old_to_new=True)
    before_trial_rows = normalized_label_rows(before_trials, old_to_new=True)
    after_summary_rows = normalized_label_rows(after_summary)
    after_trial_rows = normalized_label_rows(after_trials)
    summary_equal = before_summary_rows == after_summary_rows
    trials_equal = before_trial_rows == after_trial_rows
    after_text = after_summary.read_text() + after_trials.read_text() + \
        (output_root / "fig3_method.json").read_text()
    artifacts = {suffix: sha256_file(output_root / ("fig3_final." + suffix))
                 for suffix in ("png", "pdf", "svg")}
    verification = {
        "pass": summary_equal and trials_equal and OLD_DEEP_LABEL not in after_text,
        "old_label": OLD_DEEP_LABEL,
        "new_label": NEW_DEEP_LABEL,
        "group_membership": list(DEEP_LAYER_IT_CT_POPULATIONS),
        "numerical_equality": {
            "trial_level_values_identical_except_label": trials_equal,
            "mean_percentages_and_sem_identical_except_label": summary_equal,
            "comparison": "exact CSV field equality after replacing only the old label",
        },
        "before": {"summary": str(before_summary),
                   "summary_sha256": sha256_file(before_summary),
                   "trial_values": str(before_trials),
                   "trial_values_sha256": sha256_file(before_trials)},
        "after": {"summary": str(after_summary),
                  "summary_sha256": sha256_file(after_summary),
                  "trial_values": str(after_trials),
                  "trial_values_sha256": sha256_file(after_trials)},
        "old_label_absent_from_final_numeric_metadata": OLD_DEEP_LABEL not in after_text,
        "final_artifact_sha256": artifacts,
    }
    write_json(output_root / "fig3_label_change_verification.json", verification)
    if not verification["pass"]:
        raise RuntimeError("Figure 3 label-only numerical verification failed")


def write_input_identities(path, rows, data_root, lfp_root, mua_root, sources):
    lines = [
        "# DISC/JNE Figure 3 input identities",
        "# simData.pkl uses metadata_sha256(path|size|mtime_ns) to avoid a second large read.",
        "# simConfig.pkl, reconstruction NPZ, manifests, and sources use content SHA-256.",
        "algorithm\tkind\tdigest\tsize_bytes\tmtime_ns\tpath",
    ]
    seen = set()
    for row in rows:
        folder = "peak_trial_%s" % row["trial"]
        items = (("simData", data_root / folder / "simData.pkl", "metadata_sha256"),
                 ("simConfig", data_root / folder / "simConfig.pkl", "sha256"),
                 ("lfp_reconstruction", lfp_root / folder / "reconstructed_lfp_pops.npz", "sha256"),
                 ("mua_reconstruction", mua_root / folder / "reconstructed_lfp_pops.npz", "sha256"))
        for kind, source, algorithm in items:
            if source in seen:
                continue
            seen.add(source)
            if algorithm == "metadata_sha256":
                digest, stat = metadata_sha256(source)
            else:
                stat = source.stat(); digest = sha256_file(source)
            lines.append("%s\t%s\t%s\t%d\t%d\t%s" %
                         (algorithm, kind, digest, stat.st_size, stat.st_mtime_ns, source))
    for source in sources:
        stat = source.stat()
        lines.append("sha256\tlegacy_source\t%s\t%d\t%d\t%s" %
                     (sha256_file(source), stat.st_size, stat.st_mtime_ns, source))
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=FIG3_MANIFEST)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--lfp-root", type=Path)
    parser.add_argument("--mua-root", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--before-summary", type=Path)
    parser.add_argument("--before-trials", type=Path)
    args = parser.parse_args()
    data_root = required_path(args.data_root, "DISC_JNE_FIG2_DATA_ROOT", parser, "--data-root")
    lfp_root = required_path(args.lfp_root, "DISC_JNE_FIG3_LFP_ROOT", parser, "--lfp-root")
    mua_root = required_path(args.mua_root, "DISC_JNE_FIG3_MUA_ROOT", parser, "--mua-root")
    args.output_root.mkdir(parents=True, exist_ok=True)
    panel_root = args.output_root / "figure3_panels"; panel_root.mkdir(parents=True, exist_ok=True)

    rows = included_rows(args.manifest)
    trials = [row["trial"] for row in rows]
    identities = [(row["connseed"], row["stimseed"]) for row in rows]
    if len(trials) != 25 or len(identities) != len(set(identities)):
        raise RuntimeError("Figure 3 manifest must contain 25 unique seed identities")
    missing = []
    for trial in trials:
        folder = "peak_trial_%s" % trial
        for path in (data_root / folder / "simData.pkl", data_root / folder / "simConfig.pkl",
                     lfp_root / folder / "reconstructed_lfp_pops.npz",
                     mua_root / folder / "reconstructed_lfp_pops.npz"):
            if not path.is_file(): missing.append(str(path))
    if missing: raise FileNotFoundError("missing frozen inputs: %s" % missing)

    scripts = [LEGACY_DIR / "sim_figures/mua/figure3b.py",
               LEGACY_DIR / "figure3_outputs/figure3c.py",
               LEGACY_DIR / "figure3_outputs/figure3C_final/figure3d.py"]
    commands = [
        (scripts[0], panel_root / "B_LFP", ["--offline-root", str(lfp_root)]),
        (scripts[1], panel_root / "C_CSD", ["--offline-root", str(lfp_root)]),
        (scripts[2], panel_root / "D_MUA", ["--reconstruction-root", str(mua_root)]),
    ]
    with tempfile.TemporaryDirectory(prefix="fig3_label_corrected_") as temporary:
        runtime_dir = Path(temporary)
        for script, output, special in commands:
            runtime_script = label_corrected_runtime_source(script, runtime_dir)
            command = [sys.executable, str(runtime_script), "--data-root", str(data_root),
                       "--output-dir", str(output), "--stim-onset-ms", str(STIM_ONSET_MS)]
            command += special + ["--trials"] + trials
            run(command, script.parent)
    panel_e(panel_root)
    write_summaries(panel_root, args.output_root)
    combine_panels(panel_root, args.output_root)

    method = {
        "figure": 3,
        "source_panel_mapping": {"B": "LFP", "C": "CSD", "D": "MUA-like", "E": "summary heatmap"},
        "final_panel_mapping": {"A": "LFP", "B": "CSD", "C": "MUA", "D": "summary heatmap"},
        "input_identity": "same 25 retained Peak stimseed outputs as Figure 2; connseed=1; stimseeds 1-21,23-26",
        "population_groups": POPULATION_GROUPS,
        "deep_layer_group_note": "Deep-layer IT/CT = IT6 + CT5A + CT5B + CT6",
        "baseline_window_ms_half_open": [-50.0, 0.0],
        "response_window_ms_half_open": list(RESPONSE_WINDOW_MS),
        "LFP": {"source": "population-specific reconstructed LFP", "aggregation": "group native populations by summation",
                "baseline": "contact-wise", "metric": "RMS over response time and contacts"},
        "CSD": {"source": "grouped population-specific reconstructed LFP", "depth_order": "electrode coordinates",
                "baseline": "per-depth", "metric": "RMS over response time and CSD depths"},
        "MUA_like": {"source": "grouped population-specific reconstructed LFP",
                "nonlinear_order": "sum native population LFPs within group before filtering and rectification",
                "highpass_hz": 300.0, "filter": "fourth-order zero-phase Butterworth",
                "rectification": "absolute value", "gaussian_sigma_ms": 1.0,
                "baseline": "contact-wise", "clip_negative_to_zero": True,
                "metric": "mean envelope over response time and contacts"},
        "normalization": "within realization separately for each signal; group percentages sum to 100",
        "across_realization_summary": "mean and sample SEM across 25 stimseeds",
        "software": software_versions(), "manifest_sha256": sha256_file(args.manifest),
        "legacy_source_sha256": {str(path.relative_to(LEGACY_DIR)): sha256_file(path) for path in scripts},
    }
    write_json(args.output_root / "fig3_method.json", method)
    render_final_figure(panel_root, args.output_root)
    before_summary = args.before_summary or (
        args.output_root / "fig3_label_change_before_numerical_summary.csv")
    before_trials = args.before_trials or (
        args.output_root / "fig3_label_change_before_trial_values.csv")
    if not before_summary.is_file() or not before_trials.is_file():
        raise FileNotFoundError("pre-label Figure 3 summary/trial CSVs are required")
    verify_label_change(before_summary, before_trials, args.output_root)
    write_input_identities(args.output_root / "fig3_input_hashes.txt", rows, data_root,
                           lfp_root, mua_root, scripts)


if __name__ == "__main__":
    main()
