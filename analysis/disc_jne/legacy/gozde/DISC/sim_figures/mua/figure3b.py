#!/usr/bin/env python3
"""
Polished Figure 3B: population-specific contribution to evoked LFP.
"""
from __future__ import annotations

import argparse
import csv
import pickle
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

VALID_PEAK_TRIALS = [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,23,24,25,26]

GROUPS: Mapping[str, Sequence[str]] = {
    "L2/3 IT": ("IT2", "IT3"),
    "L4 SS": ("ITS4",),
    "L4 IT": ("ITP4",),
    "L5 IT": ("IT5A", "IT5B"),
    "L5 PT": ("PT5B",),
    "L6 CT": ("IT6", "CT5A", "CT5B", "CT6"),
    "PV": ("PV2", "PV3", "PV4", "PV5A", "PV5B", "PV6"),
    "SST": ("SOM2", "SOM3", "SOM4", "SOM5A", "SOM5B", "SOM6"),
    "VIP": ("VIP2", "VIP3", "VIP4", "VIP5A", "VIP5B", "VIP6"),
    "NGF": ("NGF1", "NGF2", "NGF3", "NGF4", "NGF5A", "NGF5B", "NGF6"),
}

GROUP_ORDER = list(GROUPS.keys())

GROUP_COLORS = {
    "L2/3 IT": "#8E63C7", "L4 SS": "#4F7DD4", "L4 IT": "#6B9BE8",
    "L5 IT": "#E5484D", "L5 PT": "#B83232", "L6 CT": "#4AA564",
    "PV": "#F28E2B", "SST": "#F4C542", "VIP": "#E377C2", "NGF": "#BDBDBD",
}

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate polished Figure 3B.")
    p.add_argument("--data-root", type=Path, default=Path("/home/aland/data"))
    p.add_argument("--offline-root", type=Path, default=Path("/home/gozde/DISC/figure3_outputs/offline_lfp"))
    p.add_argument("--output-dir", type=Path, default=Path("/home/gozde/DISC/figure3_outputs/FINAL_PAPER/B_LFP"))
    p.add_argument("--stim-onset-ms", type=float, default=3000.0)
    p.add_argument("--baseline-start-ms", type=float, default=-50.0)
    p.add_argument("--baseline-end-ms", type=float, default=0.0)
    p.add_argument("--window-start-ms", type=float, default=0.0)
    p.add_argument("--window-end-ms", type=float, default=25.0)
    p.add_argument("--metric", choices=("rms", "abs_integral", "peak_abs"), default="rms")
    p.add_argument("--trials", type=int, nargs="*", default=VALID_PEAK_TRIALS)
    p.add_argument("--xmax", type=float, default=65.0)
    return p.parse_args()

def load_pickle(path: Path):
    with path.open("rb") as f:
        return pickle.load(f)

def get_time_axis_ms(sim_data: Mapping, n_time: int) -> np.ndarray:
    if "t" not in sim_data:
        raise KeyError("simData does not contain 't'.")
    t = np.asarray(sim_data["t"], dtype=float).squeeze()
    if t.ndim != 1 or t.size < 2:
        raise ValueError("Invalid simData['t'] time axis.")
    if t.size == n_time:
        return t
    dt = float(np.median(np.diff(t)))
    return t[0] + np.arange(n_time, dtype=float) * dt

def load_population_lfps(npz_path: Path) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    with np.load(npz_path, allow_pickle=False) as z:
        for key in z.files:
            if key.startswith("LFP__"):
                pop = key.split("LFP__", 1)[1]
                arr = np.asarray(z[key], dtype=float)
                if arr.ndim != 2:
                    raise ValueError(f"{key} must be 2-D, got {arr.shape}")
                out[pop] = arr
    if not out:
        raise ValueError(f"No LFP__ arrays found in {npz_path}")
    return out

def merge_groups(pop_lfps: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
    shapes = {a.shape for a in pop_lfps.values()}
    if len(shapes) != 1:
        raise ValueError(f"Inconsistent population shapes: {sorted(shapes)}")
    template = next(iter(pop_lfps.values()))
    grouped: Dict[str, np.ndarray] = {}
    for group, pops in GROUPS.items():
        total = np.zeros_like(template, dtype=float)
        missing = []
        for pop in pops:
            if pop in pop_lfps:
                total += pop_lfps[pop]
            else:
                missing.append(pop)
        if missing:
            print(f"WARNING: {group} missing {missing}", file=sys.stderr)
        grouped[group] = total
    return grouped

def baseline_correct(signal: np.ndarray, time_ms: np.ndarray, stim: float, start: float, end: float) -> np.ndarray:
    rel = time_ms - stim
    mask = (rel >= start) & (rel < end)
    if not np.any(mask):
        raise ValueError(
            f"No baseline samples in [{start}, {end}) ms; "
            f"available {rel.min():.3f} to {rel.max():.3f} ms"
        )
    return signal - np.mean(signal[mask, :], axis=0, keepdims=True)

def compute_metric(
    signal: np.ndarray,
    time_ms: np.ndarray,
    stim: float,
    start: float,
    end: float,
    metric: str
) -> float:
    rel = time_ms - stim
    mask = (rel >= start) & (rel < end)

    if not np.any(mask):
        raise ValueError(
            f"No response samples in [{start}, {end}) ms; "
            f"available {rel.min():.3f} to {rel.max():.3f} ms"
        )

    x = signal[mask, :]

    if metric == "rms":
        return float(np.sqrt(np.mean(np.square(x))))

    if metric == "abs_integral":
        if np.count_nonzero(mask) < 2:
            return float(np.mean(np.abs(x)))
        dt_s = float(np.median(np.diff(time_ms[mask]))) / 1000.0
        return float(np.sum(np.abs(x)) * dt_s)

    if metric == "peak_abs":
        return float(np.max(np.abs(x)))

    raise ValueError(metric)

def sem(values: np.ndarray, axis: int = 0) -> np.ndarray:
    n = values.shape[axis]
    return (
        np.std(values, axis=axis, ddof=1) / np.sqrt(n)
        if n > 1
        else np.full(np.mean(values, axis=axis).shape, np.nan)
    )

def write_csv(
    path: Path,
    header: Sequence[str],
    rows: Iterable[Sequence[object]]
) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

def make_figure(
    means: np.ndarray,
    sems: np.ndarray,
    n_trials: int,
    args: argparse.Namespace,
) -> plt.Figure:
    """
    Build the final publication-style horizontal bar chart.
    """
    groups = GROUP_ORDER[::-1]
    display_means = means[::-1]
    display_sems = sems[::-1]
    colors = [GROUP_COLORS[group] for group in groups]

    fig, ax = plt.subplots(figsize=(10.5, 8.0))
    y_positions = np.arange(len(groups))

    ax.barh(
        y_positions,
        display_means,
        xerr=display_sems,
        color=colors,
        edgecolor="black",
        linewidth=0.6,
        capsize=2.5,
        error_kw={
            "elinewidth": 0.8,
            "capthick": 0.8,
        },
    )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(groups, fontsize=23)
    ax.set_xlabel("Percent contribution (mean ± SEM)", fontsize=22, labelpad=12)
    ax.set_ylabel("")

    ax.set_title(
        "Contribution to LFP",
        fontsize=25,
        fontweight="normal",
        pad=8,
    )

    ax.set_xlim(0, args.xmax)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.tick_params(axis="x", labelsize=20)
    ax.tick_params(axis="y", labelsize=23, length=0, pad=8)

    ax.xaxis.grid(
        True,
        linestyle=":",
        linewidth=0.5,
        alpha=0.15,
    )
    ax.set_axisbelow(True)

    fig.text(
        0.02,
        0.95,
        "B",
        fontsize=30,
        fontweight="bold",
        va="top",
        ha="left",
    )

    fig.subplots_adjust(
        left=0.28,
        right=0.98,
        bottom=0.16,
        top=0.90,
    )

    return fig

def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_percentages: List[np.ndarray] = []
    raw_metric_rows: List[List[object]] = []
    processed: List[int] = []

    for trial in args.trials:
        print(f"Processing peak_trial_{trial}")

        sim_path = args.data_root / f"peak_trial_{trial}" / "simData.pkl"
        npz_path = args.offline_root / f"peak_trial_{trial}" / "reconstructed_lfp_pops.npz"

        if not sim_path.is_file():
            print(f"SKIP missing {sim_path}", file=sys.stderr)
            continue

        if not npz_path.is_file():
            print(f"SKIP missing {npz_path}", file=sys.stderr)
            continue

        sim_data = load_pickle(sim_path)
        grouped = merge_groups(load_population_lfps(npz_path))

        n_time = next(iter(grouped.values())).shape[0]
        time_ms = get_time_axis_ms(sim_data, n_time)

        values = []

        for group in GROUP_ORDER:
            corrected = baseline_correct(
                grouped[group],
                time_ms,
                args.stim_onset_ms,
                args.baseline_start_ms,
                args.baseline_end_ms,
            )

            value = compute_metric(
                corrected,
                time_ms,
                args.stim_onset_ms,
                args.window_start_ms,
                args.window_end_ms,
                args.metric,
            )

            values.append(value)
            raw_metric_rows.append([trial, group, value])

        values = np.asarray(values, dtype=float)
        denom = float(np.sum(values))

        if not np.isfinite(denom) or denom <= 0:
            raise ValueError(f"Trial {trial}: invalid denominator {denom}")

        all_percentages.append(100.0 * values / denom)
        processed.append(trial)

    if not all_percentages:
        raise RuntimeError("No trials processed.")

    matrix = np.vstack(all_percentages)
    means = np.mean(matrix, axis=0)
    sems = sem(matrix, axis=0)

    write_csv(
        args.output_dir / "figure3_panel_B_trial_percentages_0_25ms.csv",
        ["trial", *GROUP_ORDER],
        [
            [trial, *[f"{v:.10g}" for v in row]]
            for trial, row in zip(processed, matrix)
        ],
    )

    write_csv(
        args.output_dir / "figure3_panel_B_summary_0_25ms.csv",
        ["population", "mean_percent", "sem_percent", "n_trials"],
        [
            [g, f"{m:.10g}", f"{s:.10g}", len(processed)]
            for g, m, s in zip(GROUP_ORDER, means, sems)
        ],
    )

    raw_metric_path = (
        args.output_dir
        / "figure3_panel_B_trial_raw_after_baseline_0_25ms.csv"
    )

    write_csv(
        raw_metric_path,
        [
            "trial",
            "population",
            "baseline_corrected_response_metric",
        ],
        raw_metric_rows,
    )

    settings_path = (
        args.output_dir
        / "figure3_panel_B_settings_0_25ms.txt"
    )

    settings_path.write_text(
        "\n".join(
            [
                f"processed_trials={processed}",
                f"n_trials={len(processed)}",
                f"stim_onset_ms={args.stim_onset_ms}",
                (
                    "baseline_window_relative_ms="
                    f"[{args.baseline_start_ms}, "
                    f"{args.baseline_end_ms})"
                ),
                (
                    "response_window_relative_ms="
                    f"[{args.window_start_ms}, "
                    f"{args.window_end_ms})"
                ),
                f"metric={args.metric}",
                "aggregation=metric across response time x all LFP contacts",
                "normalization=within trial; percentages sum to 100",
                "baseline_correction=performed before response metric",
            ]
        )
        + "\n"
    )

    print("\nAUDIT:")
    print(
        f"  baseline=[{args.baseline_start_ms:g}, "
        f"{args.baseline_end_ms:g}) ms; "
        f"response=[{args.window_start_ms:g}, "
        f"{args.window_end_ms:g}) ms"
    )

    print(
        "  LFP contribution metric is computed "
        "AFTER contact-wise baseline correction."
    )

    fig = make_figure(
        means,
        sems,
        len(processed),
        args,
    )

    png = (
        args.output_dir
        / "figure3_panel_B_LFP_0_25ms.png"
    )

    pdf = (
        args.output_dir
        / "figure3_panel_B_LFP_0_25ms.pdf"
    )

    svg = (
        args.output_dir
        / "figure3_panel_B_LFP_0_25ms.svg"
    )

    fig.savefig(
        png,
        dpi=600,
        bbox_inches="tight",
        facecolor="white",
    )

    fig.savefig(
        pdf,
        bbox_inches="tight",
        facecolor="white",
    )

    fig.savefig(
        svg,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print("\nSummary:")

    for g, m, s in zip(
        GROUP_ORDER,
        means,
        sems,
    ):
        print(
            f"{g:12s} "
            f"{m:8.3f} ± "
            f"{s:7.3f} %"
        )

    print("\nSaved:")

    for p in (
        png,
        pdf,
        svg,
        raw_metric_path,
        settings_path,
    ):
        print(f"  {p}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(
            f"\nERROR: {exc}",
            file=sys.stderr,
        )
        raise