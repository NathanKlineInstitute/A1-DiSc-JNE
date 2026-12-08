#!/usr/bin/env python3
"""Figure 3C — FINAL PAPER VERSION.

Population-specific CSD contributions under Peak thalamic drive.
CSD is calculated from grouped population LFPs after sorting recording
contacts along cortical depth. Each CSD depth is baseline corrected over
-50 to 0 ms. RMS is then calculated across all depths and samples in the
half-open response interval [0, 25) ms, normalized within each realization,
and summarized as mean ± SEM across 25 independent realizations.
"""
from __future__ import annotations

import argparse
import csv
import pickle
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


VALID_PEAK_TRIALS = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
    11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
    21, 23, 24, 25, 26,
]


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
    "NGF": (
        "NGF1", "NGF2", "NGF3", "NGF4",
        "NGF5A", "NGF5B", "NGF6",
    ),
}


GROUP_ORDER = list(GROUPS.keys())


GROUP_COLORS = {
    "L2/3 IT": "#8E63C7",
    "L4 SS": "#4F7DD4",
    "L4 IT": "#6B9BE8",
    "L5 IT": "#E5484D",
    "L5 PT": "#B83232",
    "L6 CT": "#4AA564",
    "PV": "#F28E2B",
    "SST": "#F4C542",
    "VIP": "#E377C2",
    "NGF": "#BDBDBD",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Figure 3C population-specific CSD contributions."
    )

    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("/home/aland/data"),
        help="Directory containing peak_trial_<N> folders.",
    )

    parser.add_argument(
        "--offline-root",
        type=Path,
        default=Path("/home/gozde/DISC/figure3_outputs/offline_lfp"),
        help="Directory containing reconstructed population-LFP NPZ files.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/home/gozde/DISC/figure3_outputs/FINAL_PAPER/C_CSD"),
        help="Directory for Figure 3C outputs.",
    )

    parser.add_argument(
        "--stim-onset-ms",
        type=float,
        default=3000.0,
        help="Absolute stimulus onset in the stored time axis.",
    )

    parser.add_argument(
        "--baseline-start-ms",
        type=float,
        default=-50.0,
        help="Baseline-window start relative to stimulus onset.",
    )

    parser.add_argument(
        "--baseline-end-ms",
        type=float,
        default=0.0,
        help="Baseline-window end relative to stimulus onset.",
    )

    parser.add_argument(
        "--window-start-ms",
        type=float,
        default=0.0,
        help="Response-window start relative to stimulus onset.",
    )

    parser.add_argument(
        "--window-end-ms",
        type=float,
        default=25.0,
        help="Response-window end relative to stimulus onset.",
    )

    parser.add_argument(
        "--metric",
        choices=("rms", "abs_integral", "peak_abs"),
        default="rms",
        help="Contribution metric applied to population-specific CSD.",
    )

    parser.add_argument(
        "--trials",
        type=int,
        nargs="*",
        default=VALID_PEAK_TRIALS,
        help="Peak trial numbers to process.",
    )

    parser.add_argument(
        "--xmax",
        type=float,
        default=65.0,
        help="Maximum x-axis percentage.",
    )

    parser.add_argument(
        "--depth-axis",
        choices=("auto", "x", "y", "z"),
        default="auto",
        help="Coordinate used as electrode depth. Default: infer automatically.",
    )

    return parser.parse_args()


def load_pickle(path: Path):
    with path.open("rb") as handle:
        return pickle.load(handle)


def get_config_value(config, name: str):
    if isinstance(config, Mapping):
        return config.get(name)
    return getattr(config, name, None)


def get_time_axis_ms(sim_data: Mapping, n_time: int) -> np.ndarray:
    if "t" not in sim_data:
        raise KeyError("simData does not contain a 't' time vector.")

    time = np.asarray(sim_data["t"], dtype=float).squeeze()

    if time.ndim != 1 or time.size < 2:
        raise ValueError("simData['t'] is not a valid one-dimensional time axis.")

    if time.size == n_time:
        return time

    dt = float(np.median(np.diff(time)))
    return time[0] + np.arange(n_time, dtype=float) * dt


def load_population_lfps(npz_path: Path) -> Dict[str, np.ndarray]:
    result: Dict[str, np.ndarray] = {}

    with np.load(npz_path, allow_pickle=False) as npz_file:
        for key in npz_file.files:
            if not key.startswith("LFP__"):
                continue

            population = key.split("LFP__", 1)[1]
            array = np.asarray(npz_file[key], dtype=float)

            if array.ndim != 2:
                raise ValueError(
                    f"{npz_path}: {key} must be 2-D [time, electrode], "
                    f"but has shape {array.shape}."
                )

            result[population] = array

    if not result:
        raise ValueError(
            f"No population-specific LFP arrays were found in {npz_path}."
        )

    return result


def merge_population_groups(
    population_lfps: Mapping[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    shapes = {array.shape for array in population_lfps.values()}

    if len(shapes) != 1:
        raise ValueError(
            f"Population LFP arrays have inconsistent shapes: {sorted(shapes)}"
        )

    template = next(iter(population_lfps.values()))
    grouped: Dict[str, np.ndarray] = {}
    assigned = set()

    for group_name, native_populations in GROUPS.items():
        group_signal = np.zeros_like(template, dtype=float)
        missing = []

        for population in native_populations:
            if population in population_lfps:
                group_signal += population_lfps[population]
                assigned.add(population)
            else:
                missing.append(population)

        if missing:
            print(
                f"WARNING: {group_name} is missing populations: {missing}",
                file=sys.stderr,
            )

        grouped[group_name] = group_signal

    excluded = sorted(set(population_lfps) - assigned)

    if excluded:
        print(
            "NOTE: populations excluded from Figure 3C grouping: "
            + ", ".join(excluded),
            file=sys.stderr,
        )

    return grouped


def get_electrode_depths(
    sim_config,
    n_electrodes: int,
    depth_axis: str,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """
    Return sorted electrode depths, sorting indices, and selected axis label.
    """
    record_lfp = get_config_value(sim_config, "recordLFP")

    if record_lfp is None:
        raise KeyError("simConfig does not contain recordLFP electrode positions.")

    positions = np.asarray(record_lfp, dtype=float)

    if positions.ndim != 2 or positions.shape[0] != n_electrodes:
        raise ValueError(
            "recordLFP must have shape [n_electrodes, n_coordinates]. "
            f"Received {positions.shape}; expected first dimension {n_electrodes}."
        )

    if positions.shape[1] < 1:
        raise ValueError("recordLFP contains no coordinate dimensions.")

    axis_names = ["x", "y", "z"][: positions.shape[1]]

    if depth_axis == "auto":
        coordinate_ranges = np.ptp(positions, axis=0)
        axis_index = int(np.argmax(coordinate_ranges))
        selected_axis = axis_names[axis_index]
    else:
        if depth_axis not in axis_names:
            raise ValueError(
                f"Requested depth axis '{depth_axis}' is unavailable. "
                f"Available axes: {axis_names}"
            )
        axis_index = axis_names.index(depth_axis)
        selected_axis = depth_axis

    depths = positions[:, axis_index]
    sort_indices = np.argsort(depths)
    sorted_depths = depths[sort_indices]

    if np.any(np.diff(sorted_depths) <= 0):
        raise ValueError(
            f"Electrode depths along {selected_axis} are not strictly increasing "
            "after sorting. Duplicate electrode depths prevent CSD calculation."
        )

    return sorted_depths, sort_indices, selected_axis


def lfp_to_csd(
    lfp: np.ndarray,
    sorted_depths: np.ndarray,
    sort_indices: np.ndarray,
) -> np.ndarray:
    """
    Compute one-dimensional CSD as -d2(LFP)/d(depth)^2.

    Input LFP shape: [time, electrode]
    Output CSD shape: [time, electrode]
    """
    if lfp.ndim != 2:
        raise ValueError(f"LFP must be 2-D, received shape {lfp.shape}.")

    if lfp.shape[1] != sorted_depths.size:
        raise ValueError(
            f"LFP has {lfp.shape[1]} electrodes but depth vector has "
            f"{sorted_depths.size} entries."
        )

    sorted_lfp = lfp[:, sort_indices]

    first_derivative = np.gradient(
        sorted_lfp,
        sorted_depths,
        axis=1,
        edge_order=2,
    )

    second_derivative = np.gradient(
        first_derivative,
        sorted_depths,
        axis=1,
        edge_order=2,
    )

    return -second_derivative


def baseline_correct(
    signal: np.ndarray,
    time_ms: np.ndarray,
    stim_onset_ms: float,
    baseline_start_ms: float,
    baseline_end_ms: float,
) -> np.ndarray:
    relative_time = time_ms - stim_onset_ms

    baseline_mask = (
        (relative_time >= baseline_start_ms)
        & (relative_time < baseline_end_ms)
    )

    if not np.any(baseline_mask):
        raise ValueError(
            "No samples were found in the requested baseline window "
            f"[{baseline_start_ms}, {baseline_end_ms}) ms. "
            f"Available relative time range: "
            f"{relative_time.min():.3f} to {relative_time.max():.3f} ms."
        )

    baseline_mean = np.mean(
        signal[baseline_mask, :],
        axis=0,
        keepdims=True,
    )

    return signal - baseline_mean


def compute_metric(
    signal: np.ndarray,
    time_ms: np.ndarray,
    stim_onset_ms: float,
    window_start_ms: float,
    window_end_ms: float,
    metric: str,
) -> float:
    relative_time = time_ms - stim_onset_ms

    response_mask = (
        (relative_time >= window_start_ms)
        & (relative_time < window_end_ms)
    )

    if not np.any(response_mask):
        raise ValueError(
            "No samples were found in the requested response window "
            f"[{window_start_ms}, {window_end_ms}) ms. "
            f"Available relative time range: "
            f"{relative_time.min():.3f} to {relative_time.max():.3f} ms."
        )

    response = signal[response_mask, :]

    if metric == "rms":
        return float(np.sqrt(np.mean(np.square(response))))

    if metric == "abs_integral":
        if np.count_nonzero(response_mask) < 2:
            return float(np.mean(np.abs(response)))

        dt_seconds = (
            float(np.median(np.diff(time_ms[response_mask]))) / 1000.0
        )

        return float(np.sum(np.abs(response)) * dt_seconds)

    if metric == "peak_abs":
        return float(np.max(np.abs(response)))

    raise ValueError(f"Unknown metric: {metric}")


def calculate_sem(values: np.ndarray, axis: int = 0) -> np.ndarray:
    n = values.shape[axis]

    if n < 2:
        shape = np.mean(values, axis=axis).shape
        return np.full(shape, np.nan)

    return np.std(values, axis=axis, ddof=1) / np.sqrt(n)


def write_csv(
    path: Path,
    header: Sequence[str],
    rows: Iterable[Sequence[object]],
) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def make_figure(
    means: np.ndarray,
    sems: np.ndarray,
    args: argparse.Namespace,
) -> plt.Figure:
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
        "Contribution to CSD",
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
        "C",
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

    trial_percentages: List[np.ndarray] = []
    trial_raw_metrics: List[List[object]] = []
    processed_trials: List[int] = []
    selected_depth_axis: str | None = None
    depth_min: float | None = None
    depth_max: float | None = None

    for trial_number in args.trials:
        print(f"Processing peak_trial_{trial_number}")

        trial_directory = args.data_root / f"peak_trial_{trial_number}"
        sim_data_path = trial_directory / "simData.pkl"
        sim_config_path = trial_directory / "simConfig.pkl"

        reconstructed_path = (
            args.offline_root
            / f"peak_trial_{trial_number}"
            / "reconstructed_lfp_pops.npz"
        )

        if not sim_data_path.is_file():
            print(f"SKIP: missing {sim_data_path}", file=sys.stderr)
            continue

        if not sim_config_path.is_file():
            print(f"SKIP: missing {sim_config_path}", file=sys.stderr)
            continue

        if not reconstructed_path.is_file():
            print(f"SKIP: missing {reconstructed_path}", file=sys.stderr)
            continue

        sim_data = load_pickle(sim_data_path)
        sim_config = load_pickle(sim_config_path)
        population_lfps = load_population_lfps(reconstructed_path)
        grouped_lfps = merge_population_groups(population_lfps)

        template = next(iter(grouped_lfps.values()))
        n_time, n_electrodes = template.shape

        time_ms = get_time_axis_ms(sim_data, n_time)

        sorted_depths, sort_indices, axis_name = get_electrode_depths(
            sim_config=sim_config,
            n_electrodes=n_electrodes,
            depth_axis=args.depth_axis,
        )

        if selected_depth_axis is None:
            selected_depth_axis = axis_name
            depth_min = float(sorted_depths.min())
            depth_max = float(sorted_depths.max())
            print(
                f"Using electrode depth axis: {selected_depth_axis}; "
                f"range={depth_min:g} to {depth_max:g}"
            )
        elif axis_name != selected_depth_axis:
            raise ValueError(
                f"Depth-axis inference changed across trials: "
                f"{selected_depth_axis} versus {axis_name}."
            )

        metric_values = []

        for group_name in GROUP_ORDER:
            population_csd = lfp_to_csd(
                lfp=grouped_lfps[group_name],
                sorted_depths=sorted_depths,
                sort_indices=sort_indices,
            )

            corrected_csd = baseline_correct(
                signal=population_csd,
                time_ms=time_ms,
                stim_onset_ms=args.stim_onset_ms,
                baseline_start_ms=args.baseline_start_ms,
                baseline_end_ms=args.baseline_end_ms,
            )

            contribution_value = compute_metric(
                signal=corrected_csd,
                time_ms=time_ms,
                stim_onset_ms=args.stim_onset_ms,
                window_start_ms=args.window_start_ms,
                window_end_ms=args.window_end_ms,
                metric=args.metric,
            )

            metric_values.append(contribution_value)
            trial_raw_metrics.append(
                [trial_number, group_name, contribution_value]
            )

        metric_values_array = np.asarray(metric_values, dtype=float)
        denominator = float(np.sum(metric_values_array))

        if not np.isfinite(denominator) or denominator <= 0:
            raise ValueError(
                f"Trial {trial_number} produced an invalid normalization "
                f"denominator: {denominator}"
            )

        percentages = 100.0 * metric_values_array / denominator

        trial_percentages.append(percentages)
        processed_trials.append(trial_number)

    if not trial_percentages:
        raise RuntimeError("No trials were successfully processed.")

    percentages_matrix = np.vstack(trial_percentages)
    means = np.mean(percentages_matrix, axis=0)
    sems = calculate_sem(percentages_matrix, axis=0)

    trial_csv_path = (
        args.output_dir / "figure3_panel_C_trial_percentages_0_25ms.csv"
    )

    write_csv(
        trial_csv_path,
        ["trial", *GROUP_ORDER],
        [
            [
                trial_number,
                *[f"{value:.10g}" for value in trial_values],
            ]
            for trial_number, trial_values in zip(
                processed_trials,
                percentages_matrix,
            )
        ],
    )

    raw_metric_csv_path = (
        args.output_dir / "figure3_panel_C_trial_raw_after_baseline_0_25ms.csv"
    )

    write_csv(
        raw_metric_csv_path,
        ["trial", "population", "baseline_corrected_csd_rms"],
        trial_raw_metrics,
    )

    summary_csv_path = (
        args.output_dir / "figure3_panel_C_summary_0_25ms.csv"
    )

    write_csv(
        summary_csv_path,
        [
            "population",
            "mean_percent",
            "sem_percent",
            "n_trials",
        ],
        [
            [
                group_name,
                f"{mean_value:.10g}",
                f"{sem_value:.10g}",
                len(processed_trials),
            ]
            for group_name, mean_value, sem_value in zip(
                GROUP_ORDER,
                means,
                sems,
            )
        ],
    )

    figure = make_figure(
        means=means,
        sems=sems,
        args=args,
    )

    png_path = (
        args.output_dir
        / "figure3_panel_C_CSD_0_25ms.png"
    )

    pdf_path = (
        args.output_dir
        / "figure3_panel_C_CSD_0_25ms.pdf"
    )

    svg_path = (
        args.output_dir
        / "figure3_panel_C_CSD_0_25ms.svg"
    )

    figure.savefig(
        png_path,
        dpi=600,
        bbox_inches="tight",
        facecolor="white",
    )

    figure.savefig(
        pdf_path,
        bbox_inches="tight",
        facecolor="white",
    )

    figure.savefig(
        svg_path,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(figure)

    settings_path = (
        args.output_dir / "figure3_panel_C_settings_0_25ms.txt"
    )

    settings_path.write_text(
        "\n".join(
            [
                f"processed_trials={processed_trials}",
                f"n_trials={len(processed_trials)}",
                f"stim_onset_ms={args.stim_onset_ms}",
                (
                    "baseline_window_ms="
                    f"[{args.baseline_start_ms}, "
                    f"{args.baseline_end_ms})"
                ),
                (
                    "response_window_ms="
                    f"[{args.window_start_ms}, "
                    f"{args.window_end_ms})"
                ),
                f"metric={args.metric}",
                f"depth_axis={selected_depth_axis}",
                f"depth_range=[{depth_min}, {depth_max}]",
                "csd_definition=-d2V/ddepth2",
                "baseline_correction=performed at each depth before response RMS",
                "response_endpoint_convention=half-open [start,end)",
                f"group_order={GROUP_ORDER}",
                f"xmax={args.xmax}",
            ]
        )
        + "\n"
    )

    print("\nSummary:")

    for group_name, mean_value, sem_value in zip(
        GROUP_ORDER,
        means,
        sems,
    ):
        print(
            f"{group_name:12s} "
            f"{mean_value:8.3f} ± {sem_value:7.3f} %"
        )

    print("\nSaved:")

    for output_path in (
        png_path,
        pdf_path,
        svg_path,
        trial_csv_path,
        raw_metric_csv_path,
        summary_csv_path,
        settings_path,
    ):
        print(f"  {output_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        raise