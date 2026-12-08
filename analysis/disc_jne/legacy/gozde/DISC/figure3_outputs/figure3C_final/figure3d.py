#!/usr/bin/env python3
"""Figure 3D — FINAL PAPER VERSION.

Population-specific MUA-envelope contributions under Peak thalamic drive.

Native population LFPs are summed within each displayed population class
BEFORE the nonlinear envelope operation. Each grouped extracellular LFP is
high-pass filtered at 300 Hz using a fourth-order zero-phase Butterworth
filter, full-wave rectified, Gaussian smoothed (sigma=1 ms), baseline
corrected independently at each recording contact over -50 to 0 ms, and
negative values are clipped to zero. The response metric is the mean envelope
across recording contacts and samples in [0, 25) ms. Values are normalized to
100% within each realization and reported as mean ± SEM over 25 realizations.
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
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt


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

NON_POPULATION_KEYS = {
    "t", "time", "times", "dt", "fs", "sampling_rate",
    "electrode_positions", "electrode_pos", "coords",
    "population_names", "pop_names", "pops", "lfp_pops",
    "total_lfp", "lfp_total", "LFP",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate Figure 3D from reconstructed population-specific LFPs."
        )
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("/home/aland/data"),
        help="Directory containing peak_trial_<N> folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "/home/gozde/DISC/figure3_outputs/FINAL_PAPER/D_MUA"
        ),
        help="Output directory.",
    )
    parser.add_argument(
        "--reconstruction-name",
        default="reconstructed_lfp_pops.npz",
        help="Population-LFP reconstruction filename inside each trial folder.",
    )
    parser.add_argument(
        "--reconstruction-root",
        type=Path,
        default=Path("/home/gozde/DISC/reconstructed_population_lfp"),
        help=(
            "Root containing peak_trial_<N>/reconstructed_lfp_pops.npz. "
            "Default preserves the validated Figure 3D reconstruction source."
        ),
    )
    parser.add_argument(
        "--stim-onset-ms",
        type=float,
        default=3000.0,
    )
    parser.add_argument(
        "--window-start-ms",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--window-end-ms",
        type=float,
        default=25.0,
    )
    parser.add_argument(
        "--baseline-start-ms",
        type=float,
        default=-50.0,
    )
    parser.add_argument(
        "--baseline-end-ms",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--highpass-hz",
        type=float,
        default=300.0,
    )
    parser.add_argument(
        "--filter-order",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--smooth-sigma-ms",
        type=float,
        default=1.0,
        help=(
            "Gaussian smoothing sigma. sigma=1 ms gives an effective "
            "approximately 5-6 ms smoothing window."
        ),
    )
    parser.add_argument(
        "--sampling-rate",
        type=float,
        default=10000.0,
        help="Fallback sampling rate if no usable time vector exists.",
    )
    parser.add_argument(
        "--metric",
        choices=("mean_envelope", "rms_envelope"),
        default="mean_envelope",
    )
    parser.add_argument(
        "--no-baseline-correction",
        action="store_true",
    )
    parser.add_argument(
        "--no-clip-at-zero",
        action="store_true",
    )
    parser.add_argument(
        "--trials",
        type=int,
        nargs="*",
        default=VALID_PEAK_TRIALS,
    )
    parser.add_argument(
        "--xmax",
        type=float,
        default=65.0,
    )
    return parser.parse_args()


def load_pickle(path: Path):
    with path.open("rb") as handle:
        return pickle.load(handle)


def unwrap_object(value):
    array = np.asarray(value)
    if array.dtype == object and array.size == 1:
        try:
            return array.item()
        except ValueError:
            pass
    return value


def extract_time_from_npz(npz) -> np.ndarray | None:
    for key in ("t", "time", "times"):
        if key in npz.files:
            value = np.asarray(npz[key], dtype=float).squeeze()
            if value.ndim == 1 and value.size > 1:
                return value
    return None


def extract_time_from_simdata(trial_dir: Path) -> np.ndarray | None:
    sim_path = trial_dir / "simData.pkl"
    if not sim_path.is_file():
        return None

    sim_data = load_pickle(sim_path)
    for key in ("t", "time", "times"):
        if key in sim_data:
            value = np.asarray(sim_data[key], dtype=float).squeeze()
            if value.ndim == 1 and value.size > 1:
                return value
    return None


def coerce_lfp_shape(
    array: np.ndarray,
    n_time: int | None,
    population: str,
) -> np.ndarray:
    arr = np.asarray(array, dtype=float)
    arr = np.squeeze(arr)

    if arr.ndim == 1:
        arr = arr[:, None]

    if arr.ndim != 2:
        raise ValueError(
            f"Population {population}: expected 1D or 2D LFP array, "
            f"found shape {arr.shape}."
        )

    if n_time is not None:
        if arr.shape[0] == n_time:
            return arr
        if arr.shape[1] == n_time:
            return arr.T
        raise ValueError(
            f"Population {population}: neither axis matches time length "
            f"{n_time}; array shape is {arr.shape}."
        )

    # Electrode count is normally much smaller than time-sample count.
    if arr.shape[0] < arr.shape[1]:
        arr = arr.T
    return arr


def extract_population_lfps(
    npz,
    n_time: int | None,
) -> Dict[str, np.ndarray]:
    """
    Supports:
      1. one NPZ key per population
      2. object dictionary under lfp_pops
      3. stacked lfp_pops plus population_names/pop_names/pops
    """
    populations: Dict[str, np.ndarray] = {}

    if "lfp_pops" in npz.files:
        raw = unwrap_object(npz["lfp_pops"])

        if isinstance(raw, Mapping):
            for name, values in raw.items():
                populations[str(name)] = coerce_lfp_shape(
                    values, n_time, str(name)
                )
            return populations

        names = None
        for name_key in ("population_names", "pop_names", "pops"):
            if name_key in npz.files:
                names = [
                    str(item)
                    for item in np.asarray(npz[name_key]).squeeze().tolist()
                ]
                break

        stacked = np.asarray(raw)
        if names is not None and stacked.ndim == 3:
            if stacked.shape[0] == len(names):
                for index, name in enumerate(names):
                    populations[name] = coerce_lfp_shape(
                        stacked[index], n_time, name
                    )
                return populations
            if stacked.shape[-1] == len(names):
                for index, name in enumerate(names):
                    populations[name] = coerce_lfp_shape(
                        stacked[..., index], n_time, name
                    )
                return populations

    known_native_pops = {
        pop
        for native_names in GROUPS.values()
        for pop in native_names
    }

    for key in npz.files:
        if key in NON_POPULATION_KEYS:
            continue

        value = unwrap_object(npz[key])
        if isinstance(value, Mapping):
            continue

        arr = np.asarray(value)
        if arr.dtype == object or arr.ndim not in (1, 2):
            continue

        native_name = key[5:] if key.startswith("LFP__") else key

        if native_name in known_native_pops:
            populations[native_name] = coerce_lfp_shape(
                arr, n_time, native_name
            )

    if populations:
        return populations

    raise ValueError(
        "Could not identify population LFP arrays in the NPZ file. "
        f"Available keys: {npz.files}"
    )


def infer_sampling_rate(
    time_ms: np.ndarray | None,
    fallback_hz: float,
) -> float:
    if time_ms is None:
        return float(fallback_hz)

    differences = np.diff(time_ms)
    differences = differences[
        np.isfinite(differences) & (differences > 0)
    ]
    if differences.size == 0:
        return float(fallback_hz)

    dt_ms = float(np.median(differences))
    return 1000.0 / dt_ms


def make_time_vector(
    n_time: int,
    sampling_rate: float,
    stim_onset_ms: float,
    provided_time: np.ndarray | None,
) -> np.ndarray:
    if provided_time is not None:
        if provided_time.size != n_time:
            raise ValueError(
                f"Time vector has {provided_time.size} samples, but LFP has "
                f"{n_time} time samples."
            )
        return provided_time

    # Fallback assumes stored trace begins 100 ms before stimulation.
    start_ms = stim_onset_ms - 100.0
    return start_ms + np.arange(n_time) * (1000.0 / sampling_rate)


def highpass_rectify_smooth(
    lfp: np.ndarray,
    sampling_rate: float,
    highpass_hz: float,
    filter_order: int,
    smooth_sigma_ms: float,
) -> np.ndarray:
    nyquist = 0.5 * sampling_rate
    if not 0 < highpass_hz < nyquist:
        raise ValueError(
            f"High-pass cutoff {highpass_hz} Hz must be between 0 and "
            f"Nyquist ({nyquist} Hz)."
        )

    sos = butter(
        filter_order,
        highpass_hz / nyquist,
        btype="highpass",
        output="sos",
    )

    filtered = sosfiltfilt(sos, lfp, axis=0)
    rectified = np.abs(filtered)

    sigma_samples = smooth_sigma_ms * sampling_rate / 1000.0
    if sigma_samples > 0:
        rectified = gaussian_filter1d(
            rectified,
            sigma=sigma_samples,
            axis=0,
            mode="nearest",
            truncate=3.0,
        )
    return rectified


def combine_native_populations(
    population_lfps: Mapping[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    grouped: Dict[str, np.ndarray] = {}

    for group_name, native_names in GROUPS.items():
        available = [
            population_lfps[name]
            for name in native_names
            if name in population_lfps
        ]

        missing = [name for name in native_names if name not in population_lfps]
        if missing:
            print(
                f"  Warning: {group_name} missing native populations: {missing}",
                file=sys.stderr,
            )

        if not available:
            raise ValueError(
                f"No reconstructed LFP arrays were found for group {group_name}."
            )

        reference_shape = available[0].shape
        for array in available[1:]:
            if array.shape != reference_shape:
                raise ValueError(
                    f"Shape mismatch within {group_name}: "
                    f"{reference_shape} versus {array.shape}."
                )

        # LFP is linear, so native-population LFPs are summed before the
        # nonlinear MUA-envelope operation.
        grouped[group_name] = np.sum(np.stack(available, axis=0), axis=0)

    return grouped


def interval_mask(
    time_ms: np.ndarray,
    start_ms: float,
    end_ms: float,
    label: str,
) -> np.ndarray:
    mask = (time_ms >= start_ms) & (time_ms < end_ms)
    if not np.any(mask):
        raise ValueError(
            f"No samples found for {label} {start_ms:g}-{end_ms:g} ms. "
            f"Available time range: {time_ms.min():g}-{time_ms.max():g} ms."
        )
    return mask


def group_mua_values(
    grouped_lfps: Mapping[str, np.ndarray],
    time_ms: np.ndarray,
    sampling_rate: float,
    args: argparse.Namespace,
) -> np.ndarray:
    response_start = args.stim_onset_ms + args.window_start_ms
    response_end = args.stim_onset_ms + args.window_end_ms
    baseline_start = args.stim_onset_ms + args.baseline_start_ms
    baseline_end = args.stim_onset_ms + args.baseline_end_ms

    response_mask = interval_mask(
        time_ms, response_start, response_end, "response window"
    )

    baseline_mask = None
    if not args.no_baseline_correction:
        baseline_mask = interval_mask(
            time_ms, baseline_start, baseline_end, "baseline window"
        )

    values: List[float] = []

    for group_name in GROUP_ORDER:
        envelope = highpass_rectify_smooth(
            grouped_lfps[group_name],
            sampling_rate=sampling_rate,
            highpass_hz=args.highpass_hz,
            filter_order=args.filter_order,
            smooth_sigma_ms=args.smooth_sigma_ms,
        )

        if baseline_mask is not None:
            baseline_per_channel = np.mean(
                envelope[baseline_mask, :],
                axis=0,
                keepdims=True,
            )
            envelope = envelope - baseline_per_channel

        if not args.no_clip_at_zero:
            envelope = np.maximum(envelope, 0.0)

        response = envelope[response_mask, :]

        if args.metric == "mean_envelope":
            value = float(np.mean(response))
        elif args.metric == "rms_envelope":
            value = float(np.sqrt(np.mean(response ** 2)))
        else:
            raise ValueError(f"Unknown metric: {args.metric}")

        values.append(value)

    return np.asarray(values, dtype=float)


def calculate_sem(values: np.ndarray, axis: int = 0) -> np.ndarray:
    n = values.shape[axis]
    if n < 2:
        return np.full(np.mean(values, axis=axis).shape, np.nan)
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
        error_kw={"elinewidth": 0.8, "capthick": 0.8},
    )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(groups, fontsize=23)
    ax.set_xlabel("Percent contribution (mean ± SEM)", fontsize=22, labelpad=12)
    ax.set_title("Contribution to MUA", fontsize=25, pad=12)
    ax.set_xlim(0, args.xmax)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", labelsize=20)
    ax.tick_params(axis="y", labelsize=23, length=0, pad=8)
    ax.xaxis.grid(True, linestyle=":", linewidth=0.5, alpha=0.15)
    ax.set_axisbelow(True)

    fig.text(
        0.02, 0.95, "D",
        fontsize=30, fontweight="bold",
        va="top", ha="left",
    )

    fig.subplots_adjust(
        left=0.28, right=0.98, bottom=0.16, top=0.90
    )
    return fig


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    processed_trials: List[int] = []
    trial_raw_values: List[np.ndarray] = []
    trial_percentages: List[np.ndarray] = []
    sampling_rates: List[float] = []

    for trial_number in args.trials:
        print(f"Processing peak_trial_{trial_number}")

        trial_dir = args.data_root / f"peak_trial_{trial_number}"
        reconstruction_path = (
            args.reconstruction_root
            / f"peak_trial_{trial_number}"
            / args.reconstruction_name
        )

        if not reconstruction_path.is_file():
            print(f"SKIP: missing {reconstruction_path}", file=sys.stderr)
            continue

        with np.load(
            reconstruction_path,
            allow_pickle=True,
        ) as npz:
            time_ms = extract_time_from_npz(npz)
            if time_ms is None:
                time_ms = extract_time_from_simdata(trial_dir)

            n_time_hint = None if time_ms is None else int(time_ms.size)
            population_lfps = extract_population_lfps(npz, n_time_hint)

        grouped_lfps = combine_native_populations(population_lfps)
        first_shape = grouped_lfps[GROUP_ORDER[0]].shape
        n_time = first_shape[0]

        sampling_rate = infer_sampling_rate(
            time_ms,
            fallback_hz=args.sampling_rate,
        )
        sampling_rates.append(sampling_rate)

        time_ms = make_time_vector(
            n_time=n_time,
            sampling_rate=sampling_rate,
            stim_onset_ms=args.stim_onset_ms,
            provided_time=time_ms,
        )

        raw_values = group_mua_values(
            grouped_lfps=grouped_lfps,
            time_ms=time_ms,
            sampling_rate=sampling_rate,
            args=args,
        )

        denominator = float(np.sum(raw_values))
        if not np.isfinite(denominator) or denominator <= 0:
            raise ValueError(
                f"Trial {trial_number} produced no positive MUA-envelope "
                "magnitude in the selected response window."
            )

        percentages = 100.0 * raw_values / denominator

        processed_trials.append(trial_number)
        trial_raw_values.append(raw_values)
        trial_percentages.append(percentages)

        print(
            f"  fs={sampling_rate:.3f} Hz, "
            f"samples={n_time}, channels={first_shape[1]}, "
            f"sum={percentages.sum():.6f}%"
        )

    if not processed_trials:
        raise RuntimeError("No trials were successfully processed.")

    raw_matrix = np.vstack(trial_raw_values)
    percent_matrix = np.vstack(trial_percentages)
    means = np.mean(percent_matrix, axis=0)
    sems = calculate_sem(percent_matrix, axis=0)

    trial_percent_path = (
        args.output_dir / "figure3_panel_D_trial_percentages_0_25ms.csv"
    )
    write_csv(
        trial_percent_path,
        ["trial", *GROUP_ORDER],
        [
            [trial, *[f"{value:.10g}" for value in row]]
            for trial, row in zip(processed_trials, percent_matrix)
        ],
    )

    raw_path = (
        args.output_dir / "figure3_panel_D_trial_raw_mua_envelope_0_25ms.csv"
    )
    write_csv(
        raw_path,
        ["trial", *GROUP_ORDER],
        [
            [trial, *[f"{value:.10g}" for value in row]]
            for trial, row in zip(processed_trials, raw_matrix)
        ],
    )

    summary_path = (
        args.output_dir / "figure3_panel_D_summary_0_25ms.csv"
    )
    write_csv(
        summary_path,
        [
            "population",
            "mean_percent",
            "sem_percent",
            "n_trials",
            "metric",
        ],
        [
            [
                group,
                f"{mean:.10g}",
                f"{sem:.10g}",
                len(processed_trials),
                args.metric,
            ]
            for group, mean, sem in zip(GROUP_ORDER, means, sems)
        ],
    )

    figure = make_figure(means, sems, args)

    png_path = (
        args.output_dir
        / "figure3_panel_D_MUA_0_25ms.png"
    )
    pdf_path = (
        args.output_dir
        / "figure3_panel_D_MUA_0_25ms.pdf"
    )
    svg_path = (
        args.output_dir
        / "figure3_panel_D_MUA_0_25ms.svg"
    )

    figure.savefig(
        png_path, dpi=600, bbox_inches="tight", facecolor="white"
    )
    figure.savefig(
        pdf_path, bbox_inches="tight", facecolor="white"
    )
    figure.savefig(
        svg_path, bbox_inches="tight", facecolor="white"
    )
    plt.close(figure)

    settings_path = (
        args.output_dir / "figure3_panel_D_settings_0_25ms.txt"
    )
    settings_path.write_text(
        "\n".join(
            [
                f"processed_trials={processed_trials}",
                f"n_trials={len(processed_trials)}",
                f"reconstruction_name={args.reconstruction_name}",
                f"reconstruction_root={args.reconstruction_root}",
                f"stim_onset_ms={args.stim_onset_ms}",
                (
                    "response_window_relative_ms="
                    f"[{args.window_start_ms}, {args.window_end_ms})"
                ),
                (
                    "baseline_window_relative_ms="
                    f"[{args.baseline_start_ms}, {args.baseline_end_ms})"
                ),
                f"highpass_hz={args.highpass_hz}",
                f"filter_order={args.filter_order}",
                f"smooth_sigma_ms={args.smooth_sigma_ms}",
                f"metric={args.metric}",
                "response_endpoint_convention=half-open [start,end)",
                "pipeline=sum native LFPs before nonlinear envelope; HP300 Butterworth order4; rectify; Gaussian sigma1ms; contact-wise baseline; clip zero",
                (
                    "baseline_correction="
                    f"{not args.no_baseline_correction}"
                ),
                f"clip_at_zero={not args.no_clip_at_zero}",
                f"sampling_rates_hz={sampling_rates}",
                (
                    "interpretation=normalized population-specific "
                    "MUA-envelope magnitude; not an exact linear "
                    "decomposition because rectification is nonlinear"
                ),
            ]
        ) + "\n"
    )

    print("\nSummary:")
    for group, mean, sem in zip(GROUP_ORDER, means, sems):
        print(f"{group:12s} {mean:8.3f} ± {sem:7.3f} %")

    print("\nSaved:")
    for path in (
        png_path,
        pdf_path,
        svg_path,
        trial_percent_path,
        raw_path,
        summary_path,
        settings_path,
    ):
        print(f"  {path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        raise