from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from sim_utils import (
    compute_csd_from_lfp,
    compute_mua,
    load_simdata,
)


STIMULATED_CONDITIONS = [
    "Peak",
    "Mid",
    "Low",
    "Off-best",
]

CONDITION_ORDER = [
    "Peak",
    "Mid",
    "Low",
    "Off-best",
    "Baseline",
]

CONDITION_COLORS = {
    "Peak": "red",
    "Mid": "tab:orange",
    "Low": "green",
    "Off-best": "blue",
    "Baseline": "gray",
}

CONDITION_BASELINE_NAMES = {
    "peak_baseline",
    "mid_baseline",
    "low_baseline",
    "off_best_baseline",
}

CONDITION_BASELINE_FOLDER = {
    "Peak": "peak_baseline",
    "Mid": "mid_baseline",
    "Low": "low_baseline",
    "Off-best": "off_best_baseline",
}

CSD_DISPLAY_SCALE = 1e8


def find_dataset_folders(root_dir: Path) -> list[Path]:
    """
    Recursively find folders containing simData.pkl.
    """
    root_dir = Path(root_dir)

    if not root_dir.exists():
        print(f"[WARNING] Directory does not exist: {root_dir}")
        return []

    return sorted(
        file_path.parent
        for file_path in root_dir.rglob("simData.pkl")
    )


def parse_stimulated_dataset(
    dataset_dir: Path,
) -> tuple[str, int] | None:
    """
    Parse stimulated dataset names.

    Recognized examples:
        peak_trial_1
        mid_trial_13
        low_trial_25
        off_best_trial_8
    """
    name = dataset_dir.name.lower()

    patterns = [
        (
            "Off-best",
            r"^off[_-]?best[_-]?trial[_-]?(\d+)$",
        ),
        (
            "Peak",
            r"^peak[_-]?trial[_-]?(\d+)$",
        ),
        (
            "Mid",
            r"^mid[_-]?trial[_-]?(\d+)$",
        ),
        (
            "Low",
            r"^low[_-]?trial[_-]?(\d+)$",
        ),
    ]

    for condition, pattern in patterns:
        match = re.match(pattern, name)

        if match:
            return condition, int(match.group(1))

    return None


def classify_baseline_dataset(
    dataset_dir: Path,
) -> str | None:
    """
    Classify baseline datasets.

    Returns
    -------
    "condition-specific"
        peak_baseline, mid_baseline, low_baseline,
        off_best_baseline

    "generic"
        baseline_trial_5, baseline_trial_6, etc.

    None
        Not recognized as a baseline dataset.
    """
    name = dataset_dir.name.lower()

    if name in CONDITION_BASELINE_NAMES:
        return "condition-specific"

    if re.match(
        r"^baseline[_-]?trial[_-]?\d+$",
        name,
    ):
        return "generic"

    return None


def build_dataset_index(
    data_dir: Path,
    extra_baseline_dir: Path | None,
) -> tuple[
    dict[str, dict[int, Path]],
    dict[str, list[Path]],
]:
    """
    Build indices for stimulated trials and baselines.

    Returns
    -------
    stimulated_index
        stimulated_index[condition][trial_id] = path

    baseline_groups
        baseline_groups["condition-specific"] = [...]
        baseline_groups["generic"] = [...]
    """
    stimulated_index = {
        condition: {}
        for condition in STIMULATED_CONDITIONS
    }

    baseline_groups = {
        "condition-specific": [],
        "generic": [],
    }

    search_roots = [Path(data_dir)]

    if extra_baseline_dir is not None:
        extra_baseline_dir = Path(extra_baseline_dir)

        if extra_baseline_dir.exists():
            search_roots.append(extra_baseline_dir)
        else:
            print(
                "[WARNING] Extra baseline directory not found: "
                f"{extra_baseline_dir}"
            )

    all_dataset_dirs: list[Path] = []

    for root_dir in search_roots:
        all_dataset_dirs.extend(
            find_dataset_folders(root_dir)
        )

    all_dataset_dirs = sorted(
        set(all_dataset_dirs)
    )

    for dataset_dir in all_dataset_dirs:
        baseline_type = classify_baseline_dataset(
            dataset_dir
        )

        if baseline_type is not None:
            baseline_groups[baseline_type].append(
                dataset_dir
            )
            continue

        parsed = parse_stimulated_dataset(
            dataset_dir
        )

        if parsed is None:
            print(
                "[SKIP] Unrecognized dataset folder: "
                f"{dataset_dir}"
            )
            continue

        condition, trial_id = parsed

        if trial_id in stimulated_index[condition]:
            raise ValueError(
                f"Duplicate {condition} trial {trial_id}:\n"
                f"  {stimulated_index[condition][trial_id]}\n"
                f"  {dataset_dir}"
            )

        stimulated_index[condition][trial_id] = (
            dataset_dir
        )

    for baseline_type in baseline_groups:
        baseline_groups[baseline_type] = sorted(
            set(baseline_groups[baseline_type])
        )

    return stimulated_index, baseline_groups


def select_baseline_paths(
    baseline_groups: dict[str, list[Path]],
    baseline_mode: str,
) -> list[Path]:
    """
    Select which baseline datasets are used for Panel C.
    """
    if baseline_mode == "condition-specific":
        selected = baseline_groups[
            "condition-specific"
        ]

    elif baseline_mode == "generic":
        selected = baseline_groups["generic"]

    elif baseline_mode == "all":
        selected = (
            baseline_groups["condition-specific"]
            + baseline_groups["generic"]
        )

    else:
        raise ValueError(
            f"Unsupported baseline mode: {baseline_mode}"
        )

    selected = sorted(set(selected))

    if not selected:
        raise ValueError(
            "No baseline datasets were found for baseline mode "
            f"'{baseline_mode}'."
        )

    return selected


def report_datasets(
    stimulated_index: dict[str, dict[int, Path]],
    baseline_groups: dict[str, list[Path]],
    selected_baselines: list[Path],
    baseline_mode: str,
) -> None:
    """
    Print discovered datasets and baseline composition.
    """
    print("\nDiscovered stimulated datasets:")

    for condition in STIMULATED_CONDITIONS:
        trial_ids = sorted(
            stimulated_index[condition].keys()
        )

        print(
            f"  {condition:10s}: "
            f"{len(trial_ids):3d} trials "
            f"{trial_ids}"
        )

    print("\nDiscovered baseline datasets:")

    for baseline_type in [
        "condition-specific",
        "generic",
    ]:
        paths = baseline_groups[baseline_type]

        print(
            f"  {baseline_type:18s}: "
            f"{len(paths)}"
        )

        for path in paths:
            print(f"      {path}")

    print(
        "\nBaseline mode used for Panel C: "
        f"{baseline_mode}"
    )

    print(
        "Number of selected baseline datasets: "
        f"{len(selected_baselines)}"
    )

    for path in selected_baselines:
        print(f"    {path}")

    print()


def get_condition_trial_ids(
    stimulated_index: dict[str, dict[int, Path]],
    max_trials: int | None = None,
) -> dict[str, list[int]]:
    """
    Return each condition's own valid trial IDs.

    Trial IDs are not required to match across conditions. This preserves
    all 25 cleaned network realizations in each condition.
    """
    trial_ids_by_condition: dict[str, list[int]] = {}

    for condition in STIMULATED_CONDITIONS:
        trial_ids = sorted(stimulated_index[condition].keys())

        if not trial_ids:
            raise ValueError(f"No datasets found for {condition}.")

        if max_trials is not None:
            trial_ids = trial_ids[:max_trials]

        if not trial_ids:
            raise ValueError(
                f"No stimulated trials remain for {condition}."
            )

        trial_ids_by_condition[condition] = trial_ids

    return trial_ids_by_condition


def get_condition_baseline_paths(
    baseline_groups: dict[str, list[Path]],
) -> dict[str, Path]:
    """
    Map every stimulated condition to its corresponding baseline folder.
    """
    available = {
        path.name.lower(): path
        for path in baseline_groups["condition-specific"]
    }

    baseline_by_condition: dict[str, Path] = {}

    for condition, folder_name in CONDITION_BASELINE_FOLDER.items():
        path = available.get(folder_name)

        if path is None:
            raise ValueError(
                f"Missing corresponding baseline for {condition}: "
                f"{folder_name}"
            )

        baseline_by_condition[condition] = path

    return baseline_by_condition


def choose_example_baseline(
    baseline_paths: list[Path],
    preferred_name: str | None,
) -> Path:
    """
    Select one baseline dataset for Panel B.

    Priority:
        1. User-selected baseline folder
        2. peak_baseline
        3. First selected baseline alphabetically
    """
    if not baseline_paths:
        raise ValueError(
            "No baseline datasets are available."
        )

    if preferred_name is not None:
        preferred_name = preferred_name.lower()

        for path in baseline_paths:
            if path.name.lower() == preferred_name:
                return path

        available_names = [
            path.name
            for path in baseline_paths
        ]

        raise ValueError(
            f"Baseline '{preferred_name}' was not found. "
            f"Available baselines: {available_names}"
        )

    for path in baseline_paths:
        if path.name.lower() == "peak_baseline":
            return path

    return baseline_paths[0]


def align_time_to_stimulus(
    time_ms: np.ndarray,
    stimulus_onset_ms: float,
) -> np.ndarray:
    """
    Convert simulation time to stimulus-aligned time.
    """
    return (
        np.asarray(time_ms, dtype=float)
        - float(stimulus_onset_ms)
    )


def baseline_correct_trace(
    trace: np.ndarray,
    time_ms: np.ndarray,
    baseline_window: tuple[float, float],
) -> np.ndarray:
    """
    Subtract the prestimulus temporal mean.
    """
    trace = np.asarray(trace, dtype=float)
    time_ms = np.asarray(time_ms, dtype=float)

    baseline_mask = (
        (time_ms >= baseline_window[0])
        & (time_ms < baseline_window[1])
    )

    if not np.any(baseline_mask):
        raise ValueError(
            "No samples found in baseline window "
            f"{baseline_window}. Available time: "
            f"{time_ms[0]:.3f} to "
            f"{time_ms[-1]:.3f} ms."
        )

    baseline_mean = np.nanmean(
        trace[baseline_mask]
    )

    return trace - baseline_mean


def interpolate_trace(
    source_time_ms: np.ndarray,
    source_trace: np.ndarray,
    target_time_ms: np.ndarray,
) -> np.ndarray:
    """
    Interpolate a trace onto a common time grid.
    """
    return np.interp(
        np.asarray(target_time_ms, dtype=float),
        np.asarray(source_time_ms, dtype=float),
        np.asarray(source_trace, dtype=float),
        left=np.nan,
        right=np.nan,
    )


def load_dataset_signals(
    dataset_dir: Path,
    sampling_rate: float,
    stimulus_onset_ms: float,
    total_depth_mm: float,
) -> dict:
    """
    Load one simulation and calculate LFP, CSD, and MUA.
    """
    print(f"[LOAD] {dataset_dir.name}")

    sim_data = load_simdata(dataset_dir)

    if "LFP" not in sim_data:
        raise KeyError(
            f"{dataset_dir} is missing simData['LFP']."
        )

    raw_lfp = np.asarray(
        sim_data["LFP"],
        dtype=float,
    )

    print(f"[CSD] {dataset_dir.name}")

    csd_result = compute_csd_from_lfp(
        raw_lfp,
        sampling_rate=sampling_rate,
        total_depth_mm=total_depth_mm,
    )

    print(f"[MUA] {dataset_dir.name}")

    mua_result = compute_mua(
        sim_data,
        fs=sampling_rate,
    )

    return {
        "lfp": np.asarray(
            csd_result["lfp"],
            dtype=float,
        ),
        "csd": np.asarray(
            csd_result["csd"],
            dtype=float,
        ),
        "mua": np.asarray(
            mua_result["mua"],
            dtype=float,
        ),
        "lfp_time_ms": align_time_to_stimulus(
            csd_result["time_ms"],
            stimulus_onset_ms,
        ),
        "mua_time_ms": align_time_to_stimulus(
            mua_result["time_ms"],
            stimulus_onset_ms,
        ),
    }


def choose_strongest_channel(
    signals: np.ndarray,
    time_ms: np.ndarray,
    response_window: tuple[float, float],
) -> int:
    """
    Select the channel with the largest response-window
    peak-to-peak amplitude.
    """
    signals = np.asarray(signals, dtype=float)
    time_ms = np.asarray(time_ms, dtype=float)

    response_mask = (
        (time_ms >= response_window[0])
        & (time_ms <= response_window[1])
    )

    if not np.any(response_mask):
        raise ValueError(
            "No samples found in response window "
            f"{response_window}."
        )

    response = signals[:, response_mask]

    peak_to_peak = (
        np.nanmax(response, axis=1)
        - np.nanmin(response, axis=1)
    )

    if not np.any(np.isfinite(peak_to_peak)):
        raise ValueError(
            "All channel response magnitudes are non-finite."
        )

    return int(np.nanargmax(peak_to_peak))



SIGNAL_ORDER = ("LFP", "CSD", "MUA", "Composite")


def response_mask(
    time_ms: np.ndarray,
    response_window: tuple[float, float],
) -> np.ndarray:
    time_ms = np.asarray(time_ms, dtype=float)
    mask = (
        (time_ms >= response_window[0])
        & (time_ms < response_window[1])
    )

    if not np.any(mask):
        raise ValueError(
            "No samples found in response window "
            f"{response_window}. Available time: "
            f"{time_ms[0]:.3f} to {time_ms[-1]:.3f} ms."
        )

    return mask


def geometric_mean(
    values: list[float],
    epsilon: float = 1e-30,
) -> float:
    values = np.maximum(
        np.asarray(values, dtype=float),
        epsilon,
    )
    return float(np.exp(np.mean(np.log(values))))


def extract_response_metrics(
    data: dict,
    lfp_channel: int,
    csd_channel: int,
    response_window: tuple[float, float],
) -> dict[str, float]:
    """
    Reduce one simulation to one scalar response-magnitude value per signal.

    LFP:
        Mean absolute LFP amplitude in the response window.

    CSD:
        Mean absolute CSD amplitude in the response window.

    MUA:
        Mean population MUA amplitude in the response window. Absolute value
        is applied defensively in case the computed MUA trace contains small
        negative numerical values.

    Composite:
        Geometric mean of the LFP, CSD, and MUA response magnitudes.

    These metrics quantify the total magnitude of the evoked response over
    the 0-200 ms post-stimulus interval without allowing positive and negative
    LFP or CSD deflections to cancel.
    """
    lfp_mask = response_mask(
        data["lfp_time_ms"],
        response_window,
    )
    mua_mask = response_mask(
        data["mua_time_ms"],
        response_window,
    )

    lfp_trace = np.asarray(
        data["lfp"][lfp_channel],
        dtype=float,
    )
    csd_trace = np.asarray(
        data["csd"][csd_channel],
        dtype=float,
    )

    # Average MUA across channels to obtain one population activity trace.
    mua_trace = np.nanmean(
        np.asarray(data["mua"], dtype=float),
        axis=0,
    )

    lfp_value = float(
        np.nanmean(
            np.abs(
                lfp_trace[lfp_mask]
            )
        )
    )

    csd_value = float(
        np.nanmean(
            np.abs(
                csd_trace[lfp_mask]
            )
        )
    )

    mua_value = float(
        np.nanmean(
            np.abs(
                mua_trace[mua_mask]
            )
        )
    )

    return {
        "LFP": lfp_value,
        "CSD": csd_value,
        "MUA": mua_value,
        "Composite": geometric_mean(
            [
                lfp_value,
                csd_value,
                mua_value,
            ]
        ),
    }


def load_all_metrics(
    stimulated_index: dict[str, dict[int, Path]],
    baseline_by_condition: dict[str, Path],
    trial_ids_by_condition: dict[str, list[int]],
    sampling_rate: float,
    stimulus_onset_ms: float,
    total_depth_mm: float,
    response_window: tuple[float, float],
    lfp_channel: int,
    csd_channel: int,
) -> tuple[dict, dict]:
    trial_metrics = {
        condition: []
        for condition in STIMULATED_CONDITIONS
    }
    baseline_metrics = {}

    for condition in STIMULATED_CONDITIONS:
        print(f"\n[{condition}] baseline")

        baseline_data = load_dataset_signals(
            dataset_dir=baseline_by_condition[condition],
            sampling_rate=sampling_rate,
            stimulus_onset_ms=stimulus_onset_ms,
            total_depth_mm=total_depth_mm,
        )

        baseline_metrics[condition] = extract_response_metrics(
            data=baseline_data,
            lfp_channel=lfp_channel,
            csd_channel=csd_channel,
            response_window=response_window,
        )

        for trial_id in trial_ids_by_condition[condition]:
            dataset_path = stimulated_index[condition][trial_id]

            try:
                data = load_dataset_signals(
                    dataset_dir=dataset_path,
                    sampling_rate=sampling_rate,
                    stimulus_onset_ms=stimulus_onset_ms,
                    total_depth_mm=total_depth_mm,
                )

                trial_metrics[condition].append(
                    {
                        "trial_id": trial_id,
                        "metrics": extract_response_metrics(
                            data=data,
                            lfp_channel=lfp_channel,
                            csd_channel=csd_channel,
                            response_window=response_window,
                        ),
                    }
                )

            except Exception as exc:
                print(
                    f"[WARNING] Skipping {condition} "
                    f"trial {trial_id}: {exc}"
                )

        if not trial_metrics[condition]:
            raise ValueError(
                f"No valid trials remained for {condition}."
            )

    return trial_metrics, baseline_metrics


def calculate_panel_d(
    trial_metrics: dict,
    baseline_metrics: dict,
    epsilon: float = 1e-30,
) -> dict:
    """
    Panel D: baseline-normalized response magnitude.

    D = log2((Response magnitude + epsilon) /
             (Matched baseline magnitude + epsilon))

    LFP and CSD use mean absolute amplitude, MUA uses mean population
    activity magnitude, and Composite is their geometric mean.

        0  = equal to baseline
        1  = twice baseline
       -1  = half baseline
    """
    output = {
        signal: {}
        for signal in SIGNAL_ORDER
    }

    for signal in SIGNAL_ORDER:
        for condition in STIMULATED_CONDITIONS:
            baseline = float(
                baseline_metrics[condition][signal]
            )

            output[signal][condition] = np.asarray(
                [
                    np.log2(
                        (
                            float(item["metrics"][signal])
                            + epsilon
                        )
                        /
                        (
                            baseline
                            + epsilon
                        )
                    )
                    for item in trial_metrics[condition]
                ],
                dtype=float,
            )

    return output


def calculate_panel_e(
    trial_metrics: dict,
    baseline_metrics: dict,
    epsilon: float = 1e-30,
) -> dict:
    """
    Panel E: normalized excess-response index.

    RI = (Response - matched condition baseline) /
         (mean Peak response - Peak baseline)

    Peak therefore has a group mean near 1, while a response equal to its
    matched no-input baseline has RI = 0.

    A group Peak denominator is used because the cleaned conditions retain
    different trial IDs and should not be falsely paired trial-by-trial.
    """
    output = {
        signal: {}
        for signal in SIGNAL_ORDER
    }

    for signal in SIGNAL_ORDER:
        peak_values = np.asarray(
            [
                item["metrics"][signal]
                for item in trial_metrics["Peak"]
            ],
            dtype=float,
        )

        denominator = (
            float(np.nanmean(peak_values))
            - float(baseline_metrics["Peak"][signal])
        )

        if (
            not np.isfinite(denominator)
            or abs(denominator) < epsilon
        ):
            raise ValueError(
                f"Cannot normalize {signal}: "
                "Peak response equals Peak baseline."
            )

        for condition in STIMULATED_CONDITIONS:
            baseline = float(
                baseline_metrics[condition][signal]
            )

            output[signal][condition] = np.asarray(
                [
                    (
                        float(item["metrics"][signal])
                        - baseline
                    )
                    / denominator
                    for item in trial_metrics[condition]
                ],
                dtype=float,
            )

    return output


def mean_ci95(
    values: np.ndarray,
) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan, np.nan

    mean = float(np.mean(values))

    if len(values) == 1:
        return mean, 0.0

    sem = float(
        np.std(values, ddof=1)
        / np.sqrt(len(values))
    )

    return mean, 1.96 * sem


def plot_panel(
    panel_data: dict,
    ylabel: str,
    title: str,
    output_path: Path,
    show_one_line: bool = False,
) -> None:
    fig, axes = plt.subplots(
        1,
        4,
        figsize=(14.5, 4.8),
        sharey=True,
        constrained_layout=True,
    )

    x_positions = np.arange(
        len(STIMULATED_CONDITIONS)
    )

    for column, signal in enumerate(SIGNAL_ORDER):
        ax = axes[column]

        for x, condition in enumerate(STIMULATED_CONDITIONS):
            values = np.asarray(
                panel_data[signal][condition],
                dtype=float,
            )
            values = values[np.isfinite(values)]

            jitter = (
                np.linspace(-0.16, 0.16, len(values))
                if len(values) > 1
                else np.zeros(len(values))
            )

            ax.scatter(
                x + jitter,
                values,
                s=24,
                color=CONDITION_COLORS[condition],
                alpha=0.82,
                edgecolors="none",
            )

            mean, ci95 = mean_ci95(values)

            ax.errorbar(
                x,
                mean,
                yerr=ci95,
                fmt="_",
                markersize=19,
                markeredgewidth=2.4,
                linewidth=1.4,
                capsize=4,
                color="black",
                zorder=4,
            )

        ax.axhline(
            0,
            color="0.45",
            linestyle="--",
            linewidth=0.9,
        )

        if show_one_line:
            ax.axhline(
                1,
                color="0.7",
                linestyle="--",
                linewidth=0.8,
            )

        ax.set_title(
            signal,
            fontsize=13,
            fontweight="bold",
        )
        ax.set_xticks(x_positions)
        ax.set_xticklabels(
            STIMULATED_CONDITIONS,
            fontsize=11,
        )

        for label, condition in zip(
            ax.get_xticklabels(),
            STIMULATED_CONDITIONS,
        ):
            label.set_color(
                CONDITION_COLORS[condition]
            )
            label.set_fontweight("bold")

        ax.tick_params(
            axis="y",
            labelsize=10,
        )
        ax.tick_params(
            axis="x",
            pad=5,
        )

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel(
        ylabel,
        fontsize=13,
        fontweight="bold",
        labelpad=10,
    )

    fig.suptitle(
        title,
        fontsize=15,
        fontweight="bold",
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    print(f"Saved: {output_path}")


def save_csv(
    panel_d: dict,
    panel_e: dict,
    trial_metrics: dict,
    output_path: Path,
) -> None:
    import csv

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "panel",
                "signal",
                "condition",
                "trial_id",
                "value",
            ]
        )

        for panel_name, panel_data in (
            ("D", panel_d),
            ("E", panel_e),
        ):
            for signal in SIGNAL_ORDER:
                for condition in STIMULATED_CONDITIONS:
                    trial_ids = [
                        item["trial_id"]
                        for item in trial_metrics[condition]
                    ]

                    for trial_id, value in zip(
                        trial_ids,
                        panel_data[signal][condition],
                    ):
                        writer.writerow(
                            [
                                panel_name,
                                signal,
                                condition,
                                trial_id,
                                float(value),
                            ]
                        )

    print(f"Saved: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate Figure 2 Panels D and E only "
            "from NetPyNE simulations."
        )
    )

    parser.add_argument(
        "data_dir",
        type=Path,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("sim_figures/figure2_all25"),
    )
    parser.add_argument(
        "--sampling-rate",
        type=float,
        default=10000.0,
    )
    parser.add_argument(
        "--stim-onset-ms",
        type=float,
        required=True,
    )
    parser.add_argument(
        "--response-start",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--response-end",
        type=float,
        default=200.0,
    )
    parser.add_argument(
        "--total-depth-mm",
        type=float,
        default=2.0,
    )
    parser.add_argument(
        "--lfp-channel",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--csd-channel",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--max-trials",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    response_window = (
        args.response_start,
        args.response_end,
    )

    stimulated_index, baseline_groups = build_dataset_index(
        data_dir=args.data_dir,
        extra_baseline_dir=None,
    )

    baseline_by_condition = get_condition_baseline_paths(
        baseline_groups
    )

    trial_ids_by_condition = get_condition_trial_ids(
        stimulated_index=stimulated_index,
        max_trials=args.max_trials,
    )

    print("\nTrials used independently for each condition:")
    for condition in STIMULATED_CONDITIONS:
        ids = trial_ids_by_condition[condition]
        print(
            f"  {condition:10s}: n={len(ids)} {ids}"
        )
        print(
            f"      baseline: "
            f"{baseline_by_condition[condition]}"
        )

    first_peak_id = trial_ids_by_condition["Peak"][0]

    peak_example = load_dataset_signals(
        dataset_dir=stimulated_index["Peak"][first_peak_id],
        sampling_rate=args.sampling_rate,
        stimulus_onset_ms=args.stim_onset_ms,
        total_depth_mm=args.total_depth_mm,
    )

    lfp_channel = (
        args.lfp_channel
        if args.lfp_channel is not None
        else choose_strongest_channel(
            peak_example["lfp"],
            peak_example["lfp_time_ms"],
            response_window,
        )
    )

    csd_channel = (
        args.csd_channel
        if args.csd_channel is not None
        else choose_strongest_channel(
            peak_example["csd"],
            peak_example["lfp_time_ms"],
            response_window,
        )
    )

    print(f"\nSelected LFP channel: {lfp_channel}")
    print(f"Selected CSD channel: {csd_channel}")

    trial_metrics, baseline_metrics = load_all_metrics(
        stimulated_index=stimulated_index,
        baseline_by_condition=baseline_by_condition,
        trial_ids_by_condition=trial_ids_by_condition,
        sampling_rate=args.sampling_rate,
        stimulus_onset_ms=args.stim_onset_ms,
        total_depth_mm=args.total_depth_mm,
        response_window=response_window,
        lfp_channel=lfp_channel,
        csd_channel=csd_channel,
    )

    panel_d = calculate_panel_d(
        trial_metrics,
        baseline_metrics,
    )

    panel_e = calculate_panel_e(
        trial_metrics,
        baseline_metrics,
    )

    plot_panel(
        panel_data=panel_d,
        ylabel=r"$\log_2$(response magnitude / matched baseline)",
        title="D  Response magnitude",
        output_path=(
            args.output_dir
            / "figure2_panel_D_response_magnitude.png"
        ),
    )

    plot_panel(
        panel_data=panel_e,
        ylabel="Response index (RI)",
        title="E  Normalized response index",
        output_path=(
            args.output_dir
            / "figure2_panel_E_response_index.png"
        ),
        show_one_line=True,
    )

    save_csv(
        panel_d,
        panel_e,
        trial_metrics,
        args.output_dir
        / "figure2_panels_D_E_values.csv",
    )

    print("\nPanels D and E completed.")
    print("No Panels B or C were generated.")


if __name__ == "__main__":
    main()