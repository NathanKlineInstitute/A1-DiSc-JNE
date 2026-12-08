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


def make_common_time_vector(
    sampling_rate: float,
    plot_window: tuple[float, float],
) -> np.ndarray:
    """
    Construct the shared event-aligned time grid.
    """
    dt_ms = 1000.0 / sampling_rate

    return np.arange(
        plot_window[0],
        plot_window[1] + dt_ms / 2,
        dt_ms,
    )


def extract_traces(
    data: dict,
    lfp_channel: int,
    csd_channel: int,
    common_time_ms: np.ndarray,
    baseline_window: tuple[float, float],
    clip_mua_at_zero: bool,
) -> dict:
    """
    Extract one LFP channel, one CSD channel, and average MUA.

    The same channel indices are used for every condition.
    """
    if not 0 <= lfp_channel < data["lfp"].shape[0]:
        raise IndexError(
            f"LFP channel {lfp_channel} unavailable; "
            f"dataset contains {data['lfp'].shape[0]} channels."
        )

    if not 0 <= csd_channel < data["csd"].shape[0]:
        raise IndexError(
            f"CSD channel {csd_channel} unavailable; "
            f"dataset contains {data['csd'].shape[0]} channels."
        )

    if data["mua"].shape[0] == 0:
        raise ValueError(
            "Dataset contains no MUA traces."
        )

    lfp_trace = baseline_correct_trace(
        data["lfp"][lfp_channel],
        data["lfp_time_ms"],
        baseline_window,
    )

    csd_trace = baseline_correct_trace(
        data["csd"][csd_channel],
        data["lfp_time_ms"],
        baseline_window,
    )

    # Display scaling only.
    csd_trace = (
        csd_trace / CSD_DISPLAY_SCALE
    )

    mua_trace = np.nanmean(
        data["mua"],
        axis=0,
    )

    mua_trace = baseline_correct_trace(
        mua_trace,
        data["mua_time_ms"],
        baseline_window,
    )

    if clip_mua_at_zero:
        mua_trace = np.maximum(
            mua_trace,
            0.0,
        )

    return {
        "lfp": interpolate_trace(
            data["lfp_time_ms"],
            lfp_trace,
            common_time_ms,
        ),
        "csd": interpolate_trace(
            data["lfp_time_ms"],
            csd_trace,
            common_time_ms,
        ),
        "mua": interpolate_trace(
            data["mua_time_ms"],
            mua_trace,
            common_time_ms,
        ),
    }


def prepare_panel_b(
    stimulated_index: dict[str, dict[int, Path]],
    baseline_by_condition: dict[str, Path],
    example_trial: int,
    sampling_rate: float,
    stimulus_onset_ms: float,
    total_depth_mm: float,
    plot_window: tuple[float, float],
    baseline_window: tuple[float, float],
    response_window: tuple[float, float],
    requested_lfp_channel: int | None,
    requested_csd_channel: int | None,
    clip_mua_at_zero: bool,
) -> tuple[dict, int, int, np.ndarray]:
    """
    Prepare representative trial and corresponding baseline traces.

    Each stimulated condition is paired with its own baseline:
    Peak/peak_baseline, Mid/mid_baseline, Low/low_baseline,
    and Off-best/off_best_baseline.
    """
    common_time_ms = make_common_time_vector(
        sampling_rate,
        plot_window,
    )

    loaded_trials: dict[str, dict] = {}
    loaded_baselines: dict[str, dict] = {}

    for condition in STIMULATED_CONDITIONS:
        loaded_trials[condition] = load_dataset_signals(
            dataset_dir=stimulated_index[condition][example_trial],
            sampling_rate=sampling_rate,
            stimulus_onset_ms=stimulus_onset_ms,
            total_depth_mm=total_depth_mm,
        )

        loaded_baselines[condition] = load_dataset_signals(
            dataset_dir=baseline_by_condition[condition],
            sampling_rate=sampling_rate,
            stimulus_onset_ms=stimulus_onset_ms,
            total_depth_mm=total_depth_mm,
        )

    peak_data = loaded_trials["Peak"]

    if requested_lfp_channel is None:
        lfp_channel = choose_strongest_channel(
            peak_data["lfp"],
            peak_data["lfp_time_ms"],
            response_window,
        )
    else:
        lfp_channel = requested_lfp_channel

    if requested_csd_channel is None:
        csd_channel = choose_strongest_channel(
            peak_data["csd"],
            peak_data["lfp_time_ms"],
            response_window,
        )
    else:
        csd_channel = requested_csd_channel

    panel_b_data: dict[str, dict[str, dict]] = {}

    for condition in STIMULATED_CONDITIONS:
        panel_b_data[condition] = {
            "trial": extract_traces(
                data=loaded_trials[condition],
                lfp_channel=lfp_channel,
                csd_channel=csd_channel,
                common_time_ms=common_time_ms,
                baseline_window=baseline_window,
                clip_mua_at_zero=clip_mua_at_zero,
            ),
            "baseline": extract_traces(
                data=loaded_baselines[condition],
                lfp_channel=lfp_channel,
                csd_channel=csd_channel,
                common_time_ms=common_time_ms,
                baseline_window=baseline_window,
                clip_mua_at_zero=clip_mua_at_zero,
            ),
            "baseline_name": baseline_by_condition[condition].name,
        }

    return panel_b_data, lfp_channel, csd_channel, common_time_ms


def prepare_panel_c(
    stimulated_index: dict[str, dict[int, Path]],
    baseline_by_condition: dict[str, Path],
    trial_ids_by_condition: dict[str, list[int]],
    sampling_rate: float,
    stimulus_onset_ms: float,
    total_depth_mm: float,
    plot_window: tuple[float, float],
    baseline_window: tuple[float, float],
    lfp_channel: int,
    csd_channel: int,
    clip_mua_at_zero: bool,
) -> tuple[dict, np.ndarray]:
    """
    Prepare mean-trace inputs for Panel C.

    Every condition uses all of its own valid realizations. Trial numbers
    do not need to be shared across conditions. Each condition is displayed
    with its corresponding single baseline.
    """
    common_time_ms = make_common_time_vector(
        sampling_rate,
        plot_window,
    )

    panel_c_data: dict[str, dict] = {}

    for condition in STIMULATED_CONDITIONS:
        condition_traces = {
            "lfp": [],
            "csd": [],
            "mua": [],
            "labels": [],
        }

        for trial_id in trial_ids_by_condition[condition]:
            dataset_path = stimulated_index[condition][trial_id]

            try:
                data = load_dataset_signals(
                    dataset_dir=dataset_path,
                    sampling_rate=sampling_rate,
                    stimulus_onset_ms=stimulus_onset_ms,
                    total_depth_mm=total_depth_mm,
                )

                traces = extract_traces(
                    data=data,
                    lfp_channel=lfp_channel,
                    csd_channel=csd_channel,
                    common_time_ms=common_time_ms,
                    baseline_window=baseline_window,
                    clip_mua_at_zero=clip_mua_at_zero,
                )

                for signal_name in ("lfp", "csd", "mua"):
                    condition_traces[signal_name].append(
                        traces[signal_name]
                    )

                condition_traces["labels"].append(str(trial_id))

            except Exception as exc:
                print(
                    f"[WARNING] Skipping {condition} "
                    f"trial {trial_id}: {exc}"
                )

        if not condition_traces["lfp"]:
            raise ValueError(
                f"No valid traces remained for {condition}."
            )

        baseline_path = baseline_by_condition[condition]

        try:
            baseline_data = load_dataset_signals(
                dataset_dir=baseline_path,
                sampling_rate=sampling_rate,
                stimulus_onset_ms=stimulus_onset_ms,
                total_depth_mm=total_depth_mm,
            )

            baseline_traces = extract_traces(
                data=baseline_data,
                lfp_channel=lfp_channel,
                csd_channel=csd_channel,
                common_time_ms=common_time_ms,
                baseline_window=baseline_window,
                clip_mua_at_zero=clip_mua_at_zero,
            )

        except Exception as exc:
            raise ValueError(
                f"Could not process corresponding baseline "
                f"{baseline_path.name} for {condition}: {exc}"
            ) from exc

        panel_c_data[condition] = {
            "lfp": np.stack(condition_traces["lfp"]),
            "csd": np.stack(condition_traces["csd"]),
            "mua": np.stack(condition_traces["mua"]),
            "labels": condition_traces["labels"],
            "baseline": baseline_traces,
            "baseline_name": baseline_path.name,
        }

    return panel_c_data, common_time_ms


def mean_and_sem(
    traces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute mean and SEM across realizations.
    """
    traces = np.asarray(traces, dtype=float)

    mean = np.nanmean(
        traces,
        axis=0,
    )

    n = np.sum(
        np.isfinite(traces),
        axis=0,
    )

    sd = np.nanstd(
        traces,
        axis=0,
        ddof=1,
    )

    sem = np.divide(
        sd,
        np.sqrt(n),
        out=np.full_like(sd, np.nan),
        where=n > 1,
    )

    sem[n == 1] = 0.0

    return mean, sem


def add_event_markers(
    ax: plt.Axes,
    response_end_ms: float,
) -> None:
    """
    Add stimulus-onset and response-end markers.
    """
    ax.axvline(
        0,
        color="0.35",
        linestyle="--",
        linewidth=0.9,
        alpha=0.8,
    )

    ax.axvline(
        response_end_ms,
        color="0.7",
        linestyle="--",
        linewidth=0.8,
        alpha=0.7,
    )


def set_common_row_limits(
    axes: np.ndarray,
    row_index: int,
    symmetric: bool,
) -> None:
    """
    Set common y-limits across all five conditions.
    """
    row_axes = axes[row_index, :]

    ymin = min(
        axis.get_ylim()[0]
        for axis in row_axes
    )

    ymax = max(
        axis.get_ylim()[1]
        for axis in row_axes
    )

    if symmetric:
        max_abs = max(
            abs(ymin),
            abs(ymax),
        )

        if (
            not np.isfinite(max_abs)
            or max_abs == 0
        ):
            max_abs = 1.0

        ymin = -max_abs
        ymax = max_abs

    elif ymin == ymax:
        ymin -= 1.0
        ymax += 1.0

    for axis in row_axes:
        axis.set_ylim(ymin, ymax)


def style_axis(
    ax: plt.Axes,
) -> None:
    """
    Apply basic figure styling.
    """
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def signal_rows() -> list[tuple[str, str]]:
    """
    Return signal keys and figure labels.
    """
    return [
        (
            "lfp",
            "LFP\n(a.u.)",
        ),
        (
            "csd",
            "CSD\n($10^8$ a.u.)",
        ),
        (
            "mua",
            "MUA envelope\n(a.u.)",
        ),
    ]


def plot_panel_b(
    panel_b_data: dict,
    time_ms: np.ndarray,
    example_trial: int,
    response_end_ms: float,
    output_path: Path,
) -> None:
    """
    Plot representative realization with the corresponding baseline
    overlaid as a dashed gray trace.
    """
    fig, axes = plt.subplots(
        3,
        4,
        figsize=(13, 8),
        sharex=True,
        constrained_layout=True,
    )

    rows = signal_rows()

    for column, condition in enumerate(STIMULATED_CONDITIONS):
        color = CONDITION_COLORS[condition]
        condition_data = panel_b_data[condition]

        for row, (signal_name, _) in enumerate(rows):
            ax = axes[row, column]

            ax.plot(
                time_ms,
                condition_data["trial"][signal_name],
                color=color,
                linewidth=1.2,
                label=condition,
            )

            ax.plot(
                time_ms,
                condition_data["baseline"][signal_name],
                color=CONDITION_COLORS["Baseline"],
                linestyle="--",
                linewidth=1.0,
                alpha=0.9,
                label="Matched baseline",
            )

            add_event_markers(ax, response_end_ms)
            style_axis(ax)

            if row == 0:
                ax.set_title(
                    condition,
                    color=color,
                    fontsize=14,
                    fontweight="bold",
                )
                ax.legend(
                    loc="upper right",
                    fontsize=9,
                    frameon=False,
                )

            if row == 2:
                ax.set_xlabel(
                    "Time from stimulus (ms)",
                    fontsize=11,
                )

            ax.tick_params(
                axis="both",
                labelsize=10,
            )

    for row, (_, ylabel) in enumerate(rows):
        axes[row, 0].set_ylabel(
            ylabel,
            fontsize=13,
            fontweight="bold",
            labelpad=8,
        )

    set_common_row_limits(axes, row_index=0, symmetric=True)
    set_common_row_limits(axes, row_index=1, symmetric=True)
    set_common_row_limits(axes, row_index=2, symmetric=False)

    fig.suptitle(
        "B  Representative realization",
        fontsize=14,
        fontweight="bold",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {output_path}")


def plot_panel_c(
    panel_c_data: dict,
    time_ms: np.ndarray,
    response_end_ms: float,
    output_path: Path,
) -> None:
    """
    Plot all valid realizations for each condition as mean ± SEM,
    with the corresponding baseline overlaid as a dashed gray trace.
    """
    fig, axes = plt.subplots(
        3,
        4,
        figsize=(13, 8),
        sharex=True,
        constrained_layout=True,
    )

    rows = signal_rows()

    for column, condition in enumerate(STIMULATED_CONDITIONS):
        color = CONDITION_COLORS[condition]
        condition_data = panel_c_data[condition]
        n_datasets = len(condition_data["labels"])

        for row, (signal_name, _) in enumerate(rows):
            ax = axes[row, column]

            mean, sem = mean_and_sem(
                condition_data[signal_name]
            )

            ax.plot(
                time_ms,
                mean,
                color=color,
                linewidth=1.5,
                label=f"{condition} mean",
                zorder=3,
            )

            ax.fill_between(
                time_ms,
                mean - sem,
                mean + sem,
                color=color,
                alpha=0.38,
                linewidth=0,
                label="± SEM",
                zorder=1,
            )

            ax.plot(
                time_ms,
                condition_data["baseline"][signal_name],
                color=CONDITION_COLORS["Baseline"],
                linestyle="--",
                linewidth=1.0,
                alpha=0.9,
                label="Matched baseline",
            )

            add_event_markers(ax, response_end_ms)
            style_axis(ax)

            if row == 0:
                ax.set_title(
                    f"{condition}\n(n={n_datasets})",
                    color=color,
                    fontsize=14,
                    fontweight="bold",
                )
                ax.legend(
                    loc="upper right",
                    fontsize=9,
                    frameon=False,
                )

            if row == 2:
                ax.set_xlabel(
                    "Time from stimulus (ms)",
                    fontsize=11,
                )

            ax.tick_params(
                axis="both",
                labelsize=10,
            )

    for row, (_, ylabel) in enumerate(rows):
        axes[row, 0].set_ylabel(
            ylabel,
            fontsize=13,
            fontweight="bold",
            labelpad=8,
        )

    set_common_row_limits(axes, row_index=0, symmetric=True)
    set_common_row_limits(axes, row_index=1, symmetric=True)
    set_common_row_limits(axes, row_index=2, symmetric=False)

    realization_counts = [
        len(panel_c_data[condition]["labels"])
        for condition in STIMULATED_CONDITIONS
    ]

    if len(set(realization_counts)) == 1:
        count_text = str(realization_counts[0])
    else:
        count_text = "/".join(
            str(count)
            for count in realization_counts
        )

    fig.suptitle(
        f"C  Mean ± SEM across {count_text} independent realizations",
        fontsize=14,
        fontweight="bold",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate Figure 2 Panels B and C from NetPyNE "
            "simulations using all valid trials in each condition "
            "and the corresponding condition-specific baseline."
        )
    )

    parser.add_argument(
        "data_dir",
        type=Path,
        help="Main simulation data directory.",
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
        "--example-trial",
        type=int,
        default=None,
        help=(
            "Trial ID used for Panel B. By default, the first ID "
            "available in all four conditions is used."
        ),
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
        "--tmin",
        type=float,
        default=-50.0,
    )

    parser.add_argument(
        "--tmax",
        type=float,
        default=150.0,
    )

    parser.add_argument(
        "--baseline-start",
        type=float,
        default=-50.0,
    )

    parser.add_argument(
        "--baseline-end",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--response-start",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--response-end",
        type=float,
        default=100.0,
    )

    parser.add_argument(
        "--total-depth-mm",
        type=float,
        default=2.0,
    )

    parser.add_argument(
        "--max-trials",
        type=int,
        default=None,
        help=(
            "Optional per-condition limit for testing. Omit this "
            "option to use all 25 valid trials in every condition."
        ),
    )

    parser.add_argument(
        "--clip-mua-at-zero",
        action="store_true",
        help=(
            "Clip negative baseline-corrected MUA values "
            "to zero for display."
        ),
    )

    args = parser.parse_args()

    plot_window = (args.tmin, args.tmax)
    baseline_window = (
        args.baseline_start,
        args.baseline_end,
    )
    response_window = (
        args.response_start,
        args.response_end,
    )

    if args.tmin >= args.tmax:
        raise ValueError("--tmin must be smaller than --tmax.")

    if args.baseline_start >= args.baseline_end:
        raise ValueError(
            "--baseline-start must be smaller than --baseline-end."
        )

    if args.response_start >= args.response_end:
        raise ValueError(
            "--response-start must be smaller than --response-end."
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
        trial_ids = trial_ids_by_condition[condition]
        print(
            f"  {condition:10s}: n={len(trial_ids)} "
            f"{trial_ids}"
        )
        print(
            f"      baseline: "
            f"{baseline_by_condition[condition]}"
        )

    if args.example_trial is None:
        common_ids = set.intersection(
            *(
                set(stimulated_index[condition].keys())
                for condition in STIMULATED_CONDITIONS
            )
        )

        if not common_ids:
            raise ValueError(
                "Panel B requires one example trial ID present "
                "in all four conditions."
            )

        example_trial = min(common_ids)
    else:
        example_trial = args.example_trial

    for condition in STIMULATED_CONDITIONS:
        if example_trial not in stimulated_index[condition]:
            raise ValueError(
                f"Example trial {example_trial} is missing "
                f"from {condition}. Choose a trial ID present "
                "in all four conditions."
            )

    print(f"\nPanel B example trial: {example_trial}")

    (
        panel_b_data,
        lfp_channel,
        csd_channel,
        panel_b_time_ms,
    ) = prepare_panel_b(
        stimulated_index=stimulated_index,
        baseline_by_condition=baseline_by_condition,
        example_trial=example_trial,
        sampling_rate=args.sampling_rate,
        stimulus_onset_ms=args.stim_onset_ms,
        total_depth_mm=args.total_depth_mm,
        plot_window=plot_window,
        baseline_window=baseline_window,
        response_window=response_window,
        requested_lfp_channel=args.lfp_channel,
        requested_csd_channel=args.csd_channel,
        clip_mua_at_zero=args.clip_mua_at_zero,
    )

    print(f"Selected LFP channel: {lfp_channel}")
    print(f"Selected CSD channel: {csd_channel}")

    panel_c_data, panel_c_time_ms = prepare_panel_c(
        stimulated_index=stimulated_index,
        baseline_by_condition=baseline_by_condition,
        trial_ids_by_condition=trial_ids_by_condition,
        sampling_rate=args.sampling_rate,
        stimulus_onset_ms=args.stim_onset_ms,
        total_depth_mm=args.total_depth_mm,
        plot_window=plot_window,
        baseline_window=baseline_window,
        lfp_channel=lfp_channel,
        csd_channel=csd_channel,
        clip_mua_at_zero=args.clip_mua_at_zero,
    )

    plot_panel_b(
        panel_b_data=panel_b_data,
        time_ms=panel_b_time_ms,
        example_trial=example_trial,
        response_end_ms=args.response_end,
        output_path=(
            args.output_dir
            / "figure2_panel_B_example_all25.png"
        ),
    )

    plot_panel_c(
        panel_c_data=panel_c_data,
        time_ms=panel_c_time_ms,
        response_end_ms=args.response_end,
        output_path=(
            args.output_dir
            / "figure2_panel_C_mean_sem_all25.png"
        ),
    )

    print("\nPanels B and C completed.")
    print(
        "Each stimulated condition used its own valid trials "
        "and its corresponding baseline."
    )


if __name__ == "__main__":
    main()