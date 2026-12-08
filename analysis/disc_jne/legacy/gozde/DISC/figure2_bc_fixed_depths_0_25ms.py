#!/usr/bin/env python3
"""
Final Figure 2 Panels B/C.

Final manuscript design:
- Four thalamic-drive conditions: Peak, Mid, Low, Off-best.
- 25 independent valid realizations per condition.
- Condition-specific matched no-input baselines.
- LFP displayed at three fixed physical depths:
      500 um  (L3)
      1100 um (L4)
      1700 um (L6)
- CSD displayed as a full cortical depth x time heatmap after independent
  -50 to 0 ms prestimulus baseline correction at each cortical depth:
      * seismic colormap
      * symmetric color limits around zero
      * cortical depth on y-axis
      * normalized depth-resolved LFP traces overlaid in black
      * cortical-layer boundaries shown on the heatmap
- MUA envelope derived from the total extracellular LFP across recording contacts.
- Display window: -25 to +50 ms relative to stimulus onset.
- Quantitative early-response window: 0 to 25 ms post-stimulus.

Important:
The 0-25 ms interval is the predefined quantitative response window.
The broader -25 to +50 ms interval is retained for visualization.
This revision changes only figure layout:
- all four condition columns are widened substantially;
- horizontal whitespace between Peak/Mid/Low/Off-best is minimized;
- the CSD colorbar is moved closer to the heatmaps;
- titles are restored with dedicated top margin:
  "B  Mean ± SEM across 25 independent realizations" for the main figure and
  "Supplementary Figure — Representative network realization" for the
  supplementary figure;
- main-panel LFP legends are omitted to prevent overlap with the traces;
  Mean, ± SEM, and matched-baseline encodings are defined in the caption;
- CSD y-axis text is outside the heatmap and redundant CSD y tick labels
  are hidden on Mid/Low/Off-best;
- LFP and MUA y-axis labels are aligned, including the 1100-µm row.
No analysis, baseline correction, trial selection, or statistics are changed.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt

from sim_utils import (
    compute_csd_from_lfp,
    load_simdata,
)


# ============================================================================
# CONDITIONS
# ============================================================================

STIMULATED_CONDITIONS = [
    "Peak",
    "Mid",
    "Low",
    "Off-best",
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


# ============================================================================
# FIXED LFP DEPTHS
# ============================================================================

FIXED_LFP_CHANNELS = [5, 11, 17]

FIXED_DEPTH_UM = {
    5: 500,
    11: 1100,
    17: 1700,
}

FIXED_DEPTH_LAYER = {
    5: "L3",
    11: "L4",
    17: "L6",
}


# ============================================================================
# CORTICAL LAYER BOUNDARIES
# ============================================================================

DEFAULT_LAYER_BOUNDARIES = {
    "L1": (0.00, 0.05),
    "L2": (0.05, 0.08),
    "L3": (0.08, 0.48),
    "L4": (0.48, 0.63),
    "L5A": (0.63, 0.67),
    "L5B": (0.67, 0.78),
    "L6": (0.78, 1.00),
}


# ============================================================================
# PUBLICATION STYLING
# ============================================================================

FIGSIZE_BC = (24.0, 15.5)

FONT_SUPTITLE = 31
FONT_CONDITION = 28
FONT_YLABEL = 17
FONT_XLABEL = 20
FONT_TICKS = 22
FONT_LEGEND = 20
FONT_LAYER = 17
FONT_CBAR = 20

LINEWIDTH_SIGNAL_B = 2.5
LINEWIDTH_SIGNAL_C = 2.7
LINEWIDTH_BASELINE = 2.0
LINEWIDTH_LFP_OVERLAY = 0.85

SEM_ALPHA = 0.34

# Display-only scaling for CSD heatmaps/colorbars.
# This does not alter the underlying CSD calculation.
CSD_DISPLAY_SCALE = 1e8


# ============================================================================
# DATA DISCOVERY
# ============================================================================

def find_dataset_folders(root_dir: Path) -> list[Path]:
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

    name = dataset_dir.name.lower()

    patterns = [
        ("Off-best", r"^off[_-]?best[_-]?trial[_-]?(\d+)$"),
        ("Peak", r"^peak[_-]?trial[_-]?(\d+)$"),
        ("Mid", r"^mid[_-]?trial[_-]?(\d+)$"),
        ("Low", r"^low[_-]?trial[_-]?(\d+)$"),
    ]

    for condition, pattern in patterns:
        match = re.match(pattern, name)

        if match:
            return condition, int(match.group(1))

    return None


def classify_baseline_dataset(
    dataset_dir: Path,
) -> str | None:

    name = dataset_dir.name.lower()

    if name in CONDITION_BASELINE_NAMES:
        return "condition-specific"

    if re.match(r"^baseline[_-]?trial[_-]?\d+$", name):
        return "generic"

    return None


def build_dataset_index(
    data_dir: Path,
) -> tuple[
    dict[str, dict[int, Path]],
    dict[str, list[Path]],
]:

    stimulated_index = {
        condition: {}
        for condition in STIMULATED_CONDITIONS
    }

    baseline_groups = {
        "condition-specific": [],
        "generic": [],
    }

    all_dataset_dirs = find_dataset_folders(
        Path(data_dir)
    )

    for dataset_dir in sorted(set(all_dataset_dirs)):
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

    for key in baseline_groups:
        baseline_groups[key] = sorted(
            set(baseline_groups[key])
        )

    return stimulated_index, baseline_groups


def get_condition_trial_ids(
    stimulated_index: dict[str, dict[int, Path]],
    max_trials: int | None = None,
) -> dict[str, list[int]]:

    trial_ids_by_condition = {}

    for condition in STIMULATED_CONDITIONS:
        trial_ids = sorted(
            stimulated_index[condition].keys()
        )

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

    available = {
        path.name.lower(): path
        for path in baseline_groups["condition-specific"]
    }

    baseline_by_condition = {}

    for condition, folder_name in CONDITION_BASELINE_FOLDER.items():
        path = available.get(folder_name)

        if path is None:
            raise ValueError(
                f"Missing corresponding baseline for "
                f"{condition}: {folder_name}"
            )

        baseline_by_condition[condition] = path

    return baseline_by_condition


# ============================================================================
# TIME / BASELINE HELPERS
# ============================================================================

def align_time_to_stimulus(
    time_ms: np.ndarray,
    stimulus_onset_ms: float,
) -> np.ndarray:

    return (
        np.asarray(time_ms, dtype=float)
        - float(stimulus_onset_ms)
    )


def make_common_time_vector(
    sampling_rate: float,
    plot_window: tuple[float, float],
) -> np.ndarray:

    dt_ms = 1000.0 / sampling_rate

    return np.arange(
        plot_window[0],
        plot_window[1] + dt_ms / 2,
        dt_ms,
    )


def baseline_correct_trace(
    trace: np.ndarray,
    time_ms: np.ndarray,
    baseline_window: tuple[float, float],
) -> np.ndarray:

    trace = np.asarray(trace, dtype=float)
    time_ms = np.asarray(time_ms, dtype=float)

    mask = (
        (time_ms >= baseline_window[0])
        & (time_ms < baseline_window[1])
    )

    if not np.any(mask):
        raise ValueError(
            "No samples found in baseline window "
            f"{baseline_window}."
        )

    return trace - np.nanmean(
        trace[mask]
    )


def baseline_correct_matrix(
    matrix_depth_time: np.ndarray,
    time_ms: np.ndarray,
    baseline_window: tuple[float, float],
) -> np.ndarray:
    """
    Baseline-correct independently at every depth.
    """
    matrix = np.asarray(
        matrix_depth_time,
        dtype=float,
    )

    time_ms = np.asarray(
        time_ms,
        dtype=float,
    )

    mask = (
        (time_ms >= baseline_window[0])
        & (time_ms < baseline_window[1])
    )

    if not np.any(mask):
        raise ValueError(
            "No samples found in baseline window "
            f"{baseline_window}."
        )

    baseline = np.nanmean(
        matrix[:, mask],
        axis=1,
        keepdims=True,
    )

    return matrix - baseline


def interpolate_trace(
    source_time_ms: np.ndarray,
    source_trace: np.ndarray,
    target_time_ms: np.ndarray,
) -> np.ndarray:

    return np.interp(
        np.asarray(target_time_ms, dtype=float),
        np.asarray(source_time_ms, dtype=float),
        np.asarray(source_trace, dtype=float),
        left=np.nan,
        right=np.nan,
    )


def interpolate_matrix(
    source_time_ms: np.ndarray,
    source_matrix_depth_time: np.ndarray,
    target_time_ms: np.ndarray,
) -> np.ndarray:
    """
    Interpolate every depth trace onto a common time grid.
    """
    source_matrix = np.asarray(
        source_matrix_depth_time,
        dtype=float,
    )

    return np.stack(
        [
            interpolate_trace(
                source_time_ms,
                row,
                target_time_ms,
            )
            for row in source_matrix
        ],
        axis=0,
    )



# ============================================================================
# LFP-BASED MUA ENVELOPE
# ============================================================================

def compute_lfp_mua_contact_envelopes(
    lfp_time_depth: np.ndarray,
    sampling_rate: float,
    lowcut_hz: float = 300.0,
    gaussian_sigma_ms: float = 1.0,
) -> np.ndarray:
    """
    Compute MUA envelopes from the extracellular LFP at each recording contact.

    This matches the established graded-thalamic-recruitment method:
        1. total extracellular LFP at each contact
        2. fourth-order zero-phase Butterworth high-pass filter at 300 Hz
        3. full-wave rectification
        4. Gaussian smoothing with sigma = 1 ms

    Baseline correction and clipping are deliberately performed later, after
    stimulus alignment, independently at each recording contact.

    Parameters
    ----------
    lfp_time_depth
        LFP array with shape [time, contact].
    sampling_rate
        Sampling rate in Hz.
    lowcut_hz
        High-pass cutoff frequency. Default = 300 Hz.
    gaussian_sigma_ms
        Gaussian smoothing standard deviation in ms. Default = 1 ms.

    Returns
    -------
    envelope_depth_time
        MUA-envelope matrix with shape [contact, time].
    """

    lfp = np.asarray(
        lfp_time_depth,
        dtype=float,
    )

    if lfp.ndim != 2:
        raise ValueError(
            f"Expected LFP [time, contact], got {lfp.shape}."
        )

    nyquist = 0.5 * float(sampling_rate)

    if not 0 < lowcut_hz < nyquist:
        raise ValueError(
            f"Invalid MUA high-pass cutoff {lowcut_hz} Hz "
            f"for sampling rate {sampling_rate} Hz."
        )

    # Fourth-order Butterworth implemented as second-order sections.
    sos = butter(
        4,
        lowcut_hz / nyquist,
        btype="highpass",
        output="sos",
    )

    # Zero-phase filtering along time for every recording contact.
    filtered = sosfiltfilt(
        sos,
        lfp,
        axis=0,
    )

    # Full-wave rectification.
    rectified = np.abs(
        filtered
    )

    # Gaussian sigma in samples.
    sigma_samples = (
        float(gaussian_sigma_ms)
        * float(sampling_rate)
        / 1000.0
    )

    if sigma_samples <= 0:
        raise ValueError(
            "gaussian_sigma_ms must be positive."
        )

    # Smooth along time only.
    smoothed = gaussian_filter1d(
        rectified,
        sigma=sigma_samples,
        axis=0,
        mode="nearest",
    )

    # Return [contact, time] to match the rest of the Figure 2 pipeline.
    return smoothed.T


# ============================================================================
# LOAD / PROCESS ONE DATASET
# ============================================================================

def load_dataset_signals(
    dataset_dir: Path,
    sampling_rate: float,
    stimulus_onset_ms: float,
    total_depth_mm: float,
) -> dict:

    print(f"[LOAD] {dataset_dir.name}")

    sim_data = load_simdata(
        dataset_dir
    )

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

    print(f"[MUA-LFP] {dataset_dir.name}")

    # MUA envelope from the TOTAL extracellular LFP at all contacts.
    # Filtering/rectification/smoothing are performed here; contact-wise
    # prestimulus baseline correction and clipping are performed later.
    mua_contact_envelopes = compute_lfp_mua_contact_envelopes(
        raw_lfp,
        sampling_rate=sampling_rate,
        lowcut_hz=300.0,
        gaussian_sigma_ms=1.0,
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
        "lfp_depth_um": np.asarray(
            csd_result["depth_um"],
            dtype=float,
        ),
        "csd_depth_um": np.asarray(
            csd_result["csd_depth_um"],
            dtype=float,
        ),
        "mua_contact_envelopes": np.asarray(
            mua_contact_envelopes,
            dtype=float,
        ),
        "lfp_time_ms": align_time_to_stimulus(
            csd_result["time_ms"],
            stimulus_onset_ms,
        ),
        "mua_time_ms": align_time_to_stimulus(
            csd_result["time_ms"],
            stimulus_onset_ms,
        ),
    }


def extract_processed_dataset(
    data: dict,
    common_time_ms: np.ndarray,
    baseline_window: tuple[float, float],
    clip_mua_at_zero: bool,
) -> dict:
    """
    Prepare signals for Figure 2.

    IMPORTANT DISTINCTION
    ---------------------
    1. LFP line traces and MUA are prestimulus baseline corrected.
    2. CSD is prestimulus baseline corrected independently at each cortical
       depth using the -50 to 0 ms interval.
    3. The SAME baseline-corrected CSD matrix is used for both the displayed
       heatmap and the quantitative 0-25 ms response measurements.
    """

    fixed_lfp = {}

    for channel in FIXED_LFP_CHANNELS:
        if not 0 <= channel < data["lfp"].shape[0]:
            raise IndexError(
                f"LFP channel {channel} unavailable."
            )

        trace = baseline_correct_trace(
            data["lfp"][channel],
            data["lfp_time_ms"],
            baseline_window,
        )

        fixed_lfp[channel] = interpolate_trace(
            data["lfp_time_ms"],
            trace,
            common_time_ms,
        )

    # ------------------------------------------------------------
    # DISPLAY / QUANTITATIVE MATRICES
    #
    # LFP is retained for the depth-resolved trace overlays.
    #
    # CSD is prestimulus baseline corrected independently at each cortical
    # depth using the -50 to 0 ms interval. The SAME baseline-corrected CSD
    # is used for both visualization and quantitative 0-25 ms analysis.
    # ------------------------------------------------------------

    lfp_display_matrix = interpolate_matrix(
        data["lfp_time_ms"],
        data["lfp"],
        common_time_ms,
    )

    csd_bc_matrix = baseline_correct_matrix(
        data["csd"],
        data["lfp_time_ms"],
        baseline_window,
    )

    csd_bc_matrix = interpolate_matrix(
        data["lfp_time_ms"],
        csd_bc_matrix,
        common_time_ms,
    )

    # Keep a display alias for clarity; it is now the baseline-corrected CSD.
    csd_display_matrix = csd_bc_matrix

    # ------------------------------------------------------------
    # MUA envelope from TOTAL extracellular LFP.
    #
    # Established pipeline:
    #   total LFP at each recording contact
    #   -> fourth-order zero-phase Butterworth high-pass >300 Hz
    #   -> full-wave rectification
    #   -> Gaussian smoothing (sigma = 1 ms)
    #   -> baseline correction independently at each contact (-50 to 0 ms)
    #   -> clip negative post-baseline values to zero
    #   -> average across contacts for the displayed trace
    #
    # Quantification later uses ONLY the predefined 0-25 ms window.
    # ------------------------------------------------------------

    mua_contacts = np.asarray(
        data["mua_contact_envelopes"],
        dtype=float,
    )

    if mua_contacts.ndim != 2 or mua_contacts.shape[0] == 0:
        raise ValueError(
            "Dataset contains no contact-wise MUA envelopes."
        )

    # Contact-wise baseline correction BEFORE contact averaging.
    mua_contacts_bc = baseline_correct_matrix(
        mua_contacts,
        data["mua_time_ms"],
        baseline_window,
    )

    # The established method clips negative post-baseline envelope values.
    mua_contacts_bc = np.maximum(
        mua_contacts_bc,
        0.0,
    )

    # Interpolate each contact to the common display/analysis time grid.
    mua_contacts_bc = interpolate_matrix(
        data["mua_time_ms"],
        mua_contacts_bc,
        common_time_ms,
    )

    # Displayed total MUA envelope: mean across recording contacts.
    mua_trace = np.nanmean(
        mua_contacts_bc,
        axis=0,
    )

    return {
        "fixed_lfp": fixed_lfp,
        "lfp_matrix": lfp_display_matrix,
        "csd_matrix": csd_display_matrix,
        "csd_bc_matrix": csd_bc_matrix,
        "lfp_depth_um": data["lfp_depth_um"],
        "csd_depth_um": data["csd_depth_um"],
        "mua": mua_trace,
        "mua_contacts_bc": mua_contacts_bc,
    }


# ============================================================================
# PREPARE PANEL B
# ============================================================================

def prepare_panel_b(
    stimulated_index: dict[str, dict[int, Path]],
    baseline_by_condition: dict[str, Path],
    example_trial: int,
    sampling_rate: float,
    stimulus_onset_ms: float,
    total_depth_mm: float,
    plot_window: tuple[float, float],
    baseline_window: tuple[float, float],
    clip_mua_at_zero: bool,
) -> tuple[dict, np.ndarray]:

    common_time_ms = make_common_time_vector(
        sampling_rate,
        plot_window,
    )

    panel_b_data = {}

    for condition in STIMULATED_CONDITIONS:

        trial_data = load_dataset_signals(
            stimulated_index[condition][example_trial],
            sampling_rate,
            stimulus_onset_ms,
            total_depth_mm,
        )

        baseline_data = load_dataset_signals(
            baseline_by_condition[condition],
            sampling_rate,
            stimulus_onset_ms,
            total_depth_mm,
        )

        panel_b_data[condition] = {
            "trial": extract_processed_dataset(
                trial_data,
                common_time_ms,
                baseline_window,
                clip_mua_at_zero,
            ),
            "baseline": extract_processed_dataset(
                baseline_data,
                common_time_ms,
                baseline_window,
                clip_mua_at_zero,
            ),
            "baseline_name":
                baseline_by_condition[condition].name,
        }

    return panel_b_data, common_time_ms


# ============================================================================
# PREPARE PANEL C
# ============================================================================

def prepare_panel_c(
    stimulated_index: dict[str, dict[int, Path]],
    baseline_by_condition: dict[str, Path],
    trial_ids_by_condition: dict[str, list[int]],
    sampling_rate: float,
    stimulus_onset_ms: float,
    total_depth_mm: float,
    plot_window: tuple[float, float],
    baseline_window: tuple[float, float],
    clip_mua_at_zero: bool,
) -> tuple[dict, np.ndarray]:

    common_time_ms = make_common_time_vector(
        sampling_rate,
        plot_window,
    )

    panel_c_data = {}

    for condition in STIMULATED_CONDITIONS:

        fixed_lfp_by_depth = {
            channel: []
            for channel in FIXED_LFP_CHANNELS
        }

        full_lfp = []
        full_csd = []
        full_csd_bc = []
        mua = []
        mua_contacts_bc = []
        labels = []

        depth_um = None
        csd_depth_um = None

        for trial_id in trial_ids_by_condition[condition]:

            dataset_path = (
                stimulated_index[condition][trial_id]
            )

            try:
                raw = load_dataset_signals(
                    dataset_path,
                    sampling_rate,
                    stimulus_onset_ms,
                    total_depth_mm,
                )

                processed = extract_processed_dataset(
                    raw,
                    common_time_ms,
                    baseline_window,
                    clip_mua_at_zero,
                )

                for channel in FIXED_LFP_CHANNELS:
                    fixed_lfp_by_depth[channel].append(
                        processed["fixed_lfp"][channel]
                    )

                full_lfp.append(
                    processed["lfp_matrix"]
                )

                full_csd.append(
                    processed["csd_matrix"]
                )

                full_csd_bc.append(
                    processed["csd_bc_matrix"]
                )

                mua.append(
                    processed["mua"]
                )

                mua_contacts_bc.append(
                    processed["mua_contacts_bc"]
                )

                labels.append(
                    str(trial_id)
                )

                if depth_um is None:
                    depth_um = processed["lfp_depth_um"]
                    csd_depth_um = processed["csd_depth_um"]

            except Exception as exc:
                print(
                    f"[WARNING] Skipping {condition} "
                    f"trial {trial_id}: {exc}"
                )

        if not labels:
            raise ValueError(
                f"No valid traces remained for {condition}."
            )

        baseline_raw = load_dataset_signals(
            baseline_by_condition[condition],
            sampling_rate,
            stimulus_onset_ms,
            total_depth_mm,
        )

        baseline_processed = extract_processed_dataset(
            baseline_raw,
            common_time_ms,
            baseline_window,
            clip_mua_at_zero,
        )

        panel_c_data[condition] = {
            "fixed_lfp": {
                channel: np.stack(
                    fixed_lfp_by_depth[channel]
                )
                for channel in FIXED_LFP_CHANNELS
            },
            "lfp_matrix": np.stack(
                full_lfp
            ),
            "csd_matrix": np.stack(
                full_csd
            ),
            "csd_bc_matrix": np.stack(
                full_csd_bc
            ),
            "mua": np.stack(
                mua
            ),
            "mua_contacts_bc": np.stack(
                mua_contacts_bc
            ),
            "labels": labels,
            "lfp_depth_um": depth_um,
            "csd_depth_um": csd_depth_um,
            "baseline":
                baseline_processed,
            "baseline_name":
                baseline_by_condition[condition].name,
        }

    return panel_c_data, common_time_ms


# ============================================================================
# STATISTICS
# ============================================================================

def mean_and_sem(
    traces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:

    traces = np.asarray(
        traces,
        dtype=float,
    )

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


def response_mask_from_window(
    time_ms: np.ndarray,
    response_window: tuple[float, float],
) -> np.ndarray:
    """Return the explicit quantitative response mask (default 0-25 ms)."""
    time_ms = np.asarray(time_ms, dtype=float)
    mask = (
        (time_ms >= response_window[0])
        & (time_ms <= response_window[1])
    )

    if not np.any(mask):
        raise ValueError(
            f"No samples found in response window {response_window}."
        )

    return mask


def compute_trial_response_metrics(
    panel_c_data: dict,
    time_ms: np.ndarray,
    response_window: tuple[float, float],
) -> tuple[list[list[object]], list[list[object]]]:
    """
    Compute one quantitative response value per realization using ONLY
    the predefined response window.

    Metrics
    -------
    LFP:
        RMS across response-window time samples, separately at each fixed
        physical recording depth (500, 1100, 1700 um).
    CSD:
        RMS across BOTH cortical depth and response-window time samples.
        Uses the prestimulus-baseline-corrected CSD copy.
    MUA:
        Mean LFP-derived MUA envelope across recording contacts and
        response-window time samples after contact-wise baseline correction
        and clipping.

    Returns
    -------
    trial_rows, summary_rows
        Ready to write to CSV.
    """

    mask = response_mask_from_window(
        time_ms,
        response_window,
    )

    trial_rows = []
    summary_rows = []

    for condition in STIMULATED_CONDITIONS:
        condition_data = panel_c_data[condition]
        trial_ids = condition_data["labels"]

        metric_arrays = {}

        # LFP RMS at the three fixed physical depths.
        for channel in FIXED_LFP_CHANNELS:
            traces = np.asarray(
                condition_data["fixed_lfp"][channel],
                dtype=float,
            )

            values = np.sqrt(
                np.nanmean(
                    np.square(traces[:, mask]),
                    axis=1,
                )
            )

            metric_arrays[
                f"lfp_rms_{FIXED_DEPTH_UM[channel]}um"
            ] = values

        # CSD RMS across depth x time, after prestimulus baseline correction.
        csd = np.asarray(
            condition_data["csd_bc_matrix"],
            dtype=float,
        )

        csd_response = csd[:, :, mask]

        metric_arrays["csd_rms_all_depths"] = np.sqrt(
            np.nanmean(
                np.square(csd_response),
                axis=(1, 2),
            )
        )

        # Mean LFP-derived MUA envelope across recording contacts AND
        # response-window time samples. Contact-wise baseline correction
        # and clipping were performed before this step.
        mua_contacts = np.asarray(
            condition_data["mua_contacts_bc"],
            dtype=float,
        )

        mua_response = mua_contacts[:, :, mask]

        metric_arrays["mua_mean_envelope"] = np.nanmean(
            mua_response,
            axis=(1, 2),
        )

        # Trial-level table.
        for trial_index, trial_id in enumerate(trial_ids):
            row = [condition, trial_id]

            for metric_name in (
                "lfp_rms_500um",
                "lfp_rms_1100um",
                "lfp_rms_1700um",
                "csd_rms_all_depths",
                "mua_mean_envelope",
            ):
                row.append(
                    float(metric_arrays[metric_name][trial_index])
                )

            trial_rows.append(row)

        # Across-realization summary for each metric.
        for metric_name, values in metric_arrays.items():
            values = np.asarray(values, dtype=float)
            finite = values[np.isfinite(values)]

            if finite.size == 0:
                mean_value = np.nan
                sem_value = np.nan
                n_value = 0
            else:
                mean_value = float(np.nanmean(finite))
                n_value = int(finite.size)

                if n_value > 1:
                    sem_value = float(
                        np.nanstd(finite, ddof=1)
                        / np.sqrt(n_value)
                    )
                else:
                    sem_value = 0.0

            summary_rows.append(
                [
                    condition,
                    metric_name,
                    mean_value,
                    sem_value,
                    n_value,
                    response_window[0],
                    response_window[1],
                ]
            )

    return trial_rows, summary_rows


def write_response_metric_csvs(
    output_dir: Path,
    trial_rows: list[list[object]],
    summary_rows: list[list[object]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    trial_path = output_dir / "figure2_response_metrics_trial_level_0_25ms.csv"
    summary_path = output_dir / "figure2_response_metrics_summary_0_25ms.csv"

    with trial_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "condition",
                "trial",
                "lfp_rms_500um",
                "lfp_rms_1100um",
                "lfp_rms_1700um",
                "csd_rms_all_depths",
                "mua_mean_envelope",
            ]
        )
        writer.writerows(trial_rows)

    with summary_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "condition",
                "metric",
                "mean",
                "sem",
                "n",
                "response_start_ms",
                "response_end_ms",
            ]
        )
        writer.writerows(summary_rows)

    print(f"Saved: {trial_path}")
    print(f"Saved: {summary_path}")


# ============================================================================
# PLOTTING HELPERS
# ============================================================================

def add_event_markers(
    ax: plt.Axes,
    response_end_ms: float,
) -> None:

    ax.axvline(
        0,
        color="0.25",
        linestyle="--",
        linewidth=1.5,
        alpha=0.95,
        zorder=8,
    )

    ax.axvline(
        response_end_ms,
        color="0.65",
        linestyle="--",
        linewidth=1.25,
        alpha=0.90,
        zorder=8,
    )


def style_line_axis(
    ax: plt.Axes,
) -> None:

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.tick_params(
        axis="both",
        labelsize=FONT_TICKS,
    )


def set_common_line_row_limits(
    axes: np.ndarray,
    row_index: int,
    symmetric: bool,
) -> None:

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

    for axis in row_axes:
        axis.set_ylim(
            ymin,
            ymax,
        )


def get_common_csd_vmax(
    matrices: list[np.ndarray],
) -> float:
    """
    Use one symmetric CSD color scale across all four conditions
    within a panel so colors are directly comparable.
    """
    values = []

    for matrix in matrices:
        scaled_matrix = (
            np.asarray(matrix, dtype=float)
            / CSD_DISPLAY_SCALE
        )

        finite = scaled_matrix[
            np.isfinite(scaled_matrix)
        ]

        if finite.size:
            values.append(
                np.nanmax(
                    np.abs(finite)
                )
            )

    if not values:
        return 1.0

    vmax = float(
        np.nanmax(values)
    )

    if (
        not np.isfinite(vmax)
        or vmax <= 0
    ):
        vmax = 1.0

    return vmax


def plot_csd_heatmap(
    ax: plt.Axes,
    csd: np.ndarray,
    lfp: np.ndarray,
    time_ms: np.ndarray,
    depth_um: np.ndarray,
    csd_depth_um: np.ndarray,
    vmax: float,
    response_end_ms: float,
    layer_total_depth_mm: float,
    show_ylabel: bool,
) -> None:
    """
    Plot full-depth CSD heatmap following Alan's sim_plotting.py style.

    CSD is shown with a symmetric seismic scale and normalized
    depth-resolved LFP traces are overlaid in black.
    """

    csd = (
        np.asarray(
            csd,
            dtype=float,
        )
        / CSD_DISPLAY_SCALE
    )

    lfp = np.asarray(
        lfp,
        dtype=float,
    )

    time_ms = np.asarray(
        time_ms,
        dtype=float,
    )

    depth_um = np.asarray(
        depth_um,
        dtype=float,
    )

    csd_depth_um = np.asarray(
        csd_depth_um,
        dtype=float,
    )

    dz_um = float(
        np.mean(
            np.diff(depth_um)
        )
    )

    dt_ms = float(
        np.mean(
            np.diff(time_ms)
        )
    )

    extent = [
        time_ms[0] - dt_ms / 2,
        time_ms[-1] + dt_ms / 2,
        csd_depth_um[-1] + dz_um / 2,
        csd_depth_um[0] - dz_um / 2,
    ]

    image = ax.imshow(
        csd,
        aspect="auto",
        origin="upper",
        extent=extent,
        cmap="seismic",
        vmin=-vmax,
        vmax=vmax,
        interpolation="bilinear",
    )

    # --------------------------------------------------------
    # Overlay normalized depth-resolved LFP traces
    # --------------------------------------------------------

    lfp_max = np.nanmax(
        np.abs(lfp),
        axis=1,
        keepdims=True,
    )

    lfp_max[
        ~np.isfinite(lfp_max)
        | (lfp_max == 0)
    ] = 1.0

    lfp_norm = (
        lfp / lfp_max
    )

    lfp_scale = (
        dz_um * 0.45
    )

    for index in range(
        lfp.shape[0]
    ):
        ax.plot(
            time_ms,
            lfp_norm[index] * lfp_scale
            + depth_um[index],
            color="black",
            alpha=0.78,
            linewidth=LINEWIDTH_LFP_OVERLAY,
            zorder=4,
        )

    # --------------------------------------------------------
    # Electrode-depth guide lines
    # --------------------------------------------------------

    for depth in csd_depth_um:
        ax.axhline(
            depth,
            color="0.25",
            linewidth=0.30,
            alpha=0.22,
            zorder=3,
        )

    # --------------------------------------------------------
    # Cortical layer boundaries
    # --------------------------------------------------------

    for (
        layer_name,
        (
            start_frac,
            end_frac,
        ),
    ) in DEFAULT_LAYER_BOUNDARIES.items():

        start_um = (
            start_frac
            * layer_total_depth_mm
            * 1000.0
        )

        end_um = (
            end_frac
            * layer_total_depth_mm
            * 1000.0
        )

        mid_um = (
            start_um
            + end_um
        ) / 2.0

        if (
            start_um >= csd_depth_um[0]
            and start_um <= csd_depth_um[-1]
        ):
            ax.axhline(
                start_um,
                color="0.15",
                linestyle="--",
                linewidth=1.05,
                alpha=0.62,
                zorder=5,
            )

        if (
            end_um >= csd_depth_um[0]
            and end_um <= csd_depth_um[-1]
        ):
            ax.axhline(
                end_um,
                color="0.15",
                linestyle="--",
                linewidth=1.05,
                alpha=0.62,
                zorder=5,
            )

        if (
            mid_um >= csd_depth_um[0]
            and mid_um <= csd_depth_um[-1]
        ):
            ax.text(
                0.99,
                mid_um,
                layer_name,
                transform=ax.get_yaxis_transform(),
                va="center",
                ha="right",
                fontsize=FONT_LAYER,
                fontweight="bold",
                color="black",
                bbox=dict(
                    facecolor="white",
                    alpha=0.55,
                    edgecolor="none",
                    boxstyle="round,pad=0.20",
                ),
                zorder=7,
            )

    add_event_markers(
        ax,
        response_end_ms,
    )

    ax.set_ylim(
        csd_depth_um[-1] + dz_um / 2,
        csd_depth_um[0] - dz_um / 2,
    )

    ax.tick_params(
        axis="both",
        labelsize=FONT_TICKS,
    )

    if show_ylabel:
        ax.set_ylabel(
            "CSD depth\n(µm)",
            fontsize=FONT_YLABEL,
            fontweight="bold",
            labelpad=18,
        )
        # Keep the CSD y-axis label fully outside the heatmap.
        ax.yaxis.set_label_coords(-0.18, 0.50)
    else:
        # Only the first CSD panel needs depth tick labels.
        # Removing them from the other three panels gives the heatmaps
        # more horizontal room and avoids text over the data.
        ax.tick_params(
            axis="y",
            labelleft=False,
        )

    return image


def add_shared_csd_colorbar(
    fig: plt.Figure,
    axes_row: np.ndarray,
    image,
) -> None:

    colorbar = fig.colorbar(
        image,
        ax=list(axes_row),
        fraction=0.018,
        pad=0.006,
    )

    colorbar.set_label(
        "CSD (scaled a.u.)",
        fontsize=FONT_CBAR,
    )

    colorbar.ax.tick_params(
        labelsize=FONT_TICKS - 1,
        width=1.2,
        length=5,
    )

    # Values are already divided by CSD_DISPLAY_SCALE for display.
    colorbar.ax.yaxis.get_offset_text().set_visible(False)


# ============================================================================
# PANEL B
# ============================================================================

def plot_panel_b(
    panel_b_data: dict,
    time_ms: np.ndarray,
    example_trial: int,
    response_end_ms: float,
    layer_total_depth_mm: float,
    output_path: Path,
) -> None:

    fig, axes = plt.subplots(
        5,
        4,
        figsize=FIGSIZE_BC,
        sharex=True,
        gridspec_kw={
            "height_ratios":
                [1.0, 1.0, 1.0, 3.35, 1.05],
            "wspace": 0.055,
            "hspace": 0.14,
        },
        constrained_layout=False,
    )

    # Wider condition panels and reduced horizontal whitespace.
    # Room is reserved at the right for the shared CSD colorbar.
    fig.subplots_adjust(
        left=0.065,
        right=0.965,
        bottom=0.07,
        top=0.90,
        wspace=0.055,
        hspace=0.14,
    )

    # One common CSD scale across all conditions.
    csd_vmax = get_common_csd_vmax(
        [
            panel_b_data[condition]["trial"]["csd_bc_matrix"]
            for condition in STIMULATED_CONDITIONS
        ]
    )

    last_image = None

    for column, condition in enumerate(
        STIMULATED_CONDITIONS
    ):

        color = CONDITION_COLORS[
            condition
        ]

        trial = panel_b_data[
            condition
        ]["trial"]

        baseline = panel_b_data[
            condition
        ]["baseline"]

        # --------------------------------------------------------
        # Rows 0-2: fixed-depth LFP
        # --------------------------------------------------------

        for row, channel in enumerate(
            FIXED_LFP_CHANNELS
        ):

            ax = axes[
                row,
                column,
            ]

            ax.plot(
                time_ms,
                trial["fixed_lfp"][channel],
                color=color,
                linewidth=LINEWIDTH_SIGNAL_B,
                label=condition,
            )

            ax.plot(
                time_ms,
                baseline["fixed_lfp"][channel],
                color=CONDITION_COLORS["Baseline"],
                linestyle="--",
                linewidth=LINEWIDTH_BASELINE,
                alpha=0.9,
                label="Matched baseline",
            )

            add_event_markers(
                ax,
                response_end_ms,
            )

            style_line_axis(
                ax
            )

            if row == 0:
                ax.set_title(
                    condition,
                    color=color,
                    fontsize=FONT_CONDITION,
                    fontweight="bold",
                    pad=3,
                )

                ax.legend(
                    loc="upper left",
                    fontsize=FONT_LEGEND - 2,
                    frameon=False,
                    handlelength=1.55,
                    labelspacing=0.22,
                    borderaxespad=0.10,
                    columnspacing=0.8,
                )

            if column == 0:
                depth_um = FIXED_DEPTH_UM[
                    channel
                ]

                layer = FIXED_DEPTH_LAYER[
                    channel
                ]

                ax.set_ylabel(
                    f"LFP {depth_um} µm\n({layer}, a.u.)",
                    fontsize=FONT_YLABEL,
                    fontweight="bold",
                    labelpad=10,
                )
                # Use one fixed label position for all three LFP rows so
                # 500, 1100, and 1700 µm labels are vertically aligned.
                ax.yaxis.set_label_coords(-0.18, 0.50)

        # --------------------------------------------------------
        # Row 3: full-depth CSD heatmap
        # --------------------------------------------------------

        csd_ax = axes[
            3,
            column,
        ]

        last_image = plot_csd_heatmap(
            ax=csd_ax,
            csd=trial["csd_bc_matrix"],
            lfp=trial["lfp_matrix"],
            time_ms=time_ms,
            depth_um=trial["lfp_depth_um"],
            csd_depth_um=trial["csd_depth_um"],
            vmax=csd_vmax,
            response_end_ms=response_end_ms,
            layer_total_depth_mm=layer_total_depth_mm,
            show_ylabel=(column == 0),
        )

        # --------------------------------------------------------
        # Row 4: population MUA envelope
        # --------------------------------------------------------

        mua_ax = axes[
            4,
            column,
        ]

        mua_ax.plot(
            time_ms,
            trial["mua"],
            color=color,
            linewidth=LINEWIDTH_SIGNAL_B,
            label=condition,
        )

        mua_ax.plot(
            time_ms,
            baseline["mua"],
            color=CONDITION_COLORS["Baseline"],
            linestyle="--",
            linewidth=LINEWIDTH_BASELINE,
            alpha=0.9,
            label="Matched baseline",
        )

        add_event_markers(
            mua_ax,
            response_end_ms,
        )

        style_line_axis(
            mua_ax
        )

        mua_ax.set_xlabel(
            "Time from stimulus (ms)",
            fontsize=FONT_XLABEL,
            fontweight="bold",
        )

        if column == 0:
            mua_ax.set_ylabel(
                "MUA envelope\n(a.u.)",
                fontsize=FONT_YLABEL,
                fontweight="bold",
                labelpad=10,
            )
            mua_ax.yaxis.set_label_coords(-0.18, 0.50)

    # Common LFP and MUA y-limits across conditions.
    for row in (0, 1, 2):
        set_common_line_row_limits(
            axes,
            row,
            symmetric=True,
        )

    set_common_line_row_limits(
        axes,
        4,
        symmetric=False,
    )

    if last_image is not None:
        add_shared_csd_colorbar(
            fig,
            axes[3, :],
            last_image,
        )

    fig.suptitle(
        "Supplementary Figure — Representative network realization",
        fontsize=FONT_SUPTITLE,
        fontweight="bold",
        y=0.995,
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    png_path = output_path.with_suffix(".png")
    pdf_path = output_path.with_suffix(".pdf")
    svg_path = output_path.with_suffix(".svg")

    fig.savefig(
        png_path,
        dpi=600,
        bbox_inches="tight",
        facecolor="white",
    )

    fig.savefig(
        pdf_path,
        bbox_inches="tight",
        facecolor="white",
    )

    fig.savefig(
        svg_path,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(
        fig
    )

    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")
    print(f"Saved: {svg_path}")


# ============================================================================
# PANEL C
# ============================================================================

def plot_panel_c(
    panel_c_data: dict,
    time_ms: np.ndarray,
    response_end_ms: float,
    layer_total_depth_mm: float,
    output_path: Path,
) -> None:

    fig, axes = plt.subplots(
        5,
        4,
        figsize=FIGSIZE_BC,
        sharex=True,
        gridspec_kw={
            "height_ratios":
                [1.0, 1.0, 1.0, 3.35, 1.05],
            "wspace": 0.055,
            "hspace": 0.14,
        },
        constrained_layout=False,
    )

    # Wider condition panels and reduced horizontal whitespace.
    # Room is reserved at the right for the shared CSD colorbar.
    fig.subplots_adjust(
        left=0.065,
        right=0.965,
        bottom=0.07,
        top=0.90,
        wspace=0.055,
        hspace=0.14,
    )

    # Compute mean CSD first so one shared color scale can be used.
    mean_csd_by_condition = {}

    mean_lfp_matrix_by_condition = {}

    for condition in STIMULATED_CONDITIONS:
        mean_csd_by_condition[condition] = np.nanmean(
            panel_c_data[condition]["csd_bc_matrix"],
            axis=0,
        )

        mean_lfp_matrix_by_condition[condition] = np.nanmean(
            panel_c_data[condition]["lfp_matrix"],
            axis=0,
        )

    csd_vmax = get_common_csd_vmax(
        [
            mean_csd_by_condition[condition]
            for condition in STIMULATED_CONDITIONS
        ]
    )

    last_image = None

    for column, condition in enumerate(
        STIMULATED_CONDITIONS
    ):

        color = CONDITION_COLORS[
            condition
        ]

        condition_data = panel_c_data[
            condition
        ]

        n_datasets = len(
            condition_data["labels"]
        )

        baseline = condition_data[
            "baseline"
        ]

        # --------------------------------------------------------
        # Rows 0-2: fixed-depth LFP mean +/- SEM
        # --------------------------------------------------------

        for row, channel in enumerate(
            FIXED_LFP_CHANNELS
        ):

            ax = axes[
                row,
                column,
            ]

            mean, sem = mean_and_sem(
                condition_data["fixed_lfp"][channel]
            )

            ax.plot(
                time_ms,
                mean,
                color=color,
                linewidth=LINEWIDTH_SIGNAL_C,
                label="Mean",
                zorder=3,
            )

            ax.fill_between(
                time_ms,
                mean - sem,
                mean + sem,
                color=color,
                alpha=SEM_ALPHA,
                linewidth=0,
                label="± SEM",
                zorder=1,
            )

            ax.plot(
                time_ms,
                baseline["fixed_lfp"][channel],
                color=CONDITION_COLORS["Baseline"],
                linestyle="--",
                linewidth=LINEWIDTH_BASELINE,
                alpha=0.9,
                label="Matched baseline",
                zorder=2,
            )

            add_event_markers(
                ax,
                response_end_ms,
            )

            style_line_axis(
                ax
            )

            if row == 0:
                ax.set_title(
                    f"{condition}\n(n={n_datasets})",
                    color=color,
                    fontsize=FONT_CONDITION,
                    fontweight="bold",
                    pad=3,
                )

                # No legend in the main mean ± SEM figure.
                # Mean, ± SEM, and matched-baseline encodings are defined
                # in the Figure 2 caption to avoid overlap with the traces.

            if column == 0:
                depth_um = FIXED_DEPTH_UM[
                    channel
                ]

                layer = FIXED_DEPTH_LAYER[
                    channel
                ]

                ax.set_ylabel(
                    f"LFP {depth_um} µm\n({layer}, a.u.)",
                    fontsize=FONT_YLABEL,
                    fontweight="bold",
                    labelpad=10,
                )
                # Use one fixed label position for all three LFP rows so
                # 500, 1100, and 1700 µm labels are vertically aligned.
                ax.yaxis.set_label_coords(-0.18, 0.50)

        # --------------------------------------------------------
        # Row 3: mean full-depth CSD heatmap
        # --------------------------------------------------------

        csd_ax = axes[
            3,
            column,
        ]

        last_image = plot_csd_heatmap(
            ax=csd_ax,
            csd=mean_csd_by_condition[condition],
            lfp=mean_lfp_matrix_by_condition[condition],
            time_ms=time_ms,
            depth_um=condition_data["lfp_depth_um"],
            csd_depth_um=condition_data["csd_depth_um"],
            vmax=csd_vmax,
            response_end_ms=response_end_ms,
            layer_total_depth_mm=layer_total_depth_mm,
            show_ylabel=(column == 0),
        )

        # --------------------------------------------------------
        # Row 4: MUA mean +/- SEM
        # --------------------------------------------------------

        mua_ax = axes[
            4,
            column,
        ]

        mua_mean, mua_sem = mean_and_sem(
            condition_data["mua"]
        )

        mua_ax.plot(
            time_ms,
            mua_mean,
            color=color,
            linewidth=LINEWIDTH_SIGNAL_C,
            label="Mean",
            zorder=3,
        )

        mua_ax.fill_between(
            time_ms,
            mua_mean - mua_sem,
            mua_mean + mua_sem,
            color=color,
            alpha=SEM_ALPHA,
            linewidth=0,
            zorder=1,
        )

        mua_ax.plot(
            time_ms,
            baseline["mua"],
            color=CONDITION_COLORS["Baseline"],
            linestyle="--",
            linewidth=LINEWIDTH_BASELINE,
            alpha=0.9,
            zorder=2,
        )

        add_event_markers(
            mua_ax,
            response_end_ms,
        )

        style_line_axis(
            mua_ax
        )

        mua_ax.set_xlabel(
            "Time from stimulus (ms)",
            fontsize=FONT_XLABEL,
            fontweight="bold",
        )

        if column == 0:
            mua_ax.set_ylabel(
                "MUA envelope\n(a.u.)",
                fontsize=FONT_YLABEL,
                fontweight="bold",
                labelpad=10,
            )
            mua_ax.yaxis.set_label_coords(-0.18, 0.50)

    for row in (0, 1, 2):
        set_common_line_row_limits(
            axes,
            row,
            symmetric=True,
        )

    set_common_line_row_limits(
        axes,
        4,
        symmetric=False,
    )

    if last_image is not None:
        add_shared_csd_colorbar(
            fig,
            axes[3, :],
            last_image,
        )

    realization_counts = [
        len(
            panel_c_data[condition]["labels"]
        )
        for condition in STIMULATED_CONDITIONS
    ]

    if len(set(realization_counts)) == 1:
        count_text = str(
            realization_counts[0]
        )
    else:
        count_text = "/".join(
            str(count)
            for count in realization_counts
        )

    fig.suptitle(
        f"B  Mean ± SEM across {count_text} independent realizations",
        fontsize=FONT_SUPTITLE,
        fontweight="bold",
        y=0.995,
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    png_path = output_path.with_suffix(".png")
    pdf_path = output_path.with_suffix(".pdf")
    svg_path = output_path.with_suffix(".svg")

    fig.savefig(
        png_path,
        dpi=600,
        bbox_inches="tight",
        facecolor="white",
    )

    fig.savefig(
        pdf_path,
        bbox_inches="tight",
        facecolor="white",
    )

    fig.savefig(
        svg_path,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(
        fig
    )

    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")
    print(f"Saved: {svg_path}")


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Generate final Figure 2 Panels B and C using fixed-depth LFP, "
            "full-depth CSD heatmaps, and total LFP-derived MUA envelopes."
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
        default=Path(
            "sim_figures/figure2_FINAL_CSD_heatmap"
        ),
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
    )

    parser.add_argument(
        "--tmin",
        type=float,
        default=-25.0,
    )

    parser.add_argument(
        "--tmax",
        type=float,
        default=50.0,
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
        default=25.0,
        help=(
            "End of predefined quantitative response window. "
            "Default: 25 ms."
        ),
    )

    parser.add_argument(
        "--total-depth-mm",
        type=float,
        default=1.9,
        help=(
            "Physical span of 20 LFP contacts at 100-um spacing. "
            "Used for CSD spatial differentiation."
        ),
    )

    parser.add_argument(
        "--layer-total-depth-mm",
        type=float,
        default=2.0,
        help=(
            "Full modeled cortical depth used to place normalized "
            "layer boundaries from sim_plotting.py."
        ),
    )

    parser.add_argument(
        "--max-trials",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--clip-mua-at-zero",
        action="store_true",
        help=(
            "Deprecated compatibility flag. The established LFP-derived "
            "MUA method always clips negative post-baseline values to zero."
        ),
    )

    args = parser.parse_args()

    plot_window = (
        args.tmin,
        args.tmax,
    )

    baseline_window = (
        args.baseline_start,
        args.baseline_end,
    )

    response_window = (
        args.response_start,
        args.response_end,
    )

    if args.tmin >= args.tmax:
        raise ValueError(
            "--tmin must be smaller than --tmax."
        )

    if args.baseline_start >= args.baseline_end:
        raise ValueError(
            "--baseline-start must be smaller than --baseline-end."
        )

    if args.response_start >= args.response_end:
        raise ValueError(
            "--response-start must be smaller than --response-end."
        )

    stimulated_index, baseline_groups = build_dataset_index(
        args.data_dir
    )

    baseline_by_condition = get_condition_baseline_paths(
        baseline_groups
    )

    trial_ids_by_condition = get_condition_trial_ids(
        stimulated_index,
        max_trials=args.max_trials,
    )

    print(
        "\nTrials used independently for each condition:"
    )

    for condition in STIMULATED_CONDITIONS:
        trial_ids = trial_ids_by_condition[
            condition
        ]

        print(
            f"  {condition:10s}: "
            f"n={len(trial_ids)} {trial_ids}"
        )

        print(
            f"      baseline: "
            f"{baseline_by_condition[condition]}"
        )

    # Representative trial must exist in all four conditions.
    if args.example_trial is None:

        common_ids = set.intersection(
            *(
                set(
                    stimulated_index[
                        condition
                    ].keys()
                )
                for condition
                in STIMULATED_CONDITIONS
            )
        )

        if not common_ids:
            raise ValueError(
                "No common example trial exists across "
                "all four conditions."
            )

        example_trial = min(
            common_ids
        )

    else:
        example_trial = (
            args.example_trial
        )

    for condition in STIMULATED_CONDITIONS:

        if (
            example_trial
            not in stimulated_index[
                condition
            ]
        ):
            raise ValueError(
                f"Example trial {example_trial} "
                f"is missing from {condition}."
            )

    print(
        f"\nPanel B example trial: {example_trial}"
    )

    print(
        "Fixed LFP depths:"
    )

    for channel in FIXED_LFP_CHANNELS:

        print(
            f"  channel {channel:2d}: "
            f"{FIXED_DEPTH_UM[channel]} µm "
            f"({FIXED_DEPTH_LAYER[channel]})"
        )

    print(
        f"Display window: "
        f"{args.tmin:g} to {args.tmax:g} ms"
    )

    print(
        f"Quantitative response window: "
        f"{response_window[0]:g} to "
        f"{response_window[1]:g} ms post-stimulus"
    )

    print(
        "CSD display: full cortical depth heatmap "
        "with normalized LFP overlays."
    )

    print(
        "MUA method: total extracellular LFP at all contacts -> "
        "4th-order zero-phase Butterworth high-pass 300 Hz -> "
        "rectification -> Gaussian sigma=1 ms -> contact-wise -50 to 0 ms "
        "baseline correction -> clip <0 -> contact average"
    )

    # ------------------------------------------------------------------------
    # Panel B
    # ------------------------------------------------------------------------

    panel_b_data, panel_b_time = prepare_panel_b(
        stimulated_index=stimulated_index,
        baseline_by_condition=baseline_by_condition,
        example_trial=example_trial,
        sampling_rate=args.sampling_rate,
        stimulus_onset_ms=args.stim_onset_ms,
        total_depth_mm=args.total_depth_mm,
        plot_window=plot_window,
        baseline_window=baseline_window,
        clip_mua_at_zero=args.clip_mua_at_zero,
    )

    plot_panel_b(
        panel_b_data=panel_b_data,
        time_ms=panel_b_time,
        example_trial=example_trial,
        response_end_ms=args.response_end,
        layer_total_depth_mm=args.layer_total_depth_mm,
        output_path=(
            args.output_dir
            / "figure2_SUPPLEMENTARY_representative_CSD_heatmap.png"
        ),
    )

    # ------------------------------------------------------------------------
    # Panel C
    # ------------------------------------------------------------------------

    panel_c_data, panel_c_time = prepare_panel_c(
        stimulated_index=stimulated_index,
        baseline_by_condition=baseline_by_condition,
        trial_ids_by_condition=trial_ids_by_condition,
        sampling_rate=args.sampling_rate,
        stimulus_onset_ms=args.stim_onset_ms,
        total_depth_mm=args.total_depth_mm,
        plot_window=plot_window,
        baseline_window=baseline_window,
        clip_mua_at_zero=args.clip_mua_at_zero,
    )

    # --------------------------------------------------------------------
    # EXPLICIT QUANTITATIVE RESPONSE ANALYSIS: ONLY 0-25 ms by default.
    # This is separate from the broader -25 to +50 ms display window.
    # --------------------------------------------------------------------

    trial_metric_rows, summary_metric_rows = compute_trial_response_metrics(
        panel_c_data=panel_c_data,
        time_ms=panel_c_time,
        response_window=response_window,
    )

    write_response_metric_csvs(
        output_dir=args.output_dir,
        trial_rows=trial_metric_rows,
        summary_rows=summary_metric_rows,
    )

    print("\nConfirmed quantitative mask:")
    print(
        f"  response_start={response_window[0]:g} ms, "
        f"response_end={response_window[1]:g} ms"
    )
    print(
        "  LFP metric: RMS over response-window time samples at fixed depths"
    )
    print(
        "  CSD metric: RMS over response-window time x all CSD depths"
    )
    print(
        "  MUA metric: mean LFP-derived envelope over recording contacts x "
        "response-window time samples"
    )

    plot_panel_c(
        panel_c_data=panel_c_data,
        time_ms=panel_c_time,
        response_end_ms=args.response_end,
        layer_total_depth_mm=args.layer_total_depth_mm,
        output_path=(
            args.output_dir
            / "figure2_MAIN_panel_C_mean_sem_CSD_heatmap.png"
        ),
    )

    print(
        "\nFigure 2 main Panel C + supplementary representative panel completed."
    )

    print(
        "Final structure:"
    )

    print(
        "  - LFP at 500, 1100, and 1700 µm"
    )

    print(
        "  - full-depth CSD heatmap"
    )

    print(
        "  - total LFP-derived MUA envelope"
    )

    print(
        "  - quantitative response window 0-25 ms"
    )

    print(
        "  - display window -25 to +50 ms"
    )

    print(
        "  - CSD DISPLAY uses -50 to 0 ms prestimulus baseline correction "
        "independently at each cortical depth"
    )

    print(
        "  - CSD DISPLAY and CSD QUANTITATIVE metric use the SAME "
        "baseline-corrected CSD; quantification uses ONLY the 0-25 ms window"
    )


if __name__ == "__main__":
    main()