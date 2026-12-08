#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sim_utils import compute_csd_from_lfp, load_simdata

STIMULATED_CONDITIONS = ["Peak", "Mid", "Low", "Off-best"]

CONDITION_COLORS = {
    "Peak": "red",
    "Mid": "tab:orange",
    "Low": "green",
    "Off-best": "blue",
}

CONDITION_BASELINE_NAMES = {
    "peak_baseline",
    "mid_baseline",
    "low_baseline",
    "off_best_baseline",
}

DEFAULT_LAYER_BOUNDARIES = {
    "L1": (0.00, 0.05),
    "L2": (0.05, 0.08),
    "L3": (0.08, 0.48),
    "L4": (0.48, 0.63),
    "L5A": (0.63, 0.67),
    "L5B": (0.67, 0.78),
    "L6": (0.78, 1.00),
}

CSD_DISPLAY_SCALE = 1e8

FONT_TITLE = 28
FONT_CONDITION = 24
FONT_AXIS = 20
FONT_TICKS = 18
FONT_LAYER = 15
FONT_CBAR = 18
LINEWIDTH_LFP_OVERLAY = 0.8


def find_dataset_folders(root_dir: Path):
    root_dir = Path(root_dir)
    if not root_dir.exists():
        raise FileNotFoundError(root_dir)
    return sorted(p.parent for p in root_dir.rglob("simData.pkl"))


def parse_stimulated_dataset(dataset_dir: Path):
    name = dataset_dir.name.lower()
    patterns = [
        ("Off-best", r"^off[_-]?best[_-]?trial[_-]?(\d+)$"),
        ("Peak", r"^peak[_-]?trial[_-]?(\d+)$"),
        ("Mid", r"^mid[_-]?trial[_-]?(\d+)$"),
        ("Low", r"^low[_-]?trial[_-]?(\d+)$"),
    ]
    for condition, pattern in patterns:
        m = re.match(pattern, name)
        if m:
            return condition, int(m.group(1))
    return None


def build_stimulated_index(data_dir: Path):
    index = {c: {} for c in STIMULATED_CONDITIONS}
    for dataset_dir in find_dataset_folders(data_dir):
        if dataset_dir.name.lower() in CONDITION_BASELINE_NAMES:
            continue
        parsed = parse_stimulated_dataset(dataset_dir)
        if parsed is None:
            continue
        condition, trial_id = parsed
        index[condition][trial_id] = dataset_dir
    for condition in STIMULATED_CONDITIONS:
        if not index[condition]:
            raise ValueError(f"No trials found for {condition}.")
    return index


def align_time_to_stimulus(time_ms, stim_onset_ms):
    return np.asarray(time_ms, dtype=float) - float(stim_onset_ms)


def make_common_time_vector(fs, tmin, tmax):
    dt_ms = 1000.0 / fs
    return np.arange(tmin, tmax + dt_ms / 2.0, dt_ms)


def baseline_correct_matrix(matrix_depth_time, time_ms, start=-50.0, end=0.0):
    matrix = np.asarray(matrix_depth_time, dtype=float)
    time_ms = np.asarray(time_ms, dtype=float)
    mask = (time_ms >= start) & (time_ms < end)
    if not np.any(mask):
        raise ValueError(
            f"No baseline samples in [{start}, {end}) ms; "
            f"available {time_ms.min():.3f} to {time_ms.max():.3f} ms."
        )
    baseline = np.nanmean(matrix[:, mask], axis=1, keepdims=True)
    return matrix - baseline


def interpolate_trace(source_time_ms, source_trace, target_time_ms):
    return np.interp(
        np.asarray(target_time_ms, dtype=float),
        np.asarray(source_time_ms, dtype=float),
        np.asarray(source_trace, dtype=float),
        left=np.nan,
        right=np.nan,
    )


def interpolate_matrix(source_time_ms, matrix_depth_time, target_time_ms):
    return np.stack(
        [interpolate_trace(source_time_ms, row, target_time_ms)
         for row in np.asarray(matrix_depth_time)],
        axis=0,
    )


def load_csd_dataset(
    dataset_dir: Path,
    fs: float,
    stim_onset_ms: float,
    total_depth_mm: float,
    common_time_ms: np.ndarray,
    baseline_start_ms: float,
    baseline_end_ms: float,
):
    print(f"[LOAD/CSD] {dataset_dir.name}")

    sim_data = load_simdata(dataset_dir)
    if "LFP" not in sim_data:
        raise KeyError(f"{dataset_dir} missing simData['LFP'].")

    raw_lfp = np.asarray(sim_data["LFP"], dtype=float)

    result = compute_csd_from_lfp(
        raw_lfp,
        sampling_rate=fs,
        total_depth_mm=total_depth_mm,
    )

    time_ms = align_time_to_stimulus(result["time_ms"], stim_onset_ms)

    lfp = baseline_correct_matrix(
        result["lfp"], time_ms, baseline_start_ms, baseline_end_ms
    )
    csd = baseline_correct_matrix(
        result["csd"], time_ms, baseline_start_ms, baseline_end_ms
    )

    lfp = interpolate_matrix(time_ms, lfp, common_time_ms)
    csd = interpolate_matrix(time_ms, csd, common_time_ms)

    return {
        "lfp": lfp,
        "csd": csd,
        "depth_um": np.asarray(result["depth_um"], dtype=float),
        "csd_depth_um": np.asarray(result["csd_depth_um"], dtype=float),
    }


def add_event_markers(ax, response_end_ms):
    ax.axvline(
        0,
        color="0.25",
        linestyle="--",
        linewidth=1.4,
        alpha=0.95,
        zorder=8,
    )
    ax.axvline(
        response_end_ms,
        color="0.65",
        linestyle="--",
        linewidth=1.15,
        alpha=0.9,
        zorder=8,
    )


def get_common_vmax(csd_matrices):
    vals = []
    for matrix in csd_matrices:
        scaled = np.asarray(matrix, dtype=float) / CSD_DISPLAY_SCALE
        finite = scaled[np.isfinite(scaled)]
        if finite.size:
            vals.append(np.nanmax(np.abs(finite)))
    if not vals:
        return 1.0
    vmax = float(np.nanmax(vals))
    return 1.0 if (not np.isfinite(vmax) or vmax <= 0) else vmax


def plot_csd_heatmap(
    ax,
    csd,
    lfp,
    time_ms,
    depth_um,
    csd_depth_um,
    vmax,
    response_end_ms,
    layer_total_depth_mm,
    show_ylabel=False,
):
    csd = np.asarray(csd, dtype=float) / CSD_DISPLAY_SCALE
    lfp = np.asarray(lfp, dtype=float)
    time_ms = np.asarray(time_ms, dtype=float)
    depth_um = np.asarray(depth_um, dtype=float)
    csd_depth_um = np.asarray(csd_depth_um, dtype=float)

    dz_um = float(np.mean(np.diff(depth_um)))
    dt_ms = float(np.mean(np.diff(time_ms)))

    extent = [
        time_ms[0] - dt_ms / 2,
        time_ms[-1] + dt_ms / 2,
        csd_depth_um[-1] + dz_um / 2,
        csd_depth_um[0] - dz_um / 2,
    ]

    im = ax.imshow(
        csd,
        aspect="auto",
        origin="upper",
        extent=extent,
        cmap="seismic",
        vmin=-vmax,
        vmax=vmax,
        interpolation="bilinear",
    )

    lfp_max = np.nanmax(np.abs(lfp), axis=1, keepdims=True)
    lfp_max[(~np.isfinite(lfp_max)) | (lfp_max == 0)] = 1.0
    lfp_norm = lfp / lfp_max
    lfp_scale = dz_um * 0.45

    for i in range(lfp.shape[0]):
        ax.plot(
            time_ms,
            lfp_norm[i] * lfp_scale + depth_um[i],
            color="black",
            linewidth=LINEWIDTH_LFP_OVERLAY,
            alpha=0.78,
            zorder=4,
        )

    for d in csd_depth_um:
        ax.axhline(d, color="0.25", linewidth=0.28, alpha=0.20, zorder=3)

    for layer_name, (start_frac, end_frac) in DEFAULT_LAYER_BOUNDARIES.items():
        start_um = start_frac * layer_total_depth_mm * 1000.0
        end_um = end_frac * layer_total_depth_mm * 1000.0
        mid_um = (start_um + end_um) / 2.0

        if csd_depth_um[0] <= start_um <= csd_depth_um[-1]:
            ax.axhline(
                start_um, color="0.15", linestyle="--",
                linewidth=1.0, alpha=0.60, zorder=5
            )

        if csd_depth_um[0] <= end_um <= csd_depth_um[-1]:
            ax.axhline(
                end_um, color="0.15", linestyle="--",
                linewidth=1.0, alpha=0.60, zorder=5
            )

        if csd_depth_um[0] <= mid_um <= csd_depth_um[-1]:
            ax.text(
                0.985,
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
                    alpha=0.58,
                    edgecolor="none",
                    boxstyle="round,pad=0.18",
                ),
                zorder=7,
            )

    add_event_markers(ax, response_end_ms)

    ax.set_ylim(
        csd_depth_um[-1] + dz_um / 2,
        csd_depth_um[0] - dz_um / 2,
    )

    ax.set_xlabel(
        "Time from stimulus (ms)",
        fontsize=FONT_AXIS,
        fontweight="bold",
    )

    if show_ylabel:
        ax.set_ylabel(
            "CSD depth (µm)",
            fontsize=FONT_AXIS,
            fontweight="bold",
        )

    ax.tick_params(axis="both", labelsize=FONT_TICKS)

    return im


def save_all(fig, output_base: Path):
    output_base.parent.mkdir(parents=True, exist_ok=True)

    png = output_base.with_suffix(".png")
    pdf = output_base.with_suffix(".pdf")
    svg = output_base.with_suffix(".svg")

    fig.savefig(png, dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    fig.savefig(svg, bbox_inches="tight", facecolor="white")

    print("Saved:")
    print(" ", png)
    print(" ", pdf)
    print(" ", svg)


def main():
    parser = argparse.ArgumentParser(
        description="Figure 2C: mean full-depth CSD heatmaps across realizations only."
    )
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--stim-onset-ms", type=float, required=True)
    parser.add_argument("--sampling-rate", type=float, default=10000.0)
    parser.add_argument("--tmin", type=float, default=-25.0)
    parser.add_argument("--tmax", type=float, default=50.0)
    parser.add_argument("--baseline-start", type=float, default=-50.0)
    parser.add_argument("--baseline-end", type=float, default=0.0)
    parser.add_argument("--response-end", type=float, default=25.0)
    parser.add_argument("--total-depth-mm", type=float, default=1.9)
    parser.add_argument("--layer-total-depth-mm", type=float, default=2.0)
    parser.add_argument("--max-trials", type=int, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("sim_figures/figure2_CSD_only"),
    )
    args = parser.parse_args()

    stimulated_index = build_stimulated_index(args.data_dir)

    trial_ids_by_condition = {}
    for condition in STIMULATED_CONDITIONS:
        ids = sorted(stimulated_index[condition].keys())
        if args.max_trials is not None:
            ids = ids[:args.max_trials]
        trial_ids_by_condition[condition] = ids
        print(f"{condition:10s}: n={len(ids)} {ids}")

    print(f"Display window: {args.tmin:g} to {args.tmax:g} ms")
    print(f"Quantitative response window: 0 to {args.response_end:g} ms")

    common_time_ms = make_common_time_vector(
        args.sampling_rate, args.tmin, args.tmax
    )

    mean_data = {}

    for condition in STIMULATED_CONDITIONS:
        csd_trials = []
        lfp_trials = []
        depth_um = None
        csd_depth_um = None
        used = []

        for trial_id in trial_ids_by_condition[condition]:
            try:
                d = load_csd_dataset(
                    stimulated_index[condition][trial_id],
                    args.sampling_rate,
                    args.stim_onset_ms,
                    args.total_depth_mm,
                    common_time_ms,
                    args.baseline_start,
                    args.baseline_end,
                )

                csd_trials.append(d["csd"])
                lfp_trials.append(d["lfp"])
                depth_um = d["depth_um"]
                csd_depth_um = d["csd_depth_um"]
                used.append(trial_id)

            except Exception as exc:
                print(
                    f"[WARNING] skipping {condition} trial {trial_id}: {exc}"
                )

        if not csd_trials:
            raise RuntimeError(
                f"No valid CSD trials remained for {condition}."
            )

        mean_data[condition] = {
            "csd": np.nanmean(np.stack(csd_trials), axis=0),
            "lfp": np.nanmean(np.stack(lfp_trials), axis=0),
            "depth_um": depth_um,
            "csd_depth_um": csd_depth_um,
            "n": len(used),
        }

    vmax = get_common_vmax(
        [mean_data[c]["csd"] for c in STIMULATED_CONDITIONS]
    )

    fig, axes = plt.subplots(
        1, 4,
        figsize=(18.5, 6.8),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )

    last_im = None
    for col, condition in enumerate(STIMULATED_CONDITIONS):
        ax = axes[col]
        d = mean_data[condition]

        last_im = plot_csd_heatmap(
            ax=ax,
            csd=d["csd"],
            lfp=d["lfp"],
            time_ms=common_time_ms,
            depth_um=d["depth_um"],
            csd_depth_um=d["csd_depth_um"],
            vmax=vmax,
            response_end_ms=args.response_end,
            layer_total_depth_mm=args.layer_total_depth_mm,
            show_ylabel=(col == 0),
        )

        ax.set_title(
            f"{condition}\n(n={d['n']})",
            color=CONDITION_COLORS[condition],
            fontsize=FONT_CONDITION,
            fontweight="bold",
            pad=10,
        )

    cbar = fig.colorbar(
        last_im,
        ax=list(axes),
        fraction=0.025,
        pad=0.018,
    )
    cbar.set_label("CSD (scaled a.u.)", fontsize=FONT_CBAR)
    cbar.ax.tick_params(labelsize=FONT_TICKS - 1)
    cbar.ax.yaxis.get_offset_text().set_visible(False)

    counts = [mean_data[c]["n"] for c in STIMULATED_CONDITIONS]
    count_text = str(counts[0]) if len(set(counts)) == 1 else "/".join(map(str, counts))

    fig.suptitle(
        f"C  Mean CSD across {count_text} independent realizations",
        fontsize=FONT_TITLE,
        fontweight="bold",
    )

    save_all(fig, args.output_dir / "figure2_panel_C_CSD_only")
    plt.close(fig)


if __name__ == "__main__":
    main()