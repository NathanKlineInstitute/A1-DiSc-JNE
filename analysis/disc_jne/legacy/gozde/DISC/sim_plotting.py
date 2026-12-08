from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.stats import f_oneway
from matplotlib.colors import to_hex
from pylab import plot, xlim, ylim, xlabel, ylabel, gca


def plot_lfp(
    lfp,
    time_ms,
    depth_um,
    dataset_name=None,
    out_dir="sim_figures/lfp",
):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lfp = np.asarray(lfp)
    time_ms = np.asarray(time_ms)
    depth_um = np.asarray(depth_um)

    n_depths = lfp.shape[0]
    dz_um = np.mean(np.diff(depth_um))

    lfp_max = np.nanmax(np.abs(lfp), axis=1, keepdims=True)
    lfp_max[lfp_max == 0] = 1

    lfp_norm = lfp / lfp_max
    scale = dz_um * 0.5

    fig, ax = plt.subplots(figsize=(12, 6))

    for i in range(n_depths):
        ax.plot(time_ms, lfp_norm[i] * scale + depth_um[i], color="k", linewidth=0.8, alpha=0.8)

    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Depth (µm)")
    ax.set_title(f"LFP by depth - {dataset_name}")
    ax.invert_yaxis()

    plt.tight_layout()

    safe_name = str(dataset_name).replace("/", "_")
    out_path = out_dir / f"lfp_{safe_name}.png"

    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {out_path}")

def plot_csd(
    csd_result,
    dataset_name=None,
    out_dir="sim_figures/csd",
    total_depth_mm=2.0,
    layer_boundaries=None,
):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csd = np.asarray(csd_result["csd"])
    lfp = np.asarray(csd_result["lfp"])
    time_ms = np.asarray(csd_result["time_ms"])
    depth_um = np.asarray(csd_result["depth_um"])
    csd_depth_um = np.asarray(csd_result["csd_depth_um"])

    n_depths = lfp.shape[0]
    dz_um = np.mean(np.diff(depth_um))
    dt_ms = np.mean(np.diff(time_ms))

    fig, ax = plt.subplots(figsize=(12, 6))

    vmax = np.nanmax(np.abs(csd))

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

    for d in csd_depth_um:
        ax.axhline(d, linewidth=0.3, alpha=0.4)

    fig.colorbar(im, ax=ax, label="CSD (a.u.)")

    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Depth (µm)")
    ax.set_title(f"CSD & LFP - {dataset_name}")

    lfp_max = np.nanmax(np.abs(lfp), axis=1, keepdims=True)
    lfp_max[lfp_max == 0] = 1
    lfp_norm = lfp / lfp_max
    lfp_scale = dz_um * 0.5

    for i in range(n_depths):
        ax.plot(time_ms, lfp_norm[i] * lfp_scale + depth_um[i], color="k", alpha=0.7, linewidth=0.6)

    if layer_boundaries is None:
        layer_boundaries = {
            "L1": (0.00, 0.05),
            "L2": (0.05, 0.08),
            "L3": (0.08, 0.48),
            "L4": (0.48, 0.63),
            "L5A": (0.63, 0.67),
            "L5B": (0.67, 0.78),
            "L6": (0.78, 1.00),
        }

    for layer_name, (start_frac, end_frac) in layer_boundaries.items():
        start_um = start_frac * total_depth_mm * 1000
        end_um = end_frac * total_depth_mm * 1000
        mid_um = (start_um + end_um) / 2

        ax.axhline(start_um, linestyle="--", linewidth=1.0, alpha=0.7)
        ax.axhline(end_um, linestyle="--", linewidth=1.0, alpha=0.7)

        ax.text(
            time_ms[-1] + 0.01 * (time_ms[-1] - time_ms[0]),
            mid_um,
            layer_name,
            va="center",
            ha="left",
            fontsize=9,
            bbox=dict(alpha=0.5, edgecolor="none", boxstyle="round,pad=0.2"),
        )

    plt.tight_layout()

    safe_name = str(dataset_name).replace("/", "_")
    out_path = out_dir / f"csd_lfp_{safe_name}.png"

    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {out_path}")

def plot_mua(
    mua_result,
    dataset_name=None,
    out_dir="sim_figures/mua",
    max_cells=None,
):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mua = np.asarray(mua_result["mua"])
    time_ms = np.asarray(mua_result["time_ms"])
    labels = list(mua_result["labels"])

    if max_cells is not None:
        mua = mua[:max_cells]
        labels = labels[:max_cells]

    n_cells = mua.shape[0]

    fig, axes = plt.subplots(
        n_cells,
        1,
        figsize=(14, max(3, 0.45 * n_cells)),
        sharex=True,
    )

    if n_cells == 1:
        axes = [axes]

    for ax, trace, label in zip(axes, mua, labels):
        ax.plot(time_ms, trace, linewidth=0.8)

        ax.text(
            -0.01,
            0.5,
            str(label),
            transform=ax.transAxes,
            ha="right",
            va="center",
            fontsize=8,
        )

        ax.set_yticks([])
        ax.set_frame_on(False)

    axes[-1].set_xlabel("Time (ms)")
    fig.text(0.04, 0.5, "MUA envelope", va="center", rotation="vertical")
    fig.suptitle(f"MUA - {dataset_name}", y=1.005)

    plt.tight_layout()
    plt.subplots_adjust(left=0.12, bottom=0.08)

    safe_name = str(dataset_name).replace("/", "_")
    out_path = out_dir / f"mua_{safe_name}.png"

    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {out_path}")

def plot_lfp_from_processed(
    processed_dir,
    dataset_name=None,
    out_dir="sim_figures/lfp",
):
    """
    Plot LFP traces by depth from processed output files.

    Expected files in processed_dir:
        lfp_for_csd_depth_time.npy
        time_ms.npy
        depth_um.npy
    """

    processed_dir = Path(processed_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if dataset_name is None:
        dataset_name = processed_dir.name

    lfp = np.load(processed_dir / "lfp_for_csd_depth_time.npy")
    time_ms = np.load(processed_dir / "time_ms.npy")
    depth_um = np.load(processed_dir / "depth_um.npy")

    n_depths = lfp.shape[0]
    dz_um = np.mean(np.diff(depth_um))

    lfp_max = np.nanmax(np.abs(lfp), axis=1, keepdims=True)
    lfp_max[lfp_max == 0] = 1

    lfp_norm = lfp / lfp_max
    scale = dz_um * 0.5

    fig, ax = plt.subplots(figsize=(12, 6))

    for i in range(n_depths):
        ax.plot(
            time_ms,
            lfp_norm[i] * scale + depth_um[i],
            color="k",
            linewidth=0.8,
            alpha=0.8,
        )

    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Depth (µm)")
    ax.set_title(f"LFP by depth - {dataset_name}")
    ax.invert_yaxis()

    plt.tight_layout()

    safe_name = str(dataset_name).replace("/", "_")
    out_path = out_dir / f"lfp_{safe_name}.png"

    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {out_path}")

def plot_csd_from_processed(
        processed_dir,
        dataset_name=None,
        out_dir="sim_figures/csd",
        total_depth_mm=2.0,
        layer_boundaries=None,
):
    """
    Plot CSD with overlaid LFP traces from processed output files.

    Expected files in processed_dir:
        csd.npy
        lfp_for_csd_depth_time.npy
        time_ms.npy
        depth_um.npy
        csd_depth_um.npy
    """

    processed_dir = Path(processed_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if dataset_name is None:
        dataset_name = processed_dir.name

    csd = np.load(processed_dir / "csd.npy")
    lfp = np.load(processed_dir / "lfp_for_csd_depth_time.npy")
    time_ms = np.load(processed_dir / "time_ms.npy")
    depth_um = np.load(processed_dir / "depth_um.npy")
    csd_depth_um = np.load(processed_dir / "csd_depth_um.npy")

    n_depths = lfp.shape[0]
    dz_um = np.mean(np.diff(depth_um))
    dt_ms = np.mean(np.diff(time_ms))

    fig, ax = plt.subplots(figsize=(12, 6))

    vmax = np.nanmax(np.abs(csd))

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

    for d in csd_depth_um:
        ax.axhline(d, linewidth=0.3, alpha=0.4)

    cbar = fig.colorbar(im, ax=ax, label="CSD (a.u.)")
    cbar.ax.tick_params(labelsize=10)

    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Depth (µm)")
    ax.set_title(f"CSD & LFP - {dataset_name}")

    lfp_scale = dz_um * 0.5

    lfp_max = np.nanmax(np.abs(lfp), axis=1, keepdims=True)
    lfp_max[lfp_max == 0] = 1

    lfp_norm = lfp / lfp_max

    for i in range(n_depths):
        ax.plot(
            time_ms,
            lfp_norm[i, :] * lfp_scale + depth_um[i],
            color="k",
            alpha=0.7,
            linewidth=0.6,
        )

    if layer_boundaries is None:
        layer_boundaries = {
            "L1": (0.00, 0.05),
            "L2": (0.05, 0.08),
            "L3": (0.08, 0.48),
            "L4": (0.48, 0.63),
            "L5A": (0.63, 0.67),
            "L5B": (0.67, 0.78),
            "L6": (0.78, 1.00),
        }

    for layer_name, (start_frac, end_frac) in layer_boundaries.items():
        start_um = start_frac * total_depth_mm * 1000
        end_um = end_frac * total_depth_mm * 1000
        mid_um = (start_um + end_um) / 2

        ax.axhline(start_um, linestyle="--", linewidth=1.0, alpha=0.7)
        ax.axhline(end_um, linestyle="--", linewidth=1.0, alpha=0.7)

        ax.text(
            time_ms[-1] + 0.01 * (time_ms[-1] - time_ms[0]),
            mid_um,
            layer_name,
            va="center",
            ha="left",
            fontsize=9,
            bbox=dict(alpha=0.5, edgecolor="none", boxstyle="round,pad=0.2"),
        )

    plt.tight_layout()

    safe_name = str(dataset_name).replace("/", "_")
    out_path = out_dir / f"csd_lfp_{safe_name}.png"

    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {out_path}")

def plot_mua_from_processed(
    processed_dir,
    dataset_name=None,
    out_dir="sim_figures/mua",
    max_cells=None,
):
    """
    Plot MUA traces from processed output files.

    Expected files in processed_dir:
        mua.npy
        mua_time_ms.npy
        mua_labels.txt
    """

    processed_dir = Path(processed_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mua_file = processed_dir / "mua.npy"
    time_file = processed_dir / "mua_time_ms.npy"
    labels_file = processed_dir / "mua_labels.txt"

    if not mua_file.exists():
        raise FileNotFoundError(f"Missing {mua_file}")

    if not time_file.exists():
        raise FileNotFoundError(f"Missing {time_file}")

    mua = np.load(mua_file)
    time_ms = np.load(time_file)

    if labels_file.exists():
        labels = labels_file.read_text().splitlines()
    else:
        labels = [f"cell_{i}" for i in range(mua.shape[0])]

    if dataset_name is None:
        dataset_name = processed_dir.name

    if max_cells is not None:
        mua = mua[:max_cells]
        labels = labels[:max_cells]

    n_cells = mua.shape[0]

    fig, axes = plt.subplots(
        n_cells,
        1,
        figsize=(14, max(3, 0.45 * n_cells)),
        sharex=True,
    )

    if n_cells == 1:
        axes = [axes]

    for ax, trace, label in zip(axes, mua, labels):
        ax.plot(time_ms, trace, linewidth=0.8)

        ax.text(
            -0.01,
            0.5,
            str(label),
            transform=ax.transAxes,
            ha="right",
            va="center",
            fontsize=8,
        )

        ax.set_yticks([])
        ax.set_frame_on(False)

    axes[-1].set_xlabel("Time (ms)")
    fig.text(0.04, 0.5, "MUA envelope", va="center", rotation="vertical")

    fig.suptitle(f"MUA - {dataset_name}", y=1.005)

    plt.tight_layout()
    plt.subplots_adjust(left=0.12, bottom=0.08)

    safe_name = str(dataset_name).replace("/", "_")
    out_path = out_dir / f"mua_{safe_name}.png"

    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {out_path}")


