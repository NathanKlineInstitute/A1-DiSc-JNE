#!/usr/bin/env python3
"""
Figure 3E
Relative contributions of neuronal populations across extracellular signals.

Reads the finalized 0-25 ms summary values directly from:
- Figure 3B (LFP)
- Figure 3C (CSD)
- Figure 3D (MUA)

This avoids hard-coding values that may become outdated after B-D are rerun.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Input / output paths
# ---------------------------------------------------------------------

FIG3B_SUMMARY = Path(
    "/home/gozde/DISC/figure3_outputs/FINAL_PAPER/B_LFP/"
    "figure3_panel_B_summary_0_25ms.csv"
)

FIG3C_SUMMARY = Path(
    "/home/gozde/DISC/figure3_outputs/FINAL_PAPER/C_CSD/"
    "figure3_panel_C_summary_0_25ms.csv"
)

FIG3D_SUMMARY = Path(
    "/home/gozde/DISC/figure3_outputs/FINAL_PAPER/D_MUA/"
    "figure3_panel_D_summary_0_25ms.csv"
)

OUTPUT_DIR = Path(
    "/home/gozde/DISC/figure3_outputs/FINAL_PAPER/E_HEATMAP"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ---------------------------------------------------------------------
# Population order
# ---------------------------------------------------------------------

POPULATIONS = [
    "L2/3 IT",
    "L4 SS",
    "L4 IT",
    "L5 IT",
    "L5 PT",
    "L6 CT",
    "PV",
    "SST",
    "VIP",
    "NGF",
]


# ---------------------------------------------------------------------
# Read finalized B-D summary CSVs
# ---------------------------------------------------------------------

def load_summary(
    path: Path,
    signal_name: str,
) -> pd.Series:

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {signal_name} summary CSV:\n{path}\n"
            "Rerun the corresponding Figure 3 panel first."
        )

    df = pd.read_csv(path)

    required = {
        "population",
        "mean_percent",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"{path} is missing required columns: "
            f"{sorted(missing)}"
        )

    series = (
        df.set_index("population")["mean_percent"]
        .astype(float)
    )

    missing_populations = [
        population
        for population in POPULATIONS
        if population not in series.index
    ]

    if missing_populations:
        raise ValueError(
            f"{signal_name} summary is missing populations: "
            f"{missing_populations}"
        )

    return series.loc[POPULATIONS]


lfp = load_summary(
    FIG3B_SUMMARY,
    "LFP",
)

csd = load_summary(
    FIG3C_SUMMARY,
    "CSD",
)

mua = load_summary(
    FIG3D_SUMMARY,
    "MUA",
)


df = pd.DataFrame(
    {
        "LFP": lfp.values,
        "CSD": csd.values,
        "MUA": mua.values,
    },
    index=POPULATIONS,
)


# ---------------------------------------------------------------------
# Verify normalization
# ---------------------------------------------------------------------

for signal_name in df.columns:
    total = float(df[signal_name].sum())

    print(
        f"{signal_name} contribution sum: "
        f"{total:.6f}%"
    )


# ---------------------------------------------------------------------
# Plot styling
# ---------------------------------------------------------------------

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 18,
    }
)


fig, ax = plt.subplots(
    figsize=(7.8, 9.5)
)


im = ax.imshow(
    df.values,
    cmap="Blues",
    aspect="auto",
    interpolation="nearest",
    vmin=0,
    vmax=65,
)


# ---------------------------------------------------------------------
# Column labels
# ---------------------------------------------------------------------

ax.set_xticks(
    np.arange(
        df.shape[1]
    )
)

ax.set_xticklabels(
    [
        "LFP",
        "CSD",
        "MUA",
    ],
    fontsize=22,
    fontweight="bold",
)


# Match Figure 3 panel colors.

ax.get_xticklabels()[0].set_color(
    "#1f4ea8"
)

ax.get_xticklabels()[1].set_color(
    "#d94801"
)

ax.get_xticklabels()[2].set_color(
    "#228B22"
)


# ---------------------------------------------------------------------
# Population labels
# ---------------------------------------------------------------------

ax.set_yticks(
    np.arange(
        df.shape[0]
    )
)

ax.set_yticklabels(
    df.index,
    fontsize=20,
)


# ---------------------------------------------------------------------
# Cell values
# ---------------------------------------------------------------------

for row_index in range(
    df.shape[0]
):

    for column_index in range(
        df.shape[1]
    ):

        value = df.iloc[
            row_index,
            column_index,
        ]

        text_color = (
            "white"
            if value > 30
            else "black"
        )

        ax.text(
            column_index,
            row_index,
            f"{value:.1f}",
            ha="center",
            va="center",
            fontsize=18,
            color=text_color,
            fontweight="bold",
        )


# ---------------------------------------------------------------------
# Cell grid lines
# ---------------------------------------------------------------------

ax.set_xticks(
    np.arange(
        -0.5,
        df.shape[1],
        1,
    ),
    minor=True,
)

ax.set_yticks(
    np.arange(
        -0.5,
        df.shape[0],
        1,
    ),
    minor=True,
)

ax.grid(
    which="minor",
    color="white",
    linewidth=1.8,
)

ax.tick_params(
    which="minor",
    bottom=False,
    left=False,
)


# ---------------------------------------------------------------------
# Remove outer axes border
# ---------------------------------------------------------------------

for spine in ax.spines.values():
    spine.set_visible(
        False
    )


# ---------------------------------------------------------------------
# Colorbar
# ---------------------------------------------------------------------

colorbar = fig.colorbar(
    im,
    ax=ax,
    fraction=0.05,
    pad=0.04,
)

colorbar.set_label(
    "Percent contribution (%)",
    fontsize=18,
    labelpad=10,
)

colorbar.ax.tick_params(
    labelsize=15
)


# ---------------------------------------------------------------------
# Title and panel label
# ---------------------------------------------------------------------

ax.set_title(
    "Relative Contributions Across Extracellular Signals",
    fontsize=21,
    fontweight="bold",
    pad=18,
)

fig.text(
    0.02,
    0.97,
    "E",
    fontsize=24,
    fontweight="bold",
    va="top",
    ha="left",
)


# ---------------------------------------------------------------------
# Save data used in the heatmap
# ---------------------------------------------------------------------

csv_path = (
    OUTPUT_DIR
    / "figure3_panel_E_values_0_25ms.csv"
)

df.to_csv(
    csv_path
)


# ---------------------------------------------------------------------
# Save figure
# ---------------------------------------------------------------------

png_path = (
    OUTPUT_DIR
    / "figure3_panel_E_heatmap_0_25ms.png"
)

pdf_path = (
    OUTPUT_DIR
    / "figure3_panel_E_heatmap_0_25ms.pdf"
)

svg_path = (
    OUTPUT_DIR
    / "figure3_panel_E_heatmap_0_25ms.svg"
)


fig.subplots_adjust(
    left=0.27,
    right=0.88,
    bottom=0.08,
    top=0.90,
)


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


print(
    "\nValues used in Figure 3E:"
)

print(
    df.round(3)
)


print(
    "\nSaved:"
)

for path in (
    png_path,
    pdf_path,
    svg_path,
    csv_path,
):
    print(
        " ",
        path,
    )