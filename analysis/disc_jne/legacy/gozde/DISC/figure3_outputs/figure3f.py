#!/usr/bin/env python3
"""
Figure 3F
Biophysical mechanisms underlying LFP, CSD, and MUA.

Creates a publication-style conceptual schematic with three columns:
    i.   LFP — summed transmembrane currents
    ii.  CSD — spatially organized current sinks and sources
    iii. MUA — local aggregate spiking activity
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import (
    Circle,
    FancyBboxPatch,
    FancyArrowPatch,
    Rectangle,
)


# ---------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------

OUTPUT_DIR = Path("/home/gozde/DISC/figure3_outputs/figure3F_final")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PNG_PATH = OUTPUT_DIR / "figure3_panel_F_biophysical_mechanisms.png"
PDF_PATH = OUTPUT_DIR / "figure3_panel_F_biophysical_mechanisms.pdf"
SVG_PATH = OUTPUT_DIR / "figure3_panel_F_biophysical_mechanisms.svg"


# ---------------------------------------------------------------------
# Colors
# ---------------------------------------------------------------------

BLUE = "#2449C6"
LIGHT_BLUE = "#DCE5FF"

ORANGE = "#E95B19"
LIGHT_ORANGE = "#FFE8D8"

GREEN = "#2E8B57"
LIGHT_GREEN = "#DFF2E6"

RED = "#E53935"
CYAN = "#1E88E5"

DARK = "#222222"
MID_GRAY = "#777777"
LIGHT_GRAY = "#D9D9D9"
VERY_LIGHT_GRAY = "#F6F6F6"

EXC_COLORS = ["#8E44AD", "#4A74C9", "#2D9CDB", "#E53935", "#B71C1C", "#388E3C"]
INH_COLORS = ["#F39C12", "#E5A93C", "#E8A6BD", "#9E9E9E"]


# ---------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------

def draw_pyramidal_neuron(
    ax,
    x,
    y,
    scale=1.0,
    color="#555555",
    alpha=1.0,
    lw=1.3,
):
    """Draw a stylized pyramidal neuron."""
    soma = Circle(
        (x, y),
        0.045 * scale,
        facecolor=color,
        edgecolor=color,
        alpha=alpha,
        lw=lw,
        zorder=4,
    )
    ax.add_patch(soma)

    # Apical dendrite
    ax.plot(
        [x, x],
        [y + 0.04 * scale, y + 0.42 * scale],
        color=color,
        lw=lw,
        alpha=alpha,
        zorder=3,
    )

    # Apical branches
    branch_levels = [0.15, 0.23, 0.31, 0.38]
    branch_widths = [0.12, 0.10, 0.075, 0.055]

    for level, width in zip(branch_levels, branch_widths):
        yy = y + level * scale
        ax.plot(
            [x, x - width * scale],
            [yy, yy + 0.08 * scale],
            color=color,
            lw=lw,
            alpha=alpha,
        )
        ax.plot(
            [x, x + width * scale],
            [yy, yy + 0.08 * scale],
            color=color,
            lw=lw,
            alpha=alpha,
        )

    # Basal dendrites
    basal_angles = np.linspace(np.pi + 0.3, 2 * np.pi - 0.3, 5)
    for angle in basal_angles:
        length = 0.16 * scale
        x2 = x + length * np.cos(angle)
        y2 = y + length * np.sin(angle)
        ax.plot(
            [x, x2],
            [y, y2],
            color=color,
            lw=lw,
            alpha=alpha,
        )

    # Axon
    ax.plot(
        [x, x],
        [y - 0.04 * scale, y - 0.28 * scale],
        color=color,
        lw=lw,
        alpha=alpha,
    )


def draw_interneuron(
    ax,
    x,
    y,
    scale=1.0,
    color="#777777",
    alpha=1.0,
    lw=1.1,
):
    """Draw a stylized local interneuron."""
    soma = Circle(
        (x, y),
        0.038 * scale,
        facecolor=color,
        edgecolor=color,
        alpha=alpha,
        lw=lw,
        zorder=4,
    )
    ax.add_patch(soma)

    angles = np.linspace(0, 2 * np.pi, 9, endpoint=False)

    for angle in angles:
        length = 0.13 * scale
        x1 = x + 0.03 * scale * np.cos(angle)
        y1 = y + 0.03 * scale * np.sin(angle)
        x2 = x + length * np.cos(angle)
        y2 = y + length * np.sin(angle)

        ax.plot(
            [x1, x2],
            [y1, y2],
            color=color,
            lw=lw,
            alpha=alpha,
        )

        # Small terminal branch
        ax.plot(
            [x2, x2 + 0.035 * scale * np.cos(angle + 0.5)],
            [y2, y2 + 0.035 * scale * np.sin(angle + 0.5)],
            color=color,
            lw=lw,
            alpha=alpha,
        )


def draw_electrode(ax, x, y_top, y_bottom, color="#444444"):
    """Draw a laminar extracellular electrode."""
    ax.plot(
        [x, x],
        [y_bottom, y_top],
        color=color,
        lw=2.0,
        zorder=5,
    )

    contacts = np.linspace(y_bottom + 0.05, y_top - 0.05, 6)

    for yy in contacts:
        ax.add_patch(
            Circle(
                (x, yy),
                0.012,
                facecolor="white",
                edgecolor=color,
                lw=1.0,
                zorder=6,
            )
        )


def add_arrow(ax, start, end, color, lw=1.4, mutation_scale=11):
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        color=color,
        lw=lw,
        shrinkA=0,
        shrinkB=0,
    )
    ax.add_patch(arrow)


def draw_waveform(ax, x0, y0, width, height, color, kind="lfp"):
    """Draw a compact stylized extracellular waveform."""
    t = np.linspace(0, 1, 300)

    if kind == "lfp":
        signal = (
            0.70 * np.exp(-((t - 0.42) / 0.10) ** 2)
            - 0.38 * np.exp(-((t - 0.67) / 0.12) ** 2)
        )

    elif kind == "csd":
        signal = (
            -0.85 * np.exp(-((t - 0.38) / 0.075) ** 2)
            + 0.90 * np.exp(-((t - 0.58) / 0.08) ** 2)
            - 0.35 * np.exp(-((t - 0.76) / 0.075) ** 2)
        )

    else:
        rng = np.random.default_rng(13)
        signal = 0.07 * rng.normal(size=t.size)

        for center, amp, sigma in [
            (0.18, 0.65, 0.018),
            (0.31, 0.85, 0.015),
            (0.49, 0.58, 0.019),
            (0.64, 0.92, 0.015),
            (0.78, 0.72, 0.017),
        ]:
            signal += amp * np.exp(-((t - center) / sigma) ** 2)

    signal = signal / max(np.max(np.abs(signal)), 1e-12)

    x = x0 + width * t
    y = y0 + height * signal

    ax.plot(
        x,
        y,
        color=color,
        lw=2.0,
        solid_capstyle="round",
    )

    ax.plot(
        [x0, x0 + width],
        [y0, y0],
        color=LIGHT_GRAY,
        lw=0.8,
        zorder=0,
    )


def rounded_box(
    ax,
    x,
    y,
    width,
    height,
    facecolor,
    edgecolor,
    linewidth=1.2,
    radius=0.025,
):
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=f"round,pad=0.012,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
    )
    ax.add_patch(patch)
    return patch


def draw_lfp_panel(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.03,
        0.965,
        "i. LFP – summed",
        fontsize=12,
        fontweight="bold",
        color=BLUE,
        va="top",
    )
    ax.text(
        0.03,
        0.91,
        "transmembrane currents",
        fontsize=12,
        fontweight="bold",
        color=BLUE,
        va="top",
    )

    # Broad population
    xs = [0.18, 0.31, 0.44, 0.57]
    colors = ["#8E44AD", "#4A74C9", "#2D9CDB", "#E53935"]

    for x, color in zip(xs, colors):
        draw_pyramidal_neuron(
            ax,
            x=x,
            y=0.48,
            scale=0.76,
            color=color,
            alpha=0.90,
        )

    draw_electrode(ax, 0.70, 0.77, 0.24)

    # Current arrows along neurons
    for x in xs:
        add_arrow(
            ax,
            (x - 0.055, 0.65),
            (x - 0.055, 0.55),
            BLUE,
            lw=1.1,
            mutation_scale=8,
        )
        add_arrow(
            ax,
            (x + 0.055, 0.40),
            (x + 0.055, 0.50),
            BLUE,
            lw=1.1,
            mutation_scale=8,
        )

    add_arrow(
        ax,
        (0.73, 0.50),
        (0.80, 0.50),
        DARK,
        lw=1.2,
    )

    draw_waveform(
        ax,
        x0=0.80,
        y0=0.50,
        width=0.17,
        height=0.10,
        color=BLUE,
        kind="lfp",
    )

    ax.text(
        0.50,
        0.205,
        "LFP integrates synaptic and active\n"
        "membrane currents over large\n"
        "populations and broad spatial scales.",
        ha="center",
        va="center",
        fontsize=9.3,
        color=DARK,
        linespacing=1.3,
    )

    rounded_box(
        ax,
        0.08,
        0.025,
        0.84,
        0.105,
        facecolor=LIGHT_BLUE,
        edgecolor=BLUE,
    )

    ax.text(
        0.50,
        0.078,
        "Strongly shaped by large,\n"
        "aligned pyramidal populations",
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color=BLUE,
        linespacing=1.25,
    )


def draw_csd_panel(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.03,
        0.965,
        "ii. CSD – spatial divergence",
        fontsize=12,
        fontweight="bold",
        color=ORANGE,
        va="top",
    )
    ax.text(
        0.03,
        0.91,
        "of transmembrane currents",
        fontsize=12,
        fontweight="bold",
        color=ORANGE,
        va="top",
    )

    xs = [0.20, 0.39, 0.58]
    colors = ["#E53935", "#4A74C9", "#E53935"]

    for x, color in zip(xs, colors):
        draw_pyramidal_neuron(
            ax,
            x=x,
            y=0.48,
            scale=0.78,
            color=color,
            alpha=0.92,
        )

    draw_electrode(ax, 0.70, 0.77, 0.24)

    # Sink/source markers
    for x in xs:
        ax.add_patch(
            Circle(
                (x, 0.63),
                0.025,
                facecolor=CYAN,
                edgecolor="white",
                lw=0.8,
                zorder=8,
            )
        )

        ax.add_patch(
            Circle(
                (x, 0.39),
                0.025,
                facecolor=RED,
                edgecolor="white",
                lw=0.8,
                zorder=8,
            )
        )

        add_arrow(
            ax,
            (x - 0.06, 0.63),
            (x - 0.015, 0.63),
            CYAN,
            lw=1.1,
            mutation_scale=8,
        )
        add_arrow(
            ax,
            (x + 0.015, 0.39),
            (x + 0.06, 0.39),
            RED,
            lw=1.1,
            mutation_scale=8,
        )

    ax.text(
        0.62,
        0.78,
        "sink",
        fontsize=8.5,
        color=CYAN,
        fontweight="bold",
    )
    ax.text(
        0.62,
        0.22,
        "source",
        fontsize=8.5,
        color=RED,
        fontweight="bold",
    )

    add_arrow(
        ax,
        (0.73, 0.50),
        (0.80, 0.50),
        DARK,
        lw=1.2,
    )

    draw_waveform(
        ax,
        x0=0.80,
        y0=0.50,
        width=0.17,
        height=0.11,
        color=ORANGE,
        kind="csd",
    )

    ax.text(
        0.50,
        0.205,
        "CSD emphasizes the spatial pattern\n"
        "of local current sinks and sources\n"
        "generated by transmembrane currents.",
        ha="center",
        va="center",
        fontsize=9.3,
        color=DARK,
        linespacing=1.3,
    )

    rounded_box(
        ax,
        0.08,
        0.025,
        0.84,
        0.105,
        facecolor=LIGHT_ORANGE,
        edgecolor=ORANGE,
    )

    ax.text(
        0.50,
        0.078,
        "Sensitive to laminar position and\n"
        "spatial current organization",
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color=ORANGE,
        linespacing=1.25,
    )


def draw_mua_panel(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.03,
        0.965,
        "iii. MUA – local",
        fontsize=12,
        fontweight="bold",
        color=GREEN,
        va="top",
    )
    ax.text(
        0.03,
        0.91,
        "aggregate spiking activity",
        fontsize=12,
        fontweight="bold",
        color=GREEN,
        va="top",
    )

    # Mixed neuronal population
    pyramidal_positions = [
        (0.16, 0.46, EXC_COLORS[0]),
        (0.31, 0.48, EXC_COLORS[2]),
        (0.47, 0.45, EXC_COLORS[3]),
    ]

    for x, y, color in pyramidal_positions:
        draw_pyramidal_neuron(
            ax,
            x=x,
            y=y,
            scale=0.68,
            color=color,
            alpha=0.88,
        )

    interneuron_positions = [
        (0.24, 0.36, INH_COLORS[0]),
        (0.39, 0.57, INH_COLORS[1]),
        (0.55, 0.34, INH_COLORS[2]),
        (0.58, 0.60, INH_COLORS[3]),
    ]

    for x, y, color in interneuron_positions:
        draw_interneuron(
            ax,
            x=x,
            y=y,
            scale=0.75,
            color=color,
            alpha=0.92,
        )

    draw_electrode(ax, 0.69, 0.77, 0.24)

    # Spikes/raster dots
    rng = np.random.default_rng(25)

    for neuron_index in range(12):
        y = 0.28 + neuron_index * 0.032
        spike_count = rng.integers(3, 8)
        spike_times = rng.uniform(0.74, 0.84, spike_count)

        ax.scatter(
            spike_times,
            np.full(spike_count, y),
            s=8,
            color=GREEN,
            alpha=0.85,
            edgecolors="none",
        )

    add_arrow(
        ax,
        (0.73, 0.50),
        (0.83, 0.50),
        DARK,
        lw=1.2,
    )

    # MUA envelope
    x = np.linspace(0.84, 0.98, 220)
    t = np.linspace(0, 1, x.size)

    envelope = (
        0.30
        + 0.45 * np.exp(-((t - 0.33) / 0.16) ** 2)
        + 0.30 * np.exp(-((t - 0.67) / 0.17) ** 2)
    )

    rng = np.random.default_rng(7)
    noisy = envelope * (0.70 + 0.25 * rng.random(x.size))
    y_bottom = 0.42
    y_top = y_bottom + 0.18 * noisy

    ax.fill_between(
        x,
        y_bottom,
        y_top,
        color=GREEN,
        alpha=0.85,
        linewidth=0,
    )

    ax.plot(
        x,
        y_top,
        color=GREEN,
        lw=1.0,
    )

    ax.text(
        0.50,
        0.205,
        "MUA captures the local aggregate\n"
        "activity of action potentials near\n"
        "the extracellular recording site.",
        ha="center",
        va="center",
        fontsize=9.3,
        color=DARK,
        linespacing=1.3,
    )

    rounded_box(
        ax,
        0.08,
        0.025,
        0.84,
        0.105,
        facecolor=LIGHT_GREEN,
        edgecolor=GREEN,
    )

    ax.text(
        0.50,
        0.078,
        "Broader contribution from local\n"
        "excitatory and inhibitory neurons",
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color=GREEN,
        linespacing=1.25,
    )


# ---------------------------------------------------------------------
# Main figure
# ---------------------------------------------------------------------

def main():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    fig = plt.figure(figsize=(13.4, 5.2), facecolor="white")

    gs = fig.add_gridspec(
        1,
        3,
        left=0.055,
        right=0.985,
        bottom=0.08,
        top=0.88,
        wspace=0.07,
    )

    axes = [
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[0, 2]),
    ]

    # Column backgrounds
    background_specs = [
        (axes[0], "#FBFCFF", "#D9E2FF"),
        (axes[1], "#FFFDFB", "#FFE1D0"),
        (axes[2], "#FBFFFC", "#D7EBDD"),
    ]

    for ax, face, edge in background_specs:
        ax.add_patch(
            Rectangle(
                (0.005, 0.005),
                0.99,
                0.985,
                transform=ax.transAxes,
                facecolor=face,
                edgecolor=edge,
                lw=1.0,
                zorder=-10,
            )
        )

    draw_lfp_panel(axes[0])
    draw_csd_panel(axes[1])
    draw_mua_panel(axes[2])

    fig.text(
        0.015,
        0.955,
        "F",
        fontsize=20,
        fontweight="bold",
        va="top",
        ha="left",
    )

    fig.text(
        0.055,
        0.955,
        "Biophysical mechanism underlying each extracellular signal",
        fontsize=16,
        fontweight="bold",
        va="top",
        ha="left",
        color=DARK,
    )

    fig.savefig(
        PNG_PATH,
        dpi=600,
        bbox_inches="tight",
        facecolor="white",
    )

    fig.savefig(
        PDF_PATH,
        bbox_inches="tight",
        facecolor="white",
    )

    fig.savefig(
        SVG_PATH,
        bbox_inches="tight",
        facecolor="white",
    )

    print("\nSaved:")
    print(f"  {PNG_PATH}")
    print(f"  {PDF_PATH}")
    print(f"  {SVG_PATH}")

    plt.show()


if __name__ == "__main__":
    main()