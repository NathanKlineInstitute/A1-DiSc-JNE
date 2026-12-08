#!/usr/bin/env python3

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

# ============================================================
# OUTPUT
# ============================================================

OUT_PNG = "figure2_panel_A.png"
OUT_PDF = "figure2_panel_A.pdf"
OUT_SVG = "figure2_panel_A.svg"

# ============================================================
# COLORS
# ============================================================

RED = "red"
ORANGE = "tab:orange"
GREEN = "green"
BLUE = "blue"
GRAY = "0.55"
BLACK = "black"

# ============================================================
# FIGURE
# ============================================================

fig, ax = plt.subplots(figsize=(14, 4.6))

ax.set_xlim(0, 14)
ax.set_ylim(0, 5)
ax.axis("off")

# ============================================================
# PANEL LABEL
# ============================================================

ax.text(
    0.15, 4.72,
    "A",
    fontsize=24,
    fontweight="bold",
    ha="left",
    va="top",
)

# ============================================================
# SECTION 1: THALAMIC DRIVE
# ============================================================

ax.text(
    1.65, 4.68,
    "Thalamic drive\n(4 response classes)",
    fontsize=17,
    fontweight="bold",
    ha="center",
    va="top",
)

# Gradient triangle
x_left = 0.75
x_right = 1.20
y_top = 3.95
y_bottom = 1.05

# create vertical gradient
n = 300
colors = plt.cm.RdYlGn_r(np.linspace(0, 1, n))

for i in range(n):
    frac = i / (n - 1)
    y = y_bottom + frac * (y_top - y_bottom)

    # triangle narrows toward bottom
    width = (y - y_bottom) / (y_top - y_bottom)
    xl = 0.975 - 0.225 * width
    xr = 0.975 + 0.225 * width

    ax.fill_between(
        [xl, xr],
        y,
        y + (y_top - y_bottom) / n,
        color=colors[i],
        linewidth=0,
    )

# triangle outline
triangle = patches.Polygon(
    [
        [x_left, y_top],
        [x_right, y_top],
        [0.975, y_bottom],
    ],
    closed=True,
    fill=False,
    edgecolor=BLACK,
    linewidth=1.5,
)
ax.add_patch(triangle)

# blue downward arrow
ax.annotate(
    "",
    xy=(0.975, 0.55),
    xytext=(0.975, 1.15),
    arrowprops=dict(
        arrowstyle="-|>",
        color=BLUE,
        linewidth=3.5,
        mutation_scale=22,
    ),
)

# labels
drive_labels = [
    ("Peak", "(strong)", RED, 3.75),
    ("Mid", "(intermediate)", ORANGE, 3.05),
    ("Low", "(weak)", GREEN, 2.35),
    ("Off-best", "(near-spont.)", BLUE, 1.55),
]

for name, desc, color, y in drive_labels:
    ax.text(
        1.45, y,
        name,
        fontsize=16,
        fontweight="bold",
        color=color,
        ha="left",
        va="center",
    )

    ax.text(
        1.45, y - 0.27,
        desc,
        fontsize=13,
        color=BLACK,
        ha="left",
        va="center",
    )

# multiplication symbol:
# each thalamic-drive condition is evaluated across
# independent network realizations
ax.text(
    3.15, 2.55,
    "×",
    fontsize=30,
    ha="center",
    va="center",
)

# ============================================================
# NETWORK DRAWING FUNCTION
# ============================================================

def draw_network(ax, x, y, size=0.75, colored=True, seed=1):
    """
    Draw a small schematic network box.
    """

    rng = np.random.default_rng(seed)

    # rounded square
    box = patches.FancyBboxPatch(
        (x, y),
        size,
        size,
        boxstyle="round,pad=0.03,rounding_size=0.05",
        facecolor="white",
        edgecolor="0.35",
        linewidth=1.5,
    )
    ax.add_patch(box)

    # node coordinates
    nodes = np.array(
        [
            [0.18, 0.78],
            [0.48, 0.82],
            [0.78, 0.70],
            [0.25, 0.48],
            [0.57, 0.48],
            [0.82, 0.30],
            [0.18, 0.18],
            [0.50, 0.18],
        ]
    )

    nodes[:, 0] = x + nodes[:, 0] * size
    nodes[:, 1] = y + nodes[:, 1] * size

    # connections
    edges = [
        (0, 1), (0, 3),
        (1, 2), (1, 4),
        (2, 4), (2, 5),
        (3, 4), (3, 6),
        (4, 5), (4, 7),
        (5, 7), (6, 7),
        (1, 3), (3, 7),
    ]

    for a, b in edges:
        ax.plot(
            [nodes[a, 0], nodes[b, 0]],
            [nodes[a, 1], nodes[b, 1]],
            color="0.55",
            linewidth=0.8,
            zorder=1,
        )

    if colored:
        node_colors = [
            BLUE,
            "purple",
            GREEN,
            RED,
            "tab:orange",
            "deepskyblue",
            RED,
            GREEN,
        ]
    else:
        node_colors = [GRAY] * len(nodes)

    for (nx, ny), c in zip(nodes, node_colors):
        ax.add_patch(
            patches.Circle(
                (nx, ny),
                radius=size * 0.045,
                facecolor=c,
                edgecolor="none",
                zorder=2,
            )
        )

# ============================================================
# SECTION 2: 25 INDEPENDENT REALIZATIONS
# ============================================================

ax.text(
    4.75, 4.68,
    "25 independent\nnetwork realizations",
    fontsize=17,
    fontweight="bold",
    ha="center",
    va="top",
)

network_positions = [
    (4.05, 3.15),
    (5.05, 3.15),
    (4.05, 2.15),
    (5.05, 2.15),
    (4.05, 1.15),
]

for i, (x, y) in enumerate(network_positions):
    draw_network(
        ax,
        x,
        y,
        size=0.72,
        colored=True,
        seed=i + 1,
    )

ax.text(
    5.45, 1.55,
    "...",
    fontsize=22,
    ha="center",
    va="center",
)

# ============================================================
# ADDITION OF MATCHED BASELINE
# ============================================================

# "+" indicates that the matched no-thalamic-input baseline
# is an additional comparison/reference simulation,
# not something multiplied by the stimulated realization.

ax.text(
    6.45, 2.55,
    "+",
    fontsize=30,
    ha="center",
    va="center",
)

# ============================================================
# SECTION 3: MATCHED BASELINE
# ============================================================

ax.text(
    7.75, 4.68,
    "Matched baseline\n(no thalamic input)",
    fontsize=17,
    fontweight="bold",
    ha="center",
    va="top",
)

baseline_positions = [
    (7.40, 3.15),
    (7.40, 2.15),
    (7.40, 1.15),
]

for i, (x, y) in enumerate(baseline_positions):
    draw_network(
        ax,
        x,
        y,
        size=0.72,
        colored=False,
        seed=20 + i,
    )

ax.text(
    7.78, 1.95,
    "...",
    fontsize=22,
    ha="center",
    va="center",
)

# ============================================================
# ARROW TO OUTPUT
# ============================================================

ax.annotate(
    "",
    xy=(9.45, 2.55),
    xytext=(8.75, 2.55),
    arrowprops=dict(
        arrowstyle="-|>",
        color=BLACK,
        linewidth=3.0,
        mutation_scale=24,
    ),
)

# ============================================================
# OUTPUT BOX
# ============================================================

output_box = patches.FancyBboxPatch(
    (9.65, 1.55),
    3.65,
    1.85,
    boxstyle="round,pad=0.08,rounding_size=0.08",
    facecolor="white",
    edgecolor="0.25",
    linewidth=1.7,
)

ax.add_patch(output_box)

ax.text(
    9.90, 3.12,
    "Outputs (all simulations)",
    fontsize=15,
    fontweight="bold",
    ha="left",
    va="top",
)

ax.text(
    9.90, 2.78,
    "Spikes, membrane voltages,\n"
    "LFP, CSD, MUA,\n"
    "energy, amplitude\n"
    "distributions",
    fontsize=13,
    ha="left",
    va="top",
    linespacing=1.25,
)

# ============================================================
# SAVE
# ============================================================

plt.tight_layout()

fig.savefig(
    OUT_PNG,
    dpi=600,
    bbox_inches="tight",
    facecolor="white",
)

fig.savefig(
    OUT_PDF,
    bbox_inches="tight",
    facecolor="white",
)

fig.savefig(
    OUT_SVG,
    bbox_inches="tight",
    facecolor="white",
)

plt.close(fig)

print("Saved:")
print(f"  {OUT_PNG}")
print(f"  {OUT_PDF}")
print(f"  {OUT_SVG}")