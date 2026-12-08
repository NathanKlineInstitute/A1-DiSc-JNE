#!/usr/bin/env python3
"""Regenerate Figure 2A with corrected replicate and baseline labels."""
from __future__ import print_function

import argparse
import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

from common import sha256_file, write_json
from config import LEGACY_DIR


SCIENTIFIC_REPLACEMENTS = {
    "# independent network realizations": "# stochastic stimulus/input realizations",
    "# SECTION 2: 25 INDEPENDENT REALIZATIONS":
        "# SECTION 2: 25 STOCHASTIC STIMULUS/INPUT REALIZATIONS",
    '"25 independent\\nnetwork realizations",\n    fontsize=17,':
        '"25 stimulus/input\\nrealizations",\n    fontsize=16,',
    "the matched no-thalamic-input baseline":
        "the matched baseline without stimulus-driven thalamic input",
    '"Matched baseline\\n(no thalamic input)",\n    fontsize=17,':
        '"Matched baseline\\n(no stimulus input)",\n    fontsize=16,',
}

GRAPHIC_REPAIRS = [
    ('''import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np''', '''import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "font.family": "DejaVu Sans",
})''', 1),
    ('''        facecolor="white",
        edgecolor="0.35",
        linewidth=1.5,
    )''', '''        facecolor="white",
        edgecolor="0.35",
        linewidth=1.5,
        zorder=2,
        clip_on=False,
    )''', 1),
    ('''    edgecolor=BLACK,
    linewidth=1.5,
)''', '''    edgecolor=BLACK,
    linewidth=1.5,
    zorder=3,
    clip_on=False,
)''', 1),
    ('''            linewidth=0.8,
            zorder=1,
        )''', '''            linewidth=0.8,
            zorder=3,
            solid_capstyle="round",
            solid_joinstyle="round",
            clip_on=False,
        )''', 1),
    ('''                edgecolor="none",
                zorder=2,
            )''', '''                edgecolor="none",
                zorder=4,
                clip_on=False,
            )''', 1),
    ('''    edgecolor="0.25",
    linewidth=1.7,
)''', '''    edgecolor="0.25",
    linewidth=1.7,
    zorder=2,
    clip_on=False,
)''', 1),
    ('''ax.annotate(
    "",
''', '''ax.annotate(
    "",
    annotation_clip=False,
    zorder=5,
''', 2),
    ('''ax.text(
    7.78, 1.95,
    "...",''', '''ax.text(
    8.42, 1.95,
    "...",''', 1),
    ('''    bbox_inches="tight",
    facecolor="white",
)''', '''    bbox_inches="tight",
    pad_inches=0.05,
    facecolor="white",
)''', 3),
]

EXPECTED_VISIBLE_TEXT = (
    "A", "Thalamic drive\n(4 response classes)",
    "×", "25 stimulus/input\nrealizations", "...", "+",
    "Matched baseline\n(no stimulus input)", "...",
    "Outputs (all simulations)",
    "Spikes, membrane voltages,\nLFP, CSD, MUA,\nenergy, amplitude\ndistributions",
)


def displayed_text(source):
    values = []
    for node in ast.walk(ast.parse(source)):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and
                node.func.attr == "text" and len(node.args) >= 3):
            try:
                values.append(ast.literal_eval(node.args[2]))
            except (ValueError, TypeError):
                pass
    return tuple(values)


def replace_exact(source, old, new, expected_count):
    count = source.count(old)
    if count != expected_count:
        raise RuntimeError("expected %d occurrences of graphic source block, found %d" %
                           (expected_count, count))
    return source.replace(old, new)


def create_preview(panel_a_path, panel_b_path, output_path):
    if not panel_b_path.is_file():
        return False
    Image.MAX_IMAGE_PIXELS = None
    images = [Image.open(str(path)).convert("RGB") for path in (panel_a_path, panel_b_path)]
    target_width = 2400
    resized = []
    resampling = getattr(Image, "Resampling", Image).LANCZOS
    for image in images:
        height = int(round(float(image.height) * target_width / image.width))
        resized.append(image.resize((target_width, height), resampling))
    gap = 24
    preview = Image.new("RGB", (target_width, sum(image.height for image in resized) + gap), "white")
    offset = 0
    for image in resized:
        preview.paste(image, (0, offset))
        offset += image.height + gap
    preview.save(str(output_path), format="PNG", optimize=True)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    source_path = LEGACY_DIR / "figure2_panel_A.py"
    source = source_path.read_text()
    for old, new in SCIENTIFIC_REPLACEMENTS.items():
        if old not in source:
            raise RuntimeError("expected preserved schematic text not found: %r" % old)
        source = source.replace(old, new, 1)
    corrected_source = source
    for old, new, expected_count in GRAPHIC_REPAIRS:
        source = replace_exact(source, old, new, expected_count)
    visible_before = displayed_text(corrected_source)
    visible_after = displayed_text(source)
    if visible_before != visible_after or visible_after != EXPECTED_VISIBLE_TEXT:
        raise RuntimeError("Figure 2A visible scientific text changed during graphic repair")

    audit_injection = r'''
# Runtime artist audit injected by the immutable-source wrapper.
import json as _json
_network_boxes = [p for p in ax.patches if isinstance(p, patches.FancyBboxPatch)
                  and p.get_width() < 1.0]
_output_boxes = [p for p in ax.patches if isinstance(p, patches.FancyBboxPatch)
                 and p.get_width() >= 1.0]
_artist_audit = {
    "network_box_count": len(_network_boxes),
    "output_box_count": len(_output_boxes),
    "network_edge_line_count": len(ax.lines),
    "node_circle_count": sum(isinstance(p, patches.Circle) for p in ax.patches),
    "triangle_outline_count": sum(isinstance(p, patches.Polygon) for p in ax.patches),
    "arrow_count": sum(getattr(t, "arrow_patch", None) is not None for t in ax.texts),
    "all_network_boxes_unclipped": all(not p.get_clip_on() for p in _network_boxes),
    "all_network_edges_unclipped": all(not line.get_clip_on() for line in ax.lines),
    "minimum_network_box_zorder": min(p.get_zorder() for p in _network_boxes),
    "minimum_network_edge_zorder": min(line.get_zorder() for line in ax.lines),
}
fig.canvas.draw()
_renderer = fig.canvas.get_renderer()
_baseline_ellipsis = [t for t in ax.texts
                      if t.get_text() == "..." and t.get_position()[0] > 7.0]
_artist_audit["baseline_ellipsis_count"] = len(_baseline_ellipsis)
_artist_audit["baseline_ellipsis_clear_of_network_boxes"] = (
    len(_baseline_ellipsis) == 1 and
    not any(_baseline_ellipsis[0].get_window_extent(_renderer).overlaps(
        box.get_window_extent(_renderer)) for box in _network_boxes)
)
with open("figure2_panel_A_artist_audit.json", "w") as _handle:
    _json.dump(_artist_audit, _handle, indent=2, sort_keys=True)
'''
    marker = "\nplt.close(fig)\n"
    if source.count(marker) != 1:
        raise RuntimeError("Figure 2A close marker is not unique")
    source = source.replace(marker, "\n" + audit_injection + marker)

    previous = {}
    previous_paths = {}
    for suffix in ("png", "pdf", "svg"):
        preserved = args.output_root / ("fig2_panel_a_before_graphic_repair." + suffix)
        path = preserved if preserved.is_file() else (
            args.output_root / ("fig2_panel_a_final." + suffix))
        previous[suffix] = sha256_file(path) if path.is_file() else None
        previous_paths[suffix] = str(path) if path.is_file() else None

    with tempfile.TemporaryDirectory(prefix="fig2_panel_a_final_") as temporary:
        temporary = Path(temporary)
        script = temporary / "figure2_panel_A_final_runtime.py"
        script.write_text(source)
        environment = os.environ.copy()
        environment.update(MPLBACKEND="Agg", OMP_NUM_THREADS="1",
                           OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                           NUMEXPR_NUM_THREADS="1")
        subprocess.run([sys.executable, str(script)], check=True,
                       cwd=str(temporary), env=environment)
        for suffix in ("png", "pdf", "svg"):
            shutil.copy2(str(temporary / ("figure2_panel_A." + suffix)),
                         str(args.output_root / ("fig2_panel_a_final." + suffix)))
        with (temporary / "figure2_panel_A_artist_audit.json").open() as handle:
            artist_audit = json.load(handle)

    expected_artists = {
        "network_box_count": 8, "output_box_count": 1,
        "network_edge_line_count": 112, "node_circle_count": 64,
        "triangle_outline_count": 1, "arrow_count": 2,
    }
    artist_counts_match = all(artist_audit[key] == value
                              for key, value in expected_artists.items())
    line_repair_pass = (artist_counts_match and artist_audit["all_network_boxes_unclipped"] and
                        artist_audit["all_network_edges_unclipped"] and
                        artist_audit["baseline_ellipsis_clear_of_network_boxes"] and
                        artist_audit["minimum_network_box_zorder"] >= 2 and
                        artist_audit["minimum_network_edge_zorder"] >= 3)
    artifacts = {suffix: sha256_file(args.output_root / ("fig2_panel_a_final." + suffix))
                 for suffix in ("png", "pdf", "svg")}
    preview_created = create_preview(
        args.output_root / "fig2_panel_a_final.png",
        args.output_root / "fig2_final.png",
        args.output_root / "fig2_final_preview.png")
    verification = {
        "pass": line_repair_pass and visible_before == visible_after,
        "previous_source_output_identity": {
            "legacy_source": str(source_path),
            "legacy_source_sha256": sha256_file(source_path),
            "previous_output_paths": previous_paths,
            "previous_output_sha256": previous,
        },
        "code_change_summary": [
            "explicit z-order for boxes, internal edges, nodes, outlines, and arrows",
            "clipping disabled for schematic strokes and network boxes",
            "round caps and joins for network-edge antialiasing",
            "baseline ellipsis moved into whitespace so it cannot obscure a box border",
            "embedded TrueType PDF text and live SVG text enabled",
            "tight-bounding-box padding made explicit for PNG, PDF, and SVG",
        ],
        "scientific_text_unchanged": visible_before == visible_after,
        "visible_scientific_text": list(visible_after),
        "missing_line_issue_resolved": line_repair_pass,
        "artist_audit": artist_audit,
        "expected_artist_counts": expected_artists,
        "final_artifact_sha256": artifacts,
        "preview_created": preview_created,
    }
    write_json(args.output_root / "fig2a_graphic_repair_verification.json", verification)
    if not verification["pass"]:
        raise RuntimeError("Figure 2A graphic repair verification failed")


if __name__ == "__main__":
    main()
