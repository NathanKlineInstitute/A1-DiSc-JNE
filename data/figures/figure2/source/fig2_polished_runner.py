#!/usr/bin/env python3
"""Run the preserved Figure 2 calculation with presentation-only plot hooks."""
from __future__ import print_function

import importlib.util
import sys
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: fig2_polished_runner.py LEGACY_SOURCE [legacy arguments]")

    source = Path(sys.argv[1]).resolve()
    legacy_arguments = [str(source)] + sys.argv[2:]
    sys.path.insert(0, str(source.parent))
    spec = importlib.util.spec_from_file_location("disc_jne_fig2_preserved", str(source))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # Presentation only: make the already-computed LFP overlays easier to see.
    module.LINEWIDTH_LFP_OVERLAY = 1.15
    original_heatmap = module.plot_csd_heatmap

    def polished_heatmap(*args, **kwargs):
        image = original_heatmap(*args, **kwargs)
        ax = kwargs.get("ax", args[0] if args else None)
        lfp = kwargs.get("lfp", args[2] if len(args) > 2 else None)
        number_of_lfp_lines = int(lfp.shape[0]) if lfp is not None else 0
        for line in ax.lines[:number_of_lfp_lines]:
            line.set_alpha(0.96)
            line.set_linewidth(1.15)
        if kwargs.get("show_ylabel", False):
            handle = Line2D([0], [0], color="black", linewidth=1.15,
                            label="LFP (one global scale)")
            ax.legend(handles=[handle], loc="lower left", fontsize=9.5,
                      frameon=True, framealpha=0.90, borderpad=0.35,
                      handlelength=1.6, borderaxespad=0.35)
        return image

    module.plot_csd_heatmap = polished_heatmap

    # Correct the replicate description without changing any calculation.
    original_suptitle = Figure.suptitle

    def polished_suptitle(figure, text, *args, **kwargs):
        text = text.replace("independent realizations",
                            "stochastic stimulus/input realizations")
        return original_suptitle(figure, text, *args, **kwargs)

    Figure.suptitle = polished_suptitle
    try:
        sys.argv = legacy_arguments
        module.main()
    finally:
        Figure.suptitle = original_suptitle


if __name__ == "__main__":
    main()
