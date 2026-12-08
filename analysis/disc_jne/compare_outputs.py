#!/usr/bin/env python3
"""Compare reproduced Figure 2/3 numbers and panels to final legacy references."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import compare_numeric_csv, write_json
from config import LEGACY_DIR


def image_compare(actual, expected):
    actual_array = plt.imread(str(actual))
    expected_array = plt.imread(str(expected))
    result = {"actual": str(actual), "expected": str(expected),
              "actual_shape": list(actual_array.shape), "expected_shape": list(expected_array.shape)}
    if actual_array.shape != expected_array.shape:
        result.update(exact=False, rmse=None, maximum_absolute_error=None)
        return result
    difference = actual_array.astype(float) - expected_array.astype(float)
    result.update(exact=bool(np.array_equal(actual_array, expected_array)),
                  rmse=float(np.sqrt(np.mean(np.square(difference)))),
                  maximum_absolute_error=float(np.max(np.abs(difference))))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reproduced-root", type=Path, required=True)
    parser.add_argument("--original-fig2-dir", type=Path, required=True)
    parser.add_argument("--original-fig3-dir", type=Path, required=True)
    parser.add_argument("--json-out", type=Path, required=True)
    args = parser.parse_args()
    numeric = {
        "figure2": compare_numeric_csv(
            args.reproduced_root / "fig2_numerical_summary.csv",
            LEGACY_DIR / "sim_figures/figure2bcversion2/figure2_response_metrics_summary_0_25ms.csv",
            ("condition", "metric"), atol=1e-10, rtol=1e-10),
        "figure3B": compare_numeric_csv(
            args.reproduced_root / "figure3_panels/B_LFP/figure3_panel_B_summary_0_25ms.csv",
            LEGACY_DIR / "figure3_outputs/FINAL_PAPER/B_LFP/figure3_panel_B_summary_0_25ms.csv",
            ("population",), atol=1e-9, rtol=1e-9),
        "figure3C": compare_numeric_csv(
            args.reproduced_root / "figure3_panels/C_CSD/figure3_panel_C_summary_0_25ms.csv",
            LEGACY_DIR / "figure3_outputs/FINAL_PAPER/C_CSD/figure3_panel_C_summary_0_25ms.csv",
            ("population",), atol=1e-9, rtol=1e-9),
        "figure3D": compare_numeric_csv(
            args.reproduced_root / "figure3_panels/D_MUA/figure3_panel_D_summary_0_25ms.csv",
            LEGACY_DIR / "figure3_outputs/FINAL_PAPER/D_MUA/figure3_panel_D_summary_0_25ms.csv",
            ("population",), atol=1e-9, rtol=1e-9),
    }
    images = {
        "figure2": image_compare(
            args.reproduced_root / "fig2_recreated.png",
            args.original_fig2_dir / "figure2_MAIN_panel_C_mean_sem_CSD_heatmap.png"),
        "figure3B": image_compare(
            args.reproduced_root / "figure3_panels/B_LFP/figure3_panel_B_LFP_0_25ms.png",
            args.original_fig3_dir / "B_LFP/figure3_panel_B_LFP_0_25ms.png"),
        "figure3C": image_compare(
            args.reproduced_root / "figure3_panels/C_CSD/figure3_panel_C_CSD_0_25ms.png",
            args.original_fig3_dir / "C_CSD/figure3_panel_C_CSD_0_25ms.png"),
        "figure3D": image_compare(
            args.reproduced_root / "figure3_panels/D_MUA/figure3_panel_D_MUA_0_25ms.png",
            args.original_fig3_dir / "D_MUA/figure3_panel_D_MUA_0_25ms.png"),
    }
    fig2_numeric = numeric["figure2"]["match"]
    fig3_numeric = all(numeric[key]["match"] for key in ("figure3B", "figure3C", "figure3D"))
    fig2_class = "EXACT" if fig2_numeric and images["figure2"]["exact"] else (
        "NUMERICALLY_EQUIVALENT" if fig2_numeric else "NOT_REPRODUCED")
    fig3_images_exact = all(images[key]["exact"] for key in ("figure3B", "figure3C", "figure3D"))
    fig3_class = "EXACT" if fig3_numeric and fig3_images_exact else (
        "NUMERICALLY_EQUIVALENT" if fig3_numeric else "NOT_REPRODUCED")
    report = {"classification": {"figure2": fig2_class, "figure3": fig3_class},
              "numeric": numeric, "images": images,
              "note": "Figure 3 E and the B-E combined layout are deterministic derivatives of reproduced B-D means; legacy B-D panels are compared directly."}
    write_json(args.json_out, report)
    print(args.json_out.read_text())
    raise SystemExit(0 if fig2_numeric and fig3_numeric else 1)


if __name__ == "__main__":
    main()
