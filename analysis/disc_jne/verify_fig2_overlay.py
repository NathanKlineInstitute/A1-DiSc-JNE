#!/usr/bin/env python3
"""Verify the source-level data flow for the Figure 2 CSD/LFP overlay."""
from __future__ import print_function

import argparse
import ast
from pathlib import Path

from common import sha256_file, write_json
from config import LEGACY_DIR


def _function(tree, name):
    return next(node for node in tree.body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == name)


def _assignment(function, name):
    for node in ast.walk(function):
        if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == name
                for target in node.targets):
            return node.value
    raise KeyError("assignment not found: %s" % name)


def _call_name(node):
    if not isinstance(node, ast.Call):
        return None
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def _subscript_key(node):
    if not isinstance(node, ast.Subscript):
        return None
    index = node.slice
    if hasattr(ast, "Index") and isinstance(index, ast.Index):
        index = index.value
    if isinstance(index, ast.Constant):
        return index.value
    if isinstance(index, ast.Str):
        return index.s
    return None


def _names(node):
    return {item.id for item in ast.walk(node) if isinstance(item, ast.Name)}


def _returned_value(function, key):
    for node in ast.walk(function):
        if not isinstance(node, ast.Return) or not isinstance(node.value, ast.Dict):
            continue
        for key_node, value_node in zip(node.value.keys, node.value.values):
            if ((isinstance(key_node, ast.Constant) and key_node.value == key) or
                    (isinstance(key_node, ast.Str) and key_node.s == key)):
                return value_node
    raise KeyError("returned key not found: %s" % key)


def _keyword(call, name):
    return next((item.value for item in call.keywords if item.arg == name), None)


def verify_overlay_source(source_path):
    source_path = Path(source_path)
    tree = ast.parse(source_path.read_text())
    load = _function(tree, "load_dataset_signals")
    extract = _function(tree, "extract_processed_dataset")
    heatmap = _function(tree, "plot_csd_heatmap")
    panel = _function(tree, "plot_panel_c")

    raw_lfp = _assignment(load, "raw_lfp")
    raw_lfp_arg = raw_lfp.args[0] if _call_name(raw_lfp) == "asarray" else None
    csd_result = _assignment(load, "csd_result")
    lfp_bc = _assignment(extract, "lfp_bc_matrix")
    lfp_display = _assignment(extract, "lfp_display_matrix")
    csd_bc_assignments = [node.value for node in ast.walk(extract)
                          if isinstance(node, ast.Assign) and any(
                              isinstance(target, ast.Name) and target.id == "csd_bc_matrix"
                              for target in node.targets)]

    heatmap_calls = [node for node in ast.walk(panel)
                     if isinstance(node, ast.Call) and _call_name(node) == "plot_csd_heatmap"]
    heatmap_call = heatmap_calls[0]
    imshow_calls = [node for node in ast.walk(heatmap)
                    if isinstance(node, ast.Call) and _call_name(node) == "imshow"]
    plot_calls = [node for node in ast.walk(heatmap)
                  if isinstance(node, ast.Call) and _call_name(node) == "plot"
                  and len(node.args) >= 2]
    overlay_expression = next((node.args[1] for node in plot_calls
                               if "lfp" in _names(node.args[1])), None)

    scale_value = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "LFP_OVERLAY_SCALE"
                for target in node.targets):
            scale_value = getattr(node.value, "value", None)
            if scale_value is None:
                scale_value = getattr(node.value, "n", None)

    checks = {
        "raw_lfp_reads_simData_LFP": (
            isinstance(raw_lfp_arg, ast.Subscript)
            and isinstance(raw_lfp_arg.value, ast.Name)
            and raw_lfp_arg.value.id == "sim_data"
            and _subscript_key(raw_lfp_arg) == "LFP"),
        "csd_is_derived_from_raw_lfp": (
            _call_name(csd_result) == "compute_csd_from_lfp"
            and bool(csd_result.args)
            and isinstance(csd_result.args[0], ast.Name)
            and csd_result.args[0].id == "raw_lfp"),
        "lfp_is_baseline_corrected_separately": (
            _call_name(lfp_bc) == "baseline_correct_matrix"
            and bool(lfp_bc.args)
            and _subscript_key(lfp_bc.args[0]) == "lfp"),
        "lfp_display_interpolates_baseline_corrected_lfp": (
            _call_name(lfp_display) == "interpolate_matrix"
            and len(lfp_display.args) > 1
            and isinstance(lfp_display.args[1], ast.Name)
            and lfp_display.args[1].id == "lfp_bc_matrix"),
        "returned_lfp_matrix_is_lfp_display_matrix": (
            isinstance(_returned_value(extract, "lfp_matrix"), ast.Name)
            and _returned_value(extract, "lfp_matrix").id == "lfp_display_matrix"),
        "returned_csd_matrix_is_separate": (
            isinstance(_returned_value(extract, "csd_bc_matrix"), ast.Name)
            and _returned_value(extract, "csd_bc_matrix").id == "csd_bc_matrix"
            and any(_call_name(value) == "baseline_correct_matrix"
                    and _subscript_key(value.args[0]) == "csd"
                    for value in csd_bc_assignments if value.args)),
        "panel_passes_mean_lfp_as_overlay": (
            isinstance(_keyword(heatmap_call, "lfp"), ast.Subscript)
            and "mean_lfp_matrix_by_condition" in _names(_keyword(heatmap_call, "lfp"))),
        "panel_passes_mean_csd_as_heatmap": (
            isinstance(_keyword(heatmap_call, "csd"), ast.Subscript)
            and "mean_csd_by_condition" in _names(_keyword(heatmap_call, "csd"))),
        "imshow_receives_csd": (
            bool(imshow_calls) and bool(imshow_calls[0].args)
            and isinstance(imshow_calls[0].args[0], ast.Name)
            and imshow_calls[0].args[0].id == "csd"),
        "black_waveform_expression_uses_lfp_not_csd": (
            overlay_expression is not None
            and "lfp" in _names(overlay_expression)
            and "csd" not in _names(overlay_expression)),
        "one_global_overlay_scale_is_20": scale_value == 20.0,
        "no_per_depth_lfp_normalization_in_overlay_function": (
            "lfp" in _names(overlay_expression)
            and not any(isinstance(node, (ast.Div, ast.FloorDiv))
                        for node in ast.walk(overlay_expression))),
    }
    return {
        "pass": all(checks.values()),
        "conclusion": (
            "The heat-map array is baseline-corrected CSD. The superimposed black "
            "waveforms are separately baseline-corrected LFP from simData['LFP'], "
            "shown with one global scale factor and no per-depth normalization."),
        "source": str(source_path),
        "source_sha256": sha256_file(source_path),
        "lfp_overlay_scale": scale_value,
        "checks": checks,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path,
                        default=LEGACY_DIR / "figure2bcversion2.py")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    result = verify_overlay_source(args.source)
    if args.json_out:
        write_json(args.json_out, result)
    print(result["conclusion"])
    if not result["pass"]:
        raise SystemExit("Figure 2 overlay verification failed")


if __name__ == "__main__":
    main()
