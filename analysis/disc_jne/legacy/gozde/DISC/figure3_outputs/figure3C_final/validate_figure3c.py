#!/usr/bin/env python3
"""
Validate Figure 3C population-specific CSD analysis.

Checks:
1. Electrode depth axis and spacing.
2. Reconstructed total LFP versus stored total LFP.
3. CSD from reconstructed total LFP versus CSD from stored total LFP.
4. Linearity: sum of population-specific CSDs versus CSD of summed populations.
5. Figure 3C trial percentages sum to 100%.
6. Reports populations excluded from the manuscript grouping.

Run:
python validate_figure3c.py
"""

import csv
import pickle
from pathlib import Path

import numpy as np


DATA_ROOT = Path("/home/aland/data")
OFFLINE_ROOT = Path("/home/gozde/DISC/figure3_outputs/offline_lfp")
FIGURE3C_DIR = Path("/home/gozde/DISC/figure3_outputs/figure3C_final")

VALID_TRIALS = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
    11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
    21, 23, 24, 25, 26,
]

GROUPED_NATIVE_POPS = {
    "IT2", "IT3",
    "ITS4",
    "ITP4",
    "IT5A", "IT5B",
    "PT5B",
    "IT6", "CT5A", "CT5B", "CT6",
    "PV2", "PV3", "PV4", "PV5A", "PV5B", "PV6",
    "SOM2", "SOM3", "SOM4", "SOM5A", "SOM5B", "SOM6",
    "VIP2", "VIP3", "VIP4", "VIP5A", "VIP5B", "VIP6",
    "NGF1", "NGF2", "NGF3", "NGF4", "NGF5A", "NGF5B", "NGF6",
}


def load_pickle(path):
    with path.open("rb") as handle:
        return pickle.load(handle)


def cfg_value(cfg, name):
    if isinstance(cfg, dict):
        return cfg.get(name)
    return getattr(cfg, name, None)


def orient_time_by_electrode(array, n_electrodes):
    arr = np.asarray(array, dtype=float)

    if arr.ndim != 2:
        raise ValueError("Expected a 2-D array, got shape {}".format(arr.shape))

    if arr.shape[1] == n_electrodes:
        return arr

    if arr.shape[0] == n_electrodes:
        return arr.T

    raise ValueError(
        "Cannot identify electrode dimension in shape {} with {} electrodes."
        .format(arr.shape, n_electrodes)
    )


def csd_from_lfp(lfp, depths, order):
    sorted_lfp = lfp[:, order]
    first = np.gradient(sorted_lfp, depths, axis=1, edge_order=2)
    second = np.gradient(first, depths, axis=1, edge_order=2)
    return -second


def comparison_metrics(reference, estimate):
    ref = np.asarray(reference, dtype=float).ravel()
    est = np.asarray(estimate, dtype=float).ravel()

    if ref.size != est.size:
        raise ValueError("Arrays have different sizes.")

    difference = est - ref
    rmse = float(np.sqrt(np.mean(difference ** 2)))
    ref_rms = float(np.sqrt(np.mean(ref ** 2)))
    nrmse = rmse / ref_rms if ref_rms > 0 else np.nan
    max_abs = float(np.max(np.abs(difference)))

    if np.std(ref) > 0 and np.std(est) > 0:
        corr = float(np.corrcoef(ref, est)[0, 1])
    else:
        corr = np.nan

    return corr, nrmse, max_abs


def load_npz_populations(path):
    populations = {}

    with np.load(path, allow_pickle=False) as data:
        for key in data.files:
            if key.startswith("LFP__"):
                populations[key.split("LFP__", 1)[1]] = np.asarray(
                    data[key], dtype=float
                )

    if not populations:
        raise RuntimeError("No LFP__<population> arrays found in {}".format(path))

    return populations


def inspect_percentage_csv():
    csv_path = FIGURE3C_DIR / "figure3_panel_C_trial_percentages.csv"

    print("\n=== Percentage-normalization check ===")

    if not csv_path.is_file():
        print("NOT FOUND:", csv_path)
        return False

    maximum_deviation = 0.0

    with csv_path.open("r", newline="") as handle:
        reader = csv.DictReader(handle)

        for row in reader:
            trial = row["trial"]
            values = [
                float(value)
                for key, value in row.items()
                if key != "trial"
            ]
            total = float(sum(values))
            deviation = abs(total - 100.0)
            maximum_deviation = max(maximum_deviation, deviation)
            print(
                "trial {:>2}: sum = {:12.8f}%".format(trial, total)
            )

    passed = maximum_deviation < 1e-6
    print("Maximum deviation from 100%: {:.3e}".format(maximum_deviation))
    print("Normalization:", "PASS" if passed else "FAIL")
    return passed


def main():
    lfp_correlations = []
    lfp_nrmse_values = []
    csd_correlations = []
    csd_nrmse_values = []
    linearity_nrmse_values = []

    chosen_axis = None

    print("=== Figure 3C validation ===")

    for trial in VALID_TRIALS:
        trial_dir = DATA_ROOT / "peak_trial_{}".format(trial)
        sim_data_path = trial_dir / "simData.pkl"
        sim_config_path = trial_dir / "simConfig.pkl"
        npz_path = (
            OFFLINE_ROOT
            / "peak_trial_{}".format(trial)
            / "reconstructed_lfp_pops.npz"
        )

        missing = [
            str(path)
            for path in (sim_data_path, sim_config_path, npz_path)
            if not path.is_file()
        ]

        if missing:
            print("trial {} SKIPPED; missing: {}".format(trial, missing))
            continue

        sim_data = load_pickle(sim_data_path)
        sim_config = load_pickle(sim_config_path)
        positions = np.asarray(cfg_value(sim_config, "recordLFP"), dtype=float)

        if positions.ndim != 2:
            raise ValueError(
                "recordLFP has unexpected shape {}".format(positions.shape)
            )

        ranges = np.ptp(positions, axis=0)
        depth_axis_index = int(np.argmax(ranges))
        axis_names = ["x", "y", "z"][:positions.shape[1]]
        axis_name = axis_names[depth_axis_index]
        order = np.argsort(positions[:, depth_axis_index])
        depths = positions[order, depth_axis_index]
        spacing = np.diff(depths)

        if chosen_axis is None:
            chosen_axis = axis_name
            print("\nElectrode coordinates from trial {}:".format(trial))
            print("  coordinate ranges:", ranges)
            print("  inferred depth axis:", axis_name)
            print(
                "  depth range: {:.6g} to {:.6g}".format(
                    depths.min(), depths.max()
                )
            )
            print(
                "  spacing: min={:.6g}, median={:.6g}, max={:.6g}".format(
                    spacing.min(), np.median(spacing), spacing.max()
                )
            )
            print("  sorted depths:", depths)

        populations = load_npz_populations(npz_path)
        first_array = next(iter(populations.values()))
        n_electrodes = positions.shape[0]
        first_array = orient_time_by_electrode(first_array, n_electrodes)
        n_time = first_array.shape[0]

        population_arrays = {
            name: orient_time_by_electrode(array, n_electrodes)
            for name, array in populations.items()
        }

        if "LFP" not in sim_data:
            raise KeyError("{} does not contain simData['LFP'].".format(sim_data_path))

        stored_total_lfp = orient_time_by_electrode(
            sim_data["LFP"], n_electrodes
        )

        if stored_total_lfp.shape[0] != n_time:
            common_time = min(stored_total_lfp.shape[0], n_time)
            stored_total_lfp = stored_total_lfp[:common_time]
            population_arrays = {
                name: array[:common_time]
                for name, array in population_arrays.items()
            }

        reconstructed_total_lfp = np.sum(
            np.stack(list(population_arrays.values()), axis=0),
            axis=0,
        )

        lfp_corr, lfp_nrmse, _ = comparison_metrics(
            stored_total_lfp,
            reconstructed_total_lfp,
        )

        stored_total_csd = csd_from_lfp(
            stored_total_lfp, depths, order
        )
        reconstructed_total_csd = csd_from_lfp(
            reconstructed_total_lfp, depths, order
        )

        csd_corr, csd_nrmse, _ = comparison_metrics(
            stored_total_csd,
            reconstructed_total_csd,
        )

        sum_population_csds = np.sum(
            np.stack(
                [
                    csd_from_lfp(array, depths, order)
                    for array in population_arrays.values()
                ],
                axis=0,
            ),
            axis=0,
        )

        _, linearity_nrmse, _ = comparison_metrics(
            reconstructed_total_csd,
            sum_population_csds,
        )

        lfp_correlations.append(lfp_corr)
        lfp_nrmse_values.append(lfp_nrmse)
        csd_correlations.append(csd_corr)
        csd_nrmse_values.append(csd_nrmse)
        linearity_nrmse_values.append(linearity_nrmse)

        excluded = sorted(set(population_arrays) - GROUPED_NATIVE_POPS)

        print(
            "trial {:>2}: "
            "LFP corr={:.12f}, LFP NRMSE={:.3e}; "
            "CSD corr={:.12f}, CSD NRMSE={:.3e}; "
            "linearity NRMSE={:.3e}".format(
                trial,
                lfp_corr,
                lfp_nrmse,
                csd_corr,
                csd_nrmse,
                linearity_nrmse,
            )
        )

        if trial == VALID_TRIALS[0]:
            print("\nPopulations excluded from Figure 3C denominator:")
            print(" ", excluded if excluded else "None")
            print(
                "  Number included: {}".format(
                    len(set(population_arrays) & GROUPED_NATIVE_POPS)
                )
            )
            print("  Number excluded:", len(excluded))
            print("")

    if not lfp_correlations:
        raise RuntimeError("No trials were validated.")

    print("\n=== Across-trial summary ===")
    print("Trials validated:", len(lfp_correlations))
    print("Depth axis:", chosen_axis)
    print(
        "Minimum reconstructed/stored LFP correlation: {:.12f}".format(
            np.nanmin(lfp_correlations)
        )
    )
    print(
        "Maximum reconstructed/stored LFP NRMSE: {:.3e}".format(
            np.nanmax(lfp_nrmse_values)
        )
    )
    print(
        "Minimum reconstructed/stored CSD correlation: {:.12f}".format(
            np.nanmin(csd_correlations)
        )
    )
    print(
        "Maximum reconstructed/stored CSD NRMSE: {:.3e}".format(
            np.nanmax(csd_nrmse_values)
        )
    )
    print(
        "Maximum CSD linearity NRMSE: {:.3e}".format(
            np.nanmax(linearity_nrmse_values)
        )
    )

    numerical_pass = (
        np.nanmin(lfp_correlations) > 0.999999
        and np.nanmax(lfp_nrmse_values) < 1e-6
        and np.nanmin(csd_correlations) > 0.999999
        and np.nanmax(csd_nrmse_values) < 1e-6
        and np.nanmax(linearity_nrmse_values) < 1e-10
    )

    normalization_pass = inspect_percentage_csv()

    print("\n=== FINAL RESULT ===")
    print("Numerical reconstruction:", "PASS" if numerical_pass else "CHECK")
    print("Percentage normalization:", "PASS" if normalization_pass else "CHECK")

    if numerical_pass and normalization_pass:
        print(
            "All numerical checks passed. Next, visually inspect a total-CSD "
            "depth-by-time map and confirm the inferred depth axis with the "
            "model geometry."
        )
    else:
        print(
            "At least one check did not pass. Do not finalize Panel C until "
            "the reported discrepancy is understood."
        )


if __name__ == "__main__":
    main()