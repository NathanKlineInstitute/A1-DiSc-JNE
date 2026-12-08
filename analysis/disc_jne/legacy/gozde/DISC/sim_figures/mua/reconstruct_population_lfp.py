#!/usr/bin/env python3

"""
Reconstruct population-specific LFPs offline from saved NetPyNE files.

Required files inside one trial directory:
    simData.pkl
    cellsData.pkl
    simConfig.pkl

Outputs:
    reconstructed_lfp_pops.npz
    reconstruction_validation.txt
    reconstruction_validation.png

This script does not modify or rerun the original simulation.
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from netpyne.support.recxelectrode import RecXElectrode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reconstruct population-specific LFP from iMembrane."
    )

    parser.add_argument(
        "trial_dir",
        type=Path,
        help="Trial directory containing simData.pkl, cellsData.pkl, and simConfig.pkl.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Default: <trial_dir>/offline_lfp",
    )

    parser.add_argument(
        "--progress-every",
        type=int,
        default=250,
        help="Print progress after this many cells.",
    )

    parser.add_argument(
        "--max-cells",
        type=int,
        default=None,
        help="Optional debugging limit. Omit to use all cells.",
    )

    parser.add_argument(
        "--no-compressed",
        action="store_true",
        help="Use uncompressed NPZ output.",
    )

    return parser.parse_args()


def load_pickle(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")

    print(f"Loading: {path}")

    with path.open("rb") as file_handle:
        return pickle.load(file_handle)


def get_current_for_gid(currents: dict, gid: Any) -> np.ndarray:
    if gid in currents:
        return np.asarray(currents[gid], dtype=np.float64)

    string_gid = str(gid)

    if string_gid in currents:
        return np.asarray(currents[string_gid], dtype=np.float64)

    raise KeyError(f"No iMembrane data found for GID {gid}")


def normalize_stored_lfp(
    stored_lfp: np.ndarray,
    number_of_times: int,
    number_of_electrodes: int,
) -> np.ndarray:
    """
    Return stored LFP as shape:
        time x electrode
    """

    array = np.asarray(stored_lfp, dtype=np.float64)

    if array.ndim != 2:
        raise ValueError(
            f"Stored LFP must be two-dimensional; found shape {array.shape}"
        )

    expected = (number_of_times, number_of_electrodes)

    if array.shape == expected:
        return array

    if array.shape == expected[::-1]:
        print(
            "Stored LFP appears to be electrode x time; "
            "transposing to time x electrode."
        )
        return array.T

    raise ValueError(
        "Stored LFP shape does not match reconstructed dimensions.\n"
        f"Stored shape: {array.shape}\n"
        f"Expected: {expected} or {expected[::-1]}"
    )


def clear_transfer_resistance_cache(
    electrode: RecXElectrode,
    gid: Any,
) -> None:
    """
    Avoid retaining transfer matrices for all 12,908 cells.

    Attribute names differ slightly across NetPyNE versions, so this
    safely checks several possible internal dictionaries.
    """

    possible_names = (
        "transferResistances",
        "transferResistance",
        "transfer_resistances",
    )

    for attribute_name in possible_names:
        cache = getattr(electrode, attribute_name, None)

        if isinstance(cache, dict):
            cache.pop(gid, None)
            cache.pop(str(gid), None)


def safe_correlation(first: np.ndarray, second: np.ndarray) -> float:
    first_flat = np.asarray(first).ravel()
    second_flat = np.asarray(second).ravel()

    if np.std(first_flat) == 0 or np.std(second_flat) == 0:
        return float("nan")

    return float(np.corrcoef(first_flat, second_flat)[0, 1])


def normalized_rmse(reference: np.ndarray, estimate: np.ndarray) -> float:
    error = estimate - reference
    rmse = float(np.sqrt(np.mean(error**2)))
    reference_rms = float(np.sqrt(np.mean(reference**2)))

    if reference_rms == 0:
        return float("nan")

    return rmse / reference_rms


def best_scalar_fit(
    reference: np.ndarray,
    estimate: np.ndarray,
) -> tuple[float, np.ndarray]:
    """
    Find scalar a minimizing:
        ||reference - a * estimate||^2
    """

    denominator = float(np.sum(estimate * estimate))

    if denominator == 0:
        return float("nan"), estimate.copy()

    scale = float(np.sum(reference * estimate) / denominator)
    return scale, scale * estimate


def create_validation_plot(
    stored_lfp: np.ndarray,
    reconstructed_lfp: np.ndarray,
    time_ms: np.ndarray,
    output_path: Path,
) -> None:
    number_of_electrodes = stored_lfp.shape[1]

    representative_electrodes = sorted(
        set(
            [
                0,
                number_of_electrodes // 4,
                number_of_electrodes // 2,
                (3 * number_of_electrodes) // 4,
                number_of_electrodes - 1,
            ]
        )
    )

    figure, axes = plt.subplots(
        len(representative_electrodes),
        1,
        figsize=(11, 2.4 * len(representative_electrodes)),
        sharex=True,
    )

    if len(representative_electrodes) == 1:
        axes = [axes]

    for axis, electrode_index in zip(axes, representative_electrodes):
        axis.plot(
            time_ms,
            stored_lfp[:, electrode_index],
            linewidth=1.2,
            label="Stored total LFP",
        )

        axis.plot(
            time_ms,
            reconstructed_lfp[:, electrode_index],
            linewidth=1.0,
            linestyle="--",
            label="Reconstructed population sum",
        )

        correlation = safe_correlation(
            stored_lfp[:, electrode_index],
            reconstructed_lfp[:, electrode_index],
        )

        axis.set_ylabel(f"E{electrode_index}\nLFP")
        axis.set_title(f"Electrode {electrode_index}: r = {correlation:.6f}")

        if electrode_index == representative_electrodes[0]:
            axis.legend(frameon=False)

    axes[-1].set_xlabel("Time (ms)")

    figure.suptitle(
        "Stored total LFP versus offline reconstructed population sum",
        y=0.998,
    )

    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()

    trial_dir = args.trial_dir.expanduser().resolve()

    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else trial_dir / "offline_lfp"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    sim_data = load_pickle(trial_dir / "simData.pkl")
    cells = load_pickle(trial_dir / "cellsData.pkl")
    config = load_pickle(trial_dir / "simConfig.pkl")

    if "iMembrane" not in sim_data:
        raise KeyError("simData.pkl does not contain 'iMembrane'.")

    if "LFP" not in sim_data:
        raise KeyError("simData.pkl does not contain total 'LFP'.")

    currents = sim_data["iMembrane"]

    electrode_locations = np.asarray(config.recordLFP, dtype=np.float64)

    if electrode_locations.ndim != 2 or electrode_locations.shape[1] != 3:
        raise ValueError(
            "recordLFP must have shape electrode x 3. "
            f"Found {electrode_locations.shape}"
        )

    number_of_electrodes = electrode_locations.shape[0]

    first_gid = next(iter(cells))
    first_current = get_current_for_gid(currents, first_gid)

    if first_current.ndim != 2:
        raise ValueError(
            f"iMembrane for GID {first_gid} has shape {first_current.shape}; "
            "expected time x segment."
        )

    number_of_times = first_current.shape[0]

    print("\n" + "=" * 78)
    print("OFFLINE POPULATION-LFP RECONSTRUCTION")
    print("=" * 78)
    print(f"Trial directory:       {trial_dir}")
    print(f"Total cells:           {len(cells)}")
    print(f"Recorded time samples: {number_of_times}")
    print(f"Electrodes:            {number_of_electrodes}")
    print(f"Output directory:      {output_dir}")

    # RecXElectrode expects coordinates as 3 x number_of_sites.
    electrode = RecXElectrode(electrode_locations.T)

    population_lfps: dict[str, np.ndarray] = {}
    population_cell_counts: dict[str, int] = defaultdict(int)
    population_segment_counts: dict[str, int] = defaultdict(int)

    reconstructed_total = np.zeros(
        (number_of_times, number_of_electrodes),
        dtype=np.float64,
    )

    cell_items = list(cells.items())

    if args.max_cells is not None:
        cell_items = cell_items[: args.max_cells]
        print(f"DEBUG LIMIT: processing only {len(cell_items)} cells")

    start_time = time.time()

    for cell_index, (gid, cell) in enumerate(cell_items, start=1):
        population = str(cell.get("pop", "Unknown"))
        segment_coordinates = cell.get("segCoords")

        if segment_coordinates is None:
            raise ValueError(f"GID {gid} has no segCoords.")

        cell_current = get_current_for_gid(currents, gid)

        if cell_current.shape[0] != number_of_times:
            raise ValueError(
                f"GID {gid}: inconsistent number of time samples. "
                f"Expected {number_of_times}, found {cell_current.shape[0]}"
            )

        p0 = np.asarray(segment_coordinates["p0"])

        if p0.ndim != 2:
            raise ValueError(
                f"GID {gid}: unexpected p0 shape {p0.shape}"
            )

        number_of_segments = p0.shape[1]

        if cell_current.shape[1] != number_of_segments:
            raise ValueError(
                f"GID {gid}: geometry/current mismatch. "
                f"Geometry segments={number_of_segments}, "
                f"current segments={cell_current.shape[1]}"
            )

        # Use NetPyNE's own line-source transfer-resistance calculation.
        electrode.calcTransferResistance(gid, segment_coordinates)

        transfer_resistance = np.asarray(
            electrode.getTransferResistance(gid),
            dtype=np.float64,
        )

        expected_transfer_shape = (
            number_of_electrodes,
            number_of_segments,
        )

        if transfer_resistance.shape == expected_transfer_shape:
            pass
        elif transfer_resistance.shape == expected_transfer_shape[::-1]:
            transfer_resistance = transfer_resistance.T
        else:
            raise ValueError(
                f"GID {gid}: transfer-resistance shape "
                f"{transfer_resistance.shape}; "
                f"expected {expected_transfer_shape}"
            )

        # NetPyNE runtime calculation:
        #     ecp = dot(transfer_resistance, segment_current)
        #
        # Here all times are processed simultaneously:
        #     time x segment @ segment x electrode
        cell_lfp = cell_current @ transfer_resistance.T

        if population not in population_lfps:
            population_lfps[population] = np.zeros(
                (number_of_times, number_of_electrodes),
                dtype=np.float64,
            )

        population_lfps[population] += cell_lfp
        reconstructed_total += cell_lfp

        population_cell_counts[population] += 1
        population_segment_counts[population] += number_of_segments

        clear_transfer_resistance_cache(electrode, gid)

        if (
            cell_index == 1
            or cell_index % args.progress_every == 0
            or cell_index == len(cell_items)
        ):
            elapsed = time.time() - start_time
            rate = cell_index / elapsed if elapsed > 0 else float("nan")
            remaining = len(cell_items) - cell_index
            eta_seconds = remaining / rate if rate > 0 else float("nan")

            print(
                f"Processed {cell_index:6d}/{len(cell_items):6d} cells | "
                f"{rate:7.2f} cells/s | "
                f"ETA {eta_seconds / 60.0:7.2f} min"
            )

    stored_lfp = normalize_stored_lfp(
        sim_data["LFP"],
        number_of_times=number_of_times,
        number_of_electrodes=number_of_electrodes,
    )

    raw_correlation = safe_correlation(stored_lfp, reconstructed_total)
    raw_nrmse = normalized_rmse(stored_lfp, reconstructed_total)

    scalar, scaled_reconstruction = best_scalar_fit(
        stored_lfp,
        reconstructed_total,
    )

    scaled_correlation = safe_correlation(stored_lfp, scaled_reconstruction)
    scaled_nrmse = normalized_rmse(stored_lfp, scaled_reconstruction)

    maximum_absolute_error = float(
        np.max(np.abs(reconstructed_total - stored_lfp))
    )

    stored_rms = float(np.sqrt(np.mean(stored_lfp**2)))
    reconstructed_rms = float(np.sqrt(np.mean(reconstructed_total**2)))

    if "t" in sim_data:
        time_ms = np.asarray(sim_data["t"], dtype=np.float64).ravel()

        if time_ms.size != number_of_times:
            print(
                "Warning: simData['t'] length does not match LFP length; "
                "constructing time from recordStep."
            )
            time_ms = np.arange(number_of_times) * float(config.recordStep)
    else:
        time_ms = np.arange(number_of_times) * float(config.recordStep)

    populations = sorted(population_lfps)

    output_payload: dict[str, np.ndarray] = {
        "time_ms": time_ms,
        "electrode_locations": electrode_locations,
        "stored_total_lfp": stored_lfp,
        "reconstructed_total_lfp": reconstructed_total,
        "populations": np.asarray(populations, dtype=str),
        "population_cell_counts": np.asarray(
            [population_cell_counts[population] for population in populations],
            dtype=np.int64,
        ),
        "population_segment_counts": np.asarray(
            [
                population_segment_counts[population]
                for population in populations
            ],
            dtype=np.int64,
        ),
    }

    for population in populations:
        output_payload[f"LFP__{population}"] = population_lfps[population]

    npz_path = output_dir / "reconstructed_lfp_pops.npz"

    if args.no_compressed:
        np.savez(npz_path, **output_payload)
    else:
        np.savez_compressed(npz_path, **output_payload)

    validation_path = output_dir / "reconstruction_validation.txt"

    with validation_path.open("w", encoding="utf-8") as report:
        report.write("Offline population-LFP reconstruction validation\n")
        report.write("=" * 72 + "\n")
        report.write(f"Trial directory: {trial_dir}\n")
        report.write(f"Cells processed: {len(cell_items)}\n")
        report.write(f"Populations: {len(populations)}\n")
        report.write(f"Time samples: {number_of_times}\n")
        report.write(f"Electrodes: {number_of_electrodes}\n\n")

        report.write("Comparison with stored total LFP\n")
        report.write("-" * 72 + "\n")
        report.write(f"Raw correlation: {raw_correlation:.12g}\n")
        report.write(f"Raw normalized RMSE: {raw_nrmse:.12g}\n")
        report.write(f"Stored RMS: {stored_rms:.12g}\n")
        report.write(
            f"Reconstructed RMS: {reconstructed_rms:.12g}\n"
        )
        report.write(
            f"Maximum absolute error: {maximum_absolute_error:.12g}\n"
        )
        report.write(f"Best scalar fit: {scalar:.12g}\n")
        report.write(
            f"Scaled correlation: {scaled_correlation:.12g}\n"
        )
        report.write(f"Scaled normalized RMSE: {scaled_nrmse:.12g}\n\n")

        report.write("Population counts\n")
        report.write("-" * 72 + "\n")

        for population in populations:
            report.write(
                f"{population:12s} "
                f"cells={population_cell_counts[population]:6d} "
                f"segments={population_segment_counts[population]:8d}\n"
            )

    validation_plot_path = (
        output_dir / "reconstruction_validation.png"
    )

    create_validation_plot(
        stored_lfp=stored_lfp,
        reconstructed_lfp=reconstructed_total,
        time_ms=time_ms,
        output_path=validation_plot_path,
    )

    print("\n" + "=" * 78)
    print("VALIDATION RESULTS")
    print("=" * 78)
    print(f"Raw correlation:       {raw_correlation:.12g}")
    print(f"Raw normalized RMSE:   {raw_nrmse:.12g}")
    print(f"Stored RMS:            {stored_rms:.12g}")
    print(f"Reconstructed RMS:     {reconstructed_rms:.12g}")
    print(f"Best scalar fit:       {scalar:.12g}")
    print(f"Scaled correlation:    {scaled_correlation:.12g}")
    print(f"Scaled normalized RMSE:{scaled_nrmse:.12g}")

    print("\nSaved:")
    print(f"  {npz_path}")
    print(f"  {validation_path}")
    print(f"  {validation_plot_path}")

    print("\nPopulation keys inside the NPZ file:")
    for population in populations:
        print(f"  LFP__{population}")

    if args.max_cells is not None:
        print(
            "\nWARNING: --max-cells was used, so the reconstructed total "
            "cannot match the complete stored LFP."
        )
    elif raw_correlation >= 0.999 and raw_nrmse <= 0.05:
        print("\nPASS: reconstruction closely matches the stored total LFP.")
    elif abs(raw_correlation) >= 0.999:
        print(
            "\nThe waveform matches closely, but a sign or scale difference "
            "is present. Inspect the scalar-fit value."
        )
    else:
        print(
            "\nThe reconstruction does not yet match sufficiently. "
            "Inspect the validation plot and report before processing "
            "all trials."
        )


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\nERROR:", error, file=sys.stderr)
