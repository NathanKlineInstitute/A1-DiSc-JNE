from pathlib import Path
import argparse
import numpy as np
from sim_utils import load_simdata, find_datasets, compute_mua, compute_csd_from_lfp
from sim_plotting import plot_lfp, plot_csd, plot_mua

def process_dataset(dataset_dir, output_root):
    dataset_name = dataset_dir.name
    output_dir = output_root / dataset_name
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[LOAD] {dataset_name}")
    simData = load_simdata(dataset_dir)

    print(f"[LFP] {dataset_name}")
    lfp = np.asarray(simData["LFP"])
    # save_array(output_dir, "lfp_raw_time_depth", lfp)

    print(f"[CSD] {dataset_name}")
    csd_result = compute_csd_from_lfp(lfp)

    # save_array(output_dir, "csd", csd_result["csd"])
    # save_array(output_dir, "lfp_for_csd_depth_time", csd_result["lfp"])
    # save_array(output_dir, "time_ms", csd_result["time_ms"])
    # save_array(output_dir, "depth_um", csd_result["depth_um"])
    # save_array(output_dir, "csd_depth_um", csd_result["csd_depth_um"])

    print(f"[MUA] {dataset_name}")
    mua_result = compute_mua(simData)

    # save_array(output_dir, "mua", mua_result["mua"])
    # save_array(output_dir, "mua_time_ms", mua_result["time_ms"])
    #
    # with open(output_dir / "mua_labels.txt", "w") as f:
    #     f.write("\n".join(map(str, mua_result["labels"])))

    metadata = {
        "dataset": dataset_name,
        "lfp_raw_time_depth_shape": list(lfp.shape),
        "lfp_for_csd_depth_time_shape": list(csd_result["lfp"].shape),
        "csd_shape": list(csd_result["csd"].shape),
        "mua_shape": list(mua_result["mua"].shape),
        "n_mua_labels": len(mua_result["labels"]),
    }

    # with open(output_dir / "metadata.json", "w") as f:
    #     json.dump(metadata, f, indent=2)

    print(f"[DONE] {dataset_name}")

def plot_dataset(dataset_dir):

    dataset_name = dataset_dir.name

    print(f"[LOAD] {dataset_name}")
    simData = load_simdata(dataset_dir)

    print(f"[LFP] {dataset_name}")
    lfp = np.asarray(simData["LFP"])

    print(f"[CSD] {dataset_name}")
    csd_result = compute_csd_from_lfp(lfp)

    print(f"[MUA] {dataset_name}")
    mua_result = compute_mua(simData)

    plot_lfp(
        lfp=csd_result["lfp"],
        time_ms=csd_result["time_ms"],
        depth_um=csd_result["depth_um"],
        dataset_name=dataset_name,
    )

    plot_csd(
        csd_result=csd_result,
        dataset_name=dataset_name,
    )

    plot_mua(
        mua_result=mua_result,
        dataset_name=dataset_name,
    )

    print(f"[DONE] {dataset_name}")

def main():
    parser = argparse.ArgumentParser(
        description="Generate LFP, CSD, and MUA arrays from NetPyNE simulation outputs."
    )

    parser.add_argument(
        "data_dir",
        type=Path,
        help="Folder containing simulation folders with simData.pkl files.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("processed_signals"),
        help="Output folder for processed arrays.",
    )

    args = parser.parse_args()

    datasets = find_datasets(args.data_dir)
    print(f"Found {len(datasets)} datasets.")

    for i, dataset_dir in enumerate(datasets):
        # TODO: remove this if clause when ready to analyze all data
        if i > 0:
            return
        # Use this function to save the data in individual Numpy arrays (if needed)
        # process_dataset(dataset_dir, args.output)

        # Plot LFP, CSD, and MUA
        plot_dataset(dataset_dir)

    print("All datasets processed.")


if __name__ == "__main__":
    main()
