import numpy as np
import pickle
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, filtfilt
import mne
import re

def find_datasets(data_dir):
    return sorted([
        p for p in Path(data_dir).iterdir()
        if p.is_dir() and (p / "simData.pkl").exists()
    ])


def load_simdata(dataset_dir):
    with open(dataset_dir / "simData.pkl", "rb") as f:
        return pickle.load(f)


def save_array(output_dir, name, array):
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / f"{name}.npy", array)


def highpass_filter(data, lowcut, fs, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    b, a = butter(order, low, btype='high')
    return filtfilt(b, a, data)

def compute_mua(
    simData,
    fs=10000,
    lowcut=300,
    window_ms=5,
):
    """
    Compute MUA-like envelopes from somatic membrane potentials.

    Returns
    -------
    dict with:
        mua : array, shape (n_cells, n_samples)
        labels : list[str]
        time_ms : array
    """

    if "dminID" not in simData:
        raise KeyError("simData is missing 'dminID'.")

    if "V_soma" not in simData:
        raise KeyError("simData is missing 'V_soma'.")

    num_to_cellid = {v: k for k, v in simData["dminID"].items()}
    vmx = simData["V_soma"]

    def vm_index(key):
        return int(str(key).split("_")[1])

    def label_index(label):
        m = re.search(r"\d+", str(label))
        return int(m.group()) if m else np.inf

    vm_labeled = []

    for key, trace in vmx.items():
        cell_num = vm_index(key)
        label = num_to_cellid.get(cell_num, key)
        vm_labeled.append((label, np.asarray(trace, dtype=float)))

    if not vm_labeled:
        raise ValueError("No Vm traces found.")

    vm_labeled.sort(key=lambda x: label_index(x[0]))

    labels = [label for label, _ in vm_labeled]
    traces = np.stack([trace for _, trace in vm_labeled])

    window_samples = max(1, int(round(window_ms * fs / 1000)))
    sigma = max(window_samples / 2, 1)

    x = np.arange(-window_samples, window_samples + 1)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()

    mua = np.empty_like(traces)

    for i, trace in enumerate(traces):
        filtered = highpass_filter(trace, lowcut, fs)
        mua[i] = np.convolve(np.abs(filtered), kernel, mode="same")

    time_ms = np.arange(mua.shape[1]) * 1000 / fs

    return {
        "mua": mua,
        "labels": labels,
        "time_ms": time_ms,
    }


def compute_csd_from_lfp(
    lfp,
    sampling_rate=10000,
    start_time_s=0,
    total_depth_mm=2.0,
    smooth_sigma=0.5,
):
    """
    Compute CSD from LFP.

    Parameters
    ----------
    lfp : array, shape (time, depth)
        LFP signal.
    sampling_rate : float
        Sampling rate in Hz.
    start_time_s : float
        Time offset to start analysis.
    total_depth_mm : float
        Total probe depth in mm.
    smooth_sigma : float or None
        Gaussian smoothing along depth before CSD.

    Returns
    -------
    dict with:
        lfp : array, shape (depth, time)
        csd : array, shape (depth - 2, time)
        time_ms : array
        depth_um : array
        csd_depth_um : array
    """

    lfp = np.asarray(lfp)

    if lfp.ndim != 2:
        raise ValueError(f"Expected LFP with shape (time, depth), got {lfp.shape}")

    n_timepoints, n_depths = lfp.shape

    if n_depths < 3:
        raise ValueError("Need at least 3 depth channels to compute CSD.")

    start_idx = int(start_time_s * sampling_rate)

    if start_idx >= n_timepoints:
        raise ValueError("start_time_s exceeds LFP duration.")

    dz_mm = total_depth_mm / (n_depths - 1)
    dz_m = dz_mm / 1000.0

    depth_um = np.arange(n_depths) * dz_mm * 1000
    csd_depth_um = depth_um[1:-1]

    # Convert to depth x time
    lfp = lfp[start_idx:, :].T

    # Remove DC offset per depth channel
    lfp = lfp - np.mean(lfp, axis=1, keepdims=True)

    if smooth_sigma is not None and smooth_sigma > 0:
        lfp_for_csd = gaussian_filter1d(lfp, sigma=smooth_sigma, axis=0)
    else:
        lfp_for_csd = lfp

    csd = -(
        lfp_for_csd[2:, :]
        - 2 * lfp_for_csd[1:-1, :]
        + lfp_for_csd[:-2, :]
    ) / (dz_m ** 2)

    time_ms = (
        np.arange(lfp.shape[1]) / sampling_rate * 1000
        + start_time_s * 1000
    )

    return {
        "lfp": lfp,
        "csd": csd,
        "time_ms": time_ms,
        "depth_um": depth_um,
        "csd_depth_um": csd_depth_um,
    }
