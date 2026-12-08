"""Frozen numerical settings for the DISC/JNE offline reproduction."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST_DIR = HERE / "manifests"
LEGACY_DIR = HERE / "legacy" / "gozde" / "DISC"

FIG2_MANIFEST = MANIFEST_DIR / "fig2_inputs.csv"
FIG3_MANIFEST = MANIFEST_DIR / "fig3_inputs.csv"

STIM_ONSET_MS = 3000.0
# Figure 2's saved LFP arrays are 200 ms crops around the biological onset.
# Its historical script synthesizes time from array index instead of using
# simData['t'], so it must receive the onset within that crop.
FIG2_CROP_STIM_ONSET_MS = 100.0
BASELINE_WINDOW_MS = (-50.0, 0.0)
RESPONSE_WINDOW_MS = (0.0, 25.0)
DISPLAY_WINDOW_MS = (-25.0, 50.0)
SAMPLING_RATE_HZ = 10000.0

FIG2_CONDITIONS = ("Peak", "Mid", "Low", "Off-best")
FIG3_TRIALS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13,
               14, 15, 16, 17, 18, 19, 20, 21, 23, 24, 25, 26)

DEEP_LAYER_IT_CT_POPULATIONS = ("IT6", "CT5A", "CT5B", "CT6")
POPULATION_GROUPS = {
    "L2/3 IT": ("IT2", "IT3"), "L4 SS": ("ITS4",), "L4 IT": ("ITP4",),
    "L5 IT": ("IT5A", "IT5B"), "L5 PT": ("PT5B",),
    "Deep-layer IT/CT": DEEP_LAYER_IT_CT_POPULATIONS,
    "PV": ("PV2", "PV3", "PV4", "PV5A", "PV5B", "PV6"),
    "SST": ("SOM2", "SOM3", "SOM4", "SOM5A", "SOM5B", "SOM6"),
    "VIP": ("VIP2", "VIP3", "VIP4", "VIP5A", "VIP5B", "VIP6"),
    "NGF": ("NGF1", "NGF2", "NGF3", "NGF4", "NGF5A", "NGF5B", "NGF6"),
}
