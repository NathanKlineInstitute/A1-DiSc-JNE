# Interface to the separately maintained UTH device pipeline

Repository: https://github.com/TBBL-UTHealth/NetPyNE-DiSc-A1
Inspected commit: `dbfc0366be5cad57858ac69eb566c4ad66e46553`.
This document specifies the numerical interface; it does not establish reproduction of Figure 4.

Each trial folder is named `peak_trial_N`, `mid_trial_N`, `low_trial_N` or `off_best_trial_N`. `cellsData.pkl` maps integer cell GIDs to `pop`, `cellType`, position tags and `segCoords`. `segCoords['p0']` and `['p1']` each have shape `(3, segments)` in micrometres, in NetPyNE segment order. `simData.pkl['iMembrane'][gid]` is a `(time, segments)` array of net segment membrane current in nA, obtained from NetPyNE's `getImemb()` and NEURON fast membrane-current recording. These are segment currents, not current density or spike counts. Matching GIDs and segment counts are mandatory; the schema validator does not truncate a mismatch.

The native recording interval is 0.1 ms (10 kHz). Native LFP/current samples begin at 0.1 ms; the full fidelity run lasts 3600 ms with stimulus onset at 3000 ms. Historical analysis inputs are reduced to 2000 samples spanning 2900.1-3100.0 ms. An explicit export must slice both LFP and iMembrane consistently to that interval. The full source-run output and the 200-ms analysis crop must not be confused. The UTH notebook treats stimulus onset as crop-relative 100 ms. `tools/export_uth.py` and `tools/validate_uth.py` perform and check this explicit transformation. The tested export has 12,908 cells, 69,412 segments and 2000 samples, with all GIDs, finite arrays and paired coordinates verified. The validated source-built Peak1 replay matches all historical saved fields and geometry exactly.

The notebook groups by population (43 native populations), forms segment midpoints, converts NetPyNE x/y/z to lead-field x/z/y with depth reversal, and evaluates currents against externally supplied finite-element lead fields. Its documented conversion is current [nA] times scalar lead field [ohm], times 1e-3, yielding microvolts. Lead fields, placement arrays and the complete multi-column pipeline are external; they are not included or reproduced here. Figure S9 belongs with the UTH device-analysis workflow.

## Geometry and trial interpretation

The physical DiSc device contained 128 available contacts, of which 64 were wired and used for the nonhuman primate recordings. The remaining 64 were not wired or recorded. The simulated DiSc employed all 128 contacts (eight directional columns of sixteen) to examine the recording capabilities and spatial resolution of the full device geometry. Simulated UPROBE has 23 contacts. Experimental 8×8 arrays do not identify the physical wiring map; see docs/HARDWARE_CLARIFICATION.md.

The saved NKI configurations have fixed connectivity within each condition and varying background-input seeds; connectivity differs between Peak/Mid/Low/Off-best. Location seed remains 1. Verify cell and segment geometry in the actual trial files before reusing cached geometry in a UTH projection.

## Export commands

```bash
python tools/export_uth.py ./outputs/peak-01 ./uth_trials/peak_trial_1
python tools/validate_uth.py ./uth_trials/peak_trial_1
```

The export contains only LFP, membrane currents, their nominal native timestamps and spikes in (2900,3100] ms, plus unchanged geometry. Voltage and dipole fields are omitted because they use different recording clocks. The full source output is retained. Exported current data are about 1.1 GB and are not included in the source ZIP; the launcher and export tools recreate the interface from the model outputs. The validated 48-rank reference simulation matches complete cell/segment geometry exactly. This does not establish identical geometry across every trial in UTH's external dataset.
