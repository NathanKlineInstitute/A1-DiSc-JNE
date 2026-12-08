# Included visualization and figure scope

The compact archive contains one small native-time Peak trial 1 LFP comparison example. Run:

~~~sh
python data/figures/scripts/render_source_rebuild.py data/figures/peak1 /path/to/new/lfp-example
~~~

The unchanged renderer verifies the example input hash and exact equality of the stored reference/reproduced arrays, and plots LFP traces and evoked RMS error at all 20 model depths. The arrays come from a validated full 3,600-ms simulation and retain their native time coordinates; they are not the output of the reduced smoke simulation.

This example is not a reproduction of complete manuscript Figures 2 or 3. Their precomputed numerical inputs and analysis scripts are omitted from the compact profile. The complete [Figure 2–3 package and instructions](https://github.com/NathanKlineInstitute/A1-DiSc-JNE/blob/main/FIGURES.md) remain in the NKI repository. Figure 5 belongs to the [experimental repository](https://github.com/NathanKlineInstitute/A1-DiSc-NHP); Figure 4 and S9 belong to the [UTH device workflow](https://github.com/TBBL-UTHealth/NetPyNE-DiSc-A1).
