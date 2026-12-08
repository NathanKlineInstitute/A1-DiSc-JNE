# Figures 2–3 and the reference LFP example

Run these commands from the extracted `A1_DiSc_JNE` directory with the qualified Python environment. Each output directory must be new. None requires the large raw simulation pool, another repository checkout or UTH lead fields.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
python tools/validate_figures.py --output /path/to/new/figure-validation
```

This checks source/input hashes and regenerates Figure 2, Figure 2A, Figure 3 and the reference Peak trial 1 LFP example. Figure 2 reports strict equality separately from numerical agreement with absolute and relative tolerances of 1e-12. The measured MUA-like residual was at most 8.33e-17; LFP/CSD metrics were exact. Figure 3 checks arithmetic across 25 trials and 10 population groups within a 1e-7 CSV-rounding bound. These commands analyze the included simulation data.

Individual commands are also available:

```sh
python data/figures/scripts/render_curated_fig2.py --bundle data/figures/figure2 --output /path/to/new/fig2
python data/figures/figure2/source/fig2_panel_a_final.py --output-root /path/to/new/fig2a
python data/figures/scripts/render_curated_fig3.py --bundle data/figures/figure3 --output /path/to/new/fig3
python data/figures/scripts/render_source_rebuild.py data/figures/peak1 /path/to/new/peak1-demo
```

The first command intentionally exits nonzero if strict MUA equality fails after all plots are saved. Inspect both the strict-equality result and the numerical-tolerance assessment. The aggregate validation command handles those two criteria explicitly.

The demonstration arrays are native-time extracts from the validated 3,600-ms, 12,908-cell Peak trial 1 simulation, with no temporal alignment. The reference and reproduced traces overlap exactly; evoked LFP error is zero at all 20 model depths. It is not a smoke simulation.

The analysis sources under `analysis/disc_jne/` support the original offline regression suite. Use the portable commands above to reproduce the included figures.

## Numerical and rendering validation

Numerical agreement is evaluated from the input arrays and reported metrics, separately from image pixels. Figure 2 strict equality and its floating-point tolerance are reported separately; Figure 3 uses its documented CSV-rounding bounds. These checks do not establish pixel identity. The qualified rendering environment uses Matplotlib 3.5.3. A different image produced by another, unqualified Matplotlib version must be reported as a rendering mismatch (or not assessed if no pixel comparison was performed), alongside the actual numerical results. Do not infer numerical failure from image differences or pixel-exact success from passing numerical tests.
