# Running the A1 model

Run all commands from the extracted package root. Use fresh output directories.

## Prepare, compile and test

Use the [qualified environment](../environment/README.md). The supported workflow is command-line Python/NEURON/NetPyNE with MPI. It does not require a separate GitHub checkout or UTH files at runtime once the package is downloaded.

From the extracted model directory, using the qualified Python interpreter:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
python tools/validate_static.py
python tools/bootstrap_runtime.py
python tools/compile_mechanisms.py --cc /path/to/qualified/bin/x86_64-conda-linux-gnu-gcc --cxx /path/to/qualified/bin/x86_64-conda-linux-gnu-g++
python tools/probe_configurations.py
mpiexec --bind-to none -n 2 python run.py --mode smoke --output /path/to/new/smoke
python tools/validate_output.py /path/to/new/smoke
```

Compiler paths must identify the recorded GCC/G++11.2 toolchain, not an arbitrary compiler with the same major version. The helper authenticates all 111 mechanisms and their explicit registration/link order, rejects build-flag overrides and requires a fresh build directory. Dependency bootstrap checks 102 source hashes and applies eight historical overlays locally. Every simulation output directory must be new.

Smoke is a 5-ms, one-cell-per-population engineering test; it cannot establish auditory-response reproduction. The launcher also supports absolute paths from unrelated working directories. Its historical `--cpus` help says “physical CPU”; the implementation accepts logical Linux CPU IDs, including explicitly selected SMT siblings. Select currently free logical CPU IDs when sharing a host.

## Full reference Peak trial 1 and comparison

```sh
mpiexec --bind-to none -n 48 python run.py --mode manuscript --trial peak_trial_1 --output /path/to/new/peak1
python tools/validate_output.py /path/to/new/peak1
python tools/compare_reference.py /path/to/new/peak1 reference/peak_trial_1_reference.npz --output /path/to/new/peak1-comparison
```

This uses 12,908 cells, 43 populations, 69,412 segments, 3,600 ms duration, 0.05 ms integration step, 0.1 ms recordings and stimulus onset at 3,000 ms. The successful allocation was 48 MPI ranks across 32 physical cores plus 16 SMT siblings. Use `--cpus` with suitable free logical CPU IDs when sharing a host; do not silently reduce rank count and claim exact replay. The checked full run plus validation/export took about 40.2 minutes and produced approximately 31 GB of native output; the UTH export was about 1.1 GB. These are observed values, not performance guarantees.

The regular comparator authenticates historical LFP indices `29001:31001` and the nominal spike window `(2900,3100]` ms, retaining the boundary spike near 2900.0000000062673 ms. Its crop check is separate from the full-field regression in [REPRODUCIBILITY.md](../REPRODUCIBILITY.md). No fitted time shift is used.

## Included figures and UTH export

```sh
python tools/validate_figures.py --output /path/to/new/figure-validation
python -m unittest discover -s analysis/disc_jne/tests -v
python tools/export_uth.py /path/to/peak1 /path/to/new/uth_trials/peak_trial_1
python tools/validate_uth.py /path/to/new/uth_trials/peak_trial_1
```

[FIGURES.md](../FIGURES.md) describes the compact historical inputs and Figure2 MUA-like rounding distinction. One original offline test needs external reproduced outputs and is skipped when they are absent; the included figure workflow runs independently. [UTH_INTEGRATION.md](../UTH_INTEGRATION.md) defines currents, coordinates and the separate native 200-ms export crop. UTH lead-field projection is not included.
