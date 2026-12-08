# Environment and compiler installation

The validated Linux x86-64 runtime is Python 3.7.6, NEURON 8.2.6, customized NetPyNE 1.0.7, NumPy 1.21.6, SciPy 1.7.3, Matplotlib 3.5.3, pandas 1.3.5, mpi4py 3.1.4, LFPyKit 0.5.1 and Open MPI 4.0.2. The mechanism compiler is the pinned GCC/G++ 11.2 prefix below. The Python interpreter itself reports GCC 7.3.0 as its build compiler; that is separate from mechanism compilation.

## Python dependencies

Create a dedicated environment with Conda:

```sh
conda env create --prefix /path/to/new/a1-disc-jne --file environment/environment.yml
conda activate /path/to/new/a1-disc-jne
python tools/bootstrap_runtime.py
```

The pinned recipe was also installed into a fresh isolated Conda prefix on Linux. That environment passed dependency bootstrap, compilation of all 111 mechanisms, all configuration/geometry checks, a two-rank smoke simulation and Figures 2–3. This validates that installation on the tested host; it does not establish portability to every machine or exact full-trial agreement in the fresh environment. Do not silently upgrade dependencies if a historical version cannot be installed. Bootstrap checks 102 NetPyNE source hashes and applies eight authenticated overlays in the local build tree, leaving installed packages unchanged.

## Mechanism compiler

From the repository or extracted package root, use a Conda base Python that provides `conda` and `conda_package_handling`:

```sh
/path/to/conda-base/bin/python tools/prepare_compiler.py --workspace /path/to/new/compiler
python tools/compile_mechanisms.py --cc /path/to/new/compiler/prefix/bin/x86_64-conda-linux-gnu-gcc --cxx /path/to/new/compiler/prefix/bin/x86_64-conda-linux-gnu-g++
```

The first command downloads 17 pinned upstream archives, checks their SHA-256, preserves package order and relocates them into a new prefix. `--download-cache` may name an existing read-only cache of the same archives. No activation, shared-package modification or package hooks are required. Exact URLs and hashes are in [compiler-gcc11-pinned-solve.json](compiler-gcc11-pinned-solve.json). The compilation helper authenticates all 111 sources and the mechanism registration/link order. An arbitrary compiler with the same version number is not established to reproduce the reference outputs.

Use `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1` and `NUMEXPR_NUM_THREADS=1`. For headless rendering, set `MPLBACKEND=Agg`; use a writable `MPLCONFIGDIR` if needed. See [running instructions](../docs/RUNNING.md) for smoke and full simulations. Generated environments and compiled libraries are not included in the source package.
