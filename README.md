# A1 Model for the DiSc/UPROBE Study

This repository provides the macaque auditory thalamocortical model, reference simulations, and Figures 2–3 analyses for *Biophysical modeling reveals how recording geometry shapes representations of cortical activity.* Journal of Neural Engineering, manuscript JNE-111666, provisionally accepted for publication.

The model builds on [Dura-Bernal et al. (2023)](https://doi.org/10.1016/j.celrep.2023.113378). It contains 12,908 cells in 43 populations and records extracellular potentials and segment membrane currents to study how recording geometry shapes cortical activity measurements.

## Requirements and installation

The validated runtime uses Linux x86-64, Python 3.7.6, NEURON 8.2.6, customized NetPyNE 1.0.7, Open MPI 4.0.2 and the pinned GCC/G++ 11.2 toolchain. Follow [environment preparation](environment/README.md) for the pinned dependencies and compiler recipe. Each command below uses the activated model environment and a new output directory.

## Quick start

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
python tools/validate_static.py
python tools/bootstrap_runtime.py
python tools/compile_mechanisms.py --cc /path/to/compiler/prefix/bin/x86_64-conda-linux-gnu-gcc --cxx /path/to/compiler/prefix/bin/x86_64-conda-linux-gnu-g++
mpiexec --bind-to none -n 2 python run.py --mode smoke --output /path/to/new/smoke
python tools/validate_output.py /path/to/new/smoke
```

The 5-ms smoke test runs one cell per population to check installation and recording. [Running instructions](docs/RUNNING.md) describe configuration checks, resource selection and the full 48-rank Peak trial 1 simulation. That reference run matched all 20 numerical fields, 91 compact arrays, 149,105 spikes and complete cell/segment geometry in the validated environment. The result applies to that trial and runtime; arbitrary compiler versions or MPI counts are not established to reproduce identically. See [reproducibility](REPRODUCIBILITY.md).

## Figures 2–3

```sh
python tools/validate_figures.py --output /path/to/new/figures
```

The included compact simulation data regenerate Figures 2–3 and an example of the Peak trial 1 LFP comparison without running new simulations. [Figure methods and validation](FIGURES.md) explain the datasets, arithmetic checks and floating-point criteria.

## Configuration and included data

- [model](model/) contains the runnable network, 111 mechanisms, cell models and connectivity assets. Original sources and dependency notices remain in [legacy](legacy/).
- [configs](configs/) contains 104 frozen configurations: 100 stimulated trials and four baselines. [reference](reference/) contains saved configurations and the Peak trial 1 comparison arrays.
- [data/figures](data/figures/) contains the compact numerical inputs and source code for Figures 2–3.
- [tools](tools/) provides dependency verification, compilation, simulation validation and export commands. [Provenance](PROVENANCE.md) describes the source identities.

## Related repositories and hardware

- [ModelDB model 2041703 (compact runnable package)](https://modeldb.science/2041703)
- [Experimental Figure 5 and processed trial features](https://github.com/NathanKlineInstitute/A1-DiSc-NHP)
- [UTH simulated devices, Figure 4 and S9](https://github.com/TBBL-UTHealth/NetPyNE-DiSc-A1); see the [current export interface](UTH_INTEGRATION.md)
- [Published 2023 Cell Reports model](https://github.com/NathanKlineInstitute/Macaque_auditory_thalamocortical_model_data) and its [ModelDB entry](https://modeldb.science/2014832)

The experimental DiSc had 128 available contacts, of which 64 were wired and recorded and 64 were unwired. The experimental 8×8 representation does not specify the full physical wiring map. UTH separately simulates 128 contacts. Experimental recordings and UTH lead fields are maintained in their respective repositories.

## Citation and license

See [citation](CITATION.md) and the [MIT license](LICENSE) with its [scope and third-party notices](LICENSE_INFORMATION.md).

## Contributors

Alan Diaz-Montiel implemented, ran the model and simulation/recording workflow, analyzed data, and generated visualizations. Gözde Ünal analyzed model outputs and generated visualizations. Salvador Dura-Bernal and Samuel Neymotin led the A1 model development, data analysis, and conceptualization.
