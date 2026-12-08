# Macaque A1 model: compact ModelDB package

This package provides the macaque auditory thalamocortical network for *Biophysical modeling reveals how recording geometry shapes representations of cortical activity* (Journal of Neural Engineering, JNE-111666, provisionally accepted for publication). It contains 12,908 cells in 43 populations and records spikes, extracellular potentials and segment membrane currents. The model builds on [Dura-Bernal et al. (2023)](https://doi.org/10.1016/j.celrep.2023.113378).

## Contents and scope

The complete runnable model, cell/connectivity assets, 111 mechanisms, all 104 configurations, saved configurations, dependency overlays and Peak trial 1 numerical reference are included. The compact profile also includes a small native-time LFP example comparing stored reference and reproduced traces.

The full Figure 2–3 numerical analysis package, including the large precomputed Figure 2 inputs, is maintained separately in the [NKI GitHub repository](https://github.com/NathanKlineInstitute/A1-DiSc-JNE). This compact archive does not reproduce the complete manuscript Figures 2 or 3. It can run the model and generate the included reference LFP comparison described below. See [figure scope](FIGURES.md) and [source provenance](PROVENANCE.md).

## Requirements and compilation

Use Linux x86-64 with Python 3.7.6, NEURON 8.2.6, customized NetPyNE 1.0.7, Open MPI 4.0.2 and the pinned GCC/G++ 11.2 compiler. [Environment instructions](environment/README.md) give the full pinned dependency recipe. Dependencies and compiler archives are installed separately; no additional model repository or precomputed figure dataset is needed to execute the model.

Create and activate the environment:

~~~sh
conda env create --prefix /path/to/new/environment --file environment/environment.yml
conda activate /path/to/new/environment
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
python tools/verify_compact.py
python tools/validate_compact.py
python tools/bootstrap_runtime.py
~~~

Prepare the pinned compiler using a Conda base Python that provides conda and conda_package_handling, then compile with the activated model Python:

~~~sh
/path/to/conda-base/bin/python tools/prepare_compiler.py --workspace /path/to/new/compiler
python tools/compile_mechanisms.py --cc /path/to/new/compiler/prefix/bin/x86_64-conda-linux-gnu-gcc --cxx /path/to/new/compiler/prefix/bin/x86_64-conda-linux-gnu-g++
python tools/probe_configurations.py
~~~

Compilation preserves the verified mechanism registration and link order. Bootstrap verifies 102 NetPyNE source files and restores eight overlays into the local build tree without altering installed packages. The complete model and configuration sources retain the scientific implementation and parameters of the full package.

## Small execution test

~~~sh
mpiexec --bind-to none -n 2 python run.py --mode smoke --output /path/to/new/smoke
python tools/validate_output.py /path/to/new/smoke
~~~

This runs 5 ms with one cell per population: 43 cells, 155 segments and 50 recorded samples in the checked runtime. It tests installation, MPI execution and recording, not full auditory-response reproduction. Select available logical CPU IDs with the optional --cpus argument when sharing a host. Every output directory must be new.

## Full simulation

~~~sh
mpiexec --bind-to none -n 48 python run.py --mode manuscript --trial peak_trial_1 --output /path/to/new/peak1
python tools/validate_output.py /path/to/new/peak1
python tools/compare_reference.py /path/to/new/peak1 reference/peak_trial_1_reference.npz --output /path/to/new/comparison
~~~

Peak trial 1 uses 12,908 cells, 69,412 segments, 3,600 ms duration, 0.05 ms integration step, 0.1 ms recording step and stimulus onset at 3,000 ms. The validated allocation used 48 MPI ranks on 32 physical cores plus 16 SMT siblings. The recorded run and export took about 40 minutes and produced approximately 31 GB of native output; resource use varies by machine. Exact agreement was established for this trial in the qualified runtime, not arbitrary compilers or rank counts. [Reproducibility](REPRODUCIBILITY.md) distinguishes the included crop comparison from complete-field validation.

## Included LFP example

~~~sh
python data/figures/scripts/render_source_rebuild.py data/figures/peak1 /path/to/new/lfp-example
~~~

This renders the stored native-time Peak trial 1 LFP traces and checks exact agreement between the two included arrays. It does not run a new simulation or reproduce the complete Figure 2–3 analyses. [Running instructions](docs/RUNNING.md) summarize the supported validation commands.

## Related work, citation and license

- [Complete NKI model and Figures 2–3 package](https://github.com/NathanKlineInstitute/A1-DiSc-JNE)
- [Experimental Figure 5](https://github.com/NathanKlineInstitute/A1-DiSc-NHP)
- [UTH simulated devices, Figure 4 and S9](https://github.com/TBBL-UTHealth/NetPyNE-DiSc-A1)
- [Published 2023 model](https://github.com/NathanKlineInstitute/Macaque_auditory_thalamocortical_model_data)
- [Citation](CITATION.md) and the [MIT license](LICENSE) with its [scope and third-party notices](LICENSE_INFORMATION.md)

Experimental hardware had 128 available contacts, 64 wired/recorded and 64 unwired. UTH separately simulates 128 contacts. The 8×8 experimental representation does not define the physical wiring map. Neither experimental recordings nor UTH lead fields are included here.

## Contributors

Alan Diaz-Montiel implemented, ran the model and simulation/recording workflow, analyzed data, and generated visualizations. Gözde Ünal analyzed model outputs and generated visualizations. Salvador Dura-Bernal and Samuel Neymotin led the A1 model development, data analysis, and conceptualization.
