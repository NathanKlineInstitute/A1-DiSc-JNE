# Execution and validation

Use the installation, small-test and full-run commands in [README.md](../README.md). All commands are supported from the extracted package root with the activated model environment and fresh output directories. An absolute path to run.py also works from another working directory. The optional --cpus argument takes logical Linux CPU IDs, including explicitly selected SMT siblings; choose available CPUs when sharing a host.

1. tools/verify_compact.py checks the extracted file inventory and hashes.
2. tools/validate_compact.py checks model sources, 111 mechanisms, all 104 configurations, seeds, saved settings, dependency overlays and included numerical reference arrays.
3. tools/bootstrap_runtime.py verifies dependencies and creates the local customized runtime.
4. tools/compile_mechanisms.py compiles the authenticated mechanism order with the pinned compiler.
5. tools/probe_configurations.py resolves all 104 configurations without advancing simulation time.
6. run.py --mode smoke and tools/validate_output.py check reduced MPI execution and output geometry.
7. tools/compare_reference.py compares a completed full Peak trial 1 simulation against the included reference.
8. The [LFP example](../FIGURES.md) validates and plots the included stored reference traces.

After execution, tools/verify_compact.py --allow-generated permits the generated build tree and compact validation receipt while still checking every distributed file. Store simulation and plot outputs outside the extracted source tree.

The complete model and 104 configurations are included; no Figure 2 precomputed dataset, external server path or separate Git checkout is needed for execution. Scientific Python/NEURON/MPI packages and the pinned compiler are installation prerequisites, not bundled installed environments. Full Figure 2–3 numerical analysis is maintained in the [complete repository](https://github.com/NathanKlineInstitute/A1-DiSc-JNE).
