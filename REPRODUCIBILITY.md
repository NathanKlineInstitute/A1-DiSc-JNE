# Reproducibility

The reference Peak trial 1 simulation used 48 MPI ranks, 12,908 cells, 43 populations and 69,412 segments, with duration 3,600 ms, integration step 0.05 ms, recording step 0.1 ms and stimulus onset 3,000 ms. The checked allocation used 32 physical cores and 16 additional SMT siblings. The validated source build matched all 20 numerical fields, 91 compact arrays, 149,105 serialized spikes and complete geometry; full-recording and evoked LFP errors were zero. This is evidence for one trial in the recorded runtime, not every trial or platform.

## Execution identity

The scientific sources, frozen configurations, seeds, reference arrays, dependency overlays, launcher and compilation procedure are identified by checksums. The reference agreement above applies to those inputs and the recorded runtime. Static checks establish source identity; compilation, smoke execution, full-trial comparison and figure regeneration establish separate aspects of reproducibility.

The qualified runtime is Python 3.7.6, NEURON 8.2.6, customized NetPyNE 1.0.7, NumPy 1.21.6, SciPy 1.7.3, Matplotlib 3.5.3, pandas 1.3.5, mpi4py 3.1.4, LFPyKit 0.5.1 and Open MPI 4.0.2. Compilation uses the pinned GCC/G++ 11.2 recipe and exact order in [MECHANISM_REGISTRATION_ORDER.json](verification/MECHANISM_REGISTRATION_ORDER.json). The helper verifies all 111 sources and rejects compiler-flag overrides. Bootstrap authenticates 102 NetPyNE source files and applies eight local overlays. See [installation](environment/README.md).

## Numerical checks

[MODEL_RELEASE_HASHES.json](verification/MODEL_RELEASE_HASHES.json), [MODEL_SOURCE_INVENTORY.json](verification/MODEL_SOURCE_INVENTORY.json) and the saved configurations define the immutable model inputs. The static suite performs 857 checks. Offline analysis tests run with `python -m unittest discover -s analysis/disc_jne/tests -v`; one test requires external full outputs and is skipped when they are absent.

The portable Peak comparison checks the authenticated LFP crop `29001:31001` and spikes in `(2900,3100]` ms. The spike near 2900.0000000062673 ms is retained. No fitted shift is applied. This crop comparison is narrower than the complete-field validation described above. The UTH export uses its own native crop `29000:31000`, documented in [UTH_INTEGRATION.md](UTH_INTEGRATION.md).

Figure 2 LFP/CSD values match exactly; MUA-like values use the existing absolute/relative 1e-12 criterion, with strict equality separately reported. Figure 3 verifies source hashes, 25-trial/10-group arithmetic and its 1e-7 CSV-rounding bound. Figure regeneration and numerical comparison are distinct from pixel identity. See [FIGURES.md](FIGURES.md).

A fresh isolated Conda installation of the pinned recipe also passed dependency bootstrap, all 111 mechanism builds, configuration/geometry checks, the two-rank smoke simulation and Figures 2–3. Exact full-trial reproduction remains established in the original qualified runtime; it was not rerun in the fresh environment. These tests do not establish general cross-platform portability. New platforms, different MPI allocations, other newly simulated conditions and UTH projections require their own validation.
