# Compact-package reproducibility

The scientific implementation and parameters are unchanged from the complete model. Source identity, successful compilation, smoke execution and numerical agreement are distinct checks. Compact static validation retains the full model/configuration checks, omitting only checks for excluded Figure 2–3 analysis sources, and adds checks of the included numerical references.

The reference Peak trial 1 simulation used 48 MPI ranks, 12,908 cells, 43 populations and 69,412 segments. In the qualified runtime, all 20 numerical fields, 91 compact arrays, 149,105 spikes and complete geometry matched the reference. The compact package inherits that evidence through unchanged scientific/execution inputs; no new full simulation is implied by packaging or smoke-test success.

The pinned GCC/G++ 11.2 compiler and [mechanism registration order](verification/MECHANISM_REGISTRATION_ORDER.json) are required for the established reproduction result. The checked runtime is described in [environment/README.md](environment/README.md). Other rank counts, compiler builds or platforms are not guaranteed to reproduce identically.

The included full-run comparator authenticates the reference SHA-256, LFP slice 29001:31001 and spikes in (2900,3100] ms. It reports exact equality separately from LFP tolerance rtol=1e-9, atol=1e-12; spikes are checked for exact equality. The boundary spike near 2900.0000000062673 ms is retained. This is a 200-ms crop check, not a complete-field or all-trial validation. No fitted temporal shift is applied.

The included LFP example compares stored arrays exactly. Its successful rendering does not validate a newly executed full simulation. Complete Figure 2–3 analysis and its offline test suite require the separate [NKI GitHub package](https://github.com/NathanKlineInstitute/A1-DiSc-JNE). See [README.md](README.md) for execution commands.
