# Source provenance

This study uses the macaque auditory thalamocortical model developed for [Dura-Bernal et al. (2023)](https://github.com/NathanKlineInstitute/Macaque_auditory_thalamocortical_model_data). The manuscript implementation, mechanisms, cell templates, connectivity, configurations and original notices are preserved under `legacy/`; the runnable model is under `model/`.

[MODEL_SOURCE_INVENTORY.json](verification/MODEL_SOURCE_INVENTORY.json) identifies the source files by SHA-256. [MODEL_PORTABILITY.diff](verification/MODEL_PORTABILITY.diff) records the model entrypoint adaptation. [MODEL_RELEASE_HASHES.json](verification/MODEL_RELEASE_HASHES.json) verifies the distributed model. Configuration hashes and seeds appear in [configs/manifest.json](configs/manifest.json).

The Figure 2 and Figure 3 compact inputs are under [data/figures](data/figures/), with source and array hash manifests. The extraction preserves the values used in the figure analysis. The original numerical functions and reference tables remain available to inspect. Source paths recorded in numerical manifests identify provenance; portable commands use the included files.

NetPyNE source identities, overlays and its license are under [environment](environment/) and [legacy/dependency_overlays](legacy/dependency_overlays/). [Citation](CITATION.md) records the current contribution statement and the earlier model publication. Figure 1 was created at NKI; the repository does not provide a complete editable Figure 1 source.
