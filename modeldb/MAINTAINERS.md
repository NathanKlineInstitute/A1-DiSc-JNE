# Building the source archive

Build from a clean Git checkout using its full commit SHA:

```sh
python tools/build_package.py --source-commit FULL_SHA --stage /path/to/new/stage --output /path/to/A1_DiSc_JNE_ModelDB.zip
```

[package_allowlist.json](package_allowlist.json) selects the distributed files. The builder creates deterministic ZIP contents and a checksum inventory. Keep validation reports with the archive SHA-256 outside the scientific source package. Verify extraction, static checks, offline tests, figure calculations, local links and source identities before distribution. Installation and execution requirements are documented in [README.md](../README.md).

This maintainer guide, the packaging allowlist and the Git-dependent archive builder are excluded from the downloadable package; they are not needed to run it.
