# Package verification

Run `python tools/verify_package.py` immediately after extraction to verify every file against `CHECKSUMS.json`. `PACKAGE_METADATA.json` identifies the source commit. Installation and simulation commands are in [README.md](README.md) and [docs/RUNNING.md](docs/RUNNING.md).

`python tools/validate_static.py` performs 857 checks of model sources, mechanism order, configurations, seeds and analysis inputs. The [running guide](docs/RUNNING.md) also provides commands for dependency verification, compilation of 111 mechanisms, loading all 104 configurations, the two-rank smoke simulation and output validation. Offline analysis tests run with `python -m unittest discover -s analysis/disc_jne/tests -v`; one test is skipped when its external full outputs are unavailable. [FIGURES.md](FIGURES.md) describes the numerical comparisons for Figures 2–3.

Checksums establish file identity; runtime and numerical checks establish their respective results. A smoke test does not establish full-network agreement. The reference simulation and limits of its reproduction are documented in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).
