# Compact packaging profile

This additive profile leaves the complete repository and the original ModelDB packaging workflow unchanged. Build from a clean Git commit:

~~~sh
python tools/build_compact_package.py --source-commit FULL_COMMIT_SHA --stage /path/to/new/stage --output /path/to/A1_DiSc_JNE_ModelDB_compact.zip
~~~

The [profile](profile.json) includes the full model, original model source, overlays, all configurations and saved configurations, essential environment and execution tools, the Peak trial 1 reference and small LFP example. It excludes precomputed Figure 2–3 analysis datasets and their dependent workflows. Compact-specific documentation and validation helpers are substituted only inside the generated archive; the full-repository documentation and scientific files are untouched.

validate_compact.py retains the full validator's model/configuration checks and removes only the loop checking absent offline Figure 2–3 sources. It adds numerical-reference identity, shape, spike-count and stored-example equality checks. This is a separate validation scope, not a replacement for the full analysis suite.

Validate a clean archive extraction with inventory/static checks, dependency bootstrap, mechanism compilation, configuration resolution, a two-rank smoke run and output validation, and the included LFP example. Compare all model/execution inputs with the R7 baseline. Do not rerun the full 48-rank simulation solely for a packaging change. Preserve the original full archive and keep detailed validation reports outside the submission ZIP.
