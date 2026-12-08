# Scientific scope and invariants

Preserve the historical JNE macaque auditory thalamocortical model: populations, mechanisms, weights, connectivity, delays, seeds, timestep and recording definitions. No substitution from newer N1/alpha-routing models and no fitted shifts or parameters.

Frozen Peak1: 12,908 cells, 43 populations, 69,412 segments, duration 3,600 ms, dt 0.05 ms, recordings 0.1 ms, onset 3,000 ms. Response summaries use [3000,3025) ms. The mixed deep-layer IT/CT aggregate is IT6 + CT5A + CT5B + CT6.

Connectivity seeds: Peak 1, Mid 2, Low 3, Off-best 4, fixed within condition. Background/stimulus seeds vary across trials; location seed remains 1. Verify identities from `configs/manifest.json` and saved configurations. Conditions do not share a single connectivity realization.

The physical DiSc device contained 128 available contacts, of which 64 were wired and used for the nonhuman primate recordings. The remaining 64 were not wired or recorded. The simulated DiSc employed all 128 contacts (eight directional columns of sixteen) to examine the recording capabilities and spatial resolution of the full device geometry. Analyzed experimental channels and simulated contacts are separate categories; no physical wiring map is inferred from 8×8.

Exact reproduction is demonstrated for historical Peak1 in the checked runtime with qualified GCC/G++11.2, authenticated registration/link order and 48 ranks on the recorded topology. The combination is sufficient; individual factors have not each been proven necessary. No all-trial or cross-platform guarantee is made. Preserve negative controls as evidence.

NKI owns model and Figures2–3 workflows. UTH independently owns simulated devices and Figure4/S9. Experimental Figure5 belongs in a separate [NKI NHP repository](https://github.com/NathanKlineInstitute/A1-DiSc-NHP).
