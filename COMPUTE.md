# Compute and environment

Use one numerical thread per rank and a fresh output directory. Check available memory, storage and CPU affinity before launching.

Historical exact Peak1 used 48 MPI ranks on 32 physical cores plus 16 SMT siblings; 48 separate physical cores are not required. Do not change rank count silently. `run.py --cpus` takes logical Linux CPU IDs despite its preserved historical help wording. Do not reuse an old allocation without checking current jobs.

The reference full run plus validation/export took 2,412.760 seconds (40.2 minutes); preparation took 96.843 seconds. Its native output is approximately 31 GB and the UTH current export approximately 1.1 GB. These are recorded observations, not performance guarantees or fresh-machine requirements.

Use the existing qualified Python3.7.6/NEURON8.2.6/custom NetPyNE1.0.7/MPI environment and isolated GCC/G++11.2 prefix. Do not mutate shared installed packages. Keep compiler flags and historical registration/link order unchanged.
