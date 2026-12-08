"""Compatibility placeholder for an unused historical import.

The preserved Figure 2 ``sim_utils.py`` imports :mod:`mne`, but never refers to
the module. The DISC py376 runtime does not provide MNE. The clean wrapper adds
this directory only to the Figure 2 subprocess import path so the byte-preserved
source can run without installing an unused dependency.
"""

