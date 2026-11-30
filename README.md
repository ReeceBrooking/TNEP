# GapFit

Sparse Gaussian-process (GAP) fits of the dipole and polarisability on SOAP-turbo descriptors,
split out of the TNEP repository.

- `gap_dipole.py`: the fit and the prediction. `python gap_dipole.py dipole` or `pol` fits a
  production model on bulk water and writes it to `GAP/gap_files/`.
- `gap_models.py`: site-model descriptors and geometry (2b, 3b, the two-ended bond model).
- `gap_config.py`: `GAPconfig`, every knob the fit reads, and the readout rules derived from it.
- `gap_io.py`: run-record serialisation and the TurboGAP model files (`save_gap_model`, `load_gap_model`).
- `data.py`: dataset loading, neighbour pairs and the one-hop bond basis.
- `DescriptorBuilder.py`: SOAP-turbo descriptors (and gradients) through quippy.

NumPy, SciPy, ASE and quippy only.

Tests: `python -m pytest tests`. They read `datasets/train_waterbulk.xyz`, which is not tracked.
