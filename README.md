# GapFit

Sparse Gaussian-process (GAP) fits of the dipole and polarisability on SOAP-turbo descriptors,
split out of the TNEP repository.

- `gap_dipole.py`: the fit and the NumPy prediction. `python gap_dipole.py dipole` or `pol` fits a
  production model on bulk water and writes it to `GAP/gap_files/`.
- `gap_models.py`: site-model descriptors and geometry (2b, 3b, the two-ended bond model).
- `gap_config.py`: `GAPconfig`, every knob the fit reads.
- `gap_io.py`: run-record serialisation and the TurboGAP model files (`save_gap_model`, `load_gap_model`).
- `gap_gpu.py`: batched GPU prediction for SOAP-only polarisability models.
- `DescriptorBuilderGPU_tf.py`, `DescriptorBuilder.py`, `descriptor_layout.py`: the SOAP-turbo builders.
- `data.py`, `TNEPconfig.py`, `nep_descriptor.py`: carried over whole from TNEP because the modules
  above import from them (dataset loading, neighbour lists, the bond basis, cutoff helpers).

Tests: `python -m pytest tests`. They read `datasets/train_waterbulk.xyz`, which is not tracked.
