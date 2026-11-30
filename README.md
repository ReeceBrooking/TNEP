# GapFit

Sparse Gaussian-process (GAP) fits of the dipole and the polarisability on SOAP-turbo
descriptors. One linear solve per model; models export to TurboGAP text files.

Needs NumPy, SciPy, ASE and quippy.

## Run a fit

Production models on bulk water (SOAP site scalars + two-ended bond model):

```
python gap_dipole.py dipole     # or: pol
```

This reads `datasets/train_waterbulk.xyz` and `datasets/test_waterbulk.xyz` (`_chi` files
for `pol`), prints train and test errors, and writes

- `GAP/gap_<...>.json`: the config and metrics of the run,
- `GAP/gap_files/<target>.gap` plus its sparse-point and coefficient files.

Your own data:

```python
import gap_dipole as gd
from gap_config import GAPconfig
from gap_io import save_gap_model, load_gap_model
from ase.io import read

cfg = gd.production(GAPconfig(), "dipole")      # start from a preset, then override
cfg.data_path = "train.xyz"                     # extxyz; labels in info["dipole"] / info["pol"]
cfg.test_data_path = "test.xyz"                 # or None
cfg.target_key = None                           # set if the label has another name
cfg.gap_sigma = 1e-3                            # regularisation

model = gd.fit_gap_dipole(cfg)
y = gd.predict(model, read("frames.xyz", index=":"))        # [F, 3] dipole or [F, 6] Voigt
save_gap_model(model, "run/gap_files/model.gap")
model = load_gap_model("run/gap_files/model.gap")
```

## Main settings (`gap_config.py`)

| Field | Meaning |
|---|---|
| `target_mode` | 1 dipole, 2 polarisability |
| `rcut_hard`, `alpha_max`, `l_max` | SOAP descriptor; `rcut_hard` is also the readout cutoff |
| `dipole_channels` | radial channels of the bond basis |
| `dipole_species_pairs` | `"off"` sums neighbour species; anything else gives one column per neighbour species |
| `gap_site_models` | any of `"soap"`, `"2b"`, `"3b"`, `"bond"` |
| `gap_bond_rcut` | cutoff of the bond model |
| `gap_sparse_per_species` | sparse points: an int, or a dict per site model |
| `gap_sparse_method` | `"cur"` (as QUIP's `cur_points`) or `"fps"` |
| `gap_model_delta`, `gap_sigma` | weight per site model; regularisation |
| `gap_cross_channels` | polarisability cross group (0 = off) |

## Files

- `gap_dipole.py`: fit, prediction, production presets.
- `gap_models.py`: 2b, 3b and bond site models.
- `gap_config.py`: `GAPconfig`.
- `gap_io.py`: run records and TurboGAP model files.
- `data.py`: dataset loading, neighbour pairs, bond basis.
- `DescriptorBuilder.py`: SOAP-turbo through quippy.

## Tests

```
python -m pytest tests
```

They read `datasets/train_waterbulk.xyz`, which is not tracked.
