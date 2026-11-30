from __future__ import annotations

import json
import numpy as np
import os
import h5py
from TNEPconfig import TNEPconfig
from TNEP import TNEP
from nep_descriptor import EXPERT_WEIGHTS


_W_PRE_REMOVED = (
    "Checkpoint at {path!r} has a W_pre_angular tensor: it was trained with "
    "the descriptor-preprocess contraction, which has been removed from this "
    "build. Its W0 lives at the contracted width and cannot be mapped onto "
    "this model. The model must be retrained.")

# Backward-compat: a saved config lacking a field gets the value it implicitly
# had before the field existed, not the (possibly drifted) class default.
# Fields whose default already matches stay listed so a future flip can't
# regress old loads. (`_cr_*` CR-FM-NES keys are snes datasets, not config.)
_LEGACY_FIELD_DEFAULTS: dict[str, object] = {
    # Only the N=2 dipole path existed (Xu et al. JCTC 2024); class default now 0.
    "dipole_rij_power": 2,
    # Pre-existence: only the TNEP-form readout existed.
    "dipole_readout": "tnep",
    # Architecture-affecting: a pre-mixing model has no U_pair, so the True
    # default would build a mixing layer with random weights.
    "descriptor_mixing": False,
    "descriptor_mixing_per_type": False,
    "descriptor_mixing_regularizer": "off",
    # Pre-existence: no radial enhancement (class default now 1).
    "radial_enhancement": 0,
    # Pre-existence: only the Chebyshev radial existed; ζ unused there.
    "dipole_radial": "chebyshev",
    "dipole_zeta": -2.0,
    # Pre-existence: no gaussian radial; scale unused elsewhere.
    "dipole_gauss_sigma_scale": 1.0,
    # Cutoff was hard-wired per radial family; None resolves to that.
    "dipole_cutoff": None,
    # Pre-existence: no species-pair table (legacy bool False ≡ "off").
    "dipole_species_pairs": "off",
    # Pre-existence: fixed radial basis.
    "radial_basis_size": None,
    "radial_basis_species_sum": False,
    "radial_basis_per_l": False,
    "radial_basis_norm": "l2",
    "q_shift": None,
    "descriptor_scale": "off",
    "q_scale": None,
    # Pre-existence: the summed head had no per-expert amplitudes (δ ≡ 1).
    "sum_delta": [1.0, 1.0, 1.0],
    "sum_delta_learn": False,
}


def _apply_legacy_field_defaults(cfg: TNEPconfig,
                                 saved_keys) -> None:
    """Set every `_LEGACY_FIELD_DEFAULTS` field absent from `saved_keys`
    to its pre-existence value on `cfg`; genuine saved values are untouched.
    """
    saved = set(saved_keys)
    for field, legacy in _LEGACY_FIELD_DEFAULTS.items():
        if field not in saved:
            setattr(cfg, field, legacy)
    # Legacy bool dipole_species_pairs: False→"off", True→"symmetric".
    sp = getattr(cfg, "dipole_species_pairs", "off")
    cfg.dipole_species_pairs = {False: "off", True: "symmetric"}.get(sp, sp)


def setup_run_directory(cfg: TNEPconfig) -> str:
    """Create n{neurons}_q{dim_q}_pop{pop}_{timestamp}/ (with plots/ and a
    human-readable config.txt) under dirname(cfg.save_path) (default models/),
    and set cfg.save_path/save_plots in place. Requires cfg.dim_q. Returns the path.
    """
    from datetime import datetime

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    pop = cfg.pop_size if cfg.pop_size is not None else "auto"
    dir_name = f"n{cfg.num_neurons}_q{cfg.dim_q}_pop{pop}_{timestamp}"
    base_dir = os.path.dirname(cfg.save_path) if cfg.save_path else ""
    run_dir = os.path.join(base_dir or "models", dir_name)
    plots_dir = os.path.join(run_dir, "plots")

    os.makedirs(plots_dir, exist_ok=True)

    # Write config as human-readable text
    config_path = os.path.join(run_dir, "config.txt")
    with open(config_path, "w") as f:
        f.write(f"# TNEPconfig — {timestamp}\n")
        f.write(f"# Run directory: {run_dir}\n\n")
        for k in sorted(vars(TNEPconfig)):
            if k.startswith('_'):
                continue
            default = getattr(TNEPconfig, k, None)
            if callable(default):
                continue
            actual = getattr(cfg, k, default)
            if isinstance(actual, np.ndarray):
                f.write(f"{k} = ndarray shape={actual.shape} dtype={actual.dtype}\n")
            else:
                f.write(f"{k} = {actual!r}\n")

    # Update cfg so save_model and plotting use this directory
    cfg.save_path = os.path.join(run_dir, "auto")
    cfg.save_plots = plots_dir

    print(f"Run directory: {run_dir}")
    return run_dir


def _z_to_symbol(z: int) -> str:
    from ase.data import chemical_symbols
    return chemical_symbols[z]


def _generate_model_filename(cfg: TNEPconfig) -> str:
    """Generate a model filename: {dataset}_{elements}_{mode}.h5"""
    mode_names = {0: "pes", 1: "dipole", 2: "polar"}
    mode = mode_names.get(cfg.target_mode, f"mode{cfg.target_mode}")
    dataset_name = os.path.splitext(os.path.basename(cfg.data_path))[0]
    elements = "_".join(_z_to_symbol(z) for z in cfg.types)
    return f"{dataset_name}_{elements}_{mode}.h5"


def _serialize_config(cfg: TNEPconfig) -> dict:
    """TNEPconfig → JSON-serialisable dict. Walks __annotations__ (not just
    vars(cfg)) so fields left at the class default are captured — else a restore
    would pick up the current class default and mismatch the saved μ.
    """
    # Annotated fields + runtime extras on the instance (type_map, indices, dim_q, ...).
    field_names = set(getattr(type(cfg), "__annotations__", {}).keys())
    field_names.update(k for k in vars(cfg).keys() if not k.startswith("_"))

    config_dict = {}
    for k in sorted(field_names):
        if k.startswith('_'):
            continue
        if not hasattr(cfg, k):
            continue
        v = getattr(cfg, k)
        if isinstance(v, np.ndarray):
            v = v.tolist()
        elif isinstance(v, (np.integer, np.bool_)):
            v = int(v)
        elif isinstance(v, np.floating):
            v = float(v)
        elif isinstance(v, dict):
            v = {(int(dk) if isinstance(dk, np.integer) else dk):
                 (int(dv) if isinstance(dv, np.integer) else
                  float(dv) if isinstance(dv, np.floating) else dv)
                 for dk, dv in v.items()}
        elif isinstance(v, list):
            v = [int(x) if isinstance(x, np.integer) else
                 float(x) if isinstance(x, np.floating) else x
                 for x in v]
        config_dict[k] = v
    return config_dict


def save_model(model: TNEP, cfg: TNEPconfig, path: str | None = None,
               label: str | None = None) -> None:
    """Save TNEP weights + config to HDF5.

    Layout: top-level attrs (target_mode, num_types, num_neurons, dim_q,
    elements); /weights (W0, b0, W1, b1 [+ c_pair, U_pair, M_radial, c_r, c_a,
    experts, sum_delta]); /descriptor/z_to_type_index; /config (TNEPconfig JSON).
    path None or ending "auto" → {dataset}_{elements}_{mode}.h5; label is a
    suffix before .h5.

    Cayley note: under descriptor_mixing_regularizer=="cayley" U_pair holds the
    dense V, not the skew A SNES searched — fine for inference, but Cayley
    fine-tuning must resume from the checkpoint (A is unrecoverable from V).
    """
    if path is None or path.endswith("auto"):
        directory = os.path.dirname(path) if path and os.path.dirname(path) else "."
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, _generate_model_filename(cfg))

    if label:
        base, ext = os.path.splitext(path)
        path = f"{base}_{label}{ext}"

    config_dict = _serialize_config(cfg)
    z_to_type_index = np.array(
        [[z, idx] for idx, z in enumerate(cfg.types)], dtype=np.int32)

    with h5py.File(path, "w") as f:
        # h5ls-visible metadata
        f.attrs["target_mode"] = cfg.target_mode
        f.attrs["num_types"] = cfg.num_types
        f.attrs["num_neurons"] = cfg.num_neurons
        f.attrs["dim_q"] = cfg.dim_q
        f.attrs["elements"] = np.asarray(cfg.types, dtype=np.int32)

        # Weights
        wg = f.create_group("weights")
        wg.create_dataset("W0", data=model.W0.numpy())
        wg.create_dataset("b0", data=model.b0.numpy())
        wg.create_dataset("W1", data=model.W1.numpy())
        wg.create_dataset("b1", data=model.b1.numpy())
        # Species-pair table only when learnable (frozen c ≡ 1 is rebuilt at load).
        if model._neighbor_readout and model._c_learnable:
            wg.create_dataset("c_pair", data=model.c_pair.numpy())
        # Mixing layer: "U_pair" holds the residual V = U − I; absent → V = 0 (no-op).
        if getattr(model, "descriptor_mixing", False) and model.U_pair is not None:
            wg.create_dataset("U_pair", data=model.U_pair.numpy())
        # Learned radial basis coefficients (cfg.radial_basis_size).
        if getattr(model, "M_radial", None) is not None:
            wg.create_dataset("M_radial", data=model.M_radial.numpy())
        # NEP contraction coefficients and "sum"-mode expert ANNs.
        if getattr(model, "c_r", None) is not None:
            wg.create_dataset("c_r", data=model.c_r.numpy())
            wg.create_dataset("c_a", data=model.c_a.numpy())
        if model._experts_on:
            for k in model.expert_keys:
                wg.create_dataset(k, data=getattr(model, k).numpy())
            # Per-expert amplitudes δ (cfg.sum_delta / sum_delta_learn).
            wg.create_dataset("sum_delta", data=model.sum_delta.numpy())

        # Descriptor metadata
        dg = f.create_group("descriptor")
        dg.create_dataset("z_to_type_index", data=z_to_type_index)

        # Full config as JSON string
        f.create_dataset("config", data=json.dumps(config_dict))

    print(f"Model saved to {path}")


def save_history(history: dict, cfg: TNEPconfig) -> None:
    """Write training history to history.csv in the run directory.

    Always-on cols: generation, train_loss, val_loss, L1, L2, best_rmse,
    worst_rmse, sigma_{min,max,mean,median}. Optional (if present):
    best_rrmse, avg_rrmse, L_orth. Short columns are NaN-padded so every
    row has a value (a resume from an older checkpoint may lack new keys).
    """
    run_dir = os.path.dirname(cfg.save_path) if cfg.save_path else "."
    path = os.path.join(run_dir, "history.csv")

    base_cols = [
        "generation", "train_loss", "val_loss",
        "L1", "L2", "best_rmse", "worst_rmse",
        "sigma_min", "sigma_max", "sigma_mean", "sigma_median",
    ]
    optional_cols = ["best_rrmse", "avg_rrmse", "L_orth"]
    cols = base_cols + [c for c in optional_cols if c in history]
    int_cols = {"generation"}

    n_rows = len(history["generation"])
    # NaN-pad short columns (resumed histories may lack new keys early on).
    padded = {}
    for c in cols:
        col = history.get(c, [])
        if len(col) < n_rows:
            col = [float("nan")] * (n_rows - len(col)) + list(col)
        padded[c] = col

    def _fmt(c: str, val) -> str:
        if c in int_cols:
            return str(int(val))
        try:
            f = float(val)
        except (TypeError, ValueError):
            return "nan"
        return "nan" if f != f else f"{f:.6g}"  # NaN-safe

    with open(path, "w") as f:
        f.write(",".join(cols) + "\n")
        for i in range(n_rows):
            f.write(",".join(_fmt(c, padded[c][i]) for c in cols) + "\n")
    print(f"History saved to {path}")


def save_checkpoint(path: str, cfg: TNEPconfig, state: dict,
                    history: dict, last_gen: int) -> None:
    """Write a rolling training checkpoint (config, descriptor map, SNES
    state, and history) at `path`, replacing any existing file atomically.

    `state` keys: mu, sigma (current SNES distribution); best_mu, best_sigma
    (best-val params); best_val_loss (float); gens_without_improvement (int);
    tf_rng_state (optional Generator state).
    """
    config_dict = _serialize_config(cfg)
    z_to_type_index = np.array(
        [[z, idx] for idx, z in enumerate(cfg.types)], dtype=np.int32)

    def _np(x):
        return x.numpy() if hasattr(x, "numpy") else np.asarray(x)

    tmp = path + ".tmp"
    with h5py.File(tmp, "w") as f:
        # Inspection attrs (h5ls-friendly)
        f.attrs["target_mode"] = cfg.target_mode
        f.attrs["num_types"] = cfg.num_types
        f.attrs["num_neurons"] = cfg.num_neurons
        f.attrs["dim_q"] = cfg.dim_q
        f.attrs["elements"] = np.asarray(cfg.types, dtype=np.int32)
        f.attrs["last_gen"] = int(last_gen)
        f.attrs["num_generations"] = int(cfg.num_generations)
        f.create_dataset("config", data=json.dumps(config_dict))
        f.create_dataset("descriptor/z_to_type_index", data=z_to_type_index)
        # SNES state
        sg = f.create_group("snes")
        sg.create_dataset("mu",         data=_np(state["mu"]))
        sg.create_dataset("sigma",      data=_np(state["sigma"]))
        sg.create_dataset("best_mu",    data=_np(state["best_mu"]))
        # best_sigma omitted under cov_mode="crfmnes" (scale lives in _cr_sig,
        # no snapshot); vanilla SNES always includes it.
        if state.get("best_sigma") is not None:
            sg.create_dataset("best_sigma", data=_np(state["best_sigma"]))
        sg.attrs["best_val_loss"] = float(state["best_val_loss"])
        sg.attrs["gens_without_improvement"] = int(state["gens_without_improvement"])
        rng = state.get("tf_rng_state")
        if rng is not None:
            sg.create_dataset("rng_state", data=_np(rng))
        # CR-FM-NES learned state (guarded — absent for pure-SNES checkpoints).
        if state.get("cr_v") is not None:
            sg.create_dataset("cr_v",   data=_np(state["cr_v"]))
            sg.create_dataset("cr_D",   data=_np(state["cr_D"]))
            sg.create_dataset("cr_psg", data=_np(state["cr_psg"]))
            sg.create_dataset("cr_pc",  data=_np(state["cr_pc"]))
            sg.attrs["cr_sig"] = float(state["cr_sig"])
        # History (so plots / early-stop continuity carry over)
        hg = f.create_group("history")
        for k, v in history.items():
            if k == "timing":
                tg = hg.create_group("timing")
                for tk, tv in v.items():
                    tg.create_dataset(tk, data=np.asarray(tv, dtype=np.float64))
            else:
                hg.create_dataset(k, data=np.asarray(v))
    os.replace(tmp, path)


def load_checkpoint(path: str) -> tuple[TNEPconfig, dict]:
    """Load a training checkpoint → (cfg, resume_state): cfg fully restored as
    written (any caller cfg is ignored); resume_state holds the SNES + history
    fields to continue from last_gen + 1.
    """
    cfg = TNEPconfig()
    with h5py.File(path, "r") as f:
        config_dict = json.loads(f["config"][()])
        for k, v in config_dict.items():
            if k in ("descriptor_mean", "type_map", "dipole_rc"):
                # Legacy / re-derived below (dipole_rc removed: r_c = rcut_hard).
                continue
            setattr(cfg, k, v)
        _apply_legacy_field_defaults(cfg, config_dict.keys())
        # Enforce Python int types (belt-and-braces for old checkpoints).
        if hasattr(cfg, "types"):
            cfg.types = [int(z) for z in cfg.types]
        # indices come back from json as a list — coerce to ndarray.
        if isinstance(getattr(cfg, "indices", None), list):
            cfg.indices = np.asarray(cfg.indices, dtype=np.int64)
        cfg.type_map = {int(row[0]): int(row[1])
                         for row in f["descriptor/z_to_type_index"][:]}

        last_gen = int(f.attrs["last_gen"])
        sg = f["snes"]
        resume_state = {
            "mu":         sg["mu"][:],
            "sigma":      sg["sigma"][:],
            "best_mu":    sg["best_mu"][:],
            # best_sigma absent under cov_mode="crfmnes"; resume falls back to
            # tf.identity(self.sigma).
            "best_sigma": sg["best_sigma"][:] if "best_sigma" in sg else None,
            "best_val_loss":            float(sg.attrs["best_val_loss"]),
            "gens_without_improvement": int(sg.attrs["gens_without_improvement"]),
            "rng_state":  sg["rng_state"][:] if "rng_state" in sg else None,
            "last_gen":   last_gen,
        }
        if "cr_v" in sg:
            resume_state["cr_v"]   = sg["cr_v"][:]
            resume_state["cr_D"]   = sg["cr_D"][:]
            resume_state["cr_psg"] = sg["cr_psg"][:]
            resume_state["cr_pc"]  = sg["cr_pc"][:]
            resume_state["cr_sig"] = float(sg.attrs["cr_sig"])
        hg = f["history"]
        history = {}
        for k in hg:
            if k == "timing":
                history["timing"] = {tk: list(hg["timing"][tk][:])
                                      for tk in hg["timing"]}
            else:
                history[k] = list(hg[k][:])
    # NaN-back-pad metric keys added since the checkpoint was written, else
    # zip() against generation silently truncates.
    n_rows = len(history.get("generation", []))
    for k in ("best_rrmse", "avg_rrmse", "L_orth"):
        if k not in history:
            history[k] = [float("nan")] * n_rows
        elif len(history[k]) < n_rows:
            history[k] = ([float("nan")] * (n_rows - len(history[k]))
                          + list(history[k]))
    resume_state["history"] = history
    return cfg, resume_state


def _load_weights(model: TNEP, cfg: TNEPconfig, W0, b0, W1, b1,
                  U_pair=None, c_pair=None,
                  M_radial=None, c_r=None, c_a=None, experts=None,
                  sum_delta=None) -> None:
    if model._neighbor_readout:
        # The multi-channel readout changed the tail layout (W1 [T, H, C]); old
        # neighbor-mode saves cannot be mapped — fail loudly.
        if tuple(np.shape(W1)) != tuple(model.W1.shape) or (
                model._c_learnable and c_pair is None):
            raise ValueError(
                f"neighbor-readout save predates the multi-channel Chebyshev "
                f"readout (saved W1 shape {tuple(np.shape(W1))}, model needs "
                f"{tuple(model.W1.shape)}"
                + (", c_pair missing" if model._c_learnable and c_pair is None
                   else "")
                + "). Old neighbor-mode saves are unsupported — re-train.")
        if model._c_learnable:
            model.c_pair.assign(c_pair)
    model.W0.assign(W0)
    model.b0.assign(b0)
    model.W1.assign(W1)
    if tuple(np.shape(b1)) != tuple(model.b1.shape):
        # Saves from before the per-type site bias hold a scalar b1 that the
        # neighbor readout never read: zero is the exact equivalent.
        b1 = np.zeros(model.b1.shape, dtype=np.float32)
    model.b1.assign(b1)
    # "U_pair" holds V = U − I; absent → keep TNEP.__init__'s zero V (no mixing).
    if (U_pair is not None
            and getattr(model, "descriptor_mixing", False)
            and model.U_pair is not None):
        if tuple(U_pair.shape) != tuple(model.U_pair.shape):
            # Hard fail rather than silently dropping learned U_pair.
            raise ValueError(
                f"saved U_pair shape {tuple(U_pair.shape)} != "
                f"model.U_pair shape {tuple(model.U_pair.shape)}. "
                f"The descriptor-mixing layout (alpha_max / l_max / "
                f"per_type) likely changed between save and load. "
                f"Re-train from scratch, or rebuild the cfg to match "
                f"the saved model.")
        model.U_pair.assign(U_pair)
    if getattr(model, "M_radial", None) is not None:
        if M_radial is None:
            raise ValueError(
                "cfg.radial_basis_size is set but the save has no M_radial "
                "dataset — the learned radial basis would silently reset to "
                "its init. Re-train, or set radial_basis_size=None.")
        if tuple(M_radial.shape) != tuple(model.M_radial.shape):
            raise ValueError(
                f"saved M_radial shape {tuple(M_radial.shape)} != model "
                f"{tuple(model.M_radial.shape)} (alpha_max / "
                f"radial_basis_size / num_types changed).")
        model.M_radial.assign(M_radial)
    if getattr(model, "c_r", None) is not None:
        for name, saved, var in (("c_r", c_r, model.c_r), ("c_a", c_a, model.c_a)):
            if saved is None:
                raise ValueError(
                    f"cfg.nep_descriptor={cfg.nep_descriptor!r} but the save has "
                    f"no {name} dataset — the NEP coefficients would silently "
                    f"reset to their init. Re-train, or set nep_descriptor='off'.")
            if tuple(saved.shape) != tuple(var.shape):
                raise ValueError(
                    f"saved {name} shape {tuple(saved.shape)} != model "
                    f"{tuple(var.shape)} (nep_n_max / nep_basis_size / "
                    f"num_types changed).")
            var.assign(saved)
    if getattr(model, "sum_delta", None) is not None:
        if sum_delta is None:
            raise ValueError(
                f"cfg.nep_descriptor={model._nep_mode!r} but the save has no "
                f"sum_delta dataset — the per-expert amplitudes δ would "
                f"silently reset to cfg.sum_delta. Re-train.")
        if tuple(np.shape(sum_delta)) != tuple(model.sum_delta.shape):
            raise ValueError(
                f"saved sum_delta shape {tuple(np.shape(sum_delta))} != model "
                f"{tuple(model.sum_delta.shape)}.")
        model.sum_delta.assign(sum_delta)
    if model._experts_on:
        experts = experts or {}
        for k in model.expert_keys:
            if k not in experts:
                raise ValueError(
                    f"cfg.nep_descriptor={model._nep_mode!r} but the save has no {k} dataset — "
                    f"the expert ANN would silently reset to its init. Re-train.")
            var = getattr(model, k)
            if tuple(experts[k].shape) != tuple(var.shape):
                raise ValueError(
                    f"saved {k} shape {tuple(experts[k].shape)} != model "
                    f"{tuple(var.shape)} (nep_num_neurons / nep_n_max / "
                    f"dipole head changed).")
            var.assign(experts[k])


def _print_load_summary(path: str, cfg: TNEPconfig) -> None:
    from ase.data import chemical_symbols
    type_str = ", ".join(f"{chemical_symbols[z]}(Z={z})→{idx}"
                         for z, idx in cfg.type_map.items())
    print(f"Model loaded from {path}")
    print(f"  target_mode={cfg.target_mode}, dim_q={cfg.dim_q}, "
          f"num_types={cfg.num_types}")
    print(f"  Type mapping: {type_str}")
    if getattr(cfg, "radial_basis_size", None) is not None:
        print(f"  Learned radial basis: K={cfg.radial_basis_size} "
              f"(alpha_max={cfg.alpha_max})")
    if getattr(cfg, "descriptor_mixing", False):
        print(f"  Descriptor mixing: arch=l_aware, "
              f"per_type={getattr(cfg, 'descriptor_mixing_per_type', False)}")


def _load_model_h5(path: str) -> TNEP:
    cfg = TNEPconfig()

    # Read everything before constructing TNEP (which initialises quippy
    # descriptors) so the file handle closes early.
    with h5py.File(path, "r") as f:
        config_dict = json.loads(f["config"][()])

        cfg.type_map = {int(row[0]): int(row[1])
                        for row in f["descriptor/z_to_type_index"][:]}

        wg = f["weights"]
        if "W_pre_angular" in wg:
            raise ValueError(_W_PRE_REMOVED.format(path=path))
        if "W0_pol" in wg:
            raise ValueError(
                f"{path}: this polarisability model predates the rank-2 "
                f"neighbour readout (it carries the removed dual-ANN W0_pol "
                f"weights). Mode-2 saves cannot be mapped — re-train.")
        weights = {
            "W0": wg["W0"][:], "b0": wg["b0"][:],
            "W1": wg["W1"][:], "b1": wg["b1"][()],
            "U_pair": wg["U_pair"][:] if "U_pair" in wg else None,
            "c_pair": wg["c_pair"][:] if "c_pair" in wg else None,
            "M_radial": wg["M_radial"][:] if "M_radial" in wg else None,
            "c_r": wg["c_r"][:] if "c_r" in wg else None,
            "c_a": wg["c_a"][:] if "c_a" in wg else None,
            "experts": {k: wg[k][:] for k in EXPERT_WEIGHTS if k in wg},
            "sum_delta": wg["sum_delta"][:] if "sum_delta" in wg else None,
        }

    if "radial_basis_normalize" in config_dict:   # pre-2026-09-23 bool
        config_dict["radial_basis_norm"] = "l2" if config_dict.pop("radial_basis_normalize") else "none"
    for k, v in config_dict.items():
        if k == "descriptor_mean":
            # Legacy field (descriptor scaling removed).
            continue
        if k == "type_map":
            # JSON str keys; int-keyed type_map already built from z_to_type_index.
            continue
        setattr(cfg, k, v)
    _apply_legacy_field_defaults(cfg, config_dict.keys())

    model = TNEP(cfg)
    _load_weights(model, cfg, **weights)

    _print_load_summary(path, cfg)
    return model


def _load_model_npz(path: str) -> TNEP:
    """Legacy loader for .npz checkpoints."""
    data = np.load(path, allow_pickle=True)
    cfg = TNEPconfig()

    if "config_json" in data:
        config_dict = json.loads(str(data["config_json"]))
        for k, v in config_dict.items():
            if k == "descriptor_mean":
                continue  # legacy: ignore
            setattr(cfg, k, v)
        _apply_legacy_field_defaults(cfg, config_dict.keys())
    else:
        cfg.num_types = int(data["num_types"])
        cfg.num_neurons = int(data["num_neurons"])
        cfg.dim_q = int(data["dim_q"])
        cfg.types = data["types"].tolist()
        cfg.target_mode = int(data["target_mode"])
        cfg.l_max = int(data["l_max"])
        cfg.alpha_max = int(data["alpha_max"])
        cfg.activation = str(data["activation"])
        cfg.data_path = str(data["data_path"])
        if "rc" in data:
            rc = float(data["rc"])
            cfg.rcut_hard = rc
            cfg.rcut_soft = rc - 0.5
        # No config_json → no field saved, so every legacy default applies.
        _apply_legacy_field_defaults(cfg, [])

    cfg.type_map = {int(row[0]): int(row[1]) for row in data["z_to_type_index"]}

    if "W_pre_angular" in data.files:
        raise ValueError(_W_PRE_REMOVED.format(path=path))
    # descriptor_mixing and a saved U_pair must agree, else fail loud.
    has_U_pair = "U_pair" in data.files
    if bool(getattr(cfg, "descriptor_mixing", False)) and not has_U_pair:
        raise ValueError(
            f"Checkpoint at {path!r} has cfg.descriptor_mixing=True "
            f"but the npz has no U_pair tensor. The mixing layer's "
            f"weights are missing — loading would build it with random "
            f"Glorot/zeros and silently mis-predict. Either this save "
            f"predates the mixing layer (set cfg.descriptor_mixing="
            f"False before loading) or the save is corrupt.")
    if has_U_pair and not bool(getattr(cfg, "descriptor_mixing", False)):
        raise ValueError(
            f"Checkpoint at {path!r} has a U_pair tensor but "
            f"cfg.descriptor_mixing is False. The trained mixing layer "
            f"would be discarded silently. Set cfg.descriptor_mixing="
            f"True (and the matching arch) before loading, or use the "
            f"h5 loader which records the arch alongside U_pair.")

    model = TNEP(cfg)
    _load_weights(
        model, cfg,
        data["W0"], data["b0"], data["W1"], data["b1"],
        U_pair=(data["U_pair"] if has_U_pair else None),
        M_radial=data.get("M_radial"),
        c_r=data.get("c_r"), c_a=data.get("c_a"),
        sum_delta=data.get("sum_delta"),
    )

    _print_load_summary(path, cfg)
    return model


def load_model(path: str) -> TNEP:
    """Load a trained TNEP model from .h5 (or legacy .npz)."""
    if path.endswith(".npz"):
        return _load_model_npz(path)
    return _load_model_h5(path)


# ── GAP model text IO: TurboGAP layout (.gap + sparse/alpha .dat files) ──────

# soap_turbo keywords TurboGAP reads with one value per species; same names on GAPconfig.
_SOAP_PER_SPECIES = ("atom_sigma_r", "atom_sigma_t", "atom_sigma_r_scaling",
                     "atom_sigma_t_scaling", "amplitude_scaling", "central_weight")
# tensor_readout keyword → GAPconfig field (drives save AND load).
_READOUT_KEYS = {
    "rcut": "rcut_hard", "n_channels": "dipole_channels", "radial": "dipole_radial",
    "radial_zeta": "dipole_zeta", "gauss_sigma_scale": "dipole_gauss_sigma_scale",
    "cutoff_function": "dipole_cutoff", "species_pairs": "dipole_species_pairs",
    "unit_vector": "dipole_unit_vector", "cross_channels": "gap_cross_channels",
    "cross_l_max": "gap_cross_lmax"}


def _gap_value(v) -> str:
    """Python value → .gap text (Fortran list-directed): quoted strings, .true./.false.,
    full-precision floats, lists space-separated (species symbols bare)."""
    if isinstance(v, list):
        return " ".join(x if isinstance(x, str) else _gap_value(x) for x in v)
    if isinstance(v, (bool, np.bool_)):
        return ".true." if v else ".false."
    if isinstance(v, str):
        return f'"{v}"'
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return repr(float(v))


def _gap_parse(text: str):
    """Inverse of _gap_value: one token → scalar, several → list."""
    def one(tok: str):
        if tok.startswith('"'):
            return tok.strip('"')
        if tok in (".true.", ".false."):
            return tok == ".true."
        for cast in (int, float):
            try:
                return cast(tok)
            except ValueError:
                pass
        return tok
    vals = [one(t) for t in text.split()]
    return vals[0] if len(vals) == 1 else vals


def save_gap_model(model, path: str) -> None:
    """Write a GapDipoleModel as TurboGAP text files (layout of
    turbogap/tools/quip_xml_to_gap/make_gap_files.py; docs/gap_forward_pass.md).

    `path` is the .gap file, conventionally <run>/gap_files/<name>.gap. It holds one
    `tensor_readout` block (readout constants), then per site model and central
    species a `soap_turbo` / `site_2b` / `site_3b` block, then the gap_extra_rcut
    SOAP scale as a second run of soap_turbo blocks. Each block names two files
    written next to the .gap, relative to its PARENT directory (TurboGAP's run dir):
      desc_sparse   [M_t, Q] unit-norm sparse descriptors, QUIP sparseX layout
                    (one value per line, point-major)
      alphas_sparse [M_t, K] coefficients, one sparse point per line
    `delta` is the block's full amplitude (gap_delta_soap × gap_model_delta)."""
    from ase.data import chemical_symbols
    from TNEPconfig import resolved_dipole_cutoff
    cfg = model.cfg
    if bool(getattr(cfg, "dipole_field", False)):
        raise NotImplementedError("dipole_field (Ewald field channel) has no .gap representation")
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    stem = os.path.splitext(os.path.basename(path))[0]
    sym = [chemical_symbols[z] for z in cfg.types]
    T = len(sym)

    def files(label: str, t: int, Dm: np.ndarray, alpha: np.ndarray) -> dict:
        out = {"n_columns": alpha.size // len(Dm)}
        for key, name, arr in (("desc_sparse", "sparseX", Dm.reshape(-1, 1)),
                               ("alphas_sparse", "alphas", alpha.reshape(len(Dm), -1))):
            fname = f"{stem}_{name}_{label}_{sym[t]}.dat"
            np.savetxt(os.path.join(folder, fname), arr, fmt="%.17g")
            out[key] = f"{os.path.basename(folder)}/{fname}"
        return out

    def soap(rcut: float, t: int, delta: float, f: dict) -> tuple:
        return "soap_turbo", {
            "n_species": T, "species": sym, "central_species": t + 1,
            "rcut": [float(rcut)] * T, "buffer": [cfg.rcut_hard - cfg.rcut_soft] * T,
            **{k: [getattr(cfg, k)] * T for k in _SOAP_PER_SPECIES},
            "n_max": [cfg.alpha_max] * T, "l_max": cfg.l_max,
            "nf": [4] * T,                      # soap_turbo default; make_gap_files.py hardcodes it too
            "scaling_mode": cfg.scaling_mode, "basis": cfg.basis,
            "radial_enhancement": cfg.radial_enhancement,
            **({} if str(cfg.compress_mode) == "none"
               else {"compress_soap": True, "compress_mode": cfg.compress_mode}),
            "zeta": model.xi, "delta": delta, **f}

    blocks = [("tensor_readout", {
        "target": "dipole" if int(cfg.target_mode) == 1 else "polarizability",
        "species": sym,
        **{k: getattr(cfg, f) for k, f in _READOUT_KEYS.items()},
        "cutoff_function": resolved_dipole_cutoff(cfg)})]
    d_soap = float(cfg.gap_delta_soap)
    for m in cfg.gap_site_models:
        delta = d_soap * float(cfg.gap_model_delta[m])
        if m == "bond":                        # one block per bond type; sparse point = [b | SOAP_i | SOAP_j] in one row
            for k, (sp, al) in enumerate(zip(model.site_sparse[m], model.site_alpha[m])):
                blocks.append(("site_bond", {"species": sym, "bond_type": k + 1, "rcut": float(cfg.gap_bond_rcut),
                                             "n_bond": sp[0].shape[1], "zeta": model.xi, "delta": delta,
                                             **files(f"bond{k + 1}", k * T // len(model.site_sparse[m]), np.hstack(sp), al)}))
            continue
        for t in range(T):
            f = files(m, t, model.site_sparse[m][t], model.site_alpha[m][t])
            blocks.append(soap(cfg.rcut_hard, t, delta, f) if m == "soap" else (f"site_{m}", {
                "species": sym, "central_species": t + 1, "n_channels": cfg.gap_site_channels,
                **({"l_max": cfg.gap_site_lmax} if m == "3b" else {}),
                "zeta": model.xi, "delta": delta, **f}))
    if model.sparse_desc2 is not None:
        for t in range(T):
            blocks.append(soap(cfg.gap_extra_rcut, t, d_soap,
                               files("soap2", t, model.sparse_desc2[t], model.alpha2[t])))

    with open(path, "w") as fh:
        for kind, fields in blocks:
            fh.write(f"gap_beg {kind}\n"
                     + "".join(f"{k} = {_gap_value(v)}\n" for k, v in fields.items())
                     + "gap_end\n\n")
    print(f"[gap] model → {path} ({len(blocks) - 1} blocks)")


def load_gap_model(path: str):
    """Rebuild a GapDipoleModel from save_gap_model's files. The config is a fresh
    GAPconfig carrying only what the forward pass reads (dataset, fit and
    descriptor-backend fields keep their defaults; train_pred is not stored)."""
    from ase.data import atomic_numbers
    from DescriptorBuilder import make_descriptor_builder
    from gap_config import GAPconfig
    from gap_dipole import GapDipoleModel, _extra_scale_builder
    root = os.path.dirname(os.path.dirname(os.path.abspath(path)))
    blocks = []
    with open(path) as fh:
        for line in fh:
            if line.startswith("gap_beg"):
                blocks.append((line.split()[1], {}))
            elif "=" in line:
                k, v = line.split("=", 1)
                blocks[-1][1][k.strip()] = _gap_parse(v)
    first = lambda v: v[0] if isinstance(v, list) else v
    as_list = lambda v: v if isinstance(v, list) else [v]

    kind, ro = blocks[0]
    assert kind == "tensor_readout", f"{path}: first block must be tensor_readout, got {kind}"
    cfg = GAPconfig()
    for k, f in _READOUT_KEYS.items():
        setattr(cfg, f, ro[k])
    cfg.target_mode = 1 if ro["target"] == "dipole" else 2
    cfg.types = [atomic_numbers[s] for s in as_list(ro["species"])]
    cfg.num_types = T = len(cfg.types)
    cfg.dipole_field = False

    # blocks come model by model, one per species; a second soap_turbo run is the extra scale
    sparse, alpha, head = {}, {}, {}
    for kind, b in blocks[1:]:
        m = "soap" if kind == "soap_turbo" else kind[len("site_"):]
        if m == "soap" and len(sparse.get("soap", [])) == T:
            m = "soap2"
        a = np.loadtxt(os.path.join(root, b["alphas_sparse"]), ndmin=2)
        sparse.setdefault(m, []).append(
            np.loadtxt(os.path.join(root, b["desc_sparse"])).reshape(len(a), -1))
        alpha.setdefault(m, []).append(a.reshape(-1))
        head.setdefault(m, b)

    b = head.get("soap")
    if b is not None:
        cfg.rcut_soft = cfg.rcut_hard - first(b["buffer"])
        for k in _SOAP_PER_SPECIES:
            setattr(cfg, k, first(b[k]))
        cfg.alpha_max, cfg.l_max = first(b["n_max"]), b["l_max"]
        cfg.scaling_mode, cfg.basis = b["scaling_mode"], b["basis"]
        cfg.radial_enhancement = b["radial_enhancement"]
        cfg.compress_mode = b.get("compress_mode", "none")
    if "bond" in head:
        cfg.gap_bond_rcut, nb = float(head["bond"]["rcut"]), int(head["bond"]["n_bond"])
        sparse["bond"] = [(S[:, :nb], *np.split(S[:, nb:], 2, axis=1)) for S in sparse["bond"]]
    for m in ("2b", "3b"):
        if m in head:
            cfg.gap_site_channels = head[m]["n_channels"]
            cfg.gap_site_lmax = head[m].get("l_max", cfg.gap_site_lmax)
    sparse2, alpha2, head2 = sparse.pop("soap2", None), alpha.pop("soap2", None), head.pop("soap2", None)
    cfg.gap_extra_rcut = first(head2["rcut"]) if head2 else None
    cfg.gap_site_models = list(sparse)
    cfg.gap_kernel_power = xi = int(blocks[1][1]["zeta"])
    # only the products δ_soap·δ_m enter the forward pass
    cfg.gap_delta_soap = float((head2 or b or {"delta": 1.0})["delta"])
    cfg.gap_model_delta = {m: h["delta"] / cfg.gap_delta_soap for m, h in head.items()}

    return GapDipoleModel(
        cfg=cfg, builder=make_descriptor_builder(cfg), site_sparse=sparse, site_alpha=alpha, xi=xi,
        builder2=_extra_scale_builder(cfg) if head2 else None, sparse_desc2=sparse2, alpha2=alpha2)
