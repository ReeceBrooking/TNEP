"""GAP model files: run-record config serialisation and the TurboGAP text layout
(save_gap_model / load_gap_model)."""
from __future__ import annotations

import os

import numpy as np


def _serialize_config(cfg) -> dict:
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
