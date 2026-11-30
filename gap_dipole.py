"""Sparse-GP (GAP) fit of the dipole or polarisability, linear in site scalars.

Estimator = gap_fit's (libAtoms/GAP gp_predict.F90 gpSparse_fit): observation error
gap_sigma·√N_atoms, penalty αᵀ·K_MM·α per term, δ² on every kernel:

    y = Σ_i Σ_k s_i^k v_i[:, k],  s_i^k = Σ_m α_m^k (D̂_i · D̂_m)^ξ

v_i = the one-hop bond basis (data._neighbor_dipole_V [N, D, C, T]: unit bond vectors,
warped Chebyshev radial); D = 3 for the dipole, 6 Voigt rows for the polarisability
(target_mode=2: 2·C kernel channels, isotropic I and traceless ûû − I/3, plus the
cross group of gap_cross_channels).

Design columns per sparse point: dipole_species_pairs="off" → k = n (V summed over t′,
K = C); anything else → k = (n, t′), K = C·T. Site models (gap_site_models, each with
its own FPS set and prior): "soap", the 2b/3b body-order kernels and the two-ended
"bond" kernel (gap_models.py).

Columns may exceed the D·F equations; the prior handles it (train RMSE → 0, test RMSE
is the metric). The fit writes a config+metrics run record JSON to GAP/; a model is
persisted only on request, as TurboGAP text files (gap_io.save_gap_model / load_gap_model)."""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass

import numpy as np
from ase import Atoms
from ase.io import read

import data as tnep_data
import gap_models as gm
from DescriptorBuilder import make_descriptor_builder
from gap_config import GAPconfig, pair_columns, resolved_dipole_cutoff, bond_rank, kernel_channels


@dataclass
class GapDipoleModel:
    """GAP model. Saved only on request: gap_io.save_gap_model / load_gap_model.

    Column/α block order (shared by fit + predict via _phi_frame): site model
    (cfg.gap_site_models order) → species → (m, k), each block [M_t·K_model]
    flat (K_model = bond-basis width for soap/2b, angular-kernel width for 3b; the
    "bond" model has one block per bond type and tuple sparse points (b, SOAP_i, SOAP_j)).
    `sparse_desc`/`alpha` are the "soap" entries."""
    cfg: GAPconfig
    builder: object                   # descriptor builder from the fitting cfg
    site_sparse: dict                 # model → per type t: [M_t, Q] unit-norm rows
    site_alpha: dict                  # model → per type t: [M_t·K_model] flat
    xi: int                           # kernel power (D̂_i·D̂_m)^ξ
    train_pred: np.ndarray | None = None   # Φα on the training frames, [F, D] (fit order)

    @property
    def sparse_desc(self) -> list[np.ndarray]:
        return self.site_sparse["soap"]

    @property
    def alpha(self) -> list[np.ndarray]:
        return self.site_alpha["soap"]


def _sparse_per_model(cfg: GAPconfig) -> dict:
    """model → sparse points per species (per bond type for "bond"): an int for every
    site model, or a dict keyed by site model (missing models take the "soap" entry)."""
    M = cfg.gap_sparse_per_species
    if isinstance(M, dict):
        return {m: int(M.get(m, M.get("soap"))) for m in cfg.gap_site_models}
    return {m: int(M) for m in cfg.gap_site_models}


def _validate(cfg: GAPconfig) -> None:
    """Raise unless cfg is a GAP-fittable configuration. Runs FIRST in fit."""
    xi = cfg.gap_kernel_power
    if isinstance(xi, bool) or not isinstance(xi, int) or xi < 1:
        raise ValueError(f"gap_kernel_power must be an int >= 1, got {xi!r}")
    M = cfg.gap_sparse_per_species
    ok = (isinstance(M, dict) and ("soap" in M or set(cfg.gap_site_models) <= set(M))
          and all(int(v) >= 1 for v in M.values())) or (not isinstance(M, dict) and int(M) >= 1)
    if not ok:
        raise ValueError(f"gap_sparse_per_species must be an int >= 1 or a dict keyed by site model "
                         f"(covering gap_site_models or carrying 'soap'), got {M!r}")
    checks = [
        (cfg.target_mode in (1, 2),
         f"target_mode must be 1 (dipole) or 2 (polarisability), got "
         f"{cfg.target_mode}"),
        (str(cfg.gap_sparse_method) in ("fps", "cur"),
         f"gap_sparse_method must be 'fps' or 'cur', got {cfg.gap_sparse_method!r}"),
        (int(cfg.dipole_channels) >= 1,
         f"dipole_channels must be >= 1, got {cfg.dipole_channels}"),
        (int(cfg.gap_cross_channels) >= 0, "gap_cross_channels must be >= 0"),
        (float(cfg.gap_lambda_shear) > 0, "gap_lambda_shear must be > 0"),
        (bool(cfg.gap_site_models) and set(cfg.gap_site_models) <= {"soap", "2b", "3b", "bond"}
         and len(set(cfg.gap_site_models)) == len(cfg.gap_site_models),
         f"gap_site_models must be a non-empty subset of soap/2b/3b/bond without repeats, "
         f"got {cfg.gap_site_models!r}"),
        (set(cfg.gap_site_models) <= set(cfg.gap_model_delta)
         and all(float(cfg.gap_model_delta[m]) > 0 for m in cfg.gap_site_models),
         "gap_model_delta needs a positive entry for every entry of gap_site_models"),
        (int(cfg.gap_site_channels) >= 1 and int(cfg.gap_site_lmax) >= 0,
         "gap_site_channels >= 1 and gap_site_lmax >= 0 required"),
        (int(cfg.gap_cross_lmax) >= 0, "gap_cross_lmax must be >= 0"),
        ("bond" not in cfg.gap_site_models or float(cfg.gap_bond_rcut) > 0, "gap_bond_rcut must be > 0"),
        ("3b" not in cfg.gap_site_models or int(cfg.gap_cross_channels) >= 1,
         "the 3b site model reads out through the angular kernel: gap_cross_channels >= 1 required"),
        ("3b" not in cfg.gap_site_models or int(cfg.target_mode) == 2 or int(cfg.gap_cross_lmax) >= 1,
         "3b dipole kernel needs gap_cross_lmax >= 1 (l = 0 collapses to the one-hop basis)"),
    ]
    bad = [msg for ok, msg in checks if not ok]
    if bad:
        raise ValueError("fit_gap_dipole config violation: " + "; ".join(bad))


def _descriptors(builder, frames: list[Atoms]) -> list[np.ndarray]:
    """SOAP descriptors, no gradients, float64. Asserts ‖D‖ ≈ 1 (soap_turbo
    already unit-normalises; we must NOT renormalise)."""
    out = []
    for D, *_ in builder.build_descriptors_flat(frames, calc_gradients=False):
        D = np.asarray(D, dtype=np.float64)
        norms = np.linalg.norm(D, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-3), (
            f"descriptors not unit-normalized "
            f"(max |norm-1| = {np.abs(norms - 1.0).max():.3g})")
        out.append(D)
    return out


def _collapse_V(V: np.ndarray, pair_columns: bool) -> np.ndarray:
    """[N, D, C, T] → v_i [N, D, K] — THE one place the column contract is encoded.
    K = C·T with pair columns (k = (n, t′), C-major reshape order) else K = C
    (t′ summed). D = 3 (dipole) or 6 (polarisability, Voigt)."""
    V = np.asarray(V, dtype=np.float64)
    if pair_columns:
        return V.reshape(V.shape[0], V.shape[1], -1)
    return V.sum(axis=-1)


def _cross_vectors(atoms: Atoms, ti: np.ndarray, cfg: GAPconfig) -> np.ndarray:
    """Vectors of the cross group v_i^a = Σ_j R_a(r_ij) û_ij over the first C_x
    radial channels, [N, 3, K₁] (K₁ = C_x·T′ under pair columns)."""
    V1 = tnep_data._neighbor_dipole_V(
        atoms, ti, float(cfg.rcut_hard), int(cfg.gap_cross_channels), int(cfg.num_types),
        resolved_dipole_cutoff(cfg), rank=1)                             # [N, 3, C_x, T]
    return _collapse_V(V1, pair_columns(cfg))


def _cross_group(v: np.ndarray) -> np.ndarray:
    """Third polarisability kernel group [N, 6, K_x]: traceless sym(v^a ⊗ v^b),
    a ≤ b, over v = _cross_vectors(...) [N, 3, K₁]; K_x = K₁(K₁+1)/2. Carries the
    two-neighbour d_j⊗d_k tensors the bond-axis groups lack; even under
    inversion, linear in the site coefficient."""
    a_idx, b_idx = np.triu_indices(v.shape[2])
    a, b = v[:, :, a_idx], v[:, :, b_idx]                       # [N, 3, K_x]
    sym = 0.5 * (a[:, :, None, :] * b[:, None, :, :]
                 + b[:, :, None, :] * a[:, None, :, :])         # [N, 3, 3, K_x]
    tr3 = (sym[:, 0, 0] + sym[:, 1, 1] + sym[:, 2, 2]) / 3.0
    return np.stack([sym[:, 0, 0] - tr3, sym[:, 1, 1] - tr3, sym[:, 2, 2] - tr3,
                     sym[:, 0, 1], sym[:, 1, 2], sym[:, 2, 0]], axis=1)


def _finish_v(V: np.ndarray, atoms: Atoms, ti: np.ndarray, cfg: GAPconfig) -> np.ndarray:
    """Bond basis [N, D, Ck, T] → design geometry v_i [N, D, K]: pair columns, plus
    the cross group for the polarisability."""
    v = _collapse_V(V, pair_columns(cfg))
    if int(cfg.gap_cross_channels) > 0 and int(cfg.target_mode) == 2:
        v = np.concatenate([v, _cross_group(_cross_vectors(atoms, ti, cfg))], axis=2)
    return v


def _n_vcols(cfg: GAPconfig) -> int:
    """K: design columns per sparse point = kernel channels × pair columns, plus the
    polarisability cross group K₁(K₁+1)/2 (K₁ = C_x·T′)."""
    T_ = cfg.num_types if pair_columns(cfg) else 1
    k = kernel_channels(cfg) * T_
    if int(cfg.gap_cross_channels) > 0 and int(cfg.target_mode) == 2:
        k1 = int(cfg.gap_cross_channels) * T_
        k += k1 * (k1 + 1) // 2
    return k


def _v_atoms(atoms: Atoms, ti: np.ndarray, cfg: GAPconfig) -> np.ndarray:
    """Per-atom geometry vectors v_i [N, D, K] from cfg (cutoff, channels, pair
    columns, bond rank, cross group) — THE one path fit and predict share."""
    V = tnep_data._neighbor_dipole_V(
        atoms, ti, float(cfg.rcut_hard), int(cfg.dipole_channels), int(cfg.num_types),
        resolved_dipole_cutoff(cfg), rank=bond_rank(cfg))
    return _finish_v(V, atoms, ti, cfg)


def _site_descriptor(name: str, builder, frames: list[Atoms], tis: list, cfg: GAPconfig) -> list[np.ndarray]:
    """Per-frame descriptors of one site model (all unit rows): SOAP from the
    builder, 2b/3b from gap_models (already normalised there)."""
    if name == "soap":
        return _descriptors(builder, frames)
    fn = gm.two_body_descriptor if name == "2b" else gm.three_body_descriptor
    return [fn(a, ti, cfg) for a, ti in zip(frames, tis)]


def _site_geometry(name: str, frames: list[Atoms], tis: list, cfg: GAPconfig, bond_v: list) -> list:
    """Per-frame readout geometry [N, D, K_model]: the bond basis for soap/2b; the
    angular kernel for 3b."""
    if name != "3b":
        return bond_v
    fn = gm.angular_cross_tensor if int(cfg.target_mode) == 2 else gm.angular_cross_vector
    return [fn(a, ti, cfg) for a, ti in zip(frames, tis)]


def _site_terms(cfg: GAPconfig, builder, frames: list[Atoms], tis: list, vs: list,
                descs: list | None = None) -> dict:
    """model → (per-frame descriptors, per-frame geometry [n, D, K_model], δ, per-frame
    entity types) in cfg.gap_site_models order — THE per-model inputs shared by fit and
    predict. Entities are atoms (types = species), or ordered pairs for "bond".
    `descs` reuses already-built SOAP descriptors."""
    d_soap = float(cfg.gap_delta_soap)
    if descs is None and {"soap", "bond"} & set(cfg.gap_site_models):
        descs = _descriptors(builder, frames)
    out = {}
    for m in cfg.gap_site_models:
        dm = d_soap * float(cfg.gap_model_delta[m])
        if m == "bond":
            ent = [gm.bond_entities(a, ti, q, cfg) for a, ti, q in zip(frames, tis, descs)]
            out[m] = ([e[0] for e in ent], [e[2] for e in ent], dm, [e[1] for e in ent])
        else:
            out[m] = (descs if m == "soap" else _site_descriptor(m, builder, frames, tis, cfg),
                      _site_geometry(m, frames, tis, cfg, vs), dm, tis)
    return out


def _frame_scales(site: dict, site_sparse: dict, f: int) -> list:
    """_phi_frame's scales for frame f: one entry per site model."""
    return [(d[f], site_sparse[m], g[f], dm, ty[f]) for m, (d, g, dm, ty) in site.items()]


def _fps(D: np.ndarray, M: int, rng: np.random.Generator) -> np.ndarray:
    """Greedy max-min FPS on unit-norm rows: d² = 2 − 2 D·D_m. Seeded start."""
    M = min(M, len(D))
    idx = np.empty(M, dtype=np.intp)
    idx[0] = rng.integers(len(D))
    d2 = 2.0 - 2.0 * (D @ D[idx[0]])
    for m in range(1, M):
        idx[m] = np.argmax(d2)
        np.minimum(d2, 2.0 - 2.0 * (D @ D[idx[m]]), out=d2)
    return idx


def _cur(D: np.ndarray, M: int, rng: np.random.Generator) -> np.ndarray:
    """CUR selection of rows, as QUIP's sparse_method=cur_points does it
    (GAP/clustering.F90 cur_decomposition, one probabilistic pass; Mahoney & Drineas,
    PNAS 2009): leverage of each row from the leading singular vectors, with
    rank = (singular values > 1e-13) / 2; inclusion probability p = min(leverage·M/rank, 1);
    the M rows with the smallest (uniform random − p) are taken."""
    M = min(M, len(D))
    U, s, _ = np.linalg.svd(D, full_matrices=False)
    rank = max(1, int((s > 1e-13).sum()) // 2)
    p = np.minimum((U[:, :rank] ** 2).sum(1) * M / rank, 1.0)
    return np.argsort(rng.random(len(D)) - p, kind="stable")[:M]


def _gram(D, sel, Dm) -> np.ndarray:
    """Kernel base [n, M] before the power ξ: D̂·D̂_m; tuple descriptors (the "bond"
    model: b, SOAP_i, SOAP_j) multiply their dot products."""
    if isinstance(D, tuple):
        G = 1.0
        for Dk, Sk in zip(D, Dm):
            G = G * (np.asarray(Dk[sel], dtype=np.float64) @ Sk.T)
        return G
    return D[sel] @ Dm.T


def _n_sparse(Dm) -> int:
    return len(Dm[0]) if isinstance(Dm, tuple) else len(Dm)


def _phi_frame(scales: list, ti: np.ndarray, xi: int) -> np.ndarray:
    """[D, n_columns] design block for one frame — THE column contract for fit AND
    predict. scales = [(D, sparse_desc, v, delta)] per site model; each model's
    kernel couples its own descriptors to its own sparse
    points, reads out through its v [N, D, K] and carries δ² on its columns
    (gap.f90 `delta**2 * alphas * kernel`). Block order: model → species → (m, k)."""
    cols = []
    for D, sparse_desc, vm, dm, *ty in scales:           # optional 5th entry: entity types (default: atoms, ti)
        n_rows = vm.shape[1]             # 3 (dipole) or 6 (polarisability)
        for t, Dm in enumerate(sparse_desc):
            sel = (ty[0] if ty else ti) == t
            G = _gram(D, sel, Dm)                       # [n_t, M_t] Gram
            vt = vm[sel]
            vflat = vt.reshape(len(vt), n_rows * vt.shape[2])   # [n_t, D·K]; explicit width: n_t can be 0
            # Σ_n G^ξ[n,m]·v[n,x,k] as ONE GEMM: [M_t, D·K] → [D, M_t·K]
            cols.append(dm ** 2 * ((G ** xi).T @ vflat).reshape(-1, n_rows, vt.shape[2])
                        .transpose(1, 0, 2).reshape(n_rows, -1))           # [D, M_t·K]
    return np.concatenate(cols, axis=1)


def _prior_factors(cfg: GAPconfig, scale_sparse: list, xi: int) -> list:
    """gap_fit's regulariser per column block, in _phi_frame order: (n_columns, L)
    with L·Lᵀ = K_MM + jitter·I, K_MM = δ²·(D_m·D_m′)^ξ per (model, species). The
    prior is independent across the K readout columns, so the penalty is kron(K_MM, I_K)."""
    jit = float(cfg.gap_sparse_jitter)
    return [(_n_sparse(Dm) * k, np.linalg.cholesky(dm ** 2 * _gram(Dm, slice(None), Dm) ** xi + jit * np.eye(_n_sparse(Dm))))
            for sparse_desc, dm, k in scale_sparse for Dm in sparse_desc]


def _whiten(X: np.ndarray, factors: list, solve_with_transpose: bool) -> np.ndarray:
    """Apply each block's prior factor along its sparse-point axis (X [R, n_columns]).
    False: Φ → Φ·(L⁻ᵀ ⊗ I) (whitened coefficients β = (Lᵀ ⊗ I)·α); True: β → α."""
    out, off = np.empty_like(X), 0
    for n, L in factors:
        M = len(L)
        n_vcols = n // M
        blk = X[:, off:off + n].reshape(len(X), M, n_vcols)
        if solve_with_transpose:                               # α[m, k] = (L⁻ᵀ β)[m, k]
            res = np.linalg.solve(L.T, blk[0])[None]
        else:                                                  # Φ′ₖ = Φₖ·L⁻ᵀ  ⇔  Φ′ₖᵀ = L⁻¹·Φₖᵀ
            res = np.linalg.solve(L, blk.transpose(1, 0, 2).reshape(M, -1)).reshape(
                M, len(X), n_vcols).transpose(1, 0, 2)
        out[:, off:off + n] = res.reshape(len(res), n)
        off += n
    assert off == X.shape[1]
    return out


def _targets(frames: list[Atoms], cfg: GAPconfig) -> np.ndarray:
    """Targets [F, D] (dipole unit-converted per cfg; polarisability Voigt as stored).
    No box/label guards."""
    key = tnep_data._resolve_target_key(cfg)
    mu = np.stack([np.asarray(tnep_data._extract_target(s, key))
                   for s in frames]).astype(np.float64)
    if cfg.target_mode == 1 and getattr(cfg, "convert_dipole_to_eangstrom", True):
        mu = mu * tnep_data._dipole_conversion_factor(cfg.dipole_units)
    return mu


def _rmse_r2(pred: np.ndarray, mu: np.ndarray) -> tuple[float, float]:
    """Total-vector RMSE √(mean(per-component²)·D) (diag_zeta convention;
    D = 3 dipole, 6 Voigt polarisability), R²."""
    res = pred - mu
    rmse = float(np.sqrt(np.mean(res ** 2) * mu.shape[1]))
    tot = float(np.sum((mu - mu.mean(0)) ** 2))
    r2 = 1.0 - float(np.sum(res ** 2)) / tot if tot > 0.0 else float("nan")
    return rmse, r2


def _resolve_seed(cfg: GAPconfig) -> None:
    # Resolve the seed BEFORE any RNG exists (subsample, FPS and centre selection
    # all consume it) so the run record replays the fit.
    if cfg.seed is None:
        cfg.seed = int(np.random.SeedSequence().generate_state(1, dtype=np.uint64)[0])


def fit_gap_dipole(cfg: GAPconfig) -> GapDipoleModel:
    """Fit on cfg.data_path, evaluate cfg.test_data_path, write a run record JSON
    to GAP/. MUTATES cfg: fills `seed` when None. Memory is linear in columns
    (Φ ~1.7 GB at F=1500, 48k columns)."""
    _validate(cfg)
    t0 = time.time()
    _resolve_seed(cfg)

    dataset, types_int = tnep_data.collect(cfg)
    if cfg.total_N is not None:
        cfg.randomise(dataset)
        dataset = [dataset[k] for k in cfg.indices]
        types_int = [types_int[k] for k in cfg.indices]
    tis = [np.asarray(t) for t in types_int]
    builder = make_descriptor_builder(cfg)
    descs = _descriptors(builder, dataset)
    mu = _targets(dataset, cfg)
    if int(cfg.target_mode) == 1:
        tnep_data._neighbor_dipole_guards(dataset, list(mu), cfg)
    vs = [_v_atoms(a, t, cfg) for a, t in zip(dataset, tis)]

    # Sparse points per species (bond type), per site model in cfg order — one rng stream.
    rng = np.random.default_rng(cfg.seed)
    select = {"fps": _fps, "cur": _cur}[str(cfg.gap_sparse_method)]
    M_req = _sparse_per_model(cfg)
    xi = int(cfg.gap_kernel_power)

    def _sparse_atoms(scale_descs, M):
        out = []
        for t in range(cfg.num_types):
            Dt = np.concatenate([D[ti == t]
                                 for D, ti in zip(scale_descs, tis)])
            if not len(Dt):
                raise ValueError(
                    f"no atoms of type Z={cfg.types[t]} in the training "
                    f"data — cannot place sparse points for that species")
            out.append(Dt[select(Dt, M, rng)].copy())
        return out

    def _sparse_bonds(bond_descs, types, M, pool=30000):
        # Candidate pool per bond type: its bonds from ALL frames, thinned evenly to ~`pool`
        # (bonds are ~100x the atoms, and a rare species may be absent from any small
        # subset of frames).
        out = []
        for t in range(cfg.num_types * (cfg.num_types if pair_columns(cfg) else 1)):
            sel = [np.flatnonzero(ty == t) for ty in types]
            stride = max(1, sum(map(len, sel)) // pool)
            parts = [np.concatenate([np.asarray(D[k][x[::stride]]) for D, x in zip(bond_descs, sel)])
                     for k in range(3)]
            if not len(parts[0]):
                raise ValueError(f"no bonds of type {t} in the training data — cannot place sparse points")
            idx = select(np.concatenate(parts, 1) / np.sqrt(3.0), M, rng)
            out.append(tuple(p[idx].astype(np.float64) for p in parts))
        return out

    models = list(cfg.gap_site_models)
    site = _site_terms(cfg, builder, dataset, tis, vs, descs)
    site_sparse = {m: _sparse_bonds(d, ty, M_req[m]) if m == "bond" else _sparse_atoms(d, M_req[m])
                   for m, (d, _, _, ty) in site.items()}

    # (sparse set, δ, readout width K_model) per site model
    scale_sparse = [(site_sparse[m], dm, g[0].shape[2]) for m, (_, g, dm, _) in site.items()]
    sizes = [[_n_sparse(s) for s in group] for group, _, _ in scale_sparse]
    # α block per (model, entity type): M × K columns.
    blocks = [_n_sparse(Dm) * k for group, _, k in scale_sparse for Dm in group]
    n_columns = sum(blocks)

    # Φ frame-by-frame — the full N_envs × M kernel never exists.
    F = len(dataset)
    D = mu.shape[1]                      # 3 (dipole) or 6 (polarisability)
    Phi = np.empty((F, D, n_columns))
    for f in range(F):
        Phi[f] = _phi_frame(_frame_scales(site, site_sparse, f), tis[f], xi)
    Phi_flat = Phi.reshape(D * F, n_columns)

    # gap_fit's estimator: minimise Σ_obs ((Φα − μ)/σ_obs)² + αᵀ·K_MM·α, σ_obs =
    # σ·√N_atoms (gap_fit_module.F90:1149). gap_fit QR-solves the augmented system;
    # here the same minimiser is taken in whitened β = (Lᵀ ⊗ I)·α (penalty ‖β‖²)
    # and solved in the dual: the Gram is [DF, DF] regardless of n_columns.
    sigma = float(cfg.gap_sigma)
    row_w = np.repeat(1.0 / (sigma * np.sqrt([len(a) for a in dataset])), D)
    if D == 6 and float(cfg.gap_lambda_shear) != 1.0:
        # GPUMD lambda_shear: off-diagonal rows fitted with σ/λ_shear.
        row_w = row_w * np.tile([1.0] * 3 + [float(cfg.gap_lambda_shear)] * 3, F)
    factors = _prior_factors(cfg, scale_sparse, xi)
    Phi_w = _whiten(Phi_flat, factors, False) * row_w[:, None]
    mu_w = mu.reshape(-1) * row_w
    G = Phi_w @ Phi_w.T                                  # [DF, DF]
    G[np.diag_indices_from(G)] += 1.0
    beta = Phi_w.T @ np.linalg.solve(G, mu_w)
    alpha_flat = _whiten(beta[None], factors, True)[0]
    parts = np.split(alpha_flat, np.cumsum(blocks)[:-1])
    # every α group is one block per entity type (species; bond types for "bond")
    groups, k0 = [], 0
    for group, _, _ in scale_sparse:
        groups.append(parts[k0:k0 + len(group)]); k0 += len(group)
    site_alpha = dict(zip(models, groups))

    model = GapDipoleModel(cfg=cfg, builder=builder, site_sparse=site_sparse,
                           site_alpha=site_alpha, xi=xi,
                           train_pred=(Phi_flat @ alpha_flat).reshape(F, D))

    train_rmse, train_r2 = _rmse_r2(model.train_pred, mu)
    metrics = {"train_rmse": train_rmse, "train_r2": train_r2,
               "n_train_frames": F, "fit_seconds": time.time() - t0}
    print(f"[gap_dipole] fit models={models} M={sizes} xi={xi} sigma={sigma:g} "
          f"n_columns={n_columns}: "
          f"train RMSE {train_rmse:.4f}, R² {train_r2:.4f} "
          f"({metrics['fit_seconds']:.1f} s)")

    if cfg.test_data_path is not None:
        test_frames = read(cfg.test_data_path, index=":")
        test_rmse, test_r2 = _rmse_r2(predict(model, test_frames),
                                      _targets(test_frames, cfg))
        metrics.update(test_rmse=test_rmse, test_r2=test_r2,
                       n_test_frames=len(test_frames))
        print(f"[gap_dipole] test RMSE {test_rmse:.4f}, R² {test_r2:.4f}")

    from gap_io import _serialize_config
    record = {
        "config": _serialize_config(cfg),
        "gap": {"sparse_per_species": M_req if isinstance(cfg.gap_sparse_per_species, dict) else M_req[models[0]],
                "kernel_power": xi,
                "sigma": sigma, "sparse_jitter": float(cfg.gap_sparse_jitter),
                "site_models": models,
                "model_delta": {m: float(cfg.gap_model_delta[m]) for m in models},
                "site_channels": int(cfg.gap_site_channels),
                "site_lmax": int(cfg.gap_site_lmax),
                "cross_lmax": int(cfg.gap_cross_lmax),
                "delta_soap": float(cfg.gap_delta_soap),
                "cutoff": resolved_dipole_cutoff(cfg),
                "channels": int(cfg.dipole_channels),
                "kernel_channels": kernel_channels(cfg),
                # per-(sparse-point, channel, neighbor-species) columns
                "pair_columns": pair_columns(cfg),
                "cross_channels": int(cfg.gap_cross_channels),
                **({"lambda_shear": float(cfg.gap_lambda_shear)} if int(cfg.target_mode) == 2 else {}),
                "n_columns": n_columns,
                "M_per_species": {m: {str(z): n for z, n in (enumerate(sz) if m == "bond" else zip(cfg.types, sz))}
                                  for m, sz in zip(models, sizes)}},
        "metrics": metrics,
    }
    os.makedirs("GAP", exist_ok=True)
    # Uniquify: same-second fits (scan loops) must not clobber records.
    stem = os.path.join(
        "GAP", f"gap_M{M_req[models[0]]}_x{xi}_{time.strftime('%Y%m%d_%H%M%S')}")
    path, k = stem + ".json", 1
    while os.path.exists(path):
        path, k = f"{stem}_{k}.json", k + 1
    with open(path, "w") as fh:
        json.dump(record, fh, indent=2)
    print(f"[gap_dipole] run record → {path}")
    return model


def predict(model: GapDipoleModel, frames: list[Atoms]) -> np.ndarray:
    """μ [F, 3] (or α [F, 6]) for frames, through _phi_frame — the fit's own
    contraction (y = Φα) — so fit and predict cannot drift. float64 NumPy."""
    cfg = model.cfg
    models = list(cfg.gap_site_models)
    if "bond" in models and len(frames) > 50:           # bond descriptors are large: bounded memory
        return np.concatenate([predict(model, frames[k:k + 50]) for k in range(0, len(frames), 50)])
    tis = [np.asarray(t) for t in tnep_data.assign_type_indices(frames, cfg.types)]
    vs = [_v_atoms(a, ti, cfg) for a, ti in zip(frames, tis)]
    site = _site_terms(cfg, model.builder, frames, tis, vs)
    alpha_flat = np.concatenate([a for m in models for a in model.site_alpha[m]])
    out = None
    for f, ti in enumerate(tis):
        row = _phi_frame(_frame_scales(site, model.site_sparse, f), ti, model.xi) @ alpha_flat
        if out is None:
            out = np.empty((len(frames), len(row)))     # D = 3 or 6
        out[f] = row
    return out


def predict_timed(model: GapDipoleModel, frames: list[Atoms]) -> tuple[np.ndarray, float]:
    """predict() plus wall time per atom (µs/atom) of the full forward pass:
    neighbour lists, descriptors, geometry and kernel columns."""
    t0 = time.perf_counter(); P = predict(model, frames)
    return P, 1e6 * (time.perf_counter() - t0) / sum(len(a) for a in frames)


def production(cfg: GAPconfig, target: str) -> GAPconfig:
    """Pin cfg to a production model on bulk water: "dipole" or "pol" (χ labels). Both are
    SOAP site scalars on the one-hop bond basis plus the two-ended "bond" model at 6.5 Å, with
    the cosine² cutoff and species-pair columns. Every knob the fit
    reads is set here, so a working-tree default edit cannot leak in."""
    pol = {"dipole": False, "pol": True}[target]
    cfg.target_mode = 2 if pol else 1
    cfg.data_path = f"datasets/train_waterbulk{'_chi' if pol else ''}.xyz"
    cfg.test_data_path = f"datasets/test_waterbulk{'_chi' if pol else ''}.xyz"
    cfg.total_N, cfg.convert_dipole_to_eangstrom, cfg.dipole_units = None, False, "e*bohr"
    # one SOAP descriptor per atom
    cfg.rcut_hard, cfg.rcut_soft = (4.0, 3.5) if pol else (3.5, 3.0)
    cfg.alpha_max, cfg.l_max, cfg.compress_mode = 7, 7, "trivial"
    cfg.atom_sigma_r, cfg.atom_sigma_t = 0.5, 0.5
    cfg.atom_sigma_r_scaling, cfg.atom_sigma_t_scaling = 0.0, 0.0
    cfg.basis, cfg.scaling_mode, cfg.radial_enhancement = "poly3gauss", "polynomial", 0
    cfg.amplitude_scaling, cfg.central_weight = 1.0, 1.0
    # readout
    cfg.dipole_cutoff, cfg.dipole_species_pairs = "cosine2", "symmetric"
    cfg.dipole_channels = 6 if pol else 24
    cfg.gap_cross_channels = 2 if pol else 0
    cfg.gap_lambda_shear = 1.0
    # site models
    cfg.gap_site_models, cfg.gap_bond_rcut = ["soap", "bond"], 6.5
    cfg.gap_sparse_per_species = {"soap": 100, "bond": 500}
    cfg.gap_kernel_power, cfg.gap_delta_soap, cfg.gap_sparse_jitter = 2, 0.1, 1e-10
    cfg.gap_sparse_method = "cur"
    cfg.gap_model_delta = {"soap": 1.0, "bond": 1.0 if pol else 0.1}
    cfg.gap_sigma = 1e-3
    return cfg


if __name__ == "__main__":
    # CLI entry: `python gap_dipole.py dipole|pol` fits that production model, evaluates the
    # test set, writes the run record and the TurboGAP model files.
    import sys
    os.chdir(os.path.dirname(os.path.abspath(__file__)))  # datasets/, GAP/
    target = sys.argv[1] if len(sys.argv) > 1 else "dipole"
    from gap_io import save_gap_model
    save_gap_model(fit_gap_dipole(production(GAPconfig(), target)), f"GAP/gap_files/{target}.gap")
