"""Tests for the GAP-mode dipole fit (gap_dipole.py)."""
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
import sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import contextlib
import json
from dataclasses import replace

import numpy as np
import pytest
from ase.io import read, write
from ase.neighborlist import neighbor_list

import data
import gap_dipole
from gap_config import GAPconfig

WATER_XYZ = os.path.join(ROOT, "datasets", "train_waterbulk.xyz")


def _cfg(**kw):
    """Small pinned config: every field the fit reads is set here, so a working-tree
    default edit cannot change the kernel under this suite."""
    cfg = GAPconfig()
    cfg.data_path = WATER_XYZ
    cfg.test_data_path = None
    cfg.target_mode = 1
    cfg.convert_dipole_to_eangstrom = False
    cfg.dipole_units = "e*bohr"
    cfg.seed = 7
    cfg.total_N = 6
    cfg.dipole_channels = 3
    cfg.dipole_cutoff = None                     # resolves to "cosine2"
    cfg.dipole_species_pairs = "ordered"
    cfg.alpha_max = 4
    cfg.l_max = 4
    cfg.compress_mode = "trivial"
    cfg.atom_sigma_r = 0.5
    cfg.atom_sigma_t = 0.5
    cfg.rcut_hard, cfg.rcut_soft = 3.5, 3.0
    cfg.gap_delta_soap = 1.0
    cfg.gap_sparse_per_species = 40
    cfg.gap_sparse_method = "cur"
    cfg.gap_kernel_power = 2
    cfg.gap_sigma = 1e-3
    cfg.gap_sparse_jitter = 1e-10
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def _radial(r, rc, C):
    """Hand-rolled warped Chebyshev × cosine² cutoff, [P, C] (C ≤ 3)."""
    x = 2.0 * (r / rc - 1.0) ** 2 - 1.0
    fc = ((1.0 + np.cos(np.pi * r / rc)) / 2.0) ** 2
    return np.stack([np.ones_like(x), x, 2 * x * x - 1], 1)[:, :C] * fc[:, None]


@contextlib.contextmanager
def _chdir(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    with _chdir(tmp_path_factory.mktemp("gap")):    # GAP/ record → tmp
        return gap_dipole.fit_gap_dipole(_cfg())


# ── identity: predict() vs hand-rolled per-atom loop (pair columns) ────────

def test_pair_identity(fitted):
    m = fitted
    at = read(WATER_XYZ, index="10")
    mu = gap_dipole.predict(m, [at])[0]
    ti = np.array([m.cfg.types.index(int(z)) for z in at.numbers])
    D = np.asarray(m.builder.build_descriptors(
        [at], calc_gradients=False)[0][0], dtype=np.float64)
    C, T, rc = 3, len(m.cfg.types), float(m.cfg.rcut_hard)
    i, j, Dv = neighbor_list("ijD", at, rc)
    keep = i != j
    i, j, d = i[keep], j[keep], Dv[keep].astype(np.float64)   # d = r_j − r_i
    r = np.linalg.norm(d, axis=1)
    R = _radial(r, rc, C)
    v = np.zeros((len(at), 3, C, T))                 # per-(n, t′) accumulation of R_n·û
    for p in range(len(i)):
        for n in range(C):
            v[i[p], :, n, ti[j[p]]] += R[p, n] * d[p] / r[p]
    mu_ref = np.zeros(3)
    for a in range(len(at)):
        t = ti[a]
        beta = m.alpha[t].reshape(-1, C * T)         # [M_t, K], k = n·T + t′
        for mm in range(beta.shape[0]):
            ker = float(D[a] @ m.sparse_desc[t][mm]) ** m.xi
            for n in range(C):
                for tp in range(T):
                    mu_ref += ker * beta[mm, n * T + tp] * v[a, :, n, tp]
    assert np.allclose(mu, mu_ref, atol=1e-6 * max(np.linalg.norm(mu), 1.0))


# ── exactness from a KNOWN α: μ = Φα* recovered at λ → 0 ───────────────────

@pytest.mark.parametrize("overrides", [{}, dict(dipole_species_pairs="off", dipole_cutoff="cosine")],
                         ids=["pairs", "no_pairs_cosine"])
def test_exact_recovery_known_alpha(tmp_path, overrides):
    frames = read(WATER_XYZ, index="0:6")
    for f in frames:
        f.calc = None                # else write() collides with info key
        f.info["dipole"] = np.zeros(3)
    p0 = str(tmp_path / "zeros.xyz")
    write(p0, frames)
    kw = dict(total_N=None, gap_sparse_per_species=8,
              gap_sigma=1e-7, **overrides)
    with _chdir(tmp_path):
        base = gap_dipole.fit_gap_dipole(_cfg(data_path=p0, **kw))
    rng = np.random.default_rng(0)
    star = replace(base, site_alpha={**base.site_alpha, "soap": [rng.normal(size=len(a)) for a in base.alpha]})
    mu_star = gap_dipole.predict(star, frames)      # μ = Φα* by construction
    for f, mu in zip(frames, mu_star):
        f.info["dipole"] = mu
    p1 = str(tmp_path / "synth.xyz")
    write(p1, frames)
    with _chdir(tmp_path):                          # same seed → same FPS/Φ
        refit = gap_dipole.fit_gap_dipole(_cfg(data_path=p1, **kw))
    assert np.allclose(gap_dipole.predict(refit, frames), mu_star,
                       atol=1e-8 * max(np.abs(mu_star).max(), 1.0))


# ── species-block isolation ────────────────────────────────────────────────

def test_species_block_isolation(fitted):
    m = fitted
    at = read(WATER_XYZ, index="3")
    tO, tH = m.cfg.types.index(8), m.cfg.types.index(1)
    alpha = list(m.alpha)
    alpha[tH] = np.zeros_like(alpha[tH])
    zero_h = replace(m, site_alpha={**m.site_alpha, "soap": alpha})
    Q = m.sparse_desc[tO].shape[1]
    sparse = list(m.sparse_desc)
    sparse[tH] = np.zeros((0, Q))
    a2 = list(alpha)
    a2[tH] = np.zeros(0)
    o_only = replace(m, site_sparse={**m.site_sparse, "soap": sparse},
                     site_alpha={**m.site_alpha, "soap": a2})
    mu_zero_h = gap_dipole.predict(zero_h, [at])
    assert np.allclose(mu_zero_h, gap_dipole.predict(o_only, [at]),
                       atol=1e-12)
    # and the H block actually contributed something to the full model
    assert not np.allclose(mu_zero_h, gap_dipole.predict(m, [at]), atol=1e-6)


# ── translation + rotation invariance ──────────────────────────────────────

def test_translation_invariance(fitted):
    at = read(WATER_XYZ, index="0")
    mu0 = gap_dipole.predict(fitted, [at])[0]
    at2 = at.copy()
    at2.positions = at2.positions + np.array([1.234, -2.517, 0.771])
    mu1 = gap_dipole.predict(fitted, [at2])[0]
    assert np.allclose(mu0, mu1, atol=1e-4 * max(np.linalg.norm(mu0), 1.0))


def test_rotation_covariance(fitted):
    at = read(WATER_XYZ, index="0")
    mu0 = gap_dipole.predict(fitted, [at])[0]
    a, b, c = 0.7, -0.4, 1.1
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0],
                   [0, 0, 1]])
    Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0],
                   [-np.sin(b), 0, np.cos(b)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(c), -np.sin(c)],
                   [0, np.sin(c), np.cos(c)]])
    R = Rz @ Ry @ Rx
    at2 = at.copy()
    at2.set_cell(at.cell[:] @ R.T, scale_atoms=False)
    at2.positions = at.positions @ R.T
    mu_rot = gap_dipole.predict(fitted, [at2])[0]
    assert np.allclose(mu_rot, R @ mu0,
                       atol=1e-3 * max(np.linalg.norm(mu0), 1.0))


# ── determinism: same cfg/seed ⇒ identical α ───────────────────────────────

def test_determinism(tmp_path):
    with _chdir(tmp_path):
        m1 = gap_dipole.fit_gap_dipole(_cfg())
        m2 = gap_dipole.fit_gap_dipole(_cfg())
    for a1, a2 in zip(m1.alpha, m2.alpha):
        assert np.array_equal(a1, a2)


# ── config validation ──────────────────────────────────────────────────────

@pytest.mark.parametrize("kw,msg", [
    (dict(dipole_channels=0), "dipole_channels"),
    (dict(target_mode=0), "target_mode"),
    (dict(gap_kernel_power=0), "gap_kernel_power"),
    (dict(gap_kernel_power=[2]), "gap_kernel_power"),
])
def test_validation_raises(kw, msg):
    cfg = _cfg(data_path="/nonexistent.xyz", **kw)  # raise happens FIRST
    with pytest.raises(ValueError, match=msg):
        gap_dipole.fit_gap_dipole(cfg)


@pytest.mark.parametrize("kw", [
    dict(dipole_species_pairs=False),               # legacy bool "off"
    dict(dipole_channels=4),
    dict(dipole_cutoff="cosine"),
    dict(dipole_species_pairs="symmetric"),
])
def test_validation_accepts(kw):
    gap_dipole._validate(_cfg(**kw))                # no raise


# ── run record ─────────────────────────────────────────────────────────────

def test_run_record(tmp_path):
    with _chdir(tmp_path):
        gap_dipole.fit_gap_dipole(_cfg(gap_sparse_per_species=10))
        records = os.listdir("GAP")
        assert len(records) == 1 and records[0].startswith("gap_M10_x2_")
        with open(os.path.join("GAP", records[0])) as fh:
            rec = json.load(fh)
    assert rec["config"]["gap_sigma"] == 1e-3 and rec["gap"]["sigma"] == 1e-3
    assert rec["gap"]["sparse_jitter"] == 1e-10
    assert rec["gap"]["sparse_per_species"] == 10
    assert set(rec["gap"]["M_per_species"]["soap"]) == {"8", "1"}
    assert rec["gap"]["cutoff"] == "cosine2"
    assert rec["gap"]["channels"] == 3
    assert rec["gap"]["pair_columns"] is True
    assert rec["gap"]["n_columns"] == 3 * 2 * sum(rec["gap"]["M_per_species"]["soap"].values())
    for key in ("train_rmse", "train_r2", "fit_seconds"):
        assert key in rec["metrics"]


def test_fit_is_gap_fit_sparse_gp(tmp_path):
    """The fit is gap_fit's estimator (gp_predict.F90 gpSparse_fit): the least
    squares solution of the augmented system
        [ Λ^-½·Φ ; chol(K_MM)ᵀ ⊗ I ]·α = [ Λ^-½·μ ; 0 ],
    i.e. min Σ((Φα − μ)/σ_obs)² + αᵀ·K_MM·α with σ_obs = gap_sigma·√N_atoms.
    Production solves the same minimiser in whitened coefficients through the
    dual; the augmented route lives here as the oracle."""
    with _chdir(tmp_path):
        model = gap_dipole.fit_gap_dipole(_cfg())
    cfg = model.cfg
    dataset = read(cfg.data_path, index=":")
    dataset = [dataset[k] for k in cfg.indices]
    tis = data.assign_type_indices(dataset, cfg.types)
    descs = gap_dipole._descriptors(model.builder, dataset)
    delta = float(cfg.gap_delta_soap)
    Phi = np.stack([gap_dipole._phi_frame(
        [(descs[f], model.sparse_desc, gap_dipole._v_atoms(dataset[f], tis[f], cfg), delta)],
        tis[f], model.xi) for f in range(len(dataset))])
    Phi_flat = Phi.reshape(-1, Phi.shape[-1])
    mu = gap_dipole._targets(dataset, cfg)
    K = Phi.shape[-1] // sum(len(sd) for sd in model.sparse_desc)       # readout columns per sparse point
    w = np.repeat(1.0 / (cfg.gap_sigma * np.sqrt([len(a) for a in dataset])), 3)
    pen = []
    for Dm in model.sparse_desc:                                        # one block per species (one ξ)
        Kmm = delta ** 2 * (Dm @ Dm.T) ** model.xi + cfg.gap_sparse_jitter * np.eye(len(Dm))
        pen.append(np.kron(np.linalg.cholesky(Kmm).T, np.eye(K)))
    n_cols = Phi_flat.shape[1]
    R = np.zeros((n_cols, n_cols)); o = 0
    for blk in pen:
        R[o:o + len(blk), o:o + len(blk)] = blk; o += len(blk)
    A = np.vstack([Phi_flat * w[:, None], R])
    b = np.concatenate([mu.reshape(-1) * w, np.zeros(n_cols)])
    alpha_aug = np.linalg.lstsq(A, b, rcond=None)[0]
    alpha_fit = np.concatenate(model.alpha)
    pred_aug = (Phi_flat @ alpha_aug).reshape(-1, 3)
    pred_fit = (Phi_flat @ alpha_fit).reshape(-1, 3)
    assert np.allclose(pred_aug, pred_fit, rtol=1e-5, atol=1e-7 * np.abs(pred_fit).max())
    # and the penalised objective agrees (the coefficients are the same minimiser)
    obj = lambda a: np.sum(((Phi_flat @ a - mu.reshape(-1)) * w) ** 2) + np.sum((R @ a) ** 2)
    assert obj(alpha_fit) == pytest.approx(obj(alpha_aug), rel=1e-6)


# ── polarisability (target_mode=2): rank-2 kernel, 6 Voigt rows per frame ──

def test_pol_exact_recovery_known_alpha(tmp_path):
    frames = read(WATER_XYZ, index="0:6")
    for f in frames:
        f.calc = None
    kw = dict(total_N=None, gap_sparse_per_species=8, gap_sigma=1e-7,
              target_mode=2, dipole_species_pairs="symmetric")
    p0 = str(tmp_path / "pol0.xyz")
    write(p0, frames)
    with _chdir(tmp_path):
        base = gap_dipole.fit_gap_dipole(_cfg(data_path=p0, **kw))
    rng = np.random.default_rng(0)
    star = replace(base, site_alpha={**base.site_alpha, "soap": [rng.normal(size=len(a)) for a in base.alpha]})
    a_star = gap_dipole.predict(star, frames)          # α = Φα* by construction
    assert a_star.shape == (6, 6)
    for f, a in zip(frames, a_star):
        f.info["pol"] = a
    p1 = str(tmp_path / "pol_synth.xyz")
    write(p1, frames)
    with _chdir(tmp_path):
        refit = gap_dipole.fit_gap_dipole(_cfg(data_path=p1, **kw))
    assert np.allclose(gap_dipole.predict(refit, frames), a_star,
                       atol=1e-8 * max(np.abs(a_star).max(), 1.0))
    # The design rows ARE the model's rank-2 kernel: Σ_i s_i W_i with
    # W_i = Σ_j R_n {I, ûû − I/3} — check one frame against a hand-rolled sum.
    at = frames[2]
    ti = np.array([refit.cfg.types.index(int(z)) for z in at.numbers])
    D = np.asarray(refit.builder.build_descriptors([at], calc_gradients=False)[0][0])
    rc, C = float(refit.cfg.rcut_hard), 3
    i, j, Dv = neighbor_list("ijD", at, rc)
    keep = i != j
    i, j, d = i[keep], j[keep], Dv[keep].astype(np.float64)
    r = np.linalg.norm(d, axis=1)
    R = _radial(r, rc, C)                                # [P, 3]
    u = d / r[:, None]
    voigt = np.stack([u[:, 0] ** 2, u[:, 1] ** 2, u[:, 2] ** 2, u[:, 0] * u[:, 1], u[:, 1] * u[:, 2], u[:, 2] * u[:, 0]], 1)
    iso = np.stack([np.ones_like(r)] * 3 + [0 * r] * 3, 1)
    geom = np.stack([iso, voigt - iso / 3.0], 2)         # [P, 6, 2] iso | traceless
    W = np.zeros((len(at), 6, 2 * C, 2))                 # [N, 6, 2C, T'] group-major
    np.add.at(W, (i, slice(None), slice(None), ti[j]),
              np.einsum("pdg,pn->pdgn", geom, R).reshape(len(r), 6, 2 * C))
    a_ref = np.zeros(6)
    for n in range(len(at)):
        k = (D[n] @ refit.sparse_desc[ti[n]].T) ** refit.xi         # [M]
        s = (refit.alpha[ti[n]].reshape(len(k), -1) * k[:, None]).sum(0)  # [2C·T']
        a_ref += W[n].reshape(6, -1) @ s
    assert np.allclose(gap_dipole.predict(refit, [at])[0], a_ref,
                       atol=1e-6 * max(np.abs(a_ref).max(), 1.0))


# ── polarisability kernel groups: cross sym(v⊗v) group, group δ, λ_shear ───

POL_KW = dict(target_mode=2, dipole_species_pairs="symmetric")


def test_pol_cross_group_identity_and_column_count(tmp_path):
    """_cross_group == hand-rolled sym(v^a⊗v^b) − tr/3 over channel pairs of the
    species-resolved unit-vector kernel; the design gains K₁(K₁+1)/2 columns per
    sparse point and the fit runs end to end with λ_shear set."""
    at = read(WATER_XYZ, index="4")
    cfg = _cfg(**POL_KW, gap_cross_channels=2, gap_lambda_shear=2.0)
    cfg.types, cfg.num_types = [8, 1], 2    # collect() normally sets these
    ti = np.array([cfg.types.index(int(z)) for z in at.numbers])
    X = gap_dipole._cross_group(gap_dipole._cross_vectors(at, ti, cfg))   # [N, 6, K_x]
    rc, Cx, T = float(cfg.rcut_hard), 2, 2
    i, j, Dv = neighbor_list("ijD", at, rc)
    keep = i != j
    i, j, d = i[keep], j[keep], Dv[keep].astype(np.float64)
    r = np.linalg.norm(d, axis=1)
    R = _radial(r, rc, Cx)                                            # [P, C_x]
    v = np.zeros((len(at), 3, Cx, T))
    np.add.at(v, (i, slice(None), slice(None), ti[j]), (d / r[:, None])[:, :, None] * R[:, None, :])   # [P, 3, C_x]
    v = v.reshape(len(at), 3, Cx * T)                                 # k = (a, t′), C-major
    K1 = Cx * T
    ref = []
    for a in range(K1):
        for b in range(a, K1):
            S = 0.5 * (np.einsum("ni,nj->nij", v[:, :, a], v[:, :, b])
                       + np.einsum("ni,nj->nij", v[:, :, b], v[:, :, a]))
            tr = np.trace(S, axis1=1, axis2=2) / 3
            ref.append(np.stack([S[:, 0, 0] - tr, S[:, 1, 1] - tr, S[:, 2, 2] - tr,
                                 S[:, 0, 1], S[:, 1, 2], S[:, 2, 0]], 1))
    ref = np.stack(ref, 2)
    assert X.shape == (len(at), 6, K1 * (K1 + 1) // 2)
    assert np.allclose(X, ref, atol=2e-5 * np.abs(ref).max())      # V is staged in float32
    assert np.allclose(X[:, :3].sum(1), 0.0, atol=2e-5 * np.abs(ref).max())   # traceless
    # The two bond groups come first, the cross group rides behind them.
    vfull = gap_dipole._v_atoms(at, ti, cfg)
    cfg0 = _cfg(**POL_KW); cfg0.types, cfg0.num_types = [8, 1], 2
    base = gap_dipole._v_atoms(at, ti, cfg0)
    assert vfull.shape[2] == gap_dipole._n_vcols(cfg) == 2 * 3 * T + K1 * (K1 + 1) // 2
    assert np.allclose(vfull[:, :, :12], base)
    assert np.allclose(vfull[:, :, 12:], X)
    with _chdir(tmp_path):
        m = gap_dipole.fit_gap_dipole(_cfg(**POL_KW, gap_cross_channels=2,
                                           gap_lambda_shear=2.0, gap_sparse_per_species=6))
        rec = json.load(open(sorted(__import__("glob").glob("GAP/*.json"))[-1]))
    assert rec["gap"]["cross_channels"] == 2 and rec["gap"]["lambda_shear"] == 2.0
    assert rec["gap"]["n_columns"] == 2 * 6 * gap_dipole._n_vcols(cfg)
    assert gap_dipole.predict(m, [at]).shape == (1, 6)


@pytest.mark.parametrize("kw,msg", [
    (dict(target_mode=1, gap_cross_channels=-1), "gap_cross_channels"),
    (dict(target_mode=2, gap_lambda_shear=0.0), "gap_lambda_shear"),
])
def test_pol_group_validation_raises(kw, msg):
    with pytest.raises(ValueError, match=msg):
        gap_dipole._validate(_cfg(**kw))


# ── site models (gap_site_models) ───────────────────────────────────────────

def test_site_models_validated():
    assert GAPconfig.gap_site_models == ["soap"]
    with pytest.raises(ValueError, match="gap_site_models"):
        gap_dipole._validate(_cfg(gap_site_models=["soap", "4b"]))
    with pytest.raises(ValueError, match="gap_site_models"):
        gap_dipole._validate(_cfg(gap_site_models=[]))
    with pytest.raises(ValueError, match="gap_site_models"):
        gap_dipole._validate(_cfg(gap_site_models=["soap", "soap"]))
    with pytest.raises(ValueError, match="gap_model_delta"):
        gap_dipole._validate(_cfg(gap_site_models=["soap", "2b"], gap_model_delta={"soap": 1.0}))
    with pytest.raises(ValueError, match="gap_cross_lmax"):
        gap_dipole._validate(_cfg(gap_site_models=["3b"], gap_cross_lmax=-1))
    with pytest.raises(ValueError, match="gap_cross_channels"):
        gap_dipole._validate(_cfg(gap_site_models=["3b"]))
    gap_dipole._validate(_cfg(gap_site_models=["soap", "2b", "3b", "bond"], gap_cross_channels=2,
                              gap_model_delta={"soap": 1.0, "2b": 0.5, "3b": 0.1, "bond": 0.3}))


def test_phi_frame_accepts_per_scale_geometry_and_widths():
    """Scales may carry their own v (different K) and δ; the prior factors and
    whitening follow each block's width. Two scales with identical inputs must
    reproduce the single-scale columns twice."""
    import gap_dipole
    rng = np.random.default_rng(0)
    N, Q = 12, 5
    D = rng.normal(size=(N, Q)); D /= np.linalg.norm(D, axis=1, keepdims=True)
    ti = np.array([0, 1] * 6); sparse = [D[ti == 0][:3], D[ti == 1][:3]]
    v3 = rng.normal(size=(N, 3, 4)); v7 = rng.normal(size=(N, 3, 7))
    one = gap_dipole._phi_frame([(D, sparse, v3, 1.0)], ti, (2,))
    two = gap_dipole._phi_frame([(D, sparse, v3, 1.0), (D, sparse, v3, 1.0)], ti, (2,))
    assert two.shape[1] == 2 * one.shape[1] and np.allclose(two[:, :one.shape[1]], one)
    assert np.allclose(two[:, one.shape[1]:], one)
    none = gap_dipole._phi_frame([(D, sparse, v3, 1.0)], np.zeros(N, int), (2,))      # a frame without species 1
    assert none.shape == one.shape and not none[:, one.shape[1] // 2:].any()
    mixed = gap_dipole._phi_frame([(D, sparse, v3, 1.0), (D, sparse, v7, 0.5)], ti, (2,))
    assert mixed.shape[1] == 6 * 4 + 6 * 7
    mixed1 = gap_dipole._phi_frame([(D, sparse, v3, 1.0), (D, sparse, v7, 1.0)], ti, (2,))
    assert np.allclose(mixed[:, 6 * 4:], 0.25 * mixed1[:, 6 * 4:])     # δ² on the v7 block only
    cfg = _cfg(); cfg.types, cfg.num_types = [8, 1], 2
    factors = gap_dipole._prior_factors(cfg, [(sparse, 1.0, 4), (sparse, 0.5, 7)], (2,))
    assert [n for n, _ in factors] == [12, 12, 21, 21]
    X = rng.normal(size=(5, mixed.shape[1]))
    Xw = gap_dipole._whiten(X, factors, False)                     # Φ → Φ·(L⁻ᵀ ⊗ I) per block
    back, off = np.empty_like(X), 0
    for n, L in factors:                                           # un-whiten by hand: ·(Lᵀ ⊗ I)
        M = len(L); k = n // M
        back[:, off:off + n] = np.einsum("rmk,mn->rnk", Xw[:, off:off + n].reshape(5, M, k), L.T).reshape(5, n)
        off += n
    assert np.allclose(back, X)
    beta = rng.normal(size=mixed.shape[1]); alpha = gap_dipole._whiten(beta[None], factors, True)[0]
    off = 0
    for n, L in factors:                                           # transpose branch: α = L⁻ᵀβ per block
        M = len(L); k = n // M
        assert np.allclose(alpha[off:off + n], np.linalg.solve(L.T, beta[off:off + n].reshape(M, k)).reshape(n))
        off += n


# ── summed site models (soap / 2b / 3b) ─────────────────────────────────────

POL_SITE = dict(target_mode=2, dipole_species_pairs="symmetric",
                gap_site_channels=3, gap_site_lmax=1, gap_cross_channels=2, gap_cross_lmax=1)


def test_site_models_column_count_and_exact_recovery(tmp_path):
    """soap+2b+3b: SOAP and 2b models read out through the bond basis (K_b
    columns each), 3b through its angular kernel (K_x columns); a known α*
    is recovered exactly from synthetic labels."""
    frames = read(WATER_XYZ, index="0:6")
    for f in frames:
        f.calc = None
    p0 = str(tmp_path / "pol0.xyz"); write(p0, frames)
    kw = dict(POL_SITE, total_N=None, gap_sparse_per_species=6, gap_sigma=1e-7,
              gap_site_models=["soap", "2b", "3b"],
              gap_model_delta={"soap": 1.0, "2b": 0.7, "3b": 0.3})
    with _chdir(tmp_path):
        base = gap_dipole.fit_gap_dipole(_cfg(data_path=p0, **kw))
    T, C, Cx, L = 2, 3, 2, 1
    K_b = 2 * C * T + (Cx * T) * (Cx * T + 1) // 2        # two bond groups + cross group (gap_cross_channels)
    K_x = (Cx * T) * (Cx * T + 1) // 2 * (L + 1)          # angular kernel channels of the 3b model
    assert [a.size for a in base.site_alpha["soap"]] == [6 * K_b] * T
    assert [a.size for a in base.site_alpha["2b"]] == [6 * K_b] * T
    assert [a.size for a in base.site_alpha["3b"]] == [6 * K_x] * T
    rng = np.random.default_rng(0)
    star = replace(base, site_alpha={m: [rng.normal(size=a.size) for a in al]
                                     for m, al in base.site_alpha.items()})
    a_star = gap_dipole.predict(star, frames)
    for f, a in zip(frames, a_star): f.info["pol"] = a
    p1 = str(tmp_path / "pol1.xyz"); write(p1, frames)
    with _chdir(tmp_path):
        refit = gap_dipole.fit_gap_dipole(_cfg(data_path=p1, **kw))
    assert np.allclose(gap_dipole.predict(refit, frames), a_star,
                       atol=1e-8 * max(np.abs(a_star).max(), 1.0))


def test_site_models_3b_alone_dipole_runs_and_record(tmp_path):
    with _chdir(tmp_path):
        m = gap_dipole.fit_gap_dipole(_cfg(gap_site_models=["3b"],
                                           gap_cross_channels=2, gap_cross_lmax=2,
                                           gap_sparse_per_species=6))
        rec = json.load(open(sorted(__import__("glob").glob("GAP/*.json"))[-1]))
    assert rec["gap"]["site_models"] == ["3b"] and set(m.site_alpha) == {"3b"}
    assert gap_dipole.predict(m, [read(WATER_XYZ, index="3")]).shape == (1, 3)
    P, us = gap_dipole.predict_timed(m, [read(WATER_XYZ, index="3")])
    assert np.array_equal(P, gap_dipole.predict(m, [read(WATER_XYZ, index="3")]))
    assert isinstance(us, float) and us > 0


@pytest.mark.parametrize("kw", [
    dict(dipole_species_pairs="off"),
    dict(gap_site_models=["soap", "2b"], gap_model_delta={"soap": 1.0, "2b": 0.1}),
    dict(**POL_KW, gap_site_models=["3b", "soap"], gap_cross_channels=2, gap_sparse_per_species=6),
], ids=["soap", "soap+2b", "pol-3b+soap"])
def test_gap_model_text_roundtrip(tmp_path, kw):
    """gap_io.save_gap_model → load_gap_model reproduces predict, and the files
    follow the TurboGAP layout (sparseX one value per line, K alphas per line)."""
    from gap_io import load_gap_model, save_gap_model
    with _chdir(tmp_path):
        m = gap_dipole.fit_gap_dipole(_cfg(**kw))
        save_gap_model(m, "run/gap_files/w.gap")
    frames = read(WATER_XYZ, index="3:5")
    m2 = load_gap_model(str(tmp_path / "run/gap_files/w.gap"))
    np.testing.assert_allclose(gap_dipole.predict(m2, frames), gap_dipole.predict(m, frames),
                               rtol=1e-9, atol=1e-12)
    assert m2.cfg.gap_site_models == m.cfg.gap_site_models
    name = m.cfg.gap_site_models[0]
    Dm, a = m.site_sparse[name][0], m.site_alpha[name][0]
    gf = tmp_path / "run/gap_files"
    assert len(open(gf / f"w_sparseX_{name}_O.dat").read().split("\n")) - 1 == Dm.size
    assert np.loadtxt(gf / f"w_alphas_{name}_O.dat", ndmin=2).shape == (len(Dm), a.size // len(Dm))


def test_bond_site_model_fit_predict_save_load(tmp_path, monkeypatch):
    """Two-ended bond model: predict reproduces the fit's own Φα, one α block per bond type
    (centre × neighbour species under pair columns), and the .gap files round-trip."""
    from gap_io import save_gap_model, load_gap_model
    monkeypatch.chdir(tmp_path)
    for mode, K in ((1, 1), (2, 2)):
        cfg = _cfg(target_mode=mode, gap_site_models=["soap", "bond"], gap_bond_rcut=4.5,
                   gap_sparse_per_species={"soap": 5, "bond": 7}, gap_sigma=1e-2)
        m = gap_dipole.fit_gap_dipole(cfg)
        T = cfg.num_types
        assert [a.size for a in m.site_alpha["bond"]] == [7 * K] * (T * T)
        frames = read(WATER_XYZ, index=":")
        frames = [frames[k] for k in cfg.indices]
        P = gap_dipole.predict(m, frames)
        assert np.allclose(P, m.train_pred, atol=1e-8)
        save_gap_model(m, str(tmp_path / f"g{mode}" / "gap_files" / "m.gap"))
        m2 = load_gap_model(str(tmp_path / f"g{mode}" / "gap_files" / "m.gap"))
        assert np.allclose(gap_dipole.predict(m2, frames), P, atol=1e-6 * np.abs(P).max())


def test_sparse_selection(tmp_path):
    """CUR picks M distinct rows (all of them when there are fewer than M); the fit runs
    with either method."""
    rng = np.random.default_rng(0)
    D = rng.normal(size=(200, 6)); D /= np.linalg.norm(D, axis=1, keepdims=True)
    idx = gap_dipole._cur(D, 5, np.random.default_rng(1))
    assert len(idx) == len(set(idx)) == 5
    assert len(gap_dipole._cur(D[:3], 5, np.random.default_rng(1))) == 3          # fewer rows than M
    with _chdir(tmp_path):
        for method in ("cur", "fps"):
            m = gap_dipole.fit_gap_dipole(_cfg(gap_sparse_method=method, gap_sparse_per_species=10))
            assert [len(s) for s in m.sparse_desc] == [10, 10]
    with pytest.raises(ValueError, match="gap_sparse_method"):
        gap_dipole._validate(_cfg(gap_sparse_method="random"))


def test_soap_does_not_depend_on_the_descriptor_built_before_it():
    """soap_turbo keeps its radial basis between calls and rebuilds it only when n_max
    changes; DescriptorBuilder forces the rebuild when the setting changes. Without it
    the rcut 4.0 vectors built right after rcut 3.5 use the rcut 3.5 basis."""
    from DescriptorBuilder import make_descriptor_builder
    at = [read(WATER_XYZ, index="0")]

    def soap(rcut, alpha_max=4):
        cfg = _cfg(); cfg.types, cfg.num_types = [8, 1], 2
        cfg.rcut_hard, cfg.rcut_soft, cfg.alpha_max = rcut, rcut - 0.5, alpha_max
        return make_descriptor_builder(cfg).build_descriptors_flat(at, calc_gradients=False)[0][0]

    soap(3.5)
    after_other_rcut = soap(4.0)
    soap(4.0, alpha_max=5)                       # another n_max: soap_turbo itself rebuilds
    np.testing.assert_allclose(after_other_rcut, soap(4.0), atol=1e-7)
