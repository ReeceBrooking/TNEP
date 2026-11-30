"""Body-order site-model descriptors and angular geometric kernels for the GAP
fit (gap_site_models). Numpy only. R_n = the readout's radial family on its cutoff.

Descriptors (invariant, unit rows; the kernel (q̂_i·q̂_m)^ξ never mixes body orders):
    2b  q_n^{t'}(i)        = Σ_{j∈t'} R_n(r_ij)
    3b  q_{nn'l}^{t't''}(i) = Σ_{j∈t'} Σ_{k∈t'', k≠j} R_n(r_ij) R_n'(r_ik) P_l(cos θ_jik)
Angular kernels of the 3b model (angle = invariant weight, tensor character from
the uncontracted bond vectors):
    α : W_i^{(ab,l)} = Σ_{j,k≠j} R_a(r_ij) R_b(r_ik) P_l(cos θ) [sym(d_ij d_ikᵀ)]_traceless
    μ : w_i^{(ab,l)} = Σ_{j,k≠j} R_a(r_ij) R_b(r_ik) P_l(cos θ) d_ij           (odd)
"""
from __future__ import annotations

import numpy as np
from ase import Atoms

import data as tnep_data
from gap_config import GAPconfig
from TNEPconfig import resolved_dipole_cutoff, resolved_dipole_rc


def pair_index(T: int) -> np.ndarray:
    """[T, T] symmetric packing t ≤ t′ → slot: (0,0)=0, (0,1)=1, … (same
    convention as TNEP._pair_idx "symmetric")."""
    idx = np.zeros((T, T), dtype=np.int64)
    p = 0
    for t in range(T):
        for t2 in range(t, T):
            idx[t, t2] = idx[t2, t] = p
            p += 1
    return idx


def pair_columns(cfg: GAPconfig) -> bool:
    """True when the neighbor-type axis becomes design columns (dipole_species_pairs
    not "off"/False) — THE one definition of T′ for descriptors, kernels and bond basis."""
    sp = cfg.dipole_species_pairs
    return not (sp == "off" or sp is False)


def legendre(cos: np.ndarray, lmax: int) -> np.ndarray:
    """P_0..P_lmax(cos) by recurrence → [..., lmax+1]."""
    P = [np.ones_like(cos), cos]
    for l in range(1, lmax):
        P.append(((2 * l + 1) * cos * P[l] - l * P[l - 1]) / (l + 1))
    return np.stack(P[:lmax + 1], axis=-1)


def _site_pairs(atoms: Atoms, cfg: GAPconfig, C: int, rc: float | None = None):
    """(i, j, d [P,3], R [P,C]) over image pairs within the readout cutoff (or rc), R = the
    readout's radial family for C channels (data._radial_weights)."""
    rc = resolved_dipole_rc(cfg) if rc is None else rc
    i, j, D = tnep_data._neighbor_pairs(atoms, rc)
    keep = i != j
    i, j, d = i[keep], j[keep], -D[keep].astype(np.float64)
    R = tnep_data._radial_weights(np.linalg.norm(d, axis=1), rc, C, str(cfg.dipole_radial),
                                  float(cfg.dipole_zeta), resolved_dipole_cutoff(cfg),
                                  float(cfg.dipole_gauss_sigma_scale))
    return i, j, d, R


def _normalise(q: np.ndarray) -> np.ndarray:
    """Unit rows; zero rows stay zero."""
    n = np.linalg.norm(q, axis=1, keepdims=True)
    return q / np.where(n > 0, n, 1.0)


def two_body_descriptor(atoms: Atoms, ti: np.ndarray, cfg: GAPconfig) -> np.ndarray:
    """[N, T·C] radial distribution per neighbour species, unit rows."""
    C, T = int(cfg.gap_site_channels), int(cfg.num_types)
    i, j, _, R = _site_pairs(atoms, cfg, C)
    q = np.zeros((len(atoms), T, C))
    np.add.at(q, (i, np.asarray(ti)[j]), R)
    return _normalise(q.reshape(len(atoms), -1))


def _triplets(i):
    """Ordered neighbour pairs (p, k), p ≠ k, of each centre: (order, P, K) indexing
    the pair list sorted by centre (i[order][P] non-decreasing)."""
    order = np.argsort(i, kind="stable"); i = i[order]
    starts = np.flatnonzero(np.r_[True, i[1:] != i[:-1]]); ends = np.r_[starts[1:], len(i)]
    P, K = [np.zeros(0, dtype=np.int64)], [np.zeros(0, dtype=np.int64)]   # keeps concatenate happy when there are no pairs
    for s, e in zip(starts, ends):
        idx = np.arange(s, e); pp, kk = np.meshgrid(idx, idx, indexing="ij")
        m = pp != kk; P.append(pp[m]); K.append(kk[m])
    return order, np.concatenate(P), np.concatenate(K)


def _angular_triplets(atoms: Atoms, cfg: GAPconfig, C: int, L: int, rc: float | None = None):
    """Site pairs → triplets → Legendre of the bond angle. Returns (i, j, d, R, P, K,
    Pl, starts, ends): pair list sorted by centre, triplet indices P/K into it,
    Pl = P_0..P_L(cos θ) [Q, L+1], centre segments [starts[c], ends[c]) of P/K
    (centres with < 2 neighbours have no segment)."""
    i, j, d, R = _site_pairs(atoms, cfg, C, rc)
    order, P, K = _triplets(i)
    i, j, d, R = i[order], j[order], d[order], R[order]
    r = np.linalg.norm(d, axis=1)
    cos = np.einsum("pd,pd->p", d[P], d[K]) / (r[P] * r[K])
    Pl = legendre(np.clip(cos, -1.0, 1.0), L)                           # [Q, L+1]
    if len(P) == 0:                                                       # no centre with ≥ 2 neighbours
        starts = ends = np.zeros(0, dtype=np.int64)
    else:
        ic = i[P]
        starts = np.flatnonzero(np.r_[True, ic[1:] != ic[:-1]]); ends = np.r_[starts[1:], len(P)]
    return i, j, d, R, P, K, Pl, starts, ends


def _species_resolved(R: np.ndarray, tj: np.ndarray, T: int, pair: bool) -> np.ndarray:
    """[P, C] → [P, K1] radial weights scattered to the partner-species column,
    k = (a, t′): K1 = C·T under pair columns, C (R unchanged) otherwise."""
    if not pair:
        return R
    Rp = np.zeros((len(R), R.shape[1], T)); Rp[np.arange(len(R)), :, tj] = R
    return Rp.reshape(len(R), -1)


def three_body_descriptor(atoms: Atoms, ti: np.ndarray, cfg: GAPconfig) -> np.ndarray:
    """[N, T(T+1)/2·C·C·(L+1)] angular power spectrum, unit rows."""
    C, L, T = int(cfg.gap_site_channels), int(cfg.gap_site_lmax), int(cfg.num_types)
    N, S = len(atoms), T * (T + 1) // 2
    i, j, d, R, P, K, Pl, starts, ends = _angular_triplets(atoms, cfg, C, L)
    Q = len(P)
    slot = pair_index(T)[np.asarray(ti)[j[P]], np.asarray(ti)[j[K]]]
    Pls = np.zeros((Q, S, L + 1)); Pls[np.arange(Q), slot] = Pl         # Legendre in its species slot
    Pls = Pls.reshape(Q, S * (L + 1))
    RR = (R[P][:, :, None] * R[K][:, None, :]).reshape(Q, C * C)
    q = np.zeros((N, C * C, S * (L + 1)))
    for s, e in zip(starts, ends):                                        # per-centre segmented reduction
        q[i[P[s]]] = RR[s:e].T @ Pls[s:e]
    q = q.reshape(N, C, C, S, L + 1).transpose(0, 3, 1, 2, 4)             # [N, S, C, C, L+1]
    # C×C block symmetric in (n, n'): redundant but harmless invariant columns
    return _normalise(q.reshape(N, -1))


def angular_cross_tensor(atoms: Atoms, ti: np.ndarray, cfg: GAPconfig) -> np.ndarray:
    """α kernel [N, 6, K_x]: Legendre-weighted traceless sym(d_j ⊗ d_k) over
    channel pairs a ≤ b (species-resolved under pair columns) and l ≤ gap_cross_lmax."""
    Cx, L, T = int(cfg.gap_cross_channels), int(cfg.gap_cross_lmax), int(cfg.num_types)
    pair = pair_columns(cfg)
    i, j, d, R, P, K, Pl, starts, ends = _angular_triplets(atoms, cfg, Cx, L)
    Rp = _species_resolved(R, np.asarray(ti)[j], T, pair)                 # [P, K1]
    au, bu = np.triu_indices(Rp.shape[1])
    Q, dP, dK = len(P), d[P], d[K]
    # Full d_ij d_ikᵀ on purpose (the û variant scored worse on the χ suite): keeps the r-weighting.
    S = 0.5 * (dP[:, :, None] * dK[:, None, :] + dK[:, :, None] * dP[:, None, :])          # [Q, 3, 3]
    tr = np.trace(S, axis1=1, axis2=2) / 3.0
    S[:, 0, 0] -= tr; S[:, 1, 1] -= tr; S[:, 2, 2] -= tr
    voigt = np.stack([S[:, 0, 0], S[:, 1, 1], S[:, 2, 2], S[:, 0, 1], S[:, 1, 2], S[:, 2, 0]], 1)
    w = 0.5 * (Rp[P][:, au] * Rp[K][:, bu] + Rp[P][:, bu] * Rp[K][:, au])    # [Q, K1(K1+1)/2] symmetric in a↔b
    wl = (w[:, :, None] * Pl[:, None, :]).reshape(Q, len(au) * (L + 1))   # [Q, K_x], column = c·(L+1) + l
    W = np.zeros((len(atoms), 6, wl.shape[1]))
    for s, e in zip(starts, ends):                                        # per-centre segmented reduction
        W[i[P[s]]] = voigt[s:e].T @ wl[s:e]
    return W


def angular_cross_vector(atoms: Atoms, ti: np.ndarray, cfg: GAPconfig) -> np.ndarray:
    """μ kernel [N, 3, K_x]: Σ R_a(r_ij) R_b(r_ik) P_l(cos θ) d_ij (odd), l ≥ 1
    (l = 0 collapses to the one-hop basis and is skipped)."""
    Cx, L, T = int(cfg.gap_cross_channels), int(cfg.gap_cross_lmax), int(cfg.num_types)
    pair = pair_columns(cfg)
    i, j, d, R, P, K, Pl, starts, ends = _angular_triplets(atoms, cfg, Cx, L)
    Pl = Pl[:, 1:]                                                        # drop l = 0
    Rp = _species_resolved(R, np.asarray(ti)[j], T, pair)
    Q, K1, dP = len(P), Rp.shape[1], d[P]
    w = (Rp[P][:, :, None] * Rp[K][:, None, :]).reshape(Q, K1 * K1)       # [Q, K1·K1] (a on j, b on k)
    wl = (w[:, :, None] * Pl[:, None, :]).reshape(Q, K1 * K1 * L)         # [Q, K_x], column = (a·K1 + b)·L + (l−1)
    out = np.zeros((len(atoms), 3, wl.shape[1]))
    for s, e in zip(starts, ends):                                        # per-centre segmented reduction
        out[i[P[s]]] = dP[s:e].T @ wl[s:e]
    return out


BOND_CHANNELS, BOND_LMAX = 4, 2     # bond descriptor resolution (the tested values)


class Rows:
    """Rows arr[idx] without materialising them (the SOAP vector of a bond's end atom)."""
    def __init__(self, arr, idx): self.arr, self.idx = arr, idx
    def __getitem__(self, sel): return self.arr[self.idx[sel]]


def bond_entities(atoms: Atoms, ti: np.ndarray, soap: np.ndarray, cfg: GAPconfig):
    """The "bond" site model: one entity per ordered pair (i, j) within gap_bond_rcut.
    Returns (descriptors, types [P], geometry [P, D, K]).

    descriptors = (b̂_ij, SOAP_i, SOAP_j): their kernels MULTIPLY (two-ended bond kernel)
        k(ij, m) = (b̂_ij·b̂_m)^ξ (q̂_i·q̂_m^i)^ξ (q̂_j·q̂_m^j)^ξ,
        b_ij[a, (b,t′), l] = R_a(r_ij) · Σ_{k≠j} R_b(r_ik) P_l(cos θ_jik)   (unit rows)
    types: centre species (× neighbour species under pair columns), one sparse set each.
    geometry: f_c(r_ij)·d_ij (dipole, K = 1); f_c·{I, û û − I/3} Voigt (polarisability, K = 2)."""
    rc, C, L, T = float(cfg.gap_bond_rcut), BOND_CHANNELS, BOND_LMAX, int(cfg.num_types)
    pair, ti = pair_columns(cfg), np.asarray(ti)
    i, j, d, R, P, K, Pl, _, _ = _angular_triplets(atoms, cfg, C, L, rc)
    w = (_species_resolved(R, ti[j], T, pair)[K][:, :, None] * Pl[:, None, :]).reshape(len(P), -1)
    A = np.zeros((len(i), w.shape[1]))
    if len(P):                                                            # P is sorted: segment sums per bond
        s = np.flatnonzero(np.r_[True, P[1:] != P[:-1]]); A[P[s]] = np.add.reduceat(w, s)
    b = _normalise((R[:, :, None] * A[:, None, :]).reshape(len(i), -1)).astype(np.float32)
    r = np.linalg.norm(d, axis=1); fc = ((1.0 + np.cos(np.pi * r / rc)) / 2.0) ** 2
    if int(cfg.target_mode) == 2:
        u = d / r[:, None]
        tl = np.stack([u[:, 0] ** 2 - 1 / 3, u[:, 1] ** 2 - 1 / 3, u[:, 2] ** 2 - 1 / 3,
                       u[:, 0] * u[:, 1], u[:, 1] * u[:, 2], u[:, 2] * u[:, 0]], 1)
        iso = np.broadcast_to(np.array([1.0, 1, 1, 0, 0, 0]), tl.shape)
        geo = fc[:, None, None] * np.stack([iso, tl], -1)
    else:
        geo = (fc[:, None] * d)[:, :, None]
    return (b, Rows(soap, i), Rows(soap, j)), ti[i] * (T if pair else 1) + (ti[j] if pair else 0), geo
