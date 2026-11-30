"""Dataset loading and the one-hop bond basis for the GAP fits (NumPy only).

Bond vector convention: d_ij = r_j − r_i (centre → neighbour), as TurboGAP stores it."""
from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.io import read
from ase.neighborlist import neighbor_list


BOHR_TO_ANGSTROM = 0.529177210903
DEBYE_TO_EANGSTROM = 0.20819434


def _dipole_conversion_factor(dipole_units: str) -> float:
    """Factor converting dipole_units ("e*angstrom" | "e*bohr" | "debye") → e·Å."""
    try:
        return {"e*angstrom": 1.0, "e*bohr": BOHR_TO_ANGSTROM, "debye": DEBYE_TO_EANGSTROM}[dipole_units]
    except KeyError:
        raise ValueError(f"Unknown dipole_units: {dipole_units!r} "
                         f"(expected 'e*angstrom', 'e*bohr', or 'debye')") from None


def collect(cfg) -> tuple[list[Atoms], list[np.ndarray]]:
    """Load cfg.data_path, discover species, filter, drop bad data.

    Side effect: populates cfg.num_types and cfg.types.
    Returns (dataset, dataset_types_int) — Atoms list and parallel [N_i] int type indices.
    """
    dataset = read(cfg.data_path, index=":")
    dataset_types_int = []
    types = []

    for structure in dataset:
        structure_types_int = np.zeros_like(structure.numbers)

        for i in range(len(structure.numbers)):
            z = int(structure.numbers[i])  # cast np.int64 → Python int
            if z not in types:
                types.append(z)
            structure_types_int[i] = types.index(z)

        dataset_types_int.append(structure_types_int)

    cfg.num_types = len(types)
    cfg.types = types
    print("Number of species in raw dataset: " + str(cfg.num_types))
    print("Number of structures in raw dataset: " + str(len(dataset)))

    # Filter by species if configured
    if cfg.allowed_species is not None:
        dataset, dataset_types_int = filter_by_species(dataset, dataset_types_int, allowed_Z=cfg.allowed_species, mode=cfg.filter_mode)
        print("After species filter (" + cfg.filter_mode + "): " + str(len(dataset)) + " structures")

    # Recompute type list/indices after filtering. Coerce to Python int:
    # struct.numbers holds np.int64, which would later fail json.dumps in the run record.
    cfg.types = []
    for struct in dataset:
        for z in struct.numbers:
            zi = int(z)
            if zi not in cfg.types:
                cfg.types.append(zi)
    cfg.num_types = len(cfg.types)
    dataset_types_int = assign_type_indices(dataset, cfg.types)
    print("Species: " + str(cfg.types) + " (" + str(cfg.num_types) + " types)")

    # Filter bad data based on config flags
    dataset, dataset_types_int = filter_bad_data(dataset, dataset_types_int, cfg)

    # Per-type coverage: fraction of structures containing each type. Flags
    # under-represented species early (they regularise unstably).
    if dataset_types_int:
        from ase.data import chemical_symbols
        S = len(dataset_types_int)
        for t, z in enumerate(cfg.types):
            n_with_t = sum(1 for ts in dataset_types_int if (ts == t).any())
            sym = chemical_symbols[int(z)] if 0 <= int(z) < len(chemical_symbols) else "?"
            print(f"  Type {t} ({sym}, Z={int(z)}): present in {n_with_t/S:.1%} of structures")

    return dataset, dataset_types_int


def assign_type_indices(dataset: list[Atoms], types: list[int]) -> list[np.ndarray]:
    """Map atoms to indices into a known `types` list (no discovery) → list of [N_i] int arrays."""
    dataset_types_int = []
    for struct in dataset:
        structure_types_int = np.zeros_like(struct.numbers)
        for i, z in enumerate(struct.numbers):
            structure_types_int[i] = types.index(z)
        dataset_types_int.append(structure_types_int)
    return dataset_types_int


def _extract_target(structure: Atoms, target_key: str) -> np.ndarray:
    """Extract target tensor; flatten 9-component polarizability to 6 if needed.

    Trailing NaNs are stripped: a trailing space inside a quoted value (e.g.
    mu="... ") makes ASE's extxyz parser emit a spurious NaN at the end.
    """
    if target_key in structure.info:
        raw = np.asarray(structure.info[target_key], dtype=np.float32)
    elif structure.calc is not None and target_key in structure.calc.results:
        raw = np.asarray(structure.calc.results[target_key], dtype=np.float32)
    else:
        raise KeyError(f"'{target_key}' not found in structure.info or calc.results")
    # Strip trailing NaN artefacts produced by trailing whitespace in quoted values
    if raw.ndim == 1:
        n = raw.size
        while n > 0 and np.isnan(raw[n - 1]):
            n -= 1
        raw = raw[:n]
    if raw.size == 9:
        # Flattened 3x3 row-major -> unique [xx, yy, zz, xy, yz, zx]
        raw = raw[[0, 4, 8, 1, 5, 6]]
    return raw


def find_bad_data(dataset: list[Atoms], target_key: str) -> dict[str, list[int]]:
    """Structure indices with NaN positions / NaN targets / missing target key, by category."""
    nan_positions = []
    nan_targets = []
    missing_targets = []
    for i, structure in enumerate(dataset):
        if np.any(np.isnan(structure.positions)):
            nan_positions.append(i)
        try:
            target = _extract_target(structure, target_key)
        except KeyError:
            missing_targets.append(i)
            continue
        # size==0: an all-NaN target that the trailing-NaN strip emptied.
        if target.size == 0 or np.any(np.isnan(target)):
            nan_targets.append(i)
    return {'nan_positions': nan_positions,
            'nan_targets': nan_targets,
            'missing_targets': missing_targets}


def filter_bad_data(
    dataset: list[Atoms],
    dataset_types_int: list[np.ndarray],
    cfg,
) -> tuple[list[Atoms], list[np.ndarray]]:
    """Drop untrainable structures (NaN positions/targets, missing target key)."""
    target_key = _resolve_target_key(cfg)
    bad = find_bad_data(dataset, target_key)

    bad_indices: set[int] = set()
    for kind in ('nan_positions', 'nan_targets', 'missing_targets'):
        bad_indices.update(bad[kind])

    if bad_indices:
        dataset = [s for i, s in enumerate(dataset) if i not in bad_indices]
        dataset_types_int = [t for i, t in enumerate(dataset_types_int) if i not in bad_indices]
        print(
            f"[filter_bad_data] WARNING: dropped {len(bad_indices)} structures "
            f"(nan_targets={len(bad['nan_targets'])}, "
            f"nan_positions={len(bad['nan_positions'])}, "
            f"missing_targets={len(bad['missing_targets'])})"
        )

    return dataset, dataset_types_int


def _resolve_target_key(cfg) -> str:
    """cfg.target_key if set (labels like "mu"/"alpha"), else "dipole" / "pol"."""
    if cfg.target_key is not None:
        return cfg.target_key
    return {1: "dipole", 2: "pol"}[int(cfg.target_mode)]


def filter_by_species(dataset: list[Atoms], dataset_types_int: list[np.ndarray], allowed_Z: list[int | str], mode: str = "subset") -> tuple[list[Atoms], list[np.ndarray]]:
    """Keep structures whose species are a subset of (mode="subset") or exactly
    (mode="exact") allowed_Z (atomic numbers or symbols)."""
    from ase.data import atomic_numbers
    allowed = set(atomic_numbers[z] if isinstance(z, str) else z for z in allowed_Z)
    filtered_dataset = []
    filtered_types_int = []
    for struct, types_int in zip(dataset, dataset_types_int):
        species = set(struct.numbers)
        if mode == "exact":
            keep = species == allowed
        else:
            keep = species.issubset(allowed)
        if keep:
            filtered_dataset.append(struct)
            filtered_types_int.append(types_int)
    return filtered_dataset, filtered_types_int


def _neighbor_pairs(atoms: Atoms, rc: float):
    """(i, j, D) with D = r_j − r_i for pairs within rc (ASE neighbor_list("ijD")
    contract). Orthorhombic cells with periodic L ≥ 2·rc take a direct
    minimum-image path (ASE bins the whole box: ~100 ms per molecule in a
    100 Å vacuum cell); anything else falls back to ASE."""
    cell = np.asarray(atoms.cell.array, dtype=np.float64)
    pbc = np.asarray(atoms.pbc, dtype=bool)
    L = np.diag(cell)
    orthorhombic = np.allclose(cell, np.diag(L)) and np.all(L > 0)
    if not (orthorhombic and np.all(L[pbc] >= 2.0 * rc)):
        return neighbor_list("ijD", atoms, rc)
    pos = np.asarray(atoms.positions, dtype=np.float64)
    if len(pos) > 128:
        # Periodic k-d tree: O(N) instead of N² (12 → 1 ms at 648 atoms);
        # non-periodic axes get a huge box so nothing wraps.
        from scipy.spatial import cKDTree
        box = np.where(pbc, L, 1e6)
        wrapped = np.where(pbc, pos % L, pos - pos.min(0) + 1.0)
        p = cKDTree(wrapped, boxsize=box).query_pairs(rc, output_type="ndarray")
        i = np.concatenate([p[:, 0], p[:, 1]]); j = np.concatenate([p[:, 1], p[:, 0]])
        D = pos[j] - pos[i]
        for a in np.flatnonzero(pbc):
            D[:, a] -= L[a] * np.round(D[:, a] / L[a])
        return i, j, D
    D = pos[None, :, :] - pos[:, None, :]                       # [N, N, 3] r_j − r_i
    for a in np.flatnonzero(pbc):
        D[..., a] -= L[a] * np.round(D[..., a] / L[a])          # minimum image
    r2 = np.einsum('ijk,ijk->ij', D, D)
    np.fill_diagonal(r2, np.inf)                               # no self pair
    i, j = np.nonzero(r2 < rc * rc)
    return i, j, D[i, j]


def bond_geometry(d: np.ndarray, rank: int) -> np.ndarray:
    """Bond vectors [P, 3] → [P, D, G] from the UNIT vector û = d/|d|. rank 1: û (D=3,
    G=1). rank 2: Voigt [xx,yy,zz,xy,yz,zx], group 0 isotropic I, group 1 traceless
    ûû − I/3 (independent α⊥ / α∥−α⊥ coefficients per bond)."""
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    if rank == 1:
        return d[:, :, None]
    if rank == 2:
        x, y, z = d[:, 0], d[:, 1], d[:, 2]
        r2 = x * x + y * y + z * z
        iso = np.stack([r2, r2, r2, 0 * r2, 0 * r2, 0 * r2], axis=1)
        tr = np.stack([x * x, y * y, z * z, x * y, y * z, z * x], axis=1) - iso / 3.0
        return np.stack([iso, tr], axis=2)
    raise ValueError(f"bond rank must be 1 or 2, got {rank}")


def _radial_weights(r: np.ndarray, rc: float, C: int, cutoff: str) -> np.ndarray:
    """R_n(r)·f_c(r) → [P, C]: warped Chebyshev T_n(2(r/r_c − 1)² − 1) (NEP's warp) times
    "cosine" f_c = (1+cos(πr/r_c))/2 or "cosine2" (its square)."""
    if cutoff == "cosine2":
        fc = ((1.0 + np.cos(np.pi * r / rc)) / 2.0) ** 2
    elif cutoff == "cosine":
        fc = (1.0 + np.cos(np.pi * r / rc)) / 2.0
    else:
        raise ValueError(f"unknown dipole_cutoff {cutoff!r}")
    return np.polynomial.chebyshev.chebvander(2.0 * (r / rc - 1.0) ** 2 - 1.0, C - 1) * fc[:, None]


def _neighbor_dipole_V(atoms: Atoms, types_int: np.ndarray, rc: float, C: int, T: int,
                       cutoff: str, rank: int) -> np.ndarray:
    """Bond basis V_i[:, k, t'] = Σ_{j≠i, |d|<rc, t_j=t'} R_n(|d|)·g_group(û), k = group·C + n
    (groups/D per bond_geometry); image pairs with self-images dropped. float64
    accumulate → float32 [N, D, G·C, T]."""
    i, j, D = _neighbor_pairs(atoms, rc)
    keep = i != j                                  # drop self-image pairs
    i, j, d = i[keep], j[keep], D[keep].astype(np.float64)   # d = r_j − r_i (ase D)
    Rw = _radial_weights(np.linalg.norm(d, axis=1), rc, C, cutoff)
    g = bond_geometry(d, rank)                                # [P, D, G]
    P, D_, G_ = g.shape
    G = np.einsum("pdg,pn->pdgn", g, Rw).reshape(P, D_, G_ * C)
    N, Ck = len(atoms), G_ * C
    if P == 0:
        return np.zeros((N, D_, Ck, T), dtype=np.float32)
    # sparse matmul scatter-add (np.add.at ~10× slower on 30k pairs)
    from scipy.sparse import csr_matrix
    S = csr_matrix((np.ones(P), (i * T + np.asarray(types_int)[j], np.arange(P))), shape=(N * T, P))
    V = np.asarray(S @ G.reshape(P, -1)).reshape(N, T, D_, Ck)
    return V.transpose(0, 2, 3, 1).astype(np.float32)      # [N, D, G·C, T]


def _neighbor_dipole_guards(dataset: list[Atoms], targets: list,
                            cfg) -> None:
    """Warnings for dipole labels: readout r_c vs box height, net-charged frames, label
    gaps ≳ e·L (branch-inconsistent Berry phases). Warnings only: the bond basis is
    image-exact at any radius."""
    rc = float(cfg.rcut_hard)
    L_min = np.inf
    for k, s in enumerate(dataset):
        if s.pbc.any():
            # Face-to-face cell heights: 1/‖column k of inv(cell)‖.
            h = 1.0 / np.linalg.norm(np.linalg.inv(s.cell[:]), axis=0)
            L = float(h[s.pbc].min())
            L_min = min(L_min, L)
        q = s.arrays.get("charges", s.arrays.get("initial_charges"))
        if q is not None and abs(float(np.sum(q))) > 1e-6 * len(s):
            print(f"  WARNING: structure {k} has net charge "
                  f"{float(np.sum(q)):+.3g}; the origin-free neighbor "
                  f"readout cannot fit its label convention.")
    if np.isfinite(L_min):
        if rc >= L_min:
            print(f"  WARNING: readout r_c={rc} Å ≥ the smallest box height "
                  f"{L_min:.2f} Å, so every neighbour enters through several "
                  f"periodic images and the readout is effectively a lattice "
                  f"sum rather than a local one. Still EXACT: images are "
                  f"enumerated, not minimum-imaged, and the self-image terms "
                  f"the readout drops (i == j) cancel identically — for every "
                  f"lattice vector a in range there is −a, and R_n depends on "
                  f"|a| only. GPUMD keeps those terms because its descriptor "
                  f"is a scalar sum, where they do not cancel.")
    if np.isfinite(L_min) and len(targets) > 3:
        conv = getattr(cfg, "convert_dipole_to_eangstrom", True)
        quantum = (L_min if conv
                   else L_min / _dipole_conversion_factor(cfg.dipole_units))
        t = np.stack([np.asarray(x) for x in targets])       # [S, 3]
        if float(np.max(np.diff(np.sort(t, axis=0), axis=0))) > 0.6 * quantum:
            print("  WARNING: dipole labels show per-component gaps ≳ e·L — "
                  "possibly branch-inconsistent Berry-phase labels.")
