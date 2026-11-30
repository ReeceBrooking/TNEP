"""GAPconfig: configuration of the sparse-kernel (GAP) dipole / polarisability fit
(gap_dipole.py), and the readout rules derived from it."""
from __future__ import annotations

import numpy as np


class GAPconfig:
    """Hyperparameters and runtime state for a GAP fit. The runtime-state fields
    (num_types, types, indices) are filled by data.collect during fit_gap_dipole."""

    # ── 1. Dataset & targets ──

    # --- dataset & split -----------------------------------------------
    data_path: str = "datasets/train_waterbulk.xyz"
    # Test dataset evaluated after the fit (None = no test evaluation)
    test_data_path: str | None = "datasets/test_waterbulk.xyz"
    # Keep only structures whose species are in this list (None = no filter; ints or symbols)
    allowed_species: list[int | str] | None = None
    # Species filter mode: "subset" = keep structures with only allowed species,
    # "exact" = keep structures containing exactly all allowed species
    filter_mode: str = "subset"
    # None : uses entire dataset, int : defines maximum structures to use in training
    total_N: int | None = None
    # Seed for randomisation (dataset shuffle, FPS, centre selection)
    seed: int | None = 928375439201

    # --- target type, units, conversions -------------------------------
    # 1 : Dipole, 2 : Polarizability
    target_mode: int = 1
    # Override the info/results key used to read targets from ASE structures.
    # None = use the default for target_mode ("dipole", "pol").
    # Set to a custom string to support non-standard dataset labels (e.g. "mu", "alpha").
    target_key: str | None = None
    # Native units of dipole targets in the dataset: "e*angstrom" (e·Å),
    # "e*bohr" (e·a₀, × 0.5292 → e·Å), "debye" (× 0.2082 → e·Å). Sets the
    # e·Å conversion factor and the plot/stats unit label.
    dipole_units: str = "e*bohr"
    # True = convert dipole targets to e·Å on load; False = train/plot in
    # dataset native units (for RMSE comparable with e·a₀ / Debye references).
    convert_dipole_to_eangstrom: bool = False

    # ── 2. Readout: the one-hop bond basis ──
    # v_i[k=(n, t')] = Σ_{j∈t'} R_n(r_ij)·g(û_ij), unit bond vector û, radial family
    # R_n = warped Chebyshev T_n(2(r/r_c − 1)² − 1) × f_c, readout cutoff r_c = rcut_hard.
    # Radial channels C (n = 0..C−1). Models must be re-fitted if C changes.
    dipole_channels: int = 20
    # Cutoff f_c of the neighbour readout: "cosine2" = ((1+cos(πr/r_c))/2)² (C³ at
    # r_c), "cosine" = (1+cos(πr/r_c))/2 (plain NEP, C¹). None = "cosine2".
    dipole_cutoff: str | None = "cosine2"
    # Species-pair table: "off" = c ≡ 1; anything else keeps the neighbour-type
    # axis of V as design columns (one coefficient per neighbour species).
    dipole_species_pairs: str = "symmetric"

    # --- GAP-mode dipole fit (gap_dipole.py) -----------------------------
    # FPS-selected sparse environments per species for the kernel basis.
    gap_sparse_per_species: int = 40
    # How the sparse points are picked from the training environments:
    #   "cur" : CUR leverage selection on the descriptor matrix, as QUIP's cur_points
    #   "fps" : greedy farthest-point sampling (max-min distance between unit descriptors)
    gap_sparse_method: str = "cur"
    # Power ξ of the normalised SOAP kernel (D̂_i·D̂_m)^ξ (int ≥ 1).
    gap_kernel_power: int = 2
    # Site-function amplitude δ, exactly gap_fit's `delta`: δ² on the design columns
    # AND on the K_MM prior (prior variance of the site function); gap_model_delta
    # scales it per site model.
    gap_delta_soap: float = 0.1
    # --- polarisability (target_mode=2) kernel groups ----------------------
    # Off-diagonal observation weight (GPUMD lambda_shear): xy, yz, zx rows fitted
    # with σ_obs / gap_lambda_shear.
    gap_lambda_shear: float = 1.0
    # Polarisability cross (two-neighbour) kernel group: C_x radial channels of
    # v_i^a = Σ_j R_a(r_ij)·û_ij (species-resolved under pair columns), columns traceless
    # sym(v^a ⊗ v^b), a ≤ b (the bond-angle anisotropy). 0 = off. Also the channel count
    # of the 3b model's angular kernel.
    gap_cross_channels: int = 0
    # --- site models (GAP only): a kernel per body order, summed ------------
    # Each s_i = Σ_m α_m (q̂_i·q̂_m)^ξ on ITS OWN descriptor, FPS set and K_MM prior
    # (never mixed): "soap"; "2b" = radial distribution Σ_{j∈t'} R_n(r_ij); "3b" =
    # angular power spectrum Σ R_n(r_ij) R_n'(r_ik) P_l(cos θ_jik) (gap_models.py).
    # soap/2b read out through the bond basis, 3b through its own
    # angular kernel (gap_cross_lmax) — the only way 3b keeps an uncontracted bond vector.
    gap_site_models: list[str] = ["soap"]
    # Relative amplitude δ per site model (× gap_delta_soap); keys must cover gap_site_models.
    gap_model_delta: dict = {"soap": 1.0, "2b": 1.0, "3b": 1.0, "bond": 1.0}
    # "bond" site model (gap_models.bond_entities): one kernel entity per ordered pair
    # within gap_bond_rcut, kernel = bond descriptor × SOAP_i × SOAP_j (two-ended),
    # geometry f_c(r)·d_ij (dipole) or f_c·{I, ûû − I/3} (polarisability). Long cutoff
    # (5.5–6.5 Å) at ~500 sparse points per species pair.
    gap_bond_rcut: float = 6.5
    # Radial channels C and Legendre order L of the 2b/3b DESCRIPTORS (the
    # readout channels stay dipole_channels). Width: 2b T·C, 3b T(T+1)/2·C²·(L+1).
    gap_site_channels: int = 6
    gap_site_lmax: int = 2
    # Legendre order L of the 3b angular kernel: channels (a ≤ b, l), l = 1..L for μ,
    # 0..L for α (the α l = 0 member is sym(v⊗v) without its j = k term).
    gap_cross_lmax: int = 1
    # gap_fit regularisation: expected ABSOLUTE error of a dipole component per √atom
    # (σ_obs = gap_sigma·√N_atoms; gap_fit default_sigma with sigma_per_atom=T).
    # gap_sparse_jitter is added to K_MM before factorising (gap_fit default 1e-10).
    gap_sigma: float = 1e-8
    gap_sparse_jitter: float = 1e-10

    # ── 3. Descriptor (SOAP-turbo, through quippy) ──

    # --- geometric parameters ------------------------------------------
    l_max: int = 8
    alpha_max: int = 8
    rcut_hard: float = 4.0
    rcut_soft: float = 3.5
    basis: str = "poly3gauss"
    scaling_mode: str = "polynomial"
    radial_enhancement: int = 0
    # "trivial" : soap_turbo's compression
    # "none"    : uncompressed power spectrum, N(N+1)/2·(l_max+1), N = num_types·alpha_max
    #             (TurboGAP's default). The keyword is OMITTED from the descriptor
    #             string: get_compress_indices rejects "none" (soap_turbo_compress.f90:292).
    # "linear"  : quippy's linear compression, dim = 2·num_types·(l_max+1)
    compress_mode: str = "trivial"
    atom_sigma_r: float = 0.3
    atom_sigma_t: float = 0.5
    atom_sigma_r_scaling: float = 0.0
    atom_sigma_t_scaling: float = 0.0
    amplitude_scaling: float = 1.0
    central_weight: float = 1.0

    # ── 4. Runtime state (filled by data.collect) ──

    num_types: int
    types: list[int] = []
    indices: np.ndarray

    def __init__(self) -> None:
        # Own containers per instance: class-level list/dict defaults are shared.
        self.types = []
        if type(self).allowed_species is not None:
            self.allowed_species = list(type(self).allowed_species)

    def randomise(self, dataset: list) -> None:
        """Shuffle dataset indices into self.indices [total_N] (truncated to total_N)."""
        rng = np.random.default_rng(self.seed)
        indices = np.arange(len(dataset), dtype=int)
        rng.shuffle(indices)
        if self.total_N is not None:
            self.indices = indices[:self.total_N]
        else:
            self.indices = indices


def pair_columns(cfg: GAPconfig) -> bool:
    """True when the neighbour-type axis becomes design columns (dipole_species_pairs
    not "off"/False) — THE one definition of T′ for descriptors, kernels and bond basis."""
    sp = cfg.dipole_species_pairs
    return not (sp == "off" or sp is False)


def bond_rank(cfg: GAPconfig) -> int:
    """Rank of the bond tensor in the bond basis: 1 → û [3] (dipole, one kernel group),
    2 → Voigt [6] (polarisability, two groups: isotropic I and traceless ûû − I/3)."""
    return 2 if int(cfg.target_mode) == 2 else 1


def kernel_channels(cfg: GAPconfig) -> int:
    """Channel axis of the bond basis V[N, D, Ck, T]: C radial channels per kernel
    group, group-major (Ck = C·bond_rank)."""
    return int(cfg.dipole_channels) * bond_rank(cfg)


def resolved_dipole_cutoff(cfg: GAPconfig) -> str:
    """THE dipole_cutoff=None rule (None → "cosine2")."""
    return "cosine2" if cfg.dipole_cutoff is None else str(cfg.dipole_cutoff)
