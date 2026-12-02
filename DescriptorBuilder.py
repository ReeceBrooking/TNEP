"""SOAP-turbo descriptors through quippy (the soap_turbo Fortran): one unit-normalised
vector per atom and, on request, its gradients with respect to the neighbour positions."""
from __future__ import annotations

import os
import threading
import concurrent.futures

import numpy as np
from ase import Atoms


# Per-thread quippy Descriptor cache: .calc() is not thread-safe on a shared object.
_thread_local = threading.local()
# soap_turbo keeps its radial basis (W, S) between calls and rebuilds it only when
# n_max changes (soap_turbo.f90, recompute_basis), so a second setting with the same
# alpha_max but another rcut or sigma would silently reuse the first one's basis.
# _basis_owner is the setting the saved basis belongs to; see build_descriptors_flat.
_basis_owner = None


def _allocated_cpus() -> int:
    """CPUs granted to this process: Slurm vars, then the cpuset mask, else
    cpu_count()//2 — os.cpu_count() ignores the cgroup and over-subscribes
    partial-node allocations."""
    for _var in ('SLURM_CPUS_PER_TASK', 'SLURM_CPUS_ON_NODE'):
        _val = os.environ.get(_var)
        if _val:
            try:
                return max(int(_val.split('(')[0]), 1)   # guard "128(x2)"
            except ValueError:
                pass
    if os.environ.get('SLURM_JOB_ID') or os.environ.get('SLURM_JOBID'):
        try:
            return max(len(os.sched_getaffinity(0)), 1)
        except AttributeError:                           # non-Linux
            pass
    return max((os.cpu_count() or 2) // 2, 1)


def _calc(structure: Atoms, soap_strings: tuple, do_grad: bool) -> list:
    """quippy output per centre type for one structure (this thread's Descriptor
    objects, built on first use). A cell-less structure gets a 1000 Å box."""
    from quippy.descriptors import Descriptor
    cache = getattr(_thread_local, "cache", None)
    if cache is None:
        cache = _thread_local.cache = {}
    if soap_strings not in cache:
        cache[soap_strings] = [Descriptor(s) for s in soap_strings]
    cell, pbc = structure.cell.array, structure.pbc
    if np.allclose(cell, 0) or abs(np.linalg.det(cell)) < 1e-6:
        cell, pbc = 1000.0 * np.eye(3, dtype=np.float32), False
    structure = Atoms(numbers=structure.numbers, positions=structure.positions, cell=cell, pbc=pbc)
    return [b.calc(structure, grad=do_grad) for b in cache[soap_strings]]


def _flat(structure: Atoms, soap_strings: tuple, do_grad: bool) -> tuple:
    """One structure → descriptors [N, Q], grad_values [P, 3, Q], pair_atom [P],
    pair_gidx [P] (0-based; P = 0 without gradients). float32."""
    outs = [o for o in _calc(structure, soap_strings, do_grad)
            if o.get("data") is not None and o["data"].size and o["data"].shape[1]]
    dim_q = outs[0]["data"].shape[1]
    descriptors = np.zeros((len(structure), dim_q), dtype=np.float32)
    grads, pair_atom, pair_gidx = [np.zeros((0, 3, dim_q), np.float32)], [np.zeros(0, np.int32)], [np.zeros(0, np.int32)]
    for out in outs:
        descriptors[np.asarray(out["ci"], dtype=np.int32) - 1] = np.asarray(out["data"], dtype=np.float32)   # ci is 1-based
        idx = out.get("grad_index_0based")
        if do_grad and idx is not None and len(idx) > 0:
            idx = np.asarray(idx, dtype=np.int32)
            grads.append(np.asarray(out["grad_data"], dtype=np.float32))
            pair_atom.append(idx[:, 0]); pair_gidx.append(idx[:, 1])
    return descriptors, np.concatenate(grads), np.concatenate(pair_atom), np.concatenate(pair_gidx)


class DescriptorBuilder:
    """SOAP-turbo descriptors (+ gradients) via quippy, one Descriptor per centre type."""

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        per_species = lambda v: "{" + " ".join(str(v) for _ in range(cfg.num_types)) + "}"
        base = (
            f"soap_turbo l_max={cfg.l_max} "
            f"rcut_hard={cfg.rcut_hard} rcut_soft={cfg.rcut_soft} "
            f"basis={cfg.basis} scaling_mode={cfg.scaling_mode} "
            f"add_species=F "
            f"radial_enhancement={cfg.radial_enhancement} "
            # "none" = keyword omitted: soap_turbo rejects the literal (soap_turbo_compress.f90:292).
            + (f"compress_mode={cfg.compress_mode} " if str(cfg.compress_mode) != "none" else "")
            + " species_Z={" + " ".join(str(z) for z in cfg.types) + "}"
            + f" n_species={cfg.num_types}"
            + f" alpha_max={per_species(cfg.alpha_max)}"
            + f" atom_sigma_r={per_species(cfg.atom_sigma_r)}"
            + f" atom_sigma_t={per_species(cfg.atom_sigma_t)}"
            + f" atom_sigma_r_scaling={per_species(cfg.atom_sigma_r_scaling)}"
            + f" atom_sigma_t_scaling={per_species(cfg.atom_sigma_t_scaling)}"
            + f" amplitude_scaling={per_species(cfg.amplitude_scaling)}"
            + f" central_weight={per_species(cfg.central_weight)}"
        )
        self._soap_strings = tuple(base + f" central_index={k + 1}" for k in range(cfg.num_types))
        # the same setting with one more radial function: evaluating it forces the rebuild
        self._reset_string = base.replace(f" alpha_max={per_species(cfg.alpha_max)}",
                                          f" alpha_max={per_species(cfg.alpha_max + 1)}") + " central_index=1"
        self._num_workers = _allocated_cpus()

    def build_descriptors_flat(self, dataset: list[Atoms], calc_gradients: bool = True) -> list[tuple]:
        """Per structure (descriptors [N, Q], grad_values [P, 3, Q], pair_atom [P],
        pair_gidx [P]): grad_values[p] = ∂q_{pair_atom[p]} / ∂r_{pair_gidx[p]}.
        calc_gradients=False skips the dominant cost and gives P = 0."""
        global _basis_owner
        if dataset and _basis_owner != self._soap_strings:
            _calc(dataset[0], (self._reset_string,), False)
            _basis_owner = self._soap_strings
        work = lambda s: _flat(s, self._soap_strings, calc_gradients)
        if self._num_workers <= 1:
            return [work(s) for s in dataset]
        # quippy .calc() releases the GIL: threads give true parallelism, no pickling.
        # OMP_NUM_THREADS set before the pool so each worker nests its share of threads.
        old_omp = os.environ.get('OMP_NUM_THREADS')
        os.environ['OMP_NUM_THREADS'] = str(max(1, _allocated_cpus() // self._num_workers))
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=self._num_workers) as exe:
                return list(exe.map(work, dataset))
        finally:
            if old_omp is not None:
                os.environ['OMP_NUM_THREADS'] = old_omp
            else:
                os.environ.pop('OMP_NUM_THREADS', None)

    def build_descriptors(self, dataset: list[Atoms], calc_gradients: bool = True) -> tuple[list, list, list]:
        """The same, bucketed per atom: per structure descriptors [N, Q], N gradient
        arrays [M_i, 3, Q] and N neighbour-index lists."""
        descs, grads, gidx = [], [], []
        for q, g, pa, pg in self.build_descriptors_flat(dataset, calc_gradients):
            descs.append(q)
            grads.append([g[pa == i] for i in range(len(q))])
            gidx.append([pg[pa == i].tolist() for i in range(len(q))])
        return descs, grads, gidx


def make_descriptor_builder(cfg) -> DescriptorBuilder:
    return DescriptorBuilder(cfg)
