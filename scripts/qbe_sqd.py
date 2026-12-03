"""QBE-SQD fragment solver: CCSD-initialized two-layer LUCJ sampling and SQD.

Classical finite-shot adaptation of the QBE-SQD procedure of Bierman et al.,
https://github.com/JoelHBierman/qbe_sqd_data (commit 66bc3a5). The fragment
state is prepared and sampled with ffsim, the sampled configurations define
the subspace for spin-symmetrized diagonalization, and the subspace RDMs are
returned to bootstrap embedding.
"""

from __future__ import annotations

import functools

import ffsim
import numpy as np
from pyscf import ao2mo, cc, gto, scf
from pyscf.fci import selected_ci
from qiskit.primitives import BitArray
from qiskit_addon_sqd.fermion import diagonalize_fermionic_hamiltonian, solve_sci_batch

from quemb.molbe.vqe_solver import (
    build_active_space_hamiltonian,
    expand_rdm_from_active_space,
)

LUCJ_LAYERS = 2
RECOVERY_ITERATIONS = 5


def rotate_rdms(rdm1, rdm2, rotation):
    return (
        rotation @ rdm1 @ rotation.T,
        np.einsum(
            "ip,jq,kr,ls,pqrs->ijkl",
            rotation,
            rotation,
            rotation,
            rotation,
            rdm2,
            optimize=True,
        ),
    )


def prepare_lucj_state(h1, h2, norb, nelectron):
    """Return the fragment-HF integrals and the CCSD-initialized LUCJ state."""

    nelec = (nelectron // 2, nelectron // 2)
    molecule = gto.M(verbose=0)
    molecule.nelectron = nelectron
    molecule.incore_anyway = True
    mean_field = scf.RHF(molecule)
    mean_field.get_hcore = lambda *args: h1
    mean_field.get_ovlp = lambda *args: np.eye(norb)
    mean_field.energy_nuc = lambda *args: 0.0
    mean_field._eri = ao2mo.restore(8, h2, norb)
    mean_field.conv_tol = 1e-12
    mean_field.max_cycle = 200
    mean_field.kernel(dm0=np.diag([2.0] * nelec[0] + [0.0] * (norb - nelec[0])))
    if not mean_field.converged:
        raise RuntimeError("Fragment HF did not converge")
    coupled_cluster = cc.CCSD(mean_field)
    coupled_cluster.conv_tol = 1e-10
    coupled_cluster.max_cycle = 200
    coupled_cluster.kernel()
    if not coupled_cluster.converged:
        raise RuntimeError("Fragment CCSD did not converge")

    orbitals = mean_field.mo_coeff
    pairs_aa = [(p, p + 1) for p in range(norb - 1)]
    pairs_ab = [(p, p) for p in range(0, norb, 4)]
    operator = ffsim.UCJOpSpinBalanced.from_t_amplitudes(
        t2=coupled_cluster.t2,
        t1=coupled_cluster.t1,
        n_reps=LUCJ_LAYERS,
        interaction_pairs=(pairs_aa, pairs_ab),
    )
    state = ffsim.apply_unitary(
        ffsim.hartree_fock_state(norb, nelec), operator, norb=norb, nelec=nelec
    )
    return {
        "h1": orbitals.T @ h1 @ orbitals,
        "h2": ao2mo.restore(1, ao2mo.incore.full(h2, orbitals), norb),
        "orbitals": orbitals,
        "norb": norb,
        "nelec": nelec,
        "state": state,
        "ccsd_energy_ha": float(coupled_cluster.e_tot),
    }


def sample_and_diagonalize(prepared, shots, seed, samples_per_batch, num_batches):
    """Sample the LUCJ state and diagonalize in the sampled subspace."""

    norb, nelec = prepared["norb"], prepared["nelec"]
    samples = [
        str(bits)
        for bits in ffsim.sample_state_vector(
            prepared["state"],
            norb=norb,
            nelec=nelec,
            shots=shots,
            concatenate=True,
            seed=seed,
        )
    ]
    result = diagonalize_fermionic_hamiltonian(
        prepared["h1"],
        prepared["h2"],
        BitArray.from_samples(samples, num_bits=2 * norb),
        samples_per_batch=min(samples_per_batch or len(samples), len(samples)),
        norb=norb,
        nelec=nelec,
        num_batches=num_batches,
        energy_tol=1e-8,
        occupancies_tol=1e-8,
        max_iterations=RECOVERY_ITERATIONS,
        sci_solver=functools.partial(
            solve_sci_batch, spin_sq=0, max_cycle=100000, tol=1e-12
        ),
        symmetrize_spin=True,
        carryover_threshold=1e-4,
        seed=seed,
    )
    sci_state = result.sci_state
    vector = selected_ci._as_SCIvector(
        sci_state.amplitudes, (sci_state.ci_strs_a, sci_state.ci_strs_b)
    )
    rdm1, rdm2 = selected_ci.SelectedCI().make_rdm12(vector, norb, nelec)
    rdm_energy = np.einsum("pq,pq", prepared["h1"], rdm1) + 0.5 * np.einsum(
        "pqrs,pqrs", prepared["h2"], rdm2
    )
    if abs(rdm_energy - result.energy) > 1e-7:
        raise RuntimeError("SQD energy and RDMs disagree")
    rdm1, rdm2 = rotate_rdms(rdm1, rdm2, prepared["orbitals"])
    record = {
        "energy_ha": float(result.energy),
        "selected_dimension": int(sci_state.amplitudes.size),
        "unique_samples": len(set(samples)),
    }
    return float(result.energy), rdm1, rdm2, record


def make_sqd_fragment_solver(shots, seed, samples_per_batch=None, num_batches=1):
    """Return a ``be_loop.run_be`` fragment solver that uses QBE-SQD."""

    def solve(canonical, active_space, index):
        active = build_active_space_hamiltonian(canonical, active_space)
        prepared = prepare_lucj_state(
            active.h1, active.h2, active.norb_active, active.nelec_active
        )
        energy, rdm1, rdm2, record = sample_and_diagonalize(
            prepared, shots, seed, samples_per_batch, num_batches
        )
        rdm1, rdm2 = expand_rdm_from_active_space(
            rdm1,
            rdm2,
            list(active.frozen_indices),
            active.norb_full,
            list(active.discarded_virtual_indices),
        )
        rdm1, rdm2 = rotate_rdms(rdm1, rdm2, canonical.rotation)
        record.update(fragment=index, ccsd_energy_ha=prepared["ccsd_energy_ha"])
        print(
            f"SQD fragment {index}: E={energy:.10f} Ha, "
            f"dimension={record['selected_dimension']}",
            flush=True,
        )
        return energy + active.frozen_energy, rdm1, rdm2, active, record

    return solve
