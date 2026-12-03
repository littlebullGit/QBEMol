"""Focused checks of the QBE-SQD and noisy ADAPT building blocks."""

from __future__ import annotations

import numpy as np
import pytest
from pyscf import ao2mo, fci, gto, scf
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp

pytest.importorskip("ffsim")
pytest.importorskip("qiskit_addon_sqd")

from scripts import noisy_qbe_vqe, qbe_sqd  # noqa: E402


def test_sqd_recovers_fci_when_the_sector_is_complete() -> None:
    """Two-orbital H2 has four determinants, so SQD must reproduce FCI exactly."""

    molecule = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
    mean_field = scf.RHF(molecule).run()
    c = mean_field.mo_coeff
    h1 = c.T @ mean_field.get_hcore() @ c
    h2 = ao2mo.restore(1, ao2mo.kernel(molecule, c), 2)
    exact, _ = fci.direct_spin1.FCI().kernel(h1, h2, 2, (1, 1))

    prepared = qbe_sqd.prepare_lucj_state(h1, h2, 2, 2)
    energy, rdm1, _, _ = qbe_sqd.sample_and_diagonalize(prepared, 1000, 11, None, 1)

    assert energy == pytest.approx(exact, abs=1e-10)
    assert np.trace(rdm1) == pytest.approx(2.0, abs=1e-10)


def test_noise_channel_attenuates_a_measured_z() -> None:
    """X then CX on |00> gives <Z1> = -(1-l1)(1-l2)(1-2r) under the noise model."""

    estimator = noisy_qbe_vqe.NoisyEstimator(
        2, transpiler_seed=0, device="CPU", threads=1
    )
    circuit = QuantumCircuit(2)
    circuit.x(0)
    circuit.cx(0, 1)
    measured = estimator.measure(circuit, [], {"z": SparsePauliOp("ZI")})["z"]
    expected = (
        -(1 - noisy_qbe_vqe.LAMBDA_1Q)
        * (1 - noisy_qbe_vqe.LAMBDA_2Q)
        * (1 - 2 * noisy_qbe_vqe.READOUT_FLIP)
    )
    assert measured == pytest.approx(expected, abs=1e-12)
