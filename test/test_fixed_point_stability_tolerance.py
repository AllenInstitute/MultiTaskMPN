"""The eigenvalue solve of the modulation stability spectrum
(core/fixed_point.py::characterize_fixed_point_stability).

The decay of M is an eigenvalue of the modulation Jacobian of multiplicity
near post*pre. Where fewer than k eigenvalues lie above it, the k leading
ones include copies of it, and ARPACK at machine precision does not return
(it sat for an hour on one candidate of a two-task network with three
eigenvalues above the decay). The solve therefore runs to a finite tolerance
under a cap on the restarts, and a point that does not converge by the cap
gets a NaN spectrum."""

import unittest
from unittest.mock import patch

import _bootstrap  # noqa: F401
import numpy as np
import torch
import torch.nn as nn

from fixed_point import characterize_fixed_point_stability

DECAY = 0.99
POST, PRE = 20, 20
ABOVE = (0.004, 0.002, 0.001)           # feedback eigenvalues above the decay
N_BELOW = 57                            # and below it, down to DECAY - 0.05
K = 16


class _DecayLayer(nn.Module):
    """The attributes the fixed-point wrapper reads from a plastic layer."""

    def __init__(self):
        super().__init__()
        self.lam = torch.tensor(DECAY)
        self.lam_type = "scalar"
        self.M = torch.zeros(1, POST, PRE)
        self.M_pre = torch.zeros(1, POST, PRE)

    def build_M_parameter(self, value, value_type):
        return value


class _DegenerateBulkNet(nn.Module):
    """F(M) = DECAY * M + Q diag(gains) Q^T M on the flattened M, Q with
    orthonormal columns: the Jacobian has the eigenvalues DECAY + gains and
    the eigenvalue DECAY with multiplicity POST * PRE - len(gains)."""

    def __init__(self):
        super().__init__()
        self.mp_layers = nn.ModuleList([_DecayLayer()])
        gains = list(ABOVE) + list(-np.linspace(0.001, 0.05, N_BELOW))
        columns = torch.randn(POST * PRE, len(gains),
                              generator=torch.Generator().manual_seed(0))
        self.register_buffer("basis", torch.linalg.qr(columns)[0])
        self.register_buffer("gains", torch.tensor(gains, dtype=torch.float))

    def network_step(self, inputs, run_mode="minimal"):
        layer = self.mp_layers[0]
        flat = layer.M.reshape(layer.M.shape[0], -1)
        feedback = ((flat @ self.basis) * self.gains) @ self.basis.T
        layer.M = (DECAY * flat + feedback).reshape(layer.M.shape)


def _spectrum(**options):
    """The stability spectrum of one point of the stand-in network."""
    with patch("builtins.print") as printed:
        result = characterize_fixed_point_stability(
            _DegenerateBulkNet(), np.zeros((1, POST, PRE), dtype=np.float32),
            np.zeros((1, 1), dtype=np.float32), k=K, **options)
    return result, [str(call.args[0]) for call in printed.call_args_list if call.args]


class StabilityEigenSolveTests(unittest.TestCase):
    def test_spectrum_is_found_where_the_decay_is_among_the_leading_eigenvalues(self):
        result, _ = _spectrum()
        magnitudes = np.abs(result["eigenvalues"][0])
        self.assertTrue(np.all(np.isfinite(magnitudes)))
        np.testing.assert_allclose(magnitudes[:3], DECAY + np.array(ABOVE), atol=1e-5)
        self.assertAlmostEqual(result["spectral_radius"][0], DECAY + ABOVE[0], places=5)
        # Past the three above it: the decay itself and eigenvalues below it.
        self.assertTrue(np.all(magnitudes[3:] <= DECAY + 1e-5))
        self.assertAlmostEqual(magnitudes[3], DECAY, places=5)

    def test_counts_follow_the_leading_eigenvalues(self):
        result, _ = _spectrum(marginal_tol=0.0095)
        # |lambda - 1| < 0.0095 holds for 0.994, 0.992 and 0.991, not for 0.99.
        self.assertEqual(int(result["n_marginal"][0]), 3)
        self.assertEqual(int(result["n_unstable"][0]), 0)

    def test_machine_precision_ends_at_the_restart_cap_with_a_nan_spectrum(self):
        # Three of the 16 converge; the others would be copies of the decay.
        result, printed = _spectrum(eig_tol=0, eig_maxiter=50)
        self.assertTrue(np.all(np.isnan(result["eigenvalues"][0])))
        self.assertTrue(np.isnan(result["spectral_radius"][0]))
        self.assertTrue(any("eigs failed" in line for line in printed))

    def test_tolerance_and_cap_are_passed_to_arpack(self):
        seen = []

        def fake_eigs(operator, k, **options):
            seen.append(options)
            return np.full(k, 0.5, dtype=complex)

        with patch("scipy.sparse.linalg.eigs", fake_eigs):
            _spectrum()
            _spectrum(eig_tol=1e-9, eig_maxiter=7)
        self.assertEqual((seen[0]["tol"], seen[0]["maxiter"]), (1e-6, 1000))
        self.assertEqual((seen[1]["tol"], seen[1]["maxiter"]), (1e-9, 7))


if __name__ == "__main__":
    unittest.main()
