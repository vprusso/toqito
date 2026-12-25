"""Tests for XORGame class."""

import re
import unittest
from unittest import mock

import cvxpy
import numpy as np
import pytest

from toqito.nonlocal_games.nonlocal_game import QuantumStrategy
from toqito.nonlocal_games.xor_game import XORGame


@pytest.mark.parametrize("invalid", [-1, 2, 0.5, np.nan])
def test_xor_game_rejects_nonbinary_predicate(invalid):
    """XOR predicates must contain only zero and one."""
    with pytest.raises(ValueError, match="binary"):
        XORGame(np.full((2, 2), 0.25), np.array([[0, 0], [1, invalid]]))


@pytest.mark.parametrize("reps", [-1, 0, 1.5, np.int64(0)])
def test_xor_game_rejects_invalid_repetitions(reps):
    """A repetition count must be a positive integer."""
    with pytest.raises(ValueError, match="positive integer"):
        XORGame(np.full((2, 2), 0.25), np.array([[0, 0], [0, 1]]), reps=reps)


class TestXORGame(unittest.TestCase):
    """Unit test for XORGame."""

    def test_chsh_game_quantum_value(self):
        """Quantum value for the CHSH game."""
        prob_mat = np.array([[1 / 4, 1 / 4], [1 / 4, 1 / 4]])
        pred_mat = np.array([[0, 0], [0, 1]])

        chsh = XORGame(prob_mat, pred_mat)
        res = chsh.quantum_value()
        expected_res = np.cos(np.pi / 8) ** 2
        self.assertEqual(np.isclose(res, expected_res), True)

    def test_chsh_game_quantum_value_error_tol(self):
        """Quantum value for the CHSH game with error tolerance."""
        prob_mat = np.array([[1 / 4, 1 / 4], [1 / 4, 1 / 4]])
        pred_mat = np.array([[0, 0], [0, 1]])
        reps = 1
        tol = 1e-4

        chsh = XORGame(prob_mat, pred_mat, reps, tol)
        res = chsh.quantum_value()
        expected_res = np.cos(np.pi / 8) ** 2
        self.assertEqual(np.isclose(res, expected_res), True)

    def test_chsh_game_quantum_value_two_reps(self):
        """Quantum value for two repetitions of the CHSH game."""
        prob_mat = np.array([[1 / 4, 1 / 4], [1 / 4, 1 / 4]])
        pred_mat = np.array([[0, 0], [0, 1]])
        reps = 2

        chsh = XORGame(prob_mat, pred_mat, reps)
        res = chsh.quantum_value()
        expected_res = np.cos(np.pi / 8) ** 4
        self.assertEqual(np.isclose(res, expected_res), True)

    def test_chsh_game_classical_value(self):
        """Classical value for the CHSH game."""
        prob_mat = np.array([[1 / 4, 1 / 4], [1 / 4, 1 / 4]])
        pred_mat = np.array([[0, 0], [0, 1]])

        chsh = XORGame(prob_mat, pred_mat)
        res = chsh.classical_value()
        expected_res = 3 / 4
        self.assertEqual(np.isclose(res, expected_res), True)

    def test_chsh_game_classical_value_tol_optimal(self):
        """Classical value for the CHSH game with optimal tolerance."""
        prob_mat = np.array([[1 / 4, 1 / 4], [1 / 4, 1 / 4]])
        pred_mat = np.array([[0, 0], [0, 1]])

        chsh = XORGame(prob_mat, pred_mat, 1)
        res = chsh.classical_value()
        expected_res = 3 / 4
        self.assertEqual(np.isclose(res, expected_res), True)

    def test_chsh_game_classical_value_early_exit(self):
        """Classical value for the CHSH game where early exit condition occurs."""
        prob_mat = np.array([[1 / 4, 1 / 4], [1 / 4, 1 / 4]])
        pred_mat = np.array([[1, 1], [1, 1]])

        chsh = XORGame(prob_mat, pred_mat, 1, 1e-10)
        res = chsh.classical_value()
        expected_res = 1
        self.assertEqual(np.isclose(res, expected_res), True)

    def test_odd_cycle_game_quantum_value(self):
        """Quantum value for the odd-cycle game."""
        prob_mat = np.array(
            [
                [0.1, 0.1, 0, 0, 0],
                [0, 0.1, 0.1, 0, 0],
                [0, 0, 0.1, 0.1, 0],
                [0, 0, 0, 0.1, 0.1],
                [0.1, 0, 0, 0, 0.1],
            ]
        )

        pred_mat = np.array(
            [
                [0, 1, 0, 0, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 0, 1, 0],
                [0, 0, 0, 0, 1],
                [1, 0, 0, 0, 0],
            ]
        )
        odd_cycle = XORGame(prob_mat, pred_mat)
        res = odd_cycle.quantum_value()
        expected_res = 0.975528
        self.assertEqual(np.isclose(res, expected_res), True)

    def test_odd_cycle_game_classical_value(self):
        """Classical value for the odd-cycle game."""
        prob_mat = np.array(
            [
                [0.1, 0.1, 0, 0, 0],
                [0, 0.1, 0.1, 0, 0],
                [0, 0, 0.1, 0.1, 0],
                [0, 0, 0, 0.1, 0.1],
                [0.1, 0, 0, 0, 0.1],
            ]
        )

        pred_mat = np.array(
            [
                [0, 1, 0, 0, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 0, 1, 0],
                [0, 0, 0, 0, 1],
                [1, 0, 0, 0, 0],
            ]
        )
        odd_cycle = XORGame(prob_mat, pred_mat)
        res = odd_cycle.classical_value()
        expected_res = 0.9
        self.assertEqual(np.isclose(res, expected_res), True)

    def test_classical_parallel_rep(self):
        """Tests for classical value parallel reps."""
        prob_mat = np.array([[1 / 4, 1 / 4], [1 / 4, 1 / 4]])
        pred_mat = np.array([[0, 0], [0, 1]])

        game = XORGame(prob_mat, pred_mat, 2)
        res = game.classical_value()
        self.assertEqual(res, 0.625)

    def test_chsh_game_nonsignaling_value(self):
        """Non-signaling value for the CHSH game."""
        prob_mat = 1 / 4 * np.ones((2, 2))
        pred_mat = np.array([[0, 0], [0, 1]])

        chsh = XORGame(prob_mat, pred_mat)
        self.assertEqual(np.isclose(chsh.nonsignaling_value(), 1), True)

    def test_chsh_game_nonsignaling_value_rep_2(self):
        """Non-signaling value for the CHSH game for 2 reps."""
        prob_mat = 1 / 4 * np.ones((2, 2))
        pred_mat = np.array([[0, 0], [0, 1]])

        chsh_2_rep = XORGame(prob_mat, pred_mat, reps=2)
        self.assertEqual(np.isclose(chsh_2_rep.nonsignaling_value(), 1), True)

    def test_to_nonlocal_game(self):
        """XOR game to nonlocal game conversion."""
        prob = 1 / 4 * np.ones((2, 2))
        pred = np.array([[0, 0], [0, 1]])

        xor_chsh = XORGame(prob, pred, reps=1)
        nlg_chsh = xor_chsh.to_nonlocal_game()

        self.assertEqual(xor_chsh.classical_value(), 0.75)
        self.assertEqual(xor_chsh.classical_value(), nlg_chsh.classical_value())


@pytest.mark.parametrize(
    "prob_mat, pred_mat, expected_msg",
    [
        # prob_mat and pred_mat shapes differ
        (
            1 / 4 * np.ones((2, 2)),
            np.array([[0, 0, 0], [0, 1, 0], [0, 0, 1]]),
            "Invalid: The matrices `prob_mat` and `pred_mat` must be matrices of the same size.",
        ),
        # prob_mat has a negative entry
        (
            np.array([[1 / 2, 1 / 2], [1 / 2, -1 / 2]]),
            np.array([[0, 0], [0, 1]]),
            "Invalid: The variable `prob_mat` must be a probability matrix: its entries must be non-negative.",
        ),
        # prob_mat entries do not sum to 1
        (
            1 / 2 * np.ones((2, 2)),
            np.array([[0, 0], [0, 1]]),
            "Invalid: The variable `prob_mat` must be a probability matrix: its entries must sum to 1.",
        ),
    ],
)
def test_xor_game_invalid_input(prob_mat, pred_mat, expected_msg):
    """Constructor raises for a shape mismatch or an invalid probability matrix."""
    with pytest.raises(ValueError, match=re.escape(expected_msg)):
        XORGame(prob_mat, pred_mat)


class TestXORGameSolverFailure(unittest.TestCase):
    """The SDP-failure path is reported rather than silently returning None."""

    def test_quantum_value_raises_when_sdp_does_not_solve(self):
        """A solve that leaves the problem without a value raises ValueError."""
        prob_mat = np.array([[1 / 4, 1 / 4], [1 / 4, 1 / 4]])
        pred_mat = np.array([[0, 0], [0, 1]])
        chsh = XORGame(prob_mat, pred_mat)

        # Patch solve to a no-op so `problem.value` stays None, which is what the
        # guard in `quantum_value` is there to catch.
        with mock.patch.object(cvxpy.Problem, "solve", lambda self, *args, **kwargs: None):
            with self.assertRaisesRegex(ValueError, "did not solve successfully"):
                chsh.quantum_value()


class TestXORGameStrategy(unittest.TestCase):
    """The strategy returned with the quantum value attains it."""

    @staticmethod
    def chsh():
        """Build the CHSH game."""
        return XORGame(np.array([[1 / 4, 1 / 4], [1 / 4, 1 / 4]]), np.array([[0, 0], [0, 1]]))

    def test_chsh_strategy_attains_quantum_value(self):
        """The Tsirelson strategy for CHSH lives on two qubits and wins with probability cos^2(pi/8)."""
        chsh = self.chsh()
        value, strategy = chsh.quantum_value(return_strategy=True)
        self.assertAlmostEqual(value, np.cos(np.pi / 8) ** 2, delta=1e-5)
        self.assertAlmostEqual(chsh.quantum_strategy_value(strategy), value, delta=1e-5)
        self.assertEqual(strategy.state.shape, (4, 4))
        self.assertEqual(strategy.alice_povms.shape, (2, 2, 2, 2))
        for povms in (strategy.alice_povms, strategy.bob_povms):
            np.testing.assert_allclose(povms.sum(axis=3), np.broadcast_to(np.eye(2)[:, :, None], (2, 2, 2)), atol=1e-8)
            self.assertGreaterEqual(np.linalg.eigvalsh(np.moveaxis(povms, (2, 3), (0, 1))).min(), -1e-6)

    def test_strategy_dimension_does_not_depend_on_solver(self):
        """CHSH needs one qubit per party, whatever the solver's error on the zero eigenvalues of the Gram matrix."""
        chsh = self.chsh()
        for solver in (cvxpy.SCS, cvxpy.CLARABEL):
            with self.subTest(solver=solver):
                _, strategy = chsh.quantum_value(solver=solver, return_strategy=True)
                self.assertEqual(strategy.state.shape, (4, 4))
                self.assertAlmostEqual(chsh.quantum_strategy_value(strategy), np.cos(np.pi / 8) ** 2, delta=1e-6)

    def test_strategy_with_question_never_asked(self):
        """A question of probability zero still gets a valid measurement."""
        game = XORGame(np.array([[1 / 2, 1 / 2], [0, 0]]), np.array([[0, 1], [0, 0]]))
        value, strategy = game.quantum_value(return_strategy=True)
        self.assertAlmostEqual(value, 1, delta=1e-5)
        self.assertAlmostEqual(game.quantum_strategy_value(strategy), value, delta=1e-5)

    def test_odd_cycle_strategy_attains_quantum_value(self):
        """The strategy for the five-cycle game reproduces its quantum value."""
        prob_mat = np.array(
            [[0.1, 0.1, 0, 0, 0], [0, 0.1, 0.1, 0, 0], [0, 0, 0.1, 0.1, 0], [0, 0, 0, 0.1, 0.1], [0.1, 0, 0, 0, 0.1]]
        )
        pred_mat = np.array([[0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1], [1, 0, 0, 0, 0]])
        odd_cycle = XORGame(prob_mat, pred_mat)
        value, strategy = odd_cycle.quantum_value(return_strategy=True)
        self.assertAlmostEqual(value, 0.975528, delta=1e-5)
        self.assertAlmostEqual(odd_cycle.quantum_strategy_value(strategy), value, delta=1e-5)

    def test_strategy_requires_single_repetition(self):
        """A strategy is only returned for one repetition of the game."""
        chsh = XORGame(np.array([[1 / 4, 1 / 4], [1 / 4, 1 / 4]]), np.array([[0, 0], [0, 1]]), reps=2)
        with pytest.raises(ValueError, match="single repetition"):
            chsh.quantum_value(return_strategy=True)


def test_quantum_strategy_value_wrong_measurement_count():
    """Measurements for too few questions raise instead of being broadcast to every question."""
    chsh = XORGame(np.full((2, 2), 1 / 4), np.array([[0, 0], [0, 1]]))
    povms = np.zeros((2, 2, 1, 2))
    povms[:, :, 0, 0] = np.diag([1, 0])
    povms[:, :, 0, 1] = np.diag([0, 1])
    strategy = QuantumStrategy(np.eye(4) / 4, povms, povms)
    with pytest.raises(ValueError, match="Alice's measurements have shape"):
        chsh.quantum_strategy_value(strategy)
