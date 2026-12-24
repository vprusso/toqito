"""Test ghz."""

import numpy as np
import pytest

from toqito.matrix_ops import tensor
from toqito.states import ghz

e_0, e_1 = np.array([[1], [0]]), np.array([[0], [1]])
ghz_2_3 = 1 / np.sqrt(2) * (tensor(e_0, e_0, e_0) + tensor(e_1, e_1, e_1))


@pytest.mark.parametrize(
    "dim, num_qubits, coeff, expected_res",
    [
        # Produces the 3-qubit GHZ state: `1/sqrt(2) * (|000> + |111>)`.
        (2, 3, None, ghz_2_3),
        # Boundary: local dimension 1 collapses to the single state |00>.
        (1, 2, None, np.array([[1.0]])),
        # Boundary: a single party gives the plus state on one qudit.
        (2, 1, None, 1 / np.sqrt(2) * np.array([[1.0], [1.0]])),
        # A column-shaped coefficient vector behaves the same as a flat one.
        (2, 3, np.array([[1.0], [1.0]]) / np.sqrt(2), ghz_2_3),
    ],
)
def test_ghz(dim, num_qubits, coeff, expected_res):
    """Test function works as expected for a valid input."""
    res = ghz(dim, num_qubits, coeff)
    np.testing.assert_allclose(res, expected_res)


def test_ghz_4_7():
    r"""The following generates the following GHZ state in `(C^4)^{\otimes 7}`.

    `1/sqrt(30) * (|0000000> + 2|1111111> + 3|2222222> + 4|3333333>)`.
    """
    e0_4 = np.array([[1], [0], [0], [0]])
    e1_4 = np.array([[0], [1], [0], [0]])
    e2_4 = np.array([[0], [0], [1], [0]])
    e3_4 = np.array([[0], [0], [0], [1]])

    expected_res = (
        1
        / np.sqrt(30)
        * (
            tensor(e0_4, e0_4, e0_4, e0_4, e0_4, e0_4, e0_4)
            + 2 * tensor(e1_4, e1_4, e1_4, e1_4, e1_4, e1_4, e1_4)
            + 3 * tensor(e2_4, e2_4, e2_4, e2_4, e2_4, e2_4, e2_4)
            + 4 * tensor(e3_4, e3_4, e3_4, e3_4, e3_4, e3_4, e3_4)
        )
    )

    res = ghz(4, 7, np.array([1, 2, 3, 4]) / np.sqrt(30))
    np.testing.assert_allclose(res, expected_res)


@pytest.mark.parametrize(
    "dim, num_qubits, coeff",
    [
        # Invalid dimensions.
        (0, 2, None),
        # Invalid qubits.
        (2, 0, None),
        # Invalid coefficients.
        (2, 3, [1, 2, 3, 4, 5]),
        # Zero-norm coefficients.
        (2, 3, [0, 0]),
    ],
)
def test_ghz_invalid_input(dim, num_qubits, coeff):
    """Tests for invalid dimensions."""
    with np.testing.assert_raises(ValueError):
        ghz(dim, num_qubits, coeff)


def test_ghz_complex_coefficients():
    """Complex coefficients are preserved (not truncated to real)."""
    coeff = np.array([1, 1j]) / np.sqrt(2)
    res = ghz(2, 2, coeff)

    assert np.iscomplexobj(res)
    np.testing.assert_allclose(np.linalg.norm(res), 1.0, atol=1e-12)
    # |00> amplitude is coeff[0]; |11> amplitude (index 3) is coeff[1].
    np.testing.assert_allclose(res[0, 0], coeff[0])
    np.testing.assert_allclose(res[3, 0], coeff[1])


def test_ghz_non_normalized_coeff_2_3():
    """Test that non-normalized coefficients for a 3-qubit GHZ state are normalized correctly.

    We pass [2, 2] instead of the normalized [1/sqrt(2), 1/sqrt(2)].
    """
    # For 3-qubit with dim=2, [2,2] has norm 2*sqrt(2) which normalizes to [1/sqrt(2), 1/sqrt(2)].
    dim = 2
    num_qubits = 3
    non_normalized_coeff = [2, 2]

    # Expected state is the standard GHZ state: 1/sqrt(2) (|000> + |111>).
    expected_state = ghz_2_3
    result = ghz(dim, num_qubits, non_normalized_coeff)
    np.testing.assert_allclose(result, expected_state)


def test_ghz_non_normalized_coeff_4_7():
    r"""Test that non-normalized coefficients are normalized correctly.

    We pass [1, 2, 3, 4] instead of the normalized [1,2,3,4]/sqrt(30).
    The expected state is
    \[
        \frac{1}{\sqrt{30}} \left(|0000000\rangle + 2|1111111\rangle + 3|2222222\rangle + 4|3333333\rangle\right).
    \]
    """
    dim = 4
    num_qubits = 7
    # Non-normalized coefficients.
    non_normalized_coeff = [1, 2, 3, 4]
    # Compute normalization factor.
    normalized_coeff = np.array(non_normalized_coeff) / np.linalg.norm(non_normalized_coeff)

    # Define the standard basis vectors for C^4.
    e0_4 = np.array([[1], [0], [0], [0]])
    e1_4 = np.array([[0], [1], [0], [0]])
    e2_4 = np.array([[0], [0], [1], [0]])
    e3_4 = np.array([[0], [0], [0], [1]])

    # Build the expected GHZ state using the normalized coefficients.
    expected_state = (
        normalized_coeff[0] * tensor(e0_4, e0_4, e0_4, e0_4, e0_4, e0_4, e0_4)
        + normalized_coeff[1] * tensor(e1_4, e1_4, e1_4, e1_4, e1_4, e1_4, e1_4)
        + normalized_coeff[2] * tensor(e2_4, e2_4, e2_4, e2_4, e2_4, e2_4, e2_4)
        + normalized_coeff[3] * tensor(e3_4, e3_4, e3_4, e3_4, e3_4, e3_4, e3_4)
    )

    result = ghz(dim, num_qubits, non_normalized_coeff)
    np.testing.assert_allclose(result, expected_state)


def test_ghz_exact_values_and_dtype():
    """The state is filled exactly (no rounding) and the coefficient dtype is preserved."""
    # Coefficients [3, 4] normalize to exactly [0.6, 0.8] in float64.
    res = ghz(2, 2, [3, 4])
    assert np.array_equal(res, np.array([[0.6], [0.0], [0.0], [0.8]]))

    # A unit-norm integer coefficient vector is not renormalized, so its dtype survives.
    res = ghz(2, 3, [1, 0])
    assert res.dtype == np.array([1, 0]).dtype
    assert np.array_equal(res, np.array([[1], [0], [0], [0], [0], [0], [0], [0]]))


@pytest.mark.parametrize("coeff", [[0.70711, 0.70711], [1e-9, 1e-9]])
def test_ghz_normalizes_nearly_normalized_and_small_coeff(coeff):
    """Coefficients whose norm is close to 1 or to 0, but not equal, are still normalized."""
    res = ghz(2, 3, coeff)
    expected = np.zeros((8, 1))
    expected[[0, 7], 0] = 1 / np.sqrt(2)
    np.testing.assert_allclose(res, expected, rtol=0, atol=1e-15)
