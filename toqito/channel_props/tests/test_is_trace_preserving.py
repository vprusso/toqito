"""Tests for is_trace_preserving."""

import numpy as np
import pytest

from toqito.channel_ops import kraus_to_choi
from toqito.channel_props import is_trace_preserving
from toqito.channels import amplitude_damping, depolarizing

unitary_mat = np.array([[1, 1], [-1, 1]]) / np.sqrt(2)
kraus_ops = [[np.identity(2), np.identity(2)], [unitary_mat, -unitary_mat]]


@pytest.mark.parametrize(
    "input_unitary, expected_result, dims",
    [(kraus_ops, False, None), (depolarizing(2), True, None), (depolarizing(4), True, 4), (depolarizing(4), False, 2)],
)
def test_is_trace_prserving(input_unitary, expected_result, dims):
    """Test function works as expected."""
    assert is_trace_preserving(input_unitary, dim=dims) == expected_result


def test_is_trace_preserving_invalid_dim_raises():
    """Ensure that a ValueError is raised when the input matrix has non-square dimension."""
    with pytest.raises(ValueError, match="Cannot infer equal subsystem dimensions. Please provide `dim`."):
        is_trace_preserving(np.eye(3))


def test_is_trace_preserving_empty_kraus_list():
    """An empty list of Kraus operators raises ValueError instead of IndexError."""
    with pytest.raises(ValueError, match="cannot be empty"):
        is_trace_preserving([])


def test_is_trace_preserving_flat_kraus_format():
    """The flat Kraus format [K1, K2, ...] is accepted (sum K_i^dagger K_i = I)."""
    kraus = [np.eye(2) / np.sqrt(2), np.array([[0, 1], [1, 0]]) / np.sqrt(2)]
    assert is_trace_preserving(kraus) is True
    assert is_trace_preserving([0.5 * np.eye(2)]) is False


@pytest.mark.parametrize(
    "wrap",
    [lambda ops: [[k] for k in ops], lambda ops: [ops]],
    ids=["one_per_wrapper", "single_wrapper"],
)
def test_is_trace_preserving_wrapped_kraus_format(wrap):
    """The wrapped CP forms [[K1], [K2], ...] and [[K1, K2, K3]] give the flat-list result."""
    kraus = [np.eye(2) / np.sqrt(2), np.array([[0, 1], [1, 0]]) / 2, np.array([[1, 0], [0, -1]]) / 2]
    assert is_trace_preserving(wrap(kraus)) is True
    assert is_trace_preserving(wrap([k / 2 for k in kraus])) is False


@pytest.mark.parametrize("choi_sys", [0, 1])
@pytest.mark.parametrize("as_type", [int, lambda sys: [sys], lambda sys: np.array([sys])], ids=["int", "list", "array"])
def test_is_trace_preserving_sys_counts_from_one(choi_sys, as_type):
    """The subsystem that `kraus_to_choi` counts from 0 is counted from 1 here, as a scalar or a vector."""
    choi_mat = kraus_to_choi(amplitude_damping(0.3, return_kraus_ops=True), sys=choi_sys)
    assert is_trace_preserving(choi_mat, sys=as_type(choi_sys + 1)) is True
    assert is_trace_preserving(choi_mat, sys=as_type(2 - choi_sys)) is False


def test_is_trace_preserving_several_subsystems():
    """Tracing out both output qubits is the same as tracing out the output as one system."""
    choi_mat = depolarizing(4)
    assert is_trace_preserving(choi_mat, sys=[3, 4], dim=[2, 2, 2, 2]) is True
    assert is_trace_preserving(2 * choi_mat, sys=[3, 4], dim=[2, 2, 2, 2]) is False
