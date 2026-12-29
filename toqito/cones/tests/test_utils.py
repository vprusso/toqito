"""Tests for cones._utils helpers."""

from toqito.cones._utils import _is_power_of_two, _reduced_fraction_pq


def test_is_power_of_two():
    """Powers of two are detected; non-positive and non-powers are rejected."""
    assert _is_power_of_two(1) is True
    assert _is_power_of_two(2) is True
    assert _is_power_of_two(8) is True
    assert _is_power_of_two(6) is False
    assert _is_power_of_two(0) is False
    assert _is_power_of_two(-4) is False


def test_small_dyadic_weights():
    """Large quadrature depths must not round a positive exponent to zero."""
    for k in (19, 20, 21, 40):
        assert _reduced_fraction_pq(2.0**-k) == (1, 2**k)
    assert _reduced_fraction_pq(3 * 2.0**-21) == (3, 2**21)
    assert _reduced_fraction_pq(1 - 2.0**-21) == (2**21 - 1, 2**21)
    assert _reduced_fraction_pq(3 * 2.0**-40) == (3, 2**40)
    assert _reduced_fraction_pq(1 / 3) == (1, 3)
    assert _reduced_fraction_pq(0.3) == (3, 10)
