"""Generates random quantum states."""

import numpy as np


def random_states(n: int, dim: int, seed: int | None = None) -> list[np.ndarray]:
    r"""Generate a list of random quantum states.

    This function generates a list of quantum states, each of a specified dimension. The states are
    valid quantum states distributed according to the Haar measure.

    Args:
        n: The number of random states to generate.
        dim: The dimension of each quantum state. (Named `dim` to match the other `random_*` helpers.)
        seed: A seed used to instantiate numpy's random number generator.

    Returns:
        A list of `n` numpy arrays, each representing a `dim`-dimensional quantum state as a column vector.

    Raises:
        ValueError: If `n` or `dim` is not a positive integer.

    Examples:
        Generating three quantum states each of dimension 4.

        ```python exec="1" source="above" result="text"
        from toqito.rand import random_states

        states = random_states(3, 4)
        print(f"length of states is {len(states)}")

        print(f"Shape of each state vector: {states[0].shape}")

        for idx, state in enumerate(states):
            print(f"\nState {idx}:")
            print(state)
        ```

        It is also possible to pass a seed to this function for reproducibility.

        ```python exec="1" source="above" result="text"
        from toqito.rand import random_states

        states = random_states(3, 4, seed=42)

        for idx, state in enumerate(states):
            print(f"\nState {idx}:")
            print(state)
        ```





    """
    if n < 1 or dim < 1:
        raise ValueError(f"`n` and `dim` must be positive integers; got n={n}, dim={dim}.")
    gen = np.random.default_rng(seed=seed)
    samples = gen.normal(size=(n, dim)) + 1j * gen.normal(size=(n, dim))
    samples /= np.linalg.norm(samples, axis=1)[:, np.newaxis]
    return [sample.reshape(-1, 1) for sample in samples]
