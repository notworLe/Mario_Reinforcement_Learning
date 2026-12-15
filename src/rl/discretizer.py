"""State-space discretization utilities with mixed-radix indexing for tabular MDPs."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from src.rl.types import CARTPOLE_THETA_THRESHOLD_RAD

CARTPOLE_DEFAULT_BOUNDS: tuple[tuple[float, float], ...] = (
    (-2.4, 2.4),
    (-3.0, 3.0),
    (-CARTPOLE_THETA_THRESHOLD_RAD, CARTPOLE_THETA_THRESHOLD_RAD),
    (-3.0, 3.0),
)


class StateDiscretizer:
    """Discretize continuous vector states into 0-indexed bin tuples and flat integer IDs.

    Each continuous observation is mapped into a ``d``-tuple of bin indices ``(i_0, ..., i_{d-1})``
    using left-closed intervals ``[edge_k, edge_{k+1})`` (out-of-range values are clipped to the
    boundary bins ``0`` or ``nb - 1``), then flattened via mixed-radix indexing (equivalent to
    ``np.ravel_multi_index``) into ``[0, n_states - 1]``. Index ``terminal_state = n_states``
    is reserved for the absorbing terminal state ``TERM``.
    """

    def __init__(
        self,
        bins: int | Sequence[int],
        bounds: Sequence[tuple[float, float]] = CARTPOLE_DEFAULT_BOUNDS,
    ) -> None:
        self.bounds: tuple[tuple[float, float], ...] = tuple((float(lo), float(hi)) for lo, hi in bounds)
        if not self.bounds:
            raise ValueError("bounds must be non-empty.")

        if isinstance(bins, int):
            self.bins: tuple[int, ...] = tuple(int(bins) for _ in self.bounds)
        else:
            self.bins = tuple(int(b) for b in bins)

        if len(self.bins) != len(self.bounds):
            raise ValueError(
                f"Length of bins ({len(self.bins)}) must match length of bounds ({len(self.bounds)})."
            )

        for dim, (nb, (lo, hi)) in enumerate(zip(self.bins, self.bounds)):
            if nb < 2:
                raise ValueError(f"Each dimension needs at least 2 bins, got bins[{dim}]={nb}.")
            if lo >= hi:
                raise ValueError(f"Lower bound must be < upper bound at dim {dim}, got ({lo}, {hi}).")

        self.ndim: int = len(self.bins)
        # Internal bin edges (nb - 1 cut points per dimension) matching [lo, edge_0), [edge_0, edge_1), ...
        self.edges: tuple[np.ndarray, ...] = tuple(
            np.linspace(lo, hi, nb + 1, dtype=np.float64)[1:-1]
            for nb, (lo, hi) in zip(self.bins, self.bounds)
        )

        strides = [1] * self.ndim
        for i in range(self.ndim - 2, -1, -1):
            strides[i] = strides[i + 1] * self.bins[i + 1]
        self.strides: tuple[int, ...] = tuple(strides)
        self._strides_arr = np.asarray(self.strides, dtype=np.int64)

        self.n_states: int = int(np.prod(self.bins))
        self.terminal_state: int = self.n_states
        self.total_states: int = self.n_states + 1

    def encode_tuple(self, obs: np.ndarray | Sequence[float]) -> tuple[int, ...]:
        """Map one continuous state vector to its 0-indexed bin tuple ``(i_0, ..., i_{d-1})``."""
        arr = np.asarray(obs, dtype=np.float64)
        if arr.ndim != 1 or arr.shape[0] != self.ndim:
            raise ValueError(f"Expected 1D observation of length {self.ndim}, got shape {arr.shape}.")
        return tuple(
            int(np.digitize(arr[dim], self.edges[dim], right=False))
            for dim in range(self.ndim)
        )

    def encode(self, obs: np.ndarray | Sequence[float]) -> int:
        """Map one continuous state vector to a single flat state index in ``[0, n_states - 1]``."""
        bin_tuple = self.encode_tuple(obs)
        return int(sum(idx * stride for idx, stride in zip(bin_tuple, self.strides)))

    def encode_batch(self, obs_batch: np.ndarray) -> np.ndarray:
        """Vectorized encoding of a 2D array ``(N, ndim)`` into int64 flat state IDs ``(N,)``."""
        arr = np.asarray(obs_batch, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.ndim:
            raise ValueError(f"Expected 2D array of shape (N, {self.ndim}), got {arr.shape}.")

        state_ids = np.zeros(arr.shape[0], dtype=np.int64)
        for dim in range(self.ndim):
            bin_idx = np.searchsorted(self.edges[dim], arr[:, dim], side="right")
            state_ids += bin_idx * self._strides_arr[dim]
        return state_ids

    def decode(self, state_id: int) -> tuple[int, ...]:
        """Inverse map from flat state ID to bin tuple (returns all -1s for ``terminal_state``)."""
        if state_id == self.terminal_state:
            return tuple(-1 for _ in range(self.ndim))
        if not (0 <= state_id < self.n_states):
            raise ValueError(f"state_id {state_id} out of valid range [0, {self.n_states}].")
        return tuple(int(i) for i in np.unravel_index(state_id, self.bins))
