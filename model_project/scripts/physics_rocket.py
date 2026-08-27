"""Fixed, label-free random convolutions over local physical interaction fields.

This module is deliberately small and deterministic.  It is not a nucleotide
language model and it never receives one-hot base identity.  Each sequence is
represented only by the three local PMF/Brown-derived fields returned by
``local_interaction_channels``.  Random convolution summaries provide a
multi-scale, order-sensitive descriptor without adding explicit GAA or gap
counts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .physics import local_interaction_channels, normalize_sequence


@dataclass(frozen=True)
class KernelSpec:
    """One fixed multichannel convolution kernel."""

    size: int
    dilation: int
    weights: np.ndarray
    bias_fraction: float

    @property
    def span(self) -> int:
        return 1 + (self.size - 1) * self.dilation


class PhysicsRocket:
    """ROCKET-like transform with fixed random kernels and unsupervised scaling.

    The kernel bank is generated from a fixed seed before labels are read.
    During ``fit`` only channel means/scales and label-free convolution bias
    quantiles are estimated from the supplied sequences.  This makes the
    transformer safe to fit separately inside each outer CV training fold.
    """

    def __init__(
        self,
        n_kernels: int = 256,
        kernel_sizes: tuple[int, ...] = (3, 5, 7, 9),
        dilations: tuple[int, ...] = (1, 2, 3, 4),
        seed: int = 17_031,
        bias_quantile: float = 0.5,
    ) -> None:
        if n_kernels <= 0:
            raise ValueError("n_kernels must be positive")
        if not kernel_sizes or not dilations:
            raise ValueError("kernel_sizes and dilations must not be empty")
        if not 0.0 < bias_quantile < 1.0:
            raise ValueError("bias_quantile must lie strictly between 0 and 1")
        self.n_kernels = int(n_kernels)
        self.kernel_sizes = tuple(int(value) for value in kernel_sizes)
        self.dilations = tuple(int(value) for value in dilations)
        self.seed = int(seed)
        self.bias_quantile = float(bias_quantile)
        self._rng = np.random.default_rng(self.seed)
        self.kernels = self._make_kernels()
        self.channel_mean_: np.ndarray | None = None
        self.channel_scale_: np.ndarray | None = None
        self.biases_: np.ndarray | None = None

    def _make_kernels(self) -> tuple[KernelSpec, ...]:
        kernels: list[KernelSpec] = []
        for _ in range(self.n_kernels):
            size = int(self._rng.choice(self.kernel_sizes))
            dilation = int(self._rng.choice(self.dilations))
            weights = self._rng.normal(size=(3, size)).astype(np.float64)
            weights -= weights.mean(axis=1, keepdims=True)
            norm = np.linalg.norm(weights)
            weights /= norm if norm else 1.0
            kernels.append(
                KernelSpec(
                    size=size,
                    dilation=dilation,
                    weights=weights,
                    bias_fraction=float(self._rng.uniform(0.15, 0.85)),
                )
            )
        return tuple(kernels)

    @staticmethod
    def _pad_channels(channels: np.ndarray) -> np.ndarray:
        # The longest training sequence is 120 nt.  Zero padding is outside
        # the interaction field and is excluded by valid-window extraction.
        return channels

    def _standardized(self, sequence: str) -> np.ndarray:
        channels = local_interaction_channels(sequence).astype(np.float64)
        if self.channel_mean_ is None or self.channel_scale_ is None:
            raise RuntimeError("PhysicsRocket must be fitted before transform")
        return (channels - self.channel_mean_[:, None]) / self.channel_scale_[:, None]

    @staticmethod
    def _convolve(channels: np.ndarray, kernel: KernelSpec) -> np.ndarray:
        length = channels.shape[1]
        if length < kernel.span:
            return np.empty(0, dtype=np.float64)
        positions = np.arange(kernel.size) * kernel.dilation
        starts = np.arange(length - kernel.span + 1)
        # Shape: n_windows x 3 x kernel_size.
        windows = channels[:, starts[:, None] + positions[None, :]]
        windows = np.transpose(windows, (1, 0, 2))
        return np.einsum("wck,ck->w", windows, kernel.weights)

    def fit(self, sequences: Iterable[str]) -> "PhysicsRocket":
        normalized = [normalize_sequence(sequence) for sequence in sequences]
        if not normalized:
            raise ValueError("At least one sequence is required")
        fields = [local_interaction_channels(sequence).astype(np.float64) for sequence in normalized]
        stacked = np.concatenate(fields, axis=1)
        self.channel_mean_ = stacked.mean(axis=1)
        scales = stacked.std(axis=1)
        self.channel_scale_ = np.where(scales > 1e-12, scales, 1.0)

        # Estimate each threshold from the training sequences without labels.
        all_biases: list[float] = []
        for kernel in self.kernels:
            values = []
            for sequence in normalized:
                values.append(self._convolve(self._standardized(sequence), kernel))
            available = [value for value in values if len(value)]
            pooled = np.concatenate(available) if available else np.asarray([0.0])
            all_biases.append(float(np.quantile(pooled, kernel.bias_fraction)))
        self.biases_ = np.asarray(all_biases, dtype=np.float64)
        return self

    def transform_one(self, sequence: str) -> np.ndarray:
        if self.biases_ is None:
            raise RuntimeError("PhysicsRocket must be fitted before transform")
        values: list[float] = []
        standardized = self._standardized(sequence)
        for kernel, bias in zip(self.kernels, self.biases_):
            response = self._convolve(standardized, kernel) - bias
            if len(response) == 0:
                values.extend([0.0, 0.0, 0.0])
                continue
            values.extend(
                [
                    float(np.mean(response > 0.0)),
                    float(np.max(response)),
                    float(np.mean(response)),
                ]
            )
        return np.asarray(values, dtype=np.float64)

    def transform(self, sequences: Iterable[str]) -> np.ndarray:
        return np.vstack([self.transform_one(sequence) for sequence in sequences])

    def fit_transform(self, sequences: Iterable[str]) -> np.ndarray:
        return self.fit(sequences).transform(sequences)

    @property
    def n_features(self) -> int:
        return 3 * self.n_kernels


def physics_rocket_features(
    train_sequences: Iterable[str],
    sequences: Iterable[str],
    **kwargs: object,
) -> tuple[PhysicsRocket, np.ndarray, np.ndarray]:
    """Fit a transformer on ``train_sequences`` and transform both sets."""

    transformer = PhysicsRocket(**kwargs).fit(train_sequences)
    return transformer, transformer.transform(train_sequences), transformer.transform(sequences)
