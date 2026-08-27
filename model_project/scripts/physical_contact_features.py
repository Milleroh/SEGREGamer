"""Label-independent contact-weighted physical descriptors.

This module is a label-independent candidate replacement for the label-derived
``C_markov`` feature in the mechanistic model.  A sequence is first converted into a continuous local
interaction profile using only the fixed PMF and dinucleotide stacking tables
in :mod:`physics` and :mod:`cooperative_sticker`.  The profile is then coupled
through the ideal-chain/Rouse contour-contact kernel ``s**(-3/2)``.

The two model descriptors are:

``E_contact``
    Contact-weighted cooperative interaction.  Strong local physical sites
    contribute more when they can contact one another along the chain.

``d_contact``
    Contact-weighted mean contour separation of the interacting sites.  This
    is a continuous spacing descriptor; it does not count A, GAA, or any
    named motif and does not use a sticker/weak threshold.

Both descriptors are label-independent and retain chain-length dependence.
They are not absolute thermodynamic free energies: the local site profile is
dimensionless after fixed table-wide normalization, so ``E_contact`` is a
dimensionless physical score derived from measured interaction tables.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .cooperative_sticker import HETEROTYPIC_FIELD, local_sticker_profile
from .physics import (
    EPS,
    STACK,
    _dimer_in_homopolymer_run,
    _is_middle_of_homopolymer,
    normalize_sequence,
)


CONTACT_EXPONENT = 1.5
RAP_CONTACT_EXPONENT = 1.5
RAP_SIGMA_EPSILON = 1.0e-3

_HETEROTYPIC_MAX = max(HETEROTYPIC_FIELD.values())
_DNA_STACK_RMS = float(
    np.sqrt(np.mean([values["DNA"] ** 2 for values in STACK.values()]))
)
_STACK_CONTRAST_RMS = float(
    np.sqrt(
        np.mean(
            [
                (values["RNA"] - values["DNA"]) ** 2
                for values in STACK.values()
            ]
        )
    )
)


@dataclass(frozen=True)
class PhysicalContactFeatures:
    """Mechanistic contact descriptors for one sequence."""

    E_contact: float
    d_contact: float
    contact_enrichment: float
    site_support_total: float
    site_support_mean: float

    def as_dict(self) -> dict[str, float]:
        return {
            "E_contact": self.E_contact,
            "d_contact": self.d_contact,
            "contact_enrichment": self.contact_enrichment,
            "site_support_total": self.site_support_total,
            "site_support_mean": self.site_support_mean,
        }

    def as_array(self) -> np.ndarray:
        return np.asarray([self.E_contact, self.d_contact], dtype=float)


@dataclass(frozen=True)
class RAPContactFeatures:
    """Position-dependent contact descriptors from an ideal Rouse chain.

    The local fields are label-independent and are built from the fixed PMF
    and stacking tables:

    ``contact_h``
        PLL heterotypic RNA-vs-DNA preference at the contact-supported sites.
    ``contact_b``
        DNA homotypic stacking strength at the same sites.
    ``contact_contrast``
        Magnitude of the RNA-vs-DNA stacking contrast at those sites.
    ``contact_balance``
        ``contact_h / contact_b``.  This is a dimensionless balance between
        the two competing local interaction sources, not a label-derived
        score.

    Pair contacts use the RAP/Rouse-inspired kernel

        ``P_ij proportional to (sigma_i^2 + sigma_j^2)^(-3/2)``.

    The absolute scale of the Rouse variance cancels after normalization, so
    ``sigma2_profile`` uses a dimensionless relative variance.
    """

    rap_contact_energy: float
    rap_contact_mean: float
    contact_enrichment: float
    contact_distance: float
    contact_h: float
    contact_b: float
    contact_contrast: float
    contact_balance: float

    def as_dict(self) -> dict[str, float]:
        return {
            "rap_contact_energy": self.rap_contact_energy,
            "rap_contact_mean": self.rap_contact_mean,
            "contact_enrichment": self.contact_enrichment,
            "contact_distance": self.contact_distance,
            "contact_h": self.contact_h,
            "contact_b": self.contact_b,
            "contact_contrast": self.contact_contrast,
            "contact_balance": self.contact_balance,
        }

    def as_array(self, names: tuple[str, ...] | None = None) -> np.ndarray:
        selected = names or (
            "contact_h",
            "contact_b",
            "contact_contrast",
            "contact_balance",
        )
        values = self.as_dict()
        return np.asarray([values[name] for name in selected], dtype=float)


def contact_kernel(separation: int, exponent: float = CONTACT_EXPONENT) -> float:
    """Ideal-chain/Rouse contour-contact kernel for a positive separation."""

    if separation <= 0:
        raise ValueError("separation must be positive")
    if exponent <= 0:
        raise ValueError("exponent must be positive")
    return float(separation ** (-exponent))


def physical_site_support(sequence: str) -> np.ndarray:
    """Return the continuous physical support of each internal residue.

    For internal residue ``i`` the underlying construction is

        s_i = h_i * sqrt(B_(i-1,i) * B_(i,i+1)),

    where ``h_i`` is the normalized PLL RNA/DNA field and ``B`` is the
    favorable stacking-bond support.  Both terms are looked up from the
    fixed PMF/stacking tables.  Homopolymer bonuses remain the same as in the
    three frozen global physics features.
    """

    return local_sticker_profile(normalize_sequence(sequence), apply_run_bonus=True)


def sigma2_profile(length: int) -> np.ndarray:
    """Return relative Rouse mean-square fluctuations for positions 1..N.

    Positions are represented by ``x_i = i/(N+1)``.  This keeps the two chain
    ends less constrained than the center while avoiding a singular zero
    variance at the endpoints.  The unknown Kuhn-length prefactor is omitted
    because it cancels from the normalized contact weights.
    """

    if length <= 0:
        return np.zeros(0, dtype=float)
    x = (np.arange(length, dtype=float) + 1.0) / (length + 1.0)
    return x * (1.0 - x)


def rap_contact_kernel(
    length: int,
    exponent: float = RAP_CONTACT_EXPONENT,
    sigma_epsilon: float = RAP_SIGMA_EPSILON,
) -> np.ndarray:
    """Return the symmetric, normalized RAP pair-contact matrix.

    The diagonal is zero because the descriptor concerns contacts between two
    distinct residues.  Normalization makes the local contact fields weighted
    averages; the unnormalized matrix is retained internally for the
    multivalent contact energy.
    """

    if length < 2:
        return np.zeros((length, length), dtype=float)
    if exponent <= 0 or sigma_epsilon < 0:
        raise ValueError("exponent must be positive and epsilon non-negative")
    sigma2 = sigma2_profile(length)
    denominator = sigma2[:, None] + sigma2[None, :] + sigma_epsilon
    kernel = np.zeros((length, length), dtype=float)
    upper = np.triu(denominator ** (-exponent), k=1)
    kernel = upper + upper.T
    total = float(kernel.sum())
    return kernel / total if total > 0 else kernel


def local_rap_fields(sequence: str) -> dict[str, np.ndarray]:
    """Return position-level physical fields used by the RAP descriptor.

    ``h`` is the PLL heterotypic field, ``b`` is local DNA homotypic stacking,
    and ``contrast`` is local RNA-vs-DNA stacking contrast.  Each is averaged
    over the one or two adjacent dimers available at that position, so chain
    ends are included rather than discarded.  ``support`` combines the fields
    through a geometric mean and acts as the contact-site strength.
    """

    seq = normalize_sequence(sequence)
    length = len(seq)
    h = np.zeros(length, dtype=float)
    b = np.zeros(length, dtype=float)
    contrast = np.zeros(length, dtype=float)

    for index, base in enumerate(seq):
        run_multiplier = (
            1.75 if _is_middle_of_homopolymer(seq, index) else 1.0
        )
        h[index] = (
            HETEROTYPIC_FIELD[base] / _HETEROTYPIC_MAX * run_multiplier
        )
        dna_values: list[float] = []
        contrast_values: list[float] = []
        for dimer_index in (index - 1, index):
            if dimer_index < 0 or dimer_index >= length - 1:
                continue
            dimer = seq[dimer_index : dimer_index + 2]
            run_multiplier = (
                1.50
                if _dimer_in_homopolymer_run(seq, dimer_index)
                else 1.0
            )
            dna_values.append(abs(STACK[dimer]["DNA"]) * run_multiplier)
            contrast_values.append(
                abs(STACK[dimer]["RNA"] - STACK[dimer]["DNA"])
                * run_multiplier
            )
        if dna_values:
            b[index] = np.sqrt(np.mean(np.square(dna_values))) / _DNA_STACK_RMS
            contrast[index] = (
                np.sqrt(np.mean(np.square(contrast_values)))
                / _STACK_CONTRAST_RMS
            )

    support = h * np.sqrt(np.maximum(b, 0.0) * np.maximum(contrast, 0.0))
    return {"h": h, "b": b, "contrast": contrast, "support": support}


def _weighted_pair_average(
    pair_support: np.ndarray,
    values: np.ndarray,
) -> float:
    denominator = float(pair_support.sum())
    if denominator <= 0:
        return 0.0
    weights = pair_support * (values[:, None] + values[None, :]) / 2.0
    return float(weights.sum() / denominator)


def rap_contact_features(
    sequence: str,
    exponent: float = RAP_CONTACT_EXPONENT,
    sigma_epsilon: float = RAP_SIGMA_EPSILON,
) -> RAPContactFeatures:
    """Calculate position-dependent, label-independent contact features."""

    seq = normalize_sequence(sequence)
    fields = local_rap_fields(seq)
    support = fields["support"]
    length = len(seq)
    if length < 2:
        return RAPContactFeatures(
            0.0,
            0.0,
            0.0,
            0.0,
            float(fields["h"].mean()) if length else 0.0,
            float(fields["b"].mean()) if length else 0.0,
            float(fields["contrast"].mean()) if length else 0.0,
            0.0,
        )

    sigma2 = sigma2_profile(length)
    denominator = sigma2[:, None] + sigma2[None, :] + sigma_epsilon
    raw_kernel = np.triu(denominator ** (-exponent), k=1)
    raw_kernel = raw_kernel + raw_kernel.T
    kernel_total = float(raw_kernel.sum())
    pair_support = raw_kernel * np.outer(support, support)
    energy = float(pair_support.sum())
    support_total = float(support.sum())
    support_square = float(np.dot(support, support))
    pair_mass = (
        (support_total * support_total - support_square)
        / (length * (length - 1))
    )
    random_energy = pair_mass * kernel_total
    pair_support_for_fields = pair_support
    if energy <= 0:
        pair_support_for_fields = raw_kernel
    contact_h = _weighted_pair_average(pair_support_for_fields, fields["h"])
    contact_b = _weighted_pair_average(pair_support_for_fields, fields["b"])
    contact_contrast = _weighted_pair_average(
        pair_support_for_fields,
        fields["contrast"],
    )
    contact_distance = 0.0
    if pair_support_for_fields.sum() > 0:
        index_grid = np.arange(length, dtype=float)
        distances = np.abs(index_grid[:, None] - index_grid[None, :])
        contact_distance = float(
            (pair_support_for_fields * distances).sum()
            / pair_support_for_fields.sum()
        )
    return RAPContactFeatures(
        rap_contact_energy=energy,
        rap_contact_mean=energy / kernel_total if kernel_total > 0 else 0.0,
        contact_enrichment=(
            energy / random_energy if random_energy > 0 else 0.0
        ),
        contact_distance=contact_distance,
        contact_h=contact_h,
        contact_b=contact_b,
        contact_contrast=contact_contrast,
        contact_balance=contact_h / (contact_b + 1.0e-12),
    )


def rap_contact_feature_matrix(
    sequences: Iterable[str],
    names: tuple[str, ...] | None = None,
) -> np.ndarray:
    """Return selected RAP contact features for an iterable of sequences."""

    return np.vstack(
        [rap_contact_features(sequence).as_array(names) for sequence in sequences]
    )


def _pair_terms(support: np.ndarray) -> tuple[float, float]:
    """Return contact-weighted pair score and its distance numerator."""

    e_contact = 0.0
    distance_numerator = 0.0
    for left in range(len(support)):
        for right in range(left + 1, len(support)):
            separation = right - left
            weight = (
                support[left]
                * support[right]
                * contact_kernel(separation)
            )
            e_contact += weight
            distance_numerator += weight * separation
    return float(e_contact), float(distance_numerator)


def _random_contact_expectation(support: np.ndarray) -> float:
    """Expected contact score after randomizing support over positions.

    The total physical support and its squared mass are held fixed.  Only the
    positions are randomized, so this is a position-independent baseline for
    the same sequence-level physical mass.
    """

    count = len(support)
    if count < 2:
        return 0.0
    mass = float(np.sum(support))
    square_mass = float(np.dot(support, support))
    mean_pair_mass = (mass * mass - square_mass) / (count * (count - 1))
    kernel_sum = sum(
        (count - separation) * contact_kernel(separation)
        for separation in range(1, count)
    )
    return float(mean_pair_mass * kernel_sum)


def physical_contact_features(sequence: str) -> PhysicalContactFeatures:
    """Calculate the two new physical model features and diagnostics."""

    support = physical_site_support(sequence)
    if len(support) < 2:
        return PhysicalContactFeatures(0.0, 0.0, 0.0, float(support.sum()), float(support.mean()) if len(support) else 0.0)

    e_contact, distance_numerator = _pair_terms(support)
    d_contact = (
        distance_numerator / e_contact if e_contact > 0 else 0.0
    )
    expected = _random_contact_expectation(support)
    enrichment = e_contact / expected if expected > 0 else 0.0
    return PhysicalContactFeatures(
        E_contact=e_contact,
        d_contact=d_contact,
        contact_enrichment=enrichment,
        site_support_total=float(support.sum()),
        site_support_mean=float(support.mean()),
    )


def physical_contact_feature_matrix(
    sequences: Iterable[str],
) -> np.ndarray:
    """Return ``[E_contact, d_contact]`` rows for a sequence iterable."""

    return np.vstack(
        [physical_contact_features(sequence).as_array() for sequence in sequences]
    )


def physical_contact_diagnostics(sequence: str) -> dict[str, object]:
    """Return position-level support and pairwise contact diagnostics."""

    seq = normalize_sequence(sequence)
    support = physical_site_support(seq)
    feature_values = physical_contact_features(seq).as_dict()
    pairs: list[dict[str, float | int]] = []
    for left in range(len(support)):
        for right in range(left + 1, len(support)):
            separation = right - left
            pairs.append(
                {
                    "left_position_1based": left + 2,
                    "right_position_1based": right + 2,
                    "contour_separation": separation,
                    "left_support": float(support[left]),
                    "right_support": float(support[right]),
                    "contact_weight": contact_kernel(separation),
                    "pair_contribution": float(
                        support[left]
                        * support[right]
                        * contact_kernel(separation)
                    ),
                }
            )
    return {
        "sequence": seq,
        **feature_values,
        "site_positions_1based": list(range(2, len(seq))),
        "site_support": support.tolist(),
        "pairs": pairs,
    }
