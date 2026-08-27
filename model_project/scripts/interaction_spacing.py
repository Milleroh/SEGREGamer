"""Label-independent physical descriptors for interaction code and spacing.

The two descriptors in this module are deliberately derived from the fixed
PMF and dinucleotide stacking tables in :mod:`physics` only:

``C_interaction``
    A nonlinear, extensive local sticker-code score.  A site is supported by
    the heterotypic PLL field and by both adjacent favorable stacking bonds.
    The power term makes several supported sites contribute cooperatively,
    without ever counting a named motif such as ``GAA``.

``C_spacing``
    A contour-organization score.  It rewards physically strong sites that
    are separated by weak-interaction linker regions and penalizes excessive
    short-range sticker clustering.  Pair contacts use the ideal-chain/Rouse
    kernel ``s**(-3/2)``.  All constants are physical calibration constants,
    not fitted from labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .cooperative_sticker import (
    HETEROTYPIC_FIELD,
    local_sticker_profile,
)
from .physics import normalize_sequence


CONTACT_EXPONENT = 1.5
LOCAL_POWER_EXPONENT = 1.5
SHORT_RANGE_MAX = 3
LINKER_MIN_SEPARATION = 4
LINKER_MAX_SEPARATION = 8


def _calibrate_site_scale() -> float:
    """Maximum non-run local sticker support over all 64 trimers."""
    values = []
    for left in "ACGT":
        for middle in "ACGT":
            for right in "ACGT":
                values.append(
                    local_sticker_profile(left + middle + right, apply_run_bonus=False)[0]
                )
    return max(max(values), 1e-12)


SITE_SCALE = _calibrate_site_scale()
STICKER_THRESHOLD = 0.50 * SITE_SCALE
STICKER_TEMPERATURE = 0.15 * SITE_SCALE


@dataclass(frozen=True)
class InteractionSpacingFeatures:
    """Interpretable physical summaries for one sequence."""

    C_interaction: float
    C_spacing: float
    sticker_mass: float
    cooperative_sticker_power: float
    short_range_contact: float
    linker_buffer: float
    contact_enrichment: float
    sticker_site_count: float

    def as_dict(self) -> dict[str, float]:
        return {
            "C_interaction": self.C_interaction,
            "C_spacing": self.C_spacing,
            "sticker_mass": self.sticker_mass,
            "cooperative_sticker_power": self.cooperative_sticker_power,
            "short_range_contact": self.short_range_contact,
            "linker_buffer": self.linker_buffer,
            "contact_enrichment": self.contact_enrichment,
            "sticker_site_count": self.sticker_site_count,
        }

    def as_array(self) -> np.ndarray:
        return np.asarray(
            [self.C_interaction, self.C_spacing], dtype=np.float64
        )


def physical_site_profile(sequence: str) -> np.ndarray:
    """Return site-centered physical sticker support on positions 2..N-1."""
    return local_sticker_profile(sequence, apply_run_bonus=True)


def soft_sticker_probability(
    site_profile: np.ndarray,
    threshold: float = STICKER_THRESHOLD,
    temperature: float = STICKER_TEMPERATURE,
) -> np.ndarray:
    """Convert continuous physical site support to a soft sticker field."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    values = np.asarray(site_profile, dtype=np.float64)
    logits = (values - threshold) / temperature
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))


def _contact_kernel(separation: int) -> float:
    return float(separation ** (-CONTACT_EXPONENT))


def _pair_contact(probabilities: np.ndarray) -> float:
    total = 0.0
    for left in range(len(probabilities)):
        for right in range(left + 1, len(probabilities)):
            separation = right - left
            total += (
                probabilities[left]
                * probabilities[right]
                * _contact_kernel(separation)
            )
    return float(total)


def _expected_random_contact(probabilities: np.ndarray) -> float:
    count = len(probabilities)
    if count < 2:
        return 0.0
    total = float(probabilities.sum())
    sum_squares = float(np.dot(probabilities, probabilities))
    mean_pair = (total * total - sum_squares) / (count * (count - 1))
    kernel_sum = sum(
        (count - separation) * _contact_kernel(separation)
        for separation in range(1, count)
    )
    return float(mean_pair * kernel_sum)


def _short_range_contact(probabilities: np.ndarray) -> float:
    total = 0.0
    for separation in range(1, min(SHORT_RANGE_MAX, len(probabilities) - 1) + 1):
        total += _contact_kernel(separation) * float(
            np.sum(probabilities[:-separation] * probabilities[separation:])
        )
    return float(total)


def _linker_buffer(probabilities: np.ndarray) -> float:
    """Contact-weighted weak-field buffer between strong sites.

    A pair contributes when its contour separation lies in the linker range.
    The intermediate positions are scored by ``1 - p``; thus low physical
    interaction between two sticker-like endpoints is rewarded without using
    an explicit A count or a hand-coded motif.
    """
    total = 0.0
    normalization = 0.0
    for left in range(len(probabilities)):
        for right in range(left + LINKER_MIN_SEPARATION, len(probabilities)):
            separation = right - left
            if separation > LINKER_MAX_SEPARATION:
                break
            pair_weight = (
                probabilities[left]
                * probabilities[right]
                * _contact_kernel(separation)
            )
            if pair_weight <= 0:
                continue
            between = probabilities[left + 1 : right]
            if len(between) == 0:
                continue
            buffer_quality = float(np.mean(1.0 - between))
            total += pair_weight * buffer_quality
            normalization += pair_weight
    return float(total / normalization) if normalization > 0 else 0.0


def interaction_spacing_features(sequence: str) -> InteractionSpacingFeatures:
    """Calculate the two new physical descriptors and diagnostics."""
    seq = normalize_sequence(sequence)
    if len(seq) < 3:
        return InteractionSpacingFeatures(*(0.0 for _ in range(8)))

    sites = physical_site_profile(seq)
    probabilities = soft_sticker_probability(sites)
    sticker_mass = float(probabilities.sum())
    cooperative_power = float(np.power(probabilities, LOCAL_POWER_EXPONENT).sum())

    # C_interaction is extensive: chain length and the number of cooperative
    # local codes remain part of the physical signal rather than being divided
    # out as a nuisance covariate.
    c_interaction = cooperative_power

    total_contact = _pair_contact(probabilities)
    short_contact = _short_range_contact(probabilities)
    linker_buffer = _linker_buffer(probabilities)
    expected_contact = _expected_random_contact(probabilities)
    contact_enrichment = (
        total_contact / expected_contact if expected_contact > 0 else 0.0
    )
    short_fraction = short_contact / total_contact if total_contact > 0 else 0.0

    # The first term rewards a weak linker between interaction endpoints; the
    # second term suppresses contact dominated by immediate neighbors.
    c_spacing = linker_buffer - short_fraction

    return InteractionSpacingFeatures(
        C_interaction=float(c_interaction),
        C_spacing=float(c_spacing),
        sticker_mass=sticker_mass,
        cooperative_sticker_power=cooperative_power,
        short_range_contact=short_contact,
        linker_buffer=linker_buffer,
        contact_enrichment=float(contact_enrichment),
        sticker_site_count=float(np.sum(probabilities >= 0.5)),
    )


def interaction_spacing_feature_matrix(
    sequences: Iterable[str],
) -> np.ndarray:
    return np.vstack(
        [interaction_spacing_features(sequence).as_array() for sequence in sequences]
    )


def interaction_spacing_diagnostics(sequence: str) -> dict[str, object]:
    """Return per-position values for mechanistic inspection."""
    seq = normalize_sequence(sequence)
    sites = physical_site_profile(seq)
    probabilities = soft_sticker_probability(sites)
    output = interaction_spacing_features(seq).as_dict()
    output.update(
        {
            "sequence": seq,
            "site_profile": sites.tolist(),
            "soft_sticker_probability": probabilities.tolist(),
            "site_position_1based": list(range(2, len(seq))),
        }
    )
    return output

