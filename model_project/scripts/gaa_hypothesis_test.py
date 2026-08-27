"""Test whether a fixed physics window necessarily implies GAA enrichment."""

from __future__ import annotations

import argparse
from collections import Counter

import numpy as np

from .design_candidates import random_sequences
from .physics import physics_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=100_000)
    parser.add_argument("--delta-eps", type=float, nargs=2, default=(9.7, 10.3))
    parser.add_argument("--delta-stack", type=float, nargs=2, default=(-5.3, -4.7))
    parser.add_argument("--stack-mean", type=float, nargs=2, default=(0.92, 0.98))
    return parser.parse_args()


def in_range(value: float, bounds: tuple[float, float]) -> bool:
    return bounds[0] <= value <= bounds[1]


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(42)
    accepted: list[str] = []
    for sequence in random_sequences(rng, args.count, 20, 28):
        de, ds, sm = physics_features(sequence)
        if (
            in_range(de, tuple(args.delta_eps))
            and in_range(ds, tuple(args.delta_stack))
            and in_range(sm, tuple(args.stack_mean))
        ):
            accepted.append(sequence)
    distribution = Counter(sequence.count("GAA") for sequence in accepted)
    print(f"Scanned: {args.count:,}")
    print(f"Accepted: {len(accepted):,}")
    for count, frequency in sorted(distribution.items()):
        print(f"GAA={count}: {frequency}")


if __name__ == "__main__":
    main()
