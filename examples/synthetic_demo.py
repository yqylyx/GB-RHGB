"""Small deterministic toy signals for testing the interface.

No measured or simulator-exported trajectories, fitted statistics or checkpoints
are embedded here. Labels are generated alongside signals, not by a stability solver.
"""
import numpy as np


def make_grid(seed, buses, generators, n=60):
    """Generate paired [1000, buses] / [1000, generators] observations."""
    if min(buses, generators) < 1 or n < 2:
        raise ValueError("Provide at least one channel of each type and two records")
    rng = np.random.default_rng(seed)
    t = np.arange(1000, dtype=np.float64)[:, None] / 100
    labels = rng.permutation(np.arange(n) % 2)
    records = []
    for label in labels:
        stress = rng.normal(0.25 + 0.45 * label, 0.20)
        phase = rng.uniform(0, 2 * np.pi)
        dt = np.maximum(t - rng.uniform(0.3, 1.2), 0)
        response = 1 - np.exp(-1.1 * dt)
        ring = np.sin(2 * np.pi * rng.uniform(0.6, 1.4) * dt + phase)
        disturbance = response * (stress + 0.25 * ring * np.exp(-0.2 * dt))
        v = 1.0 - disturbance * rng.uniform(0.02, 0.35, (1, buses))
        v += rng.normal(0, 0.003, v.shape)
        a = (0.2 * ring + stress * dt) * rng.normal(0, 0.7, (1, generators))
        a += rng.normal(0, 0.01, a.shape)
        records.append((v, a))
    return records, labels


def toy_grids():
    return {
        "A": make_grid(101, 8, 4),
        "B": make_grid(202, 11, 5),
        "C": make_grid(303, 14, 6),
    }
