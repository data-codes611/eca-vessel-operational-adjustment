"""Exploratory crossing-event estimates; all reported effects are descriptive."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def softmax(values):
    values = np.exp(values - np.max(values))
    return values / values.sum()


def local_jump(distance, speed, cutoff, bandwidth, donut):
    x = np.asarray(distance) - cutoff
    y = np.asarray(speed)
    keep = (np.abs(x) < bandwidth) & (np.abs(x) >= donut)
    x, y = x[keep], y[keep]
    inside = x >= 0
    if min(inside.sum(), (~inside).sum()) < 5:
        return None
    if min(np.ptp(x[inside]), np.ptp(x[~inside])) < 0.2:
        return None
    design = np.column_stack([np.ones(len(x)), inside, x, x * inside])
    weights = np.sqrt(1 - np.abs(x) / bandwidth)
    coefficients, _, rank, _ = np.linalg.lstsq(design * weights[:, None], y * weights, rcond=None)
    if rank != 4:
        return None
    return float(coefficients[1]), len(x)


def main():
    from operational import main as run_operational_analysis
    run_operational_analysis()


if __name__ == "__main__":
    main()
