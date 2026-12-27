"""Source-fitted trajectory statistics and the primary fixed masks (Eqs. 1–8).

One record is (voltage, angle), each matrix time by *available* channels.
Only the first 1,000 samples are read. Future samples and labels never enter
these transformations. The fixed masks are for retrospective evaluation only.
"""
from dataclasses import dataclass
import hashlib
import math

import numpy as np

WINDOW = 1_000
TAIL = 100
OMEGA = 0.25
EXTREME_CUTOFF = 99_999  # A numeric check; unrelated to the stability decision.
# Exact strings in the deterministic mask recipe. Changing either changes the masks.
PROTOCOL = 'GBH_r2_1_20261117'
STREAM = 'r22_source_pressure'
VIEWS = ((0.0, 0), (0.25, 0), (0.25, 1), (0.25, 2))


def _ordered_prefix(matrix):
    if np.ma.isMaskedArray(matrix) and np.ma.is_masked(matrix[:WINDOW]):
        raise ValueError("Pass only observed columns, without masked entries")
    raw = np.asarray(matrix)
    if (raw.ndim != 2 or raw.shape[0] < WINDOW or raw.shape[1] < 1
            or raw.dtype.kind not in "fiu"):
        raise ValueError("Expected a real [time >= 1000, channels >= 1] array")
    x = np.asarray(raw[:WINDOW], dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("Remove missing channels; observed samples must be finite")
    # Stable order even for repeated columns. Only within-record IDs are used.
    names = [hashlib.sha256(np.ascontiguousarray(x[:, j], dtype="<f8").tobytes()).hexdigest()
             for j in range(x.shape[1])]
    order = np.argsort(np.asarray(names), kind="stable")
    return x[:, order], [names[j] for j in order]


def _record(record):
    voltage, angle = record
    v, v_ids = _ordered_prefix(voltage)
    a, a_ids = _ordered_prefix(angle)
    return (v, a), (v_ids, a_ids)


def _mask(uids, modality, rate, index):
    # Reconstruct the archive's mask on the canonical channel order.
    n = len(uids)
    canonical = hashlib.sha256("|".join(uids).encode()).hexdigest()
    token = f"{PROTOCOL}|{modality}|{STREAM}|{float(rate):.12g}|{int(index)}|{canonical}"
    seed = int.from_bytes(hashlib.sha256(token.encode()).digest()[:8], "little")
    keep = np.ones(n, dtype=bool)
    removed = min(n - 1, math.floor(rate * n))
    keep[np.random.default_rng(seed).permutation(n)[:removed]] = False
    return keep


def _masks(ids, view):
    return tuple(_mask(names, m, *view) for m, names in enumerate(ids))


def fixed_views(record):
    """Yield complete, mask 0, mask 1 and mask 2 as actual pairs of arrays."""
    signals, ids = _record(record)
    for view in VIEWS:
        yield tuple(x[:, keep] for x, keep in zip(signals, _masks(ids, view)))


def _amplitude(waves, masks):
    values = []
    for x, mask in zip(waves, masks):
        observed = x[:, mask]
        absolute = np.abs(observed)
        values.extend([absolute.mean(), observed.std(), observed.min(), observed.max(),
                       absolute.max(), (absolute >= EXTREME_CUTOFF).mean()])
    return np.asarray(values, dtype=np.float64)


def _channel_stats(x):
    # Preserve the original reduction order and shape, including the 12 columns.
    # Only columns 0, 4, 6 and 11 enter the two spatial features.
    dx = np.diff(x, axis=0)
    return np.stack([
        x.mean(0), x.std(0), x.min(0), x.max(0), x[0], x[-1], x[-1] - x[0],
        np.abs(dx).mean(0), np.sqrt(np.square(dx).mean(0)), np.abs(dx).max(0),
        x[:TAIL].mean(0), x[-TAIL:].mean(0),
    ], axis=1)


@dataclass(frozen=True)
class Encoder:
    rms: float
    mean: float
    std: float
    channel_mean: np.ndarray
    channel_std: np.ndarray

    @classmethod
    def fit(cls, records):
        """Three passes over a replayable sequence of complete source records."""
        if not len(records):
            raise ValueError("Empty source set")
        sums = []
        count = 0
        widths = None
        for record in records:
            (x, a), _ = _record(record)
            shape = (x.shape[1], a.shape[1])
            if widths is not None and shape != widths:
                raise ValueError("Source records must have the same complete channel counts")
            widths = shape
            sums.append(float(np.square(x).sum()))
            count += x.size
        scale = max(math.sqrt(math.fsum(sums) / count), 1e-12)

        means, squares = [], []
        for record in records:
            x, _ = _ordered_prefix(record[0])
            transformed = np.arcsinh(x / scale)
            means.append(float(transformed.sum()))
            squares.append(float(np.square(transformed).sum()))
        mu = math.fsum(means) / count
        variance = math.fsum(squares) / count - mu * mu
        sd = max(math.sqrt(max(variance, 0.0)), 1e-12)

        moments = []
        for record in records:
            x, _ = _ordered_prefix(record[0])
            stats = _channel_stats((np.arcsinh(x / scale) - mu) / sd)
            moments.append((stats.mean(0), np.square(stats).mean(0)))
        a = np.asarray(moments)
        channel_mean = a[:, 0].mean(0)
        var = a[:, 1].mean(0) - channel_mean * channel_mean
        channel_std = np.maximum(np.sqrt(np.maximum(var, 0)), 1e-6)
        if not (np.isfinite([scale, mu, sd]).all() and
                np.isfinite([channel_mean, channel_std]).all()):
            raise FloatingPointError("Nonfinite source statistics")
        return cls(scale, mu, sd, channel_mean, channel_std)

    def _encode(self, signals, ids, views, endpoint):
        voltage = (np.arcsinh(signals[0] / self.rms) - self.mean) / self.std
        stats = _channel_stats(voltage)
        means, sd = self.channel_mean, self.channel_std
        standard = (stats - means) / sd
        # Centering does not affect spatial SD. Keep it for numerical parity.
        tail = (stats[:, 11] - stats[:, 4] - means[6]) / sd[6]
        x = np.empty((len(views), 14), dtype=np.float64)
        for v, view in enumerate(views):
            masks = _masks(ids, view)
            keep = masks[0]
            a = standard[keep]
            direct = a[:, [0, 6]].std(axis=0)
            x[v, :12] = _amplitude(signals, masks)
            if endpoint:  # Direct-14 differs only in its final coordinate.
                x[v, 12:] = direct
                continue
            last = voltage[-TAIL:, keep]
            residuals = (last - last.mean(axis=0, keepdims=True)) / sd[6]
            d_tail = float(tail[keep].std())
            tail_sq = d_tail * d_tail
            raw_var = float(residuals.var(axis=1).mean())
            x[v, 12:] = (direct[0], np.sqrt(tail_sq + OMEGA * raw_var))
        if not np.isfinite(x).all():
            raise FloatingPointError("Nonfinite encoded features")
        return x

    def transform(self, record, *, endpoint=False):
        """Encode a single observation with its available channels."""
        return self._encode(*_record(record), VIEWS[:1], endpoint)[0]

    def transform_views(self, record, *, endpoint=False):
        """Evaluate a complete record and the three fixed masks."""
        return self._encode(*_record(record), VIEWS, endpoint)
