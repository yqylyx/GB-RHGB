"""Source-only feature scaling and label-pure granular balls (Eqs. 9–11)."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

DIM = 14
# The two numerical-check fractions are already bounded, so skip their asinh.
NONRATIO = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13]


def _check_x(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim < 1 or x.shape[-1] != 14 or not np.isfinite(x).all():
        raise ValueError("Expected finite 14-dimensional vectors")
    if ((x[..., [5, 11]] < 0) | (x[..., [5, 11]] > 1)).any():
        raise ValueError("Out-of-range numerical exceedance fraction")
    return x


def _compress(x, rms):
    z = x.copy()
    z[..., NONRATIO] = np.arcsinh(z[..., NONRATIO] / rms[NONRATIO])
    return z


@dataclass
class Scaler:
    rms: np.ndarray
    mean: np.ndarray
    std: np.ndarray

    def transform(self, x):
        values = _check_x(x)
        coords = (_compress(values, self.rms) - self.mean) / self.std
        if not np.isfinite(coords).all():
            raise ValueError("Nonfinite standardized source feature")
        return coords


@dataclass
class Partition:
    centers: np.ndarray
    labels: np.ndarray
    counts: np.ndarray
    memberships: np.ndarray
    radii: np.ndarray
    nearest_opposite: np.ndarray
    audit: dict


def _kmeans(k):
    # Each bisection starts from the same fixed random state.
    return KMeans(n_clusters=k, init="k-means++", n_init=10, max_iter=300,
                  tol=1e-4, random_state=5, algorithm="lloyd")


def _partition(z, y, groups, **audit):
    labels = np.array([y[ids[0]] for ids in groups], dtype=np.int64)
    counts = np.array([len(ids) for ids in groups], dtype=np.int64)
    memberships = np.full(len(z), -1, dtype=np.int64)
    centers = np.empty((len(groups), DIM))
    radii = np.empty_like(centers)
    for j, ids in enumerate(groups):
        if np.any(memberships[ids] != -1) or np.any(y[ids] != labels[j]):
            raise AssertionError("Overlapping or mixed sample-ball groups")
        memberships[ids] = j
        values = z[ids]
        centers[j] = values.mean(axis=0)
        radii[j] = np.sqrt(np.mean(np.square(values - centers[j]), axis=0))
    if np.any(memberships < 0) or counts.sum() != len(z):
        raise AssertionError("Source records lost during sample grouping")
    nearest = np.empty(len(groups))
    for label in (0, 1):
        member = labels == label
        nearest[member] = cKDTree(centers[~member]).query(centers[member], k=1)[0]
    return Partition(centers, labels, counts, memberships, radii, nearest,
                     dict(audit, groups=int(len(groups)), members=int(len(y)),
                          groups_by_label=np.bincount(labels, minlength=2).tolist(),
                          members_by_label=np.bincount(y, minlength=2).tolist(),
                          singleton_groups=int(np.count_nonzero(counts == 1)),
                          coincident_opposing_centers=int(np.count_nonzero(nearest == 0))))


def fit_geometry(raw, y):
    """Fit the map on complete source records. Partition row indices, not channels."""
    raw = _check_x(raw)
    y = np.asarray(y)
    if raw.ndim != 2 or y.shape != (len(raw),) or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("A binary source training cohort is required")
    y = y.astype(np.int64, copy=False)
    peak = np.abs(raw).max(axis=0)
    safe_peak = np.where(peak == 0, 1.0, peak)
    rms = np.maximum(1e-12, peak * np.sqrt(((raw / safe_peak) ** 2).mean(axis=0)))
    compressed = _compress(raw, rms)
    mean = compressed.mean(axis=0)
    std = np.where(np.ptp(compressed, axis=0) == 0, 1.0, compressed.std(axis=0, ddof=0))
    if not np.isfinite(std).all() or np.any(std <= 0):
        raise ArithmeticError("Invalid source column scales")
    scaler = Scaler(rms, mean, std)
    z = (compressed - mean) / std

    groups = []
    unresolved_mixed, unresolved_rows, max_depth = 0, 0, 0
    pending = [(np.arange(len(raw)), 0)]
    with threadpool_limits(limits=1):
        while pending:
            indices, depth = pending.pop()
            labels = y[indices]
            if np.any(labels != labels[0]):
                values = z[indices]
                if not np.all(values == values[0]):
                    split = _kmeans(2).fit_predict(values)
                    left, right = indices[split == 0], indices[split == 1]
                    if len(left) and len(right):
                        children = sorted((left, right), key=lambda a: a[0], reverse=True)
                        pending.extend((child, depth + 1) for child in children)
                        continue
                # Purity 1 cannot geometrically separate conflicting identical coordinates.
                # Keep both classes at that location so neither class's mass is changed.
                unresolved_mixed += 1
                unresolved_rows += len(indices)
                groups.extend(sorted((indices[labels == 0], indices[labels == 1]), key=lambda a: a[0]))
            else:
                groups.append(indices)
            max_depth = max(depth, max_depth)
    return scaler, _partition(z, y, groups, construction="purity 1 split",
                              unsplittable_mixed_leaves=unresolved_mixed,
                              unsplittable_mixed_members=unresolved_rows, max_depth=max_depth)
