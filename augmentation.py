"""Record-anchored local perturbations and weights (Eqs. 12–15)."""
import numpy as np

from granular_ball import DIM, NONRATIO, Partition, Scaler

SUPPORTS = 2 * DIM
EPS = 1e-12
ALPHA = 0.25


def local_steps(partition: Partition) -> np.ndarray:
    """One vector of nonnegative axial steps for each source ball."""
    alpha = ALPHA
    norms = np.linalg.norm(partition.radii, axis=1)
    factor = np.minimum(1, 0.5 * partition.nearest_opposite / (norms + EPS))
    radii = (alpha * factor[:, None]) * partition.radii
    return radii


def _inverse_column(z, scaler, dim):
    compressed = z * scaler.std[dim] + scaler.mean[dim]
    if dim in NONRATIO:
        return np.sinh(compressed) * scaler.rms[dim]
    return compressed


def training_rows(raw, y, scaler: Scaler, partition: Partition):
    """Return the exact 29 blocks used by HGB: originals, then −/+ for each axis.

    Map only the changed feature back from standardized space. In particular,
    zero-step supports and the other 13 coordinates stay bitwise unchanged.
    """
    anchors = np.asarray(raw, dtype=np.float64)
    labels = np.asarray(y)
    if anchors.shape != (len(labels), DIM) or labels.shape != partition.memberships.shape:
        raise ValueError("Expected the source rows used to build this partition")
    if not np.array_equal(labels, partition.labels[partition.memberships]):
        raise ValueError("Labels do not match the fitted partition")
    masses = np.ones(len(labels))
    z = scaler.transform(anchors)
    radii = local_steps(partition)[partition.memberships]
    supports = np.empty((SUPPORTS + 1, len(z), DIM))
    supports[:] = anchors
    for dim in range(DIM):
        shift = radii[:, dim]
        moved = shift != 0
        for offset, sign in enumerate((-1, 1)):
            col = supports[1 + 2 * dim + offset, :, dim]
            col[moved] = _inverse_column(z[moved, dim] + sign * shift[moved], scaler, dim)
    weights = np.empty((SUPPORTS + 1, len(z)))
    weights[0] = 0.5 * masses
    weights[1:] = (0.5 / SUPPORTS) * masses
    if not np.isfinite(supports).all():
        raise ArithmeticError("Nonfinite HGB envelope in physical coordinates")
    np.testing.assert_allclose(weights.sum(axis=0), masses, rtol=1e-14, atol=0)
    return supports.reshape(-1, DIM), np.tile(labels, SUPPORTS + 1), weights.ravel()
