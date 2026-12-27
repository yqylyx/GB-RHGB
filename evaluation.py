"""Transfer metrics and paired group bootstrap for complete and fixed-mask observations."""
from dataclasses import dataclass
from math import fsum

import numpy as np
from scipy.sparse import csr_matrix

from gb_rhgb import THRESHOLD


@dataclass(frozen=True)
class Metrics:
    """Rates in percent. Counts are integers, summed over masks for the loss setting."""

    macro_f1: float
    fnr: float
    fpr: float
    fn: int
    fp: int


def _truth(labels):
    if np.ma.is_masked(labels):
        raise ValueError("Evaluation labels must be observed")
    y = np.asarray(labels)
    if y.ndim != 1 or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Expected both binary labels in record order")
    return y.astype(np.int8, copy=False)


def _decisions(probabilities, n):
    if np.ma.is_masked(probabilities):
        raise ValueError("Missing evaluation probabilities")
    p = np.asarray(probabilities, dtype=np.float64)
    if (p.shape != (n, 4) or not np.isfinite(p).all()
            or np.any((p < 0) | (p > 1))):
        raise ValueError("Expected probabilities of shape (records, 4) in [0, 1]")
    return p >= THRESHOLD


def evaluate(labels, probabilities):
    """Score one transfer. Each mask has its own confusion matrix and macro-F1."""
    y = _truth(labels)
    code = 2 * y[:, None] + _decisions(probabilities, len(y))
    tn, fp, fn, tp = (np.sum(code == i, axis=0) for i in range(4))
    f1_stable = 2 * tn / (2 * tn + fp + fn)
    f1_unstable = 2 * tp / (2 * tp + fp + fn)
    f1 = (f1_stable + f1_unstable) / 2
    fnr = fn / (fn + tp)
    fpr = fp / (fp + tn)

    def summarize(index):
        return Metrics(
            float(100 * f1[index].mean()), float(100 * fnr[index].mean()),
            float(100 * fpr[index].mean()), int(fn[index].sum()), int(fp[index].sum()),
        )

    return {"complete": summarize(slice(0, 1)), "fixed25": summarize(slice(1, 4))}


def equal_weight_means(transfers):
    """Average rates over directions, without weighting by the target record count."""
    transfers = tuple(transfers)
    if not transfers:
        raise ValueError("At least one transfer is required")
    means = {
        setting: {
            key: fsum(getattr(t[setting], key) for t in transfers) / len(transfers)
            for key in ("macro_f1", "fnr", "fpr")
        }
        for setting in ("complete", "fixed25")
    }
    means["overall_macro_f1"] = fsum(
        t[setting].macro_f1 for t in transfers for setting in ("complete", "fixed25")
    ) / (2 * len(transfers))
    return means


def _group_matrix(y, inverse, predictions):
    n_group = int(inverse.max()) + 1
    stable, unstable = y == 0, y == 1
    counts = [np.bincount(inverse[mask], minlength=n_group) for mask in (stable, unstable)]
    for decisions in predictions:
        for view in decisions.T:
            counts.extend(np.bincount(inverse[errors], minlength=n_group)
                          for errors in (stable & view, unstable & ~view))
    return csr_matrix(np.vstack(counts))


def _interval(values):
    lower, upper = np.quantile(values[1:], [0.025, 0.975])
    return dict(value=float(values[0]), low=float(lower), high=float(upper))


def _resample_target(y, group_ids, decisions, target_id):
    """One common group draw for every incoming transfer, method and mask."""
    _, inverse, sizes = np.unique(group_ids, return_inverse=True, return_counts=True)
    matrix = _group_matrix(y, inverse, decisions)
    repeats = 2_000
    rng = np.random.default_rng(np.random.SeedSequence([142, int(target_id)]))
    n_models = len(decisions)
    out = np.empty((repeats + 1, n_models, 2))
    for begin in range(0, repeats + 1, 32):
        end = min(begin + 32, repeats + 1)
        weights = np.empty((len(sizes), end - begin), dtype=float)
        for i, draw in enumerate(range(begin, end)):
            if draw == 0:
                weights[:, i] = 1
            else:
                selected = rng.integers(len(sizes), size=len(sizes))
                weights[:, i] = np.bincount(selected, minlength=len(sizes))
        counts = (matrix @ weights).T
        errors = counts[:, 2:].reshape(end - begin, n_models, 4, 2)
        fp, fn = errors[..., 0], errors[..., 1]
        tn = counts[:, 0, None, None] - fp
        tp = counts[:, 1, None, None] - fn
        # A bootstrap draw can contain just one class. Use zero for undefined F1.
        fs = _ratio(2 * tn, 2 * tn + fp + fn)
        fu = _ratio(2 * tp, 2 * tp + fp + fn)
        f1 = (fs + fu) / 2
        out[begin:end, :, 0] = 100 * f1[:, :, 0]
        out[begin:end, :, 1] = 100 * f1[:, :, 1:].mean(axis=-1)
    return out


def _ratio(a, b):
    return np.divide(a, b, out=np.zeros_like(a), where=b != 0)


def paired_macro_f1_ci(targets, candidate, reference):
    """Overall candidate minus reference in percentage points, paired 95% CI.

    targets maps three distinct nonnegative integer IDs to (labels, group_ids).
    Use source order for the keys. The probability dictionaries each map all
    (source_id, target_id) pairs to [record, 4] arrays in target row order.
    Only the evaluation groups are resampled. No model is fitted here.
    """
    if len(targets) != 3 or any(not isinstance(t, (int, np.integer)) or t < 0 for t in targets):
        raise ValueError("Use three distinct nonnegative integer grid IDs")
    pairs = [(s, t) for s in targets for t in targets if s != t]
    if set(pairs) != set(candidate) or set(pairs) != set(reference):
        raise ValueError("Provide all six directed transfers for each method")
    total = np.zeros((2_001, 2))
    for t in sorted(targets):
        labels, group_ids = targets[t]
        y = _truth(labels)
        ids = np.asarray(group_ids)
        if (np.ma.is_masked(group_ids) or ids.shape != y.shape or ids.dtype.kind not in "iuUS"
                or any(not str(x).strip() for x in ids)):
            raise ValueError("Provide one integer or nonempty string group ID per target record")
        decisions = []
        for pair in pairs:
            if pair[1] == t:
                for bank in (candidate, reference):
                    decisions.append(_decisions(bank[pair], len(y)))
        draws = _resample_target(y, ids, decisions, t)
        for j in range(0, len(decisions), 2):
            total += draws[:, j:j+2].sum(axis=-1) / (2 * len(pairs))
    return _interval(total[:, 0] - total[:, 1])

