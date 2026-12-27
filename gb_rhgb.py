"""Binary transient stability classification on one fixed source grid."""
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from augmentation import training_rows
from feature_extraction import Encoder
from granular_ball import fit_geometry

THRESHOLD = 0.5
METHODS = ("GB-RHGB", "per-record HGB", "Direct-14")
HGB_PARAMS = {
    "loss": "log_loss",
    "max_depth": 2,
    "max_iter": 100,
    "learning_rate": 0.05,
    "min_samples_leaf": 20,
    "l2_regularization": 0.1,
    "max_leaf_nodes": 31,
    "max_bins": 255,
    "max_features": 1.0,
    "early_stopping": False,
    "class_weight": None,
    "random_state": 142,
}


def check_model(model):
    if (any(model.get_params()[key] != value for key, value in HGB_PARAMS.items())
            or model.n_iter_ != 100 or model.n_features_in_ != 14 or model.classes_.tolist() != [0, 1]):
        raise ValueError("Invalid HGB recipe, feature count, class order, or tree count")


def fit_hgb(x, y, weights=None):
    with threadpool_limits(1):
        model = HistGradientBoostingClassifier(**HGB_PARAMS).fit(x, y, sample_weight=weights)
    check_model(model)
    return model


def probabilities(model, x):
    with threadpool_limits(1):
        p = model.predict_proba(np.ascontiguousarray(x).reshape(-1, 14))[:, 1].reshape(x.shape[:-1])
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid predicted probability")
    return p


@dataclass(frozen=True)
class GBRHGB:
    """A fitted encoder and one HGB. No source examples or balls are needed at inference."""

    encoder: Encoder
    model: HistGradientBoostingClassifier
    method: str
    n_balls: int
    n_fit_rows: int

    @classmethod
    def fit(cls, records, labels, *, method="GB-RHGB"):
        """Use only the complete, labeled source training subset, in its original order."""
        if method not in METHODS:
            raise ValueError(f"Choose one of {METHODS}")
        if np.ma.is_masked(labels):
            raise ValueError("Training labels must be observed")
        y = np.asarray(labels)
        if (y.shape != (len(records),) or y.dtype.kind not in "biuf"
                or not np.array_equal(np.unique(y), [0, 1])):
            raise ValueError("Provide one label per record and both classes (0 stable, 1 unstable)")
        y = y.astype(np.int64, copy=False)
        encoder = Encoder.fit(records)
        raw = np.ascontiguousarray([
            encoder.transform(record, endpoint=method == "Direct-14") for record in records
        ])
        if method == "GB-RHGB":
            scaler, partition = fit_geometry(raw, y)
            x_fit, y_fit, weights = training_rows(raw, y, scaler, partition)
            model = fit_hgb(x_fit, y_fit, weights)
            return cls(encoder, model, method, len(partition.centers), len(x_fit))
        return cls(encoder, fit_hgb(raw, y), method, 0, len(raw))

    def instability_probability(self, record) -> float:
        """Predict P(unstable) for one target record, without target adaptation."""
        x = self.encoder.transform(record, endpoint=self.method == "Direct-14")
        return float(probabilities(self.model, x))

    def predict(self, record) -> int:
        return int(self.instability_probability(record) >= THRESHOLD)

    def evaluation_probabilities(self, complete_records):
        """Return P(unstable) as [record, complete/mask0/mask1/mask2]."""
        x = np.asarray([
            self.encoder.transform_views(record, endpoint=self.method == "Direct-14")
            for record in complete_records
        ])
        if not len(x):
            raise ValueError("Empty evaluation set")
        return probabilities(self.model, x)
