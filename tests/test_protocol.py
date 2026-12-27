"""Offline regression checks. No access to experimental records or the network."""
from io import BytesIO
import os
import unittest

# Match the single-thread protocol in the standalone test process.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.metrics import f1_score

from augmentation import ALPHA, local_steps, training_rows
from evaluation import equal_weight_means, evaluate, paired_macro_f1_ci
from examples.synthetic_demo import make_grid
from feature_extraction import Encoder, OMEGA, fixed_views
from gb_rhgb import GBRHGB, HGB_PARAMS, THRESHOLD
from granular_ball import fit_geometry
from main import load_grid


class EncodingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, _ = make_grid(7, 6, 4, n=12)
        cls.encoder = Encoder.fit(cls.train)
        cls.test = make_grid(8, 9, 5, n=2)[0][0]

    def test_formula_and_endpoint_control(self):
        v, a = self.test
        x = self.encoder.transform(self.test)
        raw = []
        for m in (v, a):
            raw.extend([np.abs(m).mean(), m.std(), m.min(), m.max(), np.abs(m).max(), 0.0])
        assert_allclose(x[:12], raw, atol=1e-13)
        # Compute Eqs. (4)–(7) independently by pooling source bus statistics.
        source = np.stack([vi for vi, _ in self.train])
        scale = np.sqrt(np.mean(source**2))
        w = np.arcsinh(source / scale)
        u = (np.arcsinh(v / scale) - w.mean()) / w.std()
        us = (w - w.mean()) / w.std()
        q = (u - u[0]) / (us[:, -1] - us[:, 0]).std()
        win = q[-100:]
        offset = win.mean(0)
        fluctuation = (win - offset).var(1).mean()
        assert_allclose(win.var(1).mean(), offset.var() + fluctuation, atol=1e-13)
        assert_allclose(x[12], u.mean(0).std() / us.mean(1).std(), rtol=1e-10)
        assert_allclose(x[13], np.sqrt(offset.var() + 0.25 * fluctuation), rtol=1e-10)
        direct = self.encoder.transform(self.test, endpoint=True)
        assert_array_equal(x[:13], direct[:13])
        assert_allclose(direct[13], q[-1].std(), rtol=1e-10)

    def test_order_masks_and_duplicate_columns(self):
        v, a = self.test
        v = np.column_stack((v, v[:, 0]))
        all_views = self.encoder.transform_views((v, a))
        assert_array_equal(all_views, self.encoder.transform_views((v[:, ::-1], a[:, ::-1])))
        for i, record in enumerate(fixed_views((v, a))):
            sizes = tuple(m.shape[1] for m in record)
            self.assertEqual(sizes, (10, 5) if i == 0 else (8, 4))
            assert_array_equal(all_views[i], self.encoder.transform(record))

    def test_first_1000_and_time_reversal(self):
        v, a = self.test
        x = self.encoder.transform((v, a))
        later = (np.vstack([v, 4 * v]), np.vstack([a, -a]))
        assert_array_equal(x, self.encoder.transform(later))
        reversed_end = np.concatenate((v[:-100], v[-100:][::-1]))
        assert_allclose(x[13], self.encoder.transform((reversed_end, a))[13], rtol=1e-12)

    def test_single_channel_and_cutoff(self):
        v, a = (m[:, :1].copy() for m in self.test)
        v[:2] = [[99999.0], [-99999.0]]
        a[0] = 99998.0
        x = self.encoder.transform((v, a))
        assert_array_equal(x[[5, 11, 12, 13]], [0.002, 0, 0, 0])

    def test_reject_incomplete_inputs(self):
        v, a = self.test
        masked = np.ma.array(v, mask=False)
        masked.mask[0, 0] = True
        for bad in (v[:999], v[:, :0], v * np.nan, masked):
            with self.assertRaises(ValueError):
                self.encoder.transform((bad, a))
        with self.assertRaises(ValueError):
            self.encoder.transform((v, a[:, :0]))
        with self.assertRaises(ValueError):
            Encoder.fit([self.train[0], self.test])


class BallTests(unittest.TestCase):
    def test_pure_balls_symmetric_supports_and_weights(self):
        rng = np.random.default_rng(13)
        x = rng.normal(size=(60, 14))
        x[:, [5, 11]] = 0
        y = np.repeat([0, 1], 30)
        x[:, 0] += 6 * y
        scale, balls = fit_geometry(x, y)
        assert_array_equal(balls.labels[balls.memberships], y)
        steps = local_steps(balls)
        self.assertTrue(np.any(steps > 0))
        self.assertTrue(np.all(np.linalg.norm(steps, axis=1) <=
                               ALPHA * balls.nearest_opposite / 2 + 1e-14))
        rows, y_fit, weights = training_rows(x, y, scale, balls)
        self.assertEqual(rows.shape, (29 * len(x), 14))
        assert_array_equal(y_fit, np.tile(y, 29))
        assert_array_equal(rows[:len(x)], x)
        mass = weights.reshape(29, len(x))
        assert_allclose(mass.sum(axis=0), 1.0, atol=1e-14, rtol=0)
        assert_allclose(mass[0], 0.5)
        assert_allclose(mass[1:], 1 / 56)
        supports = scale.transform(rows.reshape(29, len(x), 14))
        shift = supports - supports[0]
        assert_allclose(shift[1::2], -shift[2::2], atol=2e-14)
        for j in range(14):
            assert_allclose(shift[2 + 2*j], steps[balls.memberships, j, None] * np.eye(14)[j],
                            atol=2e-14)
        assert_allclose(np.einsum("bn,bnd->nd", mass, shift), 0, atol=2e-14)

    def test_conflicting_labels_and_singletons(self):
        x = np.zeros((2, 14))
        y = np.array([0, 1])
        scale, balls = fit_geometry(x, y)
        assert_array_equal(balls.counts, [1, 1])
        assert_array_equal(balls.nearest_opposite, [0, 0])
        assert_array_equal(local_steps(balls), np.zeros_like(x))
        assert_array_equal(training_rows(x, y, scale, balls)[0], np.tile(x, (29, 1)))


class PipelineTests(unittest.TestCase):
    def test_settings_and_independent_decisions(self):
        data, labels = make_grid(45, 8, 5, n=40)
        test = make_grid(46, 7, 4, n=2)[0]
        self.assertEqual((THRESHOLD, ALPHA, OMEGA), (0.5, 0.25, 0.25))
        self.assertEqual(HGB_PARAMS, dict(
            loss="log_loss", max_depth=2, max_iter=100, learning_rate=0.05,
            min_samples_leaf=20, l2_regularization=0.1, max_leaf_nodes=31,
            max_bins=255, max_features=1.0, early_stopping=False, class_weight=None,
            random_state=142,
        ))
        for method in ("GB-RHGB", "per-record HGB", "Direct-14"):
            model = GBRHGB.fit(data, labels, method=method)
            self.assertEqual(model.n_fit_rows, (29 if method == "GB-RHGB" else 1) * len(data))
            self.assertEqual(model.model.n_iter_, 100)
            p = model.evaluation_probabilities(test)
            assert_array_equal(p, model.evaluation_probabilities(test[::-1])[::-1])
            for i, visible in enumerate(fixed_views(test[0])):
                self.assertEqual(model.instability_probability(visible), p[0, i])
            self.assertEqual(model.predict(test[0]), int(p[0, 0] >= 0.5))
        with self.assertRaises(ValueError):
            GBRHGB.fit(data, np.zeros(len(data)))

    def test_metrics_threshold_and_equal_weights(self):
        y = np.array([0, 0, 0, 1, 1])
        p = np.array([[0, 0, 1, 0], [0.5, 0, 1, 0], [0, 0, 0, 1],
                      [0.5, 1, 0, 0], [1, 1, 0, 1]])
        score = evaluate(y, p)
        self.assertEqual((score["complete"].fn, score["complete"].fp), (0, 1))
        loss = score["fixed25"]
        self.assertEqual((loss.fn, loss.fp), (3, 3))
        assert_allclose([loss.fnr, loss.fpr], [50, 100 / 3])
        refs = [f1_score(y, row >= 0.5, average="macro") for row in p[:, 1:].T]
        assert_allclose(loss.macro_f1, 100 * np.mean(refs))
        other = evaluate(np.array([0, 1]), np.array([[0] * 4, [1] * 4]))
        means = equal_weight_means([score, other] * 3)
        expected = (score["complete"].macro_f1 + loss.macro_f1 + 200) / 4
        assert_allclose(means["overall_macro_f1"], expected)

    def test_six_direction_group_bootstrap(self):
        # Each toy group mixes labels; candidate perfect, reference reversed.
        truth = np.array([0, 1, 0, 1, 1, 0])
        targets = {i: (truth, [1, 1, 2, 2, 3, 3]) for i in (10, 20, 30)}
        p = np.repeat(truth[:, None], 4, axis=1)
        a = {(s, t): p for s in targets for t in targets if s != t}
        b = {pair: 1 - x for pair, x in a.items()}
        result = paired_macro_f1_ci(targets, a, b)
        assert_allclose([result[k] for k in ("value", "low", "high")], 100)
        self.assertEqual(paired_macro_f1_ci(targets, a, a), dict(value=0, low=0, high=0))
        with self.assertRaises(ValueError):
            paired_macro_f1_ci(targets, a, {})

    def test_numeric_npz_interface_in_memory(self):
        records, labels = make_grid(66, 5, 3, n=3)
        buf = BytesIO()
        v, a = zip(*records)
        np.savez(buf, voltages=v, angles=a, labels=labels)
        buf.seek(0)
        loaded, y = load_grid(buf)
        assert_array_equal(y, labels)
        assert_array_equal(loaded[1][0], v[1])
        assert_array_equal(loaded[2][1], a[2])


if __name__ == "__main__":
    unittest.main()
