# GB-RHGB

[中文说明](README_zh.md)

**Transient stability assessment across power grids: Trajectory statistics and granular-ball augmentation**

GB-RHGB classifies one disturbance record using the available bus voltages and generator rotor angles. All reference statistics, granular balls and model parameters are fitted on a single source grid. Inference needs only the fitted encoder and classifier. No channel mapping, imputation or target adaptation is required.

This release covers the proposed method, the two controls for separating representation and augmentation effects, and the primary complete and fixed-mask evaluation. It omits the original simulation records, split identifiers, fitted models and predictions. The example uses artificial signals generated in memory. Its scores illustrate the software and cannot reproduce the paper's numerical results.

## Run the demonstration

Use a Python 3.10 environment. The implementation was checked with Python 3.10.20 and the versions in [requirements.txt](requirements.txt). Run these commands from this directory in an activated environment.

```bash
python -m pip install -r requirements.txt
python -B main.py
python -B -m unittest discover -s tests -v
```

The demo generates three toy grids with different numbers of channels and 60 records each. It fits once on the first 48 records of each source and scores all 60 records of each other grid. It prints six transfers under two settings. Each GB-RHGB fit uses 1,392 weighted rows. The scripts write no datasets, checkpoints or prediction files.

To compare the two controls on the same signals, run

```bash
python -B main.py --method Direct-14
python -B main.py --method "per-record HGB"
```

| Method | Feature 14 | Source training |
| --- | --- | --- |
| Direct-14 | Spatial SD of the normalized endpoint change | One row per record |
| per-record HGB | End-of-window voltage statistic | One row per record |
| GB-RHGB | End-of-window voltage statistic | Original anchor and 28 weighted support points |

## Classify a single target record

Each record is a pair of time-by-channel arrays. For unavailable channels, remove the corresponding columns and retain at least one voltage and one angle. The example removes one channel of each type for the single prediction, then uses complete targets for the separate mask evaluation.

```python
from examples.synthetic_demo import toy_grids
from gb_rhgb import GBRHGB
from evaluation import evaluate

grids = toy_grids()
source, y_train = grids["A"]
target, y_test = grids["B"]
model = GBRHGB.fit(source[:48], y_train[:48])

v, a = target[0]
observed = (v[:, 1:], a[:, 1:])
print(model.instability_probability(observed), model.predict(observed))

p = model.evaluation_probabilities(target)
print(evaluate(y_test, p))
```

`predict` returns 1 for instability when the predicted probability is at least 0.50 and 0 otherwise. Target labels enter only the scoring step.

## Evaluate your own arrays

Keep private data outside the repository. Supply two distinct numeric NumPy archives. The command runs one directed transfer.

```bash
python -B main.py --source ../private/source_train.npz --target ../private/target.npz
```

| Key | Shape | Meaning |
| --- | --- | --- |
| `voltages` | `(N, T, B)` | Bus voltages, at least one bus |
| `angles` | `(N, T, G)` | Generator rotor angles, at least one generator |
| `labels` | `(N,)` | 0 stable, 1 unstable. Both classes are needed in each file. |

- Use aligned, finite, real-valued observations at 100 Hz with compatible units across grids. The encoder reads the first 1,000 samples (10 s) from the start of each record. The last 100 samples of that window form the 1 s tail. No fault-clearance alignment is assumed.
- Supply a complete, preselected training subset for the source in its original order and complete evaluation records for the target. Channel counts can differ across grids. A file uses fixed dimensions. For variable channel counts across observations, use the single-record API.
- The CLI does not construct a split. The study kept records with identical input or full simulation trajectories in the same group during source splitting. The prefix split is specific to the toy example.
- Use numeric arrays only. Pickle loading is disabled. Intermittent gaps, missing modalities and nonfinite values in the observation window are unsupported.

## Implementation and fixed settings

| Module | Computation |
| --- | --- |
| [feature_extraction.py](feature_extraction.py) | Six statistics per measurement type, plus two spatial voltage features. Population SD is used. Feature 14 combines the spatial variance of persistent offsets with the mean spatial variance of residual fluctuations, taking the square root after weighting the latter by ω = 0.25. |
| [granular_ball.py](granular_ball.py) | Source scaling and recursive two-means splitting to purity 1. Lloyd iterations, k-means++ initialization, 10 starts, at most 300 iterations, tolerance 1e-4, seed 5. Identical vectors with conflicting labels are separated by label. |
| [augmentation.py](augmentation.py) | Within-ball dispersion sets the relative axial steps. The nearest opposite-class center limits their magnitude. α = 0.25. Anchor weight 1/2, each symmetric support weight 1/56. Zero-step rows are retained. |
| [gb_rhgb.py](gb_rhgb.py) | HGB with log loss, 100 iterations, depth 2, learning rate 0.05, minimum leaf size 20, L2 penalty 0.1, at most 31 leaves and 255 bins. All features, no early stopping or class reweighting, seed 142. |
| [evaluation.py](evaluation.py) | Per-mask scores, equally weighted directions and paired trajectory-group bootstrap intervals. |

The two numerical-check fractions (features 6 and 12) remain in the 14-axis weight allocation. The two coefficients ω and α control different operations. Support points are training features, not new simulator runs. The scikit-learn version and repeated rows matter for histogram binning.

## Evaluation conventions

`evaluation_probabilities` returns an `(N, 4)` array ordered as complete, mask 0, mask 1, mask 2. Each fixed mask removes `floor(0.25 × channel count)` channels separately for each measurement type. Deterministic masks depend on the observed trajectories. Their identifiers in the code are part of the sampling recipe.

`evaluate` returns macro-F1, FNR and FPR in percent. Under fixed loss, the rates are averaged across the three masks after separate scoring. FN and FP are summed. `equal_weight_means` gives each transfer equal weight. The overall mean spans six directions and two settings.

`paired_macro_f1_ci(targets, candidate, reference)` reports the overall macro-F1 difference in percentage points with a paired 95% percentile interval. Supply three nonnegative integer grid IDs in source order. Map each ID to `(labels, group_ids)` in `targets` and all six `(source_id, target_id)` pairs to row-aligned `(N, 4)` probabilities in both method dictionaries. Each of 2,000 draws resamples whole trajectory groups within a target, using the same draw for both methods, incoming directions and masks. Group IDs must come from the evaluation protocol.

External baselines, parameter search, nested loss curves, channel-swap diagnostics and sensitivity sweeps are outside this release.
