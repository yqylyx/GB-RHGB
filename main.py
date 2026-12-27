"""Run an offline demo or one source-to-target evaluation on user-supplied arrays."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    # Use the study's single-thread setting before importing numerical libraries.
    os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

from evaluation import equal_weight_means, evaluate
from examples.synthetic_demo import toy_grids
from gb_rhgb import GBRHGB, METHODS


def load_grid(path):
    """Read numeric arrays only. Provide a preselected source subset for training."""
    with np.load(path, allow_pickle=False) as data:
        v, a, y = (data[key] for key in ("voltages", "angles", "labels"))
    if v.ndim != 3 or a.ndim != 3 or v.shape[:2] != a.shape[:2] or y.shape != (len(v),):
        raise ValueError("Expected [records,time,channels] arrays and [records] labels")
    return list(zip(v, a)), y


def report(name, model, target):
    records, y = target
    probabilities = model.evaluation_probabilities(records)
    result = evaluate(y, probabilities)
    for setting, m in result.items():
        print(f"{name:>8}  {setting:<9}  {m.macro_f1:8.3f}  {m.fnr:7.3f}  "
              f"{m.fpr:7.3f}  {m.fn:5d}  {m.fp:5d}")
    return result


def demo(method):
    print("Synthetic demonstration only. Scores are not paper results.")
    grids = toy_grids()
    transfers = []
    for source, (records, labels) in grids.items():
        # Toy records have no repeated groups. Use a fixed prefix, not a real grid split.
        n_train = 4 * len(records) // 5
        model = GBRHGB.fit(records[:n_train], labels[:n_train], method=method)
        print(f"Source {source}: {n_train} records, {model.n_balls} balls, "
              f"{model.n_fit_rows} fitting rows")
        for target, samples in grids.items():
            if target != source:
                transfers.append(report(f"{source}->{target}", model, samples))
    means = equal_weight_means(transfers)
    print("Mean macro-F1 (%) over six directions: "
          f"complete={means['complete']['macro_f1']:.3f}, "
          f"fixed25={means['fixed25']['macro_f1']:.3f}, "
          f"overall={means['overall_macro_f1']:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="complete source training subset (.npz)")
    parser.add_argument("--target", type=Path, help="complete target evaluation set (.npz)")
    parser.add_argument("--method", choices=METHODS, default="GB-RHGB")
    args = parser.parse_args()
    if (args.source is None) != (args.target is None):
        parser.error("provide both --source and --target, or omit both for synthetic data")
    if args.source is not None and args.source.resolve() == args.target.resolve():
        parser.error("source and target must be distinct")
    print(f"Method: {args.method} | rates in percent | masked counts summed over masks")
    print("Transfer  Setting    Macro-F1      FNR      FPR     FN     FP")
    if args.source is None:
        demo(args.method)
    else:
        source, y = load_grid(args.source)
        model = GBRHGB.fit(source, y, method=args.method)
        report("S->T", model, load_grid(args.target))


if __name__ == "__main__":
    main()
