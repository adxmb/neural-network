"""How often is the model right, for each level of confidence?

Uses speaker-grouped cross-validation, so every clip is scored by a model that
never saw its speaker. It does not change any model file.

Run:
    python scripts/calibration.py --features-file experiments/emb_onnx.npz \
        --layer 0 --accents american english scottish irish australian \
        new-zealand canadian south-asian filipino
"""
import argparse

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from accent_recognition.embeddings import load_embeddings
from accent_recognition.model import NeuralNetwork, Standardiser

BINS = [0.0, 0.25, 0.35, 0.45, 0.55, 0.70, 1.01]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features-file", required=True)
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--accents", nargs="+", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--folds", type=int, default=5)
    args = p.parse_args()

    X, y, groups, classes = load_embeddings(args.features_file, args.layer, args.accents)
    confidence = np.zeros(len(y))
    correct = np.zeros(len(y), dtype=bool)

    outer = StratifiedGroupKFold(args.folds, shuffle=True, random_state=args.seed)
    for train, test in outer.split(X, y, groups):
        inner = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args.seed)
        fit, val = next(inner.split(X[train], y[train], groups[train]))
        fit, val = train[fit], train[val]
        scaler = Standardiser().fit(X[fit])
        net = NeuralNetwork(X.shape[1], 64, len(classes), lr=0.05, l2=0.1, seed=args.seed)
        net.fit(scaler.transform(X[fit]), y[fit], scaler.transform(X[val]), y[val],
                epochs=300, patience=30, verbose=False, balanced=True)
        probs = net.predict_proba(scaler.transform(X[test]))
        confidence[test] = probs.max(axis=1)
        correct[test] = probs.argmax(axis=1) == y[test]

    print(f"{len(y)} clips, {len(classes)} classes, chance {1 / len(classes):.3f}")
    print(f"overall accuracy {correct.mean():.3f}\n")
    print("confidence      clips   share   accuracy")
    for low, high in zip(BINS[:-1], BINS[1:]):
        mask = (confidence >= low) & (confidence < high)
        if mask.sum() == 0:
            continue
        top = "1.00" if high > 1 else f"{high:.2f}"
        print(f"{low:.2f} to {top}   {mask.sum():5d}   {mask.mean():5.1%}   {correct[mask].mean():6.1%}")
    print()
    for t in (0.35, 0.40, 0.45, 0.50):
        mask = confidence < t
        print(f"warning below {t:.2f}: shown for {mask.mean():5.1%} of clips; "
              f"accuracy there {correct[mask].mean():.1%}, above {correct[~mask].mean():.1%}")


if __name__ == "__main__":
    main()