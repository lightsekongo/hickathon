"""Combine plusieurs modèles par montée progressive (hill climbing) sur les prédictions hors pli.

Usage :
    python src/ensemble.py                       # considère tous les runs de outputs/oof/
    python src/ensemble.py --runs 1127_2201_lgbm 1127_2230_logreg 1128_0910_xgb

Principe : on part du meilleur modèle seul, puis on essaie d'ajouter chaque autre modèle
avec un poids. On garde l'ajout seulement s'il améliore le score hors pli. On recommence
jusqu'à ce que plus rien n'améliore. Comme tout se fait sur les prédictions hors pli,
le score affiché reste honnête (pas de fuite).
Écrit la soumission combinée dans outputs/submissions/ensemble_<date>.csv.
"""
import argparse
import json
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

import config
import metric
from features import add_features
from train import score, write_submission


def load_runs(run_ids):
    oof_dir, test_dir = config.OUTPUT_DIR / "oof", config.OUTPUT_DIR / "test"
    if not run_ids:
        run_ids = sorted(p.stem for p in oof_dir.glob("*.npy"))
    runs = {}
    for r in run_ids:
        oof = np.load(oof_dir / f"{r}.npy")
        test_path = test_dir / f"{r}.npy"
        runs[r] = (oof, np.load(test_path) if test_path.exists() else None)
    return runs


def main(args):
    train = pd.read_csv(config.FOLDS_FILE)
    if config.TASK == "regression":
        y, classes = train[config.TARGET].to_numpy(dtype=float), None
    else:
        enc = LabelEncoder()
        y = enc.fit_transform(train[config.TARGET])
        classes = enc.classes_

    runs = load_runs(args.runs)
    if len(runs) < 2:
        raise SystemExit("Il faut au moins deux runs dans outputs/oof/ pour combiner.")
    n_out = next(iter(runs.values()))[0].shape[1]
    rows = ~np.isnan(next(iter(runs.values()))[0]).any(axis=1)   # lignes évaluées (utile en découpage temporel)

    single = {r: score(y[rows], oof[rows], n_out) for r, (oof, _) in runs.items()}
    print("Score hors pli de chaque run :")
    for r, s in sorted(single.items(), key=lambda kv: kv[1], reverse=metric.GREATER_IS_BETTER):
        print(f"  {r:<35} {s:.5f}")

    best_run = max(single, key=single.get) if metric.GREATER_IS_BETTER else min(single, key=single.get)
    weights = {best_run: 1.0}
    blend = runs[best_run][0].copy()
    best = single[best_run]
    grid = np.linspace(0.05, 0.5, 10)

    improved = True
    while improved:
        improved = False
        candidate = None
        for r, (oof, _) in runs.items():
            for w in grid:
                trial = (1 - w) * blend + w * oof
                s = score(y[rows], trial[rows], n_out)
                if metric.is_better(s, best) and (candidate is None or metric.is_better(s, candidate[2])):
                    candidate = (r, w, s)
        if candidate:
            r, w, s = candidate
            weights = {k: v * (1 - w) for k, v in weights.items()}
            weights[r] = weights.get(r, 0) + w
            blend = (1 - w) * blend + w * runs[r][0]
            best, improved = s, True
            print(f"+ {r} (poids {w:.2f}) -> {s:.5f}")

    print(f"\nScore de l'ensemble : {best:.5f}   (meilleur modèle seul : {single[best_run]:.5f})")
    print("Poids finaux :")
    for r, w in sorted(weights.items(), key=lambda kv: -kv[1]):
        print(f"  {r:<35} {w:.3f}")

    if all(runs[r][1] is not None for r in weights):
        test_blend = sum(w * runs[r][1] for r, w in weights.items())
        test = add_features(pd.read_csv(config.TEST_FILE))
        stamp = datetime.now().strftime("%m%d_%H%M%S")
        write_submission(test_blend, classes, test, config.OUTPUT_DIR / "submissions" / f"ensemble_{stamp}.csv")
        (config.OUTPUT_DIR / "submissions" / f"ensemble_{stamp}.json").write_text(json.dumps(weights, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="*", default=None, help="run_id à combiner (par défaut : tous)")
    main(p.parse_args())
