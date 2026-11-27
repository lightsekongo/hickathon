"""Entraîne un modèle en validation croisée sur les plis communs.

Usage :
    python src/train.py --model lgbm --note "baseline variables brutes"
    python src/train.py --model logreg --author jamel
    python src/train.py --model lgbm --seeds 42 43 44 --full    # version finale

Ce que fait le script :
1. applique add_features() au train et au test,
2. pour chaque pli : ajuste préparation + modèle sur les autres plis, prédit le pli,
3. affiche le score de chaque pli, la moyenne et l'écart-type (le chiffre à comparer),
4. sauvegarde les prédictions hors pli (outputs/oof/) et test (outputs/test/) pour l'ensemble,
5. ajoute une ligne au journal outputs/experiments.csv,
6. écrit un fichier de soumission dans outputs/submissions/.

Avec --full, le modèle final est réentraîné sur 100 % du train pour la soumission.
"""
import argparse
import getpass
import json
import time
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

import config
import metric
from features import add_features, build_preprocessor, describe_columns, feature_columns
from models import available_models, get_model


def load_data():
    if not config.FOLDS_FILE.exists():
        raise SystemExit("Données préparées introuvables : lance d'abord  python src/prepare_data.py")
    read = lambda p: pd.read_parquet(p) if str(p).endswith(".parquet") else pd.read_csv(p)
    train = add_features(read(config.FOLDS_FILE))
    test_path = getattr(config, "TEST_PARQUET", config.TEST_FILE)
    test = add_features(read(test_path)) if test_path.exists() else None
    return train, test


def set_seed(model, seed):
    params = model.get_params()
    if "random_state" in params:
        model.set_params(random_state=seed)
    return model


def predict(pipe, X):
    if config.TASK == "regression":
        return pipe.predict(X)
    return pipe.predict_proba(X)


def score(y_true, p, n_out):
    """Score officiel ; p a la forme (n, 1) en régression, (n, K) en classification."""
    if config.TASK == "regression":
        return metric.score(y_true, p.ravel())
    return metric.score(y_true, p, classes=np.arange(n_out))


def train_mask_for(folds, k):
    if config.FOLD_STRATEGY == "time":
        return folds < k      # seulement le passé (les lignes à -1 comprises)
    return folds != k


def run(args):
    train, test = load_data()
    cols = feature_columns(train)
    X, folds = train[cols], train["fold"].to_numpy()
    if test is not None:
        missing = [c for c in cols if c not in test.columns]
        if missing:
            raise SystemExit(f"Colonnes présentes dans le train mais absentes du test : {missing}. "
                             "Ajoute-les à DROP_COLS dans config.py (ce sont souvent des fuites).")
    X_test = test[cols] if test is not None else None

    if config.TASK == "regression":
        y, classes = train[config.TARGET].to_numpy(dtype=float), None
    else:
        encoder = LabelEncoder()
        y = encoder.fit_transform(train[config.TARGET])
        classes = encoder.classes_

    base_model, family = get_model(args.model)
    print(f"Modèle : {args.model} (préparation '{family}') · {len(cols)} variables · tâche {config.TASK}")
    if args.verbose:
        print(describe_columns(X, cols))

    n_out = 1 if config.TASK == "regression" else len(classes)
    oof = np.full((len(X), n_out), np.nan)
    test_pred = np.zeros((len(X_test), n_out)) if X_test is not None else None
    fold_ids = sorted(k for k in np.unique(folds) if k >= 0)
    fold_scores, train_scores = [], []
    start = time.time()

    for k in fold_ids:
        tr, va = train_mask_for(folds, k), folds == k
        preds_va, preds_te = [], []
        for seed in args.seeds:
            pipe = Pipeline([
                ("prep", build_preprocessor(X[tr], cols, family)),
                ("model", set_seed(clone(base_model), seed)),
            ])
            pipe.fit(X[tr], y[tr])
            preds_va.append(predict(pipe, X[va]))
            if X_test is not None and not args.full:
                preds_te.append(predict(pipe, X_test))
            if args.train_score and seed == args.seeds[0]:
                p_tr = np.asarray(predict(pipe, X[tr])).reshape(tr.sum(), n_out)
                train_scores.append(score(y[tr], p_tr, n_out))
        p_va = np.mean(preds_va, axis=0).reshape(va.sum(), n_out)
        oof[va] = p_va
        if preds_te:
            test_pred += np.mean(preds_te, axis=0).reshape(len(X_test), n_out) / len(fold_ids)

        s = score(y[va], p_va, n_out)
        fold_scores.append(s)
        print(f"  pli {k} : {s:.5f}" + (f"   (train : {train_scores[-1]:.5f})" if args.train_score else ""))

    mean, std = float(np.mean(fold_scores)), float(np.std(fold_scores))
    print(f"\nScore {config.METRIC} : {mean:.5f}  ± {std:.5f}  "
          f"({'plus grand' if metric.GREATER_IS_BETTER else 'plus petit'} = meilleur)")
    if std > 0.05 * max(abs(mean), 1e-9):
        print("Attention : écart-type élevé entre plis, le score est instable.")

    # Version finale : réentraînement sur 100 % du train
    if args.full and X_test is not None:
        preds_te = []
        all_rows = folds >= -1
        for seed in args.seeds:
            pipe = Pipeline([
                ("prep", build_preprocessor(X[all_rows], cols, family)),
                ("model", set_seed(clone(base_model), seed)),
            ])
            pipe.fit(X[all_rows], y[all_rows])
            preds_te.append(predict(pipe, X_test))
        test_pred = np.mean(preds_te, axis=0).reshape(len(X_test), n_out)

    elapsed = time.time() - start
    run_id = datetime.now().strftime("%m%d_%H%M%S") + f"_{args.model}"
    save_outputs(run_id, oof, test_pred, classes, test)
    log_experiment(run_id, args, len(cols), mean, std, fold_scores, elapsed)
    print(f"Durée : {elapsed:.0f} s · run_id : {run_id}")


def save_outputs(run_id, oof, test_pred, classes, test):
    for sub in ("oof", "test", "submissions"):
        (config.OUTPUT_DIR / sub).mkdir(parents=True, exist_ok=True)
    np.save(config.OUTPUT_DIR / "oof" / f"{run_id}.npy", oof)
    meta = {"classes": None if classes is None else [str(c) for c in classes]}
    (config.OUTPUT_DIR / "oof" / f"{run_id}.json").write_text(json.dumps(meta))
    if test_pred is None:
        return
    np.save(config.OUTPUT_DIR / "test" / f"{run_id}.npy", test_pred)
    write_submission(test_pred, classes, test, config.OUTPUT_DIR / "submissions" / f"{run_id}.csv")


def write_submission(test_pred, classes, test, path):
    """Format par défaut : identifiant + prédiction. À ADAPTER au fichier d'exemple fourni par le jury."""
    sub = pd.DataFrame()
    if config.ID_COL and config.ID_COL in test.columns:
        sub[config.ID_COL] = test[config.ID_COL].to_numpy()
    if config.TASK == "regression":
        sub[config.TARGET] = test_pred.ravel()
    elif metric.INPUT_KIND == "proba" and config.TASK == "binary":
        sub[config.TARGET] = test_pred[:, 1]
    elif metric.INPUT_KIND == "proba":
        for j, c in enumerate(classes):
            sub[str(c)] = test_pred[:, j]
    else:
        sub[config.TARGET] = np.asarray(classes)[test_pred.argmax(axis=1)]
    sub.to_csv(path, index=False)
    print(f"Soumission écrite : {path}")


def log_experiment(run_id, args, n_features, mean, std, fold_scores, elapsed):
    path = config.OUTPUT_DIR / "experiments.csv"
    row = pd.DataFrame([{
        "run_id": run_id,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "auteur": args.author or getpass.getuser(),
        "modele": args.model,
        "n_variables": n_features,
        "metrique": config.METRIC,
        "cv_moyenne": round(mean, 6),
        "cv_ecart_type": round(std, 6),
        "scores_plis": " ".join(f"{s:.5f}" for s in fold_scores),
        "graines": " ".join(map(str, args.seeds)),
        "final_100pct": args.full,
        "duree_s": round(elapsed, 1),
        "note": args.note,
    }])
    row.to_csv(path, mode="a", header=not path.exists(), index=False)


def parse_args():
    p = argparse.ArgumentParser(description="Validation croisée sur les plis communs")
    p.add_argument("--model", required=True, help=f"un de : {available_models()}")
    p.add_argument("--note", default="", help="ce qui change dans cet essai (pour le journal)")
    p.add_argument("--author", default=None, help="ton prénom (pour le journal)")
    p.add_argument("--seeds", type=int, nargs="+", default=[config.SEED], help="plusieurs graines = moyenne")
    p.add_argument("--full", action="store_true", help="soumission réentraînée sur 100 %% du train")
    p.add_argument("--train-score", action="store_true", help="affiche aussi le score train (détecte le surapprentissage)")
    p.add_argument("--verbose", action="store_true", help="affiche le type détecté de chaque colonne")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
