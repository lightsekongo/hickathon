"""La métrique officielle, calculée exactement comme le jury.

Chaque entrée de METRICS dit :
- la fonction de score,
- si elle prend des probabilités ("proba") ou des classes / valeurs ("pred"),
- si plus grand est meilleur (True) ou plus petit est meilleur (False).

Si la métrique du sujet n'est pas dans la liste, ajoute-la ici et nulle part ailleurs.
"""
import numpy as np
from sklearn import metrics as skm

import config


def _rmse(y, p):
    return float(np.sqrt(skm.mean_squared_error(y, p)))


def _roc_auc(y, p):
    # binaire : p = probabilité de la classe positive ; multiclasse : p = matrice (n, K)
    if p.ndim == 1:
        return skm.roc_auc_score(y, p)
    return skm.roc_auc_score(y, p, multi_class="ovr", average="macro")


METRICS = {
    # classification à partir des classes prédites
    "accuracy": (skm.accuracy_score, "pred", True),
    "balanced_accuracy": (skm.balanced_accuracy_score, "pred", True),
    "f1": (skm.f1_score, "pred", True),
    "f1_macro": (lambda y, p: skm.f1_score(y, p, average="macro"), "pred", True),
    "f1_weighted": (lambda y, p: skm.f1_score(y, p, average="weighted"), "pred", True),
    # classification à partir des probabilités
    "roc_auc": (_roc_auc, "proba", True),
    "log_loss": (skm.log_loss, "proba", False),
    # régression
    "rmse": (_rmse, "pred", False),
    "mse": (skm.mean_squared_error, "pred", False),
    "mae": (skm.mean_absolute_error, "pred", False),
    "r2": (skm.r2_score, "pred", True),
}

if config.METRIC not in METRICS:
    raise ValueError(f"Métrique inconnue : {config.METRIC}. Ajoute-la dans METRICS (metric.py).")

SCORE_FN, INPUT_KIND, GREATER_IS_BETTER = METRICS[config.METRIC]


def score(y_true, proba_or_pred, classes=None):
    """Calcule la métrique officielle.

    proba_or_pred : en classification, la matrice de probabilités (n, K) ;
                    en régression, le vecteur des prédictions.
    classes       : l'ordre des classes correspondant aux colonnes des probabilités.
    """
    p = np.asarray(proba_or_pred)
    if config.TASK == "regression":
        return SCORE_FN(y_true, p)
    if INPUT_KIND == "pred":
        return SCORE_FN(y_true, np.asarray(classes)[p.argmax(axis=1)])
    if config.TASK == "binary":
        return SCORE_FN(y_true, p[:, 1])
    return SCORE_FN(y_true, p)


def is_better(new, old):
    return new > old if GREATER_IS_BETTER else new < old
