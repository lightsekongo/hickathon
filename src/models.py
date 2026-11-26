"""Catalogue des modèles. Chaque entrée : (fonction qui crée le modèle, famille de préparation).

La famille dit à features.build_preprocessor quelle préparation appliquer :
"linear" = mise à l'échelle + one-hot ; "tree" = pas de mise à l'échelle + codage ordinal.

Pour ajouter un modèle : une ligne dans CLASSIFIERS ou REGRESSORS.
Les hyperparamètres de départ sont des valeurs raisonnables, pas des valeurs optimales.
"""
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge

import config

S = config.SEED

CLASSIFIERS = {
    # référence linéaire : plancher de performance
    "logreg": (lambda: LogisticRegression(C=1.0, max_iter=2000), "linear"),
    # forêt : référence robuste, peu de réglages
    "rf": (lambda: RandomForestClassifier(n_estimators=500, min_samples_leaf=2, max_features="sqrt",
                                          n_jobs=-1, random_state=S), "tree"),
    # boosting de scikit-learn : rapide, gère les valeurs manquantes
    "hgb": (lambda: HistGradientBoostingClassifier(learning_rate=0.05, max_iter=1000, early_stopping=True,
                                                   validation_fraction=0.1, n_iter_no_change=50,
                                                   random_state=S), "tree"),
    "lgbm": (lambda: _lgbm_classifier(), "tree"),
    "xgb": (lambda: _xgb_classifier(), "tree"),
}

REGRESSORS = {
    "ridge": (lambda: Ridge(alpha=1.0), "linear"),
    "rf": (lambda: RandomForestRegressor(n_estimators=500, min_samples_leaf=2, max_features=0.5,
                                         n_jobs=-1, random_state=S), "tree"),
    "hgb": (lambda: HistGradientBoostingRegressor(learning_rate=0.05, max_iter=1000, early_stopping=True,
                                                  validation_fraction=0.1, n_iter_no_change=50,
                                                  random_state=S), "tree"),
    "lgbm": (lambda: _lgbm_regressor(), "tree"),
    "xgb": (lambda: _xgb_regressor(), "tree"),
}


def _lgbm_classifier():
    from lightgbm import LGBMClassifier
    return LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=31, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.8, random_state=S, verbose=-1)


def _lgbm_regressor():
    from lightgbm import LGBMRegressor
    return LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=31, subsample=0.8,
                         subsample_freq=1, colsample_bytree=0.8, random_state=S, verbose=-1)


def _xgb_classifier():
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=600, learning_rate=0.05, max_depth=6, subsample=0.8,
                         colsample_bytree=0.8, random_state=S, n_jobs=-1)


def _xgb_regressor():
    from xgboost import XGBRegressor
    return XGBRegressor(n_estimators=600, learning_rate=0.05, max_depth=6, subsample=0.8,
                        colsample_bytree=0.8, random_state=S, n_jobs=-1)


def get_model(name: str):
    catalog = REGRESSORS if config.TASK == "regression" else CLASSIFIERS
    if name not in catalog:
        raise ValueError(f"Modèle '{name}' inconnu pour TASK={config.TASK}. Choix : {list(catalog)}")
    factory, family = catalog[name]
    return factory(), family


def available_models():
    return list(REGRESSORS if config.TASK == "regression" else CLASSIFIERS)
