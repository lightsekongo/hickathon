"""Variables et préparation des données.

Deux parties :
1. add_features(df) : la création de variables. C'est ICI qu'on ajoute les idées
   (ratios, interactions, agrégats par groupe...). La fonction est appliquée de la même
   façon au train et au test. Elle ne doit JAMAIS utiliser la cible.
2. build_preprocessor(...) : la préparation (imputation, symétrisation, standardisation,
   encodage), construite automatiquement selon le type de chaque colonne et selon le modèle.
   Elle est ajustée sur les plis d'entraînement seulement, à l'intérieur du pipeline.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, PowerTransformer, StandardScaler, TargetEncoder

import config


# ---------------------------------------------------------------------------
# 1. Création de variables
# ---------------------------------------------------------------------------
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute des variables. Ne jamais utiliser la cible ici.

    Exemples à adapter au sujet :
        df["ratio_a_b"] = df["a"] / (df["b"] + 1e-9)
        df["a_x_b"] = df["a"].astype(str) + "_" + df["b"].astype(str)   # interaction de deux catégorielles
        df["mois"] = pd.to_datetime(df["date"]).dt.month
    Pour un agrégat par groupe (moyenne d'une variable par ville, par exemple), calcule-le sur
    train + test concaténés SANS la cible, ou à l'intérieur des plis.
    """
    df = df.copy()
    return df


# ---------------------------------------------------------------------------
# 2. Repérage des types de colonnes
# ---------------------------------------------------------------------------
def feature_columns(df: pd.DataFrame) -> list:
    excluded = {config.TARGET, *getattr(config, "TARGETS", []), "fold", *config.DROP_COLS}
    if config.ID_COL:
        excluded.add(config.ID_COL)
    return [c for c in df.columns if c not in excluded]


def split_column_types(df: pd.DataFrame, cols: list):
    """Sépare les colonnes en continues, binaires, catégorielles à peu ou beaucoup de modalités."""
    numeric, binary, low_card, high_card = [], [], [], []
    for c in cols:
        s = df[c]
        n_unique = s.nunique(dropna=True)
        if pd.api.types.is_bool_dtype(s) or (pd.api.types.is_numeric_dtype(s) and n_unique <= 2):
            binary.append(c)
        elif pd.api.types.is_numeric_dtype(s):
            numeric.append(c)
        elif n_unique <= config.MAX_ONEHOT_CATEGORIES:
            low_card.append(c)
        else:
            high_card.append(c)
    return numeric, binary, low_card, high_card


def skewed_columns(df: pd.DataFrame, numeric: list, threshold: float = 1.0) -> list:
    """Continues nettement asymétriques (|asymétrie| > 1) : candidates à Yeo-Johnson."""
    skew = df[numeric].skew(numeric_only=True)
    return list(skew[skew.abs() > threshold].index)


def as_category_strings(X):
    """Met toutes les catégorielles en texte (les valeurs manquantes deviennent la modalité "Manquant").

    Évite les erreurs quand une colonne mélange des types (True/False et texte, par exemple).
    """
    X = pd.DataFrame(X).copy()
    for c in X.columns:
        X[c] = X[c].map(lambda v: "Manquant" if pd.isna(v) else str(v))
    return X


def make_target_encoder(target_type):
    """Target encoding hors pli et lissé, reproductible quelle que soit la version de scikit-learn."""
    import sklearn
    from sklearn.model_selection import KFold, StratifiedKFold
    version = tuple(int(x) for x in sklearn.__version__.split(".")[:2] if x.isdigit())
    if version < (1, 9):
        return TargetEncoder(target_type=target_type, random_state=config.SEED)
    splitter = KFold if config.TASK == "regression" else StratifiedKFold
    return TargetEncoder(target_type=target_type, cv=splitter(5, shuffle=True, random_state=config.SEED))


def category_cleaner():
    return FunctionTransformer(as_category_strings, feature_names_out="one-to-one")


# ---------------------------------------------------------------------------
# 3. Préparation selon le modèle
# ---------------------------------------------------------------------------
def build_preprocessor(df: pd.DataFrame, cols: list, model_family: str) -> ColumnTransformer:
    """Construit la préparation adaptée au modèle.

    model_family = "linear" : modèles sensibles à l'échelle (logistique, linéaire, kNN, SVM, réseau)
                   -> imputation + indicatrices, Yeo-Johnson sur les asymétriques, standardisation,
                      one-hot ou target encoding.
    model_family = "tree"   : arbres, forêt, boosting
                   -> imputation + indicatrices, pas de mise à l'échelle, codage ordinal (peu de modalités) ou target encoding (beaucoup de modalités).
    """
    numeric, binary, low_card, high_card = split_column_types(df, cols)
    transformers = []

    if model_family == "linear":
        skewed = skewed_columns(df, numeric)
        symmetric = [c for c in numeric if c not in skewed]
        if symmetric:
            transformers.append(("num", Pipeline([
                ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                ("scale", StandardScaler()),
            ]), symmetric))
        if skewed:
            transformers.append(("num_skewed", Pipeline([
                ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                ("yeojohnson", PowerTransformer(method="yeo-johnson")),  # standardise aussi
            ]), skewed))
        if binary:
            transformers.append(("bin", SimpleImputer(strategy="most_frequent", add_indicator=True), binary))
        if low_card:
            transformers.append(("cat_low", Pipeline([
                ("impute", category_cleaner()),
                ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                         min_frequency=config.MIN_CATEGORY_FREQ, sparse_output=False)),
            ]), low_card))
        if high_card:
            target_type = "continuous" if config.TASK == "regression" else "auto"
            transformers.append(("cat_high", Pipeline([
                ("impute", category_cleaner()),
                # calcul hors pli + lissage : pas de fuite de la cible
                ("target_enc", make_target_encoder(target_type)),
                ("scale", StandardScaler()),
            ]), high_card))

    elif model_family == "tree":
        if numeric or binary:
            transformers.append(("num", SimpleImputer(strategy="median", add_indicator=True), numeric + binary))
        if low_card:
            transformers.append(("cat_low", Pipeline([
                ("impute", category_cleaner()),
                ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                           min_frequency=config.MIN_CATEGORY_FREQ)),
            ]), low_card))
        if high_card:
            # beaucoup de modalités : un code ordinal perdrait les modalités rares,
            # le target encoding (hors pli + lissage) garde l'information sans fuite
            target_type = "continuous" if config.TASK == "regression" else "auto"
            transformers.append(("cat_high", Pipeline([
                ("impute", category_cleaner()),
                ("target_enc", make_target_encoder(target_type)),
            ]), high_card))
    else:
        raise ValueError(f"model_family inconnue : {model_family}")

    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def describe_columns(df: pd.DataFrame, cols: list) -> str:
    numeric, binary, low_card, high_card = split_column_types(df, cols)
    lines = [
        f"continues ({len(numeric)}) : {numeric}",
        f"  dont asymétriques : {skewed_columns(df, numeric) if numeric else []}",
        f"binaires ({len(binary)}) : {binary}",
        f"catégorielles peu de modalités ({len(low_card)}) : {low_card}",
        f"catégorielles beaucoup de modalités ({len(high_card)}) : {high_card}",
    ]
    return "\n".join(lines)
