"""Configuration du projet : c'est le SEUL fichier à remplir au lancement du sujet.

Tous les autres scripts lisent leurs réglages ici. Remplis chaque ligne marquée A_REMPLIR.
"""
from pathlib import Path

# --- Chemins -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"

TRAIN_FILE = DATA_DIR / "train.csv"      # A_REMPLIR : nom du fichier d'entraînement
TEST_FILE = DATA_DIR / "test.csv"        # A_REMPLIR : nom du fichier de test (sans cible)
FOLDS_FILE = DATA_DIR / "train_folds.csv"  # créé par make_folds.py, à ne pas modifier

# --- Le problème --------------------------------------------------------------
TARGET = "target"     # A_REMPLIR : nom de la colonne à prédire
ID_COL = "id"         # A_REMPLIR : identifiant de ligne exigé dans la soumission (None si aucun)
TASK = "binary"       # A_REMPLIR : "binary", "multiclass" ou "regression"

# Métrique officielle du jury. Valeurs possibles : voir METRICS dans metric.py
# ("accuracy", "f1_macro", "roc_auc", "log_loss", "rmse", "mae", "r2", ...)
METRIC = "roc_auc"    # A_REMPLIR

# --- Validation croisée -------------------------------------------------------
N_FOLDS = 5
SEED = 42
# Type de découpage :
#   "stratified" : classification, garde les proportions de classes dans chaque pli
#   "kfold"      : régression, découpage aléatoire simple
#   "group"      : une même entité revient sur plusieurs lignes -> renseigner GROUP_COL
#   "time"       : données datées -> renseigner TIME_COL (le futur n'est jamais utilisé pour prédire le passé)
FOLD_STRATEGY = "stratified"
GROUP_COL = None
TIME_COL = None

# --- Colonnes à exclure des variables explicatives ----------------------------
# Identifiants, texte libre non traité, colonnes de fuite repérées pendant l'exploration.
DROP_COLS = []

# Seuil pour regrouper les modalités rares (proportion minimale d'une modalité).
MIN_CATEGORY_FREQ = 0.01
# Au-delà de ce nombre de modalités, une catégorielle passe en target encoding au lieu du one-hot.
MAX_ONEHOT_CATEGORIES = 15
