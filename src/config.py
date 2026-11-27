"""Configuration du projet : c'est le SEUL fichier à remplir au lancement du sujet.

Tous les autres scripts lisent leurs réglages ici. Remplis chaque ligne marquée A_REMPLIR.
"""
from pathlib import Path

# --- Chemins -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"

TRAIN_FILE = DATA_DIR / "x_train_final.csv"   # mesures du train (fourni)
TEST_FILE = DATA_DIR / "x_test_final.csv"     # mesures du test (fourni)
# Cibles du train : fichier attendu sur HFactory. Mets ici son nom quand il arrive.
Y_TRAIN_FILE = DATA_DIR / "y_train.csv"
SUBMISSION_TEMPLATE = DATA_DIR / "y_test_zero.csv"

# Créés par prepare_data.py (ne pas modifier à la main)
TRAIN_PARQUET = DATA_DIR / "train.parquet"
TEST_PARQUET = DATA_DIR / "test.parquet"
FOLDS_ID_FILE = DATA_DIR / "folds.csv"        # id -> fold : petit fichier à partager avec l'équipe
FOLDS_FILE = TRAIN_PARQUET

# --- Le problème --------------------------------------------------------------
TARGETS = ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]
TARGET = TARGETS[0]   # cible utilisée par train.py (changer pour l'autre)
ID_COL = "id"
TEXT_COL = "clean_text"
SOURCE_COL = "source"
DATE_COL = "date"
TASK = "regression"

# Métrique officielle du jury. Valeurs possibles : voir METRICS dans metric.py
# ("accuracy", "f1_macro", "roc_auc", "log_loss", "rmse", "mae", "r2", ...)
METRIC = "rmse"       # À CONFIRMER auprès des organisateurs

# --- Validation croisée -------------------------------------------------------
N_FOLDS = 5
SEED = 42
# Type de découpage :
#   "stratified" : classification, garde les proportions de classes dans chaque pli
#   "kfold"      : régression, découpage aléatoire simple
#   "group"      : une même entité revient sur plusieurs lignes -> renseigner GROUP_COL
#   "time"       : données datées -> renseigner TIME_COL (le futur n'est jamais utilisé pour prédire le passé)
#   "text_group" : même texte normalisé = même pli, proportions de source identiques dans chaque pli
FOLD_STRATEGY = "text_group"   # recommandation de la personne 5 (plis groupés par texte, stratifiés par source)
GROUP_COL = None
TIME_COL = None

# --- Colonnes à exclure des variables explicatives ----------------------------
# Identifiants, texte libre non traité, colonnes de fuite repérées pendant l'exploration.
DROP_COLS = ["clean_text", "date", "text_group", "text_count"]   # id est retiré automatiquement

# Seuil pour regrouper les modalités rares (proportion minimale d'une modalité).
MIN_CATEGORY_FREQ = 0.01
# Au-delà de ce nombre de modalités, une catégorielle passe en target encoding au lieu du one-hot.
MAX_ONEHOT_CATEGORIES = 15
