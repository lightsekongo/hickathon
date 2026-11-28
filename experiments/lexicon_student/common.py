"""Shared helpers of the lexicon-student experiment, self-contained.

Kept apart from the team's src/ (whose config.py is imported as a top-level
module by its scripts), so the two never collide.

Paths: the data are read from the repository's data/ folder (team convention),
or from HI_DATA_DIR; outputs go to outputs/lexicon_student/ (git-ignored).
"""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("HI_DATA_DIR", ROOT / "data")).expanduser()
X_TRAIN = DATA_DIR / os.environ.get("HI_X_TRAIN", "x_train_final.csv")
X_TEST = DATA_DIR / os.environ.get("HI_X_TEST", "x_test_final.csv")
Y_TEST_TEMPLATE = DATA_DIR / "y_test_zero.csv"
OUTPUT_DIR = ROOT / "outputs" / "lexicon_student"

ID, TEXT, DATE, SOURCE = "id", "clean_text", "date", "source"
META_COLS = [ID, TEXT, DATE, SOURCE]
VALENCE = "valence_chunks_weighted_mean"
AROUSAL = "arousal_chunks_weighted_mean"
TARGETS = [VALENCE, AROUSAL]
SEED, N_FOLDS = 42, 5
PRED_RANGE = (0.0, 1.0)

# Target scales measured by leaderboard probing (src/probe_scale.py):
# valence reliable; arousal imprecise (small CCCs, rounding).
PROBED_SCALE = {"V": (0.485, 0.082), "A": (0.52, 0.07)}


# --- Loading -----------------------------------------------------------------

def read_header(path: Path) -> list[str]:
    return pd.read_csv(path, nrows=0).columns.tolist()


def load_x(path: Path, columns: list[str] | None = None, with_text: bool = False,
           sample_frac: float | None = None, chunksize: int = 100_000) -> pd.DataFrame:
    """Read a feature file in chunks, numeric features as float32.

    The files are sorted by source then date: sample_frac draws a random,
    seeded fraction of the rows (never the first rows).
    """
    header = read_header(path)
    feats = [c for c in header if c not in META_COLS]
    if columns is not None:
        keep = set(columns)
        feats = [c for c in feats if c in keep]
    usecols = [c for c in header if c in (ID, DATE, SOURCE)] + feats
    if with_text and TEXT in header:
        usecols.append(TEXT)
    dtype = {c: np.float32 for c in feats}
    if TEXT in usecols:
        dtype[TEXT] = str
    rng = np.random.default_rng(SEED)
    parts = []
    for chunk in pd.read_csv(path, usecols=usecols, dtype=dtype, keep_default_na=False,
                             na_values={c: [""] for c in feats}, chunksize=chunksize):
        if sample_frac is not None:
            chunk = chunk[rng.random(len(chunk)) < sample_frac]
        parts.append(chunk)
    df = pd.concat(parts, ignore_index=True)
    if DATE in df:
        df[DATE] = pd.to_datetime(df[DATE], errors="coerce")
    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df[DATE]
    new = pd.DataFrame({"year": d.dt.year.astype("float32"),
                        "year_frac": (d.dt.year + (d.dt.dayofyear - 1) / 366).astype("float32")},
                       index=df.index)
    return pd.concat([df.drop(columns=new.columns, errors="ignore"), new], axis=1)


# --- Text groups and folds ------------------------------------------------------

_NON_WORD = re.compile(r"[\W_]+")


def normalise_text(text: str) -> str:
    """Lower case, punctuation removed: same key as src/prepare_data.py."""
    return _NON_WORD.sub(" ", str(text).lower()).strip()


def text_group(texts: pd.Series) -> np.ndarray:
    """64-bit hash of each normalised text, to group copies of a phrase."""
    return np.array([int.from_bytes(hashlib.md5(normalise_text(t).encode()).digest()[:8], "little")
                     for t in texts], dtype=np.uint64)


def make_folds(df: pd.DataFrame, n_folds: int = N_FOLDS) -> np.ndarray:
    """Folds grouped by normalised text and stratified by source (the team's recipe),
    for data outside data/folds.csv, such as train + test together."""
    from sklearn.model_selection import StratifiedGroupKFold
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    fold = np.empty(len(df), dtype=int)
    for k, (_, va) in enumerate(cv.split(df, y=df[SOURCE].astype(str), groups=text_group(df[TEXT]))):
        fold[va] = k
    return fold


# --- Scale and submission --------------------------------------------------------

def ccc(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    cov = np.mean((y - y.mean()) * (p - p.mean()))
    denom = y.var() + p.var() + (y.mean() - p.mean()) ** 2
    return float(2 * cov / denom) if denom > 0 else 0.0


def to_scale(z, mean: float, std: float) -> np.ndarray:
    """mean + std * standardised z, clipped to [0, 1]: the CCC-optimal prediction
    when (mean, std) are the target's."""
    z = np.asarray(z, float)
    sd = z.std()
    z = (z - z.mean()) / sd if sd > 0 else np.zeros_like(z)
    return np.clip(mean + std * z, *PRED_RANGE)


def write_submission(ids, valence, arousal, name: str) -> Path:
    """Align on the template's ids and order, check the format and range, save."""
    tpl = pd.read_csv(Y_TEST_TEMPLATE)
    pred = pd.DataFrame({ID: np.asarray(ids), VALENCE: valence, AROUSAL: arousal})
    sub = tpl[[ID]].merge(pred, on=ID, how="left", validate="one_to_one")
    for t in TARGETS:
        v = sub[t]
        if v.isna().any() or not np.isfinite(v).all():
            raise ValueError(f"missing or non-finite predictions in {t}")
        if (v < PRED_RANGE[0]).any() or (v > PRED_RANGE[1]).any():
            raise ValueError(f"{t} has values outside {PRED_RANGE}")
    out = OUTPUT_DIR / "submissions"
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    sub[tpl.columns].to_csv(path, index=False, float_format="%.6f")
    print(f"wrote {path} ({len(sub)} rows)")
    for t in TARGETS:
        print(f"  {t}: mean {sub[t].mean():.4f}, std {sub[t].std():.4f}")
    return path
