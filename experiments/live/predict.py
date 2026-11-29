"""Live prediction: x file in, two submission files out.

    python -m experiments.live.predict --x path/to/x_live.csv --out-dir submissions/

Reads any file with the competition schema (id, clean_text, source, the organiser features), applies
the model fitted by `experiments/live/train.py` (models/live_predictor.joblib) and writes
`valence_live.csv` and `arousal_live.csv`: two columns each (id, target), values in [0, 1], one row
per input row in the input order. The output scale uses constants frozen at training time, so a
prediction does not depend on which other rows are in the batch.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import model as _model  # noqa: F401  (needed to unpickle LivePredictor)
from .model import TARGETS


def check(df_in, sub, col):
    problems = []
    if len(sub) != len(df_in):
        problems.append(f"{len(sub)} rows for {len(df_in)} inputs")
    if not (sub["id"].to_numpy() == df_in["id"].to_numpy()).all():
        problems.append("ids differ from the input order")
    if sub[col].isna().any():
        problems.append(f"{sub[col].isna().sum()} missing values")
    if ((sub[col] < 0) | (sub[col] > 1)).any():
        problems.append("values outside [0, 1]")
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--x", required=True, help="input csv with the competition schema")
    ap.add_argument("--model", default="models/live_predictor.joblib")
    ap.add_argument("--out-dir", default="submissions")
    args = ap.parse_args()
    t0 = time.time()

    P = joblib.load(args.model)
    df = pd.read_csv(args.x, dtype={"clean_text": str}, keep_default_na=False, na_values=[""], low_memory=False)
    df["clean_text"] = df["clean_text"].fillna("")
    missing = [c for c in ["id", "clean_text", "source"] if c not in df]
    if missing:
        sys.exit(f"input lacks required columns: {missing}")
    for c in P.num_cols:            # a missing feature column is imputed with its training median
        if c not in df:
            print(f"warning: column {c} absent, imputed")
            df[c] = np.nan
    unknown = set(df["source"]) - {"assemblee", "senat", "uk_commons", "us_congress"}
    if unknown:
        print(f"warning: unknown sources {unknown}: treated as no known chamber")

    pred = P.predict(df)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ok = True
    for t, col in TARGETS.items():
        sub = pred[["id", col]]
        problems = check(df, sub, col)
        path = out / f"{t}_live.csv"
        sub.to_csv(path, index=False, float_format="%.6f")
        ok &= not problems
        print(f"{path}: {len(sub):,} rows, mean {sub[col].mean():.3f}, sd {sub[col].std():.3f}"
              + (f"  PROBLEMS: {problems}" if problems else "  ok"))
    print(f"done in {time.time() - t0:.1f}s")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
