"""Build the data behind the citizen observatory page (site/index.html).

Only aggregates and scores leave this script, never speech text (the corpus may not be
redistributed). Everything is expressed relative to each chamber's own mean, in standard
deviations, because levels are not comparable across languages (the lexicon was translated).

Per speech:
    theme        dominant theme from the organisers' 10-theme dictionary (non-polysemous terms,
                 French terms for assemblee/senat, English for uk_commons/us_congress), or none
    v, a         our valence and arousal predictions (the best leaderboard files), z-scored within chamber
    hits         number of lexicon words: the amount of evidence behind the score
    tier         "reliable" (10+ hits), "indicative" (3-9), "too short" (0-2)
    w            evidence weight hits / (hits + K), K = 5: the empirical-Bayes shrinkage factor
                 (how much the speech's own words, rather than the prior, drive its score)
Per sitting day, the "unusual for these topics" index compares each speech with the usual tone of
its own theme in its own chamber, so a grave subject is not mistaken for an aggressive debate.

    # full data, on the machine that holds x_test_final.csv
    python -m experiments.observatory.build_data \
        --pred-valence outputs/blend/valence_combo1.csv --pred-arousal outputs/blend/arousal_ortho1.csv
    # preview on the 10,000-row sample (lexicon proxies instead of our predictions)
    python -m experiments.observatory.build_data --x path/to/sample_x_test.csv --preview
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..lexicon_student import common as C

HERE = Path(__file__).resolve().parent
SITE = C.ROOT / "site"
LANG = {"assemblee": "fr", "senat": "fr", "uk_commons": "en", "us_congress": "en"}
CHAMBER_NAME = {"assemblee": "Assemblée nationale", "senat": "Sénat",
                "uk_commons": "UK House of Commons", "us_congress": "US Congress"}
THEMES_EN = {"Économie & emploi": "Economy & jobs", "Finances publiques": "Public finances",
             "Retraites & social": "Pensions & social", "Immigration & asile": "Immigration & asylum",
             "Europe & souveraineté": "Europe & sovereignty", "Climat & énergie": "Climate & energy",
             "Santé & crise sanitaire": "Health", "Institutions & démocratie": "Institutions & democracy",
             "International & défense": "International & defence", "Numérique, IA & info": "Digital, AI & media"}
NONE = "No listed theme"
K = 5.0
HOOK = ("2023-01-01", "2023-06-30")
CURVE_BINS = 10


def compile_terms(terms: list[str]) -> re.Pattern:
    terms = sorted(set(terms), key=len, reverse=True)
    return re.compile(r"\b(?:" + "|".join(re.escape(t) for t in terms) + r")\b", re.IGNORECASE)


def load_dictionary(path: Path) -> dict[str, dict[str, re.Pattern]]:
    """Theme terms: the bundled themes.json (non-polysemous FR/EN terms, built from the organisers'
    dictionary), or the original .xlsx when --dictionary points to it (needs openpyxl)."""
    if path.suffix == ".json" or not path.exists():
        data = json.loads((HERE / "themes.json").read_text(encoding="utf-8"))
        return {name: {lang: compile_terms(t) for lang, t in langs.items()} for name, langs in data.items()}
    book = pd.ExcelFile(path)
    out = {}
    for sheet in book.sheet_names:
        d = book.parse(sheet, header=2)
        d.columns = [str(c).strip() for c in d.columns]
        d = d[d["Polysémique"].astype(str).str.lower() != "oui"]
        name = THEMES_EN.get(sheet.split(" ", 1)[1], sheet)
        pats = {}
        for lang, col in (("fr", "Terme (FR)"), ("en", "English")):
            terms = sorted({str(t).strip() for t in d[col].dropna() if str(t).strip()}, key=len, reverse=True)
            pats[lang] = re.compile(r"\b(?:" + "|".join(re.escape(t) for t in terms) + r")\b", re.IGNORECASE)
        out[name] = pats
    return out


def tag_themes(texts: pd.Series, langs: pd.Series, themes) -> np.ndarray:
    names = list(themes)
    counts = np.zeros((len(texts), len(names)), np.int32)
    for j, n in enumerate(names):
        for lang in ("fr", "en"):
            m = (langs == lang).to_numpy()
            if m.any():
                counts[m, j] = texts[m].str.count(themes[n][lang]).to_numpy()
    best = counts.argmax(1)
    return np.where(counts.max(1) > 0, np.array(names, dtype=object)[best], NONE)


def read_pred(path: str) -> pd.Series:
    d = pd.read_csv(path)
    return d.set_index(C.ID)[[c for c in d.columns if c != C.ID][0]]


def zwithin(df: pd.DataFrame, col: str) -> pd.Series:
    """Standardise within chamber with the same evidence weights as every average on the page, so
    that "usual" (0) is the chamber's weighted average: otherwise long speeches, which weigh more
    and are calmer (a mean over many chunks), would paint every month blue."""
    w = df["w"]
    m = (w * df[col]).groupby(df["source"]).transform("sum") / w.groupby(df["source"]).transform("sum")
    v = (w * (df[col] - m) ** 2).groupby(df["source"]).transform("sum") / w.groupby(df["source"]).transform("sum")
    return (df[col] - m) / np.sqrt(v)


def wmean(d: pd.DataFrame, col: str) -> tuple[float, float, float]:
    w = d["w"].to_numpy()
    x = d[col].to_numpy()
    sw = w.sum()
    m = float((w * x).sum() / sw)
    n_eff = sw ** 2 / (w ** 2).sum()
    se = float(np.sqrt(((w * (x - m) ** 2).sum() / sw) / n_eff))
    return m, se, float(n_eff)


def r3(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 3)


def curve(g: pd.DataFrame, col: str, bins: int = CURVE_BINS):
    """Tone through the sitting, in transcript order (dataset row order), as evidence-weighted
    means over equal-count bins. Only the aggregate leaves the script."""
    k = min(bins, len(g) // 3)
    if k < 3:
        return None
    parts = np.array_split(np.arange(len(g)), k)
    w, x = g["w"].to_numpy(), g[col].to_numpy()
    return [r3((w[i] * x[i]).sum() / max(w[i].sum(), 1e-9)) for i in parts]


def sitting_days(d: pd.DataFrame, theme_index: dict) -> list:
    """One compact record per sitting day: no text, no speaker, only aggregates.
    [date, n, a, sa, v, sv, a_dev, sa_dev, v_dev, sv_dev, share_not_too_short,
     top themes (indices), arousal curve, valence curve, {theme index: [n, a, v]}]"""
    rows = []
    for day, g in d.groupby("day", sort=True):
        if len(g) < 2 or g["w"].sum() <= 0:
            continue
        am, as_, _ = wmean(g, "a"); vm, vs, _ = wmean(g, "v")
        ad, sad, _ = wmean(g, "a_dev"); vd, svd, _ = wmean(g, "v_dev")
        tc = g[g.theme != NONE].theme.value_counts()
        per = {}
        for th, gt in g.groupby("theme"):
            if th != NONE and len(gt) >= 2 and gt["w"].sum() > 0:
                per[theme_index[th]] = [int(len(gt)), r3(wmean(gt, "a")[0]), r3(wmean(gt, "v")[0])]
        rows.append([day, int(len(g)), r3(am), r3(as_), r3(vm), r3(vs), r3(ad), r3(sad), r3(vd), r3(svd),
                     r3((g.tier != "too short").mean()), [theme_index[t] for t in tc.index[:3]],
                     curve(g, "a"), curve(g, "v"), per])
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--x", default=str(C.X_TEST))
    ap.add_argument("--dictionary", default=str(HERE / "themes.json"),
                    help="themes.json (default) or the organisers' .xlsx")
    ap.add_argument("--pred-valence")
    ap.add_argument("--pred-arousal")
    ap.add_argument("--preview", action="store_true", help="lexicon proxies instead of our predictions")
    args = ap.parse_args()

    themes = load_dictionary(Path(args.dictionary))
    cols = [C.ID, "clean_text", C.DATE, C.SOURCE, "nrc_hit_count_log", "nrc_V_mean"]
    parts = []
    for ch in pd.read_csv(args.x, usecols=cols, dtype={"clean_text": str}, keep_default_na=False,
                          na_values={"nrc_V_mean": [""], "nrc_hit_count_log": [""]}, chunksize=50_000):
        ch["theme"] = tag_themes(ch["clean_text"], ch[C.SOURCE].map(LANG), themes)
        parts.append(ch.drop(columns="clean_text"))
        print(f"  tagged {sum(len(p) for p in parts):,} speeches", flush=True)
    df = pd.concat(parts, ignore_index=True)
    df[C.DATE] = pd.to_datetime(df[C.DATE], errors="coerce")
    df = df.dropna(subset=[C.DATE]).sort_values(C.ID, kind="stable").reset_index(drop=True)
    df["hits"] = np.round(np.expm1(df["nrc_hit_count_log"].fillna(0))).astype(int)
    df["w"] = df["hits"] / (df["hits"] + K)
    df["tier"] = np.select([df["hits"] >= 10, df["hits"] >= 3], ["reliable", "indicative"], "too short")

    if args.preview:
        v = df["nrc_V_mean"].fillna(df.groupby("source")["nrc_V_mean"].transform("median"))
        dev = v - v.groupby(df["source"]).transform("median")
        df["v_raw"], df["a_raw"] = v, dev.abs() * np.where(dev < 0, 1.5, 1.0)
        mode = "preview: lexicon proxies on a 10,000-speech sample"
    else:
        pv, pa = read_pred(args.pred_valence), read_pred(args.pred_arousal)
        df["v_raw"], df["a_raw"] = df[C.ID].map(pv), df[C.ID].map(pa)
        df = df.dropna(subset=["v_raw", "a_raw"])
        mode = "full: our final leaderboard predictions (valence CCC 0.53, arousal 0.67)"
    df["v"], df["a"] = zwithin(df, "v_raw"), zwithin(df, "a_raw")
    # deviation from the usual tone of the speech's own theme in its own chamber
    for c in ("v", "a"):
        df[c + "_dev"] = df[c] - df.groupby(["source", "theme"])[c].transform("mean")
    df["month"] = df[C.DATE].dt.to_period("M").astype(str)
    df["year"] = df[C.DATE].dt.year
    df["day"] = df[C.DATE].dt.strftime("%Y-%m-%d")

    out = {"meta": {"mode": mode, "n_speeches": int(len(df)), "K": K,
                    "chambers": {s: CHAMBER_NAME[s] for s in CHAMBER_NAME if s in set(df.source)},
                    "themes": list(themes) + [NONE]},
           "reliability": {}, "monthly": {}, "theme_year": {}, "theme_level": {}, "recent": {}, "hook": [], "days": {}}

    for s, d in df.groupby("source"):
        out["reliability"][s] = {t: r3((d.tier == t).mean()) for t in ("reliable", "indicative", "too short")}
        rows = []
        for m, g in d.groupby("month"):
            if len(g) >= 5:
                vm, vs, ne = wmean(g, "v"); am, as_, _ = wmean(g, "a")
                rows.append({"m": m, "v": r3(vm), "a": r3(am), "sv": r3(vs), "sa": r3(as_), "n": len(g)})
        out["monthly"][s] = rows
        out["theme_level"][s] = {}
        out["theme_year"][s] = {}
        for th, g in d.groupby("theme"):
            vm, vs, ne = wmean(g, "v"); am, as_, _ = wmean(g, "a")
            out["theme_level"][s][th] = {"v": r3(vm), "a": r3(am), "sv": r3(vs), "sa": r3(as_), "n": len(g)}
            ys = []
            for y, gy in g.groupby("year"):
                if len(gy) >= 10:
                    a1, a2, _ = wmean(gy, "v"); b1, b2, _ = wmean(gy, "a")
                    ys.append({"y": int(y), "v": r3(a1), "a": r3(b1), "sv": r3(a2), "sa": r3(b2), "n": len(gy)})
            out["theme_year"][s][th] = ys
        # latest sitting days: tone against the usual tone of the same themes in the same chamber
        days = []
        for day, g in sorted(d.groupby("day"), key=lambda t: t[0], reverse=True):
            if len(g) < 3:
                continue
            vm, vs, ne = wmean(g, "v_dev"); am, as_, _ = wmean(g, "a_dev")
            top = g[g.theme != NONE].theme.value_counts().head(3).index.tolist()
            days.append({"d": day, "n": len(g), "themes": top, "v": r3(vm), "a": r3(am),
                         "sv": r3(vs), "sa": r3(as_), "reliable": r3((g.tier != "too short").mean())})
            if len(days) == 15:
                break
        out["recent"][s] = days
        out["days"][s] = sitting_days(d, {t: i for i, t in enumerate(out["meta"]["themes"])})
    h = df[(df.source == "assemblee") & (df.day >= HOOK[0]) & (df.day <= HOOK[1])]
    for day, g in h.groupby("day"):
        if len(g) >= 3:
            vm, vs, _ = wmean(g, "v"); am, as_, _ = wmean(g, "a")
            out["hook"].append({"d": day, "v": r3(vm), "a": r3(am), "sv": r3(vs), "sa": r3(as_), "n": len(g)})

    SITE.mkdir(exist_ok=True)
    payload = json.dumps(out, ensure_ascii=False, separators=(",", ":"))
    html = (HERE / "template.html").read_text(encoding="utf-8").replace("/*__DATA__*/null", payload)
    (SITE / "index.html").write_text(html, encoding="utf-8")
    (SITE / "data.json").write_text(payload, encoding="utf-8")
    print(f"wrote {SITE / 'index.html'} ({len(html) / 1e6:.1f} MB): {mode}, {len(df):,} speeches")


if __name__ == "__main__":
    main()
