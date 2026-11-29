"""Label-free validity checks of our signals and final predictions.

No target is used anywhere (rules, article 7 bis). Each test answers a question a reviewer would ask
about a model that cannot be checked against labels:

  T1  split-half reliability   How much of each signal is signal rather than noise? Score the first
                               and second half of every speech separately; Spearman-Brown corrects
                               the half-length correlation to full length. sqrt(reliability) bounds
                               the correlation a signal can reach with any target.
  T2  convergent/discriminant  Campbell & Fiske (1959) multitrait-multimethod logic: two valence
                               measures from different methods should agree more with each other
                               than a valence and an arousal measure do.
  T3  valence-arousal U-shape  Human norms show arousal rising at both ends of valence (quadratic;
                               Kuppens et al. 2013, FAN). Do our signals and predictions reproduce it?
  T4  identical texts          Are the organisers' features a pure function of the text? (If yes, no
                               speaker, date or debate context enters them.) How much of the corpus
                               is repeated text?
  T8  known groups             Do predictions move in the expected direction for groups whose
                               emotional colour is known a priori (applause, laughter, exclamations,
                               procedural formulas)?

Methods compared: organisers' NRC means (computed on English material), FAN (French human ratings,
French speeches), EmoBank-from-scratch (TF-IDF + ridge trained on EmoBank's human ratings, English
speeches), and our final predictions when their ids match the --x file.

    python -m experiments.validity.run --x "$HOME/Desktop/"'Hi!'"/x_test_final.csv" \
        --fan "$HOME/Desktop/"'Hi!'"/FAN.tsv" --emobank "$HOME/Desktop/"'Hi!'"/emobank.csv" \
        --pred-valence outputs/blend/valence_final.csv --pred-arousal outputs/blend/arousal_lang_final.csv

Writes docs/validity/text_checks.md and figures in docs/validity/.
"""
from __future__ import annotations

import argparse
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

FRENCH = {"assemblee", "senat"}
TOKEN = re.compile(r"[a-zàâäçéèêëîïôöùûüÿœæ]+(?:-[a-zàâäçéèêëîïôöùûüÿœæ]+)*")
ELISION = re.compile(r"\b(?:l|d|j|m|n|s|t|c|qu|jusqu|lorsqu|puisqu)['’]")
PROCEDURAL = re.compile(
    r"^(quel est l'avis|la parole est à|il est défendu|favorable|défavorable|même avis|"
    r"je mets aux voix|will the hon\.|i beg to move|the question is|i yield)", re.I)
LINES = []


def say(s=""):
    print(s)
    LINES.append(s)


def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 10 or a[m].std() == 0 or b[m].std() == 0:
        return np.nan
    return float(np.corrcoef(a[m], b[m])[0, 1])


def zs(x):
    x = np.asarray(x, float)
    return (x - np.nanmean(x)) / np.nanstd(x)


# ----------------------------------------------------------------------------- methods

def load_fan(path):
    lex = pd.read_csv(path, sep="\t")
    lex = lex[["FRENCH", "VALENCE_ALL_MEAN", "AROUSAL_ALL_MEAN"]].dropna()
    lex.columns = ["w", "v", "a"]
    lex["w"] = lex["w"].astype(str).str.lower().str.strip().map(lambda s: unicodedata.normalize("NFC", s))
    lex = lex[~lex["w"].str.contains(" ")].groupby("w").mean()
    lex = (lex - lex.mean()) / lex.std()
    return {w: (r.v, r.a) for w, r in lex.iterrows()}, lex


def fan_score(tokens, lex, prior=5.0):
    hits = [lex[t] if t in lex else lex.get(t[:-1]) if len(t) > 3 and t[-1] in "sx" else None for t in tokens]
    hits = [h for h in hits if h is not None]
    n = len(hits)
    if n == 0:
        return 0.0, 0.0, 0
    w = n / (n + prior)
    return w * np.mean([h[0] for h in hits]), w * np.mean([h[1] for h in hits]), n


def fr_tokens(text):
    t = ELISION.sub(" ", unicodedata.normalize("NFC", str(text).lower()))
    return TOKEN.findall(t)


def train_emobank(path):
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge
    eb = pd.read_csv(path).dropna(subset=["text"])
    tr, te = eb[eb["split"] != "test"], eb[eb["split"] == "test"]
    wv = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=200_000)
    X = hstack([wv.fit_transform(tr.text), cv.fit_transform(tr.text)]).tocsr()
    Xt = hstack([wv.transform(te.text), cv.transform(te.text)]).tocsr()
    models = {}
    for col, alpha in (("V", 1.0), ("A", 3.0)):
        m = Ridge(alpha=alpha).fit(X, tr[col])
        models[col] = m
        say(f"  EmoBank-from-scratch held-out r ({col}): {corr(m.predict(Xt), te[col]):.2f}")
    # word-level / sentence-level reference for T3: the human ratings themselves
    return (lambda texts: hstack([wv.transform(texts), cv.transform(texts)]).tocsr()), models, eb


# ----------------------------------------------------------------------------- tests

def t1_split_half(d, fan, emb):
    say("\n## T1 Split-half reliability (first half vs second half of each speech)\n")
    say("| Method | Rows | Half-half r | Spearman-Brown reliability | Max corr with any target |")
    say("|---|---|---|---|---|")
    out = {}
    fr = d[d.lang == "fr"]
    if fan is not None and len(fr):
        h1, h2 = [], []
        for text in fr.clean_text:
            tok = fr_tokens(text)
            k = len(tok) // 2
            h1.append(fan_score(tok[:k], fan)[:2])
            h2.append(fan_score(tok[k:], fan)[:2])
        h1, h2 = np.array(h1), np.array(h2)
        for j, name in enumerate(("valence", "arousal")):
            r = corr(h1[:, j], h2[:, j])
            rel = 2 * r / (1 + r) if r > 0 else np.nan
            out[f"FAN {name}"] = rel
            say(f"| FAN {name} (French) | {len(fr)} | {r:+.3f} | {rel:.3f} | {np.sqrt(rel) if rel == rel else float('nan'):.2f} |")
    en = d[d.lang == "en"]
    if emb is not None and len(en):
        vec, models, _ = emb
        words = en.clean_text.astype(str).str.split()
        a = words.map(lambda w: " ".join(w[: len(w) // 2])).tolist()
        b = words.map(lambda w: " ".join(w[len(w) // 2:])).tolist()
        long = (words.map(len) >= 4).to_numpy()
        Xa, Xb = vec(a), vec(b)
        for col, name in (("V", "valence"), ("A", "arousal")):
            pa, pb = models[col].predict(Xa)[long], models[col].predict(Xb)[long]
            r = corr(pa, pb)
            rel = 2 * r / (1 + r) if r > 0 else np.nan
            out[f"EmoBank {name}"] = rel
            say(f"| EmoBank {name} (English, >= 4 words) | {long.sum()} | {r:+.3f} | {rel:.3f} | {np.sqrt(rel) if rel == rel else float('nan'):.2f} |")
    say("\nReading: reliability is the share of a signal's variance that is stable within the speech. "
        "A signal can correlate with the target at most sqrt(reliability), whatever model uses it.")
    return out


def t2_mtmm(d):
    say("\n## T2 Convergent and discriminant validity (multitrait-multimethod)\n")
    res = {}
    for lang, label in (("fr", "French speeches"), ("en", "English speeches")):
        s = d[d.lang == lang]
        methods = {"NRC (organisers)": ("nrc_V_mean", "nrc_A_mean"),
                   ("FAN" if lang == "fr" else "EmoBank"): ("own_v", "own_a")}
        if "pred_v" in s and s["pred_v"].notna().any():
            methods["Final predictions"] = ("pred_v", "pred_a")
        names = list(methods)
        say(f"**{label}** ({len(s)} rows). Same trait, different method (convergent) vs different trait:\n")
        say("| Pair | Valence-valence | Arousal-arousal | Valence-arousal (cross) |")
        say("|---|---|---|---|")
        conv, disc = [], []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                (vi, ai), (vj, aj) = methods[names[i]], methods[names[j]]
                vv, aa = corr(s[vi], s[vj]), corr(s[ai], s[aj])
                cross = np.nanmean([abs(corr(s[vi], s[aj])), abs(corr(s[ai], s[vj]))])
                conv += [vv, aa]
                disc.append(cross)
                say(f"| {names[i]} / {names[j]} | {vv:+.2f} | {aa:+.2f} | {cross:.2f} |")
        within = [abs(corr(s[v], s[a])) for v, a in methods.values()]
        say("(FAN within-method r is inflated: valence and arousal share the same evidence weight hits/(hits+5).)" if lang == "fr" else "")
        say(f"\nWithin-method valence-arousal |r|: " + ", ".join(f"{n} {w:.2f}" for n, w in zip(names, within)))
        res[lang] = (np.nanmean(conv), np.nanmean(disc))
        say(f"Mean convergent r = {res[lang][0]:+.2f}; mean cross-trait |r| = {res[lang][1]:.2f}\n")
    return res


def quad(v, a):
    v, a = zs(v), zs(a)
    m = np.isfinite(v) & np.isfinite(a)
    X = np.column_stack([np.ones(m.sum()), v[m], v[m] ** 2 - 1])
    b, *_ = np.linalg.lstsq(X, a[m], rcond=None)
    r2q = 1 - np.var(a[m] - X @ b) / np.var(a[m])
    r2l = corr(v[m], a[m]) ** 2
    return b[1], b[2], r2l, r2q


def t3_ushape(d, fan_table, emb, fig_dir):
    say("\n## T3 Valence-arousal relation: linear and U-shaped parts\n")
    say("Arousal (standardised) regressed on valence and valence^2. A positive quadratic term means "
        "both very negative and very positive items are more aroused.\n")
    say("| Data | Level | n | Linear slope | Quadratic term | R2 linear | R2 with quadratic |")
    say("|---|---|---|---|---|---|---|")
    series = {}
    if fan_table is not None:
        series["FAN human ratings"] = ("word", fan_table.v.to_numpy(), fan_table.a.to_numpy())
    if emb is not None:
        eb = emb[2]
        series["EmoBank human ratings"] = ("sentence", eb.V.to_numpy(), eb.A.to_numpy())
    ok = (d.nrc_hit_count_log >= np.log1p(5)).to_numpy() if "nrc_hit_count_log" in d else np.ones(len(d), bool)
    series["NRC (organisers), >= 5 hits"] = ("speech", d.nrc_V_mean.to_numpy()[ok], d.nrc_A_mean.to_numpy()[ok])
    if "pred_v" in d and d["pred_v"].notna().any():
        series["Final predictions"] = ("speech", d.pred_v.to_numpy(), d.pred_a.to_numpy())
    rows = {}
    for name, (lvl, v, a) in series.items():
        b1, b2, r2l, r2q = quad(v, a)
        rows[name] = (b1, b2)
        n = int((np.isfinite(v) & np.isfinite(a)).sum())
        say(f"| {name} | {lvl} | {n} | {b1:+.2f} | {b2:+.2f} | {r2l:.3f} | {r2q:.3f} |")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(series), figsize=(3.2 * len(series), 3.0), sharey=True)
        for ax, (name, (lvl, v, a)) in zip(np.atleast_1d(axes), series.items()):
            v, a = zs(v), zs(a)
            m = np.isfinite(v) & np.isfinite(a)
            v, a = v[m], a[m]
            bins = np.quantile(v, np.linspace(0, 1, 21))
            idx = np.clip(np.digitize(v, bins[1:-1]), 0, 19)
            mv = [v[idx == k].mean() for k in range(20) if (idx == k).any()]
            ma = [a[idx == k].mean() for k in range(20) if (idx == k).any()]
            ax.plot(mv, ma, marker="o", ms=4, lw=2, color="#2a6f97")
            ax.axhline(0, color="#999", lw=0.8)
            ax.set_title(name, fontsize=9)
            ax.set_xlabel("valence (sd)", fontsize=8)
            ax.tick_params(labelsize=7)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        np.atleast_1d(axes)[0].set_ylabel("mean arousal (sd)", fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / "t3_valence_arousal.png", dpi=160)
        say("\n![valence-arousal](t3_valence_arousal.png)")
    except Exception as e:  # figure is optional
        say(f"(figure skipped: {e})")
    return rows


def t4_identical(d):
    say("\n## T4 Identical texts\n")
    t = d.clean_text.astype(str).str.strip()
    cnt = t.map(t.value_counts())
    say("| Chamber | Rows | Share of rows whose exact text occurs elsewhere |")
    say("|---|---|---|")
    for src, g in d.groupby("source"):
        say(f"| {src} | {len(g)} | {(cnt[g.index] > 1).mean():.1%} |")
    say(f"| all | {len(d)} | {(cnt > 1).mean():.1%} |")
    top = t.value_counts().head(5)
    say("\nMost repeated: " + "; ".join(f"\"{k}\" ({v})" for k, v in top.items()))
    num = [c for c in d.columns if c.startswith(("nrc_", "glove_", "native_", "en_", "ctx_", "log_n"))]
    rep = d[cnt >= 3].assign(_t=t[cnt >= 3])
    spread = rep.groupby("_t")[num].std().fillna(0).max()
    varying = int((spread > 1e-9).sum())
    say(f"\nOrganiser features that vary between copies of the same text: **{varying} of {len(num)}**.")
    if "pred_v" in d and d["pred_v"].notna().any():
        for col, name in (("pred_v", "valence"), ("pred_a", "arousal")):
            g = rep.assign(p=d.loc[rep.index, col]).groupby("_t")["p"]
            within = (g.transform("var").fillna(0)).mean()
            say(f"Final {name}: within-text variance among repeated texts = {within / d[col].var():.1%} "
                "of total variance (only the chamber and language corrections can create it).")
    eff = d.groupby(t).ngroups
    say(f"\nDistinct texts: {eff} for {len(d)} rows (effective sample {eff / len(d):.0%} of rows).")
    return varying, (cnt > 1).mean()


def t8_known_groups(d):
    say("\n## T8 Known groups\n")
    has_pred = "pred_v" in d and d["pred_v"].notna().any()
    cols = ("pred_v", "pred_a") if has_pred else ("nrc_V_mean", "nrc_A_mean")
    say(f"Signal tested: {'final predictions' if has_pred else 'organiser NRC means (no predictions for these ids)'}. "
        "Difference in standardised units between the group and the rest of its language, with 95% interval.\n")
    say("| Group | Expected | n | Valence diff | Arousal diff |")
    say("|---|---|---|---|---|")
    groups = {
        "applause cue": (d.native_applause_cue > 0, "V+ A+"),
        "laughter cue": (d.native_laughter_cue > 0, "V+"),
        "interruption cue": (d.native_interruption_cue > 0, "A+"),
        "exclamation present": (d.exclamation_present > 0, "A+"),
        "procedural formula": (d.clean_text.astype(str).str.strip().str.match(PROCEDURAL), "A- (neutral)"),
        "question present": (d.question_present > 0, "?"),
    }
    out = {}
    for name, (mask, exp) in groups.items():
        mask = mask.fillna(False).to_numpy(bool)
        cells = []
        for c in cols:
            z = d.groupby("lang")[c].transform(lambda x: (x - x.mean()) / x.std()).to_numpy()
            g, r = z[mask], z[~mask]
            if len(g) < 5:
                cells.append("n/a")
                continue
            diff = g.mean() - r.mean()
            se = np.sqrt(g.var() / len(g) + r.var() / len(r))
            out[(name, c)] = diff
            cells.append(f"{diff:+.2f} [{diff - 1.96 * se:+.2f}, {diff + 1.96 * se:+.2f}]")
        say(f"| {name} | {exp} | {mask.sum()} | {cells[0]} | {cells[1]} |")
    return out


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--x", required=True)
    ap.add_argument("--fan")
    ap.add_argument("--emobank")
    ap.add_argument("--pred-valence")
    ap.add_argument("--pred-arousal")
    ap.add_argument("--max-rows", type=int, default=60_000, help="random rows used (speed); 0 = all")
    ap.add_argument("--out", default="docs/validity")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    head = pd.read_csv(args.x, nrows=0).columns
    keep = ["id", "clean_text", "source"] + [c for c in head if c.startswith(
        ("nrc_V_mean", "nrc_A_mean", "native_", "exclamation_present", "question_present", "nrc_", "glove_", "en_", "ctx_", "log_n"))]
    parts, rng = [], np.random.default_rng(0)
    total = sum(1 for _ in open(args.x, encoding="utf-8", errors="ignore")) - 1 if args.max_rows else 0
    frac = 1.0 if not args.max_rows or total <= args.max_rows else args.max_rows / total
    for ch in pd.read_csv(args.x, usecols=list(dict.fromkeys(keep)), chunksize=50_000,
                          dtype={"clean_text": str}, keep_default_na=False, na_values=[""]):
        parts.append(ch[rng.random(len(ch)) < frac] if frac < 1 else ch)
    d = pd.concat(parts, ignore_index=True)
    d["clean_text"] = d["clean_text"].fillna("")
    d = d.copy()
    d["lang"] = np.where(d.source.isin(FRENCH), "fr", "en")
    say(f"# Label-free validity checks\n\nRows used: {len(d)} (sampling fraction {frac:.3f}) from `{Path(args.x).name}`.")

    for col, path in (("pred_v", args.pred_valence), ("pred_a", args.pred_arousal)):
        if path:
            p = pd.read_csv(path)
            d = d.merge(p.rename(columns={p.columns[1]: col}), on="id", how="left")
            say(f"Predictions `{Path(path).name}` matched for {d[col].notna().mean():.0%} of rows.")

    fan = fan_table = emb = None
    if args.fan:
        fan, fan_table = load_fan(args.fan)
        say(f"FAN: {len(fan)} words.")
    if args.emobank:
        emb = train_emobank(args.emobank)

    own_v, own_a = np.full(len(d), np.nan), np.full(len(d), np.nan)
    if fan is not None:
        fr = np.flatnonzero(d.lang.eq("fr").to_numpy())
        sc = np.array([fan_score(fr_tokens(t), fan)[:2] for t in d.clean_text.iloc[fr]])
        own_v[fr], own_a[fr] = sc[:, 0], sc[:, 1]
    if emb is not None:
        en = np.flatnonzero(d.lang.eq("en").to_numpy())
        X = emb[0](d.clean_text.iloc[en].tolist())
        own_v[en], own_a[en] = emb[1]["V"].predict(X), emb[1]["A"].predict(X)
    d = d.assign(own_v=own_v, own_a=own_a)

    t1_split_half(d, fan, emb)
    t2_mtmm(d)
    t3_ushape(d, fan_table, emb, out)
    t4_identical(d)
    t8_known_groups(d)

    (out / "text_checks.md").write_text("\n".join(LINES) + "\n", encoding="utf-8")
    print(f"\nwrote {out / 'text_checks.md'}")


if __name__ == "__main__":
    main()
