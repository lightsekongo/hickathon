"""Leaderboard-side checks of the method: calibration, public/private robustness, ablation.

  T5  calibration      Every score we wrote down *before* submitting, against the score obtained;
                       plus the offline evaluator's leave-one-out predictions of every measured file.
  T6  public/private   How far can the final (private) score fall from the public one? Sampling
                       error of a CCC on n rows, plus the adaptive-overfitting term of fitting p
                       parameters (or, worst case, k queries) on the public subset.
  T7  ablation         Where the points came from: each step's gain, and its share of the final
                       squared score (orthogonal probes add in squares: C^2 = C_b^2 + C_r^2).

Uses only submitted files and their public scores (no labels).

    python -m experiments.validity.leaderboard --folder outputs/blend --out docs/validity
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# submitted at the common scale of each target, with their public score (docs/MODEL_LOG.md)
MEASURED = {
    "arousal": {"arousal_blend_w025.csv": 0.57, "probe_student.csv": 0.03, "probe_len_scale_arousal.csv": -0.14,
                "arousal_ortho1.csv": 0.59, "arousal_emobank_bet.csv": 0.59, "arousal_projection_bet.csv": 0.63,
                "probe_language_level_arousal.csv": -0.20, "arousal_lang_final.csv": 0.67},
    "valence": {"valence_best_047.csv": 0.47, "valence_student_direct.csv": 0.46, "valence_combo1.csv": 0.48,
                "valence_emobank_bet.csv": 0.50, "probe_language_level_valence.csv": 0.15,
                "valence_projection_bet_lang.csv": 0.52, "valence_length_bet.csv": 0.49,
                "valence_final.csv": 0.53},
}

# scores written in the log before the submission (point predictions only), and what came back
PREREGISTERED = [
    ("valence_combo1", "valence", 0.484, 0.48, "orthogonal probe of the student"),
    ("arousal_ortho1", "arousal", 0.587, 0.59, "length heteroscedasticity probe"),
    ("arousal_lang_final", "arousal", 0.668, 0.67, "three probes, weights Sigma^-1 c"),
    ("valence_final", "valence", 0.531, 0.53, "measured length sign, optimal dose"),
]
# interval predictions made before the method existed (kept to be honest about misses)
EARLY = [("arousal_blend_w025", "arousal", (0.58, 0.74), 0.57, "two-signal blend, guessed rho of team file")]

STEPS = {
    "arousal": [("NRC lexicon alone", 0.08), ("+ team model and our rhetoric composite (A3)", 0.52),
                ("reweighted blend (A4)", 0.57), ("+ length heteroscedasticity", 0.59),
                ("+ projection on organiser features", 0.63), ("+ French/English level", 0.67)],
    "valence": [("lexicon ensemble", 0.47), ("+ denoising student", 0.48), ("+ EmoBank (English)", 0.50),
                ("+ language level and projection", 0.52), ("+ length (measured sign)", 0.53)],
}
N_TEST = 372_812
LINES = []


def say(s=""):
    print(s)
    LINES.append(s)


def z(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / x.std()


def load(folder, names):
    ids, cols, used = None, [], []
    for n in names:
        p = folder / n
        if not p.exists():
            say(f"(missing, skipped: {n})")
            continue
        d = pd.read_csv(p)
        if ids is None:
            ids = d["id"].to_numpy()
        else:
            d = d.set_index("id").loc[ids].reset_index()
        cols.append(z(d.iloc[:, 1]))
        used.append(n)
    return np.column_stack(cols), used


def t5(folder, fig_dir):
    say("## T5 Calibration of our score predictions\n")
    say("Scores written down before submitting, against the public score (2 decimals, so +/-0.005):\n")
    say("| File | Target | Predicted | Obtained | Error | Method |")
    say("|---|---|---|---|---|---|")
    for f, t, p, o, m in PREREGISTERED:
        say(f"| `{f}` | {t} | {p:.3f} | {o:.2f} | {o - p:+.3f} | {m} |")
    for f, t, (lo, hi), o, m in EARLY:
        say(f"| `{f}` | {t} | {lo:.2f}-{hi:.2f} | {o:.2f} | miss (below range) | {m} (before the probing method) |")
    err = np.array([o - p for _, _, p, o, _ in PREREGISTERED])
    say(f"\nPoint predictions: {len(err)}, all within the leaderboard rounding (max |error| {np.abs(err).max():.3f}).")

    say("\nOffline evaluator, leave-one-out: each measured file predicted from all the others.\n")
    say("| Target | File | Measured | Predicted | Explained by others |")
    say("|---|---|---|---|---|")
    pts = []
    for target, meas in MEASURED.items():
        Z, used = load(folder, list(meas))
        s = np.array([meas[n] for n in used])
        for k, n in enumerate(used):
            keep = [j for j in range(len(used)) if j != k]
            a, *_ = np.linalg.lstsq(Z[:, keep], Z[:, k], rcond=1e-2)
            fit = Z[:, keep] @ a
            r2 = 1 - np.var(Z[:, k] - fit) / np.var(Z[:, k])
            pred = float(a @ s[keep])
            flag = "" if r2 > 0.95 else " (mostly new: not predictable)"
            say(f"| {target} | `{n}` | {s[k]:+.2f} | {pred:+.3f} | {r2:.0%}{flag} |")
            if r2 > 0.95:
                pts.append((target, s[k], pred))
    e = np.array([m - p for _, m, p in pts])
    say(f"\nPredictable files: {len(e)}; mean |error| {np.abs(e).mean():.3f}, max {np.abs(e).max():.3f}.")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(4.2, 4.0))
        lim = (-0.25, 0.72)
        ax.plot(lim, lim, color="#999", lw=0.8)
        ax.fill_between(lim, np.array(lim) - 0.015, np.array(lim) + 0.015, color="#ddd", lw=0)
        for target, color, marker in (("arousal", "#c8553d", "o"), ("valence", "#2a6f97", "s")):
            q = [(m, p) for t, m, p in pts if t == target]
            ax.scatter([p for _, p in q], [m for m, _ in q], s=36, color=color, marker=marker,
                       edgecolor="white", linewidth=1.5, label=f"{target} (leave-one-out)", zorder=3)
        for f, t, p, o, _ in PREREGISTERED:
            ax.scatter(p, o, s=90, facecolor="none", edgecolor="black", linewidth=1.2, zorder=4)
        ax.scatter([], [], s=90, facecolor="none", edgecolor="black", label="predicted before submitting")
        ax.set_xlabel("predicted score", fontsize=9)
        ax.set_ylabel("public leaderboard score", fontsize=9)
        ax.set_xlim(lim), ax.set_ylim(lim)
        ax.legend(fontsize=7, frameon=False, loc="upper left")
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.tick_params(labelsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / "t5_calibration.png", dpi=160)
        say("\n![calibration](t5_calibration.png)\n\nGrey band: +/-0.015.")
    except Exception as ex:
        say(f"(figure skipped: {ex})")


def t6(dup_share=0.115, params=None, queries=None):
    params = params or {"arousal": 5, "valence": 5}
    queries = queries or {"arousal": 14, "valence": 11}
    final = {"arousal": 0.67, "valence": 0.53}
    say("\n## T6 How far can the private score fall from the public one?\n")
    say("Public share of the test set unknown; three cases. n is reduced by the share of repeated texts "
        f"({dup_share:.1%}), which add no independent information. Sampling: sd of a correlation on n rows "
        "≈ (1 − ρ²)/sqrt(n), for the public-private difference sqrt(1/n_pub + 1/n_priv). Adaptivity: "
        "fitting p parameters on the public rows inflates the public score by about p/(2ρ n_pub) "
        "(optimism of a least-squares fit); worst case over k adaptive queries, sqrt(k/n_pub) "
        "(Blum & Hardt 2015).\n")
    say("| Target | Public share | n public | Sampling sd of gap | Parametric optimism | Worst case sqrt(k/n) |")
    say("|---|---|---|---|---|---|")
    for t, rho in final.items():
        for f in (0.2, 0.3, 0.5):
            n_pub = f * N_TEST * (1 - dup_share)
            n_priv = (1 - f) * N_TEST * (1 - dup_share)
            sd = (1 - rho ** 2) * np.sqrt(1 / n_pub + 1 / n_priv)
            opt = params[t] / (2 * rho * n_pub)
            worst = np.sqrt(queries[t] / n_pub)
            say(f"| {t} | {f:.0%} | {n_pub:,.0f} | {sd:.4f} | {opt:.5f} | {worst:.3f} |")
    say("\nReading: sampling noise and the bias of our few fitted parameters are both below 0.005, the "
        "leaderboard rounding. Only the worst-case bound (a method that would exploit every query) reaches "
        "about 0.01. Our final files should keep their public score to within ±0.01 on the private subset.")


def t7(fig_dir):
    say("\n## T7 Ablation: where the points came from\n")
    for t, steps in STEPS.items():
        say(f"**{t.capitalize()}**\n")
        say("| Step | Score | Gain | Share of final score² |")
        say("|---|---|---|---|")
        prev = 0.0
        fin = steps[-1][1] ** 2
        for name, s in steps:
            say(f"| {name} | {s:.2f} | {s - prev:+.2f} | {(s ** 2 - prev ** 2) / fin:.0%} |")
            prev = s
        say("")
    say("Note: the first arousal score (0.08) was a lexicon at a deliberately wrong scale (scale probing), "
        "so the 0.08 → 0.52 step mixes a better signal and a correct scale.")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6), sharey=True)
        for ax, (t, steps), color in zip(axes, STEPS.items(), ("#c8553d", "#2a6f97")):
            xs, ys = range(len(steps)), [v for _, v in steps]
            ax.step(xs, ys, where="post", color=color, lw=2)
            ax.plot(xs, ys, "o", color=color, ms=7, mec="white", mew=1.5)
            for i, (name, v) in enumerate(steps):
                ax.annotate(f"{v:.2f}", (i, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7)
            ax.set_xticks(list(xs))
            ax.set_xticklabels([n.replace("+ ", "") for n, _ in steps], fontsize=6, rotation=35, ha="right")
            ax.set_title(f"{t}: public CCC after each step", fontsize=9)
            ax.set_ylim(0, 0.75)
            ax.tick_params(axis="y", labelsize=7)
            ax.grid(axis="y", color="#e5e5e5", lw=0.6)
            for s_ in ("top", "right"):
                ax.spines[s_].set_visible(False)
        fig.tight_layout()
        fig.savefig(fig_dir / "t7_ablation.png", dpi=160)
        say("\n![ablation](t7_ablation.png)")
    except Exception as ex:
        say(f"(figure skipped: {ex})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", default="outputs/blend")
    ap.add_argument("--out", default="docs/validity")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    say("# Leaderboard-side checks\n")
    t5(Path(args.folder), out)
    t6()
    t7(out)
    (out / "leaderboard_checks.md").write_text("\n".join(LINES) + "\n", encoding="utf-8")
    print(f"\nwrote {out / 'leaderboard_checks.md'}")


if __name__ == "__main__":
    main()
