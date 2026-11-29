# Measuring emotion in parliament without a single label

> The present code is developed during a contest called « HI!CKATHON » organized at the request of
> HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center.

**Hi!ckathon 2026, task 1, Group 20.** Predicting the valence and arousal of 372,812 parliamentary
speeches (Assemblée nationale, Sénat, House of Commons, US Congress, 1988–2026) when no training label
exists, the metric is Lin's concordance correlation, and pretrained models are forbidden.

| Target | Public leaderboard (CCC) | Starting point | Final file |
|---|---|---|---|
| Arousal | **0.69** | 0.08 | `outputs/blend/arousal_final2.csv` |
| Valence | **0.53** | 0.47 | `outputs/blend/valence_final2.csv` |

Seven of our submissions came with a score written down before we sent them: six were right to the
second decimal, one early guess was not. No pretrained model was used anywhere in task 1. The point of this repository is less the two numbers than
the way we got them: when there is nothing to train on and nothing to validate against, every claim
has to be turned into a measurement.

---

## The web page: *Ça chauffe*

**Ça chauffe** ("it's heating up") is a thermometer for parliament, built from our predictions. It
shows which subjects really heat up the debate and which spikes are only noise.

| Section | What you can do |
|---|---|
| Warming stripes | See decades of tone per chamber, one stripe per month, quarter or year; colours fade to grey when a change is within its uncertainty; legislatures and elections are marked |
| Where is it really heating up? | For each subject, the latest year against the three before: *heating up*, *within the noise* or *too few speeches* |
| Explore a sitting | A calendar of every sitting day; open a day to see its tone from the first speech to the last, its subjects, whether it has been this hot before on the same subject, and links to the official record and video archive |
| Same subject, two chambers | Assemblée vs Sénat, Commons vs Congress, with 95% intervals |
| For researchers | The rules every number follows, and the aggregates as CSV |

The page embeds aggregates only: no speech text and no speaker name (rules, article 7 bis).

**Open it.** The page is one self-contained file, `site/index.html`: open it in any browser, no
server needed.

**Rebuild it** (a few minutes; needs `x_test_final.csv` and our two final prediction files):

```bash
D="$HOME/Desktop/"'Hi!'      # folder holding the competition files
python -m experiments.observatory.build_data --x "$D/x_test_final.csv" \
    --pred-valence outputs/blend/valence_final2.csv --pred-arousal outputs/blend/arousal_final2.csv
open site/index.html          # macOS; on Windows: start site/index.html
```

**Publish it online (GitHub Pages).** Copy the page into `docs/` and push:

```bash
cp site/index.html docs/index.html
git add docs/index.html && git commit -m "Publish the web page" && git push
```

Then, on GitHub: *Settings → Pages → Build and deployment → Deploy from a branch*, pick the branch
and the `/docs` folder, and save. The page appears at `https://<owner>.github.io/<repo>/` after a
minute or two.

---

## Contents

1. [The challenge](#1-the-challenge)
2. [Why it is hard](#2-why-it-is-hard)
3. [What the literature says](#3-what-the-literature-says)
4. [Our approach in one picture](#4-our-approach-in-one-picture)
5. [Measuring without labels](#5-measuring-without-labels)
6. [Signals and experiments](#6-signals-and-experiments)
7. [Results](#7-results)
8. [Is any of this real? Label-free validity checks](#8-is-any-of-this-real-label-free-validity-checks)
9. [What we learned](#9-what-we-learned)
10. [Rules and integrity](#10-rules-and-integrity)
11. [Limitations and future work](#11-limitations-and-future-work)
12. [Reproducing the work](#12-reproducing-the-work)
13. [Repository map](#13-repository-map)
14. [References](#14-references)

---

## 1. The challenge

Each speech has two hidden scores in [0, 1]:

- **valence** (`valence_chunks_weighted_mean`): how pleasant or unpleasant the speech sounds;
- **arousal** (`arousal_chunks_weighted_mean`): how calm or agitated it is.

These are the two axes of Russell's circumplex model of affect (Russell, 1980). The target names
suggest how they were made: the speech is cut into chunks, each chunk is scored, and the scores are
averaged with weights. We never saw that scorer.

| | |
|---|---|
| Data | 869,896 "train" speeches and 372,812 test speeches, original text plus 214 engineered features (style, NRC lexicon statistics, GloVe means, pronouns, rhetorical markers, local emotional context) |
| Labels | **none**, for train or test (confirmed by the organisers) |
| Metric | Lin's CCC, one public leaderboard per target, computed on a subset of the test set; the final ranking uses a different subset |
| Budget | a handful of submissions per target, rounded to two decimals |
| Rules | no pretrained models, no paid APIs or personal GPUs, no AutoML, no scraping, no reconstruction of test labels |

Lin's CCC rewards correlation **and** getting the mean and spread right:

$$\text{CCC} = \frac{2\,\text{cov}(p, y)}{\sigma_p^2 + \sigma_y^2 + (\mu_p - \mu_y)^2}$$

For a prediction written as $p = \mu + \sigma z$ with $z$ standardised, the CCC equals the correlation
$\rho(z, y)$ times a factor that depends only on $(\mu, \sigma)$. That factor is 1 at the true mean and
spread. So the problem splits in two: **find the scale** (μ, σ) and **find the signal** z.

## 2. Why it is hard

Four facts from our exploratory analysis ([`experiments/lexicon_student/results/eda/summary.md`](experiments/lexicon_student/results/eda/summary.md),
[`docs/VALIDATION.md`](docs/VALIDATION.md)) shaped everything that followed.

**Speeches are short.** Median 36 words; 10% have five words or fewer ("Très bien.", "Will the hon.
Gentleman give way?"). A lexicon mean over three words has a noise four times larger than the true
differences between speeches.

**Arousal is barely in the words.** The NRC arousal lexicon scored 0.08 on the leaderboard. This is
consistent with Cochrane et al. (2022), who found that transcripts carry sentiment but little of the
arousal that listeners perceive in the voice.

**Two languages, one leaderboard.** Half the speeches are French, half English. The organisers'
lexicon features appear to be computed on English material, French included. The pooled CCC is driven
by the mean and spread of each group, so a model can be good inside each chamber and still lose points
by placing the chambers wrongly (a Simpson-type effect).

**A lot of text repeats.** 21.8% of train rows and 19.9% of test rows repeat a text found elsewhere
("Quel est l'avis du Gouvernement ?" appears 21,198 times in train). Random folds would leak.

## 3. What the literature says

The full review (37 references, with the reading level of each source) is in
[`docs/STATE_OF_THE_ART.md`](docs/STATE_OF_THE_ART.md). The parts that guided our choices:

| Question | What we took from it |
|---|---|
| How do valence and arousal relate? | Arousal grows with the distance of valence from neutral, a V or U shape (Kuppens et al., 2013; Yik et al., 2023). Arousal can be partly read from the *intensity* of valence. |
| What do lexicons capture? | NRC VAD (Mohammad, 2018, 2025), Warriner et al. (2013), FAN for French (Monnier & Syssau, 2014). Good for valence, weak for arousal, noisy on short texts. |
| How is emotion expressed in parliament? | Emotive rhetoric aimed at the gallery (Osnabrügge et al., 2021), an emotion-versus-reason axis in word space (Gennaro & Ash, 2022), lexicon-based measures of parliamentary emotion (Rheault et al., 2016). |
| How do you learn without labels? | Weak supervision and noisy students (Ratner et al., 2017; Xie et al., 2020), empirical-Bayes shrinkage (Efron & Morris, 1975), combining correlated forecasts (Smith & Wallis, 2009). |
| What does a leaderboard reveal? | Each query leaks information about the hidden labels (Whitehill, 2018), and adaptive use overfits at a rate of about √(k/n) (Blum & Hardt, 2015). We used the leaderboard to measure a few directions, never to reconstruct labels. |
| How do you combine and calibrate predictors? | Optimal linear combination of correlated forecasts (Bates & Granger, 1969); calibration of a score by a monotone transform (Zadrozny & Elkan, 2002). Both assume labelled data. |

**Where we go beyond it.** The literature treats a leaderboard either as a scoreboard or as an attack
surface. We treat it as a **measurement instrument with a known transfer function**: because Lin's
CCC factorises into a scale factor and a correlation, a file built orthogonal to the current best
returns, in one query, the exact covariance of one chosen direction with the hidden target. Three
consequences that we have not seen written down for the label-free setting:

1. **Blind forecast combination.** The Bates–Granger weights Σ⁻¹c are computed with c measured on the
   leaderboard and Σ computed on the test features, so the combined score is known *before* the file is
   submitted (6 of 6 such predictions exact at two decimals).
2. **Blind calibration.** The target's spread and the curvature of the link between our score and the
   target are measured by two queries (a rescaled copy and the orthogonalised square of our own
   prediction), which replaces the labelled calibration set that isotonic or Platt-type methods need.
3. **Saturation diagnostics.** When structural probes (scale, shape, group levels and spreads,
   cross-target transfer) all return values near zero, the remaining error is shown to be outside the
   structure of the problem. This is what we observe for valence (section 9).

## 4. Our approach in one picture

```mermaid
flowchart LR
    subgraph inputs[What we have]
        T[Speech text<br/>FR + EN]
        F[214 organiser<br/>features]
        H[Public human ratings<br/>EmoBank, FAN]
    end

    subgraph signals[Signals built from scratch]
        L[Lexicon views<br/>NRC, VADER, Hu-Liu]
        S[Denoising student<br/>TF-IDF + ridge]
        R[Arousal markers<br/>rhetoric, V-shape,<br/>emotion axis]
        E[EmoBank model<br/>trained from scratch]
    end

    subgraph structure[Structural corrections]
        LEN[Length<br/>heteroscedasticity]
        PROJ[Projection on the<br/>feature span]
        LANG[French / English<br/>level and spread]
        SHAPE[Target shape<br/>spread and curvature]
        CH[Chamber<br/>levels]
    end

    LB{{Public leaderboard<br/>one number per query}}
    OUT[Final files<br/>arousal 0.69<br/>valence 0.53]

    T --> L & S & R & E
    H --> E
    F --> PROJ
    L & S & R & E --> LB
    LEN & PROJ & LANG & SHAPE & CH --> LB
    LB -- orthogonal probes<br/>and offline evaluator --> OUT
```

Three ideas carry the work:

1. **Separate scale from signal.** The scale (μ, σ) of each target is measured, not assumed.
2. **Ask the leaderboard one precise question at a time.** Each submission isolates a single new
   direction, so its score says exactly what that direction adds.
3. **Predict before submitting.** An offline evaluator built from earlier scores predicts each new
   file's score; submissions only go out when the expected gain is worth it.

## 5. Measuring without labels

### 5.1 Scale probing

The same signal submitted at three (mean, sd) settings gives three CCC values, and three equations in
three unknowns: the target's mean, its sd, and the signal's correlation
([`src/probe_scale.py`](src/probe_scale.py), [`experiments/blend/calibrate.py`](experiments/blend/calibrate.py)).
Valence: μ = 0.485, σ = 0.082. Arousal: μ = 0.516, measured once we had a strong signal.

### 5.2 Orthogonal probes

Let $b$ be the current best file, with score $C_b$. Take any candidate signal, remove everything it
shares with $b$ (Gram–Schmidt), and submit the remainder $r$ at the best file's scale. Its score $C_r$
is proportional to its covariance with the target, with the same proportionality constant as $b$.
The best combination of the two is then known exactly, without knowing the target:

$$C_{b+r}^{\star} = \sqrt{C_b^2 + C_r^2}, \qquad \text{weights} \propto (C_b,\ C_r)$$

With several probes $r_1, \dots, r_k$, correlated with each other (matrix Σ, computed on the test
features), the weights are $\Sigma^{-1}c$ and the score is $\sqrt{C_b^2 + c^\top \Sigma^{-1} c}$.
A negative probe is as useful as a positive one: it says which way to move.

```mermaid
sequenceDiagram
    participant Us
    participant LB as Public leaderboard
    Us->>Us: build candidate signal u
    Us->>Us: r = u minus its projection on best b
    Us->>Us: offline evaluator: is r new information?
    Us->>LB: submit r at the scale of b
    LB-->>Us: C_r (e.g. -0.14)
    Us->>Us: new best = C_b·b + C_r·r, expected sqrt(C_b² + C_r²)
    Us->>LB: submit only if the gain is visible at 2 decimals
    LB-->>Us: score, compared with the prediction
```

Implementation: [`experiments/blend/orthoprobe.py`](experiments/blend/orthoprobe.py). Checked on
simulated targets first (predicted 0.5998, obtained 0.5997 with three probes, one negative).

### 5.3 Offline evaluator

Every submitted file is a covariance measurement. Any new candidate $u$ can be regressed on the
standardised submitted files $Z$: $u = Za + e$. Then $\text{cov}(u, y) = \sum_k a_k\,\text{cov}(F_k, y) + \text{cov}(e, y)$,
so the predicted score is $\sum_k a_k s_k$, exact when the unmeasured residual $e$ carries no signal.
The tool also reports how much of the candidate is unmeasured, which is how much of the submission
would be a bet ([`experiments/blend/evaluate.py`](experiments/blend/evaluate.py)).

Leave-one-out on our own submissions: 14 predictable files, mean error 0.004, max 0.011
(section 8).

### 5.4 Blind calibration: measuring the target's shape

CCC depends on the prediction's mean, spread and correlation only; the correlation itself depends on
whether our score and the target are linearly related. Three one-parameter questions, each answered by
one submission:

| Question | Query | Answer |
|---|---|---|
| What is the target's spread? | the best arousal file, unchanged except stretched to sd 0.10 (from 0.070) | scores 0.67 and 0.65 at the two spreads solve for σ = **0.077** (0.073–0.080 over the rounding); the earlier assumption of 0.070 cost only 0.003 |
| Is the link curved? | the square of our own standardised prediction, orthogonalised against it | **−0.11**: our arousal has too long an upper tail (skewness 1.7); the optimal file flattens it |
| Do chambers differ beyond language? | a chamber contrast within each language, orthogonalised | arousal **+0.13**, valence **−0.04** |

The curvature query is a first-order, label-free version of isotonic calibration: the sign and size of
the quadratic term are exactly what a calibration curve fitted on labels would estimate first. The
combined file applies all three at their measured dose: predicted **0.694**, obtained **0.69**.

## 6. Signals and experiments

Everything we tried, including what failed. Each row links to a self-contained folder with its own
README. Scores are public CCC; "probe" scores are the contribution of an orthogonal direction.

### 6.1 Arousal

| Step | What | Grounding | Result |
|---|---|---|---|
| NRC arousal lexicon | lexicon mean, shrunk by coverage | Mohammad (2018) | 0.08: the words carry little arousal |
| Arousal markers ([`arousal_signals/`](experiments/arousal_signals/README.md)) | V-shaped intensity of valence, emotive rhetoric (exclamations, interruptions, applause, second-person address), emotion-vs-reason axis learnt per language (PPMI + SVD, SIF weights) | Kuppens et al. (2013); Osnabrügge et al. (2021); Gennaro & Ash (2022) | blended with a team model: **0.52 → 0.57** |
| Arousal student ([`arousal_student/`](experiments/arousal_student/README.md)) | ridge on TF-IDF imitating our composite, out of fold (r = 0.86) | noisy student (Xie et al., 2020) | probe **+0.03**: a model of our own signal learns nothing new (negative result) |
| Length heteroscedasticity ([`blend/length_probes.py`](experiments/blend/length_probes.py)) | the target is a mean over n chunks, so its spread shrinks like √(τ² + σ²/n); our rank-normalised signals have the same spread at every length | how the target is built | probe **−0.14** → **0.59** (predicted 0.587) |
| Scale probe | same signal at mean 0.55 | scale probing | 0.53, a measurement: target mean μ = 0.516 |
| EmoBank from scratch ([`emobank_scratch/`](experiments/emobank_scratch/README.md)) | TF-IDF + ridge trained on EmoBank's human ratings (held-out r = 0.37 for arousal), applied chunk by chunk to English speeches | Buechel & Hahn (2017) | probe **+0.05**, invisible at two decimals |
| Projection on the feature span ([`blend/feature_projection.py`](experiments/blend/feature_projection.py)) | least-squares projection of our prediction onto the 214 organiser features; 80% of our arousal lay in that span | if the target is built from these features, projecting removes our noise outside them | probe **+0.24** → **0.63** |
| Second-order span | squares and French interactions | | saturated (99% already inside) |
| French / English level | one indicator, orthogonalised | Simpson-type pooling effect | probe **−0.20**: French speeches less agitated than we said → **0.67** (predicted 0.668) |
| Target spread (section 5.4) | best file stretched to sd 0.10 | scale probing with a strong signal | 0.65, a measurement: σ = 0.077 |
| Curvature (section 5.4) | square of our own prediction, orthogonalised | label-free calibration | probe **−0.11**: flatten the upper tail |
| Chamber level | Assemblée vs Sénat, Commons vs Congress, within language | pooling effect, one level down | probe **+0.13** |
| Combined | Bates–Granger weights Σ⁻¹c, rescaled to σ = 0.077 | | **0.69** (predicted 0.694) |

### 6.2 Valence

| Step | What | Grounding | Result |
|---|---|---|---|
| Lexicon ensemble | NRC + VADER + Hu-Liu, transferred to French | lexicon methods | **0.47** |
| Lexicon student ([`lexicon_student/`](experiments/lexicon_student/README.md)) | learns the lexicon score from an independent view of the text (TF-IDF ridge + style boosting), combined per speech with an empirical-Bayes posterior: the more lexicon words, the more the speech's own mean counts | weak supervision; Efron & Morris (1975) | 0.46 alone, but **+0.12** of new information → **0.48** (predicted 0.484) |
| Corpus axis ([`valence_views/`](experiments/valence_views/README.md)) | positive-vs-negative axis in a word space learnt per language | Hamilton et al. (2016) | built, not submitted (budget) |
| EmoBank from scratch | same model as for arousal (held-out r = 0.57 for valence), English speeches only | Buechel & Hahn (2017) | probe **+0.15** → **0.50** |
| French / English level | one indicator | pooling effect | probe **+0.15**: French speeches more positive than we said |
| Projection on the feature span | 92% of our valence was already inside | | about +0.05 → **0.52** |
| Length, sign borrowed from arousal | stretch short speeches | prior from the other target | **0.49**: wrong sign. The bet still measured the right direction (+0.11 the other way) |
| Length, measured sign | squeeze short speeches at the optimal dose | measurement | **0.53** (predicted 0.531) |
| Chamber level | same contrast as for arousal, rebuilt against the valence file | pooling effect | probe **−0.04**: chambers already placed right |
| Arousal as a valence signal | our 0.69 arousal file, orthogonalised against valence | circumplex coupling (Kuppens et al., 2013) | probe **0.00**: the valence file already holds everything arousal knows |
| French / English spread | the two languages are scored with different instruments (EmoBank exists in English only) | measurement-invariance logic | probe **+0.05** |
| Combined | Σ⁻¹c weights | | **0.53** (predicted 0.534) |
| French human ratings ([`french_lexicon/`](experiments/french_lexicon/README.md)) | FAN applied to the original French text | Monnier & Syssau (2014) | built after the budget ran out; largely new information (r = 0.16 with the organisers' NRC), **unmeasured** |

### 6.3 A tool for citizens and researchers

[`experiments/observatory/`](experiments/observatory/README.md) turns the predictions into
*Ça chauffe* ([`site/index.html`](site/index.html), described at the top of this page). Every number
carries its uncertainty (empirical-Bayes evidence weight, 95% intervals, "too short to conclude" when
a speech has too few emotion words), verdicts are shown only beyond the noise, and the text under
each chart is computed from the data rather than written in advance.

## 7. Results

![Public CCC after each step](docs/validity/t7_ablation.png)

| | Arousal | Valence |
|---|---|---|
| Lexicon baseline | 0.08 | 0.47 |
| Final public score | **0.69** | **0.53** |
| Share of the final squared score from structural corrections (length, projection, language, shape, chambers) | 32% | 12% |

Orthogonal directions add in squares, so the share of each step is its share of $C^2$. Detailed
decomposition: [`docs/validity/leaderboard_checks.md`](docs/validity/leaderboard_checks.md). Every
submission, its rationale and its derivation: [`docs/MODEL_LOG.md`](docs/MODEL_LOG.md).

The arousal gains came from understanding how the target is built (a mean over chunks, a span of
features, two language groups, a skewed distribution, four chambers), not from adding lexicons. Valence started higher and moved less:
the lexicon ensemble alone accounts for 79% of the final squared score.

## 8. Is any of this real? Label-free validity checks

A leaderboard score is one number on an unknown subset. We added checks that use no label at all
([`experiments/validity/`](experiments/validity/README.md), reports in [`docs/validity/`](docs/validity/)).

**Calibration of our own predictions (T5).** Scores we wrote down before submitting, against what came back:

| File | Predicted | Obtained |
|---|---|---|
| `valence_combo1` | 0.484 | 0.48 |
| `arousal_ortho1` | 0.587 | 0.59 |
| `arousal_lang_final` | 0.668 | 0.67 |
| `valence_final` | 0.531 | 0.53 |
| `arousal_final2` | 0.694 | 0.69 |
| `valence_final2` | 0.534 | 0.53 |
| `arousal_blend_w025` (interval, before the probing method) | 0.58–0.74 | 0.57, a miss |

<img src="docs/validity/t5_calibration.png" width="420" alt="Predicted against obtained leaderboard scores">

**Public versus private (T6).** With the public subset holding 20–50% of the test set, the sampling
sd of the public-private gap is 0.002–0.003, and the optimism of our five or so fitted parameters per
target is below 0.0001. Even the worst-case bound over every query (Blum & Hardt, 2015) is about 0.01.
We expect the final scores to hold within ±0.01.

**Reliability (T1).** Scoring the first and second half of each speech separately, then correcting
with Spearman-Brown: EmoBank reaches a reliability of 0.36–0.39, FAN 0.30–0.33. A signal cannot
correlate with any target above the square root of its reliability, so short speeches cap every
text-based method. This is a property of the data, not of a model.

**Convergent and discriminant validity (T2).** Following Campbell & Fiske (1959): on English
speeches, the organisers' NRC and our EmoBank model agree on valence (r = +0.45) but hardly on arousal
(+0.11), while cross-trait correlations stay near zero (0.02). On French speeches, NRC and FAN agree
only weakly (+0.10), as expected if the organisers' features were computed on English material.

**The valence-arousal U-shape (T3).** Human ratings show it clearly; speech-level averages do not.

![Valence-arousal relation](docs/validity/t3_valence_arousal.png)

| Data | R² linear | R² with quadratic term |
|---|---|---|
| FAN, words rated by French adults | 0.05 | **0.45** |
| EmoBank, sentences | 0.00 | **0.22** |
| Organisers' NRC means, speeches with 5+ hits | 0.001 | 0.004 |

Averaging over a speech washes out the U-shape. It also explains why our V-shaped arousal signal
helped only in combination with others.

**Identical texts (T4).** None of the 189 organiser features we checked varies between copies of the
same text. The features are a pure function of the text: no speaker, date or debate context enters
them. 11.5% of rows repeat a text found elsewhere (Sénat 25%, Assemblée 17%, UK and US about 2%).

**Known groups (T8).** Speeches with an applause cue score higher on both valence (+0.30 sd) and
arousal (+0.40 sd); exclamations raise both; procedural formulas ("La parole est à…", "Quel est
l'avis…") lower both. These are the directions one would predict before looking.

*T1–T4 and T8 currently run on the 10,000-row sample; the full-test run with our final predictions is
one command (section 12).*

## 9. What we learned

1. **Structure beats vocabulary.** Length, the feature span and the language groups brought more
   than any extra lexicon. Understand how the target was built before adding signals.
2. **A model of your own signal learns nothing.** The arousal student scored +0.03: imitating the best
   file only re-learns it. Information has to come from a source the best file does not use.
3. **A weaker view can still help.** The valence student scored 0.46 alone yet added +0.12. What
   matters is the orthogonal part, not the standalone score.
4. **Check redundancy offline before spending a submission.** Several candidates were dropped because
   they correlated 0.95 with something already measured.
5. **Fix group levels before details.** A one-parameter language correction was worth more than any
   new lexical signal (arousal −0.20, valence +0.15, in opposite directions).
6. **A sign borrowed from the other target is a prior, not a measurement.** The valence length bet
   lost (0.49); designed as a measurement, it still told us the right direction.
7. **When the leaderboard is closed, validity can still be measured.** Reliability bounds, convergent
   validity and known groups say what a signal measures without any label.
8. **Calibrate the shape, not only the scale.** The target's spread was nearly what we assumed, but the
   curvature of the link was not (−0.11): a skewed predictor loses correlation against a less skewed
   target. Two queries replaced a labelled calibration set.
9. **Know when to stop.** In valence, four structural probes returned −0.04, 0.00, +0.05 and earlier
   corrections were already in. The remaining error is not in the structure of the problem but in
   meaning (negation, irony, context), which no lexicon or from-scratch model on 10,000 sentences
   captures. We stopped spending queries there.

## 10. Rules and integrity

- **No pretrained model.** Article 7 of the rules forbids them. Every model here is trained from
  scratch with scikit-learn on public human ratings (EmoBank) or on our own pseudo-labels. An early
  plan to use a pretrained multilingual encoder was dropped before it ran, and its code was removed.
- **Lexicons are lookup tables**, not models: NRC VAD, VADER, Hu-Liu, FAN (used for research, as
  their licences require). The organisers confirmed on the event channel that the original NRC VAD
  lexicon may be downloaded and used, and that auxiliary models may be trained on the available
  features as long as no target label is used and no target leakage is introduced.
- **External resources, and their licences.** EmoBank (Buechel & Hahn, 2017; CC BY-SA 4.0), NRC VAD
  (Mohammad, 2018; free for research), FAN (Monnier & Syssau, 2014; open Concepticon copy), VADER
  (Hutto & Gilbert, 2014; MIT), Hu-Liu opinion lexicon (Hu & Liu, 2004). None contains personal data,
  so nothing is crossed with the competition data in the sense of article 7 bis (iii).
- **No label reconstruction.** Every probe isolates one low-dimensional direction (a blend weight, a
  length slope, a language level, the target's spread, a curvature term). We never used the leaderboard to infer individual test scores
  (Whitehill, 2018), and the few parameters we fitted describe how the target is built rather than
  the public rows (section 8, T6).
- **No AutoML, no paid API, no personal GPU, no scraping.** Public datasets were downloaded by hand.
- **Data are not redistributed.** `data/` and `outputs/` are git-ignored; the web page embeds
  aggregates only, never speech text.

## 11. Limitations and future work

- **French speeches had no native signal.** EmoBank helped English speeches only. FAN covers 58% of
  French speeches but with a median of one word, and its effect is unmeasured. A larger French norm
  set, or a French model trained from scratch on French human ratings, is the most promising lever
  for valence.
- **Unsubmitted probes**, built and documented for whoever continues: valence curvature
  (`probe_curvature_valence.csv`), French-vs-English spread for arousal beyond what the curvature
  already captures, repeated procedural formulas, stage directions (applause and laughter inside the
  transcript measure the room, not the speaker), and the time drift of tone.
- **Valence is limited by meaning, not structure** (lesson 9). A from-scratch sequence model trained on
  public human ratings in both languages is the natural next step within the rules.
- **The leaderboard rounds to two decimals.** Contributions below about ±0.03 cannot be separated
  from rounding, so small effects stay unknown.
- **The final ranking uses a different subset.** Our estimate is ±0.01 (section 8), not a guarantee.

## 12. Reproducing the work

```bash
conda activate hi                         # Python 3.11, see requirements.txt
export HI_DATA_DIR="$HOME/Desktop/Hi!"    # competition files; in zsh run `setopt NO_BANG_HIST` first

# signals
python -m experiments.lexicon_student.eda
python -m experiments.lexicon_student.student --train-frac 0.2
python -m experiments.arousal_signals.signals
python -m experiments.valence_views.valence
python -m experiments.emobank_scratch.run --emobank "$HI_DATA_DIR/emobank.csv"

# structural corrections and probes (each step is logged with its arguments in docs/MODEL_LOG.md)
python -m experiments.blend.length_probes --best-arousal outputs/blend/arousal_blend_w025.csv
python -m experiments.blend.feature_projection --help
python -m experiments.blend.orthoprobe combine --help

# predict a file's score before submitting
python -m experiments.blend.evaluate --target valence --candidate outputs/blend/valence_final.csv

# label-free validity checks
python -m experiments.validity.leaderboard --folder outputs/blend --out docs/validity
python -m experiments.validity.run --x "$HI_DATA_DIR/x_test_final.csv" \
    --fan "$HI_DATA_DIR/FAN.tsv" --emobank "$HI_DATA_DIR/emobank.csv" \
    --pred-valence outputs/blend/valence_final2.csv --pred-arousal outputs/blend/arousal_final2.csv

# web page (see "The web page" at the top)
python -m experiments.observatory.build_data --x "$HI_DATA_DIR/x_test_final.csv" \
    --pred-valence outputs/blend/valence_final2.csv --pred-arousal outputs/blend/arousal_final2.csv

# live prediction on new rows (fit once, then predict)
python -m experiments.live.train --x "$HI_DATA_DIR/x_test_final.csv" \
    --valence outputs/blend/valence_final.csv --arousal outputs/blend/arousal_lang_final.csv \
    --emobank "$HI_DATA_DIR/emobank.csv" --out models/live_predictor.joblib
python predict.py --x path/to/x_live.csv --out-dir submissions
```

FAN can be downloaded from the open Concepticon copy:
`concepticon-data/concepticondata/conceptlists/Monnier-2014-1031.tsv`.

## 13. Repository map

```
docs/
  STATE_OF_THE_ART.md     literature review, 37 references
  MODEL_LOG.md            every submission: what, why, expected, obtained, lesson
  RESULTS.md              earlier summary and probe queue
  VALIDATION.md           train/test structure, duplicates, grouped folds
  validity/               label-free checks: reports and figures
experiments/
  lexicon_student/        EDA of the lexicon signal, denoising student
  arousal_signals/        literature-grounded arousal markers
  arousal_student/        negative result: student of our own composite
  valence_views/          multi-view valence (lexicon, student, corpus axis)
  emobank_scratch/        EmoBank human ratings, model trained from scratch
  french_lexicon/         FAN on the original French text
  blend/                  orthogonal probes, calibration, length, projection, offline evaluator
  validity/               reliability, MTMM, U-shape, identical texts, calibration, ablation
  observatory/            "Ça chauffe" web page builder
  live/                   live predictor: distilled final model (train.py, predict.py)
src/                      shared team code: data preparation, folds, metric, scale probing
site/index.html           the web page (one self-contained file)
predict.py                live assessment entry point
models/                   fitted live predictor
```

## 14. References

- Bates, J. M., & Granger, C. W. J. (1969). The combination of forecasts. *Operational Research Quarterly, 20*(4).
- Blum, A., & Hardt, M. (2015). The Ladder: a reliable leaderboard for machine learning competitions. *ICML*.
- Buechel, S., & Hahn, U. (2017). EmoBank: Studying the impact of annotation perspective and representation format on dimensional emotion analysis. *EACL*.
- Campbell, D. T., & Fiske, D. W. (1959). Convergent and discriminant validation by the multitrait-multimethod matrix. *Psychological Bulletin, 56*(2).
- Cochrane, C., Rheault, L., Godbout, J.-F., et al. (2022). The automatic analysis of emotion in political speech based on transcripts. *Political Communication, 39*(1).
- Efron, B., & Morris, C. (1975). Data analysis using Stein's estimator and its generalizations. *JASA, 70*.
- Gennaro, G., & Ash, E. (2022). Emotion and reason in political language. *The Economic Journal, 132*.
- Hamilton, W. L., Clark, K., Leskovec, J., & Jurafsky, D. (2016). Inducing domain-specific sentiment lexicons from unlabeled corpora. *EMNLP*.
- Hu, M., & Liu, B. (2004). Mining and summarizing customer reviews. *KDD*.
- Hutto, C. J., & Gilbert, E. (2014). VADER: A parsimonious rule-based model for sentiment analysis of social media text. *ICWSM*.
- Kuppens, P., Tuerlinckx, F., Russell, J. A., & Barrett, L. F. (2013). The relation between valence and arousal in subjective experience. *Psychological Bulletin, 139*(4).
- Lin, L. I. (1989). A concordance correlation coefficient to evaluate reproducibility. *Biometrics, 45*(1).
- Mohammad, S. M. (2018). Obtaining reliable human ratings of valence, arousal, and dominance for 20,000 English words. *ACL*. (v2: arXiv:2503.23547, 2025.)
- Monnier, C., & Syssau, A. (2014). Affective norms for French words (FAN). *Behavior Research Methods, 46*(4).
- Osnabrügge, M., Hobolt, S. B., & Rodon, T. (2021). Playing to the gallery: Emotive rhetoric in parliaments. *American Political Science Review, 115*(3).
- Ratner, A., et al. (2017). Snorkel: Rapid training data creation with weak supervision. *PVLDB, 11*(3).
- Rheault, L., Beelen, K., Cochrane, C., & Hirst, G. (2016). Measuring emotion in parliamentary debates with automated textual analysis. *PLOS ONE, 11*(12).
- Russell, J. A. (1980). A circumplex model of affect. *Journal of Personality and Social Psychology, 39*(6).
- Smith, J., & Wallis, K. F. (2009). A simple explanation of the forecast combination puzzle. *Oxford Bulletin of Economics and Statistics, 71*(3).
- Warriner, A. B., Kuperman, V., & Brysbaert, M. (2013). Norms of valence, arousal, and dominance for 13,915 English lemmas. *Behavior Research Methods, 45*(4).
- Whitehill, J. (2018). Climbing the Kaggle leaderboard by exploiting the log-loss oracle. *AAAI Workshops*.
- Xie, Q., Luong, M.-T., Hovy, E., & Le, Q. V. (2020). Self-training with noisy student improves ImageNet classification. *CVPR*.
- Yik, M., et al. (2023). On the relationship between valence and arousal in samples across the globe. *Emotion, 23*(2).
- Zadrozny, B., & Elkan, C. (2002). Transforming classifier scores into accurate multiclass probability estimates. *KDD*.

The complete list, with links and the reading level of each source, is in
[`docs/STATE_OF_THE_ART.md`](docs/STATE_OF_THE_ART.md).
