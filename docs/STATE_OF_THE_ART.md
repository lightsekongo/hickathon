# State of the art and scientific approach — Hi!ckathon 2026

Emotional tone (valence, arousal) of parliamentary speeches, without labels. Written on 28 November 2026. The searches are not systematic. The reading level of each source is given in the references: "abstract" (abstract or record read), "snippet" (passage returned by the search engine), "preprint" (not peer reviewed), "memory" (not re-read for this document, cited from memory: to check before the report).

## Summary

**Thesis: without labels and under the CCC, winning means solving two separate problems — the scale (already solved by probing) and the signal — and the signal is won mostly on arousal, with a hypothesis from the psychology of emotion rather than with one more lexicon.**

- **What we know**: valence plateaus at ρ ≈ 0.47 with every lexicon tried (NRC, VADER, Hu-Liu); the lexical arousal correlates at ≈ 0.1 only. The literature explains it: in transcripts of debates, text carries sentiment but not arousal ([Cochrane et al., 2022](https://lrheault.github.io/downloads/Political_Communication_AAV.pdf)).
- **The original idea**: in psychology, arousal grows with the distance of valence from neutral (V-shaped relation, [Kuppens et al., 2013](https://fac.ppw.kuleuven.be/okp/_pdf/Kuppens2013TRBVA.pdf)). We therefore predict arousal from the **intensity** of a denoised valence, with a negativity bias, rather than from the words' "arousal" scores.
- **The method**: a multi-view latent-factor model, without labels, that denoises the lexicon with a "student" trained on the text (weak supervision), then a combination of signals weighted by the leaderboard itself, one submission per signal.
- **The rigour**: folds grouped by text, a scale measured rather than assumed, a planned submission budget, hypotheses written before each submission.

## 1. The problem

Predict, for 372,812 test speeches, two scores in [0, 1] — `valence_chunks_weighted_mean` and `arousal_chunks_weighted_mean` — **with no training label**, scored with Lin's CCC, one leaderboard per target, 10 submissions per group.

| Item | Value | Consequence |
|---|---|---|
| Corpus | 869,896 train + 372,812 test speeches; Assemblée nationale, Sénat, House of Commons, US Congress; 1988–2026 | the test set is a draw from the same pool, except exact duplicates |
| Features | 214 provided (style, NRC lexicon, GloVe, pronouns, context), original text | the lexicon was computed on an English translation that is not provided |
| Valence target | μ = 0.485; σ = 0.082 (probing, reliable) | lexicon: ρ = 0.47 |
| Arousal target | μ ≈ 0.52; σ ≈ 0.07 (imprecise) | lexicon: ρ ≈ 0.1 |
| Budget | 10 submissions; about 8 already used | each submission must test a hypothesis |

The targets' names point to a score computed per chunk of text and then averaged with weights. Their means (0.485 and ≈ 0.52) differ from the NRC lexicon's (0.56 and 0.46): the target is not the lexicon on another scale but another measure, probably a model applied to the text.

Open question: does the limit of 10 apply per group or per target?

## 2. Dimensional models of emotion

**Valence and arousal are not independent in lived experience: arousal rises when valence moves away from neutral, in both directions.** This is the theoretical basis of our arousal signal.

- **The circumplex model** (Russell, 1980) places each affective state in a valence × arousal plane; the VAD model adds dominance. Factor analysis of word meaning finds these three dimensions as the most important ([Mohammad, 2025](https://ar5iv.labs.arxiv.org/html/2503.23547)).
- **The V-shaped relation**: a synthesis of many studies concludes to a weak but consistent V-shaped relation between arousal and valence ([Kuppens et al., 2013](https://fac.ppw.kuleuven.be/okp/_pdf/Kuppens2013TRBVA.pdf)). Arousal is lowest at neutral valence and rises toward both positive and negative; depending on the country, valence explains 5% to 43% of the variance of arousal ([Yik et al., 2023](https://research.tilburguniversity.edu/en/publications/on-the-relationship-between-valence-and-arousal-in-samples-across/)).
- **In French too**: the FAN norms (1,031 words) find a strong quadratic relation between valence and arousal ([Monnier & Syssau, 2014](https://hal.archives-ouvertes.fr/hal-03063283)).
- **Asymmetry**: the V can be asymmetric (negativity or positivity bias), and the relation varies across people and cultures (Kuppens et al., 2013).

**Implication for us**: an intensity score |valence − neutral|, weighted differently on the negative and positive sides, is a theoretically grounded candidate for arousal, and it inherits the quality of our best valence signal.

## 3. Affective lexicons and their limits

**Lexicons are reliable word by word, but a speech score derived from them is noisy, blind to context and, here, computed on a translation: this is why they plateau at 0.47.**

| Lexicon | Language | Size | Dimensions | Note |
|---|---|---|---|---|
| [NRC VAD v2](https://ar5iv.labs.arxiv.org/html/2503.23547) (2025) | English | > 55,000 terms, ~10,000 of them multi-word expressions | V, A, D | split-half reliability 0.99 / 0.98 / 0.96; v1 (2018, ~20,000 words, 0–1 scale) is the one behind the provided features |
| [Warriner et al.](https://macsphere.mcmaster.ca/items/4b4f2911-440c-4c4e-b3af-ed7235b3175d/full) (2013) | English | 13,915 lemmas | V, A, D | extension of ANEW (1,034 words, Bradley & Lang, 1999) |
| [FAN](https://hal.archives-ouvertes.fr/hal-03063283) (2014) | French | 1,031 words | V, A | quadratic V–A relation |
| FEEL (Gilet et al., 2012) | French | 835 adjectives | V, A | |
| VADER (Hutto & Gilbert, 2014), Hu-Liu (2004) | English | ~7,500 / ~6,800 entries (approximate) | polarity | tested by the team: 0.47 too |
| [Lexicoder Sentiment Dictionary](https://search.r-project.org/CRAN/refmans/quanteda/html/data_dictionary_LSD2015.html) (Young & Soroka, 2012) | English | 2,858 negative + 1,709 positive patterns, plus their negated forms | polarity | built for political communication; accounting for negations gives a small but real gain |
| [LSDFr](https://www.cambridge.org/core/journals/canadian-journal-of-political-science-revue-canadienne-de-science-politique/article/abs/lanalyse-automatisee-du-ton-mediatique-construction-et-utilisation-de-la-version-francaise-du-lexicoder-sentiment-dictionary/7D61B73C4BA44EC0ECB654461F2D4B3C) (Duval & Pétry, 2016) | French | built from the LSD | polarity | French political-tone dictionary, validated on Quebec media and voting intentions: a native French view for the Assemblée and Sénat, if external lexicons are allowed |

Three limits measured on our data (EDA on 1.24 million speeches):

1. **Word-sampling noise**: within a speech, word valence scores vary with a standard deviation of 0.153, while the true lexical mean varies by only 0.022 between speeches. At 20 words, the noise of a mean (≈ 0.034) still exceeds the signal.
2. **Coverage**: 12.9% of speeches have 1 to 3 recognised words, and a quarter of the Assemblée and Sénat speeches.
3. **The domain**: general words take a meaning specific to debate ("défavorable", "opposition"). Domain lexicons induced from the corpus do better than general ones ([Hamilton et al., 2016](https://arxiv.org/html/1606.02820)).

## 4. Predicting valence and arousal from text

**In the work consulted, arousal is harder to read from text than valence; our ρ ≈ 0.1 on arousal is therefore expected, and going beyond it will be our contribution.**

- **Reference corpus**: EmoBank, 10,000 English sentences of varied genres annotated in VAD, from the reader's and the writer's perspective; the reader's perspective gives better inter-annotator agreement ([Buechel & Hahn, 2017](https://aclanthology.org/E17-2092/)).
- **Text and arousal in politics**: on debates of the Canadian House of Commons annotated from transcripts and from videos, transcripts capture sentiment but not arousal ([Cochrane et al., 2022](https://lrheault.github.io/downloads/Political_Communication_AAV.pdf)). Arousal goes through voice, face and gesture, which pushes toward multimodal approaches ([Licht, 2025](https://arxiv.org/pdf/2512.10882)).
- **Methods on political text**: compared with dictionaries, embeddings trained locally on the corpus, and then transformers, measure emotions better in German political texts ([Widmann & Wich, 2023](https://www.cambridge.org/core/journals/political-analysis/article/creating-and-comparing-dictionary-word-embedding-and-transformerbased-models-to-measure-discrete-emotions-in-german-political-text/2DA41C0F09DE1CA600B3DCC647302637)).
- **Orders of magnitude, with the same metric**: in the AVEC 2017 challenge (audio and video), the baseline reaches a CCC of 0.34 to 0.47 on arousal and 0.35 to 0.40 on valence on the development set ([AVEC 2017](https://arxiv.org/pdf/1709.05861)). A CCC around 0.5 is already a respectable result.

Consequence: since text carries little "vocal" arousal, the organisers' arousal target, computed on text, must rest on what text really carries — evaluative intensity, punctuation, interpellations. This is what our V-shape hypothesis targets.

### Composition: negation and intensifiers

**Word averages ignore how words modify each other; learned models handle it better than fixed rules.** Negators, modals and degree adverbs can strongly change the sentiment of the words they modify; their effect varies a lot within each group, and the same modifier acts differently on different words, so statistical learning looks more promising than hand-crafted rules ([Kiritchenko & Mohammad, 2016](https://cs.paperswithcode.com/paper/the-effect-of-negators-modals-and-degree)). Negators and modals affect positive words more strongly than negative ones ([Kiritchenko & Mohammad, 2016](https://arxiv.org/pdf/1712.01794)). For us: word bigrams in the student's TF-IDF ("pas favorable", "not acceptable") learn these effects from the data, where the provided `ctx_negation_*` features only flag a 4-word window.

### Aggregating over chunks: the peak–end rule

**The targets are a weighted mean over chunks; how people summarise an emotional episode suggests that the most intense and the final moments weigh most.** In the founding experiment, viewers rated aversive and pleasant film clips; their retrospective evaluations behaved like a weighted average of "snapshots" of the experience, as if duration did not matter ([Fredrickson & Kahneman, 1993](https://bear.warrington.ufl.edu/brenner/mar7588/Papers/fredr-kahneman-jpsp1993.pdf)). In a related study, an unweighted combination of peak discomfort and discomfort at the end accounted for 94% of the variance of global evaluations ([Kahneman et al., 1993](https://ius.uzh.ch/dam/jcr:5ae9adc9-61ec-4174-b37c-4b752f36c23b/Kahnemann%20et%20al.%20-%20When%20More%20Pain%20is%20Preferred%20to%20Less%20(1993).pdf)). We do not know how the organisers weighted their chunks; the hypothesis to test is that peak and end signals add information beyond the speech mean. The provided features already hold candidates (`nrc_V_q10`, `nrc_V_q90`, `nrc_A_max`, `ctx_emotional_word_density_last_third`, `ctx_emotional_first_last_gap`).

## 5. Emotion in parliamentary debates

**The reference works measure parliamentary tone with lexicons adapted to the domain through embeddings trained on the corpus itself, and show that it varies with context: audience, role, topic, period.**

| Study | Corpus | Method | Finding useful to us |
|---|---|---|---|
| [Rheault et al., 2016](https://ccochrane.github.io/assets/Rheault_2016_PLOS.pdf) | UK House of Commons, one century | domain-specific polarity lexicon, via embeddings | the government speaks more positively than the opposition; mood reacts to recessions |
| [Osnabrügge et al., 2021](https://durham-repository.worktribe.com/OutputFile/1239376) | 2 million speeches, House of Commons and Irish Parliament | ANEW extended via embeddings | emotive rhetoric rises in high-profile debates (Prime Minister's Questions) |
| [Gennaro & Ash, 2022](https://academic.oup.com/ej/article/132/643/1037/6490125) | 6 million Congress speeches, 1858–2014 | emotion–reason axis in an embedding space trained on the corpus | emotionality peaks in wartime and on patriotism; reason dominates procedure and taxation |
| [Cochrane et al., 2022](https://lrheault.github.io/downloads/Political_Communication_AAV.pdf) | Canadian House of Commons, transcripts and videos | human annotation + comparison of tools | text captures sentiment, not arousal |

What applies to our data:

- **The procedural register** ("Quel est l'avis du Gouvernement ?", "Favorable.") is massive and nearly neutral; it should be recognised rather than scored word by word.
- **Context matters**: source, period and topic shift the mean level. The provided theme dictionary turns this into features.
- **Building an axis in an embedding space trained on our 1.2 million speeches**, from seed words, is the established method of the field; it respects the ban on pretrained models.

## 6. Learning without labels

**Three established families of methods turn noisy signals into a predictor better than each of them: combining weak sources, distilling a student, and estimating a common latent factor.**

| Family | Reference | Principle | Our use |
|---|---|---|---|
| Weak supervision | [Snorkel, Ratner et al., 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5951191) | heuristic "labelling functions" of unknown accuracy are combined by a generative model that estimates their quality from their agreements and disagreements; a discriminative model trained on these labels generalises beyond them | lexicons, punctuation, interpellations as weak sources |
| Self-training, noisy student | [Xie et al., 2020](https://arxiv.org/abs/1911.04252v4) | a teacher labels unlabelled data; a student as large or larger, trained with noise, outperforms the teacher; iterate | the lexicon student: Ridge on TF-IDF + boosting, trained on the lexicon |
| Latent-factor model | Dawid & Skene, 1979; factor analysis | several noisy measures of one hidden quantity: their covariances reveal each one's reliability and give the best combination | consensus of signals, already tried by the team on lexicons |
| Empirical Bayes | Efron & Morris, 1975 | shrink a noisy mean toward a prior, the more so as the sample is small | combine student and lexicon by the number of recognised words |

### Estimating quality without labels

**The accuracy of several predictors can be estimated from their agreements alone, provided their errors are independent.** Platanios, Blum and Mitchell show that error rates can be estimated exactly from unlabelled data, from the agreement rates of competing classifiers that make independent errors; when errors are dependent, accuracies and dependencies can still be estimated under relaxed assumptions, within a few percent of the truth ([Platanios et al., 2014](https://mlanthology.org/uai/2014/platanios2014uai-estimating)). The continuous analogue is the triad rule corr(S, L) = ρ_S · ρ_L used by Isac to rank signals. Our own failed estimator (section 9) is a textbook violation of the independence condition: the lexicon's "noise" is a function of the text, which a text model can learn.

### Combining weak, correlated predictors

**Optimal weights estimated from few, noisy measures often lose to a simple average: the "forecast combination puzzle".** Simple combinations of point forecasts are repeatedly found to beat sophisticated weighted ones; the explanation lies in the finite-sample error in estimating the weights, and the evidence supports ignoring error covariances when estimating them ([Smith & Wallis, 2009](https://econpapers.repec.org/RePEc:bla:obuest:v:71:y:2009:i:3:p:331-355)). For us, each c comes from one leaderboard score rounded to two decimals: the weights w ∝ Σ⁻¹c must be shrunk toward equal weights (section 10), and a signal that adds little should be dropped rather than weighted.

The common limit, to write in the report: all these methods estimate the **factor common to the sources**. If every source is a lexicon, that factor is "lexical valence", and the observed 0.47 plateau follows directly. To go beyond it, sources of a different nature must be added, and for arousal a theoretical link (section 2) rather than one more lexicon.

## 7. Domain lexicons and cross-language transfer

**The valence and arousal of French political words can be learnt directly from our data, without translation or pretrained model.**

- **Propagation from seeds**: SentProp combines embeddings trained on the domain corpus with label propagation from a few seed words. It does better than hand-built resources such as WordNet ([Hamilton et al., 2016](https://arxiv.org/html/1606.02820)); it also shows that more than 5% of sentiment-bearing words switched polarity over 150 years.
- **Multilingual word emotion induction**: predicting V, A and D as related tasks (multi-task) beats separate approaches across 9 languages, with the largest gain on the smallest data sets ([Buechel & Hahn, 2018](https://preview.aclanthology.org/menus/N18-1173/)).
- **Parallel distillation, specific to our data**: each French speech has a lexical score computed on its English translation. A Ridge on French words that predicts this score therefore learns a **French lexicon aligned with NRC**, word by word, without ever seeing the translation. The sample confirms it: "défavorable" and "opposition" lower valence, "merci" and "bonne" raise it.
- **Speech vectors from word vectors**: a weighted average of word vectors, with weight a / (a + p(w)) for a word of frequency p(w), then the removal of a common component, is a "simple but tough-to-beat" unsupervised baseline, which improves textual similarity by about 10% to 30% ([Arora, Liang & Ma, 2017](https://mlanthology.org/iclr/2017/arora2017iclr-simple)). It is the natural way to turn our corpus-trained word2vec into speech vectors for V4.
- **English → French transfer**: Isac trained on one English source a model that reproduces a "teacher" (NRC + VADER + Hu-Liu), tested on the other English source before applying it to French; the result stays at 0.47.

What transfer does not solve: it carries the lexicon from one language to another, but keeps its biases. It reduces noise and extends coverage; it does not bring the signal closer to the target.

## 8. The CCC, calibration and leaderboard probing

**The CCC separates signal and scale exactly: at the right mean and standard deviation it equals the correlation, so each well-calibrated submission directly measures the quality of a signal.**

```
CCC(p, y) = 2 cov(p, y) / (σ_p² + σ_y² + (μ_p − μ_y)²)
```

- **Origin and use**: proposed by Lin (1989) to measure agreement between two measurements, the CCC is the official metric of continuous emotion recognition challenges (AVEC, ABAW); in supervised learning, training directly on 1 − CCC does better than squared error ([Atmaja & Akagi, 2020](https://arxiv.org/pdf/2003.10724v1.pdf)).
- **Optimal calibration**: for a score z, the best prediction is μ + σ · standardised z. Shrinking the standard deviation, as any regression toward the mean does, loses points even with a perfect ranking.
- **Probing**: for p = a + b · z, the CCC is linear in (ρσ, μ, σ² + μ²); three submissions give μ, σ and ρ. A constant has a CCC of zero, which isolates one target on a leaderboard that would average both.
- **Precedents**: reading the leaderboard as an oracle is documented — Kaggle's log-loss even allows recovering the test labels ([Whitehill, 2018](https://arxiv.org/pdf/1707.01825)), as does RMSE ([Attack RMSE Leaderboard](https://arxiv.org/pdf/1802.04947)). The opposite risk is adaptive overfitting of the leaderboard, studied by [Blum & Hardt, 2015](https://proceedings.mlr.press/v37/blum15.html).

**Our position, to defend before the jury**: we use the leaderboard only to measure **two scale parameters and one correlation per signal**, not to reconstruct labels; with 10 submissions on 372,812 speeches, overfitting is negligible. We declare it in the report rather than hide it.

## 9. Pitfalls, and what we do

**Without labels, the two errors to avoid are believing we are better offline than we are (leakage) and reading an indirect indicator as a measure of the target.**

| Pitfall | What the literature or our data say | What we do |
|---|---|---|
| Duplicates across folds | 21.8% of train rows have a repeated text; no exact text is in both train and test; a train/test classifier drops from 0.64 to 0.50 AUC without repetitions (Person 5's study) | 5 folds grouped by normalised text, stratified by source, shared by the whole team |
| Preprocessing leakage | Kaufman et al. (2012) rank leakage among the main causes of overestimated results | everything that learns from a target (pseudo-label) is fitted inside the fold; TF-IDF, with no target, is fitted on all texts and declared transductive |
| Very frequent stock phrases | "Très bien.": 8,187 test rows; the 10 most frequent texts make 4.9% of the test set | weight 1 / number of copies; manual check of their predictions |
| Indirect indicator read as truth | reproducing the lexicon is not predicting the target; our "noise-corrected" estimator exceeded 1, because lexical noise depends on the text | offline metrics rank, the leaderboard concludes; the invalid estimator is removed and its failure reported |
| Leaderboard overfitting | [Blum & Hardt, 2015](https://proceedings.mlr.press/v37/blum15.html) | one hypothesis written before each submission; no blind search |
| Shrunk predictions | a regression predicts toward the mean, which the CCC penalises | systematic rescaling to the probed scale |
| Overfitted combination weights | estimated optimal weights often lose to a simple average ([Smith & Wallis, 2009](https://econpapers.repec.org/RePEc:bla:obuest:v:71:y:2009:i:3:p:331-355)) | weights shrunk toward equal; signals that add little are dropped |
| Offline quality estimate with dependent errors | agreement-based estimates need independent errors ([Platanios et al., 2014](https://mlanthology.org/uai/2014/platanios2014uai-estimating)) | independent views only (V3 excludes all lexicon features); dependent pairs reported as such |
| Generalisation | the test set has the same sources and dates as train | the Italian Parliament serves as an out-of-domain test for the report |

## 10. Our method: V-shaped intensity on a multi-view valence

**A valence denoised by several independent views of the text, then an arousal derived from its intensity following the V-shaped relation of psychology, all calibrated and weighted by the leaderboard.** Each building block comes from the literature; assembling them for a label-free task scored with the CCC is our contribution.

```mermaid
flowchart LR
    V1["V1 NRC lexicon<br/>English translation"] --> F
    V2["V2 Text student<br/>Ridge on TF-IDF"] --> F
    V3["V3 Style student<br/>trees, no lexicon"] --> F
    V4["V4 word2vec axis<br/>trained on the corpus"] --> F
    F["Latent factor<br/>+ empirical Bayes<br/>by words read"] --> V["Valence V̂<br/>denoised score"]
    V --> SV["Submitted valence<br/>μ 0.485 · σ 0.082"]
    V --> A1["Arousal A1<br/>V-shaped intensity (λ)"]
    A1 --> SA["Submitted arousal<br/>weights w ∝ Σ⁻¹c<br/>then probed scale"]
    A23["A2, A3, A4<br/>lexical magnitude<br/>exclamations, peak–end"] --> SA
```

The four views feed a single latent factor; the denoised valence is submitted as is and also serves to build arousal through its intensity. Each c is measured with one calibrated submission per signal.

1. **Views of valence**, each as independent of the others as possible:
    - V1: the provided NRC lexicon (on the English translation);
    - V2: the text student, a Ridge on TF-IDF of the original text, trained on V1 in grouped folds (section 7);
    - V3: the style student, boosting on the lexicon-free features (punctuation, pronouns, length, context);
    - V4: a positive–negative axis in a word2vec space trained on our 1.2 million speeches, from seed words, in the manner of Gennaro & Ash (2022) and Rheault et al. (2016).
2. **Label-free combination**: a one-factor latent model on V1–V4, with empirical-Bayes weighting by the number of recognised words (section 6). Result: a valence score V̂.
3. **Arousal by intensity**: A1 = (μ − V̂)⁺ · (1 + λ) + (V̂ − μ)⁺, an asymmetric V where λ > 0 expresses a negativity bias (section 2). Complementary signals: A2, the lexical emotional magnitude (`ctx_lexical_emotional_magnitude_mean`); A3, exclamations and interpellations; A4, peak and end intensity (section 4, peak–end rule).
4. **Calibration**: each signal is rescaled to the probed scale (μ, σ) and bounded to [0, 1] (section 8).
5. **Leaderboard weighting**: one calibrated submission per signal gives its correlation c with the target; the correlations between signals Σ are computed for free on the test set. The optimal weights are w ∝ Σ⁻¹c, and the expected score is √(cᵀΣ⁻¹c), before any final submission. Because each c is a single rounded score, the weights are shrunk toward equal weights (forecast combination puzzle, section 6).

**Falsifiable hypotheses, written before submitting:**

- **H1**: the intensity signal A1 correlates more with the arousal target than the NRC arousal lexicon (ρ > 0.1).
- **H2**: the multi-view valence V̂ beats the lexicon alone (ρ > 0.47), mainly thanks to poorly covered French speeches.
- **H3**: if H1 holds, asymmetry λ > 0 does better than λ = 0 (negativity bias).

## 11. Experimental plan and submission budget

**Each remaining submission tests a single hypothesis written in advance; everything that can be done offline is done offline.**

Offline, without submission:

1. Run the student (V2, V3) on 20% of train + all of test; record agreement with the lexicon on held-out folds.
2. Train word2vec on the 1.2 million speeches, build the V4 axis from seed words, and check its extreme words by hand.
3. Fit the latent factor on V1–V4; compute V̂, then A1 for λ ∈ {0; 0.5; 1}.
4. Compute on the test set the correlations Σ between all candidate signals: two signals correlated above 0.95 are worth only one.

Submissions, if 2 remain for the group:

| # | File | Hypothesis tested | If yes | If no |
|---|---|---|---|---|
| 9 | arousal = A1 (λ = 0.5), at the probed scale | H1: ρ > 0.1 | keep A1 for the final arousal submission | keep NRC arousal; the failure of H1 is a result to report |
| 10 | valence = multi-view V̂; arousal = best known signal | H2: ρ > 0.47 | final submission | fall back to the calibrated lexicon (0.47) as the retained submission |

If the limit is 10 per target, add before the final one submission per arousal signal (A1, A2, A3) to measure c, then the combination w ∝ Σ⁻¹c.

**For the jury**, each submission feeds one line of the report: the hypothesis, the score, the decision. A well-posed failure counts as much as a gain.

## 12. What remains open

- Does the limit of 10 submissions apply per group or per target?
- Are external lexicons (VADER, Hu-Liu) and a word2vec trained on the corpus allowed? Pretrained models would be banned, according to the team's notes.
- Which model produced the targets, and on which chunks of text? Knowing it would allow imitating the "chunks_weighted_mean" construction.
- The arousal scale remains imprecise (μ between 0.48 and 0.57); a better arousal signal would make it measurable.

## References

Search of 28 November 2026, not systematic.

| Reference | Reading | Section |
|---|---|---|
| [Atmaja & Akagi (2020)](https://arxiv.org/pdf/2003.10724v1.pdf). CCC loss vs MSE loss, dimensional speech emotion recognition. arXiv:2003.10724 | snippet | 8 |
| [Arora, Liang & Ma (2017)](https://mlanthology.org/iclr/2017/arora2017iclr-simple). A Simple but Tough-to-Beat Baseline for Sentence Embeddings. ICLR | abstract | 7 |
| [AVEC 2017, multimodal approach](https://arxiv.org/pdf/1709.05861). arXiv:1709.05861 (baseline table) | snippet | 4 |
| [Blum & Hardt (2015)](https://proceedings.mlr.press/v37/blum15.html). The Ladder. ICML, PMLR 37 | abstract | 8, 9 |
| Bradley & Lang (1999). ANEW. Technical report C-1, University of Florida | memory | 3 |
| [Buechel & Hahn (2017)](https://aclanthology.org/E17-2092/). EmoBank. EACL | abstract | 4 |
| [Buechel & Hahn (2018)](https://preview.aclanthology.org/menus/N18-1173/). Word Emotion Induction for Multiple Languages. NAACL | abstract | 7 |
| [Cochrane, Rheault, Godbout et al. (2022)](https://lrheault.github.io/downloads/Political_Communication_AAV.pdf). The Automatic Analysis of Emotion in Political Speech Based on Transcripts. Political Communication 39(1) | abstract | 4, 5 |
| Dawid & Skene (1979). Applied Statistics 28(1) | memory | 6 |
| [Duval & Pétry (2016)](https://www.cambridge.org/core/journals/canadian-journal-of-political-science-revue-canadienne-de-science-politique/article/abs/lanalyse-automatisee-du-ton-mediatique-construction-et-utilisation-de-la-version-francaise-du-lexicoder-sentiment-dictionary/7D61B73C4BA44EC0ECB654461F2D4B3C). French version of the Lexicoder Sentiment Dictionary. Canadian Journal of Political Science 49(2) | abstract | 3 |
| Efron & Morris (1975). JASA 70 | memory | 6 |
| [Fredrickson & Kahneman (1993)](https://bear.warrington.ufl.edu/brenner/mar7588/Papers/fredr-kahneman-jpsp1993.pdf). Duration Neglect in Retrospective Evaluations of Affective Episodes. JPSP 65(1) | abstract | 4 |
| [Gennaro & Ash (2022)](https://academic.oup.com/ej/article/132/643/1037/6490125). Emotion and Reason in Political Language. Economic Journal 132 | abstract | 5 |
| Gilet et al. (2012). FEEL. Canadian Journal of Experimental Psychology | memory | 3 |
| [Hamilton, Clark, Leskovec & Jurafsky (2016)](https://arxiv.org/html/1606.02820). Inducing Domain-Specific Sentiment Lexicons. EMNLP | abstract | 3, 7 |
| Hu & Liu (2004), KDD; Hutto & Gilbert (2014), VADER, ICWSM | memory | 3 |
| [Kahneman, Fredrickson, Schreiber & Redelmeier (1993)](https://ius.uzh.ch/dam/jcr:5ae9adc9-61ec-4174-b37c-4b752f36c23b/Kahnemann%20et%20al.%20-%20When%20More%20Pain%20is%20Preferred%20to%20Less%20(1993).pdf). When More Pain Is Preferred to Less. Psychological Science 4(6) | snippet | 4 |
| Kaufman, Rosset, Perlich & Stitelman (2012). Leakage in Data Mining. ACM TKDD | memory | 9 |
| [Kiritchenko & Mohammad (2016)](https://aclanthology.org/W16-0410.pdf). The Effect of Negators, Modals, and Degree Adverbs on Sentiment Composition. WASSA | abstract | 4 |
| [Kuppens, Tuerlinckx, Russell & Barrett (2013)](https://fac.ppw.kuleuven.be/okp/_pdf/Kuppens2013TRBVA.pdf). The Relation Between Valence and Arousal in Subjective Experience. Psychological Bulletin 139(4) | abstract | 2 |
| [Licht (2025)](https://arxiv.org/pdf/2512.10882). Computational emotion analysis with multimodal LLMs | preprint, snippet | 4 |
| Lin (1989). A concordance correlation coefficient. Biometrics 45(1) | memory | 8 |
| [Mohammad (2025)](https://ar5iv.labs.arxiv.org/html/2503.23547). NRC VAD Lexicon v2. arXiv:2503.23547 | abstract | 2, 3 |
| [Monnier & Syssau (2014)](https://hal.archives-ouvertes.fr/hal-03063283). Affective Norms for French Words (FAN). Behavior Research Methods 46(4) | abstract | 2, 3 |
| [Osnabrügge, Hobolt & Rodon (2021)](https://durham-repository.worktribe.com/OutputFile/1239376). Playing to the Gallery. APSR 115(3) | abstract | 5 |
| [Platanios, Blum & Mitchell (2014)](https://mlanthology.org/uai/2014/platanios2014uai-estimating). Estimating Accuracy from Unlabeled Data. UAI | abstract | 6, 9 |
| [Ratner et al. (2017)](https://pmc.ncbi.nlm.nih.gov/articles/PMC5951191). Snorkel. PVLDB 11(3) | abstract | 6 |
| [Rheault, Beelen, Cochrane & Hirst (2016)](https://ccochrane.github.io/assets/Rheault_2016_PLOS.pdf). Measuring Emotion in Parliamentary Debates. PLOS ONE 11(12) | abstract | 5 |
| Russell (1980). A circumplex model of affect. JPSP 39(6) | memory | 2 |
| [Smith & Wallis (2009)](https://econpapers.repec.org/RePEc:bla:obuest:v:71:y:2009:i:3:p:331-355). A Simple Explanation of the Forecast Combination Puzzle. Oxford Bulletin of Economics and Statistics 71(3) | abstract | 6, 9 |
| [Warriner, Kuperman & Brysbaert (2013)](https://macsphere.mcmaster.ca/items/4b4f2911-440c-4c4e-b3af-ed7235b3175d/full). Norms for 13,915 English lemmas. Behavior Research Methods 45(4) | abstract | 3 |
| [Whitehill (2018)](https://arxiv.org/pdf/1707.01825). Climbing the Kaggle Leaderboard by Exploiting the Log-Loss Oracle. AAAI Workshops | abstract | 8 |
| [Widmann & Wich (2023)](https://www.cambridge.org/core/journals/political-analysis/article/creating-and-comparing-dictionary-word-embedding-and-transformerbased-models-to-measure-discrete-emotions-in-german-political-text/2DA41C0F09DE1CA600B3DCC647302637). Discrete emotions in German political text. Political Analysis | snippet | 4 |
| [Xie, Luong, Hovy & Le (2020)](https://arxiv.org/abs/1911.04252v4). Self-training with Noisy Student. CVPR | abstract | 6 |
| [Young & Soroka (2012)](https://informahealthcare.com/doi/full/10.1080/10584609.2012.671234). Affective News: The Automated Coding of Sentiment in Political Texts (Lexicoder Sentiment Dictionary). Political Communication 29(2) | snippet | 3 |
| [Yik et al. (2023)](https://research.tilburguniversity.edu/en/publications/on-the-relationship-between-valence-and-arousal-in-samples-across/). On the relationship between valence and arousal in samples across the globe. Emotion 23(2) | abstract | 2 |
