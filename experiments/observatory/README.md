# Parliament Tone Observatory (web page)

A citizen-facing page built from our predictions: the 49.3 hook (Assemblée, 16 March 2023), tone by
topic and chamber, the latest sittings compared with the usual tone of their own topics, and the
reliability of every number (an empirical-Bayes evidence weight; speeches with too few emotion words
are flagged "too short to conclude").

Only aggregates and scores are embedded, never speech text (the corpus may not be redistributed).
Every value is relative to the chamber's own mean, in standard deviations: levels are not compared
across languages.

```bash
conda activate hi
export HI_DATA_DIR=~/Desktop/'Hi!'
# put dictionnaire_thematiques_parlement.xlsx in $HI_DATA_DIR (or pass --dictionary)
python -m experiments.observatory.build_data \
    --pred-valence outputs/blend/valence_combo1.csv --pred-arousal outputs/blend/arousal_ortho1.csv
open site/index.html
```

`site/index.html` is self-contained (no external library): publish it as is on GitHub Pages.
The text under the 49.3 chart is computed from the data, never written in advance: if the day does
not stand out within its uncertainty, the page says so.

| choice | why |
|---|---|
| reliability tiers on lexicon hits (10+, 3–9, 0–2) | the evidence behind a score; French speeches are much shorter |
| weight hits / (hits + 5) in every average | empirical-Bayes shrinkage factor |
| "unusual for these topics" | each speech minus the mean of its theme in its chamber, so a grave topic is not read as an aggressive debate |
| badge only if \|difference\| > 1.96 SE and ≥ 0.15 SD | no alarm inside the noise |
