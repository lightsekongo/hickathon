# Parliament Tone Observatory (web page)

A citizen-facing page built from our predictions. Its main tool, **Explore a sitting**, is a calendar of every sitting day per chamber and year (coloured by how agitated or how negative the day was, for all subjects or one, optionally relative to the usual tone of the day's subjects), a list of the year's stand-out days, and a day card: tone through the sitting in transcript order, subjects debated, a verdict shown only when it exceeds the uncertainty, and a link to the official record of that day (Hansard, Sénat compte rendu, Congressional Record; for the Assemblée, the legislature's record search). The page also shows the 49.3 hook (Assemblée, 16 March 2023), tone by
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
    --pred-valence outputs/blend/valence_final.csv --pred-arousal outputs/blend/arousal_lang_final.csv
open site/index.html
```

`site/index.html` is self-contained (no external library): publish it as is on GitHub Pages.
The text under the 49.3 chart is computed from the data, never written in advance: if the day does
not stand out within its uncertainty, the page says so.

Rules, article 7 bis: no speech text and no speaker is embedded or named; every number is an aggregate over a sitting, a month or a theme, and the page says it describes the register of words, never a person.

| choice | why |
|---|---|
| reliability tiers on lexicon hits (10+, 3–9, 0–2) | the evidence behind a score; French speeches are much shorter |
| weight hits / (hits + 5) in every average | empirical-Bayes shrinkage factor |
| "unusual for these topics" | each speech minus the mean of its theme in its chamber, so a grave topic is not read as an aggressive debate |
| badge only if \|difference\| > 1.96 SE and ≥ 0.15 SD | no alarm inside the noise |
| warming stripes drawn on a canvas, one per month, quarter (default) or year | contiguous colour fields without sub-pixel gaps; centred on the chamber's typical period |
| sitting curve: up to 10 equal-count bins of evidence-weighted means | shape of the day without exposing any single speech |
