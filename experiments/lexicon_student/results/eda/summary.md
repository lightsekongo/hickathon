# EDA of the lexicon signal

Rows: train 869,896, test 372,812. Run time 40s.

## Lexicon coverage

- Speeches with no NRC word: 0.7% (train 0.8%, test 0.5%); 100.0% of them carry the hard-coded nrc_V_mean = 0.5.
- Speeches with 1-3 NRC words: 12.9%; with 20+ words (reliable): 53.2%.
- Median number of NRC words per speech: 23.

## Noise of the lexicon means

- Within a speech, word valence scores spread with sd 0.153 (arousal 0.129); between reliable speeches, the true mean varies with sd 0.022 (arousal 0.016), after removing the noise sigma^2 / n.
- A mean over n words has noise sd about sigma / sqrt(n): with n = 3 it is 0.088 for valence, 4.1 times the true spread between speeches.
- Valence and arousal lexicon means correlate at r = 0.05 on reliable speeches.

## Duplicates

- Rows whose normalised text appears more than once (train + test): train 21.8%, test 19.9%.
- The 10 most frequent texts of the test file make 4.9% of its rows.

See the CSV files next to this summary for the tables.
