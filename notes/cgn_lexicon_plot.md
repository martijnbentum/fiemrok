# CGN retrieval for word-aligned and across-word segments

Updated results for the 31-token, 2000 ms selection are in [the 17 November 2026 plot](cgn_lexicon_plot_2026-11-17.md).

![Word-aligned and across-word retrieval](assets/lexicon_cross_boundary_by_dataset.png)

Panels show the two datasets; colour identifies the model. Solid lines show
mean pooling and dashed lines show centre pooling. Error bars show 95%
type-level BCa bootstrap confidence intervals.

## Summary

**Approach.** We tested whether self-supervised speech representations group
tokens with the same word more consistently than tokens with the same
phoneme sequence spanning a word boundary. The word-aligned set has 2,466 CGN
word types and the across-word set has 2,200 phoneme-sequence types, each
with 100 tokens per type. Each token is represented by its mean-pooled or
centre-frame embedding from Wav2Vec 2.0 or HuBERT at layers 3, 6, 9 and 12.
Each token is used as a query against all tokens in its own set. It is scored
by the proportion of its ten nearest neighbours, excluding itself, that share
its label (P@10).

**Results.** Word-aligned segments are retrieved more accurately than
across-word segments. In the best condition, mean-pooled HuBERT layer 9, P@10
is 81.09% for word-aligned segments and 56.56% for across-word segments.
Wav2Vec 2.0 at its best layer (6) shows the same pattern, with 63.94% and
44.43%. Mean pooling outperforms centre pooling in almost all conditions.

**Conclusion.** Tokens of the same word are grouped together much more
consistently than tokens of a phoneme sequence that crosses a word boundary.
This suggests that the representations are partly organised around whole
words rather than around phoneme sequences alone. The cues that carry this
grouping may include word-internal phonetic detail, stress and timing. These
are treated as possible carriers of word identity, not as confounds to
remove. The comparison is descriptive: the inventories, label types and token
samples differ, so the gap does not yet isolate an effect of crossing a word
boundary.

**Alternative explanations.** The main nuisance variables are speaker and
recording. If word types draw their tokens from fewer speakers or recordings
than across-word types, same-speaker or same-recording neighbours could
inflate word-aligned retrieval without any word-level organisation. The
current confidence intervals resample only types, so they do not capture
this. The two sets may also differ in how many near-identical competitor
types they contain. Examples are nested sequences such as `t x r oː` and
`t x r oː t` in the across-word set, and inflection pairs such as *maakte*
and *maakten* in the word set. Segment duration and phone count may differ as
well, and longer segments give mean pooling more frames. Finally, across-word
segments cut into words, so alignment errors at their edges may matter more
than at word edges.

## Data and method

The **Word-aligned** condition uses the CGN lexicon: 2,466 word types
with 100 tokens per type, giving 246,600 queries per model and layer.
CGN components a, c, d, h, and m are excluded, as are tokens shorter than
0.1 seconds or longer than 1.5 seconds. See [CGN lexicon](cgn_lexicon.md)
for the lexicon selection.

The **Across-word** condition uses 2,200 phoneme-sequence types spanning
word boundaries, with 100 tokens per type and 220,000 queries per model
and layer. See the [cross-boundary evaluation procedure](../docs/cross_boundary_neighbours.md).

Each query is scored by the proportion of its ten nearest non-self
neighbours with the same label (precision at 10). Word-aligned labels are
words; across-word labels are phoneme sequences. Self-matches are excluded
by source key. Mean pooling averages each token's stored embedding frames;
centre pooling selects its centre frame. Both query and reference vectors
use the chosen pooling method. Vector pooling is implemented in
[validate_lexicon.py](../lexicon_validation/validate_lexicon.py), and scoring in
[retrieval_evaluation.py](../lexicon_validation/retrieval_evaluation.py).


## Best-layer results

For each dataset, model, and pooling method, the table selects the highest
mean P@10 among layers 3, 6, 9, and 12. Scores are percentages.

| Dataset | Model | Best layer | Centre pooling (%) | Mean pooling (%) |
|---|---|---:|---:|---:|
| Word-aligned | Wav2Vec 2.0 | 6 | 46.27 | 63.94 |
| Word-aligned | HuBERT | 9 | 61.76 | 81.09 |
| Across-word | Wav2Vec 2.0 | 6 | 30.55 | 44.43 |
| Across-word | HuBERT | 9 | 37.42 | 56.56 |

## Means and error bars

For each type, its 100 token scores are averaged. Each plotted point is the
mean of these type averages, giving each type equal weight. Because every
type has exactly 100 tokens, this also equals the mean over all token scores.

Error bars show 95% bias-corrected and accelerated (BCa) bootstrap confidence
intervals. Each of 10,000 resamples draws types with replacement: 2,466
word types for word-aligned segments, or 2,200 phoneme-sequence types for
across-word segments. Resampling whole type averages keeps each type's
tokens together. The calculation uses seed 20261029, sorted type identities,
and the same resampling indices across models, layers, and pooling methods
within each dataset. Interval endpoints can be asymmetric around the mean.

These intervals treat types as independent sampling units and describe
uncertainty across types, conditional on the sampled tokens and fixed
retrieval index. They do not measure variation from selecting different
speakers or recordings, rebuilding the index, or retraining models. They
are intervals for individual means. A comparison between conditions within
a dataset should use an interval on their paired per-type differences.

## Data and reproduction

All eight input files are in `archive/lexicon100_20261103/svs_data/` in the
workspace:

- `cgn_lexicon_{w2v,hubert1}_{centre,mean}_results.json`
- `cross_boundary_lexicon100_2200_{w2v,hubert1}_{center,mean}_results.json`

Braces indicate filename alternatives. Each file maps layer to type to
100 token scores. All files contain layers 3, 6, 9, and 12, with matching
type sets across conditions within each dataset. See the
[download and validation note](lexicon_cross_boundary_results.md).

From the repository root, run:

```bash
python scripts/plot_lexicon_cross_boundary.py
```

Use `--data-dir /path/to/svs_data` for another input directory. The script
requires NumPy, SciPy, and Matplotlib, validates score counts, ranges, and
type sets, and prints means and confidence interval endpoints. It generates
[PNG](assets/lexicon_cross_boundary_by_dataset.png),
[SVG](assets/lexicon_cross_boundary_by_dataset.svg), and
[PDF](assets/lexicon_cross_boundary_by_dataset.pdf) from saved scores
without rerunning retrieval.

## All layer results

Mean P@10 is expressed as a percentage for every dataset, model, pooling
method, and evaluated layer.

| Dataset | Model | Layer | Centre pooling (%) | Mean pooling (%) |
|---|---|---:|---:|---:|
| Word-aligned | Wav2Vec 2.0 | 3 | 11.89 | 19.40 |
| Word-aligned | Wav2Vec 2.0 | 6 | 46.27 | 63.94 |
| Word-aligned | Wav2Vec 2.0 | 9 | 21.18 | 27.21 |
| Word-aligned | Wav2Vec 2.0 | 12 | 5.31 | 4.57 |
| Word-aligned | HuBERT | 3 | 11.30 | 18.64 |
| Word-aligned | HuBERT | 6 | 25.49 | 54.27 |
| Word-aligned | HuBERT | 9 | 61.76 | 81.09 |
| Word-aligned | HuBERT | 12 | 29.92 | 62.23 |
| Across-word | Wav2Vec 2.0 | 3 | 14.06 | 21.86 |
| Across-word | Wav2Vec 2.0 | 6 | 30.55 | 44.43 |
| Across-word | Wav2Vec 2.0 | 9 | 20.46 | 27.89 |
| Across-word | Wav2Vec 2.0 | 12 | 6.28 | 5.51 |
| Across-word | HuBERT | 3 | 12.99 | 20.01 |
| Across-word | HuBERT | 6 | 25.47 | 47.00 |
| Across-word | HuBERT | 9 | 37.42 | 56.56 |
| Across-word | HuBERT | 12 | 22.81 | 46.56 |


See the [mean-pooling dataset comparison](mean_pooling_dataset_comparison.md)
for confidence intervals on dataset differences, failure distributions,
and the neighbour data needed to compare kinds of mistakes.
