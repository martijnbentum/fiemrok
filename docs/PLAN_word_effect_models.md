# Word effect: main models

> **Status: implemented** (`lexicon_validation/main_models.py`,
> `lexicon_validation/r/fit_main_models.R`; pipeline step `main_models`).
> Definitions and datasets in [word_effect.md](word_effect.md); results in
> [word_effect_main_results.md](word_effect_main_results.md).
> Tags: *(checked)* = counted on the 2026-12-09 run (HuBERT layer 9, mean
> pooling); *(inferred)* = expected, not verified.

## Question

The word effect is the extra coherence of a word type over and above that
of a cross-boundary (cb) type: how much more the tokens of a word resemble
each other, and retrieve each other, than the tokens of a recurring phone
string that spans a word boundary.

The estimate is the component-adjusted contrast between the selected word
types (orthographic labels, pronunciation variants included) and the
selected cb types (exact phone strings), matched on the phone-count
distribution, with 31 sampled tokens per type.

## Models

One row per query token, both datasets together (4,646 types × 31 tokens
each):

```
gain      ~ is_word + component + (1 | type) + (1 | speaker)
precision ~ is_word + component + (1 | type) + (1 | speaker)
```

| term | meaning |
|---|---|
| `is_word` | **the word effect**: 1 for word queries, 0 for cb queries |
| `component` | CGN component of the query: one dummy per component except a, each centred on its mean over both datasets |
| `(1 \| type)` | queries of one type are not independent; required, because `is_word` varies only between types |
| `(1 \| speaker)` | queries of one speaker are not independent; speakers recur across types and in both datasets |

- Intercept: the mean outcome of cb queries at the pooled component mix,
  for an average type and speaker. For gain, this is the same-type gain of
  a phone string that is not a word.
- Intercept + `is_word`: the same for word queries.
- Component coefficients: the difference from component a. Effects per
  component are reported as predicted means per component, for words and
  cb items.
- A type is the orthographic label for words and the phone string for cb
  items, with type IDs qualified by dataset. Speaker IDs are shared:
  2,118 speakers occur in both datasets *(checked)*.

## Outcomes

**gain**, per query:

```
gain = mean cosine to same-type tokens − mean cosine to tokens of other types
```

- Same-type part: the other tokens of the query's type, from other
  speakers only.
- Baseline: all tokens of other types in the query's own dataset, from
  other speakers only. It removes level differences between the
  datasets.
- `is_word` is in cosine units.
- Vectors are L2-normalised, so each mean is the dot product of the query
  with the mean vector of the set.
- Queries without a same-type token from another speaker are left out:
  one cb type, 31 queries *(checked)*.

**precision**, per query: cross-speaker precision@10, the share of
same-type tokens among the query's first 10 neighbours from other
speakers, in the dataset's own index.

- `is_word` is in percentage points: 0.13 is 13 points, about 1.3 more
  hits out of 10.
- Fewer than 10 neighbours are scored for 0.3% (words) and 0.4% (cb) of
  the queries; queries without any are left out (42 words, 20 cb)
  *(checked)*.
- No baseline is subtracted: precision is a ranking, so the competitors
  act as the baseline.

## Fit and inference

- Reported model: the mixed model, fitted with lme4 in R. Python writes
  one table per model (query, outcome, `is_word`, component, type,
  speaker); an R script fits it and writes the coefficients as JSON.
- Check: the same fixed effects with OLS and two-way cluster-robust
  standard errors on type and speaker. A clearly wider interval than the
  mixed model points to a missing random slope; the next step is then
  `(1 + is_word | speaker)`.

## Left out of the main models

Each is nearly balanced between words and cb items, so it barely moves
`is_word` *(checked balance; size of the shift inferred unless stated)*:

- **Component weighting.** The share of word queries per component lies
  between 0.45 and 0.58, so one `is_word` for all components equals the
  contrast at the pooled component mix to within about 3%. The largest
  difference is read speech (component o: 21.2% of word queries, 15.3%
  of cb queries), which is why component is in the model.
- **Gender and age group.** Female 38.4% (words) vs 36.2% (cb); age
  groups differ by at most 3 percentage points; unknown age about 10% in
  both. Expected shift of `is_word`: less than 0.001.
- **Articulation rate.** 15.09 (words) vs 15.26 (cb) phones per second;
  dropping it from the current precision model moved `is_word` by less
  than 0.001 *(checked)*.
- **Same-speaker pairs and neighbours.** Both outcomes are cross-speaker
  by construction.

## Checks

- Center pooling next to mean pooling.
- Joint index for precision (both datasets as competitors).
- lm with clustered standard errors against the mixed model.
