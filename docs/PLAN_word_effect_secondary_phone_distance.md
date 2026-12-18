# Word effect: secondary analyses, phone distance

> **Status: proposal, not implemented.** Secondary analyses of the main
> models in [PLAN_word_effect_models.md](PLAN_word_effect_models.md);
> main results in [word_effect_main_results.md](word_effect_main_results.md).
> Each analysis adds terms to the main models on the same query rows and
> reports the change in `is_word` together with the new terms. Run on the
> configurations of the main results.

## Distance measures

- **Phone distance**: Levenshtein distance between two phone strings, each
  phone one symbol; substitution, insertion and deletion cost 1
  (`pair_features.phone_edit_distance`).
- **Feature distance**: the same edit distance with substitution cost equal
  to the share of distinctive features in which the two phones differ;
  insertion and deletion cost 1 (`pair_features.feature_edit_distance`).
  A substitution of similar phones (/t/ for /d/) costs less than 1, so
  feature distance is never larger than phone distance. Every phone has
  a feature vector; there is no fallback cost.

Phone strings come from the token features (`phones`).

## 1. Competitor distance (precision)

Per query: the mean distance between its phone string and the 10 nearest
tokens of other types from other speakers in its own dataset, once with
phone distance and once with feature distance. Precision@10 scores only
neighbours from other speakers, so these are the competitors that can take
top-10 slots. The pool is all such tokens in the dataset, not the saved
retrieval neighbours. A low value means a crowded query.

```
precision ~ is_word + component + competitor_distance + (1 | type) + (1 | speaker)
```

- `competitor_distance` is centred.
- k = 10 matches the nominal precision@10 cutoff. A close cb type has 31
  tokens with one phone string, so the 10 nearest tokens often come from
  one or two competitor types.
- Word homophones lie at distance 0 and count as competitors, which they
  are in retrieval; distinct cb types always differ by at least one phone.

If crowding confounds the word effect, the `competitor_distance` slope is
positive (fewer close competitors, higher precision) and words have a
higher competitor distance than cb items. Part of `is_word` then comes
from the distance, and `is_word` shrinks once the distance is in the
model. In the adjusted fit, `is_word` is the
word/cb contrast at equal competitor distance and component. Reported:
the change in `is_word` from the main model with each distance measure,
the `competitor_distance` slope, the mean competitor distance for word and
cb queries, and the correlation of `competitor_distance` with phone count
(edit distance grows with length difference, so the slope may partly
reflect length). Gain is not part of this analysis.

For word queries, `competitor_distance` mixes crowding with pronunciation
variants: a variant token can lie closer to or further from other types
than its type's usual form. This analysis does not separate the two. The
`is_word` change is an adjusted association, not a share of the word
effect.

## 2. Baseline distance (gain)

Per query: the mean normalised distance between its phone string and all
tokens of other types from other speakers in its dataset (no sample), the
same set as the gain baseline.

Gain is the mean similarity to the other tokens of the same type from
other speakers minus the mean similarity to the tokens of other types from
other speakers (the baseline). If distinctiveness confounds the word
effect, the `baseline_distance` slope is positive (a query phonologically
close to many other types has a higher baseline and so a lower gain) and
words have a higher baseline distance than cb items. Part of `is_word`
then comes from the distance, and `is_word` shrinks once the distance is
in the model. The fit shows an
association with gain, not which of its two parts carries it: a positive
slope can also come from a higher similarity to the other tokens of the
same type.

```
gain ~ is_word + component + baseline_distance + (1 | type) + (1 | speaker)
```

- Distance is the edit cost divided by the phone count of the longer
  string (0 for identical strings, at most 1). The baseline averages over
  tokens of every length, so raw edit counts would partly measure length
  differences; competitor distance stays raw because its 10 nearest
  tokens are expected to be of similar length.

The fit tests whether `baseline_distance` is associated with gain and how
`is_word` changes after adjustment. The mean baseline distance for word
and cb queries shows whether words and cb items differ in how typical
their phone strings are within their dataset (a short average distance to
the tokens of other types). Reported: the change in `is_word` from the
main model with each distance measure, the `baseline_distance` slope, the
mean baseline distance for word and cb queries, and the correlation of
`baseline_distance` with phone count.

## Computation

- Levenshtein in numba over integer phone codes (numba is in the env;
  rapidfuzz is not). Feature distance uses a precomputed phone × phone
  substitution-cost matrix from the feature vectors.
- Distances are computed one query string at a time and per distance
  measure: one row of distances to all distinct strings in the dataset,
  shared by all queries with that string and by both analyses, then
  discarded. The two measures can rank strings differently, so each has
  its own row. Rows are independent and can run in parallel.
- Eligible token count of a candidate string for a query: all tokens -
  same type - same speaker + same type and speaker, as in
  `main_models.gain`.
- Competitor distance: per query, eligible tokens are taken from the
  smallest distance in the row up until 10 tokens are reached. Ties at the
  cutoff need no tie-break, because tied tokens add the same distance.
- Baseline distance: per query, each distance in the row is divided by
  the phone count of the longer of the two strings, then averaged with
  the eligible token counts as weights.

## Fitting

- For each outcome, the main and adjusted fits use one shared row mask
  (rows with a non-missing outcome); distance columns are centred on
  those rows.
- Reported mean distances per dataset are computed on the uncentred
  values, on the fit rows.
- A query with fewer than 10 eligible competitors or an empty baseline
  pool is an error, not a dropped row.
- Check: for each configuration, the refitted main model reproduces the
  published row counts and `is_word` estimates in
  `word_effect_main_results.md`.

## Code

Kept separate from the main models; `main_models.py`,
`r/fit_main_models.R` and `pair_features.py` stay unchanged. Additions
only: new modules, tests and a path function in `lv_locations.py`;
existing main-model code, `results/main/` and the existing tests stay
unchanged, and `tests/test_main_models.py` passes.

- `lexicon_validation/phone_distances.py`: numba edit distance over
  integer phone codes, the feature-cost matrix, and `competitor_distance`
  and `baseline_distance` per query.
- `lexicon_validation/secondary_models.py`: query rows from
  `main_models.load_queries`, `precision` and `gain`; adds the distance
  columns in result order; own CSV writer; output to
  `<workspace>/results/controls/phone_distance/`, with a README as for
  the other controls (`docs/workspace_layout.md`).
- `lexicon_validation/r/fit_secondary_models.R`: the main and adjusted
  lmer fits on the shared row mask, with the formula, REML and component
  coding of `fit_main_models.R`; no OLS check or likelihood-ratio test.
- Tests: numba distances against `pair_features` on known phones; a
  missing feature vector fails; both measures against brute force on a
  small case with speaker exclusion, homophones and a tie at the cutoff.
