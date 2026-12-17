# Word effect: secondary analyses

> **Status: proposal, not implemented.** Secondary analyses of the main
> models in [PLAN_word_effect_models.md](PLAN_word_effect_models.md);
> main results in [word_effect_main_results.md](word_effect_main_results.md).
> Each analysis adds terms to the main models on the same query rows and
> reports the change in `is_word` together with the new terms.

## Phone distance

### Distance measures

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

### 1. Competitor distance (precision)

Per query: the mean distance between its phone string and the 10 nearest
tokens of other types in its own dataset, once with phone distance and
once with feature distance. A low value means a crowded query: close
competitors that can take top-10 retrieval slots.

```
precision ~ is_word + component + competitor_distance + (1 | type) + (1 | speaker)
```

- `competitor_distance` is centred.
- k = 10 matches precision@10. A close cb type has 31 tokens with one
  phone string, so the 10 nearest tokens often come from one or two
  competitor types.
- Word homophones lie at distance 0 and count as competitors, which they
  are in retrieval; distinct cb types always differ by at least one phone.

This tests whether part of the precision word effect is a difference in
crowding rather than in coherence. Reported: the change in `is_word` from
the main model with each distance measure, the `competitor_distance`
slope, the mean competitor distance for word and cb queries, and the
correlation of `competitor_distance` with phone count (long strings lie
further from all others, so the slope may partly reflect length). Gain is
not part of this analysis.

### 2. Within-type variability (pronunciation variants)

Per query: the mean distance between its phone string and those of the
other tokens of its type from other speakers, divided by the phone count of
the longer string (0 identical, 1 maximally different).

- Words: greater than 0 where the type has pronunciation variants
  (reduction, deletion, assimilation).
- Cb items: always 0, because a cb type is an exact phone string.

```
gain      ~ is_word + component + within_type_distance + (1 | type) + (1 | speaker)
precision ~ is_word + component + within_type_distance + (1 | type) + (1 | speaker)
```

The slope of `within_type_distance` is estimated from words only and shows
how much variants lower coherence. `is_word` becomes the word effect for
a word whose tokens all share one phone string; the shift from the main
model is a change under adjustment, the part of the word effect that
pronunciation variants take away.

### 3. Baseline distance (gain)

Per query: the mean normalised distance between its phone string and the
tokens of other types in its dataset (the gain baseline). A query that is
phonologically close to many other types has a higher baseline and so a
lower gain.

```
gain ~ is_word + component + baseline_distance + (1 | type) + (1 | speaker)
```

This tests whether words and cb items differ in how typical their phone
strings are within their dataset.

### Computation

- Levenshtein in numba over integer phone codes (numba is in the env;
  rapidfuzz is not). Feature distance uses a precomputed phone × phone
  substitution-cost matrix from the feature vectors.
- Competitor distance: computed per distinct (phone string, type) against
  the distinct strings of other types in the dataset, weighted by token
  counts, and mapped back to queries. Per type, not per string, because a
  string can belong to several word types (homophones).
- Within-type variability: 31 tokens per type, about 465 pairs per type,
  about 2.2 million pairs per dataset.
- Baseline distance: all pairs of distinct phone strings within a dataset,
  weighted by token counts; computed per distinct string, not per token.

## Open

- Competitor distance: refit with k = 30 as a robustness check; add
  phone count as a term if its correlation with `competitor_distance` is
  high.
- Baseline distance: all other-type tokens or a sample.
