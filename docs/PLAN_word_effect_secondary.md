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
  feature distance is never larger than phone distance.

Phone strings come from the token features (`phones`).

### 1. Competitor density (precision)

Per type: the number of other types in the same index whose modal phone
string lies within distance 1 of the type's modal phone string
(phonological neighbourhood density), once with phone distance and once
with feature distance. Crowded types face more close competitors in
retrieval.

```
precision       ~ is_word + component + competitor_density + (1 | type) + (1 | speaker)
precision_joint ~ is_word + component + competitor_density_joint + (1 | type) + (1 | speaker)
```

- `competitor_density`: neighbours among the types of the own dataset.
- `competitor_density_joint`: neighbours among the types of both datasets
  (the joint index).
- Density enters as log(1 + count), centred.
- With feature distance, distance 1 admits every phone-distance neighbour
  plus types that differ in two or more similar phones, so the feature
  count is at least the phone count.

This tests whether part of the precision word effect is a difference in
crowding rather than in coherence. Reported: the `is_word` estimate with
each density measure, the density slope, and the mean density for word and
cb types. Gain is not affected, because its baseline averages over all
other types.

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
- Competitor density: all pairs of modal strings, 4,646 × 4,645 / 2 per
  dataset (about 10.8 million), about 43 million for the joint index.
  Pairs whose lengths differ by more than 1 are skipped, because their
  distance exceeds 1 under both measures.
- Within-type variability: 31 tokens per type, about 465 pairs per type,
  about 2.2 million pairs per dataset.
- Baseline distance: all pairs of distinct phone strings within a dataset,
  weighted by token counts; computed per distinct string, not per token.

## Open

- Competitor density: threshold distance 1 for all lengths, or a
  normalised cutoff for long items.
- Phones without a feature vector: substitution cost 1 (as in
  `pair_features`).
- Baseline distance: all other-type tokens or a sample.
