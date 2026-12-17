# Word effect: main model results

Results of the main models defined in
[PLAN_word_effect_models.md](PLAN_word_effect_models.md), fitted with
`lexicon_validation/main_models.py` and `lexicon_validation/r/fit_main_models.R`.

**Data.** CGN AWD store release 2026-12-08; 4,646 word types and 4,646
cross-boundary (cb) types, 31 tokens each (144,026 queries per dataset);
HuBERT layer 9. Workspace outputs:
`results/main/queries_hubert_layer09_{pooling}.csv` (one row per query)
and `results/main/main_models_hubert_layer09_{pooling}.json`.

**Models.** One row per query token:

```
gain      ~ is_word + component + (1 | type) + (1 | speaker)
precision ~ is_word + component + (1 | type) + (1 | speaker)
```

`gain` is the mean cosine to the other tokens of the query's type minus the
mean cosine to all tokens of other types in the same dataset, both from
other speakers only. `precision` is cross-speaker precision@10 in the
dataset's own index. Component dummies are centred on the pooled component
mix, so the intercept is the cb mean at that mix. Intervals are Wald 95%
intervals from lme4. All fits converged. Checks and sensitivity analyses
(joint index, OLS, strange center frames, random slope, binomial model,
audits) are in [word_effect_control_results.md](word_effect_control_results.md).

## Word effect

`is_word`, mixed model:

| outcome | mean pooling | center pooling |
|---|---|---|
| gain (cosine) | +0.020 [0.018, 0.022] | +0.061 [0.056, 0.065] |
| precision | +0.145 [0.136, 0.153] | +0.166 [0.158, 0.174] |

Intercept (cb queries at the pooled component mix, average type and
speaker) and the word mean at the same mix (`word_mean`: intercept +
`is_word`, with a Wald 95% interval from the full fixed-effect
covariance):

| outcome | pooling | cb | words |
|---|---|---|---|
| gain | mean | 0.257 [0.255, 0.259] | 0.277 [0.276, 0.279] |
| gain | center | 0.305 [0.302, 0.308] | 0.366 [0.362, 0.369] |
| precision | mean | 0.558 [0.551, 0.565] | 0.703 [0.696, 0.710] |
| precision | center | 0.324 [0.318, 0.330] | 0.490 [0.484, 0.496] |

Likelihood-ratio test of `is_word`: the main model against the same model
without `is_word`, both fitted with ML (`anova`); ΔAIC is the AIC without
`is_word` minus the AIC with it. All p < 1e-16.

| outcome | mean: ΔAIC | mean: χ²(1) | center: ΔAIC | center: χ²(1) |
|---|---|---|---|---|
| gain | 347 | 349 | 775 | 777 |
| precision | 1141 | 1143 | 1505 | 1507 |

- Tokens of a cb string are clearly more similar to each other than to
  tokens of other strings: the cb gain is 0.26 (mean) and 0.31 (center)
  cosine.
- Word tokens go together more than cb tokens: the gain is 8% higher
  under mean pooling (0.020 on 0.257) and 20% higher under center pooling
  (0.061 on 0.305).
- In retrieval, a word query has 1.4 (mean) and 1.7 (center) more
  same-type neighbours among its 10 nearest neighbours from other
  speakers.

Raw means per dataset (no adjustment):

| outcome | mean: cb | mean: words | center: cb | center: words |
|---|---|---|---|---|
| gain | 0.262 | 0.282 | 0.310 | 0.370 |
| precision | 0.574 | 0.717 | 0.330 | 0.496 |

## Variance components

Share of the total variance (type + speaker + residual):

| outcome | pooling | type | speaker | residual |
|---|---|---|---|---|
| gain | mean | 54% | 4.5% | 41% |
| gain | center | 47% | 1.8% | 51% |
| precision | mean | 42% | 4.3% | 54% |
| precision | center | 37% | 1.3% | 61% |

How well tokens go together is mainly a property of the type; the speaker
adds little.

## Component

Predicted gain per component (mean pooling; cb / words). The word effect
is the same in every component by model construction.

| component | cb | words |
|---|---|---|
| a conversation (face to face) | 0.233 | 0.253 |
| b interviews with teachers | 0.266 | 0.287 |
| e business negotiations | 0.248 | 0.269 |
| f broadcast interviews, discussions | 0.268 | 0.288 |
| g debates, meetings | 0.270 | 0.291 |
| h lessons | 0.208 | 0.228 |
| i live commentaries | 0.260 | 0.280 |
| j news reports | 0.264 | 0.284 |
| k broadcast news | 0.274 | 0.294 |
| l commentaries, columns | 0.270 | 0.290 |
| n lectures | 0.270 | 0.290 |
| o read speech | 0.274 | 0.294 |

Predicted precision per component (own index, mean pooling; cb / words):
lowest in lessons (h: 0.335 / 0.479) and face-to-face conversation
(a: 0.431 / 0.576), highest in read speech (o: 0.646 / 0.791) and
broadcast news (k: 0.636 / 0.781). Center pooling has the same order.

## Rows

- gain: 288,021 queries; 31 cb queries of one type whose tokens all come
  from one speaker have no gain.
- precision: 287,990 (mean) and 287,754 (center) queries with
  at least one scored neighbour.
- 9,291 types (gain) and 9,292 types (precision); 2,245 speakers, 2,118 of
  them in both datasets.

## Article figure

![Word and cross-boundary similarity](../notes/assets/article_word_cb_similarity_hubert_layer09.png)

Article-ready figure: `notes/assets/article_word_cb_similarity_hubert_layer09.{pdf,png}`
(PDF with embedded fonts, PNG at 300 dpi). Recreate it with

```
python scripts/make_article_figure.py [WORKSPACE]
```

which calls `main_model_plots.plot_article_similarity` on
`results/main/main_models_hubert_layer09_{mean,center}.json` in the
validation workspace (default `lv_locations.workspace`). The query tables
are not needed. The other functions in `lexicon_validation/main_model_plots.py`
are exploratory views.

Content: adjusted means (mixed model, pooled component mix) of words and
cb strings for gain (A) and P@10 as a proportion (B), per pooling. Error
bars: 95% Wald CIs of each mean (cb: intercept; words: `word_mean`).

Caption draft: *Word and cross-boundary similarity (HuBERT layer 9; CGN
AWD, 4,646 word and 4,646 cross-boundary types, 31 tokens each). (A)
Cosine similarity gain: mean cosine to tokens of the same type minus mean
cosine to tokens of other types, both from other speakers. (B) P@10:
proportion of a token's 10 nearest neighbours from other speakers that
belong to its type. Mean: average of the item's frame vectors; center:
the item's center frame. Bars: model-adjusted means from
outcome ~ is_word + component + (1 | type) + (1 | speaker); error bars:
95% CI.*
