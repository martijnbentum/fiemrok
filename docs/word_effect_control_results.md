# Word effect: control results

Checks and sensitivity analyses of the main models; main results in
[word_effect_main_results.md](word_effect_main_results.md), models in
[PLAN_word_effect_models.md](PLAN_word_effect_models.md). Same data:
HuBERT layer 9, CGN AWD store release 2026-12-08, 4,646 word and 4,646
cross-boundary (cb) types, 31 tokens each. Workspace outputs of the
sensitivity analyses: `results/controls/<name>/`, each with a README
(question, method, result, how to rerun).

| control | change to the main model | `is_word` vs main model |
|---|---|---|
| joint index | precision with both datasets in one index | +0.138 / +0.156 vs +0.145 / +0.166 (mean / center) |
| OLS | fixed effects only, SEs clustered on type and speaker | within 0.0005 |
| strange center frames | without tokens with a strange center frame | at most 1.3% (center), 0.2% (mean) |
| random slope | `(1 + is_word \| speaker)` | -0.0003 to -0.003 |
| binomial | `glmer` for precision | +0.17 to +0.20 on the probability scale |
| phone distance | plus competitor (precision) or baseline (gain) distance | +0.003 to +0.008 (precision), -0.001 to -0.002 (gain) |

## Joint index

`precision_joint`: cross-speaker precision@10 in one index over both
datasets, so word and cb tokens compete for the same top-10 slots. Same
model as the main precision model; written by the main pipeline
(`results/main/`, column `precision_joint`, fit `precision_joint` in the
JSONs).

| | mean pooling | center pooling |
|---|---|---|
| `is_word` | +0.138 [0.129, 0.146] | +0.156 [0.149, 0.164] |
| cb mean (intercept) | 0.487 [0.480, 0.494] | 0.284 [0.278, 0.290] |
| word mean (`word_mean`) | 0.625 [0.618, 0.632] | 0.440 [0.434, 0.446] |
| raw mean cb / words | 0.501 / 0.638 | 0.290 / 0.446 |
| LRT: ΔAIC, χ²(1) | 1016, 1018 | 1502, 1504 |
| variance share type / speaker / residual | 43% / 3.6% / 53% | 36% / 1.3% / 62% |
| queries | 287,991 | 287,548 |

- The word effect remains when both datasets compete in one index: a word
  query has 1.4 (mean) and 1.6 (center) more same-type neighbours among
  its 10 nearest neighbours from other speakers.
- Under center pooling, 504 queries have no scored neighbour in the joint
  index (323 cb, 181 words), against 61 under mean pooling. In the own
  index (259 cb, 39 words) these are four component-k newsreaders, mostly
  tokens with a strange center frame: among nearly identical strange
  vectors the nearest neighbours are the same speaker. The joint-index
  cases were not traced separately.

## OLS with clustered standard errors

The same fixed effects with `lm` and two-way cluster-robust standard
errors on type and speaker (`lm` in the JSONs of `results/main/`):

| outcome | pooling | mixed | OLS | interval width OLS / mixed |
|---|---|---|---|---|
| gain | mean | +0.0203 [0.0182, 0.0224] | +0.0208 [0.0186, 0.0231] | 1.06 |
| gain | center | +0.0605 [0.0563, 0.0647] | +0.0606 [0.0562, 0.0649] | 1.05 |
| precision | mean | +0.1446 [0.1364, 0.1527] | +0.1446 [0.1362, 0.1530] | 1.04 |
| precision | center | +0.1660 [0.1580, 0.1741] | +0.1656 [0.1574, 0.1737] | 1.02 |
| precision, joint | mean | +0.1376 [0.1294, 0.1459] | +0.1374 [0.1289, 0.1459] | 1.03 |
| precision, joint | center | +0.1564 [0.1488, 0.1640] | +0.1559 [0.1482, 0.1637] | 1.02 |

The estimates agree within 0.0005 and the intervals are 2-6% wider. This
does not test speaker variation in the word effect; the random-slope model
does.

## Strange center frames

`results/controls/strange_frames/`. About 3% of tokens have a center-frame
vector that barely resembles their mean-pooled vector (cosine below 0.3);
these vectors are nearly identical to each other
([strange_center_frames.md](../notes/strange_center_frames.md)). Refit of
the main models without them: 3,315 word (2.30%) and 4,891 cb (3.40%)
tokens removed, 279,846 of 288,052 rows kept.

| outcome | center: all | center: without | mean: all | mean: without |
|---|---|---|---|---|
| gain | +0.0605 | +0.0597 | +0.0203 | +0.0203 |
| precision | +0.1660 | +0.1667 | +0.1446 | +0.1447 |
| precision, joint | +0.1564 | +0.1566 | +0.1376 | +0.1379 |

- Under center pooling the cb and word means both rise by 0.004-0.008;
  the difference changes little.
- Row exclusion only: gain baselines and neighbour lists of the remaining
  queries still include the strange tokens.
- 9 word and 10 cb types fall below 20 tokens (minimum 16 and 13).

## Random slope per speaker

`results/controls/random_slope/`. The main model with
`(1 + is_word | speaker)` instead of `(1 | speaker)`, REML, same rows.

| outcome | pooling | main | slope model | slope SD | LRT χ²(2) |
|---|---|---|---|---|---|
| gain | mean | +0.0203 [0.0182, 0.0224] | +0.0200 [0.0179, 0.0222] | 0.0038 | 84.8 |
| gain | center | +0.0605 [0.0563, 0.0647] | +0.0602 [0.0560, 0.0644] | 0.0084 | 83.0 |
| precision | mean | +0.1446 [0.1364, 0.1527] | +0.1419 [0.1337, 0.1502] | 0.0250 | 250.0 |
| precision | center | +0.1660 [0.1580, 0.1741] | +0.1632 [0.1549, 0.1714] | 0.0292 | 336.4 |
| precision, joint | mean | +0.1376 [0.1294, 0.1459] | +0.1368 [0.1285, 0.1452] | 0.0237 | 193.1 |
| precision, joint | center | +0.1564 [0.1488, 0.1640] | +0.1539 [0.1461, 0.1617] | 0.0288 | 366.4 |

- The slope variance is non-zero (all p < 1e-18): speakers differ in the
  size of the word effect, with an SD of about 15-20% of the effect.
- `is_word` changes by -0.0003 to -0.003; intervals widen by at most 3%.
- Five of the six slope fits report an lme4 gradient warning (max|grad|
  0.0022-0.0087, tolerance 0.002); none is singular.

## Binomial model for precision

`results/controls/binomial/`. Precision as hits out of `n_scored`:
`glmer(cbind(hits, n_scored - hits) ~ is_word + component + (1 | type) +
(1 | speaker), family = binomial)`, same rows.

| outcome | pooling | `is_word` (logit) | predicted cb / words (difference) | main model |
|---|---|---|---|---|
| precision | mean | 0.795 [0.743, 0.848] | 0.588 / 0.760 (+0.172) | +0.145 |
| precision | center | 0.868 [0.826, 0.909] | 0.281 / 0.482 (+0.201) | +0.166 |
| precision, joint | mean | 0.750 [0.703, 0.797] | 0.481 / 0.663 (+0.181) | +0.138 |
| precision, joint | center | 0.838 [0.799, 0.878] | 0.239 / 0.421 (+0.182) | +0.156 |

- Predictions are for a median type and speaker (random effects at 0), not
  population means.
- Overdispersion (Pearson χ² / residual df) is 2.5-2.9, so the binomial
  Wald intervals are too narrow by about 1.65.
- The mean-pooling precision fit did not converge (max|grad| 0.0039); its
  values are provisional.

## Phone distance

`results/controls/phone_distance/`; plan in
[PLAN_word_effect_secondary_phone_distance.md](PLAN_word_effect_secondary_phone_distance.md).
The main model plus one distance computed from the query's phone string,
once with phone Levenshtein and once with feature distance:

- precision: `competitor` distance, the mean edit distance to the 10
  nearest tokens of other types from other speakers (crowding).
- gain: `baseline` distance, the mean normalised distance (edit cost /
  longer length) to all tokens of other types from other speakers.

| fit | pooling | main | adjusted | change | slope |
|---|---|---|---|---|---|
| precision, competitor phone | mean | +0.1446 | +0.1524 [0.1455, 0.1593] | +0.0078 | +0.109 [0.105, 0.113] |
| precision, competitor feature | mean | +0.1446 | +0.1522 [0.1446, 0.1598] | +0.0076 | +0.171 [0.162, 0.180] |
| precision, competitor phone | center | +0.1660 | +0.1699 [0.1622, 0.1777] | +0.0039 | +0.055 [0.050, 0.059] |
| precision, competitor feature | center | +0.1660 | +0.1692 [0.1612, 0.1771] | +0.0031 | +0.070 [0.060, 0.080] |
| gain, baseline phone | mean | +0.0203 | +0.0189 [0.0168, 0.0210] | -0.0014 | -0.172 [-0.203, -0.141] |
| gain, baseline feature | mean | +0.0203 | +0.0191 [0.0170, 0.0212] | -0.0012 | -0.174 [-0.193, -0.155] |
| gain, baseline phone | center | +0.0605 | +0.0591 [0.0549, 0.0633] | -0.0014 | -0.174 [-0.237, -0.110] |
| gain, baseline feature | center | +0.0605 | +0.0587 [0.0546, 0.0628] | -0.0018 | -0.266 [-0.304, -0.229] |

| distance | words | cb | SD | correlation with phone count |
|---|---|---|---|---|
| competitor, phone | 1.544 | 1.617 | 0.910 | +0.49 |
| competitor, feature | 0.424 | 0.469 | 0.404 | +0.71 |
| baseline, phone | 0.888 | 0.896 | 0.031 | -0.48 |
| baseline, feature | 0.468 | 0.475 | 0.055 | -0.10 |

- Crowding as a confound: if words had fewer close competitors than cb
  items, part of their higher precision could come from that. Words have
  slightly more (competitor distance 1.544 vs 1.617), and `is_word` grows
  after adjustment (+5% mean, +2% center). Crowding does not explain the
  precision effect. Precision rises with competitor distance.
- Distinctiveness as a confound: if word strings were further from the
  other types than cb strings, their similarity to other types could be
  lower and their gain higher without any word knowledge. Word strings
  are slightly closer (baseline distance 0.888 vs 0.896), and `is_word`
  shrinks by 6-7% (mean) and 2-3% (center) and remains clearly positive.
  Distinctiveness does not explain the gain effect. Gain falls with
  baseline distance (one SD is 0.005-0.015 in gain), the opposite of the
  direction the confound assumes. The fit does not show which part of
  gain carries the slope.
- Competitor distance grows with length (feature measure +0.71), so its
  slopes partly reflect length.
- The main fits reproduce the main models (row counts and
  `is_word`). The adjusted mean-pooling precision fit with phone distance
  reports an lme4 gradient warning (max|grad| 0.00215, tolerance 0.002);
  the other fits converged and none is singular.

## Audits

`results/controls/audit/`; scripts in `scripts/`.

- `audit_selection.py`: 46 checks pass (word and cb selection recomputed
  from the Phraser store, material copy, alignment of keys, features and
  vectors for all 32 dataset × model × layer × pooling conditions).
- `audit_selection.py a2_vectors`: 32 checks pass (stored vectors equal the
  Echoframe hidden states, min cosine 1.000000), run on copies of the
  Echoframe indexes.
- `audit_main_models.py`: 43 checks pass (counts, keys, ranges, mean vs
  center row identity, R round trip of the query tables and fit JSONs).
