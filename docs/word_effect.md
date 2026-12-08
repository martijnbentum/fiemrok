# Word identity and the word effect

This note defines what the lexicon validation measures as a word effect and
how it is estimated. It belongs to `lexicon_validation` only.

## Word identity

**Word.** A word is a lexical entry, studied through its phonological form:
a recurring string of phones, realised with variation. Semantics is not the
focus.

**Operationalisation.** A word type is an orthographic label, and all its
sampled tokens belong to the type. Tokens are not filtered or regrouped by
pronunciation, so a type holds all realisations of the word, variants
included. The orthographic label is a proxy for the lexical entry:

- Homographs are negligible. Labels with clearly different phone strings
  turned out to be pronunciation variants (voicing, schwa or -n deletion,
  reduction, assimilation).
- Homophones cover about 6% of the word types (361 of 5,675 labels share
  their most common phone string with another label), mostly spelling-only
  differences (*word/wordt*, *bedoeld/bedoelt*) and inflections merged by
  n-deletion (*alle/allen*, *bijdrage/bijdragen*). The most common phone
  string per label is only used to detect them. Homophones are not merged
  and are not in the word-effect model: a homophone term would describe
  same-form pairs as a form effect next to the word effect as defined
  here. They are analysed as a separate contrast.

**Control.** A cross-boundary item is a phone string spanning the boundary
between two adjacent words. Its type is the exact phone string, and the
sample matches the words' phone-count distribution. These strings recur in
speech, but not as lexical units, and they carry the processes of a word
boundary, such as final lengthening, assimilation across the boundary and
resyllabification.

## Word effect

**Definition.** The word effect is the extra similarity between two tokens
of the same word, beyond that between two tokens of the same cross-boundary
phone string, with other factors held constant by modelling rather than by
matching.

**Estimate.** One pair model of cosine similarity over both datasets, with
pairs sampled on predictors only (`lexicon_validation/factor_models.py`):

```
similarity ~ is_word
           + same_type
           + same_type × is_word                        # word effect
           + same_type × same_speaker
           + same_speaker + same_recording
           + same_component + same_gender               # speaker and channel
           + shared_previous_word + shared_next_word    # context
           + cb_same_left_word + cb_same_right_word     # cb only, 0 for words
           + other_type_distance                        # different types only
```

| term | meaning |
|---|---|
| `is_word` | baseline similarity difference between the datasets |
| `same_type` | gain for the same phone string (cross-boundary), across speakers |
| `same_type × is_word` | **the word effect**: extra gain when the string is a word |
| `same_type × same_speaker` | extra gain when a same-type pair also shares the speaker |
| speaker and channel | nuisance, one slope for both datasets |
| context | shared word just before or after the item; for cross-boundary items the words outside its two constituent words |
| `cb_same_left_word`, `cb_same_right_word` | gain when two cross-boundary tokens share a constituent word: the word effect inside the control |
| `other_type_distance` | phonetic distance of a different-type pair, 0 for same-type pairs |

`other_type_distance` is the phone Levenshtein distance divided by the
longer item's phone count, centred on the mean of random different-type
pairs with one centre for both datasets, and 0 for same-type pairs. It makes
the baseline a typical unrelated item, so oversampled near neighbours do not
shift it. Same-type pairs are not adjusted, so pronunciation variants count
against words, as the definition requires. The scale is linear: similarity
falls roughly linearly with normalised distance (random pairs from about
0.63 near 0.2 to 0.43 near 1.0, mean pooling). Normalising by length also
removes the datasets' difference in how close unrelated items are: random
pairs average 0.900 (words) and 0.907 (cross-boundary), against 6.4 and 5.8
raw phones.

The model is implemented in `lexicon_validation/word_effect.py`
(`run_word_effect_model`); summaries are saved as
`factor_models/word_effect_{model}_layer{layer}_{pooling}.json`.

**Pairs.** Same type, same type with same speaker, different type, and
different type with same speaker. The close-phone and homophone strata are
left out: their defining features have no term in the model, so their
oversampled pairs would shift the baseline. Every oversampled feature that
remains has a model term, so the stratum sizes do not bias the estimates.
In random pairs homophones are negligible (0.001%).

**Dropped.** Age, duration, length, rate and the token-level phone distance
covariate.

Confidence intervals come from resampling query types. Covariates have one
slope for both datasets.

**Checks.**

- Every term with its own slope per dataset (`× is_word`); a shift of the
  word effect beyond its confidence interval is reported.
- `same_type × same_speaker × is_word`.
- Phone distance for all pairs, which estimates the word effect at
  identical phones; the difference with the main model is the cost of
  pronunciation variation.
- Boundary covariates (see below).
- Center pooling.
- The word effect by phone count.

The main model has no frequency terms. Recurrence as a unit may be the
mechanism behind the effect, so frequency is treated as a mediator: a
second model will add string frequency (all occurrences of the phone
string in running speech, within or across words, counted the same way
for both datasets), unit frequency and their interactions with
`same_type`, and report how much the word effect changes.

**Interpretation.**

- Word pairs include pronunciation variants, cross-boundary pairs are
  phone-identical by construction. Same-type pairs are not adjusted for
  phone distance, so the estimate is conservative.
- HuBERT has no stored lexicon. A positive effect means word units are
  represented more consistently than recurring strings that cross a word
  boundary.
- Boundary cues are part of the effect. A word is a unit without an
  internal boundary, and the acoustic realisation of a boundary (final
  lengthening, pauses, assimilation, coarticulation) is part of what makes
  a string not a word. The main model therefore has no boundary covariates.
  A sensitivity model may add them (relative duration of the boundary
  phones, a pause flag) to show how much of the effect runs through
  boundary acoustics.

## Results so far

Joint model, HuBERT layer 9 (cosine units, 95% type-bootstrap CI):

| term | mean pooling | center pooling |
|---|---|---|
| `same_type` (cross-boundary, no shared word) | +0.204 [0.201, 0.206] | +0.251 [0.246, 0.255] |
| `same_type_x_is_word` (**word effect**) | +0.043 [0.039, 0.046] | +0.037 [0.032, 0.043] |
| same-type gain for words | +0.246 | +0.288 |
| `same_type_x_same_speaker` | +0.062 | +0.089 |
| `cb_same_left_word` | +0.038 | +0.035 |
| `cb_same_right_word` | +0.056 | +0.033 |
| `other_type_distance` (per unit) | -0.208 | -0.120 |
| R2 | 0.70 | 0.45 |

Homophone contrast (same contrast framework, not part of the model): with a
homophone term and stratum added, homophones reach about 70% (mean pooling)
and 90% (center pooling) of the same-type gain for words; the word effect
is the same with or without them (+0.043 and +0.037).

Earlier per-dataset models:


| | words, mean | words, center | cb, mean | cb, center |
|---|---|---|---|---|
| same type | +0.192 | +0.213 | +0.135 | +0.142 |
| homophone | +0.173 | +0.192 | n/a | n/a |

Homophones get about 90% of the same-word effect, so the word effect is
mainly a form effect. Same-word pairs with identical phones remain about
0.10 (mean) and 0.06 (center pooling) more similar than homophone pairs,
a smaller label-specific part (possibly residual acoustic traces of deleted
segments, or different morphosyntactic contexts).

## Decisions

- Word types exclude CGN AWD material that is not a clean word token:
  unreliable segmentation (`!`), star codes, markers, filled pauses,
  unfinished words, labels with capitals (mostly names) and words missing
  a shared phone, plus words touching unreliable material on either side
  (rules in [lexicon_validation_pipeline.md](lexicon_validation_pipeline.md)).
  Cross-boundary items are not built across unusable or non-lexical
  words; names may be constituents.
- A pause between the two words of a cross-boundary item is a boundary cue
  and stays in the item; `boundary_gap_ms` records it for the boundary
  sensitivity model. About 12% of word boundaries inside phrases have
  one (median 101 ms).
- Frequency counts for cross-boundary sequences cover all running speech,
  including stretches the sample excludes.
- Mean pooling is the main analysis; center pooling is a check, since a
  cross-boundary item's centre frame can sit on the word boundary.
- Cross-boundary strings identical to a word form are an edge case and get
  no model term: 49 cross-boundary types (0.9%) equal a sampled word type's
  most common form, 100 (1.9%) equal some sampled word token, and 261
  (4.8%) occur as a whole word somewhere in the store. They are mostly 2-3
  phones (*maar*, *naam*, *kop*, *moe*).
- Short cross-boundary strings often occur inside words
  (`frequencies/cross_boundary_string_counts.pkl`): 66% of the occurrences
  of 2-phone and 48% of 3-phone types lie within one word. For short items
  the control is therefore partly a familiar word part, which makes the word
  effect conservative there. This is not modelled; a check reports the word
  effect by phone count.

## Checks

`run_word_effect_model(checks=CHECKS)` fits robustness variants of the
similarity model. Word effect (`same_type_x_is_word`), HuBERT layer 9:

| check | mean pooling | center pooling |
|---|---|---|
| main model | +0.043 [0.039, 0.046] | +0.037 [0.032, 0.043] |
| every term also per dataset (`interacted`) | +0.054 [0.051, 0.057] | +0.053 [0.048, 0.058] |
| `same_type × same_speaker × is_word` | +0.052 [0.049, 0.056] | +0.053 [0.048, 0.058] |
| phone distance for all pairs | +0.059 [0.055, 0.062] | +0.050 [0.045, 0.055] |
| by phone count 2-3 / 4-5 / 6-7 / 8+ | +0.029 / +0.025 / +0.017 / +0.024 | +0.075 / +0.038 / +0.025 / +0.012 |

Two checks move the estimate beyond its interval. The speaker boost for
same-type pairs is smaller for words (three-way term -0.022 mean, -0.038
center), so a shared speaker term pushes part of it into the word effect.
And the phone-count matching is incomplete for long items (8+ phones: 22%
of word types, 12% of cross-boundary types); under mean pooling the
same-type gain rises with length (0.13 for 2-3 phones to 0.28 for 8+), so
words also get credit for being longer. Both are open decisions for the
main model. At identical phones the word effect is about 0.015 larger:
the cost of pronunciation variation, which the main model keeps.

## Retrieval: precision@10

`lexicon_validation/precision_model.py` (`run_precision_model`) models a
query's precision@10 over both datasets with `is_word`, CGN component,
gender, age group, phone count, articulation rate and the type's spread
(distinct speakers and recordings among its tokens). The main outcome is
cross-speaker precision@10: same-speaker neighbours are removed from the
saved neighbour list before the top 10 are scored. Each dataset was searched
in its own index, so `is_word` also contains index differences: a control
shrinks the word index to the cross-boundary type count (20 random subsets,
rescored from the saved neighbours); competitor density is only addressed
by a joint index (planned follow-up).

HuBERT layer 9, `is_word` in precision@10 (95% type-bootstrap CI):

| | mean pooling | center pooling |
|---|---|---|
| cross-speaker (main) | +0.174 [0.167, 0.182] | +0.145 [0.139, 0.151] |
| all neighbours | +0.167 | +0.136 |
| index-size control | +0.181 (range 0.179-0.182) | +0.150 |
| joint index, cross-speaker | +0.164 [0.156, 0.172] | +0.135 [0.128, 0.140] |
| 2-3 phones | +0.168 | +0.234 |
| 4-5 phones | +0.139 | +0.143 |
| 6-7 phones | +0.198 | +0.141 |
| 8+ phones | +0.254 | +0.112 |

A larger word index works against words, so equal sizes slightly raise the
estimate. In the joint index (`lexicon_validation/joint_retrieval.py`) every
token is searched against all word and cross-boundary tokens, so both
datasets face the same competitors; a neighbour is correct when it has the
query's type within the same dataset. Shared competitors lower the word
effect by about 0.01, so index density explains only a small part of it. Of
the top 10 neighbours, 16% (mean pooling) and 24% (center) of a word
query's are cross-boundary tokens, and 21% of a cross-boundary query's are
words. The retrieval effect is much larger than the similarity effect
because retrieval is a ranking: a consistent similarity gain moves
same-type tokens above many competitors.
