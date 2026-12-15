# Word identity and the word effect

This note defines what the lexicon validation measures as a word effect and
how it is estimated. It belongs to `lexicon_validation` only. A plain
guide to reading the models and results is in
[word_effect_reading_guide.md](word_effect_reading_guide.md).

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
- Homophones cover about 4% of the word types (184 of 4,646 labels share
  their most common phone string with another label), mostly spelling-only
  differences (*word/wordt*, *bedoeld/bedoelt*) and inflections merged by
  n-deletion (*alle/allen*, *bijdrage/bijdragen*). The most common phone
  string per label is only used to detect them. Homophones are not merged
  and are not in the similarity model: a homophone term would describe
  same-form pairs as a form effect next to the word effect as defined
  here. They are analysed as a separate contrast.

**Control.** A cross-boundary item is a phone string spanning the boundary
between two adjacent words. Its type is the exact phone string, and the
sample matches the words' phone-count distribution. These strings recur in
speech, but not as lexical units, and they carry the processes of a word
boundary, such as final lengthening, assimilation across the boundary and
resyllabification.

## Word effect

**Definition.** The word effect is the effect of being a word rather than
a cross-boundary item (`is_word`) on how well tokens of the same type go
together, estimated in a statistical model that holds the other predictors
constant. The definition is the same for both measures; the coefficient
that holds it depends on the outcome:

| model | outcome | word effect |
|---|---|---|
| similarity model | cosine similarity of a token pair | `same_type × is_word` |
| precision model | a query's precision@10 | `is_word` |

Precision@10 is itself about same-type tokens. The similarity model also
contains pairs of different types, so there `is_word` alone is the baseline
difference between the datasets for unrelated pairs, not the word effect.

**Word advantage.** The plain difference in scores between words and
cross-boundary items, for example mean precision@10 for words minus that
for cross-boundary items. It can include confounds that the models hold
constant, such as speaker, recording type and length.

**Similarity model.** One pair model of cosine similarity over both
datasets, with pairs sampled on predictors only (`lexicon_validation/factor_models.py`):

```
similarity ~ is_word
           + same_type
           + same_type × is_word                        # word effect
           + same_type × same_speaker
           + same_type × same_speaker × is_word
           + same_speaker + same_recording
           + same_component + same_gender               # speaker and channel
           + shared_previous_word + shared_next_word    # context
           + cb_same_left_word + cb_same_right_word     # cb only, 0 for words
           + other_type_distance                        # different types only
```

| term | meaning |
|---|---|
| `is_word` | baseline similarity difference between the datasets (unrelated pairs) |
| `same_type` | gain for the same phone string (cross-boundary), across speakers |
| `same_type × is_word` | **the word effect**: extra gain when the string is a word |
| `same_type × same_speaker` | extra gain when a same-type pair also shares the speaker |
| `same_type × same_speaker × is_word` | how that speaker gain differs for words |
| speaker and channel | nuisance, one slope for both datasets |
| context | shared word just before or after the item; for cross-boundary items the words outside its two constituent words |
| `cb_same_left_word`, `cb_same_right_word` | shared-constituent gain: two cross-boundary tokens share their left or right word |
| `other_type_distance` | phonetic distance of a different-type pair, 0 for same-type pairs |

`same_type` and `same_type × is_word` are fitted per phone-count group of
the query (2-3, 4-5, 6-7, 8+ phones), because the same-type gain depends on
length. The overall values are averages over the groups, weighted by the
pooled share of same-type pairs per group (0.093, 0.302, 0.310, 0.295), so
both datasets are compared at the same length mix.

`other_type_distance` is the phone Levenshtein distance divided by the
longer item's phone count, centred on the mean of random different-type
pairs with one centre for both datasets, and 0 for same-type pairs. It makes
the baseline a typical unrelated item, so oversampled near neighbours do not
shift it. Same-type pairs are not adjusted, so pronunciation variants count
against words, as the definition requires. The scale is linear: similarity
falls roughly linearly with normalised distance (random pairs from about
0.63 near 0.2 to 0.42 near 1.0, mean pooling). Unrelated items are about
equally distant in both datasets: random pairs average 0.888 (words) and
0.897 (cross-boundary), or 6.5 raw phones in both.

The model is implemented in `lexicon_validation/word_effect.py`
(`run_word_effect_model`); summaries are saved as
`factor_models/word_effect_{model}_layer{layer}_{pooling}.json`. These
files hold all terms of the similarity model, not only the word effect.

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
- Phone distance for all pairs, which estimates the word effect at
  identical phones; the difference with the main model is the cost of
  pronunciation variation.
- Boundary covariates (see below).
- Center pooling.
- One same-type and word-effect term for all lengths.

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

Run of 2026-12-09 on the CGN AWD store release 2026-12-08: 4,646 word types
and 4,646 cross-boundary types, 31 tokens each (144,026 tokens per
dataset). The Checks and Retrieval sections report the same run.

Joint model, HuBERT layer 9 (cosine units, 95% type-bootstrap CI):

| term | mean pooling | center pooling |
|---|---|---|
| `same_type` (cross-boundary, no shared word) | +0.238 [0.236, 0.241] | +0.286 [0.282, 0.291] |
| `same_type_x_is_word` (**word effect**) | +0.043 [0.041, 0.046] | +0.080 [0.073, 0.085] |
| same-type gain for words | +0.282 | +0.366 |
| word effect, same speaker | +0.030 [0.026, 0.033] | +0.053 [0.043, 0.062] |
| `same_type_x_same_speaker` | +0.063 | +0.103 |
| `same_type_x_same_speaker_x_is_word` | -0.014 | -0.027 |
| R2 | 0.78 | 0.54 |

Per phone-count group:

| phones | `same_type`, mean | word effect, mean | `same_type`, center | word effect, center |
|---|---|---|---|---|
| 2-3 | +0.138 | +0.048 [0.038, 0.058] | +0.245 | +0.109 [0.095, 0.121] |
| 4-5 | +0.208 | +0.050 [0.045, 0.053] | +0.282 | +0.083 [0.074, 0.091] |
| 6-7 | +0.256 | +0.038 [0.034, 0.042] | +0.301 | +0.084 [0.075, 0.094] |
| 8+ | +0.282 | +0.041 [0.037, 0.045] | +0.289 | +0.062 [0.050, 0.073] |

The word effect is positive in every length group. Under mean pooling it
varies little with length (0.038 to 0.050), while the same-type gain rises
with length. Under center pooling it is largest for short items. The
speaker boost for same-type pairs is smaller for words, so the word effect
is smaller for same-speaker pairs, but still positive.

Acoustic baseline: the same model on MFCC-DTW similarity. To compare
measures, each is divided by its standard deviation over random
different-type pairs. The same-type gain in these units is the **same-type
separation**: how far same-type pairs stand out from unrelated pairs,
relative to how much unrelated pairs vary (similar to Glass's Δ, with the
random pairs as control group and the difference taken from the model). It
changes when the gain changes and when the spread of random pairs changes.

| word effect (SD units) | different speakers | same speaker |
|---|---|---|
| HuBERT layer 9, mean pooling | +0.52 [0.49, 0.55] | +0.35 [0.31, 0.39] |
| HuBERT layer 9, center pooling | +0.82 [0.76, 0.88] | +0.55 [0.45, 0.64] |
| MFCC-DTW | +0.09 [0.06, 0.12] | -0.15 [-0.20, -0.10] |

Per-dataset models (each dataset fitted on its own, with the terms of
`factor_models.py`):

| | words, mean | words, center | cb, mean | cb, center |
|---|---|---|---|---|
| same type | +0.223 | +0.249 | +0.171 | +0.175 |
| homophone | +0.230 | +0.261 | n/a | n/a |

In these models homophones gain as much as tokens of the same word, so the
same-type gain for words is mainly a form effect. Compared directly, for
pairs with identical phones and different speakers, same-word pairs are
more similar than homophone pairs by 0.039 [0.029, 0.049] under mean
pooling and by 0.006 [-0.004, 0.018] under center pooling. The
mean-pooling difference is a small label-specific part (possibly residual
acoustic traces of deleted segments, or different morphosyntactic
contexts).

Homophone control: the joint model with the homophone stratum and a
homophone term added. Homophone pairs get `other_type_distance` 0, like
same-type pairs. Homophone gain as a share of the same-type gain for words:

| | mean pooling | center pooling |
|---|---|---|
| one homophone term | 85% [81, 89] | 99% [96, 103] |
| homophone term per length group | 96% [94, 99] | 106% [102, 110] |

The second row uses the same length weights for homophones and words;
homophones are shorter than average. Homophones fall short mainly at 2-3
phones (78% mean, 83% center). Center pooling goes above 100% for 6 or more
phones, which rests on 58 labels. The word effect changes by less than
0.001, as expected with a separate term for homophones. The control is
fitted by `lexicon_validation/homophone_control.py`, pipeline step
`homophones`.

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
  no model term: 19 cross-boundary types (0.4%) equal a sampled word type's
  most common form, 28 (0.6%) equal some sampled word token, and 163
  (3.5%) occur as a whole word somewhere in the store. They are mostly 2-3
  phones (*kop*, *taal*, *kan*, *rijk*).
- Short cross-boundary strings often occur inside words
  (`frequencies/cross_boundary_string_counts.pkl`): 64% of the occurrences
  of 2-phone and 42% of 3-phone types lie within one word. For short items
  the control is therefore partly a familiar word part, which makes the word
  effect conservative there. This is not modelled; a check reports the word
  effect by phone count.

## Checks

`run_word_effect_model(checks=CHECKS)` fits robustness variants of the
similarity model. Word effect (`same_type_x_is_word`, weighted over length
groups), HuBERT layer 9:

| check | mean pooling | center pooling |
|---|---|---|
| main model | +0.043 [0.041, 0.046] | +0.080 [0.073, 0.085] |
| every term also per dataset (`interacted`) | +0.044 [0.041, 0.047] | +0.081 [0.075, 0.086] |
| phone distance for all pairs | +0.046 [0.044, 0.049] | +0.081 [0.075, 0.087] |
| one term for all lengths (`no_length_groups`) | +0.058 [0.055, 0.061] | +0.085 [0.079, 0.090] |

Per-dataset slopes for the other terms do not move the estimate. At
identical phones the word effect is about 0.003 (mean) and 0.002 (center)
larger: the cost of pronunciation variation, which the main model keeps.

Without length groups the mean-pooling estimate rises by 0.014. The
datasets have nearly the same length distribution (8+ phones: 25.4% of word
types, 24.8% of cross-boundary types), so word length is not the reason.
Longer cross-boundary items more often share a constituent word: neither
word is shared in 60% of the same-type pairs at 2-3 phones and in 16% at
8+ phones (pairs sampled without a speaker constraint). Without length
groups the shared-word terms therefore take up part of the length gain
(`cb_same_right_word` rises from 0.029 to 0.050), which lowers the
cross-boundary `same_type` and raises the word effect.

## Retrieval: precision@10

`lexicon_validation/precision_model.py` (`run_precision_model`) models a
query's precision@10 over both datasets with `is_word`, CGN component,
gender, age group, phone count, articulation rate and the type's spread
(distinct speakers and recordings among its tokens). The main outcome is
cross-speaker precision@10: same-speaker neighbours are removed from the
saved neighbour list before the top 10 are scored. Each dataset was searched
in its own index. Both indexes hold 4,646 types, so they do not differ in
size; competitor density is addressed by a joint index.

HuBERT layer 9, `is_word` in precision@10 (95% type-bootstrap CI):

| | mean pooling | center pooling |
|---|---|---|
| cross-speaker (main) | +0.128 [0.119, 0.135] | +0.156 [0.148, 0.164] |
| all neighbours | +0.127 [0.118, 0.134] | +0.154 [0.146, 0.162] |
| joint index, cross-speaker | +0.119 [0.110, 0.127] | +0.146 [0.138, 0.153] |
| 2-3 phones | +0.132 [0.113, 0.155] | +0.255 [0.233, 0.276] |
| 4-5 phones | +0.089 [0.078, 0.103] | +0.131 [0.117, 0.142] |
| 6-7 phones | +0.112 [0.100, 0.126] | +0.166 [0.151, 0.182] |
| 8+ phones | +0.196 [0.179, 0.212] | +0.135 [0.115, 0.153] |

Mean cross-speaker precision@10, without covariates:

| | words, mean | cb, mean | words, center | cb, center |
|---|---|---|---|---|
| own index | 0.717 | 0.574 | 0.496 | 0.330 |
| joint index | 0.638 | 0.501 | 0.446 | 0.290 |

In the joint index (`lexicon_validation/joint_retrieval.py`) every
token is searched against all word and cross-boundary tokens, so both
datasets face the same competitors; a neighbour is correct when it has the
query's type within the same dataset. Shared competitors lower the word
effect by about 0.01, so index density explains only a small part of it. Of
the top 10 neighbours, 16% (mean pooling) and 21% (center) of a word
query's are cross-boundary tokens, and 18% of a cross-boundary query's are
words. The retrieval effect is much larger than the similarity effect
because retrieval is a ranking: a consistent similarity gain moves
same-type tokens above many competitors.

Homophone control: a neighbour that is a homophone of the query (another
label with the same most common phone string) counts as wrong in the main
model, which works against words. `is_word`, cross-speaker, with homophone
neighbours skipped (the next of the 30 saved neighbours counts; more than
99% of the queries keep 10) or counted as correct:

| | mean pooling | center pooling |
|---|---|---|
| own index, skipped | +0.135 [0.127, 0.143] | +0.161 [0.153, 0.168] |
| own index, correct | +0.139 [0.131, 0.146] | +0.166 [0.159, 0.173] |
| joint index, skipped | +0.124 [0.116, 0.132] | +0.150 [0.143, 0.157] |
| joint index, correct | +0.129 [0.120, 0.136] | +0.155 [0.148, 0.162] |

The main model is therefore slightly conservative. Skipping is the fairer
version, since counting homophones as correct gives those words more
possible hits. The 184 words with a homophone have low precision mainly
because of their homophones:

| mean precision@10, own index | mean pooling | center pooling |
|---|---|---|
| homophones wrong | 0.50 | 0.36 |
| homophones skipped | 0.68 | 0.48 |
| homophones correct | 0.77 | 0.60 |
| all other words | 0.73 | 0.50 |

`lexicon_validation/homophone_control.py` fits both homophone controls.
