# Archived: reading the word-effect models

> **Archived.** Guide to the pair similarity and per-query precision
> models, whose code is deleted (tag `word-effect-pair-model`).

A plain guide to the two model families behind the word effect and how to
read their numbers. The definitions and decisions are in
[word_effect.md](word_effect.md). Numbers are HuBERT layer 9, mean pooling,
unless stated otherwise.

All numbers come from the run of 2026-12-09 (4,646 word types and 4,646
cross-boundary types, 31 tokens each), unless stated otherwise.

## What each model asks

**Similarity model** (`word_effect.py`): how alike are two tokens? The
cosine between two pooled HuBERT vectors is split into additive parts:

```
similarity = baseline for two unrelated tokens
           + gain if they are the same phone string
           + extra gain if that string is a word      <- word effect
           + extra if the same speaker said both (less for words)
           + small extras for channel and context
           - penalty the further apart their phones are (unrelated pairs only)
```

Each coefficient is the cosine a part adds, everything else equal. The
two same-string parts are fitted per length group (2-3, 4-5, 6-7, 8+
phones) and averaged with the same weights for both datasets, so both are
compared at the same length mix. The model is a linear regression (ordinary
least squares) on about 800k token pairs sampled on predictors only.

**Retrieval model** (`precision_model.py`, `joint_retrieval.py`): how often
is a token found among its 10 nearest neighbours? Per query token, the share
of same-type tokens among its 10 nearest neighbours (skipping its own
speaker) is split into parts:

```
precision@10 = baseline (cross-boundary query, conversation, male, 30-49)
             + extra if the query is a word           <- word effect
             + recording type, speaker age and gender, length,
               speech rate, type spread
```

Each coefficient is a change in that share: 0.1 is one extra correct
neighbour out of 10. The plain difference between the two mean scores is
the word advantage; it can include confounds such as recording type and
length, which the word effect holds constant. Also a linear regression, on about 288k queries.

Confidence intervals in both come from resampling word types.

## Worked example

Similarity, two tokens from different speakers:

| pair | similarity |
|---|---|
| unrelated | about 0.44 |
| same cross-boundary string (/ə b/ twice) | 0.44 + 0.24 = 0.68 |
| same word (*boom* twice) | 0.44 + 0.24 + 0.04 = 0.72 |

Retrieval: a cross-boundary query has on average 5.7 correct neighbours in
its top 10; an otherwise identical word query about 5.7 + 1.3 = 7.0.

## Why the word effect is small in one and large in the other

Similarity is how close two tokens are; retrieval is a ranking against
more than 100,000 competitors, many just slightly further away. A small
consistent push (+0.04 cosine) moves same-word tokens above many of them,
so it becomes a large retrieval difference (+0.13). Both are correct and
answer different questions.

## Main findings

1. The word effect exists in both models and is robust: it survives
   removing the speaker shortcut and searching both datasets together
   (retrieval +0.119 instead of +0.128).
2. Most of the similarity between tokens of a type comes from the shared
   phone string, more so for long items under mean pooling: the same-string
   gain rises from 0.14 (2-3 phones) to 0.28 (8+ phones), consistent with
   averaging over more frames. This is shared by words and non-words, so it
   is not part of the word effect.
3. The word effect is modest in cosine terms: +0.043 (mean pooling) and
   +0.080 (center pooling) for tokens from different speakers. Under mean
   pooling it varies little with length (0.038 to 0.050). A model without
   length groups gives a higher value (+0.058); the Checks section of
   [word_effect.md](word_effect.md) explains why.
4. Center pooling (one frame) separates short words best (+0.109 for 2-3
   phones, against +0.062 for 8+); mean pooling gains most in retrieval
   for long words (+0.196 for 8+ phones).
5. A shared speaker makes same-type tokens more alike, more so for
   cross-boundary strings than for words (+0.063 vs +0.049, mean pooling),
   so for same-speaker pairs the word effect is smaller: +0.030.
6. In retrieval, recording conditions matter at least as much as word
   status: broadcast news (+0.21) and read speech (+0.18) are well above
   conversation, and speakers under 30 are about 0.03 harder to retrieve.
7. Acoustics alone show little of the effect. In units of the spread of
   unrelated pairs, the word effect is +0.52 for HuBERT (+0.82 with center
   pooling) and +0.09 for MFCC-DTW.

## Keep in mind

- The confidence intervals treat word types as independent; they are
  probably somewhat too narrow because speakers recur. Estimates are not
  affected.
- Cosine similarity ignores vector magnitude (SVS stores L2-normalised
  vectors). A check on the raw vectors of an earlier selection found that
  magnitude mostly tracks length (mean pooling) and adds no word
  information: with Euclidean distance the standardised word effect is
  smaller (mean) or the same (center).
