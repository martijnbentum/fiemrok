# Reading the word-effect models

A plain guide to the two model families behind the word effect and how to
read their numbers. The definitions and decisions are in
[word_effect.md](word_effect.md). Numbers are HuBERT layer 9, mean pooling,
unless stated otherwise.

Similarity numbers come from the model with length groups and the
speaker-by-dataset term (commit 477aa9b, results of 2026-11-20).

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
phones) and averaged with the same weights for both datasets, so words are
not credited for being longer on average. The model is a linear regression (ordinary least squares) on about 800k token
pairs sampled on predictors only.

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
neighbour out of 10. Also a linear regression, on about 343k queries.

Confidence intervals in both come from resampling word types.

## Worked example

Similarity, two tokens from different speakers:

| pair | similarity |
|---|---|
| unrelated | about 0.43 |
| same cross-boundary string (/ə b/ twice) | 0.43 + 0.22 = 0.65 |
| same word (*boom* twice) | 0.43 + 0.22 + 0.03 = 0.68 |

Retrieval: a cross-boundary query has about 4 correct neighbours in its top
10; an otherwise identical word query about 4 + 1.7 = 5.7.

## Why the word effect is small in one and large in the other

Similarity is how close two tokens are; retrieval is a ranking against
hundreds of thousands of competitors, many just slightly further away. A
small consistent push (+0.03 cosine) moves same-word tokens above many of
them, so it becomes a large retrieval difference (+0.17). Both are correct
and answer different questions.

## Main findings

1. The word effect exists in both models and is robust: it survives
   removing the speaker shortcut, equal index sizes and searching both
   datasets together (retrieval +0.164 instead of +0.174).
2. Most of the similarity between tokens of a type comes from the shared
   phone string, more so for long items under mean pooling: the same-string
   gain rises from 0.13 (2-3 phones) to 0.28 (8+ phones), consistent with
   averaging over more frames. This is shared by words and non-words, so it
   is not part of the word effect.
3. The word effect is modest in cosine terms: +0.031 (mean pooling) and
   +0.048 (center pooling) for tokens from different speakers. Under mean
   pooling it is about constant over length (0.025 to 0.037); a model
   without length groups overstates it (+0.052) because words are longer.
4. Center pooling (one frame) separates short words best (+0.089 for 2-3
   phones, falling to +0.029 for 8+); mean pooling gains most in retrieval
   for long words.
5. A shared speaker makes same-type tokens more alike, more so for
   cross-boundary strings than for words (+0.068 vs +0.048, mean pooling),
   so for same-speaker pairs the word effect is only about +0.01.
6. In retrieval, recording conditions matter as much as word status:
   broadcast news and read speech are about +0.25 above conversation, and
   speakers under 30 are about 0.04 harder to retrieve.

## Keep in mind

- The confidence intervals treat word types as independent; they are
  probably somewhat too narrow because speakers recur. Estimates are not
  affected.
- Cosine similarity ignores vector magnitude (SVS stores L2-normalised
  vectors). A check on the raw vectors found that magnitude mostly tracks
  length (mean pooling) and adds no word information: with Euclidean
  distance the standardised word effect is smaller (mean) or the same
  (center).
