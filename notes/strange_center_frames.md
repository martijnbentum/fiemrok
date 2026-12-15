# Strange center frames

Status: open. What the strange vectors are and where they occur is described
below (checks 1 and 2). Why HuBERT produces them is unknown.

## What is the case
HuBERT (huibert_nl1_checkpoint-200000, layer 9), the 144,026 word and 144,026
cross-boundary tokens of the full lexicon_validation run. For a small group of
tokens the center-frame vector barely resembles the mean-pooled vector of the
same token.

| | Word | Cross-boundary |
| --- | --- | --- |
| Cosine center vs mean vector below 0.3 | 2.30% | 3.40% |
| Cosine offset-0 query vs own index vector below 0.7 | 0.84% | 1.24% |

- The center-mean cosines are bimodal: a separate group, not a tail.
- The second row compares the same center frame embedded twice, with different
  context (2 s collar in the index, 2 s more in the frame-offset queries) and
  different batch padding. So for some tokens the strangeness depends on the
  context or padding.
- The tokens in the second row resemble each other: mean pairwise cosine about
  0.50, against 0.17-0.19 for other tokens.
- Frame selection is not the cause: the center indices were recomputed and
  agree (one token differs by one frame, not traced).

## Effect on the word effect
Refit without pairs in which either token has a center-mean cosine below 0.3:

| Pooling | All pairs | Without strange tokens |
| --- | --- | --- |
| Center | +0.0796 | +0.0747 (95% CI 0.0689-0.0802) |
| Mean | +0.0433 | +0.0435 |

Center pooling with thresholds 0.2 and 0.4 gives +0.0764 and +0.0745. About 6%
of the center effect is tied to these tokens; the effect remains.

## The vectors (check 1)
Raw, not normalised, center vectors of all tokens:

| | Strange | Others |
| --- | --- | --- |
| Median norm, word / cross-boundary | 7.66 / 7.66 | 14.05 / 13.83 |
| Pairwise cosine, word / cross-boundary | 0.988 / 0.987 | 0.17 / 0.20 |

- Strange frames carry nearly the same vector, with about half the normal norm.
  The average strange vectors of the two conditions have cosine 0.99996.
- Dimensions 472, 590 and 697 hold about 88% of the squared norm. Removing
  them does not restore the similarity to the mean vector.
- The norms have a nearly empty gap between about 9 and 12.5. Norm < 10 is a
  cleaner criterion than cosine < 0.3: 3,659 word (2.54%) and 5,463
  cross-boundary tokens (3.79%). The refit above used the cosine criterion and
  has not been repeated with the norm criterion.

## Where they occur (check 2)
Rate of strange tokens (cosine < 0.3):

| | Word | Cross-boundary |
| --- | --- | --- |
| All tokens | 2.3% | 3.4% |
| Nasal | 6.2% | 7.5% |
| Schwa | 5.1% | 5.5% |
| Full vowel | 1.3% | 1.4% |
| Phone boundary < 5 ms away | 4.3% | 5.1% |
| Phone boundary > 40 ms away | 0.2% | 0.6% |
| Level relative to token maximum, lowest decile | 5.2% | 5.4% |
| Level relative to token maximum, highest decile | 0.4% | 1.3% |

- Boundary distance, low level and nasals each keep their effect when
  standardised for the others.
- These factors raise the odds but do not determine the outcome (AUC 0.89 word,
  0.82 cross-boundary, cross-validated by speaker).

## To check
Checks 1 and 2 are done, see above.

3. Are neighbouring frames strange too, or only single frames?
4. Does the same frame change with context length or padding (batch 1, same
   window)?
5. Other layers, and wav2vec2 layer 6.
6. How to report it. Not decided. Proposal: keep the main analysis and give
   the refit as a sensitivity check, since the criterion was chosen after
   seeing the data.

## Scripts
On cheerilee, `/scratch/mbentum/audit_word_effect/`:
- `selfcos.py`: offset-0 query against the own index vector
- `outliers.py`: center-mean cosines and similarity within the group; writes
  `outliers.npz` (both cosines per token, in token_features row order)
- `outlier_refit.py`: word effect without the strange tokens
- `strange_raw.py`, `strange_extra2.py`: check 1
- `strange_annot.py`, `strange_where.py`, `strange_extra.py`,
  `strange_labels.py`: check 2; logs in `strange_*.log`
