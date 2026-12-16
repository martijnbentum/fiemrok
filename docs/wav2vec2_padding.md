# Padding in the stored wav2vec2 vectors

The wav2vec2 nl1 vectors of the 2026-12-09 rerun were extracted in batches
of 32 in selection order (to-vector 0.1.53). to-vector pads a batch to its
longest item, and a vector depends on that padding. wav2vec2 is much more
sensitive to it than HuBERT. From to-vector 0.1.54 items are batched by
length, which removes nearly all of the effect.

## Decision
The wav2vec2 results of the rerun are kept as they are. If wav2vec2 becomes
a main result, rerun its extraction and every step after it with sorted
batches, in a new workspace.

- Usable: averages and the word vs cross-boundary comparison. Precision@10
  is slightly underestimated.
- Not reliable: individual wav2vec2 tokens and neighbour lists, e.g. as
  examples or outliers.
- The word-effect, precision and joint models of the rerun use HuBERT only.

## Measurement, subset400, layer 6 (checked)
13 268 word and 13 268 cross-boundary items. "Old" = the stored vectors,
"sorted" = batch 32 by length, "unpadded" = one item at a time.

Cross-speaker precision@10; 95% CI of old minus unpadded from 1 000 type
resamples:

| | unpadded | old | difference | sorted |
|---|---|---|---|---|
| word, mean | 0.6181 | 0.6127 | -0.0054 [-0.0070, -0.0039] | 0.6180 |
| word, center | 0.5773 | 0.5713 | -0.0060 [-0.0072, -0.0048] | 0.5773 |
| cross-boundary, mean | 0.4615 | 0.4577 | -0.0038 [-0.0053, -0.0025] | 0.4615 |
| cross-boundary, center | 0.3886 | 0.3846 | -0.0039 [-0.0050, -0.0029] | 0.3886 |

- `is_word` in the cross-speaker precision model, unpadded vs old: mean
  +0.1433 [+0.1195, +0.1653] vs +0.1409; center +0.1838 [+0.1571, +0.2074]
  vs +0.1813.
- Top 10, old vs unpadded: 9.3 to 9.4 of 10 neighbours shared; all ten the
  same for 48 to 57% of queries; nearest neighbour the same for 91 to 93%.
  Sorted vs unpadded: 97 to 98% and at least 99.5%.
- Cosine old vs unpadded: median 0.999, minimum 0.54; below 0.99 for 4 to
  5% and below 0.95 for about 1% of tokens. For the word tokens below 0.95,
  precision@10 (all speakers) is 0.35 instead of 0.70 (mean) and 0.45
  instead of 0.69 (center).
- Unpadded queries against the old index, which is close to what the
  frame-offset steps do, score 0.001 to 0.002 below unpadded.

## Measurement, subset400, layer 9 (checked)
- Cosine old vs unpadded, word: median 0.998, minimum 0.51 (mean) and 0.47
  (center); below 0.99 for 12% and 15%, below 0.95 for 1.6% and 1.7%.
  Sorted vs unpadded: minimum 0.95 and 0.92, below 0.99 for 0.2%.
- Word effect `same_type_x_is_word`, unpadded vs old: mean +0.0182
  [+0.0111, +0.0262] vs +0.0176; center +0.0289 [+0.0172, +0.0394] vs
  +0.0279.
- `is_word` of the similarity model (baseline difference), center: +0.0031 [+0.0007, +0.0056]
  unpadded vs +0.0065 old, outside the interval.
- Largest change in a similarity-model term: 0.0047 old, 0.0001 sorted.

## Not measured
Layers 3 and 12, the frame-offset curves, and the full data set. With 4 646
types instead of 428, individual neighbour lists may change more (inferred).

Scripts, vectors and logs: `mistmane:/scratch/mbentum/audit_sorted_gpu/`
(layer 9) and its `layer6/` folder (`neigh.py`, `neigh.log`).

## HuBERT, subset400, layer 9 (checked)

Why padding can matter at all:

- Both checkpoints use `feat_extract_norm: group`: the first conv layer
  normalises each channel over the whole padded time axis, so an item's
  vector can depend on the longest item in its batch (inferred, not
  isolated). The attention mask is passed, so normalisation of the input
  and attention ignore the padding.
- Batches followed selection order, and word keys are sorted by label, so
  a batch of 32 is roughly the 31 tokens of one type: same-type tokens
  share their distortion.

All 26 536 items re-extracted unpadded (batch 1). A replica of the
production batching reproduces the stored vectors exactly, so the
comparison isolates padding.

- Cosine old vs unpadded: median 0.99997, minimum 0.945 (mean pooling) and
  0.081 (center); 1 mean and 16 center vectors below 0.95.
- Word effect of the archived similarity model
  ([archived_word_effect_models.md](archived_word_effect_models.md)),
  old vs unpadded: mean +0.0740 vs +0.0742, center +0.0885 vs +0.0887;
  every length-group term within 0.001. Mean same-type cosine within
  0.0002.
- Sorted batch 32 vs unpadded: minimum cosine 0.998 (mean) and 0.999
  (center) at checkpoint 200 000, 0.998 and 0.994 at step 1; word-effect
  terms within 0.0002.
- Speed on a V100: batch 1 about 35 items/s, sorted batch 32 about 74.

Scripts and logs: `mistmane:/scratch/mbentum/audit_padding/`
(`ckpt_extract.py`, `ckpt_compare.py`, `ckpt_compare_200000.log`,
`ckpt_compare_1.log`).
