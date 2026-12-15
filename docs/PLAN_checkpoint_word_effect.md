# Word effect over HuBERT training checkpoints

> **Status: implemented, not yet run.** Tags: *(checked)* = verified against
> code or the remote workspace; *(inferred)* = expected, not verified.

## Goal

Measure how the word effect (docs/word_effect.md) in similarity and in
precision@10 (`precision_model.py`) develops over
pretraining of HuBERT nl1: for each of the 54 checkpoints in
`decomposition.experiment.CHECKPOINT_STEPS`, pool layer 9 vectors of the
same word and cross-boundary tokens, fit the same models with the same
pair samples and the same type resamples, and summarise the estimates as
curves over log training step.

## Decisions (owner)

- HuBERT nl1 only; the 54 steps of `CHECKPOINT_STEPS` (1 ... 90 000, then
  100 000 ... 200 000 every 10 000). wav2vec2 later; names and paths carry
  the model so it can be added without changes.
- Layer 9; center and mean pooling; 2000 ms collar per side, as the
  current embeddings.
- Same selection, material store and fixed pair samples as the completed
  rerun (store release 2026-12-08, run folder
  `maintenance/run_20261209`).
- No echoframe store of frame matrices: frames are pooled in memory.
- Kept per checkpoint: pooled vectors (float32), neighbour results in
  today's format (top 30 + same-type ranks, GPU search in the same job),
  cosines of the fixed pair samples, model summaries with all bootstrap
  estimates. Kept once: selection keys, token features, pair samples, the
  type bootstrap resamples.
- Per checkpoint: the similarity model on cosine (as
  `run_word_effect_model`) and the precision@10 model (as
  `run_precision_model`); similarity also in SD units of random
  different-type pairs (as `mfcc_baseline._fit_all`).
- Over training: A (per-checkpoint fits, a smooth curve of the estimates
  against log step, same type resamples in every checkpoint) and D
  (parametric learning curve: logistic in log step, onset and midpoint).
  The kept data must allow B (stacked pairs, checkpoint × term
  interactions) and C (mixed model with type and pair effects) later
  without GPU work.
- Orchestration: the existing `run_pipeline` driver, queue and reset with
  a new step graph. Any idle GPU may be used.
- Checkpoint 200 000 is the rerun's model and serves as consistency check.

## Inputs (all exist, read only)

`W = /vol/mlusers/mbentum/fiemrok/lexicon_validation` *(checked)*:

| input | content |
|---|---|
| `word_keys.pkl`, `cross_boundary_marker_keys.pkl` | ordered selections, 144 026 tokens each (4 646 types × 31) |
| `cgn_abefghijklno_nl/` | material store (opened read-only) |
| `token_features/{c}.npz` | per-token features |
| `factor_models/pairs_{c}.npz` | pair samples: word 599 994 pairs (6 strata), cross-boundary 500 000 (homophone stratum empty) |
| `neighbours/{c}/token_mapping.npz` | shared type mapping |
| `svs_data/hubert_{c}_4646_9_{p}.json` | vector metadata of the 200 000 index (labels, echoframe keys, order) |
| `svs_data/hubert_{c}_4646_9_{p}.npy` | 200 000 vectors, float64, L2-normalised (consistency check only) |
| `neighbours/{c}/hubert/layer09_{p}.h5`, `factor_models/word_effect_hubert_layer09_{p}*.json`, `factor_models/precision_hubert_layer09_{p}.json` | 200 000 results (consistency check only; resolved with the `lv_locations` path functions and root W) |

`{c}` is `word` or `cross_boundary`, `{p}` is `mean` or `center`.

Checkpoints: `/vol/mlusers/mbentum/speech_training/models/pretrained/
huibert_the_first/second_iteration/checkpoint_<epoch>_<step>`, exactly one
directory per step for all 54 steps *(checked)*; each holds `config.json`
and `pytorch_model.bin` (no `preprocessor_config.json`, so to_vector uses
its fallback feature extractor with `do_normalize=True,
return_attention_mask=True`) *(checked for 200 000; inferred for the
others, which decomposition already loads with to_vector)*.

## How the current vectors were made (the new path must match)

*(checked in code)*

1. `pipeline.build_embeddings` → `embeddings.compute_embeddings` →
   `echoframe.batch_segment_features.compute_embeddings_batch(items,
   layers, model_name, store, collar=2000, gpu=True, batch_size=32)`,
   with `keys, items = token_features.load_selected_items(condition, cgn,
   W)` in selection order.
2. Per item `_, _, collared_start, collared_end = segment_times(segment,
   2000)`: `max(0, start − 2 s)` to `min(end + 2 s, audio duration)`;
   the file is `segment.audio.filename`.
3. `to_vector.iter_filename_batch_to_vector(filenames, starts=collared
   starts, ends=collared ends, model=<checkpoint path>, gpu=True,
   batch_size=32)` runs the model in a child process, batches of 32 in
   input order, padded per batch.
4. `indices = get_selected_frame_indices(output, segment, 2000, (9,))`
   (the layers argument is a sequence; it reads `layers[0]`) keeps the
   frames fully inside the segment (`percentage_overlap=100`, frame
   start = collared start); the stored matrix is
   `output.hidden_states[9][0, indices, :]` (float32).
5. `vector_indices.load_speech_vectors` → echoframe `_read_frame`: mean =
   `frames.mean(axis=0)` (float32) cast to float64; center =
   `frames[len(frames) // 2]`.
6. `svs.VectorIndex` L2-normalises rows in float64 and saves them.

Batch composition matters slightly. The feature extractor pads each batch
and returns an attention mask (see Checkpoints above), so each item is
normalised over its own length and padded frames are masked in attention;
the group norm of HuBERT's first conv layer still normalises over the
padded time axis, so an item's embedding depends on the longest item in
its batch *(mechanism inferred)*. Measured on the subset400 workspace
(HuBERT layer 9, all 26 536 items re-extracted unpadded with
`batch_size=1`; `handoff_embedding_batch_size.md` in this repo and
`to-vector/handoff_padding_attention_mask.md`) *(checked by that audit)*:
per-token cosine stored vs unpadded median 0.99997, minimum 0.945 (mean)
and 0.081 (center, 16 vectors below 0.95); word effect +0.0740 vs +0.0742 (mean) and +0.0885 vs
+0.0887 (center); every term within 0.001. In the rerun all 144 026
segments of each dataset were missing at the start and were computed in
one run (`missing segments: 144026`, `found segments: 0`, `embeddings
computed for 144026 segments` in both HuBERT logs) *(checked)*, so their
batches were exactly the selection order in groups of 32. to-vector now
batches longest first (see Batch size at the end), so the new path does
not reproduce these batches; the rerun's selection-order vectors are the
reference, compared with the tolerances of the consistency check.

## Code

New code is marked **new**; everything else is reused unchanged.

### `model_paths.py` (fix)

`get_pretrained_hubert_model_path` and `get_pretrained_wav2vec2_model_path`
match `f'_{checkpoint}' in c.name`, a substring test: step 1 matches
almost every directory. Replace with an exact match on the last
underscore-separated part, as `decomposition.locations.checkpoint_path`
does, raising when not exactly one directory matches. Callers
(`embeddings.create_store`, 200 000) keep working.

### `lv_locations.py` (new functions)

- `checkpoint_root(model, workspace)` → `W/checkpoints/{model}`.
- `checkpoint_dir(model, step, workspace)` →
  `W/checkpoints/{model}/step_{step:06d}`. Each checkpoint directory
  mirrors the workspace layout for results only: `svs_data/`,
  `neighbours/{c}/{model}/`, `factor_models/`. The existing path functions
  (`neighbour_results_path`, `word_effect_path`, `precision_model_path`)
  are called with this directory as their root.
- `resamples_path(model, workspace)` →
  `W/checkpoints/{model}/type_resamples.npz`.
- `training_curves_dir(model, workspace)` →
  `W/checkpoints/{model}/over_training/`.

### `lexicon_validation/checkpoints/` (new)

Everything that only this analysis uses: `vectors.py`, `models.py`,
`consistency.py`, `curves.py` and `steps.py`. The package imports from the
main modules; they never import from it.

### `checkpoints/vectors.py`, `models.py` and `consistency.py` (new)

`models.py` holds `type_resamples`, `prepare`, `pair_cosines` and
`fit_checkpoint`; `consistency.py` holds `check_consistency`; the rest is
in `vectors.py`.

- `CHECKPOINT_STEPS`: the 54 steps, copied from
  `decomposition.experiment.CHECKPOINT_STEPS` (fiemrok does not import
  decomposition).
- `ARCHITECTURES = {'hubert': 'hubert'}` (w2v added later).
- `pool_frames(output, segment, layer=9, collar=2000)`: `indices =
  get_selected_frame_indices(output, segment, collar, (layer,))`;
  `frames = output.hidden_states[layer][0, indices, :]`; returns `mean` =
  `frames.mean(axis=0)` and `center` = `frames[len(frames) // 2]`, both
  float32 (the same float32 values echoframe computes before its cast to
  float64).
- `pool_vectors(items, model_path, layer=9, collar=2000, batch_size=32,
  gpu=True)`: per item `_, _, start, end = segment_times(item, collar)`
  and `item.audio.filename`; then
  `to_vector.iter_filename_batch_to_vector(filenames, starts=starts,
  ends=ends, model=str(model_path), gpu=gpu, batch_size=batch_size)`
  (child process, as echoframe on GPU). to-vector batches longest first
  and yields `(index, output)` pairs in batch order: `for index, output
  in outputs: mean[index], center[index] = pool_frames(output,
  items[index], ...)` into two preallocated float32 arrays (n, 768), so
  rows stay in selection order (the order of the 200 000 reference
  metadata that `save_vectors` copies); a count check after the loop
  (every index once). The center row is copied into the array, not kept
  as a view of the frame matrix, so the matrices are freed. Returns
  `{'mean': (n, 768), 'center': (n, 768)}` float32 raw pooled vectors.
  Test: a stub iterator yields pairs out of order; each row must hold its
  own item's pooled frames.
- `save_vectors(vectors, name, svs_dir, reference_dir)`:
  creates `svs_dir` (`mkdir(parents=True, exist_ok=True)`), then
  writes `{svs_dir}/hubert_{c}_4646_9_{p}.npy` as **float32,
  L2-normalised** (normalised in float64, then cast) and
  `hubert_{c}_4646_9_{p}_norms.npy` (float32 norms of the raw pooled
  rows; raw vectors are recoverable up to float32 rounding). Metadata:
  `VectorMetadatas.load_json(reference_dir / f'{name}.json')` gives the 200 000 items;
  a **new** `VectorMetadatas(loaded.metadatas, name, str(svs_dir))` is
  built (the path is fixed at construction, so changing `directory` on
  the loaded object would keep the reference path) and saved with
  `save_json()` to `{svs_dir}/{name}.json`. The name stays
  `hubert_{c}_4646_9_{p}`, which `parse_index_name` and
  `write_neighbours` require. The `.npy` files are written with
  `np.save` to an open handle of a temporary file `.{name}.{random}`
  (a handle, so numpy adds no `.npy` suffix) and renamed.
- `export_neighbours(model, condition, pooling, results, workspace,
  gpu=True)`:
  `index = svs.VectorIndex.load(str(svs_dir), name)` (normalises again,
  float64; metadata directory = the checkpoint `svs_data/`), then
  `neighbour_computation.write_neighbours(index, filename, mapping_path,
  selected_keys, top_k=30, batch_size=512, model='hubert',
  condition=condition, workspace=workspace, gpu=gpu)` with `filename =
  lv_locations.neighbour_results_path('hubert', condition, 9, pooling,
  results)`, `mapping_path =
  lv_locations.neighbour_mapping_path(condition, workspace)` (exists;
  `_create_mapping` only loads and checks it) and `selected_keys` from
  `selection_path(condition, workspace)`. The file records `workspace`
  = W (so `Result.features` and `Result.items` read the shared tables)
  and `index_directory` = the checkpoint `svs_data/` (so
  `Result.vectors` reads this checkpoint's vectors).
- `build_checkpoint(model, step, workspace)`: the GPU job. Resolves the
  checkpoint path (`model_paths`, exact match) and prints it with the GPU
  name to the step log; opens the material store read-only; for each
  condition: `keys, items = load_selected_items(condition, cgn,
  workspace)` → `pool_vectors` → `save_vectors` for both poolings; then
  the four `export_neighbours` calls. The extraction child process has
  exited before `GpuScorer` loads the candidates.
- `type_resamples(n_types, n_bootstrap, seed=0)`: draws exactly as
  `word_effect._resample_weights` does now: one `default_rng(seed)`; per
  bootstrap, per dataset in `CONDITIONS` order,
  `generator.integers(n_types[c], size=n_types[c])`. Type ids are the
  sorted-label ids `np.unique(features['label'], return_inverse=True)[1]`
  of each dataset's token features, the ids `word_effect` and
  `precision_model` use now (not the first-occurrence ids of
  `token_mapping.npz`). Returns the drawn type ids (`uint16`, shape (200,
  4 646) per dataset). `prepare` saves them with `seed`, `n_bootstrap`,
  `n_types` and the label fingerprint of each dataset. With `n_types`
  4 646 for both datasets (every type occurs among the kept pair queries
  *(checked)*) this reproduces the draws of the rerun's similarity-model fits.
- `pair_cosines(model, step, workspace)`: for both conditions and
  poolings, `fm.cosine(vectors, queries, others)` over **all** pairs of
  `pairs_{c}.npz` (all strata, so homophone and close-phone contrasts stay
  possible); saves `factor_models/pair_cosines.npz` in the checkpoint
  directory: float32 arrays `{c}_{p}` (599 994 values for word, 500 000
  for cross-boundary, in pair-sample order) and the sha256 of each pairs
  file. The model fits compute their own float64 cosines as now
  (`load_dataset_pairs`); the saved float32 arrays serve B and C. A later
  stacked model reproduces the main model only after dropping the
  `close_phones` and `homophone` strata, as `load_dataset_pairs` does
  (`joint_design` does not).
- `fit_checkpoint(model, step, workspace)`: the CPU job: `pair_cosines`,
  then for both poolings `word_effect.run_word_effect_model('hubert', 9,
  p, checks=CHECKS, workspace=W, results=dir, resamples=R,
  keep_samples=True)` and `precision_model.run_precision_model('hubert',
  9, p, workspace=W, results=dir, resamples=R, keep_samples=True)`, with
  `R` loaded from `type_resamples.npz`.
- `check_consistency(model, workspace)`: see Consistency check.
- `prepare(model, workspace)`: see Step graph.

### `word_effect.py` (changes)

- `load_dataset_pairs(condition, model, layer, pooling, workspace,
  results=None)`: neighbour results from `results` (default
  `workspace`); pairs and features from `workspace`.
- `run_word_effect_model(..., results=None, resamples=None,
  keep_samples=False)`: `if results is None: results = workspace`;
  `load_dataset_pairs(condition, model, layer, pooling, workspace,
  results)` for both datasets; `fit_word_effect(fitted, similarity,
  groups, n_bootstrap, seed, weights, resamples=resamples,
  keep_samples=keep_samples)` for the main model and every check;
  summaries written to `word_effect_path(model, layer, pooling, results,
  check)`. The rerun's call (`workspace` only) behaves as now.
- `fit_word_effect(..., resamples=None, keep_samples=False)`: bootstrap
  weights per dataset from `resamples`, `np.bincount(ids[b],
  minlength=n_types)[query_types]`, when given; otherwise drawn from
  `seed` as now. With `keep_samples` the summary gets `samples` (term →
  200 values in bootstrap order, derived terms included).
- Every similarity-model summary gets `random_sd`: the SD of the similarity
  over the `different_word` stratum of both datasets (the pairs
  `mfcc_baseline` scales by; mfcc_baseline first drops pairs without
  MFCCs, so its stored HuBERT scale can differ slightly from this one).
  SD-unit coefficients are the cosine coefficients divided by
  `random_sd`: OLS is linear in the outcome and the scale is fixed, so
  this equals refitting on `similarity / random_sd` with the same
  resamples (estimates, CIs and samples; R² unchanged). No second fit.

### `precision_model.py` (changes)

- `load_queries(condition, model, layer, pooling, workspace,
  results=None)`; `run_precision_model(..., results=None,
  resamples=None, keep_samples=False)` writes to
  `precision_model_path(model, layer, pooling, results)` (default
  `workspace`), so checkpoint runs never write into the rerun's files.
  Inside it: `if results is None: results = workspace`; `parts =
  [load_queries(c, model, layer, pooling, workspace, results) for c in
  we.CONDITIONS]` (the module's existing name); the `OUTCOMES` loop calls `fit_precision(parts, outcome
  == 'cross_speaker', n_bootstrap, seed, resamples=resamples,
  keep_samples=keep_samples)`; `word_effect_by_length(parts,
  n_bootstrap, seed, resamples=resamples, keep_samples=keep_samples)`.
- `_fit(..., resamples=None, keep_samples=False)`: `_fit` already builds
  per-dataset groups `(mask, query_types)` over the kept rows; with
  `resamples` the weights are `weights[mask] = np.bincount(ids[c][b],
  minlength=n_types[c])[query_types]` per dataset `c`, so rows dropped
  for NaN precision do not change the draws. `fit_precision(...,
  resamples=None, keep_samples=False)` passes both through, so
  `cross_speaker` and `all` carry `samples`. `word_effect_by_length(parts,
  n_bootstrap, seed, resamples=None, keep_samples=False)` passes both to
  its `fit_precision` calls and keeps, per length group, `n`,
  `mean_precision`, `is_word` and, with `keep_samples`,
  `is_word_samples` (200 values); `run_precision_model` passes both to
  it.
- `index_size_control` unchanged. With 4 646 types in both datasets it
  keeps every word type, so its 20 subsets all refit the main
  cross-speaker model *(checked in code; data checked)*; it is kept for
  format parity and is not analysed over training.
- Precision is a rank measure, so it is not rescaled.

### `checkpoints/curves.py` (new)

`collect(model, pooling, workspace)`, `smoothing_lambda(x, y)`,
`analysis_a(...)`, `analysis_d(...)`, `plot_curves(...)`, `run(model,
workspace)`; see Analyses.

### `checkpoints/steps.py` (new)

`build_steps()` for `run_pipeline` (see Step graph), using the `Step`
class and helpers (`check_loadable`, `check_hdf5`, `selected_keys`,
`selection_fingerprint`) from `pipeline_steps`.

### `run_pipeline.py` (small changes)

- CLI `init` gains `--steps` (passed to `init(steps=...)`, already a
  parameter). Without it `init` selects the rerun graph, whose `samples`
  step declares the material store and both selections as outputs that
  are deleted before it runs, so the checkpoint run must always be
  initialised with `--steps
  lexicon_validation.checkpoints.steps:build_steps`.
- `PACKAGES` adds `to-vector`, `speech-vector-search`, `torch`,
  `transformers` (recorded in `run.json`).

## Output layout

```text
W/checkpoints/hubert/
  type_resamples.npz             seed, n_bootstrap, n_types, label
                                 fingerprints, drawn type ids per dataset
  consistency_200000.json        result of the consistency check
  step_000001/ ... step_200000/  one per checkpoint:
    svs_data/hubert_{c}_4646_9_{p}.npy, .json, _norms.npy
    neighbours/{c}/hubert/layer09_{p}.h5
    factor_models/pair_cosines.npz
    factor_models/word_effect_hubert_layer09_{p}[_{check}].json
    factor_models/precision_hubert_layer09_{p}.json
  over_training/
    estimates_{p}.npz            stacked estimates and samples
    curves_a_{p}.json            A
    learning_curves_d_{p}.json   D
    figures (png, pdf)
```

The checkpoint is identified by its directory; host, GPU and checkpoint
path are in the step log of the run folder.

## Step graph

Run folder `maintenance/run_checkpoints_{date}`, created with

```bash
W=/vol/mlusers/mbentum/fiemrok/lexicon_validation
python -m lexicon_validation.run_pipeline init RUN_DIR \
    --store "$W/cgn_abefghijklno_nl" \
    --steps lexicon_validation.checkpoints.steps:build_steps
```

`--store` is the material store: it has no manifest, so `run.json`
records its sha256 and `release: null`; the store came from release
2026-12-08 (`run_20261209/run.json`). Step ids use the model and the
zero-padded step, e.g. `vectors:hubert:000200`, so the queue claims in
step order. `S` below is every step of `CHECKPOINT_STEPS` except
200 000.

| id | call | needs | writes | resource |
|---|---|---|---|---|
| `prepare:hubert` | `checkpoints.models.prepare('hubert', W)`: checks the inputs exist, the selections give 4 646 types × 31 and the pairs files load; writes the resamples | - | `type_resamples.npz` | light |
| `vectors:hubert:200000` | `build_checkpoint('hubert', 200000, W)` | `prepare:hubert` | 12 vector files, 4 neighbour files | gpu |
| `models:hubert:200000` | `fit_checkpoint('hubert', 200000, W)` | `vectors:hubert:200000` | `pair_cosines.npz`, 8 similarity-model JSON, 2 precision JSON | heavy |
| `consistency:hubert` | `check_consistency('hubert', W)` | `models:hubert:200000` | `consistency_200000.json`; raises outside tolerance | light |
| `vectors:hubert:{s:06d}`, s in S (53) | `build_checkpoint('hubert', s, W)` | `consistency:hubert` | as above | gpu |
| `models:hubert:{s:06d}`, s in S (53) | `fit_checkpoint('hubert', s, W)` | `vectors:hubert:{s:06d}` | as above | heavy |
| `curves:hubert` | `checkpoints.curves.run('hubert', W)` | `models:hubert:{s:06d}` for all 54 steps | `over_training/` | light |

`build_steps` writes every `needs` entry as a full id (the driver looks
them up verbatim). The 53 GPU jobs wait for the consistency check, so a
pooling error costs one checkpoint, not 120 GPU-hours. `reset` keeps completed
steps, so after a fix that changes the 200 000 vectors or models, start a
new run folder; its steps replace the earlier outputs.

## Completion checks

Run in the step's own process, as now:

- prepare: `type_resamples.npz` loads; ids have shape (200, 4 646) per
  dataset, values below 4 646.
- vectors: per condition and pooling the `.npy` is float32, shape
  (144 026, 768), all finite, row norms within 1e-5 of 1; `_norms.npy`
  has 144 026 finite positive values; the `.json` loads and has the
  reference's label sequence; each neighbour file passes `check_hdf5`
  (selection fingerprint) and opens as a `Result` with `len(result) ==
  144 026`.
- models: `pair_cosines.npz` has the four arrays with the pair counts of
  the samples; the 8 similarity-model JSON files parse and carry `samples` and
  `random_sd`; the 2 precision JSON files parse and carry `samples` under
  `cross_speaker` and `all` and `is_word_samples` per length group.
- consistency: tolerances below.
- curves: the JSON and npz files load; the stacked arrays have 54 steps.

Outputs of an incomplete step are deleted before it reruns
(`remove_outputs`); the shared inputs are never outputs.

## Analyses

### Series

A series is one estimate per checkpoint, keyed by
`(source, fit, term, unit)`, for both poolings (mean main, center
check):

| source | fit | terms |
|---|---|---|
| similarity model (key `word_effect`) | `main`, `interacted`, `distance_all_pairs` | `same_type` (gain for the same cross-boundary string), `same_type_words` (gain for the same word), `same_type_x_is_word` (word effect), `word_effect_same_speaker`, the four per-length `same_type_x_is_word_{2_3,4_5,6_7,8plus}` |
| similarity model (key `word_effect`) | `no_length_groups` | `same_type`, `same_type_words`, `same_type_x_is_word`, `word_effect_same_speaker` (no per-length terms) |
| precision | `cross_speaker` (main), `all` | `coefficients.is_word` |
| precision | `by_length` | `is_word` per group `2-3`, `4-5`, `6-7`, `8+` |

Units: similarity-model series in SD units (main, because cosine scale
changes over training) and in cosine units; the same-type gain in SD units
is the same-type separation (`docs/word_effect.md`); precision series in
precision units. `estimates_{p}.npz` stores, per series key,
`estimate` (54) and `samples` (54 × 200, column b = bootstrap draw b at
every step), and once `random_sd` (54, similarity model only; the SD-unit
series are the cosine series divided by it). Next to the cross-speaker
precision series, `collect` stores per checkpoint and dataset the
distribution of `n_scored` (counts for 0 to 10, from
`precision_model.precision` on the saved neighbours), since the scored
neighbours per query and the queries kept (`n_scored > 0`) can change
over training; it is plotted with the precision curves. `collect` also
stores the mean cross-speaker precision@10 per dataset
(`mean_precision_{c}`), plotted next to the word effect. The difference
between the two means is the word advantage, without covariates.

Figures: `cosine_similarity_{p}` and `precision_{p}` per pooling, and
`similarity_and_precision` with both poolings together (mean solid, center
dashed), which shows steps 100 to 100 000 on a log axis. That range was
chosen after seeing the curves; the smoothing uses all checkpoints. Similarity is in SD units of random pairs. Where the word
effect is drawn next to the scores it has its own axis on the right, three
times finer, with zero at the same height.

### Per checkpoint

Estimate and 95% percentile CI from 200 type resamples
(`type_resamples.npz`, the same draws at every step). The bootstrap
covers type sampling only: pairs and tokens are fixed and there is one
training run, so it says nothing about run-to-run training variation.

### A: smooth curve over log step

- `x = log10(step)` (0 to 5.3), 54 points.
- Smoother: cubic smoothing spline
  `make_smoothing_spline(x, y, lam=lam)`. `smoothing_lambda(x, y)`
  chooses `lam` per series on the point estimates by GCV over a log grid
  (1e-6 to 1e2, 60 values). The smoother is linear in `y`, so for each
  candidate the 54 × 54 smoother matrix `H` is built once, by smoothing
  the identity matrix in one call (`make_smoothing_spline(x, np.eye(54),
  lam=lam, axis=0)`), and reused for every series;
  `GCV = n · RSS / (n − trace(H))²`. The chosen `lam` is fixed
  for all 200 replicate series `y_b = (θ̂_{s,b})_s` of that series, so
  replicate curves are draws of one linear smoother.
- Reported per series: the smoothed curve on 200 grid points with
  pointwise 95% bands; per checkpoint the difference to 200 000 and to
  the previous checkpoint with paired CIs (`θ̂_{s,b} − θ̂_{t,b}`, same b);
  the step of the smoothed maximum (replicate distribution); the first
  step where the smoothed lower band exceeds 0; for the main fit the
  scale-free ratio `same_type_x_is_word / same_type_words` at steps where
  the denominator's CI excludes 0.

### D: learning curve

- Model per series: `θ(x) = a + b / (1 + exp(−(x − m) / w))`, `w > 0`.
  `m` is the midpoint (log10 step); onset `x10 = m − w ln 9` and `x90 =
  m + w ln 9` (10% and 90% of the change `b`); reported as steps
  `10**x`.
- Fit by `scipy.optimize.curve_fit` on the 54 point estimates
  (unweighted); bounds `w` in [0.02, 5], `m` in [−1, 6.3], `a` and `b`
  free. Each series (point or replicate) is first rescaled to
  `z = (y − y_1) / (max(y) − min(y))`; the fit and the timing validity
  rules use `z`; `a`, `b` and the RMSE are then restored to the series'
  own units, per replicate with that replicate's range. On raw values
  the optimiser's absolute gradient tolerance can stop it too early. A
  constant series is not fitted: `b = 0`, no timing.
- Three starts, all with `a = 0`, `b = z_200000`: `(m, w)` =
  `(median(x), 0.5)`, `(x.min() + 0.15, 0.1)` and `(x.max() − 0.15, 0.1)`.
  The converged fit with the smallest RSS is kept; a fit has failed when
  no start converges. One start misses some abrupt changes in the first
  steps.
- Replicates: refit to each of the 200 replicate series; results are
  stored by bootstrap id b, with failed fits as NaN and counted.
- Identification, applied to the point fit and to every replicate fit:
  a fit's timing is valid when (1) the optimiser succeeded; (2) no
  parameter is at a bound, with a tolerance of 1e-6 × the bound range
  (a fit held at `w = 0.02` returns 0.02 + 1e-17); (3) the analytic
  Jacobian of the 4 parameters at the solution (54 × 4) has full
  numerical rank: smallest / largest singular value > 1e-8 (the
  `curve_fit` covariance is no test: with bounds it uses a
  pseudo-inverse and stays finite for a constant series); (4) `m` lies
  within `[x.min(), x.max()]` of the observed steps. Invalid replicate
  timings are NaN under their bootstrap id. A series is reported as flat (no timing)
  when the 95% CI of `b` includes 0, computed on the restored `b` of all
  converged replicate fits, also those with invalid timing, and as timing not identified when
  its point fit is invalid or more than 10% of the replicate timings are
  invalid. Timing CIs use the valid replicates.
- Extrapolation: `x10` or `x90` outside `[x.min(), x.max()]` (e.g. an
  onset before step 1) is reported but flagged as extrapolated, per fit
  and per replicate; the share of extrapolated replicates is reported.
- Contrasts with paired CIs, only when both series have identified
  timing and both pass the shape rule below (not marked not
  descriptive), computed per bootstrap id over the ids where both replicate
  timings are valid (for `x10` contrasts also not extrapolated; a
  contrast whose point values are extrapolated is reported as outside
  the sampled run, not as a difference in emergence): `m(same_type_x_is_word) −
  m(same_type_words)`, `m(same_type_x_is_word) − m(same_type)`, and the
  same for `x10`: does the word effect emerge after the same-type gain?
  Contrasts are differences in log10 steps; `10**` of the contrast and of
  its CI limits is reported as the ratio of steps.
  Each contrast reports its number of retained paired draws; its CI is
  given only when at least 150 of the 200 draws are retained, otherwise
  it is missing (NaN, as `fm._with_intervals` represents it) and the
  count explains why.
- Shape: the fit's RMSE is reported next to the A spline's, both against
  the 54 point estimates. A logistic
  (rising or falling, `b` may be negative) is monotone, so it cannot
  describe a reversal. A reversal is an interior peak or trough of the
  200-point smoothed A curve with a prominence above the 200 000 CI
  half-width `h` (`scipy.signal.find_peaks(curve, prominence=h)` on the
  curve and its negation; a flat extreme counts once); its prominence
  means the curve changes by more than `h` on both sides of it. When a
  series has a reversal, D is marked not descriptive for it and A is the
  result. A monotone series, increasing or decreasing, is a valid
  logistic.

### Later B and C (data only, not in this plan)

B: stack `pair_cosines.npz` over checkpoints, drop the `close_phones` and
`homophone` strata, rebuild the design from the shared pair samples and
token features (`word_effect.joint_design`); the type resamples are
stored. C: pair-level cosines plus type and token ids from the pair
samples. About 1.1 M pairs × 54 steps per pooling. No GPU work needed.

## Consistency check at 200 000

`check_consistency` compares the new 200 000 outputs with the rerun's,
writes all observed values to `consistency_200000.json` and raises when
one is outside tolerance:

| quantity | tolerance |
|---|---|
| per-token cosine between new and stored normalised vectors (4 condition/pooling files) | median ≥ 0.9999 (1st percentile and minimum reported) |
| median ratio of raw pooled norms, new `_norms.npy` vs the rerun's raw pooled vectors (`vector_indices.load_speech_vectors` from the rerun's echoframe stores, before normalisation) | within 0.001 of 1 (catches a sum-for-mean or scaling error that L2 normalisation hides) |
| every similarity-model coefficient (main and checks, both poolings) | within 0.002 of the stored JSON |
| per-query cross-speaker and ordinary precision@10 and `n_scored`, saved same-type ranks, precision `is_word` | reported only |

The rerun was extracted in selection-order batches and the new path
batches longest first, so the two differ by the padding effect.
Measured directly on subset400 (`mistmane:/scratch/mbentum/audit_padding/
direct_compare.log`) *(checked)*: median cosine ≥ 0.99996, median norm
ratio within 0.0001 of 1, similarity-model terms within 0.0009, minimum cosine
0.954 (mean) and 0.081 (center; the selection-order vector is the one
that deviates from unpadded). The robustness checks and the full data set
are not measured. A frame-selection or
pooling error moves most tokens, so it shows in the median cosine, the
norm ratio and the word effect. Retrieval quantities are not gated:
near-tied neighbours swap under small cosine changes, and the audit gives
no basis for their tolerance under a change of batch composition.

Besides batch composition, GPU kernels differ by host and GPU type
(cuDNN may use TF32 convolutions on Ampere cards), the stored vectors
were normalised in float64 and the new ones are stored in float32, and
the rerun's neighbours were scored on CPU. The tolerances are inferred;
the report gives the observed values, so they can be tightened.

## Data kept and sizes

| item | per checkpoint | 54 checkpoints |
|---|---|---|
| vectors, 4 × (144 026 × 768 float32) | 1.77 GB | 96 GB |
| vector metadata JSON, 4 × ~23.5 MB | 94 MB | 5 GB |
| norms | 2.3 MB | 0.1 GB |
| neighbour results, 4 × ~45 MB | 180 MB | 10 GB |
| pair cosines, 2 × 599 994 + 2 × 500 000 float32 | 8.8 MB | 0.5 GB |
| model JSON with samples | ~2 MB | 0.1 GB |
| total | ~2.06 GB | ~112 GB |

Sizes of vectors, JSON and neighbours follow the rerun's files
*(checked)*; /vol/mlusers had 76 TB free at the rerun.

## Cost and time

From the rerun *(checked)*: HuBERT embeddings 3 754 s and 3 847 s per
dataset on mlp02 (4 layers written to echoframe, batch 32); similarity model
215-223 s per pooling with 3 checks; precision 113-119 s per pooling;
CPU neighbours ~1 380 s per condition/pooling.

Per checkpoint *(inferred)*:

- GPU job: extraction ~2 × 60 min (the forward pass dominates; no HDF5
  writes), GPU neighbours ~4 × 3 min, loading and saving ~5 min: ~2.3
  GPU-hours.
- CPU job: ~13 min (cosines ~1 min, similarity model ~7.5 min, precision ~4
  min).

Total ~125 GPU-hours. With 4 GPUs: 200 000 gate ~2.5 h, then ~53 × 2.3 /
4 ≈ 31 h, about 34 h wall. CPU jobs keep up with `max_heavy=2`. The
curves step takes minutes.

## Tests

No GPU or corpus:

- `model_paths`: exact step match (1 vs 10, 100, 1000; 200 000 still
  found); not exactly one match raises.
- `pool_frames`: on a fake to_vector output and segment, the float32
  mean equals `make_embedding_items` data followed by `_read_frame`
  (which casts to float64) after casting both to float64, exactly; the
  center frame is identical.
- `type_resamples`: with `keep_samples=True` on both sides,
  `fit_word_effect(..., resamples=type_resamples(...))` equals
  `fit_word_effect(..., seed=0)` exactly, samples compared by draw index on the synthetic data of
  `tests/test_word_effect.py`; the same for `precision_model._fit` when
  every type id is present among the kept rows. When the rows of the
  highest type id are dropped, the stored draws still apply unchanged
  (legacy `_fit` would draw a different sequence there).
- SD units: dividing estimates, CIs and samples by `random_sd` equals a
  refit on `similarity / random_sd` (1e-12).
- `results=`: similarity and precision models on a tmp workspace read pairs and
  features from `workspace` and neighbours from `results`, and write
  their JSON under `results`, never under `workspace`.
- `save_vectors` + `export_neighbours(..., gpu=False)`: the
  metadata JSON lands in the checkpoint `svs_data/`, the reference JSON
  is untouched, the result opens as `Result`, `Result.vectors` are the
  saved float32 rows, `Result.features` come from the shared workspace.
- `checkpoints.steps.build_steps`: 1 + 2 × 54 + 2 steps; every `needs`
  entry is an existing id; every `vectors` except 200 000 needs
  `consistency:hubert`; `curves:hubert` needs all 54 `models` ids.
- `checkpoints.curves`: on a fixed fixture `smoothing_lambda` returns the
  grid value with the smallest GCV; the matrix smoother (`H @ y`) equals
  direct `make_smoothing_spline(x, y, lam=lam)` fits; the logistic fit recovers planted `m`, `w`, also for an abrupt early
  fall on the 54 steps (`m = 0.05`, `w = 0.05`, `b = −0.1`, which the
  median start alone does not fit) and a small one (`a = 0.04`,
  `b = 0.003`, `m = 0.11`, `w = 0.04`: `x10` = 0.022, in range); a
  constant series and
  a fit held at a bound are rejected by the validity rule; a flat series
  is marked flat, also when the replicates that bring 0 into the CI of `b`
  have invalid timing, and with replicates of unequal range; paired contrasts use the intersection of bootstrap ids.

## Batch size

`batch_size=32`; to-vector sorts batched items by duration and batches
them longest first (`to-vector/docs/PLAN_length_sorted_batching.md`).
Measured on subset400 (`mistmane:/scratch/mbentum/audit_padding/`,
`ckpt_extract.py`, `ckpt_compare.py`, logs `ckpt_compare_200000.log`,
`ckpt_compare_1.log`) *(checked)*: length-sorted batch 32 vs unpadded
batch 1, per-token cosine median 1.00000, minimum 0.998 (mean) / 0.998
(center) at 200 000 and 0.998 / 0.994 at step 1; every similarity-model term
within 0.0002 at both steps. Speed on one V100: batch 1 ~35 items/s,
length-sorted batch 32 ~74 items/s
(`mistmane:/scratch/mbentum/audit_padding/bench.log`: batch 32 sorted
84.1, selection order 78.1, batch 1 37.0 on 2 000 items).

## Decided after review (owner)

1. Vectors are stored in the speech-vector-search index format per
   checkpoint (`svs_data/hubert_{c}_4646_9_{p}.npy` and `.json`), as
   L2-normalised float32 plus a `_norms.npy` file with the raw row norms.
2. All other checkpoints wait for the 200 000 consistency check.
3. Per-checkpoint metadata reuses the 200 000 index items; the checkpoint
   is identified by its directory; `Result.echoframe_*` is not used on
   checkpoint results.
4. Robustness checks (`CHECKS`) run at every checkpoint.
5. SD units are the main unit of the curves, cosine secondary.
6. GCV smoothing spline with `lam` fixed across replicates, and
7. onset at 10% of the logistic change, as the first approach; the
   over-training modelling (A, D, and later B, C) may be revisited.
8. Joint-index retrieval is not run per checkpoint; possible later from
   the kept vectors.

The 200 000 checkpoint is a consistency check against the completed
rerun, not a comparison with earlier datasets.
