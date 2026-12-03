# Plan: fiemrok on phraser 0.4.0 and echoframe 0.2.0

Step 2 of `phraser/docs/PLAN_downstream_upgrade.md`. Follows its usage
rule: phraser owns open stores (`phraser.Store(path)` returns the shared
instance per path), echoframe keeps only `source_id -> path`, the
top-level script owns shutdown. Library code never closes a phraser
store.

## Versions

| | phraser | echoframe |
|---|---|---|
| `fiemrok_env` (baseline) | 0.3.13 (6b7a73c) | 0.1.198 |
| target | `main` (0.4.0) | `main` (0.2.0) |

`requirements.txt` already lists both unpinned; only the env is old.

API changes that matter here:

- echoframe `register_phraser_store(source_id, path)` replaces
  `attach_phraser_store`. It persists the mapping and raises when the
  source_id is already registered with another path, or the path under
  another source_id.
- echoframe `load_phraser_objects(metadatas)` bulk-loads linked phraser
  objects (one `load_many` per source).
- phraser 0.4.0 also carries the phonology upgrade (phone_mapper 0.2,
  syllabifier). Out of scope here: differences found in the comparison
  are reported, not fixed. `dutch-syllabifier` stays in
  `requirements.txt` (`pair_features.py` imports it directly).

## Where things run

- Local (`~/repos/fiemrok/repo`): code changes and the test suite. The
  local workspace holds no real stores (`cgn_lmdb` is a stub).
- fancypants (`/vol/mlusers/mbentum/fiemrok/`): baseline and
  verification runs. Holds `fiemrok_env`, the checkout `repo/`, the
  lexicon-validation materials (`lexicon_validation/cgn_abefghijklno_nl`),
  the echoframe stores (`lexicon_validation/echoframe_stores/`:
  w2v/hubert x word_5675/cross_boundary_5391), sonority, stimuli and
  `phone_analysis/stores/phone_embeddings`.
- The remote checkout must be at the same commit as local before the
  baseline.

## Steps

### 0. Baseline (fancypants, old env)

- Test suite: record failures that exist today.
- Record one output per workflow: lexicon-validation selection and
  neighbour results, sonority store load, stimuli retrieval evaluation.
  Save keys, embedding values (hash or sample), neighbour indices.

### 1. New env

- `fiemrok_env_new` next to `fiemrok_env`, built from `main`; record the
  resolved phraser and echoframe commits. Keep the old env until step 7.

### 2. Registered sources

- Read `phraser_sources` in `config.json` of every existing echoframe
  store (lexicon-validation, sonority, stimuli, cross_boundary, CGN
  lexicon, phone_embeddings). A store whose `'cgn'` points to a path
  other than the one the new code registers fails on `register`; fix
  the config or the code before step 7.

### 3. `stores.py`

- Removed: globals `cgn`, `stimuli`; `_attach_cgn`, `_attach_stimuli`.
- `load_phraser_cgn_store()` and `load_phraser_stimuli_store()` return
  `Store(path)` after a `path.is_dir()` check (a missing path would
  create an empty store).
- echoframe loaders call
  `store.register_phraser_store(source_id, path)`.
- Kept: function names (callers unchanged), the caches of echoframe
  stores.

### 4. `lexicon_validation/lv_stores.py` removed

Its purpose (one shared handle per path, owned/borrowed tracking,
closing) is covered by phraser and echoframe:

- phraser shares the `Store` per path.
- echoframe shares the LMDB env per path (refcounted), so a second
  echoframe `Store(path)` is cheap.
- The different-materials check is `register_phraser_store`'s raise.

Two helpers move to `lv_locations.py`, which already builds both paths:

- `load_phraser_store(components, language, workspace)`: `is_dir()` check,
  `FileNotFoundError` when missing, returns `phraser.Store(path)`.
- `load_echoframe_store(model, condition, materials_path, workspace)`: opens
  the store from `find_store_path`, registers `CGN_SOURCE_ID ->
  materials_path`.

`close_stores()` goes; callers that only need the selection cache
cleared call `token_features.clear_cache()`. The `token_features._items`
cache stays (it caches loaded items; its identity and `is_open()` check
still hold).

Callers: `pipeline.py` (`_local_phraser_store` becomes `cgn or
lv_locations.load_phraser_store(...)`), `token_features.py`, `frequencies.py`,
`frame_offset_evaluation.py`, `neighbour_results.py`, `embeddings.py`
(`create_store`: attach -> register).

### 5. `phone_analysis` (broken before the upgrade)

- `codebooks.py`, `phone_model_outputs.py`: `from stores import cgn`
  binds `None`; `stores.attach_cgn` does not exist. Fix: load the CGN
  store inside the functions; `load_store()` registers
  `CGN_SOURCE_ID -> locations.cgn_lmdb`.
- `archive/word_model_outputs.py`: unchanged.

### 6. Tests

- `test_lv_shared_stores.py`: removed with `lv_stores.py`; a small test
  for the two `lv_locations` helpers replaces it.
- Update attach/close usage in `test_neighbour_results.py`,
  `test_lexicon_validation_pipeline.py`,
  `test_cross_boundary_embeddings.py`, `testframe_offset_validation.py`,
  `test_neighbour_export.py`.

### 7. Verify (fancypants, new env)

- Test suite green.
- Rerun the step-0 outputs; compare keys, embedding values, neighbour
  indices, time and peak RSS.
- Stimuli: no baseline (the experiment will be rerun); check only that
  the stimuli echoframe store opens and resolves its `stimuli` source.
- `phone_analysis`: `phone_embeddings` uses an older echoframe key format
  that echoframe 0.1.198 already cannot read; check import and source
  registration only.

Results (fancypants, `/scratch/mbentum/fiemrok_upgrade_20261203/`):

| | old env | new env |
|---|---|---|
| tests | 307, OK | 299, OK (9 removed with `lv_stores`, 1 added) |
| lexicon validation (4 stores) | | identical items, links, embeddings, neighbours |
| first lexicon part | 732 s (full key scan) | 14 s |
| sonority | | identical (9,560 records) |
| stimuli | | store opens, `stimuli` source resolves, 20 embeddings load |
| phone_analysis | store unreadable | imports, registers CGN |
| wav2vec2 forward pass (rarity) | | identical output |

GPU: `fiemrok_env_new` runs on rarity, mistmane (V100) and thunderlane
(T4) with torch 2.9.1+cu126 from the PyTorch cu126 index; wildfire
refused ssh. Files: `baseline_old.json`, `baseline_new.json` (lexicon,
phone_analysis), `baseline_new_sonstim.json`, `tests_old.log`,
`tests_new.log`, `build_env.sh`.

The new code must run from a checkout inside the workspace:
`locations.py` derives the workspace from the repo's parent directory.

## Later (separate change, after step 7)

- `make_lexicon_vector_index.py` loads phraser objects per metadata;
  `load_phraser_objects` would bulk-load them.
