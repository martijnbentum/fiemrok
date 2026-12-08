# Lexicon validation pipeline

This pipeline belongs to `lexicon_validation`, independently of
`fiemrok_experiment`. Run from `repo/` with the workspace environment active.
CGN and the two model checkpoints must be accessible for the full rebuild.
Use Phraser 0.4.19 or newer (lexicon exclude conditions, CGN word
rules) and dutch-text-clean 0.1.1 or newer. What the validation
measures as a word effect is defined in [word_effect.md](word_effect.md).

```python
from lexicon_validation import pipeline

materials = pipeline.build_local_phraser_store(
    components='abefghijklno', language='nl')
materials.close()
pipeline.prepare_samples(n_tokens=31, random_seed=0)
pipeline.build_embeddings(gpu=True, batch_size=32)
pipeline.build_indexes()
```

The four stages are separate so a completed selection can be used in later
sessions without sampling again. `prepare_samples()` generates a replacement
selection and new cross-boundary markers: call it once for a new dataset.
It saves ordered Phraser keys, which both models and every layer/pooling
condition then use. To choose another validation workspace, pass the same
`workspace=...` to all four calls. For a different material population, pass
the same `components` and `language` to every stage. The defaults include
components `a,b,e,f,g,h,i,j,k,l,n,o` and variant `nl`.

## Local Phraser materials

`build_local_phraser_store` selects Audio records from the shared CGN store
and copies their complete phrase/word/syllable/phone hierarchy and linked
speakers. Pass `source_store=...` to choose an already open source Store.
Keys, persisted metadata, and audio paths remain unchanged; old markers
are excluded. The returned Store is open and belongs to the caller.

The destination is `cgn_{components}_{language}` directly under the validation
workspace. Components are included letters and are sorted/deduplicated for
the name. `language` is the CGN variant directory (`nl` or `vl`), not the
Audio object's language description. An existing destination raises
`FileExistsError`, including an empty directory. No matching recordings
raises `ValueError` before a destination is created.

All later stages default to this local store, opened with
`lv_locations.load_phraser_store`. They never close it and never fall back
to the shared source when local materials are missing.
An explicit `cgn=...` supplies a caller-owned Phraser Store instead.

## Selection

With the defaults, the local material store contains Netherlandic Dutch
outside CGN components `c,d,m`. Component and variant filtering occurs
only when building that store, and is not repeated during sampling.
Duration must be within 100-1500 ms, inclusive. Words are selected with
Phraser's `build_word_lexicon`: they need at least two phones that tile the
word span (`Phones cover the span`; AWD assigns a phone shared across a
word boundary, FON `=`, or an inserted linking phone, FON `-`, to one word
and leaves some segments unlabelled), the store's `within_range` duration
flag, no recorded timing concern, and no overlap with another speaker's
speech. The duration flag holds per-type fences assessed over the whole
source store, not only the local material. Then the exclusions
(`word_lexicon.word_exclusions`) run as report stages, in this order:

- `Unusable label`: CGN AWD `!` prefix (unreliable segmentation), star
  codes (`d*a`, `tomorrow*v`), several words, `_`, `xxx`/`ggg`, a
  leading or trailing dash (`phraser.sampling.cgn.is_unusable_label`).
- `Non-lexical label`: filled pauses, backchannels and markers (`uh`,
  `mm-hu`).
- `Label has capitals`: mostly names; CGN does not capitalise sentence
  starts. Labels are not lowercased.
- `Missing shared phone`: the store flags `missing_shared_phone`; the
  word lacks a shared phone that went to its neighbour.
- `Touches an unreliable word`: the previous or next word of the speaker
  (across phrases, from all words) is `!`, `xxx`/`ggg`, `*x` or `*a`
  and touches the word without a gap.

Cross-boundary sequences span two adjacent phrase words. A word without
phones (an unaligned AWD `!` word) blocks the boundaries on both its
sides, and so does a word with an unusable or non-lexical label; a word
with capitals does not, so names may be constituents. Every constituent
phone needs a `within_range` duration flag and no timing concern, and the
target span must not overlap another speaker's speech. A pause between
the two words stays inside the item; token feature `boundary_gap_ms`
records it (0 for words). No per-type cross-boundary IQR
filter is applied. Frequency eligibility and sampling happen afterward.
Each accepted type supplies exactly `n_tokens` occurrences; the default is
31.

`word_lexicon.select_words(store)` returns a Phraser `Lexicon`. By default
it reports recording-loading time and scan progress at recording boundaries,
roughly every five seconds, including elapsed time and estimated time remaining.
The final filter table shows tokens and types retained and lost, plus types
newly below the token quota. Eligible counts precede the per-type sampling cap;
the sampled total is reported separately. Use `verbose=False` for a quiet call.
The inventory retains all eligible keys and has no type-frequency minimum
by default (`n_tokens=None`). Pass `n_tokens` explicitly to filter rare types
during building. The pipeline supplies its quota explicitly, then calls
`.sample(n_tokens=n_tokens, random_seed=random_seed)`
to freeze its exact per-type selection. Sampling returns a new lexicon and
drops types with too few retained keys; `.token_keys` gives its ordered keys.

To reuse a previously built inventory without rescanning words (only an
inventory built with the current rules; a saved inventory skips
`select_words` and its exclusions):

```python
pipeline.prepare_samples(n_tokens=31, random_seed=0,
    word_inventory='../lexicon_validation/word_lexicon.pkl')
```

The inventory must be a saved Phraser Word Lexicon for these materials.
Its eligibility rules and retained keys are reused; sampling still drops
types with too few retained occurrences. The complete inventory file is
left unchanged.

Words may have any syllable count.
Their type labels are orthographic. Cross-boundary types are phoneme
sequences and follow the selected word types' phone-count distribution,
using the modal pronunciation of each word type. Cross-boundary selection
starts with the same type-count goal as the words. Only failed sampling
rounds permit reducing the count, down to 90% of the word types (rounded up).
Once a total succeeds, subsequent attempts keep that total and try to improve
the phone-count distribution. The sampler never requests more cross-boundary
types than word types. A known frequency ceiling can reduce the initial plan
before attempts start.

For 1,655 word types, the allowed range is 1,490-1,655 cross-boundary types.
`min_types=None` derives that lower bound automatically. An explicit
`min_types` can make the floor stricter; one exceeding the word-type count
raises an error. The former 2,000-type floor is not a pipeline default.
Each type still requires exactly `n_tokens` non-overlapping occurrences.
Selected cross-boundary items cannot share source phone occurrences.

There is no word-type cap: all types meeting the eligibility rules are kept.
Progress output announces word/phrase loading, reports elapsed times, and
shows starting and retained type/token counts at each filtering step. The
word report is Phraser's lexicon report: token and type losses per stage,
including types newly falling below the token quota. Unassessed and
out-of-range duration flags are separate stages. Cross-boundary phone-flag
and speech-overlap losses and frequency rejection are reported separately,
followed by sampling
counts and the cross-boundary distribution diagnostics.

The defaults retain existing quota tolerance and search settings. Override
`tolerance`, `max_attempts`, or `tries_per_round` on `prepare_samples()` when
needed. Both datasets and new cross-boundary markers use the local Phraser
material store. Sampling does not modify the shared source annotations.

## Files

`lexicon_validation/lv_locations.py` anchors validation paths to the external
workspace next to `repo/`:

```text
fiemrok/lexicon_validation/
  cgn_abefghijklno_nl/             # local Phraser materials, default population
  word_keys.pkl
  cross_boundary_marker_keys.pkl
  echoframe_stores/
    w2v_word_{n_types}/
    hubert_word_{n_types}/
    w2v_cross_boundary_{n_types}/
    hubert_cross_boundary_{n_types}/
  svs_data/
    {model}_{condition}_{n_types}_{layer}_{pooling}.npy
    {model}_{condition}_{n_types}_{layer}_{pooling}.json
```

`n_types` is the actual selected count, not the minimum floor. The JSON/NPY
pair is the existing speech-vector-search index format. No configuration,
manifest, summary, or additional annotation export is generated.

## Open stores interactively

Use `lexicon_validation/lv_locations.py` to open this experiment's stores:

```python
from lexicon_validation import lv_locations

materials = lv_locations.load_phraser_store()
embeddings = lv_locations.load_echoframe_store('w2v', 'word')

# Metadata resolves through the registered local materials store.
# embeddings.metadatas[0].phraser_object
```

`model` is `w2v` or `hubert`; `condition` is `word` or `cross_boundary`.
The loader finds the corresponding named Echoframe directory automatically;
the type count stays in the directory name but is not a loading parameter.
There is one store per model/condition, four in total. Multiple matches
raise an error rather than choosing one arbitrarily.
Both loaders open existing stores only. `load_phraser_store` accepts
`components`, `language` and `workspace`; `load_echoframe_store` accepts
`materials_path` (default: the named local store) and `workspace`, and
registers the materials under source ID `cgn`. Registering a different path
for `cgn` raises `ValueError`. phraser keeps one open Store per path, so
every caller gets the same materials instance; library code never closes it.

## Embeddings and indexes

Both models use version 1/checkpoint 200000, layers 3, 6, 9, 12, and a 2000 ms
context collar on each side. Echoframe stores full token frame matrices;
indexes apply center or mean pooling. This produces 32 index conditions.
`build_embeddings()` uses the existing batch extractor, which can skip
already extracted token/model/layer/collar combinations after interruption.
To create or resume just one store from its saved selection:

```python
pipeline.build_embeddings(model='hubert', condition='word', gpu=True)
```

The four convenience wrappers accept the other `build_embeddings()` options
as keyword arguments and return the same dictionary of store paths:

```python
pipeline.build_hubert_word_embeddings(gpu=True)
pipeline.build_hubert_cross_boundary_embeddings(gpu=True)
pipeline.build_w2v_word_embeddings(gpu=True)
pipeline.build_w2v_cross_boundary_embeddings(gpu=True)
```

`model` accepts `'hubert'` or `'w2v'`; `condition` accepts `'word'` or
`'cross_boundary'`. Each defaults to `None`, meaning all values: specifying
only a model processes both datasets, and specifying only a condition uses
both models. Only selected datasets and stores are loaded. The returned
dictionary maps `(model, condition)` pairs to the processed store paths.
Missing stores are created using the saved selection's actual type count.
An existing matching store is resumed; a different type count or multiple
matching directories raises an error. Invalid selectors fail before opening
materials. This check compares directory names, not selection contents;
reuse the frozen selection when resuming.

`build_indexes()` builds fresh indexes; use `overwrite=True` explicitly to
replace existing index files. It reports missing requested embeddings
rather than dropping selected tokens.

To build a single index in an independent job:

```python
pipeline.build_indexes(model='hubert', condition='word', layers=(3,),
    pooling='center')
```

`model` accepts `'hubert'` or `'w2v'`, `condition` accepts `'word'` or
`'cross_boundary'`, and `pooling` accepts `'center'` or `'mean'`. Each defaults
to `None`, selecting both values. Only requested selections and embedding
stores are loaded; invalid selectors fail before opening materials or
creating output directories. The returned dictionary maps
`(model, condition, layer, pooling)` tuples to vector-array paths.

For individual operations use `word_lexicon`, `cross_boundary_lexicon`,
`embeddings`, and `vector_indices`. The old module names
`make_cross_boundary_embeddings` and `validate_lexicon` have been replaced.

See [Compact neighbour results](neighbour_results.md) for exporting 30 nearest
neighbours and all same-type global ranks, with float32 similarities and lazy
annotation lookup. Older retrieval examples document the previous dataset
and naming scheme. Aggregate evaluation metrics remain separate.
This pipeline neither deletes old remote files nor launches remote jobs.

## Tests

Run the local suite with numerical libraries limited to one thread:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  KMP_DUPLICATE_LIB_OK=TRUE \
  ../fiemrok_env/bin/python -B -m unittest discover -s tests
```

On macOS the torch and faiss wheels each bundle `libomp`; loading both in
one process aborts with `OMP: Error #15` unless `KMP_DUPLICATE_LIB_OK=TRUE`
is set.

Integration tests build real temporary Phraser/Echoframe stores and all 32
vector-index conditions with synthetic model outputs, including the initial
Audio selection/copy stage. They do not load the
remote checkpoints or process the real CGN corpus.
