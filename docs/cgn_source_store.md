# CGN source store

`locations.cgn_lmdb` is the CGN Phraser store that all experiments read:
the AWD alignment, `cgn_awd_lmdb` (release 2026-12-07) in
`/vol/mlusers/mbentum/phraser/data/` on the servers, and its local copy
`~/repos/phraser/data/cgn_awd_lmdb` (same release, same sha256). The
previous release (2026-12-04) is kept as `archived_cgn_awd_lmdb` in the
same server folder; its store keys differ from the current release.

Before 2026-12-04 it was the WebMAUS store
`/vol/mlusers/mbentum/phraser/data/cgn_lmdb`. Store keys differ between the
two, so nothing built from the WebMAUS store carries over.

## Experiments still built on the WebMAUS store

These outputs were built from the WebMAUS store and must be rerun on AWD.
The echoframe stores marked "registered" persist source `cgn` with the
WebMAUS path, so opening them with the current `stores.py` loaders raises
`ValueError` from `register_phraser_store`.

| experiment | outputs | loader |
|---|---|---|
| sonority (registered) | `sonority/stores/`, `sonority/results/` | `stores.load_echoframe_sonority_store` |
| fiemrok experiment, CGN lexicon (registered) | `fiemrok_experiment/stores/echoframe_cgn_lexicon_store`, `svs_fiemrok_experiment_data`, `results/` | `stores.load_echoframe_cgn_store` |
| phone analysis (no persisted source) | `phone_analysis/stores/phone_embeddings`, codebooks | `phone_analysis/phone_model_outputs.py` |

The WebMAUS lexicon validation runs are archived without their stores in
`archive/lexicon100_20261103/` and `archive/webmaus_20261120/`.
