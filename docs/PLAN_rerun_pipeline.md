# Lexicon validation rerun pipeline

> **Status: implemented (`lexicon_validation/run_pipeline.py`,
> `pipeline_steps.py`), tested with fake steps; not yet run on the corpus.**
> The materials and samples steps are one step, `samples`: an incomplete
> samples step rebuilds the material store anyway, so one step owns both.

## Goal

Run the full lexicon validation (word effect) from a store release to the
figures and model summaries without hand-offs, in the default workspace
`lexicon_validation/`. GPU work goes through a job queue on /vol, so GPUs
do not have to be chosen before the run: workers are started on whatever
GPUs are free and can be added later.

Outputs keep the normal workspace layout (`lv_locations`). The run folder
below holds control state only (status, logs, queue), not results.

## Workspace

The rerun uses the default workspace `lexicon_validation/` (empty). The
2026-12-04 run's results (model summaries, figures, frequencies, token
features, selections, reports and logs; 183 MB) are archived in
`archive/awd_20261204/`; its embeddings, indexes, neighbours,
frame offsets and material store are deleted.

## Code changes before the run

1. **Cross-boundary context keys (fiemrok).**
   `frame_offset_curves.build_marker_adjacency` stores Phraser keys with
   `astype(bytes)` (`frame_offset_curves.py:210`). NumPy byte strings drop
   trailing zero bytes, so a 22-byte key ending in `\x00` comes back as 21
   bytes and `neighbour_computation._excluded_rows` does not find it: about
   1 in 256 context words is not excluded from the cross-boundary-vs-word
   search. Store the keys as a fixed-width `uint8` array of shape (n, 22)
   with a presence mask, keep that dtype through `_save_npz`/`_load_npz`
   and any `np.stack`, and convert rows with `bytes(row)` at the lookup.
   Test with a key ending in `\x00`, through save, load and
   `_excluded_rows`.
2. **Read-only material store (phraser core change; needs the owner's
   OK).** `phraser.Store` opens LMDB read-write and starts a write
   transaction on open (`storage/lmdb_helper.py:431`). LMDB does not
   support locking across hosts, and the material store is opened from
   several hosts at once (embedding and frame-offset jobs). Add
   `Store(path, read_only=True)`: `lmdb.open(readonly=True, lock=False)`,
   no write transaction, saves raise. fiemrok's
   `lv_locations.load_phraser_store` gains `read_only`; every step after
   samples opens the material store read-only first, so echoframe's
   registry, which calls `phraser.Store(path)`, reuses that open
   instance (one Store per path per process).
3. `mfcc_dtw.py` and `inventory.py` (maintenance folder only) move into
   `lexicon_validation/mfcc_baseline.py` and
   `lexicon_validation/inventory_reports.py` with the inputs and outputs
   in the step table. The MFCC worker count (24) and 1 BLAS thread stay.
4. `lexicon_validation/run_pipeline.py`: the driver, GPU worker, `init`,
   `status` and `reset` below, with tests.

## Steps

`W` is the workspace, `S` the opened source store (see `init`). Times are
from the 2026-12-04/05 run; the short CPU steps are rough. Offsets and
figures use HuBERT layer 9 and wav2vec2 layer 6; the models use HuBERT
layer 9. Indexes and neighbours: both models, both conditions, layers 3,
6, 9, 12, center and mean pooling.

| id | call (all with `workspace=W`) | needs | writes | resource |
|---|---|---|---|---|
| materials | `pipeline.build_local_phraser_store(source_store=S)` | - | `W/cgn_abefghijklno_nl` | CPU light, ~5 min |
| samples | `pipeline.prepare_samples(n_tokens=31, random_seed=0)` | materials | `word_keys.pkl`, `cross_boundary_marker_keys.pkl`, markers in the material store | CPU heavy, ~45 min, ~45 GB |
| inventory | `inventory_reports.write(W)` | samples | `word_lexicon.pkl`, `word_lexicon_report.txt`, `word_lexicon_cutoffs.csv`, `cross_boundary_lexicon_report.txt`, `cross_boundary_phone_counts.csv` | CPU heavy, ~10 min |
| emb:{m}:{c} (4) | `pipeline.build_embeddings(model=m, condition=c, gpu=True, batch_size=32)` | samples | `echoframe_stores/{m}_{c}_{n}` | **GPU**, 1.4-1.7 h |
| frequencies | `frequencies.build_frequencies()` | samples | `frequencies/*.pkl` | CPU heavy, ~1 h |
| features:{c} (2) | `token_features.load_token_features(c)`, `frame_offset_curves.load_adjacency(c)` | samples | `token_features/{c}.npz`, `frame_offset_curves/adjacency_{c}.npz` | CPU heavy, ~1 h |
| index:{m}:{c}:{l}:{p} (32) | `pipeline.build_indexes(model=m, condition=c, layers=(l,), pooling=p, collar=2000)` | emb:{m}:{c} | `svs_data/{m}_{c}_{n}_{l}_{p}.npy/.json` | CPU, 1 thread |
| neighbours:{m}:{c}:{l}:{p} (32) | `retrieval_evaluation.export_neighbours(model_name=m, layer=l, pooling=p, condition=c, top_k=30, batch_size=512)` | index of the same key | `neighbour_results_path(m, c, l, p)` | CPU, 1 thread |
| offsets:{m}:{c}:{p} (8) | `frame_offset_evaluation.evaluate_selection(m, l, p, c, lv_locations.frame_offset_path(m, c, l, p, W), gpu=True, max_offset=100, base_collar_ms=2000, batch_size=32)` | index:{m}:{c}:{l}:{p}, features:{c} | that path | **GPU**, 0.5-1.5 h |
| cross:{m}:{p} (4) | `frame_offset_evaluation.evaluate_cross_selection(m, l, p, lv_locations.cross_frame_offset_path(m, l, p, W), gpu=True, max_offset=100, base_collar_ms=2000, batch_size=32)` | index:{m}:word:{l}:{p}, features:cross_boundary, key fix | that path | **GPU**, 3.5-7.7 h |
| pairs:{c} (2) | `factor_models.run_pair_models(c, 'hubert', 9, 'mean')`, then `'center'` | neighbours and index hubert:{c}:9:{mean,center}, features:{c}, frequencies | `pair_sample_path(c)`, `pair_model_path(...)` for both poolings | CPU heavy, ~10 min |
| word_effect:{p} (2) | `word_effect.run_word_effect_model('hubert', 9, p, checks=word_effect.CHECKS)` | pairs:word, pairs:cross_boundary | `word_effect_path(...)` main and one per check | CPU heavy, ~15 min |
| mfcc_dtw | `mfcc_baseline.run(W)` | pairs:word, pairs:cross_boundary | `factor_models/mfcc_dtw_cmn_{c}.npz`, `word_effect_mfcc_dtw_cmn.json` | CPU, exclusive, ~1 h |
| precision:{p} (2) | `precision_model.run_precision_model('hubert', 9, p)` | neighbours:hubert:{word,cross_boundary}:9:{p}, features | `precision_model_path(...)` | CPU light, ~2 min |
| joint:{p} (2) | `joint_retrieval.run_joint_precision_model('hubert', 9, p)` | neighbours and index hubert:{word,cross_boundary}:9:{p}, features | `joint_neighbours_path`, `joint_precision_path` | CPU heavy, ~10 min |
| homophones:{p} (2) | `homophone_control.run_homophone_control('hubert', 9, p)` | pairs:word, pairs:cross_boundary, joint:{p} | `homophone_control_path` | CPU heavy, ~10 min |
| figures:{m} (2) | in this order: `frame_offset_plots.plot_frame_offsets(m, 'word', l)`, `plot_frame_offsets(m, 'cross_boundary', l)`, `plot_word_competition(m, l)` | offsets:{m}:*:*, cross:{m}:*, features | curves under `frame_offset_curves/`, `figures/*` | CPU heavy, ~1.5 h |

`n` is the selected type count, read from the saved selection. The three
calls of a figures step run in one process, one after the other: they
build and reuse the same curve caches.

## Completion checks

A step is complete when its call returned and its outputs pass. The
checks run in the process that ran the step; for GPU steps that is the
worker's child process, and the worker writes `complete` only after the
child has passed its checks and exited:

- materials: the store opens; its Audio count equals the selected
  recordings.
- samples: both key files load; word keys have 31 per type; marker keys
  load as markers, 31 per type, type count at least 90% of word types.
- emb (the job runs in its own process, which has exited, and so closed
  its echoframe and phraser handles, before the worker writes
  `complete`): the model is registered; every selected token has embeddings for
  layers 3, 6, 9 and 12.
- index: both `.npy` and `.json` exist; rows equal the selection size.
- neighbours: the HDF5 file opens; query count equals the selection size
  and its `selection_fingerprint` matches the saved selection.
- offsets/cross: `center_indices` rows equal the word or marker
  selection size; `offsets` holds 2 × 100 + 1 entries; the
  `selection_fingerprint` matches.
- frequencies: the five files load: word, syllable and phone counts, the
  cross-boundary sequence counts and the cross-boundary string counts.
- features: rows equal the selection size and the selection fingerprint
  matches; adjacency the same.
- pairs, word_effect, precision, homophones, mfcc_dtw: the listed files
  exist and load (JSON parses, npz opens).
- joint: as above; joint neighbour rows equal the word plus marker
  selection sizes.
- inventory: the listed files exist; `sample(n_tokens=31, random_seed=0)`
  on the saved inventory reproduces the saved word keys.
- figures (cleanup deletes only these files and the curve caches
  `frame_offset_curves_path(m, ...)` and `word_competition_path(m, ...)`
  of its own model; never the adjacency files): `figures/frame_offsets_{m}_{c}_layer{ll}.png` and `.pdf` for
  both conditions and `figures/word_competition_{m}_layer{ll}.png` and
  `.pdf` exist (`ll` two digits: 09, 06).

## Design

### Run folder and init

`maintenance/run_{date}/` on /vol holds `run.json`, `status/{id}.json`,
`logs/{id}.log`, `queue/` and the control files `stop` and `gpu_done`, `held/` for jobs taken out of the
queue by a stop, and `dispatch/` with one record per published GPU job.

`init RUN_DIR --store PATH` reads the store's manifest, checks the data
file's sha256 against it, and records the store path, release, sha256,
package versions (phraser, echoframe, dutch-text-clean, syllabifier) and
the fiemrok commit in `run.json`. The materials step checks the sha256 again
just before copying, opens exactly that path as `S` (read-only) and
passes it as `source_store`; nothing uses `locations.cgn_lmdb`. Release
installs replace the store in place, so no release is installed while
the materials step runs, and once samples is complete the source is no
longer read.

### Step status and restart

Status files hold phase `running`, `complete` or `failed`, host, GPU,
pid, elapsed time and the outputs checked. Writes are atomic (temporary
file, then rename).

A step that is not `complete` is rebuilt from scratch when it starts: it
first deletes its own declared outputs, so an interrupted step never
blocks its rerun. This includes emb: an interrupted embedding store is
deleted and built again, not resumed. Echoframe writes an HDF5 shard
before it indexes it, so a kill can leave a damaged shard that no index
check sees; a rebuild costs at most one emb job (about 1.7 h).
Exceptions:

- samples: markers live in the material store, so an incomplete samples
  step deletes the material store and both key files and reruns
  materials and samples together. A complete samples step is never
  rebuilt.
- Shared files are never deleted by a step: the per-condition token
  mapping (`neighbour_mapping_path`, created once and checked against the
  selection by every neighbour and offset job) and the pair samples
  (owned by `pairs:{c}`, which runs both poolings).

### LMDB stores on /vol

The material store and the echoframe stores stay on /vol: echoframe
records the material store's path, so host-local copies would register a
different path. Rules:

- the material store is written only by materials and samples, on the
  driver host; every later step opens it read-only (code change 2);
- each echoframe store is written only by its emb job on a GPU host
  (echoframe has no read-only open; it opens LMDB read-write, which is
  safe while all openers are processes on one host);
  the job runs in a child process of the worker; the worker writes
  `complete` only after that process has exited, so its echoframe and
  phraser handles are closed. After that the store is opened only on the driver host
  (index, neighbour, joint and completion-check steps), never from two
  hosts. Frame-offset jobs read the index files and the material store,
  not the echoframe stores.

### Driver

`python -m lexicon_validation.run_pipeline drive RUN_DIR` in tmux on
fancypants (cheerilee is comparable and has the same /vol mounts; the
driver can move there when fancypants is busy, since all state is in the
run folder):

- walks the step graph; a step starts when all its inputs are complete;
- runs CPU steps as subprocesses with 1 BLAS/OMP thread for index and
  neighbour steps; at most 16 one-thread steps and at most two heavy steps
  run at once (heavy: samples, inventory, frequencies, features, pairs,
  word_effect, joint, homophones, figures; the largest, samples, used
  about 45 GB);
- memory: each CPU step class reserves a peak estimate (one-thread
  index/neighbour 8 GB, joint 40 GB, other heavy steps 60 GB, mfcc_dtw
  the whole budget). The driver starts a step only when the reservations
  of running steps plus the new one stay within 350 GB of the 507 GB
  CommitLimit, and only when the current `Committed_AS` (from
  `/proc/meminfo`) plus the reservations of all running steps plus the new
  one stays below the CommitLimit (conservative: running steps are counted
  twice). Each step logs its peak resident memory
  (`VmHWM` in `/proc/{pid}/status`; not `VmPeak`, which counts LMDB
  mappings); the estimates are revised from those logs after the run;
- `mfcc_dtw` waits until no other CPU step runs, and nothing else starts
  until it ends (strict overcommit on fancypants, CommitLimit about
  507 GB);
- publishes each GPU job at most once per run: when its inputs are
  complete and `dispatch/{id}` does not exist, it writes `dispatch/{id}`,
  then `queue/{id}.tmp`, then renames that to `queue/{id}.job`. Only the
  driver writes dispatch records and only `reset` changes the queue
  afterwards, so a restarted driver never publishes a job twice; writes
  `gpu_done` when every GPU step is complete;
- waits on its CPU subprocesses: a subprocess that exits without
  having written `complete` (non-zero exit, killed, out of memory) gets
  status `failed` from the driver;
- treats a GPU step whose `running` heartbeat is older than 10 minutes as
  `failed` (its worker died, for example a lost host or a killed tmux
  session), and also a claimed job that has no status file at all 10
  minutes after the driver first saw its claim file (claims of
  `complete` or `failed` jobs are ignored);
- polls the status files (every 30 s); on a failed step (CPU or GPU) it
  stops the queue (see below), starts nothing new, waits for its running
  CPU steps, and prints the failure with its log path. The driver is one
  process, so publishing and stopping never overlap.

### Stopping the queue

Stopping does not rely on workers seeing a `stop` file: NFS clients cache
lookups. Admission is the claim rename itself. Only the driver stops: it
first renames every `queue/{id}.job` to `held/{id}.job` and then writes
`stop`. A job published before the driver noticed a failure may already
be claimed; it counts as admitted, like any job claimed before a stop. A claim is a rename of `queue/{id}.job`, which the
NFS server performs atomically, so once a job file is in `held/` no
worker can claim it. A worker that claimed a job before the move runs it
to the end; that job was admitted before the stop. `stop` only tells idle
workers to exit; seeing it late costs a poll interval, not a wrong
start.

### GPU worker

`python -m lexicon_validation.run_pipeline gpu RUN_DIR` in tmux on a GPU
host, with `CUDA_VISIBLE_DEVICES` set to one free GPU of at least 15 GB
(the models ran on 16 GB V100s and 15 GB T4s before):

- checks `stop` in its idle loop and exits when it exists, also before
  any GPU job was ever queued;
- claims a job by renaming `queue/{id}.job` to
  `queue/{id}.claimed.{host}.{gpu}.{pid}`. After any rename error,
  including "source missing" (on NFS a rename whose reply was lost can
  report that although it succeeded), the worker checks whether its own
  claimed name exists: if so the job is its, otherwise another worker
  took it;
- a successful claim is the admission: the worker writes `running` and
  runs the job;
- while the child runs, rewrites the job's `running` status every 60 s
  with a heartbeat time (written in the file, from the worker host's
  clock; the hosts run NTP);
- runs the job in a child process and waits for it; a child that exits
  without passing its checks (non-zero exit, killed) gets status
  `failed` from the worker; on failure the worker exits (the driver sees
  the failed status and stops the queue);
- exits when the queue is empty and `gpu_done` exists; otherwise polls
  every 60 s.

### Recovery

`python -m lexicon_validation.run_pipeline reset RUN_DIR`, run by hand
after a stop or a killed worker, once the user has checked that no driver
or worker of this run is still running (`status` lists claims and
running steps with host and pid):

- every `held/{id}.job` and every claimed job without a `complete`
  status, including one claimed by a worker killed before it wrote
  `running`, goes back to `queue/{id}.job`; its status file, if any, is
  removed; dispatch records stay, so the restarted driver does not
  publish these jobs again;
- stale `queue/{id}.tmp` files are deleted; then every dispatch record
  of a step that is not `complete` and has no `queue/{id}.job` (the
  driver stopped between writing the record and publishing the job)
  gets a new `queue/{id}.job`;
- temporary outputs of incomplete steps are deleted. Each step declares
  its temporary-file patterns next to its outputs, from the writers it
  calls: `.{name}.{random}.tmp` (HDF5 and index writers), `{stem}.tmp.npz`
  (feature and curve caches), `.{name}.{random}.npz` (pair and joint
  NPZ) and `.{name}.{random}` (pickle and JSON writers);
- the `failed` and `running` status files of all incomplete steps, CPU and
  GPU, are removed (their logs stay, renamed with a timestamp), so the
  restarted driver neither stops on an old failure nor waits for a step
  that no longer runs;
- `stop` and `gpu_done` are removed;
- `drive` and the workers are then started again; incomplete steps are
  rebuilt as described above.

### Disk

The previous run needed about 345 GB in the workspace (frame offsets
159 GB, echoframe stores 147 GB, indexes 34 GB); /vol/mlusers has 76 TB
free.

### Commands

```bash
python -m lexicon_validation.run_pipeline init RUN_DIR --store PATH
python -m lexicon_validation.run_pipeline drive RUN_DIR
python -m lexicon_validation.run_pipeline gpu RUN_DIR      # per GPU
python -m lexicon_validation.run_pipeline status RUN_DIR   # table
python -m lexicon_validation.run_pipeline reset RUN_DIR    # after a stop
```

## Tests

With fake step functions, no GPU or corpus: dependency order; skipping
complete steps; deleting outputs of incomplete steps but never the shared
files; samples failure rebuilds materials; emb store without a registered
model is recreated; stop on failure (driver and worker); a claim made
after `stop` is returned; mfcc_dtw exclusive; heavy-step limit; two
workers never share a job; lost rename; `reset` requeues claims and
clears control files; with a fake clock, the watchdog fails a claim
without status 10 minutes after first seen and a stale heartbeat, and
ignores a claim whose job is `complete`. Plus the tests of code changes 1 and 2.

## Decisions

- The pipeline builds its own materials and samples in
  `lexicon_validation/`; the step-5 verification run in
  `/scratch/mbentum/fiemrok_verify_20261208` is a check only.
- Driver on fancypants; /vol queue rather than Slurm; stop at the first
  failure, no automatic retries; manual reset after a stop.
