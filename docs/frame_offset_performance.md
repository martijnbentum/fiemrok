# Frame-offset timing on Rarity, 18 November 2026

The current implementation projects to **about 29–31 hours for one word
condition** on Rarity. Using 16 BLAS threads instead of the default 32
projects to **about 24 hours**. These are sample extrapolations, not timings
of a completed condition; allow additional margin for changing server load
and audio-cache behaviour.

## Checks and environment

- Fiemrok checkout: `9801436`, both locally and remotely.
- All **251 tests passed locally**, in 8.112 seconds.
- All **251 tests passed on Rarity**, in 4.828 seconds.
- Echoframe `0.1.195` (`f87aa63`), speech-vector-search `0.1.27`
  (`2cc7505`), Phraser `0.3.13`, and to-vector `0.1.53`.
- Rarity (`mlp03`): Tesla V100-PCIE-16GB; both GPUs idle before testing.
  The benchmark used one GPU and no competing benchmark process.
- NumPy OpenBLAS defaulted to 32 threads; PyTorch defaulted to 16.
  The 16-thread trial kept PyTorch at 16 and limited BLAS to 16.

## What was timed

The candidate index was `hubert_word_5675_6_mean`: **175,925 tokens**, 5,675
types, 31 tokens per type, and 768 dimensions. Queries were individual
HuBERT layer-6 frames against the fixed mean-pooled candidate index.

Settings were the current defaults: offsets −100 through +100, 20 ms
stride, 2,000 ms base collar per side, retrieval batch size 32, 30 non-self
neighbours, all 31 same-type ranks and similarities, and LZF HDF5 output.
The audio window includes another 2,000 ms per side for the requested
offset range. Inference used the existing single-token implementation.

The confirmation sample contained 64 randomly chosen tokens, selected
without replacement using `np.random.default_rng(20261118).choice`.
They supplied 12,836 valid frame queries out of 12,864 possible positions;
two tokens had recording-boundary exclusions. Every query searched the
**complete candidate index**.

The timing harness called the current `write_frame_offsets` function. It
substituted only that function's token-loop enumeration to visit the sampled
rows at their original token indices, preserving the full ordered selection,
type mapping, exclusions, and output dimensions. It timed audio loading,
inference and transfer to NumPy, frame selection, cosine scoring, neighbour
selection, same-type ranking, and HDF5 row writes. Production results were
not modified. Temporary result files were removed after each run.

Index/store/model loading and GPU warmup were outside the per-token timings.
On the initial 64-token confirmation, index loading took 2.39 seconds,
opening materials and loading the sampled annotations took 8.80 seconds,
and model loading took 0.37 seconds. Loading all selected annotations was
not measured. Sample annotation objects were already loaded before timing.

## Measured results

The final trials wrote to temporary directories under the production
`lexicon_validation/frame_offsets/` directory on NFS. The default setting
was repeated after the 16-thread trial to check order/cache effects.

| Trial | BLAS threads | Mean seconds/token | Projected hours/condition |
| --- | ---: | ---: | ---: |
| Default | 32 | 0.5862 | 28.65 |
| Limited | 16 | 0.4904 | 23.96 |
| Default repeat | 32 | 0.5835 | 28.52 |

Projection: mean measured token time × 175,925 / 3,600. Whole-writer trial
times were 38.34, 32.05, and 37.95 seconds, respectively; those totals also
include one-time identity/mapping/output setup and closing.

An earlier 64-token trial on local scratch disk projected to 31.03 hours
at defaults and 24.21 hours at 16 threads. It included slower audio reads.
The NFS results do not indicate an output-filesystem bottleneck in this
small sample. Long-run cache, storage, thermal and load effects remain
unmeasured. These results should not be assumed to apply identically to
Wav2Vec 2.0, other layers, or cross-boundary conditions.

Time breakdown for the repeated default NFS trial:

| Work | Seconds/token | Share |
| --- | ---: | ---: |
| Audio loading | 0.0028 | 0.5% |
| GPU inference and transfer to NumPy | 0.0293 | 5.0% |
| Remaining query-generation work | 0.0010 | 0.2% |
| Cosine scoring | 0.1104 | 18.9% |
| Top-neighbour selection | 0.1089 | 18.7% |
| Same-type ranks | 0.3203 | 54.9% |
| Writing and remaining per-token overhead | 0.0109 | 1.9% |

The 16-thread trial reduced overall time by about 16% relative to the
repeated default. Scoring itself was slightly slower, but neighbour and
rank processing became faster. This is consistent with less interference
from the BLAS worker pool during subsequent CPU work; that explanation
was not separately profiled.

## Implications for the proposed changes

**Frame skipping offers the larger expected reduction.** Keeping offsets
0 and ±1, ±3, …, ±99 gives 101 positions instead of 201. Holding measured
query-generation time fixed and scaling the remaining per-token work by
101/201 projects to about **15.1 hours at defaults**, or **12.8 hours with
16 BLAS threads**. These are projections; `frame_gap` has not been
implemented or benchmarked. Invalid edge positions and fixed overhead
mean the reduction will not be exactly proportional.

**GPU separation has limited potential for one condition.** Inference and
transfer account for about 5–6% of measured time. Even perfect overlap of
all query generation with retrieval would project to about 26.9 hours at
defaults or 22.4 hours with 16 BLAS threads: roughly a 6–7% saving before
any extra scheduling or storage cost. Running two sequential stages alone
does not remove either stage's work. Separating stages could still help
with batching, restarts, or reuse across conditions, but those benefits
were not tested here.

For a shorter single-condition run, use the measured 16-thread setting
first and prioritize `frame_gap` over GPU separation:

```python
from threadpoolctl import threadpool_limits
from lexicon_validation.frame_offset_evaluation import evaluate_selection

with threadpool_limits(limits=16, user_api='blas'):
    evaluate_selection('hubert', 6, 'mean', 'word', output_path, gpu=True)
```

No pipeline defaults were changed. The temporary timing harness and raw
NFS measurements are available in
`/tmp/fiemrok-frame-benchmark-20261118/` locally and on Rarity; temporary
directories are not a permanent archive.
