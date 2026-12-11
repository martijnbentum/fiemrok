'''MFCC-DTW baseline for the similarity model.

For every token in the similarity-model pair samples (both datasets): 39-dim
MFCCs, z-scored with one pooled frame mean/SD over both datasets, then
per-token mean normalised (cmn). Pair similarity is the negative DTW cost
(1 - cosine per frame pair) divided by the summed sequence lengths. The
similarities are saved in factor_models/ and the similarity model (main
and checks) is fitted with them as outcome. All outcomes (MFCC-DTW, HuBERT
L9 mean and center cosine) are also fitted in SD units of random
different-type pairs, so their word effects are comparable.

Run alone on a host with strict overcommit: WORKERS forked processes, one
BLAS thread each (set OPENBLAS/OMP/MKL_NUM_THREADS=1 before starting).
'''

import json
import multiprocessing as mp
from pathlib import Path
from time import perf_counter as now

import librosa
import numpy as np
from phraser.audio import batch

from . import factor_models as fm
from . import lv_locations, token_features
from . import word_effect as we

CHUNK = 5000
WORKERS = 24
N_BOOTSTRAP = 200
UNITS = None


def output_paths(workspace=lv_locations.workspace):
    '''Return the files run() writes.'''
    directory = Path(workspace) / 'factor_models'
    names = [f'mfcc_dtw_cmn_{c}.npz' for c in we.CONDITIONS]
    return [directory / name for name in names + ['word_effect_mfcc_dtw_cmn.json']]


def run(workspace=lv_locations.workspace):
    '''Compute MFCC-DTW pair similarities and fit the similarity models.
    workspace: validation workspace with the HuBERT L9 pair samples
    Returns the summary dictionary saved as word_effect_mfcc_dtw_cmn.json.
    '''
    t0 = now()
    workspace = Path(workspace)
    cgn = lv_locations.load_phraser_store(workspace=workspace, read_only=True)
    parts, raw = {}, {}
    for condition in we.CONDITIONS:
        part = we.load_dataset_pairs(condition, 'hubert', 9, 'mean',
            workspace)
        rows = np.unique(np.concatenate([part['queries'], part['others']]))
        print(f'{condition}: {len(part["queries"])} pairs, {len(rows)} tokens',
            flush=True)
        parts[condition] = (part, rows)
        raw[condition] = extract(condition, rows, cgn, workspace)
    masks = _drop_missing(parts, raw)
    mu, sd = _pooled_moments(raw)
    print(f'frames pooled; ({now() - t0:.0f}s)', flush=True)
    for condition, (part, rows) in parts.items():
        units = _units(raw[condition], mu, sd)
        raw[condition] = None
        part['mfcc'] = _save_similarity(condition, part, rows, units,
            workspace)
    results = _fit_all(parts, masks, workspace)
    path = output_paths(workspace)[-1]
    with path.open('w') as handle: json.dump(results, handle, indent=1)
    print(f'saved {path} ({now() - t0:.0f}s)', flush=True)
    return results


def extract(condition, rows, cgn, workspace):
    '''Return MFCC matrices (or None) for the selected token rows.'''
    _, items = token_features.load_selected_items(condition, cgn, workspace)
    mats, t0 = [], now()
    for start in range(0, len(rows), CHUNK):
        chunk = [items[r] for r in rows[start:start + CHUNK]]
        try: result = batch.mfcc_batch(chunk, wav2vec2_frames=False,
            workers=WORKERS, cache_on_segment=False)
        except ValueError: result = per_token(chunk)
        mats.extend(None if m is None else m.astype(np.float32)
            for m in result)
        print(f'  {condition} mfcc {len(mats)}/{len(rows)} '
            f'({now() - t0:.0f}s)', flush=True)
    return mats


def per_token(chunk):
    '''MFCCs one segment at a time, None where a segment fails.'''
    tasks = batch._make_tasks(list(enumerate(chunk)), False)
    result = [None] * len(chunk)
    with mp.get_context('fork').Pool(WORKERS) as pool:
        for task_results in pool.map(_safe_task, tasks):
            for index, matrix in task_results: result[index] = matrix
    return result


def _safe_task(task):
    try: return batch._process_audio_task(task)
    except ValueError: pass
    results = []
    for segment in task['segments']:
        try: results.extend(batch._process_audio_task(dict(task,
            segments=[segment])))
        except ValueError as error:
            print(f'    skipped {task["audio"][0]} frames {segment[1:]}: '
                f'{error}', flush=True)
    return results


def _drop_missing(parts, raw):
    '''Drop pairs with a token without MFCCs; return the kept-pair masks.'''
    masks = {}
    for condition, (part, rows) in parts.items():
        missing = rows[[m is None for m in raw[condition]]]
        keep = ~(np.isin(part['queries'], missing)
            | np.isin(part['others'], missing))
        masks[condition] = keep
        drop_pairs(part, keep)
        rows_kept = np.array([m is not None for m in raw[condition]])
        parts[condition] = (part, rows[rows_kept])
        raw[condition] = [m for m in raw[condition] if m is not None]
        print(f'{condition}: {len(missing)} tokens without MFCC, '
            f'{(~keep).sum()} pairs dropped', flush=True)
    return masks


def drop_pairs(part, keep):
    for name in ('queries', 'others', 'stratum', 'similarity',
        'query_types'):
        part[name] = part[name][keep]


def _pooled_moments(raw):
    frames = np.concatenate([m for c in raw for m in raw[c]])
    return frames.mean(0), frames.std(0)


def _units(mats, mu, sd):
    '''z-score, mean-normalise per token and scale frames to unit length.'''
    units = []
    for m in mats:
        z = (m - mu) / sd
        z = z - z.mean(0)
        units.append(z / np.linalg.norm(z, axis=1, keepdims=True))
    return units


def _save_similarity(condition, part, rows, units, workspace):
    local_q = np.searchsorted(rows, part['queries'])
    local_o = np.searchsorted(rows, part['others'])
    t1 = now()
    similarity = dtw_similarity(units, local_q, local_o)
    print(f'{condition} dtw {len(similarity)} pairs ({now() - t1:.0f}s)',
        flush=True)
    path = Path(workspace) / 'factor_models' / f'mfcc_dtw_cmn_{condition}.npz'
    np.savez(path, queries=part['queries'], others=part['others'],
        similarity=similarity, n_frames=np.array([len(u) for u in units]),
        rows=rows)
    return similarity


def _dtw_chunk(pairs):
    result = np.empty(len(pairs))
    for k, (i, j) in enumerate(pairs):
        a, b = UNITS[i], UNITS[j]
        D = librosa.sequence.dtw(C=1 - a @ b.T, backtrack=False)
        result[k] = -D[-1, -1] / (len(a) + len(b))
    return result


def dtw_similarity(units, local_q, local_o):
    '''Negative normalised DTW cost per pair, in forked worker processes.'''
    global UNITS
    UNITS = units
    pairs = np.stack([local_q, local_o], axis=1)
    chunks = np.array_split(pairs, 640)
    with mp.get_context('fork').Pool(WORKERS) as pool:
        return np.concatenate(pool.map(_dtw_chunk, chunks))


def _fit_all(parts, masks, workspace):
    '''Fit MFCC-DTW in raw units and all outcomes in SD units.'''
    ordered = [parts[c][0] for c in we.CONDITIONS]
    random = np.concatenate([p['stratum'] == fm.STRATA.index('different_word')
        for p in ordered])
    mfcc = np.concatenate([p['mfcc'] for p in ordered])
    results = {'mfcc_dtw_cmn': fit_outcome(ordered, mfcc, N_BOOTSTRAP)}
    show('MFCC-DTW cmn (raw units)', results['mfcc_dtw_cmn'])
    outcomes = {'mfcc_dtw_cmn': mfcc,
        'hubert_mean': np.concatenate([p['similarity'] for p in ordered])}
    center = [we.load_dataset_pairs(c, 'hubert', 9, 'center', workspace)
        for c in we.CONDITIONS]
    for part, condition in zip(center, we.CONDITIONS):
        drop_pairs(part, masks[condition])
    outcomes['hubert_center'] = np.concatenate([p['similarity']
        for p in center])
    for name, outcome in outcomes.items():
        scale = outcome[random].std()
        key = f'{name}_sd'
        results[key] = fit_outcome(ordered, outcome / scale, N_BOOTSTRAP,
            checks=())
        results[key]['None']['random_sd'] = float(scale)
        show(f'{name} (SD units, SD={scale:.4f})', results[key])
    return results


def fit_outcome(parts, outcome, n_bootstrap, checks=we.CHECKS):
    '''Fit the similarity model on one outcome, main and checks.'''
    design, centre = we.joint_design(parts)
    weights = we.length_weights(design)
    groups = we._type_groups(parts)
    summaries = {}
    for check in (None,) + tuple(checks):
        fitted = we.check_design(design, parts, centre, check)
        summary = we.fit_word_effect(fitted, outcome, groups, n_bootstrap, 0,
            weights)
        summary.update(check=check, length_weights=weights)
        summaries[str(check)] = summary
    return summaries


def show(label, summaries):
    for check, summary in summaries.items():
        print(f'{label} [{check}] R2={summary["r2"]:.3f}', flush=True)
        for name, value in summary['coefficients'].items():
            if name.startswith('same_type') or name.startswith('word_effect'):
                print(f'  {name:42s} {fm._interval(value)}', flush=True)
