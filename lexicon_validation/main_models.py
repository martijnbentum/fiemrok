'''Main models of the word effect: one row per query token.

The models are defined in docs/PLAN_word_effect_models.md:

    gain      ~ is_word + component + (1 | type) + (1 | speaker)
    precision ~ is_word + component + (1 | type) + (1 | speaker)

Python builds the per-query table (gain, cross-speaker precision@10 in the
own index and in the joint index); the R script r/fit_main_models.R fits
the mixed models with lme4, plus an OLS check with standard errors
clustered on type and speaker, and writes the summary as JSON.
'''

import csv
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from . import lv_locations
from .neighbour_results import Result


CONDITIONS = ('word', 'cross_boundary')
TOP_K = 10
OUTCOMES = ('gain', 'precision', 'precision_joint')
COLUMNS = ('dataset', 'is_word', 'type', 'speaker', 'component', 'gain',
    'precision', 'n_scored', 'precision_joint', 'n_scored_joint')
R_SCRIPT = Path(__file__).parent / 'r' / 'fit_main_models.R'


def run_main_models(model='hubert', layer=9, pooling='mean',
    workspace=lv_locations.workspace):
    '''Build the query table, fit the main models and save the summary.

    model:     hubert or w2v
    layer:     3, 6, 9 or 12
    pooling:   center or mean
    workspace: validation workspace with neighbour results, token features
               and the joint neighbours; output goes to results/main/
    Returns the summary dict.
    '''
    table = query_table(model, layer, pooling, workspace)
    table_path = lv_locations.query_table_path(model, layer, pooling,
        workspace)
    save_table(table_path, table)
    path = lv_locations.main_models_path(model, layer, pooling, workspace)
    summary = fit(table_path, path)
    return summary


def load_queries(condition, model, layer, pooling,
    workspace=lv_locations.workspace, vectors=False):
    '''Return one dataset's features, saved neighbour indices and type ids.

    vectors: also return the pooled vectors (L2-normalised, row order)
    '''
    filename = lv_locations.neighbour_results_path(model, condition, layer,
        pooling, workspace)
    with Result(filename) as result:
        part = dict(condition=condition, features=dict(result.features),
            neighbours=result.read(0, len(result))['neighbour_indices'])
        if vectors: part['vectors'] = np.array(result.vectors)
    part['types'] = np.unique(part['features']['label'],
        return_inverse=True)[1]
    return part


def query_table(model, layer, pooling, workspace=lv_locations.workspace):
    '''Return the per-query columns of both datasets, words first.'''
    parts = [load_queries(c, model, layer, pooling, workspace, vectors=True)
        for c in CONDITIONS]
    joint = load_joint_neighbours(lv_locations.joint_neighbours_path(model,
        layer, pooling, workspace))
    if list(joint['sizes']) != [len(p['types']) for p in parts]:
        raise ValueError('joint neighbours do not match the datasets')
    joint_precision, joint_scored = precision(joint_features(parts),
        joint['neighbours'].astype(np.int64))
    columns, start = [], 0
    for part in parts:
        f, n = part['features'], len(part['types'])
        values, scored = precision(f, part['neighbours'])
        rows = slice(start, start + n)
        columns.append(dict(dataset=np.full(n, part['condition']),
            is_word=np.full(n, int(part['condition'] == 'word')),
            type=np.char.add(f"{part['condition']}:",
                f['label'].astype(str)),
            speaker=f['speaker'].astype(str),
            component=f['component'].astype(str),
            gain=gain(part['vectors'], part['types'], f['speaker']),
            precision=values, n_scored=scored,
            precision_joint=joint_precision[rows],
            n_scored_joint=joint_scored[rows]))
        start += n
    return {name: np.concatenate([c[name] for c in columns])
        for name in COLUMNS}


def gain(vectors, types, speakers, chunk=8192):
    '''Return per query the cross-speaker same-type gain in cosine.

    vectors:  L2-normalised vectors of one dataset, so a mean cosine is the
              dot product with the mean vector of the set
    types:    type id per row
    speakers: speaker per row
    gain = mean cosine to the other tokens of the query's type from other
    speakers - mean cosine to all tokens of other types from other speakers.
    NaN where no same-type token from another speaker exists.
    '''
    speakers = np.unique(speakers, return_inverse=True)[1]
    cells = np.unique(np.column_stack([types, speakers]), axis=0,
        return_inverse=True)[1].ravel()
    type_sum, type_n = _group_sums(vectors, types)
    speaker_sum, speaker_n = _group_sums(vectors, speakers)
    cell_sum, cell_n = _group_sums(vectors, cells)
    total, n_total = vectors.sum(axis=0, dtype=np.float64), len(vectors)
    result = np.empty(len(vectors))
    for start in range(0, len(vectors), chunk):
        rows = slice(start, start + chunk)
        t, s, c = types[rows], speakers[rows], cells[rows]
        query = vectors[rows].astype(np.float64)
        same = type_sum[t] - cell_sum[c]
        n_same = type_n[t] - cell_n[c]
        other = total - type_sum[t] - speaker_sum[s] + cell_sum[c]
        n_other = n_total - type_n[t] - speaker_n[s] + cell_n[c]
        with np.errstate(invalid='ignore', divide='ignore'):
            result[rows] = (np.einsum('ij,ij->i', query, same) / n_same
                - np.einsum('ij,ij->i', query, other) / n_other)
    return result


def _group_sums(vectors, groups):
    '''Return float64 vector sums and row counts per group id.'''
    n_groups = groups.max() + 1
    order = np.argsort(groups, kind='stable')
    ordered = groups[order]
    starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
    sums = np.zeros((n_groups, vectors.shape[1]))
    sums[ordered[starts]] = np.add.reduceat(
        vectors[order].astype(np.float64), starts, axis=0)
    return sums, np.bincount(groups, minlength=n_groups)


def precision(features, neighbours, top_k=TOP_K):
    '''Return per-query cross-speaker precision over the first top_k
    neighbours from other speakers, and the number scored.

    features:   label and speaker per row
    neighbours: saved neighbour indices, one row per query; -1 is empty
    Precision is NaN where no neighbour from another speaker was saved.
    '''
    eligible = neighbours >= 0
    safe = np.where(eligible, neighbours, 0)
    speakers = features['speaker']
    eligible &= speakers[safe] != speakers[:, None]
    scored = eligible & (np.cumsum(eligible, axis=1) <= top_k)
    labels = features['label']
    correct = scored & (labels[safe] == labels[:, None])
    n_scored = scored.sum(axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        values = correct.sum(axis=1) / n_scored
    return np.where(n_scored > 0, values, np.nan), n_scored


def build_joint_neighbours(model='hubert', layer=9, pooling='mean',
    top_k=30, batch_size=512, device='cpu', overwrite=False,
    workspace=lv_locations.workspace):
    '''Search all tokens of both datasets in one index and save neighbours.

    top_k:      neighbours saved per query
    batch_size: queries scored at once
    device:     torch device for scoring, cpu or cuda
    overwrite:  rebuild an existing file
    Rows follow word tokens, then cross-boundary tokens, each in their
    vector-index order. Returns the saved arrays.
    '''
    from speech_vector_search import gpu_search
    path = lv_locations.joint_neighbours_path(model, layer, pooling,
        workspace)
    if path.exists() and not overwrite: return load_joint_neighbours(path)
    vectors, sizes = [], []
    for condition in CONDITIONS:
        filename = lv_locations.neighbour_results_path(model, condition,
            layer, pooling, workspace)
        with Result(filename) as result:
            vectors.append(np.array(result.vectors))
        sizes.append(len(vectors[-1]))
    vectors = np.concatenate(vectors)
    scorer = gpu_search.GpuScorer(vectors, device=device)
    neighbours = np.empty((len(vectors), top_k), dtype=np.int32)
    similarities = np.empty((len(vectors), top_k), dtype=np.float32)
    for start, scores in scorer.cosine_batches(vectors, batch_size):
        stop = start + len(scores)
        rows, values = gpu_search.k_nearest_neighbours_rows(scores, top_k,
            np.arange(start, stop))
        neighbours[start:stop], similarities[start:stop] = rows, values
    arrays = dict(neighbours=neighbours, similarities=similarities,
        sizes=np.array(sizes), conditions=np.array(CONDITIONS))
    _save_npz(path, arrays)
    return arrays


def load_joint_neighbours(path):
    with np.load(path) as saved: return {k: saved[k] for k in saved.files}


def joint_features(parts):
    '''Return label and speaker columns over both datasets' tokens.

    Labels are prefixed with the dataset, so a type is only correct within
    its own dataset.
    '''
    labels = [np.char.add(f"{p['condition']}:", p['features']['label']
        .astype(str)) for p in parts]
    speakers = [p['features']['speaker'] for p in parts]
    return dict(label=np.concatenate(labels),
        speaker=np.concatenate(speakers))


def save_table(path, table):
    '''Write the query table as CSV; NaN is written as NA.'''
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', newline='', dir=path.parent,
        prefix=f'.{path.name}.', delete=False) as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for row in zip(*(table[name] for name in COLUMNS)):
            writer.writerow([_csv_value(value) for value in row])
    Path(handle.name).replace(path)


def _csv_value(value):
    if isinstance(value, (float, np.floating)):
        return 'NA' if np.isnan(value) else repr(float(value))
    return value


def fit(table_path, output_path):
    '''Fit the main models in R and return the summary dict.'''
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['Rscript', str(R_SCRIPT), str(table_path),
        str(output_path)], check=True)
    return json.loads(output_path.read_text())


def _save_npz(path, arrays):
    '''Write arrays via a temporary file so failures leave no output.'''
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.',
        suffix='.npz', delete=False) as handle:
        np.savez(handle, **arrays)
    Path(handle.name).replace(path)


def format_summary(summary):
    '''Return a readable text summary of the main-model output.'''
    lines = []
    for outcome in OUTCOMES:
        fit = summary[outcome]
        means = ', '.join(f'{k} {v:.4f}' for k, v in fit['raw_mean'].items())
        lines.append(f"{outcome}: n={fit['n']}, types {fit['n_types']}, "
            f"speakers {fit['n_speakers']}; raw mean {means}")
        for name in ('(Intercept)', 'is_word'):
            value = fit['mixed']['fixed'][name]
            lines.append(f"  mixed {name:12s} {value['estimate']:+.4f} "
                f"[{value['ci_low']:+.4f}, {value['ci_high']:+.4f}]")
        value = fit['mixed']['word_mean']
        lines.append(f"  mixed {'word_mean':12s} {value['estimate']:+.4f} "
            f"[{value['ci_low']:+.4f}, {value['ci_high']:+.4f}]")
        value = fit['lm']['fixed']['is_word']
        lines.append(f"  lm    {'is_word':12s} {value['estimate']:+.4f} "
            f"[{value['ci_low']:+.4f}, {value['ci_high']:+.4f}]")
        value = fit['comparison']
        lines.append(f"  lrt   delta AIC {value['delta_aic']:+.1f}, "
            f"chisq({value['df']}) {value['chisq']:.1f}, p {value['p']:.2g}")
        variances = ', '.join(f'{k} {v:.5f}'
            for k, v in fit['mixed']['variance'].items())
        lines.append(f'  variance: {variances}')
    return '\n'.join(lines)
