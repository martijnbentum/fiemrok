'''Per-query retrieval precision of words and cross-boundary items.

Companion to word_effect: the outcome is a query's precision@10 instead of
pair similarity. The main outcome is cross-speaker precision@10: the
query's same-speaker neighbours are removed from its saved neighbour list
before the top 10 are scored, so types whose tokens come from few speakers
gain nothing from speaker similarity. Ordinary precision@10 is reported
alongside. Each dataset was searched in its own index; both hold the same
number of types, and joint_retrieval controls for competitor density.
Frequency is left out, as in the similarity model.
'''

import json

import numpy as np

from . import factor_models as fm
from . import lv_locations
from . import word_effect as we
from .neighbour_results import Result


OUTCOMES = ('cross_speaker', 'all')
TOP_K = 10
LENGTH_GROUPS = ((2, 3), (4, 5), (6, 7), (8, None))
AGE_GROUPS = ('age_under_30', 'age_50_plus', 'age_unknown')
REFERENCE_COMPONENT = 'a'


def run_precision_model(model='hubert', layer=9, pooling='mean',
    n_bootstrap=200, seed=0, workspace=lv_locations.workspace, results=None,
    resamples=None, keep_samples=False):
    '''Fit the per-query precision model for one model, layer and pooling.

    model:         hubert or w2v
    layer:         3, 6, 9 or 12
    pooling:       center or mean
    n_bootstrap:   type resamples per dataset for confidence intervals
    seed:          bootstrap seed
    workspace:     validation workspace with the token features
    results:       folder with the neighbour results, also used for the
                   output in factor_models/; defaults to workspace
    resamples:     saved type resamples, see word_effect.fit_word_effect
    keep_samples:  also save the bootstrap estimates
    Returns the summary dict, also saved as JSON.
    '''
    if results is None: results = workspace
    parts = [load_queries(condition, model, layer, pooling, workspace,
        results) for condition in we.CONDITIONS]
    summary = dict(model=model, layer=layer, pooling=pooling, seed=seed,
        n_bootstrap=n_bootstrap)
    for outcome in OUTCOMES:
        summary[outcome] = fit_precision(parts, outcome == 'cross_speaker',
            n_bootstrap, seed, resamples=resamples,
            keep_samples=keep_samples)
    summary['by_length'] = word_effect_by_length(parts, n_bootstrap, seed,
        resamples, keep_samples)
    path = lv_locations.precision_model_path(model, layer, pooling, results)
    fm._save_text(path, json.dumps(summary, indent=1))
    return summary


def load_queries(condition, model, layer, pooling,
    workspace=lv_locations.workspace, results=None):
    '''Return one dataset's features and saved neighbour indices.

    results: folder with the neighbour results; defaults to workspace
    '''
    if results is None: results = workspace
    filename = lv_locations.neighbour_results_path(model, condition, layer,
        pooling, results)
    with Result(filename) as result:
        features = dict(result.features)
        neighbours = result.read(0, len(result))['neighbour_indices']
    types = np.unique(features['label'], return_inverse=True)[1]
    return dict(condition=condition, features=features,
        neighbours=neighbours, types=types)


def precision(features, neighbours, cross_speaker=True, top_k=TOP_K):
    '''Return per-query precision over the first top_k eligible neighbours.

    features:       token feature table
    neighbours:     saved neighbour indices, one row per query
    cross_speaker:  skip neighbours from the query's own speaker
    Returns precision and the number of neighbours scored per query; the
    precision is NaN where no neighbour was eligible.
    '''
    eligible = neighbours >= 0
    safe = np.where(eligible, neighbours, 0)
    if cross_speaker:
        speakers = features['speaker']
        eligible &= speakers[safe] != speakers[:, None]
    scored = eligible & (np.cumsum(eligible, axis=1) <= top_k)
    labels = features['label']
    correct = scored & (labels[safe] == labels[:, None])
    n_scored = scored.sum(axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        values = correct.sum(axis=1) / n_scored
    return np.where(n_scored > 0, values, np.nan), n_scored


def query_terms(features, types, is_word, components):
    '''Return one dataset's per-query predictors before joining.'''
    n = len(types)
    terms = dict(is_word=np.full(n, float(is_word)),
        female=(features['gender'] == 'female').astype(float),
        n_phones=features['n_phones'].astype(float),
        articulation_rate=features['articulation_rate'].astype(float),
        type_n_speakers=_per_type_unique(types, features['speaker']),
        type_n_recordings=_per_type_unique(types, features['recording']))
    age = features['age']
    terms.update(age_under_30=((age > 0) & (age < 30)).astype(float),
        age_50_plus=(age >= 50).astype(float),
        age_unknown=(age == 0).astype(float))
    for component in components:
        if component == REFERENCE_COMPONENT: continue
        terms[f'component_{component}'] = (features['component']
            == component).astype(float)
    return terms


def _per_type_unique(types, values):
    '''Return, per token, the number of distinct values among its type.'''
    pairs = np.unique(np.column_stack([types, np.unique(values,
        return_inverse=True)[1]]), axis=0)
    counts = np.bincount(pairs[:, 0], minlength=types.max() + 1)
    return counts[types].astype(float)


def joint_design(parts, components=None):
    '''Return per-query design columns for both datasets.

    Continuous predictors are centred on the pooled mean, so is_word is the
    precision difference at average values; a missing articulation rate is
    set to the mean and flagged.
    '''
    if components is None:
        components = sorted(set().union(*(set(p['features']['component'])
            for p in parts)))
    columns = [query_terms(p['features'], p['types'],
        p['condition'] == 'word', components) for p in parts]
    design = {name: np.concatenate([c[name] for c in columns])
        for name in columns[0]}
    rate = design['articulation_rate']
    design['articulation_rate_unknown'] = np.isnan(rate).astype(float)
    design['articulation_rate'] = np.nan_to_num(rate, nan=np.nanmean(rate))
    for name in ('n_phones', 'articulation_rate', 'type_n_speakers',
        'type_n_recordings'):
        design[name] = design[name] - design[name].mean()
    return design


def fit_precision(parts, cross_speaker=True, n_bootstrap=200, seed=0,
    rows=None, resamples=None, keep_samples=False):
    '''Fit precision on the joint design with type bootstrap intervals.

    rows: optional per-dataset query masks, e.g. a phone-count group
    Queries without an eligible neighbour are left out.
    '''
    outcome = np.concatenate([precision(p['features'], p['neighbours'],
        cross_speaker)[0] for p in parts])
    design = joint_design(parts)
    keep = np.isfinite(outcome)
    if rows is not None: keep &= np.concatenate(rows)
    return _fit(design, outcome, parts, keep, n_bootstrap, seed, resamples,
        keep_samples)


def fit_outcome(parts, outcome, n_bootstrap=200, seed=0):
    '''Fit a precomputed per-query outcome on the joint design.

    outcome: one value per query, words first, then cross-boundary items;
             NaN rows are left out
    '''
    return _fit(joint_design(parts), outcome, parts, np.isfinite(outcome),
        n_bootstrap, seed)


def _fit(design, outcome, parts, keep, n_bootstrap, seed, resamples=None,
    keep_samples=False):
    '''Fit OLS on the kept rows; resample query types within datasets.'''
    names = [name for name, values in design.items()
        if values[keep].std() > 0]
    X = np.column_stack([np.ones(keep.sum())] +
        [design[name][keep] for name in names])
    names = ['intercept'] + names
    y = outcome[keep]
    coefficients, r2 = fm.fit_ols(X, y, np.ones(len(y)))
    dataset = np.concatenate([np.full(len(p['types']), i)
        for i, p in enumerate(parts)])[keep]
    types = np.concatenate([p['types'] for p in parts])[keep]
    groups = [(dataset == i, types[dataset == i]) for i in range(len(parts))]
    samples = [fm.fit_ols(X, y, weights)[0] for weights in
        we.bootstrap_weights(groups, len(y), n_bootstrap, seed, resamples)]
    means = {p['condition']: float(np.mean(outcome[_dataset_rows(parts, i)
        & keep])) for i, p in enumerate(parts)}
    summary = dict(r2=float(r2), n=int(keep.sum()), mean_precision=means,
        coefficients=fm._with_intervals(names, coefficients, samples))
    if keep_samples:
        summary['samples'] = {name: [float(sample[i]) for sample in samples]
            for i, name in enumerate(names)}
    return summary


def _dataset_rows(parts, index):
    return np.concatenate([np.full(len(p['types']), i == index)
        for i, p in enumerate(parts)])


def word_effect_by_length(parts, n_bootstrap=200, seed=0, resamples=None,
    keep_samples=False):
    '''Return the cross-speaker is_word estimate per phone-count group.'''
    result = {}
    for low, high in LENGTH_GROUPS:
        if high is None: high = np.inf
        rows = [(p['features']['n_phones'] >= low)
            & (p['features']['n_phones'] <= high) for p in parts]
        fit = fit_precision(parts, True, n_bootstrap, seed, rows, resamples,
            keep_samples)
        name = f'{low}+' if high == np.inf else f'{low}-{high}'
        result[name] = dict(n=fit['n'], mean_precision=fit['mean_precision'],
            is_word=fit['coefficients']['is_word'])
        if keep_samples:
            result[name]['is_word_samples'] = fit['samples']['is_word']
    return result


def format_summary(summary):
    '''Return a readable text summary of run_precision_model output.'''
    lines = [f"precision@10, {summary['model']} layer {summary['layer']} "
        f"{summary['pooling']}"]
    for outcome in OUTCOMES:
        fit = summary[outcome]
        means = ', '.join(f'{k} {v:.3f}'
            for k, v in fit['mean_precision'].items())
        lines.append(f"{outcome}: n={fit['n']}, R2={fit['r2']:.3f}, "
            f'mean {means}')
        for name, value in fit['coefficients'].items():
            lines.append(f'  {name:26s} {fm._interval(value)}')
    lines.append('is_word by phone count (cross-speaker):')
    for name, value in summary['by_length'].items():
        lines.append(f"  {name:6s} n={value['n']:7d} "
            f"{fm._interval(value['is_word'])}")
    return '\n'.join(lines)
