'''Homophone control for the word effect in similarity and precision@10.

Homophones are word types with different labels and the same most common
phone string. The word-effect models leave them out (similarity) or count
them as wrong neighbours (precision). This control fits both models with
homophones included and leaves the models themselves unchanged; see
docs/word_effect.md.
'''

import json

import numpy as np

from . import factor_models as fm
from . import joint_retrieval as jr
from . import lv_locations
from . import pair_features as pf
from . import precision_model as pm
from . import word_effect as we
from .neighbour_results import Result


GAIN = 'homophone'
VARIANTS = ('skipped', 'correct')


def run_homophone_control(model='hubert', layer=9, pooling='mean',
    n_bootstrap=200, seed=0, workspace=lv_locations.workspace):
    '''Fit the homophone control for one model, layer and pooling.

    Needs the pair samples, the neighbour results and the joint neighbours.
    Returns the summary dict, also saved as JSON in factor_models/.
    '''
    pairs = [load_pairs(condition, model, layer, pooling, workspace)
        for condition in we.CONDITIONS]
    queries = [pm.load_queries(condition, model, layer, pooling, workspace)
        for condition in we.CONDITIONS]
    joint = jr.load_joint_neighbours(lv_locations.joint_neighbours_path(
        model, layer, pooling, workspace))
    summary = dict(model=model, layer=layer, pooling=pooling, seed=seed,
        n_bootstrap=n_bootstrap,
        similarity=similarity_control(pairs, n_bootstrap, seed),
        precision=precision_control(queries, joint, n_bootstrap, seed))
    path = lv_locations.homophone_control_path(model, layer, pooling,
        workspace)
    fm._save_text(path, json.dumps(summary, indent=1))
    return summary


# similarity

def load_pairs(condition, model, layer, pooling,
    workspace=lv_locations.workspace):
    '''Return word_effect.load_dataset_pairs plus the homophone pairs.'''
    part = we.load_dataset_pairs(condition, model, layer, pooling, workspace)
    pairs = fm.load_pairs(condition, part['features'], workspace=workspace)
    rows = pairs['stratum'] == fm.STRATA.index('homophone')
    queries, others = pairs['queries'][rows], pairs['others'][rows]
    filename = lv_locations.neighbour_results_path(model, condition, layer,
        pooling, workspace)
    with Result(filename) as result:
        similarity = fm.cosine(np.array(result.vectors), queries, others)
    types = np.unique(part['features']['label'], return_inverse=True)[1]
    extra = dict(queries=queries, others=others,
        stratum=pairs['stratum'][rows], similarity=similarity,
        query_types=types[queries])
    return dict(part, **{name: np.concatenate([part[name], values])
        for name, values in extra.items()})


def similarity_control(parts, n_bootstrap=200, seed=0):
    '''Fit the word-effect model with a homophone term.

    parts: load_pairs output for words and cross-boundary items
    one_term:   one homophone term for all lengths
    by_length:  one term per phone-count group, averaged with the length
                weights of the same-type terms; NaN when a group has no
                homophones
    Each fit gets homophone, the gain of homophone pairs over unrelated
    pairs, and homophone_share, that gain over the same-type gain for words.
    '''
    design, centre = we.joint_design(parts)
    weights = we.length_weights(design)
    is_homophone = np.concatenate([homophone_pairs(part) for part in parts])
    n_phones = np.concatenate([p['features']['n_phones'][p['queries']]
        for p in parts])
    design['other_type_distance'] = np.where(is_homophone, 0,
        design['other_type_distance'])
    columns = {we._grouped_name(GAIN, (low, high)): is_homophone
        & (n_phones >= low) & (n_phones <= high)
        for low, high in we.LENGTH_GROUPS}
    terms = dict(one_term={GAIN: is_homophone}, by_length={name: column
        for name, column in columns.items() if column.any()})
    similarity = np.concatenate([part['similarity'] for part in parts])
    groups = we._type_groups(parts)
    summary = dict(distance_centre=centre, length_weights=weights,
        n_homophone_pairs=int(is_homophone.sum()))
    for name, homophone_terms in terms.items():
        fit = we.fit_word_effect(dict(design, **homophone_terms), similarity,
            groups, n_bootstrap, seed, weights, keep_samples=True)
        summary[name] = add_homophone_share(fit, weights)
    return summary


def homophone_pairs(part):
    '''Return a mask of homophone pairs; cross-boundary items have none.'''
    if part['condition'] != 'word':
        return np.zeros(len(part['queries']), dtype=bool)
    return pf.same_form_different_label(part['features'], part['queries'],
        part['others'])


def add_homophone_share(fit, weights):
    '''Add the overall homophone gain and its share to a fit.'''
    samples = fit.pop('samples')
    values = {name: np.array([value['estimate'], *samples[name]])
        for name, value in fit['coefficients'].items()}
    if GAIN not in values:
        values[GAIN] = sum(weight * values.get(we._grouped_name(GAIN, group),
            np.full(len(samples['same_type']) + 1, np.nan))
            for weight, group in zip(weights, we.LENGTH_GROUPS))
    values['homophone_share'] = values[GAIN] / values['same_type_words']
    names = [GAIN, 'homophone_share']
    added = np.array([values[name] for name in names])
    fit['coefficients'].update(fm._with_intervals(names, added[:, 0],
        added[:, 1:].T))
    return fit


# precision

def precision_control(parts, joint, n_bootstrap=200, seed=0):
    '''Refit cross-speaker precision@10 with homophones not counted wrong.

    parts: precision_model.load_queries output for both datasets
    joint: joint_retrieval.load_joint_neighbours output
    skipped:  homophone neighbours are skipped, the next neighbour counts
    correct:  homophone neighbours count as correct
    word_precision compares words with and without a homophone.
    '''
    forms = [dict(p, features=dict(p['features'], label=word_forms(p)))
        for p in parts]
    own = [(p['features'], f['features'], p['neighbours'])
        for p, f in zip(parts, forms)]
    both = [(jr.joint_features(parts), jr.joint_features(forms),
        joint['neighbours'])]
    has_homophone = labels_with_homophone(parts[0]['features']['label'],
        forms[0]['features']['label'])
    summary = dict(n_homophone_queries=int(has_homophone.sum()),
        word_precision={})
    for index, searches in (('own_index', own), ('joint_index', both)):
        outcomes = {variant: np.concatenate([score(*search, variant)
            for search in searches]) for variant in ('wrong',) + VARIANTS}
        summary[index] = {variant: pm.fit_outcome(parts, outcomes[variant],
            n_bootstrap, seed) for variant in VARIANTS}
        summary['word_precision'][index] = {variant: dict(
            homophones=float(np.nanmean(words[has_homophone])),
            other_words=float(np.nanmean(words[~has_homophone])))
            for variant, words in ((v, y[:len(has_homophone)])
            for v, y in outcomes.items())}
    return summary


def word_forms(part):
    '''Return each token's type as a phone string.'''
    if part['condition'] != 'word': return part['features']['label']
    return pf.modal_forms(part['features']).astype(str)


def labels_with_homophone(labels, forms):
    '''Return a token mask: another label has the same form.'''
    pairs = np.unique(np.column_stack([np.unique(forms,
        return_inverse=True)[1], np.unique(labels, return_inverse=True)[1]]),
        axis=0)
    n_labels = np.bincount(pairs[:, 0])
    return n_labels[np.unique(forms, return_inverse=True)[1]] > 1


def score(features, form_features, neighbours, variant):
    '''Return cross-speaker precision@10 per query for one variant.

    form_features: features with the phone string as label
    '''
    neighbours = neighbours.astype(np.int64)
    if variant == 'correct': features = form_features
    if variant == 'skipped':
        homophone = pf.same_form_different_label(features,
            np.arange(len(neighbours)), neighbours, form_features['label'])
        neighbours = np.where(homophone, -1, neighbours)
    return pm.precision(features, neighbours)[0]
