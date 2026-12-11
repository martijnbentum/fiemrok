'''Compare step 200 000 with the workspace's own 200 000 results.

All other checkpoints wait until this comparison passes. See
docs/PLAN_checkpoint_word_effect.md, "Consistency check at 200 000".
'''

import json
from pathlib import Path

import h5py
import numpy as np

from .. import factor_models as fm
from .. import lv_locations
from .. import precision_model as pm
from .. import vector_indices
from .. import word_effect as we
from ..embeddings import MODELS
from ..pipeline_steps import require, selected_keys
from .vectors import COLLAR, LAYER, POOLINGS, REFERENCE_STEP, vector_paths


MIN_MEDIAN_COSINE = .9999
MAX_NORM_DIFFERENCE = .001
MAX_TERM_DIFFERENCE = .002


def consistency_path(model, workspace=lv_locations.workspace):
    '''Return the report comparing step 200 000 with the workspace.'''
    root = lv_locations.checkpoint_root(model, workspace)
    return root / f'consistency_{REFERENCE_STEP}.json'


def check_consistency(model, workspace=lv_locations.workspace):
    '''Compare the new 200 000 results with the workspace's; raise if off.

    Gated: median cosine of the vectors, median ratio of the raw norms and
    every similarity-model coefficient. Precision, scored neighbours and
    same-type ranks are only reported. All values are saved first.
    '''
    report = dict(vectors={}, word_effect={}, precision={})
    failures = []
    for pooling in POOLINGS:
        for condition in we.CONDITIONS:
            values = _compare_vectors(model, condition, pooling, workspace)
            name = f'{condition}_{pooling}'
            report['vectors'][name] = values
            if not values['cosine_median'] >= MIN_MEDIAN_COSINE:
                failures.append(f'{name} cosine {values["cosine_median"]}')
            if not (abs(values['norm_ratio_median'] - 1)
                <= MAX_NORM_DIFFERENCE):
                failures.append(f'{name} norm {values["norm_ratio_median"]}')
        for check in (None,) + we.CHECKS:
            values = _compare_terms(model, pooling, check, workspace)
            name = f'{check or "main"}_{pooling}'
            report['word_effect'][name] = values
            failures += [f'{name} {term} {value:+.5f}'
                for term, value in values.items()
                if not abs(value) <= MAX_TERM_DIFFERENCE]
        report['precision'][pooling] = _compare_precision(model, pooling,
            workspace)
    report['failures'] = failures
    fm._save_text(consistency_path(model, workspace),
        json.dumps(report, indent=1))
    require(not failures, f'outside tolerance: {"; ".join(failures)}')


def _compare_vectors(model, condition, pooling, workspace):
    '''Compare vectors and raw norms with the workspace's, per token.'''
    new, _, norms = vector_paths(model, REFERENCE_STEP, condition, pooling,
        workspace)
    old = Path(workspace) / 'svs_data' / new.name
    cosine = np.einsum('ij,ij->i', np.load(new).astype(np.float64),
        np.load(old))
    ratio = np.load(norms) / np.linalg.norm(_stored_vectors(model, condition,
        pooling, workspace), axis=1)
    return dict(cosine_median=float(np.median(cosine)),
        cosine_p1=float(np.percentile(cosine, 1)),
        cosine_min=float(cosine.min()),
        norm_ratio_median=float(np.median(ratio)),
        norm_ratio_p1=float(np.percentile(ratio, 1)),
        norm_ratio_p99=float(np.percentile(ratio, 99)))


def _stored_vectors(model, condition, pooling, workspace):
    '''Return the workspace's pooled vectors before normalisation.'''
    cgn = lv_locations.load_phraser_store(workspace=workspace,
        read_only=True)
    store = lv_locations.load_echoframe_store(model, condition,
        materials_path=cgn.path, workspace=workspace)
    metadatas = vector_indices.load_metadata_layer(store, LAYER,
        selected_keys(condition, workspace), MODELS[model][0], COLLAR)
    return vector_indices.load_speech_vectors(store, metadatas, pooling)


def _compare_terms(model, pooling, check, workspace):
    '''Return new minus stored estimates of one similarity-model fit.'''
    results = lv_locations.checkpoint_dir(model, REFERENCE_STEP, workspace)
    new, old = [json.loads(lv_locations.word_effect_path(model, LAYER,
        pooling, root, check).read_text())['coefficients']
        for root in (results, workspace)]
    require(new.keys() == old.keys(), f'{check} {pooling}: terms differ')
    return {term: new[term]['estimate'] - old[term]['estimate']
        for term in old}


def _compare_precision(model, pooling, workspace):
    '''Compare per-query precision, scored neighbours and ranks.'''
    results = lv_locations.checkpoint_dir(model, REFERENCE_STEP, workspace)
    roots = (results, workspace)
    report = {}
    for condition in we.CONDITIONS:
        parts = [pm.load_queries(condition, model, LAYER, pooling, workspace,
            root) for root in roots]
        ranks = []
        for root in roots:
            path = lv_locations.neighbour_results_path(model, condition,
                LAYER, pooling, root)
            with h5py.File(path, 'r') as handle:
                ranks.append(handle['same_type_ranks'][:])
        report[condition] = dict(same_ranks=float(np.mean(ranks[0]
            == ranks[1])))
        for outcome in pm.OUTCOMES:
            (new, n_new), (old, n_old) = [pm.precision(part['features'],
                part['neighbours'], outcome == 'cross_speaker')
                for part in parts]
            report[condition][outcome] = dict(
                same_precision=float(np.mean((new == old)
                | (np.isnan(new) & np.isnan(old)))),
                same_n_scored=float(np.mean(n_new == n_old)),
                mean_new=float(np.nanmean(new)),
                mean_old=float(np.nanmean(old)))
    models = [json.loads(lv_locations.precision_model_path(model, LAYER,
        pooling, root).read_text()) for root in roots]
    report['is_word'] = {outcome: dict(zip(('new', 'old'),
        [m[outcome]['coefficients']['is_word']['estimate'] for m in models]))
        for outcome in pm.OUTCOMES}
    return report
