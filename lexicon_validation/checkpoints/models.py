'''Word-effect and precision models of one pretraining checkpoint.

The same models as for the 200 000 checkpoint, on the workspace's pair
samples and token features. All checkpoints use the same type resamples.
See docs/PLAN_checkpoint_word_effect.md.
'''

from pathlib import Path

import numpy as np

from .. import factor_models as fm
from .. import lv_locations
from .. import precision_model as pm
from .. import token_features
from .. import word_effect as we
from ..neighbour_helper import fingerprint
from ..pipeline_steps import require, sha256_file
from .vectors import LAYER, POOLINGS, index_name, vector_paths


N_TOKENS = 31
N_BOOTSTRAP = 200


# shared resamples

def type_resamples(n_types, n_bootstrap, seed=0):
    '''Return drawn type ids per dataset, one row per bootstrap.

    n_types:  number of types per dataset, in word_effect.CONDITIONS order
    Draws as word_effect does from the same seed. Type ids follow the
    sorted labels, as in word_effect and precision_model.
    '''
    generator = np.random.default_rng(seed)
    ids = [np.empty((n_bootstrap, n), dtype=np.uint16) for n in n_types]
    for b in range(n_bootstrap):
        for drawn, n in zip(ids, n_types):
            drawn[b] = generator.integers(n, size=n)
    return ids


def load_resamples(model, workspace=lv_locations.workspace):
    '''Return the saved type ids per dataset, for the models' resamples.'''
    with np.load(lv_locations.resamples_path(model, workspace)) as saved:
        return [saved[condition] for condition in we.CONDITIONS]


def prepare(model, workspace=lv_locations.workspace):
    '''Check the shared inputs and save the type resamples.'''
    workspace = Path(workspace)
    arrays, n_types = {}, []
    for condition in we.CONDITIONS:
        paths = [lv_locations.pair_sample_path(condition, workspace),
            lv_locations.token_features_path(condition, workspace),
            lv_locations.neighbour_mapping_path(condition, workspace)]
        for pooling in POOLINGS:
            name = index_name(model, condition, pooling, workspace)
            paths.append(workspace / 'svs_data' / f'{name}.json')
        for path in paths: require(path.exists(), f'missing {path}')
        features = token_features.load_token_features(condition,
            workspace=workspace)
        labels, counts = np.unique(features['label'], return_counts=True)
        require(set(counts) == {N_TOKENS},
            f'{condition} types do not all have {N_TOKENS} tokens')
        with np.load(paths[0]) as pairs:
            highest = max(pairs['queries'].max(), pairs['others'].max())
        require(highest < counts.sum(), f'{condition} pairs outside selection')
        n_types.append(len(labels))
        arrays[f'{condition}_labels'] = fingerprint(features['label'])
    arrays.update(zip(we.CONDITIONS, type_resamples(n_types, N_BOOTSTRAP)))
    fm._save_npz(lv_locations.resamples_path(model, workspace),
        dict(arrays, seed=0, n_bootstrap=N_BOOTSTRAP, n_types=n_types))


# models

def pair_cosines_path(model, step, workspace=lv_locations.workspace):
    '''Return one checkpoint's cosines of the fixed pair samples.'''
    directory = lv_locations.checkpoint_dir(model, step, workspace)
    return directory / 'factor_models' / 'pair_cosines.npz'


def pair_cosines(model, step, workspace=lv_locations.workspace):
    '''Save the cosine of every sampled pair, all strata, in pair order.'''
    arrays = {}
    for condition in we.CONDITIONS:
        path = lv_locations.pair_sample_path(condition, workspace)
        arrays[f'{condition}_pairs_sha256'] = sha256_file(path)
        with np.load(path) as pairs:
            queries, others = pairs['queries'], pairs['others']
        for pooling in POOLINGS:
            vectors = np.load(vector_paths(model, step, condition, pooling,
                workspace)[0])
            arrays[f'{condition}_{pooling}'] = fm.cosine(vectors, queries,
                others).astype(np.float32)
    fm._save_npz(pair_cosines_path(model, step, workspace), arrays)


def fit_checkpoint(model, step, workspace=lv_locations.workspace):
    '''CPU job: pair cosines, word-effect and precision models.'''
    pair_cosines(model, step, workspace)
    settings = dict(workspace=workspace, keep_samples=True,
        n_bootstrap=N_BOOTSTRAP, resamples=load_resamples(model, workspace),
        results=lv_locations.checkpoint_dir(model, step, workspace))
    for pooling in POOLINGS:
        we.run_word_effect_model(model, LAYER, pooling, checks=we.CHECKS,
            **settings)
        pm.run_precision_model(model, LAYER, pooling, **settings)
