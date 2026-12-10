'''Step graph of the word effect over checkpoints, for run_pipeline.

Initialise the run folder with
--steps lexicon_validation.checkpoints.steps:build_steps. All other
checkpoints wait until step 200 000 agrees with the workspace's results.
'''

import json
from pathlib import Path

import numpy as np

from .. import lv_locations, word_effect
from ..neighbour_results import Result
from ..pipeline_steps import (CONDITIONS, Step, check_hdf5, check_loadable,
    require, selected_keys, selection_fingerprint)
from . import consistency, curves, models, vectors
from .models import N_BOOTSTRAP
from .vectors import (CHECKPOINT_STEPS, HIDDEN_SIZE, LAYER, POOLINGS,
    REFERENCE_STEP)


N_TYPES = 4646


def build_steps(model='hubert'):
    '''Return all steps keyed by id, in a valid order.'''
    steps = [prepare_step(model), vectors_step(model, REFERENCE_STEP),
        models_step(model, REFERENCE_STEP), consistency_step(model)]
    for step in CHECKPOINT_STEPS:
        if step == REFERENCE_STEP: continue
        steps += [vectors_step(model, step), models_step(model, step)]
    steps += [curves_step(model)]
    return {step.id: step for step in steps}


def prepare_step(model):
    def outputs(workspace, config):
        return [lv_locations.resamples_path(model, workspace)]

    def run(workspace, config):
        models.prepare(model, workspace)

    def check(workspace, config):
        resamples = models.load_resamples(model, workspace)
        for ids in resamples:
            require(ids.shape == (N_BOOTSTRAP, N_TYPES),
                f'resamples have shape {ids.shape}')
            require(ids.max() < N_TYPES, 'resampled type id out of range')

    return Step(f'prepare:{model}', (), 'light', run, outputs, check)


def vectors_step(model, step):
    keys = [(c, p) for c in CONDITIONS for p in POOLINGS]

    def vector_paths(workspace, condition, pooling):
        return vectors.vector_paths(model, step, condition, pooling,
            workspace)

    def neighbours(workspace, condition, pooling):
        directory = lv_locations.checkpoint_dir(model, step, workspace)
        return lv_locations.neighbour_results_path(model, condition, LAYER,
            pooling, directory)

    def outputs(workspace, config):
        paths = [path for key in keys
            for path in vector_paths(workspace, *key)]
        return paths + [neighbours(workspace, *key) for key in keys]

    def run(workspace, config):
        vectors.build_checkpoint(model, step, workspace)

    def check(workspace, config):
        for condition, pooling in keys:
            n_rows = len(selected_keys(condition, workspace))
            path, metadata, norms = vector_paths(workspace, condition,
                pooling)
            check_vectors(path, norms, n_rows)
            reference = Path(workspace) / 'svs_data' / metadata.name
            require(_labels(metadata) == _labels(reference),
                f'{metadata}: labels differ from {reference}')
            path = neighbours(workspace, condition, pooling)
            check_hdf5(path, None, selection_fingerprint(condition,
                workspace))
            with Result(path) as result:
                require(len(result) == n_rows, f'{path}: {len(result)} rows')

    needs = (f'prepare:{model}',)
    if step != REFERENCE_STEP: needs = (f'consistency:{model}',)
    return Step(f'vectors:{model}:{step:06d}', needs, 'gpu', run, outputs,
        check)


def check_vectors(path, norms, n_rows):
    '''Check one checkpoint's saved vectors and raw norms.'''
    values, norms = np.load(path), np.load(norms)
    require(values.dtype == np.float32 and values.shape == (n_rows,
        HIDDEN_SIZE),
        f'{path}: {values.dtype} {values.shape}')
    lengths = np.linalg.norm(values.astype(np.float64), axis=1)
    require(np.isfinite(values).all() and (abs(lengths - 1) < 1e-5).all(),
        f'{path}: rows are not normalised')
    require(norms.shape == (n_rows,) and np.isfinite(norms).all()
        and (norms > 0).all(), f'{path}: invalid norms')


def _labels(path):
    return [item['label'] for item in json.loads(
        Path(path).read_text())['metadatas']]


def models_step(model, step):
    def word_effects(workspace):
        directory = lv_locations.checkpoint_dir(model, step, workspace)
        return [lv_locations.word_effect_path(model, LAYER, pooling, directory,
            check) for pooling in POOLINGS
            for check in (None,) + word_effect.CHECKS]

    def precisions(workspace):
        directory = lv_locations.checkpoint_dir(model, step, workspace)
        return [lv_locations.precision_model_path(model, LAYER, pooling,
            directory) for pooling in POOLINGS]

    def outputs(workspace, config):
        return [models.pair_cosines_path(model, step, workspace)
            ] + word_effects(workspace) + precisions(workspace)

    def run(workspace, config):
        models.fit_checkpoint(model, step, workspace)

    def check(workspace, config):
        check_loadable(outputs(workspace, config))
        with np.load(outputs(workspace, config)[0]) as cosines:
            for condition in CONDITIONS:
                path = lv_locations.pair_sample_path(condition, workspace)
                with np.load(path) as pairs: n_pairs = len(pairs['queries'])
                for pooling in POOLINGS:
                    values = cosines[f'{condition}_{pooling}']
                    require(len(values) == n_pairs and np.isfinite(
                        values).all(), f'{condition} {pooling} pair cosines')
        for path in word_effects(workspace):
            summary = json.loads(path.read_text())
            require(summary['random_sd'] > 0, f'{path}: no random_sd')
            _check_samples(path, summary['samples']['same_type_x_is_word'])
        for path in precisions(workspace):
            summary = json.loads(path.read_text())
            for outcome in ('cross_speaker', 'all'):
                _check_samples(path, summary[outcome]['samples']['is_word'])
            for group in summary['by_length'].values():
                _check_samples(path, group['is_word_samples'])

    return Step(f'models:{model}:{step:06d}',
        (f'vectors:{model}:{step:06d}',), 'heavy', run, outputs, check)


def _check_samples(path, samples):
    require(len(samples) == N_BOOTSTRAP, f'{path}: {len(samples)} samples')


def consistency_step(model):
    def outputs(workspace, config):
        return [consistency.consistency_path(model, workspace)]

    def run(workspace, config):
        consistency.check_consistency(model, workspace)

    def check(workspace, config):
        check_loadable(outputs(workspace, config))

    return Step(f'consistency:{model}',
        (f'models:{model}:{REFERENCE_STEP:06d}',), 'light', run, outputs,
        check)


def curves_step(model):
    def outputs(workspace, config):
        return curves.output_paths(model, workspace)

    def run(workspace, config):
        curves.run(model, workspace)

    def check(workspace, config):
        check_loadable(outputs(workspace, config))
        for pooling in POOLINGS:
            saved = curves.load_estimates(model, pooling, workspace)
            shape = saved['estimates'].shape
            require(shape[1] == len(CHECKPOINT_STEPS),
                f'{pooling}: {shape[1]} checkpoints')

    needs = tuple(f'models:{model}:{step:06d}' for step in CHECKPOINT_STEPS)
    return Step(f'curves:{model}', needs, 'light', run, outputs, check)
