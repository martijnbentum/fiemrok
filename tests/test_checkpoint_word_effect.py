'''Checkpoint vectors, shared resamples, step graph and training curves.'''

import json
from pathlib import Path
import pickle
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from echoframe import key_helper, utils_segment_features
import numpy as np
from scipy.interpolate import make_smoothing_spline
import speech_vector_search as svs

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import model_paths
from lexicon_validation import factor_models as fm
from lexicon_validation import lv_locations
from lexicon_validation import precision_model as pm
from lexicon_validation import run_pipeline
from lexicon_validation import token_features
from lexicon_validation import word_effect as we
from lexicon_validation.checkpoints import consistency, curves as tc
from lexicon_validation.checkpoints import models, steps as checkpoint_steps
from lexicon_validation.checkpoints import vectors as cv
from lexicon_validation.neighbour_helper import fingerprint
from lexicon_validation.neighbour_results import Result
from test_precision_model import part as precision_part
from test_word_effect import STRINGS, WORDS, part as pair_part, table


X = np.log10(cv.CHECKPOINT_STEPS)


class ModelPathTests(unittest.TestCase):
    def test_step_must_match_exactly_one_directory(self):
        paths = [Path(f'checkpoint_{epoch}_{step}') for epoch, step in
            enumerate((1, 10, 100, 1000, 100_000, 200_000))]
        with mock.patch.object(model_paths, 'hubert_nl1_checkpoints', paths):
            for path in paths:
                step = int(path.name.split('_')[-1])
                self.assertEqual(model_paths.get_pretrained_model('hubert',
                    checkpoint=step), path)
            with self.assertRaisesRegex(ValueError, 'found 0'):
                model_paths.get_pretrained_model('hubert', checkpoint=2)
        with mock.patch.object(model_paths, 'hubert_nl1_checkpoints',
            [Path('checkpoint_1_5'), Path('checkpoint_2_5')]):
            with self.assertRaisesRegex(ValueError, 'found 2'):
                model_paths.get_pretrained_model('hubert', checkpoint=5)


def segment(start, end):
    return SimpleNamespace(start_seconds=start, end_seconds=end, key=b'k',
        audio=SimpleNamespace(filename=f'{start}.wav', duration=60_000))


def model_output(item, seed):
    '''Return a fake output with one hidden state per 20 ms frame.'''
    start, end = utils_segment_features.segment_times(item, 2000)[2:]
    n_frames = int((end - start - .025) / .02) + 1
    generator = np.random.default_rng(seed)
    states = generator.normal(size=(1, n_frames, 768)).astype(np.float32)
    return SimpleNamespace(hidden_states=[states + i for i in range(13)],
        extract_features=states)


class PoolingTests(unittest.TestCase):
    def setUp(self):
        self.items = [segment(5, 5.4), segment(1, 1.2), segment(9, 9.9)]
        self.outputs = [model_output(item, i)
            for i, item in enumerate(self.items)]

    def test_frames_match_echoframe_storage(self):
        store = SimpleNamespace(make_echoframe_key=lambda *a, **k: b'')
        with mock.patch.object(utils_segment_features, 'EchoframeMetadata',
            return_value=SimpleNamespace(echoframe_key=b'')):
            stored = utils_segment_features.make_embedding_items(
                self.outputs[0], self.items[0], 2000, (9,), 'm', store, [])
        data = stored[0]['data']
        mean, center = cv.pool_frames(self.outputs[0], self.items[0])
        self.assertEqual(mean.dtype, np.float32)
        np.testing.assert_array_equal(mean.astype(float),
            data[:, :].mean(axis=0).astype(float))
        np.testing.assert_array_equal(center, data[data.shape[0] // 2, :])
        self.assertGreater(len(data), 10)

    def test_rows_stay_in_item_order(self):
        pairs = [(i, self.outputs[i]) for i in (2, 0, 1)]
        with mock.patch.object(cv.to_vector, 'iter_filename_batch_to_vector',
            return_value=iter(pairs)) as call:
            vectors = cv.pool_vectors(self.items, Path('/model'))
        for i, item in enumerate(self.items):
            mean, center = cv.pool_frames(self.outputs[i], item)
            np.testing.assert_array_equal(vectors['mean'][i], mean)
            np.testing.assert_array_equal(vectors['center'][i], center)
        self.assertEqual(call.call_args.kwargs['starts'], [3., 0., 7.])
        self.assertEqual(call.call_args.kwargs['model'], '/model')
        with mock.patch.object(cv.to_vector, 'iter_filename_batch_to_vector',
            return_value=iter(pairs[:2])):
            with self.assertRaisesRegex(RuntimeError, '1 items without'):
                cv.pool_vectors(self.items, Path('/model'))


class ResampleTests(unittest.TestCase):
    def test_word_effect_matches_the_seeded_draws(self):
        generator = np.random.default_rng(0)
        labels = np.repeat(list(WORDS), 10)
        strings = np.repeat(STRINGS, 10)
        parts = [pair_part('word', table(labels, [WORDS[l] for l in labels],
            generator), .25, generator), pair_part('cross_boundary',
            table(strings, strings, generator, cross=True), .1, generator)]
        design, _ = we.joint_design(parts)
        similarity = np.concatenate([p['similarity'] for p in parts])
        arguments = (we._type_groups(parts), 20, 0, we.length_weights(design))
        seeded = we.fit_word_effect(design, similarity, *arguments,
            keep_samples=True)
        resamples = models.type_resamples((len(WORDS), len(STRINGS)), 20)
        saved = we.fit_word_effect(design, similarity, *arguments,
            resamples=resamples, keep_samples=True)
        self.assertEqual(seeded, saved)
        self.assertEqual(len(saved['samples']['same_type_words']), 20)
        sd = we.random_pair_sd(parts)
        scaled = we.fit_word_effect(design, similarity / sd, *arguments,
            resamples=resamples, keep_samples=True)
        for term, value in saved['coefficients'].items():
            for name in value:
                self.assertAlmostEqual(value[name] / sd,
                    scaled['coefficients'][term][name], delta=1e-10)
            np.testing.assert_allclose(np.array(saved['samples'][term]) / sd,
                scaled['samples'][term], atol=1e-10)

    def test_precision_draws_do_not_depend_on_dropped_rows(self):
        generator = np.random.default_rng(0)
        parts = [precision_part('word', 12, 20, .7, generator),
            precision_part('cross_boundary', 9, 20, .4, generator)]
        resamples = models.type_resamples((12, 9), 10)
        settings = dict(n_bootstrap=10, keep_samples=True)
        self.assertEqual(pm.fit_precision(parts, **settings),
            pm.fit_precision(parts, resamples=resamples, **settings))
        rows = [p['types'] < p['types'].max() for p in parts]
        fit = pm.fit_precision(parts, resamples=resamples, rows=rows,
            **settings)
        design = pm.joint_design(parts)
        keep = np.concatenate(rows)
        outcome = np.concatenate([pm.precision(p['features'],
            p['neighbours'])[0] for p in parts])
        weights = np.concatenate([np.bincount(ids[3], minlength=n)[p['types']]
            for ids, n, p in zip(resamples, (12, 9), parts)])
        X_kept = np.column_stack([np.ones(keep.sum())] + [values[keep]
            for values in design.values() if values[keep].std() > 0])
        expected = fm.fit_ols(X_kept, outcome[keep], weights[keep])[0]
        self.assertAlmostEqual(fit['samples']['is_word'][3], expected[1])


def make_lexicon(generator, n_per_length=3):
    '''Return distinct phone strings of two to nine phones.'''
    strings = []
    for length in np.repeat(range(2, 10), n_per_length):
        strings.append(' '.join(generator.choice(list('abdefgiklmnop'),
            length)))
    assert len(set(strings)) == len(strings)
    return strings


def make_workspace(workspace, n_tokens=models.N_TOKENS):
    '''Save a small selection, features, reference index and pairs.'''
    generator = np.random.default_rng(0)
    phones = np.repeat(make_lexicon(generator), n_tokens)
    strings = np.repeat(make_lexicon(generator), n_tokens)
    labels = np.array([p.replace(' ', '') for p in phones])
    tables = dict(word=table(labels, phones, generator),
        cross_boundary=table(strings, strings, generator, cross=True))
    for number, (condition, features) in enumerate(tables.items()):
        n = len(features['label'])
        features.update(age=generator.choice([0, 25, 40, 60], size=n),
            articulation_rate=generator.uniform(10, 16, size=n))
        for name in token_features.COLUMNS:
            features.setdefault(name, np.zeros(n))
        keys = [(1000 * number + i).to_bytes(22, 'big')
            for i in range(1, n + 1)]
        with lv_locations.selection_path(condition, workspace).open(
            'wb') as handle: pickle.dump(keys, handle)
        token_features._save_npz(lv_locations.token_features_path(condition,
            workspace), features, fingerprint(keys), 3)
        for pooling in cv.POOLINGS:
            records = [svs.metadata.VectorMetadata(str(label), 'word',
                [key_helper.pack_hidden_state_key(1, 9, key, 2000)], 0)
                for label, key in zip(features['label'], keys)]
            n_types = len(set(features['label']))
            name = f'hubert_{condition}_{n_types}_9_{pooling}'
            index = svs.VectorIndex(token_vectors(features, 200_000, pooling),
                svs.metadata.VectorMetadatas(records, name,
                str(workspace / 'svs_data')))
            index.save()
            cv.neighbour_computation.write_neighbours(index,
                lv_locations.neighbour_results_path('hubert', condition, 9,
                pooling, workspace), lv_locations.neighbour_mapping_path(
                condition, workspace), keys, workspace=workspace,
                condition=condition)
        pairs = fm.sample_pairs(features, n_pairs=400, seed=1)
        fm.save_pairs(condition, pairs, 400, 1, workspace)
    return tables


def token_vectors(features, step, pooling):
    '''Return raw vectors whose type structure grows with training.'''
    generator = np.random.default_rng(1)
    types = np.unique(features['label'], return_inverse=True)[1]
    centres = generator.normal(size=(types.max() + 1, 768))
    strength = .2 + .8 * np.log10(step) / 6
    noise = generator.normal(size=(len(types), 768))
    shared = generator.normal(size=768) * (2 if pooling == 'mean' else 1)
    return 3 * (shared + strength * centres[types] + noise)


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.workspace = Path(directory.name).resolve() / 'workspace'
        self.workspace.mkdir()
        self.tables = make_workspace(self.workspace)
        patch = mock.patch.object(models, 'N_BOOTSTRAP', 12)
        patch.start()
        self.addCleanup(patch.stop)

    def files(self):
        return {path: path.read_bytes() for path in
            self.workspace.rglob('*') if path.is_file()
            and 'checkpoints' not in path.parts}

    def vectors(self, step):
        results = lv_locations.checkpoint_dir('hubert', step, self.workspace)
        for condition, features in self.tables.items():
            for pooling in cv.POOLINGS:
                cv.save_vectors(token_vectors(features, step, pooling),
                    cv.index_name('hubert', condition, pooling,
                    self.workspace), results / 'svs_data',
                    self.workspace / 'svs_data')
                cv.export_neighbours('hubert', condition, pooling, results,
                    self.workspace, gpu=False)

    def test_checkpoint_results_stay_in_their_own_folder(self):
        before = self.files()
        models.prepare('hubert', self.workspace)
        self.vectors(100)
        models.fit_checkpoint('hubert', 100, self.workspace)
        self.assertEqual(self.files(), before)
        results = lv_locations.checkpoint_dir('hubert', 100, self.workspace)
        features = self.tables['word']
        raw = token_vectors(features, 100, 'mean')
        path = lv_locations.neighbour_results_path('hubert', 'word', 9,
            'mean', results)
        with Result(path) as result:
            vectors = np.array(result.vectors)
            np.testing.assert_array_equal(result.features['label'],
                features['label'])
            self.assertEqual(result._vector_path.parent, results / 'svs_data')
        self.assertEqual(vectors.dtype, np.float32)
        norms = np.load(cv.vector_paths('hubert', 100, 'word', 'mean',
            self.workspace)[2])
        np.testing.assert_allclose(vectors * norms[:, None], raw, rtol=1e-4,
            atol=1e-5)
        with mock.patch.object(checkpoint_steps, 'N_BOOTSTRAP', 12):
            steps = checkpoint_steps.build_steps()
            for name in ('vectors', 'models'):
                steps[f'{name}:hubert:000100'].check(self.workspace, {})
        with np.load(models.pair_cosines_path('hubert', 100,
            self.workspace)) as saved, np.load(lv_locations.pair_sample_path(
            'word', self.workspace)) as pairs:
            q, o = pairs['queries'][7], pairs['others'][7]
            self.assertAlmostEqual(float(saved['word_mean'][7]),
                float(vectors[q] @ vectors[o]), places=5)

    def test_consistency_reports_and_raises(self):
        models.prepare('hubert', self.workspace)
        self.vectors(200_000)
        models.fit_checkpoint('hubert', 200_000, self.workspace)
        for pooling in cv.POOLINGS:
            settings = dict(n_bootstrap=12, workspace=self.workspace)
            we.run_word_effect_model('hubert', 9, pooling, checks=we.CHECKS,
                **settings)
            pm.run_precision_model('hubert', 9, pooling, **settings)
        scale = 1
        def stored(model, condition, pooling, workspace):
            return scale * token_vectors(self.tables[condition], 200_000,
                pooling)
        with mock.patch.object(consistency, '_stored_vectors', stored):
            consistency.check_consistency('hubert', self.workspace)
            report = json.loads(consistency.consistency_path('hubert',
                self.workspace).read_text())
            self.assertEqual(report['failures'], [])
            word = report['precision']['mean']['word']
            self.assertEqual(word['cross_speaker']['same_precision'], 1)
            self.assertEqual(word['same_ranks'], 1)
            scale = 1.01
            with self.assertRaisesRegex(RuntimeError, 'norm'):
                consistency.check_consistency('hubert', self.workspace)
            scale = 1
            path = lv_locations.word_effect_path('hubert', 9, 'mean',
                self.workspace, 'interacted')
            summary = json.loads(path.read_text())
            summary['coefficients']['is_word']['estimate'] += .003
            path.write_text(json.dumps(summary))
            with self.assertRaisesRegex(RuntimeError,
                'interacted_mean is_word -0.003'):
                consistency.check_consistency('hubert', self.workspace)

    def test_curves_run_on_all_checkpoints(self):
        steps = [1, 10, 100, 1000, 10_000, 100_000, 200_000]
        models.prepare('hubert', self.workspace)
        for step in steps:
            self.vectors(step)
            models.fit_checkpoint('hubert', step, self.workspace)
        with mock.patch.object(tc, 'CHECKPOINT_STEPS', steps), \
            mock.patch.object(tc, 'MIN_CONTRAST_DRAWS', 5):
            tc.run('hubert', self.workspace)
        for path in tc.output_paths('hubert', self.workspace):
            self.assertTrue(path.exists(), path)
        data = tc.load_estimates('hubert', 'mean', self.workspace)
        self.assertEqual(data['estimates'].shape, (62, 7))
        self.assertEqual(data['samples'].shape, (62, 7, 12))
        keys = data['keys'].tolist()
        sd = data['estimates'][keys.index(tc._main('same_type', 'sd'))]
        cosine = data['estimates'][keys.index(tc._main('same_type'))]
        np.testing.assert_allclose(sd * data['random_sd'], cosine)
        self.assertTrue((np.diff(cosine) > 0).all())
        np.testing.assert_array_equal(data['n_scored_word'].sum(axis=1),
            len(self.tables['word']['label']))
        path = lv_locations.precision_model_path('hubert', 9, 'mean',
            lv_locations.checkpoint_dir('hubert', 1000, self.workspace))
        means = json.loads(path.read_text())['cross_speaker'][
            'mean_precision']
        for condition in we.CONDITIONS:
            self.assertEqual(data[f'mean_precision_{condition}'][3],
                means[condition])


class StepGraphTests(unittest.TestCase):
    def test_all_checkpoints_wait_for_the_consistency_check(self):
        self.assertEqual(len(cv.CHECKPOINT_STEPS), 54)
        steps = checkpoint_steps.build_steps()
        self.assertEqual(len(steps), 1 + 2 * 54 + 2)
        seen = set()
        for step_id, step in steps.items():
            self.assertLessEqual(set(step.needs), seen, step_id)
            seen.add(step_id)
            if step_id.startswith('vectors:'):
                expected = ('prepare:hubert' if step_id.endswith('200000')
                    else 'consistency:hubert')
                self.assertEqual(step.needs, (expected,))
                self.assertTrue(step.gpu)
        self.assertEqual(set(steps['curves:hubert'].needs),
            {f'models:hubert:{step:06d}' for step in cv.CHECKPOINT_STEPS})

    def test_init_takes_the_step_graph(self):
        name = 'lexicon_validation.checkpoints.steps:build_steps'
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / 'run'
            run_pipeline.main(['init', str(run_dir), '--store', directory,
                '--workspace', directory, '--steps', name])
            config = run_pipeline.load_config(run_dir)
            self.assertEqual(config['steps'], name)
            self.assertIn('to-vector', config['versions'])
            self.assertIn('curves:hubert', run_pipeline.load_steps(config))


def replicates(y, sd, n=200, seed=0):
    noise = np.random.default_rng(seed).normal(0, sd, size=(n,))
    return y[:, None] + noise * np.ptp(y)


class TrainingCurveTests(unittest.TestCase):
    def analyse(self, estimates, samples):
        smooth = tc.analysis_a(X, estimates, samples)
        return tc.analysis_d(X, estimates, samples, smooth)

    def test_smoother_matches_direct_splines(self):
        y = np.sin(X) + np.random.default_rng(0).normal(0, .1, len(X))
        scores = []
        for lam, (hat, _) in zip(tc.LAMBDAS, tc._smoothers(tuple(X))):
            direct = make_smoothing_spline(X, y, lam=lam)(X)
            np.testing.assert_allclose(hat @ y, direct, atol=1e-8)
            scores.append(54 * np.sum((y - direct) ** 2)
                / (54 - np.trace(hat)) ** 2)
        self.assertEqual(tc.smoothing_lambda(X, y), np.argmin(scores))

    def test_logistic_recovers_planted_timing(self):
        for a, b, m, w in ((.1, .4, 3, .3), (.2, -.1, 4, .5),
            (.04, -.1, .05, .05), (.04, .003, .11, .04)):
            fit = tc.fit_logistic(X, tc.logistic(X, a, b, m, w))
            self.assertTrue(fit['valid'], (m, w))
            for name, value in dict(a=a, b=b, m=m, w=w,
                x10=m - w * np.log(9)).items():
                self.assertAlmostEqual(fit[name], value, places=3,
                    msg=(name, m, w))

    def test_jacobian_matches_finite_differences(self):
        values = np.array([.1, .4, 3, .3])
        numeric = [(tc.logistic(X, *(values + step))
            - tc.logistic(X, *(values - step))) / 2e-6
            for step in np.eye(4) * 1e-6]
        np.testing.assert_allclose(tc._logistic_jacobian(X, *values),
            np.column_stack(numeric), atol=1e-7)

    def test_unidentified_timing_is_rejected(self):
        constant = tc.fit_logistic(X, np.full(54, .3))
        self.assertEqual((constant['valid'], constant['b']), (False, 0))
        step = tc.fit_logistic(X, (X > 3).astype(float))
        self.assertFalse(step['valid'])
        self.assertTrue(np.isnan(step['m']))

    def test_status_uses_every_converged_replicate(self):
        y = tc.logistic(X, .1, .4, 3, .3)
        result = self.analyse(y, replicates(y, .01))
        self.assertEqual(result['status'], 'identified')
        self.assertTrue(result['descriptive'])
        self.assertAlmostEqual(result['timing']['m']['steps']['estimate'],
            1000, delta=1)
        self.assertEqual(self.analyse(np.full(54, .3),
            np.full((54, 200), .3))['status'], 'flat')
        samples = replicates(y, .01)
        samples[:, :10] = -2 * (X[:, None] > 3)
        result = self.analyse(y, samples)
        self.assertEqual(result['n_valid'], 190)
        self.assertEqual(result['n_failed'], 0)
        self.assertLess(result['b']['ci_low'], 0)
        self.assertEqual(result['status'], 'flat')
        samples[:, :30] = 2 * (X[:, None] > 3)
        self.assertEqual(self.analyse(y, samples)['status'],
            'not identified')

    def test_reversal_is_not_descriptive(self):
        y = np.exp(-(X - 3) ** 2)
        result = self.analyse(y, replicates(y, .01))
        self.assertFalse(result['descriptive'])

    def test_contrasts_pair_bootstrap_ids(self):
        early, late = [tc.logistic(X, 0, 1, m, .2) for m in (2, 3)]
        first, second = [self.analyse(y, replicates(y, .01))
            for y in (late, early)]
        for name in ('m', 'x10'):
            result = tc.timing_contrast(X, first, second, name)
            self.assertEqual(result['n_draws'], 200)
            self.assertAlmostEqual(result['log10']['estimate'], 1, places=4)
            self.assertAlmostEqual(result['ratio']['estimate'], 10, places=2)
        for i in range(25): first['replicates']['m'][i] = np.nan
        for i in range(20, 50): second['replicates']['m'][i] = np.nan
        result = tc.timing_contrast(X, first, second, 'm')
        self.assertEqual(result['n_draws'], 150)
        self.assertTrue(np.isfinite(result['log10']['ci_low']))
        first['replicates']['m'][60] = np.nan
        result = tc.timing_contrast(X, first, second, 'm')
        self.assertTrue(np.isnan(result['log10']['ci_low']))
        second['replicates']['x10'][:60] = [-.5] * 60
        self.assertEqual(tc.timing_contrast(X, first, second, 'x10')[
            'n_draws'], 140)
        second['fit']['x10'] = -.1
        self.assertEqual(tc.timing_contrast(X, first, second, 'x10'),
            dict(status='outside the sampled steps', n_draws=140))


if __name__ == '__main__':
    unittest.main()
