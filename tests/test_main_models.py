'''Main word-effect models: per-query gain and precision, and the R fit.'''

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lexicon_validation import main_models as mm


def unit_vectors(n, dim, generator):
    vectors = generator.normal(size=(n, dim))
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def brute_force_gain(vectors, types, speakers):
    cosine = vectors @ vectors.T
    result = np.empty(len(vectors))
    for i in range(len(vectors)):
        other_speaker = speakers != speakers[i]
        same = other_speaker & (types == types[i])
        other = other_speaker & (types != types[i])
        result[i] = (cosine[i, same].mean() if same.any() else np.nan) - \
            cosine[i, other].mean()
    return result


class GainTests(unittest.TestCase):
    def test_gain_matches_brute_force_mean_cosines(self):
        generator = np.random.default_rng(0)
        n = 300
        vectors = unit_vectors(n, 8, generator).astype(np.float32)
        types = generator.integers(12, size=n)
        speakers = np.array([f's{i}' for i in generator.integers(9, size=n)])
        np.testing.assert_allclose(mm.gain(vectors, types, speakers, chunk=37),
            brute_force_gain(vectors.astype(np.float64), types, speakers),
            atol=1e-6)

    def test_gain_is_nan_without_a_same_type_token_from_another_speaker(self):
        vectors = np.eye(4)
        types = np.array([0, 0, 1, 1])
        speakers = np.array(['x', 'x', 'y', 'z'])
        values = mm.gain(vectors, types, speakers)
        self.assertTrue(np.isnan(values[:2]).all())
        self.assertTrue(np.isfinite(values[2:]).all())

    def test_coherent_types_have_higher_gain(self):
        generator = np.random.default_rng(1)
        types = np.repeat(np.arange(20), 10)
        speakers = np.array([f's{i}' for i in generator.integers(15,
            size=len(types))])
        centres = unit_vectors(20, 16, generator)
        loose = unit_vectors(len(types), 16, generator) + centres[types]
        tight = unit_vectors(len(types), 16, generator) + 3 * centres[types]
        loose /= np.linalg.norm(loose, axis=1, keepdims=True)
        tight /= np.linalg.norm(tight, axis=1, keepdims=True)
        self.assertGreater(np.nanmean(mm.gain(tight, types, speakers)),
            np.nanmean(mm.gain(loose, types, speakers)))


class PrecisionTests(unittest.TestCase):
    def test_precision_skips_same_speaker_and_empty_neighbours(self):
        features = dict(label=np.array(['a', 'a', 'b', 'a']),
            speaker=np.array(['x', 'x', 'y', 'y']))
        neighbours = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3],
            [-1, -1, -1]])
        values, scored = mm.precision(features, neighbours, top_k=2)
        np.testing.assert_array_equal(scored, [2, 2, 2, 0])
        np.testing.assert_allclose(values[:3], [0.5, 0.5, 0.0])
        self.assertTrue(np.isnan(values[3]))


def synthetic_part(condition, n_types, n_tokens, spread, generator):
    '''Return a dataset whose types cluster more tightly at small spread.'''
    n = n_types * n_tokens
    labels = np.repeat([f'{condition}{i}' for i in range(n_types)], n_tokens)
    types = np.unique(labels, return_inverse=True)[1]
    centres = unit_vectors(n_types, 16, generator)
    vectors = centres[types] + spread * unit_vectors(n, 16, generator)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    features = dict(label=labels,
        speaker=np.array([f's{i}' for i in generator.integers(25, size=n)]),
        component=np.array(['a', 'k', 'o'])[generator.integers(3, size=n)])
    cosine = vectors @ vectors.T
    np.fill_diagonal(cosine, -np.inf)
    neighbours = np.argsort(-cosine, axis=1)[:, :30]
    return dict(condition=condition, features=features,
        neighbours=neighbours, types=types, vectors=vectors.astype(np.float32))


def joint_neighbours(parts):
    vectors = np.concatenate([p['vectors'] for p in parts])
    cosine = vectors @ vectors.T
    np.fill_diagonal(cosine, -np.inf)
    return dict(neighbours=np.argsort(-cosine, axis=1)[:, :30],
        sizes=np.array([len(p['types']) for p in parts]))


class QueryTableTests(unittest.TestCase):
    def setUp(self):
        generator = np.random.default_rng(2)
        self.parts = [synthetic_part('word', 40, 12, 0.8, generator),
            synthetic_part('cross_boundary', 40, 12, 1.2, generator)]
        self.parts = {p['condition']: p for p in self.parts}

    def table(self):
        def load(condition, *args, **kwargs):
            return self.parts[condition]
        joint = joint_neighbours(list(self.parts.values()))
        with mock.patch.object(mm, 'load_queries', load), \
            mock.patch.object(mm, 'load_joint_neighbours',
                lambda path: joint), \
            mock.patch.object(mm.lv_locations, 'joint_neighbours_path',
                lambda *args, **kwargs: None):
            return mm.query_table('hubert', 9, 'mean')

    def test_table_rows_follow_words_then_cross_boundary_items(self):
        table = self.table()
        self.assertEqual(len(table['gain']), 2 * 40 * 12)
        np.testing.assert_array_equal(table['is_word'][:480], 1)
        np.testing.assert_array_equal(table['is_word'][480:], 0)
        self.assertTrue(table['type'][0].startswith('word:'))
        self.assertTrue(table['type'][-1].startswith('cross_boundary:'))

    def test_table_gain_and_precision_match_the_functions(self):
        table = self.table()
        word = self.parts['word']
        np.testing.assert_allclose(table['gain'][:480], mm.gain(
            word['vectors'], word['types'], word['features']['speaker']))
        values, scored = mm.precision(word['features'], word['neighbours'])
        np.testing.assert_allclose(table['precision'][:480], values)
        np.testing.assert_array_equal(table['n_scored'][:480], scored)

    def test_tighter_types_give_higher_gain_and_precision(self):
        table = self.table()
        word, cb = table['is_word'] == 1, table['is_word'] == 0
        for name in ('gain', 'precision', 'precision_joint'):
            self.assertGreater(np.nanmean(table[name][word]),
                np.nanmean(table[name][cb]), name)


def r_ready():
    '''Return True when Rscript and the R packages of the fit are there.'''
    if shutil.which('Rscript') is None: return False
    check = ('quit(status = !all(sapply(c("lme4", "data.table", "jsonlite"), '
        'requireNamespace, quietly = TRUE)))')
    return subprocess.run(['Rscript', '-e', check],
        capture_output=True).returncode == 0


@unittest.skipUnless(r_ready(), 'Rscript with lme4, data.table, jsonlite')
class RFitTests(unittest.TestCase):
    def test_fit_recovers_a_planted_word_effect(self):
        generator = np.random.default_rng(3)
        n_types, n_tokens, effect = 60, 10, 0.05
        rows = 2 * n_types * n_tokens
        is_word = np.repeat([1, 0], n_types * n_tokens)
        types = np.repeat(np.arange(2 * n_types), n_tokens)
        speakers = generator.integers(30, size=rows)
        components = np.array(['a', 'k', 'o'])[generator.integers(3,
            size=rows)]
        type_effect = generator.normal(0, 0.02, 2 * n_types)[types]
        speaker_effect = generator.normal(0, 0.02, 30)[speakers]
        component_effect = np.select([components == 'k', components == 'o'],
            [0.03, 0.06], 0.0)
        outcome = (0.2 + effect * is_word + type_effect + speaker_effect
            + component_effect + generator.normal(0, 0.03, rows))
        table = dict(dataset=np.where(is_word == 1, 'word', 'cross_boundary'),
            is_word=is_word, type=np.array([f't{t}' for t in types]),
            speaker=np.array([f's{s}' for s in speakers]),
            component=components, gain=outcome, precision=outcome,
            n_scored=np.full(rows, 10), precision_joint=outcome,
            n_scored_joint=np.full(rows, 10))
        table['precision'] = table['precision'].copy()
        table['precision'][0] = np.nan
        with tempfile.TemporaryDirectory() as directory:
            table_path = Path(directory) / 'queries.csv'
            mm.save_table(table_path, table)
            summary = mm.fit(table_path, Path(directory) / 'summary.json')
        for outcome_name in mm.OUTCOMES:
            fit = summary[outcome_name]
            for kind in ('mixed', 'lm'):
                value = fit[kind]['fixed']['is_word']
                self.assertLess(value['ci_low'], effect, kind)
                self.assertGreater(value['ci_high'], effect, kind)
            self.assertTrue(fit['mixed']['converged'])
            fixed, word = fit['mixed']['fixed'], fit['mixed']['word_mean']
            self.assertAlmostEqual(word['estimate'], fixed['(Intercept)'][
                'estimate'] + fixed['is_word']['estimate'])
            self.assertGreater(word['se'], 0)
            comparison = fit['comparison']
            self.assertGreater(comparison['delta_aic'], 0)
            self.assertEqual(comparison['df'], 1)
            self.assertAlmostEqual(comparison['delta_aic'],
                comparison['chisq'] - 2)
        self.assertEqual(summary['precision']['n'], rows - 1)
        self.assertEqual(summary['gain']['n'], rows)
        predicted = summary['gain']['mixed']['predicted']
        self.assertAlmostEqual(predicted['o']['word']
            - predicted['a']['word'], summary['gain']['mixed']['fixed'][
            'component_o']['estimate'])
        raw = summary['gain']['raw_mean']
        self.assertAlmostEqual(raw['word'], outcome[is_word == 1].mean())


if __name__ == '__main__':
    unittest.main()
