from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lexicon_validation import factor_models as fm
from lexicon_validation import homophone_control as hc
from lexicon_validation import word_effect as we
from tests.test_precision_model import part as query_part
from tests.test_word_effect import table

# one homophone pair per phone-count group: labels ending in 1 and 2
FORMS = {'a': 'b oː m', 'b': 'k ɑ s t', 'c': 'k ɑ s t ə n',
    'd': 'b ə k ɛ n d ə', 'e': 'v ə r t ɛ l d ə n'}
WORDS = {f'{name}{i}': form for name, form in FORMS.items() for i in (1, 2)}
WORDS.update(x='r aː m', v='r aː n', y='s p eː l', z='ɣ ə l oː v ə',
    w='m ɑ k ə l ə k ə')
STRINGS = ('n d ə', 'n d ɪ', 't ɑ s x', 'ə k ɑ t ə l', 'n b oː m ə n d ə')


SHORT_GAIN, LONG_GAIN = 0.1, 0.2   # homophone gain, up to 3 phones or more


def pair_part(condition, features, same_type, generator):
    pairs = fm.sample_pairs(features, n_pairs=600, seed=1)
    keep = pairs['stratum'] != fm.STRATA.index('close_phones')
    q, o = pairs['queries'][keep], pairs['others'][keep]
    part = dict(condition=condition, features=features, queries=q, others=o,
        stratum=pairs['stratum'][keep])
    same = features['label'][q] == features['label'][o]
    part['similarity'] = (0.3 + same_type * same
        + hc.homophone_pairs(part) * np.where(features['n_phones'][q] <= 3,
        SHORT_GAIN, LONG_GAIN)
        + generator.normal(0, 0.005, size=len(q)))
    types = np.unique(features['label'], return_inverse=True)[1]
    return dict(part, query_types=types[q])


def pair_parts(words):
    generator = np.random.default_rng(0)
    labels = np.repeat(list(words), 10)
    strings = np.repeat(STRINGS, 10)
    parts = [pair_part('word', table(labels, [words[x] for x in labels],
        generator), 0.25, generator),
        pair_part('cross_boundary', table(strings, strings, generator,
        cross=True), 0.1, generator)]
    # unrelated pairs get less similar with distance, homophones do not
    distance = we.joint_design(parts)[0]['other_type_distance']
    for part, values in zip(parts, np.split(distance,
        [len(parts[0]['queries'])])):
        part['similarity'] -= 0.2 * values * ~hc.homophone_pairs(part)
    return parts


class SimilarityControlTests(unittest.TestCase):
    def test_by_length_uses_the_same_type_length_weights(self):
        summary = hc.similarity_control(pair_parts(WORDS), n_bootstrap=20)
        short = summary['length_weights'][0]
        self.assertGreater(abs(short - 0.25), 0.03)
        gain = short * SHORT_GAIN + (1 - short) * LONG_GAIN
        values = summary['by_length']['coefficients']
        for term, expected in (('homophone', gain),
            ('homophone_2_3', SHORT_GAIN), ('homophone_8plus', LONG_GAIN),
            ('homophone_share', gain / 0.25), ('same_type_x_is_word', 0.15)):
            self.assertAlmostEqual(values[term]['estimate'], expected,
                delta=0.005 if term == 'homophone' else 0.03, msg=term)
        for name in ('one_term', 'by_length'):
            self.assertNotIn('samples', summary[name])
            share = summary[name]['coefficients']['homophone_share']
            self.assertLess(share['ci_low'], share['estimate'])
            self.assertLess(share['estimate'], share['ci_high'])

    def test_share_interval_pairs_numerator_and_denominator(self):
        samples = dict(homophone=[0.1, 0.2, 0.4],
            same_type_words=[0.2, 0.4, 0.8], same_type=[0, 0, 0])
        fit = dict(samples=samples, coefficients={name: dict(
            estimate=values[1]) for name, values in samples.items()})
        share = hc.add_homophone_share(fit, None)['coefficients'][
            'homophone_share']
        self.assertEqual(share, dict(estimate=0.5, ci_low=0.5, ci_high=0.5))

    def test_by_length_is_nan_when_a_group_has_no_homophones(self):
        words = {name: form for name, form in WORDS.items() if name != 'e2'}
        values = hc.similarity_control(pair_parts(words), n_bootstrap=3)
        self.assertTrue(np.isnan(values['by_length']['coefficients'][
            'homophone_share']['estimate']))
        self.assertTrue(np.isfinite(values['one_term']['coefficients'][
            'homophone_share']['estimate']))

    def test_load_pairs_appends_the_homophone_rows_in_order(self):
        features = dict(label=np.array(['b', 'a', 'c']))
        vectors = np.array([[1, 0], [0.6, 0.8], [0, 1]])
        kept = dict(condition='word', features=features,
            queries=np.array([0]), others=np.array([0]),
            stratum=np.array([0]), similarity=np.array([1.0]),
            query_types=np.array([1]))
        saved = dict(queries=np.array([0, 2, 1, 0]),
            others=np.array([0, 1, 0, 2]), stratum=np.array(
            [0, fm.STRATA.index('homophone'),
            fm.STRATA.index('close_phones'), fm.STRATA.index('homophone')]))
        result = mock.MagicMock()
        result.return_value.__enter__.return_value.vectors = vectors
        with (mock.patch.object(we, 'load_dataset_pairs',
            return_value=kept), mock.patch.object(fm, 'load_pairs',
            return_value=saved), mock.patch.object(hc, 'Result', result)):
            part = hc.load_pairs('word', 'hubert', 9, 'mean', 'unused')
        np.testing.assert_array_equal(part['queries'], [0, 2, 0])
        np.testing.assert_array_equal(part['others'], [0, 1, 2])
        np.testing.assert_array_equal(part['query_types'], [1, 2, 1])
        np.testing.assert_allclose(part['similarity'], [1, 0.8, 0])


class PrecisionControlTests(unittest.TestCase):
    def test_score_skips_or_accepts_homophones(self):
        features = dict(label=np.array(['a1', 'a1', 'a2', 'b']),
            speaker=np.array(['s1', 's2', 's3', 's4']))
        forms = dict(features, label=np.array(['a', 'a', 'a', 'b']))
        saved = np.array([[2, 1, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])
        empty = np.column_stack([saved, np.full(4, -1)])
        for variant, expected in (('wrong', [1 / 3, 1 / 3, 0, 0]),
            ('skipped', [1 / 2, 1 / 2, 0, 0]),
            ('correct', [2 / 3, 2 / 3, 2 / 3, 0])):
            for neighbours in (saved.astype(np.uint32), empty):
                np.testing.assert_allclose(hc.score(features, forms,
                    neighbours, variant), expected, err_msg=variant)
        np.testing.assert_array_equal(hc.labels_with_homophone(
            features['label'], forms['label']), [True, True, True, False])

    def test_skipped_homophones_are_replaced_by_the_next_neighbour(self):
        labels = np.array(['a1', 'a2'] + ['b'] * 9 + ['a1'])
        features = dict(label=labels,
            speaker=np.array([f's{i}' for i in range(12)]))
        forms = dict(features, label=np.char.replace(labels, '2', '1'))
        neighbours = np.array([[j for j in range(12) if j != i]
            for i in range(12)])
        for variant, expected in (('wrong', 0), ('skipped', 0.1),
            ('correct', 0.1)):
            self.assertAlmostEqual(hc.score(features, forms, neighbours,
                variant)[0], expected, msg=variant)

    def test_control_scores_own_and_joint_neighbours(self):
        generator = np.random.default_rng(0)
        parts = [query_part('word', 20, 20, 0.5, generator),
            query_part('cross_boundary', 20, 20, 0.5, generator)]
        types = parts[0]['types']
        forms = [f'p{i // 2}' if i < 10 else f'q{i}' for i in types]
        parts[0]['features']['phones'] = np.array(forms)
        parts[1]['features']['label'] = np.array(forms)
        n = len(types)
        # joint lists: the nearest is the other dataset's token with the
        # same phone string, which stays wrong in every variant
        joint = dict(neighbours=np.concatenate([
            np.column_stack([np.arange(n) + n, parts[0]['neighbours']]),
            np.column_stack([np.arange(n), parts[1]['neighbours'] + n])]))
        other = [f'o{i}' for i in range(n)]
        parts[0]['features']['speaker'] = np.array(other)
        parts[1]['features']['speaker'] = np.array([f'x{s}' for s in other])
        parts = [dict(p, neighbours=p['neighbours'].astype(np.uint32))
            for p in parts]
        summary = hc.precision_control(parts, joint, n_bootstrap=3)
        self.assertEqual(summary['n_homophone_queries'], n // 2)
        for index in ('own_index', 'joint_index'):
            words = summary['word_precision'][index]
            self.assertLess(words['wrong']['homophones'],
                words['skipped']['homophones'])
            self.assertLess(words['skipped']['homophones'],
                words['correct']['homophones'])
            self.assertEqual(words['wrong']['other_words'],
                words['correct']['other_words'])
        for variant in hc.VARIANTS:
            own, both = (summary[index][variant]['mean_precision']
                for index in ('own_index', 'joint_index'))
            for condition in we.CONDITIONS:
                self.assertLess(both[condition], own[condition])


if __name__ == '__main__':
    unittest.main()
