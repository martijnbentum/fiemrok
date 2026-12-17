from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lexicon_validation import pair_features as pf
from lexicon_validation import phone_distances as pd


TOKENS = [('boom', 'a', 'b oː m'), ('boom', 'b', 'b oː m'),
    ('boom', 'c', 'b oː m ə'), ('bom', 'a', 'b ɔ m'), ('bom', 'c', 'b ɔ m'),
    ('zij', 'b', 'z ɛi'), ('zei', 'a', 'z ɛi'), ('zei', 'c', 'z ɛi'),
    ('pop', 'b', 'p ɔ p'), ('tak', 'd', 't ɑ k'), ('dak', 'd', 'd ɑ k')]


def table(tokens=TOKENS):
    label, speaker, phones = zip(*tokens)
    return dict(label=np.array(label), speaker=np.array(speaker),
        phones=np.array(phones))


def brute_force(features, k):
    '''Competitor and baseline distance by looping over all token pairs.'''
    distance = dict(phone=pf._phone_distance, feature=pf._feature_distance)
    label, speaker, phones = (features[n]
        for n in ('label', 'speaker', 'phones'))
    result = {}
    for measure, function in distance.items():
        competitor, baseline = [], []
        for i in range(len(label)):
            others = [j for j in range(len(label))
                if label[j] != label[i] and speaker[j] != speaker[i]]
            raw = [function(phones[i], phones[j]) for j in others]
            longer = [max(len(phones[i].split()), len(phones[j].split()))
                for j in others]
            competitor.append(np.mean(sorted(raw)[:k]))
            baseline.append(np.mean(np.array(raw) / longer))
        result[f'competitor_{measure}'] = np.array(competitor)
        result[f'baseline_{measure}'] = np.array(baseline)
    return result


class StringDistanceTests(unittest.TestCase):
    def test_matches_pair_features(self):
        pairs = [('b oː m', 'p oː m'), ('b oː m', 'b oː m ə'),
            ('z ɛi', 'd ɑ k'), ('t ɑ k', 'd ɑ k'), ('b ɔ m', 'b ɔ m')]
        for a, b in pairs:
            self.assertEqual(pd.string_distance(a, b, 'phone'),
                pf._phone_distance(a, b))
            self.assertAlmostEqual(pd.string_distance(a, b, 'feature'),
                pf._feature_distance(a, b))

    def test_feature_cost_is_below_phone_cost_for_similar_phones(self):
        self.assertTrue(0 < pd.string_distance('t ɑ k', 'd ɑ k',
            'feature') < 1)

    def test_missing_feature_vector_fails(self):
        with self.assertRaises(ValueError):
            pd.cost_matrix(['b', 'q'], 'feature')
        with self.assertRaises(ValueError):
            pd.string_distance('q', 'q', 'feature')


class QueryDistanceTests(unittest.TestCase):
    def test_matches_brute_force(self):
        features = table()
        for k in (1, 2, 3):
            result = pd.query_distances(features, k=k)
            expected = brute_force(features, k)
            for name, values in expected.items():
                np.testing.assert_allclose(result[name], values,
                    err_msg=f'{name}, k={k}')

    def test_matches_brute_force_on_random_table(self):
        rng = np.random.default_rng(0)
        phones = ['b', 'p', 'd', 't', 'k', 'm', 'ɑ', 'ɔ', 'oː', 'ə']
        strings = [' '.join(rng.choice(phones, rng.integers(1, 6)))
            for _ in range(15)]
        tokens = [(f'type{t}', f'speaker{rng.integers(8)}', strings[t % 15])
            for t in rng.integers(0, 20, 120)]
        features = table(tokens)
        result = pd.query_distances(features, k=5)
        for name, values in brute_force(features, 5).items():
            np.testing.assert_allclose(result[name], values, err_msg=name)

    def test_homophone_competitor_at_zero(self):
        result = pd.query_distances(table(), k=2)
        self.assertEqual(result['competitor_phone'][5], 0.)

    def test_same_speaker_and_same_type_are_excluded(self):
        # zei by speaker a: zij (b) is at 0; the other zei is same type,
        # so the second competitor is further away
        result = pd.query_distances(table(), k=2)
        self.assertGreater(result['competitor_phone'][6], 0.)

    def test_too_few_competitors_fails(self):
        with self.assertRaises(ValueError):
            pd.query_distances(table(), k=len(TOKENS))


if __name__ == '__main__':
    unittest.main()
