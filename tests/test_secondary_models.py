'''Phone-distance controls: the per-query table and the R fit.'''

from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lexicon_validation import main_models as mm
from lexicon_validation import phone_distances
from lexicon_validation import secondary_models as sm
from test_main_models import r_ready, synthetic_part


PHONES = ['b', 'p', 'd', 't', 'k', 'm', 'ɑ', 'ɔ', 'oː', 'ə']


def with_phones(part, generator):
    '''Add phone strings (one per type) and token fields to a part.'''
    f = part['features']
    n_types = part['types'].max() + 1
    strings = np.array([' '.join(generator.choice(PHONES,
        generator.integers(2, 6))) for _ in range(n_types)])
    f['phones'] = strings[part['types']]
    f['n_phones'] = np.array([len(s.split()) for s in f['phones']])
    f['phraser_key'] = np.array([f"{part['condition']}-{i}"
        for i in range(len(part['types']))])
    return part


class QueryTableTests(unittest.TestCase):
    def setUp(self):
        generator = np.random.default_rng(2)
        self.parts = {c: with_phones(synthetic_part(c, 40, 12, s, generator),
            generator) for c, s in (('word', 0.8), ('cross_boundary', 1.2))}

    def table(self):
        def load(condition, *args, **kwargs):
            return self.parts[condition]
        with mock.patch.object(mm, 'load_queries', load):
            return sm.query_table('hubert', 9, 'mean')

    def test_columns_follow_words_then_cross_boundary_items(self):
        table = self.table()
        self.assertEqual(set(table), set(sm.COLUMNS))
        self.assertEqual(len(table['gain']), 2 * 40 * 12)
        np.testing.assert_array_equal(table['is_word'][:480], 1)
        np.testing.assert_array_equal(table['is_word'][480:], 0)
        self.assertTrue(table['type'][0].startswith('word:'))

    def test_outcomes_and_distances_match_the_functions(self):
        table = self.table()
        word = self.parts['word']
        f = word['features']
        np.testing.assert_allclose(table['gain'][:480],
            mm.gain(word['vectors'], word['types'], f['speaker']))
        values, scored = mm.precision(f, word['neighbours'])
        np.testing.assert_allclose(table['precision'][:480], values)
        np.testing.assert_array_equal(table['n_scored'][:480], scored)
        distances = phone_distances.query_distances(f)
        for name, values in distances.items():
            np.testing.assert_allclose(table[name][:480], values)

    def test_save_table_writes_all_columns(self):
        table = self.table()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'queries.csv'
            sm.save_table(path, table)
            header = path.read_text().splitlines()[0]
        self.assertEqual(header.split(','), list(sm.COLUMNS))


@unittest.skipUnless(r_ready(), 'Rscript with lme4, data.table, jsonlite')
class RFitTests(unittest.TestCase):
    def test_fit_recovers_planted_effects(self):
        generator = np.random.default_rng(3)
        n_types, n_tokens, effect, slope = 60, 10, 0.05, 0.02
        rows = 2 * n_types * n_tokens
        is_word = np.repeat([1, 0], n_types * n_tokens)
        types = np.repeat(np.arange(2 * n_types), n_tokens)
        speakers = generator.integers(30, size=rows)
        distance = generator.normal(1.5, 0.8, 2 * n_types)[types]
        outcome = (0.2 + effect * is_word + slope * distance
            + generator.normal(0, 0.02, 2 * n_types)[types]
            + generator.normal(0, 0.03, rows))
        table = dict(dataset=np.where(is_word == 1, 'word', 'cross_boundary'),
            is_word=is_word, type=np.array([f't{t}' for t in types]),
            speaker=np.array([f's{s}' for s in speakers]),
            component=np.array(['a', 'k'])[generator.integers(2, size=rows)],
            phraser_key=np.arange(rows).astype(str),
            n_phones=generator.integers(2, 9, rows), gain=outcome.copy(),
            precision=outcome.copy(), n_scored=np.full(rows, 10),
            competitor_phone=distance, competitor_feature=distance,
            baseline_phone=distance, baseline_feature=distance)
        table['precision'][0] = np.nan
        with tempfile.TemporaryDirectory() as directory:
            table_path = Path(directory) / 'queries.csv'
            sm.save_table(table_path, table)
            summary = sm.fit(table_path, Path(directory) / 'summary.json')
        for outcome_name, term in sm.FITS:
            result = summary[f'{outcome_name}~{term}']
            value = result['adjusted']['term']
            self.assertLess(value['ci_low'], slope)
            self.assertGreater(value['ci_high'], slope)
            self.assertAlmostEqual(result['is_word_change'],
                result['adjusted']['is_word']['estimate']
                - result['main']['is_word']['estimate'])
            self.assertAlmostEqual(result['term_mean']['word'],
                distance[is_word == 1][1 if outcome_name == 'precision'
                    else 0:].mean())
        self.assertEqual(summary['precision~competitor_phone']['n'],
            rows - 1)
        self.assertEqual(summary['gain~baseline_phone']['n'], rows)


if __name__ == '__main__':
    unittest.main()
