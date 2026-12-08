from pathlib import Path
import sys
from types import SimpleNamespace
import tempfile
import unittest
from unittest import mock

import numpy as np
from phraser import Lexicon, Phone, Syllable, Word
from phraser.sampling.lexicon import Entry

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lexicon_validation import frequencies as fq


def lexicon(segment_class, counts):
    entries = {label: Entry(label, [], count)
        for label, count in counts.items()}
    return Lexicon(segment_class, entries)


COUNTS = dict(word={'de': 99, 'boom': 9, 'staat': 0},
    syllable={'d ə': 99, 'b oː m': 9}, phone={'d': 999, 'ə': 9, 'b': 99},
    cross_boundary_sequence={'ə b': 9})


STRINGS = {'ə b': (9, 2, 0)}


def phrase(*words):
    '''Build a phrase from (word key, phone labels) pairs in time order; an
    empty label string makes a word without phones.
    '''
    phones, phrase_words, start = [], [], 0
    for key, labels in words:
        word = SimpleNamespace(key=key, start=start)
        for label in labels.split():
            phones.append(SimpleNamespace(label=label, word=word,
                start=start))
            start += 1
        if not labels: start += 1
        word.end = start
        phrase_words.append(word)
    return SimpleNamespace(phones=phones[::-1], words=phrase_words[::-1])


def table(**columns):
    rows = dict(label=['boom', 'ə b'], left_word=['', 'de'],
        right_word=['', 'boom'], boundary_index=[-1, 1],
        syllables=['b oː m', 'd ə | b oː m'], phones=['b oː m', 'ə b'])
    rows.update(columns)
    return {name: np.asarray(values) for name, values in rows.items()}


class FrequencyTests(unittest.TestCase):
    def test_columns_split_word_and_cross_boundary_rows(self):
        columns = fq.frequency_columns(table(), COUNTS)
        np.testing.assert_array_equal(columns['word_log_freq'], [1, np.nan])
        np.testing.assert_array_equal(columns['left_word_log_freq'],
            [np.nan, 2])
        np.testing.assert_array_equal(columns['right_word_log_freq'],
            [np.nan, 1])
        np.testing.assert_array_equal(columns['sequence_log_freq'],
            [np.nan, 1])
        np.testing.assert_array_equal(columns['syllable_log_freq_mean'],
            [1, 1.5])
        np.testing.assert_array_equal(columns['syllable_log_freq_min'], [1, 1])
        # oː is unseen and counts as log10(0 + 1) = 0
        np.testing.assert_allclose(columns['phone_log_freq_mean'],
            [2 / 3, 1.5])

    def test_build_saves_unfiltered_counts_and_load_reads_them(self):
        builders = {name: mock.Mock(return_value=lexicon(cls, COUNTS[name]))
            for name, cls in (('word', Word), ('syllable', Syllable),
            ('phone', Phone))}
        store = mock.Mock()
        with (tempfile.TemporaryDirectory() as workspace,
            mock.patch.dict(fq.LEXICONS, builders),
            mock.patch.object(fq, 'count_cross_boundary_sequences',
                return_value=COUNTS['cross_boundary_sequence']) as sequences,
            mock.patch.object(fq, 'selected_cross_boundary_labels',
                return_value={'ə b'}),
            mock.patch.object(fq, 'count_strings',
                return_value=STRINGS) as strings):
            paths = fq.build_frequencies(store, workspace=workspace)
            self.assertEqual(set(paths), {*fq.NAMES, fq.STRINGS})
            strings.assert_called_once_with(store.phrases.all(), {'ə b'})
            self.assertEqual(fq.load_string_counts(workspace), STRINGS)
            for builder in builders.values():
                builder.assert_called_once_with(store=store, verbose=True,
                    **fq.UNFILTERED)
            self.assertEqual(fq.load_frequencies(workspace), COUNTS)
            fq.build_frequencies(store, workspace=workspace)
            sequences.assert_called_once()
            strings.assert_called_once()
            builders['word'].assert_called_once()
            fq.build_frequencies(store, overwrite=True, workspace=workspace)
            self.assertEqual(sequences.call_count, 2)
            self.assertEqual(strings.call_count, 2)

    def test_strings_are_counted_within_across_and_as_whole_words(self):
        phrases = [
            # across the boundary of de|boom
            phrase(('w1', 'd ə'), ('w2', 'b oː m')),
            # within one word, inside a longer word
            phrase(('w3', 'h ə b ə n')),
            # within one word and the whole word
            phrase(('w4', 'k a'), ('w5', 'ə b'), ('w6', 'n u')),
        ]
        counts = fq.count_strings(phrases, {'ə b', 'b oː m', 'x y'})
        self.assertEqual(counts['ə b'], (3, 2, 1))
        self.assertEqual(counts['b oː m'], (1, 1, 1))
        self.assertEqual(counts['x y'], (0, 0, 0))

    def test_strings_do_not_span_a_word_without_phones(self):
        phrases = [phrase(('w1', 'd ə'), ('w2', ''), ('w3', 'b oː m'))]
        counts = fq.count_strings(phrases, {'ə b', 'b oː m'})
        self.assertEqual(counts['ə b'], (0, 0, 0))
        self.assertEqual(counts['b oː m'], (1, 1, 1))

    def test_missing_files_are_reported(self):
        with tempfile.TemporaryDirectory() as workspace:
            with self.assertRaisesRegex(FileNotFoundError,
                'build_frequencies'):
                fq.load_frequencies(workspace)


if __name__ == '__main__':
    unittest.main()
