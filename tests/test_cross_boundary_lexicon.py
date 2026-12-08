import pathlib
import sys
import unittest
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from lexicon_validation import cross_boundary_lexicon as cbl


def make_phrase(words, component='b', start=1000, variant='nl'):
    '''Make consecutive phones with distinct word keys and audio metadata.'''
    filename = f'/cgn/comp-{component}/{variant}/test.wav'
    audio = SimpleNamespace(filename=filename)
    phones = []
    phrase_words = []
    for word_index, labels in enumerate(words):
        word = SimpleNamespace(key=word_index, label=''.join(labels),
            start=start + len(phones) * 100, audio_id=b'audio',
            speaker_id=b'speaker')
        phrase_words.append(word)
        for label in labels:
            phone_start = start + len(phones) * 100
            phone = SimpleNamespace(label=label, start=phone_start,
                end=phone_start + 100, word=word,
                duration_outlier='within_range', timing_uncertain=False)
            phones.append(phone)
        word.end = start + len(phones) * 100
    audio.words = list(phrase_words)
    return SimpleNamespace(phones=phones, words=phrase_words, audio=audio,
        audio_id=b'audio', speaker_id=b'speaker')


def find_sequence(ps, start, end):
    '''Find an occurrence by its half-open phone-index range.'''
    return next(sequence for sequence in ps.sequences
        if (sequence.start_index, sequence.end_index) == (start, end))


class ExtractionTests(unittest.TestCase):
    def test_extracts_all_and_only_single_boundary_spans(self):
        phrase = make_phrase([['a', 'b'], ['c', 'd'], ['e', 'f']])
        ps = cbl.PhraseSequences(phrase)
        expected = [(1, 3), (3, 5)]
        actual = [(s.start_index, s.end_index) for s in ps.sequences]
        self.assertEqual(actual, expected)
        for sequence in ps.sequences:
            with self.subTest(span=(sequence.start_index, sequence.end_index)):
                phones = phrase.phones[sequence.start_index:sequence.end_index]
                self.assertEqual(sequence.phones, tuple(phones))
                changes = sum(a.word.key != b.word.key
                    for a, b in zip(phones, phones[1:]))
                self.assertEqual(changes, 1)
                left = [p for p in phrase.phones if p.word is phones[0].word]
                right = [p for p in phrase.phones if p.word is phones[-1].word]
                self.assertIsNot(phones[0], left[0])
                self.assertIsNot(phones[-1], right[-1])
                self.assertIs(sequence.parent, ps)

    def test_unusable_and_non_lexical_words_block_their_boundaries(self):
        phrase = make_phrase([['a', 'b'], ['c', 'd'], ['e', 'f'], ['g', 'h'],
            ['i', 'j']])
        phrase.words[1].label = 'vij*a'
        phrase.words[3].label = 'uh'
        ps = cbl.PhraseSequences(phrase)
        self.assertEqual(ps.sequences, [])
        phrase.words[3].label = 'Boom'
        ps = cbl.PhraseSequences(phrase)
        self.assertEqual([(s.start_index, s.end_index) for s in ps.sequences],
            [(5, 7), (7, 9)])

    def test_block_unusable_false_keeps_label_boundaries(self):
        phrase = make_phrase([['a', 'b'], ['c', 'd'], ['e', 'f']])
        phrase.words[1].label = 'xxx'
        with redirect_stdout(StringIO()):
            blocked = cbl.CrossBoundaryLexicon([phrase])
            kept = cbl.CrossBoundaryLexicon([phrase], block_unusable=False)
        self.assertEqual(blocked.sequence_counts, Counter())
        self.assertEqual(kept.sequence_counts, Counter({'b c': 1, 'd e': 1}))

    def test_orders_phones_by_time_without_reordering_phrase(self):
        phrase = make_phrase([['a', 'b'], ['c', 'd']])
        phrase.phones.reverse()
        original = list(phrase.phones)
        ps = cbl.PhraseSequences(phrase)
        self.assertEqual([s.phoneme_sequence for s in ps.sequences],
            ['b c'])
        self.assertEqual(phrase.phones, original)
        self.assertEqual([(s.start_index, s.end_index) for s in ps.sequences],
            [(1, 3)])

    def test_empty_and_single_word_phrases_have_no_candidates(self):
        for words in ([], [['a']], [['a', 'b', 'c']]):
            with self.subTest(words=words):
                self.assertEqual(cbl.PhraseSequences(
                    make_phrase(words)).sequences, [])

    def test_one_phone_words_cannot_supply_partial_word_spans(self):
        for words in ([['a'], ['n']], [['a'], ['n', 'd']],
            [['a', 'b'], ['n']]):
            with self.subTest(words=words):
                self.assertEqual(cbl.PhraseSequences(
                    make_phrase(words)).sequences, [])

    def test_word_without_phones_blocks_both_boundaries(self):
        phrase = make_phrase([['a', 'b'], [], ['c', 'd'], ['e', 'f']])
        ps = cbl.PhraseSequences(phrase)
        self.assertEqual([s.phoneme_sequence for s in ps.sequences], ['d e'])
        self.assertEqual([(s.start_index, s.end_index) for s in ps.sequences],
            [(3, 5)])

    def test_equal_word_labels_still_have_distinct_word_boundaries(self):
        phrase = make_phrase([['a', 'a'], ['a', 'a'], ['a', 'a']])
        ps = cbl.PhraseSequences(phrase)
        self.assertEqual([(s.start_index, s.end_index) for s in ps.sequences],
            [(1, 3), (3, 5)])

    def test_rebuilding_sets_sequences_and_returns_none(self):
        ps = cbl.PhraseSequences(make_phrase([['x', 'a'], ['n', 'x']]))
        result = ps.make_cross_word_boundary_phone_sequences()
        self.assertIsNone(result)
        self.assertEqual(len(ps.sequences), 1)
        self.assertEqual(ps.sequences[0].phoneme_sequence, 'a n')


class SequenceTests(unittest.TestCase):
    def test_words_exposes_the_two_linked_word_objects_in_order(self):
        phrase = make_phrase([['a', 'b'], ['c', 'd'], ['e']])
        ps = cbl.PhraseSequences(phrase)
        for sequence in ps.sequences:
            with self.subTest(span=(sequence.start_index, sequence.end_index)):
                left, right = sequence.words
                self.assertIs(left, sequence.phones[0].word)
                self.assertIs(right, sequence.phones[-1].word)
                self.assertIsNot(left, right)

    def test_exposes_parent_phrase_audio_indices_times_and_labels(self):
        phrase = make_phrase([['tʃ', 'aː'], ['n', 'd']])
        ps = cbl.PhraseSequences(phrase)
        sequence = find_sequence(ps, 1, 3)
        self.assertIs(sequence.parent, ps)
        self.assertIs(sequence.phrase, phrase)
        self.assertIs(sequence.audio, phrase.audio)
        self.assertEqual(sequence.phoneme_sequence, 'aː n')
        self.assertEqual(sequence.n_phones, 2)
        self.assertEqual((sequence.start, sequence.end), (1100, 1300))
        self.assertEqual((sequence.start_index, sequence.end_index), (1, 3))
        self.assertEqual(repr(sequence), "cbs('aː n', 200ms)")

    def test_equality_compares_phone_strings_across_occurrences(self):
        first = cbl.PhraseSequences(make_phrase([['x', 'a'], ['n', 'x']],
            start=0))
        second = cbl.PhraseSequences(make_phrase([['x', 'a'], ['n', 'x']],
            start=5000))
        different = cbl.PhraseSequences(make_phrase([['x', 'a'], ['m', 'x']]))
        self.assertEqual(first.sequences[0], second.sequences[0])
        self.assertNotEqual(first.sequences[0], different.sequences[0])
        self.assertIs(first.sequences[0].__eq__('a n'), NotImplemented)

    def test_empty_phone_sequence_is_rejected(self):
        ps = cbl.PhraseSequences(make_phrase([]))
        with self.assertRaisesRegex(ValueError, 'empty'):
            cbl.CrossBoundarySequence([], 0, ps)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.ps = cbl.PhraseSequences(
            make_phrase([['a', 'b', 'c'], ['d', 'e', 'f'],
                ['g', 'h', 'i']]))

    def test_selection_blocks_overlap_but_allows_touching_intervals(self):
        first = find_sequence(self.ps, 1, 4)
        overlapping = find_sequence(self.ps, 2, 5)
        adjacent = find_sequence(self.ps, 4, 7)
        self.assertIs(self.ps.select(first), first)
        self.assertFalse(self.ps.can_select(first))
        self.assertFalse(self.ps.can_select(overlapping))
        with self.assertRaises(ValueError):
            self.ps.select(overlapping)
        self.assertTrue(self.ps.can_select(adjacent))
        self.ps.select(adjacent)
        self.assertEqual([(s.start_index, s.end_index)
            for s in self.ps.selected_sequences], [(1, 4), (4, 7)])

    def test_reselecting_same_occurrence_is_rejected(self):
        sequence = self.ps.sequences[0]
        self.ps.select(sequence)
        with self.assertRaises(ValueError):
            self.ps.select(sequence)
        self.assertEqual(len(self.ps.selected_sequences), 1)

    def test_owner_identity_matters_even_for_the_same_phrase(self):
        other = cbl.PhraseSequences(self.ps.phrase)
        sequence = other.sequences[0]
        self.assertEqual(self.ps, other)
        self.assertFalse(self.ps.can_select(sequence))
        with self.assertRaises(ValueError):
            self.ps.select(sequence)

    def test_non_overlapping_equal_strings_are_both_selectable(self):
        ps = cbl.PhraseSequences(make_phrase([['x', 'a'], ['n', 'x'],
            ['x', 'a'], ['n', 'x']]))
        first = find_sequence(ps, 1, 3)
        second = find_sequence(ps, 5, 7)
        self.assertEqual(first, second)
        ps.select(first)
        ps.select(second)
        self.assertEqual(len(ps.selected_sequences), 2)

    def test_available_sequences_and_reset_follow_selection(self):
        self.ps.select(find_sequence(self.ps, 1, 4))
        self.assertEqual([(s.start_index, s.end_index)
            for s in self.ps.available_sequences()],
            [(4, 7), (4, 8), (5, 7), (5, 8)])
        self.assertEqual(repr(self.ps), 'ps(sequences=8, selected=1)')
        self.ps.reset_selection()
        self.assertEqual(self.ps.selected_sequences, [])
        self.assertEqual(len(self.ps.available_sequences()), 8)
        self.assertTrue(all(self.ps.can_select(s) for s in self.ps.sequences))

    def test_phrase_container_equality_uses_phrase_object_identity(self):
        same = cbl.PhraseSequences(self.ps.phrase)
        equivalent = cbl.PhraseSequences(
            make_phrase([['a', 'b', 'c'], ['d', 'e', 'f'],
                ['g', 'h', 'i']]))
        self.assertIsNone(self.ps.parent)
        self.assertEqual(self.ps.phrase, equivalent.phrase)
        self.assertEqual(self.ps, same)
        self.assertNotEqual(self.ps, equivalent)
        self.assertIs(self.ps.__eq__(self.ps.phrase), NotImplemented)


class LexiconTests(unittest.TestCase):
    def test_markers_require_a_successful_sample(self):
        lexicon = cbl.CrossBoundaryLexicon([])
        with self.assertRaisesRegex(ValueError, 'sample the lexicon'):
            lexicon.make_markers(None)

    def make_duration_lexicon(self, durations, **kwargs):
        phrases = []
        for duration in durations:
            phrase = make_phrase([['edge', 'a'], ['n', 'edge']])
            for i, phone in enumerate(phrase.phones):
                phone.start = i * duration / 2
                phone.end = (i + 1) * duration / 2
            phrases.append(phrase)
        return cbl.CrossBoundaryLexicon(phrases, **kwargs)

    def test_candidate_reports_separate_token_losses_and_whole_type_losses(self):
        retained = self.make_duration_lexicon([200] * 10 + [1400, 99])
        infrequent = self.make_duration_lexicon([250, 260])
        too_long = self.make_duration_lexicon([1501])
        for ps in infrequent.phrase_sequences:
            ps.sequences[0].phoneme_sequence = 'b c'
        too_long.phrase_sequences[0].sequences[0].phoneme_sequence = 'd e'
        retained.phrase_sequences += infrequent.phrase_sequences
        retained.phrase_sequences += too_long.phrase_sequences
        outlier = retained.phrase_sequences[10].sequences[0].phones[0]
        outlier.duration_outlier = 'long'
        expected = [ps.sequences[0] for ps in retained.phrase_sequences[:10]]
        output = StringIO()
        with redirect_stdout(output):
            candidates = retained.collect_candidate_tokens(10)
        report = output.getvalue()
        self.assertIn('3 types, 15 tokens before duration filtering', report)
        self.assertIn('Absolute duration (100-1500 ms): 2 types, '
            '13 tokens retained; whole types removed: 1; tokens removed: 2',
            report)
        self.assertIn('Phone flags within_range and timing certain: 2 types, '
            '12 tokens retained; '
            'whole types removed: 0; tokens removed: 1', report)
        self.assertIn('Frequency (>= 10/type): 1 types, 10 tokens retained; '
            'whole types removed: 1; tokens removed: 2', report)
        self.assertIn('whole types below the token quota', report)
        self.assertEqual(list(candidates), ['a n'])
        self.assertEqual([id(token) for token in candidates['a n']],
            [id(token) for token in expected])

    def test_empty_candidates_report_zero_counts_for_all_filters(self):
        lexicon = cbl.CrossBoundaryLexicon([])
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual(lexicon.collect_candidate_tokens(100), {})
        report = output.getvalue()
        self.assertIn('0 types, 0 tokens before duration filtering', report)
        self.assertEqual(report.count(
            'whole types removed: 0; tokens removed: 0'), 4)

    def test_duration_limits_are_inclusive_and_precede_frequency(self):
        lexicon = self.make_duration_lexicon([99, 100, 1500, 1501])
        self.assertEqual(lexicon.min_duration_ms, 100)
        self.assertEqual(lexicon.max_duration_ms, 1500)
        candidates = lexicon.collect_candidate_tokens(2)
        self.assertEqual([t.end - t.start for t in candidates['a n']],
            [100, 1500])
        self.assertEqual(lexicon.collect_candidate_tokens(3), {})
        # Raw extraction remains available for inspection.
        self.assertEqual(lexicon.sequence_counts, {'a n': 4})

    def test_custom_duration_limits_apply_to_planning_and_sampling(self):
        lexicon = self.make_duration_lexicon([100, 200, 300],
            min_duration_ms=200, max_duration_ms=200)
        plan = cbl.plan_sampling(lexicon, {2: 1}, n_tokens=1)
        self.assertEqual(plan.eligible, {2: 1})
        tokens = lexicon.sample_lexicon(plan, min_types=1, max_attempts=1)
        self.assertEqual([t.end - t.start for t in tokens], [200])
        self.assertEqual(lexicon.sequence_counts, {'a n': 3})

    def test_within_range_phones_do_not_receive_another_iqr_filter(self):
        lexicon = self.make_duration_lexicon([200] * 10 + [1400])
        candidates = lexicon.collect_candidate_tokens(10)
        self.assertEqual(len(candidates['a n']), 11)
        self.assertEqual({s.end - s.start for s in candidates['a n']},
            {200, 1400})
        self.assertEqual(len(lexicon.collect_candidate_tokens(11)['a n']), 11)

    def test_each_phone_must_be_positively_assessed_within_range(self):
        for state in ('unset', 'short', 'long'):
            for position in (0, 1):
                with self.subTest(state=state, position=position):
                    lexicon = self.make_duration_lexicon([200, 200])
                    sequence = lexicon.phrase_sequences[0].sequences[0]
                    sequence.phones[position].duration_outlier = state
                    self.assertEqual(lexicon.collect_candidate_tokens(2), {})
                    retained = lexicon.collect_candidate_tokens(1)['a n']
                    self.assertEqual(len(retained), 1)

    def test_timing_uncertain_phones_are_excluded(self):
        for position in (0, 1):
            with self.subTest(position=position):
                lexicon = self.make_duration_lexicon([200, 200])
                sequence = lexicon.phrase_sequences[0].sequences[0]
                sequence.phones[position].timing_uncertain = True
                self.assertEqual(lexicon.collect_candidate_tokens(2), {})
                retained = lexicon.collect_candidate_tokens(1)['a n']
                self.assertEqual(len(retained), 1)

    def test_overlap_uses_exact_target_span_and_other_speaker_speech(self):
        for start, end, speaker, label, kept in (
            (1100, 1300, b'other', 'speech', False),
            (1050, 1100, b'other', 'speech', True),
            (1300, 1350, b'other', 'speech', True),
            (1000, 1050, b'other', 'speech', True),
            (1100, 1300, b'speaker', 'speech', True),
            (1100, 1300, b'other', '<p:>', True)):
            with self.subTest(start=start, end=end, speaker=speaker,
                label=label):
                phrase = make_phrase([['edge', 'a'], ['n', 'edge']])
                other = SimpleNamespace(start=start, end=end, label=label,
                    audio_id=phrase.audio_id, speaker_id=speaker)
                phrase.audio.words.append(other)
                lexicon = cbl.CrossBoundaryLexicon([phrase])
                candidates = lexicon.collect_candidate_tokens(1)
                self.assertEqual('a n' in candidates, kept)

    def test_overlap_timeline_is_built_once_per_recording(self):
        phrase = make_phrase([['edge', 'a', 'b'], ['n', 'm', 'edge']])
        lexicon = cbl.CrossBoundaryLexicon([phrase])
        with patch.object(cbl.overlap, '_WordTimeline',
            wraps=cbl.overlap._WordTimeline) as timeline:
            lexicon.collect_candidate_tokens(1)
        self.assertEqual(timeline.call_count, 1)

    def test_candidate_order_is_independent_of_phrase_order(self):
        lexicon = self.make_duration_lexicon([200, 220, 240, 260])
        for i, ps in enumerate(lexicon.phrase_sequences):
            ps.phrase.key = i.to_bytes(4, 'big')
        original = lexicon.collect_candidate_tokens(1)['a n']
        lexicon.phrase_sequences.reverse()
        reordered = lexicon.collect_candidate_tokens(1)['a n']
        self.assertEqual([id(token) for token in original],
            [id(token) for token in reordered])

    def test_invalid_duration_limits_are_rejected(self):
        for kwargs in (dict(min_duration_ms=-1), dict(max_duration_ms=-1),
            dict(min_duration_ms=1501), dict(min_duration_ms=True),
            dict(max_duration_ms='1500'), dict(min_duration_ms=None),
            dict(min_duration_ms=float('nan')),
            dict(max_duration_ms=float('inf'))):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    cbl.CrossBoundaryLexicon([], **kwargs)

    def test_aggregated_counts_track_selection_and_reset(self):
        phrases = [make_phrase([['x', 'a'], ['n', 'x'],
            ['x', 'a'], ['n', 'x']]),
            make_phrase([['x', 'a'], ['n', 'x']])]
        lexicon = cbl.CrossBoundaryLexicon(phrases)
        expected = Counter({'a n': 3, 'x x': 1})
        self.assertEqual(lexicon.sequence_counts, expected)
        self.assertEqual(lexicon.available_sequence_counts(), expected)
        self.assertEqual(lexicon.selected_sequence_counts, Counter())
        self.assertEqual(repr(lexicon), 'cbl(phrases=2, sequences=4)')
        for phrase, ps in zip(phrases, lexicon.phrase_sequences):
            self.assertIs(ps.parent, lexicon)
            self.assertIs(ps.phrase, phrase)
            self.assertIs(ps.sequences[0].parent.parent, lexicon)
            ps.select(ps.sequences[0])
        self.assertEqual(lexicon.selected_sequence_counts, Counter({'a n': 2}))
        self.assertEqual(lexicon.available_sequence_counts(),
            Counter({'a n': 1, 'x x': 1}))
        self.assertEqual(lexicon.sequence_counts, expected)
        lexicon.reset_selection()
        self.assertEqual(lexicon.selected_sequence_counts, Counter())
        self.assertEqual(lexicon.available_sequence_counts(), expected)

    def test_empty_lexicon(self):
        lexicon = cbl.CrossBoundaryLexicon([])
        self.assertEqual(lexicon.phrase_sequences, [])
        self.assertEqual(lexicon.sequence_counts, Counter())
        self.assertEqual(lexicon.selected_sequence_counts, Counter())
        self.assertEqual(lexicon.available_sequence_counts(), Counter())
        lexicon.reset_selection()
        self.assertEqual(repr(lexicon), 'cbl(phrases=0, sequences=0)')


class FilteringTests(unittest.TestCase):
    def test_word_count_filter_keeps_phrases_with_at_least_two_words(self):
        phrases = [make_phrase([]), make_phrase([['a']]),
            make_phrase([['a'], ['n']]), make_phrase([['a'], ['n'], ['d']])]
        for function in (cbl.filter_phrases_with_insufficient_words,
            cbl.filter_phrases_for_cross_boundary_lexicon):
            with self.subTest(function=function.__name__):
                filtered = function(phrases)
                self.assertEqual(filtered, phrases[2:])
                self.assertIs(filtered[0], phrases[2])
                self.assertEqual(function(phrases, min_words=3), phrases[3:])
                self.assertEqual(function([]), [])

    def test_corpus_filters_are_not_reapplied_to_local_material(self):
        dutch = make_phrase([['a'], ['n']])
        dutch.overlap = True
        flemish = make_phrase([['a'], ['n']], variant='vl')
        former_exclusions = [make_phrase([['a'], ['n']], component=c)
            for c in 'acdhm']
        phrases = [dutch, flemish] + former_exclusions
        self.assertEqual(cbl.filter_phrases_for_cross_boundary_lexicon(
            phrases), phrases)
        flemish.audio.filename = 'local-recording.wav'
        self.assertEqual(cbl.filter_phrases_for_cross_boundary_lexicon(
            phrases), phrases)


if __name__ == '__main__':
    unittest.main()
