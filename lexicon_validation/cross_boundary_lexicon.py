from collections import Counter
from itertools import pairwise
from math import isfinite
from numbers import Real
from pathlib import Path
import pickle

from phraser import overlap
from phraser.sampling import cgn
from progressbar import progressbar

import lexicon_helper
from . import cross_boundary_sampling as sampling
from . import lv_locations as locations
from .cross_boundary_sampling import SamplingPlan, plan_sampling
from .cross_boundary_sampling import inspect_lexicon_phonemes


def load_markers(store, keys_path=locations.cross_boundary_marker_keys):
    '''Load a saved sample's markers in key-file order from its phraser store.'''
    with Path(keys_path).open('rb') as f:
        keys = pickle.load(f)
    return store.load_many(keys)


class CrossBoundaryLexicon:
    '''Hold phrase sequences and aggregate counts by phoneme string.'''

    def __init__(self, phrases, min_duration_ms=100, max_duration_ms=1500,
        block_unusable=True):
        '''phrases:          phrases to scan for boundary-crossing sequences
        min_duration_ms:  inclusive candidate duration minimum
        max_duration_ms:  inclusive candidate duration maximum
        block_unusable:   unusable and non-lexical words (CGN labels) block
                          the boundaries on both their sides; words without
                          phones always do
        '''
        for name, value in (('min_duration_ms', min_duration_ms),
            ('max_duration_ms', max_duration_ms)):
            if (isinstance(value, bool) or not isinstance(value, Real)
                or not isfinite(value) or value < 0):
                raise ValueError(f'{name} must be a finite nonnegative number')
        if min_duration_ms > max_duration_ms:
            raise ValueError('min_duration_ms must not exceed max_duration_ms')
        self.min_duration_ms = min_duration_ms
        self.max_duration_ms = max_duration_ms
        self.block_unusable = block_unusable
        self.successful_seed = None
        self.sampling_result = None
        ps = PhraseSequences
        print('building cross-boundary phrase sequences')
        self.phrase_sequences = [ps(phrase, parent=self)
            for phrase in progressbar(phrases)]

    def __repr__(self):
        n_sequences = sum(len(ps.sequences) for ps in self.phrase_sequences)
        m = f'cbl(phrases={len(self.phrase_sequences)}, '
        m += f'sequences={n_sequences})'
        return m

    @property
    def sequence_counts(self):
        '''Return candidate occurrence counts keyed by phoneme string.'''
        counts = Counter()
        for ps in self.phrase_sequences:
            for sequence in ps.sequences:
                counts[sequence.phoneme_sequence] += 1
        return counts

    @property
    def selected_sequence_counts(self):
        '''Return selected occurrence counts keyed by phoneme string.'''
        counts = Counter()
        for ps in self.phrase_sequences:
            for sequence in ps.selected_sequences:
                counts[sequence.phoneme_sequence] += 1
        return counts

    def available_sequence_counts(self):
        '''Return currently selectable occurrence counts by phoneme string.'''
        counts = Counter()
        for ps in self.phrase_sequences:
            for sequence in ps.available_sequences():
                counts[sequence.phoneme_sequence] += 1
        return counts

    def reset_selection(self):
        self.successful_seed = None
        self.sampling_result = None
        for ps in self.phrase_sequences:
            ps.reset_selection()

    def sample_lexicon(self, plan, random_seed=0, tries_per_round=3,
        max_attempts=100, min_types=2000):
        '''Search adaptive quotas, committing only the best successful sample.
        plan:             SamplingPlan containing token count and tolerance
        random_seed:      first seed; incremented once per attempt
        tries_per_round:  attempts before adjusting quotas
        max_attempts:     search budget, including attempts after success
        min_types:        floor for totals explored in 5% reduction steps
        Prefer the word-type goal; reduce only after failed sampling rounds.
        Once a total succeeds, retain it and optimize distribution fit.
        Inspect sampling_result for final quotas, counts, and successful seed.
        '''
        if any(ps.selected_sequences for ps in self.phrase_sequences):
            raise ValueError('reset selections before sampling a lexicon')
        result = sampling.sample_lexicon(self, plan, random_seed,
            tries_per_round, max_attempts, min_types)
        print('committing sampled tokens')
        for sequence in progressbar(result.tokens):
            sequence.parent.select(sequence)
        self.sampling_result = result
        self.successful_seed = result.seed
        return result.tokens

    def make_markers(self, store, save=False,
        keys_path=locations.cross_boundary_marker_keys):
        '''Return markers for the retained sample, optionally saving in bulk.
        Use the phraser store containing the source phrases. Repeated calls
        create new marker identifiers; no manifest or deduplication is added.
        When saving, pickle the ordered marker keys to keys_path afterward.
        Set keys_path=None to skip the key file. Previews never write keys.
        '''
        if self.sampling_result is None:
            raise ValueError('sample the lexicon before making markers')
        from phraser import make_markers

        if save and keys_path is not None:
            keys_path = Path(keys_path)
            keys_path.parent.mkdir(parents=True, exist_ok=True)
        data = [dict(label=token.phoneme_sequence, start=token.start,
            end=token.end, audio=token.audio, phrase=token.phrase)
            for token in self.sampling_result.tokens]
        markers = make_markers(data, store=store, save=save)
        if save and keys_path is not None:
            with keys_path.open('wb') as f:
                pickle.dump([marker.key for marker in markers], f)
        return markers

    def collect_candidate_tokens(self, tokens_per_type):
        '''Group tokens by phoneme string, keeping sufficiently frequent types.
        Exclude one-phone sequences, which cannot cross a word boundary.
        Require within_range phones and exclude other-speaker speech.
        Frequency is preliminary; candidates can still share source phones.
        '''
        tokens_by_type = {}
        starting_types = set()
        starting_tokens = 0
        print('grouping candidate tokens by phoneme string', flush=True)
        for ps in progressbar(self.phrase_sequences):
            for sequence in ps.sequences:
                if sequence.n_phones < 2: continue
                label = sequence.phoneme_sequence
                starting_types.add(label)
                starting_tokens += 1
                duration = sequence.end - sequence.start
                if not lexicon_helper.duration_is_eligible(duration,
                    self.min_duration_ms, self.max_duration_ms):
                    continue
                tokens_by_type.setdefault(label, []).append(sequence)
        print(f'Cross-boundary candidates: {len(starting_types):,} types, '
            f'{starting_tokens:,} tokens before duration filtering', flush=True)
        duration_types = len(tokens_by_type)
        duration_tokens = sum(map(len, tokens_by_type.values()))
        limits = f'{self.min_duration_ms:g}-{self.max_duration_ms:g} ms'
        _report_candidate_filter(f'Absolute duration ({limits})',
            len(starting_types), starting_tokens, duration_types,
            duration_tokens)
        del starting_types

        _filter_candidate_groups(tokens_by_type, _reliable_phones,
            'Phone flags within_range and timing certain')
        speech = _CandidateSpeechOverlap()
        _filter_candidate_groups(tokens_by_type, speech.is_clear,
            'Exclude overlapping speech')
        filtered_types = len(tokens_by_type)
        filtered_tokens = sum(map(len, tokens_by_type.values()))

        print(f'Keeping types with at least {tokens_per_type:,} tokens',
            flush=True)
        candidates = {}
        for label in progressbar(list(tokens_by_type)):
            tokens = tokens_by_type[label]
            if len(tokens) >= tokens_per_type:
                candidates[label] = sorted(tokens, key=lambda sequence: (
                    sequence.audio.filename,
                    getattr(sequence.phrase, 'key', b''),
                    sequence.start, sequence.end))
        frequency_types = len(candidates)
        frequency_tokens = sum(map(len, candidates.values()))
        _report_candidate_filter(f'Frequency (>= {tokens_per_type:,}/type)',
            filtered_types, filtered_tokens, frequency_types, frequency_tokens)
        print('Frequency losses are whole types below the token quota; '
            'duration token losses can leave their type eligible.', flush=True)
        return candidates


def _reliable_phones(sequence):
    '''Require within_range duration and certain timing on every phone.'''
    for phone in sequence.phones:
        if phone.duration_outlier != 'within_range': return False
        if phone.timing_uncertain: return False
    return True


def _filter_candidate_groups(groups, keep, stage):
    '''Filter tokens in place and report sequential token and type losses.'''
    before_types = len(groups)
    before_tokens = sum(map(len, groups.values()))
    for label in progressbar(list(groups)):
        tokens = [token for token in groups[label] if keep(token)]
        if tokens: groups[label] = tokens
        else: del groups[label]
    _report_candidate_filter(stage, before_types, before_tokens, len(groups),
        sum(map(len, groups.values())))


class _CandidateSpeechOverlap:
    '''Index all speakers' words once per recording for exact-span checks.'''

    def __init__(self):
        self.timelines = {}

    def is_clear(self, sequence):
        audio = sequence.audio
        key = getattr(audio, 'key', id(audio))
        if key not in self.timelines:
            self.timelines[key] = overlap._WordTimeline(audio.words)
        return not self.timelines[key].matching_words(sequence)


def _report_candidate_filter(stage, before_types, before_tokens, after_types,
    after_tokens):
    '''Print retained counts and losses for one candidate filtering stage.'''
    print(f'{stage}: {after_types:,} types, {after_tokens:,} tokens retained; '
        f'whole types removed: {before_types - after_types:,}; '
        f'tokens removed: {before_tokens - after_tokens:,}', flush=True)


class PhraseSequences:
    '''Hold a phrase's candidates and select spans without shared phones.'''

    def __init__(self, phrase, parent=None):
        self.phrase = phrase
        self.parent = parent
        self.make_cross_word_boundary_phone_sequences()
        self.selected_sequences = []
        self._occupied = bytearray(len(phrase.phones))

    def __repr__(self):
        m = f'ps(sequences={len(self.sequences)}, '
        m += f'selected={len(self.selected_sequences)})'
        return m

    def __eq__(self, other):
        if not isinstance(other, PhraseSequences): return NotImplemented
        return self.phrase is other.phrase

    def make_cross_word_boundary_phone_sequences(self):
        '''Set sequences crossing one boundary, excluding full linked words.
        Omit the left word's first phone and the right word's last phone.
        Pairs are adjacent phrase words; a word without phones (such as an
        unaligned AWD !-word) blocks the boundaries on both its sides, and
        so does an unusable or non-lexical word unless the parent lexicon
        sets block_unusable to False. start_index stays an offset into the
        phrase's time-ordered phones.
        '''
        phones = sorted(self.phrase.phones, key=lambda phone: phone.start)
        by_word = {}
        for phone in phones:
            by_word.setdefault(phone.word.key, []).append(phone)
        words = sorted(self.phrase.words, key=lambda w: (w.start, w.end))
        word_phones = [tuple(by_word.get(word.key, ())) for word in words]
        block = self.parent is None or self.parent.block_unusable
        blocked = [block and blocks_boundaries(word) for word in words]
        self.sequences = []
        word_start = 0
        for index, (left, right) in enumerate(pairwise(word_phones)):
            if not (blocked[index] or blocked[index + 1]):
                self._add_pair_sequences(left, right, word_start)
            word_start += len(left)

    def _add_pair_sequences(self, left, right, word_start):
        '''Add every left-tail plus right-head sequence of one word pair.'''
        for start in range(1, len(left)):
            for stop in range(1, len(right)):
                phones = left[start:] + right[:stop]
                sequence = CrossBoundarySequence(phones, word_start + start,
                    self)
                self.sequences.append(sequence)

    def can_select(self, sequence):
        if sequence.parent is not self: return False
        return not any(self._occupied[sequence.start_index:sequence.end_index])

    def select(self, sequence):
        if not self.can_select(sequence):
            message = 'sequence overlaps selection or is from another container'
            raise ValueError(message)
        occupied = b'\x01' * sequence.n_phones
        self._occupied[sequence.start_index:sequence.end_index] = occupied
        self.selected_sequences.append(sequence)
        return sequence

    def reset_selection(self):
        self.selected_sequences.clear()
        self._occupied = bytearray(len(self._occupied))

    def available_sequences(self):
        return [sequence for sequence in self.sequences
            if self.can_select(sequence)]


class CrossBoundarySequence:
    '''One occurrence; indices address time-ordered phrase phones.
    start_index: inclusive phone index; end_index is exclusive
    start, end:  audio timestamps in milliseconds
    '''

    def __init__(self, phones, start_index, parent):
        self.parent = parent
        self.phones = tuple(phones)
        if not self.phones: raise ValueError('phones must not be empty')
        self.start_index = start_index
        self.end_index = start_index + len(self.phones)
        self.phoneme_sequence = ' '.join(phone.label for phone in self.phones)
        self.start = self.phones[0].start
        self.end = self.phones[-1].end
        self.n_phones = len(self.phones)

    def __repr__(self):
        return f'cbs({self.phoneme_sequence!r}, {self.end - self.start}ms)'

    @property
    def phrase(self):
        return self.parent.phrase

    @property
    def audio(self):
        return self.phrase.audio

    @property
    def audio_id(self):
        return self.phrase.audio_id

    @property
    def speaker_id(self):
        return self.phrase.speaker_id

    @property
    def words(self):
        return self.phones[0].word, self.phones[-1].word

    @property
    def has_vowel(self):
        return any(phone.type == 'vowel' for phone in self.phones)

    def max_phone_gap(self):
        '''Return the largest gap between consecutive phones in milliseconds.'''
        return max((right.start - left.end
            for left, right in pairwise(self.phones)), default=0)

    def __eq__(self, other):
        if not isinstance(other, CrossBoundarySequence): return NotImplemented
        return self.phoneme_sequence == other.phoneme_sequence


def blocks_boundaries(word):
    '''Whether a word's label (CGN AWD) makes its boundaries unusable.'''
    return cgn.is_unusable_label(word.label) or cgn.is_non_lexical_label(
        word.label)


def filter_phrases_with_insufficient_words(phrases, min_words=2):
    '''Return phrases containing at least min_words words.'''
    return lexicon_helper.filter_phrases_with_insufficient_words(phrases,
        min_words)


def filter_phrases_for_cross_boundary_lexicon(phrases, min_words=2):
    '''Keep sufficiently long phrases from the selected recording material.'''
    print('filtering phrases by word count')
    return filter_phrases_with_insufficient_words(progressbar(phrases),
        min_words)
