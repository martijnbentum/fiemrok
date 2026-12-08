'''Select the word dataset for lexicon validation.'''

from pathlib import Path
import pickle
from time import monotonic

import phraser
from phraser.sampling import cgn

from .cross_boundary_sampling import validate_integer


def select_words(store, n_tokens=None, min_duration_ms=100,
    max_duration_ms=1500, verbose=True, exclude_overlap=True):
    '''Build an eligible word inventory; sample it separately with .sample().
    store:            open local Phraser material store
    n_tokens:         optional minimum eligible occurrences; None keeps all types
    min_duration_ms:  inclusive absolute duration minimum
    max_duration_ms:  inclusive absolute duration maximum
    verbose:          print loading, scan progress and the final report
    exclude_overlap:  exclude words overlapping another speaker's speech

    Words need at least 2 phones that tile the word span, no recorded
    timing concern, the store's within_range duration flag (per-type fences
    assessed over the whole source store) and no overlap with another
    speaker's speech. The exclusions (word_exclusions) then drop unusable,
    non-lexical and capitalised labels, words missing a shared phone and
    words touching an unreliable word. Token keys follow label order, then
    key order. Print Phraser's report of token and type losses per stage.
    '''
    if n_tokens is not None:
        validate_integer(n_tokens, 'n_tokens', minimum=1)
    if verbose:
        print('Building the word lexicon from local materials...', flush=True)
    started = monotonic()
    lexicon = phraser.build_word_lexicon(store=store,
        min_tokens_per_type=n_tokens, max_retained_tokens_per_type=None,
        min_duration_ms=min_duration_ms,
        max_duration_ms=max_duration_ms, min_phones=2,
        exclude_duration_outliers=True, exclude_timing_uncertain=True,
        exclude_overlap=exclude_overlap, require_complete_phones=True,
        exclude=word_exclusions(), verbose=verbose)
    if verbose:
        print(lexicon.report, flush=True)
        print(f'Eligible inventory: {len(lexicon):,} types; '
            f'{lexicon.n_tokens:,} tokens; {monotonic() - started:.1f}s',
            flush=True)
    return lexicon


def word_exclusions():
    '''Return the word exclude conditions in report order: label rules
    first, then the neighbour rule.
    '''
    conditions = cgn.word_exclusions()
    touches = conditions.pop('Touches an unreliable word')
    conditions['Label has capitals'] = has_capitals
    conditions['Missing shared phone'] = misses_shared_phone
    conditions['Touches an unreliable word'] = touches
    return conditions


def has_capitals(word, previous, next_word):
    '''Exclude condition: the label has capitals (mostly names in CGN).'''
    return word.label != word.label.lower()


def misses_shared_phone(word, previous, next_word):
    '''Exclude condition: a shared phone at the word edge went to the
    neighbouring word, so the word lacks it.
    '''
    return bool(word.missing_shared_phone)


def save_selected_word_keys(keys, path):
    '''Save an ordered word-key selection.'''
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as handle:
        pickle.dump(list(keys), handle)


def load_selected_word_keys(path):
    '''Load an ordered word-key selection.'''
    with Path(path).open('rb') as handle:
        return pickle.load(handle)
