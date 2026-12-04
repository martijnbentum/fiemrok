'''Select the word dataset for lexicon validation.'''

from pathlib import Path
import pickle
from time import monotonic

import phraser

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

    Words need at least 2 phones, no recorded timing concern, the store's
    within_range duration flag (per-type fences assessed over the whole
    source store), and phones that cover the whole word span. Token keys
    follow label order, then key order. Print Phraser's report of token and
    type losses per filtering stage.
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
        exclude_overlap=exclude_overlap, verbose=verbose)
    lexicon = keep_complete_words(lexicon, store, n_tokens, verbose)
    if verbose:
        print(lexicon.report, flush=True)
        print(f'Eligible inventory: {len(lexicon):,} types; '
            f'{lexicon.n_tokens:,} tokens; {monotonic() - started:.1f}s',
            flush=True)
    return lexicon


def keep_complete_words(lexicon, store, n_tokens=None, verbose=True):
    '''Drop word tokens whose phones leave part of the word span uncovered.
    lexicon:   Word Lexicon without a retention cap
    store:     open Phraser store holding the lexicon's words
    n_tokens:  optional quota; types falling below it are dropped

    AWD assigns a phone shared across a word boundary (FON '=') to one word
    only, and leaves some segments unlabelled; such tokens miss phones.
    Adds a report stage, plus a quota stage when n_tokens is given.
    '''
    started = monotonic()
    if verbose: print('Checking phone coverage of word spans...', flush=True)
    incomplete = incomplete_word_keys(store)
    report = lexicon.report
    entries = {}
    for label, entry in lexicon.items():
        keys = [key for key in entry.keys if key not in incomplete]
        if keys: entries[label] = phraser.Entry(label, keys, len(keys))
    after = sum(len(entry.keys) for entry in entries.values())
    below = None
    if n_tokens is not None:
        below = sum(lexicon[label].retained_count >= n_tokens
            and (label not in entries or len(entries[label].keys) < n_tokens)
            for label in lexicon)
    report.add_stage('Phones cover the word span', lexicon.n_tokens, after,
        len(lexicon), len(entries), below)
    if n_tokens is not None:
        kept = {label: entry for label, entry in entries.items()
            if len(entry.keys) >= n_tokens}
        report.add_stage(f'At least {n_tokens} tokens per type', after,
            sum(len(entry.keys) for entry in kept.values()), len(entries),
            len(kept), 0)
        entries = kept
    if verbose:
        print(f'Phone coverage checked in {monotonic() - started:.1f}s',
            flush=True)
    return phraser.Lexicon(lexicon.segment_class, entries, report)


def incomplete_word_keys(store):
    '''Return keys of words whose phones do not tile the word span.'''
    keys = set()
    for audio in store.audios.all():
        for word in audio.words:
            if not complete_phones(word): keys.add(word.key)
    return keys


def complete_phones(word):
    '''Return True when phones tile the word span without gaps.'''
    phones = sorted(word.phones, key=lambda phone: phone.start)
    if not phones: return False
    if phones[0].start != word.start or phones[-1].end != word.end:
        return False
    return all(a.end == b.start for a, b in zip(phones, phones[1:]))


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
