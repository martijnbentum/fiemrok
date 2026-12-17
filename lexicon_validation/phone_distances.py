'''Phone-string distances for the phone-distance controls.

Defined in docs/PLAN_word_effect_secondary_phone_distance.md. Per query of
one dataset, against the tokens of other types from other speakers:

    competitor distance: mean raw edit distance to the k nearest tokens
    baseline distance:   mean normalised edit distance to all tokens
                         (edit cost / phone count of the longer string)

Both with phone distance (every edit costs 1) and feature distance
(substitution costs the share of differing distinctive features). Edit
distances are computed once per distinct phone string and measure, as one
row against all distinct strings, shared by every query with that string.
'''

import numba
import numpy as np
from phraser.phonology.phone_features import get_feature_vector


K = 10
MEASURES = ('phone', 'feature')


def query_distances(features, k=K):
    '''Return competitor and baseline distance per query for both measures.

    features:  label, speaker and phones (space-separated) per row of one
               dataset
    k:         number of nearest eligible tokens for competitor distance
    Returns a dict with competitor_phone, competitor_feature,
    baseline_phone and baseline_feature, one value per row.
    '''
    strings, inventory = _string_codes(features['phones'])
    tokens = _token_index(features, strings['token_string'])
    result = {}
    for measure in MEASURES:
        cost = cost_matrix(inventory, measure)
        competitor, baseline = _all_rows(strings['codes'],
            strings['lengths'], cost, strings['counts'], *tokens, k)
        _check_complete(competitor, baseline, k)
        result[f'competitor_{measure}'] = competitor
        result[f'baseline_{measure}'] = baseline
    return result


def cost_matrix(inventory, measure):
    '''Return the phone x phone substitution cost for one measure.'''
    if measure == 'phone':
        return 1. - np.eye(len(inventory))
    if measure != 'feature': raise ValueError(f'unknown measure {measure}')
    vectors = [get_feature_vector(phone) for phone in inventory]
    missing = [p for p, v in zip(inventory, vectors) if v is None]
    if missing:
        message = f'phones without a feature vector: {missing}'
        raise ValueError(message)
    vectors = np.array(vectors)
    return np.not_equal(vectors[:, None], vectors[None]).mean(axis=2)


def string_distance(a, b, measure):
    '''Return the edit distance between two space-separated phone strings.'''
    inventory = sorted(set(a.split()) | set(b.split()))
    code = {phone: i for i, phone in enumerate(inventory)}
    a, b = [np.array([code[p] for p in s.split()], dtype=np.int64)
        for s in (a, b)]
    return _edit_distance(a, b, cost_matrix(inventory, measure))


def _string_codes(phones):
    '''Return distinct strings as padded phone codes, with token counts.'''
    phones = np.asarray(phones).astype(str)
    distinct, token_string, counts = np.unique(phones, return_inverse=True,
        return_counts=True)
    split = [s.split() for s in distinct]
    inventory = sorted({p for s in split for p in s})
    code = {phone: i for i, phone in enumerate(inventory)}
    lengths = np.array([len(s) for s in split], dtype=np.int64)
    codes = np.full((len(split), lengths.max()), -1, dtype=np.int64)
    for i, s in enumerate(split): codes[i, :len(s)] = [code[p] for p in s]
    strings = dict(codes=codes, lengths=lengths, token_string=token_string,
        counts=counts.astype(np.int64))
    return strings, inventory


def _token_index(features, token_string):
    '''Return token arrays grouped by query string, type and speaker.'''
    types = np.unique(features['label'], return_inverse=True)[1]
    speakers = np.unique(features['speaker'], return_inverse=True)[1]
    by_string, string_starts = _groups(token_string)
    by_type, type_starts = _groups(types)
    by_speaker, speaker_starts = _groups(speakers)
    return (token_string, types.astype(np.int64),
        speakers.astype(np.int64), by_string, string_starts, by_type,
        type_starts, by_speaker, speaker_starts)


def _groups(ids):
    '''Return row indices ordered by group id and each group's start.'''
    order = np.argsort(ids, kind='stable').astype(np.int64)
    starts = np.searchsorted(ids[order], np.arange(ids.max() + 2))
    return order, starts.astype(np.int64)


def _check_complete(competitor, baseline, k):
    '''Raise when a query has too few eligible tokens.'''
    n_short = int(np.isnan(competitor).sum())
    n_empty = int(np.isnan(baseline).sum())
    if n_short or n_empty:
        message = (f'{n_short} queries with fewer than {k} eligible '
            f'competitors, {n_empty} with an empty baseline pool')
        raise ValueError(message)


@numba.njit(cache=True)
def _edit_distance(a, b, cost):
    '''Weighted Levenshtein distance with unit insertion and deletion.'''
    previous = np.arange(len(b) + 1).astype(np.float64)
    current = np.empty(len(b) + 1)
    for i in range(1, len(a) + 1):
        current[0] = i
        for j in range(1, len(b) + 1):
            current[j] = min(previous[j] + 1., current[j - 1] + 1.,
                previous[j - 1] + cost[a[i - 1], b[j - 1]])
        previous, current = current, previous
    return previous[len(b)]


@numba.njit(cache=True, parallel=True)
def _all_rows(codes, lengths, cost, counts, token_string, types, speakers,
    by_string, string_starts, by_type, type_starts, by_speaker,
    speaker_starts, k):
    '''Return competitor and baseline distance per token (NaN if short).'''
    n_strings, n_tokens = len(lengths), len(token_string)
    competitor = np.full(n_tokens, np.nan)
    baseline = np.full(n_tokens, np.nan)
    for q in numba.prange(n_strings):
        raw = np.empty(n_strings)
        normalised = np.empty(n_strings)
        a = codes[q, :lengths[q]]
        for s in range(n_strings):
            raw[s] = _edit_distance(a, codes[s, :lengths[s]], cost)
            normalised[s] = raw[s] / max(lengths[q], lengths[s])
        order = np.argsort(raw)
        total = (counts * normalised).sum()
        n_total = counts.sum()
        excluded = np.zeros(n_strings, dtype=np.int64)
        for i in range(string_starts[q], string_starts[q + 1]):
            token = by_string[i]
            t, sp = types[token], speakers[token]
            _exclude(excluded, 1, t, sp, token_string, types, by_type,
                type_starts, by_speaker, speaker_starts)
            removed = 0.
            n_removed = 0
            for j in range(type_starts[t], type_starts[t + 1]):
                removed += normalised[token_string[by_type[j]]]
                n_removed += 1
            for j in range(speaker_starts[sp], speaker_starts[sp + 1]):
                other = by_speaker[j]
                if types[other] == t: continue
                removed += normalised[token_string[other]]
                n_removed += 1
            if n_total > n_removed:
                baseline[token] = (total - removed) / (n_total - n_removed)
            competitor[token] = _nearest_mean(raw, order, counts, excluded,
                k)
            _exclude(excluded, -1, t, sp, token_string, types, by_type,
                type_starts, by_speaker, speaker_starts)
    return competitor, baseline


@numba.njit(cache=True)
def _exclude(excluded, sign, t, sp, token_string, types, by_type,
    type_starts, by_speaker, speaker_starts):
    '''Add (sign 1) or remove (-1) the same-type or same-speaker tokens.'''
    for j in range(type_starts[t], type_starts[t + 1]):
        excluded[token_string[by_type[j]]] += sign
    for j in range(speaker_starts[sp], speaker_starts[sp + 1]):
        other = by_speaker[j]
        if types[other] != t: excluded[token_string[other]] += sign


@numba.njit(cache=True)
def _nearest_mean(raw, order, counts, excluded, k):
    '''Mean distance of the k nearest eligible tokens; NaN if fewer.'''
    remaining, total = k, 0.
    for s in order:
        take = min(counts[s] - excluded[s], remaining)
        total += take * raw[s]
        remaining -= take
        if remaining == 0: return total / k
    return np.nan
