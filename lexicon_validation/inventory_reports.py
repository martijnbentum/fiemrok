'''Inventory and report files written from a saved validation selection.

word_lexicon.pkl, word_lexicon_report.txt and word_lexicon_cutoffs.csv
describe the all-type word inventory; cross_boundary_lexicon_report.txt and
cross_boundary_phone_counts.csv describe the saved cross-boundary sample.
'''

from collections import Counter
import csv
import importlib.metadata as metadata
from pathlib import Path

from phraser import Lexicon

from . import cross_boundary_sampling as sampling
from . import lv_locations, word_lexicon

QUOTAS = (1, 2, 5, 10, 20, 25, 30, 31, 50, 75, 100, 125, 150, 200, 250, 300,
    500, 1000)
WORD_FILES = ('word_lexicon.pkl', 'word_lexicon_report.txt',
    'word_lexicon_cutoffs.csv')
CROSS_FILES = ('cross_boundary_lexicon_report.txt',
    'cross_boundary_phone_counts.csv')


def write(workspace=lv_locations.workspace, store=None, n_tokens=31):
    '''Write the inventory and report files into the workspace.
    workspace:  validation workspace holding the saved selection
    store:      material store; defaults to the workspace store, read-only
    n_tokens:   per-type quota of the saved selection
    Returns the written paths. Existing files raise FileExistsError.
    '''
    workspace = Path(workspace)
    if store is None:
        store = lv_locations.load_phraser_store(workspace=workspace,
            read_only=True)
    paths = cross_boundary_report(store, workspace)
    paths += word_inventory(store, workspace, n_tokens)
    return paths


def output_paths(workspace=lv_locations.workspace):
    '''Return the five files write() creates.'''
    return [Path(workspace) / name for name in WORD_FILES + CROSS_FILES]


def word_inventory(store, workspace, n_tokens=31):
    '''Save the all-type inventory, its report and the cutoff table.'''
    paths = [workspace / name for name in WORD_FILES]
    _check_absent(paths)
    lexicon = word_lexicon.select_words(store, n_tokens=None)
    lexicon.save(paths[0])
    restored = Lexicon.load(paths[0])
    if restored.counts != lexicon.counts:
        raise RuntimeError('reloaded inventory differs')
    selected = word_lexicon.load_selected_word_keys(
        lv_locations.selection_path('word', workspace))
    sample = lexicon.sample(n_tokens=n_tokens, random_seed=0)
    if sample.token_keys != selected:
        message = f'sample(n_tokens={n_tokens}, random_seed=0) does not '
        message += 'reproduce the saved word selection'
        raise RuntimeError(message)
    cutoffs = cutoff_rows(lexicon.counts)
    _write_csv(paths[2], cutoffs)
    text = _inventory_text(store, lexicon, sample, n_tokens, cutoffs)
    paths[1].write_text(text)
    print(text, flush=True)
    return paths


def cutoff_rows(counts):
    '''Types and tokens a sample would have at each token quota.'''
    rows = []
    for quota in QUOTAS:
        kept = [count for count in counts.values() if count >= quota]
        rows.append({'n_tokens': quota, 'types': len(kept),
            'eligible_tokens_in_types': sum(kept),
            'tokens_if_sampled': len(kept) * quota})
    return rows


def _inventory_text(store, lexicon, sample, n_tokens, cutoffs):
    text = 'All-type word inventory\n'
    text += f'Material store: {store.path}\n'
    text += f'Phraser version: {metadata.version("phraser")}\n'
    text += 'Rules: word_lexicon.select_words (see the report stages).\n\n'
    text += str(lexicon.report) + '\n\n'
    text += f'Inventory: {len(lexicon):,} types; {lexicon.n_tokens:,} tokens\n'
    text += f'sample(n_tokens={n_tokens}, random_seed=0) on this inventory '
    text += f'reproduces word_keys.pkl ({len(sample):,} types, '
    text += f'{sample.n_tokens:,} tokens).\n\n'
    text += 'Token cutoff comparison (hypothetical samples):\n'
    for row in cutoffs:
        text += f'{row["n_tokens"]:>4} tokens/type: {row["types"]:>7,} types; '
        text += f'{row["tokens_if_sampled"]:>9,} sampled tokens\n'
    return text


def cross_boundary_report(store, workspace):
    '''Save the cross-boundary sample report and phone-count table.'''
    paths = [workspace / name for name in CROSS_FILES]
    _check_absent(paths)
    word_keys = word_lexicon.load_selected_word_keys(
        lv_locations.selection_path('word', workspace))
    marker_keys = word_lexicon.load_selected_word_keys(
        lv_locations.selection_path('cross_boundary', workspace))
    words = store.load_many(word_keys)
    word_lengths, _ = sampling.inspect_lexicon_phonemes(words)
    frequencies, lengths = Counter(), {}
    for marker in store.load_many(marker_keys):
        frequencies[marker.label] += 1
        lengths[marker.label] = len(marker.label.split())
    cross_lengths = Counter(lengths.values())
    rows = [{'phones': n, 'word_types': word_lengths.get(n, 0),
        'cross_boundary_types': cross_lengths.get(n, 0)}
        for n in sorted(set(word_lengths) | set(cross_lengths))]
    _write_csv(paths[1], rows)
    n_word_types = len({word.label for word in words})
    report = f'Word sample: {n_word_types:,} types; {len(word_keys):,} tokens\n'
    report += f'Cross-boundary sample: {len(frequencies):,} types; '
    report += f'{len(marker_keys):,} tokens\n'
    report += 'Tokens per cross-boundary type: '
    report += f'{sorted(set(frequencies.values()))}\n'
    report += sampling.describe_distortion(word_lengths, cross_lengths) + '\n'
    paths[0].write_text(report)
    print(report, flush=True)
    return paths


def _check_absent(paths):
    for path in paths:
        if path.exists(): raise FileExistsError(path)


def _write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
