'''Plot the main word-effect results.

Article figure: plot_article_similarity (recreate it with
scripts/make_article_figure.py; see docs/word_effect_main_results.md).
The other plot functions are exploratory views of the same results.
'''

import csv
import json
from pathlib import Path
import textwrap

import numpy as np

from . import lv_locations

COLORS = dict(cross_boundary='#d9622b', word='#1b6ca8')
LABELS = dict(cross_boundary='cross-boundary', word='word')
LINE_COLORS = dict(mean='#444444', center='#8a8a8a')
LINE_STYLES = dict(mean='-', center='--')
BAR_STYLES = dict(cross_boundary=dict(facecolor='white', edgecolor='black',
    hatch='///'), word=dict(facecolor='black', edgecolor='black'))
POOLINGS = ('mean', 'center')
SOURCE = 'CGN AWD store release 2026-12-08'
ARTICLE_DIR = Path(__file__).resolve().parents[1] / 'notes' / 'assets'


def plot_main_results(model='hubert', layer=9,
    workspace=lv_locations.workspace, output=None):
    '''Plot adjusted means (top row) and type-mean spread (bottom row).

    model:      hubert or w2v
    layer:      3, 6, 9 or 12
    workspace:  validation workspace with results/main/
    output:     figure path without suffix; defaults to the workspace
                figures folder. Saves .png and .pdf.
    Returns the matplotlib figure.
    '''
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    summaries = {p: load_summary(model, layer, p, workspace)
        for p in POOLINGS}
    tables = {p: load_type_means(model, layer, p, workspace)
        for p in POOLINGS}
    fig = plt.figure(figsize=(12, 8.6))
    grid = fig.add_gridspec(2, 12, height_ratios=[1, 1], hspace=.45,
        wspace=.9, top=.9, bottom=.13, left=.06, right=.98)
    _plot_slopes(fig.add_subplot(grid[0, 0:6]), summaries, 'gain')
    _plot_slopes(fig.add_subplot(grid[0, 6:12]), summaries, 'precision')
    for i, (outcome, pooling) in enumerate([('gain', 'mean'),
        ('gain', 'center'), ('precision', 'mean'), ('precision', 'center')]):
        ax = fig.add_subplot(grid[1, 3 * i:3 * i + 3])
        _plot_spread(ax, tables[pooling], outcome, pooling)
    fig.text(.01, .955, 'A  adjusted means (mixed model; word effect '
        'with 95% Wald CI)', fontsize=12, weight='bold')
    fig.text(.01, .5, 'B  spread over types (mean over the 31 tokens '
        'of a type; dashed: dataset mean)', fontsize=12, weight='bold')
    handles = [plt.Line2D([], [], color=COLORS[c], marker='o', ls='',
        label=LABELS[c]) for c in COLORS]
    fig.legend(handles=handles, loc='upper right', ncol=2, frameon=False,
        bbox_to_anchor=(.98, .985))
    fig.text(.01, .015, data_note(summaries, model, layer), fontsize=8.5,
        color='#444444', va='bottom')
    if output is None:
        output = lv_locations.figure_path(
            f'main_results_{model}_layer{layer:02d}', workspace)
    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ('.png', '.pdf'):
        fig.savefig(output.with_suffix(suffix), dpi=150)
    return fig


def plot_adjusted_means(model='hubert', layer=9,
    workspace=lv_locations.workspace, output=None):
    '''Plot panel A alone: adjusted cb and word means, gain and precision.

    model:      hubert or w2v
    layer:      3, 6, 9 or 12
    workspace:  validation workspace with results/main/
    output:     figure path without suffix; defaults to the workspace
                figures folder. Saves .png and .pdf.
    Returns the matplotlib figure.
    '''
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    summaries = {p: load_summary(model, layer, p, workspace)
        for p in POOLINGS}
    fig, axes = plt.subplots(1, 2, figsize=(9, 5.4))
    fig.subplots_adjust(top=.86, bottom=.24, left=.08, right=.98,
        wspace=.3)
    for ax, outcome in zip(axes, ('gain', 'precision')):
        _plot_slopes(ax, summaries, outcome)
    fig.text(.01, .955, 'Word vs cross-boundary: adjusted means '
        '(mixed model)', fontsize=12, weight='bold')
    fig.text(.01, .015, data_note(summaries, model, layer, width=150)
        + '\nError bars: 95% Wald CI of each mean.', fontsize=8,
        color='#444444', va='bottom')
    if output is None:
        output = lv_locations.figure_path(
            f'adjusted_means_{model}_layer{layer:02d}', workspace)
    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ('.png', '.pdf'):
        fig.savefig(output.with_suffix(suffix), dpi=150)
    return fig


def plot_word_effect(model='hubert', layer=9,
    workspace=lv_locations.workspace, output=None):
    '''Plot the word effect (is_word) with its 95% CI per outcome and pooling.

    model:      hubert or w2v
    layer:      3, 6, 9 or 12
    workspace:  validation workspace with results/main/
    output:     figure path without suffix; defaults to the workspace
                figures folder. Saves .png and .pdf.
    Returns the matplotlib figure.
    '''
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    summaries = {p: load_summary(model, layer, p, workspace)
        for p in POOLINGS}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    fig.subplots_adjust(top=.8, bottom=.38, left=.15, right=.97,
        wspace=.45)
    for ax, outcome in zip(axes, ('gain', 'precision')):
        _plot_effect(ax, summaries, outcome)
    fig.text(.01, .94, 'Word effect: word minus cross-boundary '
        '(mixed model)', fontsize=12, weight='bold')
    fig.text(.01, .02, data_note(summaries, model, layer, width=150)
        + '\nError bars: 95% Wald CI of is_word.', fontsize=8,
        color='#444444', va='bottom')
    if output is None:
        output = lv_locations.figure_path(
            f'word_effect_{model}_layer{layer:02d}', workspace)
    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ('.png', '.pdf'):
        fig.savefig(output.with_suffix(suffix), dpi=150)
    return fig


def plot_article_similarity(model='hubert', layer=9,
    workspace=lv_locations.workspace, output=None):
    '''Article figure: adjusted word and cb means of gain (A) and P@10 (B).

    Bars are the mixed-model means at the pooled component mix, grouped by
    pooling; error bars are 95% Wald CIs of each mean (word: word_mean,
    intercept + is_word with its own CI).
    model:      hubert or w2v
    layer:      3, 6, 9 or 12
    workspace:  validation workspace with results/main/
    output:     figure path without suffix; defaults to
                repo/notes/assets/. Saves .pdf and .png (300 dpi).
    Returns the matplotlib figure.
    '''
    import matplotlib
    matplotlib.use('Agg')
    matplotlib.rcParams['pdf.fonttype'] = 42
    import matplotlib.pyplot as plt

    summaries = {p: load_summary(model, layer, p, workspace)
        for p in POOLINGS}
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 4))
    fig.subplots_adjust(top=.85, bottom=.1, left=.13, right=.98, wspace=.45)
    for ax, outcome, letter in zip(axes, ('gain', 'precision'), 'AB'):
        _plot_bars(ax, summaries, outcome)
        ax.text(-.12, 1.04, letter, transform=ax.transAxes, fontsize=13,
            weight='bold')
    fig.suptitle('Word and cross-boundary similarity', fontsize=12,
        weight='bold')
    handles = [plt.Rectangle((0, 0), 1, 1, label=LABELS[c],
        **BAR_STYLES[c]) for c in ('word', 'cross_boundary')]
    axes[1].legend(handles=handles, loc='upper right', frameon=False)
    if output is None:
        name = f'article_word_cb_similarity_{model}_layer{layer:02d}'
        output = ARTICLE_DIR / name
    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ('.pdf', '.png'):
        fig.savefig(output.with_suffix(suffix), dpi=300)
    return fig


def load_summary(model, layer, pooling, workspace=lv_locations.workspace):
    '''Return the saved main-model summary of one pooling.'''
    path = lv_locations.main_models_path(model, layer, pooling, workspace)
    with open(path) as fin: return json.load(fin)


def load_type_means(model, layer, pooling, workspace=lv_locations.workspace):
    '''Return per dataset the type means of gain and precision.'''
    path = lv_locations.query_table_path(model, layer, pooling, workspace)
    sums = {}
    with open(path, newline='') as fin:
        for row in csv.DictReader(fin):
            cell = sums.setdefault((row['dataset'], row['type']), {})
            for outcome in ('gain', 'precision'):
                if row[outcome] in ('', 'nan', 'NA'): continue
                total, n = cell.get(outcome, (0., 0))
                cell[outcome] = (total + float(row[outcome]), n + 1)
    result = {c: {'gain': [], 'precision': []} for c in COLORS}
    for (dataset, _), cell in sums.items():
        for outcome, (total, n) in cell.items():
            result[dataset][outcome].append(total / n)
    return {c: {o: np.array(v) for o, v in d.items()}
        for c, d in result.items()}


def adjusted_means(summary, outcome):
    '''Return cb and word estimates with 95% CI half-widths.

    The cb mean is the intercept (pooled component mix) with its CI; the
    word mean is word_mean (intercept + is_word) with its own CI.
    '''
    mixed = summary[outcome]['mixed']
    cb, word = mixed['fixed']['(Intercept)'], mixed['word_mean']
    half = lambda f: (f['ci_high'] - f['ci_low']) / 2
    return dict(cross_boundary=(cb['estimate'], half(cb)),
        word=(word['estimate'], half(word)))


def data_note(summaries, model, layer, width=None):
    '''Return the data lines printed under the figure, wrapped at width.'''
    s = summaries['mean']
    n_types = s['precision']['n_types'] // 2
    n_speakers = s['gain']['n_speakers']
    n = {p: summaries[p]['precision']['n'] for p in POOLINGS}
    note = (f'Data: {SOURCE}; {model} layer {layer}; word and '
        f'cross-boundary datasets, {n_types:,} types each, 31 tokens per type, '
        f'{n_speakers:,} speakers.\nGain: {s["gain"]["n"]:,} queries. '
        f'Precision: {n["mean"]:,} (mean) and {n["center"]:,} (center) '
        'queries with a scored neighbour; neighbours and gain from other '
        'speakers only.\nModel: outcome ~ is_word + component + (1 | type) '
        '+ (1 | speaker); means at the pooled component mix.')
    if width is None: return note
    return '\n'.join(textwrap.fill(line, width) for line in note.split('\n'))


def _plot_slopes(ax, summaries, outcome):
    '''Plot cb -> word slopes with CI bars, one grey line per pooling.'''
    scale = 1 if outcome == 'gain' else 10
    for pooling in POOLINGS:
        means = adjusted_means(summaries[pooling], outcome)
        ys = [means[c][0] * scale for c in COLORS]
        ax.plot([0, 1], ys, color=LINE_COLORS[pooling], lw=2, zorder=1,
            ls=LINE_STYLES[pooling], label=f'{pooling} pooling')
        for x, c in enumerate(COLORS):
            ax.errorbar(x, ys[x], yerr=means[c][1] * scale, fmt='none',
                ecolor=COLORS[c], elinewidth=2.5, capsize=7,
                capthick=2.5, zorder=2)
    ax.set_xticks([0, 1], [LABELS[c] for c in COLORS])
    for tick, c in zip(ax.get_xticklabels(), COLORS):
        tick.set_color(COLORS[c])
    ax.set_xlim(-.3, 1.3)
    ax.set_ylim(0, None)
    ax.grid(axis='y', alpha=.3)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    if outcome == 'gain': ax.legend(frameon=False, loc='lower right')
    if outcome == 'gain':
        ax.set_title('gain')
        ax.set_ylabel('cosine similarity gain over other types')
    else:
        ax.set_title('precision@10')
        ax.set_ylabel('same-type neighbours in top 10')


def _plot_effect(ax, summaries, outcome):
    '''Plot the is_word estimate and CI, one row per pooling.'''
    scale = 1 if outcome == 'gain' else 10
    for y, pooling in enumerate(POOLINGS):
        f = summaries[pooling][outcome]['mixed']['fixed']['is_word']
        low, high = f['ci_low'] * scale, f['ci_high'] * scale
        x = f['estimate'] * scale
        ax.errorbar(x, y, xerr=[[x - low], [high - x]], fmt='o',
            color=LINE_COLORS[pooling], ms=6, elinewidth=2, capsize=5,
            capthick=2)
    ax.set_yticks(range(len(POOLINGS)),
        [f'{p} pooling' for p in POOLINGS])
    ax.set_ylim(len(POOLINGS) - .5, -.5)
    ax.set_xlim(0, None)
    ax.grid(axis='x', alpha=.3)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    if outcome == 'gain':
        ax.set_title('gain')
        ax.set_xlabel('word effect, cosine similarity gain')
    else:
        ax.set_title('precision@10')
        ax.set_xlabel('word effect, same-type neighbours in top 10')


def _plot_bars(ax, summaries, outcome):
    '''Plot cb and word bars side by side for each pooling.'''
    width, step = .15, .5
    for x, pooling in zip(np.arange(len(POOLINGS)) * step, POOLINGS):
        means = adjusted_means(summaries[pooling], outcome)
        for i, c in enumerate(COLORS):
            y, half = means[c]
            ax.bar(x + (i - .5) * width, y, width, yerr=half, capsize=4,
                ecolor='#808080', error_kw=dict(elinewidth=1.5),
                **BAR_STYLES[c])
    ax.set_xticks(np.arange(len(POOLINGS)) * step, POOLINGS)
    ax.set_xlim(-.3, step * (len(POOLINGS) - 1) + .3)
    ax.grid(axis='y', alpha=.3)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    if outcome == 'gain': ax.set_ylabel('cosine similarity gain')
    else:
        ax.set_ylabel('P@10')
        ax.set_ylim(0, 1)


def _plot_spread(ax, table, outcome, pooling):
    scale = 1 if outcome == 'gain' else 10
    values = [table[c][outcome] * scale for c in COLORS]
    low = min(v.min() for v in values)
    high = max(v.max() for v in values)
    bins = np.linspace(low, high, 41 if outcome == 'gain' else 32)
    for c, v in zip(COLORS, values):
        ax.hist(v, bins=bins, density=True, histtype='stepfilled',
            color=COLORS[c], alpha=.25)
        ax.hist(v, bins=bins, density=True, histtype='step',
            color=COLORS[c], lw=1.5)
        ax.axvline(v.mean(), color=COLORS[c], ls='--', lw=1.2)
    name = 'gain (cosine)' if outcome == 'gain' else 'precision@10, own'
    ax.set_title(f'{name}, {pooling} pooling', fontsize=10)
    if outcome == 'gain': ax.set_xlabel('type mean gain')
    else: ax.set_xlabel('same-type neighbours in top 10')
    ax.set_yticks([])
    ax.spines[['top', 'right', 'left']].set_visible(False)
