'''Phone-distance controls of the word effect: one row per query token.

Defined in docs/PLAN_word_effect_secondary_phone_distance.md:

    precision ~ is_word + component + competitor_distance + random
    gain      ~ is_word + component + baseline_distance + random

with random = (1 | type) + (1 | speaker), once per distance measure.

Python builds the per-query table (the main-model outcomes plus the
distance columns from phone_distances); r/fit_secondary_models.R fits the
main and adjusted models on a shared row mask and writes the summary as
JSON. The main models and their outputs are not changed.
'''

import csv
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from . import lv_locations, main_models, phone_distances


COLUMNS = ('dataset', 'is_word', 'type', 'speaker', 'component',
    'phraser_key', 'n_phones', 'gain', 'precision', 'n_scored',
    'competitor_phone', 'competitor_feature', 'baseline_phone',
    'baseline_feature')
FITS = (('precision', 'competitor_phone'),
    ('precision', 'competitor_feature'), ('gain', 'baseline_phone'),
    ('gain', 'baseline_feature'))
R_SCRIPT = Path(__file__).parent / 'r' / 'fit_secondary_models.R'


def run_phone_distance(model='hubert', layer=9, pooling='mean',
    workspace=lv_locations.workspace):
    '''Build the query table, fit the control models and save the summary.

    model:     hubert or w2v
    layer:     3, 6, 9 or 12
    pooling:   center or mean
    workspace: validation workspace with neighbour results and token
               features; output goes to results/controls/phone_distance/
    Returns the summary dict.
    '''
    table = query_table(model, layer, pooling, workspace)
    table_path = lv_locations.phone_distance_table_path(model, layer,
        pooling, workspace)
    save_table(table_path, table)
    path = lv_locations.phone_distance_models_path(model, layer, pooling,
        workspace)
    return fit(table_path, path)


def query_table(model, layer, pooling, workspace=lv_locations.workspace):
    '''Return the per-query columns of both datasets, words first.'''
    columns = []
    for condition in main_models.CONDITIONS:
        part = main_models.load_queries(condition, model, layer, pooling,
            workspace, vectors=True)
        columns.append(_part_columns(part))
    return {name: np.concatenate([c[name] for c in columns])
        for name in COLUMNS}


def _part_columns(part):
    '''Return one dataset's columns in result order.'''
    f, n = part['features'], len(part['types'])
    precision, n_scored = main_models.precision(f, part['neighbours'])
    columns = dict(dataset=np.full(n, part['condition']),
        is_word=np.full(n, int(part['condition'] == 'word')),
        type=np.char.add(f"{part['condition']}:", f['label'].astype(str)),
        speaker=f['speaker'].astype(str),
        component=f['component'].astype(str),
        phraser_key=np.array([key.hex() for key in f['phraser_key']]),
        n_phones=np.asarray(f['n_phones']),
        gain=main_models.gain(part['vectors'], part['types'], f['speaker']),
        precision=precision, n_scored=n_scored)
    columns.update(phone_distances.query_distances(f))
    return columns


def save_table(path, table):
    '''Write the query table as CSV; NaN is written as NA.'''
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', newline='', dir=path.parent,
        prefix=f'.{path.name}.', delete=False) as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for row in zip(*(table[name] for name in COLUMNS)):
            writer.writerow([main_models._csv_value(value) for value in row])
    Path(handle.name).replace(path)


def fit(table_path, output_path):
    '''Fit the control models in R and return the summary dict.'''
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['Rscript', str(R_SCRIPT), str(table_path),
        str(output_path)], check=True)
    return json.loads(output_path.read_text())


def format_summary(summary):
    '''Return a readable text summary of the control-model output.'''
    lines = []
    for outcome, term in FITS:
        result = summary[f'{outcome}~{term}']
        lines.append(f"{outcome} ~ {term}: n={result['n']}")
        for name in ('main', 'adjusted'):
            lines.append(f"  is_word {name:8s} "
                f"{_interval(result[name]['is_word'])}")
        lines.append(f"  change   {result['is_word_change']:+.4f}")
        lines.append(f"  slope    {_interval(result['adjusted']['term'])}")
        means = ', '.join(f'{k} {v:.3f}'
            for k, v in result['term_mean'].items())
        lines.append(f"  mean {term}: {means}; corr with n_phones "
            f"{result['term_phone_count_correlation']:+.3f}")
    return '\n'.join(lines)


def _interval(value):
    return (f"{value['estimate']:+.4f} [{value['ci_low']:+.4f}, "
        f"{value['ci_high']:+.4f}]")
