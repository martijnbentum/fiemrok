'''Read-only audit of the main word-effect models: the per-query tables
written by lexicon_validation/main_models.py and the JSON summaries of
lexicon_validation/r/fit_main_models.R. Every check prints PASS or FAIL
with its numbers; indented lines are information without a criterion.

usage: python scripts/audit_main_models.py MAIN_MODELS_DIR [CHECK ...]
checks: counts keys ranges mean_vs_center outliers floor_ceiling
    duplicate_gain r_round_trip (default all)

Expected numbers are those of docs/word_effect.md and
docs/word_effect_main_results.md (HuBERT layer 9, store release
2026-12-08).
'''
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

NAME = 'hubert_layer09'
POOLINGS = ('mean', 'center')
DATASETS = ('word', 'cross_boundary')
OUTCOMES = ('gain', 'precision', 'precision_joint')
IDENTITY = ('dataset', 'is_word', 'type', 'speaker', 'component')
COMPONENTS = set('abefghijklno')
TOP_K = 10
ROWS_PER_DATASET = 144026
TOKENS_PER_TYPE = 31
TYPES_PER_DATASET = 4646
MISSING_GAIN = 31
MISSING_PRECISION_MEAN = {'word': 42, 'cross_boundary': 20}
SPEAKERS_TOTAL = 2245
SPEAKERS_BOTH = 2118
OUTLIER_SDS = 6
FEW_SPEAKERS = 3
# raw means per pooling, outcome and dataset, word_effect_main_results.md
DOC_RAW_MEANS = {
    'mean': {'gain': (0.282, 0.262), 'precision': (0.717, 0.574),
        'precision_joint': (0.638, 0.501)},
    'center': {'gain': (0.370, 0.310), 'precision': (0.496, 0.330),
        'precision_joint': (0.446, 0.290)}}
RESULTS = []


def report(name, ok, message):
    RESULTS.append((name, ok))
    print(f"{'PASS' if ok else 'FAIL'} {name}: {message}", flush=True)


def info(message):
    print(f'   {message}', flush=True)


class Audit:
    def __init__(self, directory):
        self.d = Path(directory).resolve()
        self.tables = {p: self.load_table(p) for p in POOLINGS}
        self.summaries = {p: json.loads((self.d /
            f'main_models_{NAME}_{p}.json').read_text()) for p in POOLINGS}

    def load_table(self, pooling):
        path = self.d / f'queries_{NAME}_{pooling}.csv'
        text = {c: str for c in ('dataset', 'type', 'speaker', 'component')}
        return pd.read_csv(path, dtype=text, na_values=['NA'],
            keep_default_na=False)

    # ---- counts ----

    def counts(self):
        for pooling, t in self.tables.items():
            rows = t['dataset'].value_counts().to_dict()
            report(f'counts {pooling} rows per dataset',
                all(rows.get(d) == ROWS_PER_DATASET for d in DATASETS)
                and set(rows) == set(DATASETS), f'{rows}')
            per_type = t.groupby('type').size().value_counts().to_dict()
            report(f'counts {pooling} rows per type',
                set(per_type) == {TOKENS_PER_TYPE},
                f'rows per type: {per_type}')
            types = t.groupby('dataset')['type'].nunique().to_dict()
            report(f'counts {pooling} types per dataset',
                all(types.get(d) == TYPES_PER_DATASET for d in DATASETS),
                f'{types}')
            self.missing_gain(pooling, t)
            self.missing_precision(pooling, t)
            speakers = [set(t.loc[t['dataset'] == d, 'speaker'])
                for d in DATASETS]
            both, total = len(speakers[0] & speakers[1]), t['speaker'].nunique()
            report(f'counts {pooling} speakers', both == SPEAKERS_BOTH and
                total == SPEAKERS_TOTAL, f'{total} speakers, {both} in both '
                f'datasets (expected {SPEAKERS_TOTAL}, {SPEAKERS_BOTH})')

    def missing_gain(self, pooling, t):
        missing = t[t['gain'].isna()]
        types = missing.groupby('dataset')['type'].unique()
        n_speakers = t.groupby('type')['speaker'].nunique()
        one = set(n_speakers.index[n_speakers == 1])
        ok = len(missing) == MISSING_GAIN and set(missing['type']) == one \
            and missing['dataset'].eq('cross_boundary').all()
        report(f'counts {pooling} missing gain', ok, f'{len(missing)} rows, '
            f'types {types.map(list).to_dict()}; types with '
            f'one speaker {sorted(one)}')

    def missing_precision(self, pooling, t):
        for outcome, scored in (('precision', 'n_scored'),
            ('precision_joint', 'n_scored_joint')):
            missing = t[outcome].isna()
            zero = t[scored] == 0
            per = t[missing].groupby('dataset').size().to_dict()
            ok = (missing == zero).all()
            expected = ''
            if pooling == 'mean' and outcome == 'precision':
                want = MISSING_PRECISION_MEAN
                ok = ok and all(per.get(d, 0) == n for d, n in want.items())
                expected = f' (expected {want})'
            report(f'counts {pooling} {outcome} NA iff {scored} == 0', ok,
                f'{int(missing.sum())} NA, {int(zero.sum())} with {scored} '
                f'0; per dataset {per}{expected}')

    # ---- keys ----

    def keys(self):
        for pooling, t in self.tables.items():
            datasets = set(t['dataset'])
            is_word = t['is_word'] == (t['dataset'] == 'word').astype(int)
            report(f'keys {pooling} is_word matches dataset', datasets ==
                set(DATASETS) and is_word.all(), f'datasets {sorted(datasets)}'
                f', {int((~is_word).sum())} mismatches')
            prefix = [ty.startswith(f'{d}:') for d, ty in
                zip(t['dataset'], t['type'])]
            types = [set(t.loc[t['dataset'] == d, 'type']) for d in DATASETS]
            shared = types[0] & types[1]
            report(f'keys {pooling} type ids prefixed and disjoint',
                all(prefix) and not shared, f'{prefix.count(False)} without '
                f'prefix, {len(shared)} shared between datasets')
            components = set(t['component'])
            report(f'keys {pooling} components', components <= COMPONENTS,
                f'{sorted(components)}; outside the design '
                f'{sorted(components - COMPONENTS)}')
            self.query_order(pooling, t)
            self.speakers_per_type(pooling, t)

    def query_order(self, pooling, t):
        '''A query is a row: the token order of the neighbour results,
        words first; (dataset, type, speaker) holds all of a speaker's
        tokens of a type, so it is not unique by design.'''
        dataset = t['dataset'].to_numpy()
        n_word = int((dataset == 'word').sum())
        ok = (dataset[:n_word] == 'word').all() and \
            (dataset[n_word:] == 'cross_boundary').all()
        report(f'keys {pooling} words first, then cb', ok,
            f'{n_word} word rows followed by {len(t) - n_word} cb rows')
        cells = t.groupby(['dataset', 'type', 'speaker']).size()
        multi = cells[cells > 1]
        info(f'{pooling}: {len(cells):,} (dataset, type, speaker) cells, '
            f'{len(multi):,} with more than one query (max {cells.max()}); '
            f'{int(multi.sum()):,} queries share a cell')

    def speakers_per_type(self, pooling, t):
        n = t.groupby(['dataset', 'type'])['speaker'].nunique()
        for dataset in DATASETS:
            counts = n[dataset]
            few = counts[counts <= FEW_SPEAKERS].sort_values()
            info(f'{pooling} {dataset}: distinct speakers per type min '
                f'{counts.min()}, median {counts.median():.0f}; '
                f'{len(few)} types with <= {FEW_SPEAKERS}: '
                f'{few.to_dict()}')

    # ---- ranges ----

    def ranges(self):
        for pooling, t in self.tables.items():
            gain = t['gain'].dropna()
            negative = (t['gain'] < 0).groupby(t['dataset']).mean()
            report(f'ranges {pooling} gain in [-2, 2]', gain.between(-2,
                2).all(), f'min {gain.min():.4f}, max {gain.max():.4f}; '
                f'share < 0 {negative.round(4).to_dict()}')
            for outcome, scored in (('precision', 'n_scored'),
                ('precision_joint', 'n_scored_joint')):
                n = t[scored]
                value = t[outcome].dropna()
                hits = value * n[value.index]
                off = (hits - hits.round()).abs().max()
                ok = n.between(0, TOP_K).all() and value.between(0, 1).all() \
                    and off < 1e-9
                report(f'ranges {pooling} {outcome}', ok, f'{scored} '
                    f'{n.min()}-{n.max()}, {outcome} {value.min()}-'
                    f'{value.max()}; max |hits - integer| {off:.1e}')

    # ---- mean vs center ----

    def mean_vs_center(self):
        mean, center = self.tables['mean'], self.tables['center']
        same = len(mean) == len(center) and all(mean[c].equals(center[c])
            for c in IDENTITY)
        report('mean_vs_center identity columns', same, f'{len(mean)} vs '
            f'{len(center)} rows; columns {list(IDENTITY)}')
        if not same: return
        for column in OUTCOMES + ('n_scored', 'n_scored_joint'):
            both = mean[column].notna() & center[column].notna()
            r = np.corrcoef(mean[column][both], center[column][both])[0, 1]
            info(f'{column}: correlation mean/center {r:.3f} '
                f'({int(both.sum()):,} rows)')

    # ---- outliers ----

    def outliers(self):
        for pooling, t in self.tables.items():
            by_type = t.groupby('type')['gain']
            median = by_type.transform('median')
            deviation = (t['gain'] - median).abs()
            sd = 1.4826 * deviation.groupby(t['type']).transform('median')
            far = deviation > OUTLIER_SDS * sd
            per = far.groupby(t['dataset']).sum().to_dict()
            zero = int(t.loc[sd == 0, 'type'].nunique())
            info(f'{pooling}: queries more than {OUTLIER_SDS} robust SDs '
                f'from their type median gain {per}; types with MAD 0 '
                f'{zero}')

    # ---- floor and ceiling ----

    def floor_ceiling(self):
        for pooling, t in self.tables.items():
            for outcome in ('precision', 'precision_joint'):
                group = t[outcome].groupby(t['dataset'])
                floor = group.apply(lambda v: (v == 0).sum() / v.count())
                ceiling = group.apply(lambda v: (v == 1).sum() / v.count())
                info(f'{pooling} {outcome}: share 0 '
                    f'{floor.round(4).to_dict()}, share 1 '
                    f'{ceiling.round(4).to_dict()}')

    # ---- exact duplicates ----

    def duplicate_gain(self):
        for pooling, t in self.tables.items():
            gain = t['gain'].dropna()
            repeated = gain[gain.duplicated(keep=False)]
            rows = t.loc[repeated.index, ['type', 'speaker', 'gain']]
            examples = rows.sort_values('gain').head(6).to_dict('records')
            report(f'duplicate_gain {pooling} exact', repeated.empty,
                f'{len(repeated)} rows share a gain value with another row '
                f'({repeated.nunique()} values); e.g. {examples}')

    # ---- R round trip ----

    def r_round_trip(self):
        for pooling, t in self.tables.items():
            summary = self.summaries[pooling]
            for outcome in OUTCOMES:
                fit = summary[outcome]
                rows = t[t[outcome].notna()]
                got = (len(rows), rows['type'].nunique(),
                    rows['speaker'].nunique())
                saved = (fit['n'], fit['n_types'], fit['n_speakers'])
                report(f'r_round_trip {pooling} {outcome} rows', got == saved,
                    f'CSV n/types/speakers {got}, JSON {saved}; converged '
                    f"{fit['mixed']['converged']}")
                self.raw_means(pooling, outcome, rows, fit['raw_mean'])

    def raw_means(self, pooling, outcome, rows, saved):
        means = rows.groupby('dataset')[outcome].mean()
        doc = dict(zip(DATASETS, DOC_RAW_MEANS[pooling][outcome]))
        json_diff = max(abs(means[d] - saved[d]) for d in DATASETS)
        doc_diff = max(abs(means[d] - doc[d]) for d in DATASETS)
        report(f'r_round_trip {pooling} {outcome} raw means',
            json_diff < 1e-9 and doc_diff <= 0.0005,
            f"CSV {means.round(4).to_dict()}; max |CSV - JSON| "
            f'{json_diff:.1e}; doc {doc}')


CHECKS = ('counts', 'keys', 'ranges', 'mean_vs_center', 'outliers',
    'floor_ceiling', 'duplicate_gain', 'r_round_trip')

if __name__ == '__main__':
    checks = sys.argv[2:] or CHECKS
    unknown = [check for check in checks if check not in CHECKS]
    if unknown: sys.exit(f'unknown checks {unknown}; choose from {CHECKS}')
    audit = Audit(sys.argv[1])
    for check in checks:
        print(f'== {check}', flush=True)
        try: getattr(audit, check)()
        except Exception as error:
            import traceback
            traceback.print_exc()
            report(check, False, f'crashed: {error!r}')
    failed = [name for name, ok in RESULTS if not ok]
    print(f'\n{len(RESULTS) - len(failed)} passed, {len(failed)} failed: '
        f'{failed}', flush=True)
