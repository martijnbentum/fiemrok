'''Curves of the word effect and precision over pretraining checkpoints.

A series is one estimate per checkpoint with its bootstrap samples, which
use the same type resamples at every checkpoint. Analysis A smooths each
series over log10 training step; analysis D fits a logistic learning curve
with a midpoint and an onset. The definitions are in
docs/PLAN_checkpoint_word_effect.md. Confidence intervals cover type
sampling only, not variation between training runs.
'''

from functools import lru_cache
import json
import warnings

import h5py
import numpy as np
from scipy.interpolate import make_smoothing_spline
from scipy.optimize import OptimizeWarning, curve_fit
from scipy.signal import find_peaks
from scipy.special import expit

from .. import factor_models as fm
from .. import lv_locations
from .. import precision_model as pm
from .. import token_features
from .. import word_effect as we
from .vectors import CHECKPOINT_STEPS, LAYER, POOLINGS


TERMS = ('same_type', 'same_type_words', 'same_type_x_is_word',
    'word_effect_same_speaker')
LENGTH_TERMS = tuple(we._grouped_name('same_type_x_is_word', group)
    for group in we.LENGTH_GROUPS)
WORD_EFFECT_FITS = (None,) + we.CHECKS
UNITS = ('sd', 'cosine')
LAMBDAS = np.logspace(-6, 2, 60)
N_GRID = 200
LOG9 = float(np.log(9))
BOUNDS = dict(m=(-1, 6.3), w=(.02, 5))
BOUND_TOLERANCE = 1e-6
MIN_SINGULAR_RATIO = 1e-8
MIN_VALID_SHARE = .9
MIN_CONTRAST_DRAWS = 150
CONTRASTS = (('same_type_x_is_word', 'same_type_words'),
    ('same_type_x_is_word', 'same_type'))
FIGURES = ('word_effect', 'precision')
COLORS = ('#257de0', '#f47230', '#00b894', '#f2a600')
LENGTH_COLORS = ('#84b9f3', '#519ced', '#2370cd', '#0f4a96')
MARKERS = ('o', 's', '^', 'D')


# collecting the estimates

def estimates_path(model, pooling, workspace=lv_locations.workspace):
    directory = lv_locations.training_curves_dir(model, workspace)
    return directory / f'estimates_{pooling}.npz'


def output_paths(model, workspace=lv_locations.workspace):
    '''Return the files run() writes.'''
    directory = lv_locations.training_curves_dir(model, workspace)
    paths = []
    for pooling in POOLINGS:
        paths += [estimates_path(model, pooling, workspace),
            directory / f'curves_a_{pooling}.json',
            directory / f'learning_curves_d_{pooling}.json']
        paths += [directory / f'{name}_{pooling}.{suffix}'
            for name in FIGURES for suffix in ('png', 'pdf')]
    return paths


def series_key(source, fit, term, unit):
    return '/'.join((source, fit or 'main', term, unit))


def collect(model, pooling, workspace=lv_locations.workspace):
    '''Stack one pooling's estimates and samples over the checkpoints.

    Saves and returns keys (one per series, see series_key), steps,
    estimates (series x steps), samples (series x steps x bootstrap),
    random_sd (steps) and n_scored_{condition} (steps x 11): the number of
    queries per count of scored cross-speaker neighbours.
    '''
    rows = [_checkpoint_series(model, step, pooling, workspace)
        for step in CHECKPOINT_STEPS]
    keys = list(rows[0][0])
    arrays = dict(keys=np.array(keys), steps=np.array(CHECKPOINT_STEPS),
        estimates=np.array([[series[key][0] for series, _ in rows]
            for key in keys]),
        samples=np.array([[series[key][1] for series, _ in rows]
            for key in keys]),
        random_sd=np.array([random_sd for _, random_sd in rows]))
    for condition in we.CONDITIONS:
        arrays[f'n_scored_{condition}'] = _count_scored(model, condition,
            pooling, workspace)
    fm._save_npz(estimates_path(model, pooling, workspace), arrays)
    return arrays


def load_estimates(model, pooling, workspace=lv_locations.workspace):
    '''Return the arrays saved by collect.'''
    with np.load(estimates_path(model, pooling, workspace)) as saved:
        return {name: saved[name] for name in saved.files}


def _checkpoint_series(model, step, pooling, workspace):
    '''Return estimate and samples per series key, and the random SD.'''
    root = lv_locations.checkpoint_dir(model, step, workspace)
    series = {}
    for check in WORD_EFFECT_FITS:
        path = lv_locations.word_effect_path(model, LAYER, pooling, root,
            check)
        summary = json.loads(path.read_text())
        scales = dict(sd=summary['random_sd'], cosine=1)
        terms = TERMS if check == 'no_length_groups' else TERMS + LENGTH_TERMS
        for term in terms:
            estimate = summary['coefficients'][term]['estimate']
            samples = np.array(summary['samples'][term], dtype=float)
            for unit in UNITS:
                series[series_key('word_effect', check, term, unit)] = (
                    estimate / scales[unit], samples / scales[unit])
    path = lv_locations.precision_model_path(model, LAYER, pooling, root)
    precision = json.loads(path.read_text())
    for outcome in pm.OUTCOMES:
        fit = precision[outcome]
        series[series_key('precision', outcome, 'is_word', 'precision')] = (
            fit['coefficients']['is_word']['estimate'],
            fit['samples']['is_word'])
    for group, fit in precision['by_length'].items():
        key = series_key('precision', 'by_length', f'is_word_{group}',
            'precision')
        series[key] = fit['is_word']['estimate'], fit['is_word_samples']
    return series, summary['random_sd']


def _count_scored(model, condition, pooling, workspace):
    '''Count queries by number of scored cross-speaker neighbours.'''
    features = token_features.load_token_features(condition,
        workspace=workspace)
    counts = []
    for step in CHECKPOINT_STEPS:
        path = lv_locations.neighbour_results_path(model, condition, LAYER,
            pooling, lv_locations.checkpoint_dir(model, step, workspace))
        with h5py.File(path, 'r') as handle:
            neighbours = handle['neighbour_indices'][:].astype(np.int64)
        n_scored = pm.precision(features, neighbours)[1]
        counts.append(np.bincount(n_scored, minlength=pm.TOP_K + 1))
    return np.array(counts)


def _interval(samples):
    '''Return the 95% percentile interval over the last axis.'''
    return np.nanpercentile(samples, [2.5, 97.5], axis=-1)


def _with_interval(estimate, samples):
    low, high = _interval(samples)
    return dict(estimate=float(estimate), ci_low=float(low),
        ci_high=float(high))


def _curve_summary(estimates, samples):
    low, high = _interval(samples)
    return dict(estimate=np.asarray(estimates).tolist(),
        ci_low=low.tolist(), ci_high=high.tolist())


# A: smooth curve over log step

def _grid(x):
    return np.linspace(x[0], x[-1], N_GRID)


@lru_cache(maxsize=None)
def _smoothers(x):
    '''Return per lambda the smoother matrix at x and at the grid.'''
    points, identity, smoothers = np.array(x), np.eye(len(x)), []
    for lam in LAMBDAS:
        spline = make_smoothing_spline(points, identity, lam=lam, axis=0)
        smoothers.append((spline(points), spline(_grid(points))))
    return smoothers


def smoothing_lambda(x, y):
    '''Return the index in LAMBDAS with the smallest GCV for y.'''
    n, scores = len(x), []
    for hat, _ in _smoothers(tuple(x)):
        rss = np.sum((y - hat @ y) ** 2)
        scores.append(n * rss / (n - np.trace(hat)) ** 2)
    return int(np.argmin(scores))


def analysis_a(x, estimates, samples):
    '''Smooth one series and compare its checkpoints.

    x:          log10 training steps
    estimates:  one per checkpoint
    samples:    checkpoints x bootstrap, paired over checkpoints
    The smoothing parameter is chosen on the estimates and kept for the
    samples. Returns a JSON-ready dict; steps are in training steps.
    '''
    chosen = smoothing_lambda(x, estimates)
    hat, to_grid = _smoothers(tuple(x))[chosen]
    grid, curve, curves = _grid(x), to_grid @ estimates, to_grid @ samples
    smooth = _curve_summary(curve, curves)
    above = np.flatnonzero(np.array(smooth['ci_low']) > 0)
    maximum = 10 ** grid[np.argmax(curve)]
    maxima = 10 ** grid[np.argmax(curves, axis=0)]
    return dict(lam=float(LAMBDAS[chosen]),
        points=_curve_summary(estimates, samples),
        grid_steps=(10 ** grid).tolist(), smooth=smooth,
        minus_last=_curve_summary(estimates - estimates[-1],
            samples - samples[-1]),
        minus_previous=_curve_summary(np.diff(estimates),
            np.diff(samples, axis=0)),
        maximum_step=dict(_with_interval(maximum, maxima),
            samples=maxima.tolist()),
        first_step_above_zero=float(10 ** grid[above[0]]) if len(above)
            else None,
        rmse=float(np.sqrt(np.mean((estimates - hat @ estimates) ** 2))))


def word_gain_ratio(effect, effect_samples, gain, gain_samples):
    '''Return word effect over word gain where the gain's CI excludes 0.'''
    low, high = _interval(gain_samples)
    known = (low > 0) | (high < 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        ratios = _curve_summary(effect / gain, effect_samples / gain_samples)
    return {name: np.where(known, values, np.nan).tolist()
        for name, values in ratios.items()}


# D: learning curve

def logistic(x, a, b, m, w):
    return a + b * expit((x - m) / w)


def _logistic_jacobian(x, a, b, m, w):
    share = expit((x - m) / w)
    slope = b * share * (1 - share) / w
    return np.column_stack([np.ones_like(x), share, -slope,
        -slope * (x - m) / w])


def fit_logistic(x, y):
    '''Fit a logistic to one series and judge whether its timing is valid.

    The series is fitted from three starts after scaling by its range; a, b
    and the RMSE are returned in the units of y. m is the midpoint, x10 and
    x90 the steps with 10% and 90% of the change b, all in log10 steps. They
    are NaN when the timing is invalid. A failed fit has b NaN; a constant
    series has b 0.
    '''
    failed = dict(a=np.nan, b=np.nan, m=np.nan, w=np.nan, x10=np.nan,
        x90=np.nan, rmse=np.nan, valid=False)
    scale = np.ptp(y)
    if scale == 0: return dict(failed, a=float(y[0]), b=0., rmse=0.)
    z = (y - y[0]) / scale
    bounds = ([-np.inf, -np.inf, BOUNDS['m'][0], BOUNDS['w'][0]],
        [np.inf, np.inf, BOUNDS['m'][1], BOUNDS['w'][1]])
    best, best_rss = None, np.inf
    for m, w in ((np.median(x), .5), (x[0] + .15, .1), (x[-1] - .15, .1)):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', OptimizeWarning)
                values = curve_fit(logistic, x, z, p0=(0, z[-1], m, w),
                    bounds=bounds, jac=_logistic_jacobian)[0]
        except RuntimeError: continue
        rss = np.sum((z - logistic(x, *values)) ** 2)
        if rss < best_rss: best, best_rss = values, rss
    if best is None: return failed
    a, b, m, w = map(float, best)
    valid = _valid_timing(x, best)
    if not valid: m, w = np.nan, np.nan
    return dict(a=float(y[0] + a * scale), b=float(b * scale), m=m, w=w,
        x10=m - w * LOG9, x90=m + w * LOG9, valid=valid,
        rmse=float(np.sqrt(best_rss / len(x)) * scale))


def _valid_timing(x, values):
    '''Check that m and w are off their bounds, identified and observed.'''
    for name, value in zip('mw', values[2:]):
        low, high = BOUNDS[name]
        margin = BOUND_TOLERANCE * (high - low)
        if not low + margin < value < high - margin: return False
    singular = np.linalg.svd(_logistic_jacobian(x, *values),
        compute_uv=False)
    return bool(singular[-1] / singular[0] > MIN_SINGULAR_RATIO
        and x[0] <= values[2] <= x[-1])


def has_reversal(curve, half_width):
    '''Return whether a smoothed curve has a clear interior turn.'''
    return any(len(find_peaks(values, prominence=half_width)[0]) > 0
        for values in (np.asarray(curve), -np.asarray(curve)))


def analysis_d(x, estimates, samples, smooth):
    '''Summarise one series as a logistic learning curve.

    smooth:  analysis_a output of the same series
    status is flat (no change, no timing), not identified or identified.
    descriptive is False when the smoothed curve has a reversal. Replicates
    are listed by bootstrap id; invalid timings are NaN.
    '''
    point = fit_logistic(x, estimates)
    fits = [fit_logistic(x, sample) for sample in samples.T]
    replicates = {name: np.array([fit[name] for fit in fits], dtype=float)
        for name in ('b', 'm', 'x10', 'x90')}
    converged = np.isfinite(replicates['b'])
    valid = np.isfinite(replicates['m'])
    result = dict(fit=point, n_failed=int((~converged).sum()),
        n_valid=int(valid.sum()), status='not identified')
    if converged.any():
        low, high = _interval(replicates['b'])
        result['b'] = dict(estimate=point['b'], ci_low=float(low),
            ci_high=float(high))
        if low <= 0 <= high: result['status'] = 'flat'
        elif point['valid'] and valid.mean() >= MIN_VALID_SHARE:
            result['status'] = 'identified'
    if result['status'] == 'identified':
        result['timing'] = {}
        for name in ('m', 'x10', 'x90'):
            outside = _outside(x, replicates[name][valid])
            result['timing'][name] = dict(
                steps=_with_interval(10 ** point[name],
                    10 ** replicates[name]),
                extrapolated=bool(_outside(x, point[name])),
                extrapolated_share=float(outside.mean()))
    last = [smooth['points'][name][-1] for name in ('ci_low', 'ci_high')]
    result['descriptive'] = not has_reversal(smooth['smooth']['estimate'],
        (last[1] - last[0]) / 2)
    result['rmse_smooth'] = smooth['rmse']
    result['replicates'] = {name: values.tolist()
        for name, values in replicates.items()}
    return result


def _outside(x, values):
    return (np.asarray(values) < x[0]) | (np.asarray(values) > x[-1])


def timing_contrast(x, first, second, name):
    '''Return first minus second of one timing, paired by bootstrap id.

    first, second:  analysis_d output of two series
    name:           m or x10; for x10 only timings inside the sampled
                    steps are compared
    The difference is in log10 steps; ratio is the same in steps. The
    interval is NaN with fewer than MIN_CONTRAST_DRAWS paired draws.
    '''
    for result in (first, second):
        if result['status'] != 'identified' or not result['descriptive']:
            return dict(status='no identified timing for both')
    points = [result['fit'][name] for result in (first, second)]
    draws = np.array([result['replicates'][name]
        for result in (first, second)])
    keep = np.isfinite(draws).all(axis=0)
    if name == 'x10':
        keep &= ~_outside(x, draws).any(axis=0)
        if _outside(x, points).any():
            return dict(status='outside the sampled steps',
                n_draws=int(keep.sum()))
    difference = np.where(keep, draws[0] - draws[1], np.nan)
    if keep.sum() < MIN_CONTRAST_DRAWS: difference[:] = np.nan
    low, high = np.nan, np.nan
    if np.isfinite(difference).any(): low, high = _interval(difference)
    values = dict(estimate=points[0] - points[1], ci_low=float(low),
        ci_high=float(high))
    return dict(status='compared', n_draws=int(keep.sum()), log10=values,
        ratio={key: float(10 ** value) for key, value in values.items()})


# running and plotting

def run(model, workspace=lv_locations.workspace):
    '''Collect the estimates, run A and D and plot, for both poolings.'''
    directory = lv_locations.training_curves_dir(model, workspace)
    x = np.log10(CHECKPOINT_STEPS)
    for pooling in POOLINGS:
        data = collect(model, pooling, workspace)
        series = {str(key): (estimates, samples) for key, estimates, samples
            in zip(data['keys'], data['estimates'], data['samples'])}
        curves = {key: analysis_a(x, *values)
            for key, values in series.items()}
        ratio = word_gain_ratio(*series[_main('same_type_x_is_word')],
            *series[_main('same_type_words')])
        fm._save_text(directory / f'curves_a_{pooling}.json', json.dumps(
            dict(steps=CHECKPOINT_STEPS, series=curves,
            word_effect_over_word_gain=ratio)))
        fits = {key: analysis_d(x, *values, curves[key])
            for key, values in series.items()}
        fm._save_text(directory / f'learning_curves_d_{pooling}.json',
            json.dumps(dict(series=fits, contrasts=_contrasts(x, fits))))
        plot_curves(model, pooling, data, curves, workspace)
        print(f'{pooling}: {len(series)} series over '
            f'{len(CHECKPOINT_STEPS)} checkpoints', flush=True)


def _main(term, unit='cosine'):
    return series_key('word_effect', None, term, unit)


def _contrasts(x, fits):
    '''Compare the timing of the word effect with the same-type gains.'''
    contrasts = {}
    for check in WORD_EFFECT_FITS:
        for unit in UNITS:
            for first, second in CONTRASTS:
                for name in ('m', 'x10'):
                    key = series_key('word_effect', check,
                        f'{first}-{second}', f'{unit}/{name}')
                    contrasts[key] = timing_contrast(x, *[fits[series_key(
                        'word_effect', check, term, unit)]
                        for term in (first, second)], name)
    return contrasts


def plot_curves(model, pooling, data, curves,
    workspace=lv_locations.workspace):
    '''Plot the similarity-model and precision curves of one pooling.

    data:    collect output
    curves:  analysis_a output per series key
    Points are checkpoint estimates with type-bootstrap intervals, lines
    the smoothed curves with their bands.
    '''
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    directory = lv_locations.training_curves_dir(model, workspace)
    key = series_key
    lengths = [f'{low}+ phones' if high == np.inf else f'{low}-{high} phones'
        for low, high in we.LENGTH_GROUPS]
    names = dict(same_type='same-type gain, cross-boundary',
        same_type_words='same-type gain, words',
        same_type_x_is_word='word effect')
    title = f'{model} layer {LAYER}, {pooling} pooling, over training'

    figure, axes = plt.subplots(1, 3, figsize=(16, 5),
        constrained_layout=True)
    _plot_panel(axes[0], curves, [(_main(term, 'sd'), label)
        for term, label in names.items()], COLORS,
        'Same-type gain and word effect')
    _plot_panel(axes[1], curves, list(zip([_main(term, 'sd')
        for term in LENGTH_TERMS], lengths)), LENGTH_COLORS,
        'Word effect by length')
    _plot_panel(axes[2], curves, [(key('word_effect', check,
        'same_type_x_is_word', 'sd'), (check or 'main').replace('_', ' '))
        for check in WORD_EFFECT_FITS], COLORS, 'Word effect by model')
    for ax in axes: ax.set_ylabel('gain (SD of random pairs)')
    _save_figure(figure, title, directory / f'word_effect_{pooling}')

    figure, axes = plt.subplots(1, 4, figsize=(20, 5),
        constrained_layout=True)
    _plot_panel(axes[0], curves, [(key('precision', outcome, 'is_word',
        'precision'), outcome.replace('_', '-') + (' speakers'
        if outcome == 'all' else '')) for outcome in pm.OUTCOMES], COLORS,
        'Word effect in precision@10')
    groups = [k for k in curves if k.startswith('precision/by_length/')]
    _plot_panel(axes[1], curves, list(zip(groups, lengths)), LENGTH_COLORS,
        'Word effect by length')
    for ax in axes[:2]: ax.set_ylabel('is_word (precision@10)')
    for ax, condition in zip(axes[2:], we.CONDITIONS):
        _plot_scored(ax, data, condition)
    _save_figure(figure, title, directory / f'precision_{pooling}')
    plt.close('all')


def _plot_panel(ax, curves, series, colors, title):
    '''Draw the points and smoothed curves of a few series.'''
    for (key, label), color, marker in zip(series, colors, MARKERS):
        points, smooth = curves[key]['points'], curves[key]['smooth']
        grid = curves[key]['grid_steps']
        estimate, low, high = [np.array(points[name])
            for name in ('estimate', 'ci_low', 'ci_high')]
        ax.vlines(CHECKPOINT_STEPS, low, high, color=color, lw=.8, alpha=.5)
        ax.plot(CHECKPOINT_STEPS, estimate, marker, color=color, ms=4)
        ax.fill_between(grid, smooth['ci_low'], smooth['ci_high'],
            color=color, alpha=.2, lw=0)
        ax.plot(grid, smooth['estimate'], color=color, lw=2, marker=marker,
            markevery=[-1], ms=5, label=label)
    ax.axhline(0, color='grey', lw=.8)
    ax.legend(frameon=False, fontsize=9, loc='upper left')
    _style_axis(ax, title)


def _plot_scored(ax, data, condition):
    '''Draw the share of queries by number of scored neighbours.'''
    counts = data[f'n_scored_{condition}']
    shares = counts / counts.sum(axis=1, keepdims=True)
    groups = [('10', shares[:, 10]), ('5-9', shares[:, 5:10].sum(axis=1)),
        ('1-4', shares[:, 1:5].sum(axis=1)), ('0', shares[:, 0])]
    for (label, values), color, marker in zip(groups, LENGTH_COLORS[::-1],
        MARKERS):
        ax.plot(CHECKPOINT_STEPS, values, color=color, lw=2, marker=marker,
            ms=4, label=label)
    ax.set_ylim(-.02, 1.02)
    ax.set_ylabel('share of queries')
    ax.legend(frameon=False, fontsize=9, title='neighbours scored')
    _style_axis(ax, f'Other-speaker neighbours, {condition.replace("_", "-")}')


def _style_axis(ax, title):
    ax.set_xscale('log')
    ax.set_xlabel('training step')
    ax.set_title(title)
    ax.grid(axis='y', color='#e5e5e5', lw=.6)
    ax.set_axisbelow(True)
    for side in ('top', 'right'): ax.spines[side].set_visible(False)


def _save_figure(figure, title, path):
    figure.suptitle(title)
    path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ('png', 'pdf'):
        figure.savefig(path.with_name(f'{path.name}.{suffix}'), dpi=150)
