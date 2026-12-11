'''Paths for the lexicon-validation experiment.'''

from numbers import Integral
from pathlib import Path

import echoframe
import phraser


workspace = Path(__file__).resolve().parents[2] / 'lexicon_validation'
word_keys = workspace / 'word_keys.pkl'
cross_boundary_marker_keys = workspace / 'cross_boundary_marker_keys.pkl'
echoframe_stores = workspace / 'echoframe_stores'
svs_data = workspace / 'svs_data'
default_components = 'abefghijklno'
default_language = 'nl'
CGN_SOURCE_ID = 'cgn'


def phraser_store_path(components=default_components,
    language=default_language, workspace=workspace):
    '''Name the local material store by included CGN components and variant.'''
    components = ''.join(sorted(set(components)))
    if not components or not set(components) <= set('abcdefghijklmno'):
        raise ValueError('components must contain CGN letters a through o')
    if language not in ('nl', 'vl'):
        raise ValueError('language must be nl or vl')
    return Path(workspace) / f'cgn_{components}_{language}'


def load_phraser_store(components=default_components,
    language=default_language, workspace=workspace, read_only=False):
    '''Return the shared local Phraser material store; it must exist.
    read_only: open without locking or writes, for steps after sampling
    that may run on several hosts; ignored when this process already has
    the store open (phraser keeps one Store per path)
    '''
    path = phraser_store_path(components, language, workspace)
    if not path.is_dir():
        raise FileNotFoundError(f'build the local Phraser store first: {path}')
    return phraser.Store(path, read_only=read_only)


def load_echoframe_store(model, condition, materials_path=None,
    workspace=workspace):
    '''Open an existing embedding store with its material store registered.
    materials_path: local Phraser store; defaults to phraser_store_path()
    '''
    if materials_path is None:
        materials_path = phraser_store_path(workspace=workspace)
    store = echoframe.Store(find_store_path(model, condition, workspace))
    store.register_phraser_store(CGN_SOURCE_ID, materials_path)
    return store


def selection_path(condition, workspace=workspace):
    '''Return the saved ordered-key file for one dataset.'''
    names = {'word': word_keys.name,
        'cross_boundary': cross_boundary_marker_keys.name}
    if condition not in names:
        raise ValueError('condition must be word or cross_boundary')
    return Path(workspace) / names[condition]


def token_features_path(condition, workspace=workspace):
    '''Return the saved per-token feature table for one dataset.'''
    selection_path(condition, workspace)
    return Path(workspace) / 'token_features' / f'{condition}.npz'


def frequency_path(name, workspace=workspace):
    '''Return a saved corpus frequency file for one unit.'''
    names = ('word', 'syllable', 'phone', 'cross_boundary_sequence',
        'cross_boundary_string')
    if name not in names:
        raise ValueError(f'name must be one of {", ".join(names)}')
    return Path(workspace) / 'frequencies' / f'{name}_counts.pkl'


def pair_sample_path(condition, workspace=workspace):
    '''Return the saved pair sample for the pair similarity models.'''
    selection_path(condition, workspace)
    return Path(workspace) / 'factor_models' / f'pairs_{condition}.npz'


def pair_model_path(model, condition, layer, pooling, workspace=workspace):
    '''Return the saved pair-model summary for one retrieval condition.'''
    _index_condition(model, condition, layer, pooling)
    name = f'{condition}_{model}_layer{layer:02d}_{pooling}.json'
    return Path(workspace) / 'factor_models' / name


def word_effect_path(model, layer, pooling, workspace=workspace,
    check=None):
    '''Return the saved joint word-effect model summary or one check.'''
    _index_condition(model, 'word', layer, pooling)
    suffix = '' if check is None else f'_{check}'
    name = f'word_effect_{model}_layer{layer:02d}_{pooling}{suffix}.json'
    return Path(workspace) / 'factor_models' / name


def precision_model_path(model, layer, pooling, workspace=workspace):
    '''Return the saved per-query precision model summary.'''
    _index_condition(model, 'word', layer, pooling)
    name = f'precision_{model}_layer{layer:02d}_{pooling}.json'
    return Path(workspace) / 'factor_models' / name


def joint_neighbours_path(model, layer, pooling, workspace=workspace):
    '''Return the saved joint word and cross-boundary neighbour lists.'''
    _index_condition(model, 'word', layer, pooling)
    name = f'layer{layer:02d}_{pooling}.npz'
    return Path(workspace) / 'neighbours' / 'joint' / model / name


def joint_precision_path(model, layer, pooling, workspace=workspace):
    '''Return the saved joint-index precision model summary.'''
    _index_condition(model, 'word', layer, pooling)
    name = f'joint_precision_{model}_layer{layer:02d}_{pooling}.json'
    return Path(workspace) / 'factor_models' / name


def homophone_control_path(model, layer, pooling, workspace=workspace):
    '''Return the saved homophone control summary.'''
    _index_condition(model, 'word', layer, pooling)
    name = f'homophone_control_{model}_layer{layer:02d}_{pooling}.json'
    return Path(workspace) / 'factor_models' / name


def store_path(model, condition, n_types, workspace=workspace):
    '''Name a store using its model, dataset, and actual type count.'''
    if model not in ('w2v', 'hubert'):
        raise ValueError('model must be w2v or hubert')
    selection_path(condition, workspace)
    if (isinstance(n_types, bool) or not isinstance(n_types, Integral)
        or n_types < 1):
        raise ValueError('n_types must be a positive integer')
    name = f'{model}_{condition}_{n_types}'
    return Path(workspace) / 'echoframe_stores' / name


def find_store_path(model, condition, workspace=workspace):
    '''Find the single existing store for one model and condition.'''
    if model not in ('w2v', 'hubert'):
        raise ValueError('model must be w2v or hubert')
    selection_path(condition, workspace)
    directory = Path(workspace) / 'echoframe_stores'
    prefix = f'{model}_{condition}_'
    matches = []
    for path in directory.glob(f'{prefix}*'):
        if path.is_dir() and path.name[len(prefix):].isdigit():
            matches.append(path)
    if not matches:
        raise FileNotFoundError(f'no {model}/{condition} store in {directory}')
    if len(matches) > 1:
        raise ValueError(f'multiple {model}/{condition} stores in {directory}')
    return matches[0]


def _index_condition(model, condition, layer, pooling):
    store_path(model, condition, 1)
    if (isinstance(layer, bool) or not isinstance(layer, Integral)
        or layer not in (3, 6, 9, 12)):
        raise ValueError('layer must be 3, 6, 9, or 12')
    if pooling not in ('center', 'mean'):
        raise ValueError('pooling must be center or mean')


def parse_index_name(name):
    '''Parse a pipeline index basename into its model and dataset settings.'''
    try:
        dataset, n_types, layer, pooling = name.rsplit('_', 3)
        model, condition = dataset.split('_', 1)
        if not n_types.isdigit() or int(n_types) < 1:
            raise ValueError('n_types must be a positive integer')
        layer = int(layer)
        _index_condition(model, condition, layer, pooling)
    except ValueError as error:
        raise ValueError(f'invalid index name {name!r}: expected '
            '{model}_{condition}_{n_types}_{layer}_{pooling}; '
            f'{error}') from None
    return dict(model=model, condition=condition, n_types=int(n_types),
        layer=layer, pooling=pooling)


def find_index_path(model, condition, layer, pooling, directory=svs_data):
    '''Find the single current pipeline vector index for one condition.'''
    _index_condition(model, condition, layer, pooling)
    prefix, suffix = f'{model}_{condition}_', f'_{layer}_{pooling}'
    matches = [path for path in Path(directory).glob(f'{prefix}*{suffix}.npy')
        if path.is_file() and path.stem[len(prefix):-len(suffix)].isdigit()]
    if not matches:
        raise FileNotFoundError(f'no vector index for '
            f'{model}/{condition}/{layer}/{pooling} in {directory}')
    if len(matches) > 1:
        raise ValueError(f'multiple vector indexes for '
            f'{model}/{condition}/{layer}/{pooling} in {directory}')
    return matches[0]


def neighbour_mapping_path(condition, workspace=workspace):
    selection_path(condition, workspace)
    return Path(workspace) / 'neighbours' / condition / 'token_mapping.npz'


def neighbour_results_path(model, condition, layer, pooling,
    workspace=workspace):
    _index_condition(model, condition, layer, pooling)
    return (Path(workspace) / 'neighbours' / condition / model /
        f'layer{layer:02d}_{pooling}.h5')


def frame_offset_path(model, condition, layer, pooling, workspace=workspace):
    '''Return the frame-offset retrieval results for one condition.'''
    _index_condition(model, condition, layer, pooling)
    return (Path(workspace) / 'frame_offsets' / condition / model /
        f'layer{layer:02d}_{pooling}.h5')


def cross_frame_offset_path(model, layer, pooling, workspace=workspace):
    '''Return cross-boundary frame-offset results searched in the word index.'''
    _index_condition(model, 'word', layer, pooling)
    return (Path(workspace) / 'frame_offsets' / 'cross_boundary_vs_word' /
        model / f'layer{layer:02d}_{pooling}.h5')


def frame_offset_curves_path(model, condition, layer, pooling,
    workspace=workspace):
    '''Return the cached per-token frame-offset curves for one condition.'''
    _index_condition(model, condition, layer, pooling)
    return (Path(workspace) / 'frame_offset_curves' / condition / model /
        f'layer{layer:02d}_{pooling}.npz')


def word_competition_path(model, layer, pooling, workspace=workspace):
    '''Return cached word-competition curves for cross-boundary queries.'''
    _index_condition(model, 'word', layer, pooling)
    return (Path(workspace) / 'frame_offset_curves' / 'cross_boundary_vs_word'
        / model / f'layer{layer:02d}_{pooling}.npz')


def adjacency_path(condition, workspace=workspace):
    '''Return the cached previous/next word table for one dataset.'''
    selection_path(condition, workspace)
    return Path(workspace) / 'frame_offset_curves' / f'adjacency_{condition}.npz'


def checkpoint_root(model, workspace=workspace):
    '''Return the folder with one model's results over training.'''
    store_path(model, 'word', 1)
    return Path(workspace) / 'checkpoints' / model


def checkpoint_dir(model, step, workspace=workspace):
    '''Return one checkpoint's results folder.

    It mirrors the workspace layout for results only, so it can be passed
    as workspace to the result path functions and as results to the models.
    '''
    return checkpoint_root(model, workspace) / f'step_{step:06d}'


def resamples_path(model, workspace=workspace):
    '''Return the type resamples shared by all checkpoints.'''
    return checkpoint_root(model, workspace) / 'type_resamples.npz'


def training_curves_dir(model, workspace=workspace):
    '''Return the folder with the analyses over training.'''
    return checkpoint_root(model, workspace) / 'over_training'


def figure_path(name, workspace=workspace):
    '''Return a figure path in the validation workspace.'''
    return Path(workspace) / 'figures' / name
