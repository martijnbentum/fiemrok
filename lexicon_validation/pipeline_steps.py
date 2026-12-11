'''Steps of the lexicon validation rerun, for run_pipeline.

Each Step names the steps it needs, its resource class, a run function,
its outputs (deleted before a rerun of an incomplete step) and a check that
raises when the outputs are incomplete. Functions take the workspace and
the run configuration (run.json).
'''

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np

MODELS = ('hubert', 'w2v')
CONDITIONS = ('word', 'cross_boundary')
LAYERS = (3, 6, 9, 12)
POOLINGS = ('center', 'mean')
OFFSET_LAYERS = {'hubert': 9, 'w2v': 6}
N_TOKENS = 31
MAX_OFFSET = 100


@dataclass
class Step:
    '''One unit of work in the rerun.
    resource: one_thread, light, heavy, joint (CPU) or gpu; exclusive runs
    alone on the driver host
    keep:     paths under outputs that are never deleted (shared files)
    '''
    id: str
    needs: tuple
    resource: str
    run: object
    outputs: object
    check: object
    keep: tuple = ()

    @property
    def gpu(self):
        return self.resource == 'gpu'


def build_steps():
    '''Return all steps of the rerun keyed by id, in a valid order.'''
    steps = [samples_step(), inventory_step(), frequencies_step()]
    steps += [features_step(c) for c in CONDITIONS]
    for model in MODELS:
        steps += [embedding_step(model, c) for c in CONDITIONS]
    for model in MODELS:
        for condition in CONDITIONS:
            for layer in LAYERS:
                for pooling in POOLINGS:
                    key = (model, condition, layer, pooling)
                    steps += [index_step(*key), neighbours_step(*key)]
    for model in MODELS:
        steps += [offsets_step(model, c, p) for c in CONDITIONS
            for p in POOLINGS]
        steps += [cross_step(model, p) for p in POOLINGS]
    steps += [pairs_step(c) for c in CONDITIONS]
    steps += [word_effect_step(p) for p in POOLINGS]
    steps += [mfcc_step()]
    steps += [precision_step(p) for p in POOLINGS]
    steps += [joint_step(p) for p in POOLINGS]
    steps += [homophone_step(p) for p in POOLINGS]
    steps += [figures_step(model) for model in MODELS]
    return {step.id: step for step in steps}


# helpers

def materials(workspace):
    '''Open the workspace material store read-only.'''
    from . import lv_locations
    return lv_locations.load_phraser_store(workspace=workspace,
        read_only=True)


def selected_keys(condition, workspace):
    from . import lv_locations
    with lv_locations.selection_path(condition, workspace).open('rb') as f:
        return pickle.load(f)


def selection_fingerprint(condition, workspace):
    from .neighbour_helper import fingerprint
    return fingerprint(selected_keys(condition, workspace))


def require(condition, message):
    if not condition: raise RuntimeError(message)


def sha256_file(path, block=1 << 24):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(block), b''): digest.update(chunk)
    return digest.hexdigest()


def check_files(paths):
    for path in paths: require(Path(path).exists(), f'missing {path}')


def check_loadable(paths):
    '''Exists and loads: JSON parses, npz and pickle open.'''
    for path in map(Path, paths):
        require(path.exists(), f'missing {path}')
        if path.suffix == '.json': json.loads(path.read_text())
        elif path.suffix == '.npz': np.load(path, allow_pickle=False).close()
        elif path.suffix == '.pkl':
            with path.open('rb') as handle: pickle.load(handle)


def check_hdf5(path, n_rows, fingerprint, offsets=False):
    import h5py
    with h5py.File(path, 'r') as handle:
        attrs = handle.attrs
        require(attrs.get('selection_fingerprint') == fingerprint,
            f'{path}: selection fingerprint differs')
        if offsets:
            rows = handle['center_indices'].shape[0]
            require(rows == n_rows, f'{path}: {rows} rows, expected {n_rows}')
            n_offsets = len(handle['offsets'])
            require(n_offsets == 2 * MAX_OFFSET + 1,
                f'{path}: {n_offsets} offsets')


# steps

def samples_step():
    '''Material store and both selections; one step, because the markers
    are saved in the material store (a rerun rebuilds both).'''
    def outputs(workspace, config):
        from . import lv_locations
        return [lv_locations.phraser_store_path(workspace=workspace),
            lv_locations.selection_path('word', workspace),
            lv_locations.selection_path('cross_boundary', workspace)]

    def run(workspace, config):
        import phraser
        from . import pipeline
        store_file = Path(config['store']) / 'data.mdb'
        digest = sha256_file(store_file)
        require(digest == config['sha256'],
            f'{store_file} sha256 {digest} differs from run.json')
        source = phraser.Store(config['store'], read_only=True)
        built = pipeline.build_local_phraser_store(source_store=source,
            workspace=workspace)
        built.close()
        pipeline.prepare_samples(n_tokens=N_TOKENS, random_seed=0,
            workspace=workspace)

    def check(workspace, config):
        from collections import Counter
        from . import cross_boundary_lexicon as cbl
        from . import lv_locations
        store = materials(workspace)
        words = store.load_many(selected_keys('word', workspace))
        per_word = Counter(word.label for word in words)
        require(set(per_word.values()) == {N_TOKENS},
            'word types do not all have 31 tokens')
        path = lv_locations.selection_path('cross_boundary', workspace)
        markers = cbl.load_markers(store, keys_path=path)
        per_type = Counter(marker.label for marker in markers)
        require(set(per_type.values()) == {N_TOKENS},
            'cross-boundary types do not all have 31 markers')
        floor = (9 * len(per_word) + 9) // 10
        require(len(per_type) >= floor,
            f'{len(per_type)} cross-boundary types, floor {floor}')

    return Step('samples', (), 'heavy', run, outputs, check)


def inventory_step():
    def outputs(workspace, config):
        from . import inventory_reports
        return inventory_reports.output_paths(workspace)

    def run(workspace, config):
        from . import inventory_reports
        inventory_reports.write(workspace, store=materials(workspace),
            n_tokens=N_TOKENS)

    def check(workspace, config):
        check_files(outputs(workspace, config))

    return Step('inventory', ('samples',), 'heavy', run, outputs, check)


def frequencies_step():
    names = ('word', 'syllable', 'phone', 'cross_boundary_sequence',
        'cross_boundary_string')

    def outputs(workspace, config):
        from . import lv_locations
        return [lv_locations.frequency_path(n, workspace) for n in names]

    def run(workspace, config):
        from . import frequencies
        frequencies.build_frequencies(store=materials(workspace),
            workspace=workspace)

    def check(workspace, config):
        check_loadable(outputs(workspace, config))

    return Step('frequencies', ('samples',), 'heavy', run, outputs, check)


def features_step(condition):
    def outputs(workspace, config):
        from . import lv_locations
        return [lv_locations.token_features_path(condition, workspace),
            lv_locations.adjacency_path(condition, workspace)]

    def run(workspace, config):
        from . import frame_offset_curves, token_features
        store = materials(workspace)
        token_features.load_token_features(condition, store=store,
            workspace=workspace)
        frame_offset_curves.load_adjacency(condition, store=store,
            workspace=workspace)

    def check(workspace, config):
        from . import frame_offset_curves, token_features
        selection = selection_fingerprint(condition, workspace)
        n_rows = len(selected_keys(condition, workspace))
        table = token_features.load_token_features(condition,
            workspace=workspace, selection_fingerprint=selection)
        require(len(table['label']) == n_rows, 'feature rows differ')
        adjacency = frame_offset_curves.load_adjacency(condition,
            workspace=workspace, selection_fingerprint=selection)
        first = next(iter(adjacency.values()))
        require(len(first) == n_rows, 'adjacency rows differ')

    return Step(f'features:{condition}', ('samples',), 'heavy', run,
        outputs, check)


def embedding_step(model, condition):
    def outputs(workspace, config):
        directory = Path(workspace) / 'echoframe_stores'
        return sorted(directory.glob(f'{model}_{condition}_*'))

    def run(workspace, config):
        from . import pipeline
        pipeline.build_embeddings(model=model, condition=condition, gpu=True,
            batch_size=32, cgn=materials(workspace), workspace=workspace)

    def check(workspace, config):
        from echoframe.batch_segment_features import MissingSegments
        from . import lv_locations, pipeline, token_features
        cgn = materials(workspace)
        _, items = token_features.load_selected_items(condition, cgn,
            workspace)
        store = lv_locations.load_echoframe_store(model, condition,
            materials_path=cgn.path, workspace=workspace)
        missing = MissingSegments(items, pipeline.LAYERS, pipeline.MODELS[model],
            2000, store)
        require(not missing.missing, f'{len(missing.missing)} missing')

    return Step(f'emb:{model}:{condition}', ('samples',), 'gpu', run,
        outputs, check)


def index_step(model, condition, layer, pooling):
    stem = f'{model}_{condition}_*_{layer}_{pooling}'

    def outputs(workspace, config):
        directory = Path(workspace) / 'svs_data'
        return sorted(directory.glob(f'{stem}.npy')) + sorted(
            directory.glob(f'{stem}.json'))

    def run(workspace, config):
        from . import pipeline
        pipeline.build_indexes(model=model, condition=condition,
            layers=(layer,), pooling=pooling, collar=2000,
            cgn=materials(workspace), workspace=workspace)

    def check(workspace, config):
        from . import lv_locations
        path = lv_locations.find_index_path(model, condition, layer, pooling,
            Path(workspace) / 'svs_data')
        require(path.with_suffix('.json').exists(), f'missing {path}.json')
        rows = np.load(path, mmap_mode='r').shape[0]
        n_rows = len(selected_keys(condition, workspace))
        require(rows == n_rows, f'{path}: {rows} rows, expected {n_rows}')

    needs = (f'emb:{model}:{condition}',)
    return Step(f'index:{model}:{condition}:{layer}:{pooling}', needs,
        'one_thread', run, outputs, check)


def neighbours_step(model, condition, layer, pooling):
    def outputs(workspace, config):
        from . import lv_locations
        return [lv_locations.neighbour_results_path(model, condition, layer,
            pooling, workspace)]

    def run(workspace, config):
        from . import retrieval_evaluation
        retrieval_evaluation.export_neighbours(model_name=model, layer=layer,
            pooling=pooling, condition=condition, top_k=30, batch_size=512,
            workspace=workspace)

    def check(workspace, config):
        check_hdf5(outputs(workspace, config)[0], None,
            selection_fingerprint(condition, workspace))

    def keep(workspace):
        from . import lv_locations
        return [lv_locations.neighbour_mapping_path(condition, workspace)]

    key = f'{model}:{condition}:{layer}:{pooling}'
    return Step(f'neighbours:{key}', (f'index:{key}',), 'one_thread', run,
        outputs, check, keep=(keep,))


def offsets_step(model, condition, pooling):
    layer = OFFSET_LAYERS[model]

    def outputs(workspace, config):
        from . import lv_locations
        return [lv_locations.frame_offset_path(model, condition, layer,
            pooling, workspace)]

    def run(workspace, config):
        from . import frame_offset_evaluation as foe
        materials(workspace)
        foe.evaluate_selection(model, layer, pooling, condition,
            outputs(workspace, config)[0], workspace=workspace, gpu=True,
            max_offset=MAX_OFFSET, base_collar_ms=2000, batch_size=32)

    def check(workspace, config):
        n_rows = len(selected_keys(condition, workspace))
        check_hdf5(outputs(workspace, config)[0], n_rows,
            selection_fingerprint(condition, workspace), offsets=True)

    def keep(workspace):
        from . import lv_locations
        return [lv_locations.neighbour_mapping_path(condition, workspace)]

    needs = (f'index:{model}:{condition}:{layer}:{pooling}',
        f'features:{condition}')
    return Step(f'offsets:{model}:{condition}:{pooling}', needs, 'gpu', run,
        outputs, check, keep=(keep,))


def cross_step(model, pooling):
    layer = OFFSET_LAYERS[model]

    def outputs(workspace, config):
        from . import lv_locations
        return [lv_locations.cross_frame_offset_path(model, layer, pooling,
            workspace)]

    def run(workspace, config):
        from . import frame_offset_evaluation as foe
        materials(workspace)
        foe.evaluate_cross_selection(model, layer, pooling,
            outputs(workspace, config)[0], max_offset=MAX_OFFSET,
            base_collar_ms=2000, batch_size=32, workspace=workspace, gpu=True)

    def check(workspace, config):
        n_rows = len(selected_keys('cross_boundary', workspace))
        check_hdf5(outputs(workspace, config)[0], n_rows,
            selection_fingerprint('cross_boundary', workspace), offsets=True)

    needs = (f'index:{model}:word:{layer}:{pooling}',
        'features:cross_boundary')
    return Step(f'cross:{model}:{pooling}', needs, 'gpu', run, outputs, check)


def pairs_step(condition):
    def outputs(workspace, config):
        from . import lv_locations
        paths = [lv_locations.pair_sample_path(condition, workspace)]
        return paths + [lv_locations.pair_model_path('hubert', condition, 9,
            p, workspace) for p in ('mean', 'center')]

    def run(workspace, config):
        from . import factor_models
        for pooling in ('mean', 'center'):
            factor_models.run_pair_models(condition, 'hubert', 9, pooling,
                workspace=workspace)

    def check(workspace, config):
        check_loadable(outputs(workspace, config))

    needs = tuple(f'neighbours:hubert:{condition}:9:{p}' for p in POOLINGS)
    needs += (f'features:{condition}', 'frequencies')
    return Step(f'pairs:{condition}', needs, 'heavy', run, outputs, check)


def word_effect_step(pooling):
    def outputs(workspace, config):
        from . import lv_locations, word_effect
        checks = (None,) + tuple(word_effect.CHECKS)
        return [lv_locations.word_effect_path('hubert', 9, pooling, workspace,
            check=check) for check in checks]

    def run(workspace, config):
        from . import word_effect
        word_effect.run_word_effect_model('hubert', 9, pooling,
            checks=word_effect.CHECKS, workspace=workspace)

    def check(workspace, config):
        check_loadable(outputs(workspace, config))

    needs = tuple(f'pairs:{c}' for c in CONDITIONS)
    return Step(f'word_effect:{pooling}', needs, 'heavy', run, outputs,
        check)


def mfcc_step():
    def outputs(workspace, config):
        from . import mfcc_baseline
        return mfcc_baseline.output_paths(workspace)

    def run(workspace, config):
        from . import mfcc_baseline
        mfcc_baseline.run(workspace)

    def check(workspace, config):
        check_loadable(outputs(workspace, config))

    needs = tuple(f'pairs:{c}' for c in CONDITIONS)
    return Step('mfcc_dtw', needs, 'exclusive', run, outputs, check)


def precision_step(pooling):
    def outputs(workspace, config):
        from . import lv_locations
        return [lv_locations.precision_model_path('hubert', 9, pooling,
            workspace)]

    def run(workspace, config):
        from . import precision_model
        precision_model.run_precision_model('hubert', 9, pooling,
            workspace=workspace)

    def check(workspace, config):
        check_loadable(outputs(workspace, config))

    needs = tuple(f'neighbours:hubert:{c}:9:{pooling}' for c in CONDITIONS)
    needs += tuple(f'features:{c}' for c in CONDITIONS)
    return Step(f'precision:{pooling}', needs, 'light', run, outputs, check)


def joint_step(pooling):
    def outputs(workspace, config):
        from . import lv_locations
        return [lv_locations.joint_neighbours_path('hubert', 9, pooling,
            workspace), lv_locations.joint_precision_path('hubert', 9,
            pooling, workspace)]

    def run(workspace, config):
        from . import joint_retrieval
        joint_retrieval.run_joint_precision_model('hubert', 9, pooling,
            workspace=workspace)

    def check(workspace, config):
        paths = outputs(workspace, config)
        check_loadable(paths)
        n_rows = sum(len(selected_keys(c, workspace)) for c in CONDITIONS)
        with np.load(paths[0], allow_pickle=False) as saved:
            rows = saved[saved.files[0]].shape[0]
        require(rows == n_rows, f'{paths[0]}: {rows} rows, expected {n_rows}')

    needs = tuple(f'neighbours:hubert:{c}:9:{pooling}' for c in CONDITIONS)
    needs += tuple(f'index:hubert:{c}:9:{pooling}' for c in CONDITIONS)
    needs += tuple(f'features:{c}' for c in CONDITIONS)
    return Step(f'joint:{pooling}', needs, 'joint', run, outputs, check)


def homophone_step(pooling):
    def outputs(workspace, config):
        from . import lv_locations
        return [lv_locations.homophone_control_path('hubert', 9, pooling,
            workspace)]

    def run(workspace, config):
        from . import homophone_control
        homophone_control.run_homophone_control('hubert', 9, pooling,
            workspace=workspace)

    def check(workspace, config):
        check_loadable(outputs(workspace, config))

    needs = tuple(f'pairs:{c}' for c in CONDITIONS) + (f'joint:{pooling}',)
    return Step(f'homophones:{pooling}', needs, 'heavy', run, outputs, check)


def figures_step(model):
    layer = OFFSET_LAYERS[model]

    def figure_names():
        names = [f'frame_offsets_{model}_{c}_layer{layer:02d}'
            for c in CONDITIONS]
        return names + [f'word_competition_{model}_layer{layer:02d}']

    def outputs(workspace, config):
        from . import lv_locations
        paths = [lv_locations.figure_path(f'{name}.{suffix}', workspace)
            for name in figure_names() for suffix in ('png', 'pdf')]
        paths += [lv_locations.frame_offset_curves_path(model, c, layer, p,
            workspace) for c in CONDITIONS for p in POOLINGS]
        paths += [lv_locations.word_competition_path(model, layer, p,
            workspace) for p in POOLINGS]
        return paths

    def run(workspace, config):
        from . import frame_offset_plots as fop
        materials(workspace)
        for condition in CONDITIONS:
            fop.plot_frame_offsets(model, condition, layer,
                workspace=workspace)
        fop.plot_word_competition(model, layer, workspace=workspace)

    def check(workspace, config):
        check_files(outputs(workspace, config)[:6])

    needs = tuple(f'offsets:{model}:{c}:{p}' for c in CONDITIONS
        for p in POOLINGS)
    needs += tuple(f'cross:{model}:{p}' for p in POOLINGS)
    needs += tuple(f'features:{c}' for c in CONDITIONS)
    return Step(f'figures:{model}', needs, 'heavy', run, outputs, check)
