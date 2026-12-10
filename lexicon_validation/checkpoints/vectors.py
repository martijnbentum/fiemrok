'''Vectors and neighbours of one pretraining checkpoint.

For every step in CHECKPOINT_STEPS the tokens of the two saved selections
are embedded with that checkpoint, pooled in memory (layer 9, 2000 ms
collar) and saved as vector indexes with neighbour results. Selections,
token features and index metadata are read from the workspace and never
written; results go to checkpoints/{model}/step_{step}/. See
docs/PLAN_checkpoint_word_effect.md.
'''

from pathlib import Path
import tempfile
from time import monotonic

import numpy as np
import speech_vector_search as svs

from echoframe.utils_segment_features import (get_selected_frame_indices,
    segment_times)
import model_paths
import to_vector

from .. import lv_locations
from .. import neighbour_computation
from .. import token_features
from .. import word_effect as we
from ..pipeline_steps import require, selected_keys


CHECKPOINT_STEPS = [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200,
    300, 500, 700, 1000, 1500, 2000, 2500, 3000, 4000, 5000, 6000, 7000,
    8000, 9000, 10_000, 12_000, 14_000, 16_000, 18_000, 20_000, 25_000,
    30_000, 35_000, 40_000, 50_000, 60_000, 70_000, 80_000, 90_000]
CHECKPOINT_STEPS += list(range(100_000, 200_001, 10_000))
REFERENCE_STEP = 200_000
ARCHITECTURES = {'hubert': 'hubert'}
LAYER = 9
COLLAR = 2000
HIDDEN_SIZE = 768
POOLINGS = ('mean', 'center')


def pool_frames(output, segment, layer=LAYER, collar=COLLAR):
    '''Return the mean and the center frame of one segment.

    output:   model output of the collared segment
    Both are float32 and use the frames fully inside the segment, with the
    arithmetic of echoframe's stored frames.
    '''
    indices = get_selected_frame_indices(output, segment, collar, (layer,))
    frames = output.hidden_states[layer][0, indices, :]
    return frames.mean(axis=0), frames[len(frames) // 2]


def pool_vectors(items, model_path, layer=LAYER, collar=COLLAR,
    batch_size=32, gpu=True):
    '''Embed items with one checkpoint and return their pooled vectors.

    items:       words or markers in selection order
    model_path:  checkpoint directory
    Returns float32 arrays under mean and center, rows in item order.
    to_vector yields (index, output) in batch order.
    '''
    starts, ends = zip(*[segment_times(item, collar)[2:] for item in items])
    outputs = to_vector.iter_filename_batch_to_vector(
        [item.audio.filename for item in items], starts=list(starts),
        ends=list(ends), model=str(model_path), gpu=gpu,
        batch_size=batch_size)
    vectors = {pooling: np.empty((len(items), HIDDEN_SIZE), dtype=np.float32)
        for pooling in POOLINGS}
    done, started, reported = np.zeros(len(items), dtype=bool), monotonic(), 0
    for count, (index, output) in enumerate(outputs, start=1):
        mean, center = pool_frames(output, items[index], layer, collar)
        vectors['mean'][index], vectors['center'][index] = mean, center
        done[index] = True
        elapsed = monotonic() - started
        if elapsed - reported >= 60 or count == len(items):
            print(f'Embeddings: {count:,}/{len(items):,}; {elapsed:.0f}s '
                'elapsed', flush=True)
            reported = elapsed
    require(done.all(), f'{(~done).sum()} items without a vector')
    return vectors


def index_name(model, condition, pooling, workspace=lv_locations.workspace):
    '''Return the index name of the workspace's final checkpoint.'''
    return lv_locations.find_index_path(model, condition, LAYER, pooling,
        Path(workspace) / 'svs_data').stem


def vector_paths(model, step, condition, pooling,
    workspace=lv_locations.workspace):
    '''Return one checkpoint's vector, metadata and norm files.'''
    directory = lv_locations.checkpoint_dir(model, step, workspace)
    name = index_name(model, condition, pooling, workspace)
    return [directory / 'svs_data' / f'{name}{suffix}'
        for suffix in ('.npy', '.json', '_norms.npy')]


def save_vectors(vectors, name, svs_dir, reference_dir):
    '''Save pooled vectors as an index with the reference's metadata.

    vectors:        raw pooled vectors in selection order
    name:           index name, the same in both folders
    svs_dir:        the checkpoint's index folder
    reference_dir:  index folder of the workspace, read only
    Rows are saved L2-normalised as float32; their norms go to
    {name}_norms.npy.
    '''
    svs_dir = Path(svs_dir)
    svs_dir.mkdir(parents=True, exist_ok=True)
    vectors = np.asarray(vectors, dtype=np.float64)
    norms = np.linalg.norm(vectors, axis=1)
    _save_array(svs_dir / f'{name}.npy',
        (vectors / norms[:, None]).astype(np.float32))
    _save_array(svs_dir / f'{name}_norms.npy', norms.astype(np.float32))
    cls = svs.metadata.VectorMetadatas
    reference = cls.load_json(Path(reference_dir) / f'{name}.json')
    require(len(reference) == len(vectors), f'{name}: {len(vectors)} vectors '
        f'for {len(reference)} metadata entries')
    cls(reference.metadatas, name, str(svs_dir)).save_json(overwrite=True)


def _save_array(path, array):
    '''Write an array via a temporary file.'''
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.',
        delete=False) as handle:
        np.save(handle, array)
    Path(handle.name).replace(path)


def export_neighbours(model, condition, pooling, results,
    workspace=lv_locations.workspace, gpu=True):
    '''Write one checkpoint's neighbours and same-type ranks.

    results:    the checkpoint's results folder with its svs_data/
    workspace:  validation workspace with the selection and type mapping
    '''
    name = index_name(model, condition, pooling, workspace)
    index = svs.VectorIndex.load(str(Path(results) / 'svs_data'), name)
    return neighbour_computation.write_neighbours(index,
        lv_locations.neighbour_results_path(model, condition, LAYER, pooling,
        results), lv_locations.neighbour_mapping_path(condition, workspace),
        selected_keys(condition, workspace), top_k=30, batch_size=512,
        model=model, condition=condition, workspace=workspace, gpu=gpu)


def build_checkpoint(model, step, workspace=lv_locations.workspace):
    '''GPU job: vectors and neighbours of both datasets for one step.'''
    import torch
    path = model_paths.get_pretrained_model(ARCHITECTURES[model],
        checkpoint=step, version=1)
    print(f'checkpoint {path} on {torch.cuda.get_device_name(0)}', flush=True)
    results = lv_locations.checkpoint_dir(model, step, workspace)
    cgn = lv_locations.load_phraser_store(workspace=workspace,
        read_only=True)
    for condition in we.CONDITIONS:
        _, items = token_features.load_selected_items(condition, cgn,
            workspace)
        vectors = pool_vectors(items, path)
        for pooling in POOLINGS:
            save_vectors(vectors[pooling], index_name(model, condition,
                pooling, workspace), results / 'svs_data',
                Path(workspace) / 'svs_data')
    for condition in we.CONDITIONS:
        for pooling in POOLINGS:
            export_neighbours(model, condition, pooling, results, workspace)
