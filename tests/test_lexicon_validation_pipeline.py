from pathlib import Path
import pickle
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import echoframe
from echoframe import batch_segment_features, key_helper
import numpy as np
import phraser
import speech_vector_search as svs

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lexicon_validation import pipeline
from lexicon_validation import lv_locations
from lexicon_validation import embeddings
from lexicon_validation import neighbour_results
from lexicon_validation import retrieval_evaluation


class PipelineTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.addCleanup(phraser.close_stores)
        self.addCleanup(pipeline.token_features.clear_cache)
        self.root = Path(directory.name)
        self.workspace = self.root / 'validation'
        self.cgn = phraser.Store(path=self.root / 'cgn')
        self.addCleanup(self.cgn.close)
        filename = self.root / 'comp-b/nl/sample.wav'
        filename.parent.mkdir(parents=True)
        filename.touch()
        audio = self.cgn.create(phraser.Audio, filename=str(filename),
            duration=4000, save=True)
        speaker = self.cgn.create(phraser.Speaker, name='speaker',
            dataset='test', save=True)
        identity = dict(audio_id=audio.identifier,
            speaker_id=speaker.identifier)
        phrase = phraser.Phrase('phrase', 1000, 1400, **identity)
        for start, label, phones in ((1000, 'left', ('x', 'a')),
            (1200, 'right', ('n', 'x'))):
            word = phraser.Word(label, start, start + 200, **identity)
            word.duration_outlier = 'within_range'
            syllable = phraser.Syllable(label, start, start + 200, **identity)
            phrase.add_child(word)
            word.add_child(syllable)
            for index, phone in enumerate(phones):
                phone_start = start + index * 100
                item = phraser.Phone(phone, phone_start,
                    phone_start + 100, **identity)
                item.duration_outlier = 'within_range'
                syllable.add_child(item)
        self.cgn.save_many(phrase.items)
        self.phrase = phrase
        second = phraser.Phrase('second phrase', 2000, 2400, **identity)
        for start, label, phones in ((2000, 'left', ('x', 'b')),
            (2200, 'right', ('m', 'x'))):
            word = phraser.Word(label, start, start + 200, **identity)
            word.duration_outlier = 'within_range'
            syllable = phraser.Syllable(label, start, start + 200, **identity)
            second.add_child(word)
            word.add_child(syllable)
            for index, phone in enumerate(phones):
                phone_start = start + index * 100
                item = phraser.Phone(phone, phone_start,
                    phone_start + 100, **identity)
                item.duration_outlier = 'within_range'
                syllable.add_child(item)
        self.cgn.save_many(second.items)
        self.cgn.refresh_query_roots()
        local = pipeline.build_local_phraser_store(source_store=self.cgn,
            workspace=self.workspace)
        local.close()

    def prepare(self, min_types=None):
        return pipeline.prepare_samples(n_tokens=1, min_types=min_types,
            max_attempts=1, tolerance=0,
            workspace=self.workspace)

    def test_selection_files_are_ordered_keys_at_workspace_root(self):
        selected = self.prepare()
        self.assertEqual(len(selected['word']), 2)
        self.assertEqual(len(selected['cross_boundary']), 2)
        for condition in pipeline.CONDITIONS:
            path = lv_locations.selection_path(condition, self.workspace)
            self.assertEqual(path.parent, self.workspace)
            with path.open('rb') as handle:
                self.assertEqual(pickle.load(handle), selected[condition])
        local = lv_locations.load_phraser_store(workspace=self.workspace)
        markers = local.load_many(selected['cross_boundary'])
        self.assertEqual({marker.label for marker in markers}, {'a n', 'b m'})
        self.assertEqual(list(self.cgn.DB.audio_id_to_child_keys(
            self.phrase.audio_id, 'Marker')), [])

    def test_infeasible_floor_does_not_publish_partial_selection_files(self):
        with self.assertRaisesRegex(ValueError, 'exceeds the word-type goal'):
            self.prepare(min_types=3)
        self.assertFalse(lv_locations.selection_path('word',
            self.workspace).exists())
        self.assertFalse(lv_locations.selection_path('cross_boundary',
            self.workspace).exists())

    def test_saved_word_inventory_is_sampled_without_rebuilding(self):
        inventory = phraser.build_word_lexicon(store=self.cgn, min_phones=2)
        path = self.root / 'words.pkl'
        inventory.save(path)
        with mock.patch.object(pipeline.word_lexicon, 'select_words',
            side_effect=AssertionError('inventory rebuilt')):
            selected = pipeline.prepare_samples(n_tokens=1,
                max_attempts=1, tolerance=0, workspace=self.workspace,
                word_inventory=path)
        self.assertEqual(selected['word'], inventory.sample(1).token_keys)
        self.assertEqual(len(selected['cross_boundary']), 2)

    def test_saved_non_word_inventory_is_rejected(self):
        inventory = phraser.build_phone_lexicon(store=self.cgn)
        path = self.root / 'phones.pkl'
        inventory.save(path)
        with self.assertRaisesRegex(ValueError, 'Word Lexicon'):
            pipeline.prepare_samples(n_tokens=1, workspace=self.workspace,
                word_inventory=path)

    def test_saved_samples_build_four_stores_and_all_32_indexes(self):
        selected = self.prepare()

        def inference(filenames, **kwargs):
            base = np.arange(200 * 8, dtype=np.float32).reshape(1, 200, 8)
            return iter((i, SimpleNamespace(hidden_states=[base + layer
                + i * 10 for layer in range(13)]))
                for i, _ in enumerate(filenames))

        with (mock.patch.object(embeddings.model_paths,
            'get_pretrained_model', return_value=Path('/unused/checkpoint')),
            mock.patch.object(echoframe.Store, 'load_model',
            return_value=object()), mock.patch.object(
            batch_segment_features.to_vector, 'iter_filename_batch_to_vector',
            side_effect=inference) as extract):
            stores = pipeline.build_embeddings(workspace=self.workspace,
                verbose=False)
        self.assertEqual(extract.call_count, 4)
        self.assertEqual({p.name for p in stores.values()},
            {'w2v_word_2', 'hubert_word_2',
            'w2v_cross_boundary_2', 'hubert_cross_boundary_2'})
        with mock.patch.object(batch_segment_features.to_vector,
            'iter_filename_batch_to_vector') as extract:
            resumed = pipeline.build_embeddings(model='hubert',
                condition='word', workspace=self.workspace, verbose=False)
        extract.assert_not_called()
        self.assertEqual(resumed, {('hubert', 'word'):
            stores['hubert', 'word']})
        paths = pipeline.build_indexes(workspace=self.workspace)
        self.assertEqual(len(paths), 32)
        for (model, condition, layer, pooling), path in paths.items():
            with self.subTest(condition=(model, condition, layer, pooling)):
                index = svs.VectorIndex.load(str(path.parent), path.stem)
                keys = [key_helper.unpack_echoframe_key(
                    md.source_echoframe_keys[0])['phraser_key']
                    for md in index.metadatas]
                self.assertEqual({key_helper.unpack_echoframe_key(
                    md.source_echoframe_keys[0])['collar']
                    for md in index.metadatas}, {2000})
                self.assertEqual(keys, selected[condition])
                self.assertEqual(index.metadatas.unit_type,
                    'word' if condition == 'word' else 'marker')
                self.assertTrue(path.exists())
        self.assertEqual(len(list((self.workspace / 'svs_data').glob('*'))), 64)
        self.assertEqual({p.name for p in self.workspace.iterdir()},
            {'word_keys.pkl', 'cross_boundary_marker_keys.pkl',
            'echoframe_stores', 'svs_data', 'cgn_abefghijklno_nl'})
        for condition in pipeline.CONDITIONS:
            with self.subTest(retrieval=condition), mock.patch(
                'stores.load_phraser_cgn_store',
                side_effect=AssertionError('must use local materials')):
                outputs = retrieval_evaluation.export_neighbours('hubert', 3,
                    'mean', condition=condition, top_k=1,
                    workspace=self.workspace)
                with neighbour_results.Result(
                    outputs[condition]) as results:
                    token = results[0].token
                    self.assertEqual(token.phraser_metadata.key,
                        selected[condition][0])
                    context = results.context(0)
                    self.assertTrue(context['phone']['target'])
                    self.assertEqual(context['word']['boundary_index'],
                        1 if condition == 'cross_boundary' else None)
        lv_locations.selection_path('cross_boundary', self.workspace).unlink()
        directory = self.root / 'single-index'
        paths = pipeline.build_indexes(model='hubert', condition='word',
            layers=(6,), pooling='mean', workspace=self.workspace,
            directory=directory)
        self.assertEqual(set(paths), {('hubert', 'word', 6, 'mean')})
        self.assertEqual({p.name for p in directory.iterdir()},
            {'hubert_word_2_6_mean.npy', 'hubert_word_2_6_mean.json'})
        np.testing.assert_array_equal(
            np.load(paths['hubert', 'word', 6, 'mean']),
            np.load(self.workspace / 'svs_data/hubert_word_2_6_mean.npy'))

    def test_index_selectors_only_load_requested_datasets_and_stores(self):
        from lexicon_validation import vector_indices

        self.prepare()
        cases = [({'model': 'hubert', 'condition': 'word', 'pooling': 'mean'},
            {('hubert', 'word', 3, 'mean')}),
            ({'model': 'w2v'},
                {('w2v', condition, 3, pooling)
                    for condition in pipeline.CONDITIONS
                    for pooling in ('center', 'mean')}),
            ({'condition': 'cross_boundary', 'pooling': 'center'},
                {(model, 'cross_boundary', 3, 'center')
                    for model in pipeline.MODELS})]
        for selectors, expected in cases:
            with (self.subTest(selectors=selectors),
                mock.patch.object(pipeline.token_features, 'load_selected_items',
                    wraps=pipeline.token_features.load_selected_items) as load,
                mock.patch.object(lv_locations, 'load_echoframe_store') as store,
                mock.patch.object(vector_indices,
                    'make_vector_search_index_for_layer',
                    return_value=(object(), [])) as build):
                paths = pipeline.build_indexes(layers=(3,),
                    workspace=self.workspace, **selectors)
                self.assertEqual(set(paths), expected)
                self.assertEqual({call.args[0] for call in load.call_args_list},
                    {condition for _, condition, _, _ in expected})
                self.assertEqual({call.args for call in store.call_args_list},
                    {(model, condition) for model, condition, _, _ in expected})
                self.assertEqual(build.call_count, len(expected))
                self.assertEqual({call.kwargs['pooling']
                    for call in build.call_args_list},
                    {pooling for _, _, _, pooling in expected})

    def test_index_selectors_reject_invalid_values_before_loading(self):
        for selectors in ({'model': 'wav2vec2'}, {'condition': 'words'},
            {'pooling': 'median'}):
            with (self.subTest(selectors=selectors),
                mock.patch.object(lv_locations, 'load_phraser_store') as load):
                with self.assertRaises(ValueError):
                    pipeline.build_indexes(workspace=self.root / 'invalid',
                        **selectors)
                load.assert_not_called()
                self.assertFalse((self.root / 'invalid').exists())

    def test_embedding_selectors_only_load_requested_datasets_and_stores(self):
        self.prepare()
        cases = [({'model': 'hubert', 'condition': 'word'},
            {('hubert', 'word')}),
            ({'model': 'w2v'},
                {('w2v', condition) for condition in pipeline.CONDITIONS}),
            ({'condition': 'cross_boundary'},
                {(model, 'cross_boundary') for model in pipeline.MODELS})]
        for selectors, expected in cases:
            with (self.subTest(selectors=selectors),
                mock.patch.object(pipeline.token_features, 'load_selected_items',
                    wraps=pipeline.token_features.load_selected_items) as load,
                mock.patch.object(embeddings, 'create_store') as create,
                mock.patch.object(lv_locations, 'load_echoframe_store') as store,
                mock.patch.object(embeddings, 'compute_embeddings')
                    as compute):
                paths = pipeline.build_embeddings(workspace=self.workspace,
                    **selectors)
                self.assertEqual(set(paths), expected)
                self.assertEqual({call.args[0] for call in load.call_args_list},
                    {condition for _, condition in expected})
                self.assertEqual(create.call_count, len(expected))
                self.assertEqual(compute.call_count, len(expected))
                self.assertEqual(store.call_count, len(expected))
                store.return_value.close.assert_not_called()

    def test_word_embedding_does_not_require_cross_boundary_selection(self):
        self.prepare()
        lv_locations.selection_path('cross_boundary', self.workspace).unlink()
        with (mock.patch.object(embeddings, 'create_store'),
            mock.patch.object(lv_locations, 'load_echoframe_store'),
            mock.patch.object(embeddings, 'compute_embeddings')):
            paths = pipeline.build_embeddings(model='hubert', condition='word',
                workspace=self.workspace)
        self.assertEqual(set(paths), {('hubert', 'word')})

    def test_embedding_selectors_reject_invalid_values_before_loading(self):
        for selectors in ({'model': 'wav2vec2'}, {'condition': 'words'}):
            with (self.subTest(selectors=selectors),
                mock.patch.object(lv_locations, 'load_phraser_store') as load):
                with self.assertRaises(ValueError):
                    pipeline.build_embeddings(**selectors)
                load.assert_not_called()

    def test_embedding_store_type_count_mismatch_and_ambiguity_fail(self):
        self.prepare()
        wrong = lv_locations.store_path('hubert', 'word', 3, self.workspace)
        wrong.mkdir(parents=True)
        for ambiguous in (False, True):
            if ambiguous:
                lv_locations.store_path('hubert', 'word', 2,
                    self.workspace).mkdir()
            with (self.subTest(ambiguous=ambiguous),
                mock.patch.object(embeddings, 'create_store') as create,
                mock.patch.object(embeddings, 'compute_embeddings')
                    as compute):
                with self.assertRaises(ValueError):
                    pipeline.build_embeddings(model='hubert', condition='word',
                        workspace=self.workspace)
                create.assert_not_called()
                compute.assert_not_called()

    def test_material_stage_filters_audio_and_preserves_hierarchy(self):
        for component, language in (('a', 'nl'), ('b', 'vl'), ('o', 'nl')):
            self.cgn.create(phraser.Audio,
                filename=f'/cgn/comp-{component}/{language}/extra.wav',
                duration=1000, save=True)
        phraser.make_markers([dict(label='old marker', start=1100, end=1300,
            audio=self.phrase.audio, phrase=self.phrase)], self.cgn, save=True)
        self.cgn.refresh_query_roots()
        goal = pipeline.build_local_phraser_store(components='obbb',
            language='nl', source_store=self.cgn,
            workspace=self.root / 'filtered')
        self.addCleanup(goal.close)
        self.assertEqual(Path(goal.path).name, 'cgn_bo_nl')
        self.assertEqual(len(list(goal.audios.all())), 2)
        self.assertEqual(list(goal.markers.all()), [])
        for item in [self.phrase.audio, self.phrase.speaker,
            *self.phrase.items]:
            self.assertEqual(goal.DB.load(item.key), self.cgn.DB.load(item.key))

    def test_default_material_stage_excludes_only_cdm(self):
        for component in 'acdhm':
            self.cgn.create(phraser.Audio,
                filename=f'/cgn/comp-{component}/nl/extra.wav',
                duration=1000, save=True)
        self.cgn.refresh_query_roots()
        goal = pipeline.build_local_phraser_store(source_store=self.cgn,
            workspace=self.root / 'new_population')
        self.addCleanup(goal.close)
        components = {Path(audio.filename).parts[-3]
            for audio in goal.audios.all()}
        self.assertEqual(components, {'comp-a', 'comp-b', 'comp-h'})

    def test_material_stage_language_is_parameterized(self):
        audio = self.cgn.create(phraser.Audio,
            filename='/cgn/comp-a/vl/sample.wav', duration=1000, save=True)
        self.cgn.refresh_query_roots()
        goal = pipeline.build_local_phraser_store(components='a',
            language='vl', source_store=self.cgn, workspace=self.workspace)
        self.addCleanup(goal.close)
        self.assertEqual(Path(goal.path).name, 'cgn_a_vl')
        self.assertEqual([a.key for a in goal.audios.all()], [audio.key])

    def test_material_stage_rejects_any_existing_destination(self):
        for components in (lv_locations.default_components, 'a'):
            root = lv_locations.phraser_store_path(components,
                workspace=self.workspace)
            root.mkdir(exist_ok=True)
            with self.subTest(components=components):
                with self.assertRaises(FileExistsError):
                    pipeline.build_local_phraser_store(components=components,
                        source_store=self.cgn, workspace=self.workspace)

    def test_no_matching_audio_does_not_create_a_store(self):
        root = lv_locations.phraser_store_path('a', 'vl', self.workspace)
        with self.assertRaisesRegex(ValueError, 'no recordings match'):
            pipeline.build_local_phraser_store(components='a', language='vl',
                source_store=self.cgn, workspace=self.workspace)
        self.assertFalse(root.exists())

    def test_material_stage_rejects_malformed_cgn_paths(self):
        self.cgn.create(phraser.Audio, filename='/cgn/unknown/sample.wav',
            duration=1000, save=True)
        self.cgn.refresh_query_roots()
        workspace = self.root / 'invalid_materials'
        root = lv_locations.phraser_store_path(workspace=workspace)
        with self.assertRaisesRegex(ValueError, 'unrecognized CGN'):
            pipeline.build_local_phraser_store(source_store=self.cgn,
                workspace=workspace)
        self.assertFalse(root.exists())

    def test_default_sampling_requires_local_store_without_fallback(self):
        with mock.patch.object(pipeline.stores, 'load_phraser_cgn_store',
            side_effect=AssertionError('must not open the source CGN store')):
            with self.assertRaisesRegex(FileNotFoundError, 'local Phraser'):
                pipeline.prepare_samples(workspace=self.root / 'missing')

    def test_store_name_validation(self):
        for components, language in (('', 'nl'), ('z', 'nl'), ('b', '../nl')):
            with self.subTest(components=components, language=language):
                with self.assertRaises(ValueError):
                    lv_locations.phraser_store_path(components, language)

    def test_cross_boundary_bounds_follow_word_count(self):
        self.assertEqual(pipeline.cross_boundary_type_bounds(1655),
            (1490, 1655))
        self.assertEqual(pipeline.cross_boundary_type_bounds(10), (9, 10))
        self.assertEqual(pipeline.cross_boundary_type_bounds(1), (1, 1))
        self.assertEqual(pipeline.cross_boundary_type_bounds(1655, 1600),
            (1600, 1655))
        with self.assertRaisesRegex(ValueError, 'min_types=2000'):
            pipeline.cross_boundary_type_bounds(1655, 2000)

    def test_store_loaders_register_local_materials_without_opening_source(
        self):
        path = lv_locations.store_path('w2v', 'word', 2, self.workspace)
        echoframe.Store(path).close()
        with mock.patch.object(pipeline.stores, 'load_phraser_cgn_store',
            side_effect=AssertionError('must not open shared source')):
            materials = lv_locations.load_phraser_store(
                workspace=self.workspace)
            embeddings = lv_locations.load_echoframe_store('w2v', 'word',
                workspace=self.workspace)
            self.addCleanup(embeddings.close)
            registered = embeddings.load_phraser_store(
                lv_locations.CGN_SOURCE_ID)
            self.assertIs(registered, materials)
            key = self.phrase.words[0].key
            self.assertEqual(registered.load(key).label, 'left')

    def test_echoframe_store_rejects_other_materials(self):
        path = lv_locations.store_path('w2v', 'word', 2, self.workspace)
        echoframe.Store(path).close()
        lv_locations.load_echoframe_store('w2v', 'word',
            workspace=self.workspace).close()
        with self.assertRaisesRegex(ValueError, 'different path'):
            lv_locations.load_echoframe_store('w2v', 'word',
                materials_path=self.root / 'cgn', workspace=self.workspace)

    def test_store_loaders_do_not_create_missing_directories(self):
        workspace = self.root / 'not-built'
        with self.assertRaises(FileNotFoundError):
            lv_locations.load_phraser_store(workspace=workspace)
        with self.assertRaises(FileNotFoundError):
            lv_locations.load_echoframe_store('hubert', 'cross_boundary',
                workspace=workspace)
        self.assertFalse(workspace.exists())

    def test_store_discovery_distinguishes_conditions_and_rejects_ambiguity(self):
        directory = self.workspace / 'echoframe_stores'
        for name in ('w2v_word_2013', 'w2v_cross_boundary_2000',
            'hubert_word_2013', 'hubert_cross_boundary_2000',
            'w2v_word_2013_backup'):
            (directory / name).mkdir(parents=True)
        self.assertEqual(lv_locations.find_store_path('w2v', 'word',
            self.workspace).name, 'w2v_word_2013')
        self.assertEqual(lv_locations.find_store_path('hubert',
            'cross_boundary', self.workspace).name, 'hubert_cross_boundary_2000')
        (directory / 'w2v_word_2200').mkdir()
        with self.assertRaisesRegex(ValueError, 'multiple w2v/word'):
            lv_locations.load_echoframe_store('w2v', 'word',
                workspace=self.workspace)


if __name__ == '__main__':
    unittest.main()
