'''Read-only audit of a lexicon-validation workspace (checks A and B of the
word-effect audit plan). Every check prints PASS or FAIL with its numbers.

usage: python scripts/audit_word_effect.py WORKSPACE [CHECK ...]
checks: a1_words a1_cb a1_copy a2 a2_vectors a2b a4 b1 b2 b3 (default all)

Nothing is written to the workspace. Selection rules are recomputed from
the Phraser material store with code of this script, so a pipeline bug is
not simply reproduced. a2_vectors needs ECHOFRAME_COPY: a directory with
copies of the workspace's echoframe_stores (the loader opens them
writable); the material store is opened read-only first so echoframe
reuses that open instance.
'''
from collections import Counter, defaultdict
from math import ceil
import json
import os
from pathlib import Path
import pickle
import sys

import numpy as np

REPO = Path(os.environ.get('FIEMROK_REPO',
    Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO))

import phraser
from phraser.sampling import cgn

import model_paths
from lexicon_validation import factor_models as fm
from lexicon_validation import pair_features as pf
from lexicon_validation import token_features as tf
from lexicon_validation import word_effect as we
from lexicon_validation.neighbour_helper import fingerprint

N_TOKENS = 31
MIN_MS, MAX_MS = 100, 1500
SILENCE = frozenset({'', '<p:>', '(...)', '[]', '#'})
CONDITIONS = ('word', 'cross_boundary')
MODELS = {'hubert': model_paths.hubert_nl1_name,
    'w2v': model_paths.wav2vec2_nl1_name}
LAYERS = (3, 6, 9, 12)
POOLINGS = ('center', 'mean')
COLLAR = 2000
KEY_FILES = {'word': 'word_keys.pkl',
    'cross_boundary': 'cross_boundary_marker_keys.pkl'}
STORE_NAME = 'cgn_abefghijklno_nl'
COMPONENTS, VARIANT = set('abefghijklno'), 'nl'
RESULTS = []


def report(name, ok, message):
    RESULTS.append((name, ok))
    print(f"{'PASS' if ok else 'FAIL'} {name}: {message}", flush=True)


class Audit:
    def __init__(self, workspace):
        self.w = Path(workspace).resolve()
        self.store = phraser.Store(self.w / STORE_NAME, read_only=True)
        self.keys = {c: pickle.load(open(self.w / KEY_FILES[c], 'rb'))
            for c in CONDITIONS}
        self._features = {}
        self._audio_cache = {}

    def features(self, condition):
        if condition not in self._features:
            self._features[condition] = tf._load_npz(
                self.w / 'token_features' / f'{condition}.npz')
        return self._features[condition]

    # ---- shared annotation helpers ----

    def audio_info(self, audio):
        '''Per audio: other-speaker speech intervals and speaker streams.'''
        key = audio.key
        if key in self._audio_cache: return self._audio_cache[key]
        if len(self._audio_cache) > 50: self._audio_cache.clear()
        words = list({w.key: w for w in audio.words}.values())
        speech = [w for w in words
            if w.start < w.end and w.label.strip() not in SILENCE]
        # speaker ids as ints: numpy turns bytes into np.bytes_, which
        # strips trailing NUL bytes and breaks equality
        ids = {s: i for i, s in enumerate({w.speaker_id for w in words})}
        intervals = (np.array([w.start for w in speech]),
            np.array([w.end for w in speech]),
            np.array([ids[w.speaker_id] for w in speech], dtype=int), ids)
        streams = defaultdict(list)
        for w in words: streams[w.speaker_id].append(w)
        neighbours = {}
        for stream in streams.values():
            stream.sort(key=lambda w: (w.start, w.end))
            for i, w in enumerate(stream):
                neighbours[w.key] = (stream[i - 1] if i else None,
                    stream[i + 1] if i + 1 < len(stream) else None)
        info = dict(intervals=intervals, neighbours=neighbours)
        self._audio_cache[key] = info
        return info

    def overlaps(self, audio, speaker_id, start, end):
        starts, ends, speakers, ids = self.audio_info(audio)['intervals']
        own = ids.get(speaker_id, -1)
        hit = (starts < end) & (ends > start) & (speakers != own)
        return bool(hit.any())

    # ---- A1 words ----

    def word_reasons(self, word, audio):
        '''Return the rules a word breaks (empty when eligible).'''
        reasons = []
        phones = sorted(word.phones, key=lambda p: p.start)
        if len(phones) < 2: reasons.append('phones<2')
        if not phones or phones[0].start != word.start or \
            phones[-1].end != word.end or any(a.end != b.start
            for a, b in zip(phones, phones[1:])):
            reasons.append('phones do not tile')
        duration = word.end - word.start
        if not MIN_MS <= duration <= MAX_MS: reasons.append('duration')
        if word.duration_outlier != 'within_range':
            reasons.append('duration flag')
        if word.timing_uncertain: reasons.append('timing uncertain')
        if self.overlaps(audio, word.speaker_id, word.start, word.end):
            reasons.append('overlap')
        label = word.label
        if cgn.is_unusable_label(label): reasons.append('unusable')
        elif cgn.is_non_lexical_label(label): reasons.append('non-lexical')
        elif label != label.lower(): reasons.append('capitals')
        if word.missing_shared_phone: reasons.append('missing shared phone')
        previous, following = self.audio_info(audio)['neighbours'][word.key]
        if previous is not None and previous.end == word.start and \
            cgn.is_unreliable_label(previous.label):
            reasons.append('touches unreliable')
        if following is not None and following.start == word.end and \
            cgn.is_unreliable_label(following.label):
            reasons.append('touches unreliable')
        return reasons

    def a1_words(self):
        selected = self.keys['word']
        report('a1 word keys unique', len(set(selected)) == len(selected),
            f'{len(selected):,} keys')
        eligible, losses = defaultdict(list), Counter()
        selected_set = set(selected)
        broken = []
        audios = sorted(self.store.audios.all(), key=lambda a: a.key)
        print(f'scanning {len(audios)} recordings', flush=True)
        for audio in audios:
            component, variant = cgn._recording_metadata(audio.filename)
            for word in {w.key: w for w in audio.words}.values():
                reasons = self.word_reasons(word, audio)
                if component not in COMPONENTS or variant != VARIANT:
                    reasons.append('component/variant')
                for reason in reasons[:1]: losses[reason] += 1
                if not reasons: eligible[word.label].append(word.key)
                elif word.key in selected_set:
                    broken.append((word.label, reasons))
        report('a1 selected words eligible', not broken,
            f'{len(broken)} selected tokens break a rule {broken[:5]}')
        labels = defaultdict(list)
        key_label = {k: l for l, ks in eligible.items() for k in ks}
        for key in selected: labels[key_label.get(key)].append(key)
        counts = Counter(len(v) for v in labels.values())
        report('a1 31 tokens per word type', set(counts) == {N_TOKENS},
            f'tokens per type: {dict(counts)}')
        expected = {l for l, ks in eligible.items() if len(ks) >= N_TOKENS}
        got = set(labels) - {None}
        report('a1 word types complete', expected == got,
            f'{len(got)} selected, {len(expected)} with >= {N_TOKENS} '
            f'eligible; missing {sorted(expected - got)[:5]}, extra '
            f'{sorted(got - expected)[:5]}')
        n_eligible = sum(map(len, eligible.values()))
        print(f'   eligible tokens {n_eligible:,}; first-rule losses '
            f'{dict(losses.most_common())}', flush=True)

    # ---- A1 cross-boundary ----

    def marker_phones(self, marker):
        '''Rebuild a marker's source phones and words from its phrase.'''
        phrase = marker.phrase
        phones = sorted(phrase.phones, key=lambda p: (p.start, p.end))
        inside = [i for i, p in enumerate(phones)
            if p.start >= marker.start and p.end <= marker.end]
        cut = [p for p in phones if p.start < marker.end and
            p.end > marker.start and not (p.start >= marker.start and
            p.end <= marker.end)]
        return phones, inside, cut

    def marker_reasons(self, marker, words_of_phrase):
        reasons = []
        phones, inside, cut = self.marker_phones(marker)
        if cut: reasons.append('cuts a phone')
        if not inside: return reasons + ['no phones'], []
        if inside != list(range(inside[0], inside[-1] + 1)):
            reasons.append('phones not contiguous')
        own = [phones[i] for i in inside]
        if own[0].start != marker.start or own[-1].end != marker.end:
            reasons.append('span differs from phones')
        if ' '.join(p.label for p in own) != marker.label:
            reasons.append('label differs from phones')
        if len(own) < 2: reasons.append('phones<2')
        words = list({p.word.key: p.word for p in own}.values())
        if len(words) != 2: return reasons + [f'{len(words)} words'], own
        first, second = sorted(words, key=lambda w: (w.start, w.end))
        order = [w.key for w in words_of_phrase]
        if order.index(second.key) != order.index(first.key) + 1:
            reasons.append('words not adjacent')
        by_word = defaultdict(list)
        for p in phones: by_word[p.word.key].append(p)
        first_phones, second_phones = by_word[first.key], by_word[second.key]
        left = [p for p in own if p.word.key == first.key]
        right = [p for p in own if p.word.key == second.key]
        if not (0 < len(left) < len(first_phones)) or \
            left != first_phones[len(first_phones) - len(left):]:
            reasons.append('left part not a proper suffix')
        if not (0 < len(right) < len(second_phones)) or \
            right != second_phones[:len(right)]:
            reasons.append('right part not a proper prefix')
        if own != left + right: reasons.append('word order')
        for w in (first, second):
            if cgn.is_unusable_label(w.label) or \
                cgn.is_non_lexical_label(w.label):
                reasons.append('unusable constituent')
        duration = marker.end - marker.start
        if not MIN_MS <= duration <= MAX_MS: reasons.append('duration')
        if any(p.duration_outlier != 'within_range' or p.timing_uncertain
            for p in own):
            reasons.append('phone flags')
        if self.overlaps(marker.audio, marker.phrase.speaker_id,
            marker.start, marker.end):
            reasons.append('overlap')
        component, variant = cgn._recording_metadata(marker.audio.filename)
        if component not in COMPONENTS or variant != VARIANT:
            reasons.append('component/variant')
        return reasons, own

    def a1_cb(self):
        keys = self.keys['cross_boundary']
        report('a1 cb keys unique', len(set(keys)) == len(keys),
            f'{len(keys):,} keys')
        markers = self.store.load_many(keys)
        broken, used, shared = [], Counter(), 0
        phrase_words = {}
        for marker in markers:
            phrase = marker.phrase
            if phrase.key not in phrase_words:
                if len(phrase_words) > 5000: phrase_words.clear()
                phrase_words[phrase.key] = sorted(phrase.words,
                    key=lambda w: (w.start, w.end))
            reasons, own = self.marker_reasons(marker,
                phrase_words[phrase.key])
            if reasons: broken.append((marker.label, reasons))
            for p in own: used[p.key] += 1
        shared = sum(1 for c in used.values() if c > 1)
        report('a1 cb markers valid', not broken,
            f'{len(broken)} broken {Counter(r for _, rs in broken for r in rs)}'
            f' e.g. {broken[:3]}')
        report('a1 cb no shared source phone', shared == 0,
            f'{shared} phones used by more than one marker')
        counts = Counter(Counter(m.label for m in markers).values())
        report('a1 31 tokens per cb type', set(counts) == {N_TOKENS},
            f'tokens per type: {dict(counts)}')
        n_word = len(set(self.features('word')['label']))
        n_cb = len({m.label for m in markers})
        lower = ceil(0.9 * n_word)
        report('a1 cb type count in range', lower <= n_cb <= n_word,
            f'{n_cb} cb types, allowed [{lower}, {n_word}]')
        word = self.features('word')
        forms = pf.modal_forms(word)
        modal = Counter(len(f.split()) for f in
            dict(zip(word['label'], forms)).values())
        cb = Counter(len(l.split()) for l in {m.label for m in markers})
        lengths = sorted(set(modal) | set(cb))
        print('   phone count: word modal types / cb types: ' + ', '.join(
            f'{n}: {modal[n]}/{cb[n]}' for n in lengths), flush=True)

    def a1_copy(self):
        run = Path(os.environ.get('SOURCE_STORE',
            self.w.parent / 'cgn_awd_subset400'))
        if not run.exists():
            report('a1 material copy', False, f'source store {run} not found;'
                ' pass the run.json store for other workspaces')
            return
        source = phraser.Store(run, read_only=True)
        expected = {a.key for a in cgn.select_audios(store=source,
            components=''.join(sorted(COMPONENTS)), variant=VARIANT)}
        got = {a.key for a in self.store.audios.all()}
        report('a1 material copy = eligible source recordings',
            expected == got, f'{len(got)} local, {len(expected)} eligible')
        source.close()

    # ---- A2 alignment ----

    def h5_path(self, condition, model, layer, pooling):
        return (self.w / 'neighbours' / condition / model /
            f'layer{layer:02d}_{pooling}.h5')

    def a2(self):
        import h5py
        from echoframe import key_helper
        n_types = len(set(self.features('word')['label']))
        for condition in CONDITIONS:
            keys = self.keys[condition]
            features = self.features(condition)
            raw = np.ascontiguousarray(features['phraser_key'])
            width = raw.dtype.itemsize
            raw_keys = [raw[i].tobytes().ljust(width, b'\0')
                for i in range(len(raw))]
            padded = [k.ljust(width, b'\0') for k in keys]
            report(f'a2 {condition} token_features keys',
                raw_keys == padded and features['selection_fingerprint'] ==
                fingerprint(keys), f'{len(keys)} rows, width {width}, '
                f'key lengths {Counter(map(len, keys))}')
            for model, layer, pooling in ((m, l, p) for m in MODELS
                for l in LAYERS for p in POOLINGS):
                name = f'{condition} {model} L{layer} {pooling}'
                problems = []
                with h5py.File(self.h5_path(condition, model, layer,
                    pooling), 'r') as f:
                    attrs = dict(f.attrs)
                    base = self.h5_path(condition, model, layer,
                        pooling).parent
                    if (base / attrs['workspace']).resolve() != self.w:
                        problems.append('workspace attr')
                    if attrs['condition'] != condition or \
                        attrs['model'] != model:
                        problems.append('condition/model attr')
                    if attrs['selection_fingerprint'] != fingerprint(keys):
                        problems.append('fingerprint')
                    index_dir = (base / attrs['index_directory']).resolve()
                    rows = f['neighbour_indices'].shape[0]
                expected = f'{model}_{condition}_{n_types if condition == "word" else self.n_cb()}_{layer}_{pooling}'
                if attrs['index_name'] != expected:
                    problems.append(f"index {attrs['index_name']}")
                if index_dir != self.w / 'svs_data':
                    problems.append('index directory')
                meta = json.load(open(index_dir /
                    f"{attrs['index_name']}.json"))['metadatas']
                vectors = np.load(index_dir / f"{attrs['index_name']}.npy",
                    mmap_mode='r')
                if not (len(meta) == len(vectors) == rows == len(keys)):
                    problems.append('row counts')
                bad, model_ids = 0, set()
                for md, key, label in zip(meta, keys, features['label']):
                    hexes = md['source_echoframe_keys_hex']
                    u = key_helper.unpack_hidden_state_key(
                        bytes.fromhex(hexes[0]))
                    if len(hexes) != 1 or u['phraser_key'] != key or \
                        u['layer'] != layer or u['collar'] != COLLAR or \
                        u['output_type'] != 'hidden_state' or \
                        md['label'] != label:
                        bad += 1
                    model_ids.add(u['model_id'])
                if len(model_ids) != 1:
                    problems.append(f'model ids {model_ids}')
                if bad: problems.append(f'{bad} key/label mismatches')
                norms = np.linalg.norm(np.asarray(vectors), axis=1)
                if np.abs(norms - 1).max() > 1e-5:
                    problems.append(f'norms {norms.min():.4f}-{norms.max():.4f}')
                report(f'a2 {name}', not problems, ', '.join(problems)
                    or f'{rows} rows aligned')

    def n_cb(self):
        return len(set(self.features('cross_boundary')['label']))

    def a2_vectors(self, n_rows=50, seed=0):
        copy = os.environ.get('ECHOFRAME_COPY')
        if not copy:
            report('a2 vectors vs payload', False, 'ECHOFRAME_COPY not set')
            return
        import echoframe
        generator = np.random.default_rng(seed)
        for condition in CONDITIONS:
            n = len(self.keys[condition])
            count = len(set(self.features(condition)['label']))
            for model in MODELS:
                path = Path(copy) / f'{model}_{condition}_{count}'
                store = echoframe.Store(path)
                for layer in LAYERS:
                    rows = np.sort(generator.choice(n, n_rows, replace=False))
                    for pooling in POOLINGS:
                        name = f'{model}_{condition}_{count}_{layer}_{pooling}'
                        meta = json.load(open(self.w / 'svs_data' /
                            f'{name}.json'))['metadatas']
                        keys = [bytes.fromhex(meta[i]
                            ['source_echoframe_keys_hex'][0]) for i in rows]
                        loaded = np.asarray(store.load_many_frames(keys,
                            frame=pooling), dtype=float)
                        loaded /= np.linalg.norm(loaded, axis=1,
                            keepdims=True)
                        saved = np.load(self.w / 'svs_data' / f'{name}.npy',
                            mmap_mode='r')[rows]
                        other = 'mean' if pooling == 'center' else 'center'
                        swapped = np.asarray(store.load_many_frames(keys,
                            frame=other), dtype=float)
                        swapped /= np.linalg.norm(swapped, axis=1,
                            keepdims=True)
                        cos = (loaded * saved).sum(1)
                        cos_other = (swapped * saved).sum(1)
                        report(f'a2 vectors {condition} {model} L{layer} '
                            f'{pooling}', cos.min() > 0.9999,
                            f'min cos {cos.min():.6f}; other pooling '
                            f'{cos_other.mean():.3f}')
                store.close()

    # ---- A2b features ----

    def a2b(self, n_rows=200, seed=0):
        generator = np.random.default_rng(seed)
        for condition in CONDITIONS:
            features = self.features(condition)
            keys = self.keys[condition]
            rows = np.sort(generator.choice(len(keys), n_rows, replace=False))
            items = self.store.load_many([keys[i] for i in rows])
            mismatches = Counter()
            examples = []
            for row, item in zip(rows, items):
                expected = self.item_features(item, condition)
                for name, value in expected.items():
                    if features[name][row] != value:
                        mismatches[name] += 1
                        if len(examples) < 5: examples.append(
                            (name, features[name][row], value))
            report(f'a2b {condition} features', not mismatches,
                f'{n_rows} tokens; mismatches {dict(mismatches)} {examples}')

    def item_features(self, item, condition):
        audio = item.audio
        speaker = item.speaker
        gender = speaker.gender() if callable(speaker.gender) else \
            speaker.gender
        if condition == 'word':
            phones = sorted(item.phones, key=lambda p: p.start)
            words = [item]
        else:
            _, own = self.marker_reasons(item, sorted(item.phrase.words,
                key=lambda w: (w.start, w.end)))
            phones = own
            words = sorted({p.word.key: p.word for p in own}.values(),
                key=lambda w: (w.start, w.end))
        result = dict(label=item.label, speaker=speaker.name, gender=gender,
            recording=Path(audio.filename).stem,
            component=cgn._recording_metadata(audio.filename)[0],
            start_ms=item.start, end_ms=item.end,
            duration_ms=item.end - item.start,
            phones=' '.join(p.label for p in phones), n_phones=len(phones))
        stream = sorted((w for p in audio.phrases
            if p.speaker_id == item.phrase.speaker_id for w in p.words),
            key=lambda w: (w.start, w.end, w.key))
        order = [w.key for w in stream]
        first, last = order.index(words[0].key), order.index(words[-1].key)
        left = [w.label for w in stream[max(0, first - 3):first]]
        right = [w.label for w in stream[last + 1:last + 4]]
        left = ['*'] * (3 - len(left)) + left
        right = right + ['*'] * (3 - len(right))
        mark = lambda l: l if l == '*' else ('?' if cgn.is_unusable_label(l)
            or cgn.is_non_lexical_label(l) else l)
        result.update(left_words=' '.join(map(mark, left)),
            right_words=' '.join(map(mark, right)))
        if condition == 'cross_boundary':
            result.update(left_word=words[0].label,
                right_word=words[1].label)
        return result

    # ---- A4 pairs ----

    def a4(self):
        for condition in CONDITIONS:
            features = self.features(condition)
            with np.load(self.w / 'factor_models' /
                f'pairs_{condition}.npz') as saved:
                saved = {k: saved[k] for k in saved.files}
            again = fm.sample_pairs(features, int(saved['n_pairs']),
                int(saved['seed']))
            same = all(np.array_equal(again[k], saved[k])
                for k in ('queries', 'others', 'stratum'))
            report(f'a4 {condition} pairs regenerate', same,
                f"n_pairs {int(saved['n_pairs'])}, seed {int(saved['seed'])}")
            q, o, s = saved['queries'], saved['others'], saved['stratum']
            n = len(features['label'])
            label, speaker = features['label'], features['speaker']
            same_label = label[q] == label[o]
            same_speaker = speaker[q] == speaker[o]
            forms = pf.modal_forms(features)
            rules = {0: same_label, 1: same_label & same_speaker,
                2: ~same_label, 3: ~same_label & same_speaker,
                4: ~same_label & (features['n_phones'][q] ==
                features['n_phones'][o]), 5: ~same_label & (forms[q] ==
                forms[o])}
            bad = {fm.STRATA[i]: int((~rule[s == i]).sum())
                for i, rule in rules.items()}
            in_range = (q >= 0).all() and (o >= 0).all() and \
                (q < n).all() and (o < n).all()
            self_pairs = int((q == o).sum())
            counts = dict(zip(fm.STRATA, np.bincount(s,
                minlength=len(fm.STRATA)).tolist()))
            report(f'a4 {condition} pair strata', in_range and
                not self_pairs and not any(bad.values()),
                f'self pairs {self_pairs}; violations {bad}; counts {counts}')
            close = s == fm.STRATA.index('close_phones')
            if close.any():
                distance = pf.phone_edit_distance(features, q[close],
                    o[close])
                report(f'a4 {condition} close_phones distance 1-2',
                    ((distance >= 1) & (distance <= 2)).all(),
                    f'range {distance.min():.0f}-{distance.max():.0f}')
            short = [name for name, c in counts.items()
                if c < int(saved['n_pairs']) and name in
                ('same_word', 'same_word_same_speaker', 'different_word',
                'different_word_same_speaker')]
            if short:
                missing = {name: int(saved['n_pairs']) - counts[name]
                    for name in short}
                print(f'   strata below n_pairs: {missing}', flush=True)

    # ---- B analysis ----

    def model_parts(self, pooling):
        return [we.load_dataset_pairs(c, 'hubert', 9, pooling, self.w)
            for c in CONDITIONS]

    def own_design(self, parts):
        '''Build the documented design without word_effect's helpers.'''
        blocks, groups = [], []
        random_distances = []
        cache = {}
        for part in parts:
            f, q, o = part['features'], part['queries'], part['others']
            word = part['condition'] == 'word'
            pq = [f['phones'][i] for i in q]
            po = [f['phones'][i] for i in o]
            distance = np.array([levenshtein(a, b, cache) for a, b in
                zip(pq, po)]) / np.maximum(f['n_phones'][q], f['n_phones'][o])
            same = (f['label'][q] == f['label'][o]).astype(float)
            ctx = lambda col, pos: np.array([context_word(t, pos)
                for t in f[col]], dtype=object)
            prev, nxt = ctx('left_words', -1), ctx('right_words', 0)
            shared = lambda c: ((c[q] == c[o]) & (c[q] != '')).astype(float)
            block = dict(is_word=np.full(len(q), float(word)),
                same_type=same,
                same_speaker=(f['speaker'][q] == f['speaker'][o]) * 1.,
                same_recording=(f['recording'][q] == f['recording'][o]) * 1.,
                same_component=(f['component'][q] == f['component'][o]) * 1.,
                same_gender=(f['gender'][q] == f['gender'][o]) * 1.,
                shared_previous_word=shared(prev),
                shared_next_word=shared(nxt),
                cb_same_left_word=np.zeros(len(q)) if word else
                (f['left_word'][q] == f['left_word'][o]) * 1.,
                cb_same_right_word=np.zeros(len(q)) if word else
                (f['right_word'][q] == f['right_word'][o]) * 1.,
                distance=distance, n_phones=f['n_phones'][q] * 1.,
                type_phones=modal_lengths(f)[q] * 1.)
            random_distances.append(distance[part['stratum'] ==
                fm.STRATA.index('different_word')])
            blocks.append(block)
        d = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
        centre = np.concatenate(random_distances).mean()
        d['other_type_distance'] = np.where(d['same_type'] == 1, 0,
            d['distance'] - centre)
        d['same_type_x_same_speaker'] = d['same_type'] * d['same_speaker']
        d['same_type_x_same_speaker_x_is_word'] = \
            d['same_type_x_same_speaker'] * d['is_word']
        return d, centre

    def design_matrix(self, d, length='n_phones', baseline=False):
        names = ['is_word', 'same_type_x_same_speaker',
            'same_type_x_same_speaker_x_is_word', 'same_speaker',
            'same_recording', 'same_component', 'same_gender',
            'shared_previous_word', 'shared_next_word', 'cb_same_left_word',
            'cb_same_right_word', 'other_type_distance']
        columns = [np.ones(len(d['is_word']))] + [d[n] for n in names]
        names = ['intercept'] + names
        for low, high in we.LENGTH_GROUPS:
            group = (d[length] >= low) & (d[length] <= high)
            suffix = we._grouped_name('', (low, high))
            columns += [d['same_type'] * group,
                d['same_type'] * d['is_word'] * group]
            names += [f'same_type{suffix}', f'same_type_x_is_word{suffix}']
            if baseline and low > 2:
                columns += [group * 1., group * d['is_word']]
                names += [f'length{suffix}', f'length_x_is_word{suffix}']
        return names, np.column_stack(columns)

    def b1(self):
        for pooling in POOLINGS:
            parts = self.model_parts(pooling)
            similarity = np.concatenate([p['similarity'] for p in parts])
            d, centre = self.own_design(parts)
            names, X = self.design_matrix(d)
            beta, effect, weights = solve(names, X, similarity, d)
            saved = json.load(open(self.w / 'factor_models' /
                f'word_effect_hubert_layer09_{pooling}.json'))
            coefficients = saved['coefficients']
            diffs = {n: abs(beta[n] - coefficients[n]['estimate'])
                for n in names[1:] if n in coefficients}
            worst = max(diffs, key=diffs.get)
            rank = np.linalg.matrix_rank(X)
            report(f'b1 {pooling} independent refit', diffs[worst] < 1e-6
                and abs(effect - coefficients['same_type_x_is_word']
                ['estimate']) < 1e-6 and rank == X.shape[1],
                f'word effect {effect:+.4f} (saved '
                f"{coefficients['same_type_x_is_word']['estimate']:+.4f}); "
                f'max |diff| {diffs[worst]:.1e} ({worst}); rank {rank}/'
                f'{X.shape[1]}; cond {np.linalg.cond(X):.0f}; weights '
                f'{np.round(weights, 3).tolist()} (saved '
                f"{np.round(saved['length_weights'], 3).tolist()})")
            groups = we._type_groups(parts)
            generator = np.random.default_rng(0)
            deficient = 0
            for _ in range(20):
                w = we._resample_weights(groups, len(similarity), generator)
                keep = w > 0
                if np.linalg.matrix_rank(X[keep]) < X.shape[1]: deficient += 1
            report(f'b1 {pooling} bootstrap draws full rank', deficient == 0,
                f'{deficient}/20 draws rank deficient')
            if pooling == 'mean': self.support_table(parts, d)

    def support_table(self, parts, d):
        n_queries = [len(p['queries']) for p in parts]
        dataset = np.repeat([0, 1], n_queries)
        types = np.concatenate([p['query_types'] for p in parts])
        print('   support (mean): dataset, length group: same-type pairs '
            '(diff speaker / same speaker), query types', flush=True)
        for i, condition in enumerate(CONDITIONS):
            for low, high in we.LENGTH_GROUPS:
                g = (dataset == i) & (d['n_phones'] >= low) & \
                    (d['n_phones'] <= high)
                st = g & (d['same_type'] == 1)
                print(f'   {condition:15s} {low}-{high}: '
                    f"{int((st & (d['same_speaker'] == 0)).sum()):7,} / "
                    f"{int((st & (d['same_speaker'] == 1)).sum()):7,}, "
                    f'{len(np.unique(types[st])):4d} types', flush=True)

    def b2(self):
        for pooling in POOLINGS:
            parts = self.model_parts(pooling)
            similarity = np.concatenate([p['similarity'] for p in parts])
            d, _ = self.own_design(parts)
            rows = []
            for label, kwargs in (('main (query token phones)', {}),
                ('bins on type modal phones', dict(length='type_phones')),
                ('length-specific baselines', dict(baseline=True))):
                names, X = self.design_matrix(d, **kwargs)
                beta, effect, _ = solve(names, X, similarity, d,
                    kwargs.get('length', 'n_phones'))
                groups = [beta[f'same_type_x_is_word{we._grouped_name("", g)}']
                    for g in we.LENGTH_GROUPS]
                rows.append((label, effect, groups))
            print(f'   b2 {pooling}:', flush=True)
            for label, effect, groups in rows:
                print(f'     {label:28s} word effect {effect:+.4f}; groups '
                    + ' '.join(f'{g:+.4f}' for g in groups), flush=True)
            spread = max(r[1] for r in rows) - min(r[1] for r in rows)
            report(f'b2 {pooling} length handling', spread < 0.01,
                f'word effect range over variants {spread:.4f}')

    def b3(self):
        generator = np.random.default_rng(0)
        X = generator.normal(size=(60, 4))
        y = generator.normal(size=60)
        counts = generator.integers(0, 3, size=60).astype(float)
        weighted = fm.fit_ols(X, y, counts)[0]
        rows = np.repeat(np.arange(60), counts.astype(int))
        replicated = np.linalg.lstsq(X[rows], y[rows], rcond=None)[0]
        diff = np.abs(weighted - replicated).max()
        report('b3 count weights = replicated rows', diff < 1e-10,
            f'max |diff| {diff:.1e}')


def solve(names, X, y, d, length='n_phones'):
    '''Least squares by QR; return coefficients, weighted word effect and
    the length weights (share of same-type pairs per group).'''
    q, r = np.linalg.qr(X)
    beta = np.linalg.solve(r, q.T @ y)
    beta = dict(zip(names, beta))
    weights = np.array([((d['same_type'] == 1) & (d[length] >= low) &
        (d[length] <= high)).sum() for low, high in we.LENGTH_GROUPS], float)
    weights /= weights.sum()
    effect = float(np.dot(weights, [beta[f'same_type_x_is_word'
        f'{we._grouped_name("", g)}'] for g in we.LENGTH_GROUPS]))
    return beta, effect, weights


def levenshtein(a, b, cache):
    key = (a, b)
    if key in cache: return cache[key]
    x, y = a.split(), b.split()
    previous = list(range(len(y) + 1))
    for i, p in enumerate(x, 1):
        current = [i]
        for j, r in enumerate(y, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                previous[j - 1] + (p != r)))
        previous = current
    cache[key] = previous[-1]
    return previous[-1]


def context_word(text, position):
    word = text.split()[position] if text else ''
    return '' if word in ('*', '?') else word


def modal_lengths(features):
    counts = defaultdict(Counter)
    for label, n in zip(features['label'], features['n_phones']):
        counts[label][n] += 1
    modal = {label: c.most_common(1)[0][0] for label, c in counts.items()}
    return np.array([modal[l] for l in features['label']])


CHECKS = ('a1_words', 'a1_cb', 'a1_copy', 'a2', 'a2_vectors', 'a2b', 'a4',
    'b1', 'b2', 'b3')

if __name__ == '__main__':
    audit = Audit(sys.argv[1])
    for check in sys.argv[2:] or CHECKS:
        print(f'== {check}', flush=True)
        try: getattr(audit, check)()
        except Exception as error:
            import traceback
            traceback.print_exc()
            report(check, False, f'crashed: {error!r}')
    failed = [name for name, ok in RESULTS if not ok]
    print(f'\n{len(RESULTS) - len(failed)} passed, {len(failed)} failed: '
        f'{failed}', flush=True)
