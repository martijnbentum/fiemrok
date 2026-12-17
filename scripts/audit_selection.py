'''Read-only audit of the lexicon-validation selection (check A of the
word-effect audit plan): word and cross-boundary selection, vector
alignment and token features. Every check prints PASS or FAIL with its
numbers.

usage: python scripts/audit_selection.py WORKSPACE [CHECK ...]
checks: a1_words a1_cb a1_copy a2 a2_vectors a2b (default all)

Nothing is written to the workspace. Selection rules are recomputed from
the Phraser material store with code of this script, so a pipeline bug is
not simply reproduced. a2_vectors needs ECHOFRAME_COPY: a directory with
copies of the workspace's echoframe_stores (the loader opens them
writable); the material store is opened read-only first so echoframe
reuses that open instance. The main models are audited by
scripts/audit_main_models.py.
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
from lexicon_validation import pair_features as pf
from lexicon_validation import token_features as tf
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


CHECKS = ('a1_words', 'a1_cb', 'a1_copy', 'a2', 'a2_vectors', 'a2b')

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
