import echoframe
from phraser import Store
import locations

CGN_SOURCE_ID = 'cgn'
STIMULI_SOURCE_ID = 'stimuli'

echoframe_cgn = None
echoframe_stimuli = None
echoframe_sonority = None

def load_echoframe_cross_boundary_store(
    path = locations.cross_boundary_wav2vec_store):
    '''Open a cross-boundary store with CGN registered; caller closes it.'''
    echoframe_store = echoframe.store.Store(path)
    echoframe_store.register_phraser_store(CGN_SOURCE_ID, locations.cgn_lmdb)
    return echoframe_store

def load_echoframe_sonority_store(path=locations.echoframe_sonority_store_root):
    global echoframe_sonority
    if echoframe_sonority: return echoframe_sonority
    echoframe_sonority = echoframe.store.Store(path)
    echoframe_sonority.register_phraser_store(CGN_SOURCE_ID,
        locations.cgn_lmdb)
    return echoframe_sonority

def load_phraser_cgn_store(path = locations.cgn_lmdb):
    '''Return the shared CGN Phraser store; the path must exist.'''
    return _load_existing_phraser_store(path)

def load_phraser_stimuli_store(path = locations.phraser_stimuli_store_root):
    '''Return the shared stimuli Phraser store; the path must exist.'''
    return _load_existing_phraser_store(path)

def _load_existing_phraser_store(path):
    '''Open a Phraser store without creating an empty one at a wrong path.'''
    if not path.is_dir(): raise FileNotFoundError(f'no Phraser store: {path}')
    return Store(path)

def load_echoframe_stimuli_store(path = locations.echoframe_stimuli_store_root):
    global echoframe_stimuli
    if echoframe_stimuli: return echoframe_stimuli
    echoframe_stimuli = echoframe.store.Store(path)
    echoframe_stimuli.register_phraser_store(STIMULI_SOURCE_ID,
        locations.phraser_stimuli_store_root)
    return echoframe_stimuli

def load_echoframe_cgn_store(path = locations.echoframe_cgn_lexicon_store):
    global echoframe_cgn
    if echoframe_cgn:
        if str(echoframe_cgn.root) == str(path):
            return echoframe_cgn
        del echoframe_cgn
    echoframe_cgn = echoframe.store.Store(path)
    echoframe_cgn.register_phraser_store(CGN_SOURCE_ID, locations.cgn_lmdb)
    return echoframe_cgn
