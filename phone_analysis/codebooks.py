from echoframe import segment_features as sf
import random
import locations
import model_paths
import stores
from progressbar import progressbar
import to_vector 

def load_spider_model():
    p = model_paths.get_pretrained_spidr_model_path(version = 1, 
        checkpoint = 400_000)
    sm = to_vector.load.load_model(p)
    model_name = 'spinnetje-train_checkpoint-400000'
    return sm, model_name

def load_phone_labels():
    with open(locations.phone_labels, 'r') as f:
        phone_labels = f.read().split('\n')
    return phone_labels

def compute_load_ci(phone_labels = None, model = None, model_name = None,
    store = None, n_tokens = 1000):
    if store is None:
        message = 'Pass an existing codebook store explicitly; '
        message += 'the legacy phone store was removed'
        raise ValueError(message)
    if phone_labels is None: phone_labels = load_phone_labels()
    if model is None: model, model_name = load_spider_model()
    random.seed(42)
    cgn = stores.load_phraser_cgn_store()
    ci_dict = {}
    for phone_label in progressbar(phone_labels):
        print(phone_label)
        x = cgn.label_to_instances(phone_label, 'Phone')
        if len(x) < n_tokens:
            print(phone_label, len(x), 'skipping')
            continue
        print(f'working on {phone_label}')
        if len(x) > n_tokens + n_tokens // 10: 
            sample_size = n_tokens + n_tokens // 10
            x = random.sample(x, sample_size)
        print(f'{phone_label} sampled {len(x)} tokens')
        ci_dict[phone_label] = []
        n = 0
        for token in x:
            # TODO: sf.get_codebook_indices is gone; replaced by
            # sf.compute_codebook_indices(segment, model_name, store=store)
            # which loads the model internally via store.load_model(model_name).
            # Requires the spider model to be registered in the echoframe store
            # via store.register_model(model_name, local_path=...) before use.
            try:ci = sf.get_codebook_indices(token, model = model,
                store = store, model_name = model_name)
            except Exception as e: 
                print(f'error computing ci for {phone_label} token {token} {e}')
                continue
            ci_dict[phone_label].append(ci)
            n += 1
            if n >= n_tokens: break
    return ci_dict

