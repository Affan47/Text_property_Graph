"""TF01 step 1: pack graph inputs for the original and the fixed TPG, Reddit within-version folds (CT07 / FC01 Run 1).

Node inputs are built with the project's own loaders (tpg_combined_v3.cache.load_tensors + tpg_combined_v2.embeddings.
model_inputs), so the 783-wide x equals what FC01 used. Exact edge labels are read from each object's graph.json.gz and
checked edge by edge against the tensor edge list (same count, same endpoints, same edge type).
Read-only on the project; writes data/<view>/ arrays (memory-mappable .npy) into this folder.
"""
import gzip, json, os, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np

R = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'EPSS_TPG'))
for p in ('01_tpg/01_core', '01_tpg/10_extensions', '02_prediction/01_package'): sys.path.insert(0, f'{R}/{p}')
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = f'{R}/01_tpg/05_workspace/01_reddit/01_combined_securebert2_v3/full'
PREP = f'{R}/05_results/08_fresh_studies/13_within_version_pooled_v1/01_reddit/v2/full/prepared/main'
VIEWS = {'D': '01_D', 'DM': '04_DM'}
REL_TYPE = {'HAS_VERSION'}


def fold_cves():
    s = set()
    for f in (1, 2, 3):
        for v in json.load(open(f'{PREP}/fold_{f}/ids.json')).values(): s |= set(v)
    return sorted(s)


def one(key):
    import torch
    from pathlib import Path
    from tpg_combined_v3 import cache
    from tpg_combined_v2 import embeddings
    t = cache.load_tensors(Path(CACHE), key, True); x = embeddings.model_inputs(t)['x'].numpy().astype(np.float32)
    g = json.load(gzip.open(f'{CACHE}/objects/{key}/graph.json.gz'))
    ids = t['node_ids'].numpy(); row = {int(v): i for i, v in enumerate(ids)}
    ei = t['edge_index'].numpy(); et = t['edge_type'].numpy(); E = g['edges']
    vocab_et = None
    assert len(E) == ei.shape[1], f'edge count mismatch {key}'
    lab = []
    for i, e in enumerate(E):
        assert row[e['outV']] == ei[0, i] and row[e['inV']] == ei[1, i], f'endpoint mismatch {key} edge {i}'
        p = e['properties']; ex = p.get('EXTRA') or {}
        lab.append((e['label'], p.get('DEP_LABEL'), p.get('SRL_LABEL'), p.get('RST_LABEL'), ex.get('preposition_lemma'),
                    p.get('ENTITY_REL_TYPE'), ex.get('version_operator'), ex.get('polarity'), ex.get('modality'), bool(ex.get('agent_object'))))
    src = t['source_mask'].numpy(); di = t['document_index'].numpy()
    s = np.full(len(ids), -1, np.int8)
    nonroot = di >= 0
    s[nonroot & src[:, 0]] = 0; s[nonroot & src[:, 1]] = 1; s[nonroot & (src[:, 2] | src[:, 3])] = 2
    f88 = t['edge_features'].numpy()
    assert np.allclose(f88, np.round(f88)) and np.abs(f88).max() < 127, 'edge features are not small integers'
    return dict(key=key, x=x, subtype=t['subtype'].numpy().astype(np.int8), token=t['token_mask'].numpy(), emb=t['embedding_mask'].numpy(),
                src=s, ei=ei.astype(np.int32), et=et.astype(np.int8), f88=f88.astype(np.int8), labels=lab)


def main():
    cves = fold_cves(); print('fold CVEs', len(cves), flush=True)
    keys = {}
    for v, folder in VIEWS.items():
        idx = json.load(open(f'{CACHE}/variants/{folder}/index.json'))
        keys[v] = {c: idx[c]['object_key'] for c in cves}
    etvocab = json.load(open(f'{HERE}/edge_types.json')) if os.path.exists(f'{HERE}/edge_types.json') else None
    for v in VIEWS:
        out = f'{HERE}/data/{v}'; os.makedirs(out, exist_ok=True)
        uniq = sorted(set(keys[v].values()))
        with ProcessPoolExecutor(40) as ex: res = list(ex.map(one, uniq, chunksize=16))
        nptr = np.cumsum([0] + [len(r['x']) for r in res]); eptr = np.cumsum([0] + [r['ei'].shape[1] for r in res])
        print(v, 'objects', len(res), 'nodes', nptr[-1], 'edges', eptr[-1], flush=True)
        np.save(f'{out}/x.npy', np.concatenate([r['x'] for r in res]))
        for name in ('subtype', 'token', 'emb', 'src', 'et'): np.save(f'{out}/{name}.npy', np.concatenate([r[name] for r in res]))
        np.save(f'{out}/ei.npy', np.concatenate([r['ei'] for r in res], axis=1)); np.save(f'{out}/f88.npy', np.concatenate([r['f88'] for r in res]))
        labels = [l for r in res for l in r['labels']]
        cols = list(zip(*labels))
        vocab = {}
        for j, name in enumerate(('label', 'dep', 'srl', 'rst', 'prep', 'rel', 'vop', 'pol', 'mod')):
            cnt = Counter(cols[j]); keep = [k for k, _ in cnt.most_common() if k is not None]
            if name == 'prep': keep = keep[:30]
            if name == 'rel': keep = ['HAS_VERSION', 'OTHER']
            vocab[name] = keep
            m = {k: i + 1 for i, k in enumerate(keep)}            # 0 = absent / other
            vals = [m.get(c, m.get('OTHER', len(keep) + 1) if (name == 'rel' and c is not None) else (len(keep) + 1 if c is not None else 0)) for c in cols[j]]
            np.save(f'{out}/lab_{name}.npy', np.asarray(vals, np.int16))
        np.save(f'{out}/lab_agent.npy', np.asarray(cols[9], np.int8))
        json.dump({'objects': [r['key'] for r in res], 'node_ptr': nptr.tolist(), 'edge_ptr': eptr.tolist(), 'vocab': vocab,
                   'cve_to_object': keys[v]}, open(f'{out}/index.json', 'w'))
        # edge-label sanity: the JSON label must agree with the tensor edge type through one consistent mapping
        pairs = Counter(zip(cols[0], np.concatenate([r['et'] for r in res]).tolist()))
        by = {}
        for (lab, t), n in pairs.items(): by.setdefault(lab, set()).add(t)
        assert all(len(s) == 1 for s in by.values()), f'edge label/type mapping not one-to-one: {by}'
        json.dump({k: next(iter(s)) for k, s in by.items()}, open(f'{out}/label_to_type.json', 'w'))
        print(v, 'vocab sizes', {k: len(vv) for k, vv in vocab.items()}, flush=True)


if __name__ == '__main__':
    main()
