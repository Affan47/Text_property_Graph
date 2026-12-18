"""FR01 packing: training arrays from the rebuilt cache (cache/), views D (01_D) and DM (04_DM), in TF01's format.

Reuses TF01's per-object packing (../06_tpg_fixed/prepare.py: production tpg_combined_v3.cache.load_tensors and
tpg_combined_v2.embeddings.model_inputs, so the 783-wide node input is built exactly as FC01 built it; exact edge labels
read from graph.json.gz and checked edge by edge against the tensor edge list). The one difference from TF01's packing is
the relation vocabulary: MENTION_OF (v5 concept links) is kept next to HAS_VERSION instead of falling into OTHER.
Writes data/<view>/ (memory-mappable .npy + index.json). The production-graph (v3) packs stay in ../06_tpg_fixed/data/.

    python -B -W ignore prepare_train.py [--workers 40] [--views D DM]
"""
import argparse, json, os, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / '06_tpg_fixed'))
import prepare as TF                                     # TF01 packing (sets the production import paths)
TF.CACHE = str(HERE / 'cache')                           # read by TF.one in the forked workers
VIEWS = {'D': '01_D', 'DM': '04_DM', 'DU': '05_DU', 'DMU': '06_DMU'}
REL_KEEP = ['HAS_VERSION', 'MENTION_OF', 'OTHER']


def main(views, workers):
    cves = TF.fold_cves(); print('fold CVEs', len(cves), flush=True)
    for v in views:
        idx = json.load(open(HERE / f'cache/variants/{VIEWS[v]}/index.json'))
        keys = {c: idx[c]['object_key'] for c in cves}
        out = HERE / f'data/{v}'; os.makedirs(out, exist_ok=True)
        uniq = sorted(set(keys.values()))
        with ProcessPoolExecutor(workers) as ex: res = list(ex.map(TF.one, uniq, chunksize=16))
        nptr = np.cumsum([0] + [len(r['x']) for r in res]); eptr = np.cumsum([0] + [r['ei'].shape[1] for r in res])
        print(v, 'objects', len(res), 'nodes', nptr[-1], 'edges', eptr[-1], flush=True)
        np.save(out / 'x.npy', np.concatenate([r['x'] for r in res]))
        for name in ('subtype', 'token', 'emb', 'src', 'et'): np.save(out / f'{name}.npy', np.concatenate([r[name] for r in res]))
        np.save(out / 'ei.npy', np.concatenate([r['ei'] for r in res], axis=1)); np.save(out / 'f88.npy', np.concatenate([r['f88'] for r in res]))
        labels = [l for r in res for l in r['labels']]; cols = list(zip(*labels)); vocab = {}
        for j, name in enumerate(('label', 'dep', 'srl', 'rst', 'prep', 'rel', 'vop', 'pol', 'mod')):
            cnt = Counter(cols[j]); keep = [k for k, _ in cnt.most_common() if k is not None]
            if name == 'prep': keep = keep[:30]
            if name == 'rel': keep = REL_KEEP
            vocab[name] = keep
            m = {k: i + 1 for i, k in enumerate(keep)}            # 0 = absent
            vals = [m.get(c, m.get('OTHER', len(keep) + 1) if (name == 'rel' and c is not None) else (len(keep) + 1 if c is not None else 0)) for c in cols[j]]
            np.save(out / f'lab_{name}.npy', np.asarray(vals, np.int16))
        np.save(out / 'lab_agent.npy', np.asarray(cols[9], np.int8))
        json.dump({'objects': [r['key'] for r in res], 'node_ptr': nptr.tolist(), 'edge_ptr': eptr.tolist(), 'vocab': vocab,
                   'cve_to_object': keys, 'cache': 'experiments/12_full_rebuild/cache'}, open(out / 'index.json', 'w'))
        pairs = Counter(zip(cols[0], np.concatenate([r['et'] for r in res]).tolist())); by = {}
        for (lab, t), n in pairs.items(): by.setdefault(lab, set()).add(t)
        assert all(len(s) == 1 for s in by.values()), f'edge label/type mapping not one-to-one: {by}'
        json.dump({k: next(iter(s)) for k, s in by.items()}, open(out / 'label_to_type.json', 'w'))
        print(v, 'vocab sizes', {k: len(vv) for k, vv in vocab.items()}, 'edge labels', dict(Counter(cols[0]).most_common()), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=40); ap.add_argument('--views', nargs='+', default=['D', 'DM'])
    a = ap.parse_args(); main(a.views, a.workers)
