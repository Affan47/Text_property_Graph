"""GN01 step 1: content for TOPIC nodes (decision 2026-12-12 21:30 CET, option A).

TOPIC nodes have no embedding in the TPG (all identical inputs; GR01). Each TOPIC node gets the mean frozen SecureBERT
vector of the TOKEN nodes whose LEMMA equals the topic word (case-insensitive): first within the same document
(EXTRA.document_id), else anywhere in the graph; if no token matches, the node keeps no embedding.
Computed from the existing packed node inputs, no re-embedding. Writes an overlay per pack:
topics/<tag>_<view>_rows.npy (global node rows in the pack) and _vec.npy (float32, 768), plus a summary JSON.

    python -B -W ignore pack_topics.py            # v5 (12_full_rebuild) and v3 (06_tpg_fixed) packs, views D and DM
"""
import ast, gzip, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in ('01_tpg/01_core', '01_tpg/10_extensions', '02_prediction/01_package'): sys.path.insert(0, str(ROOT / 'EPSS_TPG' / p))
PACKS = {'v5': (ROOT / 'experiments/12_full_rebuild/data', ROOT / 'experiments/12_full_rebuild/cache'),
         'v3': (ROOT / 'experiments/06_tpg_fixed/data', ROOT / 'EPSS_TPG/01_tpg/05_workspace/01_reddit/01_combined_securebert2_v3/full')}
JOB = {}


def doc_of(p):
    ex = p.get('EXTRA') or {}
    if isinstance(ex, str):
        try: ex = ast.literal_eval(ex)
        except Exception: ex = {}
    return ex.get('document_id')


def one(i):
    from tpg_combined_v3 import cache
    pack, root, key, start = JOB['pack'], JOB['root'], JOB['keys'][i], JOB['nptr'][i]
    t = cache.load_tensors(Path(root), key, False)
    g = json.load(gzip.open(f'{root}/objects/{key}/graph.json.gz'))
    ids = t['node_ids'].numpy(); assert len(ids) == JOB['nptr'][i + 1] - start, f'node count mismatch {key}'
    V = {v['id']: v for v in g['vertices']}
    lab = [V[int(n)]['label'] for n in ids]
    tok = [(r, (V[int(n)]['properties'].get('LEMMA') or '').lower(), doc_of(V[int(n)]['properties'])) for r, n in enumerate(ids) if lab[r] == 'TOKEN']
    tops = [(r, (V[int(n)]['properties'].get('TEXT') or '').lower(), doc_of(V[int(n)]['properties'])) for r, n in enumerate(ids) if lab[r] == 'TOPIC']
    if not tops: return [], [], 0, 0, 0
    x = np.load(f'{pack}/x.npy', mmap_mode='r')
    rows, vecs, same, anywhere, none = [], [], 0, 0, 0
    for r, word, doc in tops:
        m = [q for q, l, d in tok if l == word and d == doc]
        if m: same += 1
        else:
            m = [q for q, l, d in tok if l == word]
            if m: anywhere += 1
            else: none += 1; continue
        rows.append(start + r); vecs.append(np.asarray(x[[start + q for q in m], 13:781]).mean(0))
    return rows, vecs, same, anywhere, none


def run(tag, view, workers=40):
    pack, root = PACKS[tag]; d = pack / view; idx = json.load(open(d / 'index.json'))
    JOB.update(pack=str(d), root=str(root), keys=idx['objects'], nptr=idx['node_ptr'])
    with ProcessPoolExecutor(workers) as ex: res = list(ex.map(one, range(len(idx['objects'])), chunksize=32))
    rows = np.asarray([r for x in res for r in x[0]], np.int64); vecs = np.asarray([v for x in res for v in x[1]], np.float32).reshape(-1, 768)
    s = dict(tag=tag, view=view, topic_nodes=int(sum(x[2] + x[3] + x[4] for x in res)), matched_same_document=int(sum(x[2] for x in res)),
             matched_other_document=int(sum(x[3] for x in res)), unmatched=int(sum(x[4] for x in res)))
    os.makedirs(HERE / 'topics', exist_ok=True)
    np.save(HERE / f'topics/{tag}_{view}_rows.npy', rows); np.save(HERE / f'topics/{tag}_{view}_vec.npy', vecs)
    x = np.load(d / 'x.npy', mmap_mode='r'); assert (np.asarray(x[np.sort(rows)[:2000], 12]) == 1).all(), 'overlay rows are not TOPIC nodes'
    print(s, flush=True); return s


if __name__ == '__main__':
    out = [run(t, v) for t in ('v5', 'v3') for v in ('D', 'DM')]
    json.dump(out, open(HERE / 'topics/summary.json', 'w'), indent=1)
