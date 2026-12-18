"""GN01 checks before any scientific fit. Each check compares against an independent computation.
  1 R-GCN layer equals PyG RGCNConv(aggr='mean', num_bases=4) with the same weights
  2 mpnn_mean aggregates as a mean per relation, summed over relations
  3 TOPIC overlay equals the mean of same-document tokens with the same lemma (recomputed from graph.json)
  4 shuffled edges keep every node's in- and out-degree per relation; endpoints change
  5 knockout removes exactly the requested edge types
  6 parameter counts and a forward pass for every arm on real batches (D and DM)
"""
import ast, gzip, json, sys
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'experiments/06_tpg_fixed')); sys.path.insert(0, str(HERE))
for p in ('01_tpg/01_core', '01_tpg/10_extensions', '02_prediction/01_package'): sys.path.insert(0, str(ROOT / 'EPSS_TPG' / p))
import train as T
import gnn as G
T.PREP = str(ROOT / 'EPSS_TPG/05_results/08_fresh_studies/13_within_version_pooled_v1/01_reddit/v2/full/prepared/main')
BASE = ROOT / 'experiments/12_full_rebuild/data'; CACHE = ROOT / 'experiments/12_full_rebuild/cache'
GData = G.make_data(T, str(BASE), str(HERE / 'topics/v5'))
torch.manual_seed(0); ok = []

# 1 R-GCN against PyG
from torch_geometric.nn import RGCNConv
D = GData('D'); net = G.build('rgcn', D.vocab, T); L = net.layers[0]
ref = RGCNConv(32, 32, num_relations=46, num_bases=4, aggr='mean', root_weight=True, bias=True)
with torch.no_grad():
    ref.weight.copy_(L.basis); ref.comp.copy_(L.comp); ref.root.copy_(L.root.weight.T); ref.bias.copy_(L.root.bias)
N, E = 50, 400; h = torch.randn(N, 32); ei = torch.randint(0, N, (2, E)); rel = torch.randint(0, 46, (E,))
with torch.no_grad():
    mine = L.norm(h + torch.nn.functional.gelu(ref(h, ei, rel)))
    got = L(h, ei, rel, None)
ok.append(('1 rgcn == PyG RGCNConv', float((mine - got).abs().max()) < 1e-5))

# 2 mpnn_mean aggregation
net = G.build('mpnn_mean', D.vocab, T); L = net.layers[0]
b = D.batch(D.idx['objects'] and [next(iter(D.idx['cve_to_object']))], 'mpnn_mean')
h = torch.randn(len(b['x']), 32); ei2 = torch.cat([b['ei'], b['ei'].flip(0)], 1); rel = torch.cat([b['et'], b['et'] + 23])
with torch.no_grad():
    e = L.enc(b, rel); m = L.msg(torch.cat([h[ei2[1]], h[ei2[0]], e], 1)); agg = torch.zeros_like(h)
    for i in range(len(h)):
        for r in rel[ei2[1] == i].unique():
            q = (ei2[1] == i) & (rel == r); agg[i] += m[q].mean(0)
    want = L.norm(h + L.upd(torch.cat([h, agg], 1))); got = L(h, ei2, rel, b)
ok.append(('2 mpnn_mean per-relation mean', float((want - got).abs().max()) < 1e-5))

# 3 TOPIC overlay against graph.json
from tpg_combined_v3 import cache as P3
cnt = 0; good = True
for c in list(D.idx['cve_to_object'])[:40]:
    key = D.idx['cve_to_object'][c]; o = D.obj[key]; a = D.nptr[o]
    t = P3.load_tensors(CACHE, key, False); g = json.load(gzip.open(CACHE / 'objects' / key / 'graph.json.gz'))
    V = {v['id']: v for v in g['vertices']}; ids = t['node_ids'].numpy()
    doc = lambda p: (ast.literal_eval(p['EXTRA']) if isinstance(p.get('EXTRA'), str) else p.get('EXTRA') or {}).get('document_id')
    xb = D.batch([c], 'nodes')['x'].numpy()
    for r, nid in enumerate(ids):
        v = V[int(nid)]
        if v['label'] != 'TOPIC': continue
        w = (v['properties'].get('TEXT') or '').lower(); dd = doc(v['properties'])
        q = [k for k, n2 in enumerate(ids) if V[int(n2)]['label'] == 'TOKEN' and (V[int(n2)]['properties'].get('LEMMA') or '').lower() == w and doc(V[int(n2)]['properties']) == dd]
        want = np.asarray(D.x[[a + k for k in q], 13:781]).mean(0); cnt += 1
        good &= bool(np.allclose(xb[r, 13:781], want, atol=1e-6)) and xb[r, 781] == 1
ok.append((f'3 topic overlay ({cnt} topic nodes in 40 graphs)', good and cnt > 0))

# 4 shuffle keeps per-relation degrees
cves = list(D.idx['cve_to_object'])[100:108]
b0 = D.batch(cves, 'rgcn'); b1 = D.batch(cves, 'rgcn_shuffled')
deg = lambda b, side: sorted(zip(b['ei'][side].tolist(), b['et'].tolist()))
ok.append(('4 shuffle keeps in/out degree per relation', deg(b0, 0) == deg(b1, 0) and deg(b0, 1) == deg(b1, 1)
           and bool((b0['ei'] != b1['ei']).any()) and torch.equal(b0['et'], b1['et'])))

# 5 knockout
types = {D.type_of['DEP'], D.type_of['NEXT_TOKEN']}; D.knock = types; bk = D.batch(cves, 'rgcn'); D.knock = None
ok.append(('5 knockout removes exactly DEP+NEXT_TOKEN', (not any(t in types for t in bk['et'].tolist()))
           and len(bk['et']) == int(sum(1 for t in b0['et'].tolist() if t not in types))))

# 6 every arm: parameters and forward on real batches
z = np.load(f'{T.PREP}/fold_1/predictors.npz'); ids = json.load(open(f'{T.PREP}/fold_1/ids.json'))['optimization'][:16]
for view in ('D', 'DM'):
    Dv = GData(view); S = torch.tensor(z['optimization_structured'][:16], dtype=torch.float32); M = torch.tensor(z[f'optimization_{view}_mask'][:16], dtype=torch.float32)
    for arm in ('pooled', 'orig', 'nodes') + G.GNN + tuple(f'{a}_shuffled' for a in G.GNN):
        torch.manual_seed(17); net = G.build(arm, Dv.vocab, T)
        p = net(Dv.batch(ids, arm), S, M); good = bool(torch.isfinite(p).all()) and p.shape == (16,)
        ok.append((f'6 {view} {arm}: {sum(q.numel() for q in net.parameters()):,} parameters, forward finite', good))
for name, res in ok: print('PASS' if res else 'FAIL', name)
print('ALL PASS' if all(r for _, r in ok) else 'SOME FAILED')
