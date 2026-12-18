"""GN01: revised GNN encoders for the TPG (design agreed 2026-12-12 21:30 CET; GR01 section 6).

Shared by every new arm:
  node input  = FC01's 783 values (13 type, 768 frozen SecureBERT, embedding flag, target flag) + source one-hot (D, M, U, root)
                -> Linear(787,32) + LayerNorm + GELU, plus the entity-subtype projection (as FC01).
                TOPIC nodes get the mean vector of their matching tokens (pack_topics.py overlay).
  edges       = every stored edge in both directions; relation = edge type x direction (23 x 2 = 46).
  edge labels = exact label embeddings (dependency, role, discourse, preposition, relation kind, version operator,
                polarity, modality) + linear of 8 flags; replaces FC01's 88 hashed channels (used by mpnn_mean, attn).
  3 layers, residual + LayerNorm; jumping knowledge: Linear(4*32 -> 32) over the layer outputs.
  readout     = gated-attention pooling per source (D, M, U) + mean of DOCUMENT-node states -> Linear(128 -> 32) + GELU.
  head        = FC01's: [text 32, structured 32, source flags 4] -> 32 -> 1, sigmoid; MSE (TF01 fit loop, unchanged).
Arms:
  nodes      edge-free control: same input, JK and readout, zero layers
  mpnn_mean  FC01's message MLP([receiver, sender, relation]) with mean per relation, summed over relations
  rgcn       R-GCN (Schlichtkrull et al. 2018): basis-decomposed relation weights (4 bases), mean per relation, root weight
  attn       relational attention: PyG TransformerConv (4 heads), relation + label embedding enters keys and values
  sage       GraphSAGE-mean (PyG SAGEConv), relation-agnostic control
  *_shuffled same model, each relation's edges rewired within the graph (destinations permuted per relation:
             keeps every node's in- and out-degree per relation; Stage B control)
FC01 references (TF01 code, unchanged): pooled, orig.
"""
import copy, json, time
import numpy as np

H = 32; LAYERS = 3; R = 46; BASES = 4
LABS = ('dep', 'srl', 'rst', 'prep', 'rel', 'vop', 'pol', 'mod')
GNN = ('mpnn_mean', 'rgcn', 'attn', 'sage')
NEW = ('nodes',) + GNN + tuple(f'{a}_shuffled' for a in GNN)
FAMILIES = {'hierarchy': ('CONTAINS', 'BELONGS_TO'), 'sequence': ('NEXT_TOKEN', 'NEXT_SENT', 'NEXT_PARA'), 'syntax': ('DEP',),
            'roles': ('SRL_ARG',), 'discourse': ('DISCOURSE', 'RST_RELATION'),
            'security_concepts': ('ENTITY_REL', 'SEC_AFFECTS', 'SEC_HAS_VERSION', 'SEC_LOCATED_IN', 'SEC_CLASSIFIED_AS',
                                  'SEC_EXPLOITED_BY', 'SEC_CAUSES', 'SEC_MITIGATED_BY', 'SEC_USES_FUNCTION', 'SEC_THREATENS', 'SEC_HAS_SEVERITY')}


def make_data(T, base, topics):
    """TF01 Data over `base`, with the TOPIC overlay and a batch() for the new arms."""
    class GData(T.Data):
        def __init__(self, view):
            d = f'{base}/{view}'
            self.idx = json.load(open(f'{d}/index.json'))
            self.obj = {k: i for i, k in enumerate(self.idx['objects'])}
            self.nptr = np.asarray(self.idx['node_ptr']); self.eptr = np.asarray(self.idx['edge_ptr'])
            m = lambda n: np.load(f'{d}/{n}.npy', mmap_mode='r')
            self.x, self.sub, self.tok, self.emb, self.src = m('x'), m('subtype'), m('token'), m('emb'), m('src')
            self.ei, self.et, self.f88 = m('ei'), m('et'), m('f88')
            self.lab = {k: m(f'lab_{k}') for k in LABS}; self.agent = m('lab_agent')
            self.vocab = {k: len(v) + 2 for k, v in self.idx['vocab'].items()}
            self.type_of = json.load(open(f'{d}/label_to_type.json'))
            rows = np.load(f'{topics}_{view}_rows.npy'); self.tord = np.argsort(rows, kind='stable'); self.trow = rows[self.tord]
            self.tvec = np.load(f'{topics}_{view}_vec.npy', mmap_mode='r')   # row i of tvec belongs to rows[i]
            self.knock = None                               # set of edge-type ids removed at inference (diagnostics)

        def batch(self, cves, arm):
            if arm in ('pooled', 'orig'): return super().batch(cves, arm)
            import torch
            shuffled = arm.endswith('_shuffled')
            objs = [self.obj[self.idx['cve_to_object'][c]] for c in cves]
            xs, subs, srcs, gids, eis, ets, flags, labs = [], [], [], [], [], [], [], {k: [] for k in LABS}
            off = 0
            for g, o in enumerate(objs):
                a, b = self.nptr[o], self.nptr[o + 1]; c, d = self.eptr[o], self.eptr[o + 1]; n = b - a
                x = np.array(self.x[a:b], np.float32)
                lo, hi = np.searchsorted(self.trow, [a, b])
                if hi > lo:
                    x[self.trow[lo:hi] - a, 13:781] = np.asarray(self.tvec[self.tord[lo:hi]]); x[self.trow[lo:hi] - a, 781] = 1
                xs.append(x); subs.append(np.asarray(self.sub[a:b])); srcs.append(np.asarray(self.src[a:b])); gids.append(np.full(n, g))
                ei = np.array(self.ei[:, c:d], np.int64); et = np.asarray(self.et[c:d])
                keep = np.ones(len(et), bool) if self.knock is None else ~np.isin(et, list(self.knock))
                ei, et = ei[:, keep], et[keep]
                if shuffled and len(et):
                    rng = np.random.default_rng(int(o))           # fixed rewiring per graph
                    for t in np.unique(et):
                        q = np.where(et == t)[0]; ei[1, q] = ei[1, q[rng.permutation(len(q))]]
                eis.append(ei + off); ets.append(et)
                for k in LABS: labs[k].append(np.asarray(self.lab[k][c:d])[keep])
                flags.append(np.concatenate([np.asarray(self.f88[c:d, 64:71]), np.asarray(self.agent[c:d])[:, None]], 1)[keep])
                off += n
            C = lambda a, dt: torch.from_numpy(np.concatenate(a)).to(dt)
            return {'x': C(xs, torch.float32), 'sub': C(subs, torch.long), 'src': C(srcs, torch.long), 'gid': C(gids, torch.long),
                    'n': len(objs), 'ei': torch.from_numpy(np.concatenate(eis, 1)), 'et': C(ets, torch.long),
                    'lab': {k: C(labs[k], torch.long) for k in LABS}, 'flags': C(flags, torch.float32)}
    return GData


def build(arm, vocab, T):
    if arm in ('pooled', 'orig'): return T.build(arm, vocab)
    import torch
    from torch import nn
    from torch_geometric.nn import TransformerConv, SAGEConv
    from torch_geometric.utils import softmax as pyg_softmax
    kind = arm.replace('_shuffled', '')

    def rel_mean_weight(dst, rel):
        key = dst * R + rel; _, inv, cnt = torch.unique(key, return_inverse=True, return_counts=True)
        return 1.0 / cnt[inv].float()

    class EdgeEnc(nn.Module):
        def __init__(s):
            super().__init__()
            s.rel = nn.Embedding(R, H); s.lab = nn.ModuleDict({k: nn.Embedding(vocab[k] + 1, H) for k in LABS}); s.flag = nn.Linear(8, H, bias=False)
        def forward(s, b, rel):
            e = sum(s.lab[k](b['lab'][k]) for k in LABS) + s.flag(b['flags']); return s.rel(rel) + torch.cat([e, e], 0)

    class Layer(nn.Module):
        def __init__(s):
            super().__init__()
            if kind == 'mpnn_mean':
                s.enc = EdgeEnc(); s.msg = nn.Sequential(nn.Linear(3 * H, H), nn.GELU(), nn.Linear(H, H)); s.upd = nn.Sequential(nn.Linear(2 * H, H), nn.GELU())
            if kind == 'rgcn':
                s.basis = nn.Parameter(torch.empty(BASES, H, H)); s.comp = nn.Parameter(torch.empty(R, BASES)); s.root = nn.Linear(H, H)
                nn.init.xavier_uniform_(s.basis); nn.init.xavier_uniform_(s.comp)
            if kind == 'attn':
                s.enc = EdgeEnc(); s.conv = TransformerConv(H, H // 4, heads=4, concat=True, edge_dim=H, root_weight=True)
            if kind == 'sage':
                s.conv = SAGEConv(H, H, aggr='mean')
            s.norm = nn.LayerNorm(H)
        def forward(s, h, ei, rel, b):
            if kind == 'mpnn_mean':
                m = s.msg(torch.cat([h[ei[1]], h[ei[0]], s.enc(b, rel)], 1)) * rel_mean_weight(ei[1], rel)[:, None]
                return s.norm(h + s.upd(torch.cat([h, torch.zeros_like(h).index_add(0, ei[1], m)], 1)))
            if kind == 'rgcn':
                hb = torch.einsum('nh,bhk->nbk', h, s.basis)                   # every node through each basis, once
                m = torch.einsum('ebk,eb->ek', hb[ei[0]], s.comp[rel]) * rel_mean_weight(ei[1], rel)[:, None]
                return s.norm(h + torch.nn.functional.gelu(s.root(h) + torch.zeros_like(h).index_add(0, ei[1], m)))
            if kind == 'attn':
                return s.norm(h + torch.nn.functional.gelu(s.conv(h, ei, s.enc(b, rel))))
            return s.norm(h + torch.nn.functional.gelu(s.conv(h, ei)))

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.struct = nn.Sequential(nn.Linear(53, H), nn.LayerNorm(H), nn.GELU())     # same order as TF01/FC01
            s.head = nn.Sequential(nn.Linear(2 * H + 4, H), nn.GELU(), nn.Linear(H, 1))
            s.node = nn.Sequential(nn.Linear(787, H), nn.LayerNorm(H), nn.GELU()); s.subp = nn.Linear(32, H, bias=False)
            s.layers = nn.ModuleList([] if kind == 'nodes' else [Layer() for _ in range(LAYERS)])
            s.jk = nn.Linear(H * (len(s.layers) + 1), H)
            s.att = nn.Sequential(nn.Linear(H, H), nn.Tanh(), nn.Linear(H, 1))
            s.read = nn.Sequential(nn.Linear(4 * H, H), nn.GELU())

        def encode(s, b):
            x, src, g, n = b['x'], b['src'], b['gid'], b['n']
            oh = torch.zeros(len(x), 4); oh[torch.arange(len(x)), torch.where(src < 0, 3, src)] = 1
            sub = torch.nn.functional.one_hot(b['sub'], 32).float(); sub[:, 0] = 0
            h = s.node(torch.cat([x, oh], 1)) + s.subp(sub); hs = [h]
            if len(s.layers):
                ei = torch.cat([b['ei'], b['ei'].flip(0)], 1); rel = torch.cat([b['et'], b['et'] + 23], 0)
                for L in s.layers: h = L(h, ei, rel, b); hs.append(h)
            z = s.jk(torch.cat(hs, 1))
            parts = []
            for k in (0, 1, 2):                                                       # gated attention per (graph, source)
                m = src == k; zk, gk = z[m], g[m]
                if len(zk) == 0: parts.append(torch.zeros(n, H)); continue
                w = pyg_softmax(s.att(zk).squeeze(1), gk, num_nodes=n)          # softmax within each graph's source group
                parts.append(torch.zeros(n, H).index_add(0, gk, w[:, None] * zk))
            doc = x[:, 0] == 1; cnt = torch.zeros(n).index_add(0, g[doc], torch.ones(int(doc.sum())))
            parts.append(torch.zeros(n, H).index_add(0, g[doc], z[doc]) / cnt.clamp(min=1)[:, None])
            return s.read(torch.cat(parts, 1))

        def forward(s, b, struct, mask):
            return torch.sigmoid(s.head(torch.cat([s.encode(b), s.struct(struct), mask], 1))).squeeze(1)
    return Net()


def fit(T, D, view, arm, fold, seed, max_epochs=100, families=True, task='reg'):
    """TF01's fit() loop unchanged (same RNG, permutation, batch 8, AdamW, patience 15, earliest strictly best RMSE),
    plus: the best state is kept, and the assessment role is re-predicted with edge families removed (diagnostics).
    task='cls' (T2, REPORT 3c): unweighted BCE on 1[y >= 0.1], selection by selection-role log loss; 'reg' is unchanged.
    Fusion baselines (REPORT 3d): arm 'tabular' = the pooled model with its text input zeroed (tabular + source mask only);
    arm '<a>_notab' = arm <a> with the 53 tabular inputs zeroed (text + source mask only). Zero inputs make those branches
    constant, which the head bias absorbs; the other arms are unchanged."""
    import torch, random
    torch.set_num_threads(2)
    ids = json.load(open(f'{T.PREP}/fold_{fold}/ids.json')); y = json.load(open(f'{T.PREP}/fold_{fold}/labels.json'))
    z = np.load(f'{T.PREP}/fold_{fold}/predictors.npz')
    S = {r: torch.tensor(z[f'{r}_structured'], dtype=torch.float32) for r in ids}
    M = {r: torch.tensor(z[f'{r}_{view}_mask'], dtype=torch.float32) for r in ids}
    Y = {r: np.asarray(y[r], float) for r in ids}
    notab = arm.endswith('_notab'); base = 'pooled' if arm == 'tabular' else arm[:-len('_notab')] if notab else arm
    if notab: S = {r: torch.zeros_like(v) for r, v in S.items()}                    # text only: tabular inputs removed
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    net = build(base, D.vocab, T); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)

    def bat(cves):
        bb = D.batch(cves, base)
        if arm == 'tabular': bb['pooled'] = torch.zeros_like(bb['pooled'])          # tabular only: text input removed
        return bb

    def predict(role):
        net.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(ids[role]), 64):
                sl = slice(i, i + 64); out.append(net(bat(ids[role][sl]), S[role][sl], M[role][sl]).numpy())
        return np.concatenate(out).astype(float)

    n = len(ids['optimization']); yy = torch.tensor(Y['optimization'], dtype=torch.float32)
    assert task in ('reg', 'cls'); yc = (yy >= .1).float()
    best, stale, keep, t0, epochs = float('inf'), 0, None, time.time(), 0
    for epoch in range(1, max_epochs + 1):
        epochs = epoch; net.train(); order = np.random.default_rng(seed * 1000003 + fold * 1009 + epoch).permutation(n)
        for i in range(0, n, 8):
            b = order[i:i + 8]; opt.zero_grad(set_to_none=True)
            p = net(bat([ids['optimization'][j] for j in b]), S['optimization'][b], M['optimization'][b])
            if task == 'reg': ((p - yy[b]) ** 2).mean().backward()
            else: torch.nn.functional.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), yc[b]).backward()
            opt.step()
        if task == 'reg': score = float(np.sqrt(np.mean((predict('selection') - Y['selection']) ** 2)))
        else:
            q = np.clip(predict('selection'), 1e-6, 1 - 1e-6); t = Y['selection'] >= .1
            score = float(-np.mean(t * np.log(q) + (1 - t) * np.log(1 - q)))
        if score < best: best, stale, keep = score, 0, (epoch, predict('assessment'), copy.deepcopy(net.state_dict()))
        else:
            stale += 1
            if stale >= 15: break
    out = dict(view=view, arm=arm, fold=fold, seed=seed, task=task, epoch=keep[0], epochs_run=epochs, seconds=time.time() - t0,
               **{('selection_rmse' if task == 'reg' else 'selection_logloss'): best},
               params=sum(p.numel() for p in net.parameters()), cve=ids['assessment'], actual=Y['assessment'].tolist(), prediction=keep[1].tolist())
    net.load_state_dict(keep[2])
    if base not in ('pooled', 'nodes') and families:                                  # inference-time edge knockout
        alltypes = set(range(23)); ko = {}
        fam = {k: {D.type_of[l] for l in v if l in D.type_of} for k, v in FAMILIES.items()}
        for name, types in [('all_edges', alltypes)] + list(fam.items()):
            if not types: continue
            if base == 'orig':                                                        # FC01 model: knock out via TF01 batch
                D.knock = None
                saved = D.batch
                def kb(cves, a, _types=types, _saved=saved):
                    bb = _saved(cves, a); keepm = ~torch.isin(bb['et'], torch.tensor(sorted(_types)))
                    bb['ei'], bb['et'], bb['f88'] = bb['ei'][:, keepm], bb['et'][keepm], bb['f88'][keepm]; return bb
                D.batch = kb; ko[name] = predict('assessment').tolist(); D.batch = saved
            else:
                D.knock = types; ko[name] = predict('assessment').tolist(); D.knock = None
        out['knockout'] = ko
    return out, keep[2]
