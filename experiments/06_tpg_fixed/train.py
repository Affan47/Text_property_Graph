"""TF01 step 2: train and compare the original and fixed TPG on the Reddit within-version folds (CT07 / FC01 Run 1 roles).

Arms (each for views D and DM):
  pooled          mean of TOKEN embeddings -> 768->32 (FC01 pooled control)
  orig            FC01 graph model: node 783->32 + subtype projection, 2 typed-edge layers (relation = type embedding +
                  linear of the 88 hashed edge features), messages summed at the receiving node, mean over ALL nodes
  orig_noedges    same node encoding as orig, no message passing, mean over all nodes
  fixed           (1) node input + source one-hot (description / posts / summaries / root);
                  (2) exact edge labels: embeddings of dependency label, role label, discourse label, preposition,
                      relation kind, version operator, polarity, modality, plus the 7 named flags and agent-object flag;
                  (3) every edge also passed in reverse, with its own relation type;
                  (4) per-source readout: separate means over description, post and summary nodes, concatenated
  fixed_noedges   (1) and (4) only, no message passing
Shared: structured 53->32, source flags (4), head 68->32->1, sigmoid; MSE; AdamW lr 1e-3, weight decay 1e-4; batch 8;
max 100 epochs; patience 15; earliest strictly best selection RMSE; seeds 17, 29, 43, 59, 71. Assessment predictions
are taken at the selected epoch. Official validation and test sets are not used. Writes into this folder only.
"""
import json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PREP = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'EPSS_TPG/05_results/08_fresh_studies/13_within_version_pooled_v1/01_reddit/v2/full/prepared/main'))
SEEDS = [17, 29, 43, 59, 71]; FOLDS = [1, 2, 3]; VIEWS = ['D', 'DM']
ARMS = ['pooled', 'orig', 'orig_noedges', 'fixed', 'fixed_noedges']
LABS = ('dep', 'srl', 'rst', 'prep', 'rel', 'vop', 'pol', 'mod')


class Data:
    def __init__(self, view):
        d = f'{HERE}/data/{view}'
        self.idx = json.load(open(f'{d}/index.json'))
        self.obj = {k: i for i, k in enumerate(self.idx['objects'])}
        self.nptr = np.asarray(self.idx['node_ptr']); self.eptr = np.asarray(self.idx['edge_ptr'])
        m = lambda n: np.load(f'{d}/{n}.npy', mmap_mode='r')
        self.x, self.sub, self.tok, self.emb, self.src = m('x'), m('subtype'), m('token'), m('emb'), m('src')
        self.ei, self.et, self.f88 = m('ei'), m('et'), m('f88')
        self.lab = {k: m(f'lab_{k}') for k in LABS}; self.agent = m('lab_agent')
        self.vocab = {k: len(v) + 2 for k, v in self.idx['vocab'].items()}

    def batch(self, cves, arm):
        import torch
        objs = [self.obj[self.idx['cve_to_object'][c]] for c in cves]
        xs, subs, srcs, toks, gids, eis, ets, f88s, labs, flags = [], [], [], [], [], [], [], [], {k: [] for k in LABS}, []
        off = 0
        for g, o in enumerate(objs):
            a, b = self.nptr[o], self.nptr[o + 1]; c, d = self.eptr[o], self.eptr[o + 1]
            n = b - a
            if arm == 'pooled':
                m = np.asarray(self.tok[a:b]) & np.asarray(self.emb[a:b])
                xs.append(np.asarray(self.x[a:b])[m, 13:781].mean(0, keepdims=True) if m.any() else np.zeros((1, 768), np.float32))
                continue
            xs.append(np.asarray(self.x[a:b])); subs.append(np.asarray(self.sub[a:b])); srcs.append(np.asarray(self.src[a:b]))
            gids.append(np.full(n, g));
            if arm in ('orig', 'fixed'):
                eis.append(np.asarray(self.ei[:, c:d]) + off); ets.append(np.asarray(self.et[c:d]))
                if arm == 'orig': f88s.append(np.asarray(self.f88[c:d]))
                else:
                    for k in LABS: labs[k].append(np.asarray(self.lab[k][c:d]))
                    flags.append(np.concatenate([np.asarray(self.f88[c:d, 64:71]), np.asarray(self.agent[c:d])[:, None]], 1))
            off += n
        T = lambda a, dt=None: torch.from_numpy(np.concatenate(a)).to(dt) if dt else torch.from_numpy(np.concatenate(a))
        if arm == 'pooled': return {'pooled': T(xs, torch.float32)}
        out = {'x': T(xs, torch.float32), 'sub': T(subs, torch.long), 'src': T(srcs, torch.long), 'gid': T(gids, torch.long), 'n': len(objs)}
        if arm in ('orig', 'fixed'):
            out['ei'] = torch.from_numpy(np.concatenate(eis, 1)).long(); out['et'] = T(ets, torch.long)
            if arm == 'orig': out['f88'] = T(f88s, torch.float32)
            else:
                out['lab'] = {k: T(labs[k], torch.long) for k in LABS}; out['flags'] = T(flags, torch.float32)
        return out


def build(arm, vocab):
    import torch
    from torch import nn
    H = 32

    class Layer(nn.Module):
        # Each layer owns its relation encoder, as in the project's EdgeTypeGNNLayer.
        def __init__(s):
            super().__init__()
            s.msg = nn.Sequential(nn.Linear(3 * H, H), nn.GELU(), nn.Linear(H, H))
            s.upd = nn.Sequential(nn.Linear(2 * H, H), nn.GELU()); s.norm = nn.LayerNorm(H)
            if arm == 'orig':
                s.etype = nn.Embedding(23, H); s.esem = nn.Linear(88, H, bias=False)
            if arm == 'fixed':
                s.etype = nn.Embedding(46, H)
                s.elab = nn.ModuleDict({k: nn.Embedding(vocab[k] + 1, H) for k in LABS}); s.eflag = nn.Linear(8, H, bias=False)
        def relation(s, b, reverse=False):
            if arm == 'orig': return s.etype(b['et']) + s.esem(b['f88'])
            return s.etype(b['et'] + (23 if reverse else 0)) + sum(s.elab[k](b['lab'][k]) for k in LABS) + s.eflag(b['flags'])
        def forward(s, h, ei, b):
            rel = s.relation(b) if arm == 'orig' else torch.cat([s.relation(b), s.relation(b, True)], 0)
            m = s.msg(torch.cat([h[ei[1]], h[ei[0]], rel], 1))
            agg = torch.zeros_like(h).index_add(0, ei[1], m)
            return s.norm(h + s.upd(torch.cat([h, agg], 1)))

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.struct = nn.Sequential(nn.Linear(53, H), nn.LayerNorm(H), nn.GELU())
            s.head = nn.Sequential(nn.Linear(2 * H + 4, H), nn.GELU(), nn.Linear(H, 1))
            if arm == 'pooled':
                s.text = nn.Sequential(nn.Linear(768, H), nn.LayerNorm(H), nn.GELU()); return
            fixed = arm.startswith('fixed')
            s.node = nn.Sequential(nn.Linear(783 + (4 if fixed else 0), H), nn.LayerNorm(H), nn.GELU())
            s.subp = nn.Linear(32, H, bias=False)
            if arm in ('orig', 'fixed'): s.layers = nn.ModuleList([Layer(), Layer()])
            if fixed: s.read = nn.Sequential(nn.Linear(3 * H, H), nn.GELU())

        def encode(s, b):
            if arm == 'pooled': return s.text(b['pooled'])
            x = b['x']
            if arm.startswith('fixed'):
                src = b['src']; oh = torch.zeros(len(x), 4); oh[torch.arange(len(x)), torch.where(src < 0, 3, src)] = 1; x = torch.cat([x, oh], 1)
            sub = torch.nn.functional.one_hot(b['sub'], 32).float(); sub[:, 0] = 0
            h = s.node(x) + s.subp(sub)
            if arm == 'orig':
                for L in s.layers: h = L(h, b['ei'], b)
            if arm == 'fixed':
                ei = torch.cat([b['ei'], b['ei'].flip(0)], 1)
                for L in s.layers: h = L(h, ei, b)
            g, n = b['gid'], b['n']
            if arm.startswith('orig'):
                tot = torch.zeros(n, H).index_add(0, g, h); cnt = torch.zeros(n).index_add(0, g, torch.ones(len(h)))
                return tot / cnt.clamp(min=1)[:, None]
            parts = []
            for k in (0, 1, 2):
                m = b['src'] == k
                tot = torch.zeros(n, H).index_add(0, g[m], h[m]); cnt = torch.zeros(n).index_add(0, g[m], torch.ones(int(m.sum())))
                parts.append(tot / cnt.clamp(min=1)[:, None])
            return s.read(torch.cat(parts, 1))

        def forward(s, b, struct, mask):
            return torch.sigmoid(s.head(torch.cat([s.encode(b), s.struct(struct), mask], 1))).squeeze(1)
    return Net()


def fit(view, arm, fold, seed, max_epochs=100):
    import torch, random
    torch.set_num_threads(2)
    D = Data(view)
    ids = json.load(open(f'{PREP}/fold_{fold}/ids.json')); y = json.load(open(f'{PREP}/fold_{fold}/labels.json'))
    z = np.load(f'{PREP}/fold_{fold}/predictors.npz')
    S = {r: torch.tensor(z[f'{r}_structured'], dtype=torch.float32) for r in ids}
    M = {r: torch.tensor(z[f'{r}_{view}_mask'], dtype=torch.float32) for r in ids}
    Y = {r: np.asarray(y[r], float) for r in ids}
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    net = build(arm, D.vocab); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)

    def predict(role):
        net.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(ids[role]), 64):
                sl = slice(i, i + 64); out.append(net(D.batch(ids[role][sl], arm), S[role][sl], M[role][sl]).numpy())
        return np.concatenate(out).astype(float)

    n = len(ids['optimization']); yy = torch.tensor(Y['optimization'], dtype=torch.float32)
    best, stale, keep, t0, epochs = float('inf'), 0, None, time.time(), 0
    for epoch in range(1, max_epochs + 1):
        epochs = epoch; net.train(); order = np.random.default_rng(seed * 1000003 + fold * 1009 + epoch).permutation(n)
        for i in range(0, n, 8):
            b = order[i:i + 8]; opt.zero_grad(set_to_none=True)
            p = net(D.batch([ids['optimization'][j] for j in b], arm), S['optimization'][b], M['optimization'][b])
            ((p - yy[b]) ** 2).mean().backward(); opt.step()
        score = float(np.sqrt(np.mean((predict('selection') - Y['selection']) ** 2)))
        if score < best: best, stale, keep = score, 0, (epoch, predict('assessment'))
        else:
            stale += 1
            if stale >= 15: break
    return dict(view=view, arm=arm, fold=fold, seed=seed, epoch=keep[0], epochs_run=epochs, selection_rmse=best, seconds=time.time() - t0,
                params=sum(p.numel() for p in net.parameters()), cve=ids['assessment'], actual=Y['assessment'].tolist(), prediction=keep[1].tolist())


if __name__ == '__main__':
    import pandas as pd
    from joblib import Parallel, delayed
    if len(sys.argv) > 1 and sys.argv[1] == 'smoke':
        for arm in ARMS:
            r = fit('D', arm, 1, 17, max_epochs=1); print(arm, 'params', r['params'], 'one epoch s', round(r['seconds'], 1), flush=True)
        sys.exit()
    jobs = [(v, a, f, s) for v in VIEWS for a in ARMS for f in FOLDS for s in SEEDS]
    os.makedirs(f'{HERE}/fits', exist_ok=True)
    res = Parallel(n_jobs=36, verbose=5)(delayed(fit)(*j) for j in jobs)
    rows = [dict(view=o['view'], arm=o['arm'], fold=o['fold'], seed=o['seed'], cve=c, actual=a, prediction=p)
            for o in res for c, a, p in zip(o['cve'], o['actual'], o['prediction'])]
    pd.DataFrame(rows).to_csv(f'{HERE}/fits/predictions.csv.gz', index=False)
    pd.DataFrame([{k: v for k, v in o.items() if k not in ('cve', 'actual', 'prediction')} for o in res]).to_csv(f'{HERE}/fits/fits.csv', index=False)
    print('fits', len(res))
