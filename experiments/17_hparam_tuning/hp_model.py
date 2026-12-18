"""HP01 model and fit: GN01's rgcn / nodes / pooled models and a tabular-only model, with every tuned setting exposed.

With DEFAULT the network, parameter order, initialisation, batching, loss, optimiser and selection are GN01's
(gnn.py 5c63b08d / TF01 train.py), so pooled and nodes reproduce GN01 fits exactly (checked in test_hp.py).
The tabular arm here has no text branch: head([tabular, source mask]); GN01's 'tabular' zeroed the pooled text input.

Settings (cfg keys):
  layers    R-GCN layers (rgcn)                 width     hidden size everywhere (node, text, tabular, head)
  readout   attn | mean | sum | meanmax         jk        jumping-knowledge combination of all layer states
  bases     R-GCN basis matrices                dropout   on node states, layer updates, graph/text/tabular vectors, head
  batch     training batch size                 lr, wd    AdamW learning rate and weight decay
  schedule  constant | cosine | plateau         clip      gradient max-norm (0 = none)
  loss      mse | huber | logit_mse             delta     Huber threshold (loss = huber)
Selection is always RMSE on the probability scale over the selection role (earliest strictly best, patience 15).
In tuning mode (predict_assessment=False) the assessment role is never batched, predicted or kept.

FIX 2026-12-13 ~20:30 CET: the dropout module lived only in a closure, so net.eval() never reached it and every
configuration with dropout > 0 kept dropping units while predicting the selection and assessment roles. build() now
registers it on the network. The first HP01 run (b4fc78f6) is superseded (superseded_dropout_bug/). dropout = 0, the
GN01 default, was never affected.
With predict_assessment the result also holds the best epoch's selection predictions, the selection criterion and the
'high' (>= 0.1) decision cut-offs fixed on the selection role (thresholds()).
"""
import copy, json, random, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'experiments/06_tpg_fixed')); sys.path.insert(0, str(ROOT / 'experiments/14_gnn_redesign'))
PREP = str(ROOT / 'EPSS_TPG/05_results/08_fresh_studies/13_within_version_pooled_v1/01_reddit/v2/full/prepared/main')
DATA, TOPICS = ROOT / 'experiments/12_full_rebuild/data', ROOT / 'experiments/14_gnn_redesign/topics/v5'
ARMS = ('rgcn', 'nodes', 'pooled', 'tabular')
R, NT = 46, 23
DEFAULT = dict(layers=3, width=32, readout='attn', jk=True, bases=4, dropout=0.0, batch=8, lr=1e-3, wd=1e-4,
               schedule='constant', clip=0.0, loss='mse', delta=0.05)


def load_data(view='D'):
    import train as T, gnn as G
    T.PREP = PREP
    return T, G.make_data(T, str(DATA), str(TOPICS))(view)


def thresholds(p, y, task):
    """Decision cut-offs for 'high' (EPSS >= 0.1), fixed on the SELECTION role from the best checkpoint's predictions.
    f1_max   the cut-off with the highest selection F1 (ties -> the highest cut-off, i.e. fewest CVEs flagged)
    top5     flags the top 5% of selection CVEs (the 5% review budget of the hits@top-5% metric)
    label    reg only: predicted EPSS >= 0.1, the task's own definition (nothing is fitted)
    Each entry: cut-off and the selection counts at it. Assessment metrics at these cut-offs are computed later."""
    p = np.asarray(p, float); t = np.asarray(y, float) >= .1; P = int(t.sum()); n = len(p)

    def at(c, rule):
        f = p >= c; tp = int((f & t).sum()); k = int(f.sum())
        pr = tp / k if k else 0.; rc = tp / P if P else 0.
        return dict(rule=rule, cutoff=float(c), flagged=k, true_pos=tp, precision=pr, recall=rc, f1=2 * pr * rc / (pr + rc) if pr + rc else 0.)
    o = np.argsort(-p, kind='stable'); ps = p[o]; tp = np.cumsum(t[o]); k = np.arange(1, n + 1)
    last = np.r_[ps[1:] != ps[:-1], True]                                        # cut only between distinct values
    f1 = np.where(last, 2 * tp / (k + P), -1.)
    out = dict(selection_n=n, selection_high=P,
               f1_max=at(ps[int(np.argmax(f1))], 'max selection F1'),
               top5=at(ps[int(np.ceil(.05 * n)) - 1], 'top 5% of selection'))
    if task == 'reg': out['label'] = at(.1, 'predicted EPSS >= 0.1')
    return out


def build(arm, cfg, vocab, T):
    import torch
    from torch import nn
    from torch_geometric.utils import softmax as pyg_softmax, scatter
    W, p = cfg['width'], cfg['dropout']
    drop = (lambda t: t) if p == 0 else nn.Dropout(p)          # p = 0: no module call, no RNG use (GN01 identity)

    def rel_mean_weight(dst, rel):
        key = dst * R + rel; _, inv, cnt = torch.unique(key, return_inverse=True, return_counts=True)
        return 1.0 / cnt[inv].float()

    class RGCN(nn.Module):
        def __init__(s):
            super().__init__()
            s.basis = nn.Parameter(torch.empty(cfg['bases'], W, W)); s.comp = nn.Parameter(torch.empty(R, cfg['bases'])); s.root = nn.Linear(W, W)
            nn.init.xavier_uniform_(s.basis); nn.init.xavier_uniform_(s.comp)
            s.norm = nn.LayerNorm(W)

        def forward(s, h, ei, rel):
            hb = torch.einsum('nh,bhk->nbk', h, s.basis)
            m = torch.einsum('ebk,eb->ek', hb[ei[0]], s.comp[rel]) * rel_mean_weight(ei[1], rel)[:, None]
            return s.norm(h + drop(torch.nn.functional.gelu(s.root(h) + torch.zeros_like(h).index_add(0, ei[1], m))))

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.struct = nn.Sequential(nn.Linear(53, W), nn.LayerNorm(W), nn.GELU())
            text = 0 if arm == 'tabular' else W
            s.head = nn.Sequential(nn.Linear(text + W + 4, W), nn.GELU(), nn.Linear(W, 1))
            if arm == 'pooled':
                s.text = nn.Sequential(nn.Linear(768, W), nn.LayerNorm(W), nn.GELU())
            if arm in ('rgcn', 'nodes'):
                s.node = nn.Sequential(nn.Linear(787, W), nn.LayerNorm(W), nn.GELU()); s.subp = nn.Linear(32, W, bias=False)
                s.layers = nn.ModuleList([RGCN() for _ in range(cfg['layers'])] if arm == 'rgcn' else [])
                if cfg['jk']: s.jk = nn.Linear(W * (len(s.layers) + 1), W)
                if cfg['readout'] == 'attn': s.att = nn.Sequential(nn.Linear(W, W), nn.Tanh(), nn.Linear(W, 1))
                per = 2 if cfg['readout'] == 'meanmax' else 1
                s.read = nn.Sequential(nn.Linear((3 * per + 1) * W, W), nn.GELU())

        def encode(s, b):
            if arm == 'pooled': return s.text(b['pooled'])
            x, src, g, n = b['x'], b['src'], b['gid'], b['n']
            oh = torch.zeros(len(x), 4); oh[torch.arange(len(x)), torch.where(src < 0, 3, src)] = 1
            sub = torch.nn.functional.one_hot(b['sub'], 32).float(); sub[:, 0] = 0
            h = drop(s.node(torch.cat([x, oh], 1)) + s.subp(sub)); hs = [h]
            if len(s.layers):
                ei = torch.cat([b['ei'], b['ei'].flip(0)], 1); rel = torch.cat([b['et'], b['et'] + NT], 0)
                for L in s.layers: h = L(h, ei, rel); hs.append(h)
            z = s.jk(torch.cat(hs, 1)) if cfg['jk'] else hs[-1]
            parts = []
            for k in (0, 1, 2):                                                    # per source: D, M, U
                m = src == k; zk, gk = z[m], g[m]
                if cfg['readout'] == 'attn':
                    if len(zk) == 0: parts.append(torch.zeros(n, W)); continue
                    w = pyg_softmax(s.att(zk).squeeze(1), gk, num_nodes=n)
                    parts.append(torch.zeros(n, W).index_add(0, gk, w[:, None] * zk))
                else:
                    tot = torch.zeros(n, W).index_add(0, gk, zk)
                    if cfg['readout'] == 'sum': parts.append(tot); continue
                    cnt = torch.zeros(n).index_add(0, gk, torch.ones(len(gk))).clamp(min=1)[:, None]
                    parts.append(tot / cnt)
                    if cfg['readout'] == 'meanmax':
                        parts.append(scatter(zk, gk, dim=0, dim_size=n, reduce='max') if len(zk) else torch.zeros(n, W))
            doc = x[:, 0] == 1; cnt = torch.zeros(n).index_add(0, g[doc], torch.ones(int(doc.sum())))
            parts.append(torch.zeros(n, W).index_add(0, g[doc], z[doc]) / cnt.clamp(min=1)[:, None])
            return s.read(torch.cat(parts, 1))

        def forward(s, b, struct, mask):                                           # returns logits
            parts = ([] if arm == 'tabular' else [drop(s.encode(b))]) + [drop(s.struct(struct)), mask]
            h = s.head[1](s.head[0](torch.cat(parts, 1)))
            return s.head[2](drop(h)).squeeze(1)
    net = Net()
    if p: net.dropout = drop          # FIX 2026-12-13: registered, so net.eval() switches it off (no params: state_dict unchanged)
    return net


def fit(T, D, arm, cfg, fold, seed, max_epochs=100, predict_assessment=False, report=None, keep_state=False, view='D'):
    """Train on the optimization role, select on the selection role. report(epoch, best_so_far) may raise to prune."""
    import torch
    torch.set_num_threads(2)
    cfg = {**DEFAULT, **cfg}
    ids = json.load(open(f'{PREP}/fold_{fold}/ids.json')); y = json.load(open(f'{PREP}/fold_{fold}/labels.json'))
    z = np.load(f'{PREP}/fold_{fold}/predictors.npz')
    roles = ['optimization', 'selection'] + (['assessment'] if predict_assessment else [])
    ids = {r: ids[r] for r in roles}                                                # assessment dropped when tuning
    S = {r: torch.tensor(z[f'{r}_structured'], dtype=torch.float32) for r in roles}
    M = {r: torch.tensor(z[f'{r}_{view}_mask'], dtype=torch.float32) for r in roles}
    Y = {r: np.asarray(y[r], float) for r in roles}
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    net = build(arm, cfg, D.vocab, T); opt = torch.optim.AdamW(net.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])
    sch = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs) if cfg['schedule'] == 'cosine' else
           torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=4) if cfg['schedule'] == 'plateau' else None)
    bat = (lambda cves: None) if arm == 'tabular' else (lambda cves: D.batch(cves, 'pooled' if arm == 'pooled' else 'rgcn'))

    def predict(role):
        net.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(ids[role]), 64):
                sl = slice(i, i + 64); out.append(torch.sigmoid(net(bat(ids[role][sl]), S[role][sl], M[role][sl])).numpy())
        return np.concatenate(out).astype(float)

    n = len(ids['optimization']); yy = torch.tensor(Y['optimization'], dtype=torch.float32)
    ylogit = torch.logit(yy.clamp(1e-5, 1 - 1e-5))
    best, stale, keep, t0, epochs, bs = float('inf'), 0, None, time.time(), 0, int(cfg['batch'])
    for epoch in range(1, max_epochs + 1):
        epochs = epoch; net.train(); order = np.random.default_rng(seed * 1000003 + fold * 1009 + epoch).permutation(n)
        for i in range(0, n, bs):
            b = order[i:i + bs]; opt.zero_grad(set_to_none=True)
            q = net(bat([ids['optimization'][j] for j in b]), S['optimization'][b], M['optimization'][b])
            if cfg['loss'] == 'mse': loss = ((torch.sigmoid(q) - yy[b]) ** 2).mean()
            elif cfg['loss'] == 'huber': loss = torch.nn.functional.huber_loss(torch.sigmoid(q), yy[b], delta=cfg['delta'])
            else: loss = ((q - ylogit[b]) ** 2).mean()
            loss.backward()
            if cfg['clip'] > 0: torch.nn.utils.clip_grad_norm_(net.parameters(), cfg['clip'])
            opt.step()
        score = float(np.sqrt(np.mean((predict('selection') - Y['selection']) ** 2)))
        if not np.isfinite(score): score = float('inf')
        if cfg['schedule'] == 'cosine': sch.step()
        elif cfg['schedule'] == 'plateau': sch.step(score)
        if score < best:
            best, stale = score, 0
            keep = (epoch, predict('assessment') if predict_assessment else None, copy.deepcopy(net.state_dict()) if keep_state else None,
                    predict('selection') if predict_assessment else None)
        else:
            stale += 1
        if report is not None: report(epoch, best)
        if stale >= 15: break
    out = dict(arm=arm, cfg=cfg, fold=fold, seed=seed, view=view, epoch=keep[0] if keep else None, epochs_run=epochs,
               selection_rmse=best, seconds=time.time() - t0, params=sum(p.numel() for p in net.parameters()))
    if predict_assessment:
        out.update(cve=ids['assessment'], actual=Y['assessment'].tolist(), prediction=keep[1].tolist(),
                   selection_criterion='lowest selection-role RMSE, earliest strictly best epoch, patience 15, max %d epochs' % max_epochs,
                   selection_cve=ids['selection'], selection_prediction=keep[3].tolist(), thresholds=thresholds(keep[3], Y['selection'], 'reg'))
    return out, (keep[2] if keep else None)
