"""DF01 model and fit: daily EPSS forecast from an anchor day a (0 or 7) to every day a+1..60 ("weather-style").

Inputs at the anchor (all arms): the EPSS history of days 0..a only (value, log value, observed flag per day, plus the
last observed value). Arms add (REPORT section 2):
  history        EPSS history only
  pooled_notab   + description text, mean of frozen SecureBERT 2.0 TOKEN vectors (TF01 pooled encoder)
  rgcn_notab     + description text through the TPG with the GN01 rgcn encoder (v5ad graphs, view D)
  tabular        + the 53 tabular columns            (retrospective: CVSS/URL fields are later snapshots)
  pooled, rgcn   + text + tabular                     (retrospective)
Output: sigmoid of K = 60 - a values (days a+1..60). Loss: MSE over observed target days. Training, selection and the
primary evaluation use CVEs whose EPSS model version does not change on days 1-60; assessment predictions are also made
for the version-changing CVEs (reported separately). TF01/GN01 fitting settings: AdamW 1e-3 / 1e-4, batch 8, max 100
epochs, patience 15, earliest strictly best selection RMSE, 2 threads, same per-epoch permutation rule.
"""
import copy, json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'experiments/06_tpg_fixed')); sys.path.insert(0, str(ROOT / 'experiments/14_gnn_redesign'))
PREP = str(ROOT / 'EPSS_TPG/05_results/08_fresh_studies/13_within_version_pooled_v1/01_reddit/v2/full/prepared/main')
H = 32
ARMS = {'history': (None, False), 'pooled_notab': ('pooled', False), 'rgcn_notab': ('rgcn', False),
        'tabular': (None, True), 'pooled': ('pooled', True), 'rgcn': ('rgcn', True)}
ANCHORS = (0, 7)


def history_features(S, a):
    """Model inputs from days 0..a of S (n x 61, NaN = not observed). Nothing after day a is read."""
    h = np.asarray(S)[:, :a + 1]; obs = ~np.isnan(h); v = np.where(obs, h, 0.0)
    lg = np.where(obs, (np.log10(np.clip(v, 1e-5, 1)) + 5) / 5, 0.0)
    last = np.full(len(h), np.nan)
    for d in range(a + 1): last = np.where(obs[:, d], v[:, d], last)
    has = ~np.isnan(last); lastv = np.where(has, last, 0.0); lastlg = np.where(has, (np.log10(np.clip(lastv, 1e-5, 1)) + 5) / 5, 0.0)
    return np.concatenate([obs, v, lg, has[:, None], lastv[:, None], lastlg[:, None]], 1).astype(np.float32)


def persistence(S, a, clim):
    """Last value observed on days 0..a, repeated for days a+1..60; climatology (per-day optimization-role mean) if none."""
    h = np.asarray(S)[:, :a + 1]; last = np.full(len(h), np.nan)
    for d in range(a + 1): last = np.where(~np.isnan(h[:, d]), h[:, d], last)
    return np.where(np.isnan(last)[:, None], clim[None, :], last[:, None])


def load_series():
    z = np.load(HERE / 'data/series.npz'); cves = list(z['cve'])
    return {c: i for i, c in enumerate(cves)}, z['S'], z['change_day']


def roles(fold, idx, CD):
    """Fold roles; 'single' marks CVEs whose EPSS model version does not change on days 1-60."""
    ids = json.load(open(f'{PREP}/fold_{fold}/ids.json'))
    out = {}
    for r, cs in ids.items():
        rows = np.array([idx[c] for c in cs]); ch = CD[rows]
        out[r] = dict(cve=cs, rows=rows, single=~((ch >= 1) & (ch <= 60)))
    return out


def build(arm, a, D, T, G, clim_logit):
    import torch
    from torch import nn
    base, tab = ARMS[arm]; K = 60 - a; F = 3 * (a + 1) + 3

    class FNet(nn.Module):
        def __init__(s):
            super().__init__()
            s.base = None
            if base is not None:
                s.base = G.build(base, D.vocab, T); del s.base.head
                if not tab: del s.base.struct
            elif tab: s.struct = nn.Sequential(nn.Linear(53, H), nn.LayerNorm(H), nn.GELU())
            s.hist = nn.Sequential(nn.Linear(F, H), nn.LayerNorm(H), nn.GELU())
            s.head = nn.Sequential(nn.Linear(H * (1 + (base is not None) + tab), 2 * H), nn.GELU(), nn.Linear(2 * H, K))
            with torch.no_grad(): s.head[2].bias.copy_(torch.as_tensor(clim_logit, dtype=torch.float32))  # start at climatology

        def forward(s, b, struct, hist):
            parts = [s.hist(hist)]
            if s.base is not None: parts.append(s.base.encode(b))
            if tab: parts.append((s.base.struct if s.base is not None else s.struct)(struct))
            return torch.sigmoid(s.head(torch.cat(parts, 1)))
    return FNet()


def fit(T, G, D, arm, a, fold, seed, max_epochs=100):
    import torch, random
    torch.set_num_threads(2)
    idx, S, CD = load_series(); R = roles(fold, idx, CD)
    z = np.load(f'{PREP}/fold_{fold}/predictors.npz')
    base = ARMS[arm][0]
    sel = {r: (np.flatnonzero(R[r]['single']) if r != 'assessment' else np.arange(len(R[r]['cve']))) for r in R}
    X = {r: torch.tensor(history_features(S[R[r]['rows'][sel[r]]], a)) for r in R}
    ST = {r: torch.tensor(z[f'{r}_structured'][sel[r]], dtype=torch.float32) for r in R}
    Yr = {r: S[R[r]['rows'][sel[r]]][:, a + 1:61] for r in R}
    C = {r: [R[r]['cve'][i] for i in sel[r]] for r in R}
    yo = Yr['optimization']; clim = np.clip(np.nanmean(yo, 0), 1e-5, 1 - 1e-5)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    net = build(arm, a, D, T, G, np.log(clim / (1 - clim))); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    batch = (lambda cs: D.batch(cs, base)) if base is not None else (lambda cs: None)

    def predict(r):
        net.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(C[r]), 64):
                sl = slice(i, i + 64); out.append(net(batch(C[r][sl]), ST[r][sl], X[r][sl]).numpy())
        return np.concatenate(out).astype(np.float64)

    def rmse(p, y):
        m = ~np.isnan(y); return float(np.sqrt(np.mean((p[m] - y[m]) ** 2)))

    n = len(C['optimization']); yt = torch.tensor(np.nan_to_num(yo, nan=0.0), dtype=torch.float32); mt = torch.tensor(~np.isnan(yo), dtype=torch.float32)
    best, stale, keep, t0, epochs = float('inf'), 0, None, time.time(), 0
    for epoch in range(1, max_epochs + 1):
        epochs = epoch; net.train(); order = np.random.default_rng(seed * 1000003 + fold * 1009 + epoch).permutation(n)
        for i in range(0, n, 8):
            b = order[i:i + 8]; opt.zero_grad(set_to_none=True)
            p = net(batch([C['optimization'][j] for j in b]), ST['optimization'][b], X['optimization'][b])
            (((p - yt[b]) ** 2) * mt[b]).sum().div(mt[b].sum().clamp(min=1)).backward(); opt.step()
        score = rmse(predict('selection'), Yr['selection'])
        if score < best: best, stale, keep = score, 0, (epoch, predict('assessment'), copy.deepcopy(net.state_dict()))
        else:
            stale += 1
            if stale >= 15: break
    meta = dict(arm=arm, anchor=a, fold=fold, seed=seed, epoch=keep[0], epochs_run=epochs, selection_rmse=best, seconds=time.time() - t0,
                params=sum(p.numel() for p in net.parameters()), cve=C['assessment'], single=R['assessment']['single'].tolist(),
                n_optimization=n, n_selection=len(C['selection']))
    return meta, keep[1].astype(np.float32), clim.astype(np.float32), keep[2]
