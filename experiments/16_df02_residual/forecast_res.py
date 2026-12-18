"""DF02 model and fit: DF01 with a residual head that starts exactly at persistence.

forecast_d = sigmoid(logit(base_d) + delta_d(x)),  d = a+1..60
  base_d  = the last EPSS value observed on days 0..a (DF01 `persistence`), or the per-day optimization-role mean
            (climatology) when none was observed; clipped to [1e-5, 1 - 1e-5] before the logit.
  delta   = the DF01 head (Linear -> GELU -> Linear(2H, K)) with its LAST layer's weight and bias set to zero, so every
            arm's forecast before training equals persistence.
Everything else is DF01 (forecast.py 8a27c544): arms, encoders, inputs (days 0..a only), version-stable training and
selection CVEs, masked MSE, AdamW 1e-3 / 1e-4, batch 8, max 100 epochs, patience 15, the per-epoch permutation rule,
earliest strictly best selection RMSE. One addition: the untrained model (epoch 0 = persistence) is a selection
candidate, so a fit whose training never improves selection RMSE returns persistence (recorded as epoch 0).
"""
import copy, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'experiments/15_daily_forecast'))
import forecast as FC                                  # DF01: data, roles, history features, persistence, arms
H, ARMS, ANCHORS, PREP = FC.H, FC.ARMS, FC.ANCHORS, FC.PREP
EPS = 1e-5


def base_logit(S, a, clim):
    """logit of the persistence forecast (n x (60 - a)); reads days 0..a of S only."""
    p = np.clip(FC.persistence(S, a, np.asarray(clim, dtype=np.float64)), EPS, 1 - EPS)
    return np.log(p / (1 - p)).astype(np.float32)


def build(arm, a, D, T, G):
    import torch
    from torch import nn
    base, tab = ARMS[arm]; K = 60 - a; F = 3 * (a + 1) + 3

    class RNet(nn.Module):
        def __init__(s):
            super().__init__()
            s.base = None
            if base is not None:
                s.base = G.build(base, D.vocab, T); del s.base.head
                if not tab: del s.base.struct
            elif tab: s.struct = nn.Sequential(nn.Linear(53, H), nn.LayerNorm(H), nn.GELU())
            s.hist = nn.Sequential(nn.Linear(F, H), nn.LayerNorm(H), nn.GELU())
            s.head = nn.Sequential(nn.Linear(H * (1 + (base is not None) + tab), 2 * H), nn.GELU(), nn.Linear(2 * H, K))
            with torch.no_grad(): s.head[2].weight.zero_(); s.head[2].bias.zero_()      # start exactly at persistence

        def forward(s, b, struct, hist, blogit):
            parts = [s.hist(hist)]
            if s.base is not None: parts.append(s.base.encode(b))
            if tab: parts.append((s.base.struct if s.base is not None else s.struct)(struct))
            return torch.sigmoid(blogit + s.head(torch.cat(parts, 1)))
    return RNet()


def fit(T, G, D, arm, a, fold, seed, max_epochs=100):
    import torch, random
    torch.set_num_threads(2)
    idx, S, CD = FC.load_series(); R = FC.roles(fold, idx, CD)
    z = np.load(f'{PREP}/fold_{fold}/predictors.npz')
    base = ARMS[arm][0]
    sel = {r: (np.flatnonzero(R[r]['single']) if r != 'assessment' else np.arange(len(R[r]['cve']))) for r in R}
    Sr = {r: S[R[r]['rows'][sel[r]]] for r in R}
    X = {r: torch.tensor(FC.history_features(Sr[r], a)) for r in R}
    ST = {r: torch.tensor(z[f'{r}_structured'][sel[r]], dtype=torch.float32) for r in R}
    Yr = {r: Sr[r][:, a + 1:61] for r in R}
    C = {r: [R[r]['cve'][i] for i in sel[r]] for r in R}
    yo = Yr['optimization']; clim = np.clip(np.nanmean(yo, 0), 1e-5, 1 - 1e-5)
    B = {r: torch.tensor(base_logit(Sr[r], a, clim)) for r in R}
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    net = build(arm, a, D, T, G); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    batch = (lambda cs: D.batch(cs, base)) if base is not None else (lambda cs: None)

    def predict(r):
        net.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(C[r]), 64):
                sl = slice(i, i + 64); out.append(net(batch(C[r][sl]), ST[r][sl], X[r][sl], B[r][sl]).numpy())
        return np.concatenate(out).astype(np.float64)

    def rmse(p, y):
        m = ~np.isnan(y); return float(np.sqrt(np.mean((p[m] - y[m]) ** 2)))

    n = len(C['optimization']); yt = torch.tensor(np.nan_to_num(yo, nan=0.0), dtype=torch.float32); mt = torch.tensor(~np.isnan(yo), dtype=torch.float32)
    t0 = time.time()
    best = rmse(predict('selection'), Yr['selection']); stale, epochs = 0, 0          # epoch 0 = persistence
    keep = (0, predict('assessment'), copy.deepcopy(net.state_dict())); sel0 = best
    for epoch in range(1, max_epochs + 1):
        epochs = epoch; net.train(); order = np.random.default_rng(seed * 1000003 + fold * 1009 + epoch).permutation(n)
        for i in range(0, n, 8):
            b = order[i:i + 8]; opt.zero_grad(set_to_none=True)
            p = net(batch([C['optimization'][j] for j in b]), ST['optimization'][b], X['optimization'][b], B['optimization'][b])
            (((p - yt[b]) ** 2) * mt[b]).sum().div(mt[b].sum().clamp(min=1)).backward(); opt.step()
        score = rmse(predict('selection'), Yr['selection'])
        if score < best: best, stale, keep = score, 0, (epoch, predict('assessment'), copy.deepcopy(net.state_dict()))
        else:
            stale += 1
            if stale >= 15: break
    meta = dict(arm=arm, anchor=a, fold=fold, seed=seed, epoch=keep[0], epochs_run=epochs, selection_rmse=best,
                selection_rmse_persistence=sel0, seconds=time.time() - t0, params=sum(p.numel() for p in net.parameters()),
                cve=C['assessment'], single=R['assessment']['single'].tolist(), n_optimization=n, n_selection=len(C['selection']))
    return meta, keep[1].astype(np.float32), clim.astype(np.float32), keep[2]
