"""HP02 sensitivity check: the HP01-tuned baseline configurations (nodes t57, pooled t3, tabular t20) on the other tasks.

fit(...)     Day-60 regression or >= 0.1 classification with hp_model's networks (HP01, b4fc78f6). task='cls' follows
             GN01 T2 exactly: unweighted BCE on 1[y >= 0.1] (probabilities clamped to [1e-6, 1 - 1e-6]), selection by
             selection-role log loss. The tuned 'loss' setting does not apply to classification (always BCE).
fit_fc(...)  DF02 residual daily forecast (forecast_res.py 472dc03b) with the tuned settings: width everywhere (history,
             text, tabular, head 2 x width), dropout on the branch vectors and the head, batch, lr, wd, schedule, clip.
             The text encoder (pooled or rgcn; since 2026-12-13 20:42 also rgcn, so every model type runs with its best
             setting) and tabular branch come from hp_model.build, which creates them in the same order as DF02, so the
             default settings reproduce DF02 (checked in test_sens.py; rgcn: identical initial weights, since rgcn CPU
             training is not bitwise reproducible). Loss stays DF02's masked MSE.
Best checkpoint: the epoch with the lowest selection-role loss (RMSE for regression and forecast, log loss for
classification; earliest strictly best; patience 15). With return_state=True both fits also return its state_dict.
thresholds(...) fixes the 'high' (>= 0.1) decision cut-offs on the selection role from that checkpoint's predictions.
"""
import copy, json, random, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'experiments/17_hparam_tuning')); sys.path.insert(0, str(ROOT / 'experiments/16_df02_residual'))
import hp_model as HM
import forecast_res as FR
FC = FR.FC
PREP = HM.PREP


def _sched(opt, cfg, max_epochs):
    import torch
    return (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs) if cfg['schedule'] == 'cosine' else
            torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=4) if cfg['schedule'] == 'plateau' else None)


thresholds = HM.thresholds                 # defined in hp_model (shared with HP01 final checkpoints)


def fit(T, D, arm, cfg, fold, seed, task='reg', view='D', max_epochs=100, return_state=False):
    """hp_model.fit with predict_assessment=True, plus task='cls' (GN01 T2). Returns GN01-style JSON content, plus the
    best epoch's state_dict when return_state. The JSON also holds the selection predictions and the cut-offs."""
    import torch
    torch.set_num_threads(2)
    cfg = {**HM.DEFAULT, **cfg}
    ids = json.load(open(f'{PREP}/fold_{fold}/ids.json')); y = json.load(open(f'{PREP}/fold_{fold}/labels.json'))
    z = np.load(f'{PREP}/fold_{fold}/predictors.npz')
    S = {r: torch.tensor(z[f'{r}_structured'], dtype=torch.float32) for r in ids}
    M = {r: torch.tensor(z[f'{r}_{view}_mask'], dtype=torch.float32) for r in ids}
    Y = {r: np.asarray(y[r], float) for r in ids}
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    net = HM.build(arm, cfg, D.vocab, T); opt = torch.optim.AdamW(net.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])
    sch = _sched(opt, cfg, max_epochs)
    bat = (lambda cves: None) if arm == 'tabular' else (lambda cves: D.batch(cves, 'pooled' if arm == 'pooled' else 'rgcn'))

    def predict(role):
        net.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(ids[role]), 64):
                sl = slice(i, i + 64); out.append(torch.sigmoid(net(bat(ids[role][sl]), S[role][sl], M[role][sl])).numpy())
        return np.concatenate(out).astype(float)

    n = len(ids['optimization']); yy = torch.tensor(Y['optimization'], dtype=torch.float32); yc = (yy >= .1).float()
    ylogit = torch.logit(yy.clamp(1e-5, 1 - 1e-5))
    best, stale, keep, t0, epochs, bs = float('inf'), 0, None, time.time(), 0, int(cfg['batch'])
    for epoch in range(1, max_epochs + 1):
        epochs = epoch; net.train(); order = np.random.default_rng(seed * 1000003 + fold * 1009 + epoch).permutation(n)
        for i in range(0, n, bs):
            b = order[i:i + bs]; opt.zero_grad(set_to_none=True)
            q = net(bat([ids['optimization'][j] for j in b]), S['optimization'][b], M['optimization'][b])
            if task == 'cls': loss = torch.nn.functional.binary_cross_entropy(torch.sigmoid(q).clamp(1e-6, 1 - 1e-6), yc[b])
            elif cfg['loss'] == 'mse': loss = ((torch.sigmoid(q) - yy[b]) ** 2).mean()
            elif cfg['loss'] == 'huber': loss = torch.nn.functional.huber_loss(torch.sigmoid(q), yy[b], delta=cfg['delta'])
            else: loss = ((q - ylogit[b]) ** 2).mean()
            loss.backward()
            if cfg['clip'] > 0: torch.nn.utils.clip_grad_norm_(net.parameters(), cfg['clip'])
            opt.step()
        if task == 'reg': score = float(np.sqrt(np.mean((predict('selection') - Y['selection']) ** 2)))
        else:
            q_ = np.clip(predict('selection'), 1e-6, 1 - 1e-6); t = Y['selection'] >= .1
            score = float(-np.mean(t * np.log(q_) + (1 - t) * np.log(1 - q_)))
        if not np.isfinite(score): score = float('inf')
        if cfg['schedule'] == 'cosine': sch.step()
        elif cfg['schedule'] == 'plateau': sch.step(score)
        if score < best: best, stale, keep = score, 0, (epoch, predict('assessment'), predict('selection'), copy.deepcopy(net.state_dict()))
        else:
            stale += 1
            if stale >= 15: break
    r = dict(arm=arm, cfg=cfg, view=view, task=task, fold=fold, seed=seed, epoch=keep[0], epochs_run=epochs,
             **{('selection_rmse' if task == 'reg' else 'selection_logloss'): best}, seconds=time.time() - t0,
             params=sum(p.numel() for p in net.parameters()), cve=ids['assessment'], actual=Y['assessment'].tolist(),
             prediction=keep[1].tolist(),
             selection_criterion=('lowest selection-role RMSE' if task == 'reg' else 'lowest selection-role log loss') +
                                 ', earliest strictly best epoch, patience 15, max %d epochs' % max_epochs,
             selection_cve=ids['selection'], selection_prediction=keep[2].tolist(), thresholds=thresholds(keep[2], Y['selection'], task))
    return (r, keep[3]) if return_state else r


FC_ARMS = {'rgcn_notab': ('rgcn', False), 'rgcn': ('rgcn', True), 'pooled_notab': ('pooled', False), 'pooled': ('pooled', True),
           'tabular': (None, True)}


def build_fc(arm, a, D, T, cfg):
    import torch
    from torch import nn
    base, tab = FC_ARMS[arm]; K = 60 - a; F = 3 * (a + 1) + 3; W, p = cfg['width'], cfg['dropout']
    drop = (lambda t: t) if p == 0 else nn.Dropout(p)

    class RNet(nn.Module):
        def __init__(s):
            super().__init__()
            s.base = None
            if base is not None:
                s.base = HM.build(base, cfg, D.vocab, T); del s.base.head              # same creation order as DF02 (GN01 gnn.build)
                if not tab: del s.base.struct
            elif tab: s.struct = nn.Sequential(nn.Linear(53, W), nn.LayerNorm(W), nn.GELU())
            s.hist = nn.Sequential(nn.Linear(F, W), nn.LayerNorm(W), nn.GELU())
            s.head = nn.Sequential(nn.Linear(W * (1 + (base is not None) + tab), 2 * W), nn.GELU(), nn.Linear(2 * W, K))
            with torch.no_grad(): s.head[2].weight.zero_(); s.head[2].bias.zero_()

        def forward(s, b, struct, hist, blogit):
            parts = [drop(s.hist(hist))]
            if s.base is not None: parts.append(drop(s.base.encode(b)))
            if tab: parts.append(drop((s.base.struct if s.base is not None else s.struct)(struct)))
            h = s.head[1](s.head[0](torch.cat(parts, 1)))
            return torch.sigmoid(blogit + s.head[2](drop(h)))
    net = RNet()
    if p: net.dropout = drop          # FIX 2026-12-13: registered, so net.eval() switches it off (see hp_model.py)
    return net


def fit_fc(T, D, arm, a, fold, seed, cfg, max_epochs=100, return_state=False):
    """forecast_res.fit with the tuned settings (DEFAULT reproduces it). With return_state, also the best epoch's
    state_dict (epoch 0 = the untrained network = persistence). No decision cut-off: the output is a forecast."""
    import torch
    torch.set_num_threads(2)
    cfg = {**HM.DEFAULT, **cfg}
    idx, S, CD = FC.load_series(); R = FC.roles(fold, idx, CD)
    z = np.load(f'{PREP}/fold_{fold}/predictors.npz')
    base = FC_ARMS[arm][0]
    sel = {r: (np.flatnonzero(R[r]['single']) if r != 'assessment' else np.arange(len(R[r]['cve']))) for r in R}
    Sr = {r: S[R[r]['rows'][sel[r]]] for r in R}
    X = {r: torch.tensor(FC.history_features(Sr[r], a)) for r in R}
    ST = {r: torch.tensor(z[f'{r}_structured'][sel[r]], dtype=torch.float32) for r in R}
    Yr = {r: Sr[r][:, a + 1:61] for r in R}
    C = {r: [R[r]['cve'][i] for i in sel[r]] for r in R}
    yo = Yr['optimization']; clim = np.clip(np.nanmean(yo, 0), 1e-5, 1 - 1e-5)
    B = {r: torch.tensor(FR.base_logit(Sr[r], a, clim)) for r in R}
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    net = build_fc(arm, a, D, T, cfg); opt = torch.optim.AdamW(net.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])
    sch = _sched(opt, cfg, max_epochs)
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
    t0 = time.time(); bs = int(cfg['batch'])
    best = rmse(predict('selection'), Yr['selection']); stale, epochs = 0, 0
    keep = (0, predict('assessment'), copy.deepcopy(net.state_dict())); sel0 = best
    for epoch in range(1, max_epochs + 1):
        epochs = epoch; net.train(); order = np.random.default_rng(seed * 1000003 + fold * 1009 + epoch).permutation(n)
        for i in range(0, n, bs):
            b = order[i:i + bs]; opt.zero_grad(set_to_none=True)
            p = net(batch([C['optimization'][j] for j in b]), ST['optimization'][b], X['optimization'][b], B['optimization'][b])
            (((p - yt[b]) ** 2) * mt[b]).sum().div(mt[b].sum().clamp(min=1)).backward()
            if cfg['clip'] > 0: torch.nn.utils.clip_grad_norm_(net.parameters(), cfg['clip'])
            opt.step()
        score = rmse(predict('selection'), Yr['selection'])
        if not np.isfinite(score): score = float('inf')
        if cfg['schedule'] == 'cosine': sch.step()
        elif cfg['schedule'] == 'plateau': sch.step(score)
        if score < best: best, stale, keep = score, 0, (epoch, predict('assessment'), copy.deepcopy(net.state_dict()))
        else:
            stale += 1
            if stale >= 15: break
    meta = dict(selection_criterion='lowest selection-role masked RMSE over days a+1..60 (epoch 0 = persistence is a candidate), '
                                    'earliest strictly best, patience 15, max %d epochs' % max_epochs,
                arm=arm, anchor=a, fold=fold, seed=seed, cfg=cfg, epoch=keep[0], epochs_run=epochs, selection_rmse=best,
                selection_rmse_persistence=sel0, seconds=time.time() - t0, params=sum(p.numel() for p in net.parameters()),
                cve=C['assessment'], single=R['assessment']['single'].tolist(), n_optimization=n, n_selection=len(C['selection']))
    out = (meta, keep[1].astype(np.float32), clim.astype(np.float32))
    return out + (keep[2],) if return_state else out
