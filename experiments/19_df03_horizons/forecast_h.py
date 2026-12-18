"""DF03 model and fit: the residual daily forecast with a choice of start day and horizon, every model type at its BEST
setting (the HP01 choice, adopted as the default; there is no tuned-versus-default comparison).

Cells (start day a, horizon Z): DF03 trains (30, 60), (0, 90), (7, 90), (30, 90). The evaluator reads (0, 60) and
(7, 60) from HP02-C (the same model with the same best settings, 18_hp_sensitivity/fits/fc_<a>_<arm>_tuned_*) and the
history arm there from DF02. forecast_d = sigmoid(logit(base_d) + delta_d(x)), d = a+1..Z, base = the last EPSS value
observed on days 0..a (climatology = per-day optimization-role mean if none), delta's last layer zero-initialised, so the
untrained model is persistence (epoch 0, a selection candidate).
Settings per arm (BEST): rgcn_notab, rgcn <- HP01 rgcn choice (t0 = the GN01 default); pooled_notab, pooled <- pooled
choice (t4); tabular <- tabular choice (t57); history <- HP01 DEFAULT = DF02's settings (no tuned setting exists for the
history-only arm). The settings apply as in HP02's fit_fc (sens_model.py): width (history, text, tabular branches; head
2 x width), dropout on branch vectors and head, batch, lr, wd, schedule, clip; the text encoder and tabular branch come
from hp_model.build. Loss stays the masked MSE (the Day-60 'loss' setting does not apply to the forecast).
Changes from HP02's fit_fc: horizon Z (K = Z - a outputs; series90.npz, whose days 0-60 equal DF01's series exactly);
version-stable = no EPSS change on days 1..Z; torch.use_deterministic_algorithms(True) (GN01 rgcn backward is not
bit-reproducible otherwise); one checkpoint dict (weights + settings + selection criterion; no cut-off for a forecast).
"""
import copy, hashlib, json, random, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'experiments/18_hp_sensitivity'))
import sens_model as SM                               # HP02: build_fc / fit_fc with the best settings, _sched
HM, FR = SM.HM, SM.FR                                 # HP01 networks and DEFAULT; DF02 base_logit rule
FC = FR.FC                                            # DF01: arms, history features, persistence, PREP
ARMS, PREP, EPS = FC.ARMS, FC.PREP, FR.EPS            # history, pooled_notab, rgcn_notab, tabular, pooled, rgcn
CELLS = [(30, 60), (0, 90), (7, 90), (30, 90)]        # trained here
REUSED_CELLS = [(0, 60), (7, 60)]                     # HP02-C fits (+ DF02 history), read by the evaluator
CHOSEN_PATH = ROOT / 'experiments/17_hparam_tuning/report/chosen.json'
CHOSEN = json.load(open(CHOSEN_PATH))
SOURCE = {'history': None, 'rgcn_notab': 'rgcn', 'rgcn': 'rgcn', 'pooled_notab': 'pooled', 'pooled': 'pooled', 'tabular': 'tabular'}
BEST = {arm: ({} if src is None else dict(CHOSEN[src]['chosen']['cfg'])) for arm, src in SOURCE.items()}
BEST_TAG = {arm: ('DEFAULT (no tuned setting for history-only)' if src is None else f"HP01 {src} {CHOSEN[src]['chosen']['tag']}")
            for arm, src in SOURCE.items()}
FIXED = dict(design='residual head (starts at persistence)', max_epochs=100, patience=15, threads=2, deterministic=True,
             loss='masked MSE over observed (CVE, day) cells', text_view='D (v5ad)')
CODE = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:8] for p in
        [Path(__file__), Path(SM.__file__), Path(HM.__file__), Path(FR.__file__), Path(FC.__file__), CHOSEN_PATH,
         ROOT / 'experiments/14_gnn_redesign/gnn.py']}


def load_series():
    z = np.load(HERE / 'data/series90.npz'); cves = list(z['cve'])
    return {c: i for i, c in enumerate(cves)}, z['S'], z['change_day']


def roles(fold, idx, CD, Z):
    """Fold roles; 'single' marks CVEs whose EPSS model version does not change on days 1..Z."""
    ids = json.load(open(f'{PREP}/fold_{fold}/ids.json'))
    out = {}
    for r, cs in ids.items():
        rows = np.array([idx[c] for c in cs]); ch = CD[rows]
        out[r] = dict(cve=cs, rows=rows, single=~((ch >= 1) & (ch <= Z)))
    return out


def base_logit(S, a, clim):
    """logit of the persistence forecast (n x len(clim)); reads days 0..a of S only (FC.persistence)."""
    p = np.clip(FC.persistence(S, a, np.asarray(clim, dtype=np.float64)), EPS, 1 - EPS)
    return np.log(p / (1 - p)).astype(np.float32)


def build(arm, a, Z, D, T, cfg):
    """sens_model.build_fc with K = Z - a outputs and the history-only arm (base None, no tabular branch)."""
    import torch
    from torch import nn
    cfg = {**HM.DEFAULT, **cfg}
    base, tab = ARMS[arm]; K = Z - a; F = 3 * (a + 1) + 3; W, p = cfg['width'], cfg['dropout']
    drop = (lambda t: t) if p == 0 else nn.Dropout(p)

    class RNet(nn.Module):
        def __init__(s):
            super().__init__()
            s.base = None
            if base is not None:
                s.base = HM.build(base, cfg, D.vocab, T); del s.base.head              # same creation order as DF02 / HP02
                if not tab: del s.base.struct
            elif tab: s.struct = nn.Sequential(nn.Linear(53, W), nn.LayerNorm(W), nn.GELU())
            s.hist = nn.Sequential(nn.Linear(F, W), nn.LayerNorm(W), nn.GELU())
            s.head = nn.Sequential(nn.Linear(W * (1 + (base is not None) + tab), 2 * W), nn.GELU(), nn.Linear(2 * W, K))
            with torch.no_grad(): s.head[2].weight.zero_(); s.head[2].bias.zero_()      # start exactly at persistence

        def forward(s, b, struct, hist, blogit):
            parts = [drop(s.hist(hist))]
            if s.base is not None: parts.append(drop(s.base.encode(b)))
            if tab: parts.append(drop((s.base.struct if s.base is not None else s.struct)(struct)))
            h = s.head[1](s.head[0](torch.cat(parts, 1)))
            return torch.sigmoid(blogit + s.head[2](drop(h)))
    net = RNet()
    if p: net.dropout = drop                          # registered, so net.eval() switches it off
    return net


def fit(T, D, arm, a, Z, fold, seed, cfg=None, max_epochs=100, deterministic=True):
    """Returns (meta, assessment forecast n x (Z - a) float32, climatology, checkpoint dict). cfg=None -> BEST[arm]."""
    import torch
    torch.set_num_threads(2); torch.use_deterministic_algorithms(deterministic)
    cfg = {**HM.DEFAULT, **(BEST[arm] if cfg is None else cfg)}
    idx, S, CD = load_series(); R = roles(fold, idx, CD, Z)
    z = np.load(f'{PREP}/fold_{fold}/predictors.npz')
    base = ARMS[arm][0]
    sel = {r: (np.flatnonzero(R[r]['single']) if r != 'assessment' else np.arange(len(R[r]['cve']))) for r in R}
    Sr = {r: S[R[r]['rows'][sel[r]]] for r in R}
    X = {r: torch.tensor(FC.history_features(Sr[r], a)) for r in R}
    ST = {r: torch.tensor(z[f'{r}_structured'][sel[r]], dtype=torch.float32) for r in R}
    Yr = {r: Sr[r][:, a + 1:Z + 1] for r in R}
    C = {r: [R[r]['cve'][i] for i in sel[r]] for r in R}
    yo = Yr['optimization']; clim = np.clip(np.nanmean(yo, 0), 1e-5, 1 - 1e-5)
    B = {r: torch.tensor(base_logit(Sr[r], a, clim)) for r in R}
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    net = build(arm, a, Z, D, T, cfg); opt = torch.optim.AdamW(net.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])
    sch = SM._sched(opt, cfg, max_epochs)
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
    ps = predict('selection'); best = rmse(ps, Yr['selection']); stale, epochs = 0, 0          # epoch 0 = persistence
    keep = (0, predict('assessment'), copy.deepcopy(net.state_dict()), ps); sel0 = best
    for epoch in range(1, max_epochs + 1):
        epochs = epoch; net.train(); order = np.random.default_rng(seed * 1000003 + fold * 1009 + epoch).permutation(n)
        for i in range(0, n, bs):
            b = order[i:i + bs]; opt.zero_grad(set_to_none=True)
            p = net(batch([C['optimization'][j] for j in b]), ST['optimization'][b], X['optimization'][b], B['optimization'][b])
            (((p - yt[b]) ** 2) * mt[b]).sum().div(mt[b].sum().clamp(min=1)).backward()
            if cfg['clip'] > 0: torch.nn.utils.clip_grad_norm_(net.parameters(), cfg['clip'])
            opt.step()
        ps = predict('selection'); score = rmse(ps, Yr['selection'])
        if not np.isfinite(score): score = float('inf')
        if cfg['schedule'] == 'cosine': sch.step()
        elif cfg['schedule'] == 'plateau': sch.step(score)
        if score < best: best, stale, keep = score, 0, (epoch, predict('assessment'), copy.deepcopy(net.state_dict()), ps)
        else:
            stale += 1
            if stale >= FIXED['patience']: break
    crit = (f'lowest selection-role RMSE over observed (CVE, day) cells, days {a + 1}-{Z}; earliest strictly best epoch; '
            f'epoch 0 (= persistence) counts; patience {FIXED["patience"]}, max {max_epochs} epochs')
    meta = dict(arm=arm, anchor=a, horizon=Z, fold=fold, seed=seed, cfg=cfg, cfg_source=BEST_TAG[arm], epoch=keep[0], epochs_run=epochs,
                selection_rmse=best, selection_rmse_persistence=sel0, selection_criterion=crit, seconds=time.time() - t0,
                params=sum(p.numel() for p in net.parameters()), cve=C['assessment'], single=R['assessment']['single'].tolist(),
                n_optimization=n, n_selection=len(C['selection']), deterministic=deterministic, code=CODE)
    ckpt = dict(state_dict=keep[2], name=f'{arm}_a{a}_h{Z}_f{fold}_s{seed}', arm=arm, anchor=a, horizon=Z, fold=fold, seed=seed,
                cfg=cfg, cfg_source=BEST_TAG[arm], fixed=dict(FIXED, deterministic=deterministic, max_epochs=max_epochs),
                arm_inputs=dict(text=ARMS[arm][0], tabular=ARMS[arm][1]), epoch=keep[0], epochs_run=epochs,
                selection_criterion=crit, selection_metric='rmse', selection_score=best, selection_score_persistence=sel0,
                selection_cve=C['selection'], selection_prediction=torch.tensor(keep[3], dtype=torch.float32),
                climatology=torch.tensor(clim, dtype=torch.float32), thresholds=None,
                thresholds_note='forecast task: no decision cut-off is fitted', params=meta['params'], code=CODE)
    return meta, keep[1].astype(np.float32), clim.astype(np.float32), ckpt
