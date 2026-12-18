"""DF04 model and fit: DF03's residual daily forecast on the official RD02 roles, with the test scored in the same run
(the test split is never used for any choice).

Unchanged from DF03 (forecast_h.py): the network (forecast_h.build: residual head on logit(persistence), last layer zero, so
epoch 0 = persistence), arms (history, pooled_notab, rgcn_notab, tabular, pooled, rgcn), each arm's best setting
(forecast_h.BEST: HP01 choice; history = DF02 settings), masked MSE over observed (CVE, day) cells, the version-stable rule
(train/selection CVEs without an EPSS model-version change on days 1..Z), selection = lowest selection-role RMSE with
epoch 0 a candidate (earliest strictly best, patience 15, at most 100 epochs), deterministic algorithms, 2 threads.
Changed: roles = official RD02 train (fit) / validation (selection) / test (predicted from the chosen checkpoint at the
end of the run, every test CVE, version-changing ones included; the evaluator reports them apart); climatology = per-day
mean of version-stable train CVEs; text = view D graphs of KV01's pack (same FR01 v5ad builder, all RD02 CVEs;
edge-label vocabularies counted on train objects); structured = the production 53 columns (state fitted on RD02 train,
KV01 data/structured.npz, links kept as in DF03). fit_t receives test series truncated to days 0..a (no test target is
passed in). Cells: (0, 60), (7, 60), (30, 60), (0, 90), (7, 90), (30, 90).
"""
import copy, hashlib, json, random, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'experiments/19_df03_horizons'))
import forecast_h as FH                                # build, base_logit, BEST, BEST_TAG, ARMS; SM, HM, FC
SM, HM, FC = FH.SM, FH.HM, FH.FC
ARMS, BEST, BEST_TAG = FH.ARMS, FH.BEST, FH.BEST_TAG
KV = ROOT / 'experiments/20_kev_classification'
CELLS = [(0, 60), (7, 60), (30, 60), (0, 90), (7, 90), (30, 90)]
FIXED = dict(FH.FIXED, roles='official RD02: fit train, select validation, test scored alongside',
             climatology='per-day mean of version-stable train CVEs', text_pack='KV01 data/D (FR01 v5ad builder)',
             structured='production 53 columns, state fitted on RD02 train')
CODE = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:8] for p in
        [Path(__file__), Path(FH.__file__), Path(SM.__file__), Path(HM.__file__), Path(FC.__file__), FH.CHOSEN_PATH,
         ROOT / 'experiments/14_gnn_redesign/gnn.py', KV / 'build_kev.py']}


def load_data():
    import train as T, gnn as G
    return T, G.make_data(T, str(KV / 'data'), str(KV / 'topics/v5'))('D')


def load_inputs():
    """Series (all roles), change days, roles, structured 53 columns aligned to the series order."""
    z = np.load(HERE / 'data/series90.npz'); cves = z['cve'].tolist()
    st = np.load(KV / 'data/structured.npz'); pos = {c: i for i, c in enumerate(st['ids'].tolist())}
    X = st['X'][[pos[c] for c in cves]].astype(np.float32)
    return cves, z['role'], z['S'], z['change_day'], X


def roles(R, CD, Z):
    """Row indices per role; train and validation keep version-stable CVEs (no change on days 1..Z); test keeps all."""
    single = ~((CD >= 1) & (CD <= Z))
    return {'train': np.flatnonzero((R == 'train') & single), 'validation': np.flatnonzero((R == 'validation') & single),
            'test': np.flatnonzero(R == 'test')}, single


def fit_t(T, D, arm, a, Z, seed, cfg=None, max_epochs=100, deterministic=True, inputs=None):
    """Returns (meta, test forecast n_test x (Z - a) float32, validation forecast, climatology, checkpoint dict)."""
    import torch
    torch.set_num_threads(2); torch.use_deterministic_algorithms(deterministic)
    cfg = {**HM.DEFAULT, **(BEST[arm] if cfg is None else cfg)}
    cves, R, S, CD, X = load_inputs() if inputs is None else inputs
    rows, single = roles(R, CD, Z)
    Sr = {r: S[rows[r]] for r in rows}
    Sr['test'] = np.where(np.arange(S.shape[1])[None, :] <= a, Sr['test'], np.nan)       # test: days 0..a only
    C = {r: [cves[i] for i in rows[r]] for r in rows}
    Xh = {r: torch.tensor(FC.history_features(Sr[r], a)) for r in rows}
    ST = {r: torch.tensor(X[rows[r]]) for r in rows}
    Y = {r: Sr[r][:, a + 1:Z + 1] for r in ('train', 'validation')}
    clim = np.clip(np.nanmean(Y['train'], 0), 1e-5, 1 - 1e-5)
    B = {r: torch.tensor(FH.base_logit(Sr[r], a, clim)) for r in rows}
    base = ARMS[arm][0]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    net = FH.build(arm, a, Z, D, T, cfg); opt = torch.optim.AdamW(net.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])
    sch = SM._sched(opt, cfg, max_epochs)
    batch = (lambda cs: D.batch(cs, base)) if base is not None else (lambda cs: None)

    def predict(r):
        net.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(C[r]), 64):
                sl = slice(i, i + 64); out.append(net(batch(C[r][sl]), ST[r][sl], Xh[r][sl], B[r][sl]).numpy())
        return np.concatenate(out).astype(np.float64)

    def rmse(p, y):
        m = ~np.isnan(y); return float(np.sqrt(np.mean((p[m] - y[m]) ** 2)))

    n = len(C['train']); yt = torch.tensor(np.nan_to_num(Y['train'], nan=0.0), dtype=torch.float32)
    mt = torch.tensor(~np.isnan(Y['train']), dtype=torch.float32)
    t0 = time.time(); bs = int(cfg['batch'])
    pv = predict('validation'); best = rmse(pv, Y['validation']); stale, epochs = 0, 0                # epoch 0 = persistence
    keep = (0, copy.deepcopy(net.state_dict()), pv); sel0 = best
    for epoch in range(1, max_epochs + 1):
        epochs = epoch; net.train(); order = np.random.default_rng(seed * 1000003 + epoch).permutation(n)
        for i in range(0, n, bs):
            b = order[i:i + bs]; opt.zero_grad(set_to_none=True)
            p = net(batch([C['train'][j] for j in b]), ST['train'][b], Xh['train'][b], B['train'][b])
            (((p - yt[b]) ** 2) * mt[b]).sum().div(mt[b].sum().clamp(min=1)).backward()
            if cfg['clip'] > 0: torch.nn.utils.clip_grad_norm_(net.parameters(), cfg['clip'])
            opt.step()
        pv = predict('validation'); score = rmse(pv, Y['validation'])
        if not np.isfinite(score): score = float('inf')
        if cfg['schedule'] == 'cosine': sch.step()
        elif cfg['schedule'] == 'plateau': sch.step(score)
        if score < best: best, stale, keep = score, 0, (epoch, copy.deepcopy(net.state_dict()), pv)
        else:
            stale += 1
            if stale >= FIXED['patience']: break
    net.load_state_dict(keep[1]); pt = predict('test')                                     # scored alongside
    assert np.allclose(predict('validation'), keep[2], atol=1e-7), 'reloaded checkpoint does not reproduce validation'
    crit = (f'lowest validation RMSE over observed (CVE, day) cells, days {a + 1}-{Z}, version-stable validation CVEs; '
            f'earliest strictly best epoch; epoch 0 (= persistence) counts; patience {FIXED["patience"]}, max {max_epochs} epochs')
    name = f'{arm}_a{a}_h{Z}_s{seed}'
    meta = dict(name=name, arm=arm, anchor=a, horizon=Z, seed=seed, cfg=cfg, cfg_source=BEST_TAG[arm], epoch=keep[0], epochs_run=epochs,
                selection_rmse=best, selection_rmse_persistence=sel0, selection_criterion=crit, seconds=time.time() - t0,
                params=sum(p.numel() for p in net.parameters()), n_train=n, n_validation=len(C['validation']), n_test=len(C['test']),
                test_cve=C['test'], validation_cve=C['validation'], deterministic=deterministic, code=CODE)
    ckpt = dict(state_dict=keep[1], name=name, arm=arm, anchor=a, horizon=Z, seed=seed, cfg=cfg, cfg_source=BEST_TAG[arm],
                fixed=dict(FIXED, deterministic=deterministic, max_epochs=max_epochs), arm_inputs=dict(text=ARMS[arm][0], tabular=ARMS[arm][1]),
                epoch=keep[0], epochs_run=epochs, selection_criterion=crit, selection_metric='rmse', selection_score=best,
                selection_score_persistence=sel0, selection_cve=C['validation'], selection_prediction=torch.tensor(keep[2], dtype=torch.float32),
                climatology=torch.tensor(clim, dtype=torch.float32), thresholds=None,
                thresholds_note='forecast task: no decision cut-off is fitted', test_note='test forecasts are in the .npz next to this file',
                params=meta['params'], code=CODE)
    return meta, pt.astype(np.float32), keep[2].astype(np.float32), clim.astype(np.float32), ckpt
