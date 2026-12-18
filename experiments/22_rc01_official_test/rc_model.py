"""RC01 model and fit: the Day-60 tasks of HP01/HP02 rerun on the official RD02 roles, test scored in the same run
(the test split is never used for any choice).

Tasks (label = Day-60 EPSS, data/labels.npz):
  reg  Day-60 EPSS regression. Loss = the arm's HP01 setting ('mse' | 'huber' | 'logit_mse', as hp_model.fit).
       Checkpoint = lowest validation RMSE (probability scale), earliest strictly best, patience 15, at most 100 epochs
       (HP01 / HP02-A / FC01 rule). 'High' cut-offs (max-F1, top 5%, predicted >= 0.1) fixed on validation.
  cls  >= 0.1 ("high") classification. Unweighted BCE on 1[y60 >= 0.1] (HP02-B / GN01 T2). Checkpoint = highest
       validation F1 at its max-F1 cut-off, ties by lower validation log loss, then the earlier epoch
       (thresholds and epochs chosen for maximum F1, as KV01); decision cut-off = max validation F1.
Arms (kev_model.ARMS; each at its model type's HP01 best setting, the default since 2026-12-14):
  tabular | pooled_notab | nodes_notab | rgcn_notab | pooled | nodes | rgcn; '_notab' zeroes all 53 structured
  columns. Unlike KV01, the 8 reference-link columns are KEPT (as HP01, HP02, FC01 and DF04: the Day-60 EPSS task).
Views: D (description) and DM (KV01's DM: description + Reddit posts dated before publication + 60 days, the earlier pipeline's
  catalogue-cue posts removed). Graphs, packs and TOPIC overlays are KV01's (FR01 v5ad builder, all 29,162 RD02 CVEs).
Roles: fit on TRAIN (24,213), every choice on VALIDATION (972), TEST (3,977) predicted from the chosen checkpoint at the
  end of the run; test labels are never passed to fit(). torch.use_deterministic_algorithms(True), 2 threads.
The training loop is hp_model.fit / sens_model.fit (same batching, shuffling seed * 1000003 + rng_fold * 1009 + epoch,
  optimiser, schedule, clipping, loss); test_rc.py check 3 reproduces HP01 and HP02 fold fits exactly with it.
"""
import copy, hashlib, json, random, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
KV = ROOT / 'experiments/20_kev_classification'
sys.path.insert(0, str(KV))
import kev_model as KM                                 # ARMS, BEST, BEST_TAG, CHOSEN_PATH, VIEW_FOLDER, SM, HM, load_data
SM, HM = KM.SM, KM.HM
ARMS, BEST, BEST_TAG, VIEW_FOLDER = KM.ARMS, KM.BEST, KM.BEST_TAG, KM.VIEW_FOLDER
TASKS = ('reg', 'cls')
PATIENCE = 15
FIXED = dict(label='Day-60 EPSS (RD02); high = EPSS >= 0.1', max_epochs=100, patience=PATIENCE, threads=2, deterministic=True,
             link_columns='kept', views='D; DM = KV01 DM (posts before day 60, catalogue-cue posts removed)',
             fit_role='train', selection_role='validation', scored_alongside='test',
             reg=dict(loss="the arm's HP01 setting", selection='lowest validation RMSE'),
             cls=dict(loss='unweighted BCE on 1[y60 >= 0.1]', selection='highest validation F1 at its max-F1 cut-off; ties: lower validation log loss'))
CODE = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:12] for p in
        (HERE / 'rc_model.py', HERE / 'prepare_rc.py', KV / 'kev_model.py', KV / 'build_kev.py', ROOT / 'experiments/17_hparam_tuning/hp_model.py',
         ROOT / 'experiments/18_hp_sensitivity/sens_model.py', ROOT / 'experiments/14_gnn_redesign/gnn.py', ROOT / 'experiments/06_tpg_fixed/train.py')}


def load_data(view):
    return KM.load_data(view)                          # (train module, KV01 pack of the view with its TOPIC overlay)


def inputs(view, with_test_labels=False):
    """ids per role (KV01 roles.json order), structured 53 columns (links kept), source flags D/M/G/N, Day-60 EPSS
    for train and validation only (unless asked)."""
    roles = json.load(open(KV / 'data/roles.json'))
    lab = np.load(HERE / 'data/labels.npz'); lp = {c: i for i, c in enumerate(lab['cve'].tolist())}
    z = np.load(KV / 'data/structured.npz'); pos = {c: i for i, c in enumerate(z['ids'].tolist())}
    X = z['X'].astype(np.float32)
    idx = json.load(open(KV / f'cache/variants/{VIEW_FOLDER[view]}/index.json'))
    S = {r: X[[pos[c] for c in roles[r]]] for r in roles}
    M = {r: np.asarray([[float(idx[c]['source_mask'][s]) for s in 'DMGN'] for c in roles[r]], np.float32) for r in roles}
    Y = {r: lab['y60'][[lp[c] for c in roles[r]]].astype(float) for r in roles if r != 'test' or with_test_labels}
    return roles, S, M, Y


def logloss(p, t):
    q = np.clip(p, 1e-6, 1 - 1e-6); return float(-np.mean(t * np.log(q) + (1 - t) * np.log(1 - q)))


def fit(T, D, view, arm, task, seed, cfg=None, max_epochs=100, deterministic=True, inputs_=None, rng_fold=0, cls_select='f1'):
    """Returns (meta: JSON-able, ckpt: dict for torch.save). cfg=None -> BEST[arm]. inputs_ = (ids, S, M, Y) with roles
    train / validation / test (test labels absent). rng_fold and cls_select='logloss' exist only for test_rc.py check 3
    (reproducing HP01 / HP02 fold fits)."""
    import torch
    assert task in TASKS and cls_select in ('f1', 'logloss')
    torch.set_num_threads(2); torch.use_deterministic_algorithms(deterministic)
    base, tab = ARMS[arm]; cfg = {**HM.DEFAULT, **(BEST[arm] if cfg is None else cfg)}
    ids, S, M, Y = inputs(view) if inputs_ is None else inputs_
    assert 'test' not in Y, 'fit() must not receive test labels'
    if not tab: S = {r: np.zeros_like(v) for r, v in S.items()}
    S = {r: torch.tensor(v) for r, v in S.items()}; M = {r: torch.tensor(v) for r, v in M.items()}
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    net = HM.build(base, cfg, None if D is None else D.vocab, T)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg['lr'], weight_decay=cfg['wd']); sch = SM._sched(opt, cfg, max_epochs)
    bat = (lambda cves: None) if base == 'tabular' else (lambda cves: D.batch(cves, 'pooled' if base == 'pooled' else 'rgcn'))

    def predict(role):
        net.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(ids[role]), 64):
                sl = slice(i, i + 64); out.append(torch.sigmoid(net(bat(ids[role][sl]), S[role][sl], M[role][sl])).numpy())
        return np.concatenate(out).astype(float)

    n = len(ids['train']); yy = torch.tensor(Y['train'], dtype=torch.float32); yc = (yy >= .1).float()
    ylogit = torch.logit(yy.clamp(1e-5, 1 - 1e-5)); yv = Y['validation']; tv = (yv >= .1).astype(float)
    best, stale, keep, t0, epochs, bs = (float('inf'),), 0, None, time.time(), 0, int(cfg['batch'])
    for epoch in range(1, max_epochs + 1):
        epochs = epoch; net.train(); order = np.random.default_rng(seed * 1000003 + rng_fold * 1009 + epoch).permutation(n)
        for i in range(0, n, bs):
            b = order[i:i + bs]; opt.zero_grad(set_to_none=True)
            q = net(bat([ids['train'][j] for j in b]), S['train'][b], M['train'][b])
            if task == 'cls': loss = torch.nn.functional.binary_cross_entropy(torch.sigmoid(q).clamp(1e-6, 1 - 1e-6), yc[b])
            elif cfg['loss'] == 'mse': loss = ((torch.sigmoid(q) - yy[b]) ** 2).mean()
            elif cfg['loss'] == 'huber': loss = torch.nn.functional.huber_loss(torch.sigmoid(q), yy[b], delta=cfg['delta'])
            else: loss = ((q - ylogit[b]) ** 2).mean()
            loss.backward()
            if cfg['clip'] > 0: torch.nn.utils.clip_grad_norm_(net.parameters(), cfg['clip'])
            opt.step()
        pv = predict('validation'); fin = bool(np.isfinite(pv).all())
        if task == 'reg':
            score = (float(np.sqrt(np.mean((pv - yv) ** 2))) if fin else float('inf'),); plateau = score[0]
        else:
            ll = logloss(pv, tv) if fin else float('inf')
            f1 = HM.thresholds(pv, yv, 'cls')['f1_max']['f1'] if fin else 0.
            score = (-f1, ll) if cls_select == 'f1' else (ll,); plateau = ll
        if cfg['schedule'] == 'cosine': sch.step()
        elif cfg['schedule'] == 'plateau': sch.step(plateau)
        if score < best: best, stale, keep = score, 0, (epoch, copy.deepcopy(net.state_dict()), pv)
        else:
            stale += 1
            if stale >= PATIENCE: break
    net.load_state_dict(keep[1]); pt = predict('test')                         # scored alongside, from the chosen checkpoint
    assert np.allclose(predict('validation'), keep[2], atol=1e-6), 'reloaded checkpoint does not reproduce its validation predictions'
    thr = HM.thresholds(keep[2], yv, task)
    pvk = keep[2]; vrmse = float(np.sqrt(np.mean((pvk - yv) ** 2)))
    vf1 = HM.thresholds(pvk, yv, 'cls')['f1_max']['f1']; vll = logloss(pvk, tv)
    if task == 'reg':
        crit = f'lowest validation RMSE; earliest strictly best epoch; patience {PATIENCE}, max {max_epochs} epochs'
        smetric, sscore = 'validation RMSE', best[0]
    elif cls_select == 'f1':
        crit = (f'highest validation F1 at its max-F1 cut-off, ties by lower validation log loss; earliest strictly best epoch; '
                f'patience {PATIENCE}, max {max_epochs} epochs; cut-off = max validation F1 at that epoch')
        smetric, sscore = 'validation F1 (max over cut-offs), then log loss', -best[0]
    else:
        crit = f'lowest validation log loss (check-3 only); earliest strictly best epoch; patience {PATIENCE}, max {max_epochs} epochs'
        smetric, sscore = 'validation log loss', best[0]
    name = f'{task}_{view}_{arm}_s{seed}'
    meta = dict(name=name, task=task, view=view, arm=arm, seed=seed, cfg=cfg, cfg_source=BEST_TAG[arm],
                fixed=dict(FIXED, max_epochs=max_epochs, deterministic=deterministic, rng_fold=rng_fold, cls_select=cls_select),
                epoch=keep[0], epochs_run=epochs, selection_metric=smetric, selection_score=sscore, selection_criterion=crit,
                validation_rmse=vrmse, validation_f1=vf1, validation_logloss=vll, seconds=time.time() - t0,
                params=sum(p.numel() for p in net.parameters()), n_train=n, n_validation=len(ids['validation']), n_test=len(ids['test']),
                validation_cve=list(ids['validation']), validation_prediction=pvk.tolist(), thresholds=thr,
                test_cve=list(ids['test']), test_prediction=pt.tolist(), code=CODE)
    ckpt = dict(state_dict=keep[1], name=name, task=task, view=view, arm=arm, seed=seed, cfg=cfg, cfg_source=BEST_TAG[arm], fixed=meta['fixed'],
                arm_inputs=dict(text=None if base == 'tabular' else base, tabular=tab, link_columns_zeroed=False),
                epoch=keep[0], epochs_run=epochs, selection_criterion=crit, selection_metric=smetric, selection_score=sscore,
                selection_cve=list(ids['validation']), selection_prediction=torch.tensor(pvk, dtype=torch.float32), thresholds=thr,
                test_cve=list(ids['test']), test_prediction=torch.tensor(pt, dtype=torch.float32), params=meta['params'], code=CODE)
    return meta, ckpt
