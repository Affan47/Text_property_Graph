"""KV01 model and fit: VulnCheck KEV membership, a plain binary classification
(in_vckev yes/no as observed through 2026-11-02, no time window), Reddit, official RD02 roles; every model type at its
HP01 best setting (the default).

Networks: hp_model.build (HP01) unchanged; its head returns a logit.
  arm            text encoder   structured inputs   setting
  tabular        -              45 CVSS columns     HP01 tabular choice
  pooled_notab   pooled         none                HP01 pooled choice
  nodes_notab    nodes          none                HP01 nodes choice
  rgcn_notab     rgcn           none                HP01 rgcn choice (t0 = GN01 default)
  pooled/nodes/rgcn  as above   45 CVSS columns
Every arm also gets the 4 source flags (D, M, G, N), as in HP01. The structured branch keeps its 53-wide input layer;
the 8 reference-link columns are zeroed for every arm (the reference list contains CISA's KEV catalogue URL), and
'_notab' zeroes all 53 (GN01 convention). A zero input contributes nothing and gets no gradient.
Loss: unweighted BCE on the KEV label (as HP02 classification); the tuned 'loss' key does not apply. AdamW with the setting's
lr, wd, schedule, clip, batch, width, dropout (registered, off in eval).
Roles: fit on TRAIN (24,213); everything is chosen on VALIDATION (972) to maximise F1:
the epoch with the highest validation F1 at its best cut-off (ties: lower validation log loss, then the earlier epoch;
patience 15, at most 100 epochs), and the decision cut-off with the highest validation F1 at that epoch (hp_model.thresholds
'f1_max'; ties -> the higher cut-off). A top-5% cut-off is stored too.
TEST (3,977) is predicted in the same run from that checkpoint and is never used for any choice. fit() never reads
test labels. torch.use_deterministic_algorithms(True), 2 threads.
"""
import copy, hashlib, json, random, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'experiments/18_hp_sensitivity'))
import sens_model as SM                               # _sched (HP02)
HM = SM.HM                                            # HP01 build, DEFAULT, thresholds; sets 06_tpg_fixed + 14_gnn_redesign paths

DATA, TOPICS = HERE / 'data', HERE / 'topics/v5'
VIEW_FOLDER = {'D': '01_D', 'DM': '04_DM'}
ARMS = {'tabular': ('tabular', True), 'pooled_notab': ('pooled', False), 'nodes_notab': ('nodes', False), 'rgcn_notab': ('rgcn', False),
        'pooled': ('pooled', True), 'nodes': ('nodes', True), 'rgcn': ('rgcn', True)}
CHOSEN_PATH = ROOT / 'experiments/17_hparam_tuning/report/chosen.json'
CHOSEN = json.load(open(CHOSEN_PATH))
BEST = {arm: dict(CHOSEN[base]['chosen']['cfg']) for arm, (base, _) in ARMS.items()}
BEST_TAG = {arm: f"HP01 {base} {CHOSEN[base]['chosen']['tag']}" for arm, (base, _) in ARMS.items()}
LABEL = 'listed_by_obs'      # data/labels.json: in_vckev (VulnCheck KEV membership observed through 2026-11-02)
FIXED = dict(task='binary: in VulnCheck KEV (in_vckev) as observed through 2026-11-02', loss='unweighted BCE', selection='validation F1 at its max-F1 cut-off (ties: validation log loss)',
             max_epochs=100, patience=15, threads=2, deterministic=True, link_columns='zeroed (all arms)',
             fit_role='train', selection_role='validation', scored_alongside='test')
CODE = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:12] for p in
        (HERE / 'kev_model.py', HERE / 'prepare_kev.py', HERE / 'build_kev.py', ROOT / 'experiments/17_hparam_tuning/hp_model.py',
         ROOT / 'experiments/14_gnn_redesign/gnn.py', ROOT / 'experiments/06_tpg_fixed/train.py')}


def load_data(view):
    import train as T, gnn as G
    return T, G.make_data(T, str(DATA), str(TOPICS))(view)


def inputs(view, with_test_labels=False):
    """ids, structured (links zeroed), source flags per role; labels for train and validation only (unless asked)."""
    roles = json.load(open(DATA / 'roles.json')); lab = json.load(open(DATA / 'labels.json'))
    z = np.load(DATA / 'structured.npz'); pos = {c: i for i, c in enumerate(z['ids'].tolist())}
    X = z['X'].astype(np.float32).copy(); X[:, z['link_cols']] = 0
    idx = json.load(open(HERE / f'cache/variants/{VIEW_FOLDER[view]}/index.json'))
    S = {r: X[[pos[c] for c in roles[r]]] for r in roles}
    M = {r: np.asarray([[float(idx[c]['source_mask'][s]) for s in 'DMGN'] for c in roles[r]], np.float32) for r in roles}
    Y = {r: np.asarray([lab[c][LABEL] for c in roles[r]], float) for r in roles if r != 'test' or with_test_labels}
    return roles, S, M, Y


def logloss(p, y):
    q = np.clip(p, 1e-6, 1 - 1e-6); return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))


def fit(T, D, view, arm, seed, cfg=None, max_epochs=100, deterministic=True):
    """Returns (meta: JSON-able, ckpt: dict for torch.save). cfg=None -> BEST[arm]."""
    import torch
    torch.set_num_threads(2); torch.use_deterministic_algorithms(deterministic)
    base, tab = ARMS[arm]; cfg = {**HM.DEFAULT, **(BEST[arm] if cfg is None else cfg)}
    ids, S, M, Y = inputs(view)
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

    n = len(ids['train']); yc = torch.tensor(Y['train'], dtype=torch.float32)
    best, stale, keep, t0, epochs, bs = (float('inf'), float('inf')), 0, None, time.time(), 0, int(cfg['batch'])
    for epoch in range(1, max_epochs + 1):
        epochs = epoch; net.train(); order = np.random.default_rng(seed * 1000003 + epoch).permutation(n)
        for i in range(0, n, bs):
            b = order[i:i + bs]; opt.zero_grad(set_to_none=True)
            q = net(bat([ids['train'][j] for j in b]), S['train'][b], M['train'][b])
            torch.nn.functional.binary_cross_entropy(torch.sigmoid(q).clamp(1e-6, 1 - 1e-6), yc[b]).backward()
            if cfg['clip'] > 0: torch.nn.utils.clip_grad_norm_(net.parameters(), cfg['clip'])
            opt.step()
        pv = predict('validation'); ll = logloss(pv, Y['validation'])
        f1 = HM.thresholds(pv, Y['validation'], 'cls')['f1_max']['f1'] if np.isfinite(pv).all() else 0.
        score = (-f1, ll if np.isfinite(ll) else float('inf'))                  # higher F1 first, then lower log loss
        if cfg['schedule'] == 'cosine': sch.step()
        elif cfg['schedule'] == 'plateau': sch.step(score[1])
        if score < best: best, stale, keep = score, 0, (epoch, copy.deepcopy(net.state_dict()), pv)
        else:
            stale += 1
            if stale >= FIXED['patience']: break
    net.load_state_dict(keep[1]); pt = predict('test')                     # scored alongside, from the chosen checkpoint
    require_same = np.allclose(predict('validation'), keep[2], atol=1e-6)    # reloaded weights reproduce the selection
    assert require_same, 'reloaded checkpoint does not reproduce its validation predictions'
    thr = HM.thresholds(keep[2], Y['validation'], 'cls')
    crit = (f'highest validation F1 at its max-F1 cut-off, ties by lower validation log loss; earliest strictly best epoch; '
            f'patience {FIXED["patience"]}, max {max_epochs} epochs; cut-off = max validation F1 at that epoch')
    name = f'{view}_{arm}_s{seed}'
    meta = dict(name=name, view=view, arm=arm, seed=seed, cfg=cfg, cfg_source=BEST_TAG[arm], fixed=dict(FIXED, max_epochs=max_epochs, deterministic=deterministic),
                epoch=keep[0], epochs_run=epochs, selection_f1=-best[0], selection_logloss=best[1], selection_criterion=crit, seconds=time.time() - t0,
                params=sum(p.numel() for p in net.parameters()), n_train=n, n_validation=len(ids['validation']), n_test=len(ids['test']),
                validation_cve=ids['validation'], validation_prediction=keep[2].tolist(), thresholds=thr,
                test_cve=ids['test'], test_prediction=pt.tolist(), code=CODE)
    ckpt = dict(state_dict=keep[1], name=name, view=view, arm=arm, seed=seed, cfg=cfg, cfg_source=BEST_TAG[arm],
                fixed=meta['fixed'], arm_inputs=dict(text=None if base == 'tabular' else base, tabular=tab, link_columns_zeroed=True),
                epoch=keep[0], epochs_run=epochs, selection_criterion=crit, selection_metric='f1 (max over cut-offs), then log loss', selection_score=-best[0], selection_logloss=best[1],
                selection_cve=ids['validation'], selection_prediction=torch.tensor(keep[2], dtype=torch.float32), thresholds=thr,
                test_cve=ids['test'], test_prediction=torch.tensor(pt, dtype=torch.float32), params=meta['params'], code=CODE)
    return meta, ckpt
