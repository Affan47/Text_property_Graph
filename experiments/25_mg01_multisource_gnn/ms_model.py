"""MG01 (multisource program, step 2): the Reddit GNN methodology applied unchanged to the MT01 multisource packs.

The same GNN methodology and settings as on Reddit; the M-only, U-only and MU views are not used.

What is the same as Reddit (RC01 / HP01 / HP02):
  - networks: hp_model.build, each model type at its HP01 best setting (17_hparam_tuning/report/chosen.json; the
    default since 2026-12-14): rgcn t0, nodes t33, pooled t4, tabular t57;
  - arms: tabular | pooled_notab | nodes_notab | rgcn_notab | pooled | nodes | rgcn; '_notab' zeroes all 53
    structured columns; every arm gets the 4 source flags (D, M, G, N);
  - training loop: rc_model.fit, called as is. It is the HP01/HP02 loop: same batching, shuffling,
    optimiser, schedule, clipping and losses. RC01 test_rc.py check 3 reproduced HP01 and HP02 fold fits exactly with it.
  - task rules:
      reg  the arm's HP01 loss; checkpoint = lowest validation RMSE;
      cls  unweighted BCE on 1[y60 >= 0.1]; checkpoint = highest validation F1 at its max-F1 cut-off;
    patience 15, at most 100 epochs; deterministic algorithms, 2 threads.
  - roles: fit on TRAIN, every choice on VALIDATION, TEST predicted from the chosen checkpoint in the same run.
    fit() refuses test labels.
What is multisource-specific (MT01):
  - roles: PS01/PS05: train 2,546, validation 1,104, test 651;
  - views: D, DM, DU, DMU, each with only the text available by Day 60;
  - packs and TOPIC overlays: MT01 (edge-label vocabularies counted on train objects only);
  - structured inputs: X60, the production 53-column transform with the URL lists restricted to URLs in NVD by Day 60.
    This is the default;
    production X is kept in MT01 data/structured.npz. Link columns are kept, as in RC01 and HP01.
  - labels: Day-60 EPSS from the earlier pipeline's labels (equal to the raw Day-60 score; MT01 check).
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
MT = ROOT / 'experiments/24_mt01_multisource_tpg'
RC = ROOT / 'experiments/22_rc01_official_test'
sys.path.insert(0, str(RC))
import rc_model as RM                                  # fit (HP01/HP02 loop), ARMS, BEST, BEST_TAG, TASKS; sets HP01 paths
KM, SM, HM = RM.KM, RM.SM, RM.HM
ARMS, BEST, BEST_TAG, TASKS, PATIENCE = RM.ARMS, RM.BEST, RM.BEST_TAG, RM.TASKS, RM.PATIENCE
VIEWS = {'D': '01_D', 'DM': '04_DM', 'DU': '05_DU', 'DMU': '06_DMU'}
DATA, TOPICS = MT / 'data', MT / 'topics/v5'
STRUCTURED = 'X60'
FIXED = dict(dataset='multisource: MT01 as-of-Day-60 views, PS01/PS05 roles', label='Day-60 EPSS; high = EPSS >= 0.1',
             patience=PATIENCE, threads=2, structured='X60 (production 53-column transform; URL lists restricted to URLs in NVD by '
             'Day 60); link columns kept', views='D, DM, DU, DMU as of Day 60 (MT01)', fit_role='train', selection_role='validation',
             scored_alongside='test', reg=RM.FIXED['reg'], cls=RM.FIXED['cls'],
             loop='rc_model.fit unchanged (HP01/HP02 loop; RC01 test_rc.py check 3)', rng_fold=0, cls_select='f1')
CODE = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:12] for p in
        (HERE / 'ms_model.py', MT / 'prepare_ms.py', MT / 'build_ms.py', MT / 'nocontent.py', RC / 'rc_model.py',
         ROOT / 'experiments/20_kev_classification/kev_model.py', ROOT / 'experiments/17_hparam_tuning/hp_model.py',
         ROOT / 'experiments/18_hp_sensitivity/sens_model.py', ROOT / 'experiments/14_gnn_redesign/gnn.py',
         ROOT / 'experiments/06_tpg_fixed/train.py')}


def load_data(view):
    """(TF01 train module, MT01 pack of the view with its TOPIC overlay)."""
    import train as T, gnn as G
    return T, G.make_data(T, str(DATA), str(TOPICS))(view)


def inputs(view, with_test_labels=False, structured=STRUCTURED):
    """ids per role (MT01 roles.json order), structured 53 columns, source flags D/M/G/N of the view, Day-60 EPSS for train
    and validation only (unless asked)."""
    roles = json.load(open(DATA / 'roles.json')); lab = json.load(open(DATA / 'labels.json'))
    z = np.load(DATA / 'structured.npz'); pos = {c: i for i, c in enumerate(z['ids'].tolist())}
    X = z[structured].astype(np.float32)
    idx = json.load(open(MT / f'cache/variants/{VIEWS[view]}/index.json'))
    S = {r: X[[pos[c] for c in roles[r]]] for r in roles}
    M = {r: np.asarray([[float(idx[c]['source_mask'][s]) for s in 'DMGN'] for c in roles[r]], np.float32) for r in roles}
    Y = {r: np.asarray([lab[c]['y60'] for c in roles[r]], float) for r in roles if r != 'test' or with_test_labels}
    return roles, S, M, Y


def fit(T, D, view, arm, task, seed, max_epochs=100, deterministic=True, inputs_=None):
    """rc_model.fit on the multisource inputs; returns (meta, ckpt) with the multisource settings and code identity."""
    meta, ckpt = RM.fit(T, D, view, arm, task, seed, max_epochs=max_epochs, deterministic=deterministic,
                        inputs_=inputs(view) if inputs_ is None else inputs_)
    fixed = dict(FIXED, max_epochs=max_epochs, deterministic=deterministic)
    for d in (meta, ckpt): d.update(fixed=fixed, code=CODE, dataset='multisource (MT01)')
    return meta, ckpt
