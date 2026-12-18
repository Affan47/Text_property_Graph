"""MK01 model and fit: VulnCheck KEV membership (yes/no) on the multisource dataset, the Reddit KV01 design.

The multisource experiments match Reddit, with the same training ablation.

The same as KV01 (kev_model.py):
  - label = in VulnCheck KEV as observed at the end of the collection (no time window);
  - arms (the training ablation): tabular | pooled_notab | nodes_notab | rgcn_notab | pooled | nodes | rgcn, each at its
    model type's HP01 best setting; every arm gets the view's 4 source flags (D, M, G, N);
  - the 8 reference-link columns are zeroed in every arm (45 CVSS columns reach the tabular branch); '_notab' zeroes all 53;
  - unweighted BCE; epoch = highest validation F1 at its max-F1 cut-off (ties: lower validation log loss, then earlier;
    patience 15, at most 100 epochs); decision cut-off = max validation F1 at that epoch;
  - test predicted from the chosen checkpoint in the same run; fit() never receives test labels; deterministic, 2 threads.
The loop is rc_model.fit with task 'cls' (RC01). For a 0/1 label it is the KV01 loop step for step: same loss, batching,
shuffling (seed * 1000003 + epoch), optimiser, schedule, clipping, selection key (-F1, log loss), patience, cut-offs.
test_mk.py check 4 shows this on the Reddit KV01 data: kev_model.fit and this call give identical epochs, weights and
predictions.
Multisource-specific: MT01 roles (train 2,546 / validation 1,104 / test 651); views D, DM, DU, DMU as of Day 60 and
KEV-screened (prepare_mk.py, build_mk.py; view D = MT01's D pack); structured = MT01 X60 with the link columns zeroed
(X and X60 differ only in link columns).
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
MT = ROOT / 'experiments/24_mt01_multisource_tpg'
RC = ROOT / 'experiments/22_rc01_official_test'
sys.path.insert(0, str(RC))
import rc_model as RM                                  # fit (HP01/HP02 loop), ARMS, BEST, BEST_TAG; sets HP01 paths
KM, HM = RM.KM, RM.HM
ARMS, BEST, BEST_TAG, PATIENCE = RM.ARMS, RM.BEST, RM.BEST_TAG, RM.PATIENCE
VIEWS = {'D': '01_D', 'DM': '04_DM', 'DU': '05_DU', 'DMU': '06_DMU'}
DATA = HERE / 'data'
PACK = {'D': (MT / 'data', MT / 'topics/v5'), 'DM': (DATA, HERE / 'topics/v5'), 'DU': (DATA, HERE / 'topics/v5'), 'DMU': (DATA, HERE / 'topics/v5')}
LABEL = 'listed_by_obs'
FIXED = dict(task='binary: in VulnCheck KEV as observed at the end of the raw collection (no time window)', loss='unweighted BCE',
             selection='validation F1 at its max-F1 cut-off (ties: validation log loss)', max_epochs=100, patience=PATIENCE, threads=2,
             deterministic=True, link_columns='zeroed (all arms)', structured='MT01 X60 (production 53-column transform), links zeroed',
             views='D, DM, DU, DMU as of Day 60, catalogue-cue documents removed (prepare_mk.py)', fit_role='train',
             selection_role='validation', scored_alongside='test', loop='rc_model.fit task cls = kev_model.fit for a 0/1 label (test_mk.py check 4)',
             rng_fold=0, cls_select='f1')
CODE = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:12] for p in
        (HERE / 'mk_model.py', HERE / 'prepare_mk.py', HERE / 'build_mk.py', MT / 'prepare_ms.py', MT / 'build_ms.py', MT / 'nocontent.py',
         RC / 'rc_model.py', ROOT / 'experiments/20_kev_classification/kev_model.py', ROOT / 'experiments/17_hparam_tuning/hp_model.py',
         ROOT / 'experiments/18_hp_sensitivity/sens_model.py', ROOT / 'experiments/14_gnn_redesign/gnn.py',
         ROOT / 'experiments/06_tpg_fixed/train.py')}


def load_data(view):
    """(TF01 train module, the view's pack with its TOPIC overlay: MT01's for D, MK01's screened packs otherwise)."""
    import train as T, gnn as G
    base, topics = PACK[view]
    return T, G.make_data(T, str(base), str(topics))(view)


def inputs(view, with_test_labels=False):
    """ids per role, structured 53 columns (links zeroed), the view's source flags (screened variant index), KEV label for
    train and validation only (unless asked)."""
    roles = json.load(open(DATA / 'roles.json')); lab = json.load(open(DATA / 'labels.json'))
    z = np.load(DATA / 'structured.npz'); pos = {c: i for i, c in enumerate(z['ids'].tolist())}
    X = z['X'].astype(np.float32).copy(); X[:, z['link_cols']] = 0
    idx = json.load(open(HERE / f'cache/variants/{VIEWS[view]}/index.json'))
    S = {r: X[[pos[c] for c in roles[r]]] for r in roles}
    M = {r: np.asarray([[float(idx[c]['source_mask'][s]) for s in 'DMGN'] for c in roles[r]], np.float32) for r in roles}
    Y = {r: np.asarray([lab[c][LABEL] for c in roles[r]], float) for r in roles if r != 'test' or with_test_labels}
    return roles, S, M, Y


def fit(T, D, view, arm, seed, max_epochs=100, deterministic=True, inputs_=None):
    """rc_model.fit(task='cls') on the KEV inputs; returns (meta, ckpt) named {view}_{arm}_s{seed} as KV01."""
    meta, ckpt = RM.fit(T, D, view, arm, 'cls', seed, max_epochs=max_epochs, deterministic=deterministic,
                        inputs_=inputs(view) if inputs_ is None else inputs_)
    name = f'{view}_{arm}_s{seed}'; fixed = dict(FIXED, max_epochs=max_epochs, deterministic=deterministic)
    for d in (meta, ckpt): d.update(name=name, task='kev', fixed=fixed, code=CODE, dataset='multisource (MK01: MT01 views, KEV-screened)')
    meta['selection_f1'], meta['selection_logloss'] = meta['validation_f1'], meta['validation_logloss']
    ckpt['arm_inputs'] = dict(ckpt['arm_inputs'], link_columns_zeroed=True)
    return meta, ckpt
