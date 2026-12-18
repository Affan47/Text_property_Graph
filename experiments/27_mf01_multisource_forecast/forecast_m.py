"""MF01 model and fit: Reddit DF04's daily EPSS forecast on the multisource dataset (MT01 roles), test scored in the same
run (start days 0, 7 and 30; horizons 60 and 90; the same training ablation as on Reddit).

The same as Reddit DF04 (forecast_t.fit_t is called unchanged):
  - the network (forecast_h.build: residual head on logit(persistence), last layer zero, so epoch 0 = persistence);
  - arms (the training ablation): history | pooled_notab | rgcn_notab | tabular | pooled | rgcn, each at its best
    setting (forecast_h.BEST: HP01 choice; history = DF02 settings);
  - masked MSE over observed (CVE, day) cells; version-stable rule (train/selection CVEs without an EPSS model-version
    change on days 1..Z); selection = lowest validation RMSE, epoch 0 a candidate, earliest strictly best, patience 15,
    at most 100 epochs; deterministic algorithms, 2 threads; seeds 17, 29, 43, 59, 71;
  - cells (start day a -> horizon Z): 0->60, 7->60, 30->60, 0->90, 7->90, 30->90;
  - climatology = per-day mean of version-stable train CVEs; test series truncated to days 0..a inside fit_t.
Multisource-specific:
  - roles: PS01/PS05 (MT01): train 2,546, validation 1,104 (328 version-stable: 776 cross the v4 release of
    2025-03-17 on days 1..60), test 651 (all version-stable);
  - text: view D (the NVD description) from the MT01 pack and TOPIC overlay, as Reddit DF04 used view D. The posts and
    page-summary views (DM, DU, DMU) are as of Day 60 and would leak information for start days 0, 7 and 30;
  - structured: the production 53-column transform with the URL lists restricted to URLs in NVD by the START DAY
    (X0, X7, X30; prepare_mf.py), the multisource timing rule. Reddit DF04 kept the URL lists as collected.
"""
import hashlib, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
MT = ROOT / 'experiments/24_mt01_multisource_tpg'
DF04 = ROOT / 'experiments/21_df04_official_test'
sys.path.insert(0, str(DF04))
import forecast_t as FT                                # fit_t (DF04 loop), CELLS, ARMS, BEST, BEST_TAG, FH, FC, SM, HM
FH, FC, HM = FT.FH, FT.FC, FT.HM
ARMS, BEST, BEST_TAG, CELLS = FT.ARMS, FT.BEST, FT.BEST_TAG, FT.CELLS
DATA, TOPICS = MT / 'data', MT / 'topics/v5'
FIXED = dict(FT.FH.FIXED, roles='multisource MT01 (PS01/PS05): fit train, select version-stable validation, test scored alongside',
             climatology='per-day mean of version-stable train CVEs', text_pack='MT01 data/D (FR01 v5ad builder; NVD description)',
             structured='production 53 columns (training-fitted state); URL lists restricted to URLs in NVD by the start day a (X0/X7/X30)',
             loop='forecast_t.fit_t unchanged (Reddit DF04)')
CODE = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:8] for p in
        [Path(__file__), HERE / 'prepare_mf.py', Path(FT.__file__), Path(FH.__file__), Path(FT.SM.__file__), Path(HM.__file__),
         Path(FC.__file__), FH.CHOSEN_PATH, ROOT / 'experiments/14_gnn_redesign/gnn.py', MT / 'build_ms.py', MT / 'prepare_ms.py']}


def load_data():
    """(TF01 train module, MT01 view-D pack with its TOPIC overlay)."""
    import train as T, gnn as G
    return T, G.make_data(T, str(DATA), str(TOPICS))('D')


def load_inputs(a):
    """(cves, role, S, change_day, X as of start day a), all in MT01 (sorted CVE) order."""
    z = np.load(HERE / 'data/series90.npz'); st = np.load(HERE / 'data/structured_asof.npz')
    assert st['ids'].tolist() == z['cve'].tolist()
    return z['cve'].tolist(), z['role'], z['S'], z['change_day'], st[f'X{a}'].astype(np.float32)


def fit_m(T, D, arm, a, Z, seed, max_epochs=100, deterministic=True, inputs=None):
    """forecast_t.fit_t on the multisource inputs; returns (meta, test forecast, validation forecast, climatology, ckpt)
    with the multisource settings and code identity."""
    meta, pt, pv, clim, ckpt = FT.fit_t(T, D, arm, a, Z, seed, max_epochs=max_epochs, deterministic=deterministic,
                                        inputs=load_inputs(a) if inputs is None else inputs)
    meta.update(code=CODE, dataset='multisource (MT01)', fixed=dict(FIXED, max_epochs=max_epochs, deterministic=deterministic))
    ckpt.update(code=CODE, dataset='multisource (MT01)', fixed=meta['fixed'])
    return meta, pt, pv, clim, ckpt
