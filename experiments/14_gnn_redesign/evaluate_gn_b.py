"""GN01 stage B evaluation (design fixed in REPORT.md section 3b at 21:56 CET, before any stage A result was read).
Assessment roles of folds 1-3 pooled (8,053 CVEs, 62 with Day-60 EPSS >= 0.1); per-seed metrics averaged over seeds
17, 29, 43, 59, 71; fold 3 alone also reported. Primary: W - nodes and W - pooled on RMSE, cells v5 x D and v5 x DM,
paired group x seed bootstrap (20,000 draws, seed 6029). Reading: 'better' if the 95% interval is entirely below 0,
'worse' if entirely above, otherwise 'no established difference'. Writes report/stageB.md and report/stageB.json.

    python -B -W ignore evaluate_gn_b.py
"""
import argparse, glob, json, os
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
COMP = ROOT / 'EPSS_TPG/05_results/08_fresh_studies/13_within_version_pooled_v1/01_reddit/v2/protocol/protocol.json'
DATA = {'v5': ROOT / 'experiments/12_full_rebuild/data', 'v3': ROOT / 'experiments/06_tpg_fixed/data'}
ap = argparse.ArgumentParser(); ap.add_argument('--draws', type=int, default=20000); ap.add_argument('--fits-dir', default=None)
ap.add_argument('--out', default=None); a = ap.parse_args()
FITS = Path(a.fits_dir or HERE / 'fits_B'); OUT = Path(a.out or HERE / 'report'); os.makedirs(OUT, exist_ok=True)
W = json.load(open(HERE / 'report/stageA.json'))['winner']
GRAPHS, VIEWS, FOLDS, SEEDS = ['v5', 'v3'], ['D', 'DM'], [1, 2, 3], [17, 29, 43, 59, 71]
ARMS = [W, f'{W}_shuffled', 'nodes', 'pooled', 'orig']

R = {}
for p in glob.glob(f'{FITS}/*.json'):
    r = json.load(open(p)); R[(r['graphs'], r['view'], r['arm'], r['fold'], r['seed'])] = r
need = [(g, v, m, f, s) for g in GRAPHS for v in VIEWS for m in ARMS for f in FOLDS for s in SEEDS]
miss = [k for k in need if k not in R]; assert not miss, f'{len(miss)} of {len(need)} fits missing, e.g. {miss[:3]}'


def series(g, v, m, s, key=None, folds=FOLDS):
    rows = []
    for f in folds:
        r = R[(g, v, m, f, s)]; p = r['prediction'] if key is None else r['knockout'][key]
        rows += list(zip(r['cve'], r['actual'], p))
    return pd.DataFrame(rows, columns=['cve', 'y', 'p']).set_index('cve')


base = series('v5', 'D', 'pooled', 17); cves = base.index; Y = base.y.values
assert len(cves) == 8053 and (Y >= .1).sum() == 62, (len(cves), (Y >= .1).sum())
for k in need: assert set(R[k]['cve']) <= set(cves)
f3 = np.isin(cves, R[('v5', 'D', 'pooled', 3, 17)]['cve'])
assert f3.sum() == 2695 and (Y[f3] >= .1).sum() == 21, (f3.sum(), (Y[f3] >= .1).sum())
P = {(g, v, m, s): series(g, v, m, s).p.loc[cves].values for g in GRAPHS for v in VIEWS for m in ARMS for s in SEEDS}
comp = json.load(open(COMP))['component_by_cve']; grp = pd.factorize(pd.Series([comp[c] for c in cves]))[0]; NG = grp.max() + 1


def metrics(p, y, w=None):
    w = np.ones(len(p)) if w is None else w; hi = (y >= .1).astype(int)
    return dict(rmse=float(np.sqrt(np.sum(w * (p - y) ** 2) / w.sum())), auroc=float(roc_auc_score(hi, p, sample_weight=w)),
                ap=float(average_precision_score(hi, p, sample_weight=w)))


T = []
for scope, msk in (('folds 1-3', np.ones(len(cves), bool)), ('fold 3', f3)):
    for g in GRAPHS:
        for v in VIEWS:
            for m in ARMS:
                per = [metrics(P[(g, v, m, s)][msk], Y[msk]) for s in SEEDS]; fs = [R[(g, v, m, f, s)] for f in FOLDS for s in SEEDS]
                T.append(dict(scope=scope, graphs=g, view=v, arm=m, **{k: float(np.mean([x[k] for x in per])) for k in per[0]},
                              rmse_sd_seeds=float(np.std([x['rmse'] for x in per], ddof=1)), params=fs[0]['params'],
                              median_epoch=float(np.median([x['epoch'] for x in fs]))))
T = pd.DataFrame(T)


def chunk(seed, nb, k1, k0):
    rng = np.random.default_rng(seed); out = []; hi = (Y >= .1)
    for _ in range(nb):
        w = rng.multinomial(NG, np.full(NG, 1 / NG))[grp].astype(float)
        if (w * hi).sum() == 0: continue
        c = rng.multinomial(len(SEEDS), np.full(len(SEEDS), 1 / len(SEEDS))); d = np.zeros(3)
        for s, n in zip(SEEDS, c):
            if n:
                m1, m0 = metrics(P[k1 + (s,)], Y, w), metrics(P[k0 + (s,)], Y, w)
                d += n / len(SEEDS) * np.array([m1['rmse'] - m0['rmse'], m1['auroc'] - m0['auroc'], m1['ap'] - m0['ap']])
        out.append(d)
    return out


def interval(k1, k0, label, primary):
    v_ = np.array(sum(Parallel(n_jobs=40)(delayed(chunk)(s, a.draws // 40, k1, k0) for s in np.random.SeedSequence(6029).spawn(40)), []))
    t = T[T.scope == 'folds 1-3'].set_index(['graphs', 'view', 'arm']); rows = []
    for i, m in enumerate(('rmse', 'auroc', 'ap')):
        lo, hi = float(np.percentile(v_[:, i], 2.5)), float(np.percentile(v_[:, i], 97.5))
        better = hi < 0 if m == 'rmse' else lo > 0; worse = lo > 0 if m == 'rmse' else hi < 0
        rows.append(dict(primary=primary, graphs=k1[0] if k1[0] == k0[0] else f'{k1[0]} - {k0[0]}', view=k1[1], contrast=label, metric=m,
                         difference=float(t.loc[k1, m] - t.loc[k0, m]), low=lo, high=hi,
                         reading='better' if better else 'worse' if worse else 'no established difference'))
    return rows


I = []
for v in VIEWS:
    for g in GRAPHS:
        prim = g == 'v5'
        I += interval((g, v, W), (g, v, 'nodes'), f'{W} - nodes', prim) + interval((g, v, W), (g, v, 'pooled'), f'{W} - pooled', prim)
        I += interval((g, v, W), (g, v, f'{W}_shuffled'), f'{W} - {W}_shuffled', False) + interval((g, v, W), (g, v, 'orig'), f'{W} - orig', False)
        I += interval((g, v, 'nodes'), (g, v, 'pooled'), 'nodes - pooled', False)
    I += interval(('v5', v, W), ('v3', v, W), f'{W}: v5 - v3', False)
I = pd.DataFrame(I)

K = []
for g in GRAPHS:
    for v in VIEWS:
        for m in (W, 'orig'):
            for fam in R[(g, v, m, 1, 17)]['knockout']:
                sp, da, dp = [], [], []
                for s in SEEDS:
                    full = P[(g, v, m, s)]; ko = series(g, v, m, s, fam).p.loc[cves].values
                    sp.append(spearmanr(full, ko)[0]); mf, mk = metrics(full, Y), metrics(ko, Y)
                    da.append(mk['auroc'] - mf['auroc']); dp.append(mk['ap'] - mf['ap'])
                K.append(dict(graphs=g, view=v, arm=m, removed=fam, spearman_full_vs_removed=float(np.mean(sp)),
                              auroc_change=float(np.mean(da)), ap_change=float(np.mean(dp))))
K = pd.DataFrame(K)

Z = []
for g in GRAPHS:
    for v in VIEWS:
        idx = json.load(open(DATA[g] / v / 'index.json')); nptr = np.asarray(idx['node_ptr']); obj = {k: i for i, k in enumerate(idx['objects'])}
        o = [obj[idx['cve_to_object'][c]] for c in cves]; size = np.log1p(nptr[np.array(o) + 1] - nptr[np.array(o)])
        for m in ARMS: Z.append(dict(graphs=g, view=v, arm=m, spearman_pred_vs_log_nodes=float(np.mean([spearmanr(P[(g, v, m, s)], size)[0] for s in SEEDS]))))
        Z.append(dict(graphs=g, view=v, arm='(target)', spearman_pred_vs_log_nodes=float(spearmanr(Y, size)[0])))
Z = pd.DataFrame(Z)

head = I[I.primary & (I.metric == 'rmse')][['graphs', 'view', 'contrast', 'difference', 'low', 'high', 'reading']]
txt = [f'# GN01 stage B: confirmation of {W} (folds 1-3, 8,053 assessment CVEs, 62 high; seeds {", ".join(map(str, SEEDS))})', '',
       'Mean of per-seed metrics. RMSE is the primary metric; AUROC/AP rank Day-60 EPSS >= 0.1. v5 = rebuilt v5ad graphs.', '',
       T.to_markdown(index=False, floatfmt='.5g'), '',
       '## Primary contrasts (RMSE; v5ad x D and v5ad x DM; rule fixed 21:56 CET)', '', head.to_markdown(index=False, floatfmt='.5g'), '',
       '## All paired differences: negative RMSE / positive AUROC, AP favour the first arm; 95% group x seed bootstrap', '',
       I.to_markdown(index=False, floatfmt='.5g'), '',
       '## Knockout at inference (best weights; edge family removed from the assessment graphs)', '', K.to_markdown(index=False, floatfmt='.4g'), '',
       '## Text-volume check: Spearman correlation of predictions with log node count', '', Z.to_markdown(index=False, floatfmt='.3g')]
open(OUT / 'stageB.md', 'w').write('\n'.join(txt) + '\n')
json.dump({'winner': W, 'metrics': T.to_dict('records'), 'intervals': I.to_dict('records'), 'knockout': K.to_dict('records'),
           'size': Z.to_dict('records')}, open(OUT / 'stageB.json', 'w'), indent=1)
print('\n'.join(txt[:9]))
