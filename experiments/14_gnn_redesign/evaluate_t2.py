"""GN01 T2 evaluation: Day-60 EPSS >= 0.1 classification (design fixed in REPORT.md section 3c at 22:16 CET, before any
stage B result was read). v5ad graphs, views D and DM, folds 1-3 assessment roles pooled (8,053 CVEs, 62 positives),
seeds 17, 29, 43, 59, 71. Arms rgcn, nodes, pooled with an unweighted BCE head (fits_T2).
Metrics per seed, then averaged: AP (primary), AUROC, positives in the first 403 (5% review budget, as ET01).
Primary: rgcn - pooled and rgcn - nodes on AP, paired group x seed bootstrap (20,000 draws, seed 6029); 'better' /
'worse' if the 95% interval excludes 0, otherwise 'no established difference'.
Secondary: for each arm, BCE head - regression ranking (stage B regression fits, same arm, graphs, view, folds, seeds).
Writes report/T2.md and report/T2.json.

    python -B -W ignore evaluate_t2.py
"""
import argparse, glob, json, os
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
COMP = ROOT / 'EPSS_TPG/05_results/08_fresh_studies/13_within_version_pooled_v1/01_reddit/v2/protocol/protocol.json'
ap = argparse.ArgumentParser(); ap.add_argument('--draws', type=int, default=20000); a = ap.parse_args()
OUT = HERE / 'report'; os.makedirs(OUT, exist_ok=True)
W = json.load(open(HERE / 'report/stageA.json'))['winner']
VIEWS, FOLDS, SEEDS, ARMS, BUDGET = ['D', 'DM'], [1, 2, 3], [17, 29, 43, 59, 71], [W, 'nodes', 'pooled'], 403
ET01 = {'pooled_D logistic (direct)': (0.103, 31), 'pooled_D logistic (regression)': (0.123, 33), 'structured logistic (direct)': (0.142, 35)}


def load(d, task):
    R = {}
    for p in glob.glob(f'{HERE}/{d}/v5_*.json'):
        r = json.load(open(p))
        if r['arm'] in ARMS and r['view'] in VIEWS: R[(r['view'], r['arm'], r['fold'], r['seed'])] = r
    need = [(v, m, f, s) for v in VIEWS for m in ARMS for f in FOLDS for s in SEEDS]
    miss = [k for k in need if k not in R]; assert not miss, f'{d}: {len(miss)} fits missing, e.g. {miss[:3]}'
    for k in need: assert R[k].get('task', 'reg') == task, (d, k)
    return R


RC, RR = load('fits_T2', 'cls'), load('fits_B', 'reg')
cves = [c for f in FOLDS for c in RC[('D', 'pooled', f, 17)]['cve']]
Y = np.concatenate([RC[('D', 'pooled', f, 17)]['actual'] for f in FOLDS]); HI = (Y >= .1).astype(int)
assert len(cves) == 8053 and HI.sum() == 62, (len(cves), HI.sum())


def preds(R, v, m, s):
    p = []
    for f in FOLDS:
        r = R[(v, m, f, s)]; assert r['cve'] == RC[('D', 'pooled', f, 17)]['cve']; p += r['prediction']
    return np.asarray(p)


P = {('cls', v, m, s): preds(RC, v, m, s) for v in VIEWS for m in ARMS for s in SEEDS}
P.update({('reg', v, m, s): preds(RR, v, m, s) for v in VIEWS for m in ARMS for s in SEEDS})
comp = json.load(open(COMP))['component_by_cve']; grp = pd.factorize(pd.Series([comp[c] for c in cves]))[0]; NG = grp.max() + 1


def metrics(p, w=None):
    w = np.ones(len(p)) if w is None else w
    o = np.argsort(-p, kind='stable'); wo = w[o]; before = np.cumsum(wo) - wo      # reviews used before each CVE
    hits = float((HI[o] * np.minimum(wo, np.maximum(0, BUDGET - before))).sum())  # weighted positives within 403 reviews
    return np.array([average_precision_score(HI, p, sample_weight=w), roc_auc_score(HI, p, sample_weight=w), hits])


NAMES = ('ap', 'auroc', f'hits_top{BUDGET}')
T = []
for task in ('cls', 'reg'):
    for v in VIEWS:
        for m in ARMS:
            per = np.array([metrics(P[(task, v, m, s)]) for s in SEEDS]); R = RC if task == 'cls' else RR
            T.append(dict(head='BCE' if task == 'cls' else 'regression (stage B)', view=v, arm=m, **dict(zip(NAMES, per.mean(0))),
                          ap_sd_seeds=float(per[:, 0].std(ddof=1)), median_epoch=float(np.median([R[(v, m, f, s)]['epoch'] for f in FOLDS for s in SEEDS]))))
T = pd.DataFrame(T)


def chunk(seed, nb, k1, k0):
    rng = np.random.default_rng(seed); out = []
    for _ in range(nb):
        w = rng.multinomial(NG, np.full(NG, 1 / NG))[grp].astype(float)
        if (w * HI).sum() == 0: continue
        c = rng.multinomial(len(SEEDS), np.full(len(SEEDS), 1 / len(SEEDS))); d = np.zeros(3)
        for s, n in zip(SEEDS, c):
            if n: d += n / len(SEEDS) * (metrics(P[k1 + (s,)], w) - metrics(P[k0 + (s,)], w))
        out.append(d)
    return out


def interval(k1, k0, label, primary):
    b = np.array(sum(Parallel(n_jobs=40)(delayed(chunk)(s, a.draws // 40, k1, k0) for s in np.random.SeedSequence(6029).spawn(40)), []))
    pt = np.mean([metrics(P[k1 + (s,)]) - metrics(P[k0 + (s,)]) for s in SEEDS], 0); rows = []
    for i, m in enumerate(NAMES):
        lo, hi = float(np.percentile(b[:, i], 2.5)), float(np.percentile(b[:, i], 97.5))
        rows.append(dict(primary=primary and m == 'ap', view=k1[1], contrast=label, metric=m, difference=float(pt[i]), low=lo, high=hi,
                         reading='better' if lo > 0 else 'worse' if hi < 0 else 'no established difference'))
    return rows


I = []
for v in VIEWS:
    I += interval(('cls', v, W), ('cls', v, 'pooled'), f'{W} - pooled (BCE)', True)
    I += interval(('cls', v, W), ('cls', v, 'nodes'), f'{W} - nodes (BCE)', True)
    for m in ARMS: I += interval(('cls', v, m), ('reg', v, m), f'{m}: BCE - regression', False)
I = pd.DataFrame(I)

ref = pd.DataFrame([dict(reference=k, ap=x[0], hits_top403=x[1]) for k, x in ET01.items()])
head = I[I.primary][['view', 'contrast', 'difference', 'low', 'high', 'reading']]
txt = [f'# GN01 T2: Day-60 EPSS >= 0.1 classification (v5ad; folds 1-3, 8,053 assessment CVEs, 62 positives; seeds {", ".join(map(str, SEEDS))})', '',
       f'Mean of per-seed metrics; hits = positives among the first {BUDGET} ranked CVEs (5% budget).', '',
       T.to_markdown(index=False, floatfmt='.4g'), '',
       '## Primary contrasts (AP; rule fixed 22:16 CET)', '', head.to_markdown(index=False, floatfmt='.4f'), '',
       '## All paired differences (positive favours the first arm); 95% group x seed bootstrap', '', I.to_markdown(index=False, floatfmt='.4f'), '',
       '## Reference: ET01 logistic regressions on the identical folds and assessment CVEs (not refitted)', '', ref.to_markdown(index=False, floatfmt='.3f')]
open(OUT / 'T2.md', 'w').write('\n'.join(txt) + '\n')
json.dump({'winner': W, 'metrics': T.to_dict('records'), 'intervals': I.to_dict('records'), 'et01_reference': ET01},
          open(OUT / 'T2.json', 'w'), indent=1)
print('\n'.join(txt[:12]))
