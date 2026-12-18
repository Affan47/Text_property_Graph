"""GN01 fusion baselines (design fixed in REPORT.md section 3d at 00:22 CET on 2026-12-13, before any of these fits).
--task reg: stage F (fits_F: tabular, pooled_notab, rgcn_notab) with stage B (fits_B: pooled, rgcn), Day-60 regression, RMSE primary.
--task cls: stage F2 (fits_F2) with T2 (fits_T2), BCE head for Day-60 EPSS >= 0.1, AP primary.
v5ad graphs, views D and DM, folds 1-3 assessment pooled (8,053 CVEs, 62 high), seeds 17, 29, 43, 59, 71; mean of per-seed metrics.
Primary contrasts per view: pooled - tabular, W - tabular, W_notab - pooled_notab. Secondary: W - W_notab, pooled - pooled_notab,
tabular DM - tabular D. Paired group x seed bootstrap (20,000 draws, seed 6029); 'better' / 'worse' if the 95% interval excludes
0 in favour of / against the first arm, otherwise 'no established difference'. Writes report/fusion_{task}.md and .json.

    python -B -W ignore evaluate_fusion.py --task reg
    python -B -W ignore evaluate_fusion.py --task cls
"""
import argparse, glob, json, os
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
COMP = ROOT / 'EPSS_TPG/05_results/08_fresh_studies/13_within_version_pooled_v1/01_reddit/v2/protocol/protocol.json'
ap = argparse.ArgumentParser(); ap.add_argument('--task', choices=['reg', 'cls'], required=True); ap.add_argument('--draws', type=int, default=20000)
a = ap.parse_args(); OUT = HERE / 'report'; os.makedirs(OUT, exist_ok=True)
W = json.load(open(HERE / 'report/stageA.json'))['winner']
VIEWS, FOLDS, SEEDS, BUDGET = ['D', 'DM'], [1, 2, 3], [17, 29, 43, 59, 71], 403
NEW, OLD = ['tabular', 'pooled_notab', f'{W}_notab'], ['pooled', W]
DIRS = {'reg': ('fits_F', 'fits_B'), 'cls': ('fits_F2', 'fits_T2')}[a.task]
NAMES = ('rmse', 'auroc', 'ap', f'hits_top{BUDGET}') if a.task == 'reg' else ('ap', 'auroc', f'hits_top{BUDGET}')
PRIMARY = 'rmse' if a.task == 'reg' else 'ap'

R = {}
for d, arms in zip(DIRS, (NEW, OLD)):
    for p in glob.glob(f'{HERE}/{d}/v5_*.json'):
        r = json.load(open(p))
        if r['arm'] in arms and r['view'] in VIEWS: R[(r['view'], r['arm'], r['fold'], r['seed'])] = r
ARMS = NEW + OLD
need = [(v, m, f, s) for v in VIEWS for m in ARMS for f in FOLDS for s in SEEDS]
miss = [k for k in need if k not in R]; assert not miss, f'{len(miss)} of {len(need)} fits missing, e.g. {miss[:3]}'
for k in need: assert R[k].get('task', 'reg') == a.task, k
order = {f: R[('D', 'tabular', f, 17)]['cve'] for f in FOLDS}
cves = [c for f in FOLDS for c in order[f]]
Y = np.concatenate([R[('D', 'tabular', f, 17)]['actual'] for f in FOLDS]); HI = (Y >= .1).astype(int)
assert len(cves) == 8053 and HI.sum() == 62, (len(cves), HI.sum())
for k in need: assert R[k]['cve'] == order[k[2]], k
P = {(v, m, s): np.concatenate([R[(v, m, f, s)]['prediction'] for f in FOLDS]) for v in VIEWS for m in ARMS for s in SEEDS}
comp = json.load(open(COMP))['component_by_cve']; grp = pd.factorize(pd.Series([comp[c] for c in cves]))[0]; NG = grp.max() + 1


def metrics(p, w=None):
    w = np.ones(len(p)) if w is None else w
    o = np.argsort(-p, kind='stable'); wo = w[o]; before = np.cumsum(wo) - wo
    hits = float((HI[o] * np.minimum(wo, np.maximum(0, BUDGET - before))).sum())
    m = dict(rmse=float(np.sqrt(np.sum(w * (p - Y) ** 2) / w.sum())), auroc=roc_auc_score(HI, p, sample_weight=w),
             ap=average_precision_score(HI, p, sample_weight=w), **{f'hits_top{BUDGET}': hits})
    return np.array([m[n] for n in NAMES])


T = []
for v in VIEWS:
    for m in ARMS:
        per = np.array([metrics(P[(v, m, s)]) for s in SEEDS])
        T.append(dict(view=v, arm=m, **dict(zip(NAMES, per.mean(0))), **{f'{PRIMARY}_sd_seeds': float(per[:, NAMES.index(PRIMARY)].std(ddof=1))},
                      median_epoch=float(np.median([R[(v, m, f, s)]['epoch'] for f in FOLDS for s in SEEDS]))))
T = pd.DataFrame(T)


def chunk(seed, nb, k1, k0):
    rng = np.random.default_rng(seed); out = []
    for _ in range(nb):
        w = rng.multinomial(NG, np.full(NG, 1 / NG))[grp].astype(float)
        if (w * HI).sum() == 0: continue
        c = rng.multinomial(len(SEEDS), np.full(len(SEEDS), 1 / len(SEEDS))); d = np.zeros(len(NAMES))
        for s, n in zip(SEEDS, c):
            if n: d += n / len(SEEDS) * (metrics(P[k1 + (s,)], w) - metrics(P[k0 + (s,)], w))
        out.append(d)
    return out


def interval(k1, k0, primary):
    b = np.array(sum(Parallel(n_jobs=40)(delayed(chunk)(s, a.draws // 40, k1, k0) for s in np.random.SeedSequence(6029).spawn(40)), []))
    pt = np.mean([metrics(P[k1 + (s,)]) - metrics(P[k0 + (s,)]) for s in SEEDS], 0); rows = []
    for i, m in enumerate(NAMES):
        lo, hi = float(np.percentile(b[:, i], 2.5)), float(np.percentile(b[:, i], 97.5))
        better, worse = (hi < 0, lo > 0) if m == 'rmse' else (lo > 0, hi < 0)
        rows.append(dict(primary=primary and m == PRIMARY, contrast=f'{k1[1]} ({k1[0]}) - {k0[1]} ({k0[0]})', metric=m, difference=float(pt[i]),
                         low=lo, high=hi, reading='better' if better else 'worse' if worse else 'no established difference'))
    return rows


I = []
for v in VIEWS:
    I += interval((v, 'pooled'), (v, 'tabular'), True) + interval((v, W), (v, 'tabular'), True)
    I += interval((v, f'{W}_notab'), (v, 'pooled_notab'), True)
    I += interval((v, W), (v, f'{W}_notab'), False) + interval((v, 'pooled'), (v, 'pooled_notab'), False)
I += interval(('DM', 'tabular'), ('D', 'tabular'), False)
I = pd.DataFrame(I)

head = I[I.primary][['contrast', 'difference', 'low', 'high', 'reading']]
label = {'reg': 'Day-60 regression (stage F with stage B)', 'cls': 'Day-60 EPSS >= 0.1, BCE head (stage F2 with T2)'}[a.task]
txt = [f'# GN01 fusion baselines: {label}', '',
       f'v5ad; folds 1-3, 8,053 assessment CVEs, 62 high; seeds {", ".join(map(str, SEEDS))}. tabular = text zeroed; *_notab = tabular zeroed. '
       f'View DM adds a has-a-Reddit-post flag through the source mask. Hits = positives within the first {BUDGET} reviews.', '',
       T.to_markdown(index=False, floatfmt='.4g'), '',
       f'## Primary contrasts ({PRIMARY}; rule fixed 00:22 CET)', '', head.to_markdown(index=False, floatfmt='.4f'), '',
       '## All contrasts (RMSE: negative favours the first arm; others: positive favours the first arm); 95% group x seed bootstrap', '',
       I.to_markdown(index=False, floatfmt='.4f')]
open(OUT / f'fusion_{a.task}.md', 'w').write('\n'.join(txt) + '\n')
json.dump({'task': a.task, 'winner': W, 'metrics': T.to_dict('records'), 'intervals': I.to_dict('records')}, open(OUT / f'fusion_{a.task}.json', 'w'), indent=1)
print('\n'.join(txt[:20]))
