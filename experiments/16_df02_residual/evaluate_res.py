"""DF02 evaluation (design fixed in REPORT.md section 2 before any full fit); DF01's evaluator (860f5452) with DF02
fits and contrasts. Assessment roles of folds 1-3 pooled (8,053 CVEs, all on one EPSS model version through day 60),
seeds 17, 29, 43, 59, 71; per anchor a in {0, 7}.
Primary metric: RMSE over all observed (CVE, day) cells for days a+1..60, mean of per-seed values.
Primary contrasts per anchor: history - persistence, rgcn_notab - history, pooled_notab - history,
rgcn_notab - pooled_notab.
Secondary: retrospective tabular arms (tabular - history, pooled - tabular, rgcn - tabular, rgcn - pooled); every other
arm - persistence; every arm DF02 - the same arm in DF01 (df01_<arm>); RMSE by target-day band; Day-60 RMSE, AUROC and AP (>= 0.1); movers (some target day differs from the last
value observed by the anchor by >= 0.01). Paired group x seed bootstrap (20,000 draws, seed 6029); 'better' / 'worse'
if the 95% interval excludes 0, otherwise 'no established difference'. Also counts fits whose selected epoch is 0
(= persistence). Writes report/df02.md and report/df02.json.

    python -B -W ignore evaluate_res.py
"""
import argparse, glob, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import forecast_res as FR
FC = FR.FC
DF01 = FC.ROOT / 'experiments/15_daily_forecast/fits'
COMP = FC.ROOT / 'EPSS_TPG/05_results/08_fresh_studies/13_within_version_pooled_v1/01_reddit/v2/protocol/protocol.json'
ap = argparse.ArgumentParser(); ap.add_argument('--draws', type=int, default=20000); ap.add_argument('--fits-dir', default=None)
ap.add_argument('--out', default=None); a_ = ap.parse_args()
FITS = Path(a_.fits_dir or HERE / 'fits'); OUT = Path(a_.out or HERE / 'report'); os.makedirs(OUT, exist_ok=True)
FOLDS, SEEDS, ARMS = [1, 2, 3], [17, 29, 43, 59, 71], list(FC.ARMS)
OLD = [f'df01_{m}' for m in ARMS]; EP0 = []
BANDS = [(1, 7), (8, 14), (15, 30), (31, 60)]

idx, S, CD = FC.load_series()
R = {f: FC.roles(f, idx, CD)['assessment'] for f in FOLDS}
cves = [c for f in FOLDS for c in R[f]['cve']]; rows = np.concatenate([R[f]['rows'] for f in FOLDS])
assert len(cves) == 8053 and all(R[f]['single'].all() for f in FOLDS)
comp = json.load(open(COMP))['component_by_cve']; grp = pd.factorize(pd.Series([comp[c] for c in cves]))[0]; NG = grp.max() + 1
Y60 = S[rows, 60]; HI = (Y60 >= .1).astype(int); assert HI.sum() == 62

P, CL = {}, {}
for an in FC.ANCHORS:
    for m in ARMS + OLD:
        for s in SEEDS:
            parts = []
            for f in FOLDS:
                n = f'{DF01}/{m[5:]}_a{an}_f{f}_s{s}' if m.startswith('df01_') else f'{FITS}/{m}_a{an}_f{f}_s{s}'
                meta = json.load(open(n + '.json')); z = np.load(n + '.npz')
                if not m.startswith('df01_'): EP0.append(dict(anchor=an, arm=m, fold=f, seed=s, epoch=meta['epoch'], epochs_run=meta['epochs_run']))
                assert meta['cve'] == R[f]['cve'] and z['pred'].shape == (len(R[f]['cve']), 60 - an), n
                parts.append(z['pred'].astype(np.float64)); CL.setdefault((an, f), z['clim'])
                assert np.array_equal(CL[(an, f)], z['clim']), n                  # climatology depends on fold and anchor only
            P[(an, m, s)] = np.concatenate(parts)
    pers = np.concatenate([FC.persistence(S[R[f]['rows']], an, CL[(an, f)].astype(np.float64)) for f in FOLDS])
    for s in SEEDS: P[(an, 'persistence', s)] = pers

Yt = {an: S[rows, an + 1:61] for an in FC.ANCHORS}; Mt = {an: ~np.isnan(Yt[an]) for an in FC.ANCHORS}
last = {an: FC.persistence(S[rows], an, np.full(60 - an, np.nan))[:, 0] for an in FC.ANCHORS}
movers = {an: (~np.isnan(last[an])) & (np.nanmax(np.abs(Yt[an] - last[an][:, None]), 1) >= .01) for an in FC.ANCHORS}
NAMES = ['rmse', 'rmse_movers'] + [f'rmse_days_{lo}_{hi}' for lo, hi in BANDS] + ['rmse_day60', 'auroc_day60', 'ap_day60']


def metrics_direct(an, p, w=None):                                                   # reference implementation (verification)
    w = np.ones(len(p)) if w is None else w; y, m = Yt[an], Mt[an]; e = np.where(m, (p - np.nan_to_num(y)) ** 2, 0)
    sse, cnt = e.sum(1), m.sum(1); out = {}
    r = lambda ww, ss, cc: float(np.sqrt(np.sum(ww * ss) / np.sum(ww * cc))) if np.sum(ww * cc) > 0 else np.nan
    out['rmse'] = r(w, sse, cnt); mv = movers[an]; out['rmse_movers'] = r(w * mv, sse, cnt)
    for lo, hi in BANDS:
        c0, c1 = max(lo, an + 1) - an - 1, hi - an
        out[f'rmse_days_{lo}_{hi}'] = r(w, e[:, c0:c1].sum(1), m[:, c0:c1].sum(1)) if c1 > c0 else np.nan
    p60 = p[:, -1]; out['rmse_day60'] = float(np.sqrt(np.sum(w * (p60 - Y60) ** 2) / w.sum()))
    out['auroc_day60'] = roc_auc_score(HI, p60, sample_weight=w); out['ap_day60'] = average_precision_score(HI, p60, sample_weight=w)
    return np.array([out[k] for k in NAMES])


def stats(an, p):
    """Per-CVE sufficient statistics of one forecast: squared-error sums and cell counts (all days, each band), day-60 value."""
    y, m = Yt[an], Mt[an]; e = np.where(m, (p - np.nan_to_num(y)) ** 2, 0)
    st = {'sse': e.sum(1), 'cnt': m.sum(1).astype(float), 'mv': movers[an].astype(float), 'p60': p[:, -1].copy()}
    for lo, hi in BANDS:
        c0, c1 = max(lo, an + 1) - an - 1, hi - an
        if c1 > c0: st[f'sse_{lo}'], st[f'cnt_{lo}'] = e[:, c0:c1].sum(1), m[:, c0:c1].sum(1).astype(float)
    return st


def metrics(st, w=None, y60=None, hi=None):
    y60 = Y60 if y60 is None else y60; hi = HI if hi is None else hi
    w = np.ones(len(st['p60'])) if w is None else w
    r = lambda ww, ss, cc: float(np.sqrt(np.sum(ww * ss) / np.sum(ww * cc))) if np.sum(ww * cc) > 0 else np.nan
    out = {'rmse': r(w, st['sse'], st['cnt']), 'rmse_movers': r(w * st['mv'], st['sse'], st['cnt'])}
    for lo, hi_ in BANDS: out[f'rmse_days_{lo}_{hi_}'] = r(w, st[f'sse_{lo}'], st[f'cnt_{lo}']) if f'sse_{lo}' in st else np.nan
    p60 = st['p60']; out['rmse_day60'] = float(np.sqrt(np.sum(w * (p60 - y60) ** 2) / w.sum()))
    out['auroc_day60'] = roc_auc_score(hi, p60, sample_weight=w); out['ap_day60'] = average_precision_score(hi, p60, sample_weight=w)
    return np.array([out[k] for k in NAMES])


Q = {k: stats(k[0], v) for k, v in P.items()}
for an in FC.ANCHORS:                                       # the sufficient statistics reproduce the direct computation
    for m_ in ('history', 'rgcn_notab', 'persistence'):
        w_ = np.random.default_rng(1).multinomial(NG, np.full(NG, 1 / NG))[grp].astype(float)
        for ww in (None, w_):
            d0, d1 = metrics_direct(an, P[(an, m_, 17)], ww), metrics(Q[(an, m_, 17)], ww)
            assert np.allclose(d0, d1, rtol=1e-10, atol=1e-12, equal_nan=True), (an, m_, d0, d1)
del P


T = []
for an in FC.ANCHORS:
    for m in ['persistence'] + ARMS + OLD:
        per = np.array([metrics(Q[(an, m, s)]) for s in (SEEDS if m != 'persistence' else SEEDS[:1])])
        T.append(dict(anchor=an, arm=m, **dict(zip(NAMES, per.mean(0))), rmse_sd_seeds=float(per[:, 0].std(ddof=1)) if len(per) > 1 else 0.0))
T = pd.DataFrame(T)
base = T[T.arm == 'persistence'].set_index('anchor').rmse; T['skill_vs_persistence'] = 1 - T.rmse / T.anchor.map(base)


def chunk(seed, nb, q1, q0, grp, NG, y60, hi):
    rng = np.random.default_rng(seed); out = []
    for _ in range(nb):
        w = rng.multinomial(NG, np.full(NG, 1 / NG))[grp].astype(float)
        if (w * hi).sum() == 0: continue
        c = rng.multinomial(len(q1), np.full(len(q1), 1 / len(q1))); d = np.zeros(len(NAMES))
        for i, n in enumerate(c):
            if n: d += n / len(q1) * (metrics(q1[i], w, y60, hi) - metrics(q0[i], w, y60, hi))
        out.append(d)
    return out


def interval(an, a1, a0, primary):
    q1, q0 = [Q[(an, a1, s)] for s in SEEDS], [Q[(an, a0, s)] for s in SEEDS]       # only the two arms go to the workers
    b = np.array(sum(Parallel(n_jobs=40)(delayed(chunk)(s, a_.draws // 40, q1, q0, grp, NG, Y60, HI)
                                         for s in np.random.SeedSequence(6029).spawn(40)), []))
    pt = np.mean([metrics(x1) - metrics(x0) for x1, x0 in zip(q1, q0)], 0); rows_ = []
    for i, k in enumerate(NAMES):
        if np.isnan(pt[i]): continue
        lo, hi = float(np.nanpercentile(b[:, i], 2.5)), float(np.nanpercentile(b[:, i], 97.5))
        better, worse = (hi < 0, lo > 0) if k.startswith('rmse') else (lo > 0, hi < 0)
        rows_.append(dict(anchor=an, primary=primary and k == 'rmse', contrast=f'{a1} - {a0}', metric=k, difference=float(pt[i]), low=lo, high=hi,
                          reading='better' if better else 'worse' if worse else 'no established difference'))
    return rows_


I = []
for an in FC.ANCHORS:
    for a1, a0 in [('history', 'persistence'), ('rgcn_notab', 'history'), ('pooled_notab', 'history'), ('rgcn_notab', 'pooled_notab')]:
        I += interval(an, a1, a0, True)
    for a1, a0 in [('tabular', 'history'), ('pooled', 'tabular'), ('rgcn', 'tabular'), ('rgcn', 'pooled')]: I += interval(an, a1, a0, False)
    for m in ARMS[1:]: I += interval(an, m, 'persistence', False)
    for m in ARMS: I += interval(an, m, f'df01_{m}', False)
I = pd.DataFrame(I)

cov = {an: dict(cves=len(cves), cells=int(Mt[an].sum()), with_value_by_anchor=int((~np.isnan(last[an])).sum()), movers=int(movers[an].sum()),
                high_day60=int(HI.sum())) for an in FC.ANCHORS}
head = I[I.primary][['anchor', 'contrast', 'difference', 'low', 'high', 'reading']]
E = pd.DataFrame(EP0); ep = E.groupby(['anchor', 'arm']).agg(fits=('epoch', 'size'), selected_epoch_0=('epoch', lambda x: int((x == 0).sum())),
                                                             median_epoch=('epoch', 'median'), max_epoch=('epoch', 'max')).reset_index()
txt = ['# DF02: residual daily EPSS forecast (starts at persistence) from day 0 or day 7 to day 60 (folds 1-3 assessment; 5 seeds)', '',
       'forecast = sigmoid(logit(persistence) + delta(inputs)); delta starts at 0. Inputs at the anchor: EPSS history of days 0..a'
       ' (all arms); description text (pooled SecureBERT or TPG+GNN rgcn, v5ad); the 53 tabular columns only in the retrospective'
       ' arms (tabular, pooled, rgcn). df01_<arm> = the same arm with DF01\'s absolute head. RMSE over observed (CVE, day) cells.', '',
       pd.DataFrame(cov).T.to_markdown(), '', T.to_markdown(index=False, floatfmt='.5g'), '',
       '## Selected epochs (epoch 0 = untrained = persistence)', '', ep.to_markdown(index=False), '',
       '## Primary contrasts (RMSE, all days a+1..60; rule fixed before the full run)', '', head.to_markdown(index=False, floatfmt='.5f'), '',
       '## All contrasts (RMSE: negative favours the first arm; AUROC/AP: positive); 95% group x seed bootstrap', '',
       I.to_markdown(index=False, floatfmt='.5f')]
open(OUT / 'df02.md', 'w').write('\n'.join(txt) + '\n')
json.dump({'coverage': cov, 'metrics': T.to_dict('records'), 'epochs': ep.to_dict('records'), 'intervals': I.to_dict('records')},
          open(OUT / 'df02.json', 'w'), indent=1)
print('\n'.join(txt[:30]))
