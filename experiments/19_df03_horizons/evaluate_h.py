"""DF03 evaluation (design fixed in REPORT.md section 2 before any full fit). DF02's evaluator (5d0d33d2) extended to
six cells (start day a, horizon Z), every arm at its best setting: (0, 60) and (7, 60) from HP02-C's fits
(18_hp_sensitivity/fits/fc_<a>_<arm>_tuned_*; the history arm from DF02, which has no tuned setting); (30, 60),
(0, 90), (7, 90), (30, 90) from DF03's fits. Assessment roles of folds 1-3 pooled, seeds 17, 29, 43, 59, 71.
Evaluation CVEs per horizon: those whose EPSS model version does not change on days 1..Z (Z = 60: all 8,053; Z = 90:
7,957, the 96 fold-3 CVEs that change on days 61-90 are reported separately, RMSE only). Missing days are skipped.
Primary metric: RMSE over all observed (CVE, day) cells for days a+1..Z, mean of per-seed values.
Primary contrasts per cell: history - persistence, rgcn_notab - history, pooled_notab - history, rgcn_notab - pooled_notab.
Secondary: retrospective tabular arms (tabular - history, pooled - tabular, rgcn - tabular, rgcn - pooled); every other
arm - persistence; RMSE by target-day band (1-7, 8-14, 15-30, 31-60, 61-90); Day-60 RMSE, AUROC, AP (>= 0.1); for
Z = 90 also Day-90 RMSE, AUROC, AP on CVEs with a day-90 score; movers (some target day differs from the last value
observed by day a by >= 0.01). Paired group x seed bootstrap (20,000 draws, seed 6029); 'better' / 'worse' if the 95%
interval excludes 0. Also counts fits whose selected epoch is 0 (= persistence). Check: the (0, 60) and (7, 60)
persistence and history metrics equal DF02's report/df02.json. Writes report/df03.md and report/df03.json.

    python -B -W ignore evaluate_h.py
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import forecast_h as FH
FC = FH.FC
DF02 = FC.ROOT / 'experiments/16_df02_residual'; HP02 = FC.ROOT / 'experiments/18_hp_sensitivity/fits'
COMP = FC.ROOT / 'EPSS_TPG/05_results/08_fresh_studies/13_within_version_pooled_v1/01_reddit/v2/protocol/protocol.json'
ap = argparse.ArgumentParser(); ap.add_argument('--draws', type=int, default=20000); ap.add_argument('--fits-dir', default=None)
ap.add_argument('--out', default=None); ap.add_argument('--cells', default='all'); a_ = ap.parse_args()
FITS = Path(a_.fits_dir or HERE / 'fits'); OUT = Path(a_.out or HERE / 'report'); os.makedirs(OUT, exist_ok=True)
FOLDS, SEEDS, ARMS = [1, 2, 3], [17, 29, 43, 59, 71], list(FH.ARMS)
CELLS = FH.REUSED_CELLS + FH.CELLS if a_.cells == 'all' else [tuple(int(x) for x in c.split(',')) for c in a_.cells.split(';')]
BANDS = [(1, 7), (8, 14), (15, 30), (31, 60), (61, 90)]

idx, S, CD = FH.load_series()
comp = json.load(open(COMP))['component_by_cve']
EV, ALLA = {}, {}                                         # per horizon: evaluation rows (version-stable through Z), positions
for Z in sorted({Z for _, Z in CELLS}):
    R = {f: FH.roles(f, idx, CD, Z)['assessment'] for f in FOLDS}
    cves = [c for f in FOLDS for c in R[f]['cve']]; single = np.concatenate([R[f]['single'] for f in FOLDS])
    assert len(cves) == 8053 and int((~single).sum()) == (0 if Z == 60 else 96)
    rows = np.concatenate([R[f]['rows'] for f in FOLDS]); keep = np.flatnonzero(single)
    g = pd.factorize(pd.Series([comp[cves[i]] for i in keep]))[0]
    EV[Z] = dict(R=R, cves=cves, rows=rows, keep=keep, grp=g, NG=g.max() + 1, changing=np.flatnonzero(~single))

P, CL, EP0, OTHER = {}, {}, [], []
for an, Z in CELLS:
    ev = EV[Z]
    for m in ARMS:
        for s in SEEDS:
            parts = []
            for f in FOLDS:
                n = (f'{FITS}/{m}_a{an}_h{Z}_f{f}_s{s}' if (an, Z) not in FH.REUSED_CELLS else
                     f'{DF02}/fits/{m}_a{an}_f{f}_s{s}' if m == 'history' else f'{HP02}/fc_{an}_{m}_tuned_f{f}_s{s}')
                meta = json.load(open(n + '.json')); z = np.load(n + '.npz')
                EP0.append(dict(cell=f'{an}->{Z}', arm=m, fold=f, seed=s, epoch=meta['epoch'], epochs_run=meta['epochs_run']))
                assert meta['cve'] == ev['R'][f]['cve'] and z['pred'].shape == (len(ev['R'][f]['cve']), Z - an), n
                parts.append(z['pred'].astype(np.float64)); CL.setdefault((an, Z, f), z['clim'])
                assert np.array_equal(CL[(an, Z, f)], z['clim']), n          # climatology depends on fold and cell only
            P[(an, Z, m, s)] = np.concatenate(parts)
    pers = np.concatenate([FC.persistence(S[ev['R'][f]['rows']], an, CL[(an, Z, f)].astype(np.float64)) for f in FOLDS])
    for s in SEEDS: P[(an, Z, 'persistence', s)] = pers

ARMSP = ['persistence'] + ARMS


def cell_data(an, Z):
    ev = EV[Z]; rows = ev['rows'][ev['keep']]
    Y = S[rows, an + 1:Z + 1]; M = ~np.isnan(Y); last = FC.persistence(S[rows], an, np.full(Z - an, np.nan))[:, 0]
    mv = (~np.isnan(last)) & (np.nanmax(np.abs(Y - last[:, None]), 1) >= .01)
    y60 = S[rows, 60]; y90 = S[rows, 90]; o90 = ~np.isnan(y90)
    return dict(Y=Y, M=M, mv=mv, y60=y60, hi60=(y60 >= .1).astype(int), y90=np.nan_to_num(y90), o90=o90.astype(float),
                hi90=(np.nan_to_num(y90) >= .1).astype(int), last=last)


CDATA = {c: cell_data(*c) for c in CELLS}


def names(an, Z):
    n = ['rmse', 'rmse_movers'] + [f'rmse_days_{lo}_{hi}' for lo, hi in BANDS if hi > an and lo <= Z] + ['rmse_day60', 'auroc_day60', 'ap_day60']
    return n + (['rmse_day90', 'auroc_day90', 'ap_day90'] if Z == 90 else [])


def stats(an, Z, p):
    """Per-CVE sufficient statistics of one forecast (evaluation CVEs only)."""
    cd = CDATA[(an, Z)]; p = p[EV[Z]['keep']]; e = np.where(cd['M'], (p - np.nan_to_num(cd['Y'])) ** 2, 0)
    st = {'sse': e.sum(1), 'cnt': cd['M'].sum(1).astype(float), 'mv': cd['mv'].astype(float), 'p60': p[:, 60 - an - 1].copy()}
    if Z == 90: st['p90'] = p[:, -1].copy()
    for lo, hi in BANDS:
        c0, c1 = max(lo, an + 1) - an - 1, min(hi, Z) - an
        if c1 > c0: st[f'sse_{lo}'], st[f'cnt_{lo}'] = e[:, c0:c1].sum(1), cd['M'][:, c0:c1].sum(1).astype(float)
    return st


def metrics(an, Z, st, w=None, cd=None):
    cd = CDATA[(an, Z)] if cd is None else cd; w = np.ones(len(st['p60'])) if w is None else w
    r = lambda ww, ss, cc: float(np.sqrt(np.sum(ww * ss) / np.sum(ww * cc))) if np.sum(ww * cc) > 0 else np.nan
    out = {'rmse': r(w, st['sse'], st['cnt']), 'rmse_movers': r(w * st['mv'], st['sse'], st['cnt'])}
    for lo, hi in BANDS:
        if f'sse_{lo}' in st: out[f'rmse_days_{lo}_{hi}'] = r(w, st[f'sse_{lo}'], st[f'cnt_{lo}'])
    out['rmse_day60'] = float(np.sqrt(np.sum(w * (st['p60'] - cd['y60']) ** 2) / w.sum()))
    out['auroc_day60'] = roc_auc_score(cd['hi60'], st['p60'], sample_weight=w); out['ap_day60'] = average_precision_score(cd['hi60'], st['p60'], sample_weight=w)
    if Z == 90:
        w9 = w * cd['o90']; out['rmse_day90'] = float(np.sqrt(np.sum(w9 * (st['p90'] - cd['y90']) ** 2) / w9.sum()))
        out['auroc_day90'] = roc_auc_score(cd['hi90'], st['p90'], sample_weight=w9); out['ap_day90'] = average_precision_score(cd['hi90'], st['p90'], sample_weight=w9)
    return np.array([out[k] for k in names(an, Z)])


def metrics_direct(an, Z, p):                                     # reference implementation (verification, unweighted)
    cd = CDATA[(an, Z)]; p = p[EV[Z]['keep']]; m = cd['M']; y = cd['Y']
    out = {'rmse': float(np.sqrt(np.mean((p[m] - y[m]) ** 2)))}
    mm = m & cd['mv'][:, None]; out['rmse_movers'] = float(np.sqrt(np.mean((p[mm] - y[mm]) ** 2)))
    for lo, hi in BANDS:
        c0, c1 = max(lo, an + 1) - an - 1, min(hi, Z) - an
        if c1 > c0: mb = m[:, c0:c1]; out[f'rmse_days_{lo}_{hi}'] = float(np.sqrt(np.mean((p[:, c0:c1][mb] - y[:, c0:c1][mb]) ** 2)))
    p60 = p[:, 60 - an - 1]; out['rmse_day60'] = float(np.sqrt(np.mean((p60 - cd['y60']) ** 2)))
    out['auroc_day60'] = roc_auc_score(cd['hi60'], p60); out['ap_day60'] = average_precision_score(cd['hi60'], p60)
    if Z == 90:
        o = cd['o90'] > 0; p90 = p[o, -1]; out['rmse_day90'] = float(np.sqrt(np.mean((p90 - cd['y90'][o]) ** 2)))
        out['auroc_day90'] = roc_auc_score(cd['hi90'][o], p90); out['ap_day90'] = average_precision_score(cd['hi90'][o], p90)
    return np.array([out[k] for k in names(an, Z)])


Q = {k: stats(k[0], k[1], v) for k, v in P.items()}
for an, Z in CELLS:                                              # sufficient statistics reproduce the direct computation
    for m_ in ('history', 'rgcn_notab', 'persistence'):
        assert np.allclose(metrics_direct(an, Z, P[(an, Z, m_, 17)]), metrics(an, Z, Q[(an, Z, m_, 17)]), rtol=1e-10, atol=1e-12, equal_nan=True), (an, Z, m_)

# the 96 CVEs whose version changes on days 61-90 (horizon 90): RMSE only, reported apart
for an, Z in CELLS:
    if Z != 90: continue
    ch = EV[Z]['changing']; rows = EV[Z]['rows'][ch]; Y = S[rows, an + 1:Z + 1]; M = ~np.isnan(Y)
    for m in ARMSP:
        v = [float(np.sqrt(np.mean((P[(an, Z, m, s)][ch][M] - Y[M]) ** 2))) for s in (SEEDS if m != 'persistence' else SEEDS[:1])]
        OTHER.append(dict(cell=f'{an}->{Z}', arm=m, cves=len(ch), rmse_all_days=float(np.mean(v)),
                          rmse_days_61_90=float(np.mean([np.sqrt(np.nanmean((P[(an, Z, m, s)][ch][:, 60 - an:] - Y[:, 60 - an:]) ** 2)) for s in (SEEDS if m != 'persistence' else SEEDS[:1])]))))
del P

T = []
for an, Z in CELLS:
    for m in ARMSP:
        per = np.array([metrics(an, Z, Q[(an, Z, m, s)]) for s in (SEEDS if m != 'persistence' else SEEDS[:1])])
        T.append(dict(cell=f'{an}->{Z}', start_day=an, horizon=Z, arm=m, **dict(zip(names(an, Z), per.mean(0))),
                      rmse_sd_seeds=float(per[:, 0].std(ddof=1)) if len(per) > 1 else 0.0))
T = pd.DataFrame(T)
base = T[T.arm == 'persistence'].set_index('cell').rmse; T['skill_vs_persistence'] = 1 - T.rmse / T.cell.map(base)

old = json.load(open(DF02 / 'report/df02.json'))['metrics']                    # reused cells: DF02's persistence and history
for r in old:
    if r['arm'] not in ('persistence', 'history') or (r['anchor'], 60) not in CELLS: continue
    t = T[(T.cell == f'{r["anchor"]}->60') & (T.arm == r['arm'])].iloc[0]
    for k in ('rmse', 'rmse_movers', 'rmse_day60', 'auroc_day60', 'ap_day60'):
        assert abs(t[k] - r[k]) < 1e-12, (r['anchor'], r['arm'], k, t[k], r[k])


def chunk(seed, nb, an, Z, q1, q0, grp, NG, cd):
    rng = np.random.default_rng(seed); out = []
    for _ in range(nb):
        w = rng.multinomial(NG, np.full(NG, 1 / NG))[grp].astype(float)
        if (w * cd['hi60']).sum() == 0 or (Z == 90 and (w * cd['o90'] * cd['hi90']).sum() == 0): continue
        c = rng.multinomial(len(q1), np.full(len(q1), 1 / len(q1))); d = np.zeros(len(names(an, Z)))
        for i, n in enumerate(c):
            if n: d += n / len(q1) * (metrics(an, Z, q1[i], w, cd) - metrics(an, Z, q0[i], w, cd))
        out.append(d)
    return out


def interval(an, Z, a1, a0, primary):
    q1, q0 = [Q[(an, Z, a1, s)] for s in SEEDS], [Q[(an, Z, a0, s)] for s in SEEDS]
    ev = EV[Z]; cd = CDATA[(an, Z)]
    b = np.array(sum(Parallel(n_jobs=40)(delayed(chunk)(s, a_.draws // 40, an, Z, q1, q0, ev['grp'], ev['NG'], cd)
                                         for s in np.random.SeedSequence(6029).spawn(40)), []))
    pt = np.mean([metrics(an, Z, x1) - metrics(an, Z, x0) for x1, x0 in zip(q1, q0)], 0); rows_ = []
    for i, k in enumerate(names(an, Z)):
        if np.isnan(pt[i]): continue
        lo, hi = float(np.nanpercentile(b[:, i], 2.5)), float(np.nanpercentile(b[:, i], 97.5))
        better, worse = (hi < 0, lo > 0) if k.startswith('rmse') else (lo > 0, hi < 0)
        rows_.append(dict(cell=f'{an}->{Z}', primary=primary and k == 'rmse', contrast=f'{a1} - {a0}', metric=k, difference=float(pt[i]),
                          low=lo, high=hi, reading='better' if better else 'worse' if worse else 'no established difference'))
    return rows_


I = []
for an, Z in CELLS:
    for a1, a0 in [('history', 'persistence'), ('rgcn_notab', 'history'), ('pooled_notab', 'history'), ('rgcn_notab', 'pooled_notab')]:
        I += interval(an, Z, a1, a0, True)
    for a1, a0 in [('tabular', 'history'), ('pooled', 'tabular'), ('rgcn', 'tabular'), ('rgcn', 'pooled')]: I += interval(an, Z, a1, a0, False)
    for m in ARMS[1:]: I += interval(an, Z, m, 'persistence', False)
    print(f'intervals done for cell {an}->{Z}', flush=True)
I = pd.DataFrame(I)

cov = {f'{an}->{Z}': dict(cves=len(EV[Z]['keep']), cells=int(CDATA[(an, Z)]['M'].sum()), with_value_by_start=int((~np.isnan(CDATA[(an, Z)]['last'])).sum()),
                          movers=int(CDATA[(an, Z)]['mv'].sum()), high_day60=int(CDATA[(an, Z)]['hi60'].sum()),
                          high_day90=int((CDATA[(an, Z)]['hi90'] * CDATA[(an, Z)]['o90']).sum()) if Z == 90 else None,
                          day90_missing=int((CDATA[(an, Z)]['o90'] == 0).sum()) if Z == 90 else None) for an, Z in CELLS}
head = I[I.primary][['cell', 'contrast', 'difference', 'low', 'high', 'reading']]
E = pd.DataFrame(EP0); ep = E.groupby(['cell', 'arm']).agg(fits=('epoch', 'size'), selected_epoch_0=('epoch', lambda x: int((x == 0).sum())),
                                                           median_epoch=('epoch', 'median'), max_epoch=('epoch', 'max')).reset_index()
short = T[['cell', 'arm', 'rmse', 'skill_vs_persistence', 'rmse_movers', 'rmse_day60', 'auroc_day60', 'ap_day60'] +
          [c for c in ('rmse_day90', 'auroc_day90', 'ap_day90') if c in T]]
bands = T[['cell', 'arm'] + [c for c in T if c.startswith('rmse_days_')]]
txt = ['# DF03: daily EPSS forecast from start day 0, 7 or 30 to day 60 or day 90 (folds 1-3 assessment; 5 seeds)', '',
       'Every arm at its best setting (HP01 choice; history: DF02 settings). Residual design: forecast = sigmoid(logit(persistence) + delta(inputs)), delta starts at 0. Inputs at the start day a:'
       ' EPSS history of days 0..a (all arms); description text (pooled SecureBERT or TPG+GNN rgcn, v5ad); the 53 tabular columns'
       ' only in the retrospective arms (tabular, pooled, rgcn). Cells 0->60 and 7->60 are HP02-C\'s fits (history: DF02). RMSE over observed'
       ' (CVE, day) cells; horizon 90 evaluates the 7,957 CVEs without an EPSS version change on days 1-90.', '',
       '## Coverage', '', pd.DataFrame(cov).T.to_markdown(), '',
       '## Main metrics (mean of 5 seeds)', '', short.to_markdown(index=False, floatfmt='.5g'), '',
       '## RMSE by target-day band', '', bands.to_markdown(index=False, floatfmt='.5g'), '',
       '## Selected epochs (epoch 0 = untrained = persistence)', '', ep.to_markdown(index=False), '',
       '## Primary contrasts (RMSE, all target days; rule fixed before the full run)', '', head.to_markdown(index=False, floatfmt='.5f'), '',
       '## The 96 CVEs whose EPSS version changes on days 61-90 (horizon 90; not in the evaluation above)', '',
       pd.DataFrame(OTHER).to_markdown(index=False, floatfmt='.5g'), '',
       '## All contrasts (RMSE: negative favours the first arm; AUROC/AP: positive); 95% group x seed bootstrap', '',
       I.to_markdown(index=False, floatfmt='.5f')]
open(OUT / 'df03.md', 'w').write('\n'.join(txt) + '\n')
json.dump({'coverage': cov, 'metrics': T.to_dict('records'), 'epochs': ep.to_dict('records'), 'intervals': I.to_dict('records'),
           'version_changing_61_90': OTHER, 'code': FH.CODE}, open(OUT / 'df03.json', 'w'), indent=1)
print('\n'.join(txt[:40]))
