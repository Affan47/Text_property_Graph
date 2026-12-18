"""MF01 evaluation on the multisource TEST role (651 CVEs, MT01 / PS05), forecasts made by every fit in its own
training run. Reddit DF04's evaluator (evaluate_t.py) on the multisource data: same metrics, bands, movers, Day-60/Day-90
metrics, primary rule and contrasts.
Evaluation CVEs per horizon Z: test CVEs without an EPSS model-version change on days 1..Z (all 651 test CVEs are v4 from
day 0 to day 90); changing ones would be reported apart.
Primary metric: RMSE over observed (CVE, day) cells for days a+1..Z, mean of per-seed values.
Primary contrasts per cell (DF03/DF04 rule): history - persistence, rgcn_notab - history, pooled_notab - history,
rgcn_notab - pooled_notab. Secondary: tabular - history, pooled - tabular, rgcn - tabular, rgcn - pooled; every arm -
persistence. Paired CVE x seed bootstrap (20,000 draws, seed 6029): the resampling unit is the CVE, because the earlier pipeline's
multisource split groups are cve_identity:<CVE>.
Also: Reddit DF04's official-test RMSE and skill for the same cell and arm next to the multisource values, and
selected-epoch counts.
Writes report/mf01.md and report/mf01.json.

    python -B -W ignore evaluate_mf.py [--fits-dir DIR] [--out DIR] [--draws N]
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import forecast_m as FM
FT = FM.FT
FC, ROOT = FT.FC, FM.ROOT
DF04 = ROOT / 'experiments/21_df04_official_test/report/df04.json'
ap = argparse.ArgumentParser(); ap.add_argument('--draws', type=int, default=20000); ap.add_argument('--fits-dir', default=None)
ap.add_argument('--out', default=None); a_ = ap.parse_args()
FITS = Path(a_.fits_dir or HERE / 'fits'); OUT = Path(a_.out or HERE / 'report'); os.makedirs(OUT, exist_ok=True)
SEEDS, ARMS, CELLS = [17, 29, 43, 59, 71], list(FT.ARMS), FT.CELLS
BANDS = [(1, 7), (8, 14), (15, 30), (31, 60), (61, 90)]

cves, R, S_all, CD_all, _ = FM.load_inputs(0)
tr = np.flatnonzero(R == 'test'); TC = [cves[i] for i in tr]; S, CD = S_all[tr], CD_all[tr]
EV = {}
for Z in sorted({Z for _, Z in CELLS}):
    single = ~((CD >= 1) & (CD <= Z)); keep = np.flatnonzero(single)
    g = np.arange(len(keep))                                   # CVE = resampling unit (cve_identity groups)
    EV[Z] = dict(keep=keep, grp=g, NG=g.max() + 1, changing=np.flatnonzero(~single))

P, EP0, OTHER, SEL = {}, [], [], []
for an, Z in CELLS:
    clim = None
    for m in ARMS:
        for s in SEEDS:
            n = f'{FITS}/{m}_a{an}_h{Z}_s{s}'; meta = json.load(open(n + '.json')); z = np.load(n + '.npz')
            assert meta['test_cve'] == TC and z['test'].shape == (len(TC), Z - an), n
            clim = z['clim'] if clim is None else clim; assert np.array_equal(clim, z['clim']), n     # train role and cell only
            P[(an, Z, m, s)] = z['test'].astype(np.float64)
            EP0.append(dict(cell=f'{an}->{Z}', arm=m, seed=s, epoch=meta['epoch'], epochs_run=meta['epochs_run']))
            SEL.append(dict(cell=f'{an}->{Z}', arm=m, seed=s, validation_rmse=meta['selection_rmse'], validation_rmse_persistence=meta['selection_rmse_persistence']))
    pers = FC.persistence(S, an, clim.astype(np.float64))
    for s in SEEDS: P[(an, Z, 'persistence', s)] = pers
ARMSP = ['persistence'] + ARMS


def cell_data(an, Z):
    rows = EV[Z]['keep']; Y = S[rows, an + 1:Z + 1]; M = ~np.isnan(Y); last = FC.persistence(S[rows], an, np.full(Z - an, np.nan))[:, 0]
    mv = (~np.isnan(last)) & (np.nanmax(np.abs(Y - last[:, None]), 1) >= .01)
    y60 = S[rows, 60]; y90 = S[rows, 90]; o90 = ~np.isnan(y90)
    return dict(Y=Y, M=M, mv=mv, y60=y60, hi60=(y60 >= .1).astype(int), y90=np.nan_to_num(y90), o90=o90.astype(float),
                hi90=(np.nan_to_num(y90) >= .1).astype(int), last=last)


CDATA = {c: cell_data(*c) for c in CELLS}


def names(an, Z):
    n = ['rmse', 'rmse_movers'] + [f'rmse_days_{lo}_{hi}' for lo, hi in BANDS if hi > an and lo <= Z] + ['rmse_day60', 'auroc_day60', 'ap_day60']
    return n + (['rmse_day90', 'auroc_day90', 'ap_day90'] if Z == 90 else [])


def stats(an, Z, p):
    cd = CDATA[(an, Z)]; p = p[EV[Z]['keep']]; e = np.where(cd['M'], (p - np.nan_to_num(cd['Y'])) ** 2, 0)
    st = {'sse': e.sum(1), 'cnt': cd['M'].sum(1).astype(float), 'mv': cd['mv'].astype(float), 'p60': p[:, 60 - an - 1].copy()}
    if Z == 90: st['p90'] = p[:, -1].copy()
    for lo, hi in BANDS:
        c0, c1 = max(lo, an + 1) - an - 1, min(hi, Z) - an
        if c1 > c0: st[f'sse_{lo}'], st[f'cnt_{lo}'] = e[:, c0:c1].sum(1), cd['M'][:, c0:c1].sum(1).astype(float)
    return st


def metrics(an, Z, st, w=None):
    cd = CDATA[(an, Z)]; w = np.ones(len(st['p60'])) if w is None else w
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
for an, Z in CELLS:
    for m_ in ('history', 'rgcn', 'persistence'):
        assert np.allclose(metrics_direct(an, Z, P[(an, Z, m_, 17)]), metrics(an, Z, Q[(an, Z, m_, 17)]), rtol=1e-10, atol=1e-12, equal_nan=True), (an, Z, m_)
for an, Z in CELLS:                                              # version-changing test CVEs, reported apart
    ch = EV[Z]['changing']; Y = S[ch, an + 1:Z + 1]; M = ~np.isnan(Y)
    if len(ch) == 0: OTHER.append(dict(cell=f'{an}->{Z}', arm='all', cves=0, rmse_all_days=None)); continue
    for m in ARMSP:
        ss = SEEDS if m != 'persistence' else SEEDS[:1]
        OTHER.append(dict(cell=f'{an}->{Z}', arm=m, cves=len(ch), rmse_all_days=float(np.mean([np.sqrt(np.mean((P[(an, Z, m, s)][ch][M] - Y[M]) ** 2)) for s in ss]))))
del P

T = []
for an, Z in CELLS:
    for m in ARMSP:
        per = np.array([metrics(an, Z, Q[(an, Z, m, s)]) for s in (SEEDS if m != 'persistence' else SEEDS[:1])])
        T.append(dict(cell=f'{an}->{Z}', start_day=an, horizon=Z, arm=m, **dict(zip(names(an, Z), per.mean(0))),
                      rmse_sd_seeds=float(per[:, 0].std(ddof=1)) if len(per) > 1 else 0.0))
T = pd.DataFrame(T)
base = T[T.arm == 'persistence'].set_index('cell').rmse; T['skill_vs_persistence'] = 1 - T.rmse / T.cell.map(base)
d3 = pd.DataFrame(json.load(open(DF04))['metrics'])[['cell', 'arm', 'rmse', 'skill_vs_persistence']].rename(
    columns={'rmse': 'reddit_df04_test_rmse', 'skill_vs_persistence': 'reddit_df04_test_skill'})
T = T.merge(d3, on=['cell', 'arm'], how='left')


def chunk(seed, nb, an, Z, q1, q0, grp, NG):
    rng = np.random.default_rng(seed); out = []; cd = CDATA[(an, Z)]
    for _ in range(nb):
        w = rng.multinomial(NG, np.full(NG, 1 / NG))[grp].astype(float)
        if (w * cd['hi60']).sum() == 0 or (Z == 90 and (w * cd['o90'] * cd['hi90']).sum() == 0): continue
        c = rng.multinomial(len(q1), np.full(len(q1), 1 / len(q1))); d = np.zeros(len(names(an, Z)))
        for i, n in enumerate(c):
            if n: d += n / len(q1) * (metrics(an, Z, q1[i], w) - metrics(an, Z, q0[i], w))
        out.append(d)
    return out


def interval(an, Z, a1, a0, primary):
    q1, q0 = [Q[(an, Z, a1, s)] for s in SEEDS], [Q[(an, Z, a0, s)] for s in SEEDS]
    b = np.array(sum(Parallel(n_jobs=40)(delayed(chunk)(s, a_.draws // 40, an, Z, q1, q0, EV[Z]['grp'], EV[Z]['NG'])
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

cov = {f'{an}->{Z}': dict(test_cves=len(EV[Z]['keep']), version_changing_apart=len(EV[Z]['changing']), cells=int(CDATA[(an, Z)]['M'].sum()),
                          with_value_by_start=int((~np.isnan(CDATA[(an, Z)]['last'])).sum()), movers=int(CDATA[(an, Z)]['mv'].sum()),
                          high_day60=int(CDATA[(an, Z)]['hi60'].sum()),
                          high_day90=int((CDATA[(an, Z)]['hi90'] * CDATA[(an, Z)]['o90']).sum()) if Z == 90 else None) for an, Z in CELLS}
head = I[I.primary][['cell', 'contrast', 'difference', 'low', 'high', 'reading']]
E = pd.DataFrame(EP0); ep = E.groupby(['cell', 'arm']).agg(fits=('epoch', 'size'), selected_epoch_0=('epoch', lambda x: int((x == 0).sum())),
                                                           median_epoch=('epoch', 'median'), max_epoch=('epoch', 'max')).reset_index()
sel = pd.DataFrame(SEL).groupby(['cell', 'arm']).mean(numeric_only=True).drop(columns='seed').reset_index()
short = T[['cell', 'arm', 'rmse', 'skill_vs_persistence', 'reddit_df04_test_rmse', 'reddit_df04_test_skill', 'rmse_movers', 'rmse_day60', 'auroc_day60', 'ap_day60'] +
          [c for c in ('rmse_day90', 'auroc_day90', 'ap_day90') if c in T]]
bands = T[['cell', 'arm'] + [c for c in T if c.startswith('rmse_days_')]]
txt = ['# MF01: daily EPSS forecast on the multisource test (MT01 / PS05, 651 CVEs; 5 seeds)', '',
       'Reddit DF04 design on the multisource dataset. Trained on the MT01 train role, epoch chosen on the version-stable validation CVEs (328), '
       'test forecast in the same run. Every arm at its best setting. Residual design: forecast = sigmoid(logit(persistence) + delta(inputs)); '
       'inputs at start day a: EPSS days 0..a (all arms), description text (view D; pooled or TPG+GNN rgcn, v5ad), the 53 tabular columns with '
       'URL lists as of day a, only in tabular/pooled/rgcn. RMSE over observed (CVE, day) cells of test CVEs without an EPSS version change on '
       'days 1..Z. reddit_df04_test_* = the same cell and arm on the Reddit official test (DF04).', '',
       '## Coverage (test)', '', pd.DataFrame(cov).T.to_markdown(), '',
       '## Main metrics on test (mean of 5 seeds), with Reddit DF04 test values', '', short.to_markdown(index=False, floatfmt='.5g'), '',
       '## Primary contrasts (RMSE, all target days; DF03/DF04 rule)', '', head.to_markdown(index=False, floatfmt='.5f'), '',
       '## RMSE by target-day band', '', bands.to_markdown(index=False, floatfmt='.5g'), '',
       '## Selection role (validation RMSE, mean of seeds) and selected epochs', '', sel.to_markdown(index=False, floatfmt='.5g'), '',
       ep.to_markdown(index=False), '',
       '## Version-changing test CVEs (not in the evaluation above)', '', pd.DataFrame(OTHER).to_markdown(index=False, floatfmt='.5g'), '',
       '## All contrasts (RMSE: negative favours the first arm; AUROC/AP: positive); 95% CVE x seed bootstrap', '',
       I.to_markdown(index=False, floatfmt='.5f')]
open(OUT / 'mf01.md', 'w').write('\n'.join(txt) + '\n')
json.dump({'coverage': cov, 'metrics': T.to_dict('records'), 'epochs': ep.to_dict('records'), 'selection': sel.to_dict('records'),
           'intervals': I.to_dict('records'), 'version_changing': OTHER, 'code': FM.CODE}, open(OUT / 'mf01.json', 'w'), indent=1)
print('\n'.join(txt[:30]))
