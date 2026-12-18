"""HP02 evaluation (design fixed in REPORT.md section 2 before the full run). Assessment roles of folds 1-3 (8,053 CVEs,
62 high), seeds 17, 29, 43, 59, 71; paired group x seed bootstrap (20,000 draws, seed 6029).
Cells: A regression DM (primary RMSE); B classification D and DM (primary AP, as GN01 T2); C DF02 forecast day 0 and
day 7 (primary RMSE over (CVE, day) cells; Day-60 AUROC/AP alongside).
Per cell: <model> tuned - default (every model type, rgcn included); rgcn - <baseline> default; rgcn - <baseline> tuned
(rgcn = the existing GN01/DF02 default fits); and "best settings": every model type with its own
HP01 choice (rgcn_tuned - <baseline>_tuned). In C also the DF02
text contrasts with default, tuned and best settings.
Reading: 'better'/'worse' if the 95% interval excludes 0 (lower RMSE/log loss, higher AUROC/AP is better).
Tuning 'helps' a baseline in a cell if tuned - default is better on the cell's primary metric; a GNN conclusion
'changes' if the reading of rgcn - baseline differs between the default and the tuned baseline.
Writes report/hp02.md and report/hp02.json.

    python -B -W ignore sens_evaluate.py
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path.insert(0, str(HERE))
COMP = ROOT / 'EPSS_TPG/05_results/08_fresh_studies/13_within_version_pooled_v1/01_reddit/v2/protocol/protocol.json'
G1, DF2 = ROOT / 'experiments/14_gnn_redesign', ROOT / 'experiments/16_df02_residual/fits'
ap_ = argparse.ArgumentParser(); ap_.add_argument('--draws', type=int, default=20000); ap_.add_argument('--fits-dir', default=None)
ap_.add_argument('--out', default=None); ap_.add_argument('--seeds', type=int, nargs='*', default=[17, 29, 43, 59, 71]); a = ap_.parse_args()
FITS = Path(a.fits_dir or HERE / 'fits'); OUT = Path(a.out or HERE / 'report'); os.makedirs(OUT, exist_ok=True)
FOLDS, SEEDS, BASE = [1, 2, 3], a.seeds, ['nodes', 'pooled', 'tabular']
comp = json.load(open(COMP))['component_by_cve']
NAMES = ['rmse', 'auroc', 'ap', 'logloss']
LOWER = {'rmse', 'logloss'}


def m_ab(p, y, w):
    hi = (y >= .1).astype(int); q = np.clip(p, 1e-6, 1 - 1e-6)
    return np.array([np.sqrt(np.sum(w * (p - y) ** 2) / w.sum()), roc_auc_score(hi, p, sample_weight=w),
                     average_precision_score(hi, p, sample_weight=w), -np.sum(w * (hi * np.log(q) + (1 - hi) * np.log(1 - q))) / w.sum()])


def m_c(st, y60, w):
    hi = (y60 >= .1).astype(int)
    return np.array([np.sqrt(np.sum(w * st['sse']) / np.sum(w * st['cnt'])), roc_auc_score(hi, st['p60'], sample_weight=w),
                     average_precision_score(hi, st['p60'], sample_weight=w), np.nan])


def chunk(seed, nb, x1, x0, y, g, kind):
    rng = np.random.default_rng(seed); out = []; hi = y >= .1; ng = g.max() + 1; f = m_ab if kind == 'ab' else m_c
    for _ in range(nb):
        w = rng.multinomial(ng, np.full(ng, 1 / ng))[g].astype(float)
        if (w * hi).sum() == 0: continue
        c = rng.multinomial(len(x1), np.full(len(x1), 1 / len(x1))); d = np.zeros(4)
        for i, n in enumerate(c):
            if n: d += n / len(x1) * (f(x1[i], y, w) - f(x0[i], y, w))
        out.append(d)
    return out


def interval(cell, label, x1, x0, y, g, kind, primary_metric):
    v = np.array(sum(Parallel(n_jobs=40)(delayed(chunk)(s, a.draws // 40, x1, x0, y, g, kind) for s in np.random.SeedSequence(6029).spawn(40)), []))
    f = m_ab if kind == 'ab' else m_c; one = np.ones(len(y))
    pt = np.mean([f(u, y, one) - f(z, y, one) for u, z in zip(x1, x0)], 0); rows = []
    for i, m in enumerate(NAMES):
        if np.isnan(pt[i]): continue
        lo, hi = float(np.percentile(v[:, i], 2.5)), float(np.percentile(v[:, i], 97.5))
        better, worse = (hi < 0, lo > 0) if m in LOWER else (lo > 0, hi < 0)
        rows.append(dict(cell=cell, contrast=label, metric=m, primary=m == primary_metric, difference=float(pt[i]), low=lo, high=hi,
                         reading='better' if better else 'worse' if worse else 'no established difference'))
    return rows


def load_json(p):
    r = json.load(open(p)); return r


I, M = [], []
# ---- A and B: per-CVE predictions --------------------------------------------------------------------------------
for part, view in (('reg', 'DM'), ('cls', 'D'), ('cls', 'DM')):
    cell = f'{part} {view}'; prim = 'rmse' if part == 'reg' else 'ap'
    gdir = G1 / ('fits_B' if part == 'reg' else 'fits_T2')
    P, ref = {}, None
    for s in SEEDS:
        rs = [load_json(gdir / f'v5_{view}_rgcn_f{f}_s{s}.json') for f in FOLDS]
        P[('rgcn', s)] = np.concatenate([r['prediction'] for r in rs])
        if ref is None: ref = [c for r in rs for c in r['cve']]; Y = np.concatenate([r['actual'] for r in rs])
        assert [c for r in rs for c in r['cve']] == ref
        for b in BASE:
            for tag in ('default', 'tuned'):
                rs = [load_json(FITS / f'{part}_{view}_{b}_{tag}_f{f}_s{s}.json') for f in FOLDS]
                assert [c for r in rs for c in r['cve']] == ref, (part, view, b, tag, s)
                P[(f'{b}_{tag}', s)] = np.concatenate([r['prediction'] for r in rs])
        rs = [load_json(FITS / f'{part}_{view}_rgcn_tuned_f{f}_s{s}.json') for f in FOLDS]
        assert [c for r in rs for c in r['cve']] == ref, (part, view, 'rgcn_tuned', s)
        P[('rgcn_tuned', s)] = np.concatenate([r['prediction'] for r in rs])
    assert len(ref) == 8053 and (Y >= .1).sum() == 62
    g = pd.factorize(pd.Series([comp[c] for c in ref]))[0]; one = np.ones(len(Y))
    for k in ['rgcn', 'rgcn_tuned'] + [f'{b}_{t}' for b in BASE for t in ('default', 'tuned')]:
        per = np.array([m_ab(P[(k, s)], Y, one) for s in SEEDS]); M.append(dict(cell=cell, arm=k, **dict(zip(NAMES, per.mean(0)))))
    X = lambda k: [P[(k, s)] for s in SEEDS]
    I += interval(cell, 'rgcn: tuned - default', X('rgcn_tuned'), X('rgcn'), Y, g, 'ab', prim)
    for b in BASE:
        I += interval(cell, f'{b}: tuned - default', X(f'{b}_tuned'), X(f'{b}_default'), Y, g, 'ab', prim)
        I += interval(cell, f'rgcn - {b} (default)', X('rgcn'), X(f'{b}_default'), Y, g, 'ab', prim)
        I += interval(cell, f'rgcn - {b} (tuned)', X('rgcn'), X(f'{b}_tuned'), Y, g, 'ab', prim)
        I += interval(cell, f'rgcn - {b} (best settings)', X('rgcn_tuned'), X(f'{b}_tuned'), Y, g, 'ab', prim)

# ---- C: DF02 forecast, per-CVE sufficient statistics ----------------------------------------------------------------
sys.path.insert(0, str(ROOT / "experiments/16_df02_residual")); import forecast_res as FR
FC = FR.FC
idx, S, CD = FC.load_series(); R = {f: FC.roles(f, idx, CD)['assessment'] for f in FOLDS}
cves = [c for f in FOLDS for c in R[f]['cve']]; rows = np.concatenate([R[f]['rows'] for f in FOLDS])
Y60 = S[rows, 60]; g = pd.factorize(pd.Series([comp[c] for c in cves]))[0]; one = np.ones(len(cves))
for an in (0, 7):
    cell = f'forecast day {an}'; Yt = S[rows, an + 1:61]; Mt = ~np.isnan(Yt); Q = {}

    def stats(p):
        e = np.where(Mt, (p - np.nan_to_num(Yt)) ** 2, 0); return {'sse': e.sum(1), 'cnt': Mt.sum(1).astype(float), 'p60': p[:, -1].copy()}
    for s in SEEDS:
        for arm in ('history', 'rgcn_notab', 'rgcn', 'pooled_notab', 'pooled', 'tabular'):
            Q[(arm, s)] = stats(np.concatenate([np.load(DF2 / f'{arm}_a{an}_f{f}_s{s}.npz')['pred'].astype(np.float64) for f in FOLDS]))
            for f in FOLDS: assert json.load(open(DF2 / f'{arm}_a{an}_f{f}_s{s}.json'))['cve'] == R[f]['cve']
        for arm in ('rgcn_notab', 'rgcn', 'pooled_notab', 'pooled', 'tabular'):
            parts = []
            for f in FOLDS:
                nm = f'fc_{an}_{arm}_tuned_f{f}_s{s}'; assert load_json(FITS / f'{nm}.json')['cve'] == R[f]['cve']
                parts.append(np.load(FITS / f'{nm}.npz')['pred'].astype(np.float64))
            Q[(f'{arm}_tuned', s)] = stats(np.concatenate(parts))
    for k in sorted({k[0] for k in Q}):
        per = np.array([m_c(Q[(k, s)], Y60, one) for s in SEEDS]); M.append(dict(cell=cell, arm=k, **dict(zip(NAMES, per.mean(0)))))
    X = lambda k: [Q[(k, s)] for s in SEEDS]
    for arm in ('rgcn_notab', 'rgcn', 'pooled_notab', 'pooled', 'tabular'):
        I += interval(cell, f'{arm}: tuned - default', X(f'{arm}_tuned'), X(arm), Y60, g, 'c', 'rmse')
    for a1, b in (('rgcn_notab', 'pooled_notab'), ('rgcn', 'pooled'), ('rgcn', 'tabular')):
        I += interval(cell, f'{a1} - {b} (best settings)', X(f'{a1}_tuned'), X(f'{b}_tuned'), Y60, g, 'c', 'rmse')
    for b in ('rgcn_notab', 'pooled_notab', 'tabular'):
        I += interval(cell, f'{b} - history (best settings)', X(f'{b}_tuned'), X('history'), Y60, g, 'c', 'rmse')
    for a1, b in (('rgcn_notab', 'pooled_notab'), ('history', 'pooled_notab'), ('history', 'tabular'), ('rgcn', 'pooled'), ('rgcn', 'tabular')):
        for tag, kb in (('default', b), ('tuned', f'{b}_tuned')):
            if a1 == 'history': I += interval(cell, f'{b} - history ({tag})', X(kb), X('history'), Y60, g, 'c', 'rmse')
            else: I += interval(cell, f'{a1} - {b} ({tag})', X(a1), X(kb), Y60, g, 'c', 'rmse')

I = pd.DataFrame(I); M = pd.DataFrame(M)
P_ = I[I.primary].copy()
helps = P_[P_.contrast.str.endswith('tuned - default')][['cell', 'contrast', 'difference', 'low', 'high', 'reading']]
pairs = []
for cell in P_.cell.unique():
    d = P_[P_.cell == cell].set_index('contrast')
    for c in d.index:
        if c.endswith('(default)'):
            t = c.replace('(default)', '(tuned)')
            if t in d.index:
                bs = c.replace('(default)', '(best settings)'); hb = bs in d.index
                pairs.append(dict(cell=cell, contrast=c.replace(' (default)', ''), with_default=f"{d.loc[c, 'difference']:+.5f} {d.loc[c, 'reading']}",
                                  with_tuned=f"{d.loc[t, 'difference']:+.5f} {d.loc[t, 'reading']}", changes=d.loc[c, 'reading'] != d.loc[t, 'reading'],
                                  all_best=f"{d.loc[bs, 'difference']:+.5f} {d.loc[bs, 'reading']}" if hb else '',
                                  changes_all_best=(d.loc[c, 'reading'] != d.loc[bs, 'reading']) if hb else None))
pairs = pd.DataFrame(pairs)
best = P_[P_.contrast.str.endswith('(best settings)')][['cell', 'contrast', 'difference', 'low', 'high', 'reading']]
txt = ['# HP02: HP01-tuned baseline configurations on the other tasks (assessment folds 1-3; 5 seeds)', '',
       'Primary metric per cell: RMSE (regression DM, forecast) or AP (classification). rgcn = the existing GN01/DF02 default fits; <model>_tuned = refit with its HP01 choice.', '',
       '## Does tuning help the baselines? (tuned - default, primary metric)', '', helps.to_markdown(index=False, floatfmt='.5f'), '',
       '## Every model type with its best (HP01-chosen) setting (primary metric)', '', best.to_markdown(index=False, floatfmt='.5f'), '',
       '## Do the GNN / text conclusions change? (primary metric: all default; rgcn default vs tuned baseline; all best settings)', '',
       pairs.to_markdown(index=False), '',
       '## Metrics (mean of 5 seeds)', '', M.to_markdown(index=False, floatfmt='.5g'), '',
       '## All contrasts (RMSE/log loss: negative favours the first; AUROC/AP: positive); 95% group x seed bootstrap', '',
       I.to_markdown(index=False, floatfmt='.5f')]
open(OUT / 'hp02.md', 'w').write('\n'.join(txt) + '\n')
json.dump({'metrics': M.to_dict('records'), 'intervals': I.to_dict('records'), 'helps': helps.to_dict('records'),
           'best_settings': best.to_dict('records'), 'conclusions': pairs.to_dict('records')}, open(OUT / 'hp02.json', 'w'), indent=1, default=float)
print('\n'.join(txt[:16 + len(helps) + len(best) + len(pairs)]))
