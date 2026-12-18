"""HP01 evaluation (design fixed in REPORT.md section 2 before the search). Day-60 regression, view D, assessment roles
of folds 1-3 (8,053 CVEs, 62 with Day-60 EPSS >= 0.1), seeds 17, 29, 43, 59, 71; fold 3 alone also reported.
Primary: tuned rgcn - tuned pooled, tuned rgcn - tuned nodes, tuned rgcn - tuned tabular (RMSE; AUROC/AP alongside).
Secondary: tuned - default for each arm; default rgcn - default pooled / nodes / tabular; primaries on fold 3 alone.
Paired group x seed bootstrap (20,000 draws, seed 6029), as GN01 stage B. 'better' / 'worse' if the 95% interval
excludes 0, otherwise 'no established difference'. Also summarises the search (trial counts, best and default
trial, chosen configuration, re-run table, fANOVA parameter importance). Writes report/hp01.md and report/hp01.json.

    python -B -W ignore hp_evaluate.py
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); ROOT = HERE.parents[1]
COMP = ROOT / 'EPSS_TPG/05_results/08_fresh_studies/13_within_version_pooled_v1/01_reddit/v2/protocol/protocol.json'
ap = argparse.ArgumentParser(); ap.add_argument('--draws', type=int, default=20000); ap.add_argument('--out', default=None)
ap.add_argument('--seeds', type=int, nargs='*', default=[17, 29, 43, 59, 71]); a = ap.parse_args()
OUT = Path(a.out or HERE); REP = OUT / 'report'; os.makedirs(REP, exist_ok=True)
ARMS, TAGS, FOLDS, SEEDS = ['rgcn', 'nodes', 'pooled', 'tabular'], ['default', 'tuned'], [1, 2, 3], a.seeds

R = {}
for arm in ARMS:
    for tag in TAGS:
        for f in FOLDS:
            for s in SEEDS: R[(arm, tag, f, s)] = json.load(open(OUT / 'fits_final' / f'{arm}_{tag}_f{f}_s{s}.json'))
cves = [c for f in FOLDS for c in R[('pooled', 'default', f, SEEDS[0])]['cve']]
Y = np.concatenate([R[('pooled', 'default', f, SEEDS[0])]['actual'] for f in FOLDS])
assert len(cves) == 8053 and (Y >= .1).sum() == 62, (len(cves), (Y >= .1).sum())
for k, r in R.items(): assert r['cve'] == R[('pooled', 'default', k[2], SEEDS[0])]['cve'], k
P = {(arm, tag, s): np.concatenate([R[(arm, tag, f, s)]['prediction'] for f in FOLDS]) for arm in ARMS for tag in TAGS for s in SEEDS}
f3 = np.concatenate([np.full(len(R[('pooled', 'default', f, SEEDS[0])]['cve']), f == 3) for f in FOLDS])
comp = json.load(open(COMP))['component_by_cve']; grp = pd.factorize(pd.Series([comp[c] for c in cves]))[0]


def metrics(p, y, w=None):
    w = np.ones(len(p)) if w is None else w; hi = (y >= .1).astype(int)
    return np.array([np.sqrt(np.sum(w * (p - y) ** 2) / w.sum()), roc_auc_score(hi, p, sample_weight=w), average_precision_score(hi, p, sample_weight=w)])


rows = []
for scope, msk in (('folds 1-3', np.ones(len(Y), bool)), ('fold 3', f3)):
    for arm in ARMS:
        for tag in TAGS:
            per = np.array([metrics(P[(arm, tag, s)][msk], Y[msk]) for s in SEEDS]); fs = [R[(arm, tag, f, s)] for f in FOLDS for s in SEEDS]
            rows.append(dict(scope=scope, arm=arm, config=tag, rmse=per[:, 0].mean(), auroc=per[:, 1].mean(), ap=per[:, 2].mean(),
                             rmse_sd_seeds=per[:, 0].std(ddof=1) if len(SEEDS) > 1 else 0.0, params=fs[0]['params'],
                             median_epoch=float(np.median([x['epoch'] for x in fs]))))
T = pd.DataFrame(rows)


def chunk(seed, nb, p1, p0, y, g):
    rng = np.random.default_rng(seed); out = []; hi = y >= .1; ng = g.max() + 1
    for _ in range(nb):
        w = rng.multinomial(ng, np.full(ng, 1 / ng))[g].astype(float)
        if (w * hi).sum() == 0: continue
        c = rng.multinomial(len(p1), np.full(len(p1), 1 / len(p1))); d = np.zeros(3)
        for i, n in enumerate(c):
            if n: d += n / len(p1) * (metrics(p1[i], y, w) - metrics(p0[i], y, w))
        out.append(d)
    return out


def interval(k1, k0, label, primary, scope='folds 1-3'):
    msk = f3 if scope == 'fold 3' else np.ones(len(Y), bool); g = pd.factorize(grp[msk])[0]
    p1 = [P[k1 + (s,)][msk] for s in SEEDS]; p0 = [P[k0 + (s,)][msk] for s in SEEDS]
    v = np.array(sum(Parallel(n_jobs=40)(delayed(chunk)(s, a.draws // 40, p1, p0, Y[msk], g) for s in np.random.SeedSequence(6029).spawn(40)), []))
    pt = np.mean([metrics(x1, Y[msk]) - metrics(x0, Y[msk]) for x1, x0 in zip(p1, p0)], 0); out = []
    for i, m in enumerate(('rmse', 'auroc', 'ap')):
        lo, hi = float(np.percentile(v[:, i], 2.5)), float(np.percentile(v[:, i], 97.5))
        better, worse = (hi < 0, lo > 0) if m == 'rmse' else (lo > 0, hi < 0)
        out.append(dict(scope=scope, primary=primary and m == 'rmse', contrast=label, metric=m, difference=float(pt[i]), low=lo, high=hi,
                        reading='better' if better else 'worse' if worse else 'no established difference'))
    return out


I = []
for b in ('pooled', 'nodes', 'tabular'): I += interval(('rgcn', 'tuned'), (b, 'tuned'), f'tuned rgcn - tuned {b}', True)
for arm in ARMS: I += interval((arm, 'tuned'), (arm, 'default'), f'{arm}: tuned - default', False)
for b in ('pooled', 'nodes', 'tabular'): I += interval(('rgcn', 'default'), (b, 'default'), f'default rgcn - default {b}', False)
for b in ('pooled', 'nodes', 'tabular'): I += interval(('rgcn', 'tuned'), (b, 'tuned'), f'tuned rgcn - tuned {b}', False, 'fold 3')
I = pd.DataFrame(I)

# search summary
import optuna
import hp_run as HR
optuna.logging.set_verbosity(optuna.logging.WARNING)
chosen = json.load(open(REP / 'chosen.json')); Srch, Imp = [], {}
for arm in ARMS:
    st = HR.study(str(OUT), arm); ts = st.get_trials(deepcopy=False); S = optuna.trial.TrialState
    done = [t for t in ts if t.state == S.COMPLETE]
    d = [t.value for t in done if t.user_attrs.get('default')]
    Srch.append(dict(arm=arm, complete=len(done), pruned=sum(t.state == S.PRUNED for t in ts), failed=sum(t.state == S.FAIL for t in ts),
                     best_trial=min(done, key=lambda t: t.value).number, best_selection=min(t.value for t in done),
                     default_selection=d[0] if d else np.nan, chosen=chosen[arm]['chosen']['tag'],
                     chosen_rerun_selection=chosen[arm]['chosen']['mean_selection_rmse']))
    try: Imp[arm] = {k: float(v) for k, v in optuna.importance.get_param_importances(st, evaluator=optuna.importance.FanovaImportanceEvaluator(seed=6029)).items()}
    except Exception as e: Imp[arm] = {'error': str(e)}
Srch = pd.DataFrame(Srch)
cfgs = pd.DataFrame([{'arm': arm, **chosen[arm]['chosen']['cfg']} for arm in ARMS])
rerun = pd.DataFrame([dict(arm=arm, trial=c['tag'], mean_selection_rmse=c['mean_selection_rmse'], sd=float(np.std(c['runs'], ddof=1)) if len(c['runs']) > 1 else 0.0)
                      for arm in ARMS for c in chosen[arm]['candidates']])
imp = pd.DataFrame(Imp).T

txt = ['# HP01: hyperparameter tuning, Day-60 regression, view D (assessment folds 1-3; 5 seeds)', '',
       'Search: Optuna TPE on the selection roles of folds 1-2 (seed 17); top trials re-run with seeds 29/43/59; '
       'default (GN01) and tuned configuration refit on folds 1-3 x 5 seeds and scored once on the assessment roles.', '',
       '## Search', '', Srch.to_markdown(index=False, floatfmt='.6g'), '', '## Chosen configurations', '', cfgs.to_markdown(index=False, floatfmt='.4g'), '',
       '## Re-run of the top trials (selection RMSE, mean over 3 seeds x folds 1-2)', '', rerun.to_markdown(index=False, floatfmt='.6g'), '',
       '## Parameter importance (fANOVA on the search trials)', '', imp.to_markdown(floatfmt='.3f'), '',
       '## Assessment metrics', '', T.to_markdown(index=False, floatfmt='.5g'), '',
       '## Primary contrasts (RMSE; rule fixed before the search)', '', I[I.primary][['contrast', 'difference', 'low', 'high', 'reading']].to_markdown(index=False, floatfmt='.5f'), '',
       '## All contrasts (RMSE: negative favours the first; AUROC/AP: positive); 95% group x seed bootstrap', '', I.to_markdown(index=False, floatfmt='.5f')]
open(REP / 'hp01.md', 'w').write('\n'.join(txt) + '\n')
json.dump({'search': Srch.to_dict('records'), 'chosen': chosen, 'importance': Imp, 'metrics': T.to_dict('records'), 'intervals': I.to_dict('records')},
          open(REP / 'hp01.json', 'w'), indent=1, default=float)
print('\n'.join(txt[:40]))
