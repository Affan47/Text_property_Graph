"""GN01 stage A evaluation (rule fixed in REPORT.md section 3 at 21:42 CET, before any fit).
Assessment roles of folds 1-2 pooled (5,358 CVEs, 41 with Day-60 EPSS >= 0.1); per-seed metrics averaged over seeds 17, 29, 43.
Decision: the GNN type (mpnn_mean, rgcn, attn, sage) with the lowest mean rank over D/DM x RMSE/AUROC/AP; ties -> fewer parameters.
Descriptive: paired group x seed bootstrap (20,000 draws, seed 6029), knockout diagnostics, correlation with log node count.
Writes report/stageA.md and report/stageA.json.

    python -B -W ignore evaluate_gn.py --stage A
"""
import argparse, glob, json, os
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
COMP = ROOT / 'EPSS_TPG/05_results/08_fresh_studies/13_within_version_pooled_v1/01_reddit/v2/protocol/protocol.json'
GNN = ['mpnn_mean', 'rgcn', 'attn', 'sage']; ARMS = ['pooled', 'orig', 'nodes'] + GNN; VIEWS = ['D', 'DM']; SEEDS = [17, 29, 43]
ap = argparse.ArgumentParser(); ap.add_argument('--stage', default='A'); ap.add_argument('--draws', type=int, default=20000); a = ap.parse_args()
FITS = HERE / f'fits_{a.stage}'; OUT = HERE / 'report'; os.makedirs(OUT, exist_ok=True)

R = {}
for p in glob.glob(f'{FITS}/*.json'):
    r = json.load(open(p)); R[(r['view'], r['arm'], r['fold'], r['seed'])] = r
need = [(v, m, f, s) for v in VIEWS for m in ARMS for f in (1, 2) for s in SEEDS]
miss = [k for k in need if k not in R]; assert not miss, f'{len(miss)} fits missing, e.g. {miss[:3]}'


def series(view, arm, seed, key=None):
    rows = []
    for f in (1, 2):
        r = R[(view, arm, f, seed)]; p = r['prediction'] if key is None else r['knockout'][key]
        rows += list(zip(r['cve'], r['actual'], p))
    return pd.DataFrame(rows, columns=['cve', 'y', 'p']).set_index('cve')


base = series('D', 'pooled', 17); cves = base.index; y = base.y.values; hi = (y >= .1).astype(int)
assert len(cves) == 5358 and hi.sum() == 41, (len(cves), hi.sum())
P = {(v, m, s): series(v, m, s).p.loc[cves].values for v in VIEWS for m in ARMS for s in SEEDS}
comp = json.load(open(COMP))['component_by_cve']; g = pd.factorize(pd.Series([comp[c] for c in cves]))[0]; G = g.max() + 1


def metrics(p, w=None):
    w = np.ones(len(p)) if w is None else w
    return dict(rmse=float(np.sqrt(np.sum(w * (p - y) ** 2) / w.sum())), auroc=float(roc_auc_score(hi, p, sample_weight=w)),
                ap=float(average_precision_score(hi, p, sample_weight=w)))


T = []
for v in VIEWS:
    for m in ARMS:
        per = [metrics(P[(v, m, s)]) for s in SEEDS]; f = [R[(v, m, fo, s)] for fo in (1, 2) for s in SEEDS]
        T.append(dict(view=v, arm=m, **{k: float(np.mean([x[k] for x in per])) for k in per[0]},
                      params=f[0]['params'], median_epoch=float(np.median([x['epoch'] for x in f])), median_fit_s=float(np.median([x['seconds'] for x in f]))))
T = pd.DataFrame(T)

# decision rule
cells = []
for v in VIEWS:
    t = T[(T.view == v) & T.arm.isin(GNN)].set_index('arm')
    cells += [t.rmse.rank(method='average'), (-t.auroc).rank(method='average'), (-t.ap).rank(method='average')]
rank = pd.concat(cells, axis=1).mean(1).rename('mean_rank').to_frame()
rank['params'] = T[T.arm.isin(GNN)].groupby('arm').params.first()
rank = rank.sort_values(['mean_rank', 'params']); winner = rank.index[0]


def chunk(seed, nb, k1, k0):
    rng = np.random.default_rng(seed); out = []
    for _ in range(nb):
        w = rng.multinomial(G, np.full(G, 1 / G))[g].astype(float)
        if (w * hi).sum() == 0: continue
        c = rng.multinomial(len(SEEDS), np.full(len(SEEDS), 1 / len(SEEDS))); d = np.zeros(3)
        for s, n in zip(SEEDS, c):
            if n:
                m1, m0 = metrics(P[k1[:2] + (s,)], w), metrics(P[k0[:2] + (s,)], w)
                d += n / len(SEEDS) * np.array([m1['rmse'] - m0['rmse'], m1['auroc'] - m0['auroc'], m1['ap'] - m0['ap']])
        out.append(d)
    return out


def interval(v, a1, a0):
    v_ = np.array(sum(Parallel(n_jobs=40)(delayed(chunk)(s, a.draws // 40, (v, a1), (v, a0)) for s in np.random.SeedSequence(6029).spawn(40)), []))
    t = T.set_index(['view', 'arm'])
    return [dict(view=v, contrast=f'{a1} - {a0}', metric=m, difference=float(t.loc[(v, a1), m] - t.loc[(v, a0), m]),
                 low=float(np.percentile(v_[:, i], 2.5)), high=float(np.percentile(v_[:, i], 97.5))) for i, m in enumerate(('rmse', 'auroc', 'ap'))]


I = []
for v in VIEWS:
    for gnn in GNN: I += interval(v, gnn, 'nodes') + interval(v, gnn, 'pooled') + interval(v, gnn, 'orig')
    I += interval(v, 'nodes', 'pooled')
I = pd.DataFrame(I)

# knockout diagnostics
K = []
for v in VIEWS:
    for m in ['orig'] + GNN:
        fams = list(R[(v, m, 1, 17)]['knockout'])
        for fam in fams:
            sp, da, dp = [], [], []
            for s in SEEDS:
                full = P[(v, m, s)]; ko = series(v, m, s, fam).p.loc[cves].values
                sp.append(spearmanr(full, ko)[0]); mf, mk = metrics(full), metrics(ko); da.append(mk['auroc'] - mf['auroc']); dp.append(mk['ap'] - mf['ap'])
            K.append(dict(view=v, arm=m, removed=fam, spearman_full_vs_removed=float(np.mean(sp)), auroc_change=float(np.mean(da)), ap_change=float(np.mean(dp))))
K = pd.DataFrame(K)

# text-volume confound: correlation of predictions with log node count
Z = []
for v in VIEWS:
    idx = json.load(open(ROOT / f'experiments/12_full_rebuild/data/{v}/index.json')); nptr = np.asarray(idx['node_ptr']); obj = {k: i for i, k in enumerate(idx['objects'])}
    size = np.log1p(np.array([nptr[obj[idx['cve_to_object'][c]] + 1] - nptr[obj[idx['cve_to_object'][c]]] for c in cves]))
    for m in ARMS: Z.append(dict(view=v, arm=m, spearman_pred_vs_log_nodes=float(np.mean([spearmanr(P[(v, m, s)], size)[0] for s in SEEDS]))))
    Z.append(dict(view=v, arm='(target)', spearman_pred_vs_log_nodes=float(spearmanr(y, size)[0])))
Z = pd.DataFrame(Z)

txt = [f'# GN01 stage {a.stage}: GNN screening (folds 1-2, 5,358 assessment CVEs, 41 high; seeds 17, 29, 43; v5ad graphs)', '',
       'Mean of per-seed metrics. AUROC/AP rank Day-60 EPSS >= 0.1.', '', T.to_markdown(index=False, floatfmt='.5g'), '',
       '## Decision (rule fixed 21:42 CET): mean rank of the four GNN types over D/DM x RMSE/AUROC/AP', '', rank.to_markdown(floatfmt='.3g'), '',
       f'**Winner: {winner}** (goes to stage B).', '',
       '## Paired differences (descriptive): negative RMSE / positive AUROC, AP favour the first arm; 95% group x seed bootstrap', '',
       I.to_markdown(index=False, floatfmt='.5g'), '',
       '## Knockout at inference (best weights; edge family removed from the assessment graphs)', '', K.to_markdown(index=False, floatfmt='.4g'), '',
       '## Text-volume check: Spearman correlation of predictions with log node count', '', Z.to_markdown(index=False, floatfmt='.3g')]
open(OUT / f'stage{a.stage}.md', 'w').write('\n'.join(txt) + '\n')
json.dump({'metrics': T.to_dict('records'), 'rank': rank.reset_index().to_dict('records'), 'winner': winner, 'intervals': I.to_dict('records'),
           'knockout': K.to_dict('records'), 'size': Z.to_dict('records')}, open(OUT / f'stage{a.stage}.json', 'w'), indent=1)
print('\n'.join(txt))
