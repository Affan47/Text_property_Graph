"""TF01 evaluation: original versus fixed TPG, with edge-free and pooled controls, Reddit within-version folds.
8,053 assessment CVEs, 62 with Day-60 EPSS >= 0.1. Per-seed metrics averaged over five seeds. Paired 95% intervals
resample evidence groups and seed identities jointly (20,000 draws, seed 6029). Writes report/REPORT.md and results.json."""
import json, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__)); os.makedirs(f'{HERE}/report', exist_ok=True)
P = pd.read_csv(f'{HERE}/fits/predictions.csv.gz'); F = pd.read_csv(f'{HERE}/fits/fits.csv')
P['key'] = P.view + '_' + P.arm; F['key'] = F.view + '_' + F.arm
comp = json.load(open(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'EPSS_TPG/05_results/08_fresh_studies/13_within_version_pooled_v1/01_reddit/v2/protocol/protocol.json'))))['component_by_cve']
KEYS = sorted(P.key.unique()); SEEDS = sorted(P.seed.unique())
W = {k: P[P.key == k].pivot_table(index='cve', columns='seed', values='prediction') for k in KEYS}
cves = W[KEYS[0]].index; y = P.drop_duplicates('cve').set_index('cve').actual.loc[cves].values; hi = (y >= .1).astype(int)
for k in KEYS: assert list(W[k].index) == list(cves) and W[k].shape[1] == len(SEEDS)
g = pd.factorize(pd.Series([comp[c] for c in cves]))[0]; G = g.max() + 1


def metrics(p, w=None):
    w = np.ones(len(p)) if w is None else w; e = p - y
    return dict(rmse=float(np.sqrt(np.sum(w * e**2) / w.sum())), mae=float(np.sum(w * np.abs(e)) / w.sum()),
                auroc=float(roc_auc_score(hi, p, sample_weight=w)), ap=float(average_precision_score(hi, p, sample_weight=w)),
                top100=int(hi[np.argsort(-p, kind='stable')[:100]].sum()))


rows = []
for k in KEYS:
    per = [metrics(W[k][s].values) for s in SEEDS]; f = F[F.key == k]
    rows.append({'model': k, **{m: np.mean([x[m] for x in per]) for m in per[0]}, 'auroc_seed_range': np.ptp([x['auroc'] for x in per]),
                 'params': int(f.params.iloc[0]), 'median_epoch': f.epoch.median(), 'median_fit_s': f.seconds.median()})
T = pd.DataFrame(rows)


def chunk(seed, nb, a1, a0):
    rng = np.random.default_rng(seed); out = []
    for _ in range(nb):
        w = rng.multinomial(G, np.full(G, 1 / G))[g].astype(float)
        if (w * hi).sum() == 0: continue
        c = rng.multinomial(len(SEEDS), np.full(len(SEEDS), 1 / len(SEEDS))); d = np.zeros(3)
        for s, n in zip(SEEDS, c):
            if n:
                m1, m0 = metrics(W[a1][s].values, w), metrics(W[a0][s].values, w)
                d += n / len(SEEDS) * np.array([m1['rmse'] - m0['rmse'], m1['auroc'] - m0['auroc'], m1['ap'] - m0['ap']])
        out.append(d)
    return out


def interval(a1, a0, draws=20000):
    v = np.array(sum(Parallel(n_jobs=40)(delayed(chunk)(s, draws // 40, a1, a0) for s in np.random.SeedSequence(6029).spawn(40)), []))
    t1, t0 = T.set_index('model').loc[a1], T.set_index('model').loc[a0]
    return [{'contrast': f'{a1} minus {a0}', 'metric': m, 'difference': float(t1[m] - t0[m]),
             'low': float(np.percentile(v[:, i], 2.5)), 'high': float(np.percentile(v[:, i], 97.5))} for i, m in enumerate(('rmse', 'auroc', 'ap'))]


I = []
for v in ('D', 'DM'):
    for a1, a0 in (('fixed', 'orig'), ('orig', 'orig_noedges'), ('fixed', 'fixed_noedges'), ('fixed_noedges', 'orig_noedges'),
                   ('orig', 'pooled'), ('fixed', 'pooled'), ('fixed_noedges', 'pooled'), ('orig_noedges', 'pooled')):
        I += interval(f'{v}_{a1}', f'{v}_{a0}')
I = pd.DataFrame(I)
ref = pd.DataFrame([{'model': 'FC01 saved pooled_D', 'rmse': .03567, 'auroc': .88593, 'ap': .12276, 'top100': 14.4},
                    {'model': 'FC01 saved tpg_D', 'rmse': .03636, 'auroc': .87187, 'ap': .10359, 'top100': 12.8},
                    {'model': 'FC01 saved pooled_DM', 'rmse': .03528, 'auroc': .89584, 'ap': .10651, 'top100': 14.6},
                    {'model': 'FC01 saved tpg_DM', 'rmse': .03524, 'auroc': .89363, 'ap': .11643, 'top100': 16.2}])
txt = ['# TF01: original versus fixed TPG (Reddit within-version folds, 8,053 assessment CVEs, 62 high)', '',
       'Per-seed metrics averaged over seeds 17, 29, 43, 59, 71. AUROC/AP rank Day-60 EPSS >= 0.1; top100 counts high CVEs among the 100 highest predictions.', '',
       T.to_markdown(index=False, floatfmt='.5g'), '', 'Reproduction check against the saved FC01 Run 1 metrics (same folds and seeds):', '',
       ref.to_markdown(index=False, floatfmt='.5g'), '',
       'Paired differences (negative RMSE = better; positive AUROC/AP = better); 95% intervals over evidence groups and seeds, 20,000 draws, seed 6029:', '',
       I.to_markdown(index=False, floatfmt='.5g')]
open(f'{HERE}/report/REPORT.md', 'w').write('\n'.join(txt) + '\n')
json.dump({'metrics': T.to_dict('records'), 'intervals': I.to_dict('records')}, open(f'{HERE}/report/results.json', 'w'), indent=1, default=float)
print('\n'.join(txt))
