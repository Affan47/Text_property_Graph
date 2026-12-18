"""FR01 evaluation: production (v3) versus rebuilt (v5ad) TPG, Reddit within-version v2 folds 1-3 (CT07 / FC01 Run 1).
8,053 assessment CVEs, 62 with Day-60 EPSS >= 0.1. Per-seed metrics averaged over seeds 17, 29, 43, 59, 71. Paired 95%
intervals resample evidence groups and seed identities jointly (20,000 draws, seed 6029), as TF01 / FC01.
Contrasts were fixed in REPORT.md section 2 before any training. Reads fits/predictions.csv.gz and fits/fits.csv
(train_fr.py --assemble); writes report/REPORT_training.md and report/results.json. Official validation/test never read."""
import json, os
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent; os.makedirs(HERE / 'report', exist_ok=True)
ROOT = HERE.parents[1]
P = pd.read_csv(HERE / 'fits/predictions.csv.gz'); F = pd.read_csv(HERE / 'fits/fits.csv')
P['key'] = P.view + '_' + P.arm; F['key'] = F.view + '_' + F.arm
comp = json.load(open(ROOT / 'EPSS_TPG/05_results/08_fresh_studies/13_within_version_pooled_v1/01_reddit/v2/protocol/protocol.json'))['component_by_cve']
KEYS = sorted(P.key.unique()); SEEDS = sorted(P.seed.unique())
W = {k: P[P.key == k].pivot_table(index='cve', columns='seed', values='prediction') for k in KEYS}
cves = W[KEYS[0]].index; y = P.drop_duplicates('cve').set_index('cve').actual.loc[cves].values; hi = (y >= .1).astype(int)
for k in KEYS: assert list(W[k].index) == list(cves) and W[k].shape[1] == len(SEEDS), k
assert len(cves) == 8053 and hi.sum() == 62, (len(cves), hi.sum())
g = pd.factorize(pd.Series([comp[c] for c in cves]))[0]; G = g.max() + 1
fold_of = P.drop_duplicates('cve').set_index('cve').fold.loc[cves].values


def metrics(p, w=None, yy=None, hh=None):
    yy = y if yy is None else yy; hh = hi if hh is None else hh
    w = np.ones(len(p)) if w is None else w; e = p - yy
    return dict(rmse=float(np.sqrt(np.sum(w * e**2) / w.sum())), mae=float(np.sum(w * np.abs(e)) / w.sum()),
                auroc=float(roc_auc_score(hh, p, sample_weight=w)), ap=float(average_precision_score(hh, p, sample_weight=w)),
                top100=int(hh[np.argsort(-p, kind='stable')[:100]].sum()))


rows = []
for k in KEYS:
    per = [metrics(W[k][s].values) for s in SEEDS]; f = F[F.key == k]
    rows.append({'model': k, **{m: np.mean([x[m] for x in per]) for m in per[0]}, 'auroc_seed_range': np.ptp([x['auroc'] for x in per]),
                 'params': int(f.params.iloc[0]), 'median_epoch': f.epoch.median(), 'median_fit_s': f.seconds.median()})
T = pd.DataFrame(rows)

# per-fold AUROC/AP (descriptive; folds hold 8-36 high CVEs each)
FR = []
for k in KEYS:
    for fo in sorted(set(fold_of)):
        m = fold_of == fo
        if hi[m].sum() == 0: continue
        per = [metrics(W[k][s].values[m], yy=y[m], hh=hi[m]) for s in SEEDS]
        FR.append({'model': k, 'fold': int(fo), 'n': int(m.sum()), 'high': int(hi[m].sum()),
                   **{x: np.mean([p[x] for p in per]) for x in ('rmse', 'auroc', 'ap')}})
FR = pd.DataFrame(FR)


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


def interval(a1, a0, role, draws=20000):
    v = np.array(sum(Parallel(n_jobs=40)(delayed(chunk)(s, draws // 40, a1, a0) for s in np.random.SeedSequence(6029).spawn(40)), []))
    t1, t0 = T.set_index('model').loc[a1], T.set_index('model').loc[a0]
    return [{'role': role, 'contrast': f'{a1} minus {a0}', 'metric': m, 'difference': float(t1[m] - t0[m]),
             'low': float(np.percentile(v[:, i], 2.5)), 'high': float(np.percentile(v[:, i], 97.5))} for i, m in enumerate(('rmse', 'auroc', 'ap'))]


CONTRASTS = [('v5_fixed', 'v3_fixed', 'primary'), ('v5_orig', 'v3_orig', 'secondary'),
             ('v5_fixed', 'v5_orig', 'secondary'), ('v5_fixed', 'v5_fixed_noedges', 'secondary'),
             ('v5_fixed', 'v3_pooled', 'secondary'), ('v5_orig', 'v3_pooled', 'descriptive'),
             ('v3_fixed', 'v3_orig', 'reproduction'), ('v3_orig', 'v3_pooled', 'reproduction')]
I = []
for v in ('D', 'DM'):
    for a1, a0, role in CONTRASTS: I += interval(f'{v}_{a1}', f'{v}_{a0}', role)
I = pd.DataFrame(I)

ref = pd.DataFrame([{'model': 'FC01 saved pooled_D', 'rmse': .03567, 'auroc': .88593, 'ap': .12276, 'top100': 14.4},
                    {'model': 'FC01 saved tpg_D', 'rmse': .03636, 'auroc': .87187, 'ap': .10359, 'top100': 12.8},
                    {'model': 'FC01 saved pooled_DM', 'rmse': .03528, 'auroc': .89584, 'ap': .10651, 'top100': 14.6},
                    {'model': 'FC01 saved tpg_DM', 'rmse': .03524, 'auroc': .89363, 'ap': .11643, 'top100': 16.2}])


def verdict(view):
    r = I[(I.contrast == f'{view}_v5_fixed minus {view}_v3_fixed')].set_index('metric')
    better = r.loc['auroc', 'low'] > 0 or r.loc['ap', 'low'] > 0
    worse = r.loc['auroc', 'high'] < 0 or r.loc['ap', 'high'] < 0 or r.loc['rmse', 'low'] > 0
    return 'better' if better and not worse else 'worse' if worse and not better else 'mixed' if better and worse else 'no detectable difference'


V = {v: verdict(v) for v in ('D', 'DM')}
txt = ['# FR01 training: production v3 versus rebuilt v5ad TPG (Reddit within-version folds, 8,053 assessment CVEs, 62 high)', '',
       'Per-seed metrics averaged over seeds 17, 29, 43, 59, 71. AUROC/AP rank Day-60 EPSS >= 0.1; top100 counts high CVEs among the 100 highest predictions.', '',
       T.to_markdown(index=False, floatfmt='.5g'), '', 'Reproduction check against the saved FC01 Run 1 metrics (v3_pooled and v3_orig should match statistically; same forward computation, different initialisation order and shuffling):', '',
       ref.to_markdown(index=False, floatfmt='.5g'), '',
       'Paired differences (negative RMSE = better; positive AUROC/AP = better); 95% intervals over evidence groups and seeds, 20,000 draws, seed 6029:', '',
       I.to_markdown(index=False, floatfmt='.5g'), '', 'Per-fold metrics (descriptive):', '', FR.to_markdown(index=False, floatfmt='.5g'), '',
       f'Pre-registered primary reading (v5_fixed minus v3_fixed; better = AUROC or AP interval above 0 with no metric clearly worse): D {V["D"]}; DM {V["DM"]}.']
open(HERE / 'report/REPORT_training.md', 'w').write('\n'.join(txt) + '\n')
json.dump({'metrics': T.to_dict('records'), 'per_fold': FR.to_dict('records'), 'intervals': I.to_dict('records'), 'primary_verdict': V},
          open(HERE / 'report/results.json', 'w'), indent=1, default=float)
print('\n'.join(txt))
