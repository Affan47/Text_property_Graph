"""LA02 evaluation: final versus Day-60 link counts, multisource CT05 folds, 1,531 assessment CVEs (87 high).
Per-seed metrics averaged over five seeds. Paired intervals resample evidence groups and seed identities jointly
(20,000 draws, seed 6029), as in the project's FC01 procedure. Writes report/REPORT.md and report/results.json."""
import json, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__)); os.makedirs(f'{HERE}/report', exist_ok=True)
P = pd.read_csv(f'{HERE}/fits/predictions.csv.gz'); F = pd.read_csv(f'{HERE}/fits/fits.csv')
comp = json.load(open(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'EPSS_TPG/05_results/08_fresh_studies/11_training_only_pooled_mse_v1/02_previous_multisource/protocol/protocol.json'))))['component_by_cve']
ARMS = sorted(P.arm.unique()); SEEDS = sorted(P.seed.unique())
W = {a: P[P.arm == a].pivot_table(index='cve', columns='seed', values='prediction') for a in ARMS}
cves = W[ARMS[0]].index; y = P.drop_duplicates('cve').set_index('cve').actual.loc[cves].values; hi = (y >= .1).astype(int)
g = pd.factorize(pd.Series([comp[c] for c in cves]))[0]; G = g.max() + 1


def metrics(p, w=None):
    w = np.ones(len(p)) if w is None else w
    err = p - y
    top = np.argsort(-p, kind='stable')[:100]
    return dict(rmse=float(np.sqrt(np.sum(w * err**2) / w.sum())), mae=float(np.sum(w * np.abs(err)) / w.sum()),
                auroc=float(roc_auc_score(hi, p, sample_weight=w)), ap=float(average_precision_score(hi, p, sample_weight=w)),
                top100=int(hi[top].sum()))


rows = []
for a in ARMS:
    per = [metrics(W[a][s].values) for s in SEEDS]
    rows.append({'arm': a, **{k: np.mean([m[k] for m in per]) for k in per[0]}, 'rmse_seed_range': np.ptp([m['rmse'] for m in per]),
                 'median_selected_epoch': F[F.arm == a].epoch.median()})
T = pd.DataFrame(rows)


def chunk(seed, nb, a1, a0):
    rng = np.random.default_rng(seed); out = []
    for _ in range(nb):
        w = rng.multinomial(G, np.full(G, 1 / G))[g].astype(float)
        if (w * hi).sum() == 0: continue
        c = rng.multinomial(len(SEEDS), np.full(len(SEEDS), 1 / len(SEEDS)))
        d = {k: 0.0 for k in ('rmse', 'auroc', 'ap')}
        for s, n in zip(SEEDS, c):
            if n == 0: continue
            m1 = metrics(W[a1][s].values, w); m0 = metrics(W[a0][s].values, w)
            for k in d: d[k] += n / len(SEEDS) * (m1[k] - m0[k])
        out.append([d['rmse'], d['auroc'], d['ap']])
    return out


def interval(a1, a0, draws=20000):
    ss = np.random.SeedSequence(6029).spawn(40)
    v = np.array(sum(Parallel(n_jobs=40)(delayed(chunk)(s, draws // 40, a1, a0) for s in ss), []))
    t1 = T.set_index('arm').loc[a1]; t0 = T.set_index('arm').loc[a0]
    return [{'contrast': f'{a1} minus {a0}', 'metric': k, 'difference': float(t1[k] - t0[k]),
             'low': float(np.percentile(v[:, i], 2.5)), 'high': float(np.percentile(v[:, i], 97.5)), 'valid_draws': len(v)}
            for i, k in enumerate(('rmse', 'auroc', 'ap'))]


I = []
for arm in ('S', 'D', 'DM'):
    I += interval(f'{arm}_day60', f'{arm}_final') + interval(f'{arm}_none', f'{arm}_final') + interval(f'{arm}_day60', f'{arm}_none') + interval(f'{arm}_deploy', f'{arm}_final')
I += interval('D_day60', 'S_day60') + interval('DM_day60', 'S_day60')
I = pd.DataFrame(I)
base = {}
txt = ['# LA02: link counts as of Day 60 (multisource, CT05 training-only folds, 1,531 assessment CVEs, 87 high)', '',
       'Per-seed metrics averaged over seeds 17, 29, 43, 59, 71. AUROC/AP rank Day-60 EPSS >= 0.1; top100 = high CVEs among the 100 highest predictions.', '',
       T.to_markdown(index=False, floatfmt='.5g'), '',
       'Paired differences (negative RMSE = better; positive AUROC/AP = better). 95% intervals resample evidence groups and seeds jointly, 20,000 draws, seed 6029:', '',
       I.to_markdown(index=False, floatfmt='.5g'), '', f'Reference: {base}']
open(f'{HERE}/report/REPORT.md', 'w').write('\n'.join(txt) + '\n')
json.dump({'metrics': T.to_dict('records'), 'intervals': I.to_dict('records'), 'n_cves': int(len(cves)), 'n_high': int(hi.sum()), 'groups': int(G)},
          open(f'{HERE}/report/results.json', 'w'), indent=1, default=float)
print('\n'.join(txt))
