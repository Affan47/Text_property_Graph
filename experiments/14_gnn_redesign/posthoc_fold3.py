"""Post-hoc (not pre-registered): stage B contrasts on fold 3 alone (the fold not used to choose rgcn), same bootstrap."""
import glob, json, sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from joblib import Parallel, delayed
H = sys.argv[1]; ROOT = H + '/../..'
COMP = ROOT + '/EPSS_TPG/05_results/08_fresh_studies/13_within_version_pooled_v1/01_reddit/v2/protocol/protocol.json'
SEEDS = [17, 29, 43, 59, 71]; R = {}
for p in glob.glob(f'{H}/fits_B/*_f3_*.json'):
    r = json.load(open(p)); R[(r['graphs'], r['view'], r['arm'], r['seed'])] = r
cves = R[('v5', 'D', 'pooled', 17)]['cve']; Y = np.asarray(R[('v5', 'D', 'pooled', 17)]['actual']); hi = Y >= .1
assert len(cves) == 2695 and hi.sum() == 21
for r in R.values(): assert r['cve'] == cves
comp = json.load(open(COMP))['component_by_cve']; grp = pd.factorize(pd.Series([comp[c] for c in cves]))[0]; NG = grp.max() + 1
P = {k: np.asarray(r['prediction']) for k, r in R.items()}
def met(p, w): return np.array([np.sqrt(np.sum(w * (p - Y) ** 2) / w.sum()), roc_auc_score(hi, p, sample_weight=w), average_precision_score(hi, p, sample_weight=w)])
def chunk(seed, nb, k1, k0):
    rng = np.random.default_rng(seed); out = []
    for _ in range(nb):
        w = rng.multinomial(NG, np.full(NG, 1 / NG))[grp].astype(float)
        if (w * hi).sum() == 0: continue
        c = rng.multinomial(5, np.full(5, .2)); d = np.zeros(3)
        for s, n in zip(SEEDS, c):
            if n: d += n / 5 * (met(P[k1 + (s,)], w) - met(P[k0 + (s,)], w))
        out.append(d)
    return out
rows = []
for g in ('v5', 'v3'):
    for v in ('D', 'DM'):
        for a0 in ('nodes', 'pooled', 'rgcn_shuffled'):
            k1, k0 = (g, v, 'rgcn'), (g, v, a0)
            b = np.array(sum(Parallel(n_jobs=40)(delayed(chunk)(s, 500, k1, k0) for s in np.random.SeedSequence(6029).spawn(40)), []))
            pt = np.mean([met(P[k1 + (s,)], np.ones(len(Y))) - met(P[k0 + (s,)], np.ones(len(Y))) for s in SEEDS], 0)
            for i, m in enumerate(('rmse', 'auroc', 'ap')):
                rows.append(dict(graphs=g, view=v, contrast=f'rgcn - {a0}', metric=m, difference=pt[i], low=np.percentile(b[:, i], 2.5), high=np.percentile(b[:, i], 97.5)))
D = pd.DataFrame(rows); print(D.to_markdown(index=False, floatfmt='.4f'))
json.dump(rows, open(f'{H}/report/stageB_fold3_posthoc.json', 'w'), indent=1)
