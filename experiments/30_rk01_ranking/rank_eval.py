"""RK01: can the Day-60 estimates RANK the test CVEs, even though the numbers are wrong?

Reads only saved outputs: the test predictions of every RC01 (Reddit) and MG01 (multisource) fit, for the Day-60
regression (task reg) and the direct >= 0.1 classifier (task cls), seeds 17/29/43/59/71. Trains nothing.

Reference class: observed Day-60 EPSS >= 0.1 ("high"). The ranking needs no threshold: sort test CVEs by the
model's output, highest first (ties by ascending CVE ID, as the RC01/MG01 evaluators do).
Metrics per fit, then the mean over the five seeds:
  AUROC  - chance that a random high CVE is ranked above a random other CVE (0.5 = random order);
  AP     - average precision for high CVEs (random order = the share of high CVEs);
  R@5%, R@10% - share of all high CVEs found in the top 5% / 10% of the list (random order = 5% / 10%);
  hits@5% - number of high CVEs in the top 5%;  top-k hits as in the evaluators (Reddit top 100, multisource top 50);
  Spearman - rank correlation with the actual Day-60 score over all test CVEs (descriptive, no interval);
  mean actual Day-60 EPSS of the top 5% (descriptive).
Reference rankings: random order; CVSS base score (the standardized column as stored, missing = imputed mean, exactly as
the RC01/MG01 classification references).
Intervals: paired bootstrap as RC01/MG01 - Reddit resamples evidence components (stage-1 cve_component_map.json),
multisource resamples CVEs (one CVE per group); seeds are resampled; 20,000 draws, seed 6029. One common set of draws is
used for every model, so every difference is paired. 'better'/'worse' when the 95% interval excludes 0.
Comparisons: each model (ranked estimate and direct classifier) against random and against CVSS; ranked regression
against the direct classifier (same view and model); TPG + R-GCN against pooled text, TPG (no MP) and structured only (as the evaluators' primary set) in every view;
added texts (DM - D; multisource also DU - D, DMU - D, DMU - DM) for every model.
Writes report/rk01.json and report/rk01.md.

    python -B -W ignore rank_eval.py [--draws N]
"""
import argparse, json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; CA = ROOT / 'experiments'
RC, MG, KV, MT = CA / '22_rc01_official_test', CA / '25_mg01_multisource_gnn', CA / '20_kev_classification', CA / '24_mt01_multisource_tpg'
COMP = ROOT / 'EPSS_TPG/05_results/03_dataset_analysis/02_reddit_dataset/04_premodeling_gates_v1/stage1_sanitization/cve_component_map.json'
ap_ = argparse.ArgumentParser(); ap_.add_argument('--draws', type=int, default=20000); a = ap_.parse_args()
OUT = HERE / 'report'; OUT.mkdir(exist_ok=True)
SEEDS = [17, 29, 43, 59, 71]
ARMS = ['tabular', 'pooled_notab', 'nodes_notab', 'rgcn_notab', 'pooled', 'nodes', 'rgcn']
VIEWS = {'reddit': ['D', 'DM'], 'multisource': ['D', 'DM', 'DU', 'DMU']}
PAIRS = {'reddit': [('DM', 'D')], 'multisource': [('DM', 'D'), ('DU', 'D'), ('DMU', 'D'), ('DMU', 'DM')]}
PRIMARY = [('rgcn', 'pooled'), ('rgcn', 'nodes'), ('rgcn', 'tabular'), ('rgcn_notab', 'pooled_notab')]
MET = ['auroc', 'ap', 'r05', 'r10']
CHUNK = 500; NCH = a.draws // CHUNK


def load(ds):
    if ds == 'reddit':
        lab = np.load(RC / 'data/labels.npz'); lp = {c: i for i, c in enumerate(lab['cve'].tolist())}
        test = json.load(open(KV / 'data/roles.json'))['test']
        y = lab['y60'][[lp[c] for c in test]].astype(float)
        comp = json.load(open(COMP)); _, g = np.unique([comp[c] for c in test], return_inverse=True)
        z = np.load(KV / 'data/structured.npz', allow_pickle=True); X = z['X']; fits, topk = RC / 'fits', 100
    else:
        lab = json.load(open(MT / 'data/labels.json')); test = json.load(open(MT / 'data/roles.json'))['test']
        y = np.array([lab[c]['y60'] for c in test], float); g = np.arange(len(test))
        z = np.load(MT / 'data/structured.npz', allow_pickle=True); X = z['X60']; fits, topk = MG / 'fits', 50
    assert test == sorted(test)                                   # list order = ascending CVE ID -> stable ties by ID
    nm = [str(s) for s in z['names']]; pos = {c: i for i, c in enumerate(z['ids'].tolist())}
    cvss = X[[pos[c] for c in test], nm.index('cvss_score_standardized')].astype(float)
    P = {}
    for task in ('reg', 'cls'):
        for v in VIEWS[ds]:
            for r in ARMS:
                js = [json.load(open(fits / f'{task}_{v}_{r}_s{s}.json')) for s in SEEDS]
                assert all(j['test_cve'] == test for j in js)
                P[task, v, r] = np.array([j['test_prediction'] for j in js], float)
    return test, y, g.astype(int), cvss, P, topk


def prep(p):
    order = np.lexsort((np.arange(len(p)), -p))                  # descending score, ties by ascending ID
    ps = p[order]; starts = np.r_[0, np.flatnonzero(np.diff(ps) != 0) + 1]
    return order, starts


def fast(p, t, W):
    """AUROC, AP (sklearn definitions, ties grouped), R@5%, R@10% for every row of the weight matrix W (draws x n)."""
    order, starts = prep(p); Wo = W[:, order]; T = t[order]
    bp = np.add.reduceat(Wo * T, starts, axis=1); bn = np.add.reduceat(Wo * ~T, starts, axis=1)
    cp, cn = np.cumsum(bp, 1), np.cumsum(bn, 1); Pw, Nw = cp[:, -1], cn[:, -1]
    with np.errstate(invalid='ignore', divide='ignore'):
        auc = ((cp - 0.5 * bp) * bn).sum(1) / (Pw * Nw)
        prec = np.where(cp + cn > 0, cp / (cp + cn), 0.); apv = (bp * prec).sum(1) / Pw
        c = np.cumsum(Wo, 1); tot = c[:, -1:]; out = [auc, apv]
        for q in (0.05, 0.10):
            inc = np.clip(q * tot - (c - Wo), 0, Wo)                # weight of each item inside the top q share
            out.append((inc * T).sum(1) / Pw)
    return np.stack(out, 1)


def draws(ds_idx, ch, g, ns):
    rng = np.random.default_rng(np.random.SeedSequence([6029, ds_idx]).spawn(NCH)[ch])
    ng = g.max() + 1; W = rng.multinomial(ng, np.full(ng, 1 / ng), size=CHUNK)[:, g].astype(float)
    K = rng.multinomial(ns, np.full(ns, 1 / ns), size=CHUNK) / ns
    return W, K


def combined(ds_idx, ch, g, t, preds):
    """Seed-resampled metric for one model (preds: seeds x n) on one chunk of draws -> CHUNK x 4."""
    W, K = draws(ds_idx, ch, g, len(SEEDS))
    if len(preds) == 1: return fast(preds[0], t, W)
    M = np.stack([fast(p, t, W) for p in preds], 0)             # seeds x CHUNK x 4
    return np.einsum('bs,sbm->bm', K, M)


def point(p, y, t, topk):
    order, _ = prep(p); n = len(p); one = np.ones((1, n))
    f = fast(p, t, one)[0]; top5 = order[:int(np.floor(0.05 * n))]
    return dict(auroc=float(f[0]), ap=float(f[1]), r05=float(f[2]), r10=float(f[3]), hits05=float(f[2] * t.sum()),
                hits10=float(f[3] * t.sum()), topk=int(t[order[:topk]].sum()), spearman=float(spearmanr(p, y)[0]),
                top5_mean=float(y[top5].mean()), check_auc=float(roc_auc_score(t, p)), check_ap=float(average_precision_score(t, p)))


def capture(p, t, grid):
    order, _ = prep(p); hit = np.cumsum(t[order]) / t.sum(); n = len(p)
    k = np.clip(np.round(grid * n).astype(int), 0, n)
    return np.r_[0., hit][k]


def main():
    res = {}
    grid = np.linspace(0, 1, 201)
    for di, ds in enumerate(('reddit', 'multisource')):
        test, y, g, cvss, P, topk = load(ds); t = y >= .1; n = len(y)
        models = {('cvss',): cvss[None, :]}
        models.update({k: v for k, v in P.items()})
        keys = list(models)
        # bootstrap: per model, CHUNK x 4 per chunk, joined over chunks
        jobs = [(k, ch) for k in keys for ch in range(NCH)]
        outs = Parallel(n_jobs=60, batch_size=4)(delayed(combined)(di, ch, g, t, models[k]) for k, ch in jobs)
        B = {k: np.concatenate([outs[i] for i, (kk, ch) in enumerate(jobs) if kk == k], 0) for k in keys}
        # random-order references per draw (AUROC 0.5, AP = weighted share of high, R@q = q)
        prev = np.concatenate([(lambda W: (W * t).sum(1) / W.sum(1))(draws(di, ch, g, len(SEEDS))[0]) for ch in range(NCH)])
        rand = np.stack([np.full(len(prev), .5), prev, np.full(len(prev), .05), np.full(len(prev), .10)], 1)

        def ci(x):
            x = x[~np.isnan(x).any(1)]; return np.percentile(x, 2.5, 0), np.percentile(x, 97.5, 0), len(x)

        def diff(x1, x0, label, kind):
            d = x1 - x0; lo, hi, nd = ci(d); rows = []
            for i, m in enumerate(MET):
                rows.append(dict(kind=kind, contrast=label, metric=m, low=float(lo[i]), high=float(hi[i]), draws=int(nd),
                                 reading='better' if lo[i] > 0 else 'worse' if hi[i] < 0 else 'no established difference'))
            return rows

        # point estimates (unweighted, mean over seeds)
        rows = []
        pc = point(cvss, y, t, topk)
        lo, hi, _ = ci(B[('cvss',)])
        rows.append(dict(task='ref', view='-', arm='cvss', **pc, **{f'{m}_low': float(lo[i]) for i, m in enumerate(MET)},
                         **{f'{m}_high': float(hi[i]) for i, m in enumerate(MET)}))
        for (task, v, r), ps in P.items():
            per = [point(p, y, t, topk) for p in ps]
            mean = {k: float(np.mean([d[k] for d in per])) for k in per[0]}
            lo, hi, _ = ci(B[(task, v, r)])
            rows.append(dict(task=task, view=v, arm=r, **mean, **{f'{m}_low': float(lo[i]) for i, m in enumerate(MET)},
                             **{f'{m}_high': float(hi[i]) for i, m in enumerate(MET)}))
        # comparisons
        C = []
        for (task, v, r) in P:
            if task == 'cls':
                C += diff(B[('cls', v, r)], rand, f'{v}: {r} classifier - random', 'cls_vs_random')
                C += diff(B[('cls', v, r)], B[('cvss',)], f'{v}: {r} classifier - CVSS', 'cls_vs_cvss')
                continue
            C += diff(B[('reg', v, r)], rand, f'{v}: {r} - random', 'vs_random')
            C += diff(B[('reg', v, r)], B[('cvss',)], f'{v}: {r} - CVSS', 'vs_cvss')
            C += diff(B[('reg', v, r)], B[('cls', v, r)], f'{v}: {r} regression - classifier', 'reg_vs_cls')
        C += diff(B[('cvss',)], rand, 'CVSS - random', 'vs_random')
        for v in VIEWS[ds]:
            for r1, r0 in PRIMARY:
                C += diff(B[('reg', v, r1)], B[('reg', v, r0)], f'{v}: {r1} - {r0}', 'model')
        for v1, v0 in PAIRS[ds]:
            for r in ARMS:
                C += diff(B[('reg', v1, r)], B[('reg', v0, r)], f'{r}: {v1} - {v0}', 'views')
        # capture curves (share of high CVEs found against share of the list reviewed; mean over seeds) for the figure
        cur = {'cvss': capture(cvss, t, grid).tolist()}
        for (task, v, r), ps in P.items():
            cur[f'{task} {v} {r}'] = np.mean([capture(p, t, grid) for p in ps], 0).tolist()
        # check the fast implementation against sklearn and the evaluators' stored values
        chk = max(max(abs(x['auroc'] - x['check_auc']), abs(x['ap'] - x['check_ap'])) for x in rows)
        rep = json.load(open(RC / 'report/rc01.json' if ds == 'reddit' else MG / 'report/mg01.json'))['regression']
        ev = max(max(abs(next(x for x in rows if x['task'] == 'reg' and x['view'] == e['view'] and x['arm'] == e['arm'])[m] - e[m])
                     for m in ('auroc', 'ap', 'spearman')) for e in rep)
        tk = max(abs(next(x for x in rows if x['task'] == 'reg' and x['view'] == e['view'] and x['arm'] == e['arm'])['topk']
                     - e['top100' if ds == 'reddit' else 'topk']) for e in rep)
        res[ds] = dict(n=n, high=int(t.sum()), prevalence=float(t.mean()), test_mean=float(y.mean()), topk=topk,
                       unit='evidence component' if ds == 'reddit' else 'CVE', groups=int(g.max() + 1),
                       draws=int(len(B[('cvss',)])), rows=rows, contrasts=C, grid=grid.tolist(), curves=cur,
                       check=dict(max_abs_vs_sklearn=float(chk), max_abs_vs_evaluator=float(ev), max_topk_diff=float(tk)))
        print(ds, 'checks', res[ds]['check'])
    json.dump(res, open(OUT / 'rk01.json', 'w'), indent=1)
    # markdown summary
    L = ['# RK01 ranking of the Day-60 estimates (test)', '']
    for ds, R in res.items():
        L += [f"## {ds}: {R['n']} test CVEs, {R['high']} high (share {R['prevalence']:.4f}); bootstrap unit {R['unit']}, {R['draws']} draws", '',
              '| task | view | arm | Spearman | AUROC [95%] | AP [95%] | R@5% [95%] | hits@5% | R@10% | top-k hits | mean actual top 5% |',
              '|---|---|---|---:|---|---|---|---:|---:|---:|---:|']
        for x in R['rows']:
            L.append(f"| {x['task']} | {x['view']} | {x['arm']} | {x['spearman']:.3f} | {x['auroc']:.3f} [{x['auroc_low']:.3f}, {x['auroc_high']:.3f}] | "
                     f"{x['ap']:.3f} [{x['ap_low']:.3f}, {x['ap_high']:.3f}] | {x['r05']:.3f} [{x['r05_low']:.3f}, {x['r05_high']:.3f}] | "
                     f"{x['hits05']:.1f} | {x['r10']:.3f} | {x['topk']} | {x['top5_mean']:.4f} |")
        L += ['', '| kind | comparison | metric | 95% interval | reading |', '|---|---|---|---|---|']
        L += [f"| {c['kind']} | {c['contrast']} | {c['metric']} | [{c['low']:+.4f}, {c['high']:+.4f}] | {c['reading']} |" for c in R['contrasts']]
        L.append('')
    (OUT / 'rk01.md').write_text('\n'.join(L))


if __name__ == '__main__':
    main()
