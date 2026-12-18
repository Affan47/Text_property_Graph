"""MK01 evaluation: VulnCheck KEV membership (yes/no) on the multisource TEST role (651 CVEs, 36 in KEV), predicted by every
fit in its own training run from the validation-chosen checkpoint. Reddit KV01's evaluator (evaluate_kev.py) on the
multisource data. Seeds 17, 29, 43, 59, 71. Validation (1,104 CVEs, 74 in KEV) chose the epochs and the cut-offs, so its
figures are selection-role figures only.

Decision rule: "in KEV" when the probability >= the fit's cut-off with the highest validation F1; 0.5 reported too.
Per arm and view (mean over seeds): F1 (primary), precision, recall, accuracy, confusion counts, AP, AUROC. Unfitted
references on test: "always no", CVSS base score (cut-off: max validation F1), description exploitation-phrase flag.
Contrasts: paired CVE x seed bootstrap (20,000 draws, seed 6029; the CVE is the resampling unit, because the earlier pipeline's
multisource split groups are cve_identity:<CVE>). 'better'/'worse' when the 95% interval excludes 0.
  primary (view D, F1, as KV01):  rgcn_notab - pooled_notab;  rgcn - pooled;  rgcn - tabular
  secondary: the same three in DM, DU, DMU; rgcn - nodes, rgcn_notab - nodes_notab, pooled - tabular, nodes - tabular
             in every view; for every arm DM - D, DU - D, DMU - D, DMU - DM.
Also: Reddit KV01's test row for the same view and arm (D, DM) next to the multisource values.
Writes report/mk01.md and report/mk01.json.

    python -B -W ignore evaluate_mk.py [--fits-dir DIR] [--out DIR] [--draws N]
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'experiments/17_hparam_tuning'))
import hp_model as HM                                  # thresholds() (numpy only)
KV01 = ROOT / 'experiments/20_kev_classification/report/kv01.json'
LABEL = 'listed_by_obs'                                # in VulnCheck KEV, as mk_model.LABEL
ap_ = argparse.ArgumentParser(); ap_.add_argument('--draws', type=int, default=20000); ap_.add_argument('--fits-dir', default=None)
ap_.add_argument('--out', default=None); ap_.add_argument('--seeds', type=int, nargs='*', default=[17, 29, 43, 59, 71]); a = ap_.parse_args()
FITS = Path(a.fits_dir or HERE / 'fits'); OUT = Path(a.out or HERE / 'report'); os.makedirs(OUT, exist_ok=True)
VIEWS, SEEDS = ['D', 'DM', 'DU', 'DMU'], a.seeds
ARMS = ['tabular', 'pooled_notab', 'nodes_notab', 'rgcn_notab', 'pooled', 'nodes', 'rgcn']
NAMES = ['f1', 'precision', 'recall', 'accuracy', 'ap', 'auroc']
PRIMARY = [('D', 'rgcn_notab', 'pooled_notab'), ('D', 'rgcn', 'pooled'), ('D', 'rgcn', 'tabular')]


def metrics(p, y, w, c):
    """F1, precision, recall, accuracy at cut-off c (predicted yes when p >= c), then AP and AUROC; weights w."""
    f = (p >= c).astype(float)
    tp, fp, fn = np.sum(w * f * y), np.sum(w * f * (1 - y)), np.sum(w * (1 - f) * y); tn = np.sum(w) - tp - fp - fn
    pr = tp / (tp + fp) if tp + fp else 0.; rc = tp / (tp + fn) if tp + fn else 0.
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.
    return np.array([f1, pr, rc, (tp + tn) / np.sum(w), average_precision_score(y, p, sample_weight=w), roc_auc_score(y, p, sample_weight=w)])


def confusion(p, y, c):
    f = p >= c; t = y == 1
    return dict(tp=int((f & t).sum()), fp=int((f & ~t).sum()), fn=int((~f & t).sum()), tn=int((~f & ~t).sum()))


def chunk(seed, nb, x1, c1, x0, c0, y, g):
    rng = np.random.default_rng(seed); out = []; ng = g.max() + 1
    for _ in range(nb):
        w = rng.multinomial(ng, np.full(ng, 1 / ng))[g].astype(float)
        if (w * y).sum() == 0 or (w * (1 - y)).sum() == 0: continue
        k = rng.multinomial(len(x1), np.full(len(x1), 1 / len(x1))); d = np.zeros(len(NAMES))
        for i, n in enumerate(k):
            if n: d += n / len(x1) * (metrics(x1[i], y, w, c1[i]) - metrics(x0[i], y, w, c0[i]))
        out.append(d)
    return out


def contrast(label, x1, c1, x0, c0, y, g, primary):
    v = np.array(sum(Parallel(n_jobs=40)(delayed(chunk)(s, a.draws // 40, x1, c1, x0, c0, y, g)
                                         for s in np.random.SeedSequence(6029).spawn(40)), []))
    one = np.ones(len(y)); pt = np.mean([metrics(u, y, one, cu) - metrics(z, y, one, cz) for u, cu, z, cz in zip(x1, c1, x0, c0)], 0)
    rows = []
    for i, m in enumerate(NAMES):
        lo, hi = float(np.percentile(v[:, i], 2.5)), float(np.percentile(v[:, i], 97.5))
        rows.append(dict(contrast=label, metric=m, primary=primary and m == 'f1', difference=float(pt[i]), low=lo, high=hi,
                         reading='better' if lo > 0 else 'worse' if hi < 0 else 'no established difference'))
    return rows


def main():
    lab = json.load(open(HERE / 'data/labels.json')); roles = json.load(open(HERE / 'data/roles.json'))
    test = roles['test']; val = roles['validation']
    y = np.array([lab[c][LABEL] for c in test], float); yv = np.array([lab[c][LABEL] for c in val], float)
    g = np.arange(len(test)); one = np.ones(len(y))                # CVE = resampling unit
    P, C, F = {}, {}, {}
    for v in VIEWS:
        for r in ARMS:
            fs = [json.load(open(FITS / f'{v}_{r}_s{s}.json')) for s in SEEDS]
            for f in fs: assert f['test_cve'] == test and f['validation_cve'] == val, 'role order differs'
            P[v, r] = [np.asarray(f['test_prediction']) for f in fs]; C[v, r] = [f['thresholds']['f1_max']['cutoff'] for f in fs]; F[v, r] = fs
    rows = []
    for (v, r), ps in P.items():
        m = np.mean([metrics(p, y, one, c) for p, c in zip(ps, C[v, r])], 0)
        h = np.mean([metrics(p, y, one, .5) for p in ps], 0)
        cm = {k: float(np.mean([confusion(p, y, c)[k] for p, c in zip(ps, C[v, r])])) for k in ('tp', 'fp', 'fn', 'tn')}
        mv = np.mean([metrics(np.asarray(f['validation_prediction']), yv, np.ones(len(yv)), c) for f, c in zip(F[v, r], C[v, r])], 0)
        rows.append(dict(view=v, arm=r, **{k: float(x) for k, x in zip(NAMES, m)}, at_half={k: float(x) for k, x in zip(NAMES[:4], h[:4])},
                         confusion=cm, f1_sd=float(np.std([metrics(p, y, one, c)[0] for p, c in zip(ps, C[v, r])], ddof=1)),
                         cutoff_mean=float(np.mean(C[v, r])), val_f1=float(mv[0]), val_ap=float(mv[4]),
                         epoch=float(np.mean([f['epoch'] for f in F[v, r]])), cfg_source=F[v, r][0]['cfg_source']))
    z = np.load(HERE / 'data/structured.npz'); pos = {c: i for i, c in enumerate(z['ids'].tolist())}; nm = z['names'].tolist()
    col = lambda cs: z['X'][[pos[c] for c in cs], nm.index('cvss_score_standardized')].astype(float)
    cvss, cvss_v = col(test), col(val)
    phrase = z['exploit_phrase'][[pos[c] for c in test]].astype(float)
    cut_cvss = HM.thresholds(cvss_v, yv, 'cls')['f1_max']['cutoff']
    refs = [dict(reference='always "no"', **{k: float(x) for k, x in zip(NAMES[:4], (0., 0., 0., 1 - y.mean()))}, ap=float(y.mean()), auroc=.5),
            dict(reference='CVSS base score (cut-off: max validation F1)', **{k: float(x) for k, x in zip(NAMES, metrics(cvss, y, one, cut_cvss))}),
            dict(reference='description exploitation phrase (flag = yes)', **{k: float(x) for k, x in zip(NAMES, metrics(phrase + 1e-6 * (cvss - cvss.min()), y, one, 1.))})]
    con = []
    for v, r1, r0 in PRIMARY: con += contrast(f'{v}: {r1} - {r0}', P[v, r1], C[v, r1], P[v, r0], C[v, r0], y, g, True)
    sec = [(v, r1, r0) for v in VIEWS[1:] for _, r1, r0 in PRIMARY]
    sec += [(v, a1, a0) for v in VIEWS for a1, a0 in (('rgcn', 'nodes'), ('rgcn_notab', 'nodes_notab'), ('pooled', 'tabular'), ('nodes', 'tabular'))]
    for v, r1, r0 in sec: con += contrast(f'{v}: {r1} - {r0}', P[v, r1], C[v, r1], P[v, r0], C[v, r0], y, g, False)
    for r in ARMS:
        for v1, v0 in (('DM', 'D'), ('DU', 'D'), ('DMU', 'D'), ('DMU', 'DM')):
            con += contrast(f'{r}: {v1} - {v0}', P[v1, r], C[v1, r], P[v0, r], C[v0, r], y, g, False)
    kv = {(x['view'], x['arm']): x for x in json.load(open(KV01))['arms']}
    for r in rows:
        k = kv.get((r['view'], r['arm'])); r['reddit_kv01_test'] = None if k is None else {m: k[m] for m in ('f1', 'precision', 'recall', 'ap', 'auroc')}
    res = dict(label='in VulnCheck KEV as observed at the end of the raw multisource collection', test_n=len(y), test_pos=int(y.sum()), resampling_unit='CVE',
               validation_n=len(yv), validation_pos=int(yv.sum()), draws=a.draws, seeds=SEEDS, arms=rows, references=refs, contrasts=con)
    json.dump(res, open(OUT / 'mk01.json', 'w'), indent=1)
    f3 = lambda x: f'{x:.3f}'
    L = ['# MK01 VulnCheck KEV membership (binary classification) on the multisource dataset: test results', '',
         f'Multisource test role (MT01 / PS05; views as of Day 60, KEV-screened; link columns zeroed): {len(y):,} CVEs, {int(y.sum())} in VulnCheck KEV ({y.mean():.2%}). Every fit predicted the test in its own '
         f'training run from the checkpoint chosen on validation ({len(yv)} CVEs, {int(yv.sum())} in KEV). "Predicted in KEV" = probability >= the '
         f'fit\'s cut-off with the highest validation F1. Mean over seeds {SEEDS}. Accuracy of always answering "no": {1 - y.mean():.4f}.', '',
         '| view | arm | F1 | precision | recall | accuracy | TP / FP / FN | AP | AUROC | at 0.5: P / R / F1 | F1 sd | val F1 (selection) | cut-off | epoch | Reddit KV01 test F1 / AP | setting |',
         '|---|---|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---:|---:|---|---|']
    for r in rows:
        cm, hf = r['confusion'], r['at_half']
        L.append(f"| {r['view']} | {r['arm']} | {f3(r['f1'])} | {f3(r['precision'])} | {f3(r['recall'])} | {r['accuracy']:.4f} | "
                 f"{cm['tp']:.1f} / {cm['fp']:.1f} / {cm['fn']:.1f} | {f3(r['ap'])} | {f3(r['auroc'])} | "
                 f"{hf['precision']:.2f} / {hf['recall']:.2f} / {hf['f1']:.2f} | {f3(r['f1_sd'])} | {f3(r['val_f1'])} | {r['cutoff_mean']:.3f} | {r['epoch']:.1f} | "
                 f"{'-' if r['reddit_kv01_test'] is None else f3(r['reddit_kv01_test']['f1']) + ' / ' + f3(r['reddit_kv01_test']['ap'])} | {r['cfg_source']} |")
    L += ['', '| unfitted reference (test) | F1 | precision | recall | accuracy | AP | AUROC |', '|---|---:|---:|---:|---:|---:|---:|']
    L += [f"| {x['reference']} | {f3(x['f1'])} | {f3(x['precision'])} | {f3(x['recall'])} | {x['accuracy']:.4f} | {f3(x['ap'])} | {f3(x['auroc'])} |" for x in refs]
    L += ['', '## Contrasts (paired CVE x seed bootstrap, 95% interval; positive favours the first arm)', '',
          '| contrast | metric | difference | 95% interval | reading |', '|---|---|---:|---|---|']
    L += [f"| {'**' if c['primary'] else ''}{c['contrast']}{'**' if c['primary'] else ''} | {c['metric']} | {c['difference']:+.4f} | "
          f"[{c['low']:+.4f}, {c['high']:+.4f}] | {c['reading']} |" for c in con]
    open(OUT / 'mk01.md', 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
