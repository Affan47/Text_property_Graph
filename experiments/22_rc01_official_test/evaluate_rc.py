"""RC01 evaluation: Day-60 EPSS regression and >= 0.1 classification on the official RD02 TEST role (3,977 CVEs, 30 high),
predicted by every fit in its own training run from the checkpoint chosen on validation (972 CVEs, 9 high).
Seeds 17, 29, 43, 59, 71; per-arm figures are means of the per-seed metrics.

Regression (task reg): RMSE (primary), MAE, Spearman, AUROC and AP for high (EPSS >= 0.1), high CVEs in the top 100
(ties by ascending CVE ID, as FC01), the classification read-out at the fit's validation max-F1 cut-off (F1, precision,
recall) and at predicted EPSS >= 0.1; RMSE on the v4 CVEs (3,910) and on the rest (v3 59, v5 8).
  Constant references: training median and mean (FC01 controls) and the validation median (a constant chosen on
  validation, allowed). FC01 Run 2 test rows (earlier pipeline, view D/DM, v3 graphs, untuned) are read from its metrics.csv.
Classification (task cls): F1 at the fit's validation max-F1 cut-off (primary), precision, recall, accuracy, confusion
counts, AP, AUROC, and the same at 0.5. References: always "no"; CVSS base score with a validation max-F1 cut-off;
the regression fits' read-out at their validation max-F1 cut-off.
Contrasts: paired evidence-component x seed bootstrap (components: stage1_sanitization cve_component_map.json; 20,000
draws, seed 6029; per-seed differences, seeds resampled), as HP02/KV01. 'better'/'worse' when the 95% interval excludes 0
(lower is better for RMSE and MAE, higher for the rest).
  primary (view D): rgcn - pooled; rgcn - nodes; rgcn - tabular (HP01's three); rgcn_notab - pooled_notab
    (regression: RMSE; classification: F1)
  secondary: the same in DM; pooled - tabular and nodes - tabular (D, DM); DM - D for every arm;
    regression: rgcn - training median and rgcn - validation median (D, DM);
    classification: rgcn classifier - rgcn regression read-out (D, DM).
Writes report/rc01.md and report/rc01.json.

    python -B -W ignore evaluate_rc.py [--fits-dir DIR] [--out DIR] [--draws N] [--seeds ...]
"""
import argparse, csv, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'experiments/17_hparam_tuning'))
import hp_model as HM                                  # thresholds() (numpy only)
KV = ROOT / 'experiments/20_kev_classification'
COMP = ROOT / 'EPSS_TPG/05_results/03_dataset_analysis/02_reddit_dataset/04_premodeling_gates_v1/stage1_sanitization/cve_component_map.json'
FC01 = ROOT / 'EPSS_TPG/05_results/08_fresh_studies/27_final_comparison_v1/01_reddit/test_report/metrics.csv'
ap_ = argparse.ArgumentParser(); ap_.add_argument('--draws', type=int, default=20000); ap_.add_argument('--fits-dir', default=None)
ap_.add_argument('--out', default=None); ap_.add_argument('--seeds', type=int, nargs='*', default=[17, 29, 43, 59, 71]); a = ap_.parse_args()
FITS = Path(a.fits_dir or HERE / 'fits'); OUT = Path(a.out or HERE / 'report'); os.makedirs(OUT, exist_ok=True)
VIEWS, SEEDS = ['D', 'DM'], a.seeds
ARMS = ['tabular', 'pooled_notab', 'nodes_notab', 'rgcn_notab', 'pooled', 'nodes', 'rgcn']
PRIMARY = [('rgcn', 'pooled'), ('rgcn', 'nodes'), ('rgcn', 'tabular'), ('rgcn_notab', 'pooled_notab')]
NAMES = {'reg': ['rmse', 'mae', 'auroc', 'ap'], 'cls': ['f1', 'precision', 'recall', 'accuracy', 'ap', 'auroc']}
LOWER = {'rmse', 'mae'}


def m_reg(p, y, w, c=None):
    e = p - y; t = y >= .1; s = np.sum(w)
    return np.array([np.sqrt(np.sum(w * e * e) / s), np.sum(w * np.abs(e)) / s, roc_auc_score(t, p, sample_weight=w), average_precision_score(t, p, sample_weight=w)])


def m_cls(p, y, w, c):
    t = (y >= .1).astype(float); f = (p >= c).astype(float)
    tp, fp, fn = np.sum(w * f * t), np.sum(w * f * (1 - t)), np.sum(w * (1 - f) * t); tn = np.sum(w) - tp - fp - fn
    pr = tp / (tp + fp) if tp + fp else 0.; rc = tp / (tp + fn) if tp + fn else 0.
    return np.array([2 * tp / (2 * tp + fp + fn) if tp else 0., pr, rc, (tp + tn) / np.sum(w),
                     average_precision_score(t, p, sample_weight=w), roc_auc_score(t, p, sample_weight=w)])


MF = {'reg': m_reg, 'cls': m_cls}


def confusion(p, y, c):
    f = p >= c; t = y >= .1
    return dict(tp=int((f & t).sum()), fp=int((f & ~t).sum()), fn=int((~f & t).sum()), tn=int((~f & ~t).sum()))


def chunk(seed, nb, task, x1, c1, x0, c0, y, g):
    rng = np.random.default_rng(seed); out = []; ng = g.max() + 1; t = y >= .1; mf = MF[task]
    for _ in range(nb):
        w = rng.multinomial(ng, np.full(ng, 1 / ng))[g].astype(float)
        if (w * t).sum() == 0 or (w * ~t).sum() == 0: continue
        k = rng.multinomial(len(x1), np.full(len(x1), 1 / len(x1))); d = 0.
        for i, n in enumerate(k):
            if n: d = d + n / len(x1) * (mf(x1[i], y, w, c1[i]) - mf(x0[i], y, w, c0[i]))
        out.append(d)
    return out


def contrast(task, label, x1, c1, x0, c0, y, g, primary):
    v = np.array(sum(Parallel(n_jobs=40)(delayed(chunk)(s, a.draws // 40, task, x1, c1, x0, c0, y, g)
                                         for s in np.random.SeedSequence(6029).spawn(40)), []))
    one = np.ones(len(y)); mf = MF[task]
    pt = np.mean([mf(u, y, one, cu) - mf(z, y, one, cz) for u, cu, z, cz in zip(x1, c1, x0, c0)], 0)
    rows, main = [], NAMES[task][0]
    for i, m in enumerate(NAMES[task]):
        lo, hi = float(np.percentile(v[:, i], 2.5)), float(np.percentile(v[:, i], 97.5))
        good, bad = (hi < 0, lo > 0) if m in LOWER else (lo > 0, hi < 0)
        rows.append(dict(task=task, contrast=label, metric=m, primary=primary and m == main, difference=float(pt[i]), low=lo, high=hi,
                         draws=len(v), reading='better' if good else 'worse' if bad else 'no established difference'))
    return rows


def top_hits(p, t, k=100):
    return int(t[np.argsort(-p, kind='stable')[:k]].sum())          # test CVEs are in ascending ID order -> ties by ID


def main():
    lab = np.load(HERE / 'data/labels.npz'); lp = {c: i for i, c in enumerate(lab['cve'].tolist())}
    roles = json.load(open(KV / 'data/roles.json')); test, val, train = roles['test'], roles['validation'], roles['train']
    assert test == sorted(test)
    get = lambda cs, k: lab[k][[lp[c] for c in cs]]
    y, yv, ytr, ver = get(test, 'y60').astype(float), get(val, 'y60').astype(float), get(train, 'y60').astype(float), get(test, 'version60')
    t = y >= .1; one = np.ones(len(y))
    comp = json.load(open(COMP)); g = pd.factorize(pd.Series([comp[c] for c in test]))[0]
    P, C, F = {}, {}, {}
    for task in ('reg', 'cls'):
        for v in VIEWS:
            for r in ARMS:
                fs = [json.load(open(FITS / f'{task}_{v}_{r}_s{s}.json')) for s in SEEDS]
                for f in fs: assert f['test_cve'] == test and f['validation_cve'] == val, 'role order differs'
                P[task, v, r] = [np.asarray(f['test_prediction']) for f in fs]
                C[task, v, r] = [f['thresholds']['f1_max']['cutoff'] for f in fs]; F[task, v, r] = fs
    # ---- regression
    v4 = ver == 'v4'; reg_rows = []
    for v in VIEWS:
        for r in ARMS:
            ps, fs, cs = P['reg', v, r], F['reg', v, r], C['reg', v, r]
            per = [dict(rmse=float(np.sqrt(np.mean((p - y) ** 2))), mae=float(np.mean(np.abs(p - y))), spearman=float(spearmanr(p, y)[0]),
                        auroc=float(roc_auc_score(t, p)), ap=float(average_precision_score(t, p)), top100=top_hits(p, t),
                        rmse_v4=float(np.sqrt(np.mean((p[v4] - y[v4]) ** 2))), rmse_other=float(np.sqrt(np.mean((p[~v4] - y[~v4]) ** 2))),
                        **{f'{k}_f1max': x for k, x in zip(('f1', 'precision', 'recall'), m_cls(p, y, one, c)[:3])},
                        **{f'{k}_label': x for k, x in zip(('f1', 'precision', 'recall'), m_cls(p, y, one, .1)[:3])},
                        flagged_f1max=int((p >= c).sum()), val_rmse=f['validation_rmse'], epoch=f['epoch'])
                   for p, f, c in zip(ps, fs, cs)]
            reg_rows.append(dict(view=v, arm=r, **{k: float(np.mean([d[k] for d in per])) for k in per[0]},
                                 rmse_sd=float(np.std([d['rmse'] for d in per], ddof=1)), cfg_source=fs[0]['cfg_source']))
    consts = {'training median': float(np.median(ytr)), 'training mean': float(ytr.mean()), 'validation median': float(np.median(yv))}
    reg_refs = [dict(reference=k, value=c, rmse=float(np.sqrt(np.mean((c - y) ** 2))), mae=float(np.mean(np.abs(c - y))),
                     rmse_v4=float(np.sqrt(np.mean((c - y[v4]) ** 2))), rmse_other=float(np.sqrt(np.mean((c - y[~v4]) ** 2)))) for k, c in consts.items()]
    fc01 = [dict(model=r['model'], rmse=float(r['rmse']), mae=float(r['mae']), spearman=float(r['spearman']) if r['spearman'] else None,
                 auroc=float(r['auroc_high_score']) if r['auroc_high_score'] else None, ap=float(r['ap_high_score']) if r['ap_high_score'] else None,
                 top100=float(r['top_100_hits']) if r['top_100_hits'] else None)
            for r in csv.DictReader(open(FC01)) if r['partition'] == 'all']
    # ---- classification
    cls_rows = []
    for task in ('cls', 'reg'):
        for v in VIEWS:
            for r in ARMS:
                ps, cs, fs = P[task, v, r], C[task, v, r], F[task, v, r]
                m = np.mean([m_cls(p, y, one, c) for p, c in zip(ps, cs)], 0); h = np.mean([m_cls(p, y, one, .5) for p in ps], 0)
                cm = {k: float(np.mean([confusion(p, y, c)[k] for p, c in zip(ps, cs)])) for k in ('tp', 'fp', 'fn', 'tn')}
                mv = np.mean([m_cls(np.asarray(f['validation_prediction']), yv, np.ones(len(yv)), c) for f, c in zip(fs, cs)], 0)
                cls_rows.append(dict(source='classifier' if task == 'cls' else 'regression read-out', view=v, arm=r,
                                     **{k: float(x) for k, x in zip(NAMES['cls'], m)}, at_half={k: float(x) for k, x in zip(NAMES['cls'][:4], h[:4])},
                                     confusion=cm, f1_sd=float(np.std([m_cls(p, y, one, c)[0] for p, c in zip(ps, cs)], ddof=1)),
                                     cutoff_mean=float(np.mean(cs)), val_f1=float(mv[0]), val_ap=float(mv[4]),
                                     epoch=float(np.mean([f['epoch'] for f in fs])), cfg_source=fs[0]['cfg_source']))
    z = np.load(KV / 'data/structured.npz'); pos = {c: i for i, c in enumerate(z['ids'].tolist())}; nm = z['names'].tolist()
    col = lambda cs: z['X'][[pos[c] for c in cs], nm.index('cvss_score_standardized')].astype(float)
    cvss, cvss_v = col(test), col(val); cut_cvss = HM.thresholds(cvss_v, yv, 'cls')['f1_max']['cutoff']
    cls_refs = [dict(reference='always "no"', f1=0., precision=0., recall=0., accuracy=float(1 - t.mean()), ap=float(t.mean()), auroc=.5),
                dict(reference='CVSS base score (cut-off: max validation F1)', **{k: float(x) for k, x in zip(NAMES['cls'], m_cls(cvss, y, one, cut_cvss))})]
    # ---- contrasts
    con = []
    for task in ('reg', 'cls'):
        pair = lambda v, r1, r0, prim, lab_=None: con.extend(contrast(task, lab_ or f'{v}: {r1} - {r0}', P[task, v, r1], C[task, v, r1], P[task, v, r0], C[task, v, r0], y, g, prim))
        for r1, r0 in PRIMARY: pair('D', r1, r0, True)
        for r1, r0 in PRIMARY: pair('DM', r1, r0, False)
        for v in VIEWS:
            for r1, r0 in (('pooled', 'tabular'), ('nodes', 'tabular')): pair(v, r1, r0, False)
        for r in ARMS:
            con.extend(contrast(task, f'{r}: DM - D', P[task, 'DM', r], C[task, 'DM', r], P[task, 'D', r], C[task, 'D', r], y, g, False))
        for v in VIEWS:
            if task == 'reg':
                for k in ('training median', 'validation median'):
                    k0 = [np.full(len(y), consts[k])] * len(SEEDS)
                    con.extend(contrast('reg', f'{v}: rgcn - {k}', P['reg', v, 'rgcn'], C['reg', v, 'rgcn'], k0, [.1] * len(SEEDS), y, g, False))
            else:
                con.extend(contrast('cls', f'{v}: rgcn classifier - rgcn regression read-out', P['cls', v, 'rgcn'], C['cls', v, 'rgcn'],
                                    P['reg', v, 'rgcn'], C['reg', v, 'rgcn'], y, g, False))
        print(f'{task}: contrasts done', flush=True)
    summ = json.load(open(HERE / 'data/summary.json'))
    res = dict(test_n=len(y), test_high=int(t.sum()), validation_n=len(yv), validation_high=int((yv >= .1).sum()), seeds=SEEDS, draws=a.draws,
               label_summary=summ, regression=reg_rows, regression_references=reg_refs, fc01_run2_test=fc01, classification=cls_rows,
               classification_references=cls_refs, contrasts=con)
    json.dump(res, open(OUT / 'rc01.json', 'w'), indent=1)
    f3, f5 = (lambda x: f'{x:.3f}'), (lambda x: f'{x:.5f}')
    L = ['# RC01 Day-60 EPSS regression and >= 0.1 classification: official test results', '',
         f'Official RD02 test role: {len(y):,} CVEs, {int(t.sum())} high (EPSS >= 0.1 on day 60); EPSS version on day 60: '
         f"{summ['test']['version60']}. Validation (selection only): {len(yv)} CVEs, {int((yv >= .1).sum())} high. Train: {len(ytr):,} CVEs, "
         f"{summ['train']['high']} high, versions {summ['train']['version60']}. Medians: train {np.median(ytr):.5f}, validation {np.median(yv):.5f}, "
         f'test {np.median(y):.5f}. Every fit predicted the test in its own training run from the checkpoint chosen on validation. Mean over seeds {SEEDS}.', '',
         '## Regression (task reg; checkpoint = lowest validation RMSE)', '',
         '| view | arm | RMSE | sd | MAE | Spearman | AUROC | AP | top-100 high | F1 / P / R at val max-F1 cut | F1 at pred >= 0.1 | RMSE v4 | RMSE v3+v5 | val RMSE | epoch | setting |',
         '|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|']
    for r in reg_rows:
        L.append(f"| {r['view']} | {r['arm']} | {f5(r['rmse'])} | {f5(r['rmse_sd'])} | {f5(r['mae'])} | {f3(r['spearman'])} | {f3(r['auroc'])} | {f3(r['ap'])} | "
                 f"{r['top100']:.1f} | {r['f1_f1max']:.3f} / {r['precision_f1max']:.3f} / {r['recall_f1max']:.3f} | {f3(r['f1_label'])} | "
                 f"{f5(r['rmse_v4'])} | {f5(r['rmse_other'])} | {f5(r['val_rmse'])} | {r['epoch']:.1f} | {r['cfg_source']} |")
    L += ['', '| constant reference (test) | value | RMSE | MAE | RMSE v4 | RMSE v3+v5 |', '|---|---:|---:|---:|---:|---:|']
    L += [f"| {x['reference']} | {x['value']:.5f} | {f5(x['rmse'])} | {f5(x['mae'])} | {f5(x['rmse_v4'])} | {f5(x['rmse_other'])} |" for x in reg_refs]
    L += ['', '| FC01 Run 2 test row (earlier pipeline; v3 graphs, untuned) | RMSE | MAE | Spearman | AUROC | AP | top-100 high |', '|---|---:|---:|---:|---:|---:|---:|']
    nz = lambda x, f: '-' if x is None else f(x)
    L += [f"| {x['model']} | {f5(x['rmse'])} | {f5(x['mae'])} | {nz(x['spearman'], f3)} | {nz(x['auroc'], f3)} | {nz(x['ap'], f3)} | {nz(x['top100'], lambda q: f'{q:.1f}')} |" for x in fc01]
    L += ['', '## >= 0.1 classification (classifier: checkpoint and cut-off = max validation F1; regression read-out: its own fit, cut-off = max validation F1)', '',
          '| source | view | arm | F1 | precision | recall | accuracy | TP / FP / FN | AP | AUROC | at 0.5: P / R / F1 | F1 sd | val F1 | cut-off | epoch |',
          '|---|---|---|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---:|---:|']
    for r in cls_rows:
        cm, hf = r['confusion'], r['at_half']
        L.append(f"| {r['source']} | {r['view']} | {r['arm']} | {f3(r['f1'])} | {f3(r['precision'])} | {f3(r['recall'])} | {r['accuracy']:.4f} | "
                 f"{cm['tp']:.1f} / {cm['fp']:.1f} / {cm['fn']:.1f} | {f3(r['ap'])} | {f3(r['auroc'])} | {hf['precision']:.2f} / {hf['recall']:.2f} / {hf['f1']:.2f} | "
                 f"{f3(r['f1_sd'])} | {f3(r['val_f1'])} | {r['cutoff_mean']:.4f} | {r['epoch']:.1f} |")
    L += ['', '| unfitted reference (test) | F1 | precision | recall | accuracy | AP | AUROC |', '|---|---:|---:|---:|---:|---:|---:|']
    L += [f"| {x['reference']} | {f3(x['f1'])} | {f3(x['precision'])} | {f3(x['recall'])} | {x['accuracy']:.4f} | {f3(x['ap'])} | {f3(x['auroc'])} |" for x in cls_refs]
    L += ['', '## Contrasts (paired component x seed bootstrap, 95% interval; difference = first - second)', '',
          'Lower is better for RMSE and MAE, higher for the rest. Primary rows in bold.', '',
          '| task | contrast | metric | difference | 95% interval | reading |', '|---|---|---|---:|---|---|']
    L += [f"| {c['task']} | {'**' if c['primary'] else ''}{c['contrast']}{'**' if c['primary'] else ''} | {c['metric']} | {c['difference']:+.5f} | "
          f"[{c['low']:+.5f}, {c['high']:+.5f}] | {c['reading']} |" for c in con]
    open(OUT / 'rc01.md', 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
