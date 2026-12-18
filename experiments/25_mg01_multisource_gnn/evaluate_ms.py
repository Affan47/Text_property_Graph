"""MG01 evaluation: Day-60 EPSS regression and >= 0.1 classification on the multisource TEST role (651 CVEs, 21 high),
predicted by every fit in its own training run from the checkpoint chosen on validation (1,104 CVEs, 50 high).
Seeds 17, 29, 43, 59, 71; per-arm figures are means of the per-seed metrics. Same read-outs as RC01 (evaluate_rc.py),
with the multisource views D, DM, DU, DMU.

Regression (task reg): RMSE (primary), MAE, Spearman, AUROC and AP for high (EPSS >= 0.1), high CVEs in the top 50
(ties by ascending CVE ID), the classification read-out at the fit's validation max-F1 cut-off (F1, precision, recall)
and at predicted EPSS >= 0.1. Every validation and test CVE is scored by EPSS v4 on day 60 (train: v1/v2/v3), so there is
no version split. Constant references: training median and mean, validation median.
Classification (task cls): F1 at the fit's validation max-F1 cut-off (primary), precision, recall, accuracy, confusion
counts, AP, AUROC, and the same at 0.5. References: always "no"; CVSS base score with a validation max-F1 cut-off; the
regression fits' read-out at their validation max-F1 cut-off.
Contrasts: paired CVE x seed bootstrap. The resampling unit is the CVE, because the earlier pipeline's multisource split groups are
cve_identity:<CVE> (one CVE per group; MA01 / MT01). 20,000 draws, seed 6029; seeds resampled. 'better'/'worse' when the
95% interval excludes 0 (lower is better for RMSE and MAE, higher for the rest).
  primary (view D, as RC01): rgcn - pooled; rgcn - nodes; rgcn - tabular; rgcn_notab - pooled_notab
  secondary: the same four in DM, DU, DMU; pooled - tabular and nodes - tabular in every view;
    sources, for every arm: DM - D, DU - D, DMU - D, DMU - DM;
    regression: rgcn - training median and rgcn - validation median in every view;
    classification: rgcn classifier - rgcn regression read-out in every view.
Writes report/mg01.md and report/mg01.json.

    python -B -W ignore evaluate_ms.py [--fits-dir DIR] [--out DIR] [--draws N] [--seeds ...]
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'experiments/17_hparam_tuning'))
import hp_model as HM                                  # thresholds() (numpy only)
MT = ROOT / 'experiments/24_mt01_multisource_tpg'
ap_ = argparse.ArgumentParser(); ap_.add_argument('--draws', type=int, default=20000); ap_.add_argument('--fits-dir', default=None)
ap_.add_argument('--out', default=None); ap_.add_argument('--seeds', type=int, nargs='*', default=[17, 29, 43, 59, 71]); a = ap_.parse_args()
FITS = Path(a.fits_dir or HERE / 'fits'); OUT = Path(a.out or HERE / 'report'); os.makedirs(OUT, exist_ok=True)
VIEWS, SEEDS = ['D', 'DM', 'DU', 'DMU'], a.seeds
ARMS = ['tabular', 'pooled_notab', 'nodes_notab', 'rgcn_notab', 'pooled', 'nodes', 'rgcn']
PRIMARY = [('rgcn', 'pooled'), ('rgcn', 'nodes'), ('rgcn', 'tabular'), ('rgcn_notab', 'pooled_notab')]
VIEW_PAIRS = [('DM', 'D'), ('DU', 'D'), ('DMU', 'D'), ('DMU', 'DM')]
NAMES = {'reg': ['rmse', 'mae', 'auroc', 'ap'], 'cls': ['f1', 'precision', 'recall', 'accuracy', 'ap', 'auroc']}
LOWER = {'rmse', 'mae'}
TOPK = 50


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


def chunk(seed, nb, task, x1, c1, x0, c0, y):
    rng = np.random.default_rng(seed); out = []; n = len(y); t = y >= .1; mf = MF[task]
    for _ in range(nb):
        w = rng.multinomial(n, np.full(n, 1 / n)).astype(float)
        if (w * t).sum() == 0 or (w * ~t).sum() == 0: continue
        k = rng.multinomial(len(x1), np.full(len(x1), 1 / len(x1))); d = 0.
        for i, m in enumerate(k):
            if m: d = d + m / len(x1) * (mf(x1[i], y, w, c1[i]) - mf(x0[i], y, w, c0[i]))
        out.append(d)
    return out


def contrast(task, label, x1, c1, x0, c0, y, primary):
    v = np.array(sum(Parallel(n_jobs=40)(delayed(chunk)(s, a.draws // 40, task, x1, c1, x0, c0, y)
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


def top_hits(p, t, ids, k=TOPK):
    order = sorted(range(len(p)), key=lambda i: (-p[i], ids[i]))      # ties by ascending CVE ID
    return int(t[order[:k]].sum())


def main():
    lab = json.load(open(MT / 'data/labels.json')); roles = json.load(open(MT / 'data/roles.json'))
    test, val, train = roles['test'], roles['validation'], roles['train']
    get = lambda cs: np.asarray([lab[c]['y60'] for c in cs], float)
    y, yv, ytr = get(test), get(val), get(train); t = y >= .1; one = np.ones(len(y))
    assert {lab[c]['version60'] for c in test + val} == {'v4'}
    P, C, F = {}, {}, {}
    for task in ('reg', 'cls'):
        for v in VIEWS:
            for r in ARMS:
                fs = [json.load(open(FITS / f'{task}_{v}_{r}_s{s}.json')) for s in SEEDS]
                for f in fs: assert f['test_cve'] == test and f['validation_cve'] == val, 'role order differs'
                P[task, v, r] = [np.asarray(f['test_prediction']) for f in fs]
                C[task, v, r] = [f['thresholds']['f1_max']['cutoff'] for f in fs]; F[task, v, r] = fs
    # ---- regression
    reg_rows = []
    for v in VIEWS:
        for r in ARMS:
            ps, fs, cs = P['reg', v, r], F['reg', v, r], C['reg', v, r]
            per = [dict(rmse=float(np.sqrt(np.mean((p - y) ** 2))), mae=float(np.mean(np.abs(p - y))), spearman=float(spearmanr(p, y)[0]),
                        auroc=float(roc_auc_score(t, p)), ap=float(average_precision_score(t, p)), topk=top_hits(p, t, test),
                        **{f'{k}_f1max': x for k, x in zip(('f1', 'precision', 'recall'), m_cls(p, y, one, c)[:3])},
                        **{f'{k}_label': x for k, x in zip(('f1', 'precision', 'recall'), m_cls(p, y, one, .1)[:3])},
                        flagged_f1max=int((p >= c).sum()), val_rmse=f['validation_rmse'], epoch=f['epoch'])
                   for p, f, c in zip(ps, fs, cs)]
            reg_rows.append(dict(view=v, arm=r, **{k: float(np.mean([d[k] for d in per])) for k in per[0]},
                                 rmse_sd=float(np.std([d['rmse'] for d in per], ddof=1)), cfg_source=fs[0]['cfg_source']))
    consts = {'training median': float(np.median(ytr)), 'training mean': float(ytr.mean()), 'validation median': float(np.median(yv))}
    reg_refs = [dict(reference=k, value=c, rmse=float(np.sqrt(np.mean((c - y) ** 2))), mae=float(np.mean(np.abs(c - y)))) for k, c in consts.items()]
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
    z = np.load(MT / 'data/structured.npz'); pos = {c: i for i, c in enumerate(z['ids'].tolist())}; nm = z['names'].tolist()
    col = lambda cs: z['X60'][[pos[c] for c in cs], nm.index('cvss_score_standardized')].astype(float)
    cvss, cvss_v = col(test), col(val); cut_cvss = HM.thresholds(cvss_v, yv, 'cls')['f1_max']['cutoff']
    cls_refs = [dict(reference='always "no"', f1=0., precision=0., recall=0., accuracy=float(1 - t.mean()), ap=float(t.mean()), auroc=.5),
                dict(reference='CVSS base score (cut-off: max validation F1)', **{k: float(x) for k, x in zip(NAMES['cls'], m_cls(cvss, y, one, cut_cvss))})]
    # ---- contrasts
    con = []
    for task in ('reg', 'cls'):
        pair = lambda v, r1, r0, prim: con.extend(contrast(task, f'{v}: {r1} - {r0}', P[task, v, r1], C[task, v, r1], P[task, v, r0], C[task, v, r0], y, prim))
        for r1, r0 in PRIMARY: pair('D', r1, r0, True)
        for v in VIEWS[1:]:
            for r1, r0 in PRIMARY: pair(v, r1, r0, False)
        for v in VIEWS:
            for r1, r0 in (('pooled', 'tabular'), ('nodes', 'tabular')): pair(v, r1, r0, False)
        for r in ARMS:
            for v1, v0 in VIEW_PAIRS:
                con.extend(contrast(task, f'{r}: {v1} - {v0}', P[task, v1, r], C[task, v1, r], P[task, v0, r], C[task, v0, r], y, False))
        for v in VIEWS:
            if task == 'reg':
                for k in ('training median', 'validation median'):
                    k0 = [np.full(len(y), consts[k])] * len(SEEDS)
                    con.extend(contrast('reg', f'{v}: rgcn - {k}', P['reg', v, 'rgcn'], C['reg', v, 'rgcn'], k0, [.1] * len(SEEDS), y, False))
            else:
                con.extend(contrast('cls', f'{v}: rgcn classifier - rgcn regression read-out', P['cls', v, 'rgcn'], C['cls', v, 'rgcn'],
                                    P['reg', v, 'rgcn'], C['reg', v, 'rgcn'], y, False))
        print(f'{task}: contrasts done', flush=True)
    res = dict(test_n=len(y), test_high=int(t.sum()), validation_n=len(yv), validation_high=int((yv >= .1).sum()), train_n=len(ytr),
               train_high=int((ytr >= .1).sum()), seeds=SEEDS, draws=a.draws, structured='X60', resampling_unit='CVE (cve_identity groups)',
               regression=reg_rows, regression_references=reg_refs, classification=cls_rows, classification_references=cls_refs, contrasts=con)
    json.dump(res, open(OUT / 'mg01.json', 'w'), indent=1)
    f3, f5 = (lambda x: f'{x:.3f}'), (lambda x: f'{x:.5f}')
    L = ['# MG01 Day-60 EPSS regression and >= 0.1 classification on the multisource dataset: test results', '',
         f'Test role: {len(y):,} CVEs, {int(t.sum())} high (EPSS >= 0.1 on day 60, all EPSS v4). Validation (selection only): {len(yv):,} CVEs, '
         f'{int((yv >= .1).sum())} high. Train: {len(ytr):,} CVEs, {int((ytr >= .1).sum())} high (EPSS v1/v2/v3 on day 60). Medians: train {np.median(ytr):.5f}, '
         f'validation {np.median(yv):.5f}, test {np.median(y):.5f}. Structured inputs X60. Every fit predicted the test in its own training run '
         f'from the checkpoint chosen on validation. Mean over seeds {SEEDS}.', '',
         '## Regression (task reg; checkpoint = lowest validation RMSE)', '',
         f'| view | arm | RMSE | sd | MAE | Spearman | AUROC | AP | top-{TOPK} high | F1 / P / R at val max-F1 cut | F1 at pred >= 0.1 | val RMSE | epoch | setting |',
         '|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|']
    for r in reg_rows:
        L.append(f"| {r['view']} | {r['arm']} | {f5(r['rmse'])} | {f5(r['rmse_sd'])} | {f5(r['mae'])} | {f3(r['spearman'])} | {f3(r['auroc'])} | {f3(r['ap'])} | "
                 f"{r['topk']:.1f} | {r['f1_f1max']:.3f} / {r['precision_f1max']:.3f} / {r['recall_f1max']:.3f} | {f3(r['f1_label'])} | "
                 f"{f5(r['val_rmse'])} | {r['epoch']:.1f} | {r['cfg_source']} |")
    L += ['', '| constant reference (test) | value | RMSE | MAE |', '|---|---:|---:|---:|']
    L += [f"| {x['reference']} | {x['value']:.5f} | {f5(x['rmse'])} | {f5(x['mae'])} |" for x in reg_refs]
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
    L += ['', '## Contrasts (paired CVE x seed bootstrap, 95% interval; difference = first - second)', '',
          'Lower is better for RMSE and MAE, higher for the rest. Primary rows in bold.', '',
          '| task | contrast | metric | difference | 95% interval | reading |', '|---|---|---|---:|---|---|']
    L += [f"| {c['task']} | {'**' if c['primary'] else ''}{c['contrast']}{'**' if c['primary'] else ''} | {c['metric']} | {c['difference']:+.5f} | "
          f"[{c['low']:+.5f}, {c['high']:+.5f}] | {c['reading']} |" for c in con]
    open(OUT / 'mg01.md', 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L[:60]))


if __name__ == '__main__':
    main()
