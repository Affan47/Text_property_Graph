"""KG01: why is KEV-membership F1/AP lower in KV01/MK01 than in the earlier studies (CC03, VulnCheck snapshot study)?

Reads saved data only (labels, roles, structured inputs, DM/DMU pack indexes, the CC03 EPSS archive of 2026-11-17).
Fits only small reference models (logistic regression, gradient-boosted trees) on the official train split, chooses the
cut-off on validation (maximum F1, as KV01/MK01) and scores validation and test. No neural model is trained.

Per dataset (Reddit: KV01 roles; multisource: MT01/MK01 roles) and role (train / validation / test):
  prevalence of the KEV label (listed as observed; the label KV01/MK01 use);
  single-signal rankings: current EPSS (2026-11-17 snapshot, CC03's predictor), Day-60 EPSS, production reference-link
  count, has-posts flag (usable posts by Day 60, from the DM/DMU pack index): AP, AUROC, AP/prevalence (lift);
  CC03-style reference models (fit on train, cut-off on validation): F1/precision/recall/AP/AUROC on validation and test
  for inputs: (a) current EPSS; (b) structured 53 with links (production); (c) (a)+(b) - the CC03 "tree" inputs;
  (d) structured with links zeroed (KV01/MK01 tabular inputs, for reference).
Writes report/kg01.json and report/kg01.md.

    python -B -W ignore kev_gap.py
"""
import glob, gzip, json, csv
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; CA = ROOT / 'experiments'
KV, RC, MT = CA / '20_kev_classification', CA / '22_rc01_official_test', CA / '24_mt01_multisource_tpg'
EPSS = ROOT / 'EPSS_TPG/05_results/09_catalogue_classification/03_matched_inputs_v1/epss/epss_scores-2026-11-17.csv.gz'
OUT = HERE / 'report'; OUT.mkdir(exist_ok=True)
ROLES = ('train', 'validation', 'test')
LINKS = ['log1p_all_sources_urls_standardized', 'log1p_all_sources_urls_observed', 'log1p_github_only_urls_standardized',
         'log1p_github_only_urls_observed', 'log1p_non_github_urls_standardized', 'log1p_non_github_urls_observed',
         'github_url_present', 'github_url_presence_observed']


def load_epss():
    with gzip.open(EPSS, 'rt') as f:
        head = f.readline().strip(); rd = csv.DictReader(f)
        return head, {r['cve']: float(r['epss']) for r in rd}


def best_cut(p, y):
    """Cut-off with maximum F1 (predict p >= c); ties -> larger cut-off."""
    o = np.argsort(-p, kind='stable'); ps, ys = p[o], y[o]
    tp = np.cumsum(ys); k = np.arange(1, len(p) + 1); f1 = 2 * tp / (k + ys.sum())
    last = np.r_[np.flatnonzero(np.diff(ps) != 0), len(p) - 1]          # end of each tie block
    i = last[np.argmax(f1[last])]; return float(ps[i])


def cls(p, y, c):
    f = p >= c; tp = int((f & y).sum()); fp = int((f & ~y).sum()); fn = int((~f & y).sum())
    pr = tp / (tp + fp) if tp + fp else 0.; rc = tp / (tp + fn) if tp + fn else 0.
    return dict(f1=2 * tp / (2 * tp + fp + fn) if tp else 0., precision=pr, recall=rc, tp=tp, fp=fp, fn=fn,
                ap=float(average_precision_score(y, p)), auroc=float(roc_auc_score(y, p)))


def load(ds, ep):
    if ds == 'reddit':
        lab = json.load(open(KV / 'data/labels.json')); roles = json.load(open(KV / 'data/roles.json'))
        z = np.load(RC / 'data/labels.npz', allow_pickle=True); y60 = dict(zip(z['cve'].tolist(), z['y60'].astype(float)))
        kev = {c: int(lab[c]['listed_by_obs']) for r in ROLES for c in roles[r]}
        s = np.load(KV / 'data/structured.npz', allow_pickle=True); X = s['X']
        idx = json.load(open(sorted(glob.glob(str(KV / 'cache/variants/*DM*/index.json')))[0]))
    else:
        L = json.load(open(MT / 'data/labels.json')); roles = json.load(open(MT / 'data/roles.json'))
        y60 = {c: float(v['y60']) for c, v in L.items()}; kev = {c: int(v['kev_listed_by_obs']) for c, v in L.items()}
        s = np.load(MT / 'data/structured.npz', allow_pickle=True); X = s['X']     # production (late) link counts
        idx = json.load(open(MT / 'cache/variants/06_DMU/index.json'))
    nm = [str(a) for a in s['names']]; pos = {c: i for i, c in enumerate(s['ids'].tolist())}
    li = [nm.index(n) for n in LINKS]
    out = {}
    for r in ROLES:
        cs = roles[r]; Xr = X[[pos[c] for c in cs]].astype(float)
        e = np.array([ep.get(c, np.nan) for c in cs]); eo = ~np.isnan(e)
        Xz = Xr.copy(); Xz[:, li] = 0.
        out[r] = dict(cves=cs, y=np.array([kev[c] for c in cs], bool), epss_now=np.nan_to_num(e, nan=0.), epss_obs=eo,
                      y60=np.array([y60[c] for c in cs]), links=np.where(Xr[:, nm.index('log1p_all_sources_urls_observed')] > 0,
                                                                        Xr[:, nm.index('log1p_all_sources_urls_standardized')], -9.),
                      posts=np.array([bool(idx[c]['source_mask'].get('M', False)) if c in idx else False for c in cs]),
                      X=Xr, Xz=Xz)
    return out


def main():
    head, ep = load_epss(); res = {'epss_snapshot': head, 'datasets': {}}
    for ds in ('reddit', 'multisource'):
        D = load(ds, ep); R = {'roles': {}, 'models': {}}
        for r in ROLES:
            d = D[r]; y = d['y']; prev = float(y.mean())
            sig = {}
            for name, p in (('current EPSS (2026-11-17)', d['epss_now']), ('Day-60 EPSS', d['y60']),
                            ('reference-link count (production)', d['links']), ('has usable posts by Day 60', d['posts'].astype(float))):
                ap = float(average_precision_score(y, p)); sig[name] = dict(ap=ap, auroc=float(roc_auc_score(y, p)), lift=ap / prev)
            hp = d['posts']
            R['roles'][r] = dict(n=int(len(y)), pos=int(y.sum()), prevalence=prev, epss_observed=float(d['epss_obs'].mean()),
                                 posts_share=float(hp.mean()), listed_with_posts=float(y[hp].mean()) if hp.any() else None,
                                 listed_without_posts=float(y[~hp].mean()) if (~hp).any() else None, signals=sig)
        # CC03-style reference models: fit on train, cut-off on validation (max F1), score validation and test
        feats = {'current EPSS only': lambda d: np.c_[d['epss_now'], d['epss_obs']],
                 'structured 53 with links (production)': lambda d: d['X'],
                 'current EPSS + structured with links (CC03 inputs)': lambda d: np.c_[d['epss_now'], d['epss_obs'], d['X']],
                 'structured, links zeroed (KV01/MK01 tabular inputs)': lambda d: d['Xz'],
                 'Day-60 EPSS + structured, links zeroed': lambda d: np.c_[d['y60'], d['Xz']]}
        learners = {'logistic': lambda: LogisticRegression(max_iter=5000, C=1.0),
                    'tree': lambda: HistGradientBoostingClassifier(random_state=17)}
        for fn, f in feats.items():
            for ln, mk in learners.items():
                m = mk().fit(f(D['train']), D['train']['y'])
                pv, pt = m.predict_proba(f(D['validation']))[:, 1], m.predict_proba(f(D['test']))[:, 1]
                c = best_cut(pv, D['validation']['y'])
                R['models'][f'{ln} | {fn}'] = dict(cutoff=c, validation=cls(pv, D['validation']['y'], c), test=cls(pt, D['test']['y'], c))
        # raw current EPSS as a scorer with a validation cut-off (CC03 "Raw EPSS" reference)
        c = best_cut(D['validation']['epss_now'], D['validation']['y'])
        R['models']['raw | current EPSS'] = dict(cutoff=c, validation=cls(D['validation']['epss_now'], D['validation']['y'], c),
                                                 test=cls(D['test']['epss_now'], D['test']['y'], c))
        c = best_cut(D['validation']['y60'], D['validation']['y'])
        R['models']['raw | Day-60 EPSS'] = dict(cutoff=c, validation=cls(D['validation']['y60'], D['validation']['y'], c),
                                               test=cls(D['test']['y60'], D['test']['y'], c))
        res['datasets'][ds] = R
    json.dump(res, open(OUT / 'kg01.json', 'w'), indent=1)
    L = [f"# KG01 KEV gap analysis ({res['epss_snapshot']})", '']
    for ds, R in res['datasets'].items():
        L += [f'## {ds}', '', '| role | n | listed | prevalence | EPSS observed | posts share | listed with / without posts |', '|---|---:|---:|---:|---:|---:|---|']
        for r, x in R['roles'].items():
            L.append(f"| {r} | {x['n']} | {x['pos']} | {x['prevalence']:.4f} | {x['epss_observed']:.3f} | {x['posts_share']:.3f} | "
                     f"{x['listed_with_posts'] if x['listed_with_posts'] is None else round(x['listed_with_posts'], 4)} / {round(x['listed_without_posts'], 4) if x['listed_without_posts'] is not None else None} |")
        L += ['', '| role | signal | AP | AUROC | AP / prevalence |', '|---|---|---:|---:|---:|']
        for r, x in R['roles'].items():
            for s, v in x['signals'].items():
                L.append(f"| {r} | {s} | {v['ap']:.3f} | {v['auroc']:.3f} | {v['lift']:.1f} |")
        L += ['', '| model | val F1 | val AP | test F1 | test P | test R | test AP | test AUROC |', '|---|---:|---:|---:|---:|---:|---:|---:|']
        for k, v in R['models'].items():
            L.append(f"| {k} | {v['validation']['f1']:.3f} | {v['validation']['ap']:.3f} | {v['test']['f1']:.3f} | {v['test']['precision']:.3f} | "
                     f"{v['test']['recall']:.3f} | {v['test']['ap']:.3f} | {v['test']['auroc']:.3f} |")
        L.append('')
    (OUT / 'kg01.md').write_text('\n'.join(L))
    print('\n'.join(L))


if __name__ == '__main__':
    main()
