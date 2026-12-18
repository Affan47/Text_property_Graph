"""Collect every number and table for the comprehensive report (29_report).

Reads only saved outputs of earlier studies (labels, packs, fit JSON/NPZ files, evaluator JSON reports). Trains nothing.
Writes data/facts.json (numbers quoted in the text) and tables/*.tex (LaTeX tables, \\input by report.tex).

Model names in the report: tabular = Structured only; pooled_notab = Pooled text; nodes_notab = TPG (no MP);
rgcn_notab = TPG + R-GCN; the same three text models with '+ S' fuse the 53 structured inputs (late fusion).
"""
import glob, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]; CA = ROOT / 'experiments'
HERE = Path(__file__).resolve().parent; OUT = HERE / 'data'; TAB = HERE / 'tables'
OUT.mkdir(exist_ok=True); TAB.mkdir(exist_ok=True)
RC, MG, KV, MK = CA / '22_rc01_official_test', CA / '25_mg01_multisource_gnn', CA / '20_kev_classification', CA / '28_mk01_multisource_kev'
DF, MF, MT = CA / '21_df04_official_test', CA / '27_mf01_multisource_forecast', CA / '24_mt01_multisource_tpg'
ROLES = ('train', 'validation', 'test')
ARMS = ['tabular', 'pooled_notab', 'nodes_notab', 'rgcn_notab', 'pooled', 'nodes', 'rgcn']
FARMS = ['history', 'tabular', 'pooled_notab', 'rgcn_notab', 'pooled', 'rgcn']
NAME = {'tabular': 'Structured only', 'pooled_notab': 'Pooled text', 'nodes_notab': 'TPG (no MP)',
        'rgcn_notab': 'TPG + R-GCN', 'pooled': 'Pooled text + S', 'nodes': 'TPG (no MP) + S', 'rgcn': 'TPG + R-GCN + S',
        'history': 'Score history only', 'persistence': 'Repeat last score'}
VIEWS = {'reddit': ['D', 'DM'], 'multisource': ['D', 'DM', 'DU', 'DMU']}
CELLS = ['0->60', '7->60', '30->60', '0->90', '7->90', '30->90']
F = {}                                                     # facts quoted in the text


def arrow(c):
    return c.replace('->', '$\\to$')


def esc(s):
    return s.replace('_', '\\_')


def tex(name, body):
    (TAB / f'{name}.tex').write_text(body)


def n(x, d=0):
    return f'{x:,.{d}f}'


def auroc(score, y):
    """Mann-Whitney AUROC with average ranks for ties (no sklearn dependency)."""
    y = np.asarray(y, bool); s = np.asarray(score, float)
    if y.all() or not y.any(): return float('nan')
    order = np.argsort(s, kind='mergesort'); r = np.empty(len(s)); sv = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sv[j + 1] == sv[i]: j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    npos = y.sum(); return float((r[y].sum() - npos * (npos + 1) / 2) / (npos * (len(s) - npos)))


# ------------------------------------------------------------------ datasets and splits
def load_reddit():
    z = np.load(RC / 'data/labels.npz', allow_pickle=True)
    kev = json.load(open(KV / 'data/labels.json')); roles = json.load(open(KV / 'data/roles.json'))
    lab = {c: dict(role=r, y60=float(y), version60=str(v), published=str(p), kev=int(kev[c]['listed_by_obs']))
           for c, r, y, v, p in zip(z['cve'], z['role'], z['y60'], z['version60'], z['published'])}
    s = np.load(DF / 'data/series90.npz', allow_pickle=True)
    S = {c: row for c, row in zip(s['cve'].tolist(), s['S'])}
    return lab, roles, S


def load_multi():
    L = json.load(open(MT / 'data/labels.json')); roles = json.load(open(MT / 'data/roles.json'))
    lab = {c: dict(role=v['role'], y60=float(v['y60']), version60=str(v['version60']), published=v['published'][:10],
                   kev=int(v['kev_listed_by_obs'])) for c, v in L.items() if v['role'] in ROLES}
    s = np.load(MT / 'data/series90.npz', allow_pickle=True)
    S = {c: row for c, row in zip(s['ids'].tolist(), s['S'])}
    return lab, roles, S


def source_cover(ds, roles):
    """Share of role CVEs whose as-of-Day-60 document has each text source (from the pack-building indexes)."""
    out = {}
    if ds == 'multisource':
        idx = json.load(open(MT / 'cache/variants/06_DMU/index.json'))
        for r in ROLES:
            cs = roles[r]; out[r] = {s: float(np.mean([bool(idx[c]['source_mask'][s]) for c in cs])) for s in 'DMGN'}
            out[r]['U'] = float(np.mean([bool(idx[c]['source_mask']['G'] or idx[c]['source_mask']['N']) for c in cs]))
    else:
        cand = sorted(glob.glob(str(KV / 'cache/variants/*DM*/index.json')))
        idx = json.load(open(cand[0]))
        for r in ROLES:
            cs = roles[r]; out[r] = {s: float(np.mean([bool(idx[c]['source_mask'].get(s, False)) for c in cs])) for s in 'DM'}
    return out


def splits():
    rows = {}
    for ds, loader in (('reddit', load_reddit), ('multisource', load_multi)):
        lab, roles, S = loader(); cov = source_cover(ds, roles); rows[ds] = {}
        for r in ROLES:
            cs = roles[r]; y = np.array([lab[c]['y60'] for c in cs]); pub = sorted(lab[c]['published'] for c in cs)
            vs = {}
            for c in cs: vs[lab[c]['version60']] = vs.get(lab[c]['version60'], 0) + 1
            d0 = np.array([not np.isnan(S[c][0]) for c in cs])
            rows[ds][r] = dict(n=len(cs), first=pub[0], last=pub[-1], median_pub=pub[len(pub) // 2],
                               versions=dict(sorted(vs.items())), median=float(np.median(y)), mean=float(y.mean()),
                               high=int((y >= .1).sum()), high_rate=float((y >= .1).mean()),
                               kev=int(sum(lab[c]['kev'] for c in cs)), kev_rate=float(np.mean([lab[c]['kev'] for c in cs])),
                               day0=float(d0.mean()), cover=cov[r])
    F['splits'] = rows
    L = []
    for ds in ('reddit', 'multisource'):
        for r in ROLES:
            x = rows[ds][r]; v = ', '.join(f'{k} {n(c)}' for k, c in x['versions'].items())
            posts = x['cover'][r if False else 'M'] if 'M' in x['cover'] else float('nan')
            pages = f"{100 * x['cover']['U']:.0f}\\%" if 'U' in x['cover'] else '--'
            L.append(f"{'Reddit' if ds == 'reddit' else 'Multisource'} & {r} & {n(x['n'])} & {x['first']} -- {x['last']} & {v} & "
                     f"{x['median']:.5f} & {x['high']} ({100 * x['high_rate']:.1f}\\%) & {x['kev']} ({100 * x['kev_rate']:.1f}\\%) & "
                     f"{100 * x['day0']:.0f}\\% & {100 * posts:.0f}\\% & {pages} \\\\")
        L.append('\\midrule')
    tex('splits', '\n'.join(L[:-1]))


# ------------------------------------------------------------------ structured features
def features():
    out = {}
    for ds in ('reddit', 'multisource'):
        lab, roles, _ = (load_reddit() if ds == 'reddit' else load_multi())
        z = np.load((KV if ds == 'reddit' else MT) / 'data/structured.npz', allow_pickle=True)
        X = z['X'] if ds == 'reddit' else z['X60']; nm = [str(a) for a in z['names']]; pos = {c: i for i, c in enumerate(z['ids'].tolist())}
        sc, so = nm.index('cvss_score_standardized'), nm.index('cvss_score_observed')
        lk, lo = nm.index('log1p_all_sources_urls_standardized'), nm.index('log1p_all_sources_urls_observed')
        vo = nm.index('cvss_vector_observed'); out[ds] = {}
        for r in ROLES:
            cs = roles[r]; M = X[[pos[c] for c in cs]]
            hi = np.array([lab[c]['y60'] >= .1 for c in cs]); ke = np.array([lab[c]['kev'] for c in cs], bool)
            cv = np.where(M[:, so] > 0, M[:, sc], -1e9); li = np.where(M[:, lo] > 0, M[:, lk], -1e9)
            out[ds][r] = dict(vector=float((M[:, vo] > 0).mean()), score=float((M[:, so] > 0).mean()),
                              cvss_auc_high=auroc(cv, hi), cvss_auc_kev=auroc(cv, ke), links_auc_high=auroc(li, hi),
                              links_auc_kev=auroc(li, ke))
    F['features'] = out
    L = []
    for ds in ('reddit', 'multisource'):
        for r in ROLES:
            x = out[ds][r]
            L.append(f"{'Reddit' if ds == 'reddit' else 'Multisource'} & {r} & {100 * x['vector']:.1f}\\% & {x['cvss_auc_high']:.2f} & "
                     f"{x['cvss_auc_kev']:.2f} & {x['links_auc_high']:.2f} & {x['links_auc_kev']:.2f} \\\\")
        L.append('\\midrule')
    tex('features_signal', '\n'.join(L[:-1]))


# ------------------------------------------------------------------ TPG sizes and security relations
SEC = ['SEC_CAUSES', 'SEC_HAS_VERSION', 'SEC_AFFECTS', 'SEC_EXPLOITED_BY', 'SEC_CLASSIFIED_AS', 'SEC_USES_FUNCTION',
       'SEC_MITIGATED_BY', 'SEC_LOCATED_IN', 'SEC_HAS_SEVERITY', 'SEC_THREATENS']


def tpg():
    out, sec = {}, {}
    for ds in ('reddit', 'multisource'):
        _, roles, _ = (load_reddit() if ds == 'reddit' else load_multi()); out[ds], sec[ds] = {}, {}
        for v in VIEWS[ds]:
            d = (KV if ds == 'reddit' else MT) / 'data' / v
            ix = json.load(open(d / 'index.json')); et = np.load(d / 'et.npy', mmap_mode='r')
            npt, ept = np.asarray(ix['node_ptr']), np.asarray(ix['edge_ptr'])
            l2t = json.load(open(d / 'label_to_type.json')); NT = 23           # unified edge-type index 0..22 (et.npy)
            oi = {o: i for i, o in enumerate(ix['objects'])}
            gid = np.repeat(np.arange(len(ix['objects'])), np.diff(ept)); assert len(gid) == len(et)
            cnt = np.bincount(gid * NT + np.asarray(et, np.int64), minlength=len(ix['objects']) * NT).reshape(len(ix['objects']), NT)
            si = [l2t[s] for s in SEC if s in l2t]
            out[ds][v], sec[ds][v] = {}, {}
            for r in ROLES:
                o = np.array([oi[ix['cve_to_object'][c]] for c in roles[r]])
                nodes, edges = np.diff(npt)[o], np.diff(ept)[o]; se = cnt[o][:, si].sum(1)
                out[ds][v][r] = dict(nodes_mean=float(nodes.mean()), nodes_median=float(np.median(nodes)), nodes_max=int(nodes.max()),
                                     edges_mean=float(edges.mean()), sec_mean=float(se.mean()), sec_share=float(se.sum() / edges.sum()),
                                     sec_any=float((se > 0).mean()))
                tot = cnt[o].sum()
                sec[ds][v][r] = {s: float(cnt[o][:, l2t[s]].sum() / tot * 1000) if s in l2t else 0.0 for s in SEC}
                sec[ds][v][r]['per_graph'] = {s: float(cnt[o][:, l2t[s]].mean()) if s in l2t else 0.0 for s in SEC}
    F['tpg'], F['sec'] = out, sec
    L = []
    for ds in ('reddit', 'multisource'):
        for v in VIEWS[ds]:
            cells = []
            for r in ROLES:
                x = out[ds][v][r]; cells.append(f"{n(x['nodes_mean'])} & {n(x['edges_mean'])} & {x['sec_mean']:.1f}")
            L.append(f"{'Reddit' if ds == 'reddit' else 'Multisource'} & {v} & " + ' & '.join(cells) + ' \\\\')
        L.append('\\midrule')
    tex('tpg_sizes', '\n'.join(L[:-1]))
    L = []
    for s in SEC:
        a = sec['reddit']['D']['train']['per_graph'][s]; b = sec['multisource']['D']['train']['per_graph'][s]
        c = sec['reddit']['D']['train'][s]; d = sec['multisource']['D']['train'][s]
        L.append(f"{esc(s[4:])} & {c:.2f} & {a:.2f} & {d:.2f} & {b:.2f} \\\\")
    tex('sec_freq', '\n'.join(L))


# ------------------------------------------------------------------ settings, parameters, epochs
def settings():
    ch = json.load(open(CA / '17_hparam_tuning/report/chosen.json'))
    cf = {k: v['chosen']['cfg'] for k, v in ch.items()}
    params = {}
    for a in ARMS:
        f = sorted(glob.glob(str(MG / f'fits/reg_D_{a}_s17.json')))[0]; params[a] = json.load(open(f))['params']
    F['settings'] = cf; F['params'] = params
    def g(k, key, fmt='{}'):
        v = cf[k].get(key); return '--' if v is None else (fmt.format(v) if not isinstance(v, bool) else ('yes' if v else 'no'))
    rows = [('Layers (message passing)', lambda k: g(k, 'layers') if k == 'rgcn' else ('0' if k == 'nodes' else '--')),
            ('Width (hidden size)', lambda k: g(k, 'width')),
            ('R-GCN bases', lambda k: g(k, 'bases')),
            ('Readout', lambda k: {'attn': 'attention', 'sum': 'sum'}.get(cf[k].get('readout'), '--')),
            ('Jumping knowledge', lambda k: g(k, 'jk')),
            ('Dropout', lambda k: g(k, 'dropout')),
            ('Batch size', lambda k: g(k, 'batch')),
            ('Learning rate (AdamW)', lambda k: f"{cf[k]['lr']:.2g}"),
            ('Weight decay', lambda k: f"{cf[k]['wd']:.2g}"),
            ('Learning-rate schedule', lambda k: g(k, 'schedule')),
            ('Gradient clipping', lambda k: 'none' if not cf[k].get('clip') else g(k, 'clip')),
            ('Regression loss', lambda k: {'mse': 'MSE', 'logit_mse': 'MSE on logit scale'}[cf[k]['loss']])]
    L = [f"{lab} & {f('rgcn')} & {f('nodes')} & {f('pooled')} & {f('tabular')} \\\\" for lab, f in rows]
    L.append(f"Trainable parameters (with S, view D) & {n(params['rgcn'])} & {n(params['nodes'])} & {n(params['pooled'])} & {n(params['tabular'])} \\\\")
    tex('settings', '\n'.join(L))


def epochs():
    rows = []
    spec = [('Day-60 estimate', 'reddit', RC, 'reg'), ('Day-60 estimate', 'multisource', MG, 'reg'),
            ('High/low', 'reddit', RC, 'cls'), ('High/low', 'multisource', MG, 'cls'),
            ('KEV', 'reddit', KV, None), ('KEV', 'multisource', MK, None)]
    E = {}
    for task, ds, d, pre in spec:
        cells = []
        for a in ARMS:
            fs = glob.glob(str(d / 'fits' / (f'{pre}_*_{a}_s*.json' if pre else f'*_{a}_s*.json')))
            fs = [f for f in fs if Path(f).name.split('_s')[0].split('_', 1 if pre else 0)[-1].split('_', 1)[-1] == a or True]
            js = [json.load(open(f)) for f in fs]
            js = [j for j in js if j.get('arm') == a and (pre is None or j.get('task') == pre)]
            ep = np.array([j['epoch'] for j in js]); run = np.array([j['epochs_run'] for j in js])
            E[(task, ds, a)] = dict(fits=len(js), epoch_median=float(np.median(ep)), epoch_min=int(ep.min()), epoch_max=int(ep.max()),
                                    run_median=float(np.median(run)), run_max=int(run.max()))
            cells.append(f"{np.median(ep):.0f} [{ep.min()}--{ep.max()}] / {np.median(run):.0f}")
        rows.append(f"{task} & {'Reddit' if ds == 'reddit' else 'Multisource'} & {len(js)} & " + ' & '.join(cells) + ' \\\\')
    F['epochs'] = {' | '.join(k): v for k, v in E.items()}
    tex('epochs', '\n'.join(rows))
    L = []
    for ds, d in (('reddit', DF), ('multisource', MF)):
        ep = json.load(open(d / f"report/{'df04' if ds == 'reddit' else 'mf01'}.json"))['epochs']
        for c in CELLS:
            cells = []
            for a in FARMS:
                x = [e for e in ep if e['cell'] == c and e['arm'] == a][0]
                cells.append(f"{x['median_epoch']:.0f} ({x['selected_epoch_0']}/{x['fits']})")
            L.append(f"{'Reddit' if ds == 'reddit' else 'Multisource'} & {arrow(c)} & " + ' & '.join(cells) + ' \\\\')
        L.append('\\midrule')
    tex('epochs_forecast', '\n'.join(L[:-1]))


# ------------------------------------------------------------------ result tables
def rd(p): return json.load(open(p))


def fmt_reading(x):
    return {'better': '\\textbf{better}', 'worse': '\\textit{worse}'}.get(x, 'n.e.d.')


def contrast_row(label, c, d=4):
    return f"{label} & {c['difference']:+.{d}f} & [{c['low']:+.{d}f}, {c['high']:+.{d}f}] & {fmt_reading(c['reading'])} \\\\"


def cname(s):
    """'D: rgcn - pooled' -> 'TPG + R-GCN + S $-$ Pooled text + S'."""
    a, b = s.split(': ', 1)[-1].split(' - ')
    return f"{NAME.get(a, a)} $-$ {NAME.get(b, b)}"


def day60():
    R = {'reddit': rd(RC / 'report/rc01.json'), 'multisource': rd(MG / 'report/mg01.json')}
    F['day60'] = {}
    for metric in ('rmse', 'mae'):
        L = []
        for a in ARMS:
            cells = []
            for ds in ('reddit', 'multisource'):
                rows = {r['view']: r for r in R[ds]['regression'] if r['arm'] == a}
                best = {v: min(r[metric] for r in R[ds]['regression'] if r['view'] == v) for v in VIEWS[ds]}
                for v in VIEWS[ds]:
                    x = rows[v][metric]; s = f'{x:.4f}'
                    cells.append(f'\\textbf{{{s}}}' if x == best[v] else s)
            L.append(f"{NAME[a]} & " + ' & '.join(cells) + ' \\\\')
        L.append('\\midrule')
        for ref in ('training median', 'validation median'):
            cells = []
            for ds in ('reddit', 'multisource'):
                x = [r for r in R[ds]['regression_references'] if r['reference'] == ref][0]
                cells += [f"{x[metric]:.4f}"] * len(VIEWS[ds])
            L.append(f"Constant: {ref} & " + ' & '.join(cells) + ' \\\\')
        tex(f'day60_{metric}', '\n'.join(L))
    for ds in R:
        F['day60'][ds] = dict(regression=R[ds]['regression'], references=R[ds]['regression_references'],
                              test_n=R[ds]['test_n'], test_high=R[ds]['test_high'])
    # primary contrasts, both tasks
    for task, metric, d in (('reg', 'rmse', 4), ('cls', 'f1', 3)):
        L = []
        for ds in ('reddit', 'multisource'):
            for c in R[ds]['contrasts']:
                if c['primary'] and c['task'] == task:
                    L.append(contrast_row(f"{'Reddit' if ds == 'reddit' else 'Multisource'} & {cname(c['contrast'])}", c, d))
            L.append('\\midrule')
        tex(f'contrasts_{task}', '\n'.join(L[:-1]))
    # view effects (multisource, posts and summaries) for the cls and reg tasks: rgcn and pooled families
    for task, metric, d in (('reg', 'rmse', 4), ('cls', 'f1', 3)):
        L = []
        for ds in ('reddit', 'multisource'):
            for c in R[ds]['contrasts']:
                if c['task'] == task and c['metric'] == metric and ':' in c['contrast'] and c['contrast'].split(':')[0] in ARMS:
                    arm, rest = c['contrast'].split(': ')
                    L.append(f"{'Reddit' if ds == 'reddit' else 'Multisource'} & {NAME[arm]} & {rest.replace(' - ', ' $-$ ')} & "
                             f"{c['difference']:+.{d}f} & [{c['low']:+.{d}f}, {c['high']:+.{d}f}] & {fmt_reading(c['reading'])} \\\\")
        tex(f'views_{task}', '\n'.join(L))
    # classification tables
    for metric in ('f1', 'ap'):
        L = []
        for a in ARMS:
            cells = []
            for ds in ('reddit', 'multisource'):
                rows = {r['view']: r for r in R[ds]['classification'] if r['arm'] == a and r['source'] == 'classifier'}
                best = {v: max(r[metric] for r in R[ds]['classification'] if r['view'] == v and r['source'] == 'classifier') for v in VIEWS[ds]}
                for v in VIEWS[ds]:
                    x = rows[v][metric]; s = f'{x:.3f}'
                    cells.append(f'\\textbf{{{s}}}' if x == best[v] else s)
            L.append(f"{NAME[a]} & " + ' & '.join(cells) + ' \\\\')
        L.append('\\midrule')
        for ref in ('always "no"', 'CVSS base score (cut-off: max validation F1)'):
            cells = []
            for ds in ('reddit', 'multisource'):
                x = [r for r in R[ds]['classification_references'] if r['reference'] == ref][0]
                cells += [f"{x[metric]:.3f}"] * len(VIEWS[ds])
            lab_ = "Always ``no''" if ref.startswith('always') else 'CVSS base score'
            L.append(f"{lab_} & " + ' & '.join(cells) + ' \\\\')
        tex(f'cls_{metric}', '\n'.join(L))
    # detail of the best classifier per dataset and view
    L = []
    for ds in ('reddit', 'multisource'):
        for v in VIEWS[ds]:
            rows = [r for r in R[ds]['classification'] if r['view'] == v and r['source'] == 'classifier']
            b = max(rows, key=lambda r: r['f1'])
            cm = b['confusion']
            L.append(f"{'Reddit' if ds == 'reddit' else 'Multisource'} & {v} & {NAME[b['arm']]} & {b['f1']:.3f} & {b['precision']:.3f} & {b['recall']:.3f} & "
                     f"{b['accuracy']:.4f} & {b['ap']:.3f} & {b['auroc']:.3f} & {cm['tp']:.1f} / {cm['fp']:.1f} / {cm['fn']:.1f} \\\\")
        L.append('\\midrule')
    tex('cls_best', '\n'.join(L[:-1]))
    for ds in R:
        F['day60'][ds]['classification'] = [r for r in R[ds]['classification']]
        F['day60'][ds]['classification_references'] = R[ds]['classification_references']
        F['day60'][ds]['val_high'] = R[ds]['validation_high']


def kev():
    R = {'reddit': rd(KV / 'report/kv01.json'), 'multisource': rd(MK / 'report/mk01.json')}
    F['kev'] = {ds: dict(arms=R[ds]['arms'], references=R[ds]['references'], test_n=R[ds]['test_n'], test_pos=R[ds]['test_pos'],
                         val_pos=R[ds]['validation_pos']) for ds in R}
    for metric in ('f1', 'ap'):
        L = []
        for a in ARMS:
            cells = []
            for ds in ('reddit', 'multisource'):
                rows = {r['view']: r for r in R[ds]['arms'] if r['arm'] == a}
                best = {v: max(r[metric] for r in R[ds]['arms'] if r['view'] == v) for v in VIEWS[ds]}
                for v in VIEWS[ds]:
                    x = rows[v][metric]; s = f'{x:.3f}'
                    cells.append(f'\\textbf{{{s}}}' if x == best[v] else s)
            L.append(f"{NAME[a]} & " + ' & '.join(cells) + ' \\\\')
        L.append('\\midrule')
        for i, ref in enumerate(['always "no"', 'CVSS base score (cut-off: max validation F1)', 'description exploitation phrase (flag = yes)']):
            cells = []
            for ds in ('reddit', 'multisource'):
                x = [r for r in R[ds]['references'] if r['reference'] == ref][0]
                cells += [f"{x[metric]:.3f}"] * len(VIEWS[ds])
            L.append(f"{['Always ``no' + chr(39) + chr(39), 'CVSS base score', 'Exploitation phrase in description'][i]} & " + ' & '.join(cells) + ' \\\\')
        tex(f'kev_{metric}', '\n'.join(L))
    L = []
    for ds in ('reddit', 'multisource'):
        for v in VIEWS[ds]:
            b = max([r for r in R[ds]['arms'] if r['view'] == v], key=lambda r: r['f1']); cm = b['confusion']
            L.append(f"{'Reddit' if ds == 'reddit' else 'Multisource'} & {v} & {NAME[b['arm']]} & {b['f1']:.3f} & {b['precision']:.3f} & {b['recall']:.3f} & "
                     f"{b['accuracy']:.4f} & {b['ap']:.3f} & {b['auroc']:.3f} & {cm['tp']:.1f} / {cm['fp']:.1f} / {cm['fn']:.1f} \\\\")
        L.append('\\midrule')
    tex('kev_best', '\n'.join(L[:-1]))
    L = []
    for ds in ('reddit', 'multisource'):
        for c in R[ds]['contrasts']:
            if c['metric'] == 'f1' and (c['primary'] or (c['contrast'].split(':')[0] in ('DM', 'DU', 'DMU') and
                                                        c['contrast'].split(': ')[1] in ('rgcn - pooled', 'rgcn_notab - pooled_notab', 'rgcn - tabular'))):
                v = c['contrast'].split(':')[0]
                L.append(contrast_row(f"{'Reddit' if ds == 'reddit' else 'Multisource'} & {v} & {cname(c['contrast'])}", c, 3))
        L.append('\\midrule')
    tex('contrasts_kev', '\n'.join(L[:-1]))
    L = []
    for ds in ('reddit', 'multisource'):
        for c in R[ds]['contrasts']:
            if c['metric'] == 'f1' and c['contrast'].split(':')[0] in ARMS:
                arm, rest = c['contrast'].split(': ')
                L.append(f"{'Reddit' if ds == 'reddit' else 'Multisource'} & {NAME[arm]} & {rest.replace(' - ', ' $-$ ')} & "
                         f"{c['difference']:+.3f} & [{c['low']:+.3f}, {c['high']:+.3f}] & {fmt_reading(c['reading'])} \\\\")
    tex('views_kev', '\n'.join(L))


def forecast():
    R = {'reddit': rd(DF / 'report/df04.json'), 'multisource': rd(MF / 'report/mf01.json')}
    F['forecast'] = {ds: dict(metrics=R[ds]['metrics'], coverage=R[ds]['coverage']) for ds in R}
    L = []
    for ds in ('reddit', 'multisource'):
        for c in CELLS:
            m = {x['arm']: x for x in R[ds]['metrics'] if x['cell'] == c}
            cells = [f"{m['persistence']['rmse']:.4f}"]
            best = max(m[a]['skill_vs_persistence'] for a in FARMS)
            for a in FARMS:
                s = f"{100 * m[a]['skill_vs_persistence']:+.1f}"
                cells.append(f'\\textbf{{{s}}}' if m[a]['skill_vs_persistence'] == best and best > 0.0005 else s)
            L.append(f"{'Reddit' if ds == 'reddit' else 'Multisource'} & {arrow(c)} & {R[ds]['coverage'][c]['test_cves'] if isinstance(R[ds]['coverage'][c], dict) and 'test_cves' in R[ds]['coverage'][c] else ''} & " + ' & '.join(cells) + ' \\\\')
        L.append('\\midrule')
    tex('forecast_skill', '\n'.join(L[:-1]))
    L = []
    for ds in ('reddit', 'multisource'):
        for c in R[ds]['intervals']:
            if c['primary']:
                lab = ' $-$ '.join(NAME.get(p, p) for p in c['contrast'].split(' - '))
                L.append(f"{'Reddit' if ds == 'reddit' else 'Multisource'} & {arrow(c['cell'])} & {lab} & "
                         f"{c['difference']:+.5f} & [{c['low']:+.5f}, {c['high']:+.5f}] & {fmt_reading(c['reading'])} \\\\")
        L.append('\\midrule')
    tex('contrasts_forecast', '\n'.join(L[:-1]))
    L = []
    for ds in ('reddit', 'multisource'):
        for c in ('0->90', '30->90'):
            m = {x['arm']: x for x in R[ds]['metrics'] if x['cell'] == c}
            for a in ['persistence'] + FARMS:
                x = m[a]
                bands = [x.get(k) for k in ('rmse_days_1_7', 'rmse_days_8_14', 'rmse_days_15_30', 'rmse_days_31_60', 'rmse_days_61_90')]
                cells = ['--' if b is None or b != b else f'{b:.4f}' for b in bands]
                L.append(f"{'Reddit' if ds == 'reddit' else 'Multisource'} & {arrow(c)} & {NAME[a]} & " + ' & '.join(cells) + ' \\\\')
            L.append('\\midrule')
    tex('forecast_bands', '\n'.join(L[:-1]))


# ------------------------------------------------------------------ Day-60 examples and score bands
def preds(ds, view, arm):
    d = RC if ds == 'reddit' else MG
    fs = sorted(glob.glob(str(d / f'fits/reg_{view}_{arm}_s*.json')))
    js = [json.load(open(f)) for f in fs]
    return js[0]['test_cve'], np.array([j['test_prediction'] for j in js], float)


def examples():
    out = {}
    for ds in ('reddit', 'multisource'):
        lab, roles, _ = (load_reddit() if ds == 'reddit' else load_multi())
        test = roles['test']; y = np.array([lab[c]['y60'] for c in test])
        tr = np.array([lab[c]['y60'] for c in roles['train']]); med = float(np.median(tr))
        P = {}
        for v in VIEWS[ds]:
            for a in ARMS:
                cv, p = preds(ds, v, a); assert cv == test; P[(v, a)] = p
        # fixed selection rule: 5 highest actual; 3 from 0.01-0.1 closest to the band median; 3 closest to the test median
        o = np.argsort(-y, kind='stable')[:5]
        band = np.where((y >= .01) & (y < .1))[0]; bm = np.median(y[band])
        mid = band[np.argsort(np.abs(y[band] - bm), kind='stable')[:3]]
        typ = np.argsort(np.abs(y - np.median(y)), kind='stable')[:3]
        pick = [(i, 'high') for i in o] + [(i, 'middle') for i in mid] + [(i, 'typical') for i in typ]
        pv = 'DM' if ds == 'reddit' else 'DMU'
        L = []
        for i, b in pick:
            row = f"{test[i]} & {b} & {y[i]:.4f}"
            for v in ('D', pv):
                p = P[(v, 'rgcn')][:, i].mean(); e = p - y[i]
                row += f" & {p:.4f} & {100 * e:+.2f} & {100 * e / y[i]:+,.0f}\\%"
            L.append(row + ' \\\\')
        tex(f'examples_{ds}', '\n'.join(L))
        # score bands
        bands = [('below 0.01', y < .01), ('0.01 to 0.1', (y >= .01) & (y < .1)), ('0.1 and above', y >= .1), ('all test CVEs', np.ones(len(y), bool))]
        models = [('Constant (training median)', np.full((1, len(y)), med)), ('Pooled text + S (D)', P[('D', 'pooled')]),
                  ('TPG + R-GCN + S (D)', P[('D', 'rgcn')]), (f'TPG + R-GCN + S ({pv})', P[(pv, 'rgcn')])]
        L, bandfacts = [], {}
        for mname, ps in models:
            for bn, m in bands:
                e = ps[:, m] - y[m]
                mae = float(np.mean([np.abs(x).mean() for x in e])); rmse = float(np.mean([np.sqrt((x ** 2).mean()) for x in e]))
                mp = float(ps[:, m].mean()); under = float(np.mean([(x < 0).mean() for x in e]))
                bandfacts[f'{mname} | {bn}'] = dict(n=int(m.sum()), mean_actual=float(y[m].mean()), mean_pred=mp, mae=mae, rmse=rmse, under=under)
                L.append(f"{mname if bn == 'below 0.01' else ''} & {bn} & {n(m.sum())} & {y[m].mean():.4f} & {mp:.4f} & {mae:.4f} & {100 * mae:.2f} & {rmse:.4f} & {100 * under:.0f}\\% \\\\")
            L.append('\\midrule')
        tex(f'bands_{ds}', '\n'.join(L[:-1]))
        # high-score CVEs: mean prediction for every model and view
        hi = y >= .1
        hf = {}
        for v in VIEWS[ds]:
            for a in ARMS:
                p = P[(v, a)]; hf[f'{v} {a}'] = dict(mean=float(p[:, hi].mean()), max=float(p[:, hi].max()), under=float((p[:, hi] < y[hi]).mean()),
                                                      mae=float(np.mean(np.abs(p[:, hi] - y[hi]))))
        share_const = float(((med - y[hi]) ** 2).sum() / ((med - y) ** 2).sum())
        pr = P[('D', 'rgcn')]; share_rgcn = float(np.mean([((p[hi] - y[hi]) ** 2).sum() / ((p - y) ** 2).sum() for p in pr]))
        out[ds] = dict(train_median=med, test_median=float(np.median(y)), high_n=int(hi.sum()), high_mean=float(y[hi].mean()),
                       high_median=float(np.median(y[hi])), bands=bandfacts, high_by_model=hf, sq_share_const=share_const,
                       sq_share_rgcn_D=share_rgcn, picks=[test[i] for i, _ in pick], post_view=pv)
    F['examples'] = out
    L = []
    for a in ARMS:
        cells = []
        for ds in ('reddit', 'multisource'):
            for v in VIEWS[ds]:
                x = out[ds]['high_by_model'][f'{v} {a}']; cells.append(f"{x['mean']:.3f}")
        L.append(f"{NAME[a]} & " + ' & '.join(cells) + ' \\\\')
    L.append('\\midrule')
    L.append('Actual mean (high CVEs) & ' + ' & '.join([f"{out['reddit']['high_mean']:.3f}"] * 2 + [f"{out['multisource']['high_mean']:.3f}"] * 4) + ' \\\\')
    tex('high_pred', '\n'.join(L))
    np.savez(OUT / 'day60_points.npz', **{f'{ds}_{k}': v for ds in ('reddit', 'multisource') for k, v in
                                          (('y', np.array([1.0])),)})


# ------------------------------------------------------------------ ranking by the Day-60 estimate (RK01)
RK = CA / '30_rk01_ranking'
POSTV = {'reddit': 'DM', 'multisource': 'DMU'}


def ranking():
    R = json.load(open(RK / 'report/rk01.json')); F['ranking'] = {}
    ab = {'better': '\\textbf{better}', 'worse': '\\textit{worse}', 'no established difference': '\\ned{}'}
    for ds, r in R.items():
        rows = {(x['task'], x['view'], x['arm']): x for x in r['rows']}
        cv = rows[('ref', '-', 'cvss')]; hi = r['high']
        L = [f"-- & Random order & -- & 0.500 & -- & {r['prevalence']:.3f} & 5\\% & -- & {0.05 * hi:.1f} & 10\\% & {r['test_mean']:.4f} & -- & -- \\\\",
             f"-- & CVSS base score & {cv['spearman']:.2f} & {cv['auroc']:.3f} & [{cv['auroc_low']:.2f}, {cv['auroc_high']:.2f}] & {cv['ap']:.3f} & "
             f"{100 * cv['r05']:.0f}\\% & [{100 * cv['r05_low']:.0f}, {100 * cv['r05_high']:.0f}] & {cv['hits05']:.1f} & {100 * cv['r10']:.0f}\\% & {cv['top5_mean']:.4f} & -- & -- \\\\",
             '\\midrule']
        for v in VIEWS[ds]:
            for a in ARMS:
                x, c = rows[('reg', v, a)], rows[('cls', v, a)]
                L.append(f"{v if a == ARMS[0] else ''} & {NAME[a]} & {x['spearman']:.2f} & {x['auroc']:.3f} & [{x['auroc_low']:.2f}, {x['auroc_high']:.2f}] & "
                         f"{x['ap']:.3f} & {100 * x['r05']:.0f}\\% & [{100 * x['r05_low']:.0f}, {100 * x['r05_high']:.0f}] & {x['hits05']:.1f} & "
                         f"{100 * x['r10']:.0f}\\% & {x['top5_mean']:.4f} & {c['auroc']:.3f} & {100 * c['r05']:.0f}\\% \\\\")
            L.append('\\midrule')
        tex(f'rank_{ds}', '\n'.join(L[:-1]))
        C = {(c['contrast'], c['metric']): c for c in r['contrasts']}

        def crow(label, key, p1, p0, dsl):
            cells = []
            for m in ('auroc', 'r05'):
                c = C[(key, m)]; d = p1[m] - p0[m]; s = 100 if m == 'r05' else 1; f = '+.0f' if m == 'r05' else '+.3f'
                lo, hi_ = s * c['low'], s * c['high']; ff = '.0f' if m == 'r05' else '.3f'
                cells.append(f"{s * d:{f}} & [{lo:{'+' + ff}}, {hi_:{'+' + ff}}] & {ab[c['reading']]}")
            return f"{dsl} & {label} & " + ' & '.join(cells) + ' \\\\'
        K = []
        dsl = 'Reddit' if ds == 'reddit' else 'Multisource'
        for v in VIEWS[ds]:
            g = lambda a, t='reg': rows[(t, v, a)]
            K.append(crow(f"{v}: \\RG{{}} + S $-$ CVSS", f'{v}: rgcn - CVSS', g('rgcn'), cv, dsl))
            K.append(crow(f"{v}: \\RG{{}} + S $-$ Pooled text + S", f'{v}: rgcn - pooled', g('rgcn'), g('pooled'), dsl))
            K.append(crow(f"{v}: \\RG{{}} + S $-$ TPG (no MP) + S", f'{v}: rgcn - nodes', g('rgcn'), g('nodes'), dsl))
            K.append(crow(f"{v}: \\RG{{}} $-$ Pooled text", f'{v}: rgcn_notab - pooled_notab', g('rgcn_notab'), g('pooled_notab'), dsl))
            K.append(crow(f"{v}: \\RG{{}} + S, estimate $-$ classifier", f'{v}: rgcn regression - classifier', g('rgcn'), g('rgcn', 'cls'), dsl))
            K.append(crow(f"{v}: Pooled text + S, estimate $-$ classifier", f'{v}: pooled regression - classifier', g('pooled'), g('pooled', 'cls'), dsl))
            K.append('\\midrule')
        tex(f'rank_contrasts_{ds}', '\n'.join(K[:-1]))
        V = []
        pairs = [('DM', 'D')] if ds == 'reddit' else [('DM', 'D'), ('DMU', 'D')]
        for v1, v0 in pairs:
            for a in ('rgcn', 'rgcn_notab', 'pooled', 'pooled_notab'):
                V.append(crow(f"{NAME[a]}: {v1} $-$ {v0}", f'{a}: {v1} - {v0}', rows[('reg', v1, a)], rows[('reg', v0, a)], dsl))
        F['ranking'][ds] = dict(V=V, n=r['n'], high=hi, prevalence=r['prevalence'], test_mean=r['test_mean'], draws=r['draws'], unit=r['unit'],
                                cvss=dict(auroc=cv['auroc'], r05=cv['r05'], hits05=cv['hits05']),
                                spearman_range=[min(x['spearman'] for k, x in rows.items() if k[0] == 'reg'),
                                                max(x['spearman'] for k, x in rows.items() if k[0] == 'reg')])
    tex('rank_views', '\n'.join(F['ranking']['reddit'].pop('V') + ['\\midrule'] + F['ranking']['multisource'].pop('V')))


def main():
    splits(); features(); tpg(); settings(); epochs(); day60(); kev(); forecast(); examples(); ranking()
    json.dump(F, open(OUT / 'facts.json', 'w'), indent=1, default=float)
    print('tables:', sorted(p.name for p in TAB.glob('*.tex')))


if __name__ == '__main__':
    main()
