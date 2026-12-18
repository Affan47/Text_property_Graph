"""MA02: the tabular (structured) features and the graph structure of the multisource dataset, before step 2.

Population: the 4,301 MT01 role CVEs (train 2,546, validation 1,104, test 651). Test outcomes are included under the
standing rule. Nothing here chooses a model setting; X60 was chosen earlier on the timing principle.
Inputs:
  - MT01 data/ (roles, labels, structured.npz with X and X60, the packs D/DM/DU/DMU);
  - the raw multisource file for the raw fields;
  - the earlier pipeline's structured transform (epss.reddit_primary.structured), the same one that built X.
Sections:
  A  the 53 columns
  B  CVSS coverage: version, scoring source, NVD status, what the encoder keeps
  C  CVSS metric distributions per role and the train -> validation/test shift (total variation distance)
  D  CVSS score and severity
  E  reference-link counts as collected (X) and as of Day 60 (X60)
  F  single-feature association with high (Day-60 EPSS >= 0.1) and KEV by Day 60 (AUROC per role)
  G  tabular-only reference models fitted on train:
       - logistic regression for high and KEV60;
       - ridge regression for Day-60 EPSS;
     each with X / X60 and column subsets. Validation and test reported; descriptive only.
  H  graph structure per view and role: nodes, edges, node types, node sources, edge types
Writes report/ma02.md, report/ma02.json.

    python -B -W ignore analyze_tab.py
"""
import json, math, sys
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score, average_precision_score

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; OUT = HERE / 'report'; OUT.mkdir(exist_ok=True)
MT = ROOT / 'experiments/24_mt01_multisource_tpg'
SRC = ROOT / 'SummTPGVul/Sec4AI4Sec-EPSS/Data_Files/epss_recollected_2026-09-30_smp.json'
sys.path.insert(0, str(ROOT / 'EPSS_TPG/02_prediction/01_package'))
from epss.reddit_primary import structured as ST
ROLES = ['train', 'validation', 'test']
NODE_TYPES = ['DOCUMENT', 'PARAGRAPH', 'SENTENCE', 'TOKEN', 'ENTITY', 'PREDICATE', 'ARGUMENT', 'CONCEPT', 'NOUN_PHRASE',
              'VERB_PHRASE', 'CLAUSE', 'MENTION', 'TOPIC']          # tpg.schema.types.NodeType order (x columns 0-12)
SRC_NAMES = {-1: 'root', 0: 'description', 1: 'posts', 2: 'summaries'}   # TF01 packer
METRICS = ['AV', 'AC', 'PR', 'UI', 'S', 'C', 'I', 'A']


def D(s): return date.fromisoformat(str(s)[:10])
def md(df, f='.3g'): return df.to_markdown(index=False, floatfmt=f)
def auc(y, s):
    y, s = np.asarray(y), np.asarray(s, float)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) and np.ptp(s) > 0 else float('nan')
def ap(y, s): return float(average_precision_score(y, s)) if 0 < np.sum(y) < len(y) else float('nan')
def tv(p, q): return 0.5 * sum(abs(p.get(k, 0) - q.get(k, 0)) for k in set(p) | set(q))


def main():
    roles = json.load(open(MT / 'data/roles.json')); lab = json.load(open(MT / 'data/labels.json'))
    role = {c: r for r in ROLES for c in roles[r]}; order = [c for r in ROLES for c in roles[r]]
    z = np.load(MT / 'data/structured.npz'); pos = {c: i for i, c in enumerate(z['ids'].tolist())}; names = z['names'].tolist()
    X, X60 = z['X'].astype(float), z['X60'].astype(float)
    raw = {r['cve']: r for r in json.load(open(SRC)) if r['cve'] in role}
    state = json.load(open(ROOT / 'EPSS_TPG/04_data/05_shared_architecture_inputs/02_previous_multisource_v1/structured_state.json'))
    rows = []
    for c in order:
        x = raw[c]; pub = D(x['published_date']); vec = x.get('cvss_vector') or ''
        cats, nums, issues = ST.parse({k: x.get(k) for k in ST.FIELDS})
        off = {u['url']: (D(u['earliest_added_date']) - pub).days for u in x['url_change_dates'] if u.get('earliest_added_date')}
        al = set(x.get('all_sources_urls') or []); gu = set(x.get('github_only_urls') or []); nu = set(x.get('non_github_urls') or [])
        al60 = {u for u in al if u in off and off[u] <= 60}
        src = x.get('cvss_vector_source') or 'none'
        rows.append(dict(cve=c, role=role[c], pub=pub, y60=lab[c]['y60'], high=lab[c]['high'], kev60=lab[c]['kev60'],
                         vec_prefix=vec.split('/')[0] if vec else 'none', raw_version=str(x.get('cvss_vector_version')),
                         score_type=type(x.get('cvss_vector_score')).__name__, raw_score=x.get('cvss_vector_score'),
                         severity=str(x.get('cvss_vector_severity')), source='nvd@nist.gov' if src == 'nvd@nist.gov' else ('none' if src == 'none' else 'CNA'),
                         status=str(x.get('vuln_status')), issue=issues[0] if issues else 'ok', enc_version=cats['version'],
                         score=nums['cvss_score'], **{m: cats[m] for m in METRICS},
                         n_all=len(al), n_g=len(gu), n_n=len(nu), n_all60=len(al60), n_g60=len(gu & al60), n_n60=len(nu & al60),
                         n_undated=sum(u not in off for u in al), n_after60=sum(u in off and off[u] > 60 for u in al),
                         n_ref_nvd=x.get('n_references_nvd')))
    df = pd.DataFrame(rows); out = {}
    L = ['# MA02 multisource tabular features and graph structure', '',
         'Population: the 4,301 MT01 role CVEs (train 2,546 / validation 1,104 / test 651). Test outcomes included. Descriptive; '
         'no model setting is chosen here.', '']

    # ---- A inventory
    groups = Counter('CVSS metric one-hot' if n.split('=')[0] in METRICS else 'CVSS version one-hot' if n.startswith('version=') else
                     'CVSS score' if n.startswith('cvss_score') else 'reference-link counts' if n.startswith('log1p_') else 'flags' for n in names)
    L += ['## A. The 53 structured columns', '', md(pd.DataFrame(sorted(groups.items()), columns=['group', 'columns'])), '',
          'Categories are those seen in TRAIN (shared transform fitted on the PS01 train role): ' +
          '; '.join(f'{k}: {", ".join(v)}' for k, v in sorted(state['categories'].items())) + '.',
          'Numeric columns are standardised with the train mean and standard deviation (missing values -> train median, plus an '
          '"observed" flag): ' + '; '.join(f'{k} median {v["median"]:.3g}, mean {v["mean"]:.3g}, sd {v["scale"]:.3g}' for k, v in state['numeric'].items()) + '.', '']
    out['groups'] = dict(groups)

    # ---- B coverage
    def share(col, r): s = df[df.role == r][col].value_counts(normalize=True); return {k: round(float(v), 4) for k, v in s.items()}
    tabs = {}
    for col, title in (('vec_prefix', 'raw CVSS vector version'), ('source', 'CVSS scorer'), ('status', 'NVD status'),
                       ('issue', 'encoder outcome'), ('enc_version', 'encoded version column')):
        t = pd.DataFrame({r: share(col, r) for r in ROLES}).fillna(0).reset_index().rename(columns={'index': title})
        tabs[col] = t; out[f'B_{col}'] = t.to_dict('records')
    L += ['## B. CVSS coverage', '', 'Shares of CVEs per role.', '']
    for col in tabs: L += [md(tabs[col]), '']
    kept = df.groupby('role').apply(lambda g: (g.issue == 'ok').mean()).reindex(ROLES)
    L += [f'Vectors the encoder keeps (CVSS 3.0/3.1 only): ' + ', '.join(f'{r} {kept[r]:.1%}' for r in ROLES) +
          '. Everything else (CVSS 4.0, 2.0 or no vector) is encoded as all-MISSING: no metric, no score.', '']
    out['B_encoded'] = kept.to_dict()

    # ---- C metric distributions and shift
    rowsC = []
    for m in METRICS:
        p = {r: share(m, r) for r in ROLES}
        rowsC.append(dict(metric=m, train=', '.join(f'{k} {v:.0%}' for k, v in sorted(p['train'].items())),
                          validation=', '.join(f'{k} {v:.0%}' for k, v in sorted(p['validation'].items())),
                          test=', '.join(f'{k} {v:.0%}' for k, v in sorted(p['test'].items())),
                          tv_train_val=tv(p['train'], p['validation']), tv_train_test=tv(p['train'], p['test'])))
        # among encoded vectors only
        g = df[df.issue == 'ok']; q = {r: g[g.role == r][m].value_counts(normalize=True).to_dict() for r in ROLES}
        rowsC[-1].update(tv_encoded_train_test=tv(q['train'], q['test']))
    C = pd.DataFrame(rowsC)
    L += ['## C. CVSS metrics per role', '', 'Category shares (MISSING = vector not encodable). tv = total variation distance '
          '(0 = same distribution, 1 = disjoint); "encoded" = among CVEs with a 3.0/3.1 vector.', '', md(C, '.2f'), '']
    out['C'] = C.to_dict('records')

    # ---- D score and severity
    def dsum(g):
        s = g.score.dropna()
        return pd.Series(dict(cves=len(g), score_observed=s.size / len(g), median=s.median(), ge7=(s >= 7).mean(), ge9=(s >= 9).mean(),
                              raw_score_any=g.raw_score.notna().mean()))
    Dt = df.groupby('role').apply(dsum).reindex(ROLES).reset_index()
    sev = pd.DataFrame({r: share('severity', r) for r in ROLES}).fillna(0).reset_index().rename(columns={'index': 'raw severity'})
    L += ['## D. CVSS score', '', 'score_observed = the encoder has a score (3.0/3.1 vector). ge7 / ge9 among observed scores. '
          'raw_score_any = the raw file has a score of any version.', '', md(Dt), '', md(sev), '']
    out['D'] = Dt.to_dict('records'); out['D_severity'] = sev.to_dict('records')

    # ---- E links
    def esum(g):
        return pd.Series(dict(all_median=g.n_all.median(), all_mean=g.n_all.mean(), all60_median=g.n_all60.median(), all60_mean=g.n_all60.mean(),
                              github_share=(g.n_g > 0).mean(), github60_share=(g.n_g60 > 0).mean(), nongh_mean=g.n_n.mean(), nongh60_mean=g.n_n60.mean(),
                              urls_after60=g.n_after60.sum() / max(g.n_all.sum(), 1), urls_undated=g.n_undated.sum() / max(g.n_all.sum(), 1),
                              cves_changed=(g.n_all60 != g.n_all).mean(), nref_equals_all=(g.n_ref_nvd.astype(float) == g.n_all).mean()))
    E = df.groupby('role').apply(esum).reindex(ROLES).reset_index()
    L += ['## E. Reference-link counts', '', 'X uses the URL lists as collected (2026); X60 keeps only URLs whose NVD earliest_added_date is '
          'on or before Day 60. urls_after60 / urls_undated = share of all URL entries. nref_equals_all = n_references_nvd equals the '
          'all-sources list length.', '', md(E), '']
    out['E'] = E.to_dict('records')

    # ---- F single-feature association
    feats = {'CVSS score (encoded)': lambda g: g.score.fillna(-1), 'raw severity CRITICAL': lambda g: (g.severity == 'CRITICAL').astype(float),
             'AV=N': lambda g: (g.AV == 'N').astype(float), 'PR=N': lambda g: (g.PR == 'N').astype(float), 'UI=N': lambda g: (g.UI == 'N').astype(float),
             'C=H': lambda g: (g.C == 'H').astype(float), 'vector encodable': lambda g: (g.issue == 'ok').astype(float),
             'CNA-scored': lambda g: (g.source == 'CNA').astype(float),
             'links as collected': lambda g: g.n_all, 'links by Day 60': lambda g: g.n_all60,
             'non-GitHub links as collected': lambda g: g.n_n, 'non-GitHub links by Day 60': lambda g: g.n_n60,
             'GitHub link present': lambda g: (g.n_g > 0).astype(float), 'GitHub link by Day 60': lambda g: (g.n_g60 > 0).astype(float)}
    rowsF = []
    for name, f in feats.items():
        r_ = dict(feature=name)
        for t in ('high', 'kev60'):
            for r in ROLES:
                g = df[df.role == r]; r_[f'{t}_{r}'] = auc(g[t], f(g))
        rowsF.append(r_)
    F = pd.DataFrame(rowsF)
    L += ['## F. Single-feature AUROC', '', 'AUROC of each feature for high (Day-60 EPSS >= 0.1) and KEV by Day 60, per role (0.5 = no '
          'signal; below 0.5 = reversed). Positives: high 132 / 50 / 21, KEV60 187 / 49 / 28.', '', md(F, '.2f'), '']
    rates = df.groupby(['role', 'issue']).agg(n=('cve', 'size'), high=('high', 'mean'), kev60=('kev60', 'mean')).reset_index()
    L += ['High and KEV60 rates by encoder outcome:', '', md(rates), '']
    out['F'] = F.to_dict('records'); out['F_rates'] = rates.to_dict('records')

    # ---- G tabular reference models
    idx = {r: [pos[c] for c in roles[r]] for r in ROLES}
    cols = {'all 53': list(range(53)), 'CVSS only (44)': [i for i, n in enumerate(names) if not n.startswith('log1p_') and not n.startswith('github_url')],
            'links only (8)': [i for i, n in enumerate(names) if n.startswith('log1p_') or n.startswith('github_url')]}
    rowsG = []
    for mname, M in (('X (as collected)', X), ('X60 (by Day 60)', X60)):
        for cname, cc in cols.items():
            if mname.startswith('X60') and cname == 'CVSS only (44)': continue          # identical to X
            A = {r: M[idx[r]][:, cc] for r in ROLES}
            for t in ('high', 'kev60'):
                y = {r: np.asarray([lab[c][t] for c in roles[r]]) for r in ROLES}
                m = LogisticRegression(C=1.0, max_iter=5000).fit(A['train'], y['train'])
                rowsG.append(dict(model=f'logistic {t}', matrix=mname, columns=cname,
                                  **{f'AUROC_{r}': auc(y[r], m.predict_proba(A[r])[:, 1]) for r in ('validation', 'test')},
                                  **{f'AP_{r}': ap(y[r], m.predict_proba(A[r])[:, 1]) for r in ('validation', 'test')},
                                  base_rate_test=float(y['test'].mean())))
            y = {r: np.asarray([lab[c]['y60'] for c in roles[r]]) for r in ROLES}
            m = Ridge(alpha=1.0).fit(A['train'], y['train'])
            rm = lambda r, p: float(np.sqrt(np.mean((np.clip(p, 0, 1) - y[r]) ** 2)))
            rowsG.append(dict(model='ridge y60 RMSE', matrix=mname, columns=cname,
                              **{f'RMSE_{r}': rm(r, m.predict(A[r])) for r in ('validation', 'test')}))
    G = pd.DataFrame(rowsG)
    yv = {r: np.asarray([lab[c]['y60'] for c in roles[r]]) for r in ROLES}
    const = {k: {r: float(np.sqrt(np.mean((v - yv[r]) ** 2))) for r in ('validation', 'test')}
             for k, v in (('train median', np.median(yv['train'])), ('train mean', yv['train'].mean()), ('validation median', np.median(yv['validation'])))}
    L += ['## G. Tabular-only reference models (fitted on train)', '',
          'Logistic regression (C = 1) for high and KEV60; ridge (alpha = 1) for Day-60 EPSS (RMSE columns; '
          'predictions clipped to [0, 1]). Not tuned; for orientation only. The X / X60 choice was made earlier on the timing '
          'principle, not on these numbers.', '', md(G, '.4f'), '',
          'Constant RMSE: ' + '; '.join(f'{k}: validation {v["validation"]:.5f}, test {v["test"]:.5f}' for k, v in const.items()) + '.', '']
    out['G'] = G.to_dict('records'); out['G_constants'] = const

    # ---- H graph structure
    inv = {v: k for k, v in json.load(open(MT / 'data/D/label_to_type.json')).items()}
    rowsH, typesH, srcH, edgeH = [], [], [], []
    for view in ('D', 'DM', 'DU', 'DMU'):
        d = MT / f'data/{view}'; ix = json.load(open(d / 'index.json')); nptr = np.asarray(ix['node_ptr']); eptr = np.asarray(ix['edge_ptr'])
        obj_role = np.empty(len(ix['objects']), object); o = {k: i for i, k in enumerate(ix['objects'])}
        for c, k in ix['cve_to_object'].items(): obj_role[o[k]] = role[c]
        nn, ne = np.diff(nptr), np.diff(eptr)
        node_role = np.repeat(obj_role, nn); edge_role = np.repeat(obj_role, ne)
        x = np.load(d / 'x.npy', mmap_mode='r'); nt = np.empty(len(node_role), np.int8)
        for a in range(0, len(nt), 500_000): nt[a:a + 500_000] = np.asarray(x[a:a + 500_000, :13]).argmax(1)
        src = np.load(d / 'src.npy'); et = np.load(d / 'et.npy')
        for r in ROLES:
            sel = obj_role == r; nsel = node_role == r; esel = edge_role == r
            sec = np.isin(et, [t for t, nme in inv.items() if nme.startswith('SEC_')])
            rowsH.append(dict(view=view, role=r, graphs=int(sel.sum()), nodes_mean=nn[sel].mean(), nodes_median=float(np.median(nn[sel])),
                              edges_mean=ne[sel].mean(), edges_per_node=ne[sel].sum() / nn[sel].sum(), sec_edges_mean=float(sec[esel].sum() / sel.sum()),
                              concept_mean=float((nt[nsel] == 7).sum() / sel.sum()), entity_mean=float((nt[nsel] == 4).sum() / sel.sum())))
            cnt = np.bincount(nt[nsel], minlength=13) / nsel.sum()
            typesH.append(dict(view=view, role=r, **{NODE_TYPES[i]: cnt[i] for i in range(13) if cnt[i] > 0.001}))
            sc = Counter(src[nsel].tolist()); tot = sum(sc.values())
            srcH.append(dict(view=view, role=r, **{SRC_NAMES[k]: v / tot for k, v in sorted(sc.items())}))
            ec = np.bincount(et[esel].astype(np.int64), minlength=max(inv) + 1) / esel.sum()
            edgeH.append(dict(view=view, role=r, **{inv[i]: ec[i] for i in sorted(inv) if ec[i] > 0}))
        print(view, 'graph structure done', flush=True)
    H = pd.DataFrame(rowsH); HT = pd.DataFrame(typesH).fillna(0); HS = pd.DataFrame(srcH).fillna(0); HE = pd.DataFrame(edgeH).fillna(0)
    sec_cols = [c for c in HE.columns if c.startswith('SEC_')]
    HE2 = HE[['view', 'role', 'CONTAINS', 'BELONGS_TO', 'DEP', 'NEXT_TOKEN', 'SRL_ARG', 'DISCOURSE', 'RST_RELATION', 'ENTITY_REL']].copy()
    HE2['SEC_* (all)'] = HE[sec_cols].sum(1)
    L += ['## H. Graph structure (MT01 packs)', '', 'Per graph means; edges_per_node = edges / nodes over the role.', '', md(H, '.3g'), '',
          'Node-type shares:', '', md(HT, '.3f'), '', 'Node source shares (root = DOCUMENT root node):', '', md(HS, '.3f'), '',
          'Edge-type shares (main types; SEC_* summed):', '', md(HE2, '.3f'), '']
    out['H'] = H.to_dict('records'); out['H_node_types'] = HT.to_dict('records'); out['H_sources'] = HS.to_dict('records'); out['H_edges'] = HE.to_dict('records')

    (OUT / 'ma02.md').write_text('\n'.join(L))
    json.dump(out, open(OUT / 'ma02.json', 'w'), indent=1, default=str)
    print('\n'.join(L))


if __name__ == '__main__':
    main()
