"""DD01 step 2: deep descriptive analysis of both collections from cache/ (built by build_table.py).

Test-role CVEs contribute input-side statistics only; their outcomes were never loaded.
Outcome statistics use train, validation and outside-role CVEs, labelled per role.
Writes report/NN_*.md, report/REPORT.md and report/results.json. No training, no project writes.
"""
import json, os, re
from collections import Counter
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__)); C = os.path.join(HERE, 'cache'); R = os.path.join(HERE, 'report')
os.makedirs(R, exist_ok=True)
df = pd.read_pickle(f'{C}/cves.pkl'); P = pd.read_pickle(f'{C}/posts.pkl'); U = pd.read_pickle(f'{C}/urls.pkl')
Z = np.load(f'{C}/epss.npz'); integ = json.load(open(f'{C}/integrity.json'))
E = pd.DataFrame({'collection': Z['coll'], 'cve': Z['cve']}); SC = Z['scores']; ST = Z['status']
for d in (0, 1, 7, 14, 30, 60, 90): E[f'd{d}'] = SC[:, d]
E['max90'] = np.nanmax(np.where(np.isnan(SC), -1, SC), axis=1); E.loc[E.max90 < 0, 'max90'] = np.nan
E['n_obs'] = (~np.isnan(SC)).sum(1); E['first_obs'] = [int(np.argmax(~np.isnan(r))) if (~np.isnan(r)).any() else -1 for r in SC]
df = df.merge(E, on=['collection', 'cve'], how='left')
df['high60'] = np.where(df.d60.isna(), np.nan, (df.d60 >= 0.1).astype(float))
ORDER = ['train', 'validation', 'test', 'outside']; COLLS = ['multisource', 'reddit']
NT = df[df.role != 'test']
OUT, RES = [], {}


def md(t, floatfmt='.4g'):
    return t.to_markdown(index=False, floatfmt=floatfmt) if len(t) else '(empty)'


def section(n, title, body):
    text = f'## {n}. {title}\n\n' + '\n\n'.join(body) + '\n'
    open(f'{R}/{n:02d}_{re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")}.md', 'w').write(text); OUT.append(text)


def q(s, qs=(0.1, 0.25, 0.5, 0.75, 0.9, 0.99)):
    s = pd.Series(s).dropna()
    return {f'p{int(x*100)}': (float(s.quantile(x)) if len(s) else np.nan) for x in qs} | {'n': int(len(s)), 'mean': float(s.mean()) if len(s) else np.nan}


def auc(y, s):
    m = ~(pd.isna(y) | pd.isna(s)); y = np.asarray(y)[m]; s = np.asarray(s)[m]
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else np.nan


def version(d):
    if d is None or pd.isna(d): return None
    d = str(d)
    return 'pre' if d < '2021-04-14' else 'v1' if d < '2022-02-04' else 'v2' if d < '2023-03-07' else 'v3' if d < '2025-03-17' else 'v4' if d < '2026-06-15' else 'v5'


df['target_date'] = pd.to_datetime(df.pub) + pd.Timedelta(days=60)
df['target_version'] = [version(str(d)[:10]) if pd.notna(d) else None for d in df.target_date]
NT = df[df.role != 'test']

# ---------------- 1. integrity
b = []
t = pd.DataFrame([{'collection': k, 'MB': round(v['bytes'] / 2**20, 1), 'records': v['records'], 'unique CVEs': v['unique_cves'],
                   'fields (union)': len(v['fields']), 'CVEs with NaN values': v['cves_with_nan_values'],
                   'raw NaN tokens': v['nan_tokens_in_text'], 'sha256 (first 16)': v['sha256'][:16]} for k, v in integ.items() if k in COLLS])
b.append(md(t))
ms_f = set(integ['multisource']['fields']); rd_f = set(integ['reddit']['fields'])
b.append(f'Fields only in multisource ({len(ms_f - rd_f)}): ' + ', '.join(sorted(ms_f - rd_f)) + f'. Fields only in Reddit: {sorted(rd_f - ms_f) or "none"}.')
rows = []
for coll in COLLS:
    for k, v in integ[coll]['fields'].items():
        rows.append({'collection': coll, 'field': k, 'present %': 100 * v['present'] / integ[coll]['records'],
                     'non-empty %': 100 * v['nonempty'] / integ[coll]['records'], 'types': ', '.join(f'{a}:{c}' for a, c in v['types'].items())})
b.append('Field presence (a field can be present but empty):\n\n' + md(pd.DataFrame(rows).sort_values(['collection', 'non-empty %']), '.1f'))
b.append(f'Empty descriptions: ' + ', '.join(f'{c} {int((df[df.collection == c].desc_chars == 0).sum())}' for c in COLLS) + '.')
section(1, 'File integrity and field inventory', b)

# ---------------- 2. identity and time
b = []
t = df.groupby(['collection', 'pub_year']).size().unstack(0).fillna(0).astype(int).reset_index()
b.append('CVEs by publication year:\n\n' + md(t))
df['id_vs_pub'] = df.pub_year - df.cve_year
t = df.groupby('collection').id_vs_pub.apply(lambda s: pd.Series({'same year %': 100 * (s == 0).mean(), 'published 1 year after ID %': 100 * (s == 1).mean(),
                                                                   'published 2+ years after ID %': 100 * (s >= 2).mean(), 'max gap years': s.max()})).unstack().reset_index()
b.append('CVE identifier year versus publication year (old IDs can be published years later):\n\n' + md(t, '.3g'))
t = df.groupby(['collection', 'role']).agg(first_pub=('pub', 'min'), last_pub=('pub', 'max'), cves=('cve', 'size')).reset_index()
b.append('Publication-date range per role:\n\n' + md(t))
t = df.groupby(['collection', 'vuln_status']).size().unstack(0).fillna(0).astype(int).reset_index()
b.append('NVD analysis status:\n\n' + md(t))
t = pd.DataFrame([{'collection': c, **q(df[df.collection == c].lastmod_delay)} for c in COLLS])
b.append('Days from publication to the saved last-modified time (inputs reflect this later state):\n\n' + md(t, '.0f'))
section(2, 'Identity and publication time', b)

# ---------------- 3. roles and overlap
b = []
ms = df[df.collection == 'multisource'].set_index('cve'); rd = df[df.collection == 'reddit'].set_index('cve')
shared = sorted(set(ms.index) & set(rd.index))
b.append(f'Shared CVE IDs: {len(shared)}; distinct CVEs across both: {len(set(ms.index) | set(rd.index))}.')
t = pd.crosstab(ms.loc[shared, 'role'].rename('multisource role'), rd.loc[shared, 'role'].rename('reddit role')).reset_index()
b.append('Roles of shared CVEs (rows multisource, columns Reddit):\n\n' + md(t))
sh = pd.DataFrame({'cve': shared, 'ms_role': ms.loc[shared, 'role'].values, 'rd_role': rd.loc[shared, 'role'].values,
                   'same_desc': (ms.loc[shared, 'desc'].values == rd.loc[shared, 'desc'].values),
                   'same_vector_score': (ms.loc[shared, 'cvss_score'].values == rd.loc[shared, 'cvss_score'].values),
                   'same_pub': (ms.loc[shared, 'pub'].values == rd.loc[shared, 'pub'].values)})
both_nt = (sh.ms_role != 'test') & (sh.rd_role != 'test')
d60m = ms.loc[shared, 'd60'].values; d60r = rd.loc[shared, 'd60'].values
sh['same_d60'] = np.where(both_nt & ~np.isnan(d60m.astype(float)) & ~np.isnan(d60r.astype(float)), np.isclose(d60m.astype(float), d60r.astype(float), atol=1e-6), np.nan)
b.append(f'Shared CVEs with identical description {100*sh.same_desc.mean():.1f}%, identical CVSS score {100*sh.same_vector_score.mean():.1f}%, '
         f'identical publication date {100*sh.same_pub.mean():.1f}%. Day-60 EPSS identical in {100*np.nanmean(sh.same_d60):.1f}% of '
         f'{int(np.isfinite(sh.same_d60).sum())} shared non-test CVEs observed in both.')
cross = sh[(sh.ms_role == 'test') & (sh.rd_role.isin(['train', 'validation']))]
b.append(f'Multisource TEST CVEs that sit in Reddit train/validation: {len(cross)}; Reddit TEST CVEs in multisource train/validation: '
         f'{int(((sh.rd_role == "test") & sh.ms_role.isin(["train", "validation"])).sum())}.')
RES['shared'] = len(shared)
section(3, 'Roles and overlap between the collections', b)

# ---------------- 4. EPSS availability (non-test)
b = []
st_counts = []
for coll in COLLS:
    m = Z['coll'] == coll; s = Counter(ST[m].ravel().tolist()); s.pop('', None)
    st_counts.append({'collection': coll, **{k: v for k, v in sorted(s.items())}})
b.append('Daily status cells, Days 0-90, non-test CVEs:\n\n' + md(pd.DataFrame(st_counts).fillna(0)))
t = NT.groupby('collection').apply(lambda g: pd.Series({'CVEs': len(g), 'all 91 observed': int((g.n_obs == 91).sum()), 'none observed': int((g.n_obs == 0).sum()),
                                                        **{f'Day {d} observed %': 100 * g[f'd{d}'].notna().mean() for d in (0, 1, 7, 30, 60, 90)}}), include_groups=False).reset_index()
b.append('Availability per CVE (non-test):\n\n' + md(t, '.1f'))
t = NT[NT.n_obs > 0].groupby('collection').first_obs.apply(lambda s: pd.Series(q(s))).unstack().reset_index()
b.append('First observed day among CVEs with any score:\n\n' + md(t, '.0f'))
t = NT.groupby(['collection', 'role']).apply(lambda g: pd.Series({'CVEs': len(g), 'Day-60 missing': int(g.d60.isna().sum())}), include_groups=False).reset_index()
b.append('Missing Day-60 targets by role (non-test):\n\n' + md(t))
section(4, 'EPSS score availability (non-test)', b)

# ---------------- 5. EPSS target distribution and dynamics (non-test)
b = []
rows = []
for (coll, role), g in NT.groupby(['collection', 'role']):
    rows.append({'collection': coll, 'role': role, **q(g.d60, (0.25, 0.5, 0.75, 0.9, 0.99)), 'high >=0.1': int((g.d60 >= .1).sum()),
                 'high % (of observed)': 100 * (g.d60.dropna() >= .1).mean() if g.d60.notna().any() else np.nan})
b.append('Day-60 EPSS by role (non-test):\n\n' + md(pd.DataFrame(rows), '.4g'))
rows = []
for (coll, ver), g in NT[NT.d60.notna()].groupby(['collection', 'target_version']):
    vc = g.d60.round(5).value_counts()
    rows.append({'collection': coll, 'target version': ver, 'CVEs': len(g), 'median': g.d60.median(), 'mean': g.d60.mean(), 'high %': 100 * (g.d60 >= .1).mean(),
                 'most common value': vc.index[0], 'its share %': 100 * vc.iloc[0] / len(g), 'top-3 values share %': 100 * vc.iloc[:3].sum() / len(g)})
b.append('Day-60 EPSS by EPSS model version in force on the target date (non-test). A large share at one value marks a score floor:\n\n' + md(pd.DataFrame(rows), '.4g'))
t = NT[NT.d60.notna()].groupby(['collection', 'pub_year']).apply(lambda g: pd.Series({'CVEs': len(g), 'high %': 100 * (g.d60 >= .1).mean(), 'median': g.d60.median()}), include_groups=False).reset_index()
b.append('Day-60 EPSS by publication year (non-test):\n\n' + md(t, '.4g'))
rows = []
for coll in COLLS:
    g = NT[(NT.collection == coll) & NT.d7.notna() & NT.d60.notna()]
    rows.append({'collection': coll, 'CVEs with Day 7 and 60': len(g), 'Day 60 equals Day 7 %': 100 * np.isclose(g.d7, g.d60).mean(),
                 'Spearman Day 7 vs 60': g[['d7', 'd60']].corr('spearman').iloc[0, 1], 'below 0.1 on Day 7, >=0.1 on Day 60': int(((g.d7 < .1) & (g.d60 >= .1)).sum()),
                 '>=0.1 on Day 7, below on Day 60': int(((g.d7 >= .1) & (g.d60 < .1)).sum()), 'Day-90 max >=0.1': int((NT[NT.collection == coll].max90 >= .1).sum())})
b.append('Score dynamics within the first 90 days (non-test):\n\n' + md(pd.DataFrame(rows), '.3g'))
t = NT.groupby(['collection', 'epss_from_to_version']).size().unstack(0).fillna(0).astype(int).reset_index()
b.append('Saved EPSS version field per record (a change inside the 91-day window shows as "a->b"):\n\n' + md(t))
section(5, 'EPSS target distribution and dynamics (non-test)', b)

# ---------------- 6. CVSS
b = []
t = df.groupby(['collection', 'role']).apply(lambda g: pd.Series({'CVEs': len(g), 'has vector %': 100 * g.has_vector.mean(),
    'v3.1 %': 100 * (g.cvss_version == 3.1).mean(), 'v3.0 %': 100 * (g.cvss_version == 3.0).mean(), 'source NVD %': 100 * (g.cvss_source == 'nvd@nist.gov').mean(),
    'median score': g.cvss_score.median(), 'CRITICAL %': 100 * (g.severity == 'CRITICAL').mean(), 'HIGH %': 100 * (g.severity == 'HIGH').mean(),
    'MEDIUM %': 100 * (g.severity == 'MEDIUM').mean(), 'LOW %': 100 * (g.severity == 'LOW').mean()}), include_groups=False).reset_index()
b.append('CVSS by collection and role (inputs, test included):\n\n' + md(t, '.3g'))
rows = []
for coll in COLLS:
    g = df[df.collection == coll]
    for comp in ('AV', 'AC', 'PR', 'UI', 'S', 'C', 'I', 'A'):
        vc = g['cv_' + comp].value_counts(normalize=True) * 100
        rows.append({'collection': coll, 'component': comp, **{k: round(v, 1) for k, v in vc.items()}})
b.append('CVSS vector components, % of CVEs:\n\n' + md(pd.DataFrame(rows).fillna(''), '.1f'))
b.append('Top CVSS sources: ' + '; '.join(f'{c}: ' + ', '.join(f'{k} {v}' for k, v in df[df.collection == c].cvss_source.value_counts().head(6).items()) for c in COLLS))
rows = []
for coll in COLLS:
    for role in ('train', 'validation'):
        g = df[(df.collection == coll) & (df.role == role) & df.high60.notna()]
        rows.append({'collection': coll, 'role': role, 'AUROC CVSS score for Day-60 high': auc(g.high60, g.cvss_score),
                     **{f'high % if {s}': 100 * g[g.severity == s].high60.mean() for s in ('CRITICAL', 'HIGH', 'MEDIUM', 'LOW')}})
b.append('How much CVSS alone says about a Day-60 high score:\n\n' + md(pd.DataFrame(rows), '.3g'))
section(6, 'CVSS severity', b)

# ---------------- 7. descriptions
b = []
t = df.groupby(['collection', 'role']).apply(lambda g: pd.Series({**{f'words {k}': v for k, v in q(g.desc_words, (0.1, 0.5, 0.9)).items() if k != 'n'}}), include_groups=False).reset_index()
b.append('Description length in words:\n\n' + md(t, '.0f'))
norm = df.desc.str.lower().str.replace(r'\s+', ' ', regex=True).str.strip()
df['desc_norm'] = norm
rows = []
for coll in COLLS:
    g = df[df.collection == coll]; vc = g.desc_norm.value_counts(); dup = vc[vc > 1]
    rows.append({'collection': coll, 'duplicate texts': len(dup), 'CVEs sharing a text': int(dup.sum()), 'largest group': int(dup.max()) if len(dup) else 0,
                 'example (largest)': (dup.index[0][:90] + '...') if len(dup) else ''})
b.append('Exact duplicate descriptions (lower-cased, spaces normalised):\n\n' + md(pd.DataFrame(rows)))
x = df.groupby(['collection', 'desc_norm']).role.agg(lambda s: tuple(sorted(set(s)))).reset_index()
x = x[x.role.apply(lambda r: 'test' in r and any(k in r for k in ('train', 'validation')))]
b.append(f'Duplicate description texts spanning test and train/validation within a collection: ' + ', '.join(f'{c} {int((x.collection == c).sum())}' for c in COLLS) + '.')
PATS = {'VulDB template ("A vulnerability ... classified as")': r'^a vulnerability (?:was found|has been found|classified as|which was classified)',
        'disputed': r'\*\* ?disputed', 'rejected': r'\*\* ?reject', 'unsupported product': r'unsupported when assigned',
        'mentions "exploit"': r'\bexploit', 'mentions "remote"': r'\bremote'}
FAM = {'remote code execution': r'remote code execution|execute arbitrary code|arbitrary code execution|command injection|code injection',
       'SQL injection': r'sql injection', 'cross-site scripting': r'cross[- ]site scripting|\bxss\b', 'buffer/memory error': r'buffer overflow|out[- ]of[- ]bounds|use[- ]after[- ]free|heap overflow|memory corruption',
       'denial of service': r'denial of service|\bdos\b|crash', 'privilege escalation': r'privilege escalation|escalate privileges|elevation of privilege|gain privileges',
       'auth bypass': r'authentication bypass|bypass authentication|unauthenticated|missing authentication', 'path traversal': r'path traversal|directory traversal',
       'deserialization': r'deserializ', 'CSRF': r'cross[- ]site request forgery|\bcsrf\b', 'information disclosure': r'information disclosure|sensitive information|information exposure'}
rows = []
for coll in COLLS:
    g = df[df.collection == coll]; nt = g[(g.role.isin(['train', 'validation', 'outside'])) & g.high60.notna()]
    for name, pat in {**PATS, **FAM}.items():
        hit = g.desc_norm.str.contains(pat, regex=True); hn = nt.desc_norm.str.contains(pat, regex=True)
        rows.append({'collection': coll, 'pattern': name, 'CVEs %': 100 * hit.mean(), 'non-test with target': int(hn.sum()),
                     'high % if present': 100 * nt[hn].high60.mean() if hn.any() else np.nan, 'high % if absent': 100 * nt[~hn].high60.mean()})
b.append('Wording patterns and vulnerability families (high % uses non-test CVEs with a Day-60 target):\n\n' + md(pd.DataFrame(rows), '.3g'))
if 'orig_desc_differs' in df:
    g = df[df.collection == 'multisource']
    b.append(f'Multisource: saved description differs from the earlier "orig_description" for {int(g.orig_desc_differs.fillna(False).sum())} of {int(g.orig_desc_differs.notna().sum())} CVEs.')
section(7, 'Descriptions', b)

# ---------------- 8. references
b = []
t = df.groupby(['collection', 'role']).apply(lambda g: pd.Series({'median NVD refs': g.n_refs.median(), 'median URLs': g.n_all.median(),
    'p90 URLs': g.n_all.quantile(.9), 'has GitHub %': 100 * (g.n_gh > 0).mean(), 'no URL %': 100 * (g.n_all == 0).mean()}), include_groups=False).reset_index()
b.append('Reference links per CVE:\n\n' + md(t, '.3g'))
UA = U[U.get('from_all', False) == True]
rows = []
for coll in COLLS:
    g = UA[UA.collection == coll]; cov = g.drop_duplicates(['cve', 'domain']).domain.value_counts().head(15)
    n = (df.collection == coll).sum()
    rows += [{'collection': coll, 'domain': k, 'CVEs %': 100 * v / n} for k, v in cov.items()]
b.append('Most common reference domains (share of CVEs citing them at least once):\n\n' + md(pd.DataFrame(rows), '.2f'))
rows = []
for coll in COLLS:
    nt = df[(df.collection == coll) & df.role.isin(['train', 'validation', 'outside']) & df.high60.notna()]
    doms = UA[UA.collection == coll].groupby('cve').domain.apply(set)
    for dom in ('github.com', 'exploit-db.com', 'packetstormsecurity.com', 'vuldb.com', 'wpscan.com', 'huntr.dev', 'cisa.gov'):
        has = nt.cve.map(lambda c: dom in doms.get(c, set()))
        rows.append({'collection': coll, 'domain': dom, 'CVEs (non-test)': int(has.sum()), 'high % with': 100 * nt[has].high60.mean() if has.any() else np.nan, 'high % without': 100 * nt[~has].high60.mean()})
    for lo, hi in ((0, 0), (1, 2), (3, 5), (6, 10), (11, 10**6)):
        m = nt.n_all.between(lo, hi); rows.append({'collection': coll, 'domain': f'URL count {lo}-{hi if hi < 10**6 else "+"}', 'CVEs (non-test)': int(m.sum()), 'high % with': 100 * nt[m].high60.mean() if m.any() else np.nan})
    rows.append({'collection': coll, 'domain': 'AUROC of URL count for Day-60 high', 'high % with': 100 * auc(nt.high60, nt.n_all)})
b.append('Links and the Day-60 high rate (non-test). The last row is AUROC x 100:\n\n' + md(pd.DataFrame(rows), '.3g'))
UM = U[(U.collection == 'multisource') & U.added_offset.notna()]
if len(UM):
    o = UM.added_offset
    b.append(f'Multisource URL history: {len(UM)} dated URL entries; added before publication {100*(o<0).mean():.1f}%, Day 0-7 {100*o.between(0,7).mean():.1f}%, '
             f'Day 8-60 {100*o.between(8,60).mean():.1f}%, after Day 60 {100*(o>60).mean():.1f}%. CVEs with at least one URL added after Day 60: '
             f'{UM[UM.added_offset>60].cve.nunique()} of {UM.cve.nunique()}.')
section(8, 'Reference links', b)

# ---------------- 9. posts
b = []
P['prose'] = ~P.bare & ~P.empty
pc = P.groupby(['collection', 'cve']).agg(n_posts=('text', 'size'), n_prose=('prose', 'sum'), n_epss=('epss_word', 'sum')).reset_index()
df = df.merge(pc, on=['collection', 'cve'], how='left'); df[['n_posts', 'n_prose', 'n_epss']] = df[['n_posts', 'n_prose', 'n_epss']].fillna(0)
t = df.groupby(['collection', 'role']).apply(lambda g: pd.Series({'CVEs': len(g), 'any post %': 100 * (g.n_posts > 0).mean(), 'prose post %': 100 * (g.n_prose > 0).mean(),
    'CVEs with prose': int((g.n_prose > 0).sum()), 'median posts (if any)': g[g.n_posts > 0].n_posts.median(), 'p99 posts': g.n_posts.quantile(.99)}), include_groups=False).reset_index()
b.append('Post coverage (prose = more than a bare CVE number; the project\'s accepted-post rule adds further screens):\n\n' + md(t, '.3g'))
t = P.groupby(['collection', 'platform']).agg(posts=('text', 'size'), bare_pct=('bare', 'mean'), median_chars=('chars', 'median'), epss_word_pct=('epss_word', 'mean')).reset_index()
t['bare_pct'] *= 100; t['epss_word_pct'] *= 100
b.append('Posts by platform:\n\n' + md(t, '.3g'))
rows = []
for coll in COLLS:
    o = P[(P.collection == coll)].offset
    rows.append({'collection': coll, 'posts': len(o), 'no date %': 100 * o.isna().mean(), 'before publication %': 100 * (o < 0).mean(), 'same day %': 100 * (o == 0).mean(),
                 'Day 1-7 %': 100 * o.between(1, 7).mean(), 'Day 8-60 %': 100 * o.between(8, 60).mean(), 'after Day 60 %': 100 * (o > 60).mean()})
b.append('Post dates relative to publication (all roles):\n\n' + md(pd.DataFrame(rows), '.3g'))
hub = P[P.prose].assign(tn=P.text.str.lower().str.strip()).groupby(['collection', 'tn']).cve.nunique()
rows = []
for coll in COLLS:
    h = hub.loc[coll] if coll in hub.index.get_level_values(0) else pd.Series(dtype=int)
    big = h[h >= 10]
    rows.append({'collection': coll, 'prose texts on >=10 CVEs': len(big), 'max CVEs per text': int(h.max()) if len(h) else 0,
                 'example': (big.idxmax()[:80] + '...') if len(big) else ''})
b.append('Hub posts (one prose text attached to many CVEs):\n\n' + md(pd.DataFrame(rows)))
rows = []
for coll in COLLS:
    nt = df[(df.collection == coll) & df.role.isin(['train', 'validation', 'outside']) & df.high60.notna()]
    for lab, m in (('no post', nt.n_posts == 0), ('bare-ID posts only', (nt.n_posts > 0) & (nt.n_prose == 0)), ('1 prose post', nt.n_prose == 1), ('2-4 prose', nt.n_prose.between(2, 4)), ('5+ prose', nt.n_prose >= 5)):
        rows.append({'collection': coll, 'group': lab, 'CVEs': int(m.sum()), 'high %': 100 * nt[m].high60.mean() if m.any() else np.nan})
    rows.append({'collection': coll, 'group': 'AUROC of prose-post count', 'high %': 100 * auc(nt.high60, nt.n_prose)})
b.append('Posts and the Day-60 high rate (non-test; last row is AUROC x 100):\n\n' + md(pd.DataFrame(rows), '.3g'))
section(9, 'Social-media posts', b)

# ---------------- 10. summaries
b = []
g = df[df.collection == 'multisource']
FAIL = r'unable to|could not|cannot access|no content|access denied|captcha|not available|insufficient|no information|403|404|just a moment|enable javascript'
t = g.groupby('role').apply(lambda x: pd.Series({'CVEs': len(x), 'GitHub summary %': 100 * (x.G_chars > 0).mean(), 'other summary %': 100 * (x.N_chars > 0).mean(),
    'median G chars': x[x.G_chars > 0].G_chars.median(), 'median N chars': x[x.N_chars > 0].N_chars.median(),
    'G failure wording %': 100 * x[x.G_chars > 0].G_text.str.lower().str.contains(FAIL).mean(), 'N failure wording %': 100 * x[x.N_chars > 0].N_text.str.lower().str.contains(FAIL).mean()}), include_groups=False).reset_index()
b.append('Multisource generated webpage summaries ("failure wording" is a crude marker for refusals or blocked pages):\n\n' + md(t, '.3g'))
r_ = df[df.collection == 'reddit']
t = r_.groupby('role').apply(lambda x: pd.Series({'CVEs': len(x), 'overlay G %': 100 * x.ov_G.mean(), 'overlay N %': 100 * x.ov_N.mean()}), include_groups=False).reset_index()
b.append('Reddit summary overlay coverage:\n\n' + md(t, '.3g'))
nt = g[g.role.isin(['train', 'validation', 'outside']) & g.high60.notna()]
b.append(f'Multisource non-test high rate: with any summary {100*nt[(nt.G_chars>0)|(nt.N_chars>0)].high60.mean():.2f}%, without {100*nt[(nt.G_chars==0)&(nt.N_chars==0)].high60.mean():.2f}%.')
section(10, 'Generated webpage summaries', b)

# ---------------- 11. catalogue fields (non-test)
b = []
rows = []
for (coll, role), x in NT.groupby(['collection', 'role']):
    o = x[x.in_vckev == True].kev_offset
    rows.append({'collection': coll, 'role': role, 'CVEs': len(x), 'VulnCheck listed': int((x.in_vckev == True).sum()), 'listed %': 100 * (x.in_vckev == True).mean(),
                 'CISA date present': int(x.cisa_offset.notna().sum()), 'listed before publication': int((o < 0).sum()), 'listed Day 0-60': int(o.between(0, 60).sum()),
                 'listed after Day 60': int((o > 60).sum()), 'median days to listing': o.median(), 'ransomware known': int((x.ransomware == 'Known').sum()), 'with exploit links (xdb)': int((x.n_xdb > 0).sum())})
b.append('VulnCheck KEV fields (non-test). These are outcomes, not model inputs for score estimation:\n\n' + md(pd.DataFrame(rows), '.3g'))
rows = []
for coll in COLLS:
    x = NT[(NT.collection == coll) & NT.d60.notna() & NT.in_vckev.notna()]
    k = x.in_vckev == True
    rows.append({'collection': coll, 'CVEs': len(x), 'listed': int(k.sum()), 'median Day-60 EPSS listed': x[k].d60.median(), 'median not listed': x[~k].d60.median(),
                 'high % listed': 100 * (x[k].d60 >= .1).mean(), 'high % not listed': 100 * (x[~k].d60 >= .1).mean(),
                 'listed share among high %': 100 * k[x.d60 >= .1].mean(), 'AUROC Day-60 EPSS for listing': auc(k.astype(int), x.d60)})
b.append('How Day-60 EPSS relates to catalogue listing (non-test):\n\n' + md(pd.DataFrame(rows), '.3g'))
section(11, 'Exploitation catalogue fields (non-test)', b)

# ---------------- 12. timing of inputs
b = []
rows = []
for coll in COLLS:
    x = df[df.collection == coll]; o = P[P.collection == coll].offset
    rows.append({'collection': coll, 'record modified after Day 7 %': 100 * (x.lastmod_delay > 7).mean(), 'after Day 60 %': 100 * (x.lastmod_delay > 60).mean(),
                 'posts dated after Day 60 %': 100 * (o > 60).mean(), 'CVEs with a post after Day 60': int(P[(P.collection == coll) & (P.offset > 60)].cve.nunique())})
b.append('Inputs that can postdate the Day-60 target (descriptions, CVSS and links are saved as of the last modification):\n\n' + md(pd.DataFrame(rows), '.3g'))
section(12, 'Timing of inputs relative to the target', b)

# ---------------- 13. shift between roles and collections
b = []
t = df.groupby(['collection', 'role']).apply(lambda x: pd.Series({'CVEs': len(x), 'median pub year': x.pub_year.median(), 'median CVSS': x.cvss_score.median(),
    'CRITICAL %': 100 * (x.severity == 'CRITICAL').mean(), 'median desc words': x.desc_words.median(), 'prose post %': 100 * (x.n_prose > 0).mean(),
    'median URLs': x.n_all.median(), 'high % (non-test)': 100 * x.high60.mean() if x.high60.notna().any() else np.nan}), include_groups=False).reset_index()
b.append('Inputs side by side (test outcomes are not shown):\n\n' + md(t, '.3g'))
section(13, 'Shift between roles and collections', b)

open(f'{R}/REPORT.md', 'w').write('# DD01 deep dataset analysis\n\nGenerated by experiments/01_dataset_deep_dive/analyze.py. Test-role outcomes are excluded.\n\n' + '\n'.join(OUT))
df.drop(columns=['desc', 'desc_norm', 'G_text', 'N_text'], errors='ignore').to_pickle(f'{C}/cves_enriched.pkl')
print('sections', len(OUT), '| report', f'{R}/REPORT.md', '| chars', sum(len(o) for o in OUT))
