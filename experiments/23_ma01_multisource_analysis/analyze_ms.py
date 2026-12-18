"""MA01: multisource dataset analysis before the TPG build, following the Reddit dataset analysis.

Source: SummTPGVul/Sec4AI4Sec-EPSS/Data_Files/epss_recollected_2026-09-30_smp.json (5,968 CVEs).
Official roles (PS01/PS05): train 2,546 and validation 1,104 (primary_day60_v1 labels.json), test 651
(primary_day60_final_v1 labels.json); every other CVE is 'outside'. Test outcomes are read (standing rule since
2026-12-14: the test is scored alongside training; nothing here chooses a setting).
EPSS release schedule (FC01 protocol): v1 2021-04-14, v2 2022-02-04, v3 2023-03-07, v4 2025-03-17, v5 2026-06-15.
Day k = publication date + k days (raw scores are keyed by date).

Sections: A roles and funnel; B Day-60 labels and EPSS versions; C daily series (forecast tasks); D VulnCheck KEV;
E posts; F webpage summaries; G reference-URL timing and as-of summary eligibility; H production documents;
I outcome relations; J shift table; K overlap with Reddit; L text volume per view (TPG build size).
Writes report/ma01.md and report/ma01.json.

    python -B -W ignore analyze_ms.py
"""
import gzip, json, re
from collections import Counter
from datetime import date
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; OUT = HERE / 'report'; OUT.mkdir(exist_ok=True)
SRC = ROOT / 'SummTPGVul/Sec4AI4Sec-EPSS/Data_Files/epss_recollected_2026-09-30_smp.json'
DEV = ROOT / 'EPSS_TPG/04_data/01_records_and_graphs/primary_day60_v1/full/labels.json'
TST = ROOT / 'EPSS_TPG/04_data/01_records_and_graphs/primary_day60_final_v1/full/labels.json'
TST_IN = ROOT / 'EPSS_TPG/04_data/01_records_and_graphs/primary_day60_final_v1/full/inputs.json'
DEV_IN = ROOT / 'EPSS_TPG/04_data/05_shared_architecture_inputs/02_previous_multisource_v1/predictor_inputs.json.gz'
RD_ROLES = ROOT / 'EPSS_TPG/05_results/03_dataset_analysis/02_reddit_dataset/08_rd01_source_lock_v1/rd02_role_ids.json'
REL = [('v1', date(2021, 4, 14)), ('v2', date(2022, 2, 4)), ('v3', date(2023, 3, 7)), ('v4', date(2025, 3, 17)), ('v5', date(2026, 6, 15))]
FAIL = r'unable to|could not|cannot access|no content|access denied|captcha|not available|insufficient|no information|403|404|just a moment|enable javascript'
ROLES = ['train', 'validation', 'test', 'outside']; G_, N_ = 'summ_github_only_urls_fast.gpt-oss:120b', 'summ_non_github_urls_fast.gpt-oss:120b'
CVE_RE = re.compile(r'CVE[-‑‐–]\s?(\d{4})[-‑‐–]\d{4,7}', re.I)


def D(s): return date.fromisoformat(str(s)[:10])
def ver(d): return next((n for n, s in reversed(REL) if d >= s), 'pre')
def md(df, f='.4g'): return df.to_markdown(index=False, floatfmt=f)


def main():
    src = json.load(open(SRC)); role = {r['cve']: r['split'] for r in json.load(open(DEV))}
    lab = {r['cve']: r for r in json.load(open(DEV))}
    for r in json.load(open(TST)): role[r['cve']] = 'test'; lab[r['cve']] = r
    rows, posts, urls, sums, R = [], [], [], [], {}
    for x in src:
        c = x['cve']; ro = role.get(c, 'outside'); pub = D(x['published_date'])
        S = np.full(91, np.nan); st = {}
        for k, v in x['epss_scores'].items():
            d = (D(k) - pub).days
            if 0 <= d <= 90 and v is not None: S[d] = float(v)
        for k, v in x['epss_score_status'].items():
            d = (D(k) - pub).days
            if 0 <= d <= 90: st[d] = v
        vday = [ver(date.fromordinal(pub.toordinal() + k)) for k in (0, 60, 90)]
        chg = next((k for k in range(1, 91) if ver(date.fromordinal(pub.toordinal() + k)) != vday[0]), None)
        y60 = lab[c]['value'] if c in lab else (S[60] if np.isfinite(S[60]) else None)
        if c in lab and lab[c]['observed']: assert abs(lab[c]['value'] - S[60]) < 1e-12, (c, lab[c]['value'], S[60])
        listed = bool(x['in_vckev']); added = D(x['vckev_date_added']) if listed and x['vckev_date_added'] else None
        gu, nu = set(x['github_only_urls'] or []), set(x['non_github_urls'] or [])
        ud = {u['url']: (D(u['earliest_added_date']) - pub).days for u in x['url_change_dates'] if u.get('earliest_added_date')}
        for u in (gu | nu): urls.append(dict(cve=c, role=ro, kind='G' if u in gu else 'N', off=ud.get(u)))
        def elig(us, k):
            o = [ud.get(u) for u in us]
            return (len(o) > 0 and all(v is not None and v <= k for v in o)), any(v is not None and v <= k for v in o)
        gt, nt = (x.get(G_) or '').strip(), (x.get(N_) or '').strip()
        lim_year = date.fromordinal(pub.toordinal() + 60).year
        for kind, t, us in (('G', gt, gu), ('N', nt, nu)):
            if t:
                later = [int(y) for y in CVE_RE.findall(t) if int(y) > lim_year]
                (s60, l60), (s0, l0) = elig(us, 60), elig(us, 0)
                sums.append(dict(cve=c, role=ro, kind=kind, chars=len(t), fail=bool(re.search(FAIL, t.lower())), later_cve=len(later) > 0,
                                 n_urls=len(us), strict60=s60, lenient60=l60, strict0=s0, lenient0=l0))
        np_ = 0
        for p in x['social_media_posts']:
            off = (D(p['date']) - pub).days if p.get('date') else None
            posts.append(dict(cve=c, role=ro, platform=p.get('platform'), off=off, chars=len(p.get('post') or ''))); np_ += 1
        R[c] = S
        rows.append(dict(cve=c, role=ro, pub=pub, pub_year=pub.year, v0=vday[0], v60=vday[1], v90=vday[2], change_day=chg,
                         raw_from_to=x.get('epss_from_to_version'), raw_change_day=x.get('epss_version_change_day'),
                         y60=y60, obs60=bool(np.isfinite(S[60])), s0=S[0], s7=S[7], s30=S[30], s90=S[90],
                         status60=st.get(60), listed=listed, lag=(added - pub).days if added else None,
                         cvss=x.get('cvss_vector_score'), crit=(x.get('cvss_vector_score') or 0) >= 9, has_vec=bool(x.get('cvss_vector')),
                         desc_words=len((x.get('description') or '').split()), desc_chars=len(x.get('description') or ''),
                         n_g=len(gu), n_n=len(nu), n_urls=len(gu | nu), n_posts=np_, has_G=bool(gt), has_N=bool(nt), G_chars=len(gt), N_chars=len(nt),
                         n_url_by60=sum(1 for u in (gu | nu) if ud.get(u) is not None and ud[u] <= 60)))
    df = pd.DataFrame(rows); P = pd.DataFrame(posts); U = pd.DataFrame(urls); SM = pd.DataFrame(sums)
    df['high'] = df.y60 >= .1; df['y60_kev'] = df.listed & (df.lag <= 60)
    out, L = {}, ['# MA01 multisource dataset analysis', '',
                  f'Source `{SRC.relative_to(ROOT)}` ({len(df):,} CVEs). Roles: PS01 (train/validation) and PS05 (test); all other CVEs are '
                  '"outside". Test outcomes are included. EPSS release schedule from the FC01 protocol.', '']
    by = lambda g: df.groupby('role', sort=False)
    # ---- A roles
    a = df.groupby('role').agg(cves=('cve', 'size'), pub_min=('pub', 'min'), pub_median=('pub', lambda s: sorted(s)[len(s) // 2]), pub_max=('pub', 'max'),
                               obs60=('obs60', 'mean')).reindex(ROLES).reset_index()
    o = df[df.role == 'outside']
    why = Counter('published before 2021-02-13 (Day 60 before EPSS v1)' if r.pub < date(2021, 2, 13) else
                  'Day-60 score missing' if not r.obs60 else 'eligible by date and score, not in the PS01/PS05 roles' for r in o.itertuples())
    L += ['## A. Roles and funnel', '', md(a), '', 'Outside CVEs by reason: ' + '; '.join(f'{k}: {v}' for k, v in why.most_common()), '']
    out['roles'] = a.astype(str).to_dict('records'); out['outside_reasons'] = dict(why)
    # ---- B labels and versions
    e = df[df.role != 'outside']
    b = e.groupby('role').agg(n=('cve', 'size'), median=('y60', 'median'), mean=('y60', 'mean'), high=('high', 'sum'), high_rate=('high', 'mean'),
                              min=('y60', 'min')).reindex(ROLES[:3]).reset_index()
    bv = e.groupby(['role', 'v60']).agg(n=('cve', 'size'), median=('y60', 'median'), floor=('y60', 'min'), high=('high', 'sum'), high_rate=('high', 'mean')).reset_index()
    chg60 = e.assign(chg_1_60=e.change_day.between(1, 60), chg_61_90=e.change_day.between(61, 90)).groupby('role')[['chg_1_60', 'chg_61_90']].sum().reindex(ROLES[:3]).reset_index()
    L += ['## B. Day-60 labels and EPSS versions', '', md(b), '', 'By EPSS version in force on Day 60:', '', md(bv), '',
          'CVEs whose EPSS version changes inside the window (change_day = first day with a different version than day 0):', '', md(chg60), '',
          'Raw `epss_from_to_version` (source field) per role:', '', md(e.groupby(['role', 'raw_from_to']).size().rename('n').reset_index()), '']
    out['labels'] = b.to_dict('records'); out['labels_by_version'] = bv.to_dict('records'); out['version_change'] = chg60.to_dict('records')
    # ---- C daily series
    cs = []
    for r in ROLES[:3]:
        cv = e[e.role == r].cve.tolist(); M = np.array([R[c] for c in cv]); y = (M[:, 60] >= .1)
        row = dict(role=r, n=len(cv), **{f'obs_d{k}': float(np.isfinite(M[:, k]).mean()) for k in (0, 7, 30, 60, 90)})
        for k in (0, 7, 30):
            m = np.isfinite(M[:, k]) & np.isfinite(M[:, 60])
            row[f'movers_{k}_60'] = int((np.abs(M[m, 60] - M[m, k]) >= .01).sum())
            row[f'auroc_d{k}_high60'] = float(roc_auc_score(y[m], M[m, k])) if 0 < y[m].sum() < m.sum() else None
            row[f'rmse_persist_{k}_60'] = float(np.sqrt(np.mean((M[m, 60] - M[m, k]) ** 2)))
        row['high_d90'] = int((np.nan_to_num(M[:, 90]) >= .1).sum()); cs.append(row)
    cs = pd.DataFrame(cs)
    L += ['## C. Daily EPSS series (forecast tasks)', '', 'Share of CVEs with a score on day k; movers = |EPSS(60) - EPSS(k)| >= 0.01; '
          'AUROC of the day-k score for high on day 60; persistence RMSE (day k carried to day 60).', '', md(cs), '']
    out['series'] = cs.to_dict('records')
    # ---- D KEV
    kd = e.groupby('role').agg(n=('cve', 'size'), in_vckev=('listed', 'sum'), rate=('listed', 'mean'), by_day60=('y60_kev', 'sum'),
                               before_pub=('lag', lambda s: int((s < 0).sum())), day0_60=('lag', lambda s: int(s.between(0, 60).sum())),
                               after60=('lag', lambda s: int((s > 60).sum())), median_lag=('lag', 'median')).reindex(ROLES[:3]).reset_index()
    L += ['## D. VulnCheck KEV', '', md(kd), '']
    out['kev'] = kd.to_dict('records')
    # ---- E posts
    P['bucket'] = pd.cut(P.off.fillna(10 ** 6), [-10 ** 7, 0, 7, 59, 10 ** 5, 10 ** 7], labels=['<= day 0', 'day 1-7', 'day 8-59', '>= day 60', 'undated'])
    pe = P.groupby(['role', 'bucket'], observed=False).size().unstack(fill_value=0)
    pe = (pe.T / pe.sum(1)).T.round(3).reset_index()
    pc = df.assign(post60=df.cve.isin(P[P.off < 60].cve), post7=df.cve.isin(P[P.off <= 7].cve)).groupby('role').agg(
        cves=('cve', 'size'), any_post=('n_posts', lambda s: float((s > 0).mean())), median_posts=('n_posts', 'median'),
        post_before_60=('post60', 'mean'), post_by_day7=('post7', 'mean')).reindex(ROLES).reset_index()
    L += ['## E. Social-media posts', '', 'Share of posts by date relative to publication:', '', md(pe), '', 'CVE-level coverage:', '', md(pc), '',
          'Platforms: ' + ', '.join(f'{k} {v}' for k, v in P.platform.value_counts().items()), '']
    out['posts_timing'] = pe.astype(str).to_dict('records'); out['posts_cve'] = pc.to_dict('records')
    # ---- F summaries
    sf = SM.groupby(['role', 'kind']).agg(n=('cve', 'size'), median_chars=('chars', 'median'), fail=('fail', 'mean'), later_cve=('later_cve', 'mean'),
                                          strict60=('strict60', 'mean'), lenient60=('lenient60', 'mean'), strict0=('strict0', 'mean')).reset_index()
    cov = df.groupby('role').agg(cves=('cve', 'size'), G=('has_G', 'mean'), N=('has_N', 'mean'), any_U=('has_G', lambda s: float((s | df.loc[s.index, 'has_N']).mean()))).reindex(ROLES).reset_index()
    L += ['## F. Generated webpage summaries (G = GitHub pages, N = other pages)', '', 'Coverage per role:', '', md(cov), '',
          'Per summary: failure wording (crude refusal/blocked-page marker, DD01 regex); cites a CVE ID from a year after the Day-60 year '
          '(evidence that the page or summary postdates Day 60); strict60 = every summarised URL of that kind was in NVD by Day 60; '
          'lenient60 = at least one; strict0 = every URL by Day 0.', '', md(sf), '']
    out['summary_coverage'] = cov.to_dict('records'); out['summaries'] = sf.to_dict('records')
    # ---- G URL timing
    U['bucket'] = pd.cut(U.off.fillna(10 ** 6), [-10 ** 7, 0, 7, 60, 10 ** 5, 10 ** 7], labels=['<= day 0', 'day 1-7', 'day 8-60', '> day 60', 'no date'])
    ug = U.groupby(['role', 'kind', 'bucket'], observed=False).size().unstack(fill_value=0)
    ug = (ug.T / ug.sum(1)).T.round(3).reset_index()
    L += ['## G. Reference-URL timing (NVD earliest_added_date relative to publication)', '', md(ug), '']
    out['url_timing'] = ug.astype(str).to_dict('records')
    # ---- H production documents
    dev = json.load(gzip.open(DEV_IN, 'rt')); tin = json.load(open(TST_IN))
    hc = Counter((r['split'], d['source']) for r in dev for d in r['documents'])
    tmap = {'description': 'D', 'github_summary': 'G', 'non_github_summary': 'N', 'smp': 'M'}
    for r in tin['rows']:
        for d in r['documents']: hc['test', tmap.get(d['source_text_type'], d['source_text_type'])] += 1
    h = pd.DataFrame([dict(role=k[0], source=k[1], documents=v) for k, v in hc.items()]).pivot(index='role', columns='source', values='documents').reset_index()
    L += ['## H. Production documents (earlier screening applied; train/validation: 02_previous_multisource_v1, test: PS05 inputs)', '', md(h), '']
    out['production_documents'] = h.to_dict('records')
    # ---- I relations
    rel = []
    for r in ROLES[:3]:
        x = e[e.role == r]; p60 = x.cve.isin(P[P.off < 60].cve)
        for name, m in (('N summary', x.has_N), ('G summary', x.has_G), ('post before day 60', p60), ('CVSS >= 9', x.crit)):
            rel.append(dict(role=r, feature=name, share=float(m.mean()), high_with=float(x.high[m].mean()) if m.any() else None,
                            high_without=float(x.high[~m].mean()) if (~m).any() else None,
                            kev_with=float(x.listed[m].mean()) if m.any() else None, kev_without=float(x.listed[~m].mean()) if (~m).any() else None))
    rel = pd.DataFrame(rel)
    L += ['## I. Outcome rates with and without each input', '', md(rel), '']
    out['relations'] = rel.to_dict('records')
    # ---- J shift
    j = df.assign(post60=df.cve.isin(P[P.off < 60].cve), anyU=df.has_G | df.has_N).groupby('role').agg(
        cves=('cve', 'size'), pub_median=('pub', lambda s: str(sorted(s)[len(s) // 2])), v60_main=('v60', lambda s: s.value_counts().idxmax()),
        y60_median=('y60', 'median'), high_rate=('high', 'mean'), kev_rate=('listed', 'mean'), cvss_median=('cvss', 'median'), critical=('crit', 'mean'),
        desc_words=('desc_words', 'median'), post_before_60=('post60', 'mean'), any_summary=('anyU', 'mean'), urls=('n_urls', 'median'),
        urls_by_day60=('n_url_by60', 'median')).reindex(ROLES).reset_index()
    L += ['## J. Shift between roles', '', md(j), '']
    out['shift'] = j.to_dict('records')
    # ---- K Reddit overlap
    rd = {c: k for k, ids in json.load(open(RD_ROLES)).items() for c in ids}
    k_ = pd.crosstab(df.role, df.cve.map(lambda c: rd.get(c, 'not in Reddit RD02'))).reset_index()
    L += ['## K. Overlap with the Reddit RD02 roles (rows multisource, columns Reddit)', '', md(k_), '']
    out['reddit_overlap'] = k_.to_dict('records')
    # ---- L text volume
    tv = []
    for r in ROLES[:3]:
        x = df[df.role == r].set_index('cve'); pp = P[P.role == r]
        allp = pp.groupby('cve').chars.sum(); p60 = pp[pp.off < 60].groupby('cve').chars.sum()
        sm = SM[SM.role == r]; uall = sm.groupby('cve').chars.sum(); u60 = sm[sm.strict60 & ~sm.fail].groupby('cve').chars.sum()
        Dc = x.desc_chars; f = lambda s: s.reindex(Dc.index).fillna(0)
        for v, t in (('D', Dc), ('DM all posts', Dc + f(allp)), ('DM posts < day 60', Dc + f(p60)), ('DU all summaries', Dc + f(uall)),
                     ('DU strict-60, no failure', Dc + f(u60)), ('DMU all', Dc + f(allp) + f(uall)), ('DMU as of day 60', Dc + f(p60) + f(u60))):
            tv.append(dict(role=r, view=v, mean_chars=float(t.mean()), median_chars=float(t.median()), p95_chars=float(t.quantile(.95)), total_mchars=float(t.sum() / 1e6)))
    tv = pd.DataFrame(tv)
    L += ['## L. Text volume per view (characters; raw posts before production screening)', '', md(tv, '.4g'), '']
    out['text_volume'] = tv.to_dict('records')
    json.dump(out, open(OUT / 'ma01.json', 'w'), indent=1, default=str)
    open(OUT / 'ma01.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))


if __name__ == '__main__':
    main()
