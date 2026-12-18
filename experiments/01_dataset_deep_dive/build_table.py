"""DD01 step 1: build one row per CVE for both collections. Read-only on the project.

Rule: for official TEST-role CVEs, outcome fields (EPSS scores and statuses, VulnCheck/CISA catalogue
fields) are dropped at load time, so no later analysis can use them. Test CVEs keep input fields only.
Outputs (this folder): cache/cves.pkl, cache/posts.pkl, cache/urls.pkl, cache/epss.npz, cache/integrity.json
"""
import hashlib, json, gzip, os, re, math, sys
from datetime import date, datetime, timedelta
from urllib.parse import urlparse
import numpy as np, pandas as pd

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, 'cache'); os.makedirs(CACHE, exist_ok=True)
FILES = {
    'multisource': ROOT + '/SummTPGVul/Sec4AI4Sec-EPSS/Data_Files/epss_recollected_2026-09-30_smp.json',
    'reddit': ROOT + '/EPSS_TPG/04_data/03_reddit_collection/03_official_recovery_v2/reddit_posts_vc_kev_epss_v2.json',
}
MS_ROLES_DEV = ROOT + '/EPSS_TPG/04_data/01_records_and_graphs/primary_day60_v1/full/labels.json'
MS_ROLES_TEST = ROOT + '/EPSS_TPG/04_data/01_records_and_graphs/primary_day60_final_v1/full/labels.json'
RD_ROLES = ROOT + '/EPSS_TPG/05_results/03_dataset_analysis/02_reddit_dataset/08_rd01_source_lock_v1/rd02_role_ids.json'
RD_OVERLAY = ROOT + '/EPSS_TPG/04_data/03_reddit_collection/04_combined_text_inputs_v1/02_summary_overlay/summary_inputs.jsonl.gz'
OUTCOME_FIELDS = ('epss_scores', 'epss_score_status', 'in_vckev', 'vendor_project', 'vckev_cwes', 'vckev_date_added',
                  'cisa_date_added', 'due_date', 'vckev_known_ransomware_campaign_use',
                  'vckev_reported_exploited_by_canaries', 'vckev_reported_exploitation', 'vckev_xdb', 'vckev_updated_at')
BARE = re.compile(r'\s*CVE-\d{4}-\d{4,}\s*', re.I)
EPSS_WORD = re.compile(r'\bepss\b', re.I)
G_FIELD, N_FIELD = 'summ_github_only_urls_fast.gpt-oss:120b', 'summ_non_github_urls_fast.gpt-oss:120b'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


def day(s):
    if not s: return None
    try: return date.fromisoformat(str(s)[:10])
    except ValueError: return None


def has_nan(o):
    if isinstance(o, float): return math.isnan(o)
    if isinstance(o, dict): return any(has_nan(v) for v in o.values())
    if isinstance(o, list): return any(has_nan(v) for v in o)
    return False


def vector_parts(v):
    out = {}
    for part in str(v or '').split('/'):
        if ':' in part and not part.startswith('CVSS'):
            k, x = part.split(':', 1); out[k] = x
    return out


def roles():
    ms = {r['cve']: r['split'] for r in json.load(open(MS_ROLES_DEV))}
    for r in json.load(open(MS_ROLES_TEST)): ms[r['cve']] = 'test'      # only id and role are read from the test file
    rd = {c: k for k, ids in json.load(open(RD_ROLES)).items() for c in ids}
    return {'multisource': ms, 'reddit': rd}


def main():
    role_map = roles(); integrity = {}; rows = []; posts = []; urls = []; epss = {}
    overlay = {}
    with gzip.open(RD_OVERLAY, 'rt') as h:
        for line in h:
            o = json.loads(line); overlay[o['cve']] = o
    for coll, path in FILES.items():
        raw = open(path, 'rb').read()
        data = json.loads(raw)
        integrity[coll] = {'path': path, 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest(), 'records': len(data),
                           'unique_cves': len({r['cve'] for r in data}), 'nan_tokens_in_text': len(re.findall(rb'\bNaN\b', raw))}
        del raw
        fields = {}; nan_cves = 0
        S = []
        for r in data:
            c = r['cve']; role = role_map[coll].get(c, 'outside')
            nan_cves += has_nan(r)
            for k, v in r.items():
                f = fields.setdefault(k, {'present': 0, 'nonempty': 0, 'types': {}})
                f['present'] += 1
                f['nonempty'] += v not in (None, '', [], {}) and not (isinstance(v, float) and math.isnan(v))
                t = type(v).__name__; f['types'][t] = f['types'].get(t, 0) + 1
            pub = day(r.get('published_date')); lm = day(r.get('last_modified_timestamp'))
            vp = vector_parts(r.get('cvss_vector'))
            desc = r.get('description') or ''
            row = dict(collection=coll, cve=c, role=role, cve_year=int(c.split('-')[1]), pub=pub,
                       pub_year=pub.year if pub else None, lastmod_delay=(lm - pub).days if (lm and pub) else None,
                       vuln_status=r.get('vuln_status'), desc=desc, desc_chars=len(desc), desc_words=len(desc.split()),
                       cvss_version=r.get('cvss_vector_version'), cvss_source=r.get('cvss_vector_source'),
                       cvss_score=r.get('cvss_vector_score'), severity=r.get('cvss_vector_severity'),
                       has_vector=bool(r.get('cvss_vector')), n_refs=r.get('n_references_nvd'),
                       n_all=len(r.get('all_sources_urls') or []), n_gh=len(r.get('github_only_urls') or []),
                       n_nongh=len(r.get('non_github_urls') or []),
                       epss_from_to_version=r.get('epss_from_to_version'), epss_version_changed=r.get('epss_version_changed'),
                       **{'cv_' + k: vp.get(k) for k in ('AV', 'AC', 'PR', 'UI', 'S', 'C', 'I', 'A')})
            if coll == 'multisource':
                row.update(G_chars=len(r.get(G_FIELD) or ''), N_chars=len(r.get(N_FIELD) or ''),
                           G_text=r.get(G_FIELD) or '', N_text=r.get(N_FIELD) or '', url_dates_status=r.get('url_dates_status'),
                           orig_desc_differs=(r.get('orig_description') or '') != desc if r.get('orig_description') is not None else None)
                for u in r.get('url_change_dates') or []:
                    ea = day(u.get('earliest_added_date'))
                    urls.append(dict(collection=coll, cve=c, role=role, url=u.get('url'), added_offset=(ea - pub).days if (ea and pub) else None))
            else:
                o = overlay.get(c)
                row.update(ov_G=bool(o and o.get('mask_G')), ov_N=bool(o and o.get('mask_N')), ov_docs=len(o['documents']) if o else 0)
            for u in r.get('all_sources_urls') or []:
                try: dom = urlparse(u).netloc.lower().split('@')[-1].split(':')[0]
                except ValueError: dom = ''
                urls.append(dict(collection=coll, cve=c, role=role, url=u, domain=dom[4:] if dom.startswith('www.') else dom, added_offset=None, from_all=True))
            for p in r.get('social_media_posts') or []:
                text = p.get('post') or ''; d = day(p.get('date'))
                posts.append(dict(collection=coll, cve=c, role=role, platform=p.get('platform'), text=text, chars=len(text),
                                  bare=bool(BARE.fullmatch(text)), empty=not text.strip(), epss_word=bool(EPSS_WORD.search(text)),
                                  offset=(d - pub).days if (d and pub) else None))
            if role != 'test':   # outcome fields are read only for non-test CVEs
                sc = r.get('epss_scores') or {}; st = r.get('epss_score_status') or {}
                arr = np.full(91, np.nan); stat = [''] * 91
                for k, v in sc.items():
                    dd = day(k)
                    if dd and pub and 0 <= (dd - pub).days <= 90:
                        i = (dd - pub).days
                        if v is not None: arr[i] = float(v)
                        stat[i] = st.get(k, '')
                epss[(coll, c)] = (arr, stat)
                va = day(r.get('vckev_date_added')); ci = day(r.get('cisa_date_added'))
                row.update(in_vckev=r.get('in_vckev'), kev_offset=(va - pub).days if (va and pub) else None,
                           cisa_offset=(ci - pub).days if (ci and pub) else None,
                           ransomware=r.get('vckev_known_ransomware_campaign_use'),
                           canaries=r.get('vckev_reported_exploited_by_canaries'),
                           n_xdb=len(r.get('vckev_xdb') or []), n_reported=len(r.get('vckev_reported_exploitation') or []))
            S.append(row)
        rows += S
        integrity[coll].update(fields=fields, cves_with_nan_values=nan_cves)
        del data
    df = pd.DataFrame(rows)
    keys = list(epss); A = np.stack([epss[k][0] for k in keys]); St = np.array([epss[k][1] for k in keys])
    np.savez_compressed(os.path.join(CACHE, 'epss.npz'), coll=np.array([k[0] for k in keys]), cve=np.array([k[1] for k in keys]), scores=A, status=St)
    df.to_pickle(os.path.join(CACHE, 'cves.pkl')); pd.DataFrame(posts).to_pickle(os.path.join(CACHE, 'posts.pkl'))
    pd.DataFrame(urls).to_pickle(os.path.join(CACHE, 'urls.pkl'))
    for f in (MS_ROLES_DEV, MS_ROLES_TEST, RD_ROLES, RD_OVERLAY): integrity.setdefault('role_and_overlay_files', {})[f] = sha(f)
    json.dump(integrity, open(os.path.join(CACHE, 'integrity.json'), 'w'), indent=1, default=str)
    print('rows', len(df), '| posts', len(posts), '| urls', len(urls), '| epss series (non-test)', len(keys))
    print(df.groupby(['collection', 'role']).size().to_string())


if __name__ == '__main__':
    main()
