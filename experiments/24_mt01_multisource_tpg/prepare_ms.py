"""MT01 step 1a: roles, outcomes, as-of-Day-60 text entries and structured inputs for the multisource dataset.

Records: all 4,301 role CVEs. Train 2,546 and validation 1,104 come from the PS01 labels; test 651 comes from
the PS05 labels. The test is scored in the same run as training and is never used for any choice.
Views: D, DM, DU and DMU. Each view uses only the text available by Day 60 (publication + 60 days):
  D   the NVD description, as in production; it is always kept. NVD may have edited it later; the raw file holds one version.
  M   a post is kept if a raw post with exactly that text is dated strictly before Day 60. Undated posts are dropped.
  G/N a page summary is kept only if:
        - every URL of that kind (github_only_urls for G, non_github_urls for N) has an NVD earliest_added_date
          on or before Day 60;
        - the summary carries usable content: nocontent.no_content is False. This rules out refusals, blocked,
          error or empty pages, and placeholder CVE ids. MA01's FAIL pattern is kept for the audit only;
          it mostly matched vulnerability vocabulary (REPORT.md section 2).
Document rule: production's own rule. Train and validation documents come from the earlier pipeline's multisource export
(04_data/05_shared_architecture_inputs/02_previous_multisource_v1), with the source screening and the EPSS disclosure
screen. Test documents come from the PS05 inputs, with the same canonical form and the same disclosure screen applied
here; the earlier pipeline never adapted the test. Documents are joined with tpg_combined_v1.sources.combine, smp policy 'prose'.
Checks (every one must pass, otherwise nothing is written):
  - the raw file hash equals the earlier pipeline's pinned hash;
  - roles: 2,546 / 1,104 / 651, the same as the export roles and the PS05 test identity;
  - every Day-60 label equals the raw Day-60 EPSS score, and its target date is publication + 60 days;
  - every production document matches the raw text exactly: description, summary, or a raw post;
  - the production v3 entries are reproduced exactly for all 3,650 train + validation CVEs in all six views,
    which fixes the document rule before it is applied as of Day 60;
  - the structured vectors equal production structured_vectors.json for train + validation (training-fitted state);
  - every KEV label window (publication + 60 days) closes by the catalogue observation day.
Writes data/:
  - roles.json;
  - labels.json and series90.npz: outcomes only, never a model input;
  - entries.json.gz: views D/DM/DU/DMU, with record days;
  - documents.json.gz: per-document dates and decisions, without text;
  - structured.npz;
  - audit.json.
structured.npz holds two matrices with production's training-fitted state:
  - X  : the URL lists as collected (production);
  - X60: the URL lists restricted to URLs in NVD by Day 60.
Which one the models use is decided in step 2.

    python -B -W ignore prepare_ms.py
"""
import gzip, json, re, sys, time
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; R = ROOT / 'EPSS_TPG'
sys.path.insert(0, str(ROOT / 'experiments/12_full_rebuild'))
import rebuild as RB                                      # FR01: production import paths, processing identity
from tpg_combined_v1.common import read, sha, digest, require, VARIANTS
from tpg_combined_v1.sources import combine
from epss.reddit_primary import structured as ST
from tpg_combined_datasets_v1 import adapters as A        # the earlier pipeline's multisource adapter (raw pin, canonical form, export)
from lock_rd01_sources import disclosure                  # the earlier pipeline's EPSS disclosure / catalogue-cue screen
sys.path.insert(0, str(HERE)); import nocontent as NC   # MT01 no-usable-content detector for page summaries

DEV_LAB = R / '04_data/01_records_and_graphs/primary_day60_v1/full/labels.json'
TST = R / '04_data/01_records_and_graphs/primary_day60_final_v1/full'
PROD = R / '01_tpg/05_workspace/02_previous_multisource/01_combined_securebert2_v3/full'
OUT = HERE / 'data'
ROLES = ('train', 'validation', 'test')
WINDOW = 60
FIRST_ASOF = '2021-12-06'           # first day of the AD01 as-of timeline (11_asof_dictionary/timeline.json.gz)
POLICY = 'prose'                    # production multisource smp policy (v1 plan processing); checked below
VIEWS = ('D', 'DM', 'DU', 'DMU')
PROD_VIEWS = {'D': '01_D', 'M': '02_M', 'U': '03_U', 'DM': '04_DM', 'DU': '05_DU', 'DMU': '06_DMU'}
G_, N_ = 'summ_github_only_urls_fast.gpt-oss:120b', 'summ_non_github_urls_fast.gpt-oss:120b'
FAIL_MA01 = re.compile(r'unable to|could not|cannot access|no content|access denied|captcha|not available|insufficient|'
                  r'no information|403|404|just a moment|enable javascript', re.I)
REL = [('v1', date(2021, 4, 14)), ('v2', date(2022, 2, 4)), ('v3', date(2023, 3, 7)), ('v4', date(2025, 3, 17)),
       ('v5', date(2026, 6, 15))]       # FC01 protocol release_schedule


def day(s): return date.fromisoformat(str(s)[:10])
def ver(d): return next((n for n, s in reversed(REL) if d >= s), 'pre')
def plain(d): return {k: d[k] for k in ('document_id', 'source', 'text', 'text_sha256', 'is_prose')}


def main():
    t0 = time.time()
    require(sha(A.RAW) == A.RAW_SHA, 'raw multisource file differs from the pinned hash')
    raw = {r['cve']: r for r in json.load(open(A.RAW))}

    # ---- roles and Day-60 labels (PS01 + PS05)
    dl, tl = json.load(open(DEV_LAB)), json.load(open(TST / 'labels.json'))
    lab = {r['cve']: r for r in dl + tl}; require(len(lab) == len(dl) + len(tl), 'role overlap')
    roles = {s: sorted(c for c, r in lab.items() if r['split'] == s) for s in ROLES}
    require([len(roles[s]) for s in ROLES] == [2546, 1104, 651], 'multisource role sizes')
    role = {c: s for s in ROLES for c in roles[s]}
    dev_rows = {r['cve']: r for r in A.previous_rows()}           # checks the earlier pipeline's export locks and adapter pins
    require({s: sorted(c for c, r in dev_rows.items() if r['split'] == s) for s in ('train', 'validation')} ==
            {s: roles[s] for s in ('train', 'validation')}, 'export roles differ from the PS01 labels')
    require(sorted(read(A.OLD_TEST_IDENTITY)['ids']) == roles['test'], 'PS05 test identity differs from the test labels')

    obs = max(day(r['vckev_updated_at']) for r in raw.values() if r.get('vckev_updated_at'))
    labels, S = {}, np.full((len(role), 91), np.nan)
    order = sorted(role); pos = {c: i for i, c in enumerate(order)}
    for c in order:
        x = raw[c]; pub = day(x['published_date']); lim = pub + timedelta(days=WINDOW); L = lab[c]
        for k, v in x['epss_scores'].items():
            d = (day(k) - pub).days
            if 0 <= d <= 90 and v is not None: S[pos[c], d] = float(v)
        require(L['observed'] is True and L['target_day'] == WINDOW and day(L['target_date']) == lim, f'{c}: label target')
        require(L['value'] == S[pos[c], WINDOW], f'{c}: label differs from the raw Day-60 score')
        listed = x['in_vckev']; require(isinstance(listed, bool), f'{c}: in_vckev type')
        added = day(x['vckev_date_added']) if listed else None
        require(not listed or added is not None, f'{c}: listed without date_added')
        require(lim <= obs, f'{c}: KEV label window not closed by {obs}')
        lag = (added - pub).days if listed else None
        labels[c] = {'role': role[c], 'published': pub.isoformat(), 'y60': L['value'], 'high': int(L['value'] >= 0.1),
                     'version0': ver(pub), 'version60': ver(lim), 'kev_listed_by_obs': int(listed),
                     'kev_date_added': added.isoformat() if added else None, 'kev_lag_days': lag,
                     'kev60': int(listed and lag <= WINDOW)}

    # ---- documents: production export (train + validation), PS05 inputs (test) with the export's canonical form and screen
    docs, quarantine = {}, []
    for c in roles['train'] + roles['validation']:
        docs[c] = [plain(d) for d in dev_rows[c]['documents']]
    for r in json.load(open(TST / 'inputs.json'))['rows']:
        c = r['cve']; require(role.get(c) == 'test' == r['split'], f'{c}: PS05 input role')
        keep = []
        for d in r['documents']:
            d = A.canonical_document(d); f = disclosure(d['text'])
            if f['quarantine']: quarantine.append({'cve': c, 'document_id': d['document_id'], 'source': d['source'], 'flags': f}); continue
            keep.append(d)
        docs[c] = keep
    require(set(docs) == set(role), 'documents missing for some role CVE')

    # ---- date every document from the raw record; the production text must be found exactly
    meta, cnt = {}, Counter()
    for c in order:
        x = raw[c]; pub = day(x['published_date']); s = role[c]
        posts = {}
        for p in x['social_media_posts']:
            posts.setdefault(p.get('post'), []).append(day(p['date']) if p.get('date') else None)
        off = {u['url']: (day(u['earliest_added_date']) - pub).days for u in x['url_change_dates'] if u.get('earliest_added_date')}
        urls = {'G': list(x.get('github_only_urls') or []), 'N': list(x.get('non_github_urls') or [])}
        require(len({d['document_id'] for d in docs[c]}) == len(docs[c]) and sum(d['source'] == 'D' for d in docs[c]) == 1, f'{c}: D/duplicates')
        rows = []
        for d in docs[c]:
            m = {'document_id': d['document_id'], 'source': d['source'], 'chars': len(d['text']),
                 'catalogue_cue': bool(disclosure(d['text'])['catalogue_cue'])}
            if d['source'] == 'D':
                require(d['text'] == x['description'], f'{c}: description differs from raw'); m['keep'] = True; m['reason'] = 'description'
            elif d['source'] == 'M':
                require(d['text'] in posts, f'{c}: post text not in raw'); ds = [z for z in posts[d['text']] if z]
                m['post_day'] = (min(ds) - pub).days if ds else None
                m['keep'] = m['post_day'] is not None and m['post_day'] < WINDOW
                m['reason'] = 'post before day 60' if m['keep'] else ('undated post' if m['post_day'] is None else 'post on/after day 60')
            else:
                require(d['text'] == x.get(G_ if d['source'] == 'G' else N_), f'{c}: {d["source"]} summary differs from raw')
                o = [off.get(u) for u in urls[d['source']]]
                m['n_urls'] = len(o); m['url_days'] = o; m['fail_wording_ma01'] = bool(FAIL_MA01.search(d['text'])); m['no_content'] = NC.no_content(d['text'])
                timed = len(o) > 0 and all(v is not None and v <= WINDOW for v in o)
                m['keep'] = timed and not m['no_content']
                m['reason'] = ('kept' if m['keep'] else 'no usable content' if timed else
                               'no URL of that kind' if not o else 'URL without NVD date' if any(v is None for v in o) else 'URL added after day 60')
            cnt[s, d['source'], m['reason']] += 1; rows.append(m)
        meta[c] = rows

    # ---- reproduce the production v3 entries (train + validation, all six views) -> fixes the document rule
    plan = read(PROD / 'plan.json.gz'); pe = plan['entries']
    v1 = read(PROD.parents[1] / '01_combined_securebert2_v1/full/plan.json.gz')['processing']
    require(v1['smp_policy'] == POLICY, 'production smp policy changed'); max_chars = v1['max_characters']
    rep = Counter()
    for v, f in PROD_VIEWS.items():
        idx = read(PROD / f'variants/{f}/index.json')
        for c in roles['train'] + roles['validation']:
            t, sp = combine(docs[c], VARIANTS[v], POLICY); k = idx[c]['object_key']
            ok = (not sp and k is None) or (k is not None and t == pe[k]['text'] and sp == pe[k]['spans'] and pe[k]['split'] == role[c])
            rep[ok] += 1
    require(rep == Counter({True: 6 * 3650}), f'production v3 entries not reproduced: {rep}')
    print(f'production v3 entries reproduced for 3,650 train + validation CVEs in 6 views (smp policy {POLICY!r})', flush=True)

    # ---- MT01 entries: as of Day 60
    pid = digest(RB.processing()); entries = {v: {} for v in VIEWS}; same = Counter(); chars = {}
    for c in order:
        kept = [d for d, m in zip(docs[c], meta[c]) if m['keep']]
        for v in VIEWS:
            t, sp = combine(kept, VARIANTS[v], POLICY)
            entries[v][c] = {'cve': c, 'split': role[c], 'text': t, 'spans': sp, 'processing_identity': pid}
            chars.setdefault((role[c], v), []).append(len(t))
            if role[c] != 'test':
                full_t, full_sp = combine(docs[c], VARIANTS[v], POLICY); same[role[c], v] += int(full_t == t and full_sp == sp)
    days = {c: max(labels[c]['published'], FIRST_ASOF) for c in order}
    prod_max = max(len(e['text']) for e in pe.values())

    # ---- structured inputs: production training-fitted state; X as collected, X60 with URLs in NVD by Day 60
    state = read(A.EXPORT / 'structured_state.json'); prod = read(A.EXPORT / 'structured_vectors.json')
    X, X60, url_drop = [], [], Counter()
    for c in order:
        x = raw[c]; pub = day(x['published_date'])
        f = {k: x.get(k) for k in ST.FIELDS}; X.append(ST.transform(f, state)[0])
        okd = {u['url'] for u in x['url_change_dates'] if u.get('earliest_added_date') and (day(u['earliest_added_date']) - pub).days <= WINDOW}
        f60 = dict(f)
        for k in ('all_sources_urls', 'github_only_urls', 'non_github_urls'):
            f60[k] = [u for u in (f[k] or []) if u in okd]; url_drop[role[c], k] += len(f[k] or []) - len(f60[k])
        X60.append(ST.transform(f60, state)[0])
    X, X60 = np.asarray(X, np.float64), np.asarray(X60, np.float64)
    require(all(np.array_equal(X[pos[c]], np.asarray(prod[c], np.float64)) for c in roles['train'] + roles['validation']),
            'structured vectors differ from production')

    # ---- audit (descriptive)
    aud = {'raw_sha256': A.RAW_SHA, 'catalogue_observed_through': obs.isoformat(), 'smp_policy': POLICY, 'processing_identity': pid,
           'record_day_rule': f'NVD publication day, raised to {FIRST_ASOF} (AD01 timeline start) when earlier',
           'test_quarantined_documents': quarantine,
           'document_decisions': {f'{a}|{b}|{k}': n for (a, b, k), n in sorted(cnt.items())},
           'dev_entries_unchanged_by_day60_rule': {f'{a}|{v}': n for (a, v), n in sorted(same.items())},
           'url_entries_removed_for_X60': {f'{a}|{k}': n for (a, k), n in sorted(url_drop.items())},
           'X60_rows_differing_from_X': {s: int(sum(not np.array_equal(X[pos[c]], X60[pos[c]]) for c in roles[s])) for s in ROLES},
           'summary_screens_G_N': dict(sorted(Counter(f'{role[c]}|{m["source"]}|ma01_fail={int(m["fail_wording_ma01"])}|no_content={int(m["no_content"])}'
                                   for c in order for m in meta[c] if m['source'] in 'GN').items())),
           'production_max_text_chars': prod_max, 'production_max_characters_limit': max_chars, 'roles': {}}
    for s in ROLES:
        cs = roles[s]; a = {'n': len(cs), 'published': [min(labels[c]['published'] for c in cs), max(labels[c]['published'] for c in cs)],
                            'record_day_raised': int(sum(days[c] != labels[c]['published'] for c in cs)),
                            'high': int(sum(labels[c]['high'] for c in cs)), 'kev60': int(sum(labels[c]['kev60'] for c in cs)),
                            'version60': dict(Counter(labels[c]['version60'] for c in cs))}
        for v in VIEWS:
            ln = np.asarray(chars[s, v]); has = Counter(sp['source'] for c in cs for sp in {x['source']: x for x in entries[v][c]['spans']}.values())
            a[v] = {'chars_mean': float(ln.mean()), 'chars_median': float(np.median(ln)), 'chars_max': int(ln.max()),
                    'cves_with_source': dict(has), 'distinct_from_D': int(sum(entries[v][c]['text'] != entries['D'][c]['text'] for c in cs))}
        a['catalogue_cue_kept_documents'] = int(sum(m['catalogue_cue'] for c in cs for m in meta[c] if m['keep']))
        a['catalogue_cue_cves_kept'] = int(sum(any(m['catalogue_cue'] and m['keep'] and m['source'] != 'D' for m in meta[c]) for c in cs))
        aud['roles'][s] = a
    require(all(len(e['text']) <= max_chars for v in VIEWS for e in entries[v].values()), f'text longer than production max_characters {max_chars}')

    OUT.mkdir(exist_ok=True)
    json.dump(roles, open(OUT / 'roles.json', 'w'))
    json.dump(labels, open(OUT / 'labels.json', 'w'), indent=0)
    np.savez(OUT / 'series90.npz', ids=np.asarray(order), S=S)
    with gzip.open(OUT / 'entries.json.gz', 'wt') as f:
        json.dump({'policy': POLICY, 'processing_identity': pid, 'first_asof_day': FIRST_ASOF, 'record_days': days, 'entries': entries}, f)
    with gzip.open(OUT / 'documents.json.gz', 'wt') as f: json.dump(meta, f)
    np.savez(OUT / 'structured.npz', ids=np.asarray(order), X=X.astype(np.float32), X60=X60.astype(np.float32),
             names=np.asarray(state['feature_names']))
    json.dump(aud, open(OUT / 'audit.json', 'w'), indent=1)
    print(json.dumps(aud['roles'], indent=1))
    print(json.dumps({k: v for k, v in aud.items() if k not in ('roles', 'test_quarantined_documents')}, indent=1))
    print(f'test documents quarantined by the disclosure screen: {len(quarantine)}')
    print(f'done in {time.time() - t0:.0f} s -> {OUT}')



if __name__ == '__main__':
    main()
