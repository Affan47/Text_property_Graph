"""KV01 step 1: roles, labels, KEV-screened text entries and structured inputs for the VulnCheck KEV task (Reddit).

Task: rank the CVEs that VulnCheck lists as known exploited within 60 days of NVD publication
(y60 = in_vckev and vckev_date_added <= published_date + 60 days). Official RD02 roles: train 24,213 (fit),
validation 972 (epoch and decision cut-offs), test 3,977 (scored in the same run; never used for any choice).

Inputs, with the KEV leak controls (REPORT.md section 2):
  D    NVD description (the production D document; quarantined documents dropped, as production does).
  DM   D + Reddit posts dated strictly before publication + 60 days, without documents flagged with a
       catalogue cue (catalogue_cue = true in source_document_decisions.csv.gz). Production smp policy (checked below).
  structured  the production 53 inputs (shared transform, state fitted on RD02 train), reproduced for train and validation;
       the model zeroes the 8 reference-link columns (they include CISA's KEV catalogue URL). No EPSS of any day.
Checks (all must pass, else nothing is written):
  - roles = the frozen RD02 roles; published dates agree between the sanitised candidates and the source file;
  - the production D and DM entries (v3 plan) are reproduced exactly for all 25,185 train + validation CVEs, which fixes
    the document rule (decisions, document ids, order, separator, smp policy) before it is applied to the test CVEs;
  - with the FR01 processing identity, the D keys equal FR01's object keys for all fold CVEs (so FR01 graphs are reused);
  - the structured vectors equal production structured_vectors.json for train + validation;
  - every label window (publication + 60 days) closes by the catalogue observation day.
Writes data/: roles.json, labels.json (outcomes; never a model input), entries.json.gz (views D and DM),
structured.npz (53 columns + names + link-column indices), audit.json.

    python -B -W ignore prepare_kev.py
"""
import csv, gzip, hashlib, json, re, sys, time
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; R = ROOT / 'EPSS_TPG'
sys.path.insert(0, str(ROOT / 'experiments/12_full_rebuild'))
import rebuild as RB                                      # FR01: production import paths, processing identity
from tpg_combined_v1.common import read, digest, require, VARIANTS
from tpg_combined_v1.sources import combine
sys.path.insert(0, str(R / '02_prediction/01_package'))
from epss.reddit_primary import structured as ST
sys.path.insert(0, str(R / '02_prediction/03_analysis/06_reddit_dataset'))
from audit_reddit import fingerprint

AUD = R / '05_results/03_dataset_analysis/02_reddit_dataset'
MAN = AUD / '08_rd01_source_lock_v1/rd01_frozen_manifest.json'
DEC = AUD / '08_rd01_source_lock_v1/source_document_decisions.csv.gz'
CAND = AUD / '04_premodeling_gates_v1/stage1_sanitization/predictor_candidates.jsonl.gz'
SRC = R / '04_data/03_reddit_collection/03_official_recovery_v2/reddit_posts_vc_kev_epss_v2.json'
BASE = R / '04_data/03_reddit_collection/04_combined_text_inputs_v1/01_development'
FR = ROOT / 'experiments/12_full_rebuild/cache'
OUT = HERE / 'data'
ROLES = ('train', 'validation', 'test')
WINDOW = 60
FIRST_ASOF = '2021-12-06'          # first day of the AD01 as-of timeline (11_asof_dictionary/timeline.json.gz)
LINK_COLS = ('log1p_all_sources_urls_standardized', 'log1p_all_sources_urls_observed', 'log1p_github_only_urls_standardized',
             'log1p_github_only_urls_observed', 'log1p_non_github_urls_standardized', 'log1p_non_github_urls_observed',
             'github_url_present', 'github_url_presence_observed')
# vendor statements of exploitation in descriptions (audit and an unfitted reference ranking; never a model input)
EXPLOIT = re.compile(r'exploited in the wild|actively exploited|active exploitation|may have been (actively )?exploited|'
                     r'(?<!could )(?<!might )(has|have) been exploited|is being exploited|exploit for .{0,40}exists in the wild|limited,? targeted attacks?|'
                     r'known to be exploited|exploitation in the wild', re.I)


def day(s): return date.fromisoformat(s[:10])


def main():
    t0 = time.time()
    man = read(MAN); ids = man['tasks']['RD02']['ids']
    roles = {s: sorted(ids[s]) for s in ROLES}
    require([len(roles[s]) for s in ROLES] == [24213, 972, 3977], 'RD02 role sizes')
    role = {c: s for s in ROLES for c in roles[s]}; require(len(role) == sum(map(len, roles.values())), 'roles overlap')

    # ---- outcomes (labels only) from the source file
    src = {r['cve']: r for r in json.load(open(SRC)) if r['cve'] in role}
    require(set(src) == set(role), 'RD02 CVE missing from the source file')
    obs = max(day(r['vckev_updated_at']) for r in src.values() if r.get('vckev_updated_at'))
    labels, ever = {}, Counter()
    for c, r in src.items():
        pub = day(r['published_date']); listed = bool(r['in_vckev'])
        added = day(r['vckev_date_added']) if listed else None
        require(not listed or added is not None, f'{c}: listed without date_added')
        require(pub + timedelta(days=WINDOW) <= obs, f'{c}: label window not closed by {obs}')
        lag = (added - pub).days if listed else None
        labels[c] = {'y60': int(listed and lag <= WINDOW), 'listed_by_obs': int(listed), 'date_added': added.isoformat() if added else None,
                     'lag_days': lag, 'published': pub.isoformat(), 'role': role[c]}

    # ---- documents (production rule) from the sanitised candidates and the frozen screening decisions
    dec = {}
    with gzip.open(DEC, 'rt') as f:
        for r in csv.DictReader(f):
            if r['task'] == 'RD02' and r['cve'] in role: dec[(r['cve'], r['source'], r['text_sha256'], r['post_fingerprint'])] = r
    docs, raw_struct, cnt = {}, {}, Counter()
    for line in gzip.open(CAND, 'rt'):
        raw = json.loads(line); c = raw['cve']
        if c not in role: continue
        require(raw['published_date'][:10] == labels[c]['published'], f'{c}: published date differs from the source file')
        s = role[c]; out = []
        cands = [('D', raw['description'], '', None)] + [('M', p['post'], fingerprint(p), p.get('date')) for p in raw['social_media_posts']]
        for source, text, fp, posted in cands:
            if not isinstance(text, str) or not text.strip(): continue
            h = hashlib.sha256(text.encode()).hexdigest(); d = dec[(c, source, h, fp)]
            if d['quarantine'].lower() == 'true': cnt[s, source, 'quarantined'] += 1; continue
            out.append({'document_id': source + '-' + (fp or h), 'source': source, 'text': text, 'text_sha256': h,
                        'is_prose': source == 'M' and d['bare_id'].lower() != 'true',
                        'date': posted, 'catalogue_cue': d['catalogue_cue'].lower() == 'true'})
        require(sum(d['source'] == 'D' for d in out) == 1 and len({d['document_id'] for d in out}) == len(out), f'{c}: D/duplicates')
        docs[c] = out; raw_struct[c] = {k: raw.get(k) for k in ST.FIELDS}
    require(set(docs) == set(role), 'RD02 CVE missing from the candidates')

    # ---- reproduce the production v3 entries (train + validation) -> fixes the smp policy
    plan = read(RB.PROD / 'plan.json.gz')['entries']
    pidx = {v: read(RB.PROD / f'variants/{f}/index.json') for v, f in (('D', '01_D'), ('DM', '04_DM'))}
    dev = [c for c in sorted(role) if role[c] != 'test']
    policy = None
    for pol in ('all', 'prose'):
        ok = all((lambda t, sp, e: t == e['text'] and sp == e['spans'])(*combine(docs[c], VARIANTS[v], pol), plan[pidx[v][c]['object_key']])
                 for v in ('D', 'DM') for c in dev)
        if ok: policy = pol; break
    require(policy is not None, 'production entries not reproduced with either smp policy')
    print(f'production D and DM entries reproduced for {len(dev):,} train + validation CVEs (smp policy {policy!r})', flush=True)

    # ---- KV01 entries: D unchanged; DM = posts before publication + 60 days, catalogue-cue documents removed
    pid = digest(RB.processing())
    entries, kept = {'D': {}, 'DM': {}}, Counter()
    for c in sorted(role):
        s = role[c]; lim = day(labels[c]['published']) + timedelta(days=WINDOW)
        dm = []
        for d in docs[c]:
            if d['source'] == 'M':
                if d['catalogue_cue']: cnt[s, 'M', 'catalogue_cue_dropped'] += 1; continue
                if not d['date'] or day(d['date']) >= lim: cnt[s, 'M', 'after_day60_dropped' if d['date'] else 'undated_dropped'] += 1; continue
                cnt[s, 'M', 'kept'] += 1
            dm.append(d)
        for v, dd in (('D', docs[c]), ('DM', dm)):
            text, spans = combine(dd, VARIANTS[v], policy)
            entries[v][c] = {'cve': c, 'split': s, 'text': text, 'spans': spans, 'processing_identity': pid}
        kept[s, 'has_M_DM'] += int(any(sp['source'] == 'M' for sp in entries['DM'][c]['spans']))
    fr = {v: read(FR / f'variants/{f}/index.json') for v, f in (('D', '01_D'), ('DM', '04_DM'))}
    require(all(digest(entries['D'][c]) == fr['D'][c]['object_key'] for c in fr['D']), 'D keys differ from FR01')
    same_dm = sum(digest(entries['DM'][c]) == fr['DM'][c]['object_key'] for c in fr['DM'])
    print(f'D keys equal FR01 for all {len(fr["D"]):,} fold CVEs; DM keys equal for {same_dm:,} (the rest lost late or cue posts)', flush=True)

    # ---- structured inputs (production transform, state fitted on RD02 train)
    state = read(BASE / 'structured_state.json'); prod = read(BASE / 'structured_vectors.json')
    order = sorted(role); X = np.asarray([ST.transform(raw_struct[c], state)[0] for c in order], np.float64)
    pos = {c: i for i, c in enumerate(order)}
    require(all(np.array_equal(X[pos[c]], np.asarray(prod[c], np.float64)) for c in dev), 'structured vectors differ from production')
    names = state['feature_names']; link = [names.index(n) for n in LINK_COLS]

    # ---- audit (descriptive; never a model input)
    aud = {'catalogue_observed_through': obs.isoformat(), 'smp_policy': policy, 'processing_identity': pid,
           'document_counts': {f'{a}|{b}|{k}': n for (a, b, k), n in sorted(cnt.items())},
           'dm_cves_with_posts': {k[0]: n for k, n in kept.items()}, 'roles': {}}
    for s in ROLES:
        cs = roles[s]; y = np.array([labels[c]['y60'] for c in cs]); lag = [labels[c]['lag_days'] for c in cs if labels[c]['y60']]
        ex = np.array([bool(EXPLOIT.search(next(d['text'] for d in docs[c] if d['source'] == 'D'))) for c in cs])
        aud['roles'][s] = {'n': len(cs), 'y60': int(y.sum()), 'rate': float(y.mean()), 'y60_listed_by_day0': int(sum(l <= 0 for l in lag)),
                           'listed_by_obs': int(sum(labels[c]['listed_by_obs'] for c in cs)),
                           'published': [min(labels[c]['published'] for c in cs), max(labels[c]['published'] for c in cs)],
                           'description_exploit_phrase': {'cves': int(ex.sum()), 'positives': int((ex & (y == 1)).sum())},
                           'record_day_clamped_to_asof_start': int(sum(labels[c]['published'] < FIRST_ASOF for c in cs))}
    flags = {c: int(bool(EXPLOIT.search(next(d['text'] for d in docs[c] if d['source'] == 'D')))) for c in order}

    OUT.mkdir(exist_ok=True)
    json.dump(roles, open(OUT / 'roles.json', 'w'))
    json.dump(labels, open(OUT / 'labels.json', 'w'), indent=0)
    with gzip.open(OUT / 'entries.json.gz', 'wt') as f: json.dump({'policy': policy, 'processing_identity': pid, 'first_asof_day': FIRST_ASOF,
                                                                   'entries': entries}, f)
    np.savez(OUT / 'structured.npz', ids=np.asarray(order), X=X.astype(np.float32), names=np.asarray(names), link_cols=np.asarray(link),
             exploit_phrase=np.asarray([flags[c] for c in order], np.int8))
    json.dump(aud, open(OUT / 'audit.json', 'w'), indent=1)
    print(json.dumps(aud['roles'], indent=1)); print({k: v for k, v in aud.items() if k not in ('roles',)})
    print(f'done in {time.time() - t0:.0f} s -> {OUT}')


if __name__ == '__main__':
    main()
