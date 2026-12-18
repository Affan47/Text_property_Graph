"""MK01 step 1: VulnCheck KEV classification on the multisource dataset (Reddit KV01 design on the MT01 roles):
labels, KEV-screened as-of-Day-60 entries, structured inputs, audit.

The multisource experiments repeat the Reddit experiment types with the same training ablation.

As KV01 (Reddit):
  - label = in VulnCheck KEV as observed at the end of the raw collection (MT01 labels.json 'kev_listed_by_obs'; no time
    window). It is never a model input;
  - documents with a catalogue cue (the earlier pipeline's disclosure screen: "KEV", "VulnCheck", "known exploited vulnerabilities") are
    removed from every view; quarantined documents were already dropped (MT01);
  - the 8 reference-link columns are zeroed in every arm (mk_model.py): the reference list can hold CISA's KEV URL;
  - an exploitation-phrase flag on the description (KV01 regex) is an unfitted reference, never an input.
Multisource-specific: the four MT01 views D, DM, DU, DMU, each as of Day 60 (posts before Day 60; page summaries only if
every URL of that kind was in NVD by Day 60 and the summary has usable content), then KEV-screened.

Writes data/: roles.json, labels.json, entries.json.gz (MT01 format; screened), structured.npz (ids, X = MT01 X60,
names, link_cols, exploit_phrase), audit.json.
Checks (raise on failure):
  - raw file hash; MT01 roles; every document's keep flag and catalogue flag equal MT01's audit;
  - before screening, every rebuilt entry equals the MT01 entry exactly (4 views x 4,301 CVEs);
  - no description has a catalogue cue (D entries unchanged);
  - only CVEs with a kept cue document change.

    python -B -W ignore prepare_mk.py
"""
import gzip, json, re, sys
from collections import Counter
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
MT = ROOT / 'experiments/24_mt01_multisource_tpg'
sys.path.insert(0, str(MT))
import prepare_ms as PM                                   # MT01: imports (FR01 paths, adapter, combine, screen), constants, plain()
from tpg_combined_v1.common import read, sha, require, VARIANTS
A, combine, disclosure, plain = PM.A, PM.combine, PM.disclosure, PM.plain

OUT = HERE / 'data'; OUT.mkdir(exist_ok=True)
ROLES, VIEWS, POLICY = PM.ROLES, PM.VIEWS, PM.POLICY
LINK_COLS = ('log1p_all_sources_urls_standardized', 'log1p_all_sources_urls_observed', 'log1p_github_only_urls_standardized',
             'log1p_github_only_urls_observed', 'log1p_non_github_urls_standardized', 'log1p_non_github_urls_observed',
             'github_url_present', 'github_url_presence_observed')          # as KV01 prepare_kev.py
EXPLOIT = re.compile(r'exploited in the wild|actively exploited|active exploitation|may have been (actively )?exploited|'
                     r'(?<!could )(?<!might )(has|have) been exploited|is being exploited|exploit for .{0,40}exists in the wild|limited,? targeted attacks?|'
                     r'known to be exploited|exploitation in the wild', re.I)   # KV01 prepare_kev.py, unchanged


def main():
    require(sha(A.RAW) == A.RAW_SHA, 'raw multisource file differs from the pinned hash')
    roles = read(MT / 'data/roles.json'); mlab = read(MT / 'data/labels.json')
    require([len(roles[s]) for s in ROLES] == [2546, 1104, 651], 'MT01 role sizes')
    role = {c: s for s in ROLES for c in roles[s]}; order = sorted(role)
    audit_mt = json.load(gzip.open(MT / 'data/documents.json.gz')); E = json.load(gzip.open(MT / 'data/entries.json.gz'))
    # ---- documents exactly as MT01 (export for train + validation; PS05 inputs with canonical form and screen for test)
    dev_rows = {r['cve']: r for r in A.previous_rows()}
    docs = {c: [plain(d) for d in dev_rows[c]['documents']] for c in roles['train'] + roles['validation']}
    for r in json.load(open(PM.TST / 'inputs.json'))['rows']:
        c = r['cve']; require(role.get(c) == 'test' == r['split'], f'{c}: PS05 input role'); keep = []
        for d in r['documents']:
            d = A.canonical_document(d)
            if disclosure(d['text'])['quarantine']: continue
            keep.append(d)
        docs[c] = keep
    require(set(docs) == set(role), 'documents missing for some role CVE')
    # ---- screen, rebuild, compare
    entries = {v: {} for v in VIEWS}; removed = Counter(); changed = {v: set() for v in VIEWS}; same_as_mt = Counter()
    cue_cves = set()
    for c in order:
        m = audit_mt[c]; require([d['document_id'] for d in docs[c]] == [x['document_id'] for x in m], f'{c}: document order differs from MT01')
        cue = [bool(disclosure(d['text'])['catalogue_cue']) for d in docs[c]]
        require(cue == [bool(x['catalogue_cue']) for x in m], f'{c}: catalogue flags differ from MT01')
        require(not any(q for d, q in zip(docs[c], cue) if d['source'] == 'D'), f'{c}: description has a catalogue cue')
        kept = [d for d, x in zip(docs[c], m) if x['keep']]
        screened = [d for d, x, q in zip(docs[c], m, cue) if x['keep'] and not q]
        for d, x, q in zip(docs[c], m, cue):
            if x['keep'] and q: removed[role[c], d['source']] += 1; cue_cves.add(c)
        for v in VIEWS:
            t0, s0 = combine(kept, VARIANTS[v], POLICY); mt = E['entries'][v][c]
            ok = t0 == mt['text'] and s0 == mt['spans']; same_as_mt[ok] += 1; require(ok, f'{c} {v}: MT01 entry not reproduced')
            t, sp = combine(screened, VARIANTS[v], POLICY)
            entries[v][c] = {'cve': c, 'split': role[c], 'text': t, 'spans': sp, 'processing_identity': E['processing_identity']}
            if (t, sp) != (t0, s0): changed[v].add(c)
    require(not changed['D'], 'D entries changed by the screen')
    require(set().union(*changed.values()) <= cue_cves, 'an entry changed without a cue document')
    with gzip.open(OUT / 'entries.json.gz', 'wt') as f:
        json.dump({'policy': E['policy'], 'processing_identity': E['processing_identity'], 'first_asof_day': E['first_asof_day'],
                   'record_days': E['record_days'], 'entries': entries, 'screen': 'KV01: documents with a catalogue cue removed'}, f)
    json.dump(roles, open(OUT / 'roles.json', 'w'))
    labels = {c: {'role': role[c], 'published': mlab[c]['published'], 'listed_by_obs': int(mlab[c]['kev_listed_by_obs']),
                  'kev60': int(mlab[c]['kev60']), 'kev_date_added': mlab[c]['kev_date_added'], 'kev_lag_days': mlab[c]['kev_lag_days']} for c in order}
    json.dump(labels, open(OUT / 'labels.json', 'w'))
    st = np.load(MT / 'data/structured.npz'); require(st['ids'].tolist() == order, 'MT01 structured order'); names = st['names'].tolist()
    link = np.asarray([names.index(n) for n in LINK_COLS])
    desc = {c: next(d['text'] for d in docs[c] if d['source'] == 'D') for c in order}
    phrase = np.asarray([int(bool(EXPLOIT.search(desc[c]))) for c in order], np.int8)
    np.savez(OUT / 'structured.npz', ids=np.asarray(order), X=st['X60'], names=st['names'], link_cols=link, exploit_phrase=phrase)
    y = {s: np.asarray([labels[c]['listed_by_obs'] for c in roles[s]]) for s in ROLES}
    ph = {s: phrase[[order.index(c) for c in roles[s]]] for s in ROLES}
    audit = dict(label='in VulnCheck KEV as observed at the end of the raw collection (MT01 kev_listed_by_obs)',
                 positives={s: int(y[s].sum()) for s in ROLES}, rate={s: float(y[s].mean()) for s in ROLES},
                 listed_by_day60={s: int(sum(labels[c]['kev60'] for c in roles[s])) for s in ROLES},
                 median_lag_days={s: float(np.median([labels[c]['kev_lag_days'] for c in roles[s] if labels[c]['listed_by_obs'] and labels[c]['kev_lag_days'] is not None])) for s in ROLES},
                 cue_documents_removed={f'{s}|{src}': n for (s, src), n in sorted(removed.items())},
                 cves_with_cue_document={s: sum(1 for c in roles[s] if c in cue_cves) for s in ROLES},
                 positives_with_cue_document={s: sum(labels[c]['listed_by_obs'] for c in roles[s] if c in cue_cves) for s in ROLES},
                 entries_changed={v: {s: sum(1 for c in roles[s] if c in changed[v]) for s in ROLES} for v in VIEWS},
                 entries_now_description_only={v: {s: sum(1 for c in roles[s] if c in changed[v] and {x['source'] for x in entries[v][c]['spans']} == {'D'}) for s in ROLES} for v in VIEWS},
                 description_exploit_phrase={s: {'cves': int(ph[s].sum()), 'positives': int((ph[s] & y[s]).sum())} for s in ROLES},
                 mt01_entries_reproduced=int(same_as_mt[True]))
    json.dump(audit, open(OUT / 'audit.json', 'w'), indent=1)
    print(json.dumps(audit, indent=1))


if __name__ == '__main__':
    main()
