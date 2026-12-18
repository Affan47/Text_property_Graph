"""AD01 as-of product dictionary: daily dictionaries D(d) from the NVD fetch (design in REPORT.md section 2).

Inputs  nvd/history/*.json.gz, nvd/cves/*.json.gz (fetch_nvd.py), inputs/excluded_test_ids.json
Outputs timeline.json.gz      D(first day) and the names added/removed on each later day, 2021-12-06 .. 2023-01-02
        record_days.json      NVD publication day of every CVE published 2021-12-06 .. 2023-01-02 (the record cutoff day)
        report/timeline_diagnostics.json
D(d) uses only CPE lines available before d 00:00 UTC from non-rejected, non-test NVD CVEs; a name is kept when at least
half of the analysed sources whose description mentions it list it (PD01's rule, answer_key.build_dictionary).

    python -B -W ignore build_timeline.py [workers]
"""
import collections, datetime as dt, glob, gzip, json, os, re, sys, time
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
B4 = os.path.join(HERE, '..', '07_tpg_v4'); sys.path.insert(0, B4)
import answer_key as AK

FIRST_DAY, LAST_DAY = dt.date(2021, 12, 6), dt.date(2023, 1, 2)
CPE_TOKEN = re.compile(r'cpe:2\.3:(?:\\.|[^\s\\])+')
FIELD_SPLIT = re.compile(r'(?<!\\):')
WORD = re.compile(r'\w+')
MAX_TOKENS = 12


def names_of_cpe(token):
    """Dictionary names of one CPE 2.3 string, as answer_key.build_dictionary forms them (plus the target software)."""
    f = FIELD_SPLIT.split(token)
    if len(f) < 5: return set()
    vendor, product = AK.norm(f[3]), AK.norm(f[4])
    out = {product, f'{vendor} {product}' if vendor and vendor not in product.split() else product}
    if len(f) > 10 and f[10] not in ('*', '-', ''): out.add(AK.norm(f[10]))
    return {n for n in out if len(n) >= 3 and not n.replace(' ', '').isdigit()}


def names_of_text(value):
    out = set()
    for tok in CPE_TOKEN.findall(value or ''): out |= names_of_cpe(tok)
    return out


def ts(s): return dt.datetime.fromisoformat(s[:23])          # NVD times are UTC without an offset


def load_cves():
    cves = {}
    for p in sorted(glob.glob(f'{HERE}/nvd/cves/*.json.gz')):
        for v in json.load(gzip.open(p)).get('vulnerabilities', []):
            c = v['cve']
            desc = next((d['value'] for d in c.get('descriptions', []) if d.get('lang') == 'en'), '')
            cur = set()
            for conf in c.get('configurations', []):
                for node in conf.get('nodes', []):
                    for m in node.get('cpeMatch', []): cur |= names_of_cpe(m.get('criteria', ''))
            cves[c['id']] = {'published': c['published'], 'status': c.get('vulnStatus', ''), 'desc': desc, 'current': cur}
    return cves


def load_history():
    ev = collections.defaultdict(list)                       # cve -> [(created, names)]
    n_events = 0
    for p in sorted(glob.glob(f'{HERE}/nvd/history/*.json.gz')):
        for ch in json.load(gzip.open(p)).get('cveChanges', []):
            c = ch['change']; n_events += 1
            names = set()
            for d in c.get('details', []):
                if d.get('type') == 'CPE Configuration' and d.get('action') in ('Added', 'Changed'):
                    names |= names_of_text(d.get('newValue'))
            if names: ev[c['cveId']].append((c['created'], names))
    return ev, n_events


def history_start(cves, ev):
    """H: first month from which, for 12 consecutive months, >= 95% of CVEs published that month that now have a
    configuration also have a CPE event in the history."""
    by = collections.defaultdict(lambda: [0, 0])
    for c, r in cves.items():
        if r['current'] and 'Rejected' not in r['status']:
            m = r['published'][:7]; by[m][0] += 1; by[m][1] += c in ev
    months = sorted(by); share = {m: by[m][1] / by[m][0] for m in months}
    for i, m in enumerate(months):
        nxt = months[i:i + 12]
        if len(nxt) == 12 and all(share[x] >= 0.95 for x in nxt): return m, {m: [by[m][0], round(share[m], 4)] for m in months}
    raise RuntimeError('no history start found')


_NAMES = None
def _init(names):
    global _NAMES; _NAMES = names
def mentions_of(item):
    """Names (from _NAMES) occurring in the text word-bounded and single-spaced: answer_key.mentions semantics."""
    cid, text = item
    t = text.lower(); toks = [(m.start(), m.end()) for m in WORD.finditer(t)]; found = set()
    for i in range(len(toks)):
        s = toks[i][0]
        for k in range(MAX_TOKENS):
            j = i + k
            if j >= len(toks) or (k and t[toks[j - 1][1]:toks[j][0]] != ' '): break
            w = t[s:toks[j][1]]
            if w in _NAMES: found.add(w)
    return cid, found


def main(workers):
    t0 = time.time()
    excluded = set(json.load(open(f'{HERE}/inputs/excluded_test_ids.json'))['ids'])
    cves = load_cves(); ev, n_events = load_history()
    print(f'{len(cves)} CVE records, {n_events} history events, {len(ev)} CVEs with CPE events ({time.time() - t0:.0f}s)', flush=True)
    H, h_table = history_start(cves, ev)
    print('history complete from', H, flush=True)
    diag = {'n_cve_records': len(cves), 'n_history_events': n_events, 'n_cves_with_cpe_events': len(ev), 'H': H,
            'h_table': h_table, 'excluded_ids_in_fetch': sorted(excluded & set(cves))}

    # availability per source CVE: [(time, names)], earliest first
    avail, fallback_cves, partial_pre_h, skipped = {}, 0, 0, collections.Counter()
    for c, r in cves.items():
        if c in excluded: skipped['test_id'] += 1; continue
        if 'Rejected' in r['status'] or r['desc'].startswith('** REJECT **'): skipped['rejected'] += 1; continue
        items = [(ts(t), n) for t, n in ev.get(c, [])]
        if r['published'][:7] < H:
            if not items and r['current']: items.append((ts(r['published']), r['current'])); fallback_cves += 1
            elif items and r['current'] - set().union(*[n for _, n in items]): partial_pre_h += 1   # not used (design)
        if items: avail[c] = sorted(items, key=lambda x: x[0])
        else: skipped['no_cpe_by_2023-01-02'] += 1
    diag.update(sources_with_cpe=len(avail), pre_H_fallback_cves=fallback_cves,
                pre_H_partial_history_current_names_not_used=partial_pre_h, skipped=dict(skipped),
                history_cves_without_record=len(set(ev) - set(cves)))
    names = set()
    for items in avail.values():
        for _, n in items: names |= n
    print(f'{len(avail)} sources with CPE lines, {len(names)} candidate names, {fallback_cves} pre-H fallbacks', flush=True)

    with ProcessPoolExecutor(workers, initializer=_init, initargs=(frozenset(names),)) as ex:
        ment = dict(ex.map(mentions_of, ((c, cves[c]['desc']) for c in avail), chunksize=500))
    print(f'mentions done ({time.time() - t0:.0f}s)', flush=True)

    # sweep: 'A' (analysed: first CPE line) adds hits for every mentioned name; 'L' (lines) adds own for mentioned+listed
    events = []
    for c, items in avail.items():
        events.append((items[0][0], 0, c, None))
        for t, n in items: events.append((t, 1, c, n))
    events.sort(key=lambda e: (e[0], e[1], e[2]))
    hits, own, counted = collections.Counter(), collections.Counter(), set()
    inside = lambda n: own[n] >= 1 and 2 * own[n] >= hits[n]
    member, dirty, changes, sizes = set(), set(), {}, {}
    k, day = 0, FIRST_DAY
    last_used = None
    while day <= LAST_DAY:
        cutoff = dt.datetime.combine(day, dt.time())
        while k < len(events) and events[k][0] < cutoff:
            t, kind, c, n = events[k]; k += 1; last_used = t
            if kind == 0:
                for x in ment[c]: hits[x] += 1; dirty.add(x)
            else:
                for x in (n & ment[c]):
                    if (c, x) not in counted: counted.add((c, x)); own[x] += 1; dirty.add(x)
        assert last_used is None or last_used < cutoff
        add = sorted(x for x in dirty if inside(x) and x not in member)
        rem = sorted(x for x in dirty if not inside(x) and x in member)
        member |= set(add); member -= set(rem); dirty = set()
        if day == FIRST_DAY: initial = sorted(member)
        elif add or rem: changes[day.isoformat()] = {'add': add, 'remove': rem}
        sizes[day.isoformat()] = len(member)
        day += dt.timedelta(days=1)

    record_days = {c: r['published'][:10] for c, r in cves.items()
                   if FIRST_DAY.isoformat() <= r['published'][:10] <= LAST_DAY.isoformat() and c not in excluded}
    # leak check (c): own CPE lines of answer-key CVEs available before their cutoff
    key = json.load(gzip.open(f'{B4}/answer_key.json.gz'))
    own_before = {c: sum(1 for t, _ in avail.get(c, []) if t < dt.datetime.fromisoformat(record_days[c]))
                  for c in key if c in record_days}
    diag.update(leak_check={'excluded_ids_used_as_source': sorted(excluded & set(avail)),
                            'answer_key_cves_with_own_lines_before_cutoff': {c: v for c, v in own_before.items() if v},
                            'answer_key_cves_without_nvd_day': sorted(c for c in key if c not in record_days)},
                dictionary_size={d: s for d, s in sizes.items() if d.endswith('-01') or d in (FIRST_DAY.isoformat(), LAST_DAY.isoformat())},
                n_names_ever=len(set(initial) | {x for ch in changes.values() for x in ch['add']}),
                seconds=round(time.time() - t0, 1))
    json.dump({'design': 'AD01, REPORT.md section 2', 'first_day': FIRST_DAY.isoformat(), 'last_day': LAST_DAY.isoformat(),
               'initial': initial, 'changes': changes}, gzip.open(f'{HERE}/timeline.json.gz', 'wt'))
    json.dump(record_days, open(f'{HERE}/record_days.json', 'w'))
    os.makedirs(f'{HERE}/report', exist_ok=True)
    json.dump(diag, open(f'{HERE}/report/timeline_diagnostics.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in diag.items() if k not in ('h_table',)}, indent=1)[:4000], flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 40)
