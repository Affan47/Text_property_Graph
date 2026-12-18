"""Answer key from NVD change histories (Day-7 collection, 7,957 Reddit assessment CVEs) and a leak-free product dictionary.

Answer key per CVE: CVSS v3 vector (last NIST value, else last CNA value) for access vector and C/I/A impact; every CPE line NVD ever added (Added/Changed newValue of 'CPE Configuration'), split into vulnerable
(`*cpe:`) and platform lines, with vendor, product, explicit version and range bounds; CWE ids from 'CWE' events.
It is used only to score graph extraction, never as a model input.

Dictionary: product names (and "vendor product") from the CPE lines of fold-1 and fold-2 assessment CVEs, kept when at
least half of the fold-1/2 descriptions that contain the name (word-bounded, case-insensitive, as the frontend matches)
list it among their CPEs. Scored only on fold 3, whose CVEs are later than folds 1-2 (rolling origin).
Writes answer_key.json.gz, dictionary.json.
"""
import gzip, json, os, re, collections

R = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'EPSS_TPG'))
HERE = os.path.dirname(os.path.abspath(__file__))
COLL = f'{R}/05_results/08_fresh_studies/19_day7_input_availability_v1/01_reddit/collection'
PREP = f'{R}/05_results/08_fresh_studies/13_within_version_pooled_v1/01_reddit/v2/full/prepared/main'
CACHE = f'{R}/01_tpg/05_workspace/01_reddit/01_combined_securebert2_v3/full'
CPE = re.compile(r'(\*?)cpe:2\.3:([aoh]):((?:[^:\\]|\\.)*):((?:[^:\\]|\\.)*):((?:[^:\\]|\\.)*):\S*(.*)')
BOUND = re.compile(r'(from|up to) \((including|excluding)\) (\S+)')


def unescape(s): return re.sub(r'\\(.)', r'\1', s)
def norm(s): return ' '.join(re.sub(r'[^a-z0-9]+', ' ', unescape(s).lower().replace('_', ' ')).split())


def parse_cve(cve):
    j = json.load(open(f'{COLL}/{cve}/complete.json'))
    cpes, cwes, cvss = {}, set(), []
    for pg in j['pages']:
        for ch in json.load(open(f"{COLL}/{cve}/{pg['body']}")).get('cveChanges', []):
            for d in ch['change'].get('details', []):
                if d.get('action') not in ('Added', 'Changed') or not d.get('newValue'): continue
                if d['type'] == 'CPE Configuration':
                    for line in d['newValue'].splitlines():
                        m = CPE.search(line.strip())
                        if not m: continue
                        star, part, vendor, product, version, rest = m.groups()
                        bounds = [(a, b, unescape(c)) for a, b, c in BOUND.findall(rest)]
                        key = (bool(star), part, unescape(vendor), unescape(product), unescape(version), tuple(map(tuple, bounds)))
                        cpes[key] = 1
                        fields = re.split(r'(?<!\\):', line.strip().lstrip('*').split()[0])
                        if len(fields) > 10 and fields[10] not in ('*', '-', ''):   # target_sw, e.g. wordpress, jenkins, android
                            cpes[(False, 'a', '', unescape(fields[10]), '*', ())] = 1
                elif d['type'] in ('CVSS V3.1', 'CVSS V3'):
                    m = re.search(r'(\S+)?\s*(AV:[NALP]/AC:[LH]/PR:[NLH]/UI:[NR]/S:[UC]/C:[NLH]/I:[NLH]/A:[NLH])', d['newValue'])
                    if m: cvss.append({'source': (m.group(1) or '').strip(), 'version': d['type'], 'vector': dict(x.split(':') for x in m.group(2).split('/'))})
                elif d['type'] == 'CWE':
                    cwes |= set(re.findall(r'(?<!NVD-)CWE-\d+', d['newValue'])); cwes |= {x for x in ('NVD-CWE-Other', 'NVD-CWE-noinfo') if x in d['newValue']}
    rows = [{'vulnerable': v, 'part': p, 'vendor': ve, 'product': pr, 'version': vs, 'bounds': [list(b) for b in bd]}
            for v, p, ve, pr, vs, bd in cpes]
    nist = [v for v in cvss if v['source'] == 'NIST']
    return {'cpes': rows, 'cwe': sorted(cwes), 'cvss': (nist or cvss)[-1]['vector'] if cvss else None,
            'cvss_source': ('NIST' if nist else (cvss[-1]['source'] if cvss else None))}


def folds():
    out = {}
    for f in (1, 2, 3):
        for c in json.load(open(f'{PREP}/fold_{f}/ids.json'))['assessment']: out.setdefault(c, f)
    return out


def descriptions(cves):
    plan = json.load(gzip.open(f'{CACHE}/plan.json.gz'))['entries']
    idx = json.load(open(f'{CACHE}/variants/01_D/index.json'))
    return {c: plan[idx[c]['object_key']]['text'] for c in cves if c in idx}


def mentions(text_lower, name):
    i = text_lower.find(name)
    while i != -1:
        j = i + len(name)
        if not (i > 0 and (text_lower[i - 1].isalnum() or text_lower[i - 1] == '_')) and not (j < len(text_lower) and (text_lower[j].isalnum() or text_lower[j] == '_')):
            return True
        i = text_lower.find(name, j)
    return False


def build_dictionary(key, texts, train):
    cand = collections.defaultdict(set)            # name -> CVEs listing it
    for c in train:
        for r in key[c]['cpes']:
            p, v = norm(r['product']), norm(r['vendor'])
            for n in {p, f'{v} {p}' if v and v not in p.split() else p}:
                if len(n) >= 3 and not n.replace(' ', '').isdigit(): cand[n].add(c)
    lowered = {c: texts[c].lower() for c in train if c in texts}
    kept, stats = [], {}
    for n, own in cand.items():
        hits = [c for c, t in lowered.items() if mentions(t, n)]
        if not hits: continue
        prec = sum(c in own for c in hits) / len(hits)
        stats[n] = (len(hits), round(prec, 3))
        if prec >= 0.5: kept.append(n)
    return sorted(kept), stats


if __name__ == '__main__':
    fold = folds()
    cves = sorted(c for c in os.listdir(COLL) if c.startswith('CVE-'))
    key = {}
    for i, c in enumerate(cves):
        key[c] = parse_cve(c) | {'fold': fold[c]}
    json.dump(key, gzip.open(f'{HERE}/answer_key.json.gz', 'wt'))
    n_v = sum(any(r['vulnerable'] for r in k['cpes']) for k in key.values())
    n_cwe = sum(any(x.startswith('CWE-') for x in k['cwe']) for k in key.values())
    print(f'answer key: {len(key)} CVEs, {n_v} with a vulnerable CPE, {n_cwe} with a specific CWE; per fold',
          collections.Counter(k['fold'] for k in key.values()))
    texts = descriptions(cves)
    print('descriptions found', len(texts))
    train = [c for c in cves if key[c]['fold'] in (1, 2)]
    names, stats = build_dictionary(key, texts, train)
    dropped = sorted(((n, s) for n, s in stats.items() if s[1] < 0.5), key=lambda x: -x[1][0])
    json.dump({'built_from': 'fold 1 and fold 2 assessment CVEs', 'n_train_cves': len(train), 'names': names,
               'dropped_examples': dropped[:60], 'n_candidates_seen_in_text': len(stats)}, open(f'{HERE}/dictionary.json', 'w'), indent=1)
    print(f'dictionary: {len(names)} names kept of {len(stats)} seen in fold-1/2 descriptions; most frequent dropped:', dropped[:15])
