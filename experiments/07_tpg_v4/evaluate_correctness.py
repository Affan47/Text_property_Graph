"""Score description graphs against the NVD answer key: v3 cache (production), v4sm, v4 (trf), v4dict (fold 3 only).

Metrics (ratio of sums over CVEs; paired CVE bootstrap, 5,000 draws, seed 6029, for differences against v3):
  product recall      CVEs where some SOFTWARE entity names a vulnerable CPE product / CVEs (all; and where the name is in the text)
  product precision   SOFTWARE entities naming any CPE of the CVE (vulnerable or platform) / SOFTWARE entities
  generic misses      generic NER entities (ORG, PRODUCT, PERSON, ...) that name a CPE product, per 100 CVEs
  version recall      vulnerable-CPE versions and range bounds written in the text that are VERSION entities / such versions
  version precision   VERSION entities equal to a CPE version or bound of the CVE / VERSION entities
  pair precision      SEC_HAS_VERSION edges whose software names a CPE row and whose version belongs to that row / edges
  pair recall         CVEs with a correct pair / CVEs where a vulnerable product and one of its versions are both in the text
  operator accuracy   correct pairs whose operator matches the CPE bound (<, <=, >=, >, =) / correct pairs with a gold operator
  target product      CVEs where SOFTWARE linked to the target (target CVE_ID node or v4 root) names a vulnerable CPE / CVEs
  weakness recall     CVEs with a specific CWE where a VULN_TYPE/CWE_ID entity maps to a gold CWE / such CVEs
Writes report/metrics.json, report/REPORT_TABLES.md, report/review_sample.md.
"""
import collections, gzip, json, os, random, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import answer_key as AK

GENERIC = {'ORG', 'PRODUCT', 'PERSON', 'GPE', 'LOC', 'NORP', 'FAC', 'WORK_OF_ART', 'LAW', 'EVENT', 'LANGUAGE'}
VT = {'cross-site scripting': {79, 80, 83, 87}, 'sql injection': {89, 564}, 'buffer overflow': {119, 120, 121, 122, 131, 680, 787},
      'heap overflow': {119, 120, 122, 787}, 'stack overflow': {119, 120, 121, 674, 787}, 'use after free': {416}, 'use-after-free': {416},
      'null pointer dereference': {476}, 'out-of-bounds read': {119, 125, 126}, 'buffer over-read': {119, 125, 126},
      'out-of-bounds write': {119, 787}, 'cross-site request forgery': {352}, 'command injection': {77, 78, 88},
      'path traversal': {22, 23, 24, 35, 36}, 'directory traversal': {22, 23, 24, 35, 36}, 'integer overflow': {190, 191, 680},
      'improper input validation': {20}, 'improper access control': {284, 285, 639, 668, 862, 863},
      'broken access control': {284, 285, 639, 668, 862, 863}, 'race condition': {362, 367}, 'code injection': {74, 94, 95},
      'server-side request forgery': {918}, 'xml external entity': {611, 776}, 'redos': {185, 400, 1333},
      'regex denial of service': {185, 400, 1333}, 'prototype pollution': {915, 1321}, 'double free': {415},
      'improper authorization': {285, 862, 863}, 'missing authorization': {285, 862, 863}, 'weak encryption': {326, 327, 328},
      'weak cryptography': {326, 327, 328}, 'insecure deserialization': {502}, 'unsafe deserialization': {502},
      'deserialization vulnerability': {502}, 'missing authentication': {287, 306}, 'arbitrary file write': {22, 73, 434},
      'arbitrary file read': {22, 200, 552}, 'template injection': {74, 94, 1336}, 'format string': {134},
      'hardcoded credentials': {259, 798}, 'hardcoded password': {259, 798}, 'ldap injection': {90}}
GOLD_OP = {('up to', 'excluding'): '<', ('up to', 'including'): '<=', ('from', 'including'): '>=', ('from', 'excluding'): '>'}
SYS_OP = {'<': '<', 'before': '<', 'lt': '<', '<=': '<=', 'through': '<=', 'le': '<=', '>=': '>=', 'ge': '>=', '>': '>', '=': '=', 'eq': '=', 'exact': '='}


def toks(s): return set(AK.norm(s).split())
def nospace(s): return AK.norm(s).replace(' ', '')
def vnorm(s): return re.sub(r'^(v|version)\s*', '', s.strip().lower()).strip(' .,;:)(')


def names(r):
    p = r['product']; vp = f"{r['vendor']} {p}" if r['vendor'] else p
    return toks(p), toks(vp), nospace(p), nospace(vp)


def sw_match(s, r):
    ts = toks(s)
    if not ts: return False
    tp, tvp, np_, nvp = names(r); ns = nospace(s)
    return bool((tp and tp <= ts) or (ts <= tvp and ts & tp) or ns in (np_, nvp) or (len(np_) >= 4 and np_ in ns))


def canon(v):
    """Version text in canonical form: lower case, no leading v/version, trailing '.0' segments removed (7.3.0 == 7.3)."""
    v = vnorm(v)
    while re.search(r'\d\.0$', v): v = v[:-2]
    return v


def num(v):
    parts = v.split('.')
    return tuple(int(p) for p in parts) if v and all(p.isdigit() for p in parts) else None


def cmp(a, b):
    n = max(len(a), len(b)); a, b = a + (0,) * (n - len(a)), b + (0,) * (n - len(b))
    return (a > b) - (a < b)


def raw_versions(r):
    """Version strings NVD writes for a CPE row (explicit version and range bounds), canonical -> gold operator."""
    out = {}
    if r['version'] not in ('*', '-', ''): out[canon(r['version'])] = '='
    for a, b, v in r['bounds']: out[canon(v)] = GOLD_OP[(a, b)]
    return out


def vmatch(v, r):
    """Gold operator if version text v belongs to CPE row r: the row's explicit version ('='), one of its bounds (that
    bound's operator), a wildcard family such as 16.1.x ('family', no operator), or a version inside the row's range
    ('='); else None."""
    cv = canon(v)
    if not cv: return None
    rv = raw_versions(r)
    if cv in rv: return rv[cv]
    m = re.fullmatch(r'(.+?)\.(?:x|\*)', vnorm(v))
    if m:
        p = canon(m.group(1))
        if any(x == p or x.startswith(p + '.') for x in rv): return 'family'
    t = num(cv)
    if t and r['bounds']:
        ok = True
        for a, b, x in r['bounds']:
            tx = num(canon(x))
            if tx is None: return None
            c = cmp(t, tx)
            if a == 'from': ok &= c > 0 or (c == 0 and b == 'including')
            else: ok &= c < 0 or (c == 0 and b == 'including')
        if ok: return '='
    return None


def in_text(text_n, text_ns, r):
    tp, tvp, np_, nvp = names(r); p = AK.norm(r['product'])
    return bool(p and (f' {p} ' in f' {text_n} ' or (len(np_) >= 4 and np_ in text_ns)))


def parse(g):
    nodes = {n['id']: n for n in g['vertices']}
    ents = [n for n in g['vertices'] if n['label'] == 'ENTITY']
    root = next(n['id'] for n in g['vertices'] if n['label'] == 'DOCUMENT')
    target = {n['id'] for n in ents if n['properties'].get('ENTITY_TYPE') == 'CVE_ID' and n['properties']['EXTRA'].get('target_cve')} | {root}
    linked = collections.defaultdict(set)
    for e in g['edges']:
        if not e['label'].startswith('SEC_'): continue
        for a, b in ((e['outV'], e['inV']), (e['inV'], e['outV'])):
            if a in target: linked[e['label']].add(b)
    sec = [e for e in g['edges'] if e['label'].startswith('SEC_')]
    return nodes, ents, linked, sec


def score(g, k, text):
    nodes, ents, linked, sec = parse(g)
    typ = lambda n: n['properties'].get('ENTITY_TYPE'); txt = lambda n: n['properties'].get('TEXT', '')
    vul = [r for r in k['cpes'] if r['vulnerable']]; allr = k['cpes']
    tn, tns, tl = AK.norm(text), nospace(text), text.lower()
    sw = [n for n in ents if typ(n) == 'SOFTWARE']; ver = [n for n in ents if typ(n) == 'VERSION']
    m = {}
    nameable = any(in_text(tn, tns, r) for r in vul)
    hit = any(sw_match(txt(n), r) for n in sw for r in vul)
    m['prod_rec'] = (hit, 1); m['prod_rec_named'] = (hit, 1) if nameable else (0, 0)
    m['prod_prec'] = (sum(any(sw_match(txt(n), r) for r in allr) for n in sw), len(sw))
    gen = [n for n in ents if typ(n) in GENERIC]
    m['generic_miss_per100'] = (100 * sum(any(sw_match(txt(n), r) for r in allr) for n in gen), 1)
    m['generic_entities_per_graph'] = (len(gen), 1)
    def written(r):   # NVD version strings of row r that occur in the text (as written by NVD or in canonical form)
        raws = ([r['version']] if r['version'] not in ('*', '-', '') else []) + [x for _, _, x in r['bounds']]
        return {canon(x) for x in raws if AK.mentions(tl, x.lower()) or AK.mentions(tl, canon(x))}
    gold_written = set().union(*(written(r) for r in vul)) if vul else set()
    got_v = {canon(txt(n)) for n in ver}
    m['ver_rec'] = (len(gold_written & got_v), len(gold_written))
    m['ver_prec'] = (sum(any(vmatch(txt(n), r) for r in allr) for n in ver), len(ver))
    pairs = [e for e in sec if e['label'] == 'SEC_HAS_VERSION']
    good, op_ok, op_n = 0, 0, 0
    for e in pairs:
        s, v = txt(nodes[e['outV']]), txt(nodes[e['inV']])
        ops = [o for o in (vmatch(v, r) for r in allr if sw_match(s, r)) if o]
        if ops:
            good += 1
            gold = [o for o in ops if o != 'family']
            if gold:
                sop = str(e['properties']['EXTRA'].get('version_operator', '')).lower()
                sop = '=' if sop == 'mentioned_version' else SYS_OP.get(sop, sop)
                op_n += 1
                op_ok += (sop in gold) or (sop == 'upper_bound_unspecified_inclusivity' and bool({'<', '<='} & set(gold)))
    m['pair_prec'] = (good, len(pairs)); m['op_acc'] = (op_ok, op_n)
    possible = any(in_text(tn, tns, r) and written(r) for r in vul)
    m['pair_rec'] = (good > 0, 1) if possible else (0, 0)
    tsw = [nodes[i] for i in linked['SEC_AFFECTS'] if i in nodes and typ(nodes[i]) == 'SOFTWARE']
    m['target_prod_rec'] = (any(sw_match(txt(n), r) for n in tsw for r in vul), 1)
    m['target_prod_prec'] = (sum(any(sw_match(txt(n), r) for r in allr) for n in tsw), len(tsw))
    gc = {int(c[4:]) for c in k['cwe'] if c.startswith('CWE-')}
    weak = [n for n in ents if typ(n) in ('VULN_TYPE', 'CWE_ID')]
    def wmap(n): return {int(txt(n)[4:])} if typ(n) == 'CWE_ID' and re.fullmatch(r'CWE-\d+', txt(n)) else VT.get(txt(n).lower(), set())
    if gc:
        m['weak_rec'] = (any(wmap(n) & gc for n in weak), 1)
        m['weak_prec'] = (sum(bool(wmap(n) & gc) for n in weak), len(weak))
        tw = [nodes[i] for i in linked['SEC_CLASSIFIED_AS'] if i in nodes]
        m['target_weak_rec'] = (any(wmap(n) & gc for n in tw), 1)
    else:
        m['weak_rec'] = m['weak_prec'] = m['target_weak_rec'] = (0, 0)
    m['nodes'] = (len(g['vertices']), 1); m['edges'] = (len(g['edges']), 1); m['sec_edges'] = (len(sec), 1)
    m['any_sec_edge'] = (bool(sec), 1); m['any_target_link'] = (bool(sum(map(len, linked.values()))), 1)
    labels = collections.Counter(e['label'] for e in sec)
    return m, labels


def load(system, c, idx):
    if system == 'v3': return json.load(gzip.open(f"{AK.CACHE}/objects/{idx[c]['object_key']}/graph.json.gz"))
    return json.load(gzip.open(f'{HERE}/graphs/{system}/{c}.json.gz'))


def summarize(per, cves, systems, base='v3', draws=5000):
    rng = np.random.default_rng(6029); B = rng.integers(0, len(cves), (draws, len(cves)))
    out = {}
    for metric in per[systems[0]][cves[0]]:
        row = {}
        arr = {s: np.array([per[s][c].get(metric, (0, 0)) for c in cves], float) for s in systems}
        for s in systems:
            n, d = arr[s][:, 0], arr[s][:, 1]
            row[s] = {'value': n.sum() / d.sum() if d.sum() else None, 'num': n.sum(), 'den': d.sum()}
            if s != base and d.sum() and arr[base][:, 1].sum():
                diff = (n.sum() / d.sum()) - (arr[base][:, 0].sum() / arr[base][:, 1].sum())
                bn, bd = n[B].sum(1), d[B].sum(1); an, ad = arr[base][:, 0][B].sum(1), arr[base][:, 1][B].sum(1)
                ok = (bd > 0) & (ad > 0)
                bs = bn[ok] / bd[ok] - an[ok] / ad[ok]
                row[s]['diff_vs_v3'] = diff; row[s]['ci95'] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        out[metric] = row
    return out


def table(res, systems, title, n):
    pct = {'nodes', 'edges', 'sec_edges', 'generic_miss_per100', 'generic_entities_per_graph'}
    lines = [f'### {title} ({n} CVEs)', '', '| metric | ' + ' | '.join(systems) + ' |', '|---|' + '---|' * len(systems)]
    for metric, row in res.items():
        cells = []
        for s in systems:
            r = row[s]
            if r['value'] is None: cells.append('n/a'); continue
            v = f"{r['value']:.2f}" if metric in pct else f"{100 * r['value']:.1f}%"
            if 'diff_vs_v3' in r:
                sc = 1 if metric in pct else 100
                v += f" ({r['diff_vs_v3'] * sc:+.1f} [{r['ci95'][0] * sc:+.1f}, {r['ci95'][1] * sc:+.1f}])"
            cells.append(v)
        lines.append(f'| {metric} (den {int(row[systems[0]]["den"])}) | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def review_sample(key, texts, idx, cves, systems, n=50):
    random.seed(6029); pick = sorted(random.sample(cves, n)); L = ['# Side-by-side review sample (fold 3, 50 CVEs, seed 6029)', '']
    for c in pick:
        k = key[c]
        L += [f'## {c}', '', '> ' + texts[c].replace('\n', ' ')[:900], '',
              '**NVD:** ' + '; '.join(sorted({f"{'*' if r['vulnerable'] else ''}{r['vendor']}:{r['product']} {r['version'] if r['version'] not in ('*', '-') else ''}"
                                               + ''.join(f' {a} ({b}) {v}' for a, b, v in r['bounds']) for r in k['cpes']}))[:600] + f" | CWE {', '.join(k['cwe'])}", '']
        for s in systems:
            g = load(s, c, idx); nodes, ents, linked, sec = parse(g)
            E = ', '.join(f"{n['properties']['TEXT']}/{n['properties']['ENTITY_TYPE']}" for n in ents)
            S = ', '.join(f"{'ROOT' if nodes[e['outV']]['label'] == 'DOCUMENT' else nodes[e['outV']]['properties'].get('TEXT')} -{e['label'][4:]}"
                          f"{('[' + str(e['properties']['EXTRA'].get('version_operator')) + ']') if e['label'] == 'SEC_HAS_VERSION' else ''}-> {nodes[e['inV']]['properties'].get('TEXT')}" for e in sec)
            L += [f'- **{s}** entities: {E or "none"}', f'  - security edges: {S or "none"}']
        L.append('')
    return '\n'.join(L)


if __name__ == '__main__':
    key = json.load(gzip.open(f'{HERE}/answer_key.json.gz')); cves = sorted(key)
    idx = json.load(open(f'{AK.CACHE}/variants/01_D/index.json')); texts = AK.descriptions(cves)
    every, fold3_only = ['v3', 'v4sm', 'v4', 'v4p'], ['v4dict', 'v4pdict']
    systems = every + fold3_only
    per, labels = {s: {} for s in systems}, {s: collections.Counter() for s in systems}
    for s in systems:
        for c in cves:
            if s in fold3_only and key[c]['fold'] != 3: continue
            m, lab = score(load(s, c, idx), key[c], texts[c]); per[s][c] = m; labels[s].update(lab)
        print('scored', s, len(per[s]), flush=True)
    dev, f3 = [c for c in cves if key[c]['fold'] in (1, 2)], [c for c in cves if key[c]['fold'] == 3]
    res_dev = summarize(per, dev, every); res_f3 = summarize(per, f3, systems)
    os.makedirs(f'{HERE}/report', exist_ok=True)
    json.dump({'dev_folds_1_2': res_dev, 'heldout_fold3': res_f3, 'sec_labels': {s: dict(v) for s, v in labels.items()}},
              open(f'{HERE}/report/metrics.json', 'w'), indent=1, default=float)
    md = [table(res_dev, every, 'Development: folds 1-2 (rules chosen here)', len(dev)), '',
          table(res_f3, systems, 'Held out: fold 3 (dictionary built from folds 1-2)', len(f3)),
          '', 'Security edge labels (counts over the CVEs each system was built for):', '']
    md += [f'- **{s}**: ' + ', '.join(f'{k} {v}' for k, v in labels[s].most_common()) for s in systems]
    open(f'{HERE}/report/REPORT_TABLES.md', 'w').write('\n'.join(md) + '\n')
    open(f'{HERE}/report/review_sample.md', 'w').write(review_sample(key, texts, idx, f3, ['v3', 'v4dict', 'v4pdict']))
    print('\n'.join(md))
