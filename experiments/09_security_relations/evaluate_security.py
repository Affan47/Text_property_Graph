"""Score the security layer against NVD for the answer-key CVEs (official train split only; folds 1-2 develop, fold 3 confirms).

Descriptions (01_D): production v3 (cache) versus v5 (graphs/01_D/v5)
  access class   attack vectors with an access class (remote/network -> N, adjacent -> A, local -> L, physical -> P);
                 prediction = the first one in the text; gold = CVSS v3 AV. Coverage, accuracy, per-mention precision.
  impact class   IMPACT classes against CVSS v3 C/I/A: rce needs C or I high; dos A not none; info C not none; integrity
                 I not none; privesc C, I or A high; bypass C or I not none. Per-class precision, coverage, and recall of
                 each high C/I/A dimension by an implying class.
  weakness       CWE family of weakness mentions against the NVD CWE list (exact, or same family by a parent map).
  fixed version  versions marked fixed ("fixed in", "upgrade to") against CPE "up to (excluding)" bounds.
  relations      in-sentence SEC_* edges per description by pattern; share of security mentions with at least one.
Posts and linked pages (06_DMU v5 graphs): one entity set, two attribution rules
  v4 document    every entity of a document that names the target (the v4 F1 anchor)
  v5 scope       S3 scope says the entity is about the target (by method)
  checks         SOFTWARE matches a target CPE product; access class equals target AV; impact class consistent with target C/I/A.
Writes report/security_eval.json, report/security_eval.md and report/relation_review_sample.tsv.
"""
import collections, gzip, json, os, random, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
B4 = os.path.join(HERE, '..', '07_tpg_v4'); sys.path.insert(0, B4)
import answer_key as AK
import evaluate_correctness as EC
import v5_builder as V5

COARSE = {'rce': 'rce', 'dos': 'dos', 'info_disclosure': 'info', 'data_breach': 'info', 'data_exposure': 'info', 'integrity': 'integrity',
          'privesc': 'privesc', 'auth_bypass': 'bypass', 'unauthorized_access': 'bypass', 'spoofing': 'integrity'}
PARENT = {79: 74, 80: 79, 83: 79, 87: 79, 89: 74, 564: 89, 77: 74, 78: 77, 88: 77, 94: 74, 95: 94, 917: 74, 1336: 94, 90: 74, 643: 74, 943: 74,
          119: 118, 120: 119, 121: 119, 122: 119, 125: 119, 787: 119, 788: 119, 805: 119, 131: 119, 680: 119, 823: 119, 824: 119, 129: 119,
          190: 682, 191: 682, 369: 682, 22: 706, 23: 22, 35: 22, 36: 22, 59: 706, 73: 22, 98: 94, 284: 284, 285: 284, 862: 285, 863: 285,
          639: 285, 287: 284, 306: 287, 288: 287, 290: 287, 294: 287, 307: 287, 798: 287, 259: 798, 321: 798, 269: 284, 266: 269, 250: 269,
          732: 284, 276: 732, 200: 200, 209: 200, 532: 200, 497: 200, 359: 200, 538: 200, 312: 200, 319: 200, 400: 400, 770: 400, 674: 400,
          1333: 400, 834: 400, 835: 834, 401: 400, 772: 400, 416: 416, 415: 416, 476: 476, 362: 362, 367: 362, 352: 352, 918: 918, 611: 611,
          776: 611, 502: 502, 434: 434, 601: 601, 444: 444, 113: 74, 93: 74, 1321: 915, 915: 915, 843: 704, 20: 20, 1284: 20, 129: 20,
          295: 295, 297: 295, 327: 327, 326: 327, 328: 327, 330: 330, 338: 330, 693: 693, 358: 693, 358: 358, 665: 665, 457: 665, 908: 665,
          909: 665, 754: 754, 755: 754, 404: 404, 667: 362, 427: 427, 426: 427, 613: 613, 384: 613, 1021: 1021, 1236: 74, 117: 74}
ACCESS = {'remote': 'N', 'network': 'N', 'adjacent_network': 'A', 'local': 'L', 'physical': 'P'}


def fam(c):
    seen = set()
    while c in PARENT and c not in seen and PARENT[c] != c: seen.add(c); c = PARENT[c]
    return c


def cwe_num(s):
    m = re.fullmatch(r'CWE-(\d+)', s or ''); return int(m.group(1)) if m else None


def consistent(cls, cv):
    C, I, A = cv.get('C'), cv.get('I'), cv.get('A')
    return {'rce': C == 'H' or I == 'H', 'dos': A not in ('N', None), 'info': C not in ('N', None), 'integrity': I not in ('N', None),
            'privesc': 'H' in (C, I, A), 'bypass': C not in ('N', None) or I not in ('N', None)}.get(cls)


def sec_entities(g):
    return [n for n in g['vertices'] if n['label'] == 'ENTITY' and n['properties'].get('ENTITY_TYPE') in V5.SECURITY]


def access_of(n, system):
    p = n['properties']
    if system == 'v3': return ACCESS.get(p.get('DOMAIN_TYPE'))
    return p['EXTRA'].get('cvss_av')


def describe_D(g, system, k):
    text = g['metadata']['source_text']
    ents = sorted(sec_entities(g), key=EC.span if hasattr(EC, 'span') else (lambda n: n['properties']['CHAR_START']))
    ents = [n for n in ents if n['properties']['EXTRA'].get('source_text_type') == 'D']
    out = {}
    cv = k.get('cvss') or {}
    # access class
    acc = [access_of(n, system) for n in sorted(ents, key=lambda n: n['properties']['CHAR_START']) if n['properties'].get('ENTITY_TYPE') == 'ATTACK_VECTOR']
    acc = [a for a in acc if a]
    if cv.get('AV'):
        out['av_gold'] = 1; out['av_pred'] = int(bool(acc)); out['av_correct'] = int(bool(acc) and acc[0] == cv['AV'])
        out['av_mentions'] = len(acc); out['av_mentions_correct'] = sum(a == cv['AV'] for a in acc)
    # impact classes
    cls = sorted({COARSE.get(n['properties'].get('DOMAIN_TYPE')) for n in ents if n['properties'].get('ENTITY_TYPE') == 'IMPACT'} - {None})
    if cv.get('C'):
        out['imp_gold'] = 1; out['imp_pred'] = int(bool(cls))
        for c in cls: out[f'imp_{c}_n'] = 1; out[f'imp_{c}_ok'] = int(bool(consistent(c, cv)))
        imply = {'C': {'info', 'rce', 'privesc'}, 'I': {'integrity', 'rce', 'privesc'}, 'A': {'dos', 'rce'}}
        for dim, s in imply.items():
            if cv.get(dim) == 'H': out[f'cia_{dim}_high'] = 1; out[f'cia_{dim}_found'] = int(bool(s & set(cls)))
    # weakness family
    gold = {cwe_num(x) for x in k.get('cwe', [])} - {None}
    fams = []
    for n in ents:
        if n['properties'].get('ENTITY_TYPE') in ('VULN_TYPE', 'CWE_ID'):
            f = n['properties']['EXTRA'].get('cwe_family') if system != 'v3' else None
            fams.append(f or V5.weakness_family(n['properties']['TEXT']))
    nums = {cwe_num(f) for f in fams} - {None}
    if gold:
        out['cwe_gold'] = 1; out['cwe_pred'] = int(bool(nums)); out['cwe_unmapped_phrase'] = int(bool(fams) and not nums)
        out['cwe_exact'] = int(bool(nums & gold)); out['cwe_family'] = int(bool({fam(x) for x in nums} & {fam(x) for x in gold}))
    # fixed versions
    nodes = {n['id']: n for n in g['vertices']}
    fixed = {e['inV'] for e in g['edges'] if e['label'] == 'SEC_HAS_VERSION' and e['properties']['EXTRA'].get('version_operator') == 'fixed'}
    rows = [r for r in k['cpes'] if r['vulnerable']]
    for v in fixed:
        cvv = EC.canon(nodes[v]['properties']['TEXT'])
        out['fixed_n'] = out.get('fixed_n', 0) + 1
        out['fixed_ok'] = out.get('fixed_ok', 0) + int(any(EC.canon(x) == cvv and a == 'up to' and b == 'excluding' for r in rows for a, b, x in r['bounds']))
    # relations
    sec = [e for e in g['edges'] if e['label'].startswith('SEC_')]
    insent = [e for e in sec if 'sentence_id' in e['properties']['EXTRA']]
    out['sec_insentence'] = len(insent); out['sec_all'] = len(sec)
    for e in insent: out['rel_' + e['label'] + ':' + (e['properties']['EXTRA'].get('pattern') or e['properties']['EXTRA'].get('method', '?'))] = out.get('rel_' + e['label'] + ':' + (e['properties']['EXTRA'].get('pattern') or e['properties']['EXTRA'].get('method', '?')), 0) + 1
    touched = {x for e in insent for x in (e['outV'], e['inV'])}
    nv = [n for n in ents if n['properties'].get('ENTITY_TYPE') not in ('VERSION', 'HARDWARE_VERSION')]
    out['ent_nonversion'] = len(nv); out['ent_touched'] = sum(n['id'] in touched for n in nv)
    for n in nv:
        t = n['properties']['ENTITY_TYPE']; out['ent_' + t] = out.get('ent_' + t, 0) + 1; out['touch_' + t] = out.get('touch_' + t, 0) + int(n['id'] in touched)
    return out


def scope_posts(g, k):
    cv = k.get('cvss') or {}
    rows = [r for r in k['cpes'] if r['vulnerable']]
    target_docs = {n['properties']['DOC_IDX'] for n in g['vertices'] if n['label'] == 'ENTITY' and n['properties']['EXTRA'].get('target_cve')}
    out = collections.Counter()
    for n in sec_entities(g):
        p = n['properties']; ex = p['EXTRA']; src = ex.get('source_text_type')
        if src == 'D' or 'v5_scope' not in ex: continue
        t = p['ENTITY_TYPE']; v4 = p['DOC_IDX'] in target_docs; sc = ex['v5_scope']; v5 = sc['target']
        check = None
        if t == 'SOFTWARE' and rows: check = any(EC.sw_match(p['TEXT'], r) for r in rows)
        elif t == 'ATTACK_VECTOR' and ex.get('cvss_av') and cv.get('AV'): check = ex['cvss_av'] == cv['AV']
        elif t == 'IMPACT' and COARSE.get(p.get('DOMAIN_TYPE')) and cv.get('C'): check = bool(consistent(COARSE[p['DOMAIN_TYPE']], cv))
        if check is None: continue
        for rule, on in (('v4_document', v4), ('v5_scope', v5)):
            out[(t, rule, 'attributed')] += on; out[(t, rule, 'attributed_ok')] += on and check
        out[(t, 'all', 'mentions')] += 1; out[(t, 'all', 'ok')] += check
        out[(t, 'v5_method:' + sc['method'], 'attributed')] += v5; out[(t, 'v5_method:' + sc['method'], 'attributed_ok')] += v5 and check
        out[(t, 'v5_method:' + sc['method'], 'seen')] += 1
        out[(t, src, 'mentions')] += 1
    # version links whose software names a target CPE product: does the version fit that product's CPE versions/ranges?
    nodes = {n['id']: n for n in g['vertices']}
    for e in g['edges']:
        if e['label'] != 'SEC_HAS_VERSION': continue
        a, b = nodes[e['outV']], nodes[e['inV']]
        if a['properties'].get('ENTITY_TYPE') != 'SOFTWARE': continue
        match = [r for r in rows if EC.sw_match(a['properties']['TEXT'], r)]
        if not match: continue
        where = 'D' if a['properties']['EXTRA'].get('source_text_type') == 'D' else 'post/page'
        m = e['properties']['EXTRA'].get('method', '?')
        ok = any(EC.vmatch(b['properties']['TEXT'], r) is not None for r in match)
        out[('VERSION_PAIR', f'{where}:{m}', 'n')] += 1; out[('VERSION_PAIR', f'{where}:{m}', 'ok')] += ok
    return out


def boot(vals, draws=2000, seed=6029):
    """Percentile 95% interval of a ratio sum(num)/sum(den) over CVE resamples; vals = [(num, den)]."""
    if not vals: return None
    rnd = random.Random(seed); n = len(vals); res = []
    for _ in range(draws):
        s = [vals[rnd.randrange(n)] for _ in range(n)]
        d = sum(b for a, b in s); res.append(sum(a for a, b in s) / d if d else 0)
    res.sort(); return round(res[int(.025 * draws)], 4), round(res[int(.975 * draws)], 4)


def ratio(per, num, den, with_ci=True):
    vals = [(x.get(num, 0), x.get(den, 0)) for x in per if x.get(den, 0)]
    d = sum(b for a, b in vals)
    if not d: return None
    r = {'value': round(sum(a for a, b in vals) / d, 4), 'num': sum(a for a, b in vals), 'den': d}
    if with_ci: r['ci95'] = boot(vals)
    return r


def main():
    key = json.load(gzip.open(f'{B4}/answer_key.json.gz'))
    idx = json.load(open(f'{AK.CACHE}/variants/01_D/index.json'))
    systems = ['v3', 'v5']
    per = {s: {} for s in systems}
    for c in sorted(key):
        if idx[c]['split'] == 'test': continue
        p5 = f'{HERE}/graphs/01_D/v5/{c}.json.gz'
        if not os.path.exists(p5): continue
        per['v5'][c] = describe_D(json.load(gzip.open(p5)), 'v5', key[c])
        per['v3'][c] = describe_D(EC.load('v3', c, idx), 'v3', key[c])
    res = {}
    for split, folds in (('development folds 1-2', (1, 2)), ('held-out fold 3', (3,))):
        cves = [c for c in per['v5'] if key[c]['fold'] in folds]
        R = res[split] = {'cves': len(cves)}
        for s in systems:
            P = [per[s][c] for c in cves]; r = R[s] = {}
            r['access coverage (CVEs with AV)'] = ratio(P, 'av_pred', 'av_gold')
            r['access accuracy (first class = CVSS AV)'] = ratio(P, 'av_correct', 'av_pred')
            r['access mention precision'] = ratio(P, 'av_mentions_correct', 'av_mentions')
            r['impact coverage'] = ratio(P, 'imp_pred', 'imp_gold')
            for cl in ('rce', 'dos', 'info', 'integrity', 'privesc', 'bypass'):
                r[f'impact {cl} consistent with C/I/A'] = ratio(P, f'imp_{cl}_ok', f'imp_{cl}_n', False)
            for dim in 'CIA': r[f'high {dim} found by an implying impact'] = ratio(P, f'cia_{dim}_found', f'cia_{dim}_high', False)
            r['weakness coverage (mapped to a CWE)'] = ratio(P, 'cwe_pred', 'cwe_gold')
            r['weakness exact CWE (of mapped)'] = ratio(P, 'cwe_exact', 'cwe_pred')
            r['weakness same family (of mapped)'] = ratio(P, 'cwe_family', 'cwe_pred')
            r['fixed versions = CPE up-to-excluding bound'] = ratio(P, 'fixed_ok', 'fixed_n', False)
            r['security mentions with an in-sentence SEC edge'] = ratio(P, 'ent_touched', 'ent_nonversion')
            for t in ('SOFTWARE', 'VULN_TYPE', 'IMPACT', 'ATTACK_VECTOR', 'CODE_ELEMENT', 'REMEDIATION'):
                r[f'  {t} mentions linked in-sentence'] = ratio(P, f'touch_{t}', f'ent_{t}', False)
            r['in-sentence SEC edges per description'] = round(sum(x.get('sec_insentence', 0) for x in P) / len(P), 3)
            rel = collections.Counter()
            for x in P:
                for kk, v in x.items():
                    if kk.startswith('rel_'): rel[kk[4:]] += v
            r['in-sentence edges by label:pattern'] = dict(rel.most_common())
    # posts and linked pages
    dmu = f'{HERE}/graphs/06_DMU/v5'
    post = {}
    if os.path.isdir(dmu):
        for f in sorted(os.listdir(dmu)):
            c = f[:-8]
            if f.endswith('.json.gz') and c in key: post[c] = scope_posts(json.load(gzip.open(f'{dmu}/{f}')), key[c])
        for split, folds in (('development folds 1-2', (1, 2)), ('held-out fold 3', (3,))):
            cves = [c for c in post if key[c]['fold'] in folds]
            R = res.setdefault(split, {}).setdefault('posts and linked pages', {'records': len(cves)})
            for t in ('SOFTWARE', 'ATTACK_VECTOR', 'IMPACT'):
                rows = {}
                base = [(post[c][(t, 'all', 'ok')], post[c][(t, 'all', 'mentions')]) for c in cves if post[c][(t, 'all', 'mentions')]]
                rows['base rate (all non-description mentions)'] = {'value': round(sum(a for a, b in base) / max(1, sum(b for a, b in base)), 4), 'den': sum(b for a, b in base)}
                for rule in ('v4_document', 'v5_scope'):
                    vals = [(post[c][(t, rule, 'attributed_ok')], post[c][(t, rule, 'attributed')]) for c in cves if post[c][(t, rule, 'attributed')]]
                    d = sum(b for a, b in vals)
                    hit_all = sum(post[c][(t, 'all', 'ok')] for c in cves)
                    rows[rule] = {'precision': round(sum(a for a, b in vals) / d, 4) if d else None, 'attributed': d,
                                  'recall_of_matching_mentions': round(sum(a for a, b in vals) / hit_all, 4) if hit_all else None,
                                  'ci95': boot(vals)}
                meth = collections.Counter()
                for c in cves:
                    for kk, v in post[c].items():
                        if kk[0] == t and kk[1].startswith('v5_method:'): meth[(kk[1][10:], kk[2])] += v
                rows['v5 by method'] = {m: {'seen': meth[(m, 'seen')], 'to_target': meth[(m, 'attributed')],
                                            'precision': round(meth[(m, 'attributed_ok')] / meth[(m, 'attributed')], 4) if meth[(m, 'attributed')] else None}
                                        for m in sorted({m for m, _ in meth})}
                R[t] = rows
            vp = collections.Counter()
            for c in cves:
                for kk, v in post[c].items():
                    if kk[0] == 'VERSION_PAIR': vp[(kk[1], kk[2])] += v
            R['version pairs with a target-product software (version fits its CPE)'] = {
                m: {'pairs': vp[(m, 'n')], 'precision': round(vp[(m, 'ok')] / vp[(m, 'n')], 4)} for m in sorted({m for m, _ in vp}) if vp[(m, 'n')]}
    os.makedirs(f'{HERE}/report', exist_ok=True)
    json.dump(res, open(f'{HERE}/report/security_eval.json', 'w'), indent=1, default=str)
    md = ['# Security layer against NVD', '']
    for split, R in res.items():
        md += [f'## {split} ({R.get("cves", "?")} descriptions)', '', '| metric | v3 production | v5 |', '|---|---|---|']
        for m in R.get('v3', {}):
            a, b = R['v3'][m], R['v5'][m]
            fm = lambda x: '' if x is None else (f"{x['value']:.3f} ({x['num']}/{x['den']})" + (f" [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}]" if x.get('ci95') else '') if isinstance(x, dict) and 'value' in x else str(x)[:300])
            md.append(f'| {m} | {fm(a)} | {fm(b)} |')
        if 'posts and linked pages' in R:
            md += ['', f"### posts and linked pages ({R['posts and linked pages']['records']} records)", '']
            for t, rows in R['posts and linked pages'].items():
                if t == 'records': continue
                md.append(f'**{t}**: ' + json.dumps(rows, default=str))
                md.append('')
        md.append('')
    open(f'{HERE}/report/security_eval.md', 'w').write('\n'.join(md))
    print('\n'.join(md))


def review_sample(n_per=25, seed=6029):
    """Random in-sentence relation edges per pattern (development folds, descriptions and posts) for an independent review."""
    key = json.load(gzip.open(f'{B4}/answer_key.json.gz'))
    rnd = random.Random(seed); pool = collections.defaultdict(list)
    for view in ('01_D', '06_DMU'):
        d = f'{HERE}/graphs/{view}/v5'
        if not os.path.isdir(d): continue
        files = sorted(f for f in os.listdir(d) if f.endswith('.json.gz') and key.get(f[:-8], {}).get('fold') in (1, 2))
        rnd.shuffle(files)
        for f in files[:1500]:
            g = json.load(gzip.open(f'{d}/{f}')); nodes = {n['id']: n for n in g['vertices']}; text = g['metadata']['source_text']
            for e in g['edges']:
                ex = e['properties'].get('EXTRA', {})
                if not e['label'].startswith('SEC_') or not ex.get('method', '').startswith('v5_'): continue
                if 'sentence_id' not in ex: continue
                a, b = nodes[e['outV']], nodes[e['inV']]
                src = 'description' if b['properties']['EXTRA'].get('source_text_type') == 'D' else 'post/page'
                s0, s1 = ex['char_start'], ex['char_end']
                marks = sorted([(a['properties']['CHAR_START'], '[[1:'), (a['properties']['CHAR_END'], ']]'), (b['properties']['CHAR_START'], '[[2:'), (b['properties']['CHAR_END'], ']]')], key=lambda x: -x[0])
                st = text
                for pos, m in marks: st = st[:pos] + m + st[pos:]
                shift = sum(len(m) for pos, m in marks if pos < s0)
                sentence = st[s0 + shift: s1 + shift + sum(len(m) for pos, m in marks if s0 <= pos <= s1)]
                pool[(e['label'], ex.get('pattern'), src)].append((f[:-8], e['label'], ex.get('pattern'), src,
                    f"{a['properties']['ENTITY_TYPE']}: {a['properties']['TEXT']}", f"{b['properties']['ENTITY_TYPE']}: {b['properties']['TEXT']}",
                    ' '.join(re.sub(r'[\x00-\x1f\x7f]', ' ', sentence).split())[:700]))
    rows = []
    for k in sorted(pool, key=str):
        items = pool[k]; rnd.shuffle(items); rows += items[:n_per]
    with open(f'{HERE}/report/relation_review_sample.tsv', 'w') as f:
        f.write('id\tcve\tlabel\tpattern\tsource\tentity_1\tentity_2\tsentence\n')
        for i, r in enumerate(rows): f.write(f'{i}\t' + '\t'.join(x.replace('\t', ' ') for x in r) + '\n')
    print(len(rows), 'review rows;', {str(k): len(v) for k, v in pool.items()})


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'review': review_sample()
    else: main()
