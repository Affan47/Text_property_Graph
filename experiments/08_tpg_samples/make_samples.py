"""Sample Text Property Graphs for four text types, production v3 (cached) and v4 (round-2 builder), with readable dumps.

Samples (training split, graphs only, no outcome data):
  1 D     CVE-2020-21365  one-sentence description
  2 D     CVE-2017-20061  multi-sentence description (VulDB style)
  3 DM    CVE-2022-1232   description + Reddit post that names the CVE
  4 DMU   CVE-2022-29383  description + Reddit post + GitHub summary (G) + other linked-page summary (N)
Writes samples/<n>_<CVE>_<view>/{v3,v4}.json.gz, {v3,v4}.md (structured dump), {v3,v4}_edges.tsv (every edge).
"""
import collections, gzip, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '07_tpg_v4'))
import v4_builder as V

CACHE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'EPSS_TPG/01_tpg/05_workspace/01_reddit/01_combined_securebert2_v3/full'))
SAMPLES = [(1, 'CVE-2020-21365', '01_D'), (2, 'CVE-2017-20061', '01_D'), (3, 'CVE-2022-1232', '04_DM'), (4, 'CVE-2022-29383', '06_DMU')]
SOURCE_NAME = {'D': 'NVD description', 'M': 'Reddit post', 'G': 'GitHub summary', 'N': 'other linked-page summary'}


def short(t, n=70):
    t = ' '.join(str(t).split()); return t if len(t) <= n else t[:n - 1] + '…'


def name(n):
    p = n['properties']
    if n['label'] == 'DOCUMENT': return f"#{n['id']} DOCUMENT(root)"
    typ = f"/{p['ENTITY_TYPE']}" if n['label'] == 'ENTITY' else ''
    return f"#{n['id']} {n['label']}{typ} \"{short(p.get('TEXT', ''), 40)}\""


def edge_props(e):
    p = e['properties']; ex = p.get('EXTRA', {})
    keep = {k: p[k] for k in ('DEP_LABEL', 'SRL_LABEL', 'RST_LABEL', 'ENTITY_REL_TYPE') if p.get(k)}
    for k in ('relation', 'marker', 'topic_relevance', 'version_operator', 'method', 'anchor', 'preposition_lemma', 'agent_object',
              'concatenation_boundary', 'cross_sentence', 'polarity', 'modality'):
        if ex.get(k) not in (None, '', False): keep[k] = ex[k]
    return keep


def dump(g, title):
    nodes = {n['id']: n for n in g['vertices']}; P = lambda i: nodes[i]['properties']
    out, inn = collections.defaultdict(list), collections.defaultdict(list)
    for e in g['edges']: out[e['outV']].append(e); inn[e['inV']].append(e)
    L = [f'# {title}', '', f"{len(g['vertices'])} nodes, {len(g['edges'])} edges.", '']
    meta = g['metadata']
    L += ['## Source documents', '', '| doc | type | chars | text |', '|---|---|---|---|']
    for i, d in enumerate(meta['combined_text']['spans']):
        L.append(f"| {i} | {d['source']} ({SOURCE_NAME.get(d['source'], '')}) | {d['start']}-{d['end']} | {short(meta['source_text'][d['start']:d['end']], 160)} |")
    nl = collections.Counter(n['label'] for n in g['vertices'])
    et = collections.Counter(n['properties'].get('ENTITY_TYPE') for n in g['vertices'] if n['label'] == 'ENTITY')
    pairs = collections.Counter((e['label'], nodes[e['outV']]['label'], nodes[e['inV']]['label']) for e in g['edges'])
    L += ['', '## Node counts', '', ' | '.join(f'{k} {v}' for k, v in nl.most_common()), '', 'Entity types: ' + (', '.join(f'{k} {v}' for k, v in et.most_common()) or 'none'),
          '', '## Edge counts (label: source label → target label)', '', '| edge | source → target | n |', '|---|---|---|']
    L += [f'| {a} | {b} → {c} | {n} |' for (a, b, c), n in pairs.most_common()]
    root = next(n for n in g['vertices'] if n['label'] == 'DOCUMENT')
    L += ['', '## Root', '', f"- {name(root)} children: " + ', '.join(f"{e['label']}→{nodes[e['inV']]['label']}" for e in out[root['id']][:3]) +
          f" … ({len(out[root['id']])} outgoing: " + ', '.join(f'{k} {v}' for k, v in collections.Counter((e['label'], nodes[e['inV']]['label']) for e in out[root['id']]).items()) + ')']
    sents = sorted((n for n in g['vertices'] if n['label'] == 'SENTENCE'), key=lambda n: n['properties']['CHAR_START'])
    paras = {n['id']: n for n in g['vertices'] if n['label'] == 'PARAGRAPH'}
    L += ['', '## Sentences (hierarchy DOCUMENT → PARAGRAPH → SENTENCE → members)', '']
    for s in sents:
        sp = s['properties']; par = [e['outV'] for e in inn[s['id']] if e['label'] == 'CONTAINS' and e['outV'] in paras]
        L += [f"### {name(s)}", f"doc {sp['DOC_IDX']} ({sp['EXTRA'].get('source_text_type')}), sentence {sp['SENT_IDX']}, paragraph node {par}", '',
              '> ' + short(sp['TEXT'], 600), '']
        members = collections.defaultdict(list)
        for e in out[s['id']]:
            if e['label'] == 'CONTAINS': members[nodes[e['inV']]['label']].append(nodes[e['inV']])
        toks = sorted(members.get('TOKEN', []), key=lambda n: n['properties']['CHAR_START'])
        heads = {}
        for t in toks:
            for e in g['edges'] if False else out[t['id']]:
                if e['label'] == 'DEP': heads[e['inV']] = (t['id'], e['properties'].get('DEP_LABEL'))
        L.append('- **tokens** (`id text POS dep←head`): ' + '  '.join(
            f"`{t['id']} {t['properties']['TEXT']} {t['properties'].get('POS')} {heads.get(t['id'], (None, t['properties'].get('DEP_REL')))[1]}←{heads.get(t['id'], ('root',))[0]}`" for t in toks))
        for lab in ('NOUN_PHRASE', 'VERB_PHRASE', 'CLAUSE', 'ENTITY', 'PREDICATE'):
            items = sorted(members.get(lab, []), key=lambda n: n['properties']['CHAR_START'])
            if not items: continue
            if lab == 'PREDICATE':
                for pnode in items:
                    args = [(e['properties'].get('SRL_LABEL'), nodes[e['outV']]) for e in inn[pnode['id']] if e['label'] == 'SRL_ARG' and nodes[e['outV']]['label'] == 'ARGUMENT']
                    L.append(f"- **predicate** {name(pnode)}: " + '; '.join(f"{r} = {short(a['properties']['TEXT'], 45)!r}" for r, a in args))
            else:
                L.append(f"- **{lab.lower()}**: " + '; '.join(
                    f"{short(n['properties']['TEXT'], 50)!r}" + (f"/{n['properties']['ENTITY_TYPE']}" if lab == 'ENTITY' else '') +
                    (f" [{len([e for e in out[n['id']] if e['label'] == 'BELONGS_TO'])} tokens]") for n in items))
        tops = [(e['properties'].get('EXTRA', {}).get('topic_relevance'), nodes[e['outV']]) for e in inn[s['id']] if e['label'] == 'DISCOURSE' and nodes[e['outV']]['label'] == 'TOPIC']
        if tops: L.append('- **topics linked (relevance)**: ' + ', '.join(f"{t['properties']['TEXT']} ({r})" for r, t in tops))
        L.append('')
    L += ['## Links between sentences, documents and topics', '']
    for e in g['edges']:
        a, b = nodes[e['outV']], nodes[e['inV']]
        if e['label'] in ('NEXT_SENT', 'NEXT_PARA', 'RST_RELATION') or (e['label'] == 'DISCOURSE' and a['label'] == 'SENTENCE'):
            L.append(f"- {e['label']}: {name(a)} → {name(b)} {edge_props(e) or ''}")
    cross = [e for e in g['edges'] if e['properties'].get('EXTRA', {}).get('concatenation_boundary')]
    L += ['', f'Cross-document reading-order edges: {len(cross)} (' + ', '.join(f"{e['label']}" for e in cross) + ')', '',
          '## Security relations', '']
    sec = [e for e in g['edges'] if e['label'].startswith('SEC_')]
    L += [f"- {name(nodes[e['outV']])} —{e['label']}→ {name(nodes[e['inV']])} {edge_props(e)}" for e in sec] or ['- none']
    tp = [n for n in g['vertices'] if n['label'] == 'TOPIC']
    L += ['', '## Topic nodes', '', ', '.join(f"{n['properties']['TEXT']} ({n['properties'].get('IMPORTANCE')})" for n in tp) or 'none']
    return '\n'.join(L) + '\n'


def edges_tsv(g):
    nodes = {n['id']: n for n in g['vertices']}
    rows = ['edge_id\tlabel\tsrc_id\tsrc_label\tsrc_text\tdst_id\tdst_label\tdst_text\tproperties']
    for e in g['edges']:
        a, b = nodes[e['outV']], nodes[e['inV']]
        rows.append('\t'.join(map(str, [e['id'], e['label'], a['id'], a['label'] + (('/' + a['properties']['ENTITY_TYPE']) if a['label'] == 'ENTITY' else ''),
                                       short(a['properties'].get('TEXT', ''), 60), b['id'], b['label'] + (('/' + b['properties']['ENTITY_TYPE']) if b['label'] == 'ENTITY' else ''),
                                       short(b['properties'].get('TEXT', ''), 60), json.dumps(edge_props(e))])))
    return '\n'.join(rows) + '\n'


if __name__ == '__main__':
    plan = json.load(gzip.open(f'{CACHE}/plan.json.gz'))['entries']
    builder = V.make_builder('en_core_web_trf')
    for n, cve, view in SAMPLES:
        idx = json.load(open(f'{CACHE}/variants/{view}/index.json')); key = idx[cve]['object_key']; entry = plan[key]
        folder = f'{HERE}/samples/{n}_{cve}_{view[3:]}'; os.makedirs(folder, exist_ok=True)
        log = collections.Counter()
        graphs = {'v3': json.load(gzip.open(f'{CACHE}/objects/{key}/graph.json.gz')), 'v4': V.build_v4(builder, key, entry, log)}
        for ver, g in graphs.items():
            json.dump(g, gzip.open(f'{folder}/{ver}.json.gz', 'wt'))
            open(f'{folder}/{ver}.md', 'w').write(dump(g, f'Sample {n}: {cve}, view {view[3:]}, builder {ver}'))
            open(f'{folder}/{ver}_edges.tsv', 'w').write(edges_tsv(g))
        print(n, cve, view, {v: (len(g['vertices']), len(g['edges'])) for v, g in graphs.items()}, dict(log), flush=True)
