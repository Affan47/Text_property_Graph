"""Smoke test of the v5 security layer on chosen records: build, validate, and print security nodes and SEC_* edges.
Usage: python smoke.py <view> <CVE> [<CVE> ...]      view: 01_D | 04_DM | 05_DU | 06_DMU   (training/validation records only)
Writes samples/<CVE>_<view>.txt and the graph samples/<CVE>_<view>.json.gz.
"""
import collections, gzip, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '07_tpg_v4'))
import v4_builder  # noqa: sets sys.path for project code
import v5_builder as V5
from v4_builder import span

CACHE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'EPSS_TPG/01_tpg/05_workspace/01_reddit/01_combined_securebert2_v3/full'))


def describe(g, max_rel=80):
    nodes = {n['id']: n for n in g['vertices']}
    out = []
    lab = lambda n: (f"{n['label']}" if n['label'] in ('DOCUMENT',) else
                     f"{n['properties'].get('ENTITY_TYPE')}[{n['properties'].get('DOMAIN_TYPE')}]{'@' + n['properties']['EXTRA'].get('source_text_type', '') if n['label'] == 'ENTITY' else '(concept)'} {n['properties']['TEXT'][:60]!r}")
    ents = [n for n in g['vertices'] if n['label'] == 'ENTITY' and n['properties'].get('ENTITY_TYPE') in V5.SECURITY]
    out.append(f'security entities: {len(ents)}')
    for n in sorted(ents, key=lambda n: (n['properties']['DOC_IDX'], span(n)))[:60]:
        ex = n['properties']['EXTRA']; sc = ex.get('v5_scope', {})
        out.append(f"  {lab(n)}  role={ex.get('av_role', '')} scope={sc.get('cves')} {sc.get('method', '')} {ex.get('v5_method', '')}")
    sec = [e for e in g['edges'] if e['label'].startswith('SEC_')]
    out.append(f'SEC edges: {len(sec)}  ' + str(collections.Counter((e['label'], e['properties']['EXTRA'].get('pattern') or e['properties']['EXTRA'].get('method')) for e in sec).most_common()))
    for e in sec[:max_rel]:
        ex = e['properties']['EXTRA']
        out.append(f"  {lab(nodes[e['outV']])} -{e['label']}-> {lab(nodes[e['inV']])}  [{ex.get('pattern') or ex.get('method')}; {ex.get('predicate', '')}; {ex.get('polarity')}/{ex.get('modality')}]")
    return '\n'.join(out)


def main(view, cves):
    import torch; torch.set_num_threads(4)
    plan = json.load(gzip.open(f'{CACHE}/plan.json.gz'))['entries']
    idx = json.load(open(f'{CACHE}/variants/{view}/index.json'))
    b = V5.make_builder('en_core_web_trf')
    os.makedirs(f'{HERE}/samples', exist_ok=True)
    for c in cves:
        x = idx[c]; assert x['split'] != 'test', 'test split is never built here'
        log = collections.Counter()
        g = V5.build_v5(b, x['object_key'], plan[x['object_key']], log)
        txt = f"##### {c} {view}\n{g['metadata']['source_text'][:1500]}\n\nlog: {dict(log)}\n" + describe(g)
        open(f'{HERE}/samples/{c}_{view}.txt', 'w').write(txt)
        json.dump(g, gzip.open(f'{HERE}/samples/{c}_{view}.json.gz', 'wt'))
        print(txt[:6000]); print()


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
