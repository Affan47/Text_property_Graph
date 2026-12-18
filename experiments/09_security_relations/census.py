"""Census of the security layer (security ENTITY nodes and SEC_* edges) in production v3 (cache) and v4 graphs.

Same record groups as 08_tpg_samples (training/validation split only, seed 6029): D 400, DM 400, DU 300, DMU 91.
For each builder and group:
  entities   security entity counts by type, and by source document (D description, M posts, G/N linked pages)
  edges      SEC_* edges by (label, method, source type, target type)
  orphans    security entities that no SEC_* edge touches (mention-level anchors F1 excluded and included)
  rules      the ten production rules (tpg/passes/security_relations.py): co-sentence candidate pairs, emitted pairs, and
             why the others were dropped (no source entity of the rule's type in the sentence, ambiguity, trigger)
  cve        CVE_ID mentions by source document and whether they name the record's own CVE
Writes report/census.json and prints a summary.
"""
import collections, gzip, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
S08 = os.path.join(HERE, '..', '08_tpg_samples')
sys.path.insert(0, S08)
from profile_schema import CACHE, pick

SECURITY = ['CVE_ID', 'SOFTWARE', 'VERSION', 'HARDWARE_VERSION', 'VULN_TYPE', 'CWE_ID', 'IMPACT', 'ATTACK_VECTOR',
            'REMEDIATION', 'CODE_ELEMENT', 'SEVERITY']
RULES = [('CVE_ID', 'SOFTWARE', 'AFFECTS'), ('SOFTWARE', 'VERSION', 'HAS_VERSION'), ('CVE_ID', 'CWE_ID', 'CLASSIFIED_AS'),
         ('VULN_TYPE', 'CODE_ELEMENT', 'LOCATED_IN'), ('CVE_ID', 'ATTACK_VECTOR', 'EXPLOITED_BY'),
         ('ATTACK_VECTOR', 'IMPACT', 'CAUSES'), ('CVE_ID', 'REMEDIATION', 'MITIGATED_BY'),
         ('CVE_ID', 'CODE_ELEMENT', 'USES_FUNCTION'), ('ATTACK_VECTOR', 'SOFTWARE', 'THREATENS'), ('CVE_ID', 'SEVERITY', 'HAS_SEVERITY')]


def src_of(n):
    return n['properties'].get('EXTRA', {}).get('source_text_type') or '?'


def census(graphs, C):
    for cve, g in graphs:
        nodes = {n['id']: n for n in g['vertices']}
        ents = {i: n for i, n in nodes.items() if n['label'] == 'ENTITY' and n['properties'].get('ENTITY_TYPE') in SECURITY}
        typ = lambda i: nodes[i]['properties'].get('ENTITY_TYPE') if nodes[i]['label'] == 'ENTITY' else nodes[i]['label']
        C['graph']['n'] += 1
        for i, n in ents.items():
            C['entity'][typ(i)] += 1; C['entity_by_source'][(typ(i), src_of(n))] += 1
        for t in {typ(i) for i in ents}: C['entity_graphs'][t] += 1
        touched, touched_no_anchor = set(), set()
        per_graph = collections.Counter()
        for e in g['edges']:
            if not e['label'].startswith('SEC_'): continue
            x = e['properties'].get('EXTRA', {}); m = x.get('method', '?')
            C['edge'][(e['label'], m, typ(e['outV']), typ(e['inV']))] += 1
            per_graph[e['label']] += 1
            touched |= {e['outV'], e['inV']}
            if x.get('anchor') != 'target': touched_no_anchor |= {e['outV'], e['inV']}
            C['edge_modality'][(e['label'], x.get('polarity'), x.get('modality'))] += 1
            if m == 'dependency_rule': C['predicate'][(e['label'], x.get('predicate'))] += 1
        for k, v in per_graph.items(): C['edge_graphs'][k] += 1
        for i, n in ents.items():
            C['orphan_no_anchor'][typ(i)] += i not in touched_no_anchor
            C['orphan'][typ(i)] += i not in touched
        # rule audit: entities per sentence (CONTAINS sentence -> entity)
        sent_of = {e['inV']: e['outV'] for e in g['edges'] if e['label'] == 'CONTAINS' and nodes[e['outV']]['label'] == 'SENTENCE' and e['inV'] in ents}
        by_sent = collections.defaultdict(lambda: collections.defaultdict(list))
        for i, s in sent_of.items(): by_sent[s][typ(i)].append(i)
        emitted = {(e['outV'], e['inV'], e['label']) for e in g['edges'] if e['label'].startswith('SEC_')}
        for s, groups in by_sent.items():
            for a, b, lab in RULES:
                if b not in groups: continue
                if a not in groups: C['rule'][(lab, 'target type present, no source type in sentence')] += len(groups[b]); continue
                for x in groups[a]:
                    for y in groups[b]:
                        hit = (x, y, 'SEC_' + lab) in emitted
                        amb = len(groups[a]) != 1 or len(groups[b]) != 1
                        C['rule'][(lab, 'emitted' if hit else ('not emitted, ambiguous sentence' if amb else 'not emitted, unique pair'))] += 1
        for i, n in ents.items():
            if typ(i) == 'CVE_ID':
                own = n['properties']['TEXT'].strip().upper() == cve
                C['cve_mention'][(src_of(n), 'own' if own else 'other')] += 1
    return C


def load(paths):
    for cve, p in paths: yield cve, json.load(gzip.open(p))


def main():
    picks, plan = pick()
    out = {}
    for grp, items in picks.items():
        v4 = [(c, f'{S08}/population/{grp}/{c}.json.gz') for c, k in items if os.path.exists(f'{S08}/population/{grp}/{c}.json.gz')]
        v3 = [(c, f'{CACHE}/objects/{k}/graph.json.gz') for c, k in items if os.path.exists(f'{S08}/population/{grp}/{c}.json.gz')]
        for name, paths in (('v3', v3), ('v4', v4)):
            C = census(load(paths), collections.defaultdict(collections.Counter))
            out[f'{grp}/{name}'] = {k: {' | '.join(map(str, kk)) if isinstance(kk, tuple) else kk: v for kk, v in c.most_common()} for k, c in C.items()}
            print(grp, name, dict(C['graph']), flush=True)
    os.makedirs(f'{HERE}/report', exist_ok=True)
    json.dump(out, open(f'{HERE}/report/census.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
