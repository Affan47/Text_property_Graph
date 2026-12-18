"""Population schema profile of Text Property Graphs, production v3 (cache) versus v4 (round-2 builder, trf, no dictionary).

Groups of Reddit records (training and validation split only, seed 6029): D 400 descriptions; DM 400 records that have
Reddit posts (view 04_DM); DU 300 records that have linked-page summaries (05_DU); DMU all records with both (06_DMU).
Per builder and group: node and edge composition, (edge, source label, target label) triples, entity types, property
coverage and value vocabularies, and message flow: the graph model sums messages along the stored edge direction
(outV -> inV) over two layers, so for each node label we record what it receives and how many nodes receive nothing.
Writes report/schema_profile.json and v4 graphs under population/<group>/.
"""
import collections, gzip, json, os, random, sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '07_tpg_v4'))
CACHE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'EPSS_TPG/01_tpg/05_workspace/01_reddit/01_combined_securebert2_v3/full'))
GROUPS = {'D': ('01_D', set(), 400), 'DM': ('04_DM', {'M'}, 400), 'DU': ('05_DU', {'U'}, 300), 'DMU': ('06_DMU', {'M', 'U'}, 10 ** 6)}
VOCAB = {'DEP_LABEL', 'SRL_LABEL', 'RST_LABEL', 'ENTITY_REL_TYPE', 'relation', 'marker', 'topic_relevance', 'version_operator', 'method', 'anchor', 'preposition_lemma'}
STATE = {}


def pick():
    plan = json.load(gzip.open(f'{CACHE}/plan.json.gz'))['entries']; out = {}
    for grp, (view, need, n) in GROUPS.items():
        idx = json.load(open(f'{CACHE}/variants/{view}/index.json')); cands = []
        for c, x in sorted(idx.items()):
            if not x.get('object_key') or x['split'] == 'test': continue
            src = {('U' if s['source'] in 'GN' else s['source']) for s in plan[x['object_key']]['spans']}
            if need <= src and (need or src == {'D'}): cands.append((c, x['object_key']))
        random.seed(6029); out[grp] = sorted(random.sample(cands, min(n, len(cands))))
    return out, plan


def init():
    import torch; torch.set_num_threads(2)
    import v4_builder as V
    STATE['V'], STATE['b'] = V, V.make_builder('en_core_web_trf')


def build(job):
    grp, c, key, entry = job
    path = f'{HERE}/population/{grp}/{c}.json.gz'
    if not os.path.exists(path):
        try: g = STATE['V'].build_v4(STATE['b'], key, entry, collections.Counter())
        except Exception as ex: return c, f'{type(ex).__name__}: {ex}'[:200]
        json.dump(g, gzip.open(path + '.tmp', 'wt')); os.replace(path + '.tmp', path)
    return c, None


def profile(graphs):
    P = collections.defaultdict(collections.Counter)
    for g in graphs:
        nodes = {n['id']: n for n in g['vertices']}
        P['graph']['n'] += 1; P['graph']['nodes'] += len(g['vertices']); P['graph']['edges'] += len(g['edges'])
        nl = collections.Counter(n['label'] for n in g['vertices'])
        for k, v in nl.items(): P['node_count'][k] += v; P['node_graphs'][k] += 1
        for k in set(n['properties'].get('ENTITY_TYPE') for n in g['vertices'] if n['label'] == 'ENTITY'): P['entity_graphs'][k] += 1
        for n in g['vertices']:
            if n['label'] == 'ENTITY': P['entity_count'][n['properties'].get('ENTITY_TYPE')] += 1
            for k, v in n['properties'].items():
                P['node_prop'][(n['label'], k)] += v not in (None, '', [], {})
            for k, v in n['properties'].get('EXTRA', {}).items(): P['node_prop'][(n['label'], 'EXTRA.' + k)] += v not in (None, '', [], {}, False)
        indeg, inby = collections.Counter(), collections.defaultdict(collections.Counter)
        trip = collections.Counter()
        for e in g['edges']:
            a, b = nodes[e['outV']], nodes[e['inV']]; t = (e['label'], a['label'], b['label']); trip[t] += 1
            indeg[e['inV']] += 1; P['in_by'][(b['label'], e['label'], a['label'])] += 1; P['out_by'][(a['label'], e['label'], b['label'])] += 1
            props = dict(e['properties']); props.update({k: v for k, v in e['properties'].get('EXTRA', {}).items()})
            for k, v in props.items():
                if k == 'EXTRA': continue
                P['edge_prop'][(e['label'], k)] += v not in (None, '', [], {}, False)
                if k in VOCAB and v not in (None, ''): P['vocab'][(e['label'], k, str(v)[:30])] += 1
        for t, v in trip.items(): P['triple_count'][t] += v; P['triple_graphs'][t] += 1
        for n in g['vertices']:
            P['zero_in'][n['label']] += indeg[n['id']] == 0
        # two-layer receptive field (directed, along outV -> inV) of ENTITY nodes and of the root
        rev = collections.defaultdict(set)
        for e in g['edges']: rev[e['inV']].add(e['outV'])
        for n in g['vertices']:
            if n['label'] in ('ENTITY', 'DOCUMENT', 'SENTENCE', 'TOKEN'):
                one = rev[n['id']]; two = set().union(*(rev[i] for i in one)) if one else set()
                field = (one | two) - {n['id']}
                P['field_sum'][n['label']] += len(field)
                P['field_has_entity'][n['label']] += any(nodes[i]['label'] == 'ENTITY' for i in field)
    return P


def flatten(P):
    out = {}
    for k, c in P.items(): out[k] = [[list(x) if isinstance(x, tuple) else x, v] for x, v in c.most_common()]
    return out


if __name__ == '__main__':
    groups, plan = pick()
    print({g: len(v) for g, v in groups.items()}, flush=True)
    jobs = []
    for grp, items in groups.items():
        os.makedirs(f'{HERE}/population/{grp}', exist_ok=True)
        jobs += [(grp, c, k, plan[k]) for c, k in items]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 24, initializer=init) as ex:
        fails = {c: err for c, err in ex.map(build, jobs, chunksize=4) if err}
    print('v4 build failures', len(fails), list(fails.items())[:5], flush=True)
    res = {'groups': {g: [c for c, _ in v] for g, v in groups.items()}, 'failures': fails, 'profile': {}}
    for grp, items in groups.items():
        ok = [(c, k) for c, k in items if c not in fails]
        v3 = (json.load(gzip.open(f'{CACHE}/objects/{k}/graph.json.gz')) for c, k in ok)
        v4 = (json.load(gzip.open(f'{HERE}/population/{grp}/{c}.json.gz')) for c, k in ok)
        res['profile'][grp] = {'v3': flatten(profile(v3)), 'v4': flatten(profile(v4))}
        print('profiled', grp, len(ok), flush=True)
    os.makedirs(f'{HERE}/report', exist_ok=True)
    json.dump(res, open(f'{HERE}/report/schema_profile.json', 'w'))
