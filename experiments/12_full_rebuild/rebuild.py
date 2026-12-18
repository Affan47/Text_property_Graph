"""FR01 full rebuild of the Reddit within-version v2 fold records with the final TPG (v5, SR01 round 8) and the as-of
product dictionary on descriptions only (AD01 v5ad), in the production compact-cache format.

Records: union of the three folds' optimization/selection/assessment roles (13,378 CVEs, all official train split,
published 2021-12-06 .. 2023-01-02); views 01_D 02_M 03_U 04_DM 05_DU 06_DMU; 17,424 distinct text objects. Texts, spans
and source masks are the production v3 plan entries, unchanged; only the processing identity is new. No validation or
test record is built. Production code and caches are read, never written.

Stages (resumable; each refuses to overwrite a finished object):
  plan     cache/plan.json.gz, cache/variants/<view>/index.json, cache/plan_lock.json
  graphs   v5ad graph -> production graphs.tensors -> compact structure.npz (exact round trip checked), published
           atomically with graph_receipt.json in the production receipt format (CPU workers)
  embed    frozen SecureBERT 2.0 with the production v3 Encoder (same model revision, 1024-subword windows, pooling)
           -> embeddings.npz + embedding_receipt.json + cache/encoder_identity.json (one device per cache)
  verify   for every object: production tpg_combined_v3.cache.load_tensors, graph validation (production validator on
           the graph without v5's S4 layer, then v5's S4 check, exactly as the builder does), tensors equal to the graph,
           pooling layout, and (with --require-embeddings) token-coverage exceptions

    python -B -W ignore rebuild.py plan
    python -B -W ignore rebuild.py graphs --workers 40
    python -B -W ignore rebuild.py embed --device cuda
    python -B -W ignore rebuild.py verify --require-embeddings --workers 40
"""
import argparse, collections, json, os, shutil, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from uuid import uuid4

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                                   # repository checkout
R = ROOT / 'EPSS_TPG'
for p in ('01_tpg/01_core', '01_tpg/10_extensions', '02_prediction/01_package'): sys.path.insert(0, str(R / p))
B4, AD = ROOT / 'experiments/07_tpg_v4', ROOT / 'experiments/11_asof_dictionary'
sys.path[:0] = [str(B4), str(AD)]
from tpg_combined_v1.common import require, read, sha, digest, check_files

PROD = R / '01_tpg/05_workspace/01_reddit/01_combined_securebert2_v3/full'
PREP = R / '05_results/08_fresh_studies/13_within_version_pooled_v1/01_reddit/v2/full/prepared/main'
CACHE = HERE / 'cache'
VIEWS = ['01_D', '02_M', '03_U', '04_DM', '05_DU', '06_DMU']
SCHEMA = 'fr01_v5ad_compact_v1'


def create(path, value):
    from tpg_combined_v2.common import create as c_create
    c_create(path, value)


def processing():
    import spacy
    from tpg_combined_v1.common import pins as v1_pins
    graph_code = {str(p.relative_to(ROOT)): sha(p) for p in
                  (B4 / 'v5_builder.py', B4 / 'v4_builder.py', B4 / 'answer_key.py', AD / 'build_asof.py',
                   AD / 'timeline.json.gz', AD / 'record_days.json')}
    v3 = {str(p.relative_to(ROOT)): sha(p) for p in sorted((R / '01_tpg/10_extensions/tpg_combined_v3').glob('*.py'))}
    v2 = {str(p.relative_to(ROOT)): sha(p) for p in sorted((R / '01_tpg/10_extensions/tpg_combined_v2').glob('*.py'))}
    return {'schema': SCHEMA, 'builder': 'TPG v5 (SR01 round 8), en_core_web_trf with en_core_web_sm sentence boundaries; '
            'AD01 as-of CPE product dictionary on description spans only (v5ad); product_to_software off',
            'graph_code': graph_code, 'production_pins_v1': v1_pins(), 'production_v2': v2, 'production_v3': v3,
            'spacy_models': {m: spacy.util.get_package_version(m) for m in ('en_core_web_trf', 'en_core_web_sm')},
            'parent_processing_sha256': digest(read(PROD / 'plan.json.gz')['processing'])}


def records():
    s = set()
    for f in (1, 2, 3):
        for v in json.load(open(PREP / f'fold_{f}/ids.json')).values(): s |= set(v)
    return sorted(s)


def load_plan():
    check_files(CACHE, read(CACHE / 'plan_lock.json')['files'])
    plan = read(CACHE / 'plan.json.gz')
    require(plan['schema'] == SCHEMA and plan['processing'] == processing(), 'Graph code or inputs changed: use a new cache')
    require(all(e['split'] == 'train' for e in plan['entries'].values()), 'Non-train entry in plan')
    return plan


# ----------------------------------------------------------------------------------------------------------------- plan
def stage_plan():
    proc = processing(); pid = digest(proc)
    cves = records(); days = json.load(open(AD / 'record_days.json'))
    parent = read(PROD / 'plan.json.gz')['entries']
    entries, parent_keys, variants = {}, {}, {}
    for view in VIEWS:
        idx = read(PROD / f'variants/{view}/index.json'); rows = {}
        for c in cves:
            r = idx[c]; require(r['split'] == 'train', f'{c} is not official train')
            if not r.get('object_key'): rows[c] = {**r, 'parent_object_key': None}; continue
            e = {**parent[r['object_key']], 'processing_identity': pid}; k = digest(e)
            require(e['split'] == 'train' and e['cve'] == c, 'Entry identity')
            entries[k] = e; parent_keys[k] = r['object_key']
            rows[c] = {**r, 'object_key': k, 'parent_object_key': r['object_key']}
        variants[view] = rows
    require(all(c in days for c in cves), 'Record without NVD publication day')
    plan = {'schema': SCHEMA, 'processing': proc, 'entries': entries, 'parent_keys': parent_keys,
            'record_days': {c: days[c] for c in cves}, 'records': cves, 'views': VIEWS,
            'parent_cache': str(PROD.relative_to(ROOT)), 'test_or_validation_records': 0}
    payload = {'plan.json.gz': plan, **{f'variants/{v}/index.json': rows for v, rows in variants.items()}}
    if (CACHE / 'plan_lock.json').exists():
        require(load_plan() == plan, 'Existing plan differs'); print('plan reproduced:', CACHE); return
    for name, value in payload.items():
        if (CACHE / name).exists(): require(read(CACHE / name) == value, f'Conflicting partial plan file {name}')
        else: create(CACHE / name, value)
    create(CACHE / 'plan_lock.json', {'files': {n: sha(CACHE / n) for n in payload}})
    print(f'plan: {len(cves):,} records, {len(entries):,} objects, views {VIEWS}; {CACHE}')


# --------------------------------------------------------------------------------------------------------------- graphs
def graph_receipt(key, plan):
    obj = CACHE / 'objects' / key; p = obj / 'graph_receipt.json'
    if not p.exists(): return None
    r = read(p)
    require(r['entry_sha256'] == key and r['processing_sha256'] == digest(plan['processing']), f'Receipt identity {key}')
    check_files(obj, r['files']); return r


STATE = {}


def init_worker():
    import torch; torch.set_num_threads(1)
    import build_asof as BA
    BA.init(); STATE['BA'] = BA


def build_graph(key, entry, day):
    """AD01 v5ad: production names plus the record's as-of dictionary names on description spans only."""
    BA = STATE['BA']; S = BA.STATE
    sw, base, pipe = S['SF']._SOFTWARE_NAMES, S['base'], S['b'].pipeline
    folded = entry['text'].translate(BA.FOLD).lower()
    names = {n for n in S['asof'](day) if n in folded}
    sources, orig, calls = [s['source'] for s in entry['spans']], pipe.run, [0]

    def run(text, doc_id=''):
        src = sources[calls[0]]; calls[0] += 1
        sw.clear(); sw.update((base | names) if src == 'D' else base)
        return orig(text, doc_id=doc_id)
    pipe.run = run; log = collections.Counter()
    try:
        g = S['V5'].build_v5(S['b'], key, entry, log, product_to_software=False, security=True)
        require(calls[0] == len(sources), f'pipeline ran {calls[0]} times for {len(sources)} spans')
    finally:
        if 'run' in vars(pipe): del pipe.run
        sw.clear(); sw.update(base)
    return g, len(names), log


def validate_v5(entry, g):
    """As v5_builder.build_v5 does: the production validator on the graph without the S4 layer (CONCEPT nodes and the
    concept, record-link and target-mention edges, which cross documents by design), then v5's own S4 check."""
    from tpg_combined_v2 import graphs
    import v5_builder as V5
    s4n = {n['id'] for n in g['vertices'] if n['label'] == 'CONCEPT'}
    s4e = lambda e: (e['outV'] in s4n or e['inV'] in s4n or
                     (e['properties'].get('EXTRA') or {}).get('method') in ('v5_concept', 'v5_record_link', 'v5_target_mention'))
    core = {**g, 'vertices': [n for n in g['vertices'] if n['id'] not in s4n], 'edges': [e for e in g['edges'] if not s4e(e)]}
    st = graphs.statistics(core)       # stored statistics as v4_builder.renumber writes them, for the reduced graph
    core['stats'] = {**g['stats'], 'total_nodes': st['nodes'], 'total_edges': st['edges'], 'node_types': st['node_types'], 'edge_types': st['edge_types']}
    graphs.validate(entry, core)
    V5.check_v5(g, V5.cve_key(entry['cve']))


def graph_job(key, entry, day, parent_key, pid_sha):
    import torch
    from tpg_combined_v2 import graphs
    from tpg_combined_v3 import compact
    t0 = time.time()
    try:
        require(shutil.disk_usage(CACHE).free > 20 * 2**30, 'Less than 20 GiB free; stopping')
        g, n_names, log = build_graph(key, entry, day)
        validate_v5(entry, g)
        tensors = graphs.tensors(g); arrays, meta = compact.pack(tensors, g); back = compact.unpack(arrays, meta)
        for name, value in tensors.items():
            require(torch.equal(value, back[name]) if isinstance(value, torch.Tensor) else value == back[name], f'compact round trip {name}')
        stage = CACHE / '.staging' / f'{key}-{uuid4().hex}'; stage.mkdir(parents=True)
        create(stage / 'graph.json.gz', g); compact.save(stage / 'structure.npz', arrays, meta)
        rec = {'entry_sha256': key, 'processing_sha256': pid_sha, 'parent_key': parent_key, 'record_day': day,
               'dictionary_names_in_text': n_names, 'statistics': graphs.statistics(g),
               'unique_pooling_rows': len(arrays['pool_ptr']) - 1, 'compact_embedding_bytes': (len(arrays['pool_ptr']) - 1) * 768 * 4,
               'build_log': dict(log), 'files': {n: sha(stage / n) for n in ('graph.json.gz', 'structure.npz')}}
        create(stage / 'graph_receipt.json', rec)
        for p in stage.iterdir():
            with p.open('rb') as f: os.fsync(f.fileno())
        target = CACHE / 'objects' / key; target.parent.mkdir(parents=True, exist_ok=True)
        require(not target.exists(), f'Refuse to overwrite {target}')
        stage.rename(target)
        return key, None, time.time() - t0, rec['statistics']
    except Exception as ex:
        import traceback
        return key, f'{type(ex).__name__}: {ex}\n{traceback.format_exc()[-1500:]}', time.time() - t0, None


def stage_graphs(workers, limit=None):
    plan = load_plan(); pid_sha = digest(plan['processing'])
    done = {k for k in plan['entries'] if graph_receipt(k, plan)}
    stale = [p for p in (CACHE / 'objects').glob('*') if p.name not in done] if (CACHE / 'objects').exists() else []
    require(not stale, f'{len(stale)} object folders without a valid receipt, e.g. {stale[:2]}; inspect before rerunning')
    todo = sorted((k for k in plan['entries'] if k not in done), key=lambda k: -len(plan['entries'][k]['text']))
    todo = todo if limit is None else todo[:limit]
    print(f'graphs: {len(plan["entries"]):,} objects, {len(done):,} done, {len(todo):,} to build, {workers} workers', flush=True)
    fails, t0, n = {}, time.time(), 0
    with ProcessPoolExecutor(workers, initializer=init_worker) as ex:
        futs = [ex.submit(graph_job, k, plan['entries'][k], plan['record_days'][plan['entries'][k]['cve']],
                          plan['parent_keys'][k], pid_sha) for k in todo]
        for f in as_completed(futs):
            k, err, dt, _ = f.result(); n += 1
            if err: fails[k] = err; print('FAILED', k, err.splitlines()[0], flush=True)
            if n % 500 == 0 or n == len(todo):
                el = time.time() - t0
                print(f'  {n:,}/{len(todo):,} built, {len(fails)} failed, {el / 60:.1f} min, ~{el / n * (len(todo) - n) / 60:.1f} min left', flush=True)
    os.makedirs(HERE / 'logs', exist_ok=True)
    json.dump({'stage': 'graphs', 'built': n - len(fails), 'failures': fails, 'minutes': round((time.time() - t0) / 60, 1)},
              open(HERE / f'logs/graphs_{time.strftime("%Y%m%dT%H%M%S")}.json', 'w'), indent=1)
    done = sum(1 for k in plan['entries'] if graph_receipt(k, plan))
    print(f'graph stage: {done:,}/{len(plan["entries"]):,} objects complete; {len(fails)} failures this run', flush=True)


# ---------------------------------------------------------------------------------------------------------------- embed
def embedding_receipt(obj, grec, identity):
    p = obj / 'embedding_receipt.json'
    if not p.exists(): return None
    r = read(p)
    require(r['graph_sha256'] == grec['files']['graph.json.gz'] and r['structure_sha256'] == grec['files']['structure.npz']
            and r['encoder_sha256'] == digest(identity), f'Embedding identity differs: {obj.name}')
    check_files(obj, r['files']); return r


def stage_embed(device, threads, limit=None):
    import torch
    from tpg_combined_v3 import compact
    from tpg_combined_v3.embeddings import Encoder
    plan = load_plan(); recs = {k: graph_receipt(k, plan) for k in plan['entries']}
    require(all(recs.values()), 'Finish the graph stage before embedding')
    enc = Encoder(device, threads); ip = CACHE / 'encoder_identity.json'
    if ip.exists(): require(read(ip) == enc.identity, 'Different encoder/device/threads: do not mix devices in one cache')
    else: create(ip, enc.identity)
    keys = sorted(plan['entries']); todo = [k for k in keys if not embedding_receipt(CACHE / 'objects' / k, recs[k], enc.identity)]
    todo = todo if limit is None else todo[:limit]
    need = sum(recs[k]['compact_embedding_bytes'] for k in todo) * 1.1 + 20 * 2**30
    print(f'embed ({device}): {len(keys):,} objects, {len(keys) - len(todo):,} done, {len(todo):,} to encode; '
          f'needs {need / 2**30:.1f} GiB incl. reserve, free {shutil.disk_usage(CACHE).free / 2**30:.1f} GiB', flush=True)
    require(shutil.disk_usage(CACHE).free > need, 'Insufficient disk space')
    t0 = time.time()
    for i, k in enumerate(todo, 1):
        obj = CACHE / 'objects' / k; r = recs[k]
        g = read(obj / 'graph.json.gz'); arrays, meta = compact.load(obj / 'structure.npz')
        vec, mask, cov = enc.encode_compact(plan['entries'][k]['text'], g, arrays)
        tmp = CACHE / '.embedding_staging' / f'{k}-{uuid4().hex}'; tmp.mkdir(parents=True)
        compact.save(tmp / 'embeddings.npz', {'rows': vec, 'observed': mask}, {'format': compact.FORMAT, 'encoder_sha256': digest(enc.identity)})
        er = {'graph_sha256': r['files']['graph.json.gz'], 'structure_sha256': r['files']['structure.npz'],
              'encoder_sha256': digest(enc.identity), 'coverage': cov, 'dense_parity_verified': False,
              'files': {'embeddings.npz': sha(tmp / 'embeddings.npz')}}
        create(tmp / 'embedding_receipt.json', er)
        if (obj / 'embeddings.npz').exists():                  # an unreceipted payload from an interrupted run
            q = CACHE / '.embedding_staging' / f'unreceipted-{k}-{uuid4().hex}'; q.mkdir(); (obj / 'embeddings.npz').rename(q / 'embeddings.npz')
        for name in ('embeddings.npz', 'embedding_receipt.json'):
            with (tmp / name).open('rb') as f: os.fsync(f.fileno())
            (tmp / name).rename(obj / name)
        tmp.rmdir()
        if i % 500 == 0 or i == len(todo):
            el = time.time() - t0
            print(f'  {i:,}/{len(todo):,} embedded, {el / 60:.1f} min, ~{el / i * (len(todo) - i) / 60:.1f} min left', flush=True)
    print('embedding stage complete:', CACHE, flush=True)


# --------------------------------------------------------------------------------------------------------------- verify
def verify_job(key, entry, require_embeddings):
    import numpy as np, torch
    sys.path[:0] = [str(B4), str(AD)]
    from tpg_combined_v2 import graphs
    from tpg_combined_v3 import compact, cache as P3
    try:
        obj = CACHE / 'objects' / key; g = read(obj / 'graph.json.gz'); validate_v5(entry, g)
        expected = graphs.tensors(g); actual = P3.load_tensors(CACHE, key, require_embeddings)
        for name, value in expected.items():
            require(torch.equal(value, actual[name]) if isinstance(value, torch.Tensor) else value == actual[name], f'tensor {name}')
        layout, _ = compact.load(obj / 'structure.npz'); wanted = compact.pooling_layout(g)
        require(all(np.array_equal(layout[k], v) for k, v in wanted.items()), 'pooling layout')
        if require_embeddings:
            missing = set(actual['node_ids'][actual['token_mask'] & ~actual['embedding_mask']].tolist())
            er = read(obj / 'embedding_receipt.json')
            require(missing == {x['node_id'] for x in er['coverage']['exceptions']}, 'token coverage exceptions')
        return key, None, {'nodes': len(g['vertices']), 'edges': len(g['edges'])}
    except Exception as ex:
        return key, f'{type(ex).__name__}: {ex}', None


def stage_verify(require_embeddings, workers):
    plan = load_plan()
    for k in plan['entries']: require(graph_receipt(k, plan), f'missing graph {k}')
    fails, nodes, edges = {}, 0, 0
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(verify_job, k, e, require_embeddings) for k, e in plan['entries'].items()]
        for f in as_completed(futs):
            k, err, s = f.result()
            if err: fails[k] = err
            else: nodes += s['nodes']; edges += s['edges']
    for view in VIEWS:
        idx = read(CACHE / f'variants/{view}/index.json')
        require(set(idx) == set(plan['records']), f'{view} index records')
        require(all(r['object_key'] in plan['entries'] for r in idx.values() if r['object_key']), f'{view} object keys')
    out = {'objects': len(plan['entries']), 'failures': fails, 'nodes': nodes, 'edges': edges, 'embeddings': require_embeddings}
    os.makedirs(HERE / 'logs', exist_ok=True)
    json.dump(out, open(HERE / f'logs/verify_{time.strftime("%Y%m%dT%H%M%S")}.json', 'w'), indent=1)
    print(f'verify: {len(plan["entries"]) - len(fails):,}/{len(plan["entries"]):,} objects pass '
          f'({nodes:,} nodes, {edges:,} edges; embeddings checked: {require_embeddings}); failures {len(fails)}', flush=True)
    require(not fails, f'{len(fails)} objects failed verification')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['plan', 'graphs', 'embed', 'verify'])
    ap.add_argument('--workers', type=int, default=40); ap.add_argument('--limit', type=int)
    ap.add_argument('--device', default='cuda'); ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--require-embeddings', action='store_true')
    a = ap.parse_args()
    if a.stage == 'plan': stage_plan()
    elif a.stage == 'graphs': stage_graphs(a.workers, a.limit)
    elif a.stage == 'embed': stage_embed(a.device, a.threads, a.limit)
    else: stage_verify(a.require_embeddings, a.workers)
