"""Build description (D view) graphs for the 7,957 Reddit assessment CVEs that have an NVD answer key.

Variants (written to graphs/<variant>/<CVE>.json.gz, resumable):
  v4       en_core_web_trf + v4 fixes, all CVEs
  v4sm     en_core_web_sm  + v4 fixes, all CVEs (separates the model swap from the rule fixes)
  v4dict   en_core_web_trf + v4 fixes + fold-1/2 CPE dictionary, fold-3 CVEs only
  repro    unchanged production builder (en_core_web_sm) + v8 repair on a 100-CVE sample, compared with the v3 cache
Usage: python build_test_graphs.py <variant> [workers]
"""
import collections, gzip, json, os, random, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import answer_key as AK
STATE = {}


VARIANTS = {  # model, dictionary, PRODUCT->SOFTWARE, fold-3 only
    'v4sm': ('en_core_web_sm', False, False, False), 'v4': ('en_core_web_trf', False, False, False),
    'v4p': ('en_core_web_trf', False, True, False), 'v4dict': ('en_core_web_trf', True, False, True),
    'v4pdict': ('en_core_web_trf', True, True, True)}


def init(variant):
    import torch; torch.set_num_threads(2)
    import v4_builder as V
    if variant == 'repro':
        from tpg_combined_v2 import graphs; STATE['b'] = graphs.Builder()
    else:
        model, dic, _, _ = VARIANTS[variant]
        names = json.load(open(f'{HERE}/dictionary.json'))['names'] if dic else ()
        STATE['b'] = V.make_builder(model, names)
    STATE['V'], STATE['variant'] = V, variant


def one(cve, key, entry):
    from tpg_combined_quality_v1 import reviewed_correction as repair
    V, variant, out = STATE['V'], STATE['variant'], f"{HERE}/graphs/{STATE['variant']}/{cve}.json.gz"
    log = collections.Counter()
    try:
        g = repair.correct(STATE['b'].build(key, entry)) if variant == 'repro' else V.build_v4(STATE['b'], key, entry, log, VARIANTS[variant][2])
    except Exception as ex:
        return cve, log, f'{type(ex).__name__}: {ex}'[:300]
    with gzip.open(out + '.tmp', 'wt') as f: json.dump(g, f)
    os.replace(out + '.tmp', out)
    return cve, log, None


def main(variant, workers):
    keyfile = json.load(gzip.open(f'{HERE}/answer_key.json.gz'))
    cves = sorted(keyfile)
    if variant != 'repro' and VARIANTS[variant][3]: cves = [c for c in cves if keyfile[c]['fold'] == 3]
    if variant == 'repro': random.seed(6029); cves = sorted(random.sample(cves, 100))
    plan = json.load(gzip.open(f'{AK.CACHE}/plan.json.gz'))['entries']
    idx = json.load(open(f'{AK.CACHE}/variants/01_D/index.json'))
    os.makedirs(f'{HERE}/graphs/{variant}', exist_ok=True)
    todo = [c for c in cves if not os.path.exists(f'{HERE}/graphs/{variant}/{c}.json.gz')]
    print(f'{variant}: {len(cves)} CVEs, {len(todo)} to build, {workers} workers', flush=True)
    log, fails, t = collections.Counter(), {}, time.time()
    with ProcessPoolExecutor(workers, initializer=init, initargs=(variant,)) as ex:
        futs = [ex.submit(one, c, idx[c]['object_key'], plan[idx[c]['object_key']]) for c in todo]
        for i, f in enumerate(as_completed(futs), 1):
            c, l, err = f.result(); log.update(l)
            if err: fails[c] = err
            if i % 1000 == 0: print(f'  {i}/{len(todo)} {time.time() - t:.0f}s failures {len(fails)}', flush=True)
    summary = {'variant': variant, 'cves': len(cves), 'built_now': len(todo) - len(fails), 'failures': fails,
               'fix_log': dict(log), 'seconds': round(time.time() - t, 1)}
    json.dump(summary, open(f'{HERE}/graphs/{variant}_build_summary.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != 'failures'}), 'failures:', collections.Counter(v.split(':')[0] for v in fails.values()), flush=True)
    if variant == 'repro':
        same, diff = 0, []
        for c in cves:
            if c in fails: continue
            a = json.load(gzip.open(f'{HERE}/graphs/repro/{c}.json.gz'))
            b = json.load(gzip.open(f"{AK.CACHE}/objects/{idx[c]['object_key']}/graph.json.gz"))
            ok = a['vertices'] == b['vertices'] and a['edges'] == b['edges']
            same += ok
            if not ok: diff.append(c)
        print(f'repro: {same}/{len(cves) - len(fails)} identical vertices and edges to the v3 cache; differing: {diff[:10]}')
        summary['repro_identical'], summary['repro_differing'] = same, diff
        json.dump(summary, open(f'{HERE}/graphs/{variant}_build_summary.json', 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 16)
