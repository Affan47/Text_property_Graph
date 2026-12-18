"""Build v5 graphs (security layer) for the NVD answer-key CVEs (all official train split; no test-split record is built).

Usage: python build_v5.py <variant> <view> [workers]
  variant  v5      en_core_web_trf, S0-S4, no PRODUCT -> SOFTWARE switch
           v5p     as v5 with every remaining generic PRODUCT entity retyped SOFTWARE
           v5nosec as v5 without the security layer (v4 entities and anchors + S0 sentence merge), to isolate S1-S4
  view     01_D (all 7,957 key CVEs) | 06_DMU (key CVEs that have posts or linked pages)
Output graphs/<view>/<variant>/<CVE>.json.gz (resumable) and graphs/<view>/<variant>_summary.json.
"""
import collections, gzip, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
B4 = os.path.join(HERE, '..', '07_tpg_v4'); sys.path.insert(0, B4)
import answer_key as AK
VARIANTS = {'v5': dict(product_to_software=False, security=True), 'v5p': dict(product_to_software=True, security=True),
            'v5nosec': dict(product_to_software=False, security=False)}
STATE = {}


def init(variant):
    import torch; torch.set_num_threads(2)
    import v5_builder as V5
    STATE.update(V5=V5, b=V5.make_builder('en_core_web_trf'), variant=variant)


def one(cve, key, entry, out):
    log = collections.Counter()
    try:
        g = STATE['V5'].build_v5(STATE['b'], key, entry, log, **VARIANTS[STATE['variant']])
    except Exception as ex:
        return cve, log, f'{type(ex).__name__}: {ex}'[:300]
    with gzip.open(out + '.tmp', 'wt') as f: json.dump(g, f)
    os.replace(out + '.tmp', out)
    return cve, log, None


def main(variant, view, workers):
    key = json.load(gzip.open(f'{B4}/answer_key.json.gz'))
    plan = json.load(gzip.open(f'{AK.CACHE}/plan.json.gz'))['entries']
    idx = json.load(open(f'{AK.CACHE}/variants/{view}/index.json'))
    cves = sorted(c for c in key if idx[c]['split'] != 'test')
    if view != '01_D':
        cves = [c for c in cves if {s['source'] for s in plan[idx[c]['object_key']]['spans']} - {'D'}]
    d = f'{HERE}/graphs/{view}/{variant}'; os.makedirs(d, exist_ok=True)
    todo = [c for c in cves if not os.path.exists(f'{d}/{c}.json.gz')]
    print(f'{variant} {view}: {len(cves)} CVEs, {len(todo)} to build, {workers} workers', flush=True)
    log, fails, t = collections.Counter(), {}, time.time()
    with ProcessPoolExecutor(workers, initializer=init, initargs=(variant,)) as ex:
        futs = [ex.submit(one, c, idx[c]['object_key'], plan[idx[c]['object_key']], f'{d}/{c}.json.gz') for c in todo]
        for i, f in enumerate(as_completed(futs), 1):
            c, l, err = f.result(); log.update(l)
            if err: fails[c] = err
            if i % 500 == 0: print(f'  {i}/{len(todo)} {time.time() - t:.0f}s failures {len(fails)}', flush=True)
    summary = {'variant': variant, 'view': view, 'cves': len(cves), 'built_now': len(todo) - len(fails), 'failures': fails,
               'log': dict(log), 'seconds': round(time.time() - t, 1)}
    json.dump(summary, open(f'{HERE}/graphs/{view}/{variant}_summary.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k not in ('failures', 'log')}),
          'failures:', collections.Counter(v.split(':')[0] for v in fails.values()), flush=True)
    for k, v in list(fails.items())[:5]: print('  ', k, v)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 24)
