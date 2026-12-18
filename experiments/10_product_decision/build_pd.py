"""PD01 builds: v5 graphs (final round-8 rules) with the product switch and/or a rolling-origin product dictionary.

Usage: python build_pd.py <variant> <view> <folds> <dictionary> [workers]
  variant     v5p (PRODUCT -> SOFTWARE), v5d (dictionary), v5pd (both), v5d_in (dictionary applied in sample)
              a 'p' after 'v5' switches PRODUCT -> SOFTWARE on
  view        01_D (answer-key CVEs) | 06_DMU (answer-key CVEs with posts or linked pages)
  folds       comma list of answer-key folds to build, e.g. 1,2,3 or 2
  dictionary  none | dict_f1 | dict_f12 (dictionaries/<name>.json)
Output graphs/<view>/<variant>/<CVE>.json.gz (resumable), graphs/<view>/<variant>_<folds>_summary.json.
The baseline v5 graphs are ../09_security_relations/graphs/<view>/v5 (round 8). No test-split record is built.
"""
import collections, gzip, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
B4 = os.path.join(HERE, '..', '07_tpg_v4'); sys.path.insert(0, B4)
import answer_key as AK
STATE = {}


def init(names, p2s):
    import torch; torch.set_num_threads(2)
    import v5_builder as V5
    STATE.update(V5=V5, b=V5.make_builder('en_core_web_trf', software_dictionary=tuple(names)), p2s=p2s)


def one(cve, key, entry, out):
    log = collections.Counter()
    try:
        g = STATE['V5'].build_v5(STATE['b'], key, entry, log, product_to_software=STATE['p2s'], security=True)
    except Exception as ex:
        return cve, log, f'{type(ex).__name__}: {ex}'[:300]
    with gzip.open(out + '.tmp', 'wt') as f: json.dump(g, f)
    os.replace(out + '.tmp', out)
    return cve, log, None


def main(variant, view, folds, dictionary, workers):
    assert variant.startswith('v5')
    p2s = variant[2:].startswith('p')
    names = [] if dictionary == 'none' else json.load(open(f'{HERE}/dictionaries/{dictionary}.json'))['names']
    key = json.load(gzip.open(f'{B4}/answer_key.json.gz'))
    plan = json.load(gzip.open(f'{AK.CACHE}/plan.json.gz'))['entries']
    idx = json.load(open(f'{AK.CACHE}/variants/{view}/index.json'))
    cves = sorted(c for c in key if key[c]['fold'] in folds and idx[c]['split'] != 'test')
    if view != '01_D':
        cves = [c for c in cves if {s['source'] for s in plan[idx[c]['object_key']]['spans']} - {'D'}]
    d = f'{HERE}/graphs/{view}/{variant}'; os.makedirs(d, exist_ok=True)
    todo = [c for c in cves if not os.path.exists(f'{d}/{c}.json.gz')]
    print(f'{variant} {view} folds {folds} dictionary {dictionary} ({len(names)} names) PRODUCT->SOFTWARE {p2s}: '
          f'{len(cves)} CVEs, {len(todo)} to build, {workers} workers', flush=True)
    log, fails, t = collections.Counter(), {}, time.time()
    with ProcessPoolExecutor(workers, initializer=init, initargs=(names, p2s)) as ex:
        futs = [ex.submit(one, c, idx[c]['object_key'], plan[idx[c]['object_key']], f'{d}/{c}.json.gz') for c in todo]
        for i, f in enumerate(as_completed(futs), 1):
            c, l, err = f.result(); log.update(l)
            if err: fails[c] = err
    summary = {'variant': variant, 'view': view, 'folds': folds, 'dictionary': dictionary, 'n_names': len(names),
               'product_to_software': p2s, 'cves': len(cves), 'built_now': len(todo) - len(fails), 'failures': fails,
               'log': dict(log), 'seconds': round(time.time() - t, 1)}
    json.dump(summary, open(f'{HERE}/graphs/{view}/{variant}_{"".join(map(str, folds))}_summary.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k not in ('failures', 'log')}),
          'failures:', collections.Counter(v.split(':')[0] for v in fails.values()), flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], tuple(int(x) for x in sys.argv[3].split(',')), sys.argv[4],
         int(sys.argv[5]) if len(sys.argv) > 5 else 40)
