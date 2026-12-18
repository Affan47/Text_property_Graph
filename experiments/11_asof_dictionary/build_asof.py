"""AD01 builds: final v5 graphs (SR01 round 8) with the as-of product dictionary (REPORT.md section 2).

Usage: python build_asof.py <view> <folds> [workers] [--descriptions-only]
  view   01_D (answer-key CVEs) | 06_DMU (answer-key CVEs with posts or linked pages)
  folds  comma list of answer-key folds, e.g. 1,2,3
Each record gets the production software names plus the names of D(d) that occur in its text, where d is its NVD
publication day (record_days.json) and D comes from timeline.json.gz. Every product matcher needs the name as a substring
of the text, so the prefilter changes no output. Output graphs/<view>/v5a/<CVE>.json.gz (resumable) and
graphs/<view>/v5a_<folds>_summary.json. No test-split record is built.
--descriptions-only (variant v5ad, chosen after the development scoring, when the fold-3 post guard failed): the dictionary
names are used only while the pipeline processes description spans; posts and linked pages keep the production names.
"""
import collections, gzip, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
B4 = os.path.join(HERE, '..', '07_tpg_v4'); sys.path.insert(0, B4)
import answer_key as AK

STATE = {}
# characters that re.IGNORECASE matches to ASCII letters but str.lower() does not map onto them
FOLD = str.maketrans({'İ': 'i', 'ı': 'i', 'ſ': 's', 'K': 'k'})


class AsOf:
    """D(day) by replaying the timeline's daily changes; consecutive calls with later days are incremental."""
    def __init__(self, timeline):
        self.first, self.initial, self.changes = timeline['first_day'], timeline['initial'], timeline['changes']
        self.days = sorted(self.changes); self.day, self.cur = None, None

    def __call__(self, day):
        assert day >= self.first, f'{day} is before the timeline'
        if self.day is None or day < self.day: self.day, self.cur = self.first, set(self.initial)
        for d in self.days:
            if self.day < d <= day:
                self.cur |= set(self.changes[d]['add']); self.cur -= set(self.changes[d]['remove'])
        self.day = day
        return self.cur


def init():
    import torch; torch.set_num_threads(2)
    import v5_builder as V5
    from tpg.frontends import security_frontend as SF
    b = V5.make_builder('en_core_web_trf', software_dictionary=())
    STATE.update(V5=V5, b=b, SF=SF, base=frozenset(SF._SOFTWARE_NAMES),
                 asof=AsOf(json.load(gzip.open(f'{HERE}/timeline.json.gz'))))


def one(cve, key, entry, out, day, d_only):
    log = collections.Counter()
    sw, base, pipe = STATE['SF']._SOFTWARE_NAMES, STATE['base'], STATE['b'].pipeline
    try:
        folded = entry['text'].translate(FOLD).lower()
        names = {n for n in STATE['asof'](day) if n in folded}
        if d_only:   # the builder runs the pipeline once per span, in order (tpg_combined_v2/graphs.py)
            sources, orig, calls = [s['source'] for s in entry['spans']], pipe.run, [0]
            def run(text, doc_id=''):
                src = sources[calls[0]]; calls[0] += 1
                sw.clear(); sw.update((base | names) if src == 'D' else base)
                return orig(text, doc_id=doc_id)
            pipe.run = run
        else:
            sw.clear(); sw.update(base | names)
        g = STATE['V5'].build_v5(STATE['b'], key, entry, log, product_to_software=False, security=True)
        if d_only: assert calls[0] == len(sources), f'pipeline ran {calls[0]} times for {len(sources)} spans'
    except Exception as ex:
        return cve, log, f'{type(ex).__name__}: {ex}'[:300], 0
    finally:
        if d_only and 'run' in vars(pipe): del pipe.run
        sw.clear(); sw.update(base)
    with gzip.open(out + '.tmp', 'wt') as f: json.dump(g, f)
    os.replace(out + '.tmp', out)
    return cve, log, None, len(names)


def main(view, folds, workers, d_only=False):
    variant = 'v5ad' if d_only else 'v5a'
    key = json.load(gzip.open(f'{B4}/answer_key.json.gz'))
    days = json.load(open(f'{HERE}/record_days.json'))
    plan = json.load(gzip.open(f'{AK.CACHE}/plan.json.gz'))['entries']
    idx = json.load(open(f'{AK.CACHE}/variants/{view}/index.json'))
    cves = sorted(c for c in key if key[c]['fold'] in folds and idx[c]['split'] != 'test')
    if view != '01_D':
        cves = [c for c in cves if {s['source'] for s in plan[idx[c]['object_key']]['spans']} - {'D'}]
    missing = [c for c in cves if c not in days]
    assert not missing, f'no NVD publication day for {len(missing)} records, e.g. {missing[:5]}'
    d = f'{HERE}/graphs/{view}/{variant}'; os.makedirs(d, exist_ok=True)
    todo = sorted((c for c in cves if not os.path.exists(f'{d}/{c}.json.gz')), key=lambda c: (days[c], c))
    print(f'{variant} {view} folds {folds}: {len(cves)} CVEs, {len(todo)} to build, {workers} workers', flush=True)
    log, fails, used, t = collections.Counter(), {}, {}, time.time()
    with ProcessPoolExecutor(workers, initializer=init) as ex:
        futs = [ex.submit(one, c, idx[c]['object_key'], plan[idx[c]['object_key']], f'{d}/{c}.json.gz', days[c], d_only) for c in todo]
        for f in as_completed(futs):
            c, l, err, n = f.result(); log.update(l); used[c] = n
            if err: fails[c] = err
    summary = {'variant': variant, 'view': view, 'folds': folds, 'cves': len(cves), 'built_now': len(todo) - len(fails),
               'failures': fails, 'dictionary_names_in_text_mean': round(sum(used.values()) / max(len(used), 1), 2),
               'dictionary_names_in_text': used,
               'log': dict(log), 'seconds': round(time.time() - t, 1)}
    json.dump(summary, open(f'{HERE}/graphs/{view}/{variant}_{"".join(map(str, folds))}_summary.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k not in ('failures', 'log', 'dictionary_names_in_text')}),
          'failures:', collections.Counter(v.split(':')[0] for v in fails.values()), flush=True)


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if a != '--descriptions-only']
    main(args[0], tuple(int(x) for x in args[1].split(',')), int(args[2]) if len(args) > 2 else 40,
         d_only='--descriptions-only' in sys.argv)
