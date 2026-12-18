"""PD01 product decision: score v5 variants against the NVD answer key and apply the rule fixed before scoring.

Variants (description view 01_D; post/page view 06_DMU):
  v5     final v5 rules (round 8), ../09_security_relations/graphs/<view>/v5
  v5p    + every generic PRODUCT entity retyped SOFTWARE
  v5d    + product dictionary: fold 2 with dict_f1 (fold 1), fold 3 with dict_f12 (folds 1-2)
  v5pd   both
  v5d_in dict_f1 applied to fold 1 itself (in sample: how much a dictionary flatters CVEs whose own products it holds)

Metrics per CVE as (numerator, denominator), ratio of sums, paired CVE bootstrap of differences (5,000 draws, seed 6029):
  target_prod_rec   root linked (SEC_AFFECTS) to a SOFTWARE concept that names a vulnerable CPE product       PRIMARY
  prod_rec          some SOFTWARE entity names a vulnerable CPE product
  prod_prec         SOFTWARE entities naming any CPE product of the CVE / SOFTWARE entities                GUARD (-2 points)
  target_prod_prec  root-linked SOFTWARE concepts naming a CPE product / root-linked SOFTWARE concepts      GUARD (-2 points)
  pair_prec, pair_rec, generic_miss_per100 (evaluate_correctness.score)
  threat_prec       SEC_THREATENS edges whose SOFTWARE names a CPE product of the CVE / THREATENS edges
  loc_sw_prec       in-sentence SEC_LOCATED_IN edges into SOFTWARE that names a CPE product / such edges
  post_sw_prec      post/page SOFTWARE mentions scoped to the target that name a vulnerable CPE / scoped    GUARD (-5 points)
Decision rule (stated before any variant was scored, 2026-12-12 14:25 CET): on the development comparisons a component is
adopted when the 95% interval of its target_prod_rec gain lies above zero and no guard falls by more than its margin
(point estimate). Fold 3 confirms the chosen combination against v5; it is not used to choose.

    python -B -W ignore evaluate_pd.py
"""
import collections, gzip, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
B4 = os.path.join(HERE, '..', '07_tpg_v4'); SR = os.path.join(HERE, '..', '09_security_relations')
sys.path[:0] = [B4, SR]
import answer_key as AK
import evaluate_correctness as EC
import evaluate_security as ES

METRICS = ['target_prod_rec', 'prod_rec', 'prod_rec_named', 'prod_prec', 'target_prod_prec', 'pair_prec', 'pair_rec',
           'generic_miss_per100', 'threat_prec', 'loc_sw_prec', 'sw_per_graph', 'post_sw_prec', 'post_sw_scoped']
GUARDS = {'prod_prec': -0.02, 'target_prod_prec': -0.02, 'post_sw_prec': -0.05}
DEV = [('PRODUCT -> SOFTWARE', (1, 2), 'v5p', 'v5'), ('dictionary', (2,), 'v5d', 'v5'),
       ('dictionary, given the switch', (2,), 'v5pd', 'v5p'), ('switch, given the dictionary', (2,), 'v5pd', 'v5d'),
       ('both', (2,), 'v5pd', 'v5'), ('dictionary in sample (fold 1, not for the decision)', (1,), 'v5d_in', 'v5')]
CONFIRM = [('PRODUCT -> SOFTWARE', (3,), 'v5p', 'v5'), ('dictionary', (3,), 'v5d', 'v5'), ('both', (3,), 'v5pd', 'v5'),
           ('dictionary, given the switch', (3,), 'v5pd', 'v5p')]


def path(variant, view, c):
    base = f'{SR}/graphs/{view}/v5' if variant == 'v5' else f'{HERE}/graphs/{view}/{variant}'
    return f'{base}/{c}.json.gz'


def score_d(g, k, text):
    m, _ = EC.score(g, k, text)
    nodes = {n['id']: n for n in g['vertices']}
    allr = k['cpes']
    ok = lambda n: any(EC.sw_match(n['properties'].get('TEXT', ''), r) for r in allr)
    thr = [nodes[e['inV']] for e in g['edges'] if e['label'] == 'SEC_THREATENS']
    loc = [nodes[e['inV']] for e in g['edges'] if e['label'] == 'SEC_LOCATED_IN' and str(e['properties']['EXTRA'].get('pattern', '')).startswith('location')
           and nodes[e['inV']]['properties'].get('ENTITY_TYPE') == 'SOFTWARE']
    m['threat_prec'] = (sum(map(ok, thr)), len(thr))
    m['loc_sw_prec'] = (sum(map(ok, loc)), len(loc))
    m['sw_per_graph'] = (sum(n['label'] == 'ENTITY' and n['properties'].get('ENTITY_TYPE') == 'SOFTWARE' for n in g['vertices']), 1)
    return {x: m[x] for x in METRICS if x in m}


def score_post(g, k):
    o = ES.scope_posts(g, k)
    return {'post_sw_prec': (o[('SOFTWARE', 'v5_scope', 'attributed_ok')], o[('SOFTWARE', 'v5_scope', 'attributed')]),
            'post_sw_scoped': (o[('SOFTWARE', 'v5_scope', 'attributed')], 1)}


def paired(a, b, draws=5000):
    """a, b: arrays (n, 2) of (num, den) per CVE for the new and the reference variant. Returns values, difference, 95% CI."""
    ra = a[:, 0].sum() / a[:, 1].sum() if a[:, 1].sum() else np.nan
    rb = b[:, 0].sum() / b[:, 1].sum() if b[:, 1].sum() else np.nan
    if not (a[:, 1].sum() and b[:, 1].sum()): return ra, rb, np.nan, (np.nan, np.nan)
    B = np.random.default_rng(6029).integers(0, len(a), (draws, len(a)))
    an, ad, bn, bd = a[:, 0][B].sum(1), a[:, 1][B].sum(1), b[:, 0][B].sum(1), b[:, 1][B].sum(1)
    okk = (ad > 0) & (bd > 0); d = an[okk] / ad[okk] - bn[okk] / bd[okk]
    return ra, rb, ra - rb, (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))


def compare(per, key, label, folds, new, ref):
    rows = {}
    for metric in METRICS:
        view = 'post' if metric.startswith('post_') else 'D'
        cves = sorted(c for c in key if key[c]['fold'] in folds and c in per[(new, view)] and c in per[(ref, view)])
        if not cves: continue
        a = np.array([per[(new, view)][c].get(metric, (0, 0)) for c in cves], float)
        b = np.array([per[(ref, view)][c].get(metric, (0, 0)) for c in cves], float)
        ra, rb, d, ci = paired(a, b)
        rows[metric] = {'new': ra, 'ref': rb, 'diff': d, 'ci95': ci, 'n_cves': len(cves), 'den_new': float(a[:, 1].sum())}
    verdict = None
    if 'target_prod_rec' in rows:
        gain = rows['target_prod_rec']['ci95'][0] > 0
        guards = {g: rows[g]['diff'] >= m for g, m in GUARDS.items() if g in rows and not np.isnan(rows[g]['diff'])}
        verdict = {'primary_gain_ci_above_zero': bool(gain), 'guards_hold': {g: bool(v) for g, v in guards.items()},
                   'adopt': bool(gain and all(guards.values()))}
    return {'label': label, 'folds': folds, 'new': new, 'ref': ref, 'rows': rows, 'verdict': verdict}


def fmt(res):
    pctm = {'generic_miss_per100', 'sw_per_graph', 'post_sw_scoped'}
    L = [f"### {res['label']}: {res['new']} vs {res['ref']}, fold(s) {', '.join(map(str, res['folds']))}", '',
         '| metric | CVEs | new | reference | difference [95% CI] |', '|---|---|---|---|---|']
    for m, r in res['rows'].items():
        s = 1 if m in pctm else 100; u = '' if m in pctm else '%'
        f = lambda x: 'n/a' if x is None or np.isnan(x) else f'{x * s:.1f}{u}'
        ci = '' if np.isnan(r['diff']) else f" {r['diff'] * s:+.1f} [{r['ci95'][0] * s:+.1f}, {r['ci95'][1] * s:+.1f}]"
        L.append(f"| {m} | {r['n_cves']} | {f(r['new'])} | {f(r['ref'])} |{ci} |")
    if res['verdict']: L += ['', f"Rule: {json.dumps(res['verdict'])}"]
    return '\n'.join(L)


def main():
    key = json.load(gzip.open(f'{B4}/answer_key.json.gz'))
    texts = AK.descriptions(sorted(key))
    per = collections.defaultdict(dict)
    for variant in ('v5', 'v5p', 'v5d', 'v5pd', 'v5d_in'):
        for view, kind in (('01_D', 'D'), ('06_DMU', 'post')):
            for c in sorted(key):
                p = path(variant, view, c)
                if not os.path.exists(p): continue
                g = json.load(gzip.open(p))
                per[(variant, kind)][c] = score_d(g, key[c], texts[c]) if kind == 'D' else score_post(g, key[c])
            print('scored', variant, view, len(per[(variant, kind)]), flush=True)
    out = {'development': [compare(per, key, *x) for x in DEV], 'confirmation_fold3': [compare(per, key, *x) for x in CONFIRM]}
    os.makedirs(f'{HERE}/report', exist_ok=True)
    json.dump(out, open(f'{HERE}/report/pd_eval.json', 'w'), indent=1, default=float)
    md = ['# PD01 product decision: scores', '', '## Development (decision)', '']
    md += [fmt(r) + '\n' for r in out['development']]
    md += ['## Fold 3 (confirmation)', ''] + [fmt(r) + '\n' for r in out['confirmation_fold3']]
    open(f'{HERE}/report/pd_eval.md', 'w').write('\n'.join(md)); print('\n'.join(md))


if __name__ == '__main__':
    main()
