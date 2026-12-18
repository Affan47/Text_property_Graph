"""MF01 step 1: daily EPSS series, EPSS version-change days and as-of-start-day structured inputs for the multisource
forecast (Reddit DF04 design on the MT01 roles).

The multisource dataset repeats the Reddit experiment types (Day-60 regression, high/low classification and daily
forecasts from start days 0, 7 and 30 to horizons 60 and 90) with the same training ablation.

Writes data/:
  series90.npz        cve (MT01 order = sorted), role, S[n, 91] (EPSS days 0..90 after publication, NaN = unobserved;
                      copied from MT01 data/series90.npz), change_day (first day 1..90 on which the EPSS model version
                      differs from day 0, from the FC01 release schedule; -1 if none)
  structured_asof.npz ids, X0, X7, X30: the production 53-column transform (training-fitted state, as MT01) with the URL
                      lists restricted to URLs whose NVD earliest_added_date is on or before the start day a
  summary.json        counts per role: observed days, version changes, highs on day 60 / 90, URL entries per start day
Checks (raise on failure):
  - raw file hash (the earlier pipeline's pin); roles and series equal MT01's; day 60 equals the MT01 Day-60 label;
  - MT01 labels' version0 / version60 equal the schedule's versions on days 0 and 60;
  - the same as-of code with a = 60 reproduces MT01 X60 exactly, and with no restriction production X;
  - URL counts never decrease with the start day.

    python -B -W ignore prepare_mf.py
"""
import json, sys
from datetime import date, timedelta
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
MT = ROOT / 'experiments/24_mt01_multisource_tpg'
sys.path.insert(0, str(ROOT / 'experiments/12_full_rebuild'))
import rebuild as RB                                      # FR01: production import paths
from tpg_combined_v1.common import read, sha, require
from epss.reddit_primary import structured as ST
from tpg_combined_datasets_v1 import adapters as A        # the earlier pipeline's multisource adapter (raw pin, export)

OUT = HERE / 'data'; OUT.mkdir(exist_ok=True)
ROLES = ('train', 'validation', 'test')
STARTS = (0, 7, 30)
REL = [('v1', date(2021, 4, 14)), ('v2', date(2022, 2, 4)), ('v3', date(2023, 3, 7)), ('v4', date(2025, 3, 17)),
       ('v5', date(2026, 6, 15))]       # FC01 protocol release_schedule (as MT01 prepare_ms.py)
URL_KEYS = ('all_sources_urls', 'github_only_urls', 'non_github_urls')


def day(s): return date.fromisoformat(str(s)[:10])
def ver(d): return next((n for n, s in reversed(REL) if d >= s), 'pre')


def asof(x, f, pub, a):
    """structured fields with every URL list restricted to URLs in NVD by day a (a = None: as collected)."""
    if a is None: return f
    ok = {u['url'] for u in x['url_change_dates'] if u.get('earliest_added_date') and (day(u['earliest_added_date']) - pub).days <= a}
    g = dict(f)
    for k in URL_KEYS: g[k] = [u for u in (f[k] or []) if u in ok]
    return g


def main():
    require(sha(A.RAW) == A.RAW_SHA, 'raw multisource file differs from the pinned hash')
    raw = {r['cve']: r for r in json.load(open(A.RAW))}
    roles = json.load(open(MT / 'data/roles.json')); lab = json.load(open(MT / 'data/labels.json'))
    role = {c: s for s in ROLES for c in roles[s]}; cves = sorted(role)
    z = np.load(MT / 'data/series90.npz'); require(z['ids'].tolist() == cves, 'MT01 series order differs')
    S = z['S'].astype(np.float64)
    st = np.load(MT / 'data/structured.npz'); require(st['ids'].tolist() == cves, 'MT01 structured order differs')
    R = np.asarray([role[c] for c in cves])
    CD = np.full(len(cves), -1)
    for i, c in enumerate(cves):
        require(S[i, 60] == lab[c]['y60'], f'{c}: day 60 differs from the MT01 label')
        pub = day(raw[c]['published_date']); require(pub.isoformat() == lab[c]['published'][:10], f'{c}: publication date differs')
        v0 = ver(pub); require(v0 == lab[c]['version0'] and ver(pub + timedelta(60)) == lab[c]['version60'], f'{c}: version differs from MT01')
        CD[i] = next((d for d in range(1, 91) if ver(pub + timedelta(d)) != v0), -1)
    # ---- structured inputs as of each start day (production training-fitted state)
    state = read(A.EXPORT / 'structured_state.json')
    X = {a: [] for a in (None, 60) + STARTS}; urls = {a: {s: 0 for s in ROLES} for a in X}
    for c in cves:
        x = raw[c]; pub = day(x['published_date']); f = {k: x.get(k) for k in ST.FIELDS}
        for a in X:
            g = asof(x, f, pub, a); X[a].append(ST.transform(g, state)[0]); urls[a][role[c]] += len(g['all_sources_urls'] or [])
    X = {a: np.asarray(v, np.float32) for a, v in X.items()}
    require(np.array_equal(X[None], st['X']), 'as-collected vectors differ from MT01 X')
    require(np.array_equal(X[60], st['X60']), 'as-of-day-60 vectors differ from MT01 X60')
    for s in ROLES: require(urls[0][s] <= urls[7][s] <= urls[30][s] <= urls[60][s] <= urls[None][s], f'URL counts not monotone ({s})')
    np.savez(OUT / 'series90.npz', cve=np.asarray(cves), role=R, S=S, change_day=CD)
    np.savez(OUT / 'structured_asof.npz', ids=np.asarray(cves), names=st['names'], X0=X[0], X7=X[7], X30=X[30])
    summ = {}
    for s in ROLES:
        m = R == s; o = ~np.isnan(S[m]); ch = CD[m]
        summ[s] = dict(cves=int(m.sum()), observed_day={d: int(o[:, d].sum()) for d in (0, 1, 7, 30, 60, 90)},
                       all_days_observed=int(o.all(1).sum()),
                       version_change={'none': int((ch < 0).sum()), 'days_1_60': int(((ch >= 1) & (ch <= 60)).sum()), 'days_61_90': int((ch > 60).sum())},
                       stable_through={Z: int((~((ch >= 1) & (ch <= Z))).sum()) for Z in (60, 90)},
                       high_day60=int((S[m, 60] >= .1).sum()), high_day90=int((np.nan_to_num(S[m, 90]) >= .1).sum()),
                       url_entries={('collected' if a is None else f'day_{a}'): urls[a][s] for a in urls},
                       rows_differing_from_X={f'day_{a}': int((np.abs(X[a][m] - X[None][m]).sum(1) > 0).sum()) for a in STARTS + (60,)})
    json.dump(summ, open(OUT / 'summary.json', 'w'), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
