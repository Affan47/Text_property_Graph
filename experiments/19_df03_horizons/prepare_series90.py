"""DF03 step 1: daily EPSS series for days 0-90 of the 13,378 FC01 fold CVEs (all RD04 train; official validation/test
never read). Same source and parsing rule as DF01's prepare_series.py, which reads days 0-60 only.
Source: RD04 restricted series. Each line's CVE ID is matched as raw text first and only fold-CVE lines are parsed.
Writes data/series90.npz (cve, S[n, 91] with NaN for unobserved days, change_day: day the EPSS model version changes,
-1 if none) and data/summary90.json. Checks: day 60 == the fold label for every CVE; days 0-60 equal DF01's series.npz
exactly (values, NaN pattern, change_day).

    python -B prepare_series90.py
"""
import gzip, json, re
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
PREP = ROOT / 'EPSS_TPG/05_results/08_fresh_studies/13_within_version_pooled_v1/01_reddit/v2/full/prepared/main'
SRC = ROOT / 'EPSS_TPG/05_results/03_dataset_analysis/02_reddit_dataset/04_premodeling_gates_v1/stage1_sanitization/outcomes_restricted.jsonl.gz'
MAN = ROOT / 'EPSS_TPG/05_results/03_dataset_analysis/02_reddit_dataset/08_rd01_source_lock_v1/rd01_frozen_manifest.json'
DF01 = ROOT / 'experiments/15_daily_forecast/data/series.npz'

lab = {}
for f in (1, 2, 3):
    I = json.load(open(PREP / f'fold_{f}/ids.json')); L = json.load(open(PREP / f'fold_{f}/labels.json'))
    for role in I:
        for c, y in zip(I[role], L[role]): assert lab.setdefault(c, y) == y
train = set(json.load(open(MAN))['tasks']['RD04']['ids']['train']); assert set(lab) <= train, 'fold CVE outside RD04 train'
pat = re.compile(rb'"cve"\s*:\s*"(CVE-\d{4}-\d+)"')
rows = {}
for line in gzip.open(SRC):
    m = pat.search(line)
    if not m or m.group(1).decode() not in lab: continue            # never parse non-fold rows
    r = json.loads(line); c = r['cve']; assert c == m.group(1).decode() and c not in rows
    e = r['epss_outcomes']; days = sorted(e['epss_scores']); assert len(days) == 91      # keys are ISO dates: sorted = day order
    s = np.array([np.nan if e['epss_scores'][d] is None else float(e['epss_scores'][d]) for d in days])
    st = [e['epss_score_status'][d] for d in days]
    assert all((v == v) == (x == 'OBSERVED') for v, x in zip(s, st)), c
    cd = e.get('epss_version_change_day'); rows[c] = (s, -1 if not e['epss_version_changed'] or cd is None else int(cd))
assert set(rows) == set(lab), (len(rows), len(lab))
cves = sorted(rows); S = np.stack([rows[c][0] for c in cves]); CD = np.array([rows[c][1] for c in cves])
y = np.array([lab[c] for c in cves]); assert np.allclose(S[:, 60], y, atol=0, rtol=0), 'day 60 differs from the fold label'
old = np.load(DF01)
assert list(old['cve']) == cves and np.array_equal(old['change_day'], CD), 'CVE list or change_day differs from DF01'
assert np.array_equal(np.isnan(old['S']), np.isnan(S[:, :61])) and np.array_equal(np.nan_to_num(old['S'], nan=-1), np.nan_to_num(S[:, :61], nan=-1)), 'days 0-60 differ from DF01'
(HERE / 'data').mkdir(exist_ok=True)
np.savez_compressed(HERE / 'data/series90.npz', cve=np.array(cves), S=S.astype(np.float64), change_day=CD)
obs = ~np.isnan(S)
summary = dict(cves=len(cves), observed_by_day={d: int(obs[:, d].sum()) for d in (0, 1, 7, 30, 31, 60, 61, 75, 89, 90)},
               missing_day90=int((~obs[:, 90]).sum()),
               version_change={'none': int((CD < 0).sum()), 'days_1_60': int(((CD >= 1) & (CD <= 60)).sum()),
                               'days_61_90': int(((CD >= 61) & (CD <= 90)).sum()), 'other': int(((CD == 0) | (CD > 90)).sum())},
               flat_30_to_60=float(np.mean([np.nanmax(s[30:61]) == np.nanmin(s[30:61]) for s in S if obs[30:61].any()])),
               high_day60=int((S[:, 60] >= .1).sum()), high_day90=int((S[:, 90] >= .1).sum()))
json.dump(summary, open(HERE / 'data/summary90.json', 'w'), indent=1)
print(json.dumps(summary, indent=1))
