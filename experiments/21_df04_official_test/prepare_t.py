"""DF04 step 1: daily EPSS series (days 0-90) for every CVE of the official RD02 roles (train 24,213 / validation 972 /
test 3,977), the roles KV01 uses and the roles the DF01-DF03 folds were cut from.
Same source and parsing rule as DF03's prepare_series90.py (RD04 restricted series, outcomes_restricted.jsonl.gz).
Checks: day 60 equals the RD02 Day-60 label for every train and validation CVE (04_combined_text_inputs_v1 labels.json);
day 60 is observed for every test CVE (RD02 requires it); for the 13,378 fold CVEs, days 0-90 and change_day equal DF03's
series90.npz exactly.
Writes data/series90.npz (cve, role, S[n, 91] with NaN for unobserved days, change_day: day the EPSS model version
changes, -1 if none) and data/summary.json (per role: observed days, version changes, highs).

    python -B prepare_t.py
"""
import gzip, json, re
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
SRC = ROOT / 'EPSS_TPG/05_results/03_dataset_analysis/02_reddit_dataset/04_premodeling_gates_v1/stage1_sanitization/outcomes_restricted.jsonl.gz'
LAB = ROOT / 'EPSS_TPG/04_data/03_reddit_collection/04_combined_text_inputs_v1/01_development/labels.json'
ROLES = ROOT / 'experiments/20_kev_classification/data/roles.json'
DF03 = ROOT / 'experiments/19_df03_horizons/data/series90.npz'

roles = json.load(open(ROLES)); role = {c: r for r in roles for c in roles[r]}
assert [len(roles[r]) for r in ('train', 'validation', 'test')] == [24213, 972, 3977]
lab = json.load(open(LAB))
pat = re.compile(rb'"cve"\s*:\s*"(CVE-\d{4}-\d+)"')
rows = {}
for line in gzip.open(SRC):
    m = pat.search(line)
    if not m or m.group(1).decode() not in role: continue
    r = json.loads(line); c = r['cve']; assert c == m.group(1).decode() and c not in rows
    e = r['epss_outcomes']; days = sorted(e['epss_scores']); assert len(days) == 91
    s = np.array([np.nan if e['epss_scores'][d] is None else float(e['epss_scores'][d]) for d in days])
    st = [e['epss_score_status'][d] for d in days]
    assert all((v == v) == (x == 'OBSERVED') for v, x in zip(s, st)), c
    cd = e.get('epss_version_change_day'); rows[c] = (s, -1 if not e['epss_version_changed'] or cd is None else int(cd))
assert set(rows) == set(role), (len(rows), len(role))
cves = sorted(rows); S = np.stack([rows[c][0] for c in cves]); CD = np.array([rows[c][1] for c in cves]); R = np.array([role[c] for c in cves])
for i, c in enumerate(cves):
    if R[i] != 'test': assert S[i, 60] == lab[c]['target'] and lab[c]['target_day'] == 60, f'{c}: day 60 differs from the RD02 label'
    else: assert not np.isnan(S[i, 60]), f'{c}: test CVE without a Day-60 score'
old = np.load(DF03); pos = {c: i for i, c in enumerate(cves)}; k = np.array([pos[c] for c in old['cve']])
assert np.array_equal(old['change_day'], CD[k]) and np.array_equal(np.nan_to_num(old['S'], nan=-1), np.nan_to_num(S[k], nan=-1)), 'fold CVEs differ from DF03'
np.savez_compressed(HERE / 'data/series90.npz', cve=np.array(cves), role=R, S=S, change_day=CD)
obs = ~np.isnan(S)
summary = {}
for r in ('train', 'validation', 'test'):
    m = R == r; ch = CD[m]
    summary[r] = dict(cves=int(m.sum()), observed_by_day={d: int(obs[m, d].sum()) for d in (0, 7, 30, 60, 90)},
                      version_change={'none': int((ch < 0).sum()), 'days_1_60': int(((ch >= 1) & (ch <= 60)).sum()),
                                      'days_61_90': int(((ch >= 61) & (ch <= 90)).sum()), 'other': int(((ch == 0) | (ch > 90)).sum())},
                      high_day60=int((S[m, 60] >= .1).sum()), high_day90=int((np.nan_to_num(S[m, 90]) >= .1).sum()))
json.dump(summary, open(HERE / 'data/summary.json', 'w'), indent=1)
print(json.dumps(summary, indent=1)); print('fold CVEs equal DF03 series90 exactly:', len(k))
