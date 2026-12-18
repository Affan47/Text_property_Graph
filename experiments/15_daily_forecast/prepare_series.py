"""DF01 step 1: daily EPSS series (days 0-60) for the 13,378 FC01 fold CVEs (all RD04 train; official validation/test never read).
Source: RD04 restricted series. Each line's CVE ID is matched as raw text first and only fold-CVE lines are parsed.
Writes data/series.npz (cve, S[n, 61] with NaN for unobserved days, change_day: day the EPSS model version changes, -1 if none)
and data/summary.json (availability by day, version changes, flatness). Checks day 60 == the fold label for every CVE.

    python -B prepare_series.py
"""
import gzip, json, re
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
PREP = ROOT / 'EPSS_TPG/05_results/08_fresh_studies/13_within_version_pooled_v1/01_reddit/v2/full/prepared/main'
SRC = ROOT / 'EPSS_TPG/05_results/03_dataset_analysis/02_reddit_dataset/04_premodeling_gates_v1/stage1_sanitization/outcomes_restricted.jsonl.gz'
MAN = ROOT / 'EPSS_TPG/05_results/03_dataset_analysis/02_reddit_dataset/08_rd01_source_lock_v1/rd01_frozen_manifest.json'

lab = {}
for f in (1, 2, 3):
    I = json.load(open(PREP / f'fold_{f}/ids.json')); L = json.load(open(PREP / f'fold_{f}/labels.json'))
    for role in I:
        for c, y in zip(I[role], L[role]): assert lab.setdefault(c, y) == y; lab[c] = y
train = set(json.load(open(MAN))['tasks']['RD04']['ids']['train']); assert set(lab) <= train, 'fold CVE outside RD04 train'
pat = re.compile(rb'"cve"\s*:\s*"(CVE-\d{4}-\d+)"')
rows = {}
for line in gzip.open(SRC):
    m = pat.search(line)
    if not m or m.group(1).decode() not in lab: continue            # never parse non-fold rows
    r = json.loads(line); c = r['cve']; assert c == m.group(1).decode() and c not in rows
    e = r['epss_outcomes']; days = sorted(e['epss_scores']); assert len(days) == 91
    s = np.array([np.nan if e['epss_scores'][d] is None else float(e['epss_scores'][d]) for d in days[:61]])
    st = [e['epss_score_status'][d] for d in days[:61]]
    assert all((v == v) == (x == 'OBSERVED') for v, x in zip(s, st)), c
    cd = e.get('epss_version_change_day'); rows[c] = (s, -1 if not e['epss_version_changed'] or cd is None else int(cd))
assert set(rows) == set(lab), (len(rows), len(lab))
cves = sorted(rows); S = np.stack([rows[c][0] for c in cves]); CD = np.array([rows[c][1] for c in cves])
y = np.array([lab[c] for c in cves]); assert np.allclose(S[:, 60], y, atol=0, rtol=0), 'day 60 differs from the fold label'
np.savez_compressed(HERE / 'data/series.npz', cve=np.array(cves), S=S.astype(np.float64), change_day=CD)
obs = ~np.isnan(S); cross = (CD >= 1) & (CD <= 60)
anc = {a: {'any_observed_0_to_a': int(obs[:, :a + 1].any(1).sum()), 'observed_on_a': int(obs[:, a].sum())} for a in range(8)}
last7 = np.array([s[:8][~np.isnan(s[:8])][-1] if (~np.isnan(s[:8])).any() else np.nan for s in S])
summary = {'cves': len(cves), 'day60_equals_label': True, 'version_change_day_1_to_60': int(cross.sum()),
           'single_version_0_to_60': int((~cross).sum()), 'availability_by_anchor': anc,
           'complete_days_1_to_60': int(obs[:, 1:61].all(1).sum()), 'complete_days_8_to_60': int(obs[:, 8:61].all(1).sum()),
           'high_day60': int((y >= .1).sum()), 'high_day60_single_version': int(((y >= .1) & ~cross).sum()),
           'abs_day60_minus_last_by_day7': {q: float(np.nanpercentile(np.abs(S[:, 60] - last7), q)) for q in (50, 75, 90, 99)},
           'no_epss_by_day7': int(np.isnan(last7).sum())}
json.dump(summary, open(HERE / 'data/summary.json', 'w'), indent=1); print(json.dumps(summary, indent=1))
