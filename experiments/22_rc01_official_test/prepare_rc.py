"""RC01 labels: Day-60 EPSS for every official RD02 CVE (train 24,213 / validation 972 / test 3,977).

Source: DF04's data/series90.npz (RD04 restricted series, outcomes_restricted.jsonl.gz; day 60 already checked there
against the RD02 label for train and validation). Checks here:
  - roles equal KV01's data/roles.json (the roles of the KV01 graph packs);
  - train and validation: day 60 equals the production RD02 label (04_combined_text_inputs_v1 labels.json, target_day 60);
  - test: day 60 equals the Day-60 target in the earlier pipeline's FC01 Run 2 test report (predictions.csv) for every test CVE;
  - EPSS version in force on the Day-60 date (FC01 release schedule: v2 2022-02-04, v3 2023-03-07, v4 2025-03-17,
    v5 2026-06-15): train counts
    equal the frozen split (v1 10,653 / v2 13,403 / v3 157) and test equals FC01's target_version for every CVE.
Writes data/labels.npz (cve, role, y60, high = y60 >= 0.1, version60, published) and data/summary.json.
Labels are only read by rc_model.fit for train and validation, and by evaluate_rc.py for test.

    python -B -W ignore prepare_rc.py
"""
import csv, json
from datetime import date, timedelta
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
SERIES = ROOT / 'experiments/21_df04_official_test/data/series90.npz'
KV = ROOT / 'experiments/20_kev_classification'
LAB = ROOT / 'EPSS_TPG/04_data/03_reddit_collection/04_combined_text_inputs_v1/01_development/labels.json'
FC01 = ROOT / 'EPSS_TPG/05_results/08_fresh_studies/27_final_comparison_v1/01_reddit/test_report/predictions.csv'
RELEASES = [('v2', date(2022, 2, 4)), ('v3', date(2023, 3, 7)), ('v4', date(2025, 3, 17)), ('v5', date(2026, 6, 15))]   # FC01 protocol release_schedule


def version(d):
    v = 'v1'
    for name, start in RELEASES:
        if d >= start: v = name
    return v


def main():
    z = np.load(SERIES); cve = z['cve'].tolist(); role = z['role']; y = z['S'][:, 60].astype(float)
    roles = json.load(open(KV / 'data/roles.json')); kvl = json.load(open(KV / 'data/labels.json'))
    assert {r: sorted(c for c, s in zip(cve, role) if s == r) for r in roles} == {r: sorted(v) for r, v in roles.items()}, 'roles differ from KV01'
    assert np.isfinite(y).all(), 'missing Day-60 score'
    lab = json.load(open(LAB))
    for c, s, v in zip(cve, role, y):
        if s != 'test': assert lab[c]['target_day'] == 60 and lab[c]['target'] == v, c
    fc = {}
    with open(FC01) as f:
        for r in csv.DictReader(f):
            t = (float(r['target']), r['target_version'])
            assert fc.setdefault(r['cve'], t) == t, r['cve']
    test = [c for c, s in zip(cve, role) if s == 'test']
    assert set(fc) == set(test), 'FC01 test CVEs differ'
    pub = [kvl[c]['published'] for c in cve]
    ver = np.asarray([version(date.fromisoformat(p) + timedelta(days=60)) for p in pub])
    for i, (c, s) in enumerate(zip(cve, role)):
        if s == 'test': assert fc[c][0] == y[i] and fc[c][1] == ver[i], (c, fc[c], y[i], ver[i])
    tv = {v: int(((role == 'train') & (ver == v)).sum()) for v in ('v1', 'v2', 'v3', 'v4', 'v5')}
    assert tv == {'v1': 10653, 'v2': 13403, 'v3': 157, 'v4': 0, 'v5': 0}, tv
    high = (y >= .1).astype(np.int8)
    np.savez_compressed(HERE / 'data/labels.npz', cve=np.asarray(cve), role=role, y60=y, high=high, version60=ver, published=np.asarray(pub))
    summ = {}
    for r in ('train', 'validation', 'test'):
        m = role == r
        summ[r] = dict(n=int(m.sum()), high=int(high[m].sum()), high_rate=float(high[m].mean()), median=float(np.median(y[m])),
                       mean=float(y[m].mean()), version60={v: int((m & (ver == v)).sum()) for v in ('v1', 'v2', 'v3', 'v4', 'v5') if (m & (ver == v)).any()},
                       high_by_version={v: int((m & (ver == v) & (high == 1)).sum()) for v in ('v1', 'v2', 'v3', 'v4', 'v5') if (m & (ver == v)).any()})
    json.dump(summ, open(HERE / 'data/summary.json', 'w'), indent=1)
    print(json.dumps(summ, indent=1))
    print('checks passed: roles = KV01; train/validation = production RD02 labels; test = FC01 test targets and versions; '
          'train version counts = frozen split')


if __name__ == '__main__':
    main()
