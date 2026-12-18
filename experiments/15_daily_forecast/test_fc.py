"""DF01 checks. Run: python -B -W ignore test_fc.py"""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import forecast as FC

idx, S, CD = FC.load_series(); rng = np.random.default_rng(0)

# 1. inputs never read days after the anchor
for a in FC.ANCHORS:
    X = FC.history_features(S, a); S2 = S.copy(); S2[:, a + 1:] = rng.random((len(S), 60 - a))
    assert np.array_equal(X, FC.history_features(S2, a)), a
    S3 = S.copy(); S3[:, :a + 1] = np.nan
    assert not np.array_equal(X, FC.history_features(S3, a)), a              # and they do read days 0..a
    assert X.shape == (len(S), 3 * (a + 1) + 3)
print('1 inputs use days 0..a only: ok')

# 2. persistence / climatology uses days 0..a only and repeats the last observed value
for a in FC.ANCHORS:
    clim = np.full(60 - a, 0.5); P = FC.persistence(S, a, clim); S2 = S.copy(); S2[:, a + 1:] = 1.0
    assert np.array_equal(P, FC.persistence(S2, a, clim))
    i = np.flatnonzero(~np.isnan(S[:, a]))[0]; assert np.all(P[i] == S[i, a])
    j = np.flatnonzero(np.isnan(S[:, :a + 1]).all(1))[0]; assert np.all(P[j] == .5)
print('2 persistence uses days 0..a only: ok')

# 3. cohort: fold roles, single-version flags, counts
tot = {}
for f in (1, 2, 3):
    R = FC.roles(f, idx, CD)
    for r in R: tot[(f, r)] = (len(R[r]['cve']), int(R[r]['single'].sum()))
    ch = CD[R['assessment']['rows']]; assert np.array_equal(R['assessment']['single'], ~((ch >= 1) & (ch <= 60)))
print('3 roles (all, single-version):', {f'{k[0]}/{k[1]}': v for k, v in tot.items()})
assess = sum(tot[(f, 'assessment')][0] for f in (1, 2, 3)); assert assess == 8053, assess

# 4. every arm builds and runs forward at both anchors (random weights, 5 CVEs)
import torch
sys.path.insert(0, str(FC.ROOT / 'experiments/06_tpg_fixed')); import train as T, gnn as G
T.PREP = FC.PREP
D = G.make_data(T, str(FC.ROOT / 'experiments/12_full_rebuild/data'), str(FC.ROOT / 'experiments/14_gnn_redesign/topics/v5'))('D')
R = FC.roles(1, idx, CD); cs = R['optimization']['cve'][:5]; rows = R['optimization']['rows'][:5]
z = np.load(f'{FC.PREP}/fold_1/predictors.npz'); st = torch.tensor(z['optimization_structured'][:5], dtype=torch.float32)
for a in FC.ANCHORS:
    for arm, (base, tab) in FC.ARMS.items():
        torch.manual_seed(0); net = FC.build(arm, a, D, T, G, np.full(60 - a, -5.0))
        b = D.batch(cs, base) if base else None
        p = net(b, st, torch.tensor(FC.history_features(S[rows], a)))
        assert p.shape == (5, 60 - a) and torch.all((p > 0) & (p < 1)), (arm, a)
        names = {n.split('.')[0] + ('.' + n.split('.')[1] if n.startswith('base.') else '') for n, _ in net.named_parameters()}
        assert ('base.struct' in names) == (tab and base is not None) and ('struct' in names) == (tab and base is None), (arm, names)
        assert ('base.head' not in names), arm
        print(f'4 {arm:13s} a={a}: {sum(p.numel() for p in net.parameters()):,} parameters, forward ok')
print('ALL PASS')
