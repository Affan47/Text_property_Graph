"""DF02 checks. Run: python -B -W ignore test_res.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import forecast_res as FR
FC = FR.FC
idx, S, CD = FC.load_series(); rng = np.random.default_rng(0)

# 1. the base logit reads days 0..a only, and its sigmoid is persistence
for a in FR.ANCHORS:
    clim = np.full(60 - a, 0.02); L = FR.base_logit(S, a, clim); S2 = S.copy(); S2[:, a + 1:] = rng.random((len(S), 60 - a))
    assert np.array_equal(L, FR.base_logit(S2, a, clim)), a
    P = FC.persistence(S, a, clim); assert np.abs(1 / (1 + np.exp(-L.astype(np.float64))) - P).max() < 1e-6, a
    assert np.isfinite(L).all(), a
print('1 base logit uses days 0..a only and equals persistence: ok')

# 2. every arm builds; before training its forecast equals persistence; gradients reach the last layer
import torch
sys.path.insert(0, str(FC.ROOT / 'experiments/06_tpg_fixed')); import train as T, gnn as G
T.PREP = FC.PREP
D = G.make_data(T, str(FC.ROOT / 'experiments/12_full_rebuild/data'), str(FC.ROOT / 'experiments/14_gnn_redesign/topics/v5'))('D')
R = FC.roles(1, idx, CD); ro = R['optimization']['rows']; has0 = ~np.isnan(S[ro, 0])
pick = np.concatenate([np.flatnonzero(has0)[:8], np.flatnonzero(~has0)[:8]])     # 8 with a day-0 value, 8 without
cs = [R['optimization']['cve'][i] for i in pick]; rows = ro[pick]
z = np.load(f'{FC.PREP}/fold_1/predictors.npz'); st = torch.tensor(z['optimization_structured'][pick], dtype=torch.float32)
for a in FR.ANCHORS:
    clim = np.clip(np.nanmean(S[R['optimization']['rows']][:, a + 1:61], 0), 1e-5, 1 - 1e-5)
    bl = torch.tensor(FR.base_logit(S[rows], a, clim)); pers = FC.persistence(S[rows], a, clim)
    assert 0 < (~np.isnan(S[rows, :a + 1])).any(1).sum() < 16 or a == 7       # values and climatology fallbacks at day 0
    for arm, (base, tab) in FR.ARMS.items():
        torch.manual_seed(0); net = FR.build(arm, a, D, T, G)
        b = D.batch(cs, base) if base else None
        p = net(b, st, torch.tensor(FC.history_features(S[rows], a)), bl)
        assert p.shape == (16, 60 - a), (arm, a)
        assert np.abs(p.detach().numpy().astype(np.float64) - pers).max() < 1e-6, (arm, a)
        p.sum().backward(); assert net.head[2].weight.grad.abs().sum() > 0, (arm, a)
        names = {n.split('.')[0] + ('.' + n.split('.')[1] if n.startswith('base.') else '') for n, _ in net.named_parameters()}
        assert ('base.struct' in names) == (tab and base is not None) and ('struct' in names) == (tab and base is None), (arm, names)
        assert 'base.head' not in names, arm
        print(f'2 {arm:13s} a={a}: {sum(q.numel() for q in net.parameters()):,} parameters; untrained forecast = persistence')

# 3. DF02 and DF01 differ only in the head's start and the residual: same encoders and parameter counts
for a in FR.ANCHORS:
    for arm in FR.ARMS:
        n1 = sum(q.numel() for q in FR.build(arm, a, D, T, G).parameters())
        n0 = sum(q.numel() for q in FC.build(arm, a, D, T, G, np.full(60 - a, -5.0)).parameters())
        assert n1 == n0, (arm, a, n1, n0)
print('3 parameter counts equal DF01 for all arms: ok')
print('ALL PASS')
