"""DF03 checks (best settings). Run: python -B -W ignore test_h.py
1. History features and the base logit read days 0..a only, for every cell; sigmoid(base logit) = persistence.
2. Version-stable rule: for horizon 60 it equals DF01/DF02's rule; for horizon 90 only fold 3's assessment role changes
   (96 CVEs), and training/selection roles are unchanged.
3. Settings: every arm's setting equals HP01's chosen.json (history: DEFAULT); every arm builds in every cell; the
   untrained forecast equals persistence; gradients reach the last layer; at horizon 60 (start days 0/7) the parameter
   count equals HP02's build_fc (history: DF02's build).
4. DF03's fit at (a, 60) reproduces saved fits exactly for arms without the graph (fold 1, seed 17: selected epoch,
   selection RMSE, every assessment forecast): HP02-C pooled_notab at a = 7 (best setting, dropout 0.3) and tabular at
   a = 0 (best setting), and DF02 history at a = 7.
5. Deterministic mode: a 1-epoch rgcn_notab fit at (30, 90) run twice gives bit-identical weights and forecasts.
6. Checkpoint round trip: the saved dict loads with weights_only=True, carries settings, their source and the selection
   criterion, and the rebuilt model reproduces the assessment forecast exactly.
7. Dropout (pooled best setting 0.3): registered on the network; two eval-mode passes are identical.
"""
import io, json, sys
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import forecast_h as FH
FR, FC, SM, HM = FH.FR, FH.FC, FH.SM, FH.HM
idx, S, CD = FH.load_series(); rng = np.random.default_rng(0)
ALL = FH.REUSED_CELLS + FH.CELLS

# 1. inputs read days 0..a only
for a, Z in ALL:
    clim = np.full(Z - a, 0.02); L = FH.base_logit(S, a, clim); S2 = S.copy(); S2[:, a + 1:] = rng.random((len(S), 90 - a))
    assert np.array_equal(L, FH.base_logit(S2, a, clim)) and np.array_equal(FC.history_features(S, a), FC.history_features(S2, a)), (a, Z)
    assert L.shape == (len(S), Z - a) and np.isfinite(L).all()
    assert np.abs(1 / (1 + np.exp(-L.astype(np.float64))) - FC.persistence(S, a, clim)).max() < 1e-6, (a, Z)
print('1 history features and base logit use days 0..a only; sigmoid(base logit) = persistence: ok')

# 2. version-stable rule
i1, S1, C1 = FC.load_series(); assert list(i1) == list(idx) and np.array_equal(C1, CD)
for f in (1, 2, 3):
    r60, r90, old = FH.roles(f, idx, CD, 60), FH.roles(f, idx, CD, 90), FC.roles(f, i1, C1)
    for r in old:
        assert np.array_equal(r60[r]['single'], old[r]['single']), (f, r)
        k = int((r60[r]['single'] & ~r90[r]['single']).sum()); assert k == (96 if (f, r) == (3, 'assessment') else 0), (f, r, k)
print('2 version-stable rule: horizon 60 = DF02; horizon 90 drops 96 fold-3 assessment CVEs only: ok')

# 3. settings, build, start at persistence
ch = json.load(open(FH.CHOSEN_PATH))
for arm, src in FH.SOURCE.items():
    assert FH.BEST[arm] == ({} if src is None else ch[src]['chosen']['cfg']), arm
print('3 settings: ' + '; '.join(f'{k} <- {v}' for k, v in FH.BEST_TAG.items()))
sys.path.insert(0, str(FC.ROOT / 'experiments/06_tpg_fixed')); import train as T, gnn as G
T.PREP = FC.PREP
D = G.make_data(T, str(FC.ROOT / 'experiments/12_full_rebuild/data'), str(FC.ROOT / 'experiments/14_gnn_redesign/topics/v5'))('D')
R = FH.roles(1, idx, CD, 90); ro = R['optimization']['rows']; has0 = ~np.isnan(S[ro, 0])
pick = np.concatenate([np.flatnonzero(has0)[:8], np.flatnonzero(~has0)[:8]])
cs = [R['optimization']['cve'][i] for i in pick]; rows = ro[pick]
z = np.load(f'{FC.PREP}/fold_1/predictors.npz'); st = torch.tensor(z['optimization_structured'][pick], dtype=torch.float32)
for a, Z in ALL:
    clim = np.clip(np.nanmean(S[ro][:, a + 1:Z + 1], 0), 1e-5, 1 - 1e-5)
    bl = torch.tensor(FH.base_logit(S[rows], a, clim)); pers = FC.persistence(S[rows], a, clim)
    for arm, (base, tab) in FH.ARMS.items():
        torch.manual_seed(0); net = FH.build(arm, a, Z, D, T, FH.BEST[arm])
        p = net(D.batch(cs, base) if base else None, st, torch.tensor(FC.history_features(S[rows], a)), bl)
        assert p.shape == (16, Z - a) and np.abs(p.detach().numpy().astype(np.float64) - pers).max() < 1e-6, (arm, a, Z)
        p.sum().backward(); assert net.head[2].weight.grad.abs().sum() > 0, (arm, a, Z)
        if Z == 60 and a in (0, 7):
            ref = FR.build(arm, a, D, T, G) if arm == 'history' else SM.build_fc(arm, a, D, T, {**HM.DEFAULT, **FH.BEST[arm]})
            assert sum(q.numel() for q in net.parameters()) == sum(q.numel() for q in ref.parameters()), (arm, a)
print('3 every arm x cell builds at its best setting, starts at persistence, gradients flow; HP02/DF02 parameter counts at horizon 60: ok')

# 4. reproduction of saved fits (arms without the graph)
HP02, DF02 = FC.ROOT / 'experiments/18_hp_sensitivity/fits', FC.ROOT / 'experiments/16_df02_residual/fits'
for arm, a, ref in [('pooled_notab', 7, f'{HP02}/fc_7_pooled_notab_tuned_f1_s17'), ('tabular', 0, f'{HP02}/fc_0_tabular_tuned_f1_s17'),
                    ('history', 7, f'{DF02}/history_a7_f1_s17')]:
    meta, pred, clim, ck = FH.fit(T, D, arm, a, 60, 1, 17)
    om = json.load(open(ref + '.json')); oz = np.load(ref + '.npz')
    if 'cfg' in om: assert {k: om['cfg'][k] for k in meta['cfg']} == meta['cfg'], (arm, om['cfg'], meta['cfg'])
    assert meta['epoch'] == om['epoch'] and meta['selection_rmse'] == om['selection_rmse'] and meta['cve'] == om['cve'], (arm, a, meta['epoch'], om['epoch'])
    assert np.array_equal(pred, oz['pred']) and np.array_equal(clim, oz['clim']), (arm, a)
    print(f'4 {arm} a={a}: {Path(ref).name} reproduced exactly (epoch {meta["epoch"]}, selection RMSE {meta["selection_rmse"]:.6f})', flush=True)

# 5. determinism of the graph arm
runs = [FH.fit(T, D, 'rgcn_notab', 30, 90, 1, 17, max_epochs=1) for _ in range(2)]
assert all(torch.equal(runs[0][3]['state_dict'][k], runs[1][3]['state_dict'][k]) for k in runs[0][3]['state_dict'])
assert np.array_equal(runs[0][1], runs[1][1]) and runs[0][0]['selection_rmse'] == runs[1][0]['selection_rmse']
print(f'5 rgcn_notab (30, 90), 1 epoch, run twice: bit-identical weights and forecasts (epoch {runs[0][0]["epoch"]}): ok')

# 6. checkpoint round trip (pooled_notab at its best setting, 30 -> 90, 2 epochs)
meta, pred, clim, ck = FH.fit(T, D, 'pooled_notab', 30, 90, 1, 17, max_epochs=2)
buf = io.BytesIO(); torch.save(ck, buf); buf.seek(0); c2 = torch.load(buf, weights_only=True)
for k in ('cfg', 'cfg_source', 'fixed', 'selection_criterion', 'selection_metric', 'selection_score', 'epoch', 'climatology',
          'selection_prediction', 'code', 'thresholds_note'):
    assert k in c2, k
assert c2['cfg'] == {**HM.DEFAULT, **FH.BEST['pooled_notab']}
a, Z, arm = c2['anchor'], c2['horizon'], c2['arm']
net = FH.build(arm, a, Z, D, T, c2['cfg']); net.load_state_dict(c2['state_dict'], strict=True); net.eval()
Ra = FH.roles(1, idx, CD, Z)['assessment']; Sa = S[Ra['rows']]
Xa = torch.tensor(FC.history_features(Sa, a)); Ba = torch.tensor(FH.base_logit(Sa, a, c2['climatology'].numpy().astype(np.float64)))
STa = torch.tensor(z['assessment_structured'], dtype=torch.float32); out = []
with torch.no_grad():
    for i in range(0, len(Ra['cve']), 64):
        sl = slice(i, i + 64); out.append(net(D.batch(Ra['cve'][sl], 'pooled'), STa[sl], Xa[sl], Ba[sl]).numpy())
assert np.array_equal(np.concatenate(out).astype(np.float64).astype(np.float32), pred), 'checkpoint does not reproduce the forecast'
print(f'6 checkpoint (pooled_notab 30->90, epoch {c2["epoch"]}) loads with weights_only=True, carries settings + source + criterion, reproduces the forecast: ok')

# 7. dropout registered and off in eval mode
net = FH.build('pooled_notab', 30, 90, D, T, FH.BEST['pooled_notab']); assert isinstance(getattr(net, 'dropout', None), torch.nn.Dropout)
net.eval(); x = (D.batch(cs, 'pooled'), st, torch.tensor(FC.history_features(S[rows], 30)), torch.tensor(FH.base_logit(S[rows], 30, np.full(60, .02))))
with torch.no_grad(): assert torch.equal(net(*x), net(*x))
print('7 dropout registered; eval-mode passes identical: ok')
print('ALL PASS')
