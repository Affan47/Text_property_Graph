"""HP02 checks: the default settings reproduce the earlier fits exactly, so 'tuned - default' isolates the settings.
  1. Day-60 regression, view DM, pooled default  == GN01 fits_B v5_DM_pooled_f1_s17 (epoch, selection RMSE, predictions)
  2. classification, view D, pooled default      == GN01 fits_T2 v5_D_pooled_f1_s17 (epoch, selection log loss, predictions)
  3. DF02 pooled_notab (day 7) and tabular (day 0) default == DF02 fits f1 s17 (epoch, selection RMSE, forecasts)
  4. every tuned configuration runs one epoch in every part (rgcn included since 20:42).
  5. thresholds(): toy cases, including a tie that must not be split; build_fc's dropout is switched off by eval().
  6. checkpoints: run_one writes <name>.pt; loading it (weights_only=True), rebuilding the network from the saved cfg and
     re-predicting reproduces the JSON's assessment and selection predictions (cls nodes tuned, reg tabular tuned, 3
     epochs); the DF02 checkpoint loads strictly into build_fc.
  The DF02 rgcn forecast networks and build_fc's rgcn (default settings) have identical initial weights.
Run: python -B -W ignore test_sens.py   (before HP01 has a chosen.json: HP01_CHOSEN=<path to a chosen.json>)
"""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import sens_model as SM, sens_run as SR
G1 = SM.ROOT / 'experiments/14_gnn_redesign'; DF2 = SM.ROOT / 'experiments/16_df02_residual/fits'

T, DM = SM.HM.load_data('DM'); _, DD = SM.HM.load_data('D')
r = SM.fit(T, DM, 'pooled', {}, 1, 17, task='reg', view='DM'); g = json.load(open(G1 / 'fits_B/v5_DM_pooled_f1_s17.json'))
assert (r['epoch'], r['selection_rmse'], r['prediction']) == (g['epoch'], g['selection_rmse'], g['prediction']), (r['epoch'], g['epoch'])
print(f'1 regression DM pooled default == GN01: epoch {r["epoch"]}, {len(r["prediction"])} predictions identical')
r = SM.fit(T, DD, 'pooled', {}, 1, 17, task='cls', view='D'); g = json.load(open(G1 / 'fits_T2/v5_D_pooled_f1_s17.json'))
assert (r['epoch'], r['selection_logloss'], r['prediction']) == (g['epoch'], g['selection_logloss'], g['prediction']), (r['epoch'], g['epoch'])
print(f'2 classification D pooled default == GN01 T2: epoch {r["epoch"]}, {len(r["prediction"])} predictions identical')
for arm, an in (('pooled_notab', 7), ('tabular', 0)):
    m, pred, clim = SM.fit_fc(T, DD, arm, an, 1, 17, {})
    g = json.load(open(DF2 / f'{arm}_a{an}_f1_s17.json')); z = np.load(DF2 / f'{arm}_a{an}_f1_s17.npz')
    assert m['epoch'] == g['epoch'] and m['selection_rmse'] == g['selection_rmse'] and np.array_equal(pred, z['pred']) and np.array_equal(clim, z['clim']), (arm, m['epoch'], g['epoch'])
    print(f'3 DF02 {arm} day {an} default == DF02: epoch {m["epoch"]}, forecasts identical {pred.shape}')
for part, x, arm in [('reg', 'DM', 'nodes'), ('reg', 'DM', 'tabular'), ('cls', 'D', 'nodes'), ('cls', 'DM', 'pooled'), ('reg', 'DM', 'rgcn'), ('cls', 'D', 'rgcn')]:
    r = SM.fit(T, DM if x == 'DM' else DD, arm, SR.TUNED[arm], 1, 17, task=part, view=x, max_epochs=1)
    print(f'4 tuned {arm} {part} {x}: one epoch ok, params {r["params"]:,}')
for arm in SR.FC_CFG:
    m, pred, _ = SM.fit_fc(T, DD, arm, 7, 1, 17, SR.TUNED[SR.FC_CFG[arm]], max_epochs=1)
    assert np.isfinite(pred).all(); print(f'4 tuned DF {arm} day 7: one epoch ok, params {m["params"]:,}')
import torch as _t
import gnn as GNN                                                                 # rgcn forecast: same initial weights as DF02
for arm in ('rgcn_notab', 'rgcn'):
    _t.manual_seed(17); a_ = SM.FR.build(arm, 7, DD, T, GNN); _t.manual_seed(17); b_ = SM.build_fc(arm, 7, DD, T, SM.HM.DEFAULT)
    pa, pb = list(a_.parameters()), list(b_.parameters())
    assert len(pa) == len(pb) and all(x.shape == y.shape and _t.equal(x, y) for x, y in zip(pa, pb)), arm
    print(f'5 DF02 {arm} vs build_fc default: {len(pa)} parameter tensors identical at initialisation ({sum(x.numel() for x in pa):,} values)')
for arm in SR.FC_CFG:                                                             # dropout fix also in build_fc
    net = SM.build_fc(arm, 7, DD, T, {**SM.HM.DEFAULT, 'dropout': .3})
    assert any(isinstance(m, _t.nn.Dropout) for m in net.modules()), arm
    net.eval(); assert all(not m.training for m in net.modules()), arm
print('5 build_fc with dropout > 0: Dropout registered and switched off by eval()')
th = SM.thresholds([.9, .8, .7, .6, .5], [.5, 0, .5, 0, 0], 'cls')
assert (th['f1_max']['cutoff'], th['f1_max']['true_pos'], round(th['f1_max']['f1'], 3), th['top5']['cutoff']) == (.7, 2, .8, .9), th
th = SM.thresholds([.9, .7, .7, .1], [0, .5, 0, 0], 'reg')
assert (th['f1_max']['cutoff'], th['f1_max']['flagged'], th['f1_max']['f1']) == (.7, 3, .5) and th['label']['flagged'] == 4, th
print('5 thresholds: F1-max, top-5% and label cut-offs correct on toy cases (ties kept together)')
import tempfile, torch
tmp = tempfile.mkdtemp(dir=str(HERE.parents[1] / 'experiments/18_hp_sensitivity'), prefix='_test_ckpt_')
ids = json.load(open(f'{SM.PREP}/fold_1/ids.json')); z = np.load(f'{SM.PREP}/fold_1/predictors.npz')
for j in [('cls', 'D', 'nodes', 'tuned', 1, 17), ('reg', 'DM', 'tabular', 'tuned', 1, 17)]:
    nm = SR.run_one(j, tmp, 3); r = json.load(open(f'{tmp}/{nm}.json')); ck = torch.load(f'{tmp}/{nm}.pt', weights_only=True)
    D_ = DM if j[1] == 'DM' else DD; arm = j[2]
    assert ck['cfg'] == r['cfg'] == {**SM.HM.DEFAULT, **SR.TUNED[arm]} and ck['epoch'] == r['epoch'] and ck['thresholds'] == r['thresholds']
    net = SM.HM.build(arm, ck['cfg'], D_.vocab, T); net.load_state_dict(ck['state_dict'], strict=True); net.eval()
    for role, key in (('assessment', 'prediction'), ('selection', 'selection_prediction')):
        S_ = torch.tensor(z[f'{role}_structured'], dtype=torch.float32); M_ = torch.tensor(z[f'{role}_{j[1]}_mask'], dtype=torch.float32); out = []
        with torch.no_grad():
            for i in range(0, len(ids[role]), 64):
                sl = slice(i, i + 64); b = None if arm == 'tabular' else D_.batch(ids[role][sl], 'pooled' if arm == 'pooled' else 'rgcn')
                out.append(torch.sigmoid(net(b, S_[sl], M_[sl])).numpy())
        diff = np.abs(np.concatenate(out).astype(float) - np.asarray(r[key])).max(); assert diff == 0, (nm, role, diff)
    print(f"6 checkpoint {nm}: epoch {ck['epoch']}/{ck['epochs_run']}, {ck['selection_metric']} {ck['selection_score']:.5f}, "
          f"F1-max cut-off {ck['thresholds']['f1_max']['cutoff']:.4f}, top-5% cut-off {ck['thresholds']['top5']['cutoff']:.4f}; "
          f"reloaded predictions identical")
for arm in ('pooled_notab', 'rgcn_notab'):
    nm = SR.run_one(('fc', '7', arm, 'tuned', 1, 17), tmp, 1); ck = torch.load(f'{tmp}/{nm}.pt', weights_only=True)
    SM.build_fc(arm, 7, DD, T, ck['cfg']).load_state_dict(ck['state_dict'], strict=True)
    print(f"6 checkpoint {nm}: epoch {ck['epoch']}, loads strictly into build_fc")
import shutil; shutil.rmtree(tmp)
print('ALL PASS')
