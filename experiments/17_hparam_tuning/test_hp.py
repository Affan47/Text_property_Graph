"""HP01 checks. Run: python -B -W ignore test_hp.py [--quick]
1. Tuning mode never batches, predicts or returns the assessment role.
2. Every arm and every searched setting builds, runs forward/backward on 16 CVEs, and gives finite values.
3. With DEFAULT, pooled and nodes reproduce GN01's fits exactly (fold 1, seed 17: epoch, selection RMSE, every
   assessment prediction); skipped with --quick.
4. Dropout fix (2026-12-13): with dropout > 0, every arm registers a Dropout module, eval-mode predictions are
   identical across calls, and train mode still drops; the dropout = 0 state_dict keys equal the dropout > 0 keys.
5. A final-mode fit (2 epochs) returns the selection predictions, criterion and cut-offs.
"""
import itertools, json, sys
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import hp_model as HM
T, D = HM.load_data('D')
ids = json.load(open(f'{HM.PREP}/fold_1/ids.json')); A = set(ids['assessment'])

# 1. tuning mode never touches the assessment role
seen = []; orig = D.batch
D.batch = lambda cves, arm: (seen.extend(cves), orig(cves, arm))[1]
r, _ = HM.fit(T, D, 'nodes', {}, 1, 17, max_epochs=1)
D.batch = orig
assert seen and not (set(seen) & A) and 'prediction' not in r and 'cve' not in r, 'assessment touched in tuning mode'
assert set(seen) == set(ids['optimization']) | set(ids['selection'])
print(f'1 tuning mode batches only optimization + selection ({len(set(seen))} CVEs): ok')

# 2. every arm and setting builds and trains on a small batch
z = np.load(f'{HM.PREP}/fold_1/predictors.npz'); cs = ids['optimization'][:16]
st = torch.tensor(z['optimization_structured'][:16], dtype=torch.float32); mk = torch.tensor(z['optimization_D_mask'][:16], dtype=torch.float32)
y = torch.tensor(json.load(open(f'{HM.PREP}/fold_1/labels.json'))['optimization'][:16], dtype=torch.float32)
variants = [dict()] + [dict(layers=l) for l in (1, 2, 4)] + [dict(width=w) for w in (64, 128)] + \
           [dict(readout=r) for r in ('mean', 'sum', 'meanmax')] + [dict(jk=False), dict(bases=8), dict(dropout=.5), dict(layers=1, jk=False, readout='meanmax')]
n = 0
for arm in HM.ARMS:
    for v in variants:
        cfg = {**HM.DEFAULT, **v}; torch.manual_seed(0); net = HM.build(arm, cfg, D.vocab, T); net.train()
        b = None if arm == 'tabular' else D.batch(cs, 'pooled' if arm == 'pooled' else 'rgcn')
        q = net(b, st, mk); assert q.shape == (16,) and torch.isfinite(q).all(), (arm, v)
        ((torch.sigmoid(q) - y) ** 2).mean().backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters()), (arm, v); n += 1
print(f'2 {n} arm x setting forward/backward passes: ok')
for arm, loss, sch, clip, bs in [('rgcn', 'huber', 'cosine', 1.0, 32), ('pooled', 'logit_mse', 'plateau', 0.5, 64), ('tabular', 'mse', 'constant', 5.0, 16)]:
    r, _ = HM.fit(T, D, arm, dict(loss=loss, schedule=sch, clip=clip, batch=bs, layers=1), 1, 17, max_epochs=1)
    assert np.isfinite(r['selection_rmse']), (arm, loss); print(f'2 one-epoch fit {arm}/{loss}/{sch}/clip {clip}/batch {bs}: selection RMSE {r["selection_rmse"]:.5f}')

# 3. defaults reproduce GN01 exactly (pooled, nodes are bitwise deterministic on CPU)
if '--quick' not in sys.argv:
    for arm in ('pooled', 'nodes'):
        g = json.load(open(HM.ROOT / f'experiments/14_gnn_redesign/fits_B/v5_D_{arm}_f1_s17.json'))
        r, _ = HM.fit(T, D, arm, {}, 1, 17, predict_assessment=True)
        assert r['epoch'] == g['epoch'] and r['selection_rmse'] == g['selection_rmse'], (arm, r['epoch'], g['epoch'], r['selection_rmse'], g['selection_rmse'])
        assert r['cve'] == g['cve'] and np.array_equal(np.array(r['prediction']), np.array(g['prediction'])), arm
        assert r['params'] == g['params'], (arm, r['params'], g['params'])
        print(f'3 default {arm} reproduces GN01 exactly: epoch {r["epoch"]}, selection RMSE {r["selection_rmse"]:.6f}, {len(r["cve"])} predictions')
# 4. dropout is switched off by net.eval()
for arm in HM.ARMS:
    for pd_ in (.1, .5):
        torch.manual_seed(0); net = HM.build(arm, {**HM.DEFAULT, 'dropout': pd_}, D.vocab, T)
        assert any(isinstance(m, torch.nn.Dropout) for m in net.modules()), arm
        b = None if arm == 'tabular' else D.batch(cs, 'pooled' if arm == 'pooled' else 'rgcn')
        net.eval()
        with torch.no_grad(): e1, e2 = net(b, st, mk), net(b, st, mk)
        assert torch.equal(e1, e2), (arm, pd_, float((e1 - e2).abs().max()))
        net.train()
        with torch.no_grad(): t1, t2 = net(b, st, mk), net(b, st, mk)
        assert not torch.equal(t1, t2), (arm, pd_)
        assert set(net.state_dict()) == set(HM.build(arm, HM.DEFAULT, D.vocab, T).state_dict()), arm
print('4 dropout > 0: eval-mode predictions identical, train mode drops, state_dict keys unchanged, every arm: ok')
# 5. final-mode fit carries the checkpoint metadata
r, stt = HM.fit(T, D, 'nodes', {'dropout': .3}, 1, 17, max_epochs=2, predict_assessment=True, keep_state=True)
assert stt is not None and len(r['selection_prediction']) == len(ids['selection']) and r['selection_cve'] == ids['selection']
assert {'f1_max', 'top5', 'label'} <= set(r['thresholds']) and 'selection-role RMSE' in r['selection_criterion']
print(f"5 final-mode fit: epoch {r['epoch']}, cut-offs F1-max {r['thresholds']['f1_max']['cutoff']:.4f}, top-5% {r['thresholds']['top5']['cutoff']:.4f}, label 0.1: ok")
print('ALL PASS')
