"""RC01 checks (after prepare_rc.py, before train_rc.py). Each prints PASS or raises.

 1 roles, labels, inputs: RD02 sizes; roles equal KV01's; high counts 723 / 9 / 30; inputs() returns no test labels,
   keeps the 8 link columns (structured rows equal KV01 structured.npz unzeroed) and the KV01 source flags; fit() refuses
   test labels
 2 settings: every arm's setting equals its model type's HP01 choice in chosen.json
 3 training loop = HP01 / HP02: rc_model.fit on fold-1 inputs (FR01 pack, within-version prepared fold, rng_fold 1,
   non-deterministic mode as those runs) reproduces exactly
     reg pooled t4 and reg tabular t57 = HP01 fits_final *_tuned_f1_s17 (epoch, selection RMSE, every selection and
     assessment prediction), cls pooled t4 with log-loss selection = HP02 cls_D_pooled_tuned_f1_s17
 4 networks: parameter counts on the KV01 pack equal the HP02 fits of the same model type and setting ('_notab' arms
   build the same network, with a zero structured input)
 5 rgcn determinism and checkpoint round trip (view D, small fixed subset, reg twice for 2 epochs, cls once): bit-identical
   weights and test predictions; a network rebuilt from the saved checkpoint reproduces the stored validation and test
   predictions; cls checkpoint holds the max-F1 cut-off
 6 test isolation (tabular, subset, reg, 3 epochs): noise added to the test inputs changes only the test predictions;
   the epoch, the weights and the validation predictions are identical

    python -B -W ignore test_rc.py
"""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path.insert(0, str(HERE))
import rc_model as RM
HM, KM = RM.HM, RM.KM
HP01 = ROOT / 'experiments/17_hparam_tuning/fits_final'; HP02 = ROOT / 'experiments/18_hp_sensitivity/fits'
SCR = Path('/tmp/epss_tpg_scratch')


def ok(n, msg): print(f'PASS {n}: {msg}', flush=True)


def check1():
    roles = json.load(open(RM.KV / 'data/roles.json')); lab = np.load(HERE / 'data/labels.npz')
    assert [len(roles[s]) for s in ('train', 'validation', 'test')] == [24213, 972, 3977]
    r = dict(zip(lab['cve'].tolist(), lab['role'].tolist()))
    assert all(r[c] == s for s in roles for c in roles[s]) and len(r) == 29162
    hi = {s: int(lab['high'][lab['role'] == s].sum()) for s in roles}
    assert hi == {'train': 723, 'validation': 9, 'test': 30}, hi
    assert np.array_equal(lab['high'], (lab['y60'] >= .1).astype(np.int8))
    ids, S, M, Y = RM.inputs('DM')
    assert 'test' not in Y and ids == roles
    z = np.load(RM.KV / 'data/structured.npz'); pos = {c: i for i, c in enumerate(z['ids'].tolist())}
    for s in roles: assert np.array_equal(S[s], z['X'][[pos[c] for c in roles[s]]].astype(np.float32)), s
    assert all(np.abs(S[s][:, z['link_cols']]).sum() > 0 for s in roles), 'link columns should be kept'
    _, _, Mk, _ = KM.inputs('DM')
    assert all(np.array_equal(M[s], Mk[s]) for s in roles)
    refused = False
    try: RM.fit(None, None, 'D', 'tabular', 'reg', 17, inputs_=(ids, S, M, {**Y, 'test': np.zeros(3977)}))
    except AssertionError as e: refused = 'must not receive test labels' in str(e)
    assert refused, 'fit() accepted test labels'
    ok(1, f"roles = KV01 (24,213/972/3,977); high {hi}; links kept; source flags = KV01; no test labels in fit inputs; "
          f"DM post flag train {M['train'][:, 1].mean():.3f} / validation {M['validation'][:, 1].mean():.3f} / test {M['test'][:, 1].mean():.3f}")


def check2():
    ch = json.load(open(KM.CHOSEN_PATH))
    for arm, (base, _) in RM.ARMS.items(): assert RM.BEST[arm] == ch[base]['chosen']['cfg'], arm
    ok(2, '; '.join(f'{a} <- {t}' for a, t in RM.BEST_TAG.items()))


def fold_inputs(fold, view='D'):
    p = HM.PREP; ids = json.load(open(f'{p}/fold_{fold}/ids.json')); y = json.load(open(f'{p}/fold_{fold}/labels.json'))
    z = np.load(f'{p}/fold_{fold}/predictors.npz'); m = {'train': 'optimization', 'validation': 'selection', 'test': 'assessment'}
    return ({r: ids[o] for r, o in m.items()}, {r: z[f'{o}_structured'].astype(np.float32) for r, o in m.items()},
            {r: z[f'{o}_{view}_mask'].astype(np.float32) for r, o in m.items()}, {r: np.asarray(y[m[r]], float) for r in ('train', 'validation')})


def check3():
    T, D = HM.load_data('D')                                                        # FR01 pack + GN01 topics (HP01/HP02 data)
    inp = fold_inputs(1)
    for task, arm, ref, sel in (('reg', 'pooled', HP01 / 'pooled_tuned_f1_s17.json', 'f1'), ('reg', 'tabular', HP01 / 'tabular_tuned_f1_s17.json', 'f1'),
                                ('cls', 'pooled', HP02 / 'cls_D_pooled_tuned_f1_s17.json', 'logloss')):
        f = json.load(open(ref)); assert {**HM.DEFAULT, **RM.BEST[arm]} == f['cfg'], (arm, 'setting differs from the reference fit')
        m, _ = RM.fit(T, D if arm != 'tabular' else None, 'D', arm, task, 17, deterministic=False, inputs_=inp, rng_fold=1, cls_select=sel)
        key = 'selection_rmse' if task == 'reg' else 'selection_logloss'
        assert m['epoch'] == f['epoch'] and m['epochs_run'] == f['epochs_run'] and m['selection_score'] == f[key], (task, arm, m['epoch'], f['epoch'], m['selection_score'], f[key])
        assert m['validation_prediction'] == f['selection_prediction'] and m['test_prediction'] == f['prediction'], (task, arm, 'predictions differ')
        assert m['test_cve'] == f['cve'] and m['thresholds'] == f['thresholds'], (task, arm)
        print(f'  {task} {arm}: epoch {m["epoch"]}/{m["epochs_run"]}, {key} {m["selection_score"]:.6f}, {len(f["prediction"]):,} assessment predictions identical', flush=True)
    ok(3, 'rc_model.fit reproduces HP01 reg pooled/tabular and HP02 cls pooled fold-1 fits exactly (loop, loss, schedule, selection, cut-offs)')


def check4(D, T):
    for typ in ('rgcn', 'nodes', 'pooled', 'tabular'):
        f = json.load(open(HP02 / f'reg_DM_{typ}_tuned_f1_s17.json'))
        n = sum(p.numel() for p in HM.build(typ, {**HM.DEFAULT, **RM.BEST[typ]}, D.vocab, T).parameters()); assert n == f['params'], (typ, n, f['params'])
    ok(4, 'parameter counts on the KV01 pack equal the HP02 fits of the same model type and setting')


def subset_inputs(view):
    ids, S, M, Y = RM.inputs(view, with_test_labels=True)
    rng = np.random.default_rng(5); pick = {}
    for r, npos, nneg in (('train', 40, 360), ('validation', 9, 111), ('test', 10, 50)):
        hi, lo = np.flatnonzero(Y[r] >= .1), np.flatnonzero(Y[r] < .1)
        pick[r] = np.sort(np.r_[rng.choice(hi, npos, replace=False), rng.choice(lo, nneg, replace=False)])
    return ({r: [ids[r][i] for i in pick[r]] for r in pick}, {r: S[r][pick[r]] for r in pick}, {r: M[r][pick[r]] for r in pick},
            {r: Y[r][pick[r]] for r in ('train', 'validation')})


def check5(D, T):
    import torch
    inp = subset_inputs('D')
    m1, c1 = RM.fit(T, D, 'D', 'rgcn', 'reg', 17, max_epochs=2, inputs_=inp); m2, c2 = RM.fit(T, D, 'D', 'rgcn', 'reg', 17, max_epochs=2, inputs_=inp)
    assert all(torch.equal(c1['state_dict'][k], c2['state_dict'][k]) for k in c1['state_dict']), 'rgcn weights differ'
    assert m1['test_prediction'] == m2['test_prediction'] and m1['epoch'] == m2['epoch']
    m3, c3 = RM.fit(T, D, 'D', 'rgcn', 'cls', 17, max_epochs=2, inputs_=inp)
    for ck in (c1, c3):
        p = SCR / 'rc01_ckpt.pt'; torch.save(ck, p); ck = torch.load(p)
        net = HM.build('rgcn', ck['cfg'], D.vocab, T); net.load_state_dict(ck['state_dict']); net.eval()
        ids, S, M, _ = inp
        with torch.no_grad():
            for r, ref in (('validation', ck['selection_prediction']), ('test', ck['test_prediction'])):
                q = torch.sigmoid(net(D.batch(ids[r], 'rgcn'), torch.tensor(S[r]), torch.tensor(M[r]))).float()
                assert torch.allclose(q, ref, atol=1e-6), (ck['task'], r)
        assert set(ck) >= {'state_dict', 'cfg', 'cfg_source', 'selection_criterion', 'selection_score', 'thresholds', 'test_prediction', 'epoch'}
        p.unlink()
    assert 'label' in c1['thresholds'] and 'f1_max' in c3['thresholds']
    ok(5, f"rgcn D subset: reg runs bit-identical (epoch {m1['epoch']}); reg and cls checkpoints reproduce validation and test predictions; "
          f"cls cut-off {c3['thresholds']['f1_max']['cutoff']:.4f} (validation F1 {m3['validation_f1']:.3f})")


def check6():
    import torch
    ids, S, M, Y = subset_inputs('D')
    a, ca = RM.fit(None, None, 'D', 'tabular', 'reg', 17, max_epochs=3, inputs_=(ids, S, M, Y))
    S2 = dict(S); S2['test'] = S['test'] + np.random.default_rng(9).normal(0, 1, S['test'].shape).astype(np.float32)
    b, cb = RM.fit(None, None, 'D', 'tabular', 'reg', 17, max_epochs=3, inputs_=(ids, S2, M, Y))
    assert a['epoch'] == b['epoch'] and a['validation_prediction'] == b['validation_prediction'] and a['thresholds'] == b['thresholds']
    assert all(torch.equal(ca['state_dict'][k], cb['state_dict'][k]) for k in ca['state_dict'])
    assert a['test_prediction'] != b['test_prediction']
    ok(6, 'noise in the test inputs changes only the test predictions (epoch, weights, validation predictions and cut-offs identical)')


if __name__ == '__main__':
    check1(); check2(); check3()
    import train as T
    D = RM.load_data('D')[1]
    check4(D, T); check5(D, T); check6()
    print('ALL PASS')
