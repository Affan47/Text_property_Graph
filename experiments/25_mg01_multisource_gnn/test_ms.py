"""MG01 checks (before train_ms.py). Each prints PASS or raises.

 1 roles, labels, inputs (every view): MT01 sizes 2,546 / 1,104 / 651; high 132 / 50 / 21; inputs() returns no test
   labels; structured rows equal MT01 structured.npz X60 (and differ from X on 724 / 155 / 62 rows, as MT01 recorded);
   the 8 link columns kept; source flags equal the view's variant index; fit() refuses test labels
 2 settings: every arm's setting equals its model type's HP01 choice in chosen.json (rc_model.BEST)
 3 packs: per view, cve_to_object covers the 4,301 role CVEs and equals the variant index object keys; the edge-label
   vocabularies equal KV01's Reddit packs, so parameter counts per model type equal the HP02 fits of the same setting
 4 rgcn determinism and checkpoint round trip (view DMU, fixed subset, reg twice for 2 epochs, cls once): bit-identical
   weights and test predictions; a network rebuilt from the saved checkpoint reproduces the stored validation and test
   predictions; meta and checkpoint carry the multisource settings (X60, roles, code hashes)
 5 test isolation (tabular, subset, reg, 3 epochs): noise in the test inputs changes only the test predictions
 6 large graphs (DM and DMU): the 64-graph prediction batch that holds the largest validation graph (132,663 nodes) and
   the largest test graph runs through rgcn, nodes and pooled in eval mode with finite outputs; time and peak memory
   are printed; one training step on the 8 largest train graphs is finite

    python -B -W ignore test_ms.py
"""
import json, resource, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path.insert(0, str(HERE))
import ms_model as MS
RM, HM, KM = MS.RM, MS.HM, MS.KM
HP02 = ROOT / 'experiments/18_hp_sensitivity/fits'
SCR = Path('/tmp/epss_tpg_scratch')


def ok(n, msg): print(f'PASS {n}: {msg}', flush=True)


def check1():
    roles = json.load(open(MS.DATA / 'roles.json')); lab = json.load(open(MS.DATA / 'labels.json'))
    assert [len(roles[s]) for s in ('train', 'validation', 'test')] == [2546, 1104, 651]
    assert all(lab[c]['role'] == s for s in roles for c in roles[s]) and len(lab) == 4301
    hi = {s: sum(lab[c]['y60'] >= .1 for c in roles[s]) for s in roles}
    assert hi == {'train': 132, 'validation': 50, 'test': 21}, hi
    assert all(bool(lab[c]['high']) == (lab[c]['y60'] >= .1) for c in lab)
    z = np.load(MS.DATA / 'structured.npz'); pos = {c: i for i, c in enumerate(z['ids'].tolist())}; names = z['names'].tolist()
    link = [i for i, n in enumerate(names) if 'url' in n]
    assert len(link) == 8, names
    diff = {s: int((np.abs(z['X'][[pos[c] for c in roles[s]]] - z['X60'][[pos[c] for c in roles[s]]]).sum(1) > 0).sum()) for s in roles}
    assert diff == {'train': 724, 'validation': 155, 'test': 62}, diff
    flags = {}
    for view, folder in MS.VIEWS.items():
        ids, S, M, Y = MS.inputs(view)
        assert 'test' not in Y and ids == roles
        idx = json.load(open(MS.MT / f'cache/variants/{folder}/index.json'))
        for s in roles:
            assert np.array_equal(S[s], z['X60'][[pos[c] for c in roles[s]]].astype(np.float32)), (view, s)
            assert np.abs(S[s][:, link]).sum() > 0, 'link columns should be kept'
            assert np.array_equal(M[s], np.asarray([[float(idx[c]['source_mask'][k]) for k in 'DMGN'] for c in roles[s]], np.float32))
            assert np.array_equal(Y.get(s, np.asarray([lab[c]['y60'] for c in roles[s]])), np.asarray([lab[c]['y60'] for c in roles[s]]))
        assert M['train'][:, 0].min() == 1
        flags[view] = '/'.join(f"{M[s][:, 1:].max(1).mean():.2f}" for s in ('train', 'validation', 'test'))
    refused = False
    ids, S, M, Y = MS.inputs('D', with_test_labels=True)
    try: MS.fit(None, None, 'D', 'tabular', 'reg', 17, inputs_=(ids, S, M, Y))
    except AssertionError as e: refused = 'must not receive test labels' in str(e)
    assert refused, 'fit() accepted test labels'
    ok(1, f"roles 2,546/1,104/651; high {hi}; X60 rows (differ from X on {diff}); 8 link columns kept; flags = variant index; "
          f"no test labels in fit inputs; share with a non-D source (train/validation/test): " + '; '.join(f'{v} {f}' for v, f in flags.items()))


def check2():
    ch = json.load(open(KM.CHOSEN_PATH))
    for arm, (base, _) in RM.ARMS.items(): assert RM.BEST[arm] == ch[base]['chosen']['cfg'], arm
    ok(2, '; '.join(f'{a} <- {t}' for a, t in RM.BEST_TAG.items()))


def check3(T, data):
    roles = json.load(open(MS.DATA / 'roles.json')); allc = sorted(c for s in roles for c in roles[s])
    kv = json.load(open(RM.KV / 'data/D/index.json'))['vocab']
    for view, folder in MS.VIEWS.items():
        D = data[view]; idx = json.load(open(MS.MT / f'cache/variants/{folder}/index.json'))
        assert sorted(D.idx['cve_to_object']) == allc, view
        assert all(D.idx['cve_to_object'][c] == idx[c]['object_key'] for c in allc), view
        assert {k: len(v) for k, v in D.idx['vocab'].items()} == {k: len(v) for k, v in kv.items()}, view
        assert len(D.trow) == len(D.tvec) and (len(D.trow) == 0 or D.trow.max() < D.nptr[-1]), view
    D = data['DM']
    for typ in ('rgcn', 'nodes', 'pooled', 'tabular'):
        f = json.load(open(HP02 / f'reg_DM_{typ}_tuned_f1_s17.json'))
        n = sum(p.numel() for p in HM.build(typ, {**HM.DEFAULT, **RM.BEST[typ]}, D.vocab, T).parameters()); assert n == f['params'], (typ, n, f['params'])
    ok(3, 'every view covers the 4,301 CVEs with the variant-index objects; vocabulary sizes = KV01; parameter counts = HP02 fits of the same setting')


def subset_inputs(view):
    ids, S, M, Y = MS.inputs(view, with_test_labels=True)
    rng = np.random.default_rng(5); pick = {}
    for r, npos, nneg in (('train', 40, 360), ('validation', 9, 111), ('test', 10, 50)):
        hi, lo = np.flatnonzero(Y[r] >= .1), np.flatnonzero(Y[r] < .1)
        pick[r] = np.sort(np.r_[rng.choice(hi, npos, replace=False), rng.choice(lo, nneg, replace=False)])
    return ({r: [ids[r][i] for i in pick[r]] for r in pick}, {r: S[r][pick[r]] for r in pick}, {r: M[r][pick[r]] for r in pick},
            {r: Y[r][pick[r]] for r in ('train', 'validation')})


def check4(T, D):
    import torch
    inp = subset_inputs('DMU')
    m1, c1 = MS.fit(T, D, 'DMU', 'rgcn', 'reg', 17, max_epochs=2, inputs_=inp); m2, c2 = MS.fit(T, D, 'DMU', 'rgcn', 'reg', 17, max_epochs=2, inputs_=inp)
    assert all(torch.equal(c1['state_dict'][k], c2['state_dict'][k]) for k in c1['state_dict']), 'rgcn weights differ'
    assert m1['test_prediction'] == m2['test_prediction'] and m1['epoch'] == m2['epoch']
    m3, c3 = MS.fit(T, D, 'DMU', 'rgcn', 'cls', 17, max_epochs=2, inputs_=inp)
    for m, ck in ((m1, c1), (m3, c3)):
        assert ck['fixed'] is not None and 'X60' in ck['fixed']['structured'] and m['fixed'] == ck['fixed'] and ck['dataset'] == 'multisource (MT01)'
        assert ck['fixed']['max_epochs'] == 2 and ck['fixed']['cls_select'] == 'f1' and ck['code'] == MS.CODE and 'ms_model.py' in ck['code']
        p = SCR / 'mg01_ckpt.pt'; torch.save(ck, p); ck = torch.load(p)
        net = HM.build('rgcn', ck['cfg'], D.vocab, T); net.load_state_dict(ck['state_dict']); net.eval()
        ids, S, M, _ = inp
        with torch.no_grad():
            for r, ref in (('validation', ck['selection_prediction']), ('test', ck['test_prediction'])):
                q = torch.sigmoid(net(D.batch(ids[r], 'rgcn'), torch.tensor(S[r]), torch.tensor(M[r]))).float()
                assert torch.allclose(q, ref, atol=1e-6), (ck['task'], r)
        assert set(ck) >= {'state_dict', 'cfg', 'cfg_source', 'selection_criterion', 'selection_score', 'thresholds', 'test_prediction', 'epoch'}
        p.unlink()
    assert 'label' in c1['thresholds'] and 'f1_max' in c3['thresholds']
    ok(4, f"rgcn DMU subset: reg runs bit-identical (epoch {m1['epoch']}, {m1['seconds']:.0f} s); reg and cls checkpoints reproduce validation and test "
          f"predictions; multisource settings and code hashes stored; cls cut-off {c3['thresholds']['f1_max']['cutoff']:.4f} (validation F1 {m3['validation_f1']:.3f})")


def check5():
    import torch
    ids, S, M, Y = subset_inputs('D')
    a, ca = MS.fit(None, None, 'D', 'tabular', 'reg', 17, max_epochs=3, inputs_=(ids, S, M, Y))
    S2 = dict(S); S2['test'] = S['test'] + np.random.default_rng(9).normal(0, 1, S['test'].shape).astype(np.float32)
    b, cb = MS.fit(None, None, 'D', 'tabular', 'reg', 17, max_epochs=3, inputs_=(ids, S2, M, Y))
    assert a['epoch'] == b['epoch'] and a['validation_prediction'] == b['validation_prediction'] and a['thresholds'] == b['thresholds']
    assert all(torch.equal(ca['state_dict'][k], cb['state_dict'][k]) for k in ca['state_dict'])
    assert a['test_prediction'] != b['test_prediction']
    ok(5, 'noise in the test inputs changes only the test predictions (epoch, weights, validation predictions and cut-offs identical)')


def check6(T, data):
    import torch
    torch.set_num_threads(2)
    out = []
    for view in ('DM', 'DMU'):
        D = data[view]; ids, S, M, Y = MS.inputs(view)
        nn = np.diff(D.nptr); size = {c: int(nn[D.obj[D.idx['cve_to_object'][c]]]) for r in ids for c in ids[r]}
        for typ in ('rgcn', 'nodes', 'pooled'):
            torch.manual_seed(17); net = HM.build(typ, {**HM.DEFAULT, **RM.BEST[typ]}, D.vocab, T); net.eval()
            arm = 'pooled' if typ == 'pooled' else 'rgcn'
            for r in ('validation', 'test'):
                big = int(np.argmax([size[c] for c in ids[r]])); i = big // 64 * 64; sl = slice(i, i + 64)
                t0 = time.time()
                with torch.no_grad(): q = torch.sigmoid(net(D.batch(ids[r][sl], arm), torch.tensor(S[r][sl]), torch.tensor(M[r][sl])))
                assert torch.isfinite(q).all(), (view, typ, r)
                out.append(f"{view} {typ} {r} batch of {sum(size[c] for c in ids[r][sl]):,} nodes {time.time() - t0:.1f} s")
            tr = sorted(range(len(ids['train'])), key=lambda j: -size[ids['train'][j]])[:int({**HM.DEFAULT, **RM.BEST[typ]}['batch'])]
            net.train(); opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
            q = net(D.batch([ids['train'][j] for j in tr], arm), torch.tensor(S['train'][tr]), torch.tensor(M['train'][tr]))
            loss = ((torch.sigmoid(q) - torch.tensor(Y['train'][tr], dtype=torch.float32)) ** 2).mean(); loss.backward(); opt.step()
            assert torch.isfinite(loss) and all(torch.isfinite(p).all() for p in net.parameters()), (view, typ, 'train step')
    for line in out: print('  ' + line, flush=True)
    ok(6, f'largest DM/DMU validation and test prediction batches and the largest train batch are finite for rgcn, nodes, pooled; '
          f'peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB')


if __name__ == '__main__':
    check1(); check2()
    import train as T
    data = {v: MS.load_data(v)[1] for v in MS.VIEWS}
    check3(T, data); check4(T, data['DMU']); check5(); check6(T, data)
    print('ALL PASS')
