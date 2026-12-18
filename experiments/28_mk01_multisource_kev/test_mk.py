"""MK01 checks (after prepare_mk.py and build_mk.py, before train_mk.py). Each prints PASS or raises.

 1 roles, labels, inputs: MT01 sizes; positives 303 / 74 / 36 equal MT01 kev_listed_by_obs; inputs() returns no test
   labels; the 8 link columns are zero and the other 45 equal MT01 X60; source flags equal the screened variant index;
   fit() refuses test labels; no screened entry of any view has a catalogue cue (the earlier pipeline's disclosure screen)
 2 settings: every arm's setting equals its model type's HP01 choice in chosen.json
 3 packs: D = MT01's D pack (same object for every CVE); DM/DU/DMU packs cover the 4,301 CVEs with the screened
   variant-index objects; for 200 unchanged CVEs per view, node features, edges and edge types equal MT01's pack
 4 the loop equals KV01's: on the Reddit KV01 data (view D), kev_model.fit and rc_model.fit(task='cls') with KV01's
   inputs give the same epoch, weights, validation and test predictions and cut-offs (tabular and pooled, 3 epochs)
 5 rgcn determinism and checkpoint round trip (view DMU, subset, 2 epochs, twice): bit-identical weights and test
   predictions; the rebuilt network reproduces the stored predictions; the checkpoint holds the max-F1 cut-off, the KEV
   settings and the code hashes
 6 test isolation (tabular, subset, 3 epochs): noise in the test inputs changes only the test predictions

    python -B -W ignore test_mk.py
"""
import gzip, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import mk_model as MK
RM, KM, HM = MK.RM, MK.KM, MK.HM
SCR = Path('/tmp/epss_tpg_scratch')


def ok(n, msg): print(f'PASS {n}: {msg}', flush=True)


def check1():
    import prepare_mk as PK
    roles = json.load(open(MK.DATA / 'roles.json')); lab = json.load(open(MK.DATA / 'labels.json')); mt = json.load(open(MK.MT / 'data/labels.json'))
    assert [len(roles[s]) for s in ('train', 'validation', 'test')] == [2546, 1104, 651]
    pos = {s: sum(lab[c]['listed_by_obs'] for c in roles[s]) for s in roles}
    assert pos == {'train': 303, 'validation': 74, 'test': 36}, pos
    assert all(lab[c]['listed_by_obs'] == mt[c]['kev_listed_by_obs'] and lab[c]['role'] == mt[c]['role'] for c in lab)
    z = np.load(MK.DATA / 'structured.npz'); x60 = np.load(MK.MT / 'data/structured.npz')['X60']
    pos_ = {c: i for i, c in enumerate(z['ids'].tolist())}; other = np.setdiff1d(np.arange(53), z['link_cols'])
    E = json.load(gzip.open(MK.DATA / 'entries.json.gz'))['entries']
    for view, folder in MK.VIEWS.items():
        ids, S, M, Y = MK.inputs(view)
        assert 'test' not in Y and ids == roles
        idx = json.load(open(HERE / f'cache/variants/{folder}/index.json'))
        for s in roles:
            rows = [pos_[c] for c in roles[s]]
            assert (S[s][:, z['link_cols']] == 0).all() and np.array_equal(S[s][:, other], x60[rows][:, other])
            assert np.array_equal(M[s], np.asarray([[float(idx[c]['source_mask'][k]) for k in 'DMGN'] for c in roles[s]], np.float32))
        assert not any(PK.disclosure(e['text'])['catalogue_cue'] for e in E[view].values()), f'{view}: catalogue cue left in an entry'
    refused = False
    ids, S, M, Y = MK.inputs('D', with_test_labels=True)
    try: MK.fit(None, None, 'D', 'tabular', 17, inputs_=(ids, S, M, Y))
    except AssertionError as e: refused = 'must not receive test labels' in str(e)
    assert refused, 'fit() accepted test labels'
    ok(1, f'roles 2,546/1,104/651; KEV positives {pos}; links zeroed, other 45 columns = X60; flags = screened index; no test labels in fit; '
          f'no catalogue cue in any screened entry')


def check2():
    ch = json.load(open(KM.CHOSEN_PATH))
    for arm, (base, _) in MK.ARMS.items(): assert MK.BEST[arm] == ch[base]['chosen']['cfg'], arm
    ok(2, '; '.join(f'{a} <- {t}' for a, t in MK.BEST_TAG.items()))


def check3(data):
    roles = json.load(open(MK.DATA / 'roles.json')); allc = sorted(c for s in roles for c in roles[s]); rng = np.random.default_rng(4)
    for view, folder in MK.VIEWS.items():
        D = data[view]; idx = json.load(open(HERE / f'cache/variants/{folder}/index.json'))
        assert sorted(D.idx['cve_to_object']) == allc and all(D.idx['cve_to_object'][c] == idx[c]['object_key'] for c in allc), view
        if view == 'D': continue
        mt = json.load(open(MK.MT / f'data/{view}/index.json')); mobj = {k: i for i, k in enumerate(mt['objects'])}
        mx = {n: np.load(MK.MT / f'data/{view}/{n}.npy', mmap_mode='r') for n in ('x', 'ei', 'et')}
        same = [c for c in allc if mt['cve_to_object'][c] == D.idx['cve_to_object'][c]]
        for c in rng.choice(same, 200, replace=False):
            i, j = D.obj[D.idx['cve_to_object'][c]], mobj[mt['cve_to_object'][c]]
            a0, a1 = D.nptr[i], D.nptr[i + 1]; b0, b1 = mt['node_ptr'][j], mt['node_ptr'][j + 1]
            e0, e1 = D.eptr[i], D.eptr[i + 1]; f0, f1 = mt['edge_ptr'][j], mt['edge_ptr'][j + 1]
            assert np.array_equal(D.x[a0:a1], mx['x'][b0:b1]) and np.array_equal(D.ei[:, e0:e1], mx['ei'][:, f0:f1]) and np.array_equal(D.et[e0:e1], mx['et'][f0:f1]), (view, c)
        print(f'  {view}: {len(allc) - len(same)} CVEs with a screened object; 200 unchanged CVEs byte-equal to MT01', flush=True)
    ok(3, 'D = MT01 D pack; DM/DU/DMU cover every CVE with the screened objects; unchanged graphs equal MT01')


def check4():
    import torch, train as T
    D = KM.load_data('D')[1]
    for arm in ('tabular', 'pooled'):
        a, ca = KM.fit(T, D if arm != 'tabular' else None, 'D', arm, 17, max_epochs=3)
        b, cb = RM.fit(T, D if arm != 'tabular' else None, 'D', arm, 'cls', 17, max_epochs=3, inputs_=KM.inputs('D'))
        assert a['epoch'] == b['epoch'] and a['epochs_run'] == b['epochs_run'], (arm, a['epoch'], b['epoch'])
        assert a['validation_prediction'] == b['validation_prediction'] and a['test_prediction'] == b['test_prediction'], arm
        assert a['thresholds'] == b['thresholds'] and a['selection_f1'] == b['validation_f1'], arm
        assert all(torch.equal(ca['state_dict'][k], cb['state_dict'][k]) for k in ca['state_dict']), arm
        print(f"  {arm}: epoch {a['epoch']}/{a['epochs_run']}, validation F1 {a['selection_f1']:.4f}, {len(a['test_prediction']):,} test predictions identical", flush=True)
    ok(4, 'kev_model.fit (KV01) and rc_model.fit(task=cls) agree exactly on the Reddit KV01 data (tabular, pooled)')


def subset_inputs(view):
    ids, S, M, Y = MK.inputs(view, with_test_labels=True)
    rng = np.random.default_rng(5); pick = {}
    for r, npos, nneg in (('train', 40, 360), ('validation', 15, 105), ('test', 10, 50)):
        hi, lo = np.flatnonzero(Y[r] == 1), np.flatnonzero(Y[r] == 0)
        pick[r] = np.sort(np.r_[rng.choice(hi, npos, replace=False), rng.choice(lo, nneg, replace=False)])
    return ({r: [ids[r][i] for i in pick[r]] for r in pick}, {r: S[r][pick[r]] for r in pick}, {r: M[r][pick[r]] for r in pick},
            {r: Y[r][pick[r]] for r in ('train', 'validation')})


def check5(T, D):
    import torch
    inp = subset_inputs('DMU')
    m1, c1 = MK.fit(T, D, 'DMU', 'rgcn', 17, max_epochs=2, inputs_=inp); m2, c2 = MK.fit(T, D, 'DMU', 'rgcn', 17, max_epochs=2, inputs_=inp)
    assert all(torch.equal(c1['state_dict'][k], c2['state_dict'][k]) for k in c1['state_dict']) and m1['test_prediction'] == m2['test_prediction']
    p = SCR / 'mk01_ckpt.pt'; torch.save(c1, p); ck = torch.load(p)
    net = HM.build('rgcn', ck['cfg'], D.vocab, T); net.load_state_dict(ck['state_dict']); net.eval()
    ids, S, M, _ = inp
    with torch.no_grad():
        for r, ref in (('validation', ck['selection_prediction']), ('test', ck['test_prediction'])):
            q = torch.sigmoid(net(D.batch(ids[r], 'rgcn'), torch.tensor(S[r]), torch.tensor(M[r]))).float()
            assert torch.allclose(q, ref, atol=1e-6), r
    assert 'f1_max' in ck['thresholds'] and ck['name'] == 'DMU_rgcn_s17' and ck['code'] == MK.CODE and 'KEV' in ck['fixed']['task']
    assert ck['arm_inputs']['link_columns_zeroed'] and m1['fixed'] == ck['fixed']
    p.unlink()
    ok(5, f"rgcn DMU subset: runs bit-identical (epoch {m1['epoch']}); checkpoint reproduces validation and test predictions; "
          f"cut-off {ck['thresholds']['f1_max']['cutoff']:.4f} (validation F1 {m1['validation_f1']:.3f}); KEV settings and code stored")


def check6():
    import torch
    ids, S, M, Y = subset_inputs('D')
    a, ca = MK.fit(None, None, 'D', 'tabular', 17, max_epochs=3, inputs_=(ids, S, M, Y))
    S2 = dict(S); S2['test'] = S['test'] + np.random.default_rng(9).normal(0, 1, S['test'].shape).astype(np.float32)
    b, cb = MK.fit(None, None, 'D', 'tabular', 17, max_epochs=3, inputs_=(ids, S2, M, Y))
    assert a['epoch'] == b['epoch'] and a['validation_prediction'] == b['validation_prediction'] and a['thresholds'] == b['thresholds']
    assert all(torch.equal(ca['state_dict'][k], cb['state_dict'][k]) for k in ca['state_dict']) and a['test_prediction'] != b['test_prediction']
    ok(6, 'noise in the test inputs changes only the test predictions (epoch, weights, validation predictions and cut-offs identical)')


if __name__ == '__main__':
    check1(); check2()
    import train as T
    data = {v: MK.load_data(v)[1] for v in MK.VIEWS}
    check3(data); check4(); check5(T, data['DMU']); check6()
    print('ALL PASS')
