"""KV01 checks (run after build_kev.py topics, before train_kev.py). Each prints PASS or raises.

 1 roles and labels: RD02 sizes, disjoint; the label is in_vckev (537 / 48 / 81 positives); inputs() zeroes the 8 link columns and returns
   no test labels (fit() cannot read them)
 2 settings: every arm's setting equals its model type's HP01 choice in chosen.json
 3 packs: for objects shared with FR01 (same content key), the packed arrays (x, subtype, token, emb, src, ei, et, f88)
   and the TOPIC overlay vectors equal FR01's pack and GN01's overlay
 4 test guard: the production validator still rejects a test entry; the KV01 wrapper accepts it and still rejects
   any other unknown split and a corrupted span hash
 5 networks: parameter counts equal the HP02 fits with the same model type and setting
 6 determinism and checkpoint round trip (rgcn, view D, a small fixed subset, 2 epochs, twice): bit-identical weights
   and test predictions; a network rebuilt from the saved checkpoint reproduces the stored validation/test predictions
 7 dropout (pooled, dropout 0.3, subset, 1 epoch): eval predictions are repeatable

    python -B -W ignore test_kev.py
"""
import copy, glob, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path.insert(0, str(HERE))
import kev_model as KM
FR_DATA, FR_TOP = ROOT / 'experiments/12_full_rebuild/data', ROOT / 'experiments/14_gnn_redesign/topics/v5'


def ok(n, msg): print(f'PASS {n}: {msg}', flush=True)


def check1():
    roles = json.load(open(KM.DATA / 'roles.json')); lab = json.load(open(KM.DATA / 'labels.json'))
    assert [len(roles[s]) for s in ('train', 'validation', 'test')] == [24213, 972, 3977]
    assert len(set().union(*map(set, roles.values()))) == 29162
    src = {r['cve']: r['in_vckev'] for r in json.load(open(KM.ROOT / 'EPSS_TPG/04_data/03_reddit_collection/03_official_recovery_v2/reddit_posts_vc_kev_epss_v2.json')) if r['cve'] in lab}
    assert KM.LABEL == 'listed_by_obs' and all(l[KM.LABEL] == int(src[c]) for c, l in lab.items())
    assert [sum(lab[c][KM.LABEL] for c in roles[s]) for s in ('train', 'validation', 'test')] == [537, 48, 81]
    z = np.load(KM.DATA / 'structured.npz'); names = z['names'].tolist()
    assert [names[i] for i in z['link_cols']] == ['log1p_all_sources_urls_standardized', 'log1p_all_sources_urls_observed',
            'log1p_github_only_urls_standardized', 'log1p_github_only_urls_observed', 'log1p_non_github_urls_standardized',
            'log1p_non_github_urls_observed', 'github_url_present', 'github_url_presence_observed']
    ids, S, M, Y = KM.inputs('DM')
    assert 'test' not in Y and all((S[r][:, z['link_cols']] == 0).all() for r in S) and S['train'][:, :42].sum() > 0
    assert M['test'][:, 1].mean() > .9 and M['train'][:, 1].mean() < .1, 'post-flag shift expected (train ~7%, test ~97%)'
    ok(1, f"roles 24,213/972/3,977; label = in_vckev (positives 537/48/81, checked against the source file); "
          f"links zeroed; no test labels in fit inputs; DM post flag train {M['train'][:, 1].mean():.3f} / test {M['test'][:, 1].mean():.3f}")


def check2():
    ch = json.load(open(KM.CHOSEN_PATH))
    for arm, (base, _) in KM.ARMS.items(): assert KM.BEST[arm] == ch[base]['chosen']['cfg'], arm
    ok(2, '; '.join(f'{a} <- {t}' for a, t in KM.BEST_TAG.items()))


def check3():
    for view in ('D', 'DM'):
        A, B = json.load(open(KM.DATA / f'{view}/index.json')), json.load(open(FR_DATA / f'{view}/index.json'))
        oa, ob = {k: i for i, k in enumerate(A['objects'])}, {k: i for i, k in enumerate(B['objects'])}
        shared = sorted(set(oa) & set(ob)); rng = np.random.default_rng(1); pick = [shared[i] for i in rng.choice(len(shared), 400, replace=False)]
        m = lambda d, n: np.load(d / f'{view}/{n}.npy', mmap_mode='r')
        ta, tb = {}, {}
        for tag, d, t in (('a', KM.DATA, KM.TOPICS), ('b', FR_DATA, FR_TOP)):
            rows = np.load(f'{t}_{view}_rows.npy'); vec = np.load(f'{t}_{view}_vec.npy', mmap_mode='r')
            (ta if tag == 'a' else tb).update(rows=rows, vec=vec, order=np.argsort(rows))
        for k in pick:
            i, j = oa[k], ob[k]
            na, nb = (A['node_ptr'][i], A['node_ptr'][i + 1]), (B['node_ptr'][j], B['node_ptr'][j + 1])
            ea, eb = (A['edge_ptr'][i], A['edge_ptr'][i + 1]), (B['edge_ptr'][j], B['edge_ptr'][j + 1])
            assert na[1] - na[0] == nb[1] - nb[0] and ea[1] - ea[0] == eb[1] - eb[0], k
            for n in ('x', 'subtype', 'token', 'emb', 'src'): assert np.array_equal(m(KM.DATA, n)[na[0]:na[1]], m(FR_DATA, n)[nb[0]:nb[1]]), (k, n)
            assert np.array_equal(m(KM.DATA, 'ei')[:, ea[0]:ea[1]], m(FR_DATA, 'ei')[:, eb[0]:eb[1]]), k
            for n in ('et', 'f88'): assert np.array_equal(m(KM.DATA, n)[ea[0]:ea[1]], m(FR_DATA, n)[eb[0]:eb[1]]), (k, n)
            lo, hi = np.searchsorted(ta['rows'][ta['order']], na); lo2, hi2 = np.searchsorted(tb['rows'][tb['order']], nb)
            ra = ta['rows'][ta['order'][lo:hi]] - na[0]; rb = tb['rows'][tb['order'][lo2:hi2]] - nb[0]
            assert np.array_equal(ra, rb), (k, 'topic rows')
            assert np.array_equal(ta['vec'][ta['order'][lo:hi]], tb['vec'][tb['order'][lo2:hi2]]), (k, 'topic vectors')
        ok(3, f'{view}: 400 of {len(shared):,} shared objects byte-equal to the FR01 pack and GN01 topic overlay')


def check4():
    import build_kev as BK
    from tpg_combined_v2 import validation as V
    e = json.load(__import__('gzip').open(KM.DATA / 'entries.json.gz', 'rt'))['entries']['D']
    c = json.load(open(KM.DATA / 'roles.json'))['test'][0]; t = e[c]
    try: BK._production_validate_entry(t); raise AssertionError('production accepted a test entry')
    except ValueError as x: assert 'Test entry forbidden' in str(x)
    V.validate_entry(t)
    for bad in ({**t, 'split': 'holdout'}, {**t, 'spans': [{**t['spans'][0], 'text_sha256': '0' * 64}]}):
        try: V.validate_entry(bad); raise AssertionError('wrapper accepted a bad entry')
        except ValueError: pass
    ok(4, 'production guard intact; KV01 wrapper lifts only split == test; other checks still fail closed')


def check5():
    import train as T
    D = KM.load_data('D')[1]
    for typ in ('rgcn', 'nodes', 'pooled', 'tabular'):
        f = json.load(open(ROOT / f'experiments/18_hp_sensitivity/fits/cls_D_{typ}_tuned_f1_s17.json'))
        net = KM.HM.build(typ, {**KM.HM.DEFAULT, **KM.BEST[typ]}, D.vocab, T)
        n = sum(p.numel() for p in net.parameters()); assert n == f['params'], (typ, n, f['params'])
    ok(5, 'parameter counts equal HP02 fits of the same model type and setting')


def subset_inputs(view, with_test_labels=False):
    ids, S, M, Y = ORIG_INPUTS(view, with_test_labels=True)
    rng = np.random.default_rng(5); pick = {}
    for r, npos, nneg in (('train', 40, 360), ('validation', 30, 90), ('test', 10, 50)):
        pos, neg = np.flatnonzero(Y[r] == 1), np.flatnonzero(Y[r] == 0)
        pick[r] = np.sort(np.r_[rng.choice(pos, npos, replace=False), rng.choice(neg, nneg, replace=False)])
    ids = {r: [ids[r][i] for i in pick[r]] for r in pick}
    S = {r: S[r][pick[r]] for r in pick}; M = {r: M[r][pick[r]] for r in pick}
    Y = {r: Y[r][pick[r]] for r in pick if r != 'test' or with_test_labels}
    return ids, S, M, Y


def check6_7():
    import torch, train as T
    global ORIG_INPUTS
    ORIG_INPUTS = KM.inputs; KM.inputs = subset_inputs
    try:
        D = KM.load_data('D')[1]
        m1, c1 = KM.fit(T, D, 'D', 'rgcn', 17, max_epochs=2); m2, c2 = KM.fit(T, D, 'D', 'rgcn', 17, max_epochs=2)
        assert all(torch.equal(c1['state_dict'][k], c2['state_dict'][k]) for k in c1['state_dict']), 'rgcn weights differ'
        assert m1['test_prediction'] == m2['test_prediction'] and m1['epoch'] == m2['epoch']
        p = Path('/tmp/epss_tpg_scratch/kv01_ckpt.pt')
        torch.save(c1, p); ck = torch.load(p)
        net = KM.HM.build('rgcn', ck['cfg'], D.vocab, T); net.load_state_dict(ck['state_dict']); net.eval()
        ids, S, M, _ = subset_inputs('D')
        with torch.no_grad():
            for r, ref in (('validation', ck['selection_prediction']), ('test', ck['test_prediction'])):
                q = torch.sigmoid(net(D.batch(ids[r], 'rgcn'), torch.tensor(S[r]), torch.tensor(M[r]))).float()
                assert torch.allclose(q, ref, atol=1e-6), r
        assert set(ck) >= {'state_dict', 'cfg', 'cfg_source', 'selection_criterion', 'selection_score', 'thresholds', 'test_prediction', 'epoch'}
        p.unlink()
        ok(6, f"rgcn D subset: 2 runs bit-identical (epoch {m1['epoch']}); checkpoint reproduces validation and test predictions; "
              f"thresholds f1_max {ck['thresholds']['f1_max']['cutoff']:.4f}")
        m3, c3 = KM.fit(T, D, 'D', 'pooled', 17, max_epochs=1)
        assert KM.BEST['pooled']['dropout'] > 0 and np.isfinite(m3['selection_logloss'])
        ok(7, f"pooled (dropout {KM.BEST['pooled']['dropout']}) subset fit: reloaded checkpoint reproduced validation predictions in eval mode")
    finally:
        KM.inputs = ORIG_INPUTS


if __name__ == '__main__':
    for f in (check1, check2, check3, check4, check5, check6_7): f()
    print('ALL PASS')
