"""DF04 checks (run before train_t.py; needs KV01's D pack). Each prints PASS or raises.

 1 roles: official RD02 sizes; version-stable train/validation counts per horizon; test keeps every CVE
 2 settings: every arm's setting equals DF03's BEST (HP01 choice from chosen.json; history = DF02 settings)
 3 structured inputs: aligned to the series order and equal to KV01's structured.npz rows (unzeroed, 53 columns)
 4 no test target can reach a fit: test forecasts are identical when every test value after the start day is replaced
   by noise (history arm, subset, 3 epochs)
 5 epoch 0 is persistence: with 0 epochs the validation forecast equals FC.persistence (clipped to [1e-5, 1 - 1e-5])
 6 determinism and round trip (rgcn, cell 7->60, subset, 2 epochs, twice): bit-identical weights and test forecasts;
   a network rebuilt from the checkpoint reproduces the stored validation and test forecasts

    python -B -W ignore test_t.py
"""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import forecast_t as FT


def ok(n, msg): print(f'PASS {n}: {msg}', flush=True)


def subset(inp, seed=3):
    cves, R, S, CD, X = inp; rng = np.random.default_rng(seed); pick = []
    for r, k in (('train', 400), ('validation', 150), ('test', 60)):
        pick += rng.choice(np.flatnonzero(R == r), k, replace=False).tolist()
    pick = np.sort(pick)
    return [cves[i] for i in pick], R[pick], S[pick], CD[pick], X[pick]


def main():
    import torch, train as T
    inp = FT.load_inputs(); cves, R, S, CD, X = inp
    assert [int((R == r).sum()) for r in ('train', 'validation', 'test')] == [24213, 972, 3977]
    cnt = {Z: {r: len(v) for r, v in FT.roles(R, CD, Z)[0].items()} for Z in (60, 90)}
    assert cnt[60]['test'] == cnt[90]['test'] == 3977 and cnt[60]['validation'] == 972
    ok(1, f'version-stable train/validation and all test per horizon: {cnt}')
    ch = json.load(open(FT.FH.CHOSEN_PATH))
    for arm, (base, tab) in FT.ARMS.items():
        src = FT.FH.SOURCE[arm]; assert FT.BEST[arm] == ({} if src is None else ch[src]['chosen']['cfg']), arm
    ok(2, '; '.join(f'{k} <- {v}' for k, v in FT.BEST_TAG.items()))
    st = np.load(FT.KV / 'data/structured.npz'); pos = {c: i for i, c in enumerate(st['ids'].tolist())}
    assert X.shape == (len(cves), 53) and all(np.array_equal(X[i], st['X'][pos[c]]) for i, c in enumerate(cves))
    ok(3, 'structured 53 columns aligned to the series and equal to KV01 structured.npz (links kept, as DF03)')
    sub = subset(inp); noisy = list(sub); Sn = sub[2].copy(); rng = np.random.default_rng(9)
    for a in (0, 7, 30):
        Sn = sub[2].copy(); tm = sub[1] == 'test'; Sn[np.ix_(tm, np.arange(a + 1, 91))] = rng.random((tm.sum(), 90 - a))
        noisy[2] = Sn
        r1 = FT.fit_t(T, None, 'history', a, 90, 17, max_epochs=3, inputs=sub); r2 = FT.fit_t(T, None, 'history', a, 90, 17, max_epochs=3, inputs=tuple(noisy))
        assert np.array_equal(r1[1], r2[1]), f'test forecast changed with test days > {a}'
    ok(4, 'test forecasts unchanged when test days after the start day are replaced by noise (a = 0, 7, 30)')
    for a, Z in ((0, 60), (7, 90), (30, 90)):
        meta, pt, pv, clim, ck = FT.fit_t(T, None, 'tabular', a, Z, 17, max_epochs=0, inputs=sub)
        rows = FT.roles(sub[1], sub[3], Z)[0]['validation']
        ref = np.clip(FT.FC.persistence(sub[2][rows], a, clim.astype(np.float64)), 1e-5, 1 - 1e-5)
        assert meta['epoch'] == 0 and np.allclose(pv, ref, atol=1e-6), (a, Z)
    ok(5, 'epoch 0 forecast equals persistence (0->60, 7->90, 30->90)')
    D = FT.load_data()[1]
    m1, p1, v1, c1, k1 = FT.fit_t(T, D, 'rgcn', 7, 60, 17, max_epochs=2, inputs=sub)
    m2, p2, v2, c2, k2 = FT.fit_t(T, D, 'rgcn', 7, 60, 17, max_epochs=2, inputs=sub)
    assert all(torch.equal(k1['state_dict'][k], k2['state_dict'][k]) for k in k1['state_dict']) and np.array_equal(p1, p2)
    net = FT.FH.build('rgcn', 7, 60, D, T, k1['cfg']); net.load_state_dict(k1['state_dict']); net.eval()
    cv, Rs, Ss, CDs, Xs = sub; rows, _ = FT.roles(Rs, CDs, 60); clim = k1['climatology'].numpy().astype(np.float64)
    with torch.no_grad():
        for r, ref in (('validation', v1), ('test', p1)):
            Sr = Ss[rows[r]] if r != 'test' else np.where(np.arange(91)[None, :] <= 7, Ss[rows[r]], np.nan)
            q = net(D.batch([cv[i] for i in rows[r]], 'rgcn'), torch.tensor(Xs[rows[r]]), torch.tensor(FT.FC.history_features(Sr, 7)),
                    torch.tensor(FT.FH.base_logit(Sr, 7, clim))).numpy()
            assert np.allclose(q, ref, atol=1e-6), r
    ok(6, f"rgcn 7->60 subset: 2 runs bit-identical (epoch {m1['epoch']}); checkpoint reproduces validation and test forecasts")
    print('ALL PASS')


if __name__ == '__main__':
    main()
