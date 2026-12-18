"""LA03 step 2: refit with posts restricted to those dated before Day 60. All arms use Day-60 link counts (LA02).

Folds: CT05 multisource training-only folds (as LA02). Arms:
  S          structured only (Day-60 links)
  D          re-encoded description + structured
  DM_all     re-encoded description + all accepted posts + structured
  DM_day60   re-encoded description + posts dated before Day 60 + structured
  DF_day60   re-encoded description + structured + flag 'has a post dated before Day 60' (no post text)
Source flags (D, M, G, N): D=1; M=1 only if at least one post is included; G=N=0.
Settings as LA01/LA02. Seeds 17, 29, 43, 59, 71. Writes only into this folder.
"""
import json, os, random
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PREP = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'EPSS_TPG/05_results/08_fresh_studies/11_training_only_pooled_mse_v1/02_previous_multisource/full/prepared'))
LA02 = os.path.join(os.path.dirname(HERE), '03_link_counts_day60', 'arrays')
SEEDS = [17, 29, 43, 59, 71]; FOLDS = [1, 2, 3]; ARMS = ['S', 'D', 'DF_day60', 'DM_all', 'DM_day60']


def fit(arm, fold, seed):
    import torch
    from torch import nn
    torch.set_num_threads(2)
    v = np.load(f'{HERE}/vectors.npz'); row = {c: i for i, c in enumerate(v['cve'])}
    z = np.load(f'{LA02}/fold_{fold}.npz'); y = json.load(open(f'{PREP}/fold_{fold}/labels.json')); ids = json.load(open(f'{PREP}/fold_{fold}/ids.json'))

    def inputs(role):
        s = z[f'{role}_day60']; idx = [row[c] for c in ids[role]]; n = len(idx)
        if arm == 'S':
            t = np.zeros((n, 768), np.float32); m = np.zeros((n, 4), np.float32)
        else:
            t = v['D' if arm in ('D', 'DF_day60') else arm][idx]; m = np.zeros((n, 4), np.float32); m[:, 0] = 1
            if arm != 'D': m[:, 1] = (v['n_m_all' if arm == 'DM_all' else 'n_m_day60'][idx] > 0)
        return [torch.tensor(t), torch.tensor(s), torch.tensor(m)]

    X = {r: inputs(r) for r in ('optimization', 'selection', 'assessment')}; Y = {r: np.asarray(y[r], float) for r in X}

    class Net(nn.Module):
        def __init__(s, k, h=32):
            super().__init__()
            s.text = nn.Sequential(nn.Linear(768, h), nn.LayerNorm(h), nn.GELU())
            s.struct = nn.Sequential(nn.Linear(k, h), nn.LayerNorm(h), nn.GELU())
            s.head = nn.Sequential(nn.Linear(2 * h + 4, h), nn.GELU(), nn.Linear(h, 1))
        def forward(s, t, x, m):
            return torch.sigmoid(s.head(torch.cat((s.text(t), s.struct(x), m), 1))).squeeze(1)

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    net = Net(X['optimization'][1].shape[1]); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    yy = torch.tensor(Y['optimization'], dtype=torch.float32); n = len(yy)
    best, stale, keep, epochs = float('inf'), 0, None, 0
    for epoch in range(1, 101):
        epochs = epoch; net.train(); order = np.random.default_rng(seed * 1000003 + fold * 1009 + epoch).permutation(n)
        for i in range(0, n, 8):
            b = order[i:i + 8]; opt.zero_grad(set_to_none=True)
            loss = ((net(*[x[b] for x in X['optimization']]) - yy[b]) ** 2).mean(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            ps = net(*X['selection']).numpy().astype(float)
        score = float(np.sqrt(np.mean((ps - Y['selection']) ** 2)))
        if score < best:
            best, stale = score, 0
            with torch.no_grad(): keep = (epoch, net(*X['assessment']).numpy().astype(float))
        else:
            stale += 1
            if stale >= 15: break
    return dict(arm=arm, fold=fold, seed=seed, epoch=keep[0], epochs_run=epochs, selection_rmse=best,
                cve=ids['assessment'], actual=Y['assessment'].tolist(), prediction=keep[1].tolist())


if __name__ == '__main__':
    from joblib import Parallel, delayed
    jobs = [(a, f, s) for a in ARMS for f in FOLDS for s in SEEDS]
    res = Parallel(n_jobs=30, verbose=5)(delayed(fit)(*j) for j in jobs)
    os.makedirs(f'{HERE}/fits', exist_ok=True)
    rows = [dict(arm=o['arm'], fold=o['fold'], seed=o['seed'], cve=c, actual=a, prediction=p) for o in res for c, a, p in zip(o['cve'], o['actual'], o['prediction'])]
    pd.DataFrame(rows).to_csv(f'{HERE}/fits/predictions.csv.gz', index=False)
    pd.DataFrame([{k: v for k, v in o.items() if k not in ('cve', 'actual', 'prediction')} for o in res]).to_csv(f'{HERE}/fits/fits.csv', index=False)
    print('fits', len(res))
