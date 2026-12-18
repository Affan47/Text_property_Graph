"""LA01: does the models' ranking depend on reference-link counts? Refit with and without the 8 link features.

Design copies the within-version Reddit study (CT07 / FC01 Run 1 roles): 3 time-ordered folds inside the official
training role, Day-60 EPSS target, 8,053 assessment CVEs. Arms: structured only (S), pooled description + structured (D),
pooled description+posts + structured (DM); each WITH all 53 structured columns and WITHOUT the 8 link columns (45 left).
Model: text 768->32 (LayerNorm, GELU), structured k->32 (LayerNorm, GELU), head 68->32->1, sigmoid. MSE, AdamW lr 1e-3,
weight decay 1e-4, batch 8, at most 100 epochs, patience 15, earliest strictly best selection RMSE. Seeds 17,29,43,59,71.
No official validation or test data is touched. Writes only into this folder.
"""
import json, os, sys, random
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'EPSS_TPG/05_results/08_fresh_studies/13_within_version_pooled_v1/01_reddit/v2'))
PREP = BASE + '/full/prepared/main'
SEEDS = [17, 29, 43, 59, 71]; FOLDS = [1, 2, 3]
NAMES = json.load(open(f'{PREP}/fold_1/structured_state.json'))['feature_names']
LINK = [i for i, n in enumerate(NAMES) if 'url' in n.lower() or 'github' in n.lower()]
KEEP = [i for i in range(len(NAMES)) if i not in LINK]
ARMS = {f'{a}_{l}': (a, l) for a in ('S', 'D', 'DM') for l in ('with_links', 'no_links')}


def fit(arm, fold, seed):
    import torch
    from torch import nn
    torch.set_num_threads(2)
    text_key, links = ARMS[arm]
    z = np.load(f'{PREP}/fold_{fold}/predictors.npz'); y = json.load(open(f'{PREP}/fold_{fold}/labels.json'))
    ids = json.load(open(f'{PREP}/fold_{fold}/ids.json'))
    cols = list(range(len(NAMES))) if links == 'with_links' else KEEP
    X = {}
    for r in ('optimization', 'selection', 'assessment'):
        s = z[f'{r}_structured'][:, cols].astype(np.float32)
        if text_key == 'S':
            t = np.zeros((len(s), 768), np.float32); m = np.zeros((len(s), 4), np.float32)
        else:
            t = z[f'{r}_{text_key}'].astype(np.float32); m = z[f'{r}_{text_key}_mask'].astype(np.float32)
        X[r] = [torch.tensor(t), torch.tensor(s), torch.tensor(m)]
    Y = {r: np.asarray(y[r], float) for r in X}

    class Net(nn.Module):
        def __init__(s, k, h=32):
            super().__init__()
            s.text = nn.Sequential(nn.Linear(768, h), nn.LayerNorm(h), nn.GELU())
            s.struct = nn.Sequential(nn.Linear(k, h), nn.LayerNorm(h), nn.GELU())
            s.head = nn.Sequential(nn.Linear(2 * h + 4, h), nn.GELU(), nn.Linear(h, 1))
        def forward(s, t, x, m):
            return torch.sigmoid(s.head(torch.cat((s.text(t), s.struct(x), m), 1))).squeeze(1)

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    net = Net(len(cols)); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    yy = torch.tensor(Y['optimization'], dtype=torch.float32); n = len(yy)
    best, stale, keep, hist = float('inf'), 0, None, []
    for epoch in range(1, 101):
        net.train(); order = np.random.default_rng(seed * 1000003 + fold * 1009 + epoch).permutation(n)
        for i in range(0, n, 8):
            b = order[i:i + 8]; opt.zero_grad(set_to_none=True)
            loss = ((net(*[x[b] for x in X['optimization']]) - yy[b]) ** 2).mean(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            ps = net(*X['selection']).numpy().astype(float)
        score = float(np.sqrt(np.mean((ps - Y['selection']) ** 2))); hist.append(score)
        if score < best:
            best, stale = score, 0
            with torch.no_grad():
                keep = (epoch, net(*X['assessment']).numpy().astype(float))
        else:
            stale += 1
            if stale >= 15: break
    return dict(arm=arm, fold=fold, seed=seed, epoch=keep[0], epochs_run=len(hist), selection_rmse=best,
                cve=ids['assessment'], actual=Y['assessment'].tolist(), prediction=keep[1].tolist())


if __name__ == '__main__':
    from joblib import Parallel, delayed
    os.makedirs(f'{HERE}/fits', exist_ok=True)
    print('link columns removed in no_links arms:', [NAMES[i] for i in LINK], '| kept', len(KEEP), flush=True)
    jobs = [(a, f, s) for a in ARMS for f in FOLDS for s in SEEDS]
    out = Parallel(n_jobs=30, verbose=5)(delayed(fit)(*j) for j in jobs)
    rows = []
    for o in out:
        rows += [dict(arm=o['arm'], fold=o['fold'], seed=o['seed'], cve=c, actual=a, prediction=p) for c, a, p in zip(o['cve'], o['actual'], o['prediction'])]
    pd.DataFrame(rows).to_csv(f'{HERE}/fits/predictions.csv.gz', index=False)
    pd.DataFrame([{k: v for k, v in o.items() if k not in ('cve', 'actual', 'prediction')} for o in out]).to_csv(f'{HERE}/fits/fits.csv', index=False)
    print('fits', len(out), 'rows', len(rows))
