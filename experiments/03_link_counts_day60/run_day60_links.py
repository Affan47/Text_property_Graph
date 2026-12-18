"""LA02: link counts as of Day 60, multisource collection.

Folds: the project's CT05 training-only chronological folds for the multisource collection (3 folds, 1,531 assessment
CVEs, 87 with Day-60 EPSS >= 0.1), prepared arrays reused unchanged except the 8 link columns.
Link features are rebuilt exactly as the project builds them (log1p of the number of DISTINCT URLs; standardized with
the optimization-role mean and population std; observed flags; github_url_present), but counting only URLs whose
earliest NVD addition date (url_change_dates.earliest_added_date) is strictly before publication + 60 days.

Variants per arm (S structured only, D pooled description, DM pooled description+posts):
  final   - project features as stored (all links in the 2026 snapshot)
  day60   - links present before Day 60; standardization refitted on optimization Day-60 counts
  none    - the 8 link columns removed
  deploy  - the 'final' model scored on assessment CVEs whose links are cut to Day 60 (no extra fit; final scaling)
Settings as CT05/CT07: MSE, AdamW 1e-3 / 1e-4, batch 8, max 100 epochs, patience 15, earliest best selection RMSE.
Seeds 17, 29, 43, 59, 71. Official validation and test sets are not used. Writes only into this folder.
"""
import json, os, random
from datetime import date, timedelta
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PREP = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'EPSS_TPG/05_results/08_fresh_studies/11_training_only_pooled_mse_v1/02_previous_multisource/full/prepared'))
BASE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'SummTPGVul/Sec4AI4Sec-EPSS/Data_Files/epss_recollected_2026-09-30_smp.json'))
SEEDS = [17, 29, 43, 59, 71]; FOLDS = [1, 2, 3]; CUTOFF_DAYS = 60
LISTS = ('all_sources', 'github_only', 'non_github')


def day60_lists():
    out = {}
    for r in json.load(open(BASE)):
        pub = date.fromisoformat(r['published_date']); first = {}
        for u in r.get('url_change_dates') or []:
            if u.get('earliest_added_date'):
                first[u['url']] = min(first.get(u['url'], '9999'), u['earliest_added_date'][:10])
        keep = lambda urls: {u for u in set(urls or []) if u in first and date.fromisoformat(first[u]) < pub + timedelta(days=CUTOFF_DAYS)}
        out[r['cve']] = {'final': {k: set(r.get(k + '_urls') or []) for k in LISTS},
                         'day60': {k: keep(r.get(k + '_urls')) for k in LISTS}}
    return out


def link_block(cves, lists, version, stats):
    cols = []
    for k in LISTS:                       # same order as the feature names: standardized, observed per list
        v = np.log1p([len(lists[c][version][k]) for c in cves]); st = stats[k]
        cols += [(v - st['mean']) / st['scale'], np.ones(len(cves))]
    cols += [np.array([float(len(lists[c][version]['github_only']) > 0) for c in cves]), np.ones(len(cves))]
    return np.stack(cols, 1).astype(np.float32)


def prepare():
    lists = day60_lists(); meta = {}
    os.makedirs(f'{HERE}/arrays', exist_ok=True)
    for f in FOLDS:
        z = np.load(f'{PREP}/fold_{f}/predictors.npz'); ids = json.load(open(f'{PREP}/fold_{f}/ids.json'))
        state = json.load(open(f'{PREP}/fold_{f}/structured_state.json')); names = state['feature_names']
        L = [names.index(n) for n in (f'log1p_{k}_urls_{s}' for k in LISTS for s in ('standardized', 'observed'))] + \
            [names.index('github_url_present'), names.index('github_url_presence_observed')]
        keep = [i for i in range(len(names)) if i not in L]
        final_stats = {k: state['numeric'][f'log1p_{k}_urls'] for k in LISTS}
        opt60 = {k: np.log1p([len(lists[c]['day60'][k]) for c in ids['optimization']]) for k in LISTS}
        day60_stats = {k: {'mean': float(v.mean()), 'scale': float(v.std()) or 1.0} for k, v in opt60.items()}
        arrays = {}
        for r in ('optimization', 'selection', 'assessment'):
            S = z[f'{r}_structured'].astype(np.float32)
            chk = link_block(ids[r], lists, 'final', final_stats)
            assert np.abs(chk - S[:, L]).max() < 1e-5, 'final link features do not reproduce the stored ones'
            arrays[f'{r}_final'] = S
            d60 = S.copy(); d60[:, L] = link_block(ids[r], lists, 'day60', day60_stats); arrays[f'{r}_day60'] = d60
            arrays[f'{r}_none'] = S[:, keep]
            dep = S.copy(); dep[:, L] = link_block(ids[r], lists, 'day60', final_stats); arrays[f'{r}_deploy'] = dep
            for t in ('D', 'DM'):
                arrays[f'{r}_{t}'] = z[f'{r}_{t}'].astype(np.float32); arrays[f'{r}_{t}_mask'] = z[f'{r}_{t}_mask'].astype(np.float32)
        np.savez(f'{HERE}/arrays/fold_{f}.npz', **arrays)
        lost = [len(lists[c]['final']['all_sources']) - len(lists[c]['day60']['all_sources']) for c in ids['assessment']]
        meta[f] = {'final_stats': final_stats, 'day60_stats': day60_stats, 'assessment_cves_losing_links': int(sum(x > 0 for x in lost)),
                   'assessment_links_final': int(sum(len(lists[c]['final']['all_sources']) for c in ids['assessment'])),
                   'assessment_links_day60': int(sum(len(lists[c]['day60']['all_sources']) for c in ids['assessment']))}
    json.dump(meta, open(f'{HERE}/arrays/meta.json', 'w'), indent=1)
    return meta


def fit(arm, version, fold, seed):
    import torch
    from torch import nn
    torch.set_num_threads(2)
    z = np.load(f'{HERE}/arrays/fold_{fold}.npz'); y = json.load(open(f'{PREP}/fold_{fold}/labels.json'))
    ids = json.load(open(f'{PREP}/fold_{fold}/ids.json'))

    def inputs(role, ver):
        s = z[f'{role}_{ver}']
        if arm == 'S':
            t = np.zeros((len(s), 768), np.float32); m = np.zeros((len(s), 4), np.float32)
        else:
            t = z[f'{role}_{arm}']; m = z[f'{role}_{arm}_mask']
        return [torch.tensor(t), torch.tensor(s), torch.tensor(m)]

    X = {r: inputs(r, version) for r in ('optimization', 'selection', 'assessment')}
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
    net = Net(X['optimization'][1].shape[1]); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    yy = torch.tensor(Y['optimization'], dtype=torch.float32); n = len(yy)
    best, stale, keep, epochs = float('inf'), 0, None, 0
    deploy = inputs('assessment', 'deploy') if version == 'final' else None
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
            with torch.no_grad():
                keep = (epoch, net(*X['assessment']).numpy().astype(float), net(*deploy).numpy().astype(float) if deploy else None)
        else:
            stale += 1
            if stale >= 15: break
    out = [dict(arm=f'{arm}_{version}', fold=fold, seed=seed, epoch=keep[0], epochs_run=epochs, selection_rmse=best,
                cve=ids['assessment'], actual=Y['assessment'].tolist(), prediction=keep[1].tolist())]
    if deploy:
        out.append(dict(out[0], arm=f'{arm}_deploy', prediction=keep[2].tolist()))
    return out


if __name__ == '__main__':
    from joblib import Parallel, delayed
    meta = prepare(); print(json.dumps({f: {k: v for k, v in m.items() if 'stats' not in k} for f, m in meta.items()}), flush=True)
    jobs = [(a, v, f, s) for a in ('S', 'D', 'DM') for v in ('final', 'day60', 'none') for f in FOLDS for s in SEEDS]
    res = [o for out in Parallel(n_jobs=30, verbose=5)(delayed(fit)(*j) for j in jobs) for o in out]
    os.makedirs(f'{HERE}/fits', exist_ok=True)
    rows = [dict(arm=o['arm'], fold=o['fold'], seed=o['seed'], cve=c, actual=a, prediction=p) for o in res for c, a, p in zip(o['cve'], o['actual'], o['prediction'])]
    pd.DataFrame(rows).to_csv(f'{HERE}/fits/predictions.csv.gz', index=False)
    pd.DataFrame([{k: v for k, v in o.items() if k not in ('cve', 'actual', 'prediction')} for o in res]).to_csv(f'{HERE}/fits/fits.csv', index=False)
    print('fits', len(jobs), '| prediction sets', len(res))
