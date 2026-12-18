"""FR01 training: production (v3) versus rebuilt (v5ad) TPG under the original and the fixed graph model.

Model, settings and fit() are TF01's, unchanged (../06_tpg_fixed/train.py): structured 53->32, source flags, head
68->32->1, sigmoid, MSE, AdamW 1e-3 / 1e-4, batch 8, at most 100 epochs, patience 15, earliest strictly best selection
RMSE; Reddit within-version v2 folds 1-3 (CT07 / FC01 Run 1 roles), seeds 17 29 43 59 71. Development roles only: the
official validation and test sets are never read. Only the input arrays differ between the arms:

  arm               graphs                          model
  v3_pooled         production v3 (TF01 data/)      mean of TOKEN embeddings (FC01 pooled control)
  v3_orig           production v3                   FC01 graph model (hashed edge features, sum, mean readout)
  v3_fixed          production v3                   fixed: source one-hot, exact edge labels, reverse edges, per-source readout
  v5_orig           rebuilt v5ad (data/)            FC01 graph model
  v5_fixed          rebuilt v5ad                    fixed
  v5_fixed_noedges  rebuilt v5ad                    fixed node encoding and readout, no message passing

Each fit is one JSON in --fits-dir (resume = rerun the same command); --assemble writes fits/predictions.csv.gz and
fits/fits.csv for evaluate_fr.py. CPU only (2 threads per fit, as TF01).

    python -B -W ignore train_fr.py --jobs 36                       # all 180 fits
    python -B -W ignore train_fr.py --views DM --arms v5_fixed --jobs 8
    python -B -W ignore train_fr.py --status
    python -B -W ignore train_fr.py --assemble
"""
import argparse, glob, json, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
TF01 = HERE.parent / '06_tpg_fixed'
sys.path.insert(0, str(TF01))
import train as T
# fold ids, labels and structured predictors: same files as TF01, located relative to this checkout (portable to a workstation)
PREP = str(HERE.parents[1] / 'EPSS_TPG/05_results/08_fresh_studies/13_within_version_pooled_v1/01_reddit/v2/full/prepared/main')
T.PREP = PREP

ARMS = {'v3_pooled': ('v3', 'pooled'), 'v3_orig': ('v3', 'orig'), 'v3_fixed': ('v3', 'fixed'),
        'v5_orig': ('v5', 'orig'), 'v5_fixed': ('v5', 'fixed'), 'v5_fixed_noedges': ('v5', 'fixed_noedges')}
DATA = {'v3': TF01 / 'data', 'v5': HERE / 'data'}
VIEWS, FOLDS, SEEDS = ['D', 'DM'], [1, 2, 3], [17, 29, 43, 59, 71]
COST = {'fixed': 5, 'orig': 4, 'fixed_noedges': 2, 'pooled': 1}


class DataAt(T.Data):
    """TF01's Data reading from another base directory (same array layout)."""
    def __init__(self, view, base):
        d = f'{base}/{view}'
        self.idx = json.load(open(f'{d}/index.json'))
        self.obj = {k: i for i, k in enumerate(self.idx['objects'])}
        self.nptr = np.asarray(self.idx['node_ptr']); self.eptr = np.asarray(self.idx['edge_ptr'])
        m = lambda n: np.load(f'{d}/{n}.npy', mmap_mode='r')
        self.x, self.sub, self.tok, self.emb, self.src = m('x'), m('subtype'), m('token'), m('emb'), m('src')
        self.ei, self.et, self.f88 = m('ei'), m('et'), m('f88')
        self.lab = {k: m(f'lab_{k}') for k in T.LABS}; self.agent = m('lab_agent')
        self.vocab = {k: len(v) + 2 for k, v in self.idx['vocab'].items()}


def run_one(view, arm, fold, seed, out, max_epochs):
    path = f'{out}/{view}_{arm}_f{fold}_s{seed}.json'
    if os.path.exists(path): return path
    graphs, model = ARMS[arm]
    T.PREP = PREP                                         # joblib workers re-import train, so patch here too
    T.Data = lambda v: DataAt(v, DATA[graphs])           # this worker process runs one fit at a time
    r = T.fit(view, model, fold, seed, max_epochs=max_epochs)
    r.update(arm=arm, graphs=graphs, model=model)
    tmp = path + '.writing'; json.dump(r, open(tmp, 'w')); os.replace(tmp, path)
    print(f'[done {time.strftime("%H:%M:%S")}] {view} {arm} fold {fold} seed {seed}: epoch {r["epoch"]}, {r["seconds"]:.0f} s', flush=True)
    return path


def jobs(a):
    return sorted([(v, r, f, s) for v in a.views for r in a.arms for f in a.folds for s in a.seeds],
                  key=lambda j: -(COST[ARMS[j[1]][1]] * (2.5 if j[0] == 'DM' else 1) * (1.1 if ARMS[j[1]][0] == 'v5' else 1) * j[2]))


def assemble(out):
    import pandas as pd
    res = [json.load(open(p)) for p in sorted(glob.glob(f'{out}/*.json'))]
    need = len(VIEWS) * len(ARMS) * len(FOLDS) * len(SEEDS)
    print(f'{len(res)} of {need} fits present'); assert len(res) == need, 'not all fits are finished'
    os.makedirs(HERE / 'fits', exist_ok=True)
    rows = [dict(view=o['view'], arm=o['arm'], fold=o['fold'], seed=o['seed'], cve=c, actual=y, prediction=p)
            for o in res for c, y, p in zip(o['cve'], o['actual'], o['prediction'])]
    pd.DataFrame(rows).to_csv(HERE / 'fits/predictions.csv.gz', index=False)
    pd.DataFrame([{k: v for k, v in o.items() if k not in ('cve', 'actual', 'prediction')} for o in res]).to_csv(HERE / 'fits/fits.csv', index=False)
    print('assembled into', HERE / 'fits')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--views', nargs='+', default=VIEWS); ap.add_argument('--arms', nargs='+', default=list(ARMS))
    ap.add_argument('--folds', nargs='+', type=int, default=FOLDS); ap.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    ap.add_argument('--jobs', type=int, default=8); ap.add_argument('--fits-dir', default=str(HERE / 'fits_json'))
    ap.add_argument('--max-epochs', type=int, default=100)
    ap.add_argument('--assemble', action='store_true'); ap.add_argument('--status', action='store_true')
    a = ap.parse_args()
    for arm in a.arms: assert arm in ARMS, f'unknown arm {arm}'
    for g in {ARMS[r][0] for r in a.arms}:
        for v in a.views: assert (DATA[g] / v / 'index.json').exists(), f'missing packed data {DATA[g] / v}'
    if a.assemble: assemble(a.fits_dir); sys.exit()
    J = jobs(a); done = [j for j in J if os.path.exists(f'{a.fits_dir}/{j[0]}_{j[1]}_f{j[2]}_s{j[3]}.json')]
    print(f'{len(J)} fits requested; {len(done)} done; {len(J) - len(done)} to run', flush=True)
    if a.status: sys.exit()
    os.makedirs(a.fits_dir, exist_ok=True)
    from joblib import Parallel, delayed
    Parallel(n_jobs=a.jobs)(delayed(run_one)(*j, a.fits_dir, a.max_epochs) for j in J)
    print('all requested fits finished', flush=True)
