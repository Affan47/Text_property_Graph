"""TF01 resumable launcher for a local workstation. Uses the same fit() as train.py (identical model and settings).

Each finished fit is saved as one JSON file in --fits-dir, so an interrupted run resumes where it stopped.
--assemble writes fits/predictions.csv.gz and fits/fits.csv in the format evaluate.py reads.
Examples:
  python -B -W ignore run_local.py --jobs 16 --threads 2
  python -B -W ignore run_local.py --views DM --arms fixed fixed_noedges --jobs 8 --threads 4
  python -B -W ignore run_local.py --assemble
"""
import argparse, glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import train


def run_one(view, arm, fold, seed, threads, out, max_epochs):
    import torch
    path = f'{out}/{view}_{arm}_f{fold}_s{seed}.json'
    if os.path.exists(path): return path
    torch.set_num_threads(threads)
    r = train.fit(view, arm, fold, seed, max_epochs=max_epochs)
    tmp = path + '.writing'; json.dump(r, open(tmp, 'w')); os.replace(tmp, path)
    print(f'[done] {view} {arm} fold {fold} seed {seed}: epoch {r["epoch"]}, {r["seconds"]:.0f} s', flush=True)
    return path


def assemble(out):
    import pandas as pd
    res = [json.load(open(p)) for p in sorted(glob.glob(f'{out}/*.json'))]
    need = len(train.VIEWS) * len(train.ARMS) * len(train.FOLDS) * len(train.SEEDS)
    print(f'{len(res)} of {need} fits present'); assert len(res) == need, 'not all fits are finished'
    os.makedirs(f'{HERE}/fits', exist_ok=True)
    rows = [dict(view=o['view'], arm=o['arm'], fold=o['fold'], seed=o['seed'], cve=c, actual=a, prediction=p)
            for o in res for c, a, p in zip(o['cve'], o['actual'], o['prediction'])]
    pd.DataFrame(rows).to_csv(f'{HERE}/fits/predictions.csv.gz', index=False)
    pd.DataFrame([{k: v for k, v in o.items() if k not in ('cve', 'actual', 'prediction')} for o in res]).to_csv(f'{HERE}/fits/fits.csv', index=False)
    print('assembled into', f'{HERE}/fits')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--views', nargs='+', default=train.VIEWS); ap.add_argument('--arms', nargs='+', default=train.ARMS)
    ap.add_argument('--folds', nargs='+', type=int, default=train.FOLDS); ap.add_argument('--seeds', nargs='+', type=int, default=train.SEEDS)
    ap.add_argument('--jobs', type=int, default=8); ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--fits-dir', default=f'{HERE}/fits_local'); ap.add_argument('--max-epochs', type=int, default=100)
    ap.add_argument('--assemble', action='store_true')
    a = ap.parse_args()
    if a.assemble: assemble(a.fits_dir); sys.exit()
    os.makedirs(a.fits_dir, exist_ok=True)
    from joblib import Parallel, delayed
    # Longest fits first (graph models on description+posts), so they do not become stragglers at the end.
    cost = {'fixed': 5, 'orig': 4, 'fixed_noedges': 2, 'orig_noedges': 2, 'pooled': 1}
    jobs = sorted([(v, r, f, s) for v in a.views for r in a.arms for f in a.folds for s in a.seeds],
                  key=lambda j: -(cost[j[1]] * (2.5 if j[0] == 'DM' else 1) * j[2]))
    print(f'{len(jobs)} fits requested; already done: {sum(os.path.exists(f"{a.fits_dir}/{v}_{r}_f{f}_s{s}.json") for v, r, f, s in jobs)}', flush=True)
    Parallel(n_jobs=a.jobs)(delayed(run_one)(*j, a.threads, a.fits_dir, a.max_epochs) for j in jobs)
