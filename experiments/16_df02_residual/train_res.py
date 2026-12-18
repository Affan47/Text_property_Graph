"""DF02 launcher (residual head, forecast_res.py): anchors 0 and 7 x arms (history, pooled_notab, rgcn_notab, tabular, pooled, rgcn) x folds 1-3 x seeds
17, 29, 43, 59, 71 = 180 fits. Each fit writes fits/{arm}_a{anchor}_f{fold}_s{seed}.json (metadata), .npz (assessment
forecasts, float32, days a+1..60) and .pt (best weights), atomically; rerun to resume; slowest fits start first. CPU only,
2 threads per fit. Development folds only; official validation/test never read.

    python -B -W ignore train_res.py --jobs 40          # full run (resumable)
    python -B -W ignore train_res.py --status
    python -B -W ignore train_res.py --smoke            # 1 epoch per arm and anchor, fold 1, seed 17, into the scratch dir
"""
import argparse, json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import forecast_res as FC

DATA, TOPICS = ROOT / 'experiments/12_full_rebuild/data', ROOT / 'experiments/14_gnn_redesign/topics/v5'
FOLDS, SEEDS = [1, 2, 3], [17, 29, 43, 59, 71]
COST = {'rgcn': 6, 'rgcn_notab': 6, 'pooled': 1, 'pooled_notab': 1, 'tabular': .3, 'history': .3}
_D = {}


def run_one(arm, a, fold, seed, out, max_epochs):
    import numpy as np, torch
    import train as T, gnn as G
    T.PREP = FC.PREP
    name = f'{arm}_a{a}_f{fold}_s{seed}'
    if os.path.exists(f'{out}/{name}.json'): return name
    if FC.ARMS[arm][0] is not None and 'D' not in _D: _D['D'] = G.make_data(T, str(DATA), str(TOPICS))('D')
    meta, pred, clim, state = FC.fit(T, G, _D.get('D'), arm, a, fold, seed, max_epochs=max_epochs)
    torch.save(state, f'{out}/{name}.pt.writing'); os.replace(f'{out}/{name}.pt.writing', f'{out}/{name}.pt')
    np.savez_compressed(f'{out}/{name}.writing.npz', pred=pred, clim=clim); os.replace(f'{out}/{name}.writing.npz', f'{out}/{name}.npz')
    json.dump(meta, open(f'{out}/{name}.json.writing', 'w')); os.replace(f'{out}/{name}.json.writing', f'{out}/{name}.json')
    print(f'[done {time.strftime("%H:%M:%S")}] {name}: epoch {meta["epoch"]}/{meta["epochs_run"]}, {meta["seconds"]:.0f} s, '
          f'{meta["params"]:,} parameters, selection RMSE {meta["selection_rmse"]:.5f}', flush=True)
    return name


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=8); ap.add_argument('--fits-dir', default=None)
    ap.add_argument('--status', action='store_true'); ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    out = a.fits_dir or str(HERE / 'fits'); max_epochs = 100
    jobs = [(r, an, f, s) for an in FC.ANCHORS for r in FC.ARMS for f in FOLDS for s in SEEDS]
    if a.smoke:
        jobs = [(r, an, 1, 17) for an in FC.ANCHORS for r in FC.ARMS]; max_epochs = 1; out = a.fits_dir or '/tmp/df02_smoke'
    jobs.sort(key=lambda j: -(COST[j[0]] * j[2]))
    assert (ROOT / 'experiments/15_daily_forecast/data/series.npz').exists(), 'run DF01 prepare_series.py first'
    assert (DATA / 'D/index.json').exists() and Path(f'{TOPICS}_D_vec.npy').exists(), 'missing v5ad D graphs or topic overlay'
    done = [j for j in jobs if os.path.exists(f'{out}/{j[0]}_a{j[1]}_f{j[2]}_s{j[3]}.json')]
    print(f'DF02: {len(jobs)} fits requested; {len(done)} done; {len(jobs) - len(done)} to run; output {out}', flush=True)
    if a.status: sys.exit()
    os.makedirs(out, exist_ok=True)
    from joblib import Parallel, delayed
    Parallel(n_jobs=a.jobs)(delayed(run_one)(*j, out, max_epochs) for j in jobs)
    print('all requested fits finished', flush=True)
