"""DF03 launcher (forecast_h.py): cells (start day, horizon) (30, 60), (0, 90), (7, 90), (30, 90) x arms (history,
pooled_notab, rgcn_notab, tabular, pooled, rgcn), each at its BEST setting (HP01 choice; forecast_h.BEST) x folds 1-3 x
seeds 17, 29, 43, 59, 71 = 360 fits. Each fit writes
fits/{arm}_a{a}_h{Z}_f{fold}_s{seed}.pt (best checkpoint: weights + settings + selection criterion), .npz (assessment
forecasts, float32, days a+1..Z) and .json (metadata) last, atomically; rerun to resume; slowest fits start first.
CPU only, 2 threads per fit, deterministic algorithms. Development folds only; official validation/test never read.

    python -B -W ignore train_h.py --jobs 40          # full run (resumable)
    python -B -W ignore train_h.py --status
    python -B -W ignore train_h.py --smoke            # 1 epoch per arm and cell, fold 1, seed 17, into the scratch dir
"""
import argparse, json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import forecast_h as FH

DATA, TOPICS = ROOT / 'experiments/12_full_rebuild/data', ROOT / 'experiments/14_gnn_redesign/topics/v5'
FOLDS, SEEDS = [1, 2, 3], [17, 29, 43, 59, 71]
COST = {'rgcn': 6, 'rgcn_notab': 6, 'pooled': 1, 'pooled_notab': 1, 'tabular': .3, 'history': .3}
_D = {}


def run_one(arm, a, Z, fold, seed, out, max_epochs):
    import numpy as np, torch
    import train as T, gnn as G
    T.PREP = FH.PREP
    name = f'{arm}_a{a}_h{Z}_f{fold}_s{seed}'
    if os.path.exists(f'{out}/{name}.json'): return name
    if FH.ARMS[arm][0] is not None and 'D' not in _D: _D['D'] = G.make_data(T, str(DATA), str(TOPICS))('D')
    meta, pred, clim, ckpt = FH.fit(T, _D.get('D'), arm, a, Z, fold, seed, max_epochs=max_epochs)
    torch.save(ckpt, f'{out}/{name}.pt.writing'); os.replace(f'{out}/{name}.pt.writing', f'{out}/{name}.pt')
    np.savez_compressed(f'{out}/{name}.writing.npz', pred=pred, clim=clim); os.replace(f'{out}/{name}.writing.npz', f'{out}/{name}.npz')
    json.dump(meta, open(f'{out}/{name}.json.writing', 'w')); os.replace(f'{out}/{name}.json.writing', f'{out}/{name}.json')
    print(f'[done {time.strftime("%H:%M:%S")}] {name}: epoch {meta["epoch"]}/{meta["epochs_run"]}, {meta["seconds"]:.0f} s, '
          f'{meta["params"]:,} parameters, selection RMSE {meta["selection_rmse"]:.5f} (persistence {meta["selection_rmse_persistence"]:.5f})', flush=True)
    return name


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=8); ap.add_argument('--fits-dir', default=None)
    ap.add_argument('--status', action='store_true'); ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    out = a.fits_dir or str(HERE / 'fits'); max_epochs = 100
    jobs = [(r, an, Z, f, s) for an, Z in FH.CELLS for r in FH.ARMS for f in FOLDS for s in SEEDS]
    if a.smoke:
        jobs = [(r, an, Z, 1, 17) for an, Z in FH.CELLS for r in FH.ARMS]; max_epochs = 1
        out = a.fits_dir or '/tmp/epss_tpg_scratch/df03_smoke'
    jobs.sort(key=lambda j: -(COST[j[0]] * j[3]))
    assert (HERE / 'data/series90.npz').exists(), 'run prepare_series90.py first'
    assert (DATA / 'D/index.json').exists() and Path(f'{TOPICS}_D_vec.npy').exists(), 'missing v5ad D graphs or topic overlay'
    done = [j for j in jobs if os.path.exists(f'{out}/{j[0]}_a{j[1]}_h{j[2]}_f{j[3]}_s{j[4]}.json')]
    print(f'DF03: {len(jobs)} fits requested; {len(done)} done; {len(jobs) - len(done)} to run; output {out}', flush=True)
    print('settings: ' + '; '.join(f'{k} <- {v}' for k, v in FH.BEST_TAG.items()), flush=True)
    if a.status: sys.exit()
    os.makedirs(out, exist_ok=True)
    from joblib import Parallel, delayed
    Parallel(n_jobs=a.jobs)(delayed(run_one)(*j, out, max_epochs) for j in jobs)
    print('all requested fits finished', time.strftime('%Y-%m-%d %H:%M:%S'), flush=True)
