"""MF01 launcher (forecast_m.py): cells 0->60, 7->60, 30->60, 0->90, 7->90, 30->90 x arms history, pooled_notab,
rgcn_notab, tabular, pooled, rgcn (each at its DF03/DF04 best setting) x seeds 17, 29, 43, 59, 71 = 180 fits. Each fit
trains on the MT01 train role, chooses its epoch on the version-stable validation CVEs, and forecasts every test CVE in
the same run. Writes fits/{arm}_a{a}_h{Z}_s{seed}.pt (best checkpoint: weights + settings + selection criterion), .npz
(test and validation forecasts, climatology) and .json (metadata) last, atomically; rerun to resume; slowest fits first.
CPU, 2 threads per fit, deterministic algorithms.

    python -B -W ignore train_mf.py --jobs 40          # full run (resumable)
    python -B -W ignore train_mf.py --status
    python -B -W ignore train_mf.py --smoke            # 1 epoch per arm and cell, seed 17, into the scratch dir
"""
import argparse, json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import forecast_m as FM

SEEDS = [17, 29, 43, 59, 71]
COST = {'rgcn': 6, 'rgcn_notab': 6, 'pooled': 1, 'pooled_notab': 1, 'tabular': .3, 'history': .3}
SCRATCH = '/tmp/epss_tpg_scratch/mf01_smoke'
_D = {}


def run_one(arm, a, Z, seed, out, max_epochs):
    import numpy as np, torch
    name = f'{arm}_a{a}_h{Z}_s{seed}'
    if os.path.exists(f'{out}/{name}.json'): return name
    import train as T
    if FM.ARMS[arm][0] is not None and 'D' not in _D: _D['D'] = FM.load_data()[1]
    meta, pt, pv, clim, ckpt = FM.fit_m(T, _D.get('D'), arm, a, Z, seed, max_epochs=max_epochs)
    torch.save(ckpt, f'{out}/{name}.pt.writing'); os.replace(f'{out}/{name}.pt.writing', f'{out}/{name}.pt')
    np.savez_compressed(f'{out}/{name}.writing.npz', test=pt, validation=pv, clim=clim); os.replace(f'{out}/{name}.writing.npz', f'{out}/{name}.npz')
    json.dump(meta, open(f'{out}/{name}.json.writing', 'w')); os.replace(f'{out}/{name}.json.writing', f'{out}/{name}.json')
    print(f'[done {time.strftime("%H:%M:%S")}] {name}: epoch {meta["epoch"]}/{meta["epochs_run"]}, {meta["seconds"]:.0f} s, '
          f'{meta["params"]:,} parameters, validation RMSE {meta["selection_rmse"]:.5f} (persistence {meta["selection_rmse_persistence"]:.5f})', flush=True)
    return name


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=8); ap.add_argument('--fits-dir', default=None)
    ap.add_argument('--status', action='store_true'); ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    out = a.fits_dir or str(HERE / 'fits'); max_epochs = 100
    jobs = [(r, an, Z, s) for an, Z in FM.CELLS for r in FM.ARMS for s in SEEDS]
    if a.smoke: jobs = [(r, an, Z, 17) for an, Z in FM.CELLS for r in FM.ARMS]; max_epochs = 1; out = a.fits_dir or SCRATCH
    jobs.sort(key=lambda j: -(COST[j[0]] * (j[2] - j[1])))
    assert (HERE / 'data/series90.npz').exists() and (HERE / 'data/structured_asof.npz').exists(), 'run prepare_mf.py first'
    assert (FM.DATA / 'D/index.json').exists() and Path(f'{FM.TOPICS}_D_vec.npy').exists(), 'MT01 D pack or topic overlay missing'
    done = [j for j in jobs if os.path.exists(f'{out}/{j[0]}_a{j[1]}_h{j[2]}_s{j[3]}.json')]
    print(f'MF01: {len(jobs)} fits requested; {len(done)} done; {len(jobs) - len(done)} to run; output {out}', flush=True)
    print('settings: ' + '; '.join(f'{k} <- {v}' for k, v in FM.BEST_TAG.items()) + '; structured as of the start day', flush=True)
    if a.status: sys.exit()
    os.makedirs(out, exist_ok=True)
    from joblib import Parallel, delayed
    Parallel(n_jobs=a.jobs)(delayed(run_one)(*j, out, max_epochs) for j in jobs)
    print('all requested fits finished', time.strftime('%Y-%m-%d %H:%M:%S'), flush=True)
