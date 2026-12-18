"""MG01 launcher (ms_model.py): tasks reg (Day-60 EPSS regression) and cls (>= 0.1 classification) x views D, DM, DU,
DMU x arms tabular, pooled_notab, nodes_notab, rgcn_notab, pooled, nodes, rgcn (each at its HP01 best setting) x seeds
17, 29, 43, 59, 71 = 280 fits. Each fit trains on the MT01 train role (2,546), chooses its epoch and cut-offs on
validation (1,104) and predicts test (651) in the same run. Each fit writes fits/{task}_{view}_{arm}_s{seed}.pt (best
checkpoint: weights, settings, selection criterion, validation cut-offs, validation and test predictions) and .json (the
same without weights) last, atomically; rerun to resume; the slowest fits start first. CPU, 2 threads per fit,
deterministic.

The tabular arm does not read text, so its result is the same in every view (same inputs; only the source flags of the
view differ). It is still run per view, as in RC01, so every view has a complete set of 7 arms.

    python -B -W ignore train_ms.py --jobs 40          # full run (resumable)
    python -B -W ignore train_ms.py --status
    python -B -W ignore train_ms.py --smoke            # 1 epoch, seed 17, every task x view x arm, into the scratch dir
"""
import argparse, json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ms_model as MS

VIEWS, SEEDS = list(MS.VIEWS), [17, 29, 43, 59, 71]
COST = {'rgcn': 10, 'rgcn_notab': 10, 'nodes': 3, 'nodes_notab': 3, 'pooled': .5, 'pooled_notab': .5, 'tabular': .1}
VIEW_COST = {'D': 1, 'DU': 3.2, 'DM': 6.5, 'DMU': 8.7}          # mean nodes per graph relative to D (MT01 packs)
SCRATCH = '/tmp/epss_tpg_scratch/mg01_smoke'
_D = {}


def run_one(task, view, arm, seed, out, max_epochs):
    import torch
    import train as T
    name = f'{task}_{view}_{arm}_s{seed}'
    if os.path.exists(f'{out}/{name}.json'): return name
    if MS.ARMS[arm][0] != 'tabular' and view not in _D: _D[view] = MS.load_data(view)[1]
    meta, ckpt = MS.fit(T, _D.get(view), view, arm, task, seed, max_epochs=max_epochs)
    torch.save(ckpt, f'{out}/{name}.pt.writing'); os.replace(f'{out}/{name}.pt.writing', f'{out}/{name}.pt')
    json.dump(meta, open(f'{out}/{name}.json.writing', 'w')); os.replace(f'{out}/{name}.json.writing', f'{out}/{name}.json')
    sel = (f'validation RMSE {meta["validation_rmse"]:.5f}' if task == 'reg' else
           f'validation F1 {meta["validation_f1"]:.3f}, log loss {meta["validation_logloss"]:.5f}')
    print(f'[done {time.strftime("%H:%M:%S")}] {name}: epoch {meta["epoch"]}/{meta["epochs_run"]}, {meta["seconds"]:.0f} s, '
          f'{meta["params"]:,} parameters, {sel}', flush=True)
    return name


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=8); ap.add_argument('--fits-dir', default=None)
    ap.add_argument('--status', action='store_true'); ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    out = a.fits_dir or str(HERE / 'fits'); max_epochs = 100
    jobs = [(t, v, r, s) for t in MS.TASKS for v in VIEWS for r in MS.ARMS for s in SEEDS]
    if a.smoke: jobs = [(t, v, r, 17) for t in MS.TASKS for v in VIEWS for r in MS.ARMS]; max_epochs = 1; out = a.fits_dir or SCRATCH
    jobs.sort(key=lambda j: -(COST[j[2]] * VIEW_COST[j[1]]))
    for v in VIEWS:
        assert (MS.DATA / f'{v}/index.json').exists() and Path(f'{MS.TOPICS}_{v}_vec.npy').exists(), f'missing pack or topic overlay for {v}'
    done = [j for j in jobs if os.path.exists(f'{out}/{j[0]}_{j[1]}_{j[2]}_s{j[3]}.json')]
    print(f'MG01: {len(jobs)} fits requested; {len(done)} done; {len(jobs) - len(done)} to run; output {out}', flush=True)
    print('settings: ' + '; '.join(f'{k} <- {v}' for k, v in MS.BEST_TAG.items()) + f'; structured {MS.STRUCTURED}', flush=True)
    if a.status: sys.exit()
    os.makedirs(out, exist_ok=True)
    from joblib import Parallel, delayed
    Parallel(n_jobs=a.jobs)(delayed(run_one)(*j, out, max_epochs) for j in jobs)
    print('all requested fits finished', time.strftime('%Y-%m-%d %H:%M:%S'), flush=True)
