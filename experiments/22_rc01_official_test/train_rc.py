"""RC01 launcher (rc_model.py): tasks reg (Day-60 EPSS regression) and cls (>= 0.1 classification) x views D, DM x arms
tabular, pooled_notab, nodes_notab, rgcn_notab, pooled, nodes, rgcn (each at its HP01 best setting) x seeds 17, 29, 43,
59, 71 = 140 fits. Each fit trains on the official RD02 train role, chooses its epoch and cut-offs on validation, and
predicts the official test role in the same run. Each fit writes fits/{task}_{view}_{arm}_s{seed}.pt (best checkpoint:
weights, settings, selection criterion, validation cut-offs, validation and test predictions) and .json (the same
without weights) last, atomically; rerun to resume; slowest fits start first. CPU, 2 threads per fit, deterministic.

    python -B -W ignore train_rc.py --jobs 40          # full run (resumable)
    python -B -W ignore train_rc.py --status
    python -B -W ignore train_rc.py --smoke            # 1 epoch, seed 17, every task x view x arm, into the scratch dir
"""
import argparse, json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rc_model as RM

VIEWS, SEEDS = ['D', 'DM'], [17, 29, 43, 59, 71]
COST = {'rgcn': 10, 'rgcn_notab': 10, 'nodes': 3, 'nodes_notab': 3, 'pooled': .5, 'pooled_notab': .5, 'tabular': .1}
SCRATCH = '/tmp/epss_tpg_scratch/rc01_smoke'
_D = {}


def run_one(task, view, arm, seed, out, max_epochs):
    import torch
    import train as T
    name = f'{task}_{view}_{arm}_s{seed}'
    if os.path.exists(f'{out}/{name}.json'): return name
    if RM.ARMS[arm][0] != 'tabular' and view not in _D: _D[view] = RM.load_data(view)[1]
    meta, ckpt = RM.fit(T, _D.get(view), view, arm, task, seed, max_epochs=max_epochs)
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
    jobs = [(t, v, r, s) for t in RM.TASKS for v in VIEWS for r in RM.ARMS for s in SEEDS]
    if a.smoke: jobs = [(t, v, r, 17) for t in RM.TASKS for v in VIEWS for r in RM.ARMS]; max_epochs = 1; out = a.fits_dir or SCRATCH
    jobs.sort(key=lambda j: -(COST[j[2]] * (2 if j[1] == 'DM' else 1)))
    for v in VIEWS:
        assert (RM.KV / f'data/{v}/index.json').exists() and Path(f'{RM.KM.TOPICS}_{v}_vec.npy').exists(), f'missing pack or topic overlay for {v}'
    assert (HERE / 'data/labels.npz').exists(), 'run prepare_rc.py first'
    done = [j for j in jobs if os.path.exists(f'{out}/{j[0]}_{j[1]}_{j[2]}_s{j[3]}.json')]
    print(f'RC01: {len(jobs)} fits requested; {len(done)} done; {len(jobs) - len(done)} to run; output {out}', flush=True)
    print('settings: ' + '; '.join(f'{k} <- {v}' for k, v in RM.BEST_TAG.items()), flush=True)
    if a.status: sys.exit()
    os.makedirs(out, exist_ok=True)
    from joblib import Parallel, delayed
    Parallel(n_jobs=a.jobs)(delayed(run_one)(*j, out, max_epochs) for j in jobs)
    print('all requested fits finished', time.strftime('%Y-%m-%d %H:%M:%S'), flush=True)
