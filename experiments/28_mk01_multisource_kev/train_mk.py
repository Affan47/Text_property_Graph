"""MK01 launcher (mk_model.py): VulnCheck KEV yes/no x views D, DM, DU, DMU (KEV-screened, as of Day 60) x arms tabular,
pooled_notab, nodes_notab, rgcn_notab, pooled, nodes, rgcn (each at its HP01 best setting) x seeds 17, 29, 43, 59, 71 =
140 fits. Each fit trains on the MT01 train role, chooses its epoch and cut-off on validation (max F1) and predicts test
in the same run. Each fit writes fits/{view}_{arm}_s{seed}.pt (best checkpoint: weights, settings, selection criterion,
validation cut-offs, validation and test predictions) and .json (the same without weights) last, atomically; rerun to
resume; the slowest fits start first. CPU, 2 threads per fit, deterministic.

    python -B -W ignore train_mk.py --jobs 40          # full run (resumable)
    python -B -W ignore train_mk.py --status
    python -B -W ignore train_mk.py --smoke            # 1 epoch, seed 17, every view x arm, into the scratch dir
"""
import argparse, json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mk_model as MS

VIEWS, SEEDS = list(MS.VIEWS), [17, 29, 43, 59, 71]
COST = {'rgcn': 10, 'rgcn_notab': 10, 'nodes': 3, 'nodes_notab': 3, 'pooled': .5, 'pooled_notab': .5, 'tabular': .1}
VIEW_COST = {'D': 1, 'DU': 3.2, 'DM': 6.5, 'DMU': 8.7}          # mean nodes per graph relative to D (MT01 packs)
SCRATCH = '/tmp/epss_tpg_scratch/mk01_smoke'
_D = {}


def run_one(view, arm, seed, out, max_epochs):
    import torch
    import train as T
    name = f'{view}_{arm}_s{seed}'
    if os.path.exists(f'{out}/{name}.json'): return name
    if MS.ARMS[arm][0] != 'tabular' and view not in _D: _D[view] = MS.load_data(view)[1]
    meta, ckpt = MS.fit(T, _D.get(view), view, arm, seed, max_epochs=max_epochs)
    torch.save(ckpt, f'{out}/{name}.pt.writing'); os.replace(f'{out}/{name}.pt.writing', f'{out}/{name}.pt')
    json.dump(meta, open(f'{out}/{name}.json.writing', 'w')); os.replace(f'{out}/{name}.json.writing', f'{out}/{name}.json')
    sel = f'validation F1 {meta["validation_f1"]:.3f}, log loss {meta["validation_logloss"]:.5f}'
    print(f'[done {time.strftime("%H:%M:%S")}] {name}: epoch {meta["epoch"]}/{meta["epochs_run"]}, {meta["seconds"]:.0f} s, '
          f'{meta["params"]:,} parameters, {sel}', flush=True)
    return name


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=8); ap.add_argument('--fits-dir', default=None)
    ap.add_argument('--status', action='store_true'); ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    out = a.fits_dir or str(HERE / 'fits'); max_epochs = 100
    jobs = [(v, r, s) for v in VIEWS for r in MS.ARMS for s in SEEDS]
    if a.smoke: jobs = [(v, r, 17) for v in VIEWS for r in MS.ARMS]; max_epochs = 1; out = a.fits_dir or SCRATCH
    jobs.sort(key=lambda j: -(COST[j[1]] * VIEW_COST[j[0]]))
    for v in VIEWS:
        base, topics = MS.PACK[v]
        assert (base / f'{v}/index.json').exists() and Path(f'{topics}_{v}_vec.npy').exists(), f'missing pack or topic overlay for {v}'
    done = [j for j in jobs if os.path.exists(f'{out}/{j[0]}_{j[1]}_s{j[2]}.json')]
    print(f'MK01: {len(jobs)} fits requested; {len(done)} done; {len(jobs) - len(done)} to run; output {out}', flush=True)
    print('settings: ' + '; '.join(f'{k} <- {v}' for k, v in MS.BEST_TAG.items()) + '; link columns zeroed; label in VulnCheck KEV', flush=True)
    if a.status: sys.exit()
    os.makedirs(out, exist_ok=True)
    from joblib import Parallel, delayed
    Parallel(n_jobs=a.jobs)(delayed(run_one)(*j, out, max_epochs) for j in jobs)
    print('all requested fits finished', time.strftime('%Y-%m-%d %H:%M:%S'), flush=True)
