"""HP02 launcher (design: REPORT.md section 2). Default and HP01-tuned configurations of every model type on the other tasks.
Every model type is also run at its best setting: rgcn is refitted with its HP01 choice
in A, B and C (+15, +30 and +60 fits = 465 in all); its default fits are the existing GN01 / DF02 ones.
  A  Day-60 regression, view DM:        nodes / pooled / tabular x default, tuned + rgcn tuned x folds 1-3 x 5 seeds = 105 fits
  B  >= 0.1 classification, D and DM:   the same arms x 2 views                                                 = 210 fits
  C  DF02 daily forecast, day 0 and 7:  rgcn_notab, rgcn (rgcn config), pooled_notab, pooled (pooled config), tabular
                                        (tabular config), tuned only; the defaults are the existing DF02 fits
                                        (reproduced exactly for pooled/tabular, test_sens.py)                   = 150 fits
Writes, atomically and JSON last (the JSON marks a finished fit; rerun to resume):
  fits/<name>.pt    best checkpoint: {state_dict, cfg (full settings), arm/task/view/anchor/fold/seed, epoch, selection
                    criterion and score, thresholds (A, B), params, code hashes}; rebuild with hp_model.build(arm, cfg,
                    vocab, T) (A, B) or sens_model.build_fc(arm, a, D, T, cfg) (C), then load_state_dict
  fits/<name>.npz   C only: assessment forecasts and climatology
  fits/<name>.json  metadata + assessment predictions (+ A, B: selection predictions and thresholds)
CPU only, 2 threads per fit; development folds only.

    python -B -W ignore sens_run.py --jobs 40
    python -B -W ignore sens_run.py --status
    python -B -W ignore sens_run.py --smoke --fits-dir <scratch>   # seed 17, all folds, 1 epoch (evaluator dry run)
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import sens_model as SM
CHOSEN_PATH = os.environ.get('HP01_CHOSEN', str(SM.ROOT / 'experiments/17_hparam_tuning/report/chosen.json'))   # override: tests only
CHOSEN = json.load(open(CHOSEN_PATH))
TUNED = {arm: CHOSEN[arm]['chosen']['cfg'] for arm in ('rgcn', 'nodes', 'pooled', 'tabular')}
FC_CFG = {'rgcn_notab': 'rgcn', 'rgcn': 'rgcn', 'pooled_notab': 'pooled', 'pooled': 'pooled', 'tabular': 'tabular'}
FOLDS, SEEDS = [1, 2, 3], [17, 29, 43, 59, 71]
CODE = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:8] for p in (HERE / 'sens_model.py', Path(SM.HM.__file__), Path(SM.FR.__file__))}
_D = {}


def data(view):
    if view not in _D: _D[view] = SM.HM.load_data(view)
    return _D[view]


def name(j):
    part, x, arm, tag, f, s = j; return f'{part}_{x}_{arm}_{tag}_f{f}_s{s}'


def run_one(j, out, max_epochs):
    import numpy as np
    part, x, arm, tag, f, s = j; nm = name(j)
    if os.path.exists(f'{out}/{nm}.json'): return nm
    import torch
    if part in ('reg', 'cls'):
        cfg = {} if tag == 'default' else TUNED[arm]; T, D = data(x)
        r, state = SM.fit(T, D, arm, cfg, f, s, task=part, view=x, max_epochs=max_epochs, return_state=True)
    else:
        cfg = {} if tag == 'default' else TUNED[FC_CFG[arm]]; T, D = data('D')
        r, pred, clim, state = SM.fit_fc(T, D, arm, int(x), f, s, cfg, max_epochs=max_epochs, return_state=True)
        np.savez_compressed(f'{out}/{nm}.writing.npz', pred=pred, clim=clim); os.replace(f'{out}/{nm}.writing.npz', f'{out}/{nm}.npz')
    r['tag'] = tag; r['code'] = CODE
    crit = 'selection_rmse' if 'selection_rmse' in r else 'selection_logloss'
    ckpt = dict(state_dict=state, name=nm, part=part, tag=tag, arm=arm, task=r.get('task', 'forecast'), view=r.get('view', 'D'),
                anchor=r.get('anchor'), fold=f, seed=s, cfg=r['cfg'], epoch=r['epoch'], epochs_run=r['epochs_run'],
                selection_criterion=r['selection_criterion'], selection_metric=crit, selection_score=r[crit],
                thresholds=r.get('thresholds'), params=r['params'], code=CODE)
    torch.save(ckpt, f'{out}/{nm}.pt.writing'); os.replace(f'{out}/{nm}.pt.writing', f'{out}/{nm}.pt')
    json.dump(r, open(f'{out}/{nm}.json.writing', 'w')); os.replace(f'{out}/{nm}.json.writing', f'{out}/{nm}.json')
    print(f'[done {time.strftime("%H:%M:%S")}] {nm}: epoch {r["epoch"]}/{r["epochs_run"]}, {r["seconds"]:.0f} s', flush=True)
    return nm


def jobs():
    AT = [(a, t) for a in ('nodes', 'pooled', 'tabular') for t in ('default', 'tuned')] + [('rgcn', 'tuned')]   # rgcn default = GN01 fits
    J = [('reg', 'DM', a, t, f, s) for a, t in AT for f in FOLDS for s in SEEDS]
    J += [('cls', v, a, t, f, s) for v in ('D', 'DM') for a, t in AT for f in FOLDS for s in SEEDS]
    J += [('fc', str(an), a, 'tuned', f, s) for an in (0, 7) for a in FC_CFG for f in FOLDS for s in SEEDS]
    cost = lambda j: {'rgcn': 24, 'rgcn_notab': 24, 'nodes': 8, 'pooled': 2, 'pooled_notab': 2}.get(j[2], 1) * (2 if j[1] == 'DM' else 1) * (3 if j[3] == 'tuned' and j[2] == 'nodes' else 1)
    return sorted(J, key=lambda j: -cost(j))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=40); ap.add_argument('--fits-dir', default=None)
    ap.add_argument('--status', action='store_true'); ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args(); out = a.fits_dir or str(HERE / 'fits'); J = jobs(); max_epochs = 100
    if a.smoke:                                                                   # seed 17, every fold, 1 epoch
        J, max_epochs = [j for j in J if j[5] == 17], 1
    done = [j for j in J if os.path.exists(f'{out}/{name(j)}.json')]
    print(f'HP02: {len(J)} fits requested; {len(done)} done; {len(J) - len(done)} to run; output {out}', flush=True)
    print(f'settings from {CHOSEN_PATH}: ' + '; '.join(f"{k} {CHOSEN[k]['chosen']['tag']}" for k in TUNED), flush=True)
    if a.status: sys.exit()
    os.makedirs(out, exist_ok=True)
    from joblib import Parallel, delayed
    Parallel(n_jobs=a.jobs)(delayed(run_one)(j, out, max_epochs) for j in J)
    print('all requested fits finished', flush=True)
