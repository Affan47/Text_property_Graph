"""HP01 driver (design: REPORT.md section 2). Day-60 regression, view D (v5ad graphs), arms rgcn / nodes / pooled / tabular.

  search   Optuna TPE, 60 trials per arm (complete + pruned), seed 17, folds 1-2, objective = mean selection RMSE.
           The default (GN01) configuration is enqueued as each arm's first trial. Median pruning after 10 epochs.
           Parallel worker processes share one journal file per arm (studies/<arm>.log). Resumable: trials left
           RUNNING by a dead worker are marked FAIL and redone.
  rerun    top 3 complete trials per arm x seeds 29, 43, 59 x folds 1-2 (selection only) -> chosen = lowest mean
           selection RMSE -> report/chosen.json.
  final    default and chosen configuration per arm x folds 1-3 x seeds 17, 29, 43, 59, 71, assessment predicted at the
           best epoch -> fits_final/<name>.json + <name>.pt (the best checkpoint: state_dict, cfg, criterion and score,
           selection-role 'high' cut-offs, code hashes; rebuild with hp_model.build(arm, cfg, vocab, T)). Then run
           hp_evaluate.py.
  all      search, rerun, final in sequence.

Assessment roles are not read before `final`. Official validation/test never read. CPU only, 2 threads per fit.

    python -B -W ignore hp_run.py all                     # full run (resumable; rerun the same command)
    python -B -W ignore hp_run.py status
    python -B -W ignore hp_run.py all --smoke             # 2 trials x 1 epoch per arm, into the scratch dir
"""
import argparse, hashlib, json, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import hp_model as HM
CODE = {Path(HM.__file__).name: hashlib.sha256(Path(HM.__file__).read_bytes()).hexdigest()[:8]}

WORKERS = {'rgcn': 16, 'nodes': 8, 'pooled': 4, 'tabular': 4}
TRIALS, TOPK = 60, 3
SEARCH_SEED, RERUN_SEEDS, FINAL_SEEDS = 17, [29, 43, 59], [17, 29, 43, 59, 71]
_TD = {}


def space(trial, arm):
    c = dict(width=trial.suggest_categorical('width', [32, 64, 128]),
             dropout=trial.suggest_categorical('dropout', [0.0, 0.1, 0.2, 0.3, 0.5]),
             batch=trial.suggest_categorical('batch', [8, 16, 32, 64]),
             lr=trial.suggest_float('lr', 1e-4, 3e-3, log=True), wd=trial.suggest_float('wd', 1e-6, 1e-2, log=True),
             schedule=trial.suggest_categorical('schedule', ['constant', 'cosine', 'plateau']),
             clip=trial.suggest_categorical('clip', [0.0, 0.5, 1.0, 5.0]),
             loss=trial.suggest_categorical('loss', ['mse', 'huber', 'logit_mse']))
    if c['loss'] == 'huber': c['delta'] = trial.suggest_float('delta', 0.005, 0.1, log=True)
    if arm == 'rgcn':
        c.update(layers=trial.suggest_categorical('layers', [1, 2, 3, 4]), bases=trial.suggest_categorical('bases', [2, 4, 8]))
    if arm in ('rgcn', 'nodes'):
        c.update(readout=trial.suggest_categorical('readout', ['attn', 'mean', 'sum', 'meanmax']), jk=trial.suggest_categorical('jk', [True, False]))
    return c


def default_params(arm):
    d = HM.DEFAULT; p = {k: d[k] for k in ('width', 'dropout', 'batch', 'lr', 'wd', 'schedule', 'clip', 'loss')}
    if arm == 'rgcn': p.update(layers=d['layers'], bases=d['bases'])
    if arm in ('rgcn', 'nodes'): p.update(readout=d['readout'], jk=d['jk'])
    return p


def storage(out, arm):
    import optuna
    from optuna.storages.journal import JournalFileBackend
    return optuna.storages.JournalStorage(JournalFileBackend(str(Path(out) / 'studies' / f'{arm}.log')))


def study(out, arm, wid=0):
    import optuna
    sampler = optuna.samplers.TPESampler(seed=1000 + 37 * wid, n_startup_trials=20, multivariate=True, group=True, constant_liar=True)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=10)
    return optuna.create_study(study_name=f'hp01_{arm}', storage=storage(out, arm), direction='minimize', sampler=sampler,
                               pruner=pruner, load_if_exists=True)


def counted(st, running=False):
    import optuna
    S = optuna.trial.TrialState; ok = (S.COMPLETE, S.PRUNED) + ((S.RUNNING,) if running else ())
    return sum(t.state in ok for t in st.get_trials(deepcopy=False))


def worker(out, arm, wid, trials, max_epochs):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    T, D = HM.load_data('D'); st = study(out, arm, wid)

    def objective(trial):
        cfg = space(trial, arm); best = {}

        def rep(fold):
            def r(epoch, b):
                best[fold] = b; step = epoch + (0 if fold == 1 else 100)
                val = b if fold == 1 else (best[1] + b) / 2
                trial.report(val, step)
                if trial.should_prune(): raise optuna.TrialPruned()
            return r
        info = {}
        for fold in (1, 2):
            r, _ = HM.fit(T, D, arm, cfg, fold, SEARCH_SEED, max_epochs=max_epochs, report=rep(fold))
            info[f'f{fold}'] = dict(rmse=r['selection_rmse'], epoch=r['epoch'], epochs_run=r['epochs_run'], seconds=r['seconds'])
            trial.set_user_attr(f'f{fold}', info[f'f{fold}']); trial.set_user_attr('params', r['params'])
        return (info['f1']['rmse'] + info['f2']['rmse']) / 2

    while counted(st, running=True) < trials:                                      # trials running elsewhere count too
        st.optimize(objective, n_trials=1, catch=(RuntimeError, ValueError, FloatingPointError))
        print(f'[{time.strftime("%H:%M:%S")}] {arm} w{wid}: {counted(st)}/{trials} counted', flush=True)


def run_search(out, trials, max_epochs, arms):
    import optuna
    procs = []
    for arm in arms:
        st = study(out, arm)
        for t in st.get_trials(deepcopy=False):                                    # resume: dead workers' trials
            if t.state == optuna.trial.TrialState.RUNNING:
                st._storage.set_trial_state_values(t._trial_id, optuna.trial.TrialState.FAIL)
        if not st.get_trials(deepcopy=False): st.enqueue_trial(default_params(arm), user_attrs={'default': True})
        left = trials - counted(st)
        print(f'{arm}: {counted(st)}/{trials} trials counted, {left} to run', flush=True)
        for w in range(min(WORKERS[arm], max(left, 0))):
            procs.append(subprocess.Popen([sys.executable, '-B', '-W', 'ignore', __file__, 'worker', '--arm', arm, '--wid', str(w),
                                           '--out', out, '--trials', str(trials), '--max-epochs', str(max_epochs)]))
    bad = [p.wait() for p in procs]
    if any(bad): print(f'warning: {sum(1 for b in bad if b)} worker(s) exited with an error', flush=True)


def top_trials(out, arm, k):
    import optuna
    done = [t for t in study(out, arm).get_trials(deepcopy=False) if t.state == optuna.trial.TrialState.COMPLETE]
    return sorted(done, key=lambda t: t.value)[:k]


def _fit_job(out, arm, tag, cfg, fold, seed, max_epochs, final):
    import torch
    sub = 'fits_final' if final else 'fits_rerun'; name = f'{arm}_{tag}_f{fold}_s{seed}'; path = Path(out) / sub / f'{name}.json'
    if path.exists(): return name
    if 'TD' not in _TD: _TD['TD'] = HM.load_data('D')
    T, D = _TD['TD']
    r, state = HM.fit(T, D, arm, cfg, fold, seed, max_epochs=max_epochs, predict_assessment=final, keep_state=final)
    r['tag'] = tag
    if final:                                                       # best checkpoint: weights + settings + criterion + cut-offs
        ckpt = dict(state_dict=state, name=name, arm=arm, tag=tag, task='reg', view='D', fold=fold, seed=seed, cfg=r['cfg'],
                    epoch=r['epoch'], epochs_run=r['epochs_run'], selection_criterion=r['selection_criterion'],
                    selection_metric='selection_rmse', selection_score=r['selection_rmse'], thresholds=r['thresholds'],
                    params=r['params'], code=CODE)
        r['code'] = CODE
        torch.save(ckpt, f'{path}.pt.writing'); os.replace(f'{path}.pt.writing', str(path)[:-5] + '.pt')
    json.dump(r, open(f'{path}.writing', 'w')); os.replace(f'{path}.writing', path)
    print(f'[done {time.strftime("%H:%M:%S")}] {sub}/{name}: epoch {r["epoch"]}/{r["epochs_run"]}, {r["seconds"]:.0f} s, '
          f'selection RMSE {r["selection_rmse"]:.5f}', flush=True)
    return name


def run_rerun(out, jobs, max_epochs, arms):
    from joblib import Parallel, delayed
    os.makedirs(Path(out) / 'fits_rerun', exist_ok=True)
    plan = {arm: [(f't{t.number}', dict(t.params)) for t in top_trials(out, arm, TOPK)] for arm in arms}
    work = [(arm, tag, cfg, f, s) for arm in arms for tag, cfg in plan[arm] for f in (1, 2) for s in RERUN_SEEDS]
    work.sort(key=lambda j: -{'rgcn': 6, 'nodes': 2}.get(j[0], 1))
    Parallel(n_jobs=jobs)(delayed(_fit_job)(out, *w, max_epochs, False) for w in work)
    chosen = {}
    for arm in arms:
        rows = []
        for tag, cfg in plan[arm]:
            v = [json.load(open(Path(out) / 'fits_rerun' / f'{arm}_{tag}_f{f}_s{s}.json'))['selection_rmse'] for f in (1, 2) for s in RERUN_SEEDS]
            rows.append(dict(tag=tag, cfg=cfg, mean_selection_rmse=sum(v) / len(v), runs=v))
        rows.sort(key=lambda r: r['mean_selection_rmse']); chosen[arm] = dict(chosen=rows[0], candidates=rows)
    os.makedirs(Path(out) / 'report', exist_ok=True)
    json.dump(chosen, open(Path(out) / 'report' / 'chosen.json', 'w'), indent=1)
    for arm in arms: print(f'{arm}: chosen {chosen[arm]["chosen"]["tag"]} {chosen[arm]["chosen"]["cfg"]}', flush=True)


def run_final(out, jobs, max_epochs, arms):
    from joblib import Parallel, delayed
    os.makedirs(Path(out) / 'fits_final', exist_ok=True)
    chosen = json.load(open(Path(out) / 'report' / 'chosen.json'))
    work = []
    for arm in arms:
        for tag, cfg in (('default', default_params(arm)), ('tuned', chosen[arm]['chosen']['cfg'])):
            work += [(arm, tag, cfg, f, s) for f in (1, 2, 3) for s in FINAL_SEEDS]
    work.sort(key=lambda j: -{'rgcn': 6, 'nodes': 2}.get(j[0], 1))
    Parallel(n_jobs=jobs)(delayed(_fit_job)(out, *w, max_epochs, True) for w in work)


def status(out, trials, arms):
    import optuna
    for arm in arms:
        p = Path(out) / 'studies' / f'{arm}.log'
        if not p.exists(): print(f'{arm}: search not started'); continue
        ts = study(out, arm).get_trials(deepcopy=False); S = optuna.trial.TrialState
        c = {s.name: sum(t.state == s for t in ts) for s in (S.COMPLETE, S.PRUNED, S.RUNNING, S.FAIL, S.WAITING)}
        best = min((t.value for t in ts if t.state == S.COMPLETE), default=None)
        dflt = [t.value for t in ts if t.user_attrs.get('default') and t.state == S.COMPLETE]
        print(f'{arm}: {c} of {trials}; best {best}; default {dflt[0] if dflt else None}')
    for sub in ('fits_rerun', 'fits_final'):
        d = Path(out) / sub; print(f'{sub}: {len(list(d.glob("*.json"))) if d.exists() else 0} fits')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['all', 'search', 'rerun', 'final', 'status', 'worker'])
    ap.add_argument('--arm'); ap.add_argument('--wid', type=int, default=0); ap.add_argument('--arms', nargs='*', default=list(HM.ARMS))
    ap.add_argument('--out', default=None); ap.add_argument('--trials', type=int, default=TRIALS); ap.add_argument('--max-epochs', type=int, default=100)
    ap.add_argument('--jobs', type=int, default=40); ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    if a.smoke:
        a.out = a.out or '/tmp/hp01_smoke'; a.trials, a.max_epochs = 2, 1
        WORKERS.update({k: 1 for k in WORKERS}); FINAL_SEEDS[:] = [17]; RERUN_SEEDS[:] = [29]; TOPK = 1
    out = a.out or str(HERE)
    os.makedirs(Path(out) / 'studies', exist_ok=True)
    if a.cmd == 'worker': worker(out, a.arm, a.wid, a.trials, a.max_epochs); sys.exit()
    if a.cmd == 'status': status(out, a.trials, a.arms); sys.exit()
    print(f'HP01 {a.cmd} {time.strftime("%Y-%m-%d %H:%M:%S")}; output {out}; arms {a.arms}', flush=True)
    if a.cmd in ('all', 'search'): run_search(out, a.trials, a.max_epochs, a.arms)
    if a.cmd in ('all', 'rerun'): run_rerun(out, a.jobs, a.max_epochs, a.arms)
    if a.cmd in ('all', 'final'): run_final(out, a.jobs, a.max_epochs, a.arms)
    print(f'HP01 {a.cmd} finished {time.strftime("%Y-%m-%d %H:%M:%S")}', flush=True)
