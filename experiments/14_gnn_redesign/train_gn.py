"""GN01 launcher. Stage A (screening): rebuilt v5ad graphs, views D and DM, folds 1-2, seeds 17, 29, 43, arms
pooled, orig (FC01 model), nodes (edge-free), mpnn_mean, rgcn, attn, sage = 84 fits. Each fit: one JSON (assessment
predictions + inference knockouts by edge family) and the best weights (.pt) in --fits-dir; rerun to resume; the
slowest fits start first. CPU only, 2 threads per fit. Development folds only; official validation/test never read.

    python -B -W ignore train_gn.py --stage A --jobs 36
    python -B -W ignore train_gn.py --stage A --status
    python -B -W ignore train_gn.py --stage A --smoke           # 1 epoch per arm, fold 1, seed 17, into the scratch dir

Stage B (confirmation; design fixed in REPORT.md before it runs): the stage A winner (read from report/stageA.json),
its _shuffled control, nodes, pooled and orig; v5ad and v3 graphs, D and DM, folds 1-3, seeds 17, 29, 43, 59, 71 =
300 fits. Stage A fits with identical settings (v5ad, folds 1-2, seeds 17/29/43) are hard-linked into fits_B, not refitted.

    python -B -W ignore train_gn.py --stage B --jobs 36
    python -B -W ignore train_gn.py --stage B --status

Stage T2 (REPORT section 3c): rgcn, nodes, pooled with a BCE head on 1[Day-60 EPSS >= 0.1]; v5ad D/DM; folds 1-3 x 5 seeds = 90 fits.

    python -B -W ignore train_gn.py --stage T2 --jobs 40

Stages F / F2 (REPORT section 3d): fusion baselines tabular (text zeroed), pooled_notab and rgcn_notab (tabular zeroed);
v5ad D/DM; folds 1-3 x 5 seeds = 90 fits each; F = regression (T1), F2 = BCE classification (T2).

    python -B -W ignore train_gn.py --stage F --jobs 40 && python -B -W ignore train_gn.py --stage F2 --jobs 40
"""
import argparse, json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'experiments/06_tpg_fixed')); sys.path.insert(0, str(HERE))
PREP = str(ROOT / 'EPSS_TPG/05_results/08_fresh_studies/13_within_version_pooled_v1/01_reddit/v2/full/prepared/main')
DATA = {'v5': ROOT / 'experiments/12_full_rebuild/data', 'v3': ROOT / 'experiments/06_tpg_fixed/data'}
STAGES = {'A': dict(graphs=['v5'], views=['D', 'DM'], folds=[1, 2], seeds=[17, 29, 43],
                    arms=['pooled', 'orig', 'nodes', 'mpnn_mean', 'rgcn', 'attn', 'sage']),
          'B': dict(graphs=['v5', 'v3'], views=['D', 'DM'], folds=[1, 2, 3], seeds=[17, 29, 43, 59, 71],
                    arms=['WIN', 'WIN_shuffled', 'nodes', 'pooled', 'orig']),
          'T2': dict(graphs=['v5'], views=['D', 'DM'], folds=[1, 2, 3], seeds=[17, 29, 43, 59, 71],
                     arms=['WIN', 'nodes', 'pooled'], task='cls'),
          'F': dict(graphs=['v5'], views=['D', 'DM'], folds=[1, 2, 3], seeds=[17, 29, 43, 59, 71],
                    arms=['tabular', 'pooled_notab', 'WIN_notab'], task='reg'),
          'F2': dict(graphs=['v5'], views=['D', 'DM'], folds=[1, 2, 3], seeds=[17, 29, 43, 59, 71],
                     arms=['tabular', 'pooled_notab', 'WIN_notab'], task='cls')}
COST = {'mpnn_mean': 6, 'attn': 6, 'rgcn': 5, 'sage': 4, 'orig': 4, 'nodes': 2, 'pooled': 1}
cost = lambda arm: COST.get(arm.replace('_shuffled', '').replace('_notab', ''), 1) + (1 if arm.endswith('_shuffled') else 0)
_D = {}


def run_one(graphs, view, arm, fold, seed, out, max_epochs, task='reg'):
    import torch
    import train as T, gnn as G
    T.PREP = PREP
    name = f'{graphs}_{view}_{arm}_f{fold}_s{seed}'
    if os.path.exists(f'{out}/{name}.json'): return name
    if (graphs, view) not in _D: _D[(graphs, view)] = G.make_data(T, str(DATA[graphs]), str(HERE / f'topics/{graphs}'))(view)
    r, state = G.fit(T, _D[(graphs, view)], view, arm, fold, seed, max_epochs=max_epochs, task=task)
    r.update(graphs=graphs)
    torch.save(state, f'{out}/{name}.pt.writing'); os.replace(f'{out}/{name}.pt.writing', f'{out}/{name}.pt')
    json.dump(r, open(f'{out}/{name}.json.writing', 'w')); os.replace(f'{out}/{name}.json.writing', f'{out}/{name}.json')
    print(f'[done {time.strftime("%H:%M:%S")}] {name}: epoch {r["epoch"]}/{r["epochs_run"]}, {r["seconds"]:.0f} s, {r["params"]:,} parameters', flush=True)
    return name


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='A', choices=list(STAGES)); ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--fits-dir', default=None); ap.add_argument('--status', action='store_true'); ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args(); S = dict(STAGES[a.stage])
    out = a.fits_dir or str(HERE / f'fits_{a.stage}')
    if a.stage in ('B', 'T2', 'F', 'F2'):                 # winner from the pre-registered stage A rule, never chosen by hand
        win = json.load(open(HERE / 'report/stageA.json'))['winner']
        S['arms'] = [r.replace('WIN', win) for r in S['arms']]; print(f'stage A winner: {win}', flush=True)
    jobs = [(g, v, r, f, s) for g in S['graphs'] for v in S['views'] for r in S['arms'] for f in S['folds'] for s in S['seeds']]
    max_epochs = 100
    if a.smoke:
        jobs = [(g, v, r, 1, 17) for g in S['graphs'] for v in S['views'] for r in S['arms']]; max_epochs = 1
        out = a.fits_dir or '/tmp/gn01_smoke'
    jobs.sort(key=lambda j: -(cost(j[2]) * (2.5 if j[1] == 'DM' else 1) * j[3]))
    for g in {j[0] for j in jobs}:
        for v in S['views']:
            assert (DATA[g] / v / 'index.json').exists(), f'missing packed data {DATA[g] / v}'
            assert (HERE / f'topics/{g}_{v}_vec.npy').exists(), f'missing topic overlay {g}_{v}'
    if a.status:
        name = lambda j: f'{j[0]}_{j[1]}_{j[2]}_f{j[3]}_s{j[4]}.json'
        done = [j for j in jobs if os.path.exists(f'{out}/{name(j)}')]
        reuse = [j for j in jobs if a.stage == 'B' and j not in done and (HERE / f'fits_A/{name(j)}').exists()]
        print(f'stage {a.stage}: {len(jobs)} fits requested; {len(done)} done; {len(reuse)} reusable from stage A; '
              f'{len(jobs) - len(done) - len(reuse)} to fit; output {out}'); sys.exit()
    os.makedirs(out, exist_ok=True)
    if a.stage == 'B' and not a.smoke:                    # reuse identical stage A fits (same graphs, arm, fold, seed, code)
        linked = 0
        for j in jobs:
            n = f'{j[0]}_{j[1]}_{j[2]}_f{j[3]}_s{j[4]}'
            for ext in ('.pt', '.json'):                  # .pt first: a .json marks the fit as done
                src, dst = HERE / f'fits_A/{n}{ext}', Path(out) / f'{n}{ext}'
                if src.exists() and not dst.exists(): os.link(src, dst); linked += ext == '.json'
        print(f'linked {linked} stage A fits', flush=True)
    done = [j for j in jobs if os.path.exists(f'{out}/{j[0]}_{j[1]}_{j[2]}_f{j[3]}_s{j[4]}.json')]
    print(f'stage {a.stage}: {len(jobs)} fits requested; {len(done)} done; {len(jobs) - len(done)} to run; output {out}', flush=True)
    from joblib import Parallel, delayed
    Parallel(n_jobs=a.jobs)(delayed(run_one)(*j, out, max_epochs, S.get('task', 'reg')) for j in jobs)
    print('all requested fits finished', flush=True)
