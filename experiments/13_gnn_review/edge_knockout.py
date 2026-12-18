"""GR01: does message passing matter in the trained FC01 graph models? (Reddit FC01 Run 1, development folds only.)

Each saved FC01 tpg_D / tpg_DM checkpoint (3 folds x 5 seeds) is loaded into TF01's `orig` network (same architecture,
49,921 parameters; key names mapped one to one). Step 1 checks the port: its assessment predictions must equal the
saved FC01 predictions. Step 2 reruns the same trained weights with the edges removed at inference (each layer then
sees an all-zero aggregate). If predictions barely move, the trained model makes little use of message passing.
Inputs: TF01 packed production arrays (same loaders as FC01) and the FC01 fold files. Official validation/test never read.
"""
import json, os, sys
import numpy as np, torch
from sklearn.metrics import roc_auc_score, average_precision_score

R = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, f'{R}/experiments/06_tpg_fixed')
import train as T
FITS = f'{R}/EPSS_TPG/05_results/08_fresh_studies/27_final_comparison_v1/01_reddit/runs/run1/fits'
torch.set_num_threads(8)


def port(sd):
    m = {'structured.': 'struct.', 'head.': 'head.', 'node_project.': 'node.', 'subtype_project.': 'subp.'}
    out = {}
    for k, v in sd.items():
        if k == '_extra_state': continue
        n = k
        for a, b in m.items():
            if k.startswith(a): n = b + k[len(a):]
        if k.startswith('layers.'):
            n = (k.replace('edge_embed', 'etype').replace('edge_semantics', 'esem').replace('msg_mlp.3', 'msg.2')
                  .replace('msg_mlp.0', 'msg.0').replace('update_mlp.0', 'upd.0'))
        out[n] = v
    return out


def predict(net, D, ids, S, M, knockout):
    out = []
    with torch.no_grad():
        for i in range(0, len(ids), 64):
            b = D.batch(ids[i:i + 64], 'orig')
            if knockout: b['ei'] = b['ei'][:, :0]; b['et'] = b['et'][:0]; b['f88'] = b['f88'][:0]
            out.append(net(b, S[i:i + 64], M[i:i + 64]).numpy())
    return np.concatenate(out).astype(float)


rows = []
for view in ('D', 'DM'):
    D = T.Data(view)
    for fold in (1, 2, 3):
        ids = json.load(open(f'{T.PREP}/fold_{fold}/ids.json'))['assessment']
        y = np.asarray(json.load(open(f'{T.PREP}/fold_{fold}/labels.json'))['assessment'], float); hi = (y >= .1).astype(int)
        z = np.load(f'{T.PREP}/fold_{fold}/predictors.npz')
        S = torch.tensor(z['assessment_structured'], dtype=torch.float32); M = torch.tensor(z[f'assessment_{view}_mask'], dtype=torch.float32)
        for seed in (17, 29, 43, 59, 71):
            d = f'{FITS}/fold_{fold}/tpg_{view}/seed_{seed}'
            ck = torch.load(f'{d}/best_checkpoint.pt', map_location='cpu', weights_only=False)
            net = T.build('orig', None); missing = net.load_state_dict(port(ck['model']), strict=True); net.eval()
            import csv
            saved = {r['cve']: float(r['prediction']) for r in csv.DictReader(open(f'{d}/predictions.csv')) if r['role'] == 'assessment'}
            ref = np.array([saved[c] for c in ids])
            full = predict(net, D, ids, S, M, False); ko = predict(net, D, ids, S, M, True)
            r = dict(view=view, fold=fold, seed=seed, port_max_abs_diff=float(np.abs(full - ref).max()),
                     ko_mean_abs_change=float(np.abs(ko - full).mean()), pred_sd=float(full.std()),
                     ko_spearman=float(np.corrcoef(np.argsort(np.argsort(full)), np.argsort(np.argsort(ko)))[0, 1]),
                     rmse_full=float(np.sqrt(np.mean((full - y) ** 2))), rmse_ko=float(np.sqrt(np.mean((ko - y) ** 2))),
                     auroc_full=float(roc_auc_score(hi, full)), auroc_ko=float(roc_auc_score(hi, ko)),
                     ap_full=float(average_precision_score(hi, full)), ap_ko=float(average_precision_score(hi, ko)))
            rows.append(r); print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
json.dump(rows, open(f'{R}/experiments/13_gnn_review/edge_knockout.json', 'w'), indent=1)
import pandas as pd
P = pd.DataFrame(rows)
print(P.groupby('view')[['port_max_abs_diff', 'ko_mean_abs_change', 'pred_sd', 'ko_spearman', 'rmse_full', 'rmse_ko', 'auroc_full', 'auroc_ko', 'ap_full', 'ap_ko']].mean().round(5).T)
