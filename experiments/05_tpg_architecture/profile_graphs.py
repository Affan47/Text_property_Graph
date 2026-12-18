"""TA01: empirical profile of the production TPG graphs (combined v3 caches), read-only.

For each collection and view (D, DM, DMU), every train/validation graph object is read (structure.npz only, no embeddings):
node-type, edge-type and entity-subtype counts, sizes, degrees, documents, cross-document edges, target-CVE flag,
edge-feature flag usage. Then graph-only features are compared with Day-60 EPSS >= 0.1 (train+validation only;
the caches contain no test graphs). Writes report/graph_profile.md and cache/graph_features.pkl in this folder.
"""
import json, os, gzip
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__)); os.makedirs(f'{HERE}/report', exist_ok=True); os.makedirs(f'{HERE}/cache', exist_ok=True)
W = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'EPSS_TPG/01_tpg/05_workspace'))
CACHES = {'reddit': f'{W}/01_reddit/01_combined_securebert2_v3/full', 'multisource': f'{W}/02_previous_multisource/01_combined_securebert2_v3/full'}
VIEWS = {'D': '01_D', 'DM': '04_DM', 'DMU': '06_DMU'}
LABELS = {'reddit': os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'EPSS_TPG/04_data/03_reddit_collection/04_combined_text_inputs_v1/01_development/labels.json')),
          'multisource': os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'EPSS_TPG/04_data/01_records_and_graphs/primary_day60_v1/full/labels.json'))}


def meta(path):
    z = np.load(path, allow_pickle=False); m = z['metadata.json']
    return json.loads(m.decode() if isinstance(m, bytes) else m.tobytes().decode())


def one(path):
    z = np.load(path, allow_pickle=False)
    nt = z['t_node_type']; et = z['t_edge_type']; ei = z['t_edge_index']; st = z['t_subtype']; di = z['t_document_index']
    ptr = z['edge_ptr']; col = z['edge_col']
    n, m = len(nt), len(et)
    src_doc, dst_doc = di[ei[0]], di[ei[1]] if m else (np.array([]), np.array([]))
    cross = int(((src_doc >= 0) & (dst_doc >= 0) & (src_doc != dst_doc)).sum()) if m else 0
    deg = np.bincount(np.concatenate([ei[0], ei[1]]), minlength=n) if m else np.zeros(n)
    flags = np.bincount(col[(col >= 64) & (col < 72)] - 64, minlength=8) if len(col) else np.zeros(8, int)
    return dict(nodes=n, edges=m, docs=int(len(set(di[di >= 0].tolist()))), cross_doc_edges=cross, isolated=int((deg == 0).sum()),
                max_degree=int(deg.max()) if n else 0, tokens=int(z['t_token_mask'].sum()), target_cve_nodes=int(z['t_target_cve'].sum()),
                **{f'nt_{i}': int(c) for i, c in enumerate(np.bincount(nt, minlength=13))},
                **{f'et_{i}': int(c) for i, c in enumerate(np.bincount(et, minlength=23))},
                **{f'st_{i}': int(c) for i, c in enumerate(np.bincount(st, minlength=32))},
                **{f'flag_{i}': int(c) for i, c in enumerate(flags)}, edges_with_features=int((np.diff(ptr) > 0).sum()))


def labels(coll):
    raw = json.load(open(LABELS[coll]))
    if isinstance(raw, list): return {r['cve']: (r['split'], r['value']) for r in raw}
    return {c: (None, r['target']) for c, r in raw.items()}


def main():
    rows = []; vocab = None
    for coll, root in CACHES.items():
        lab = labels(coll)
        for view, folder in VIEWS.items():
            idx = json.load(open(f'{root}/variants/{folder}/index.json'))
            items = [(c, v['object_key'], v['split']) for c, v in idx.items()]
            if vocab is None: vocab = meta(f'{root}/objects/{items[0][1]}/structure.npz')
            keys = sorted({k for _, k, _ in items})
            with ProcessPoolExecutor(32) as ex:
                feats = dict(zip(keys, ex.map(one, [f'{root}/objects/{k}/structure.npz' for k in keys], chunksize=64)))
            for c, k, split in items:
                y = lab.get(c, (None, None))[1]
                rows.append(dict(collection=coll, view=view, cve=c, split=split, object=k, y=y, **feats[k]))
            print(coll, view, 'graphs', len(items), 'unique objects', len(keys), flush=True)
    df = pd.DataFrame(rows); df.to_pickle(f'{HERE}/cache/graph_features.pkl')
    json.dump(vocab, open(f'{HERE}/cache/vocabulary.json', 'w'), indent=1)
    NT = {v: k for k, v in vocab['vocabulary']['node_types'].items()}; ET = {v: k for k, v in vocab['vocabulary']['edge_types'].items()}
    SU = {v: k for k, v in vocab['subtype_vocabulary'].items()}; FL = {v - 64: k for k, v in vocab['edge_feature_schema']['named_flags'].items()}
    out = ['# TA01 graph profile (combined v3 caches, train and validation graphs)', '']
    g = df.groupby(['collection', 'view'])
    t = g.agg(graphs=('cve', 'size'), nodes_median=('nodes', 'median'), nodes_p90=('nodes', lambda s: s.quantile(.9)), nodes_max=('nodes', 'max'),
              edges_median=('edges', 'median'), docs_median=('docs', 'median'), tokens_median=('tokens', 'median'),
              cross_doc_edges_mean=('cross_doc_edges', 'mean'), isolated_mean=('isolated', 'mean'), target_flag_pct=('target_cve_nodes', lambda s: 100 * (s > 0).mean())).reset_index()
    out += ['## Size and structure', '', t.to_markdown(index=False, floatfmt='.4g'), '']
    for kind, prefix, names in (('Node types', 'nt_', NT), ('Edge types', 'et_', ET), ('Entity subtypes (nodes)', 'st_', SU), ('Edge-feature flags (edges carrying the flag)', 'flag_', FL)):
        tab = []
        for (coll, view), x in g:
            tot = sum(x[f'{prefix}{i}'].sum() for i in names)
            for i, nm in sorted(names.items()):
                c = x[f'{prefix}{i}']
                tab.append({'collection': coll, 'view': view, 'type': nm, 'share of all %': 100 * c.sum() / tot if tot else 0,
                            'graphs with it %': 100 * (c > 0).mean(), 'mean per graph': c.mean()})
        T = pd.DataFrame(tab).pivot_table(index='type', columns=['collection', 'view'], values=['graphs with it %'], aggfunc='first').round(1)
        T.columns = [f'{a} {b}' for _, a, b in T.columns]
        S = pd.DataFrame(tab).pivot_table(index='type', columns=['collection', 'view'], values=['share of all %'], aggfunc='first').round(2)
        S.columns = [f'{a} {b}' for _, a, b in S.columns]
        out += [f'## {kind}: share of all occurrences (%)', '', S.reset_index().to_markdown(index=False), '',
                f'## {kind}: graphs containing it (%)', '', T.reset_index().to_markdown(index=False), '']
    sec = [i for i, nm in ET.items() if nm.startswith('SEC_')]
    df['sec_edges'] = df[[f'et_{i}' for i in sec]].sum(1)
    ent = [i for i, nm in SU.items() if nm not in ('NOT_ENTITY', 'MISSING', 'UNKNOWN')]
    df['entities'] = df[[f'st_{i}' for i in ent]].sum(1)
    res = []
    for (coll, view), x in df[df.y.notna()].groupby(['collection', 'view']):
        y = (x.y >= .1).astype(int)
        if y.nunique() < 2: continue
        for name, s in [('nodes', x.nodes), ('tokens', x.tokens), ('documents', x.docs), ('security edges', x.sec_edges),
                        ('security edges per 100 tokens', 100 * x.sec_edges / x.tokens.clip(lower=1)), ('entities', x.entities)] + \
                       [(f'{ET[i]} count', x[f'et_{i}']) for i in sec] + [(f'{SU[i]} count', x[f'st_{i}']) for i in ent if SU[i] in ('CVE_ID', 'CWE_ID', 'SOFTWARE', 'VERSION', 'VULN_TYPE', 'IMPACT', 'ATTACK_VECTOR', 'CODE_ELEMENT', 'REMEDIATION', 'SEVERITY', 'ORG', 'PRODUCT')]:
            res.append({'collection': coll, 'view': view, 'graph feature': name, 'AUROC for Day-60 high': roc_auc_score(y, s), 'n': len(y), 'high': int(y.sum())})
    R = pd.DataFrame(res).pivot_table(index='graph feature', columns=['collection', 'view'], values='AUROC for Day-60 high').round(3)
    R.columns = [f'{a} {b}' for a, b in R.columns]
    out += ['## Single graph features as rankers of Day-60 EPSS >= 0.1 (train + validation; 0.5 = chance)', '', R.reset_index().to_markdown(index=False), '']
    open(f'{HERE}/report/graph_profile.md', 'w').write('\n'.join(out) + '\n')
    print('written', f'{HERE}/report/graph_profile.md')


if __name__ == '__main__':
    main()
