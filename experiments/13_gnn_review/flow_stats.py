"""GR01: how messages flow in the packed training graphs (production v3 and rebuilt v5ad; views D, DM).
Per node type: in-degree under the stored direction (FC01 / TF01 orig) and with reverse edges (TF01 fixed);
share of nodes that receive no message; edge-type direction (source type -> target type). Reads packed arrays only."""
import json, os, sys
import numpy as np
from collections import Counter
R = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'experiments'))
NT = ['DOCUMENT','PARAGRAPH','SENTENCE','TOKEN','ENTITY','PREDICATE','ARGUMENT','CONCEPT','NOUN_PHRASE','VERB_PHRASE','CLAUSE','MENTION','TOPIC']
out = {}
for tag, base in (('v3', f'{R}/06_tpg_fixed/data'), ('v5', f'{R}/12_full_rebuild/data')):
    for view in ('D', 'DM'):
        d = f'{base}/{view}'; idx = json.load(open(f'{d}/index.json'))
        x = np.load(f'{d}/x.npy', mmap_mode='r'); N = x.shape[0]
        nt = np.empty(N, np.int8)
        for s in range(0, N, 500000): nt[s:s+500000] = np.asarray(x[s:s+500000, :13]).argmax(1)
        ei = np.load(f'{d}/ei.npy'); et = np.load(f'{d}/et.npy')
        nptr = np.asarray(idx['node_ptr']); eptr = np.asarray(idx['edge_ptr'])
        off = np.repeat(nptr[:-1], np.diff(eptr)); src = ei[0] + off; dst = ei[1] + off   # ei is local per graph
        assert src.max() < N and dst.max() < N
        ind = np.bincount(dst, minlength=N); outd = np.bincount(src, minlength=N); both = ind + outd
        lab2type = json.load(open(f'{d}/label_to_type.json')); t2lab = {v: k for k, v in lab2type.items()}
        rows = {}
        for k, name in enumerate(NT):
            m = nt == k
            if not m.any(): continue
            a = ind[m]; b = both[m]
            rows[name] = dict(nodes=int(m.sum()), share=round(float(m.mean()), 4),
                              no_incoming_directed=round(float((a == 0).mean()), 4), no_incoming_with_reverse=round(float((b == 0).mean()), 4),
                              in_median=float(np.median(a)), in_p99=float(np.percentile(a, 99)), in_max=int(a.max()),
                              both_p99=float(np.percentile(b, 99)), both_max=int(b.max()))
        trip = Counter(zip(et.tolist(), nt[src].tolist(), nt[dst].tolist()))
        tot = len(et); dirs = {}
        for (t, s, q), n in trip.most_common():
            key = t2lab.get(t, str(t)); dirs.setdefault(key, [])
            if len(dirs[key]) < 3: dirs[key].append(f'{NT[s]}->{NT[q]} {n / tot:.2%}')
        # graph-level: max in-degree per graph vs graph size
        gmax = np.maximum.reduceat(ind, nptr[:-1]); gsize = np.diff(nptr)
        out[f'{tag}_{view}'] = dict(nodes=int(N), edges=int(tot), node_types=rows, edge_directions=dirs,
                                   graph_max_indegree_median=float(np.median(gmax)), graph_max_indegree_p99=float(np.percentile(gmax, 99)),
                                   corr_log_maxindeg_log_size=float(np.corrcoef(np.log1p(gmax), np.log1p(gsize))[0, 1]))
        print(tag, view, 'done', flush=True)
json.dump(out, open('flow_stats.json', 'w'), indent=1)
for k, v in out.items():
    print(f'\n== {k}: {v["nodes"]:,} nodes, {v["edges"]:,} edges; per-graph max in-degree median {v["graph_max_indegree_median"]:.0f}, p99 {v["graph_max_indegree_p99"]:.0f}')
    print(f'{"type":12} {"share":>6} {"no-in dir":>9} {"no-in rev":>9} {"in med":>6} {"in p99":>7} {"in max":>7}')
    for n, r in v['node_types'].items():
        print(f'{n:12} {r["share"]:6.3f} {r["no_incoming_directed"]:9.3f} {r["no_incoming_with_reverse"]:9.3f} {r["in_median"]:6.0f} {r["in_p99"]:7.0f} {r["in_max"]:7d}')
    for e, s in v['edge_directions'].items(): print('  ', e, '|', '; '.join(s))
