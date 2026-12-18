"""Figures for the comprehensive report (29_report). Reads only saved outputs; writes figures/*.pdf.

Colour roles (light reference palette of the dataviz method; categorical slots in fixed order):
  blue #257de0, orange #f47230, aqua #00b894 (the three slots that validate for all pairs); text inks #191919 / #666666.
Example CVEs are chosen by fixed rules written below, before any plot is looked at.
"""
import glob, gzip, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import networkx as nx

ROOT = Path(__file__).resolve().parents[2]; CA = ROOT / 'experiments'
HERE = Path(__file__).resolve().parent; FIG = HERE / 'figures'; FIG.mkdir(exist_ok=True)
RC, MG, KV, MK = CA / '22_rc01_official_test', CA / '25_mg01_multisource_gnn', CA / '20_kev_classification', CA / '28_mk01_multisource_kev'
DF, MF, MT = CA / '21_df04_official_test', CA / '27_mf01_multisource_forecast', CA / '24_mt01_multisource_tpg'
BLUE, ORANGE, AQUA, INK, INK2, GRID = '#257de0', '#f47230', '#00b894', '#191919', '#666666', '#e6e6e6'
SEEDS = [17, 29, 43, 59, 71]
REL = {'v1': '2021-04-14', 'v2': '2022-02-04', 'v3': '2023-03-07', 'v4': '2025-03-17', 'v5': '2026-06-15'}
plt.rcParams.update({'font.family': 'serif', 'font.size': 8.5, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.titlesize': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.frameon': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'lines.linewidth': 1.6})
DSN = {'reddit': 'Reddit', 'multisource': 'Multisource'}


def save(fig, name):
    fig.savefig(FIG / f'{name}.pdf', bbox_inches='tight'); fig.savefig(FIG / f'{name}.png', dpi=160, bbox_inches='tight'); plt.close(fig)


# ------------------------------------------------------------------ split timeline
def timeline():
    import datetime as dt
    z = np.load(RC / 'data/labels.npz', allow_pickle=True)
    red = {r: [str(p) for p, rr in zip(z['published'], z['role']) if rr == r] for r in ('train', 'validation', 'test')}
    L = json.load(open(MT / 'data/labels.json'))
    mul = {r: [v['published'][:10] for v in L.values() if v['role'] == r] for r in ('train', 'validation', 'test')}
    fig, axs = plt.subplots(2, 1, figsize=(7.0, 4.2), sharex=True)
    for ax, (ds, D) in zip(axs, (('reddit', red), ('multisource', mul))):
        for r, col in (('train', BLUE), ('validation', ORANGE), ('test', AQUA)):
            d = np.array([np.datetime64(x[:7]) for x in D[r]]); u, c = np.unique(d, return_counts=True)
            ax.bar([dt.datetime.strptime(str(x), '%Y-%m') for x in u], c, width=25, color=col, label=f'{r} ({len(D[r]):,})', linewidth=0)
        top = ax.get_ylim()[1] * 1.22; ax.set_ylim(0, top)
        for v, d in REL.items():
            x = dt.datetime.strptime(d, '%Y-%m-%d'); ax.axvline(x, color=INK2, lw=0.8, ls=':')
            ax.text(x, top * 0.99, f' EPSS {v}', fontsize=7, color=INK2, va='top')
        ax.set_ylabel('CVEs per month'); ax.set_title(DSN[ds], loc='left'); ax.legend(loc='upper center', bbox_to_anchor=(0.52, 0.86), fontsize=7.5)
    axs[1].xaxis.set_major_locator(mdates.YearLocator()); axs[1].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    axs[1].set_xlabel('CVE publication month')
    save(fig, 'timeline')


# ------------------------------------------------------------------ TPG example
TYPE_LAYER = {'DOCUMENT': 6, 'PARAGRAPH': 5.2, 'SENTENCE': 4.4, 'CLAUSE': 3.8, 'NOUN_PHRASE': 3.35, 'VERB_PHRASE': 2.95, 'PREDICATE': 2.55,
              'ARGUMENT': 2.15, 'TOKEN': 1.6, 'ENTITY': 0.8, 'CONCEPT': 0.1, 'TOPIC': -0.6}
TYPE_COL = {'DOCUMENT': INK, 'PARAGRAPH': INK2, 'SENTENCE': INK2, 'CLAUSE': '#6a4ce2', 'NOUN_PHRASE': '#6a4ce2', 'VERB_PHRASE': '#6a4ce2',
            'PREDICATE': '#6a4ce2', 'ARGUMENT': '#6a4ce2', 'TOKEN': BLUE, 'ENTITY': ORANGE, 'CONCEPT': '#ec4647', 'TOPIC': AQUA}


def tpg_example(cve='CVE-2023-23333'):
    ix = json.load(open(MT / 'cache/variants/01_D/index.json'))
    g = json.load(gzip.open(MT / f"cache/objects/{ix[cve]['object_key']}/graph.json.gz"))
    V = {v['id']: v for v in g['vertices']}
    def text(v):
        p = v['properties']; t = p.get('TEXT') or (p.get('EXTRA') or {}).get('name') or ''
        return t if len(t) < 28 else t[:26] + '…'
    G = nx.MultiDiGraph()
    for v in g['vertices']: G.add_node(v['id'], t=v['label'])
    for e in g['edges']: G.add_edge(e['outV'], e['inV'], label=e['label'])
    # (a) full instance graph, layered by node type, ordered by text position inside a layer
    pos = {}
    for t, y in TYPE_LAYER.items():
        ids = sorted([i for i, v in V.items() if v['label'] == t], key=lambda i: (V[i]['properties'].get('CHAR_START') or 0, i))
        for k, i in enumerate(ids): pos[i] = ((k + 0.5) / max(len(ids), 1), y)
    for i in V:
        pos.setdefault(i, (0.5, -1))
    fig = plt.figure(figsize=(7.2, 7.6)); ax = fig.add_axes([0, 0.47, 1, 0.53]); ax.axis('off')
    sec = [(u, w) for u, w, d in G.edges(data=True) if d['label'].startswith('SEC_')]
    other = [(u, w) for u, w, d in G.edges(data=True) if not d['label'].startswith('SEC_')]
    nx.draw_networkx_edges(G, pos, edgelist=other, ax=ax, edge_color='#c9c9c9', width=0.4, arrows=False)
    nx.draw_networkx_edges(G, pos, edgelist=sec, ax=ax, edge_color='#ec4647', width=1.6, arrows=True, arrowsize=7,
                           connectionstyle='arc3,rad=0.25')
    for t, col in TYPE_COL.items():
        ids = [i for i in V if V[i]['label'] == t]
        if ids: nx.draw_networkx_nodes(G, pos, nodelist=ids, ax=ax, node_size=26, node_color=col, linewidths=0.4, edgecolors='white')
    for t, y in TYPE_LAYER.items():
        k = sum(V[i]['label'] == t for i in V)
        if k: ax.text(-0.01, y, f'{t.replace("_", " ").lower()} ({k})', ha='right', va='center', fontsize=6.8, color=INK2)
    ax.set_xlim(-0.2, 1.02); ax.set_title(f'(a) Complete TPG of the {cve} description: {len(V)} nodes, {G.number_of_edges()} edges '
                                          f'({len(sec)} security relations in red)', fontsize=8.5, loc='left')
    # (b) security layer only: record links from the CVE root (left) and in-sentence relations (right)
    ax2 = fig.add_axes([0.0, 0.0, 1.0, 0.45]); ax2.axis('off'); ax2.set_xlim(0, 1); ax2.set_ylim(0, 1)
    def nl(i):
        v = V[i]; p = v['properties']; ex = p.get('EXTRA') or {}
        et = (ex.get('entity_type') or p.get('ENTITY_TYPE') or ex.get('concept_type') or '').lower().replace('_', ' ')
        kind = 'concept' if v['label'] == 'CONCEPT' else 'entity'
        return f"{text(v)}\n[{kind}: {et}]" if et else f"{text(v)}\n[{kind}]"
    def box(x, y, t, ec, fc='#fff4ee', ha='center'):
        ax2.text(x, y, t, ha=ha, va='center', fontsize=6.6, color=INK, bbox=dict(boxstyle='round,pad=0.35', fc=fc, ec=ec, lw=0.9))
    def arrow(x0, y0, x1, y1, lab):
        ax2.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', color='#ec4647', lw=1.2, shrinkA=4, shrinkB=4))
        ax2.text(x0 + 0.62 * (x1 - x0), y0 + 0.62 * (y1 - y0) + 0.018, lab, ha='center', va='bottom', fontsize=6.2, color='#b02a2b',
                 bbox=dict(fc='white', ec='none', pad=0.2))
    root = [(w, d['label'][4:]) for u, w, d in G.edges(data=True) if d['label'].startswith('SEC_') and V[u]['label'] == 'DOCUMENT']
    rest = [(u, w, d['label'][4:]) for u, w, d in G.edges(data=True) if d['label'].startswith('SEC_') and V[u]['label'] != 'DOCUMENT']
    box(0.07, 0.48, f'{cve}\n[document root]', INK, fc='#f2f2f2')
    ys = np.linspace(0.92, 0.06, max(len(root), 2))
    for (w, lab), y in zip(root, ys):
        arrow(0.135, 0.48, 0.36, y, lab); box(0.43, y, nl(w), '#ec4647')
    ys = np.linspace(0.85, 0.15, max(len(rest), 2))
    for (u, w, lab), y in zip(rest, ys):
        box(0.64, y, nl(u), ORANGE); arrow(0.715, y, 0.855, y, lab); box(0.92, y, nl(w), ORANGE)
    ax2.text(0.0, 1.02, '(b) The security layer of the same TPG. Left: record links from the CVE root to the concepts scoped to it. '
             'Right: relations read from the sentence.', fontsize=8.5, color=INK, transform=ax2.transAxes)
    save(fig, 'tpg_example')
    return dict(cve=cve, nodes=len(V), edges=G.number_of_edges(), sec=len(sec), text=g['metadata'].get('source_text'),
                types={t: sum(V[i]['label'] == t for i in V) for t in TYPE_LAYER})


# ------------------------------------------------------------------ Day-60 actual vs predicted
def day60_scatter():
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 6.4))
    for c, (ds, d, roles, pv) in enumerate((('reddit', RC, KV / 'data/roles.json', 'DM'), ('multisource', MG, MT / 'data/roles.json', 'DMU'))):
        test = json.load(open(roles))['test']
        if ds == 'reddit':
            z = np.load(RC / 'data/labels.npz', allow_pickle=True); yl = dict(zip(z['cve'].tolist(), z['y60']))
        else:
            L = json.load(open(MT / 'data/labels.json')); yl = {k: v['y60'] for k, v in L.items()}
        y = np.array([yl[c_] for c_ in test], float)
        for r, v in enumerate(('D', pv)):
            js = [json.load(open(f)) for f in sorted(glob.glob(str(d / f'fits/reg_{v}_rgcn_s*.json')))]
            assert all(j['test_cve'] == test for j in js)
            p = np.mean([j['test_prediction'] for j in js], 0); ax = axs[r, c]; hi = y >= .1
            ax.scatter(y[~hi], p[~hi], s=7, color=BLUE, alpha=0.35, linewidths=0, label=f'actual < 0.1 ({(~hi).sum():,})')
            ax.scatter(y[hi], p[hi], s=16, color=ORANGE, edgecolors='white', linewidths=0.4, label=f'actual ≥ 0.1 ({hi.sum()})')
            lo = 2e-5; ax.plot([lo, 1], [lo, 1], color=INK2, lw=0.8, ls='--'); ax.axvline(.1, color=INK2, lw=0.6, ls=':'); ax.axhline(.1, color=INK2, lw=0.6, ls=':')
            ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lo, 1); ax.set_ylim(lo, 1)
            rm = float(np.sqrt(np.mean((p - y) ** 2))); ma = float(np.mean(np.abs(p - y)))
            ax.set_title(f'{DSN[ds]}, view {v}: TPG + R-GCN + S', loc='left')
            ax.text(0.03, 0.97, f'RMSE {rm:.4f}  MAE {ma:.4f}\n(5-seed mean prediction)', transform=ax.transAxes, va='top', fontsize=7, color=INK)
            ax.text(0.97, 0.03, 'under-estimated', transform=ax.transAxes, ha='right', fontsize=7, color=INK2)
            ax.text(0.03, 0.62, 'over-estimated', transform=ax.transAxes, fontsize=7, color=INK2)
            if r == 1: ax.set_xlabel('actual Day-60 EPSS')
            if c == 0: ax.set_ylabel('predicted Day-60 EPSS')
            if r == 0 and c == 0: ax.legend(loc='lower right', bbox_to_anchor=(1.0, 0.08), fontsize=7)
    save(fig, 'day60_scatter')


# ------------------------------------------------------------------ forecast horizon plots
def persistence(S, a, clim):
    h = S[:, :a + 1]; last = np.full(len(S), np.nan)
    for d in range(a + 1): last = np.where(~np.isnan(h[:, d]), h[:, d], last)
    return np.where(np.isnan(last)[:, None], clim[None, :], last[:, None] * np.ones((1, len(clim))))


def load_series(ds):
    z = np.load((DF if ds == 'reddit' else MF) / 'data/series90.npz', allow_pickle=True)
    cv = z['cve'].tolist(); return cv, z['role'], z['S'].astype(float), z['change_day']


def fc_preds(ds, arm, a, Z):
    d = DF if ds == 'reddit' else MF; ps, clim, tc = [], None, None
    for s in SEEDS:
        z = np.load(d / f'fits/{arm}_a{a}_h{Z}_s{s}.npz'); j = json.load(open(d / f'fits/{arm}_a{a}_h{Z}_s{s}.json'))
        ps.append(z['test']); clim = z['clim']; tc = j['test_cve']
    return tc, np.mean(ps, 0), clim


ARMS_F = [('persistence', 'repeat last score', INK2, '--'), ('history', 'score history only', AQUA, '-'),
          ('pooled_notab', 'pooled text (+ history)', ORANGE, '-'), ('rgcn_notab', 'TPG + R-GCN (+ history)', BLUE, '-')]


def forecast_examples():
    picks = {}
    for ds in ('reddit', 'multisource'):
        cv, role, S, CD = load_series(ds); te = np.flatnonzero(role == 'test'); St, CDt = S[te], CD[te]
        keep = np.flatnonzero(~((CDt >= 1) & (CDt <= 90)))
        tcv = [cv[i] for i in te]
        # fixed rule: (1) largest rise day 7 -> day 90; (2) largest fall day 7 -> day 90; (3) closest to the median
        # Day-90 score among CVEs with a day-0 score (ties: list order)
        d79 = St[keep, 90] - St[keep, 7]; ok = ~np.isnan(d79)
        k1 = keep[ok][np.argmax(d79[ok])]; k2 = keep[ok][np.argmin(d79[ok])]
        has0 = keep[~np.isnan(St[keep, 0]) & ~np.isnan(St[keep, 90])]
        k3 = has0[np.argmin(np.abs(St[has0, 90] - np.median(St[has0, 90])))]
        sel = [k1, k2, k3]; picks[ds] = [tcv[k] for k in sel]
        fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.6), sharex=True)
        for r, a in enumerate((0, 30)):
            P = {}
            for arm, *_ in ARMS_F[1:]:
                tc, p, clim = fc_preds(ds, arm, a, 90); assert tc == tcv; P[arm] = p
            P['persistence'] = persistence(St, a, clim)
            for c, k in enumerate(sel):
                ax = axs[r, c]; days = np.arange(91)
                ax.plot(days, St[k], color=INK, lw=1.9, label='actual EPSS', zorder=5)
                for arm, lab, col, ls in ARMS_F:
                    ax.plot(np.arange(a + 1, 91), P[arm][k], color=col, ls=ls, lw=1.4, label=lab)
                ax.axvline(a, color=INK2, lw=0.7, ls=':'); ax.set_xlim(0, 90)
                if r == 0: ax.set_title(f"{tcv[k]}\n{['largest rise', 'largest fall', 'typical (median day-90)'][c]}", fontsize=7.6)
                if c == 0: ax.set_ylabel(f'EPSS\n(forecast from day {a})', fontsize=7.6)
                if r == 1: ax.set_xlabel('days since publication')
        fig.suptitle(f'{DSN[ds]} test set: actual daily EPSS and 90-day forecasts (5-seed mean)', fontsize=9, x=0.01, ha='left', y=1.0)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.legend(*axs[0, 0].get_legend_handles_labels(), fontsize=7, loc='upper center', ncol=5, bbox_to_anchor=(0.5, 0.985))
        save(fig, f'forecast_examples_{ds}')
    return picks


def forecast_by_day():
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.6), sharex=True)
    out = {}
    for r, ds in enumerate(('reddit', 'multisource')):
        cv, role, S, CD = load_series(ds); te = np.flatnonzero(role == 'test'); St, CDt = S[te], CD[te]
        keep = np.flatnonzero(~((CDt >= 1) & (CDt <= 90))); tcv = [cv[i] for i in te]
        for c, a in enumerate((0, 7, 30)):
            ax = axs[r, c]; Y = St[keep, a + 1:91]; M = ~np.isnan(Y)
            for arm, lab, col, ls in ARMS_F:
                if arm == 'persistence':
                    _, _, clim = fc_preds(ds, 'history', a, 90); p = persistence(St, a, clim)[keep]
                else:
                    tc, p, _ = fc_preds(ds, arm, a, 90); assert tc == tcv; p = p[keep]
                e = np.where(M, (p - np.nan_to_num(Y)) ** 2, np.nan); rm = np.sqrt(np.nanmean(e, 0))
                ax.plot(np.arange(a + 1, 91), rm, color=col, ls=ls, lw=1.4, label=lab); out[f'{ds} {a} {arm}'] = rm.tolist()
            ax.set_title(f'{DSN[ds]}, start day {a}', loc='left')
            if c == 0: ax.set_ylabel('RMSE on that day')
            if r == 1: ax.set_xlabel('target day (since publication)')
            ax.set_xlim(0, 90)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.legend(*axs[0, 0].get_legend_handles_labels(), fontsize=7, loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.0))
    save(fig, 'forecast_by_day')
    return out


# ------------------------------------------------------------------ forest plots of the primary comparisons
NAME = {'tabular': 'Structured only', 'pooled_notab': 'Pooled text', 'nodes_notab': 'TPG (no MP)', 'rgcn_notab': 'TPG + R-GCN',
        'pooled': 'Pooled text + S', 'nodes': 'TPG (no MP) + S', 'rgcn': 'TPG + R-GCN + S', 'history': 'Score history',
        'persistence': 'Repeat last score'}


def forest():
    R = {('reg', 'reddit'): json.load(open(RC / 'report/rc01.json'))['contrasts'], ('reg', 'multisource'): json.load(open(MG / 'report/mg01.json'))['contrasts'],
         ('kev', 'reddit'): json.load(open(KV / 'report/kv01.json'))['contrasts'], ('kev', 'multisource'): json.load(open(MK / 'report/mk01.json'))['contrasts']}
    panels = [('Day-60 estimate: RMSE difference\n(negative = first model better)', 'reg', 'reg', 'rmse'),
              ('High/low (≥ 0.1): F1 difference\n(positive = first model better)', 'reg', 'cls', 'f1'),
              ('KEV membership: F1 difference\n(positive = first model better)', 'kev', None, 'f1')]
    fig, axs = plt.subplots(3, 1, figsize=(6.4, 5.4))
    for ax, (title, src, task, metric) in zip(axs, panels):
        labels = []
        for k, (ds, col, off) in enumerate((('reddit', BLUE, -0.14), ('multisource', ORANGE, 0.14))):
            rows = [c for c in R[(src, ds)] if c['primary'] and c['metric'] == metric and (task is None or c.get('task') == task)]
            for i, c in enumerate(rows):
                a, b = c['contrast'].split(': ')[1].split(' - ')
                if k == 0: labels.append(f'{NAME[a]} − {NAME[b]}')
                ax.plot([c['low'], c['high']], [i + off] * 2, color=col, lw=1.6)
                ax.plot(c['difference'], i + off, 'o', color=col, ms=4.5, mec='white', mew=0.5, label=DSN[ds] if i == 0 else None)
        ax.axvline(0, color=INK2, lw=0.8); ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=7.2)
        ax.invert_yaxis(); ax.set_title(title.replace('\n', ' '), fontsize=8, loc='left'); ax.grid(axis='y', visible=False)
    axs[0].legend(fontsize=7, loc='lower right', ncol=2, bbox_to_anchor=(1.0, 1.08))
    fig.tight_layout(); save(fig, 'forest_static')
    # forecast
    D = {'reddit': json.load(open(DF / 'report/df04.json'))['intervals'], 'multisource': json.load(open(MF / 'report/mf01.json'))['intervals']}
    cells = ['0->60', '7->60', '30->60', '0->90', '7->90', '30->90']
    fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.6), sharey=True)
    cons = ['history - persistence', 'pooled_notab - history', 'rgcn_notab - history', 'rgcn_notab - pooled_notab']
    for ax, con in zip(axs, cons):
        for ds, col, off in (('reddit', BLUE, 0.15), ('multisource', ORANGE, -0.15)):
            for i, cell in enumerate(cells):
                c = [x for x in D[ds] if x['primary'] and x['cell'] == cell and x['contrast'] == con][0]
                ax.plot([c['low'], c['high']], [i + off] * 2, color=col, lw=1.6)
                ax.plot(c['difference'], i + off, 'o', color=col, ms=4.2, mec='white', mew=0.5, label=DSN[ds] if i == 0 else None)
        a, b = con.split(' - '); ax.set_title(f'{NAME[a]}\n− {NAME[b]}', fontsize=7.6, loc='left'); ax.axvline(0, color=INK2, lw=0.8)
        ax.grid(axis='y', visible=False); ax.tick_params(axis='x', labelsize=6.5)
        from matplotlib.ticker import MaxNLocator; ax.xaxis.set_major_locator(MaxNLocator(3))
    axs[0].set_yticks(range(len(cells))); axs[0].set_yticklabels([c.replace('->', '→') for c in cells]); axs[0].invert_yaxis()
    fig.legend(*axs[0].get_legend_handles_labels(), fontsize=7, loc='upper right', ncol=2, bbox_to_anchor=(1.0, 1.06)); fig.supxlabel('RMSE difference over all target days (negative = first model better)', fontsize=7.6)
    fig.tight_layout(); save(fig, 'forest_forecast')


# ------------------------------------------------------------------ ranking: capture curves (RK01)
def ranking_capture():
    """Share of the high-score test CVEs found against the share of the list reviewed, highest output first.
    Fixed choice of lines (the main comparison pair, as in the scatter plot): TPG + R-GCN + S on D and on the posts view
    (Reddit DM, multisource DMU), pooled text + S on the posts view; CVSS base score; random order."""
    R = json.load(open(CA / '30_rk01_ranking/report/rk01.json')); pv = {'reddit': 'DM', 'multisource': 'DMU'}
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.4), sharex=True, sharey=True)
    for c, ds in enumerate(('reddit', 'multisource')):
        r = R[ds]; x = 100 * np.array(r['grid']); cu = r['curves']; v = pv[ds]
        for row, task in enumerate(('reg', 'cls')):
            ax = axs[row, c]
            ax.plot(x, x, color=INK2, lw=1.0, ls=':', label='random order')
            ax.plot(x, 100 * np.array(cu['cvss']), color=INK, lw=1.3, ls='--', label='CVSS base score')
            ax.plot(x, 100 * np.array(cu[f'{task} D rgcn']), color=AQUA, label='TPG + R-GCN + S, descriptions (D)')
            ax.plot(x, 100 * np.array(cu[f'{task} {v} pooled']), color=ORANGE, label='Pooled text + S, with posts')
            ax.plot(x, 100 * np.array(cu[f'{task} {v} rgcn']), color=BLUE, label='TPG + R-GCN + S, with posts')
            ax.axvline(5, color=INK2, lw=0.7, ls='-', alpha=0.5)
            ax.set_xlim(0, 30); ax.set_ylim(0, 100)
            ax.set_title(f"{DSN[ds]}: {'ranked Day-60 estimate' if task == 'reg' else 'direct yes/no classifier (≥ 0.1)'}\n"
                         f"{r['high']} high-score CVEs of {r['n']:,}; posts view = {v}", loc='left', fontsize=8)
            if c == 0: ax.set_ylabel('% of high-score CVEs found')
            if row == 1: ax.set_xlabel('% of test CVEs reviewed (highest output first)')
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.legend(*axs[0, 0].get_legend_handles_labels(), fontsize=7, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.0))
    save(fig, 'ranking_capture')


def main():
    facts = {}
    timeline(); facts['tpg_example'] = tpg_example(); day60_scatter()
    facts['forecast_picks'] = forecast_examples(); facts['forecast_by_day'] = forecast_by_day(); forest(); ranking_capture()
    json.dump(facts, open(HERE / 'data/figure_facts.json', 'w'), indent=1, default=float)
    print('figures:', sorted(p.name for p in FIG.glob('*.pdf')))


if __name__ == '__main__':
    main()
