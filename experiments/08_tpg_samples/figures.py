"""Figures: (1) schema meta-graph of v4 description graphs (mean per graph, 400 records); (2) sample 1 drawn as a graph.

Palette (validated, all pairs, light): structure = neutral grey, language = blue #257de0, discourse/topics = aqua #00b894,
security = orange #f47230. Every coloured edge carries a text label (contrast relief). Arrows show the stored direction,
which is the direction messages flow in the project graph model (incoming messages summed at the target node).
"""
import gzip, json, math, os, textwrap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, SURF, GREY = '#191919', '#666666', '#ffffff', '#9a9a9a'
FAM = {'structure': GREY, 'language': '#257de0', 'discourse': '#00b894', 'security': '#f47230'}
FAMILY = {'CONTAINS': 'structure', 'BELONGS_TO': 'structure', 'DEP': 'language', 'NEXT_TOKEN': 'language', 'NEXT_SENT': 'language',
          'NEXT_PARA': 'language', 'SRL_ARG': 'language', 'ENTITY_REL': 'language', 'DISCOURSE': 'discourse', 'RST_RELATION': 'discourse'}
fam = lambda lab: 'security' if lab.startswith('SEC_') else FAMILY.get(lab, 'structure')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'text.color': INK, 'axes.edgecolor': SURF})


def legend(ax, x, y):
    for i, (k, c) in enumerate(FAM.items()):
        ax.plot([x, x + 0.04], [y - i * 0.035] * 2, color=c, lw=2.5, solid_capstyle='round')
        ax.text(x + 0.05, y - i * 0.035, {'structure': 'structure (CONTAINS, BELONGS_TO)', 'language': 'language (DEP, NEXT_*, SRL_ARG, ENTITY_REL)',
                                          'discourse': 'discourse and topics (DISCOURSE, RST_RELATION)', 'security': 'security (SEC_*)'}[k],
                va='center', fontsize=8.5, color=INK)


def schema_figure():
    prof = json.load(open(f'{HERE}/report/schema_profile.json'))['profile']['D']['v4']
    n = dict((x if isinstance(x, str) else tuple(x), v) for x, v in prof['graph'])['n']
    trip = {tuple(t): c / n for t, c in prof['triple_count']}
    nodes = {k: c / n for k, c in prof['node_count']}
    zero = {k: v for k, v in prof['zero_in']}
    pos = {'DOCUMENT': (0.50, 0.93), 'PARAGRAPH': (0.25, 0.76), 'TOPIC': (0.78, 0.76), 'SENTENCE': (0.50, 0.59),
           'NOUN_PHRASE': (0.00, 0.36), 'VERB_PHRASE': (0.16, 0.36), 'CLAUSE': (0.32, 0.36), 'ENTITY': (0.67, 0.36),
           'ARGUMENT': (0.99, 0.19), 'PREDICATE': (0.87, 0.40), 'TOKEN': (0.50, 0.08)}
    fig, ax = plt.subplots(figsize=(15, 11)); ax.set_xlim(-0.09, 1.09); ax.set_ylim(-0.20, 1.08); ax.axis('off')
    # merge SEC_* root links into one arrow
    sec = sum(c for (l, a, b), c in trip.items() if l.startswith('SEC_') and a == 'DOCUMENT')
    edges = [(l, a, b, c) for (l, a, b), c in trip.items() if a != b and not (l.startswith('SEC_') and a == 'DOCUMENT') and c >= 0.05]
    edges.append(('SEC_* target links (v4)', 'DOCUMENT', 'ENTITY', sec))
    pairs = {}
    for l, a, b, c in edges: pairs.setdefault((a, b), []).append((l, c))
    for (a, b), items in pairs.items():
        for k, (l, c) in enumerate(items):
            rad = 0.0 if len(items) == 1 else (-0.12 + 0.24 * k)
            if (a, b) == ('DOCUMENT', 'ENTITY'): rad = -0.35
            if (a, b) == ('TOKEN', 'PREDICATE'): rad = 0.25
            color = FAM[fam(l.split()[0])]
            arr = FancyArrowPatch(pos[a], pos[b], connectionstyle=f'arc3,rad={rad}', arrowstyle='-|>', mutation_scale=13,
                                  lw=0.6 + 1.1 * math.log1p(c), color=color, shrinkA=24, shrinkB=24, zorder=1, alpha=0.95)
            ax.add_patch(arr)
            (x1, y1), (x2, y2) = pos[a], pos[b]
            t = 0.72 if a == 'SENTENCE' and b not in ('TOKEN',) else 0.45 if b == 'TOKEN' else 0.5
            t = {('NOUN_PHRASE', 'TOKEN'): 0.25, ('VERB_PHRASE', 'TOKEN'): 0.52, ('CLAUSE', 'TOKEN'): 0.62}.get((a, b), t)
            mx, my = x1 + t * (x2 - x1), y1 + t * (y2 - y1)
            dx, dy = x2 - x1, y2 - y1
            mx, my = mx - rad * dy * 0.5, my + rad * dx * 0.5
            if (a, b) == ('SENTENCE', 'TOKEN'): mx, my = 0.50, 0.40
            if (a, b) == ('ARGUMENT', 'PREDICATE'): mx, my = 1.02, 0.30
            if (a, b) == ('DOCUMENT', 'ENTITY'): mx, my = 0.71, 0.50
            if (a, b) == ('ARGUMENT', 'TOKEN'): mx, my = 0.80, 0.15
            if (a, b) == ('TOKEN', 'PREDICATE'): mx, my = 0.845, 0.25
            ax.text(mx, my, f'{l} {c:.1f}', fontsize=7.8, color=INK, ha='center', va='center', zorder=3,
                    bbox=dict(boxstyle='round,pad=0.15', fc=SURF, ec='none', alpha=0.9))
    selfs = {}
    for (l, a, b), c in trip.items():
        if a == b and c >= 0.05: selfs.setdefault(a, []).append(f'{l} {c:.1f}')
    for lab, (x, y) in pos.items():
        receives_nothing = zero.get(lab, 0) >= nodes.get(lab, 1) * n * 0.99
        box = FancyBboxPatch((x - 0.072, y - 0.038), 0.144, 0.076, boxstyle='round,pad=0.006,rounding_size=0.012',
                             fc='#f4f4f4', ec=INK, lw=1.4 if not receives_nothing else 1.2, ls='--' if receives_nothing else '-', zorder=4)
        ax.add_patch(box)
        ax.text(x, y + 0.012, lab, ha='center', va='center', fontsize=9.5, weight='bold', zorder=5)
        ax.text(x, y - 0.016, f'{nodes.get(lab, 0):.1f} per graph', ha='center', va='center', fontsize=8, color=INK2, zorder=5)
        if receives_nothing:
            ax.text(x + (0.078 if lab == 'DOCUMENT' else 0), y + (0 if lab == 'DOCUMENT' else -0.05), 'receives no messages' if lab != 'DOCUMENT' else 'receives\nno messages',
                    ha='left' if lab == 'DOCUMENT' else 'center', va='center' if lab == 'DOCUMENT' else 'top', fontsize=7.8, color=INK2, style='italic', zorder=5)
        if lab in selfs:
            ax.text(x, y - 0.058, '↻ ' + ' · '.join(sorted(selfs[lab], key=lambda s: -float(s.split()[-1]))), ha='center', va='top',
                    fontsize=7.8, color=INK, zorder=5, bbox=dict(boxstyle='round,pad=0.15', fc=SURF, ec='none', alpha=0.9))
    ax.text(-0.08, 1.06, 'TPG v4 schema on Reddit description graphs: node types, edge types and their endpoints', fontsize=12.5, weight='bold')
    ax.text(-0.08, 1.025, f'Mean count per graph over {n} training/validation descriptions. Arrow = stored direction = direction of message flow '
            'in the graph model. ↻ = edges between nodes of the same type.', fontsize=9, color=INK2)
    legend(ax, -0.08, -0.06)
    ax.text(0.55, -0.06, 'Dashed box: no incoming edges, so the node is never updated by message passing.\n'
            'Declared but never produced: CONCEPT and MENTION nodes; COREF, AMR_EDGE and SIMILARITY edges.', fontsize=8.5, color=INK2, va='top')
    for ext in ('png', 'svg'): fig.savefig(f'{HERE}/report/fig1_schema_v4_descriptions.{ext}', dpi=170, bbox_inches='tight', facecolor=SURF)
    plt.close(fig)


def instance_figure():
    g = json.load(gzip.open(f'{HERE}/samples/1_CVE-2020-21365_D/v4.json.gz'))
    N = {v['id']: v for v in g['vertices']}
    toks = sorted((v for v in g['vertices'] if v['label'] == 'TOKEN'), key=lambda v: v['properties']['CHAR_START'])
    S = 1.35   # horizontal spacing per token
    tx = {t['id']: i * S for i, t in enumerate(toks)}
    W = (len(toks) - 1) * S
    members = {}
    for e in g['edges']:
        if e['label'] == 'BELONGS_TO': members.setdefault(e['outV'], []).append(e['inV'])
    sec_in = {e['inV']: e['label'][4:] for e in g['edges'] if e['label'].startswith('SEC_') and N[e['outV']]['label'] == 'DOCUMENT'}
    center = lambda i: sum(tx[t] for t in members.get(i, [])) / max(1, len(members.get(i, [])))
    rows = {'PREDICATE': 1.25, 'ARGUMENT': 2.05, 'ENTITY': 2.95, 'NOUN_PHRASE': 3.85, 'VERB_PHRASE': 4.6, 'CLAUSE': 4.6}
    pos, placed = {t['id']: (tx[t['id']], 0.0) for t in toks}, []
    order = sorted((v for v in g['vertices'] if v['label'] in rows), key=lambda v: (rows[v['label']], center(v['id'])))
    for v in order:
        x, y = center(v['id']), rows[v['label']]
        for _ in range(12):
            clash = [px for px, py in placed if abs(py - y) < 0.3 and abs(px - x) < 2.3]
            if not clash: break
            x = max(clash) + 2.3
        pos[v['id']] = (x, y); placed.append((x, y))
    for v in g['vertices']:
        if v['label'] == 'SENTENCE': pos[v['id']] = (W / 2, 5.5)
        elif v['label'] == 'PARAGRAPH': pos[v['id']] = (W / 2, 6.2)
        elif v['label'] == 'DOCUMENT': pos[v['id']] = (W / 2, 6.9)
    topics = [v for v in g['vertices'] if v['label'] == 'TOPIC']
    for k, v in enumerate(topics): pos[v['id']] = (W + 3.5, 6.6 - 0.6 * k)
    fig, ax = plt.subplots(figsize=(28, 12.5)); ax.axis('off'); ax.set_xlim(-4.2, W + 6.5); ax.set_ylim(-3.2, 7.9)
    for e in g['edges']:
        a, b, lab = e['outV'], e['inV'], e['label']
        if lab == 'NEXT_TOKEN': continue
        (x1, y1), (x2, y2) = pos[a], pos[b]
        f = fam(lab); color = FAM[f]
        if lab == 'DEP':   # arcs below the words, head -> dependent, depth capped
            d = abs(x2 - x1); rad = min(0.5, 2.2 / max(d, 0.1)) * (1 if x2 > x1 else -1)
            ax.add_patch(FancyArrowPatch((x1, -0.15), (x2, -0.15), connectionstyle=f'arc3,rad={rad}', arrowstyle='-|>',
                                         mutation_scale=8, lw=0.9, color=color, zorder=1))
            ax.text((x1 + x2) / 2, -0.15 - abs(rad) * d / 2 - 0.15, e['properties'].get('DEP_LABEL', ''), fontsize=7, ha='center', color=INK2,
                    bbox=dict(boxstyle='round,pad=0.05', fc=SURF, ec='none', alpha=0.85), zorder=2)
            continue
        structural = f == 'structure'
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), connectionstyle='arc3,rad=0.0' if not lab.startswith('SEC_') else 'arc3,rad=0.12',
                                     arrowstyle='-|>', mutation_scale=8, lw=0.45 if structural else 1.4, color=color,
                                     alpha=0.28 if structural else 0.95, shrinkA=10, shrinkB=10, zorder=1))
    for i, (x, y) in pos.items():
        v = N[i]; lab = v['label']; p = v['properties']
        if lab == 'TOKEN':
            ax.text(x, y, p['TEXT'], rotation=90, ha='center', va='bottom', fontsize=9, zorder=4,
                    bbox=dict(boxstyle='round,pad=0.15', fc='#f4f4f4', ec=GREY, lw=0.6))
            continue
        if lab in ('DOCUMENT', 'PARAGRAPH', 'SENTENCE'):
            txt = {'DOCUMENT': 'DOCUMENT (root, stands for the target CVE)'}.get(lab, lab)
        elif lab == 'TOPIC':
            txt = f"topic: {p['TEXT']}"
        else:
            name = {'NOUN_PHRASE': 'noun phrase', 'VERB_PHRASE': 'verb phrase', 'CLAUSE': 'clause', 'PREDICATE': 'predicate',
                    'ARGUMENT': p.get('SRL_ROLE', 'argument'), 'ENTITY': p.get('ENTITY_TYPE', '')}[lab]
            if lab == 'ENTITY' and i in sec_in: name += f'\n← root {sec_in[i]}'
            txt = f"{textwrap.shorten(p.get('TEXT', ''), 22, placeholder='…')}\n{name}"
        ax.text(x, y, txt, ha='center', va='center', fontsize=8, zorder=4, linespacing=1.1,
                bbox=dict(boxstyle='round,pad=0.25', fc='#f4f4f4', ec=INK, lw=0.8, ls='--' if lab in ('ARGUMENT', 'DOCUMENT') else '-'))
    for lab, y in (('predicates', 1.25), ('arguments', 2.05), ('entities', 2.95), ('noun phrases', 3.85), ('verb phrases, clauses', 4.6), ('words', 0.4)):
        ax.text(-4.1, y, lab, fontsize=8.5, color=INK2, va='center', style='italic')
    ax.text(-4.1, 7.75, 'Sample 1 as a TPG v4 graph: CVE-2020-21365 (one-sentence NVD description)', fontsize=13, weight='bold')
    ax.text(-4.1, 7.45, g['metadata']['source_text'], fontsize=9, color=INK2, va='top')
    ax.text(-4.1, -3.05, f"{len(g['vertices'])} nodes, {len(g['edges'])} edges. Grammar links (DEP, head → dependent) are arcs below the words; "
            "the 28 NEXT_TOKEN links are omitted because they follow word order. Grey lines: CONTAINS (container → member) and BELONGS_TO "
            "(phrase, entity, argument or predicate → its words). Dashed boxes receive no messages.", fontsize=8.5, color=INK2)
    for k, (name, c) in enumerate(FAM.items()):
        y = 3.6 - 0.42 * k
        ax.plot([W + 2.2, W + 2.9], [y, y], color=c, lw=2.5, solid_capstyle='round')
        ax.text(W + 3.05, y, {'structure': 'structure', 'language': 'language (DEP, SRL_ARG)', 'discourse': 'topic links (DISCOURSE)',
                              'security': 'security (SEC_*)'}[name], va='center', fontsize=9)
    for ext in ('png', 'svg'): fig.savefig(f'{HERE}/report/fig2_sample1_instance_v4.{ext}', dpi=140, bbox_inches='tight', facecolor=SURF)
    plt.close(fig)

if __name__ == '__main__':
    schema_figure(); instance_figure(); print('figures written')
