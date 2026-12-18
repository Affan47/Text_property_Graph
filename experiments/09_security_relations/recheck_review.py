"""Re-check the blind-reviewed relation edges against the current v5 graphs.

For each reviewed row (first review: 214 rows; second review of the changed patterns: 127 rows), look for an edge with the same CVE, label and
endpoint texts in graphs/{01_D,06_DMU}/v5. Reports, per pattern, how many edges the
reviewer judged correct or wrong are still present, and the precision of the
surviving reviewed edges. New edges added by later patches are not covered here.

    python -B -W ignore recheck_review.py
"""
import collections, csv, gzip, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
R = f'{HERE}/report'


def edges_of(cve):
    out = set()
    for view in ('01_D', '06_DMU'):
        p = f'{HERE}/graphs/{view}/v5/{cve}.json.gz'
        if not os.path.exists(p): continue
        g = json.load(gzip.open(p)); nodes = {n['id']: n for n in g['vertices']}
        for e in g['edges']:
            if not e['label'].startswith('SEC_'): continue
            a, b = nodes[e['outV']]['properties'], nodes[e['inV']]['properties']
            if 'TEXT' not in a or 'TEXT' not in b: continue
            out.add((e['label'], f"{a.get('ENTITY_TYPE')}: {a['TEXT']}", f"{b.get('ENTITY_TYPE')}: {b['TEXT']}"))
    return out


def main(prefix='relation_review'):
    key = {r['id']: r for r in csv.DictReader(open(f'{R}/{prefix}_subset_key.tsv'), delimiter='\t')}
    sub = {r['id']: r for r in csv.DictReader(open(f'{R}/{prefix}_subset.tsv'), delimiter='\t')}
    lab = {r['id']: r for r in csv.DictReader(open(f'{R}/{prefix}_labels.tsv'), delimiter='\t')}
    cache, per, rows = {}, collections.defaultdict(collections.Counter), []
    for i, s in sub.items():
        k, v = key[i], lab[i]['relation'].strip()
        if k['cve'] not in cache: cache[k['cve']] = edges_of(k['cve'])
        kept = (s['label'], s['entity_1'], s['entity_2']) in cache[k['cve']]
        pat = ('cve_segment' if k['pattern'].startswith('cve_segment') else k['pattern']) + (f" ({k['source']})" if prefix != 'relation_review' else '')
        per[pat][(v, kept)] += 1; per['ALL'][(v, kept)] += 1
        if v != 'yes': rows.append((i, k['cve'], k['pattern'], v, 'kept' if kept else 'removed', lab[i]['note'][:90]))
    lines = ['| Pattern | Judged right, kept | Judged right, removed | Judged wrong/unclear, kept | Judged wrong/unclear, removed | Precision before | Precision of kept |', '|---|---|---|---|---|---|---|']
    for pat in sorted(per, key=lambda p: (p == 'ALL', p)):
        c = per[pat]
        yk, yr = c[('yes', True)], c[('yes', False)]
        nk = c[('no', True)] + c[('unclear', True)]; nr = c[('no', False)] + c[('unclear', False)]
        before = (yk + yr) / max(1, yk + yr + nk + nr); after = yk / max(1, yk + nk)
        lines.append(f'| {pat} | {yk} | {yr} | {nk} | {nr} | {before:.2f} | {after:.2f} |')
    lines += ['', 'Rows judged wrong or unclear:', '', '| id | CVE | pattern | verdict | now | reviewer note |', '|---|---|---|---|---|---|']
    lines += [f'| {" | ".join(r)} |' for r in rows]
    open(f'{R}/{prefix}_recheck.md', 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


CHANGED = ('enable_actor_software', 'actor_subject_impact', 'cve_segment')


def build_pool(folds, patterns, done=frozenset()):
    """In-sentence v5 relation edges by (pattern group, source), with the marked context shown to reviewers."""
    import re, sys
    sys.path.insert(0, HERE)
    import evaluate_security as ES
    key = json.load(gzip.open(f'{ES.B4}/answer_key.json.gz'))
    pool = collections.defaultdict(list)
    for view in ('01_D', '06_DMU'):
        d = f'{HERE}/graphs/{view}/v5'
        for f in sorted(os.listdir(d)):
            if not f.endswith('.json.gz') or key.get(f[:-8], {}).get('fold') not in folds: continue
            g = json.load(gzip.open(f'{d}/{f}')); nodes = {n['id']: n for n in g['vertices']}; text = g['metadata']['source_text']
            for e in g['edges']:
                ex = e['properties'].get('EXTRA', {}); pat = ex.get('pattern', '')
                if not e['label'].startswith('SEC_') or 'sentence_id' not in ex or not ex.get('method', '').startswith('v5_'): continue
                if patterns and not pat.startswith(patterns): continue
                a, b = nodes[e['outV']]['properties'], nodes[e['inV']]['properties']
                e1, e2 = f"{a['ENTITY_TYPE']}: {a['TEXT']}", f"{b['ENTITY_TYPE']}: {b['TEXT']}"
                if (e['label'], e1, e2) in done: continue
                src = 'description' if b['EXTRA'].get('source_text_type') == 'D' else 'post/page'
                group = 'cve_segment' if pat.startswith('cve_segment') else pat
                if view == '06_DMU' and src == 'description': continue      # descriptions come from 01_D
                # context: the evidence sentence (widened to cover both spans), with both spans marked
                s0, s1 = ex['char_start'], ex['char_end']
                s0 = min(s0, a['CHAR_START'], b['CHAR_START']); s1 = max(s1, a['CHAR_END'], b['CHAR_END'])
                marks = sorted([(a['CHAR_START'], '[[1:'), (a['CHAR_END'], ']]'), (b['CHAR_START'], '[[2:'), (b['CHAR_END'], ']]')], key=lambda x: -x[0])
                st = text[s0:s1]
                for pos, m in marks: st = st[:pos - s0] + m + st[pos - s0:]
                pool[(group, src)].append((f[:-8], e['label'], pat, src, e1, e2, ' '.join(re.sub(r'[\x00-\x1f\x7f]', ' ', st).split())[:900]))
    return pool


def sample_changed(n_per=25, seed=6029, folds=(1, 2), prefix='relation_review2', patterns=CHANGED, exclude_reviewed=True):
    """Blind samples of in-sentence v5 relation edges.
    sample2: the patterns changed after the first review, development folds, 25 per pattern and source, excluding edges
    already reviewed (round-5 graphs). sample3: every pattern on held-out fold 3, 15 per pattern and source (round-7
    graphs), a confirmation that is not used to change rules. Writes <prefix>_subset.tsv (no pattern) and _subset_key.tsv."""
    import random
    done = set()
    for pre in ('relation_review', 'relation_review2') if exclude_reviewed else ():     # fold-3 CVEs were never reviewed
        if pre != prefix and os.path.exists(f'{R}/{pre}_subset.tsv'):
            done |= {(r['label'], r['entity_1'], r['entity_2']) for r in csv.DictReader(open(f'{R}/{pre}_subset.tsv'), delimiter='\t')}
    rnd = random.Random(seed)
    pool = build_pool(folds, patterns, done)
    rows = []
    for k in sorted(pool):
        items = pool[k]; rnd.shuffle(items); rows += items[:n_per]
    rnd.shuffle(rows)
    with open(f'{R}/{prefix}_subset.tsv', 'w') as f, open(f'{R}/{prefix}_subset_key.tsv', 'w') as fk:
        f.write('id\tlabel\tentity_1\tentity_2\tsentence\n'); fk.write('id\tcve\tpattern\tsource\n')
        for i, r in enumerate(rows):
            f.write('\t'.join([str(i), r[1], r[4].replace('\t', ' '), r[5].replace('\t', ' '), r[6].replace('\t', ' ')]) + '\n')
            fk.write('\t'.join([str(i), r[0], r[2], r[3]]) + '\n')
    print(len(rows), 'rows;', {f'{k[0]}|{k[1]}': len(v) for k, v in sorted(pool.items())})


def confirm(prefix='relation_review3', folds=(3,)):
    """Precision on the fold-3 confirmation sample per pattern and source, and overall with each cell weighted by its
    share of fold-3 edges (the sample is stratified). Percentile interval from resampling rows within cells (seed 6029)."""
    import random
    key = {r['id']: r for r in csv.DictReader(open(f'{R}/{prefix}_subset_key.tsv'), delimiter='\t')}
    lab = {r['id']: r for r in csv.DictReader(open(f'{R}/{prefix}_labels.tsv'), delimiter='\t')}
    sizes = {k: len(v) for k, v in build_pool(folds, None).items()}
    cells = collections.defaultdict(list)
    for i, k in key.items():
        g = 'cve_segment' if k['pattern'].startswith('cve_segment') else k['pattern']
        cells[(g, k['source'])].append(lab[i]['relation'].strip() == 'yes')
    def est(c):
        tot = sum(sizes[k] for k in c); return sum(sizes[k] * sum(v) / len(v) for k, v in c.items()) / tot
    rnd = random.Random(6029); boots = sorted(est({k: [rnd.choice(v) for _ in v] for k, v in cells.items()}) for _ in range(2000))
    lines = ['| Pattern | Source | Fold-3 edges | Reviewed | Correct | Precision |', '|---|---|---|---|---|---|']
    for k in sorted(cells):
        v = cells[k]; lines.append(f'| {k[0]} | {k[1]} | {sizes[k]:,} | {len(v)} | {sum(v)} | {sum(v) / len(v):.2f} |')
    for src in ('description', 'post/page'):
        sub = {k: v for k, v in cells.items() if k[1] == src}
        lines.append(f'| all, weighted by edge count | {src} | {sum(sizes[k] for k in sub):,} | {sum(len(v) for v in sub.values())} | | {est(sub):.3f} |')
    lines.append(f'| all, weighted by edge count | both | {sum(sizes[k] for k in cells):,} | {sum(len(v) for v in cells.values())} | | '
                 f'{est(cells):.3f} [{boots[49]:.3f}, {boots[1949]:.3f}] |')
    open(f'{R}/{prefix}_confirmation.md', 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines))


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'sample2': sample_changed()
    elif len(sys.argv) > 1 and sys.argv[1] == 'sample3': sample_changed(n_per=15, folds=(3,), prefix='relation_review3', patterns=None, exclude_reviewed=False)
    else:
        main('relation_review')
        if os.path.exists(f'{R}/relation_review2_labels.tsv'): main('relation_review2')
        if os.path.exists(f'{R}/relation_review3_labels.tsv'): confirm()
