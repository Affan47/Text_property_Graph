"""AD01 evaluation: the as-of dictionary (v5a) against v5 and PD01's rolling-origin dictionary (v5d).

Metrics, paired CVE bootstrap (5,000 draws, seed 6029), guards and the adoption rule are PD01's
(../10_product_decision/evaluate_pd.py). The rule was fixed in REPORT.md section 2 (15:05 CET) before any v5a graph was
built: decide on development folds 1-2 (v5a vs v5), confirm on fold 3; everything else is informative.

    python -B -W ignore evaluate_ad.py [--descriptions-only]
"""
import collections, gzip, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PDDIR = os.path.join(HERE, '..', '10_product_decision'); sys.path.insert(0, PDDIR)
import evaluate_pd as PD

_pd_path = PD.path
PD.path = lambda variant, view, c: (f'{HERE}/graphs/{view}/{variant}/{c}.json.gz' if variant in ('v5a', 'v5ad') else _pd_path(variant, view, c))

DEV = [('as-of dictionary', (1, 2), 'v5a', 'v5')]
CONFIRM = [('as-of dictionary', (3,), 'v5a', 'v5')]
# descriptions-only variant (chosen after the development scoring, when the fold-3 post guard failed): same rule, scored separately
DEV_D = [('as-of dictionary, descriptions only', (1, 2), 'v5ad', 'v5')]
CONFIRM_D = [('as-of dictionary, descriptions only', (3,), 'v5ad', 'v5')]
INFO_D = [('descriptions only vs all sources', (1, 2), 'v5ad', 'v5a'), ('descriptions only vs all sources', (3,), 'v5ad', 'v5a')]
INFO = [('as-of dictionary, fold 1', (1,), 'v5a', 'v5'), ('as-of dictionary, fold 2', (2,), 'v5a', 'v5'),
        ('as-of vs rolling-origin dictionary', (2,), 'v5a', 'v5d'), ('as-of vs rolling-origin dictionary', (3,), 'v5a', 'v5d')]


def main(descriptions_only=False):
    global DEV, CONFIRM, INFO
    variants, stem, title = ('v5', 'v5d', 'v5a'), 'ad_eval', '# AD01 as-of dictionary: scores'
    if descriptions_only:
        DEV, CONFIRM, INFO = DEV_D, CONFIRM_D, INFO_D
        variants, stem, title = ('v5', 'v5a', 'v5ad'), 'ad_eval_v5ad', '# AD01 as-of dictionary on descriptions only (v5ad): scores'
    key = json.load(gzip.open(f'{PD.B4}/answer_key.json.gz'))
    texts = PD.AK.descriptions(sorted(key))
    per = collections.defaultdict(dict)
    for variant in variants:
        for view, kind in (('01_D', 'D'), ('06_DMU', 'post')):
            for c in sorted(key):
                p = PD.path(variant, view, c)
                if not os.path.exists(p): continue
                g = json.load(gzip.open(p))
                per[(variant, kind)][c] = PD.score_d(g, key[c], texts[c]) if kind == 'D' else PD.score_post(g, key[c])
            print('scored', variant, view, len(per[(variant, kind)]), flush=True)
    out = {'development': [PD.compare(per, key, *x) for x in DEV],
           'confirmation_fold3': [PD.compare(per, key, *x) for x in CONFIRM],
           'informative': [PD.compare(per, key, *x) for x in INFO]}
    os.makedirs(f'{HERE}/report', exist_ok=True)
    json.dump(out, open(f'{HERE}/report/{stem}.json', 'w'), indent=1, default=float)
    md = [title, '', '## Development (decision)', '']
    md += [PD.fmt(r) + '\n' for r in out['development']]
    md += ['## Fold 3 (confirmation)', ''] + [PD.fmt(r) + '\n' for r in out['confirmation_fold3']]
    md += ['## Informative', ''] + [PD.fmt(r) + '\n' for r in out['informative']]
    open(f'{HERE}/report/{stem}.md', 'w').write('\n'.join(md)); print('\n'.join(md))


if __name__ == '__main__':
    main('--descriptions-only' in sys.argv)
