"""TPG v4 builder: the production v7 + v8 construction with en_core_web_trf, plus construction fixes.

Production path reused unchanged (read-only imports from EPSS_TPG/01_tpg): tpg_combined_v2.graphs.Builder.build
(document-local v7 frontend, v5-v7 corrections, document assembly, validation) and tpg_combined_quality_v1.
reviewed_correction.correct (v8 repairs). Changes in v4:
  F2a  spaCy model en_core_web_trf instead of en_core_web_sm (parser, tagger, NER).
  F2b  security labels win: a generic spaCy entity overlapping a security entity in the same document is removed;
       a generic PRODUCT/ORG/WORK_OF_ART entity directly followed by a version becomes SOFTWARE.
  F2c  optional product dictionary (e.g. NVD CPE product names) added to the rules' software list.
  F3   version ownership: a VERSION entity without an owner is linked to the nearest preceding SOFTWARE entity
       in the same sentence (SEC_HAS_VERSION), with the version operator read from the surrounding words.
  F1   target anchor: the root DOCUMENT node stands for the CVE the record describes; security entities of the
       description (and of posts that name the target CVE) are linked to it: SOFTWARE -> SEC_AFFECTS, VULN_TYPE and
       CWE_ID -> SEC_CLASSIFIED_AS, IMPACT -> SEC_CAUSES, ATTACK_VECTOR -> SEC_EXPLOITED_BY, REMEDIATION ->
       SEC_MITIGATED_BY, SEVERITY -> SEC_HAS_SEVERITY, CODE_ELEMENT -> SEC_LOCATED_IN.
The project validator is run after F2b/F3 (before anchors, whose endpoint is the root rather than a sentence);
anchor edges get their own checks. Edge-label exactness, per-document embedding and post de-duplication are
handled when graphs are packed/embedded, not here.
"""
import os, re, sys
from copy import deepcopy

R = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'EPSS_TPG'))
for p in ('01_tpg/01_core', '01_tpg/10_extensions', '02_prediction/01_package'):
    if f'{R}/{p}' not in sys.path: sys.path.insert(0, f'{R}/{p}')

GENERIC = {'ORG', 'PRODUCT', 'PERSON', 'GPE', 'LOC', 'NORP', 'FAC', 'WORK_OF_ART', 'LAW', 'EVENT', 'LANGUAGE',
           'DATE', 'TIME', 'PERCENT', 'MONEY', 'QUANTITY', 'ORDINAL', 'CARDINAL'}
SECURITY = {'SOFTWARE', 'VERSION', 'HARDWARE_VERSION', 'VULN_TYPE', 'IMPACT', 'ATTACK_VECTOR', 'REMEDIATION',
            'CODE_ELEMENT', 'CVE_ID', 'CWE_ID', 'SEVERITY'}
ANCHOR = {'SOFTWARE': 'SEC_AFFECTS', 'VULN_TYPE': 'SEC_CLASSIFIED_AS', 'CWE_ID': 'SEC_CLASSIFIED_AS', 'IMPACT': 'SEC_CAUSES',
          'ATTACK_VECTOR': 'SEC_EXPLOITED_BY', 'REMEDIATION': 'SEC_MITIGATED_BY', 'SEVERITY': 'SEC_HAS_SEVERITY',
          'CODE_ELEMENT': 'SEC_LOCATED_IN'}
OPS = [(r'\b(before|prior to|earlier than|below)\s*$', '<'), (r'\b(through|up to|to)\s*$', '<='), (r'^\s*(and|or) (earlier|prior|below|lower|older)', '<='),
       (r'(<=|≤)\s*$', '<='), (r'(<)\s*$', '<'), (r'(>=|≥)\s*$', '>='), (r'\b(after|since|from)\s*$', '>=')]


def span(n):
    p = n['properties']; return p['CHAR_START'], p['CHAR_END']


SENTENCE_STATS = {'imposed': 0, 'fallback_guard': 0}


def add_sentence_boundaries(nlp, source_model='en_core_web_sm'):
    """F2e. Sentence boundaries from the production small-model parser, imposed on the trf pipeline before its parser.
    trf alone sometimes makes a paragraph break ("\\n\\n") or a non-breaking space its own sentence, which the frontend
    turns into an empty, inverted span (89 of 1,189 multi-source records failed). If the two tokenisations differ, a guard
    is used instead: whitespace never starts a sentence and the token after a line break always does."""
    import spacy
    from spacy.language import Language
    ref = spacy.load(source_model, exclude=['ner', 'lemmatizer', 'attribute_ruler', 'tagger', 'senter'])

    name = 'v4_sentence_boundaries'
    if not Language.has_factory(name):
        @Language.component(name)
        def _component(doc):
            other = ref(doc.text)
            if len(other) == len(doc) and all(a.text == b.text for a, b in zip(doc, other)):
                for a, b in zip(doc[1:], other[1:]): a.is_sent_start = bool(b.is_sent_start)
                SENTENCE_STATS['imposed'] += 1
            else:
                for i, t in enumerate(doc):
                    if i and t.is_space: t.is_sent_start = False
                    if t.is_space and '\n' in t.text and i + 1 < len(doc) and not doc[i + 1].is_space: doc[i + 1].is_sent_start = True
                SENTENCE_STATS['fallback_guard'] += 1
            return doc
    nlp.add_pipe(name, before='parser')


def make_builder(model='en_core_web_trf', software_dictionary=(), sm_sentences=True):
    from tpg_combined_v2 import graphs, security_v7 as v7
    from tpg.pipeline import TPGPipeline
    from tpg.passes.enrichment import DiscoursePass, EntityRelationPass
    from tpg.passes.security_relations import SecurityRelationsPass
    from tpg.schema.types import SECURITY_SCHEMA
    from tpg.frontends import security_frontend
    import tpg_security_product_v4 as v4
    if software_dictionary:
        security_frontend._SOFTWARE_NAMES.update(software_dictionary)

    class Pipeline(v4.ProductVersionSecurityPipeline):
        def __init__(self):
            TPGPipeline.__init__(self, frontend=v7.Frontend(model=model, schema=SECURITY_SCHEMA), schema=SECURITY_SCHEMA,
                                 passes=[DiscoursePass(), EntityRelationPass(), v7.TopicPass(), SecurityRelationsPass()])
            self.include_security_relations = True

    class Builder(graphs.Builder):
        def __init__(self):
            self.pipeline = Pipeline()
            assert self.pipeline.frontend.model_name == model, 'spaCy model did not load'
            imposed = sm_sentences and model != 'en_core_web_sm'
            if imposed: add_sentence_boundaries(self.pipeline.frontend.nlp)
            self.identity = {'frontend': f'v7 + {model}', 'dictionary_size': len(software_dictionary),
                             'sentence_boundaries': 'en_core_web_sm parser' if imposed or model == 'en_core_web_sm' else model}
    return Builder()


def renumber(g):
    """Contiguous node ids after removals; id references inside EXTRA (member_token_ids, sentence_id) are remapped with
    the production helper, and stats are recomputed with the production statistics()."""
    from tpg_combined_v2.graphs import shift_extra, statistics
    ids = {n['id']: i for i, n in enumerate(g['vertices'])}
    for x in g['vertices'] + g['edges']:
        if 'EXTRA' in x['properties']: x['properties']['EXTRA'] = shift_extra(x['properties']['EXTRA'], 0, ids, 0)
    for n in g['vertices']: n['id'] = ids[n['id']]
    for i, e in enumerate(g['edges']):
        e['outV'], e['inV'] = ids[e['outV']], ids[e['inV']]; e['id'] = f'e{i}'
    s = statistics(g)
    g['stats'].update(total_nodes=s['nodes'], total_edges=s['edges'], node_types=s['node_types'], edge_types=s['edge_types'])
    return g


PRODUCTISH = ('PRODUCT', 'ORG', 'WORK_OF_ART')
TRAIL = re.compile(r'(?:\s+(?:v|ver\.?|version))?[\s,(:\-]*$', re.I)


def fix_typing(g, log, product_to_software=False):
    """F2b. Security entities win over overlapping generic entities. A product-like generic entity that overlaps only a
    version ("GetSimpleCMS 3.4.0a") is trimmed to the part before the version and becomes SOFTWARE; one directly followed
    by a version becomes SOFTWARE. Optionally every remaining generic PRODUCT becomes SOFTWARE."""
    text = g['metadata']['source_text']
    ents = [n for n in g['vertices'] if n['label'] == 'ENTITY']
    typ = lambda n: n['properties'].get('ENTITY_TYPE')
    sec = [n for n in ents if typ(n) in SECURITY and typ(n) not in ('VERSION', 'HARDWARE_VERSION')]
    versions = [n for n in ents if typ(n) in ('VERSION', 'HARDWARE_VERSION')]
    same = lambda m, n: m['properties']['DOC_IDX'] == n['properties']['DOC_IDX'] and span(m)[0] < span(n)[1] and span(n)[0] < span(m)[1]
    drop, trimmed = set(), {}
    for n in ents:
        t = typ(n)
        if t not in GENERIC: continue
        if any(same(m, n) for m in sec):
            drop.add(n['id']); log['generic_dropped'] += 1; continue
        ov = [v for v in versions if same(v, n)]
        if not ov: continue
        a, b = span(n); cut = min(span(v)[0] for v in ov)
        end = a + len(TRAIL.sub('', text[a:max(a, cut)]))
        if t in PRODUCTISH and end - a >= 2 and any(ch.isalpha() for ch in text[a:end]) and not n['properties']['EXTRA'].get('crosses_sentence_boundary'):
            p = n['properties']; trimmed[n['id']] = ((a, b), (a, end))
            p['CHAR_END'], p['TEXT'], p['ENTITY_TYPE'] = end, text[a:end], 'SOFTWARE'
            p['EXTRA']['v4_retyped_from'] = f'{t}_trimmed_before_version'; log['generic_trimmed_to_software'] += 1
        else:
            drop.add(n['id']); log['generic_dropped'] += 1
    for n in ents:
        if n['id'] in drop or n['id'] in trimmed or typ(n) not in PRODUCTISH: continue
        a, b = span(n)
        if any(v['properties']['DOC_IDX'] == n['properties']['DOC_IDX'] and 0 <= span(v)[0] - b <= 3 and text[b:span(v)[0]].strip() in ('', 'v', 'V', 'version') for v in versions):
            n['properties']['ENTITY_TYPE'] = 'SOFTWARE'; n['properties']['EXTRA']['v4_retyped_from'] = 'generic_followed_by_version'
            log['generic_to_software'] += 1
        elif product_to_software and typ(n) == 'PRODUCT':
            n['properties']['ENTITY_TYPE'] = 'SOFTWARE'; n['properties']['EXTRA']['v4_retyped_from'] = 'PRODUCT'
            log['product_to_software'] += 1
    nodes = {n['id']: n for n in g['vertices']}
    keep = []
    for e in g['edges']:
        if e['outV'] in drop or e['inV'] in drop: continue
        for end_id, key in ((e['outV'], 'source_span'), (e['inV'], 'target_span')):
            if end_id in trimmed:
                ex = e['properties'].get('EXTRA', {})
                if ex.get(key) == list(trimmed[end_id][0]): ex[key] = list(trimmed[end_id][1])
        if e['label'] == 'BELONGS_TO' and e['outV'] in trimmed:
            (a, b), tok = trimmed[e['outV']][1], nodes[e['inV']]
            if not (span(tok)[0] < b and a < span(tok)[1]): continue
        keep.append(e)
    g['edges'] = keep
    g['vertices'] = [n for n in g['vertices'] if n['id'] not in drop]
    return g


def sentence_of(nodes_by_doc, n):
    a, b = span(n)
    for s in nodes_by_doc.get(n['properties']['DOC_IDX'], []):
        if span(s)[0] <= a and b <= span(s)[1]: return s
    return None


def fix_versions(g, log):
    """F3. Link unowned VERSION entities to the nearest preceding SOFTWARE entity in the same sentence."""
    text = g['metadata']['source_text']
    sents = {}
    for n in g['vertices']:
        if n['label'] == 'SENTENCE': sents.setdefault(n['properties']['DOC_IDX'], []).append(n)
    owned = {e['inV'] for e in g['edges'] if e['label'] == 'SEC_HAS_VERSION'}
    ents = [n for n in g['vertices'] if n['label'] == 'ENTITY']
    sw = [n for n in ents if n['properties'].get('ENTITY_TYPE') == 'SOFTWARE']
    for v in ents:
        if v['properties'].get('ENTITY_TYPE') != 'VERSION' or v['id'] in owned: continue
        s = sentence_of(sents, v)
        if s is None: continue
        def closed_paren(w):   # software inside a parenthesis that closes before the version, e.g. "(Linux, Windows) before build 1"
            seg = text[span(w)[1]:span(v)[0]]; return seg.count(')') > seg.count('(')
        cands = [w for w in sw if w['properties']['DOC_IDX'] == v['properties']['DOC_IDX'] and span(s)[0] <= span(w)[0]
                 and span(w)[1] <= span(v)[0] and span(v)[0] - span(w)[1] <= 80 and not closed_paren(w)]
        if not cands: continue
        w = max(cands, key=lambda n: span(n)[1])
        before, after = text[max(span(s)[0], span(v)[0] - 25):span(v)[0]], text[span(v)[1]:min(span(s)[1], span(v)[1] + 25)]
        op = next((o for pat, o in OPS if re.search(pat, before if not pat.startswith('^') else after, re.I)), 'mentioned_version')
        g['edges'].append({'id': 'new', 'outV': w['id'], 'inV': v['id'], 'label': 'SEC_HAS_VERSION', 'properties': {
            'ENTITY_REL_TYPE': 'HAS_VERSION', 'EXTRA': {
                'status': 'candidate', 'method': 'v4_nearest_preceding_software', 'version_operator': op, 'relation_kind': 'attribute',
                'polarity': 'unspecified', 'modality': 'unspecified', 'sentence_id': s['id'], 'source_span': list(span(w)), 'target_span': list(span(v)),
                'char_start': span(s)[0], 'char_end': span(s)[1], 'text': text[span(s)[0]:span(s)[1]], 'sent_idx': s['properties']['SENT_IDX'],
                'document_id': v['properties']['EXTRA']['document_id'], 'source_text_type': v['properties']['EXTRA']['source_text_type'],
                'source_text_types': v['properties']['EXTRA']['source_text_types'], 'graph_version': '2.1'}}})
        owned.add(v['id']); log['versions_linked'] += 1
    return g


def add_anchors(g, log):
    """F1. Link description security entities (and those of posts naming the target CVE) to the root, which stands for the target CVE."""
    root = next(n for n in g['vertices'] if n['label'] == 'DOCUMENT')
    target_docs = {n['properties']['DOC_IDX'] for n in g['vertices'] if n['label'] == 'ENTITY' and n['properties']['EXTRA'].get('target_cve')}
    existing = {(e['label'], e['inV']) for e in g['edges'] if e['label'].startswith('SEC_')}
    for n in g['vertices']:
        p = n['properties']; t = p.get('ENTITY_TYPE')
        if n['label'] != 'ENTITY' or t not in ANCHOR: continue
        if not (p['EXTRA'].get('source_text_type') == 'D' or p['DOC_IDX'] in target_docs): continue
        lab = ANCHOR[t]
        if (lab, n['id']) in existing: continue
        g['edges'].append({'id': 'new', 'outV': root['id'], 'inV': n['id'], 'label': lab, 'properties': {
            'ENTITY_REL_TYPE': lab.removeprefix('SEC_'), 'EXTRA': {
                'status': 'candidate', 'method': 'v4_target_anchor', 'anchor': 'target', 'relation_kind': 'record_attribute',
                'polarity': 'unspecified', 'modality': 'unspecified', 'target_span': list(span(n)),
                'document_id': p['EXTRA']['document_id'], 'source_text_type': p['EXTRA']['source_text_type'],
                'source_text_types': p['EXTRA']['source_text_types'], 'graph_version': '2.1'}}})
        log['anchor_edges'] += 1; log['anchor_' + lab] += 1
    return g


def check_anchors(g):
    nodes = {n['id']: n for n in g['vertices']}
    for e in g['edges']:
        if e['properties'].get('EXTRA', {}).get('method') != 'v4_target_anchor': continue
        a, b = nodes[e['outV']], nodes[e['inV']]
        assert a['label'] == 'DOCUMENT' and b['label'] == 'ENTITY' and ANCHOR[b['properties']['ENTITY_TYPE']] == e['label']
        assert e['properties']['EXTRA']['target_span'] == list(span(b))


def build_v4(builder, key, entry, log, product_to_software=False):
    from tpg_combined_quality_v1 import reviewed_correction as repair
    from tpg_combined_v2.validation import validate
    g = repair.correct(builder.build(key, entry))          # production v7 + v8 with the chosen spaCy model
    g = renumber(fix_versions(renumber(fix_typing(g, log, product_to_software)), log))
    validate(entry, g)                                     # project validator: typing and version fixes must pass
    g = renumber(add_anchors(g, log)); check_anchors(g)
    g['metadata']['v4'] = {'fixes': ['F2a spaCy model', 'F2b typing precedence and trimming', 'F3 version owner', 'F1 target anchor']
                           + (['F2d PRODUCT to SOFTWARE'] if product_to_software else []), 'frontend': builder.identity}
    return g
