"""TPG v5 builder: v4 (v4_builder.py) plus a rebuilt security layer (security ENTITY nodes and SEC_* relations).

Why. The census (experiments/09_security_relations/census.py) showed that the production security-relations pass
(tpg/passes/security_relations.py) emits, in 400 descriptions, only SOFTWARE -> VERSION edges: six of its ten rules need a
CVE_ID mention in the same sentence (1% of descriptions have one) and the other rules need the attack vector to be the
grammatical subject of a verb, which NVD phrasing never does ("allows remote attackers to execute ..."). Every VULN_TYPE,
IMPACT, ATTACK_VECTOR, REMEDIATION and CODE_ELEMENT node had no security edge. In posts, the v4 target anchor attached
every entity of a post that names the target, including the other CVEs of roundup advisories, to the target.

Stages (rule-based and deterministic; production code is imported read-only and not modified):
  S0  sentences: a sentence may start only after terminal punctuation, a line break or a bullet (small-model boundaries
      otherwise). Splits such as "SIMATIC WinCC V16 | (All versions < V16 Update 5)" separated products from versions.
  S1  security entities
      a  access words ("remote", "local", "network", "physical", "adjacent") are kept only when they describe access: an
         actor ("remote attackers", "local authenticated users", extended over it), an access setting ("physical access",
         "on the local host", "network packets"), an impact they qualify ("local privilege escalation", "remote code
         execution"; access -SEC_CAUSES-> impact) or a sentence-final "launched remote". Dropped otherwise ("read local
         files"). Every attack vector gets a role (access, actor or means) and access words a CVSS access class (N, A, L, P).
         Bare actor nouns in an enabling frame ("allows attackers to ...") become actor nodes.
      b  weakness phrases: CWE-style heads ("Improper ...", "Insufficient ...", "Missing ...") and named weaknesses
         ("type confusion", "request smuggling", "open redirect", ...) become VULN_TYPE with a CWE family.
      c  impact nouns missing from the rules ("escalation of privilege", "unauthorized access", ...).
      d  means: "crafted / malicious / malformed <noun>" becomes ATTACK_VECTOR with role means.
      e  code elements: "the <name> parameter/function/method/...", file paths, file names and calls.
      f  impact verb phrases: an impact verb with its object ("read local files", "obtain sensitive information") when an
         enabling context holds (allow/permit/enable/lead..., or an attacker subject).
  S3  scope: each security entity is attributed to the CVE(s) it is about. Descriptions: the target. Posts and linked
      pages: the CVE whose segment covers the entity. Segments follow the advisory layouts seen in the data: trailing
      lists ("... in libxml2 (CVE-2021-3518)"), leading headers ("CVEID: CVE-2021-0092 Description: ..."), titles
      ("Crafter CMS command execution | CVE-2021-23267") and inline mentions (the sentence). In a sentence naming several
      CVEs, each list item ("1. CVE-A (critical) 2. CVE-B (low)", "* busybox CVE-A * openssl CVE-B") belongs to its CVE;
      without item marks only a CVE that opens its clause owns the text up to the next CVE, otherwise nothing is scoped.
      A CVE after "a different vulnerability than", "incomplete fix for", "similar to" ... is a reference and owns no text.
      A document that names one CVE is about that CVE; a document that names no CVE, and an advisory overview before its
      first CVE, are left unscoped (attributing the overview to the target matched NVD less often than chance on the
      development folds).
  S2  in-sentence relations from the dependency parse, each with sentence and predicate evidence (project validator):
      enable frame   "<weakness> allows <actor> to <impact>"     actor -SEC_CAUSES-> impact, weakness -SEC_CAUSES-> impact,
                                                                actor -SEC_THREATENS-> software that is the verb's object or
                                                                attached to it by on/in/of/within/against; a language is a
                                                                product only before a product word ("Java SE", not "PHP files")
      actor subject  "<actor> can <impact>"                      actor -SEC_CAUSES-> impact; preconditions are skipped
                                                                ("who has gained", "already", "must first", "if ... can")
      means          "<impact|weakness> via <means|code>"        impact/weakness -SEC_EXPLOITED_BY-> means/code element
      location       "<weakness|impact|code> in <code|software>" -SEC_LOCATED_IN-> (not to a code host: "in GitHub repository x/y")
      fix version    "<upgrade to|fixed in> <version>"           remediation -SEC_HAS_VERSION-> version (role fixed)
      classification "<weakness> (CWE-79)"                       weakness -SEC_CLASSIFIED_AS-> CWE
      CVE segment    "CVE-X: <weakness> in <software>"           CVE mention -SEC_*-> entity in its segment (anchor target/other)
  S4  canonical concepts: mentions of one product, weakness family, impact class, attack-vector class, code element or
      CVE become one CONCEPT node, linked by ENTITY_REL (ENTITY_REL_TYPE MENTION_OF, an existing edge label). Record
      links go from the root (the target CVE) to concepts with a target-scoped mention, and from each other-CVE concept
      to the concepts scoped to that CVE: SOFTWARE AFFECTS, VULN_TYPE/CWE_ID CLASSIFIED_AS, IMPACT CAUSES, ATTACK_VECTOR
      EXPLOITED_BY, REMEDIATION MITIGATED_BY, SEVERITY HAS_SEVERITY, CODE_ELEMENT USES_FUNCTION (production schema).
      Mentions of the target CVE are linked to the root.
The project validator runs after S0-S3 (every new entity and edge lies inside one sentence); S4 has its own checks.
"""
import collections, re
import v4_builder as V
from v4_builder import span, renumber

RECORD = {'SOFTWARE': 'SEC_AFFECTS', 'VULN_TYPE': 'SEC_CLASSIFIED_AS', 'CWE_ID': 'SEC_CLASSIFIED_AS', 'IMPACT': 'SEC_CAUSES',
          'ATTACK_VECTOR': 'SEC_EXPLOITED_BY', 'REMEDIATION': 'SEC_MITIGATED_BY', 'SEVERITY': 'SEC_HAS_SEVERITY',
          'CODE_ELEMENT': 'SEC_USES_FUNCTION'}
SECURITY = V.SECURITY
HY = str.maketrans({c: '-' for c in '‐‑‒–—'})
def cve_key(s): return s.strip().translate(HY).upper()
def norm(s): return ' '.join(re.sub(r'[^a-z0-9]+', ' ', s.lower()).split())


# ---------------------------------------------------------------- S0 sentence boundaries
TERMINAL = set('.!?;:')
BULLETS = {'*', '•', '-', '–', '—', '·', '>', '#', '|'}
MERGE_STATS = collections.Counter()


def add_sentence_merge(nlp):
    from spacy.language import Language
    name = 'v5_sentence_merge'
    if not Language.has_factory(name):
        @Language.component(name)
        def _merge(doc):
            for i in range(1, len(doc)):
                t = doc[i]
                if not t.is_sent_start or t.is_space: continue
                j = i - 1
                while j >= 0 and doc[j].is_space: j -= 1
                if j < 0: continue
                gap = doc[j].whitespace_ + ''.join(x.text_with_ws for x in doc[j + 1:i])
                q = doc[j].text
                if '\n' in gap or t.text in BULLETS or q in BULLETS or q[-1] in TERMINAL: continue
                if q in (')', ']', '"', "'", '”', '’', '*') and j > 0 and doc[j - 1].text[-1:] in TERMINAL: continue
                t.is_sent_start = False; MERGE_STATS['merged'] += 1
            return doc
    if 'v4_sentence_boundaries' in nlp.pipe_names: nlp.add_pipe(name, after='v4_sentence_boundaries')
    else: nlp.add_pipe(name, before='parser')


def make_builder(model='en_core_web_trf', software_dictionary=(), merge_sentences=True):
    b = V.make_builder(model, software_dictionary)
    if merge_sentences:
        add_sentence_merge(b.pipeline.frontend.nlp)
        b.identity['sentence_boundaries'] += ' + v5 merge (starts only after terminal punctuation, line breaks or bullets)'
    return b


# ---------------------------------------------------------------- graph index
class Index:
    def __init__(self, g):
        self.g, self.text = g, g['metadata']['source_text']
        self.nodes = {n['id']: n for n in g['vertices']}
        self.toks = {i: n for i, n in self.nodes.items() if n['label'] == 'TOKEN'}
        self.head, self.kids = {}, collections.defaultdict(list)
        self.members = collections.defaultdict(list)
        self.sent_of = {}
        for e in g['edges']:
            if e['label'] == 'DEP' and e['outV'] in self.toks and e['inV'] in self.toks:
                d = e['properties'].get('DEP_LABEL')
                self.head[e['inV']] = (e['outV'], d); self.kids[e['outV']].append((e['inV'], d))
            elif e['label'] == 'BELONGS_TO' and e['inV'] in self.toks:
                self.members[e['outV']].append(e['inV'])
            elif e['label'] == 'CONTAINS' and self.nodes[e['outV']]['label'] == 'SENTENCE':
                self.sent_of[e['inV']] = e['outV']
        self.sents = collections.defaultdict(list)
        for n in g['vertices']:
            if n['label'] == 'SENTENCE': self.sents[n['properties']['DOC_IDX']].append(n)
        for v in self.sents.values(): v.sort(key=span)
        self.tok_doc = collections.defaultdict(list)
        for t in self.toks.values(): self.tok_doc[t['properties']['DOC_IDX']].append(t)
        for v in self.tok_doc.values(): v.sort(key=span)
        self.ents = [n for n in g['vertices'] if n['label'] == 'ENTITY']

    def typ(self, i): return self.nodes[i]['properties'].get('ENTITY_TYPE')
    def lem(self, i): p = self.toks[i]['properties']; return (p.get('LEMMA') or p['TEXT']).lower()
    def word(self, i): return self.toks[i]['properties']['TEXT'].lower()
    def pos(self, i): return self.toks[i]['properties'].get('POS')

    def sentence_at(self, d, a, b):
        return next((s for s in self.sents.get(d, []) if span(s)[0] <= a and b <= span(s)[1]), None)

    def tokens_in(self, d, a, b):
        return [t['id'] for t in self.tok_doc.get(d, []) if span(t)[0] < b and a < span(t)[1] and not t['properties']['TEXT'].isspace()]

    def subtree(self, i, stop=()):
        out, stack = set(), [i]
        while stack:
            k = stack.pop()
            if k in out: continue
            out.add(k); stack += [c for c, d in self.kids[k] if c not in stop]
        return out

    def head_token(self, ent_id):
        m = self.members.get(ent_id) or []
        if not m: return None
        ms = set(m)
        tops = [t for t in m if self.head.get(t, (None,))[0] not in ms]
        return max(tops or m, key=lambda t: span(self.toks[t])[0])

    def overlaps(self, d, a, b, types):
        return [n for n in self.ents if n['properties']['DOC_IDX'] == d and n['properties'].get('ENTITY_TYPE') in types
                and span(n)[0] < b and a < span(n)[1]]

    def entity_of_token(self):
        m = collections.defaultdict(list)
        for n in self.ents:
            for t in self.members.get(n['id'], ()): m[t].append(n['id'])
        return m


def new_entity(g, ix, d, a, b, etype, domain, method, conf=0.75, extra=None):
    """An ENTITY inside one sentence, with CONTAINS from its sentence and BELONGS_TO to its tokens (as production)."""
    s = ix.sentence_at(d, a, b)
    toks = ix.tokens_in(d, a, b)
    if s is None or not toks: return None
    t0 = ix.toks[toks[0]]['properties']
    prov = {k: t0['EXTRA'][k] for k in ('document_id', 'source_text_type', 'source_text_types')}
    nid = max(n['id'] for n in g['vertices']) + 1
    node = {'id': nid, 'label': 'ENTITY', 'properties': {
        'TEXT': ix.text[a:b], 'ENTITY_TYPE': etype, 'SENT_IDX': t0['SENT_IDX'], 'DOC_IDX': d, 'PARA_IDX': t0['PARA_IDX'],
        'TOKEN_IDX': 0, 'CHAR_START': a, 'CHAR_END': b, 'DOMAIN_TYPE': domain, 'CONFIDENCE': conf, 'SOURCE': 'v5_security_rules',
        'EXTRA': {'span_available': True, **prov, 'target_cve': False, 'v5_method': method, **(extra or {})}}}
    g['vertices'].append(node); ix.nodes[nid] = node; ix.ents.append(node)
    g['edges'].append({'id': 'new', 'outV': s['id'], 'inV': nid, 'label': 'CONTAINS', 'properties': {'EXTRA': dict(prov)}})
    for t in toks: g['edges'].append({'id': 'new', 'outV': nid, 'inV': t, 'label': 'BELONGS_TO', 'properties': {'EXTRA': dict(prov)}})
    ix.members[nid] = toks; ix.sent_of[nid] = s['id']
    return node


def extend_entity(g, ix, n, a, b):
    d = n['properties']['DOC_IDX']; s = ix.sentence_at(d, a, b)
    if s is None or s['id'] != ix.sent_of.get(n['id']): return False
    old = list(span(n)); p = n['properties']
    p['CHAR_START'], p['CHAR_END'], p['TEXT'] = a, b, ix.text[a:b]
    have = set(ix.members[n['id']]); prov = {k: p['EXTRA'][k] for k in ('document_id', 'source_text_type', 'source_text_types')}
    for t in ix.tokens_in(d, a, b):
        if t not in have:
            g['edges'].append({'id': 'new', 'outV': n['id'], 'inV': t, 'label': 'BELONGS_TO', 'properties': {'EXTRA': dict(prov)}})
            ix.members[n['id']].append(t)
    for e in g['edges']:
        ex = e['properties'].get('EXTRA', {})
        if e['outV'] == n['id'] and ex.get('source_span') == old: ex['source_span'] = [a, b]
        if e['inV'] == n['id'] and ex.get('target_span') == old: ex['target_span'] = [a, b]
    return True


def drop_nodes(g, ix, drop):
    g['vertices'] = [n for n in g['vertices'] if n['id'] not in drop]
    g['edges'] = [e for e in g['edges'] if e['outV'] not in drop and e['inV'] not in drop]
    ix.ents = [n for n in ix.ents if n['id'] not in drop]
    for i in drop: ix.nodes.pop(i, None)
    return g


# ---------------------------------------------------------------- S1a attack vectors
BARE_AV = {'remote', 'local', 'network', 'physical', 'adjacent'}
ACTOR_NOUNS = {'attacker', 'attackers', 'user', 'users', 'adversary', 'adversaries', 'actor', 'actors', 'hacker', 'hackers',
               'administrator', 'administrators', 'admin', 'admins', 'party', 'parties', 'client', 'clients', 'person', 'persons'}
ACTOR_ADJ = {'authenticated', 'unauthenticated', 'privileged', 'unprivileged', 'low-privileged', 'high-privileged', 'non-privileged',
             'malicious', 'anonymous', 'guest', 'logged-in', 'threat', 'context-dependent', 'man-in-the-middle', 'proximate'}
ACCESS_NOUNS = {'access', 'network', 'networks', 'attack', 'attacks', 'exploitation', 'vector', 'vectors', 'context', 'console',
                'login', 'logon', 'shell', 'proximity', 'presence', 'connection', 'connections', 'interface', 'position', 'host', 'machine',
                'computer', 'device', 'request', 'requests', 'packet', 'packets', 'traffic', 'socket', 'sockets', 'port', 'ports', 'protocol',
                'segment', 'sniffing', 'adjacent', 'exploit', 'exploits', 'exploitable'}
QUALIFIED = {'code', 'command', 'commands', 'privilege', 'privileges', 'escalation', 'elevation', 'information', 'denial', 'dos',
             'execution', 'root', 'takeover', 'compromise', 'crash', 'arbitrary', 'buffer', 'stack', 'heap', 'memory', 'unauthorized',
             'sql', 'xss', 'cross-site', 'authentication', 'authorization', 'bypass', 'spoofing', 'disclosure', 'escape'}
FINAL_ACCESS = re.compile(r'\b(attack|attacks|exploit|exploited|exploitable|launched|initiated|performed|done|carried out|triggered|accessible|reachable)\b[^.;]{0,40}$', re.I)
NETWORK_PRECEDE = re.compile(r'\b(via|over|across|from|through|on)\s+(the\s+|a\s+)?$', re.I)
ACCESS_CLASS = {'remote': 'N', 'network': 'N', 'adjacent_network': 'A', 'local': 'L', 'physical': 'P'}
ROLE = {'remote': 'access', 'network': 'access', 'adjacent_network': 'access', 'local': 'access', 'physical': 'access',
        'attacker': 'actor', 'user_input': 'means', 'crafted_input': 'means', 'malicious_input': 'means'}
WORDS3 = re.compile(r'[\s-]*([A-Za-z][A-Za-z-]*)(?:\s+([A-Za-z][A-Za-z-]*))?(?:\s+([A-Za-z][A-Za-z-]*))?')


def fix_attack_vectors(g, ix, log):
    text, drop = ix.text, set()
    for n in [m for m in ix.ents if m['properties'].get('ENTITY_TYPE') == 'ATTACK_VECTOR']:
        p = n['properties']; a, b = span(n); word = p['TEXT'].lower(); ex = p['EXTRA']
        if word in BARE_AV:
            m = WORDS3.match(text[b:b + 60])
            w = [(x or '').lower() for x in m.groups()] if m else ['', '', '']
            ends = [b + m.end(k) if m and m.group(k) else None for k in (1, 2, 3)]
            new_end = None
            if w[0] in ACTOR_NOUNS: new_end = ends[0]
            elif w[0] in ACTOR_ADJ and w[1] in ACTOR_NOUNS: new_end = ends[1]
            elif w[0] in ACTOR_ADJ and w[1] in ACTOR_ADJ and w[2] in ACTOR_NOUNS: new_end = ends[2]
            qualifies = new_end is None and w[0] in QUALIFIED
            final = new_end is None and bool(re.match(r'\s*([.,;:)]|$)', text[b:b + 2])) and bool(FINAL_ACCESS.search(text[max(0, a - 60):a]))
            keep = new_end is not None or qualifies or final or w[0] in ACCESS_NOUNS or w[0].endswith('-based') or \
                (w[0] in ACTOR_ADJ and w[1] in ACCESS_NOUNS) or (word == 'network' and bool(NETWORK_PRECEDE.search(text[max(0, a - 30):a])))
            if qualifies: ex['av_qualifies_impact'] = True
            if word == 'adjacent' and new_end is None and w[0] not in ('network', 'networks', 'access'): keep = False
            if not keep:
                drop.add(n['id']); log['s1a_bare_access_dropped'] += 1; continue
            clash = [o for o in ix.overlaps(p['DOC_IDX'], a, new_end or b, SECURITY) if o['id'] != n['id']]
            if new_end and not clash and extend_entity(g, ix, n, a, new_end):
                ex['v5_extended_from'] = word; log['s1a_access_extended_over_actor'] += 1
            else: log['s1a_bare_access_kept'] += 1
        dom = p.get('DOMAIN_TYPE')
        ex['av_role'] = ROLE.get(dom, 'means' if dom and 'input' in dom else 'actor')
        if dom in ACCESS_CLASS: ex['cvss_av'] = ACCESS_CLASS[dom]
        ex['av_actor'] = ex['av_role'] == 'actor' or bool(re.search(r'\b(attackers?|users?|adversar\w*|hackers?|actors?|admins?)\b', p['TEXT'], re.I))
    return drop_nodes(g, ix, drop)


ACTOR_LEMMAS = {'attacker', 'user', 'adversary', 'hacker', 'actor', 'administrator', 'admin'}
ACTOR_ENABLERS = {'allow', 'permit', 'enable', 'let', 'help'}


def add_actors(g, ix, log):
    """S1a'. A bare actor noun in an enabling frame ("allows attackers to execute ...", "an attacker can ...") becomes an
    ATTACK_VECTOR with role actor (no access class), so the actor -> impact relation has an endpoint."""
    etok = ix.entity_of_token()
    for i in list(ix.toks):
        if ix.lem(i) not in ACTOR_LEMMAS or ix.pos(i) not in ('NOUN', 'PROPN') or etok.get(i): continue
        h = ix.head.get(i)
        if not h: continue
        hid, d = h
        frame = (d in ('dobj', 'dative') and ix.lem(hid) in ACTOR_ENABLERS) or \
                (d in ('nsubj', 'nsubjpass') and (ix.lem(hid) in VERB_CLASS or ix.lem(hid) in ('be', 'able', 'can')
                                                   or (ix.head.get(hid, (None, ''))[1] in ('ccomp', 'xcomp') and ix.lem(ix.head[hid][0]) in ACTOR_ENABLERS)))
        if not frame: continue
        mods = [c for c, dd in ix.kids[i] if dd in ('amod', 'compound') and span(ix.toks[c])[0] < span(ix.toks[i])[0]]
        a = min([span(ix.toks[c])[0] for c in mods] + [span(ix.toks[i])[0]]); b = span(ix.toks[i])[1]
        d0 = ix.toks[i]['properties']['DOC_IDX']
        if ix.overlaps(d0, a, b, SECURITY): continue
        if new_entity(g, ix, d0, a, b, 'ATTACK_VECTOR', 'attacker', 'v5_actor', conf=0.7, extra={'av_role': 'actor', 'av_actor': True}):
            log['s1a_actor_noun'] += 1
    return g


# ---------------------------------------------------------------- S1b weakness phrases
WEAK_HEAD = (r'\b(?:Improper(?:ly)?|Insufficient(?:ly)?|Incorrect(?:ly)?|Missing|Inappropriate|Uncontrolled|Unrestricted|Insecure|'
             r'Inadequate|Excessive|Unchecked|Uninitiali[sz]ed|Unquoted|Unprotected|Unvalidated|Incomplete|Exposure of|'
             r'Use of|Lack of|Absence of|Reliance on|Externally[- ]controlled|Cleartext|Plaintext|Overly permissive|Permissive|Unsafe)')
STOP = {'in', 'within', 'for', 'on', 'at', 'when', 'that', 'which', 'allows', 'allow', 'allowed', 'could', 'may', 'can', 'might',
        'via', 'by', 'through', 'the', 'a', 'an', 'this', 'these', 'vulnerability', 'vulnerabilities', 'issue', 'issues', 'flaw',
        'bug', 'leads', 'lead', 'leading', 'results', 'result', 'resulting', 'causes', 'cause', 'exists', 'exist', 'was', 'were',
        'is', 'are', 'has', 'have', 'had', 'affecting', 'affects', 'affect', 'from', 'with', 'and', 'or', 'to', 'as', 'if',
        'where', 'while', 'because', 'due', 'some', 'certain', 'its', 'their', 'his', 'her', 'it', 'there', 'be', 'any', 'all'}
WEAK_RE = re.compile(WEAK_HEAD + r"((?:[\s-]+[A-Za-z][A-Za-z'/-]*){1,7})")
WORD_RE = re.compile(r"[A-Za-z][A-Za-z'/-]*")
NAMED_WEAKNESS = {
    r'type confusion': 'CWE-843', r'(?:http )?request smuggling': 'CWE-444', r'open redirect(?:ion)?': 'CWE-601',
    r'xml external entit(?:y|ies)(?: \(xxe\))?|xxe': 'CWE-611', r'(?:insecure |unsafe )?deserialization(?: of untrusted data)?': 'CWE-502',
    r'hard-?coded (?:credentials?|passwords?|(?:cryptographic )?keys?|secrets?|tokens?)': 'CWE-798', r'clickjacking': 'CWE-1021',
    r'session fixation': 'CWE-384', r'crlf injection': 'CWE-93', r'(?:http )?header injection': 'CWE-113',
    r'(?:os )?command injection': 'CWE-77', r'argument injection': 'CWE-88', r'(?:server-side )?template injection|ssti': 'CWE-1336',
    r'expression language injection': 'CWE-917', r'prototype pollution': 'CWE-1321', r'redos|regular expression denial of service': 'CWE-1333',
    r'memory leak': 'CWE-401', r'resource leak': 'CWE-772', r'uncontrolled recursion': 'CWE-674', r'divide[- ]by[- ]zero|division by zero': 'CWE-369',
    r'null pointer dereference|null dereference|null-pointer dereference': 'CWE-476',
    r'(?:heap|stack)[- ](?:based )?buffer (?:overflow|over-?read|underflow)': 'CWE-119', r'buffer (?:underflow|underrun|overrun)': 'CWE-119',
    r'out[- ]of[- ]bounds (?:memory )?read': 'CWE-125', r'out[- ]of[- ]bounds (?:memory )?write': 'CWE-787',
    r'out[- ]of[- ]bounds (?:memory )?access': 'CWE-119', r'integer underflow': 'CWE-191', r'integer overflow': 'CWE-190',
    r'time[- ]of[- ]check[- ]time[- ]of[- ]use|toctou': 'CWE-367', r'xss': 'CWE-79', r'csrf|xsrf': 'CWE-352',
    r'ssrf': 'CWE-918', r'sqli': 'CWE-89', r'local file inclusion|lfi': 'CWE-98', r'remote file inclusion|rfi': 'CWE-98',
    r'file inclusion': 'CWE-98', r'unrestricted (?:file )?upload': 'CWE-434', r'arbitrary file upload': 'CWE-434',
    r'insecure direct object reference|idor': 'CWE-639', r'mass assignment': 'CWE-915', r'zip slip': 'CWE-22',
    r'symlink (?:attack|following)|link following': 'CWE-59', r'dangling pointer': 'CWE-825', r'heap corruption': 'CWE-787',
    r'use of uninitiali[sz]ed (?:memory|variable|pointer|value|resource)': 'CWE-457', r'(?:csv|formula) injection': 'CWE-1236',
    r'html injection': 'CWE-80', r'log injection': 'CWE-117', r'xpath injection': 'CWE-643', r'nosql injection': 'CWE-943',
    r'broken access control': 'CWE-284', r'information exposure': 'CWE-200', r'stack exhaustion': 'CWE-674',
    r'improper authentication': 'CWE-287', r'use[- ]after[- ]free': 'CWE-416', r'double free': 'CWE-415', r'race condition': 'CWE-362',
    r'path traversal|directory traversal': 'CWE-22', r'cross[- ]site scripting': 'CWE-79', r'cross[- ]site request forgery': 'CWE-352',
    r'server[- ]side request forgery': 'CWE-918', r'sql injection': 'CWE-89', r'code injection': 'CWE-94', r'ldap injection': 'CWE-90',
    r'format string': 'CWE-134', r'buffer overflow': 'CWE-119', r'buffer over-?read': 'CWE-125', r'heap overflow': 'CWE-122',
    r'stack overflow': 'CWE-121', r'memory corruption': 'CWE-119', r'improper input validation': 'CWE-20',
    r'missing authori[sz]ation': 'CWE-862', r'improper access control': 'CWE-284', r'improper authori[sz]ation': 'CWE-285',
    r'missing authentication': 'CWE-306'}
NAMED_RE = [(re.compile(r'\b(?:' + k + r')\b', re.I), v) for k, v in NAMED_WEAKNESS.items()]
WEAK_FAMILY = [(re.compile(k, re.I), v) for k, v in [  # CWE-style heads -> CWE (checked in order)
    (r'neutrali[sz]ation of .*web page|cross.site scripting', 'CWE-79'), (r'neutrali[sz]ation of .*sql', 'CWE-89'),
    (r'neutrali[sz]ation of .*command', 'CWE-78'), (r'limitation of a pathname|pathname', 'CWE-22'),
    (r'restriction of operations within the bounds|bounds', 'CWE-119'), (r'input validation|validation of (?:input|data|array index)', 'CWE-20'),
    (r'access control', 'CWE-284'), (r'authori[sz]ation', 'CWE-285'), (r'authentication', 'CWE-287'), (r'privilege', 'CWE-269'),
    (r'certificate', 'CWE-295'), (r'encryption|crypt', 'CWE-327'), (r'permission', 'CWE-276'), (r'resource consumption|resource exhaustion', 'CWE-400'),
    (r'release of memory|memory release', 'CWE-401'), (r'sensitive information|exposure of', 'CWE-200'), (r'link resolution|symbolic link', 'CWE-59'),
    (r'search path|uncontrolled search', 'CWE-427'), (r'check(?:ing)? for unusual|exceptional condition', 'CWE-754'),
    (r'cleanup|clean up', 'CWE-404'), (r'initiali[sz]', 'CWE-665'), (r'policy enforcement', 'CWE-693'), (r'implementation', 'CWE-358'),
    (r'data validation', 'CWE-20'), (r'synchroni[sz]ation|locking', 'CWE-667'), (r'cleartext|plaintext', 'CWE-319'),
    (r'request forgery', 'CWE-352'), (r'session', 'CWE-613'), (r'logging|log', 'CWE-532'), (r'randomness|random', 'CWE-330')]]


def weakness_family(phrase):
    t = phrase.lower().strip()
    if re.fullmatch(r'cwe-\d+', t): return t.upper()
    for rx, cwe in NAMED_RE:
        if rx.search(t): return cwe
    for rx, cwe in WEAK_FAMILY:
        if rx.search(t): return cwe
    return 'weakness:' + norm(phrase)


def add_weakness_phrases(g, ix, log):
    text = ix.text
    for d, sents in ix.sents.items():
        for s in sents:
            a0, b0 = span(s); st = text[a0:b0]; found = []
            for m in WEAK_RE.finditer(st):
                ends = []
                for k, w in enumerate(WORD_RE.finditer(m.group(0))):
                    lw = w.group(0).lower()
                    if k > 0 and lw in STOP: break
                    if k > 0 and lw == 'of':
                        nxt = re.match(r"\s+([A-Za-z][A-Za-z'/-]*)", m.group(0)[w.end():])
                        if not nxt or nxt.group(1).lower() in STOP: break
                    ends.append(w.end())
                if len(ends) >= 2 and m.group(0)[:ends[-1]].split()[-1].lower() != 'of':
                    found.append((a0 + m.start(), a0 + m.start() + ends[-1], 'cwe_style_head'))
            for rx, cwe in NAMED_RE:
                for m in rx.finditer(st): found.append((a0 + m.start(), a0 + m.end(), 'named_weakness'))
            found.sort(key=lambda x: (x[0], -(x[1] - x[0])))
            for a, b, how in found:
                if ix.overlaps(d, a, b, {'VULN_TYPE', 'CWE_ID', 'CVE_ID', 'SOFTWARE', 'VERSION', 'IMPACT'}): continue
                if how == 'named_weakness':     # a named weakness wins over a code element inside it ("Use After Free")
                    inner = [c for c in ix.overlaps(d, a, b, {'CODE_ELEMENT'}) if span(c)[0] >= a and span(c)[1] <= b]
                    if inner: g = drop_nodes(g, ix, {c['id'] for c in inner}); log['s1b_code_inside_weakness_dropped'] += len(inner)
                n = new_entity(g, ix, d, a, b, 'VULN_TYPE', None, 'v5_weakness_' + how)
                if n is None: continue
                n['properties']['DOMAIN_TYPE'] = weakness_family(n['properties']['TEXT'])
                log['s1b_weakness_' + how] += 1
    weak = [n for n in ix.ents if n['properties'].get('ENTITY_TYPE') == 'VULN_TYPE']
    drop = {c['id'] for c in ix.ents if c['properties'].get('ENTITY_TYPE') == 'CODE_ELEMENT'
            and any(w['properties']['DOC_IDX'] == c['properties']['DOC_IDX'] and span(w)[0] < span(c)[1] and span(c)[0] < span(w)[1] for w in weak)}
    if drop: g = drop_nodes(g, ix, drop); log['s1b_code_inside_weakness_dropped'] += len(drop)
    for n in ix.ents:     # CWE family for every weakness (production ones included), used by concepts and scoring
        if n['properties'].get('ENTITY_TYPE') == 'VULN_TYPE':
            n['properties']['EXTRA']['cwe_family'] = weakness_family(n['properties']['TEXT'])
    return g


# ---------------------------------------------------------------- S1c impact nouns
IMPACT_NOUNS = [(re.compile(k, re.I), v) for k, v in [
    (r'\b(?:escalation|elevation) of privileges?\b', 'privesc'), (r'\bprivileges? escalation\b', 'privesc'),
    (r'\bunauthori[sz]ed access\b', 'unauthorized_access'), (r'\baccount takeover\b', 'privesc'), (r'\bsession hijacking\b', 'privesc'),
    (r'\barbitrary file (?:read|reading|disclosure|download)s?\b', 'info_disclosure'),
    (r'\barbitrary file (?:write|writing|deletion|overwrite|creation|modification)s?\b', 'integrity'),
    (r'\b(?:sensitive )?information (?:disclosure|leakage|exposure)\b', 'info_disclosure'), (r'\bdisclosure of (?:sensitive )?information\b', 'info_disclosure'),
    (r'\bdata (?:manipulation|tampering|modification|corruption|loss)\b', 'integrity'), (r'\bcode execution\b', 'rce'),
    (r'\bcommand execution\b', 'rce'), (r'\bsystem compromise\b', 'privesc'), (r'\bservice (?:crash|outage|disruption)\b', 'dos'),
    (r'\b(?:application|system|server|process|browser|kernel) (?:crash|hang|panic|reboot)\b', 'dos'), (r'\bkernel panic\b', 'dos'),
    (r'\bcpu (?:exhaustion|consumption)\b', 'dos'), (r'\bmemory (?:exhaustion|consumption)\b', 'dos'), (r'\bspoofing\b', 'spoofing'),
    (r'\bsecurity (?:feature |restriction )?bypass\b', 'auth_bypass'), (r'\bsandbox (?:escape|bypass)\b', 'privesc')]]


def add_impact_nouns(g, ix, log):
    text = ix.text
    for d, sents in ix.sents.items():
        for s in sents:
            a0, b0 = span(s); st = text[a0:b0]
            for rx, cls in IMPACT_NOUNS:
                for m in rx.finditer(st):
                    a, b = a0 + m.start(), a0 + m.end()
                    if ix.overlaps(d, a, b, {'IMPACT', 'VULN_TYPE', 'CVE_ID', 'CWE_ID'}): continue
                    if new_entity(g, ix, d, a, b, 'IMPACT', cls, 'v5_impact_noun'): log['s1c_impact_noun'] += 1
    return g


# ---------------------------------------------------------------- S1d means
MEANS_RE = re.compile(r"\b(?:specially[- ]crafted|maliciously[- ]crafted|crafted|malicious|malformed|specially[- ]designed|forged|spoofed|"
                      r"manipulated|tampered|attacker[- ]controlled|attacker[- ]supplied|user[- ]supplied|user[- ]controlled|untrusted)"
                      r"((?:\s+(?!(?:via|to|and|or|the|a|an|by|which|that|in|on|with|from|for|into|of|is|are|was|were|can|could|may|might|allows?)\b)[\w./'-]+){0,3})\s+(requests?|packets?|files?|urls?|uris?|links?|pages?|web ?pages?|messages?|input|inputs|"
                      r"payloads?|documents?|images?|archives?|e-?mails?|headers?|cookies?|query|queries|strings?|data|responses?|"
                      r"applications?|apps?|scripts?|websites?|sites?|certificates?|frames?|traffic|commands?|programs?|values?|"
                      r"parameters?|arguments?|objects?|fonts?|videos?|audio|media|zip|pdf|html|xml|json|yaml|sql|calls?|binaries|binary|"
                      r"extensions?|plugins?|projects?|repositor(?:y|ies)|configuration|config|database|tokens?|jwts?)\b", re.I)


def means_class(t):
    t = t.lower()
    return 'malicious_input' if re.match(r'(malicious|attacker)', t) else 'user_input' if re.match(r'(user|untrusted)', t) else 'crafted_input'


def add_means(g, ix, log):
    text = ix.text
    for d, sents in ix.sents.items():
        for s in sents:
            a0, b0 = span(s); st = text[a0:b0]
            for m in MEANS_RE.finditer(st):
                a, b = a0 + m.start(), a0 + m.end()
                if ix.overlaps(d, a, b, {'CVE_ID', 'CWE_ID', 'VULN_TYPE', 'IMPACT', 'SOFTWARE', 'VERSION'}): continue
                av = ix.overlaps(d, a, b, {'ATTACK_VECTOR'})
                if len(av) == 1 and span(av[0])[0] >= a and span(av[0])[1] <= b:
                    if extend_entity(g, ix, av[0], a, b):
                        av[0]['properties']['EXTRA'].update(av_role='means', av_actor=False, v5_extended_to_means=True); log['s1d_means_extended'] += 1
                    continue
                if av: continue
                if new_entity(g, ix, d, a, b, 'ATTACK_VECTOR', means_class(m.group(0)), 'v5_means', extra={'av_role': 'means', 'av_actor': False}):
                    log['s1d_means'] += 1
    return g


# ---------------------------------------------------------------- S1e code elements
CODE_NOUN = (r'parameters?|params?|arguments?|args?|functions?|methods?|variables?|fields?|endpoints?|apis?|components?|modules?|headers?|'
             r'cookies?|attributes?|propert(?:y|ies)|options?|settings?|class(?:es)?|interfaces?|handlers?|callbacks?|hooks?|routes?|'
             r'pages?|scripts?|files?|directory|directories|folders?|templates?|widgets?|shortcodes?|actions?|commands?|keys?|'
             r'macros?|syscalls?|system calls?|ioctls?|drivers?|libraries|library|packages?|services?')
NAME = r"(`[^`]{1,60}`|'[^'\s]{1,60}'|\"[^\"\s]{1,60}\"|[A-Za-z_$~./\\][\w$.:/\\\[\]<>-]{0,60}(?:\(\))?)"
CODE_RE = re.compile(r'\b(?:the|a|an|its|their)\s+' + NAME + r'(?:\s*(?:,|and|or)\s*' + NAME + r')?\s+(' + CODE_NOUN + r')\b')
PATH_RE = re.compile(r'(?<![\w/:.])(?:~?/[\w.$%-]+(?:/[\w.$%-]+)*(?:\?[\w=&%.\-\[\]]*)?|'
                     r'[\w-]+(?:/[\w.-]+)+\.\w{1,5}(?:\?[\w=&%.\-\[\]]*)?|'
                     r'[\w-]+\.(?:php|asp|aspx|jsp|cgi|js|ts|py|rb|pl|java|c|cc|cpp|h|go|rs|sh|xml|json|html?|do|action|dll|exe|so|sys|ko|lua|vbs|ps1|bat|swift|kt)\b)')
CALL_RE = re.compile(r'\b[A-Za-z_][\w:.$]*\(\)')
GENERIC_NAME = {'vulnerable', 'affected', 'same', 'following', 'above', 'below', 'specific', 'certain', 'crafted', 'malicious',
                'specially', 'various', 'multiple', 'several', 'many', 'some', 'any', 'each', 'all', 'this', 'that', 'these', 'those',
                'given', 'new', 'old', 'default', 'other', 'main', 'web', 'user', 'input', 'admin', 'administrative', 'internal',
                'external', 'remote', 'local', 'arbitrary', 'sensitive', 'uploaded', 'configuration', 'system', 'application', 'target',
                'victim', 'attacker', 'login', 'one', 'two', 'single', 'first', 'second', 'last', 'entire', 'whole', 'relevant',
                'corresponding', 'appropriate', 'underlying', 'original', 'additional', 'specified', 'provided', 'supplied', 'public',
                'private', 'hidden', 'special', 'unknown', 'unspecified', 'such', 'specially-crafted', 'improper', 'insecure', 'vulnerable',
                'php', 'html', 'javascript', 'json', 'xml', 'sql', 'http', 'https', 'url', 'api', 'source', 'binary', 'executable', 'temporary'}
URL_RE = re.compile(r'https?://\S+|www\.\S+', re.I)
KINDS = ('parameter', 'argument', 'function', 'method', 'file', 'endpoint', 'component', 'module', 'header', 'cookie', 'class',
         'variable', 'field', 'page', 'script', 'api', 'command', 'driver', 'library', 'package', 'service', 'directory', 'template')


def code_name_ok(nm):
    nm = (nm or '').strip('`\'"')
    if nm.lower() in GENERIC_NAME or len(nm) < 2: return False
    return bool(re.search(r'[_./$:()\[\]<>\\]|[a-z][A-Z]|^[a-z][a-z0-9]*$|^[A-Z][A-Z0-9_]+$', nm))


def add_code_elements(g, ix, log):
    text = ix.text
    for d, sents in ix.sents.items():
        for s in sents:
            a0, b0 = span(s); st = text[a0:b0]
            urls = [(m.start(), m.end()) for m in URL_RE.finditer(st)]
            in_url = lambda x, y: any(u <= x < v or u < y <= v for u, v in urls)
            found = []
            for m in CODE_RE.finditer(st):
                if not code_name_ok(m.group(1)) or (m.group(2) and not code_name_ok(m.group(2))) or in_url(m.start(1), m.end(3)): continue
                noun = m.group(3).lower()
                kind = next((k for k in KINDS if noun.startswith(k[:5])), 'code')
                found.append((a0 + m.start(1), a0 + m.end(3), kind, 'named_code_element'))
            for m in PATH_RE.finditer(st):
                t = m.group(0)
                if in_url(m.start(), m.end()) or re.fullmatch(r'[\d./-]+\w?', t) or re.fullmatch(r'\w+/\w+', t): continue
                found.append((a0 + m.start(), a0 + m.end(), 'file' if '.' in t.rsplit('/', 1)[-1] else 'path', 'path'))
            for m in CALL_RE.finditer(st):
                if not in_url(m.start(), m.end()): found.append((a0 + m.start(), a0 + m.end(), 'function', 'call'))
            found.sort(key=lambda x: (x[0], -(x[1] - x[0])))
            for a, b, kind, how in found:
                if ix.overlaps(d, a, b, SECURITY): continue
                if new_entity(g, ix, d, a, b, 'CODE_ELEMENT', kind, 'v5_code_' + how): log['s1e_code_' + how] += 1
    return g


# ---------------------------------------------------------------- S1f impact verb phrases
IMPACT_VERBS = {
    'info_disclosure': {'read', 'obtain', 'disclose', 'leak', 'view', 'retrieve', 'enumerate', 'exfiltrate', 'steal', 'sniff', 'dump',
                        'extract', 'discover', 'learn', 'infer', 'access', 'download', 'expose', 'reveal', 'harvest', 'intercept', 'list'},
    'integrity': {'write', 'modify', 'overwrite', 'delete', 'upload', 'inject', 'tamper', 'alter', 'change', 'create', 'add', 'edit',
                  'forge', 'spoof', 'manipulate', 'replace', 'rename', 'corrupt', 'insert', 'plant', 'poison', 'reset', 'remove', 'truncate'},
    'rce': {'execute', 'run'},
    'dos': {'crash', 'hang', 'freeze', 'exhaust', 'consume', 'terminate', 'reboot', 'restart', 'disrupt', 'degrade', 'dos', 'kill', 'halt'},
    'privesc': {'gain', 'escalate', 'elevate', 'hijack', 'impersonate', 'compromise', 'takeover'},
    'auth_bypass': {'bypass', 'circumvent', 'evade', 'skip', 'defeat'}}
VERB_CLASS = {v: c for c, vs in IMPACT_VERBS.items() for v in vs}
CODE_WORDS = {'code', 'command', 'commands', 'script', 'scripts', 'program', 'programs', 'payload', 'shell', 'javascript', 'sql',
              'binary', 'executable', 'executables', 'html', 'macro', 'macros', 'query', 'queries', 'instructions', 'operations', 'functions'}
PRIV_WORDS = {'privilege', 'privileges', 'access', 'root', 'control', 'permission', 'permissions', 'rights', 'administrator', 'admin',
              'shell', 'account', 'accounts', 'session', 'sessions'}
ENABLERS = {'allow', 'permit', 'enable', 'let', 'lead', 'exploit', 'leverage', 'use', 'abuse', 'able', 'possible', 'result', 'make', 'facilitate', 'help'}
ACTORS = {'attacker', 'user', 'adversary', 'hacker', 'actor', 'someone', 'party', 'person', 'administrator', 'client', 'admin', 'application', 'process', 'app'}
VAGUE_VERBS = {'access', 'view', 'list', 'learn', 'discover', 'retrieve', 'download', 'change', 'add', 'create', 'edit', 'remove', 'reset', 'run'}
INFO_OBJECTS = {'data', 'information', 'file', 'files', 'memory', 'credential', 'credentials', 'content', 'contents', 'record', 'records', 'message',
                'messages', 'detail', 'details', 'key', 'keys', 'token', 'tokens', 'password', 'passwords', 'secret', 'secrets', 'log', 'logs',
                'database', 'databases', 'cookie', 'cookies', 'session', 'sessions', 'email', 'emails', 'configuration', 'setting', 'settings',
                'account', 'accounts', 'user', 'users', 'permission', 'permissions', 'privilege', 'privileges', 'code', 'command', 'commands',
                'script', 'scripts', 'program', 'programs', 'payload', 'shell', 'role', 'roles', 'value', 'values', 'address', 'addresses',
                'hash', 'hashes', 'history', 'document', 'documents', 'image', 'images', 'directory', 'directories', 'certificate', 'certificates',
                'username', 'usernames', 'authorization', 'functionality', 'function', 'functions', 'feature', 'features', 'endpoint',
                'endpoints', 'resource', 'resources', 'object', 'objects', 'interface', 'panel', 'dashboard', 'folder', 'folders', 'path', 'paths',
                'datum', 'pii', 'name', 'names', 'comment', 'comments', 'request', 'requests'}      # spaCy lemmatises 'data' to 'datum'
NON_IMPACT_OBJECTS = {'ability', 'capability', 'chance', 'opportunity', 'way', 'possibility', 'option', 'need', 'time', 'step', 'steps',
                      'attention', 'advantage', 'look', 'note', 'action', 'measure', 'measures', 'fix', 'patch', 'update', 'upgrade'}
OBJ_MODS = {'det', 'amod', 'compound', 'nummod', 'poss', 'nmod', 'quantmod', 'advmod', 'npadvmod', 'prt'}
PRECONDITION_MARKS = {'if', 'once', 'after', 'unless', 'provided', 'assuming', 'before'}


def precondition(ix, v):
    """A verb that states what the actor must already have, not what the flaw gives: "who has gained access",
    "can already execute code", "must first obtain", "if an attacker can read X"."""
    kids = ix.kids[v]
    if any(ix.lem(k) in ('already', 'first', 'previously') for k, d in kids if d == 'advmod'): return True
    if any(d == 'aux' and ix.lem(k) in ('have', 'must') for k, d in kids): return True
    h = ix.head.get(v)
    if h and h[1] == 'relcl' and ix.lem(h[0]) in ACTORS: return True     # "an attacker who can obtain X (can do Y)" defines the attacker
    return bool(h and h[1] == 'advcl' and any(d == 'mark' and ix.lem(k) in PRECONDITION_MARKS for k, d in kids))


def add_impact_phrases(g, ix, log):
    etok = ix.entity_of_token()
    actor_like = lambda i: ix.lem(i) in ACTORS or any(ix.typ(e) == 'ATTACK_VECTOR' for e in etok.get(i, ()) if e in ix.nodes)

    def enabled(i, depth=0):
        """'frame' under an enabling verb ("allows X to <verb>"; checked first, because the parser often makes X the
        subject of <verb>), 'subject' with an actor subject, else None."""
        h = ix.head.get(i)
        if h and ix.lem(h[0]) in ENABLERS and h[1] in ('xcomp', 'ccomp', 'advcl', 'conj', 'acl', 'pcomp', 'dobj', 'prep', 'pobj', 'relcl'):
            return 'frame'
        if any(d in ('nsubj', 'nsubjpass') and actor_like(k) for k, d in ix.kids[i]): return 'subject'
        if h and h[1] in ('conj', 'xcomp', 'pcomp', 'pobj', 'prep') and depth < 3: return enabled(h[0], depth + 1)
        return None

    for i, t in list(ix.toks.items()):
        p = t['properties']
        if p.get('POS') != 'VERB': continue
        c = VERB_CLASS.get(ix.lem(i))
        how = enabled(i) if c else None
        if not how: continue
        objs = [k for k, d in ix.kids[i] if d in ('dobj', 'attr', 'oprd')]
        if c == 'rce' and not any(ix.lem(o) in CODE_WORDS or ix.word(o) in CODE_WORDS for o in objs): continue
        if c == 'privesc' and ix.lem(i) == 'gain' and not any(ix.lem(o) in PRIV_WORDS for o in objs): continue
        if c in ('info_disclosure', 'integrity', 'privesc') and not objs: continue
        if any(ix.lem(o) in NON_IMPACT_OBJECTS for o in objs): continue
        # "allows attackers to discover usernames" is an impact; "a user can access the server" needs an information object
        if how == 'subject' and ix.lem(i) in VAGUE_VERBS and not any(ix.lem(o) in INFO_OBJECTS or ix.word(o) in INFO_OBJECTS for o in objs): continue
        if precondition(ix, i) or any(ix.lem(k) == 'already' for k, d in ix.kids[i]): continue
        parts = {i}
        for o in objs:
            stack = [o]
            while stack:
                k = stack.pop(); parts.add(k); stack += [x for x, d in ix.kids[k] if d in OBJ_MODS]
        d = p['DOC_IDX']
        a = min(span(ix.toks[k])[0] for k in parts); b = max(span(ix.toks[k])[1] for k in parts)
        if b - a > 80 or a < span(t)[0]: a, b = span(t)[0], max([span(ix.toks[o])[1] for o in objs] + [span(t)[1]])
        if b - a > 80: continue
        if ix.overlaps(d, a, b, {'IMPACT', 'VULN_TYPE', 'CVE_ID', 'CWE_ID', 'ATTACK_VECTOR'}): continue
        if new_entity(g, ix, d, a, b, 'IMPACT', c, 'v5_impact_verb_object', conf=0.7, extra={'impact_verb': ix.lem(i)}):
            log['s1f_impact_phrase'] += 1; log['s1f_impact_' + c] += 1
    return g


# ---------------------------------------------------------------- S3 scope
CVE_LIST = r'(?:CVE[-‐‑]\d+(?:[-‐‑]\d+)?\s*(?:,|and|&|/)?\s*)*'      # tolerates malformed IDs such as "CVE-28248"
LABEL_BEFORE = re.compile(r'\b(?:cve\s*-?\s*ids?|cveids?|cve(?:\s+number)?|vulnerability(?:\s+id)?|identifier|reference)\s*[:#]\s*\**\s*$', re.I)
LEAD_BEFORE = re.compile(r'(?:^|\n)\s*[*#>\-•·\d.)]*\s*\**\s*$', re.I)
LEAD_AFTER = re.compile(r'^\s*\**\s*[)\]]?\s*(?::|-\s|–|—|\|)', re.I)
TRAIL_BEFORE = re.compile(r'[(\[]\s*' + CVE_LIST + r'$|[|\-–—:]\s*$', re.I)
PAREN_OPEN = re.compile(r'[(\[]\s*' + CVE_LIST + r'$', re.I)
REFERENCE_BEFORE = re.compile(r'(?:different (?:vulnerability|issue|bug|flaw|problem) (?:than|from)|incomplete fix (?:for|of)|'
                              r'(?:similar|related) (?:issue |vulnerability |bug |flaw )?to|(?:original|earlier|previous(?:ly)?|prior)'
                              r'(?:\s+[\w-]+){0,3}?\s+(?:issue|vulnerability|bug|flaw)|'
                              r'unlike|same as|variant of|bypass of|regression (?:of|from)|duplicate of|fix for|due to an incomplete fix for|'
                              r'distinct from|in addition to|separate from)\s*[(\[]?\s*$', re.I)
SEG_BOUNDARY = re.compile(r'\n|(?:^|\s)[*•·]\s|\)\s*[*•·;,]?\s+(?=[A-Z*•])|[.!?]\s+(?=[A-Z*•])')
ITEM_MARK = re.compile(r'(?:^|\s)(?:[*•·]|\d{1,2}[.)])\s+|;\s+|\s\\?[-–—]{3,}\s*')     # list items inside one parsed sentence
GROUP_GAP = re.compile(r'^[\s,;/&()\[\]*]*(?:(?:and|or)\b[\s,;/&()\[\]*]*)?$', re.I)
CLAUSE_START = re.compile(r'(?:^|[,;:(]|\b(?:and|while|whereas|but)\b)[\s*\[]*$', re.I)


def inline_segment(text, sent, m, mentions, key_of):
    """Segment of a CVE mention in a sentence that names other CVEs.
    CVEs joined only by commas/and form one group, which shares the sentence when it is the only group.
    Otherwise a group owns its list item ("1. CVE-A (critical) 2. CVE-B (low)", "* busybox CVE-A * openssl CVE-B");
    without item marks, a CVE that opens its clause owns the text up to the next CVE ("CVE-A is …, CVE-B is …").
    Anything else stays unscoped. Returns (segment or None, style)."""
    ms = sorted(mentions, key=span)
    groups, cur = [], [ms[0]]
    for x in ms[1:]:
        gap = text[span(cur[-1])[1]:span(x)[0]]
        same = key_of(x) in {key_of(y) for y in cur} and len(gap) < 150 and not ITEM_MARK.search(gap)
        if same or GROUP_GAP.match(gap): cur.append(x)
        else: groups.append(cur); cur = [x]
    groups.append(cur)
    if len(groups) == 1: return sent, 'inline'
    gi = next(i for i, gr in enumerate(groups) if m in gr)
    g0, g1 = span(groups[gi][0])[0], span(groups[gi][-1])[1]
    cuts = [sent[0]] + [sent[0] + x.start() for x in ITEM_MARK.finditer(text[sent[0]:sent[1]])] + [sent[1]]
    lo = max(c for c in cuts if c <= g0); hi = min(c for c in cuts if c >= g1)
    if not any(lo <= span(gr[0])[0] < hi for j, gr in enumerate(groups) if j != gi): return (lo, hi), 'inline_item'
    if CLAUSE_START.search(text[max(sent[0], g0 - 30):g0]):
        nxt = [span(gr[0])[0] for gr in groups[gi + 1:]]
        return (g1, nxt[0] if nxt else sent[1]), 'inline_forward'
    return None, 'inline_ambiguous'


def compute_scope(g, ix, log, target):
    text = ix.text
    docs = {d: (span(ss[0])[0], span(ss[-1])[1]) for d, ss in ix.sents.items()}
    cves = collections.defaultdict(list)
    for n in ix.ents:
        if n['properties'].get('ENTITY_TYPE') == 'CVE_ID': cves[n['properties']['DOC_IDX']].append(n)
    segments = collections.defaultdict(list)       # doc -> [(start, end, cve_key, mention_id, style)]
    for d, ms in cves.items():
        ms.sort(key=span); lo, hi = docs.get(d, (0, len(text)))
        starts = [span(m)[0] for m in ms]
        prev_end = lo
        # mentions that own no text: references ("a different vulnerability than CVE-X") and IDs inside names
        # ("log4j-cve-2021-44228-hotpatch"). Other CVEs in a description keep their segment: "InstallShield, which was
        # affected by CVE-2021-41526, a vulnerability that could allow a local user ..." describes an inherited CVE.
        refs = {m['id'] for m in ms if REFERENCE_BEFORE.search(text[max(lo, span(m)[0] - 60):span(m)[0]])
                or re.match(r'[\w\-]', text[span(m)[0] - 1:span(m)[0]] or ' ')}
        for m in ms:
            a, b = span(m); before = text[max(lo, a - 40):a]; after = text[b:b + 8]
            key = cve_key(m['properties']['TEXT'])
            if m['id'] in refs:
                log['s3_reference_mention'] += 1; prev_end = max(prev_end, b); continue
            paren_list = bool(PAREN_OPEN.search(text[max(lo, a - 400):a]))     # the 4th+ ID of a long "(CVE-…, CVE-…" list too
            labelled = bool(LABEL_BEFORE.search(before)) or bool(LEAD_AFTER.match(after))
            if paren_list or (not labelled and TRAIL_BEFORE.search(before)):
                style = 'trailing'
                paren = PAREN_OPEN.search(text[max(lo, a - 400):a])
                j = max(lo, a - 400) + paren.start() if paren else a - len(re.search(r'[|\-–—:]?\s*$', before).group(0))
                w0 = max(lo, prev_end if prev_end < j else lo, j - 600)
                cuts = [x.end() for x in SEG_BOUNDARY.finditer(text[w0:j])]
                seg = (w0 + (cuts[-1] if cuts else 0), j)
            elif labelled or LEAD_BEFORE.search(before):
                style = 'leading'
                nxt = next((x for x in starts if x > b), hi)
                para = text.find('\n\n', b)
                seg = (b, min(nxt, para if para != -1 else hi, b + 1500, hi))
            else:
                s = ix.sentence_at(d, a, b); sseg = span(s) if s else (a, b)
                in_sent = [x for x in ms if x['id'] not in refs and sseg[0] <= span(x)[0] < sseg[1]]
                seg, style = inline_segment(text, sseg, m, in_sent, lambda x: cve_key(x['properties']['TEXT']))
                if seg is None:
                    log['s3_segment_' + style] += 1; prev_end = max(prev_end, b); continue
            segments[d].append((seg[0], seg[1], key, m['id'], style)); prev_end = max(prev_end, b)
            log['s3_segment_' + style] += 1
    for n in ix.ents:
        p = n['properties']
        if p.get('ENTITY_TYPE') not in SECURITY or p.get('ENTITY_TYPE') == 'CVE_ID': continue
        d = p['DOC_IDX']; a, b = span(n)
        if p['EXTRA'].get('source_text_type') == 'D':
            sc = {'cves': [target], 'method': 'description', 'segments': []}
        else:
            hits = [(k, mid, st) for s0, s1, k, mid, st in segments.get(d, []) if s0 <= a and b <= s1]
            keys = sorted({k for k, _, _ in hits})
            doc_keys = {cve_key(m['properties']['TEXT']) for m in cves.get(d, [])}
            first = min((s0 for s0, _, _, _, _ in segments.get(d, [])), default=None)
            if keys: sc = {'cves': keys, 'method': 'segment_' + '+'.join(sorted({st for _, _, st in hits})), 'segments': [mid for _, mid, _ in hits]}
            elif len(doc_keys) == 1: sc = {'cves': sorted(doc_keys), 'method': 'single_cve_document', 'segments': []}
            elif first is not None and b <= first:
                # advisory overview before its first CVE: left unscoped. Attributing it to the target was tested on the
                # development folds and matched NVD less often than chance (software 0.25 vs 0.45 base rate in roundups).
                sc = {'cves': [], 'method': 'document_preamble', 'segments': []}
            elif not doc_keys: sc = {'cves': [], 'method': 'no_cve_in_document', 'segments': []}
            else: sc = {'cves': [], 'method': 'outside_cve_segments', 'segments': []}
        sc['target'] = target in sc['cves']
        p['EXTRA']['v5_scope'] = sc; log['s3_scope_' + sc['method'] + ('_target' if sc['target'] else '')] += 1
    return segments


# ---------------------------------------------------------------- S2 in-sentence relations
ENABLE = {'allow', 'permit', 'enable', 'let', 'lead', 'result', 'cause', 'make', 'facilitate', 'give', 'help', 'trigger'}
VIA = {'via', 'through', 'using', 'by', 'with', 'use'}
LOC = {'in', 'within', 'inside', 'of', 'on'}
TYPES_LOC_SRC = {'VULN_TYPE', 'IMPACT', 'CODE_ELEMENT'}
TYPES_LOC_DST = {'CODE_ELEMENT', 'SOFTWARE'}
HOSTING = {'github', 'gitlab', 'bitbucket', 'sourceforge', 'gitee', 'github repository', 'gitlab repository'}
LANGUAGES = {'php', 'python', 'java', 'javascript', 'node js', 'nodejs', 'node', 'ruby', 'perl', 'go', 'golang', 'c', 'c++', 'rust', 'net',
             'html', 'sql', 'xml', 'json', 'yaml', 'bash', 'shell', 'powershell', 'lua', 'typescript', 'kotlin', 'swift', 'scala', 'jvm'}
LOC_VERBS = {'find', 'locate', 'contain', 'present', 'exist', 'define', 'implement', 'include', 'reside', 'embed'}
THREAT_PREPS = {'on', 'in', 'of', 'within', 'against'}
# a threat actor, not an access condition ("network") or plain "users" of a feature ("allows users to extend Flask")
THREAT_ACTOR = re.compile(r'\b(?:attackers?|adversar\w*|hackers?|intruders?|malicious|unauthenticated|unauthori[sz]ed|anonymous|rogue|'
                          r'remote|local|(?:un|low-|high-|non-)?privileged|authenticated)\b', re.I)
PRODUCT_HEADS = {'se', 'ee', 'me', 'vm', 'jdk', 'jre', 'runtime', 'runtimes', 'interpreter', 'engine', 'sdk', 'edition', 'platform',
                 'virtual', 'framework', 'server'}


def language_only(ix, sw):
    """A language named as the type of a file, object, code or process ("PHP files", "Python code"), not as a product.
    "Oracle Java SE" and "Java VM" stay products: the language modifies a product word."""
    if norm(sw['properties']['TEXT']) not in LANGUAGES: return False
    h = ix.head_token(sw['id'])
    hh = ix.head.get(h) if h is not None else None
    return not (hh and ix.word(hh[0]) in PRODUCT_HEADS)


def np_core(ix, o):
    """A noun phrase without relative clauses, participial clauses or prepositional attachments; conjuncts included."""
    out, stack = set(), [o]
    while stack:
        k = stack.pop()
        if k in out: continue
        out.add(k)
        stack += [c for c, d in ix.kids[k] if d not in ('acl', 'relcl', 'prep', 'advcl', 'punct', 'cc', 'appos')]
    return out


def evidence(ix, s, a, b, method, pattern, pred=None, extra=None):
    sp = span(s)
    ev = {'status': 'candidate', 'method': method, 'pattern': pattern, 'sentence_id': s['id'], 'sent_idx': s['properties']['SENT_IDX'],
          'char_start': sp[0], 'char_end': sp[1], 'text': ix.text[sp[0]:sp[1]], 'source_span': list(span(a)), 'target_span': list(span(b)),
          'document_id': b['properties']['EXTRA']['document_id'], 'source_text_type': b['properties']['EXTRA']['source_text_type'],
          'source_text_types': b['properties']['EXTRA']['source_text_types'], 'graph_version': '2.1'}
    if pred is not None:
        kids = ix.kids[pred]
        ev['predicate_span'] = list(span(ix.toks[pred])); ev['predicate'] = ix.lem(pred)
        ev['polarity'] = 'negated' if any(d == 'neg' for _, d in kids) else 'affirmed'
        ev['modality'] = 'possible' if any(ix.lem(k) in ('may', 'might', 'could', 'can', 'would') for k, d in kids if d in ('aux', 'auxpass')) else 'asserted'
    else:
        ev['polarity'], ev['modality'] = 'unspecified', 'unspecified'
    ev.update(extra or {})
    return ev


def add_relations(g, ix, segments, log, target):
    text = ix.text
    etok = ix.entity_of_token()
    existing = {(e['label'], e['outV'], e['inV']) for e in g['edges'] if e['label'].startswith('SEC_')}
    out = []

    def sent(n): return ix.nodes.get(ix.sent_of.get(n['id']))

    def emit(label, a, b, ev, kind):
        if a['id'] == b['id'] or (label, a['id'], b['id']) in existing: return
        s = sent(a)
        if s is None or ix.sent_of.get(b['id']) != s['id']: return
        ss = span(s)
        if not (ss[0] <= span(a)[0] and span(a)[1] <= ss[1] and ss[0] <= span(b)[0] and span(b)[1] <= ss[1]): return
        ev['relation_kind'] = kind
        out.append({'id': 'new', 'outV': a['id'], 'inV': b['id'], 'label': label, 'properties': {'ENTITY_REL_TYPE': label.removeprefix('SEC_'), 'EXTRA': ev}})
        existing.add((label, a['id'], b['id'])); log['s2_' + label + '_' + ev['pattern']] += 1

    def ents_in(tokset, types, exclude=()):
        seen, res = set(), []
        for t in tokset:
            for e in etok.get(t, ()):
                if e in seen or e in exclude or e not in ix.nodes: continue
                seen.add(e)
                if ix.typ(e) in types and ix.head_token(e) in tokset: res.append(ix.nodes[e])
        return res

    def via_subtrees(i):
        res = set()
        for k, d in ix.kids[i]:
            if (d == 'prep' and ix.lem(k) in VIA) or (d in ('advcl', 'xcomp', 'pcomp') and ix.lem(k) in ('use', 'send', 'supply', 'provide', 'upload')):
                res |= ix.subtree(k)
        return res

    # enable frame: V in ENABLE with complement verb(s) W
    for v in list(ix.toks):
        if ix.pos(v) not in ('VERB', 'AUX') or ix.lem(v) not in ENABLE: continue
        comps = [k for k, d in ix.kids[v] if d in ('xcomp', 'ccomp')]
        region = set()
        for w in comps: region |= ix.subtree(w)
        for k, d in ix.kids[v]:
            if d == 'prep' and ix.lem(k) in ('to', 'in', 'into'): region |= ix.subtree(k)
            if ix.lem(v) in ('cause', 'trigger') and d == 'dobj': region |= ix.subtree(k)
        if not region: continue
        means = set()
        for w in comps: means |= via_subtrees(w)
        impacts = ents_in(region - means, {'IMPACT'})
        actor_toks = set()
        for k, d in ix.kids[v]:
            if d in ('dobj', 'dative'): actor_toks |= ix.subtree(k)
        for w in comps:
            for k, d in ix.kids[w]:
                if d in ('nsubj', 'nsubjpass'): actor_toks |= ix.subtree(k)
        actors = [e for e in ents_in(actor_toks, {'ATTACK_VECTOR'}) if e['properties']['EXTRA'].get('av_role') in ('access', 'actor')]
        subj = set()
        for k, d in ix.kids[v]:
            if d in ('nsubj', 'nsubjpass', 'csubj'): subj |= ix.subtree(k, stop={v})
        h = ix.head.get(v)
        if not subj and h and h[1] in ('relcl', 'acl'): subj = ix.subtree(h[0], stop={v})
        if not subj and h and h[1] in ('advcl', 'conj', 'dep', 'xcomp'):
            for k, d in ix.kids[h[0]]:
                if d in ('nsubj', 'nsubjpass'): subj |= ix.subtree(k, stop={v})
        weaknesses = ents_in(subj, {'VULN_TYPE'})
        for imp in impacts:
            s = sent(imp)
            if s is None: continue
            for act in actors: emit('SEC_CAUSES', act, imp, evidence(ix, s, act, imp, 'v5_dependency_frame', 'enable_actor_impact', v), 'assertion')
            for wk in weaknesses: emit('SEC_CAUSES', wk, imp, evidence(ix, s, wk, imp, 'v5_dependency_frame', 'enable_weakness_impact', v), 'assertion')
        # threatened product: the object of the complement verb ("compromise Oracle Java SE", "access the Redis instance")
        # or attached to it or to the object by on/in/of/within/against ("read files on the BIG-IP system")
        objs = set()
        def noun_head(k): return {k} | {c for c, dd in ix.kids[k] if dd in ('compound', 'appos', 'nmod')}
        for w in comps:
            for k, d in ix.kids[w]:
                if d in ('dobj', 'attr'):
                    objs |= noun_head(k)
                    for p, pd in ix.kids[k]:
                        if pd == 'prep' and ix.lem(p) in THREAT_PREPS:
                            for o, od in ix.kids[p]:
                                if od == 'pobj': objs |= noun_head(o)
                if d == 'prep' and ix.lem(k) in THREAT_PREPS - {'of'}:
                    for o, od in ix.kids[k]:
                        if od == 'pobj': objs |= noun_head(o)
        for act in [a for a in actors if a['properties']['EXTRA'].get('av_actor') and THREAT_ACTOR.search(a['properties']['TEXT'])]:
            for sw in [x for x in ents_in(objs - means, {'SOFTWARE'}) if not language_only(ix, x)]:
                s = sent(sw)
                if s: emit('SEC_THREATENS', act, sw, evidence(ix, s, act, sw, 'v5_dependency_frame', 'enable_actor_software', v), 'assertion')
    # actor subject: "<actor> can <impact verb ...>" (not "an attacker who can already ...", a precondition)
    for imp in [n for n in ix.ents if n['properties'].get('ENTITY_TYPE') == 'IMPACT']:
        h = ix.head_token(imp['id'])
        if h is None: continue
        verb = h if ix.pos(h) == 'VERB' else None
        if verb is None:
            hh = ix.head.get(h)
            if hh and hh[1] in ('dobj', 'attr') and ix.pos(hh[0]) == 'VERB': verb = hh[0]
        # "where an attacker can cause X" and "an attacker who can then gain X" are kept; participial and subject clauses are not
        if verb is None or ix.head.get(verb, (None, ''))[1] in ('acl', 'csubj'): continue
        if precondition(ix, verb): continue
        subj = set()
        for k, d in ix.kids[verb]:
            if d == 'nsubj': subj |= ix.subtree(k)
        s = sent(imp)
        for act in ents_in(subj, {'ATTACK_VECTOR'}):
            if act['properties']['EXTRA'].get('av_role') in ('access', 'actor') and s:
                emit('SEC_CAUSES', act, imp, evidence(ix, s, act, imp, 'v5_dependency_frame', 'actor_subject_impact', verb), 'assertion')
    # means: "<impact|weakness> via <means|code element>"
    for p_id in list(ix.toks):
        if ix.lem(p_id) not in VIA: continue
        if ix.lem(p_id) == 'use' and ix.pos(p_id) != 'VERB': continue
        hh = ix.head.get(p_id)
        if not hh: continue
        region = ix.subtree(p_id)
        core = set()                       # the object noun phrase(s) of "via", without clauses or further preps
        for o, dd in ix.kids[p_id]:
            if dd in ('pobj', 'pcomp', 'dobj'): core |= np_core(ix, o)
            if dd == 'pcomp':              # "via sending a packet", "by using the X parameter"
                for o2, d2 in ix.kids[o]:
                    if d2 in ('dobj', 'pobj'): core |= np_core(ix, o2)
        means = [e for e in ents_in(core, {'ATTACK_VECTOR', 'CODE_ELEMENT'})
                 if ix.typ(e['id']) == 'CODE_ELEMENT' or e['properties']['EXTRA'].get('av_role') == 'means'
                 or e['properties'].get('DOMAIN_TYPE') in ('network', 'physical', 'adjacent_network', 'local')]
        if not means: continue
        H = hh[0]
        srcs = [ix.nodes[e] for e in etok.get(H, ()) if e in ix.nodes and ix.typ(e) in ('IMPACT', 'VULN_TYPE')]
        if not srcs:
            near, frontier = set(), [(H, 0)]
            while frontier:
                k, dist = frontier.pop()
                if k in near or dist > 4: continue
                near.add(k)
                frontier += [(c, dist + 1) for c, d in ix.kids[k] if c != p_id and (d not in ('prep', 'advcl', 'relcl', 'conj', 'punct') or (d == 'prep' and ix.lem(c) == 'to'))]
            cands = ents_in(near - region, {'IMPACT', 'VULN_TYPE'})
            if not cands: continue
            srcs = [min(cands, key=lambda e: abs(span(ix.toks[p_id])[0] - span(e)[1]))]
        for src in srcs:
            s = sent(src)
            if s is None: continue
            for m in means: emit('SEC_EXPLOITED_BY', src, m, evidence(ix, s, src, m, 'v5_dependency_frame', 'via_means', p_id), 'assertion')
    # location: "<weakness|impact|code element> in <code element|software>"
    for x in [n for n in ix.ents if n['properties'].get('ENTITY_TYPE') in TYPES_LOC_SRC]:
        h = ix.head_token(x['id'])
        if h is None: continue
        heads, k = [h], h
        for _ in range(2):
            hh = ix.head.get(k)
            if hh and hh[1] in ('compound', 'amod', 'nmod', 'appos'): k = hh[0]; heads.append(k)
            else: break
        for k in list(heads):              # "<x> found / located / present in <y>"
            heads += [c for c, d in ix.kids[k] if d in ('acl', 'relcl') and ix.lem(c) in LOC_VERBS]
        s = sent(x)
        if s is None: continue
        for k in heads:
            for c, d in ix.kids[k]:
                if d != 'prep' or ix.lem(c) not in LOC: continue
                if ix.lem(c) in ('of', 'on') and ix.typ(x['id']) != 'CODE_ELEMENT': continue
                for o in [o for o, dd in ix.kids[c] if dd == 'pobj']:
                    tgt = [ix.nodes[e] for e in etok.get(o, ()) if e in ix.nodes and ix.typ(e) in TYPES_LOC_DST and e != x['id']]
                    if not tgt:
                        grp = {o} | {cc for cc, dd in ix.kids[o] if dd in ('compound', 'amod', 'appos', 'nmod')}
                        tgt = [ix.nodes[e] for t in grp for e in etok.get(t, ()) if e in ix.nodes and ix.typ(e) in TYPES_LOC_DST and e != x['id']]
                    # "Use After Free in GitHub repository vim/vim prior to 9.0.0240": GitHub hosts the code, it is not the product
                    tgt = [y for y in tgt if norm(y['properties']['TEXT']) not in HOSTING]
                    for y in tgt[:1]:
                        emit('SEC_LOCATED_IN', x, y, evidence(ix, s, x, y, 'v5_dependency_frame', 'location_' + ix.lem(c), c), 'assertion')
    # access-qualified impact: "local privilege escalation", "remote code execution"
    for av in [n for n in ix.ents if n['properties'].get('ENTITY_TYPE') == 'ATTACK_VECTOR' and n['properties']['EXTRA'].get('av_qualifies_impact')]:
        s = sent(av)
        if s is None: continue
        for imp in ix.overlaps(av['properties']['DOC_IDX'], span(av)[1], span(av)[1] + 3, {'IMPACT'}):
            if span(imp)[0] >= span(av)[1] and re.fullmatch(r'[\s-]*', text[span(av)[1]:span(imp)[0]]):
                emit('SEC_CAUSES', av, imp, evidence(ix, s, av, imp, 'v5_dependency_frame', 'access_qualified_impact', None), 'assertion')
    # fix version: remediation -> version inside or right after it
    for r in [n for n in ix.ents if n['properties'].get('ENTITY_TYPE') == 'REMEDIATION']:
        a, b = span(r); d = r['properties']['DOC_IDX']; s = sent(r)
        if s is None: continue
        for v in ix.overlaps(d, a, b + 20, {'VERSION'}):
            if span(v)[0] < a or (span(v)[0] >= b and not re.fullmatch(r'[\s:]*(?:version\s+|v)?', text[b:span(v)[0]], re.I)): continue
            v['properties']['EXTRA']['version_role'] = 'fixed'
            emit('SEC_HAS_VERSION', r, v, evidence(ix, s, r, v, 'v5_dependency_frame', 'remediation_fixed_version', None, {'version_role': 'fixed', 'version_operator': 'fixed'}), 'attribute')
    # classification: weakness next to a CWE id
    for c in [n for n in ix.ents if n['properties'].get('ENTITY_TYPE') == 'CWE_ID']:
        d = c['properties']['DOC_IDX']; a, b = span(c); s = sent(c)
        if s is None: continue
        for w in ix.overlaps(d, a - 120, b + 120, {'VULN_TYPE'}):
            gap = text[span(w)[1]:a] if span(w)[1] <= a else text[b:span(w)[0]]
            if re.fullmatch(r'\s*[(\[:\-–]?\s*', gap):
                emit('SEC_CLASSIFIED_AS', w, c, evidence(ix, s, w, c, 'v5_dependency_frame', 'adjacent_cwe', None), 'attribute')
    # CVE segment relations inside one sentence
    for d, segs in segments.items():
        for s0, s1, key, mid, style in segs:
            m = ix.nodes.get(mid)
            if m is None: continue
            s = sent(m)
            if s is None: continue
            for x in ix.ents:
                t = x['properties'].get('ENTITY_TYPE')
                if t not in RECORD or x['properties']['DOC_IDX'] != d or ix.sent_of.get(x['id']) != s['id']: continue
                if not (s0 <= span(x)[0] and span(x)[1] <= s1): continue
                ev = evidence(ix, s, m, x, 'v5_cve_segment', 'cve_segment_' + style, None, {'anchor': 'target' if key == target else 'other'})
                emit(RECORD[t], m, x, ev, 'attribute' if t in ('CWE_ID', 'SEVERITY', 'VULN_TYPE') else 'assertion')
    g['edges'] += out
    return g


OPS_FIXED = [r'\b(fixed|patched|resolved|addressed|corrected|remediated)\s+(in|with|by)\s+(version\s+|v)?$',
             r'\b(upgrade|update|upgrading|updating)\s+to\s+(version\s+|v)?$']


def mark_fixed_versions(g, log):
    """HAS_VERSION edges whose version follows "fixed in" / "upgrade to" get operator 'fixed' (vulnerable before it)."""
    text = g['metadata']['source_text']; nodes = {n['id']: n for n in g['vertices']}
    for e in g['edges']:
        if e['label'] != 'SEC_HAS_VERSION': continue
        v = nodes[e['inV']]; a = span(v)[0]
        if any(re.search(p, text[max(0, a - 30):a], re.I) for p in OPS_FIXED):
            e['properties']['EXTRA']['version_operator'] = 'fixed'; v['properties']['EXTRA']['version_role'] = 'fixed'
            log['s2_fixed_version_operator'] += 1
    return g


# ---------------------------------------------------------------- S4 concepts and record links
CONCEPT_TYPES = {'SOFTWARE', 'VULN_TYPE', 'CWE_ID', 'IMPACT', 'ATTACK_VECTOR', 'CODE_ELEMENT', 'CVE_ID', 'REMEDIATION', 'SEVERITY'}


def concept_key(n):
    p = n['properties']; t = p.get('ENTITY_TYPE'); txt = p['TEXT']; ex = p['EXTRA']
    if t in ('VULN_TYPE', 'CWE_ID'): return ('WEAKNESS', ex.get('cwe_family') or weakness_family(txt))
    if t == 'ATTACK_VECTOR': return (t, (ex.get('av_role') or '?') + ':' + (p.get('DOMAIN_TYPE') or norm(txt)))
    if t in ('IMPACT', 'REMEDIATION', 'SEVERITY'): return (t, p.get('DOMAIN_TYPE') or norm(txt))
    if t == 'CVE_ID': return (t, cve_key(txt))
    return (t, norm(txt))


def add_concepts(g, log, target):
    root = next(n for n in g['vertices'] if n['label'] == 'DOCUMENT')
    ents = [n for n in g['vertices'] if n['label'] == 'ENTITY' and n['properties'].get('ENTITY_TYPE') in CONCEPT_TYPES]
    groups = collections.OrderedDict()
    for n in sorted(ents, key=lambda n: (n['properties']['DOC_IDX'], span(n))):
        groups.setdefault(concept_key(n), []).append(n)
    for k in sorted([k for k in groups if k[0] == 'SOFTWARE'], key=lambda k: len(k[1].split())):   # "chrome" into "google chrome"
        if k not in groups or not k[1]: continue
        sup = [o for o in groups if o[0] == 'SOFTWARE' and o != k and set(k[1].split()) < set(o[1].split())]
        if len(sup) == 1: groups[sup[0]] += groups.pop(k); log['s4_software_subset_merged'] += 1
    nid = max(n['id'] for n in g['vertices']) + 1
    concept_of, cve_concept = {}, {}
    for (ctype, key), members in groups.items():
        if ctype == 'CVE_ID' and key == target:
            for m in members:
                g['edges'].append({'id': 'new', 'outV': m['id'], 'inV': root['id'], 'label': 'ENTITY_REL', 'properties': {
                    'ENTITY_REL_TYPE': 'MENTION_OF', 'EXTRA': {'method': 'v5_target_mention', 'concept_key': key}}})
                log['s4_target_mentions_to_root'] += 1
            continue
        p = members[0]['properties']
        texts = collections.Counter(m['properties']['TEXT'] for m in members)
        surface = max(texts, key=lambda t: (texts[t], len(t)))
        docs = sorted({m['properties']['DOC_IDX'] for m in members})
        g['vertices'].append({'id': nid, 'label': 'CONCEPT', 'properties': {
            'TEXT': surface, 'ENTITY_TYPE': 'VULN_TYPE' if ctype == 'WEAKNESS' else ctype, 'SENT_IDX': p['SENT_IDX'], 'DOC_IDX': p['DOC_IDX'],
            'PARA_IDX': p['PARA_IDX'], 'TOKEN_IDX': 0, 'CHAR_START': p['CHAR_START'], 'CHAR_END': p['CHAR_END'], 'DOMAIN_TYPE': key,
            'CONFIDENCE': 1.0, 'SOURCE': 'v5_concept',
            'EXTRA': {'concept_key': key, 'concept_type': ctype, 'mention_count': len(members), 'doc_indices': docs, 'cross_document': len(docs) > 1,
                      'document_ids': sorted({m['properties']['EXTRA']['document_id'] for m in members}),
                      'source_text_types': sorted({t for m in members for t in m['properties']['EXTRA']['source_text_types']}),
                      'source_text_type': p['EXTRA']['source_text_type'], 'span_available': False, 'target_cve': False}}})
        for m in members:
            concept_of[m['id']] = nid
            g['edges'].append({'id': 'new', 'outV': m['id'], 'inV': nid, 'label': 'ENTITY_REL', 'properties': {
                'ENTITY_REL_TYPE': 'MENTION_OF', 'EXTRA': {'method': 'v5_concept', 'concept_key': key,
                                                           'document_id': m['properties']['EXTRA']['document_id'],
                                                           'source_text_type': m['properties']['EXTRA']['source_text_type'],
                                                           'source_text_types': m['properties']['EXTRA']['source_text_types']}}})
        if ctype == 'CVE_ID': cve_concept[key] = nid
        log['s4_concepts'] += 1; log['s4_concept_mentions'] += len(members); log['s4_cross_document_concepts'] += len(docs) > 1
        nid += 1
    links = collections.Counter()
    for m in ents:
        t = m['properties']['ENTITY_TYPE']
        if t not in RECORD or m['id'] not in concept_of: continue
        for k in m['properties']['EXTRA'].get('v5_scope', {}).get('cves', []):
            src = root['id'] if k == target else cve_concept.get(k)
            if src is not None: links[(src, concept_of[m['id']], RECORD[t], k == target)] += 1
    for (src, dst, lab, is_target), cnt in links.items():
        g['edges'].append({'id': 'new', 'outV': src, 'inV': dst, 'label': lab, 'properties': {'ENTITY_REL_TYPE': lab.removeprefix('SEC_'), 'EXTRA': {
            'status': 'candidate', 'method': 'v5_record_link', 'anchor': 'target' if is_target else 'other', 'relation_kind': 'record_attribute',
            'polarity': 'unspecified', 'modality': 'unspecified', 'scoped_mentions': cnt}}})
        log['s4_record_links_' + ('target' if is_target else 'other')] += 1; log['s4_' + lab + ('_target' if is_target else '_other')] += 1
    return g


def check_v5(g, target):
    nodes = {n['id']: n for n in g['vertices']}
    for e in g['edges']:
        ex = e['properties'].get('EXTRA', {}); a, b = nodes[e['outV']], nodes[e['inV']]
        if e['label'] == 'ENTITY_REL' and e['properties'].get('ENTITY_REL_TYPE') == 'MENTION_OF':
            assert a['label'] == 'ENTITY' and b['label'] in ('CONCEPT', 'DOCUMENT')
            if b['label'] == 'DOCUMENT': assert cve_key(a['properties']['TEXT']) == target
        if ex.get('method') == 'v5_record_link':
            assert b['label'] == 'CONCEPT' and RECORD[b['properties']['ENTITY_TYPE']] == e['label']
            assert (a['label'] == 'DOCUMENT') == (ex['anchor'] == 'target')
            if a['label'] == 'CONCEPT': assert a['properties']['ENTITY_TYPE'] == 'CVE_ID'
    has_mention = {e['inV'] for e in g['edges'] if e['properties'].get('ENTITY_REL_TYPE') == 'MENTION_OF'}
    for n in g['vertices']:
        if n['label'] == 'CONCEPT': assert n['id'] in has_mention


# ---------------------------------------------------------------- build
def build_v5(builder, key, entry, log, product_to_software=False, security=True):
    from tpg_combined_quality_v1 import reviewed_correction as repair
    from tpg_combined_v2.validation import validate
    g = repair.correct(builder.build(key, entry))
    target = cve_key(entry['cve'])
    if security:
        ix = Index(g)
        g = fix_attack_vectors(g, ix, log)
        for step in (add_weakness_phrases, add_impact_nouns, add_means, add_code_elements, add_impact_phrases, add_actors):
            g = step(g, ix, log)
        g = renumber(g)
    g = renumber(V.fix_typing(g, log, product_to_software))
    g = renumber(V.fix_versions(g, log))
    if security:
        g = mark_fixed_versions(g, log)
        ix = Index(g)
        segments = compute_scope(g, ix, log, target)
        g = renumber(add_relations(g, ix, segments, log, target))
    validate(entry, g)
    if security:
        g = renumber(add_concepts(g, log, target)); check_v5(g, target)
    else:
        g = renumber(V.add_anchors(g, log)); V.check_anchors(g)
    g['metadata']['v5'] = {'stages': (['S0 sentence merge'] if 'merge' in builder.identity.get('sentence_boundaries', '') else [])
                           + (['S1 security entities', 'S3 scope', 'S2 in-sentence relations', 'S4 concepts and record links'] if security else ['F1 anchors'])
                           + ['F2 typing', 'F3 version owner'] + (['F2d PRODUCT to SOFTWARE'] if product_to_software else []),
                           'frontend': builder.identity, 'target': target}
    return g
