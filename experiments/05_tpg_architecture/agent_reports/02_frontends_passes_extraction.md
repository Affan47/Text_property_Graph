# TPG extraction: frontends, passes, security rules, learned extraction, version history

Scope: how graph content is produced in `EPSS_TPG/01_tpg/`. All paths below are relative to
`EPSS_TPG/01_tpg/` unless absolute. "core" = `01_core/tpg/`,
"ext" = `10_extensions/`. Read-only analysis. I also ran the production frontend (v7 + v5/v6/v7
corrections) in memory on three short sentences; examples are quoted in section 6.

## 0. Executive summary: what actually produces the production graph

The production cache (combined v2, repaired into v3) is NOT built by any of the "headline"
frontends/passes. The real production path (`ext/tpg_combined_v2/graphs.py:15-27, 86-147`) is:

1. For every source document (description / social post / webpage summary), run
   `Pipeline = TPGPipeline(frontend=v7.Frontend, passes=[DiscoursePass, EntityRelationPass, v7.TopicPass, SecurityRelationsPass])`.
2. `v7.Frontend` MRO = `SpacyFrontendV6 -> v3.ProductVersionFrontend -> v2 -> v1 -> SecurityFrontend -> SpacyFrontend`.
   (`ext/tpg_combined_v2/security_v7.py:33`). That is: spaCy `en_core_web_sm` parse + regex/gazetteer security overlay +
   product/version ownership rules + version-shaped-verb guard + v7 CVE regex/keyword/code-element overrides.
3. `v1.replace_version_edges` (via v2..v4 `run`) rebuilds HAS_VERSION edges; `v4` removes same-span COREF (a no-op in v2 production because COREF is never produced).
4. Post-hoc dict-level corrections on the exported GraphSON: `v5.correct -> v6.correct -> v7.correct` (`graphs.py:89`).
5. Per-document graphs are concatenated under one DOCUMENT root with ids/offsets shifted (`graphs.py:90-147`).
6. v3 cache (`ext/tpg_combined_v3/cache.py:99-112`) applies one more correction layer,
   `tpg_combined_quality_v1/reviewed_correction.py` (policy `combined_annotation_v8_preview_v1`), producing the "corrected compact" cache.

NOT in production: `CoreferencePass`, `CrossModalPass`, `ModelSecurityFrontend`, `HybridSecurityFrontend`,
`PatternFrontend`/`DomainPipeline`, GLiNER2 learned extractor, `EmbeddingPass`. No AMR or SIMILARITY edge
generator exists anywhere in the code base (only enum entries). "SRL" is a dependency-label lookup table, "RST" is a
discourse-marker string matcher, "topics" are top-5 lemma frequencies.

Production-cache evidence (v2 sweep, 52,276 graphs, `EPSS_TPG/05_results/08_fresh_studies/05_graph_quality_v1/review/REPORT.json`,
totals for "previous" + "reddit" datasets): no COREF edges, no MENTION nodes, no AMR_EDGE, no SIMILARITY, no CONCEPT nodes.
SEC_* edges are overwhelmingly SEC_HAS_VERSION (30,516 + 42,183). All other SEC types together are ~4,000 + ~1,150
(see section 2.4). SEC_LOCATED_IN and SEC_USES_FUNCTION have count 0; SEC_MITIGATED_BY, EXPLOITED_BY, AFFECTS, THREATENS are in the tens.

## 1. Frontends

### 1.1 `BaseFrontend` (`core/tpg/frontends/base.py:24-62`)
Abstract: `parse(text, doc_id) -> TextPropertyGraph`. Docstring mentions AMR and Stanza frontends; neither exists.

### 1.2 `SpacyFrontend` (`core/tpg/frontends/spacy_frontend.py`) - the real parser layer
- Relies on spaCy pipeline `en_core_web_sm` (tok2vec, tagger, parser, attribute_ruler, lemmatizer, ner). If the model is
  missing it silently falls back to `spacy.blank("en")+sentencizer` (lines 99-106): no POS/DEP/NER/NP chunks, verbs from a
  hard-coded `_COMMON_VERBS` list (39-53). The production Builder refuses this (`require(frontend._has_parser)`, `graphs.py:57`).
- Paragraphs: split on blank lines `\n\s*\n` (138-151); each paragraph parsed separately by `self.nlp(para_text)` (172).
- Nodes created (all with exact char offsets):
  - DOCUMENT (154, text truncated to 200 chars), PARAGRAPH (166), SENTENCE (188, offsets adjusted to stripped text)
  - TOKEN (200-213): text, lemma, POS, dep, spaCy entity type/IOB, token_idx
  - ENTITY from `sent.ents` (220-233), `entity_type=ent.label_` (spaCy OntoNotes labels: ORG, PERSON, GPE, DATE, CARDINAL, PRODUCT, ...), `source="spacy_frontend"`
  - PREDICATE for each content verb (236-252): `pos_=="VERB"`, dep not aux/auxpass, not in `_AUXILIARY_VERBS` (385-392). `AUX` tokens are excluded here but `assertion_pairs` (contracts.py:79) does accept AUX.
  - ARGUMENT + SRL_ARG (254-279): for every child of a predicate whose `dep_` is a key of `_DEP_TO_SRL` (58-78), create an ARGUMENT node with `srl_role` from the table, an edge ARGUMENT->TOKEN BELONGS_TO, and TWO SRL_ARG edges (token->predicate and argument->predicate, 273-279). So every argument is represented twice.
  - NOUN_PHRASE from `doc.noun_chunks` (282-299, `_index_noun_chunks` 368-383)
  - CLAUSE for tokens with dep in {advcl, relcl, ccomp, acl}, text = whole subtree joined by spaces (394-416)
  - VERB_PHRASE = verb + aux/auxpass/neg/prt/advmod children; only emitted if more than one token (418-443)
- Edges: CONTAINS (hierarchy), BELONGS_TO (span->token), DEP (head->child with `dep_label`, 313-323), NEXT_TOKEN
  (326-328 within sentence; cross-sentence edges flagged `cross_sentence`, 342-360), NEXT_SENT, NEXT_PARA.
- "SRL" is NOT semantic role labelling. `_DEP_TO_SRL`: nsubj->ARG0, nsubjpass->ARG1, dobj->ARG1, iobj->ARG2, agent->ARG0,
  advmod->ARGM-ADV, neg->ARGM-NEG, mark->ARGM-DIS, npadvmod/tmod->ARGM-TMP, prep->ARGM-LOC, oprd/acomp/dative->ARG2,
  xcomp/ccomp/attr->ARG1. It is a 1-to-1 lookup on the spaCy dep label; no model, no frame lexicon. The `prep -> ARGM-LOC`
  guess was found wrong (any preposition is "locative") and is repaired post hoc by v7 (section 5).
- Known quirks: `nsubjpass`->ARG1 and passive `agent`->ARG0 are right in spirit; `csubj`, `obj`, `nsubj:pass` (UD v2 names) are not in the table, but en_core_web_sm uses the ClearNLP labels so this is fine for the current model. `dative`/`oprd` are rare.

### 1.3 `SecurityFrontend` (`core/tpg/frontends/security_frontend.py`) - rule-based domain overlay
`parse()` (387-420): spaCy parse -> `_extract_cve_ids`, `_cwe`, `_versions`, `_software`, `_code_elements`, then
`_vuln_types`, `_impacts`, `_attack_vectors` (sharing one overlap list, VULN_TYPE claims first), `_severity`, `_remediation`,
then `_create_security_edges` -> `attach_provenance` + `emit_security_relations(graph)` (typed=False, i.e. generic
ENTITY_REL edges with `entity_rel_type=<label>`; typed SEC_* edges only come from `SecurityRelationsPass`).
Each ENTITY created through `_add_security_entity` (431-451) carries `entity_type` (e.g. "CVE_ID"), `domain_type`
(narrow subtype), `confidence` (a hard-coded constant, NOT a probability), `source="security_frontend"`.

Entity types and detection (all rules; no ML):

| entity_type | domain_type / subtype | Detection | conf | lines |
|---|---|---|---|---|
| CVE_ID | vulnerability_id | `CVE[‐‑‒–—―\-]\d{4}[‐‑‒–—―\-]\d{4,}` (IGNORECASE; accepts Unicode hyphens). Overridden in v7 by `(?<![\w])CVE[HYPHENS]\d{4}[HYPHENS]\d{4,}(?!\d)` | 1.0 | 44, 453-461; v7:34-37 |
| CWE_ID | weakness_class | `CWE-\d{1,4}` IGNORECASE (no Unicode hyphen, no "CWE 79" form) | 1.0 | 46, 463-470 |
| VERSION | software_version | core: `\b\d+\.\d+(?:\.\d+)*(?:-[a-zA-Z0-9]+)?\b`, needs "." and len>=3; skipped if CVSS-score-shaped (`^(10(\.0)?\|[0-9]\.[0-9])$`) and `cvss\|base score\|severity score` within 80 chars before/16 after, or followed by "/10". Replaced by v1-v3 regexes (section 5) | 0.8 | 47, 472-500 |
| SOFTWARE | software_product | Pass 1: ~150-entry gazetteer `_SOFTWARE_NAMES` (apache, nginx, openssl, linux kernel, windows, python, java, django, log4j, struts, jackson, telerik, confluence, sharepoint, vmware, citrix, fortinet, fortios, palo alto, cisco, asa, adc, big-ip, moveit, aws, azure, lambda, ec2, ...), longest-first, case-insensitive, alnum boundaries. Pass 2: `_VENDOR_PRODUCT_PATTERN` = 1-4 capitalised words (+optional UI/API/Server/...) immediately before `\d+\.\d+` | 0.9 / 0.65 | 104-155, 502-552 |
| CODE_ELEMENT | code_construct | regex: `strcpy\|strcat\|sprintf\|gets\|scanf\|memcpy\|memmove\|malloc\|free\|printf\|fprintf\|eval\|exec\|system\|popen\|fork\|[a-z_][a-z0-9_]*\(\)` (IGNORECASE, so "system", "free", "exec", "gets" as plain English words match); plus phrase list `_CODE_CONSTRUCT_PHRASES` (serialization, deserialization, reflection, object graph, template engine, xml parser, request handler, cookie, buffer, stack frame, middleware, sql query, ...) | 1.0 / 0.75 | 70-100, 554-590 |
| VULN_TYPE | 38 subtypes (buffer_overflow, uaf, double_free, null_deref, race_condition, cmd_injection, sqli, xss, csrf, ssrf, xxe, ldap/code/template injection, deserialization, unsafe_reflection/eval, path_traversal, file_read/write, input_validation, access_control, missing_auth/authz, improper_authz, weak_crypto, hardcoded_creds, prototype_pollution, redos, format_string, out_of_bounds, ...) | phrase dict `_VULN_TYPES` (276-332), lowered text, lookaround alnum boundaries, longest-first | 0.95 | 276-332, 649-656 |
| IMPACT | rce, dos, info_disclosure, data_breach, data_exposure, privesc, auth_bypass, sqli, xss, path_traversal, ssrf, csrf, memory_corruption, uaf, double_free, integer_overflow, heap/stack/buffer_overflow, out_of_bounds | phrase dict `_IMPACT_TYPES` (215-273): "arbitrary code execution", "execute arbitrary code", "denial of service", "information disclosure", "privilege escalation", ... Overlaps with VULN_TYPE are resolved in favour of VULN_TYPE (runs first, shared span list) | 0.90 | 215-273, 643-647 |
| ATTACK_VECTOR | remote, network, local, physical, adjacent_network, user_input, crafted_input, malicious_input, attacker | phrase dict `_ATTACK_VECTORS` (159-212): "remote attacker", "remote", "over the network", "network", "local", "physical", "adjacent", "crafted request", "specially crafted", "malicious file", plus generic "an attacker", "the attacker", "attackers can", "allows attackers", "allow an attacker", ... | 0.85 | 159-212, 637-641 |
| SEVERITY | critical/high/medium/moderate/low/informational (domain_type = the word) | `(critical\|high\|medium\|moderate\|low\|informational)\s+(severity\|risk\|impact\|cvss score\|cvss\|score\|vulnerability\|flaw\|priority\|confidence)`; fallback bare word followed by punctuation/end only if cve/cvss/vulnerab*/flaw/exploit*/severity within +-60 chars. NOTE: numeric CVSS scores are NOT captured as entities (the `_CVSS_PATTERN` at 48-53 is dead code) | 0.92 / 0.7 | 56-65, 658-686 |
| REMEDIATION | upgrade, patch, update, workaround, mitigation, disable_feature, restrict_access, network_block | 15 regexes (337-358): "upgrad\w* to (version)? X", "update to", "upgrade/upgrading", "patch\w* (by)? applying/installing", "apply the patch", "security patch", "patched version", "(should/must/recommended) (be) updated/upgraded/patched/installed", "fix(ed) in (version)? X", "workaround", "mitigat\w+", "remediat\w+", "disabl\w+ \w+", "restrict\w* \w+", "firewall rule/block" | 0.85 | 335-359, 688-703 |

Quirks visible in real output: REMEDIATION text captures `\S+` so it includes trailing punctuation
("upgrade to version 2.4.52."); "network" in "block the network" is tagged ATTACK_VECTOR; "buffer" inside "buffer overflow" is tagged CODE_ELEMENT;
"local" matches "local attackers" only as the single word.

### 1.4 `ModelSecurityFrontend` (`core/tpg/frontends/model_security_frontend.py`) - NOT in production
Zero-shot prototype similarity with SecBERT (default `jackaduma/SecBERT`, hard error if not loadable, no fallback, 239-244).
- `ENTITY_PROTOTYPES` (66-117): 10 types x 3 natural-language descriptions; prototype = mean embedding of the 3 phrases.
- `SENTENCE_CATEGORIES` (120-128): 7 sentence classes; each sentence node embedding is cosine-matched; result stored in `extra["security_category"]` (323-354). It is stored only; nothing downstream consumes it.
- Entity extraction (356-417): candidates = every NOUN_PHRASE and every spaCy ENTITY with an embedding; best prototype by cosine; accept if >= 0.45 (default); create ENTITY with `source="model_security_frontend"`, `confidence=cosine`. There is no training, no negative class (every noun phrase is forced into one of 10 security types if its best cosine is >= 0.45; BERT-like mean-pooled embeddings have high baseline cosine, so this threshold is weakly selective), and no calibration.
- Then `emit_security_relations` (same rules as rule frontend).
- Embedding via `tpg.embeddings.embed_graph` (token embeddings stored in `extra["embedding"]`).

### 1.5 `HybridSecurityFrontend` (`core/tpg/frontends/hybrid_security_frontend.py`) - NOT in production
Subclass of `SecurityFrontend`; after the rule parse, runs the same prototype similarity (233-285) but only keeps model
entities whose span does not overlap ANY rule entity (`_merge_entities` 287-334: "rule wins"). The docstring promises
`source="hybrid_merged"` with boosted confidence when both agree; that is never implemented (no code path creates it).
`use_model=False` returns the rule graph. Edges are re-emitted after the merge (352-356); duplicates are suppressed by
`add_edge` identity check (`schema/graph.py:177-182`). `get_comparison_stats` (358-394) is used by `02_examples/01_scripts/compare_frontends.py`.

### 1.6 `PatternFrontend` (`core/tpg/frontends/pattern_frontend.py`) - NOT in production for security
Generic declarative overlay: any `DomainSpec` (`tpg/schema/domain.py`: security, medical, legal, financial, scientific, general) gives
regexes/keywords per entity label (longest-first overlap resolution, 83-92) and relation rules. Produces ENTITY/CONCEPT nodes
with `entity_type=domain_type=rule.label`, ENTITY_REL edges from `assertion_pairs` (the same verb-dependency rule as the generic pass) filtered by subject/object labels and trigger lemmas (136-153).
`DomainPipeline("security")` bypasses it and uses `SecurityFrontend` (`pipeline.py:220-223`); tests assert a single security frontend (`test_robust_tpg.py::test_security_domain_has_single_frontend`).

## 2. Security relations in full

### 2.1 Shared evidence machinery (`core/tpg/contracts.py`)
- `covering_sentence` (23-27) finds the sentence whose span contains an entity span.
- `sentence_evidence(src,tgt)` (47-59): returns None unless both mentions lie inside ONE sentence; else a dict with `sentence_id, sent_idx, char_start/end, text (whole sentence), source_span, target_span, method="dependency_rule", status="candidate", graph_version`.
- `assertion_pairs(graph)` (62-110): the ONLY verb-based relation detector. For every TOKEN with POS in {VERB, AUX}: collect subjects (nsubj/csubj, or agent->pobj), objects (dobj/obj/attr/oprd/dative, or prep->pobj/obj, or passive subject), mapped to entity mentions via span containment of the token. Polarity "negated" if any child has dep `neg`; modality "possible" if any child lemma in {may, might, could, can}; else affirmed/asserted. Yields (source entity, target entity, predicate lemma, evidence dict with `predicate_span, polarity, modality, predicate`). Compound entities are matched via token containment; self-pairs and duplicate pairs are skipped.
- `attach_provenance` (30-44) re-links sentence->entity CONTAINS and entity->token BELONGS_TO from spans and sets `extra.span_available`.

### 2.2 `emit_security_relations` (`core/tpg/passes/security_relations.py:75-149`)
Rule table (line 83-94): (source entity_type, target entity_type, label, trigger predicate lemmas). Source/target entities are indexed by sentence; only same-sentence pairs.

| SEC edge | Source -> target | Verbal trigger lemmas (via `assertion_pairs`) | Non-verbal fallback (single-source & single-target in the sentence) |
|---|---|---|---|
| SEC_AFFECTS | CVE_ID -> SOFTWARE | affect, impact, contain | only text between the two spans matching `\s+(may/might/could/can/does/do\s+)?(not\s+)?affects?\s+(the\s+)?` (line 130); sets polarity negated/affirmed, modality possible/asserted, method `explicit_affects_phrase` |
| SEC_HAS_VERSION | SOFTWARE -> VERSION | none (any verb allowed) | gap target.start - source.end in [0,32] chars (138-141); `unambiguous_sentence_annotation`. In production replaced by v1 ownership logic (2.5) |
| SEC_CLASSIFIED_AS | CVE_ID -> CWE_ID | none | single CVE and single CWE in the sentence -> edge, polarity/modality "unspecified" |
| SEC_LOCATED_IN | VULN_TYPE -> CODE_ELEMENT | locate, contain | none (non-verbal only allowed for the three attribute labels) |
| SEC_EXPLOITED_BY | CVE_ID -> ATTACK_VECTOR | exploit, allow | none |
| SEC_CAUSES | ATTACK_VECTOR -> IMPACT | cause, allow, lead, result, trigger | none |
| SEC_MITIGATED_BY | CVE_ID -> REMEDIATION | mitigate, fix, patch, resolve | none |
| SEC_USES_FUNCTION | CVE_ID -> CODE_ELEMENT | use, call, affect | none |
| SEC_THREATENS | ATTACK_VECTOR -> SOFTWARE | threaten, attack, exploit | none |
| SEC_HAS_SEVERITY | CVE_ID -> SEVERITY | none | single CVE + single SEVERITY in the sentence |

Qualifiers on every edge (in `EdgeProperties.extra`, `evidence` dict): `method` (`dependency_rule`, `explicit_affects_phrase`, `unambiguous_sentence_annotation`, `explicit_adjacent_product_version`), `status="candidate"`, `polarity` (affirmed/negated/unspecified), `modality` (asserted/possible/unspecified), `relation_kind` ("attribute" for HAS_VERSION/CLASSIFIED_AS/HAS_SEVERITY else "assertion"), `predicate`, `predicate_span`, `source_span`, `target_span`, `sentence_id`, whole-sentence `text`, `graph_version`. v1 HAS_VERSION adds `version_operator` and `qualifier_span/text`. There is no numeric confidence on edges: confidence exists only on ENTITY nodes as a constant. In v3 production, `anchor` ("target"/"other") is added when a CVE endpoint is the record's target CVE (`graphs.py:149-153`).
Typed vs generic: `typed=False` (frontends) -> `EdgeType.ENTITY_REL` with `entity_rel_type=LABEL`; `typed=True` (`SecurityRelationsPass`) -> `SecurityEdgeType.<LABEL>`. In production v7 `correct()` deletes the generic ENTITY_REL copies of the ten labels (`security_v7.py:214-217`), so only SEC_* typed edges remain, plus predicate-lemma ENTITY_REL edges from `EntityRelationPass`.

### 2.3 Structural consequence: most SEC relations cannot fire
Seven of the ten rules have a CVE_ID source, and descriptions rarely contain the CVE ID in the text. The saved rule baseline on 3 NVD descriptions
(`09_annotation/04_rule_baseline/01_pilot/predictions.json`) yields entities but ZERO claims for all three, e.g. CVE-2006-0225 -> {SOFTWARE OpenSSH, IMPACT "execute arbitrary commands"}, no relation. The v2 sweep counts confirm this (2.4). The quality report says explicitly that no false target CVE entity is inserted into descriptions that omit the ID (REPORT.txt section 3).
The three rules not anchored on CVE_ID (HAS_VERSION, CAUSES, THREATENS, LOCATED_IN) depend on verb triggers that rarely fit (e.g. "remote attacker ... execute arbitrary code" gives a generic ENTITY_REL "execute" but no SEC_CAUSES because "execute" is not a trigger).

### 2.4 Measured SEC edge counts in the v2 production sweep (REPORT.json)
| Edge | "previous" dataset | "reddit" dataset |
|---|---:|---:|
| SEC_HAS_VERSION (explicit_adjacent_product_version) | 30,516 | 42,183 |
| SEC_HAS_SEVERITY | 3,359 (3,341 unambiguous-annotation, 18 dep-rule) | 708 |
| SEC_CLASSIFIED_AS | 239 | 276 |
| SEC_CAUSES | 80 | 157 |
| SEC_AFFECTS | 18 | 3 |
| SEC_THREATENS | 15 | 0 |
| SEC_EXPLOITED_BY | 12 | 0 |
| SEC_MITIGATED_BY | 0 | 10 |
| SEC_LOCATED_IN, SEC_USES_FUNCTION | 0 | 0 |
| ENTITY_REL (predicate lemma, dependency_rule) | 99,767 | 7,852 |
Anchor: 542/199 edges attach to the target CVE, 3,086/798 to some other CVE. Entity counts: spaCy ORG 1.10M (previous), security CVE_ID 102k/246k, SOFTWARE 292k/93k, VERSION 104k/88k, IMPACT 121k/52k, REMEDIATION 35k/28k.

### 2.5 Product/version ownership (v1 -> v3, production)
`ext/tpg_security_product_v1.py` replaces the core "nearest SOFTWARE" idea:
- `VERSION_RE` (17-20) full numeric span incl. `-rc1`, `+build`, optional `v`/`v.` prefix (literal prefix kept separately); filtered by `SCORE_RE` (CVSS/base score prefix), "/10" suffix, IP/address cue.
- `owner_candidate` (45-91): the text between sentence start and version must end with a BRIDGE (`: `, `version(s)`, `from n/a`, bound words `before|prior to|through|up to and including|up to|at least|<=|>=|<|>`); a PRODUCT_RE (capitalised word / compound id sequence up to 14 tokens incl. connectors for/of/the/and/plugin/theme/server/package/|) or gazetteer name must be immediately adjacent. Abstains with a recorded reason: `unsupported_version_context`, `no_adjacent_named_product`, `coordinated_owner_requires_review`, `not_a_supported_product_name`, `conflicting_version_bounds`.
- Operators (30-31): before/prior to -> `<`, through/up to and including -> `<=`, at least -> `>=`, `up to` -> `upper_bound_unspecified_inclusivity`, otherwise `mentioned_version`; trailing "and prior/earlier/later/above" -> `<=`/`>=`.
- HAS_VERSION edges carry `interpretation: "Named product/version mention; not a claim of affected or fixed status."`

## 3. Passes (heuristic vs model; production status)

| Pass | Code | What it really does | Model or heuristic | In production v2/v3? |
|---|---|---|---|---|
| CoreferencePass | `passes/enrichment.py:35-158` | (a) COREF chain between repeated entities with identical lower-cased text (`method=repeated_surface`, status=candidate), cluster id per distinct string; (b) pronoun (he/she/it/they/this/that/which/...) -> MENTION node + COREF edge to the most recent spaCy-entity candidate of compatible type (male/female -> PERSON; "it" -> not PERSON; "they" -> ORG/NORP/GPE; others any), abstaining unless exactly one distinct candidate text | heuristic (string identity + type match) | NO. Not in `components()` pass list. Used only in the 56-CVE v4 development artifacts (DQ14/DQ15 coref ablations: 92 repeated, 98 total COREF) and generic `TPGPipeline` default |
| DiscoursePass | 161-247 | For sentence i>0: if it starts with a marker or contains ", marker " / ", marker,", add `RST_RELATION(prev->sent, rst_label=cause/result/contrast/concession/elaboration/temporal/condition/summary, marker=...)`; else `DISCOURSE{relation: continuation}`. ~70 marker strings. Always links to the previous sentence (the `link_range` variable at line 232 is computed but unused). | heuristic lexicon | YES (production). 105,692 RST_RELATION / 1.65M DISCOURSE in "previous" sweep. Not a real RST parser: no EDUs, nuclearity or tree. Ambiguous markers ("since", "so", "still", "also", "first", "then") are mapped to a single label. |
| EntityRelationPass | 250-279 | Every `assertion_pairs` tuple becomes `ENTITY_REL(entity_rel_type=predicate lemma)` with evidence | rule over spaCy deps | YES. 99,767 / 7,852 edges. Predicates like "be", "execute" produce edges of weak semantic value |
| TopicPass | 282-338 | Top-5 most frequent lemmas (not in a ~60-word stoplist, len>2) become TOPIC nodes; DISCOURSE edge (`topic_relevance`) to every sentence containing the lemma | frequency heuristic (no LDA/embeddings) | Replaced by `v7.TopicPass` (`security_v7.py:63-85`: spaCy stop-word list, alphabetic-only, no URLs; same top-5 logic). Always exactly <=5 topic nodes per document, e.g. 'allow','attacker','arbitrary','buffer','apache'. v8 repair removes CVE/CWE-id topics |
| SecurityRelationsPass | `passes/security_relations.py:51-72` | typed SEC_* edges via `emit_security_relations(typed=True)` | rules | YES |
| SRL | (spacy_frontend 254-279) | dep-label lookup | heuristic | YES (frontend, not a pass) |
| AMR | none | `EdgeType.AMR_EDGE`/`amr_label` exist in the schema and `relation_features`, but no code creates them | not implemented | NO |
| SIMILARITY | none | enum only | not implemented | NO |
| EmbeddingPass | `tpg/embeddings.py` (via `TPGPipeline(embedding_model=...)`) | contextual token vectors | real encoder (SecBERT or others) | NOT inside graph build. Production embeds in a separate frozen SecureBERT 2.0 stage (`ext/tpg_combined_v3/embeddings.py`) |
| CrossModalPass | `passes/cross_modal.py:59-320` | With a Joern CPG GraphSON: aligns each CODE_ELEMENT entity to a CALL/NAME node by whole-word substring (`extra.cpg_node_id`, `cross_modal=REFERS_TO`); VULN_TYPE x aligned-CODE_ELEMENT cross product -> `ENTITY_REL DESCRIBES`; ATTACK_VECTOR x aligned CODE_ELEMENT -> `ENTITY_REL MAPS_TO` if ANY REACHING_DEF edge enters the CPG node. Without a CPG: annotates entities with `inferred_cwe` from a 22-entry dict (buffer_overflow->CWE-120, uaf->CWE-416, sqli->CWE-89, ...). `CrossModalAligner.merge_graphs` (323-465) maps CPG labels to TPG node/edge types (METHOD->DOCUMENT, CALL->PREDICATE, REACHING_DEF->COREF, CDG->RST_RELATION...). The pass marks the graph `cross_modal_status = heuristic_alignment_not_validated_dataflow` (143). No taint analysis: "has_tainted_input" is "any REACHING_DEF edge targets the node" | heuristic | NO. No CPG data anywhere in the pipeline; used only by `CrossModalPipeline` and tests (`test_cross_modal_merge_preserves_schema_and_raw_properties`) |

## 4. Learned / model-based extraction and the benchmark

### 4.1 Claim contract (`core/tpg/extraction.py`, `security_claim_schema.json`)
Model-independent JSON contract (version 1.0): `SourceDocument`, a declarative schema (11 entity types: CVE_ID, VULNERABILITY, SOFTWARE,
VERSION, VERSION_RANGE, IMPACT, REMEDIATION, CWE_ID, SEVERITY, ACTOR, EXPLOITATION_EVENT; 8 relations: affects, affected_version,
fixed_version, has_impact, mitigated_by, classified_as, has_severity, reports_exploitation, with typed roles and required flags),
`validate_extraction` (exact char offsets, quoted text must equal source, role-type compatibility, participants inside evidence span, no duplicate
claims, polarity in {affirmed,negated,unresolved}, modality in {asserted,possible,conditional,recommended,unresolved}, scores null or [0,1], timestamps/cutoff for temporal leakage). It validates structure, not truth.

### 4.2 `learned_extraction.py` - GLiNER2 adapter (inference only; "never trains a model")
Pinned `gliner2==2.0.0`; hub snapshots require a 40-char commit SHA; no custom model code; sha256 of all checkpoint files recorded.
Windows of 128 words (32 overlap, 512 token budget); per window runs one `entities` schema and one `structure` per relation; keeps spans whose text quotes the source exactly and score >= 0.5; a claim's role fillers must each match EXACTLY ONE independently typed entity with identical offsets (else rejected); evidence = whole window (not a rationale); claim score null.
Saved result: `09_annotation/02_learned_suggestions/01_gliner2_smoke/` - model `fastino/gliner2-base-v1` (rev 79c3a777...), 3 CVE descriptions only:
CVE-2006-0225: 4 entities, 2 claims (affected_version + fixed_version for OpenSSH 4.2p1; the source says nothing about a fix -> semantically wrong), 5 rejections; CVE-2007-4475: 10 entities, 0 claims, 8 rejections; CVE-2008-1483: 6 entities, 2 claims (again an unsupported fixed_version), 6 rejections.

### 4.3 `rule_extraction.py` - current rules projected into the same contract
`RuleClaimExtractor` runs `SecurityPipeline(include_security_relations=True)` (core frontend, NOT the v7 production one) and maps entities (VULN_TYPE->VULNERABILITY; CVE_ID, SOFTWARE, VERSION, CWE_ID, IMPACT, REMEDIATION, SEVERITY same) and only four SEC edges (AFFECTS->affects, CLASSIFIED_AS, MITIGATED_BY, HAS_SEVERITY); HAS_VERSION, EXPLOITED_BY, CAUSES, ... are explicitly unmapped. Saved baseline on the same 3 sources: 5 entities, 0 claims.

### 4.4 Benchmark / evaluation / review code
- `extraction_benchmark.py prepare`: deterministic sample of 300 descriptions (`random.Random(42)`, one CVE per case-folded text group), no outcome labels copied, `available_at=null`. Result: `09_annotation/01_security_claims/annotations.json` = **300 records, all `unreviewed`, result null**.
- `extraction_evaluation.py`: exact-span set metrics (Counter-based TP/FP/FN, precision/recall/F1 or null) for entities, relations, qualified claims (with polarity+modality) and evidence claims; per-relation breakdown; unreviewed records never count as negatives; missing predictions fail.
- `extraction_review.py`: blind human-review packet (prepare), `baseline` (run rule extractor), `finalize` (promote reviewed packet to gold, requires named reviewer, timestamp, "full source reviewed"), `compare` (paired comparison of systems).
- `extraction_predict.py`: CLI wrapper running the GLiNER2 extractor, failures never become empty predictions.
- **No gold labels exist**: `05_human_review/01_pilot/report.json` says `completed_reviews: 0` for the 3-source pilot. No precision/recall/F1 for any extractor has ever been computed; the READMEs say so explicitly. Nothing was trained: the only "learned" component is a frozen third-party zero-shot model, and it is not wired into the TPG or the prediction pipeline.
- Related assistant (not human) reviews: DQ14 (`08_v4_semantic_review`): of 44 selected links, 17 supported / 20 unsupported / 7 ambiguous (repeated-text coref candidates of different type: 4/22 supported, pronoun candidates 0/6 supported, product-version links 10/10 supported). TRV02 (`09_v5_semantic_audit_v1`, 16 CVEs) catalogued the v5 error classes (table in section 5).
- Tests: `08_tests/test_extraction_contracts.py`, `test_extraction_review.py`, `test_learned_extraction.py` (all with scripted/fake engines; 72/92 passing counts recorded in `09_annotation/03_learned_verification`, `06_review_verification`).

## 5. Version history v1 -> v7 (+ v8 repair, v3 cache)

| Version | File | Change and rationale | Guarding tests (`08_tests/`) |
|---|---|---|---|
| core | `security_frontend.py` | Nearest-anything SEC edges, simple version regex | `test_robust_tpg.py` (assertion pairs, negation retained, provenance); audit findings F02 "Unrelated CVE/product pairs become assertions", F04 discourse marker prefix match, F05 security substring/function regex errors (`audit_mechanism.py` FINDINGS) already fixed in core |
| v1 (`security_product_version_v1`) | `ext/tpg_security_product_v1.py` | Source-bound product/version: full version spans (not truncated), adjacent-product-or-abstain, operators, drop CVSS/IP; HAS_VERSION edges rebuilt, both ENTITY_REL and typed copies. Rationale: proximity is not ownership | `test_security_product_v1.py` (real wording, no CVSS/filename fragments, abstain on coordination/distance/cross-sentence, qualifiers/spans, determinism, frozen core unchanged) |
| v2 | `..._v2.py` | Wildcard (`16.1.x`), `product-` prefixed, `build N`, `Patch N`, "(and prior)" bounds, parenthesised "(all versions"; unsupported forms recorded (`unsupported_wildcard_release`, ...). Adds GENERIC prefix guard, "file.php of" stripping, parser-split-name abstention, release-range abstention. Reason: DQ10 development preview | `test_security_product_v2.py`, `test_security_product_v2_audit.py` |
| v3 | `..._v3.py` | Fix confirmed collision: `F5 BIG-IP 16.1.x` lost because "IP" suffix was read as an IP-address cue; address cue now needs a non-compound boundary | `test_security_product_v3.py`, `_v3_audit`, `_v3_review` |
| v4 | `..._v4.py` | Delete COREF `repeated_surface` candidate edges whose two endpoints are the SAME span (two annotations of one occurrence: spaCy + security frontend), leaving distinct-span repeats | `test_security_product_v4.py`, `_v4_audit`, `_v4_semantics` |
| coref ablation v1 | `ext/tpg_coreference_ablation_v1.py` | Edge-only variants no_coref/repeated_only/all_coref of saved v4 graphs (0/92/98 COREF edges over 56 CVEs) | `test_security_coreference_ablation.py`, `_cache`, `_development(_v2)` |
| v5 | `..._v5.py` | Dict-level post-correction of saved v4 GraphSON: NER_TYPE_CONFLICT (spaCy PERSON/LOC/GPE/NORP/DATE/FAC vs same-span SOFTWARE; DATE/PERSON vs supported VERSION; PERSON vs CVE/CWE; ORG vs same-span IMPACT/VULN_TYPE), GENERIC_ATTACKER_NOT_VECTOR ("allow an attacker"), PRODUCT_REMOTE_NOT_VECTOR (Remote Desktop...), BARE_SYSTEM_NOT_CODE, NOMINAL_PREDICATE ("version" before a version; write/read/overflow/traversal/splitting inside a VULN_TYPE; "path normalization"), HARDWARE_NOT_SOFTWARE_VERSION (retyped `HARDWARE_VERSION`), orphan arguments and dependent relations | audits `09_annotation/09_v5_semantic_audit_*` (16 CVE TRV02: NER_TYPE_CONFLICT 10 events, GENERIC_ATTACKER 5, NOMINAL_PREDICATE 4, ORPHAN_ARGUMENT 8, ...); `test_security_product_audit.py` |
| v6 | `..._v6.py` | `SpacyFrontendV6._is_content_verb` rejects version-shaped tokens ("2.4.51" parsed as VERB); corrects saved v5 graphs (removes VERSION_SHAPED_PREDICATE, orphan arguments, dependency-rule relations) | `test_combined_semantics_v2.py` (via correct), `test_combined_quality.py` |
| v7 | `ext/tpg_combined_v2/security_v7.py` | Document-local correction: Unicode hyphen CVE regex; keyword/code-element extractors rewritten without text lowercasing offset risk; same-span security-vs-NER conflict (CVE vs ORG/DATE/LAW/PRODUCT/CARDINAL/PERSON; VULN_TYPE vs PERSON); `prep`/`mark` ARGUMENTs removed and replaced by object-of-preposition arguments `ARGM-PREP` with `preposition_lemma`; `mark` is no longer an argument; CLAUSE/VERB_PHRASE trailing whitespace trimmed, `member_token_ids/member_spans`, duplicate CLAUSE removal; entities crossing sentence boundaries flagged and excluded from SEC/ENTITY_REL; v7 TopicPass; documented compatible views retained (CARDINAL+VERSION, ORG+SOFTWARE) | `test_combined_semantics_v2.py` (document boundaries, Unicode offsets, target vs other CVEs, "security twins removed but verb relations kept", preposition object, phrase membership, whitespace clause CVE-2022-28859, conflicts and compatible views, deterministic rebuild) |
| v8 preview (applied in v3 cache) | `tpg_combined_quality_v1/correction.py`, `reviewed_correction.py` | Rules: CIS_SAFEGUARD_NOT_PRODUCT (numbered "Safeguard 3.1:" with CIS context/cisecurity.org link is a control not a product), VULN_WORD_NOT_CODE (free/buffer inside vulnerability phrase), BARE_SYSTEM_NOT_CODE, IDENTIFIER_NOT_GENERIC_NER, IDENTIFIER_NOT_TOPIC, AGENT_OBJECT (replace passive agent "by" with its object as ARG0). Counts on the reviewed set: AGENT_OBJECT 111, CIS_SAFEGUARD 71, VULN_WORD 21, BARE_SYSTEM 10, ID_TOPIC 8, ID_NER 7 | `test_combined_quality.py` (incl. genuine One Identity Safeguard retained, "by time" not agent), `test_combined_compact_v3.py` |
| combined v2 graph | `ext/tpg_combined_v2/graphs.py` | Document-bounded extraction, combined graph, `target_cve` flags, `anchor` (target/other), 88-dim edge features (64 hashed + 8 named flags + 16 preposition hash) | `test_combined_*` |

All correction modules are copy-on-write (parent graph preserved), idempotent, and they refuse to accept predictor/target fields. Each is a hand-written rule distilled from assistant-reviewed examples on a small development sample (16, 22, 56 CVEs); none is evaluated against human gold.

## 6. Known failure modes (with concrete evidence) and the tests that guard against them

Live check (production v7 + v5/v6/v7 corrections, in memory):
1. "CVE-2024-1234 is a buffer overflow in Apache HTTP Server 2.4.51 that allows a remote attacker to execute arbitrary code via a crafted request. Users should upgrade to version 2.4.52."
   - Correct: CVE_ID, SOFTWARE "Apache HTTP Server", VERSION 2.4.51 and SEC_HAS_VERSION(Apache HTTP Server -> 2.4.51, operator `mentioned_version`), VULN_TYPE, IMPACT rce, ATTACK_VECTOR remote/crafted_input.
   - Missed/odd: no SEC_AFFECTS (CVE -> product), no SEC_EXPLOITED_BY, no SEC_CAUSES ("execute" not a trigger); 2.4.52 is an unowned VERSION; spaCy DATE "1234" inside the CVE id and PRODUCT "Apache" remain as separate entities (only same-span conflicts are removed); `CODE_ELEMENT "buffer"` inside "buffer overflow" (rule only fixed in the v3 cache by VULN_WORD_NOT_CODE); `REMEDIATION "upgrade to version 2.4.52."` includes the full stop; ENTITY_REL "be" (CVE-> buffer overflow) is a generic copular edge.
2. "Denial of Service (DoS) in the Z-Wave S0 NonceGet protocol allows local attackers to block the network." Raw spaCy labels "Denial of Service" ORG (removed by v5/v7 same-span rule), but "network" is tagged ATTACK_VECTOR (false positive), "local" matched alone, ORG "the Z-Wave S0 NonceGet" includes an article, no relation produced.
3. "An issue in Laravel Framework 8 through 11 might allow a remote attacker to discover database credentials. ... This is a high severity vulnerability. However, the vendor disputes it." SOFTWARE is only "Laravel" (not "Laravel Framework"); spaCy FAC "Laravel Framework 8 through" (spurious phrase); the version range 8-11 is not captured; "high severity" is SEVERITY (fires on any sentence, no CVE needed for the entity); the dispute ("disputes it") is not extracted; `RST_RELATION contrast` for "However".

General failure classes (code references):
- **Generic NER types on security phrases.** spaCy ORG/PERSON/DATE/LAW/PRODUCT/CARDINAL labels on CVE ids, "Denial of Service", "Remote ..." etc. Only same-span exact conflicts are removed (v5:84-90, v7:117-121). Overlapping but not identical spans remain. TRV02 counted NER_TYPE_CONFLICT as the most frequent event (10 in 16 CVEs). Production still has 1.10M spaCy ORG entities ("previous" dataset), more than 3x the largest security entity type (SOFTWARE, 292k).
- **Nominal words as predicates** ("version", "write", "overflow", "traversal"): v5 NOMINAL_PREDICATE only for a short list; "insecure" parsed as verb in "due to insecure handling" is documented as unfixed (quality REPORT section 3); ",redteam" 8-char post yields a PREDICATE.
- **Version-shaped verbs** (e.g. "2.4.51" VERB): v6 guard.
- **Bare-word gazetteers**: "system", "free", "buffer", "exec", "gets", "network", "local", "remote", "low/high", "ghost", "edge", "spring", "express", "react", "lambda", "adc", "asa", "git" can be matched as code/software/vector; fixes exist only for system/free/buffer/Remote (v5/v8). Safeguard (CIS control vs product) fixed by v8 context rule; counts in the quality report: `code_word_inside_vulnerability_phrase` 15,869 (reddit) / 7,084 (previous), `capitalized_system_code_candidate` 3,037/5,567, `bare_by_agent` 13,748/70,744, `generic_type_on_security_identifier` 202/1,908, `safeguard_version_candidate` 15,815/2 (the 2 are genuine).
- **Generic attacker phrases as ATTACK_VECTOR** ("allows an attacker"): v5 GENERIC_ATTACKER_NOT_VECTOR; plain "an attacker"/"the attacker" are still in the dictionary (only the "allow..." forms trigger the regex `(?:allows?\s+)?(?:an?\s+)?attackers?`).
- **Missed or truncated products**: product name truncation ("Laravel Framework 8 through"), ranges "8 through 11", lists, "2022 SU6", "Java update N", integer-only builds; v2 left 67 of 110 version mentions unowned in the 56-CVE packet (`07_product_version_review/README.md`); coordination ("A and B before 3.2") abstains.
- **Coreference**: repeated-surface linking connects different-typed same-string entities and pronouns often take the wrong antecedent (DQ14: 0/6 supported pronoun links, 4/22 supported different-type repeats). It is therefore absent in production.
- **CVE-anchored relations starve** (2.3). Sentences without a CVE id get no AFFECTS/EXPLOITED_BY/MITIGATED_BY.
- **Severity**: only a categorical word; numeric CVSS never extracted; "low"/"high" bare fallback is within 60 chars of cve|vulnerab*|flaw|exploit*|severity (can misfire).
- **Discourse**: marker lexicon is context-blind ("since", "so", "still", "also"); "after/before/if/so" only recognised at sentence start or after ", ".
- **Model frontends** have no training/negatives; every noun phrase gets one of ten labels once cosine >= 0.45; no evaluation exists.
- **Documented code/doc mismatches**: base.py mentions AMR/Stanza frontends; `hybrid_merged` source and "boosted confidence" are documented but not implemented; `DiscoursePass` `link_range` unused; `_CVSS_PATTERN` unused; the doc `03_SECURITY_TPG_REFERENCE.md:449` calls the dependency table "SRL (semantic role labeling)".

Which tests guard which behaviour (`08_tests/`): product/version ownership and abstention: `test_security_product_v1/v2/v3.py`; COREF candidate filtering and ablation: `test_security_product_v4.py`, `test_security_coreference_ablation.py`; per-document boundaries, Unicode hyphens/offsets, target-vs-other CVE, preposition objects, phrase membership, NER conflict vs compatible views: `test_combined_semantics_v2.py`; v8 repairs (agent object, system/free/buffer, Safeguard, CVE-as-topic): `test_combined_quality.py`; assertion pairs/negation/modality, single security frontend, idempotent enrichment, discourse marker boundaries and ambiguous coreference abstention, GraphSON round-trip, PyG edge semantics: `test_robust_tpg.py`; claim contract/gold/review/learned adapter: `test_extraction_contracts.py`, `test_extraction_review.py`, `test_learned_extraction.py`. `audit_security.py`/`audit_mechanism.py` are probes, not assertions of correctness. All tests check structural/provenance invariants and specific regression cases; none measures extraction accuracy on a held-out labelled set.

## 7. Code that exists but is not used in production
- `CoreferencePass` and MENTION nodes (only in the 56-CVE v4 research artifacts and the generic default pipeline).
- `CrossModalPass`, `CrossModalAligner`, `CrossModalPipeline`; CrossModalEdgeType (REFERS_TO etc.), no CPG data exists.
- `ModelSecurityFrontend`, `ModelSecurityPipeline`, `HybridSecurityFrontend`, `HybridSecurityPipeline` (SecBERT prototype NER; sentence category labels are never consumed).
- `PatternFrontend` / `DomainPipeline` for medical/legal/financial/scientific/general domains.
- `GLiNERClaimExtractor`, `extraction_predict.py`, `extraction_review.py` (infrastructure for a future human-reviewed benchmark; 300 unreviewed records).
- `RuleClaimExtractor` (uses core `SecurityPipeline`, not the production v7 pipeline).
- `_CVSS_PATTERN`; `_extract_keyword_entities` core version (overridden by v7 in production); core `_extract_versions`/`_extract_software` (replaced by v1-v3).
- Schema-only: AMR_EDGE, SIMILARITY, CONCEPT node (used only by PatternFrontend/CrossModal), PARAGRAPH-level `NEXT_PARA` exist and are used; `EdgeType.AMR_EDGE` has no producer.
- Chatbot/app (`03_application`, `04_chatbot`) use `TPGPipeline`/`DomainPipeline` defaults, not the production extraction.
