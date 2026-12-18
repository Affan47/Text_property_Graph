# TPG core: schema, graph, pipeline, contracts, export (read-only analysis)

Root: `EPSS_TPG/01_tpg/01_core/tpg/` (abbreviated `tpg/` below). Frontend and pass files are cited only where they create nodes/edges.
Reference graphs in `01_tpg/02_examples/02_graphson/` were also inspected with a small read-only Python snippet.

## 0. Architecture in one paragraph
A frontend (spaCy, or spaCy + security rules, or + SecBERT) parses text into a `TextPropertyGraph` (in-memory typed multigraph, `schema/graph.py`). `TPGPipeline.run` then calls `attach_provenance`, runs passes (coref, discourse, entity relations, topic, optional security relations, optional embeddings) and calls `attach_provenance` again (`pipeline.py:71-79`). Exporters write GraphSON (`GraphSONExporter`) or a PyG-ready dict (`PyGExporter.export`), which `to_pyg_data` turns into `torch_geometric.data.Data`. The design copies Joern's CPG vocabulary (DOCUMENT~METHOD, SENTENCE~METHOD_BLOCK, ...).

## 1. Node types (`schema/types.py:30-69`, `NodeType`, 13 values, order = one-hot index)

| idx | Type | Meaning | Created by (file:line) | Required / invariants |
|---|---|---|---|---|
| 0 | DOCUMENT | root, one per graph | `spacy_frontend.py:154` (text[:200], span 0..len(text)) | `validate()` demands exactly one (`graph.py:317-321`) |
| 1 | PARAGRAPH | block split on blank lines (`\n\s*\n`), `para_idx` set | `spacy_frontend.py:166` (text[:100]) | `DOCUMENT -CONTAINS-> PARAGRAPH`; chained by NEXT_PARA |
| 2 | SENTENCE | spaCy sentence, stripped text; char offsets are of stripped text | `spacy_frontend.py:188` | each must have >=1 TOKEN child (validate `graph.py:341-347`); chained by NEXT_SENT; `sent_idx` is global across paragraphs |
| 3 | TOKEN | spaCy token; lemma/pos/dep/entity IOB, `token_idx` is index within sentence | `spacy_frontend.py:200` | `SENTENCE -CONTAINS-> TOKEN`; chained by NEXT_TOKEN. Without a parser: lemma=text.lower(), pos/dep empty |
| 4 | ENTITY | spaCy NER span (`entity_type`=spaCy label), or security/domain entity (`entity_type`=CVE_ID, SOFTWARE, VERSION, ... plus `domain_type`) | `spacy_frontend.py:221`; `security_frontend.py:438` (`_add_security_entity`); `hybrid_security_frontend.py:318`, `model_security_frontend.py:401` (model-found, `extra["embedding"]`); `pattern_frontend.py:102` | span anchored; SENTENCE-CONTAINS and BELONGS_TO tokens added (also by `attach_provenance`, `contracts.py:451-454`) |
| 5 | PREDICATE | content verb (VERB, not aux) | `spacy_frontend.py:238` | `SENTENCE -CONTAINS->`, `BELONGS_TO` its token |
| 6 | ARGUMENT | dependent of a predicate whose dep is in `_DEP_TO_SRL`; `srl_role`, `dep_rel` | `spacy_frontend.py:259` | only with parser. NOT linked from SENTENCE by CONTAINS (no `add_edge(sent, arg)`), and not in the `attach_provenance` CONTAINS list |
| 7 | CONCEPT | abstract category; produced ONLY by `PatternFrontend` for rules with `node_kind="concept"` | `pattern_frontend.py:99-102` | The rule/hybrid/model security frontends never make CONCEPT (all ENTITY). `emit_security_relations` and `assertion_pairs` do read CONCEPT, so it matters only for DomainPipeline("medical"...) |
| 8 | NOUN_PHRASE | spaCy noun chunk | `spacy_frontend.py:285` | parser only |
| 9 | VERB_PHRASE | verb + aux/neg/prt/advmod dependents; only created if >1 token | `spacy_frontend.py:435` | parser only |
| 10 | CLAUSE | subtree of advcl/relcl/ccomp/acl token | `spacy_frontend.py:407` | parser only; text is `" ".join(token texts)` (not source substring) |
| 11 | MENTION | pronoun resolved by `CoreferencePass` | `enrichment.py:127` | `MENTION -BELONGS_TO-> TOKEN`, `MENTION -COREF-> antecedent ENTITY` |
| 12 | TOPIC | top-5 keywords of the doc; `importance`=freq/num_tokens | `enrichment.py:326` | no span (0,0), `source="topic_pass"`; `DOCUMENT -CONTAINS-> TOPIC` |

`SecurityNodeType` (12 values, `types.py:76-92`) and `CrossModalNodeType` (3 values, `types.py:99-106`) are registered in `TPGSchema` (labels `SEC_*`, `XM_*`, `types.py:306-313`) but are **never instantiated as nodes**: `TPGNode.node_type` is typed `NodeType` and `add_node` indexes `_nodes_by_type[node_type]` initialised only with `NodeType` (`graph.py:107`). Security categories live in `NodeProperties.entity_type` / `domain_type`. `schema.total_node_labels` (13+12+3=28) is never used by the exporter (uses `num_node_types`=13).

## 2. Edge types (`EdgeType` 13, `SecurityEdgeType` 10, `CrossModalEdgeType` 5)

| Index | Type | Direction / meaning | Produced by | Properties set |
|---|---|---|---|---|
| 0 | DEP | head token -> dependent token | `spacy_frontend.py:319` | `dep_label` |
| 1 | NEXT_TOKEN | token i -> i+1 in sentence; plus last token of sentence N -> first of N+1 | `spacy_frontend.py:327`, `:358` | cross-sentence: `extra={"cross_sentence":True}` |
| 2 | NEXT_SENT | sentence -> next sentence (global) | `:336` | none |
| 3 | NEXT_PARA | paragraph -> next paragraph | `:340` | none |
| 4 | COREF | (a) earlier ENTITY -> later ENTITY with identical lowercased text, chain; (b) MENTION -> antecedent ENTITY | `enrichment.py:105`, `:139` | `coref_cluster` (per distinct entity text), `extra{method: repeated_surface / unambiguous_type_heuristic, status:"candidate"}` |
| 5 | SRL_ARG | TOKEN->PREDICATE and ARGUMENT->PREDICATE (two parallel edges per argument) | `spacy_frontend.py:273,277` | `srl_label`, `dep_label` |
| 6 | AMR_EDGE | AMR relation | **never produced** | - |
| 7 | RST_RELATION | prev sentence -> sentence when a discourse marker matches | `enrichment.py:235` | `rst_label` in {contrast, concession, cause, result, elaboration, temporal, condition, summary}, `extra.marker` |
| 8 | DISCOURSE | (a) prev sentence -> sentence when no marker ("continuation"); (b) TOPIC -> each SENTENCE containing the keyword | `enrichment.py:243`, `:334` | (a) `extra{relation:"continuation"}`; (b) `extra{topic_relevance:True}` |
| 9 | CONTAINS | structural parent -> child (doc>para>sent>token; sent>entity/predicate/NP/VP/clause/mention; doc>topic) | spacy frontend, `attach_provenance` | none |
| 10 | BELONGS_TO | span node -> member tokens | frontends, `attach_provenance`, CoreferencePass | none |
| 11 | ENTITY_REL | entity -> entity relation. Sources: `assertion_pairs` (verb-mediated) in `EntityRelationPass` (`entity_rel_type`=predicate lemma); `emit_security_relations(typed=False)` called by `SecurityFrontend._create_security_edges` (`entity_rel_type`=AFFECTS etc.); PatternFrontend domain relations; cross-modal DESCRIBES / MAPS_TO / CROSS_MODAL_REFERS_TO | see passes | `entity_rel_type`, `extra` evidence |
| 12 | SIMILARITY | semantic similarity | **never produced** | - |
| 13-22 (unified) | SEC_AFFECTS, SEC_HAS_VERSION, SEC_LOCATED_IN, SEC_CLASSIFIED_AS, SEC_EXPLOITED_BY, SEC_CAUSES, SEC_MITIGATED_BY, SEC_USES_FUNCTION, SEC_THREATENS, SEC_HAS_SEVERITY | typed security relations | only `emit_security_relations(typed=True)` via `SecurityRelationsPass` (`security_relations.py:68-72,147`) | `entity_rel_type`=label (no SEC_ prefix), `extra` evidence (below) |
| - | CrossModalEdgeType (REFERS_TO, DESCRIBES, MAPS_TO, ABSENCE_OF, INSTANTIATES) | - | **never used as edge type**; the cross-modal pass emits ENTITY_REL with `entity_rel_type` "DESCRIBES"/"MAPS_TO"/"CROSS_MODAL_REFERS_TO"; ABSENCE_OF / INSTANTIATES never emitted | - |

Security relation rule table (`security_relations.py:83-94`): CVE_ID->SOFTWARE AFFECTS {affect, impact, contain}; SOFTWARE->VERSION HAS_VERSION; CVE_ID->CWE_ID CLASSIFIED_AS; VULN_TYPE->CODE_ELEMENT LOCATED_IN; CVE_ID->ATTACK_VECTOR EXPLOITED_BY; ATTACK_VECTOR->IMPACT CAUSES; CVE_ID->REMEDIATION MITIGATED_BY; CVE_ID->CODE_ELEMENT USES_FUNCTION; ATTACK_VECTOR->SOFTWARE THREATENS; CVE_ID->SEVERITY HAS_SEVERITY. Both ends must be in the same covering sentence. If a verb-mediated assertion pair exists with a trigger lemma it is used; otherwise a fallback needs exactly one source and one target of the category in the sentence (attributes HAS_VERSION/CLASSIFIED_AS/HAS_SEVERITY, with VERSION within 32 chars of SOFTWARE; AFFECTS only via regex "X [may] [not] affect(s) [the] Y"). Everything else needs a verb path. `relation_kind` = "attribute" or "assertion".

### Edge evidence (`extra`) for ENTITY_REL / SEC_* (`contracts.py:459-471, 520-522`)
`sentence_id, sent_idx, char_start, char_end, text` (sentence), `source_span`, `target_span` ([start,end]), `method` ("dependency_rule" | "explicit_affects_phrase" | "unambiguous_sentence_annotation"), `status`="candidate", `graph_version`, `predicate_span`, `polarity` (negated|affirmed|unspecified), `modality` (possible|asserted|unspecified), `predicate` (lemma), `relation_kind`, optionally `domain`.

## 3. Node and edge properties

### NodeProperties (`types.py:197-239`) and GraphSON key
text(TEXT), lemma(LEMMA), pos_tag(POS), dep_rel(DEP_REL), entity_type(ENTITY_TYPE: spaCy label OR security category), entity_iob(ENTITY_IOB), doc_idx(DOC_IDX), para_idx, sent_idx, token_idx, char_start, char_end, srl_role, amr_concept, sentiment, importance, domain_type(DOMAIN_TYPE), confidence(CONFIDENCE, default 1.0), source(SOURCE), extra(EXTRA dict). Free-form strings; no enum validation anywhere.
- `source` values seen: spacy_frontend, security_frontend, model_security_frontend, hybrid_security_frontend, coreference_pass, topic_pass, `pattern:<domain>`, `cpg:<LABEL>`.
- `domain_type` security values: vulnerability_id, weakness_class, software_product, software_version, code_construct, attack_vector, impact, vulnerability_type, REMEDIATION subtype, severity word (`security_frontend.py:440, 645-700`). Pattern domain: the rule label.
- `extra` keys: `embedding` (list[float]), `span_available` (bool, set by `attach_provenance`), `security_category`, `category_confidence`, `category_scores`, `top_categories` (model frontends), `cpg_node_id/cpg_label/cpg_code/cross_modal`, `inferred_cwe`, `pattern_source`, `cpg_original_*`.
- **Document / provenance**: there is NO per-node document id. `doc_id` exists only on the graph (`TextPropertyGraph.doc_id`, `graph.py:95`) and in the export header. `NodeProperties.doc_idx` is documented "for multi-doc" but no frontend ever sets it (always 0); only a test sets it manually. Multi-source (description vs summary) attribution is done outside the core: `epss/cve_dataset.py` infers `node_source_type` from char offsets (`_infer_node_sources`) or builds separate graphs per view with `doc_id="<cve>::description|summary"` and merges tensors (`_merge_view_data`).
- **Spans**: `char_start/char_end` are absolute offsets into `graph.metadata["source_text"]` (original text, half-open). Paragraph offsets are added to token/sentence offsets (`spacy_frontend.py:166,188-192,208`). `validate()` checks `0<=start<=end<=len(source_text)` (`graph.py:332-338`). Nodes without anchors (TOPIC, merged CPG nodes) have (0,0); `attach_provenance` sets `extra["span_available"]=end>start` (`contracts.py:455`). Caveat: `attach_provenance` (`contracts.py:446-450`) overwrites `sent_idx/para_idx` for any node whose span fits inside a sentence, which for single-sentence paragraphs/documents includes PARAGRAPH and DOCUMENT nodes, whose `sent_idx` therefore becomes the sentence's (by reading the code; not executed). Older reference graphs have DOCUMENT/PARAGRAPH with CHAR_END=0.
- Entity node spans in PatternFrontend come from regex over raw text; security frontend entities likewise. `node_pos` in PyG uses (para_idx, sent_idx, token_idx); token_idx=0 for all non-token nodes unless set (PREDICATE and ARGUMENT set it).

### EdgeProperties (`types.py:247-265`)
dep_label, srl_label, rst_label, amr_label, coref_cluster (default -1), entity_rel_type, weight (default 1.0, never set by any producer), extra.
Exported only when non-default (`exporters.py:123-134`).

### IDs
Node ids: integers 0..N-1 auto-increment per graph (`graph.py:127`). Edge ids: integers (`graph.py:200`), exported as strings `"e<id>"` (`exporters.py:72`). IDs are not stable across code versions or across merges; `import_graphson` renumbers nodes (`id_map`) and edge ids (re-created, ids not preserved; edges re-added with `allow_duplicate=True`). `doc_id` default "" ; engine derives doc ids elsewhere.

### Graph operations and invariants
- `add_edge` validates both endpoints exist; deduplicates on (source, target, type, identity) where identity = (dep, srl, rst, amr labels, entity_rel_type, coref_cluster, extra.polarity, extra.modality) and returns the existing edge id (`graph.py:179-195`). Other `extra` (evidence spans, method, cross_sentence) is NOT part of identity, so the first edge wins. `self._edge_set` is written (`:197`) but never read: dead code. Edge type vs endpoint node type is not validated.
- `_edges_by_type` pre-seeded with EdgeType, SecurityEdgeType added lazily via setdefault.
- `validate()` (`graph.py:309-361`): one DOCUMENT; edge endpoints exist; no CONTAINS self loop; spans valid; each SENTENCE has TOKEN children; NEXT_TOKEN exists if >1 token; DEP exists when parser and a multi-token sentence. Not called by the pipeline (only `summary()`, experiment script, some tests).
- `walk`, `subgraph` (deepcopy of properties, ids renumbered, `doc_id+"_sub"`), `has_edge`, `neighbors` exist; `walk` and `subgraph` are not used by the main code.

## 4. Pipeline (`pipeline.py`)

Stage order in `TPGPipeline.run` (`:71-79`): (1) `frontend.parse(text, doc_id)`; (2) `attach_provenance(graph)`; (3) for each pass in list, skip if `p.name in graph.passes_applied`, else `graph = p.run(graph)`; (4) `attach_provenance` again (adds CONTAINS/BELONGS_TO for MENTION nodes created by coreference; idempotent through edge dedup).
Default pass list (`:58-63`): CoreferencePass, DiscoursePass, EntityRelationPass, TopicPass. Optional: `EmbeddingPass(model)` appended if `embedding_model` given (`:67-69`, only TPGPipeline and DomainPipeline accept it); `SecurityRelationsPass` appended last when `include_security_relations=True` (SecurityPipeline, HybridSecurityPipeline).
A caller-supplied `passes` list is copied (not mutated; test `test_explicit_empty_passes_and_no_caller_mutation`); `passes=[]` means no passes; `include_security_relations=True` still appends.

| Pipeline | Frontend | Schema | Notes |
|---|---|---|---|
| TPGPipeline | SpacyFrontend | DEFAULT (13 / 13) | generic; used for the "no security frontend" ablation (`cve_dataset.py:441`) |
| SecurityPipeline | SecurityFrontend (rule only) | SECURITY | frontend ALWAYS emits ENTITY_REL security edges (`security_frontend.py:700-709`); flag adds the typed SEC_* copies on top |
| ModelSecurityPipeline | ModelSecurityFrontend (SecBERT, default `jackaduma/SecBERT`, threshold 0.45) | SECURITY | no `include_security_relations` option |
| HybridSecurityPipeline | HybridSecurityFrontend (rules + SecBERT, `use_model`) | SECURITY | default used in training; raises ImportError if torch/transformers absent and `use_model` true (no silent fallback; `hybrid_security_frontend.py:111-112`) |
| CrossModalPipeline | SecurityFrontend | FULL | adds `CrossModalPass(cpg_data)`; `merge_with_cpg` -> `CrossModalAligner.merge_graphs` |
| DomainPipeline(domain) | PatternFrontend(DomainSpec) or SecurityFrontend if domain=="security" | DEFAULT (13/13), even for security | |

Convenience: `parse_text`, `parse_domain_text`, `parse_security_text(use_hybrid=True)` catches ImportError and silently falls back to rule-only (`:248-253`), contradicting the no-silent-replacement stance in HybridSecurityFrontend; `parse_security_text_model/hybrid`.

Determinism: all graph construction iterates in insertion order; coref and topic sort explicitly; hashing is SHA-256; DiscoursePass marker ties are stable. Non-determinism sources not controlled: spaCy model version, transformer weights/device/torch threads (not seeded here), regex libs. No random numbers in the core.
Error handling: none in `run` (exceptions propagate). Local handling: `ValueError` from noun chunks swallowed (`spacy_frontend.py:297-298`); missing spaCy model falls back to blank English + sentencizer with a `print` (`:100-104`; graph then lacks DEP/ARGUMENT/NP/VP/CLAUSE; `metadata["has_parser"]=False`). Passes are idempotent by name guard (tested `test_enrichment_is_idempotent`).
`metadata` set: `source_text`, `spacy_model`, `has_parser`, `graph_version` ("2.0", by `attach_provenance`), `domain`, `transformer_model`, `embedding_dim`, `hybrid_mode`, `device`, `cross_modal_status`, embedding keys (`embedding_method`, `embedded_nodes`, `transformer_revision`). `passes_applied` is graph state and exported.

### Dead or inert logic in passes
- `DiscoursePass`: `link_range` computed (3 for cause/result/contrast) and never used (`enrichment.py:229`); relation always links to previous sentence only. Markers match at sentence start or after ", marker " / ", marker,"; ambiguous ones ("so", "still", "first", "if", "after") are accepted.
- `CoreferencePass` abstains on ambiguity (tested), gender is not modelled (he/she both need PERSON).
- Docstrings claim "FIXED" / "Joern-compatible" in several places; those are history, not behaviour.

## 5. Domain specs (`schema/domain.py`)
`EntityRule(label, regexes, keywords, node_kind in {entity,concept}, confidence=0.9)`, `RelationRule(label, subject, object, triggers)`, `DomainSpec(name, description, entity_rules, relation_rules)` with `to_dict/to_json/from_dict/from_json/validate()`; global registry (`register_domain` validates and rejects duplicates, case-insensitive; `get_domain`, `list_domains`). Built-ins registered at import: general (empty), security, medical, legal, financial, scientific (`:333-335`).
Effect on processing (`pattern_frontend.py`):
1. Regexes and keyword alternations `(?i)\b(?:kw1|kw2)\b` (longest first) are run on the raw text; overlaps resolved by longest span, then confidence, then position (`:77-90`).
2. Each accepted span becomes an ENTITY (node_kind entity) or CONCEPT (node_kind concept) with `entity_type=domain_type=rule.label`, `confidence=rule.confidence`, `source="pattern:<name>"`, CONTAINS from the covering sentence (best-overlap, O(S) scan) and BELONGS_TO to overlapping tokens (O(T) scan per entity).
3. Relation rules: `_apply_relation_rules` iterates `assertion_pairs(graph)` (verb-mediated subject/object pairs inside one sentence) and emits ENTITY_REL when subject/object labels match the rule and, if `triggers` given, the predicate lemma is in them (`:134-153`).
Discrepancies: (a) the `RelationRule` docstring says empty `triggers` means plain same-sentence co-occurrence fires the relation, but the code requires a dependency-derived verb path from `assertion_pairs`, so e.g. HAS_DOSAGE / REPORTED_AS only fire with a verb between the two spans; (b) the label "security" in `DomainPipeline` bypasses SECURITY_SPEC and uses the hand-written SecurityFrontend, so SECURITY_SPEC (different VERSION regex, no SOFTWARE rule, no code-element/software gazetteers) is only reachable via `PatternFrontend("security")` directly; (c) `PatternFrontend` entity spans are not checked to align to token boundaries; (d) `DomainPipeline("medical")` uses `DEFAULT_SCHEMA`, so domain categories only exist as property strings; PyG features cannot distinguish them; (e) `DomainSpec.name` lowercase key only; `get_domain(str(domain))`.
No tests cover DomainSpec JSON round-trip, `validate()`, or the non-security domains (grep shows no test referencing DomainSpec/register_domain).

## 6. `contracts.py` (graph-level evidence contract)
Not to be confused with `tpg/extraction.py` (LLM extraction contracts) which `test_extraction_contracts.py` tests; `contracts.py` is tested only indirectly.
- `GRAPH_VERSION="2.0"` (`:422`), `EDGE_FEATURE_DIM=64` (`:423`). (The extension `10_extensions/tpg_combined_v2` defines its own `GRAPH_VERSION='2.1'` and `EDGE_FEATURE_DIM=64+len(names)+16`; two diverging contracts.)
- `construction_fingerprint(options)` (`:426-432`): SHA-256 over `json.dumps(options, sort_keys=True)` plus every `*.py` file path and bytes under `tpg/` in sorted order, first 16 hex chars. Used as the dataset cache signature (`epss/cve_dataset.py:124,145`). Covers code and options only; not spaCy/transformers versions, model weights, torch, or non-.py data. `options` must be JSON-serialisable. Any edit to any file in `tpg/` (including `extraction*.py`, comments) invalidates caches.
- `covering_sentence(graph,node)` (`:435`): first SENTENCE (insertion order) containing the node span; None for empty spans.
- `attach_provenance(graph)` (`:442-456`): sets `graph_version` metadata; for each node with a covering sentence assigns sent_idx/para_idx; for ENTITY/CONCEPT/MENTION adds `SENTENCE -CONTAINS->` node and `node -BELONGS_TO->` each token overlapping its span; sets `span_available`. Never guesses positions for unanchored nodes.
- `sentence_evidence(graph, source, target)` (`:459`): returns evidence dict only if both ends are in the same sentence (see section 2).
- `assertion_pairs(graph)` (`:474-522`): for each VERB/AUX token, collects subjects (nsubj, csubj, agent->pobj), objects (dobj, obj, attr, oprd, dative, prep->pobj, passive subjects moved to objects) resolved to ENTITY/CONCEPT nodes via span containment of the token; polarity "negated" if a `neg` child; modality "possible" for may/might/could/can children; emits (source, target, lemma, evidence) deduped by (source,target) per predicate; skips self pairs. Note passive subject becomes the OBJECT while the by-agent becomes the subject (so "X is exploited by Y" gives Y -> X). Candidate semantics only (`status:"candidate"`).
- `relation_features(edge)` (`:525-540`): 64-d signed feature hashing. For each of 7 keys (dep, srl, rst, amr, relation=entity_rel_type, polarity, modality) with a non-empty value: `h = sha256("key:value")`; bucket = first 4 bytes big-endian mod 64; adds +1 if `h[4]&1` else -1. Features are sums, so collisions can cancel. Not included: coref_cluster, weight, `extra.method/status/marker/relation/cross_sentence/topic_relevance`, evidence spans. Consequence: SENTENCE->SENTENCE "continuation" DISCOURSE and TOPIC->SENTENCE DISCOURSE are indistinguishable (both all-zero feature vectors, same type); NEXT_TOKEN cross-sentence vs intra-sentence likewise.
- `edge_properties_dict` returns deepcopy of the full `EdgeProperties`.
What is validated: nothing is asserted by contracts.py itself (no exceptions); `attach_provenance` is best-effort. The graph-version check lives elsewhere (`extensions`, tests in `test_robust_tpg.test_fresh_cache...`). The `to_pyg_data` function enforces shapes via `reshape` (a mismatch raises).

## 7. `span_index.py` and `embeddings.py`
`SpanIndex(items, span)`: static augmented interval tree. Rows sorted by (start, end, insertion index); `starts` array; array-based segment tree of `max_end` (size = next power of two). Queries return items in insertion order: `containing(start,end)` = items with s<=start and e>=end; `at(point)` = s<=point<e; `overlapping(start,end)` = s<end and e>start (half-open). `bisect` bounds the start side, `max_end` prunes the end side; O(log n + k) roughly. `graph_index(graph,kind)` caches one index per node type on the graph object attribute `_span_indexes`, invalidated only when the NUMBER of nodes of that type changes (`:325-335`) - changed spans on existing nodes would be stale. `node_span` returns (char_start,char_end). Zero-length spans: `containing` can match them; `covering_sentence` guards.
`embeddings.py`:
- `encode_tokens`: tokenizes with `truncation=True, max_length=min(512, model max positions), return_overflowing_tokens=True` (no stride, so non-overlapping windows), batches of 16, keeps only tokens with non-empty offset (drops specials), returns (token vectors [K,H], char offsets [K,2]).
- `encode_texts`: mean of token vectors per text; zeros if no token.
- `embed_graph`: per SENTENCE, encode its (stripped) text; `sentence.extra["embedding"]` = mean of all token vectors; for every non-DOCUMENT/PARAGRAPH/SENTENCE/TOPIC node whose span lies inside the sentence, mean of vectors of tokens overlapping the span. Complexity O(S*N) (inner loop over all nodes per sentence). Writes `metadata` embedding_dim, transformer_model, transformer_revision (config `_commit_hash`), embedding_method="contextual_mean_nonoverlapping_windows", embedded_nodes. DOCUMENT, PARAGRAPH, TOPIC and unanchored nodes get no embedding (zero vector at export).
- `EmbeddingPass` (name `embedding_pass`) loads `AutoTokenizer(use_fast=True)`/`AutoModel` at construction; device fixed to "cpu" unless built directly. Only reachable via `TPGPipeline/DomainPipeline(embedding_model=...)`. The model frontends use their own embedding code, with `embedding` stored per node in `extra`. The tests exercise `encode_tokens/encode_texts` with a mock tokenizer; `EmbeddingPass` and `embed_graph` are covered only by `test_security_coreference_cache.py` (embed_graph).
- Important: the exporter does NOT read `metadata["embedding_dim"]`; callers must pass `embedding_dim` to `PyGExporter.export` and a mismatch raises ValueError (`exporters.py:200`). Nodes lacking an embedding silently receive zeros.

## 8. Export formats

### GraphSON (`exporters.py:37-134`)
Top level: `{"directed": true, "type": "TPG", "label": "tpg", "doc_id", "metadata": {...graph.metadata, "passes_applied"}, "schema": {node_types[13], edge_types[13], security_edge_types[SEC_*], num_node_types, num_edge_types, num_edge_types_with_security}, "stats": {doc_id,total_nodes,total_edges,node_types,edge_types,passes_applied}, "vertices": [{"id": int, "label": NodeType.name, "properties": {...}}], "edges": [{"id": "e<N>", "outV", "inV", "label": EdgeType.name or SEC_<name>, "properties": {...}}]}`.
Node properties always: SENT_IDX, DOC_IDX, PARA_IDX, TOKEN_IDX, CHAR_START, CHAR_END; others only when non-empty / non-default (TEXT, LEMMA, POS, DEP_REL, ENTITY_TYPE, ENTITY_IOB, SRL_ROLE, AMR_CONCEPT, SENTIMENT, IMPORTANCE, DOMAIN_TYPE, CONFIDENCE, SOURCE, EXTRA). Edge properties: DEP_LABEL, SRL_LABEL, RST_LABEL, AMR_LABEL, COREF_CLUSTER (>=0), ENTITY_REL_TYPE, WEIGHT (!=1), EXTRA.
Deviation from claimed Joern format: values are plain scalars, not `[{"value":...}]` lists (module docstring says "exact structure"); `"type":"TPG"` rather than "CPG".
Round trip: `import_graphson` (`:385-459`) accepts dict / JSON string / path, strict on unknown node or edge labels and missing endpoints (ValueError), maps SECURITY_SCHEMA if `schema.security_edge_types` non-empty else DEFAULT_SCHEMA (FULL_SCHEMA is not recovered), restores `DOC_IDX`, flattens `EXTRA`, restores `passes_applied`. Test `test_graphson_roundtrip_preserves_source_and_extras` checks metadata, first node properties and edge count only (not all nodes/edges). Other exporters: `NetworkXExporter`, `GraphMLExporter`, `CypherExporter`: no tests; used by `tpg_app/engine.py:489`.

### PyG dict (`PyGExporter.export`, `exporters.py:152-256`) and `Data` (`pyg_data.py`)
Let N = number of nodes (graph.nodes() order = node id order), T = `schema.num_node_types` = 13, D = `embedding_dim` (caller supplied), E = exported edges, R = 13 (default) or 23 (`use_security_edge_types=True`).
| Field | Shape / content |
|---|---|
| `x` | [N, T+D] float: one-hot of base NodeType (cols 0..12) followed by D embedding values (stored `extra["embedding"]` or zeros). No other features: no POS, entity_type, domain_type, confidence, offsets |
| `edge_index` | [2, E] (node indices, not ids) |
| `edge_type` | [E] int index in 0..R-1; SEC_* at 13..22 only when flag on |
| `edge_attr` | [E, R] one-hot of `edge_type` (redundant) |
| `edge_features` | [E, 64] hashed relation features (section 6) |
| `edge_properties` | list of E dicts (full EdgeProperties incl. extra); stored in `Data` as JSON string `edge_properties_json` |
| `node_pos` | [N, 3] = (para_idx, sent_idx, token_idx), long |
| `node_type` | in `Data`: `x[:, :T].argmax(1)` |
| `y` | [1] long (or float if `soft_label`); `to_pyg_data(payload, label=0)` default; payload `y` is ignored |
| scalar attrs | `type_feature_dim`=T, `num_edge_types`=R, `graph_version`="2.0", `type_vocabulary_json`, `num_nodes` |
| payload-only | `node_texts`, `doc_id`, `node_feature_dim`, `edge_feature_dim`, `num_edges`, `use_security_edge_types`, `n_dropped_security_edges` (not copied into `Data`) |
There are NO train/val/test masks in the core export; splits and masks are produced downstream (e.g. `epss/`). Source-labelling fields (`node_source_type`, `edge_source_type`, `view_present`, summary pooling node, source one-hot features) are added in `epss/cve_dataset.py`, not in core.
Edges whose type is not representable under the active vocabulary are silently dropped: SEC_* edges when `use_security_edge_types=False` (counted in `n_dropped_security_edges`), or SEC_* when schema lacks security types (also counted); non-security KeyError cannot happen for base types. Edges with endpoints missing are skipped.
Empty graph: `x` shape (0,13), `edge_features` (0,64) (tested).
Important consequence: in the default setup (`embedding_dim>0` from hybrid frontends) security entity type is carried only by the SecBERT-like vector; with `embedding_dim=0` every security entity is just "ENTITY". Relation semantics reach the model only via the 64-d hash and the 13/23-way edge type.

## 9. What the tests check vs. what the code claims
Tests inspected: `08_tests/test_layout.py` (paths/layout only: removed aliases, absolute default paths under TPG_ROOT, batch inputs exist, app default DB/upload overrides, and `test_reference_graphs_preserved`, which only checks that each of the 4 reference JSON files has unique vertex ids, `stats` totals equal actual counts, and all edge endpoints exist), `test_robust_tpg.py` (466 lines, `GraphContracts` class lines 26-336; the rest covers ingestion, models, API), `test_extraction_contracts.py` (only `tpg/extraction*.py`: strict JSON, offsets, schema fingerprint, benchmark preparation; unrelated to `contracts.py`). Many `test_security_product_v*.py` / `test_combined_*` files exercise `use_security_edge_types`, `n_dropped`, `SpanIndex`, `attach_provenance`, `relation_features` indirectly.
Covered: pass list copy semantics; verb-mediated security assertions with polarity (AFFIRMED/negated); SEC_CAUSES via shared policy; edge identity includes relation properties; GraphSON round trip (partial); subgraph independence; discourse marker word boundaries and abstention on ambiguous coreference; security entity boundaries/provenance (para_idx, BELONGS_TO); pass idempotence; PyG edge_features react to label change and shapes; empty graph; cross-modal merge round-trip and no mutation of source graph; shared tokeniser/windowed encoder (with a mock tokenizer).
NOT covered or only weakly: DomainSpec/register_domain/JSON round-trip and any non-security domain overlay semantics; `unified_edge_type_index`/`unified_edge_label_at`; `CrossModalPass` text/CPG alignment (only merge); NetworkX/GraphML/Cypher exporters; `EmbeddingPass` end to end; `construction_fingerprint` (imported in test_robust_tpg but never called there; indirectly via dataset-cache test); `walk`; `validate()` negative cases (cases only assert empty issues); hash feature collision behaviour; GraphSON import of FULL_SCHEMA; the claim "stored embeddings" in the reference graphs; exact tensor layouts for `use_security_edge_types=True` in test_robust_tpg (done in other test files).
Reference graphs vs code: the four files in `02_graphson` do not match the current v2 contract despite README text ("regenerated", "stored embeddings"): no `graph_version` in metadata, DOCUMENT/PARAGRAPH have CHAR_END=0, no `span_available`, ENTITY_REL edges carry only `ENTITY_REL_TYPE` (no evidence/polarity/modality), embeddings are stored as a top-level property key `embedding` (not under `EXTRA`), vertex-count 87 includes 8 nodes with CHAR_END=0, sizes ~1.6 MB per file (~65 embeddings). Example 2 contains ENTITY_REL 'HAS_VERSION' edges as ENTITY_REL (frontend), example 4 also has SEC_* edges with the same text in ENTITY_REL (duplicated semantics: 248 ENTITY_REL plus 42 SEC_*). `test_layout` would pass on stale files.

## 10. Design weaknesses, dead code, defined-but-unused
1. Defined, never produced: `EdgeType.AMR_EDGE`, `EdgeType.SIMILARITY`, `NodeProperties.amr_concept`, `.sentiment`, `EdgeProperties.amr_label`, `.weight` (always 1.0); `SecurityNodeType` (12) and `CrossModalNodeType`/`CrossModalEdgeType` (3+5) registered in schema but not constructible as nodes/edges (types are keyed to `NodeType`/`EdgeType`, `add_node` would KeyError on them). `schema.total_node_labels` etc. unused. `JOERN_TO_TPG_*_MAP` tables unused in code (grep). `utils/` package is empty. `doc_idx` never set. `graph._edge_set` write-only. `link_range` unused. `DomainSpec` relations with empty triggers silently require verb paths.
2. The 13 PyG node-type slots are base types only; security categories and spaCy NER labels are invisible to the GNN unless embeddings are present; `domain_type`, `confidence`, `entity_type`, `pos_tag` not exported to tensors; the 3-d `node_pos` is the only positional feature.
3. Edge feature hashing: sum of signed hashes of 7 labels in 64 slots; collisions possible; coref cluster, evidence, "continuation" vs topic DISCOURSE, cross-sentence NEXT_TOKEN indistinguishable; the 13 vs 23 edge vocabulary changes `edge_attr` size, so models/caches are incompatible across the flag (no automatic check beyond `num_edge_types` attribute).
4. Duplicate semantics: with the security frontend, security relations exist as ENTITY_REL (always) and again as SEC_* (if flag), plus `EntityRelationPass` generic ENTITY_REL with predicate lemmas over the same entities; SRL_ARG edges duplicated for TOKEN->PRED and ARGUMENT->PRED; ARGUMENT nodes duplicate tokens; entity nodes duplicate spaCy NER vs security entities over the same tokens (example graphs show PERSON/ORG/DATE plus SOFTWARE/IMPACT).
5. Silent degradations: missing spaCy model -> blank pipeline with only a print; unrepresentable SEC edges dropped (count returned but not logged); `parse_security_text` falls back to rule-only on ImportError; embeddings missing -> zero vector; `validate()` never invoked in the pipeline; `graph_index` cache invalid for changed spans.
6. Ordering sensitivity: `attach_provenance` runs before passes, so TOPIC/MENTION handling depends on the second call; `covering_sentence` returns the first containing sentence (insertion order) - if a paragraph/document node spans one sentence it is mislabelled with that sentence index (likely, from code reading).
7. Performance: `embed_graph` O(S*N); PatternFrontend `_covering_node` and token overlap scans O(S+T) per entity; `assertion_pairs` is recomputed in both `EntityRelationPass` and `emit_security_relations` (twice for the security frontend: frontend then pass).
8. Provenance gaps: no document id on nodes; source attribution for multi-source inputs implemented outside core by offset arithmetic. `doc_id` also lost in PyG `Data` (only in payload dict). `TextPropertyGraph.stats()` mixes SEC_ names fine.
9. Two parallel contracts: `tpg/contracts.py` (v2.0, 64-d) and `10_extensions/tpg_combined_v2/` (v2.1, 64+N+16-d) with their own `relation_features`; the fingerprint covers only the first.
10. `paths.py`: `next()` without default raises `StopIteration` at import if `.tpg-project-root` is not an ancestor (tests rely on the marker); the `tpg` core `__init__` does not import paths, so only app/chatbot/tests are affected.
11. `GraphSON` header docstring claims interchange with SemVul/Devign "without modification", but property values are not wrapped in Joern's `[{"value"}]` form and labels are TPG-specific.
12. `construction_fingerprint` hashes all `.py` under `tpg/`, so touching `extraction*.py`, comments or unrelated modules invalidates graph caches, while real determinism inputs (spaCy/torch/transformers versions, model weights) are excluded.
