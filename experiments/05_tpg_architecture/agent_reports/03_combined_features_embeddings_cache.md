# Combined-text TPG: assembly, features, embeddings, cache (agent report 03)

Scope: `EPSS_TPG/01_tpg/10_extensions/tpg_combined_{v1,v2,v3,datasets_v1,parallel_v1,recovery_v1,quality_v1}`, `tpg_repair_v1`, docs 11/12, tests `08_tests/test_combined_*.py`, and the production caches
`EPSS_TPG/01_tpg/05_workspace/{01_reddit,02_previous_multisource}/01_combined_securebert2_v3/full/`.
Read-only analysis; only receipts/summary JSON and one small graph object were read. Paths below are relative to `EPSS_TPG/01_tpg/10_extensions/` unless stated. Line numbers are from the files as they are now.
Note: the v3 `compact.py` / `correction.py` / `reviewed_correction.py` lines cited are the real file lines (found with grep), not the concatenated listings.

---------------------------------------------------------------------------------------------------

## 0. Lineage (what builds on what)

| Version | Role | Status |
|---|---|---|
| `tpg_combined_v1` (schema `combined_text_securebert2_v1`) | one parse of the whole concatenated text; 64-channel edge features; source plan logic (`sources.py`), `Encoder`, `tensors()` | retired caches; code is still imported by v2/v3 (pins) |
| `tpg_combined_v2` (schema `..._v2`, graph_version 2.1) | each source document parsed separately, then assembled under ONE root; security_v7 repairs; 88-channel edge features; target-CVE flag; `tensor.pt` per object | graphs + receipts retained as the *parent* of v3 |
| `tpg_combined_v3` (schema `..._v3`) | corrected annotations (policy `combined_annotation_v8_preview_v1`, "v8") + compact lossless storage (`structure.npz`, `embeddings.npz`) + embedding re-run on the corrected graph | PRODUCTION |
| `tpg_combined_recovery_v1` | fallback for v2 objects that failed validation because an entity extended into boundary whitespace (`boundary.py:1-99`) | used during v2 build |
| `tpg_combined_parallel_v1` | scheduler, writer lock, thread env (`runner.py`) | execution only |
| `tpg_combined_quality_v1` | audit, independent verifier, inspection, annotation correction | audit and repair |
| `tpg_repair_v1` | old/new graph-performance replay (benchmark, harness, report, tests): proves the speed-up of the v2 builder did not change graph bytes | verification only |
| `tpg_combined_datasets_v1` | adapter for the "previous multisource" dataset (RAW sha pinned), cohort accounting | dataset plumbing |

v3 does NOT rerun spaCy; it loads v2 `graph.json.gz`, applies `repair.correct`, re-derives tensors, then runs SecureBERT on the corrected graph (`tpg_combined_v3/cache.py:99-158, 244-279`).

---------------------------------------------------------------------------------------------------

## 1. How the documents of one CVE are combined

### 1.1 Selection, order, separator (plan stage)
* `tpg_combined_v1/sources.py:42-57` `combine()`:
  * keeps documents whose `source` is in the variant letters; M is kept only if `smp_policy == 'all'` or `d['is_prose']` (default `prose`: a post consisting only of a bare `CVE-YYYY-N` string is dropped; `adapters.py:65-71`);
  * sorted by `(ORDER.index(source), document_id)` with `ORDER = 'DMGN'` (`common.py`), joined with the literal `'\n\n'` (line 52-53). Nothing synthetic is inserted. Each document keeps `{source, document_id, start, end, text_sha256}` (line 55-56).
  * **Order inside a source is by `document_id`.** Document ids are `<letter>-<hash>`; a sample CVE (CVE-2017-5123) shows 8 M posts in ascending hash order (04c8…, 27dd…, 3314…, 6c8e…). The order of several posts is therefore pseudo-random, not chronological or by relevance. (observed on a real cache object)
* Variants (`common.py` VARIANTS): D=`D`, M=`M`, **U=`GN`** (GitHub summary + non-GitHub summary), DM, DU=`DGN`, DMU=`DMGN`. The default six views are D, M, U, DM, DU, DMU. Nine more (G, N, DG, DN, MG, MN, DMG, DMN, MU) are supported by the code but are not in the plan.
* Hard limit `max_characters = 500000` (sources.py:89-93, 108); no truncation, no filtering ("one combined document, no graph chunking"). Largest Reddit text 121,442 chars, largest "previous" 496,238 chars (CVE-2022-0811, one 492,778-char M document with 85,871 tokens).

### 1.2 Object sharing across views
* Object key = `sha256(canonical JSON of entry)`, entry = `{cve, split, text, spans, processing_identity}` (sources.py:104-106). Consequences, measured on Reddit `cve_index.json`:

  | split | non-null views | distinct objects | #CVEs |
  |---|---|---|---|
  | train | 4 | 1 | 21,621 (only D exists: D = DM = DU = DMU, M and U are null) |
  | train | 5 | 3 | 2,501 (D=DU; M; DM=DMU; U null) |
  | train | 6 | 6 | 91 (all six distinct) |
  | validation | 5 | 3 | 968 |
  | validation | 4 | 1 | 4 |

  An absent view is `object_key: null` with a `source_mask` (never a fallback to D). Reddit validation has **no U content at all** (coverage.json: validation U nonempty 0, G=N=0), so DU/DMU in validation equal D/DM.
* Sharing is by identical entry only. **Views never share embeddings**, even though the D tokens of D and DM are the same words: the encoder sees a different window (`text_context: unchanged combined text; ... no cross-text vector reuse`, v3 `prepare`, cache.py:46-55). Total: Reddit 32,578 objects for 25,185 CVEs; previous 19,698 objects for 3,650 CVEs.
* v3 re-keys every v2 object: `processing_identity` (a digest of the v3 processing dict) is part of the entry, so key_v3 = digest(entry+identity); `parent_keys` maps v3->v2 (cache.py:56-63).

### 1.3 Graph assembly (v2 `graphs.py`)
* One DOCUMENT root (id 0), with `DOC_IDX=-1`, `SENT_IDX=-1`, `PARA_IDX=-1`, `target_cve=False` (graphs.py:72-78).
* Loop over `entry['spans']` (line 86): `text = source[start:end]`; `self.pipeline.run(text)` parses **each document alone** (spaCy + security frontend + passes: Discourse, EntityRelation, v7 TopicPass, SecurityRelations); `v7.correct(v6.correct(v5.correct(...)))`. Node ids are re-numbered; the local DOCUMENT node is mapped to root 0 (lines 90-95). `CHAR_*` is shifted by `part['start']`; `SENT_IDX`/`PARA_IDX` by running offsets; `DOC_IDX` = document index; `shift_extra()` (lines 30-51) shifts only declared coordinate keys (`source_span`, `target_span`, `predicate_span`, `qualifier_span`, `owner_span`, `preposition_span`, `member_spans`, `char_start/end`, `sent_idx`, `member_token_ids`, `sentence_id`).
* Provenance on every node/edge `EXTRA`: `document_id`, `source_text_type` (D/M/G/N), `source_text_types` (line 115-116, 125).
* **TOPIC nodes are per document** (v7 TopicPass: top 5 lemmas by frequency, `security_v7.py:63-85`; no span, `SENT_IDX=-1`; CONTAINS from root; `DISCOURSE` edges `topic_relevance=True` to each sentence containing the lemma). So a DMU graph with 10 posts has up to 50 TOPIC nodes (sample object: 14 topics over 3 documents). Topic `importance` is stored but not used as a feature.

### 1.4 Which edges may cross documents
* Validation (`validation.py:49-53`): an edge whose endpoints have different `DOC_IDX >= 0` is allowed **only if** its label is in `{NEXT_TOKEN, NEXT_SENT, NEXT_PARA}` and `concatenation_boundary` is `True`; and conversely a `concatenation_boundary` marker must be on a crossing reading edge. Also: DEP never crosses a sentence/doc (54-57), BELONGS_TO same doc (58-60), COREF forbidden (line 50), `Node crosses document boundary` (104), every TOKEN covers the text exactly (134-138).
* Boundary edges (graphs.py:130-142): for each of TOKEN/SENTENCE/PARAGRAPH, last node of the previous document that has such nodes -> first node of the next one. Properties: `concatenation_boundary=True`, `relation='concatenation_order'`, `cross_sentence = (label=='TOKEN')`, `source_text_type='combined'`, `source_text_types=[both]`, `source_document_id`, `target_document_id`. So the whole thing is a chain D->M1->M2->...->G->N. No other cross-document relation (RST, DISCOURSE continuation, SEC_, ENTITY_REL, DEP, coref) is possible. The v2 audit counters confirm (`audit.py` `cross_document_rst`, `cross_document_continuation`, `unmarked_reading_boundaries`).
* Root-level CONTAINS from root to paragraph/topic nodes are not counted as crossing because root `DOC_IDX=-1`.
* Note the contrast: **the graph is isolated per document, but the transformer is not**. SecureBERT is run on the concatenated text in fixed 1024-subword windows, so a window can contain the end of D and the start of M, and a node of D gets a vector contextualised by M text (documented in 11_COMBINED_TEXT_FRESH_START.md and USAGE.txt).

### 1.5 Target-CVE flag and other CVE mentions
* `target_cve = (label=='ENTITY' and ENTITY_TYPE=='CVE_ID' and normalize_cve(TEXT)==normalize_cve(entry['cve']))` (graphs.py:114). `normalize_cve` maps 9 Unicode hyphen variants to `-` and upper-cases (`security_v7.py:14-18`). The CVE regex also accepts those hyphens (`security_v7.py:34-37`).
* Other CVE ids remain ENTITY/CVE_ID nodes with `target_cve=False`. No CVE node is invented if the ID is absent (test `test_absent_target_not_invented`). `metadata.target_cve_mentioned` = any node flagged.
* Security edges (`SEC_*`) that have a CVE_ID endpoint get `EXTRA.anchor = 'target' | 'other'` (graphs.py:148-153); the validator re-derives it (validation.py:75-77). Non-SEC edges never get `anchor`.
* The flag depends only on text (ID string match), not on labels or EPSS. Frequency (Reddit v2 full, quality sweep): `security_anchor_target` 199, `security_anchor_other` 798 over 32,578 graphs; previous: 542 / 3,086. So the anchor channels are almost always zero.
* Example object (CVE-2021-23267 DMU): D text omits the ID; the M post contains it; the graph has 2 CVE_ID entities, one flagged target.

### 1.6 Source masks
* Plan level: `views[v].source_mask = {D,M,G,N}` booleans and `all_requested_sources_present` (sources.py:103, 110).
* Tensor level: `source_mask [N,4]` (per node, `tpg_combined_v1/graphs.py:99`, root = all present sources; unanchored nodes = [] -> `source_text_type 'unanchored'` in v1) and `document_index [N]` (v2 graphs.py:182). **Both are stored but neither enters the model input** (see 3.5).

---------------------------------------------------------------------------------------------------

## 2. Edge feature vector: 88 channels

`EDGE_FEATURE_DIM = 64 + 8 + 16 = 88` (v2 `graphs.py:10-12`), computed per edge in `relation_features(edge, base)` (graphs.py:162-172), where `base` = 64-vector from `tpg.contracts.relation_features` (contracts.py:113-128) computed through `PyGExporter.export(import_graphson(graph), use_security_edge_types=True)`.
Edge *type* is separate: exact 23-way type ID (`edge_type`, 13 base + 10 `SEC_*`), not part of the 88.

| Channels | Meaning | How |
|---|---|---|
| 0-63 | signed hash of up to 7 string labels of the edge | for key in {`dep`=DEP_LABEL, `srl`=SRL_LABEL, `rst`=RST_LABEL, `amr`=AMR_LABEL, `relation`=ENTITY_REL_TYPE, `polarity`=extra.polarity, `modality`=extra.modality}: if non-empty, `h = sha256(f"{key}:{value}")`; bucket `int(h[:4]) mod 64`; `features[bucket] += +1 if h[4]&1 else -1`. Values are accumulated, so two labels in the same bucket either add or cancel (an edge has normally 1 label, security edges 2-3: relation + polarity + modality). `coref_cluster` is not hashed. |
| 64 | `topic_relevance` | `extra.topic_relevance` truthy (TOPIC -> SENTENCE DISCOURSE edges, v7 TopicPass) |
| 65 | `continuation` | `extra.relation == 'continuation'` (DiscoursePass, consecutive sentences within a doc, enrichment.py:244) |
| 66 | `cross_sentence` | `extra.cross_sentence` truthy (NEXT_TOKEN from last token of sentence n to first of n+1, spacy_frontend.py:359; ALSO set `True` on the cross-document NEXT_TOKEN boundary edge) |
| 67 | `concatenation_boundary` | set only on the 3 cross-document reading edges |
| 68 | `anchor_target` | `extra.anchor == 'target'` (SEC edge touching the target CVE) |
| 69 | `anchor_other` | `extra.anchor == 'other'` |
| 70 | `preposition_argument` | `bool(extra.preposition_lemma)`: ARGM-PREP SRL edges made by v7 (`security_v7.py:152-157`) and AGENT_OBJECT edges made by v8 (lemma `'by'`, correction.py) |
| 71 | reserved | always 0.0 (`False` literal, graphs.py:167) |
| 72-87 | hashed preposition lemma | `h = sha256(lemma)`; slot `int(h[:4]) mod 16`; value `+1/-1` from `h[4]&1` (no ":key" prefix; one bucket only) |

Named flags 64-71 are exact (no hash). The tensor metadata `edge_feature_schema` records `base_hashed_labels [0,64]`, `named_flags`, `preposition_hash [72,88]`, `open_vocabulary_hash_collisions_possible: True` (graphs.py:183-185); the training loader compares this schema with the checkpoint contract (`combined_training_v1/data.py:validate_tensors`).

### Collisions (computed here with the real hash, spaCy en_core_web_sm dependency labels)
* The 45 dependency labels fall in only 30 of the 64 buckets. Colliding groups include {ROOT, auxpass}, {acl, pobj}, {advmod, dative}, {amod, conj}, {appos, case, mark}, {ccomp, preconj}, **{compound, prep}**, {det, parataxis, poss, predet}, {npadvmod, punct}. All DEP edges share edge type DEP, so e.g. `compound` and `prep` DEP edges have an identical feature vector (sign included in a few pairs, so not always identical sign). Adding 15 SRL labels, polarity/modality strings: 65 labels in 41 buckets; srl labels collide with dependency labels (e.g. `srl:ARG0` with `dep:ccomp`/`dep:preconj`, `srl:ARGM-PREP` with `dep:quantmod`; `polarity:negated` with `modality:asserted`).
* Preposition lemma: 32 common prepositions occupy 14 of 16 buckets (`{in, with, before, among}`, `{for, to, as, upon}`, `{by, into, over, per}`, `{at, of}` share buckets); the open vocabulary `relation:` (verb lemmas for ENTITY_REL) is hashed into the same 64 slots.
* Sparsity: edge-feature values are nonzero on ~0.36 edge-columns per edge (sample object: 0.358; Reddit full sparse payload 0.35 GB vs 12.8 GB dense), i.e. the majority of edges (BELONGS_TO, CONTAINS, NEXT_TOKEN, most DISCOURSE) have an all-zero vector and are distinguished only by `edge_type`.

---------------------------------------------------------------------------------------------------

## 3. Node features

### 3.1 Pieces (`tpg_combined_v1/embeddings.py::model_inputs` + `tpg_combined_v2/embeddings.py:82-87`)
`x = [ one_hot(node_type, 13)  |  node_embeddings (768)  |  embedding_mask (1)  |  target_cve (1) ]`  -> **783 columns** (13+768+1+1). The target flag is appended LAST by v2 `model_inputs` (`torch.cat((inputs['x'], tensor['target_cve'].float()[:,None]), dim=1)`, v2 embeddings.py:85). The v1 function builds the first 782 (the older training code still expects 782; v2 test `test_model_inputs_keep_types_target_and_document_features` asserts `num_node_types + 770`). The production loader asserts `x.shape[1] == contract['node_feature_dim']` (`combined_training_v1/data.py`, GraphStore.load).

| Part | Width | Details |
|---|---|---|
| node type one-hot | 13 | NodeType enum order: DOCUMENT, PARAGRAPH, SENTENCE, TOKEN, ENTITY, PREDICATE, ARGUMENT, CONCEPT, NOUN_PHRASE, VERB_PHRASE, CLAUSE, MENTION, TOPIC (`schema/types.py`). `vocab['node_types']` is taken from `PyGExporter.export_vocab`. CONCEPT and MENTION never occur in these graphs (COREF disabled, no AMR). |
| frozen SecureBERT vector | 768 | zero if no vector |
| embedding-available flag | 1 | `embedding_mask` (counts>0) |
| target-CVE flag | 1 | see 1.5 |

### 3.2 Entity subtype channels (32) — kept OUTSIDE x
`subtype` is a separate `[N]` long tensor (`subtypes_v6.encode_nodes`, `02_prediction/01_package/epss/tpg_revision/subtypes_v6.py`, v5 vocabulary + SEVERITY). The model one-hots it, projects it with a zero-initialised `Linear(32, hidden)` and adds it to the projection of `x` (subtypes_v6.py `Classifier.encode`).

Vocabulary (index order, 32 names): 0 NOT_ENTITY, 1 MISSING, 2 UNKNOWN, 3 CVE_ID, 4 CWE_ID, 5 SOFTWARE, 6 VERSION, 7 HARDWARE_VERSION, 8 VULN_TYPE, 9 IMPACT, 10 ATTACK_VECTOR, 11 CODE_ELEMENT, 12 REMEDIATION, 13 PERSON, 14 NORP, 15 FAC, 16 ORG, 17 GPE, 18 LOC, 19 PRODUCT, 20 EVENT, 21 WORK_OF_ART, 22 LAW, 23 LANGUAGE, 24 DATE, 25 TIME, 26 PERCENT, 27 MONEY, 28 QUANTITY, 29 ORDINAL, 30 CARDINAL, 31 SEVERITY.
* Non-ENTITY nodes -> NOT_ENTITY; ENTITY with no type -> MISSING; unknown type -> UNKNOWN (so COMPONENT and THREAT_ACTOR from `SecurityNodeType` become UNKNOWN). The one-hot is multiplied by `(index != 0)`, so NOT_ENTITY is an all-zero row and channel 0 is always zero (31 effective channels).
* Validator (`data.py:validate_tensors`): every non-ENTITY node must have NOT_ENTITY.
* Subtype comes from the entity-typing of the frontends (spaCy NER types and keyword/regex security types); only the entity type, no confidence/source/flags.

### 3.3 Not used as features
Lemma, POS, dependency label of the token (only through edge hash), sentence/paragraph/token index, character position, `DOC_IDX`/`source_mask`, entity confidence, topic importance, SRL role of the node. Position and order are available only through NEXT_* edges and the contextual SecureBERT vector.

### 3.4 Which nodes get zero vectors
* TOPIC nodes (no span) always: row 0 = zero, mask false. ARGUMENT/ENTITY/NOUN_PHRASE etc. share the pooling of their span.
* Nodes with `CHAR_END <= CHAR_START` or `CHAR_START < 0`.
* TOKEN nodes: forbidden to lack a vector unless the pinned tokenizer discards the fragment (`discarded_fragment`: all chars are whitespace/Cc/Cf/Mn/U+FFFD and `tokenizer(text)` is empty; v1 embeddings `discarded_fragment`). The recorded exceptions are 0 in all 52,276 embedded objects (full receipts: `exceptions` sum 0 for both datasets).

### 3.5 What the training loader passes
`GraphStore.load` (`02_prediction/01_package/epss/combined_training_v1/data.py`) keeps `edge_index, edge_type, edge_features, node_type, subtype, token_mask, embedding_mask, x`. `document_index`, `source_mask` and `node_ids` are NOT passed. The model cannot identify which source a node belongs to except by text/vector context and the boundary edges.

---------------------------------------------------------------------------------------------------

## 4. Embedding attachment

### 4.1 Model and windows
* Frozen `cisco-ai/SecureBERT2.0-base` revision `7f7c16d1b2316c5046759667ed97f527aa1b7709`, ModernBERT, 768-d, float32, eager attention, `torch.use_deterministic_algorithms(True)`, CPU, 8 threads, torch 2.3.0+cu121, transformers 4.51.3, tokenizers 0.21.1 (`encoder_identity.json`, identical for both datasets; file sha256s of the 5 model files are in the identity). `config_position_limit` is 8192 but 1024 is used because the model card says 1024.
* Tokenization: `tokenizer(text, max_length=1024, truncation=True, stride=0, return_overflowing_tokens=True, return_offsets_mapping=True)` (v2 embeddings.py:60-61): consecutive, **non-overlapping** windows of up to 1024 tokens including the special tokens; each window is encoded independently (no sliding context, no stride). Special tokens have offset (0,0) and are dropped (`active = offsets[:,1] > offsets[:,0]`).
* Window counts (full receipts): Reddit 29,751 of 32,578 graphs fit in one window; max 24. Previous: 17,818 in one; max 109 (CVE-2022-0811 region). A token near the end of window k never sees the text of window k+1.

### 4.2 Pooling (`pool_spans`, v2 embeddings.py:8-36)
* A node has a *list of spans*. Phrase nodes (CLAUSE, VERB_PHRASE) use `EXTRA.member_spans` (the spans of their member tokens; the whitespace between non-contiguous members is not pooled); all other nodes use `[[CHAR_START, CHAR_END]]` (`node_spans`, lines 39-48), i.e. the bounding span: ENTITY, NOUN_PHRASE, ARGUMENT, PREDICATE, TOKEN, SENTENCE, PARAGRAPH and the DOCUMENT root (whole text).
* For each span: `left = first subword with end > a`, `right = first subword with start >= b` (searchsorted); every overlapping subword is included whole (a subword that only partly overlaps the span is counted). Overlapping intervals of one node are merged first, so a subword is counted once per window (`Union of member subwords`).
* Prefix sums in float64 (`hidden.cumsum`); `result = sum over subwords`, `counts = subword counts`; across windows `sums += values; counts += n`; final vector = `sums / counts` (mean over ALL overlapping subword hidden states of all windows; each subword weight 1, so long spans are dominated by the number of words). The vector is cast to float32. `mask = counts > 0`.
* Hidden state = `last_hidden_state` only (no layer mixing, no [CLS]).
* Subword averaging = contextual: the same word has different vectors in different graphs.

### 4.3 Compact storage and row reuse (v3 `compact.py`)
* `pooling_layout(graph)` (compact.py:14-29): key = ordered tuple of the node's valid spans `((a,b),...)` (spans with b<=a or a<0 dropped); identical keys within ONE graph share a row. Row 0 is the empty key (all unanchored nodes). Arrays: `pool_index [N] int32`, `pool_ptr`, `pool_spans`. E.g. an ENTITY and its NOUN_PHRASE and the same-span ARGUMENT copies share one vector. Reddit: 9,239,369 rows for 11,810,922 nodes (78%); previous: 35,374,968 for 47,766,668 (74%). Node-vector storage: 28.4 GB compact vs 36.3 GB dense (Reddit), 108.7 GB vs 146.7 GB (previous). Sharing never crosses graphs/contexts.
* `v3 Encoder.encode_compact` (v3 embeddings.py) encodes each window once but pools only rows whose bounding span overlaps the window's active text range (`SpanIndex.overlapping`), then expands nothing; stored `embeddings.npz` = `rows float32 [R,768]` + `observed bool [R]`; `add_embeddings` expands `rows[pool_index]`, requires finite float32, shape, row 0 unobserved, and unobserved rows exactly zero (compact.py:110-125).
* Edge features: sparse CSR (`edge_ptr int64`, `edge_col uint8`, `edge_value float32`); `unpack` rejects non-monotone/duplicate columns. Integer tensors are stored as int32 and restored to their dtype (`pack` checks int32 range).
* File format: deterministic ZIP (fixed timestamps, level-1 deflate, sorted members, `np.save(allow_pickle=False)`, metadata JSON), `save()` opens with `'xb'` (never overwrites).

### 4.4 Dense-compact parity
* Test `test_exact_windowed_dense_embedding_parity` uses a fake tokenizer/model (4 windows of text 'abcdefgh') and asserts `torch.equal` of vectors and masks; other tests check storage round-trips.
* Real parity: `embed(..., parity=True)` recomputes the dense v2 encoder and requires `torch.equal`. This was executed **only for the smoke caches (14 Reddit + 36 previous graphs; all receipts `dense_parity_verified: true`, 0 exceptions)**. The full caches were embedded WITHOUT parity: all 32,578 Reddit and 19,698 previous `embedding_receipt.json` have `dense_parity_verified: false` (counted here). The full-scale correctness rests on identical code plus the smoke parity.
* Tensor reconstruction (`verify`): `graphs.tensors(graph)` is recomputed and compared with `load_tensors` (cache.py:297-); the embedding stage verifies that token nodes lacking a vector equal the receipt's `exceptions` list.

---------------------------------------------------------------------------------------------------

## 5. Annotation policy `combined_annotation_v8_preview_v1`, repairs and audits

### 5.1 Chain of repairs
1. v5/v6 corrections (`tpg_security_product_v5/v6`) from the earlier product/version work.
2. v7 document-local repairs (`security_v7.py:93-235`): same-span security vs spaCy conflict removal (CVE_ID vs ORG/DATE/LAW/PRODUCT/CARDINAL/PERSON; VULN_TYPE vs PERSON); `ARGUMENT` nodes with `DEP_REL in {prep, mark}` removed; for `prep` a new ARGM-PREP argument is created from the dependency object (`pobj/obj`) with `preposition_lemma`; CLAUSE/VERB_PHRASE get `member_token_ids`/`member_spans` (leading/trailing whitespace tokens excluded, duplicate clauses removed); entities crossing a sentence boundary are flagged `crosses_sentence_boundary` and linked to all overlapping sentences; whitespace tokens outside sentences attach to paragraphs; ENTITY_REL of ten security types removed in favour of typed `SEC_*` twins; SEC/ENTITY_REL edges on cross-sentence entities dropped. Unicode-safe CVE regex, keyword and code-element matching.
3. v7 topics: `topic_word` filter (length>2, alphabetic, not a stop-word, not http/www).
4. **v8 (`combined_annotation_v8_preview_v1`)**, `tpg_combined_quality_v1/correction.py` (POLICY line 10, RULES 11-18, `findings` 35-76, `correct` 79-140, `validate_preview` 143-171) plus `reviewed_correction.py` (CIS citation extension, `'same_document_cis_link_numbered_heading_v1'`):

| Rule | Meaning |
|---|---|
| `AGENT_OBJECT` | passive-agent ARGUMENT whose text is bare `by` (DEP_REL agent) is replaced by an ARG0 argument built from the dependency object, with `preposition_lemma='by'`, `agent_object=True` |
| `VULN_WORD_NOT_CODE` | `free`/`buffer` CODE_ELEMENT inside an extracted VULN_TYPE phrase and without explicit call evidence (`(`, `function`/`call`, backticks) is deleted |
| `BARE_SYSTEM_NOT_CODE` | bare `system` CODE_ELEMENT without code evidence is deleted |
| `IDENTIFIER_NOT_GENERIC_NER` | spaCy entity on the same span as a CVE_ID/CWE_ID is deleted |
| `IDENTIFIER_NOT_TOPIC` | topics that are a CVE/CWE id (or fragment of it) are deleted |
| `CIS_SAFEGUARD_NOT_PRODUCT` | `Safeguard(s)` SOFTWARE entity followed by `N.N:` heading, with a cisecurity.org link within 1200 chars in the same document (reviewed_correction.py:11-31), or in a doc with `CIS Controls/Safeguards` / `IG1-3` (correction.py), is deleted |

   `validate_preview` requires: DOCUMENT/PARAGRAPH/SENTENCE/TOKEN/NOUN_PHRASE/CLAUSE/VERB_PHRASE/PREDICATE nodes and DEP/NEXT_*/RST edges byte-identical to the parent; the graph stays connected; agent replacements are grounded in the parse; the correction is idempotent (`correct(correct(g)) == correct(g)`, asserted in `transform`, cache.py:99-107). Removed nodes disappear from the v3 graph; replacement nodes are appended with new ids.
5. Counts of rule applications in the v3 full caches (from `graph_receipt.correction_counts`, summed): Reddit: AGENT_OBJECT 13,748; CIS_SAFEGUARD_NOT_PRODUCT 15,051; VULN_WORD_NOT_CODE 15,157; IDENTIFIER_NOT_TOPIC 7,287; BARE_SYSTEM_NOT_CODE 2,951; IDENTIFIER_NOT_GENERIC_NER 202. Previous: AGENT_OBJECT 70,744; BARE_SYSTEM_NOT_CODE 4,893; IDENTIFIER_NOT_TOPIC 7,620; IDENTIFIER_NOT_GENERIC_NER 1,908; VULN_WORD_NOT_CODE 7,033 (CIS: 0; only 2 genuine "One Identity Safeguard" candidates, retained). These are occurrences across the six views of a CVE, not unique CVEs.

### 5.2 Quality audits (`05_results/08_fresh_studies/05_graph_quality_v1`, `tpg_combined_quality_v1`)
* Whole-cache sweep of the v2 caches by an *independent* verifier (`reference_verifier.py`, 855 lines, re-derives every rule without importing the project validator): 52,276 graphs, 59.6 M nodes, 197.5 M edges, **no violations of the tested structural rules**; 151,110 (Reddit) and 21,900 (previous) CVE-view mappings reproduced. Raw text, parser output and tensors of 5 representative graphs re-verified. 19 deliberate-corruption tests pass.
* Content pattern findings (candidates, "not measured extraction accuracy"): Reddit 43,337 security edges of which 42,183 are product/version (`SEC_HAS_VERSION`), only 351 graphs contain a non-version security edge; previous 34,239 security edges, 30,516 product/version, 951 graphs with another type. So the typed "security relation" layer is practically a product-version layer.
* Review text admits remaining label errors: e.g. a post `,redteam` parsed as a verb; "insecure" in "due to insecure handling" as verb; a 117-char graph with two tokens ("Security" + long URL); the shortest Reddit text is "CVE-2022-1771 tweet". The largest graphs (CVE-2024-38206: 37,591 nodes, nine posts of ~15 k chars, 20 near-duplicate pairs with 5-shingle Jaccard>=0.9; CVE-2022-0811: one 492 k-char M document) are faithful but weak source quality. No truncation/dedup was applied (policy: "freeze a separate source policy before changing inputs").
* v2 phase-2 audit (`tpg_combined_v2/audit.py`): before/after counters on a frozen 523-case regression set for cross-document entities/RST/continuation, unmarked CVE mentions, missing/invalid phrase members, duplicate security twins, spaCy-vs-CVE conflicts, bare prepositions, marks, invalid topics, unmarked cross-sentence entities, whitespace CONTAINS, duplicate clauses, dangling edges.
* `tpg_repair_v1` (harness/worker/benchmark): immutable reference capture; subprocess-isolated replays; proved the *performance* rewrite (noun-chunk and span indexes) kept graph bytes unchanged; test file `test_combined_performance_equivalence.py`.
* `tpg_combined_recovery_v1` (`boundary.py`): the original builder first; a fallback is used only if the error string starts with `Invalid CONTAINS span: SENTENCE/` ... `-> ENTITY/` (an entity extending into boundary whitespace); it trims whitespace, re-attaches provenance, records `compatibility_extension` in metadata; partial objects without receipts are quarantined, never overwritten.

---------------------------------------------------------------------------------------------------

## 6. Cache layout, integrity, determinism

### 6.1 Layout (per dataset: `.../01_combined_securebert2_v3/full/`)
`plan.json.gz` (entries with full texts, spans, processing, `parent_keys`, `parent_files`, `input_hashes`), `plan_lock.json` (sha256 of plan, `cve_index.json`, `coverage.json`, 6 `variants/NN_X/index.json`), `cve_index.json`, `coverage.json`, `encoder_identity.json`, `graph_storage_summary.json`, `objects/<key>/{graph.json.gz, structure.npz, graph_receipt.json, embeddings.npz, embedding_receipt.json}`, hidden `.staging`, `.embedding_staging`, writer lock `.<dir>.graph_writer.lock`.

### 6.2 Totals (`graph_storage_summary.json`, written once and compared on reruns)
| | Reddit | Previous multisource |
|---|---|---|
| CVEs (development) | 25,185 (24,213 train + 972 val) | 3,650 (2,546 train + 1,104 val) |
| graphs (objects) | 32,578 | 19,698 |
| nodes / edges | 11,810,922 / 36,463,994 | 47,766,668 / 160,827,388 |
| unique pooling rows | 9,239,369 | 35,374,968 |
| dense node vectors vs compact | 36.28 GB / 28.38 GB | 146.74 GB / 108.67 GB |
| dense edge features vs sparse | 12.84 GB / 0.353 GB | 56.61 GB / 1.556 GB |
| on-disk (du) | 26 GB | 98 GB |
| embedding windows | 1-24 (91% single) | 1-109 |
| tokenizer exceptions | 0 | 0 |
| embeddings with parity flag | 0 (smoke: 14/14) | 0 (smoke: 36/36) |

Coverage of sources (coverage.json): Reddit train D 24,213, M 2,077, G 177, N 533, U-nonempty 606; validation D 972, M 968, G 0, N 0. Previous train D 2,546, M 2,533, G 533, N 1,779, U-nonempty 2,043; validation D 1,104, M 1,104, G 201, N 745, U-nonempty 885. (The 808 CVEs shared by both training cohorts are not independent.) Plan field `summary_ablation_status: BLOCKED_NO_VALIDATION_SUMMARIES` for Reddit.

### 6.3 Integrity chain
* `load_plan` (v2 `common.py`, v3 `cache.py:34-43`): `plan_lock` file hashes; `processing.pins` (sha256 of all `.py` of the package, core `tpg`, `tpg_security_product_v*.py`, `subtypes_v5/v6`) must equal the current code, else "use a new versioned cache; do not rewrite pins"; input hashes of the development inputs; no test: `plan['test_adapted']` False and all entries `split in {train, validation}`. v3 pins: v3 package, repair modules, recovery pool, parallel runner, the build script; plus parent plan processing digest and parent file shas.
* `graph_receipt.json`: `entry_sha256`, `processing_sha256`, `parent_key`, `parent_graph_sha256`, `parent_receipt_sha256`, file hashes (`graph.json.gz`, `structure.npz`), statistics, storage sizes, correction counts. Receipts are checked against the parent object on every `receipts()` pass (cache.py:83-97).
* `embedding_receipt.json`: `graph_sha256`, `structure_sha256`, `encoder_sha256` (digest of identity), `coverage` (`windows`, `stored_rows`, `expanded_nodes`, `exceptions`), `dense_parity_verified`, hash of `embeddings.npz`.
* Atomic publish: stage directory, fsync, `rename`; refuse overwrite; an object directory without a receipt aborts a resume (inspect manually).
* Writers: `writer_lock` (flock) per cache; workers use one numeric thread; RAM preflight (6 GiB/worker + 2), 20 GiB disk reserve; embeddings preflight needs raw payload*1.1 + 20 GiB; one device/thread configuration per cache (identity file).
* Determinism: canonical JSON (sorted keys, no NaN), `gzip mtime=0`, fixed ZIP timestamps, `scheduled_keys` is a deterministic interleaving (long/short), object key is a content hash. `verify(..., replay=True)` re-runs `transform` on the parent graph and compares with the stored graph; `verify` recomputes all structural tensors and compares them with the stored arrays.

---------------------------------------------------------------------------------------------------

## 7. Weaknesses, approximations, leakage paths, untested parts

### 7.1 Information lost or approximated
1. **Edge-hash collisions** (see 2): DEP labels `compound`/`prep` (and several other pairs) have identical features; SRL labels collide with DEP labels; preposition hash has only 16 slots (14 used by 32 common prepositions). Signed accumulation can cancel when an edge carries two labels in one bucket (security edges: relation + polarity + modality).
2. Edge features are almost all zero; two-thirds of the edges are distinguishable only by `edge_type`. No distance, direction attribute (besides endpoints), dependency distance, confidence or evidence-span features.
3. **Reserved channel 71 is dead**; NOT_ENTITY subtype channel 0 is dead.
4. Node-level info not fed: lemma, POS, dependency label, token/sentence index, document index, source mask, topic importance, entity/source confidence. The model cannot know which document (D/M/G/N) a node belongs to, nor how many posts exist, except through content.
5. TOPIC nodes have no vector (zero + mask 0) and carry only a one-hot type; there are up to 5 per document (50+ with many posts) and each is attached to many sentences by DISCOURSE edges, so they may add noise; their `topic word` text is never encoded.
6. Pooling: bounding span (not exact words) for nodes other than CLAUSE/VERB_PHRASE; partial subword overlap counts the whole subword; mean over all subwords of all windows; SENTENCE/PARAGRAPH/DOCUMENT vectors are not [CLS]/sentence embeddings but averages of word-piece states, DOCUMENT for a long graph averages up to 100 independent windows.
7. Context windows: non-overlapping 1024-token windows, no stride; context is cut at arbitrary points (inside sentences) and window boundaries ignore document boundaries. Vectors of D tokens in DM/DMU views are contextualised by M/U text (cross-document contamination at the transformer level although the graph forbids it), and differ from the D-view vectors for the same token.
8. Order of several posts in one source = hash order of `document_id` (pseudo-random), M documents of 15 k chars each can dominate a graph; near-duplicates are not removed (20 near-duplicate pairs in the largest graph).
9. The cross-document chain is a single linear reading order; no edge links the target CVE entities in different documents, nor same-entity mentions across documents (COREF disabled), so cross-document information flows only through the reading chain and the root.
10. Security relation layer is rule-extracted "candidates" (status field) and almost only product-version (42,183 of 43,337 in Reddit). `anchor` channels fire for ~1 k edges in 32 k graphs.
11. Entity subtype vocabulary maps COMPONENT/THREAT_ACTOR to UNKNOWN, and `PRODUCT`/`SOFTWARE`, `ORG` etc. come from two frontends with different reliability; subtype is a hard label, no confidence.
12. Corrections change the parent graph (v8): removal of nodes such as code elements "system", "free", "buffer", etc. is heuristic; correct for training-set statistics but not adjudicated ("not a general claim of semantic correctness"); 8 rule families only.
13. `float32`, no quantisation; dense-vs-compact savings for node vectors only 22-26% (not 10x) because only identical-span nodes are merged.

### 7.2 Leakage / validity paths
* The target-CVE flag and CVE_ID entities encode only whether the ID string appears in the text; but the *presence of M/G/N documents* (social attention, link summaries) is a strong, label-correlated side-channel by construction: this is a retrospective representation (`interpretation: Retrospective text representation; no historical availability claim`). Posts, summaries and current CVSS text are collected after the fact; time-of-availability is not modelled.
* EPSS disclosure screening: Reddit inputs are pre-screened upstream; the previous dataset additionally applies `disclosure()` (regex on "EPSS", "exploit prediction scoring system"; quarantine = any hit) and removed 4 posts of 2 training CVEs. **Only EPSS words are quarantined**; KEV/VulnCheck cues are flagged (`catalogue_cue`) but not blocked (`lock_rd01_sources.py:21-39`), and numeric percentages in context are only flagged. Exploitation news in M/G/N text can reveal future exploitation (EPSS correlates), that is, label-adjacent leakage if used as a real forecast.
* Split role is inside every entry (key) but not in the features. The test cohort is not adapted; the plan code requires `split in {train, validation}`. Preprocessing (structured) is fit on train only (adapters). Other: 808 CVE ids are in both development cohorts (separate studies but not independent); Reddit validation has no summaries (U-views identical to D/DM), so U-view conclusions can only be drawn on the previous dataset.
* The node features contain no label. `labels_path_not_loaded` in the plan (labels are never loaded by the cache code).
* Alias views duplicate the same graph under several view names (e.g. D = DU = DMU in 21,621 of 24,213 Reddit training CVEs); view-comparison results are driven by the 2,500 CVEs having M and ~600 with U.

### 7.3 Untested / weakly tested
* Real encoder parity dense vs compact on the full caches (flag false for all 52,276 objects); only 50 smoke graphs and a fake-model unit test. GPU vs CPU parity never measured; the cache identity forbids mixing.
* No test of hash-collision effects, nor an ablation that checks whether edge features/target flag/subtypes improve results (the adapter notes "better accuracy is not guaranteed").
* `relation_features` test only checks 8 synthetic edges yield 8 distinct vectors; there is no test of alignment between `exported['edge_features']` and `graph['edges']` (alignment relies on `import_graphson(..., allow_duplicate=True)` keeping order; checked by reading `exporters.py:385-475`, silent `zip` truncation otherwise).
* Windows crossing document boundaries: no test; no measurement of cross-document attention effect.
* Validation tests cover structure/spans, not linguistic correctness; the review itself states pattern counts are not accuracy. No inter-annotator or gold-label evaluation of entity or relation quality.
* v3 `verify` and `--replay-corrections` at full scale: I found the smoke verification reports (97 tests passed; smoke tensors/vectors reconstruct exactly) but no saved full-scale verification report in `05_results/08_fresh_studies/06_storage_and_compact_cache_v1` (only plan and receipts verify at load time).
* Recovery fallback is regex-matched on an error message, a fragile coupling.

### 7.4 Surprising findings
* Edge-feature 88 channels = 64 hash + 8 flags (1 dead) + 16 hash, and the hash packs `compound` and `prep` dependency labels into the same slot.
* "Per-document isolation" holds for the graph but not for SecureBERT context, and TOPIC nodes (the only per-document summary nodes) are never embedded.
* 21,621 of 24,213 Reddit training CVEs have only one distinct graph for all six views; 91 CVEs have six distinct graphs.
* Document order in a source is hash order, not time.
* The full embedding run has no parity flags (smoke only); the compact scheme saves 22-26% of vector storage, 97% of edge-feature storage.
* The security-relation layer is ~97% `SEC_HAS_VERSION` in Reddit graphs.
* Hard-linked files (link count 2) exist among Reddit objects (not investigated).
