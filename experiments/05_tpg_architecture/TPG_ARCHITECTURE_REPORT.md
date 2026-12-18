# The Text Property Graph (TPG): a feature-by-feature analysis

**2026-12-12, Europe/Rome.** Read-only analysis of `EPSS_TPG/01_tpg` and the networks that read its graphs. Five agents read the code (reports in `agent_reports/`). I measured all 86,505 cached training and validation graphs (`profile_graphs.py`, `report/graph_profile.md`) and checked the key claims against code and saved results. No training, no test data and no change to project files.

## 1. In short

- **What the TPG is:** a typed graph built from the text about one CVE. It has words, phrases, sentences and documents, the grammar links between them, entities, and rule-extracted security relations. Frozen SecureBERT 2.0 gives each node a 768-number vector. A two-layer graph network reads the graph and predicts the EPSS score.
- **Most of the designed vocabulary is empty in practice:**
  - **Edges:** 23 edge types are defined. Six carry about 98% of all edges in the real graphs: containment (two directions), word order, grammar, a relabelled grammar link called "semantic role", and topic links. Coreference, meaning-representation (AMR) and similarity edges never occur. Of the ten security relations, only "has version" is common.
  - **Nodes:** two node types (CONCEPT, MENTION) never occur.
- **The security layer is shallow and unvalidated.** Security entities come from hand-written rules and a list of about 150 software names. The only measured quality is one AI reviewer on 47 texts: 76% precision, 16% recall. Only "has version" links ever matched; every other relation matched zero times.
- **The graph has not beaten simple averaging of the same text in any study:**
  - **Score error:** all differences in error are inconclusive.
  - **Ranking:** in direct classification the graph is usually worse.
  - **Security edges:** removing them does not hurt.
- **Size explains the graph's apparent signal.** In graphs with posts, the plain node count ranks high scores as well as any graph-specific feature (0.80 against 0.78 for entities and 0.68 for security edges). Security edges per 100 words carry almost no signal (0.53-0.56).
- **The engineering is solid:**
  - **Spans and storage:** exact span tracking, document boundaries, hash-locked caches, and structural validation of 52,276 graphs.
  - **Caveat:** dense-versus-compact parity was checked on 50 smoke graphs only.
  - **Overall:** the weakness is semantic, not structural.

## 2. How a graph is built (production path)

1. **Select the text.** The documents of one CVE are taken in a fixed order: description (D), accepted posts (M), GitHub summary (G), other-page summary (N). They are joined with blank lines. Posts inside M are ordered by a hash of their text, which is effectively random. Six views (D, M, U = G+N, DM, DU, DMU) share an object when their text is identical; in Reddit, 21,621 of 24,213 training CVEs have one graph for all views.
2. **Parse each document separately** with the production frontend `v7.Frontend` (`10_extensions/tpg_combined_v2/security_v7.py`, built on `01_core/tpg/frontends/security_frontend.py`):
   - spaCy `en_core_web_sm` for tokens, sentences, grammar and named entities;
   - regexes, phrase lists and the software gazetteer for security entities;
   - product/version ownership rules from versions v1-v3.
3. **Passes** (`tpg_combined_v2/graphs.py:15-27`), in this order:
   - discourse markers;
   - entity relations;
   - per-document topics (five most frequent lemmas);
   - the security-relation rule table.

   Coreference, cross-modal alignment, the SecBERT model frontend, the hybrid frontend and the GLiNER2 extractor are **not** in production.
4. **Corrections** v5-v7 are applied to the saved graph dictionaries, and the v3 cache adds a "v8" policy (`combined_annotation_v8_preview_v1`, six rules). Examples: CIS Safeguard headings misread as product releases, which inflated Reddit "has version" edges by about 36% (42,183 to 27,132); version-shaped words treated as verbs; Unicode hyphens in CVE IDs.
5. **Attach under one DOCUMENT root.** Only reading-order edges (next token, next sentence, next paragraph) may cross documents, and they carry a `concatenation_boundary` flag.
6. **Embed.** The whole combined text is run through SecureBERT 2.0 in non-overlapping 1,024-subword windows, so a window can span two documents. Each node gets the mean of the subwords in its span: phrases use their member words; other nodes their bounding span. TOPIC nodes get no vector. Identical span sets share a stored row (about 22-26% saving).
7. **Store** in the v3 cache with receipts, hashes and plan locks (`01_tpg/05_workspace/<collection>/01_combined_securebert2_v3/full`):
   - Reddit: 32,578 graphs, 11.8 million nodes, 36.5 million edges, 26 GB.
   - Multisource: 19,698 graphs, 47.8 million nodes, 160.8 million edges, 98 GB.

## 3. Every feature: what it is, whether it exists in the real graphs, and whether it helps

Frequencies are the share of all nodes or edges, and the share of graphs containing at least one, for the Reddit description graphs (24,213 training + 972 validation) unless stated. "Helps" refers to measured effects on prediction.

### Nodes (13 types)

| Node type | What it is | Share of nodes | Comment |
|---|---|---:|---|
| TOKEN | One spaCy word | 53% | The only nodes the pooled control averages |
| NOUN_PHRASE | spaCy noun chunk | 11.7% | Vector = mean of member words |
| ARGUMENT | Argument of a "predicate", from the grammar-role lookup | 8.7% | Not a real semantic-role model |
| ENTITY | spaCy entity or rule-extracted security entity | 7.5% | Type is in the 32 subtype channels |
| TOPIC | One of the five most frequent lemmas per document | 5.1% | No embedding; linked to sentences by DISCOURSE |
| PREDICATE | Verb (and some nominal) heads | 4.9% | Errors such as "insecure" as a verb were repaired in v6 |
| VERB_PHRASE, CLAUSE | Phrase-level groupings | 2.8%, 1.9% | |
| SENTENCE, PARAGRAPH, DOCUMENT | Containers | 2.4%, 1.0%, 1.0% | |
| CONCEPT, MENTION | Defined for domain rules and coreference | 0% | Never produced in production |

### Edges (23 types)

| Edge type | How it is made | Share of edges (Reddit D / multisource DM) | Graphs containing it |
|---|---|---:|---:|
| CONTAINS / BELONGS_TO | Container to member and back | 29.6% / 27.6%; 26.2% / 32.8% | 100% |
| NEXT_TOKEN | Word order | 17.1%; 16.6% | 100% |
| DEP | spaCy grammar link, one direction | 16.6%; 16.2% | 100% |
| SRL_ARG | spaCy grammar label mapped to ARG0/ARG1/ARGM-* | 5.7%; 6.6% | 93% |
| DISCOURSE | Topic-to-sentence and continuation links | 2.7%; 1.0% | 100% |
| NEXT_SENT, NEXT_PARA | Sentence and paragraph order | 0.4%; 0.4% | 56%; 0.4% |
| ENTITY_REL | Generic entity relation (also duplicates security relations) | 0.05% | 10% |
| RST_RELATION | One of about 70 discourse marker words | 0.03% | 7% |
| SEC_HAS_VERSION | Product followed by version (rule) | 0.22% | 48% (32% multisource D) |
| SEC_HAS_SEVERITY, SEC_CAUSES, SEC_CLASSIFIED_AS | Rule table, needs a trigger verb | about 0 | under 0.5% (up to 6.5% in multisource DMU) |
| SEC_AFFECTS, SEC_EXPLOITED_BY, SEC_THREATENS | Rule table; 7 of 10 rules need the CVE's own ID, which descriptions almost never contain | 0 | at most 0.2% |
| SEC_LOCATED_IN, SEC_MITIGATED_BY, SEC_USES_FUNCTION | Rule table | 0 | 0% |
| COREF | Repeated-string heuristic; disabled after review (0 of 6 pronoun links supported) | 0 | 0% |
| AMR_EDGE, SIMILARITY | Declared only; no code produces them | 0 | 0% |

### Entity subtypes (32 channels)

These are 11 security types, 18 spaCy named-entity types, and NOT_ENTITY, MISSING and UNKNOWN. Share of Reddit description graphs containing each:

- **Security types:** VERSION 72%, SOFTWARE 61%, VULN_TYPE 39%, ATTACK_VECTOR 37%, IMPACT 35%, REMEDIATION 10%, CODE_ELEMENT 9%, CVE_ID 1.3%, CWE_ID 0.9%, SEVERITY 0.8%, HARDWARE_VERSION 0%.
- **spaCy types:** ORG 73%, CARDINAL 45%, PERSON 17%, GPE 17%.

Generic spaCy labels often sit on security phrases, for example "Incorrect File Permissions" as ORG, "Denial of Service" as ORG, "Windows" as a location.

### Edge features (88 channels per edge)

- **Slots 0-63:** signed hashing of seven labels (grammar label, role label, discourse relation, AMR, relation type, polarity, modality). The 45 spaCy grammar labels fall into 30 of the 64 slots, so labels such as `compound` and `prep` share a slot.
- **Slots 64-71:** eight flags. Topic relevance appears on 51% of edges, preposition argument on 29%, cross-sentence on 10%, continuation on 9%, concatenation boundary on 1.5% (DM), target or other-CVE anchors on under 0.1%, and the reserved flag never.
- **Slots 72-87:** a hash of the preposition word. 32 common prepositions share 14 of 16 slots.
- **Density:** about 0.36 non-zero values per edge on average, so most edge vectors are all zeros.

### Node input (783 values) plus subtypes

- **Node vector:** 13 node-type indicators, the 768-number vector, an "embedding available" flag, and a "mentions the target CVE" flag. The last flag is appended at load time; stored tensors are 782 wide.
- **Subtypes:** the 32 subtype channels enter through a separate projection.
- **Not given to the model:** document or source identity, position, part of speech and confidence.
- **Target-CVE flag:** set in 0.2% of description graphs, 12% of Reddit DM graphs and 95% of multisource DM graphs.

## 4. The graph network and the pooled control

- **Graph model** (`02_prediction/01_package/epss/combined_training_v1/model.py`, frozen by `final_comparison_v1/model.py`; 49,921 parameters):
  - each node's 783 inputs are projected to 32, plus a subtype projection;
  - two typed-edge layers of width 32;
  - each edge's relation vector = a learned type vector + a projection of its 88 features;
  - the message is one shared network over [receiver, sender, relation];
  - incoming messages are summed along the stored edge direction only;
  - update with residual and LayerNorm, no dropout;
  - the readout is the mean over **all** nodes;
  - then it is joined with 32 structured and 4 source-flag values: 68 to 32 to 1, sigmoid.
- **Pooled control** (28,705 parameters): the mean of the TOKEN vectors only, projected to 32, the same structured branch and head. It removes all edges, non-token nodes, node types, subtypes and edge features at once.
- **Comparison gap:** no study has a "graph without edges" arm, so the graph-versus-pooled comparison never isolates the edges.
- **Cost:** a graph fit took about 537 s against 61 s pooled (description view). Peak resident tensors were 2.2-4.1 GB. In-memory loading cuts repeated work about 4x.
- **Design weaknesses:**
  - The mean readout lets long posts drown a 30-word description; one post has 496,000 characters.
  - The 783 inputs are squeezed into 32 values, with only two hops and one message network for all 23 relations.
  - There is no dropout; training error is half the validation error.

## 5. Evidence on what the graph and its features contribute

| Study | Comparison | Result | Verdict |
|---|---|---|---|
| FC01 Run 1, Reddit, 8,053 CVEs (RMSE) | graph minus pooled, description | +0.00070 [-0.00029, +0.00218] | Inconclusive |
| FC01 Run 1 | graph minus pooled, description+posts | -0.00003 [-0.00045, +0.00043] | Inconclusive |
| FC01 official test, 3,977 CVEs | graph minus pooled | -0.00070 (D), -0.00243 (DM); family intervals include zero | Inconclusive; the constant median beats all models |
| CT02, multisource validation (MAE) | graph minus pooled, six views | Mostly null; U favours the graph, DU favours pooled | Inconclusive |
| ET02, direct classification of high scores | graph against pooled, average precision | Graph lower in 11 of 12 view/dataset pairs (3 seeds, no intervals; Reddit has 9 positives) | Pooled better or equal |
| CC17/CC20, catalogue ranking, description+posts | graph without security edges minus graph with them | AP +0.015 [-0.011, +0.063] multisource; +0.005 [-0.027, +0.036] Reddit (group and seed resampling) | Removing security edges does not hurt |
| CC17/CC20 | pooled against graph | AP 0.637 against 0.595 multisource; 0.505 against 0.501 Reddit | Pooled at least as good |
| TRV01 | type-balanced against mean readout | AP 0.299 to 0.284 | Worse |
| TRV02-05 | subtype channels, repairs, description against description+GitHub summary | Intervals include zero | Inconclusive |
| Coreference review | supported links | 0 of 6 pronoun links; 20 of 44 links unsupported | Disabled |
| TA01 (this analysis), single graph features | ranking of Day-60 high scores | Node count 0.80, entities 0.78, security edges 0.68, security edges per 100 words 0.53-0.56 (multisource DM) | Signal tracks text volume |

The TRV and catalogue studies use the VulnCheck catalogue target, not the EPSS score. Several TRV result folders are absent from the current tree, so those numbers come from the experiment register.

## 6. Extraction quality

- **No human gold set exists.** The 300-description benchmark has zero completed reviews, and a two-human audit was planned but not returned.
- **The only figures come from one AI reader on 47 texts:**
  - 32 shared links, 10 extractor-only and 173 reader-only, giving precision 76.2%, recall 15.6%, F1 25.9%.
  - "Has version" accounts for 31 of the 32 agreements (precision 79.5%, recall 28.2%).
  - Every other relation had zero agreement, for example "affects" 0 of 27 and "causes" 0 of 43.
- **The main failure is entity typing.** Product names are labelled as organisations, people or places, or missed. Of 79 version links found only by the reader, just 18 had both endpoints typed correctly.
- **Rule improvements did not generalise.** A product-role rule gained on the development set but not on a blind set, and was rejected.
- **Reviewers were not independent.** Reviews and fixes were made by the same AI family on hand-picked samples.

## 7. Documentation against reality

- **Overclaiming guides:** the older guides (`00_documentation/02_tpg/02_TPG_COMPLETE_GUIDE.md`, `03_SECURITY_TPG_REFERENCE.md`, the chatbot report) claim coreference, AMR, "perfect recall" for identifiers, and CVE-to-software "affects" from co-occurrence. Code and data contradict these. The thesis section `tpg_construction.tex` is hedged and consistent with the evidence.
- **Stale examples:** the four reference graphs in `01_tpg/02_examples/02_graphson` do not match the current code, and the layout test would still pass on them.
- **Two edge-feature contracts:** core `tpg/contracts.py` (version 2.0, 64 channels) and the production combined contract (2.1, 88 channels).
- **No accuracy tests:** tests guard structure, provenance and specific regression cases.

## 8. Weaknesses, by importance for the research question

1. **The extra structure is mostly grammar and containment,** which the pooled vectors already encode through SecureBERT's context. The distinctive security layer is nearly empty except "has version".
2. **Relations need the CVE's own ID in the text,** and only 15 of 5,968 multisource descriptions contain it.
3. **Entity typing is poor** (spaCy small model and a short gazetteer).
4. **Size dominates:** the graph's signal tracks text volume and the mean readout mixes sources without knowing which is which.
5. **Edge features are crude:** hashed with collisions, and mostly zero.
6. **Evaluation cannot isolate edges** (no edge-free arm) and has few positives (9 to 87 high-score CVEs per assessment set).
7. **Inputs are retrospective:** current descriptions, and links and posts added after Day 60 (see LA01-LA03).

## 9. What would give the TPG a fair test

1. **An edge-free graph arm** (same nodes, node types and subtypes, no message passing), to isolate what edges add.
2. **A readout per source** (description apart from posts) instead of one mean over everything. A source-separated pooled readout already raised ranking in CT03 (+0.098 AUROC under MAE).
3. **A small human-annotated set** (even 100 descriptions, two annotators) to measure entity and relation accuracy before relying on them.
4. **Stronger entity typing:** a larger spaCy model or a security NER, and product/version extraction that does not depend on the CVE ID.
5. **Exact edge labels:** drop hashing in favour of one-hot grammar labels (45 values) and preposition indicators.
6. **Honest inputs:** Day-60 links and early posts, as in LA02-LA03.

## Sources

- Agent reports: `agent_reports/01_core_schema_pipeline.md`, `02_frontends_passes_extraction.md`, `03_combined_features_embeddings_cache.md`, `04_gnn_models_and_evidence.md`, `05_docs_quality_claims.md`.
- Graph profile: `profile_graphs.py`, `report/graph_profile.md`, `cache/graph_features.pkl`, `cache/vocabulary.json`.
- Checked by me against code: graph readout, message direction and pooled control (`combined_training_v1/model.py`, lines 10-90); FC01 Run 1 graph-versus-pooled intervals (`27_final_comparison_v1/01_reddit/runs/run1/report/intervals.csv`); security-edge removal intervals (`09_catalogue_classification/17_matched_security_edges_v1/historical_fits_cc20_assessment/five_seeds/{previous,reddit}/aggregate.json`).

> The bulk graph, data and cache folders of this study are not included; the scripts regenerate them.
