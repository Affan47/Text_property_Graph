# TPG claims versus evidence of extraction quality

Scope: documentation, thesis text, paper evidence and annotation/review outputs under `EPSS_TPG/`. Read-only. I read the documents and result JSON/text files; I did not run project code, so every statement about what the code does is taken from the project's own audit documents and is marked "unverified against code" where I did not open the source. All paths below are relative to `EPSS_TPG/` unless absolute.

Short version: the thesis (`tpg_construction.tex`) is carefully hedged and consistent with its evidence. The older guides (`02_TPG_COMPLETE_GUIDE.md`, `03_SECURITY_TPG_REFERENCE.md`, chatbot report) make broader claims, mostly without measurements. The only measured extraction quality is one single-AI-reader pilot (47 texts; precision 76.2 percent, recall 15.6 percent) and several assistant (model) source reviews. No human-annotated gold set exists; the planned two-human audit (TA01) has not been returned.

---

## 1. Capabilities claimed, and the evidence for each

Key to evidence: M = measured number exists; S = structural/regression test only (no accuracy); A = assistant/model qualitative review; N = none; X = contradicted or superseded.

| Capability | Where claimed | What the evidence says | Rating |
|---|---|---|---|
| 13 node types (DOCUMENT, PARAGRAPH, SENTENCE, TOKEN, ENTITY, PREDICATE, ARGUMENT, CONCEPT, NOUN_PHRASE, VERB_PHRASE, CLAUSE, MENTION, TOPIC) | `02_tpg/02_TPG_COMPLETE_GUIDE.md` sec. 7; `10_mechanism_review/README.md` 3.2 | Census over final caches: CONCEPT and MENTION have 0 rows in both collections. 11 of 13 node types occur (`06_papers/Estimating_EPSS.../evidence/SCHEMA_TRACE.md`). Structural validation of all 52,276 v2 graph objects (59,642,233 nodes, 197,491,220 edges) found no violations of implemented checks (`05_results/08_fresh_studies/05_graph_quality_v1/review/REPORT.txt`). | S (structure only) |
| 23 edge types: 13 base + 10 `SEC_*` | same; thesis `tpg_construction.tex` | 18 of 23 occur in the union of the two collections (17 older, 16 Reddit). Never produced: COREF, AMR_EDGE, SIMILARITY, `SEC_LOCATED_IN`, `SEC_USES_FUNCTION` (SCHEMA_TRACE table). | M (occurrence census) |
| Dependency (DEP), reading order (NEXT_*), containment, token membership | guides | Fresh spaCy re-parse reproduced tokens, lemmas, POS, dependencies, sentences and noun phrases for selected graphs; source text matches node spans (REPORT.txt sec. 2). Accuracy of spaCy itself is not measured here; parser errors are acknowledged (",redteam" tagged as a verb; "insecure" as verb). | S plus examples |
| Security entities (CVE_ID, CWE_ID, SOFTWARE, VERSION, CODE_ELEMENT, ATTACK_VECTOR, IMPACT, VULN_TYPE, SEVERITY, REMEDIATION) as ENTITY subtypes | guides 02/03; thesis | Counted (sec. 3). Accuracy: only product and version names measured against one AI reader (exact SOFTWARE name recovered 27 of 76 blind-sample product mentions; 36 of 69 on the design sample). Other entity types not measured against any reference. Documented error categories in sec. 2. | M (SOFTWARE only), A (others) |
| Ten typed security relations | guide 03 sec. 4; thesis | Per-relation counts in sec. 3. Only `SEC_HAS_VERSION` has any agreement (31 shared with the AI reader). `SEC_AFFECTS`: 0 shared of 27 reader-only; `SEC_CAUSES`: 0 shared, 43 reader-only, 1 machine-only; `SEC_EXPLOITED_BY` 0 of 6; `SEC_LOCATED_IN` 0 of 7; `SEC_THREATENS` 0 of 5; `SEC_MITIGATED_BY` 0 of 2; `SEC_USES_FUNCTION` 0 of 1; `SEC_HAS_SEVERITY` 1 shared, 1 machine-only, 3 reader-only; `SEC_CLASSIFIED_AS` no instances in either source (`05_results/09_catalogue_classification/07_single_reader_pilot_v1/comparison/aggregate.json`). | M, poor outside HAS_VERSION |
| Edge evidence / provenance (sentence, span, method, status, qualifier) | thesis; `TPG_EXTRACTION_EVIDENCE.md` | Checked for the worked record (CVE-2020-36084: node 48 to node 47, `SEC_HAS_VERSION`, method `explicit_adjacent_product_version`, status `candidate`; `evidence/WORKED_RECORD.md`) and by structural validators. Not a correctness measure. | S |
| Negation / modality retained, not converted to positive facts | `IMPLEMENTATION_V2.md`; thesis | Unit test `test_negation_retained_not_converted_to_positive_fact` (synthetic). Pre-fix probe S03: "No CVE-2024-1111 affects Apache" produced an affirmed AFFECTS edge; the post-fix document says only "further experiments are still needed for relation accuracy". Negation is explicitly not graded in the TA01 score. | S, partial |
| Coreference (COREF as analogue of data flow) | Guide 02 sec. 5/9, WHO example (59 COREF edges) | Disabled in the paper graphs: 0 COREF rows in both collections; `tpg_combined_v2` docs say "COREF is disabled". Earlier v4 coreference was reviewed by an assistant: of 44 selected links, 17 supported, 20 unsupported, 7 limited/ambiguous; 5 of 6 pronoun links unsupported (`01_tpg/09_annotation/08_v4_semantic_review/README.md`). Pre-fix probe L01: "John met Alice. He left." linked He to Alice. | X for paper graphs (unused); poor where tested |
| Semantic role labelling (SRL_ARG, ARGUMENT, PREDICATE) | guide 02 | Present (SRL_ARG 10.6M rows older, 1.7M Reddit) but it is a dependency-based approximation, not an SRL model (`10_mechanism_review/README.md` 3.1). No accuracy measured. Assistant audit found false predicates (version-shaped nouns presented as predicates, 4 events/3 CVEs; 8 orphan arguments/3 CVEs) and a correction (v6) removed them; thesis says the correction changed 44 description graphs (unverified: I did not locate the source file). | S plus A |
| Discourse (RST_RELATION, DISCOURSE) | guide 02 | Marker-word based, not an RST parser (README 3.1). RST_RELATION 105,692 older / 9,394 Reddit rows. Pre-fix probe F04: "Software runs locally." matched a discourse marker by word prefix (fixed per IMPLEMENTATION_V2). No accuracy measured. | S |
| AMR | guide 02 mapping table (AMR_EDGE) | Declared only; 0 rows; README 3.3 states declaring is not implementing. | N (not implemented) |
| Topics | guide 02 sec. 8; WHO doc says "TF-IDF" | README 3.1: frequent content lemmas, not TF-IDF or a topic model. Reviewer notes TOPIC nodes are derived lemmas, not source spans. 14,341 TOPIC nodes in the 16-CVE readout. Identifier-only topics (7,620 older / 7,287 Reddit) were removed in v3. No quality measure. | X (WHO doc contradicts README) |
| Similarity edges | guide 02 | Declared, 0 rows. | N |
| Cross-modal TPG+CPG alignment (Level 3, `CrossModalAligner`, REFERS_TO etc.) | guide 02 sec. 11 | Only a code path and synthetic test (`test_cross_modal_merge_preserves_schema...`). IMPLEMENTATION_V2: "heuristic alignment, not validated source-to-sink or Joern-equivalent data-flow analysis". Not used in EPSS experiments (SCHEMA_TRACE: no cross-modal types enter the maps). | N (unvalidated, unused) |
| Hybrid frontend (rule + SecBERT prototype similarity) as default | guide 03 sec. 2c | Single-advisory comparison (CVE-2024-7890, 214 words): rule 27 security entities, model 15, hybrid 40; "Avg Confidence" 0.89/0.48/0.74. Confidence is a rule score or cosine, not a probability, and no reference labels exist. The final paper graphs use the rule-based path with embeddings added afterwards (SecureBERT 2.0 does not choose labels or edges: thesis). | N for accuracy |
| Learned extraction (GLiNER2) | `LEARNED_EXTRACTOR.md`, `09_annotation/02_learned_suggestions` | Smoke run on 3 descriptions only; retained entities 4/10/6, retained claims 2/0/2, rejected 5/8/6. It produced an unsupported `fixed_version` for OpenSSH 4.2p1 (CVE-2006-0225) that structural checks cannot catch. README: "No precision, recall or F1 claim is justified." Not used in EPSS graphs. | A (negative example) |
| Embeddings in graph (SecureBERT 2.0, 768-value span vectors, frozen) | thesis; guide 12 | Identity and window handling verified by receipts; "token-coverage exceptions" in receipts. Not an extraction claim. | S |
| Application: document KB, TPG-based retrieval (`tpg_app`), chatbot | `05_APPLICATION_GUIDE.md`, `07_CHATBOT_TECHNICAL_REPORT.md` | One 20-question run on one document (NIST AI RMF): 13 correct (65 percent), 6 partial, 1 miss, plus one adversarial multi-hop passed; live session, single run, scorer not stated. The comparison "vector RAG typically 55-65 percent" is an unsourced assertion: no vector baseline was run. The mechanism review says the QA path uses entity/predicate matching plus BM25, not graph paths. | M (weak), baseline claim unsupported |
| Application: GNN input for EPSS | thesis | Graph vs pooled-embedding comparisons: neither the official Reddit test nor the within-version study established that the TPG estimated scores more accurately than pooling (`10_conclusion.tex`). Removing security edges (inference-time mask or retrained) changed AP by +0.0147 (-0.0112 to +0.0628) older and +0.0050 (-0.0269 to +0.0356) Reddit; neither benefit nor harm established (`02_prediction/05_studies/08_catalogue_classification/09_SECURITY_EDGE_RANKING.md`). Only 153 of 327 older and 1,855 of 3,624 Reddit graphs even had an edge to remove. | M: no demonstrated benefit |
| Application: inspectability / traceability to wording | thesis discussion | Demonstrated qualitatively: inspection revealed version numbers treated as predicates and CIS Safeguard headings read as product releases (sec. 2). This is the project's strongest supported claim. | A, concrete |
| Determinism and speed ("fast, 0.07 s per 200 words"; "perfect recall for structured identifiers") | guide 03 sec. 2a | Timing table is unattributed (no hardware or run identifier). "Perfect recall" has no reference set; contradicted in part by probes S09 (unfamiliar products), S11 (Unicode span corruption) and the 2,445 NaN-load note. | N / X |

---

## 2. All measured extraction quality

### 2.1 Inventory of studies (everything found)

| # | Study | Location | Sample | Annotator | Output | Status |
|---|---|---|---|---|---|---|
| E1 | TA01-P single-reader pilot | `02_prediction/05_studies/08_catalogue_classification/07_SINGLE_READER_PILOT.md`; `05_results/09_catalogue_classification/07_single_reader_pilot_v1/` | 48 items, 47 scorable, 16 strata x 3 (balanced by collection, source D/M, length, machine-link presence); fitting-only data | One AI reader, sealed before comparison; saw no graphs | Precision/recall vs reader | Complete; explicitly "not a return from either human reviewer" |
| E2 | Product-name endpoint diagnosis (TA02) | `08_PRODUCT_ENDPOINTS.md`, `.../08_product_endpoint_audit_v1/` | the 79 reader-only product/version links from E1 | Derived from E1 | Failure categories | Complete |
| E3 | Candidate product-role rule: design set then blind set | `08_PRODUCT_ENDPOINTS.md` | design set = the same 48 docs (47 scorable); blind set 64 new texts (16 per collection/source cell); reserve 256 texts | One AI reader for blind annotations | Rule did not transfer | Rule rejected, not in the graphs used for ranking |
| E4 | List-rule follow-ups | `07_SINGLE_READER_PILOT.md` | 139 remaining fitting texts; then 187-text packet and 581 unused | One AI reader inspecting only proposed additions | Candidate additions only; no recall | Not promoted |
| E5 | TA01 two-human blinded audit | `06_SECURITY_RELATION_AUDIT.md`; `05_results/.../06_security_relation_audit_v1/` (packets, `TA01_reviewer_A.zip`, `TA01_reviewer_B.zip`) | up to 96 docs per dataset x source x length, 12 with and 12 without a link per cell (summary shows 12 per cell, 187 items) | Two humans plus adjudicator (planned) | Correct/extra/missed per type | NOT returned. Thesis: "has not produced an adjudicated result". |
| E6 | Security-claims gold sample | `01_tpg/09_annotation/01_security_claims/` | 300 CVE descriptions (seed 42 from 5,654 distinct normalised texts of 5,968) | none yet: `complete: 0, unreviewed: 300` | none | Empty. Structural validation only. |
| E7 | Rule baseline vs GLiNER2 on 3 descriptions | `01_tpg/09_annotation/04_rule_baseline/`, `02_learned_suggestions/` | 3 first-entries (not random) | none (human review packet `05_human_review/01_pilot` all pending) | counts only | Pilot, no accuracy |
| E8 | DQ11 product/version review | `09_annotation/07_product_version_review/` | 56 development CVEs, 110 version mentions | Assistant source/code analysis; human decisions pending | coverage counts | Complete as analysis; explicitly "not accuracy" |
| E9 | DQ14 bounded review of v4 coreference candidates | `09_annotation/08_v4_semantic_review/` | 44 links, 22 CVEs (all 22 different-type repeated-text candidates, all 6 pronoun, 6 same-type controls, 10 product/version by hash) | Assistant, human statuses pending | judgments | Complete; v4 includes COREF that final graphs do not use |
| E10 | TRV01/TRV02 type-balanced readout and v5 semantic audit | `09_annotation/08_type_readout_review_v1/`, `09_v5_semantic_audit_v1/` | 16 training CVEs (selected by type balance, 159,292 tokens, 25,127 entities across the copied graphs) | Assistant source-grounded review | error taxonomy; 87 edges and 30 nodes suppressed across 9 changed CVEs | Complete; "no extraction precision is claimed" |
| E11 | Graph-quality review of all v2 graphs | `05_results/08_fresh_studies/05_graph_quality_v1/review/REPORT.txt` | 52,276 graph objects, structural; plus manual examples | Automated checks plus assistant reading | pattern counts, not error rates | Complete |
| E12 | Pre-fix mechanism and security reviews | `00_documentation/02_tpg/10_mechanism_review/` (28 probes; 5,968-description rule-only run) | synthetic probes plus full corpus coverage | Assistant | defects; coverage | Complete; later fixes in IMPLEMENTATION_V2 |
| E13 | DG relevance (summary vs description relevance) | `09_annotation/10_dg_relevance_v1/` | 16 CVEs | Assistant | 9 aligned, 4 mixed scope, 2 insufficient, 1 conflicting | Not TPG extraction; concerns scraped GitHub summaries |

Nowhere is there a human-adjudicated precision/recall figure, inter-annotator agreement, or a Cohen's kappa. A script `02_prediction/03_analysis/08_catalogue_classification/07_check_annotation_agreement.py` exists and is tested, but no agreement result was produced (needs the two human returns).

### 2.2 The only precision/recall numbers (E1, versus one AI reader, 47 texts)

Source: `05_results/09_catalogue_classification/07_single_reader_pilot_v1/comparison/aggregate.json`; discussed in `02_prediction/05_studies/08_catalogue_classification/12_FINAL_REPORT_EVIDENCE_REVIEW.md` lines 46-47.

Exact match = same relation type, direction, and start/end offsets of both mentions.

| Group | Texts | Shared | Extractor only | Reader only |
|---|---:|---:|---:|---:|
| Older, descriptions | 12 | 18 | 2 | 54 |
| Older, posts | 11 | 6 | 2 | 40 |
| Reddit, descriptions | 12 | 3 | 3 | 32 |
| Reddit, posts | 12 | 5 | 3 | 47 |
| Total | 47 | 32 | 10 | 173 |

- Overall precision 32/42 = 76.2 percent; recall 32/205 = 15.6 percent; F1 25.9 percent (all relative to one AI reader).
- `SEC_HAS_VERSION` only: shared 31, extractor-only 8, reader-only 79; precision 79.5 percent, recall 28.2 percent.
- 31 of the 32 agreements are product-to-version; 1 is a severity link. Every other relation has zero agreements.
- Older descriptions are best (HAS_VERSION precision 90 percent, recall 37.5 percent).
- Caveats stated by the authors: balanced sample, not prevalence; reader knew earlier critiques so full blinding is not claimed; boundary mismatches count as errors (3 reader-only links have a same-version, overlapping-product extractor counterpart); negation/qualifiers not graded; a single AI reader is not ground truth.

The thesis reproduces the counts (32/10/173; 48 texts, 47 scorable; 18 of 79) but does not state the recall percentage; the reader is told "These are disagreements with one reading."

### 2.3 Why links are missed (E1/E2)

- Of the 79 reader-only product-to-version links: 18 had both exact typed nodes (a link rule could recover them), 5 only the product, 30 only the version, 26 neither. So 61 need node-level (entity) fixes.
- Of the 56 links lacking the exact product node: 20 had the exact span typed as another entity (organisation, person, place), 18 an overlapping SOFTWARE span, 9 another overlapping entity, 9 nothing. These 56 links are only 33 distinct product mentions in 19 documents.
- Candidate product-role rule: design set 36 to 42 of 69 exact product mentions (7 extra proposed, 6 correct; 3 extra links, 2 exact). Blind set of 64 texts: the extractor matched 27 of 76 product mentions and 20 of 104 directed links, unchanged by the rule. Exact name recovery by cell 6/26, 8/18, 8/20, 5/12. After removing 3 texts for historical-evidence closure: 26/65 names, 19/91 links. Reserve 256 texts: rule proposed only 2 roles, 1 correct, 1 included a record heading in the span. Conclusion in the source: improvement did not reproduce; rule not deployed.
- Product/version recall on the blind set is therefore about 27/76 = 36 percent for names and 20/104 = 19 percent for links (my computation from the reported counts, one AI reader).

### 2.4 Error types found (assistant reviews), with real examples

| Error type | Real example | Source |
|---|---|---|
| Control heading read as product release | Numbered CIS Safeguard headings parsed as "Safeguard <n>" product-version. Reddit `SEC_HAS_VERSION` rows fell from 42,183 (v2) to 27,132 (v3 corrected): 15,051 CIS-heading findings, about 36 percent of v2 Reddit version edges. A genuine product, "One Identity Safeguard for Privileged Passwords before 7.5.2" (CVE-2024-45488), is retained. | SCHEMA_TRACE; REPORT.txt |
| Version-shaped word treated as predicate | version nouns in release lists ("versions" twice in CVE-2024-7587) as action predicates | v5 audit; thesis discussion |
| NER type conflicts with correct security entity | "Denial of Service" as ORG (CVE-2022-24611); "Windows" as LOC and "ESET Endpoint Antivirus" as PERSON (CVE-2021-37851); three "10.97.3" tagged DATE although VERSION nodes exist (CVE-2024-7587); "Victure router" as WORK_OF_ART (CVE-2024-53937); macOS product names as PERSON (CVE-2024-54529) | v5 audit decisions |
| Generic attacker phrase labelled ATTACK_VECTOR | "allows an attacker" (CVE-2024-24795); "allow an attacker" (CVE-2024-48973) | v5 audit; 5 events in 5 CVEs |
| Ordinary word labelled CODE_ELEMENT or product part labelled vector | "system" as code (2 events); "Remote" in "TeamViewer Remote Clients" as access vector | v5 audit |
| Hardware version typed as software version | "hardware 1.0" (CVE-2024-53937) | v5 audit |
| Passive-agent "by" labelled as an argument | "bare_by_agent": 70,744 occurrences older, 13,748 Reddit (across overlapping views, not unique CVEs) | REPORT.txt; v3 correction |
| Vulnerability phrase word labelled as code | "free"/"buffer" inside vulnerability phrase: 7,084 older, 15,869 Reddit occurrences | REPORT.txt |
| Missed or truncated release forms | "Java 7u291", integer-only "16"; "8 through 11" (range) missed (CVE-2024-29291); alphanumeric firmware ids; "2022 SU6"; F5 BIG-IP "16.1.x" removed by an address filter because "BIG-IP" ends in "IP" (CVE-2022-26130). | DQ11 analysis; v5 audit |
| Ranges and lists not represented | ESET: ten product links but nine later upper endpoints unowned (CVE-2022-27167); Zyxel 16 endpoints recognised but unlinked (CVE-2022-30525); Splunk 8.1 link does not encode the range (CVE-2021-31559) | DQ11 analysis |
| Cross-sentence ownership | "patched in 9.0.1" separated from Hawk (CVE-2022-29167) | DQ11 |
| Coreference identity wrong | "which follows a rogue zip file" linked to Tatsu WordPress; "This" (vulnerability) linked to Typecho v1.3.0 (CVE-2024-35539); equal "8u281" under Java SE and Java SE Embedded merged (CVE-2021-2163); 5 of 6 pronoun edges unsupported | DQ14 (v4) |
| Version-fixed hallucination by learned extractor | OpenSSH 4.2p1 as `fixed_version` (CVE-2006-0225); also in CVE-2008-1483 | learned smoke test |
| Pre-fix relation errors (synthetic) | "CVE-A affects Apache. CVE-B affects nginx." produced 4 AFFECTS pairs instead of 2 (F02); passive "exploited by"/"fixed by" lost (S02); "No CVE affects Apache" affirmed (S03); "allows a remote attacker to cause denial of service" read as EXPLOITED_BY, conflating capability with exploitation (S08); "has low confidence" became SEVERITY (S10); "affects Apache and nginx" links only Apache (S09) | `SECURITY_REVIEW.md`, `audit_evidence.txt` |
| Garbage-in graphs | ",redteam" (8 chars, 7 nodes); CVE-2024-38206 Reddit graph 37,591 nodes built from 10 near-duplicate documents (20 pairs with Jaccard >= 0.90); CVE-2022-0811 graph 155,464 nodes (one 492,778-character post) | REPORT.txt |

Counts in the v5 audit (16 training CVEs, hand-picked by type balance, assistant reviewer): `NER_TYPE_CONFLICT` 10 events/6 CVEs; `GENERIC_ATTACKER_NOT_VECTOR` 5/5; `NOMINAL_PREDICATE` 4/3; `NOMINAL_PREDICATE_RELATION` 4/1; `ORPHAN_DERIVED_ARGUMENT` 8/3; `BARE_SYSTEM_NOT_CODE` 2/2; `HARDWARE_NOT_SOFTWARE_VERSION` 1/1; `PRODUCT_REMOTE_NOT_VECTOR` 1/1. Total 87 edges and 30 nodes suppressed in 9 of 16 CVEs. There is no denominator for how many nodes were reviewed and judged correct, so these are error examples, not an error rate.

### 2.5 Assessment of the DQ14 numbers (assistant, v4 coreference candidates)

17 supported, 20 unsupported, 7 limited among 44; by group: different-type repeated surface 4/13/5 of 22; pronoun 0/5/1 of 6; same-type controls 3/2/1 of 6; product/version (hash-selected) 10/0/0 of 10. Not a precision estimate (groups selected by risk flag). The ten hash-selected product/version links were all supported "as named associations with stated bounds", which fits the 76-79 percent precision against the single reader.

---

## 3. Graph statistics reported for the paper

### 3.1 What is reported

Source: `00_documentation/06_papers/paper_revisions/05_ve_graph_characterization_ay.tex`; data `paper_revisions/evidence/05_graph_features.json` (generated by `05_graph_features.py` from the v3 caches, training split only). I recomputed the table values from the JSON; they match.

Mean per graph, training split, CVEs having both a description and usable posts (2,533 multisource; 2,077 Reddit):

| Collection, text | Nodes | All edges | Security entities | Security edges | Graphs with at least one security edge (my computation) |
|---|---:|---:|---:|---:|---:|
| Multisource D | 102.1 | 312.0 | 4.21 | 0.51 | 880/2,533 = 34.7 percent |
| Multisource M | 5,128.2 | 17,420.1 | 74.68 | 2.55 | 927 = 36.6 percent |
| Multisource DM | 5,229.2 | 17,735.1 | 78.89 | 3.06 | 1,184 = 46.7 percent |
| Reddit D | 103.3 | 314.5 | 4.80 | 0.65 | 1,054/2,077 = 50.7 percent |
| Reddit M | 1,316.5 | 4,058.1 | 77.57 | 1.00 | 684 = 32.9 percent |
| Reddit DM | 1,418.9 | 4,375.6 | 82.37 | 1.65 | 1,381 = 66.5 percent |

The thesis states 684 of 2,077 post graphs and 1,054 description graphs (matches). Linked-summary subsets: 2,033 multisource and 91 Reddit CVEs; mean security edges per graph 3.41 to 3.70 (multisource DM to DMU) and 2.08 to 2.21 (Reddit).

Security edges in DM graphs, training split (thesis Table `sec_edge_counts`, matches JSON):

| Relation | Multisource | Reddit |
|---|---:|---:|
| Product to version (`SEC_HAS_VERSION`) | 6,812 | 2,985 |
| CVE to severity (`SEC_HAS_SEVERITY`) | 840 | 290 |
| CVE to weakness class (`SEC_CLASSIFIED_AS`) | 71 | 136 |
| Other | 17 (AFFECTS 1, CAUSES 13, THREATENS 3) | 26 (AFFECTS 1, CAUSES 20, MITIGATED_BY 5) |
| Total | 7,740 | 3,437 |

HAS_VERSION is 88.0 percent and 86.8 percent of all security edges. `SEC_AFFECTS` totals 1 edge in each collection's DM training graphs.

Mean security entity mentions per graph (thesis table): version 1.47/7.32 (multisource D/M), software 0.97/30.00, CVE id 0.02/10.60, impact 0.49/12.42; Reddit version 1.67/5.65, software 1.19/8.42, CVE id 0.02/48.02, impact 0.48/7.24.

Whole-cache census (all train and validation graphs, `SCHEMA_TRACE.md`): older 19,698 distinct graphs, 47.8M nodes (v2) to 47.77M (v3), 160.9M to 160.8M edges; Reddit 32,578 graphs, 11.85M to 11.81M nodes, 36.6M to 36.5M edges. Whole-cache security edge rows (older / Reddit): HAS_VERSION 30,516 / 27,132; HAS_SEVERITY 3,359 / 708; CLASSIFIED_AS 239 / 276; CAUSES 80 / 157; AFFECTS 18 / 3; THREATENS 15 / 0; EXPLOITED_BY 12 / 0; MITIGATED_BY 0 / 10; LOCATED_IN 0 / 0; USES_FUNCTION 0 / 0.

Earlier 5,968-description rule-only run (pre-fix, `SECURITY_REVIEW.md`): 344 graphs (5.76 percent) had at least one security edge; 361 edges: HAS_VERSION 309, CAUSES 50, HAS_SEVERITY 2; seven relation types had 0 instances. Only 15 descriptions contained their own CVE id; 5,857 contained no CVE id (so relations anchored on CVE_ID cannot form).

### 3.2 What these statistics do and do not show

They show: size (the graphs are large: roughly 3 edges per node, about 100 nodes per description, thousands for posts); extraction output is dominated by one relation type; social-media graphs are much larger but their security-edge yield per node is lower (D: 0.51 edges per 102 nodes; M: 2.55 per 5,128); only 35 to 51 percent of description graphs have any security edge (so about half to two thirds of descriptions give the GNN a graph with zero security relations); many CVEs rely only on entity nodes and ordinary linguistic edges.

They do not show: accuracy (the thesis says so: "counts measure neither how common the relationships are in the world nor how often the rules are correct"); recall; that relations contribute to prediction ("These counts describe what the extractor recorded, not how much a relation contributed"); that posts are about the target CVE (Reddit M averages 48.02 CVE-id mentions per graph, driven by multi-CVE posts, and some huge graphs are near-duplicates); coverage by CVE of any type other than "has at least one security edge". Means are dominated by outliers (max graph 155,464 nodes versus median 238; mean of 5,128 nodes for M). Medians, distributions and variance are not reported. Mean counts also count repeated mentions separately. Also note the very low `SEC_AFFECTS`, `SEC_EXPLOITED_BY`, `SEC_MITIGATED_BY`: the relations most meaningful for exploitation are nearly absent, while HAS_VERSION (a mention-only association) dominates. HAS_VERSION edges are labelled "mention, not affected or fixed".

Both statistics and the graph-quality review rely on one caveat I confirm: the HAS_VERSION edge count in the Reddit v2 caches was inflated by about 36 percent by a systematic false positive that the v3 correction removed; the paper counts are from v3, but any earlier number quoted in older docs (e.g. `00_README.md` "19 typed security edges", "92 same-span coreference candidates removed") refers to different, earlier builds.

---

## 4. Gaps and contradictions

Verified from documents; "unverified" where code was not opened.

1. **Three generations of description coexist.** The complete guide (`02_TPG_COMPLETE_GUIDE.md`) and `03_SECURITY_TPG_REFERENCE.md` describe the original system (co-occurrence edges, 35 known products in the guide versus "40+ entries" in 03, coref, RST, AMR, Joern isomorphism, hybrid default). The thesis and `SCHEMA_TRACE.md` describe a different final pipeline (rule-only security extraction plus v5/v6/v7 corrections, COREF off, documents joined and parsed per paragraph, relations require sentence evidence, version ownership rule stricter, ENTITY_REL duplicates removed). The older guides were not updated: `03` still says relation creation is "If CVE and SOFTWARE in same sentence -> AFFECTS", which the mechanism review (F02) shows produces false pairs and which thesis text says is not how final relations are made (unverified against the current `security_relations.py`).
2. **Security edge representation.** `03` says security relations are stored as ENTITY_REL with an `entity_rel_type` property; the thesis/SCHEMA_TRACE says dedicated `SEC_*` types exist and duplicate generic security ENTITY_REL are removed. Both can be true for different versions; the older document is stale.
3. **Coreference, AMR, similarity.** Guides present COREF as the text analogue of a data-flow graph and claim a mapping to AMR and similarity edges. Final graphs have 0 COREF, 0 AMR, 0 SIMILARITY. The thesis is honest (reserved and unused), but the guide's "key innovation" table is not. The project's own v4 coreference review found most different-type and pronoun links unsupported.
4. **Topic nodes.** WHO analysis says TF-IDF; mechanism review says frequent lemmas, not TF-IDF; SCHEMA_TRACE: at most five eligible lemmas per document (v7).
5. **"Perfect recall for structured identifiers"** (03 sec. 2a) is not supported. Version recall was measured at about 28 percent against one reader, and 12 of 56 audited descriptions had no recognised version at all. Identifier recall for CVE/CWE ids alone is unmeasured, though the regex is likely high (unverified).
6. **CVE identity gap.** Only 15 of 5,968 descriptions contain their own CVE id, so `AFFECTS`, `CLASSIFIED_AS`, `EXPLOITED_BY`, `MITIGATED_BY`, `USES_FUNCTION`, `HAS_SEVERITY` (all CVE-anchored) can rarely fire in descriptions. A binary node flag marks mentions of the record's CVE (guide 11), but the record id is not inserted as a node (thesis: "no such mention is inserted merely because the identifier appears in the dataset"). This is by design but explains the AFFECTS=1 result; the guides still advertise AFFECTS as a core relation.
7. **Thesis versus measured extraction.** The thesis text on extraction is conservative and accurate. It does not report recall of 15.6 percent, only counts; a reader could infer high agreement from "agreed on 32 links" without the denominators. The abstract-level statement that the graph "keeps the words from which each relationship was extracted" is supported (provenance); that relations are accurate is not claimed.
8. **Documentation timeline contradictions.** `00_README.md` says "Frozen embeddings have not been generated for these [v2] caches" while `12_COMPACT_CORRECTED_CACHE.md` and the thesis describe v3 with embeddings; `00_README.md` links to `09_annotation/08_v4_semantic_review/README.md` relative to the wrong folder. `00_README.md` still lists "2,548 training and 1,104 validation CVEs" (CD03 v2) whereas `11_...` lists 2,546 training for the same collection (the 2 CVE difference is unexplained in the documents I read).
9. **Different CVE counts.** The thesis uses "2,533 multisource and 2,077 Reddit" training CVEs with both D and M; `11_...` gives training totals 2,546 and 24,213. These are consistent (subset with posts), but the paper's Reddit coverage statistic is striking: only 2,077 of 24,213 Reddit training CVEs have accepted post text (discussion), while the test set has 3,976 of 3,977; so graph statistics for DM describe about 9 percent of Reddit training.
10. **Unverified: thesis claims on corrections.** "Correcting the rule changed 44 description graphs. A separate correction restored the severity subtype and affected 85 other CVEs; holding weights fixed changed none of the class decisions on the 16 affected validation CVEs." I did not locate a result file for these numbers (unverified).
11. **Application claims without baselines.** Chatbot benchmark: 20 questions, one document, one session, no vector-RAG run, comparative claim "55-65 percent typically" unsourced. The mechanism review itself says no retrieval benefit or state-of-the-art claim is established and the QA path does not use relation paths.
12. **Cross-modal Level 3 and Joern-equivalent claims.** The complete guide's closing statement says the exporter is "the exact same GraphSON format that SemVul, Devign, Reveal already consume". Devign/Reveal compatibility is not tested anywhere I read; SemVul compatibility is described as shared `data.x`, `edge_index`, `edge_type` (unverified).
13. **Human annotation is missing everywhere.** 300-description gold sample: 0 reviewed. Two-human audit: not returned. Human review pilot packet: all pending. Every "review" is by the same AI assistant family that also built and corrected the extractor, so correction-then-review is not independent. The authors flag this repeatedly and I note it as the central evidential gap.
14. **Selection effects.** Review samples were hand-chosen (type-balanced; first-three; risk-flagged; development CVEs that motivated the rules). Reports say so; fixes were then evaluated on data used to design them (design-set gains 36 to 42, 15 of 15 additions) and did not transfer on the blind sample, which is a documented overfitting-to-review pattern.
15. **Structural validity versus semantic validity.** The 52,276-graph check proves well-formedness (one weak component, endpoints valid, spans match source). It says nothing about label truth. The three schema-level numbers (11 of 13 node types, 18 of 23 edge types observed) measure occurrence, not correctness.
16. **Model-input reality versus public graph.** SCHEMA_TRACE says the learner receives 13 type indicators, 768 embedding values, an observed bit and a target-CVE bit (783 columns), a separate entity-subtype projection, 23 edge-type embeddings and 88 hashed edge channels. The public JSON graph is richer than the tensor (no raw confidence, sentence position, cluster id or evidence text reach messages). Pre-fix audit S12/L02 notes that security subtype and dependency sub-labels were not in features; the current ET02 model adds a subtype projection (so S12 is handled for these experiments; unverified against code).

---

## 5. Positioning against related ideas (the project's own text)

| Related idea | How the project positions TPG | Where |
|---|---|---|
| **Code property graph (Joern, Yamaguchi et al. 2014)** | The guide claims "structural isomorphism" with CPG (AST to dependency parse, CFG to reading order, DFG to coreference, PDG to RST discourse) and says GNN methods for code (R-GCN, R-GAT; SemVul, Devign, Reveal) carry over. The thesis is more modest: "The idea comes from the code property graph used in SemVul, but the evidence here is language rather than program structure." The mechanism review explicitly rebuts the strong analogy: reading order is not control flow, shared reference is not reaching definition, a discourse marker is not control dependence, verbs are not callable functions; analogies are "architectural analogies, not a proof". | `02_TPG_COMPLETE_GUIDE.md` sec. 5-7; `tpg_construction.tex`; `10_mechanism_review/README.md` 7.3 |
| **Knowledge graph** | `05_APPLICATION_GUIDE.md`: "The TPG plays the role a knowledge graph plays in industry pipelines, but it is built from linguistic structure... plus a pluggable domain overlay." The mechanism review describes TPG as a text-annotation graph framework, not a verified knowledge graph; the DQ14 decision says "Keep v4 as a frozen candidate graph, not a verified knowledge graph"; thesis says extracted edges are "candidates extracted from text, not independently verified facts" and "a relation mentioning exploitation does not supply a VulnCheck catalogue label". Types of nodes and edges are fixed in advance; the mentions and links are not. | `05_APPLICATION_GUIDE.md`; DQ14 README; thesis |
| **Plain embeddings / pooling** | Treated as the baseline in the experiments: the pooled reader "averages the available token vectors directly ... sees the same words without using the product-to-version link or any other graph edge" (thesis). Result stated plainly: no study established that the TPG estimates scores or ranks better than pooling; pooled text was generally at least as competitive (conclusion; ranking table: pooled AP 0.6369/0.5052 vs graph 0.5950/0.5008 on the 327-case older and Reddit KEV assessments). The graph's claimed advantage is traceability, not accuracy ("That benefit is distinct from a gain in ranking"). The chatbot report claims entity precision over vector RAG without a test. | thesis `tpg_construction.tex`, `10_conclusion.tex`, `08_ranking_results.tex`; `09_SECURITY_EDGE_RANKING.md`; chatbot report sec. 22 |
| **Other graph NLP / retrieval work** | Mechanism review sec. 8 lists GrAF (Ide and Suderman 2007), Jurczyk and Choi 2015 (dependency, SRL, entities and coreference for QA; "a particularly close comparison"), TextGCN, GraphRAG and HippoRAG; states what can be claimed ("a CPG-inspired framework that combines linguistic annotations, optional domain relations and graph-learning exports") and what cannot ("first text property graph", "better than vector retrieval", "state of the art", "revolutionary"). | `10_mechanism_review/README.md` sec. 1 and 8 |
| **Learned extraction** | Positioned as a future replacement for hand rules, not as current practice: research proposal only; the project's own GLiNER2 smoke run showed semantic errors that structural validation cannot detect. | `DYNAMIC_SECURITY_TPG_RESEARCH.md`; `LEARNED_EXTRACTOR.md`; learned-suggestions README |

Observation: the older guides (02, 03, 07) read as advocacy ("revolutionary" framing is itself rejected in the review); the later review documents and the thesis are the evidence-based position. A reader should treat 02/03/07 as design descriptions of an early system and use `10_mechanism_review`, `SCHEMA_TRACE.md` and the thesis chapter as the current account.

---

## 6. What would close the gaps (derived from the above, not from the project)

- Return and score the TA01 two-human audit (packets exist); report per-relation precision, recall, and inter-annotator agreement with confidence intervals.
- Annotate part of the 300-description gold sample (currently 0 of 300) to give entity-level, not only product/version-link, measures; include `SEC_AFFECTS`, `SEC_CAUSES` where the AI reader found 27 and 43 relations that the extractor never produced.
- Report recall per relation; the 15.6 percent figure (28 percent for HAS_VERSION) deserves a place in the thesis next to the counts.
- Report graph distributions (median, quantiles, per-CVE coverage of each relation) alongside means; exclude or flag multi-CVE and near-duplicate posts.
- Update or retire the stale statements in `02_TPG_COMPLETE_GUIDE.md`, `03_SECURITY_TPG_REFERENCE.md` (co-occurrence edge rule, "perfect recall", TF-IDF topics, COREF/AMR as active capabilities).
- If graph-over-pooling value is to be argued, an extractor-quality-controlled ablation (adjudicated corrected edges versus original edges on the same cases) is stated by the project itself not to exist.
