# Report 04: the neural networks that consume the TPG, and the evidence on which graph features matter

Scope: read-only analysis. All numbers below are quoted from saved files (paths given) or derived by hand from code and cross-checked against saved parameter counts. No project script was run. An attempt to instantiate the model in memory segfaulted on import (final_comparison_v1 pulls heavy dependencies), so parameter counts rely on the counts SAVED in fit_contract.json, which my hand decomposition reproduces exactly (49,921 / 28,705 / 4,033).

Short names: CT = combined_training; FC01 = final_comparison_v1; D = description, M = prose social posts, G/N = GitHub / non-GitHub webpage summaries (U = G+N); "high" = Day-60 EPSS >= 0.1. Paths are relative to `EPSS_TPG` unless absolute.

---------------------------------------------------------------------
## 1. Architecture of the graph model and the pooled control (FC01 / CT02 / ET02 family)

Code of record: `02_prediction/01_package/epss/combined_training_v1/model.py` (`TypedEdgeLayer`, `CombinedRegressor`), `combined_training_v2/pooled.py` (`Regressor`, a thin subclass that replaces the pooled encoder by a precomputed vector), `final_comparison_v1/model.py` (fixed settings), parent layer `edge_aware_layers.py:43-89` (`EdgeTypeGNNLayer`). The same classes are re-used for the catalogue classifier (`catalogue_training_v1/model.py:8-19`, just exposes the logit and uses BCE) and ET02 (`epss_threshold_graph_v1.py`, imports the same `Classifier`).

### 1.1 Fixed hyper-parameters (final_comparison_v1/model.py:21-26)
hidden 32; layers 2; readout `mean`; edge_chunk_size 8192; CPU, 4 threads; MSE on raw score; AdamW lr 1e-3, weight decay 1e-4; batch 8 CVEs (gradient accumulation per CVE, fitting.py:132-157); up to 100 epochs, patience 15, checkpoint chosen on validation RMSE (earliest best). Seeds 17, 29, 43, 59, 71. Dropout = 0 everywhere in this family (TypedEdgeLayer calls the parent with `dropout=0.` at model.py:15; no dropout elsewhere). Deterministic algorithms are forced (model.py:274 in final_comparison_v1). The no-dropout choice is deliberate (determinism contract; stated in `02_prediction/05_studies/05_tpg_revision/README.md` Sec. 4).

### 1.2 Dimensions (from saved contract `05_results/08_fresh_studies/27_final_comparison_v1/01_reddit/runs/run1/fits/fold_1/tpg_D/seed_17/fit_contract.json`)
- node types 13: DOCUMENT 0, PARAGRAPH 1, SENTENCE 2, TOKEN 3, ENTITY 4, PREDICATE 5, ARGUMENT 6, CONCEPT 7, NOUN_PHRASE 8, VERB_PHRASE 9, CLAUSE 10, MENTION 11, TOPIC 12.
- edge types 23: DEP 0, NEXT_TOKEN 1, NEXT_SENT 2, NEXT_PARA 3, COREF 4, SRL_ARG 5, AMR_EDGE 6, RST_RELATION 7, DISCOURSE 8, CONTAINS 9, BELONGS_TO 10, ENTITY_REL 11, SIMILARITY 12, and 10 security relations SEC_AFFECTS 13, SEC_HAS_VERSION 14, SEC_LOCATED_IN 15, SEC_CLASSIFIED_AS 16, SEC_EXPLOITED_BY 17, SEC_CAUSES 18, SEC_MITIGATED_BY 19, SEC_USES_FUNCTION 20, SEC_THREATENS 21, SEC_HAS_SEVERITY 22.
- entity subtype vocabulary 32 (NOT_ENTITY 0, MISSING 1, UNKNOWN 2, CVE_ID, CWE_ID, SOFTWARE, VERSION, ... SEVERITY 31, plus spaCy NER labels).
- node feature dimension 783 = 13 (node-type one-hot) + 768 (frozen SecureBERT2.0-base contextual embedding, float32, not trained) + 1 (`embedding_mask`, 1 if the node has a stored embedding) + 1 (`target_cve`, 1 if the node is an ENTITY CVE_ID equal to this record's CVE). Built in `01_tpg/10_extensions/tpg_combined_v1/embeddings.py:95-100` (`model_inputs`) and `tpg_combined_v2/embeddings.py:82-87` (appends `target_cve`); contract formula `combined_training_v1/data.py:53` (`len(node)+768+2`).
- edge property dimension 88 (`tpg_combined_v2/graphs.py:10-12,183-185`): [0,64) hashed base labels from the v1 tensor export; [64,72) eight flags (topic_relevance, continuation, cross_sentence, concatenation_boundary, anchor_target, anchor_other, preposition_argument, reserved(always False)); [72,88) a signed 16-bucket hash of the preposition lemma. The schema itself records `open_vocabulary_hash_collisions_possible: true`.
- structured features 53 (CVSS v3 categorical one-hots incl. MISSING/UNKNOWN levels, CVSS score standardized + observed flag, log1p URL counts standardized + observed flags, github_url_present; whitelist in `data.py:43-50` guards against leakage); source mask 4 (order D,M,G,N); in FC01 only D and M are ever on (store.py:44-46).

### 1.3 TPG model (representation `tpg`), module by module

| Module | Definition (file:line) | Shape / params |
|---|---|---|
| Node input projection `node_project` | Linear(783,32) -> LayerNorm(32) -> GELU (model.py:52) | 783*32+32 + 64 = 25,152 |
| Entity subtype projection `subtype_project` | Linear(32,32, bias=False) on a one-hot of the subtype with NOT_ENTITY zeroed out (model.py:53, 72-74); added to node_project output | 1,024 |
| Layer l=1,2 `TypedEdgeLayer` (model.py:12-35) | see below | 9,856 each = 19,712 |
|   relation embedding `edge_embed` | nn.Embedding(23,32) (parent, edge_aware_layers.py:57) | 736 |
|   edge-property projection `edge_semantics` | Linear(88,32,bias=False) (re-declared model.py:16 over the parent's 64-wide one) | 2,816 |
|   relation vector | r_e = edge_embed[type_e] + edge_semantics(props_e) (model.py:20) | additive, per edge |
|   message `msg_mlp` | m_e = Linear(96,32) -> GELU -> Dropout(0) -> Linear(32,32) applied to concat[h_dst, h_src, r_e]; (x_i = h[ends[1]] (destination), x_j = h[ends[0]] (source), model.py:21 / parent :85-86) | 3,104 + 1,056 |
|   aggregation | SUM of messages into the destination node by `index_add`, in chunks of 8192 edges with activation checkpointing in training (model.py:28-34). No mean/degree normalisation, no attention. Only the stored (forward) direction: no reverse edges are added (documented in register "Original directed edges are retained; no undocumented reverse edges are added") | none |
|   update `update_mlp` | u = Linear(64,32) -> GELU on concat[h, aggr] (parent :67-70, :88-89) | 2,080 |
|   residual + norm | h' = LayerNorm(h + u) (model.py:35) | 64 |
| Readout | `mean` over ALL nodes of the final h (model.py:76), including the DOCUMENT/PARAGRAPH/SENTENCE/TOPIC nodes; alternative `type_balanced` (model.py:77-78) exists but FC01 fixes `mean` | 32 |
| Structured branch `structured` | Linear(53,32) -> LayerNorm -> GELU (model.py:49) | 53*32+32+64 = 1,792 |
| Fusion + head | concat[text(32), structured(32), source_mask(4)] = 68 -> Linear(68,32) -> GELU -> Linear(32,1) -> sigmoid (model.py:50,87) | 2,208 + 33 = 2,241 |
| If a CVE has no graph (mask all zero) | text vector = zeros(32) (model.py:86); graph presence is enforced to equal mask.any() | -- |

Total trainable = 25,152 + 1,024 + 19,712 + 1,792 + 2,241 = **49,921** (matches `architecture.parameter_count` in fit_contract.json). Same count for tpg_D and tpg_DM (the view changes only the input graph and mask values).

Output is sigmoid in (0,1) trained with MSE on raw EPSS (objective 'mse'); the saved assessment predictions are that sigmoid.

Receptive field: 2 message-passing layers over directed edges, so each node sees at most 2 hops of in-neighbours; with graphs of 10^2 - 10^5 nodes (Sec. 4) most nodes never see anything beyond their local sentence/dependency neighbourhood. Global context only arises from the DOCUMENT/CONTAINS/BELONGS_TO/NEXT_* edges and the final mean.

### 1.4 Pooled control (representation `pooled`)
`combined_training_v1/model.py:56-57,66-70`; precomputation `combined_training_v2/pooled.py:107-112,171-179`.
- Input: exact arithmetic mean of the frozen 768-d embeddings of nodes with `token_mask & embedding_mask` (TOKEN nodes that have an embedding) -- computed once per graph and cached (`reduce_graph`, pooled.py:107-112; cache named `frozen_token_means_v1`).
- `text_project`: Linear(768,32) -> LayerNorm -> GELU = 24,672 params. No GNN layers, no subtype projection, no edge parameters.
- Same structured branch (1,792) and same head (2,241); same source mask. Total = 24,672 + 1,792 + 2,241 = **28,705** (matches saved). Initialisation order is arranged so that common modules get identical weights per seed (comment model.py:48).
- If there are no embedded tokens: zero vector (model.py:68, pooled.py:175-176).
- Structured-only reference: 53->32 branch + head, 4,033 params; text vector fixed to zeros, mask zeros.
- Parameter ratio TPG : pooled : structured = 49,921 : 28,705 : 4,033. About 21,200 extra parameters in the TPG arm (25,152-24,672 = 480 in input projection, 1,024 subtype, 19,712 GNN).

### 1.5 What the pooled control removes (and what it does NOT remove)
Removed relative to the TPG arm:
1. All edges: edge existence, 23 relation types, 88 edge-property channels (incl. `anchor_target/anchor_other`, preposition hash, cross-sentence and concatenation-boundary flags), the SEC_* relations. 
2. All non-TOKEN nodes: ENTITY, PREDICATE, ARGUMENT, CONCEPT, NOUN_PHRASE, VERB_PHRASE, CLAUSE, MENTION, TOPIC, SENTENCE, PARAGRAPH, DOCUMENT vectors (the embedding column of those nodes is never read by the pooled path because the mean uses only `token_mask`).
3. The 13-d node-type one-hot, the `embedding_mask` and `target_cve` flags, and the 32-d entity subtype channel (entity type labels).
4. Any nonlinearity between token vectors (pooled = a mean then one projection; TPG = per-node projection+GELU, two MP rounds, then mean).
5. Node-level weighting: the pooled mean is over TOKEN nodes only; the TPG mean is over all nodes, so non-token structure nodes change the weights of tokens.
Retained: the same frozen SecureBERT contextual token embeddings (computed on the combined original text in 1024-subword windows), the same structured features, the same source mask, the same head, optimiser, seeds and data.
Consequence: a pooled-vs-TPG difference bundles (a) message passing, (b) extra node types/subtypes/edge features, and (c) different readout population (all nodes vs TOKEN nodes). It does not isolate edges: there is no edge-free TPG arm in FC01/CT02/ET02. The CT02 review states this explicitly ("There is no separate normal-text frontend or trained edge-free ablation in this run", `05_results/08_fresh_studies/08_combined_training_v2/02_previous_multisource/01_securebert2/mae_fast_v1/full_review_v1/REPORT.txt` Sec. 2). Edge-free models exist only in two other places (Sec. 5.8 VK06 and the forecasting `tpg_no_edges_epss`).

---------------------------------------------------------------------
## 2. How each node and edge feature enters the computation

| Feature | Where it enters | Read by |
|---|---|---|
| Frozen 768-d contextual token/phrase embedding (SecureBERT2.0-base, windows of 1024 subwords, v2 union of phrase member subwords) | columns 13..780 of x; goes through node_project | TPG: every node that has an embedding; pooled: TOKEN nodes only |
| Node type (13) | one-hot in x (cols 0..12), through node_project (a linear mix, so it only shifts the pre-activation); the type is also used for the type-balanced readout (not used in FC01) | TPG only |
| embedding_mask (1) / target_cve (1) | last two columns of x | TPG only (pooled slices them away, model.py:70) |
| Entity subtype (32, NOT_ENTITY zeroed) | `subtype_project(one_hot)` added to the node projection (model.py:72-74) | TPG only |
| Edge relation type (23) | `edge_embed` lookup added to the edge-property projection; then concatenated into the message MLP (model.py:20-21). Types are USED in this model | TPG only. A single shared message/update MLP for all types: there is no per-relation weight matrix, no relation-specific aggregation |
| Edge properties (88) | `edge_semantics` linear -> added to relation embedding | TPG only |
| Edge direction | message flows src -> dst only; the graph is stored directed with no reverse edges | |
| Structured vector (53) | separate branch, concatenated with the text vector only at the head (late fusion), NOT injected into the graph | all models |
| Source mask (4) | concatenated to the head input | all models |
| Which source a node comes from (D/M/G/N) | NOT an explicit node or edge feature in the combined model. It is carried implicitly only via the contextual embedding and `concatenation_boundary`/`source_text_type` edge flags (the latter is stored in EXTRA; only the boolean `concatenation_boundary` and `cross_sentence` enter the 88-vector). `document_index` is dropped by the loader (CT02 note: "The current training loader drops document_index") |

Chunking: in the older VulnCheck/primary models each long document is split into chunks (graph per chunk) and pooled chunk -> document -> source (`primary_study/model.py:13-21`, `vulncheck_study/graph_model_v1.py:51`). The combined-text (CT/FC01) model instead builds ONE graph over the concatenation of D(+M) and reads all of it together (the DOCUMENT node of each part is merged into a single global root).

---------------------------------------------------------------------
## 3. Legacy and alternative designs

| Design | Where | Key choices | Used by |
|---|---|---|---|
| Combined typed-edge MPNN (current) | `combined_training_v1/model.py` | above | CT01/CT02 (MAE/MSE fast), CC03 catalogue classifier, ET02, FC01 (the paper-revision main comparison) |
| EdgeTypeGNNLayer (core) | `edge_aware_layers.py:43-89` | learned relation embedding + 64-d property projection, 3-way concat message MLP, residual+LayerNorm, add aggregation; dropout 0.2 default (0 in all combined/VK/PS runs) | all models above |
| SourceEncoder (PS/VK, older) | `consolidated/models.py:9-32` | Linear(node_dim,32)+GELU (no LayerNorm), 2 x EdgeTypeGNNLayer(dropout 0), `global_mean_pool` over all nodes; pooled control uses TOKEN nodes through its own Linear(768,32)+GELU (`text_project`); node_dim = types+768+1 (no target_cve, no subtype in the original) | VK04 (`vulncheck_study/graph_model_v1.py`), PS02 primary study (hidden 16, 1 layer), TRV01-05 |
| Source attention fusion `SnapshotRegressor` ("PS05" lineage) | `consolidated/models.py:35-59` | 4 source vectors (D,M,G,N) + learned source-ID embedding; additive-attention scorer (Linear-Tanh-Linear) with masked softmax; weighted text vector; fused with 32-d tabular branch and source mask; sigmoid output. Chunk -> document -> source mean pooling beforehand (`primary_study/model.py:60-71`) | primary_study (PS02: hidden 16, layers 1), reddit_primary; the PS05 frozen final test protocol (`05_studies/03_shared_evaluation`) |
| TRV04 two-source wrapper (D vs DG) | `tpg_revision/dg_model_v1.py:43-67` | adds `source_attention` (Linear-Tanh-Linear) and a 2-element `source_bias`; D-only rows bypass attention (exactly preserves D predictions); G attention weight 0.155-0.298 (pooled) / 0.399-0.424 (TPG) when present | TRV04 only |
| Type-balanced readout | `tpg_revision/model_v1.py:7-21`; also `combined_training_v1/model.py:77-78` | mean within each present node type, then mean across present types; same parameters | TRV01, TRV02/03/05 (VulnCheck classification). Never used in a regression run in the saved record |
| Entity-subtype channel v5/v6 | `tpg_revision/subtypes_v5.py` (31-name list, zero-initialised Linear(31,32)); v6 in `subtypes_v6.py` | adds subtype projection to node features | TRV02, TRV03, TRV05; promoted into the combined model (32-name vocabulary incl. SEVERITY) |
| Merged vs per-source pooled readout | `combined_readout_v1/model.py` | pooled only (no GNN): merged = one 768->32; source = two 768->16 projections for D and M token means; both 28,705 params | CT03 (`09_source_readout_v1`) |
| `MultiViewEPSSClassifier` / `EdgeTypeEPSSClassifier` / `RGATEPSSClassifier` | `edge_aware_layers.py:94-572` | multiview: 4 edge groups (syntactic, sequential, semantic, discourse) each with GatedGraphConv (4 layers), edge weights 2*sigmoid(rel+prop), node-conditioned attention fusion; hidden 128, mean+max pool, MLP 128->64->1; RGAT: relation-specific GATv2 | Legacy first-generation hybrid classifiers (`gnn_model.py`, `run_pipeline.py`, `train.py`, `infer.py`, `test_only.py`). Not used by any current saved study I could find (grep: only gnn_model.py/edge_aware_layers.py reference them) |
| `gnn_model.py` EPSSGraphClassifier / HybridEPSSClassifier / TwoViewEPSSClassifier | `gnn_model.py:36-311` | GCN/GAT/SAGE with BatchNorm, hidden 128, mean+max pool, 3-layer MLP, dropout 0.3; Hybrid adds a BatchNorm tabular encoder (64) fused late | Legacy soft-label EPSS classifier path (train.py BCE with soft_pos_threshold 0.1) |
| Forecasting `TPGRegressor` | `forecast_tpg.py:44-83` | modes epss_only, text_epss, tpg_only, tpg_epss, tpg_no_edges_epss; GRU(5->16) over days 0-30; node_project Linear+GELU; 2 x EdgeTypeGNNLayer (dropout 0.1, 64-d edge features, no LayerNorm in node_project); sigmoid head; `tpg_no_edges_epss` = same nodes/layers/pooling with an EMPTY edge list | Day-30 -> Day-60 forecasting (R01/R03 family, `05_results/.../epss_day30_to_day60`, results in register ~8230-8330 and R03) |
| COREF edge ablation (graph-level, no learning) | `01_tpg/10_extensions/tpg_coreference_ablation_v1.py` | removes COREF edges only (no_coref / repeated_only / all_coref); coreference-derived nodes and properties stay | DQ15/DQ16/R02/R03 forecasting studies |
| `security_edges_stats.py` | `02_prediction/01_package/epss/security_edges_stats.py` | NOT a model: counts SEC_* edge firing on the rule-only SecurityPipeline (explicitly "not measurements of hybrid training graphs") | descriptive statistic only |

---------------------------------------------------------------------
## 4. Compute and memory characteristics (from code and saved execution profiles)

Graph sizes (`05_results/08_fresh_studies/05_graph_quality_v1/review/REPORT.txt`): 52,276 original graph objects in total, 59,642,233 nodes, 197,491,220 edges (mean about 1,140 nodes and 3,780 edges per object, extremely skewed). Examples: Reddit smallest 8 nodes, median 90 nodes (289 characters), largest 37,591 nodes / 120,530 edges (CVE-2024-38206: description 156 characters, 26 tokens, plus nine posts of ~15,000 characters each = ~2,700 tokens each, with near-duplicates). Older collection median 238 nodes, largest 155,464 nodes / 480,654 edges (CVE-2022-0811: description 63 tokens, one post of 85,871 tokens). Every graph is one weakly connected component.
Dense payload estimate for all embeddings: 170.6 GiB float32 + 64.7 GiB edge features (same report, Sec. 6; calculated, not files).

Memory per fit (FC01 run1, fold 1, seed 17; `.../runs/run1/fits/fold_1/<model>/seed_17/execution_profile.json`; 5,300 fitting + 2,680 assessment CVEs):
- tpg_D: 7,980 graph loads; peak resident tensor bytes 2,217,735,552 (2.2 GB) during optimisation, 1.08 GB for assessment; peak process RSS 3.66 GB; preload 19.1 s + 10.3 s.
- tpg_DM: peak resident tensor 4.10 GB; peak RSS 6.94 GB (graphs are 1.85x bigger with posts).
- pooled_D / pooled_DM: no graph loads; resident tensors 17.5 MB; RSS 1.3 GB (D) / 3.7 GB (DM, process overhead).
- Budget declared 32 GiB (`ResidentStore`, no eviction; all graphs of a fit are preloaded; `store.py:117-178`). Earlier `GraphStore` (CT01/CT02) used an LRU cache (1 GiB, later 8 GiB default); with DM/DMU graphs the cache was never hit.
Time per epoch (fold 1, seed 17): tpg_D about 15.4-17 s; tpg_DM about 18.1-18.7 s; pooled_D about 2.3 s; structured about 1.65 s. Total for the fit: tpg_D 32 epochs = 537 s; tpg_DM 26 epochs = 484 s; pooled_D 27 epochs = 61 s; pooled_DM 71 s. So the graph arm costs about 8x the pooled arm per fit after caching.
CT02 older-collection MAE run (`.../08_combined_training_v2/02_previous_multisource/01_securebert2/mae_fast_v1/full_review_v1/runtime_profiles.csv`): DM/DMU TPG fits took about 405-467 s per epoch with zero cache hits and 79-80 % of the epoch spent loading (hashing, decoding, tensor construction), sessions up to 13,992 s; pooled fits 25-60 s per session, zero graph loads; DU-TPG about 22 s per epoch. This motivated the FC01 all-in-RAM store and `combined_training_v2/pooled.py` (frozen token means computed once).
Loading path: `GraphStore.load` hash-checks receipts, decodes compact tensors, validates vocabularies/shapes each time (`combined_training_v1/data.py:179-200`). Per-graph resident size estimate in code: n*(4*783+18)+e*(24+4*88) bytes (store.py `_estimate`). Training uses per-CVE backward with accumulation (batch 8 = 8 sequential graph forward/backward passes), edge chunking 8192 with checkpointing, so memory is bounded per graph but there is no batched GPU path (CPU only; GPU parity not claimed).
Storage inventory (`05_results/08_fresh_studies/06_storage_and_compact_cache_v1/storage/storage_inventory.json`): checkout allocates 14.6 GB unique; `01_tpg` 4.5 GB; `01_tpg/05_workspace/02_previous_multisource` 3.3 GB; `.../01_reddit` 1.08 GB (compact float32 cache); checkpoints are tiny (older run: 4.34 MiB for the whole MAE study).

---------------------------------------------------------------------
## 5. Empirical record: graph vs pooled, and graph-feature ablations (saved results)

General caveat repeated by every report: development evidence, repeated validation inspection, retrospective (current-text) inputs, intervals conditional on saved fits (not training-population or multiple-comparison corrected unless stated). The prediction targets are scores: only 62 of 8,053 (0.77 %) FC01 Run-1 assessment CVEs, 9 of 972 Reddit validation CVEs and 30 of 3,977 test CVEs are "high" (>= 0.1).

### 5.1 FC01 Run 1 (3 chronological within-version folds, 5 seeds, 8,053 assessment CVEs; Reddit)
Source: `05_results/08_fresh_studies/27_final_comparison_v1/01_reddit/runs/run1/report/{REPORT.txt,intervals.csv,findings.json}`; review `05_results/08_fresh_studies/30_fc01_run1_review_v1/review/REPORT.txt`. Parameters: structured 4,033; pooled 28,705; TPG 49,921.

| Model | RMSE | MAE | Spearman | AP(high) | AUROC(high) | top-100 hits |
|---|---:|---:|---:|---:|---:|---:|
| structured | 0.035757 | 0.009082 | 0.179 | 0.0883 | 0.880 | 12.4 |
| pooled_D | 0.035666 | 0.008461 | 0.236 | 0.1228 | 0.886 | 14.4 |
| tpg_D | 0.036362 | 0.008829 | 0.268 | 0.1036 | 0.872 | 12.8 |
| pooled_DM | 0.035279 | 0.008870 | 0.201 | 0.1065 | 0.896 | 14.6 |
| tpg_DM | 0.035244 | 0.008438 | 0.231 | 0.1164 | 0.894 | 16.2 |
| training_mean | 0.037002 | 0.013175 | -- | 0.0087 | 0.533 | 0 |
| training_median | 0.036641 | 0.004611 | 0.032 | 0.0087 | 0.552 | 0 |

Primary paired RMSE contrasts (negative favours candidate; group+seed bootstrap, 20,000 resamples, seed 6029; nominal 95 % / family-adjusted 99.17 %, six contrasts):
- tpg_D - pooled_D: +0.000697, nominal [-0.000290, +0.002182], family [-0.000647, +0.003106]. Graph worse in point estimate (all 3 folds, 4/5 seeds); inconclusive.
- tpg_DM - pooled_DM: -0.0000347, nominal [-0.000453, +0.000425], family [-0.000619, +0.000636]. Inconclusive (effectively zero; favourable in 2/5 seeds; graph better in fold 2, worse in folds 1 and 3; pooled DM lower RMSE on the 834 post-bearing CVEs).
- Both pooled and graph vs structured: all intervals contain zero (pooled_DM - structured -0.000478 [-0.001559, +0.000461]; tpg_DM - structured -0.000513 [-0.001571, +0.000529]).
Verdict: no graph benefit established; text (D or DM) vs structured also not established. Graph does best on some ranking metrics (top-100 hits 16.2 for tpg_DM, Spearman 0.268 for tpg_D) but pooled_D has the best AP, so "no model dominates".
Training behaviour: tpg_D fold 1 seed 17 best epoch 17 of 32, final train MSE 0.00045 vs validation MSE 0.00088 (overfit gap; `fits/fold_1/tpg_D/seed_17/history.json`); pooled_D best epoch 12 of 27.

### 5.2 FC01 Run 2 (official development: train 24,213 / validation 972; 25 fits)
`.../runs/run2/report/{REPORT.txt,intervals.csv}`: RMSE structured 0.06414, pooled_D 0.06294, tpg_D 0.06415, pooled_DM 0.06252, tpg_DM 0.06289, median 0.06281, mean 0.06455. Contrasts (group+seed, nominal): tpg_D - pooled_D +0.00121 [-0.00696, +0.00809]; tpg_DM - pooled_DM +0.00037 [-0.00741, +0.00528]. Only 9 high CVEs. Inconclusive.

### 5.3 FC01 official test (3,977 CVEs, 3,707 evidence groups, 30 high CVEs; Run-2 fits)
`.../01_reddit/test_report/{REPORT.txt,intervals.csv,cross_run_decisions.json}`; summary `05_results/09_catalogue_classification/23_final_release_v1/final_summary.json`.

| Model | RMSE | MAE | Spearman | AP(high) |
|---|---:|---:|---:|---:|
| structured | 0.042268 | 0.022641 | 0.080 | 0.0117 |
| pooled_D | 0.038940 | 0.015650 | 0.143 | 0.0124 |
| tpg_D | 0.038237 | 0.014350 | 0.104 | 0.0210 |
| pooled_DM | 0.044473 | 0.024062 | 0.125 | 0.0276 |
| tpg_DM | 0.042044 | 0.020977 | 0.128 | 0.0144 |
| training_mean | 0.040048 | 0.022454 | -- | 0.0075 |
| training_median | 0.036596 | 0.010777 | -- | 0.0075 |

Graph minus pooling RMSE: D -0.000702 (nominal [-0.001491, +0.000116]; family-adjusted [-0.001766, +0.000465]); DM -0.002429 (nominal [-0.006359, +0.000437]; family [-0.008122, +0.001117]). Direction favours graph in both, every interval includes zero. pooled_D - structured -0.003329 and tpg_D - structured -0.004031 are the only two contrasts that exclude zero (nominal and family-adjusted), but the training MEDIAN (0.036596) beats every learned model on RMSE and MAE. `cross_run_decisions.json`: for all six contrasts "improvement_not_established_by_frozen_rule"; `further_training_allowed: false`; no contrast was supported in both runs.
Interpretation: on the test the graph is nominally better than pooling (3977 CVEs, 30 positives), but not statistically and not consistently across runs (Run 1 D: worse; Run 1 DM: tie; Run 2 dev: tie/worse; test: slightly better).

### 5.4 CT02 (older collection, validation 1,104 CVEs, MAE objective, 3 seeds, 39 neural fits + 3 controls)
`05_results/08_fresh_studies/08_combined_training_v2/02_previous_multisource/01_securebert2/mae_fast_v1/full_review_v1/REPORT.txt`, `ranking_fusion_review_v1/`. Only this cell is complete: Reddit CT02 and the MSE runs exist only as smoke. TPG minus pooled MAE (negative favours TPG; unadjusted 1,000 CVE resamples, seed 6029):

| View | Diff | 95 % interval | Verdict |
|---|---:|---|---|
| D | +0.000402 | [-0.000161, +0.001166] | inconclusive (pooled nominally better) |
| M | -0.000054 | [-0.000171, +0.000088] | inconclusive |
| U | -0.000253 | [-0.000445, -0.000098] | graph helps nominally, but U-TPG is still worse than the median baseline (MAE 0.02367 vs 0.02360) |
| DM | -0.000211 | [-0.001005, +0.000429] | inconclusive |
| DU | +0.000225 | [+0.000167, +0.000282] | pooled better (excludes zero, unadjusted) |
| DMU | +0.000071 | [-0.000172, +0.000297] | inconclusive |

Lowest MAE: pooled/D 0.022424 (5.0 % below the median 0.023604); its paired difference to the median -0.001179 [-0.003522, +0.000379] includes zero, and 4 CVEs (esp. CVE-2025-0108: 67 %) explain the whole gain (without them it is worse than the median by 0.00052). Ranking of 50 high CVEs (AUROC / AP / top-50 hits, pooled vs TPG): D 0.716/0.201/11.3 vs 0.721/0.182/12.0; M 0.816/0.188/10.3 vs 0.832/0.174/9.3; DM 0.741/0.126/7.7 vs 0.800/0.207/12.3 (graph better); DMU 0.731/0.159/11.7 vs 0.678/0.120/7.3 (pooled better). Mixed.
Earlier PS02 (hidden 16, 1 layer; `05_studies/01_primary_tpg/06_CORE_RESULTS.md`): description TPG - pooled MAE +0.000204 [-0.000170, +0.000599]; all-source TPG - pooled (structured on) -0.000083 [-0.000945, +0.000627]; all intervals include zero.

### 5.5 ET02 graph ablation (EPSS >= 0.1 classification; 6 text views; validation only; 3 seeds)
Design: `02_prediction/05_studies/09_epss_threshold/02_GRAPH_ABLATION.md`; results `05_results/10_epss_threshold/02_graph_ablation_v1/{reddit,previous}/full/report/validation_summary.csv`. Context: ET01 closed STOP_NO_TPG (`02_prediction/EXPERIMENT_REGISTER.md:3-12`: direct classifier found 31 of 62 positives in 403 reviews vs 33 for regression rankings; no paired lower bound above 0). ET02 is an "exploratory exception requested after ET01 closed". Reddit validation has only 9 positives (one hit = 1/9 recall); validation is also used for checkpoint selection (earliest best AP), so these are not independent test numbers; there are no confidence intervals, only seed means. ET02 has NO matched edge-free arm and no per-edge-type ablation; the only graph comparison is pooled vs TPG per view.

Average precision, mean of 3 seeds (pooled / tpg):
| View | Reddit (9 pos / 972) | Previous (50 pos / 1,104) |
|---|---|---|
| D | 0.069 / 0.027 | 0.214 / 0.205 |
| DM | 0.154 / 0.110 | 0.309 / 0.300 |
| DMU | 0.154 / 0.070 | 0.324 / 0.306 |
| DU | 0.053 / 0.041 | 0.201 / 0.215 |
| M | 0.382 / 0.252 | 0.330 / 0.319 |
| U | 0.032 / 0.032 | 0.218 / 0.194 |
| structured S | 0.033 | 0.152 |
| training prevalence | 0.0093 | 0.0453 |
Graph below pooled on AP in 6/6 views on Reddit (U is a near tie, 0.0319 vs 0.0320) and 5/6 on previous (DU is the exception); ROC-AUC mixed (Reddit D tpg 0.700 vs 0.674; DMU tpg 0.827 vs 0.838). Verdict: graph did not help (at best equal, usually lower AP) and Reddit numbers are noise-dominated (9 positives). On Reddit the views with U score validation CVEs with no U text at all.

Matched security-edge comparison (the closest existing evidence; it is catalogue classification, not EPSS >= 0.1): CC17/CC20, `05_results/09_catalogue_classification/17_matched_security_edges_v1/historical_fits_cc20_assessment/five_seeds/{previous,reddit}/aggregate.json`. Arms tpg_DM, tpg_DM_without_registered_SEC (registered SEC_* edges removed, everything else equal, retrained), pooled_DM; 5 seeds; target = VulnCheck snapshot membership; AP in the 5 % review budget population; support: previous 327 CVEs (22 listed, 153 with registered security edges, 387 edges removed), Reddit 3,624 CVEs (78 listed, 1,855 with SEC edges, 2,902 edges removed).
| Dataset | AP pooled_DM | AP tpg_DM | AP tpg_DM without SEC | (noSEC - SEC) [evidence-group 95 %] | (tpg - pooled) | (noSEC - pooled) |
|---|---:|---:|---:|---|---|---|
| Previous | 0.6369 | 0.5950 | 0.6097 | +0.0147 [-0.0063, +0.0370] | -0.0419 [-0.0816, +0.0047] | -0.0272 [-0.0585, +0.0122] |
| Reddit | 0.5052 | 0.5008 | 0.5058 | +0.0050 [-0.0172, +0.0294] | -0.0044 [-0.0556, +0.0445] | +0.0006 [-0.0511, +0.0528] |
Removing the security edges did not hurt and nominally helped AP in both collections; all intervals include zero (also family-adjusted). Verdict: SEC edges are not shown to help (inconclusive, leaning not helpful). Hits at 5 % budget are 10.6 / 10.6 / 10.8 (previous) and 56.8 / 54.4 / 55.4 (Reddit) for pooled/tpg/noSEC.

CC03 (catalogue target, full graph vs pooled; `05_results/09_catalogue_classification/05_training_v1/{reddit,previous}/full/assessment/REPORT.txt`): mean AP Reddit pooled_D 0.478, tpg_D 0.453, pooled_DM 0.505, tpg_DM 0.501; previous pooled_D 0.760, tpg_D 0.757, pooled_DM 0.793, tpg_DM 0.768. An EPSS-structured decision tree reached 0.505 (Reddit) and 0.813 (previous), i.e. at or above every text arm. Graph never above pooled in AP.

### 5.6 TRV01-TRV05 (readout, subtypes, regularisation, D vs DG, v6 repair). All are VulnCheck catalogue classification (2,870 train / 1,104 validation, 3 seeds, no test), NOT EPSS regression. Narrative: `02_prediction/05_studies/05_tpg_revision/README.md`; register `02_prediction/EXPERIMENT_REGISTER.md:921-1170`.
| Study | Change | Result | Verdict |
|---|---|---|---|
| TRV01 type-balanced readout (`06_results/02_type_readout_review_v1` per register; directory not present in the current `05_results` tree) | node mean -> type-balanced mean, same parameters | mean AP 0.299201 -> 0.283586; F1@0.5 0.296945 -> 0.287666; ROC-AUC 0.801006 -> 0.782389; AP better in seeds 17 and 43, seed 29 much worse; ROC-AUC, Brier, log loss worse in all seeds | hurt (not promoted) |
| TRV02 v5: explicit entity subtype channels + bounded corrections (4 variants) | subtypes on/off x readout | no variant exceeds v4 mean AP; v5 type-balanced mean F1 0.322898; no consistent ranking/probability gain | not helpful on AP; recall/F1 trade-off |
| TRV03 weight decay 1e-3, 1e-2 x 3 families | regularisation | mixed ranking; every stronger-decay condition worsens mean Brier | inconclusive / hurt calibration |
| TRV04 D vs DG (adds GitHub summary) with source-attention wrapper | add G | mean AP D -> DG: pooled 0.3015 -> 0.2721, v5 node-mean TPG 0.2966 -> 0.2794. On the 201 G-present CVEs graph AP 0.437 -> 0.486 (+0.0736, +0.0012, +0.0723 by seed; interval [-0.0353, +0.1203] includes zero; recall fell 0.451 -> 0.314); shuffling G lowers graph AP to 0.406 (content matters); masking G raises pooled AP | G did not help overall; graph-specific G gain inconclusive; graph DG beat pooled DG in 2/3 seeds |
| TRV05 v6 (removes 63 false version predicates, 106 exclusively owned arguments, 449 edges in 44 CVEs, restores 91 SEVERITY channels) | frontend repair, 9 matched fits vs v5 | AP v5 -> v6: node mean 0.2966 -> 0.2910; subtypes+node mean 0.2863 -> 0.2980; subtypes+type-balanced 0.2814 -> 0.2927; paired 95 % AP intervals [-0.0297, 0.0191], [-0.0199, 0.0391], [-0.0134, 0.0311] all include zero; Brier worsens in all three (subtype families' Brier intervals [0.0090, 0.0213], [0.0081, 0.0173] exclude zero, i.e. worse). Gains are in the 1,049 unchanged CVEs (+0.013/+0.012), not in the 16 repaired graphs (-0.087/-0.074) | inconclusive (ranking) and hurt (Brier); repairs themselves do not drive the change |
The series was closed by the researcher: the description-only variants "clustered near 0.30 validation AP" (README: "a practical stopping point ... not a proof of an information ceiling"). The type-balanced readout never changed the picture. Subtype features: AP up but Brier worse and CIs include 0.

### 5.7 CT03 source readout (pooled text only, no GNN) -- relevant to the dilution weakness
`02_prediction/05_studies/07_combined_text_fresh/05_SOURCE_READOUT_RESULTS.md`: merged mean over the DM token embeddings vs separate D and M means (both 28,705 params), older collection, 3 seeds.
| Loss | Readout | MAE | RMSE | high AUROC | high AP | top-50 hits |
|---|---|---:|---:|---:|---:|---:|
| MAE | merged | 0.023380 | 0.111709 | 0.741 | 0.126 | 7.7 |
| MAE | per source | 0.022784 | 0.106652 | 0.839 | 0.248 | 14.3 |
| MSE | merged | 0.030861 | 0.103027 | 0.793 | 0.223 | 15.7 |
| MSE | per source | 0.026671 | 0.098145 | 0.812 | 0.266 | 14.0 |
Primary MSE contrast RMSE -0.004882 [-0.012340, +0.001730] includes zero; MAE-trained AUROC +0.098 [+0.058, +0.142] excludes zero; a 200-seed precision audit tempers the primary claim. Verdict: separating the description from long posts helps ranking (nominally) -- suggestive evidence of dilution by merged mean readout, but not established for score error. This was NOT tested with a graph readout (document_index would have to be retained; register: "The current training loader drops document_index").

### 5.8 Edge-free and coreference ablations (the only trained edge removals in the repository)
(a) VK06 matched edge-free training (VulnCheck classification, older validation 1,104 CVEs, 74 listed; `02_prediction/05_studies/04_vulncheck_snapshot/10_EDGE_FREE_RESULTS.md`, `05_results/05_vulncheck_study/12_edge_free_results_review_v1/` per doc): mean AP pooled 0.3015; original TPG 0.2992; same graph encoder trained with zero edges 0.2873 (302,654 training nodes kept, 926,672 edges removed); ROC-AUC 0.7909 / 0.8010 / 0.7838. Per-seed edge-free minus TPG AP +0.0083, -0.0463, +0.0024; TPG ROC-AUC higher in all three seeds. The doc concludes: some evidence of an edge benefit (ROC-AUC), not a stable AP advantage, no CI, and "this result cannot attribute a benefit specifically to security edges"; TPG still does not consistently beat pooled text. Inconclusive. VK05 (inference-time edge removal) and VK06 need not agree.
(b) Forecasting Day-30 -> Day-60 with EPSS history, 197 validation CVEs, 3 seeds (`02_prediction/EXPERIMENT_REGISTER.md` ~8230-8330 and R03 at 6222-6330): TPG+EPSS vs TPG without graph messages + EPSS (same nodes/layers/pooling, empty edges): MAE 0.02351 vs 0.02412 (edges 2.5 % lower, better in seeds 29, 43; worse in seed 17); all 15 neural fits are worse than persistence (MAE 0.00910); TPG-only predictions never exceed 0.0329 while scores reach 0.954; TPG fusion worse than the EPSS-only GRU on average (0.0235 vs 0.0190). Verdict: edges: inconclusive; graph: hurt relative to simple baselines. Only 105/1,023 training and 11/197 validation CVEs have any SEC_* edge (122 SEC edges in a 48-CVE smoke subset: 97 SEC_HAS_VERSION, 24 SEC_CAUSES, 1 SEC_HAS_SEVERITY).
(c) Coreference edge ablation (R03, same data, `.../EXPERIMENT_REGISTER.md:6222-6330`; review `05_results/02_evaluation/epss_day30_to_day60/coreference_training_development_v1_review/analysis.txt`): MAE mean no_coref 0.03177 (seed SD 0.0003, outputs compressed to 0.005-0.023), repeated_only 0.02393, all_coref 0.02708, EPSS-only 0.01903, persistence 0.00910. Repeated-only beats no-COREF in seeds 17 and 43 but not 29; seed dependent; "No demonstrated TPG forecasting gain". Only 88/197 validation graphs have any COREF edge (27 have pronoun COREF). Inconclusive. DQ15 (56-CVE preflight): all_coref keeps 98 COREF edges of 17,166 (0.6 %), no_coref 0.
(d) There is no FC01/CT02-scale coreference, subtype, edge-property or per-edge-type ablation on the EPSS Day-60 regression task. The TPG model's subtype channel has no isolating ablation on that task either (TRV02/05 are on the catalogue task).

### 5.9 Summary table of "did it help?"
| Component / comparison | Task | Evidence | Verdict |
|---|---|---|---|
| Graph vs pooled, D | Day-60 regression, Reddit within-version dev | RMSE +0.00070 [-0.00029,+0.00218] | inconclusive (point: worse) |
| Graph vs pooled, DM | same | -0.000035 [-0.00045,+0.00043] | inconclusive (null) |
| Graph vs pooled, D / DM | Day-60, official test | -0.00070 / -0.00243 (family-adjusted [-0.0018,+0.0005] / [-0.0081,+0.0011]) | inconclusive, direction favours graph |
| Graph vs pooled | Day-60 MAE, older collection, six views | one favours graph (U), one pooled (DU), four null | inconclusive |
| Graph vs pooled | EPSS >= 0.1 (ET02) validation | AP lower in 11 of 12 comparisons; no intervals | not helpful; 9 positives on Reddit |
| Graph vs pooled | VulnCheck catalogue (CC03, VK04, VK10) | AP lower/equal; final test paired AP TPG-pooled [-0.080,+0.047] | not helpful |
| Security (SEC_) edges | VulnCheck, CC17/CC20 | removing them: AP +0.0147 [-0.0063,+0.0370] (previous), +0.0050 (Reddit) | not shown to help; inconclusive |
| All edges | VulnCheck VK06 | AP TPG-edge-free +0.012 mean (-0.046..+0.008 by seed); AUROC higher with edges in 3/3 seeds | weakly positive, inconclusive |
| All edges | Forecasting | -2.5 % MAE with edges (2/3 seeds) | inconclusive |
| COREF edges | Forecasting | seed dependent | inconclusive |
| Type-balanced readout | VulnCheck | AP -0.0156, AUROC -0.019 | hurt |
| Entity subtypes | VulnCheck | AP up, Brier worse, CIs include 0 | inconclusive |
| Per-source readout (pooled) | Day-60, older | AUROC +0.098 [+0.058,+0.142] (MAE); RMSE -0.0049 [-0.0123,+0.0017] (MSE) | suggestive help |
| Adding posts (M) | FC01 | tpg_DM vs tpg_D Run 1 RMSE 0.03524 vs 0.03636; Run 2 0.06289 vs 0.06415; test 0.04204 vs 0.03824 (worse) | inconsistent |
| Text vs structured only | FC01 test | pooled_D/tpg_D beat structured by 0.0033 / 0.0040 RMSE (intervals exclude 0) but not the training median | only supported text-vs-structured claim, still below a constant |

---------------------------------------------------------------------
## 6. Weaknesses of the model design for this task (and which are supported by saved evidence)

1. Mean readout dilutes short, informative text in long documents. The graph readout averages over all nodes (`model.py:76`), so a 26-token description plus nine 15,000-character posts (CVE-2024-38206: about 26 vs 24,000 tokens) is about 0.1 % of the vector; this holds for pooled means as well (TOKEN-only mean). The older collection has a 496,238-character post beside a 300-character description. Evidence: per-source readout of pooled vectors improved high-score AUROC by +0.098 (CT03), and DM is often worse than D (FC01 test: pooled_DM 0.0445 vs pooled_D 0.0389 RMSE). The type-balanced readout does not address this (it balances node types, not sources) and hurt in TRV01. Source/document identity is not available to the combined model's readout (`document_index` is dropped). The PS05 source-attention fusion handles this at source level but with 1 layer/hidden 16 and no combined graph.
2. Capacity and information bottleneck: 783 -> 32 projection of 768-d frozen embeddings (and 768 -> 32 in pooled) discards most of the encoder's information in one linear layer; two MP layers of width 32 reach only 2 hops; nothing lets the model attend to individual security-relevant nodes (no attention readout, no max pooling, no top-k). The 49,921-parameter TPG is trained on about 5,300 (Run 1) to 24,213 (Run 2) CVEs with 62-723 positives, with no dropout, and overfits (train MSE 0.00045 vs val 0.00088; best epoch 17 of 32; a very short useful training window of 5-18 epochs in TRV05).
3. Targets: the EPSS Day-60 distribution is extremely skewed (99.2 % below 0.1; 85 % of absolute error from the ~4.5 % high CVEs in the older set). MSE/MAE on a sigmoid output with near-constant predictions is a strong baseline (training median wins the FC01 test RMSE and MAE; D-pooled's MAE "gain" rests on 4 CVEs). Neither architecture has a classification-weighted loss, class balance, or a ranking loss in the regression arm; models mostly predict values near zero for high-EPSS CVEs (e.g. only 3-4 of 50 high CVEs predicted >= 0.1 in CT02).
4. Edge types are used, but weakly: one shared message MLP for all 23 relations; relation conditions the message only through an additive 32-d embedding and the 88-d property projection; no per-relation weights, attention, or relation-specific aggregation (RGAT and multiview variants exist but are not used in any current run). SUM aggregation without degree normalisation lets high-degree nodes (documents, sentences) dominate magnitudes before LayerNorm. Messages only follow stored direction (no reverse edges), so e.g. NEXT_TOKEN and DEP information flow one way. In the legacy `EdgeTypeGNNLayer`, `edge_type=None` silently becomes all zeros (edge_aware_layers.py:76-77) and the older `ViewEncoder` collapses relation+property into a scalar edge weight; these legacy paths would not use edge types meaningfully.
5. Edge-property features are crude: 64 hashed bits of base labels with documented collision possibility, a 16-bucket preposition hash, one reserved always-zero flag. `SEC_*` edges have no features beyond type and these hashes (polarity/modality/qualifier properties from the security pass are not in the 88-vector; the register says they are candidates, not verified facts).
6. SEC_* edges are sparse and low-precision: only 10.3 % of training and 5.6 % of validation CVEs in the forecasting cohort have any, on the description-only graphs. In the Reddit DM catalogue cohort 1,855/3,624 CVEs have registered SEC edges, yet removing them did not hurt. Entity subtypes: SEVERITY was mis-assigned UNKNOWN for 91 entities in v5 (fixed in v6; v6 audit also removed 63 false version predicates and 449 edges).
7. Late fusion keeps structured features (CVSS, reference counts) out of the graph; with a median graph of 90-238 nodes the structured branch plus a mean of tokens is hard to beat, and the "text vs structured" gain is the only supported one in FC01 test. The text arms also all receive the structured vector, so D means "description among text sources", not text-only.
8. Source provenance is not an explicit node/edge feature and the posts M are largely uninformative (many near-duplicate posts, bare-ID posts excluded); adding M gives inconsistent results (DM better in dev, worse on test RMSE). The four-source availability changes between train and validation (the "availability inversion" in TRV04; zero U on Reddit validation), which an attention-over-sources or mask-only design cannot resolve.
9. Pooled-vs-TPG confound: the TPG arm differs in more than edges (subtypes, node types, non-token nodes in the mean, nonlinearity, different mean support). There is no edge-free TPG arm in CT02/FC01/ET02, so even a positive TPG result would not isolate graph structure. A fair ablation would retrain the same TypedEdgeLayer model with edges removed (as in forecast `tpg_no_edges_epss` and VK06) on the Day-60 task.
10. Statistical design: five seeds in FC01 but intervals condition on fitted models; high-class prevalence of 0.77 % (62) in Run 1, 0.93 % (9) in Run 2/ET02 Reddit, 0.75 % (30) in the test; AP differences between 0.02 and 0.1 on this support are within noise; family-adjusted intervals at 99.17 %. The test was inspected after earlier work on the same CVEs; Reddit and older collections overlap (817 CVEs).
11. Compute: no batching of graphs (per-CVE backward), CPU only, 8x slower than pooled; DM graph loading dominated epoch time (about 80 %) in CT02 before the RAM preload; very large graphs (155k nodes / 480k edges) are processed whole with 8192-edge chunking.
12. Reproducibility notes: strict equality needed BLAS thread control (CT03 note: PyTorch 4 threads, NumPy/BLAS not initially; max difference 1.9e-15); model checkpoints check vocabulary identity (`set_extra_state`).

---------------------------------------------------------------------
## 7. Gaps and things that did not match expectations
- The task text mentions "ET02 graph ablation including any matched security-edge comparison". ET02 itself has NO security-edge or edge-free arm; the matched SEC-edge comparison lives in the catalogue study CC17/CC20 (`05_results/09_catalogue_classification/17_matched_security_edges_v1/...`), and the all-edges-removed control in VK06 (VulnCheck). There is no saved matched SEC-edge ablation on the Day-60 EPSS regression task.
- The TRV01-TRV05 results are on the VulnCheck catalogue target, not on EPSS. Several of their result directories (`05_results/06_tpg_revision/...`, `05_results/05_vulncheck_study/...`, `05_results/02_evaluation/...`) are not present in the current `05_results` tree (only 03, 08, 09, 10 remain; these numbers come from the register and study notes).
- CT02 Reddit and the MSE objective were only smoke-run; the complete CT02 cell is the older collection with MAE. FC01 Run 1 and Run 2/test are the full EPSS regression evidence.
- The ET02 `validation_summary.csv` reports means of seeds and has no uncertainty; ET03 (external test) is registered but not scored.
- Hand check: 783*32+32+64 + 32*32 + 2*(23*32 + 88*32 + (96*32+32) + (32*32+32) + (64*32+32) + 64) + (53*32+32+64) + (68*32+32) + (32+1) = 49,921, equal to the saved count; pooled 28,705 and structured 4,033 also reproduce.
