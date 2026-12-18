# EPSS-TPG: text property graphs for vulnerability prioritisation

Experiments for estimating and forecasting EPSS scores and for classifying VulnCheck KEV
membership from public vulnerability text. Each CVE description, its social media
posts and summaries of its reference pages are turned into a text property graph
(TPG) and read by a relational graph network (R-GCN). Every graph model is compared
with a structured-features-only model, a pooled-text model and a TPG model without
message passing.

Two collections are used:

| Collection | CVEs | CVEs in the splits (train / validation / test) | Text views |
|---|---:|---|---|
| Multisource (MSSMD) | 5,968 | 4,301 (2,546 / 1,104 / 651) | D, DM, DU, DMU |
| Reddit (RBSMD) | 44,985 | 29,162 (24,213 / 972 / 3,977) | D, DM |

D = NVD description, M = social media posts, U = summaries of the linked reference
pages. The splits are chronological. The test split is scored in the same run as
training and is never used to choose an epoch, a threshold or a setting.

## Layout

This folder holds the studies; the text property graph library and the shared
prediction code they import live in `../EPSS_TPG/`:

```
EPSS_TPG/01_tpg/01_core/tpg/          TPG library: schema, frontends, passes, exporters
EPSS_TPG/01_tpg/10_extensions/        graph cache, embedding, validation and dataset adapters
EPSS_TPG/02_prediction/01_package/    prediction package (structured-feature transform and shared helpers)
EPSS_TPG/02_prediction/03_analysis/06_reddit_dataset/   Reddit split audit and disclosure screen
experiments/                          one folder per study (this folder)
```

### Experiments

| Folder | ID | What it does |
|---|---|---|
| `01_dataset_deep_dive` | DD01 | Descriptive analysis of both collections (fields, timing, roles, EPSS, CVSS, text, KEV fields) |
| `02_link_count_ablation`, `03_link_counts_day60`, `04_posts_day60` | LA01–LA03 | Early feature ablations: reference-link counts and posts available by Day 60 |
| `05_tpg_architecture` | TA01 | Profile of the earlier graphs (node, edge and relation statistics) |
| `06_tpg_fixed` | TF01 | Graph packing and the training loop shared by the later studies |
| `07_tpg_v4` | — | Graph builders (`v4_builder.py`, `v5_builder.py`) and the NVD answer key used to score them |
| `08_tpg_samples` | — | Sample graphs and the schema figures |
| `09_security_relations` | SR01 | Security-relation layer of the v5 builder and its evaluation |
| `10_product_decision` | PD01 | Product-name dictionary options |
| `11_asof_dictionary` | AD01 | As-of CPE product dictionary built from NVD history |
| `12_full_rebuild` | FR01 | Rebuild of the Reddit graphs with the final builder (v5ad) |
| `13_gnn_review` | GR01 | Whether message passing mattered in the earlier graph models (edge knockout) |
| `14_gnn_redesign` | GN01 | Graph network types and the topic overlay; R-GCN selected |
| `15_daily_forecast`, `16_df02_residual`, `19_df03_horizons` | DF01–DF03 | Development of the daily EPSS forecast |
| `17_hparam_tuning`, `18_hp_sensitivity` | HP01, HP02 | Hyperparameter search; the best setting of each model type becomes its default |
| `20_kev_classification` | KV01 | Reddit graph cache and packs; VulnCheck KEV classification |
| `21_df04_official_test` | DF04 | Reddit daily forecast on the official splits |
| `22_rc01_official_test` | RC01 | Reddit Day-60 regression and high/low (>= 0.1) classification |
| `23_ma01_multisource_analysis`, `26_ma02_multisource_tabular` | MA01, MA02 | Multisource dataset and feature analysis |
| `24_mt01_multisource_tpg` | MT01 | Multisource graph cache and packs (text as of Day 60) |
| `25_mg01_multisource_gnn` | MG01 | Multisource Day-60 regression and high/low classification |
| `27_mf01_multisource_forecast` | MF01 | Multisource daily forecast |
| `28_mk01_multisource_kev` | MK01 | Multisource VulnCheck KEV classification |
| `29_report` | — | Collects the result tables (`tables/`, `data/facts.json`) and draws the figures |
| `30_rk01_ranking` | RK01 | Ranking analysis of the Day-60 models |
| `31_kg01_kev_gap` | KG01 | Comparison of the KEV results with earlier studies |

Each study folder holds its scripts and, under `report/`, the generated result
summaries (`.md` and `.json`). Docstrings sometimes refer to a design note
(`REPORT.md`); those working notes are not part of this release.

## Setup

Tested with Python 3.10 on Linux with CUDA 12.1.

```bash
conda create -n epss-tpg python=3.10
conda activate epss-tpg
pip install torch==2.3.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r experiments/requirements.txt
```

The graph builder uses spaCy `en_core_web_trf` 3.8.0, with sentence boundaries
from `en_core_web_sm` 3.8.0. Node text is embedded with SecureBERT 2.0
(`cisco-ai/SecureBERT2.0-base`), which is downloaded from Hugging Face on first use.

## Data

The datasets, the pipeline inputs and the trained models are published on Zenodo
(link to be added). Place the files at these paths, relative to the repository root:

| File | Path |
|---|---|
| Multisource collection | `SummTPGVul/Sec4AI4Sec-EPSS/Data_Files/epss_recollected_2026-09-30_smp.json` |
| Reddit collection | `EPSS_TPG/04_data/03_reddit_collection/03_official_recovery_v2/reddit_posts_vc_kev_epss_v2.json` |
| Reddit split identifiers | `EPSS_TPG/05_results/03_dataset_analysis/02_reddit_dataset/08_rd01_source_lock_v1/` |
| Multisource labels and test identity | `EPSS_TPG/04_data/01_records_and_graphs/primary_day60_v1/` and `primary_day60_final_v1/` |
| Remaining pipeline inputs | under `EPSS_TPG/04_data/` and `EPSS_TPG/05_results/`, as listed in the Zenodo record |

The preparation scripts check what they read (pinned hashes, counts and split sizes)
and stop on any mismatch.

## Running a study

Every study follows the same order: prepare, build (graph studies only), check,
train, evaluate. For example, the Reddit Day-60 study:

```bash
cd experiments/20_kev_classification
python prepare_kev.py
bash run_build.sh                # graphs -> embeddings -> verify -> packs -> topic overlay
cd ../22_rc01_official_test
python prepare_rc.py
python test_rc.py                # checks; each prints PASS or raises
python train_rc.py --jobs 8      # resumable: finished fits are skipped
python evaluate_rc.py            # writes report/rc01.md and report/rc01.json
```

The multisource studies run in the same way, from `24_mt01_multisource_tpg` (graph
build) to `25_mg01_multisource_gnn`, `27_mf01_multisource_forecast` and
`28_mk01_multisource_kev`. Building the graphs takes several hours on a GPU.

Each fit saves its best-epoch checkpoint together with the full configuration,
the selection rule and the thresholds chosen on validation. The checkpoints also
record a short hash of the code that produced them. Some files were edited for this
release (paths and comments only); `experiments/SOURCE_CHANGES.json` lists the
original and the released hash of each of them.
