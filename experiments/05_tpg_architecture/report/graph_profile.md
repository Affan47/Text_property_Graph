# TA01 graph profile (combined v3 caches, train and validation graphs)

## Size and structure

| collection   | view   |   graphs |   nodes_median |   nodes_p90 |   nodes_max |   edges_median |   docs_median |   tokens_median |   cross_doc_edges_mean |   isolated_mean |   target_flag_pct |
|:-------------|:-------|---------:|---------------:|------------:|------------:|---------------:|--------------:|----------------:|-----------------------:|----------------:|------------------:|
| multisource  | D      |     3650 |           83.5 |         183 |        1326 |            251 |             1 |            43   |                 0      |               0 |            0.2192 |
| multisource  | DM     |     3650 |          200   |        3145 |      154454 |            618 |             2 |           108.5 |                 4.364  |               0 |           95.48   |
| multisource  | DMU    |     3650 |          516   |        3538 |      155464 |           1606 |             3 |           290   |                 7.041  |               0 |           96.44   |
| reddit       | D      |    25185 |           79   |         177 |        1275 |            242 |             1 |            40   |                 0      |               0 |            0.2382 |
| reddit       | DM     |    25185 |           84   |         279 |       37590 |            257 |             1 |            43   |                 0.547  |               0 |           12.29   |
| reddit       | DMU    |    25185 |           86   |         334 |       37590 |            261 |             1 |            44   |                 0.6316 |               0 |           12.84   |

## Node types: share of all occurrences (%)

| type        |   multisource D |   multisource DM |   multisource DMU |   reddit D |   reddit DM |   reddit DMU |
|:------------|----------------:|-----------------:|------------------:|-----------:|------------:|-------------:|
| ARGUMENT    |            8.74 |            11.23 |             11.13 |       8.7  |        7.37 |         7.46 |
| CLAUSE      |            1.96 |             2.7  |              2.7  |       1.92 |        1.64 |         1.67 |
| CONCEPT     |            0    |             0    |              0    |       0    |        0    |         0    |
| DOCUMENT    |            0.96 |             0.02 |              0.02 |       1.02 |        0.39 |         0.37 |
| ENTITY      |            7.49 |             7.16 |              6.98 |       7.54 |        7.84 |         7.71 |
| MENTION     |            0    |             0    |              0    |       0    |        0    |         0    |
| NOUN_PHRASE |           11.77 |            12.52 |             12.54 |      11.73 |       11.87 |        11.9  |
| PARAGRAPH   |            1.09 |             0.06 |              0.12 |       1.03 |        0.46 |         0.47 |
| PREDICATE   |            4.86 |             5.69 |              5.72 |       4.89 |        4.46 |         4.52 |
| SENTENCE    |            2.41 |             1.5  |              1.57 |       2.37 |        3.33 |         3.3  |
| TOKEN       |           53.43 |            56.27 |             56.31 |      52.95 |       58.25 |        58.2  |
| TOPIC       |            4.76 |             0.28 |              0.36 |       5.08 |        2.21 |         2.19 |
| VERB_PHRASE |            2.53 |             2.57 |              2.56 |       2.76 |        2.2  |         2.21 |

## Node types: graphs containing it (%)

| type        |   multisource D |   multisource DM |   multisource DMU |   reddit D |   reddit DM |   reddit DMU |
|:------------|----------------:|-----------------:|------------------:|-----------:|------------:|-------------:|
| ARGUMENT    |            89.4 |             94.5 |              99.5 |       92.5 |        93.2 |         93.5 |
| CLAUSE      |            75.4 |             84   |              97.4 |       76.2 |        77.5 |         78.1 |
| CONCEPT     |             0   |              0   |               0   |        0   |         0   |          0   |
| DOCUMENT    |           100   |            100   |             100   |      100   |       100   |        100   |
| ENTITY      |            99   |            100   |             100   |       99.2 |        99.3 |         99.3 |
| MENTION     |             0   |              0   |               0   |        0   |         0   |          0   |
| NOUN_PHRASE |           100   |            100   |             100   |      100   |       100   |        100   |
| PARAGRAPH   |           100   |            100   |             100   |      100   |       100   |        100   |
| PREDICATE   |            90   |             95.5 |              99.5 |       93.2 |        93.9 |         94.2 |
| SENTENCE    |           100   |            100   |             100   |      100   |       100   |        100   |
| TOKEN       |           100   |            100   |             100   |      100   |       100   |        100   |
| TOPIC       |           100   |            100   |             100   |      100   |       100   |        100   |
| VERB_PHRASE |            76.7 |             82.6 |              97   |       85.4 |        86.3 |         86.7 |

## Edge types: share of all occurrences (%)

| type              |   multisource D |   multisource DM |   multisource DMU |   reddit D |   reddit DM |   reddit DMU |
|:------------------|----------------:|-----------------:|------------------:|-----------:|------------:|-------------:|
| AMR_EDGE          |            0    |             0    |              0    |       0    |        0    |         0    |
| BELONGS_TO        |           27.8  |            32.78 |             32.41 |      27.6  |       25.14 |        25.21 |
| CONTAINS          |           29.41 |            26.23 |             26.38 |      29.64 |       29.96 |        29.91 |
| COREF             |            0    |             0    |              0    |       0    |        0    |         0    |
| DEP               |           16.61 |            16.18 |             16.25 |      16.61 |       17.84 |        17.82 |
| DISCOURSE         |            2.66 |             0.95 |              1.01 |       2.65 |        2.34 |         2.32 |
| ENTITY_REL        |            0.05 |             0.06 |              0.06 |       0.05 |        0.03 |         0.03 |
| NEXT_PARA         |            0.04 |             0.01 |              0.03 |       0    |        0.02 |         0.03 |
| NEXT_SENT         |            0.47 |             0.44 |              0.46 |       0.44 |        0.96 |         0.95 |
| NEXT_TOKEN        |           17.09 |            16.62 |             16.71 |      17.05 |       18.79 |        18.77 |
| RST_RELATION      |            0.03 |             0.06 |              0.07 |       0.03 |        0.02 |         0.03 |
| SEC_AFFECTS       |            0    |             0    |              0    |       0    |        0    |         0    |
| SEC_CAUSES        |            0    |             0    |              0    |       0    |        0    |         0    |
| SEC_CLASSIFIED_AS |            0    |             0    |              0    |       0    |        0    |         0    |
| SEC_EXPLOITED_BY  |            0    |             0    |              0    |       0    |        0    |         0    |
| SEC_HAS_SEVERITY  |            0    |             0    |              0    |       0    |        0    |         0    |
| SEC_HAS_VERSION   |            0.15 |             0.02 |              0.02 |       0.22 |        0.1  |         0.1  |
| SEC_LOCATED_IN    |            0    |             0    |              0    |       0    |        0    |         0    |
| SEC_MITIGATED_BY  |            0    |             0    |              0    |       0    |        0    |         0    |
| SEC_THREATENS     |            0    |             0    |              0    |       0    |        0    |         0    |
| SEC_USES_FUNCTION |            0    |             0    |              0    |       0    |        0    |         0    |
| SIMILARITY        |            0    |             0    |              0    |       0    |        0    |         0    |
| SRL_ARG           |            5.69 |             6.64 |              6.61 |       5.71 |        4.79 |         4.84 |

## Edge types: graphs containing it (%)

| type              |   multisource D |   multisource DM |   multisource DMU |   reddit D |   reddit DM |   reddit DMU |
|:------------------|----------------:|-----------------:|------------------:|-----------:|------------:|-------------:|
| AMR_EDGE          |             0   |              0   |               0   |        0   |         0   |          0   |
| BELONGS_TO        |           100   |            100   |             100   |      100   |       100   |        100   |
| CONTAINS          |           100   |            100   |             100   |      100   |       100   |        100   |
| COREF             |             0   |              0   |               0   |        0   |         0   |          0   |
| DEP               |           100   |            100   |             100   |      100   |       100   |        100   |
| DISCOURSE         |           100   |            100   |             100   |      100   |       100   |        100   |
| ENTITY_REL        |            10.4 |             24.3 |              33.8 |        9.8 |        11.9 |         12.3 |
| NEXT_PARA         |             6.6 |             99.7 |              99.9 |        0.4 |        12.1 |         14.2 |
| NEXT_SENT         |            62.7 |             99.9 |              99.9 |       55.8 |        59.9 |         60.9 |
| NEXT_TOKEN        |           100   |            100   |             100   |      100   |       100   |        100   |
| RST_RELATION      |             7.6 |             24.5 |              67.9 |        6.8 |         9.8 |         11.5 |
| SEC_AFFECTS       |             0   |              0   |               0.2 |        0   |         0   |          0   |
| SEC_CAUSES        |             0.2 |              0.2 |               0.5 |        0.4 |         0.5 |          0.5 |
| SEC_CLASSIFIED_AS |             0   |              1.7 |               1.7 |        0   |         0.1 |          0.1 |
| SEC_EXPLOITED_BY  |             0   |              0   |               0.1 |        0   |         0   |          0   |
| SEC_HAS_SEVERITY  |             0   |              3.4 |               6.5 |        0   |         0.3 |          0.3 |
| SEC_HAS_VERSION   |            32.3 |             42.3 |              49.7 |       48.1 |        49.6 |         49.7 |
| SEC_LOCATED_IN    |             0   |              0   |               0   |        0   |         0   |          0   |
| SEC_MITIGATED_BY  |             0   |              0   |               0   |        0   |         0   |          0   |
| SEC_THREATENS     |             0   |              0.1 |               0.1 |        0   |         0   |          0   |
| SEC_USES_FUNCTION |             0   |              0   |               0   |        0   |         0   |          0   |
| SIMILARITY        |             0   |              0   |               0   |        0   |         0   |          0   |
| SRL_ARG           |            89.4 |             94.5 |              99.5 |       92.5 |        93.2 |         93.5 |

## Entity subtypes (nodes): share of all occurrences (%)

| type             |   multisource D |   multisource DM |   multisource DMU |   reddit D |   reddit DM |   reddit DMU |
|:-----------------|----------------:|-----------------:|------------------:|-----------:|------------:|-------------:|
| ATTACK_VECTOR    |            0.49 |             0.11 |              0.14 |       0.54 |        0.28 |         0.28 |
| CARDINAL         |            0.88 |             0.74 |              0.72 |       0.93 |        0.65 |         0.64 |
| CODE_ELEMENT     |            0.15 |             0.06 |              0.07 |       0.11 |        0.06 |         0.06 |
| CVE_ID           |            0.02 |             0.22 |              0.22 |       0.02 |        1.78 |         1.72 |
| CWE_ID           |            0.02 |             0.01 |              0    |       0.01 |        0.01 |         0.01 |
| DATE             |            0.14 |             0.47 |              0.44 |       0.14 |        0.21 |         0.2  |
| EVENT            |            0    |             0.01 |              0.01 |       0.01 |        0    |         0    |
| FAC              |            0.02 |             0.03 |              0.03 |       0.02 |        0.02 |         0.02 |
| GPE              |            0.16 |             0.63 |              0.59 |       0.21 |        0.16 |         0.16 |
| HARDWARE_VERSION |            0    |             0    |              0    |       0    |        0    |         0    |
| IMPACT           |            0.46 |             0.25 |              0.25 |       0.41 |        0.43 |         0.43 |
| LANGUAGE         |            0    |             0    |              0    |       0    |        0    |         0    |
| LAW              |            0.02 |             0.01 |              0.01 |       0.01 |        0.01 |         0.01 |
| LOC              |            0.03 |             0.05 |              0.05 |       0.02 |        0.01 |         0.01 |
| MISSING          |            0    |             0    |              0    |       0    |        0    |         0    |
| MONEY            |            0    |             0.06 |              0.06 |       0.01 |        0.02 |         0.02 |
| NORP             |            0.03 |             0.26 |              0.24 |       0.03 |        0.03 |         0.03 |
| NOT_ENTITY       |           92.51 |            92.84 |             93.02 |      92.46 |       92.16 |        92.29 |
| ORDINAL          |            0.02 |             0.08 |              0.07 |       0.02 |        0.02 |         0.02 |
| ORG              |            1.62 |             2.39 |              2.29 |       1.61 |        1.48 |         1.46 |
| PERCENT          |            0    |             0.01 |              0.01 |       0    |        0    |         0    |
| PERSON           |            0.33 |             0.57 |              0.54 |       0.27 |        0.39 |         0.38 |
| PRODUCT          |            0.12 |             0.19 |              0.19 |       0.14 |        0.09 |         0.09 |
| QUANTITY         |            0.01 |             0.01 |              0.01 |       0.01 |        0.01 |         0    |
| REMEDIATION      |            0.17 |             0.05 |              0.07 |       0.15 |        0.22 |         0.22 |
| SEVERITY         |            0.02 |             0.03 |              0.04 |       0.01 |        0.01 |         0.02 |
| SOFTWARE         |            0.92 |             0.63 |              0.61 |       0.95 |        0.71 |         0.69 |
| TIME             |            0    |             0.01 |              0.01 |       0    |        0    |         0    |
| UNKNOWN          |            0    |             0    |              0    |       0    |        0    |         0    |
| VERSION          |            1.4  |             0.2  |              0.21 |       1.46 |        0.87 |         0.85 |
| VULN_TYPE        |            0.42 |             0.06 |              0.06 |       0.42 |        0.34 |         0.33 |
| WORK_OF_ART      |            0.04 |             0.03 |              0.03 |       0.03 |        0.03 |         0.03 |

## Entity subtypes (nodes): graphs containing it (%)

| type             |   multisource D |   multisource DM |   multisource DMU |   reddit D |   reddit DM |   reddit DMU |
|:-----------------|----------------:|-----------------:|------------------:|-----------:|------------:|-------------:|
| ATTACK_VECTOR    |            36.2 |             47.9 |              77.2 |       36.5 |        38.4 |         39.6 |
| CARDINAL         |            46.5 |             82.3 |              90.5 |       44.6 |        47.8 |         48.5 |
| CODE_ELEMENT     |            11.4 |             25.7 |              39.5 |        8.7 |        10.4 |         11   |
| CVE_ID           |             1.6 |             96.4 |              97.4 |        1.3 |        13.2 |         14   |
| CWE_ID           |             1.6 |              4.3 |               4.3 |        0.9 |         1   |          1   |
| DATE             |             7.9 |             71.5 |              75.1 |       10.1 |        15.4 |         15.7 |
| EVENT            |             0.5 |              6.1 |               6.6 |        0.7 |         1   |          1   |
| FAC              |             2   |             10.5 |              12.4 |        2.2 |         3.6 |          3.7 |
| GPE              |            13.6 |             33.5 |              43.3 |       17   |        21.6 |         22   |
| HARDWARE_VERSION |             0.1 |              0.2 |               0.2 |        0   |         0   |          0   |
| IMPACT           |            41.8 |             53.8 |              71   |       34.8 |        38.8 |         39.5 |
| LANGUAGE         |             0.1 |              3.5 |               3.9 |        0   |         0.1 |          0.1 |
| LAW              |             2   |             12   |              14.1 |        1.1 |         1.8 |          1.8 |
| LOC              |             2.4 |             10.8 |              12.5 |        1.5 |         3   |          3.1 |
| MISSING          |             0   |              0   |               0   |        0   |         0   |          0   |
| MONEY            |             0.3 |              8.6 |              10.5 |        0.5 |         1.6 |          1.7 |
| NORP             |             2.8 |             15.2 |              22.2 |        2.5 |         4.9 |          5.1 |
| NOT_ENTITY       |           100   |            100   |             100   |      100   |       100   |        100   |
| ORDINAL          |             1.3 |             13   |              16.9 |        1.4 |         2.1 |          2.3 |
| ORG              |            76.3 |             96.5 |              98.5 |       72.6 |        75.1 |         75.6 |
| PERCENT          |             0.1 |              8.8 |               9.2 |        0.2 |         0.5 |          0.5 |
| PERSON           |            23.7 |             45.8 |              55.7 |       17.2 |        23.7 |         24.2 |
| PRODUCT          |             9.9 |             24.5 |              34.2 |       10.8 |        13.9 |         14.3 |
| QUANTITY         |             0.5 |              5.7 |               6.1 |        0.5 |         0.7 |          0.7 |
| REMEDIATION      |            13.3 |             26.6 |              62.2 |        9.6 |        13.9 |         15.1 |
| SEVERITY         |             2.3 |              9.2 |              45   |        0.8 |         1.4 |          2.5 |
| SOFTWARE         |            55.7 |             65.1 |              75.3 |       60.6 |        61.9 |         62.1 |
| TIME             |             0.2 |              8.4 |               8.9 |        0.4 |         0.7 |          0.7 |
| UNKNOWN          |             0   |              0   |               0   |        0   |         0   |          0   |
| VERSION          |            65.8 |             73.3 |              81.9 |       71.9 |        73.2 |         73.5 |
| VULN_TYPE        |            37.8 |             49.8 |              56.9 |       38.6 |        40.6 |         41   |
| WORK_OF_ART      |             3.7 |             18.6 |              23.6 |        2.3 |         4.7 |          4.9 |

## Edge-feature flags (edges carrying the flag): share of all occurrences (%)

| type                   |   multisource D |   multisource DM |   multisource DMU |   reddit D |   reddit DM |   reddit DMU |
|:-----------------------|----------------:|-----------------:|------------------:|-----------:|------------:|-------------:|
| anchor_other           |            0    |             0.07 |              0.07 |       0    |        0.04 |         0.04 |
| anchor_target          |            0    |             0.01 |              0.01 |       0    |        0.01 |         0.01 |
| concatenation_boundary |            0    |             1.2  |              1.76 |       0    |        1.5  |         1.68 |
| continuation           |            9.85 |            14.1  |             14.17 |       9.46 |       19.99 |        19.81 |
| cross_sentence         |           10.53 |            17.01 |             17.31 |      10.14 |       20.98 |        20.95 |
| preposition_argument   |           30.54 |            44.54 |             42.83 |      29.49 |       26.05 |        26.04 |
| reserved               |            0    |             0    |              0    |       0    |        0    |         0    |
| topic_relevance        |           49.08 |            23.07 |             23.83 |      50.91 |       31.43 |        31.46 |

## Edge-feature flags (edges carrying the flag): graphs containing it (%)

| type                   |   multisource D |   multisource DM |   multisource DMU |   reddit D |   reddit DM |   reddit DMU |
|:-----------------------|----------------:|-----------------:|------------------:|-----------:|------------:|-------------:|
| anchor_other           |             0   |              3.7 |               4.6 |        0   |         0.2 |          0.2 |
| anchor_target          |             0   |              1.6 |               4.2 |        0   |         0.3 |          0.3 |
| concatenation_boundary |             0   |             99.6 |              99.9 |        0   |        12.1 |         14.1 |
| continuation           |            61.7 |             84.9 |              96.7 |       54.5 |        57.4 |         58.5 |
| cross_sentence         |            62.7 |             99.9 |              99.9 |       55.8 |        59.9 |         60.9 |
| preposition_argument   |            77.8 |             85.8 |              96.7 |       78.9 |        80   |         80.6 |
| reserved               |             0   |              0   |               0   |        0   |         0   |          0   |
| topic_relevance        |           100   |            100   |             100   |      100   |       100   |        100   |

## Single graph features as rankers of Day-60 EPSS >= 0.1 (train + validation; 0.5 = chance)

| graph feature                 |   multisource D |   multisource DM |   multisource DMU |   reddit D |   reddit DM |   reddit DMU |
|:------------------------------|----------------:|-----------------:|------------------:|-----------:|------------:|-------------:|
| ATTACK_VECTOR count           |           0.561 |            0.726 |             0.735 |      0.584 |       0.592 |        0.591 |
| CODE_ELEMENT count            |           0.501 |            0.685 |             0.678 |      0.488 |       0.485 |        0.486 |
| CVE_ID count                  |           0.515 |            0.756 |             0.761 |      0.501 |       0.515 |        0.512 |
| CWE_ID count                  |           0.5   |            0.518 |             0.518 |      0.497 |       0.497 |        0.497 |
| IMPACT count                  |           0.587 |            0.746 |             0.742 |      0.627 |       0.611 |        0.608 |
| ORG count                     |           0.508 |            0.703 |             0.733 |      0.529 |       0.535 |        0.53  |
| PRODUCT count                 |           0.526 |            0.702 |             0.704 |      0.521 |       0.52  |        0.52  |
| REMEDIATION count             |           0.552 |            0.728 |             0.738 |      0.489 |       0.485 |        0.483 |
| SEC_AFFECTS count             |           0.5   |            0.5   |             0.505 |      0.5   |       0.5   |        0.5   |
| SEC_CAUSES count              |           0.499 |            0.499 |             0.497 |      0.5   |       0.5   |        0.5   |
| SEC_CLASSIFIED_AS count       |           0.5   |            0.506 |             0.506 |      0.5   |       0.5   |        0.5   |
| SEC_EXPLOITED_BY count        |           0.5   |            0.5   |             0.499 |      0.5   |       0.5   |        0.5   |
| SEC_HAS_SEVERITY count        |           0.503 |            0.621 |             0.628 |      0.501 |       0.506 |        0.505 |
| SEC_HAS_VERSION count         |           0.514 |            0.657 |             0.657 |      0.557 |       0.549 |        0.549 |
| SEC_LOCATED_IN count          |           0.5   |            0.5   |             0.5   |      0.5   |       0.5   |        0.5   |
| SEC_MITIGATED_BY count        |           0.5   |            0.5   |             0.5   |      0.5   |       0.5   |        0.5   |
| SEC_THREATENS count           |           0.5   |            0.505 |             0.505 |      0.5   |       0.5   |        0.5   |
| SEC_USES_FUNCTION count       |           0.5   |            0.5   |             0.5   |      0.5   |       0.5   |        0.5   |
| SEVERITY count                |           0.502 |            0.644 |             0.666 |      0.497 |       0.505 |        0.506 |
| SOFTWARE count                |           0.593 |            0.768 |             0.768 |      0.574 |       0.573 |        0.572 |
| VERSION count                 |           0.533 |            0.706 |             0.71  |      0.522 |       0.514 |        0.514 |
| VULN_TYPE count               |           0.428 |            0.621 |             0.636 |      0.458 |       0.462 |        0.464 |
| documents                     |           0.5   |            0.735 |             0.769 |      0.5   |       0.52  |        0.514 |
| entities                      |           0.551 |            0.782 |             0.798 |      0.581 |       0.588 |        0.582 |
| nodes                         |           0.548 |            0.802 |             0.808 |      0.565 |       0.574 |        0.567 |
| security edges                |           0.513 |            0.676 |             0.677 |      0.557 |       0.552 |        0.551 |
| security edges per 100 tokens |           0.499 |            0.559 |             0.529 |      0.505 |       0.517 |        0.519 |
| tokens                        |           0.544 |            0.804 |             0.809 |      0.557 |       0.566 |        0.559 |

