## 7. Descriptions

Description length in words:

| collection   | role       |   words p10 |   words p50 |   words p90 |   words mean |
|:-------------|:-----------|------------:|------------:|------------:|-------------:|
| multisource  | outside    |          18 |          39 |          87 |           50 |
| multisource  | test       |          20 |          51 |          86 |           53 |
| multisource  | train      |          10 |          34 |          82 |           45 |
| multisource  | validation |          17 |          37 |          89 |           49 |
| reddit       | outside    |          21 |          40 |          77 |           47 |
| reddit       | test       |          22 |          48 |          88 |           54 |
| reddit       | train      |          14 |          34 |          80 |           43 |
| reddit       | validation |          19 |          43 |          87 |           49 |

Exact duplicate descriptions (lower-cased, spaces normalised):

| collection   |   duplicate texts |   CVEs sharing a text |   largest group | example (largest)                                                                             |
|:-------------|------------------:|----------------------:|----------------:|:----------------------------------------------------------------------------------------------|
| multisource  |               116 |                   430 |              38 | windows kernel elevation of privilege vulnerability...                                        |
| reddit       |               886 |                  3288 |              94 | adobe experience manager versions 6.5.20 and earlier are affected by a stored cross-site s... |

Duplicate description texts spanning test and train/validation within a collection: multisource 1, reddit 8.

Wording patterns and vulnerability families (high % uses non-test CVEs with a Day-60 target):

| collection   | pattern                                              |   CVEs % |   non-test with target |   high % if present |   high % if absent |
|:-------------|:-----------------------------------------------------|---------:|-----------------------:|--------------------:|-------------------:|
| multisource  | VulDB template ("A vulnerability ... classified as") |   4.51   |                    136 |               2.21  |               4.43 |
| multisource  | disputed                                             |   0.0168 |                      1 |               0     |               4.37 |
| multisource  | rejected                                             |   0      |                      0 |             nan     |               4.37 |
| multisource  | unsupported product                                  |   0.067  |                      4 |              50     |               4.33 |
| multisource  | mentions "exploit"                                   |  19.7    |                    867 |               4.38  |               4.36 |
| multisource  | mentions "remote"                                    |  29      |                   1325 |               7.17  |               3.35 |
| multisource  | remote code execution                                |  20      |                   1050 |               8.1   |               3.37 |
| multisource  | SQL injection                                        |  10      |                    455 |               1.98  |               4.61 |
| multisource  | cross-site scripting                                 |   5.98   |                    313 |               0.319 |               4.64 |
| multisource  | buffer/memory error                                  |  10.8    |                    493 |               2.23  |               4.6  |
| multisource  | denial of service                                    |   5.78   |                    271 |               2.21  |               4.49 |
| multisource  | privilege escalation                                 |   7.59   |                    402 |               4.73  |               4.34 |
| multisource  | auth bypass                                          |  12.7    |                    630 |              11.7   |               3.3  |
| multisource  | path traversal                                       |   2.68   |                    142 |               7.75  |               4.27 |
| multisource  | deserialization                                      |   2.87   |                    152 |               7.89  |               4.26 |
| multisource  | CSRF                                                 |   2.35   |                    133 |               0     |               4.49 |
| multisource  | information disclosure                               |   4.05   |                    207 |               6.76  |               4.26 |
| reddit       | VulDB template ("A vulnerability ... classified as") |   1.74   |                    453 |               0.662 |               3.46 |
| reddit       | disputed                                             |   0      |                      0 |             nan     |               3.42 |
| reddit       | rejected                                             |   0      |                      0 |             nan     |               3.42 |
| reddit       | unsupported product                                  |   0.0267 |                     11 |              45.5   |               3.41 |
| reddit       | mentions "exploit"                                   |  19.4    |                   6313 |               5.15  |               2.99 |
| reddit       | mentions "remote"                                    |  27.3    |                   6222 |               6.56  |               2.66 |
| reddit       | remote code execution                                |  16      |                   4396 |              10.1   |               2.35 |
| reddit       | SQL injection                                        |   5.24   |                   1570 |               2.17  |               3.49 |
| reddit       | cross-site scripting                                 |  11.2    |                   4202 |               0.881 |               3.81 |
| reddit       | buffer/memory error                                  |  16.5    |                   4602 |               3.72  |               3.38 |
| reddit       | denial of service                                    |  13      |                   3370 |               1.9   |               3.61 |
| reddit       | privilege escalation                                 |   4.64   |                   1152 |               4.86  |               3.37 |
| reddit       | auth bypass                                          |   7.4    |                   2330 |              10.5   |               2.86 |
| reddit       | path traversal                                       |   2.06   |                    656 |               5.03  |               3.39 |
| reddit       | deserialization                                      |   0.869  |                    274 |              12.4   |               3.35 |
| reddit       | CSRF                                                 |   2.15   |                    764 |               0.916 |               3.49 |
| reddit       | information disclosure                               |   5.97   |                   1792 |               5.69  |               3.29 |

Multisource: saved description differs from the earlier "orig_description" for 1224 of 5935 CVEs.
