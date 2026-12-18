## 6. CVSS severity

CVSS by collection and role (inputs, test included):

| collection   | role       |       CVEs |   has vector % |   v3.1 % |   v3.0 % |   source NVD % |   median score |   CRITICAL % |   HIGH % |   MEDIUM % |   LOW % |
|:-------------|:-----------|-----------:|---------------:|---------:|---------:|---------------:|---------------:|-------------:|---------:|-----------:|--------:|
| multisource  | outside    |   1.67e+03 |           99.1 |     90.9 |    4.2   |           41.9 |            8.8 |         31.1 |     49.8 |       13.1 |   1.14  |
| multisource  | test       | 651        |           93.9 |     93.2 |    0.614 |           37   |            8.8 |         40.1 |     39.3 |       13.1 |   1.38  |
| multisource  | train      |   2.55e+03 |           99.7 |     97.5 |    2.2   |           65.3 |            8.1 |         28.2 |     47.4 |       23.3 |   0.786 |
| multisource  | validation |   1.1e+03  |           98.7 |     96.3 |    2.45  |           24.7 |            8.8 |         37.1 |     50.5 |       10.6 |   0.543 |
| reddit       | outside    |   1.58e+04 |           99.4 |     59.1 |   25.3   |           82.7 |            7.5 |         15.2 |     47.2 |       34.3 |   2.79  |
| reddit       | test       |   3.98e+03 |           98.4 |     97.5 |    0.905 |           28.7 |            8   |         22.5 |     60.3 |       14.6 |   0.981 |
| reddit       | train      |   2.42e+04 |          100   |     99.4 |    0.537 |           95.3 |            7.5 |         15.9 |     41   |       41.3 |   1.79  |
| reddit       | validation | 972        |           99.8 |     98.7 |    1.13  |           56.7 |            7.8 |         16.5 |     49.8 |       31.9 |   1.65  |

CVSS vector components, % of CVEs:

| collection   | component   | N    | L    | A   | P   | H    | M   | R    | U    | C    |
|:-------------|:------------|:-----|:-----|:----|:----|:-----|:----|:-----|:-----|:-----|
| multisource  | AV          | 80.5 | 16.3 | 2.7 | 0.5 |      |     |      |      |      |
| multisource  | AC          |      | 92.3 |     |     | 7.3  | 0.5 |      |      |      |
| multisource  | PR          | 62.2 | 31.0 |     |     | 6.8  |     |      |      |      |
| multisource  | UI          | 80.0 |      |     |     |      |     | 20.0 |      |      |
| multisource  | S           |      |      |     |     |      |     |      | 81.1 | 18.9 |
| multisource  | C           | 11.8 | 9.4  |     | 0.5 | 77.8 |     |      |      | 0.5  |
| multisource  | I           | 18.0 | 9.4  |     | 0.5 | 71.7 |     |      |      | 0.5  |
| multisource  | A           | 21.4 | 5.3  |     | 0.4 | 72.4 |     |      |      | 0.5  |
| reddit       | AV          | 72.7 | 24.3 | 2.1 | 0.9 |      |     |      |      |      |
| reddit       | AC          |      | 91.9 |     |     | 5.8  | 2.3 |      |      |      |
| reddit       | PR          | 62.1 | 30.1 |     |     | 7.8  |     |      |      |      |
| reddit       | UI          | 67.5 |      |     |     |      |     | 32.5 |      |      |
| reddit       | S           |      |      |     |     |      |     |      | 83.2 | 16.8 |
| reddit       | C           | 20.4 | 17.2 |     | 2.1 | 58.6 |     |      |      | 1.7  |
| reddit       | I           | 28.7 | 16.3 |     | 2.2 | 51.2 |     |      |      | 1.7  |
| reddit       | A           | 35.3 | 2.5  |     | 1.9 | 58.3 |     |      |      | 1.9  |

Top CVSS sources: multisource: nvd@nist.gov 2875, 134c704f-9b21-4f2e-91b3-4a467353bcc0 786, audit@patchstack.com 469, secure@microsoft.com 329, security@wordfence.com 291, security-advisories@github.com 137; reddit: nvd@nist.gov 37854, 134c704f-9b21-4f2e-91b3-4a467353bcc0 1271, psirt@adobe.com 1218, secure@microsoft.com 787, security@wordfence.com 506, cna@vuldb.com 424

How much CVSS alone says about a Day-60 high score:

| collection   | role       |   AUROC CVSS score for Day-60 high |   high % if CRITICAL |   high % if HIGH |   high % if MEDIUM |   high % if LOW |
|:-------------|:-----------|-----------------------------------:|---------------------:|-----------------:|-------------------:|----------------:|
| multisource  | train      |                              0.69  |                11.3  |             3.48 |               1.35 |            5    |
| multisource  | validation |                              0.493 |                 4.88 |             3.77 |               6.84 |            0    |
| reddit       | train      |                              0.558 |                 3.1  |             3.78 |               1.98 |            7.16 |
| reddit       | validation |                              0.85  |                 3.75 |             0.62 |               0    |            0    |
