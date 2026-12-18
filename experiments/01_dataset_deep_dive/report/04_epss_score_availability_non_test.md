## 4. EPSS score availability (non-test)

Daily status cells, Days 0-90, non-test CVEs:

| collection   |   BEFORE_EPSS |   CVE_NOT_IN_SNAPSHOT |   DOWNLOAD_ERROR |   EXISTING_UNVERIFIED |   OBSERVED |   AFTER_CUTOFF |   FUTURE_DATE |
|:-------------|--------------:|----------------------:|-----------------:|----------------------:|-----------:|---------------:|--------------:|
| multisource  |         29194 |                  5374 |             1579 |             4.477e+05 |          1 |              0 |             0 |
| reddit       |        842733 |                 51573 |            17112 |             0         |    2820214 |              3 |            93 |

Availability per CVE (non-test):

| collection   |    CVEs |   all 91 observed |   none observed |   Day 0 observed % |   Day 1 observed % |   Day 7 observed % |   Day 30 observed % |   Day 60 observed % |   Day 90 observed % |
|:-------------|--------:|------------------:|----------------:|-------------------:|-------------------:|-------------------:|--------------------:|--------------------:|--------------------:|
| multisource  |  5317.0 |             761.0 |           307.0 |               16.5 |               90.5 |               93.1 |                93.5 |                93.9 |                94.0 |
| reddit       | 41008.0 |            3815.0 |          9123.0 |               12.8 |               72.5 |               74.2 |                76.1 |                77.0 |                77.3 |

First observed day among CVEs with any score:

| collection   |   p10 |   p25 |   p50 |   p75 |   p90 |   p99 |     n |   mean |
|:-------------|------:|------:|------:|------:|------:|------:|------:|-------:|
| multisource  |     0 |     1 |     1 |     1 |     1 |     8 |  5010 |      1 |
| reddit       |     0 |     1 |     1 |     1 |     1 |    35 | 31885 |      2 |

Missing Day-60 targets by role (non-test):

| collection   | role       |   CVEs |   Day-60 missing |
|:-------------|:-----------|-------:|-----------------:|
| multisource  | outside    |   1667 |              325 |
| multisource  | train      |   2546 |                0 |
| multisource  | validation |   1104 |                0 |
| reddit       | outside    |  15823 |             9414 |
| reddit       | train      |  24213 |                0 |
| reddit       | validation |    972 |                0 |
