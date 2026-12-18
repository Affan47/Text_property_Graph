## 9. Social-media posts

Post coverage (prose = more than a bare CVE number; the project's accepted-post rule adds further screens):

| collection   | role       |       CVEs |   any post % |   prose post % |   CVEs with prose |   median posts (if any) |   p99 posts |
|:-------------|:-----------|-----------:|-------------:|---------------:|------------------:|------------------------:|------------:|
| multisource  | outside    |   1.67e+03 |         99.9 |          99.9  |          1.67e+03 |                       1 |        16   |
| multisource  | test       | 651        |        100   |         100    |        651        |                       1 |        13.5 |
| multisource  | train      |   2.55e+03 |        100   |         100    |          2.54e+03 |                       1 |         9   |
| multisource  | validation |   1.1e+03  |        100   |         100    |          1.1e+03  |                       1 |        14   |
| reddit       | outside    |   1.58e+04 |        100   |          92.2  |          1.46e+04 |                       1 |        32   |
| reddit       | test       |   3.98e+03 |        100   |         100    |          3.98e+03 |                       1 |         3   |
| reddit       | train      |   2.42e+04 |        100   |           8.58 |          2.08e+03 |                       1 |         3   |
| reddit       | validation | 972        |        100   |          99.6  |        968        |                       1 |         6   |

Posts by platform:

| collection   | platform         |   posts |   bare_pct |   median_chars |   epss_word_pct |
|:-------------|:-----------------|--------:|-----------:|---------------:|----------------:|
| multisource  | bleepingcomputer |     779 |        0   |       3.13e+03 |          0.513  |
| multisource  | exploitdb        |     602 |        0   |       1.43e+03 |          0      |
| multisource  | hackernews       |     865 |        0   |       3.57e+04 |          3.47   |
| multisource  | mastodon         |    3171 |        0   |     177        |          0.0315 |
| multisource  | reddit           |    1501 |        0   |       1.16e+03 |          0.0666 |
| multisource  | telegram         |    2781 |        0   |     494        |          0      |
| reddit       | reddit           |   74186 |       34.1 |      96        |          3.13   |

Post dates relative to publication (all roles):

| collection   |   posts |   no date % |   before publication % |   same day % |   Day 1-7 % |   Day 8-60 % |   after Day 60 % |
|:-------------|--------:|------------:|-----------------------:|-------------:|------------:|-------------:|-----------------:|
| multisource  |    9699 |           0 |                   2.66 |         38.9 |        18   |         12.8 |             27.6 |
| reddit       |   74186 |           0 |                   9.46 |         37.2 |        27.2 |         12   |             14.1 |

Hub posts (one prose text attached to many CVEs):

| collection   |   prose texts on >=10 CVEs |   max CVEs per text | example                                                                             |
|:-------------|---------------------------:|--------------------:|:------------------------------------------------------------------------------------|
| multisource  |                         79 |                  69 | serbian student activist's phone hacked using cellebrite zero-day exploit serbia... |
| reddit       |                        672 |                 211 | ms-isac cybersecurity advisory - multiple vulnerabilities in adobe products coul... |

Posts and the Day-60 high rate (non-test; last row is AUROC x 100):

| collection   | group                     |       CVEs |   high % |
|:-------------|:--------------------------|-----------:|---------:|
| multisource  | no post                   |   1        |     0    |
| multisource  | bare-ID posts only        |   0        |   nan    |
| multisource  | 1 prose post              |   3.96e+03 |     1.74 |
| multisource  | 2-4 prose                 | 815        |     9.08 |
| multisource  | 5+ prose                  | 216        |    34.7  |
| multisource  | AUROC of prose-post count | nan        |    77.8  |
| reddit       | no post                   |   0        |   nan    |
| reddit       | bare-ID posts only        |   2.27e+04 |     2.77 |
| reddit       | 1 prose post              |   6.26e+03 |     1.71 |
| reddit       | 2-4 prose                 |   1.82e+03 |     6.32 |
| reddit       | 5+ prose                  | 838        |    27.8  |
| reddit       | AUROC of prose-post count | nan        |    60.6  |
