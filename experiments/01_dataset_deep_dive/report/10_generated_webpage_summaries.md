## 10. Generated webpage summaries

Multisource generated webpage summaries ("failure wording" is a crude marker for refusals or blocked pages):

| role       |       CVEs |   GitHub summary % |   other summary % |   median G chars |   median N chars |   G failure wording % |   N failure wording % |
|:-----------|-----------:|-------------------:|------------------:|-----------------:|-----------------:|----------------------:|----------------------:|
| outside    |   1.67e+03 |               19.6 |              71.4 |         1.5e+03  |              872 |                  7.34 |                  5.04 |
| test       | 651        |               31.5 |              69.4 |         1.47e+03 |              868 |                  4.39 |                  5.09 |
| train      |   2.55e+03 |               21.1 |              70.2 |         1.47e+03 |              884 |                  3.72 |                  6.71 |
| validation |   1.1e+03  |               18.2 |              67.8 |         1.5e+03  |              823 |                  5.97 |                  3.87 |

Reddit summary overlay coverage:

| role       |       CVEs |   overlay G % |   overlay N % |
|:-----------|-----------:|--------------:|--------------:|
| outside    |   1.58e+04 |         0     |           0   |
| test       |   3.98e+03 |         0     |           0   |
| train      |   2.42e+04 |         0.731 |           2.2 |
| validation | 972        |         0     |           0   |

Multisource non-test high rate: with any summary 4.90%, without 1.98%.
