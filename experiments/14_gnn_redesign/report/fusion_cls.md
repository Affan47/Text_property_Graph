# GN01 fusion baselines: Day-60 EPSS >= 0.1, BCE head (stage F2 with T2)

v5ad; folds 1-3, 8,053 assessment CVEs, 62 high; seeds 17, 29, 43, 59, 71. tabular = text zeroed; *_notab = tabular zeroed. View DM adds a has-a-Reddit-post flag through the source mask. Hits = positives within the first 403 reviews.

| view   | arm          |      ap |   auroc |   hits_top403 |   ap_sd_seeds |   median_epoch |
|:-------|:-------------|--------:|--------:|--------------:|--------------:|---------------:|
| D      | tabular      | 0.09283 |  0.9027 |          33.2 |      0.0185   |              5 |
| D      | pooled_notab | 0.03181 |  0.7838 |          15.6 |      0.004025 |              9 |
| D      | rgcn_notab   | 0.04434 |  0.7857 |          20.4 |      0.01018  |              4 |
| D      | pooled       | 0.08572 |  0.9113 |          33.4 |      0.01157  |              6 |
| D      | rgcn         | 0.07824 |  0.9074 |          30.8 |      0.008005 |              4 |
| DM     | tabular      | 0.1108  |  0.9057 |          35.2 |      0.01345  |              6 |
| DM     | pooled_notab | 0.03549 |  0.7881 |          17.4 |      0.007137 |              6 |
| DM     | rgcn_notab   | 0.05021 |  0.8125 |          21.6 |      0.00723  |              3 |
| DM     | pooled       | 0.08722 |  0.9015 |          33.4 |      0.008917 |              6 |
| DM     | rgcn         | 0.1272  |  0.9225 |          35.6 |      0.03416  |              4 |

## Primary contrasts (ap; rule fixed 00:22 CET)

| contrast                            |   difference |     low |   high | reading                   |
|:------------------------------------|-------------:|--------:|-------:|:--------------------------|
| pooled (D) - tabular (D)            |      -0.0071 | -0.0598 | 0.0322 | no established difference |
| rgcn (D) - tabular (D)              |      -0.0146 | -0.0730 | 0.0321 | no established difference |
| rgcn_notab (D) - pooled_notab (D)   |       0.0125 | -0.0016 | 0.0387 | no established difference |
| pooled (DM) - tabular (DM)          |      -0.0236 | -0.0750 | 0.0161 | no established difference |
| rgcn (DM) - tabular (DM)            |       0.0164 | -0.0415 | 0.0706 | no established difference |
| rgcn_notab (DM) - pooled_notab (DM) |       0.0147 | -0.0096 | 0.0440 | no established difference |

## All contrasts (RMSE: negative favours the first arm; others: positive favours the first arm); 95% group x seed bootstrap

| primary   | contrast                            | metric      |   difference |      low |    high | reading                   |
|:----------|:------------------------------------|:------------|-------------:|---------:|--------:|:--------------------------|
| True      | pooled (D) - tabular (D)            | ap          |      -0.0071 |  -0.0598 |  0.0322 | no established difference |
| False     | pooled (D) - tabular (D)            | auroc       |       0.0086 |  -0.0172 |  0.0339 | no established difference |
| False     | pooled (D) - tabular (D)            | hits_top403 |       0.2000 |  -6.6000 |  7.6000 | no established difference |
| True      | rgcn (D) - tabular (D)              | ap          |      -0.0146 |  -0.0730 |  0.0321 | no established difference |
| False     | rgcn (D) - tabular (D)              | auroc       |       0.0048 |  -0.0207 |  0.0301 | no established difference |
| False     | rgcn (D) - tabular (D)              | hits_top403 |      -2.4000 | -10.6000 |  5.4000 | no established difference |
| True      | rgcn_notab (D) - pooled_notab (D)   | ap          |       0.0125 |  -0.0016 |  0.0387 | no established difference |
| False     | rgcn_notab (D) - pooled_notab (D)   | auroc       |       0.0018 |  -0.0457 |  0.0474 | no established difference |
| False     | rgcn_notab (D) - pooled_notab (D)   | hits_top403 |       4.8000 |  -0.4000 | 10.2000 | no established difference |
| False     | rgcn (D) - rgcn_notab (D)           | ap          |       0.0339 |   0.0078 |  0.0668 | better                    |
| False     | rgcn (D) - rgcn_notab (D)           | auroc       |       0.1218 |   0.0819 |  0.1668 | better                    |
| False     | rgcn (D) - rgcn_notab (D)           | hits_top403 |      10.4000 |   4.2000 | 18.0000 | better                    |
| False     | pooled (D) - pooled_notab (D)       | ap          |       0.0539 |   0.0292 |  0.0915 | better                    |
| False     | pooled (D) - pooled_notab (D)       | auroc       |       0.1275 |   0.0890 |  0.1706 | better                    |
| False     | pooled (D) - pooled_notab (D)       | hits_top403 |      17.8000 |  10.4000 | 26.6000 | better                    |
| True      | pooled (DM) - tabular (DM)          | ap          |      -0.0236 |  -0.0750 |  0.0161 | no established difference |
| False     | pooled (DM) - tabular (DM)          | auroc       |      -0.0042 |  -0.0410 |  0.0248 | no established difference |
| False     | pooled (DM) - tabular (DM)          | hits_top403 |      -1.8000 |  -8.4000 |  5.2000 | no established difference |
| True      | rgcn (DM) - tabular (DM)            | ap          |       0.0164 |  -0.0415 |  0.0706 | no established difference |
| False     | rgcn (DM) - tabular (DM)            | auroc       |       0.0168 |  -0.0069 |  0.0405 | no established difference |
| False     | rgcn (DM) - tabular (DM)            | hits_top403 |       0.4000 |  -6.4000 |  7.0000 | no established difference |
| True      | rgcn_notab (DM) - pooled_notab (DM) | ap          |       0.0147 |  -0.0096 |  0.0440 | no established difference |
| False     | rgcn_notab (DM) - pooled_notab (DM) | auroc       |       0.0245 |  -0.0226 |  0.0687 | no established difference |
| False     | rgcn_notab (DM) - pooled_notab (DM) | hits_top403 |       4.2000 |  -2.4000 | 11.2000 | no established difference |
| False     | rgcn (DM) - rgcn_notab (DM)         | ap          |       0.0770 |   0.0341 |  0.1388 | better                    |
| False     | rgcn (DM) - rgcn_notab (DM)         | auroc       |       0.1100 |   0.0681 |  0.1556 | better                    |
| False     | rgcn (DM) - rgcn_notab (DM)         | hits_top403 |      14.0000 |   7.0000 | 22.2000 | better                    |
| False     | pooled (DM) - pooled_notab (DM)     | ap          |       0.0517 |   0.0288 |  0.0918 | better                    |
| False     | pooled (DM) - pooled_notab (DM)     | auroc       |       0.1134 |   0.0647 |  0.1631 | better                    |
| False     | pooled (DM) - pooled_notab (DM)     | hits_top403 |      16.0000 |   8.2000 | 25.4000 | better                    |
| False     | tabular (DM) - tabular (D)          | ap          |       0.0180 |  -0.0013 |  0.0462 | no established difference |
| False     | tabular (DM) - tabular (D)          | auroc       |       0.0030 |  -0.0085 |  0.0103 | no established difference |
| False     | tabular (DM) - tabular (D)          | hits_top403 |       2.0000 |  -0.4000 |  5.2000 | no established difference |
