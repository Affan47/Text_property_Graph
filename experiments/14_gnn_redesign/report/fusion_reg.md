# GN01 fusion baselines: Day-60 regression (stage F with stage B)

v5ad; folds 1-3, 8,053 assessment CVEs, 62 high; seeds 17, 29, 43, 59, 71. tabular = text zeroed; *_notab = tabular zeroed. View DM adds a has-a-Reddit-post flag through the source mask. Hits = positives within the first 403 reviews.

| view   | arm          |    rmse |   auroc |      ap |   hits_top403 |   rmse_sd_seeds |   median_epoch |
|:-------|:-------------|--------:|--------:|--------:|--------------:|----------------:|---------------:|
| D      | tabular      | 0.03617 |  0.8799 | 0.08242 |          27.8 |       0.0004725 |              5 |
| D      | pooled_notab | 0.03636 |  0.7275 | 0.03548 |          13   |       0.0002884 |              5 |
| D      | rgcn_notab   | 0.037   |  0.7387 | 0.04531 |          17   |       0.0009813 |              7 |
| D      | pooled       | 0.03659 |  0.8922 | 0.1062  |          33.8 |       0.001166  |             15 |
| D      | rgcn         | 0.03509 |  0.8843 | 0.1324  |          34   |       0.0004745 |              5 |
| DM     | tabular      | 0.03543 |  0.8929 | 0.1301  |          33.6 |       0.0004122 |             10 |
| DM     | pooled_notab | 0.03594 |  0.7591 | 0.0622  |          21.4 |       0.0001706 |              5 |
| DM     | rgcn_notab   | 0.0371  |  0.7723 | 0.07586 |          22.8 |       0.001687  |              8 |
| DM     | pooled       | 0.0357  |  0.9005 | 0.09969 |          32.6 |       0.0008371 |              7 |
| DM     | rgcn         | 0.03534 |  0.8818 | 0.1465  |          30.6 |       0.000596  |             12 |

## Primary contrasts (rmse; rule fixed 00:22 CET)

| contrast                            |   difference |     low |    high | reading                   |
|:------------------------------------|-------------:|--------:|--------:|:--------------------------|
| pooled (D) - tabular (D)            |       0.0004 | -0.0009 |  0.0021 | no established difference |
| rgcn (D) - tabular (D)              |      -0.0011 | -0.0021 | -0.0001 | better                    |
| rgcn_notab (D) - pooled_notab (D)   |       0.0006 | -0.0002 |  0.0019 | no established difference |
| pooled (DM) - tabular (DM)          |       0.0003 | -0.0007 |  0.0012 | no established difference |
| rgcn (DM) - tabular (DM)            |      -0.0001 | -0.0019 |  0.0016 | no established difference |
| rgcn_notab (DM) - pooled_notab (DM) |       0.0012 | -0.0007 |  0.0036 | no established difference |

## All contrasts (RMSE: negative favours the first arm; others: positive favours the first arm); 95% group x seed bootstrap

| primary   | contrast                            | metric      |   difference |     low |    high | reading                   |
|:----------|:------------------------------------|:------------|-------------:|--------:|--------:|:--------------------------|
| True      | pooled (D) - tabular (D)            | rmse        |       0.0004 | -0.0009 |  0.0021 | no established difference |
| False     | pooled (D) - tabular (D)            | auroc       |       0.0123 | -0.0191 |  0.0429 | no established difference |
| False     | pooled (D) - tabular (D)            | ap          |       0.0238 | -0.0270 |  0.0703 | no established difference |
| False     | pooled (D) - tabular (D)            | hits_top403 |       6.0000 | -1.0000 | 14.0000 | no established difference |
| True      | rgcn (D) - tabular (D)              | rmse        |      -0.0011 | -0.0021 | -0.0001 | better                    |
| False     | rgcn (D) - tabular (D)              | auroc       |       0.0044 | -0.0323 |  0.0358 | no established difference |
| False     | rgcn (D) - tabular (D)              | ap          |       0.0500 | -0.0034 |  0.1052 | no established difference |
| False     | rgcn (D) - tabular (D)              | hits_top403 |       6.2000 | -0.6000 | 13.8000 | no established difference |
| True      | rgcn_notab (D) - pooled_notab (D)   | rmse        |       0.0006 | -0.0002 |  0.0019 | no established difference |
| False     | rgcn_notab (D) - pooled_notab (D)   | auroc       |       0.0112 | -0.0454 |  0.0655 | no established difference |
| False     | rgcn_notab (D) - pooled_notab (D)   | ap          |       0.0098 | -0.0214 |  0.0434 | no established difference |
| False     | rgcn_notab (D) - pooled_notab (D)   | hits_top403 |       4.0000 | -2.8000 | 10.6000 | no established difference |
| False     | rgcn (D) - rgcn_notab (D)           | rmse        |      -0.0019 | -0.0035 | -0.0006 | better                    |
| False     | rgcn (D) - rgcn_notab (D)           | auroc       |       0.1456 |  0.1025 |  0.1921 | better                    |
| False     | rgcn (D) - rgcn_notab (D)           | ap          |       0.0871 |  0.0441 |  0.1447 | better                    |
| False     | rgcn (D) - rgcn_notab (D)           | hits_top403 |      17.0000 |  8.8000 | 26.2000 | better                    |
| False     | pooled (D) - pooled_notab (D)       | rmse        |       0.0002 | -0.0011 |  0.0021 | no established difference |
| False     | pooled (D) - pooled_notab (D)       | auroc       |       0.1647 |  0.1034 |  0.2326 | better                    |
| False     | pooled (D) - pooled_notab (D)       | ap          |       0.0707 |  0.0297 |  0.1252 | better                    |
| False     | pooled (D) - pooled_notab (D)       | hits_top403 |      20.8000 | 12.2000 | 30.0000 | better                    |
| True      | pooled (DM) - tabular (DM)          | rmse        |       0.0003 | -0.0007 |  0.0012 | no established difference |
| False     | pooled (DM) - tabular (DM)          | auroc       |       0.0075 | -0.0168 |  0.0330 | no established difference |
| False     | pooled (DM) - tabular (DM)          | ap          |      -0.0304 | -0.0772 |  0.0189 | no established difference |
| False     | pooled (DM) - tabular (DM)          | hits_top403 |      -1.0000 | -6.6000 |  5.4000 | no established difference |
| True      | rgcn (DM) - tabular (DM)            | rmse        |      -0.0001 | -0.0019 |  0.0016 | no established difference |
| False     | rgcn (DM) - tabular (DM)            | auroc       |      -0.0111 | -0.0478 |  0.0251 | no established difference |
| False     | rgcn (DM) - tabular (DM)            | ap          |       0.0165 | -0.0379 |  0.0822 | no established difference |
| False     | rgcn (DM) - tabular (DM)            | hits_top403 |      -3.0000 | -8.8000 |  3.0000 | no established difference |
| True      | rgcn_notab (DM) - pooled_notab (DM) | rmse        |       0.0012 | -0.0007 |  0.0036 | no established difference |
| False     | rgcn_notab (DM) - pooled_notab (DM) | auroc       |       0.0133 | -0.0388 |  0.0660 | no established difference |
| False     | rgcn_notab (DM) - pooled_notab (DM) | ap          |       0.0137 | -0.0436 |  0.0701 | no established difference |
| False     | rgcn_notab (DM) - pooled_notab (DM) | hits_top403 |       1.4000 | -8.4000 | 11.2000 | no established difference |
| False     | rgcn (DM) - rgcn_notab (DM)         | rmse        |      -0.0018 | -0.0038 |  0.0000 | no established difference |
| False     | rgcn (DM) - rgcn_notab (DM)         | auroc       |       0.1095 |  0.0559 |  0.1654 | better                    |
| False     | rgcn (DM) - rgcn_notab (DM)         | ap          |       0.0707 |  0.0161 |  0.1327 | better                    |
| False     | rgcn (DM) - rgcn_notab (DM)         | hits_top403 |       7.8000 |  0.0000 | 16.2000 | better                    |
| False     | pooled (DM) - pooled_notab (DM)     | rmse        |      -0.0002 | -0.0013 |  0.0011 | no established difference |
| False     | pooled (DM) - pooled_notab (DM)     | auroc       |       0.1414 |  0.0880 |  0.1997 | better                    |
| False     | pooled (DM) - pooled_notab (DM)     | ap          |       0.0375 | -0.0167 |  0.0926 | no established difference |
| False     | pooled (DM) - pooled_notab (DM)     | hits_top403 |      11.2000 |  3.6000 | 19.2000 | better                    |
| False     | tabular (DM) - tabular (D)          | rmse        |      -0.0007 | -0.0015 | -0.0000 | better                    |
| False     | tabular (DM) - tabular (D)          | auroc       |       0.0131 | -0.0040 |  0.0302 | no established difference |
| False     | tabular (DM) - tabular (D)          | ap          |       0.0476 |  0.0103 |  0.0831 | better                    |
| False     | tabular (DM) - tabular (D)          | hits_top403 |       5.8000 |  1.2000 | 10.6000 | better                    |
