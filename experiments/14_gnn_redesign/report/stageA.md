# GN01 stage A: GNN screening (folds 1-2, 5,358 assessment CVEs, 41 high; seeds 17, 29, 43; v5ad graphs)

Mean of per-seed metrics. AUROC/AP rank Day-60 EPSS >= 0.1.

| view   | arm       |     rmse |   auroc |       ap |   params |   median_epoch |   median_fit_s |
|:-------|:----------|---------:|--------:|---------:|---------:|---------------:|---------------:|
| D      | pooled    | 0.036244 | 0.91734 | 0.11591  |    28705 |           12.5 |         65.391 |
| D      | orig      | 0.035359 | 0.88162 | 0.12191  |    49921 |           15   |        376.72  |
| D      | nodes     | 0.035466 | 0.8713  | 0.093644 |    36610 |            5   |        171.84  |
| D      | mpnn_mean | 0.034975 | 0.87537 | 0.11652  |    76066 |           11.5 |        844.81  |
| D      | rgcn      | 0.033764 | 0.8992  | 0.13659  |    55882 |            3.5 |        667.46  |
| D      | attn      | 0.035221 | 0.90261 | 0.12787  |    73090 |           11   |        723.04  |
| D      | sage      | 0.035105 | 0.8815  | 0.092015 |    46114 |            8   |        319.63  |
| DM     | pooled    | 0.034714 | 0.90474 | 0.098174 |    28705 |           10.5 |         85.911 |
| DM     | orig      | 0.034696 | 0.90774 | 0.1266   |    49921 |           10.5 |        562.13  |
| DM     | nodes     | 0.033752 | 0.88452 | 0.18965  |    36610 |            6.5 |        274.36  |
| DM     | mpnn_mean | 0.034151 | 0.88993 | 0.18561  |    76066 |            6.5 |       1404.1   |
| DM     | rgcn      | 0.034082 | 0.88895 | 0.16358  |    55882 |            7   |       1224.2   |
| DM     | attn      | 0.034346 | 0.87759 | 0.21448  |    73090 |            6.5 |       1345.9   |
| DM     | sage      | 0.033377 | 0.88278 | 0.22485  |    46114 |            5.5 |        467.55  |

## Decision (rule fixed 21:42 CET): mean rank of the four GNN types over D/DM x RMSE/AUROC/AP

| arm       |   mean_rank |   params |
|:----------|------------:|---------:|
| rgcn      |        2    | 5.59e+04 |
| sage      |        2.5  | 4.61e+04 |
| mpnn_mean |        2.67 | 7.61e+04 |
| attn      |        2.83 | 7.31e+04 |

**Winner: rgcn** (goes to stage B).

## Paired differences (descriptive): negative RMSE / positive AUROC, AP favour the first arm; 95% group x seed bootstrap

| view   | contrast           | metric   |   difference |         low |        high |
|:-------|:-------------------|:---------|-------------:|------------:|------------:|
| D      | mpnn_mean - nodes  | rmse     |  -0.00049068 | -0.0022743  |  0.00068408 |
| D      | mpnn_mean - nodes  | auroc    |   0.0040658  | -0.023843   |  0.029047   |
| D      | mpnn_mean - nodes  | ap       |   0.022878   | -0.030135   |  0.10182    |
| D      | mpnn_mean - pooled | rmse     |  -0.0012689  | -0.0044671  |  0.0011004  |
| D      | mpnn_mean - pooled | auroc    |  -0.041978   | -0.090346   | -0.00076997 |
| D      | mpnn_mean - pooled | ap       |   0.00061481 | -0.081747   |  0.083188   |
| D      | mpnn_mean - orig   | rmse     |  -0.0003843  | -0.0025253  |  0.0019216  |
| D      | mpnn_mean - orig   | auroc    |  -0.0062539  | -0.060615   |  0.043868   |
| D      | mpnn_mean - orig   | ap       |  -0.0053844  | -0.12308    |  0.086709   |
| D      | rgcn - nodes       | rmse     |  -0.0017021  | -0.0030417  | -0.00063089 |
| D      | rgcn - nodes       | auroc    |   0.027904   |  0.0029569  |  0.056579   |
| D      | rgcn - nodes       | ap       |   0.042949   | -0.029508   |  0.11836    |
| D      | rgcn - pooled      | rmse     |  -0.0024803  | -0.0054869  | -0.00060669 |
| D      | rgcn - pooled      | auroc    |  -0.018139   | -0.0601     |  0.012356   |
| D      | rgcn - pooled      | ap       |   0.020685   | -0.037113   |  0.084224   |
| D      | rgcn - orig        | rmse     |  -0.0015958  | -0.0031184  |  5.2852e-05 |
| D      | rgcn - orig        | auroc    |   0.017584   | -0.020401   |  0.064765   |
| D      | rgcn - orig        | ap       |   0.014686   | -0.088684   |  0.092651   |
| D      | attn - nodes       | rmse     |  -0.00024471 | -0.001617   |  0.0010759  |
| D      | attn - nodes       | auroc    |   0.031315   | -0.0015456  |  0.07141    |
| D      | attn - nodes       | ap       |   0.034222   | -0.006384   |  0.086239   |
| D      | attn - pooled      | rmse     |  -0.0010229  | -0.0046609  |  0.0017178  |
| D      | attn - pooled      | auroc    |  -0.014728   | -0.070122   |  0.032855   |
| D      | attn - pooled      | ap       |   0.011959   | -0.062613   |  0.088481   |
| D      | attn - orig        | rmse     |  -0.00013833 | -0.0018869  |  0.0016904  |
| D      | attn - orig        | auroc    |   0.020996   | -0.031424   |  0.077537   |
| D      | attn - orig        | ap       |   0.00596    | -0.10541    |  0.085093   |
| D      | sage - nodes       | rmse     |  -0.00036108 | -0.0020916  |  0.0011554  |
| D      | sage - nodes       | auroc    |   0.0102     | -0.020032   |  0.044686   |
| D      | sage - nodes       | ap       |  -0.0016287  | -0.053287   |  0.037388   |
| D      | sage - pooled      | rmse     |  -0.0011393  | -0.0051054  |  0.00175    |
| D      | sage - pooled      | auroc    |  -0.035843   | -0.085586   | -0.00019334 |
| D      | sage - pooled      | ap       |  -0.023892   | -0.093922   |  0.026071   |
| D      | sage - orig        | rmse     |  -0.0002547  | -0.0023596  |  0.0023776  |
| D      | sage - orig        | auroc    |  -0.00011927 | -0.046302   |  0.052709   |
| D      | sage - orig        | ap       |  -0.029891   | -0.14237    |  0.041774   |
| D      | nodes - pooled     | rmse     |  -0.00077821 | -0.0042861  |  0.0016374  |
| D      | nodes - pooled     | auroc    |  -0.046043   | -0.09325    | -0.0095499  |
| D      | nodes - pooled     | ap       |  -0.022263   | -0.089024   |  0.046884   |
| DM     | mpnn_mean - nodes  | rmse     |   0.00039949 | -0.0016171  |  0.0021087  |
| DM     | mpnn_mean - nodes  | auroc    |   0.0054083  | -0.029888   |  0.039771   |
| DM     | mpnn_mean - nodes  | ap       |  -0.0040404  | -0.074816   |  0.077645   |
| DM     | mpnn_mean - pooled | rmse     |  -0.00056282 | -0.0037304  |  0.0018849  |
| DM     | mpnn_mean - pooled | auroc    |  -0.014808   | -0.049738   |  0.020166   |
| DM     | mpnn_mean - pooled | ap       |   0.087436   |  0.00031981 |  0.19792    |
| DM     | mpnn_mean - orig   | rmse     |  -0.00054497 | -0.0026497  |  0.0013391  |
| DM     | mpnn_mean - orig   | auroc    |  -0.017805   | -0.048684   |  0.010854   |
| DM     | mpnn_mean - orig   | ap       |   0.05901    | -0.025716   |  0.14823    |
| DM     | rgcn - nodes       | rmse     |   0.00033012 | -0.0013919  |  0.0019179  |
| DM     | rgcn - nodes       | auroc    |   0.0044282  | -0.026741   |  0.039355   |
| DM     | rgcn - nodes       | ap       |  -0.026073   | -0.12243    |  0.069039   |
| DM     | rgcn - pooled      | rmse     |  -0.00063218 | -0.0032398  |  0.0015755  |
| DM     | rgcn - pooled      | auroc    |  -0.015788   | -0.046971   |  0.015132   |
| DM     | rgcn - pooled      | ap       |   0.065403   | -0.034016   |  0.16903    |
| DM     | rgcn - orig        | rmse     |  -0.00061433 | -0.0021989  |  0.00081832 |
| DM     | rgcn - orig        | auroc    |  -0.018785   | -0.049396   |  0.013351   |
| DM     | rgcn - orig        | ap       |   0.036978   | -0.073287   |  0.13265    |
| DM     | attn - nodes       | rmse     |   0.00059392 | -0.00086449 |  0.0024708  |
| DM     | attn - nodes       | auroc    |  -0.0069374  | -0.06429    |  0.032225   |
| DM     | attn - nodes       | ap       |   0.024827   | -0.059364   |  0.10096    |
| DM     | attn - pooled      | rmse     |  -0.00036838 | -0.0027632  |  0.0022844  |
| DM     | attn - pooled      | auroc    |  -0.027153   | -0.098847   |  0.029814   |
| DM     | attn - pooled      | ap       |   0.1163     |  0.031857   |  0.20369    |
| DM     | attn - orig        | rmse     |  -0.00035053 | -0.0020473  |  0.0015489  |
| DM     | attn - orig        | auroc    |  -0.03015    | -0.087785   |  0.0086916  |
| DM     | attn - orig        | ap       |   0.087878   | -0.0075596  |  0.18524    |
| DM     | sage - nodes       | rmse     |  -0.00037543 | -0.0014681  |  0.00074387 |
| DM     | sage - nodes       | auroc    |  -0.0017416  | -0.059285   |  0.034257   |
| DM     | sage - nodes       | ap       |   0.0352     | -0.046434   |  0.12276    |
| DM     | sage - pooled      | rmse     |  -0.0013377  | -0.003467   |  0.00037934 |
| DM     | sage - pooled      | auroc    |  -0.021957   | -0.076123   |  0.013379   |
| DM     | sage - pooled      | ap       |   0.12668    |  0.035687   |  0.23234    |
| DM     | sage - orig        | rmse     |  -0.0013199  | -0.0028527  |  6.8036e-05 |
| DM     | sage - orig        | auroc    |  -0.024954   | -0.084778   |  0.018862   |
| DM     | sage - orig        | ap       |   0.09825    |  0.001344   |  0.20383    |
| DM     | nodes - pooled     | rmse     |  -0.0009623  | -0.0027628  |  0.00035068 |
| DM     | nodes - pooled     | auroc    |  -0.020216   | -0.05712    |  0.01668    |
| DM     | nodes - pooled     | ap       |   0.091476   |  0.02082    |  0.17745    |

## Knockout at inference (best weights; edge family removed from the assessment graphs)

| view   | arm       | removed           |   spearman_full_vs_removed |   auroc_change |   ap_change |
|:-------|:----------|:------------------|---------------------------:|---------------:|------------:|
| D      | orig      | all_edges         |                     0.9877 |     -0.004621  |  -0.009249  |
| D      | orig      | hierarchy         |                     0.9972 |     -0.000711  |  -0.0006995 |
| D      | orig      | sequence          |                     0.9994 |      0.0006223 |   0.001718  |
| D      | orig      | syntax            |                     0.9994 |      0.0005367 |  -0.001487  |
| D      | orig      | roles             |                     0.9995 |      0.0002294 |   0.0001741 |
| D      | orig      | discourse         |                     0.9996 |     -0.0006437 |   0.0008898 |
| D      | orig      | security_concepts |                     0.9977 |     -0.002421  |  -0.006355  |
| D      | mpnn_mean | all_edges         |                     0.8899 |     -0.0444    |  -0.001795  |
| D      | mpnn_mean | hierarchy         |                     0.988  |     -0.006191  |  -0.0005351 |
| D      | mpnn_mean | sequence          |                     0.9993 |     -0.002193  |  -0.001179  |
| D      | mpnn_mean | syntax            |                     0.9998 |     -0.0008379 |  -0.0005321 |
| D      | mpnn_mean | roles             |                     1      |     -5.963e-05 |   0.0001944 |
| D      | mpnn_mean | discourse         |                     1      |      3.823e-05 |   0.0002818 |
| D      | mpnn_mean | security_concepts |                     0.9916 |     -0.004216  |  -0.008176  |
| D      | rgcn      | all_edges         |                     0.9324 |     -0.02189   |  -0.01556   |
| D      | rgcn      | hierarchy         |                     0.9938 |      0.000208  |  -0.001288  |
| D      | rgcn      | sequence          |                     0.9991 |     -5.505e-05 |   0.0003789 |
| D      | rgcn      | syntax            |                     0.9984 |     -0.0004908 |  -0.005736  |
| D      | rgcn      | roles             |                     0.9999 |     -5.963e-05 |  -0.002993  |
| D      | rgcn      | discourse         |                     0.9999 |      0.0001651 |  -0.002339  |
| D      | rgcn      | security_concepts |                     0.9447 |     -0.01672   |  -0.02089   |
| D      | attn      | all_edges         |                     0.9013 |     -0.001498  |   0.01162   |
| D      | attn      | hierarchy         |                     0.98   |      0.002145  |   0.004213  |
| D      | attn      | sequence          |                     0.9999 |     -7.34e-05  |  -0.0001723 |
| D      | attn      | syntax            |                     0.9995 |     -5.81e-05  |   3.841e-05 |
| D      | attn      | roles             |                     0.9998 |      0.0001514 |   6.337e-05 |
| D      | attn      | discourse         |                     1      |     -2.905e-05 |   0.0004674 |
| D      | attn      | security_concepts |                     0.9746 |     -0.005324  |  -0.01723   |
| D      | sage      | all_edges         |                     0.9007 |     -0.01563   |   0.0149    |
| D      | sage      | hierarchy         |                     0.9936 |     -0.001716  |  -0.0009938 |
| D      | sage      | sequence          |                     0.9998 |     -0.000104  |  -0.00025   |
| D      | sage      | syntax            |                     0.9999 |      0.0001498 |   0.0001925 |
| D      | sage      | roles             |                     0.9999 |      1.682e-05 |   4.484e-05 |
| D      | sage      | discourse         |                     1      |     -1.376e-05 |  -7.846e-05 |
| D      | sage      | security_concepts |                     0.999  |     -0.0001284 |   0.001915  |
| DM     | orig      | all_edges         |                     0.9506 |     -0.03707   |  -0.03972   |
| DM     | orig      | hierarchy         |                     0.9915 |     -0.006818  |  -0.02213   |
| DM     | orig      | sequence          |                     0.9994 |     -0.0002706 |   0.001736  |
| DM     | orig      | syntax            |                     0.9993 |     -0.0002278 |   0.003612  |
| DM     | orig      | roles             |                     0.9993 |     -0.0005505 |  -0.002341  |
| DM     | orig      | discourse         |                     0.9999 |     -0.0005719 |  -0.000795  |
| DM     | orig      | security_concepts |                     0.9987 |     -0.001642  |  -0.0004091 |
| DM     | mpnn_mean | all_edges         |                     0.8123 |     -0.02514   |  -0.01176   |
| DM     | mpnn_mean | hierarchy         |                     0.9651 |     -0.008543  |   0.003067  |
| DM     | mpnn_mean | sequence          |                     0.9983 |     -0.002957  |   0.001684  |
| DM     | mpnn_mean | syntax            |                     0.9999 |     -0.0008211 |   0.0003503 |
| DM     | mpnn_mean | roles             |                     0.9987 |      0.00183   |  -0.0002754 |
| DM     | mpnn_mean | discourse         |                     0.9995 |     -0.0003471 |  -0.0007233 |
| DM     | mpnn_mean | security_concepts |                     0.9732 |     -0.0004572 |  -0.002582  |
| DM     | rgcn      | all_edges         |                     0.9307 |     -0.02028   |  -0.002265  |
| DM     | rgcn      | hierarchy         |                     0.9818 |     -0.001468  |   0.009277  |
| DM     | rgcn      | sequence          |                     0.9962 |     -0.002365  |   0.006345  |
| DM     | rgcn      | syntax            |                     0.9921 |     -0.0007294 |   0.00946   |
| DM     | rgcn      | roles             |                     0.9993 |     -0.0006835 |  -0.005385  |
| DM     | rgcn      | discourse         |                     0.9995 |     -0.0003349 |  -0.001791  |
| DM     | rgcn      | security_concepts |                     0.9686 |     -0.01264   |  -0.0185    |
| DM     | attn      | all_edges         |                     0.9332 |     -0.05867   |  -0.062     |
| DM     | attn      | hierarchy         |                     0.9906 |     -0.007402  |   0.00149   |
| DM     | attn      | sequence          |                     0.9998 |      0.0003807 |  -0.0004599 |
| DM     | attn      | syntax            |                     0.9997 |      0.0005184 |   0.002951  |
| DM     | attn      | roles             |                     0.9992 |     -0.0006651 |  -0.00138   |
| DM     | attn      | discourse         |                     0.9999 |     -0.0002202 |  -0.0003456 |
| DM     | attn      | security_concepts |                     0.9914 |     -0.01339   |  -0.02845   |
| DM     | sage      | all_edges         |                     0.9518 |     -0.009575  |   7.014e-06 |
| DM     | sage      | hierarchy         |                     0.9903 |      0.0002813 |   0.001245  |
| DM     | sage      | sequence          |                     0.9999 |     -0.0002401 |   0.0008296 |
| DM     | sage      | syntax            |                     1      |     -4.128e-05 |   0.0006267 |
| DM     | sage      | roles             |                     0.9999 |     -7.951e-05 |  -0.002893  |
| DM     | sage      | discourse         |                     1      |      4.587e-06 |  -9.767e-05 |
| DM     | sage      | security_concepts |                     0.9982 |     -1.529e-05 |  -0.00211   |

## Text-volume check: Spearman correlation of predictions with log node count

| view   | arm       |   spearman_pred_vs_log_nodes |
|:-------|:----------|-----------------------------:|
| D      | pooled    |                       0.0572 |
| D      | orig      |                       0.108  |
| D      | nodes     |                       0.126  |
| D      | mpnn_mean |                       0.0887 |
| D      | rgcn      |                       0.163  |
| D      | attn      |                       0.199  |
| D      | sage      |                       0.133  |
| D      | (target)  |                       0.145  |
| DM     | pooled    |                      -0.101  |
| DM     | orig      |                      -0.0532 |
| DM     | nodes     |                       0.079  |
| DM     | mpnn_mean |                       0.114  |
| DM     | rgcn      |                       0.167  |
| DM     | attn      |                       0.0811 |
| DM     | sage      |                       0.0887 |
| DM     | (target)  |                       0.202  |
