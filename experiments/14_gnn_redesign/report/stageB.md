# GN01 stage B: confirmation of rgcn (folds 1-3, 8,053 assessment CVEs, 62 high; seeds 17, 29, 43, 59, 71)

Mean of per-seed metrics. RMSE is the primary metric; AUROC/AP rank Day-60 EPSS >= 0.1. v5 = rebuilt v5ad graphs.

| scope     | graphs   | view   | arm           |     rmse |   auroc |       ap |   rmse_sd_seeds |   params |   median_epoch |
|:----------|:---------|:-------|:--------------|---------:|--------:|---------:|----------------:|---------:|---------------:|
| folds 1-3 | v5       | D      | rgcn          | 0.035085 | 0.88431 | 0.13238  |      0.00047452 |    55882 |              5 |
| folds 1-3 | v5       | D      | rgcn_shuffled | 0.035727 | 0.87728 | 0.1114   |      0.00077835 |    55882 |              5 |
| folds 1-3 | v5       | D      | nodes         | 0.03641  | 0.86518 | 0.083461 |      0.00055266 |    36610 |              9 |
| folds 1-3 | v5       | D      | pooled        | 0.036587 | 0.89218 | 0.10621  |      0.0011658  |    28705 |             15 |
| folds 1-3 | v5       | D      | orig          | 0.036169 | 0.88216 | 0.10426  |      0.00063065 |    49921 |             13 |
| folds 1-3 | v5       | DM     | rgcn          | 0.035342 | 0.88182 | 0.14651  |      0.00059599 |    55882 |             12 |
| folds 1-3 | v5       | DM     | rgcn_shuffled | 0.03488  | 0.88941 | 0.16497  |      0.00084522 |    55882 |             10 |
| folds 1-3 | v5       | DM     | nodes         | 0.036413 | 0.87719 | 0.13923  |      0.0018269  |    36610 |              8 |
| folds 1-3 | v5       | DM     | pooled        | 0.035703 | 0.90048 | 0.099693 |      0.00083711 |    28705 |              7 |
| folds 1-3 | v5       | DM     | orig          | 0.035534 | 0.89174 | 0.1123   |      0.00045797 |    49921 |              8 |
| folds 1-3 | v3       | D      | rgcn          | 0.035939 | 0.88154 | 0.11234  |      0.00079966 |    55882 |             10 |
| folds 1-3 | v3       | D      | rgcn_shuffled | 0.03675  | 0.87413 | 0.093515 |      0.001083   |    55882 |             12 |
| folds 1-3 | v3       | D      | nodes         | 0.036159 | 0.87373 | 0.10161  |      0.00145    |    36610 |             12 |
| folds 1-3 | v3       | D      | pooled        | 0.036594 | 0.88812 | 0.1057   |      0.0011615  |    28705 |             15 |
| folds 1-3 | v3       | D      | orig          | 0.036344 | 0.88587 | 0.1128   |      0.00064773 |    49921 |             15 |
| folds 1-3 | v3       | DM     | rgcn          | 0.03592  | 0.87428 | 0.15018  |      0.00082839 |    55882 |              8 |
| folds 1-3 | v3       | DM     | rgcn_shuffled | 0.036035 | 0.87377 | 0.12843  |      0.0011962  |    55882 |              8 |
| folds 1-3 | v3       | DM     | nodes         | 0.035293 | 0.88532 | 0.1894   |      0.00067691 |    36610 |              9 |
| folds 1-3 | v3       | DM     | pooled        | 0.035702 | 0.90049 | 0.099725 |      0.00083704 |    28705 |              7 |
| folds 1-3 | v3       | DM     | orig          | 0.036491 | 0.88348 | 0.087283 |      0.00051051 |    49921 |              8 |
| fold 3    | v5       | D      | rgcn          | 0.037522 | 0.8888  | 0.14992  |      0.00092268 |    55882 |              5 |
| fold 3    | v5       | D      | rgcn_shuffled | 0.038119 | 0.87868 | 0.14012  |      0.0013164  |    55882 |              5 |
| fold 3    | v5       | D      | nodes         | 0.038234 | 0.8678  | 0.081059 |      0.00036503 |    36610 |              9 |
| fold 3    | v5       | D      | pooled        | 0.037605 | 0.86571 | 0.13016  |      0.00037115 |    28705 |             15 |
| fold 3    | v5       | D      | orig          | 0.037857 | 0.88499 | 0.12193  |      0.00046315 |    49921 |             13 |
| fold 3    | v5       | DM     | rgcn          | 0.037899 | 0.87253 | 0.12932  |      0.0016143  |    55882 |             12 |
| fold 3    | v5       | DM     | rgcn_shuffled | 0.037415 | 0.87553 | 0.15052  |      0.0017501  |    55882 |             10 |
| fold 3    | v5       | DM     | nodes         | 0.040451 | 0.89523 | 0.12889  |      0.0021026  |    36610 |              8 |
| fold 3    | v5       | DM     | pooled        | 0.037052 | 0.90656 | 0.15541  |      0.00036095 |    28705 |              7 |
| fold 3    | v5       | DM     | orig          | 0.037178 | 0.90601 | 0.14471  |      0.00081572 |    49921 |              8 |
| fold 3    | v3       | D      | rgcn          | 0.038187 | 0.88501 | 0.11101  |      0.00033582 |    55882 |             10 |
| fold 3    | v3       | D      | rgcn_shuffled | 0.038293 | 0.88054 | 0.10819  |      0.00050723 |    55882 |             12 |
| fold 3    | v3       | D      | nodes         | 0.039819 | 0.86353 | 0.095022 |      0.0030778  |    36610 |             12 |
| fold 3    | v3       | D      | pooled        | 0.037638 | 0.85927 | 0.12496  |      0.00042963 |    28705 |             15 |
| fold 3    | v3       | D      | orig          | 0.03822  | 0.87951 | 0.11309  |      0.00060669 |    49921 |             15 |
| fold 3    | v3       | DM     | rgcn          | 0.039483 | 0.90097 | 0.12509  |      0.0025649  |    55882 |              8 |
| fold 3    | v3       | DM     | rgcn_shuffled | 0.039473 | 0.87868 | 0.12414  |      0.0015853  |    55882 |              8 |
| fold 3    | v3       | DM     | nodes         | 0.036982 | 0.8932  | 0.17272  |      0.001667   |    36610 |              9 |
| fold 3    | v3       | DM     | pooled        | 0.037052 | 0.90656 | 0.15541  |      0.00036095 |    28705 |              7 |
| fold 3    | v3       | DM     | orig          | 0.037325 | 0.91164 | 0.15821  |      0.00038197 |    49921 |              8 |

## Primary contrasts (RMSE; v5ad x D and v5ad x DM; rule fixed 21:56 CET)

| graphs   | view   | contrast      |   difference |        low |        high | reading                   |
|:---------|:-------|:--------------|-------------:|-----------:|------------:|:--------------------------|
| v5       | D      | rgcn - nodes  |  -0.0013253  | -0.00239   | -0.00025741 | better                    |
| v5       | D      | rgcn - pooled |  -0.001502   | -0.0029808 | -0.00046662 | better                    |
| v5       | DM     | rgcn - nodes  |  -0.001071   | -0.0035359 |  0.0011833  | no established difference |
| v5       | DM     | rgcn - pooled |  -0.00036055 | -0.0023099 |  0.0015385  | no established difference |

## All paired differences: negative RMSE / positive AUROC, AP favour the first arm; 95% group x seed bootstrap

| primary   | graphs   | view   | contrast             | metric   |   difference |        low |        high | reading                   |
|:----------|:---------|:-------|:---------------------|:---------|-------------:|-----------:|------------:|:--------------------------|
| True      | v5       | D      | rgcn - nodes         | rmse     |  -0.0013253  | -0.00239   | -0.00025741 | better                    |
| True      | v5       | D      | rgcn - nodes         | auroc    |   0.019134   | -0.0090587 |  0.04814    | no established difference |
| True      | v5       | D      | rgcn - nodes         | ap       |   0.048916   |  0.003071  |  0.10123    | better                    |
| True      | v5       | D      | rgcn - pooled        | rmse     |  -0.001502   | -0.0029808 | -0.00046662 | better                    |
| True      | v5       | D      | rgcn - pooled        | auroc    |  -0.0078689  | -0.035484  |  0.019529   | no established difference |
| True      | v5       | D      | rgcn - pooled        | ap       |   0.026167   | -0.013141  |  0.074045   | no established difference |
| False     | v5       | D      | rgcn - rgcn_shuffled | rmse     |  -0.00064239 | -0.0014187 |  6.2123e-06 | no established difference |
| False     | v5       | D      | rgcn - rgcn_shuffled | auroc    |   0.0070369  | -0.015953  |  0.030693   | no established difference |
| False     | v5       | D      | rgcn - rgcn_shuffled | ap       |   0.020974   | -0.019395  |  0.067055   | no established difference |
| False     | v5       | D      | rgcn - orig          | rmse     |  -0.001084   | -0.0021582 |  8.6441e-05 | no established difference |
| False     | v5       | D      | rgcn - orig          | auroc    |   0.0021496  | -0.030332  |  0.03388    | no established difference |
| False     | v5       | D      | rgcn - orig          | ap       |   0.028122   | -0.028525  |  0.081782   | no established difference |
| False     | v5       | D      | nodes - pooled       | rmse     |  -0.00017661 | -0.0018953 |  0.0011833  | no established difference |
| False     | v5       | D      | nodes - pooled       | auroc    |  -0.027003   | -0.054077  | -5.4502e-05 | worse                     |
| False     | v5       | D      | nodes - pooled       | ap       |  -0.022748   | -0.059041  |  0.016215   | no established difference |
| False     | v3       | D      | rgcn - nodes         | rmse     |  -0.00021912 | -0.0020285 |  0.0015568  | no established difference |
| False     | v3       | D      | rgcn - nodes         | auroc    |   0.0078116  | -0.028094  |  0.044245   | no established difference |
| False     | v3       | D      | rgcn - nodes         | ap       |   0.01073    | -0.036139  |  0.05508    | no established difference |
| False     | v3       | D      | rgcn - pooled        | rmse     |  -0.00065504 | -0.0018456 |  0.00039097 | no established difference |
| False     | v3       | D      | rgcn - pooled        | auroc    |  -0.0065751  | -0.041863  |  0.032574   | no established difference |
| False     | v3       | D      | rgcn - pooled        | ap       |   0.00664    | -0.033774  |  0.054134   | no established difference |
| False     | v3       | D      | rgcn - rgcn_shuffled | rmse     |  -0.00081061 | -0.0022128 |  0.00062966 | no established difference |
| False     | v3       | D      | rgcn - rgcn_shuffled | auroc    |   0.0074108  | -0.021898  |  0.040062   | no established difference |
| False     | v3       | D      | rgcn - rgcn_shuffled | ap       |   0.018829   | -0.010921  |  0.054927   | no established difference |
| False     | v3       | D      | rgcn - orig          | rmse     |  -0.000405   | -0.0017942 |  0.0009448  | no established difference |
| False     | v3       | D      | rgcn - orig          | auroc    |  -0.0043319  | -0.030269  |  0.023033   | no established difference |
| False     | v3       | D      | rgcn - orig          | ap       |  -0.00045371 | -0.035715  |  0.041937   | no established difference |
| False     | v3       | D      | nodes - pooled       | rmse     |  -0.00043591 | -0.0025297 |  0.0015031  | no established difference |
| False     | v3       | D      | nodes - pooled       | auroc    |  -0.014387   | -0.042529  |  0.016245   | no established difference |
| False     | v3       | D      | nodes - pooled       | ap       |  -0.0040896  | -0.047762  |  0.050357   | no established difference |
| False     | v5 - v3  | D      | rgcn: v5 - v3        | rmse     |  -0.00085433 | -0.002038  | -2.0868e-05 | better                    |
| False     | v5 - v3  | D      | rgcn: v5 - v3        | auroc    |   0.0027709  | -0.028357  |  0.03241    | no established difference |
| False     | v5 - v3  | D      | rgcn: v5 - v3        | ap       |   0.020033   | -0.030763  |  0.069664   | no established difference |
| True      | v5       | DM     | rgcn - nodes         | rmse     |  -0.001071   | -0.0035359 |  0.0011833  | no established difference |
| True      | v5       | DM     | rgcn - nodes         | auroc    |   0.0046298  | -0.026201  |  0.03629    | no established difference |
| True      | v5       | DM     | rgcn - nodes         | ap       |   0.0072814  | -0.064755  |  0.064693   | no established difference |
| True      | v5       | DM     | rgcn - pooled        | rmse     |  -0.00036055 | -0.0023099 |  0.0015385  | no established difference |
| True      | v5       | DM     | rgcn - pooled        | auroc    |  -0.018662   | -0.0471    |  0.0063784  | no established difference |
| True      | v5       | DM     | rgcn - pooled        | ap       |   0.04682    | -0.014591  |  0.11254    | no established difference |
| False     | v5       | DM     | rgcn - rgcn_shuffled | rmse     |   0.00046253 | -0.0010474 |  0.002021   | no established difference |
| False     | v5       | DM     | rgcn - rgcn_shuffled | auroc    |  -0.0075958  | -0.036104  |  0.018915   | no established difference |
| False     | v5       | DM     | rgcn - rgcn_shuffled | ap       |  -0.018456   | -0.075381  |  0.036057   | no established difference |
| False     | v5       | DM     | rgcn - orig          | rmse     |  -0.00019239 | -0.0019803 |  0.0014947  | no established difference |
| False     | v5       | DM     | rgcn - orig          | auroc    |  -0.0099245  | -0.039797  |  0.01802    | no established difference |
| False     | v5       | DM     | rgcn - orig          | ap       |   0.034211   | -0.030988  |  0.096004   | no established difference |
| False     | v5       | DM     | nodes - pooled       | rmse     |   0.00071042 | -0.0013613 |  0.003046   | no established difference |
| False     | v5       | DM     | nodes - pooled       | auroc    |  -0.023292   | -0.055065  |  0.0066278  | no established difference |
| False     | v5       | DM     | nodes - pooled       | ap       |   0.039539   | -0.0064424 |  0.10428    | no established difference |
| False     | v3       | DM     | rgcn - nodes         | rmse     |   0.00062647 | -0.0010796 |  0.0021966  | no established difference |
| False     | v3       | DM     | rgcn - nodes         | auroc    |  -0.011034   | -0.050569  |  0.020943   | no established difference |
| False     | v3       | DM     | rgcn - nodes         | ap       |  -0.039219   | -0.095001  |  0.012898   | no established difference |
| False     | v3       | DM     | rgcn - pooled        | rmse     |   0.00021725 | -0.0015401 |  0.0022313  | no established difference |
| False     | v3       | DM     | rgcn - pooled        | auroc    |  -0.026208   | -0.062174  |  0.0035295  | no established difference |
| False     | v3       | DM     | rgcn - pooled        | ap       |   0.050453   | -0.0098709 |  0.12152    | no established difference |
| False     | v3       | DM     | rgcn - rgcn_shuffled | rmse     |  -0.00011517 | -0.0016344 |  0.001297   | no established difference |
| False     | v3       | DM     | rgcn - rgcn_shuffled | auroc    |   0.00051469 | -0.035802  |  0.033081   | no established difference |
| False     | v3       | DM     | rgcn - rgcn_shuffled | ap       |   0.021744   | -0.0244    |  0.072149   | no established difference |
| False     | v3       | DM     | rgcn - orig          | rmse     |  -0.00057118 | -0.0022067 |  0.0011425  | no established difference |
| False     | v3       | DM     | rgcn - orig          | auroc    |  -0.0091938  | -0.050411  |  0.027444   | no established difference |
| False     | v3       | DM     | rgcn - orig          | ap       |   0.062894   |  0.01194   |  0.12757    | better                    |
| False     | v3       | DM     | nodes - pooled       | rmse     |  -0.00040922 | -0.0021735 |  0.0014358  | no established difference |
| False     | v3       | DM     | nodes - pooled       | auroc    |  -0.015174   | -0.041416  |  0.0079705  | no established difference |
| False     | v3       | DM     | nodes - pooled       | ap       |   0.089672   |  0.028754  |  0.1626     | better                    |
| False     | v5 - v3  | DM     | rgcn: v5 - v3        | rmse     |  -0.00057752 | -0.0021906 |  0.00098514 | no established difference |
| False     | v5 - v3  | DM     | rgcn: v5 - v3        | auroc    |   0.0075343  | -0.03156   |  0.046482   | no established difference |
| False     | v5 - v3  | DM     | rgcn: v5 - v3        | ap       |  -0.0036651  | -0.067993  |  0.054741   | no established difference |

## Knockout at inference (best weights; edge family removed from the assessment graphs)

| graphs   | view   | arm   | removed           |   spearman_full_vs_removed |   auroc_change |   ap_change |
|:---------|:-------|:------|:------------------|---------------------------:|---------------:|------------:|
| v5       | D      | rgcn  | all_edges         |                     0.8049 |     -0.01338   |  -0.0301    |
| v5       | D      | rgcn  | hierarchy         |                     0.9651 |     -0.0007044 |  -0.008243  |
| v5       | D      | rgcn  | sequence          |                     0.9985 |     -0.0003774 |   0.001526  |
| v5       | D      | rgcn  | syntax            |                     0.9989 |     -0.0004901 |  -0.001629  |
| v5       | D      | rgcn  | roles             |                     0.9999 |      0.0001344 |  -0.000962  |
| v5       | D      | rgcn  | discourse         |                     0.9995 |      2.826e-06 |  -0.0009208 |
| v5       | D      | rgcn  | security_concepts |                     0.9108 |     -0.008782  |  -0.02242   |
| v5       | D      | orig  | all_edges         |                     0.9856 |     -0.001197  |  -0.00762   |
| v5       | D      | orig  | hierarchy         |                     0.9975 |      0.0007795 |  -0.0038    |
| v5       | D      | orig  | sequence          |                     0.9995 |      0.0006281 |  -0.0004586 |
| v5       | D      | orig  | syntax            |                     0.9992 |      0.0007315 |  -0.001713  |
| v5       | D      | orig  | roles             |                     0.9996 |     -0.0003916 |  -0.000467  |
| v5       | D      | orig  | discourse         |                     0.9994 |     -0.001198  |  -0.001608  |
| v5       | D      | orig  | security_concepts |                     0.9988 |     -0.000962  |  -0.004125  |
| v5       | DM     | rgcn  | all_edges         |                     0.8176 |     -0.02254   |  -0.01936   |
| v5       | DM     | rgcn  | hierarchy         |                     0.9362 |     -0.004627  |  -0.02066   |
| v5       | DM     | rgcn  | sequence          |                     0.9937 |     -0.001394  |  -0.0001102 |
| v5       | DM     | rgcn  | syntax            |                     0.9954 |      0.0002491 |   0.001407  |
| v5       | DM     | rgcn  | roles             |                     0.9984 |      0.0001155 |  -0.001858  |
| v5       | DM     | rgcn  | discourse         |                     0.9985 |      0.0007597 |   0.001989  |
| v5       | DM     | rgcn  | security_concepts |                     0.906  |     -0.01047   |   0.004776  |
| v5       | DM     | orig  | all_edges         |                     0.9543 |     -0.0125    |  -0.01871   |
| v5       | DM     | orig  | hierarchy         |                     0.9932 |     -0.0008606 |  -0.008159  |
| v5       | DM     | orig  | sequence          |                     0.9996 |     -0.0001913 |   0.001392  |
| v5       | DM     | orig  | syntax            |                     0.9995 |     -0.0002442 |   0.001469  |
| v5       | DM     | orig  | roles             |                     0.9996 |      8.8e-05   |  -0.0004632 |
| v5       | DM     | orig  | discourse         |                     0.9999 |     -0.0003048 |  -8.503e-06 |
| v5       | DM     | orig  | security_concepts |                     0.9993 |     -0.0002767 |   0.0005023 |
| v3       | D      | rgcn  | all_edges         |                     0.887  |     -0.02394   |  -0.008051  |
| v3       | D      | rgcn  | hierarchy         |                     0.975  |     -0.005509  |  -0.007378  |
| v3       | D      | rgcn  | sequence          |                     0.9963 |     -0.00111   |   0.001047  |
| v3       | D      | rgcn  | syntax            |                     0.9989 |     -0.0002063 |  -0.0007462 |
| v3       | D      | rgcn  | roles             |                     0.9961 |     -0.0006423 |  -4.737e-05 |
| v3       | D      | rgcn  | discourse         |                     0.9985 |     -0.0009513 |  -0.0002014 |
| v3       | D      | rgcn  | security_concepts |                     0.9997 |     -9.042e-05 |   0.0002558 |
| v3       | D      | orig  | all_edges         |                     0.9154 |     -0.02186   |  -0.007529  |
| v3       | D      | orig  | hierarchy         |                     0.9801 |     -0.01119   |  -0.005859  |
| v3       | D      | orig  | sequence          |                     0.9994 |     -0.0006029 |  -0.000323  |
| v3       | D      | orig  | syntax            |                     0.9971 |     -0.0005321 |   0.00146   |
| v3       | D      | orig  | roles             |                     0.9942 |     -0.004254  |  -0.001903  |
| v3       | D      | orig  | discourse         |                     0.9988 |     -0.001139  |  -0.0003271 |
| v3       | D      | orig  | security_concepts |                     0.9998 |     -8.679e-05 |  -0.0002323 |
| v3       | DM     | rgcn  | all_edges         |                     0.8242 |     -0.01091   |   0.005635  |
| v3       | DM     | rgcn  | hierarchy         |                     0.8815 |     -0.00523   |  -0.0004475 |
| v3       | DM     | rgcn  | sequence          |                     0.9621 |      0.003588  |   0.00295   |
| v3       | DM     | rgcn  | syntax            |                     0.9966 |     -0.0004646 |   0.002837  |
| v3       | DM     | rgcn  | roles             |                     0.9947 |     -0.00324   |  -0.00168   |
| v3       | DM     | rgcn  | discourse         |                     0.9947 |      0.002834  |   0.001542  |
| v3       | DM     | rgcn  | security_concepts |                     0.9998 |     -0.0003355 |  -0.000212  |
| v3       | DM     | orig  | all_edges         |                     0.9613 |     -0.01609   |  -0.006319  |
| v3       | DM     | orig  | hierarchy         |                     0.9936 |     -0.003511  |  -0.002788  |
| v3       | DM     | orig  | sequence          |                     0.9993 |     -0.001324  |  -0.0008475 |
| v3       | DM     | orig  | syntax            |                     0.9981 |     -0.001561  |  -0.0006687 |
| v3       | DM     | orig  | roles             |                     0.9994 |     -0.0006342 |  -0.0006056 |
| v3       | DM     | orig  | discourse         |                     0.9998 |     -0.0004331 |  -0.0002788 |
| v3       | DM     | orig  | security_concepts |                     1      |      0.000201  |   0.0001073 |

## Text-volume check: Spearman correlation of predictions with log node count

| graphs   | view   | arm           |   spearman_pred_vs_log_nodes |
|:---------|:-------|:--------------|-----------------------------:|
| v5       | D      | rgcn          |                       0.147  |
| v5       | D      | rgcn_shuffled |                       0.117  |
| v5       | D      | nodes         |                       0.0892 |
| v5       | D      | pooled        |                       0.0426 |
| v5       | D      | orig          |                       0.0945 |
| v5       | D      | (target)      |                       0.1    |
| v5       | DM     | rgcn          |                       0.108  |
| v5       | DM     | rgcn_shuffled |                       0.118  |
| v5       | DM     | nodes         |                       0.0822 |
| v5       | DM     | pooled        |                       0.0179 |
| v5       | DM     | orig          |                       0.0616 |
| v5       | DM     | (target)      |                       0.197  |
| v3       | D      | rgcn          |                       0.139  |
| v3       | D      | rgcn_shuffled |                       0.104  |
| v3       | D      | nodes         |                       0.128  |
| v3       | D      | pooled        |                       0.0636 |
| v3       | D      | orig          |                       0.129  |
| v3       | D      | (target)      |                       0.0881 |
| v3       | DM     | rgcn          |                       0.17   |
| v3       | DM     | rgcn_shuffled |                       0.0975 |
| v3       | DM     | nodes         |                       0.101  |
| v3       | DM     | pooled        |                       0.0183 |
| v3       | DM     | orig          |                       0.0412 |
| v3       | DM     | (target)      |                       0.189  |
