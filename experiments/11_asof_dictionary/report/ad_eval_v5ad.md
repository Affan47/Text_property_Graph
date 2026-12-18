# AD01 as-of dictionary on descriptions only (v5ad): scores

## Development (decision)

### as-of dictionary, descriptions only: v5ad vs v5, fold(s) 1, 2

| metric | CVEs | new | reference | difference [95% CI] |
|---|---|---|---|---|
| target_prod_rec | 5358 | 69.5% | 53.0% | +16.5 [+15.5, +17.6] |
| prod_rec | 5358 | 70.0% | 53.3% | +16.6 [+15.6, +17.7] |
| prod_rec_named | 5358 | 82.8% | 63.7% | +19.1 [+17.9, +20.4] |
| prod_prec | 5358 | 81.6% | 76.5% | +5.1 [+4.1, +6.1] |
| target_prod_prec | 5358 | 81.6% | 78.5% | +3.1 [+2.5, +3.7] |
| pair_prec | 5358 | 77.1% | 77.5% | -0.4 [-1.2, +0.4] |
| pair_rec | 5358 | 72.9% | 64.8% | +8.1 [+7.1, +9.2] |
| generic_miss_per100 | 5358 | 38.1 | 61.1 | -23.0 [-24.9, -21.2] |
| threat_prec | 5358 | 73.3% | 73.9% | -0.6 [-13.6, +12.8] |
| loc_sw_prec | 5358 | 94.4% | 93.1% | +1.4 [+0.3, +2.5] |
| sw_per_graph | 5358 | 1.2 | 0.9 | +0.3 [+0.3, +0.3] |
| post_sw_prec | 887 | 64.8% | 64.8% | +0.0 [+0.0, +0.0] |
| post_sw_scoped | 887 | 0.7 | 0.7 | +0.0 [+0.0, +0.0] |

Rule: {"primary_gain_ci_above_zero": true, "guards_hold": {"prod_prec": true, "target_prod_prec": true, "post_sw_prec": true}, "adopt": true}

## Fold 3 (confirmation)

### as-of dictionary, descriptions only: v5ad vs v5, fold(s) 3

| metric | CVEs | new | reference | difference [95% CI] |
|---|---|---|---|---|
| target_prod_rec | 2599 | 63.9% | 46.6% | +17.4 [+15.9, +18.8] |
| prod_rec | 2599 | 64.2% | 46.9% | +17.3 [+15.8, +18.7] |
| prod_rec_named | 2599 | 75.5% | 56.1% | +19.4 [+17.6, +21.2] |
| prod_prec | 2599 | 81.1% | 74.1% | +7.0 [+5.3, +8.8] |
| target_prod_prec | 2599 | 81.6% | 77.3% | +4.3 [+3.1, +5.6] |
| pair_prec | 2599 | 82.5% | 79.9% | +2.6 [+1.5, +3.8] |
| pair_rec | 2599 | 74.4% | 64.9% | +9.5 [+7.9, +11.2] |
| generic_miss_per100 | 2599 | 36.8 | 67.9 | -31.1 [-41.6, -24.4] |
| threat_prec | 2599 | 70.0% | 40.0% | +30.0 [+0.0, +75.0] |
| loc_sw_prec | 2599 | 94.9% | 95.4% | -0.5 [-1.9, +0.7] |
| sw_per_graph | 2599 | 1.2 | 0.8 | +0.4 [+0.3, +0.4] |
| post_sw_prec | 326 | 61.9% | 61.9% | +0.0 [+0.0, +0.0] |
| post_sw_scoped | 326 | 1.0 | 1.0 | +0.0 [+0.0, +0.0] |

Rule: {"primary_gain_ci_above_zero": true, "guards_hold": {"prod_prec": true, "target_prod_prec": true, "post_sw_prec": true}, "adopt": true}

## Informative

### descriptions only vs all sources: v5ad vs v5a, fold(s) 1, 2

| metric | CVEs | new | reference | difference [95% CI] |
|---|---|---|---|---|
| target_prod_rec | 5358 | 69.5% | 69.5% | +0.0 [+0.0, +0.0] |
| prod_rec | 5358 | 70.0% | 70.0% | +0.0 [+0.0, +0.0] |
| prod_rec_named | 5358 | 82.8% | 82.8% | +0.0 [+0.0, +0.0] |
| prod_prec | 5358 | 81.6% | 81.6% | +0.0 [+0.0, +0.0] |
| target_prod_prec | 5358 | 81.6% | 81.6% | +0.0 [+0.0, +0.0] |
| pair_prec | 5358 | 77.1% | 77.1% | +0.0 [+0.0, +0.0] |
| pair_rec | 5358 | 72.9% | 72.9% | +0.0 [+0.0, +0.0] |
| generic_miss_per100 | 5358 | 38.1 | 38.1 | +0.0 [+0.0, +0.0] |
| threat_prec | 5358 | 73.3% | 73.3% | +0.0 [+0.0, +0.0] |
| loc_sw_prec | 5358 | 94.4% | 94.4% | +0.0 [+0.0, +0.0] |
| sw_per_graph | 5358 | 1.2 | 1.2 | +0.0 [+0.0, +0.0] |
| post_sw_prec | 887 | 64.8% | 65.7% | -0.9 [-4.7, +2.3] |
| post_sw_scoped | 887 | 0.7 | 0.8 | -0.2 [-0.2, -0.1] |

Rule: {"primary_gain_ci_above_zero": false, "guards_hold": {"prod_prec": true, "target_prod_prec": true, "post_sw_prec": true}, "adopt": false}

### descriptions only vs all sources: v5ad vs v5a, fold(s) 3

| metric | CVEs | new | reference | difference [95% CI] |
|---|---|---|---|---|
| target_prod_rec | 2599 | 63.9% | 63.9% | +0.0 [+0.0, +0.0] |
| prod_rec | 2599 | 64.2% | 64.2% | +0.0 [+0.0, +0.0] |
| prod_rec_named | 2599 | 75.5% | 75.5% | +0.0 [+0.0, +0.0] |
| prod_prec | 2599 | 81.1% | 81.1% | +0.0 [+0.0, +0.0] |
| target_prod_prec | 2599 | 81.6% | 81.6% | +0.0 [+0.0, +0.0] |
| pair_prec | 2599 | 82.5% | 82.5% | +0.0 [+0.0, +0.0] |
| pair_rec | 2599 | 74.4% | 74.4% | +0.0 [+0.0, +0.0] |
| generic_miss_per100 | 2599 | 36.8 | 36.8 | +0.0 [+0.0, +0.0] |
| threat_prec | 2599 | 70.0% | 70.0% | +0.0 [+0.0, +0.0] |
| loc_sw_prec | 2599 | 94.9% | 94.9% | +0.0 [+0.0, +0.0] |
| sw_per_graph | 2599 | 1.2 | 1.2 | +0.0 [+0.0, +0.0] |
| post_sw_prec | 326 | 61.9% | 56.3% | +5.6 [-6.9, +12.9] |
| post_sw_scoped | 326 | 1.0 | 1.5 | -0.5 [-0.8, -0.3] |

Rule: {"primary_gain_ci_above_zero": false, "guards_hold": {"prod_prec": true, "target_prod_prec": true, "post_sw_prec": true}, "adopt": false}
