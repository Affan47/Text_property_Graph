# AD01 as-of dictionary: scores

## Development (decision)

### as-of dictionary: v5a vs v5, fold(s) 1, 2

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
| post_sw_prec | 887 | 65.7% | 64.8% | +0.9 [-2.3, +4.7] |
| post_sw_scoped | 887 | 0.8 | 0.7 | +0.2 [+0.1, +0.2] |

Rule: {"primary_gain_ci_above_zero": true, "guards_hold": {"prod_prec": true, "target_prod_prec": true, "post_sw_prec": true}, "adopt": true}

## Fold 3 (confirmation)

### as-of dictionary: v5a vs v5, fold(s) 3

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
| post_sw_prec | 326 | 56.3% | 61.9% | -5.6 [-12.9, +6.9] |
| post_sw_scoped | 326 | 1.5 | 1.0 | +0.5 [+0.3, +0.8] |

Rule: {"primary_gain_ci_above_zero": true, "guards_hold": {"prod_prec": true, "target_prod_prec": true, "post_sw_prec": false}, "adopt": false}

## Informative

### as-of dictionary, fold 1: v5a vs v5, fold(s) 1

| metric | CVEs | new | reference | difference [95% CI] |
|---|---|---|---|---|
| target_prod_rec | 2680 | 68.4% | 51.1% | +17.3 [+15.9, +18.8] |
| prod_rec | 2680 | 68.6% | 51.3% | +17.3 [+15.9, +18.8] |
| prod_rec_named | 2680 | 82.2% | 61.2% | +21.0 [+19.2, +22.8] |
| prod_prec | 2680 | 81.8% | 76.5% | +5.3 [+4.0, +6.6] |
| target_prod_prec | 2680 | 81.0% | 77.7% | +3.3 [+2.4, +4.3] |
| pair_prec | 2680 | 76.2% | 78.2% | -1.9 [-3.2, -0.7] |
| pair_rec | 2680 | 73.7% | 63.5% | +10.2 [+8.5, +11.8] |
| generic_miss_per100 | 2680 | 46.3 | 70.4 | -24.1 [-26.7, -21.6] |
| threat_prec | 2680 | 72.7% | 75.0% | -2.3 [-20.7, +16.3] |
| loc_sw_prec | 2680 | 96.8% | 96.5% | +0.4 [-0.9, +1.7] |
| sw_per_graph | 2680 | 1.2 | 0.9 | +0.3 [+0.3, +0.4] |
| post_sw_prec | 744 | 68.1% | 66.8% | +1.3 [-2.0, +5.6] |
| post_sw_scoped | 744 | 0.8 | 0.7 | +0.1 [+0.1, +0.2] |

Rule: {"primary_gain_ci_above_zero": true, "guards_hold": {"prod_prec": true, "target_prod_prec": true, "post_sw_prec": true}, "adopt": true}

### as-of dictionary, fold 2: v5a vs v5, fold(s) 2

| metric | CVEs | new | reference | difference [95% CI] |
|---|---|---|---|---|
| target_prod_rec | 2678 | 70.6% | 54.9% | +15.8 [+14.4, +17.1] |
| prod_rec | 2678 | 71.3% | 55.3% | +16.0 [+14.6, +17.4] |
| prod_rec_named | 2678 | 83.4% | 66.0% | +17.4 [+15.8, +19.0] |
| prod_prec | 2678 | 81.5% | 76.5% | +4.9 [+3.3, +6.4] |
| target_prod_prec | 2678 | 82.3% | 79.4% | +2.9 [+2.1, +3.7] |
| pair_prec | 2678 | 78.0% | 76.9% | +1.1 [+0.2, +2.1] |
| pair_rec | 2678 | 72.2% | 66.2% | +6.1 [+4.8, +7.4] |
| generic_miss_per100 | 2678 | 29.8 | 51.8 | -21.9 [-24.6, -19.4] |
| threat_prec | 2678 | 75.0% | 71.4% | +3.6 [+0.0, +16.7] |
| loc_sw_prec | 2678 | 91.8% | 89.7% | +2.1 [+0.5, +3.9] |
| sw_per_graph | 2678 | 1.2 | 0.9 | +0.3 [+0.3, +0.3] |
| post_sw_prec | 143 | 55.3% | 55.3% | -0.0 [-9.3, +10.2] |
| post_sw_scoped | 143 | 1.0 | 0.7 | +0.3 [+0.2, +0.4] |

Rule: {"primary_gain_ci_above_zero": true, "guards_hold": {"prod_prec": true, "target_prod_prec": true, "post_sw_prec": true}, "adopt": true}

### as-of vs rolling-origin dictionary: v5a vs v5d, fold(s) 2

| metric | CVEs | new | reference | difference [95% CI] |
|---|---|---|---|---|
| target_prod_rec | 2678 | 70.6% | 60.4% | +10.2 [+9.0, +11.5] |
| prod_rec | 2678 | 71.3% | 61.0% | +10.3 [+9.1, +11.6] |
| prod_rec_named | 2678 | 83.4% | 73.0% | +10.4 [+9.0, +11.9] |
| prod_prec | 2678 | 81.5% | 79.7% | +1.8 [+0.3, +3.0] |
| target_prod_prec | 2678 | 82.3% | 80.9% | +1.4 [+0.6, +2.1] |
| pair_prec | 2678 | 78.0% | 77.6% | +0.4 [-0.4, +1.1] |
| pair_rec | 2678 | 72.2% | 67.8% | +4.4 [+3.2, +5.6] |
| generic_miss_per100 | 2678 | 29.8 | 42.6 | -12.8 [-14.9, -10.9] |
| threat_prec | 2678 | 75.0% | 71.4% | +3.6 [+0.0, +16.7] |
| loc_sw_prec | 2678 | 91.8% | 90.8% | +1.0 [-0.2, +2.4] |
| sw_per_graph | 2678 | 1.2 | 1.0 | +0.2 [+0.2, +0.2] |
| post_sw_prec | 143 | 55.3% | 58.5% | -3.2 [-12.6, +5.2] |
| post_sw_scoped | 143 | 1.0 | 0.8 | +0.2 [+0.1, +0.3] |

Rule: {"primary_gain_ci_above_zero": true, "guards_hold": {"prod_prec": true, "target_prod_prec": true, "post_sw_prec": true}, "adopt": true}

### as-of vs rolling-origin dictionary: v5a vs v5d, fold(s) 3

| metric | CVEs | new | reference | difference [95% CI] |
|---|---|---|---|---|
| target_prod_rec | 2599 | 63.9% | 56.5% | +7.4 [+6.3, +8.6] |
| prod_rec | 2599 | 64.2% | 56.8% | +7.3 [+6.2, +8.5] |
| prod_rec_named | 2599 | 75.5% | 66.8% | +8.7 [+7.3, +10.2] |
| prod_prec | 2599 | 81.1% | 78.7% | +2.4 [+1.1, +3.8] |
| target_prod_prec | 2599 | 81.6% | 80.5% | +1.1 [+0.1, +2.2] |
| pair_prec | 2599 | 82.5% | 80.6% | +1.9 [+0.7, +3.0] |
| pair_rec | 2599 | 74.4% | 68.8% | +5.6 [+4.3, +7.0] |
| generic_miss_per100 | 2599 | 36.8 | 49.1 | -12.3 [-22.7, -6.1] |
| threat_prec | 2599 | 70.0% | 50.0% | +20.0 [+0.0, +50.0] |
| loc_sw_prec | 2599 | 94.9% | 95.2% | -0.3 [-1.8, +1.1] |
| sw_per_graph | 2599 | 1.2 | 1.0 | +0.2 [+0.1, +0.2] |
| post_sw_prec | 326 | 56.3% | 58.9% | -2.6 [-8.1, +4.8] |
| post_sw_scoped | 326 | 1.5 | 1.2 | +0.3 [+0.2, +0.5] |

Rule: {"primary_gain_ci_above_zero": true, "guards_hold": {"prod_prec": true, "target_prod_prec": true, "post_sw_prec": true}, "adopt": true}
