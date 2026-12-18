# PD01 product decision: scores

## Development (decision)

### PRODUCT -> SOFTWARE: v5p vs v5, fold(s) 1, 2

| metric | CVEs | new | reference | difference [95% CI] |
|---|---|---|---|---|
| target_prod_rec | 5358 | 72.5% | 53.0% | +19.6 [+18.5, +20.6] |
| prod_rec | 5358 | 72.9% | 53.3% | +19.6 [+18.5, +20.6] |
| prod_rec_named | 5358 | 83.9% | 63.7% | +20.2 [+19.0, +21.4] |
| prod_prec | 5358 | 64.3% | 76.5% | -12.2 [-14.2, -10.3] |
| target_prod_prec | 5358 | 65.8% | 78.5% | -12.7 [-14.0, -11.5] |
| pair_prec | 5358 | 73.2% | 77.5% | -4.3 [-5.6, -3.2] |
| pair_rec | 5358 | 72.3% | 64.8% | +7.4 [+6.4, +8.4] |
| generic_miss_per100 | 5358 | 15.6 | 61.1 | -45.5 [-49.9, -41.4] |
| threat_prec | 5358 | 48.1% | 73.9% | -25.8 [-41.7, -10.9] |
| loc_sw_prec | 5358 | 79.6% | 93.1% | -13.5 [-16.3, -10.8] |
| sw_per_graph | 5358 | 1.8 | 0.9 | +0.9 [+0.8, +1.0] |
| post_sw_prec | 887 | 54.3% | 64.8% | -10.5 [-17.0, -3.3] |
| post_sw_scoped | 887 | 1.2 | 0.7 | +0.5 [+0.4, +0.8] |

Rule: {"primary_gain_ci_above_zero": true, "guards_hold": {"prod_prec": false, "target_prod_prec": false, "post_sw_prec": false}, "adopt": false}

### dictionary: v5d vs v5, fold(s) 2

| metric | CVEs | new | reference | difference [95% CI] |
|---|---|---|---|---|
| target_prod_rec | 2678 | 60.4% | 54.9% | +5.6 [+4.7, +6.5] |
| prod_rec | 2678 | 61.0% | 55.3% | +5.7 [+4.8, +6.6] |
| prod_rec_named | 2678 | 73.0% | 66.0% | +7.0 [+5.9, +8.1] |
| prod_prec | 2678 | 79.7% | 76.5% | +3.2 [+2.3, +4.1] |
| target_prod_prec | 2678 | 80.9% | 79.4% | +1.5 [+1.0, +2.1] |
| pair_prec | 2678 | 77.6% | 76.9% | +0.7 [+0.1, +1.5] |
| pair_rec | 2678 | 67.8% | 66.2% | +1.7 [+1.0, +2.4] |
| generic_miss_per100 | 2678 | 42.6 | 51.8 | -9.1 [-11.0, -7.4] |
| threat_prec | 2678 | 71.4% | 71.4% | +0.0 [+0.0, +0.0] |
| loc_sw_prec | 2678 | 90.8% | 89.7% | +1.1 [+0.2, +2.3] |
| sw_per_graph | 2678 | 1.0 | 0.9 | +0.1 [+0.1, +0.1] |
| post_sw_prec | 143 | 58.5% | 55.3% | +3.1 [-0.6, +9.3] |
| post_sw_scoped | 143 | 0.8 | 0.7 | +0.1 [+0.0, +0.2] |

Rule: {"primary_gain_ci_above_zero": true, "guards_hold": {"prod_prec": true, "target_prod_prec": true, "post_sw_prec": true}, "adopt": true}

### dictionary, given the switch: v5pd vs v5p, fold(s) 2

| metric | CVEs | new | reference | difference [95% CI] |
|---|---|---|---|---|
| target_prod_rec | 2678 | 75.3% | 73.3% | +2.0 [+1.5, +2.5] |
| prod_rec | 2678 | 75.8% | 73.7% | +2.1 [+1.5, +2.6] |
| prod_rec_named | 2678 | 87.7% | 85.2% | +2.5 [+1.9, +3.2] |
| prod_prec | 2678 | 70.2% | 68.9% | +1.3 [+0.8, +1.7] |
| target_prod_prec | 2678 | 69.5% | 68.9% | +0.6 [+0.3, +0.9] |
| pair_prec | 2678 | 76.6% | 76.1% | +0.4 [-0.1, +1.1] |
| pair_rec | 2678 | 72.4% | 71.6% | +0.8 [+0.4, +1.4] |
| generic_miss_per100 | 2678 | 7.5 | 9.5 | -2.0 [-3.0, -1.2] |
| threat_prec | 2678 | 36.4% | 36.4% | +0.0 [+0.0, +0.0] |
| loc_sw_prec | 2678 | 77.6% | 76.9% | +0.7 [-0.1, +1.7] |
| sw_per_graph | 2678 | 1.7 | 1.6 | +0.0 [+0.0, +0.0] |
| post_sw_prec | 143 | 53.9% | 51.0% | +2.9 [+0.6, +6.4] |
| post_sw_scoped | 143 | 1.4 | 1.4 | +0.1 [+0.0, +0.1] |

Rule: {"primary_gain_ci_above_zero": true, "guards_hold": {"prod_prec": true, "target_prod_prec": true, "post_sw_prec": true}, "adopt": true}

### switch, given the dictionary: v5pd vs v5d, fold(s) 2

| metric | CVEs | new | reference | difference [95% CI] |
|---|---|---|---|---|
| target_prod_rec | 2678 | 75.3% | 60.4% | +14.9 [+13.5, +16.3] |
| prod_rec | 2678 | 75.8% | 61.0% | +14.8 [+13.4, +16.2] |
| prod_rec_named | 2678 | 87.7% | 73.0% | +14.7 [+13.2, +16.3] |
| prod_prec | 2678 | 70.2% | 79.7% | -9.5 [-11.3, -7.7] |
| target_prod_prec | 2678 | 69.5% | 80.9% | -11.4 [-12.9, -9.9] |
| pair_prec | 2678 | 76.6% | 77.6% | -1.1 [-2.3, -0.0] |
| pair_rec | 2678 | 72.4% | 67.8% | +4.6 [+3.5, +5.8] |
| generic_miss_per100 | 2678 | 7.5 | 42.6 | -35.2 [-39.4, -31.3] |
| threat_prec | 2678 | 36.4% | 71.4% | -35.1 [-66.7, -3.8] |
| loc_sw_prec | 2678 | 77.6% | 90.8% | -13.2 [-17.1, -9.3] |
| sw_per_graph | 2678 | 1.7 | 1.0 | +0.6 [+0.6, +0.7] |
| post_sw_prec | 143 | 53.9% | 58.5% | -4.6 [-13.2, +3.2] |
| post_sw_scoped | 143 | 1.4 | 0.8 | +0.6 [+0.3, +1.0] |

Rule: {"primary_gain_ci_above_zero": true, "guards_hold": {"prod_prec": false, "target_prod_prec": false, "post_sw_prec": true}, "adopt": false}

### both: v5pd vs v5, fold(s) 2

| metric | CVEs | new | reference | difference [95% CI] |
|---|---|---|---|---|
| target_prod_rec | 2678 | 75.3% | 54.9% | +20.4 [+18.9, +22.0] |
| prod_rec | 2678 | 75.8% | 55.3% | +20.5 [+19.0, +22.0] |
| prod_rec_named | 2678 | 87.7% | 66.0% | +21.7 [+19.9, +23.4] |
| prod_prec | 2678 | 70.2% | 76.5% | -6.4 [-8.4, -4.3] |
| target_prod_prec | 2678 | 69.5% | 79.4% | -9.8 [-11.4, -8.3] |
| pair_prec | 2678 | 76.6% | 76.9% | -0.3 [-1.9, +1.0] |
| pair_rec | 2678 | 72.4% | 66.2% | +6.3 [+5.0, +7.7] |
| generic_miss_per100 | 2678 | 7.5 | 51.8 | -44.3 [-48.7, -40.0] |
| threat_prec | 2678 | 36.4% | 71.4% | -35.1 [-66.7, -3.8] |
| loc_sw_prec | 2678 | 77.6% | 89.7% | -12.1 [-16.3, -8.0] |
| sw_per_graph | 2678 | 1.7 | 0.9 | +0.7 [+0.7, +0.8] |
| post_sw_prec | 143 | 53.9% | 55.3% | -1.5 [-10.3, +7.9] |
| post_sw_scoped | 143 | 1.4 | 0.7 | +0.7 [+0.4, +1.1] |

Rule: {"primary_gain_ci_above_zero": true, "guards_hold": {"prod_prec": false, "target_prod_prec": false, "post_sw_prec": true}, "adopt": false}

### dictionary in sample (fold 1, not for the decision): v5d_in vs v5, fold(s) 1

| metric | CVEs | new | reference | difference [95% CI] |
|---|---|---|---|---|
| target_prod_rec | 2680 | 78.4% | 51.1% | +27.3 [+25.6, +29.0] |
| prod_rec | 2680 | 78.6% | 51.3% | +27.3 [+25.6, +29.0] |
| prod_rec_named | 2680 | 93.2% | 61.2% | +32.0 [+30.0, +34.1] |
| prod_prec | 2680 | 86.0% | 76.5% | +9.5 [+8.3, +10.7] |
| target_prod_prec | 2680 | 85.3% | 77.7% | +7.6 [+6.7, +8.6] |
| pair_prec | 2680 | 77.2% | 78.2% | -0.9 [-2.2, +0.3] |
| pair_rec | 2680 | 79.2% | 63.5% | +15.7 [+13.8, +17.7] |
| generic_miss_per100 | 2680 | 35.3 | 70.4 | -35.1 [-38.1, -32.1] |
| threat_prec | 2680 | 83.3% | 75.0% | +8.3 [-6.1, +25.0] |
| loc_sw_prec | 2680 | 97.4% | 96.5% | +0.9 [-0.8, +2.7] |
| sw_per_graph | 2680 | 1.3 | 0.9 | +0.4 [+0.4, +0.5] |

Rule: {"primary_gain_ci_above_zero": true, "guards_hold": {"prod_prec": true, "target_prod_prec": true}, "adopt": true}

## Fold 3 (confirmation)

### PRODUCT -> SOFTWARE: v5p vs v5, fold(s) 3

| metric | CVEs | new | reference | difference [95% CI] |
|---|---|---|---|---|
| target_prod_rec | 2599 | 70.5% | 46.6% | +24.0 [+22.4, +25.7] |
| prod_rec | 2599 | 71.2% | 46.9% | +24.3 [+22.7, +26.0] |
| prod_rec_named | 2599 | 79.0% | 56.1% | +22.9 [+21.0, +24.8] |
| prod_prec | 2599 | 63.5% | 74.1% | -10.6 [-13.2, -8.1] |
| target_prod_prec | 2599 | 63.4% | 77.3% | -13.9 [-16.3, -11.6] |
| pair_prec | 2599 | 76.8% | 79.9% | -3.0 [-5.5, -0.8] |
| pair_rec | 2599 | 74.0% | 64.9% | +9.1 [+7.5, +10.8] |
| generic_miss_per100 | 2599 | 16.6 | 67.9 | -51.3 [-56.9, -46.4] |
| threat_prec | 2599 | 32.0% | 40.0% | -8.0 [-62.5, +33.3] |
| loc_sw_prec | 2599 | 71.9% | 95.4% | -23.5 [-28.0, -19.3] |
| sw_per_graph | 2599 | 1.8 | 0.8 | +0.9 [+0.8, +1.1] |
| post_sw_prec | 326 | 38.1% | 61.9% | -23.9 [-32.7, -14.5] |
| post_sw_scoped | 326 | 2.1 | 1.0 | +1.1 [+0.8, +1.5] |

Rule: {"primary_gain_ci_above_zero": true, "guards_hold": {"prod_prec": false, "target_prod_prec": false, "post_sw_prec": false}, "adopt": false}

### dictionary: v5d vs v5, fold(s) 3

| metric | CVEs | new | reference | difference [95% CI] |
|---|---|---|---|---|
| target_prod_rec | 2599 | 56.5% | 46.6% | +9.9 [+8.8, +11.1] |
| prod_rec | 2599 | 56.8% | 46.9% | +9.9 [+8.8, +11.1] |
| prod_rec_named | 2599 | 66.8% | 56.1% | +10.6 [+9.3, +12.0] |
| prod_prec | 2599 | 78.7% | 74.1% | +4.6 [+3.5, +5.7] |
| target_prod_prec | 2599 | 80.5% | 77.3% | +3.2 [+2.3, +4.0] |
| pair_prec | 2599 | 80.6% | 79.9% | +0.8 [+0.3, +1.3] |
| pair_rec | 2599 | 68.8% | 64.9% | +3.9 [+2.9, +5.0] |
| generic_miss_per100 | 2599 | 49.1 | 67.9 | -18.8 [-21.5, -16.1] |
| threat_prec | 2599 | 50.0% | 40.0% | +10.0 [-23.6, +50.0] |
| loc_sw_prec | 2599 | 95.2% | 95.4% | -0.2 [-1.1, +0.4] |
| sw_per_graph | 2599 | 1.0 | 0.8 | +0.2 [+0.2, +0.3] |
| post_sw_prec | 326 | 58.9% | 61.9% | -3.0 [-7.7, +4.6] |
| post_sw_scoped | 326 | 1.2 | 1.0 | +0.2 [+0.1, +0.3] |

Rule: {"primary_gain_ci_above_zero": true, "guards_hold": {"prod_prec": true, "target_prod_prec": true, "post_sw_prec": true}, "adopt": true}

### both: v5pd vs v5, fold(s) 3

| metric | CVEs | new | reference | difference [95% CI] |
|---|---|---|---|---|
| target_prod_rec | 2599 | 74.4% | 46.6% | +27.9 [+26.2, +29.6] |
| prod_rec | 2599 | 75.1% | 46.9% | +28.2 [+26.5, +30.0] |
| prod_rec_named | 2599 | 84.2% | 56.1% | +28.1 [+26.2, +30.1] |
| prod_prec | 2599 | 64.6% | 74.1% | -9.5 [-12.1, -6.9] |
| target_prod_prec | 2599 | 63.8% | 77.3% | -13.5 [-15.9, -11.2] |
| pair_prec | 2599 | 77.0% | 79.9% | -2.9 [-5.3, -0.6] |
| pair_rec | 2599 | 75.2% | 64.9% | +10.3 [+8.6, +12.1] |
| generic_miss_per100 | 2599 | 13.0 | 67.9 | -54.9 [-60.7, -49.9] |
| threat_prec | 2599 | 35.7% | 40.0% | -4.3 [-58.3, +38.2] |
| loc_sw_prec | 2599 | 71.8% | 95.4% | -23.6 [-28.1, -19.3] |
| sw_per_graph | 2599 | 1.8 | 0.8 | +1.0 [+0.9, +1.2] |
| post_sw_prec | 326 | 38.4% | 61.9% | -23.5 [-32.0, -13.4] |
| post_sw_scoped | 326 | 2.2 | 1.0 | +1.3 [+0.9, +1.7] |

Rule: {"primary_gain_ci_above_zero": true, "guards_hold": {"prod_prec": false, "target_prod_prec": false, "post_sw_prec": false}, "adopt": false}

### dictionary, given the switch: v5pd vs v5p, fold(s) 3

| metric | CVEs | new | reference | difference [95% CI] |
|---|---|---|---|---|
| target_prod_rec | 2599 | 74.4% | 70.5% | +3.9 [+3.2, +4.7] |
| prod_rec | 2599 | 75.1% | 71.2% | +3.9 [+3.1, +4.6] |
| prod_rec_named | 2599 | 84.2% | 79.0% | +5.2 [+4.2, +6.2] |
| prod_prec | 2599 | 64.6% | 63.5% | +1.1 [+0.8, +1.5] |
| target_prod_prec | 2599 | 63.8% | 63.4% | +0.4 [+0.0, +0.8] |
| pair_prec | 2599 | 77.0% | 76.8% | +0.2 [-0.1, +0.5] |
| pair_rec | 2599 | 75.2% | 74.0% | +1.1 [+0.6, +1.8] |
| generic_miss_per100 | 2599 | 13.0 | 16.6 | -3.7 [-4.8, -2.7] |
| threat_prec | 2599 | 35.7% | 32.0% | +3.7 [-2.6, +12.4] |
| loc_sw_prec | 2599 | 71.8% | 71.9% | -0.0 [-0.5, +0.3] |
| sw_per_graph | 2599 | 1.8 | 1.8 | +0.1 [+0.1, +0.1] |
| post_sw_prec | 326 | 38.4% | 38.1% | +0.3 [-1.1, +2.5] |
| post_sw_scoped | 326 | 2.2 | 2.1 | +0.1 [+0.1, +0.2] |

Rule: {"primary_gain_ci_above_zero": true, "guards_hold": {"prod_prec": true, "target_prod_prec": true, "post_sw_prec": true}, "adopt": true}
