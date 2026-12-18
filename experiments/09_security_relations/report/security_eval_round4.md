# Security layer against NVD

## development folds 1-2 (5358 descriptions)

| metric | v3 production | v5 |
|---|---|---|
| access coverage (CVEs with AV) | 0.205 (1047/5107) [0.194, 0.216] | 0.175 (896/5107) [0.165, 0.186] |
| access accuracy (first class = CVSS AV) | 0.913 (956/1047) [0.897, 0.930] | 0.968 (867/896) [0.955, 0.979] |
| access mention precision | 0.894 (1090/1219) [0.874, 0.914] | 0.963 (928/964) [0.950, 0.974] |
| impact coverage | 0.250 (1275/5107) [0.238, 0.261] | 0.452 (2306/5107) [0.438, 0.465] |
| impact rce consistent with C/I/A | 0.867 (574/662) | 0.850 (655/771) |
| impact dos consistent with C/I/A | 0.995 (404/406) | 0.994 (465/468) |
| impact info consistent with C/I/A | 1.000 (114/114) | 0.984 (486/494) |
| impact integrity consistent with C/I/A |  | 0.909 (421/463) |
| impact privesc consistent with C/I/A | 0.991 (104/105) | 0.933 (333/357) |
| impact bypass consistent with C/I/A | 0.978 (45/46) | 0.993 (132/133) |
| high C found by an implying impact | 0.259 (751/2896) | 0.421 (1220/2896) |
| high I found by an implying impact | 0.260 (663/2549) | 0.431 (1098/2549) |
| high A found by an implying impact | 0.314 (941/2997) | 0.359 (1075/2997) |
| weakness coverage (mapped to a CWE) | 0.451 (1814/4026) [0.435, 0.466] | 0.590 (2377/4026) [0.575, 0.605] |
| weakness exact CWE (of mapped) | 0.792 (1436/1814) [0.773, 0.810] | 0.806 (1915/2377) [0.789, 0.821] |
| weakness same family (of mapped) | 0.981 (1779/1814) [0.974, 0.987] | 0.965 (2294/2377) [0.958, 0.972] |
| fixed versions = CPE up-to-excluding bound |  | 0.612 (101/165) |
| security mentions with an in-sentence SEC edge | 0.233 (2998/12844) [0.225, 0.242] | 0.469 (9199/19613) [0.459, 0.479] |
|   SOFTWARE mentions linked in-sentence | 0.645 (2950/4572) | 0.744 (3574/4803) |
|   VULN_TYPE mentions linked in-sentence | 0.000 (0/2343) | 0.315 (1154/3668) |
|   IMPACT mentions linked in-sentence | 0.012 (24/1962) | 0.501 (1819/3633) |
|   ATTACK_VECTOR mentions linked in-sentence | 0.010 (24/2444) | 0.443 (1751/3952) |
|   CODE_ELEMENT mentions linked in-sentence | 0.000 (0/500) | 0.276 (699/2534) |
|   REMEDIATION mentions linked in-sentence | 0.000 (0/846) | 0.188 (159/846) |
| in-sentence SEC edges per description | 0.555 | 1.558 |
| in-sentence edges by label:pattern | {'SEC_HAS_VERSION:explicit_adjacent_product_version': 2950, 'SEC_CAUSES:dependency_rule': 24} | {'SEC_HAS_VERSION:explicit_adjacent_product_version': 3018, 'SEC_HAS_VERSION:v4_nearest_preceding_software': 1488, 'SEC_CAUSES:enable_actor_impact': 1414, 'SEC_LOCATED_IN:location_in': 763, 'SEC_EXPLOITED_BY:via_means': 637, 'SEC_CAUSES:enable_weakness_impact': 410, 'SEC_HAS_VERSION:remediation_fixe |

### posts and linked pages (887 records)

**SOFTWARE**: {"base rate (all non-description mentions)": {"value": 0.4441, "den": 9236}, "v4_document": {"precision": 0.4524, "attributed": 8847, "recall_of_matching_mentions": 0.9756, "ci95": [0.3842, 0.5174]}, "v5_scope": {"precision": 0.6486, "attributed": 589, "recall_of_matching_mentions": 0.0931, "ci95": [0.5664, 0.7277]}, "v5 by method": {"document_preamble": {"seen": 5205, "to_target": 0, "precision": null}, "no_cve_in_document": {"seen": 316, "to_target": 0, "precision": null}, "outside_cve_segments": {"seen": 1135, "to_target": 0, "precision": null}, "segment_inline": {"seen": 133, "to_target": 90, "precision": 0.5444}, "segment_inline+leading": {"seen": 1, "to_target": 1, "precision": 1.0}, "segment_inline+trailing": {"seen": 5, "to_target": 4, "precision": 0.25}, "segment_inline_item": {"seen": 8, "to_target": 5, "precision": 0.6}, "segment_inline_item+trailing": {"seen": 2, "to_target": 1, "precision": 1.0}, "segment_leading": {"seen": 83, "to_target": 59, "precision": 0.7458}, "segment_leading+trailing": {"seen": 2, "to_target": 2, "precision": 0.5}, "segment_trailing": {"seen": 2123, "to_target": 232, "precision": 0.8922}, "single_cve_document": {"seen": 223, "to_target": 195, "precision": 0.3846}}}

**ATTACK_VECTOR**: {"base rate (all non-description mentions)": {"value": 0.8036, "den": 672}, "v4_document": {"precision": 0.8403, "attributed": 476, "recall_of_matching_mentions": 0.7407, "ci95": [0.7757, 0.8985]}, "v5_scope": {"precision": 0.8961, "attributed": 77, "recall_of_matching_mentions": 0.1278, "ci95": [0.8194, 0.9583]}, "v5 by method": {"document_preamble": {"seen": 99, "to_target": 0, "precision": null}, "no_cve_in_document": {"seen": 138, "to_target": 0, "precision": null}, "outside_cve_segments": {"seen": 311, "to_target": 0, "precision": null}, "segment_inline": {"seen": 19, "to_target": 12, "precision": 0.9167}, "segment_inline+leading": {"seen": 1, "to_target": 1, "precision": 1.0}, "segment_inline_forward": {"seen": 1, "to_target": 1, "precision": 0.0}, "segment_leading": {"seen": 32, "to_target": 18, "precision": 0.9444}, "segment_trailing": {"seen": 13, "to_target": 2, "precision": 1.0}, "single_cve_document": {"seen": 58, "to_target": 43, "precision": 0.8837}}}

**IMPACT**: {"base rate (all non-description mentions)": {"value": 0.6877, "den": 6237}, "v4_document": {"precision": 0.6835, "attributed": 5595, "recall_of_matching_mentions": 0.8916, "ci95": [0.6093, 0.7572]}, "v5_scope": {"precision": 0.9375, "attributed": 432, "recall_of_matching_mentions": 0.0944, "ci95": [0.9046, 0.9648]}, "v5 by method": {"document_preamble": {"seen": 1824, "to_target": 0, "precision": null}, "no_cve_in_document": {"seen": 515, "to_target": 0, "precision": null}, "outside_cve_segments": {"seen": 928, "to_target": 0, "precision": null}, "segment_inline": {"seen": 77, "to_target": 38, "precision": 0.9474}, "segment_inline+leading": {"seen": 4, "to_target": 4, "precision": 1.0}, "segment_inline_forward": {"seen": 5, "to_target": 1, "precision": 1.0}, "segment_inline_forward+trailing": {"seen": 2, "to_target": 0, "precision": null}, "segment_inline_item+leading": {"seen": 2, "to_target": 0, "precision": null}, "segment_leading": {"seen": 206, "to_target": 52, "precision": 0.9423}, "segment_trailing": {"seen": 2562, "to_target": 240, "precision": 0.9667}, "single_cve_document": {"seen": 112, "to_target": 97, "precision": 0.8557}}}

**version pairs with a target-product software (version fits its CPE)**: {"D:explicit_adjacent_product_version": {"pairs": 397, "precision": 0.9647}, "D:v4_nearest_preceding_software": {"pairs": 489, "precision": 0.7853}, "post/page:explicit_adjacent_product_version": {"pairs": 123, "precision": 0.5528}, "post/page:v4_nearest_preceding_software": {"pairs": 2197, "precision": 0.604}}


## held-out fold 3 (2599 descriptions)

| metric | v3 production | v5 |
|---|---|---|
| access coverage (CVEs with AV) | 0.300 (720/2400) [0.282, 0.318] | 0.274 (658/2400) [0.257, 0.291] |
| access accuracy (first class = CVSS AV) | 0.910 (655/720) [0.889, 0.931] | 0.929 (611/658) [0.909, 0.947] |
| access mention precision | 0.891 (695/780) [0.869, 0.912] | 0.920 (631/686) [0.899, 0.938] |
| impact coverage | 0.230 (552/2400) [0.214, 0.247] | 0.458 (1098/2400) [0.438, 0.477] |
| impact rce consistent with C/I/A | 0.881 (267/303) | 0.861 (315/366) |
| impact dos consistent with C/I/A | 1.000 (180/180) | 1.000 (201/201) |
| impact info consistent with C/I/A | 1.000 (66/66) | 0.981 (262/267) |
| impact integrity consistent with C/I/A |  | 0.957 (198/207) |
| impact privesc consistent with C/I/A | 1.000 (35/35) | 0.945 (173/183) |
| impact bypass consistent with C/I/A | 1.000 (22/22) | 0.955 (64/67) |
| high C found by an implying impact | 0.238 (344/1446) | 0.435 (629/1446) |
| high I found by an implying impact | 0.243 (296/1218) | 0.442 (538/1218) |
| high A found by an implying impact | 0.274 (387/1412) | 0.319 (450/1412) |
| weakness coverage (mapped to a CWE) | 0.423 (741/1752) [0.400, 0.445] | 0.555 (972/1752) [0.532, 0.578] |
| weakness exact CWE (of mapped) | 0.780 (578/741) [0.749, 0.808] | 0.787 (765/972) [0.760, 0.812] |
| weakness same family (of mapped) | 0.964 (714/741) [0.949, 0.977] | 0.934 (908/972) [0.918, 0.949] |
| fixed versions = CPE up-to-excluding bound |  | 0.833 (45/54) |
| security mentions with an in-sentence SEC edge | 0.197 (1231/6244) [0.186, 0.209] | 0.458 (4397/9592) [0.444, 0.473] |
|   SOFTWARE mentions linked in-sentence | 0.615 (1223/1989) | 0.703 (1490/2119) |
|   VULN_TYPE mentions linked in-sentence | 0.000 (0/1110) | 0.327 (574/1755) |
|   IMPACT mentions linked in-sentence | 0.003 (3/994) | 0.512 (969/1894) |
|   ATTACK_VECTOR mentions linked in-sentence | 0.002 (3/1428) | 0.483 (1102/2280) |
|   CODE_ELEMENT mentions linked in-sentence | 0.000 (0/234) | 0.184 (194/1055) |
|   REMEDIATION mentions linked in-sentence | 0.000 (0/388) | 0.129 (50/388) |
| in-sentence SEC edges per description | 0.472 | 1.567 |
| in-sentence edges by label:pattern | {'SEC_HAS_VERSION:explicit_adjacent_product_version': 1223, 'SEC_CAUSES:dependency_rule': 3, 'SEC_HAS_SEVERITY:unambiguous_sentence_annotation': 1} | {'SEC_HAS_VERSION:explicit_adjacent_product_version': 1236, 'SEC_HAS_VERSION:v4_nearest_preceding_software': 889, 'SEC_CAUSES:enable_actor_impact': 797, 'SEC_LOCATED_IN:location_in': 324, 'SEC_EXPLOITED_BY:via_means': 317, 'SEC_CAUSES:enable_weakness_impact': 245, 'SEC_CAUSES:access_qualified_impact |

### posts and linked pages (326 records)

**SOFTWARE**: {"base rate (all non-description mentions)": {"value": 0.5567, "den": 2786}, "v4_document": {"precision": 0.5566, "attributed": 2781, "recall_of_matching_mentions": 0.9981, "ci95": [0.4994, 0.6149]}, "v5_scope": {"precision": 0.6154, "attributed": 312, "recall_of_matching_mentions": 0.1238, "ci95": [0.4554, 0.7307]}, "v5 by method": {"document_preamble": {"seen": 2169, "to_target": 0, "precision": null}, "no_cve_in_document": {"seen": 5, "to_target": 0, "precision": null}, "outside_cve_segments": {"seen": 236, "to_target": 0, "precision": null}, "segment_inline": {"seen": 72, "to_target": 51, "precision": 0.3922}, "segment_inline+leading": {"seen": 5, "to_target": 5, "precision": 0.8}, "segment_inline+trailing": {"seen": 1, "to_target": 1, "precision": 1.0}, "segment_inline_item": {"seen": 3, "to_target": 2, "precision": 1.0}, "segment_leading": {"seen": 92, "to_target": 67, "precision": 0.6567}, "segment_trailing": {"seen": 42, "to_target": 25, "precision": 0.56}, "single_cve_document": {"seen": 161, "to_target": 161, "precision": 0.6646}}}

**ATTACK_VECTOR**: {"base rate (all non-description mentions)": {"value": 0.8299, "den": 147}, "v4_document": {"precision": 0.8276, "attributed": 145, "recall_of_matching_mentions": 0.9836, "ci95": [0.711, 0.96]}, "v5_scope": {"precision": 0.7619, "attributed": 21, "recall_of_matching_mentions": 0.1311, "ci95": [0.5909, 0.9444]}, "v5 by method": {"document_preamble": {"seen": 4, "to_target": 0, "precision": null}, "no_cve_in_document": {"seen": 2, "to_target": 0, "precision": null}, "outside_cve_segments": {"seen": 79, "to_target": 0, "precision": null}, "segment_inline": {"seen": 11, "to_target": 5, "precision": 1.0}, "segment_leading": {"seen": 35, "to_target": 9, "precision": 0.4444}, "segment_trailing": {"seen": 12, "to_target": 3, "precision": 1.0}, "single_cve_document": {"seen": 4, "to_target": 4, "precision": 1.0}}}

**IMPACT**: {"base rate (all non-description mentions)": {"value": 0.8454, "den": 2167}, "v4_document": {"precision": 0.8451, "attributed": 2162, "recall_of_matching_mentions": 0.9973, "ci95": [0.7954, 0.8886]}, "v5_scope": {"precision": 0.9306, "attributed": 144, "recall_of_matching_mentions": 0.0731, "ci95": [0.8699, 0.9732]}, "v5 by method": {"document_preamble": {"seen": 1307, "to_target": 0, "precision": null}, "no_cve_in_document": {"seen": 5, "to_target": 0, "precision": null}, "outside_cve_segments": {"seen": 293, "to_target": 0, "precision": null}, "segment_inline": {"seen": 30, "to_target": 18, "precision": 1.0}, "segment_leading": {"seen": 198, "to_target": 34, "precision": 0.8824}, "segment_trailing": {"seen": 291, "to_target": 49, "precision": 0.9184}, "single_cve_document": {"seen": 43, "to_target": 43, "precision": 0.9535}}}

**version pairs with a target-product software (version fits its CPE)**: {"D:explicit_adjacent_product_version": {"pairs": 216, "precision": 0.9583}, "D:v4_nearest_preceding_software": {"pairs": 158, "precision": 0.943}, "post/page:explicit_adjacent_product_version": {"pairs": 94, "precision": 0.6596}, "post/page:v4_nearest_preceding_software": {"pairs": 307, "precision": 0.9609}}

