# Security layer against NVD

## development folds 1-2 (5358 descriptions)

| metric | v3 production | v5 |
|---|---|---|
| access coverage (CVEs with AV) | 0.205 (1047/5107) [0.194, 0.216] | 0.175 (896/5107) [0.165, 0.186] |
| access accuracy (first class = CVSS AV) | 0.913 (956/1047) [0.897, 0.930] | 0.968 (867/896) [0.955, 0.979] |
| access mention precision | 0.894 (1090/1219) [0.874, 0.914] | 0.963 (928/964) [0.950, 0.974] |
| impact coverage | 0.250 (1275/5107) [0.238, 0.261] | 0.464 (2368/5107) [0.450, 0.477] |
| impact rce consistent with C/I/A | 0.867 (574/662) | 0.849 (654/770) |
| impact dos consistent with C/I/A | 0.995 (404/406) | 0.994 (465/468) |
| impact info consistent with C/I/A | 1.000 (114/114) | 0.981 (519/529) |
| impact integrity consistent with C/I/A |  | 0.914 (466/510) |
| impact privesc consistent with C/I/A | 0.991 (104/105) | 0.933 (333/357) |
| impact bypass consistent with C/I/A | 0.978 (45/46) | 0.993 (132/133) |
| high C found by an implying impact | 0.259 (751/2896) | 0.427 (1236/2896) |
| high I found by an implying impact | 0.260 (663/2549) | 0.437 (1113/2549) |
| high A found by an implying impact | 0.314 (941/2997) | 0.358 (1074/2997) |
| weakness coverage (mapped to a CWE) | 0.451 (1814/4026) [0.435, 0.466] | 0.590 (2377/4026) [0.575, 0.605] |
| weakness exact CWE (of mapped) | 0.792 (1436/1814) [0.773, 0.810] | 0.806 (1915/2377) [0.789, 0.821] |
| weakness same family (of mapped) | 0.981 (1779/1814) [0.974, 0.987] | 0.965 (2294/2377) [0.958, 0.972] |
| fixed versions = CPE up-to-excluding bound |  | 0.612 (101/165) |
| security mentions with an in-sentence SEC edge | 0.233 (2998/12844) [0.225, 0.242] | 0.467 (9205/19703) [0.457, 0.477] |
|   SOFTWARE mentions linked in-sentence | 0.645 (2950/4572) | 0.722 (3468/4803) |
|   VULN_TYPE mentions linked in-sentence | 0.000 (0/2343) | 0.303 (1113/3668) |
|   IMPACT mentions linked in-sentence | 0.012 (24/1962) | 0.511 (1902/3723) |
|   ATTACK_VECTOR mentions linked in-sentence | 0.010 (24/2444) | 0.462 (1827/3952) |
|   CODE_ELEMENT mentions linked in-sentence | 0.000 (0/500) | 0.276 (700/2534) |
|   REMEDIATION mentions linked in-sentence | 0.000 (0/846) | 0.188 (159/846) |
| in-sentence SEC edges per description | 0.555 | 1.567 |
| in-sentence edges by label:pattern | {'SEC_HAS_VERSION:explicit_adjacent_product_version': 2950, 'SEC_CAUSES:dependency_rule': 24} | {'SEC_HAS_VERSION:explicit_adjacent_product_version': 3018, 'SEC_CAUSES:enable_actor_impact': 1526, 'SEC_HAS_VERSION:v4_nearest_preceding_software': 1488, 'SEC_LOCATED_IN:location_in': 711, 'SEC_EXPLOITED_BY:via_means': 641, 'SEC_CAUSES:enable_weakness_impact': 420, 'SEC_HAS_VERSION:remediation_fixe |

### posts and linked pages (887 records)

**SOFTWARE**: {"base rate (all non-description mentions)": {"value": 0.4441, "den": 9236}, "v4_document": {"precision": 0.4524, "attributed": 8847, "recall_of_matching_mentions": 0.9756, "ci95": [0.3842, 0.5174]}, "v5_scope": {"precision": 0.648, "attributed": 588, "recall_of_matching_mentions": 0.0929, "ci95": [0.5659, 0.7273]}, "v5 by method": {"document_preamble": {"seen": 5204, "to_target": 0, "precision": null}, "no_cve_in_document": {"seen": 316, "to_target": 0, "precision": null}, "outside_cve_segments": {"seen": 1179, "to_target": 0, "precision": null}, "segment_inline": {"seen": 133, "to_target": 90, "precision": 0.5444}, "segment_inline+leading": {"seen": 1, "to_target": 1, "precision": 1.0}, "segment_inline+trailing": {"seen": 5, "to_target": 4, "precision": 0.25}, "segment_inline_item": {"seen": 8, "to_target": 5, "precision": 0.6}, "segment_inline_item+trailing": {"seen": 2, "to_target": 1, "precision": 1.0}, "segment_leading": {"seen": 83, "to_target": 59, "precision": 0.7458}, "segment_leading+trailing": {"seen": 2, "to_target": 2, "precision": 0.5}, "segment_trailing": {"seen": 2076, "to_target": 227, "precision": 0.8943}, "single_cve_document": {"seen": 227, "to_target": 199, "precision": 0.392}}}

**ATTACK_VECTOR**: {"base rate (all non-description mentions)": {"value": 0.8036, "den": 672}, "v4_document": {"precision": 0.8403, "attributed": 476, "recall_of_matching_mentions": 0.7407, "ci95": [0.7757, 0.8985]}, "v5_scope": {"precision": 0.8961, "attributed": 77, "recall_of_matching_mentions": 0.1278, "ci95": [0.8194, 0.9583]}, "v5 by method": {"document_preamble": {"seen": 99, "to_target": 0, "precision": null}, "no_cve_in_document": {"seen": 138, "to_target": 0, "precision": null}, "outside_cve_segments": {"seen": 311, "to_target": 0, "precision": null}, "segment_inline": {"seen": 19, "to_target": 12, "precision": 0.9167}, "segment_inline+leading": {"seen": 1, "to_target": 1, "precision": 1.0}, "segment_inline_forward": {"seen": 1, "to_target": 1, "precision": 0.0}, "segment_leading": {"seen": 32, "to_target": 18, "precision": 0.9444}, "segment_trailing": {"seen": 13, "to_target": 2, "precision": 1.0}, "single_cve_document": {"seen": 58, "to_target": 43, "precision": 0.8837}}}

**IMPACT**: {"base rate (all non-description mentions)": {"value": 0.6842, "den": 6364}, "v4_document": {"precision": 0.6799, "attributed": 5729, "recall_of_matching_mentions": 0.8946, "ci95": [0.6126, 0.7534]}, "v5_scope": {"precision": 0.9379, "attributed": 435, "recall_of_matching_mentions": 0.0937, "ci95": [0.9057, 0.9661]}, "v5 by method": {"document_preamble": {"seen": 1953, "to_target": 0, "precision": null}, "no_cve_in_document": {"seen": 510, "to_target": 0, "precision": null}, "outside_cve_segments": {"seen": 928, "to_target": 0, "precision": null}, "segment_inline": {"seen": 78, "to_target": 39, "precision": 0.9487}, "segment_inline+leading": {"seen": 4, "to_target": 4, "precision": 1.0}, "segment_inline_forward": {"seen": 5, "to_target": 1, "precision": 1.0}, "segment_inline_forward+trailing": {"seen": 2, "to_target": 0, "precision": null}, "segment_inline_item+leading": {"seen": 2, "to_target": 0, "precision": null}, "segment_leading": {"seen": 207, "to_target": 53, "precision": 0.9434}, "segment_trailing": {"seen": 2562, "to_target": 240, "precision": 0.9667}, "single_cve_document": {"seen": 113, "to_target": 98, "precision": 0.8571}}}

**version pairs with a target-product software (version fits its CPE)**: {"D:explicit_adjacent_product_version": {"pairs": 397, "precision": 0.9647}, "D:v4_nearest_preceding_software": {"pairs": 489, "precision": 0.7853}, "post/page:explicit_adjacent_product_version": {"pairs": 123, "precision": 0.5528}, "post/page:v4_nearest_preceding_software": {"pairs": 2197, "precision": 0.604}}


## held-out fold 3 (2599 descriptions)

| metric | v3 production | v5 |
|---|---|---|
| access coverage (CVEs with AV) | 0.300 (720/2400) [0.282, 0.318] | 0.274 (658/2400) [0.257, 0.291] |
| access accuracy (first class = CVSS AV) | 0.910 (655/720) [0.889, 0.931] | 0.929 (611/658) [0.909, 0.947] |
| access mention precision | 0.891 (695/780) [0.869, 0.912] | 0.920 (631/686) [0.899, 0.938] |
| impact coverage | 0.230 (552/2400) [0.214, 0.247] | 0.469 (1125/2400) [0.449, 0.489] |
| impact rce consistent with C/I/A | 0.881 (267/303) | 0.861 (315/366) |
| impact dos consistent with C/I/A | 1.000 (180/180) | 1.000 (201/201) |
| impact info consistent with C/I/A | 1.000 (66/66) | 0.979 (277/283) |
| impact integrity consistent with C/I/A |  | 0.959 (210/219) |
| impact privesc consistent with C/I/A | 1.000 (35/35) | 0.945 (173/183) |
| impact bypass consistent with C/I/A | 1.000 (22/22) | 0.955 (64/67) |
| high C found by an implying impact | 0.238 (344/1446) | 0.439 (635/1446) |
| high I found by an implying impact | 0.243 (296/1218) | 0.445 (542/1218) |
| high A found by an implying impact | 0.274 (387/1412) | 0.319 (450/1412) |
| weakness coverage (mapped to a CWE) | 0.423 (741/1752) [0.400, 0.445] | 0.555 (972/1752) [0.532, 0.578] |
| weakness exact CWE (of mapped) | 0.780 (578/741) [0.749, 0.808] | 0.787 (765/972) [0.760, 0.812] |
| weakness same family (of mapped) | 0.964 (714/741) [0.949, 0.977] | 0.934 (908/972) [0.918, 0.949] |
| fixed versions = CPE up-to-excluding bound |  | 0.833 (45/54) |
| security mentions with an in-sentence SEC edge | 0.197 (1231/6244) [0.186, 0.209] | 0.459 (4418/9627) [0.444, 0.473] |
|   SOFTWARE mentions linked in-sentence | 0.615 (1223/1989) | 0.690 (1461/2119) |
|   VULN_TYPE mentions linked in-sentence | 0.000 (0/1110) | 0.323 (566/1755) |
|   IMPACT mentions linked in-sentence | 0.003 (3/994) | 0.517 (998/1929) |
|   ATTACK_VECTOR mentions linked in-sentence | 0.002 (3/1428) | 0.496 (1131/2280) |
|   CODE_ELEMENT mentions linked in-sentence | 0.000 (0/234) | 0.184 (194/1055) |
|   REMEDIATION mentions linked in-sentence | 0.000 (0/388) | 0.129 (50/388) |
| in-sentence SEC edges per description | 0.472 | 1.577 |
| in-sentence edges by label:pattern | {'SEC_HAS_VERSION:explicit_adjacent_product_version': 1223, 'SEC_CAUSES:dependency_rule': 3, 'SEC_HAS_SEVERITY:unambiguous_sentence_annotation': 1} | {'SEC_HAS_VERSION:explicit_adjacent_product_version': 1236, 'SEC_HAS_VERSION:v4_nearest_preceding_software': 889, 'SEC_CAUSES:enable_actor_impact': 832, 'SEC_EXPLOITED_BY:via_means': 318, 'SEC_LOCATED_IN:location_in': 309, 'SEC_CAUSES:enable_weakness_impact': 252, 'SEC_CAUSES:access_qualified_impact |

### posts and linked pages (326 records)

**SOFTWARE**: {"base rate (all non-description mentions)": {"value": 0.5567, "den": 2786}, "v4_document": {"precision": 0.5566, "attributed": 2781, "recall_of_matching_mentions": 0.9981, "ci95": [0.4994, 0.6149]}, "v5_scope": {"precision": 0.6194, "attributed": 310, "recall_of_matching_mentions": 0.1238, "ci95": [0.4625, 0.7401]}, "v5 by method": {"document_preamble": {"seen": 2171, "to_target": 0, "precision": null}, "no_cve_in_document": {"seen": 5, "to_target": 0, "precision": null}, "outside_cve_segments": {"seen": 236, "to_target": 0, "precision": null}, "segment_inline": {"seen": 72, "to_target": 51, "precision": 0.3922}, "segment_inline+leading": {"seen": 5, "to_target": 5, "precision": 0.8}, "segment_inline+trailing": {"seen": 1, "to_target": 1, "precision": 1.0}, "segment_inline_item": {"seen": 3, "to_target": 2, "precision": 1.0}, "segment_leading": {"seen": 92, "to_target": 67, "precision": 0.6567}, "segment_trailing": {"seen": 38, "to_target": 21, "precision": 0.5714}, "single_cve_document": {"seen": 163, "to_target": 163, "precision": 0.6687}}}

**ATTACK_VECTOR**: {"base rate (all non-description mentions)": {"value": 0.8299, "den": 147}, "v4_document": {"precision": 0.8276, "attributed": 145, "recall_of_matching_mentions": 0.9836, "ci95": [0.711, 0.96]}, "v5_scope": {"precision": 0.7619, "attributed": 21, "recall_of_matching_mentions": 0.1311, "ci95": [0.5909, 0.9444]}, "v5 by method": {"document_preamble": {"seen": 4, "to_target": 0, "precision": null}, "no_cve_in_document": {"seen": 2, "to_target": 0, "precision": null}, "outside_cve_segments": {"seen": 79, "to_target": 0, "precision": null}, "segment_inline": {"seen": 11, "to_target": 5, "precision": 1.0}, "segment_leading": {"seen": 35, "to_target": 9, "precision": 0.4444}, "segment_trailing": {"seen": 12, "to_target": 3, "precision": 1.0}, "single_cve_document": {"seen": 4, "to_target": 4, "precision": 1.0}}}

**IMPACT**: {"base rate (all non-description mentions)": {"value": 0.8455, "den": 2168}, "v4_document": {"precision": 0.8451, "attributed": 2162, "recall_of_matching_mentions": 0.9967, "ci95": [0.7954, 0.8886]}, "v5_scope": {"precision": 0.9306, "attributed": 144, "recall_of_matching_mentions": 0.0731, "ci95": [0.8699, 0.9732]}, "v5 by method": {"document_preamble": {"seen": 1307, "to_target": 0, "precision": null}, "no_cve_in_document": {"seen": 6, "to_target": 0, "precision": null}, "outside_cve_segments": {"seen": 293, "to_target": 0, "precision": null}, "segment_inline": {"seen": 30, "to_target": 18, "precision": 1.0}, "segment_leading": {"seen": 198, "to_target": 34, "precision": 0.8824}, "segment_trailing": {"seen": 291, "to_target": 49, "precision": 0.9184}, "single_cve_document": {"seen": 43, "to_target": 43, "precision": 0.9535}}}

**version pairs with a target-product software (version fits its CPE)**: {"D:explicit_adjacent_product_version": {"pairs": 216, "precision": 0.9583}, "D:v4_nearest_preceding_software": {"pairs": 158, "precision": 0.943}, "post/page:explicit_adjacent_product_version": {"pairs": 94, "precision": 0.6596}, "post/page:v4_nearest_preceding_software": {"pairs": 307, "precision": 0.9609}}

