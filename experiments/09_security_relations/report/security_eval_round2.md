# Security layer against NVD

## development folds 1-2 (5358 descriptions)

| metric | v3 production | v5 |
|---|---|---|
| access coverage (CVEs with AV) | 0.205 (1047/5107) [0.194, 0.216] | 0.175 (896/5107) [0.165, 0.186] |
| access accuracy (first class = CVSS AV) | 0.913 (956/1047) [0.897, 0.930] | 0.968 (867/896) [0.955, 0.979] |
| access mention precision | 0.894 (1090/1219) [0.874, 0.914] | 0.963 (928/964) [0.950, 0.974] |
| impact coverage | 0.250 (1275/5107) [0.238, 0.261] | 0.469 (2395/5107) [0.456, 0.482] |
| impact rce consistent with C/I/A | 0.867 (574/662) | 0.850 (657/773) |
| impact dos consistent with C/I/A | 0.995 (404/406) | 0.994 (465/468) |
| impact info consistent with C/I/A | 1.000 (114/114) | 0.976 (534/547) |
| impact integrity consistent with C/I/A |  | 0.907 (480/529) |
| impact privesc consistent with C/I/A | 0.991 (104/105) | 0.933 (337/361) |
| impact bypass consistent with C/I/A | 0.978 (45/46) | 0.993 (132/133) |
| high C found by an implying impact | 0.259 (751/2896) | 0.429 (1242/2896) |
| high I found by an implying impact | 0.260 (663/2549) | 0.441 (1124/2549) |
| high A found by an implying impact | 0.314 (941/2997) | 0.359 (1075/2997) |
| weakness coverage (mapped to a CWE) | 0.451 (1814/4026) [0.435, 0.466] | 0.590 (2377/4026) [0.575, 0.605] |
| weakness exact CWE (of mapped) | 0.792 (1436/1814) [0.773, 0.810] | 0.806 (1915/2377) [0.789, 0.821] |
| weakness same family (of mapped) | 0.981 (1779/1814) [0.974, 0.987] | 0.965 (2294/2377) [0.958, 0.972] |
| fixed versions = CPE up-to-excluding bound |  | 0.612 (101/165) |
| security mentions with an in-sentence SEC edge | 0.233 (2998/12844) [0.225, 0.242] | 0.479 (9474/19797) [0.468, 0.489] |
|   SOFTWARE mentions linked in-sentence | 0.645 (2950/4572) | 0.748 (3591/4803) |
|   VULN_TYPE mentions linked in-sentence | 0.000 (0/2343) | 0.317 (1163/3668) |
|   IMPACT mentions linked in-sentence | 0.012 (24/1962) | 0.515 (1945/3779) |
|   ATTACK_VECTOR mentions linked in-sentence | 0.010 (24/2444) | 0.471 (1861/3952) |
|   CODE_ELEMENT mentions linked in-sentence | 0.000 (0/500) | 0.274 (705/2572) |
|   REMEDIATION mentions linked in-sentence | 0.000 (0/846) | 0.188 (159/846) |
| in-sentence SEC edges per description | 0.555 | 1.597 |
| in-sentence edges by label:pattern | {'SEC_HAS_VERSION:explicit_adjacent_product_version': 2950, 'SEC_CAUSES:dependency_rule': 24} | {'SEC_HAS_VERSION:explicit_adjacent_product_version': 3018, 'SEC_CAUSES:enable_actor_impact': 1528, 'SEC_HAS_VERSION:v4_nearest_preceding_software': 1488, 'SEC_LOCATED_IN:location_in': 767, 'SEC_EXPLOITED_BY:via_means': 643, 'SEC_CAUSES:enable_weakness_impact': 420, 'SEC_CAUSES:actor_subject_impact' |

### posts and linked pages (887 records)

**SOFTWARE**: {"base rate (all non-description mentions)": {"value": 0.4441, "den": 9236}, "v4_document": {"precision": 0.4524, "attributed": 8847, "recall_of_matching_mentions": 0.9756, "ci95": [0.3842, 0.5174]}, "v5_scope": {"precision": 0.6262, "attributed": 618, "recall_of_matching_mentions": 0.0943, "ci95": [0.5404, 0.7035]}, "v5 by method": {"document_preamble": {"seen": 5195, "to_target": 0, "precision": null}, "no_cve_in_document": {"seen": 316, "to_target": 0, "precision": null}, "outside_cve_segments": {"seen": 1122, "to_target": 0, "precision": null}, "segment_inline": {"seen": 165, "to_target": 122, "precision": 0.4672}, "segment_inline+leading": {"seen": 1, "to_target": 1, "precision": 1.0}, "segment_inline+trailing": {"seen": 139, "to_target": 65, "precision": 0.9231}, "segment_leading": {"seen": 83, "to_target": 59, "precision": 0.7458}, "segment_leading+trailing": {"seen": 2, "to_target": 2, "precision": 0.5}, "segment_trailing": {"seen": 1991, "to_target": 175, "precision": 0.8571}, "single_cve_document": {"seen": 222, "to_target": 194, "precision": 0.3814}}}

**ATTACK_VECTOR**: {"base rate (all non-description mentions)": {"value": 0.8036, "den": 672}, "v4_document": {"precision": 0.8403, "attributed": 476, "recall_of_matching_mentions": 0.7407, "ci95": [0.7757, 0.8985]}, "v5_scope": {"precision": 0.8961, "attributed": 77, "recall_of_matching_mentions": 0.1278, "ci95": [0.8194, 0.9583]}, "v5 by method": {"document_preamble": {"seen": 99, "to_target": 0, "precision": null}, "no_cve_in_document": {"seen": 138, "to_target": 0, "precision": null}, "outside_cve_segments": {"seen": 311, "to_target": 0, "precision": null}, "segment_inline": {"seen": 20, "to_target": 13, "precision": 0.8462}, "segment_inline+leading": {"seen": 1, "to_target": 1, "precision": 1.0}, "segment_inline+trailing": {"seen": 2, "to_target": 0, "precision": null}, "segment_leading": {"seen": 32, "to_target": 18, "precision": 0.9444}, "segment_trailing": {"seen": 11, "to_target": 2, "precision": 1.0}, "single_cve_document": {"seen": 58, "to_target": 43, "precision": 0.8837}}}

**IMPACT**: {"base rate (all non-description mentions)": {"value": 0.6847, "den": 6407}, "v4_document": {"precision": 0.6801, "attributed": 5736, "recall_of_matching_mentions": 0.8892, "ci95": [0.6094, 0.7528]}, "v5_scope": {"precision": 0.9356, "attributed": 435, "recall_of_matching_mentions": 0.0928, "ci95": [0.9023, 0.9627]}, "v5 by method": {"document_preamble": {"seen": 1949, "to_target": 0, "precision": null}, "no_cve_in_document": {"seen": 541, "to_target": 0, "precision": null}, "outside_cve_segments": {"seen": 927, "to_target": 0, "precision": null}, "segment_inline": {"seen": 94, "to_target": 43, "precision": 0.9535}, "segment_inline+leading": {"seen": 6, "to_target": 4, "precision": 1.0}, "segment_inline+trailing": {"seen": 167, "to_target": 61, "precision": 0.9508}, "segment_leading": {"seen": 209, "to_target": 53, "precision": 0.9434}, "segment_trailing": {"seen": 2397, "to_target": 173, "precision": 0.9711}, "single_cve_document": {"seen": 117, "to_target": 101, "precision": 0.8515}}}

**version pairs with a target-product software (version fits its CPE)**: {"D:explicit_adjacent_product_version": {"pairs": 397, "precision": 0.9647}, "D:v4_nearest_preceding_software": {"pairs": 489, "precision": 0.7853}, "post/page:explicit_adjacent_product_version": {"pairs": 123, "precision": 0.5528}, "post/page:v4_nearest_preceding_software": {"pairs": 2197, "precision": 0.604}}


## held-out fold 3 (2599 descriptions)

| metric | v3 production | v5 |
|---|---|---|
| access coverage (CVEs with AV) | 0.300 (720/2400) [0.282, 0.318] | 0.274 (658/2400) [0.257, 0.291] |
| access accuracy (first class = CVSS AV) | 0.910 (655/720) [0.889, 0.931] | 0.929 (611/658) [0.909, 0.947] |
| access mention precision | 0.891 (695/780) [0.869, 0.912] | 0.920 (631/686) [0.899, 0.938] |
| impact coverage | 0.230 (552/2400) [0.214, 0.247] | 0.473 (1135/2400) [0.453, 0.493] |
| impact rce consistent with C/I/A | 0.881 (267/303) | 0.861 (315/366) |
| impact dos consistent with C/I/A | 1.000 (180/180) | 1.000 (201/201) |
| impact info consistent with C/I/A | 1.000 (66/66) | 0.979 (284/290) |
| impact integrity consistent with C/I/A |  | 0.952 (218/229) |
| impact privesc consistent with C/I/A | 1.000 (35/35) | 0.945 (173/183) |
| impact bypass consistent with C/I/A | 1.000 (22/22) | 0.955 (64/67) |
| high C found by an implying impact | 0.238 (344/1446) | 0.441 (638/1446) |
| high I found by an implying impact | 0.243 (296/1218) | 0.448 (545/1218) |
| high A found by an implying impact | 0.274 (387/1412) | 0.319 (450/1412) |
| weakness coverage (mapped to a CWE) | 0.423 (741/1752) [0.400, 0.445] | 0.555 (972/1752) [0.532, 0.578] |
| weakness exact CWE (of mapped) | 0.780 (578/741) [0.749, 0.808] | 0.787 (765/972) [0.760, 0.812] |
| weakness same family (of mapped) | 0.964 (714/741) [0.949, 0.977] | 0.934 (908/972) [0.918, 0.949] |
| fixed versions = CPE up-to-excluding bound |  | 0.833 (45/54) |
| security mentions with an in-sentence SEC edge | 0.197 (1231/6244) [0.186, 0.209] | 0.466 (4507/9681) [0.451, 0.480] |
|   SOFTWARE mentions linked in-sentence | 0.615 (1223/1989) | 0.707 (1498/2119) |
|   VULN_TYPE mentions linked in-sentence | 0.000 (0/1110) | 0.331 (581/1755) |
|   IMPACT mentions linked in-sentence | 0.003 (3/994) | 0.520 (1016/1954) |
|   ATTACK_VECTOR mentions linked in-sentence | 0.002 (3/1428) | 0.503 (1146/2280) |
|   CODE_ELEMENT mentions linked in-sentence | 0.000 (0/234) | 0.182 (197/1084) |
|   REMEDIATION mentions linked in-sentence | 0.000 (0/388) | 0.129 (50/388) |
| in-sentence SEC edges per description | 0.472 | 1.6 |
| in-sentence edges by label:pattern | {'SEC_HAS_VERSION:explicit_adjacent_product_version': 1223, 'SEC_CAUSES:dependency_rule': 3, 'SEC_HAS_SEVERITY:unambiguous_sentence_annotation': 1} | {'SEC_HAS_VERSION:explicit_adjacent_product_version': 1236, 'SEC_HAS_VERSION:v4_nearest_preceding_software': 889, 'SEC_CAUSES:enable_actor_impact': 832, 'SEC_LOCATED_IN:location_in': 324, 'SEC_EXPLOITED_BY:via_means': 320, 'SEC_CAUSES:enable_weakness_impact': 252, 'SEC_CAUSES:access_qualified_impact |

### posts and linked pages (326 records)

**SOFTWARE**: {"base rate (all non-description mentions)": {"value": 0.5567, "den": 2786}, "v4_document": {"precision": 0.5566, "attributed": 2781, "recall_of_matching_mentions": 0.9981, "ci95": [0.4994, 0.6149]}, "v5_scope": {"precision": 0.6154, "attributed": 312, "recall_of_matching_mentions": 0.1238, "ci95": [0.4554, 0.7307]}, "v5 by method": {"document_preamble": {"seen": 2169, "to_target": 0, "precision": null}, "no_cve_in_document": {"seen": 5, "to_target": 0, "precision": null}, "outside_cve_segments": {"seen": 234, "to_target": 0, "precision": null}, "segment_inline": {"seen": 77, "to_target": 53, "precision": 0.4151}, "segment_inline+leading": {"seen": 8, "to_target": 8, "precision": 0.625}, "segment_inline+trailing": {"seen": 2, "to_target": 2, "precision": 0.5}, "segment_leading": {"seen": 89, "to_target": 64, "precision": 0.6719}, "segment_trailing": {"seen": 41, "to_target": 24, "precision": 0.5833}, "single_cve_document": {"seen": 161, "to_target": 161, "precision": 0.6646}}}

**ATTACK_VECTOR**: {"base rate (all non-description mentions)": {"value": 0.8299, "den": 147}, "v4_document": {"precision": 0.8276, "attributed": 145, "recall_of_matching_mentions": 0.9836, "ci95": [0.711, 0.96]}, "v5_scope": {"precision": 0.7619, "attributed": 21, "recall_of_matching_mentions": 0.1311, "ci95": [0.5909, 0.9444]}, "v5 by method": {"document_preamble": {"seen": 4, "to_target": 0, "precision": null}, "no_cve_in_document": {"seen": 2, "to_target": 0, "precision": null}, "outside_cve_segments": {"seen": 79, "to_target": 0, "precision": null}, "segment_inline": {"seen": 11, "to_target": 5, "precision": 1.0}, "segment_leading": {"seen": 35, "to_target": 9, "precision": 0.4444}, "segment_trailing": {"seen": 12, "to_target": 3, "precision": 1.0}, "single_cve_document": {"seen": 4, "to_target": 4, "precision": 1.0}}}

**IMPACT**: {"base rate (all non-description mentions)": {"value": 0.8456, "den": 2170}, "v4_document": {"precision": 0.8451, "attributed": 2162, "recall_of_matching_mentions": 0.9956, "ci95": [0.7954, 0.8886]}, "v5_scope": {"precision": 0.9291, "attributed": 141, "recall_of_matching_mentions": 0.0714, "ci95": [0.8699, 0.9724]}, "v5 by method": {"document_preamble": {"seen": 1307, "to_target": 0, "precision": null}, "no_cve_in_document": {"seen": 8, "to_target": 0, "precision": null}, "outside_cve_segments": {"seen": 293, "to_target": 0, "precision": null}, "segment_inline": {"seen": 30, "to_target": 18, "precision": 1.0}, "segment_inline+leading": {"seen": 12, "to_target": 3, "precision": 1.0}, "segment_leading": {"seen": 186, "to_target": 31, "precision": 0.871}, "segment_trailing": {"seen": 291, "to_target": 46, "precision": 0.913}, "single_cve_document": {"seen": 43, "to_target": 43, "precision": 0.9535}}}

**version pairs with a target-product software (version fits its CPE)**: {"D:explicit_adjacent_product_version": {"pairs": 216, "precision": 0.9583}, "D:v4_nearest_preceding_software": {"pairs": 158, "precision": 0.943}, "post/page:explicit_adjacent_product_version": {"pairs": 94, "precision": 0.6596}, "post/page:v4_nearest_preceding_software": {"pairs": 307, "precision": 0.9609}}

