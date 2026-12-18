# Security layer against NVD

## development folds 1-2 (5358 descriptions)

| metric | v3 production | v5 |
|---|---|---|
| access coverage (CVEs with AV) | 0.205 (1047/5107) [0.194, 0.216] | 0.175 (896/5107) [0.165, 0.186] |
| access accuracy (first class = CVSS AV) | 0.913 (956/1047) [0.897, 0.930] | 0.968 (867/896) [0.955, 0.979] |
| access mention precision | 0.894 (1090/1219) [0.874, 0.914] | 0.963 (928/964) [0.950, 0.974] |
| impact coverage | 0.250 (1275/5107) [0.238, 0.261] | 0.443 (2264/5107) [0.430, 0.456] |
| impact rce consistent with C/I/A | 0.867 (574/662) | 0.850 (656/772) |
| impact dos consistent with C/I/A | 0.995 (404/406) | 0.994 (465/468) |
| impact info consistent with C/I/A | 1.000 (114/114) | 0.991 (463/467) |
| impact integrity consistent with C/I/A |  | 0.908 (394/434) |
| impact privesc consistent with C/I/A | 0.991 (104/105) | 0.933 (335/359) |
| impact bypass consistent with C/I/A | 0.978 (45/46) | 0.993 (132/133) |
| high C found by an implying impact | 0.259 (751/2896) | 0.416 (1205/2896) |
| high I found by an implying impact | 0.260 (663/2549) | 0.427 (1088/2549) |
| high A found by an implying impact | 0.314 (941/2997) | 0.359 (1075/2997) |
| weakness coverage (mapped to a CWE) | 0.451 (1814/4026) [0.435, 0.466] | 0.590 (2377/4026) [0.575, 0.605] |
| weakness exact CWE (of mapped) | 0.792 (1436/1814) [0.773, 0.810] | 0.806 (1915/2377) [0.789, 0.821] |
| weakness same family (of mapped) | 0.981 (1779/1814) [0.974, 0.987] | 0.965 (2294/2377) [0.958, 0.972] |
| fixed versions = CPE up-to-excluding bound |  | 0.612 (101/165) |
| security mentions with an in-sentence SEC edge | 0.233 (2998/12844) [0.225, 0.242] | 0.464 (9075/19542) [0.454, 0.474] |
|   SOFTWARE mentions linked in-sentence | 0.645 (2950/4572) | 0.741 (3560/4803) |
|   VULN_TYPE mentions linked in-sentence | 0.000 (0/2343) | 0.314 (1151/3668) |
|   IMPACT mentions linked in-sentence | 0.012 (24/1962) | 0.497 (1770/3562) |
|   ATTACK_VECTOR mentions linked in-sentence | 0.010 (24/2444) | 0.430 (1698/3952) |
|   CODE_ELEMENT mentions linked in-sentence | 0.000 (0/500) | 0.276 (698/2534) |
|   REMEDIATION mentions linked in-sentence | 0.000 (0/846) | 0.187 (158/846) |
| in-sentence SEC edges per description | 0.555 | 1.542 |
| in-sentence edges by label:pattern | {'SEC_HAS_VERSION:explicit_adjacent_product_version': 2950, 'SEC_CAUSES:dependency_rule': 24} | {'SEC_HAS_VERSION:explicit_adjacent_product_version': 3018, 'SEC_HAS_VERSION:v4_nearest_preceding_software': 1488, 'SEC_CAUSES:enable_actor_impact': 1399, 'SEC_LOCATED_IN:location_in': 763, 'SEC_EXPLOITED_BY:via_means': 636, 'SEC_CAUSES:enable_weakness_impact': 407, 'SEC_HAS_VERSION:remediation_fixe |

### posts and linked pages (887 records)

**SOFTWARE**: {"base rate (all non-description mentions)": {"value": 0.4441, "den": 9236}, "v4_document": {"precision": 0.4524, "attributed": 8847, "recall_of_matching_mentions": 0.9756, "ci95": [0.3842, 0.5174]}, "v5_scope": {"precision": 0.6234, "attributed": 531, "recall_of_matching_mentions": 0.0807, "ci95": [0.5341, 0.7099]}, "v5 by method": {"document_preamble": {"seen": 5212, "to_target": 0, "precision": null}, "no_cve_in_document": {"seen": 316, "to_target": 0, "precision": null}, "outside_cve_segments": {"seen": 1164, "to_target": 0, "precision": null}, "segment_inline": {"seen": 92, "to_target": 81, "precision": 0.6173}, "segment_inline+leading": {"seen": 1, "to_target": 1, "precision": 1.0}, "segment_inline_list": {"seen": 14, "to_target": 6, "precision": 0.0}, "segment_inline_list+trailing": {"seen": 3, "to_target": 2, "precision": 0.5}, "segment_leading": {"seen": 83, "to_target": 59, "precision": 0.7458}, "segment_leading+trailing": {"seen": 2, "to_target": 2, "precision": 0.5}, "segment_trailing": {"seen": 2127, "to_target": 186, "precision": 0.8602}, "single_cve_document": {"seen": 222, "to_target": 194, "precision": 0.3814}}}

**ATTACK_VECTOR**: {"base rate (all non-description mentions)": {"value": 0.8036, "den": 672}, "v4_document": {"precision": 0.8403, "attributed": 476, "recall_of_matching_mentions": 0.7407, "ci95": [0.7757, 0.8985]}, "v5_scope": {"precision": 0.8961, "attributed": 77, "recall_of_matching_mentions": 0.1278, "ci95": [0.8194, 0.9583]}, "v5 by method": {"document_preamble": {"seen": 99, "to_target": 0, "precision": null}, "no_cve_in_document": {"seen": 138, "to_target": 0, "precision": null}, "outside_cve_segments": {"seen": 311, "to_target": 0, "precision": null}, "segment_inline": {"seen": 15, "to_target": 10, "precision": 1.0}, "segment_inline+leading": {"seen": 1, "to_target": 1, "precision": 1.0}, "segment_inline_list": {"seen": 5, "to_target": 3, "precision": 0.3333}, "segment_leading": {"seen": 32, "to_target": 18, "precision": 0.9444}, "segment_trailing": {"seen": 13, "to_target": 2, "precision": 1.0}, "single_cve_document": {"seen": 58, "to_target": 43, "precision": 0.8837}}}

**IMPACT**: {"base rate (all non-description mentions)": {"value": 0.6854, "den": 6167}, "v4_document": {"precision": 0.6816, "attributed": 5544, "recall_of_matching_mentions": 0.894, "ci95": [0.6137, 0.7598]}, "v5_scope": {"precision": 0.9293, "attributed": 368, "recall_of_matching_mentions": 0.0809, "ci95": [0.893, 0.9609]}, "v5 by method": {"document_preamble": {"seen": 1776, "to_target": 0, "precision": null}, "no_cve_in_document": {"seen": 496, "to_target": 0, "precision": null}, "outside_cve_segments": {"seen": 926, "to_target": 0, "precision": null}, "segment_inline": {"seen": 53, "to_target": 32, "precision": 0.9375}, "segment_inline+leading": {"seen": 2, "to_target": 2, "precision": 1.0}, "segment_inline_list": {"seen": 33, "to_target": 5, "precision": 1.0}, "segment_inline_list+trailing": {"seen": 33, "to_target": 2, "precision": 1.0}, "segment_leading": {"seen": 209, "to_target": 53, "precision": 0.9434}, "segment_trailing": {"seen": 2531, "to_target": 182, "precision": 0.956}, "single_cve_document": {"seen": 108, "to_target": 92, "precision": 0.8587}}}

**version pairs with a target-product software (version fits its CPE)**: {"D:explicit_adjacent_product_version": {"pairs": 397, "precision": 0.9647}, "D:v4_nearest_preceding_software": {"pairs": 489, "precision": 0.7853}, "post/page:explicit_adjacent_product_version": {"pairs": 123, "precision": 0.5528}, "post/page:v4_nearest_preceding_software": {"pairs": 2197, "precision": 0.604}}


## held-out fold 3 (2599 descriptions)

| metric | v3 production | v5 |
|---|---|---|
| access coverage (CVEs with AV) | 0.300 (720/2400) [0.282, 0.318] | 0.274 (658/2400) [0.257, 0.291] |
| access accuracy (first class = CVSS AV) | 0.910 (655/720) [0.889, 0.931] | 0.929 (611/658) [0.909, 0.947] |
| access mention precision | 0.891 (695/780) [0.869, 0.912] | 0.920 (631/686) [0.899, 0.938] |
| impact coverage | 0.230 (552/2400) [0.214, 0.247] | 0.454 (1089/2400) [0.434, 0.474] |
| impact rce consistent with C/I/A | 0.881 (267/303) | 0.861 (315/366) |
| impact dos consistent with C/I/A | 1.000 (180/180) | 1.000 (201/201) |
| impact info consistent with C/I/A | 1.000 (66/66) | 0.988 (253/256) |
| impact integrity consistent with C/I/A |  | 0.965 (193/200) |
| impact privesc consistent with C/I/A | 1.000 (35/35) | 0.945 (173/183) |
| impact bypass consistent with C/I/A | 1.000 (22/22) | 0.955 (64/67) |
| high C found by an implying impact | 0.238 (344/1446) | 0.430 (622/1446) |
| high I found by an implying impact | 0.243 (296/1218) | 0.443 (539/1218) |
| high A found by an implying impact | 0.274 (387/1412) | 0.319 (450/1412) |
| weakness coverage (mapped to a CWE) | 0.423 (741/1752) [0.400, 0.445] | 0.555 (972/1752) [0.532, 0.578] |
| weakness exact CWE (of mapped) | 0.780 (578/741) [0.749, 0.808] | 0.787 (765/972) [0.760, 0.812] |
| weakness same family (of mapped) | 0.964 (714/741) [0.949, 0.977] | 0.934 (908/972) [0.918, 0.949] |
| fixed versions = CPE up-to-excluding bound |  | 0.833 (45/54) |
| security mentions with an in-sentence SEC edge | 0.197 (1231/6244) [0.186, 0.209] | 0.456 (4362/9569) [0.441, 0.470] |
|   SOFTWARE mentions linked in-sentence | 0.615 (1223/1989) | 0.702 (1488/2119) |
|   VULN_TYPE mentions linked in-sentence | 0.000 (0/1110) | 0.327 (574/1755) |
|   IMPACT mentions linked in-sentence | 0.003 (3/994) | 0.509 (953/1871) |
|   ATTACK_VECTOR mentions linked in-sentence | 0.002 (3/1428) | 0.476 (1085/2280) |
|   CODE_ELEMENT mentions linked in-sentence | 0.000 (0/234) | 0.184 (194/1055) |
|   REMEDIATION mentions linked in-sentence | 0.000 (0/388) | 0.129 (50/388) |
| in-sentence SEC edges per description | 0.472 | 1.559 |
| in-sentence edges by label:pattern | {'SEC_HAS_VERSION:explicit_adjacent_product_version': 1223, 'SEC_CAUSES:dependency_rule': 3, 'SEC_HAS_SEVERITY:unambiguous_sentence_annotation': 1} | {'SEC_HAS_VERSION:explicit_adjacent_product_version': 1236, 'SEC_HAS_VERSION:v4_nearest_preceding_software': 889, 'SEC_CAUSES:enable_actor_impact': 795, 'SEC_LOCATED_IN:location_in': 324, 'SEC_EXPLOITED_BY:via_means': 316, 'SEC_CAUSES:enable_weakness_impact': 245, 'SEC_CAUSES:access_qualified_impact |

### posts and linked pages (326 records)

**SOFTWARE**: {"base rate (all non-description mentions)": {"value": 0.5567, "den": 2786}, "v4_document": {"precision": 0.5566, "attributed": 2781, "recall_of_matching_mentions": 0.9981, "ci95": [0.4994, 0.6149]}, "v5_scope": {"precision": 0.6104, "attributed": 308, "recall_of_matching_mentions": 0.1212, "ci95": [0.4412, 0.7252]}, "v5 by method": {"document_preamble": {"seen": 2170, "to_target": 0, "precision": null}, "no_cve_in_document": {"seen": 5, "to_target": 0, "precision": null}, "outside_cve_segments": {"seen": 238, "to_target": 0, "precision": null}, "segment_inline": {"seen": 68, "to_target": 50, "precision": 0.38}, "segment_inline+leading": {"seen": 6, "to_target": 6, "precision": 0.5}, "segment_inline_list": {"seen": 4, "to_target": 1, "precision": 1.0}, "segment_leading": {"seen": 91, "to_target": 65, "precision": 0.6769}, "segment_trailing": {"seen": 43, "to_target": 25, "precision": 0.56}, "single_cve_document": {"seen": 161, "to_target": 161, "precision": 0.6646}}}

**ATTACK_VECTOR**: {"base rate (all non-description mentions)": {"value": 0.8299, "den": 147}, "v4_document": {"precision": 0.8276, "attributed": 145, "recall_of_matching_mentions": 0.9836, "ci95": [0.711, 0.96]}, "v5_scope": {"precision": 0.7368, "attributed": 19, "recall_of_matching_mentions": 0.1148, "ci95": [0.5238, 0.9412]}, "v5 by method": {"document_preamble": {"seen": 4, "to_target": 0, "precision": null}, "no_cve_in_document": {"seen": 2, "to_target": 0, "precision": null}, "outside_cve_segments": {"seen": 79, "to_target": 0, "precision": null}, "segment_inline": {"seen": 6, "to_target": 2, "precision": 1.0}, "segment_inline_list": {"seen": 5, "to_target": 1, "precision": 1.0}, "segment_leading": {"seen": 35, "to_target": 9, "precision": 0.4444}, "segment_trailing": {"seen": 12, "to_target": 3, "precision": 1.0}, "single_cve_document": {"seen": 4, "to_target": 4, "precision": 1.0}}}

**IMPACT**: {"base rate (all non-description mentions)": {"value": 0.8425, "den": 2006}, "v4_document": {"precision": 0.8421, "attributed": 2001, "recall_of_matching_mentions": 0.997, "ci95": [0.7898, 0.891]}, "v5_scope": {"precision": 0.9237, "attributed": 131, "recall_of_matching_mentions": 0.0716, "ci95": [0.8605, 0.9737]}, "v5 by method": {"document_preamble": {"seen": 1157, "to_target": 0, "precision": null}, "no_cve_in_document": {"seen": 5, "to_target": 0, "precision": null}, "outside_cve_segments": {"seen": 292, "to_target": 0, "precision": null}, "segment_inline": {"seen": 12, "to_target": 8, "precision": 1.0}, "segment_inline_list": {"seen": 13, "to_target": 5, "precision": 1.0}, "segment_leading": {"seen": 198, "to_target": 34, "precision": 0.8824}, "segment_trailing": {"seen": 291, "to_target": 46, "precision": 0.913}, "single_cve_document": {"seen": 38, "to_target": 38, "precision": 0.9474}}}

**version pairs with a target-product software (version fits its CPE)**: {"D:explicit_adjacent_product_version": {"pairs": 216, "precision": 0.9583}, "D:v4_nearest_preceding_software": {"pairs": 158, "precision": 0.943}, "post/page:explicit_adjacent_product_version": {"pairs": 94, "precision": 0.6596}, "post/page:v4_nearest_preceding_software": {"pairs": 307, "precision": 0.9609}}

