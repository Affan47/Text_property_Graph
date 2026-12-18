| Pattern | Judged right, kept | Judged right, removed | Judged wrong/unclear, kept | Judged wrong/unclear, removed | Precision before | Precision of kept |
|---|---|---|---|---|---|---|
| actor_subject_impact (description) | 24 | 1 | 0 | 0 | 1.00 | 1.00 |
| actor_subject_impact (post/page) | 18 | 0 | 1 | 6 | 0.72 | 0.95 |
| cve_segment (description) | 1 | 13 | 0 | 11 | 0.56 | 1.00 |
| cve_segment (post/page) | 25 | 0 | 0 | 0 | 1.00 | 1.00 |
| enable_actor_software (description) | 14 | 2 | 0 | 8 | 0.67 | 1.00 |
| enable_actor_software (post/page) | 2 | 1 | 0 | 0 | 1.00 | 1.00 |
| ALL | 84 | 17 | 1 | 25 | 0.80 | 0.99 |

Rows judged wrong or unclear:

| id | CVE | pattern | verdict | now | reviewer note |
|---|---|---|---|---|---|
| 4 | CVE-2022-21951 | enable_actor_software | unclear | removed | network is access condition, not an attacker |
| 5 | CVE-2022-21478 | enable_actor_software | unclear | removed | network is access condition, not an attacker |
| 6 | CVE-2022-21438 | enable_actor_software | unclear | removed | network is access condition, not an attacker |
| 7 | CVE-2022-28381 | cve_segment_inline | no | removed | only a related-issue reference to another CVE |
| 13 | CVE-2022-24066 | cve_segment_trailing | no | removed | CVE is the earlier incomplete-fix reference; simple-git affected by new issue |
| 28 | CVE-2022-29645 | actor_subject_impact | no | removed | obtaining firmware is a precondition |
| 29 | CVE-2021-27751 | actor_subject_impact | no | removed | obtaining session identifier is a precondition |
| 31 | CVE-2021-20295 | cve_segment_inline | no | removed | CVE page is a reference link, not a function |
| 33 | CVE-2022-21440 | enable_actor_software | unclear | removed | network is access condition, not an attacker |
| 38 | CVE-2021-20295 | cve_segment_inline | no | removed | module is not a function used by the CVE |
| 40 | CVE-2022-1433 | cve_segment_trailing | no | removed | CVE is a prior XSS; weakness is a different issue |
| 50 | CVE-2022-24066 | cve_segment_trailing | unclear | removed | CVE is the earlier fixed issue, not the one classified here |
| 51 | CVE-2022-0070 | cve_segment_trailing | unclear | removed | CVE appears only inside hotpatch package name |
| 52 | CVE-2022-33915 | cve_segment_trailing | unclear | removed | CVE in package name; Apache span too short |
| 62 | CVE-2021-26376 | actor_subject_impact | no | kept | gaining code execution is a precondition |
| 66 | CVE-2022-0573 | actor_subject_impact | no | removed | reading the repository is a precondition |
| 69 | CVE-2021-3100 | cve_segment_trailing | unclear | removed | CVE in package name; Apache span too short |
| 78 | CVE-2022-21417 | enable_actor_software | unclear | removed | network is access condition, not an attacker |
| 79 | CVE-2021-31559 | actor_subject_impact | no | removed | obtaining the certificate is a precondition |
| 81 | CVE-2021-3100 | cve_segment_trailing | unclear | removed | CVE appears only inside hotpatch package name |
| 93 | CVE-2022-30765 | actor_subject_impact | no | removed | gaining read access is a precondition |
| 97 | CVE-2022-28381 | cve_segment_inline | no | removed | related-issue CVE not classified as buffer overflow here |
| 106 | CVE-2022-21479 | enable_actor_software | unclear | removed | network is access condition, not an attacker |
| 116 | CVE-2022-21414 | enable_actor_software | unclear | removed | network is access condition, not an attacker |
| 120 | CVE-2022-24880 | enable_actor_software | no | removed | users extending Flask is not a threat; users not an attacker |
| 123 | CVE-2022-22454 | actor_subject_impact | no | removed | gaining a valid account is a precondition |
