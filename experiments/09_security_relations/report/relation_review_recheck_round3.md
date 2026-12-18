| Pattern | Judged right, kept | Judged right, removed | Judged wrong/unclear, kept | Judged wrong/unclear, removed | Precision before | Precision of kept |
|---|---|---|---|---|---|---|
| access_qualified_impact | 20 | 0 | 0 | 0 | 1.00 | 1.00 |
| actor_subject_impact | 13 | 5 | 0 | 2 | 0.90 | 1.00 |
| adjacent_cwe | 3 | 0 | 0 | 0 | 1.00 | 1.00 |
| cve_segment | 11 | 7 | 3 | 9 | 0.60 | 0.79 |
| enable_actor_impact | 18 | 1 | 1 | 0 | 0.95 | 0.95 |
| enable_actor_software | 0 | 9 | 0 | 11 | 0.45 | 0.00 |
| enable_weakness_impact | 18 | 1 | 1 | 0 | 0.95 | 0.95 |
| location_in | 19 | 0 | 1 | 0 | 0.95 | 0.95 |
| location_of | 20 | 0 | 0 | 0 | 1.00 | 1.00 |
| location_on | 1 | 0 | 0 | 0 | 1.00 | 1.00 |
| remediation_fixed_version | 20 | 0 | 0 | 0 | 1.00 | 1.00 |
| via_means | 20 | 0 | 0 | 0 | 1.00 | 1.00 |
| ALL | 163 | 23 | 6 | 22 | 0.87 | 0.96 |

Rows judged wrong or unclear:

| id | CVE | pattern | verdict | now | reviewer note |
|---|---|---|---|---|---|
| 34 | CVE-2021-26375 | actor_subject_impact | no | removed | Attacker precondition (can already execute code), not caused by it. |
| 35 | CVE-2021-39059 | actor_subject_impact | no | removed | Users accessing server is not an impact; not a causal link. |
| 45 | CVE-2022-27632 | enable_actor_impact | unclear | kept | Sentence trimmed; marked spans not visible. |
| 67 | CVE-2021-25119 | enable_actor_software | no | removed | PHP is uploaded file type, not a threatened product. |
| 69 | CVE-2022-24108 | enable_actor_software | no | removed | PHP object injected; target is OpenCart module, not PHP. |
| 70 | CVE-2022-30286 | enable_actor_software | no | removed | Target is PyScript; Python is just the source language. |
| 72 | CVE-2022-30286 | enable_actor_software | no | removed | Target is PyScript; Python is just the source language. |
| 73 | CVE-2022-1390 | enable_actor_software | no | removed | PHP is an environment condition, not the target. |
| 74 | CVE-2022-24247 | enable_actor_software | no | removed | PHP process permissions context; target not PHP. |
| 77 | CVE-2022-30966 | enable_actor_software | unclear | removed | Targets the GitLab plugin of Jenkins; users not attackers precisely. |
| 78 | CVE-2021-42644 | enable_actor_software | no | removed | PHP is the written code, not the threatened product. |
| 80 | CVE-2022-24108 | enable_actor_software | no | removed | PHP object injected; target is OpenCart module. |
| 81 | CVE-2022-24248 | enable_actor_software | no | removed | PHP process permissions context; target not PHP. |
| 82 | CVE-2022-31098 | enable_actor_software | unclear | removed | Target is Weave GitOps; Kubernetes clusters are data source. |
| 101 | CVE-2022-29008 | enable_weakness_impact | unclear | kept | Changing numeric value is an action, not an impact. |
| 114 | CVE-2022-2000 | location_in | no | kept | GitHub is the hosting site; product is vim/vim. |
| 185 | CVE-2022-28247 | cve_segment_inline | no | removed | Free is part of "Use After Free", not a function used. |
| 187 | CVE-2021-34591 | cve_segment_leading | unclear | kept | Random key is a mechanism, not a function the CVE uses. |
| 188 | CVE-2022-28263 | cve_segment_inline | no | removed | Free is part of "Use After Free", not a function used. |
| 194 | CVE-2022-34918 | cve_segment_inline | no | removed | Sentence says this is a different vulnerability than the CVE. |
| 197 | CVE-2022-28255 | cve_segment_trailing | no | removed | Free is part of "Use After Free", not a function used. |
| 203 | CVE-2022-28241 | cve_segment_trailing | no | removed | Free is part of "Use After Free", not a function used. |
| 206 | CVE-2022-23676 | cve_segment_leading | no | kept | Firmware upgrade mentioned as attack means, not mitigation. |
| 207 | CVE-2022-0807 | cve_segment_leading | unclear | kept | Attacker generic to list of CVEs; not specific to this CVE. |
| 209 | CVE-2022-0540 | cve_segment_inline | no | removed | Low belongs to another CVE; this one is critical. |
| 210 | CVE-2022-27797 | cve_segment_trailing | no | removed | Free is part of "Use After Free", not a function used. |
| 212 | CVE-2021-33025 | cve_segment_inline | unclear | removed | File name not a function; CVE-to-file mapping ambiguous. |
| 213 | CVE-2021-34085 | cve_segment_inline | no | removed | Sentence says a different vulnerability than this CVE. |
