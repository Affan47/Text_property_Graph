## 1. File integrity and field inventory

| collection   |   MB |   records |   unique CVEs |   fields (union) |   CVEs with NaN values |   raw NaN tokens | sha256 (first 16)   |
|:-------------|-----:|----------:|--------------:|-----------------:|-----------------------:|-----------------:|:--------------------|
| multisource  |  170 |      5968 |          5968 |               51 |                      0 |               12 | 506ae7da7c9202ca    |
| reddit       |  526 |     44985 |         44985 |               34 |                      0 |              320 | b74b501609d68046    |

Fields only in multisource (17): orig_attack_complexity, orig_attack_vector, orig_availability_impact, orig_confidentiality_impact, orig_cvss_score, orig_cvss_version, orig_description, orig_integrity_impact, orig_privileges_required, orig_scope, orig_user_interaction, summ_github_only_urls_fast.gpt-oss:120b, summ_non_github_urls_fast.gpt-oss:120b, url_change_dates, url_dates_status, url_log_github_only_urls, url_log_non_github_urls. Fields only in Reddit: none.

Field presence (a field can be present but empty):

| collection   | field                                   |   present % |   non-empty % | types                     |
|:-------------|:----------------------------------------|------------:|--------------:|:--------------------------|
| multisource  | vckev_xdb                               |       100.0 |           5.3 | NoneType:5420, list:548   |
| multisource  | vckev_cwes                              |       100.0 |           5.4 | NoneType:5420, list:548   |
| multisource  | cisa_date_added                         |       100.0 |           5.7 | NoneType:5626, str:342    |
| multisource  | due_date                                |       100.0 |           5.7 | NoneType:5626, str:342    |
| multisource  | vendor_project                          |       100.0 |           9.2 | NoneType:5420, str:548    |
| multisource  | vckev_date_added                        |       100.0 |           9.2 | NoneType:5420, str:548    |
| multisource  | vckev_known_ransomware_campaign_use     |       100.0 |           9.2 | NoneType:5420, str:548    |
| multisource  | vckev_reported_exploited_by_canaries    |       100.0 |           9.2 | NoneType:5420, bool:548   |
| multisource  | vckev_reported_exploitation             |       100.0 |           9.2 | NoneType:5420, list:548   |
| multisource  | vckev_updated_at                        |       100.0 |           9.2 | NoneType:5420, str:548    |
| multisource  | url_log_non_github_urls                 |        14.1 |          14.1 | str:843                   |
| multisource  | summ_github_only_urls_fast.gpt-oss:120b |       100.0 |          21.3 | str:5968                  |
| multisource  | github_only_urls                        |       100.0 |          25.9 | list:5968                 |
| multisource  | epss_version_change_day                 |       100.0 |          27.7 | NoneType:4317, int:1651   |
| multisource  | epss_version_change_date                |       100.0 |          27.7 | NoneType:4317, str:1651   |
| multisource  | summ_non_github_urls_fast.gpt-oss:120b  |       100.0 |          70.0 | str:5966, NoneType:2      |
| multisource  | url_log_github_only_urls                |        74.6 |          74.6 | str:4454                  |
| multisource  | non_github_urls                         |       100.0 |          90.1 | list:5968                 |
| multisource  | epss_from_to_version                    |       100.0 |          94.9 | str:5663, NoneType:305    |
| multisource  | orig_user_interaction                   |       100.0 |          95.8 | str:5716, NoneType:252    |
| multisource  | orig_scope                              |       100.0 |          95.8 | str:5716, NoneType:252    |
| multisource  | orig_cvss_version                       |       100.0 |          97.0 | float:5786, NoneType:182  |
| multisource  | orig_cvss_score                         |       100.0 |          97.0 | float:5786, NoneType:182  |
| multisource  | orig_attack_vector                      |       100.0 |          97.0 | str:5786, NoneType:182    |
| multisource  | orig_attack_complexity                  |       100.0 |          97.0 | str:5786, NoneType:182    |
| multisource  | orig_privileges_required                |       100.0 |          97.0 | str:5786, NoneType:182    |
| multisource  | orig_confidentiality_impact             |       100.0 |          97.0 | str:5786, NoneType:182    |
| multisource  | orig_integrity_impact                   |       100.0 |          97.0 | str:5786, NoneType:182    |
| multisource  | orig_availability_impact                |       100.0 |          97.0 | str:5786, NoneType:182    |
| multisource  | cvss_vector_severity                    |       100.0 |          97.6 | str:5824, NoneType:144    |
| multisource  | cvss_vector                             |       100.0 |          98.7 | str:5891, NoneType:77     |
| multisource  | cvss_vector_version                     |       100.0 |          98.7 | float:5891, NoneType:77   |
| multisource  | cvss_vector_score                       |       100.0 |          98.7 | float:5891, NoneType:77   |
| multisource  | cvss_vector_source                      |       100.0 |          98.7 | str:5891, NoneType:77     |
| multisource  | orig_description                        |       100.0 |          99.4 | str:5935, NoneType:33     |
| multisource  | social_media_posts                      |       100.0 |         100.0 | list:5968                 |
| multisource  | cve                                     |       100.0 |         100.0 | str:5968                  |
| multisource  | all_sources_urls                        |       100.0 |         100.0 | list:5968                 |
| multisource  | vuln_status                             |       100.0 |         100.0 | str:5968                  |
| multisource  | n_references_nvd                        |       100.0 |         100.0 | int:5968                  |
| multisource  | published_date                          |       100.0 |         100.0 | str:5968                  |
| multisource  | published_timestamp                     |       100.0 |         100.0 | str:5968                  |
| multisource  | last_modified_timestamp                 |       100.0 |         100.0 | str:5968                  |
| multisource  | description                             |       100.0 |         100.0 | str:5968                  |
| multisource  | in_vckev                                |       100.0 |         100.0 | bool:5968                 |
| multisource  | epss_scores                             |       100.0 |         100.0 | dict:5968                 |
| multisource  | epss_version_changed                    |       100.0 |         100.0 | bool:5968                 |
| multisource  | url_dates_status                        |       100.0 |         100.0 | str:5968                  |
| multisource  | url_change_dates                        |       100.0 |         100.0 | list:5968                 |
| multisource  | epss_score_status                       |       100.0 |         100.0 | dict:5968                 |
| multisource  | epss_version_metadata_basis             |       100.0 |         100.0 | str:5968                  |
| reddit       | vckev_xdb                               |         4.9 |           2.2 | list:2187                 |
| reddit       | vckev_cwes                              |         4.9 |           2.3 | list:2187                 |
| reddit       | cisa_date_added                         |         4.9 |           2.6 | NoneType:1016, str:1171   |
| reddit       | due_date                                |         4.9 |           2.6 | NoneType:1016, str:1171   |
| reddit       | vendor_project                          |         4.9 |           4.9 | str:2187                  |
| reddit       | vckev_date_added                        |         4.9 |           4.9 | str:2187                  |
| reddit       | vckev_known_ransomware_campaign_use     |         4.9 |           4.9 | str:2187                  |
| reddit       | vckev_reported_exploited_by_canaries    |         4.9 |           4.9 | bool:2187                 |
| reddit       | vckev_reported_exploitation             |         4.9 |           4.9 | list:2187                 |
| reddit       | vckev_updated_at                        |         4.9 |           4.9 | str:2187                  |
| reddit       | epss_version_change_day                 |       100.0 |          14.1 | NoneType:38633, int:6352  |
| reddit       | epss_version_change_date                |       100.0 |          14.1 | NoneType:38633, str:6352  |
| reddit       | github_only_urls                        |       100.0 |          25.3 | list:44985                |
| reddit       | epss_from_to_version                    |       100.0 |          80.0 | NoneType:9003, str:35982  |
| reddit       | non_github_urls                         |       100.0 |          89.6 | list:44985                |
| reddit       | cvss_vector                             |       100.0 |          99.6 | str:44825, NoneType:160   |
| reddit       | cvss_vector_version                     |       100.0 |          99.6 | float:44825, NoneType:160 |
| reddit       | cvss_vector_score                       |       100.0 |          99.6 | float:44825, NoneType:160 |
| reddit       | cvss_vector_severity                    |       100.0 |          99.6 | str:44825, NoneType:160   |
| reddit       | cvss_vector_source                      |       100.0 |          99.6 | str:44825, NoneType:160   |
| reddit       | cve                                     |       100.0 |         100.0 | str:44985                 |
| reddit       | description                             |       100.0 |         100.0 | str:44985                 |
| reddit       | all_sources_urls                        |       100.0 |         100.0 | list:44985                |
| reddit       | vuln_status                             |       100.0 |         100.0 | str:44985                 |
| reddit       | n_references_nvd                        |       100.0 |         100.0 | int:44985                 |
| reddit       | published_date                          |       100.0 |         100.0 | str:44985                 |
| reddit       | published_timestamp                     |       100.0 |         100.0 | str:44985                 |
| reddit       | last_modified_timestamp                 |       100.0 |         100.0 | str:44985                 |
| reddit       | social_media_posts                      |       100.0 |         100.0 | list:44985                |
| reddit       | in_vckev                                |       100.0 |         100.0 | bool:44985                |
| reddit       | epss_scores                             |       100.0 |         100.0 | dict:44985                |
| reddit       | epss_score_status                       |       100.0 |         100.0 | dict:44985                |
| reddit       | epss_version_changed                    |       100.0 |         100.0 | bool:44985                |
| reddit       | epss_version_metadata_basis             |       100.0 |         100.0 | str:44985                 |

Empty descriptions: multisource 0, reddit 0.
