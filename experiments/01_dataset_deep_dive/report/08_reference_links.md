## 8. Reference links

Reference links per CVE:

| collection   | role       |   median NVD refs |   median URLs |   p90 URLs |   has GitHub % |   no URL % |
|:-------------|:-----------|------------------:|--------------:|-----------:|---------------:|-----------:|
| multisource  | outside    |                 2 |             2 |         11 |           25.1 |          0 |
| multisource  | test       |                 2 |             2 |          6 |           39.2 |          0 |
| multisource  | train      |                 2 |             2 |          8 |           23.8 |          0 |
| multisource  | validation |                 2 |             2 |          5 |           24.5 |          0 |
| reddit       | outside    |                 5 |             5 |         22 |           13.8 |          0 |
| reddit       | test       |                 2 |             2 |          6 |           34   |          0 |
| reddit       | train      |                 4 |             4 |          8 |           31.6 |          0 |
| reddit       | validation |                 2 |             2 |         10 |           18.9 |          0 |

Most common reference domains (share of CVEs citing them at least once):

| collection   | domain                     |   CVEs % |
|:-------------|:---------------------------|---------:|
| multisource  | github.com                 |    25.23 |
| multisource  | patchstack.com             |     9.12 |
| multisource  | cisa.gov                   |     7.54 |
| multisource  | msrc.microsoft.com         |     6.62 |
| multisource  | wordfence.com              |     6.02 |
| multisource  | vuldb.com                  |     5.83 |
| multisource  | packetstormsecurity.com    |     5.16 |
| multisource  | lists.debian.org           |     4.84 |
| multisource  | security.netapp.com        |     3.57 |
| multisource  | plugins.trac.wordpress.org |     3.50 |
| multisource  | openwall.com               |     3.23 |
| multisource  | seclists.org               |     2.87 |
| multisource  | security.gentoo.org        |     2.60 |
| multisource  | oracle.com                 |     2.26 |
| multisource  | support.apple.com          |     2.25 |
| reddit       | github.com                 |    24.86 |
| reddit       | securityfocus.com          |     9.48 |
| reddit       | securitytracker.com        |     7.68 |
| reddit       | security.gentoo.org        |     5.74 |
| reddit       | debian.org                 |     5.12 |
| reddit       | lists.debian.org           |     4.86 |
| reddit       | lists.fedoraproject.org    |     4.75 |
| reddit       | helpx.adobe.com            |     4.73 |
| reddit       | openwall.com               |     4.19 |
| reddit       | packetstormsecurity.com    |     4.10 |
| reddit       | seclists.org               |     3.97 |
| reddit       | support.apple.com          |     3.96 |
| reddit       | oracle.com                 |     3.96 |
| reddit       | security.netapp.com        |     3.86 |
| reddit       | cisa.gov                   |     3.64 |

Links and the Day-60 high rate (non-test). The last row is AUROC x 100:

| collection   | domain                             |   CVEs (non-test) |   high % with |   high % without |
|:-------------|:-----------------------------------|------------------:|--------------:|-----------------:|
| multisource  | github.com                         |          1.2e+03  |         5.18  |             4.11 |
| multisource  | exploit-db.com                     |         56        |        17.9   |             4.21 |
| multisource  | packetstormsecurity.com            |        252        |        25.4   |             3.25 |
| multisource  | vuldb.com                          |        178        |         1.12  |             4.49 |
| multisource  | wpscan.com                         |         56        |        12.5   |             4.27 |
| multisource  | huntr.dev                          |         43        |         0     |             4.4  |
| multisource  | cisa.gov                           |        369        |        36.6   |             1.8  |
| multisource  | URL count 0-0                      |          0        |       nan     |           nan    |
| multisource  | URL count 1-2                      |          3.15e+03 |         1.37  |           nan    |
| multisource  | URL count 3-5                      |          1.15e+03 |         7.19  |           nan    |
| multisource  | URL count 6-10                     |        489        |         9.61  |           nan    |
| multisource  | URL count 11-+                     |        200        |        22.5   |           nan    |
| multisource  | AUROC of URL count for Day-60 high |        nan        |        76.8   |           nan    |
| reddit       | github.com                         |          8.75e+03 |         2.18  |             3.9  |
| reddit       | exploit-db.com                     |        261        |         8.81  |             3.38 |
| reddit       | packetstormsecurity.com            |        853        |        16.8   |             3.05 |
| reddit       | vuldb.com                          |        529        |         0.567 |             3.47 |
| reddit       | wpscan.com                         |          1.15e+03 |         0.611 |             3.53 |
| reddit       | huntr.dev                          |        560        |         0.357 |             3.48 |
| reddit       | cisa.gov                           |          1.12e+03 |        23.7   |             2.68 |
| reddit       | URL count 0-0                      |          0        |       nan     |           nan    |
| reddit       | URL count 1-2                      |          1.56e+04 |         2.25  |           nan    |
| reddit       | URL count 3-5                      |          8.89e+03 |         4.36  |           nan    |
| reddit       | URL count 6-10                     |          5.23e+03 |         3.84  |           nan    |
| reddit       | URL count 11-+                     |          1.84e+03 |         7.66  |           nan    |
| reddit       | AUROC of URL count for Day-60 high |        nan        |        59.6   |           nan    |

Multisource URL history: 18297 dated URL entries; added before publication 0.0%, Day 0-7 58.0%, Day 8-60 14.7%, after Day 60 27.3%. CVEs with at least one URL added after Day 60: 1355 of 5968.
