## 2. Identity and publication time

CVEs by publication year:

|   pub_year |   multisource |       reddit |
|-----------:|--------------:|-------------:|
|       1988 |             0 |    2         |
|       1989 |             0 |    3         |
|       1995 |             0 |    1         |
|       1997 |             2 |    8         |
|       1998 |             0 |    2         |
|       1999 |             0 |    9         |
|       2000 |             0 |    9         |
|       2001 |             0 |    6         |
|       2002 |             0 |    4         |
|       2003 |             0 |    6         |
|       2004 |             0 |    7         |
|       2005 |             1 |   23         |
|       2006 |             4 |    6         |
|       2007 |             0 |   21         |
|       2008 |             5 |   20         |
|       2009 |             4 |   28         |
|       2010 |             4 |   80         |
|       2011 |             1 |   71         |
|       2012 |             1 |   96         |
|       2013 |             5 |  161         |
|       2014 |            51 |  469         |
|       2015 |             7 | 1680         |
|       2016 |             5 | 2131         |
|       2017 |            30 |  960         |
|       2018 |            47 |  903         |
|       2019 |            48 | 1321         |
|       2020 |            88 |  888         |
|       2021 |           119 |    1.354e+04 |
|       2022 |           931 |    1.266e+04 |
|       2023 |           298 |  719         |
|       2024 |          1219 | 2917         |
|       2025 |          3085 | 4918         |
|       2026 |            13 | 1310         |

CVE identifier year versus publication year (old IDs can be published years later):

| collection   |   same year % |   published 1 year after ID % |   published 2+ years after ID % |   max gap years |
|:-------------|--------------:|------------------------------:|--------------------------------:|----------------:|
| multisource  |          80.5 |                          17.2 |                            2.18 |              10 |
| reddit       |          79.8 |                          16.5 |                            3.67 |              19 |

Publication-date range per role:

| collection   | role       | first_pub   | last_pub   |   cves |
|:-------------|:-----------|:------------|:-----------|-------:|
| multisource  | outside    | 1997-01-01  | 2026-06-18 |   1667 |
| multisource  | test       | 2025-05-02  | 2025-09-16 |    651 |
| multisource  | train      | 2021-02-16  | 2024-12-31 |   2546 |
| multisource  | validation | 2025-01-31  | 2025-04-01 |   1104 |
| reddit       | outside    | 1988-10-01  | 2026-09-14 |  15823 |
| reddit       | test       | 2025-01-01  | 2026-09-02 |   3977 |
| reddit       | train      | 2021-04-14  | 2023-11-01 |  24213 |
| reddit       | validation | 2024-01-01  | 2024-11-01 |    972 |

NVD analysis status:

| vuln_status         |   multisource |   reddit |
|:--------------------|--------------:|---------:|
| Analyzed            |          2389 |     5862 |
| Awaiting Analysis   |             0 |       13 |
| Deferred            |          1520 |     2209 |
| Modified            |          2059 |    36894 |
| Undergoing Analysis |             0 |        7 |

Days from publication to the saved last-modified time (inputs reflect this later state):

| collection   |   p10 |   p25 |   p50 |   p75 |   p90 |   p99 |     n |   mean |
|:-------------|------:|------:|------:|------:|------:|------:|------:|-------:|
| multisource  |   405 |   447 |   526 |  1074 |  1503 |  4445 |  5968 |    852 |
| reddit       |   393 |  1416 |  1631 |  1854 |  3582 |  4847 | 44985 |   1746 |
