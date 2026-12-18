# Side-by-side review sample (fold 3, 50 CVEs, seed 6029)

## CVE-2017-20128

> A vulnerability has been found in KB Messages PHP Script 1.0 and classified as critical. Affected by this vulnerability is an unknown functionality. The manipulation of the argument username/password with the input 'or''=' leads to sql injection. The attack can be launched remotely. The exploit has been disclosed to the public and may be used.

**NVD:** *kb_messages_php_script_project:kb_messages_php_script 1.0 | CWE CWE-89

- **v3** entities: KB Messages PHP Script/ORG, 1.0/VERSION, KB Messages PHP Script/SOFTWARE, sql injection/VULN_TYPE, critical/SEVERITY
  - security edges: KB Messages PHP Script -HAS_VERSION[mentioned_version]-> 1.0
- **v4sm** entities: 1.0/VERSION, KB Messages PHP Script/SOFTWARE, sql injection/VULN_TYPE, critical/SEVERITY
  - security edges: KB Messages PHP Script -HAS_VERSION[mentioned_version]-> 1.0, ROOT -AFFECTS-> KB Messages PHP Script, ROOT -CLASSIFIED_AS-> sql injection, ROOT -HAS_SEVERITY-> critical
- **v4** entities: 1.0/VERSION, KB Messages PHP Script/SOFTWARE, sql injection/VULN_TYPE, critical/SEVERITY
  - security edges: KB Messages PHP Script -HAS_VERSION[mentioned_version]-> 1.0, ROOT -AFFECTS-> KB Messages PHP Script, ROOT -CLASSIFIED_AS-> sql injection, ROOT -HAS_SEVERITY-> critical
- **v4dict** entities: 1.0/VERSION, KB Messages PHP Script/SOFTWARE, sql injection/VULN_TYPE, critical/SEVERITY
  - security edges: KB Messages PHP Script -HAS_VERSION[mentioned_version]-> 1.0, ROOT -AFFECTS-> KB Messages PHP Script, ROOT -CLASSIFIED_AS-> sql injection, ROOT -HAS_SEVERITY-> critical

## CVE-2020-28447

> This affects all versions of package xopen. The injection point is located in line 14 in index.js in the exported function xopen(filepath)

**NVD:** *xopen_project:xopen ; :node.js  | CWE CWE-77

- **v3** entities: 14/CARDINAL
  - security edges: none
- **v4sm** entities: 14/CARDINAL
  - security edges: none
- **v4** entities: 14/CARDINAL
  - security edges: none
- **v4dict** entities: 14/CARDINAL
  - security edges: none

## CVE-2021-33447

> An issue was discovered in mjs (mJS: Restricted JavaScript engine), ES6 (JavaScript version 6). There is NULL pointer dereference in mjs_print() in mjs.c.

**NVD:** *cesanta:mjs  up to (excluding) 2.20.0 | CWE CWE-476

- **v3** entities: JavaScript/ORG, 6/CARDINAL, NULL/ORG, mjs_print()/CODE_ELEMENT, NULL pointer dereference/VULN_TYPE, Restricted JavaScript/REMEDIATION
  - security edges: none
- **v4sm** entities: JavaScript/ORG, 6/CARDINAL, mjs_print()/CODE_ELEMENT, NULL pointer dereference/VULN_TYPE, Restricted JavaScript/REMEDIATION
  - security edges: ROOT -LOCATED_IN-> mjs_print(), ROOT -CLASSIFIED_AS-> NULL pointer dereference, ROOT -MITIGATED_BY-> Restricted JavaScript
- **v4** entities: ES6/PRODUCT, 6/CARDINAL, mjs_print()/CODE_ELEMENT, NULL pointer dereference/VULN_TYPE, Restricted JavaScript/REMEDIATION
  - security edges: ROOT -LOCATED_IN-> mjs_print(), ROOT -CLASSIFIED_AS-> NULL pointer dereference, ROOT -MITIGATED_BY-> Restricted JavaScript
- **v4dict** entities: ES6/PRODUCT, 6/CARDINAL, mjs_print()/CODE_ELEMENT, NULL pointer dereference/VULN_TYPE, Restricted JavaScript/REMEDIATION
  - security edges: ROOT -LOCATED_IN-> mjs_print(), ROOT -CLASSIFIED_AS-> NULL pointer dereference, ROOT -MITIGATED_BY-> Restricted JavaScript

## CVE-2021-33643

> An attacker who submits a crafted tar file with size in header struct being 0 may be able to trigger an calling of malloc(0) for a variable gnu_longlink, causing an out-of-bounds read.

**NVD:** *fedoraproject:fedora 35; *fedoraproject:fedora 36; *fedoraproject:fedora 37; *feep:libtar  up to (excluding) 1.2.21; *huawei:openeuler 20.03; *huawei:openeuler 22.03; *openatom:openeuler 20.03; *openatom:openeuler 22.03 | CWE CWE-125

- **v3** entities: malloc/CODE_ELEMENT, out-of-bounds read/VULN_TYPE, attacker who/ATTACK_VECTOR
  - security edges: none
- **v4sm** entities: malloc/CODE_ELEMENT, out-of-bounds read/VULN_TYPE, attacker who/ATTACK_VECTOR
  - security edges: ROOT -LOCATED_IN-> malloc, ROOT -CLASSIFIED_AS-> out-of-bounds read, ROOT -EXPLOITED_BY-> attacker who
- **v4** entities: 0/CARDINAL, malloc/CODE_ELEMENT, out-of-bounds read/VULN_TYPE, attacker who/ATTACK_VECTOR
  - security edges: ROOT -LOCATED_IN-> malloc, ROOT -CLASSIFIED_AS-> out-of-bounds read, ROOT -EXPLOITED_BY-> attacker who
- **v4dict** entities: 0/CARDINAL, malloc/CODE_ELEMENT, out-of-bounds read/VULN_TYPE, attacker who/ATTACK_VECTOR
  - security edges: ROOT -LOCATED_IN-> malloc, ROOT -CLASSIFIED_AS-> out-of-bounds read, ROOT -EXPLOITED_BY-> attacker who

## CVE-2021-40693

> An authentication bypass risk was identified in the external database authentication functionality, due to a type juggling vulnerability.

**NVD:** *moodle:moodle  from (including) 3.10.0 up to (excluding) 3.10.7; *moodle:moodle  from (including) 3.11.0 up to (excluding) 3.11.3; *moodle:moodle  up to (excluding) 3.9.10 | CWE CWE-287

- **v3** entities: authentication bypass/IMPACT
  - security edges: none
- **v4sm** entities: authentication bypass/IMPACT
  - security edges: ROOT -CAUSES-> authentication bypass
- **v4** entities: authentication bypass/IMPACT
  - security edges: ROOT -CAUSES-> authentication bypass
- **v4dict** entities: authentication bypass/IMPACT
  - security edges: ROOT -CAUSES-> authentication bypass

## CVE-2021-44545

> Improper input validation for some Intel(R) PROSet/Wireless WiFi and Killer(TM) WiFi products may allow an unauthenticated user to potentially enable denial of service via adjacent access.

**NVD:** *intel:killer_ac_1550_firmware  up to (excluding) 3.1122.1105; *intel:killer_wi-fi_6_ax1650_firmware  up to (excluding) 3.1122.1105; *intel:killer_wi-fi_6e_ax1675_firmware  up to (excluding) 3.1122.1105; *intel:killer_wi-fi_6e_ax1690_firmware  up to (excluding) 3.1122.1105; *intel:proset_wi-fi_6e_ax210_firmware  up to (excluding) 22.120; *intel:wi-fi_6_ax200_firmware  up to (excluding) 22.120; *intel:wi-fi_6_ax201_firmware  up to (excluding) 22.120; *intel:wi-fi_6e_ax211_firmware  up to (excluding) 22.120; *intel:wi-fi_6e_ax411_firmware  up to (excluding) 22.120; intel:killer_ac_1550 ; intel:k | CWE CWE-20

- **v3** entities: Wireless WiFi/PERSON, WiFi/PERSON, Improper input validation/VULN_TYPE, denial of service/IMPACT, an unauthenticated user/ATTACK_VECTOR, adjacent/ATTACK_VECTOR
  - security edges: none
- **v4sm** entities: Wireless WiFi/PERSON, WiFi/PERSON, Improper input validation/VULN_TYPE, denial of service/IMPACT, an unauthenticated user/ATTACK_VECTOR, adjacent/ATTACK_VECTOR
  - security edges: ROOT -CLASSIFIED_AS-> Improper input validation, ROOT -CAUSES-> denial of service, ROOT -EXPLOITED_BY-> an unauthenticated user, ROOT -EXPLOITED_BY-> adjacent
- **v4** entities: Improper input validation/VULN_TYPE, denial of service/IMPACT, an unauthenticated user/ATTACK_VECTOR, adjacent/ATTACK_VECTOR
  - security edges: ROOT -CLASSIFIED_AS-> Improper input validation, ROOT -CAUSES-> denial of service, ROOT -EXPLOITED_BY-> an unauthenticated user, ROOT -EXPLOITED_BY-> adjacent
- **v4dict** entities: Improper input validation/VULN_TYPE, denial of service/IMPACT, an unauthenticated user/ATTACK_VECTOR, adjacent/ATTACK_VECTOR
  - security edges: ROOT -CLASSIFIED_AS-> Improper input validation, ROOT -CAUSES-> denial of service, ROOT -EXPLOITED_BY-> an unauthenticated user, ROOT -EXPLOITED_BY-> adjacent

## CVE-2021-46830

> A path traversal vulnerability exists within GoAnywhere MFT before 6.8.3 that utilize self-registration for the GoAnywhere Web Client. This vulnerability could potentially allow an external user who self-registers with a specific username and/or profile information to gain access to files at a higher directory level than intended.

**NVD:** *helpsystems:goanywhere_managed_file_transfer  up to (excluding) 6.8.3 | CWE CWE-22

- **v3** entities: GoAnywhere MFT/ORG, the GoAnywhere Web Client/ORG, 6.8.3/VERSION, GoAnywhere MFT/SOFTWARE, path traversal/VULN_TYPE
  - security edges: GoAnywhere MFT -HAS_VERSION[<]-> 6.8.3
- **v4sm** entities: the GoAnywhere Web Client/ORG, 6.8.3/VERSION, GoAnywhere MFT/SOFTWARE, path traversal/VULN_TYPE
  - security edges: GoAnywhere MFT -HAS_VERSION[<]-> 6.8.3, ROOT -AFFECTS-> GoAnywhere MFT, ROOT -CLASSIFIED_AS-> path traversal
- **v4** entities: the GoAnywhere Web Client/PRODUCT, 6.8.3/VERSION, GoAnywhere MFT/SOFTWARE, path traversal/VULN_TYPE
  - security edges: GoAnywhere MFT -HAS_VERSION[<]-> 6.8.3, ROOT -AFFECTS-> GoAnywhere MFT, ROOT -CLASSIFIED_AS-> path traversal
- **v4dict** entities: the GoAnywhere Web Client/PRODUCT, 6.8.3/VERSION, GoAnywhere MFT/SOFTWARE, path traversal/VULN_TYPE
  - security edges: GoAnywhere MFT -HAS_VERSION[<]-> 6.8.3, ROOT -AFFECTS-> GoAnywhere MFT, ROOT -CLASSIFIED_AS-> path traversal

## CVE-2022-0980

> Use after free in New Tab Page in Google Chrome prior to 99.0.4844.74 allowed an attacker who convinced a user to install a malicious extension to potentially exploit heap corruption via specific user interactions.

**NVD:** *google:chrome  up to (excluding) 99.0.4844.74 | CWE CWE-416

- **v3** entities: New Tab Page/FAC, Google Chrome/ORG, 99.0.4844.74/CARDINAL, 99.0.4844.74/VERSION, Google Chrome/SOFTWARE, Use after free/VULN_TYPE, attacker who/ATTACK_VECTOR
  - security edges: Google Chrome -HAS_VERSION[<]-> 99.0.4844.74
- **v4sm** entities: New Tab Page/FAC, 99.0.4844.74/VERSION, Google Chrome/SOFTWARE, Use after free/VULN_TYPE, attacker who/ATTACK_VECTOR
  - security edges: Google Chrome -HAS_VERSION[<]-> 99.0.4844.74, ROOT -AFFECTS-> Google Chrome, ROOT -CLASSIFIED_AS-> Use after free, ROOT -EXPLOITED_BY-> attacker who
- **v4** entities: 99.0.4844.74/VERSION, Google Chrome/SOFTWARE, Use after free/VULN_TYPE, attacker who/ATTACK_VECTOR
  - security edges: Google Chrome -HAS_VERSION[<]-> 99.0.4844.74, ROOT -AFFECTS-> Google Chrome, ROOT -CLASSIFIED_AS-> Use after free, ROOT -EXPLOITED_BY-> attacker who
- **v4dict** entities: 99.0.4844.74/VERSION, Google Chrome/SOFTWARE, Use after free/VULN_TYPE, attacker who/ATTACK_VECTOR
  - security edges: Google Chrome -HAS_VERSION[<]-> 99.0.4844.74, ROOT -AFFECTS-> Google Chrome, ROOT -CLASSIFIED_AS-> Use after free, ROOT -EXPLOITED_BY-> attacker who

## CVE-2022-1041

> In Zephyr bluetooth mesh core stack, an out-of-bound write vulnerability can be triggered during provisioning.

**NVD:** *zephyrproject:zephyr  up to (including) 3.0.0 | CWE CWE-787

- **v3** entities: Zephyr/GPE
  - security edges: none
- **v4sm** entities: Zephyr/GPE
  - security edges: none
- **v4** entities: Zephyr/PRODUCT
  - security edges: none
- **v4dict** entities: Zephyr/SOFTWARE
  - security edges: ROOT -AFFECTS-> Zephyr

## CVE-2022-1641

> Use after free in Web UI Diagnostics in Google Chrome on Chrome OS prior to 101.0.4951.64 allowed a remote attacker who convinced a user to engage in specific UI interactions to potentially exploit heap corruption via specific user interaction.

**NVD:** *google:chrome  up to (excluding) 101.0.4951.64; google:chrome_os  | CWE CWE-416

- **v3** entities: UI Diagnostics/ORG, UI/ORG, 101.0.4951.64/VERSION, Chrome/SOFTWARE, Chrome OS/SOFTWARE, Use after free/VULN_TYPE, remote attacker/ATTACK_VECTOR
  - security edges: Chrome OS -HAS_VERSION[<]-> 101.0.4951.64
- **v4sm** entities: UI Diagnostics/ORG, UI/ORG, 101.0.4951.64/VERSION, Chrome/SOFTWARE, Chrome OS/SOFTWARE, Use after free/VULN_TYPE, remote attacker/ATTACK_VECTOR
  - security edges: Chrome OS -HAS_VERSION[<]-> 101.0.4951.64, ROOT -AFFECTS-> Chrome, ROOT -AFFECTS-> Chrome OS, ROOT -CLASSIFIED_AS-> Use after free, ROOT -EXPLOITED_BY-> remote attacker
- **v4** entities: 101.0.4951.64/VERSION, Chrome/SOFTWARE, Chrome OS/SOFTWARE, Use after free/VULN_TYPE, remote attacker/ATTACK_VECTOR
  - security edges: Chrome OS -HAS_VERSION[<]-> 101.0.4951.64, ROOT -AFFECTS-> Chrome, ROOT -AFFECTS-> Chrome OS, ROOT -CLASSIFIED_AS-> Use after free, ROOT -EXPLOITED_BY-> remote attacker
- **v4dict** entities: 101.0.4951.64/VERSION, Google Chrome/SOFTWARE, Chrome OS/SOFTWARE, Use after free/VULN_TYPE, remote attacker/ATTACK_VECTOR
  - security edges: Chrome OS -HAS_VERSION[<]-> 101.0.4951.64, ROOT -AFFECTS-> Google Chrome, ROOT -AFFECTS-> Chrome OS, ROOT -CLASSIFIED_AS-> Use after free, ROOT -EXPLOITED_BY-> remote attacker

## CVE-2022-1921

> Integer overflow in avidemux element in gst_avi_demux_invert function which allows a heap overwrite while parsing avi files. Potential for arbitrary code execution through heap overwrite.

**NVD:** *debian:debian_linux 10.0; *debian:debian_linux 11.0; *gstreamer:gstreamer  from (excluding) 1.20.3; *gstreamer_project:gstreamer  up to (excluding) 1.20.3 | CWE CWE-190

- **v3** entities: Integer/PERSON, Integer overflow/VULN_TYPE, arbitrary code execution/IMPACT
  - security edges: none
- **v4sm** entities: Integer overflow/VULN_TYPE, arbitrary code execution/IMPACT
  - security edges: ROOT -CLASSIFIED_AS-> Integer overflow, ROOT -CAUSES-> arbitrary code execution
- **v4** entities: Integer overflow/VULN_TYPE, arbitrary code execution/IMPACT
  - security edges: ROOT -CLASSIFIED_AS-> Integer overflow, ROOT -CAUSES-> arbitrary code execution
- **v4dict** entities: Integer overflow/VULN_TYPE, arbitrary code execution/IMPACT
  - security edges: ROOT -CLASSIFIED_AS-> Integer overflow, ROOT -CAUSES-> arbitrary code execution

## CVE-2022-20841

> Multiple vulnerabilities in Cisco Small Business RV160, RV260, RV340, and RV345 Series Routers could allow an unauthenticated, remote attacker to execute arbitrary code or cause a denial of service (DoS) condition on an affected device. For more information about these vulnerabilities, see the Details section of this advisory.

**NVD:** *cisco:rv160_firmware  up to (excluding) 1.0.01.05; *cisco:rv160w_firmware  up to (excluding) 1.0.01.05; *cisco:rv260_firmware  up to (excluding) 1.0.01.05; *cisco:rv260p_firmware  up to (excluding) 1.0.01.05; *cisco:rv260w_firmware  up to (excluding) 1.0.01.05; *cisco:rv340_firmware  up to (excluding) 1.0.03.26; *cisco:rv340w_firmware  up to (excluding) 1.0.03.26; *cisco:rv345_firmware  up to (excluding) 1.0.03.26; *cisco:rv345p_firmware  up to (excluding) 1.0.03.26; cisco:rv160 ; cisco:rv160w ; cisco:rv260 ; cisco:rv260p ; cisco:rv260w ; cisco:rv340 ; cisco:rv340w ; cisco:rv345 ; cisco:rv345 | CWE CWE-20

- **v3** entities: Cisco Small Business RV160/ORG, RV260/PRODUCT, RV340/PRODUCT, RV345 Series Routers/WORK_OF_ART, DoS/ORG, Cisco/SOFTWARE, execute arbitrary code/IMPACT, denial of service/IMPACT, remote attacker/ATTACK_VECTOR
  - security edges: none
- **v4sm** entities: RV260/PRODUCT, RV340/PRODUCT, RV345 Series Routers/WORK_OF_ART, DoS/ORG, Cisco/SOFTWARE, execute arbitrary code/IMPACT, denial of service/IMPACT, remote attacker/ATTACK_VECTOR
  - security edges: ROOT -AFFECTS-> Cisco, ROOT -CAUSES-> execute arbitrary code, ROOT -CAUSES-> denial of service, ROOT -EXPLOITED_BY-> remote attacker
- **v4** entities: Small Business/PRODUCT, RV160/PRODUCT, RV260/PRODUCT, RV340/PRODUCT, RV345 Series Routers/PRODUCT, Cisco/SOFTWARE, execute arbitrary code/IMPACT, denial of service/IMPACT, remote attacker/ATTACK_VECTOR
  - security edges: ROOT -AFFECTS-> Cisco, ROOT -CAUSES-> execute arbitrary code, ROOT -CAUSES-> denial of service, ROOT -EXPLOITED_BY-> remote attacker
- **v4dict** entities: Small Business/PRODUCT, RV160/PRODUCT, RV260/PRODUCT, Cisco/SOFTWARE, RV340/SOFTWARE, RV345/SOFTWARE, execute arbitrary code/IMPACT, denial of service/IMPACT, remote attacker/ATTACK_VECTOR
  - security edges: ROOT -AFFECTS-> Cisco, ROOT -AFFECTS-> RV340, ROOT -AFFECTS-> RV345, ROOT -CAUSES-> execute arbitrary code, ROOT -CAUSES-> denial of service, ROOT -EXPLOITED_BY-> remote attacker

## CVE-2022-20876

> Multiple vulnerabilities in the web-based management interface of Cisco Small Business RV110W, RV130, RV130W, and RV215W Routers could allow an authenticated, remote attacker to execute arbitrary code on an affected device or cause the device to restart unexpectedly, resulting in a denial of service (DoS) condition. These vulnerabilities are due to insufficient validation of user fields within incoming HTTP packets. An attacker could exploit these vulnerabilities by sending a crafted request to the web-based management interface. A successful exploit could allow the attacker to execute arbitrary commands on an affected device with root-level privileges or to cause the device to restart unexpectedly, resulting in a DoS condition. To exploit these vulnerabilities, an attacker would need to have valid Administrator credentials on the affected device. Cisco has not released software updates 

**NVD:** *cisco:application_extension_platform 1.0.3.55; *cisco:rv110w_firmware 1.0.3.55; *cisco:rv130_firmware 1.0.3.55; *cisco:rv130w_firmware 1.0.3.55; *cisco:rv215w_firmware 1.0.3.55; cisco:rv110w ; cisco:rv130 ; cisco:rv130w ; cisco:rv215w  | CWE CWE-78

- **v3** entities: Cisco Small Business/ORG, RV130/ORG, Routers/PRODUCT, DoS/ORG, DoS/ORG, Cisco/SOFTWARE, Cisco/SOFTWARE, execute arbitrary commands/IMPACT, execute arbitrary code/IMPACT, denial of service/IMPACT, remote attacker/ATTACK_VECTOR, crafted request/ATTACK_VECTOR, the attacker/ATTACK_VECTOR
  - security edges: none
- **v4sm** entities: RV130/ORG, Routers/PRODUCT, DoS/ORG, DoS/ORG, Cisco/SOFTWARE, Cisco/SOFTWARE, execute arbitrary commands/IMPACT, execute arbitrary code/IMPACT, denial of service/IMPACT, remote attacker/ATTACK_VECTOR, crafted request/ATTACK_VECTOR, the attacker/ATTACK_VECTOR
  - security edges: ROOT -AFFECTS-> Cisco, ROOT -AFFECTS-> Cisco, ROOT -CAUSES-> execute arbitrary commands, ROOT -CAUSES-> execute arbitrary code, ROOT -CAUSES-> denial of service, ROOT -EXPLOITED_BY-> remote attacker, ROOT -EXPLOITED_BY-> crafted request, ROOT -EXPLOITED_BY-> the attacker
- **v4** entities: Small Business/ORG, RV110W/PRODUCT, RV130/PRODUCT, RV130W/PRODUCT, RV215W/PRODUCT, Cisco/SOFTWARE, Cisco/SOFTWARE, execute arbitrary commands/IMPACT, execute arbitrary code/IMPACT, denial of service/IMPACT, remote attacker/ATTACK_VECTOR, crafted request/ATTACK_VECTOR, the attacker/ATTACK_VECTOR
  - security edges: ROOT -AFFECTS-> Cisco, ROOT -AFFECTS-> Cisco, ROOT -CAUSES-> execute arbitrary commands, ROOT -CAUSES-> execute arbitrary code, ROOT -CAUSES-> denial of service, ROOT -EXPLOITED_BY-> remote attacker, ROOT -EXPLOITED_BY-> crafted request, ROOT -EXPLOITED_BY-> the attacker
- **v4dict** entities: Small Business/ORG, Cisco/SOFTWARE, RV110W/SOFTWARE, RV130/SOFTWARE, RV130W/SOFTWARE, RV215W/SOFTWARE, Cisco/SOFTWARE, execute arbitrary commands/IMPACT, execute arbitrary code/IMPACT, denial of service/IMPACT, remote attacker/ATTACK_VECTOR, crafted request/ATTACK_VECTOR, the attacker/ATTACK_VECTOR
  - security edges: ROOT -AFFECTS-> Cisco, ROOT -AFFECTS-> RV110W, ROOT -AFFECTS-> RV130, ROOT -AFFECTS-> RV130W, ROOT -AFFECTS-> RV215W, ROOT -AFFECTS-> Cisco, ROOT -CAUSES-> execute arbitrary commands, ROOT -CAUSES-> execute arbitrary code, ROOT -CAUSES-> denial of service, ROOT -EXPLOITED_BY-> remote attacker, ROOT -EXPLOITED_BY-> crafted request, ROOT -EXPLOITED_BY-> the attacker

## CVE-2022-20878

> Multiple vulnerabilities in the web-based management interface of Cisco Small Business RV110W, RV130, RV130W, and RV215W Routers could allow an authenticated, remote attacker to execute arbitrary code on an affected device or cause the device to restart unexpectedly, resulting in a denial of service (DoS) condition. These vulnerabilities are due to insufficient validation of user fields within incoming HTTP packets. An attacker could exploit these vulnerabilities by sending a crafted request to the web-based management interface. A successful exploit could allow the attacker to execute arbitrary commands on an affected device with root-level privileges or to cause the device to restart unexpectedly, resulting in a DoS condition. To exploit these vulnerabilities, an attacker would need to have valid Administrator credentials on the affected device. Cisco has not released software updates 

**NVD:** *cisco:application_extension_platform 1.0.3.55; *cisco:rv110w_firmware 1.0.3.55; *cisco:rv130_firmware 1.0.3.55; *cisco:rv130w_firmware 1.0.3.55; *cisco:rv215w_firmware 1.0.3.55; cisco:rv110w ; cisco:rv130 ; cisco:rv130w ; cisco:rv215w  | CWE CWE-78

- **v3** entities: Cisco Small Business/ORG, RV130/ORG, Routers/PRODUCT, DoS/ORG, DoS/ORG, Cisco/SOFTWARE, Cisco/SOFTWARE, execute arbitrary commands/IMPACT, execute arbitrary code/IMPACT, denial of service/IMPACT, remote attacker/ATTACK_VECTOR, crafted request/ATTACK_VECTOR, the attacker/ATTACK_VECTOR
  - security edges: none
- **v4sm** entities: RV130/ORG, Routers/PRODUCT, DoS/ORG, DoS/ORG, Cisco/SOFTWARE, Cisco/SOFTWARE, execute arbitrary commands/IMPACT, execute arbitrary code/IMPACT, denial of service/IMPACT, remote attacker/ATTACK_VECTOR, crafted request/ATTACK_VECTOR, the attacker/ATTACK_VECTOR
  - security edges: ROOT -AFFECTS-> Cisco, ROOT -AFFECTS-> Cisco, ROOT -CAUSES-> execute arbitrary commands, ROOT -CAUSES-> execute arbitrary code, ROOT -CAUSES-> denial of service, ROOT -EXPLOITED_BY-> remote attacker, ROOT -EXPLOITED_BY-> crafted request, ROOT -EXPLOITED_BY-> the attacker
- **v4** entities: Small Business/ORG, RV110W/PRODUCT, RV130/PRODUCT, RV130W/PRODUCT, RV215W/PRODUCT, Cisco/SOFTWARE, Cisco/SOFTWARE, execute arbitrary commands/IMPACT, execute arbitrary code/IMPACT, denial of service/IMPACT, remote attacker/ATTACK_VECTOR, crafted request/ATTACK_VECTOR, the attacker/ATTACK_VECTOR
  - security edges: ROOT -AFFECTS-> Cisco, ROOT -AFFECTS-> Cisco, ROOT -CAUSES-> execute arbitrary commands, ROOT -CAUSES-> execute arbitrary code, ROOT -CAUSES-> denial of service, ROOT -EXPLOITED_BY-> remote attacker, ROOT -EXPLOITED_BY-> crafted request, ROOT -EXPLOITED_BY-> the attacker
- **v4dict** entities: Small Business/ORG, Cisco/SOFTWARE, RV110W/SOFTWARE, RV130/SOFTWARE, RV130W/SOFTWARE, RV215W/SOFTWARE, Cisco/SOFTWARE, execute arbitrary commands/IMPACT, execute arbitrary code/IMPACT, denial of service/IMPACT, remote attacker/ATTACK_VECTOR, crafted request/ATTACK_VECTOR, the attacker/ATTACK_VECTOR
  - security edges: ROOT -AFFECTS-> Cisco, ROOT -AFFECTS-> RV110W, ROOT -AFFECTS-> RV130, ROOT -AFFECTS-> RV130W, ROOT -AFFECTS-> RV215W, ROOT -AFFECTS-> Cisco, ROOT -CAUSES-> execute arbitrary commands, ROOT -CAUSES-> execute arbitrary code, ROOT -CAUSES-> denial of service, ROOT -EXPLOITED_BY-> remote attacker, ROOT -EXPLOITED_BY-> crafted request, ROOT -EXPLOITED_BY-> the attacker

## CVE-2022-20890

> Multiple vulnerabilities in the web-based management interface of Cisco Small Business RV110W, RV130, RV130W, and RV215W Routers could allow an authenticated, remote attacker to execute arbitrary code on an affected device or cause the device to restart unexpectedly, resulting in a denial of service (DoS) condition. These vulnerabilities are due to insufficient validation of user fields within incoming HTTP packets. An attacker could exploit these vulnerabilities by sending a crafted request to the web-based management interface. A successful exploit could allow the attacker to execute arbitrary commands on an affected device with root-level privileges or to cause the device to restart unexpectedly, resulting in a DoS condition. To exploit these vulnerabilities, an attacker would need to have valid Administrator credentials on the affected device. Cisco has not released software updates 

**NVD:** *cisco:application_extension_platform 1.0.3.55; *cisco:rv110w_firmware 1.0.3.55; *cisco:rv110w_firmware 1.2.2.8; *cisco:rv110w_firmware 1.3.1.7; *cisco:rv130_firmware 1.0.3.55; *cisco:rv130_firmware 1.2.2.8; *cisco:rv130_firmware 1.3.1.7; *cisco:rv130w_firmware 1.0.3.55; *cisco:rv130w_firmware 1.2.2.8; *cisco:rv130w_firmware 1.3.1.7; *cisco:rv215w_firmware 1.0.3.55; *cisco:rv215w_firmware 1.2.2.8; *cisco:rv215w_firmware 1.3.1.7; cisco:rv110w ; cisco:rv130 ; cisco:rv130w ; cisco:rv215w  | CWE CWE-120

- **v3** entities: Cisco Small Business/ORG, RV130/ORG, Routers/PRODUCT, DoS/ORG, DoS/ORG, Cisco/SOFTWARE, Cisco/SOFTWARE, execute arbitrary commands/IMPACT, execute arbitrary code/IMPACT, denial of service/IMPACT, remote attacker/ATTACK_VECTOR, crafted request/ATTACK_VECTOR, the attacker/ATTACK_VECTOR
  - security edges: none
- **v4sm** entities: RV130/ORG, Routers/PRODUCT, DoS/ORG, DoS/ORG, Cisco/SOFTWARE, Cisco/SOFTWARE, execute arbitrary commands/IMPACT, execute arbitrary code/IMPACT, denial of service/IMPACT, remote attacker/ATTACK_VECTOR, crafted request/ATTACK_VECTOR, the attacker/ATTACK_VECTOR
  - security edges: ROOT -AFFECTS-> Cisco, ROOT -AFFECTS-> Cisco, ROOT -CAUSES-> execute arbitrary commands, ROOT -CAUSES-> execute arbitrary code, ROOT -CAUSES-> denial of service, ROOT -EXPLOITED_BY-> remote attacker, ROOT -EXPLOITED_BY-> crafted request, ROOT -EXPLOITED_BY-> the attacker
- **v4** entities: Small Business/ORG, RV110W/PRODUCT, RV130/PRODUCT, RV130W/PRODUCT, RV215W/PRODUCT, Cisco/SOFTWARE, Cisco/SOFTWARE, execute arbitrary commands/IMPACT, execute arbitrary code/IMPACT, denial of service/IMPACT, remote attacker/ATTACK_VECTOR, crafted request/ATTACK_VECTOR, the attacker/ATTACK_VECTOR
  - security edges: ROOT -AFFECTS-> Cisco, ROOT -AFFECTS-> Cisco, ROOT -CAUSES-> execute arbitrary commands, ROOT -CAUSES-> execute arbitrary code, ROOT -CAUSES-> denial of service, ROOT -EXPLOITED_BY-> remote attacker, ROOT -EXPLOITED_BY-> crafted request, ROOT -EXPLOITED_BY-> the attacker
- **v4dict** entities: Small Business/ORG, Cisco/SOFTWARE, RV110W/SOFTWARE, RV130/SOFTWARE, RV130W/SOFTWARE, RV215W/SOFTWARE, Cisco/SOFTWARE, execute arbitrary commands/IMPACT, execute arbitrary code/IMPACT, denial of service/IMPACT, remote attacker/ATTACK_VECTOR, crafted request/ATTACK_VECTOR, the attacker/ATTACK_VECTOR
  - security edges: ROOT -AFFECTS-> Cisco, ROOT -AFFECTS-> RV110W, ROOT -AFFECTS-> RV130, ROOT -AFFECTS-> RV130W, ROOT -AFFECTS-> RV215W, ROOT -AFFECTS-> Cisco, ROOT -CAUSES-> execute arbitrary commands, ROOT -CAUSES-> execute arbitrary code, ROOT -CAUSES-> denial of service, ROOT -EXPLOITED_BY-> remote attacker, ROOT -EXPLOITED_BY-> crafted request, ROOT -EXPLOITED_BY-> the attacker

## CVE-2022-20900

> Multiple vulnerabilities in the web-based management interface of Cisco Small Business RV110W, RV130, RV130W, and RV215W Routers could allow an authenticated, remote attacker to execute arbitrary code on an affected device or cause the device to restart unexpectedly, resulting in a denial of service (DoS) condition. These vulnerabilities are due to insufficient validation of user fields within incoming HTTP packets. An attacker could exploit these vulnerabilities by sending a crafted request to the web-based management interface. A successful exploit could allow the attacker to execute arbitrary commands on an affected device with root-level privileges or to cause the device to restart unexpectedly, resulting in a DoS condition. To exploit these vulnerabilities, an attacker would need to have valid Administrator credentials on the affected device. Cisco has not released software updates 

**NVD:** *cisco:rv110w_firmware 1.3.1.7; *cisco:rv130_firmware 1.3.1.7; *cisco:rv130w_firmware 1.3.1.7; *cisco:rv215w_firmware 1.3.1.7; cisco:rv110w ; cisco:rv130 ; cisco:rv130w ; cisco:rv215w  | CWE CWE-120

- **v3** entities: Cisco Small Business/ORG, RV130/ORG, Routers/PRODUCT, DoS/ORG, DoS/ORG, Cisco/SOFTWARE, Cisco/SOFTWARE, execute arbitrary commands/IMPACT, execute arbitrary code/IMPACT, denial of service/IMPACT, remote attacker/ATTACK_VECTOR, crafted request/ATTACK_VECTOR, the attacker/ATTACK_VECTOR
  - security edges: none
- **v4sm** entities: RV130/ORG, Routers/PRODUCT, DoS/ORG, DoS/ORG, Cisco/SOFTWARE, Cisco/SOFTWARE, execute arbitrary commands/IMPACT, execute arbitrary code/IMPACT, denial of service/IMPACT, remote attacker/ATTACK_VECTOR, crafted request/ATTACK_VECTOR, the attacker/ATTACK_VECTOR
  - security edges: ROOT -AFFECTS-> Cisco, ROOT -AFFECTS-> Cisco, ROOT -CAUSES-> execute arbitrary commands, ROOT -CAUSES-> execute arbitrary code, ROOT -CAUSES-> denial of service, ROOT -EXPLOITED_BY-> remote attacker, ROOT -EXPLOITED_BY-> crafted request, ROOT -EXPLOITED_BY-> the attacker
- **v4** entities: Small Business/ORG, RV110W/PRODUCT, RV130/PRODUCT, RV130W/PRODUCT, RV215W/PRODUCT, Cisco/SOFTWARE, Cisco/SOFTWARE, execute arbitrary commands/IMPACT, execute arbitrary code/IMPACT, denial of service/IMPACT, remote attacker/ATTACK_VECTOR, crafted request/ATTACK_VECTOR, the attacker/ATTACK_VECTOR
  - security edges: ROOT -AFFECTS-> Cisco, ROOT -AFFECTS-> Cisco, ROOT -CAUSES-> execute arbitrary commands, ROOT -CAUSES-> execute arbitrary code, ROOT -CAUSES-> denial of service, ROOT -EXPLOITED_BY-> remote attacker, ROOT -EXPLOITED_BY-> crafted request, ROOT -EXPLOITED_BY-> the attacker
- **v4dict** entities: Small Business/ORG, Cisco/SOFTWARE, RV110W/SOFTWARE, RV130/SOFTWARE, RV130W/SOFTWARE, RV215W/SOFTWARE, Cisco/SOFTWARE, execute arbitrary commands/IMPACT, execute arbitrary code/IMPACT, denial of service/IMPACT, remote attacker/ATTACK_VECTOR, crafted request/ATTACK_VECTOR, the attacker/ATTACK_VECTOR
  - security edges: ROOT -AFFECTS-> Cisco, ROOT -AFFECTS-> RV110W, ROOT -AFFECTS-> RV130, ROOT -AFFECTS-> RV130W, ROOT -AFFECTS-> RV215W, ROOT -AFFECTS-> Cisco, ROOT -CAUSES-> execute arbitrary commands, ROOT -CAUSES-> execute arbitrary code, ROOT -CAUSES-> denial of service, ROOT -EXPLOITED_BY-> remote attacker, ROOT -EXPLOITED_BY-> crafted request, ROOT -EXPLOITED_BY-> the attacker

## CVE-2022-22206

> A Buffer Overflow vulnerability in the PFE of Juniper Networks Junos OS on SRX series allows an unauthenticated network based attacker to cause a Denial of Service (DoS). The PFE will crash when specific traffic is scanned by Enhanced Web Filtering safe-search feature of UTM (Unified Threat management). Continued receipt of this specific traffic will create a sustained Denial of Service (DoS) condition. This issue affects Juniper Networks Junos OS: 20.2 versions prior to 20.2R3-S4 on SRX Series; 20.3 versions prior to 20.3R3-S3 on SRX Series; 20.4 versions prior to 20.4R3-S3 on SRX Series; 21.1 versions prior to 21.1R3-S1 on SRX Series; 21.2 versions prior to 21.2R2-S2, 21.2R3 on SRX Series; 21.3 versions prior to 21.3R2 on SRX Series; 21.4 versions prior to 21.4R2 on SRX Series. This issue does not affect Juniper Networks Junos OS versions prior to 20.2R1.

**NVD:** *juniper:junos 20.2; *juniper:junos 20.3; *juniper:junos 20.4; *juniper:junos 21.1; *juniper:junos 21.2; *juniper:junos 21.3; *juniper:junos 21.4; juniper:srx100 ; juniper:srx110 ; juniper:srx1400 ; juniper:srx1500 ; juniper:srx210 ; juniper:srx220 ; juniper:srx240 ; juniper:srx240h2 ; juniper:srx300 ; juniper:srx320 ; juniper:srx340 ; juniper:srx3400 ; juniper:srx345 ; juniper:srx3600 ; juniper:srx380 ; juniper:srx4000 ; juniper:srx4100 ; juniper:srx4200 ; juniper:srx4600 ; juniper:srx5000 ; juniper:srx5400 ; juniper:srx550 ; juniper:srx550_hm ; juniper:srx550m ; juniper:srx5600 ; juniper:srx | CWE 

- **v3** entities: Buffer Overflow/GPE, PFE/ORG, Juniper Networks Junos OS/ORG, PFE/ORG, UTM/ORG, Juniper Networks Junos/ORG, 20.2/CARDINAL, 20.2R3-S4/QUANTITY, 20.3/CARDINAL, 20.3R3/CARDINAL, 20.4/CARDINAL, 20.4R3/CARDINAL, 21.1/CARDINAL, 21.1R3/CARDINAL, 21.2/CARDINAL, 21.2R2/CARDINAL, 21.2R3/CARDINAL, 21.3/CARDINAL, 21.3R2/CARDINAL, 21.4/CARDINAL, 21.4R2/CARDINAL, Juniper Networks Junos OS/ORG, 20.2R1/CARDINAL, 20.2/VERSION, 20.3/VERSION, 20.4/VERSION, 21.1/VERSION, 21.2/VERSION, 21.3/VERSION, 21.4/VERSION, Juniper Networks Junos OS/SOFTWARE, Buffer Overflow/VULN_TYPE, Denial of Service/IMPACT, Denial of Service/IMPACT, network/ATTACK_VECTOR
  - security edges: Juniper Networks Junos OS -HAS_VERSION[mentioned_version]-> 20.2
- **v4sm** entities: PFE/ORG, Juniper Networks Junos OS/ORG, PFE/ORG, UTM/ORG, 20.2R3-S4/QUANTITY, 20.3R3/CARDINAL, 20.4R3/CARDINAL, 21.1R3/CARDINAL, 21.2R2/CARDINAL, 21.2R3/CARDINAL, 21.3R2/CARDINAL, 21.4R2/CARDINAL, Juniper Networks Junos OS/ORG, 20.2R1/CARDINAL, 20.2/VERSION, 20.3/VERSION, 20.4/VERSION, 21.1/VERSION, 21.2/VERSION, 21.3/VERSION, 21.4/VERSION, Juniper Networks Junos OS/SOFTWARE, Buffer Overflow/VULN_TYPE, Denial of Service/IMPACT, Denial of Service/IMPACT, network/ATTACK_VECTOR
  - security edges: Juniper Networks Junos OS -HAS_VERSION[mentioned_version]-> 20.2, Juniper Networks Junos OS -HAS_VERSION[mentioned_version]-> 20.3, ROOT -AFFECTS-> Juniper Networks Junos OS, ROOT -CLASSIFIED_AS-> Buffer Overflow, ROOT -CAUSES-> Denial of Service, ROOT -CAUSES-> Denial of Service, ROOT -EXPLOITED_BY-> network
- **v4** entities: Juniper Networks Junos OS/ORG, SRX series/PRODUCT, Enhanced Web Filtering/PRODUCT, 20.2R3-S4/PRODUCT, SRX Series/PRODUCT, 20.3R3-S3/PRODUCT, SRX Series/PRODUCT, 20.4R3-S3/PRODUCT, SRX Series/PRODUCT, 21.1R3-S1/PRODUCT, SRX Series/PRODUCT, 21.2R2-S2/PRODUCT, 21.2R3/PRODUCT, SRX Series/PRODUCT, 21.3R2/PRODUCT, SRX Series/PRODUCT, 21.4R2/PRODUCT, SRX Series/PRODUCT, Juniper Networks Junos OS/ORG, 20.2R1/PRODUCT, 20.2/VERSION, 20.3/VERSION, 20.4/VERSION, 21.1/VERSION, 21.2/VERSION, 21.3/VERSION, 21.4/VERSION, Juniper Networks Junos OS/SOFTWARE, Buffer Overflow/VULN_TYPE, Denial of Service/IMPACT, Denial of Service/IMPACT, network/ATTACK_VECTOR
  - security edges: Juniper Networks Junos OS -HAS_VERSION[mentioned_version]-> 20.2, Juniper Networks Junos OS -HAS_VERSION[mentioned_version]-> 20.3, ROOT -AFFECTS-> Juniper Networks Junos OS, ROOT -CLASSIFIED_AS-> Buffer Overflow, ROOT -CAUSES-> Denial of Service, ROOT -CAUSES-> Denial of Service, ROOT -EXPLOITED_BY-> network
- **v4dict** entities: SRX series/PRODUCT, Enhanced Web Filtering/PRODUCT, 20.2R3-S4/PRODUCT, SRX Series/PRODUCT, 20.3R3-S3/PRODUCT, SRX Series/PRODUCT, 20.4R3-S3/PRODUCT, SRX Series/PRODUCT, 21.1R3-S1/PRODUCT, SRX Series/PRODUCT, 21.2R2-S2/PRODUCT, 21.2R3/PRODUCT, SRX Series/PRODUCT, 21.3R2/PRODUCT, SRX Series/PRODUCT, 21.4R2/PRODUCT, SRX Series/PRODUCT, 20.2R1/PRODUCT, 20.2/VERSION, 20.3/VERSION, 20.4/VERSION, 21.1/VERSION, 21.2/VERSION, 21.3/VERSION, 21.4/VERSION, Junos/SOFTWARE, Juniper Networks Junos OS/SOFTWARE, Junos/SOFTWARE, Buffer Overflow/VULN_TYPE, Denial of Service/IMPACT, Denial of Service/IMPACT, network/ATTACK_VECTOR
  - security edges: Juniper Networks Junos OS -HAS_VERSION[mentioned_version]-> 20.2, Juniper Networks Junos OS -HAS_VERSION[mentioned_version]-> 20.3, ROOT -AFFECTS-> Junos, ROOT -AFFECTS-> Juniper Networks Junos OS, ROOT -AFFECTS-> Junos, ROOT -CLASSIFIED_AS-> Buffer Overflow, ROOT -CAUSES-> Denial of Service, ROOT -CAUSES-> Denial of Service, ROOT -EXPLOITED_BY-> network

## CVE-2022-22213

> A vulnerability in Handling of Undefined Values in the routing protocol daemon (RPD) process of Juniper Networks Junos OS and Junos OS Evolved may allow an unauthenticated network-based attacker to crash the RPD process by sending a specific BGP update while the system is under heavy load, leading to a Denial of Service (DoS). Continued receipt and processing of this packet will create a sustained Denial of Service (DoS) condition. Malicious exploitation of this issue requires a very specific combination of load, timing, and configuration of the vulnerable system which is beyond the direct control of the attacker. Internal reproduction has only been possible through artificially created load and specially instrumented source code. Systems are only vulnerable to this issue if BGP multipath is enabled. Routers not configured for BGP multipath are not vulnerable to this issue. This issue af

**NVD:** *juniper:junos 21.1; *juniper:junos 21.2; *juniper:junos 21.3; *juniper:junos 21.4; *juniper:junos_os_evolved 21.1; *juniper:junos_os_evolved 21.2; *juniper:junos_os_evolved 21.3; *juniper:junos_os_evolved 21.4 | CWE NVD-CWE-Other

- **v3** entities: Handling of Undefined Values/ORG, Juniper Networks Junos OS/ORG, Junos/PERSON, BGP/ORG, a Denial of Service/ORG, BGP/ORG, BGP/ORG, Juniper Networks Junos/ORG, 21.1/CARDINAL, 21.1R3/CARDINAL, 21.2/CARDINAL, 21.2R2/CARDINAL, 21.2R3/CARDINAL, 21.3/CARDINAL, 21.3R2/CARDINAL, 21.3R3/CARDINAL, 21.4/CARDINAL, 21.4R1/CARDINAL, 21.4R2/DATE, Juniper Networks Junos OS/ORG, 21.1/CARDINAL, 21.1R3/CARDINAL, 21.2/CARDINAL, 21.2R1-EVO/DATE, 21.3/CARDINAL, 21.3R3-EVO/MONEY, 21.4/CARDINAL, 21.4R1/CARDINAL, Juniper Networks Junos OS/ORG, 21.1/CARDINAL, Juniper Networks Junos OS/ORG, 21.1-EVO/MONEY, 21.1/VERSION, 21.2/VERSION, 21.3/VERSION, 21.4/VERSION, 21.1/VERSION, 21.2/VERSION, 21.3/VERSION, 21.4/VERSION, 21.1/VERSION, 21.1-EVO/VERSION, Juniper Networks Junos OS/SOFTWARE, Juniper Networks Junos OS Evolved/SOFTWARE, Juniper Networks Junos OS/SOFTWARE, Juniper Networks Junos OS Evolved/SOFTWARE, Denial of Service/IMPACT, Denial of Service/IMPACT, network-based/ATTACK_VECTOR, the attacker/ATTACK_VECTOR
  - security edges: Juniper Networks Junos OS -HAS_VERSION[mentioned_version]-> 21.1, Juniper Networks Junos OS Evolved -HAS_VERSION[mentioned_version]-> 21.1, Juniper Networks Junos OS -HAS_VERSION[<]-> 21.1, Juniper Networks Junos OS Evolved -HAS_VERSION[<]-> 21.1-EVO
- **v4sm** entities: Handling of Undefined Values/ORG, Juniper Networks Junos OS/ORG, Junos/PERSON, BGP/ORG, BGP/ORG, BGP/ORG, 21.1R3/CARDINAL, 21.2R2/CARDINAL, 21.2R3/CARDINAL, 21.3R2/CARDINAL, 21.3R3/CARDINAL, 21.4R1/CARDINAL, 21.4R2/DATE, 21.1R3/CARDINAL, 21.2R1-EVO/DATE, 21.3R3-EVO/MONEY, 21.4R1/CARDINAL, 21.1/VERSION, 21.2/VERSION, 21.3/VERSION, 21.4/VERSION, 21.1/VERSION, 21.2/VERSION, 21.3/VERSION, 21.4/VERSION, 21.1/VERSION, 21.1-EVO/VERSION, Juniper Networks Junos OS/SOFTWARE, Juniper Networks Junos OS Evolved/SOFTWARE, Juniper Networks Junos OS/SOFTWARE, Juniper Networks Junos OS Evolved/SOFTWARE, Denial of Service/IMPACT, Denial of Service/IMPACT, network-based/ATTACK_VECTOR, the attacker/ATTACK_VECTOR
  - security edges: Juniper Networks Junos OS -HAS_VERSION[mentioned_version]-> 21.1, Juniper Networks Junos OS Evolved -HAS_VERSION[mentioned_version]-> 21.1, Juniper Networks Junos OS -HAS_VERSION[<]-> 21.1, Juniper Networks Junos OS Evolved -HAS_VERSION[<]-> 21.1-EVO, Juniper Networks Junos OS -HAS_VERSION[mentioned_version]-> 21.2, Juniper Networks Junos OS -HAS_VERSION[mentioned_version]-> 21.3, Juniper Networks Junos OS Evolved -HAS_VERSION[mentioned_version]-> 21.2, ROOT -AFFECTS-> Juniper Networks Junos OS, ROOT -AFFECTS-> Juniper Networks Junos OS Evolved, ROOT -AFFECTS-> Juniper Networks Junos OS, ROOT -AFFECTS-> Juniper Networks Junos OS Evolved, ROOT -CAUSES-> Denial of Service, ROOT -CAUSES-> Denial of Service, ROOT -EXPLOITED_BY-> network-based, ROOT -EXPLOITED_BY-> the attacker
- **v4** entities: Juniper Networks Junos OS/ORG, Junos OS Evolved/PRODUCT, 21.1R3-S1/PRODUCT, 21.2R2-S2/PRODUCT, 21.3R2/PRODUCT, 21.3R3/PRODUCT, 21.4R1-S1/PRODUCT, 21.4R2/PRODUCT, 21.1R3-S1/PRODUCT, 21.2R1-EVO/PRODUCT, 21.3R3-EVO/PRODUCT, prior to/DATE, 21.1/VERSION, 21.2/VERSION, 21.3/VERSION, 21.4/VERSION, 21.1/VERSION, 21.2/VERSION, 21.3/VERSION, 21.4/VERSION, 21.1/VERSION, 21.1-EVO/VERSION, Juniper Networks Junos OS/SOFTWARE, Juniper Networks Junos OS Evolved/SOFTWARE, Juniper Networks Junos OS/SOFTWARE, Juniper Networks Junos OS Evolved/SOFTWARE, Denial of Service/IMPACT, Denial of Service/IMPACT, network-based/ATTACK_VECTOR, the attacker/ATTACK_VECTOR
  - security edges: Juniper Networks Junos OS -HAS_VERSION[mentioned_version]-> 21.1, Juniper Networks Junos OS Evolved -HAS_VERSION[mentioned_version]-> 21.1, Juniper Networks Junos OS -HAS_VERSION[<]-> 21.1, Juniper Networks Junos OS Evolved -HAS_VERSION[<]-> 21.1-EVO, Juniper Networks Junos OS -HAS_VERSION[mentioned_version]-> 21.2, Juniper Networks Junos OS -HAS_VERSION[mentioned_version]-> 21.3, Juniper Networks Junos OS Evolved -HAS_VERSION[mentioned_version]-> 21.2, ROOT -AFFECTS-> Juniper Networks Junos OS, ROOT -AFFECTS-> Juniper Networks Junos OS Evolved, ROOT -AFFECTS-> Juniper Networks Junos OS, ROOT -AFFECTS-> Juniper Networks Junos OS Evolved, ROOT -CAUSES-> Denial of Service, ROOT -CAUSES-> Denial of Service, ROOT -EXPLOITED_BY-> network-based, ROOT -EXPLOITED_BY-> the attacker
- **v4dict** entities: 21.1R3-S1/PRODUCT, 21.2R2-S2/PRODUCT, 21.3R2/PRODUCT, 21.3R3/PRODUCT, 21.4R1-S1/PRODUCT, 21.4R2/PRODUCT, 21.1R3-S1/PRODUCT, 21.2R1-EVO/PRODUCT, 21.3R3-EVO/PRODUCT, prior to/DATE, 21.1/VERSION, 21.2/VERSION, 21.3/VERSION, 21.4/VERSION, 21.1/VERSION, 21.2/VERSION, 21.3/VERSION, 21.4/VERSION, 21.1/VERSION, 21.1-EVO/VERSION, Junos/SOFTWARE, Junos OS Evolved/SOFTWARE, Juniper Networks Junos OS/SOFTWARE, Juniper Networks Junos OS Evolved/SOFTWARE, Juniper Networks Junos OS/SOFTWARE, Juniper Networks Junos OS Evolved/SOFTWARE, Denial of Service/IMPACT, Denial of Service/IMPACT, network-based/ATTACK_VECTOR, the attacker/ATTACK_VECTOR
  - security edges: Juniper Networks Junos OS -HAS_VERSION[mentioned_version]-> 21.1, Juniper Networks Junos OS Evolved -HAS_VERSION[mentioned_version]-> 21.1, Juniper Networks Junos OS -HAS_VERSION[<]-> 21.1, Juniper Networks Junos OS Evolved -HAS_VERSION[<]-> 21.1-EVO, Juniper Networks Junos OS -HAS_VERSION[mentioned_version]-> 21.2, Juniper Networks Junos OS -HAS_VERSION[mentioned_version]-> 21.3, Juniper Networks Junos OS Evolved -HAS_VERSION[mentioned_version]-> 21.2, ROOT -AFFECTS-> Junos, ROOT -AFFECTS-> Junos OS Evolved, ROOT -AFFECTS-> Juniper Networks Junos OS, ROOT -AFFECTS-> Juniper Networks Junos OS Evolved, ROOT -AFFECTS-> Juniper Networks Junos OS, ROOT -AFFECTS-> Juniper Networks Junos OS Evolved, ROOT -CAUSES-> Denial of Service, ROOT -CAUSES-> Denial of Service, ROOT -EXPLOITED_BY-> network-based, ROOT -EXPLOITED_BY-> the attacker

## CVE-2022-22370

> IBM Security Verify Access 10.0.0.0, 10.0.1.0, 10.0.2.0, and 10.0.3.0 is vulnerable to cross-site scripting. This vulnerability allows users to embed arbitrary JavaScript code in the Web UI thus altering the intended functionality potentially leading to credentials disclosure within a trusted session. IBM X-Force ID: 221194.

**NVD:** *ibm:security_verify_access 10.0.0.0; *ibm:security_verify_access 10.0.1.0; *ibm:security_verify_access 10.0.2.0; *ibm:security_verify_access 10.0.3.0 | CWE CWE-79

- **v3** entities: IBM Security Verify Access/ORG, 10.0.1.0/CARDINAL, JavaScript/PRODUCT, UI/ORG, IBM/ORG, 221194/DATE, 10.0.0.0/VERSION, 10.0.1.0/VERSION, 10.0.2.0/VERSION, 10.0.3.0/VERSION, IBM Security Verify Access/SOFTWARE, cross-site scripting/VULN_TYPE
  - security edges: IBM Security Verify Access -HAS_VERSION[mentioned_version]-> 10.0.0.0
- **v4sm** entities: JavaScript/PRODUCT, UI/ORG, IBM/ORG, 221194/DATE, 10.0.0.0/VERSION, 10.0.1.0/VERSION, 10.0.2.0/VERSION, 10.0.3.0/VERSION, IBM Security Verify Access/SOFTWARE, cross-site scripting/VULN_TYPE
  - security edges: IBM Security Verify Access -HAS_VERSION[mentioned_version]-> 10.0.0.0, IBM Security Verify Access -HAS_VERSION[mentioned_version]-> 10.0.1.0, IBM Security Verify Access -HAS_VERSION[mentioned_version]-> 10.0.2.0, IBM Security Verify Access -HAS_VERSION[mentioned_version]-> 10.0.3.0, ROOT -AFFECTS-> IBM Security Verify Access, ROOT -CLASSIFIED_AS-> cross-site scripting
- **v4** entities: IBM/ORG, 221194/CARDINAL, 10.0.0.0/VERSION, 10.0.1.0/VERSION, 10.0.2.0/VERSION, 10.0.3.0/VERSION, IBM Security Verify Access/SOFTWARE, cross-site scripting/VULN_TYPE
  - security edges: IBM Security Verify Access -HAS_VERSION[mentioned_version]-> 10.0.0.0, IBM Security Verify Access -HAS_VERSION[mentioned_version]-> 10.0.1.0, IBM Security Verify Access -HAS_VERSION[mentioned_version]-> 10.0.2.0, IBM Security Verify Access -HAS_VERSION[mentioned_version]-> 10.0.3.0, ROOT -AFFECTS-> IBM Security Verify Access, ROOT -CLASSIFIED_AS-> cross-site scripting
- **v4dict** entities: IBM/ORG, 221194/CARDINAL, 10.0.0.0/VERSION, 10.0.1.0/VERSION, 10.0.2.0/VERSION, 10.0.3.0/VERSION, IBM Security Verify Access/SOFTWARE, cross-site scripting/VULN_TYPE
  - security edges: IBM Security Verify Access -HAS_VERSION[mentioned_version]-> 10.0.0.0, IBM Security Verify Access -HAS_VERSION[mentioned_version]-> 10.0.1.0, IBM Security Verify Access -HAS_VERSION[mentioned_version]-> 10.0.2.0, IBM Security Verify Access -HAS_VERSION[mentioned_version]-> 10.0.3.0, ROOT -AFFECTS-> IBM Security Verify Access, ROOT -CLASSIFIED_AS-> cross-site scripting

## CVE-2022-22686

> Cross-Site Request Forgery (CSRF) vulnerability in webapi component in Synology Calendar before 2.3.4-0631 allows remote authenticated users to hijack the authentication of administrators via unspecified vectors.

**NVD:** *synology:calendar  up to (excluding) 2.3.4-0631 | CWE 

- **v3** entities: 2.3.4-0631/VERSION, Synology Calendar/SOFTWARE, Cross-Site Request Forgery/VULN_TYPE, CSRF/IMPACT, remote/ATTACK_VECTOR
  - security edges: Synology Calendar -HAS_VERSION[<]-> 2.3.4-0631
- **v4sm** entities: 2.3.4-0631/VERSION, Synology Calendar/SOFTWARE, Cross-Site Request Forgery/VULN_TYPE, CSRF/IMPACT, remote/ATTACK_VECTOR
  - security edges: Synology Calendar -HAS_VERSION[<]-> 2.3.4-0631, ROOT -AFFECTS-> Synology Calendar, ROOT -CLASSIFIED_AS-> Cross-Site Request Forgery, ROOT -CAUSES-> CSRF, ROOT -EXPLOITED_BY-> remote
- **v4** entities: 2.3.4-0631/VERSION, Synology Calendar/SOFTWARE, Cross-Site Request Forgery/VULN_TYPE, CSRF/IMPACT, remote/ATTACK_VECTOR
  - security edges: Synology Calendar -HAS_VERSION[<]-> 2.3.4-0631, ROOT -AFFECTS-> Synology Calendar, ROOT -CLASSIFIED_AS-> Cross-Site Request Forgery, ROOT -CAUSES-> CSRF, ROOT -EXPLOITED_BY-> remote
- **v4dict** entities: 2.3.4-0631/VERSION, Synology Calendar/SOFTWARE, Cross-Site Request Forgery/VULN_TYPE, CSRF/IMPACT, remote/ATTACK_VECTOR
  - security edges: Synology Calendar -HAS_VERSION[<]-> 2.3.4-0631, ROOT -AFFECTS-> Synology Calendar, ROOT -CLASSIFIED_AS-> Cross-Site Request Forgery, ROOT -CAUSES-> CSRF, ROOT -EXPLOITED_BY-> remote

## CVE-2022-24015

> A buffer overflow vulnerability exists in the GetValue functionality of TCL LinkHub Mesh Wi-Fi MS1G_00_01.00_14. A specially-crafted configuration value can lead to a buffer overflow. An attacker can modify a configuration value to trigger this vulnerability.This vulnerability represents all occurances of the buffer overflow vulnerability within the log_upload binary.

**NVD:** *tcl:linkhub_mesh_wifi_ac1200 ms1g_00_01.00_14; tcl:linkhub_mesh_wifi_ac1200  | CWE CWE-120

- **v3** entities: GetValue/ORG, TCL/ORG, buffer overflow/VULN_TYPE, buffer overflow/VULN_TYPE, buffer overflow/VULN_TYPE, specially-crafted/ATTACK_VECTOR, attacker can/ATTACK_VECTOR
  - security edges: none
- **v4sm** entities: GetValue/ORG, TCL/ORG, buffer overflow/VULN_TYPE, buffer overflow/VULN_TYPE, buffer overflow/VULN_TYPE, specially-crafted/ATTACK_VECTOR, attacker can/ATTACK_VECTOR
  - security edges: ROOT -CLASSIFIED_AS-> buffer overflow, ROOT -CLASSIFIED_AS-> buffer overflow, ROOT -CLASSIFIED_AS-> buffer overflow, ROOT -EXPLOITED_BY-> specially-crafted, ROOT -EXPLOITED_BY-> attacker can
- **v4** entities: GetValue/PRODUCT, TCL/ORG, LinkHub Mesh/PRODUCT, -Fi/PRODUCT, buffer overflow/VULN_TYPE, buffer overflow/VULN_TYPE, buffer overflow/VULN_TYPE, specially-crafted/ATTACK_VECTOR, attacker can/ATTACK_VECTOR
  - security edges: ROOT -CLASSIFIED_AS-> buffer overflow, ROOT -CLASSIFIED_AS-> buffer overflow, ROOT -CLASSIFIED_AS-> buffer overflow, ROOT -EXPLOITED_BY-> specially-crafted, ROOT -EXPLOITED_BY-> attacker can
- **v4dict** entities: GetValue/PRODUCT, TCL/ORG, LinkHub Mesh/PRODUCT, -Fi/PRODUCT, buffer overflow/VULN_TYPE, buffer overflow/VULN_TYPE, buffer overflow/VULN_TYPE, specially-crafted/ATTACK_VECTOR, attacker can/ATTACK_VECTOR
  - security edges: ROOT -CLASSIFIED_AS-> buffer overflow, ROOT -CLASSIFIED_AS-> buffer overflow, ROOT -CLASSIFIED_AS-> buffer overflow, ROOT -EXPLOITED_BY-> specially-crafted, ROOT -EXPLOITED_BY-> attacker can

## CVE-2022-24021

> A buffer overflow vulnerability exists in the GetValue functionality of TCL LinkHub Mesh Wi-Fi MS1G_00_01.00_14. A specially-crafted configuration value can lead to a buffer overflow. An attacker can modify a configuration value to trigger this vulnerability.This vulnerability represents all occurances of the buffer overflow vulnerability within the online_process binary.

**NVD:** *tcl:linkhub_mesh_wifi_ac1200 ms1g_00_01.00_14; tcl:linkhub_mesh_wifi_ac1200  | CWE 

- **v3** entities: GetValue/ORG, TCL/ORG, buffer overflow/VULN_TYPE, buffer overflow/VULN_TYPE, buffer overflow/VULN_TYPE, specially-crafted/ATTACK_VECTOR, attacker can/ATTACK_VECTOR
  - security edges: none
- **v4sm** entities: GetValue/ORG, TCL/ORG, buffer overflow/VULN_TYPE, buffer overflow/VULN_TYPE, buffer overflow/VULN_TYPE, specially-crafted/ATTACK_VECTOR, attacker can/ATTACK_VECTOR
  - security edges: ROOT -CLASSIFIED_AS-> buffer overflow, ROOT -CLASSIFIED_AS-> buffer overflow, ROOT -CLASSIFIED_AS-> buffer overflow, ROOT -EXPLOITED_BY-> specially-crafted, ROOT -EXPLOITED_BY-> attacker can
- **v4** entities: GetValue/PRODUCT, TCL/ORG, LinkHub Mesh Wi-Fi/PRODUCT, buffer overflow/VULN_TYPE, buffer overflow/VULN_TYPE, buffer overflow/VULN_TYPE, specially-crafted/ATTACK_VECTOR, attacker can/ATTACK_VECTOR
  - security edges: ROOT -CLASSIFIED_AS-> buffer overflow, ROOT -CLASSIFIED_AS-> buffer overflow, ROOT -CLASSIFIED_AS-> buffer overflow, ROOT -EXPLOITED_BY-> specially-crafted, ROOT -EXPLOITED_BY-> attacker can
- **v4dict** entities: GetValue/PRODUCT, TCL/ORG, LinkHub Mesh Wi-Fi/PRODUCT, buffer overflow/VULN_TYPE, buffer overflow/VULN_TYPE, buffer overflow/VULN_TYPE, specially-crafted/ATTACK_VECTOR, attacker can/ATTACK_VECTOR
  - security edges: ROOT -CLASSIFIED_AS-> buffer overflow, ROOT -CLASSIFIED_AS-> buffer overflow, ROOT -CLASSIFIED_AS-> buffer overflow, ROOT -EXPLOITED_BY-> specially-crafted, ROOT -EXPLOITED_BY-> attacker can

## CVE-2022-2479

> Insufficient validation of untrusted input in File in Google Chrome on Android prior to 103.0.5060.134 allowed an attacker who convinced a user to install a malicious app to obtain potentially sensitive information from internal file directories via a crafted HTML page.

**NVD:** *google:chrome  up to (excluding) 103.0.5060.134; google:android  | CWE CWE-20, CWE-668

- **v3** entities: File/ORG, Android/ORG, HTML/ORG, 103.0.5060.134/VERSION, Chrome/SOFTWARE, Android/SOFTWARE, untrusted input/ATTACK_VECTOR, attacker who/ATTACK_VECTOR
  - security edges: Android -HAS_VERSION[<]-> 103.0.5060.134
- **v4sm** entities: File/ORG, HTML/ORG, 103.0.5060.134/VERSION, Chrome/SOFTWARE, Android/SOFTWARE, untrusted input/ATTACK_VECTOR, attacker who/ATTACK_VECTOR
  - security edges: Android -HAS_VERSION[<]-> 103.0.5060.134, ROOT -AFFECTS-> Chrome, ROOT -AFFECTS-> Android, ROOT -EXPLOITED_BY-> untrusted input, ROOT -EXPLOITED_BY-> attacker who
- **v4** entities: 103.0.5060.134/VERSION, Chrome/SOFTWARE, Android/SOFTWARE, untrusted input/ATTACK_VECTOR, attacker who/ATTACK_VECTOR
  - security edges: Android -HAS_VERSION[<]-> 103.0.5060.134, ROOT -AFFECTS-> Chrome, ROOT -AFFECTS-> Android, ROOT -EXPLOITED_BY-> untrusted input, ROOT -EXPLOITED_BY-> attacker who
- **v4dict** entities: 103.0.5060.134/VERSION, Google Chrome/SOFTWARE, Android/SOFTWARE, untrusted input/ATTACK_VECTOR, attacker who/ATTACK_VECTOR
  - security edges: Android -HAS_VERSION[<]-> 103.0.5060.134, ROOT -AFFECTS-> Google Chrome, ROOT -AFFECTS-> Android, ROOT -EXPLOITED_BY-> untrusted input, ROOT -EXPLOITED_BY-> attacker who

## CVE-2022-25803

> Best Practical Request Tracker (RT) before 5.0.3 has an Open Redirect via a ticket search.

**NVD:** *bestpractical:request_tracker  up to (excluding) 5.0.3 | CWE CWE-601

- **v3** entities: Request Tracker/PERSON, 5.0.3/CARDINAL, 5.0.3/VERSION
  - security edges: none
- **v4sm** entities: Request Tracker/PERSON, 5.0.3/VERSION
  - security edges: none
- **v4** entities: 5.0.3/VERSION
  - security edges: none
- **v4dict** entities: 5.0.3/VERSION
  - security edges: none

## CVE-2022-26117

> An empty password in configuration file vulnerability [CWE-258] in FortiNAC version 8.3.7 and below, 8.5.2 and below, 8.5.4, 8.6.0, 8.6.5 and below, 8.7.6 and below, 8.8.11 and below, 9.1.5 and below, 9.2.3 and below may allow an authenticated attacker to access the MySQL databases via the CLI.

**NVD:** *fortinet:fortinac  from (including) 8.5.0 up to (including) 8.5.2; *fortinet:fortinac  from (including) 8.6.2 up to (including) 8.6.5; *fortinet:fortinac  from (including) 8.7.0 up to (including) 8.7.6; *fortinet:fortinac  from (including) 8.8.0 up to (including) 8.8.11; *fortinet:fortinac  from (including) 9.1.0 up to (excluding) 9.1.6; *fortinet:fortinac  from (including) 9.2.0 up to (excluding) 9.2.4; *fortinet:fortinac 8.3.7; *fortinet:fortinac 8.5.4; *fortinet:fortinac 8.6.0 | CWE CWE-521

- **v3** entities: 8.5.2/CARDINAL, 8.5.4/CARDINAL, 8.6.0/CARDINAL, CLI/ORG, CWE-258/CWE_ID, 8.3.7/VERSION, 8.5.2/VERSION, 8.5.4/VERSION, 8.6.0/VERSION, 8.6.5/VERSION, 8.7.6/VERSION, 8.8.11/VERSION, 9.1.5/VERSION, 9.2.3/VERSION, FortiNAC/SOFTWARE, MySQL/SOFTWARE
  - security edges: FortiNAC -HAS_VERSION[<=]-> 8.3.7
- **v4sm** entities: CLI/ORG, CWE-258/CWE_ID, 8.3.7/VERSION, 8.5.2/VERSION, 8.5.4/VERSION, 8.6.0/VERSION, 8.6.5/VERSION, 8.7.6/VERSION, 8.8.11/VERSION, 9.1.5/VERSION, 9.2.3/VERSION, FortiNAC/SOFTWARE, MySQL/SOFTWARE
  - security edges: FortiNAC -HAS_VERSION[<=]-> 8.3.7, FortiNAC -HAS_VERSION[<=]-> 8.5.2, FortiNAC -HAS_VERSION[mentioned_version]-> 8.5.4, FortiNAC -HAS_VERSION[mentioned_version]-> 8.6.0, FortiNAC -HAS_VERSION[<=]-> 8.6.5, FortiNAC -HAS_VERSION[<=]-> 8.7.6, ROOT -CLASSIFIED_AS-> CWE-258, ROOT -AFFECTS-> FortiNAC, ROOT -AFFECTS-> MySQL
- **v4** entities: CWE-258/CWE_ID, 8.3.7/VERSION, 8.5.2/VERSION, 8.5.4/VERSION, 8.6.0/VERSION, 8.6.5/VERSION, 8.7.6/VERSION, 8.8.11/VERSION, 9.1.5/VERSION, 9.2.3/VERSION, FortiNAC/SOFTWARE, MySQL/SOFTWARE
  - security edges: FortiNAC -HAS_VERSION[<=]-> 8.3.7, FortiNAC -HAS_VERSION[<=]-> 8.5.2, FortiNAC -HAS_VERSION[mentioned_version]-> 8.5.4, FortiNAC -HAS_VERSION[mentioned_version]-> 8.6.0, FortiNAC -HAS_VERSION[<=]-> 8.6.5, FortiNAC -HAS_VERSION[<=]-> 8.7.6, ROOT -CLASSIFIED_AS-> CWE-258, ROOT -AFFECTS-> FortiNAC, ROOT -AFFECTS-> MySQL
- **v4dict** entities: CWE-258/CWE_ID, 8.3.7/VERSION, 8.5.2/VERSION, 8.5.4/VERSION, 8.6.0/VERSION, 8.6.5/VERSION, 8.7.6/VERSION, 8.8.11/VERSION, 9.1.5/VERSION, 9.2.3/VERSION, FortiNAC/SOFTWARE, MySQL/SOFTWARE
  - security edges: FortiNAC -HAS_VERSION[<=]-> 8.3.7, FortiNAC -HAS_VERSION[<=]-> 8.5.2, FortiNAC -HAS_VERSION[mentioned_version]-> 8.5.4, FortiNAC -HAS_VERSION[mentioned_version]-> 8.6.0, FortiNAC -HAS_VERSION[<=]-> 8.6.5, FortiNAC -HAS_VERSION[<=]-> 8.7.6, ROOT -CLASSIFIED_AS-> CWE-258, ROOT -AFFECTS-> FortiNAC, ROOT -AFFECTS-> MySQL

## CVE-2022-2623

> Use after free in Offline in Google Chrome on Android prior to 104.0.5112.79 allowed a remote attacker who convinced a user to engage in specific user interactions to potentially exploit heap corruption via specific UI interactions.

**NVD:** *fedoraproject:fedora 37; *google:chrome  up to (excluding) 104.0.5112.79; google:android  | CWE CWE-362, CWE-416

- **v3** entities: Offline/GPE, Android/ORG, UI/ORG, 104.0.5112.79/VERSION, Chrome/SOFTWARE, Android/SOFTWARE, Use after free/VULN_TYPE, remote attacker/ATTACK_VECTOR
  - security edges: Android -HAS_VERSION[<]-> 104.0.5112.79
- **v4sm** entities: Offline/GPE, UI/ORG, 104.0.5112.79/VERSION, Chrome/SOFTWARE, Android/SOFTWARE, Use after free/VULN_TYPE, remote attacker/ATTACK_VECTOR
  - security edges: Android -HAS_VERSION[<]-> 104.0.5112.79, ROOT -AFFECTS-> Chrome, ROOT -AFFECTS-> Android, ROOT -CLASSIFIED_AS-> Use after free, ROOT -EXPLOITED_BY-> remote attacker
- **v4** entities: 104.0.5112.79/VERSION, Chrome/SOFTWARE, Android/SOFTWARE, Use after free/VULN_TYPE, remote attacker/ATTACK_VECTOR
  - security edges: Android -HAS_VERSION[<]-> 104.0.5112.79, ROOT -AFFECTS-> Chrome, ROOT -AFFECTS-> Android, ROOT -CLASSIFIED_AS-> Use after free, ROOT -EXPLOITED_BY-> remote attacker
- **v4dict** entities: 104.0.5112.79/VERSION, Google Chrome/SOFTWARE, Android/SOFTWARE, Use after free/VULN_TYPE, remote attacker/ATTACK_VECTOR
  - security edges: Android -HAS_VERSION[<]-> 104.0.5112.79, ROOT -AFFECTS-> Google Chrome, ROOT -AFFECTS-> Android, ROOT -CLASSIFIED_AS-> Use after free, ROOT -EXPLOITED_BY-> remote attacker

## CVE-2022-26342

> A buffer overflow vulnerability exists in the confsrv ucloud_set_node_location functionality of TCL LinkHub Mesh Wi-Fi MS1G_00_01.00_14. A specially-crafted network packet can lead to a buffer overflow. An attacker can send a malicious packet to trigger this vulnerability.

**NVD:** *tcl:linkhub_mesh_wifi_ac1200 ms1g_00_01.00_14; tcl:linkhub_mesh_wifi_ac1200  | CWE 

- **v3** entities: TCL/ORG, buffer overflow/VULN_TYPE, buffer overflow/VULN_TYPE, specially-crafted/ATTACK_VECTOR, attacker can/ATTACK_VECTOR, network/ATTACK_VECTOR
  - security edges: none
- **v4sm** entities: TCL/ORG, buffer overflow/VULN_TYPE, buffer overflow/VULN_TYPE, specially-crafted/ATTACK_VECTOR, attacker can/ATTACK_VECTOR, network/ATTACK_VECTOR
  - security edges: ROOT -CLASSIFIED_AS-> buffer overflow, ROOT -CLASSIFIED_AS-> buffer overflow, ROOT -EXPLOITED_BY-> specially-crafted, ROOT -EXPLOITED_BY-> attacker can, ROOT -EXPLOITED_BY-> network
- **v4** entities: TCL LinkHub Mesh/PRODUCT, buffer overflow/VULN_TYPE, buffer overflow/VULN_TYPE, specially-crafted/ATTACK_VECTOR, attacker can/ATTACK_VECTOR, network/ATTACK_VECTOR
  - security edges: ROOT -CLASSIFIED_AS-> buffer overflow, ROOT -CLASSIFIED_AS-> buffer overflow, ROOT -EXPLOITED_BY-> specially-crafted, ROOT -EXPLOITED_BY-> attacker can, ROOT -EXPLOITED_BY-> network
- **v4dict** entities: TCL LinkHub Mesh/PRODUCT, buffer overflow/VULN_TYPE, buffer overflow/VULN_TYPE, specially-crafted/ATTACK_VECTOR, attacker can/ATTACK_VECTOR, network/ATTACK_VECTOR
  - security edges: ROOT -CLASSIFIED_AS-> buffer overflow, ROOT -CLASSIFIED_AS-> buffer overflow, ROOT -EXPLOITED_BY-> specially-crafted, ROOT -EXPLOITED_BY-> attacker can, ROOT -EXPLOITED_BY-> network

## CVE-2022-2648

> A vulnerability was found in SourceCodester Multi Language Hotel Management Software. It has been rated as critical. This issue affects some unknown processing. The manipulation of the argument room_id leads to sql injection. The attack may be initiated remotely. The exploit has been disclosed to the public and may be used. The associated identifier of this vulnerability is VDB-205595.

**NVD:** *multi_language_hotel_management_software_project:multi_language_hotel_management_software  | CWE 

- **v3** entities: SourceCodester Multi Language Hotel Management Software/ORG, VDB-205595/PRODUCT, sql injection/VULN_TYPE
  - security edges: none
- **v4sm** entities: SourceCodester Multi Language Hotel Management Software/ORG, VDB-205595/PRODUCT, sql injection/VULN_TYPE
  - security edges: ROOT -CLASSIFIED_AS-> sql injection
- **v4** entities: SourceCodester Multi Language Hotel Management Software/PRODUCT, sql injection/VULN_TYPE
  - security edges: ROOT -CLASSIFIED_AS-> sql injection
- **v4dict** entities: SourceCodester Multi Language Hotel Management Software/PRODUCT, sql injection/VULN_TYPE
  - security edges: ROOT -CLASSIFIED_AS-> sql injection

## CVE-2022-2664

> A vulnerability classified as critical has been found in Private Cloud Management Platform. Affected is an unknown function of the file /management/api/rcx_management/global_config_query of the component POST Request Handler. The manipulation leads to improper authentication. It is possible to launch the attack remotely. VDB-205614 is the identifier assigned to this vulnerability.

**NVD:** *private_cloud_management_platform_project:private_cloud_management_platform  | CWE 

- **v3** entities: Private Cloud Management Platform/ORG, Request Handler/PERSON, VDB-205614/ORG, Request Handler/CODE_ELEMENT
  - security edges: none
- **v4sm** entities: Private Cloud Management Platform/ORG, VDB-205614/ORG, Request Handler/CODE_ELEMENT
  - security edges: ROOT -LOCATED_IN-> Request Handler
- **v4** entities: VDB-205614/PRODUCT, Request Handler/CODE_ELEMENT
  - security edges: ROOT -LOCATED_IN-> Request Handler
- **v4dict** entities: VDB-205614/PRODUCT, Request Handler/CODE_ELEMENT
  - security edges: ROOT -LOCATED_IN-> Request Handler

## CVE-2022-27937

> Pexip Infinity before 27.3 allows remote attackers to trigger excessive resource consumption via H.264.

**NVD:** *pexip:pexip_infinity  up to (excluding) 27.3 | CWE CWE-400

- **v3** entities: 27.3/CARDINAL, H.264/PRODUCT, 27.3/VERSION, Pexip Infinity/SOFTWARE, remote/ATTACK_VECTOR
  - security edges: Pexip Infinity -HAS_VERSION[<]-> 27.3
- **v4sm** entities: H.264/PRODUCT, 27.3/VERSION, Pexip Infinity/SOFTWARE, remote/ATTACK_VECTOR
  - security edges: Pexip Infinity -HAS_VERSION[<]-> 27.3, ROOT -AFFECTS-> Pexip Infinity, ROOT -EXPLOITED_BY-> remote
- **v4** entities: H.264/PRODUCT, 27.3/VERSION, Pexip Infinity/SOFTWARE, remote/ATTACK_VECTOR
  - security edges: Pexip Infinity -HAS_VERSION[<]-> 27.3, ROOT -AFFECTS-> Pexip Infinity, ROOT -EXPLOITED_BY-> remote
- **v4dict** entities: H.264/PRODUCT, 27.3/VERSION, Pexip Infinity/SOFTWARE, remote/ATTACK_VECTOR
  - security edges: Pexip Infinity -HAS_VERSION[<]-> 27.3, ROOT -AFFECTS-> Pexip Infinity, ROOT -EXPLOITED_BY-> remote

## CVE-2022-28731

> A carefully crafted request on UserPreferences.jsp could trigger an CSRF vulnerability on Apache JSPWiki before 2.11.3, which could allow the attacker to modify the email associated with the attacked account, and then a reset password request from the login page.

**NVD:** *apache:jspwiki  up to (excluding) 2.11.3 | CWE CWE-352

- **v3** entities: Apache JSPWiki/PRODUCT, 2.11.3/CARDINAL, 2.11.3/VERSION, Apache JSPWiki/SOFTWARE, CSRF/IMPACT, crafted request/ATTACK_VECTOR, the attacker/ATTACK_VECTOR
  - security edges: Apache JSPWiki -HAS_VERSION[<]-> 2.11.3
- **v4sm** entities: 2.11.3/VERSION, Apache JSPWiki/SOFTWARE, CSRF/IMPACT, crafted request/ATTACK_VECTOR, the attacker/ATTACK_VECTOR
  - security edges: Apache JSPWiki -HAS_VERSION[<]-> 2.11.3, ROOT -AFFECTS-> Apache JSPWiki, ROOT -CAUSES-> CSRF, ROOT -EXPLOITED_BY-> crafted request, ROOT -EXPLOITED_BY-> the attacker
- **v4** entities: 2.11.3/VERSION, Apache JSPWiki/SOFTWARE, CSRF/IMPACT, crafted request/ATTACK_VECTOR, the attacker/ATTACK_VECTOR
  - security edges: Apache JSPWiki -HAS_VERSION[<]-> 2.11.3, ROOT -AFFECTS-> Apache JSPWiki, ROOT -CAUSES-> CSRF, ROOT -EXPLOITED_BY-> crafted request, ROOT -EXPLOITED_BY-> the attacker
- **v4dict** entities: 2.11.3/VERSION, Apache JSPWiki/SOFTWARE, CSRF/IMPACT, crafted request/ATTACK_VECTOR, the attacker/ATTACK_VECTOR
  - security edges: Apache JSPWiki -HAS_VERSION[<]-> 2.11.3, ROOT -AFFECTS-> Apache JSPWiki, ROOT -CAUSES-> CSRF, ROOT -EXPLOITED_BY-> crafted request, ROOT -EXPLOITED_BY-> the attacker

## CVE-2022-29963

> The Emerson DeltaV Distributed Control System (DCS) controllers and IO cards through 2022-04-29 misuse passwords. TELNET on port 18550 provides access to a root shell via hardcoded credentials. This affects S-series, P-series, and CIOC/EIOC nodes. NOTE: this is different from CVE-2014-2350.

**NVD:** *emerson:deltav_distributed_control_system_sq_controller_firmware  up to (including) 2022-04-29; *emerson:deltav_distributed_control_system_sx_controller_firmware  up to (including) 2022-04-29; *emerson:se4002s1t2b6_high_side_40-pin_mass_i/o_terminal_block_firmware  up to (including) 2022-04-29; *emerson:se4003s2b4_16-pin_mass_i/o_terminal_block_firmware  up to (including) 2022-04-29; *emerson:se4003s2b524-pin_mass_i/o_terminal_block_firmware  up to (including) 2022-04-29; *emerson:se4017p0_h1_i/o_interface_card_and_terminl_block_firmware  up to (including) 2022-04-29; *emerson:se4017p1_h1_i/o | CWE CWE-798

- **v3** entities: The Emerson DeltaV Distributed Control System/ORG, DCS/ORG, IO/GPE, 2022-04-29/DATE, TELNET/ORG, 18550/CARDINAL, CIOC/EIOC/ORG, CVE-2014-2350/CVE_ID, System/CODE_ELEMENT, hardcoded credentials/VULN_TYPE
  - security edges: none
- **v4sm** entities: DCS/ORG, IO/GPE, 2022-04-29/DATE, TELNET/ORG, 18550/CARDINAL, CIOC/EIOC/ORG, CVE-2014-2350/CVE_ID, System/CODE_ELEMENT, hardcoded credentials/VULN_TYPE
  - security edges: ROOT -LOCATED_IN-> System, ROOT -CLASSIFIED_AS-> hardcoded credentials
- **v4** entities: Emerson/ORG, 2022-04-29/DATE, TELNET/ORG, 18550/CARDINAL, -/PRODUCT, CVE-2014-2350/CVE_ID, System/CODE_ELEMENT, hardcoded credentials/VULN_TYPE
  - security edges: ROOT -LOCATED_IN-> System, ROOT -CLASSIFIED_AS-> hardcoded credentials
- **v4dict** entities: Emerson/ORG, 2022-04-29/DATE, TELNET/ORG, 18550/CARDINAL, -/PRODUCT, CVE-2014-2350/CVE_ID, System/CODE_ELEMENT, hardcoded credentials/VULN_TYPE
  - security edges: ROOT -LOCATED_IN-> System, ROOT -CLASSIFIED_AS-> hardcoded credentials

## CVE-2022-30223

> Windows Hyper-V Information Disclosure Vulnerability

**NVD:** *microsoft:windows_10 ; *microsoft:windows_10 1607; *microsoft:windows_10 1809; *microsoft:windows_10 20h2; *microsoft:windows_10 21h1; *microsoft:windows_10 21h2; *microsoft:windows_11 ; *microsoft:windows_7 ; *microsoft:windows_8.1 ; *microsoft:windows_server_2008 r2; *microsoft:windows_server_2012 ; *microsoft:windows_server_2012 r2; *microsoft:windows_server_2016 ; *microsoft:windows_server_2016 20h2; *microsoft:windows_server_2019 ; *microsoft:windows_server_2022  | CWE CWE-668, NVD-CWE-noinfo

- **v3** entities: Windows Hyper-V Information Disclosure Vulnerability/PERSON, Windows/SOFTWARE, Information Disclosure/IMPACT
  - security edges: none
- **v4sm** entities: Windows/SOFTWARE, Information Disclosure/IMPACT
  - security edges: ROOT -AFFECTS-> Windows, ROOT -CAUSES-> Information Disclosure
- **v4** entities: Windows/SOFTWARE, Information Disclosure/IMPACT
  - security edges: ROOT -AFFECTS-> Windows, ROOT -CAUSES-> Information Disclosure
- **v4dict** entities: Windows/SOFTWARE, Information Disclosure/IMPACT
  - security edges: ROOT -AFFECTS-> Windows, ROOT -CAUSES-> Information Disclosure

## CVE-2022-31154

> Sourcegraph is an opensource code search and navigation engine. It is possible for an authenticated Sourcegraph user to edit the Code Monitors owned by any other Sourcegraph user. This includes being able to edit both the trigger and the action of the monitor in question. An attacker is not able to read contents of existing code monitors, only override the data. The issue is fixed in Sourcegraph 3.42. There are no workaround for the issue and patching is highly recommended.

**NVD:** *sourcegraph:sourcegraph  up to (excluding) 3.42.0 | CWE CWE-863

- **v3** entities: Sourcegraph/ORG, Sourcegraph/PRODUCT, 3.42/CARDINAL, 3.42/VERSION, Sourcegraph/SOFTWARE, fixed in Sourcegraph/REMEDIATION, workaround/REMEDIATION
  - security edges: Sourcegraph -HAS_VERSION[mentioned_version]-> 3.42
- **v4sm** entities: Sourcegraph/ORG, Sourcegraph/PRODUCT, 3.42/VERSION, Sourcegraph/SOFTWARE, fixed in Sourcegraph/REMEDIATION, workaround/REMEDIATION
  - security edges: Sourcegraph -HAS_VERSION[mentioned_version]-> 3.42, ROOT -AFFECTS-> Sourcegraph, ROOT -MITIGATED_BY-> fixed in Sourcegraph, ROOT -MITIGATED_BY-> workaround
- **v4** entities: Sourcegraph/ORG, Sourcegraph/PRODUCT, the Code Monitors/PRODUCT, Sourcegraph/PRODUCT, 3.42/VERSION, Sourcegraph/SOFTWARE, fixed in Sourcegraph/REMEDIATION, workaround/REMEDIATION
  - security edges: Sourcegraph -HAS_VERSION[mentioned_version]-> 3.42, ROOT -AFFECTS-> Sourcegraph, ROOT -MITIGATED_BY-> fixed in Sourcegraph, ROOT -MITIGATED_BY-> workaround
- **v4dict** entities: the Code Monitors/PRODUCT, 3.42/VERSION, Sourcegraph/SOFTWARE, Sourcegraph/SOFTWARE, Sourcegraph/SOFTWARE, Sourcegraph/SOFTWARE, fixed in Sourcegraph/REMEDIATION, workaround/REMEDIATION
  - security edges: Sourcegraph -HAS_VERSION[mentioned_version]-> 3.42, ROOT -AFFECTS-> Sourcegraph, ROOT -AFFECTS-> Sourcegraph, ROOT -AFFECTS-> Sourcegraph, ROOT -AFFECTS-> Sourcegraph, ROOT -MITIGATED_BY-> fixed in Sourcegraph, ROOT -MITIGATED_BY-> workaround

## CVE-2022-31553

> The rainsoupah/sleep-learner repository through 2021-02-21 on GitHub allows absolute path traversal because the Flask send_file function is used unsafely.

**NVD:** *sleep_learner_project:sleep_learner  up to (including) 2021-02-21 | CWE CWE-22

- **v3** entities: 2021-02-21/DATE, GitHub/PRODUCT, Flask/ORG, GitHub/SOFTWARE, Flask/SOFTWARE, path traversal/VULN_TYPE
  - security edges: none
- **v4sm** entities: 2021-02-21/DATE, GitHub/SOFTWARE, Flask/SOFTWARE, path traversal/VULN_TYPE
  - security edges: ROOT -AFFECTS-> GitHub, ROOT -AFFECTS-> Flask, ROOT -CLASSIFIED_AS-> path traversal
- **v4** entities: 2021-02-21/DATE, GitHub/SOFTWARE, Flask/SOFTWARE, path traversal/VULN_TYPE
  - security edges: ROOT -AFFECTS-> GitHub, ROOT -AFFECTS-> Flask, ROOT -CLASSIFIED_AS-> path traversal
- **v4dict** entities: 2021-02-21/DATE, GitHub/SOFTWARE, Flask/SOFTWARE, path traversal/VULN_TYPE
  - security edges: ROOT -AFFECTS-> GitHub, ROOT -AFFECTS-> Flask, ROOT -CLASSIFIED_AS-> path traversal

## CVE-2022-32430

> An access control issue in Lin CMS Spring Boot v0.2.1 allows attackers to access the backend information and functions within the application.

**NVD:** *talelin:lin-cms-spring-boot 0.2.1 | CWE CWE-668, NVD-CWE-Other

- **v3** entities: Lin CMS/PERSON, 0.2.1/VERSION, Lin CMS Spring Boot/SOFTWARE
  - security edges: Lin CMS Spring Boot -HAS_VERSION[mentioned_version]-> 0.2.1
- **v4sm** entities: 0.2.1/VERSION, Lin CMS Spring Boot/SOFTWARE
  - security edges: Lin CMS Spring Boot -HAS_VERSION[mentioned_version]-> 0.2.1, ROOT -AFFECTS-> Lin CMS Spring Boot
- **v4** entities: 0.2.1/VERSION, Lin CMS Spring Boot/SOFTWARE
  - security edges: Lin CMS Spring Boot -HAS_VERSION[mentioned_version]-> 0.2.1, ROOT -AFFECTS-> Lin CMS Spring Boot
- **v4dict** entities: 0.2.1/VERSION, Lin CMS Spring Boot/SOFTWARE
  - security edges: Lin CMS Spring Boot -HAS_VERSION[mentioned_version]-> 0.2.1, ROOT -AFFECTS-> Lin CMS Spring Boot

## CVE-2022-32746

> A flaw was found in the Samba AD LDAP server. The AD DC database audit logging module can access LDAP message values freed by a preceding database module, resulting in a use-after-free issue. This issue is only possible when modifying certain privileged attributes, such as userAccountControl.

**NVD:** *samba:samba  from (including) 4.15.0 up to (excluding) 4.15.9; *samba:samba  from (including) 4.16.0 up to (excluding) 4.16.4; *samba:samba  from (including) 4.3.0 up to (excluding) 4.14.14 | CWE CWE-416

- **v3** entities: AD DC/GPE, use-after-free/VULN_TYPE
  - security edges: none
- **v4sm** entities: AD DC/GPE, use-after-free/VULN_TYPE
  - security edges: ROOT -CLASSIFIED_AS-> use-after-free
- **v4** entities: Samba AD/PRODUCT, AD DC/PRODUCT, use-after-free/VULN_TYPE
  - security edges: ROOT -CLASSIFIED_AS-> use-after-free
- **v4dict** entities: Samba AD/PRODUCT, AD DC/PRODUCT, use-after-free/VULN_TYPE
  - security edges: ROOT -CLASSIFIED_AS-> use-after-free

## CVE-2022-32750

> IBM DataPower Gateway 10.0.2.0 through 10.0.4.0, 10.0.1.0 through 10.0.1.8, 10.5.0.0, and 2018.4.1.0 through 2018.4.1.21 is vulnerable to cross-site scripting. This vulnerability allows users to embed arbitrary JavaScript code in the Web UI thus altering the intended functionality potentially leading to credentials disclosure within a trusted session. IBM X-Force ID: 228435.

**NVD:** *ibm:datapower_gateway  from (including) 10.0.1.0 up to (including) 10.0.1.8; *ibm:datapower_gateway  from (including) 10.0.2.0 up to (excluding) 10.5.0.1; *ibm:datapower_gateway  from (including) 2018.4.1.0 up to (including) 2018.4.1.21; *ibm:datapower_gateway 10.5.0.0 | CWE CWE-79

- **v3** entities: IBM/ORG, DataPower Gateway/PRODUCT, 10.0.1.0/CARDINAL, 10.0.1.8/CARDINAL, 10.5.0.0/CARDINAL, 2018.4.1.0/CARDINAL, 2018.4.1.21/CARDINAL, JavaScript/PRODUCT, UI/ORG, IBM/ORG, 228435/DATE, 10.0.2.0/VERSION, 10.0.4.0/VERSION, 10.0.1.0/VERSION, 10.0.1.8/VERSION, 10.5.0.0/VERSION, 2018.4.1.0/VERSION, 2018.4.1.21/VERSION, cross-site scripting/VULN_TYPE
  - security edges: none
- **v4sm** entities: IBM/ORG, DataPower Gateway/SOFTWARE, JavaScript/PRODUCT, UI/ORG, IBM/ORG, 228435/DATE, 10.0.2.0/VERSION, 10.0.4.0/VERSION, 10.0.1.0/VERSION, 10.0.1.8/VERSION, 10.5.0.0/VERSION, 2018.4.1.0/VERSION, 2018.4.1.21/VERSION, cross-site scripting/VULN_TYPE
  - security edges: DataPower Gateway -HAS_VERSION[mentioned_version]-> 10.0.2.0, DataPower Gateway -HAS_VERSION[<=]-> 10.0.4.0, DataPower Gateway -HAS_VERSION[mentioned_version]-> 10.0.1.0, DataPower Gateway -HAS_VERSION[<=]-> 10.0.1.8, DataPower Gateway -HAS_VERSION[mentioned_version]-> 10.5.0.0, DataPower Gateway -HAS_VERSION[mentioned_version]-> 2018.4.1.0, ROOT -AFFECTS-> DataPower Gateway, ROOT -CLASSIFIED_AS-> cross-site scripting
- **v4** entities: IBM/ORG, IBM/ORG, 228435/CARDINAL, 10.0.2.0/VERSION, 10.0.4.0/VERSION, 10.0.1.0/VERSION, 10.0.1.8/VERSION, 10.5.0.0/VERSION, 2018.4.1.0/VERSION, 2018.4.1.21/VERSION, cross-site scripting/VULN_TYPE
  - security edges: ROOT -CLASSIFIED_AS-> cross-site scripting
- **v4dict** entities: IBM/ORG, 228435/CARDINAL, 10.0.2.0/VERSION, 10.0.4.0/VERSION, 10.0.1.0/VERSION, 10.0.1.8/VERSION, 10.5.0.0/VERSION, 2018.4.1.0/VERSION, 2018.4.1.21/VERSION, IBM DataPower Gateway/SOFTWARE, cross-site scripting/VULN_TYPE
  - security edges: IBM DataPower Gateway -HAS_VERSION[mentioned_version]-> 10.0.2.0, IBM DataPower Gateway -HAS_VERSION[<=]-> 10.0.4.0, IBM DataPower Gateway -HAS_VERSION[mentioned_version]-> 10.0.1.0, IBM DataPower Gateway -HAS_VERSION[<=]-> 10.0.1.8, IBM DataPower Gateway -HAS_VERSION[mentioned_version]-> 10.5.0.0, IBM DataPower Gateway -HAS_VERSION[mentioned_version]-> 2018.4.1.0, ROOT -AFFECTS-> IBM DataPower Gateway, ROOT -CLASSIFIED_AS-> cross-site scripting

## CVE-2022-32964

> OMICARD EDM’s API function has insufficient validation for user input. An unauthenticated remote attacker can inject arbitrary SQL commands to access, modify, delete database or disrupt service.

**NVD:** *omicard_edm_project:omicard_edm  from (including) 5.8 up to (including) 6.0 | CWE CWE-89

- **v3** entities: EDM/ORG, API/ORG, SQL/ORG, remote attacker/ATTACK_VECTOR, user input/ATTACK_VECTOR
  - security edges: none
- **v4sm** entities: EDM/ORG, API/ORG, SQL/ORG, remote attacker/ATTACK_VECTOR, user input/ATTACK_VECTOR
  - security edges: ROOT -EXPLOITED_BY-> remote attacker, ROOT -EXPLOITED_BY-> user input
- **v4** entities: OMICARD EDM’s/PRODUCT, remote attacker/ATTACK_VECTOR, user input/ATTACK_VECTOR
  - security edges: ROOT -EXPLOITED_BY-> remote attacker, ROOT -EXPLOITED_BY-> user input
- **v4dict** entities: OMICARD EDM’s/PRODUCT, remote attacker/ATTACK_VECTOR, user input/ATTACK_VECTOR
  - security edges: ROOT -EXPLOITED_BY-> remote attacker, ROOT -EXPLOITED_BY-> user input

## CVE-2022-33717

> A missing input validation before memory read in SEM TA prior to SMR Aug-2022 Release 1 allows local attackers to read out of bound memory.

**NVD:** *google:android 11.0; *google:android 12.0 | CWE CWE-125

- **v3** entities: SMR Aug-2022 Release 1/ORG, local/ATTACK_VECTOR
  - security edges: none
- **v4sm** entities: SMR Aug-2022 Release 1/ORG, local/ATTACK_VECTOR
  - security edges: ROOT -EXPLOITED_BY-> local
- **v4** entities: SMR Aug-2022/LAW, local/ATTACK_VECTOR
  - security edges: ROOT -EXPLOITED_BY-> local
- **v4dict** entities: SMR Aug-2022/LAW, local/ATTACK_VECTOR
  - security edges: ROOT -EXPLOITED_BY-> local

## CVE-2022-34027

> Nginx NJS v0.7.4 was discovered to contain a segmentation violation via njs_value_property at njs_value.c.

**NVD:** *f5:njs 0.7.4 | CWE NVD-CWE-noinfo

- **v3** entities: Nginx/ORG, NJS/ORG, 0.7.4/VERSION, Nginx NJS/SOFTWARE
  - security edges: Nginx NJS -HAS_VERSION[mentioned_version]-> 0.7.4
- **v4sm** entities: 0.7.4/VERSION, Nginx NJS/SOFTWARE
  - security edges: Nginx NJS -HAS_VERSION[mentioned_version]-> 0.7.4, ROOT -AFFECTS-> Nginx NJS
- **v4** entities: 0.7.4/VERSION, Nginx NJS/SOFTWARE
  - security edges: Nginx NJS -HAS_VERSION[mentioned_version]-> 0.7.4, ROOT -AFFECTS-> Nginx NJS
- **v4dict** entities: 0.7.4/VERSION, Nginx NJS/SOFTWARE
  - security edges: Nginx NJS -HAS_VERSION[mentioned_version]-> 0.7.4, ROOT -AFFECTS-> Nginx NJS

## CVE-2022-34577

> A vulnerability in adm.cgi of WAVLINK WN535 G3 M35G3R.V5030.180927 allows attackers to execute arbitrary code via a crafted POST request.

**NVD:** *wavlink:wn535g3_firmware m35g3r.v5030.180927; wavlink:wn535g3  | CWE NVD-CWE-noinfo

- **v3** entities: WAVLINK/GPE, WN535 G3 M35G3R.V5030.180927/PRODUCT, POST/ORG, execute arbitrary code/IMPACT
  - security edges: none
- **v4sm** entities: WAVLINK/GPE, WN535 G3 M35G3R.V5030.180927/PRODUCT, POST/ORG, execute arbitrary code/IMPACT
  - security edges: ROOT -CAUSES-> execute arbitrary code
- **v4** entities: WAVLINK/PRODUCT, WN535 G3/PRODUCT, execute arbitrary code/IMPACT
  - security edges: ROOT -CAUSES-> execute arbitrary code
- **v4dict** entities: WAVLINK/PRODUCT, WN535 G3/PRODUCT, execute arbitrary code/IMPACT
  - security edges: ROOT -CAUSES-> execute arbitrary code

## CVE-2022-35151

> kkFileView v4.1.0 was discovered to contain multiple cross-site scripting (XSS) vulnerabilities via the urls and currentUrl parameters at /controller/OnlinePreviewController.java.

**NVD:** *keking:kkfileview 4.1.0 | CWE CWE-79

- **v3** entities: XSS/GPE, 4.1.0/VERSION, cross-site scripting/VULN_TYPE
  - security edges: none
- **v4sm** entities: XSS/GPE, 4.1.0/VERSION, cross-site scripting/VULN_TYPE
  - security edges: ROOT -CLASSIFIED_AS-> cross-site scripting
- **v4** entities: 4.1.0/VERSION, cross-site scripting/VULN_TYPE
  - security edges: ROOT -CLASSIFIED_AS-> cross-site scripting
- **v4dict** entities: 4.1.0/VERSION, kkFileView/SOFTWARE, cross-site scripting/VULN_TYPE
  - security edges: kkFileView -HAS_VERSION[mentioned_version]-> 4.1.0, ROOT -AFFECTS-> kkFileView, ROOT -CLASSIFIED_AS-> cross-site scripting

## CVE-2022-35505

> A segmentation fault in TripleCross v0.1.0 occurs when sending a control command from the client to the server. This occurs because there is no limit to the length of the output of the executed command.

**NVD:** *triplecross_project:triplecross 0.1.0 | CWE CWE-770

- **v3** entities: TripleCross v0.1.0/ORG, 0.1.0/VERSION, TripleCross/SOFTWARE
  - security edges: TripleCross -HAS_VERSION[mentioned_version]-> 0.1.0
- **v4sm** entities: 0.1.0/VERSION, TripleCross/SOFTWARE
  - security edges: TripleCross -HAS_VERSION[mentioned_version]-> 0.1.0, ROOT -AFFECTS-> TripleCross
- **v4** entities: 0.1.0/VERSION, TripleCross/SOFTWARE
  - security edges: TripleCross -HAS_VERSION[mentioned_version]-> 0.1.0, ROOT -AFFECTS-> TripleCross
- **v4dict** entities: 0.1.0/VERSION, TripleCross/SOFTWARE
  - security edges: TripleCross -HAS_VERSION[mentioned_version]-> 0.1.0, ROOT -AFFECTS-> TripleCross

## CVE-2022-36146

> SWFMill commit 53d7690 was discovered to contain a memory allocation issue via operator new[](unsigned long) at asan_new_delete.cpp.

**NVD:** *swfmill:swfmill  up to (including) 0.3.6 | CWE CWE-770

- **v3** entities: 53d7690/CARDINAL
  - security edges: none
- **v4sm** entities: 53d7690/CARDINAL
  - security edges: none
- **v4** entities: none
  - security edges: none
- **v4dict** entities: none
  - security edges: none

## CVE-2022-36157

> XXL-JOB all versions as of 11 July 2022 are vulnerable to Insecure Permissions resulting in the ability to execute admin function with low Privilege account.

**NVD:** *xuxueli:xxl-job  up to (including) 2.3.1 | CWE CWE-269

- **v3** entities: 11 July 2022/DATE, Insecure Permissions/WORK_OF_ART, Privilege/NORP
  - security edges: none
- **v4sm** entities: 11 July 2022/DATE, Insecure Permissions/WORK_OF_ART, Privilege/NORP
  - security edges: none
- **v4** entities: 11 July 2022/DATE
  - security edges: none
- **v4dict** entities: 11 July 2022/DATE
  - security edges: none

## CVE-2022-36303

> Vesta v1.0.0-5 was discovered to contain a cross-site scripting (XSS) vulnerability via the handle_file_upload function at /web/api/v1/upload/UploadHandler.php.

**NVD:** *vestacp:vesta_control_panel 1.0.0-5 | CWE CWE-79

- **v3** entities: Vesta v1.0.0-5/PERSON, XSS/GPE, 1.0.0-5/VERSION, Vesta/SOFTWARE, cross-site scripting/VULN_TYPE
  - security edges: Vesta -HAS_VERSION[mentioned_version]-> 1.0.0-5
- **v4sm** entities: XSS/GPE, 1.0.0-5/VERSION, Vesta/SOFTWARE, cross-site scripting/VULN_TYPE
  - security edges: Vesta -HAS_VERSION[mentioned_version]-> 1.0.0-5, ROOT -AFFECTS-> Vesta, ROOT -CLASSIFIED_AS-> cross-site scripting
- **v4** entities: 1.0.0-5/VERSION, Vesta/SOFTWARE, cross-site scripting/VULN_TYPE
  - security edges: Vesta -HAS_VERSION[mentioned_version]-> 1.0.0-5, ROOT -AFFECTS-> Vesta, ROOT -CLASSIFIED_AS-> cross-site scripting
- **v4dict** entities: 1.0.0-5/VERSION, Vesta/SOFTWARE, cross-site scripting/VULN_TYPE
  - security edges: Vesta -HAS_VERSION[mentioned_version]-> 1.0.0-5, ROOT -AFFECTS-> Vesta, ROOT -CLASSIFIED_AS-> cross-site scripting

## CVE-2022-36917

> A missing permission check in Jenkins Google Cloud Backup Plugin 0.6 and earlier allows attackers with Overall/Read permission to request a manual backup.

**NVD:** *jenkins:google_cloud_backup  up to (including) 0.6; :jenkins  | CWE CWE-862

- **v3** entities: Jenkins/GPE, Overall/Read/ORG, 0.6/VERSION, Jenkins Google Cloud Backup Plugin/SOFTWARE
  - security edges: Jenkins Google Cloud Backup Plugin -HAS_VERSION[<=]-> 0.6
- **v4sm** entities: Overall/Read/ORG, 0.6/VERSION, Jenkins Google Cloud Backup Plugin/SOFTWARE
  - security edges: Jenkins Google Cloud Backup Plugin -HAS_VERSION[<=]-> 0.6, ROOT -AFFECTS-> Jenkins Google Cloud Backup Plugin
- **v4** entities: 0.6/VERSION, Jenkins Google Cloud Backup Plugin/SOFTWARE
  - security edges: Jenkins Google Cloud Backup Plugin -HAS_VERSION[<=]-> 0.6, ROOT -AFFECTS-> Jenkins Google Cloud Backup Plugin
- **v4dict** entities: 0.6/VERSION, Jenkins Google Cloud Backup Plugin/SOFTWARE
  - security edges: Jenkins Google Cloud Backup Plugin -HAS_VERSION[<=]-> 0.6, ROOT -AFFECTS-> Jenkins Google Cloud Backup Plugin

## CVE-2022-36995

> An issue was discovered in Veritas NetBackup 8.1.x through 8.1.2, 8.2, 8.3.x through 8.3.0.2, 9.x through 9.0.0.1, and 9.1.x through 9.1.0.1 (and related NetBackup products). An attacker with authenticated access to a NetBackup Client could arbitrarily create directories on a NetBackup Primary server.

**NVD:** *veritas:flex_appliance 1.2; *veritas:flex_appliance 1.3; *veritas:flex_appliance 2.0; *veritas:flex_appliance 2.0.1; *veritas:flex_appliance 2.0.2; *veritas:flex_appliance 2.1; *veritas:flex_scale 1.3.1; *veritas:flex_scale 2.1; *veritas:netbackup 8.1.1; *veritas:netbackup 8.1.2; *veritas:netbackup 8.2; *veritas:netbackup 8.3; *veritas:netbackup 8.3.0.1; *veritas:netbackup 8.3.0.2; *veritas:netbackup 9.0; *veritas:netbackup 9.0.0.1; *veritas:netbackup 9.1; *veritas:netbackup 9.1.0.1; *veritas:netbackup_appliance 3.1.1; *veritas:netbackup_appliance 3.1.2; *veritas:netbackup_appliance 3.2; *ver | CWE NVD-CWE-noinfo

- **v3** entities: Veritas/GPE, NetBackup/ORG, 8.2/CARDINAL, 8.3.0.2/CARDINAL, 9.x/CARDINAL, 9.0.0.1/CARDINAL, 9.1.x/CARDINAL, 9.1.0.1/CARDINAL, NetBackup/ORG, NetBackup Client/ORG, NetBackup Primary/ORG, 8.1.x/VERSION, 8.1.2/VERSION, 8.2/VERSION, 8.3.x/VERSION, 8.3.0.2/VERSION, 9.x/VERSION, 9.0.0.1/VERSION, 9.1.x/VERSION, 9.1.0.1/VERSION
  - security edges: none
- **v4sm** entities: Veritas/GPE, NetBackup/SOFTWARE, NetBackup/ORG, NetBackup Client/ORG, NetBackup Primary/ORG, 8.1.x/VERSION, 8.1.2/VERSION, 8.2/VERSION, 8.3.x/VERSION, 8.3.0.2/VERSION, 9.x/VERSION, 9.0.0.1/VERSION, 9.1.x/VERSION, 9.1.0.1/VERSION
  - security edges: NetBackup -HAS_VERSION[mentioned_version]-> 8.1.x, NetBackup -HAS_VERSION[<=]-> 8.1.2, NetBackup -HAS_VERSION[mentioned_version]-> 8.2, NetBackup -HAS_VERSION[mentioned_version]-> 8.3.x, NetBackup -HAS_VERSION[<=]-> 8.3.0.2, NetBackup -HAS_VERSION[mentioned_version]-> 9.x, NetBackup -HAS_VERSION[<=]-> 9.0.0.1, NetBackup -HAS_VERSION[mentioned_version]-> 9.1.x, ROOT -AFFECTS-> NetBackup
- **v4** entities: NetBackup/PRODUCT, a NetBackup Client/PRODUCT, NetBackup Primary/PRODUCT, 8.1.x/VERSION, 8.1.2/VERSION, 8.2/VERSION, 8.3.x/VERSION, 8.3.0.2/VERSION, 9.x/VERSION, 9.0.0.1/VERSION, 9.1.x/VERSION, 9.1.0.1/VERSION
  - security edges: none
- **v4dict** entities: 8.1.x/VERSION, 8.1.2/VERSION, 8.2/VERSION, 8.3.x/VERSION, 8.3.0.2/VERSION, 9.x/VERSION, 9.0.0.1/VERSION, 9.1.x/VERSION, 9.1.0.1/VERSION, Veritas NetBackup/SOFTWARE, NetBackup/SOFTWARE, NetBackup/SOFTWARE, NetBackup/SOFTWARE
  - security edges: Veritas NetBackup -HAS_VERSION[mentioned_version]-> 8.1.x, Veritas NetBackup -HAS_VERSION[<=]-> 8.1.2, Veritas NetBackup -HAS_VERSION[mentioned_version]-> 8.2, Veritas NetBackup -HAS_VERSION[mentioned_version]-> 8.3.x, Veritas NetBackup -HAS_VERSION[<=]-> 8.3.0.2, Veritas NetBackup -HAS_VERSION[mentioned_version]-> 9.x, Veritas NetBackup -HAS_VERSION[<=]-> 9.0.0.1, Veritas NetBackup -HAS_VERSION[mentioned_version]-> 9.1.x, ROOT -AFFECTS-> Veritas NetBackup, ROOT -AFFECTS-> NetBackup, ROOT -AFFECTS-> NetBackup, ROOT -AFFECTS-> NetBackup

## CVE-2022-37396

> In JetBrains Rider before 2022.2 Trust and Open Project dialog could be bypassed, leading to local code execution

**NVD:** *jetbrains:rider  up to (excluding) 2022.2 | CWE NVD-CWE-noinfo

- **v3** entities: JetBrains Rider/ORG, 2022.2/CARDINAL, 2022.2/VERSION, In JetBrains Rider/SOFTWARE, code execution/IMPACT, local/ATTACK_VECTOR
  - security edges: In JetBrains Rider -HAS_VERSION[<]-> 2022.2
- **v4sm** entities: 2022.2/VERSION, In JetBrains Rider/SOFTWARE, code execution/IMPACT, local/ATTACK_VECTOR
  - security edges: In JetBrains Rider -HAS_VERSION[<]-> 2022.2, ROOT -AFFECTS-> In JetBrains Rider, ROOT -CAUSES-> code execution, ROOT -EXPLOITED_BY-> local
- **v4** entities: 2022.2/VERSION, In JetBrains Rider/SOFTWARE, code execution/IMPACT, local/ATTACK_VECTOR
  - security edges: In JetBrains Rider -HAS_VERSION[<]-> 2022.2, ROOT -AFFECTS-> In JetBrains Rider, ROOT -CAUSES-> code execution, ROOT -EXPLOITED_BY-> local
- **v4dict** entities: 2022.2/VERSION, In JetBrains Rider/SOFTWARE, code execution/IMPACT, local/ATTACK_VECTOR
  - security edges: In JetBrains Rider -HAS_VERSION[<]-> 2022.2, ROOT -AFFECTS-> In JetBrains Rider, ROOT -CAUSES-> code execution, ROOT -EXPLOITED_BY-> local
