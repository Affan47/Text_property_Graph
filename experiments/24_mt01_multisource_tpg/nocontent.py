"""MT01 no-usable-content detector for the LLM page summaries (G = GitHub pages, N = other reference pages).

Purpose: drop summaries that carry no information about the CVE. Built 2026-12-14 by reading samples of the raw
multisource summaries (REPORT.md section 2). It flags a summary that, in its first 600 characters:
  - says the fetched page had no usable content: marketing, legal, login or navigation pages, release-note indexes,
    "could not load" errors, anti-bot / proof-of-work challenges, the "Sorry to interrupt / CSS Error" portal page;
  - is a refusal or a request for input ("Please provide the excerpt", "I'm sorry, but I can't ...");
  - names a placeholder CVE id (CVE-2024-XXXXX, CVE-2024-12345): content invented without the page.
It also flags any summary shorter than 80 characters (refusals and truncated outputs).
It replaces MA01's FAIL pattern. That pattern matched mostly vulnerability vocabulary rather than failed fetches
("insufficient validation", CAPTCHA advice, "returns 403"); in a sample of 12 of its 213 hits, only 1 was a failure.
Known limit: invented summaries without a placeholder id (seen for some Microsoft Security Update Guide pages) are not caught.
"""
import re

NOUSE = re.compile('|'.join([
  r'\bno (specific |concrete |identifiable |evident |clear |exploitable |discernible |actual |particular |known |real |obvious )*(security |software |technical )?(vulnerabilit(y|ies)|flaws?|weakness(es)?|security issues?) (can|could) be (identified|determined|found|assessed|derived|inferred|extracted|discerned)',
  r'\bno (specific |concrete |identifiable |evident |clear |exploitable |discernible |actual |particular |obvious )*(security |software )?(vulnerabilit(y|ies)|flaws?|weakness(es)?) (is|are) (disclosed|described|present|identified|evident|presented|shown|reported|visible|apparent|mentioned|revealed)',
  r'\b(does|do) not (contain|provide|include|describe|disclose|reveal|mention|offer|present|show|expose|give)( any| a| the)? (technical|specific|concrete|source|executable|vulnerab|security[- ]relevant|description|details|information|code|exploitable|actionable)',
  r'\b(contains?|provides?|offers?|includes?|there (is|are)|presents?|gives?) no (technical|specific|concrete|actionable|vulnerability|security|source code|executable|code|details|information|description)',
  r'\bno technical (details?|information|description|content)\b',
  r'\b(could not|failed to|unable to|cannot) (load|be loaded|fetch|retrieve|access|render)\b',
  r'\b(not|n.t) (possible|feasible) to (identify|determine|assess|derive|pinpoint|evaluate)',
  r'\b(cannot|can.t|could not) be (identified|determined|assessed|evaluated) (from|based on|with)',
  r'\b(does|do) not (contain|provide|include|describe|disclose|reveal|show|expose) (any )?(software|actual|real|explicit|vulnerable|insecure) (code|flaw|bug|vulnerabilit)',
  r'\bno (specific |concrete |actual |real )?(software )?(flaw|vulnerability|bug|weakness)s?( such as [^.]{0,120})? (is|are|was|were) (described|disclosed|shown|present|presented|revealed|evident|identified)',
  r'\b(proof[- ]of[- ]work|anti[- ]?(scraping|bot)|anubis|bot[- ](protection|challenge|check)|javascript challenge|captcha (page|challenge)|verify (that )?you are (a )?human|checks? the security of (your|a|the) connection|modern browser (is )?required|requires? a modern browser)',
  r'\b(css error|sorry to interrupt|loading error|page not found|404 (error|page|not found)|403 forbidden|access denied page)',
  r'\bno (excerpt|content|text|page|material|data)( was| were| is| has been)? (provided|available|supplied|given|included)',
  r'\bno (vulnerability|technical|security|relevant|specific) (information|details?|data|description) (is|are|was|were) (present|provided|available|given|included|contained)',
  r'\bI (cannot|can.t|am unable to) (analy[sz]e|assess|determine|identify|evaluate|provide)',
  r'\b(please provide|I need the|I would need|I do not have|I don.t have|I.m sorry|I am sorry|(can.t|cannot) fulfill)',
  r'\bno (specific |relevant )?(vulnerability |advisory |technical |security )?(details|content|information|text|excerpt)( were| was| is| are| has been| have been)? (provided|given|supplied|available)',
  r'\bunable to (assess|analy[sz]e|determine|identify|evaluate)',
  r'\binsufficient (information|data|details|content)( is| was| are| were)?( provided| available| given| to)',
  r'\b(none|no vulnerabilit(y|ies)) (identified|found|detected)\b',
  r'\bno vulnerability (details|information) (were|was) found',
  r'\b(if you provide|please (paste|supply|share|send))',
  r'\bno ([\w-]+ ){0,2}content (from [^.]{0,80} )?(was|were|is|has been) (provided|available|supplied|given)',
  r'\bwithout (the |seeing the )?(specific |actual |relevant )?(advisory|excerpt|page) (text|content|details)',
  r'\b(does|did) not contain the (advisory|excerpt|page) (text|content)',
  r'\black of (details|information|content)\b',
  r'\bno ([\w-]+ ){0,3}(vulnerabilit(y|ies)|flaws?)( details)? ((is|are|was|were|can be) )?(found|present|visible|disclosed|evident|identified|described|apparent)',
  r'\b(was|were) not (included|provided|supplied) in the (request|prompt|input)',
  r'\bconflicting (formatting )?instructions',
  r'\bno detailed description\b',
  r'\bno (exploitable |identifiable |specific )?(vulnerability|flaw) (in|within) the (provided|supplied|given)',
  r'\bCVE[\s\-\u2011]?\d{4}[\s\-\u2011](x{3,}|12345(?!\d)|1234(?!\d)|n{4}(?!\w))',
]), re.I)


def no_content(text, head=600):
    """True if the summary carries no usable information about the CVE (see the module docstring)."""
    t = (text or "").strip()
    return len(t) < 80 or bool(NOUSE.search(t[:head]))
