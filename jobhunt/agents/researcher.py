"""Researcher: who is this company, and does the job look fake?

Fixed rules look for well-known scam signs. Gemini adds a summary and any further signs.
This agent never gets the resume.
"""

import re

from ..llm import LLM, LLMError, SearchResult
from ..models import ResearchDraft, ResearchReport, WarningSign
from ..safety import UNTRUSTED_RULE, fence, find_injections, is_quote

SEARCH_SYSTEM = f"""Find public facts about one company: what it does, where it is, its size, its website
and any reports of job scams using its name. Say so plainly if you find little, or if several
companies share the name. Do not guess.
{UNTRUSTED_RULE}"""

SUMMARY_SYSTEM = f"""You help a job seeker judge an employer.
Write a 2-4 sentence company summary. Use the web findings where there are any. If a fact comes only
from the job post, say 'the post says'. If little is known, say that. Do not guess.
Then list signs in the job post that it may be fake, each with an exact quote from the post.
List only real warning signs. An empty list is fine.
{UNTRUSTED_RULE}"""

_NEGATED = re.compile(r"\b(no|not|never|without|don't|won't|zero)\b[^.!?\n]{0,30}$", re.IGNORECASE)

# (pattern, plain explanation, severity, whether "no ..." in front cancels it)
_RULES = [
    (r"\b(registration|processing|application|training|onboarding|refundable|security)\s+"
     r"(\w+\s+)?(fee|deposit|payment)\b|\bpay\b[^.\n]{0,30}\b(training|equipment|laptop|kit)\b",
     "Asks you to pay money", "high", True),
    (r"\bbank (account|details|information)\b|\b(credit|debit) card\b|\b(ssn|social security number|"
     r"aadhaar|passport (number|copy|scan)|otp)\b",
     "Asks for bank or identity details before you are hired", "high", True),
    (r"\b(gift cards?|cash (a |the )?che(ck|que)s?|deposit (a |the )?che(ck|que)s?|money transfers?|"
     r"forward (packages|parcels|payments))\b",
     "Mentions cheques, gift cards or moving money, which are common scam tools", "high", True),
    (r"\b(telegram|whatsapp)\b", "Uses a chat app for hiring", "medium", True),
    (r"[\w.+-]+@(gmail|yahoo|outlook|hotmail|proton|protonmail|rediffmail|aol|icloud)\.\w+",
     "Uses a free email address instead of a company one", "medium", False),
    (r"\b(no|without( an?)?) interview\b|\b(instant|immediate) (offer|joining letter)\b|"
     r"\bguaranteed job\b", "Offers a job without a normal interview", "medium", False),
    (r"\b(earn|make)\b[^.\n]{0,20}[$\u00a3\u20ac\u20b9]\s?\d[\d,.]*k?\b[^.\n]{0,15}\b(day|daily|hour|week|weekly)\b",
     "Promises high, quick earnings", "medium", False),
    (r"\b(urgent(ly)? hiring|limited (seats|slots)|act (now|fast)|apply immediately)\b",
     "Pushes you to hurry", "medium", False),
]


def rule_warnings(post: str) -> list[WarningSign]:
    found = []
    for pattern, sign, severity, can_negate in _RULES:
        for m in re.finditer(pattern, post, re.IGNORECASE):
            if can_negate and _NEGATED.search(post[: m.start()]):
                continue
            found.append(WarningSign(sign=sign, quote=m.group(), severity=severity, found_by="rule"))
            break
    injections = find_injections(post)
    if injections:
        found.append(WarningSign(sign="Contains text that tries to give orders to AI tools",
                                 quote=injections[0][:200], severity="high", found_by="rule"))
    return found


def risk_level(warnings: list[WarningSign]) -> str:
    if any(w.severity == "high" for w in warnings):
        return "high"
    return "medium" if warnings else "low"


def run(llm: LLM, post: str, company: str) -> ResearchReport:
    notes = []
    found = SearchResult("")
    if company:
        try:
            # Only the company name goes to web search, not the post.
            found = llm.search(SEARCH_SYSTEM, fence("COMPANY NAME", company))
        except LLMError as e:
            notes.append(f"Web search did not work: {e}")
        if not found.sources:
            notes.append("No web sources were found, so treat the summary as unconfirmed.")
    else:
        notes.append("The post does not clearly name a company, so nothing was looked up.")

    findings = found.text if found.sources else "(none)"
    draft = llm.ask(
        SUMMARY_SYSTEM, f"{fence('JOB POST', post)}\n\n{fence('WEB FINDINGS', findings)}", ResearchDraft
    )
    warnings = rule_warnings(post)
    for w in draft.warnings:
        already = any(is_quote(old.quote, w.quote) for old in warnings)
        if is_quote(w.quote, post) and not already:
            warnings.append(
                WarningSign(sign=w.sign, quote=w.quote, severity="medium", found_by="gemini")
            )
    return ResearchReport(
        company=company, summary=draft.summary, warnings=warnings, risk=risk_level(warnings),
        sources=found.sources, queries=found.queries, notes=notes,
    )
