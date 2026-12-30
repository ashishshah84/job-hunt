"""Checker: rejects any claim that is not in the real resume.

Layer 1 is plain code. Layer 2 is a separate Gemini call that judges meaning. A line must pass both.
"""

import re
from dataclasses import dataclass

from ..llm import LLM
from ..models import CheckReport, Draft, MatchReport, Problem, Verdicts
from ..safety import UNTRUSTED_RULE, clean, fence, is_quote, normal, quote_position

SYSTEM = f"""You are a strict fact checker. The RESUME is the only truth about the candidate.
Judge every numbered line of the DRAFT and return one verdict for each id.
supported=false if the line says or hints anything about the candidate that the resume does not
clearly state. This includes: a stronger role, a wider scope, more experience, a cause or result that
is not stated, facts from two jobs mixed together, or a bullet under the wrong job.
supported=true for faithful rewording, for polite phrases, for interest in the job, and for
statements purely about the employer or the job.
When unsure, use supported=false. Give a short, plain reason.
{UNTRUSTED_RULE}"""

# Words that make a claim bigger. Each is allowed only if the proof contains it too.
_INFLATED = set(
    "led lead leader leading managed manager managing headed directed oversaw supervised mentored "
    "architected spearheaded pioneered founded senior principal chief expert expertise advanced "
    "extensive proven certified certification award awarded winning fluent master mastery "
    "world-class seasoned specialist phd mba".split()
)
_NUMBER_WORDS = {
    w: str(n) for n, w in enumerate(
        "two three four five six seven eight nine ten eleven twelve".split(), start=2)
} | {"fifteen": "15", "twenty": "20", "thirty": "30", "fifty": "50", "hundred": "100",
     "thousand": "1000", "million": "1000000", "dozen": "12", "decade": "10", "double": "2",
     "doubled": "2", "twice": "2", "tripled": "3", "half": "50%", "halved": "50%"}
_PLAIN_CAPITALS = set("i application applying role position dear hello hi thank thanks regards re".split())
_FIRST_PERSON = re.compile(r"\b(i|me|my|mine|myself|we|our)\b", re.IGNORECASE)
_WORD = re.compile(r"[^\W_][\w+#./&'-]*")


@dataclass
class Item:
    id: str
    where: str  # "resume" or "mail"
    kind: str  # header, skill, education, fact, about_job, courtesy
    text: str
    evidence: list[str]
    context: str = ""


def items(draft: Draft) -> list[Item]:
    r, found = draft.resume, []

    def add(where, kind, text, evidence, context=""):
        found.append(Item(f"L{len(found) + 1}", where, kind, text, evidence, context))

    for x in r.summary:
        add("resume", "fact", x.text, x.evidence, "summary")
    for x in r.skills:
        add("resume", "skill", x.text, x.evidence, "skill")
    for e in r.experience:
        add("resume", "header", e.header.text, e.header.evidence, "job header")
        for b in e.bullets:
            add("resume", "fact", b.text, b.evidence, f"under job: {e.header.text}")
    for x in r.education:
        add("resume", "education", x.text, x.evidence, "education")
    for x in r.other:
        add("resume", "fact", x.text, x.evidence, "other")
    add("mail", "courtesy", draft.mail.subject, [], "mail subject")
    for x in draft.mail.lines:
        kind = "fact" if x.kind == "about_me" else x.kind
        add("mail", kind, x.text, x.evidence, "mail")
    return found


def _words(text: str) -> list[str]:
    return [re.sub(r"'s$", "", w.rstrip(".'-/")) for w in _WORD.findall(clean(text).replace("\u2019", "'"))]


def _numbers(text: str) -> set[str]:
    text = re.sub(r"(?<=\d),(?=\d{3})", "", normal(text))
    text = re.sub(r"(?<=\d)\s*(percent|per cent)\b", "%", text)
    digits = set(re.findall(r"\d+(?:\.\d+)?\s?(?:%|\+|k\b|m\b|x\b)?", text))
    spelled = {_NUMBER_WORDS[w] for w in re.findall(r"[a-z]+", text) if w in _NUMBER_WORDS}
    return {d.replace(" ", "") for d in digits} | spelled


def _names(text: str) -> set[str]:
    """Words that look like names: capitals inside a sentence, or any capital after the first letter."""
    found = set()
    for sentence in re.split(r"(?<=[.!?:])\s+", clean(text)):
        for i, w in enumerate(_words(sentence)):
            inner_capital = any(c.isupper() for c in w[1:])
            if (inner_capital or (i > 0 and w[0].isupper())) and w.lower() not in _PLAIN_CAPITALS:
                if not w.lower().startswith("i'"):
                    found.add(w.lower())
    return found


def _drop(text: str, phrases: list[str]) -> str:
    for p in phrases:
        if p:
            text = re.sub(rf"(?<!\w){re.escape(p)}(?!\w)", " ", text, flags=re.IGNORECASE)
    return text


def _extras(text: str, proof: str) -> str | None:
    """The first thing in the text that its proof does not contain."""
    have = {w.lower() for w in _words(proof)}
    if extra := _numbers(text) - _numbers(proof):
        return f"The number {sorted(extra)[0]} is not in the proof."
    if extra := {n for n in _names(text) if n not in have}:
        return f"'{sorted(extra)[0]}' is not in the proof."
    if extra := ({w.lower() for w in _words(text)} & _INFLATED) - have:
        return f"'{sorted(extra)[0]}' makes the claim bigger than the proof."
    return None


def _false_link(text: str, match: MatchReport) -> bool:
    """'I worked at <this company>' or 'I am a <this job title>'."""
    company, title = re.escape(match.company), re.escape(match.job_title)
    return bool(
        (company and re.search(
            rf"\b(work(ed|ing)?|employed|intern(ed)?|experience)\s+(at|for|with)\s+{company}(?!\w)",
            text, re.IGNORECASE))
        or (title and re.search(
            rf"\b(as|am|was|been|i'm)\s+(an?\s+)?([\w-]+\s+)?{title}(?!\w)", text, re.IGNORECASE))
    )


def check_line(item: Item, resume: str, post: str, match: MatchReport) -> str | None:
    """Why this line must be rejected, or None."""
    text = item.text
    if not text.strip():
        return "The line is empty."
    if item.kind in ("skill", "header", "education"):
        if not is_quote(text, resume):
            return f"This {item.kind} is not word for word in your resume."
        if item.kind == "header":
            starts = [normal(re.sub(r"^\W+", "", line)) for line in resume.splitlines()]
            if not any(s and (s.startswith(normal(text)) or normal(text).startswith(s)) for s in starts):
                return "This header leaves out the start of the line in your resume."
        return None

    if item.kind == "about_job":
        if _FIRST_PERSON.search(text):
            return "A line about the job must not make statements about you."
        if not item.evidence or not all(is_quote(q, post) for q in item.evidence):
            return "Its proof is not in the job post."
        return _extras(_drop(text, [match.company, match.job_title]), " ".join(item.evidence))

    missing = [s for s in match.missing_skills if not is_quote(s, resume)]
    for skill in missing:
        if is_quote(skill, text):
            return f"It mentions '{skill}', which is not in your resume."
    if item.kind == "fact":
        if not item.evidence or not all(is_quote(q, resume) for q in item.evidence):
            return "Its proof is not in your resume."
        proof = " ".join(item.evidence)
    else:
        proof = ""
    if item.where == "mail":
        if _false_link(text, match) and not is_quote(match.job_title, proof):
            return "It suggests you already hold this job or worked at this company."
        if item.kind == "courtesy":
            text = _drop(text, [match.company, match.job_title])
        elif is_quote(match.company, text) and not is_quote(match.company, proof):
            return "A fact about you must not name the hiring company, which is not in the proof."
    return _extras(text, proof)


def check_placement(draft: Draft, resume: str) -> list[Problem]:
    """A bullet's proof must come from the job it is listed under."""
    source = normal(resume)
    starts = {i: quote_position(e.header.text, resume) for i, e in enumerate(draft.resume.experience)}
    problems = []
    for i, entry in enumerate(draft.resume.experience):
        if starts[i] < 0:
            continue  # the header itself is already rejected
        end = min((p for p in starts.values() if p > starts[i]), default=len(source))
        section = source[starts[i]:end]
        for b in entry.bullets:
            if not all(is_quote(q, section) for q in b.evidence):
                problems.append(Problem(where="resume", text=b.text, found_by="rule",
                                        reason=f"Its proof is not under '{entry.header.text}'."))
    return problems


def run(llm: LLM, resume_text: str, post: str, match: MatchReport, draft: Draft) -> CheckReport:
    lines = items(draft)
    problems: list[Problem] = []
    for item in lines:
        if reason := check_line(item, resume_text, post, match):
            problems.append(Problem(where=item.where, text=item.text, reason=reason, found_by="rule"))
    problems += check_placement(draft, resume_text)

    listed = "\n".join(f"{x.id} ({x.context}): {' '.join(x.text.split())}" for x in lines)
    answer = llm.ask(SYSTEM, f"{fence('RESUME', resume_text)}\n\n{fence('DRAFT', listed)}", Verdicts)
    for item in lines:
        mine = [v for v in answer.verdicts if v.id.strip() == item.id]
        bad = [v for v in mine if not v.supported]
        if not mine or bad:
            reason = bad[0].reason if bad else "The reviewer gave no verdict, so it is not trusted."
            problems.append(Problem(where=item.where, text=item.text, reason=reason, found_by="gemini"))
    return CheckReport(problems=problems, lines_checked=len(lines))
