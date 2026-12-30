"""Matcher: how well does the resume fit the job post?

Gemini lists the requirements and quotes proof. Code checks each quote and does the score.
"""

from ..llm import LLM
from ..models import MatchDraft, MatchReport, Requirement
from ..safety import UNTRUSTED_RULE, fence, is_quote

SYSTEM = f"""You compare a resume with a job post.
List each separate requirement in the job post (at most 15). For each one, say whether the resume
meets it, partly meets it or is missing it. Be strict: similar is 'partial', not 'met'.
For met or partial, copy one exact, unbroken quote from the resume as evidence.
Take evidence from the resume only, never from the job post.
{UNTRUSTED_RULE}"""

_POINTS = {"met": 1.0, "partial": 0.5, "missing": 0.0}


def score(requirements: list[Requirement]) -> int:
    """0-100. A must-have counts three times as much as a nice-to-have."""
    weights = [3 if r.must_have else 1 for r in requirements]
    if not weights:
        return 0
    earned = sum(w * _POINTS[r.status] for w, r in zip(weights, requirements))
    return round(100 * earned / sum(weights))


def run(llm: LLM, resume_text: str, post: str) -> MatchReport:
    draft = llm.ask(SYSTEM, f"{fence('RESUME', resume_text)}\n\n{fence('JOB POST', post)}", MatchDraft)
    notes = []
    checked = []
    for r in draft.requirements:
        if r.status != "missing" and not is_quote(r.evidence, resume_text):
            notes.append(f"'{r.requirement}' was marked {r.status}, but its proof is not in your resume.")
            r = r.model_copy(
                update={"status": "missing", "evidence": "", "reason": "No proof found in your resume."}
            )
        checked.append(r)
    if not checked:
        notes.append("No clear requirements were found in the job post, so the score is 0.")

    def from_post(value: str) -> str:
        value = value.strip()
        return value if len(value) <= 80 and is_quote(value, post) else ""

    return MatchReport(
        job_title=from_post(draft.job_title),
        company=from_post(draft.company),
        requirements=checked,
        score=score(checked),
        notes=notes,
    )
