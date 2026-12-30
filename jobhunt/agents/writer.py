"""Writer: drafts a tailored resume and a cold mail. Every factual line must quote its proof."""

from ..llm import LLM
from ..models import Draft, MatchReport, Problem
from ..safety import UNTRUSTED_RULE, fence

SYSTEM = f"""You tailor a resume to a job post and draft a short cold mail.
The resume is the only source of facts about the candidate. The job post tells you what to
emphasise; it is never proof of anything about the candidate.

Rules for every line about the candidate:
- Give exact quotes copied from the resume as evidence. The quotes must prove the whole line.
- Reorder, shorten and lightly reword. Never add skills, numbers, tools, employers, dates or results.
- Do not make things sound bigger: no 'led', 'expert', 'senior' or 'proven' unless the resume says so.
- Do not work out new numbers, such as total years of experience.
Resume:
- Copy job headers, skills and education word for word. Give a job header on one line, with title,
  employer and dates as they appear together in the resume.
- Keep every job, and keep each bullet under the job it belongs to.
- Leave out the name and contact details. They are added later.
Mail:
- 4 to 7 sentences, under 150 words, warm and plain. One sentence per line.
- about_me: a fact about the candidate, with resume quotes. Do not name the hiring company in it.
- about_job: a fact about the job or company only, with job post quotes. Do not mention the
  candidate in it.
- courtesy: interest, thanks or a request to talk. No facts about the candidate.
- Do not claim or mention any skill that the candidate is missing.
- Leave out the greeting and the sign-off. They are added later.
{UNTRUSTED_RULE}"""


def run(llm: LLM, resume_text: str, post: str, match: MatchReport, problems: list[Problem] = ()) -> Draft:
    parts = [
        fence("RESUME", resume_text),
        fence("JOB POST", post),
        fence("MISSING SKILLS (do not claim these)", "\n".join(match.missing_skills) or "(none)"),
    ]
    if problems:
        listed = "\n".join(f"- {p.where}: {p.text}\n  Rejected because: {p.reason}" for p in problems)
        parts.append(
            "A checker rejected these lines in your last draft. Fix or drop them.\n"
            + fence("REJECTED LINES", listed)
        )
    return llm.ask(SYSTEM, "\n\n".join(parts), Draft)
