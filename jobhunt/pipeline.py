"""Runs the agents in order. The screen asks for approval between the two steps."""

from dataclasses import dataclass

from .agents import checker, matcher, researcher, writer
from .llm import LLM
from .models import CheckReport, Draft, MatchReport, ResearchReport
from .resume import Resume
from .safety import MAX_POST_CHARS, clean

MAX_DRAFTS = 3


class PostError(ValueError):
    """The job post cannot be used. The message is safe to show."""


@dataclass
class Analysis:
    resume: Resume
    post: str
    match: MatchReport
    research: ResearchReport


@dataclass
class Written:
    draft: Draft
    check: CheckReport
    attempts: int


def prepare_post(raw: str) -> str:
    post = clean(raw).strip()
    if len(post) < 50:
        raise PostError("Paste the full job post first.")
    if len(post) > MAX_POST_CHARS:
        raise PostError(f"The job post is too long (limit: {MAX_POST_CHARS:,} characters).")
    return post


def analyse(llm: LLM, resume: Resume, raw_post: str) -> Analysis:
    post = prepare_post(raw_post)
    match = matcher.run(llm, resume.text, post)
    research = researcher.run(llm, post, match.company)
    return Analysis(resume, post, match, research)


def write(llm: LLM, a: Analysis) -> Written:
    """Draft, check and redraft. The last check always belongs to the returned draft."""
    problems = []
    for attempt in range(1, MAX_DRAFTS + 1):
        draft = writer.run(llm, a.resume.text, a.post, a.match, problems)
        check = checker.run(llm, a.resume.text, a.post, a.match, draft)
        if not check.problems:
            break
        problems = check.problems
    return Written(draft, check, attempt)
