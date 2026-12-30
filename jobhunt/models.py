"""The data shapes the agents pass to each other."""

from typing import Literal

from pydantic import BaseModel, Field


# ---- Matcher ----
class Requirement(BaseModel):
    requirement: str = Field(description="One requirement from the job post, in a few words")
    skill: str = Field(description="Just the skill or qualification name, e.g. 'Kubernetes'")
    must_have: bool
    status: Literal["met", "partial", "missing"]
    evidence: str = Field(description="Exact quote copied from the resume, or empty if missing")
    reason: str = Field(description="One short, plain sentence")


class MatchDraft(BaseModel):
    """What Gemini returns. It has no score: code works that out."""

    job_title: str = Field(description="Copied exactly from the job post, or empty")
    company: str = Field(description="Copied exactly from the job post, or empty")
    requirements: list[Requirement]


class MatchReport(MatchDraft):
    score: int
    notes: list[str] = []

    @property
    def missing_skills(self) -> list[str]:
        return [r.skill for r in self.requirements if r.status == "missing" and r.skill.strip()]


# ---- Researcher ----
class Warning_(BaseModel):
    sign: str = Field(description="The warning sign in one short, plain sentence")
    quote: str = Field(description="Exact quote copied from the job post that shows it")


class ResearchDraft(BaseModel):
    summary: str = Field(description="2-4 plain sentences about the company")
    warnings: list[Warning_]


class WarningSign(BaseModel):
    sign: str
    quote: str
    severity: Literal["high", "medium"]
    found_by: Literal["rule", "gemini"]


class ResearchReport(BaseModel):
    company: str
    summary: str
    warnings: list[WarningSign]
    risk: Literal["high", "medium", "low"]
    sources: list[tuple[str, str]] = []  # (title, link)
    queries: list[str] = []
    notes: list[str] = []


# ---- Writer ----
class Line(BaseModel):
    text: str
    evidence: list[str] = Field(description="Exact quotes copied from the resume that prove the text")


class Entry(BaseModel):
    header: Line = Field(description="Job title, employer and dates, as in the resume")
    bullets: list[Line]


class TailoredResume(BaseModel):
    summary: list[Line]
    skills: list[Line] = Field(description="One skill per line, worded exactly as in the resume")
    experience: list[Entry]
    education: list[Line]
    other: list[Line] = Field(description="Projects, certificates etc. that the resume contains")


class MailLine(BaseModel):
    text: str = Field(description="One sentence")
    kind: Literal["about_me", "about_job", "courtesy"]
    evidence: list[str] = Field(
        description="Exact quotes: from the resume for about_me, from the job post for about_job, "
        "empty for courtesy"
    )


class ColdMail(BaseModel):
    subject: str
    lines: list[MailLine]


class Draft(BaseModel):
    resume: TailoredResume
    mail: ColdMail


# ---- Checker ----
class Verdict(BaseModel):
    id: str
    supported: bool
    reason: str


class Verdicts(BaseModel):
    verdicts: list[Verdict]


class Problem(BaseModel):
    where: Literal["resume", "mail"]
    text: str
    reason: str
    found_by: Literal["rule", "gemini"]


class CheckReport(BaseModel):
    problems: list[Problem]
    lines_checked: int

    def passed(self, where: str) -> bool:
        return self.lines_checked > 0 and not any(p.where == where for p in self.problems)
