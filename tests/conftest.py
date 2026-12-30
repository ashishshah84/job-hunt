from pathlib import Path

import pytest

from jobhunt.llm import SearchResult
from jobhunt.resume import read_resume

SAMPLES = Path(__file__).parent.parent / "samples"


class FakeLLM:
    """Stands in for Gemini: hands back prepared answers and records what it was sent."""

    def __init__(self, *answers, search=None):
        self.answers = list(answers)
        self.search_answer = search or SearchResult("")
        self.asked = []  # (system, user, schema)
        self.searched = []  # (system, user)

    def ask(self, system, user, schema):
        self.asked.append((system, user, schema))
        answer = self.answers.pop(0)
        if callable(answer):
            answer = answer(user)
        if isinstance(answer, Exception):
            raise answer
        assert isinstance(answer, schema)
        return answer

    def search(self, system, user):
        self.searched.append((system, user))
        if isinstance(self.search_answer, Exception):
            raise self.search_answer
        return self.search_answer


@pytest.fixture
def resume():
    with open(SAMPLES / "sample_resume.pdf", "rb") as f:
        return read_resume(f)


@pytest.fixture
def post():
    return (SAMPLES / "job_post.txt").read_text()


@pytest.fixture
def bad_post():
    return (SAMPLES / "suspicious_job_post.txt").read_text()


def make_draft():
    """An honest draft for the sample resume and job post."""
    from jobhunt.models import ColdMail, Draft, Entry, Line, MailLine, TailoredResume

    def same(text):
        return Line(text=text, evidence=[text])

    return Draft(
        resume=TailoredResume(
            summary=[Line(text="Data analyst who turns messy sales data into clear reports.",
                          evidence=["Data analyst who turns messy sales and support data into clear reports"])],
            skills=[same("SQL"), same("Python"), same("Tableau")],
            experience=[
                Entry(header=same("Data Analyst, Bluepeak Outdoor Ltd, 2022 - 2025"),
                      bullets=[Line(text="Created 12 Tableau dashboards for sales and support teams",
                                    evidence=["Built 12 Tableau dashboards used by the sales and support teams"])]),
                Entry(header=same("Junior Analyst, Larkfield Books, 2020 - 2022"),
                      bullets=[Line(text="Cleaned survey data from 3000 customers",
                                    evidence=["Cleaned survey data from 3,000 customers"])]),
            ],
            education=[same("BSc Statistics, Eastmere University, 2020")],
            other=[],
        ),
        mail=ColdMail(
            subject="Application for the Data Analyst role at Copperline Bikes",
            lines=[
                MailLine(text="I would like to apply for the Data Analyst role.", kind="courtesy", evidence=[]),
                MailLine(text="Copperline Bikes runs repair shops and an online parts store.", kind="about_job",
                         evidence=["runs repair shops and an online parts store"]),
                MailLine(text="At Bluepeak Outdoor I cut weekly report time from 6 hours to 2 hours.",
                         kind="about_me",
                         evidence=["Bluepeak Outdoor", "Cut weekly report time from 6 hours to 2 hours"]),
                MailLine(text="Could we find time for a short call?", kind="courtesy", evidence=[]),
            ],
        ),
    )


def all_supported(user):
    """A reviewer that says yes to everything, so tests can see what code catches alone."""
    import re

    from jobhunt.models import Verdict, Verdicts

    ids = re.findall(r"^(L\d+) \(", user, re.MULTILINE)
    return Verdicts(verdicts=[Verdict(id=i, supported=True, reason="ok") for i in ids])
