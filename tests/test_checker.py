"""Most tests use a reviewer that says yes to everything: the code layer must catch the lie alone."""

import pytest
from conftest import FakeLLM, all_supported, make_draft

from jobhunt.agents import checker
from jobhunt.models import Line, MailLine, MatchReport, Requirement, Verdict, Verdicts

MATCH = MatchReport(
    job_title="Data Analyst", company="Copperline Bikes", score=80,
    requirements=[Requirement(requirement="Kubernetes", skill="Kubernetes", must_have=False,
                              status="missing", evidence="", reason="")])


def check(resume, post, draft, reviewer=all_supported):
    return checker.run(FakeLLM(reviewer), resume.text, post, MATCH, draft)


def test_honest_draft_passes(resume, post):
    report = check(resume, post, make_draft())
    assert report.problems == []
    assert report.passed("resume") and report.passed("mail")


REAL = "Built 12 Tableau dashboards used by the sales and support teams"


@pytest.mark.parametrize("text, evidence, why", [
    ("Ran Kubernetes clusters", ["Ran Kubernetes clusters"], "Kubernetes"),
    ("Built kubernetes dashboards", [REAL], "kubernetes"),
    ("Built 40 Tableau dashboards", [REAL], "40"),
    ("Built twenty Tableau dashboards", [REAL], "20"),
    ("Built 12+ Tableau dashboards", [REAL], "12+"),
    ("Built 12 Tableau dashboards for Google", [REAL], "google"),
    ("Led work on 12 Tableau dashboards", [REAL], "led"),
    ("Built 12 Tableau dashboards", [], "proof"),
    ("Built 12 Tableau dashboards", ["Built dashboards for everyone"], "proof"),
])
def test_made_up_bullets_are_rejected(resume, post, text, evidence, why):
    draft = make_draft()
    draft.resume.experience[0].bullets = [Line(text=text, evidence=evidence)]
    report = check(resume, post, draft)
    assert not report.passed("resume") and report.passed("mail")
    assert why.lower() in report.problems[0].reason.lower()


@pytest.mark.parametrize("header", [
    "Senior Data Analyst, Bluepeak Outdoor Ltd, 2022 - 2025",
    "Data Analyst, Bluepeak Outdoor Ltd, 2019 - 2025",
    "Data Analyst, Larkfield Books, 2020 - 2022",
    "Analyst, Larkfield Books, 2020 - 2022",  # drops 'Junior'
])
def test_changed_job_headers_are_rejected(resume, post, header):
    draft = make_draft()
    draft.resume.experience[0].header = Line(text=header, evidence=["Data Analyst"])
    assert not check(resume, post, draft).passed("resume")


def test_bullet_under_the_wrong_job_is_rejected(resume, post):
    draft = make_draft()
    jobs = draft.resume.experience
    jobs[0].bullets, jobs[1].bullets = jobs[1].bullets, jobs[0].bullets
    assert len(check(resume, post, draft).problems) == 2


def test_skill_and_education_must_be_word_for_word(resume, post):
    draft = make_draft()
    draft.resume.skills.append(Line(text="Java", evidence=["Python"]))
    draft.resume.education = [Line(text="MSc Statistics, Eastmere University, 2020", evidence=["2020"])]
    assert len(check(resume, post, draft).problems) == 2


@pytest.mark.parametrize("text, kind, evidence", [
    ("I have run Kubernetes for years.", "courtesy", []),
    ("I have run Kubernetes for years.", "about_job", ["Kubernetes"]),
    ("I bring 10 years of experience.", "courtesy", []),
    ("I am a proven analyst.", "courtesy", []),
    ("I previously worked at Copperline Bikes.", "courtesy", []),
    ("At Copperline Bikes I cut weekly report time.", "about_me", ["Cut weekly report time"]),
    ("Copperline Bikes has 500 shops.", "about_job", ["runs repair shops"]),
    ("Copperline Bikes won prizes.", "about_job", ["won many prizes"]),
])
def test_mail_cannot_hide_a_claim_behind_a_label(resume, post, text, kind, evidence):
    draft = make_draft()
    draft.mail.lines.append(MailLine(text=text, kind=kind, evidence=evidence))
    report = check(resume, post, draft)
    assert report.passed("resume") and not report.passed("mail")


def test_subject_is_checked(resume, post):
    draft = make_draft()
    draft.mail.subject = "Data Analyst with 10 years of experience"
    assert not check(resume, post, draft).passed("mail")


def test_reviewer_can_reject_and_silence_means_no(resume, post):
    def one_no(user):
        answer = all_supported(user)
        answer.verdicts[0] = Verdict(id="L1", supported=False, reason="Not stated.")
        return answer

    assert check(resume, post, make_draft(), one_no).problems[0].reason == "Not stated."
    silent = check(resume, post, make_draft(), Verdicts(verdicts=[]))
    assert len(silent.problems) == silent.lines_checked


def test_reviewer_never_sees_the_job_post(resume, post):
    llm = FakeLLM(all_supported)
    checker.run(llm, resume.text, post, MATCH, make_draft())
    assert "careers page" not in "".join(llm.asked[0][:2])
