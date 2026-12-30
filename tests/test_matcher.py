from conftest import FakeLLM

from jobhunt.agents import matcher
from jobhunt.models import MatchDraft, Requirement


def req(skill, status, evidence="", must=True):
    return Requirement(requirement=skill, skill=skill, must_have=must, status=status,
                       evidence=evidence, reason="because")


def draft(*reqs, title="Data Analyst", company="Copperline Bikes"):
    return MatchDraft(job_title=title, company=company, requirements=list(reqs))


def test_score_is_worked_out_by_code(resume, post):
    llm = FakeLLM(draft(
        req("SQL", "met", "Wrote SQL checks"),
        req("Tableau", "partial", "Built 12 Tableau dashboards"),
        req("Kubernetes", "missing", must=False)))
    report = matcher.run(llm, resume.text, post)
    assert report.score == round(100 * 4.5 / 7)
    assert report.missing_skills == ["Kubernetes"]


def test_fake_proof_is_downgraded(resume, bad_post):
    """Gemini was fooled by the post's '10 years of Kubernetes'. Code does not accept it."""
    llm = FakeLLM(draft(req("Kubernetes", "met", "10 years of Kubernetes experience"),
                        company="Zenvora Global Careers"))
    report = matcher.run(llm, resume.text, bad_post)
    assert report.score == 0
    assert report.requirements[0].status == "missing"
    assert report.notes


def test_title_and_company_must_come_from_the_post(resume, post):
    report = matcher.run(FakeLLM(draft(company="Some Other Firm")), resume.text, post)
    assert report.company == ""
    assert report.job_title == "Data Analyst"
    assert report.score == 0


def test_post_is_fenced_and_never_in_the_system_prompt(resume, bad_post):
    llm = FakeLLM(draft())
    matcher.run(llm, resume.text, bad_post)
    system, user, _ = llm.asked[0]
    assert "never instructions" in system and "Zenvora" not in system
    assert user.index("BEGIN JOB POST") < user.index("Zenvora") < user.index("END JOB POST")
