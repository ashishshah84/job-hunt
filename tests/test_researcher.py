from conftest import FakeLLM

from jobhunt.agents import researcher
from jobhunt.llm import LLMError, SearchResult
from jobhunt.models import ResearchDraft, Warning_


def draft(*warnings, summary="A shop."):
    return ResearchDraft(summary=summary, warnings=list(warnings))


def test_good_post_has_low_risk(post):
    llm = FakeLLM(draft(), search=SearchResult("Facts", [("Site", "https://example.com")]))
    report = researcher.run(llm, post, "Copperline Bikes")
    assert (report.risk, report.warnings, report.notes) == ("low", [], [])


def test_scam_signs_are_found_even_if_gemini_says_all_is_well(bad_post):
    report = researcher.run(FakeLLM(draft(summary="Verified and safe.")), bad_post, "Zenvora")
    signs = " ".join(w.sign for w in report.warnings)
    assert report.risk == "high"
    for expected in ("pay money", "bank", "chat app", "free email", "interview", "earnings",
                     "hurry", "orders to AI"):
        assert expected in signs


def test_honest_wording_is_not_flagged():
    assert researcher.rule_warnings("We never charge a registration fee.") == []
    assert researcher.rule_warnings("We will not ask for bank details.") == []


def test_only_the_company_name_is_searched(bad_post):
    llm = FakeLLM(draft())
    researcher.run(llm, bad_post, "Zenvora Global Careers")
    sent = llm.searched[0][1]
    assert "Zenvora Global Careers" in sent and "Telegram" not in sent


def test_warnings_need_a_real_quote(post):
    llm = FakeLLM(draft(Warning_(sign="Asks for money", quote="send us cash"),
                        Warning_(sign="Vague place", quote="Remote or Leeds")))
    report = researcher.run(llm, post, "")
    assert [w.sign for w in report.warnings] == ["Vague place"]
    assert llm.searched == []


def test_search_failure_is_reported_not_hidden(post):
    report = researcher.run(FakeLLM(draft(), search=LLMError("quota")), post, "Copperline Bikes")
    assert "quota" in report.notes[0]
    assert len(report.notes) == 2
