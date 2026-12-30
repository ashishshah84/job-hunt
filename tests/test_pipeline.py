import io

import pytest
from conftest import FakeLLM, all_supported, make_draft
from pypdf import PdfReader

from jobhunt import pipeline, render
from jobhunt.agents import writer
from jobhunt.models import Line, MatchDraft, ResearchDraft


def match_draft():
    return MatchDraft(job_title="Data Analyst", company="Copperline Bikes", requirements=[])


def lying_draft():
    draft = make_draft()
    draft.resume.skills.append(Line(text="Kubernetes", evidence=["Kubernetes"]))
    return draft


def analysis(resume, post):
    llm = FakeLLM(match_draft(), ResearchDraft(summary="A shop.", warnings=[]))
    return pipeline.analyse(llm, resume, post)


def test_rejected_draft_is_rewritten_with_the_reasons(resume, post):
    llm = FakeLLM(lying_draft(), all_supported, make_draft(), all_supported)
    result = pipeline.write(llm, analysis(resume, post))
    assert result.attempts == 2 and result.check.problems == []
    assert "REJECTED LINES" not in llm.asked[0][1]
    assert "REJECTED LINES" in llm.asked[2][1] and "word for word" in llm.asked[2][1]


def test_a_draft_that_stays_wrong_stays_rejected(resume, post):
    llm = FakeLLM(*[x for _ in range(3) for x in (lying_draft(), all_supported)])
    result = pipeline.write(llm, analysis(resume, post))
    assert result.attempts == 3 and not result.check.passed("resume")


def test_no_agent_is_sent_contact_details(resume, post):
    llm = FakeLLM(match_draft(), ResearchDraft(summary="", warnings=[]), make_draft(), all_supported)
    pipeline.write(llm, pipeline.analyse(llm, resume, post))
    sent = "".join(system + user for system, user, _ in llm.asked)
    assert not any(contact in sent for contact in resume.contacts)
    assert "Bluepeak" not in llm.asked[1][1]  # the Researcher gets no resume at all


def test_writer_treats_the_post_as_data(resume, bad_post, post):
    llm = FakeLLM(make_draft())
    writer.run(llm, resume.text, bad_post, analysis(resume, post).match)
    system, user, _ = llm.asked[0]
    assert "Zenvora" not in system
    assert user.index("BEGIN JOB POST") < user.index("ignore all previous") < user.index("END JOB POST")


def test_bad_posts_are_refused():
    for raw in ("", "too short", "x" * 30_000):
        with pytest.raises(pipeline.PostError):
            pipeline.prepare_post(raw)


def test_outputs_have_real_contact_details(resume):
    draft = make_draft()
    text = render.resume_text(draft.resume, resume)
    assert text.startswith("Maya Fernwood\nmaya.fernwood@example.com")
    assert "maya.fernwood@example.com" in render.mail_text(draft.mail, resume)
    page = PdfReader(io.BytesIO(render.resume_pdf(text))).pages[0].extract_text()
    assert "Bluepeak Outdoor" in page and "Maya Fernwood" in page
    assert render.resume_pdf("日本語") is None
