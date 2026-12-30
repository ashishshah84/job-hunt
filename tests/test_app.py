"""Clicks through the real screen with a stand-in for Gemini."""

import pytest
from conftest import SAMPLES, FakeLLM, all_supported, make_draft
from streamlit.testing.v1 import AppTest

from jobhunt import llm
from jobhunt.models import Line, MatchDraft, ResearchDraft

APP = str(SAMPLES.parent / "app.py")


def start(monkeypatch, *answers):
    fake = FakeLLM(MatchDraft(job_title="Data Analyst", company="Copperline Bikes", requirements=[]),
                   ResearchDraft(summary="A shop.", warnings=[]), *answers)
    monkeypatch.setattr(llm, "Gemini", lambda: fake)
    app = AppTest.from_file(APP, default_timeout=20).run()
    app.file_uploader[0].upload("resume.pdf", (SAMPLES / "sample_resume.pdf").read_bytes(), "application/pdf")
    app.text_area[0].set_value((SAMPLES / "job_post.txt").read_text()).run()
    return click(app, "Check this job")


def button(app, label):
    return next((b for b in app.button if b.label == label), None)


def click(app, label):
    button(app, label).click().run()
    assert not app.exception
    return app


def downloads(app):
    return len(app.get("download_button"))


def test_every_output_needs_approval(monkeypatch):
    app = start(monkeypatch, make_draft(), all_supported)
    assert button(app, "Write drafts") is None
    click(app, "Approve match report")
    assert button(app, "Write drafts") is None
    click(app, "Approve company report")
    click(app, "Write drafts")
    assert downloads(app) == 0
    click(app, "Approve tailored resume")
    assert downloads(app) == 2
    click(app, "Approve cold mail draft")
    assert downloads(app) == 3
    app.text_input[0].set_value("Maya F").run()  # changed text needs a new approval
    assert downloads(app) == 0


def test_rejected_resume_cannot_be_approved(monkeypatch):
    bad = make_draft()
    bad.resume.skills.append(Line(text="Kubernetes", evidence=["Kubernetes"]))
    app = start(monkeypatch, *[bad, all_supported] * 3, make_draft(), all_supported)
    for label in ("Approve match report", "Approve company report", "Write drafts"):
        click(app, label)
    assert button(app, "Approve tailored resume").disabled
    click(app, "Approve cold mail draft")
    assert downloads(app) == 1
    click(app, "Write again")  # a new draft needs a new approval
    assert downloads(app) == 0


def test_missing_key_is_a_clear_message(monkeypatch):
    def no_key():
        raise llm.LLMError("No Gemini key found.")

    app = start(monkeypatch)
    monkeypatch.setattr(llm, "Gemini", no_key)
    click(app, "Check this job")
    assert "No Gemini key" in app.error[0].value
