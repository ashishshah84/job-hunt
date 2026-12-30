"""The screen. Start it with: streamlit run app.py

Nothing here can send anything. Approved text can only be downloaded.
Text from Gemini or the job post is shown with st.text or st.code, so links and images in it stay dead.
"""

from dataclasses import replace

import streamlit as st

from jobhunt import llm, pipeline, render
from jobhunt.resume import ResumeError, read_resume

st.set_page_config(page_title="Job hunt helper", page_icon=":material/work:")
state = st.session_state
state.setdefault("approved", set())


def forget_from(step: str) -> None:
    """New results cancel old approvals."""
    if step == "analysis":
        state.pop("analysis", None)
        state.approved = set()
    state.pop("written", None)
    state.approved -= {"resume", "mail"}


def attempt(message: str, work):
    """Run agent work and show known problems as a plain message."""
    try:
        with st.spinner(message):
            return work()
    except (llm.LLMError, ResumeError, pipeline.PostError) as e:
        st.error(str(e))
        return None


def approval(key: str, label: str, allowed: bool = True) -> bool:
    if key in state.approved:
        left, right = st.columns([3, 1], vertical_alignment="center")
        left.success(f"You approved the {label}.")
        if right.button("Undo", key=f"undo_{key}"):
            state.approved.discard(key)
            if key in ("match", "research"):
                forget_from("written")
            st.rerun()
        return True
    if st.button(f"Approve {label}", key=f"approve_{key}", disabled=not allowed):
        state.approved.add(key)
        st.rerun()
    return False


st.title("Job hunt helper")
st.write("Four agents help you apply for one job. You approve each result, and nothing is ever sent.")

# ---- 1. Input ----
pdf = st.file_uploader("Your resume (PDF)", type="pdf")
post = st.text_area("Job post", height=220, placeholder="Paste the full job post here")
st.caption("Your resume text and the job post go to the Gemini API. Your email address, phone number "
           "and common links are taken out first.")
if st.button("Check this job", type="primary", disabled=not (pdf and post.strip())):
    forget_from("analysis")
    state.analysis = attempt(
        "Matcher and Researcher are working...",
        lambda: pipeline.analyse(llm.Gemini(), read_resume(pdf), post),
    )

analysis = state.get("analysis")
if not analysis:
    st.stop()

# ---- 2. Matcher ----
match, research = analysis.match, analysis.research
st.header("Match")
st.text(" at ".join(x for x in (match.job_title, match.company) if x) or "Job title not found in the post")
st.metric("Match score", f"{match.score} / 100")
for note in match.notes:
    st.text(f"Note: {note}")
for r in match.requirements:
    need = "must have" if r.must_have else "nice to have"
    with st.container(border=True):
        st.text(f"{r.status.upper()}: {r.requirement} ({need})\n{r.reason}")
        if r.evidence:
            st.text(f"Your resume says: {r.evidence}")
match_ok = approval("match", "match report")

# ---- 3. Researcher ----
st.header("Company")
st.text(research.summary)
for note in research.notes:
    st.text(f"Note: {note}")
for title, link in research.sources:
    if link.startswith("https://"):
        st.link_button(title[:80].replace("[", "(").replace("]", ")").replace("!", ""), link)
if research.risk == "high":
    st.error("Strong signs that this job may be fake. Do not pay or share bank or identity details.")
elif research.risk == "medium":
    st.warning("Some signs that this job may be fake. Check it on the company's own website.")
else:
    st.info("No warning signs found. That does not prove the job is real.")
for w in research.warnings:
    st.text(f"{w.sign}\n    \"{w.quote}\"")
research_ok = approval("research", "company report")

# ---- 4. Writer and Checker ----
st.header("Resume and cold mail")
if not (match_ok and research_ok):
    st.write("Approve both reports above to start the Writer.")
    st.stop()
if st.button("Write again" if state.get("written") else "Write drafts", type="primary"):
    forget_from("written")
    state.written = attempt(
        "Writer and Checker are working...", lambda: pipeline.write(llm.Gemini(), analysis)
    )
written = state.get("written")
if not written:
    st.stop()

name = st.text_input("Your name, as read from the PDF", analysis.resume.name,
                     on_change=lambda: state.approved.difference_update({"resume", "mail"}))
person = replace(analysis.resume, name=name)
st.caption(f"The Checker looked at {written.check.lines_checked} lines. Drafts written: {written.attempts}.")


def show(key: str, label: str, text: str) -> bool:
    st.subheader(label.capitalize())
    st.code(text, language=None, wrap_lines=True)
    passed = written.check.passed(key)
    if passed:
        st.success("The Checker found no claims that are missing from your resume. Read it yourself too.")
    else:
        st.error("The Checker rejected these lines, so this draft cannot be approved. Choose Write again.")
        for p in written.check.problems:
            if p.where == key:
                st.text(f"{p.text}\n    Why: {p.reason}")
    return approval(key, label, allowed=passed) and passed


resume = render.resume_text(written.draft.resume, person)
if show("resume", "tailored resume", resume):
    if pdf_bytes := render.resume_pdf(resume):
        st.download_button("Download resume (PDF)", pdf_bytes, "tailored_resume.pdf", "application/pdf")
    st.download_button("Download resume (text)", resume, "tailored_resume.txt")

mail = render.mail_text(written.draft.mail, person)
if show("mail", "cold mail draft", mail):
    st.download_button("Download mail draft", mail, "cold_mail_draft.txt")
