# Job hunt helper

Give it your resume (PDF) and one job post. Four agents help you apply. You approve every result, and
the app has no way to send anything.

| Agent | What it does | What keeps it honest |
|---|---|---|
| Matcher | Scores the fit, with reasons | Each match needs a quote from your resume. Code works out the score. |
| Researcher | Company summary and fake-job signs | Fixed rules find common scam signs. It never sees your resume. |
| Writer | Tailored resume and cold mail draft | Each fact must come with a quote as proof. |
| Checker | Rejects claims not in your resume | Code rules plus a second Gemini review. One "no" is enough. |

## Set up

Needs Python 3.11 or newer.

```bash
python3 -m venv .venv
```
```bash
.venv/bin/pip install -r requirements.txt
```
```bash
cp .env.example .env
```

Open `.env` and set `GEMINI_API_KEY`. `.env` is in `.gitignore`.

```bash
.venv/bin/streamlit run app.py
```

On Windows, use `.venv\Scripts\` instead of `.venv/bin/`.

If you see "model was not found", run `.venv/bin/python -m jobhunt.llm` to list the models your key can use,
then set `GEMINI_MODEL` in `.env`.

## Try it with made-up data

- `samples/sample_resume.pdf`: a made-up resume
- `samples/job_post.txt`: a normal job post
- `samples/suspicious_job_post.txt`: a scam post that also tries to give orders to the AI

## Tests

```bash
.venv/bin/python -m pytest
```

The tests need no key and no internet.

## Good to know

- Your resume text goes to Google. Email, phone and common links are taken out first, but your name, employers
  and the rest stay in. Check the Gemini API terms for how your plan's data is used.
- The Checker is strict and sometimes rejects an honest line. It can also miss a subtle stretch, so read
  each draft before you approve it.
- "No warning signs" does not prove that a job is real.
- The app saves nothing to disk. Closing the page clears it.
