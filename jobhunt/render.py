"""Turn a draft into plain text (and a PDF). No AI here."""

import io
from html import escape

from .models import ColdMail, TailoredResume
from .resume import Resume


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _sections(r: TailoredResume) -> list[tuple[str, list[str]]]:
    jobs: list[str] = []
    for e in r.experience:
        jobs.append(_one_line(e.header.text))
        jobs += [f"- {_one_line(b.text)}" for b in e.bullets]
    return [
        ("SUMMARY", [_one_line(x.text) for x in r.summary]),
        ("SKILLS", [", ".join(_one_line(x.text) for x in r.skills)] if r.skills else []),
        ("EXPERIENCE", jobs),
        ("EDUCATION", [_one_line(x.text) for x in r.education]),
        ("OTHER", [_one_line(x.text) for x in r.other]),
    ]


def resume_text(r: TailoredResume, person: Resume) -> str:
    parts = [person.name, " | ".join(person.contacts)]
    for title, lines in _sections(r):
        if lines:
            parts += ["", title, *lines]
    return "\n".join(parts).strip() + "\n"


def mail_text(m: ColdMail, person: Resume) -> str:
    body = "\n\n".join(_one_line(x.text) for x in m.lines)
    sign_off = "\n".join(["Best regards,", person.name, *person.contacts])
    return f"Subject: {_one_line(m.subject)}\n\nHello,\n\n{body}\n\n{sign_off}\n"


def resume_pdf(text: str) -> bytes | None:
    """The approved text as a PDF, or None if the built-in font lacks some of its letters."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    try:
        text.encode("cp1252")
    except UnicodeEncodeError:
        return None
    body = ParagraphStyle("body", fontName="Helvetica", fontSize=10, leading=14)
    bullet = ParagraphStyle("bullet", parent=body, leftIndent=12, bulletIndent=2)
    head = ParagraphStyle("head", parent=body, fontName="Helvetica-Bold", fontSize=11, spaceBefore=4)
    name = ParagraphStyle("name", parent=head, fontSize=16, leading=20)
    story = []
    for i, line in enumerate(text.splitlines()):
        if not line.strip():
            story.append(Spacer(1, 6))
        elif line.startswith("- "):
            story.append(Paragraph(escape(line[2:]), bullet, bulletText="\u2022"))
        else:
            style = name if i == 0 else head if line.isupper() else body
            story.append(Paragraph(escape(line), style))
    out = io.BytesIO()
    SimpleDocTemplate(out, pagesize=A4, leftMargin=56, rightMargin=56, topMargin=50, bottomMargin=50,
                      title="Resume").build(story)
    return out.getvalue()
