"""Read the resume PDF, and keep contact details away from Gemini."""

import re
from dataclasses import dataclass
from typing import BinaryIO

from pypdf import PdfReader

from .safety import clean


class ResumeError(ValueError):
    """The PDF cannot be used. The message is safe to show."""


_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_URL = re.compile(r"(?:https?://|www\.|linkedin\.com/|github\.com/)[^\s|,]+", re.IGNORECASE)
_PHONE = re.compile(r"(?<![\w/])\+?\(?\d[\d ().-]{7,}\d(?!\w)")


@dataclass(frozen=True)
class Resume:
    name: str
    contacts: tuple[str, ...]
    text: str  # contact details replaced; this is what the agents see


def _is_phone(s: str) -> bool:
    digits = re.sub(r"\D", "", s)
    years = re.findall(r"(?<!\d)(?:19|20)\d\d(?!\d)", s)
    return 10 <= len(digits) <= 15 and len(years) < 2  # two years means a date range


def parse_resume(raw: str) -> Resume:
    text = clean(raw).strip()
    if len(text) < 100:
        raise ResumeError("Almost no text was found. If this PDF is a scan, export a text PDF instead.")
    contacts: list[str] = []

    def take(label: str, ok=lambda s: True):
        def swap(m: re.Match) -> str:
            if not ok(m.group()):
                return m.group()
            contacts.append(m.group().strip())
            return f"[{label}]"

        return swap

    text = _EMAIL.sub(take("email"), text)
    text = _URL.sub(take("link"), text)
    text = _PHONE.sub(take("phone", _is_phone), text)
    first = next(line.strip() for line in text.splitlines() if line.strip())
    name = re.split(r"[|,\[]", first)[0].strip()
    return Resume(name=name, contacts=tuple(dict.fromkeys(contacts)), text=text)


def read_resume(pdf: BinaryIO) -> Resume:
    try:
        reader = PdfReader(pdf)
        if reader.is_encrypted and not reader.decrypt(""):
            raise ResumeError("This PDF is password-protected. Save a copy without the password.")
        if len(reader.pages) > 15:
            raise ResumeError("This PDF has more than 15 pages. Is it the right file?")
        raw = "\n".join(page.extract_text() or "" for page in reader.pages)
    except ResumeError:
        raise
    except Exception as e:
        raise ResumeError("This file could not be read as a PDF.") from e
    return parse_resume(raw)
