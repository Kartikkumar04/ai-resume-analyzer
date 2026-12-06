"""PDF and plain-text resume parsing utilities powered by PyPDF2."""

from dataclasses import dataclass, field
import io
from pathlib import Path
import re
from typing import BinaryIO, Dict, List, Optional, Tuple, Union

from PyPDF2 import PdfReader
from PyPDF2.errors import PdfReadError


SECTION_PATTERNS: Dict[str, List[str]] = {
    "summary": [
        "profile summary",
        "professional summary",
        "career summary",
        "summary",
        "objective",
        "career objective",
        "about me",
    ],
    "skills": [
        "technical skills",
        "skills",
        "core competencies",
        "technologies",
        "tech stack",
        "skills & tools",
    ],
    "experience": [
        "internship experience",
        "work experience",
        "professional experience",
        "experience",
        "employment history",
        "internships",
    ],
    "projects": [
        "technical projects",
        "projects",
        "academic projects",
        "personal projects",
        "key projects",
    ],
    "education": [
        "education",
        "academic background",
        "academic qualifications",
        "qualifications",
    ],
    "certifications": [
        "certifications",
        "certificates",
        "licenses & certifications",
        "achievements",
        "awards",
        "honors",
    ],
}

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3,5}\)?[\s.-]?)?\d{3,5}[\s.-]?\d{4,5}")
GITHUB_RE = re.compile(r"(?:https?://)?(?:www\.)?github\.com/[A-Za-z0-9_.-]+", re.IGNORECASE)
LINKEDIN_RE = re.compile(
    r"(?:https?://)?(?:www\.)?linkedin\.com/in/[A-Za-z0-9_.-]+", re.IGNORECASE
)
BULLET_PREFIX_RE = re.compile(r"^\s*(?:[\u2022\u25cf\u25aa\u25e6\-\*]|\d+[.)])\s+")


@dataclass
class ContactInfo:
    """Extracted candidate contact and profile links."""

    name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    github: Optional[str] = None
    linkedin: Optional[str] = None


@dataclass
class ParsedResume:
    """Structured representation of a parsed resume."""

    raw_text: str
    cleaned_text: str
    page_count: int
    word_count: int
    line_count: int
    contact: ContactInfo
    sections: Dict[str, str] = field(default_factory=dict)
    bullets: List[str] = field(default_factory=list)


def extract_text_from_pdf(source: Union[str, Path, bytes, BinaryIO]) -> Tuple[str, int]:
    """Extract normalized text and page count from a PDF path, bytes, or stream."""
    stream: BinaryIO
    should_close = False

    if isinstance(source, (str, Path)):
        stream = open(source, "rb")
        should_close = True
    elif isinstance(source, bytes):
        stream = io.BytesIO(source)
    else:
        source.seek(0)
        stream = source

    try:
        reader = PdfReader(stream)
        if reader.is_encrypted:
            try:
                status = reader.decrypt("")
            except Exception as exc:  # pragma: no cover - defensive
                raise ValueError("This PDF is encrypted and cannot be read.") from exc
            if not status:
                raise ValueError("This PDF is password-protected and cannot be parsed.")

        pages_text: List[str] = []
        for page in reader.pages:
            extracted = page.extract_text() or ""
            if extracted.strip():
                pages_text.append(extracted)

        full_text = "\n".join(pages_text).strip()
        if not full_text:
            raise ValueError(
                "No selectable text was found in the PDF. If it is a scanned image PDF, "
                "please paste the resume text directly or export a text-based PDF."
            )
        return full_text, len(reader.pages)
    except PdfReadError as exc:
        raise ValueError(f"Invalid or corrupted PDF file: {exc}") from exc
    finally:
        if should_close:
            stream.close()


def _normalize_text(text: str) -> str:
    """Normalize whitespace and line breaks while preserving structural lines."""
    lines = []
    for raw_line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        collapsed = re.sub(r"[ \t]+", " ", raw_line).strip()
        if collapsed:
            lines.append(collapsed)
    return "\n".join(lines)


def _match_section_heading(line: str) -> Optional[str]:
    """Return canonical section key if a line looks like a resume section header."""
    normalized = re.sub(r"[:\-–—|_]+$", "", line).strip().lower()
    if len(normalized) > 48 or len(normalized.split()) > 5:
        return None
    for section_key, aliases in SECTION_PATTERNS.items():
        if normalized in aliases:
            return section_key
    return None


def _extract_candidate_name(lines: List[str]) -> Optional[str]:
    """Heuristically extract candidate name from top lines of the resume."""
    for line in lines[:5]:
        if EMAIL_RE.search(line) or GITHUB_RE.search(line) or LINKEDIN_RE.search(line):
            continue
        if _match_section_heading(line):
            continue
        if any(char.isdigit() for char in line):
            continue
        words = line.split()
        if 1 <= len(words) <= 4 and all(re.match(r"^[A-Za-z.'-]+$", w) for w in words):
            return line.title() if line.isupper() else line
    return None


def _extract_contact(text: str, lines: List[str]) -> ContactInfo:
    email_match = EMAIL_RE.search(text)
    phone_match = PHONE_RE.search(text)
    github_match = GITHUB_RE.search(text)
    linkedin_match = LINKEDIN_RE.search(text)

    phone_val = phone_match.group(0).strip() if phone_match else None
    if phone_val and len(re.sub(r"\D", "", phone_val)) < 8:
        phone_val = None

    return ContactInfo(
        name=_extract_candidate_name(lines),
        email=email_match.group(0) if email_match else None,
        phone=phone_val,
        github=github_match.group(0) if github_match else None,
        linkedin=linkedin_match.group(0) if linkedin_match else None,
    )


def _segment_sections(lines: List[str]) -> Dict[str, str]:
    """Group resume lines under detected canonical section headers."""
    buckets: Dict[str, List[str]] = {}
    current_section: Optional[str] = None

    for line in lines:
        heading = _match_section_heading(line)
        if heading:
            current_section = heading
            buckets.setdefault(current_section, [])
        elif current_section:
            buckets[current_section].append(line)

    return {key: "\n".join(val).strip() for key, val in buckets.items() if val}


def _extract_bullets(raw_text: str, sections: Dict[str, str]) -> List[str]:
    """Extract bullet points or experience/project achievement lines."""
    bullets: List[str] = []
    seen = set()

    for line in raw_text.replace("\r\n", "\n").split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        if BULLET_PREFIX_RE.match(stripped):
            clean = BULLET_PREFIX_RE.sub("", stripped).strip()
            if len(clean.split()) >= 4 and clean not in seen:
                bullets.append(clean)
                seen.add(clean)

    # Fallback for PDFs where bullet glyphs are stripped during text extraction
    if not bullets:
        for sec in ("experience", "projects"):
            sec_text = sections.get(sec, "")
            for line in sec_text.split("\n"):
                clean = line.strip()
                if (
                    len(clean.split()) >= 6
                    and not clean.lower().startswith("technologies:")
                    and "|" not in clean
                    and clean not in seen
                ):
                    bullets.append(clean)
                    seen.add(clean)

    return bullets


def parse_resume_text(raw_text: str, page_count: int = 1) -> ParsedResume:
    """Parse raw resume text into contact info, sections, bullets, and stats."""
    cleaned = _normalize_text(raw_text)
    lines = cleaned.split("\n") if cleaned else []
    contact = _extract_contact(cleaned, lines)
    sections = _segment_sections(lines)
    bullets = _extract_bullets(raw_text, sections)

    return ParsedResume(
        raw_text=raw_text,
        cleaned_text=cleaned,
        page_count=page_count,
        word_count=len(cleaned.split()),
        line_count=len(lines),
        contact=contact,
        sections=sections,
        bullets=bullets,
    )
