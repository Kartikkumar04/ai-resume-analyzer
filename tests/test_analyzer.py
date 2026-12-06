"""Unit tests for PDF parsing, Scikit-Learn NLP analysis, and scoring."""

from src.analyzer import analyze_resume, audit_bullets, extract_skills
from src.parser import extract_text_from_pdf, parse_resume_text
from src.sample_data import SAMPLE_JOB_DESCRIPTION, SAMPLE_RESUME_TEXT, build_minimal_pdf


def test_pdf_extraction_with_pypdf2():
    pdf_bytes = build_minimal_pdf(
        [
            "KARTIK KUMAR",
            "thekartikkumar04@gmail.com | github.com/Kartikkumar04",
            "TECHNICAL SKILLS",
            "Java, Python, SQL, MySQL, Scikit-Learn, Streamlit, Git",
        ]
    )
    text, pages = extract_text_from_pdf(pdf_bytes)
    assert pages == 1
    assert "KARTIK KUMAR" in text
    assert "Scikit-Learn" in text


def test_invalid_pdf_raises_value_error():
    try:
        extract_text_from_pdf(b"not a real pdf")
        assert False, "Expected ValueError for invalid PDF"
    except ValueError as exc:
        assert "PDF" in str(exc)


def test_skill_extraction_word_boundaries():
    text = (
        "Built REST APIs using Java, MySQL, Node.js, and Scikit-Learn. "
        "Familiar with C++ and Git."
    )
    skills = extract_skills(text)
    flat = [s for group in skills.values() for s in group]
    assert "Java" in flat
    assert "JavaScript" not in flat
    assert "Node.js" in flat
    assert "MySQL" in flat
    assert "Scikit-Learn" in flat
    assert "C++" in flat
    assert "Git" in flat
    assert "GitHub" not in flat


def test_parse_sample_resume_extracts_contact_and_sections():
    parsed = parse_resume_text(SAMPLE_RESUME_TEXT, page_count=1)
    assert parsed.contact.name == "Kartik Kumar"
    assert parsed.contact.email == "thekartikkumar04@gmail.com"
    assert parsed.contact.github == "github.com/Kartikkumar04"
    assert parsed.contact.linkedin == "linkedin.com/in/kartik-kumar-1b2b19256"
    for expected in ("summary", "skills", "experience", "projects", "education"):
        assert expected in parsed.sections
    assert len(parsed.bullets) >= 8


def test_bullet_audit_detects_action_verbs_metrics_and_weak_phrases():
    bullets = [
        "Engineered a REST API service reducing latency by 35% across 12 endpoints.",
        "Worked on backend database tasks for the portal.",
        "Built a Streamlit PDF analyzer using PyPDF2 and Scikit-Learn.",
    ]
    audit = audit_bullets(bullets)
    assert audit.total_bullets == 3
    assert audit.action_verb_count == 2
    assert audit.quantified_count == 1
    assert audit.weak_phrase_count == 1


def test_analyze_resume_scores_and_role_rankings():
    parsed = parse_resume_text(SAMPLE_RESUME_TEXT, page_count=1)
    result = analyze_resume(parsed, target_role="Java & Backend Developer")

    assert 0 <= result.scores.overall_score <= 100
    assert result.scores.overall_score >= 60
    assert result.raw_tfidf_cosine > 0.1
    assert "Java" in result.matched_target_skills
    assert "MySQL" in result.matched_target_skills
    assert result.role_rankings[0].role_name in (
        "Java & Backend Developer",
        "Python & AI/ML Engineer",
    )
    assert "Resume Analysis Report" in result.to_markdown()
    as_dict = result.to_dict()
    assert as_dict["scores"]["overall_score"] == result.scores.overall_score


def test_analyze_resume_against_custom_jd():
    parsed = parse_resume_text(SAMPLE_RESUME_TEXT, page_count=1)
    result = analyze_resume(parsed, custom_jd=SAMPLE_JOB_DESCRIPTION)
    assert result.target_label == "Custom Job Description"
    assert "Java" in result.matched_target_skills
    assert any(item.category == "Impact & Metrics" for item in result.feedback)
