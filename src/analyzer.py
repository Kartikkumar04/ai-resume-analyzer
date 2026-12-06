"""Scikit-Learn NLP resume analyzer, skill-gap detector, and structured feedback engine."""

from dataclasses import asdict, dataclass, field
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .parser import ParsedResume
from .roles import ROLE_PROFILES, SKILL_TAXONOMY


STRONG_ACTION_VERBS: Set[str] = {
    "accelerated",
    "achieved",
    "architected",
    "automated",
    "built",
    "cleaned",
    "collaborated",
    "configured",
    "created",
    "delivered",
    "deployed",
    "designed",
    "developed",
    "engineered",
    "enhanced",
    "established",
    "evaluated",
    "executed",
    "expanded",
    "generated",
    "implemented",
    "improved",
    "increased",
    "integrated",
    "launched",
    "led",
    "migrated",
    "modeled",
    "optimized",
    "orchestrated",
    "performed",
    "preprocessed",
    "produced",
    "reduced",
    "refactored",
    "resolved",
    "scaled",
    "spearheaded",
    "streamlined",
    "structured",
    "tested",
    "trained",
    "transformed",
    "validated",
}

WEAK_PHRASES: Tuple[str, ...] = (
    "responsible for",
    "worked on",
    "helped with",
    "assisted in",
    "assisted with",
    "duties included",
    "tasked with",
)

# Matches percentages, multipliers, counts with units, or non-year numbers
METRIC_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?\s*%|\b\d+(?:\.\d+)?x\b|"
    r"\b\d+(?:,\d{3})*\+?\s*(?:ms|s|sec|seconds|minutes|hrs|hours|days|weeks|months|"
    r"users|customers|clients|records|rows|datasets|modules|endpoints|apis|tables|"
    r"requests|queries|projects|pages|students|courses)\b)",
    re.IGNORECASE,
)
YEAR_ONLY_RE = re.compile(r"\b(?:19|20)\d{2}\b")
GENERIC_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\+?\b")


@dataclass
class BulletAudit:
    """Evaluation of resume bullet points for action verbs and measurable impact."""

    total_bullets: int
    action_verb_count: int
    quantified_count: int
    weak_phrase_count: int
    strong_bullets: List[str] = field(default_factory=list)
    bullets_needing_metrics: List[str] = field(default_factory=list)
    bullets_with_weak_phrasing: List[str] = field(default_factory=list)


@dataclass
class RoleFit:
    """Alignment score for a single target role profile."""

    role_name: str
    fit_score: float
    tfidf_similarity_pct: float
    skill_match_pct: float
    matched_core_skills: List[str]
    missing_core_skills: List[str]


@dataclass
class FeedbackItem:
    """Actionable recommendation item."""

    priority: str  # Critical | High | Medium | Strength
    category: str
    title: str
    detail: str


@dataclass
class ScoreBreakdown:
    """Multi-dimensional resume scoring breakdown (0-100)."""

    overall_score: int
    grade: str
    keyword_alignment_score: int
    section_completeness_score: int
    impact_score: int
    formatting_score: int


@dataclass
class AnalysisResult:
    """Complete structured output from the AI-Powered Resume Analyzer."""

    parsed: ParsedResume
    target_label: str
    scores: ScoreBreakdown
    raw_tfidf_cosine: float
    extracted_skills_by_category: Dict[str, List[str]]
    all_extracted_skills: List[str]
    matched_target_skills: List[str]
    missing_target_skills: List[str]
    top_resume_keywords: List[Tuple[str, float]]
    missing_jd_keywords: List[str]
    bullet_audit: BulletAudit
    role_rankings: List[RoleFit]
    feedback: List[FeedbackItem]

    def to_dict(self) -> Dict[str, Any]:
        """Convert analysis result into a JSON-serializable dictionary."""
        return {
            "target_label": self.target_label,
            "contact": asdict(self.parsed.contact),
            "stats": {
                "page_count": self.parsed.page_count,
                "word_count": self.parsed.word_count,
                "line_count": self.parsed.line_count,
                "detected_sections": list(self.parsed.sections.keys()),
            },
            "scores": asdict(self.scores),
            "raw_tfidf_cosine": round(self.raw_tfidf_cosine, 4),
            "extracted_skills_by_category": self.extracted_skills_by_category,
            "matched_target_skills": self.matched_target_skills,
            "missing_target_skills": self.missing_target_skills,
            "top_resume_keywords": [
                {"keyword": kw, "tfidf": round(score, 4)}
                for kw, score in self.top_resume_keywords
            ],
            "missing_jd_keywords": self.missing_jd_keywords,
            "bullet_audit": asdict(self.bullet_audit),
            "role_rankings": [asdict(r) for r in self.role_rankings],
            "feedback": [asdict(f) for f in self.feedback],
        }

    def to_markdown(self) -> str:
        """Render a clean, shareable Markdown summary report."""
        c = self.parsed.contact
        lines = [
            f"# Resume Analysis Report — {c.name or 'Candidate'}",
            f"**Target:** {self.target_label}  ",
            f"**Overall Score:** {self.scores.overall_score}/100 (Grade: {self.scores.grade})",
            "",
            "## Score Breakdown",
            f"- Keyword & Role Alignment: {self.scores.keyword_alignment_score}/100 "
            f"(Raw TF-IDF Cosine: {self.raw_tfidf_cosine:.2f})",
            f"- Section Completeness: {self.scores.section_completeness_score}/100",
            f"- Impact & Action Verbs: {self.scores.impact_score}/100",
            f"- Formatting & Readability: {self.scores.formatting_score}/100",
            "",
            "## Detected Skills",
        ]
        for cat, skills in self.extracted_skills_by_category.items():
            lines.append(f"- **{cat}:** {', '.join(skills)}")
        if not self.extracted_skills_by_category:
            lines.append("- No canonical technical skills detected.")

        lines.extend(
            [
                "",
                "## Target Skill Gap",
                f"- **Matched Skills ({len(self.matched_target_skills)}):** "
                + (", ".join(self.matched_target_skills) or "None"),
                f"- **Missing Skills ({len(self.missing_target_skills)}):** "
                + (", ".join(self.missing_target_skills) or "None"),
                "",
                "## Recommendations",
            ]
        )
        for item in self.feedback:
            lines.append(f"- **[{item.priority}] {item.title} ({item.category}):** {item.detail}")

        lines.extend(["", "## Role Fit Comparison"])
        for role in self.role_rankings:
            lines.append(
                f"- **{role.role_name}:** {role.fit_score:.1f}/100 "
                f"(Skills: {role.skill_match_pct:.0f}%, TF-IDF: {role.tfidf_similarity_pct:.0f}%)"
            )
        return "\n".join(lines)


def _skill_pattern(alias: str) -> re.Pattern:
    return re.compile(
        rf"(?<![A-Za-z0-9+#])(?<![A-Za-z0-9]\.){re.escape(alias)}(?![A-Za-z0-9+#]|\.[A-Za-z0-9])",
        re.IGNORECASE,
    )


def extract_skills(text: str) -> Dict[str, List[str]]:
    """Extract canonical skills grouped by category using boundary-safe matching."""
    found_by_category: Dict[str, List[str]] = {}
    for category, skill_map in SKILL_TAXONOMY.items():
        matched_in_cat: List[str] = []
        for canonical_name, aliases in skill_map.items():
            if any(_skill_pattern(alias).search(text) for alias in aliases):
                matched_in_cat.append(canonical_name)
        if matched_in_cat:
            found_by_category[category] = matched_in_cat
    return found_by_category


def _flatten_skills(skills_by_cat: Dict[str, List[str]]) -> List[str]:
    ordered: List[str] = []
    for skills in skills_by_cat.values():
        for skill in skills:
            if skill not in ordered:
                ordered.append(skill)
    return ordered


def _compute_tfidf_signals(
    resume_text: str, target_text: str
) -> Tuple[float, List[Tuple[str, float]], List[str]]:
    """Compute TF-IDF cosine similarity, top resume keywords, and missing target keywords."""
    if not resume_text.strip() or not target_text.strip():
        return 0.0, [], []

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b[A-Za-z][A-Za-z0-9+#.-]{1,}\b",
        max_features=500,
    )
    matrix = vectorizer.fit_transform([resume_text, target_text])
    feature_names = vectorizer.get_feature_names_out()

    cosine = float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])
    resume_vec = matrix[0].toarray().ravel()
    target_vec = matrix[1].toarray().ravel()

    resume_scored = [
        (str(feature_names[idx]), float(resume_vec[idx]))
        for idx in resume_vec.argsort()[::-1]
        if resume_vec[idx] > 0
    ]
    top_resume_keywords = resume_scored[:15]

    missing_target_keywords: List[str] = []
    for idx in target_vec.argsort()[::-1]:
        if target_vec[idx] <= 0:
            break
        term = str(feature_names[idx])
        if resume_vec[idx] == 0 and len(term) >= 3 and not term.isdigit():
            missing_target_keywords.append(term)
        if len(missing_target_keywords) >= 12:
            break

    return cosine, top_resume_keywords, missing_target_keywords


def _has_quantified_metric(bullet: str) -> bool:
    if METRIC_RE.search(bullet):
        return True
    cleaned = YEAR_ONLY_RE.sub("", bullet)
    return bool(GENERIC_NUMBER_RE.search(cleaned))


def audit_bullets(bullets: List[str]) -> BulletAudit:
    """Evaluate bullet points for strong action verbs, quantification, and weak phrasing."""
    action_verb_count = 0
    quantified_count = 0
    weak_phrase_count = 0
    strong_bullets: List[str] = []
    bullets_needing_metrics: List[str] = []
    bullets_with_weak_phrasing: List[str] = []

    for bullet in bullets:
        lower = bullet.lower().strip()
        first_word = re.sub(r"[^a-z]", "", lower.split()[0]) if lower.split() else ""
        has_action = first_word in STRONG_ACTION_VERBS
        has_metric = _has_quantified_metric(bullet)
        has_weak = any(phrase in lower for phrase in WEAK_PHRASES)

        if has_action:
            action_verb_count += 1
        if has_metric:
            quantified_count += 1
        else:
            bullets_needing_metrics.append(bullet)

        if has_weak:
            weak_phrase_count += 1
            bullets_with_weak_phrasing.append(bullet)

        if has_action and not has_weak:
            strong_bullets.append(bullet)

    return BulletAudit(
        total_bullets=len(bullets),
        action_verb_count=action_verb_count,
        quantified_count=quantified_count,
        weak_phrase_count=weak_phrase_count,
        strong_bullets=strong_bullets,
        bullets_needing_metrics=bullets_needing_metrics,
        bullets_with_weak_phrasing=bullets_with_weak_phrasing,
    )


def compute_role_rankings(
    resume_text: str, extracted_skill_set: Set[str]
) -> List[RoleFit]:
    """Rank all built-in role profiles against the resume using TF-IDF + skill overlap."""
    roles = list(ROLE_PROFILES.values())
    corpus = [resume_text] + [
        f"{role.name}. {role.description} "
        + " ".join(role.core_skills + role.nice_to_have_skills)
        for role in roles
    ]

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b[A-Za-z][A-Za-z0-9+#.-]{1,}\b",
        max_features=600,
    )
    matrix = vectorizer.fit_transform(corpus)
    cosines = cosine_similarity(matrix[0:1], matrix[1:]).ravel()

    rankings: List[RoleFit] = []
    for role, cos in zip(roles, cosines):
        matched_core = [s for s in role.core_skills if s in extracted_skill_set]
        missing_core = [s for s in role.core_skills if s not in extracted_skill_set]
        matched_nice = [s for s in role.nice_to_have_skills if s in extracted_skill_set]

        core_ratio = len(matched_core) / max(len(role.core_skills), 1)
        nice_ratio = len(matched_nice) / max(len(role.nice_to_have_skills), 1)
        skill_match_pct = (0.78 * core_ratio + 0.22 * nice_ratio) * 100.0
        tfidf_pct = min(100.0, float(cos) * 185.0)
        fit_score = 0.55 * skill_match_pct + 0.45 * tfidf_pct

        rankings.append(
            RoleFit(
                role_name=role.name,
                fit_score=round(fit_score, 1),
                tfidf_similarity_pct=round(tfidf_pct, 1),
                skill_match_pct=round(skill_match_pct, 1),
                matched_core_skills=matched_core,
                missing_core_skills=missing_core,
            )
        )

    rankings.sort(key=lambda item: item.fit_score, reverse=True)
    return rankings


def _letter_grade(score: int) -> str:
    if score >= 90:
        return "A+"
    if score >= 82:
        return "A"
    if score >= 74:
        return "B+"
    if score >= 65:
        return "B"
    if score >= 52:
        return "C"
    return "D"


def _compute_scores(
    parsed: ParsedResume,
    raw_cosine: float,
    matched_target: List[str],
    target_skills: List[str],
    bullet_audit: BulletAudit,
) -> ScoreBreakdown:
    # 1. Keyword & Role Alignment (0-100)
    calibrated_tfidf = min(100.0, raw_cosine * 185.0)
    if target_skills:
        skill_coverage = (len(matched_target) / len(target_skills)) * 100.0
        keyword_score = round(0.62 * skill_coverage + 0.38 * calibrated_tfidf)
    else:
        keyword_score = round(calibrated_tfidf)
    keyword_score = max(0, min(100, keyword_score))

    # 2. Section Completeness (0-100)
    sec_points = 0
    if "summary" in parsed.sections:
        sec_points += 15
    if "skills" in parsed.sections:
        sec_points += 20
    if "experience" in parsed.sections:
        sec_points += 22
    if "projects" in parsed.sections:
        sec_points += 20
    if "education" in parsed.sections:
        sec_points += 13
    if parsed.contact.email:
        sec_points += 5
    if parsed.contact.github or parsed.contact.linkedin:
        sec_points += 5
    section_score = max(0, min(100, sec_points))

    # 3. Impact & Action Verbs (0-100)
    if bullet_audit.total_bullets == 0:
        impact_score = 25
    else:
        verb_ratio = bullet_audit.action_verb_count / bullet_audit.total_bullets
        metric_ratio = bullet_audit.quantified_count / bullet_audit.total_bullets
        weak_penalty = min(25.0, bullet_audit.weak_phrase_count * 8.0)
        # Expect ~35%+ bullets with metrics for full metric credit
        metric_credit = min(1.0, metric_ratio / 0.4)
        impact_score = round((0.55 * verb_ratio + 0.45 * metric_credit) * 100.0 - weak_penalty)
        impact_score = max(0, min(100, impact_score))

    # 4. Formatting & Readability (0-100)
    fmt_points = 0
    if 220 <= parsed.word_count <= 850:
        fmt_points += 35
    elif 120 <= parsed.word_count < 220 or 850 < parsed.word_count <= 1150:
        fmt_points += 22
    else:
        fmt_points += 10

    if parsed.page_count <= 2:
        fmt_points += 20
    else:
        fmt_points += 10

    if bullet_audit.total_bullets >= 5:
        fmt_points += 25
    elif bullet_audit.total_bullets >= 2:
        fmt_points += 15

    if parsed.contact.phone:
        fmt_points += 10
    if parsed.contact.github and parsed.contact.linkedin:
        fmt_points += 10
    elif parsed.contact.github or parsed.contact.linkedin:
        fmt_points += 5

    formatting_score = max(0, min(100, fmt_points))

    overall = round(
        0.35 * keyword_score
        + 0.25 * section_score
        + 0.25 * impact_score
        + 0.15 * formatting_score
    )
    overall = max(0, min(100, overall))

    return ScoreBreakdown(
        overall_score=overall,
        grade=_letter_grade(overall),
        keyword_alignment_score=keyword_score,
        section_completeness_score=section_score,
        impact_score=impact_score,
        formatting_score=formatting_score,
    )


def _generate_feedback(
    parsed: ParsedResume,
    target_label: str,
    scores: ScoreBreakdown,
    matched_target: List[str],
    missing_target: List[str],
    missing_jd_keywords: List[str],
    bullet_audit: BulletAudit,
) -> List[FeedbackItem]:
    items: List[FeedbackItem] = []

    # Strengths
    if len(matched_target) >= 4:
        items.append(
            FeedbackItem(
                priority="Strength",
                category="Skill Alignment",
                title=f"Strong technical match for {target_label}",
                detail=(
                    f"Detected {len(matched_target)} aligned target skills including "
                    f"{', '.join(matched_target[:6])}."
                ),
            )
        )
    if (
        bullet_audit.total_bullets > 0
        and bullet_audit.action_verb_count / bullet_audit.total_bullets >= 0.7
    ):
        items.append(
            FeedbackItem(
                priority="Strength",
                category="Writing Quality",
                title="Consistent use of strong action verbs",
                detail=(
                    f"{bullet_audit.action_verb_count} of {bullet_audit.total_bullets} "
                    "bullet points start with strong engineering action verbs."
                ),
            )
        )
    if parsed.contact.github and parsed.contact.linkedin:
        items.append(
            FeedbackItem(
                priority="Strength",
                category="Profile Links",
                title="Developer links included",
                detail="Both GitHub and LinkedIn profiles were detected for recruiter verification.",
            )
        )

    # Missing sections or contact info
    expected_sections = [
        ("summary", "Profile Summary"),
        ("skills", "Technical Skills"),
        ("experience", "Experience / Internships"),
        ("projects", "Technical Projects"),
        ("education", "Education"),
    ]
    missing_secs = [label for key, label in expected_sections if key not in parsed.sections]
    if missing_secs:
        items.append(
            FeedbackItem(
                priority="Critical" if len(missing_secs) >= 2 else "High",
                category="Structure",
                title="Add missing standard resume sections",
                detail=(
                    f"Could not detect clear section headers for: {', '.join(missing_secs)}. "
                    "Use standard ATS-friendly headings."
                ),
            )
        )

    if not parsed.contact.email or not parsed.contact.phone:
        items.append(
            FeedbackItem(
                priority="Critical",
                category="Contact Info",
                title="Ensure email and phone number are clearly visible",
                detail="Missing email or phone number in the header text.",
            )
        )

    if not parsed.contact.github:
        items.append(
            FeedbackItem(
                priority="Medium",
                category="Portfolio",
                title="Add your GitHub profile link",
                detail="Technical recruiters expect a clickable GitHub URL to inspect code quality.",
            )
        )

    # Missing target skills
    if missing_target:
        items.append(
            FeedbackItem(
                priority="High" if len(missing_target) >= 3 else "Medium",
                category="Skill Gap",
                title=f"Incorporate missing {target_label} skills",
                detail=(
                    f"Consider highlighting hands-on projects or coursework covering: "
                    f"{', '.join(missing_target[:8])}."
                ),
            )
        )

    if missing_jd_keywords:
        items.append(
            FeedbackItem(
                priority="Medium",
                category="ATS Keywords",
                title="High-signal terms from target description not found",
                detail=(
                    "TF-IDF analysis flagged these target terms absent from your resume: "
                    f"{', '.join(missing_jd_keywords[:8])}."
                ),
            )
        )

    # Quantification & bullet quality
    if bullet_audit.total_bullets == 0:
        items.append(
            FeedbackItem(
                priority="Critical",
                category="Formatting",
                title="Use concise bullet points for experience and projects",
                detail=(
                    "No bullet points were detected. Convert dense paragraphs into 2-4 crisp "
                    "bullets per project or role."
                ),
            )
        )
    else:
        metric_ratio = bullet_audit.quantified_count / bullet_audit.total_bullets
        if metric_ratio < 0.35:
            items.append(
                FeedbackItem(
                    priority="High",
                    category="Impact & Metrics",
                    title="Quantify technical outcomes in bullet points",
                    detail=(
                        f"Only {bullet_audit.quantified_count} of {bullet_audit.total_bullets} "
                        "bullets include measurable numbers/metrics. Add scale, latency, "
                        "accuracy, dataset size, or % improvements (e.g., 'reduced query time by 35%' "
                        "or 'processed 10,000+ records')."
                    ),
                )
            )
        if bullet_audit.weak_phrase_count > 0:
            items.append(
                FeedbackItem(
                    priority="Medium",
                    category="Writing Quality",
                    title="Replace passive phrases with direct ownership verbs",
                    detail=(
                        f"Found {bullet_audit.weak_phrase_count} bullet(s) using phrases like "
                        "'worked on' or 'responsible for'. Lead with verbs like Engineered, "
                        "Designed, Built, or Automated."
                    ),
                )
            )

    # Word count / length check
    if parsed.word_count < 200:
        items.append(
            FeedbackItem(
                priority="High",
                category="Content Depth",
                title="Resume is too brief for strong ATS keyword coverage",
                detail=(
                    f"Detected {parsed.word_count} words. Aim for 300-650 words detailing "
                    "architecture, tools, and measurable outcomes."
                ),
            )
        )
    elif parsed.word_count > 900:
        items.append(
            FeedbackItem(
                priority="Medium",
                category="Conciseness",
                title="Tighten resume length for better recruiter scanability",
                detail=(
                    f"Detected {parsed.word_count} words across {parsed.page_count} page(s). "
                    "For early-career roles, aim for a focused 1-page resume (350-650 words)."
                ),
            )
        )

    if scores.overall_score >= 82 and not any(i.priority == "Critical" for i in items):
        items.append(
            FeedbackItem(
                priority="Strength",
                category="Overall Readiness",
                title="Well-structured, ATS-ready resume",
                detail=(
                    "Your resume shows solid technical depth and clear section hierarchy. "
                    "Focus on adding measurable project outcomes and aligning 'Currently Learning' "
                    "skills with demonstrable mini-projects."
                ),
            )
        )

    priority_order = {"Critical": 0, "High": 1, "Medium": 2, "Strength": 3}
    items.sort(key=lambda item: priority_order.get(item.priority, 9))
    return items


def analyze_resume(
    parsed: ParsedResume,
    target_role: Optional[str] = None,
    custom_jd: Optional[str] = None,
) -> AnalysisResult:
    """Run full Scikit-Learn NLP, skill-gap, bullet audit, and scoring pipeline."""
    skills_by_cat = extract_skills(parsed.cleaned_text)
    all_skills = _flatten_skills(skills_by_cat)
    skill_set = set(all_skills)

    use_custom_jd = bool(custom_jd and custom_jd.strip())
    if use_custom_jd:
        assert custom_jd is not None
        target_label = "Custom Job Description"
        target_text = custom_jd.strip()
        jd_skills = _flatten_skills(extract_skills(target_text))
        target_skills = jd_skills
    else:
        role_name = target_role if target_role in ROLE_PROFILES else "Java & Backend Developer"
        profile = ROLE_PROFILES[role_name]
        target_label = profile.name
        target_text = (
            f"{profile.name}. {profile.description} "
            + " ".join(profile.core_skills + profile.nice_to_have_skills)
        )
        target_skills = profile.core_skills

    matched_target = [s for s in target_skills if s in skill_set]
    missing_target = [s for s in target_skills if s not in skill_set]

    raw_cosine, top_resume_keywords, missing_jd_keywords = _compute_tfidf_signals(
        parsed.cleaned_text, target_text
    )
    bullet_audit = audit_bullets(parsed.bullets)
    role_rankings = compute_role_rankings(parsed.cleaned_text, skill_set)
    scores = _compute_scores(
        parsed=parsed,
        raw_cosine=raw_cosine,
        matched_target=matched_target,
        target_skills=target_skills,
        bullet_audit=bullet_audit,
    )
    feedback = _generate_feedback(
        parsed=parsed,
        target_label=target_label,
        scores=scores,
        matched_target=matched_target,
        missing_target=missing_target,
        missing_jd_keywords=missing_jd_keywords,
        bullet_audit=bullet_audit,
    )

    return AnalysisResult(
        parsed=parsed,
        target_label=target_label,
        scores=scores,
        raw_tfidf_cosine=raw_cosine,
        extracted_skills_by_category=skills_by_cat,
        all_extracted_skills=all_skills,
        matched_target_skills=matched_target,
        missing_target_skills=missing_target,
        top_resume_keywords=top_resume_keywords,
        missing_jd_keywords=missing_jd_keywords,
        bullet_audit=bullet_audit,
        role_rankings=role_rankings,
        feedback=feedback,
    )
