"""Interactive Streamlit UI for the AI-Powered Resume Analyzer."""

import json
from typing import List

import pandas as pd
import streamlit as st

from src.analyzer import AnalysisResult, analyze_resume
from src.parser import extract_text_from_pdf, parse_resume_text
from src.roles import ROLE_PROFILES
from src.sample_data import SAMPLE_JOB_DESCRIPTION, SAMPLE_RESUME_TEXT


st.set_page_config(
    page_title="AI-Powered Resume Analyzer",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.hero-box {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 60%, #1d4ed8 100%);
    padding: 1.5rem 1.8rem;
    border-radius: 14px;
    color: #f8fafc;
    margin-bottom: 1.25rem;
    border: 1px solid rgba(148, 163, 184, 0.2);
}
.hero-box h1 {
    margin: 0;
    font-size: 1.85rem;
    font-weight: 700;
    letter-spacing: -0.02em;
}
.hero-box p {
    margin: 0.45rem 0 0 0;
    color: #cbd5e1;
    font-size: 0.98rem;
}
.kpi-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 1rem 1.1rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
}
.kpi-label {
    font-size: 0.8rem;
    font-weight: 600;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}
.kpi-value {
    font-size: 1.9rem;
    font-weight: 700;
    color: #0f172a;
    margin-top: 0.25rem;
}
.kpi-sub {
    font-size: 0.82rem;
    color: #475569;
    margin-top: 0.15rem;
}
.pill {
    display: inline-block;
    padding: 0.25rem 0.65rem;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 500;
    margin: 0.2rem 0.25rem 0.2rem 0;
}
.pill-match {
    background: #dcfce7;
    color: #166534;
    border: 1px solid #bbf7d0;
}
.pill-missing {
    background: #fee2e2;
    color: #991b1b;
    border: 1px solid #fecaca;
}
.pill-neutral {
    background: #e0f2fe;
    color: #075985;
    border: 1px solid #bae6fd;
}
.feedback-card {
    border-radius: 10px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.65rem;
    border-left: 4px solid #64748b;
    background: #f8fafc;
}
.fb-critical { border-left-color: #dc2626; background: #fef2f2; }
.fb-high { border-left-color: #ea580c; background: #fff7ed; }
.fb-medium { border-left-color: #2563eb; background: #eff6ff; }
.fb-strength { border-left-color: #16a34a; background: #f0fdf4; }
.fb-title {
    font-weight: 600;
    color: #0f172a;
    font-size: 0.95rem;
}
.fb-detail {
    color: #334155;
    font-size: 0.88rem;
    margin-top: 0.25rem;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def _render_pills(items: List[str], css_class: str, empty_msg: str) -> None:
    if not items:
        st.caption(empty_msg)
        return
    html = "".join(f'<span class="pill {css_class}">{item}</span>' for item in items)
    st.markdown(html, unsafe_allow_html=True)


def _render_kpi_card(label: str, value: str, sub: str) -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_feedback_list(result: AnalysisResult) -> None:
    css_map = {
        "Critical": "fb-critical",
        "High": "fb-high",
        "Medium": "fb-medium",
        "Strength": "fb-strength",
    }
    badge_map = {
        "Critical": "CRITICAL",
        "High": "HIGH IMPACT",
        "Medium": "SUGGESTION",
        "Strength": "STRENGTH",
    }
    for item in result.feedback:
        cls = css_map.get(item.priority, "")
        badge = badge_map.get(item.priority, item.priority.upper())
        st.markdown(
            f"""
            <div class="feedback-card {cls}">
                <div class="fb-title">[{badge}] {item.title} · <span style="font-weight:400;color:#475569;">{item.category}</span></div>
                <div class="fb-detail">{item.detail}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    st.markdown(
        """
        <div class="hero-box">
            <h1>AI-Powered Resume Analyzer</h1>
            <p>Parse PDF resumes with PyPDF2 and run Scikit-Learn TF-IDF & NLP diagnostics for role fit, skill gaps, and ATS-ready feedback.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("1. Resume Input")
        input_mode = st.radio(
            "Choose input source",
            ["Upload PDF Resume", "Paste Resume Text", "Try Sample Resume"],
            index=0,
        )

        uploaded_pdf = None
        pasted_text = ""
        if input_mode == "Upload PDF Resume":
            uploaded_pdf = st.file_uploader(
                "Upload a text-based PDF resume",
                type=["pdf"],
                help="Supports single and multi-page text PDFs.",
            )
        elif input_mode == "Paste Resume Text":
            pasted_text = st.text_area(
                "Paste full resume text",
                height=220,
                placeholder="Paste your resume content here...",
            )
        else:
            st.info("Loaded built-in sample B.Tech CSE resume for instant demo.")

        st.divider()
        st.header("2. Target Role / Job Description")
        target_mode = st.radio(
            "Compare resume against",
            ["Target Role Profile", "Custom Job Description"],
            index=0,
        )

        selected_role = "Java & Backend Developer"
        custom_jd = ""
        if target_mode == "Target Role Profile":
            selected_role = st.selectbox(
                "Target Role",
                list(ROLE_PROFILES.keys()),
                index=0,
            )
            with st.expander("Role Core Skills"):
                _render_pills(
                    ROLE_PROFILES[selected_role].core_skills,
                    "pill-neutral",
                    "None",
                )
        else:
            use_sample_jd = st.checkbox("Prefill with sample Java Backend JD", value=True)
            custom_jd = st.text_area(
                "Paste Job Description",
                value=SAMPLE_JOB_DESCRIPTION if use_sample_jd else "",
                height=200,
                placeholder="Paste the job requirements and responsibilities...",
            )

        st.divider()
        st.caption("Engine: PyPDF2 + Scikit-Learn TF-IDF Cosine Similarity + NLP Bullet Audit")

    # Resolve resume text
    raw_text = ""
    page_count = 1
    if input_mode == "Upload PDF Resume":
        if uploaded_pdf is None:
            st.info(
                "Upload a PDF resume from the sidebar, or switch to **Try Sample Resume** "
                "to explore the full analysis dashboard immediately."
            )
            return
        try:
            raw_text, page_count = extract_text_from_pdf(uploaded_pdf)
        except ValueError as err:
            st.error(str(err))
            return
    elif input_mode == "Paste Resume Text":
        if not pasted_text.strip():
            st.info("Paste your resume text in the sidebar to run the analysis.")
            return
        raw_text = pasted_text.strip()
    else:
        raw_text = SAMPLE_RESUME_TEXT

    parsed = parse_resume_text(raw_text, page_count=page_count)
    result = analyze_resume(
        parsed=parsed,
        target_role=selected_role if target_mode == "Target Role Profile" else None,
        custom_jd=custom_jd if target_mode == "Custom Job Description" else None,
    )

    # Candidate profile strip
    c = result.parsed.contact
    info_cols = st.columns(5)
    info_cols[0].metric("Candidate", c.name or "Not detected")
    info_cols[1].metric("Email", c.email or "Missing")
    info_cols[2].metric("Phone", c.phone or "Missing")
    info_cols[3].metric("Word Count", f"{result.parsed.word_count} words")
    info_cols[4].metric("Pages", f"{result.parsed.page_count} page(s)")

    links = []
    if c.github:
        links.append(f"GitHub: `{c.github}`")
    if c.linkedin:
        links.append(f"LinkedIn: `{c.linkedin}`")
    if links:
        st.caption(" · ".join(links) + f" · Target: **{result.target_label}**")
    else:
        st.caption(f"Target: **{result.target_label}**")

    # KPI Score Row
    s = result.scores
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        _render_kpi_card("Overall ATS Score", f"{s.overall_score}/100", f"Grade: {s.grade}")
    with k2:
        _render_kpi_card(
            "Keyword & Role Fit",
            f"{s.keyword_alignment_score}/100",
            f"TF-IDF Cosine: {result.raw_tfidf_cosine:.2f}",
        )
    with k3:
        _render_kpi_card(
            "Section Completeness",
            f"{s.section_completeness_score}/100",
            f"{len(result.parsed.sections)} sections detected",
        )
    with k4:
        _render_kpi_card(
            "Impact & Action Verbs",
            f"{s.impact_score}/100",
            f"{result.bullet_audit.quantified_count}/{result.bullet_audit.total_bullets} quantified bullets",
        )

    st.write("")
    tab_overview, tab_skills, tab_audit, tab_roles, tab_export = st.tabs(
        [
            "Overview & Feedback",
            "Skills & Keyword Gap",
            "Sections & Bullet Audit",
            "Role Fit Comparison",
            "Export Report",
        ]
    )

    with tab_overview:
        left, right = st.columns([1.2, 1])
        with left:
            st.subheader("Prioritized Improvement Roadmap")
            _render_feedback_list(result)
        with right:
            st.subheader("Score Breakdown")
            breakdown_items = [
                ("Keyword & Role Alignment (35%)", s.keyword_alignment_score),
                ("Section Completeness (25%)", s.section_completeness_score),
                ("Impact & Action Verbs (25%)", s.impact_score),
                ("Formatting & Readability (15%)", s.formatting_score),
            ]
            for label, val in breakdown_items:
                st.write(f"**{label}** — {val}/100")
                st.progress(val / 100.0)

            st.subheader("Detected Resume Sections")
            if result.parsed.sections:
                _render_pills(
                    [sec.title() for sec in result.parsed.sections.keys()],
                    "pill-neutral",
                    "No sections detected",
                )
            else:
                st.warning("No standard section headers detected.")

    with tab_skills:
        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader(f"Matched Target Skills ({len(result.matched_target_skills)})")
            _render_pills(
                result.matched_target_skills,
                "pill-match",
                "No direct skill matches found for this target.",
            )
            st.subheader(f"Missing Target Skills ({len(result.missing_target_skills)})")
            _render_pills(
                result.missing_target_skills,
                "pill-missing",
                "Great! All core target skills were found in your resume.",
            )
            if result.missing_jd_keywords:
                st.subheader("Missing High-Signal TF-IDF Terms")
                _render_pills(
                    result.missing_jd_keywords,
                    "pill-missing",
                    "No major missing keywords.",
                )

        with col_b:
            st.subheader("Top TF-IDF Weighted Resume Keywords")
            if result.top_resume_keywords:
                kw_df = pd.DataFrame(
                    result.top_resume_keywords, columns=["Keyword", "TF-IDF Weight"]
                ).set_index("Keyword")
                st.bar_chart(kw_df)
            else:
                st.caption("Insufficient text for TF-IDF keyword extraction.")

        st.divider()
        st.subheader(f"All Extracted Skills by Category ({len(result.all_extracted_skills)} total)")
        if result.extracted_skills_by_category:
            cat_cols = st.columns(2)
            for idx, (category, skills) in enumerate(result.extracted_skills_by_category.items()):
                with cat_cols[idx % 2]:
                    st.markdown(f"**{category}**")
                    _render_pills(skills, "pill-neutral", "None")
        else:
            st.info("No canonical technical skills detected from the taxonomy.")

    with tab_audit:
        ba = result.bullet_audit
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Bullets", ba.total_bullets)
        m2.metric("Action Verb Start", ba.action_verb_count)
        m3.metric("Quantified Bullets", ba.quantified_count)
        m4.metric("Weak Phrases", ba.weak_phrase_count)

        col_l, col_r = st.columns(2)
        with col_l:
            st.subheader("Bullets Missing Measurable Metrics")
            if ba.bullets_needing_metrics:
                for b in ba.bullets_needing_metrics[:8]:
                    st.markdown(f"- {b}")
            else:
                st.success("All detected bullets include measurable numbers or metrics.")

            if ba.bullets_with_weak_phrasing:
                st.subheader("Bullets With Weak / Passive Phrasing")
                for b in ba.bullets_with_weak_phrasing:
                    st.warning(b)

        with col_r:
            st.subheader("Parsed Sections Content")
            for sec_name, sec_body in result.parsed.sections.items():
                with st.expander(sec_name.title(), expanded=(sec_name == "summary")):
                    st.text(sec_body)

            with st.expander("Raw Extracted Text"):
                st.text(result.parsed.cleaned_text)

    with tab_roles:
        st.subheader("Multi-Role Fit Comparison (Scikit-Learn TF-IDF + Skill Overlap)")
        role_rows = [
            {
                "Role": r.role_name,
                "Overall Fit": r.fit_score,
                "Skill Match (%)": r.skill_match_pct,
                "TF-IDF Similarity (%)": r.tfidf_similarity_pct,
                "Matched Core Skills": ", ".join(r.matched_core_skills) or "None",
                "Missing Core Skills": ", ".join(r.missing_core_skills) or "None",
            }
            for r in result.role_rankings
        ]
        role_df = pd.DataFrame(role_rows)
        st.bar_chart(role_df.set_index("Role")[["Overall Fit", "Skill Match (%)"]])
        st.dataframe(role_df, use_container_width=True, hide_index=True)

    with tab_export:
        st.subheader("Download Structured Analysis Report")
        md_report = result.to_markdown()
        json_report = json.dumps(result.to_dict(), indent=2)

        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                label="Download Markdown Report (.md)",
                data=md_report,
                file_name="resume_analysis_report.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with d2:
            st.download_button(
                label="Download JSON Analysis (.json)",
                data=json_report,
                file_name="resume_analysis_report.json",
                mime="application/json",
                use_container_width=True,
            )

        with st.expander("Preview Markdown Report", expanded=True):
            st.markdown(md_report)


if __name__ == "__main__":
    main()
