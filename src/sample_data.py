"""Sample resume, sample job description, and minimal PDF helper for demos/tests."""

from typing import List


SAMPLE_RESUME_TEXT = """KARTIK KUMAR
Java & Software Developer
Hamirpur, Himachal Pradesh, India | +91 9882120401 | thekartikkumar04@gmail.com
GitHub: github.com/Kartikkumar04 | LinkedIn: linkedin.com/in/kartik-kumar-1b2b19256

PROFILE SUMMARY
B.Tech Computer Science and Engineering student (graduating 2027, 8.4 CGPA) targeting entry-level Java and Software Developer roles. Experienced in building database-driven Java applications using OOP, JDBC, MySQL, and Model-DAO-UI architecture, alongside Python-based data preprocessing and machine learning projects. Currently expanding backend engineering skills in Spring Boot, REST APIs, and JPA/Hibernate.

TECHNICAL SKILLS
Languages: Java, SQL, Python, JavaScript
Java & Web Technologies: Object-Oriented Programming (OOP), JDBC, DAO Architecture, MySQL, Java Swing, HTML5, CSS3
Data & Machine Learning: Pandas, Scikit-Learn, Streamlit, PyPDF2, Predictive Modeling, Feature Engineering, NLP
Developer Tools: Git, GitHub, IntelliJ IDEA, Visual Studio Code, MySQL Workbench
Currently Learning: Spring Boot, REST APIs, JPA/Hibernate, Docker

INTERNSHIP EXPERIENCE
Java Developer Intern | Sortiq Solutions Pvt. Ltd. | Jul 2026 - Aug 2026 (45 Days)
- Engineered a multi-module University Management System desktop application in Java using layered Model, DAO, and UI architecture for clean separation of concerns.
- Designed relational MySQL database interactions via JDBC using PreparedStatement for parameterized queries across student, faculty, department, course, and attendance modules.
- Implemented role-based login authentication and automated student login credential generation during registration workflows.

AI/ML & Python Intern | Pisoft Informatics, Mohali | 2025 (45 Days)
- Cleaned, structured, and preprocessed datasets in Python as part of an applied artificial intelligence internship.
- Built and evaluated machine learning workflows in Python for predictive analytics tasks.

TECHNICAL PROJECTS
CPUH ERP - University Management System | github.com/Kartikkumar04/cpuh-erp-ums | Internship Project
Technologies: Java, Java Swing, JDBC, MySQL
- Built a role-based ERP application supporting student, faculty, department, and course administration with full CRUD functionality.
- Implemented course selection workflows, database-backed attendance tracking, and student attendance percentage calculation.

AI-Powered Resume Analyzer | github.com/Kartikkumar04/ai-resume-analyzer | 5th Semester
Technologies: Python, Streamlit, PyPDF2, Scikit-Learn
- Developed an interactive Streamlit web application that parses uploaded PDF resumes using PyPDF2.
- Applied Scikit-Learn to extract skills, keywords, and technical details from resumes and generate structured improvement feedback.

Machine Learning Car Price Predictor | github.com/Kartikkumar04/car-price-predictor | Academic Project
Technologies: Python, Scikit-Learn, Pandas
- Performed data preprocessing and feature engineering on automotive pricing datasets using Pandas.
- Trained and evaluated a Scikit-Learn regression model to estimate car prices across vehicle attributes.

EDUCATION
B.Tech in Computer Science and Engineering | Career Point University, Hamirpur | Expected 2027 | CGPA: 8.4 / 10
Relevant Coursework: Data Structures & Algorithms, Object-Oriented Programming, Database Management Systems, Machine Learning Fundamentals
Diploma in Computer Applications (DMCA) | Spectrum Academy of Computer Science | 2022 - 2023
"""

SAMPLE_JOB_DESCRIPTION = """Junior Java Backend Developer
We are seeking an entry-level Java Backend Developer to build and maintain scalable RESTful services and relational database workflows.

Required Qualifications:
- Strong proficiency in Core Java, Object-Oriented Programming (OOP), and Data Structures & Algorithms.
- Hands-on experience with SQL, MySQL or PostgreSQL, JDBC, and Spring Boot / JPA / Hibernate.
- Familiarity with designing REST APIs, unit testing (JUnit), Git, and GitHub workflows.
- Exposure to Docker, Postman, and Agile development practices is a plus.
"""


def build_minimal_pdf(lines: List[str]) -> bytes:
    """Create a valid single-page text PDF in pure Python for tests and sample demos."""
    def _escape_pdf_text(value: str) -> str:
        ascii_safe = value.encode("latin-1", "replace").decode("latin-1")
        return ascii_safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    content_ops = ["BT", "/F1 10 Tf", "50 770 Td", "13 TL"]
    for idx, line in enumerate(lines):
        escaped = _escape_pdf_text(line)
        if idx == 0:
            content_ops.append(f"({escaped}) Tj")
        else:
            content_ops.append(f"T* ({escaped}) Tj")
    content_ops.append("ET")
    stream_bytes = "\n".join(content_ops).encode("latin-1")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
        ),
        (
            f"4 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("latin-1")
            + stream_bytes
            + b"\nendstream\nendobj\n"
        ),
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]

    output = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(output))
        output.extend(obj)

    xref_pos = len(output)
    output.extend(f"xref\n0 {len(offsets)}\n".encode("latin-1"))
    output.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode("latin-1"))

    output.extend(
        (
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("latin-1")
    )
    return bytes(output)
