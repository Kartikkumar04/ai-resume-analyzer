# AI-Powered Resume Analyzer

An interactive **Streamlit** web application that parses uploaded PDF resumes using **PyPDF2** and applies **Scikit-Learn (TF-IDF + Cosine Similarity)** and rule-enhanced NLP to extract skills, evaluate bullet-point impact, benchmark multi-role fit, and generate structured improvement feedback.

## Features

- **PDF & Text Parsing (`PyPDF2`)**: Extracts text from single or multi-page PDFs (with graceful handling for encrypted/empty files), plus direct text paste and a one-click sample resume mode.
- **Contact & Section Segmentation**: Automatically detects candidate name, email, phone, GitHub, LinkedIn, and standard resume sections (`Summary`, `Skills`, `Experience`, `Projects`, `Education`, `Certifications`).
- **Scikit-Learn NLP & Role Alignment**:
  - Computes **TF-IDF (1–2 n-grams) Cosine Similarity** against built-in role profiles or any pasted Job Description.
  - Extracts top weighted resume keywords and surfaces missing high-signal terms from target JDs.
  - Ranks fit across 6 engineering roles (`Java & Backend Developer`, `Python & AI/ML Engineer`, `Full-Stack Web Developer`, `Data Analyst`, `Frontend Developer`, `DevOps & Cloud Engineer`).
- **Bullet & Impact Audit**: Checks bullets for strong engineering action verbs, quantified outcomes/metrics, and passive phrasing.
- **Structured Feedback & Export**: Produces prioritized recommendations (`Critical`, `High`, `Medium`, `Strength`) and downloadable `.md` / `.json` reports.

## Project Structure

```text
ai-resume-analyzer/
├── app.py                  # Streamlit web application
├── requirements.txt        # Python dependencies
├── README.md
├── src/
│   ├── __init__.py
│   ├── analyzer.py         # Scikit-Learn TF-IDF, skill-gap, bullet audit & scoring
│   ├── parser.py           # PyPDF2 PDF extractor & section/contact parser
│   ├── roles.py            # Categorized skill taxonomy & role profiles
│   └── sample_data.py      # Built-in sample resume, sample JD & minimal PDF builder
└── tests/
    └── test_analyzer.py    # Unit tests (pytest)
```

## Setup & Run Locally

```powershell
# 1. Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# 2. (If needed) install dependencies
pip install -r requirements.txt

# 3. Run unit tests
pytest

# 4. Launch the Streamlit app
streamlit run app.py
```
