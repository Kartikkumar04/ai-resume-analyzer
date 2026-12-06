"""Curated technical skill taxonomy and target role profiles."""

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class RoleProfile:
    """Reference role definition used for TF-IDF matching and skill-gap analysis."""

    name: str
    description: str
    core_skills: List[str]
    nice_to_have_skills: List[str]


# Categorized canonical skills -> list of lowercase matching patterns/aliases
SKILL_TAXONOMY: Dict[str, Dict[str, List[str]]] = {
    "Programming Languages": {
        "Java": ["java"],
        "Python": ["python"],
        "JavaScript": ["javascript", "js", "es6"],
        "TypeScript": ["typescript", "ts"],
        "SQL": ["sql"],
        "C++": ["c++", "cpp"],
        "C": ["c language"],
        "Go": ["golang", "go language"],
        "HTML5": ["html5", "html"],
        "CSS3": ["css3", "css"],
    },
    "Backend & Frameworks": {
        "Spring Boot": ["spring boot", "springboot"],
        "Spring Framework": ["spring framework", "spring mvc"],
        "JDBC": ["jdbc"],
        "JPA/Hibernate": ["jpa", "hibernate", "jpa/hibernate"],
        "REST APIs": ["rest api", "rest apis", "restful", "restful api", "restful apis"],
        "Node.js": ["node.js", "nodejs"],
        "Express.js": ["express.js", "expressjs", "express"],
        "Django": ["django"],
        "Flask": ["flask"],
        "FastAPI": ["fastapi"],
        "Microservices": ["microservices", "microservice"],
        "Java Swing": ["java swing", "swing"],
    },
    "Frontend & UI": {
        "React": ["react", "reactjs", "react.js"],
        "Next.js": ["next.js", "nextjs"],
        "Angular": ["angular"],
        "Vue.js": ["vue.js", "vuejs", "vue"],
        "Tailwind CSS": ["tailwind", "tailwindcss"],
        "Streamlit": ["streamlit"],
    },
    "Databases": {
        "MySQL": ["mysql"],
        "PostgreSQL": ["postgresql", "postgres"],
        "MongoDB": ["mongodb", "mongo"],
        "Redis": ["redis"],
        "SQLite": ["sqlite"],
        "Oracle DB": ["oracle db", "oracle"],
    },
    "Data Science & AI/ML": {
        "Scikit-Learn": ["scikit-learn", "sklearn", "scikit learn"],
        "Pandas": ["pandas"],
        "NumPy": ["numpy"],
        "NLP": ["nlp", "natural language processing"],
        "PyPDF2": ["pypdf2", "pypdf"],
        "TensorFlow": ["tensorflow"],
        "PyTorch": ["pytorch"],
        "Feature Engineering": ["feature engineering"],
        "Predictive Modeling": ["predictive modeling", "predictive analytics"],
        "Data Preprocessing": ["data preprocessing", "data cleaning"],
        "Machine Learning": ["machine learning", "ml"],
        "Deep Learning": ["deep learning"],
        "Power BI": ["power bi"],
        "Tableau": ["tableau"],
        "Matplotlib": ["matplotlib"],
        "Seaborn": ["seaborn"],
    },
    "Architecture & Practices": {
        "OOP": ["object-oriented programming", "oop", "object oriented programming"],
        "DAO Architecture": ["dao architecture", "dao", "model-dao-ui"],
        "MVC": ["mvc", "model-view-controller"],
        "Data Structures & Algorithms": ["data structures", "algorithms", "dsa"],
        "Unit Testing": ["unit testing", "junit", "pytest"],
        "CRUD": ["crud"],
        "System Design": ["system design"],
        "Agile/Scrum": ["agile", "scrum"],
    },
    "Developer Tools & DevOps": {
        "Git": ["git"],
        "GitHub": ["github"],
        "Docker": ["docker"],
        "Kubernetes": ["kubernetes", "k8s"],
        "AWS": ["aws", "amazon web services"],
        "CI/CD": ["ci/cd", "github actions", "jenkins"],
        "Linux": ["linux"],
        "IntelliJ IDEA": ["intellij idea", "intellij"],
        "VS Code": ["visual studio code", "vs code", "vscode"],
        "MySQL Workbench": ["mysql workbench"],
        "Postman": ["postman"],
        "Maven/Gradle": ["maven", "gradle"],
    },
}


ROLE_PROFILES: Dict[str, RoleProfile] = {
    "Java & Backend Developer": RoleProfile(
        name="Java & Backend Developer",
        description=(
            "Entry-level or junior Java Backend Developer building scalable, database-driven "
            "applications and REST APIs using Java, Object-Oriented Programming (OOP), Spring Boot, "
            "JDBC, JPA/Hibernate, DAO Architecture, MySQL or PostgreSQL, SQL, Git, GitHub, "
            "Unit Testing (JUnit), Docker, and clean backend engineering principles."
        ),
        core_skills=[
            "Java",
            "OOP",
            "SQL",
            "MySQL",
            "JDBC",
            "Spring Boot",
            "REST APIs",
            "JPA/Hibernate",
            "Git",
            "GitHub",
        ],
        nice_to_have_skills=[
            "DAO Architecture",
            "Docker",
            "Unit Testing",
            "Maven/Gradle",
            "Postman",
            "PostgreSQL",
            "Microservices",
            "Data Structures & Algorithms",
        ],
    ),
    "Python & AI/ML Engineer": RoleProfile(
        name="Python & AI/ML Engineer",
        description=(
            "Applied AI/ML and Python Developer focused on data preprocessing, feature engineering, "
            "NLP, predictive modeling, and interactive ML applications using Python, Scikit-Learn, "
            "Pandas, NumPy, Streamlit, PyTorch or TensorFlow, SQL, REST APIs, and Git."
        ),
        core_skills=[
            "Python",
            "Scikit-Learn",
            "Pandas",
            "Machine Learning",
            "Data Preprocessing",
            "Feature Engineering",
            "NLP",
            "Git",
        ],
        nice_to_have_skills=[
            "NumPy",
            "Streamlit",
            "FastAPI",
            "Docker",
            "PyTorch",
            "TensorFlow",
            "SQL",
            "Predictive Modeling",
        ],
    ),
    "Full-Stack Web Developer": RoleProfile(
        name="Full-Stack Web Developer",
        description=(
            "Full-Stack Software Engineer developing responsive frontends and reliable backend "
            "services with JavaScript, TypeScript, React or Angular, HTML5, CSS3, Node.js or "
            "Spring Boot or Django, REST APIs, SQL/NoSQL databases (MySQL, PostgreSQL, MongoDB), "
            "Git, and Docker."
        ),
        core_skills=[
            "JavaScript",
            "HTML5",
            "CSS3",
            "React",
            "REST APIs",
            "SQL",
            "Git",
            "GitHub",
        ],
        nice_to_have_skills=[
            "TypeScript",
            "Node.js",
            "Spring Boot",
            "PostgreSQL",
            "MySQL",
            "MongoDB",
            "Docker",
            "Tailwind CSS",
        ],
    ),
    "Data Analyst": RoleProfile(
        name="Data Analyst",
        description=(
            "Data Analyst skilled in cleaning, transforming, and analyzing structured datasets to "
            "generate actionable business insights using SQL, Python, Pandas, NumPy, data visualization "
            "(Power BI, Tableau, Matplotlib, Seaborn), predictive analytics, and MySQL or PostgreSQL."
        ),
        core_skills=[
            "SQL",
            "Python",
            "Pandas",
            "Data Preprocessing",
            "Predictive Modeling",
            "MySQL",
        ],
        nice_to_have_skills=[
            "NumPy",
            "Power BI",
            "Tableau",
            "Matplotlib",
            "Seaborn",
            "Scikit-Learn",
            "Git",
        ],
    ),
    "Frontend Developer": RoleProfile(
        name="Frontend Developer",
        description=(
            "Frontend Engineer crafting accessible, responsive web interfaces using HTML5, CSS3, "
            "JavaScript, TypeScript, React or Next.js, Tailwind CSS, REST API integration, state "
            "management, Git, and automated UI testing."
        ),
        core_skills=[
            "HTML5",
            "CSS3",
            "JavaScript",
            "React",
            "Git",
            "GitHub",
        ],
        nice_to_have_skills=[
            "TypeScript",
            "Next.js",
            "Tailwind CSS",
            "REST APIs",
            "Unit Testing",
            "VS Code",
        ],
    ),
    "DevOps & Cloud Engineer": RoleProfile(
        name="DevOps & Cloud Engineer",
        description=(
            "DevOps and Cloud Engineer automating build, test, and deployment pipelines with Linux, "
            "Docker, Kubernetes, CI/CD, Git, GitHub, AWS, Python scripting, and system observability."
        ),
        core_skills=[
            "Linux",
            "Docker",
            "Git",
            "GitHub",
            "CI/CD",
            "Python",
        ],
        nice_to_have_skills=[
            "Kubernetes",
            "AWS",
            "REST APIs",
            "SQL",
            "Microservices",
        ],
    ),
}
