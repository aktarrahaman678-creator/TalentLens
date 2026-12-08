import re
from typing import Dict, List, Set
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

# Broad multi-domain skill & competency list used as high-signal anchors,
# supplemented by dynamic keyword extraction from any Job Description.
KNOWN_SKILLS = [
    # Software & Data
    "Python", "JavaScript", "TypeScript", "React", "Next.js", "Node.js", "FastAPI", "Django",
    "Flask", "SQL", "PostgreSQL", "MySQL", "MongoDB", "Redis", "Docker", "Kubernetes", "AWS",
    "GCP", "Azure", "Terraform", "TensorFlow", "PyTorch", "Scikit-learn", "NLP", "LLM",
    "LangChain", "RAG", "OpenAI", "Gemini", "Hugging Face", "Git", "CI/CD", "REST API",
    "GraphQL", "Tailwind CSS", "HTML", "CSS", "Java", "Go", "Rust", "C++", "C#", ".NET",
    "Pandas", "NumPy", "Spark", "Airflow", "Snowflake", "dbt", "Tableau", "Power BI",
    "Machine Learning", "Deep Learning", "System Design", "Microservices", "Linux", "Agile",
    # Product, Design & Business
    "Product Management", "Roadmapping", "A/B Testing", "User Research", "Figma", "UI/UX",
    "Wireframing", "Prototyping", "Jira", "Confluence", "Scrum", "Kanban", "Stakeholder Management",
    "Go-to-Market", "Pricing Strategy", "OKRs", "KPIs",
    # Marketing, Sales & Operations
    "SEO", "SEM", "Google Analytics", "HubSpot", "Salesforce", "CRM", "Content Marketing",
    "Copywriting", "Email Marketing", "Paid Social", "Lead Generation", "B2B Sales",
    "Account Management", "Pipeline Management", "Supply Chain", "Logistics", "Procurement",
    "Inventory Management", "Six Sigma", "Lean", "Project Management", "PMP",
    # Finance, Legal & Healthcare
    "Financial Modeling", "Excel", "GAAP", "IFRS", "Forecasting", "Budgeting", "Auditing",
    "QuickBooks", "SAP", "Risk Management", "Compliance", "Contract Negotiation",
    "HIPAA", "EHR", "Epic", "Clinical", "Patient Care", "Triage",
]

# Synonym / alias groups so different phrasings of the same skill still match
SKILL_ALIASES: Dict[str, List[str]] = {
    "Machine Learning": ["ml", "machine-learning", "predictive modeling"],
    "Deep Learning": ["dl", "neural networks", "neural network"],
    "NLP": ["natural language processing", "text mining", "text analytics"],
    "LLM": ["large language model", "large language models", "llms", "genai", "generative ai"],
    "PostgreSQL": ["postgres", "psql"],
    "Kubernetes": ["k8s"],
    "AWS": ["amazon web services", "ec2", "s3", "lambda"],
    "GCP": ["google cloud", "google cloud platform"],
    "Azure": ["microsoft azure"],
    "JavaScript": ["js", "ecmascript", "es6"],
    "TypeScript": ["ts"],
    "Node.js": ["nodejs", "node js"],
    "Next.js": ["nextjs", "next js"],
    "React": ["reactjs", "react.js"],
    "REST API": ["restful", "rest apis", "restful api", "web api"],
    "CI/CD": ["ci cd", "cicd", "github actions", "jenkins", "gitlab ci"],
    "Scikit-learn": ["sklearn", "scikit learn"],
    "Product Management": ["product manager", "product owner", "pm"],
    "Project Management": ["project manager", "program management"],
    "UI/UX": ["ux", "ui", "user experience", "user interface"],
    "Google Analytics": ["ga4", "google analytics 4"],
    "Patient Care": ["bedside care", "clinical care", "direct patient care"],
}

JD_NOISE_WORDS: Set[str] = set(ENGLISH_STOP_WORDS) | {
    "experience", "years", "year", "work", "working", "team", "teams", "role", "position",
    "company", "candidate", "candidates", "looking", "seeking", "ideal", "strong", "ability",
    "skills", "skill", "required", "requirements", "preferred", "responsibilities",
    "qualifications", "including", "build", "building", "develop", "developing", "manage",
    "managing", "support", "supporting", "ensure", "using", "use", "excellent", "good",
    "great", "must", "plus", "bonus", "knowledge", "understanding", "familiarity",
    "proven", "track", "record", "degree", "bachelor", "master", "equivalent", "job",
    "description", "summary", "overview", "apply", "equal", "opportunity", "employer",
    "remote", "hybrid", "onsite", "full", "time", "salary", "benefits", "culture",
    "communicate", "communication", "collaborate", "collaboration", "cross", "functional",
    "detail", "oriented", "self", "motivated", "fast", "paced", "environment", "day",
    "based", "related", "field", "minimum", "least", "etc", "high", "level", "new",
    "active", "department", "licensed", "certified", "hands", "solid", "best", "practices",
    "services", "solutions", "systems", "tools", "processes", "projects", "environment",
    "engineer", "developer", "manager", "specialist", "analyst", "associate", "senior",
    "junior", "lead", "staff", "principal", "intern",
}


def extract_contact_info(text: str, filename: str = "Candidate") -> Dict[str, str]:
    email_match = re.search(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", text)
    phone_match = re.search(
        r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?)?\d{3,4}[\s.-]?\d{4}",
        text,
    )
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    fallback_name = filename.rsplit(".", 1)[0].replace("_", " ").replace("-", " ").strip()
    name = fallback_name.title() if fallback_name else "Candidate"
    for ln in lines[:6]:
        cleaned = re.sub(r"^(name|candidate)\s*:\s*", "", ln, flags=re.IGNORECASE).strip()
        words = cleaned.split()
        if (
            2 <= len(words) <= 4
            and not re.search(r"[@\d|•/\\:;]", cleaned)
            and len(cleaned) < 42
            and not any(w.lower() in {"resume", "curriculum", "vitae", "cv", "profile", "summary"} for w in words)
        ):
            name = cleaned
            break
    return {
        "name": name,
        "email": email_match.group(0) if email_match else "",
        "phone": phone_match.group(0).strip() if phone_match else "",
    }


def normalize_stem(word: str) -> str:
    """Lightweight suffix stripping so related word forms (manage/managing/management, analytics/analyzing) match."""
    w = word.lower().strip()
    if len(w) <= 4:
        return w
    for suffix in (
        "ization", "ational", "fulness", "ousness", "iveness", "ements", "ement",
        "ation", "ition", "ments", "ment", "ness", "ings", "ing", "ytics", "ytic",
        "izing", "yzing", "izers", "yzers", "ics", "ers", "er", "ies", "ied", "ed", "es", "ly", "s",
    ):
        if w.endswith(suffix) and len(w) - len(suffix) >= 4:
            return w[: -len(suffix)]
    return w


def extract_known_skills(text: str) -> List[str]:
    lower = text.lower()
    found = []
    for skill in KNOWN_SKILLS:
        pattern = r"(?<![a-z0-9])" + re.escape(skill.lower()) + r"(?![a-z0-9])"
        matched = bool(re.search(pattern, lower))
        if not matched and skill in SKILL_ALIASES:
            for alias in SKILL_ALIASES[skill]:
                alias_pat = r"(?<![a-z0-9])" + re.escape(alias.lower()) + r"(?![a-z0-9])"
                if re.search(alias_pat, lower):
                    matched = True
                    break
        if matched:
            found.append(skill)
    return found


def extract_jd_keywords(jd_text: str, limit: int = 12) -> List[str]:
    """Extract domain-agnostic key requirements from any Job Description."""
    known = extract_known_skills(jd_text)
    known_lower = {k.lower() for k in known}

    # Pull high-signal unigram terms from JD using TF-IDF weighting
    try:
        vec = TfidfVectorizer(
            stop_words=list(JD_NOISE_WORDS),
            ngram_range=(1, 1),
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9+#.-]{2,}\b",
            max_features=30,
        )
        matrix = vec.fit_transform([jd_text])
        names = vec.get_feature_names_out()
        scores = matrix.toarray()[0]
        ranked = sorted(zip(names, scores), key=lambda x: x[1], reverse=True)
    except ValueError:
        ranked = []

    keywords = list(known)
    seen = set(known_lower)
    extra_added = 0
    max_extra = 6 if known else limit

    for term, _ in ranked:
        if extra_added >= max_extra or len(keywords) >= limit:
            break
        t_clean = term.strip(".- ")
        if len(t_clean) < 3 or t_clean.lower() in seen:
            continue
        # Avoid adding unigrams already covered inside a known multi-word skill
        if any(t_clean.lower() in k for k in seen):
            continue
        seen.add(t_clean.lower())
        keywords.append(t_clean.title() if t_clean.islower() else t_clean)
        extra_added += 1

    return keywords


def term_in_text(term: str, text_lower: str) -> bool:
    pattern = r"(?<![a-z0-9])" + re.escape(term.lower()) + r"(?![a-z0-9])"
    if re.search(pattern, text_lower):
        return True
    if term in SKILL_ALIASES:
        for alias in SKILL_ALIASES[term]:
            alias_pat = r"(?<![a-z0-9])" + re.escape(alias.lower()) + r"(?![a-z0-9])"
            if re.search(alias_pat, text_lower):
                return True
    # Stemmed fallback for single-word domain terms (e.g. "analyzing" matches "analytics"/"analysis")
    if " " not in term and len(term) >= 5:
        stem = normalize_stem(term)
        if len(stem) >= 4 and re.search(r"\b" + re.escape(stem) + r"[a-z]{0,6}\b", text_lower):
            return True
    return False


def detect_red_flags(resume_text: str, missing_skills: List[str], jd_text: str) -> List[str]:
    flags = []
    word_count = len(resume_text.split())
    if word_count < 80:
        flags.append(f"Very brief resume ({word_count} words); limited project or role context provided.")

    years_jd = re.findall(r"(\d+)\+?\s*years?", jd_text.lower())
    years_res = re.findall(r"(\d+)\+?\s*years?", resume_text.lower())
    if years_jd and years_res:
        req_yrs = max(int(y) for y in years_jd)
        cand_yrs = max(int(y) for y in years_res)
        if cand_yrs + 1 < req_yrs:
            flags.append(f"Experience gap: resume mentions {cand_yrs} yrs vs {req_yrs}+ yrs requested.")

    if len(missing_skills) >= 4:
        flags.append(f"Missing {len(missing_skills)} key JD requirements ({', '.join(missing_skills[:3])}).")
    return flags


def analyze_resume_nlp(jd_text: str, resume_text: str, filename: str = "resume.pdf") -> Dict:
    contact = extract_contact_info(resume_text, filename)
    jd_requirements = extract_jd_keywords(jd_text)
    resume_lower = resume_text.lower()

    matched = [req for req in jd_requirements if term_in_text(req, resume_lower)]
    missing = [req for req in jd_requirements if req not in matched]

    # Blended Word + Character-Ngram TF-IDF Cosine Similarity (handles morphological variants)
    try:
        word_vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        word_tfidf = word_vec.fit_transform([jd_text, resume_text])
        word_sim = float(cosine_similarity(word_tfidf[0:1], word_tfidf[1:2])[0][0])

        char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        char_tfidf = char_vec.fit_transform([jd_text.lower(), resume_text.lower()])
        char_sim = float(cosine_similarity(char_tfidf[0:1], char_tfidf[1:2])[0][0])

        cosine_pct = (0.6 * word_sim + 0.4 * char_sim) * 100.0
    except ValueError:
        cosine_pct = 0.0

    req_pct = (len(matched) / len(jd_requirements) * 100.0) if jd_requirements else cosine_pct
    raw_score = int(round(0.75 * req_pct + 0.25 * min(100.0, cosine_pct * 2.2)))
    match_score = max(10, min(98, raw_score))

    if match_score >= 75:
        verdict = (
            f"Strong match ({match_score}/100). Demonstrates solid alignment across "
            f"{len(matched)} key requirements including {', '.join(matched[:3]) or 'relevant domain experience'}."
        )
    elif match_score >= 50:
        verdict = (
            f"Moderate match ({match_score}/100). Covers fundamentals ({', '.join(matched[:3]) or 'general experience'}) "
            f"but lacks direct coverage in {', '.join(missing[:2]) or 'some specialized requirements'}."
        )
    else:
        verdict = (
            f"Low match ({match_score}/100). Significant gaps detected across "
            f"{', '.join(missing[:3]) or 'core role requirements'}."
        )

    red_flags = detect_red_flags(resume_text, missing, jd_text)

    q1 = (
        f"Walk through a real-world initiative where you applied {matched[0]}—what measurable outcomes did you achieve?"
        if matched
        else "Walk through your most impactful project or responsibility and how you measured success."
    )
    q2 = (
        f"This role emphasizes {missing[0]}, which wasn't highlighted on your resume. How would you ramp up on it in your first 30 days?"
        if missing
        else f"How do you handle quality, scalability, or stakeholder trade-offs when working with {matched[-1] if matched else 'core responsibilities'}?"
    )
    q3 = "Describe a time you had to balance tight deadlines against quality or compliance standards."

    return {
        "candidateName": contact["name"],
        "email": contact["email"],
        "phone": contact["phone"],
        "matchScore": match_score,
        "summaryVerdict": verdict,
        "matchedSkills": matched,
        "missingSkills": missing,
        "redFlags": red_flags,
        "tailoredInterviewQuestions": [q1, q2, q3],
    }
