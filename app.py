import io
import json
import os
from typing import List, Optional

import httpx
import pdfplumber
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from pypdf import PdfReader

from nlp_engine import analyze_resume_nlp, extract_contact_info

load_dotenv()

app = FastAPI(
    title="TalentLens AI — Resume Screening API",
    description="Python + NLP + PDF Parser + Free AI API Resume Screening Backend",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class CandidateAnalysis(BaseModel):
    candidateName: str
    email: Optional[str] = ""
    phone: Optional[str] = ""
    matchScore: int = Field(..., ge=0, le=100)
    summaryVerdict: str
    matchedSkills: List[str]
    missingSkills: List[str]
    redFlags: List[str]
    tailoredInterviewQuestions: List[str] = Field(..., min_length=3, max_length=3)


class AnalyzeRequest(BaseModel):
    job_description: str
    resume_text: str
    filename: Optional[str] = "resume.pdf"
    provider: Optional[str] = "local"  # "local" | "gemini" | "groq" | "openrouter"
    api_key: Optional[str] = None


SYSTEM_PROMPT = """You are an expert recruiter and ATS analyzer across any industry.
Compare the candidate's resume text against the Job Description.
Return ONLY valid JSON (no markdown fences, no commentary) matching this exact schema:
{
  "candidateName": "Full Name",
  "email": "candidate@email.com or empty string",
  "phone": "phone number or empty string",
  "matchScore": 85,
  "summaryVerdict": "2-3 sentence objective hiring verdict.",
  "matchedSkills": ["Skill or Requirement 1", "Skill or Requirement 2"],
  "missingSkills": ["Missing Requirement 1"],
  "redFlags": ["Any employment gaps, job hopping, or missing core requirements"],
  "tailoredInterviewQuestions": [
    "Question 1 probing a specific project or gap",
    "Question 2 probing domain depth",
    "Question 3 probing execution or behavioral fit"
  ]
}"""


def normalize_analysis(raw: dict, resume_text: str, filename: str) -> dict:
    contact = extract_contact_info(resume_text, filename)
    questions = [str(q) for q in (raw.get("tailoredInterviewQuestions") or []) if str(q).strip()]
    defaults = [
        "Walk through your most relevant project or initiative and how you measured its impact.",
        "Which requirement in this role would be your biggest learning curve, and how would you ramp up?",
        "Describe a time you had to balance tight deadlines against quality or compliance standards.",
    ]
    while len(questions) < 3:
        questions.append(defaults[len(questions)])

    try:
        score = int(round(float(raw.get("matchScore", 0))))
    except (TypeError, ValueError):
        score = 0
    score = max(0, min(100, score))

    return {
        "candidateName": str(raw.get("candidateName") or contact["name"]).strip() or contact["name"],
        "email": str(raw.get("email") or contact["email"] or "").strip(),
        "phone": str(raw.get("phone") or contact["phone"] or "").strip(),
        "matchScore": score,
        "summaryVerdict": str(raw.get("summaryVerdict") or "Analysis completed.").strip(),
        "matchedSkills": [str(s) for s in (raw.get("matchedSkills") or []) if str(s).strip()],
        "missingSkills": [str(s) for s in (raw.get("missingSkills") or []) if str(s).strip()],
        "redFlags": [str(f) for f in (raw.get("redFlags") or []) if str(f).strip()],
        "tailoredInterviewQuestions": questions[:3],
    }


def _extract_provider_error(resp: httpx.Response, provider: str) -> str:
    try:
        data = resp.json()
        err = data.get("error", {})
        if isinstance(err, dict) and err.get("message"):
            return f"{provider} HTTP {resp.status_code}: {err['message'][:180]}"
    except Exception:
        pass
    return f"{provider} HTTP {resp.status_code}: {resp.text[:160]}"


def _parse_llm_json(raw: str) -> dict:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        if "```" in cleaned:
            cleaned = cleaned.rsplit("```", 1)[0]
    return json.loads(cleaned.strip())


async def call_free_llm(provider: str, api_key: str, jd: str, resume_text: str) -> dict:
    # Keep prompt within free-tier TPM limits (e.g., Groq 6k-12k TPM) even for multi-page PDFs
    jd_trimmed = jd.strip()[:6000]
    resume_trimmed = resume_text.strip()[:12000]
    user_prompt = f"JOB DESCRIPTION:\n{jd_trimmed}\n\nRESUME TEXT:\n{resume_trimmed}"

    async with httpx.AsyncClient(timeout=45.0) as client:
        if provider == "gemini":
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
            payload = {
                "contents": [{"parts": [{"text": f"{SYSTEM_PROMPT}\n\n{user_prompt}"}]}],
                "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2},
            }
            resp = await client.post(url, json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(_extract_provider_error(resp, "Gemini"))
            raw = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
            return _parse_llm_json(raw)

        elif provider == "groq":
            url = "https://api.groq.com/openai/v1/chat/completions"
            headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
            # Try 70B first; if rate/payload-limited on free tier, retry with 8B-instant
            for idx, model in enumerate(["llama-3.3-70b-versatile", "llama-3.1-8b-instant"]):
                payload = {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    "response_format": {"type": "json_object"},
                    "temperature": 0.2,
                }
                resp = await client.post(url, headers=headers, json=payload)
                if resp.status_code in (413, 429) and idx == 0:
                    continue
                if resp.status_code >= 400:
                    raise RuntimeError(_extract_provider_error(resp, "Groq"))
                raw = resp.json()["choices"][0]["message"]["content"]
                return _parse_llm_json(raw)
            raise RuntimeError("Groq HTTP 429: Free-tier rate limit exceeded.")

        elif provider == "openrouter":
            url = "https://openrouter.ai/api/v1/chat/completions"
            headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
            payload = {
                "model": "meta-llama/llama-3.3-70b-instruct:free",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.2,
            }
            resp = await client.post(url, headers=headers, json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(_extract_provider_error(resp, "OpenRouter"))
            raw = resp.json()["choices"][0]["message"]["content"]
            return _parse_llm_json(raw)

        else:
            raise ValueError(f"Unsupported provider: {provider}")


@app.get("/", response_class=HTMLResponse)
async def serve_dashboard():
    index_path = os.path.join(os.path.dirname(__file__), "index.html")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return HTMLResponse(f.read())
    return HTMLResponse("<h1>TalentLens AI Backend Running</h1><p>Place index.html in the root directory.</p>")


@app.get("/api/config")
async def get_config():
    """Report which LLM providers have server-side keys configured in .env without exposing secrets."""
    return {
        "backend": "fastapi",
        "configuredProviders": {
            "local": True,
            "gemini": bool(os.getenv("GEMINI_API_KEY", "").strip()),
            "groq": bool(os.getenv("GROQ_API_KEY", "").strip()),
            "openrouter": bool(os.getenv("OPENROUTER_API_KEY", "").strip()),
        },
    }


@app.post("/api/parse-pdf")
async def parse_pdf(file: UploadFile = File(...)):
    filename = file.filename or "resume.pdf"
    lower_name = filename.lower()
    content = await file.read()

    if lower_name.endswith((".txt", ".md")):
        text = content.decode("utf-8", errors="replace").strip()
        return {"filename": filename, "pages": 1, "text": text}

    if not lower_name.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF, TXT, or MD files are supported.")

    pages = 0
    text = ""
    try:
        reader = PdfReader(io.BytesIO(content))
        pages = len(reader.pages)
        text = "\n".join(page.extract_text() or "" for page in reader.pages).strip()
    except Exception:
        text = ""

    # Fallback to pdfplumber for complex layouts or PDFs where pypdf returns empty text
    if not text:
        try:
            with pdfplumber.open(io.BytesIO(content)) as pdf:
                pages = len(pdf.pages)
                text = "\n".join(page.extract_text() or "" for page in pdf.pages).strip()
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Could not extract text from PDF: {exc}")

    return {"filename": filename, "pages": pages, "text": text}


@app.post("/api/analyze", response_model=CandidateAnalysis)
async def analyze_candidate(req: AnalyzeRequest):
    if not req.job_description.strip() or not req.resume_text.strip():
        raise HTTPException(status_code=400, detail="Both job_description and resume_text are required.")

    provider = (req.provider or "local").lower()
    api_key = (req.api_key or "").strip() or os.getenv(f"{provider.upper()}_API_KEY", "").strip()

    if provider != "local" and api_key:
        try:
            result = await call_free_llm(provider, api_key, req.job_description, req.resume_text)
            normalized = normalize_analysis(result, req.resume_text, req.filename or "resume.pdf")
            return CandidateAnalysis(**normalized)
        except Exception as exc:
            fallback = analyze_resume_nlp(req.job_description, req.resume_text, req.filename or "resume.pdf")
            fallback["redFlags"].append(f"LLM API fallback ({exc}); scored via Python NLP.")
            return CandidateAnalysis(**fallback)

    result = analyze_resume_nlp(req.job_description, req.resume_text, req.filename or "resume.pdf")
    return CandidateAnalysis(**result)
