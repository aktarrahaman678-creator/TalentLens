# TalentLens AI — Resume Screening Dashboard

A modern AI Resume Screening dashboard built with **Python (FastAPI)**, **NLP (scikit-learn TF-IDF)**, **PDF parsing (`pdfjs-dist` in-browser + `pypdf` server-side)**, and **Free AI APIs** (Google Gemini, Groq, OpenRouter) with a zero-key local NLP fallback.

## Features
- **In-Browser PDF Parsing**: Extracts text from multiple uploaded PDF resumes simultaneously using `pdfjs-dist`.
- **Strict JSON AI Scoring**: Evaluates each resume against the Job Description and returns:
  - `candidateName`, `matchScore` (0–100), `summaryVerdict`, `matchedSkills`, `missingSkills`, `redFlags`, and `tailoredInterviewQuestions` (3).
- **Ranked Leaderboard & Analytics**: Interactive table sorted by match score, KPI summary cards, and score distribution chart.
- **Slide-Over Detail Drawer**: Full candidate breakdown, **Blind Mode** toggle (masks candidate name & contact info), and one-click **Interview Invite** / **Rejection** email draft exporter.

## Quick Start (Local Python + Dashboard)
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env      # Optional: add a free Gemini, Groq, or OpenRouter key
uvicorn app:app --reload --port 8000
```
Then open `http://localhost:8000` in your browser (or open `index.html` directly).

## Push to GitHub
```bash
git init
git add .
git commit -m "Initial commit: AI Resume Screening Dashboard"
git branch -M main
git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO>.git
git push -u origin main
```
