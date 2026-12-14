# Internship Finder

A live web-agent tool that discovers, extracts, ranks, and re-verifies student internships from real company career pages, ATS boards, and job platforms—with verbatim proof quotes for every extracted field.

## Problem

Students searching for internships face stale listings, aggregator spam, vague eligibility requirements, and broken apply links. Scraping a single job board misses official company career pages, while naive LLM summaries hallucinate stipends, deadlines, and batch eligibility.

This app runs an end-to-end live web pipeline that:
- Searches across official career sites, employer ATS boards (Greenhouse, Lever, Ashby, Workday, SmartRecruiters), and public job platforms.
- Enforces verbatim quote verification against the fetched page text before keeping any extracted field.
- Scores and ranks internships against a student's profile and preferences with transparent breakdowns.
- Re-checks shortlisted links live (`ttl=0`, bypassing local cache) to report `open`, `closed`, or `unverified` status before the student clicks apply.

## How to Run

### 1. Prerequisites
- Python 3.11+
- A `TINYFISH_API_KEY` from TinyFish
- At least one LLM API key (`GROQ_API_KEY` and/or `GEMINI_API_KEY`)

### 2. Setup (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env