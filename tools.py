import os
import json
import hashlib
import requests
from pathlib import Path
from typing import List, Dict
from dotenv import load_dotenv
from langchain_core.tools import tool

load_dotenv()

CACHE_DIR = Path(".cache")
CACHE_DIR.mkdir(exist_ok=True)

@tool
def search_jobs_tool(query: str, num_pages: int = 1) -> List[Dict]:
    """
    Search live job postings via JSearch API for a given role and location query 
    (e.g., 'Data Analyst in Bangalore'). Returns a list of normalized job dictionaries.
    """
    cache_key = hashlib.md5(f"{query}_{num_pages}_v2".encode()).hexdigest()
    cache_file = CACHE_DIR / f"{cache_key}.json"
    
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    api_key = os.getenv("RAPIDAPI_KEY")
    host = "jsearch.p.rapidapi.com"
    url = f"https://{host}/search-v2"
    
    headers = {
        "X-RapidAPI-Key": api_key,
        "X-RapidAPI-Host": host
    }
    params = {
        "query": query,
        "page": "1",
        "num_pages": str(num_pages)
    }

    try:
        resp = requests.get(url, headers=headers, params=params, timeout=15)
        resp.raise_for_status()
        payload = resp.json()
    except Exception as e:
        return [{"error": f"API fetch failed: {str(e)}"}]

    # Safely extract job list from either v1 (list) or v2 (nested dict) payload shapes
    data = payload.get("data", [])
    if isinstance(data, list):
        raw_jobs = data
    elif isinstance(data, dict):
        raw_jobs = (
            data.get("jobs")
            or data.get("results")
            or data.get("data")
            or next((v for v in data.values() if isinstance(v, list)), [])
        )
    else:
        raw_jobs = []

    if not raw_jobs:
        print("   [Debug] JSearch v2 payload keys:", list(payload.keys()), 
              "data keys:" if isinstance(data, dict) else type(data),
              list(data.keys()) if isinstance(data, dict) else "")

    normalized = []
    for j in raw_jobs:
        if not isinstance(j, dict):
            continue
        normalized.append({
            "job_id": j.get("job_id") or j.get("id"),
            "title": j.get("job_title") or j.get("title"),
            "company": j.get("employer_name") or j.get("company_name") or j.get("company"),
            "location": j.get("job_location") or f"{j.get('job_city', '')}, {j.get('job_country', '')}".strip(", "),
            "is_remote": j.get("job_is_remote", False),
            "posted_at": j.get("job_posted_at_datetime_utc") or j.get("posted_at"),
            "min_salary": j.get("job_min_salary") or j.get("min_salary"),
            "max_salary": j.get("job_max_salary") or j.get("max_salary"),
            "salary_currency": j.get("job_salary_currency") or j.get("salary_currency"),
            "salary_period": j.get("job_salary_period") or j.get("salary_period"),
            "description": (j.get("job_description") or j.get("description") or "")[:3000]
        })

    if normalized:
        cache_file.write_text(json.dumps(normalized, indent=2), encoding="utf-8")
        
    return normalized

def deduplicate_postings(postings: List[Dict]) -> List[Dict]:
    """Removes duplicate postings by job_id or (company, title, location)."""
    seen = set()
    unique = []
    for p in postings:
        if not isinstance(p, dict) or "error" in p:
            continue
        key = p.get("job_id") or (
            (p.get("company") or "").lower().strip(),
            (p.get("title") or "").lower().strip(),
            (p.get("location") or "").lower().strip(),
        )
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique
