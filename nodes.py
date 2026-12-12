import socket
import statistics
import re
from collections import Counter
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.types import interrupt
from state import AgentState, IntakeAssessment, MarketBrief
from tools import search_jobs_tool, deduplicate_postings

load_dotenv()

# Force IPv4 on Windows so httpx/google-genai never hangs on IPv6 connection attempts
_orig_getaddrinfo = socket.getaddrinfo
def _ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    return _orig_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)
socket.getaddrinfo = _ipv4_getaddrinfo

primary_llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", timeout=20, max_retries=3)
fallback_llm = ChatGoogleGenerativeAI(model="gemini-3-flash-preview", timeout=20, max_retries=2)
llm = primary_llm.with_fallbacks([fallback_llm])

intake_llm = primary_llm.with_structured_output(IntakeAssessment).with_fallbacks(
    [fallback_llm.with_structured_output(IntakeAssessment)]
)
brief_llm = primary_llm.with_structured_output(MarketBrief).with_fallbacks(
    [fallback_llm.with_structured_output(MarketBrief)]
)

# Common skill aliases for deterministic deduplication per posting
SKILL_ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL",
    "python": "Python", "sql": "SQL", "excel": "Excel",
    "power bi": "Power BI", "powerbi": "Power BI", "tableau": "Tableau",
    "aws": "AWS", "amazon web services": "AWS",
    "gcp": "GCP", "google cloud": "GCP",
    "azure": "Azure", "spark": "Apache Spark", "pyspark": "Apache Spark",
    "pandas": "Pandas", "numpy": "NumPy", "r": "R",
    "langchain": "LangChain", "langgraph": "LangGraph",
    "docker": "Docker", "kubernetes": "Kubernetes", "k8s": "Kubernetes",
    "react": "React", "node.js": "Node.js", "nodejs": "Node.js",
    "java": "Java", "c++": "C++", "go": "Go", "golang": "Go",
    "snowflake": "Snowflake", "bigquery": "BigQuery", "dbt": "dbt"
}

def intake_node(state: AgentState) -> dict:
    """Extracts role/location and decides whether to pause for clarification."""
    print("-> [1/4] Analyzing request clarity...")
    user_context = state["raw_request"]
    if state.get("user_answers"):
        user_context += f"\nUser clarifications: {state['user_answers']}"

    prompt = (
        "Analyze this hiring market request. Extract the target role and location. "
        "If the role or location is overly broad (e.g. 'Engineer, Texas' without a specific "
        "engineering discipline, or missing location/seniority context), set is_clear=False "
        "and generate 1-3 concise clarifying questions. If the user already answered "
        "clarifications or the request is specific (e.g. 'Data Analyst, Bangalore'), set is_clear=True.\n\n"
        f"Request: {user_context}"
    )
    assessment: IntakeAssessment = intake_llm.invoke(prompt)

    return {
        "role": assessment.role,
        "location": assessment.location,
        "is_clear": assessment.is_clear,
        "clarifying_questions": assessment.clarifying_questions,
        "search_queries": [f"{assessment.role} in {assessment.location}"],
        "retry_count": 0
    }

def clarify_node(state: AgentState) -> dict:
    """Pauses the graph via LangGraph interrupt() to get human input."""
    answers = interrupt({
        "message": "Please clarify a few details to narrow down the talent market search:",
        "questions": state["clarifying_questions"]
    })
    return {
        "user_answers": str(answers),
        "is_clear": True
    }

def fetch_node(state: AgentState) -> dict:
    """Fetches postings via the JSearch @tool, broadening queries if retrying."""
    retry = state.get("retry_count", 0)
    role = state.get("role", "")
    location = state.get("location", "")
    notes = []

    if retry == 0:
        query = f"{role} in {location}"
    elif retry == 1:
        broad_loc = location.split(",")[-1].strip() if "," in location else location
        query = f"{role} jobs {broad_loc}"
        notes.append(f"Retry 1: Broadened query to '{query}' due to low initial volume.")
    else:
        core_role = role.split()[-1] if len(role.split()) > 1 else role
        query = f"{core_role} in {location}"
        notes.append(f"Retry 2: Broadened role keyword to '{query}'.")

    print(f"-> [2/4] Fetching jobs for '{query}' (Attempt {retry + 1})...")
    results = search_jobs_tool.invoke({"query": query, "num_pages": 1})

    errors = [r["error"] for r in results if isinstance(r, dict) and "error" in r]
    if errors:
        notes.extend(errors)

    all_raw = state.get("raw_postings", []) + results
    deduped = deduplicate_postings(all_raw)
    print(f"   Collected {len(deduped)} unique postings so far.")

    return {
        "raw_postings": results,
        "deduped_postings": deduped,
        "retry_count": retry + 1,
        "run_notes": notes
    }

def analyze_batch_node(state: dict) -> dict:
    """Worker node invoked via Send() to analyze a single batch of postings."""
    batch = state.get("batch_postings", [])
    batch_idx = state.get("batch_index", 0)
    print(f"-> [3a/4] Analyzing Batch {batch_idx + 1} ({len(batch)} postings)...")

    companies = Counter(p.get("company") for p in batch if p.get("company"))
    remote_count = sum(1 for p in batch if p.get("is_remote"))

    annual_midpoints = []
    currencies = Counter()
    for p in batch:
        lo, hi = p.get("min_salary"), p.get("max_salary")
        if lo or hi:
            val = ((lo or hi) + (hi or lo)) / 2.0
            period = (p.get("salary_period") or "YEAR").upper()
            if "HOUR" in period:
                val *= 2080
            elif "MONTH" in period:
                val *= 12
            elif "WEEK" in period:
                val *= 52
            annual_midpoints.append(val)
            if p.get("salary_currency"):
                currencies[p["salary_currency"]] += 1

    skill_counts = Counter()
    for p in batch:
        desc = (p.get("description") or "").lower()
        found_in_job = set()
        for raw_skill, canonical in SKILL_ALIASES.items():
            if re.search(rf"\b{re.escape(raw_skill)}\b", desc):
                found_in_job.add(canonical)
        for skill in found_in_job:
            skill_counts[skill] += 1

    return {
        "batch_results": [{
            "count": len(batch),
            "companies": dict(companies),
            "remote_count": remote_count,
            "annual_midpoints": annual_midpoints,
            "currencies": dict(currencies),
            "skill_counts": dict(skill_counts)
        }]
    }

def aggregate_analysis_node(state: AgentState) -> dict:
    """Reduces all parallel batch results into unified Demand, Comp, and Skill metrics."""
    batches = state.get("batch_results", [])
    total = sum(b["count"] for b in batches)
    print(f"-> [3b/4] Aggregating {len(batches)} batch(es) ({total} total postings)...")

    total_companies = Counter()
    total_remote = 0
    all_midpoints = []
    total_currencies = Counter()
    total_skills = Counter()

    for b in batches:
        total_companies.update(b["companies"])
        total_remote += b["remote_count"]
        all_midpoints.extend(b["annual_midpoints"])
        total_currencies.update(b["currencies"])
        total_skills.update(b["skill_counts"])

    disclosure_pct = round((len(all_midpoints) / total) * 100, 1) if total else 0.0
    comp_stats = {
        "disclosed_count": len(all_midpoints),
        "disclosure_pct": disclosure_pct,
        "primary_currency": total_currencies.most_common(1)[0][0] if total_currencies else "Unknown",
        "median_annual": round(statistics.median(all_midpoints), 2) if all_midpoints else None,
        "p25_annual": round(statistics.quantiles(all_midpoints, n=4)[0], 2) if len(all_midpoints) >= 4 else None,
        "p75_annual": round(statistics.quantiles(all_midpoints, n=4)[2], 2) if len(all_midpoints) >= 4 else None,
    }

    analysis = {
        "total_deduped_postings": total,
        "batches_processed": len(batches),
        "top_companies": total_companies.most_common(5),
        "remote_postings": total_remote,
        "compensation": comp_stats,
        "top_skills": total_skills.most_common(10)
    }

    notes = []
    if len(batches) > 1:
        notes.append(f"Large dataset ({total} postings) was automatically split into {len(batches)} parallel batches via LangGraph Send API.")
    if comp_stats["disclosed_count"] < 4:
        notes.append(f"Low salary disclosure ({comp_stats['disclosed_count']}/{total} postings); compensation stats have low statistical confidence.")

    return {"analysis_summary": analysis, "run_notes": notes}

def brief_node(state: AgentState) -> dict:
    """Synthesizes the structured MarketBrief JSON and formatted Markdown report."""
    print("-> [4/4] Generating structured Market Brief...")
    analysis = state.get("analysis_summary", {})
    notes = state.get("run_notes", [])
    sample_titles = [f"{p['title']} at {p['company']}" for p in state.get("deduped_postings", [])[:8]]

    prompt = (
        "Generate an evidence-backed Talent Market Brief strictly grounded in these verified metrics. "
        "Do NOT invent any numbers not present below.\n\n"
        f"Target Role: {state.get('role')} | Location: {state.get('location')}\n"
        f"Clarifications Provided: {state.get('user_answers') or 'None'}\n"
        f"Computed Metrics: {analysis}\n"
        f"Sample Postings: {sample_titles}\n"
        f"System Run Notes: {notes}"
    )

    brief: MarketBrief = brief_llm.invoke(prompt)
    brief_dict = brief.model_dump()

    insights_md = "\n".join(
        [f"- **[{i['confidence']} Confidence | {i['supporting_count']} postings]** {i['claim']}" for i in brief_dict["insights"]]
    )
    recs_md = "\n".join([f"- {r}" for r in brief_dict["recommendations"]])
    skills_md = "\n".join([f"- {s}" for s in brief_dict["top_skills"]])
    notes_md = "\n".join([f"- {n}" for n in brief_dict["run_notes"]])

    md = f"""# Talent Market Brief: {state.get('role')} — {state.get('location')}

**Hiring Outlook:** `{brief_dict['hiring_outlook']}`

## Executive Summary
{brief_dict['summary']}

## Demand & Volume
{brief_dict['demand_metrics']}

## Compensation Benchmark (Normalized Annual)
{brief_dict['compensation_metrics']}

## Top In-Demand Skills
{skills_md}

## Evidence-Backed Insights
{insights_md}

## Actionable Recommendations
{recs_md}

## Run Notes & Caveats
{notes_md}
"""
    return {"final_brief": brief_dict, "final_brief_md": md}
