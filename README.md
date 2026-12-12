# Talent Market Scout Agent

An evidence-backed, human-in-the-loop (HITL) **Talent Market Scout Agent** built with **LangGraph**, **LangChain**, **Gemini**, and **Streamlit**. Given a target hiring request (clear or ambiguous), the agent clarifies missing parameters via graph interrupts, fetches and deduplicates live job market data, computes deterministic compensation and skill benchmarks, and produces structured JSON and Markdown market briefs.

---

## Architecture Overview

The workflow is implemented as a typed `StateGraph` (`AgentState`) backed by LangGraph's `MemorySaver` checkpointer:

```text
[START]
   │
   ▼
┌──────────────┐   is_clear == False   ┌───────────────┐
│ intake_node  │ ────────────────────► │ clarify_node  │ (interrupt() pause)
└──────┬───────┘ ◄──────────────────── └───────────────┘ (Command(resume=...))
       │ is_clear == True
       ▼
┌──────────────┐   count < 10 & retries <= 2
│  fetch_node  │ ──┐ (Broadens query up to 2x)
└──────┬───────┘ ◄─┘
       │ Fan-out via LangGraph Send API (chunks of 50 if >200 postings)
       ▼
┌────────────────────┐
│ analyze_batch_node │  (Parallel map workers: Demand, Comp, Skills)
└──────┬─────────────┘
       │
       ▼
┌─────────────────────────┐
│ aggregate_analysis_node │  (Reduces batches, computes Median/IQR pay)
└──────┬──────────────────┘
       │
       ▼
┌──────────────┐
│  brief_node  │  (Pydantic MarketBrief -> JSON + Markdown)
└──────┬───────┘
       │
       ▼
     [END]
```

### Key Features
* **Human-in-the-Loop Clarification (`interrupt()`):** Detects vague requests (e.g., `"Engineer, Texas"` or `"pilot"`), pauses execution cleanly with 1–3 targeted questions, and resumes via `Command(resume=...)` on the same `thread_id`.
* **Adaptive Query Broadening:** Automatically retries up to 2 times with progressively broader location/role queries when initial job volume is low (<10 postings), deduplicating across retries by `job_id` and `(company, title, location)`.
* **Parallel Map-Reduce (`Send` API):** Splits datasets exceeding 200 postings into batches of 50 processed in parallel before aggregating statistics.
* **Deterministic Grounding:** Computes annual normalized compensation (median, P25–P75 IQR, disclosure share) and deduplicated per-posting skill frequencies in Python so the LLM never fabricates metrics.
* **Model Fallbacks & Local Caching:** Uses `gemini-3.5-flash-lite` with an automatic fallback to `gemini-3-flash-preview` and MD5-keyed local response caching to protect API quotas.

---

## Project Structure

```text
talent-market-scout/
├── app.py              # Interactive Streamlit dashboard UI
├── graph.py            # LangGraph StateGraph wiring, Send fan-out & CLI runner
├── nodes.py            # Intake, HITL clarify, fetch, map-reduce analysis & brief nodes
├── state.py            # TypedDict AgentState & Pydantic output schemas
├── tools.py            # JSearch LangChain @tool, caching & deduplication
├── samples/            # Pre-generated JSON & Markdown outputs for sample queries
├── .env.example        # Template for required environment variables
├── requirements.txt    # Python dependencies
├── README.md           # Project documentation
└── WRITEUP.md          # 1-page architecture & design write-up
```

---

## Setup & Installation

### 1. Clone the Repository & Create a Virtual Environment
```bash
git clone https://github.com<your-username>/talent-market-scout.git
cd talent-market-scout
python -m venv venv

# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env` and add your API keys:
```bash
cp .env.example .env
```
```env
RAPIDAPI_KEY=your_rapidapi_jsearch_key_here
GOOGLE_API_KEY=your_google_ai_studio_key_here
```

---

## Running the Agent

### Option A: Streamlit Web Dashboard (Recommended)
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser to run queries, answer interactive HITL clarification prompts, inspect confidence-tagged insights, and download `.md` or `.json` briefs.

### Option B: Interactive CLI
```bash
python graph.py
```
Enter any hiring query (e.g., `Data Analyst, Bangalore` or `Engineer, Texas`). Outputs are automatically saved to `samples/`.
