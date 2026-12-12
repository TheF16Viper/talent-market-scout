# Talent Market Scout Agent — Design & Architecture Write-Up

## 1. Graph Architecture & State Design
The agent is orchestrated as a cyclic `StateGraph` in LangGraph governed by a strongly typed `AgentState` (`TypedDict`). Using explicit state reducers (`Annotated[List, operator.add]`) for `raw_postings`, `batch_results`, and `run_notes` allows the graph to accumulate results across retry loops and parallel map-reduce workers without overwriting prior state.

The pipeline separates **LLM reasoning** from **deterministic computation**:
1. **`intake_node` & `clarify_node`:** Uses Pydantic structured output (`IntakeAssessment`) to parse role/location and evaluate query specificity.
2. **`fetch_node`:** Invokes a LangChain `@tool` (`search_jobs_tool`) bound to the JSearch API, deduplicating results by `job_id` and normalized `(company, title, location)` tuples. A conditional edge (`route_after_fetch`) triggers up to **2 broadening retries** if fewer than 10 unique postings are found.
3. **`analyze_batch_node` & `aggregate_analysis_node`:** When posting volume exceeds 200 records, `route_after_fetch` uses LangGraph's **`Send` API** to fan out chunks of 50 postings to parallel map workers before reducing counts, salary arrays, and skill frequencies into unified metrics.
4. **`brief_node`:** Synthesizes the verified metrics into a strict `MarketBrief` Pydantic schema, rendering both machine-readable JSON and a human-readable Markdown brief.

## 2. Human-in-the-Loop (HITL) Mechanics
Ambiguous hiring prompts (such as `"Engineer, Texas"` or `"pilot"`) waste API quota and skew compensation benchmarks if searched blindly. When `intake_node` sets `is_clear = False`, a conditional edge routes execution to `clarify_node`, which calls LangGraph's native `interrupt()` primitive with 1–3 targeted questions.

Paired with a `MemorySaver` checkpointer and per-session `thread_id`, `interrupt()` serializes the exact graph checkpoint and suspends execution without holding open compute threads. Once the user submits answers via the CLI or Streamlit UI, `Command(resume=user_answers)` re-enters the graph, updates state, and loops back through `intake_node` to construct a precise query.

## 3. Edge Cases & Failure Modes Handled
* **Missing or Mixed-Period Salaries:** Job boards frequently omit pay or mix hourly, monthly, and annual figures. The aggregator normalizes all disclosed ranges to annual equivalents (`×2080` hourly, `×12` monthly, `×52` weekly), computes median and P25–P75 IQR only when sufficient sample size exists (`n >= 4` for quartiles), and automatically appends a low-confidence caveat to `run_notes` when disclosure is sparse.
* **Skill Variant Inflation:** Raw keyword matching double-counts synonyms (e.g., `"Postgres"` vs. `"PostgreSQL"`). Each posting's description is scanned using word-boundary regex mapped to a canonical alias dictionary and deduplicated into a per-posting `set` before incrementing global counts.
* **Transient API & LLM Failures:** `search_jobs_tool` catches HTTP timeouts/errors gracefully and records them in `run_notes` rather than crashing the graph. LLM calls use `.with_fallbacks()` (`gemini-3.5-flash-lite` → `gemini-3-flash-preview`) to survive model traffic spikes (`503 UNAVAILABLE`).
* **Zero-Result Queries:** When niche queries return 0 postings after 2 retries, the brief explicitly reports `0` postings and `Hard to fill` outlook without fabricating benchmarks.

## 4. Honest Self-Assessment & Next Steps
* **What Works Well:** The LangGraph `interrupt()`/`Command(resume=...)` loop, deterministic Python math grounding, and `Send`-based batching make the agent predictable, auditable, and resilient against LLM numerical hallucinations.
* **Current Limitations:** Free-tier JSearch queries typically cap returned pages per request, meaning >200-posting fan-out is primarily exercised on multi-page/cached datasets. Additionally, regex-based skill extraction favors precision over recall for emerging or niche domain skills not yet in `SKILL_ALIASES`.
* **Next Steps:** (1) Replace `MemorySaver` with `SqliteSaver` or `PostgresSaver` for durable cross-restart checkpointing; (2) add a lightweight LLM/embedding-based skill normalizer for long-tail roles outside software/data; and (3) integrate currency conversion (e.g., INR to USD) when comparing multi-region talent pools.
