import json
import uuid
import streamlit as st
from langgraph.types import Command
from graph import build_graph

# --- Page Config & Custom CSS ---
st.set_page_config(
    page_title="Talent Market Scout | Joveo AI Agent",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .hero-banner {
        background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%);
        padding: 1.8rem 2rem;
        border-radius: 14px;
        color: #F8FAFC;
        margin-bottom: 1.5rem;
        border: 1px solid #334155;
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 1.9rem;
        font-weight: 700;
        letter-spacing: -0.5px;
    }
    .hero-banner p {
        margin: 0.4rem 0 0 0;
        color: #94A3B8;
        font-size: 0.98rem;
    }
    .metric-card {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.1rem 1.2rem;
        color: #F8FAFC;
        height: 100%;
    }
    .metric-label {
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94A3B8;
        margin-bottom: 0.3rem;
    }
    .metric-value {
        font-size: 1.45rem;
        font-weight: 700;
        color: #38BDF8;
    }
    .insight-card {
        background-color: rgba(30, 41, 59, 0.55);
        border-left: 4px solid #38BDF8;
        padding: 0.9rem 1.1rem;
        border-radius: 8px;
        margin-bottom: 0.75rem;
    }
    .badge-high { background: #065F46; color: #A7F3D0; padding: 2px 8px; border-radius: 999px; font-size: 0.75rem; font-weight: 600; }
    .badge-med  { background: #92400E; color: #FDE68A; padding: 2px 8px; border-radius: 999px; font-size: 0.75rem; font-weight: 600; }
    .badge-low  { background: #991B1B; color: #FECACA; padding: 2px 8px; border-radius: 999px; font-size: 0.75rem; font-weight: 600; }
    .skill-pill {
        display: inline-block;
        background: #0F172A;
        color: #38BDF8;
        border: 1px solid #38BDF8;
        padding: 5px 12px;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 600;
        margin: 4px 6px 4px 0;
    }
</style>
""", unsafe_allow_html=True)

# --- Session State Initialization ---
if "graph_app" not in st.session_state:
    st.session_state.graph_app = build_graph()
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "interrupt_questions" not in st.session_state:
    st.session_state.interrupt_questions = None
if "result" not in st.session_state:
    st.session_state.result = None
if "last_query" not in st.session_state:
    st.session_state.last_query = ""

# --- Sidebar ---
with st.sidebar:
    st.markdown("### Agent Architecture")
    st.info(
        "**LangGraph Workflow:**\n"
        "1. **Intake Node:** Clarity check\n"
        "2. **Clarify Node:** `interrupt()` HITL pause\n"
        "3. **Fetch Node:** JSearch `@tool` + 2x retry\n"
        "4. **Map-Reduce:** Parallel `Send` (>200 jobs)\n"
        "5. **Brief Node:** Pydantic JSON + MD"
    )
    st.markdown("### Quick Sample Prompts")
    if st.button("Clear: Data Analyst, Bangalore", use_container_width=True):
        st.session_state.preset_query = "Data Analyst, Bangalore"
    if st.button("Ambiguous: Engineer, Texas", use_container_width=True):
        st.session_state.preset_query = "Engineer, Texas"

    st.divider()
    if st.button("Reset Session", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.interrupt_questions = None
        st.session_state.result = None
        st.session_state.preset_query = ""
        st.rerun()

# --- Hero Header ---
st.markdown("""
<div class="hero-banner">
    <h1>Talent Market Scout Agent</h1>
    <p>Evidence-backed hiring intelligence powered by LangGraph, Gemini & Live Market Postings</p>
</div>
""", unsafe_allow_html=True)

# --- Search Input Bar ---
default_val = st.session_state.get("preset_query", "")
with st.form("search_form", clear_on_submit=False):
    col1, col2 = st.columns([5, 1])
    with col1:
        query = st.text_input(
            "Enter target role and location",
            value=default_val,
            placeholder="e.g., Data Analyst, Bangalore  or  Engineer, Texas",
            label_visibility="collapsed"
        )
    with col2:
        submitted = st.form_submit_button("Scout Market", use_container_width=True, type="primary")

if submitted and query.strip():
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.interrupt_questions = None
    st.session_state.result = None
    st.session_state.last_query = query.strip()

    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    initial_state = {
        "raw_request": query.strip(),
        "raw_postings": [],
        "batch_results": [],
        "run_notes": []
    }

    with st.spinner("Analyzing hiring request and checking market clarity..."):
        res = st.session_state.graph_app.invoke(initial_state, config=config)
        snapshot = st.session_state.graph_app.get_state(config)

        if snapshot.next:
            st.session_state.interrupt_questions = snapshot.tasks[0].interrupts[0].value["questions"]
        else:
            st.session_state.result = res

# --- Human-in-the-Loop (HITL) Clarification Box ---
if st.session_state.interrupt_questions:
    st.warning("**Agent Paused (Human-in-the-Loop):** Your request needs a bit more detail to narrow down the talent pool.")
    with st.form("clarify_form"):
        answers = []
        for idx, q in enumerate(st.session_state.interrupt_questions, 1):
            ans = st.text_input(f"**Q{idx}. {q}**", key=f"clarify_q_{idx}")
            answers.append(f"{q} -> {ans}")
        resumed = st.form_submit_button("Resume Market Analysis", type="primary")

    if resumed:
        combined_reply = " | ".join(answers)
        config = {"configurable": {"thread_id": st.session_state.thread_id}}
        with st.spinner("Fetching live postings, normalizing salaries, and extracting skills..."):
            res = st.session_state.graph_app.invoke(Command(resume=combined_reply), config=config)
            snapshot = st.session_state.graph_app.get_state(config)
            if snapshot.next:
                st.session_state.interrupt_questions = snapshot.tasks[0].interrupts[0].value["questions"]
            else:
                st.session_state.interrupt_questions = None
                st.session_state.result = res
        st.rerun()

# --- Final Market Brief Dashboard ---
if st.session_state.result and st.session_state.result.get("final_brief"):
    res = st.session_state.result
    brief = res["final_brief"]
    analysis = res.get("analysis_summary", {})
    comp = analysis.get("compensation", {})

    st.success(f"**Market Brief Ready:** {res.get('role')} in {res.get('location')}")

    # Top KPI Row
    k1, k2, k3, k4 = st.columns(4)
    outlook_color = {"Favourable": "#10B981", "Competitive": "#F59E0B", "Hard to fill": "#EF4444"}.get(brief["hiring_outlook"], "#38BDF8")
    with k1:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Hiring Outlook</div><div class="metric-value" style="color:{outlook_color}">{brief["hiring_outlook"]}</div></div>', unsafe_allow_html=True)
    with k2:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Postings Analyzed</div><div class="metric-value">{analysis.get("total_deduped_postings", 0)}</div></div>', unsafe_allow_html=True)
    with k3:
        med = f"{comp.get('primary_currency', '')} {comp['median_annual']:,.0f}" if comp.get("median_annual") else "Undisclosed"
        st.markdown(f'<div class="metric-card"><div class="metric-label">Median Annual Pay</div><div class="metric-value">{med}</div></div>', unsafe_allow_html=True)
    with k4:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Salary Disclosure</div><div class="metric-value">{comp.get("disclosure_pct", 0)}%</div></div>', unsafe_allow_html=True)

    st.write("")

    # Tabbed Views for Clean Presentation
    tab1, tab2, tab3, tab4 = st.tabs(["Executive Brief", "Evidence & Skills", "Full Markdown", "Raw JSON"])

    with tab1:
        st.subheader("Executive Summary")
        st.write(brief["summary"])

        c_left, c_right = st.columns(2)
        with c_left:
            st.subheader("Demand & Volume")
            st.write(brief["demand_metrics"])
            if analysis.get("top_companies"):
                st.markdown("**Top Hiring Employers:**")
                for company, cnt in analysis["top_companies"]:
                    st.write(f"- **{company}** ({cnt} posting{'s' if cnt > 1 else ''})")
        with c_right:
            st.subheader("Compensation Benchmark")
            st.write(brief["compensation_metrics"])
            st.subheader("Actionable Recommendations")
            for rec in brief["recommendations"]:
                st.write(f"- {rec}")

    with tab2:
        st.subheader("Top In-Demand Skills (Deduplicated per Posting)")
        if brief.get("top_skills"):
            pills_html = "".join([f'<span class="skill-pill">{s}</span>' for s in brief["top_skills"]])
            st.markdown(pills_html, unsafe_allow_html=True)
        else:
            st.info("No explicit technical skills matched in this sample.")

        st.write("")
        st.subheader("Evidence-Backed Insights")
        for ins in brief["insights"]:
            badge_cls = {"High": "badge-high", "Medium": "badge-med", "Low": "badge-low"}.get(ins["confidence"], "badge-med")
            st.markdown(
                f'<div class="insight-card">'
                f'<span class="{badge_cls}">{ins["confidence"]} Confidence • {ins["supporting_count"]} postings</span>'
                f'<p style="margin:0.4rem 0 0 0;">{ins["claim"]}</p>'
                f'</div>',
                unsafe_allow_html=True
            )

    with st.expander("Run Notes & Caveats", expanded=True):
        for note in brief["run_notes"]:
            st.write(f"- {note}")

    with tab3:
        st.download_button(
            "Download Markdown Brief (.md)",
            data=res["final_brief_md"],
            file_name="talent_market_brief.md",
            mime="text/markdown"
        )
        st.markdown(res["final_brief_md"])

    with tab4:
        json_str = json.dumps(brief, indent=2)
        st.download_button(
            "Download Structured JSON (.json)",
            data=json_str,
            file_name="talent_market_brief.json",
            mime="application/json"
        )
        st.code(json_str, language="json")
