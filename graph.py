import json
from pathlib import Path
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command, Send
from state import AgentState
from nodes import (
    intake_node,
    clarify_node,
    fetch_node,
    analyze_batch_node,
    aggregate_analysis_node,
    brief_node,
)

BATCH_SIZE = 50
BATCH_THRESHOLD = 200

def route_after_intake(state: AgentState) -> str:
    return "fetch" if state.get("is_clear") else "clarify"

def route_after_fetch(state: AgentState):
    postings = state.get("deduped_postings", [])
    retries = state.get("retry_count", 0)

    # Retry up to 2 times if fewer than 10 postings found
    if len(postings) < 10 and retries <= 2:
        return "fetch"

    # Fan-out via Send API: split into batches of 50 if > 200 postings, else 1 batch
    if len(postings) > BATCH_THRESHOLD:
        chunks = [postings[i:i + BATCH_SIZE] for i in range(0, len(postings), BATCH_SIZE)]
    else:
        chunks = [postings]

    return [
        Send("analyze_batch", {"batch_postings": chunk, "batch_index": idx})
        for idx, chunk in enumerate(chunks)
    ]

def build_graph():
    builder = StateGraph(AgentState)

    builder.add_node("intake", intake_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("fetch", fetch_node)
    builder.add_node("analyze_batch", analyze_batch_node)
    builder.add_node("aggregate_analysis", aggregate_analysis_node)
    builder.add_node("brief", brief_node)

    builder.add_edge(START, "intake")
    builder.add_conditional_edges("intake", route_after_intake, {"fetch": "fetch", "clarify": "clarify"})
    builder.add_edge("clarify", "intake")
    builder.add_conditional_edges("fetch", route_after_fetch, ["fetch", "analyze_batch"])
    builder.add_edge("analyze_batch", "aggregate_analysis")
    builder.add_edge("aggregate_analysis", "brief")
    builder.add_edge("brief", END)

    return builder.compile(checkpointer=MemorySaver())

if __name__ == "__main__":
    app = build_graph()
    query = input("Enter hiring request (e.g., 'Data Analyst, Bangalore' or 'Engineer, Texas'): ")
    config = {"configurable": {"thread_id": "run-1"}}

    initial_state = {
        "raw_request": query,
        "raw_postings": [],
        "batch_results": [],
        "run_notes": []
    }
    result = app.invoke(initial_state, config=config)

    asked_questions = []
    user_reply = None
    snapshot = app.get_state(config)
    while snapshot.next:
        interrupt_data = snapshot.tasks[0].interrupts[0].value
        asked_questions = interrupt_data["questions"]
        print("\n--- CLARIFICATION NEEDED ---")
        for idx, q in enumerate(asked_questions, 1):
            print(f"{idx}. {q}")
        user_reply = input("\nYour answers: ")
        result = app.invoke(Command(resume=user_reply), config=config)
        snapshot = app.get_state(config)

    print("\n" + "=" * 50)
    print(result["final_brief_md"])

    # Auto-save output artifacts into samples/
    samples_dir = Path("samples")
    samples_dir.mkdir(exist_ok=True)
    slug = "".join(c if c.isalnum() else "_" for c in query.lower()).strip("_")

    (samples_dir / f"{slug}.md").write_text(result["final_brief_md"], encoding="utf-8")
    output_payload = {
        "input_query": query,
        "clarifying_questions": asked_questions,
        "user_answers": user_reply,
        "brief": result["final_brief"]
    }
    (samples_dir / f"{slug}.json").write_text(json.dumps(output_payload, indent=2), encoding="utf-8")
    print(f"\nSaved artifacts to samples/{slug}.json and samples/{slug}.md")
