from typing import TypedDict, Optional, List, Literal, Annotated
from pydantic import BaseModel, Field
import operator

# --- Pydantic Schemas for Structured LLM Outputs ---

class IntakeAssessment(BaseModel):
    role: str = Field(description="Extracted target job role, e.g., 'Data Analyst'")
    location: str = Field(description="Extracted city, state, or country, e.g., 'Bangalore'")
    is_clear: bool = Field(
        description="False if role or location is too broad/ambiguous (e.g., 'Engineer, Texas' or 'Manager'). True if specific enough to search."
    )
    clarifying_questions: List[str] = Field(
        default_factory=list,
        description="1 to 3 concise, high-impact clarifying questions if is_clear is False (e.g., seniority, domain/stack, remote vs onsite)."
    )

class InsightItem(BaseModel):
    claim: str = Field(description="Specific market finding backed by numbers.")
    confidence: Literal["High", "Medium", "Low"]
    supporting_count: int = Field(description="Exact number of fetched postings backing this claim.")

class MarketBrief(BaseModel):
    summary: str = Field(description="2-3 sentence executive overview of the talent market.")
    demand_metrics: str = Field(description="Posting volume, top hiring companies, and recency breakdown.")
    compensation_metrics: str = Field(description="Median, middle 50% (IQR), and salary disclosure percentage (normalized to annual).")
    top_skills: List[str] = Field(description="Top deduplicated skills/tools with posting counts.")
    insights: List[InsightItem]
    recommendations: List[str] = Field(description="3-4 actionable sourcing or compensation recommendations.")
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    run_notes: List[str] = Field(description="Caveats, sample size notes, retries used, or missing salary disclaimers.")

# --- LangGraph TypedDict State ---

class AgentState(TypedDict):
    raw_request: str
    role: Optional[str]
    location: Optional[str]
    optional_details: dict
    is_clear: bool
    clarifying_questions: List[str]
    user_answers: Optional[str]
    
    # Search & Retry Loop
    search_queries: List[str]
    retry_count: int
    raw_postings: Annotated[List[dict], operator.add]
    deduped_postings: List[dict]
    
    # Analysis & Output
    batch_results: Annotated[List[dict], operator.add]
    analysis_summary: Optional[dict]
    final_brief: Optional[dict]
    final_brief_md: Optional[str]
    run_notes: Annotated[List[str], operator.add]


