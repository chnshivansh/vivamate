from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Shared Literal Types
# ---------------------------------------------------------------------------

PracticeMode = Literal["viva", "rapid_fire", "job_interview"]
BloomLevel = Literal["Recall", "Justification", "Stress-Testing", "Limitations"]
RedFlagCategory = Literal[
    "Unjustified Choice",
    "Unsupported Claim",
    "Missing Metric / Edge Case",
    "Vague Methodology",
    "Scope / Limitation Gap",
]
SeverityLevel = Literal["High", "Medium", "Low"]
AnswerVerdict = Literal["Strong", "Surface-Level", "Incorrect / Vague"]


# ---------------------------------------------------------------------------
# 1. Internal PDF Parser Models (Not sent as LLM response_schema)
# ---------------------------------------------------------------------------

class PageContent(BaseModel):
    page_number: int = Field(..., ge=1, description="1-indexed page number in the PDF.")
    raw_text: str = Field(..., description="Full extracted text before header/footer trimming.")
    clean_text: str = Field(..., description="Normalized text used for LLM context and quote checks.")
    char_count: int = Field(..., ge=0)
    image_count: int = Field(..., ge=0)
    drawing_count: int = Field(..., ge=0)
    is_boilerplate: bool = False
    boilerplate_reason: Optional[str] = None
    is_low_text_or_diagram: bool = False
    detected_headings: list[str] = Field(default_factory=list)


class ParsedReport(BaseModel):
    filename: str
    total_pages: int = Field(..., ge=1)
    all_pages: list[PageContent] = Field(default_factory=list)
    kept_pages: list[PageContent] = Field(default_factory=list)
    skipped_boilerplate_pages: list[int] = Field(default_factory=list)
    diagram_or_scan_pages: list[int] = Field(default_factory=list)
    raw_char_count: int = Field(..., ge=0)
    kept_char_count: int = Field(..., ge=0)
    boilerplate_reduction_pct: float = Field(..., ge=0.0, le=100.0)
    detected_sections: list[str] = Field(default_factory=list)
    formatted_context: str = Field(
        ...,
        description="Page-anchored report text sent to the LLM.",
    )
    was_truncated: bool = False
    fallback_kept_all: bool = False


# ---------------------------------------------------------------------------
# 2. LLM Output Contract: Pre-Viva Red Flag Audit
# ---------------------------------------------------------------------------

class RedFlagItem(BaseModel):
    category: RedFlagCategory
    severity: SeverityLevel
    source_page: int = Field(..., ge=1, description="1-indexed page number from === PAGE N ===.")
    source_section: str = Field(..., description="Heading or section name from the report.")
    exact_quote: str = Field(
        ...,
        description="Verbatim 8-25 word excerpt copied directly from the cited page.",
    )
    critique: str = Field(..., description="Specific technical weakness or missing justification.")
    likely_examiner_trap: str = Field(
        ...,
        description="Exact tough question an external examiner is likely to ask about this weakness.",
    )
    how_to_defend: str = Field(
        ...,
        description="Concise 2-3 sentence strategy to answer honestly and technically.",
    )


class RedFlagAudit(BaseModel):
    report_title_guess: str = Field(..., description="Project title inferred from the report.")
    report_summary: str = Field(..., description="3-4 sentence technical summary of the project.")
    core_tech_stack: list[str] = Field(
        default_factory=list,
        description="Languages, libraries, algorithms, datasets, or hardware explicitly named.",
    )
    red_flags: list[RedFlagItem] = Field(
        default_factory=list,
        description="5 to 8 concrete technical weaknesses examiners will attack.",
    )


# ---------------------------------------------------------------------------
# 3. LLM Output Contract: Question Bank Generation
# ---------------------------------------------------------------------------

class VivaQuestion(BaseModel):
    id: str = Field(..., description="Short unique ID such as Q1, Q2, Q3.")
    mode: PracticeMode
    bloom_level: BloomLevel
    source_page: int = Field(..., ge=1, description="1-indexed page number from === PAGE N ===.")
    source_section: str = Field(..., description="Section heading where this topic appears.")
    exact_quote: str = Field(
        ...,
        description="Verbatim 8-25 word excerpt copied directly from the cited page.",
    )
    missing_from_report: bool = Field(
        default=False,
        description="True if the question tests an important gap omitted by the report.",
    )
    question_text: str = Field(..., description="The exact question posed to the student.")
    expected_key_points: list[str] = Field(
        default_factory=list,
        description="3 to 5 crisp technical points a strong answer must cover.",
    )
    ideal_answer_summary: str = Field(
        ...,
        description="Concise 3-4 sentence reference answer grounded in the report.",
    )


class QuestionBank(BaseModel):
    mode: PracticeMode
    questions: list[VivaQuestion] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 4. LLM Output Contract: Answer Evaluation & Follow-Up State Machine
# ---------------------------------------------------------------------------

class RubricScores(BaseModel):
    technical_accuracy: int = Field(..., ge=1, le=5, description="1 (wrong) to 5 (rigorous).")
    report_specificity: int = Field(
        ...,
        ge=1,
        le=5,
        description="1 (generic textbook talk) to 5 (grounded in this project's specifics).",
    )
    conciseness_and_clarity: int = Field(
        ...,
        ge=1,
        le=5,
        description="1 (rambling/unclear) to 5 (crisp and structured).",
    )


class AnswerEvaluation(BaseModel):
    verdict: AnswerVerdict
    scores: RubricScores
    strengths: list[str] = Field(default_factory=list)
    missing_points: list[str] = Field(default_factory=list)
    suggested_improvements: list[str] = Field(default_factory=list)
    followup_needed: bool = Field(
        default=False,
        description="True only in Viva Mode when answer is Surface-Level/Vague and turns remain.",
    )
    followup_question: str = Field(
        default="",
        description="Targeted probe question if followup_needed is True; otherwise empty string.",
    )
    followup_reason: str = Field(
        default="",
        description="Short explanation of why the examiner is probing further; otherwise empty string.",
    )
    sample_answer: str = Field(
        ...,
        description="Model answer (3-5 crisp sentences, or 2-3 sentences for Rapid Fire).",
    )


# ---------------------------------------------------------------------------
# 5. Internal Verification & Session Telemetry Models (Day 2-5)
# ---------------------------------------------------------------------------

class QuoteVerification(BaseModel):
    cited_page: int = Field(..., ge=1)
    exact_quote: str
    is_verified: bool
    match_score: float = Field(..., ge=0.0, le=100.0)
    matched_page: Optional[int] = None


class FollowUpExchange(BaseModel):
    probe_question: str
    student_reply: str


class TurnRecord(BaseModel):
    question: VivaQuestion
    student_answer: str
    followups: list[FollowUpExchange] = Field(default_factory=list)
    evaluation: AnswerEvaluation
    quote_verification: Optional[QuoteVerification] = None
    elapsed_seconds: Optional[float] = None
    was_overtime: bool = False
