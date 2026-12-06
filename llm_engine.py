from __future__ import annotations

import json
import os
import re
import sys
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Type, TypeVar

from google import genai
from google.genai import types
from openai import OpenAI
from pydantic import BaseModel

from schemas import (
    AnswerEvaluation,
    FollowUpExchange,
    ParsedReport,
    PracticeMode,
    QuestionBank,
    RedFlagAudit,
    VivaQuestion,
)

T = TypeVar("T", bound=BaseModel)

# Fast-first cascade: 3.5-flash-lite (~4-5s) primary, 3.8-flash (low thinking) fallback
DEFAULT_GEMINI_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-2.5-flash",
)
DEFAULT_OPENROUTER_MODEL = "openrouter/free"
DEFAULT_HTTP_TIMEOUT_MS = 45_000  # 45 seconds per provider attempt


@dataclass
class LLMCallMeta:
    provider: str
    model: str
    latency_ms: int
    prompt_tokens: int = 0
    output_tokens: int = 0
    thoughts_tokens: int = 0
    fallback_warnings: list[str] = field(default_factory=list)


def load_api_keys(
    secrets_path: Path = Path(".streamlit/secrets.toml"),
) -> tuple[str, str]:
    """Load GEMINI_API_KEY and OPENROUTER_API_KEY from env vars or .streamlit/secrets.toml."""
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()

    if (not gemini_key or not openrouter_key) and secrets_path.exists():
        try:
            with secrets_path.open("rb") as fh:
                secrets = tomllib.load(fh)
            if not gemini_key:
                gemini_key = str(secrets.get("GEMINI_API_KEY", "")).strip()
            if not openrouter_key:
                openrouter_key = str(secrets.get("OPENROUTER_API_KEY", "")).strip()
        except Exception:
            pass

    return gemini_key, openrouter_key


def _strip_json_fences(raw_text: str) -> str:
    """Clean markdown ```json ... ``` wrappers if a fallback model emits them."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    return cleaned


def _format_code_block(code_context: str, max_chars: int = 16_000) -> str:
    if not code_context or not code_context.strip():
        return ""
    trimmed = code_context.strip()[:max_chars]
    return (
        "\n\n=== OPTIONAL SOURCE CODE UPLOADED BY STUDENT ===\n"
        f"{trimmed}\n"
        "=== END SOURCE CODE ==="
    )


def _build_static_report_prefix(report: ParsedReport, code_context: str = "") -> str:
    """Keep static document prefix identical across calls to maximize implicit prefix caching."""
    return (
        f"PROJECT REPORT DOCUMENT\n"
        f"Filename: {report.filename}\n"
        f"Total PDF Pages: {report.total_pages}\n\n"
        f"{report.formatted_context}"
        f"{_format_code_block(code_context)}"
    )


def _extract_relevant_context(
    report: ParsedReport,
    center_page: int,
    code_context: str = "",
    radius: int = 3,
    full_threshold_chars: int = 85_000,
) -> str:
    """Send full static report prefix for standard reports so evaluator sees all chapters."""
    if len(report.formatted_context) <= full_threshold_chars:
        return _build_static_report_prefix(report, code_context)

    sections_header = (
        "REPORT SECTIONS OVERVIEW:\n- "
        + "\n- ".join(report.detected_sections[:30])
        if report.detected_sections
        else ""
    )
    window_pages = [
        p
        for p in report.kept_pages
        if abs(p.page_number - center_page) <= radius and p.clean_text
    ]
    if not window_pages:
        return report.formatted_context[:full_threshold_chars] + _format_code_block(code_context)

    blocks = []
    for p in window_pages:
        heading_note = (
            f" | Headings: {', '.join(p.detected_headings[:3])}"
            if p.detected_headings
            else ""
        )
        blocks.append(f"=== PAGE {p.page_number}{heading_note} ===\n{p.clean_text}")

    return (
        f"{sections_header}\n\n"
        f"FOCUSED EXCERPT (PDF Pages {window_pages[0].page_number}-{window_pages[-1].page_number}):\n\n"
        + "\n\n".join(blocks)
        + _format_code_block(code_context)
    )


def _bloom_quota_text(mode: PracticeMode, num_questions: int) -> str:
    """Compute exact Bloom-level slot counts so models don't pad with easy recall."""
    n = max(1, num_questions)
    if mode == "viva":
        recall = 1 if n <= 6 else max(1, round(n * 0.18))
        limitations = 1 if n <= 8 else max(1, round(n * 0.15))
        rem = max(0, n - recall - limitations)
        justification = (rem + 1) // 2
        stress = rem - justification
    elif mode == "rapid_fire":
        recall = max(1, round(n * 0.40))
        stress = max(1, round(n * 0.20)) if n >= 3 else 0
        limitations = 1 if n >= 6 else 0
        justification = max(0, n - recall - stress - limitations)
    else:  # job_interview
        recall = 0 if n <= 5 else 1
        limitations = 1 if n >= 4 else 0
        rem = max(0, n - recall - limitations)
        stress = (rem + 1) // 2
        justification = rem - stress

    parts = [
        f"{recall} Recall",
        f"{justification} Justification",
        f"{stress} Stress-Testing",
        f"{limitations} Limitations",
    ]
    return ", ".join(parts)


def _build_thinking_config(
    model_name: str,
    thinking_level: Optional[str],
) -> Optional[types.ThinkingConfig]:
    """Attach Gemini 3.x thinking_level safely; skip on older models or incompatible SDK builds."""
    if not thinking_level or "gemini-3" not in model_name.lower():
        return None

    effective_level = thinking_level.lower()
    if effective_level == "minimal" and "lite" not in model_name.lower():
        effective_level = "low"

    try:
        return types.ThinkingConfig(thinking_level=effective_level)
    except Exception:
        return None


class VivaMateEngine:
    """Structured LLM engine with fast-first Gemini routing and OpenRouter :free fallback."""

    def __init__(
        self,
        gemini_api_key: Optional[str] = None,
        openrouter_api_key: Optional[str] = None,
        gemini_models: Optional[tuple[str, ...]] = None,
        openrouter_model: Optional[str] = None,
        timeout_ms: int = DEFAULT_HTTP_TIMEOUT_MS,
    ) -> None:
        env_gemini, env_openrouter = load_api_keys()
        self.gemini_api_key = (gemini_api_key or env_gemini).strip()
        self.openrouter_api_key = (openrouter_api_key or env_openrouter).strip()
        self.timeout_ms = timeout_ms

        custom_gemini = os.getenv("GEMINI_MODEL", "").strip()
        if gemini_models:
            self.gemini_models = gemini_models
        elif custom_gemini:
            self.gemini_models = (custom_gemini,) + tuple(
                m for m in DEFAULT_GEMINI_MODELS if m != custom_gemini
            )
        else:
            self.gemini_models = DEFAULT_GEMINI_MODELS

        self.openrouter_model = (
            openrouter_model
            or os.getenv("OPENROUTER_MODEL", "").strip()
            or DEFAULT_OPENROUTER_MODEL
        )

        self._gemini_client: Optional[genai.Client] = None
        if self.gemini_api_key:
            try:
                self._gemini_client = genai.Client(
                    api_key=self.gemini_api_key,
                    http_options=types.HttpOptions(timeout=self.timeout_ms),
                )
            except Exception:
                self._gemini_client = genai.Client(api_key=self.gemini_api_key)

        self._openrouter_client: Optional[OpenAI] = (
            OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=self.openrouter_api_key,
                timeout=max(10.0, self.timeout_ms / 1000.0),
            )
            if self.openrouter_api_key
            else None
        )

        if not self._gemini_client and not self._openrouter_client:
            raise ValueError(
                "No API key found. Set GEMINI_API_KEY (or OPENROUTER_API_KEY) "
                "in .streamlit/secrets.toml or environment variables."
            )

    def _call_gemini(
        self,
        model_name: str,
        system_prompt: str,
        user_prompt: str,
        schema_cls: Type[T],
        temperature: float,
        thinking_level: Optional[str] = "low",
    ) -> tuple[T, LLMCallMeta]:
        assert self._gemini_client is not None
        t0 = time.perf_counter()

        config_kwargs: dict = {
            "system_instruction": system_prompt,
            "response_mime_type": "application/json",
            "response_schema": schema_cls,
            "temperature": temperature,
        }
        thinking_cfg = _build_thinking_config(model_name, thinking_level)
        if thinking_cfg is not None:
            config_kwargs["thinking_config"] = thinking_cfg

        response = self._gemini_client.models.generate_content(
            model=model_name,
            contents=user_prompt,
            config=types.GenerateContentConfig(**config_kwargs),
        )
        latency_ms = int((time.perf_counter() - t0) * 1000)

        parsed_obj = getattr(response, "parsed", None)
        if isinstance(parsed_obj, schema_cls):
            result = parsed_obj
        else:
            raw_text = response.text or ""
            if not raw_text.strip():
                raise RuntimeError(f"Gemini model '{model_name}' returned empty output.")
            result = schema_cls.model_validate_json(_strip_json_fences(raw_text))

        usage = getattr(response, "usage_metadata", None)
        meta = LLMCallMeta(
            provider="gemini",
            model=model_name,
            latency_ms=latency_ms,
            prompt_tokens=int(getattr(usage, "prompt_token_count", 0) or 0),
            output_tokens=int(getattr(usage, "candidates_token_count", 0) or 0),
            thoughts_tokens=int(getattr(usage, "thoughts_token_count", 0) or 0),
        )
        return result, meta

    def _call_openrouter(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_cls: Type[T],
        temperature: float,
    ) -> tuple[T, LLMCallMeta]:
        assert self._openrouter_client is not None
        schema_json = json.dumps(schema_cls.model_json_schema(), indent=2)
        enforced_system = (
            f"{system_prompt}\n\n"
            "CRITICAL OUTPUT REQUIREMENT: Return ONLY a single valid JSON object "
            "conforming strictly to this JSON Schema. Do not wrap in markdown fences "
            "or include commentary.\n"
            f"{schema_json}"
        )

        t0 = time.perf_counter()
        completion = self._openrouter_client.chat.completions.create(
            model=self.openrouter_model,
            temperature=temperature,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": enforced_system},
                {"role": "user", "content": user_prompt},
            ],
            extra_headers={
                "HTTP-Referer": "https://github.com/vivamate-app",
                "X-Title": "VivaMate",
            },
        )
        latency_ms = int((time.perf_counter() - t0) * 1000)

        raw_text = (completion.choices[0].message.content or "").strip()
        if not raw_text:
            raise RuntimeError("OpenRouter returned empty output.")

        result = schema_cls.model_validate_json(_strip_json_fences(raw_text))
        usage = getattr(completion, "usage", None)
        meta = LLMCallMeta(
            provider="openrouter",
            model=getattr(completion, "model", self.openrouter_model),
            latency_ms=latency_ms,
            prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
        )
        return result, meta

    def _generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_cls: Type[T],
        temperature: float = 0.25,
        thinking_level: Optional[str] = "low",
        model_order: Optional[tuple[str, ...]] = None,
    ) -> tuple[T, LLMCallMeta]:
        errors: list[str] = []
        models_to_try = model_order or self.gemini_models

        if self._gemini_client is not None:
            for model_name in models_to_try:
                try:
                    result, meta = self._call_gemini(
                        model_name=model_name,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        schema_cls=schema_cls,
                        temperature=temperature,
                        thinking_level=thinking_level,
                    )
                    meta.fallback_warnings = list(errors)
                    return result, meta
                except Exception as exc:
                    short_err = str(exc).splitlines()[0][:200]
                    errors.append(f"Gemini({model_name}): {short_err}")

        if self._openrouter_client is not None:
            try:
                result, meta = self._call_openrouter(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    schema_cls=schema_cls,
                    temperature=temperature,
                )
                meta.fallback_warnings = list(errors)
                return result, meta
            except Exception as exc:
                short_err = str(exc).splitlines()[0][:200]
                errors.append(f"OpenRouter({self.openrouter_model}): {short_err}")

        joined = " | ".join(errors) if errors else "No LLM provider configured."
        raise RuntimeError(f"All LLM providers failed: {joined}")

    def _generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.3,
        thinking_level: Optional[str] = "minimal",
    ) -> tuple[str, LLMCallMeta]:
        """Plain-text cascade used for conversational 'Ask Mate' clarifying doubts."""
        errors: list[str] = []

        if self._gemini_client is not None:
            for model_name in self.gemini_models:
                try:
                    t0 = time.perf_counter()
                    config_kwargs: dict = {
                        "system_instruction": system_prompt,
                        "temperature": temperature,
                    }
                    thinking_cfg = _build_thinking_config(model_name, thinking_level)
                    if thinking_cfg is not None:
                        config_kwargs["thinking_config"] = thinking_cfg

                    response = self._gemini_client.models.generate_content(
                        model=model_name,
                        contents=user_prompt,
                        config=types.GenerateContentConfig(**config_kwargs),
                    )
                    latency_ms = int((time.perf_counter() - t0) * 1000)
                    text = (response.text or "").strip()
                    if not text:
                        raise RuntimeError(f"Gemini model '{model_name}' returned empty text.")
                    usage = getattr(response, "usage_metadata", None)
                    meta = LLMCallMeta(
                        provider="gemini",
                        model=model_name,
                        latency_ms=latency_ms,
                        prompt_tokens=int(getattr(usage, "prompt_token_count", 0) or 0),
                        output_tokens=int(getattr(usage, "candidates_token_count", 0) or 0),
                        thoughts_tokens=int(getattr(usage, "thoughts_token_count", 0) or 0),
                        fallback_warnings=list(errors),
                    )
                    return text, meta
                except Exception as exc:
                    short_err = str(exc).splitlines()[0][:200]
                    errors.append(f"Gemini({model_name}): {short_err}")

        if self._openrouter_client is not None:
            try:
                t0 = time.perf_counter()
                completion = self._openrouter_client.chat.completions.create(
                    model=self.openrouter_model,
                    temperature=temperature,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    extra_headers={
                        "HTTP-Referer": "https://github.com/vivamate-app",
                        "X-Title": "VivaMate",
                    },
                )
                latency_ms = int((time.perf_counter() - t0) * 1000)
                text = (completion.choices[0].message.content or "").strip()
                if not text:
                    raise RuntimeError("OpenRouter returned empty text.")
                usage = getattr(completion, "usage", None)
                meta = LLMCallMeta(
                    provider="openrouter",
                    model=getattr(completion, "model", self.openrouter_model),
                    latency_ms=latency_ms,
                    prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
                    output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
                    fallback_warnings=list(errors),
                )
                return text, meta
            except Exception as exc:
                short_err = str(exc).splitlines()[0][:200]
                errors.append(f"OpenRouter({self.openrouter_model}): {short_err}")

        joined = " | ".join(errors) if errors else "No LLM provider configured."
        raise RuntimeError(f"All LLM providers failed: {joined}")

    # -----------------------------------------------------------------------
    # Task 1: Pre-Viva Red Flag Audit
    # -----------------------------------------------------------------------

    def generate_red_flag_audit(
        self,
        report: ParsedReport,
        code_context: str = "",
    ) -> tuple[RedFlagAudit, LLMCallMeta]:
        system_prompt = """You are a sharp, fair external university examiner auditing a student's engineering project report before their viva voce.

Your job is to identify 5 to 7 concrete technical weaknesses that a strict examiner will attack:
- Unjustified architectural, tool, or algorithm choices (e.g., picking tool/pattern X without comparing against alternative Y)
- Unsupported performance, scalability, or security claims lacking empirical benchmarks or metrics
- Missing edge cases, failure recovery boundaries, concurrency/race risks, or schema/API trade-offs
- Discrepancies between the report and any uploaded source code

SEVERITY CALIBRATION (STRICT):
- High: Security/RCE/auth vulnerabilities, data loss/corruption, crash risks, or core architectural gaps.
- Medium: Scalability bottlenecks, unjustified design trade-offs, missing benchmarks, or brittle heuristics.
- Low: Minor polish, non-critical edge cases, or narrow scope caveats.

BALANCE RULE (CRITICAL):
- At most 2 red flags may cite self-confessed disclaimers the student already admitted (e.g., "not yet implemented", "not measured", "not yet hardened").
- At least 3 to 5 red flags MUST challenge AFFIRMATIVE engineering choices in the Architecture, Design, Database/API, or Implementation chapters across distinct pages.

STRICT GROUNDING & STYLE RULES:
1. Every red flag MUST reference an exact `=== PAGE N ===` marker from the report (`source_page` = N).
2. `exact_quote` MUST be a complete sentence or self-contained clause (10 to 30 words) copied verbatim character-for-character from that exact page. NEVER cut off mid-phrase, never paraphrase, and never use ellipses ("...").
3. RESPECT VISUAL TAGS: If a page header says `[CONTAINS EMBEDDED DIAGRAMS/SCREENSHOTS — VISUAL CONTENT NOT PARSED]`, NEVER accuse the student of missing diagrams, UI screenshots, or code figures on that page—only critique claims in the extracted text.
4. Phrase `likely_examiner_trap` like a live professor speaking in a viva room: direct, concrete, 1 to 2 crisp sentences.
5. Write `how_to_defend` like a helpful senior peer coaching the student: honest, concrete, and referencing actual modules/design trade-offs from the report."""

        prefix = _build_static_report_prefix(report, code_context)
        user_prompt = (
            f"{prefix}\n\n"
            "---\n"
            "TASK: Produce the RedFlagAudit JSON for this report now."
        )

        return self._generate_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema_cls=RedFlagAudit,
            temperature=0.2,
            thinking_level="low",
        )

    # -----------------------------------------------------------------------
    # Task 2: Mode-Specific, Bloom-Tagged Question Bank
    # -----------------------------------------------------------------------

    def generate_question_bank(
        self,
        report: ParsedReport,
        mode: PracticeMode,
        num_questions: int = 8,
        code_context: str = "",
        prior_audit: Optional[RedFlagAudit] = None,
    ) -> tuple[QuestionBank, LLMCallMeta]:
        bloom_quotas = _bloom_quota_text(mode, num_questions)

        mode_instructions = {
            "viva": (
                "MODE: ACADEMIC VIVA VOCE.\n"
                "Act as an external examiner probing conceptual depth, architectural justifications, "
                "component interactions, failure behavior, and honest trade-offs."
            ),
            "rapid_fire": (
                "MODE: RAPID FIRE DRILL (30-45 second answers).\n"
                "Ask sharp, single-focused questions answerable in 2-3 punchy sentences without rambling. "
                "Zero multi-part compound questions."
            ),
            "job_interview": (
                "MODE: TECHNICAL JOB INTERVIEW (Systems / Software Engineering).\n"
                "Ignore academic boilerplate (literature survey prose, college format). "
                "Drill into architecture trade-offs, bottlenecks at 10x scale, failure/retry boundaries, "
                "security assumptions, and engineering ownership."
            ),
        }

        dedup_block = ""
        if prior_audit and prior_audit.red_flags:
            flag_lines = [
                f"- (PDF p.{f.source_page}) [{f.category}] {f.critique[:140]}"
                for f in prior_audit.red_flags
            ]
            dedup_block = (
                "\nALREADY COVERED IN THE PRE-VIVA RED FLAG AUDIT (DO NOT REPEAT THESE):\n"
                + "\n".join(flag_lines)
                + "\nDo NOT recycle the same traps or topics above. Target DIFFERENT subsystems, "
                "mechanisms, and pages of the report.\n"
            )

        code_note = (
            "Optional source code is appended at the end of the document; include 1-2 questions that "
            "cross-verify report claims directly against the uploaded implementation.\n"
            if code_context.strip()
            else ""
        )

        system_prompt = f"""You are VivaMate, an experienced technical examiner generating practice questions strictly grounded in a student's project report.

{mode_instructions[mode]}
{code_note}
EXACT BLOOM DISTRIBUTION ({num_questions} total): {bloom_quotas}.

QUESTION QUALITY & VOICE RULES (CRITICAL):
1. SPEAK LIKE A LIVE EXAMINER: Phrase every question directly in 1 to 2 crisp, spoken sentences. Avoid stiff peer-review preambles (e.g., "From a relational database design perspective...").
2. BAN QUOTE-LOOKUP & TRIVIA QUESTIONS:
   - Never ask reading-comprehension phrasing like "What guarantees are explicitly made in the report?" or "What does Section 1.1 say about X?".
   - Never ask generic definitions answerable without reading the report (e.g., "What is CI/CD?").
   - Never ask rote memorization trivia (e.g., listing exact JSON/struct field names). Even Recall questions must test how a real subsystem works across the project.
3. CHAPTER SPREAD: Draw at least 75% of questions from Architecture, System Design, Database/API, and Implementation chapters across DISTINCT pages. Limit Chapter 1/2 intro/survey and the Limitations chapter to at most 1 question each.
4. TEACHING-QUALITY `ideal_answer_summary`: This field powers the student's "Explain It First" lifeline. Do NOT merely reword `exact_quote`—synthesize concrete modules, mechanisms, files, or data flows from ACROSS the whole report in 3-4 clear, plain-English sentences.

STRICT GROUNDING RULES:
1. Generate exactly {num_questions} distinct, non-overlapping questions with IDs "Q1" through "Q{num_questions}".
2. Set every question's `mode` field to "{mode}".
3. Every question MUST cite a real `=== PAGE N ===` marker (`source_page` = N) and section title (`source_section`).
4. `exact_quote` MUST be a complete sentence or self-contained clause (10 to 30 words) copied verbatim character-for-character from that exact page. NEVER cut off mid-phrase, never paraphrase, and never use ellipses ("...").
5. If a page is tagged `[CONTAINS EMBEDDED DIAGRAMS/SCREENSHOTS — VISUAL CONTENT NOT PARSED]`, do not ask about unread image pixels.
6. Set `missing_from_report=True` only when the question tests an important engineering gap omitted by the report (still quote the closest relevant claim from the report).
7. `expected_key_points` must list 3-4 concrete, report-specific technical concepts (not verbatim phrasing checklists)."""

        prefix = _build_static_report_prefix(report, code_context)
        user_prompt = (
            f"{prefix}\n\n"
            "---\n"
            f"TASK: Generate QuestionBank JSON.\n"
            f"Mode: {mode} | Count: {num_questions} | Bloom Quotas: {bloom_quotas}\n"
            f"{dedup_block}"
        )

        bank, meta = self._generate_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema_cls=QuestionBank,
            temperature=0.3,
            thinking_level="low",
        )

        fixed_questions: list[VivaQuestion] = []
        for idx, q in enumerate(bank.questions, start=1):
            fixed_questions.append(
                q.model_copy(update={"id": f"Q{idx}", "mode": mode})
            )
        normalized_bank = bank.model_copy(
            update={"mode": mode, "questions": fixed_questions}
        )
        return normalized_bank, meta

    # -----------------------------------------------------------------------
    # Task 3: Answer Evaluation, Mate Coaching & Viva Follow-Up State Machine
    # -----------------------------------------------------------------------

    def evaluate_answer(
        self,
        report: ParsedReport,
        question: VivaQuestion,
        student_answer: str,
        followups: Optional[list[FollowUpExchange]] = None,
        max_followups: int = 2,
        elapsed_seconds: Optional[float] = None,
        rapid_fire_limit_sec: int = 45,
        code_context: str = "",
    ) -> tuple[AnswerEvaluation, LLMCallMeta]:
        followups = followups or []
        turns_used = len(followups)
        can_probe = (question.mode == "viva") and (turns_used < max_followups)

        mode_rubric = {
            "viva": (
                "Evaluate for academic viva defense: technical accuracy, grounding in the student's actual "
                "architecture/implementation, and honest awareness of trade-offs/limitations."
            ),
            "rapid_fire": (
                f"Evaluate for Rapid Fire (target <= {rapid_fire_limit_sec}s, crisp and concise). "
                "Penalize `conciseness_and_clarity` if the answer rambles or fails to hit core technical ideas directly. "
                "Keep `sample_answer` to 2-3 punchy spoken sentences."
            ),
            "job_interview": (
                "Evaluate like a senior engineering interviewer: reward concrete architecture trade-offs, "
                "failure-mode awareness, and practical ownership; penalize buzzwords without mechanism."
            ),
        }

        followup_policy = (
            f"FOLLOW-UP POLICY (Viva Mode, follow-up turn {turns_used} of {max_followups} used):\n"
            "- Put on the STRICT EXAMINER hat for `followup_question`: if the student's latest answer is "
            "`Surface-Level` or `Incorrect / Vague` (hand-waving, generic buzzwords, or missing a crucial 'why/how'), "
            "set `followup_needed=True` and ask ONE sharp, spoken follow-up probing that specific gap, plus a "
            "1-sentence `followup_reason`.\n"
            "- If the answer is `Strong`, set `followup_needed=False` and leave `followup_question` and `followup_reason` as empty strings."
            if can_probe
            else (
                "FOLLOW-UP POLICY: Follow-ups are DISABLED for this turn. "
                "You MUST set `followup_needed=False`, `followup_question=\"\"`, and `followup_reason=\"\"`."
            )
        )

        system_prompt = f"""You are VivaMate—both a sharp examiner AND a supportive senior friend coaching a student before their viva.
Present feedback as constructive peer guidance—never claim an official university grade.

{mode_rubric[question.mode]}

{followup_policy}

ANTI-PARROTING & COACHING RULES (CRITICAL):
1. CONCEPT OVER PHRASING: Grade conceptual understanding, NOT whether the student memorized exact report phrases. Never penalize valid synonyms unless there is a real technical difference—and if there IS a technical difference (e.g., reading files in a temporary directory vs. executing code inside a container sandbox), explain WHY that distinction matters in plain English inside `suggested_improvements`.
2. SYNTHESIZE ACROSS THE FULL REPORT: You have the entire project report below. In `sample_answer`, NEVER merely reword `exact_quote` or echo back what the student already said. Pull concrete mechanisms, module names, design flows, or constraints from Design/Implementation/Limitations chapters so the student actually learns how their system works and gets a crisp, spoken-ready 20-30 second defense answer.
3. BE A HELPFUL MATE: Keep `strengths`, `missing_points`, and `suggested_improvements` direct, encouraging, and immediately actionable ("Say X instead of Y because...").

RUBRIC SCORING (1 to 5 integers):
- technical_accuracy: 1 = factually wrong, 3 = partly right with gaps, 5 = technically rigorous
- report_specificity: 1 = generic textbook answer ignoring their system, 5 = cites concrete components/mechanisms from the report
- conciseness_and_clarity: 1 = rambling or unclear, 5 = structured and crisp"""

        transcript_lines = [f"Initial Student Answer:\n{student_answer.strip()}"]
        for i, ex in enumerate(followups, start=1):
            transcript_lines.append(
                f"\nExaminer Follow-Up #{i}: {ex.probe_question}\n"
                f"Student Follow-Up Reply #{i}: {ex.student_reply.strip()}"
            )
        transcript = "\n".join(transcript_lines)

        timing_line = ""
        if question.mode == "rapid_fire" and elapsed_seconds is not None:
            overtime_flag = (
                "OVERTIME" if elapsed_seconds > rapid_fire_limit_sec else "WITHIN TIME"
            )
            timing_line = (
                f"Rapid Fire Timing: {elapsed_seconds:.1f}s / {rapid_fire_limit_sec}s ({overtime_flag})\n"
            )

        report_context = _extract_relevant_context(
            report,
            center_page=question.source_page,
            code_context=code_context,
        )

        user_prompt = (
            f"{report_context}\n\n"
            "---\n"
            f"TASK: Evaluate the student's answer and produce AnswerEvaluation JSON.\n"
            f"QUESTION ({question.id} | Mode: {question.mode} | Bloom: {question.bloom_level}):\n"
            f"{question.question_text}\n\n"
            f"CITED SECTION: {question.source_section} (PDF Page {question.source_page})\n"
            f"CITED QUOTE: \"{question.exact_quote}\"\n"
            f"EXPECTED CONCEPTS:\n- "
            + "\n- ".join(question.expected_key_points)
            + "\n\n"
            f"{timing_line}"
            f"STUDENT TRANSCRIPT:\n{transcript}\n"
        )

        eval_thinking = "minimal" if question.mode == "rapid_fire" else "low"
        evaluation, meta = self._generate_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema_cls=AnswerEvaluation,
            temperature=0.2,
            thinking_level=eval_thinking,
        )

        if (
            (not can_probe)
            or (evaluation.verdict == "Strong")
            or (not evaluation.followup_question.strip())
        ):
            evaluation = evaluation.model_copy(
                update={
                    "followup_needed": False,
                    "followup_question": "",
                    "followup_reason": "",
                }
            )

        return evaluation, meta

    # -----------------------------------------------------------------------
    # Task 4: "Ask Mate" Clarifying Doubt (Conversational Peer Coach)
    # -----------------------------------------------------------------------

    def ask_mate_doubt(
        self,
        report: ParsedReport,
        question: VivaQuestion,
        student_doubt: str,
        student_answer: str = "",
        evaluation: Optional[AnswerEvaluation] = None,
        code_context: str = "",
    ) -> tuple[str, LLMCallMeta]:
        system_prompt = """You are VivaMate acting strictly as a sharp, supportive senior peer ("mate") helping a student understand their own project report before a viva.

RULES:
1. Answer the student's doubt directly in 3 to 6 crisp, plain-English sentences.
2. Ground every technical explanation in concrete modules, pages, or design choices from the provided report (and optional code). If the report does NOT specify something, say so honestly ("The report doesn't specify X—if asked, say Y honestly") rather than inventing fake details.
3. End with one short tip on how to phrase it cleanly if an examiner brings it up."""

        report_context = _extract_relevant_context(
            report,
            center_page=question.source_page,
            code_context=code_context,
        )

        eval_note = ""
        if evaluation is not None:
            eval_note = (
                f"Previous Verdict: {evaluation.verdict}\n"
                f"Reference Answer Given: {evaluation.sample_answer}\n"
            )

        user_prompt = (
            f"{report_context}\n\n"
            "---\n"
            f"CONTEXT QUESTION ({question.id} · PDF Page {question.source_page}): {question.question_text}\n"
            f"Student's Previous Answer: {student_answer or '(not answered yet)'}\n"
            f"{eval_note}"
            f"\nSTUDENT'S DOUBT TO MATE:\n{student_doubt.strip()}\n"
        )

        return self._generate_text(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.3,
            thinking_level="minimal",
        )


# ---------------------------------------------------------------------------
# CLI Smoke Test: python llm_engine.py "path/to/report.pdf"
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from pdf_parser import parse_pdf_report
    from verifier import (
        compute_verification_summary,
        verify_question_bank,
        verify_red_flags,
    )

    if len(sys.argv) < 2:
        print("Usage: python llm_engine.py <path_to_project_report.pdf>")
        sys.exit(1)

    parsed = parse_pdf_report(sys.argv[1])
    engine = VivaMateEngine()

    print("1) Running Red Flag Audit...")
    audit, audit_meta = engine.generate_red_flag_audit(parsed)
    print(f"   {audit_meta.provider}/{audit_meta.model} | {audit_meta.latency_ms}ms")
    flag_vers = verify_red_flags(parsed, audit)
    for i, f in enumerate(audit.red_flags, 1):
        print(f"   [{i}] ({f.severity}) p.{f.source_page}: {f.critique[:110]}...")

    print("\n2) Generating 4 Viva Questions...")
    bank, bank_meta = engine.generate_question_bank(
        parsed, mode="viva", num_questions=4, prior_audit=audit
    )
    print(f"   {bank_meta.provider}/{bank_meta.model} | {bank_meta.latency_ms}ms")
    q_vers = verify_question_bank(parsed, bank)
    for q in bank.questions:
        print(f"   [{q.id}] ({q.bloom_level}) p.{q.source_page}: {q.question_text}")

    print("\n3) Verification Summary:")
    print(f"   {compute_verification_summary(flag_vers + list(q_vers.values()))}")
