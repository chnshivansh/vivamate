from __future__ import annotations

import hashlib
import html
import time
from typing import Optional

import streamlit as st

from llm_engine import LLMCallMeta, VivaMateEngine, load_api_keys
from pdf_parser import parse_pdf_report
from schemas import (
    AnswerEvaluation,
    FollowUpExchange,
    ParsedReport,
    PracticeMode,
    QuestionBank,
    QuoteVerification,
    RedFlagAudit,
    TurnRecord,
    VivaQuestion,
)
from verifier import (
    compute_verification_summary,
    verify_question_bank,
    verify_red_flags,
)

from exporter import (
    average_turn_score,
    build_recovery_markdown,
    build_recovery_pdf,
    rank_records,
    safe_export_stem,
)

# ---------------------------------------------------------------------------
# Page Setup & Constants
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="VivaMate — Oral Defense & Manuscript Audit",
    page_icon="V",
    layout="wide",
    initial_sidebar_state="expanded",
)

MAX_CODE_FILES = 3
MAX_CODE_CHARS = 16_000
MAX_VIVA_FOLLOWUPS = 2
RAPID_FIRE_MAX_CHARS = 450

CODE_FILE_TYPES = [
    "py", "js", "ts", "tsx", "jsx", "java", "c", "cpp", "h",
    "go", "rs", "sql", "json", "yaml", "yml", "toml", "sh",
]


# ---------------------------------------------------------------------------
# Editorial Styling (Terracotta = Examiner · Sage = VivaMate Coach)
# ---------------------------------------------------------------------------

def inject_editorial_styles() -> None:
    st.html(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,600;1,6..72,400&family=JetBrains+Mono:wght@400;500&display=swap');

        :root {
            --vm-serif: 'Newsreader', Georgia, 'Times New Roman', serif;
            --vm-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
            --vm-mate: #2F6F55;
        }

        .vm-kicker {
            font-family: var(--vm-mono);
            font-size: 0.72rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: var(--primary-color);
            margin-bottom: 0.35rem;
            font-weight: 500;
        }

        .vm-kicker-mate {
            font-family: var(--vm-mono);
            font-size: 0.72rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: var(--vm-mate);
            margin-bottom: 0.35rem;
            font-weight: 500;
        }

        .vm-title {
            font-family: var(--vm-serif);
            font-size: 2.35rem;
            font-weight: 600;
            line-height: 1.15;
            letter-spacing: -0.02em;
            color: var(--text-color);
            margin: 0 0 0.65rem 0;
        }

        .vm-subtitle {
            font-size: 1.02rem;
            line-height: 1.6;
            color: var(--text-color);
            opacity: 0.82;
            max-width: 62ch;
            margin-bottom: 1.4rem;
        }

        .vm-section-head {
            font-family: var(--vm-serif);
            font-size: 1.55rem;
            font-weight: 600;
            letter-spacing: -0.01em;
            margin: 0.15rem 0 0.25rem 0;
            color: var(--text-color);
        }

        .vm-pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem;
            align-items: center;
            margin-bottom: 0.75rem;
        }

        .vm-pill {
            font-family: var(--vm-mono);
            font-size: 0.71rem;
            padding: 0.18rem 0.55rem;
            border-radius: 3px;
            border: 1px solid rgba(128, 128, 128, 0.28);
            background: rgba(128, 128, 128, 0.06);
            color: var(--text-color);
            letter-spacing: 0.02em;
        }

        .vm-pill-high {
            border-color: rgba(180, 62, 43, 0.45);
            background: rgba(180, 62, 43, 0.10);
            color: var(--primary-color);
            font-weight: 500;
        }

        .vm-pill-med {
            border-color: rgba(180, 115, 30, 0.45);
            background: rgba(180, 115, 30, 0.10);
        }

        .vm-pill-ok {
            border-color: rgba(47, 111, 85, 0.45);
            background: rgba(47, 111, 85, 0.10);
        }

        .vm-quote {
            font-family: var(--vm-serif);
            font-style: italic;
            font-size: 0.98rem;
            line-height: 1.55;
            padding: 0.65rem 0.95rem;
            margin: 0.6rem 0 0.9rem 0;
            border-left: 3px solid var(--primary-color);
            background: var(--secondary-background-color);
            border-radius: 0 4px 4px 0;
            color: var(--text-color);
        }

        .vm-examiner-box {
            padding: 1.15rem 1.3rem;
            border: 1px solid rgba(128, 128, 128, 0.25);
            border-left: 4px solid var(--primary-color);
            background: var(--secondary-background-color);
            border-radius: 4px;
            margin: 0.5rem 0 1rem 0;
        }

        .vm-mate-box {
            padding: 1.05rem 1.25rem;
            border: 1px solid rgba(47, 111, 85, 0.30);
            border-left: 4px solid var(--vm-mate);
            background: var(--secondary-background-color);
            border-radius: 4px;
            margin: 0.5rem 0 0.95rem 0;
        }

        .vm-question-text {
            font-family: var(--vm-serif);
            font-size: 1.32rem;
            line-height: 1.45;
            font-weight: 400;
            color: var(--text-color);
            margin: 0.35rem 0 0.45rem 0;
        }

        .vm-trap-line {
            margin-top: 0.75rem;
            padding-top: 0.65rem;
            border-top: 1px dashed rgba(128, 128, 128, 0.3);
        }

        .vm-trap-q {
            font-family: var(--vm-serif);
            font-size: 1.05rem;
            line-height: 1.45;
            color: var(--text-color);
            margin-top: 0.2rem;
        }

        .vm-defense-box {
            margin-top: 0.75rem;
            padding: 0.7rem 0.9rem;
            background: var(--secondary-background-color);
            border-left: 3px solid var(--vm-mate);
            border-radius: 0 4px 4px 0;
            font-size: 0.92rem;
            line-height: 1.55;
        }

        /* Rapid Fire Timer Strip */
        .vm-timer-box {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.7rem 1rem;
            border-radius: 4px;
            border: 1px solid rgba(128, 128, 128, 0.28);
            background: var(--secondary-background-color);
            font-family: var(--vm-mono);
            margin-bottom: 0.6rem;
        }

        .vm-timer-warn {
            border-color: rgba(180, 115, 30, 0.6);
            background: rgba(180, 115, 30, 0.12);
        }

        .vm-timer-over {
            border-color: rgba(180, 62, 43, 0.65);
            background: rgba(180, 62, 43, 0.14);
            color: var(--primary-color);
        }

        .vm-timer-digits {
            font-size: 1.35rem;
            font-weight: 500;
            letter-spacing: 0.04em;
        }

        .vm-ledger-row {
            padding: 0.85rem 0;
            border-top: 1px solid rgba(128, 128, 128, 0.22);
        }

        .vm-ledger-row:last-child {
            border-bottom: 1px solid rgba(128, 128, 128, 0.22);
        }

        .vm-ledger-title {
            font-family: var(--vm-serif);
            font-size: 1.12rem;
            font-weight: 600;
            margin-bottom: 0.2rem;
        }

        .vm-ledger-desc {
            font-size: 0.9rem;
            opacity: 0.82;
            line-height: 1.5;
        }

        .vm-brand {
            font-family: var(--vm-serif);
            font-size: 1.65rem;
            font-weight: 600;
            letter-spacing: -0.02em;
            line-height: 1.1;
            margin-bottom: 0.15rem;
        }

        .vm-brand-sub {
            font-family: var(--vm-mono);
            font-size: 0.68rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            opacity: 0.7;
            margin-bottom: 1rem;
        }

        button[data-baseweb="tab"] p {
            font-family: var(--vm-mono);
            font-size: 0.78rem;
            letter-spacing: 0.04em;
        }
        </style>
        """
    )


def _esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def _pill_html(text: str, variant: str = "default") -> str:
    cls = "vm-pill"
    if variant == "high":
        cls += " vm-pill-high"
    elif variant == "med":
        cls += " vm-pill-med"
    elif variant == "ok":
        cls += " vm-pill-ok"
    return f'<span class="{cls}">{_esc(text)}</span>'


def _verification_pill_html(ver: Optional[QuoteVerification], cited_page: int) -> str:
    if ver is None:
        return _pill_html(f"PDF P.{cited_page}")
    if ver.is_verified and ver.matched_page == ver.cited_page:
        return _pill_html(f"VERIFIED · PDF P.{ver.matched_page} ({ver.match_score:.0f}%)", "ok")
    if ver.is_verified and ver.matched_page is not None:
        return _pill_html(
            f"PAGE DRIFT · FOUND P.{ver.matched_page}, CITED P.{ver.cited_page} ({ver.match_score:.0f}%)",
            "med",
        )
    return _pill_html(f"UNVERIFIED · CITED P.{ver.cited_page} ({ver.match_score:.0f}%)", "high")


# ---------------------------------------------------------------------------
# Isolated Rapid Fire Countdown Fragment (Runs every 1s without resetting form)
# ---------------------------------------------------------------------------

@st.fragment(run_every=1)
def _render_rapid_timer(started_at: float, limit_sec: int) -> None:
    elapsed = max(0.0, time.time() - started_at)
    remaining = limit_sec - elapsed

    if remaining > 10:
        css_cls = "vm-timer-box"
        status_label = f"TARGET <= {limit_sec}s · STAY CRISP"
        digits = f"{int(remaining):02d}s left"
    elif remaining > 0:
        css_cls = "vm-timer-box vm-timer-warn"
        status_label = "WRAP UP YOUR POINT"
        digits = f"{int(remaining):02d}s left"
    else:
        over = int(abs(remaining))
        css_cls = "vm-timer-box vm-timer-over"
        status_label = "OVERTIME — SUBMIT NOW (FLAGGED IN GRADING)"
        digits = f"+{over:02d}s over"

    st.html(
        f"""
        <div class="{css_cls}">
            <span style="font-size: 0.75rem; letter-spacing: 0.08em;">{_esc(status_label)}</span>
            <span class="vm-timer-digits">{_esc(digits)}</span>
        </div>
        """
    )


# ---------------------------------------------------------------------------
# Cached Helpers & Session State Management
# ---------------------------------------------------------------------------

@st.cache_data(max_entries=5, show_spinner=False)
def cached_parse_pdf(pdf_bytes: bytes, filename: str) -> ParsedReport:
    return parse_pdf_report(pdf_bytes, filename=filename)


def _read_secret(key: str) -> str:
    try:
        return str(st.secrets.get(key, "")).strip()
    except Exception:
        return ""


def _resolve_api_keys(user_gemini_override: str) -> tuple[str, str]:
    env_gemini, env_openrouter = load_api_keys()
    gemini_key = user_gemini_override.strip() or _read_secret("GEMINI_API_KEY") or env_gemini
    openrouter_key = _read_secret("OPENROUTER_API_KEY") or env_openrouter
    return gemini_key, openrouter_key


def _build_engine(user_gemini_override: str) -> VivaMateEngine:
    gemini_key, openrouter_key = _resolve_api_keys(user_gemini_override)
    return VivaMateEngine(
        gemini_api_key=gemini_key,
        openrouter_api_key=openrouter_key,
    )


def _init_session_state() -> None:
    defaults = {
        "doc_sig": "",
        "parsed_report": None,
        "code_context": "",
        "code_filenames": [],
        "red_flag_audit": None,
        "red_flag_verifications": [],
        "question_banks": {},           # mode -> QuestionBank
        "question_verifications": {},   # mode -> dict[q.id, QuoteVerification]
        "viva_index": 0,
        "viva_active": {},              # q.id -> active follow-up state dict
        "rapid_index": 0,
        "rapid_started_at": {},         # q.id -> float epoch seconds
        "rapid_limit_sec": 45,
        "job_index": 0,
        "turn_records": {},             # f"{mode}:{q.id}" -> TurnRecord
        "mate_doubts": {},              # record_key -> list[tuple[doubt, reply]]
        "call_logs": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _reset_analysis_state(new_sig: str) -> None:
    st.session_state.doc_sig = new_sig
    st.session_state.red_flag_audit = None
    st.session_state.red_flag_verifications = []
    st.session_state.question_banks = {}
    st.session_state.question_verifications = {}
    st.session_state.viva_index = 0
    st.session_state.viva_active = {}
    st.session_state.rapid_index = 0
    st.session_state.rapid_started_at = {}
    st.session_state.job_index = 0
    st.session_state.turn_records = {}
    st.session_state.mate_doubts = {}
    st.session_state.call_logs = []


def _clear_mode_records(mode: PracticeMode) -> None:
    prefix = f"{mode}:"
    st.session_state.turn_records = {
        k: v for k, v in st.session_state.turn_records.items() if not k.startswith(prefix)
    }
    st.session_state.mate_doubts = {
        k: v for k, v in st.session_state.mate_doubts.items() if not k.startswith(prefix)
    }


def _record_call_meta(task: str, meta: LLMCallMeta) -> None:
    st.session_state.call_logs.append(
        {
            "task": task,
            "provider": f"{meta.provider}/{meta.model}",
            "latency_ms": meta.latency_ms,
            "prompt_tokens": meta.prompt_tokens,
            "output_tokens": meta.output_tokens,
            "thoughts_tokens": meta.thoughts_tokens,
            "warnings": meta.fallback_warnings,
        }
    )


def _assemble_code_context(uploaded_code_files: list) -> tuple[str, list[str]]:
    if not uploaded_code_files:
        return "", []
    selected = uploaded_code_files[:MAX_CODE_FILES]
    blocks: list[str] = []
    names: list[str] = []
    remaining = MAX_CODE_CHARS

    for f in selected:
        raw = f.getvalue()
        text = raw.decode("utf-8", errors="replace").strip()
        if not text:
            continue
        names.append(f.name)
        header = f"--- FILE: {f.name} ---\n"
        chunk = (header + text)[:remaining]
        blocks.append(chunk)
        remaining -= len(chunk) + 2
        if remaining <= 200:
            break

    return "\n\n".join(blocks), names


# ---------------------------------------------------------------------------
# Sidebar: Manuscript Upload & Telemetry Ledger
# ---------------------------------------------------------------------------

def render_sidebar() -> str:
    with st.sidebar:
        st.html(
            """
            <div class="vm-brand">VivaMate</div>
            <div class="vm-brand-sub">Examiner Desk · Grounded Defense</div>
            """
        )

        pdf_file = st.file_uploader(
            "Project Report (PDF)",
            type=["pdf"],
            max_upload_size=15,
            help="Max 15 MB. Cover pages, certificates, index/TOC, and trailing references are stripped locally.",
        )

        code_files = st.file_uploader(
            "Source Files (Optional, up to 3)",
            type=CODE_FILE_TYPES,
            accept_multiple_files=True,
            max_upload_size=2,
            help="Attach 1–3 core source files to cross-check report claims against implementation.",
        )

        if code_files and len(code_files) > MAX_CODE_FILES:
            st.caption(f"Note: Using the first {MAX_CODE_FILES} files to stay within context budget.")

        with st.expander("API Key Override", expanded=False):
            user_gemini_key = st.text_input(
                "Personal Gemini API Key",
                type="password",
                placeholder="AIza...",
                help="Overrides the server default key during shared multi-user sessions.",
            )
            g_key, or_key = _resolve_api_keys(user_gemini_key)
            st.caption(
                f"Gemini: {'configured' if g_key else 'missing'} · "
                f"OpenRouter fallback: {'configured' if or_key else 'not set'}"
            )

        if pdf_file is not None:
            pdf_bytes = pdf_file.getvalue()
            code_context, code_names = _assemble_code_context(code_files or [])
            sig = hashlib.sha256(
                pdf_bytes + b"::" + code_context.encode("utf-8", errors="ignore")
            ).hexdigest()[:16]

            if sig != st.session_state.doc_sig:
                try:
                    parsed = cached_parse_pdf(pdf_bytes, pdf_file.name)
                    _reset_analysis_state(sig)
                    st.session_state.parsed_report = parsed
                    st.session_state.code_context = code_context
                    st.session_state.code_filenames = code_names
                except Exception as exc:
                    st.error(f"PDF parsing failed: {exc}")
                    st.session_state.parsed_report = None
        else:
            if st.session_state.doc_sig:
                _reset_analysis_state("")
                st.session_state.parsed_report = None
                st.session_state.code_context = ""
                st.session_state.code_filenames = []

        report: Optional[ParsedReport] = st.session_state.parsed_report
        if report is not None:
            st.divider()
            st.markdown("**Manuscript Telemetry**")
            c1, c2 = st.columns(2)
            c1.metric("Body Pages", f"{len(report.kept_pages)}/{report.total_pages}")
            c2.metric("Noise Cut", f"{report.boilerplate_reduction_pct:.1f}%")

            if report.skipped_boilerplate_pages:
                st.caption(
                    "Stripped boilerplate: PDF p. "
                    + ", ".join(str(p) for p in report.skipped_boilerplate_pages)
                )

            if report.diagram_or_scan_pages:
                st.caption(
                    "Visual/diagram pages (text-only extraction): PDF p. "
                    + ", ".join(str(p) for p in report.diagram_or_scan_pages)
                )

            if report.was_truncated:
                st.warning("Report exceeded context cap and was truncated near the end.")

            if st.session_state.code_filenames:
                st.caption("Code attached: " + ", ".join(st.session_state.code_filenames))

            all_vers: list[QuoteVerification] = list(st.session_state.red_flag_verifications)
            for q_map in st.session_state.question_verifications.values():
                all_vers.extend(q_map.values())

            if all_vers or st.session_state.call_logs:
                with st.expander("Verification & Latency Log", expanded=False):
                    if all_vers:
                        summary = compute_verification_summary(all_vers)
                        st.caption(
                            f"Verified quotes: **{summary['verified_count']}/{summary['total']}** "
                            f"({summary['validity_rate_pct']}%) · Exact page: {summary['exact_page_count']}"
                        )
                    for log in st.session_state.call_logs[-6:]:
                        st.caption(
                            f"`{log['task']}` · {log['provider']} · "
                            f"{log['latency_ms']}ms ({log['prompt_tokens']}→{log['output_tokens']} tok)"
                        )
                        if log["warnings"]:
                            st.caption("Fallback: " + " | ".join(log["warnings"]))

    return user_gemini_key


# ---------------------------------------------------------------------------
# Landing View: Editorial Brief + Specimen Audit Card
# ---------------------------------------------------------------------------

def render_landing_desk() -> None:
    left, right = st.columns([1.25, 1.0], gap="large")

    with left:
        st.html(
            """
            <div class="vm-kicker">Academic Defense &amp; Technical Audit</div>
            <h1 class="vm-title">Defend your architecture before the panel walks in.</h1>
            <p class="vm-subtitle">
                Upload your project report PDF in the sidebar. VivaMate strips front-matter boilerplate,
                anchors every question to an exact page quote verified locally against your manuscript,
                and coaches you through unfamiliar chapters like a senior friend.
            </p>

            <div class="vm-ledger-row">
                <div class="vm-ledger-title">I. Pre-Viva Red Flag Audit</div>
                <div class="vm-ledger-desc">
                    Hunts for unjustified tool choices, unbenchmarked claims, and missing failure modes
                    across your design chapters before practice starts.
                </div>
            </div>

            <div class="vm-ledger-row">
                <div class="vm-ledger-title">II. Three Distinct Practice Modes</div>
                <div class="vm-ledger-desc">
                    Oral Viva (up to 2 dynamic follow-up probes + Mate's Lifeline hints), Rapid Fire
                    (timed 45-second conciseness drill), and Job Interview (systems trade-offs &amp; code checks).
                </div>
            </div>

            <div class="vm-ledger-row">
                <div class="vm-ledger-title">III. Weak-Spot Recovery Sheet</div>
                <div class="vm-ledger-desc">
                    Tracks your lowest-scoring sections across all modes and compiles missed technical
                    points for the final 10 minutes outside the viva room.
                </div>
            </div>
            """
        )

    with right:
        st.html(
            """
            <div style="margin-top: 0.4rem;">
                <div class="vm-kicker">Specimen Audit Output</div>
                <div class="vm-examiner-box">
                    <div class="vm-pill-row">
                        <span class="vm-pill vm-pill-high">HIGH SEVERITY</span>
                        <span class="vm-pill">UNJUSTIFIED CHOICE</span>
                        <span class="vm-pill vm-pill-ok">VERIFIED · PDF P.18 (100%)</span>
                    </div>
                    <div class="vm-quote">
                        “finding_states is linked to findings logically through the fingerprint,
                        not through a foreign key, so that a state survives repeated scans.”
                    </div>
                    <div style="font-size: 0.9rem; line-height: 1.5; opacity: 0.9;">
                        <strong>Critique:</strong> String-based fingerprints decouple referential integrity;
                        minor line shifts or formatter updates can orphan user triage states.
                    </div>
                    <div class="vm-trap-line">
                        <div class="vm-kicker" style="margin-bottom:0.15rem;">Examiner Trap</div>
                        <div class="vm-trap-q">
                            “If a linter updates its message format or line numbers shift, won't the fingerprint
                            change and wipe out resolved triage states?”
                        </div>
                    </div>
                </div>
            </div>
            """
        )


# ---------------------------------------------------------------------------
# Shared UI Components: Question Card, Mate's Lifeline, Evaluation + Doubt Box
# ---------------------------------------------------------------------------

def render_question_card(q: VivaQuestion, ver: Optional[QuoteVerification]) -> None:
    pills = (
        _pill_html(q.id, "high")
        + _pill_html(q.bloom_level.upper())
        + _verification_pill_html(ver, q.source_page)
        + (_pill_html("TESTS REPORT GAP", "med") if q.missing_from_report else "")
    )
    st.html(
        f"""
        <div class="vm-examiner-box">
            <div class="vm-pill-row">{pills}</div>
            <div class="vm-question-text">{_esc(q.question_text)}</div>
            <div style="font-family: var(--vm-mono); font-size: 0.75rem; opacity: 0.72;">
                Section: {_esc(q.source_section)}
            </div>
        </div>
        """
    )


def render_mate_lifeline(q: VivaQuestion) -> None:
    """Zero-API-cost progressive coaching hints before the student submits an answer."""
    c_hint, c_explain, c_quote = st.columns(3)
    with c_hint:
        with st.expander("Mate's Nudge (Key Angles)", expanded=False):
            st.caption("Concepts to weave into your answer:")
            for kp in q.expected_key_points:
                st.markdown(f"- {kp}")

    with c_explain:
        with st.expander("Don't know this part? Explain first", expanded=False):
            st.html(
                f"""
                <div class="vm-mate-box" style="margin: 0.2rem 0;">
                    <div class="vm-kicker-mate">Mate's Walkthrough · PDF p.{q.source_page}</div>
                    <div style="font-size: 0.91rem; line-height: 1.55;">
                        {_esc(q.ideal_answer_summary)}
                    </div>
                </div>
                """
            )
            st.caption("Now try putting this in your own words below so it sticks.")

    with c_quote:
        with st.expander("Grounded Manuscript Quote", expanded=False):
            st.html(f'<div class="vm-quote" style="margin:0.2rem 0;">“{_esc(q.exact_quote)}”</div>')


def render_evaluation_card(
    report: ParsedReport,
    user_gemini_key: str,
    record_key: str,
    evaluation: AnswerEvaluation,
    question: VivaQuestion,
    followups: list[FollowUpExchange],
    initial_answer: str,
    elapsed_seconds: Optional[float] = None,
    was_overtime: bool = False,
) -> None:
    verdict_variant = (
        "ok"
        if evaluation.verdict == "Strong"
        else ("med" if evaluation.verdict == "Surface-Level" else "high")
    )
    timing_pill = ""
    if elapsed_seconds is not None:
        t_variant = "high" if was_overtime else "ok"
        t_tag = "OVERTIME" if was_overtime else "ON TIME"
        timing_pill = _pill_html(f"{elapsed_seconds:.1f}s · {t_tag}", t_variant)

    st.html(
        f"""
        <div style="margin-top: 0.6rem;">
            <div class="vm-kicker-mate">Mate's Debrief &amp; Rubric</div>
            <div class="vm-pill-row">
                {_pill_html(f"VERDICT: {evaluation.verdict.upper()}", verdict_variant)}
                {_pill_html(f"ACCURACY {evaluation.scores.technical_accuracy}/5")}
                {_pill_html(f"SPECIFICITY {evaluation.scores.report_specificity}/5")}
                {_pill_html(f"CLARITY {evaluation.scores.conciseness_and_clarity}/5")}
                {timing_pill}
            </div>
        </div>
        """
    )
    st.caption("Formative coaching feedback to sharpen your defense—not an official university grade.")

    col_left, col_right = st.columns(2, gap="medium")
    with col_left:
        st.markdown("**What Landed**")
        if evaluation.strengths:
            for item in evaluation.strengths:
                st.markdown(f"- {item}")
        else:
            st.caption("No strong technical points identified yet.")

    with col_right:
        st.markdown("**What Was Missing**")
        if evaluation.missing_points:
            for item in evaluation.missing_points:
                st.markdown(f"- {item}")
        else:
            st.caption("All core expected points were covered.")

    if evaluation.suggested_improvements:
        st.markdown("**How to Say It Better in the Room**")
        for item in evaluation.suggested_improvements:
            st.markdown(f"- {item}")

    st.html(
        f"""
        <div class="vm-mate-box" style="margin-top: 0.85rem;">
            <div class="vm-kicker-mate">Project-Grounded Defense Answer (Spoken-Ready)</div>
            <div style="font-size: 0.95rem; line-height: 1.62;">
                {_esc(evaluation.sample_answer)}
            </div>
        </div>
        """
    )

    # Interactive "Ask Mate a Quick Doubt" clarifier
    prior_doubts: list[tuple[str, str]] = st.session_state.mate_doubts.get(record_key, [])
    with st.expander(
        f"Still fuzzy? Ask Mate a quick doubt{f' ({len(prior_doubts)})' if prior_doubts else ''}",
        expanded=bool(prior_doubts),
    ):
        for d_q, d_a in prior_doubts:
            st.markdown(f"**You:** {d_q}")
            st.html(
                f"""
                <div class="vm-mate-box" style="padding: 0.75rem 1rem; margin: 0.25rem 0 0.75rem 0;">
                    <div class="vm-kicker-mate" style="margin-bottom:0.15rem;">Mate</div>
                    <div style="font-size: 0.91rem; line-height: 1.55;">{_esc(d_a)}</div>
                </div>
                """
            )

        with st.form(key=f"mate_doubt_form_{record_key}_{len(prior_doubts)}"):
            doubt_input = st.text_input(
                "Ask a clarifying question",
                placeholder="e.g., Wait—how is temporary directory isolation different from the sandbox here?",
                label_visibility="collapsed",
            )
            ask_btn = st.form_submit_button("Ask Mate", width="content")

        if ask_btn and doubt_input.strip():
            try:
                engine = _build_engine(user_gemini_key)
                with st.spinner("Mate is checking the full report..."):
                    reply, meta = engine.ask_mate_doubt(
                        report=report,
                        question=question,
                        student_doubt=doubt_input.strip(),
                        student_answer=initial_answer,
                        evaluation=evaluation,
                        code_context=st.session_state.code_context,
                    )
                st.session_state.mate_doubts.setdefault(record_key, []).append(
                    (doubt_input.strip(), reply)
                )
                _record_call_meta(f"Ask Mate ({question.id})", meta)
                st.rerun()
            except Exception as exc:
                st.error(f"Could not get clarification: {exc}")

    with st.expander("Your Transcript & Expected Concepts", expanded=False):
        st.markdown(f"**Initial Answer:**\n\n{initial_answer}")
        for i, ex in enumerate(followups, start=1):
            st.markdown(f"**Examiner Follow-Up #{i}:** {ex.probe_question}")
            st.markdown(f"**Your Reply #{i}:** {ex.student_reply}")
        st.markdown("**Expected Project-Specific Concepts:**")
        for kp in question.expected_key_points:
            st.markdown(f"- {kp}")


# ---------------------------------------------------------------------------
# Tab 1: Pre-Viva Red Flag Audit
# ---------------------------------------------------------------------------

def render_red_flag_tab(report: ParsedReport, user_gemini_key: str) -> None:
    head_col, btn_col = st.columns([3, 1.1])
    with head_col:
        st.html(
            """
            <div class="vm-kicker">01 / Manuscript Vulnerabilities</div>
            <div class="vm-section-head">Pre-Viva Red Flag Audit</div>
            """
        )
        st.caption(
            "Weaknesses extracted from your design and implementation chapters, verified against exact PDF pages."
        )

    audit: Optional[RedFlagAudit] = st.session_state.red_flag_audit

    with btn_col:
        st.write("")
        btn_label = "Run Red Flag Audit" if audit is None else "Re-Run Audit"
        if st.button(
            btn_label,
            type="primary" if audit is None else "secondary",
            width="stretch",
        ):
            try:
                engine = _build_engine(user_gemini_key)
                with st.spinner("Auditing manuscript and verifying citations..."):
                    new_audit, meta = engine.generate_red_flag_audit(
                        report=report,
                        code_context=st.session_state.code_context,
                    )
                    verifications = verify_red_flags(report, new_audit)
                st.session_state.red_flag_audit = new_audit
                st.session_state.red_flag_verifications = verifications
                _record_call_meta("Red Flag Audit", meta)
                st.rerun()
            except Exception as exc:
                st.error(f"Red Flag Audit failed: {exc}")
                return

    if audit is None:
        st.info(
            "Run the **Red Flag Audit** first to uncover likely examiner traps. "
            "All three practice modes will automatically deduplicate their questions against these findings."
        )
        return

    stack_html = "".join(_pill_html(t) for t in audit.core_tech_stack[:14])
    st.html(
        f"""
        <div class="vm-examiner-box">
            <div class="vm-kicker">Parsed Manuscript Summary</div>
            <div style="font-family: var(--vm-serif); font-size: 1.3rem; font-weight: 600; margin-bottom: 0.35rem;">
                {_esc(audit.report_title_guess)}
            </div>
            <div style="font-size: 0.94rem; line-height: 1.58; opacity: 0.88; margin-bottom: 0.75rem;">
                {_esc(audit.report_summary)}
            </div>
            <div class="vm-pill-row" style="margin-bottom: 0;">{stack_html}</div>
        </div>
        """
    )

    verifications: list[QuoteVerification] = st.session_state.red_flag_verifications
    high_cnt = sum(1 for f in audit.red_flags if f.severity == "High")
    med_cnt = sum(1 for f in audit.red_flags if f.severity == "Medium")
    ver_summary = compute_verification_summary(verifications)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Identified Traps", len(audit.red_flags))
    m2.metric("High Severity", high_cnt)
    m3.metric("Medium Severity", med_cnt)
    m4.metric("Verified Citations", f"{ver_summary['validity_rate_pct']}%")

    st.divider()

    for idx, flag in enumerate(audit.red_flags, start=1):
        ver = verifications[idx - 1] if idx - 1 < len(verifications) else None
        sev_variant = (
            "high" if flag.severity == "High" else ("med" if flag.severity == "Medium" else "default")
        )
        header = (
            f"0{idx} · {flag.severity.upper()} · {flag.category} — "
            f"{flag.source_section} (PDF p.{flag.source_page})"
        )

        with st.expander(header, expanded=(idx <= 2)):
            pills = (
                _pill_html(f"{flag.severity} Severity", sev_variant)
                + _pill_html(flag.category)
                + _verification_pill_html(ver, flag.source_page)
            )
            st.html(
                f"""
                <div class="vm-pill-row">{pills}</div>
                <div class="vm-quote">“{_esc(flag.exact_quote)}”</div>
                <div style="font-size: 0.94rem; line-height: 1.58;">
                    <strong>Critique:</strong> {_esc(flag.critique)}
                </div>
                <div class="vm-trap-line">
                    <div class="vm-kicker" style="margin-bottom: 0.1rem;">Likely Examiner Question</div>
                    <div class="vm-trap-q">“{_esc(flag.likely_examiner_trap)}”</div>
                </div>
                <div class="vm-defense-box">
                    <div class="vm-kicker-mate" style="margin-bottom: 0.15rem;">Mate's Defense Strategy</div>
                    {_esc(flag.how_to_defend)}
                </div>
                """
            )


# ---------------------------------------------------------------------------
# Tab 2: Viva Mode (Dynamic 1–2 Turn Follow-Up State Machine + Mate Lifeline)
# ---------------------------------------------------------------------------

def render_viva_tab(report: ParsedReport, user_gemini_key: str) -> None:
    st.html(
        """
        <div class="vm-kicker">02 / Oral Examination</div>
        <div class="vm-section-head">Viva Mode — Academic Defense</div>
        """
    )
    st.caption(
        f"Vague or hand-wavy answers trigger up to {MAX_VIVA_FOLLOWUPS} targeted examiner probes "
        "before revealing Mate's grounded coaching debrief."
    )

    bank: Optional[QuestionBank] = st.session_state.question_banks.get("viva")
    q_vers: dict[str, QuoteVerification] = st.session_state.question_verifications.get("viva", {})

    ctrl1, ctrl2 = st.columns([1.2, 2])
    with ctrl1:
        num_q = st.slider(
            "Questions in session",
            min_value=4,
            max_value=12,
            value=8,
            step=2,
            key="viva_num_questions",
        )
    with ctrl2:
        st.write("")
        gen_label = "Generate Viva Question Bank" if bank is None else "Regenerate Viva Questions"
        if st.button(gen_label, key="gen_viva_btn", type="primary" if bank is None else "secondary"):
            try:
                engine = _build_engine(user_gemini_key)
                with st.spinner(f"Drafting {num_q} grounded Viva questions..."):
                    new_bank, meta = engine.generate_question_bank(
                        report=report,
                        mode="viva",
                        num_questions=num_q,
                        code_context=st.session_state.code_context,
                        prior_audit=st.session_state.red_flag_audit,
                    )
                    new_vers = verify_question_bank(report, new_bank)

                st.session_state.question_banks["viva"] = new_bank
                st.session_state.question_verifications["viva"] = new_vers
                st.session_state.viva_index = 0
                st.session_state.viva_active = {}
                _clear_mode_records("viva")
                _record_call_meta(f"Viva Bank ({num_q}Q)", meta)
                st.rerun()
            except Exception as exc:
                st.error(f"Question generation failed: {exc}")
                return

    if bank is None or not bank.questions:
        if st.session_state.red_flag_audit is None:
            st.info(
                "Tip: Run **01 / Red Flag Audit** first so Viva Mode avoids recycling the same traps—"
                "or generate your question bank now to start immediately."
            )
        else:
            st.info("Red Flag Audit complete. Generate your Viva question bank to begin.")
        return

    questions = bank.questions
    total_q = len(questions)
    completed_ids = {
        q.id for q in questions if f"viva:{q.id}" in st.session_state.turn_records
    }
    st.progress(
        len(completed_ids) / total_q,
        text=f"Completed {len(completed_ids)} of {total_q} questions",
    )

    nav_prev, nav_sel, nav_next = st.columns([1, 4.5, 1])
    current_idx = max(0, min(st.session_state.viva_index, total_q - 1))

    with nav_prev:
        if st.button("Prev", key="viva_prev", width="stretch", disabled=(current_idx == 0)):
            st.session_state.viva_index = current_idx - 1
            st.rerun()

    with nav_next:
        if st.button("Next", key="viva_next", width="stretch", disabled=(current_idx >= total_q - 1)):
            st.session_state.viva_index = current_idx + 1
            st.rerun()

    with nav_sel:
        labels = [
            f"{'[Done] ' if q.id in completed_ids else ''}{q.id} · {q.bloom_level} — {q.source_section} (p.{q.source_page})"
            for q in questions
        ]
        chosen_idx = st.selectbox(
            "Select Viva Question",
            options=list(range(total_q)),
            index=current_idx,
            format_func=lambda i: labels[i],
            label_visibility="collapsed",
            key="viva_selectbox",
        )
        if chosen_idx != current_idx:
            st.session_state.viva_index = chosen_idx
            st.rerun()

    q = questions[current_idx]
    ver = q_vers.get(q.id)
    record_key = f"viva:{q.id}"
    completed_record: Optional[TurnRecord] = st.session_state.turn_records.get(record_key)
    active_state: Optional[dict] = st.session_state.viva_active.get(q.id)

    render_question_card(q, ver)
    render_mate_lifeline(q)

    # Branch A: Completed
    if completed_record is not None:
        render_evaluation_card(
            report=report,
            user_gemini_key=user_gemini_key,
            record_key=record_key,
            evaluation=completed_record.evaluation,
            question=q,
            followups=completed_record.followups,
            initial_answer=completed_record.student_answer,
        )
        act1, act2 = st.columns([1, 1])
        with act1:
            if st.button("Retry Question", key=f"viva_retry_{q.id}", width="stretch"):
                st.session_state.turn_records.pop(record_key, None)
                st.session_state.viva_active.pop(q.id, None)
                st.session_state.mate_doubts.pop(record_key, None)
                st.rerun()
        with act2:
            if current_idx < total_q - 1:
                if st.button("Next Question", key=f"viva_next_done_{q.id}", type="primary", width="stretch"):
                    st.session_state.viva_index = current_idx + 1
                    st.rerun()
        return

    # Branch B: Active Follow-Up Probe State
    if active_state is not None:
        turn_num = len(active_state["followups"]) + 1
        st.markdown("**Oral Defense Transcript**")
        with st.container(border=True):
            st.caption("YOUR INITIAL ANSWER")
            st.write(active_state["initial_answer"])

            for idx_ex, ex in enumerate(active_state["followups"], start=1):
                st.divider()
                st.caption(f"EXAMINER PROBE #{idx_ex}")
                st.markdown(f"*{ex.probe_question}*")
                st.caption(f"YOUR REPLY #{idx_ex}")
                st.write(ex.student_reply)

        reason_html = (
            f'<div style="font-size: 0.85rem; opacity: 0.78; margin-top: 0.35rem;">'
            f'Probe focus: {_esc(active_state["pending_reason"])}</div>'
            if active_state.get("pending_reason")
            else ""
        )
        st.html(
            f"""
            <div class="vm-examiner-box">
                <div class="vm-kicker">Examiner Follow-Up · Turn {turn_num} of {MAX_VIVA_FOLLOWUPS}</div>
                <div class="vm-question-text" style="font-size: 1.18rem;">
                    “{_esc(active_state['pending_probe'])}”
                </div>
                {reason_html}
            </div>
            """
        )

        with st.form(key=f"viva_probe_form_{q.id}_{turn_num}"):
            probe_reply = st.text_area(
                "Your Follow-Up Defense",
                height=130,
                placeholder="Respond directly with concrete design mechanisms, edge-case handling, or trade-offs...",
            )
            b1, b2 = st.columns([2, 1])
            submit_probe = b1.form_submit_button(
                "Submit Follow-Up", type="primary", width="stretch"
            )
            skip_probe = b2.form_submit_button(
                "End Turn & View Feedback", width="stretch"
            )

        if skip_probe:
            st.session_state.turn_records[record_key] = TurnRecord(
                question=q,
                student_answer=active_state["initial_answer"],
                followups=active_state["followups"],
                evaluation=active_state["last_eval"],
                quote_verification=ver,
            )
            st.session_state.viva_active.pop(q.id, None)
            st.rerun()

        if submit_probe:
            if not probe_reply.strip():
                st.warning("Enter a short defense before submitting, or end the turn.")
                return
            updated_followups = active_state["followups"] + [
                FollowUpExchange(
                    probe_question=active_state["pending_probe"],
                    student_reply=probe_reply.strip(),
                )
            ]
            try:
                engine = _build_engine(user_gemini_key)
                with st.spinner("Examiner is reviewing your follow-up..."):
                    evaluation, meta = engine.evaluate_answer(
                        report=report,
                        question=q,
                        student_answer=active_state["initial_answer"],
                        followups=updated_followups,
                        max_followups=MAX_VIVA_FOLLOWUPS,
                        code_context=st.session_state.code_context,
                    )
                _record_call_meta(f"Viva Eval {q.id} (F{turn_num})", meta)

                if evaluation.followup_needed and evaluation.followup_question.strip():
                    st.session_state.viva_active[q.id] = {
                        "initial_answer": active_state["initial_answer"],
                        "followups": updated_followups,
                        "pending_probe": evaluation.followup_question.strip(),
                        "pending_reason": evaluation.followup_reason.strip(),
                        "last_eval": evaluation,
                    }
                else:
                    st.session_state.turn_records[record_key] = TurnRecord(
                        question=q,
                        student_answer=active_state["initial_answer"],
                        followups=updated_followups,
                        evaluation=evaluation,
                        quote_verification=ver,
                    )
                    st.session_state.viva_active.pop(q.id, None)
                st.rerun()
            except Exception as exc:
                st.error(f"Evaluation failed: {exc}")
        return

    # Branch C: Initial Answer Submission
    with st.form(key=f"viva_init_form_{q.id}"):
        student_ans = st.text_area(
            "Your Defense",
            height=155,
            placeholder="Explain your architecture choice, mechanism, and trade-offs using specifics from your report...",
        )
        submitted = st.form_submit_button("Submit Defense", type="primary", width="stretch")

    if submitted:
        if not student_ans.strip():
            st.warning("Write an answer before submitting.")
            return
        try:
            engine = _build_engine(user_gemini_key)
            with st.spinner("Examiner is assessing your answer..."):
                evaluation, meta = engine.evaluate_answer(
                    report=report,
                    question=q,
                    student_answer=student_ans.strip(),
                    followups=[],
                    max_followups=MAX_VIVA_FOLLOWUPS,
                    code_context=st.session_state.code_context,
                )
            _record_call_meta(f"Viva Eval {q.id}", meta)

            if evaluation.followup_needed and evaluation.followup_question.strip():
                st.session_state.viva_active[q.id] = {
                    "initial_answer": student_ans.strip(),
                    "followups": [],
                    "pending_probe": evaluation.followup_question.strip(),
                    "pending_reason": evaluation.followup_reason.strip(),
                    "last_eval": evaluation,
                }
            else:
                st.session_state.turn_records[record_key] = TurnRecord(
                    question=q,
                    student_answer=student_ans.strip(),
                    followups=[],
                    evaluation=evaluation,
                    quote_verification=ver,
                )
            st.rerun()
        except Exception as exc:
            st.error(f"Evaluation failed: {exc}")


# ---------------------------------------------------------------------------
# Tab 3: Rapid Fire Mode (Timed Precision Drill — Day 4)
# ---------------------------------------------------------------------------

def render_rapid_fire_tab(report: ParsedReport, user_gemini_key: str) -> None:
    st.html(
        """
        <div class="vm-kicker">03 / Timed Precision Drill</div>
        <div class="vm-section-head">Rapid Fire Mode</div>
        """
    )
    st.caption(
        f"Eliminates rambling under pressure: strict time target, hard {RAPID_FIRE_MAX_CHARS}-character cap "
        "(~65–75 words), zero follow-ups, and instant keyword-conciseness grading."
    )

    bank: Optional[QuestionBank] = st.session_state.question_banks.get("rapid_fire")
    q_vers: dict[str, QuoteVerification] = st.session_state.question_verifications.get("rapid_fire", {})

    c1, c2, c3 = st.columns([1.1, 1.1, 1.6])
    with c1:
        num_q = st.slider(
            "Questions",
            min_value=4,
            max_value=10,
            value=6,
            step=2,
            key="rapid_num_questions",
        )
    with c2:
        limit_sec = st.selectbox(
            "Time limit per question",
            options=[30, 45, 60],
            index=1,
            format_func=lambda s: f"{s} seconds",
            key="rapid_limit_select",
        )
        st.session_state.rapid_limit_sec = int(limit_sec)
    with c3:
        st.write("")
        gen_label = "Generate Rapid Fire Drill" if bank is None else "Regenerate Drill"
        if st.button(gen_label, key="gen_rapid_btn", type="primary" if bank is None else "secondary"):
            try:
                engine = _build_engine(user_gemini_key)
                with st.spinner(f"Building {num_q}-question Rapid Fire drill..."):
                    new_bank, meta = engine.generate_question_bank(
                        report=report,
                        mode="rapid_fire",
                        num_questions=num_q,
                        code_context=st.session_state.code_context,
                        prior_audit=st.session_state.red_flag_audit,
                    )
                    new_vers = verify_question_bank(report, new_bank)

                st.session_state.question_banks["rapid_fire"] = new_bank
                st.session_state.question_verifications["rapid_fire"] = new_vers
                st.session_state.rapid_index = 0
                st.session_state.rapid_started_at = {}
                _clear_mode_records("rapid_fire")
                _record_call_meta(f"Rapid Fire Bank ({num_q}Q)", meta)
                st.rerun()
            except Exception as exc:
                st.error(f"Rapid Fire generation failed: {exc}")
                return

    if bank is None or not bank.questions:
        st.info("Generate a **Rapid Fire Drill** to practice crisp 30–45 second answers under a live clock.")
        return

    questions = bank.questions
    total_q = len(questions)
    completed_ids = {
        q.id for q in questions if f"rapid_fire:{q.id}" in st.session_state.turn_records
    }
    st.progress(
        len(completed_ids) / total_q,
        text=f"Completed {len(completed_ids)} of {total_q} rapid-fire prompts",
    )

    nav_prev, nav_sel, nav_next = st.columns([1, 4.5, 1])
    current_idx = max(0, min(st.session_state.rapid_index, total_q - 1))

    with nav_prev:
        if st.button("Prev", key="rapid_prev", width="stretch", disabled=(current_idx == 0)):
            st.session_state.rapid_index = current_idx - 1
            st.rerun()

    with nav_next:
        if st.button("Next", key="rapid_next", width="stretch", disabled=(current_idx >= total_q - 1)):
            st.session_state.rapid_index = current_idx + 1
            st.rerun()

    with nav_sel:
        labels = [
            f"{'[Done] ' if q.id in completed_ids else ''}{q.id} · {q.bloom_level} — {q.source_section} (p.{q.source_page})"
            for q in questions
        ]
        chosen_idx = st.selectbox(
            "Select Rapid Fire Question",
            options=list(range(total_q)),
            index=current_idx,
            format_func=lambda i: labels[i],
            label_visibility="collapsed",
            key="rapid_selectbox",
        )
        if chosen_idx != current_idx:
            st.session_state.rapid_index = chosen_idx
            st.rerun()

    q = questions[current_idx]
    ver = q_vers.get(q.id)
    record_key = f"rapid_fire:{q.id}"
    completed_record: Optional[TurnRecord] = st.session_state.turn_records.get(record_key)
    started_at: Optional[float] = st.session_state.rapid_started_at.get(q.id)

    # Branch A: Already completed
    if completed_record is not None:
        render_question_card(q, ver)
        with st.expander("Grounded Manuscript Quote", expanded=False):
            st.html(f'<div class="vm-quote" style="margin:0.2rem 0;">“{_esc(q.exact_quote)}”</div>')
        render_evaluation_card(
            report=report,
            user_gemini_key=user_gemini_key,
            record_key=record_key,
            evaluation=completed_record.evaluation,
            question=q,
            followups=[],
            initial_answer=completed_record.student_answer,
            elapsed_seconds=completed_record.elapsed_seconds,
            was_overtime=completed_record.was_overtime,
        )
        act1, act2 = st.columns([1, 1])
        with act1:
            if st.button("Retry Under Clock", key=f"rapid_retry_{q.id}", width="stretch"):
                st.session_state.turn_records.pop(record_key, None)
                st.session_state.rapid_started_at.pop(q.id, None)
                st.session_state.mate_doubts.pop(record_key, None)
                st.rerun()
        with act2:
            if current_idx < total_q - 1:
                if st.button("Next Rapid Question", key=f"rapid_next_done_{q.id}", type="primary", width="stretch"):
                    st.session_state.rapid_index = current_idx + 1
                    st.rerun()
        return

    # Branch B: Ready Gate (Question hidden until student starts the timer)
    if started_at is None:
        st.html(
            f"""
            <div class="vm-examiner-box">
                <div class="vm-kicker">Prompt Locked · Fair Timing Gate</div>
                <div class="vm-pill-row">
                    {_pill_html(q.id, "high")}
                    {_pill_html(q.bloom_level.upper())}
                    {_pill_html(f"SECTION: {q.source_section}")}
                    {_pill_html(f"{st.session_state.rapid_limit_sec}s CLOCK")}
                </div>
                <div style="font-size: 0.94rem; opacity: 0.85;">
                    Click below to reveal the question and start your {st.session_state.rapid_limit_sec}-second countdown.
                    Keep your answer under {RAPID_FIRE_MAX_CHARS} characters.
                </div>
            </div>
            """
        )
        if st.button(
            f"Reveal {q.id} & Start {st.session_state.rapid_limit_sec}s Clock",
            key=f"rapid_start_{q.id}",
            type="primary",
        ):
            st.session_state.rapid_started_at[q.id] = time.time()
            st.rerun()
        return

    # Branch C: Live Timed Prompt
    _render_rapid_timer(started_at, st.session_state.rapid_limit_sec)
    render_question_card(q, ver)

    with st.form(key=f"rapid_form_{q.id}"):
        rapid_ans = st.text_area(
            f"Your Crisp Answer (max {RAPID_FIRE_MAX_CHARS} chars)",
            height=115,
            max_chars=RAPID_FIRE_MAX_CHARS,
            placeholder="Hit the core mechanism and reason in 2–3 sharp sentences...",
        )
        b1, b2 = st.columns([2.2, 1])
        submitted = b1.form_submit_button("Submit Timed Answer", type="primary", width="stretch")
        reset_clock = b2.form_submit_button("Reset Timer", width="stretch")

    if reset_clock:
        st.session_state.rapid_started_at[q.id] = time.time()
        st.rerun()

    if submitted:
        if not rapid_ans.strip():
            st.warning("Type a concise answer before submitting.")
            return
        elapsed = round(max(0.1, time.time() - started_at), 1)
        was_overtime = elapsed > st.session_state.rapid_limit_sec
        try:
            engine = _build_engine(user_gemini_key)
            with st.spinner("Grading speed & precision..."):
                evaluation, meta = engine.evaluate_answer(
                    report=report,
                    question=q,
                    student_answer=rapid_ans.strip(),
                    followups=[],
                    max_followups=0,
                    elapsed_seconds=elapsed,
                    rapid_fire_limit_sec=st.session_state.rapid_limit_sec,
                    code_context=st.session_state.code_context,
                )
            _record_call_meta(f"Rapid Eval {q.id}", meta)
            st.session_state.turn_records[record_key] = TurnRecord(
                question=q,
                student_answer=rapid_ans.strip(),
                followups=[],
                evaluation=evaluation,
                quote_verification=ver,
                elapsed_seconds=elapsed,
                was_overtime=was_overtime,
            )
            st.session_state.rapid_started_at.pop(q.id, None)
            st.rerun()
        except Exception as exc:
            st.error(f"Evaluation failed: {exc}")


# ---------------------------------------------------------------------------
# Tab 4: Job Interview Mode (Systems Trade-Offs & Code Verification — Day 4)
# ---------------------------------------------------------------------------

def render_job_interview_tab(report: ParsedReport, user_gemini_key: str) -> None:
    st.html(
        """
        <div class="vm-kicker">04 / Systems &amp; Engineering Trade-Offs</div>
        <div class="vm-section-head">Job Interview Mode</div>
        """
    )
    st.caption(
        "Skips academic boilerplate and drills into 10x scalability bottlenecks, failure boundaries, "
        "security assumptions, and real-world engineering ownership."
    )

    if st.session_state.code_filenames:
        st.success(
            "Code cross-check active: questions will verify report claims against "
            + ", ".join(f"`{name}`" for name in st.session_state.code_filenames)
            + "."
        )
    else:
        st.caption(
            "Optional tip: attach 1–3 core source files in the sidebar to include report-vs-code cross-check questions."
        )

    bank: Optional[QuestionBank] = st.session_state.question_banks.get("job_interview")
    q_vers: dict[str, QuoteVerification] = st.session_state.question_verifications.get("job_interview", {})

    ctrl1, ctrl2 = st.columns([1.2, 2])
    with ctrl1:
        num_q = st.slider(
            "Interview questions",
            min_value=4,
            max_value=10,
            value=6,
            step=2,
            key="job_num_questions",
        )
    with ctrl2:
        st.write("")
        gen_label = "Generate Interview Questions" if bank is None else "Regenerate Interview Bank"
        if st.button(gen_label, key="gen_job_btn", type="primary" if bank is None else "secondary"):
            try:
                engine = _build_engine(user_gemini_key)
                with st.spinner(f"Drafting {num_q} senior engineering interview questions..."):
                    new_bank, meta = engine.generate_question_bank(
                        report=report,
                        mode="job_interview",
                        num_questions=num_q,
                        code_context=st.session_state.code_context,
                        prior_audit=st.session_state.red_flag_audit,
                    )
                    new_vers = verify_question_bank(report, new_bank)

                st.session_state.question_banks["job_interview"] = new_bank
                st.session_state.question_verifications["job_interview"] = new_vers
                st.session_state.job_index = 0
                _clear_mode_records("job_interview")
                _record_call_meta(f"Job Bank ({num_q}Q)", meta)
                st.rerun()
            except Exception as exc:
                st.error(f"Interview generation failed: {exc}")
                return

    if bank is None or not bank.questions:
        st.info("Generate a **Job Interview** set to defend your architecture like a technical hiring round.")
        return

    questions = bank.questions
    total_q = len(questions)
    completed_ids = {
        q.id for q in questions if f"job_interview:{q.id}" in st.session_state.turn_records
    }
    st.progress(
        len(completed_ids) / total_q,
        text=f"Completed {len(completed_ids)} of {total_q} interview questions",
    )

    nav_prev, nav_sel, nav_next = st.columns([1, 4.5, 1])
    current_idx = max(0, min(st.session_state.job_index, total_q - 1))

    with nav_prev:
        if st.button("Prev", key="job_prev", width="stretch", disabled=(current_idx == 0)):
            st.session_state.job_index = current_idx - 1
            st.rerun()

    with nav_next:
        if st.button("Next", key="job_next", width="stretch", disabled=(current_idx >= total_q - 1)):
            st.session_state.job_index = current_idx + 1
            st.rerun()

    with nav_sel:
        labels = [
            f"{'[Done] ' if q.id in completed_ids else ''}{q.id} · {q.bloom_level} — {q.source_section} (p.{q.source_page})"
            for q in questions
        ]
        chosen_idx = st.selectbox(
            "Select Interview Question",
            options=list(range(total_q)),
            index=current_idx,
            format_func=lambda i: labels[i],
            label_visibility="collapsed",
            key="job_selectbox",
        )
        if chosen_idx != current_idx:
            st.session_state.job_index = chosen_idx
            st.rerun()

    q = questions[current_idx]
    ver = q_vers.get(q.id)
    record_key = f"job_interview:{q.id}"
    completed_record: Optional[TurnRecord] = st.session_state.turn_records.get(record_key)

    render_question_card(q, ver)
    render_mate_lifeline(q)

    if completed_record is not None:
        render_evaluation_card(
            report=report,
            user_gemini_key=user_gemini_key,
            record_key=record_key,
            evaluation=completed_record.evaluation,
            question=q,
            followups=[],
            initial_answer=completed_record.student_answer,
        )
        act1, act2 = st.columns([1, 1])
        with act1:
            if st.button("Retry Question", key=f"job_retry_{q.id}", width="stretch"):
                st.session_state.turn_records.pop(record_key, None)
                st.session_state.mate_doubts.pop(record_key, None)
                st.rerun()
        with act2:
            if current_idx < total_q - 1:
                if st.button("Next Interview Question", key=f"job_next_done_{q.id}", type="primary", width="stretch"):
                    st.session_state.job_index = current_idx + 1
                    st.rerun()
        return

    with st.form(key=f"job_form_{q.id}"):
        job_ans = st.text_area(
            "Your Engineering Answer",
            height=165,
            placeholder="Walk through concrete bottlenecks, trade-offs, failure handling, or what you would change in production...",
        )
        submitted = st.form_submit_button("Submit Engineering Answer", type="primary", width="stretch")

    if submitted:
        if not job_ans.strip():
            st.warning("Write your answer before submitting.")
            return
        try:
            engine = _build_engine(user_gemini_key)
            with st.spinner("Interviewer is assessing your trade-offs..."):
                evaluation, meta = engine.evaluate_answer(
                    report=report,
                    question=q,
                    student_answer=job_ans.strip(),
                    followups=[],
                    max_followups=0,
                    code_context=st.session_state.code_context,
                )
            _record_call_meta(f"Job Eval {q.id}", meta)
            st.session_state.turn_records[record_key] = TurnRecord(
                question=q,
                student_answer=job_ans.strip(),
                followups=[],
                evaluation=evaluation,
                quote_verification=ver,
            )
            st.rerun()
        except Exception as exc:
            st.error(f"Evaluation failed: {exc}")


# ---------------------------------------------------------------------------
# Tab 5: Recovery Sheet Preview (Full .md / .pdf Export Hooks in Day 5)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Tab 5: Weak-Spot Recovery Sheet & Downloads (.md / .pdf — Day 5)
# ---------------------------------------------------------------------------

def render_recovery_tab(report: ParsedReport) -> None:
    st.html(
        """
        <div class="vm-kicker">05 / Pre-Exam Dossier</div>
        <div class="vm-section-head">Weak-Spot Recovery Sheet</div>
        """
    )
    st.caption(
        "Compiles your lowest-scoring answers, missed concepts, Mate clarifications, and Red Flag traps "
        "into a last-minute revision sheet you can keep even after closing this tab."
    )

    records: list[TurnRecord] = list(st.session_state.turn_records.values())
    audit: Optional[RedFlagAudit] = st.session_state.red_flag_audit

    if not records and audit is None:
        st.info(
            "Run the **Red Flag Audit** or complete at least one question in **Viva**, **Rapid Fire**, "
            "or **Job Interview** mode to unlock your downloadable `.md` and `.pdf` recovery sheet."
        )
        return

    # Aggregate verification telemetry across audit + all modes
    all_vers: list[QuoteVerification] = list(st.session_state.red_flag_verifications)
    for q_map in st.session_state.question_verifications.values():
        all_vers.extend(q_map.values())

    if records:
        avg_tech = sum(r.evaluation.scores.technical_accuracy for r in records) / len(records)
        avg_spec = sum(r.evaluation.scores.report_specificity for r in records) / len(records)
        avg_conc = sum(r.evaluation.scores.conciseness_and_clarity for r in records) / len(records)
        rapid_recs = [r for r in records if r.question.mode == "rapid_fire"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Answered (All Modes)", len(records))
        c2.metric("Avg Accuracy", f"{avg_tech:.1f} / 5")
        c3.metric("Avg Specificity", f"{avg_spec:.1f} / 5")
        c4.metric("Avg Clarity", f"{avg_conc:.1f} / 5")

        if rapid_recs:
            on_time = sum(1 for r in rapid_recs if not r.was_overtime)
            st.caption(f"Rapid Fire pacing: {on_time}/{len(rapid_recs)} answered within the clock.")

    # Export Configuration Controls
    st.divider()
    opt1, opt2 = st.columns(2)
    with opt1:
        weak_only = st.checkbox(
            "Export weak spots only (avg < 4.0/5 or non-Strong)",
            value=False,
            disabled=(not records),
            key="export_weak_only",
        )
    with opt2:
        include_audit = st.checkbox(
            "Include Pre-Viva Red Flag traps & defense strategies",
            value=(audit is not None),
            disabled=(audit is None),
            key="export_include_audit",
        )

    md_content = build_recovery_markdown(
        report=report,
        records=records,
        audit=audit,
        mate_doubts=st.session_state.mate_doubts,
        verifications=all_vers,
        include_audit=include_audit,
        weak_only=weak_only,
    )
    pdf_bytes = build_recovery_pdf(
        report=report,
        records=records,
        audit=audit,
        mate_doubts=st.session_state.mate_doubts,
        verifications=all_vers,
        include_audit=include_audit,
        weak_only=weak_only,
    )

    stem = safe_export_stem(report.filename)
    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            label="Download Recovery Sheet (.pdf)",
            data=pdf_bytes,
            file_name=f"VivaMate_{stem}_Recovery.pdf",
            mime="application/pdf",
            type="primary",
            on_click="ignore",
            width="stretch",
        )
    with dl2:
        st.download_button(
            label="Download Recovery Sheet (.md)",
            data=md_content,
            file_name=f"VivaMate_{stem}_Recovery.md",
            mime="text/markdown",
            on_click="ignore",
            width="stretch",
        )

    # On-Screen Ranked Preview
    if records:
        st.divider()
        ranked = rank_records(records, weak_only=weak_only)
        if not ranked:
            st.success("All answered questions scored Strong (>= 4.0/5). Uncheck 'weak spots only' to view every turn.")
        else:
            st.caption("Preview (ordered from lowest average rubric score to highest):")
            for rec in ranked:
                avg_s = average_turn_score(rec)
                mode_tag = rec.question.mode.replace("_", " ").upper()
                record_key = f"{rec.question.mode}:{rec.question.id}"
                with st.expander(
                    f"[{mode_tag}] {rec.question.id} · {rec.question.source_section} "
                    f"(PDF p.{rec.question.source_page}) — Avg {avg_s:.1f}/5 ({rec.evaluation.verdict})"
                ):
                    if rec.evaluation.missing_points:
                        st.markdown("**Missed Points:**")
                        for mp in rec.evaluation.missing_points:
                            st.markdown(f"- {mp}")
                    st.markdown(f"**Spoken-Ready Recovery Answer:** {rec.evaluation.sample_answer}")
                    doubts = st.session_state.mate_doubts.get(record_key, [])
                    if doubts:
                        st.markdown("**Mate Clarifications:**")
                        for dq, da in doubts:
                            st.markdown(f"- *{dq}* — {da}")
# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    inject_editorial_styles()
    _init_session_state()
    user_gemini_key = render_sidebar()

    report: Optional[ParsedReport] = st.session_state.parsed_report

    if report is None:
        render_landing_desk()
        return

    st.html(
        f"""
        <div class="vm-kicker">Active Manuscript</div>
        <div style="font-family: var(--vm-serif); font-size: 1.75rem; font-weight: 600; margin-bottom: 0.35rem;">
            {_esc(report.filename)}
        </div>
        """
    )

    tab_audit, tab_viva, tab_rapid, tab_job, tab_recovery = st.tabs(
        [
            "01 / RED FLAG AUDIT",
            "02 / VIVA MODE",
            "03 / RAPID FIRE",
            "04 / JOB INTERVIEW",
            "05 / RECOVERY SHEET",
        ]
    )

    with tab_audit:
        render_red_flag_tab(report, user_gemini_key)

    with tab_viva:
        render_viva_tab(report, user_gemini_key)

    with tab_rapid:
        render_rapid_fire_tab(report, user_gemini_key)

    with tab_job:
        render_job_interview_tab(report, user_gemini_key)

    with tab_recovery:
        render_recovery_tab(report)


if __name__ == "__main__":
    main()
