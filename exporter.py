from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Optional

from fpdf import FPDF

from schemas import ParsedReport, QuoteVerification, RedFlagAudit, TurnRecord
from verifier import compute_verification_summary


# ---------------------------------------------------------------------------
# Helpers: Scoring, Filename Sanitization & Latin-1 PDF Normalization
# ---------------------------------------------------------------------------

def safe_export_stem(filename: str) -> str:
    """Turn an uploaded PDF filename into a clean export filename stem."""
    stem = Path(filename).stem
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_")
    return cleaned[:60] or "project_report"


def average_turn_score(rec: TurnRecord) -> float:
    s = rec.evaluation.scores
    return (s.technical_accuracy + s.report_specificity + s.conciseness_and_clarity) / 3.0


def rank_records(
    records: list[TurnRecord],
    weak_only: bool = False,
    weak_threshold: float = 4.0,
) -> list[TurnRecord]:
    ranked = sorted(records, key=lambda r: (average_turn_score(r), r.question.source_page))
    if weak_only:
        return [
            r
            for r in ranked
            if average_turn_score(r) < weak_threshold or r.evaluation.verdict != "Strong"
        ]
    return ranked


def _pdf_safe(text: str) -> str:
    """Sanitize Unicode punctuation and break oversized tokens for fpdf2 core fonts."""
    if not text:
        return ""
    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": " -- ",
        "\u2026": "...",
        "\u2022": "-",
        "\u00b7": "|",
        "\u2192": "->",
        "\u2190": "<-",
        "\u2264": "<=",
        "\u2265": ">=",
        "\u00a0": " ",
        "\ufb01": "fi",
        "\ufb02": "fl",
    }
    out = str(text)
    for src, dst in replacements.items():
        out = out.replace(src, dst)

    # Collapse unsupported code points safely to ASCII fallback
    out = out.encode("latin-1", errors="replace").decode("latin-1")

    # Prevent fpdf2 horizontal overflow on unbroken long paths/URLs
    def _break_long_token(match: re.Match[str]) -> str:
        tok = match.group(0)
        return " ".join(tok[i : i + 64] for i in range(0, len(tok), 64))

    return re.sub(r"\S{72,}", _break_long_token, out)


# ---------------------------------------------------------------------------
# 1. Markdown Recovery Cheat Sheet Builder
# ---------------------------------------------------------------------------

def build_recovery_markdown(
    report: ParsedReport,
    records: list[TurnRecord],
    audit: Optional[RedFlagAudit] = None,
    mate_doubts: Optional[dict[str, list[tuple[str, str]]]] = None,
    verifications: Optional[list[QuoteVerification]] = None,
    include_audit: bool = True,
    weak_only: bool = False,
) -> str:
    mate_doubts = mate_doubts or {}
    selected = rank_records(records, weak_only=weak_only)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    title = audit.report_title_guess if audit else report.filename

    lines: list[str] = [
        f"# VivaMate Recovery Cheat Sheet — {title}",
        "",
        f"- **Source PDF:** `{report.filename}` ({len(report.kept_pages)}/{report.total_pages} body pages kept; {report.boilerplate_reduction_pct:.1f}% boilerplate stripped)",
        f"- **Generated:** {now_str}",
    ]

    if verifications:
        v_sum = compute_verification_summary(verifications)
        lines.append(
            f"- **Grounded Citation Verification:** {v_sum['verified_count']}/{v_sum['total']} "
            f"({v_sum['validity_rate_pct']}%) verified locally via RapidFuzz"
        )

    if records:
        avg_acc = sum(r.evaluation.scores.technical_accuracy for r in records) / len(records)
        avg_spec = sum(r.evaluation.scores.report_specificity for r in records) / len(records)
        avg_clar = sum(r.evaluation.scores.conciseness_and_clarity for r in records) / len(records)
        lines.append(
            f"- **Practice Summary ({len(records)} answered):** "
            f"Accuracy {avg_acc:.1f}/5 · Specificity {avg_spec:.1f}/5 · Clarity {avg_clar:.1f}/5"
        )
        rapid_recs = [r for r in records if r.question.mode == "rapid_fire"]
        if rapid_recs:
            on_time = sum(1 for r in rapid_recs if not r.was_overtime)
            lines.append(f"- **Rapid Fire Pacing:** {on_time}/{len(rapid_recs)} answered on time")

    lines.append("")
    lines.append("> *Note: Scores are formative guidance to pinpoint weak spots before your viva—not an official grade.*")
    lines.append("")

    # Section 1: Weak-Spot Question Recovery
    if selected:
        scope_label = "Weak Spots Only (< 4.0/5 or non-Strong)" if weak_only else "All Answered Questions (Weakest First)"
        lines.extend([f"## 1. Practice Recovery Cards ({scope_label})", ""])

        for idx, rec in enumerate(selected, start=1):
            q = rec.question
            ev = rec.evaluation
            avg_s = average_turn_score(rec)
            mode_tag = q.mode.replace("_", " ").upper()
            record_key = f"{q.mode}:{q.id}"

            timing_part = ""
            if rec.elapsed_seconds is not None:
                status = "OVERTIME" if rec.was_overtime else "ON TIME"
                timing_part = f" | Timing: {rec.elapsed_seconds:.1f}s ({status})"

            lines.extend(
                [
                    f"### {idx}. [{mode_tag}] {q.id} — {q.source_section} (PDF p.{q.source_page})",
                    f"**Verdict:** {ev.verdict} | **Avg:** {avg_s:.1f}/5 "
                    f"(Accuracy {ev.scores.technical_accuracy}/5, Specificity {ev.scores.report_specificity}/5, "
                    f"Clarity {ev.scores.conciseness_and_clarity}/5) | **Bloom:** {q.bloom_level}{timing_part}",
                    "",
                    f"**Question:** {q.question_text}",
                    "",
                    f"> *Report Excerpt (PDF p.{q.source_page}):* \"{q.exact_quote}\"",
                    "",
                ]
            )

            if ev.missing_points:
                lines.append("**Missed Points:**")
                for mp in ev.missing_points:
                    lines.append(f"- {mp}")
                lines.append("")

            if ev.suggested_improvements:
                lines.append("**How to Tighten Your Defense:**")
                for imp in ev.suggested_improvements:
                    lines.append(f"- {imp}")
                lines.append("")

            lines.extend(
                [
                    "**Spoken-Ready Recovery Answer:**",
                    ev.sample_answer,
                    "",
                ]
            )

            doubts = mate_doubts.get(record_key, [])
            if doubts:
                lines.append("**Mate Clarifications:**")
                for d_q, d_a in doubts:
                    lines.append(f"- **Q:** {d_q}")
                    lines.append(f"  - **Mate:** {d_a}")
                lines.append("")

            lines.append("---")
            lines.append("")
    elif records and weak_only:
        lines.extend(
            [
                "## 1. Practice Recovery Cards",
                "",
                "No weak spots matched the filter—all answered questions scored Strong (>= 4.0/5).",
                "",
            ]
        )

    # Section 2: Pre-Viva Red Flag Audit
    if include_audit and audit and audit.red_flags:
        sec_num = "2" if records else "1"
        lines.extend([f"## {sec_num}. Pre-Viva Red Flag Traps & Defense Strategies", ""])
        if audit.core_tech_stack:
            lines.append(f"**Core Tech Stack:** {', '.join(audit.core_tech_stack)}")
            lines.append("")

        for idx, flag in enumerate(audit.red_flags, start=1):
            lines.extend(
                [
                    f"### Trap {idx}: [{flag.severity}] {flag.category} — {flag.source_section} (PDF p.{flag.source_page})",
                    f"> \"{flag.exact_quote}\"",
                    "",
                    f"- **Weakness:** {flag.critique}",
                    f"- **Likely Examiner Question:** {flag.likely_examiner_trap}",
                    f"- **How to Defend:** {flag.how_to_defend}",
                    "",
                ]
            )

    return "\n".join(lines).strip() + "\n"


# ---------------------------------------------------------------------------
# 2. Print-Ready PDF Recovery Cheat Sheet Builder (fpdf2)
# ---------------------------------------------------------------------------

class _VivaMatePDF(FPDF):
    def __init__(self, doc_label: str) -> None:
        super().__init__(orientation="P", unit="mm", format="A4")
        self.doc_label = _pdf_safe(doc_label)[:70]
        self.set_margins(16, 16, 16)
        self.set_auto_page_break(auto=True, margin=16)

    def header(self) -> None:
        if self.page_no() == 1:
            return
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(115, 115, 120)
        self.cell(0, 6, f"VivaMate Recovery Sheet  |  {self.doc_label}", new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(220, 215, 207)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(3)

    def footer(self) -> None:
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120, 120, 125)
        self.cell(
            0,
            6,
            f"Formative viva guidance (not an official grade)   |   Page {self.page_no()} of {{nb}}",
            align="C",
        )


def _pdf_section_heading(pdf: _VivaMatePDF, kicker: str, title: str) -> None:
    pdf.ln(3)
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Courier", "B", 8)
    pdf.set_text_color(180, 62, 43)  # Terracotta accent
    pdf.cell(0, 4.5, _pdf_safe(kicker.upper()), new_x="LMARGIN", new_y="NEXT")

    pdf.set_x(pdf.l_margin)
    pdf.set_font("Times", "B", 14)
    pdf.set_text_color(24, 24, 27)
    pdf.multi_cell(0, 6.5, _pdf_safe(title), new_x="LMARGIN", new_y="NEXT")

    pdf.set_draw_color(180, 62, 43)
    pdf.line(pdf.l_margin, pdf.get_y() + 1, pdf.w - pdf.r_margin, pdf.get_y() + 1)
    pdf.ln(4)


def _pdf_labeled_block(
    pdf: _VivaMatePDF,
    label: str,
    body: str,
    accent_rgb: tuple[int, int, int] = (24, 24, 27),
    italic_body: bool = False,
    fill_bg: bool = False,
) -> None:
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "B", 8.5)
    pdf.set_text_color(*accent_rgb)
    pdf.cell(0, 4.5, _pdf_safe(label), new_x="LMARGIN", new_y="NEXT")

    pdf.set_x(pdf.l_margin)
    pdf.set_font("Times" if italic_body else "Helvetica", "I" if italic_body else "", 9.5)
    pdf.set_text_color(35, 35, 40)
    if fill_bg:
        pdf.set_fill_color(244, 241, 236)
        pdf.multi_cell(0, 5.2, _pdf_safe(body), fill=True, new_x="LMARGIN", new_y="NEXT")
    else:
        pdf.multi_cell(0, 5.0, _pdf_safe(body), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1.8)


def _pdf_bullet_list(pdf: _VivaMatePDF, label: str, items: list[str]) -> None:
    if not items:
        return
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "B", 8.5)
    pdf.set_text_color(40, 40, 46)
    pdf.cell(0, 4.5, _pdf_safe(label), new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "", 9.2)
    pdf.set_text_color(45, 45, 52)
    for item in items:
        pdf.set_x(pdf.l_margin + 3)
        pdf.multi_cell(pdf.epw - 3, 4.8, _pdf_safe(f"- {item}"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1.8)


def build_recovery_pdf(
    report: ParsedReport,
    records: list[TurnRecord],
    audit: Optional[RedFlagAudit] = None,
    mate_doubts: Optional[dict[str, list[tuple[str, str]]]] = None,
    verifications: Optional[list[QuoteVerification]] = None,
    include_audit: bool = True,
    weak_only: bool = False,
) -> bytes:
    """Render an in-memory A4 PDF recovery sheet and return raw PDF bytes."""
    mate_doubts = mate_doubts or {}
    selected = rank_records(records, weak_only=weak_only)
    title = audit.report_title_guess if audit else report.filename
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")

    pdf = _VivaMatePDF(doc_label=title)
    pdf.alias_nb_pages()
    pdf.add_page()

    # Masthead
    pdf.set_font("Courier", "B", 8.5)
    pdf.set_text_color(180, 62, 43)
    pdf.cell(0, 5, "VIVAMATE  |  PRE-EXAM RECOVERY DOSSIER", new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Times", "B", 18)
    pdf.set_text_color(24, 24, 27)
    pdf.multi_cell(0, 8, _pdf_safe(title), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1.5)

    # Summary metadata box
    meta_lines = [
        f"Source PDF: {report.filename} ({len(report.kept_pages)}/{report.total_pages} body pages; {report.boilerplate_reduction_pct:.1f}% boilerplate cut) | Generated: {now_str}"
    ]
    if verifications:
        v_sum = compute_verification_summary(verifications)
        meta_lines.append(
            f"Citation Grounding: {v_sum['verified_count']}/{v_sum['total']} ({v_sum['validity_rate_pct']}%) verified locally via RapidFuzz"
        )
    if records:
        avg_acc = sum(r.evaluation.scores.technical_accuracy for r in records) / len(records)
        avg_spec = sum(r.evaluation.scores.report_specificity for r in records) / len(records)
        avg_clar = sum(r.evaluation.scores.conciseness_and_clarity for r in records) / len(records)
        meta_lines.append(
            f"Session Averages ({len(records)} answered): Accuracy {avg_acc:.1f}/5 | Specificity {avg_spec:.1f}/5 | Clarity {avg_clar:.1f}/5"
        )

    pdf.set_fill_color(244, 241, 236)
    pdf.set_draw_color(218, 212, 204)
    pdf.set_font("Helvetica", "", 8.8)
    pdf.set_text_color(55, 55, 62)
    pdf.multi_cell(
        0,
        5.0,
        _pdf_safe("\n".join(meta_lines)),
        border=1,
        fill=True,
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(3)

    # Section 1: Practice Recovery Cards
    if selected:
        scope = "Weak Spots Only" if weak_only else "All Answered Questions (Weakest First)"
        _pdf_section_heading(pdf, "01 / Practice Debrief", f"Recovery Cards — {scope}")

        for idx, rec in enumerate(selected, start=1):
            q = rec.question
            ev = rec.evaluation
            avg_s = average_turn_score(rec)
            mode_tag = q.mode.replace("_", " ").upper()
            record_key = f"{q.mode}:{q.id}"

            if pdf.get_y() > 235:
                pdf.add_page()

            timing_str = ""
            if rec.elapsed_seconds is not None:
                timing_str = f" | {rec.elapsed_seconds:.1f}s ({'OVERTIME' if rec.was_overtime else 'ON TIME'})"

            pdf.set_x(pdf.l_margin)
            pdf.set_font("Courier", "B", 8)
            pdf.set_text_color(180, 62, 43)
            pdf.multi_cell(
                0,
                4.5,
                _pdf_safe(
                    f"{idx}. [{mode_tag}] {q.id} | {q.bloom_level.upper()} | "
                    f"PDF p.{q.source_page} | VERDICT: {ev.verdict.upper()} ({avg_s:.1f}/5){timing_str}"
                ),
                new_x="LMARGIN",
                new_y="NEXT",
            )

            pdf.set_x(pdf.l_margin)
            pdf.set_font("Times", "B", 11)
            pdf.set_text_color(24, 24, 27)
            pdf.multi_cell(0, 5.4, _pdf_safe(q.question_text), new_x="LMARGIN", new_y="NEXT")

            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", "I", 8.3)
            pdf.set_text_color(105, 105, 112)
            pdf.multi_cell(
                0,
                4.5,
                _pdf_safe(
                    f"Section: {q.source_section} | Accuracy {ev.scores.technical_accuracy}/5, "
                    f"Specificity {ev.scores.report_specificity}/5, Clarity {ev.scores.conciseness_and_clarity}/5"
                ),
                new_x="LMARGIN",
                new_y="NEXT",
            )
            pdf.ln(1.5)

            _pdf_bullet_list(pdf, "Missed Points:", ev.missing_points)
            _pdf_bullet_list(pdf, "How to Tighten Your Defense:", ev.suggested_improvements)
            _pdf_labeled_block(
                pdf,
                "Spoken-Ready Recovery Answer:",
                ev.sample_answer,
                accent_rgb=(47, 111, 85),  # Mate sage
                fill_bg=True,
            )

            doubts = mate_doubts.get(record_key, [])
            if doubts:
                doubt_lines = [f"Q: {dq} -> Mate: {da}" for dq, da in doubts]
                _pdf_bullet_list(pdf, "Mate Clarifications:", doubt_lines)

            pdf.set_draw_color(222, 218, 210)
            pdf.line(pdf.l_margin, pdf.get_y() + 1, pdf.w - pdf.r_margin, pdf.get_y() + 1)
            pdf.ln(4.5)

    elif records and weak_only:
        _pdf_section_heading(pdf, "01 / Practice Debrief", "No Weak Spots Flagged")
        pdf.set_font("Helvetica", "", 9.5)
        pdf.set_text_color(45, 45, 52)
        pdf.multi_cell(
            0,
            5.2,
            "All answered questions achieved Strong verdicts (>= 4.0/5). Switch off 'Weak spots only' to export the full session.",
            new_x="LMARGIN",
            new_y="NEXT",
        )
        pdf.ln(3)

    # Section 2: Pre-Viva Red Flag Audit
    if include_audit and audit and audit.red_flags:
        if records and pdf.get_y() > 220:
            pdf.add_page()
        kicker = "02 / Manuscript Audit" if records else "01 / Manuscript Audit"
        _pdf_section_heading(pdf, kicker, "Pre-Viva Red Flag Traps & Defense Strategies")

        for idx, flag in enumerate(audit.red_flags, start=1):
            if pdf.get_y() > 235:
                pdf.add_page()

            pdf.set_x(pdf.l_margin)
            pdf.set_font("Courier", "B", 8)
            pdf.set_text_color(180, 62, 43)
            pdf.multi_cell(
                0,
                4.5,
                _pdf_safe(
                    f"TRAP {idx} | {flag.severity.upper()} | {flag.category.upper()} | "
                    f"{flag.source_section} (PDF p.{flag.source_page})"
                ),
                new_x="LMARGIN",
                new_y="NEXT",
            )
            pdf.ln(0.8)

            _pdf_labeled_block(pdf, "Cited Excerpt:", f'"{flag.exact_quote}"', italic_body=True)
            _pdf_labeled_block(pdf, "Critique:", flag.critique)
            _pdf_labeled_block(
                pdf,
                "Likely Examiner Trap:",
                flag.likely_examiner_trap,
                accent_rgb=(180, 62, 43),
            )
            _pdf_labeled_block(
                pdf,
                "Mate's Defense Strategy:",
                flag.how_to_defend,
                accent_rgb=(47, 111, 85),
                fill_bg=True,
            )

            pdf.set_draw_color(222, 218, 210)
            pdf.line(pdf.l_margin, pdf.get_y() + 1, pdf.w - pdf.r_margin, pdf.get_y() + 1)
            pdf.ln(4.5)

    return bytes(pdf.output())


# ---------------------------------------------------------------------------
# Quick CLI Smoke Test: python exporter.py
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from schemas import AnswerEvaluation, PageContent, RedFlagItem, RubricScores, VivaQuestion

    dummy_page = PageContent(
        page_number=18,
        raw_text="finding_states links via fingerprint.",
        clean_text="finding_states links via fingerprint.",
        char_count=37,
        image_count=0,
        drawing_count=0,
    )
    dummy_report = ParsedReport(
        filename="Sentinel_Report.pdf",
        total_pages=34,
        all_pages=[dummy_page],
        kept_pages=[dummy_page],
        raw_char_count=38000,
        kept_char_count=34200,
        boilerplate_reduction_pct=10.0,
        formatted_context="=== PAGE 18 ===\nfinding_states links via fingerprint.",
    )
    dummy_q = VivaQuestion(
        id="Q1",
        mode="viva",
        bloom_level="Justification",
        source_page=18,
        source_section="5.4 Entity-Relationship Diagram",
        exact_quote="finding_states is linked to findings logically through the fingerprint.",
        question_text="Why link finding_states by fingerprint instead of a foreign key?",
        expected_key_points=["Survives repeated scans", "Trade-off on line shifts"],
        ideal_answer_summary="Fingerprints let triage states persist across rescans.",
    )
    dummy_eval = AnswerEvaluation(
        verdict="Surface-Level",
        scores=RubricScores(technical_accuracy=3, report_specificity=2, conciseness_and_clarity=4),
        strengths=["Mentioned persistence across scans."],
        missing_points=["Did not address orphaned triage states when lines shift."],
        suggested_improvements=["Acknowledge the referential integrity trade-off explicitly."],
        sample_answer="We link finding_states by fingerprint so ignored findings persist across repeated scans, trading strict FK enforcement for rescan continuity.",
    )
    dummy_audit = RedFlagAudit(
        report_title_guess="SENTINEL — CI/CD Code Review Agent",
        report_summary="Static analysis and AI code review platform.",
        core_tech_stack=["FastAPI", "PostgreSQL", "Ruff"],
        red_flags=[
            RedFlagItem(
                category="Unjustified Choice",
                severity="High",
                source_page=29,
                source_section="8.5 Scanners",
                exact_quote="It runs ruff check --isolated --no-cache.",
                critique="Ignores repo pyproject.toml settings.",
                likely_examiner_trap="Won't ignoring repo config flood teams with false positives?",
                how_to_defend="Explain it enforces a baseline standard in v1 and is easily made opt-in.",
            )
        ],
    )
    rec = TurnRecord(question=dummy_q, student_answer="To persist state.", evaluation=dummy_eval)

    md_text = build_recovery_markdown(dummy_report, [rec], audit=dummy_audit)
    pdf_bytes = build_recovery_pdf(dummy_report, [rec], audit=dummy_audit)
    assert pdf_bytes.startswith(b"%PDF-"), "Invalid PDF header!"
    print(f"Markdown OK ({len(md_text)} chars) | PDF OK ({len(pdf_bytes):,} bytes)")
