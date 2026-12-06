from __future__ import annotations

import re
from typing import Iterable

from rapidfuzz import fuzz

from schemas import (
    ParsedReport,
    QuestionBank,
    QuoteVerification,
    RedFlagAudit,
)

# Minimum characters required to treat a quote as non-trivial
MIN_QUOTE_CHARS = 15


def _normalize_for_match(text: str) -> str:
    """Normalize punctuation, smart quotes, hyphens, and whitespace for fuzzy matching."""
    if not text:
        return ""
    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
        "\ufb01": "fi",
        "\ufb02": "fl",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)

    # Rejoin words split across PDF line breaks (e.g., "architec-\ntural")
    text = re.sub(r"-\s*\n\s*", "", text)
    # Strip surrounding quotes/ellipses an LLM might wrap around a quote
    text = text.strip().strip("\"'`")
    text = re.sub(r"^\.{3,}\s*|\s*\.{3,}$", "", text)
    # Collapse all whitespace and lowercase
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def _build_page_index(report: ParsedReport) -> dict[int, str]:
    """Map 1-indexed PDF page number -> normalized searchable text."""
    index: dict[int, str] = {}
    for page in report.all_pages:
        # Combine clean_text and raw_text fallback so header/table phrases still match
        source_text = page.clean_text if page.clean_text else page.raw_text
        index[page.page_number] = _normalize_for_match(source_text)
    return index


def verify_quote(
    report: ParsedReport,
    cited_page: int,
    exact_quote: str,
    threshold: float = 80.0,
    page_index: dict[int, str] | None = None,
) -> QuoteVerification:
    """Deterministically verify whether an LLM's exact_quote exists on cited_page."""
    norm_quote = _normalize_for_match(exact_quote)
    if len(norm_quote) < MIN_QUOTE_CHARS:
        return QuoteVerification(
            cited_page=max(1, cited_page),
            exact_quote=exact_quote,
            is_verified=False,
            match_score=0.0,
            matched_page=None,
        )

    index = page_index if page_index is not None else _build_page_index(report)

    # 1. Check the exact cited page first
    cited_text = index.get(cited_page, "")
    cited_score = (
        round(float(fuzz.partial_ratio(norm_quote, cited_text)), 1)
        if cited_text
        else 0.0
    )
    if cited_score >= threshold:
        return QuoteVerification(
            cited_page=cited_page,
            exact_quote=exact_quote,
            is_verified=True,
            match_score=cited_score,
            matched_page=cited_page,
        )

    # 2. If below threshold, scan adjacent pages first, then remaining pages
    ordered_pages: list[int] = []
    for delta in (-1, 1, -2, 2):
        candidate = cited_page + delta
        if candidate in index and candidate != cited_page:
            ordered_pages.append(candidate)
    for p_num in index:
        if p_num != cited_page and p_num not in ordered_pages:
            ordered_pages.append(p_num)

    best_score = cited_score
    best_page: int | None = cited_page if cited_score > 0 else None

    for p_num in ordered_pages:
        page_text = index[p_num]
        if not page_text:
            continue
        score = round(float(fuzz.partial_ratio(norm_quote, page_text)), 1)
        if score > best_score:
            best_score = score
            best_page = p_num
        if score >= 95.0:
            break

    is_verified = best_score >= threshold
    return QuoteVerification(
        cited_page=cited_page,
        exact_quote=exact_quote,
        is_verified=is_verified,
        match_score=best_score,
        matched_page=best_page if is_verified else None,
    )


def verify_red_flags(
    report: ParsedReport,
    audit: RedFlagAudit,
    threshold: float = 80.0,
) -> list[QuoteVerification]:
    """Verify every exact_quote in a RedFlagAudit against the parsed PDF."""
    page_index = _build_page_index(report)
    return [
        verify_quote(
            report=report,
            cited_page=flag.source_page,
            exact_quote=flag.exact_quote,
            threshold=threshold,
            page_index=page_index,
        )
        for flag in audit.red_flags
    ]


def verify_question_bank(
    report: ParsedReport,
    bank: QuestionBank,
    threshold: float = 80.0,
) -> dict[str, QuoteVerification]:
    """Verify every question's exact_quote; returns mapping {question.id: QuoteVerification}."""
    page_index = _build_page_index(report)
    return {
        q.id: verify_quote(
            report=report,
            cited_page=q.source_page,
            exact_quote=q.exact_quote,
            threshold=threshold,
            page_index=page_index,
        )
        for q in bank.questions
    }


def compute_verification_summary(
    verifications: Iterable[QuoteVerification],
) -> dict[str, float | int]:
    """Aggregate telemetry metrics for the UI and evaluation benchmarks."""
    items = list(verifications)
    total = len(items)
    if total == 0:
        return {
            "total": 0,
            "verified_count": 0,
            "exact_page_count": 0,
            "page_drift_count": 0,
            "validity_rate_pct": 0.0,
            "avg_match_score": 0.0,
        }

    verified = [v for v in items if v.is_verified]
    exact_page = [v for v in verified if v.matched_page == v.cited_page]
    page_drift = [v for v in verified if v.matched_page != v.cited_page]
    avg_score = round(sum(v.match_score for v in items) / total, 1)

    return {
        "total": total,
        "verified_count": len(verified),
        "exact_page_count": len(exact_page),
        "page_drift_count": len(page_drift),
        "validity_rate_pct": round((len(verified) / total) * 100.0, 1),
        "avg_match_score": avg_score,
    }
