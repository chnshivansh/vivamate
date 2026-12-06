from __future__ import annotations

import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pymupdf

from schemas import PageContent, ParsedReport


# ---------------------------------------------------------------------------
# Heuristics & Patterns for Academic Project Reports
# ---------------------------------------------------------------------------

FRONT_MATTER_TITLES = (
    "certificate",
    "bonafide",
    "declaration",
    "candidate's declaration",
    "candidates declaration",
    "acknowledgement",
    "acknowledgment",
    "acknowledgements",
    "acknowledgments",
    "table of contents",
    "list of figures",
    "list of tables",
    "list of abbreviations",
    "list of symbols",
    "nomenclature",
    "plagiarism report",
    "approval sheet",
)

# Checked via exact normalized line/heading match (only inside front-matter window)
# so technical prose mentioning e.g. "database index" is never stripped.
EXACT_FRONT_MATTER_HEADINGS = {
    "index",
    "contents",
    "table of contents",
    "list of contents",
    "list of content",
    "list of figures",
    "list of tables",
}

COVER_PAGE_SIGNALS = (
    "submitted in partial fulfillment",
    "partial fulfilment",
    "department of",
    "bachelor of technology",
    "master of technology",
    "project report",
    "major project",
    "minor project",
    "under the guidance of",
    "supervised by",
)

KEEP_OVERRIDE_SIGNALS = (
    "abstract",
    "executive summary",
    "chapter 1",
    "chapter - 1",
    "1. introduction",
    "1 introduction",
)

REFERENCE_HEADING_RE = re.compile(
    r"^(?:\d+\.?\s*)?(?:references|bibliography|works\s+cited)\s*$",
    re.IGNORECASE,
)

NUMBERED_HEADING_RE = re.compile(
    r"^(?:chapter\s+\d+|appendix\s+[a-z0-9]|\d+(?:\.\d+){0,2}\.?)\s+[A-Za-z].{2,80}$",
    re.IGNORECASE,
)

CHAPTER_BANNER_RE = re.compile(
    r"^(?:chapter|appendix)\s*[-:]?\s*(?:\d+|[ivxlcdm]+|[a-z])$",
    re.IGNORECASE,
)
SUBSECTION_START_RE = re.compile(r"^\d+\.\d+")

TOC_DOT_LEADER_RE = re.compile(r"\.{3,}\s*[ivxlcdm\d]+\s*$", re.IGNORECASE)
TOC_TRAILING_NUM_RE = re.compile(
    r"\s+(?:[ivxlcdm]{1,5}|\d{1,3}(?:\s*[-–—]\s*\d{1,3})?)\s*$",
    re.IGNORECASE,
)
PAGE_RANGE_LINE_RE = re.compile(r"^\d{1,3}\s*[-–—]\s*\d{1,3}$")
PURE_PAGE_NUM_RE = re.compile(
    r"^(?:page\s*)?\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?$", re.IGNORECASE
)
TOC_TABLE_HEADERS = {
    "s.no",
    "s.no.",
    "sr.no",
    "sr.no.",
    "topics",
    "particulars",
    "pages",
    "page no",
    "page no.",
}


@dataclass
class _LineRecord:
    y0: float
    y1: float
    text: str
    max_font_size: float
    is_bold: bool


def _normalize_whitespace(text: str) -> str:
    text = text.replace("\u00a0", " ")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    collapsed = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", collapsed).strip()


def _extract_lines_and_fonts(
    page: pymupdf.Page,
) -> tuple[list[_LineRecord], Counter[float], float]:
    """Extract line-level layout metadata from a single page using PyMuPDF dict mode."""
    page_dict = page.get_text("dict")
    page_height = float(page.rect.height or 1.0)
    font_weights: Counter[float] = Counter()
    lines_out: list[_LineRecord] = []

    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:  # 0 = text block
            continue
        for line in block.get("lines", []):
            bbox = line.get("bbox", (0.0, 0.0, 0.0, 0.0))
            spans = line.get("spans", [])
            parts: list[str] = []
            max_size = 0.0
            bold_chars = 0
            total_chars = 0

            for span in spans:
                raw = span.get("text", "")
                if not raw:
                    continue
                parts.append(raw)
                stripped = raw.strip()
                if stripped:
                    size = round(float(span.get("size", 10.0)), 1)
                    n_chars = len(stripped)
                    font_weights[size] += n_chars
                    total_chars += n_chars
                    if size > max_size:
                        max_size = size
                    flags = int(span.get("flags", 0))
                    font_name = str(span.get("font", "")).lower()
                    if (flags & 16) or ("bold" in font_name):
                        bold_chars += n_chars

            line_text = re.sub(r"[ \t]+", " ", "".join(parts)).strip()
            if line_text:
                is_bold = total_chars > 0 and (bold_chars / total_chars) >= 0.7
                lines_out.append(
                    _LineRecord(
                        y0=float(bbox[1]),
                        y1=float(bbox[3]),
                        text=line_text,
                        max_font_size=max_size,
                        is_bold=is_bold,
                    )
                )

    return lines_out, font_weights, page_height


def _compute_image_area_ratio(page: pymupdf.Page, images: list) -> float:
    """Estimate fraction of page area covered by embedded images (ignores tiny logos)."""
    page_rect = page.rect
    page_area = float(page_rect.width * page_rect.height)
    if page_area <= 0 or not images:
        return 0.0

    seen_xrefs: set[int] = set()
    total_img_area = 0.0

    for img in images:
        xref = img[0]
        if xref in seen_xrefs:
            continue
        seen_xrefs.add(xref)
        try:
            rects = page.get_image_rects(xref)
        except Exception:
            continue
        for r in rects:
            clipped = r & page_rect
            if not clipped.is_empty:
                total_img_area += float(clipped.width * clipped.height)

    return min(1.0, total_img_area / page_area)


def _compute_body_font_size(global_weights: Counter[float]) -> float:
    """Return the dominant body font size weighted by character count."""
    if not global_weights:
        return 11.0
    return float(global_weights.most_common(1)[0][0])


def _is_margin_noise(line: _LineRecord, page_height: float) -> bool:
    """Filter out running headers/footers and standalone page numbers in page margins."""
    rel_top = line.y0 / page_height
    rel_bottom = line.y1 / page_height
    in_margin = rel_top < 0.065 or rel_bottom > 0.935
    if not in_margin:
        return False
    if PURE_PAGE_NUM_RE.match(line.text):
        return True
    if len(line.text) <= 85:
        return True
    return False


def _is_heading_line(line: _LineRecord, body_font_size: float) -> bool:
    txt = line.text.strip()
    if len(txt) < 3 or len(txt) > 100:
        return False
    if PURE_PAGE_NUM_RE.match(txt) or TOC_DOT_LEADER_RE.search(txt):
        return False

    is_larger = line.max_font_size >= (body_font_size * 1.15)
    is_numbered_bold = line.is_bold and bool(NUMBERED_HEADING_RE.match(txt))
    is_all_caps_bold = (
        line.is_bold
        and txt.isupper()
        and 4 <= len(txt) <= 60
        and any(c.isalpha() for c in txt)
    )
    return is_larger or is_numbered_bold or is_all_caps_bold


def _detect_headings(lines: list[_LineRecord], body_font_size: float) -> list[str]:
    headings: list[str] = []
    seen: set[str] = set()
    i = 0

    while i < len(lines):
        line = lines[i]
        if not _is_heading_line(line, body_font_size):
            i += 1
            continue

        txt = line.text.strip()

        # Merge standalone "CHAPTER N" / "APPENDIX X" banners with their title line(s)
        if CHAPTER_BANNER_RE.match(txt) and (i + 1) < len(lines):
            title_parts: list[str] = []
            prev = line
            first_title_size: Optional[float] = None
            j = i + 1

            while j < len(lines) and len(title_parts) < 2:
                cand = lines[j]
                cand_txt = cand.text.strip()
                vertical_gap = cand.y0 - prev.y1
                max_gap = (
                    max(prev.max_font_size * 2.2, 30.0)
                    if not title_parts
                    else max(prev.max_font_size * 1.4, 18.0)
                )
                same_title_style = (
                    first_title_size is None
                    or abs(cand.max_font_size - first_title_size) <= 0.5
                )

                if (
                    _is_heading_line(cand, body_font_size)
                    and not CHAPTER_BANNER_RE.match(cand_txt)
                    and not SUBSECTION_START_RE.match(cand_txt)
                    and -5.0 <= vertical_gap <= max_gap
                    and same_title_style
                ):
                    title_parts.append(cand_txt)
                    if first_title_size is None:
                        first_title_size = cand.max_font_size
                    prev = cand
                    j += 1
                else:
                    break

            if title_parts:
                merged = f"{txt}: {' '.join(title_parts)}"
                key = merged.lower()
                if key not in seen:
                    seen.add(key)
                    headings.append(merged)
                i = j
                continue

        key = txt.lower()
        if key not in seen:
            seen.add(key)
            headings.append(txt)
        i += 1

    return headings[:6]


def _is_toc_like(lines: list[str]) -> bool:
    non_empty = [ln.strip() for ln in lines if ln.strip()]
    if len(non_empty) < 4:
        return False

    # Classic dot-leader TOC ("Chapter 1 ........ 5")
    dot_leaders = sum(1 for ln in non_empty if TOC_DOT_LEADER_RE.search(ln))
    if dot_leaders >= 3:
        return True

    # Single-line trailing page numbers or ranges ("Problem Domain Description 1-2")
    trailing_nums = sum(
        1 for ln in non_empty if len(ln) >= 8 and TOC_TRAILING_NUM_RE.search(ln)
    )
    if trailing_nums >= 6 and (trailing_nums / len(non_empty)) >= 0.45:
        return True

    # Multi-line tabular INDEX (S.NO. / TOPICS / PAGES with standalone ranges like "1-2", "10-14")
    page_range_lines = sum(1 for ln in non_empty if PAGE_RANGE_LINE_RE.match(ln))
    top_tokens = {ln.lower().strip() for ln in non_empty[:8]}
    header_hits = len(top_tokens & TOC_TABLE_HEADERS)
    if page_range_lines >= 4 and (header_hits >= 2 or len(non_empty) <= 65):
        return True

    return False


def _classify_boilerplate(
    page_num: int,
    total_pages: int,
    clean_text: str,
    headings: list[str],
    in_references: bool,
) -> tuple[bool, Optional[str], bool]:
    """Return (is_boilerplate, reason, updated_in_references)."""
    lower_text = clean_text.lower()
    lines = [ln.strip() for ln in clean_text.splitlines() if ln.strip()]
    top_slice = "\n".join(lines[:6]).lower()
    heading_blob = " | ".join(h.lower() for h in headings)

    # Trailing References / Bibliography section
    if page_num >= max(3, int(total_pages * 0.60)):
        if any(REFERENCE_HEADING_RE.match(h.strip()) for h in headings) or any(
            REFERENCE_HEADING_RE.match(ln) for ln in lines[:4]
        ):
            return True, "References / Bibliography", True

    if in_references:
        if any(
            kw in heading_blob
            for kw in ("appendix", "source code", "user manual", "dataset")
        ):
            return False, None, False
        return True, "References / Bibliography (continued)", True

    # Never strip pages that clearly contain the Abstract or Chapter 1 prose
    is_toc = _is_toc_like(lines)
    if not is_toc and len(clean_text) >= 250:
        if any(sig in top_slice or sig in heading_blob for sig in KEEP_OVERRIDE_SIGNALS):
            return False, None, False

    if is_toc:
        return True, "Table of Contents / Index", False

    # Front-matter window (first 12 pages or first 35% of report)
    in_front_window = page_num <= max(12, int(total_pages * 0.35))
    if in_front_window:
        # Exact heading match for standalone "INDEX" / "CONTENTS" pages
        norm_headings = {re.sub(r"[:\-\.\s]+$", "", h.strip().lower()) for h in headings}
        norm_top = {re.sub(r"[:\-\.\s]+$", "", ln.strip().lower()) for ln in lines[:4]}
        if (norm_headings | norm_top) & EXACT_FRONT_MATTER_HEADINGS:
            return True, "Table of Contents / Index", False

        # Cover / Title page
        if page_num <= 2 and len(clean_text) < 1400:
            cover_hits = sum(1 for sig in COVER_PAGE_SIGNALS if sig in lower_text)
            if cover_hits >= 2:
                return True, "Cover / Title Page", False

        # Certificates, Declarations, Acknowledgements
        for title_kw in FRONT_MATTER_TITLES:
            if title_kw in heading_blob or title_kw in top_slice:
                return True, f"Front Matter ({title_kw.title()})", False

    return False, None, False


def _build_formatted_context(
    kept_pages: list[PageContent],
    max_context_chars: int,
) -> tuple[str, bool]:
    chunks: list[str] = []
    total_len = 0
    was_truncated = False

    for page in kept_pages:
        if not page.clean_text:
            continue
        heading_note = (
            f" | Headings: {', '.join(page.detected_headings[:3])}"
            if page.detected_headings
            else ""
        )
        visual_note = (
            " [CONTAINS EMBEDDED DIAGRAMS/SCREENSHOTS — VISUAL CONTENT NOT PARSED]"
            if page.is_low_text_or_diagram
            else ""
        )
        block = f"=== PAGE {page.page_number}{heading_note}{visual_note} ===\n{page.clean_text}"

        if total_len + len(block) > max_context_chars:
            remaining = max_context_chars - total_len
            if remaining > 400:
                chunks.append(block[:remaining].rstrip() + "\n[TRUNCATED DUE TO CONTEXT LIMIT]")
            was_truncated = True
            break

        chunks.append(block)
        total_len += len(block) + 2

    return "\n\n".join(chunks), was_truncated


def parse_pdf_report(
    pdf_source: bytes | str | Path,
    filename: Optional[str] = None,
    max_context_chars: int = 110_000,
) -> ParsedReport:
    """Parse a PDF report from bytes or path, strip boilerplate, and flag image/diagram pages."""
    if isinstance(pdf_source, (str, Path)):
        path = Path(pdf_source)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {path}")
        resolved_name = filename or path.name
        open_kwargs: dict = {"filename": str(path)}
    elif isinstance(pdf_source, (bytes, bytearray)):
        if not pdf_source:
            raise ValueError("Uploaded PDF is empty.")
        resolved_name = filename or "uploaded_report.pdf"
        open_kwargs = {"stream": bytes(pdf_source), "filetype": "pdf"}
    else:
        raise TypeError("pdf_source must be bytes, str, or pathlib.Path.")

    try:
        doc = pymupdf.open(**open_kwargs)
    except Exception as exc:
        raise ValueError(f"Could not open PDF file: {exc}") from exc

    with doc:
        if doc.is_encrypted:
            raise ValueError(
                "This PDF is password-protected. Please upload an unlocked copy."
            )
        total_pages = len(doc)
        if total_pages == 0:
            raise ValueError("This PDF has 0 pages.")

        # Pass 1: Extract layout lines, font weights, and visual coverage per page
        page_layouts: list[tuple[list[_LineRecord], float, int, int, float, str]] = []
        global_font_weights: Counter[float] = Counter()

        for page in doc:
            raw_text = page.get_text("text") or ""
            lines, weights, height = _extract_lines_and_fonts(page)
            global_font_weights.update(weights)
            images = page.get_images(full=True)
            image_count = len(images)
            image_area_ratio = _compute_image_area_ratio(page, images)
            drawing_count = len(page.get_drawings())
            page_layouts.append(
                (lines, height, image_count, drawing_count, image_area_ratio, raw_text)
            )

    body_font_size = _compute_body_font_size(global_font_weights)

    # Pass 2: Clean margins, detect headings, classify boilerplate & diagram/screenshot pages
    all_pages: list[PageContent] = []
    in_references = False

    for idx, (
        lines,
        height,
        image_count,
        drawing_count,
        image_area_ratio,
        raw_text,
    ) in enumerate(page_layouts, start=1):
        filtered_lines = [ln for ln in lines if not _is_margin_noise(ln, height)]
        headings = _detect_headings(filtered_lines, body_font_size)
        clean_text = _normalize_whitespace("\n".join(ln.text for ln in filtered_lines))
        char_count = len(clean_text)

        is_bp, bp_reason, in_references = _classify_boilerplate(
            page_num=idx,
            total_pages=total_pages,
            clean_text=clean_text,
            headings=headings,
            in_references=in_references,
        )

        # Flag pages that are scanned, mostly vector diagrams, or contain substantial visuals (>=20% area)
        is_visual_heavy = (not is_bp) and (
            image_area_ratio >= 0.20
            or (char_count < 120 and image_count > 0)
            or (char_count < 250 and drawing_count >= 25)
            or char_count < 25
        )

        all_pages.append(
            PageContent(
                page_number=idx,
                raw_text=_normalize_whitespace(raw_text),
                clean_text=clean_text,
                char_count=char_count,
                image_count=image_count,
                drawing_count=drawing_count,
                is_boilerplate=is_bp,
                boilerplate_reason=bp_reason,
                is_low_text_or_diagram=is_visual_heavy,
                detected_headings=headings,
            )
        )

    kept_pages = [p for p in all_pages if not p.is_boilerplate]

    # Safety fallback: if heuristics filtered out almost everything, keep all pages
    fallback_kept_all = False
    non_empty_count = sum(1 for p in all_pages if p.char_count >= 25)
    if non_empty_count > 0 and (
        len(kept_pages) == 0
        or (total_pages >= 5 and len(kept_pages) / max(1, non_empty_count) < 0.15)
    ):
        fallback_kept_all = True
        for p in all_pages:
            p.is_boilerplate = False
            p.boilerplate_reason = None
        kept_pages = list(all_pages)

    skipped_bp_pages = [p.page_number for p in all_pages if p.is_boilerplate]
    diagram_pages = [p.page_number for p in kept_pages if p.is_low_text_or_diagram]

    raw_chars = sum(p.char_count for p in all_pages)
    kept_chars = sum(p.char_count for p in kept_pages)
    reduction_pct = (
        round(((raw_chars - kept_chars) / raw_chars) * 100.0, 1)
        if raw_chars > 0
        else 0.0
    )

    detected_sections: list[str] = []
    seen_sections: set[str] = set()
    for p in kept_pages:
        for h in p.detected_headings:
            key = h.lower()
            if key not in seen_sections:
                seen_sections.add(key)
                detected_sections.append(f"p.{p.page_number}: {h}")

    formatted_context, was_truncated = _build_formatted_context(
        kept_pages, max_context_chars=max_context_chars
    )

    return ParsedReport(
        filename=resolved_name,
        total_pages=total_pages,
        all_pages=all_pages,
        kept_pages=kept_pages,
        skipped_boilerplate_pages=skipped_bp_pages,
        diagram_or_scan_pages=diagram_pages,
        raw_char_count=raw_chars,
        kept_char_count=kept_chars,
        boilerplate_reduction_pct=reduction_pct,
        detected_sections=detected_sections,
        formatted_context=formatted_context,
        was_truncated=was_truncated,
        fallback_kept_all=fallback_kept_all,
    )


# ---------------------------------------------------------------------------
# Quick CLI Smoke Test: python pdf_parser.py path/to/report.pdf
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python pdf_parser.py <path_to_project_report.pdf>")
        sys.exit(1)

    report = parse_pdf_report(sys.argv[1])
    print(f"File: {report.filename}")
    print(f"Total pages: {report.total_pages}")
    print(f"Kept pages: {len(report.kept_pages)}")
    print(f"Skipped boilerplate pages ({len(report.skipped_boilerplate_pages)}): {report.skipped_boilerplate_pages}")
    for p in report.all_pages:
        if p.is_boilerplate:
            print(f"  - Page {p.page_number}: {p.boilerplate_reason}")
    print(f"Diagram / screenshot / low-text pages: {report.diagram_or_scan_pages}")
    print(
        f"Characters: {report.raw_char_count:,} -> {report.kept_char_count:,} "
        f"({report.boilerplate_reduction_pct}% boilerplate stripped)"
    )
    print(f"Truncated: {report.was_truncated} | Fallback kept all: {report.fallback_kept_all}")
    print("\nDetected sections (first 15):")
    for sec in report.detected_sections[:15]:
        print(f"  * {sec}")
    print("\n--- Context Preview (first 600 chars) ---")
    print(report.formatted_context[:600])
