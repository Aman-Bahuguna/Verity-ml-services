import io
import os
import re
import zipfile
from dataclasses import dataclass
from typing import Optional

from docx import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table as DocxTable
from docx.text.paragraph import Paragraph as DocxParagraph
from pptx import Presentation
from pypdf import PdfReader

PAGE_MARKER_RE = re.compile(r"<!--\s*VERITY_PAGE:\s*(\d+)\s*-->")
HEADING_LINE_RE = re.compile(r"^(#{1,4})\s+(.+)$")
IMPLICIT_NUM_HEADING_RE = re.compile(
    r"^(?:chapter\s+\d+[:.-]?\s+|unit\s+\d+[:.-]?\s+|section\s+\d+[:.-]?\s+|\d+(?:\.\d+){0,2}\s+)[A-Z][^\n.!?]{2,76}$",
    re.IGNORECASE,
)
ALL_CAPS_HEADING_RE = re.compile(r"^[A-Z][A-Z0-9 &/:,-]{3,58}$")
CTRL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
FILENAME_BAD_RE = re.compile(r"[\x00-\x1f\x7f/\\]")
HYPHEN_WRAP_RE = re.compile(r"([a-zA-Z])-\n([a-z])")
BARE_PAGE_NUM_RE = re.compile(r"(?im)^\s*(?:page\s+\d+(?:\s+of\s+\d+)?|\d{1,4})\s*$")
HSPACE_RE = re.compile(r"[ \t]{2,}")
EXCESS_BLANKS_RE = re.compile(r"\n{3,}")
PARA_SPLIT_RE = re.compile(r"\n{2,}")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".pptx", ".txt"}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024


@dataclass
class PageBlock:
    page: int
    text: str
    headings: list[str]


@dataclass
class ChunkRecord:
    page: int
    chunk_index: int
    text: str
    heading: str


def make_page_marker(page_num: int) -> str:
    return f"<!-- VERITY_PAGE: {page_num} -->"


def normalize_page_text(raw: str) -> str:
    text = (raw or "").replace("\r\n", "\n").replace("\r", "\n")
    text = CTRL_CHARS_RE.sub("", text)
    text = HYPHEN_WRAP_RE.sub(r"\1\2", text)
    text = BARE_PAGE_NUM_RE.sub("", text)
    text = HSPACE_RE.sub(" ", text)
    text = EXCESS_BLANKS_RE.sub("\n\n", text)
    return text.strip()


def promote_implicit_headings(text: str) -> str:
    out: list[str] = []
    in_code_block = False
    for line in text.split("\n"):
        trimmed = line.strip()
        if trimmed.startswith("```"):
            in_code_block = not in_code_block
            out.append(trimmed)
        elif in_code_block or not trimmed or trimmed.startswith(("#", "-", "*", "|", "$$")):
            out.append(trimmed)
        elif IMPLICIT_NUM_HEADING_RE.match(trimmed) or ALL_CAPS_HEADING_RE.match(trimmed):
            out.append(f"## {trimmed}")
        else:
            out.append(trimmed)
    return "\n".join(out)


def _rows_to_markdown_table(rows: list[list[str]]) -> str:
    cleaned_rows = [
        [re.sub(r"\s+", " ", (cell or "")).replace("|", "\\|").strip() for cell in row]
        for row in rows
    ]
    cleaned_rows = [r for r in cleaned_rows if any(r)]
    if not cleaned_rows:
        return ""
    col_count = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (col_count - len(r)) for r in cleaned_rows]
    header = "| " + " | ".join(padded[0]) + " |"
    divider = "| " + " | ".join(["---"] * col_count) + " |"
    body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join([header, divider, *body])


def _iter_docx_blocks_in_order(doc: DocxDocument) -> list[str]:
    """Yield paragraphs and tables in exact document body order so table data is preserved."""
    blocks: list[str] = []
    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = DocxParagraph(child, doc)
            txt = para.text.strip()
            if not txt:
                continue
            style_name = (para.style.name if para.style else "").lower()
            if "heading 1" in style_name or style_name == "title":
                txt = f"# {txt}"
            elif "heading 2" in style_name:
                txt = f"## {txt}"
            elif "heading" in style_name:
                txt = f"### {txt}"
            blocks.append(txt)
        elif isinstance(child, CT_Tbl):
            tbl = DocxTable(child, doc)
            rows = [[cell.text.strip() for cell in row.cells] for row in tbl.rows]
            md_tbl = _rows_to_markdown_table(rows)
            if md_tbl:
                blocks.append(md_tbl)
    return blocks


def strip_repeated_headers_footers(raw_pages: list[str]) -> list[str]:
    if len(raw_pages) < 3:
        return raw_pages
    first_counts: dict[str, int] = {}
    last_counts: dict[str, int] = {}
    for page in raw_pages:
        lines = [ln.strip() for ln in (page or "").split("\n") if ln.strip()]
        if len(lines) > 2:
            first_counts[lines[0]] = first_counts.get(lines[0], 0) + 1
            last_counts[lines[-1]] = last_counts.get(lines[-1], 0) + 1

    threshold = max(2, len(raw_pages) // 2)
    cleaned_pages: list[str] = []
    for page in raw_pages:
        lines = (page or "").split("\n")
        non_empty = [ln.strip() for ln in lines if ln.strip()]
        if len(non_empty) <= 2:
            cleaned_pages.append(page)
            continue
        first, last = non_empty[0], non_empty[-1]
        kept = [
            ln
            for ln in lines
            if not ln.strip()
            or (
                not (ln.strip() == first and first_counts.get(first, 0) >= threshold)
                and not (ln.strip() == last and last_counts.get(last, 0) >= threshold)
            )
        ]
        cleaned_pages.append("\n".join(kept))
    return cleaned_pages


def verify_and_detect_file_type(data: bytes, filename: str) -> tuple[str, str]:
    """Rule #13: Enforce <=20MB, allowlisted extensions, filename sanitization, and binary magic bytes."""
    if not data:
        raise ValueError("Uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("File exceeds maximum allowed size of 20 MB.")

    base = os.path.basename(filename or "document.txt")
    base = FILENAME_BAD_RE.sub("", base).replace("..", "")
    _, ext = os.path.splitext(base.lower())
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported file extension '{ext}'. Allowed: .pdf, .docx, .pptx, .txt.")

    if ext == ".pdf":
        if not data[:1024].lstrip().startswith(b"%PDF-"):
            raise ValueError("Invalid file signature: expected %PDF- header.")
        return base, "pdf"

    if ext in (".docx", ".pptx"):
        if not data.startswith(b"PK\x03\x04"):
            raise ValueError(f"Invalid file signature: {ext} is not a valid OOXML archive.")
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                names = set(zf.namelist())
                if "[Content_Types].xml" not in names:
                    raise ValueError("Invalid OOXML package: missing [Content_Types].xml.")
                if any(n.lower().endswith("vbaproject.bin") for n in names):
                    raise ValueError("Macro-enabled Office files are prohibited.")
                if ext == ".docx" and not any(n.startswith("word/") for n in names):
                    raise ValueError("Invalid DOCX structure.")
                if ext == ".pptx" and not any(n.startswith("ppt/") for n in names):
                    raise ValueError("Invalid PPTX structure.")
        except zipfile.BadZipFile as exc:
            raise ValueError("Corrupted OOXML archive.") from exc
        return base, ext.lstrip(".")

    if b"\x00" in data[:4096]:
        raise ValueError("Invalid text file: binary null bytes detected.")
    head_lower = data[:512].lstrip().lower()
    if head_lower.startswith((b"<!doctype html", b"<html", b"<script", b"mz")):
        raise ValueError("Invalid file signature: HTML/executable disguised as .txt.")
    return base, "txt"


def convert_bytes_to_markdown(data: bytes, filename: str) -> dict:
    """Rule #2: Convert .pdf, .docx, .pptx, .txt into page-anchored UTF-8 Markdown preserving tables."""
    clean_name, file_type = verify_and_detect_file_type(data, filename)
    raw_pages: list[str] = []

    if file_type == "pdf":
        reader = PdfReader(io.BytesIO(data))
        for page in reader.pages:
            raw_pages.append(page.extract_text() or "")
        raw_pages = strip_repeated_headers_footers(raw_pages)
    elif file_type == "docx":
        doc = DocxDocument(io.BytesIO(data))
        bucket: list[str] = []
        chars = 0
        for block_txt in _iter_docx_blocks_in_order(doc):
            bucket.append(block_txt)
            chars += len(block_txt)
            if chars >= 2400:
                raw_pages.append("\n\n".join(bucket))
                bucket, chars = [], 0
        if bucket:
            raw_pages.append("\n\n".join(bucket))
    elif file_type == "pptx":
        prs = Presentation(io.BytesIO(data))
        for idx, slide in enumerate(prs.slides, start=1):
            parts: list[str] = []
            title_text = slide.shapes.title.text.strip() if slide.shapes.title and slide.shapes.title.text else ""
            if title_text:
                parts.append(f"## {title_text}")
            for shape in slide.shapes:
                if slide.shapes.title and shape == slide.shapes.title:
                    continue
                if getattr(shape, "has_table", False):
                    rows = [[c.text.strip() for c in r.cells] for r in shape.table.rows]
                    md_tbl = _rows_to_markdown_table(rows)
                    if md_tbl:
                        parts.append(md_tbl)
                elif getattr(shape, "has_text_frame", False):
                    for p in shape.text_frame.paragraphs:
                        line = p.text.strip()
                        if line:
                            parts.append(f"- {line}" if p.level > 0 else line)
            raw_pages.append("\n\n".join(parts) if parts else f"## Slide {idx}")
    else:
        decoded = data.decode("utf-8", errors="replace")
        bucket, chars = [], 0
        for line in decoded.split("\n"):
            bucket.append(line)
            chars += len(line)
            if chars >= 2500:
                raw_pages.append("\n".join(bucket))
                bucket, chars = [], 0
        if bucket:
            raw_pages.append("\n".join(bucket))

    md_blocks: list[str] = []
    for i, raw_page in enumerate(raw_pages, start=1):
        cleaned = promote_implicit_headings(normalize_page_text(raw_page))
        if cleaned:
            md_blocks.append(f"{make_page_marker(i)}\n{cleaned}")

    markdown = "\n\n".join(md_blocks).strip()
    if len(markdown) < 20:
        raise ValueError("No readable text could be extracted. Scanned image-only files require OCR.")

    baseline = max(len(data), len(markdown))
    saved_pct = max(0, min(98, round(((baseline - len(markdown)) / baseline) * 100)))
    return {
        "fileName": clean_name,
        "fileType": file_type,
        "pageCount": max(1, len(raw_pages)),
        "markdown": markdown,
        "tokenStats": {
            "rawBytes": len(data),
            "mdChars": len(markdown),
            "estimatedTokens": (len(markdown) + 3) // 4,
            "savedPercent": saved_pct,
        },
    }


def parse_page_anchored_markdown(markdown: str) -> list[PageBlock]:
    parts = PAGE_MARKER_RE.split(markdown or "")
    pages: list[PageBlock] = []

    if len(parts) > 1:
        for idx in range(1, len(parts), 2):
            try:
                page_num = max(1, int(parts[idx]))
            except ValueError:
                page_num = (idx // 2) + 1
            body = (parts[idx + 1] if idx + 1 < len(parts) else "").strip()
            if not body:
                continue
            headings = [
                m.group(2).strip()
                for ln in body.split("\n")
                if (m := HEADING_LINE_RE.match(ln.strip()))
            ]
            pages.append(PageBlock(page=page_num, text=body, headings=headings))

    if not pages and (markdown or "").strip():
        body = markdown.strip()
        headings = [
            m.group(2).strip()
            for ln in body.split("\n")
            if (m := HEADING_LINE_RE.match(ln.strip()))
        ]
        pages.append(PageBlock(page=1, text=body, headings=headings))

    return pages


def _split_oversized_paragraph(para: str, chunk_size: int, overlap: int) -> list[str]:
    if len(para) <= chunk_size:
        return [para]
    # Keep markdown tables or fenced code/math blocks intact when reasonably sized
    if (para.startswith("|") or para.startswith("```") or para.startswith("$$")) and len(para) <= chunk_size * 2:
        return [para]
    sentences = SENTENCE_SPLIT_RE.split(para)
    pieces: list[str] = []
    buf = ""
    for s in sentences:
        if len(s) > chunk_size:
            if buf:
                pieces.append(buf.strip())
                buf = ""
            step = max(100, chunk_size - overlap)
            for start in range(0, len(s), step):
                pieces.append(s[start : start + chunk_size].strip())
        elif len(buf) + len(s) + 1 > chunk_size and len(buf) >= 160:
            pieces.append(buf.strip())
            buf = f"{buf[-overlap:]} {s}".strip()
        else:
            buf = f"{buf} {s}".strip() if buf else s
    if buf.strip():
        pieces.append(buf.strip())
    return pieces


def chunk_markdown(
    markdown: str,
    chunk_size: int = 750,
    overlap: int = 120,
) -> tuple[list[PageBlock], list[ChunkRecord]]:
    """Split page-anchored Markdown into overlapping chunks while preserving tables, formulas, and page numbers."""
    pages = parse_page_anchored_markdown(markdown)
    chunks: list[ChunkRecord] = []
    chunk_idx = 0
    active_heading: Optional[str] = None

    for page_block in pages:
        raw_paragraphs = [p.strip() for p in PARA_SPLIT_RE.split(page_block.text) if p.strip()]
        paragraphs: list[str] = []
        for rp in raw_paragraphs:
            paragraphs.extend(_split_oversized_paragraph(rp, chunk_size=chunk_size, overlap=overlap))

        buffer = ""
        buffer_heading = active_heading or (page_block.headings[0] if page_block.headings else "")

        for para in paragraphs:
            for ln in para.split("\n"):
                m = HEADING_LINE_RE.match(ln.strip())
                if m:
                    active_heading = m.group(2).strip()[:120]
                    if not buffer:
                        buffer_heading = active_heading

            candidate = f"{buffer}\n\n{para}" if buffer else para
            if len(candidate) > chunk_size and len(buffer) >= 180:
                chunks.append(
                    ChunkRecord(
                        page=page_block.page,
                        chunk_index=chunk_idx,
                        text=buffer.strip(),
                        heading=buffer_heading or "",
                    )
                )
                chunk_idx += 1
                tail = buffer[-overlap:].strip() if not buffer.lstrip().startswith("|") else ""
                buffer = f"{tail}\n{para}".strip() if tail else para
                buffer_heading = active_heading or buffer_heading
            else:
                buffer = candidate

        if buffer.strip():
            chunks.append(
                ChunkRecord(
                    page=page_block.page,
                    chunk_index=chunk_idx,
                    text=buffer.strip(),
                    heading=(active_heading or buffer_heading or ""),
                )
            )
            chunk_idx += 1

    return pages, chunks
