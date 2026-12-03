"""Docling parsing for scanned PDFs (ingest.parser: hybrid).

Scanned circulars carry the publisher's OCR text layer, which has glued words ("ofthree")
and loses table structure. Each scanned PDF is converted twice:

  layer   docling's layout + table model, reading the PDF's existing text layer.
          Used for TABLES: cells line up with the table grid, prices are kept.
  vision  the same model on a fresh OCR of the page images (macOS Vision; Tesseract on
          other systems). Used for PROSE: far fewer glued and misread words.

Re-OCR'd table cells can come out empty (they don't line up with the grid), which is why
tables come from the layer run. Layout detection works on the page image, so both runs
find the same table regions, and table cell text is never part of doc.texts: prose and
tables don't overlap. Tested in scripts/compare_parsers.py and scripts/compare_tables.py.

Digital PDFs (real text, not a scan) don't need any of this: ingest keeps PyMuPDF for them.
"""
import re
import sys
from functools import cache
from pathlib import Path

import pymupdf

OCR_MIN_CHARS = 50   # fewer characters than this = the page has no usable text layer

# Tables, page: [(prefix, rows)]. prefix = section heading · sub-heading · caption; rows = row sentences.
PageTables = list[tuple[str, list[str]]]


# ---------------------------------------------------------------- which PDFs need docling
def is_ocr_page(page: pymupdf.Page) -> bool:
    """True if the page's text came from OCR: a scanned image with an invisible text layer
    (OCR tools use 'GlyphLessFont'), or no text layer at all."""
    fonts = {f[3] for f in page.get_fonts()}
    has_text = len(page.get_text().strip()) > 0
    return bool(page.get_images() and (not has_text or fonts <= {"GlyphLessFont"}))


def is_scanned(pdf: Path) -> bool:
    """True if any page of the PDF is a scan: then the whole document goes through docling."""
    with pymupdf.open(pdf) as doc:
        return any(is_ocr_page(p) for p in doc)


# ---------------------------------------------------------------- converters
@cache
def converter(run: str):
    """Docling converter for run "layer" (existing text layer) or "vision" (forced full-page
    OCR). Built once per process: loading the layout and table models takes a few seconds."""
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        OcrMacOptions,
        PdfPipelineOptions,
        TesseractCliOcrOptions,
    )
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions(do_table_structure=True, do_ocr=(run == "vision"))
    if run == "vision":
        opts.ocr_options = (OcrMacOptions(force_full_page_ocr=True, lang=["en-US"])
                            if sys.platform == "darwin"
                            else TesseractCliOcrOptions(force_full_page_ocr=True, lang=["eng"]))
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})


def convert(pdf: Path, run: str, page_range: tuple[int, int] | None = None):
    """DoclingDocument for the whole PDF, or for page_range=(first, last), 1-based."""
    kwargs = {"page_range": page_range} if page_range else {}
    return converter(run).convert(pdf, **kwargs).document


# ---------------------------------------------------------------- prose
def is_noise(text: str) -> bool:
    """Stamps and scan specks that docling reads as tiny text items: "copy", "MASTER",
    "0 o", "DE: Of Deno:10/21/26". Fewer than 3 words of 3+ letters."""
    return len(re.findall(r"[A-Za-z]{3,}", text)) < 3


def page_prose(doc) -> dict[int, str]:
    """page -> body text in reading order, one item per paragraph ("\\n\\n" between).

    Left out: furniture (page headers/footers; ingest reads annex footers from the PyMuPDF
    text instead), captions (they go with their table) and noise. Only plain "text" items
    are noise-filtered: list items and headings can be short ("a. Attending Nephrologist").
    List numbering is stored apart from the text ("3.", "a.") and is added back."""
    pages: dict[int, list[str]] = {}
    for t in doc.texts:
        if not t.prov or t.content_layer.value == "furniture":
            continue
        label = str(t.label)
        if label == "caption" or (label == "text" and is_noise(t.text)):
            continue
        marker = getattr(t, "marker", "") or ""
        pages.setdefault(t.prov[0].page_no, []).append(f"{marker} {t.text}".strip())
    return {p: "\n\n".join(items) for p, items in pages.items()}


# ---------------------------------------------------------------- tables
CAPTION_TEXT = re.compile(r"^Table\s+\d+\s*[:.;]", re.IGNORECASE)   # "Table 1: Package Code, ..."
MAX_SUBHEADING_LEN = 200   # a longer list item is policy text, not a heading for the table


def table_breadcrumbs(doc) -> dict[str, str]:
    """table self_ref -> "section heading · sub-heading · caption", so every table chunk
    says what its rows are, even when docling keeps the table apart from its labels.

    - section heading: the nearest section_header above the table.
    - sub-heading: a short numbered list item right before the table ("1. Living Organ
      Donor Transplantation with Induction using Basiliximab ..."). Docling often tags
      these as list items, not section headers. A table continued from the previous page
      keeps the sub-heading of the table it continues.
    - caption: the table's own caption, else the first caption after it. The circulars put
      captions below their tables, and docling often leaves them unlinked plain text, or
      links one caption to the last part of a table split over two pages. Only captions
      before the next heading or sub-heading are used."""
    heading, sub, previous = "", "", None   # previous: last body item that isn't a picture
    own_caption, sub_of, heading_of = {}, {}, {}
    waiting = []   # tables without a caption, waiting for one below them
    for item, _ in doc.iterate_items():
        label = str(item.label)
        if label == "picture" or item.content_layer.value == "furniture":
            continue
        text = (getattr(item, "text", "") or "").strip()
        if label == "section_header":
            heading, sub, waiting = text, "", []
        elif label == "table":
            prev_label = str(previous.label) if previous is not None else ""
            if prev_label == "list_item" and len(previous.text) <= MAX_SUBHEADING_LEN:
                marker = getattr(previous, "marker", "") or ""
                sub = f"{marker} {previous.text}".strip()
            elif prev_label != "table":   # neither a sub-heading nor a continued table
                sub = ""
            heading_of[item.self_ref], sub_of[item.self_ref] = heading, sub
            caption = " ".join(c.resolve(doc).text for c in item.captions).strip()
            if caption:
                for ref in waiting:   # earlier parts of a table split over pages
                    own_caption[ref] = caption
                waiting = []
                own_caption[item.self_ref] = caption
            else:
                waiting.append(item.self_ref)
        elif label in ("caption", "text") and CAPTION_TEXT.match(text):
            for ref in waiting:
                own_caption[ref] = text
            waiting = []
        elif label == "list_item" and waiting and len(text) <= MAX_SUBHEADING_LEN:
            waiting = []   # a new sub-heading: later captions belong to later tables
        previous = item
    return {ref: " · ".join(p for p in (heading_of[ref], sub_of[ref], own_caption.get(ref, "")) if p)
            for ref in heading_of}


MAX_LABEL_LEN = 60   # a longer "column header" is form text, not a label


def row_sentence(columns, values) -> str:
    """One table row as one line: "Molecule: Metformin®; Preparation: 500 mg ...; Fixed Fee Schedule: P4.75".

    Skipped: empty cells, and a cell repeating the previous one (a merged cell spanning
    several columns, common in forms). Written without a label: numbered columns (no header
    found), labels equal to the value, and long labels (forms read as tables, where the
    "header" is a sentence)."""
    parts, previous = [], None
    for col, val in zip(columns, values):
        val = str(val).strip()
        if not val or val.lower() == "nan" or val == previous:
            continue
        previous = val
        col = str(col).strip()
        bare = not col or col.isdigit() or col == val or len(col) > MAX_LABEL_LEN
        parts.append(val if bare else f"{col}: {val}")
    return "; ".join(parts)


def page_tables(doc) -> dict[int, PageTables]:
    """page -> [(prefix, rows)] for every table. prefix is the table's breadcrumb,
    "section heading · sub-heading · caption" (any part may be missing)."""
    breadcrumbs, pages = table_breadcrumbs(doc), {}
    for tbl in doc.tables:
        if not tbl.prov:
            continue
        prefix = breadcrumbs.get(tbl.self_ref, "")
        df = tbl.export_to_dataframe(doc=doc)
        rows = [r for r in (row_sentence(df.columns, v) for v in df.itertuples(index=False)) if r]
        if rows:
            pages.setdefault(tbl.prov[0].page_no, []).append((prefix, rows))
    return pages


def split_long_row(row: str, room: int) -> list[str]:
    """A row longer than room (forms read as tables) split at cell ("; "), sentence or word
    boundaries. Real rate/fee rows are far shorter and are never split."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(chunk_size=room, chunk_overlap=0,
                                              separators=["; ", ". ", " ", ""], keep_separator="end")
    return [p.strip() for p in splitter.split_text(row) if p.strip()]


def pack_rows(prefix: str, rows: list[str], size: int) -> list[str]:
    """Whole rows packed greedily into chunks of at most `size` characters, each starting
    with prefix. A row is only split when it can't fit in a chunk on its own."""
    room = max(100, size - len(prefix) - 1)
    rows = [piece for r in rows for piece in (split_long_row(r, room) if len(r) > room else [r])]
    chunks, current = [], prefix
    for r in rows:
        if len(current) + 1 + len(r) > size and current != prefix:
            chunks.append(current)
            current = prefix
        current += "\n" + r
    if current != prefix:
        chunks.append(current)
    return chunks


# ---------------------------------------------------------------- clean-up
_PRICE_MISREAD = re.compile(r"\bP(\d{1,3}(?:,\d{3})*)[-:](\d{2})\b")


def fix_numbers(text: str) -> str:
    """Peso amounts the source OCR misread: "P4-75" / "P15:75" -> "P4.75" / "P15.75"."""
    return _PRICE_MISREAD.sub(r"P\1.\2", text)


# ---------------------------------------------------------------- one PDF
def parse_pdf(pdf: Path) -> dict[int, tuple[str, PageTables]]:
    """page -> (prose, tables) for a scanned PDF. Prose from the vision run; tables from the
    layer run, except on pages without a text layer, where only the vision run has text."""
    vision, layer = convert(pdf, "vision"), convert(pdf, "layer")
    prose, layer_tables, vision_tables = page_prose(vision), page_tables(layer), page_tables(vision)

    with pymupdf.open(pdf) as doc:
        no_layer = {i + 1 for i, p in enumerate(doc) if len(p.get_text().strip()) < OCR_MIN_CHARS}
        n_pages = len(doc)

    return {p: (prose.get(p, ""), (vision_tables if p in no_layer else layer_tables).get(p, []))
            for p in range(1, n_pages + 1)}
