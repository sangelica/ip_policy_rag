import pymupdf
import re
import yaml

from pathlib import Path
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CONFIG, PROJECT_ROOT, get_embeddings
from src.docling_parser import fix_numbers, is_scanned, pack_rows, parse_pdf
from src.vector_store import get_vector_store
from src.log import get_logger, setup_logging

logger = get_logger(__name__)

RAW_DIR = PROJECT_ROOT / CONFIG["ingest"]["raw_dir"]
OCR_DIR = PROJECT_ROOT / CONFIG["ingest"]["ocr_dir"]
FILE = RAW_DIR / "PC2024-0013.pdf"

OCR_MIN_CHARS = 50  # fewer characters than this = no usable text layer (scanned page)

# abbreviation -> full form, from config.yaml (empty dict if the section is missing)
ABBREVIATIONS: dict[str, str] = CONFIG["ingest"].get("abbreviations") or {}


def _build_abbrev_pattern(abbrevs: dict[str, str]) -> re.Pattern | None:
    """One regex matching every abbreviation and every full form.

    Each entry gets two named groups, f<i> (full form) and a<i> (abbreviation), so the
    replacement knows which entry matched. Longest alternatives go first, so "Offices"
    is tried before "Office" and "PROs" before "PRO".
    """
    if not abbrevs:
        return None
    alts = []
    for i, (abbr, full) in enumerate(abbrevs.items()):
        a = re.escape(abbr)
        # Full form: any whitespace between words (line breaks, double spaces), any
        # letter case, optionally already followed by "(ABBR)" so it isn't doubled.
        f = r"[\s\-]+".join(re.escape(word) for word in full.split())
        alts.append((len(full), rf"(?P<f{i}>\b(?i:{f})\b(?:\s*\({a}\))?)"))
        # Abbreviation: whole word, case-sensitive (so the word "pro" is left alone).
        alts.append((len(abbr), rf"(?P<a{i}>\b{a}\b)"))
    alts.sort(key=lambda x: x[0], reverse=True)
    return re.compile("|".join(pattern for _, pattern in alts))


ABBREV_PATTERN = _build_abbrev_pattern(ABBREVIATIONS)
ABBREV_ITEMS = list(ABBREVIATIONS.items())


def expand_abbreviations(text: str) -> str:
    """Write every abbreviation and full form as "Full Form (ABBR)".

    PRO -> PhilHealth Regional Office (PRO); PhilHealth Regional Offices -> ... (PROs).
    Done in a single pass, so replaced text is never matched again.
    """
    if ABBREV_PATTERN is None:
        return text

    def replace(m: re.Match) -> str:
        abbr, full = ABBREV_ITEMS[int(m.lastgroup[1:])]   # "f1" / "a1" -> entry 1
        return f"{full} ({abbr})"

    return ABBREV_PATTERN.sub(replace, text)


# Annex pages carry a footer like "Page 2 of 4 of Annex A"; main pages say "Page 3 of 8".
ANNEX_FOOTER = re.compile(r"Page\s+\d+\s+of\s+\d+\s+of\s+Annex\b", re.IGNORECASE)
# The first page of an annex starts with its heading: "Annex A: ..." / "Annex I; ..." (OCR often reads ":" as ";").
ANNEX_HEADING = re.compile(r"\s*Annex\s+(?:[A-Z]|[IVX]+)\b\s*[:;.\-–]", re.IGNORECASE)


def doc_part(raw_text: str) -> str:
    """Return "annex" or "main" for one page, from its raw (uncleaned) text.

    Only the footer and the very start of the page are checked: the main body also
    mentions annexes ("...written notice (Annex A; Notice of ...)"), so searching the
    whole page would mislabel it. Pages that can't be identified default to "main".
    """
    if ANNEX_FOOTER.search(raw_text) or ANNEX_HEADING.match(raw_text):
        return "annex"
    return "main"


def page_text(page: pymupdf.Page, cache_dir: Path) -> tuple[str, bool]:
    """Return (text, used_ocr) for one page.

    Uses the PDF's text layer when it has one. Otherwise runs Tesseract OCR and caches
    the result as cache_dir/pNN.txt, so OCR runs once per page, not on every ingest.
    """
    cache_file = cache_dir / f"p{page.number + 1:02d}.txt"
    if cache_file.exists():                      # only OCR'd pages are ever cached
        return cache_file.read_text(encoding="utf-8"), True

    text = page.get_text("text")
    if len(text.strip()) >= OCR_MIN_CHARS:
        return text, False

    tp = page.get_textpage_ocr(language="eng", dpi=300, full=True)
    text = page.get_text("text", textpage=tp)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(text, encoding="utf-8")
    return text, True


# ---------------------------------------------------------------------------------------
# Context header: every chunk starts with the circular it comes from (and the annex, on
# annex pages), e.g.
#   PC 2026-0022 · PhilHealth GAMOT Nationwide Implementation (Revision 1) › Annex A.2: GAMOT Fixed Fee Schedule
# so search and the LLM can tell near-identical text in different circulars apart.
# ---------------------------------------------------------------------------------------

REGISTRY_PATH = PROJECT_ROOT / CONFIG["ingest"].get("registry", "data/registry.yaml")
REGISTRY: dict[str, dict] = (yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8")) or {}) if REGISTRY_PATH.exists() else {}

# "Annex A.2: GAMOT Fixed Fee Schedule" at the start of an annex page. OCR variants seen:
# "Annex A.i:" / "Annex A,i,:" (for A.1), "Annex B.2\". Title = capitalised words and
# short connectors, stopping at the first other word.
_TITLE_WORD = r"(?:[A-Z][\w'’/&()\-]*|and|of|for|the|in|to|on|or|with|by)"
ANNEX_TITLE_RE = re.compile(
    rf"^\s*Annex\s+([A-Z](?:[.,]\s?[0-9iIl]{{1,2}}[.,]?)?|[IVX]+)\s*[:;.\\]\s*({_TITLE_WORD}(?:\s+{_TITLE_WORD}){{0,9}})")
ANNEX_FOOTER_ID = re.compile(r"Page\s+\d+\s+of\s+\d+\s+of\s+Annex\s+([A-Z](?:[.,]\s?[0-9iIl]{1,2})?)", re.IGNORECASE)
_CONNECTORS = {"and", "of", "for", "the", "in", "to", "on", "or", "with", "by"}


def norm_annex_id(raw_id: str) -> str:
    """OCR variants of one annex id -> one form: "A.i", "A,i,", "A. 1", "A.1." -> "A.1"."""
    s = raw_id.replace(",", ".").replace(" ", "").replace("\\", "").rstrip(".")
    return re.sub(r"\.[iIl]$", ".1", s)


def trim_title(text: str) -> str:
    """Keep the title words at the start of text and stop where the page's next text
    begins: the "Republic of the Philippines" letterhead, an ALL-CAPS heading (two
    capitalised words in a row such as "PERFORMANCE COMMITMENT"), or a repeated word
    ("GAMOT Fixed Fee Schedule Fixed Fee ..."). At most 12 words."""
    words, seen = [], set()
    for token in text.split():
        w = token.strip("()“”\"'‘’,;:.")                  # "Schedule)," -> "Schedule"
        if (not w or not re.fullmatch(_TITLE_WORD, w) or w.lower() in seen
                or w in ("Republic", "Annex", "Page")     # letterhead / next list item / footer
                or re.fullmatch(r"[IVX]{1,4}", w)         # next section's numeral: "VI. PENALTY"
                or (words and token.startswith("("))):    # an aside after the title: "(ME Form)"
            break
        if len(words) >= 2 and len(w) >= 3 and w.isupper() and words[-1].isupper() and len(words[-1]) >= 3:
            words.pop()                                   # drop the first word of the caps run too
            break
        words.append(w)
        seen.add(w.lower())
        if len(words) == 12 or token[-1] in ",;:)." :     # punctuation after a word ends the title
            break
    while words and words[-1] in _CONNECTORS:             # "Checklist of" -> "Checklist"
        words.pop()
    while len(words) > 1 and len(words[-1]) == 1:         # stray single letters: "Template I"
        words.pop()
    return " ".join(words)


ANNEX_LIST_ITEM = re.compile(r"Annex\s+([A-Z](?:[.,]\s?[0-9iIl]{1,2}[.,]?)?)\s*[:;.\\]\s*")


def annex_titles(pdf_file: pymupdf.Document) -> dict[str, str]:
    """Annex id -> title, read from the circular's own list of annexes in its main text
    ("J. Annexes ... Annex A: Pre-authorization Checklist and Request Form Annex B: ...").
    The list gives cleaner titles than the annex pages, whose headings run into the
    page's letterhead and table headers. The list sits near the end of the main text, so
    the last mention of each id wins over earlier in-text references ("(Annex B: List...").
    Main pages are those whose footer doesn't say "of Annex" (doc_part() can mislabel a
    main page that starts with an annex title, e.g. the list continuing on a new page)."""
    titles: dict[str, str] = {}
    for page in pdf_file:
        raw = page.get_text("text")
        if ANNEX_FOOTER.search(raw):
            continue
        text = " ".join(raw.split())
        for m in ANNEX_LIST_ITEM.finditer(text):
            title = trim_title(text[m.end():])
            if len(title) >= 4:
                titles[norm_annex_id(m.group(1))] = title
    return titles


def annex_label(raw_text: str, current: str, titles: dict[str, str]) -> str:
    """The annex this page belongs to, e.g. "Annex A.2: GAMOT Fixed Fee Schedule".

    A page that starts with an annex heading, or whose footer names an annex ("Page 2 of
    6 of Annex C"), sets the annex; other annex pages continue the current one. The title
    comes from the circular's annex list (titles), else from the page heading.
    """
    m = ANNEX_TITLE_RE.match(" ".join(raw_text.split()))
    footer = ANNEX_FOOTER_ID.search(raw_text)
    if m:
        annex_id, heading_title = norm_annex_id(m.group(1)), trim_title(m.group(2))
    elif footer:
        annex_id, heading_title = norm_annex_id(footer.group(1)), ""
    else:
        return current
    if current.split(":")[0] == f"Annex {annex_id}" and not m:
        return current                                    # same annex continues: keep its title
    title = titles.get(annex_id) or heading_title
    return f"Annex {annex_id}: {title}" if title else f"Annex {annex_id}"


def chunk_header(file_name: str, annex: str = "") -> str:
    """'PC 2026-0019 · Z Benefits Package for Kidney Transplantation (Revision 1)', plus
    ' › Annex …' on annex pages. Falls back to the file name for a PDF that isn't in
    data/registry.yaml."""
    reg = REGISTRY.get(file_name)
    head = (f"{reg['type']} {reg['year']}-{reg['number']:04d} · {reg['short_title']}"
            if reg else Path(file_name).stem)
    return f"{head} › {annex}" if annex else head


def make_splitter(chunk_size: int) -> RecursiveCharacterTextSplitter:
    """The text splitter for one chunk-body size (chunk_size minus the header)."""
    if not CONFIG["ingest"]["list_aware_split"]:
        return RecursiveCharacterTextSplitter(chunk_size=chunk_size,
                                              chunk_overlap=CONFIG["ingest"]["chunk_overlap"])
    # Try to cut at paragraphs, then numbered items, then lettered items, then sentences
    # List aware chunking so that middle of an item in list is not cut off
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=CONFIG["ingest"]["chunk_overlap"],
        separators=[
            r"\n\n",            # paragraph break
            r"(?=\s\d{1,2}\.\s)",   # before " 3. "  (numbered item)
            r"(?=\s[a-z]\.\s)", # before " c. "  (lettered sub-item)
            r"(?<=\.)\s",       # after a full stop (sentence end)
            r"\s",              # any space
            "",                 # last resort: any character
        ],
        is_separator_regex=True,
    )


# ---------------------------------------------------------------------------------------
# Lead-ins: a list split across chunks leaves its later items without the sentence that
# introduces them. R24 Q8: p4-c4 starts "b. Coordination ... c. ... within seven (7)
# calendar days", and the words the question uses ("PhilHealth Regional Office", "written
# notice") are only in the lead-in "3. Upon receiving the written notice ... the concerned
# PhilHealth Regional Office (PRO) shall ... including but not limited to:" in p4-c3.
# With ingest.lead_in: true, a chunk that starts inside a list gets that lead-in copied in
# as its first paragraph (after the header), and metadata lead_in / lead_in_page record it.
# ---------------------------------------------------------------------------------------
# List label at the start of a paragraph, by kind: "a.2.1." / "a.1." (sub), "3." (num),
# "iv." (roman, 2+ letters), "c." (letter), "G." (upper: usually a section heading).
ITEM_KINDS = [
    ("sub2", re.compile(r"^[a-z]\.\d+\.\d+\.?\s")),
    ("sub1", re.compile(r"^[a-z]\.\d+\.?\s")),
    ("num", re.compile(r"^\(?\d{1,2}[.)]\s")),
    ("roman", re.compile(r"^\(?(?:ii|iii|iv|vi|vii|viii|ix|xi)[.)]\s")),
    ("letter", re.compile(r"^\(?[a-z][.)]\s")),
    ("upper", re.compile(r"^[A-Z][.)]\s")),
]
# Paragraph boundaries inside a chunk body: blank lines, and before a list label that
# follows a space (the PyMuPDF path joins single line breaks, so items can share a paragraph).
PARAGRAPH_SPLIT = re.compile(r"\n\n+|\s(?=(?:[a-z]\.\d+(?:\.\d+)?\.?|\d{1,2}\.|[a-z]\.)\s)")


def item_kind(paragraph: str) -> str | None:
    """'b. Late filing.' -> 'letter'; '3. Upon ...' -> 'num'; plain text -> None."""
    return next((kind for kind, pattern in ITEM_KINDS if pattern.match(paragraph)), None)


class LeadIns:
    """Tracks open lists through one document, chunk by chunk, across pages.

    A paragraph ending in ':' opens a list: it becomes a lead-in. The first item after it
    fixes the list's item kind ('3. ...:' -> 'a.', 'b.'). The list stays open for its own
    items (and anything nested inside them) and closes at a sibling of the lead-in ('4.'
    after '3. ...:'), at an item of an unrelated kind, or at a plain paragraph.
    """

    def __init__(self):
        self.stack = []   # open lists, innermost last: [lead text, lead kind, item kind, page]

    def _place(self, kind: str | None, stack: list) -> list:
        """The stack after a paragraph of this kind: closed lists popped off."""
        if kind is None:
            return []
        stack = list(stack)
        while stack:
            _, lead_kind, child_kind, _ = stack[-1]
            if kind == lead_kind:           # sibling of the lead-in: its list is closed
                stack.pop()
                continue
            if child_kind is None:          # first item of this list fixes the item kind
                stack[-1] = stack[-1][:2] + [kind, stack[-1][3]]
                break
            if kind == child_kind:          # another item of the innermost open list
                break
            stack.pop()                     # sibling of the lead-in, or unrelated: list closed
        return stack

    def read(self, body: str, page: int) -> tuple[str, int]:
        """Process one chunk body in order. Returns (lead-in, its page) to copy into this
        chunk, or ("", 0): the parent lead-in of the chunk's first paragraph, if that
        paragraph is a list item inside an open list and the lead-in isn't already there."""
        paragraphs = [p.strip() for p in PARAGRAPH_SPLIT.split(body) if p and p.strip()]
        lead = ("", 0)
        if paragraphs and (kind := item_kind(paragraphs[0])):
            stack = self._place(kind, self.stack)
            if stack and stack[-1][0] not in body:
                lead = (stack[-1][0], stack[-1][3])
        for p in paragraphs:                # then update the state with the whole chunk
            self.stack = self._place(item_kind(p), self.stack)
            if p.endswith(":") and not any(s[0] == p for s in self.stack):
                self.stack.append([p, item_kind(p), None, page])
        return lead


def with_lead_ins(bodies: list[str], page: int, leads: LeadIns | None) -> list[tuple[str, str, int]]:
    """[(text, lead_in, lead_in_page)] for one page's chunk bodies, the lead-in (if any)
    copied in as the first paragraph. leads=None (ingest.lead_in off): bodies unchanged."""
    out = []
    for body in bodies:
        lead, lead_page = leads.read(body, page) if leads else ("", 0)
        out.append((f"{lead}\n\n{body}" if lead else body, lead, lead_page))
    return out


""" Ingest pdf file"""
def ingest(vector_store: Chroma, file=FILE):
    cache_dir = OCR_DIR / Path(file).stem          # data/ocr/PC2024-0013/
    file_name = Path(file).name
    reg = REGISTRY.get(file_name, {})
    if not reg:
        logger.warning("%s is not in %s; header uses the file name", file_name, REGISTRY_PATH.name)
    annex = ""                                     # current annex label, carried across pages
    stem = Path(file).stem
    leads = LeadIns() if CONFIG["ingest"].get("lead_in", False) else None   # open lists, across pages

    # ingest.parser: hybrid sends scanned PDFs through docling (prose from Vision OCR, tables
    # from the text layer, see src/docling_parser.py); digital PDFs always use PyMuPDF.
    use_docling = CONFIG["ingest"].get("parser", "pymupdf") == "hybrid" and is_scanned(Path(file))
    parser = "hybrid" if use_docling else "pymupdf"
    parsed = parse_pdf(Path(file)) if use_docling else {}   # page -> (prose, tables)
    logger.info("%s: parser %s", file_name, parser)

    with pymupdf.open(file) as pdf_file:
        titles = annex_titles(pdf_file)            # annex id -> title, from the circular's annex list

        for page_num in range(len(pdf_file)):
            page = page_num + 1  # PyMuPDF is 0-based; citations use human page numbers
            text, used_ocr = page_text(pdf_file[page_num], cache_dir)

            if not text.strip():  # blank page, or OCR found nothing: nothing to embed
                logger.info("%s: skipped page %d, no text", file_name, page)
                continue

            # Annex detection always reads the PyMuPDF text: its footers ("Page 2 of 6 of
            # Annex C") and headings are what the annex regexes are tuned on.
            part = doc_part(text)  # detect before cleanup, while footer/heading line breaks are intact
            annex = annex_label(text, annex, titles) if part == "annex" else ""

            # Context header on every chunk. The header counts towards chunk_size, so the
            # body is split to (chunk_size - header) and each chunk stays within chunk_size.
            header = chunk_header(file_name, annex)
            body_size = max(200, CONFIG["ingest"]["chunk_size"] - len(header) - 2)   # 2 = "\n\n"

            chunks = []   # (chunk id, text, content_type, lead_in, lead_in_page)
            if use_docling:
                prose, tables = parsed.get(page, ("", []))
                # docling items are already whole paragraphs: no line-break clean-up needed
                prose = expand_abbreviations(fix_numbers(prose))
                bodies = with_lead_ins(make_splitter(body_size).split_text(prose), page, leads)
                chunks += [(f"{stem}-p{page}-c{i}", f"{header}\n\n{c}", "text", lead, lead_page)
                           for i, (c, lead, lead_page) in enumerate(bodies)]
                # tables: whole rows only, each chunk starts with header + table heading/caption
                table_texts = []
                for prefix, rows in tables:
                    rows = [expand_abbreviations(fix_numbers(r)) for r in rows]
                    start = f"{header}\n\n{prefix}" if prefix else f"{header}\n"
                    table_texts += pack_rows(start, rows, CONFIG["ingest"]["chunk_size"])
                chunks += [(f"{stem}-p{page}-t{j}", t, "table", "", 0) for j, t in enumerate(table_texts)]
            else:
                text = re.sub(r"[ \t]*\n[ \t]*\n\s*", "\n\n", text)   # 1. tidy paragraph breaks to exactly "\n\n"
                text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)          # 2. single newline → space
                text = expand_abbreviations(text)                     # 3. "PRO" / full form → "Full Form (PRO)"
                bodies = with_lead_ins(make_splitter(body_size).split_text(text), page, leads)
                chunks += [(f"{stem}-p{page}-c{i}", f"{header}\n\n{c}", "text", lead, lead_page)
                           for i, (c, lead, lead_page) in enumerate(bodies)]

            if not chunks:
                logger.info("%s: skipped page %d, no chunks", file_name, page)
                continue

            docs = []
            ids = []
            for i, (chunk_id, chunk, content_type, lead, lead_page) in enumerate(chunks):

                logger.debug("CHUNK %s\n%s", chunk_id, chunk)

                metadata = {}
                metadata["source"] = Path(file).name
                metadata["page"] = page
                metadata["chunk"] = i
                metadata["ocr"] = used_ocr or use_docling  # OCR text has character errors: trust it less
                metadata["doc_part"] = part  # "annex" or "main"
                metadata["content_type"] = content_type  # "text" or "table" (a table's rows)
                metadata["parser"] = parser              # "pymupdf" or "hybrid"
                # From data/registry.yaml (Chroma metadata can't be None: "" / 0 when unknown)
                metadata["circular_type"] = reg.get("type", "")      # "PC" circular / "PA" advisory
                metadata["circular_year"] = reg.get("year", 0)       # e.g. 2026
                metadata["circular_number"] = reg.get("number", 0)   # e.g. 19
                metadata["title"] = reg.get("title", "")
                metadata["annex"] = annex                            # e.g. "Annex A.2: GAMOT Fixed Fee Schedule"
                metadata["lead_in"] = lead              # copied-in list lead-in ("" if none)
                metadata["lead_in_page"] = lead_page    # page the lead-in is printed on (0 if none)
                doc = Document(page_content = chunk, metadata=metadata)
                ids.append(chunk_id)
                docs.append(doc)

            vector_store.add_documents(docs, ids=ids)


# Runs only with `python -m src.ingest`, not when another module imports this file.
if __name__ == "__main__":
    setup_logging()

    vector_store = get_vector_store()

    for pdf in sorted(RAW_DIR.glob("*.pdf")):    # every PDF in data/raw, not just one
        if pdf.name != "PC2024-0013.pdf": # skip ocr for now
            logger.info("ingesting %s", pdf.name)
            ingest(vector_store, pdf)

    logger.info("index now holds %d chunks", len(vector_store.get()["ids"]))

#store = get_vector_store()
    for part in ("main", "annex"):
        pages = sorted({m["page"] for m in vector_store.get(where={"$and": [{"source": "PC2026-0002.pdf"}, {"doc_part": part}]})["metadatas"]})
        logger.info("PC2026-0002 %s pages: %s", part, pages)
