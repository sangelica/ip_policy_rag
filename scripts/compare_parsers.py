"""Compare parsers on a few problem pages before changing ingest.

For each page, three versions of the text are compared:
  pymupdf      the current ingest input: the PDF's own text layer (publisher's OCR), with
               ingest's line-break clean-up
  docling      docling layout + table model, reading the existing text layer
  docling_ocr  docling with every page re-OCR'd by macOS Vision (force_full_page_ocr)
  hybrid       prose from docling_ocr (doc.texts) + tables from docling (doc.tables), each
               table written as chunks of row sentences with its heading and caption

Comparing pymupdf with docling shows what the layout and table model changes. Comparing
docling with docling_ocr shows what the re-OCR changes.

Each version is scored with the scripts/ocr_quality.py measures (unknown words, glued words,
digit mix-ups), and checked for the phrases the golden answer needs, e.g. "maximum of three"
(the current text layer has "ofthree").

Needs:  pip install docling ocrmac      (macOS only for ocrmac)
Run from the project root:
    python -m scripts.compare_parsers
    python -m scripts.compare_parsers --no-ocr          # skip the slow Vision OCR pass
    python -m scripts.compare_parsers --page PC2026-0020.pdf:9

Writes eval/output/<YYYY-MM-DD>/parser_compare_<HHMM>.md with the full text of each
version, side by side per page. Test only: ingest and the index are not changed.
"""
import argparse
import re
import time
from collections import Counter
from datetime import datetime

import pymupdf

from scripts.ocr_quality import RAW_DIR, WORD, load_vocabulary, score_page
from src.config import PROJECT_ROOT
from src.docling_parser import converter, pack_rows, page_prose, page_tables

# (file, page, failing question, phrases the answer needs)
PAGES = [
    ("PC2026-0019.pdf", 6, "Q34 MDT specialists", ["3. The MDT", "Attending Nephrologist", "organ donation"]),
    ("PC2026-0019.pdf", 7, "Q38 coordinator limit", ["maximum of three (3)"]),
    ("PC2026-0020.pdf", 9, "Q39 CABG rate table", ["Standard Risk", "660,000", "Z030A"]),
    ("PC2026-0022.pdf", 38, "Q20 metformin price", ["4.75", "5.25", "Metformin"]),
    ("PC2026-0021.pdf", 3, "Q26 ACA start collecting", ["Collection and Remittance Agreement"]),
    ("PC2026-0021.pdf", 5, "Q28 amended circular", ["2022-0021", "Payment Validation of Premium"]),
    ("PC2026-0002.pdf", 4, "Q8 days to respond", ["seven (7)"]),
]


def clean(text: str) -> str:
    """Same line-break clean-up as ingest steps 1-2, so the pymupdf text matches what ingest uses."""
    text = re.sub(r"[ \t]*\n[ \t]*\n\s*", "\n\n", text)
    return re.sub(r"(?<!\n)\n(?!\n)", " ", text).strip()


def has_phrase(phrase: str, text: str) -> bool:
    """Case- and whitespace-tolerant, but a missing space still fails ("ofthree" != "of three")."""
    squash = lambda s: re.sub(r"[\s|*#]+", " ", s.lower()).replace("₱", "p")
    return squash(phrase) in squash(text)


def pymupdf_text(file: str, page: int) -> str:
    with pymupdf.open(RAW_DIR / file) as doc:
        return clean(doc[page - 1].get_text("text"))


def make_docling(force_ocr: bool):
    """The same converters ingest uses (src/docling_parser.py)."""
    return converter("vision" if force_ocr else "layer")


_DOCS = {}   # (id(converter), file, page) -> DoclingDocument, so hybrid reuses the two runs


def docling_doc(converter, file: str, page: int):
    key = (id(converter), file, page)
    if key not in _DOCS:
        _DOCS[key] = converter.convert(RAW_DIR / file, page_range=(page, page)).document
    return _DOCS[key]


def docling_text(converter, file: str, page: int) -> str:
    """Markdown as docling writes it. Not passed through clean(): joining single line breaks
    would merge every table row onto one line."""
    return docling_doc(converter, file, page).export_to_markdown().strip()


# ---------------------------------------------------------------- hybrid
# What ingest.parser: hybrid does, via src/docling_parser.py: prose from the Vision OCR
# run, tables from the text-layer run. Without the context header and fix_numbers(), so
# this measures the parser only.

TABLE_CHUNK_SIZE = 700


def hybrid(tl_conv, vo_conv, file: str, page: int) -> tuple[str, list[str], list[str]]:
    """(prose, table chunks, footers) for one page."""
    vo_doc = docling_doc(vo_conv, file, page)
    footers = [t.text for t in vo_doc.texts if t.content_layer.value == "furniture"]
    prose = page_prose(vo_doc).get(page, "")
    tables = [c for prefix, rows in page_tables(docling_doc(tl_conv, file, page)).get(page, [])
              for c in pack_rows(prefix or "Table", rows, TABLE_CHUNK_SIZE)]
    return prose, tables, footers


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-ocr", action="store_true", help="skip the docling + macOS Vision OCR pass")
    ap.add_argument("--page", action="append", help="extra FILE:PAGE to compare (repeatable)")
    args = ap.parse_args()

    pages = PAGES + [(p.split(":")[0], int(p.split(":")[1]), "extra", []) for p in (args.page or [])]

    # Vocabulary from the current corpus, as in ocr_quality.py, so the scores are comparable.
    corpus = Counter()
    for pdf in RAW_DIR.glob("*.pdf"):
        with pymupdf.open(pdf) as d:
            corpus.update(w.lower() for p in d for w in WORD.findall(p.get_text()))
    vocab = load_vocabulary(corpus)

    tl_conv = make_docling(force_ocr=False)
    parsers = {"pymupdf": lambda f, p: pymupdf_text(f, p),
               "docling": lambda f, p: docling_text(tl_conv, f, p)}
    if not args.no_ocr:
        vo_conv = make_docling(force_ocr=True)
        parsers["docling_ocr"] = lambda f, p: docling_text(vo_conv, f, p)
        parsers["hybrid"] = lambda f, p: hybrid(tl_conv, vo_conv, f, p)   # reuses the two runs above

    results = []      # (file, page, note, phrases, {parser: (text, secs, score, phrases_found)})
    hybrid_out = {}   # (file, page) -> (prose, table chunks, footers)
    for file, page, note, phrases in pages:
        row = {}
        for name, parse in parsers.items():
            t0 = time.perf_counter()
            out = parse(file, page)
            secs = time.perf_counter() - t0
            if name == "hybrid":
                hybrid_out[(file, page)] = out
                prose, tables, _ = out
                text = "\n\n".join([prose, *tables])     # scored and searched as one text
            else:
                text = out
            row[name] = (text, secs, score_page(text, vocab), [p for p in phrases if has_phrase(p, text)])
        results.append((file, page, note, phrases, row))

        print(f"\n{file} p{page}  ({note})  needs: {phrases}")
        print(f"  {'parser':<12} {'secs':>5} {'words':>6} {'unknown%':>9} {'glued':>6} {'6o':>3}  phrases found")
        for name, (text, secs, s, found) in row.items():
            print(f"  {name:<12} {secs:>5.1f} {s['words']:>6} {s['unknown_pct']:>8}% {s['glued']:>6} "
                  f"{s['digit_mixups']:>3}  {len(found)}/{len(phrases)} {found}")
        if (file, page) in hybrid_out:
            _, tables, footers = hybrid_out[(file, page)]
            print(f"  hybrid: {len(tables)} table chunk(s), footers {footers}")
            for c in tables[:2]:
                print("    ┌ " + c.replace("\n", "\n    │ ")[:600])

    # totals
    print("\nTOTAL over all pages")
    for name in parsers:
        found = sum(len(r[4][name][3]) for r in results)
        need = sum(len(r[3]) for r in results)
        glued = sum(r[4][name][2]["glued"] for r in results)
        unk = sum(r[4][name][2]["unknown_pct"] for r in results) / len(results)
        secs = sum(r[4][name][1] for r in results)
        print(f"  {name:<12} phrases {found}/{need}   glued {glued:>3}   avg unknown {unk:.1f}%   {secs:.0f}s")

    # full text per page, for reading
    out_dir = PROJECT_ROOT / "eval" / "output" / datetime.now().strftime("%Y-%m-%d")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"parser_compare_{datetime.now():%H%M}.md"
    with out.open("w", encoding="utf-8") as f:
        f.write("# Parser comparison\n\n")
        for file, page, note, phrases, row in results:
            f.write(f"## {file} p{page}: {note}\n\nNeeds: {phrases}\n\n")
            for name, (text, secs, s, found) in row.items():
                f.write(f"### {name} ({secs:.1f}s, unknown {s['unknown_pct']}%, glued {s['glued']}, "
                        f"phrases {len(found)}/{len(phrases)})\n\n")
                if name == "hybrid":
                    prose, tables, footers = hybrid_out[(file, page)]
                    f.write(f"Footers (not chunked): {footers}\n\n**Prose** (Vision OCR):\n\n```\n{prose}\n```\n\n")
                    for i, c in enumerate(tables, 1):
                        f.write(f"**Table chunk {i}** (text layer, {len(c)} chars):\n\n```\n{c}\n```\n\n")
                else:
                    f.write(f"```\n{text}\n```\n\n")
    print(f"\nsaved {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
