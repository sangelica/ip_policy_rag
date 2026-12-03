"""Compare table extraction methods on the rate and fee tables behind failing questions.

The score is row integrity: a row passes when all of its key cells come out on the same
table row (e.g. "Z030A" + "Standard Risk" + "660,000"). A method that finds the numbers but
puts them on different rows fails, because the model would then pair the wrong price
with the wrong item.

Methods:
  get_text         current ingest: PyMuPDF text layer, line by line (no table structure)
  find_tables      PyMuPDF page.find_tables() on the text layer
  pymupdf4llm      pymupdf4llm.to_markdown(), markdown table rows
  docling          docling table model, cells from the existing text layer
  docling_vision   docling table model, cells from forced macOS Vision OCR
  docling_tess     docling table model, cells from forced Tesseract OCR

Run from the project root:
    python -m scripts.compare_tables
Writes eval/output/<YYYY-MM-DD>/table_compare_<HHMM>.md with every method's rows per page.
Test only: ingest and the index are not changed.
"""
import re
import time
from datetime import datetime

import pymupdf

from scripts.ocr_quality import RAW_DIR
from src.config import PROJECT_ROOT
from src.docling_parser import row_sentence

# page -> rows to check; each row = cells that must appear together on one row
CHECKS = {
    ("PC2026-0019.pdf", 7): [["Z025A1", "993,000"]],
    ("PC2026-0020.pdf", 9): [["Z030A", "Standard Risk", "660,000"], ["Z030B1", "960,000"],
                             ["Z031A", "498,000"], ["Z031B", "614,000"]],
    ("PC2026-0022.pdf", 38): [["249", "Mebendazole", "127.00"], ["256", "Metformin", "film-coated", "4.75"],
                              ["257", "Metformin", "4.75"], ["258", "Metformin", "850", "5.25"],
                              ["262", "Metoclopramide", "4.25"]],
}


def squash(s: str) -> str:
    """Lowercase, drop spaces, and read "P4-75" as "P4.75": the source's own misread should
    not count against any method, and split words ("disc harge") are not the point here."""
    s = re.sub(r"\s+", "", s.lower())
    return re.sub(r"(?<=\d)-(?=\d{2}(?!\d))", ".", s)


# ---------------------------------------------------------------- methods: (file, page) -> rows
def get_text_rows(file, page):
    with pymupdf.open(RAW_DIR / file) as d:
        return [line for line in d[page - 1].get_text().splitlines() if line.strip()]


def find_tables_rows(file, page):
    with pymupdf.open(RAW_DIR / file) as d:
        tabs = d[page - 1].find_tables().tables
        return [" | ".join((c or "").replace("\n", " ") for c in r) for t in tabs for r in t.extract()]


def pymupdf4llm_rows(file, page):
    import pymupdf4llm
    with pymupdf.open(RAW_DIR / file) as d:
        md = pymupdf4llm.to_markdown(d, pages=[page - 1], show_progress=False)
    return [line for line in md.splitlines() if line.startswith("|") and not set(line) <= set("|-: ")]


def docling_converter(ocr: str | None):
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        OcrMacOptions,
        PdfPipelineOptions,
        TesseractCliOcrOptions,
    )
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions(do_table_structure=True, do_ocr=ocr is not None)
    if ocr == "vision":
        opts.ocr_options = OcrMacOptions(force_full_page_ocr=True, lang=["en-US"])
    elif ocr == "tesseract":
        opts.ocr_options = TesseractCliOcrOptions(force_full_page_ocr=True, lang=["eng"])
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})


def docling_rows(conv):
    def rows(file, page):
        doc = conv.convert(RAW_DIR / file, page_range=(page, page)).document
        out = []
        for tbl in doc.tables:
            df = tbl.export_to_dataframe(doc=doc)
            out += [" | ".join(map(str, df.columns))]                      # header row
            out += [row_sentence([""] * len(df.columns), v).replace("; ", " | ")
                    for v in df.itertuples(index=False)]
        return out
    return rows


def main() -> None:
    methods = {
        "get_text": get_text_rows,
        "find_tables": find_tables_rows,
        "pymupdf4llm": pymupdf4llm_rows,
        "docling": docling_rows(docling_converter(None)),
        "docling_vision": docling_rows(docling_converter("vision")),
        "docling_tess": docling_rows(docling_converter("tesseract")),
    }

    report, totals = [], {m: [0, 0.0] for m in methods}   # method -> [rows passed, secs]
    n_checks = sum(len(c) for c in CHECKS.values())
    for (file, page), checks in CHECKS.items():
        print(f"\n{file} p{page}")
        report.append(f"## {file} p{page}\n")
        for name, fn in methods.items():
            t0 = time.perf_counter()
            rows = fn(file, page)
            secs = time.perf_counter() - t0
            sq = [squash(r) for r in rows]
            passed = [c for c in checks if any(all(squash(cell) in r for cell in c) for r in sq)]
            totals[name][0] += len(passed)
            totals[name][1] += secs
            missed = [c[0] for c in checks if c not in passed]
            print(f"  {name:<15} {secs:>5.1f}s  rows {len(passed)}/{len(checks)}"
                  + (f"   missed {missed}" if missed else ""))
            hits = [r for r in rows if any(squash(c[0]) in squash(r) for c in checks)]
            report.append(f"### {name}: {len(passed)}/{len(checks)} rows ({secs:.1f}s)\n\n```\n"
                          + "\n".join(hits or ["(no row containing a key cell)"]) + "\n```\n")

    print(f"\nTOTAL row integrity ({n_checks} rows)")
    for name, (ok, secs) in sorted(totals.items(), key=lambda kv: -kv[1][0]):
        print(f"  {name:<15} {ok:>2}/{n_checks}   {secs:>5.1f}s")

    out_dir = PROJECT_ROOT / "eval" / "output" / datetime.now().strftime("%Y-%m-%d")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"table_compare_{datetime.now():%H%M}.md"
    out.write_text("# Table extraction comparison\n\n" + "\n".join(report), encoding="utf-8")
    print(f"\nsaved {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
