"""Text-loss report: how much of each scanned page is missing or damaged in the index.

The hybrid parser builds prose from a fresh OCR (macOS Vision, through docling) and tables
from the PDF's own text layer. Two kinds of loss were found in eval failures:

  edge cut      Vision drops a letter at the start or end of a line: "beyond" -> "beyon",
                "sixty" -> "ixty" (R19/R20 Q5).
  missing line  a line is read by OCR but docling leaves it out of the page text, e.g. a
                short wrapped line like "compliance;" (R19/R20 Q6).

Reference: the PDF's text layer, line by line. It has its own errors (glued words, "6o"),
so the comparison ignores spaces and only counts a word as lost if it is a dictionary word
or a number: OCR garbage in the reference is never counted against the index.
Target: the chunks for that page in the Chroma index (what retrieval and the LLM see).

Run from the project root, after ingest:
    python -m scripts.ocr_loss_check                 # summary per document + worst pages
    python -m scripts.ocr_loss_check --samples 15    # print more example lines per kind

Writes eval/output/<YYYY-MM-DD>/ocr_loss_<HHMM>.csv (one row per page). Report only.
"""
import argparse
import csv
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import pymupdf

from src.config import CONFIG, PROJECT_ROOT
from src.vector_store import get_vector_store

RAW_DIR = PROJECT_ROOT / CONFIG["ingest"]["raw_dir"]
SYSTEM_WORDS = Path("/usr/share/dict/words")
MIN_LAYER_CHARS = 50     # pages with less text-layer text have no reference (ingest uses the same cut-off)
MARGIN = 0.06            # top/bottom share of the page: running headers, footers, page numbers
MIN_TOKENS = 3           # a reference line needs this many checkable words to be scored
MISSING_SHARE = 0.5      # a line with fewer than this share of its words in the index is "missing"

TOKEN = re.compile(r"[A-Za-z0-9]+")
# Page furniture docling leaves out on purpose: footers, letterhead, address block.
FURNITURE = re.compile(r"^\s*page\s+\d+\s+of\s+\d+|republic of the philippines|philippine health insurance"
                       r"|citystate|shaw boulevard|philhealth\.gov|\(02\)|8441", re.IGNORECASE)


def norm(text: str) -> str:
    """Lowercase, OCR 'o' next to a digit -> '0' ("6o" -> "60"), letters and digits only.
    Removing spaces makes glued words ("PhilHealthpremiumsonly") match their spaced form."""
    text = re.sub(r"(?<=\d)[oO]|[oO](?=\d)", "0", text.lower())
    return re.sub(r"[^a-z0-9]", "", text)


def load_words() -> set[str]:
    return {w.strip().lower() for w in SYSTEM_WORDS.read_text().splitlines() if w.strip()}


def checkable(tok: str, words: set[str]) -> bool:
    """Only words we trust in the reference: dictionary words (3+ letters) and numbers."""
    return tok.isdigit() or (len(tok) >= 3 and tok in words)


def indexed_pages(source: str) -> tuple[dict[int, str], dict[int, str]]:
    """page -> normalized text of all its chunks (chunk header line removed), and
    page -> doc_part ("main" / "annex")."""
    got = get_vector_store()._collection.get(where={"source": source}, include=["documents", "metadatas"])
    pages, parts = defaultdict(list), {}
    for doc, meta in zip(got["documents"], got["metadatas"]):
        body = doc.split("\n", 1)[1] if "\n" in doc else doc
        pages[meta["page"]].append(norm(body))
        parts[meta["page"]] = meta.get("doc_part", "main")
    return {p: "|".join(chunks) for p, chunks in pages.items()}, parts


LINE_TOLERANCE = 4.0     # points: words whose vertical centres are this close share a visual line


def layer_lines(page: pymupdf.Page) -> list[str]:
    """Visual lines of the text layer, top to bottom, margins and furniture skipped.

    Built from words grouped by vertical position, not from PyMuPDF's own lines: in these
    OCR text layers one printed line is often stored as several one-word "lines"."""
    h = page.rect.height
    words = [w for w in page.get_text("words")
             if h * MARGIN <= (w[1] + w[3]) / 2 <= h * (1 - MARGIN)]
    words.sort(key=lambda w: ((w[1] + w[3]) / 2, w[0]))
    rows, current, centre = [], [], None
    for w in words:
        c = (w[1] + w[3]) / 2
        if current and abs(c - centre) > LINE_TOLERANCE:
            rows.append(current)
            current = []
        current.append(w)
        centre = c if len(current) == 1 else centre
    if current:
        rows.append(current)
    out = []
    for row in rows:
        text = " ".join(w[4] for w in sorted(row, key=lambda w: w[0]))
        if not FURNITURE.search(text):
            out.append(text)
    return out


def tokens(line: str) -> list[str]:
    return [t for t in (norm(t) for t in TOKEN.findall(line)) if t]


def short_line_present(line: str, prev: str, nxt: str, target: str) -> bool:
    """A line of 1-2 words ("compliance;") can't be checked word by word: the word usually
    appears elsewhere on the page. Check it joined to its neighbours' nearest two words
    instead: found if either join is in the index."""
    toks, before, after = tokens(line), tokens(prev)[-2:], tokens(nxt)[:2]
    return ((bool(before) and "".join(before + toks) in target)
            or (bool(after) and "".join(toks + after) in target))


def check_line(line: str, target: str, words: set[str]):
    """-> (n_checkable, n_present, edge_cuts, lost_words) for one reference line."""
    toks = tokens(line)
    check = [(i, t) for i, t in enumerate(toks) if checkable(t, words)]
    present, edge, lost = 0, [], []
    for i, t in check:
        if t in target:
            present += 1
            continue
        lost.append(t)
        # edge cut: first/last word of the line found with its outer letter missing,
        # next to its neighbour ("ixty"+"60", "delayed"+"beyon")
        if len(t) >= 4 and i == 0 and len(toks) > 1 and t[1:] + toks[1] in target:
            edge.append(f"{t}->{t[1:]}")
        elif len(t) >= 4 and i == len(toks) - 1 and len(toks) > 1 and toks[i - 1] + t[:-1] in target:
            edge.append(f"{t}->{t[:-1]}")
    return len(check), present, edge, lost


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", type=int, default=6, help="example lines to print per kind")
    args = ap.parse_args()

    words = load_words()
    store = get_vector_store()._collection
    sources = sorted({m["source"] for m in store.get(include=["metadatas"])["metadatas"]
                      if m.get("parser") == "hybrid"})

    rows, samples = [], defaultdict(list)   # samples: kind -> example lines
    for source in sources:
        target_by_page, part_by_page = indexed_pages(source)
        with pymupdf.open(RAW_DIR / source) as pdf:
            for pno, page in enumerate(pdf, start=1):
                if len(page.get_text().strip()) < MIN_LAYER_CHARS:
                    continue   # no text layer to compare against
                target, part = target_by_page.get(pno, ""), part_by_page.get(pno, "main")
                stats = {"source": source, "page": pno, "part": part, "lines": 0, "missing_lines": 0,
                         "short_lines": 0, "short_missing": 0, "damaged_lines": 0, "edge_cuts": 0,
                         "lines_with_edge_cut": 0, "words": 0, "words_lost": 0}
                lines = layer_lines(page)
                for k, line in enumerate(lines):
                    where = f"{source} p{pno} [{part}]"
                    n, present, edge, lost = check_line(line, target, words)
                    if 0 < n < MIN_TOKENS:   # short line: checked in context, counted separately
                        stats["short_lines"] += 1
                        prev = lines[k - 1] if k else ""
                        nxt = lines[k + 1] if k + 1 < len(lines) else ""
                        if not short_line_present(line, prev, nxt, target):
                            stats["short_missing"] += 1
                            samples[f"short-missing:{part}"].append(f"{where}: {line[:60]!r}  after {prev[-50:]!r}")
                        continue
                    if n < MIN_TOKENS:
                        continue
                    stats["lines"] += 1
                    stats["words"] += n
                    stats["words_lost"] += n - present
                    if present / n < MISSING_SHARE:
                        stats["missing_lines"] += 1
                        samples[f"missing:{part}"].append(f"{where}: {line[:110]}")
                    elif lost:
                        stats["damaged_lines"] += 1
                    if edge:
                        stats["edge_cuts"] += len(edge)
                        stats["lines_with_edge_cut"] += 1
                        samples[f"edge-cut:{part}"].append(f"{where}: {', '.join(edge)}  | {line[:80]}")
                rows.append(stats)

    # ---- report
    def pct(a, b):
        return f"{100 * a / b:5.1f}%" if b else "   - "

    keys = ("lines", "missing_lines", "damaged_lines", "lines_with_edge_cut", "edge_cuts",
            "short_lines", "short_missing", "words", "words_lost")

    def summary_line(label, rs):
        s = {k: sum(r[k] for r in rs) for k in keys}
        print(f"{label:24} {len(rs):5} {s['lines']:6} {s['missing_lines']:5} {pct(s['missing_lines'], s['lines'])} "
              f"{s['lines_with_edge_cut']:5} {pct(s['lines_with_edge_cut'], s['lines'])} "
              f"{s['damaged_lines']:5} {pct(s['damaged_lines'], s['lines'])} "
              f"{s['short_missing']:4}/{s['short_lines']:<4} {pct(s['short_missing'], s['short_lines'])} "
              f"{pct(s['words_lost'], s['words'])}")

    print(f"\n{'document [part]':24} {'pages':>5} {'lines':>6} {'missing lines':>14} {'edge-cut lines':>14} "
          f"{'other damage':>14} {'short lines lost':>21} {'words lost':>10}")
    for source in sources:
        for part in ("main", "annex"):
            rs = [r for r in rows if r["source"] == source and r["part"] == part]
            if rs:
                summary_line(f"{source.removesuffix('.pdf')} [{part}]", rs)
    print("-" * 120)
    for part in ("main", "annex"):
        summary_line(f"ALL [{part}]", [r for r in rows if r["part"] == part])
    summary_line("ALL", rows)

    worst = sorted(rows, key=lambda r: r["missing_lines"] + r["lines_with_edge_cut"] + r["short_missing"],
                   reverse=True)[:10]
    print("\nworst pages (missing + edge-cut + short lost):")
    for r in worst:
        print(f"  {r['source']} p{r['page']:<3} [{r['part']:5}] lines={r['lines']:<3} missing={r['missing_lines']:<3} "
              f"edge-cut={r['lines_with_edge_cut']:<3} short-lost={r['short_missing']:<3} damaged={r['damaged_lines']}")

    for kind in sorted(samples):
        print(f"\n{kind} examples ({len(samples[kind])}):")
        for s in samples[kind][:args.samples]:
            print("  ", s)

    out_dir = PROJECT_ROOT / "eval" / "output" / datetime.now().strftime("%Y-%m-%d")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"ocr_loss_{datetime.now():%H%M}.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nsaved {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
