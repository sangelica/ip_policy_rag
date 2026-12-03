"""OCR quality report: score every page's text layer and list the worst pages.

Scanned PDFs carry an OCR text layer made by the publisher; it can contain misread words
("edueation"), glued words ("providesufficienttimeforprocess"), digit mix-ups ("6o") and
stamp/signature noise ("mo <0 oQ"). This script measures those per page so you can see
where the text is unreliable before deciding how to repair it.

Run from the project root:
    python -m scripts.ocr_quality                  # report on data/raw/*.pdf, worst 20 pages
    python -m scripts.ocr_quality --top 40
    python -m scripts.ocr_quality --ocr-check 10   # also re-OCR the 10 worst pages with Tesseract
                                                   # and compare (slow: ~5-10 s per page)

Writes eval/output/<YYYY-MM-DD>/ocr_quality_<HHMM>.csv (one row per page) and prints the
worst pages. Report only: nothing in the index or the PDFs is changed.
"""
import argparse
import csv
import re
from collections import Counter
from datetime import datetime
from functools import cache
from pathlib import Path

import pymupdf

from src.config import CONFIG, PROJECT_ROOT
from src.docling_parser import is_ocr_page  # shared with ingest's scanned-PDF check

RAW_DIR = PROJECT_ROOT / CONFIG["ingest"]["raw_dir"]
SYSTEM_WORDS = Path("/usr/share/dict/words")      # macOS / most Linux distributions
MIN_WORDS = 40                                    # pages with fewer words aren't scored (cover pages, blanks)
GLUED_MIN_LEN = 12                                # only longer unknown words are tested for missing spaces
REPEAT_MIN = 3                                    # a word seen this often in the corpus is treated as real

WORD = re.compile(r"[A-Za-z]+")
DIGIT_MIXUP = re.compile(r"\b\d+[oOlI]\b|\b[oOlI]\d+\b|\(\d*[oO]\d*\)")      # "6o", "o0", "(6o)"
JUNK = re.compile(r"(?<![\w])[\^®©§¤¢£€<>|~`\\{}]+|(?<![\w])[A-Za-z]{1,2}(?=\s[<>^§®©]|\s\d?[<>])")


def load_vocabulary(all_text_words: Counter) -> set[str]:
    """Words treated as correct: the system dictionary, abbreviations from config.yaml, and
    any word that appears at least REPEAT_MIN times in the corpus. OCR errors are random and
    rarely repeat, while real jargon (drug names, Filipino words on forms, programme names)
    does, so frequency stands in for a domain dictionary."""
    vocab = set()
    if SYSTEM_WORDS.exists():
        vocab |= {w.strip().lower() for w in SYSTEM_WORDS.open(encoding="utf-8", errors="ignore")}
    for abbr, full in (CONFIG["ingest"].get("abbreviations") or {}).items():
        vocab |= {abbr.lower(), *(w.lower() for w in WORD.findall(full))}
    vocab |= {w for w, n in all_text_words.items() if n >= REPEAT_MIN}
    return vocab


def known(word: str, vocab: set[str]) -> bool:
    w = word.lower()
    return w in vocab or w.rstrip("s") in vocab or (w.endswith("es") and w[:-2] in vocab)


def splits_into_words(word: str, vocab: set[str]) -> str | None:
    """'providesufficienttime' -> 'provide sufficient time' if every piece (3+ letters,
    or a short common word) is known; None otherwise. Fewest pieces wins."""
    w = word.lower()
    short_ok = {"a", "an", "as", "at", "be", "by", "in", "is", "it", "of", "on", "or", "to", "and", "the", "for"}

    @cache
    def best(i: int):
        if i == len(w):
            return ()
        options = []
        for j in range(len(w), i, -1):
            piece = w[i:j]
            # pieces of 4+ letters only (the system word list has many obscure 3-letter words,
            # which would split almost anything), plus a few common short English words
            if (len(piece) >= 4 and piece in vocab) or piece in short_ok:
                rest = best(j)
                if rest is not None:
                    options.append((piece,) + rest)
        return min(options, key=len) if options else None

    parts = best(0)
    return " ".join(parts) if parts and len(parts) > 1 else None


# Common Filipino function words: forms in these circulars are often bilingual. An English
# dictionary marks every Filipino word as unknown, so such pages are labelled, not scored.
FILIPINO = {"ang", "ng", "mga", "sa", "na", "ay", "ko", "mo", "kung", "para", "at", "ito", "nang",
            "ako", "ka", "siya", "kami", "kayo", "sila", "hindi", "may", "wala", "po", "ninyo"}


def language(text: str) -> str:
    toks = [w.lower() for w in WORD.findall(text)]
    share = sum(t in FILIPINO for t in toks) / max(len(toks), 1)
    return "fil/en" if share >= 0.04 else "en"


def score_page(text: str, vocab: set[str]) -> dict:
    words = [w for w in WORD.findall(text) if len(w) > 2]
    unknown = [w for w in words if not known(w, vocab)]
    glued = [(w, s) for w in unknown if len(w) >= GLUED_MIN_LEN and (s := splits_into_words(w, vocab))]
    glued_words = {g for g, _ in glued}
    misread = [w for w in unknown if w not in glued_words]
    chars = max(len(text), 1)
    return {
        "words": len(words),
        "unknown_pct": round(100 * len(unknown) / max(len(words), 1), 1),
        "glued": len(glued),
        "digit_mixups": len(DIGIT_MIXUP.findall(text)),
        "junk_per_100w": round(100 * len(JUNK.findall(text)) / max(len(words), 1), 1),
        "space_pct": round(100 * text.count(" ") / chars, 1),
        "glued_examples": "; ".join(f"{w}->{s}" for w, s in glued[:3]),
        "unknown_examples": ", ".join(misread[:6]),
    }


def badness(s: dict) -> float:
    """One number to sort pages by: unknown words dominate, glued words and digit
    mix-ups weigh extra because they break search and the quote check directly."""
    return s["unknown_pct"] + 2 * s["glued"] + 3 * s["digit_mixups"] + s["junk_per_100w"]


def tesseract_agreement(page: pymupdf.Page, layer_text: str) -> float:
    """Re-OCR the page image with Tesseract and return the word overlap (0-1) between the
    existing text layer and the new OCR. Low agreement = at least one of them is wrong."""
    tp = page.get_textpage_ocr(language="eng", dpi=300, full=True)
    fresh = page.get_text("text", textpage=tp)
    a = Counter(w.lower() for w in WORD.findall(layer_text))
    b = Counter(w.lower() for w in WORD.findall(fresh))
    overlap = sum((a & b).values())
    return round(2 * overlap / max(sum(a.values()) + sum(b.values()), 1), 3)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--top", type=int, default=20, help="how many worst pages to print")
    ap.add_argument("--ocr-check", type=int, default=0, help="re-OCR this many of the worst pages and compare")
    args = ap.parse_args()

    pdfs = sorted(RAW_DIR.glob("*.pdf"))
    docs = {p.name: pymupdf.open(p) for p in pdfs}
    texts = {(name, i): page.get_text() for name, d in docs.items() for i, page in enumerate(d, 1)}
    vocab = load_vocabulary(Counter(w.lower() for t in texts.values() for w in WORD.findall(t)))

    rows = []
    for (name, i), text in texts.items():
        page = docs[name][i - 1]
        s = score_page(text, vocab)
        rows.append({"source": name, "page": i, "ocr_text": is_ocr_page(page), "language": language(text),
                     **s, "badness": round(badness(s), 1)})

    # Only English pages are ranked: Filipino words would all count as "unknown".
    scored = [r for r in rows if r["words"] >= MIN_WORDS and r["language"] == "en"]
    print(f"pages with Filipino text (listed in the CSV, not ranked): "
          f"{sum(r['language'] != 'en' for r in rows)}")
    worst = sorted(scored, key=lambda r: r["badness"], reverse=True)

    if args.ocr_check:
        for r in worst[: args.ocr_check]:
            r["tesseract_agreement"] = tesseract_agreement(docs[r["source"]][r["page"] - 1], texts[(r["source"], r["page"])])

    # per-document summary
    print(f"\n{'document':<18} {'OCR text':>8} {'pages':>6} {'unknown%':>9} {'glued':>6} {'6o':>4} {'junk/100w':>10}")
    for name in docs:
        rs = [r for r in scored if r["source"] == name]
        if not rs:
            continue
        print(f"{name:<18} {('yes' if any(r['ocr_text'] for r in rs) else 'no'):>8} {len(rs):>6} "
              f"{sum(r['unknown_pct'] for r in rs)/len(rs):>8.1f}% {sum(r['glued'] for r in rs):>6} "
              f"{sum(r['digit_mixups'] for r in rs):>4} {sum(r['junk_per_100w'] for r in rs)/len(rs):>10.1f}")

    print(f"\nworst {args.top} pages (badness = unknown% + 2*glued + 3*digit mix-ups + junk/100 words):")
    for r in worst[: args.top]:
        agree = f"  tesseract agreement {r['tesseract_agreement']}" if "tesseract_agreement" in r else ""
        print(f"  {r['source']:<17} p{r['page']:<3} badness {r['badness']:>5}  unknown {r['unknown_pct']:>4}%  "
              f"glued {r['glued']:>2}  6o {r['digit_mixups']}{agree}")
        if r["glued_examples"]:
            print(f"      glued:   {r['glued_examples']}")
        if r["unknown_examples"]:
            print(f"      unknown: {r['unknown_examples']}")

    out_dir = PROJECT_ROOT / "eval" / "output" / datetime.now().strftime("%Y-%m-%d")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"ocr_quality_{datetime.now():%H%M}.csv"
    fields = list(rows[0].keys()) + (["tesseract_agreement"] if args.ocr_check else [])
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"\nsaved {out.relative_to(PROJECT_ROOT)} ({len(rows)} pages, {len(scored)} scored)")


if __name__ == "__main__":
    main()
