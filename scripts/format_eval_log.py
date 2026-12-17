"""Readable report from an eval run: the raw pytest -s log + its summary JSON -> one markdown file.

The raw log prints every retrieved Document in full (thousands of lines). This keeps, per
question: the search rankings (chunk ids only), reranker scores, the model's raw quote,
dropped quotes with their DROP REASON, the final answer and citations, pass/fail and timings.
Chunks on an expected page are marked with *.

    python -m scripts.format_eval_log r21.txt eval/output/2026-11-30/summary_1439_R21_hybrid.json

Writes <log name>_readable.md next to the summary JSON. Report only.
"""
import argparse
import json
import re
from pathlib import Path

from src.config import PROJECT_ROOT

RANK = re.compile(r"^rank\s+(\d+)\s+(\S+)")
RERANK = re.compile(r"^RERANK ([\d.]+) (\S+)")
NEIGHBOUR = re.compile(r"^NEIGHBOUR (\S+) \+ (\S+)")


def short(chunk_id: str) -> str:
    """'PC2026-0002-p3-c0' -> '0002 p3-c0'."""
    stem, rest = chunk_id.rsplit("-p", 1)
    return f"{stem.split('-')[-1]} p{rest}"


def page_of(chunk_id: str) -> tuple[str, int]:
    stem, rest = chunk_id.rsplit("-p", 1)
    return stem + ".pdf", int(rest.split("-")[0])


def mark(chunk_id: str, expected: set) -> str:
    return short(chunk_id) + ("*" if page_of(chunk_id) in expected else "")


def split_questions(lines: list[str]) -> list[list[str]]:
    """One block of log lines per question. A question ends at its final state dict
    line ("{'query': ..."), which the test prints once per question."""
    blocks, current = [], []
    for line in lines:
        if line.startswith("{'query':"):
            blocks.append(current)
            current = []
        else:
            current.append(line)
    return blocks


def parse_block(block: list[str]) -> dict:
    """Search attempts (vector ranks, bm25 ranks, rerank top-k), raw quotes, drops."""
    attempts, groups, rerank, stitched = [], [], [], []
    raw, dropped, reasons, fallback = [], [], [], False
    for line in block:
        if m := RANK.match(line):
            if m.group(1) == "1":
                groups.append([])
            groups[-1].append(m.group(2))
        elif m := RERANK.match(line):
            rerank.append((m.group(2), float(m.group(1))))
        elif m := NEIGHBOUR.match(line):
            stitched.append((m.group(1), m.group(2)))
        elif line.startswith("RAW ") and not line.startswith("RAW ANSWER"):   # citations line only
            # one attempt is complete when the model has answered
            attempts.append({"vector": groups[0] if groups else [], "bm25": groups[1] if len(groups) > 1 else [],
                             "rerank": rerank, "stitched": stitched})
            groups, rerank, stitched = [], [], []
            raw.append(line[4:].strip())
        elif line.startswith("dropped "):
            dropped.append(line[8:].strip())
        elif line.startswith("DROP REASON "):
            reasons.append(line[12:].strip())
        elif line.startswith("refusal reached"):
            fallback = True
    return {"attempts": attempts, "raw": raw, "dropped": dropped, "reasons": reasons, "fallback": fallback}


def quotes_of(raw: str) -> list[str]:
    """The quote strings from a printed citations list."""
    return [m.group(2) for m in re.finditer(r"'quote': (['\"])(.*?)\1[,}]", raw)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("summary")
    args = ap.parse_args()

    summary = json.loads(Path(args.summary).read_text())
    s, rows = summary["summary"], summary["rows"]
    golden = [json.loads(line) for line in (PROJECT_ROOT / "eval" / s["golden_set"]).read_text().splitlines()
              if line.strip()]
    blocks = split_questions(Path(args.log).read_text().splitlines())
    if len(blocks) != len(rows):
        raise SystemExit(f"log has {len(blocks)} questions, summary has {len(rows)}: wrong pair of files?")

    header = ("| passed | pass rate | hit@k | rank-1 | MRR | refusal acc. | false refusals | rewrites "
              "| fallbacks | avg time | avg generate |")
    values = (f"| {s['passed']}/{s['questions']} | {s['pass_rate']:.3f} | {s['hit_at_k']:.3f} "
              f"| {s['rank1_rate']:.3f} | {s['mrr_at_k']:.3f} | {s['refusal_accuracy']:.3f} "
              f"| {s['false_refusals']} | {s['rewrites']} | {s['fallbacks']} | {s['avg_total_s']:.1f}s "
              f"| {s['avg_generate_s']:.1f}s |")
    legend = ("Chunk ids are shortened (`0002 p3-c0` = PC2026-0002 page 3 chunk 0). "
              "`*` = chunk on an expected page.")
    out = [f"# Eval run {Path(args.log).stem} ({s['run_at']})", "",
           f"Settings: `{s['settings']}`  ", f"Golden set: {s['golden_set']}", "",
           header, "|---|---|---|---|---|---|---|---|---|---|---|", values, "",
           f"**Failed:** {', '.join(s['failed_questions']) or 'none'}", "",
           legend, "", "## Index", ""]

    out += [f"- [{'PASS' if r['passed'] else '**FAIL**'} Q{r['id']}](#q{r['id']}) {r['q']}" for r in rows]
    out.append("")

    for r, block in zip(rows, blocks):
        g = golden[r["id"]]          # by question number, so partial runs (-k) line up too
        p = parse_block(block)
        expected = {(g["expected_source"], pg) for pg in g.get("expected_pages") or []}
        t = r["timings"]
        out += [f'<a id="q{r["id"]}"></a>', "",
                f"## Q{r['id']} {'PASS' if r['passed'] else 'FAIL'}: {r['q']}", ""]
        if g["answerable"]:
            pages = ", ".join(str(pg) for pg in g["expected_pages"])
            out.append(f"- **Expected:** {g['answer']} ({g['expected_source']} p{pages})")
        else:
            out.append("- **Expected:** refusal (unanswerable)")
        for i, a in enumerate(p["attempts"]):
            label = "Search" if i == 0 else f"Search after rewrite (\"{r['rewritten_query']}\")"
            out += [f"- **{label}**",
                    f"  - vector: {', '.join(mark(c, expected) for c in a['vector'])}",
                    f"  - bm25:   {', '.join(mark(c, expected) for c in a['bm25'])}"]
            if a["rerank"]:
                out.append(f"  - rerank → LLM: {', '.join(f'{mark(c, expected)} {sc:.3f}' for c, sc in a['rerank'])}")
            if a["stitched"]:
                pairs = ", ".join(f"{mark(c, expected)} + {short(n).split()[-1]}" for c, n in a["stitched"])
                out.append(f"  - stitched: {pairs}")
        if not any(a["rerank"] for a in p["attempts"]):
            out.append(f"- **To LLM:** {', '.join(mark(c, expected) for c in r['chunks'])}")
        for raw in p["raw"]:
            qs = quotes_of(raw)
            out.append("- **Model quoted:** " + (" / ".join(f'"{q}"' for q in qs) if qs else "nothing"))
        for d, why in zip(p["dropped"], p["reasons"]):
            qs = quotes_of(d)
            out.append(f"- **Dropped:** \"{qs[0] if qs else d}\"  \n  reason: `{why}`")
        if p["fallback"]:
            out.append("- **Fallback:** all quotes dropped, refusal returned")
        out += [f"- **Answer:** {r['answer']}",
                f"- **Cited:** {', '.join(r['cited']) or 'none'}  (found={r['found']})"]
        if r["error"]:
            out.append(f"- **Error:** `{r['error']}`")
        timing = (f"- **Time:** {r['total_s']:.1f}s (generate {t.get('generate', 0):.1f}s, "
                  f"rerank {t.get('grade', 0):.1f}s, rewrite {t.get('rewrite', 0):.1f}s)")
        out += [timing, ""]

    dest = Path(args.summary).parent / f"{Path(args.log).stem}_readable.md"
    dest.write_text("\n".join(out))
    print(f"saved {dest}")


if __name__ == "__main__":
    main()
