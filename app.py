"""Streamlit chat page for the PhilHealth policy assistant.

Run: streamlit run app.py   (password in .streamlit/secrets.toml as APP_PASSWORD)

Layout: a chat (question bubbles, answers with numbered sources), example questions before
the first question, and a sidebar listing the indexed circulars. While the graph runs, a
status box shows the real steps as each node finishes, including which pages are being
read, then a timer and skeleton while the answer is written.
"""
import hmac
import re
from html import escape
from pathlib import Path

import streamlit as st
import yaml

from src.log import setup_logging

setup_logging()   # Streamlit reruns this script on every interaction; repeated calls are safe
st.set_page_config(page_title="PhilHealth Policy Assistant", page_icon=":material/health_and_safety:")

ROOT = Path(__file__).parent
THINKING_HTML = (ROOT / "ui" / "thinking.html").read_text(encoding="utf-8")
DEFAULT_ANSWER_S = 30   # first-question estimate for the timer; later ones use this session's average

# One answerable question per circular, from eval/golden_set_v2.jsonl
EXAMPLES = [
    "What is the 2025 premium rate for direct contributors?",
    "What is covered by the kidney transplant package?",
    "Are delivery fees covered under PhilHealth GAMOT?",
    "Does the monthly basic salary include overtime pay?",
]

# Friendly names for the graph's nodes, for the optional timings line.
STEP_NAMES = {
    "guard": "check", "retrieve": "search", "grade": "rerank", "rewrite": "reword",
    "generate": "write", "check_grounded": "verify", "fallback": "refuse",
}

# Chat avatars: green cross for the assistant, gold person for the user. Image files, because
# Streamlit's built-in icons can't take the theme's exact colours.
AVATARS = {"user": str(ROOT / "ui" / "avatar_user.svg"),
           "assistant": str(ROOT / "ui" / "avatar_assistant.svg")}

# Colours: deep green #00843D (also primaryColor in .streamlit/config.toml) and gold #F2C230,
# the same as the waiting panel in ui/thinking.html.
STYLE = """
<style>
/* a thin gold line under the page title; relies on Streamlit's stHeading test id, so a
   Streamlit update can drop it (the title itself is unaffected) */
[data-testid="stHeading"] h1 { width:fit-content; border-bottom:3px solid #F2C230; padding-bottom:4px; }
.pa-label { font-size:0.72rem; text-transform:uppercase; letter-spacing:0.08em; color:#5B6470;
            margin:0.6rem 0 0.2rem; }
/* a supported answer: faint green box with a green bar (the refusal note uses gold).
   Targets the st.container keys "pa-answer-<n>" set in render_answer. */
div[class*="st-key-pa-answer-"] { background:#E8F5EC; border-left:3px solid #00843D; border-radius:6px;
                                  padding:10px 14px; }
.pa-quote { border-left:3px solid #00843D; padding:2px 0 2px 12px; font-style:italic; color:#111827;
            line-height:1.5; }
.pa-refusal { background:#FFF8E1; border-left:3px solid #F2C230; border-radius:6px;
              padding:10px 14px; line-height:1.5; color:#111827; }
.pa-refusal b { display:block; margin-bottom:2px; }
.pa-hint { color:#5B6470; font-size:0.88rem; margin-top:6px; }
.pa-meta { color:#5B6470; font-size:0.8rem; font-variant-numeric:tabular-nums; margin-top:6px; }
</style>
"""


def password_ok() -> bool:
    """Password screen for shared demos. The password lives in .streamlit/secrets.toml
    (git-ignored) as APP_PASSWORD. Without it the app stays locked."""
    if st.session_state.get("authenticated"):
        return True
    expected = st.secrets.get("APP_PASSWORD", "")
    if not expected:
        st.error("No APP_PASSWORD set in .streamlit/secrets.toml.")
        return False
    entered = st.text_input("Password", type="password")
    if entered and hmac.compare_digest(entered, expected):
        st.session_state["authenticated"] = True
        st.rerun()
    elif entered:
        st.error("Wrong password.")
    return False


@st.cache_data
def short_titles() -> dict:
    """File name -> short title, from the document registry."""
    path = ROOT / "data" / "registry.yaml"
    if not path.exists():
        return {}
    registry = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {name: (entry or {}).get("short_title", "") for name, entry in registry.items()}


@st.cache_data(show_spinner=False)
def indexed_sources() -> list[str]:
    """File names of the circulars in the index (not the registry: it lists unindexed ones too)."""
    from src.vector_store import get_vector_store
    metadatas = get_vector_store().get(include=["metadatas"])["metadatas"]
    return sorted({m["source"] for m in metadatas})


def doc_number(source: str) -> str:
    """'PC2026-0020.pdf' -> 'PC 2026-0020'."""
    return re.sub(r"^([A-Z]{2})(\d{4}-\d{4})$", r"\1 \2", Path(source).stem)


def source_label(source: str, page: int) -> str:
    """'PC2026-0020.pdf', 9 -> 'PC 2026-0020 · Z Benefits Package for … · page 9'."""
    title = short_titles().get(source, "")
    return " · ".join(part for part in (doc_number(source), title, f"page {page}") if part)


def pages_read(chunks) -> list[str]:
    """Chunks -> one line per circular: 'PC 2026-0019 · pages 5, 6, 20'."""
    pages = {}
    for c in chunks:
        pages.setdefault(c.metadata["source"], set()).add(c.metadata["page"])
    lines = []
    for source, nums in pages.items():
        word = "page" if len(nums) == 1 else "pages"
        lines.append(f"{doc_number(source)} · {word} {', '.join(str(n) for n in sorted(nums))}")
    return lines


def usual_answer_s() -> int:
    """Average 'write' time of this session's answers, for the timer's 'usually about' hint."""
    times = [m["timings"]["generate"] for m in st.session_state.messages
             if m["role"] == "assistant" and "generate" in m.get("timings", {})]
    return round(sum(times) / len(times)) if times else DEFAULT_ANSWER_S


def render_answer(answer: dict, timings: dict, n: int) -> None:
    """The answer text with numbered, expandable sources; or a refusal note.
    n = the message's position in the chat, so each answer box gets its own container key."""
    citations = answer.get("citations") or []
    if answer.get("found") and citations:
        with st.container(key=f"pa-answer-{n}"):   # styled by the st-key-pa-answer- rule in STYLE
            st.markdown(answer.get("answer", "").replace("$", r"\$"))   # $ would start LaTeX
        st.html('<div class="pa-label">Sources</div>')
        for i, c in enumerate(citations, start=1):
            with st.expander(f"[{i}]  {source_label(c['source'], c['page'])}"):
                st.html(f'<div class="pa-quote">“{escape(c["quote"])}”</div>')
    else:
        st.html('<div class="pa-refusal"><b>Not found in the indexed circulars</b>'
                f'{escape(answer.get("answer", ""))}'
                '<div class="pa-hint">The assistant only answers when a circular supports it. '
                'Try rewording, or ask about premiums, Z Benefits, GAMOT or collecting agents.'
                '</div></div>')

    if st.session_state.get("show_timings") and timings:
        detail = " · ".join(f"{STEP_NAMES.get(k, k)} {v:.1f} s" for k, v in timings.items()
                            if k in STEP_NAMES)
        st.html(f'<div class="pa-meta">{sum(timings.values()):.1f} s · {escape(detail)}</div>')


def run_question(question: str) -> dict | None:
    """Run the graph, showing each step as it finishes. Returns the message to keep in history."""
    status = st.status("Searching the circulars…", expanded=True)
    thinking = st.empty()                    # timer + skeleton while the answer is written
    answer, timings, chunks, searches = {}, {}, [], 0
    try:
        # "updates" yields {node: what it returned} as each node finishes
        for event in IP_AGENT.stream({"query": question}, stream_mode="updates"):
            for node, delta in event.items():
                delta = delta or {}
                thinking.empty()
                for k, v in (delta.get("timings") or {}).items():
                    timings[k] = timings.get(k, 0) + v   # a node can run twice (rewrite loop)
                chunks = delta.get("chunks", chunks)

                if node == "retrieve":
                    searches += 1
                    status.write("✓ Searched the circulars" if searches == 1 else "✓ Searched again")
                elif node == "grade":
                    status.write(f"✓ Picked {len(chunks)} passages to read")
                    status.caption("  \n".join(pages_read(chunks)))
                    status.update(label="Writing the answer…")
                    with thinking:   # our own HTML file, never user or LLM text (see st.iframe docs)
                        st.iframe(THINKING_HTML.replace("{{EXPECT}}", str(usual_answer_s())),
                                  height=100)
                elif node == "rewrite":
                    status.write(f"↻ Reworded the question: “{delta.get('rewritten_query', '')}”")
                    status.update(label="Searching again…")
                elif node == "generate":
                    answer = delta.get("answer", answer)
                    step_s = (delta.get("timings") or {}).get("generate", 0)   # this run, not the total
                    status.write(f"✓ Wrote the answer ({step_s:.0f} s)")
                    status.update(label="Checking the quotes…")
                elif node == "check_grounded":
                    status.write("✓ Checked every quote against its circular")
                elif node == "fallback":
                    answer = delta.get("answer", answer)
    except Exception as exc:  # noqa: BLE001 - any failure is shown to the user instead of a traceback
        thinking.empty()
        status.update(label="Something went wrong", state="error", expanded=False)
        st.error(f"The assistant could not answer: {exc}. Check that Ollama is running, then try again.")
        return None

    thinking.empty()
    total = sum(timings.values())
    supported = answer.get("found") and answer.get("citations")
    status.update(label=f"Answered in {total:.0f} s" if supported else f"No supported answer · {total:.0f} s",
                  state="complete", expanded=False)
    render_answer(answer, timings, n=len(st.session_state.messages))   # the slot this reply will take
    return {"role": "assistant", "answer": answer, "timings": timings}


def ask(question: str) -> None:
    """Example-question button callback: ask it on the next run."""
    st.session_state.pending = question


# ---------------------------------------------------------------- page
# st.markdown, not st.html: in Streamlit 1.67 a style-only st.html never reaches the page
# (checked in headless Chrome), so none of these rules applied.
st.markdown(STYLE, unsafe_allow_html=True)
st.title("PhilHealth Policy Assistant")
st.caption("Answers from official PhilHealth circulars, with the exact quote and page for every "
           "answer. If the circulars don't say, it tells you instead of guessing.")

if not password_ok():
    st.stop()

# Imported only after login: loading the graph, index and models happens for real users only.
from src.state_machine import app as IP_AGENT

st.session_state.setdefault("messages", [])

with st.sidebar:
    st.subheader("Circulars searched")
    titles = short_titles()
    for source in indexed_sources():
        st.markdown(f"**{doc_number(source)}**  \n{titles.get(source, '')}")
    st.divider()
    st.subheader("How it works")
    st.caption("Finds the most relevant passages, writes an answer from them only, then checks "
               "that every quote really appears in the circular. Unsupported quotes are removed; "
               "with none left, it declines to answer.")
    st.divider()
    st.toggle("Show timings", key="show_timings")
    clear_slot = st.empty()  # filled at the end, once messages are up to date

question = st.chat_input("Ask about premiums, Z Benefits, GAMOT…") or st.session_state.pop("pending", None)

for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"], avatar=AVATARS[msg["role"]]):
        if msg["role"] == "user":
            st.markdown(msg["text"])
        else:
            render_answer(msg["answer"], msg["timings"], n=i)

if not st.session_state.messages and not question:
    st.markdown("**Try a question**")
    left, right = st.columns(2)
    for i, example in enumerate(EXAMPLES):
        (left if i % 2 == 0 else right).button(example, on_click=ask, args=(example,),
                                               key=f"example_{i}")

if question:
    st.session_state.messages.append({"role": "user", "text": question})
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(question)
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        reply = run_question(question)
    if reply:
        st.session_state.messages.append(reply)

# Drawn last so it sees the message just added (enabled right after the first answer).
if clear_slot.button("Clear conversation", disabled=not st.session_state.messages):
    st.session_state.messages = []
    st.rerun()
