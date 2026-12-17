import hmac
import re
from html import escape
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
import yaml

from src.log import setup_logging

setup_logging()   # Streamlit reruns this script on every interaction; repeated calls are safe
st.set_page_config(page_title="PhilHealth Insurance Assistant")
st.title("Philhealth Insurance Assistant")

ROOT = Path(__file__).parent
WAITING_HTML = (ROOT / "ui" / "waiting_animation.html").read_text(encoding="utf-8")

# Friendly names for the graph's nodes, in the order they usually run.
STEP_NAMES = {
    "guard": "Check question",
    "retrieve": "Search",
    "grade": "Rerank",
    "rewrite": "Reword question",
    "generate": "Write answer",
    "check_grounded": "Verify citations",
    "fallback": "Refuse",
}

# Colours follow the "Clinic White" theme in .streamlit/config.toml.
STYLE = """
<style>
.pa-steps { display:flex; flex-wrap:wrap; gap:6px; font-size:0.8rem; }
.pa-step { border:1px solid #DFE3E1; border-radius:999px; padding:1px 10px; color:#111827; background:#FFFFFF;
           font-variant-numeric:tabular-nums; }
.pa-step::before { content:""; display:inline-block; width:6px; height:6px; border-radius:50%;
                   background:#15803D; margin-right:6px; vertical-align:1px; }
.pa-step.now { border-color:#15803D; color:#5B6470; }
.pa-step.now::before { background:transparent; border:1px solid #15803D; width:4px; height:4px; }
.pa-label { font-size:0.72rem; text-transform:uppercase; letter-spacing:0.08em; color:#5B6470; margin:0.2rem 0 0.4rem; }
.pa-note { border-radius:8px; padding:10px 12px; margin:0 0 8px; font-size:0.92rem; line-height:1.45; }
.pa-ok { background:#E3F5E9; color:#14532D; }
.pa-warn { background:#FEF6CF; color:#713F12; }
.pa-src { display:block; font-weight:600; margin-bottom:2px; }
.pa-quote { font-style:italic; }
.pa-meta { color:#5B6470; font-size:0.8rem; font-variant-numeric:tabular-nums; }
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


def source_label(source: str, page: int) -> str:
    """'PC2026-0020.pdf', 9 -> 'PC 2026-0020 · Z Benefits Package for … · page 9'."""
    stem = Path(source).stem
    number = re.sub(r"^([A-Z]{2})(\d{4}-\d{4})$", r"\1 \2", stem)
    title = short_titles().get(source, "")
    return " · ".join(part for part in (number, title, f"page {page}") if part)


def steps_html(timings: dict, running: bool) -> str:
    pills = [f'<span class="pa-step">{escape(STEP_NAMES.get(node, node))} {secs:.1f} s</span>'
             for node, secs in timings.items() if node in STEP_NAMES]
    if running:
        pills.append('<span class="pa-step now">Working…</span>')
    return f'<div class="pa-steps">{"".join(pills)}</div>'


def show_answer(state: dict) -> None:
    answer = state.get("answer") or {}
    citations = answer.get("citations") or []
    text = escape(answer.get("answer", ""))

    if answer.get("found") and citations:
        st.html('<div class="pa-label">Answer</div>')
        st.write(answer.get("answer", ""))
        notes = "".join(
            f'<div class="pa-note pa-ok"><span class="pa-src">{escape(source_label(c["source"], c["page"]))}</span>'
            f'<span class="pa-quote">“{escape(c["quote"])}”</span></div>'
            for c in citations)
        st.html(notes)
    else:
        st.html(f'<div class="pa-note pa-warn"><span class="pa-src">No supported answer</span>{text}</div>')

    timings = state.get("timings") or {}
    total = sum(timings.values())
    detail = " · ".join(f"{STEP_NAMES.get(k, k).lower()} {v:.1f} s" for k, v in timings.items() if k in STEP_NAMES)
    st.html(f'<div class="pa-meta">Answered in {total:.1f} s · {escape(detail)}</div>')


if not password_ok():
    st.stop()

# Imported only after login: loading the graph, index and models happens for real users only.
from src.state_machine import app as IP_AGENT

st.html(STYLE)
query = st.text_input("What is your question?")

if query:   # don't run the agent on an empty box (every page load would call the LLM)
    waiting, progress = st.empty(), st.empty()
    with waiting.container():
        components.html(WAITING_HTML, height=175)
    state = {}
    try:
        # stream the graph so the progress pills update as each node finishes
        for state in IP_AGENT.stream({"query": query}, stream_mode="values"):
            progress.html(steps_html(state.get("timings") or {}, running=True))
    except Exception as exc:  # noqa: BLE001 - any failure is shown to the user instead of a traceback
        waiting.empty()
        progress.empty()
        st.error(f"The assistant could not answer: {exc}. Check that Ollama is running, then try again.")
        st.stop()
    waiting.empty()
    progress.empty()
    show_answer(state)
