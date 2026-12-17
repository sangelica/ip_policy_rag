"""Pytest set-up for the eval: command-line options and one log file per run.

Options (see `python -m pytest eval/test_run_eval.py --help`, under "custom options"):
  --eval-run R27        run label: names the log and summary files and labels LangSmith traces
                        (default: the EVAL_RUN_NAME environment variable)
  --tags hybrid,rerank  extra LangSmith tags for every question's trace

Every record (QUERY, rank, RERANK, RAW, NEIGHBOUR, dropped, refusal reached, the per-question
result) goes to the terminal and to eval/output/<YYYY-MM-DD>/run_<HHMM>[_<eval run>].log,
in the plain format scripts/format_eval_log.py reads. LOG_LEVEL overrides the default DEBUG.
"""
import logging
import os
from datetime import datetime

import pytest

from src.config import PROJECT_ROOT
from src.log import get_logger, setup_logging


def pytest_addoption(parser):
    parser.addoption("--eval-run", default=os.environ.get("EVAL_RUN_NAME", ""),
                     help="Run label, e.g. R27: names the log and summary files and labels traces")
    parser.addoption("--tags", default="",
                     help="Comma-separated LangSmith tags for every trace, e.g. hybrid,rerank")


@pytest.fixture(scope="session")
def run_info(request):
    """The run's label and tags from the command line, for file names and the invoke config."""
    tags = [t.strip() for t in request.config.getoption("--tags").split(",") if t.strip()]
    return {"eval_run": request.config.getoption("--eval-run"), "tags": tags}


@pytest.fixture(scope="session", autouse=True)
def eval_log_file(run_info):
    now = datetime.now()
    run_name = run_info["eval_run"]
    path = (PROJECT_ROOT / "eval" / "output" / now.strftime("%Y-%m-%d")
            / f"run_{now:%H%M}{'_' + run_name if run_name else ''}.log")
    setup_logging(level=os.getenv("LOG_LEVEL", "DEBUG"), fmt="plain", file=path)
    get_logger(__name__).info("log file: %s", path.relative_to(PROJECT_ROOT))
    yield path
    # Detach the handlers before pytest closes its output streams; otherwise libraries that
    # log while Python shuts down print "Logging error ... I/O operation on closed file".
    root = logging.getLogger()
    for handler in root.handlers[:]:
        root.removeHandler(handler)
        handler.close()
