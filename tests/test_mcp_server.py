"""Tests for the MCP server (src/mcp_server.py). Retrieval, the graph and Chroma are faked,
so no Ollama or index is needed. verify_quote runs the real citation check (no LLM in it).

1. Unit tests: call each tool as plain Python.
2. Protocol tests: an in-process MCP client lists and calls the tools.

Run: python -m pytest tests/test_mcp_server.py -v -s
"""
import json

import pytest
from langchain_core.documents import Document
from mcp import Client

import src.mcp_server as server

RATE_TEXT = "The premium rate for CY 2025 shall be five percent (5%) of the monthly basic salary."


def fake_find_chunks(query):
    return [Document(page_content="Premium rate is 5%.",
                     metadata={"source": "PC2024-0001.pdf", "page": 2})]


def fake_load_chunks(where=None):
    return [Document(id="PA2025-0002-p2-c0", page_content=RATE_TEXT,
                     metadata={"source": "PA2025-0002.pdf", "page": 2})]


class FakeApp:
    """Stands in for the compiled LangGraph app."""
    def invoke(self, state):
        return {"query": state["query"],
                "answer": {"answer": "5% of the monthly basic salary.", "found": True,
                           "citations": [{"source": "PA2025-0002.pdf", "page": 2,
                                          "quote": RATE_TEXT}]}}


class FakeStore:
    """Stands in for Chroma: .get() returns metadata for three chunks of two circulars."""
    def get(self, include=None):
        return {"metadatas": [
            {"source": "PA2025-0002.pdf", "page": 1, "ocr": False, "circular_type": "PA",
             "circular_year": 2025, "title": "Premium Contribution for All Direct Contributors"},
            {"source": "PA2025-0002.pdf", "page": 2, "ocr": True, "circular_type": "PA",
             "circular_year": 2025, "title": "Premium Contribution for All Direct Contributors"},
            {"source": "PC2026-0019.pdf", "page": 1, "ocr": False, "circular_type": "PC",
             "circular_year": 2026, "title": "Konsulta Package"},
        ]}


@pytest.fixture
def fake_retriever(monkeypatch):
    monkeypatch.setattr(server, "find_chunks", fake_find_chunks)


@pytest.fixture
def fakes(monkeypatch):
    monkeypatch.setattr(server, "find_chunks", fake_find_chunks)
    monkeypatch.setattr(server, "load_chunks", fake_load_chunks)
    monkeypatch.setattr(server, "app", FakeApp())
    monkeypatch.setattr(server, "get_vector_store", lambda: FakeStore())


@pytest.fixture
def anyio_backend():
    return "asyncio"


# 1. Unit tests
def test_search_policy_shapes_output(fake_retriever):
    result = server.search_policy("What is the premium rate?")
    assert result == [{"source": "PC2024-0001.pdf", "page": 2,
                       "text": "Premium rate is 5%."}]


def test_ask_policy_returns_answer(fakes):
    result = server.ask_policy("What is the 2025 premium rate?")
    assert result["found"] is True
    assert result["citations"][0]["source"] == "PA2025-0002.pdf"


def test_verify_quote_supported(fakes):
    # case and punctuation differ from the chunk; matching normalises both
    result = server.verify_quote("premium rate for cy 2025 shall be five percent (5%)",
                                 "PA2025-0002.pdf", 2)
    assert result["supported"] and result["page_matches"]
    assert result["citation"]["source"] == "PA2025-0002.pdf"
    assert result["citation"]["page"] == 2


def test_verify_quote_reports_actual_page(fakes):
    # quote is on page 2, caller claimed page 3: still supported, but page_matches is False
    result = server.verify_quote("five percent (5%) of the monthly basic salary",
                                 "PA2025-0002.pdf", 3)
    assert result["supported"] and not result["page_matches"]
    assert result["citation"]["page"] == 2


def test_verify_quote_rejects_changed_number(fakes):
    result = server.verify_quote("The premium rate for CY 2025 shall be four percent (4%)",
                                 "PA2025-0002.pdf", 2)
    assert result == {"supported": False, "page_matches": False, "citation": None}


def test_lookup_circular_lists_all(fakes):
    result = server.lookup_circular()
    assert [c["source"] for c in result] == ["PA2025-0002.pdf", "PC2026-0019.pdf"]
    assert result[0]["pages"] == 2 and result[0]["scanned_pages"] == 1


def test_lookup_circular_filters_by_title(fakes):
    result = server.lookup_circular("konsulta")
    assert [c["source"] for c in result] == ["PC2026-0019.pdf"]


# 2. Protocol tests
@pytest.mark.anyio
async def test_tools_are_listed():
    async with Client(server.mcp) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
        assert set(tools) == {"search_policy", "ask_policy", "verify_quote", "lookup_circular"}
        assert "query" in tools["search_policy"].input_schema["properties"]
        assert set(tools["verify_quote"].input_schema["required"]) == {"quote", "source", "page"}


@pytest.mark.anyio
async def test_call_tool(fake_retriever):
    async with Client(server.mcp) as client:
        result = await client.call_tool("search_policy", {"query": "premium rate"})
        assert not result.is_error
        assert result.structured_content == {"result": [
            {"source": "PC2024-0001.pdf", "page": 2, "text": "Premium rate is 5%."}]}


@pytest.mark.anyio
async def test_call_verify_quote(fakes):
    async with Client(server.mcp) as client:
        result = await client.call_tool("verify_quote", {
            "quote": "five percent (5%) of the monthly basic salary",
            "source": "PA2025-0002.pdf", "page": 2})
        assert not result.is_error
        # a plain dict return type has no output schema, so no structured_content: parse the text
        assert json.loads(result.content[0].text)["supported"] is True
