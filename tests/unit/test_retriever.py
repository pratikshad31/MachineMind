
import pytest

from machinemind.rag import retriever


class FakeCollection:
    def count(self):
        return 2

    def query(self, **kwargs):
        return {
            "documents": [[
                "Tool wear increases with use.",
                "Temperature should be monitored.",
            ]],
            "metadatas": [[
                {
                    "doc_id": "SYN-01",
                    "title": "Tool Wear",
                    "source": "Synthetic",
                    "page": 0,
                    "section": "Tool Wear",
                },
                {
                    "doc_id": "SYN-02",
                    "title": "Temperature",
                    "source": "Synthetic",
                    "page": 0,
                    "section": "Overheating",
                },
            ]],
            "distances": [[0.10, 0.40]],
        }


def test_retrieve_returns_relevant_results(monkeypatch):
    monkeypatch.setattr(
        retriever,
        "get_collection",
        lambda: FakeCollection(),
    )
    monkeypatch.setattr(
        retriever,
        "embed_query",
        lambda query: [0.1, 0.2],
    )

    result = retriever.retrieve("Why does tool wear increase?")

    assert result["sufficient"] is True
    assert result["results"][0]["metadata"]["doc_id"] == "SYN-01"


def test_retrieve_applies_similarity_threshold(monkeypatch):
    monkeypatch.setattr(
        retriever,
        "get_collection",
        lambda: FakeCollection(),
    )
    monkeypatch.setattr(
        retriever,
        "embed_query",
        lambda query: [0.1, 0.2],
    )

    result = retriever.retrieve(
        "Why does tool wear increase?",
        min_similarity=0.95,
    )

    assert result["sufficient"] is False
    assert result["results"] == []
    assert result["best_similarity"] == pytest.approx(0.90)


def test_retrieve_rejects_empty_query():
    with pytest.raises(ValueError, match="Query cannot be empty"):
        retriever.retrieve("   ")


def test_retrieve_rejects_empty_collection(monkeypatch):
    class EmptyCollection:
        def count(self):
            return 0

    monkeypatch.setattr(
        retriever,
        "get_collection",
        lambda: EmptyCollection(),
    )

    with pytest.raises(ValueError, match="index is empty"):
        retriever.retrieve("Why does tool wear increase?")


def test_retrieve_builds_citation(monkeypatch):
    monkeypatch.setattr(
        retriever,
        "get_collection",
        lambda: FakeCollection(),
    )
    monkeypatch.setattr(
        retriever,
        "embed_query",
        lambda query: [0.1, 0.2],
    )

    result = retriever.retrieve("Tool wear")

    citation = result["results"][0]["citation"]

    assert citation["doc_id"] == "SYN-01"
    assert citation["title"] == "Tool Wear"
    assert citation["section"] == "Tool Wear"
