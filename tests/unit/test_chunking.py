
from machinemind.rag.chunking import (
    split_sections,
    split_text,
    chunk_document,
)


def test_split_sections_keeps_headings_separate():
    text = (
        "# Tool Wear\n"
        "Tool wear increases over time.\n"
        "## Temperature\n"
        "Temperature should be monitored."
    )

    sections = split_sections(text)

    assert len(sections) == 2
    assert sections[0]["heading"] == "Tool Wear"
    assert sections[1]["heading"] == "Temperature"


def test_split_text_respects_maximum_size():
    text = " ".join(["machine"] * 200)

    chunks = split_text(text, max_chars=100)

    assert len(chunks) > 1
    assert all(len(chunk) <= 100 for chunk in chunks)


def test_chunk_document_preserves_metadata_and_heading():
    document = {
        "text": "# Tool Wear\nTool wear increases during machining.",
        "metadata": {
            "doc_id": "SYN-01",
            "title": "Tool Wear",
            "source": "Synthetic",
            "license": "Original",
            "url": "n/a",
            "version": "2026-12",
            "machine_type": "machining",
            "equipment_model": "n/a",
            "doc_type": "synthetic",
        },
        "source_path": "documents/tool_wear.md",
        "pages": [0],
    }

    chunks = chunk_document(document, min_chars=10)

    assert len(chunks) == 1
    assert chunks[0]["metadata"]["doc_id"] == "SYN-01"
    assert "Tool Wear" in chunks[0]["embed_text"]
