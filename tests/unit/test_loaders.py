
import pytest

from machinemind.rag.loaders import (
    parse_front_matter,
    load_markdown,
    load_documents,
)


VALID_MARKDOWN = """---
doc_id: SYN-01
title: Tool Wear
source: Synthetic
license: Original
url: n/a
version: 2026-12
machine_type: machining
equipment_model: n/a
doc_type: synthetic
---

# Tool Wear

Tool wear increases during machining and should be monitored.
"""


def test_parse_front_matter_reads_metadata():
    metadata, body = parse_front_matter(VALID_MARKDOWN)

    assert metadata["doc_id"] == "SYN-01"
    assert metadata["title"] == "Tool Wear"
    assert "Tool wear increases" in body


def test_parse_front_matter_rejects_missing_metadata():
    content = """---
doc_id: SYN-01
title: Tool Wear
---

Some text.
"""

    with pytest.raises(ValueError, match="Missing metadata"):
        parse_front_matter(content)


def test_load_markdown_reads_document(tmp_path):
    path = tmp_path / "tool_wear.md"
    path.write_text(VALID_MARKDOWN, encoding="utf-8")

    document = load_markdown(path)

    assert document["metadata"]["doc_id"] == "SYN-01"
    assert "Tool wear increases" in document["text"]
    assert document["pages"] == [0]


def test_load_documents_rejects_duplicate_ids(tmp_path):
    first = tmp_path / "first.md"
    second = tmp_path / "second.md"

    first.write_text(VALID_MARKDOWN, encoding="utf-8")
    second.write_text(VALID_MARKDOWN, encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate document ID"):
        load_documents(tmp_path)
