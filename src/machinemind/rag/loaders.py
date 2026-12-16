
import json
import re
from pathlib import Path

import fitz  # PyMuPDF

from machinemind.config import DOCUMENTS_DIR


REQUIRED_METADATA = {
    "doc_id",
    "title",
    "source",
    "license",
    "url",
    "version",
    "machine_type",
    "equipment_model",
    "doc_type",
}


def clean_text(text: str) -> str:
    """Clean extracted text while preserving paragraph boundaries."""
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_front_matter(content: str):
    """Read simple YAML-style metadata from Markdown front matter."""
    if not content.startswith("---"):
        raise ValueError("Markdown file is missing front matter.")

    parts = content.split("---", 2)
    if len(parts) != 3:
        raise ValueError("Invalid Markdown front matter.")

    metadata = {}

    for line in parts[1].strip().splitlines():
        if not line.strip():
            continue

        if ":" not in line:
            raise ValueError(f"Invalid metadata line: {line}")

        key, value = line.split(":", 1)
        metadata[key.strip()] = value.strip().strip('"').strip("'")

    missing = REQUIRED_METADATA - metadata.keys()
    if missing:
        raise ValueError(f"Missing metadata: {sorted(missing)}")

    return metadata, parts[2].strip()


def load_markdown(path: Path):
    """Load one Markdown file and return its text and metadata."""
    content = path.read_text(encoding="utf-8")
    metadata, body = parse_front_matter(content)

    body = clean_text(body)

    if not body:
        raise ValueError(f"Markdown document is empty: {path}")

    return {
        "text": body,
        "metadata": metadata,
        "source_path": str(path),
        "pages": [0],
    }


def load_pdf(path: Path):
    """Load a text-based PDF with a matching JSON metadata sidecar."""
    metadata_path = path.with_suffix(".meta.json")

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Missing PDF metadata sidecar: {metadata_path}"
        )

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    missing = REQUIRED_METADATA - metadata.keys()
    if missing:
        raise ValueError(f"Missing PDF metadata: {sorted(missing)}")

    pages = []

    with fitz.open(path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            page_text = clean_text(page.get_text("text"))

            if page_text:
                pages.append({
                    "page": page_number,
                    "text": page_text,
                })

    if not pages:
        raise ValueError(
            f"No extractable text in {path}. "
            "Scanned PDFs need OCR and are not supported here."
        )

    return {
        "text": "\n\n".join(page["text"] for page in pages),
        "metadata": metadata,
        "source_path": str(path),
        "pages": pages,
    }


def load_documents(documents_dir: Path = DOCUMENTS_DIR):
    """Load all supported documents and reject duplicate document IDs."""
    documents = []
    seen_ids = set()

    for path in sorted(documents_dir.iterdir()):
        if path.name == "SOURCES.md":
            continue

        if path.suffix.lower() == ".md":
            document = load_markdown(path)
        elif path.suffix.lower() == ".pdf":
            document = load_pdf(path)
        else:
            continue

        doc_id = document["metadata"]["doc_id"]

        if doc_id in seen_ids:
            raise ValueError(f"Duplicate document ID found: {doc_id}")

        seen_ids.add(doc_id)
        documents.append(document)

    return documents
