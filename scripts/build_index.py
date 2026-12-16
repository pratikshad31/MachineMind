
import json

from machinemind.config import DOCUMENTS_DIR, PROJECT_ROOT
from machinemind.rag.loaders import load_documents
from machinemind.rag.chunking import chunk_documents
from machinemind.rag.embeddings import embed_texts
from machinemind.rag.index import rebuild_index


def validate_source_register(documents):
    """Check that every loaded document appears in SOURCES.md."""
    source_register = DOCUMENTS_DIR / "SOURCES.md"

    if not source_register.exists():
        raise FileNotFoundError(
            "documents/SOURCES.md is missing."
        )

    register_text = source_register.read_text(encoding="utf-8")

    missing = [
        document["metadata"]["doc_id"]
        for document in documents
        if document["metadata"]["doc_id"] not in register_text
    ]

    if missing:
        raise ValueError(
            f"Documents missing from SOURCES.md: {missing}"
        )


def main():
    print("Loading documents...")
    documents = load_documents()

    if not documents:
        raise ValueError("No supported documents were found.")

    validate_source_register(documents)

    print(f"Loaded {len(documents)} documents.")

    print("Creating chunks...")
    chunks = chunk_documents(documents)

    if not chunks:
        raise ValueError("No chunks were created.")

    print(f"Created {len(chunks)} chunks.")

    print("Generating embeddings...")
    texts = [chunk["embed_text"] for chunk in chunks]
    embeddings = embed_texts(texts)

    print("Building ChromaDB index...")
    collection = rebuild_index(chunks, embeddings)

    report = {
        "document_count": len(documents),
        "chunk_count": len(chunks),
        "embedding_model": "all-MiniLM-L6-v2",
        "collection_name": collection.name,
        "indexed_count": collection.count(),
        "document_ids": [
            document["metadata"]["doc_id"]
            for document in documents
        ],
    }

    report_path = PROJECT_ROOT / "reports" / "phase4_index.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\nIndex building completed.")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
