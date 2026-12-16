
"""Sync document metadata into the database."""

from collections import Counter

from sqlalchemy import select

from api.settings import get_settings
from db.models import Document, utcnow
from db.session import make_engine, make_session_factory
from machinemind.config import DOCUMENTS_DIR
from machinemind.rag.chunking import chunk_documents
from machinemind.rag.loaders import load_documents


def main() -> None:
    docs = load_documents()
    chunks = chunk_documents(docs)

    counts = Counter(
        chunk["metadata"]["doc_id"]
        for chunk in chunks
    )

    engine = make_engine(get_settings().database_url)
    factory = make_session_factory(engine)

    try:
        with factory() as db:
            for d in docs:
                m = d["metadata"]

                row = (
                    db.scalar(
                        select(Document).where(
                            Document.doc_id == m["doc_id"]
                        )
                    )
                    or Document(doc_id=m["doc_id"])
                )

                row.title = m["title"]
                row.source = m["source"]
                row.license = m["license"]
                row.url = m["url"]
                row.version = m["version"]
                row.machine_type = m["machine_type"]
                row.doc_type = m["doc_type"]
                row.n_chunks = counts[m["doc_id"]]
                row.synced_at = utcnow()

                db.add(row)

            db.commit()

        print(f"synced {len(docs)} documents")

    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
