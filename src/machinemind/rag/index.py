
import chromadb

from machinemind.config import CHROMA_DIR, COLLECTION_NAME


def get_chroma_client():
    """Create or connect to the persistent ChromaDB database."""
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    return chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )


def get_collection():
    """Get the existing document collection or create it."""
    client = get_chroma_client()

    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def rebuild_index(chunks: list[dict], embeddings: list[list[float]]):
    """Rebuild the collection from the supplied document chunks."""
    if len(chunks) != len(embeddings):
        raise ValueError(
            "Number of chunks and embeddings must be equal."
        )

    client = get_chroma_client()

    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    batch_size = 100

    for start in range(0, len(chunks), batch_size):
        batch_chunks = chunks[start:start + batch_size]
        batch_embeddings = embeddings[start:start + batch_size]

        ids = [
            f"{chunk['metadata']['doc_id']}_{start + i}"
            for i, chunk in enumerate(batch_chunks)
        ]

        documents = [
            chunk["embed_text"]
            for chunk in batch_chunks
        ]

        metadatas = [
            chunk["metadata"]
            for chunk in batch_chunks
        ]

        collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=batch_embeddings,
        )

    return collection


def get_index_count():
    """Return the number of chunks currently stored."""
    collection = get_collection()
    return collection.count()
