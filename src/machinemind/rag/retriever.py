
from machinemind.config import MIN_SIMILARITY
from machinemind.rag.embeddings import embed_query
from machinemind.rag.index import get_collection


def retrieve(
    query: str,
    top_k: int = 5,
    machine_type: str | None = None,
    min_similarity: float = MIN_SIMILARITY,
):
    """Retrieve relevant document chunks for a query."""
    if not query.strip():
        raise ValueError("Query cannot be empty.")

    collection = get_collection()

    if collection.count() == 0:
        raise ValueError(
            "The document index is empty. Build the index first."
        )

    query_embedding = embed_query(query)

    where = None

    if machine_type:
        where = {
            "$or": [
                {"machine_type": machine_type},
                {"machine_type": "general"},
            ]
        }

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    retrieved = []

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    for document, metadata, distance in zip(
        documents, metadatas, distances
    ):
        similarity = 1.0 - distance

        retrieved.append({
            "text": document,
            "metadata": metadata,
            "similarity": float(similarity),
            "citation": {
                "doc_id": metadata["doc_id"],
                "title": metadata["title"],
                "source": metadata["source"],
                "page": metadata["page"],
                "section": metadata["section"],
            },
            "sufficient": similarity >= min_similarity,
        })

    best_similarity = (
        retrieved[0]["similarity"] if retrieved else 0.0
    )

    accepted = [
        item for item in retrieved if item["sufficient"]
    ]

    return {
        "query": query,
        "results": accepted,
        "best_similarity": best_similarity,
        "sufficient": bool(accepted),
    }
