
from sentence_transformers import SentenceTransformer

from machinemind.config import EMBED_MODEL


_model = None


def get_embedding_model():
    """Load the embedding model once and reuse it."""
    global _model

    if _model is None:
        _model = SentenceTransformer(
            EMBED_MODEL,
            device="cpu",
        )

    return _model


def embed_texts(texts: list[str]):
    """Convert text into normalized numerical embeddings."""
    if not texts:
        return []

    model = get_embedding_model()

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    return embeddings.tolist()


def embed_query(query: str):
    """Convert one search query into an embedding."""
    return embed_texts([query])[0]
