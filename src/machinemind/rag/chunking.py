
import re


def split_sections(text: str):
    """Split Markdown text into heading-based sections."""
    sections = []
    current_heading = "Introduction"
    current_lines = []

    for line in text.splitlines():
        heading_match = re.match(r"^(#{1,6})\s+(.+)$", line.strip())

        if heading_match:
            if current_lines:
                sections.append({
                    "heading": current_heading,
                    "text": "\n".join(current_lines).strip(),
                })

            current_heading = heading_match.group(2).strip()
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines:
        sections.append({
            "heading": current_heading,
            "text": "\n".join(current_lines).strip(),
        })

    return [section for section in sections if section["text"]]


def split_text(text: str, max_chars: int = 700):
    """Split long section text into smaller paragraph-aware pieces."""
    paragraphs = [
        paragraph.strip()
        for paragraph in text.split("\n\n")
        if paragraph.strip()
    ]

    chunks = []
    current = ""

    for paragraph in paragraphs:
        while len(paragraph) > max_chars:
            if current:
                chunks.append(current)
                current = ""

            split_at = paragraph.rfind(" ", 0, max_chars)

            if split_at < max_chars // 2:
                split_at = max_chars

            chunks.append(paragraph[:split_at].strip())
            paragraph = paragraph[split_at:].strip()

        candidate = f"{current}\n\n{paragraph}".strip() if current else paragraph

        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = paragraph

    if current:
        chunks.append(current)

    return chunks


def chunk_document(
    document: dict,
    max_chars: int = 700,
    min_chars: int = 40,
):
    """Create section-aware chunks with document metadata."""
    chunks = []
    metadata = document["metadata"]

    for section in split_sections(document["text"]):
        section_chunks = split_text(section["text"], max_chars)

        for chunk_text in section_chunks:
            if len(chunk_text) < min_chars:
                continue

            page = 0

            # Markdown sources use page 0 because page numbers are unavailable.
            # PDF page numbers are attached later by the loader/index workflow.
            if document["pages"] and document["pages"][0] != 0:
                page = document["pages"][0]["page"]

            chunks.append({
                "text": chunk_text,
                "embed_text": f"{section['heading']}\n{chunk_text}",
                "metadata": {
                    **metadata,
                    "section": section["heading"],
                    "page": page,
                    "source_path": document["source_path"],
                },
            })

    return chunks


def chunk_documents(
    documents: list,
    max_chars: int = 700,
    min_chars: int = 40,
):
    """Chunk a list of loaded documents."""
    all_chunks = []

    for document in documents:
        all_chunks.extend(
            chunk_document(
                document,
                max_chars=max_chars,
                min_chars=min_chars,
            )
        )

    return all_chunks
