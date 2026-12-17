from app.schemas.retrieval import RetrievedChunk


def format_block(index: int, chunk: RetrievedChunk) -> str:
    """One numbered block; `index` is the number the LLM cites."""
    return f"[{index}] {chunk.document_title or chunk.document_id}\n{chunk.content}"


def build_context(chunks: list[RetrievedChunk]) -> str:
    """Formats retrieved chunks into a numbered context block the LLM can cite by index."""
    if not chunks:
        return ""

    return "\n\n".join(format_block(i, chunk) for i, chunk in enumerate(chunks, start=1))
