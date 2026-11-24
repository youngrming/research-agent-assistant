
def split_documents(
    documents: list[dict],
    chunk_size: int = 500,
    overlap: int = 100,
) -> list[dict]:
    """
    按字符切分文档，并保留来源、页码和位置。

    chunk_size: 每个 Chunk 的最大字符数
    overlap: 相邻 Chunk 的重叠字符数
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")

    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap 必须在 [0, chunk_size) 范围内")

    chunks = []

    for doc in documents:
        text = doc["text"]

        if not text.strip():
            continue

        start = 0
        chunk_index = 0

        while start < len(text):
            end = min(start + chunk_size, len(text))

            chunks.append({
                "source": doc["source"],
                "page": doc["page"],
                "chunk_id": (
                    f"{doc['source']}:"
                    f"p{doc['page']}:"
                    f"c{chunk_index}"
                ),
                "start_char": start,
                "end_char": end,
                "text": text[start:end],
            })

            if end == len(text):
                break

            start = end - overlap
            chunk_index += 1

    return chunks