
from typing import List


def chunk_text(text: str, chunk_size: int = 500) -> List[str]:
    """
    Split text into fixed-size chunks.
    """

    if not text:
        return []

    chunks = []

    for i in range(0, len(text), chunk_size):
        chunks.append(text[i:i + chunk_size])

    return chunks