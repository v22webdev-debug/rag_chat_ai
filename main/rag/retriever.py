from rag.embeddings import embed


def retrieve(vectorstore, query: str):
    if not query or not isinstance(query, str): ## if the query exists
        return []

    if vectorstore is None: ##  checks if theres anything stored in the vectordb
        return []

    query_embedding = embed(query) ## converts our query into an embedding for a vetor search

    try:
        results = vectorstore.search(query_embedding, k=3)

        if not results:
            return []

        cleaned = []

        for r in results:
            if isinstance(r, str):
                cleaned.append(r)
            elif isinstance(r, dict) and "text" in r:
                cleaned.append(r["text"])
            else:
                cleaned.append(str(r))

        return cleaned

    except Exception:
        return []