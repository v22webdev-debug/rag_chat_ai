import faiss
import numpy as np


class VectorStore:

    def __init__(self, dim: int):
        self.index = faiss.IndexFlatIP(dim)
        self.texts = []
        self.dim = dim

    def add(self, embeddings, texts):
        if len(embeddings) == 0:
            return

        embeddings = np.array(embeddings).astype("float32")

        if len(embeddings.shape) == 1:
            embeddings = np.expand_dims(embeddings, axis=0)

        self.index.add(embeddings)
        self.texts.extend(texts)

    def search(self, query_embedding, k=3):
        if self.index.ntotal == 0:
            return []

        query_embedding = np.array(query_embedding).astype("float32")

        if len(query_embedding.shape) == 1:
            query_embedding = np.expand_dims(query_embedding, axis=0)

        D, I = self.index.search(query_embedding, k)

        return [self.texts[i] for i in I[0] if i < len(self.texts)]