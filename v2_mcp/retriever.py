from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

class Retriever:
    def __init__(self, documents):
        self.embed_model = SentenceTransformer("all-MiniLM-L6-v2")
        self.documents = documents
        self.doc_embeddings = self.embed_model.encode(documents, convert_to_numpy=True)
        dim = self.doc_embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(self.doc_embeddings)

    def retrieve(self, query, k=3):
        query_vec = self.embed_model.encode([query], convert_to_numpy=True)
        distances, indices = self.index.search(query_vec, k)
        return [self.documents[i] for i in indices[0]]
