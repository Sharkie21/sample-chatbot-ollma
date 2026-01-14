# import faiss
# from embeddings.embedder import embed

# class VectorStore:
#     def __init__(self, embeddings, chunks):
#         self.index = faiss.IndexFlatL2(len(embeddings[0]))
#         self.index.add(embeddings)
#         self.chunks = chunks

#     def search(self, query, k=4):
#         q_emb = embed([query])
#         _, ids = self.index.search(q_emb, k)
#         return [self.chunks[i] for i in ids[0]]

# vectorstore/faiss_store.py

# Chatbots/vectorstore/faiss_store.py
import faiss
import numpy as np
import os

def create_vectorstore(embeddings, chunks, path=None):
    """
    Create FAISS vectorstore from embeddings and chunk metadata.
    """
    if embeddings.ndim != 2:
        raise ValueError("Embeddings must be a 2D array [num_chunks, dim]")

    # 1. Create the Index
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    
    # 2. Add Embeddings (Ensure float32)
    index.add(np.array(embeddings).astype("float32"))

    # 3. FIX: Flatten Metadata
    # Use 'chunks' directly (it is already [{"page_content": "..."}])
    # Do NOT wrap it in another dict like [{"text": c}]
    docs = chunks 

    # 4. Save safely
    if path:
        # Create directory if it doesn't exist
        parent_dir = os.path.dirname(path)
        if parent_dir and not os.path.exists(parent_dir):
            os.makedirs(parent_dir)
            
        faiss.write_index(index, path)

    return index, docs