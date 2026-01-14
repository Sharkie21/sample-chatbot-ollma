# import ollama
# import numpy as np
# from config import EMBED_MODEL

# def embed(texts):
#     vectors = []
#     for text in texts:
#         emb = ollama.embeddings(
#             model=EMBED_MODEL,
#             prompt=text
#         )["embedding"]
#         vectors.append(emb)
#     return np.array(vectors).astype("float32")

# Chatbots/embeddings/embedder.py
import numpy as np
from nomic import embed # FIX: Use the 'embed' module directly

def embed_text(chunks):
    """
    Generate embeddings for a list of strings using Nomic's embedding API.
    """
    if not chunks:
        return np.array([])

    # FIX: Extract the actual string text from the list of dictionaries
    # 'chunks' comes in as [{"page_content": "text..."}, ...]
    texts = [c["page_content"] for c in chunks]

    # FIX: Use embed.text() instead of atlas.map_data()
    # This avoids the "20 datapoints" limit and "Struct types" error.
    output = embed.text(
        texts=texts,
        model='nomic-embed-text-v1.5',
        task_type='search_document'
    )

    # Extract embeddings and convert to float32 for FAISS
    embeddings = np.array(output['embeddings'])
    return embeddings.astype(np.float32)