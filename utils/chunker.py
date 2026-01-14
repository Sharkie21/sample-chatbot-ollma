# def chunk_text(text, size=400, overlap=50):
#     chunks = []
#     i = 0
#     while i < len(text):
#         chunks.append(text[i:i+size])
#         i += size - overlap
#     return chunks

def chunk_text(docs, chunk_size=400, chunk_overlap=50):
    chunks = []
    for doc in docs:
        text = doc["page_content"]
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunks.append({"page_content": text[start:end]})
            start += chunk_size - chunk_overlap
    return chunks

