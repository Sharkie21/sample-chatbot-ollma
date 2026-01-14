# import ollama

# response = ollama.chat(
#     model="qwen2.5:14b",
#     messages=[
#         {"role": "system", "content": "You are a helpful assistant."},
#         {"role": "user", "content": "What is 2 + 2?"}
#     ]
# )

# print(response["message"]["content"])

# from loaders.pdf_loader import load_pdf
# from loaders.web_loader import load_website
# from loaders.image_loader import load_image
# from utils.chunker import chunk_text
# from embeddings.embedder import embed
# from vectorstore.faiss_store import VectorStore
# from chat.chat_loop import chat_loop
# from config import CHUNK_SIZE, CHUNK_OVERLAP

# # Load sources
# pdf_text = load_pdf("./data/pdfs/challan.pdf")
# image_text = load_image("./data/images/TestImage.png")
# web_text = load_website("https://www.youtube.com/watch?v=wzssm02u35I")

# # Combine + chunk
# all_text = pdf_text + "\n" + image_text + "\n" + web_text
# chunks = chunk_text(all_text, CHUNK_SIZE, CHUNK_OVERLAP)

# # Embed + store
# embeddings = embed(chunks)
# vectordb = VectorStore(embeddings, chunks)

# # Start chat
# chat_loop(vectordb)

# chatbot/main.py
# chatbot/main.py

from config import DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP, VECTORSTORE_PATH
from loaders.pdf_loader import load_pdf
from loaders.web_loader import load_website
from loaders.image_loader import load_images_from_folder, generate_image_description
from utils.chunker import chunk_text
from embeddings.embedder import embed_text
from vectorstore.faiss_store import create_vectorstore
from chat.chat_loop import chat_loop

# Load sources
pdf_docs, pdf_images = load_pdf(f"{DATA_DIR}/pdfs/challan.pdf", image_output_dir=f"{DATA_DIR}/pdfs/")
website_docs = load_website("https://www.youtube.com/watch?v=wzssm02u35I")
extra_images = load_images_from_folder(f"{DATA_DIR}/images")
image_docs = []
for img_path in extra_images:
    # Use LLaVA to generate a description
    description = generate_image_description(img_path) 
    doc = {
        "page_content": f"Image Reference: {img_path}\nDescription: {description}"
    }
    image_docs.append(doc)
# Combine all text docs
all_text_docs = pdf_docs + website_docs + image_docs

# Combine all images
all_images = pdf_images + extra_images

print(f"Total text documents: {len(all_text_docs)}")
print(f"Total images: {len(all_images)}")

# Chunk text
chunks = chunk_text(all_text_docs, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
print(f"Total chunks created: {len(chunks)}")

# Embed chunks
embeddings = embed_text(chunks)

# Create vectorstore
index, docs = create_vectorstore(embeddings, chunks, path=VECTORSTORE_PATH)

# Start chatbot
chat_loop(index, docs, all_images)
