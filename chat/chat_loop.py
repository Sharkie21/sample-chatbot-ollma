# import ollama
# from config import CHAT_MODEL, TOP_K

# def chat_loop(vectordb):
#     history = []
#     print("\n🟢 Chatbot ready. Type 'exit' to quit.\n")

#     while True:
#         q = input("You: ")
#         if q.lower() == "exit":
#             break

#         context = "\n---\n".join(vectordb.search(q, TOP_K))

#         messages = [
#             {
#                 "role": "system",
#                 "content": (
#                     "Answer ONLY using the provided context.\n"
#                     "If the answer is not present, say exactly: I don't know.\n\n"
#                     f"Context:\n{context}"
#                 )
#             }
#         ] + history + [{"role": "user", "content": q}]

#         response = ollama.chat(
#             model=CHAT_MODEL,
#             messages=messages
#         )

#         answer = response["message"]["content"]
#         print("\nBot:", answer, "\n")

#         history += [
#             {"role": "user", "content": q},
#             {"role": "assistant", "content": answer}
#         ]

# Chatbots/chat/chat_loop.py
import ollama
import numpy as np

def similarity_search(query_embedding, index, docs, top_k=4):
    # Perform search on the FAISS index
    D, I = index.search(np.array([query_embedding]).astype("float32"), top_k)
    # Retrieve the corresponding metadata
    return [docs[i] for i in I[0]]

def chat_loop(index, docs, images):
    memory = []
    print("\n🟢 Chatbot ready. Type 'exit' to quit.\n")

    while True:
        question = input("You: ")
        if question.lower() in ["exit", "quit"]:
            break

        # 1. FIX: Get Embedding correctly
        # ollama.embed returns a dict {'embeddings': [[...]]}
        response = ollama.embed(model="nomic-embed-text", input=question)
        query_embedding = response["embeddings"][0] 

        # 2. Retrieve top-k chunks
        top_docs = similarity_search(query_embedding, index, docs, top_k=4)
        
        # 3. FIX: Use 'page_content' key (matches chunker.py)
        context_text = "\n---\n".join([d["page_content"] for d in top_docs])

        # 4. Build Prompt
        # NOTE: Sending ALL images can confuse the model. 
        # Ideally, you'd filter these, but this code is syntactically correct.
        messages = [
            {
                "role": "system",
                "content": "You are a helpful assistant. Answer based on the text context and images provided."
            },
            {
                "role": "user",
                "content": f"Context:\n{context_text}\n\nQuestion:\n{question}",
                "images": images  # Ensure these are valid file paths
            }
        ]

        print("🤖 Bot is thinking...")
        chat_response = ollama.chat(model="llava:7b", messages=messages)
        
        answer = chat_response["message"]["content"]
        print("\nBot:", answer, "\n")
        
        memory.append({"question": question, "answer": answer})