# test_rag_query.py
import os
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

DB_DIR = "chroma_db"

def load_vectordb():
    if not os.path.exists(DB_DIR):
        raise FileNotFoundError(f"{DB_DIR} not found. Run build_vector_db.py first.")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectordb = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    return vectordb

def interactive_test():
    db = load_vectordb()
    print("Vector store loaded. Type a test query, or 'exit' to quit.")
    while True:
        q = input("Query: ").strip()
        if q.lower() in ("exit", "quit", "q"):
            break
        docs = db.similarity_search(q, k=3)
        if not docs:
            print("No docs found (empty vector store?).")
            continue
        print(f"Top {len(docs)} results:")
        for i, d in enumerate(docs, 1):
            print(f"\n--- Result #{i} ---")
            print(d.page_content)
        print("\n" + "-"*30)

if __name__ == "__main__":
    interactive_test()
