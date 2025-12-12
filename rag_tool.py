# rag_tool.py

import os
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

DB_DIR = "chroma_db"

# Load embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load vector DB
vectordb = Chroma(
    persist_directory=DB_DIR,
    embedding_function=embeddings
)

# Groq LLM for final answer generation
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    groq_api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.2
)


def rag_query(query: str) -> str | None:
    """
    Returns best RAG answer using:
      - vector retrieval
      - Groq LLM to synthesize final answer
      - includes [SOURCE: RAG]
    Returns None if no relevant documents exist.
    """

    # Step 1: Retrieve similar text chunks
    docs = vectordb.similarity_search(query, k=3)

    if not docs:
        return None  # No RAG knowledge about this query

    # Step 2: Combine context from vector DB
    context = "\n".join([doc.page_content for doc in docs])

    # Step 3: Ask Groq to generate final answer using ONLY context
    prompt = f"""
You are a RAG assistant. Answer the user's question using ONLY the information below.

Context:
{context}

User Question:
{query}

If context does not contain the answer, say "No relevant information found in the knowledge base."
"""

    result = llm.invoke(prompt)
    final_answer = result.content.strip()

    # Step 4: Add RAG tag
    return f"[SOURCE: RAG]\n{final_answer}"
