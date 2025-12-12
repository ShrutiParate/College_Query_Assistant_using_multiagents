import os
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter

DATA_PATH = "data/private_data.txt"
DB_DIR = "chroma_db"


def build_vector_store():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError("❌ private_data.txt not found inside data/ folder")

    # 1️⃣ Load your private data
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        raw_text = f.read()

    # 2️⃣ Split data into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ".", "?"],
        chunk_size=120,
        chunk_overlap=10
    )

    chunks = text_splitter.split_text(raw_text)

    print(f"✅ Total chunks created: {len(chunks)}")

    # 3️⃣ Load embedding model
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # 4️⃣ Create Chroma vector store
    vectordb = Chroma.from_texts(
        texts=chunks,
        embedding=embeddings,
        persist_directory=DB_DIR
    )

    vectordb.persist()

    print("✅ Vector store created successfully in 'chroma_db/' folder!")


if __name__ == "__main__":
    build_vector_store()
