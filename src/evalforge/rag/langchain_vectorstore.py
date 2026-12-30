
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from langchain_pipeline import load_documents, split_documents


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DB_PATH = PROJECT_ROOT / "chroma_db"

COLLECTION_NAME = "evalforge_langchain"


def create_vectorstore():
    """Create embeddings and persist documents in ChromaDB."""

    documents = load_documents()

    chunks = split_documents(
        documents,
        chunk_size=300,
        chunk_overlap=50,
    )

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(DB_PATH),
    )

    # Deterministic IDs make repeated indexing idempotent.
    ids = [
        f"{chunk.metadata['source']}::chunk::{index}"
        for index, chunk in enumerate(chunks)
    ]

    vectorstore.add_documents(
        documents=chunks,
        ids=ids,
    )

    print(f"Documents loaded: {len(documents)}")
    print(f"Chunks indexed: {len(chunks)}")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Database: {DB_PATH}")

    return vectorstore


if __name__ == "__main__":
    store = create_vectorstore()

    print("\nVector store created successfully!")
