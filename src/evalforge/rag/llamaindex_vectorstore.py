
from pathlib import Path

import chromadb

from llama_index.core import VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.storage import StorageContext
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from llamaindex_pipeline import load_documents


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DB_PATH = PROJECT_ROOT / "chroma_db"

COLLECTION_NAME = "evalforge_llamaindex"


def create_vectorstore():
    """Create embeddings and persist nodes in ChromaDB."""

    documents = load_documents()

    splitter = SentenceSplitter(
        chunk_size=150,
        chunk_overlap=20,
    )

    nodes = splitter.get_nodes_from_documents(documents)

    embeddings = HuggingFaceEmbedding(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        device="cpu",
        normalize=True,
    )

    chroma_client = chromadb.PersistentClient(
        path=str(DB_PATH)
    )

    collection = chroma_client.get_or_create_collection(
        name=COLLECTION_NAME
    )

    vector_store = ChromaVectorStore(
        chroma_collection=collection
    )

    storage_context = StorageContext.from_defaults(
        vector_store=vector_store
    )

    index = VectorStoreIndex(
        nodes,
        storage_context=storage_context,
        embed_model=embeddings,
        show_progress=True,
    )

    print(f"Documents loaded: {len(documents)}")
    print(f"Nodes indexed: {len(nodes)}")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Database: {DB_PATH}")

    return index


if __name__ == "__main__":
    index = create_vectorstore()

    print("\nVector store created successfully!")
