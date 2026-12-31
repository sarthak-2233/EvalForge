from pathlib import Path

import chromadb

from llama_index.core import VectorStoreIndex
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DB_PATH = PROJECT_ROOT / "chroma_db"

COLLECTION_NAME = "evalforge_llamaindex"


def retrieve_documents(query: str, top_k: int = 3):

    embeddings = HuggingFaceEmbedding(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        device="cpu",
        normalize=True,
    )

    chroma_client = chromadb.PersistentClient(
        path=str(DB_PATH)
    )

    collection = chroma_client.get_collection(
        name=COLLECTION_NAME
    )

    vector_store = ChromaVectorStore(
        chroma_collection=collection
    )

    index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        embed_model=embeddings,
    )

    retriever = index.as_retriever(
        similarity_top_k=top_k
    )

    results = retriever.retrieve(query)

    print(f"\nQuery: {query}")
    print("\nRetrieved results:")

    for rank, result in enumerate(results, start=1):
        print(f"\nResult {rank}")
        print(f"Source: {result.node.metadata.get('source')}")
        print(f"Similarity score: {result.score}")
        print(f"Content:\n{result.node.get_content()}")


if __name__ == "__main__":
    retrieve_documents(
        "How long do I have to send something back?"
    )