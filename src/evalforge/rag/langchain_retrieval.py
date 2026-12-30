from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DB_PATH = PROJECT_ROOT / "chroma_db"

COLLECTION_NAME = "evalforge_langchain"


def retrieve_documents(query: str, top_k: int = 3):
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

    results = vectorstore.similarity_search_with_score(
        query,
        k=top_k,
    )

    print(f"\nQuery: {query}")
    print("\nRetrieved results:")

    for rank, (document, score) in enumerate(results, start=1):
        print(f"\nResult {rank}")
        print(f"Source: {document.metadata.get('source')}")
        print(f"Distance: {score:.4f}")
        print(f"Content:\n{document.page_content}")


if __name__ == "__main__":

    test_queries = [
        "Can I get my money back to the card I used?",
        "When will my express delivery arrive?",
        "Can I return an item I bought on final sale?",
    ]

    for query in test_queries:
        retrieve_documents(query, top_k=3)