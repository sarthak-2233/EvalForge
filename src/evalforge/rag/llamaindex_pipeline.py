
from pathlib import Path

from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter


PROJECT_ROOT = Path(__file__).resolve().parents[3]
KNOWLEDGE_BASE = PROJECT_ROOT / "data" / "knowledge_base"


def load_documents() -> list[Document]:
    """Load Markdown files into LlamaIndex Document objects."""

    documents = []

    for file_path in sorted(KNOWLEDGE_BASE.glob("*.md")):
        content = file_path.read_text(encoding="utf-8")

        document = Document(
            text=content,
            metadata={
                "source": file_path.name,
                "file_path": str(file_path),
            },
        )

        documents.append(document)

    return documents


def split_documents(
    documents: list[Document],
    chunk_size: int = 350,
    chunk_overlap: int = 50,
):
    """Convert documents into LlamaIndex nodes."""

    splitter = SentenceSplitter(
        chunk_size=150,
        chunk_overlap=20,
    )

    return splitter.get_nodes_from_documents(documents)



if __name__ == "__main__":
    documents = load_documents()

    print("Testing LlamaIndex chunking...")
    print("Configured chunk size: 150 tokens")
    print("Configured overlap: 20 tokens")

    nodes = split_documents(
        documents,
        chunk_size=50,
        chunk_overlap=10,
    )

    print(f"\nDocuments loaded: {len(documents)}")
    print(f"Nodes created: {len(nodes)}")

    for index, node in enumerate(nodes):
        print(f"\n--- Node {index + 1} ---")
        print("Source:", node.metadata.get("source"))
        print("Length (characters):", len(node.text))
        print("Content:", node.text)
