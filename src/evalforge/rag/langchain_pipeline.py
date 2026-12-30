
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Resolve the project root independently of the terminal's working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
KNOWLEDGE_BASE = PROJECT_ROOT / "data" / "knowledge_base"


def load_documents() -> list[Document]:
    """Load Markdown files into LangChain Document objects."""

    documents = []

    for file_path in sorted(KNOWLEDGE_BASE.glob("*.md")):
        content = file_path.read_text(encoding="utf-8")

        document = Document(
            page_content=content,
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
) -> list[Document]:
    """Split documents into smaller chunks."""

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    return splitter.split_documents(documents)



if __name__ == "__main__":
    documents = load_documents()

    print("Testing LangChain chunking...")
    print("Configured chunk size: 150 characters")
    print("Configured overlap: 30 characters")

    chunks = split_documents(
        documents,
        chunk_size=150,
        chunk_overlap=30,
    )

    print(f"\nDocuments loaded: {len(documents)}")
    print(f"Chunks created: {len(chunks)}")

    for index, chunk in enumerate(chunks):
        print(f"\n--- Chunk {index + 1} ---")
        print("Source:", chunk.metadata["source"])
        print("Length:", len(chunk.page_content))
        print("Content:", chunk.page_content)
