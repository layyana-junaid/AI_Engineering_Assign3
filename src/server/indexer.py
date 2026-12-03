"""
The indexer

Reads the text files and stores them in ChromaDB, one document per file.
Uses the multilingual embedding model intfloat/multilingual-e5-small.
"""

import os

# Silence the sentence-transformers progress bars.
os.environ["TQDM_DISABLE"] = "1"

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from pathlib import Path
from server.config import CONFIG

# E5 expects a marker on stored documents.
EMBEDDING_FUNCTION = SentenceTransformerEmbeddingFunction(
    model_name=CONFIG["embedding_model"]
)
E5_DOCUMENT_PREFIX = "passage: "


def load_text_files(documents_path: Path) -> list[dict]:
    """
    Read every .txt file in the given folder.

    Returns:
        [{"filename": "xxx.txt", "content": "..."}, ...]
    """
    files = []

    for txt_file in documents_path.glob("*.txt"):
        content = txt_file.read_text(encoding="utf-8")
        files.append({
            "filename": txt_file.name,
            "content": content,
        })
        print(f"  read: {txt_file.name} ({len(content)} chars)")

    return files


def index_documents(
    documents_path: Path,
    chroma_path: Path,
    collection_name: str = "documents",
) -> int:
    """
    Index the text files into ChromaDB, one document per file.

    Args:
        documents_path: folder holding the .txt files
        chroma_path: where ChromaDB stores its data
        collection_name: name of the collection

    Returns:
        How many documents were indexed.
    """
    print("=== Indexing ===")
    print(f"Documents: {documents_path}")
    print(f"ChromaDB:  {chroma_path}")

    # 1. Read the files
    print("\n[1] Reading the text files")
    files = load_text_files(documents_path)
    print(f"  -> {len(files)} files read")

    if not files:
        print("Warning: no text files found")
        return 0

    # 2. Open ChromaDB in persistent mode
    print("\n[2] Opening ChromaDB")
    client = chromadb.PersistentClient(path=str(chroma_path))

    # Drop any existing collection and start over. Adding an id that already
    # exists does not overwrite it, so rebuilding in place would not work.
    existing = [c.name for c in client.list_collections()]
    if collection_name in existing:
        client.delete_collection(collection_name)
        print(f"  dropped the existing collection '{collection_name}'")

    collection = client.create_collection(
        name=collection_name,
        embedding_function=EMBEDDING_FUNCTION
    )
    print(f"  created collection '{collection_name}'")
    print(f"  embedding model: {CONFIG['embedding_model']}")

    # 3. Store the files. One file is one document, and its name is its id.
    print("\n[3] Indexing")

    collection.add(
        ids=[f["filename"] for f in files],
        documents=[f'{E5_DOCUMENT_PREFIX}{f["content"]}' for f in files],
        metadatas=[{"source": f["filename"]} for f in files],
    )
    for f in files:
        print(f"  {f['filename']}: {len(f['content'])} chars")

    # 4. [ASSIGNMENT - Part A improvement] A second collection holding one
    #    vector per *section* instead of one per file, with metadata.
    print("\n[4] Indexing section-level chunks (improved retrieval)")
    chunks = [c for f in files for c in chunk_document(f["filename"], f["content"])]
    chunk_name = f"{collection_name}{CHUNKED_SUFFIX}"
    if chunk_name in existing:
        client.delete_collection(chunk_name)
    chunk_collection = client.create_collection(
        name=chunk_name,
        embedding_function=EMBEDDING_FUNCTION,
    )
    chunk_collection.add(
        ids=[c["id"] for c in chunks],
        documents=[f'{E5_DOCUMENT_PREFIX}{c["text"]}' for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
    )
    print(f"  -> {len(chunks)} chunks stored in '{chunk_name}'")

    print(f"\n=== Done: {len(files)} documents indexed ===")
    return len(files)


# =============================================================================
# [ASSIGNMENT - Part A improvement] Section-level chunking with metadata
# =============================================================================

CHUNKED_SUFFIX = "_chunks"


def _is_heading(block: str) -> bool:
    """A heading in these files is a short single line written in capitals."""
    return (
        "\n" not in block
        and len(block) <= 60
        and any(ch.isalpha() for ch in block)
        and block.upper() == block
    )


def chunk_document(filename: str, content: str) -> list[dict]:
    """
    Split one café file into sections, one chunk per ALL-CAPS heading.

    Each chunk keeps the file title and its heading in the text, so a short
    section still carries enough context to be embedded meaningfully, and
    records its source / section / position as metadata.
    """
    import re

    blocks = [b.strip() for b in re.split(r"\n\s*\n", content) if b.strip()]
    title = ""
    if blocks and blocks[0].startswith("The Wandering Kettle"):
        title = blocks.pop(0)

    sections: list[dict] = []
    for block in blocks:
        if _is_heading(block) or not sections:
            heading = block if _is_heading(block) else "INTRODUCTION"
            sections.append({"heading": heading, "body": []})
            if _is_heading(block):
                continue
        sections[-1]["body"].append(block)

    chunks = []
    for i, section in enumerate(sections):
        body = "\n\n".join(section["body"])
        chunks.append({
            "id": f"{filename}#{i}",
            "text": f"{title}\n{section['heading']}\n\n{body}".strip(),
            "metadata": {
                "source": filename,
                "section": section["heading"],
                "chunk_index": i,
                "topic": filename.removesuffix(".txt"),
            },
        })
    return chunks


def main() -> None:
    """Entry point for the rag-index command."""
    index_documents(
        documents_path=CONFIG["documents_path"],
        chroma_path=CONFIG["chroma_path"],
    )


# When run directly
if __name__ == "__main__":
    main()
