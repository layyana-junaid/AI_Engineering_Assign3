"""
Part A - RAG pipeline: relevance testing + retrieval improvement

    uv run python assignment/part_a_retrieval_eval.py

Pipeline (same as steps/01_chromadb.py and src/server/indexer.py):
    1. LOAD    read every data/documents/*.txt
    2. EMBED   SentenceTransformerEmbeddingFunction(intfloat/multilingual-e5-small)
               turns each text ("passage: ...") into a 384-dim vector
    3. STORE   collection.add(ids, documents, metadatas) -> ChromaDB
    4. SEARCH  collection.query(["query: ..."], n_results=K) -> K nearest by
               cosine distance

This script builds TWO in-memory collections over the same documents and runs
the same test questions against both:

    BASELINE  one vector per file           (what the starter repo does)
    IMPROVED  one vector per section chunk, with metadata (source, section)

It also runs a naive keyword-overlap search to show where semantic search wins.
Results are printed and saved to assignment/outputs/part_a_results.md
"""

import os
import re
import sys
from pathlib import Path

os.environ["TQDM_DISABLE"] = "1"

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from server.config import CONFIG
from server.indexer import chunk_document

OUT_DIR = Path(__file__).parent / "outputs"
DOC_PREFIX, QUERY_PREFIX = "passage: ", "query: "

# (question, expected source file, expected section heading)
TEST_QUESTIONS = [
    ("What time do you close on Friday?", "hours_access.txt", "WHEN WE ARE OPEN"),
    ("Can I bring my dog?", "faq.txt", "ANIMALS"),
    ("Is there anything vegan I can eat?", "allergens.txt", "WITHOUT ANIMAL PRODUCTS"),
    ("How much is a flat white?", "menu_drinks.txt", "ESPRESSO BAR"),
    ("Where can I plug in my laptop charger?", "faq.txt", "POWER OUTLETS"),
    ("I have a severe nut allergy, are the pastries safe?", "allergens.txt", "NUTS"),
    ("What must staff do before the cafe opens?", "staff_handbook.txt", "OPENING"),
    ("Where should I leave my bike?", "hours_access.txt", "PARKING AND BICYCLES"),
]

# Queries whose wording does NOT appear in the matching text.
SEMANTIC_EXAMPLES = [
    ("Where can I plug in my laptop charger?", "POWER OUTLETS"),
    ("Is there anything vegan I can eat?", "WITHOUT ANIMAL PRODUCTS"),
]


def load_files() -> list[dict]:
    return [
        {"filename": p.name, "content": p.read_text(encoding="utf-8")}
        for p in sorted(Path(CONFIG["documents_path"]).glob("*.txt"))
    ]


def build_collections(files, ef):
    client = chromadb.Client()
    baseline = client.create_collection("baseline_files", embedding_function=ef)
    baseline.add(
        ids=[f["filename"] for f in files],
        documents=[DOC_PREFIX + f["content"] for f in files],
        metadatas=[{"source": f["filename"]} for f in files],
    )
    chunks = [c for f in files for c in chunk_document(f["filename"], f["content"])]
    improved = client.create_collection("improved_chunks", embedding_function=ef)
    improved.add(
        ids=[c["id"] for c in chunks],
        documents=[DOC_PREFIX + c["text"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
    )
    return baseline, improved, chunks


def query(collection, question, k):
    r = collection.query(query_texts=[QUERY_PREFIX + question], n_results=k)
    return [
        {
            "source": m["source"],
            "section": m.get("section", "(whole file)"),
            "distance": d,
            "chars": len(doc) - len(DOC_PREFIX),
            "text": doc.removeprefix(DOC_PREFIX),
        }
        for m, d, doc in zip(r["metadatas"][0], r["distances"][0], r["documents"][0])
    ]


def keyword_search(chunks, question, k=1):
    """Exact keyword matching: count shared words (no embeddings)."""
    stop = {"the", "a", "an", "is", "i", "can", "my", "in", "where", "there",
            "anything", "do", "you", "what", "are", "to", "of"}
    words = {w for w in re.findall(r"[a-z]+", question.lower()) if w not in stop}
    scored = []
    for c in chunks:
        text_words = set(re.findall(r"[a-z]+", c["text"].lower()))
        scored.append((len(words & text_words), c))
    scored.sort(key=lambda x: -x[0])
    return [(score, c["metadata"]["section"], c["metadata"]["source"]) for score, c in scored[:k]], words


def main() -> None:
    lines: list[str] = []

    def out(s: str = "") -> None:
        print(s)
        lines.append(s)

    files = load_files()
    ef = SentenceTransformerEmbeddingFunction(model_name=CONFIG["embedding_model"])
    baseline, improved, chunks = build_collections(files, ef)
    dims = len(baseline.get(ids=[files[0]["filename"]], include=["embeddings"])["embeddings"][0])

    out("# Part A - Retrieval evaluation\n")
    out(f"- Documents loaded: {len(files)} files from `data/documents`")
    out(f"- Embedding model: `{CONFIG['embedding_model']}` ({dims}-dim vectors, cosine distance)")
    out(f"- Baseline collection: {baseline.count()} vectors (1 per file)")
    out(f"- Improved collection: {improved.count()} vectors (1 per section, metadata: source/section/topic)\n")

    # ------------------------------------------------------------------ tests
    out("## 1. Test questions (top-3 retrieved)\n")
    b_hits = i_hits = i_sec_hits = 0
    b_chars = i_chars = 0
    summary = []
    for q, exp_src, exp_sec in TEST_QUESTIONS:
        b = query(baseline, q, 3)
        i = query(improved, q, 3)
        b_ok = b[0]["source"] == exp_src
        i_ok = i[0]["source"] == exp_src
        sec_ok = i[0]["section"] == exp_sec
        b_hits += b_ok
        i_hits += i_ok
        i_sec_hits += sec_ok
        b_chars += b[0]["chars"]
        i_chars += i[0]["chars"]

        out(f"### Q: {q}")
        out(f"Expected: `{exp_src}` > {exp_sec}\n")
        out("| rank | BASELINE (file) | dist | IMPROVED (chunk) | dist |")
        out("|---|---|---|---|---|")
        for r in range(3):
            out(f"| {r+1} | {b[r]['source']} | {b[r]['distance']:.3f} | "
                f"{i[r]['source']} > {i[r]['section']} | {i[r]['distance']:.3f} |")
        snippet = " ".join(i[0]["text"].split())[:220]
        out(f"\nTop improved chunk text: _{snippet}..._")
        verdict = "RELEVANT" if sec_ok else ("PARTLY RELEVANT (right file, other section)" if i_ok else "NOT RELEVANT")
        out(f"\nAssessment: baseline top-1 {'correct file' if b_ok else 'WRONG file'}, "
            f"context size {b[0]['chars']} chars; improved top-1 **{verdict}**, "
            f"context size {i[0]['chars']} chars.\n")
        summary.append((q, b_ok, i_ok, sec_ok))

    n = len(TEST_QUESTIONS)
    out("## 2. Improvement comparison (section chunking + metadata)\n")
    out("| metric | baseline (file) | improved (chunk) |")
    out("|---|---|---|")
    out(f"| top-1 correct source file | {b_hits}/{n} | {i_hits}/{n} |")
    out(f"| top-1 correct section | n/a (cannot tell) | {i_sec_hits}/{n} |")
    out(f"| avg chars of top-1 context sent to LLM | {b_chars // n} | {i_chars // n} |")
    out(f"| citation granularity | file name | file name + section |\n")

    # --------------------------------------------------------- top-k effect
    out("## 3. Effect of top-K (improved collection)\n")
    out("| K | questions with expected section somewhere in top-K |")
    out("|---|---|")
    for k in (1, 3, 5):
        found = sum(
            any(r["section"] == sec for r in query(improved, q, k))
            for q, _, sec in TEST_QUESTIONS
        )
        out(f"| {k} | {found}/{n} |")
    out("")

    # ---------------------------------------------------- semantic vs keyword
    out("## 4. Semantic search vs exact keyword matching\n")
    for q, exp_sec in SEMANTIC_EXAMPLES:
        kw, words = keyword_search(chunks, q)
        sem = query(improved, q, 1)[0]
        out(f"### Q: {q}")
        out(f"- Keywords used: {sorted(words)}")
        out(f"- Keyword top-1: {kw[0][2]} > {kw[0][1]} (shared words: {kw[0][0]})")
        out(f"- Semantic top-1: {sem['source']} > {sem['section']} (distance {sem['distance']:.3f})")
        out(f"- Expected section: {exp_sec} -> keyword {'OK' if kw[0][1] == exp_sec else 'MISSED'}, "
            f"semantic {'OK' if sem['section'] == exp_sec else 'MISSED'}\n")

    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "part_a_results.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[saved] {OUT_DIR / 'part_a_results.md'}", file=sys.stderr)


if __name__ == "__main__":
    main()
