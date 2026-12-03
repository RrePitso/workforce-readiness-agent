import os
import chromadb

POLICY_DIR = "data/policies"
client = chromadb.PersistentClient(path="chroma_db")


def split_into_chunks(text):
    """Split a policy file into small pieces (by blank lines, else by lines)."""
    chunks = [c.strip() for c in text.split("\n\n") if c.strip()]
    if len(chunks) < 3:
        chunks = [c.strip() for c in text.split("\n") if c.strip()]
    return chunks


def build_index():
    """Read every policy file and store its pieces in ChromaDB."""
    try:
        client.delete_collection("policies")
    except Exception:
        pass
    collection = client.create_collection("policies")

    ids, documents, metadatas = [], [], []
    for filename in sorted(os.listdir(POLICY_DIR)):
        if not filename.endswith(".txt"):
            continue
        with open(os.path.join(POLICY_DIR, filename), encoding="utf-8") as f:
            for i, chunk in enumerate(split_into_chunks(f.read())):
                ids.append(f"{filename}-{i}")
                documents.append(chunk)
                metadatas.append({"source": filename})

    collection.add(ids=ids, documents=documents, metadatas=metadatas)
    return len(ids)


def search_policies(question: str, n_results: int = 5) -> list:
    """Return the policy pieces most relevant to the question, with their source file."""
    try:
        collection = client.get_collection("policies")
    except Exception:
        # The index isn't in the repo, so build it the first time it's needed.
        build_index()
        collection = client.get_collection("policies")

    results = collection.query(query_texts=[question], n_results=n_results)
    return [
        {"source": meta["source"], "text": doc}
        for doc, meta in zip(results["documents"][0], results["metadatas"][0])
    ]


if __name__ == "__main__":
    print("Indexed pieces:", build_index())