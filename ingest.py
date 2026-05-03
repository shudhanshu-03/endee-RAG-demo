import sys
sys.stdout.reconfigure(encoding='utf-8')
import json
import argparse
from sentence_transformers import SentenceTransformer
from endee_client import EndeeClient

INDEX_NAME = "rag_demo_index"
DIM = 384  # all-MiniLM-L6-v2 output dimension
KB_FILE = "knowledge_base.txt"
BATCH_SIZE = 20  # insert in batches to avoid large payloads


def load_knowledge_base(filepath: str):
    """
    Parse knowledge_base.txt. Each line: CATEGORY|Text content
    Returns list of {"category": str, "text": str, "source": str}
    Skips blank lines and comment lines starting with #.
    """
    docs = []
    with open(filepath, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if "|" in line:
                category, text = line.split("|", 1)
                docs.append({
                    "category": category.strip(),
                    "text": text.strip(),
                    "source": filepath,
                })
            else:
                # Fallback: no category prefix → general
                docs.append({
                    "category": "general",
                    "text": line,
                    "source": filepath,
                })
    return docs


def batch_insert(client: EndeeClient, index_name: str, vectors: list):
    """Insert vectors in batches with progress reporting."""
    total = len(vectors)
    for start in range(0, total, BATCH_SIZE):
        batch = vectors[start: start + BATCH_SIZE]
        success = client.insert_vectors(index_name, batch)
        end = min(start + BATCH_SIZE, total)
        status = "✅" if success else "❌"
        print(f"  {status} Batch {start + 1}-{end} / {total}")
        if not success:
            print("  ⚠️  Batch failed — check Endee logs.")


def main():
    parser = argparse.ArgumentParser(description="Ingest knowledge base into Endee vector index.")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Drop and recreate the index before ingesting (clears existing data).",
    )
    parser.add_argument(
        "--kb", default=KB_FILE,
        help=f"Path to the knowledge base file (default: {KB_FILE})",
    )
    args = parser.parse_args()

    # ── Connect to Endee ────────────────────────────────────────────────
    print("\n🔗 Connecting to Endee...")
    client = EndeeClient()
    if not client.is_alive():
        print("❌ Cannot reach Endee at http://localhost:8080.")
        print("   → Make sure Endee is running: ./run.sh")
        sys.exit(1)
    print("✅ Endee is reachable.\n")

    # ── Optionally reset index ───────────────────────────────────────────
    if args.reset:
        print(f"🗑️  --reset flag detected. Deleting index '{INDEX_NAME}'...")
        client.delete_index(INDEX_NAME)

    # ── Create index ─────────────────────────────────────────────────────
    print(f"📦 Creating index '{INDEX_NAME}' (dim={DIM}, cosine, int16)...")
    success = client.create_index(INDEX_NAME, dim=DIM, space_type="cosine", precision="int16")
    if not success:
        print("❌ Failed to create index. Aborting.")
        sys.exit(1)

    # ── Load knowledge base ──────────────────────────────────────────────
    print(f"\n📖 Loading knowledge base from '{args.kb}'...")
    docs = load_knowledge_base(args.kb)
    print(f"   Loaded {len(docs)} chunks across categories: "
          f"{sorted(set(d['category'] for d in docs))}\n")

    # ── Embed ────────────────────────────────────────────────────────────
    print("🧠 Loading embedding model (all-MiniLM-L6-v2)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    print("⚙️  Generating embeddings...")
    texts = [d["text"] for d in docs]
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=32)

    # ── Build vector payloads ────────────────────────────────────────────
    vectors = []
    for i, (doc, emb) in enumerate(zip(docs, embeddings)):
        meta = {
            "text": doc["text"],
            "category": doc["category"],
            "source": doc["source"],
            "chunk_id": i,
        }
        vectors.append({
            "id": f"chunk_{i}",
            "vector": emb.tolist(),
            "meta": json.dumps(meta),
        })

    # ── Insert ───────────────────────────────────────────────────────────
    print(f"\n📤 Inserting {len(vectors)} vectors into Endee (batch size={BATCH_SIZE})...")
    batch_insert(client, INDEX_NAME, vectors)

    print(f"\n🎉 Ingestion complete! {len(vectors)} chunks indexed.")
    print("   → Run the app:  streamlit run app.py\n")


if __name__ == "__main__":
    main()
