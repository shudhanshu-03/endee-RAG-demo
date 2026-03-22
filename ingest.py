import sys
import json
from sentence_transformers import SentenceTransformer
from endee_client import EndeeClient

def main():
    print("Loading SentenceTransformer model ('all-MiniLM-L6-v2')...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    
    # Read sample data
    with open("sample_data.txt", "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    print(f"Loaded {len(lines)} documents from sample_data.txt")

    # Connect to Endee
    client = EndeeClient()
    index_name = "rag_demo_index"
    dim = 384 # all-MiniLM-L6-v2 output dimension

    # Create index
    print(f"Creating index '{index_name}' with dimension {dim}...")
    success = client.create_index(index_name, dim=dim)
    if not success:
        print("Failed to connect to Endee or create index. Is Endee running on port 8080?")
        sys.exit(1)

    print("Generating embeddings and preparing payload...")
    vectors = []
    # Embed each line
    embeddings = model.encode(lines)
    for i, (text, emb) in enumerate(zip(lines, embeddings)):
        doc_id = f"doc_{i}"
        # We store the raw text in the 'meta' field as a JSON string
        meta_json = json.dumps({"text": text})
        vectors.append({
            "id": doc_id,
            "vector": emb.tolist(),
            "meta": meta_json
        })

    print(f"Inserting {len(vectors)} vectors into Endee...")
    try:
        client.insert_vectors(index_name, vectors)
        print("✅ Ingestion complete. You can now run the Streamlit app!")
    except Exception as e:
        print(f"❌ Failed to insert vectors: {e}")

if __name__ == "__main__":
    main()
