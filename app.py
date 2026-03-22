import streamlit as st
import json
from sentence_transformers import SentenceTransformer
from endee_client import EndeeClient

# Streamlit Page Config
st.set_page_config(page_title="Endee RAG Demo", page_icon="🔍", layout="centered")

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_resource
def get_endee_client():
    return EndeeClient()

st.title("Endee RAG Application Demo 🔍")
st.markdown("""
This is a **Retrieval-Augmented Generation (RAG)** prototype powered by the **Endee Vector Database**.  
Type a query below, and the system will convert your query into an embedding and search Endee for the most relevant context.
""")

try:
    model = load_embedding_model()
    client = get_endee_client()
except Exception as e:
    st.error(f"Failed to load models or connect to Endee: {e}")
    st.stop()

query = st.text_input("Ask a question about Endee (e.g. 'What is Endee built in?'):")
INDEX_NAME = "rag_demo_index"

if st.button("Search") and query:
    with st.spinner("Embedding query and searching Endee..."):
        try:
            # 1. Embed query
            query_vector = model.encode(query).tolist()
            
            # 2. Search Endee
            results = client.search(INDEX_NAME, query_vector, k=3)
            
            st.success("Retrieved results successfully!")
            st.markdown("### Top Retrieved Contexts")
            
            # 3. Parse and Display results
            # The result format might come as a list of dicts directly, or inside a key.
            # We handle it defensively.
            docs = []
            if isinstance(results, list):
                docs = results
            elif isinstance(results, dict):
                # Perhaps it's under 'results' or 'data' or similar
                docs = results.get("results", results.get("data", [results]))
            
            if not docs:
                st.info("No matching contexts found or empty index.")
            else:
                for idx, res in enumerate(docs):
                    # Check common score/distance property names
                    score = res.get("distance", res.get("score", res.get("similarity", "N/A")))
                    
                    # Parse metadata
                    meta_str = res.get("meta", "{}")
                    text = "No text provided."
                    
                    if isinstance(meta_str, dict):
                        text = meta_str.get("text", str(meta_str))
                    else:
                        try:
                            meta = json.loads(meta_str)
                            text = meta.get("text", meta_str)
                        except json.JSONDecodeError:
                            text = str(meta_str)
                    
                    with st.expander(f"Result {idx+1} (Score: {score})", expanded=True):
                        st.write(text)
                
                st.info("💡 In a full RAG system, the contexts retrieved above would be fed as a prompt into an LLM (like GPT-4 or Llama) to synthesize a direct answer.")

        except Exception as e:
            st.error(f"Search failed: {e}")
            st.code("Make sure Endee is running and you have run ingest.py first!")

