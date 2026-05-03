import os
import json
import streamlit as st
from sentence_transformers import SentenceTransformer
from endee_client import EndeeClient
from google import genai
from google.genai import types as genai_types
from dotenv import load_dotenv

# ── Environment ─────────────────────────────────────────────────────────────
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
INDEX_NAME = "rag_demo_index"

# ── Page Configuration ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="Endee RAG Assistant",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Premium CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Dark premium background */
.stApp {
    background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%);
    color: #e2e8f0;
}

/* Main container */
.block-container {
    padding-top: 2rem !important;
    max-width: 900px;
}

/* Title gradient */
h1 {
    background: linear-gradient(90deg, #818cf8, #c084fc, #38bdf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 700 !important;
    font-size: 2.2rem !important;
    margin-bottom: 0 !important;
}

/* Subtitle */
.subtitle {
    color: #94a3b8;
    font-size: 0.95rem;
    margin-top: 0.25rem;
    margin-bottom: 1.5rem;
}

/* Answer box */
.answer-box {
    background: linear-gradient(135deg, rgba(129, 140, 248, 0.08), rgba(192, 132, 252, 0.08));
    border: 1px solid rgba(129, 140, 248, 0.3);
    border-radius: 16px;
    padding: 1.5rem 1.75rem;
    margin: 1rem 0;
    color: #f1f5f9;
    font-size: 1rem;
    line-height: 1.75;
    box-shadow: 0 4px 24px rgba(129, 140, 248, 0.1);
}

/* Chunk card */
.chunk-card {
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
    padding: 0.9rem 1.1rem;
    margin-bottom: 0.6rem;
    font-size: 0.875rem;
    color: #cbd5e1;
    transition: border-color 0.2s;
}

.chunk-card:hover {
    border-color: rgba(129, 140, 248, 0.4);
}

/* Category badge */
.badge {
    display: inline-block;
    padding: 0.15rem 0.6rem;
    border-radius: 999px;
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-right: 0.5rem;
    margin-bottom: 0.4rem;
}

.badge-endee     { background: rgba(99, 102, 241, 0.2); color: #a5b4fc; border: 1px solid rgba(99,102,241,0.3); }
.badge-rag       { background: rgba(52, 211, 153, 0.15); color: #6ee7b7; border: 1px solid rgba(52,211,153,0.25); }
.badge-vector_db { background: rgba(251, 146, 60, 0.15); color: #fdba74; border: 1px solid rgba(251,146,60,0.25); }
.badge-algorithms{ background: rgba(236, 72, 153, 0.15); color: #f9a8d4; border: 1px solid rgba(236,72,153,0.25); }
.badge-ai_concepts{ background: rgba(56, 189, 248, 0.15); color: #7dd3fc; border: 1px solid rgba(56,189,248,0.25); }
.badge-general   { background: rgba(148, 163, 184, 0.15); color: #cbd5e1; border: 1px solid rgba(148,163,184,0.25); }

/* Status indicator */
.status-ok  { color: #4ade80; font-weight: 600; }
.status-err { color: #f87171; font-weight: 600; }

/* Chat history entry */
.chat-entry {
    border-left: 3px solid rgba(129, 140, 248, 0.5);
    padding-left: 1rem;
    margin-bottom: 1.5rem;
    background: rgba(255,255,255,0.02);
    border-radius: 0 12px 12px 0;
    padding: 0.75rem 1rem;
}

.chat-query { color: #94a3b8; font-size: 0.8rem; margin-bottom: 0.3rem; }
.chat-answer { color: #e2e8f0; font-size: 0.9rem; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: rgba(15, 15, 26, 0.9);
    border-right: 1px solid rgba(255,255,255,0.06);
}

/* Input styling */
.stTextInput > div > div > input {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(129, 140, 248, 0.3) !important;
    border-radius: 10px !important;
    color: #f1f5f9 !important;
    font-family: 'Inter', sans-serif !important;
}

/* Button */
.stButton > button {
    background: linear-gradient(135deg, #818cf8, #c084fc) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    padding: 0.5rem 2rem !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.85 !important; }

/* Divider */
hr { border-color: rgba(255,255,255,0.06) !important; }

/* Expander */
.streamlit-expanderHeader {
    background: rgba(255,255,255,0.03) !important;
    border-radius: 8px !important;
    color: #94a3b8 !important;
}
</style>
""", unsafe_allow_html=True)


# ── Cached Resources ─────────────────────────────────────────────────────────
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource
def get_endee_client():
    return EndeeClient()


@st.cache_resource
def get_gemini_client():
    if not GEMINI_API_KEY:
        return None
    return genai.Client(api_key=GEMINI_API_KEY)


# ── Helpers ──────────────────────────────────────────────────────────────────
CATEGORY_LABELS = {
    "endee":       "Endee",
    "rag":         "RAG",
    "vector_db":   "Vector DB",
    "algorithms":  "Algorithms",
    "ai_concepts": "AI Concepts",
    "general":     "General",
}

def badge_html(category: str) -> str:
    cls = f"badge-{category}" if category in CATEGORY_LABELS else "badge-general"
    label = CATEGORY_LABELS.get(category, category.title())
    return f'<span class="badge {cls}">{label}</span>'


def parse_meta(raw_meta) -> dict:
    """Safely parse a meta field that may be a dict or JSON string."""
    if isinstance(raw_meta, dict):
        return raw_meta
    try:
        return json.loads(raw_meta)
    except Exception:
        return {"text": str(raw_meta), "category": "general"}


def build_rag_prompt(query: str, chunks: list) -> str:
    context_blocks = []
    for i, chunk in enumerate(chunks, 1):
        meta = parse_meta(chunk.get("meta", "{}"))
        text = meta.get("text", "")
        cat = meta.get("category", "general")
        context_blocks.append(f"[{i}] ({CATEGORY_LABELS.get(cat, cat)}) {text}")

    context = "\n".join(context_blocks)
    return f"""You are a knowledgeable AI assistant specializing in vector databases, RAG pipelines, and AI search systems.

Use ONLY the following retrieved context to answer the user's question. If the context does not contain enough information, say so honestly — do not hallucinate.

Retrieved Context:
{context}

User Question: {query}

Provide a clear, concise, and accurate answer based on the context above. Use markdown formatting where helpful (bullet points, bold terms). If multiple context chunks are relevant, synthesize them into a cohesive answer."""


def synthesize_answer(gemini_client, prompt: str) -> str:
    """Call Gemini 2.0 Flash and return the generated text."""
    try:
        response = gemini_client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt,
            config=genai_types.GenerateContentConfig(
                temperature=0.2,
                max_output_tokens=1024,
            ),
        )
        return response.text
    except Exception as e:
        return f"⚠️ Gemini generation failed: {e}"


# ── Session State Init ───────────────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of {"query": str, "answer": str, "chunks": list}


# ── Load Models ──────────────────────────────────────────────────────────────
try:
    embed_model = load_embedding_model()
    endee_client = get_endee_client()
    gemini_model = get_gemini_client()
except Exception as e:
    st.error(f"❌ Failed to initialize resources: {e}")
    st.stop()

endee_alive = endee_client.is_alive()
gemini_ready = gemini_model is not None


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    st.markdown("---")

    # Connection status
    if endee_alive:
        st.markdown('<p class="status-ok">🟢 Endee Connected</p>', unsafe_allow_html=True)
    else:
        st.markdown('<p class="status-err">🔴 Endee Offline</p>', unsafe_allow_html=True)
        st.caption("Run `./run.sh` to start Endee, then `python ingest.py`.")

    if gemini_ready:
        st.markdown('<p class="status-ok">🟢 Gemini Flash Ready</p>', unsafe_allow_html=True)
    else:
        st.markdown('<p class="status-err">🔴 Gemini Key Missing</p>', unsafe_allow_html=True)
        st.caption("Set GEMINI_API_KEY in your .env file.")

    st.markdown("---")

    st.markdown("### 🔍 Search Options")
    k_results = st.slider("Retrieved chunks (k)", min_value=1, max_value=10, value=4,
                          help="How many chunks to retrieve from Endee before sending to Gemini")

    all_categories = list(CATEGORY_LABELS.keys())
    selected_categories = st.multiselect(
        "Filter by category",
        options=all_categories,
        default=all_categories,
        format_func=lambda c: CATEGORY_LABELS.get(c, c),
        help="Only retrieve chunks from these categories",
    )

    st.markdown("---")
    st.markdown("### 📚 Knowledge Base")
    st.caption("54 chunks across 5 topic areas:")
    for cat, label in CATEGORY_LABELS.items():
        if cat != "general":
            st.caption(f"• {label}")

    st.markdown("---")
    if st.button("🗑️ Clear Chat History"):
        st.session_state.chat_history = []
        st.rerun()

    st.markdown("---")
    st.markdown("### ℹ️ Models")
    st.caption("**Embedder:** all-MiniLM-L6-v2 (384d)")
    st.caption("**LLM:** Gemini 2.0 Flash")
    st.caption("**Vector DB:** Endee (HNSW, int16)")


# ── Main UI ──────────────────────────────────────────────────────────────────
st.markdown("# 🔍 Endee RAG Assistant")
st.markdown('<p class="subtitle">Semantic search + AI answer synthesis powered by Endee vector database & Google Gemini Flash</p>', unsafe_allow_html=True)

if not endee_alive:
    st.warning("⚠️ Endee is not running. Start it with `./run.sh`, then run `python ingest.py` to populate the index.")

st.markdown("---")

# ── Query Input ──────────────────────────────────────────────────────────────
col1, col2 = st.columns([5, 1])
with col1:
    query = st.text_input(
        "Ask anything about vector databases, RAG, Endee, or AI search:",
        placeholder="e.g. How does HNSW work? / What is hybrid search? / How do I deploy Endee?",
        key="query_input",
        label_visibility="collapsed",
    )
with col2:
    search_clicked = st.button("Search 🔍", use_container_width=True)


# ── Search & Generate ────────────────────────────────────────────────────────
if search_clicked and query.strip():
    if not endee_alive:
        st.error("❌ Endee is offline — cannot search. Start Endee and re-run `ingest.py`.")
    else:
        with st.spinner("🧠 Embedding query and searching Endee..."):
            try:
                query_vector = embed_model.encode(query).tolist()
                raw_results = endee_client.search(INDEX_NAME, query_vector, k=k_results * 2)

                # Filter by selected categories
                filtered = []
                for res in raw_results:
                    meta = parse_meta(res.get("meta", "{}"))
                    if meta.get("category", "general") in selected_categories:
                        filtered.append(res)
                    if len(filtered) >= k_results:
                        break
                chunks = filtered if filtered else raw_results[:k_results]

            except Exception as e:
                st.error(f"❌ Search failed: {e}")
                st.code("Make sure Endee is running and you've run: python ingest.py")
                st.stop()

        # ── LLM Synthesis ─────────────────────────────────────────────────
        with st.spinner("✨ Synthesizing answer with Gemini Flash..."):
            if gemini_ready:
                prompt = build_rag_prompt(query, chunks)
                answer = synthesize_answer(gemini_model, prompt)
            else:
                answer = "⚠️ Gemini API key not configured. Add GEMINI_API_KEY to your .env file."

        # ── Store in history ───────────────────────────────────────────────
        st.session_state.chat_history.insert(0, {
            "query": query,
            "answer": answer,
            "chunks": chunks,
        })


# ── Display Chat History ─────────────────────────────────────────────────────
if st.session_state.chat_history:
    for idx, entry in enumerate(st.session_state.chat_history):
        # ── Answer ────────────────────────────────────────────────────────
        with st.container():
            st.markdown(f"**🔎 Q:** {entry['query']}")
            st.markdown(f'<div class="answer-box">{entry["answer"]}</div>', unsafe_allow_html=True)

            # ── Retrieved Chunks ──────────────────────────────────────────
            with st.expander(f"📄 View {len(entry['chunks'])} retrieved source chunks", expanded=(idx == 0)):
                if not entry["chunks"]:
                    st.info("No chunks retrieved.")
                else:
                    for chunk_idx, res in enumerate(entry["chunks"]):
                        meta = parse_meta(res.get("meta", "{}"))
                        text = meta.get("text", "No text found.")
                        category = meta.get("category", "general")
                        score = res.get("distance", res.get("score", res.get("similarity", "N/A")))
                        score_str = f"{score:.4f}" if isinstance(score, float) else str(score)

                        st.markdown(
                            f'<div class="chunk-card">'
                            f'{badge_html(category)}'
                            f'<span style="color:#64748b; font-size:0.72rem; float:right;">score: {score_str}</span>'
                            f'<br style="clear:both;"/>'
                            f'<span>{text}</span>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

            if idx < len(st.session_state.chat_history) - 1:
                st.markdown("---")

else:
    # ── Empty State ────────────────────────────────────────────────────────
    st.markdown("""
    <div style="text-align:center; padding:3rem 1rem; color:#475569;">
        <div style="font-size:3rem; margin-bottom:1rem;">🔍</div>
        <h3 style="color:#64748b; font-weight:500;">Ask your first question</h3>
        <p style="font-size:0.9rem;">
            Try: <em>"What is HNSW?"</em> &nbsp;|&nbsp; 
            <em>"How does RAG reduce hallucinations?"</em> &nbsp;|&nbsp;
            <em>"What quantization types does Endee support?"</em>
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 💡 How It Works")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        **1️⃣ Embed**  
        Your query is converted to a 384-dim vector using `all-MiniLM-L6-v2`
        """)
    with col2:
        st.markdown("""
        **2️⃣ Retrieve**  
        Endee's HNSW index finds the most semantically similar knowledge chunks
        """)
    with col3:
        st.markdown("""
        **3️⃣ Generate**  
        Gemini Flash synthesizes a grounded answer from the retrieved context
        """)
