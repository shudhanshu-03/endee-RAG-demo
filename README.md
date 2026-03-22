# Endee RAG Application Demo 🔍

This is a complete Retrieval-Augmented Generation (RAG) prototype built using **Endee** — a high-performance open-source vector database. 

## 📖 Project Overview and Problem Statement

Vector databases are essential to modern AI workflows because they provide the "long-term memory" required by large language models (LLMs). This project demonstrates a core AI use case: **Semantic Search and Retrieval (RAG)**.

By converting textual knowledge into dense numerical vectors (embeddings), we can search our database by *meaning* rather than exact keyword match.

### 🏗️ System Design and Technical Approach

1. **Document Embedding**: We use the local `sentence-transformers` library (`all-MiniLM-L6-v2`) to parse documents and generate 384-dimensional dense vectors representing the semantics of the text. No external API keys are needed!
2. **Vector Storage (Endee DB)**: We utilize Endee's HTTP API to maintain a collection of these vectors.
3. **Endee Client Wrapper (`endee_client.py`)**: A lightweight Python REST API wrapper tailored to Endee's `/api/v1/index/create`, `/api/v1/index/<name>/vector/insert`, and `/api/v1/index/<name>/search` endpoints.
4. **Interactive Dashboard (`app.py`)**: A Streamlit web application where users can ask natural language questions. The app embeds the query in real-time and searches the Endee database for the top-3 most matching document chunks.

### ⚡ How Endee is Used

- **Creation**: The ingestion script initializes an index `rag_demo_index` configured for 384 dimensions and cosine similarity.
- **Insertion**: Raw text chunks are embedded and pushed to Endee, alongside their original text stored in the `meta` field.
- **Retrieval Engine**: When a user queries, Endee quickly locates the Nearest Neighbors in the vector space, returning the semantic source texts seamlessly to the UI.

---

## 🚀 Setup and Execution Instructions

### Prerequisites

1. **Endee Server**: Ensure you have Endee running locally on port `8080`.
   * Follow the main Endee repository's instructions to run via Docker or `./run.sh`.
2. **Python 3.8+**

### 1. Install Dependencies

Set up a virtual environment and install the required Python packages:

```bash
python -m venv venv
# On Windows
venv\Scripts\activate
# On Mac/Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Ingest Data

Populate your Endee vector database with the sample knowledge base.
This script embeds the lines in `sample_data.txt` and inserts them via the Endee API.

```bash
python ingest.py
```

*Expected Output*: "✅ Ingestion complete. You can now run the Streamlit app!"

### 3. Run the Application

Launch the interactive Streamlit Q&A UI.

```bash
streamlit run app.py
```

A browser window will open at `http://localhost:8501`. Type a question like *"What is Endee built in?"* or *"What is RAG?"* to test the retrieval capabilities. 

Enjoy your blazingly fast Semantic Search powered by Endee! 🔥
