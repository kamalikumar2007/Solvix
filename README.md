# 📚 StudyMate – AI Academic Assistant

StudyMate is a local Retrieval-Augmented Generation (RAG) web application that lets you upload one or more PDF documents and ask questions answered strictly from your study material—running 100% locally with **LM Studio**, **FAISS**, **SentenceTransformers**, and **Streamlit**.

## ✨ Features
- **Multi-PDF Upload**: Upload and index multiple PDF documents directly from the sidebar.
- **Semantic Retrieval**: Splits documents into overlapping 500-word chunks, embeds them with `all-MiniLM-L6-v2`, and retrieves the top-3 relevant passages using FAISS (`IndexFlatL2`).
- **Context-Grounded Answers**: Uses a local LLM served via LM Studio (`granite-3.3-2b-instruct` by default) instructed to answer only from retrieved document context.
- **Transparent Sources**: Displays the retrieved context passages alongside each answer in an expandable panel.

## 🛠️ Tech Stack
- **Frontend**: Streamlit
- **PDF Parsing**: PyMuPDF (`fitz`)
- **Embeddings**: `sentence-transformers` (`all-MiniLM-L6-v2`)
- **Vector Store**: FAISS (`faiss-cpu`)
- **Local LLM Server**: LM Studio (OpenAI-compatible local endpoint at `http://localhost:1234/v1`)

## 🚀 Getting Started

### Prerequisites
1. Python 3.9+
2. [LM Studio](https://lmstudio.ai/) running a local server on port `1234` with `granite-3.3-2b-instruct` loaded (or update the `model` parameter in `app.py`).

### Installation & Run
```bash
pip install -r requirements.txt
streamlit run app.py
```
