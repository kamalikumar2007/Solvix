# app.py
import streamlit as st
import fitz  # PyMuPDF
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import openai
import os

# -------------------------------
# 🔧 Config LM Studio (local LLM)
# -------------------------------
openai.api_base = "http://localhost:1234/v1"  # LM Studio server
openai.api_key = "not-needed"  # Dummy key (LM Studio ignores it)

# -------------------------------
# 📖 Helper Functions
# -------------------------------
def extract_text_from_pdf(pdf_files):
    """Extract text from multiple PDF files."""
    text = ""
    for pdf_file in pdf_files:
        doc = fitz.open(stream=pdf_file.read(), filetype="pdf")
        for page in doc:
            text += page.get_text("text") + "\n"
    return text

def chunk_text(text, chunk_size=500, overlap=50):
    """Split text into overlapping chunks."""
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

def build_faiss_index(chunks, embedder):
    """Build FAISS index from text chunks."""
    embeddings = embedder.encode(chunks, convert_to_numpy=True)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index, embeddings

def search_faiss(query, index, chunks, embedder, top_k=3):
    """Retrieve top-k similar chunks for a query."""
    query_vec = embedder.encode([query], convert_to_numpy=True)
    D, I = index.search(query_vec, top_k)
    return [chunks[i] for i in I[0]]

def generate_answer(query, context, model="granite-3.3-2b-instruct"):
    """Use LM Studio to generate answer from context."""
    prompt = f"""You are StudyMate, an academic assistant. 
Answer the question using ONLY the provided context. 
If the answer is not in the context, say you don't know. 

Context:
{context}

Question: {query}
Answer:"""

    response = openai.ChatCompletion.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=500
    )
    return response["choices"][0]["message"]["content"]

# -------------------------------
# 🎨 Streamlit UI
# -------------------------------
st.set_page_config(page_title="📚 StudyMate", layout="wide")
st.title("📚 StudyMate – AI Academic Assistant")

st.sidebar.header("Upload PDFs")
uploaded_files = st.sidebar.file_uploader(
    "Upload one or more PDFs", type="pdf", accept_multiple_files=True
)

if uploaded_files:
    with st.spinner("Extracting and indexing PDFs..."):
        # Extract text
        text = extract_text_from_pdf(uploaded_files)

        # Chunking
        chunks = chunk_text(text)

        # Embeddings
        embedder = SentenceTransformer("all-MiniLM-L6-v2")
        index, _ = build_faiss_index(chunks, embedder)

    st.success("✅ PDFs indexed successfully! You can now ask questions.")

    query = st.text_input("❓ Ask a question about your documents:")
    if query:
        with st.spinner("Searching and generating answer..."):
            # Retrieve relevant chunks
            retrieved_chunks = search_faiss(query, index, chunks, embedder)

            # Prepare context
            context = "\n".join(retrieved_chunks)

            # Generate answer
            answer = generate_answer(query, context)

        st.subheader("🤖 Answer")
        st.write(answer)

        with st.expander("📖 Retrieved Context"):
            st.write(context)

else:
    st.info("⬅️ Upload one or more PDF documents to get started.")
