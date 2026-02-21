import os
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama


# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="C++ RAG Chatbot", layout="wide")
st.title("💬 C++ RAG ChatBot")


# ---------------- ENV ----------------
load_dotenv()


# ---------------- VECTOR STORE ----------------
@st.cache_resource
def load_vector_store():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(base_dir, "cpp_introduction.txt")

    if not os.path.exists(file_path):
        st.error("❌ cpp_introduction.txt not found!")
        st.stop()

    loader = TextLoader(file_path, encoding="utf-8")
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=20
    )

    final_docs = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    db = FAISS.from_documents(final_docs, embeddings)
    return db


# ---------------- LOAD DB & MODEL ----------------
db = load_vector_store()
llm = Ollama(model="gemma2:2b")


# ---------------- CHAT UI ----------------
query = st.text_input("Ask a question about C++")

if query:
    with st.spinner("Thinking... 🤔"):
        docs = db.similarity_search(query, k=3)

        context = "\n\n".join([doc.page_content for doc in docs])

        prompt = f"""
You are a helpful C++ assistant.
Answer the question using ONLY the context below.

Context:
{context}

Question:
{query}

Answer:
"""

        response = llm.invoke(prompt)

    st.subheader("✅ Answer")
    st.write(response)