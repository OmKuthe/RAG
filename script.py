import os
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate


st.set_page_config(page_title="C++ RAG", layout="wide")
st.title("💬 C++ RAG ChatBot")
st.write("Ask any question related to C++ introduction!!")

load_dotenv()

# Initialize LLM
llm = OllamaLLM(model="gemma2:2b")

# Prompt Template
RAG_PROMPT = """
Answer the question based only on the following context. 
If the answer is not in the context, say "I don't know".

Context:
{context}

Question: {question}

Answer:
"""

@st.cache_resource
def load_vector_store():
    loader = TextLoader("C++_Introduction.txt", encoding="utf-8")
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=20
    )
    final_documents = text_splitter.split_documents(documents)

    embedding = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    db = FAISS.from_documents(final_documents, embedding)
    return db


db = load_vector_store()

query = st.text_input("Enter your query:")

if query:
    # Retrieval
    documents = db.similarity_search(query, k=3)

    st.subheader("Retrieved context")
    context_text = ""
    for i, doc in enumerate(documents):
        st.markdown(f"**Result {i+1}:**")
        st.write(doc.page_content)
        context_text += doc.page_content + "\n\n"

    # Generation
    with st.spinner("Generating answer..."):
        prompt = ChatPromptTemplate.from_template(RAG_PROMPT)
        formatted_prompt = prompt.format(context=context_text, question=query)
        response = llm.invoke(formatted_prompt)

    st.subheader("AI Response")
    st.write(response)