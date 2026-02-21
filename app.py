#step 1
import os
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

st.set_page_config(page_title="C++ RAG", page_icon="💬")
st.title("💬 C++ RAG ChatBot")
st.write("Ask any question related to C++ introduction!!")

#step 2:load env variable
load_dotenv()

#step 3:catch document loadding
#step 4: load document
@st.cache_resource
def load_vector_store():
    loader = TextLoader("C++_Introduction.txt", encoding="utf-8")
    documents = loader.load()

    #step 5: split text
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=20
    )
    final_documents = text_splitter.split_documents(documents)

    #step 5: embeddings
    embedding = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    #step 6: create FAISS vector store
    db = FAISS.from_documents(final_documents, embedding)
    return db

db = load_vector_store()

query = st.text_input("Enter your question of C++:")
if query:
    document = db.similarity_search(query, k=3)
    st.subheader("Retrieved context")
    for i, doc in enumerate(document):
        st.markdown(f"**Result : {i+1} :**")
        st.write(doc.page_content)