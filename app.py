import streamlit as st
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chat_models import init_chat_model
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import LLMChain
import os
from dotenv import load_dotenv
load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")
st.title("Text Book RAG")

def load_vector_store(persist_path="./chroma_db"):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vector_store = Chroma(persist_directory=persist_path, embedding_function=embeddings)
    return vector_store

query = st.text_input("Enter your query")
if query:
    vectordb = load_vector_store()
    retriever = vectordb.as_retriever()
    llm =  init_chat_model("google_genai:gemini-2.5-flash-lite")
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template="""
        You are a helpful teacher. Given the following Content from textbook as text, 
        answer the question in detail.

        Context:
        {context}

        Question:
        {question}

        Ensure if the answer is not found in context, Reply I dont know the answer.

        Answer:"""
    )
    chain = prompt | llm 
    relevant_docs = retriever.invoke(query)
    context = "\n".join([doc.page_content for doc in relevant_docs])
    answer = chain.invoke({"context": context, "question": query})
    st.subheader("Generated Answer:")
    st.write(answer.content)