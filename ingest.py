import os
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
load_dotenv()

DATA_PATH = "data"
DB_PATH = "chroma_db"

def create_vector_db():
    print("Starting ingestion process...")
    if not os.path.exists(DATA_PATH):
        print(f"Error: Data directory '{DATA_PATH}' not found.")
        print(f"Please create a '{DATA_PATH}' directory and add your PDF files.")
        return
    loader = DirectoryLoader(
        DATA_PATH, 
        glob="*.pdf", 
        loader_cls=PyPDFLoader,
        show_progress=True,
        use_multithreading=True
    )
    
    print("Loading documents...")
    documents = loader.load()
    
    if not documents:
        print(f"No PDF documents found in '{DATA_PATH}'.")
        print("Aborting ingestion.")
        return

    print(f"Loaded {len(documents)} document pages.")

    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    print("Splitting documents into chunks...")
    chunks = text_splitter.split_documents(documents)
    print(f"Split documents into {len(chunks)} chunks.")

    # Initialize embedding model
    print("Initializing embedding model...")
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

    # Create and persist the vector store
    print("Creating vector store... This may take a while.")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_PATH
    )

    print(f"\nSuccessfully created vector store at '{DB_PATH}'.")
    print("You can now run the Streamlit app: `streamlit run app.py`")

if __name__ == "__main__":
    create_vector_db()