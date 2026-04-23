import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings # Updated import
from langchain_community.vectorstores import FAISS

def ingest_docs(file_path: str):
    # 1. Load the Document
    loader = PyPDFLoader(file_path)
    raw_documents = loader.load()
    
    # 2. Split into Chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=150
    )
    documents = text_splitter.split_documents(raw_documents)
    
    # 3. Use Local Hugging Face Embeddings
    # This runs entirely on our CPU/GPU—no API key needed.
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    embeddings = HuggingFaceEmbeddings(model_name=model_name)
    
    print(f"Creating vector store for {len(documents)} chunks using {model_name}...")
    vector_store = FAISS.from_documents(documents, embeddings)
    
    # 4. Save locally
    vector_store.save_local("faiss_index")
    print("Ingestion complete. Local index saved.")

if __name__ == "__main__":
    # Put your PDF file name here
    ingest_docs("my_document.pdf")