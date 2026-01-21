import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

DATA_PATH = "DATA"
VECTOR_DB_PATH = "faiss_index"

def create_vector_database():
    """
    Loads PDF documents from the DATA_PATH, splits them into chunks,
    generates embeddings, and stores them in a FAISS vector database.
    """
    if not os.path.exists(DATA_PATH):
        print(f"Error: The DATA directory '{DATA_PATH}' does not exist.")
        print("Please create it and place your PDF files inside.")
        return

    print(f"Loading documents from {DATA_PATH}...")
    try:
        loader = PyPDFDirectoryLoader(DATA_PATH)
        documents = loader.load()
        if not documents:
            print(f"No PDF documents found in {DATA_PATH}. Please add some PDFs.")
            return
        print(f"Loaded {len(documents)} documents.")
    except Exception as e:
        print(f"Error loading documents: {e}")
        return

    print("Splitting documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        add_start_index=True,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks.")

    print("Loading embedding model...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        encode_kwargs={"normalize_embeddings": True},
    )
    print("Embedding model loaded.")

    print("Creating FAISS vector database...")
    db = FAISS.from_documents(chunks, embeddings)
    print("FAISS vector database created.")

    print(f"Saving vector database to {VECTOR_DB_PATH}...")
    db.save_local(VECTOR_DB_PATH)
    print("Vector database saved successfully!")

if __name__ == "__main__":
    create_vector_database()