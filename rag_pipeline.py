import os
from typing import Any, Dict, List, Optional

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from system_prompt import prompt as system_prompt


DEFAULT_VECTOR_DB_PATH = "faiss_index"
DEFAULT_EMBEDDINGS_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_LLM_MODEL = "llama-3.3-70b-versatile"


def load_embedding_model(model_name: str = DEFAULT_EMBEDDINGS_MODEL) -> HuggingFaceEmbeddings:
    """Create and return the embedding model.

    Parameters
    - model_name: HF model id to use for embeddings
    """
    return HuggingFaceEmbeddings(model_name=model_name, encode_kwargs={"normalize_embeddings": True})


def load_vector_db(
    embeddings: HuggingFaceEmbeddings,
    path: str = DEFAULT_VECTOR_DB_PATH,
) -> FAISS:
    """Load a FAISS vector database from disk.

    Raises FileNotFoundError if the index is missing.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Vector database not found at {path}.")
    return FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)


def build_llm(
    groq_api_key: Optional[str] = None,
    model_name: str = DEFAULT_LLM_MODEL,
    temperature: float = 0.5,
) -> ChatGroq:
    """Instantiate the Groq chat model.

    Reads GROQ_API_KEY from the environment if not provided.
    """
    api_key = groq_api_key or os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is not set. Provide it or set the env var.")
    return ChatGroq(groq_api_key=api_key, model_name=model_name, temperature=temperature)


def build_document_chain(llm: ChatGroq, prompt=system_prompt):
    """Create the documents chain with the provided prompt and LLM."""
    return create_stuff_documents_chain(llm, prompt)


def build_retrieval_chain(
    vector_db_path: str = DEFAULT_VECTOR_DB_PATH,
    k: int = 5,
    embeddings_model_name: str = DEFAULT_EMBEDDINGS_MODEL,
    groq_api_key: Optional[str] = None,
    llm_model: str = DEFAULT_LLM_MODEL,
    temperature: float = 0.1,
    prompt=system_prompt,
):
    """Build and return a complete retrieval chain for RAG.

    This constructs embeddings, loads the FAISS index, creates a retriever,
    instantiates the LLM, and wires it together using the provided prompt.
    """
    embeddings = load_embedding_model(embeddings_model_name)
    vector_db = load_vector_db(embeddings, vector_db_path)
    retriever = vector_db.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": k,
            "fetch_k": max(20, k * 4),
            "lambda_mult": 0.5,
        },
    )

    llm = build_llm(groq_api_key=groq_api_key, model_name=llm_model, temperature=temperature)
    document_chain = build_document_chain(llm, prompt)
    return create_retrieval_chain(retriever, document_chain)


def answer_question(
    retrieval_chain,
    question: str,
    chat_history: Optional[List[Any]] = None,
) -> Dict[str, Any]:
    """Invoke the retrieval chain with a question and optional chat history.

    Returns the raw response dict from the chain (includes "answer" and potentially other keys).
    """
    payload: Dict[str, Any] = {"input": question}
    if chat_history is not None:
        payload["chat_history"] = chat_history
    return retrieval_chain.invoke(payload)