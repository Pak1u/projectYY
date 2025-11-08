# rag_engine.py
import os
from dotenv import load_dotenv
from typing import Tuple, Callable

from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from langchain.retrievers import EnsembleRetriever, BM25Retriever
from langchain.prompts import PromptTemplate

load_dotenv()
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

# Path to your FAISS database
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_LOCAL_PATH = os.path.join(BASE_DIR, "database", "faiss_db_FULL2")  # FAISS DB folder

# -----------------------
# Load FAISS vectorstore
# -----------------------
def load_vectorstore() -> FAISS:
    from langchain_huggingface import HuggingFaceEmbeddings
    print("🔹 Loading sentence transformer embeddings for FAISS...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    print(f"🔹 Loading FAISS vectorstore from {DB_LOCAL_PATH}...")
    vector_store = FAISS.load_local(DB_LOCAL_PATH, embeddings, allow_dangerous_deserialization=True)
    print("✅ FAISS vectorstore loaded.")
    return vector_store

# -----------------------
# Build hybrid RetrievalQA chain
# -----------------------
def build_qa_chain(vector_store: FAISS) -> Tuple[RetrievalQA, Callable[[str], None]]:
    """
    Returns:
      - RetrievalQA chain
      - Logger function to print top 3 semantic matches
    """
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.2,
        groq_api_key=os.getenv("GROQ_API_KEY")
    )

    # Hybrid retriever: semantic + keyword
    semantic_retriever = vector_store.as_retriever(search_kwargs={"k": 10})
    keyword_retriever = BM25Retriever.from_documents(vector_store.docstore._dict.values())
    hybrid_retriever = EnsembleRetriever(
        retrievers=[semantic_retriever, keyword_retriever],
        weights=[0.7, 0.3]
    )

    # Prompt template for legal assistant
    prompt_template = PromptTemplate.from_template("""
You are India's Legal AI Assistant.
Answer strictly based on the retrieved legal texts below.
If a section or judgment is directly relevant, quote it accurately with citation.
If not found, reply: "Not available in the retrieved documents."

Question: {query}
Context:
{context}

Answer (include exact section text or judgment quote if present):
""")

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=hybrid_retriever,
        chain_type="stuff",
        chain_type_kwargs={"prompt": prompt_template, "input_key": "query"},
        return_source_documents=True,
        input_key="query",
        output_key="result"
    )

    def log_top_matches(query: str):
        print("\n🔎 Query:", query)
        docs = semantic_retriever.get_relevant_documents(query)[:3]
        for i, doc in enumerate(docs, 1):
            meta = doc.metadata
            print(f" {i}. {meta.get('source', 'N/A')} | {meta.get('section_heading', meta.get('case_title', 'N/A'))}")

    print("✅ Hybrid RetrievalQA chain initialized.")
    return qa_chain, log_top_matches

