# src/ingest.py
import os
import sys
import inspect
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

# --- Config .env a partir da raiz do projeto ---
ROOT = Path(__file__).resolve().parents[1]  # .../mba-ia-desafio-ingestao-busca
load_dotenv(ROOT / ".env", override=True)


# --- Variáveis obrigatórias ---
DB_URL = os.getenv("DATABASE_URL")  # ex.: postgresql://postgres:postgres@localhost:5433/rag
COLLECTION_NAME = os.getenv("PG_VECTOR_COLLECTION_NAME", "pdf_chunks")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
PDF_PATH = os.getenv("PDF_PATH")  # caminho absoluto do PDF

# --- Parâmetros de chunking (ajuste à vontade) ---
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))


def ensure_env():
    missing = []
    if not DB_URL:
        missing.append("DATABASE_URL")
    if not OPENAI_API_KEY:
        missing.append("OPENAI_API_KEY")
    if not PDF_PATH:
        missing.append("PDF_PATH")

    if missing:
        raise RuntimeError(
            f"Variáveis ausentes no .env: {', '.join(missing)}. "
            "Exemplo: DATABASE_URL=postgresql://postgres:postgres@localhost:5433/rag"
        )

    pdf = Path(PDF_PATH)
    if not pdf.exists():
        raise FileNotFoundError(f"PDF_PATH aponta para um arquivo que não existe: {pdf}")


def load_and_split(pdf_path: str) -> List[Document]:
    """Carrega o PDF e quebra em chunks de texto."""
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()  # lista de Document (um por página)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    docs = splitter.split_documents(pages)

    # Metadados úteis (origem e numeração)
    for i, d in enumerate(docs):
        d.metadata = d.metadata or {}
        d.metadata.setdefault("source", Path(pdf_path).name)
        d.metadata.setdefault("chunk", i)

    return docs


def get_vectorstore() -> PGVector:
    """Instancia o PGVector (compat universal com diferentes versões)."""
    embeddings = OpenAIEmbeddings(model=E
