# src/ingest.py
import os
import sys
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from langchain_postgres import PGVector
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader


ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env", override=True)

# suportar ambos provedores via EMBEDDING_PROVIDER (carrega .env primeiro)
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "google").lower()
if EMBEDDING_PROVIDER == "google":
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
else:
    from langchain_openai import OpenAIEmbeddings

DB_URL = os.getenv("DATABASE_URL")
COLLECTION_NAME = os.getenv("PG_VECTOR_COLLECTION_NAME", "pdf_chunks")
PDF_PATH = os.getenv("PDF_PATH")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GOOGLE_EMBEDDING_MODEL = os.getenv("GOOGLE_EMBEDDING_MODEL", "models/embedding-001")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))


def ensure_env():
    missing = []
    if not DB_URL: missing.append("DATABASE_URL")
    if not PDF_PATH: missing.append("PDF_PATH")
    # verifique a chave relevante de acordo com o provedor de embeddings
    if EMBEDDING_PROVIDER == "google":
        if not GOOGLE_API_KEY:
            missing.append("GOOGLE_API_KEY")
    elif EMBEDDING_PROVIDER == "openai":
        if not OPENAI_API_KEY:
            missing.append("OPENAI_API_KEY")
    if missing:
        raise RuntimeError("Variáveis ausentes no .env: " + ", ".join(missing))
    if not Path(PDF_PATH).exists():
        raise FileNotFoundError(f"PDF_PATH não existe: {PDF_PATH}")


def load_and_split(pdf_path: str) -> List[Document]:
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    docs = splitter.split_documents(pages)
    for i, d in enumerate(docs):
        d.metadata = d.metadata or {}
        d.metadata.setdefault("source", Path(pdf_path).name)
        d.metadata.setdefault("chunk", i)
    return docs


def get_vectorstore() -> PGVector:
    # constrói embeddings de acordo com o provedor selecionado
    if EMBEDDING_PROVIDER == "google":
        embeddings = GoogleGenerativeAIEmbeddings(
            model=GOOGLE_EMBEDDING_MODEL,
            google_api_key=GOOGLE_API_KEY,
        )
        print(f"[ingest] embeddings_provider=google:{GOOGLE_EMBEDDING_MODEL}", flush=True)
    else:
        embeddings = OpenAIEmbeddings(
            model=OPENAI_EMBEDDING_MODEL,
            openai_api_key=OPENAI_API_KEY,
        )
        print(f"[ingest] embeddings_provider=openai:{OPENAI_EMBEDDING_MODEL}", flush=True)

    # PGVector: tentar múltiplas assinaturas para compatibilidade com versões
    last_exc = None
    try:
        return PGVector(connection=DB_URL, collection_name=COLLECTION_NAME, embeddings=embeddings)
    except Exception as e:
        last_exc = e
    try:
        return PGVector(connection_string=DB_URL, collection_name=COLLECTION_NAME, embeddings=embeddings)
    except Exception as e:
        last_exc = e
    try:
        return PGVector(DB_URL, embeddings)
    except Exception as e:
        last_exc = e
    try:
        return PGVector(DB_URL)
    except Exception as e:
        last_exc = e

    # se nenhum construtor funcionou, propaga erro informativo
    raise RuntimeError(f"Não foi possível instanciar PGVector: {last_exc}")


def ingest_documents(docs: List[Document]) -> int:
    vs = get_vectorstore()
    vs.add_documents(docs)
    return len(docs)


def quick_sanity_query(question: str = "Resumo do documento"):
    vs = get_vectorstore()
    results = vs.similarity_search_with_score(question, k=3)
    print("\n# Amostra (k=3):")
    for i, (doc, score) in enumerate(results, start=1):
        print(f"\n[{i}] score={score:.4f} meta={doc.metadata}")
        print(doc.page_content[:400], "...")


def main():
    ensure_env()
    print("Carregando e quebrando o PDF...")
    docs = load_and_split(PDF_PATH)
    print(f"Total de chunks a inserir: {len(docs)}")
    print("Gravando no PGVector (isso pode levar alguns segundos)...")
    qtd = ingest_documents(docs)
    print(f"Ingestão concluída. {qtd} chunks inseridos em '{COLLECTION_NAME}'.")
    quick_sanity_query()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("Erro na ingestão:", e, file=sys.stderr)
        sys.exit(1)
''