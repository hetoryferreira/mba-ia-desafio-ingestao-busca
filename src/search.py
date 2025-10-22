# src/search.py
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, List

from dotenv import load_dotenv
from langchain_postgres import PGVector

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env", override=True)

FALLBACK_MSG = 'Não tenho informações necessárias para responder sua pergunta.'


class _GeminiWrapper:
    """Wrapper simples p/ unificar interface .invoke() com SDK oficial."""
    def __init__(self, model_name: str, api_key: str):
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        self._model = genai.GenerativeModel(model_name)

    def invoke(self, prompt: str):
        resp = self._model.generate_content(prompt)
        # Normaliza retorno no formato esperado pelo chamador
        class R:
            content = (getattr(resp, "text", None) or "").strip()
        return R()


class SearchService:
    def __init__(self,
                 embedding_provider: Optional[str] = None,
                 llm_provider: Optional[str] = None,
                 collection_name: Optional[str] = None,
                 openai_key: Optional[str] = None,
                 google_key: Optional[str] = None) -> None:
        """Create a SearchService. Any parameter provided overrides the corresponding .env value.

        Useful for running parallel queries against different collections/providers.
        """
        self.db_url: Optional[str] = os.getenv("DATABASE_URL")
        self.collection_name: str = collection_name or os.getenv("PG_VECTOR_COLLECTION_NAME", "pdf_chunks")

        self.embedding_provider: str = (embedding_provider or os.getenv("EMBEDDING_PROVIDER", "openai")).lower()
        self.llm_provider: str = (llm_provider or os.getenv("LLM_PROVIDER", "openai")).lower()

        # modelos (padr5es solicitados)
        self.openai_embedding_model: str = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        self.openai_llm_model: str = os.getenv("OPENAI_LLM_MODEL", "gpt-5-nano")

        self.google_embedding_model: str = os.getenv("GOOGLE_EMBEDDING_MODEL", "models/embedding-001")
        self.google_llm_model: str = os.getenv("GOOGLE_LLM_MODEL", "gemini-2.5-flash-lite")

        # chaves (param override tem precedncia)
        self.openai_key: Optional[str] = openai_key or os.getenv("OPENAI_API_KEY")
        self.google_key: Optional[str] = google_key or os.getenv("GOOGLE_API_KEY")

        self._validate_env()
        self._vectorstore: Optional[PGVector] = None

    def _validate_env(self) -> None:
        missing: List[str] = []
        if not self.db_url:
            missing.append("DATABASE_URL")

        if self.embedding_provider == "google":
            if not self.google_key:
                missing.append("GOOGLE_API_KEY")
        elif self.embedding_provider == "openai":
            if not self.openai_key:
                missing.append("OPENAI_API_KEY")
        else:
            raise RuntimeError(f"EMBEDDING_PROVIDER inválido: {self.embedding_provider}")

        if self.llm_provider not in ("google", "openai"):
            raise RuntimeError(f"LLM_PROVIDER inválido: {self.llm_provider}")

        if missing:
            raise RuntimeError("Variáveis ausentes no .env: " + ", ".join(missing))

    def _build_embeddings(self):
        if self.embedding_provider == "google":
            from langchain_google_genai import GoogleGenerativeAIEmbeddings
            return GoogleGenerativeAIEmbeddings(
                model=self.google_embedding_model,
                google_api_key=self.google_key,  # type: ignore[arg-type]
            )
        else:
            from langchain_openai import OpenAIEmbeddings
            return OpenAIEmbeddings(
                model=self.openai_embedding_model,
                openai_api_key=self.openai_key,  # type: ignore[arg-type]
            )

    def _get_vectorstore(self) -> PGVector:
        if self._vectorstore is not None:
            return self._vectorstore

        # build embeddings and keep a reference
        embeddings = self._build_embeddings()
        self._embeddings = embeddings

        # PGVector signature differs between versions. Try multiple variants.
        last_exc = None
        try:
            # newer versions may accept explicit kwargs
            self._vectorstore = PGVector(connection=self.db_url, collection_name=self.collection_name, embeddings=embeddings)
            return self._vectorstore
        except Exception as e:
            last_exc = e

        try:
            # alternate kw names
            self._vectorstore = PGVector(connection_string=self.db_url, collection_name=self.collection_name, embeddings=embeddings)
            return self._vectorstore
        except Exception as e:
            last_exc = e

        try:
            # some versions expect (connection, embeddings)
            self._vectorstore = PGVector(self.db_url, embeddings)
            return self._vectorstore
        except Exception as e:
            last_exc = e

        try:
            # simplest: only connection
            self._vectorstore = PGVector(self.db_url)
            return self._vectorstore
        except Exception as e:
            last_exc = e

        raise RuntimeError(f"Could not instantiate PGVector: {last_exc}")

    def _db_sample_dimension(self) -> int:
        """Return the embedding dimension of a sample vector from the collection, or 0 if none."""
        try:
            vs = self._get_vectorstore()
            # access raw table to fetch one embedding text representation
            from sqlalchemy import text
            engine = vs._db_engine if hasattr(vs, '_db_engine') else None
            if engine is None:
                return 0
            with engine.connect() as conn:
                # get one embedding for the collection
                q = text("SELECT embedding::text AS emb_text FROM langchain_pg_embedding WHERE collection_id = :cid LIMIT 1")
                res = conn.execute(q, {"cid": str(vs.collection.uuid)})
                row = res.first()
                if not row:
                    return 0
                emb_text = row[0]
                # count commas to estimate length
                dim = emb_text.strip().strip('[]').count(',') + 1
                return int(dim)
        except Exception:
            return 0

    def _build_llm(self):
        # --- Google via SDK oficial (v1), compatível com nomes 'models/...'
        if self.llm_provider == "google":
            if not self.google_key:
                raise RuntimeError("GOOGLE_API_KEY não definido no .env.")

            # candidatos: prioriza o que veio do .env e tenta alguns que sua chave listou
            candidates = [
                self.google_llm_model,                 # ex.: models/gemini-2.5-flash (do .env)
                "models/gemini-2.5-pro",
                "models/gemini-2.5-flash",
                "models/gemini-2.0-flash",
                "models/gemini-pro-latest",            # também aparece na sua lista
            ]
            last_err = None
            for m in candidates:
                try:
                    print(f"[search] tentando LLM google (SDK): {m}", flush=True)
                    return _GeminiWrapper(m, self.google_key)
                except Exception as e:
                    last_err = e
                    continue
            # fallback para OpenAI se disponível
            if self.openai_key:
                from langchain_openai import ChatOpenAI
                print("[search] Google LLM falhou; usando OpenAI como fallback", flush=True)
                return ChatOpenAI(model=self.openai_llm_model, openai_api_key=self.openai_key)
            raise last_err

        # --- OpenAI normal (LangChain)
        else:
            from langchain_openai import ChatOpenAI
            if not self.openai_key:
                raise RuntimeError("OPENAI_API_KEY não definido no .env.")
            return ChatOpenAI(model=self.openai_llm_model, openai_api_key=self.openai_key)

    def ask(self, question: str) -> str:
        try:
            vectorstore = self._get_vectorstore()
            # Try to call similarity_search_with_score with different embedding arg names
            results = None
            tried = []
            embedding_kwargs = [
                {"embedding_function": getattr(self, "_embeddings", None)},
                {"embedding": getattr(self, "_embeddings", None)},
                {"embeddings": getattr(self, "_embeddings", None)},
            ]
            for kw in embedding_kwargs:
                if kw[list(kw.keys())[0]] is None:
                    continue
                try:
                    tried.append(list(kw.keys())[0])
                    results = vectorstore.similarity_search_with_score(question, k=10, **kw)
                    break
                except TypeError:
                    results = None
                    continue
            if results is None:
                # final fallback: call without embedding kw
                results = vectorstore.similarity_search_with_score(question, k=10)
            if not results:
                return FALLBACK_MSG

            contexto = "\n\n".join([doc.page_content for doc, _ in results])
            prompt = self._format_prompt(contexto, question)

            # log útil para debug rápido
            print(f"[search] emb={self.embedding_provider}:{self.google_embedding_model if self.embedding_provider=='google' else self.openai_embedding_model} "
                  f"llm={self.llm_provider}:{self.google_llm_model if self.llm_provider=='google' else self.openai_llm_model}",
                  flush=True)

            llm = self._build_llm()
            resp = llm.invoke(prompt)
            return getattr(resp, "content", str(resp)).strip() or FALLBACK_MSG

        except Exception as e:
            # Detect common pgvector dimension mismatch error and return a friendly message
            msg = str(e)
            if "different vector dimensions" in msg or "vector dimensions" in msg:
                friendly = (
                    "[erro] Vetores no banco possuem dimensão diferente da embedding gerada.\n"
                    "Causas comuns: você ingeriu embeddings com um provedor/model (ex: Google 768)\n"
                    "e agora está usando outro provedor/model (ex: OpenAI 1536).\n\n"
                    "Opções para corrigir:\n"
                    "1) Use o mesmo provedor/model que foi usado na ingestão original (ex.: definir EMBEDDING_PROVIDER=google no .env).\n"
                    "2) Re-ingest os documentos usando o provedor atual (isso sobrescreverá ou criará vetores compatíveis).\n"
                    "3) Criar uma coleção separada para o novo provedor (defina PG_VECTOR_COLLECTION_NAME=pdf_chunks_openai e re-ingest).\n"
                    "4) Apagar a coleção atual no banco (DELETE FROM langchain_pg_embedding WHERE collection_id=...) e re-ingestar.\n\n"
                    "Se quiser, eu posso: limpar a coleção atual, criar uma nova com sufixo do provedor, ou apenas trocar o provider no .env e re-executar a ingestão."
                )
                return friendly
            return f"[erro] {type(e).__name__}: {e}\n{FALLBACK_MSG}"

    @staticmethod
    def _format_prompt(contexto: str, pergunta: str) -> str:
        return f"""\
CONTEXTO:
{contexto}

REGRAS:
- Responda somente com base no CONTEXTO.
- Se a informação não estiver explicitamente no CONTEXTO, responda:
  "Não tenho informações necessárias para responder sua pergunta."
- Nunca invente ou use conhecimento externo.
- Nunca produza opiniões ou interpretações além do que está escrito.

PERGUNTA DO USUÁRIO:
{pergunta}

RESPONDA A "PERGUNTA DO USUÁRIO"
"""


def search_prompt(question: str) -> str:
    service = SearchService()
    return service.ask(question)


def search_both(question: str) -> dict:
    """Run the same question against Google and OpenAI services and return both responses.

    Returns a dict: { 'google': answer_or_error, 'openai': answer_or_error }
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    results = {'google': None, 'openai': None}

    def run_google():
        google_collection = os.getenv('PG_VECTOR_COLLECTION_NAME_GOOGLE') or 'pdf_chunks'
        g_service = SearchService(embedding_provider='google', llm_provider='google', collection_name=google_collection, google_key=os.getenv('GOOGLE_API_KEY'))
        return g_service.ask(question)

    def run_openai():
        openai_collection = os.getenv('PG_VECTOR_COLLECTION_NAME_OPENAI') or os.getenv('PG_VECTOR_COLLECTION_NAME') or 'pdf_chunks_openai'
        o_service = SearchService(embedding_provider='openai', llm_provider='openai', collection_name=openai_collection, openai_key=os.getenv('OPENAI_API_KEY'))
        return o_service.ask(question)

    with ThreadPoolExecutor(max_workers=2) as ex:
        futures = {
            ex.submit(run_google): 'google',
            ex.submit(run_openai): 'openai'
        }
        # set an overall timeout (seconds) to avoid indefinite blocking
        timeout = int(os.getenv('SEARCH_BOTH_TIMEOUT', '30'))
        try:
            for fut in as_completed(futures, timeout=timeout):
                name = futures[fut]
                try:
                    results[name] = fut.result()
                except Exception as e:
                    results[name] = f"[erro] {type(e).__name__}: {e}"
        except Exception:
            # timeout or other issue: collect any completed then mark others as timed out
            for fut, name in futures.items():
                if results.get(name) is None:
                    if fut.done():
                        try:
                            results[name] = fut.result()
                        except Exception as e:
                            results[name] = f"[erro] {type(e).__name__}: {e}"
                    else:
                        results[name] = "[erro] timeout ou bloqueio ao consultar este provedor"

    return results
