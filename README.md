# Desafio MBA Engenharia de Software com IA - Full Cycle


## Como executar a solução

### 1. Preparar ambiente Python

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # Edite as variáveis conforme necessário
```

### 2. Subir o banco de dados PostgreSQL + pgVector

```bash
docker-compose up -d
# ou
docker compose up -d
```

### 3. Ingestão do PDF

```bash
python src/ingest.py
```

### 4. Busca via CLI (chat)

```bash
python src/chat.py
```

### 5. API com FastAPI

```bash
uvicorn src.api:app --reload
```
Endpoints:
- `POST /ingest` — Executa a ingestão do PDF
- `POST /search` — Recebe JSON `{ "question": "sua pergunta" }` e retorna a resposta

### 6. Exemplo de uso da API (curl)

```bash
curl -X POST http://localhost:8000/search -H "Content-Type: application/json" -d '{"question": "Qual o faturamento da Empresa SuperTechIABrazil?"}'
```

---
**Observações:**
- Configure as variáveis de ambiente no arquivo `.env` (veja `.env.example`).
- O PDF a ser ingerido deve estar no caminho definido em `PDF_PATH`.
- O banco de dados deve estar rodando antes da ingestão.# mba-ia-desafio-ingestao-busca
# mba-ia-desafio-ingestao-busca
