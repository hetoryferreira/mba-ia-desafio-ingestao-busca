import pytest
from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)

def test_ingest_endpoint():
    response = client.post("/ingest")
    assert response.status_code == 200
    assert "status" in response.json()

def test_search_endpoint_sem_contexto():
    # Pergunta fora do contexto
    response = client.post("/search", json={"question": "Qual é a capital da França?"})
    assert response.status_code == 200
    data = response.json()
    assert "resposta" in data
    assert "Não tenho informações necessárias" in data["resposta"]

def test_search_endpoint_com_contexto():
    # Pergunta que pode estar no PDF (ajuste conforme seu PDF)
    response = client.post("/search", json={"question": "Qual o faturamento da Empresa SuperTechIABrazil?"})
    assert response.status_code == 200
    data = response.json()
    assert "resposta" in data
    assert data["resposta"] != ""
