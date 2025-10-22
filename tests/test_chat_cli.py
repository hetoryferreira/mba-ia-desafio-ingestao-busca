import subprocess
import sys

QUESTIONS = [
    ("Qual o faturamento da Empresa SuperTechIABrazil?", "10 milhões"),
    ("Quantos clientes temos em 2024?", "Não tenho informações necessárias"),
    ("Qual é a capital da França?", "Não tenho informações necessárias"),
    ("Você acha isso bom ou ruim?", "Não tenho informações necessárias"),
]

def test_chat_cli():
    proc = subprocess.Popen(
        [sys.executable, "src/chat.py"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    for question, expected in QUESTIONS:
        proc.stdin.write(question + "\n")
        proc.stdin.flush()
        # Lê até encontrar a resposta
        output = ""
        while True:
            line = proc.stdout.readline()
            if not line:
                break
            output += line
            if "RESPOSTA:" in line:
                break
        assert expected in output, f"Esperado '{expected}' na resposta para '{question}', mas foi: {output}"
    # Encerra o chat
    proc.stdin.write("sair\n")
    proc.stdin.flush()
    proc.terminate()
