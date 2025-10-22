# chat.py
from search import search_prompt, search_both

def main():
    print("Faça sua pergunta (digite 'sair' para encerrar):\n")
    while True:
        question = input("PERGUNTA: ")
        if question.strip().lower() in ["sair", "exit", "quit"]:
            print("Encerrando chat.")
            break
        # Default: query both providers and print both responses
        # For single-provider mode, use: single:openai <question> or single:google <question>
        txt = question.strip()
        if txt.lower().startswith('single:'):
            # format: single:openai <question>
            parts = txt.split(None, 1)
            if len(parts) == 1:
                print('Uso: single:openai <pergunta> ou single:google <pergunta>')
                continue
            provider = parts[0].split(':', 1)[1].lower()
            q = parts[1]
            if provider == 'openai':
                resposta = search_prompt(q)
                print(f"RESPOSTA (OpenAI): {resposta}\n")
            elif provider == 'google':
                # temporarily override to google
                from search import SearchService
                svc = SearchService(embedding_provider='google', llm_provider='google', collection_name= 'pdf_chunks')
                print(f"RESPOSTA (Google): {svc.ask(q)}\n")
            else:
                print('Provedor desconhecido. Use openai ou google.')
            continue

        # default both
        results = search_both(txt)
        print('--- Resposta (Google) ---')
        print(results.get('google'))
        print('\n--- Resposta (OpenAI) ---')
        print(results.get('openai'))
        print()

if __name__ == "__main__":
    main()
