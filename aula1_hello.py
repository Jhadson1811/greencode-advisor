
import os

from dotenv import load_dotenv
from google import genai


def main():
    # Carrega as variáveis do arquivo .env
    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY")
    model_name = os.getenv("GEMINI_MODEL")

    # Valida as configurações obrigatórias
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY não configurada no .env"
        )

    if not model_name:
        raise ValueError(
            "GEMINI_MODEL não configurado no .env"
        )

    # Inicializa o cliente da API
    client = genai.Client(api_key=api_key)

    prompt = (
        "Explique em duas linhas o conceito de "
        "Green IT em Sistemas de Informação."
    )

    try:
        print("Enviando pergunta ao Gemini...")

        response = client.models.generate_content(
            model=model_name,
            contents=prompt
        )

        if not response.text:
            print("A API não retornou uma resposta textual.")
            return

        print("\nResposta do Gemini:")
        print(response.text)

    except Exception as erro:
        print(f"Falha na comunicação com a API: {erro}")

    finally:
        client.close()


if __name__ == "__main__":
    main()
